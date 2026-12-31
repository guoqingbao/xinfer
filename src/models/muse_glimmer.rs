pub(crate) mod vision;
use crate::models::layers::embedding::TokenEmbedding;
use crate::models::layers::{
    attention::Attention,
    distributed::{Comm, TensorParallelColumnLinear, VocabParallelLinear},
    mask::get_attention_causal_mask,
    mlp::MLP,
    others::{rms_norm, rms_norm_from_weight, token_embedding, NormX},
    rotary_emb::{ApplyRotaryEmbedding, RotaryEmbedding},
    VarBuilderX,
};
use crate::utils::{config::Config, image::ImageData, progress::ProgressLike};
use attention_rs::InputMetadata;
use candle_core::{DType, Device, Module, Result, Tensor};
use parking_lot::RwLock;
use serde::Deserialize;
use std::{rc::Rc, sync::Arc};

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum LayerType {
    SlidingAttention,
    FullAttention,
}

#[derive(Deserialize)]
struct TextOptions {
    layer_types: Vec<LayerType>,
    layer_rope_theta: Vec<f64>,
    output_multiplier: f64,
    qk_scale_factor: Option<f64>,
    post_norm_eps: Option<f64>,
}

impl TextOptions {
    fn load(cfg: &Config) -> Result<Self> {
        let root: serde_json::Value =
            serde_json::from_str(cfg.extra_config_json.as_deref().unwrap_or("{}"))
                .map_err(candle_core::Error::wrap)?;
        let opts: Self = serde_json::from_value(root.get("text_config").cloned().unwrap_or(root))
            .map_err(candle_core::Error::wrap)?;
        if opts.layer_types.len() != cfg.num_hidden_layers
            || opts.layer_rope_theta.len() != cfg.num_hidden_layers
        {
            candle_core::bail!(
                "Muse Glimmer needs one attention type and RoPE base per decoder layer"
            );
        }
        if opts.layer_rope_theta.iter().any(|t| *t < 0.) || opts.output_multiplier <= 0. {
            candle_core::bail!("Invalid Muse Glimmer RoPE base or output multiplier");
        }
        Ok(opts)
    }
}

struct DecoderLayer {
    attention: Attention,
    mlp: MLP,
    input: NormX,
    post_attn: NormX,
    pre_ffn: NormX,
    post_ffn: NormX,
    sliding: bool,
    rope: Option<Arc<RotaryEmbedding>>,
}

impl DecoderLayer {
    fn new(
        vb: VarBuilderX,
        comm: Rc<Comm>,
        cfg: &Config,
        options: &TextOptions,
        dtype: DType,
        sliding: bool,
        rope: Option<Arc<RotaryEmbedding>>,
    ) -> Result<Self> {
        let gguf = vb.is_qvar_builder();
        let hidden = cfg.hidden_size;
        let dim = cfg
            .head_dim
            .ok_or_else(|| candle_core::Error::Msg("Missing Muse Glimmer head_dim".into()))?;
        let window = if sliding {
            Some(cfg.sliding_window.filter(|n| *n > 0).ok_or_else(|| {
                candle_core::Error::Msg("Missing Muse Glimmer sliding window".into())
            })?)
        } else {
            None
        };
        let attn_vb = if gguf { vb.clone() } else { vb.pp("self_attn") };
        let gate = TensorParallelColumnLinear::load_with_hints(
            hidden,
            cfg.num_attention_heads * dim,
            false,
            attn_vb.pp(if gguf { "attn_gate" } else { "gate_proj" }),
            comm.clone(),
            &cfg.quantization_config,
            &cfg.quant,
            dtype,
        )?
        .with_verify_tiles()?;
        let mut attention =
            Attention::new(attn_vb, comm.clone(), cfg, None, window, dtype)?.with_output_gate(gate);
        // GGUF stores both head weights, including the query multiplier.
        if gguf {
            attention.require_head_norms()?;
        } else {
            let scale = options
                .qk_scale_factor
                .ok_or_else(|| candle_core::Error::Msg("Missing qk_scale_factor".into()))?;
            let ones = Tensor::ones(dim, DType::F32, &vb.device())?;
            attention = attention.with_head_norms(
                rms_norm_from_weight((&ones * scale)?, cfg.rms_norm_eps),
                rms_norm_from_weight(ones, cfg.rms_norm_eps),
            );
        }
        let mlp = MLP::new(
            if gguf { vb.clone() } else { vb.pp("mlp") },
            comm,
            hidden,
            cfg.intermediate_size,
            &cfg.hidden_act,
            &cfg.quantization_config,
            &cfg.quant,
            false,
            dtype,
            "",
        )?;
        // The four centered RMS norms are already shifted by one in GGUF.
        let norm = |hf: &str, quant: &str, eps| {
            rms_norm(
                hidden,
                eps,
                vb.pp(if gguf { quant } else { hf }),
                DType::F32,
                !gguf,
            )
        };
        let post_eps = options.post_norm_eps.unwrap_or(1e-8);
        Ok(Self {
            attention,
            mlp,
            sliding,
            rope,
            input: norm("input_layernorm", "attn_norm", cfg.rms_norm_eps)?,
            post_attn: norm("post_attention_layernorm", "post_attention_norm", post_eps)?,
            pre_ffn: norm("pre_feedforward_layernorm", "ffn_norm", cfg.rms_norm_eps)?,
            post_ffn: norm("post_feedforward_layernorm", "post_ffw_norm", post_eps)?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        mask: Option<&Vec<Tensor>>,
        positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        meta: &InputMetadata,
    ) -> Result<Tensor> {
        let attn = self.attention.forward(
            &self.input.forward(xs)?,
            &self
                .rope
                .clone()
                .map(|rope| rope as Arc<dyn ApplyRotaryEmbedding>),
            mask,
            positions,
            cache,
            meta,
        )?;
        let post = self.post_attn.forward(&attn)?.to_dtype(xs.dtype())?;
        let (ffn, residual) = self.pre_ffn.forward_add(&post, xs)?;
        let out = self.mlp.forward(&ffn)?;
        residual + self.post_ffn.forward(&out)?.to_dtype(xs.dtype())?
    }
}

pub struct MuseGlimmerForConditionalGeneration {
    #[cfg(all(feature = "cuda", feature = "graph"))]
    verify_taps: std::sync::OnceLock<Vec<(usize, Tensor)>>,
    vision: Option<vision::Vision>,
    embeddings: TokenEmbedding,
    embed_norm: NormX,
    layers: Vec<DecoderLayer>,
    norm: NormX,
    head: VocabParallelLinear,
    vocab: usize,
    window: Option<usize>,
    multiplier: f64,
    cap: f64,
    dtype: DType,
}

impl MuseGlimmerForConditionalGeneration {
    pub fn new(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        cfg: &Config,
        dtype: DType,
        is_rope_i: bool,
        device: &Device,
        reporter: Arc<RwLock<Box<dyn ProgressLike>>>,
    ) -> Result<Self> {
        let opts = TextOptions::load(cfg)?;
        let gguf = vb.is_qvar_builder();
        let text = if gguf {
            vb.clone()
        } else if vb.has_key("model.language_model.embed_tokens.weight") {
            vb.pp("model.language_model")
        } else {
            vb.pp("model")
        };
        let (embeddings, vocab) = token_embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            text.pp(if gguf { "token_embd" } else { "embed_tokens" }),
            dtype,
            &cfg.quantization_config,
        )?;
        let embed_norm = rms_norm_from_weight(
            Tensor::ones(cfg.hidden_size, DType::F32, device)?,
            cfg.rms_norm_eps,
        );
        let mut ropes = std::collections::HashMap::<u64, Arc<RotaryEmbedding>>::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let layer_vb = text.pp(if gguf { "blk" } else { "layers" });
        for (i, (&theta, kind)) in opts
            .layer_rope_theta
            .iter()
            .zip(&opts.layer_types)
            .enumerate()
        {
            // NoPE is independent of the window. GGUF Q/K rows are interleaved.
            let rope = if theta == 0. {
                None
            } else {
                let key = theta.to_bits();
                if let std::collections::hash_map::Entry::Vacant(e) = ropes.entry(key) {
                    e.insert(Arc::new(RotaryEmbedding::new(
                        if gguf { DType::F32 } else { dtype },
                        cfg,
                        device,
                        is_rope_i,
                        Some(theta),
                        None,
                        None,
                    )?));
                }
                Some(ropes[&key].clone())
            };
            layers.push(DecoderLayer::new(
                layer_vb.pp(&i.to_string()),
                comm.clone(),
                cfg,
                &opts,
                dtype,
                matches!(kind, LayerType::SlidingAttention),
                rope,
            )?);
            reporter.write().set_progress(i + 1);
        }
        let norm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            text.pp(if gguf { "output_norm" } else { "norm" }),
            DType::F32,
            false,
        )?;
        let head = VocabParallelLinear::load_no_bias(
            cfg.hidden_size,
            vocab,
            vb.pp(if gguf { "output" } else { "lm_head" }),
            comm,
            &cfg.quantization_config,
            &None,
            dtype,
        )?
        .with_verify_tiles()?;
        let cap = cfg
            .final_logit_softcapping
            .filter(|v| *v > 0.)
            .ok_or_else(|| candle_core::Error::Msg("Missing Muse Glimmer logit cap".into()))?;
        let vision = vision::Vision::load(vb, cfg, dtype)?;
        Ok(Self {
            #[cfg(all(feature = "cuda", feature = "graph"))]
            verify_taps: Default::default(),
            vision,
            embeddings,
            embed_norm,
            layers,
            norm,
            head,
            vocab,
            window: cfg.sliding_window,
            multiplier: opts.output_multiplier,
            cap,
            dtype,
        })
    }

    // CUDA graph replay must write through stable addresses. Only the
    // verified prefix of these rows will enter the assistant context.
    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn allocate_verify_taps(
        &self,
        ids: &[usize],
        rows: usize,
        hidden: usize,
    ) -> Result<()> {
        let device = self.embeddings.device();
        let buffers = ids
            .iter()
            .map(|&i| Ok((i, Tensor::zeros((rows, hidden), DType::F32, &device)?)))
            .collect::<Result<Vec<_>>>()?;
        self.verify_taps
            .set(buffers)
            .map_err(|_| candle_core::Error::Msg("Muse verify buffers already allocated".into()))
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn verify_hiddens(&self, rows: usize) -> Result<Vec<Tensor>> {
        self.verify_taps
            .get()
            .ok_or_else(|| candle_core::Error::Msg("Muse verify buffers missing".into()))?
            .iter()
            .map(|(_, buf)| buf.narrow(0, 0, rows))
            .collect()
    }

    fn run(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
        hidden: bool,
        mut taps: Option<(&[usize], &mut Vec<Tensor>)>,
    ) -> Result<Tensor> {
        let mut xs = self.embeddings.forward(ids)?;
        if let Some(images) = images {
            let vision = self.vision.as_ref().ok_or_else(|| {
                candle_core::Error::Msg("No Muse Glimmer vision encoder loaded".into())
            })?;
            xs = vision.insert(xs, ids, images)?;
        }
        // Both text embeddings and projected image features use scaleless RMSNorm.
        let mut xs = self.embed_norm.forward(&xs)?;
        if let Some((_, out)) = taps.as_mut() {
            out.push(xs.clone())
        }
        let lengths = meta.seqlens.clone().unwrap_or_default();
        let mask = |window| {
            get_attention_causal_mask(
                xs.device(),
                self.dtype,
                positions,
                lengths.clone(),
                window,
                meta.is_prefill,
            )
        };
        let full = mask(None);
        let local = mask(self.window);
        if caches.is_some_and(|c| c.len() != self.layers.len()) {
            candle_core::bail!("Invalid Muse Glimmer KV cache count");
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let cache = caches.map(|c| (&c[i].0, &c[i].1));
            xs = layer.forward(
                &xs,
                if layer.sliding {
                    local.as_ref()
                } else {
                    full.as_ref()
                },
                positions,
                cache,
                meta,
            )?;
            #[cfg(all(feature = "cuda", feature = "graph"))]
            if meta.is_mtp_verify && taps.is_none() {
                if let Some((_, buf)) = self
                    .verify_taps
                    .get()
                    .and_then(|buffers| buffers.iter().find(|(layer, _)| *layer == i))
                {
                    buf.narrow(0, 0, xs.dim(0)?)?
                        .copy_(&xs.to_dtype(buf.dtype())?, 0)?;
                }
            }
            if let Some((indices, out)) = taps.as_mut() {
                if indices.contains(&i) {
                    out.push(xs.clone())
                }
            }
        }
        if hidden {
            return self.norm.forward(&xs)?.to_dtype(DType::F32);
        }
        let xs = crate::models::layers::logit_rows(&xs, &lengths, meta.is_mtp_verify)?;
        self.forward_lm_head(&self.norm.forward(&xs)?)
    }

    pub(crate) fn forward_collecting_layers(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        layers: &[usize],
        images: Option<&ImageData>,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let mut taps = Vec::with_capacity(layers.len() + 1);
        let logits = self.run(
            ids,
            positions,
            caches,
            meta,
            images,
            false,
            Some((layers, &mut taps)),
        )?;
        Ok((logits, taps))
    }

    pub(crate) fn embed_forward(&self, tokens: &Tensor) -> Result<Tensor> {
        // DFlash2 consumes raw anchor and mask embeddings. Only the target
        // decoder applies the scaleless norm after inserting vision features.
        self.embeddings.forward(&tokens.to_dtype(DType::U32)?)
    }

    pub(crate) fn draft_lm_head(&self, xs: &Tensor) -> Result<Tensor> {
        // The assistant shares the output weights, but its selector expects
        // unscaled logits. The target multiplier and soft cap belong to run().
        self.head.forward(xs)?.to_dtype(DType::F32)
    }

    pub(crate) fn forward_lm_head(&self, xs: &Tensor) -> Result<Tensor> {
        let logits = self.head.forward(&xs)?.to_dtype(DType::F32)?;
        (logits * (self.multiplier / self.cap))?.tanh()? * self.cap
    }

    pub fn forward(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
    ) -> Result<Tensor> {
        self.run(ids, positions, caches, meta, images, false, None)
    }
    pub fn forward_embedding(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
    ) -> Result<Tensor> {
        self.run(ids, positions, caches, meta, images, true, None)
    }
    pub fn get_vocab_size(&self) -> usize {
        self.vocab
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::gguf_file::{Content, Value, VersionedMagic};

    #[test]
    fn gguf_layer_schedule_and_logits_match_nested_text_config() -> Result<()> {
        let mut content = Content {
            magic: VersionedMagic::GgufV3,
            tensor_infos: Default::default(),
            tensor_data_offset: 0,
            metadata: Default::default(),
        };
        content.metadata.insert(
            "general.architecture".into(),
            Value::String("muse-glimmer".into()),
        );
        for (key, value) in [
            ("attention.head_count", Value::U32(8)),
            ("attention.head_count_kv", Value::U32(2)),
            ("attention.key_length", Value::U32(64)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("attention.sliding_window", Value::U32(64)),
            (
                "attention.sliding_window_pattern",
                Value::Array(vec![Value::Bool(false), Value::Bool(true)]),
            ),
            ("block_count", Value::U32(2)),
            ("embedding_length", Value::U32(768)),
            ("context_length", Value::U32(4096)),
            ("vocab_size", Value::U32(32000)),
            ("feed_forward_length", Value::U32(2048)),
            ("rope.freq_base", Value::F32(500000.)),
            ("logit_scale", Value::F32(0.25)),
            ("final_logit_softcapping", Value::F32(20.)),
        ] {
            content
                .metadata
                .insert(format!("muse-glimmer.{key}"), value);
        }
        let mut reader = std::io::Cursor::new(Vec::<u8>::new());
        let mut cfg = crate::utils::config_from_gguf(&content, &mut reader)?;
        let opts = TextOptions::load(&cfg)?;
        assert_eq!(cfg.head_dim, Some(64));
        assert_eq!(cfg.sliding_window, Some(64));
        assert_eq!(cfg.final_logit_softcapping, Some(20.));
        assert!(matches!(
            opts.layer_types[..],
            [LayerType::FullAttention, LayerType::SlidingAttention]
        ));
        assert_eq!(opts.layer_rope_theta, [0., 500000.]);
        cfg.extra_config_json = Some(
            serde_json::json!({"text_config":{
                "layer_types":["full_attention","sliding_attention"],
                "layer_rope_theta":[0.,500000.],"qk_scale_factor":3.87,"output_multiplier":0.25
            }})
            .to_string(),
        );
        let hf = TextOptions::load(&cfg)?;
        assert_eq!(hf.layer_rope_theta, opts.layer_rope_theta);
        assert_eq!(hf.output_multiplier, opts.output_multiplier);
        cfg.num_hidden_layers += 1;
        assert!(TextOptions::load(&cfg).is_err());
        content
            .metadata
            .insert("muse-glimmer.block_count".into(), Value::U32(3));
        assert!(crate::utils::config_from_gguf(&content, &mut reader).is_err());
        Ok(())
    }

    // Muse alternates full and sliding layers over the same block table.
    // A zero query makes the expected result the mean of the visible values.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "requires Metal"]
    fn metal_fp8_long_prefix_uses_each_layers_window() -> Result<()> {
        use attention_rs::metal_flash::{
            flash_decode_metal, flash_prefill_metal, flash_reshape_and_cache_metal,
        };
        let dev = Device::new_metal(0)?;
        let n = 53001usize;
        let blocks = n.div_ceil(32);
        let k = Tensor::zeros((blocks, 32, 2, 128), DType::U8, &dev)?;
        let v = k.zeros_like()?;
        let scale = Tensor::ones(2, DType::F32, &dev)?;
        let pages = (0..blocks as u32).rev().collect::<Vec<_>>();
        let slots = (0..n)
            .map(|i| i64::from(pages[i / 32]) * 32 + (i % 32) as i64)
            .collect::<Vec<_>>();
        let table = Tensor::from_vec(pages, (1, blocks), &dev)?;
        let lens = Tensor::new(&[n as u32], &dev)?;
        let keys = Tensor::zeros((n, 2, 128), DType::BF16, &dev)?;
        let values = Tensor::cat(
            &[
                Tensor::zeros((n - 2048, 2, 128), DType::BF16, &dev)?,
                Tensor::ones((2048, 2, 128), DType::BF16, &dev)?,
            ],
            0,
        )?;
        flash_reshape_and_cache_metal(
            &keys,
            &values,
            &k,
            &v,
            Some(&scale),
            Some(&scale),
            &Tensor::from_vec(slots, n, &dev)?,
        )?;
        for window in [Some(2048), None, Some(2048)] {
            let q = Tensor::zeros((8, 32, 128), DType::BF16, &dev)?;
            let suffix = flash_prefill_metal(
                &q,
                &k,
                &v,
                &table,
                &lens,
                32,
                2,
                128,
                1.,
                0.,
                window,
                Some(&scale),
                Some(&scale),
                None,
                8,
            )?;
            let q = q.narrow(0, 0, 1)?;
            let decoded = flash_decode_metal(
                &q,
                &k,
                &v,
                &table,
                &lens,
                &q.zeros_like()?,
                n,
                32,
                2,
                128,
                1.,
                0.,
                window,
                Some(&scale),
                Some(&scale),
            )?;
            let expected = 2048. / window.unwrap_or(n) as f64;
            for y in [suffix.get(7)?, decoded.get(0)?] {
                let diff = y
                    .to_dtype(DType::F32)?
                    .affine(1., -expected)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(diff < 0.003, "window {window:?} error {diff}");
            }
        }
        Ok(())
    }
}
