//! Text-only Inkling-2 loop for the Neutrino-2 server checkpoint.
//! Visits own KV and short-convolution history, physical layers own weights.
use crate::models::layers::{distributed::Comm, VarBuilderX};
use crate::utils::{config::Config, progress::ProgressLike};
use attention_rs::{
    neutrino2::{self as ops, Pages, Trellis},
    InputMetadata,
};
use candle_core::{DType, Device, Result, Tensor};
use parking_lot::{Mutex, RwLock};
use std::{collections::HashMap, rc::Rc, sync::Arc};
#[cfg(test)]
mod tests;
mod weights;

const WIDTH: usize = 2304;
pub(crate) const VISITS: usize = 48;
const CONV: usize = 2 * 1024 + 2 * WIDTH;

pub(crate) fn config(
    config_path: &std::path::Path,
    econfig: &crate::utils::config::EngineConfig,
) -> Result<Config> {
    if econfig.lora.enabled() {
        candle_core::bail!("Neutrino-2 native FERMV510 weights do not support LoRA adapters");
    }
    if econfig.isq.is_some()
        || econfig.pd_config.is_some()
        || !matches!(
            econfig.kvcache_dtype,
            crate::utils::config::KvCacheDtype::Auto | crate::utils::config::KvCacheDtype::Q8_0
        )
        || econfig.num_speculative_tokens.unwrap_or(0) > 0
        || econfig.draft_model.is_some()
        || econfig.device_ids.as_ref().is_some_and(|v| v.len() > 1)
        || econfig.num_nodes > 1
    {
        candle_core::bail!("Neutrino2 requires one GPU, BF16 or Q8_0 KV, no ISQ, PD or drafting");
    }
    let c: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config_path).map_err(candle_core::Error::wrap)?)
            .map_err(candle_core::Error::wrap)?;
    if c["architectures"] != serde_json::json!(["Neutrino2"])
        || c["model_type"] != "neutrino2"
        || c["vocab_size"] != 200058
        || c["eos_token_id"] != 200006
        || c["max_position_embeddings"] != 131072
    {
        candle_core::bail!("Unexpected Neutrino2 server configuration");
    }
    // The vendor config only provides tokenizer and context metadata.
    // Activation is handled by ops::situ, independently of hidden_act.
    let geometry = serde_json::json!({
        "architectures":["Neutrino2"], "eos_token_id":c["eos_token_id"],
        "vocab_size":c["vocab_size"], "max_position_embeddings":c["max_position_embeddings"],
        "hidden_size":2304, "num_attention_heads":24, "num_key_value_heads":8, "head_dim":128,
        "num_hidden_layers":24, "intermediate_size":1152, "rms_norm_eps":1e-6,
        "hidden_act":"silu", "final_logit_softcapping":30.0, "tie_word_embeddings":false,
        "moe_cfg":{"moe_intermediate_size":1152,"num_experts":128,"num_experts_per_tok":8,
            "scoring_func":"sigmoid","norm_topk_prob":true,"routed_scaling_factor":8.0}
    });
    serde_json::from_value(geometry).map_err(candle_core::Error::wrap)
}

#[derive(Clone, Copy)]
struct Visit {
    slot: usize,
    layer: usize,
    pass: usize,
}
impl Visit {
    fn full(self) -> bool {
        self.layer % 6 == 5
    }
}
fn schedule() -> impl Iterator<Item = Visit> {
    (0..VISITS).map(|slot| {
        let (layer, pass) = match slot {
            0..6 => (slot, 0),
            6..42 => (6 + (slot - 6) % 12, (slot - 6) / 12),
            _ => (slot - 24, 0),
        };
        Visit { slot, layer, pass }
    })
}
#[derive(Clone)]
struct Controller {
    down: Tensor,
    gates: Tensor,
}
struct Layer {
    attn_query: Option<Tensor>,
    ffn_query: Tensor,
    norms: Vec<Tensor>,
    ffn_norm: Tensor,
    controllers: Vec<Controller>,
    msg_query: Option<Tensor>,
    // BF16 rows packed as query, relative position and output gate.
    qrg: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    sink: Tensor,
    rel_bias: Tensor,
    q_scale: Tensor,
    rel_scale: Tensor,
    conv: Vec<Tensor>,
    dynamic: Vec<Tensor>,
    router: Tensor,
    bias: Tensor,
    gu: Trellis,
    dn: Trellis,
}
pub struct Neutrino2 {
    layers: Vec<Layer>,
    embed: Tensor,
    head: Tensor,
    embed_norm: Tensor,
    out_norm: Tensor,
    final_query: Tensor,
    #[cfg(feature = "cuda")]
    graph_history: Tensor,
    state: Mutex<HashMap<usize, (usize, Tensor)>>,
}
fn linear(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    x.to_dtype(w.dtype())?.matmul(&w.t()?)?.to_dtype(DType::F32)
}
fn norm(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    candle_nn::ops::rms_norm(x, w, 1e-6)
}
use ops::mix;
impl Layer {
    fn forward(
        &self,
        vis: Visit,
        x: Tensor,
        blocks: &mut Vec<Tensor>,
        messages: &[Tensor],
        pages: &Pages,
        cache: &(Tensor, Tensor),
        history: &Tensor,
    ) -> Result<Tensor> {
        let inputs = match &self.attn_query {
            Some(query) => mix(blocks, &x, query)?,
            None => vec![x.clone()],
        };
        let control = |i: usize, y: &Tensor, scale: &Tensor| -> Result<Tensor> {
            if messages.is_empty() {
                norm(y, scale)
            } else {
                let c = &self.controllers[i];
                ops::control(y, &messages[i], &c.down, &c.gates, scale)
            }
        };
        let input = |i: usize| control(i, &inputs[if vis.full() { i } else { 0 }], &self.norms[i]);
        let qx = input(0)?;
        let same = !vis.full() && messages.is_empty();
        let kx = if same { qx.clone() } else { input(1)? };
        let vx = if same { qx.clone() } else { input(2)? };
        let q_input = qx.to_dtype(DType::BF16)?;
        let qrg = q_input.matmul(&self.qrg.t()?)?;
        let project = |x: &Tensor, w: &Tensor| {
            let input = if same {
                q_input.clone()
            } else {
                x.to_dtype(DType::BF16)?
            };
            input.matmul(&w.t()?)
        };
        let (k, v) = ops::kv_conv(
            &project(&kx, &self.k)?,
            &project(&vx, &self.v)?,
            &self.conv,
            &self.dynamic,
            &kx,
            &vx,
            history,
        )?;
        let (q, k, v, r) = ops::normalize_heads(&qrg, &k, &v, &self.q_scale, &self.rel_scale)?;
        let a = pages.attention(
            &q,
            &k,
            &v,
            &r,
            &self.rel_bias,
            &linear(&qx, &self.sink)?,
            &qrg,
            cache,
            vis.full(),
        )?;
        let boundary = vis.layer % 6 == 0;
        let residual = ops::post_conv(
            &a.matmul(&self.o.t()?)?,
            &self.conv[2],
            history,
            (!boundary).then_some(&x),
            false,
        )?;
        if boundary {
            blocks.push(x);
        }
        let z = mix(blocks, &residual, &self.ffn_query)?.remove(0);
        let z = control(3, &z, &self.ffn_norm)?;
        let (prob, ids) = ops::fused_sigmoid_topk(&linear(&z, &self.router)?, Some(&self.bias), 8)?;
        let h = ops::situ(&self.gu.forward(&z, &ids)?, &prob)?;
        ops::post_conv(
            &self.dn.forward(&h, &ids)?,
            &self.conv[3],
            history,
            Some(&residual),
            true,
        )
    }
}
impl Neutrino2 {
    pub fn new(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        _: &Config,
        dtype: DType,
        _: bool,
        dev: &Device,
        reporter: Arc<RwLock<Box<dyn ProgressLike>>>,
    ) -> Result<Self> {
        ops::ensure_supported(dev)?;
        if comm.world_size() != 1 || dtype != DType::BF16 {
            candle_core::bail!("Neutrino2 requires a single BF16 GPU")
        }
        let path =
            vb.4.as_ref()
                .and_then(|p| p.first())
                .ok_or_else(|| candle_core::Error::Msg("Missing Neutrino2 weights".into()))?;
        weights::load(path, dev, reporter)
    }
    pub fn get_vocab_size(&self) -> usize {
        self.head.dims()[0]
    }
    pub fn release_sequence_state(&self, id: usize) {
        self.state.lock().remove(&id);
    }
    fn sequence(
        &self,
        ids: &Tensor,
        cache: &[(Tensor, Tensor)],
        id: usize,
        start: usize,
        blocks: &[u32],
        hidden: bool,
    ) -> Result<Tensor> {
        let n = ids.dims1()?;
        if cache.len() != VISITS {
            candle_core::bail!("Neutrino2 requires 48 KV slots")
        }
        let pages = Pages::new(&cache[0].0, blocks, start, n)?;
        let mut states = self.state.lock();
        let hist = if start == 0 {
            states.remove(&id);
            Tensor::zeros((VISITS, 3 * CONV), DType::F32, ids.device())?
        } else {
            match states.remove(&id) {
                Some((pos, h)) if pos == start => h,
                _ => candle_core::bail!(
                    "Missing Neutrino2 convolution history at position {start} for sequence {id}"
                ),
            }
        };
        let result = self.compute(ids, cache, &pages, &hist, hidden)?;
        states.insert(id, (start + n, hist));
        Ok(result)
    }
    // Capture and eager execution share every layer. The replay buffer has
    // a fixed address. Sequence history is committed only on successful enqueue.
    #[cfg(feature = "cuda")]
    pub(crate) fn replay_decode(
        &self,
        meta: &InputMetadata,
        replay: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (Some([id]), Some([length])) = (
            meta.sequence_ids.as_deref(),
            meta.context_lens_host.as_deref(),
        ) else {
            candle_core::bail!("Invalid graph sequence metadata")
        };
        let mut states = self.state.lock();
        let Some((pos, hist)) = states.get_mut(id) else {
            candle_core::bail!("Missing graph history for sequence {id}")
        };
        if *pos + 1 != *length as usize {
            candle_core::bail!("Invalid graph history position for sequence {id}")
        }
        self.graph_history.slice_set(hist, 0, 0)?;
        let logits = replay()?;
        hist.slice_set(&self.graph_history, 0, 0)?;
        *pos += 1;
        Ok(logits)
    }

    fn compute(
        &self,
        ids: &Tensor,
        cache: &[(Tensor, Tensor)],
        pages: &Pages,
        hist: &Tensor,
        hidden: bool,
    ) -> Result<Tensor> {
        let n = ids.dims1()?;
        let mut x = norm(
            &self.embed.index_select(ids, 0)?.to_dtype(DType::F32)?,
            &self.embed_norm,
        )?;
        let mut bank: Vec<Tensor> = Vec::new();
        let mut prelude = None;
        let mut previous = None;
        for vis in schedule() {
            if vis.layer == 6 {
                if vis.pass == 0 {
                    prelude = Some(x.clone());
                } else {
                    // The two completed core blocks supply the message bank.
                    previous = Some((bank[2].clone(), x));
                    x = prelude.as_ref().unwrap().clone();
                    bank.truncate(1);
                }
            }
            let layer = &self.layers[vis.layer];
            let msg = if vis.pass > 0 {
                let (first, second) = previous.as_ref().unwrap();
                mix(
                    std::slice::from_ref(first),
                    second,
                    layer.msg_query.as_ref().unwrap(),
                )?
            } else {
                vec![]
            };
            x = layer.forward(
                vis,
                x,
                &mut bank,
                &msg,
                pages,
                &cache[vis.slot],
                &hist.get(vis.slot)?,
            )?;
        }
        let z = norm(
            &mix(&bank, &x, &self.final_query)?.remove(0),
            &self.out_norm,
        )?;
        if hidden {
            Ok(z)
        } else {
            let last = z.narrow(0, n - 1, 1)?.to_dtype(DType::BF16)?;
            ops::softcap(&last.matmul(&self.head.t()?)?)
        }
    }
    fn run(
        &self,
        ids: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        hidden: bool,
    ) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if !meta.is_prefill && meta.sequence_ids.is_none() {
            let (Some(cache), Some(tables), Some(lengths)) = (
                caches,
                meta.block_tables.as_ref(),
                meta.context_lens.as_ref(),
            ) else {
                candle_core::bail!("Missing Neutrino2 capture inputs")
            };
            if cache.len() != VISITS || ids.dims1()? != 1 || hidden {
                candle_core::bail!("Invalid Neutrino2 graph batch")
            }
            let pages = Pages::decode(&cache[0].0, tables, lengths, meta.max_context_len)?;
            return self.compute(ids, cache, &pages, &self.graph_history, false);
        }
        let (Some(cache), Some(seq), Some(lengths), Some(tables)) = (
            caches,
            &meta.sequence_ids,
            &meta.context_lens_host,
            &meta.block_tables_host,
        ) else {
            candle_core::bail!("Neutrino2 needs per-sequence paged metadata")
        };
        if seq.len() != lengths.len()
            || seq.len() != tables.len()
            || meta.is_mtp_verify
            || meta.seqlens.as_ref().is_some_and(|v| v.len() != seq.len())
        {
            candle_core::bail!("Invalid Neutrino2 batch")
        }
        let mut results = vec![];
        let mut offset = 0;
        for (i, &id) in seq.iter().enumerate() {
            let end = meta.seqlens.as_ref().map_or(i + 1, |v| v[i] as usize);
            let count = end
                .checked_sub(offset)
                .filter(|&x| x > 0 && x <= lengths[i] as usize)
                .ok_or_else(|| candle_core::Error::Msg("Invalid Neutrino2 token range".into()))?;
            let start = lengths[i] as usize - count;
            // Bound transient [tokens,8,2304] expert workspace independently of engine chunk size.
            for pos in (0..count).step_by(512) {
                let size = 512.min(count - pos);
                let output = self.sequence(
                    &ids.narrow(0, offset + pos, size)?,
                    cache,
                    id,
                    start + pos,
                    &tables[i],
                    hidden || pos + size < count,
                )?;
                if hidden || pos + size == count {
                    results.push(output)
                }
            }
            offset = end;
        }
        Tensor::cat(&results, 0)
    }
    pub fn forward(
        &self,
        ids: &Tensor,
        _: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        _: bool,
    ) -> Result<Tensor> {
        self.run(ids, caches, meta, false)
    }
    pub fn forward_embedding(
        &self,
        ids: &Tensor,
        _: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        _: bool,
    ) -> Result<Tensor> {
        self.run(ids, caches, meta, true)
    }
}

/// Model, content and message delimiters structure the generated turn. A
/// message can close before the model finishes sampling the turn.
#[derive(Default)]
pub(crate) struct MessageDecoder {
    thinking: bool,
    tool: bool,
}
impl MessageDecoder {
    pub(crate) fn push(&mut self, text: String) -> Option<String> {
        match text.as_str() {
            "<|message_model|>" | "<|content_text|>" | "<|content_model_end_sampling|>" => None,
            "<|content_thinking|>" => {
                self.thinking = true;
                Some("<think>".into())
            }
            "<|content_invoke_tool_json|>" => {
                self.tool = true;
                Some(text)
            }
            "<|end_message|>" if std::mem::take(&mut self.thinking) => Some("</think>".into()),
            "<|end_message|>" if !std::mem::take(&mut self.tool) => None,
            _ => Some(text),
        }
    }
}
