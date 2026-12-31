// src/models/qwen4.rs
// Qwen4 text decoder with hyper-connections, QSA attention, and GatedDeltaNet layers
use crate::models::layers::deltanet::GatedDeltaNet;
use crate::models::layers::distributed::{Comm, ReplicatedLinear, VocabParallelLinear};
use crate::models::layers::embedding::TokenEmbedding;
use crate::models::layers::linear::LinearX as Linear;
use crate::models::layers::mask::get_attention_causal_mask;
use crate::models::layers::mlp::MLP;
use crate::models::layers::moe::{
    FusedMoe, FusedMoeFp8, FusedMoeGGUF, FusedMoeISQ, FusedMoeMxfp4, FusedMoeNvfp4, FusedMoeWNA16,
};
use crate::models::layers::others::{rms_norm, token_embedding, NormX};
use crate::models::layers::qwen4::ple::PlePrefixState;
use crate::models::layers::qwen4::{Qwen4HyperConnection, Qwen4QSAAttention};
use crate::models::layers::rotary_emb::ScalingRotaryEmbedding;
use crate::models::layers::{logit_rows, VarBuilderX};
use crate::utils::config::Config;
use crate::utils::progress::ProgressLike;
use crate::utils::{
    resolve_qwen3_hybrid_config, resolve_qwen4_config, resolve_qwen4_layer_types, InputMetadataExt,
};
use attention_rs::mamba_cache::MambaCache;
use attention_rs::InputMetadata;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Module;
use either::Either;
use parking_lot::{RwLock, RwLockWriteGuard};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

// =============================================================================
// MoE dispatch (reused from qwen3_5_moe pattern)
// =============================================================================

enum MoeOrMlp {
    Dense(MLP),
    FusedMoe(FusedMoe),
    FusedMoeGGUF(FusedMoeGGUF),
    FusedMoeISQ(FusedMoeISQ),
    FusedMoeFp8(FusedMoeFp8),
    FusedMoeMxfp4(FusedMoeMxfp4),
    FusedMoeNvfp4(FusedMoeNvfp4),
    FusedMoeWNA16(FusedMoeWNA16),
}

impl MoeOrMlp {
    fn forward(&self, xs: &Tensor, is_prefill: bool) -> Result<Tensor> {
        match self {
            Self::Dense(m) => m.forward(xs),
            Self::FusedMoe(m) => m.forward(xs, is_prefill),
            Self::FusedMoeGGUF(m) => m.forward(xs, is_prefill),
            Self::FusedMoeISQ(m) => m.forward(xs, is_prefill),
            Self::FusedMoeFp8(m) => m.forward(xs, is_prefill),
            Self::FusedMoeMxfp4(m) => m.forward(xs, is_prefill),
            Self::FusedMoeNvfp4(m) => m.forward(xs, is_prefill),
            Self::FusedMoeWNA16(m) => m.forward(xs, is_prefill),
        }
    }
}

// =============================================================================
// Attention type: QSA sparse attention or GatedDeltaNet
// =============================================================================

enum Qwen4AttnType {
    QSAAttention(Qwen4QSAAttention),
    LinearAttention(GatedDeltaNet),
}

// =============================================================================
// Decoder layer: hyper-connection + hybrid attention + MoE
// =============================================================================

pub struct Qwen4DecoderLayer {
    attn: Qwen4AttnType,
    mlp: MoeOrMlp,
    shared_gate: Option<Linear>,
    shared_expert: Option<MLP>,
    attn_hyper_connection: Qwen4HyperConnection,
    mlp_hyper_connection: Qwen4HyperConnection,
    ple: Option<crate::models::layers::qwen4::Qwen4Ple>,
}

impl Qwen4DecoderLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vb: VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        qwen4: &crate::utils::Qwen4Config,
        layer_type: &str,
        layer_idx: usize,
        gdn_layer_idx: usize,
        dtype: DType,
    ) -> Result<Self> {
        let is_qvar_builder = vb.is_qvar_builder();
        let hc_count = qwen4.hc_count;
        let hidden_size = config.hidden_size;
        let hc_lowrank = qwen4.hc_lowrank;

        let attn_hyper_connection = Qwen4HyperConnection::new(
            vb.clone(),
            comm.clone(),
            hc_count,
            hidden_size,
            hc_lowrank,
            config.rms_norm_eps,
            dtype,
            true,
            if is_qvar_builder {
                "hc_attn"
            } else {
                "attn_hyper_connection"
            },
        )?;
        let mlp_hyper_connection = Qwen4HyperConnection::new(
            vb.clone(),
            comm.clone(),
            hc_count,
            hidden_size,
            hc_lowrank,
            config.rms_norm_eps,
            dtype,
            true,
            if is_qvar_builder {
                "hc_ffn"
            } else {
                "mlp_hyper_connection"
            },
        )?;

        let attn = if layer_type == "qwen_sparse_attention" {
            Qwen4AttnType::QSAAttention(Qwen4QSAAttention::new(
                if is_qvar_builder {
                    vb.clone()
                } else {
                    vb.pp("self_attn").clone()
                },
                comm.clone(),
                config,
                qwen4,
                dtype,
            )?)
        } else {
            Qwen4AttnType::LinearAttention(GatedDeltaNet::new(
                if is_qvar_builder {
                    vb.clone()
                } else {
                    vb.pp("linear_attn").clone()
                },
                comm.clone(),
                config,
                gdn_layer_idx,
                dtype,
            )?)
        };

        let moe_cfg = config
            .moe_cfg
            .as_ref()
            .filter(|moe_cfg| moe_cfg.num_experts.unwrap_or(0) > 0);
        let mlp = if moe_cfg.is_none() {
            MoeOrMlp::Dense(MLP::new(
                if is_qvar_builder {
                    vb.clone()
                } else {
                    vb.pp("mlp").clone()
                },
                comm.clone(),
                config.hidden_size,
                config.intermediate_size,
                &config.hidden_act,
                &config.quantization_config,
                &config.quant,
                false,
                dtype,
                "",
            )?)
        } else if is_qvar_builder {
            MoeOrMlp::FusedMoeGGUF(FusedMoeGGUF::new(config, vb.clone(), comm.clone(), dtype)?)
        } else if let Some(quant_config) = &config.quantization_config {
            if quant_config.quant_method == "fp8" {
                MoeOrMlp::FusedMoeFp8(FusedMoeFp8::new(
                    config,
                    vb.pp("mlp").clone(),
                    comm.clone(),
                    dtype,
                    quant_config,
                )?)
            } else if quant_config.quant_method == "mxfp4" {
                MoeOrMlp::FusedMoeMxfp4(FusedMoeMxfp4::new(
                    config,
                    vb.pp("mlp").clone(),
                    comm.clone(),
                    dtype,
                )?)
            } else if quant_config.quant_method == "nvfp4" {
                MoeOrMlp::FusedMoeNvfp4(FusedMoeNvfp4::new(
                    config,
                    vb.pp("mlp").clone(),
                    comm.clone(),
                    dtype,
                )?)
            } else if quant_config.is_compressed_tensors || quant_config.quant_method == "gptq" {
                MoeOrMlp::FusedMoeWNA16(FusedMoeWNA16::new(
                    config,
                    vb.pp("mlp").clone(),
                    comm.clone(),
                    dtype,
                    quant_config,
                )?)
            } else {
                panic!("Unsupported quant method for MoE (use unquantized, gguf, fp8, mxfp4 or nvfp4)!");
            }
        } else if config.quant.is_some() {
            MoeOrMlp::FusedMoeISQ(FusedMoeISQ::new(
                config,
                vb.pp("mlp").clone(),
                comm.clone(),
                dtype,
            )?)
        } else {
            MoeOrMlp::FusedMoe(FusedMoe::new(
                config,
                vb.pp("mlp").clone(),
                comm.clone(),
                dtype,
            )?)
        };

        let (shared_gate, shared_expert) = if let Some(intermediate_size) =
            moe_cfg.and_then(|moe_cfg| moe_cfg.shared_expert_intermediate_size)
        {
            if intermediate_size > 0 {
                let ws = match &vb.0 {
                    Either::Left(vb) => vb
                        .pp("mlp.shared_expert_gate")
                        .get((1, config.hidden_size), "weight")?,
                    Either::Right(vb) => {
                        let ws = vb
                            .pp("ffn_gate_inp_shexp")
                            .get((config.hidden_size,), "weight")?;
                        ws.dequantize(&vb.device())?
                            .reshape((1, config.hidden_size))?
                    }
                }
                .to_dtype(if config.quant.is_some() {
                    DType::F32
                } else {
                    dtype
                })?;
                let shared_gate = Linear::new(ws, None, &None)?;
                let mlp = if is_qvar_builder {
                    MLP::qwen4_shared_gguf(
                        &vb,
                        comm.clone(),
                        config.hidden_size,
                        intermediate_size,
                        dtype,
                    )?
                } else {
                    MLP::new(
                        vb.pp("mlp.shared_expert"),
                        comm.clone(),
                        config.hidden_size,
                        intermediate_size,
                        &config.hidden_act,
                        &config.quantization_config,
                        &config.quant,
                        false,
                        dtype,
                        "",
                    )?
                };
                (Some(shared_gate), Some(mlp))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        // PLE (Engram N-gram Embedding): injected at 1-based `ple_layer_ids`.
        let ple = qwen4.ple.as_ref().and_then(|ple_cfg| {
            let mut sorted_ids = ple_cfg.layer_ids.clone();
            sorted_ids.sort_unstable();
            sorted_ids.dedup();
            sorted_ids
                .iter()
                .position(|&id| id == layer_idx + 1)
                .map(|dense_id| (ple_cfg, dense_id))
        });
        let ple = match ple {
            Some((ple_cfg, dense_id)) => {
                let m = crate::models::layers::qwen4::Qwen4Ple::new(
                    vb.clone(),
                    config,
                    ple_cfg,
                    dense_id,
                    hc_count,
                    dtype,
                )?;
                crate::log_info!(
                    "Qwen4 PLE (n-gram embedding) enabled at layer {} (dense id {dense_id})",
                    layer_idx + 1
                );
                Some(m)
            }
            None => None,
        };

        Ok(Self {
            attn,
            mlp,
            shared_gate,
            shared_expert,
            attn_hyper_connection,
            mlp_hyper_connection,
            ple,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Vec<Tensor>>,
        positions: &Tensor,
        input_ids: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        mamba_cache: &mut MambaCache,
        seq_slots: &Tensor,
        rotary_emb: &Arc<ScalingRotaryEmbedding>,
        use_prepared_ple: bool,
        capture_attn_input: Option<&mut Vec<Tensor>>,
    ) -> Result<Tensor> {
        let use_prepared_ple = use_prepared_ple
            || input_metadata
                .flashinfer_metadata
                .as_ref()
                .is_some_and(|metadata| metadata.use_cuda_graph);
        // PLE adds its n-gram delta directly to the multi-stream HC state
        // before the attention hyper-connection read (reference ordering).
        let ple_xs;
        let xs = if let Some(ple) = &self.ple {
            let ple_delta = if use_prepared_ple {
                ple.forward_prepared(xs, seq_slots, input_metadata.is_mtp_verify)?
            } else {
                ple.forward(xs, input_ids, positions, input_metadata, seq_slots)?
            };
            ple_xs = (xs + ple_delta)?;
            &ple_xs
        } else {
            xs
        };
        let (attn_input, attn_hc_state) = self.attn_hyper_connection.read(xs)?;
        if let Some(taps) = capture_attn_input {
            taps.push(attn_input.clone());
        }
        let attn_output = match &self.attn {
            Qwen4AttnType::QSAAttention(qsa) => qsa.forward(
                &attn_input,
                rotary_emb,
                attention_mask,
                positions,
                cache,
                input_metadata,
                seq_slots,
            )?,
            Qwen4AttnType::LinearAttention(gdn) => {
                gdn.forward(&attn_input, mamba_cache, input_metadata, seq_slots)?
            }
        };
        let xs = self
            .attn_hyper_connection
            .write(&attn_output, &attn_hc_state)?;

        self.forward_mlp(&xs, input_metadata.moe_is_prefill())
    }

    fn forward_mlp(&self, xs: &Tensor, is_prefill: bool) -> Result<Tensor> {
        let (mlp_input, mlp_hc_state) = self.mlp_hyper_connection.read(xs)?;

        let shared_output = match (&self.shared_gate, &self.shared_expert) {
            (Some(gate), Some(expert)) => Some(expert.forward_gated(&mlp_input, gate)?),
            _ => None,
        };

        let mlp_output = self.mlp.forward(&mlp_input, is_prefill)?;
        let block_out = if let Some(shared_output) = shared_output {
            (mlp_output + shared_output)?
        } else {
            mlp_output
        };

        self.mlp_hyper_connection.write(&block_out, &mlp_hc_state)
    }

    pub fn is_qsa_attention(&self) -> bool {
        matches!(&self.attn, Qwen4AttnType::QSAAttention(_))
    }

    fn prepare_ple_graph_input(
        &self,
        input_ids: &[u32],
        positions: &[i64],
        slots: &[usize],
    ) -> Result<()> {
        if let Some(ple) = &self.ple {
            ple.prepare_graph_input(input_ids, positions, slots)?;
        }
        Ok(())
    }

    fn reset_ple_state(&self) -> Result<()> {
        if let Some(ple) = &self.ple {
            ple.reset_state()?;
        }
        Ok(())
    }

    fn release_ple_slot(&self, slot: usize) -> Result<()> {
        if let Some(ple) = &self.ple {
            ple.release_slot(slot)?;
        }
        Ok(())
    }
}

// =============================================================================
// Qwen4 Causal LM
// =============================================================================

pub struct Qwen4ForCausalLM {
    embed_tokens: TokenEmbedding,
    layers: Vec<Qwen4DecoderLayer>,
    hyper_connection_mixer: Qwen4HyperConnection,
    rotary_emb: Arc<ScalingRotaryEmbedding>,
    lm_head: VocabParallelLinear,
    mamba_cache: RwLock<MambaCache>,
    ple_prefixes: RwLock<HashMap<u64, Vec<PlePrefixState>>>,
    verify_taps: RwLock<Vec<(usize, Tensor)>>,
    device: Device,
    config: Config,
    dtype: DType,
    vocab_size: usize,
    is_qvar_builder: bool,
    hc_count: usize,
    hc_hidden_size: usize,
    /// Pre-allocated hidden state buffer for MTP speculative decoding (graph-safe).
    pub mtp_hidden_buffer: std::sync::Mutex<Option<Tensor>>,
}

impl Qwen4ForCausalLM {
    fn expand_hc_hidden(&self, xs: &Tensor) -> Result<Tensor> {
        let (seq_len, hidden) = xs.dims2()?;
        if hidden != self.config.hidden_size {
            candle_core::bail!(
                "Qwen4 expected hidden_size {}, got {}",
                self.config.hidden_size,
                hidden
            );
        }
        let xs = xs.reshape((seq_len, 1, hidden))?;
        xs.broadcast_as((seq_len, self.hc_count, hidden))?
            .flatten(1, 2)
    }

    fn collapse_hc_hidden(&self, xs: &Tensor) -> Result<Tensor> {
        let (collapsed, _) = self.hyper_connection_mixer.read(xs)?;
        Ok(collapsed)
    }

    fn resolve_seq_slots(
        &self,
        input_metadata: &InputMetadata,
        token_count: usize,
    ) -> Result<Tensor> {
        if let Some(slot_mapping) = &input_metadata.mamba_slot_mapping {
            if slot_mapping.dtype() != DType::I64 {
                candle_core::bail!(
                    "Qwen4 expects mamba_slot_mapping dtype I64, got {:?}",
                    slot_mapping.dtype()
                )
            }
            let slot_count = slot_mapping.dim(0)?;
            if slot_count == 0 {
                candle_core::bail!("Qwen4 received empty mamba_slot_mapping")
            }
            if !input_metadata.is_prefill && slot_count != token_count {
                candle_core::bail!(
                    "Qwen4 decode mamba_slot_mapping length mismatch: slots={} tokens={}",
                    slot_count,
                    token_count
                )
            }
            return Ok(slot_mapping.clone());
        }

        let sequence_ids = input_metadata
            .sequence_ids
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Qwen4 requires sequence_ids".into()))?;
        if sequence_ids.is_empty() {
            candle_core::bail!("Qwen4 received empty sequence_ids");
        }

        let slots = if input_metadata.is_prefill {
            self.ensure_mamba_slots_for_sequences(sequence_ids)?
        } else {
            self.get_mamba_slots_for_sequences(sequence_ids)?
        };
        if slots.is_empty() {
            candle_core::bail!("Qwen4 resolved empty mamba slots from sequence_ids");
        }
        if !input_metadata.is_prefill && slots.len() != token_count {
            candle_core::bail!(
                "Qwen4 decode mamba slot count mismatch: slots={} tokens={}",
                slots.len(),
                token_count
            );
        }

        let slots_i64 = slots.into_iter().map(|s| s as i64).collect::<Vec<_>>();
        let len = slots_i64.len();
        Tensor::from_vec(slots_i64, (len,), &self.device)
    }

    pub fn new(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        dtype: DType,
        is_rope_i: bool,
        device: &Device,
        progress_reporter: Arc<RwLock<Box<dyn ProgressLike>>>,
    ) -> Result<Self> {
        Self::new_with_prefix(
            vb,
            comm,
            config,
            dtype,
            is_rope_i,
            device,
            progress_reporter,
            None,
        )
    }

    pub fn new_with_prefix(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        dtype: DType,
        is_rope_i: bool,
        device: &Device,
        progress_reporter: Arc<RwLock<Box<dyn ProgressLike>>>,
        prefix: Option<String>,
    ) -> Result<Self> {
        let has_prefix = prefix.is_some();
        let mut prefix = prefix.unwrap_or("model.".to_string());
        let is_qvar_builder = vb.is_qvar_builder();
        // Multimodal Qwen4 checkpoints nest text weights under
        // `model.language_model.` — auto-detect that layout.
        if !is_qvar_builder
            && prefix == "model."
            && !vb.has_key("model.embed_tokens.weight")
            && vb.has_key("model.language_model.embed_tokens.weight")
        {
            prefix = "model.language_model.".to_string();
        }
        let gguf_prefix = if has_prefix {
            prefix.clone()
        } else {
            "".to_string()
        };
        let key_map: HashMap<&str, &str> = [
            ("embed_tokens", "token_embd"),
            ("lm_head", "output"),
            ("layers", "blk"),
        ]
        .iter()
        .cloned()
        .collect();
        let reporter = progress_reporter.clone();
        let tie_word_embeddings = if !is_qvar_builder
            && vb.has_key("embed_tokens.weight")
            && !vb.has_key(&format!("{}embed_tokens.weight", prefix))
        {
            crate::log_error!("This model does not support decoding!");
            prefix.clear();
            Some(true)
        } else {
            config.tie_word_embeddings
        };

        let mut model_config = config.clone();
        if model_config
            .architectures
            .as_ref()
            .is_none_or(|archs| !archs.iter().any(|a| crate::utils::is_qwen4_arch_name(a)))
        {
            model_config.architectures = Some(vec!["Qwen4ExpForCausalLM".to_string()]);
        }

        let qwen4 = resolve_qwen4_config(&model_config)?;
        let hc_count = qwen4.hc_count;
        let hc_hidden_size = hc_count * model_config.hidden_size;

        let (embed_tokens, vocab_size) = token_embedding(
            model_config.vocab_size,
            model_config.hidden_size,
            if is_qvar_builder {
                vb.pp(&format!("{}{}", gguf_prefix, key_map["embed_tokens"]))
            } else {
                vb.pp(&format!("{}embed_tokens", prefix))
            },
            dtype,
            &model_config.quantization_config,
        )?;

        let rotary_emb = Arc::new(ScalingRotaryEmbedding::new(
            if is_qvar_builder || model_config.higher_precision_required() {
                DType::F32
            } else {
                dtype
            },
            &model_config,
            &vb.device(),
            is_rope_i,
            model_config.rope_theta,
        )?);

        let layer_types = resolve_qwen4_layer_types(&model_config);

        let mut layers = Vec::new();
        let mut gdn_layer_idx = 0usize;

        for i in 0..model_config.num_hidden_layers {
            let layer_type = &layer_types[i];
            let current_gdn_idx = if layer_type == "linear_attention" {
                let idx = gdn_layer_idx;
                gdn_layer_idx += 1;
                idx
            } else {
                0
            };

            let layer = Qwen4DecoderLayer::new(
                vb.pp(format!(
                    "{}.{}",
                    if is_qvar_builder {
                        format!("{}{}", gguf_prefix, key_map["layers"])
                    } else {
                        format!("{}layers", prefix)
                    },
                    i
                )
                .as_str()),
                comm.clone(),
                &model_config,
                &qwen4,
                layer_type,
                i,
                current_gdn_idx,
                dtype,
            )?;
            layers.push(layer);
            reporter.write().set_progress(i + 1);
        }

        let num_gdn_layers = gdn_layer_idx;

        let mixer_prefix = if is_qvar_builder {
            "output_hc".to_string()
        } else {
            format!("{}hyper_connection_mixer", prefix)
        };
        let hyper_connection_mixer = Qwen4HyperConnection::new(
            vb.clone(),
            comm.clone(),
            hc_count,
            model_config.hidden_size,
            qwen4.hc_lowrank,
            model_config.rms_norm_eps,
            dtype,
            false,
            &mixer_prefix,
        )?;

        let lm_head_vb = if tie_word_embeddings.is_some_and(|x| x) {
            if is_qvar_builder {
                vb.pp(&format!("{}{}", gguf_prefix, key_map["embed_tokens"]))
            } else {
                vb.pp(&format!("{}embed_tokens", prefix))
            }
        } else if is_qvar_builder {
            vb.pp(key_map["lm_head"])
        } else {
            vb.pp("lm_head")
        };
        let lm_head = VocabParallelLinear::load_head(
            model_config.hidden_size,
            vocab_size,
            lm_head_vb,
            comm.clone(),
            &model_config.quantization_config,
            tie_word_embeddings
                .is_some_and(|x| x)
                .then_some(&embed_tokens),
            dtype,
        )?;

        let hybrid = resolve_qwen3_hybrid_config(&model_config);
        let world_size = comm.world_size();
        let num_v_heads = hybrid.num_v_heads;
        let num_k_heads = hybrid.num_k_heads;
        if num_v_heads % world_size != 0 || num_k_heads % world_size != 0 {
            candle_core::bail!(
                "linear attention heads must be divisible by tensor parallel world_size (num_v_heads={}, num_k_heads={}, world_size={})",
                num_v_heads,
                num_k_heads,
                world_size
            );
        }
        let num_v_heads = num_v_heads / world_size;
        let num_k_heads = num_k_heads / world_size;
        let key_head_dim = hybrid.key_head_dim;
        let value_head_dim = hybrid.value_head_dim;
        let conv_kernel_size = hybrid.conv_kernel_size;
        let d_conv = num_k_heads * key_head_dim * 2 + num_v_heads * value_head_dim;
        let max_batch_size = 1;

        let mamba_cache = if num_gdn_layers > 0 {
            MambaCache::new(
                num_gdn_layers,
                max_batch_size,
                d_conv,
                conv_kernel_size,
                num_v_heads,
                key_head_dim,
                value_head_dim,
                DType::F32,
                DType::F32,
                device,
            )?
        } else {
            MambaCache::new(0, 1, 1, 2, 1, 1, 1, DType::F32, DType::F32, device)?
        };

        Ok(Self {
            embed_tokens,
            layers,
            hyper_connection_mixer,
            rotary_emb,
            lm_head,
            mamba_cache: RwLock::new(mamba_cache),
            ple_prefixes: RwLock::new(HashMap::new()),
            verify_taps: RwLock::new(Vec::new()),
            device: device.clone(),
            config: model_config,
            dtype,
            vocab_size,
            is_qvar_builder,
            hc_count,
            hc_hidden_size,
            mtp_hidden_buffer: std::sync::Mutex::new(None),
        })
    }

    pub fn embed_forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.embed_tokens.forward(xs)?;
        if self.is_qvar_builder {
            xs.to_dtype(self.dtype)
        } else if self.config.quant.is_some() && xs.dtype() != DType::F32 {
            xs.to_dtype(DType::F32)
        } else {
            Ok(xs)
        }
    }

    pub(crate) fn token_embedding(&self) -> &TokenEmbedding {
        &self.embed_tokens
    }

    pub fn embed_weight(&self) -> &Tensor {
        self.embed_tokens
            .dense_weight()
            .expect("failed to materialize token embeddings")
    }

    pub fn take_last_hidden_for_mtp(&self) -> Option<Tensor> {
        let guard = self.mtp_hidden_buffer.lock().ok()?;
        let buf = guard.as_ref()?;
        buf.get(0).ok()
    }

    pub fn preallocate_mtp_hidden_buffer(&self, max_batch_size: usize) -> Result<()> {
        let buf = Tensor::zeros(
            (max_batch_size, self.hc_hidden_size),
            self.dtype,
            &self.device,
        )?;
        if let Ok(mut guard) = self.mtp_hidden_buffer.lock() {
            *guard = Some(buf);
        }
        Ok(())
    }

    pub fn forward_with_hidden(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
    ) -> Result<(Tensor, Tensor)> {
        let mut none_layers = None;
        let hidden = self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            &None,
            &None,
            true,
            None,
            &mut none_layers,
            false,
        )?;
        let logits = if self.is_qvar_builder {
            self.lm_head.forward(&hidden)?
        } else {
            self.lm_head
                .forward(&hidden.to_dtype(self.dtype)?)?
                .to_dtype(DType::F32)?
        };
        Ok((logits, hidden))
    }

    pub fn forward_lm_head(&self, hidden: &Tensor) -> Result<Tensor> {
        if self.is_qvar_builder {
            self.lm_head.forward(hidden)
        } else {
            self.lm_head
                .forward(&hidden.to_dtype(self.dtype)?)?
                .to_dtype(DType::F32)
        }
    }

    fn forward_inner(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
        visual_pos_masks: &Option<Tensor>,
        deepstack_visual_embeds: &Option<Vec<Tensor>>,
        return_hidden: bool,
        collect_layer_ids: Option<&[usize]>,
        collected_layers: &mut Option<Vec<Tensor>>,
        use_prepared_ple: bool,
    ) -> Result<Tensor> {
        let seqlens = input_metadata.seqlens.clone().unwrap_or_default();
        let attention_mask = get_attention_causal_mask(
            &self.device,
            self.dtype,
            positions,
            seqlens.clone(),
            self.config.sliding_window,
            input_metadata.is_prefill && !input_metadata.is_mtp_verify,
        );

        let embed = if embeded_inputs {
            input_ids.to_owned()
        } else {
            self.embed_forward(input_ids)?
        };
        let mut xs = self.expand_hc_hidden(&embed)?;

        if collect_layer_ids.is_some() {
            *collected_layers = Some(vec![embed]);
        }

        let mut kv_cache_idx = 0usize;
        let seq_slots = self.resolve_seq_slots(input_metadata, xs.dim(0)?)?;
        let mut mamba_cache = self.mamba_cache.write();

        for (i, layer) in self.layers.iter().enumerate() {
            let cache = if layer.is_qsa_attention() {
                if let Some(kv_caches) = kv_caches {
                    let c = &kv_caches[kv_cache_idx];
                    kv_cache_idx += 1;
                    Some((&c.0, &c.1))
                } else {
                    None
                }
            } else {
                None
            };

            // Layer N's DFlash tap is the mixed attention input of layer N+1.
            // The raw residual carries hc_count streams, not a single hidden vector.
            let capture = collected_layers
                .as_mut()
                .filter(|_| i > 0 && collect_layer_ids.is_some_and(|ids| ids.contains(&(i - 1))));
            xs = layer.forward(
                &xs,
                attention_mask.as_ref(),
                positions,
                input_ids,
                cache,
                input_metadata,
                &mut mamba_cache,
                &seq_slots,
                &self.rotary_emb,
                use_prepared_ple,
                capture,
            )?;

            if let (Some(pos_mask), Some(deepstacks)) = (visual_pos_masks, deepstack_visual_embeds)
            {
                use crate::models::layers::deepstack::ApplyDeepStack;
                if i < deepstacks.len() {
                    xs = xs.apply_deep_stack(pos_mask, &deepstacks[i])?;
                }
            }
        }

        if let Some(ids) = collect_layer_ids {
            // The last layer has no successor, so use the final mixer for its tap.
            let logits_xs = if ids.last().is_some_and(|&id| id + 1 == self.layers.len()) {
                let mixed = self.collapse_hc_hidden(&xs)?;
                if let Some(taps) = collected_layers {
                    taps.push(mixed.clone());
                }
                logit_rows(&mixed, &seqlens, input_metadata.is_mtp_verify)?
            } else {
                self.collapse_hc_hidden(&logit_rows(&xs, &seqlens, input_metadata.is_mtp_verify)?)?
            };
            return self.forward_lm_head(&logits_xs);
        }

        if !return_hidden {
            xs = logit_rows(&xs, &seqlens, input_metadata.is_mtp_verify)?;
        }

        if return_hidden {
            return self.collapse_hc_hidden(&xs)?.to_dtype(DType::F32);
        }

        if !input_metadata.is_prefill && !input_metadata.is_mtp_verify {
            if let Some(buf) = self.mtp_hidden_buffer.lock().unwrap().as_ref() {
                buf.narrow(0, 0, xs.dim(0)?)?
                    .copy_(&xs.to_dtype(buf.dtype())?, 0)?;
            }
        }

        let xs = self.collapse_hc_hidden(&xs)?;
        if self.is_qvar_builder {
            self.lm_head.forward(&xs)
        } else {
            self.lm_head
                .forward(&xs.to_dtype(self.dtype)?)?
                .to_dtype(DType::F32)
        }
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
    ) -> Result<Tensor> {
        let mut none_layers = None;
        self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            &None,
            &None,
            false,
            None,
            &mut none_layers,
            false,
        )
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn allocate_verify_taps(&self, ids: &[usize], width: usize) -> Result<()> {
        let mut taps = self.verify_taps.write();
        for &id in ids {
            taps.push((
                id,
                Tensor::zeros((width, self.config.hidden_size), self.dtype, &self.device)?,
            ));
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn verify_hiddens(&self, width: usize) -> Result<Vec<Tensor>> {
        self.verify_taps
            .read()
            .iter()
            .map(|(_, t)| t.narrow(0, 0, width))
            .collect()
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn prepare_verify_graph(
        &self,
        seq: usize,
        tokens: &[u32],
        start: usize,
    ) -> Result<()> {
        let slot = self.get_mamba_slots_for_sequences(&[seq])?[0];
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple.prepare_verify_graph(tokens, start, slot)?;
            }
            if let Qwen4AttnType::QSAAttention(qsa) = &layer.attn {
                qsa.prepare_verify_graph()?;
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn commit_graph_ple(&self, seq: usize, keep: usize) -> Result<()> {
        let slot = self.get_mamba_slots_for_sequences(&[seq])?[0];
        for ple in self.layers.iter().filter_map(|l| l.ple.as_ref()) {
            ple.rollback_verify(slot, keep)?;
        }
        Ok(())
    }

    /// CUDA graph decode entry point. PLE's host lookup has been prepared into
    /// stable device buffers before the graph is replayed.
    pub fn forward_graph(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
    ) -> Result<Tensor> {
        if input_metadata.is_mtp_verify {
            let taps = self.verify_taps.read();
            if taps.is_empty() {
                // Built-in MTP verifies logits only. There are no DFlash2 layer taps.
                return self.forward_inner(
                    input_ids,
                    positions,
                    kv_caches,
                    input_metadata,
                    embeded_inputs,
                    &None,
                    &None,
                    false,
                    None,
                    &mut None,
                    true,
                );
            }
            let ids = taps.iter().map(|(id, _)| *id).collect::<Vec<_>>();
            let mut collected = None;
            let logits = self.forward_inner(
                input_ids,
                positions,
                kv_caches,
                input_metadata,
                embeded_inputs,
                &None,
                &None,
                false,
                Some(&ids),
                &mut collected,
                true,
            )?;
            let rows = collected.unwrap_or_default();
            if rows.len() != taps.len() + 1 {
                candle_core::bail!("Missing Qwen4 DFlash2 graph taps");
            }
            for ((_, dst), src) in taps.iter().zip(&rows[1..]) {
                dst.narrow(0, 0, src.dim(0)?)?
                    .copy_(&src.to_dtype(dst.dtype())?, 0)?;
            }
            return Ok(logits);
        }
        if input_metadata.is_prefill {
            candle_core::bail!("Qwen4 graph entry point is only valid for decode");
        }
        let mut none_layers = None;
        self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            &None,
            &None,
            false,
            None,
            &mut none_layers,
            true,
        )
    }

    pub fn forward_embedding(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
    ) -> Result<Tensor> {
        let mut none_layers = None;
        self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            &None,
            &None,
            true,
            None,
            &mut none_layers,
            false,
        )
    }

    pub fn forward_collecting_layers(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
        target_layer_ids: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let mut collected_layers = None;
        let logits = self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            &None,
            &None,
            false,
            Some(target_layer_ids),
            &mut collected_layers,
            false,
        )?;
        Ok((logits, collected_layers.unwrap_or_default()))
    }

    pub fn forward_with_deepstack(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
        visual_pos_masks: &Option<Tensor>,
        deepstack_visual_embeds: &Option<Vec<Tensor>>,
    ) -> Result<Tensor> {
        let mut none_layers = None;
        self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            visual_pos_masks,
            deepstack_visual_embeds,
            false,
            None,
            &mut none_layers,
            false,
        )
    }

    pub fn lm_head_forward(&self, hidden: &Tensor) -> Result<Tensor> {
        if self.is_qvar_builder {
            self.lm_head.forward(hidden)
        } else {
            self.lm_head
                .forward(&hidden.to_dtype(self.dtype)?)?
                .to_dtype(DType::F32)
        }
    }

    pub fn get_vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn release_sequence_state(&self, sequence_id: usize) {
        let slot = self
            .mamba_cache
            .read()
            .get_slots_for_sequences(&[sequence_id])
            .ok()
            .and_then(|slots| slots.first().copied());
        if let Some(slot) = slot {
            for layer in &self.layers {
                if let Err(error) = layer.release_ple_slot(slot) {
                    crate::log_error!(
                        "Failed to release Qwen4 PLE state for sequence {sequence_id}, slot {slot}: {error}"
                    );
                }
            }
        }
        self.mamba_cache.write().free_slot(sequence_id);
    }

    pub fn ensure_mamba_slots_for_sequences(&self, sequence_ids: &[usize]) -> Result<Vec<usize>> {
        self.mamba_cache
            .write()
            .ensure_slots_for_sequences(sequence_ids)
    }

    pub fn get_mamba_slots_for_sequences(&self, sequence_ids: &[usize]) -> Result<Vec<usize>> {
        self.mamba_cache
            .write()
            .get_slots_for_sequences(sequence_ids)
    }

    /// The GDN state pool base tensors (layer-major conv + rec). The empty vec
    /// when the model has no GDN layers.
    pub fn gdn_pool_bases(&self) -> Vec<Tensor> {
        self.mamba_cache.read().gdn_pool_bases()
    }

    /// The per-seq GDN state byte ranges into the `gdn_pool_bases` pools. The
    /// empty vec when the model has no GDN layers or the seq has no slot.
    pub fn gdn_pool_ranges(&self, seq_id: usize) -> Vec<attention_rs::GdnPoolRange> {
        let cache = self.mamba_cache.read();
        match cache.get_slots_for_sequences(&[seq_id]) {
            Ok(slots) if !slots.is_empty() => cache.gdn_pool_ranges(slots[0]),
            Ok(_) => Vec::new(),
            Err(e) => {
                crate::log_error!("gdn_pool_ranges: seq {} has no slot: {}", seq_id, e);
                Vec::new()
            }
        }
    }

    /// Write received GDN state bytes into the local pool at the seq's slot.
    pub fn gdn_write_slot_bytes(&self, seq_id: usize, range_bytes: &[Vec<u8>]) -> Result<()> {
        let mut cache = self.mamba_cache.write();
        let slots = cache.ensure_slots_for_sequences(&[seq_id])?;
        let slot = slots[0];
        cache.write_gdn_slot_bytes(slot, range_bytes)
    }

    /// Write received GDN state blobs (self-describing per-slot tensors) into
    /// the seq's local pool slot via the batched setters.
    pub fn gdn_write_slot_blobs(
        &self,
        seq_id: usize,
        blobs: &[crate::transfer::KvTensorBlob],
    ) -> Result<()> {
        if blobs.is_empty() {
            return Ok(());
        }
        let mut cache = self.mamba_cache.write();
        let slots = cache.ensure_slots_for_sequences(&[seq_id])?;
        let slot = slots[0];
        let slot_t = Tensor::from_vec(vec![slot as i64], (1,), &self.device)?;
        for (i, blob) in blobs.iter().enumerate() {
            let layer = i / 2;
            if layer >= cache.num_gdn_layers() {
                break;
            }
            let t = blob.to_cpu_tensor()?.to_device(cache.conv_state(layer).device())?;
            if i % 2 == 0 {
                cache.set_batch_conv_state(layer, &slot_t, &t.unsqueeze(0)?)?;
            } else {
                cache.set_batch_recurrent_state(layer, &slot_t, &t.unsqueeze(0)?)?;
            }
        }
        Ok(())
    }

    pub fn prepare_graph_ple_inputs(
        &self,
        input_ids: &[u32],
        positions: &[i64],
        sequence_ids: &[usize],
    ) -> Result<()> {
        if !self.layers.iter().any(|layer| layer.ple.is_some()) {
            return Ok(());
        }
        if input_ids.len() != positions.len() || input_ids.len() != sequence_ids.len() {
            candle_core::bail!("Qwen4 graph PLE input lengths do not match");
        }
        let slots = self.get_mamba_slots_for_sequences(sequence_ids)?;
        for layer in &self.layers {
            layer.prepare_ple_graph_input(input_ids, positions, &slots)?;
        }
        Ok(())
    }

    pub fn reset_ple_state(&self) -> Result<()> {
        for layer in &self.layers {
            layer.reset_ple_state()?;
        }
        Ok(())
    }

    pub fn lock_mamba_cache_for_graph(&self) -> RwLockWriteGuard<'_, MambaCache> {
        self.mamba_cache.write()
    }

    pub fn preallocate_mamba_cache(&self, max_num_seqs: usize) -> Result<()> {
        self.mamba_cache.write().reserve_capacity(max_num_seqs)?;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple.preallocate_state(max_num_seqs)?;
            }
        }
        Ok(())
    }

    pub fn set_mamba_prefix_cache_capacity(&self, capacity: usize) {
        let mut cache = self.mamba_cache.write();
        cache.set_prefix_cache_capacity(capacity);
        self.ple_prefixes
            .write()
            .retain(|hash, _| cache.has_prefix_state(*hash));
    }

    pub fn capture_mamba_prefix_state(
        &self,
        seq_id: usize,
        hash: u64,
        preserve: bool,
    ) -> Result<bool> {
        let mut cache = self.mamba_cache.write();
        let Some(slot) = cache.get_slot(seq_id) else {
            return Ok(false);
        };
        let snapshots = self
            .layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .map(|ple| ple.capture_prefix(slot))
            .collect::<Result<Vec<_>>>()?;
        if !cache.capture_prefix_state(seq_id, hash, preserve)? {
            return Ok(false);
        }
        let mut prefixes = self.ple_prefixes.write();
        prefixes.retain(|hash, _| cache.has_prefix_state(*hash));
        prefixes.insert(hash, snapshots);
        Ok(true)
    }

    pub fn has_mamba_prefix_state(&self, hash: u64) -> bool {
        self.mamba_cache.read().has_prefix_state(hash)
            && self.ple_prefixes.read().contains_key(&hash)
    }

    pub fn remove_mamba_prefix_state(&self, hash: u64) -> bool {
        let mut cache = self.mamba_cache.write();
        let existed = cache.has_prefix_state(hash);
        cache.remove_prefix_state(hash);
        self.ple_prefixes.write().remove(&hash);
        existed
    }

    pub fn restore_mamba_prefix_state(&self, seq_id: usize, hash: u64) -> Result<bool> {
        let mut cache = self.mamba_cache.write();
        let prefixes = self.ple_prefixes.read();
        let (Some(slot), Some(snapshots)) = (cache.get_slot(seq_id), prefixes.get(&hash)) else {
            return Ok(false);
        };
        if !cache.restore_prefix_state(seq_id, hash)? {
            return Ok(false);
        }
        for (ple, state) in self
            .layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .zip(snapshots)
        {
            ple.restore_prefix(slot, state)?;
        }
        Ok(true)
    }

    pub fn mtp_rollback_mamba(&self, seq_id: usize, keep_tokens: usize) -> Result<bool> {
        self.mtp_rollback_mamba_at(seq_id, keep_tokens, 0)
    }

    pub fn mtp_rollback_mamba_at(
        &self,
        seq_id: usize,
        keep_tokens: usize,
        snapshot_offset: usize,
    ) -> Result<bool> {
        let mut mamba_cache = self.mamba_cache.write();

        let slot = mamba_cache.get_slots_for_sequences(&[seq_id])?[0];
        #[cfg(feature = "cuda")]
        let restored = if self.device.is_cuda() && keep_tokens > 0 {
            let snapshots = self
                .layers
                .iter()
                .filter_map(|layer| match &layer.attn {
                    Qwen4AttnType::LinearAttention(gdn) => Some(gdn.verify_snapshots()),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>();
            match (snapshots, snapshot_offset.checked_add(keep_tokens - 1)) {
                (Some(layers), Some(index)) => {
                    attention_rs::gdn::try_restore_rows(&mut mamba_cache, &layers, slot, index)?
                }
                _ => false,
            }
        } else {
            false
        };
        #[cfg(not(feature = "cuda"))]
        let restored = false;
        let seq_slots = (!restored)
            .then(|| Tensor::new(&[slot as i64], &self.device))
            .transpose()?;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple.rollback_verify(slot, keep_tokens)?;
            }
            match &layer.attn {
                Qwen4AttnType::LinearAttention(gdn) => {
                    if let Some(slots) = &seq_slots {
                        gdn.rollback_mtp_verify_at(
                            &mut mamba_cache,
                            slots,
                            keep_tokens,
                            snapshot_offset,
                        )?;
                    }
                }
                Qwen4AttnType::QSAAttention(qsa) => {
                    qsa.rollback_verify(slot, keep_tokens, snapshot_offset)?
                }
            }
        }
        Ok(true)
    }

    pub fn reset_mamba_cache(&self) -> Result<()> {
        self.mamba_cache.write().reset_all()?;
        self.ple_prefixes.write().clear();
        self.reset_ple_state()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

#[test]
fn dflash_verify_preserves_all_rows_for_acceptance_and_continuation() -> Result<()> {
    use crate::speculative::verify_draft_greedy;
    let logits = Tensor::new(&[[0f32, 1.], [1., 0.], [0., 1.], [1., 0.]], &Device::Cpu)?;
    let prefill = logit_rows(&logits, &[2, 4], false)?;
    assert_eq!(prefill.to_vec2::<f32>()?, [vec![1., 0.], vec![1., 0.]]);
    let verify = logit_rows(&logits, &[4], true)?;
    for (tokens, accepted, next) in [([0, 0, 1], 0, 1), ([1, 1, 1], 1, 0), ([1, 0, 1], 3, 0)] {
        let result = verify_draft_greedy(&verify, &tokens)?;
        assert_eq!(result.num_accepted, accepted);
        assert_eq!(result.continuation_token, next);
    }
    assert_eq!(logit_rows(&logits, &[2, 2], true)?.dims(), &[4, 2]);
    Ok(())
}

/// Qwen4 carries all residual streams between MTP steps. Only the LM head
/// receives the mixed, single-stream representation.
pub(crate) struct Qwen4MtpHead {
    hidden_norm: NormX,
    embedding_norm: NormX,
    hidden_proj: ReplicatedLinear,
    embedding_proj: ReplicatedLinear,
    layer: Qwen4DecoderLayer,
    mixer: Qwen4HyperConnection,
    rotary_emb: Arc<ScalingRotaryEmbedding>,
    streams: usize,
    width: usize,
    dtype: DType,
}

impl Qwen4MtpHead {
    pub(crate) fn new(model: &Qwen4ForCausalLM, vb: &VarBuilderX, comm: Rc<Comm>) -> Result<Self> {
        if vb.is_qvar_builder() {
            candle_core::bail!("Qwen4 built-in MTP requires safetensors");
        }
        let vb = vb.pp("mtp");
        let mut config = model.config.clone();
        // The MTP experts can be unquantized even when the backbone is NVFP4.
        config.quant = None;
        config.quantization_config =
            crate::models::qwen3_5_mtp::head_quant_config(&vb, config.quantization_config.as_ref());
        let mut qwen4 = resolve_qwen4_config(&config)?;
        qwen4.ple = None;
        let streams = qwen4.hc_count;
        let width = config.hidden_size;
        let dtype = model.dtype;
        let norm = |name, size| rms_norm(size, config.rms_norm_eps, vb.pp(name), DType::F32, true);
        let proj =
            |name| ReplicatedLinear::load_no_bias(width, width, vb.pp(name), &None, &None, dtype);
        Ok(Self {
            hidden_norm: norm("pre_fc_norm_hidden", streams * width)?,
            embedding_norm: norm("pre_fc_norm_embedding", width)?,
            hidden_proj: proj("fc_hidden")?,
            embedding_proj: proj("fc_embedding")?,
            layer: Qwen4DecoderLayer::new(
                vb.pp("layers.0"),
                comm.clone(),
                &config,
                &qwen4,
                "qwen_sparse_attention",
                0,
                0,
                dtype,
            )?,
            mixer: Qwen4HyperConnection::new(
                vb.clone(),
                comm,
                streams,
                width,
                qwen4.hc_lowrank,
                config.rms_norm_eps,
                dtype,
                false,
                "hyper_connection_mixer",
            )?,
            rotary_emb: model.rotary_emb.clone(),
            streams,
            width,
            dtype,
        })
    }

    pub(crate) fn forward_step(
        &self,
        hidden: &Tensor,
        embedding: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let h = self.hidden_norm.forward(hidden)?.to_dtype(self.dtype)?;
        let e = self
            .embedding_norm
            .forward(embedding)?
            .to_dtype(self.dtype)?;
        let h = self
            .hidden_proj
            .forward(&h.reshape((self.streams, self.width))?)?;
        let e = self.embedding_proj.forward(&e)?;
        let xs = mtp_merge_streams(&h, &e)?;
        let (input, state) = self.layer.attn_hyper_connection.read(&xs)?;
        let Qwen4AttnType::QSAAttention(qsa) = &self.layer.attn else {
            candle_core::bail!("Qwen4 MTP requires an attention layer");
        };
        let rope: Arc<dyn crate::models::layers::rotary_emb::ApplyRotaryEmbedding> =
            self.rotary_emb.clone();
        let out = qsa.forward_single_token_no_cache(&input, &rope, positions)?;
        let xs = self.layer.attn_hyper_connection.write(&out, &state)?;
        let next = self.layer.forward_mlp(&xs, false)?;
        let (mixed, _) = self.mixer.read(&next)?;
        Ok((mixed, next))
    }
}

/// Each stream has its own projected hidden row and shares one token embedding.
fn mtp_merge_streams(hidden: &Tensor, embedding: &Tensor) -> Result<Tensor> {
    let (streams, width) = hidden.dims2()?;
    if embedding.dims2()? != (1, width) {
        candle_core::bail!("Expected one Qwen4 MTP embedding of width {width}");
    }
    hidden
        .broadcast_add(embedding)?
        .reshape((1, streams * width))
}

#[test]
fn qwen4_mtp_preserves_all_four_residual_streams() -> Result<()> {
    let hidden = Tensor::arange(0u32, 8192, &Device::Cpu)?
        .to_dtype(DType::F32)?
        .reshape((4, 2048))?;
    let embedding = Tensor::ones((1, 2048), DType::F32, &Device::Cpu)?;
    let merged = mtp_merge_streams(&hidden, &embedding)?;
    assert_eq!(merged.dims(), &[1, 8192]);
    assert_eq!(
        merged.get(0)?.to_vec1::<f32>()?,
        (1..=8192).map(|n| n as f32).collect::<Vec<_>>()
    );
    assert!(mtp_merge_streams(&hidden, &merged).is_err());
    Ok(())
}
