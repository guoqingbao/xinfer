use crate::models::gemma3::Gemma3ForConditionalGeneration;
use crate::models::gemma4::Gemma4ForCausalLM;
use crate::models::hy_v4_flash::HyV4FlashForConditionalGeneration;
use crate::models::muse_glimmer::MuseGlimmerForConditionalGeneration;
use crate::models::neutrino2::Neutrino2;
// src/core/runner.rs
use crate::models::layers::distributed::Comm;
use crate::models::layers::linear::set_linear_is_prefill;
use crate::models::layers::VarBuilderX;
use crate::models::qwen3_5_mtp::Qwen3_5MtpHead;
use crate::server::EmbeddingStrategy;
use crate::speculative::mtp::MtpHead;
use crate::transfer::Transfer;
use crate::transfer::{swap::SwapState, DispatchDecision, GdnStateRef, ShipInstruction, ShipSource, gdn_range_blobs_to_cpu};
use crate::utils::env::{disagpd_debug, pd_debug, pd_ship_wait_ms};
#[cfg(all(feature = "cuda", feature = "graph"))]
use crate::utils::graph::{
    planned_graph_capture_batches, CudaGraphFn, CudaGraphWrapper, GraphCapturer, ModelFn,
};
use crate::utils::guidance::ParserFactory;
use crate::utils::guided_decoding::{GuidedDecoding, GuidedDecodingRequest};
use crate::utils::image::compute_image_slice;
use crate::utils::logits_processor::{LogitsProcessor, Sampling};
use crate::utils::progress::ProgressLike;
#[cfg(feature = "flashinfer")]
use crate::utils::FlashInferKvParams;
use crate::utils::{CpuKvCache, GpuKvCache};
use crate::{
    core::sequence::{DecodeSequence, Sequence, ToDecodeInput},
    models::deepseek3::DeepSeekForCausalLM,
    models::deepseek4::DeepSeekV4ForCausalLM,
    models::glm4::GLM4ForCausalLM,
    models::glm4_moe::GLM4MoEForCausalLM,
    models::glm4_moe_lite::GLM4MoeLiteForCausalLM,
    models::llama::LLaMaForCausalLM,
    models::llama4::LLama4ForConditionalGeneration,
    models::minimax::MiniMaxForCausalLM,
    models::mistral3_vl::Mistral3ForConditionalGeneration,
    models::phi4::Phi4ForCausalLM,
    models::qwen3::Qwen3ForCausalLM,
    models::qwen3_5::Qwen3_5ForCausalLM,
    models::qwen3_5_moe::Qwen3_5MoEForCausalLM,
    models::qwen3_moe::Qwen3MoEForCausalLM,
    models::qwen3_vl::Qwen3VLForConditionalGeneration,
    models::qwen4::Qwen4ForCausalLM,
    utils::config::{Config, EngineConfig, ModelType, SamplingParams},
    utils::kvcache_allocator::{hybrid_mamba_graph_capture_max_batch, KVCacheAllocator},
};
use attention_rs::cache;
#[cfg(feature = "flashinfer")]
use attention_rs::FlashInferMetadata;
use attention_rs::InputMetadata;
use candle_core::{DType, Device, Result, Tensor, D};
use interprocess::local_socket::Stream as LocalStream;
use parking_lot::RwLock;
use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard};

/// Resolved settings for a single sampling row.
#[derive(Clone, Debug)]
pub struct CachedSamplingParams {
    pub sampling: Sampling,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
}

impl CachedSamplingParams {
    fn resolve(
        params: &SamplingParams,
        cfg: Option<&crate::utils::config::GenerationConfig>,
    ) -> Self {
        let sampling = if params.temperature.is_some()
            || params.top_k.is_some_and(|k| k > 0)
            || params.top_p.is_some_and(|p| p > 0. && p < 1.)
        {
            LogitsProcessor::get_strategy(params.temperature, params.top_k, params.top_p)
        } else if let Some(cfg) = cfg
            .filter(|cfg| cfg.temperature.is_some() && (cfg.top_k.is_some() || cfg.top_p.is_some()))
        {
            LogitsProcessor::get_strategy(cfg.temperature, cfg.top_k, cfg.top_p)
        } else {
            Sampling::TopKThenTopP {
                k: 32,
                p: 0.95,
                temperature: 0.7,
            }
        };
        Self {
            sampling,
            frequency_penalty: params
                .frequency_penalty
                .or_else(|| cfg.and_then(|c| c.frequency_penalty)),
            presence_penalty: params
                .presence_penalty
                .or_else(|| cfg.and_then(|c| c.presence_penalty)),
        }
    }

    fn has_penalty(&self) -> bool {
        self.frequency_penalty.unwrap_or_default() != 0.
            || self.presence_penalty.unwrap_or_default() != 0.
    }
}

// Deliberate warmup: retain one extra token to distinguish exactly 128
// generated tokens from a full sliding window after warmup.
const PENALTY_WINDOW: usize = 128;

#[derive(Default)]
struct PenaltyHistory(VecDeque<u32>);

impl PenaltyHistory {
    fn push(&mut self, token: u32) {
        if self.0.len() > PENALTY_WINDOW {
            self.0.pop_front();
        }
        self.0.push_back(token);
    }

    fn context(&self) -> Vec<u32> {
        if self.0.len() <= PENALTY_WINDOW {
            Vec::new()
        } else {
            self.0.iter().skip(1).copied().collect()
        }
    }
}

fn append_prefill_slots(slots: &mut Vec<i64>, seq: &Sequence, count: usize) -> Result<()> {
    let mut pos = seq.num_cached_tokens;
    let end = pos + count;
    while pos < end {
        let page = seq.block_table.get(pos / seq.block_size).ok_or_else(|| {
            candle_core::Error::msg(format!(
                "Missing KV block for sequence {} at position {pos}",
                seq.id
            ))
        })?;
        let offset = pos % seq.block_size;
        let n = (seq.block_size - offset).min(end - pos);
        let start = i64::from(*page) * seq.block_size as i64 + offset as i64;
        slots.extend(start..start + n as i64);
        pos += n;
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub enum Seqs<'a> {
    SeqRefs(&'a [&'a Sequence]),
    DecodeVec(&'a Vec<DecodeSequence>),
}

fn sampling_params_for_batch_index<'a>(seqs: &'a Seqs<'a>, index: usize) -> &'a SamplingParams {
    match seqs {
        Seqs::SeqRefs(refs) => &refs[index].sampling_params,
        Seqs::DecodeVec(vec) => &vec[index].sampling_params,
    }
}

fn guided_decoding_requests<'a>(
    seqs: &'a Seqs<'a>,
    seq_ids: &'a [usize],
) -> Vec<GuidedDecodingRequest<'a>> {
    seq_ids
        .iter()
        .enumerate()
        .map(|(index, seq_id)| {
            let sampling_params = sampling_params_for_batch_index(seqs, index);
            GuidedDecodingRequest {
                seq_id: *seq_id,
                grammar: sampling_params.grammar.as_ref(),
                reasoning_end_ids: &sampling_params.guidance_reasoning_end_ids,
            }
        })
        .collect()
}

pub enum Model {
    Neutrino2(Arc<Neutrino2>),
    Qwen3(Arc<Qwen3ForCausalLM>),
    Qwen3MoE(Arc<Qwen3MoEForCausalLM>),
    Qwen3_5(Arc<Qwen3_5ForCausalLM>),
    Qwen3_5MoE(Arc<Qwen3_5MoEForCausalLM>),
    Qwen4(Arc<Qwen4ForCausalLM>),
    LLaMa(Arc<LLaMaForCausalLM>),
    LLaMa4(Arc<LLama4ForConditionalGeneration>),
    Phi4(Arc<Phi4ForCausalLM>),
    GLM4(Arc<GLM4ForCausalLM>),
    GLM4MoE(Arc<GLM4MoEForCausalLM>),
    GLM4MoeLite(Arc<GLM4MoeLiteForCausalLM>),
    DeepSeek(Arc<DeepSeekForCausalLM>),
    DeepSeekV4(Arc<DeepSeekV4ForCausalLM>),
    GLM5(Arc<DeepSeekForCausalLM>),
    Mistral3VL(Arc<Mistral3ForConditionalGeneration>),
    Gemma3(Arc<Gemma3ForConditionalGeneration>),
    HyV4Flash(Arc<HyV4FlashForConditionalGeneration>),
    MuseGlimmer(Arc<MuseGlimmerForConditionalGeneration>),
    Gemma4(Arc<Gemma4ForCausalLM>),
    Qwen3VL(Arc<Qwen3VLForConditionalGeneration>),
    MiniMax(Arc<MiniMaxForCausalLM>),
}

impl Model {
    pub(crate) fn uses_hybrid_mamba(&self) -> bool {
        match self {
            Model::Qwen3_5(_) | Model::Qwen3_5MoE(_) | Model::Qwen4(_) => true,
            Model::Qwen3VL(m) => m.uses_hybrid_mamba_text_model(),
            _ => false,
        }
    }

    /// Collect intermediate layer hiddens for DFlash2 prefill/decode context.
    pub fn forward_collecting_layers(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
        target_layer_ids: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>)> {
        self.forward_collecting_layers_with_images(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            target_layer_ids,
            None,
        )
    }

    fn forward_collecting_layers_with_images(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
        target_layer_ids: &[usize],
        images: Option<&crate::utils::image::ImageData>,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        match self {
            Model::MuseGlimmer(m) => m.forward_collecting_layers(
                input_ids,
                positions,
                kv_caches,
                input_metadata,
                target_layer_ids,
                images,
            ),
            Model::Qwen3_5(m) => m.forward_collecting_layers(
                input_ids,
                positions,
                kv_caches,
                input_metadata,
                embeded_inputs,
                target_layer_ids,
            ),
            Model::Qwen3_5MoE(m) => m.forward_collecting_layers(
                input_ids,
                positions,
                kv_caches,
                input_metadata,
                embeded_inputs,
                target_layer_ids,
            ),
            Model::Qwen4(m) => m.forward_collecting_layers(
                input_ids,
                positions,
                kv_caches,
                input_metadata,
                embeded_inputs,
                target_layer_ids,
            ),
            Model::Qwen3VL(m) => m.forward_collecting_layers(
                input_ids,
                positions,
                kv_caches,
                input_metadata,
                embeded_inputs,
                target_layer_ids,
            ),
            _ => candle_core::bail!("target does not expose DFlash2 hidden states"),
        }
    }
}

pub enum RunnerType {
    Thread(ModelRunner),
    Process(Vec<LocalStream>),
    /// Master node in multi-node inference: local IPC streams + TCP streams to worker nodes.
    MultiNodeMaster {
        local_streams: Vec<LocalStream>,
        remote_streams: Vec<std::net::TcpStream>,
    },
}

pub struct CpuTqLayerCache {
    pub k_absmax: Option<Tensor>,
    pub k_quant: Option<Tensor>,
    pub v_absmax: Tensor,
    pub v_quant: Tensor,
}

/// The ship-instruction outcome (`ModelRunner::execute_ship`).
enum ShipOutcome {
    /// The package shipped (the target is `needs_state`).
    Shipped,
    /// The north-south package was impossible at execution (the D's cache
    /// evicted the blocks after the decision - the ship race): the target
    /// prefills its own delta.
    MissNs,
    /// The east-west relay is not wired (degrades to the target's own delta).
    MissEw,
}

pub struct ModelRunner {
    pub(crate) lora: Option<crate::core::lora::Catalog>,
    pub(crate) model: Model,
    gpu_kv_cache: Arc<Mutex<GpuKvCache>>,
    cpu_kv_cache: Arc<Mutex<CpuKvCache>>,
    cpu_tq_cache: Option<Vec<CpuTqLayerCache>>,
    pub(crate) device: Device,
    pub(crate) supports_gguf_q8_0: bool,
    config: EngineConfig,
    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub decode_capturer: GraphCapturer<CudaGraphWrapper<CudaGraphFn>>,
    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub mtp_capturer: Option<GraphCapturer<CudaGraphWrapper<CudaGraphFn>>>,
    #[cfg(feature = "flashinfer")]
    pub(crate) flashinfer_kv_params: Option<FlashInferKvParams>,
    logit_processor: LogitsProcessor,
    seq_tokens: RwLock<HashMap<usize, PenaltyHistory>>,
    restored_prefix_sequences: RwLock<HashSet<usize>>,
    guided_decoding: GuidedDecoding,
    transfer: Option<Arc<Transfer>>,
    /// The multi-prefiller pool (the D-side router over N prefiller peers). Present only
    /// when the D is configured with more than one prefiller endpoint; the single-P case
    /// uses `transfer` directly.
    prefiller_pool: Option<Arc<crate::transfer::PrefillerPool>>,
    is_first_rank: bool,
    pub(crate) warming_up: bool,
    pub(crate) model_type: ModelType,
    /// Built-in Qwen MTP head for speculative decoding.
    pub(crate) mtp_head: Option<MtpHead>,
    /// Number of speculative tokens to draft per step
    pub(crate) mtp_num_speculative: usize,
    /// Optional external DFlash2 drafter.
    pub(crate) dflash_drafter: Option<crate::speculative::DFlashDrafter>,
}

impl ModelRunner {
    // Mamba slots track concurrent sequence states (not KV token blocks).

    pub(crate) fn is_mla_model(&self) -> bool {
        // Classical MLA only (FlashInfer MLA plans). DeepSeek V4 is a separate
        // KvCacheBackend::DeepSeekV4 — never treat it as MLA.
        matches!(
            self.model_type,
            ModelType::GLM4MoeLite | ModelType::DeepSeek | ModelType::GLM5
        )
    }

    #[allow(dead_code)]
    pub(crate) fn kv_backend(&self) -> crate::utils::KvCacheBackend {
        match self.model_type {
            ModelType::DeepSeekV4 => crate::utils::KvCacheBackend::DeepSeekV4,
            ModelType::GLM4MoeLite | ModelType::DeepSeek | ModelType::GLM5 => {
                crate::utils::KvCacheBackend::Mla
            }
            _ => crate::utils::KvCacheBackend::Flash,
        }
    }

    pub(crate) fn model(&self) -> &Model {
        &self.model
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn block_size(&self) -> usize {
        self.config.block_size
    }

    #[cfg(feature = "flashinfer")]
    pub(crate) fn flashinfer_kv_params(&self) -> Option<crate::utils::FlashInferKvParams> {
        self.flashinfer_kv_params
    }

    pub(crate) fn prepare_mamba_slot_mapping(
        &self,
        sequence_ids: &[usize],
        is_prefill: bool,
    ) -> Result<Option<Tensor>> {
        self.mamba_slots(sequence_ids, is_prefill)?
            .map(|slots| {
                let n = slots.len();
                Tensor::from_vec(slots, n, &self.device)
            })
            .transpose()
    }

    fn mamba_slots(&self, sequence_ids: &[usize], is_prefill: bool) -> Result<Option<Vec<i64>>> {
        let slots = match &self.model {
            Model::Qwen3_5(model) => Some(if is_prefill {
                model.ensure_mamba_slots_for_sequences(sequence_ids)?
            } else {
                model.get_mamba_slots_for_sequences(sequence_ids)?
            }),
            Model::Qwen3_5MoE(model) => Some(if is_prefill {
                model.ensure_mamba_slots_for_sequences(sequence_ids)?
            } else {
                model.get_mamba_slots_for_sequences(sequence_ids)?
            }),
            Model::Qwen4(model) => Some(if is_prefill {
                model.ensure_mamba_slots_for_sequences(sequence_ids)?
            } else {
                model.get_mamba_slots_for_sequences(sequence_ids)?
            }),
            Model::Qwen3VL(model) => {
                if is_prefill {
                    model.ensure_mamba_slots_for_sequences(sequence_ids)?
                } else {
                    model.get_mamba_slots_for_sequences(sequence_ids)?
                }
            }
            _ => None,
        };
        Ok(slots.map(|slots| slots.into_iter().map(|slot| slot as i64).collect()))
    }

    fn effective_mamba_prefix_capacity(
        prefix_cache_enabled: bool,
        mamba_cache_capacity: usize,
    ) -> usize {
        if !prefix_cache_enabled || mamba_cache_capacity == 0 {
            return 0;
        }
        // Keep a larger snapshot pool than active slots so prompt/chunk-prefill
        // boundaries survive decode-time snapshot churn when prefix cache is hot.
        mamba_cache_capacity.saturating_mul(2)
    }

    fn is_mtp_model_type(model_type: &ModelType) -> bool {
        matches!(
            model_type,
            ModelType::Qwen3_5 | ModelType::Qwen3_5MoE | ModelType::Qwen4 | ModelType::Qwen3VL
        )
    }

    fn has_mtp_weights(vb: &VarBuilderX, config: &Config) -> bool {
        let mtp_vb = vb.pp("mtp");
        let has_safetensors_mtp_weights = mtp_vb.has_key("fc.weight")
            || mtp_vb.has_key("layers.0.mlp.gate_proj.weight")
            || mtp_vb.has_key("layers.0.mlp.gate.weight");
        let has_gguf_mtp_weights = if vb.is_qvar_builder() {
            let gguf_mtp_vb = vb.pp(config.num_hidden_layers.to_string().as_str());
            gguf_mtp_vb.has_key("nextn.eh_proj.weight")
                || gguf_mtp_vb.has_key("attn_q.weight")
                || gguf_mtp_vb.has_key("ffn_gate.weight")
        } else {
            false
        };
        has_safetensors_mtp_weights || has_gguf_mtp_weights
    }

    #[allow(unused)]
    pub fn new(
        model_type: ModelType,
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        econfig: &mut EngineConfig,
        config: &mut Config,
        dtype: DType,
        is_rope_i: bool,
        device: Device,
        reporter: Arc<RwLock<Box<dyn ProgressLike>>>,
        transfer: Option<Arc<Transfer>>,
        prefiller_pool: Option<Arc<crate::transfer::PrefillerPool>>,
        llg_factory: Option<Arc<ParserFactory>>,
        stream: Option<LocalStream>,
    ) -> Result<Self> {
        attention_rs::reset_paged_attention_layer_counter();
        // Load before sizing GDN snapshots and budgeting the remaining memory for KV.
        let dflash_drafter = crate::speculative::dflash::init_dflash_drafter(
            econfig,
            config,
            comm.clone(),
            &device,
        )?;
        let requested_num_speculative = econfig.num_speculative_tokens.unwrap_or(0);
        let uses_dflash = crate::speculative::uses_dflash(econfig);
        let uses_builtin_mtp = crate::speculative::uses_builtin_mtp(econfig) && !uses_dflash;
        let is_mtp_model_type = Self::is_mtp_model_type(&model_type);
        let has_mtp_config = config.mtp_num_hidden_layers.unwrap_or(0) > 0;
        let has_mtp_weights = Self::has_mtp_weights(vb, config);
        let mut builtin_mtp_enabled = uses_builtin_mtp
            && requested_num_speculative > 0
            && is_mtp_model_type
            && (has_mtp_config || has_mtp_weights)
            && has_mtp_weights;
        if uses_dflash {
            config.mtp_enabled = true;
        } else {
            config.mtp_enabled = builtin_mtp_enabled;
        }
        // Size GDN MTP snapshot buffers for worst-case packed verify:
        // max_num_seqs * (speculative_tokens + 1).
        if config.mtp_enabled {
            let spec_tokens = requested_num_speculative.max(1);
            let max_seqs = econfig.max_num_parallel_reqs.max(1);
            config.mtp_max_verify_tokens = max_seqs.saturating_mul(spec_tokens.saturating_add(1));
        }

        let capture = econfig
            .lora
            .enabled()
            .then(crate::core::lora::Capture::start);
        let model = crate::build_model!(
            model_type,
            vb,
            comm,
            config,
            dtype,
            is_rope_i,
            &device,
            reporter,
            {
                Qwen3 => Qwen3ForCausalLM,
                Qwen3MoE => Qwen3MoEForCausalLM,
                Qwen3_5 => Qwen3_5ForCausalLM,
                Qwen3_5MoE => Qwen3_5MoEForCausalLM,
                Qwen4 => Qwen4ForCausalLM,
                LLaMa => LLaMaForCausalLM,
                LLaMa4 => LLama4ForConditionalGeneration,
                Phi4 => Phi4ForCausalLM,
                GLM4 => GLM4ForCausalLM,
                GLM4MoE => GLM4MoEForCausalLM,
                GLM4MoeLite => GLM4MoeLiteForCausalLM,
                DeepSeek => DeepSeekForCausalLM,
                DeepSeekV4 => DeepSeekV4ForCausalLM,
                GLM5 => DeepSeekForCausalLM,
                Mistral3VL => Mistral3ForConditionalGeneration,
                Gemma3 => Gemma3ForConditionalGeneration,
                HyV4Flash => HyV4FlashForConditionalGeneration,
                Neutrino2 => Neutrino2,
                MuseGlimmer => MuseGlimmerForConditionalGeneration,
                Gemma4 => Gemma4ForCausalLM,
                Qwen3VL => Qwen3VLForConditionalGeneration,
                MiniMax => MiniMaxForCausalLM,
            }
        )?;

        let lora = capture
            .map(|c| {
                let interleaved_head_dim = (vb.is_qvar_builder() && is_rope_i).then(|| {
                    config
                        .head_dim
                        .unwrap_or_else(|| config.hidden_size / config.num_attention_heads)
                });
                c.finish(econfig, &device, dtype, interleaved_head_dim)
            })
            .transpose()?;

        #[cfg(all(feature = "cuda", feature = "graph"))]
        let wrapper = crate::graph_wrapper!(
            &model,
            device,
            {
                Qwen3 => EmbedInputs,
                Qwen3MoE => EmbedInputs,
                Qwen3_5 => EmbedInputs,
                Qwen3_5MoE => EmbedInputs,
                Qwen4 => EmbedInputs,
                LLaMa => EmbedInputs,
                LLaMa4 => NoneArg,
                Phi4 => EmbedInputs,
                GLM4 => EmbedInputs,
                GLM4MoE => EmbedInputs,
                GLM4MoeLite => EmbedInputs,
                DeepSeek => EmbedInputs,
                DeepSeekV4 => EmbedInputs,
                GLM5 => EmbedInputs,
                Mistral3VL => NoneArg,
                Gemma3 => NoneArg,
                HyV4Flash => NoneArg,
                Neutrino2 => EmbedInputs,
                MuseGlimmer => NoneArg,
                Gemma4 => EmbedInputs,
                Qwen3VL => NoneArg,
                MiniMax => EmbedInputs,
            }
        );

        #[cfg(all(feature = "cuda", feature = "graph"))]
        // Verification graphs require target-owned buffers for the requested taps.
        let graph_taps = matches!(
            &model,
            Model::Qwen3_5(_)
                | Model::Qwen3_5MoE(_)
                | Model::Qwen4(_)
                | Model::Qwen3VL(_)
                | Model::MuseGlimmer(_)
        );
        #[cfg(all(feature = "cuda", feature = "graph"))]
        let mtp_wrapper =
            if (uses_dflash && graph_taps) || (uses_builtin_mtp && requested_num_speculative > 0) {
                Some(crate::graph_wrapper!(
                    &model,
                    device,
                    {
                        Qwen3 => EmbedInputs,
                        Qwen3MoE => EmbedInputs,
                        Qwen3_5 => EmbedInputs,
                        Qwen3_5MoE => EmbedInputs,
                        Qwen4 => EmbedInputs,
                        LLaMa => EmbedInputs,
                        LLaMa4 => NoneArg,
                        Phi4 => EmbedInputs,
                        GLM4 => EmbedInputs,
                        GLM4MoE => EmbedInputs,
                        GLM4MoeLite => EmbedInputs,
                        DeepSeek => EmbedInputs,
                        DeepSeekV4 => EmbedInputs,
                        GLM5 => EmbedInputs,
                        Mistral3VL => NoneArg,
                        Gemma3 => NoneArg,
                        HyV4Flash => NoneArg,
                        Neutrino2 => EmbedInputs,
                        MuseGlimmer => NoneArg,
                        Gemma4 => EmbedInputs,
                        Qwen3VL => NoneArg,
                        MiniMax => EmbedInputs,
                    }
                ))
            } else {
                None
            };

        // Finish weight uploads and discard temporary dequantization and
        // conversion buffers before sizing KV from the remaining Metal memory.
        #[cfg(feature = "metal")]
        if let Device::Metal(dev) = &device {
            dev.wait_until_completed()?;
            dev.drop_unused_buffers()?;
        }

        // XINFER_MOE_OFFLOAD=auto: grow expert slots into free VRAM before the KV cache is sized.
        #[cfg(feature = "cuda")]
        crate::models::layers::moe_offload::budget::grow_to_free_vram()?;

        // A model with its own KV pool reports the measured capacity to
        // the scheduler before either side constructs its block tables.
        let cache_plan = match &model {
            Model::DeepSeekV4(m) => Some(m.cache_allocation(econfig)),
            _ => None::<crate::utils::kvcache_allocator::KVCacheAllocation>,
        };
        let allocator = if let Some(s) = stream {
            use crate::runner::{receive_local, send_local, MessageType};
            use interprocess::TryClone;
            send_local(
                &mut vec![s.try_clone()?],
                &cache_plan.map_or(MessageType::InitAck(true), MessageType::InitCachePlan),
            )?;
            let msg = receive_local(&mut s.try_clone()?)?;
            if let MessageType::UsableMemoryLeft(ecfg) = msg {
                *econfig = ecfg.clone(); // Update Engine config
            }
            // Allocator may have fallen back (e.g. TurboQuant → Auto on MLA).
            // Keep model Config in sync so FlashInfer/backend selection sees the resolved dtype.
            config.kvcache_dtype = econfig.kvcache_dtype;
            KVCacheAllocator::new(econfig, config, dtype)
        } else {
            let allocator = KVCacheAllocator::new(econfig, config, dtype);
            if let Some(plan) = cache_plan {
                allocator.apply_to_config(&plan, econfig);
            }
            econfig.kvcache_dtype = allocator.resolved_kvcache_dtype();
            config.kvcache_dtype = econfig.kvcache_dtype;
            let device_ids = econfig.device_ids.clone().unwrap_or(vec![0]);
            let reserve = lora
                .as_ref()
                .map_or(0, |catalog| catalog.remaining_reserve(econfig));
            match allocator.plan_with_reserve(&device_ids, econfig, reserve) {
                Ok(_) => {
                    crate::log_info!("KVCache allocation successfully planned!");
                }
                Err(e) => {
                    candle_core::bail!("KVCache allocation failed: {}", e);
                }
            }
            allocator
        };

        let allocation = crate::utils::kvcache_allocator::KVCacheAllocation {
            num_gpu_blocks: econfig.num_blocks,
            #[cfg(feature = "cuda")]
            num_cpu_blocks: (econfig.num_blocks as f32 * econfig.cpu_mem_fold.unwrap_or(0.5))
                as usize,
            #[cfg(not(feature = "cuda"))]
            num_cpu_blocks: 1, // dummy for non-CUDA platform
            max_num_seqs: econfig.max_num_seqs,
            max_model_len: econfig.max_model_len.unwrap_or(32768),
            kvcache_memory_bytes: econfig.kvcache_memory_bytes,
            max_num_batched_tokens: econfig.max_num_batched_tokens,
            max_kv_cache_tokens: econfig.max_kv_cache_tokens,
        };

        let is_hybrid_mamba_model = model.uses_hybrid_mamba();
        let mamba_cache_capacity = if is_hybrid_mamba_model {
            econfig
                .mamba_cache_capacity
                .unwrap_or_else(|| {
                    hybrid_mamba_graph_capture_max_batch(econfig.max_num_parallel_reqs)
                })
                .min(hybrid_mamba_graph_capture_max_batch(
                    econfig.max_num_parallel_reqs,
                ))
        } else {
            0
        };

        #[cfg(all(feature = "cuda", feature = "graph"))]
        let graph_capture_max_num_seqs = if matches!(model, Model::Neutrino2(_)) {
            // Only the single-request decode path has a persistent history buffer.
            1
        } else if is_hybrid_mamba_model {
            mamba_cache_capacity.max(1)
        } else {
            econfig.max_num_parallel_reqs.max(1)
        };

        #[cfg(all(feature = "cuda", feature = "graph"))]
        {
            if is_hybrid_mamba_model {
                let capture_capacity = planned_graph_capture_batches(graph_capture_max_num_seqs)
                    .into_iter()
                    .max()
                    .unwrap_or(1);
                if capture_capacity > mamba_cache_capacity {
                    candle_core::bail!(
                        "graph capture batch {} exceeds mamba cache capacity {}",
                        capture_capacity,
                        mamba_cache_capacity
                    );
                }
            }
        }

        let prefix_cache_enabled = econfig.prefix_cache.unwrap_or(false);
        let mut mamba_prefix_capacity =
            Self::effective_mamba_prefix_capacity(prefix_cache_enabled, mamba_cache_capacity);
        if is_hybrid_mamba_model && econfig.mamba_slot_bytes > 0 && econfig.mamba_memory_bytes > 0 {
            let active_reserved = mamba_cache_capacity.saturating_mul(econfig.mamba_slot_bytes);
            let prefix_budget_slots = econfig.mamba_memory_bytes.saturating_sub(active_reserved)
                / econfig.mamba_slot_bytes;
            mamba_prefix_capacity = if prefix_cache_enabled {
                prefix_budget_slots
            } else {
                0
            };
            if mamba_prefix_capacity == 0 && prefix_cache_enabled {
                crate::log_warn!(
                    "Hybrid mamba prefix-state cache disabled because the mamba memory budget leaves no snapshot slots after active slots."
                );
            }
        }
        if is_hybrid_mamba_model && config.mtp_enabled {
            // MTP verification mutates Qwen3.5 linear-attention state speculatively.
            // Keep at least one snapshot per active sequence so rejected drafts can
            // be rolled back before replaying only the accepted prefix.
            mamba_prefix_capacity = mamba_prefix_capacity.max(mamba_cache_capacity.max(1));
        }
        match &model {
            Model::Qwen3_5(model) => {
                model.preallocate_mamba_cache(mamba_cache_capacity)?;
                model.set_mamba_prefix_cache_capacity(mamba_prefix_capacity);
                if config.mtp_enabled {
                    model.preallocate_mtp_hidden_buffer(econfig.max_num_parallel_reqs.max(8))?;
                }
            }
            Model::Qwen3_5MoE(model) => {
                model.preallocate_mamba_cache(mamba_cache_capacity)?;
                model.set_mamba_prefix_cache_capacity(mamba_prefix_capacity);
                if config.mtp_enabled {
                    model.preallocate_mtp_hidden_buffer(econfig.max_num_parallel_reqs.max(8))?;
                }
            }
            Model::Qwen4(model) => {
                model.preallocate_mamba_cache(mamba_cache_capacity)?;
                model.set_mamba_prefix_cache_capacity(mamba_prefix_capacity);
                if builtin_mtp_enabled {
                    model.preallocate_mtp_hidden_buffer(econfig.max_num_parallel_reqs.max(8))?;
                }
            }
            Model::Qwen3VL(model) => {
                model.preallocate_mamba_cache(mamba_cache_capacity)?;
                model.set_mamba_prefix_cache_capacity(mamba_prefix_capacity);
                if config.mtp_enabled {
                    model.preallocate_mtp_hidden_buffer(econfig.max_num_parallel_reqs.max(8))?;
                }
            }
            _ => {}
        }

        if is_hybrid_mamba_model {
            const SIZE_IN_GB: f64 = 1024.0 * 1024.0 * 1024.0;
            const SIZE_IN_MB: f64 = 1024.0 * 1024.0;
            let active_reserved_bytes =
                mamba_cache_capacity.saturating_mul(econfig.mamba_slot_bytes);
            let prefix_budget_bytes = econfig
                .mamba_memory_bytes
                .saturating_sub(active_reserved_bytes);
            crate::log_info!(
                "Hybrid mamba slots preallocated: {} (max_num_seqs={}); prefix-state capacity={} entries; mamba memory budget={:.2}GB (active={:.2}GB, prefix={:.2}GB, per-slot={:.2}MB)",
                mamba_cache_capacity,
                econfig.max_num_seqs,
                mamba_prefix_capacity,
                econfig.mamba_memory_bytes as f64 / SIZE_IN_GB,
                active_reserved_bytes as f64 / SIZE_IN_GB,
                prefix_budget_bytes as f64 / SIZE_IN_GB,
                econfig.mamba_slot_bytes as f64 / SIZE_IN_MB
            );
        }

        let (gpu_kv_cache, cpu_kv_cache) =
            allocator.init_kv_cache(&allocation, dtype, &device, econfig.pd_config.as_ref())?;

        let num_cpu_blocks =
            (econfig.cpu_mem_fold.unwrap_or(0.5f32) * econfig.num_blocks as f32) as usize;
        let cpu_tq_cache = allocator.init_cpu_tq_cache(num_cpu_blocks)?;

        let (temperature, top_k, top_p) = if econfig.generation_cfg.is_some() {
            (
                econfig.generation_cfg.as_ref().unwrap().temperature.clone(),
                econfig.generation_cfg.as_ref().unwrap().top_k.clone(),
                econfig.generation_cfg.as_ref().unwrap().top_p.clone(),
            )
        } else {
            (None, None, None)
        };

        let seed = if econfig.seed.is_none() {
            rand::random::<u64>()
        } else {
            econfig.seed.unwrap()
        };

        #[cfg(feature = "flashinfer")]
        let skip_flashinfer_init = !allocator.use_flashinfer_workspace;
        #[cfg(feature = "flashinfer")]
        let flashinfer_kv_params = if skip_flashinfer_init {
            None
        } else {
            let mut params = None;
            let empty: Vec<(Tensor, Tensor)> = Vec::new();
            for (k_cache, _) in gpu_kv_cache.as_pairs().unwrap_or(&empty) {
                if k_cache.rank() != 4 {
                    continue;
                }
                let (_, page_size, num_kv_heads, head_dim) = k_cache.dims4()?;
                let is_mla = matches!(
                    model_type,
                    ModelType::GLM4MoeLite | ModelType::DeepSeek | ModelType::GLM5
                );
                params = Some(FlashInferKvParams {
                    sliding_window: config.sliding_window.filter(|&w| w > 0),
                    kv_dtype: k_cache.dtype(),
                    out_dtype: dtype,
                    page_size,
                    num_kv_heads,
                    head_dim,
                    num_qo_heads: if is_mla {
                        config.num_attention_heads
                    } else {
                        config.num_attention_heads / comm.world_size()
                    },
                });
                break;
            }
            params
        };
        #[cfg(feature = "flashinfer")]
        if skip_flashinfer_init {
            crate::log_info!(
                "Use native flash backend ({:?} kvcache, flashinfer disabled)",
                config.kvcache_dtype
            );
        } else {
            crate::log_info!("Use flashinfer backend {:?}", flashinfer_kv_params);
        }

        #[cfg(all(feature = "flashattn", not(feature = "flashinfer")))]
        {
            let flashattn_usable = if config.kvcache_dtype.is_turboquant() {
                false
            } else if config.kvcache_dtype.is_fp8_keys() {
                let sm = device
                    .as_cuda_device()
                    .ok()
                    .and_then(|d| attention_rs::cuda_utils::sm_version(d))
                    .unwrap_or(0);
                sm == 90 // FP8 requires SM90
            } else {
                true
            };

            if flashattn_usable {
                crate::log_info!("Use flashattn backend ({:?} kvcache)", config.kvcache_dtype);
            } else {
                crate::log_info!(
                    "Use native flash backend ({:?} kvcache, flashattn not suitable)",
                    config.kvcache_dtype
                );
            }
        }

        if mamba_prefix_capacity > 0
            && comm.rank() == 0
            && matches!(
                model,
                Model::Qwen3_5(_) | Model::Qwen3_5MoE(_) | Model::Qwen4(_)
            )
        {
            crate::log_info!(
                "Hybrid mamba prefix-state cache enabled: {} entries",
                mamba_prefix_capacity
            );
        }

        let (mtp_head, mut mtp_num_speculative) = if uses_builtin_mtp {
            if let Some(num_spec) = econfig.num_speculative_tokens {
                if requested_num_speculative == 0 {
                    (None, 0)
                } else if matches!(model, Model::DeepSeekV4(_)) {
                    (None, num_spec)
                } else if builtin_mtp_enabled {
                    let head = match &model {
                        Model::Qwen4(target) => {
                            crate::models::qwen4::Qwen4MtpHead::new(target, vb, comm.clone())
                                .map(|head| MtpHead::Qwen4(Arc::new(head)))
                        }
                        _ => {
                            Qwen3_5MtpHead::new(vb, comm.clone(), config, dtype, is_rope_i, &device)
                                .map(|head| MtpHead::Qwen35(Arc::new(head)))
                        }
                    };
                    match head {
                        Ok(head) => {
                            crate::log_info!(
                                "MTP head loaded: {} speculative tokens per step",
                                num_spec
                            );
                            (Some(head), num_spec)
                        }
                        Err(e) => {
                            crate::log_warn!("Failed to load MTP head: {}. MTP disabled.", e);
                            (None, 0)
                        }
                    }
                } else if !is_mtp_model_type {
                    crate::log_info!(
                        "MTP requested but model type {:?} does not support MTP. MTP disabled.",
                        model_type
                    );
                    (None, 0)
                } else if !has_mtp_weights {
                    crate::log_info!(
                        "MTP requested but model weights do not contain MTP layers. MTP disabled."
                    );
                    (None, 0)
                } else {
                    crate::log_info!(
                        "MTP requested but model config has no MTP layers (mtp_num_hidden_layers={}). MTP disabled.",
                        config.mtp_num_hidden_layers.unwrap_or(0)
                    );
                    (None, 0)
                }
            } else {
                (None, 0)
            }
        } else {
            (None, 0)
        };
        if let Some(drafter) = dflash_drafter.as_ref() {
            mtp_num_speculative = drafter.num_speculative_tokens;
            #[cfg(all(feature = "cuda", feature = "graph"))]
            {
                let verify_len = drafter.num_speculative_tokens + 1;
                let layer_ids = drafter.target_layer_ids();
                match &model {
                    Model::Qwen3_5(m) => {
                        m.preallocate_dflash_verify_buffers(layer_ids, verify_len)?
                    }
                    Model::Qwen3_5MoE(m) => {
                        m.preallocate_dflash_verify_buffers(layer_ids, verify_len)?
                    }
                    Model::MuseGlimmer(m) => {
                        m.allocate_verify_taps(layer_ids, verify_len, config.hidden_size)?
                    }
                    Model::Qwen4(m) => m.allocate_verify_taps(layer_ids, verify_len)?,
                    Model::Qwen3VL(m) => {
                        m.preallocate_dflash_verify_buffers(layer_ids, verify_len)?
                    }
                    _ => {}
                }
            }
        }

        Ok(Self {
            lora,
            model,
            gpu_kv_cache: Arc::new(Mutex::new(gpu_kv_cache)),
            cpu_kv_cache: Arc::new(Mutex::new(cpu_kv_cache)),
            cpu_tq_cache,
            supports_gguf_q8_0: vb.0.is_right()
                && allocator.supports_q8_0(&device, econfig.pd_config.is_some()),
            device,
            config: econfig.clone(),
            #[cfg(all(feature = "cuda", feature = "graph"))]
            decode_capturer: GraphCapturer::new(
                wrapper,
                graph_capture_max_num_seqs,
                econfig.max_model_len.unwrap_or(32768),
                econfig.block_size,
                config.hidden_size,
                #[cfg(feature = "flashinfer")]
                &flashinfer_kv_params,
                matches!(
                    model_type,
                    ModelType::GLM4MoeLite | ModelType::DeepSeek | ModelType::GLM5
                ),
            ),
            #[cfg(all(feature = "cuda", feature = "graph"))]
            mtp_capturer: mtp_wrapper.map(|w| {
                GraphCapturer::new(
                    w,
                    graph_capture_max_num_seqs,
                    econfig.max_model_len.unwrap_or(32768),
                    econfig.block_size,
                    config.hidden_size,
                    #[cfg(feature = "flashinfer")]
                    &flashinfer_kv_params,
                    matches!(
                        model_type,
                        ModelType::GLM4MoeLite | ModelType::DeepSeek | ModelType::GLM5
                    ),
                )
            }),
            #[cfg(feature = "flashinfer")]
            flashinfer_kv_params,
            logit_processor: LogitsProcessor::new(seed, temperature, top_k, top_p),
            seq_tokens: RwLock::new(HashMap::new()),
            restored_prefix_sequences: RwLock::new(HashSet::new()),
            guided_decoding: GuidedDecoding::new(llg_factory),
            transfer,
            prefiller_pool,
            is_first_rank: comm.rank() == 0,
            warming_up: false,
            model_type,
            mtp_head,
            mtp_num_speculative,
            dflash_drafter,
        })
    }

    pub fn has_dflash_drafter(&self) -> bool {
        self.dflash_drafter.is_some()
    }

    /// Initialize MTP head for speculative decoding.
    /// Should be called after model construction when MTP is enabled.
    pub fn init_mtp(
        &mut self,
        mtp_head: Arc<Qwen3_5MtpHead>,
        num_speculative: usize,
    ) -> Result<()> {
        self.mtp_head = Some(MtpHead::Qwen35(mtp_head));
        self.mtp_num_speculative = num_speculative;
        crate::log_info!(
            "MTP initialized: {} speculative tokens per step",
            num_speculative,
        );
        Ok(())
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp_head.is_some() && self.mtp_num_speculative > 0
    }

    pub fn get_kv_cache(&self) -> MutexGuard<'_, GpuKvCache> {
        loop {
            if let Ok(v) = self.gpu_kv_cache.try_lock() {
                return v;
            }
        }
    }

    pub fn get_cpu_kv_cache(&self) -> MutexGuard<'_, CpuKvCache> {
        loop {
            if let Ok(v) = self.cpu_kv_cache.try_lock() {
                return v;
            }
        }
    }

    fn restore_mamba_prefix_states_for_prefill(&self, seqs: &[&Sequence]) -> Result<()> {
        match &self.model {
            Model::Qwen3_5(_) | Model::Qwen3_5MoE(_) | Model::Qwen4(_) | Model::Qwen3VL(_) => {
                for seq in seqs {
                    if seq.num_cached_tokens == 0 {
                        continue;
                    }
                    let Some(hash) = seq.mamba_prefix_hash else {
                        continue;
                    };
                    if self.restored_prefix_sequences.read().contains(&seq.id) {
                        continue;
                    }
                    let restored = self.restore_mamba_prefix_state(seq.id, hash)?;
                    if !restored {
                        candle_core::bail!(
                            "Missing mamba prefix snapshot for seq {} hash {}",
                            seq.id,
                            hash
                        );
                    }
                    self.restored_prefix_sequences.write().insert(seq.id);
                    crate::log_info!(
                        "Restored mamba prefix state for seq {} (cached {} tokens)",
                        seq.id,
                        seq.num_cached_tokens
                    );
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn restore_mamba_prefix_state(&self, seq_id: usize, hash: u64) -> Result<bool> {
        match &self.model {
            Model::Qwen3_5(model) => model.restore_mamba_prefix_state(seq_id, hash),
            Model::Qwen3_5MoE(model) => model.restore_mamba_prefix_state(seq_id, hash),
            Model::Qwen4(model) => model.restore_mamba_prefix_state(seq_id, hash),
            Model::Qwen3VL(model) => model.restore_mamba_prefix_state(seq_id, hash),
            _ => Ok(true),
        }
    }

    pub fn capture_mamba_prefix_state(
        &self,
        seq_id: usize,
        hash: u64,
        preserve: bool,
    ) -> Result<bool> {
        match &self.model {
            Model::Qwen3_5(model) => model.capture_mamba_prefix_state(seq_id, hash, preserve),
            Model::Qwen3_5MoE(model) => model.capture_mamba_prefix_state(seq_id, hash, preserve),
            Model::Qwen4(model) => model.capture_mamba_prefix_state(seq_id, hash, preserve),
            Model::Qwen3VL(model) => model.capture_mamba_prefix_state(seq_id, hash, preserve),
            _ => return Ok(true),
        }
    }

    /// The GDN state pool base tensors (layer-major conv + rec). The empty vec
    /// when the model has no GDN layers.
    pub fn gdn_pool_bases(&self) -> Vec<candle_core::Tensor> {
        match &self.model {
            Model::Qwen3_5(model) => model.gdn_pool_bases(),
            Model::Qwen3_5MoE(model) => model.gdn_pool_bases(),
            Model::Qwen4(model) => model.gdn_pool_bases(),
            Model::Qwen3VL(model) => model.gdn_pool_bases(),
            _ => Vec::new(),
        }
    }

    /// The per-seq GDN state byte ranges into the `gdn_pool_bases` pools.
    pub fn gdn_pool_ranges(&self, seq_id: usize) -> Vec<attention_rs::GdnPoolRange> {
        match &self.model {
            Model::Qwen3_5(model) => model.gdn_pool_ranges(seq_id),
            Model::Qwen3_5MoE(model) => model.gdn_pool_ranges(seq_id),
            Model::Qwen4(model) => model.gdn_pool_ranges(seq_id),
            Model::Qwen3VL(model) => model.gdn_pool_ranges(seq_id),
            _ => Vec::new(),
        }
    }

    /// The seq's MambaCache slot index (the P-side, for the `GdnStateRef.slot`).
    /// The `None` when the model has no GDN layers or the seq has no slot.
    pub fn gdn_slot_for_seq(&self, seq_id: usize) -> Result<Option<usize>> {
        match &self.model {
            Model::Qwen3_5(model) => {
                let slots = model.get_mamba_slots_for_sequences(&[seq_id])?;
                Ok(slots.into_iter().next())
            }
            Model::Qwen3_5MoE(model) => {
                let slots = model.get_mamba_slots_for_sequences(&[seq_id])?;
                Ok(slots.into_iter().next())
            }
            Model::Qwen4(model) => {
                let slots = model.get_mamba_slots_for_sequences(&[seq_id])?;
                Ok(slots.into_iter().next())
            }
            Model::Qwen3VL(model) => {
                let slots = model.get_mamba_slots_for_sequences(&[seq_id])?;
                Ok(slots.and_then(|v| v.into_iter().next()))
            }
            _ => Ok(None),
        }
    }

    /// Write received GDN state bytes into the local pool at the seq's slot.
    pub fn gdn_write_slot_bytes(
        &self,
        seq_id: usize,
        range_bytes: &[Vec<u8>],
    ) -> Result<()> {
        match &self.model {
            Model::Qwen3_5(model) => model.gdn_write_slot_bytes(seq_id, range_bytes),
            Model::Qwen3_5MoE(model) => model.gdn_write_slot_bytes(seq_id, range_bytes),
            Model::Qwen4(model) => model.gdn_write_slot_bytes(seq_id, range_bytes),
            Model::Qwen3VL(model) => model.gdn_write_slot_bytes(seq_id, range_bytes),
            _ => Ok(()),
        }
    }

    /// Write received GDN state blobs into the seq's local pool slot.
    pub fn gdn_write_slot_blobs(
        &self,
        seq_id: usize,
        blobs: &[crate::transfer::KvTensorBlob],
    ) -> Result<()> {
        match &self.model {
            Model::Qwen3_5(model) => model.gdn_write_slot_blobs(seq_id, blobs),
            Model::Qwen3_5MoE(model) => model.gdn_write_slot_blobs(seq_id, blobs),
            Model::Qwen4(model) => model.gdn_write_slot_blobs(seq_id, blobs),
            Model::Qwen3VL(model) => model.gdn_write_slot_blobs(seq_id, blobs),
            _ => Ok(()),
        }
    }

    /// Ensure the seq has a Mamba/GDN slot on THIS side (allocate-if-missing).
    pub fn apply_shipped_gdn(
        &self,
        seq_id: usize,
        gdn_blobs: &[crate::transfer::KvTensorBlob],
    ) -> Result<bool> {
        if self.gdn_pool_bases().is_empty() || gdn_blobs.is_empty() {
            return Ok(true);
        }
        self.ensure_gdn_slot(seq_id)?;
        self.gdn_write_slot_blobs(seq_id, gdn_blobs)?;
        Ok(true)
    }

    /// Apply the decoder's shipped state: KV blobs into this prefiller's KV cache
    /// + GDN blobs into its Mamba slot. The prefill then continues from the shipped state.
    /// Apply the shipped state package to the seq (the absorb): the KV rows
    /// land in the seq's ALLOCATED blocks at the package's boundary
    /// (`delta_start / block_size` - the receiver's own cache holds
    /// `[0, delta_start)`), and the GDN state (wholesale at the package
    /// boundary) overwrites the seq's slot.
    pub fn apply_shipped_state(
        &self,
        seq: &Sequence,
        delta_start: usize,
        d_block_ids: &[u32],
        kv_blobs: &[crate::transfer::KvTensorBlob],
        gdn_blobs: &[crate::transfer::KvTensorBlob],
    ) -> Result<bool> {
        if self.gdn_pool_bases().is_empty() {
            // Non-hybrid: no GDN to apply.
        } else if gdn_blobs.is_empty() {
            candle_core::bail!("seq {} is hybrid but ShipState carried 0 GDN blobs", seq.id);
        } else {
            self.gdn_write_slot_blobs(seq.id, gdn_blobs)?;
        }
        if !kv_blobs.is_empty() {
            let guard = self.get_kv_cache();
            let pairs = guard.as_pairs().ok_or_else(|| {
                candle_core::Error::Msg("shipped-state KV apply needs the KV pairs".into())
            })?;
            // The blob rows are the package's block order (row j = the
            // j-th shipped block = prompt position `offset + j`); the
            // destination is the seq's allocated block at that position.
            // (`swap_blocks` maps src-row -> dst-block: the keys are ROW
            // indices, not the sender's physical block ids.)
            let offset = delta_start / seq.block_size.max(1);
            let mapping: std::collections::HashMap<usize, usize> = (0..d_block_ids.len())
                .filter_map(|j| seq.block_table.get(offset + j).map(|&p_id| (j, p_id as usize)))
                .collect();
            if mapping.is_empty() && !d_block_ids.is_empty() {
                candle_core::bail!(
                    "seq {} shipped-state apply: no allocated blocks at the package boundary ({})",
                    seq.id, offset
                );
            }
            for (i, blob) in kv_blobs.iter().enumerate() {
                if i >= pairs.len() {
                    break;
                }
                let t = blob.to_cpu_tensor()?.to_device(pairs[i].0.device())?;
                attention_rs::cache::swap_blocks(&t, &pairs[i].0, &mapping)?;
            }
        }
        Ok(true)
    }

    /// The package requeue (the pending hold / the gate service).
    pub fn requeue_shipped_state(&self, seq_id: usize, pkg: &SwapState) -> Result<bool> {
        if let Some(transfer) = &self.transfer {
            transfer.requeue_shipped_state(seq_id, pkg);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// The east-west leg-1 data build (the P runner): the holder's cached
    /// prefix package (the KV blobs over the master-supplied block ids + the
    /// GDN state restored from the prefix store into a scratch slot), shipped
    /// to the D on the PD channel as `ShipState` (the D re-slices it for the
    /// target prefiller). `Ok(false)`: the state is not shippable here (the
    /// GDN snapshot is missing, or the KV cache has no pairs).
    pub fn ship_prefix_state(
        &self,
        seq_id: usize,
        cached_blocks: &[u32],
        prefix_len: usize,
        prefix_hash: u64,
    ) -> Result<bool> {
        let Some(transfer) = &self.transfer else {
            return Ok(false);
        };
        if !transfer.is_server() {
            return Ok(false);
        }
        if cached_blocks.is_empty() {
            return Ok(false);
        }
        // The KV blobs (the holder's cached blocks, the full [0..prefix_len)
        // range - the D re-slices for the target's `delta_start`).
        let guard = self.get_kv_cache();
        let pairs = guard.as_pairs().ok_or_else(|| {
            candle_core::Error::Msg("ship-prefix-state blobs need the KV pairs".into())
        })?;
        let mapping: std::collections::HashMap<usize, usize> = cached_blocks
            .iter()
            .enumerate()
            .map(|(i, &b)| (b as usize, i))
            .collect();
        let num_blocks = cached_blocks.len();
        let mut kv_blobs = Vec::new();
        for (k, v) in pairs.iter() {
            let k_cpu = crate::transfer::copy_blocks_to_cpu(k, &mapping, num_blocks)?;
            let v_cpu = crate::transfer::copy_blocks_to_cpu(v, &mapping, num_blocks)?;
            kv_blobs.push(crate::transfer::cpu_tensor_to_blob(&k_cpu)?);
            kv_blobs.push(crate::transfer::cpu_tensor_to_blob(&v_cpu)?);
        }
        // The GDN state (the hybrid case): restore the cached prefix state
        // into a scratch slot, then export its range blobs.
        let gdn_blobs = if self.gdn_pool_bases().is_empty() {
            Vec::new()
        } else {
            self.ensure_gdn_slot(seq_id)?;
            if !self.restore_mamba_prefix_state(seq_id, prefix_hash)? {
                crate::log_warn!(
                    "ship_prefix_state: seq {} missing the mamba prefix snapshot (hash {})",
                    seq_id, prefix_hash
                );
                return Ok(false);
            }
            let ranges = self.gdn_pool_ranges(seq_id);
            let slot = self.gdn_slot_for_seq(seq_id)?.ok_or_else(|| {
                candle_core::Error::Msg(format!("seq {seq_id} is hybrid but has no Mamba slot"))
            })?;
            gdn_range_blobs_to_cpu(
                &GdnStateRef { slot, ranges },
                &self.gdn_pool_bases(),
            )?
        };
        if pd_debug() {
            crate::log_info!(
                "[disag-pd] P shipstate (east-west source): seq={} prefix_len={} blocks={} kv_blobs={} gdn_blobs={}",
                seq_id, prefix_len, cached_blocks.len(), kv_blobs.len(), gdn_blobs.len(),
            );
        }
        transfer.ship_state(
            seq_id,
            &SwapState::new(0, cached_blocks.to_vec(), kv_blobs, gdn_blobs, prefix_hash, prefix_len),
        )?;
        Ok(true)
    }

    /// The awareness-gate NACK (the P runner -> the D on the PD channel): the
    /// `needs_state` prefill never received its package in time.
    pub fn send_prefill_nack(&self, seq_id: usize) -> Result<bool> {
        let Some(transfer) = &self.transfer else {
            return Ok(false);
        };
        transfer.send_prefill_nack(seq_id as u64)
    }

    /// Retrieve the decoder's shipped state for a sequence (the ShipState absorb path).
    pub fn take_shipped_state_for_prefix(
        &self,
        seq_id: usize,
    ) -> Result<Option<SwapState>> {
        if let Some(transfer) = &self.transfer {
            Ok(transfer.take_shipped_state(seq_id))
        } else {
            Ok(None)
        }
    }

    /// Ensure the seq has a Mamba/GDN slot on THIS side (allocate-if-missing).
    pub fn ensure_gdn_slot(&self, seq_id: usize) -> Result<()> {
        match &self.model {
            Model::Qwen3_5(model) => {
                model.ensure_mamba_slots_for_sequences(&[seq_id])?;
                Ok(())
            }
            Model::Qwen3_5MoE(model) => {
                model.ensure_mamba_slots_for_sequences(&[seq_id])?;
                Ok(())
            }
            Model::Qwen4(model) => {
                model.ensure_mamba_slots_for_sequences(&[seq_id])?;
                Ok(())
            }
            Model::Qwen3VL(model) => {
                model.ensure_mamba_slots_for_sequences(&[seq_id])?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub fn has_mamba_prefix_state(&self, hash: u64) -> Result<bool> {
        match &self.model {
            Model::Qwen3_5(model) => Ok(model.has_mamba_prefix_state(hash)),
            Model::Qwen3_5MoE(model) => Ok(model.has_mamba_prefix_state(hash)),
            Model::Qwen4(model) => Ok(model.has_mamba_prefix_state(hash)),
            Model::Qwen3VL(model) => Ok(model.has_mamba_prefix_state(hash)),
            _ => Ok(true),
        }
    }

    pub fn remove_mamba_prefix_state(&self, hash: u64) -> Result<bool> {
        match &self.model {
            Model::Qwen3_5(model) => Ok(model.remove_mamba_prefix_state(hash)),
            Model::Qwen3_5MoE(model) => Ok(model.remove_mamba_prefix_state(hash)),
            Model::Qwen4(model) => Ok(model.remove_mamba_prefix_state(hash)),
            Model::Qwen3VL(model) => Ok(model.remove_mamba_prefix_state(hash)),
            _ => Ok(true),
        }
    }

    // Models with host-side lookups can stage the scheduler's decode row
    // directly. Run this before constructing the generic GPU input tensors.
    #[cfg(feature = "cuda")]
    fn try_single_decode(&self, seqs: Seqs) -> Result<Option<Tensor>> {
        let Model::HyV4Flash(model) = &self.model else {
            return Ok(None);
        };
        let seq: &dyn ToDecodeInput = match &seqs {
            Seqs::SeqRefs([seq]) => seq,
            Seqs::DecodeVec(rows) if rows.len() == 1 => &rows[0],
            _ => return Ok(None),
        };
        let _guard = set_linear_is_prefill(false);
        let kv = self.get_kv_cache();
        match kv.as_pairs() {
            Some(caches) => model.decode_one(seq, caches),
            None => Ok(None),
        }
    }

    #[allow(unused)]
    pub fn run(&self, seqs: Seqs, is_prefill: bool) -> Result<Vec<u32>> {
        let lora = match &self.lora {
            Some(catalog) => match seqs {
                Seqs::SeqRefs(rows) => catalog.enter(rows.iter().map(|s| {
                    let tokens = if is_prefill {
                        s.prefill_chunk_tokens(self.config.effective_prefill_chunk_size())
                    } else {
                        1
                    };
                    (&s.sampling_params, tokens)
                }))?,
                Seqs::DecodeVec(rows) => {
                    catalog.enter(rows.iter().map(|s| (&s.sampling_params, 1)))?
                }
            },
            None => None,
        };
        #[cfg(feature = "nvtx")]
        nvtx::range_push!("{}", if is_prefill { "prefill" } else { "decoding" });
        #[cfg(feature = "cuda")]
        if lora.is_none()
            && !is_prefill
            && !self.config.disable_cuda_graph
            && self.dflash_drafter.is_none()
        {
            if let Some(logits) = self.try_single_decode(seqs)? {
                let out = self.sample(&logits, seqs, false)?;
                #[cfg(feature = "nvtx")]
                nvtx::range_pop!();
                return Ok(out);
            }
        }
        let (input_ids, positions, mut input_metadata) = if is_prefill {
            match &seqs {
                Seqs::SeqRefs(seqs) => self.prepare_prefill(seqs)?,
                Seqs::DecodeVec(_) => {
                    candle_core::bail!(
                        "Decode sequences are not supported for prefill. Use SeqRefs instead."
                    );
                }
            }
        } else {
            match &seqs {
                Seqs::SeqRefs(seqs) => self.decode_inputs(*seqs, lora.is_none())?,
                Seqs::DecodeVec(decode_seqs) => {
                    self.decode_inputs(decode_seqs.iter(), lora.is_none())?
                }
            }
        };

        if is_prefill {
            if let Seqs::SeqRefs(seqs_ref) = &seqs {
                self.restore_mamba_prefix_states_for_prefill(seqs_ref)?;
            }
        }

        #[cfg(all(feature = "cuda", feature = "graph"))]
        {
            if lora.is_none()
                && !is_prefill
                && self.can_replay_decode(input_ids.dim(0)?, &input_metadata)
            {
                // Protect recurrent state through the token readback.
                let _cache_guard = self.lock_graph_state();
                let replay = || {
                    self.decode_capturer.replay_for_sampling(
                        &input_ids,
                        &positions,
                        &input_metadata,
                    )
                };
                let logits = match &self.model {
                    Model::Neutrino2(model) => model.replay_decode(&input_metadata, replay)?,
                    _ => replay()?,
                };
                let output_ids = self.sample(&logits, seqs, false)?;
                #[cfg(feature = "nvtx")]
                nvtx::range_pop!();
                return Ok(output_ids);
            }
        }

        #[cfg(feature = "flashinfer")]
        if !is_prefill {
            if let Some(fm) = input_metadata.flashinfer_metadata.as_mut() {
                if input_metadata.is_mla {
                    if fm.mla_decode_plan_info.is_none() {
                        if let Some(params) = self.flashinfer_kv_params {
                            fm.mla_decode_plan_info = Some(attention_rs::mla::mla_decode_plan(
                                &self.device,
                                params.kv_dtype,
                                &fm.indptr_host,
                                input_ids.dim(0)?,
                                params.num_qo_heads,
                                params.page_size,
                                fm.use_cuda_graph,
                            )?);
                        }
                    }
                } else if fm.decode_plan_info.is_none() {
                    if let Some(params) = self.flashinfer_kv_params {
                        fm.decode_plan_info = Some(attention_rs::flashinfer::decode_plan(
                            &self.device,
                            params.kv_dtype,
                            params.out_dtype,
                            &fm.indptr_host,
                            fm.last_len_host.as_deref(),
                            fm.kv_len_arr_host.as_deref(),
                            input_ids.dim(0)?,
                            params.num_qo_heads,
                            params.num_kv_heads,
                            params.head_dim,
                            params.page_size,
                            fm.use_cuda_graph,
                        )?);
                    }
                }
            }
        }

        let images = if let Seqs::SeqRefs(s) = &seqs {
            // We do not batch multimodel prefill
            if let Some(images) = &s[0].images {
                if images.image_idx == -1 || !is_prefill {
                    None
                } else {
                    compute_image_slice(&s[0].token_ids, s[0].num_cached_tokens, images).map(
                        |(image_idx, token_offset)| {
                            let mut images = images.clone();
                            images.image_idx = image_idx;
                            images.image_token_offset = token_offset;
                            images
                        },
                    )
                }
            } else {
                None
            }
        } else {
            None
        };
        let images = images.as_ref();

        let _prefill_guard = set_linear_is_prefill(is_prefill);
        let kv_guard = self.get_kv_cache();
        let kv_pairs = kv_guard.as_pairs();
        // Only the suffix seen by the first draft block needs target taps.
        // Keep the packed batch path intact, including per-sequence offsets.
        let mut skip = 0;
        let collect = self.dflash_drafter.as_ref().filter(|drafter| {
            // A base row in a mixed batch may later decode alone with DFlash.
            // Preserve its draft context across the eager steps.
            if lora.is_some()
                && match seqs {
                    Seqs::SeqRefs(rows) => rows
                        .iter()
                        .all(|r| !r.sampling_params.lora_adapters.is_empty()),
                    Seqs::DecodeVec(rows) => rows
                        .iter()
                        .all(|r| !r.sampling_params.lora_adapters.is_empty()),
                }
            {
                return false;
            }
            if !self.device.is_metal()
                && !(is_prefill && matches!(self.model_type, ModelType::MuseGlimmer))
            {
                return true;
            }
            if is_prefill {
                if let Seqs::SeqRefs([seq]) = seqs {
                    skip = seq
                        .len()
                        .saturating_sub(drafter.context_window())
                        .saturating_sub(seq.num_cached_tokens);
                    return skip < input_metadata.max_seqlen_q;
                }
            } else if self.config.max_num_seqs == 1 {
                // No batched draft can need this sequence's taps later.
                let id = match seqs {
                    Seqs::SeqRefs(s) => s[0].id,
                    Seqs::DecodeVec(s) => s[0].id,
                };
                return !drafter.disabled(id);
            }
            true
        });
        let logits = if let Some(drafter) = collect {
            let target_layer_ids = drafter.target_layer_ids();
            let (logits, hidden_states) = self.model.forward_collecting_layers_with_images(
                &input_ids,
                &positions,
                kv_pairs,
                &input_metadata,
                false,
                target_layer_ids,
                images,
            )?;
            let projected = if skip > 0 {
                let suffix = hidden_states
                    .iter()
                    .skip(1) // The first entry is the embedding, not a draft tap.
                    .map(|t| t.narrow(0, skip, t.dim(0)?.saturating_sub(skip)))
                    .collect::<Result<Vec<_>>>()?;
                drafter.project_layer_hiddens(&suffix)?
            } else {
                drafter.extract_and_concat_hidden(&hidden_states)?
            };
            let mut offset = 0usize;
            match &seqs {
                Seqs::SeqRefs(sequences) => {
                    for sequence in *sequences {
                        let count = if is_prefill {
                            sequence
                                .prefill_chunk_tokens(self.config.effective_prefill_chunk_size())
                                - skip
                        } else {
                            1
                        };
                        drafter.store_decode_hidden(
                            &projected.narrow(0, offset, count)?,
                            sequence.id,
                        )?;
                        offset += count;
                    }
                }
                Seqs::DecodeVec(sequences) => {
                    for sequence in *sequences {
                        drafter
                            .store_decode_hidden(&projected.narrow(0, offset, 1)?, sequence.id)?;
                        offset += 1;
                    }
                }
            }
            logits
        } else {
            crate::model_call!(
                &self.model,
                forward,
                (&input_ids, &positions, kv_pairs, &input_metadata),
                {
                    Qwen3 => false,
                    Qwen3MoE => false,
                    Qwen3_5 => false,
                    Qwen3_5MoE => false,
                    Qwen4 => false,
                    LLaMa => false,
                    LLaMa4 => images,
                    Phi4 => false,
                    GLM4 => false,
                    GLM4MoE => false,
                    GLM4MoeLite => false,
                    DeepSeek => false,
                    DeepSeekV4 => false,
                    GLM5 => false,
                    Mistral3VL => images,
                    Gemma3 => images,
                    HyV4Flash => images,
                    Neutrino2 => false,
                    MuseGlimmer => images,
                    Gemma4 => false,
                    Qwen3VL => images,
                    MiniMax => false,
                }
            )?
        };
        drop(kv_guard);
        let output_ids = match seqs {
            Seqs::SeqRefs(rows) if is_prefill => {
                let chunk = self.config.effective_prefill_chunk_size();
                let finished =
                    |s: &Sequence| s.num_cached_tokens + s.prefill_chunk_tokens(chunk) == s.len();
                if rows.iter().all(|s| finished(s)) {
                    self.sample(&logits, seqs, true)?
                } else {
                    let mut output = vec![0; rows.len()];
                    let mut selected = Vec::new();
                    let mut indices = Vec::new();
                    for (i, &s) in rows.iter().enumerate() {
                        if finished(s) {
                            selected.push(s);
                            indices.push(i as u32);
                        }
                    }
                    if !selected.is_empty() {
                        let ids = Tensor::from_slice(&indices, indices.len(), logits.device())?;
                        let sampled = self.sample(
                            &logits.index_select(&ids, 0)?,
                            Seqs::SeqRefs(&selected),
                            true,
                        )?;
                        for (i, token) in indices.into_iter().zip(sampled) {
                            output[i as usize] = token;
                        }
                    } else if self.device.is_metal() {
                        // Sampling usually drains the GPU. A partial chunk has
                        // no sample, so bound in-flight work and its scratch
                        // buffers before the scheduler submits the next chunk.
                        self.device.synchronize()?;
                    }
                    output
                }
            }
            _ => self.sample(&logits, seqs, is_prefill)?,
        };
        #[cfg(feature = "metal")]
        if is_prefill && self.device.is_metal() {
            drop(logits);
            self.device.as_metal_device()?.drop_unused_buffers()?;
        }
        #[cfg(feature = "nvtx")]
        nvtx::range_pop!();
        Ok(output_ids)
    }

    pub fn embed(&self, seqs: &[&Sequence], strategy: &EmbeddingStrategy) -> Result<Vec<Vec<f32>>> {
        let (input_ids, positions, input_metadata) = self.prepare_prefill(seqs)?;

        let _prefill_guard = set_linear_is_prefill(true);
        let kv_guard = self.get_kv_cache();
        let kv_pairs = kv_guard.as_pairs();
        let hidden = crate::model_call!(
            &self.model,
            forward_embedding,
            (&input_ids, &positions, kv_pairs, &input_metadata),
            {
                Qwen3 => false,
                Qwen3MoE => false,
                Qwen3_5 => false,
                Qwen3_5MoE => false,
                Qwen4 => false,
                LLaMa => false,
                LLaMa4 => None,
                Phi4 => false,
                GLM4 => false,
                Gemma3 => None,
                HyV4Flash => None,
                Neutrino2 => false,
                MuseGlimmer => None,
                Gemma4 => false,
                MiniMax => false,
            },
            candle_core::bail!("Embedding is not supported for this model type")
        )?;
        drop(kv_guard);

        crate::log_info!(
            "Embedding forward finished with hidden shape {:?}",
            hidden.shape()
        );
        let hidden = hidden.to_dtype(DType::F32)?;
        let dims = hidden.dims();
        if dims.len() != 2 {
            candle_core::bail!("Unexpected embedding tensor dims {:?}", dims);
        }

        let mut start = 0;
        let mut outputs = Vec::new();
        for seq in seqs {
            let len = seq.len().saturating_sub(seq.num_cached_tokens);
            crate::log_info!(
                "Extracting embedding state for Seq {} (start {start}, len {len})",
                seq.id
            );
            let slice = hidden.narrow(0, start, len)?;
            let pooled = match strategy {
                EmbeddingStrategy::Mean => slice.mean(D::Minus2)?,
                EmbeddingStrategy::Last => slice.narrow(0, len.saturating_sub(1), 1)?.squeeze(0)?,
            };
            outputs.push(pooled.to_vec1::<f32>()?);
            start += len;
        }

        Ok(outputs)
    }

    fn prepare_block_tables<'a, I, S>(&self, seqs: I) -> Result<Tensor>
    where
        I: IntoIterator<Item = &'a S>,
        S: ToDecodeInput + 'a,
    {
        let seq_refs: Vec<&'a S> = seqs.into_iter().collect(); // only references, no clone
        let len = seq_refs.len();

        let max_len = seq_refs
            .iter()
            .map(|seq| seq.block_table().len())
            .max()
            .unwrap_or(0);

        let mut flat: Vec<u32> = Vec::with_capacity(len * max_len);
        for seq in &seq_refs {
            let bt = seq.block_table();
            flat.extend_from_slice(bt);
            flat.extend(std::iter::repeat(0).take(max_len - bt.len()));
        }

        Tensor::from_vec(flat, (len, max_len), &self.device)
    }

    #[allow(non_snake_case)]
    #[allow(unused_mut)]
    fn prepare_prefill(&self, seqs: &[&Sequence]) -> Result<(Tensor, Tensor, InputMetadata)> {
        let mut input_ids: Vec<u32> = Vec::new();
        let mut positions = Vec::new();
        #[cfg(feature = "flashinfer")]
        let mut batch_indices_vec: Vec<u32> = Vec::new();
        #[cfg(feature = "flashinfer")]
        let mut positions_vec: Vec<u32> = Vec::new();
        let mut prefill_tokens: Vec<usize> = Vec::new();
        let mut cu_seqlens_q = vec![0];
        let mut cu_seqlens_k = vec![0];
        let mut max_seqlen_q = 0;
        let mut max_seqlen_k = 0;
        let mut slot_mapping = Vec::new();
        let mut max_context_len = 0;
        for (_seq_idx, seq) in seqs.iter().enumerate() {
            // The QoS-stamped chunk (the scheduler's plan for this sequence),
            // falling back to the static default when unstamped.
            let chunk_size = seq
                .active_prefill_chunk
                .unwrap_or(self.config.effective_prefill_chunk_size());
            let num_tokens = seq.prefill_chunk_tokens(chunk_size);
            input_ids
                .extend(&seq.token_ids[seq.num_cached_tokens..seq.num_cached_tokens + num_tokens]);
            positions
                .extend(seq.num_cached_tokens as i64..(seq.num_cached_tokens + num_tokens) as i64);
            #[cfg(feature = "flashinfer")]
            for pos in 0..num_tokens {
                batch_indices_vec.push(_seq_idx as u32);
                positions_vec.push((seq.num_cached_tokens + pos) as u32);
            }
            prefill_tokens.push(num_tokens);
            let seqlen_q = num_tokens;
            let seqlen_k = if seq.num_cached_tokens > 0 {
                seq.num_cached_tokens + num_tokens
            } else {
                num_tokens
            };
            let effective_context = seq.num_cached_tokens + num_tokens;
            if effective_context > max_context_len {
                max_context_len = effective_context;
            }
            cu_seqlens_q.push(cu_seqlens_q.last().unwrap() + seqlen_q as u32);
            cu_seqlens_k.push(cu_seqlens_k.last().unwrap() + seqlen_k as u32);
            max_seqlen_q = std::cmp::max(max_seqlen_q, seqlen_q);
            max_seqlen_k = std::cmp::max(max_seqlen_k, seqlen_k);

            append_prefill_slots(&mut slot_mapping, seq, num_tokens)?;
        }

        if input_ids.is_empty() {
            candle_core::bail!("Cannot prefill an empty batch");
        }
        // Validate lengths
        if input_ids.len() != slot_mapping.len() {
            candle_core::bail!(
                "input_ids and slot_mapping must have same length: {}, {}",
                input_ids.len(),
                slot_mapping.len()
            );
        }
        if input_ids.len() != *cu_seqlens_q.last().unwrap() as usize {
            candle_core::bail!("input_ids length must match last cu_seqlens_q",);
        }
        // crate::log_info!("input_ids {:?}, positions {:?}, slot_mapping {:?}", input_ids, positions, slot_mapping);

        // Create tensors
        let length = input_ids.len();
        let input_ids = Tensor::from_vec(input_ids, (length,), &self.device)?;
        let positions = Tensor::from_vec(positions, (length,), &self.device)?;
        let q_len = cu_seqlens_q.len();
        let k_len = cu_seqlens_k.len();
        let s_len = slot_mapping.len();

        let slot_mapping = Tensor::from_vec(slot_mapping, (s_len,), &self.device)?;

        let block_tables_t = self.prepare_block_tables(seqs)?;
        let context_lens_vec: Vec<u32> = seqs
            .iter()
            .zip(prefill_tokens.iter())
            .map(|(seq, &num_tokens)| (seq.num_cached_tokens + num_tokens) as u32)
            .collect();
        let context_lens_t = Tensor::from_vec(context_lens_vec.clone(), seqs.len(), &self.device)?;
        let block_tables = Some(block_tables_t);
        let context_lens = Some(context_lens_t);
        let cu_seqlens_q_vec = cu_seqlens_q.clone();
        let cu_seqlens_q = Tensor::from_vec(cu_seqlens_q, (q_len,), &self.device)?;
        let cu_seqlens_k = Tensor::from_vec(cu_seqlens_k, (k_len,), &self.device)?;

        #[cfg(feature = "flashinfer")]
        let flashinfer_metadata = if self.flashinfer_kv_params.is_some() {
            let mut indptr = vec![0u32];
            let mut indices = Vec::new();
            let mut last_len = Vec::new();
            for (seq, &num_tokens) in seqs.iter().zip(prefill_tokens.iter()) {
                let effective_len = seq.num_cached_tokens + num_tokens;
                let max_blocks = seq.block_table.len();
                let num_blocks = if effective_len == 0 {
                    0
                } else {
                    (effective_len + self.config.block_size - 1) / self.config.block_size
                };
                let num_blocks = std::cmp::min(num_blocks, max_blocks);
                let bt = &seq.block_table[..num_blocks];
                indices.extend(bt.iter().map(|&x| x as u32));
                indptr.push(indices.len() as u32);
                let last = if effective_len == 0 {
                    0
                } else {
                    (effective_len - 1) % self.config.block_size + 1
                };
                last_len.push(last as u32);
            }

            let indptr_host = indptr.clone();
            let last_len_host = last_len.clone();
            let mut kv_len_arr_host = Vec::with_capacity(last_len_host.len());
            for i in 0..last_len_host.len() {
                let num_pages = indptr_host[i + 1] - indptr_host[i];
                if num_pages == 0 {
                    kv_len_arr_host.push(0);
                } else {
                    let full = (num_pages - 1) * self.config.block_size as u32;
                    kv_len_arr_host.push(full + last_len_host[i]);
                }
            }
            if let Some((pos, &bad_idx)) = indices
                .iter()
                .enumerate()
                .find(|(_, &idx)| idx as usize >= self.config.num_blocks)
            {
                candle_core::bail!(
                    "flashinfer prefill block index out of range: indices[{}]={} >= num_gpu_blocks ({})",
                    pos,
                    bad_idx,
                    self.config.num_blocks
                );
            }
            let indptr_len = indptr.len();
            let indices_len = indices.len();
            let last_len_val = last_len.len();
            let batch_indices_len = batch_indices_vec.len();
            let positions_len = positions_vec.len();

            let indptr = Tensor::from_vec(indptr, (indptr_len,), &self.device)?;
            let indices = Tensor::from_vec(indices, (indices_len,), &self.device)?;
            let last_len = Tensor::from_vec(last_len, (last_len_val,), &self.device)?;
            let batch_indices =
                Tensor::from_vec(batch_indices_vec, (batch_indices_len,), &self.device)?;
            let positions = Tensor::from_vec(positions_vec, (positions_len,), &self.device)?;

            let cu_seqlens_q_host_u32: Vec<u32> =
                cu_seqlens_q_vec.iter().map(|&x| x as u32).collect();

            let mut prefill_plan_info: Option<Vec<i64>> = None;
            let mut mla_prefill_plan_info: Option<Vec<i64>> = None;

            if self.is_mla_model() {
                if let Some(params) = self.flashinfer_kv_params {
                    mla_prefill_plan_info = Some(attention_rs::mla::mla_prefill_plan(
                        &self.device,
                        &cu_seqlens_q_host_u32,
                        &indptr_host,
                        &kv_len_arr_host,
                        last_len_host.len(),
                        params.num_qo_heads,
                        params.head_dim,
                        true,
                    )?)
                }
            };

            if !self.is_mla_model() {
                if let Some(params) = self.flashinfer_kv_params {
                    use attention_rs::flashinfer::PrefillWindow;
                    // Local and global layers reuse this plan. The number of
                    // KV splits can differ once a sequence exceeds the window.
                    let window = match params.sliding_window {
                        Some(w) if kv_len_arr_host.iter().any(|&n| n as usize > w) => {
                            PrefillWindow::Mixed
                        }
                        _ => PrefillWindow::Uniform(None),
                    };
                    prefill_plan_info = Some(attention_rs::flashinfer::prefill_plan(
                        &self.device,
                        &cu_seqlens_q_host_u32,
                        &indptr_host,
                        &kv_len_arr_host,
                        *cu_seqlens_q_vec.last().unwrap() as u32,
                        last_len_host.len(),
                        params.num_qo_heads,
                        params.num_kv_heads,
                        params.head_dim,
                        params.page_size,
                        params.out_dtype,
                        window,
                        Some(params.kv_dtype),
                        false,
                    )?)
                }
            };

            Some(FlashInferMetadata {
                indptr,
                indptr_host,
                indices,
                last_len,
                last_len_host: Some(last_len_host),
                kv_len_arr_host: Some(kv_len_arr_host),
                total_num_rows: Some(*cu_seqlens_q_vec.last().unwrap() as u32),
                batch_indices: Some(batch_indices),
                positions: Some(positions),
                use_cuda_graph: false,
                decode_plan_info: None,
                prefill_plan_info,
                mla_decode_plan_info: None,
                mla_prefill_plan_info,
            })
        } else {
            None
        };

        #[cfg(not(feature = "flashinfer"))]
        let flashinfer_metadata = None;

        let sequence_ids_vec = seqs.iter().map(|s| s.id()).collect::<Vec<_>>();
        let mamba_slot_mapping = self.prepare_mamba_slot_mapping(&sequence_ids_vec, true)?;
        let sequence_ids = Some(sequence_ids_vec);
        // Keep host block tables for models that address pages directly.
        let block_tables_host = matches!(
            self.model,
            Model::DeepSeekV4(_) | Model::Qwen4(_) | Model::HyV4Flash(_) | Model::Neutrino2(_)
        )
        .then(|| {
            seqs.iter()
                .map(|s| s.block_table().to_vec())
                .collect::<Vec<_>>()
        });

        let input_metadata = InputMetadata {
            is_prefill: true,
            is_mla: self.is_mla_model(),
            sequence_ids,
            mamba_slot_mapping,
            slot_mapping,
            block_tables,
            block_tables_host,
            context_lens_host: Some(context_lens_vec),
            context_lens,
            cu_seqlens_q: Some(cu_seqlens_q),
            cu_seqlens_k: Some(cu_seqlens_k),
            max_seqlen_q,
            max_seqlen_k,
            max_context_len,
            seqlens: Some(cu_seqlens_q_vec[1..].to_vec()),
            flashinfer_metadata,
            is_mtp_verify: false,
        };

        Ok((input_ids, positions, input_metadata))
    }

    pub(crate) fn prepare_decode<'a, I, S>(
        &self,
        seqs: I,
    ) -> Result<(Tensor, Tensor, InputMetadata)>
    where
        I: IntoIterator<Item = &'a S>,
        S: ToDecodeInput + 'a,
    {
        self.decode_inputs(seqs, false)
    }

    fn decode_inputs<'a, S: ToDecodeInput + 'a>(
        &self,
        seqs: impl IntoIterator<Item = &'a S>,
        regular_decode: bool,
    ) -> Result<(Tensor, Tensor, InputMetadata)> {
        use super::decode::{upload, DecodeBatch};
        let DecodeBatch {
            tokens,
            positions,
            slots,
            lengths,
            tables: active_block_tables,
            ids,
        } = DecodeBatch::new(seqs, self.config.block_size)?;
        let length = ids.len();
        let max_context_len = lengths.iter().copied().max().unwrap() as usize;
        let mamba_slots = self.mamba_slots(&ids, false)?;
        #[cfg(feature = "cuda")]
        let use_cuda_graph = (self.lora.is_none() || !crate::core::lora::active())
            && if mamba_slots.is_some() {
                self.decode_capturer.is_exact_captured(length)
            } else {
                self.decode_capturer.is_captured(length)
            };
        #[cfg(not(feature = "cuda"))]
        let use_cuda_graph = false;
        let packed = regular_decode && use_cuda_graph;
        #[cfg(feature = "cuda")]
        if packed {
            if let Model::Qwen4(model) = &self.model {
                model.prepare_graph_ple_inputs(&tokens, &positions, &ids)?;
            }
        }
        let (positions, slot_mapping, mamba_slot_mapping) = if let Some(mapping) = mamba_slots {
            let [pos, slots, mapping] = upload([positions, slots, mapping], &self.device, packed)?;
            (pos, slots, Some(mapping))
        } else {
            let [pos, slots] = upload([positions, slots], &self.device, packed)?;
            (pos, slots, None)
        };
        let context_lens_host = lengths.clone();
        let max_active_blocks = active_block_tables
            .iter()
            .map(|bt| bt.len())
            .max()
            .unwrap_or(0);
        let mut flat_block_tables = Vec::with_capacity(length * max_active_blocks);
        for block_table in &active_block_tables {
            flat_block_tables.extend_from_slice(block_table);
            flat_block_tables.resize(
                flat_block_tables.len() + max_active_blocks - block_table.len(),
                0,
            );
        }
        let [input_ids, context_lens, tables] =
            upload([tokens, lengths, flat_block_tables], &self.device, packed)?;
        let block_tables = tables.reshape((length, max_active_blocks))?;

        #[cfg(feature = "flashinfer")]
        let flashinfer_metadata = if self.flashinfer_kv_params.is_some() {
            let mut indptr = vec![0u32];
            let mut indices = Vec::new();
            let mut last_len = Vec::new();
            for (&len, bt) in context_lens_host.iter().zip(&active_block_tables) {
                indices.extend_from_slice(bt);
                indptr.push(indices.len() as u32);
                last_len.push((len - 1) % self.config.block_size as u32 + 1);
            }
            let indptr_host = indptr.clone();
            let last_len_host = last_len.clone();
            let kv_len_arr_host = context_lens_host.clone();
            if let Some((pos, &bad_idx)) = indices
                .iter()
                .enumerate()
                .find(|(_, &idx)| idx as usize >= self.config.num_blocks)
            {
                candle_core::bail!(
                    "flashinfer decode block index out of range: indices[{}]={} >= num_gpu_blocks ({})",
                    pos,
                    bad_idx,
                    self.config.num_blocks
                );
            }
            let [indptr, indices, last_len] =
                upload([indptr, indices, last_len], &self.device, packed)?;
            Some(FlashInferMetadata {
                indptr,
                indptr_host,
                indices,
                last_len,
                last_len_host: Some(last_len_host),
                kv_len_arr_host: Some(kv_len_arr_host),
                total_num_rows: None,
                batch_indices: None,
                positions: None,
                use_cuda_graph,
                decode_plan_info: None,
                prefill_plan_info: None,
                mla_decode_plan_info: None,
                mla_prefill_plan_info: None,
            })
        } else {
            None
        };
        #[cfg(not(feature = "flashinfer"))]
        let flashinfer_metadata = None;

        let sequence_ids = Some(ids);
        let input_metadata = InputMetadata {
            is_prefill: false,
            is_mla: self.is_mla_model(),
            sequence_ids,
            mamba_slot_mapping,
            slot_mapping,
            block_tables: Some(block_tables),
            block_tables_host: (!packed
                && matches!(
                    self.model,
                    Model::DeepSeekV4(_)
                        | Model::Qwen4(_)
                        | Model::HyV4Flash(_)
                        | Model::Neutrino2(_)
                ))
            .then(|| active_block_tables.iter().map(|bt| bt.to_vec()).collect()),
            context_lens_host: Some(context_lens_host),
            context_lens: Some(context_lens),
            cu_seqlens_q: None,
            cu_seqlens_k: None,
            max_seqlen_q: 0,
            max_seqlen_k: 0,
            max_context_len,
            seqlens: None,
            flashinfer_metadata,
            is_mtp_verify: false,
        };

        Ok((input_ids, positions, input_metadata))
    }

    pub(crate) fn block_sampling(&self, seqs: &Seqs) -> Option<Sampling> {
        let params = sampling_params_for_batch_index(seqs, 0);
        let resolved = CachedSamplingParams::resolve(params, self.config.generation_cfg.as_ref());
        // Grammar and penalty histories must advance one committed token at a time.
        (params.grammar.is_none() && !resolved.has_penalty()).then_some(resolved.sampling)
    }

    pub(crate) fn sample_block(&self, logits: &Tensor, sampling: &Sampling) -> Result<Vec<u32>> {
        self.logit_processor.sample_with_strategy(logits, sampling)
    }

    pub(crate) fn sample(&self, logits: &Tensor, seqs: Seqs, is_prefill: bool) -> Result<Vec<u32>> {
        // All sampling, including guided decoding, operates on F32 logits.
        let logits = if logits.dtype() == DType::F32 {
            logits.clone()
        } else {
            logits.to_dtype(DType::F32)?
        };
        let seq_ids: Vec<usize> = match &seqs {
            Seqs::SeqRefs(seqs) => seqs.iter().map(|s| s.id()).collect(),
            Seqs::DecodeVec(v) => v.iter().map(|s| s.id()).collect(),
        };

        let batch = seq_ids.len();
        if batch == 0 || logits.dim(0)? != batch {
            candle_core::bail!(
                "Expected one logits row per sequence, got {:?} for {batch} sequences",
                logits.dims()
            );
        }
        // Keep the shared strategy on backends without batched mixed sampling.
        // Always resolve from the current batch, never a previous prefill.
        let mixed = cfg!(feature = "metal") && logits.device().is_metal();
        let params: Vec<_> = (0..if mixed { batch } else { 1 })
            .map(|i| {
                CachedSamplingParams::resolve(
                    sampling_params_for_batch_index(&seqs, i),
                    self.config.generation_cfg.as_ref(),
                )
            })
            .collect();
        let settings = |i: usize| &params[if mixed { i } else { 0 }];
        if is_prefill && self.is_first_rank && !self.warming_up {
            crate::log_info!(
                "Sampling {batch} row(s), first strategy {:?}",
                params[0].sampling
            );
        }
        let has_any_penalty = params.iter().any(CachedSamplingParams::has_penalty);
        let logits = if !is_prefill && has_any_penalty {
            let reference_tokens = {
                let history = self.seq_tokens.read();
                seq_ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| {
                        history
                            .get(id)
                            .filter(|_| settings(i).has_penalty())
                            .map(PenaltyHistory::context)
                            .unwrap_or_default()
                    })
                    .collect::<Vec<_>>()
            };
            if reference_tokens.iter().all(Vec::is_empty) {
                logits
            } else {
                self.logit_processor.apply_batch_repeat_penalty(
                    &logits,
                    (0..batch)
                        .map(|i| settings(i).frequency_penalty.unwrap_or_default())
                        .collect(),
                    (0..batch)
                        .map(|i| settings(i).presence_penalty.unwrap_or_default())
                        .collect(),
                    reference_tokens,
                )?
            }
        } else {
            logits
        };

        let sample = |input: &Tensor| {
            #[cfg(feature = "metal")]
            if mixed
                && params
                    .iter()
                    .skip(1)
                    .any(|p| p.sampling != params[0].sampling)
            {
                let strategies = params
                    .iter()
                    .map(|p| p.sampling.clone())
                    .collect::<Vec<_>>();
                return self.logit_processor.sample_metal_batch(input, &strategies);
            }
            self.logit_processor
                .sample_with_strategy(input, &params[0].sampling)
        };
        let tokens =
            if (0..batch).any(|i| sampling_params_for_batch_index(&seqs, i).grammar.is_some()) {
                // GuidedDecoding keeps unconstrained rows unchanged. Applying its
                // mask directly also avoids subtracting and re-adding infinities.
                let requests = guided_decoding_requests(&seqs, &seq_ids);
                let (masked, guided_step) = self.guided_decoding.apply(&logits, &requests)?;
                let mut tokens = sample(&masked)?;
                self.guided_decoding
                    .apply_fast_forward(&seq_ids, &mut tokens);
                self.guided_decoding.commit(&seq_ids, &tokens, guided_step);
                tokens
            } else {
                sample(&logits)?
            };

        // Track tokens for sequences when penalties are enabled
        if has_any_penalty {
            let mut seq_tokens = self.seq_tokens.write();
            for (i, &id) in seq_ids.iter().enumerate() {
                if settings(i).has_penalty() {
                    seq_tokens.entry(id).or_default().push(tokens[i]);
                }
            }
        }
        Ok(tokens)
    }

    pub fn observe_cache(
        &self,
        send: impl FnMut(crate::core::CacheStatus) + Send + Sync + 'static,
    ) {
        if let Model::DeepSeekV4(m) = &self.model {
            m.observe_cache(Box::new(send));
        }
    }

    pub fn finished(&self, id: usize) {
        self.seq_tokens.write().remove(&id);
        self.restored_prefix_sequences.write().remove(&id);
        self.guided_decoding.finish(id);
        if let Some(drafter) = self.dflash_drafter.as_ref() {
            drafter.clear_seq_hidden(id);
        }
        match &self.model {
            Model::DeepSeekV4(model) => model.release_sequence_state(id),
            Model::Qwen3_5(model) => model.release_sequence_state(id),
            Model::Qwen3_5MoE(model) => model.release_sequence_state(id),
            Model::Qwen4(model) => model.release_sequence_state(id),
            Model::Qwen3VL(model) => model.release_sequence_state(id),
            Model::Neutrino2(model) => model.release_sequence_state(id),
            _ => {}
        }
    }

    pub fn get_model_vocab_size(&self) -> usize {
        match &self.model {
            Model::Qwen3(model) => model.get_vocab_size(),
            Model::Qwen3MoE(model) => model.get_vocab_size(),
            Model::Qwen3_5(model) => model.get_vocab_size(),
            Model::Qwen3_5MoE(model) => model.get_vocab_size(),
            Model::Qwen4(model) => model.get_vocab_size(),
            Model::LLaMa(model) => model.get_vocab_size(),
            Model::LLaMa4(model) => model.get_vocab_size(),
            Model::Phi4(model) => model.get_vocab_size(),
            Model::GLM4(model) => model.get_vocab_size(),
            Model::GLM4MoE(model) => model.get_vocab_size(),
            Model::GLM4MoeLite(model) => model.get_vocab_size(),
            Model::DeepSeek(model) => model.get_vocab_size(),
            Model::DeepSeekV4(model) => model.get_vocab_size(),
            Model::GLM5(model) => model.get_vocab_size(),
            Model::Mistral3VL(model) => model.get_vocab_size(),
            Model::Gemma3(model) => model.get_vocab_size(),
            Model::HyV4Flash(model) => model.get_vocab_size(),
            Model::Neutrino2(model) => model.get_vocab_size(),
            Model::MuseGlimmer(model) => model.get_vocab_size(),
            Model::Gemma4(model) => model.get_vocab_size(),
            Model::Qwen3VL(model) => model.get_vocab_size(),
            Model::MiniMax(model) => model.get_vocab_size(),
        }
    }

    /// All runner types finish warmup before acknowledging model readiness.
    pub fn warmup(&mut self, _model_config: &Config, prefill_only: bool) -> Result<()> {
        #[cfg(feature = "metal")]
        metal::objc::rc::autoreleasepool(|| self.warmup_metal(prefill_only))?;

        #[cfg(all(feature = "cuda", feature = "graph"))]
        if !prefill_only {
            let arch = _model_config
                .architectures
                .as_ref()
                .and_then(|names| names.first())
                .cloned()
                .unwrap_or_default();
            if self.config.disable_cuda_graph {
                crate::log_info!("CUDA graph capture disabled by --disable-cuda-graph");
            } else if crate::utils::is_no_cuda_graph_supprt(arch.clone()) {
                crate::log_info!("Skipping generic CUDA graph capture for {arch}");
            } else if crate::utils::env::moe_offload_profile() {
                crate::log_info!(
                    "CUDA graph disabled: XINFER_MOE_OFFLOAD_PROFILE syncs every MoE call"
                );
            } else if let Err(err) = self.warmup_capture() {
                crate::log_error!("CUDA graph capture failed: {err}");
            } else {
                crate::log_info!("CUDA graph captured");
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn can_replay_decode(&self, batch: usize, metadata: &InputMetadata) -> bool {
        if metadata.mamba_slot_mapping.is_some() {
            self.decode_capturer.is_exact_captured(batch)
        } else {
            self.decode_capturer.is_captured(batch)
        }
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn lock_graph_state(
        &self,
    ) -> Option<parking_lot::RwLockWriteGuard<'_, attention_rs::mamba_cache::MambaCache>> {
        match &self.model {
            Model::Qwen3_5(model) => Some(model.lock_mamba_cache_for_graph()),
            Model::Qwen3_5MoE(model) => Some(model.lock_mamba_cache_for_graph()),
            Model::Qwen4(model) => Some(model.lock_mamba_cache_for_graph()),
            Model::Qwen3VL(model) => model.lock_mamba_cache_for_graph(),
            _ => None,
        }
    }

    // MTP and DFlash2 share the target verification graph and slot ownership.
    // Metal's graphs run inside the regular model forward, not at this boundary.
    pub(crate) fn has_verify_graph(&self, width: usize) -> bool {
        #[cfg(all(feature = "cuda", feature = "graph"))]
        return self
            .mtp_capturer
            .as_ref()
            .is_some_and(|g| g.is_mtp_captured(width));
        #[cfg(not(all(feature = "cuda", feature = "graph")))]
        {
            let _ = width;
            false
        }
    }

    /// Compile Metal pipelines through the same eager forwards used by requests.
    /// Only call during startup, before the scheduler owns any KV pages.
    #[cfg(feature = "metal")]
    fn warmup_metal(&mut self, prefill_only: bool) -> Result<()> {
        if !self.device.is_metal() {
            return Ok(());
        }
        let _guard = candle_core::InferenceMode::enter();
        let start = std::time::Instant::now();
        let block_size = self.block_size();
        let capacity = (self.config.num_blocks * block_size)
            .min(self.config.max_model_len.unwrap_or(usize::MAX));
        if capacity == 0 {
            candle_core::bail!("Metal warmup requires at least one KV slot");
        }
        let width = self
            .dflash_drafter
            .as_ref()
            .map_or(1, |d| d.num_speculative_tokens + 1);
        let decode = !prefill_only && capacity > width;
        let warm_decode = decode && self.has_dflash_drafter() && capacity > width + 1;
        let reserve = if decode {
            width + usize::from(warm_decode)
        } else {
            0
        };
        let prompt_len = 32
            .min(self.config.effective_prefill_chunk_size())
            .min(capacity - reserve);
        // Greedy sampling leaves the request RNG untouched. Override any model
        // penalties so that DFlash2 runs block verification during warmup.
        let params = SamplingParams {
            temperature: Some(0.),
            frequency_penalty: Some(0.),
            presence_penalty: Some(0.),
            ..Default::default()
        };
        let mut seq = Sequence::new(vec![0; prompt_len], block_size, params, &None, 0);
        seq.block_table = (0..seq.num_blocks() as u32).collect();
        #[cfg(feature = "metal-graph")]
        use crate::models::layers::metal_graph::CaptureScope;
        self.warming_up = true;
        let result = (|| -> Result<()> {
            let tokens = self.run(Seqs::SeqRefs(&[&seq]), true)?;
            if decode {
                seq.num_cached_tokens = prompt_len;
                seq.append_token(tokens[0]);
                let blocks = (prompt_len + reserve).div_ceil(block_size);
                seq.block_table
                    .extend(seq.block_table.len() as u32..blocks as u32);
                if warm_decode {
                    let anchor = self.run(Seqs::SeqRefs(&[&seq]), false)?;
                    seq.num_cached_tokens += 1;
                    seq.append_token(anchor[0]);
                }
                #[cfg(feature = "metal-graph")]
                let _capture = CaptureScope::enter();
                if self.has_dflash_drafter() {
                    self.run_dflash_decode(Seqs::SeqRefs(&[&seq]))?;
                } else {
                    self.run(Seqs::SeqRefs(&[&seq]), false)?;
                }
            }
            Ok(())
        })();
        self.warming_up = false;
        self.finished(seq.id);
        self.clear_blocks(seq.block_table)?;
        self.device.synchronize()?;
        self.device.as_metal_device()?.drop_unused_buffers()?;
        result?;
        if self.is_first_rank {
            let path = if !decode {
                "prefill"
            } else if self.has_dflash_drafter() {
                "prefill + DFlash2 verification"
            } else {
                "prefill + decode"
            };
            #[cfg(feature = "metal-graph")]
            let path = format!(
                "{path}, {} MLP graphs captured",
                if decode { CaptureScope::captured() } else { 0 }
            );
            let allocated = self
                .device
                .as_metal_device()?
                .device()
                .current_allocated_size();
            crate::log_info!(
                "Metal warmup complete ({path}, {:.2}s), {:.2} GB allocated including weights and KV cache",
                start.elapsed().as_secs_f32(),
                allocated as f64 / 1e9
            );
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub fn warmup_capture(&mut self) -> Result<()> {
        if matches!(self.model_type, ModelType::DeepSeekV4) {
            // attention.rs captures per-stream graphs for this model.
            return Ok(());
        }
        let kv_cache_lock = self.gpu_kv_cache.lock().unwrap();
        let kv_pairs = kv_cache_lock.as_pairs();
        if self.dflash_drafter.is_none()
            || !matches!(self.model_type, ModelType::Qwen4 | ModelType::MuseGlimmer)
        {
            self.decode_capturer.capture(&self.device, kv_pairs)?;
        }

        self.capture_dflash_draft()?;
        if self.mtp_num_speculative > 0 {
            // self.decode_capturer.model.sync()?;
            if let Some(mtp_cap) = &mut self.mtp_capturer {
                let label = if self.dflash_drafter.is_some() {
                    "DFlash2"
                } else {
                    "MTP"
                };
                crate::log_info!(
                    "Capturing {} verify graphs for up to {} draft tokens...",
                    label,
                    self.mtp_num_speculative
                );
                // Allocate shared rollback buffers at maximum width first.
                mtp_cap.capture_mtp(&self.device, kv_pairs, self.mtp_num_speculative)?;
                if self.dflash_drafter.is_some() && matches!(self.model_type, ModelType::Qwen4) {
                    for width in crate::speculative::dflash::SHORT_WINDOWS {
                        if width < self.mtp_num_speculative {
                            mtp_cap.capture_mtp(&self.device, kv_pairs, width)?;
                        }
                    }
                }
            }
        }

        match &self.model {
            Model::Qwen3_5(model) => model.reset_mamba_cache()?,
            Model::Qwen3_5MoE(model) => model.reset_mamba_cache()?,
            Model::Qwen4(model) => {
                model.reset_mamba_cache()?;
                model.reset_ple_state()?;
            }
            Model::Qwen3VL(model) => model.reset_mamba_cache()?,
            _ => {}
        }
        self.restored_prefix_sequences.write().clear();
        Ok(())
    }

    pub fn swap_kvcache(&self, mappings: HashMap<usize, usize>, swap_in: bool) -> Result<bool> {
        let tq_mode = attention_rs::get_turboquant_mode();
        let tq_full = matches!(
            tq_mode,
            Some(attention_rs::TurboquantMode::Turbo4) | Some(attention_rs::TurboquantMode::Turbo3)
        );

        if !tq_full {
            let gpu_cache = self.get_kv_cache();
            let cpu_cache = self.get_cpu_kv_cache();
            let (Some(gpu_pairs), Some(cpu_pairs)) = (gpu_cache.as_pairs(), cpu_cache.as_pairs())
            else {
                // DeepSeek V4 hybrid pages: CPU swap deferred.
                return Ok(true);
            };
            assert!(
                !gpu_pairs.is_empty() && !cpu_pairs.is_empty(),
                "Invalid kvcache tensors!"
            );
            let block_size_bytes = cpu_pairs[0].0.elem_count() / cpu_pairs[0].0.dim(0)?
                * cpu_pairs[0].0.dtype().size_in_bytes();
            for i in 0..gpu_pairs.len() {
                if swap_in {
                    cache::swap_blocks(&cpu_pairs[i].0, &gpu_pairs[i].0, &mappings)?;
                    cache::swap_blocks(&cpu_pairs[i].1, &gpu_pairs[i].1, &mappings)?;
                } else {
                    cache::swap_blocks(&gpu_pairs[i].0, &cpu_pairs[i].0, &mappings)?;
                    cache::swap_blocks(&gpu_pairs[i].1, &cpu_pairs[i].1, &mappings)?;
                }
            }
            let total_mb =
                (block_size_bytes * mappings.len() * gpu_pairs.len() * 2) as f32 / 1024.0 / 1024.0;
            if swap_in {
                crate::log_info!("{:.2} MB CPU KV cached blocks swapped in GPU!", total_mb);
            } else {
                crate::log_info!(
                    "{:.2} MB GPU KV cached blocks swapped out to CPU!",
                    total_mb
                );
            }
        }

        if let Some(cpu_tq) = &self.cpu_tq_cache {
            let num_layers = cpu_tq.len();
            for layer_idx in 0..num_layers {
                let cpu_layer = &cpu_tq[layer_idx];
                attention_rs::with_turboquant_layer(layer_idx, |gpu_layer, _| -> Result<()> {
                    if swap_in {
                        cache::swap_blocks(&cpu_layer.v_absmax, &gpu_layer.v_absmax, &mappings)?;
                        cache::swap_blocks(&cpu_layer.v_quant, &gpu_layer.v_quant, &mappings)?;
                        if let (Some(cpu_ka), Some(gpu_ka)) =
                            (&cpu_layer.k_absmax, &gpu_layer.k_absmax)
                        {
                            cache::swap_blocks(cpu_ka, gpu_ka, &mappings)?;
                        }
                        if let (Some(cpu_kq), Some(gpu_kq)) =
                            (&cpu_layer.k_quant, &gpu_layer.k_quant)
                        {
                            cache::swap_blocks(cpu_kq, gpu_kq, &mappings)?;
                        }
                    } else {
                        cache::swap_blocks(&gpu_layer.v_absmax, &cpu_layer.v_absmax, &mappings)?;
                        cache::swap_blocks(&gpu_layer.v_quant, &cpu_layer.v_quant, &mappings)?;
                        if let (Some(gpu_ka), Some(cpu_ka)) =
                            (&gpu_layer.k_absmax, &cpu_layer.k_absmax)
                        {
                            cache::swap_blocks(gpu_ka, cpu_ka, &mappings)?;
                        }
                        if let (Some(gpu_kq), Some(cpu_kq)) =
                            (&gpu_layer.k_quant, &cpu_layer.k_quant)
                        {
                            cache::swap_blocks(gpu_kq, cpu_kq, &mappings)?;
                        }
                    }
                    Ok(())
                })
                .transpose()?;
            }
            crate::log_info!(
                "TQ buffers {} ({} layers, {} blocks)",
                if swap_in { "swapped in" } else { "swapped out" },
                num_layers,
                mappings.len()
            );
        }

        Ok(true)
    }

    /// The PD transfer handle (the probe answer path reads it).
    pub fn transfer(&self) -> Option<&Arc<Transfer>> {
        self.transfer.as_ref()
    }

    /// Set this side's registration info before sending.
    pub fn set_register_info(&self, model_sig: crate::transfer::ModelSignature) {
        if let Some(t) = &self.transfer {
            let reg_info = t.build_register_info(model_sig.clone());
            t.set_register_info(reg_info);
        }
        if let Some(pool) = &self.prefiller_pool {
            for peer in pool.peers() {
                let reg_info = peer.build_register_info(model_sig.clone());
                peer.set_register_info(reg_info);
            }
        }
    }

    /// Send this side's registration to the peer(s).
    pub fn send_register(&self) -> Result<()> {
        if let Some(t) = &self.transfer { t.send_register()?; }
        if let Some(pool) = &self.prefiller_pool {
            for peer in pool.peers() { peer.send_register()?; }
        }
        Ok(())
    }

    /// The prefill dispatch (the D-side of the PD FSM). The pool path runs the
    /// instant dispatch decision (`PrefillerPool::dispatch`: the fresh probe
    /// round + the residence/load weighing) and executes its ship instruction
    /// (the state package BEFORE the request - the awareness gate's ordering).
    /// The 1:1 path keeps the master's pre-computed `ship` flag (legacy).
    pub fn transfer_prefill(
        &self,
        seq: &Sequence,
        d_cached_blocks: &[u32],
        ship: bool,
        d_cached_tokens: usize,
    ) -> Result<crate::runner::TransferPrefillResult> {
        if let Some(pool) = &self.prefiller_pool {
            if pool.is_empty() {
                candle_core::bail!("PD prefiller pool is empty");
            }
            // The instant dispatch FSM (the fresh bounded probe round happens
            // inside `dispatch`; the decision consumes only this round's values).
            let decision = pool.dispatch(seq.id, &seq.token_ids, seq.len(), d_cached_tokens);
            match decision {
                DispatchDecision::Local { reason } => {
                    return Ok(crate::runner::TransferPrefillResult {
                        success: true,
                        route: None,
                        local: true,
                        queued: false,
                        reason: reason.to_string(),
                    });
                }
                DispatchDecision::Queue { reason } => {
                    return Ok(crate::runner::TransferPrefillResult {
                        success: false,
                        route: None,
                        local: false,
                        queued: true,
                        reason: reason.to_string(),
                    });
                }
                DispatchDecision::Target { peer, reason, ship } => {
                    let mut reason = reason;
                    let mut needs_state = false;
                    if let Some(instr) = ship {
                        match self.execute_ship(pool, seq, peer, d_cached_blocks, instr)? {
                            ShipOutcome::Shipped => needs_state = true,
                            ShipOutcome::MissNs => reason = "ship_miss_degrade",
                            ShipOutcome::MissEw => reason = "ew_miss",
                        }
                    }
                    let url = pool.peer(peer).url().unwrap_or_default();
                    let ok = pool.peer(peer).transfer_prefill(seq, needs_state, d_cached_tokens)?;
                    let reason_str = reason.to_string();
                    return Ok(crate::runner::TransferPrefillResult {
                        success: ok,
                        route: Some((peer, reason_str.clone(), url)),
                        local: false,
                        queued: false,
                        reason: reason_str,
                    });
                }
            }
        }
        if let Some(transfer) = &self.transfer {
            if !transfer.is_client() {
                candle_core::bail!("PD server does not support prefill transfer, call this in the client!")
            }
            if ship {
                let (d_block_ids, kv_blobs, gdn_blobs) = self.cached_state_blobs(seq, d_cached_blocks)?;
                if !d_block_ids.is_empty() && (!kv_blobs.is_empty() || !gdn_blobs.is_empty()) {
                    transfer.ship_state(seq.id, &SwapState::new(
                        0, d_block_ids, kv_blobs, gdn_blobs, 0, d_cached_tokens,
                    ))?;
                }
            }
            let ok = transfer.transfer_prefill(seq, false, d_cached_tokens)?;
            let url = transfer.url().unwrap_or_default();
            return Ok(crate::runner::TransferPrefillResult {
                success: ok,
                route: Some((0, "single".to_string(), url)),
                local: false,
                queued: false,
                reason: "single".to_string(),
            });
        }
        candle_core::bail!("PD is not configured on this engine")
    }

    /// Execute the ship instruction (the state package, sent BEFORE the
    /// prefill request on the same in-order stream - the awareness gate).
    /// North-south: the D's cached blocks for `[delta_start, delta_end)` + the
    /// GDN wholesale at `delta_end`. East-west: the D relay (K5).
    fn execute_ship(
        &self,
        pool: &crate::transfer::PrefillerPool,
        seq: &Sequence,
        target: usize,
        d_cached_blocks: &[u32],
        instr: ShipInstruction,
    ) -> Result<ShipOutcome> {
        match instr.from {
            ShipSource::D => {
                if d_cached_blocks.is_empty() {
                    return Ok(ShipOutcome::MissNs);
                }
                let bs = seq.block_size.max(1);
                let start_b = (instr.delta_start / bs).min(d_cached_blocks.len());
                let end_b = (instr.delta_end / bs).min(d_cached_blocks.len());
                let (d_block_ids, kv_blobs, gdn_blobs) =
                    self.cached_state_blobs_range(seq, d_cached_blocks, start_b..end_b)?;
                if d_block_ids.is_empty() && gdn_blobs.is_empty() {
                    return Ok(ShipOutcome::MissNs);
                }
                if pd_debug() {
                    crate::log_info!(
                        "[disag-pd] D shipstate (FSM): seq={} target={} range=[{}..{}) d_blocks={} kv_blobs={} gdn_blobs={}",
                        seq.id, target, instr.delta_start, instr.delta_end,
                        d_block_ids.len(), kv_blobs.len(), gdn_blobs.len(),
                    );
                }
                pool.peer(target).ship_state(seq.id, &SwapState::new(
                    instr.delta_start, d_block_ids, kv_blobs, gdn_blobs, 0, instr.delta_end,
                ))?;
                Ok(ShipOutcome::Shipped)
            }
            ShipSource::Prefiller(h) => {
                // The east-west D relay: the holder's package via the D.
                // Leg 1 (control): ask the holder to ship its cached prefix
                // state (the master supplies the block ids, the holder's
                // runner builds the package).
                let holder = pool.peer(h);
                holder.send_ship_prefix_state(seq.id as u64, &seq.token_ids)?;
                let deadline = std::time::Instant::now()
                    + std::time::Duration::from_millis(pd_ship_wait_ms());
                let mut leg1 = false;
                loop {
                    match holder.take_ship_prefix_resp(seq.id as u64) {
                        Some(v) => {
                            leg1 = v;
                            break;
                        }
                        None => {
                            if std::time::Instant::now() >= deadline {
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_millis(25));
                        }
                    }
                }
                if !leg1 {
                    return Ok(ShipOutcome::MissEw);
                }
                // Leg 2 (data): the package lands on the D's side of the
                // holder's stream (bounded wait).
                let pkg: Option<SwapState> = loop {
                    if let Some(p) = holder.take_shipped_state(seq.id) {
                        break Some(p);
                    }
                    if std::time::Instant::now() >= deadline {
                        break None;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(25));
                };
                let Some(pkg) = pkg else {
                    return Ok(ShipOutcome::MissEw);
                };
                // The re-slice: the target keeps `[0, delta_start)`, receives
                // `[delta_start, delta_end)` (the KV rows narrowed to the
                // block range; the GDN state is wholesale at `delta_end`).
                let bs = seq.block_size.max(1);
                let start_b = (instr.delta_start / bs).min(pkg.d_block_ids.len());
                let end_b = (instr.delta_end / bs).min(pkg.d_block_ids.len());
                if start_b >= end_b {
                    return Ok(ShipOutcome::MissEw);
                }
                let sliced_d_ids: Vec<u32> = pkg.d_block_ids[start_b..end_b].to_vec();
                let mut sliced_kv = Vec::with_capacity(pkg.kv_blobs.len());
                for blob in &pkg.kv_blobs {
                    let t = blob.to_cpu_tensor()?.narrow(0, start_b, end_b - start_b)?;
                    sliced_kv.push(crate::transfer::cpu_tensor_to_blob(&t)?);
                }
                let sliced = SwapState::new(
                    instr.delta_start,
                    sliced_d_ids,
                    sliced_kv,
                    pkg.gdn_blobs,
                    0,
                    instr.delta_end,
                );
                if pd_debug() {
                    crate::log_info!(
                        "[disag-pd] D ew-relay: seq={} holder={} target={} range=[{}..{}) blocks={}",
                        seq.id, h, target, instr.delta_start, instr.delta_end, sliced.d_block_ids.len(),
                    );
                }
                pool.peer(target).ship_state(seq.id, &sliced)?;
                Ok(ShipOutcome::Shipped)
            }
        }
    }

    /// Resolve the D-side peer that serves a sequence: the pool's affined prefiller
    /// (the multi-P case) or the single `transfer` (the 1:1 case).
    fn pd_client_for(&self, seq_id: usize) -> Result<Option<&Arc<Transfer>>> {
        if let Some(pool) = &self.prefiller_pool {
            if !pool.is_empty() {
                let idx = pool.affinity(seq_id).ok_or_else(|| {
                    candle_core::Error::Msg(format!("PD pool has no recorded affinity for seq {}", seq_id))
                })?;
                return Ok(Some(pool.peer(idx)));
            }
        }
        Ok(self.transfer.as_ref())
    }

    /// The decoder's cached state for a sequence (the bidirectional transfer source).
    /// The full cached range (the 1:1 legacy path).
    fn cached_state_blobs(
        &self,
        seq: &Sequence,
        d_cached_blocks: &[u32],
    ) -> Result<(Vec<u32>, Vec<crate::transfer::KvTensorBlob>, Vec<crate::transfer::KvTensorBlob>)> {
        self.cached_state_blobs_range(seq, d_cached_blocks, 0..d_cached_blocks.len())
    }

    /// The decoder's cached state over a BLOCK RANGE of its cached prefix
    /// (the FSM ship instruction: the KV blobs cover `[range)` ONLY; the GDN
    /// state is wholesale at the holder's boundary).
    fn cached_state_blobs_range(
        &self,
        seq: &Sequence,
        d_cached_blocks: &[u32],
        range: std::ops::Range<usize>,
    ) -> Result<(Vec<u32>, Vec<crate::transfer::KvTensorBlob>, Vec<crate::transfer::KvTensorBlob>)> {
        let start = range.start.min(d_cached_blocks.len());
        let end = range.end.min(d_cached_blocks.len());
        if start >= end {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let guard = self.get_kv_cache();
        let pairs = guard.as_pairs().ok_or_else(|| {
            candle_core::Error::Msg("cached-state blobs need the KV pairs".into())
        })?;
        let num_blocks = end - start;
        let mapping: std::collections::HashMap<usize, usize> = d_cached_blocks[start..end]
            .iter()
            .enumerate()
            .map(|(i, &b)| (b as usize, i))
            .collect();
        let mut kv_blobs = Vec::new();
        for (k, v) in pairs.iter() {
            let k_cpu = crate::transfer::copy_blocks_to_cpu(k, &mapping, num_blocks)?;
            let v_cpu = crate::transfer::copy_blocks_to_cpu(v, &mapping, num_blocks)?;
            kv_blobs.push(crate::transfer::cpu_tensor_to_blob(&k_cpu)?);
            kv_blobs.push(crate::transfer::cpu_tensor_to_blob(&v_cpu)?);
        }
        let gdn_blobs = if self.gdn_pool_bases().is_empty() {
            Vec::new()
        } else {
            self.ensure_gdn_slot(seq.id)?;
            let ranges = self.gdn_pool_ranges(seq.id);
            let slot = self.gdn_slot_for_seq(seq.id)?.ok_or_else(|| {
                candle_core::Error::Msg(format!("seq {} is hybrid but has no Mamba slot", seq.id))
            })?;
            gdn_range_blobs_to_cpu(
                &GdnStateRef { slot, ranges },
                &self.gdn_pool_bases(),
            )?
        };
        Ok((d_cached_blocks[start..end].to_vec(), kv_blobs, gdn_blobs))
    }

    /// Pop the pending prefill (the awareness bit + the state package when it
    /// already arrived - in-order delivery makes package-before-request the
    /// normal case). The apply itself is orchestrated by the master (the seq
    /// must be allocated first so the KV rows land in its blocks).
    pub fn try_receive_prefill(
        &self,
        available_tokens: usize,
    ) -> Result<(bool, Option<(Sequence, bool, Option<SwapState>)>)> {
        if let Some(transfer) = &self.transfer {
            if transfer.is_client() {
                candle_core::bail!("PD client does not support try_receive_prefill!");
            }
            transfer.try_receive_prefill_request(available_tokens)
        } else {
            candle_core::bail!("KV Cache transfer engine is not initialized!");
        }
    }

    /// The prefill-finished check (the D side), nack-first. The status code:
    /// 0 = not finished, 1 = finished (the KV data is available), 2 = the P
    /// NACKed the seq (the awareness gate expired: the D re-dispatches).
    pub fn check_prefill_status(&self, seq_id: usize) -> Result<u8> {
        let Some(transfer) = self.pd_client_for(seq_id)? else {
            return Err(candle_core::Error::Msg(
                "KV Cache transfer engine is not initialized!".into(),
            ));
        };
        if !transfer.is_client() {
            candle_core::bail!("PD server does not support check prefill status!");
        }
        if transfer.take_nack(seq_id as u64) {
            return Ok(2);
        }
        Ok(if transfer.check_prefill_finished(seq_id)? { 1 } else { 0 })
    }

    pub fn send_kvcache(&self, seq: &Sequence, first_token: u32) -> Result<bool> {
        if let Some(transfer) = &self.transfer {
            if !transfer.is_server() {
                candle_core::bail!(
                    "PD client does not support send_kvcache, call this in the PD server!"
                )
            }
            let guard = self.get_kv_cache();
            let pairs = guard.as_pairs().ok_or_else(|| {
                candle_core::Error::Msg(
                    "PD KV transfer is not supported for DeepSeek V4 hybrid cache".into(),
                )
            })?;

            // The GDN (the hybrid-mamba) state as linearized pool ranges (the `GdnStateRef`).
            let gdn_state = if self.gdn_pool_ranges(seq.id).is_empty() {
                None
            } else {
                let slot = self.gdn_slot_for_seq(seq.id)?.ok_or_else(|| {
                    candle_core::Error::Msg(format!("seq {} has GDN ranges but no Mamba slot", seq.id))
                })?;
                Some(GdnStateRef { slot, ranges: self.gdn_pool_ranges(seq.id) })
            };
            let gdn_pool_bases = self.gdn_pool_bases();
            if pd_debug() {
                crate::log_info!(
                    "[disag-pd] P send_kvcache seq={} gdn_state={:?} gdn_pool_bases={}",
                    seq.id,
                    gdn_state.as_ref().map(|g| (g.slot, g.ranges.len())),
                    gdn_pool_bases.len(),
                );
            }
            transfer.transfer_kv_cache(seq, pairs, first_token, gdn_state.as_ref(), &gdn_pool_bases)
        } else {
            candle_core::bail!("KV Cache transfer engine is not initialized!")
        }
    }

    pub fn receive_kvcache(&self, seq: &Sequence) -> Result<(bool, u32, usize, usize, usize, usize, u64)> {
        if disagpd_debug() {
            crate::log_info!("[disagpd] receive_kvcache: seq={} BEFORE peer resolve", seq.id);
        }
        // Resolve the peer that served this seq's prefill: the pool's affined prefiller
        // (the multi-P case) or the single `transfer` (the 1:1 case).
        let peer: &Arc<Transfer> = if let Some(pool) = &self.prefiller_pool {
            if pool.is_empty() {
                candle_core::bail!("PD prefiller pool is empty");
            }
            let idx = pool.affinity(seq.id).ok_or_else(|| {
                candle_core::Error::Msg(format!("PD pool has no recorded affinity for seq {}", seq.id))
            })?;
            pool.peer(idx)
        } else if let Some(transfer) = &self.transfer {
            transfer
        } else {
            candle_core::bail!("KV Cache transfer engine is not initialized!");
        };
        if disagpd_debug() {
            crate::log_info!("[disagpd] receive_kvcache: seq={} AFTER peer resolve is_client={}", seq.id, peer.is_client());
        }
        if !peer.is_client() {
            candle_core::bail!(
                "PD server does not support receive_kvcache, call this in the PD client!"
            );
        }
        {
            let guard = self.get_kv_cache();
            let pairs = guard.as_pairs().ok_or_else(|| {
                candle_core::Error::Msg(
                    "PD KV transfer is not supported for DeepSeek V4 hybrid cache".into(),
                )
            })?;

            // Capture the GDN state + range blobs BEFORE `receive_kv_cache` (which restores
            // the KV and then cleans up the seq's `finished_data` entry).
            let gdn_state_ref = peer.gdn_state_ref(seq.id);
            let gdn_range_blobs = peer.gdn_range_blobs(seq.id);
            let has_gdn_state = gdn_state_ref.is_some();
            let has_gdn_range_blobs = gdn_range_blobs.is_some();
            let (kv_bytes, gdn_bytes) = peer.payload_bytes(seq.id);
            let prefill_ms = peer.prefill_ms(seq.id);
            if disagpd_debug() {
                crate::log_info!("[disagpd] receive_kvcache: seq={} BEFORE peer.receive_kv_cache gdn_state_ref={} gdn_range_blobs={} kv_bytes={} gdn_bytes={} prefill_ms={}", seq.id, has_gdn_state, has_gdn_range_blobs, kv_bytes, gdn_bytes, prefill_ms);
            }
            let result = peer.receive_kv_cache(seq, pairs);
            if disagpd_debug() {
                crate::log_info!("[disagpd] receive_kvcache: seq={} AFTER peer.receive_kv_cache result={:?}", seq.id, result);
            }
            // Ensure the decode side has a Mamba/GDN slot for this seq BEFORE the decode.
            self.ensure_gdn_slot(seq.id)?;
            // The GDN (the hybrid-mamba) state restore.
            if has_gdn_state {
                match gdn_range_blobs {
                    Some(blobs) => {
                        self.gdn_write_slot_blobs(seq.id, &blobs)?;
                    }
                    None => {
                        candle_core::bail!(
                            "seq {} advertised GDN state but no range blobs arrived; the transfer is incomplete",
                            seq.id
                        );
                    }
                }
            }

            if pd_debug() {
                crate::log_info!(
                    "[disag-pd] D receive_kvcache seq={} gdn_state_ref={} gdn_range_blobs={}",
                    seq.id,
                    has_gdn_state,
                    has_gdn_range_blobs,
                );
            }
            let (ret, first_token, sending_time, num_cached, kv_bytes, gdn_bytes, prefill_ms) = result?;
            Ok((ret, first_token, sending_time, num_cached, kv_bytes, gdn_bytes, prefill_ms))
        }
    }

    pub fn release_remote_kvcache(&self, seq_id: usize) -> Result<bool> {
        // The pool case (multi-prefiller D): the release goes to the peer the
        // seq was affined to; the release is idempotent on the P (the
        // `server_tasks` retain), so when the affinity record is gone the
        // release fans out to every peer.
        if let Some(pool) = &self.prefiller_pool {
            if !pool.is_empty() {
                if let Some(idx) = pool.affinity(seq_id) {
                    let t = pool.peer(idx);
                    if !t.is_client() {
                        candle_core::bail!("release_remote_kvcache should be called from PD client!");
                    }
                    return t.release_remote_kvcache(seq_id);
                }
                for peer in pool.peers() {
                    if peer.is_client() {
                        peer.release_remote_kvcache(seq_id)?;
                    }
                }
                return Ok(true);
            }
        }
        if let Some(transfer) = &self.transfer {
            if !transfer.is_client() {
                candle_core::bail!("release_remote_kvcache should be called from PD client!")
            }
            return transfer.release_remote_kvcache(seq_id);
        }
        Ok(false)
    }

    pub fn check_kvcache_release(&self, seq_id: usize) -> Result<bool> {
        if let Some(transfer) = &self.transfer {
            if transfer.is_client() {
                candle_core::bail!("try_check_kvcache_release should be called from PD server!")
            }
            transfer.check_kvcache_release(seq_id)
        } else {
            candle_core::bail!("KV Cache transfer engine is not initialized!")
        }
    }

    pub fn clear_blocks(&self, block_ids: Vec<u32>) -> Result<bool> {
        // V4.1 writes complete token slots. Each read is bounded by the
        // current position, so recycling a block needs no device memset.
        if let Model::DeepSeekV4(model) = &self.model {
            model.clear_blocks(&block_ids)?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::{guided_decoding_requests, Seqs};
    use crate::core::sequence::DecodeSequence;
    use crate::utils::config::SamplingParams;
    use llguidance::api::TopLevelGrammar;

    #[test]
    fn penalty_window_preserves_warmup_and_bounds_storage() {
        let mut history = super::PenaltyHistory::default();
        for token in 0..128 {
            history.push(token);
            assert!(history.context().is_empty());
        }
        history.push(128);
        assert_eq!(history.context(), (1..=128).collect::<Vec<_>>());
        for token in 129..1000 {
            history.push(token);
        }
        assert_eq!(history.0.len(), 129);
        assert_eq!(history.context(), (872..1000).collect::<Vec<_>>());
    }

    #[test]
    fn unaligned_prefill_resumes_on_noncontiguous_pages() {
        let mut seq = super::Sequence::new(vec![0; 11], 4, SamplingParams::default(), &None, -1);
        seq.num_cached_tokens = 3;
        seq.block_table = vec![7, 1, 9];
        let mut slots = vec![];
        super::append_prefill_slots(&mut slots, &seq, 8).unwrap();
        assert_eq!(slots, [31, 4, 5, 6, 7, 36, 37, 38]);
        seq.block_table.pop();
        assert!(super::append_prefill_slots(&mut vec![], &seq, 8).is_err());
    }

    fn decode_sequence(
        id: usize,
        grammar: Option<TopLevelGrammar>,
        reasoning_end_ids: Vec<u32>,
    ) -> DecodeSequence {
        let mut sampling_params = SamplingParams::new_with_max_tokens(16);
        sampling_params.grammar = grammar;
        sampling_params.guidance_reasoning_end_ids = reasoning_end_ids;
        DecodeSequence {
            id,
            last_token: 0,
            len: 1,
            output_len: 0,
            last_block_tokens: 1,
            block_table_last: 0,
            block_tables: vec![0],
            sampling_params,
        }
    }

    #[test]
    fn test_guided_decoding_requests_preserve_batch_rows() {
        let seqs = vec![
            decode_sequence(10, None, Vec::new()),
            decode_sequence(11, Some(TopLevelGrammar::from_regex("a+")), vec![42]),
            decode_sequence(12, None, Vec::new()),
            decode_sequence(13, Some(TopLevelGrammar::from_regex("b+")), vec![7, 8]),
        ];
        let seq_ids = seqs.iter().map(|seq| seq.id).collect::<Vec<_>>();

        let seqs = Seqs::DecodeVec(&seqs);
        let requests = guided_decoding_requests(&seqs, &seq_ids);

        assert_eq!(requests.len(), 4);
        assert!(requests[0].grammar.is_none());
        assert_eq!(requests[1].seq_id, 11);
        assert!(requests[1].grammar.is_some());
        assert_eq!(requests[1].reasoning_end_ids, &[42]);
        assert!(requests[2].grammar.is_none());
        assert_eq!(requests[3].seq_id, 13);
        assert!(requests[3].grammar.is_some());
        assert_eq!(requests[3].reasoning_end_ids, &[7, 8]);
    }
}
