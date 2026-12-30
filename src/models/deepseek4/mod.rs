//! DeepSeek V4.1 Flash. The model owns the sequence history, Engram
//! lookups and checkpoint layout. attention.rs owns the CUDA execution plan.
use crate::{
    models::layers::{
        distributed::{Comm, Rc},
        VarBuilderX,
    },
    utils::{
        config::{Config, EngineConfig},
        progress::ProgressLike,
    },
};
use attention_rs::InputMetadata;
use candle_core::{Device, Result, Tensor};
use parking_lot::RwLock;
use std::{path::PathBuf, sync::Arc};

// Use the checkpoint's fullwidth vertical bars in the special tokens.
pub(crate) const CHAT_TEMPLATE: &str = include_str!("chat_template.jinja");

const DEFAULT_CONTEXT: usize = 16384;
#[cfg(feature = "cuda")]
pub use attention_rs::deepseek_v4::decoder::MAX_CONTEXT;
#[cfg(not(feature = "cuda"))]
pub const MAX_CONTEXT: usize = 128 * 1024;
const V: usize = 129280;

/// The loader resolves these once, before dispatch to any runner. They travel
/// with the model's extra config, independent of the engine configuration ABI.
#[derive(serde::Serialize, serde::Deserialize)]
struct Settings {
    gguf: Option<PathBuf>,
    auto_context: bool,
    max_context: usize,
    parallelism: usize,
    layers: usize,
    engram_ram: bool,
    #[serde(default)]
    ngram_cache_mib: Option<usize>,
    #[serde(default)]
    ngram_gpu_cache_mib: Option<usize>,
    demand_experts: bool,
    #[serde(default)]
    uncached_single: bool,
    #[serde(default)]
    skip_unused_rows: bool,
    #[serde(default)]
    prefill_rows: Option<usize>,
    #[serde(default)]
    cpu_draft_threads: Option<usize>,
    #[serde(default)]
    cpu_expert_threads: Option<usize>,
    vram_mib: Option<usize>,
    draft: Option<PathBuf>,
}
impl Settings {
    fn read(engine: &EngineConfig) -> Result<Self> {
        Self::read_with_skip(
            engine,
            std::env::var("XINFER_V4_PROMPT_SKIP").as_deref() == Ok("1"),
        )
    }

    fn read_with_skip(engine: &EngineConfig, allow_skip: bool) -> Result<Self> {
        let number = |key: &str| {
            std::env::var(key)
                .ok()
                .map(|v| {
                    v.parse::<usize>().map_err(|_| {
                        candle_core::Error::msg(format!("expected an integer for {key}"))
                    })
                })
                .transpose()
        };
        let enabled =
            |key: &str| std::env::var(key).is_ok_and(|v| matches!(v.as_str(), "1" | "true"));
        let layers = number("XINFER_V4_LAYERS")?.unwrap_or(40);
        if !(1..=40).contains(&layers) {
            candle_core::bail!("XINFER_V4_LAYERS must be in 1..=40");
        }
        let width = engine
            .num_speculative_tokens
            .unwrap_or(if engine.draft_model.is_some() { 5 } else { 0 });
        if width > 5 || (engine.draft_model.is_some() && width == 0) {
            candle_core::bail!("DSpark-3 supports 1 through 5 speculative tokens");
        }
        let draft = if width > 0 {
            if layers != 40 || engine.device_ids.as_ref().is_some_and(|v| v.len() != 1) {
                candle_core::bail!("DSpark-3 requires all 40 layers on one GPU");
            }
            Some(PathBuf::from(
                engine
                    .draft_model
                    .as_ref()
                    .or_else(|| {
                        engine
                            .weight_path
                            .as_ref()
                            .filter(|p| !p.ends_with(".gguf"))
                    })
                    .ok_or_else(|| {
                        candle_core::Error::msg(
                            "supply --draft-model <DSpark GGUF or checkpoint directory>",
                        )
                    })?,
            ))
        } else {
            None
        };
        Ok(Self {
            // A reusable prefix may later end at any page boundary.
            uncached_single: engine.prefix_cache == Some(false) && engine.max_num_seqs == 1,
            skip_unused_rows: allow_skip && engine.prefix_cache == Some(false),
            draft,
            gguf: engine.weight_file.as_ref().map(PathBuf::from),
            auto_context: engine.max_model_len.is_none()
                && engine.device_ids.as_ref().map_or(true, |v| v.len() <= 1),
            max_context: context_len(engine),
            parallelism: parallelism(engine),
            layers,
            engram_ram: enabled("XINFER_V4_NGRAM_RAM"),
            ngram_cache_mib: number("XINFER_V4_NGRAM_CACHE_MIB")?,
            ngram_gpu_cache_mib: number("XINFER_V4_NGRAM_GPU_CACHE_MIB")?,
            demand_experts: enabled("XINFER_V4_DEMAND_EXPERTS"),
            prefill_rows: number("XINFER_V4_PREFILL_ROWS")?,
            cpu_expert_threads: number("XINFER_V4_CPU_EXPERT_THREADS")?,
            cpu_draft_threads: number("XINFER_V4_CPU_DRAFT_THREADS")?,
            vram_mib: number("XINFER_V4_VRAM_MIB")?,
        })
    }
}
fn context_len(engine: &EngineConfig) -> usize {
    // Independent ranks must agree on physical page numbering at init.
    let limit = if engine.device_ids.as_ref().is_some_and(|v| v.len() > 1) {
        DEFAULT_CONTEXT
    } else {
        MAX_CONTEXT
    };
    engine.max_model_len.unwrap_or(limit).min(MAX_CONTEXT)
}
fn parallelism(engine: &EngineConfig) -> usize {
    engine.max_num_seqs.clamp(1, 4)
}
pub(crate) fn is_checkpoint(path: &std::path::Path) -> bool {
    let path = if path.is_file() {
        path.parent().unwrap_or(path)
    } else {
        path
    };
    std::fs::File::open(path.join("config.json"))
        .ok()
        .and_then(|f| serde_json::from_reader::<_, serde_json::Value>(f).ok())
        .is_some_and(|v| v["model_type"] == "deepseek_v41")
}

#[cfg(feature = "cuda")]
mod batch;
#[cfg(feature = "cuda")]
mod dspark;
#[cfg(feature = "cuda")]
mod engram;
#[cfg(feature = "cuda")]
mod weights;
#[cfg(feature = "cuda")]
pub(crate) use weights::gguf_files;

pub struct DeepSeekV4ForCausalLM {
    #[cfg(feature = "cuda")]
    state: parking_lot::Mutex<batch::Backend>,
}

impl DeepSeekV4ForCausalLM {
    pub fn new(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        model: &Config,
        _dtype: candle_core::DType,
        _is_rope_i: bool,
        device: &Device,
        reporter: Arc<RwLock<Box<dyn ProgressLike>>>,
    ) -> Result<Self> {
        let paths = vb.weight_paths().unwrap_or_default();
        let original = paths
            .first()
            .and_then(|p| {
                if p.extension().is_some_and(|e| e == "gguf") {
                    Some(p.as_path())
                } else {
                    p.parent()
                }
            })
            .ok_or_else(|| candle_core::Error::msg("missing DeepSeek V4.1 weights"))?;
        #[cfg(feature = "cuda")]
        {
            let settings: Settings = serde_json::from_str(
                model
                    .extra_config_json
                    .as_deref()
                    .ok_or_else(|| candle_core::Error::msg("missing V4.1 model settings"))?,
            )
            .map_err(candle_core::Error::wrap)?;
            let loaded = batch::Backend::new(&settings, original, device, comm, |n| {
                reporter.write().set_progress(n)
            });
            reporter.write().set_progress(model.num_hidden_layers);
            let state = loaded.map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
            Ok(Self {
                state: parking_lot::Mutex::new(state),
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (original, device, comm, model, reporter);
            candle_core::bail!("DeepSeek V4.1 requires CUDA")
        }
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        _kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        metadata: &InputMetadata,
        embedded: bool,
    ) -> Result<Tensor> {
        if embedded {
            candle_core::bail!("DeepSeek V4.1 Engram requires token IDs")
        }
        #[cfg(feature = "cuda")]
        {
            let tables = metadata
                .block_tables_host
                .as_deref()
                .ok_or_else(|| candle_core::Error::msg("missing V4.1 block tables"))?;
            let ids = input_ids.flatten_all()?.to_vec1::<u32>()?;
            let pos = positions.flatten_all()?.to_vec1::<i64>()?;
            self.state
                .lock()
                .forward(
                    &ids,
                    &pos,
                    tables,
                    metadata.seqlens.as_deref(),
                    metadata.is_prefill,
                    metadata
                        .sequence_ids
                        .as_deref()
                        .ok_or_else(|| candle_core::Error::msg("missing V4.1 sequence IDs"))?,
                )
                .map_err(|e| candle_core::Error::Msg(format!("{e:#}")))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (metadata, input_ids, positions);
            candle_core::bail!("DeepSeek V4.1 requires CUDA")
        }
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn verify_dspark(
        &self,
        request: usize,
        token: u32,
        position: usize,
        pages: &[u32],
        width: usize,
    ) -> Result<crate::speculative::MtpVerifyResult> {
        let mut state = self.state.lock();
        let active = width > 0 && state.policy.enable(request);
        let start = std::time::Instant::now();
        let (draft, logits) = state
            .verify_dspark(
                request,
                token,
                position,
                pages,
                if active { width } else { 0 },
            )
            .map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
        let result = crate::speculative::verify_draft_greedy(&logits, &draft)?;
        if width > 0 {
            state.policy.observe(start.elapsed(), result.num_accepted);
        }
        Ok(result)
    }
    pub(crate) fn clear_blocks(&self, blocks: &[u32]) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.state.lock().clear_blocks(blocks)?;
        #[cfg(not(feature = "cuda"))]
        let _ = blocks;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cache_allocation(
        &self,
        cfg: &EngineConfig,
    ) -> crate::utils::kvcache_allocator::KVCacheAllocation {
        let state = self.state.lock();
        let decoder = &state.decoder;
        let tokens = decoder.num_blocks * cfg.block_size;
        crate::utils::kvcache_allocator::KVCacheAllocation {
            num_gpu_blocks: decoder.num_blocks,
            num_cpu_blocks: 0,
            max_num_seqs: cfg.max_num_seqs,
            max_model_len: decoder.max_context,
            kvcache_memory_bytes: decoder.kv_bytes,
            max_num_batched_tokens: cfg.effective_prefill_chunk_size().min(tokens),
            max_kv_cache_tokens: tokens,
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn observe_cache(&self, observer: engram::Observer) {
        self.state.lock().monitor.observer = Some(observer);
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn release_sequence_state(&self, id: usize) {
        self.state.lock().monitor.finish(id);
    }
    pub fn get_vocab_size(&self) -> usize {
        V
    }
}

pub(crate) fn text_config(
    text: Option<serde_json::Value>,
    architectures: Option<Vec<String>>,
    engine: &EngineConfig,
) -> Result<Config> {
    use crate::utils::config::{EosTokenId, KvCacheDtype};
    if !matches!(engine.kvcache_dtype, KvCacheDtype::Auto)
        || engine.pd_config.is_some()
        || engine.lora.enabled()
        || engine.isq.is_some()
        || engine.num_nodes != 1
    {
        candle_core::bail!(
            "V4.1 requires single-node inference, the native KV cache and no ISQ, LoRA or PD"
        );
    }
    if engine.max_model_len == Some(0) || engine.max_num_seqs == 0 {
        candle_core::bail!("empty V4.1 sequence capacity");
    }
    let settings = Settings::read(engine)?;
    let devices = engine.device_ids.as_deref().unwrap_or(&[0]);
    if devices.len() > 1
        && (!cfg!(feature = "nccl")
            || devices.len() != 2
            || devices[0] == devices[1]
            || settings.layers <= 20)
    {
        candle_core::bail!(
            "V4.1 layer sharding requires cuda,nccl, two distinct GPUs and more than 20 layers"
        );
    }
    let mut config: Config =
        serde_json::from_value(text.ok_or_else(|| candle_core::Error::msg("missing text_config"))?)
            .map_err(candle_core::Error::wrap)?;
    config.extra_config_json =
        Some(serde_json::to_string(&settings).map_err(candle_core::Error::wrap)?);
    config.architectures = architectures;
    config.is_multi_model = Some(false);
    // The kernel owns its rotary coefficients. Generic YaRN scaling would
    // incorrectly advertise the original checkpoint's million-token limit.
    config.rope_scaling = None;
    config.max_position_embeddings = MAX_CONTEXT;
    if engine.max_model_len.is_some_and(|n| n > MAX_CONTEXT) {
        crate::log_warn!("Capping DeepSeek V4.1 context to {MAX_CONTEXT} tokens");
    }
    if config.hidden_size != 5120
        || config.num_hidden_layers != 40
        || config.num_attention_heads != 64
        || config.vocab_size != Some(V)
        || config.head_dim != Some(512)
    {
        candle_core::bail!("Expected DeepSeek V4.1 Flash text configuration");
    }
    config.bos_token_id = Some(0);
    config.eos_token_id = Some(EosTokenId::Single(1));
    Ok(config)
}

pub(crate) fn page_bytes() -> usize {
    #[cfg(feature = "cuda")]
    {
        attention_rs::deepseek_v4::decoder::page_bytes()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

pub(crate) fn plan_cache(engine: &mut EngineConfig) {
    // The model settings already own this path. Use the engine's native
    // MTP scheduler and avoid loading a second, generic DFlash model.
    if engine.draft_model.take().is_some() {
        engine.num_speculative_tokens.get_or_insert(5);
    }
    engine.config_model_len = Some(MAX_CONTEXT);
    #[cfg(feature = "cuda")]
    {
        engine.block_size = attention_rs::deepseek_v4::decoder::BLOCK_SIZE;
    }
    engine.disable_cuda_graph = true;
    engine.cpu_mem_fold = Some(0.);
    let len = context_len(engine);
    engine.max_model_len = Some(len);
    engine.max_num_parallel_reqs = engine.max_num_seqs;
    engine.num_blocks = len.div_ceil(engine.block_size) * parallelism(engine);
    engine.max_kv_cache_tokens = engine.num_blocks * engine.block_size;
    // Upper bound until the runner has measured free VRAM after dense weights.
    engine.kvcache_memory_bytes = engine.num_blocks * page_bytes();
    engine.max_num_batched_tokens = engine
        .effective_prefill_chunk_size()
        .min(engine.max_kv_cache_tokens);
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    #[test]
    fn dspark_uses_native_scheduler_for_both_weight_sources() -> Result<()> {
        let mut cfg = EngineConfig {
            weight_path: Some("original".into()),
            device_ids: Some(vec![0]),
            num_speculative_tokens: Some(3),
            ..Default::default()
        };
        assert_eq!(Settings::read(&cfg)?.draft, Some(PathBuf::from("original")));
        cfg.draft_model = Some("dspark.gguf".into());
        cfg.num_speculative_tokens = None;
        assert_eq!(
            Settings::read(&cfg)?.draft,
            Some(PathBuf::from("dspark.gguf"))
        );
        plan_cache(&mut cfg);
        assert_eq!(cfg.num_speculative_tokens, Some(5));
        assert!(crate::speculative::uses_builtin_mtp(&cfg));
        assert!(!crate::speculative::uses_dflash(&cfg));
        cfg.num_speculative_tokens = Some(6);
        assert!(Settings::read(&cfg).is_err());
        cfg.num_speculative_tokens = Some(3);
        cfg.device_ids = Some(vec![0, 1]);
        assert!(Settings::read(&cfg).is_err());
        Ok(())
    }

    #[test]
    fn only_uncached_prompts_can_skip_rows() -> Result<()> {
        let mut cfg = EngineConfig {
            prefix_cache: Some(false),
            weight_path: Some("original".into()),
            device_ids: Some(vec![0]),
            ..Default::default()
        };
        cfg.max_num_seqs = 2;
        assert!(!Settings::read_with_skip(&cfg, true)?.uncached_single);
        cfg.max_num_seqs = 1;
        let full = Settings::read_with_skip(&cfg, false)?;
        assert!(!full.skip_unused_rows);
        assert!(full.uncached_single);
        assert!(Settings::read_with_skip(&cfg, true)?.skip_unused_rows);
        cfg.prefix_cache = Some(true);
        assert!(!Settings::read_with_skip(&cfg, true)?.uncached_single);
        assert!(!Settings::read_with_skip(&cfg, true)?.skip_unused_rows);
        cfg.prefix_cache = Some(false);
        cfg.num_speculative_tokens = Some(5);
        assert!(Settings::read_with_skip(&cfg, true)?.skip_unused_rows);
        cfg.prefix_cache = Some(true);
        assert!(!Settings::read_with_skip(&cfg, true)?.skip_unused_rows);
        Ok(())
    }

    #[test]
    fn engram_gpu_budget_is_independent_of_kv_layout() -> anyhow::Result<()> {
        let cfg = EngineConfig {
            max_num_seqs: 1,
            max_model_len: Some(131072),
            ..Default::default()
        };
        let mut settings = Settings::read(&cfg)?;
        settings.prefill_rows = None;
        settings.ngram_gpu_cache_mib = None;
        let mut plan = settings.plan(0..40);
        for (budget, compact) in [(12400, true), (30720, true), (80000, false)] {
            plan.vram_mib = Some(budget);
            assert_eq!(plan.compact(true, true, budget << 20), compact);
            assert_eq!(plan.engram_cache_bytes()?, 500 << 20);
        }
        settings.ngram_gpu_cache_mib = Some(1024);
        let settings: Settings = serde_json::from_str(&serde_json::to_string(&settings)?)?;
        assert_eq!(settings.plan(0..40).engram_cache_bytes()?, 1024 << 20);
        assert_eq!(settings.plan(20..40).engram_cache_bytes()?, 0);
        plan.engram_cache_mib = Some(0);
        assert_eq!(plan.engram_cache_bytes()?, 0);
        plan.engram_cache_mib = Some(usize::MAX);
        assert!(plan.engram_cache_bytes().is_err());
        plan.parallelism = 2;
        assert_eq!(plan.engram_cache_bytes()?, 0);
        Ok(())
    }

    #[test]
    fn compact_kv_budget_at_128k() {
        let cfg = EngineConfig {
            max_num_seqs: 1,
            max_model_len: Some(131072),
            prefix_cache: Some(false),
            ..Default::default()
        };
        let mut plan = Settings::read(&cfg).unwrap().plan(0..40);
        plan.vram_mib = Some(27744);
        plan.prefill_rows = None;
        assert!(plan.compact(true, true, 27744 << 20));
        assert!(plan.compact(true, false, 27744 << 20));
        let mib = 1 << 20;
        assert_eq!(plan.kv_bytes(true, true), (1484 * mib, 12 * mib));
        assert_eq!(plan.kv_bytes(false, true), (13056 * mib, 768 * mib));
        assert!(plan.fit_context(1024 * mib, true, true).is_err());
        plan.auto_context = true;
        plan.fit_context(856 * mib, true, true).unwrap();
        assert_eq!(plan.max_context, 65536);
        assert_eq!(plan.kv_bytes(true, true), (844 * mib, 12 * mib));
        plan.uncached_single = false;
        assert!(plan.compact(true, true, 27744 << 20));
    }

    #[test]
    fn scheduler_and_runner_agree_on_capacity() {
        for (requests, context) in [
            (1, None),
            (2, Some(129)),
            (8, Some(32768)),
            (1, Some(131072)),
            (1, Some(131073)),
        ] {
            let mut cfg = EngineConfig {
                max_num_seqs: requests,
                max_model_len: context,
                prefill_chunk_size: 8192,
                ..Default::default()
            };
            let settings = Settings::read(&cfg).unwrap();
            plan_cache(&mut cfg);
            assert_eq!(
                cfg.num_blocks,
                settings.max_context.div_ceil(cfg.block_size) * settings.parallelism
            );
            assert_eq!(cfg.max_num_parallel_reqs, requests);
            assert_eq!(cfg.max_kv_cache_tokens, cfg.num_blocks * 64);
            assert_eq!(
                cfg.max_model_len,
                Some(context.unwrap_or(MAX_CONTEXT).min(MAX_CONTEXT))
            );
        }
    }
}
