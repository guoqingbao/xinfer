//! DeepSeek V4.1 Flash. The model owns the sequence history, Engram
//! lookups and checkpoint layout. attention.rs owns the device execution plan.
use crate::{
    models::layers::{
        distributed::{Comm, Rc},
        VarBuilderX,
    },
    utils::{
        config::{Config, EngineConfig, GenerationConfig},
        progress::ProgressLike,
    },
};
use attention_rs::deepseek_v4::decoder::{index_source, DSPARK_TAPS};
use attention_rs::InputMetadata;
use candle_core::{Device, Result, Tensor};
use parking_lot::RwLock;
use std::{path::PathBuf, sync::Arc};

// Use the checkpoint's fullwidth vertical bars in the special tokens.
pub(crate) const CHAT_TEMPLATE: &str = include_str!("chat_template.jinja");

pub use attention_rs::deepseek_v4::decoder::MAX_CONTEXT;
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
    fn read(engine: &EngineConfig, depth: usize) -> Result<Self> {
        Self::read_with_skip(
            engine,
            depth,
            std::env::var("XINFER_V4_PROMPT_SKIP").as_deref() == Ok("1"),
        )
    }

    fn read_with_skip(engine: &EngineConfig, depth: usize, allow_skip: bool) -> Result<Self> {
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
        let layers = number("XINFER_V4_LAYERS")?.unwrap_or(depth);
        if !(1..=depth).contains(&layers) {
            candle_core::bail!("XINFER_V4_LAYERS must be in 1..={depth}");
        }
        let width = engine
            .num_speculative_tokens
            .unwrap_or(if engine.draft_model.is_some() { 5 } else { 0 });
        if width > 5 || (engine.draft_model.is_some() && width == 0) {
            candle_core::bail!("DSpark-3 supports 1 through 5 speculative tokens");
        }
        let draft = if width > 0 {
            if layers != depth || layers < DSPARK_TAPS {
                candle_core::bail!("DSpark-3 requires all {depth} target layers");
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
        let devices = engine.device_ids.as_deref().unwrap_or(&[0]);
        if devices.is_empty()
            || (devices.len() > 1 && !cfg!(all(feature = "cuda", feature = "nccl")))
            || devices
                .iter()
                .enumerate()
                .any(|(i, id)| devices[..i].contains(id))
        {
            candle_core::bail!("V4.1 requires one GPU or distinct GPUs with CUDA and NCCL");
        }
        partitions(layers, devices.len(), draft.is_some())?;
        if layers < depth {
            crate::log_warn!("Partial V4.1 diagnostic run with {layers} of {depth} layers");
        }
        let ngram_cache_mib = host_cache::resolve(engine.prompt_ngram_cache)
            .map_err(|e| candle_core::Error::msg(e.to_string()))?;
        Ok(Self {
            // A reusable prefix may later end at any page boundary.
            uncached_single: engine.prefix_cache == Some(false) && engine.max_num_seqs == 1,
            skip_unused_rows: allow_skip && engine.prefix_cache == Some(false),
            draft,
            gguf: engine.weight_file.as_ref().map(PathBuf::from),
            auto_context: engine.max_model_len.is_none(),
            max_context: context_len(engine),
            parallelism: parallelism(engine),
            layers,
            engram_ram: ngram_cache_mib.is_none(),
            ngram_cache_mib,
            ngram_gpu_cache_mib: number("XINFER_V4_NGRAM_GPU_CACHE_MIB")?,
            demand_experts: enabled("XINFER_V4_DEMAND_EXPERTS"),
            prefill_rows: number("XINFER_V4_PREFILL_ROWS")?,
            cpu_expert_threads: number("XINFER_V4_CPU_EXPERT_THREADS")?,
            cpu_draft_threads: number("XINFER_V4_CPU_DRAFT_THREADS")?,
            vram_mib: number("XINFER_V4_VRAM_MIB")?,
        })
    }
}
// A stage can start where the checkpoint recomputes the key selection.
// Choose the closest legal cut to each proportional boundary, reserving
// enough cuts for later ranks and keeping all DSpark taps on the last one.
fn partitions(layers: usize, ranks: usize, draft: bool) -> Result<Vec<std::ops::Range<usize>>> {
    let tail = if draft { DSPARK_TAPS } else { 1 };
    if ranks == 0 || layers < tail || layers > i32::MAX as usize {
        candle_core::bail!("invalid V4.1 depth or rank count");
    }
    if ranks == 1 {
        return Ok(std::iter::once(0..layers).collect());
    }
    let cuts = (1..=layers - tail)
        .filter(|&i| index_source(i))
        .collect::<Vec<_>>();
    if ranks > cuts.len() + 1 {
        candle_core::bail!(
            "V4.1 layout with {layers} layers supports at most {} ranks",
            cuts.len() + 1
        );
    }
    let mut start = 0;
    let mut next = 0;
    let mut stages = Vec::with_capacity(ranks);
    for rank in 1..ranks {
        let last = cuts.len() - (ranks - rank);
        let distance = |i: usize| (cuts[i] * ranks).abs_diff(layers * rank);
        while next < last && distance(next + 1) <= distance(next) {
            next += 1;
        }
        let end = cuts[next];
        stages.push(start..end);
        start = end;
        next += 1;
    }
    stages.push(start..layers);
    Ok(stages)
}

fn context_len(engine: &EngineConfig) -> usize {
    engine.max_model_len.unwrap_or(MAX_CONTEXT).min(MAX_CONTEXT)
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

mod batch;
mod dspark;
mod engram;
pub(crate) mod host_cache;
mod weights;
pub(crate) use weights::gguf_files;
pub(crate) const ENGRAM_ROWS: [usize; 2] = engram::ROWS;

// DSpark GGUF loading only maps the file and validates the tensor directory.
pub(crate) fn check_dspark(path: &std::path::Path, layers: usize) -> anyhow::Result<()> {
    dspark::load(path, layers).map(drop)
}

pub struct DeepSeekV4ForCausalLM {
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
        let settings: Settings = serde_json::from_str(
            model
                .extra_config_json
                .as_deref()
                .ok_or_else(|| candle_core::Error::msg("missing V4.1 model settings"))?,
        )
        .map_err(candle_core::Error::wrap)?;
        let loaded = batch::Backend::new(&settings, original, device, comm, |event| match event {
            batch::Loading::Layers(n) => reporter.write().set_progress(n),
            batch::Loading::Engram(load) => reporter.write().set_engram_progress(load),
        });
        reporter.write().set_progress(model.num_hidden_layers);
        let state = loaded.map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
        Ok(Self {
            state: parking_lot::Mutex::new(state),
        })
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
    pub(crate) fn verify_dspark(
        &self,
        request: usize,
        token: u32,
        position: usize,
        pages: &[u32],
        width: usize,
        sample: impl FnOnce(&Tensor) -> Result<Vec<u32>>,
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
        let result = state.verify_result(&logits, &draft, sample)?;
        if width > 0 {
            state.policy.observe(start.elapsed(), result.num_accepted);
        }
        Ok(result)
    }
    pub(crate) fn clear_blocks(&self, blocks: &[u32]) -> Result<()> {
        self.state.lock().clear_blocks(blocks)
    }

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

    pub(crate) fn observe_cache(&self, observer: engram::Observer) {
        self.state.lock().monitor.observer = Some(observer);
    }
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
    let mut config: Config =
        serde_json::from_value(text.ok_or_else(|| candle_core::Error::msg("missing text_config"))?)
            .map_err(candle_core::Error::wrap)?;
    config.architectures = architectures;
    configure(config, engine)
}

/// Apply the same decoder and cache limits to HF and embedded GGUF settings.
pub(crate) fn configure(mut config: Config, engine: &EngineConfig) -> Result<Config> {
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
    #[cfg(feature = "metal")]
    if engine.weight_file.is_none() {
        candle_core::bail!("DeepSeek V4.1 on Metal requires --m <GGUF backbone> --ngram <Engram GGUF or directory>");
    }
    let settings = Settings::read(engine, config.num_hidden_layers)?;
    config.extra_config_json =
        Some(serde_json::to_string(&settings).map_err(candle_core::Error::wrap)?);
    config.is_multi_model = Some(false);
    // The kernel owns its rotary coefficients. Generic YaRN scaling would
    // incorrectly advertise the original checkpoint's million-token limit.
    config.rope_scaling = None;
    config.max_position_embeddings = MAX_CONTEXT;
    if engine.max_model_len.is_some_and(|n| n > MAX_CONTEXT) {
        crate::log_warn!("Capping DeepSeek V4.1 context to {MAX_CONTEXT} tokens");
    }
    if config.hidden_size != 5120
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

pub(crate) use attention_rs::deepseek_v4::decoder::page_bytes;

pub(crate) fn gguf_sampling(
    metadata: &std::collections::HashMap<String, candle_core::quantized::gguf_file::Value>,
) -> Result<GenerationConfig> {
    use candle_core::quantized::gguf_file::Value;
    let top_k = match metadata.get("general.sampling.top_k") {
        Some(Value::I32(k)) => Some(*k as isize),
        Some(value) => Some(value.to_u32()? as isize),
        None => None,
    };
    Ok(GenerationConfig {
        temperature: metadata
            .get("general.sampling.temp")
            .map(Value::to_f32)
            .transpose()?,
        top_p: metadata
            .get("general.sampling.top_p")
            .map(Value::to_f32)
            .transpose()?,
        top_k,
        ..Default::default()
    })
}

pub(crate) fn plan_cache(engine: &mut EngineConfig, layers: usize) {
    // The model settings already own this path. Use the engine's native
    // MTP scheduler and avoid loading a second, generic DFlash model.
    if engine.draft_model.take().is_some() {
        engine.num_speculative_tokens.get_or_insert(5);
    }
    // Official V4.1 Flash defaults for both ordinary and speculative decoding.
    // Preserve configured checkpoint and launch values. Requests override both.
    let generation = engine.generation_cfg.get_or_insert_with(Default::default);
    generation.temperature.get_or_insert(1.);
    generation.top_p.get_or_insert(1.);
    engine.config_model_len = Some(MAX_CONTEXT);
    engine.block_size = attention_rs::deepseek_v4::decoder::BLOCK_SIZE;
    engine.disable_cuda_graph = true;
    engine.cpu_mem_fold = Some(0.);
    let len = context_len(engine);
    engine.max_model_len = Some(len);
    engine.max_num_parallel_reqs = engine.max_num_seqs;
    engine.num_blocks = len.div_ceil(engine.block_size) * parallelism(engine);
    engine.max_kv_cache_tokens = engine.num_blocks * engine.block_size;
    // Upper bound until the runner has measured free VRAM after dense weights.
    engine.kvcache_memory_bytes = engine.num_blocks * page_bytes(layers);
    engine.max_num_batched_tokens = engine
        .effective_prefill_chunk_size()
        .min(engine.max_kv_cache_tokens);
}

#[cfg(test)]
fn test_gguf_depth() -> anyhow::Result<usize> {
    let path = PathBuf::from(std::env::var("XINFER_TEST_GGUF")?);
    let mut file = std::fs::File::open(&gguf_files(&path)?[0])?;
    let header = candle_core::quantized::gguf_file::Content::read(&mut file)?;
    Ok(header.metadata["deepseek41.block_count"].to_u32()? as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    const FIXTURE_DEPTH: usize = 40;
    #[test]
    #[ignore = "compare a cached DeepSeek metadata shard with its reference tokenizer"]
    fn embedded_gguf_tokenizer_matches_reference() -> anyhow::Result<()> {
        use crate::utils::downloader::ModelPaths;
        let shard = PathBuf::from(std::env::var("XINFER_TEST_GGUF")?);
        let paths = ModelPaths {
            filenames: gguf_files(&shard)?,
            deepseek_engram: Some("engram.gguf".into()),
            ..Default::default()
        };
        let cfg = EngineConfig {
            gguf_paths: Some(paths),
            weight_file: Some(shard.to_string_lossy().into_owned()),
            draft_model: Some("dspark.gguf".into()),
            max_num_seqs: 1,
            num_nodes: 1,
            ..Default::default()
        };
        let (paths, gguf, config, tokens, actual, _) = crate::utils::init_config_tokenizer(&cfg)?;
        assert!(gguf && paths.uses_native_loader());
        assert_eq!(config.architectures.unwrap()[0], "DeepseekV41ForCausalLM");
        assert_eq!(config.max_position_embeddings, MAX_CONTEXT);
        assert!(tokens.chat_template.is_some());
        let settings: Settings =
            serde_json::from_str(config.extra_config_json.as_deref().unwrap())?;
        assert_eq!(settings.gguf, Some(shard));
        assert_eq!(settings.draft, Some("dspark.gguf".into()));
        let reference = tokenizers::Tokenizer::from_file(std::env::var("XINFER_TEST_TOKENIZER")?)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(actual.get_vocab(true).len(), V);
        assert!(actual.get_vocab(true) == reference.get_vocab(true));
        let text = [
            "Hello, world! 1234567890 中文123abかなカナ\n\t  ",
            "Let’s test .foo(bar) #abc <think>abc</think> ｜DSML｜ <dsml:invoke",
            "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜><think>🦀</think><｜end▁of▁sentence｜>",
            "e\u{301} ↔ naïve 👩‍💻 \r\n  def token(x): return x+1",
        ];
        for s in text {
            let a = actual.encode(s, false).map_err(anyhow::Error::msg)?;
            let b = reference.encode(s, false).map_err(anyhow::Error::msg)?;
            assert_eq!(a.get_ids(), b.get_ids(), "{s}");
        }
        for skip in [false, true] {
            let ids: Vec<u32> = (0..V as u32).collect();
            for chunk in ids.chunks(256) {
                let a = actual.decode(chunk, skip).map_err(anyhow::Error::msg)?;
                let b = reference.decode(chunk, skip).map_err(anyhow::Error::msg)?;
                assert!(a == b, "different decode at {} skip={skip}", chunk[0]);
            }
        }
        Ok(())
    }

    #[test]
    fn dspark_preserves_model_sampling_and_uses_official_fallback() -> Result<()> {
        use candle_core::quantized::gguf_file::Value;
        for width in [None, Some(3)] {
            let mut cfg = EngineConfig {
                num_speculative_tokens: width,
                ..Default::default()
            };
            plan_cache(&mut cfg, FIXTURE_DEPTH);
            let generation = cfg.generation_cfg.as_ref().unwrap();
            assert_eq!(generation.temperature, Some(1.));
            assert_eq!(generation.top_p, Some(1.));
            assert_eq!(generation.top_k, None);
            cfg.generation_cfg = Some(gguf_sampling(
                &[
                    ("general.sampling.temp".into(), Value::F32(0.7)),
                    ("general.sampling.top_p".into(), Value::F32(0.95)),
                    ("general.sampling.top_k".into(), Value::U32(32)),
                ]
                .into(),
            )?);
            plan_cache(&mut cfg, FIXTURE_DEPTH);
            let generation = cfg.generation_cfg.as_ref().unwrap();
            assert_eq!(generation.temperature, Some(0.7));
            assert_eq!(generation.top_p, Some(0.95));
            assert_eq!(generation.top_k, Some(32));
            cfg.generation_cfg.as_mut().unwrap().temperature = Some(0.);
            plan_cache(&mut cfg, FIXTURE_DEPTH);
            assert_eq!(cfg.generation_cfg.unwrap().temperature, Some(0.));
        }
        Ok(())
    }

    #[test]
    fn dspark_uses_native_scheduler_for_both_weight_sources() -> Result<()> {
        let mut cfg = EngineConfig {
            weight_path: Some("original".into()),
            device_ids: Some(vec![0]),
            num_speculative_tokens: Some(3),
            ..Default::default()
        };
        assert_eq!(
            Settings::read(&cfg, FIXTURE_DEPTH)?.draft,
            Some(PathBuf::from("original"))
        );
        cfg.draft_model = Some("dspark.gguf".into());
        cfg.num_speculative_tokens = None;
        assert_eq!(
            Settings::read(&cfg, FIXTURE_DEPTH)?.draft,
            Some(PathBuf::from("dspark.gguf"))
        );
        plan_cache(&mut cfg, FIXTURE_DEPTH);
        assert_eq!(cfg.num_speculative_tokens, Some(5));
        assert_eq!(cfg.generation_cfg.as_ref().unwrap().temperature, Some(1.));
        assert!(crate::speculative::uses_builtin_mtp(&cfg));
        assert!(!crate::speculative::uses_dflash(&cfg));
        cfg.num_speculative_tokens = Some(6);
        assert!(Settings::read(&cfg, FIXTURE_DEPTH).is_err());
        cfg.num_speculative_tokens = Some(3);
        cfg.device_ids = Some(vec![0, 1]);
        assert_eq!(
            Settings::read(&cfg, FIXTURE_DEPTH).is_ok(),
            cfg!(feature = "nccl")
        );
        for invalid in [vec![], vec![1, 1], vec![0, 1, 0]] {
            cfg.device_ids = Some(invalid);
            assert!(Settings::read(&cfg, FIXTURE_DEPTH).is_err());
        }
        Ok(())
    }

    #[test]
    fn partitions_follow_checkpoint_depth() -> Result<()> {
        assert_eq!(partitions(40, 2, true)?, [0..20, 20..40]);
        assert_eq!(partitions(40, 4, true)?, [0..8, 8..20, 20..32, 32..40]);
        assert_eq!(
            partitions(40, 8, true)?,
            [0..8, 8..14, 14..20, 20..24, 24..28, 28..32, 32..36, 36..40]
        );
        for depth in [36, 40, 43, 48, 72] {
            for ranks in 1..=8 {
                let stages = partitions(depth, ranks, true)?;
                assert_eq!(stages.len(), ranks);
                assert!(stages.last().unwrap().len() >= DSPARK_TAPS);
                assert!(stages.iter().skip(1).all(|s| index_source(s.start)));
                assert!(stages.into_iter().flatten().eq(0..depth));
            }
        }
        assert!(partitions(22, 8, true).is_err());
        assert!(partitions(2, 1, true).is_err());
        assert!(partitions(40, 0, true).is_err());
        let cfg = EngineConfig {
            draft_model: Some("test.gguf".into()),
            ..Default::default()
        };
        assert_eq!(Settings::read(&cfg, 48)?.layers, 48);
        assert_eq!(
            page_bytes(48) - page_bytes(FIXTURE_DEPTH),
            64 * 8 * 512 * if cfg!(feature = "cuda") { 2 } else { 4 }
        );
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
        assert!(!Settings::read_with_skip(&cfg, FIXTURE_DEPTH, true)?.uncached_single);
        cfg.max_num_seqs = 1;
        let full = Settings::read_with_skip(&cfg, FIXTURE_DEPTH, false)?;
        assert!(!full.skip_unused_rows);
        assert!(full.uncached_single);
        assert!(Settings::read_with_skip(&cfg, FIXTURE_DEPTH, true)?.skip_unused_rows);
        cfg.prefix_cache = Some(true);
        assert!(!Settings::read_with_skip(&cfg, FIXTURE_DEPTH, true)?.uncached_single);
        assert!(!Settings::read_with_skip(&cfg, FIXTURE_DEPTH, true)?.skip_unused_rows);
        cfg.prefix_cache = Some(false);
        cfg.num_speculative_tokens = Some(5);
        assert!(Settings::read_with_skip(&cfg, FIXTURE_DEPTH, true)?.skip_unused_rows);
        cfg.prefix_cache = Some(true);
        assert!(!Settings::read_with_skip(&cfg, FIXTURE_DEPTH, true)?.skip_unused_rows);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn engram_gpu_budget_is_independent_of_kv_layout() -> anyhow::Result<()> {
        let cfg = EngineConfig {
            max_num_seqs: 1,
            max_model_len: Some(131072),
            ..Default::default()
        };
        let mut settings = Settings::read(&cfg, FIXTURE_DEPTH)?;
        settings.prefill_rows = None;
        settings.ngram_gpu_cache_mib = None;
        let mut plan = settings.plan(0..FIXTURE_DEPTH);
        for (tokens, budget, compact) in [
            (131072, 12400, true),
            (131072, 30720, true),
            (MAX_CONTEXT, 80000, true),
            (1024, 80000, false),
        ] {
            plan.vram_mib = Some(budget);
            plan.max_context = tokens;
            plan.num_blocks = tokens / 64;
            assert_eq!(plan.compact(true, true, budget << 20), compact);
            assert_eq!(plan.engram_cache_bytes()?, 500 << 20);
        }
        settings.ngram_gpu_cache_mib = Some(1024);
        let settings: Settings = serde_json::from_str(&serde_json::to_string(&settings)?)?;
        assert_eq!(
            settings.plan(0..FIXTURE_DEPTH).engram_cache_bytes()?,
            1024 << 20
        );
        assert_eq!(settings.plan(0..8).engram_cache_bytes()?, 512 << 20);
        assert_eq!(settings.plan(8..20).engram_cache_bytes()?, 512 << 20);
        assert_eq!(settings.plan(20..FIXTURE_DEPTH).engram_cache_bytes()?, 0);
        plan.engram_cache_mib = Some(0);
        assert_eq!(plan.engram_cache_bytes()?, 0);
        plan.engram_cache_mib = Some(usize::MAX);
        assert!(plan.engram_cache_bytes().is_err());
        plan.parallelism = 2;
        assert_eq!(plan.engram_cache_bytes()?, 0);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn compact_kv_budget_at_128k() {
        let cfg = EngineConfig {
            max_num_seqs: 1,
            max_model_len: Some(131072),
            prefix_cache: Some(false),
            ..Default::default()
        };
        let mut plan = Settings::read(&cfg, FIXTURE_DEPTH)
            .unwrap()
            .plan(0..FIXTURE_DEPTH);
        plan.vram_mib = Some(27744);
        plan.prefill_rows = None;
        assert!(plan.compact(true, true, 27744 << 20));
        assert!(plan.compact(true, false, 27744 << 20));
        let mib = 1 << 20;
        let (target, draft) = plan.kv_bytes(true, true);
        // Three pair sources and one per-token source. Each packed
        // 512-value key plus its 128-value index occupies 368 bytes.
        assert_eq!(page_bytes(FIXTURE_DEPTH), 64 * 54720);
        assert_eq!(target, 1152 * 54720 + 131072 * 920);
        assert_eq!(draft, 1152 * 3 * 512 * 4);
        assert_eq!(
            plan.kv_bytes(false, true),
            (2048 * page_bytes(FIXTURE_DEPTH), 768 * mib)
        );
        let mut half = plan.clone();
        half.num_blocks /= 2;
        half.max_context /= 2;
        let (half_target, half_draft) = half.kv_bytes(true, true);
        assert_eq!(draft, half_draft);
        assert!(half_target < target);
        let budget = half_target + half_draft;
        assert!(plan.fit_context(budget, true, true).is_err());
        plan.auto_context = true;
        plan.fit_context(budget, true, true).unwrap();
        assert_eq!(plan.max_context, 65536);
        assert_eq!(plan.kv_bytes(true, true), (half_target, half_draft));
        plan.uncached_single = false;
        assert!(plan.compact(true, true, 27744 << 20));
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_uses_native_pages_and_requires_a_draft_source() -> Result<()> {
        let mut cfg = EngineConfig {
            weight_file: Some("IQ2_XXS".into()),
            weight_path: Some("Engram-IQ4_NL.gguf".into()),
            max_model_len: Some(129),
            max_num_seqs: 1,
            ..Default::default()
        };
        let settings = Settings::read(&cfg, FIXTURE_DEPTH)?;
        assert_eq!(settings.gguf, Some(PathBuf::from("IQ2_XXS")));
        plan_cache(&mut cfg, FIXTURE_DEPTH);
        assert_eq!(cfg.block_size, 64);
        assert_eq!(cfg.num_blocks, 3);
        assert_eq!(cfg.kvcache_memory_bytes, 3 * page_bytes(FIXTURE_DEPTH));
        assert!(page_bytes(FIXTURE_DEPTH) > 0);
        cfg.num_speculative_tokens = Some(1);
        assert!(Settings::read(&cfg, FIXTURE_DEPTH).is_err());
        cfg.draft_model = Some("dspark.gguf".into());
        assert_eq!(
            Settings::read(&cfg, FIXTURE_DEPTH)?.draft,
            Some("dspark.gguf".into())
        );
        plan_cache(&mut cfg, FIXTURE_DEPTH);
        assert!(crate::speculative::uses_builtin_mtp(&cfg));
        assert!(!crate::speculative::uses_dflash(&cfg));
        Ok(())
    }

    #[test]
    fn scheduler_and_runner_agree_on_capacity() {
        for (requests, context) in [
            (1, None),
            (2, Some(129)),
            (8, Some(32768)),
            (1, Some(131072)),
            (1, Some(131073)),
            (1, Some(MAX_CONTEXT)),
            (1, Some(MAX_CONTEXT + 1)),
        ] {
            let mut cfg = EngineConfig {
                max_num_seqs: requests,
                max_model_len: context,
                prefill_chunk_size: 8192,
                ..Default::default()
            };
            let settings = Settings::read(&cfg, FIXTURE_DEPTH).unwrap();
            plan_cache(&mut cfg, FIXTURE_DEPTH);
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
