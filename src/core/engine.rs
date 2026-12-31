//src/core/engine.rs
use super::runner::{ModelRunner, RunnerType, Seqs};
use super::scheduler::Scheduler;
use super::sequence::Sequence;
use crate::agent::metrics::Recorder;
use crate::core::qos::{HardwareFingerprint, MetricsRegistry, ModelFingerprint};
use crate::core::scheduler::PD_PREFILL_STATUS_CHECK_COOLING_PERIOD;
use crate::core::sequence::{DecodeSequence, SequenceStatus};
use crate::core::GenerationOutput;
use crate::models::layers::distributed::Comm;
#[cfg(feature = "nccl")]
use crate::models::layers::distributed::Id;
use crate::models::layers::VarBuilderX;
use crate::runner::{
    receive_local, send_and_expect_ack, send_local, MessageType, RunnerInitRequest,
};
use crate::server::logger::ChatCompletionLogger;
use crate::server::parser::{prefilled_reasoning_end, ToolConfig};
use crate::server::{EmbeddingStrategy, UsageResponse};
use crate::tools::Tool;
use crate::transfer::{PdRole, ProbeAnswer, ShipPrefixResult, Transfer};
use crate::utils::chat_template::{Message, RenderedPrompt};
use crate::utils::config::{EngineConfig, EosTokenId, ModelType, SamplingParams};
use crate::utils::guidance::{build_llg_factory, extract_guidance_tokens, GuidanceTokens};
use crate::utils::guidance_grammar::{get_reasoning_token_strings, is_reasoning_grammar};
use crate::utils::heartbeat::heartbeat_worker;
use crate::utils::image::{get_image_config, ImageData, ImageProcessConfig};
use crate::utils::kvcache_allocator::KVCacheAllocator;
use crate::utils::progress::{progress_worker, ProgressReporter};
use crate::utils::progress::{spawn_progress_thread, ProgressLike};
use crate::utils::{chat_template::ChatTemplate, prepare_engine_config};
use crate::utils::{get_runner_path, init_config_tokenizer, spawn_runner};
use crate::{log_info, log_warn};
use candle_core::{DType, Result};
use colored::Colorize;
use futures::future::join_all;
use interprocess::local_socket::traits::Listener;
use interprocess::local_socket::{GenericNamespaced, ToNsName};
use interprocess::local_socket::{ListenerOptions, Stream as LocalStream};
use interprocess::TryClone;
use once_cell::sync::Lazy;
use parking_lot::RwLock;
use rayon::iter::IntoParallelIterator;
use rayon::iter::ParallelIterator;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;
use tokio::runtime::Runtime;
use tokio::sync::mpsc;
use tokio::sync::mpsc::{channel, Receiver, Sender};
pub static GLOBAL_RT: Lazy<Runtime> = Lazy::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build global Tokio runtime")
});

const REQUEST_ADMISSION_DECODE_BUDGET_TOKENS: usize = 4096;

// Admission budgets only the initial decode, without changing the output
// limit stored on the sequence. The last token needs no further forward.
fn initial_decode_blocks(length: usize, block_size: usize, max_tokens: usize) -> usize {
    let initial = max_tokens.min(REQUEST_ADMISSION_DECODE_BUDGET_TOKENS);
    (length + initial.saturating_sub(1))
        .div_ceil(block_size)
        .saturating_sub(length.div_ceil(block_size))
}

#[derive(Debug, Clone)]
pub enum StreamItem {
    Token(String, u32), //streaming: (text, token_id)
    TokenID(u32),       //completion
    Completion((usize, usize, usize, Vec<u32>, Option<String>)), //completion
    Done((usize, usize, usize, usize, Option<String>)), //streaming end
    Error(String),
}

// CLI and library streams keep their decoder in the engine. API streams
// take theirs at admission and consume the same IDs as completion clients.
fn stream_item(
    decoder: Option<&mut super::StreamDecoder>,
    tokenizer: &Tokenizer,
    id: u32,
) -> Result<Option<StreamItem>> {
    match decoder {
        Some(decoder) => Ok(decoder
            .step(tokenizer, id)?
            .map(|text| StreamItem::Token(text, id))),
        None => Ok(Some(StreamItem::TokenID(id))),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum RequestType {
    Stream,
    Completion,
}

/// Output of `LLMEngine::preprocess`. Carries the per-request CPU work
/// (chat-template render + tokenize) the caller has already done so the
/// engine write lock can be acquired briefly, for the scheduler-add step
/// only.
#[derive(Debug, Clone)]
pub struct PreprocessedRequest {
    pub params: SamplingParams,
    pub prompt: String,
    pub image_idx: i32,
    pub token_ids: Vec<u32>,
}

#[allow(dead_code)]
pub struct LLMEngine {
    pub runners: Arc<RwLock<RunnerType>>,
    pub scheduler: Scheduler,
    pub tokenizer: Tokenizer,
    stream_tokenizer: Arc<Tokenizer>,
    pub econfig: EngineConfig,
    default_chat_template: String,
    template: ChatTemplate,
    prompt_replay_candidates: Vec<Vec<u32>>,
    stream_decoders: HashMap<usize, super::StreamDecoder>,
    stream_senders: HashMap<usize, Sender<StreamItem>>,
    request_types: HashMap<usize, RequestType>,
    decode_start_times: HashMap<usize, usize>,
    decode_length: HashMap<usize, usize>,
    seq_prefilled_reasoning_end: HashMap<usize, String>,
    seq_prompt_replays: HashMap<usize, Vec<u32>>,
    last_check_throughput_time: usize,
    pub(crate) telemetry: Option<crate::agent::metrics::Recorder>,
    pub(crate) weight_bytes: u64,
    pub(crate) draft_source: Option<String>,
    pub(crate) fp8_cache: Option<crate::utils::kvcache_allocator::Fp8Cache>,
    active_requests: HashSet<usize>,
    cancelled_sequences: Vec<usize>,
    work_ready: Arc<tokio::sync::Notify>,
    worker: Option<tokio::task::JoinHandle<()>>,
    stop_flag: Arc<AtomicBool>,
    has_vision: bool,
    model_name: String,
    pub model_type: ModelType,
    pub tool_config: ToolConfig,
    pub img_cfg: Option<ImageProcessConfig>,
    pub guidance_tokens: GuidanceTokens,
    pub metrics: MetricsRegistry,
    /// The pending live-probe requests (the prefiller routing signals). The per-rank
    /// probe listener threads push a request here; the main loop drains it each iteration.
    /// The `None` when this engine is not a prefiller (no probe listeners are spawned).
    probe_queue: Option<Arc<std::sync::Mutex<VecDeque<MasterBridgeRequest>>>>,
}

/// A pending master-bridge request. The runner-side comm thread (over the
/// per-rank probe socket) only enqueues and awaits; the main loop answers it
/// (the scheduler + the runner pump stay single-writer / request-response).
enum MasterBridgeRequest {
    /// The probe (the P-side dispatch signal: the residence + the load).
    Probe {
        prefix_tokens: Vec<u32>,
        reply: std::sync::mpsc::Sender<BridgeReply>,
    },
    /// The east-west leg 1 (the holder's cached-prefix indices; the runner
    /// builds + ships the package, the master supplies the block ids).
    ShipPrefix {
        seq_id: u64,
        prefix_tokens: Vec<u32>,
        reply: std::sync::mpsc::Sender<BridgeReply>,
    },
}

/// The master-bridge reply (the listener writes it back over the probe socket).
enum BridgeReply {
    Answer(ProbeAnswer),
    Ship(ShipPrefixResult),
}

enum ForwardInputs {
    Prefill(Vec<Sequence>),
    Decode(Vec<DecodeSequence>),
}

impl ForwardInputs {
    fn into_request(self, lora_enabled: bool) -> MessageType {
        match self {
            Self::Prefill(rows)
                if lora_enabled
                    && rows
                        .iter()
                        .any(|r| !r.sampling_params.lora_adapters.is_empty()) =>
            {
                MessageType::RunLoraPrefill(
                    rows.into_iter()
                        .map(|mut row| {
                            let adapters = std::mem::take(&mut row.sampling_params.lora_adapters);
                            (row, adapters)
                        })
                        .collect(),
                )
            }
            Self::Prefill(rows) => MessageType::RunPrefill((rows, true)),
            Self::Decode(rows)
                if lora_enabled
                    && rows
                        .iter()
                        .any(|r| !r.sampling_params.lora_adapters.is_empty()) =>
            {
                MessageType::RunLoraDecode(
                    rows.into_iter()
                        .map(|mut row| {
                            let adapters = std::mem::take(&mut row.sampling_params.lora_adapters);
                            (row, adapters)
                        })
                        .collect(),
                )
            }
            Self::Decode(rows) => MessageType::RunDecode((rows, false)),
        }
    }
}

impl Drop for LLMEngine {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.work_ready.notify_one();
    }
}

impl LLMEngine {
    #[allow(unused_mut)]
    pub fn new(econfig: &EngineConfig, dtype: DType) -> Result<Arc<RwLock<Self>>> {
        let (model_pathes, is_gguf, mut config, config_tokenizer, tokenizer, mut generation_cfg) =
            init_config_tokenizer(econfig)?;
        let weight_bytes = model_pathes
            .get_weight_filenames()
            .iter()
            .filter_map(|path| path.metadata().ok())
            .map(|m| m.len())
            .sum();
        let llg_factory = match build_llg_factory(tokenizer.clone(), config.vocab_size) {
            Ok(f) => Some(f),
            Err(e) => {
                crate::log_warn!("Failed to build llguidance factory: {}", e);
                None
            }
        };

        let stop_flag = Arc::new(AtomicBool::new(false));
        let model_loaded = Arc::new(AtomicBool::new(false));
        // Native drafters consume the launch path while preparing the runner.
        let draft_source = econfig.draft_model.clone();
        let (mut econfig, use_runner) =
            prepare_engine_config(econfig, &config, &config_tokenizer, &mut generation_cfg);
        config.kvcache_dtype = econfig.kvcache_dtype;
        config.is_f16_mode = dtype == DType::F16;

        // In case config file missing bos and eos configuration
        config.apply_generation_cfg(generation_cfg.as_ref());
        if config.eos_token_id.is_none() {
            if let Some(eos) = &config_tokenizer.eos_token {
                if let Some(token) = tokenizer.get_vocab(true).get(eos).copied() {
                    config.eos_token_id = Some(EosTokenId::Single(token));
                };
            }
        }
        if config.bos_token_id.is_none() {
            if let Some(bos) = &config_tokenizer.bos_token {
                if let Some(token) = tokenizer.get_vocab(true).get(bos).copied() {
                    config.bos_token_id = Some(token as usize);
                };
            }
        }
        let guidance_tokens = extract_guidance_tokens(
            &tokenizer,
            config
                .eos_token_id
                .as_ref()
                .map(EosTokenId::to_vec)
                .unwrap_or_default(),
            config
                .bos_token_id
                .map_or(Vec::new(), |bos| vec![bos as u32]),
            &config_tokenizer,
        );
        assert!(
            config.architectures.is_some() && config.architectures.as_ref().unwrap().len() == 1,
            "Only one architecture is supported at the moment!"
        );
        let arch = config.architectures.as_ref().unwrap()[0].clone();
        if crate::utils::is_qwen3_hybrid_arch_name(arch.as_str()) {
            if let Some(p_cfg) = &econfig.pd_config {
                let role = match p_cfg.role {
                    PdRole::Server => "pd-server",
                    PdRole::Client => "pd-client",
                };
                log_info!(
                    "{} is enabled with {} (the hybrid Mamba model); the GDN state is transferred across the PD boundary (the linearized pool ranges).",
                    role,
                    arch
                );
            }
        }
        let (model_type, default_chat_template, is_rope_i) =
            crate::utils::get_arch_rope(&tokenizer, arch.clone())?;
        let is_rope_i = if matches!(model_type, ModelType::MuseGlimmer) {
            is_gguf
        } else {
            is_rope_i
        };
        log_info!("Use ROPE interleaved {is_rope_i}");

        let is_pd_server = if let Some(p_cfg) = &econfig.pd_config {
            matches!(p_cfg.role, PdRole::Server)
        } else {
            false
        };

        log_info!("{:?}", econfig);

        log_info!("{:?}\n", config_tokenizer);

        log_info!("{:?}\n", config);

        let device_ids = if let Some(ids) = &econfig.device_ids {
            log_info!("Using device IDs: {:?}", ids);
            ids.clone()
        } else {
            log_info!("Using default device ID: [0]");
            vec![0]
        };
        #[cfg(feature = "nvtx")]
        assert!(
            device_ids.len() == 1,
            "nvtx profiler only workable on single rank!"
        );

        #[cfg(feature = "nvtx")]
        let use_runner = false;

        if econfig.lora.enabled() {
            if econfig.pd_config.is_some() || econfig.num_nodes > 1 {
                candle_core::bail!("LoRA requires single-node, non-PD serving");
            }
            if let Some(dir) = &econfig.lora.admin_dir {
                if use_runner
                    || !dir.is_dir()
                    || std::env::var("XINFER_LORA_ADMIN_TOKEN")
                        .unwrap_or_default()
                        .trim()
                        .is_empty()
                {
                    candle_core::bail!("LoRA management requires an existing directory, XINFER_LORA_ADMIN_TOKEN and a single in-process runner");
                }
            }
        }

        // The parent schedules verification pages and sends its config to each rank.
        // Resolve the checkpoint's default width before spawning the runners.
        if use_runner
            && crate::speculative::uses_dflash(&econfig)
            && econfig.num_speculative_tokens.is_none()
        {
            crate::speculative::dflash::prepare_dflash(&mut econfig, &config)?;
        }

        // The QoS hardware fingerprint: the master's own device query (the Thread
        // runner), or the rank-0 runner's answer (the Process runner, where the
        // master must not initialize a CUDA context).
        let mut hw_fingerprint;
        // The probe socket name seed (the `@xinfer-probe-{uuid}-{rank}` listener, the runner->master
        // probe bridge). Captured to the outer scope so the probe listener can be spawned after
        // the engine (+ its scheduler) is built.
        let mut probe_uuid: Option<String> = None;
        let runners = if !use_runner {
            hw_fingerprint = HardwareFingerprint::capture(
                device_ids[0],
                econfig.num_shards.unwrap_or(1),
            );
            let device = crate::utils::new_device(device_ids[0])?;
            log_info!("Loading model...");
            let reporter: Arc<RwLock<Box<dyn ProgressLike>>> =
                Arc::new(RwLock::new(Box::new(ProgressReporter::new(0))));
            let handle = progress_worker(1, config.num_hidden_layers, &reporter);
            let mut model_runner = {
                let _guard = candle_core::InferenceMode::enter();
                let vb = VarBuilderX::new(&model_pathes, is_gguf, dtype, &device)?;
                let transfer = if let Some(p_cfg) = &econfig.pd_config {
                    Some(Arc::new(Transfer::new(
                        p_cfg.clone(),
                        0,
                        model_loaded.clone(),
                        stop_flag.clone(),
                    )?))
                } else {
                    None
                };

                let runner = ModelRunner::new(
                    model_type.clone(),
                    &vb,
                    #[cfg(not(feature = "nccl"))]
                    Rc::new(Comm::default()),
                    #[cfg(feature = "nccl")]
                    Rc::new(
                        Comm::from_rank(
                            device.as_cuda_device().unwrap().cuda_device(),
                            0,
                            1,
                            Id::new().unwrap(),
                        )
                        .unwrap(),
                    ),
                    &mut econfig,
                    &mut config,
                    dtype,
                    is_rope_i,
                    device.clone(),
                    reporter,
                    transfer,
                    None,
                    llg_factory.clone(),
                    None,
                )?;
                // Async CUDA weight H2D keeps mmap live until this sync.
                #[cfg(feature = "cuda")]
                device.synchronize()?;
                drop(vb);
                runner
            };

            model_runner.warmup(&config, is_pd_server)?;

            model_loaded.store(true, Ordering::SeqCst);
            let _ = handle.join();
            RunnerType::Thread(model_runner)
        } else {
            log_info!("Loading model with runner(s)...");

            let is_multi_node = econfig.num_nodes > 1;
            let node_rank = econfig.node_rank;
            let num_nodes = econfig.num_nodes;
            let local_num_gpus = device_ids.len();
            let global_rank_offset = node_rank * local_num_gpus;
            #[cfg(target_os = "linux")]
            let ple_files =
                crate::models::layers::qwen4::ple::shared::create(&config, local_num_gpus)?;

            #[cfg(feature = "nccl")]
            let nccl_id = if is_multi_node {
                let master_addr = econfig
                    .master_addr
                    .as_ref()
                    .expect("master_addr required for multi-node");
                crate::utils::multi_node::coordinate_nccl_id(
                    num_nodes,
                    node_rank,
                    master_addr,
                    econfig.master_port,
                )
                .map_err(|e| {
                    candle_core::Error::Msg(format!("Multi-node NCCL ID exchange failed: {}", e))
                })?
            } else {
                Id::new().unwrap()
            };

            let runner_path = get_runner_path()?;

            let uuid_str = uuid::Uuid::new_v4();
            let uuid_str = uuid_str.to_string();
            let unique_id = if let Some(l_uuid) = uuid_str.split('-').last() {
                l_uuid
            } else {
                ""
            };

            #[cfg(feature = "python")]
            pyo3::Python::with_gil(|py| {
                for (rank, _) in device_ids.iter().enumerate() {
                    let sock_name = format!("{}@xinfer-runner-{}", unique_id, rank);
                    spawn_runner(py, &runner_path.display().to_string(), &sock_name, unique_id)
                        .expect("Failed to spawn runner. \n\r*****Tips: xinfer binary not found in this package, use 'build.sh' script to build.");
                }
            });

            #[cfg(not(feature = "python"))]
            for (rank, _) in device_ids.iter().enumerate() {
                let sock_name = format!("{}@xinfer-runner-{}", unique_id, rank);
                spawn_runner(&runner_path.display().to_string(), &sock_name, unique_id)
                    .expect("Failed to spawn runner subprocess. \n\r*****Tips: ensure xinfer is built with './build.sh --install --features cuda,nccl'.");
            }

            // The probe socket is named from the full identifier (the runner builds the same
            // name), so the seed is the full UUID, not the last segment.
            probe_uuid = Some(unique_id.to_string());

            let progress_sock_name = format!("{}@xinfer-progress", unique_id);
            let progress_handle =
                spawn_progress_thread(local_num_gpus, config.num_hidden_layers, progress_sock_name);
            heartbeat_worker(Some(device_ids.len()), false, stop_flag.clone(), unique_id);
            use rayon::iter::IndexedParallelIterator;
            use rayon::iter::IntoParallelRefIterator;
            use rayon::iter::ParallelIterator;
            let engine_config = std::sync::OnceLock::<EngineConfig>::new();
            let runner_streams: Result<Vec<(LocalStream, HardwareFingerprint)>> = device_ids
                .par_iter()
                .enumerate()
                .map(|(local_rank, dev_id)| {
                    let global_rank = global_rank_offset + local_rank;
                    let model_type = model_type.clone();
                    let sock_name = format!("{}@xinfer-runner-{}", unique_id, local_rank);
                    let listener = ListenerOptions::new()
                        .name(
                            sock_name
                                .clone()
                                .to_ns_name::<GenericNamespaced>()
                                .expect("Failed to to_ns_name"),
                        )
                        .create_sync()
                        .expect("Failed to create listener");

                    crate::log_info!(
                        "listener starting accepting runner {} (global rank {})",
                        local_rank,
                        global_rank
                    );

                    // Accept one connection
                    let mut stream = listener.accept()?;
                    crate::log_info!(
                        "Accepted runner {} (global rank {})",
                        local_rank,
                        global_rank
                    );

                    // Wait for "ready"
                    let mut reader = BufReader::new(&mut stream);
                    let mut message = String::new();
                    reader.read_line(&mut message)?;
                    if message.trim() != "ready" {
                        return Err(candle_core::Error::Msg(format!(
                            "Runner {} did not send ready",
                            local_rank
                        )));
                    }

                    // Build init message with global rank for NCCL
                    let mut econfig_rank = econfig.clone();
                    econfig_rank.device_ids = Some(vec![*dev_id]);
                    let init_msg = MessageType::Init(RunnerInitRequest {
                        #[cfg(target_os = "linux")]
                        ple_fds: ple_files
                            .iter()
                            .map(std::os::fd::AsRawFd::as_raw_fd)
                            .collect(),
                        rank: global_rank,
                        dev_id: *dev_id,
                        num_shards: econfig.num_shards.unwrap_or(1),
                        model_type,
                        config: config.clone(),
                        econfig: econfig_rank,
                        model_pathes: model_pathes.clone(),
                        is_gguf,
                        dtype: dtype.into(),
                        is_rope_i,
                        #[cfg(feature = "nccl")]
                        nccl_id: crate::runner::NcclId(nccl_id.clone()),
                    });

                    let cache_plan =
                        send_and_expect_ack(&mut stream, &init_msg, "initialize", global_rank)?;

                    // Always validate/plan allocation after model loading for accurate memory readings
                    let ecfg = engine_config.get_or_init(|| {
                        let mut econfig = econfig.clone();
                        let allocator = KVCacheAllocator::new(&econfig, &config, dtype);
                        if let Some(plan) = cache_plan {
                            allocator.apply_to_config(&plan, &mut econfig);
                        }
                        // Propagate resolved dtype (e.g. TurboQuant → Auto on MLA) before plan/IPC.
                        econfig.kvcache_dtype = allocator.resolved_kvcache_dtype();
                        let device_ids = econfig.device_ids.clone().unwrap_or(vec![0]);
                        match allocator.plan(&device_ids, &mut econfig) {
                            Ok(_) => {
                                crate::log_info!("KVCache allocation successfully planned!");
                            }
                            Err(e) => {
                                crate::log_error!("Failed to allocate KVCache: {:?}", e);
                                panic!("Failed to allocate KVCache: {:?}", e);
                            }
                        }
                        econfig
                    });

                    send_and_expect_ack(
                        &mut stream,
                        &MessageType::UsableMemoryLeft(ecfg.clone()),
                        "init kvcache",
                        global_rank,
                    )?;

                    crate::log_info!(
                        "Runner {} (global rank {}) started!",
                        local_rank,
                        global_rank
                    );
                    // The runner owns the CUDA context: ask it for the hardware
                    // fingerprint (the QoS profile gate).
                    let hw = {
                        crate::runner::send_local(
                            &mut vec![stream.try_clone()?],
                            &MessageType::HwFingerprint,
                        )?;
                        match crate::runner::receive_local(&mut stream)? {
                            MessageType::HwFingerprintResp(hw) => hw,
                            other => {
                                return Err(candle_core::Error::Msg(format!(
                                    "expected HwFingerprintResp from runner {global_rank}, got {other:?}"
                                )))
                            }
                        }
                    };
                    Ok((stream, hw))
                })
                .collect();

            if let Ok(Some(handle)) = progress_handle.join() {
                let _ = handle.join();
            }
            if let Some(cfg) = engine_config.get() {
                econfig = cfg.clone();
                config.kvcache_dtype = econfig.kvcache_dtype;
            }

            let runner_streams = runner_streams?;
            // The rank-0 runner's device is the QoS fingerprint source.
            hw_fingerprint = runner_streams
                .first()
                .map(|(_, hw)| hw.clone())
                .unwrap_or_default();
            let local_streams: Vec<LocalStream> =
                runner_streams.into_iter().map(|(s, _)| s).collect();

            // Multi-node forward coordination setup
            if is_multi_node && node_rank == 0 {
                let mn_config = crate::utils::multi_node::MultiNodeConfig {
                    num_nodes,
                    node_rank,
                    master_addr: econfig.master_addr.clone().unwrap_or_default(),
                    master_port: econfig.master_port,
                    local_num_gpus,
                };
                let worker_tcp_streams = crate::utils::multi_node::master_accept_worker_streams(
                    &mn_config,
                )
                .map_err(|e| {
                    candle_core::Error::Msg(format!("Multi-node forward coord failed: {}", e))
                })?;
                RunnerType::MultiNodeMaster {
                    local_streams,
                    remote_streams: worker_tcp_streams,
                }
            } else {
                RunnerType::Process(local_streams)
            }
        };

        if econfig.max_model_len.is_none() {
            println!(
                "\n{} is not given, default to {}, Max usable kvcache tokens {}.\n",
                format!("Warn: max_model_len").yellow().bold(),
                format!("{}", 32768).red().bold(),
                format!("{}", 32768 * econfig.max_num_seqs).red().bold(),
            );
            econfig.max_model_len = Some(32768);
        }
        let runners = Arc::new(RwLock::new(runners));

        let mut scheduler = Scheduler::new(runners.clone(), &econfig, &config);

        // Preserve model-specific tool token detection for non-guided paths.
        let mut tool_config = ToolConfig::for_model_type(&model_type);
        tool_config.validate_with_tokenizer(&tokenizer, &model_type);
        let tool_call_start_ids = tool_config.tool_call_start_ids(&tokenizer);
        let tool_call_end_ids = tool_config.tool_call_end_ids(&tokenizer);

        if !tool_call_start_ids.is_empty() {
            scheduler.set_tool_call_start_tokens(tool_call_start_ids.clone());
            log_info!(
                "Tool call start token IDs set to: {:?}",
                tool_call_start_ids
            );
        } else {
            log_info!("Tool call start token IDs not set (no reliable start token)");
        }

        if !tool_call_end_ids.is_empty() {
            scheduler.set_tool_call_end_tokens(tool_call_end_ids.clone());
            log_info!("Tool call end token IDs set to: {:?}", tool_call_end_ids);
        } else {
            log_info!("Tool call end token IDs not set (no reliable end token)");
        }

        // Set tokenizer for JSON tool call detection (for models like Qwen3 that output raw JSON)
        let stream_tokenizer = Arc::new(tokenizer.clone());
        scheduler.set_tokenizer(stream_tokenizer.clone());

        log_warn!(
            "KV-cache pool {} tokens ({} blocks x block_size {}). Per-step scheduling budget {} tokens (max {} parallel reqs, max {} reqs). Additional CPU KV Cache blocks {}.",
            econfig.max_kv_cache_tokens,
            econfig.num_blocks,
            econfig.block_size,
            econfig.max_num_batched_tokens,
            econfig.max_num_parallel_reqs,
            econfig.max_num_seqs,
            (econfig.num_blocks as f32 * econfig.cpu_mem_fold.unwrap_or(0.5f32)) as usize
        );

        // The official DeepSeek-V4 `chat` encoding starts generation after
        // `</think>`; thinking mode is opt-in for this model. Other reasoning
        // models retain the existing enabled-by-default behavior.
        let default_enable_thinking =
            !econfig.disable_reasoning && !matches!(model_type, ModelType::DeepSeekV4);
        let mut template = ChatTemplate::new(
            None,
            config_tokenizer.chat_template.clone(),
            config_tokenizer.bos_token.clone(),
            config_tokenizer.eos_token.clone(),
            None,
            true,
            default_enable_thinking,
        );
        template.configure_prompt_encoding(
            &tokenizer,
            &[&tool_config.start_token_str, &tool_config.end_token_str],
        );

        let img_cfg = get_image_config(model_type.clone(), &config)?;
        if let Some(cfg) = img_cfg.as_ref() {
            template.set_preserve_tokens(cfg.prompt_marker_tokens());
        }
        let prompt_replay_candidates = Self::build_prompt_replay_candidates(
            &tokenizer,
            &template,
            &Vec::new(),
            &guidance_tokens,
        );
        let model_name = if let Some(archs) = &config.architectures {
            archs[0].to_string()
        } else {
            "default".to_string()
        };

        log_warn!("Model loaded.\n");

        #[cfg(feature = "cuda")]
        let fp8_cache = crate::utils::kvcache_allocator::Fp8Cache::for_model(
            &econfig,
            &config,
            dtype,
            &device_ids,
        );
        #[cfg(not(feature = "cuda"))]
        let fp8_cache = None;
        // Load the QoS profile from disk (the hardware+model fingerprinted file).
        // If present + valid, the controller uses the measured optimal chunk size.
        // If absent, the calibration experiments measure it (and save it).
        let qos_profile_path = Self::resolve_qos_profile_path(
            &econfig,
            model_pathes
                .get_weight_filenames()
                .first()
                .and_then(|p| p.parent())
                .unwrap_or(std::path::Path::new(".")),
        );
        let qos_model_fingerprint = ModelFingerprint {
            model_family: model_name.clone(),
            num_layers: config.num_hidden_layers,
            hidden_size: config.hidden_size,
            vocab_size: config.vocab_size.unwrap_or(0),
            kv_dtype: format!("{:?}", econfig.kvcache_dtype),
        };
        {
            let scheduler = &mut scheduler;
            if scheduler.policy().active() {
                let hw = hw_fingerprint;
                let model = qos_model_fingerprint.clone();
                if hw.hash == 0 {
                    log_warn!("QoS hardware fingerprint unavailable (the driver query failed); the profile stays off disk");
                } else if let Some(path) = &qos_profile_path {
                    match scheduler.policy_mut().load_profile(path, &hw, &model) {
                        Ok(()) => {
                            // The full loaded state: an operator/agent reading the boot
                            // log sees exactly what the runtime will use (the fingerprint
                            // that gated the load + every calibrated parameter).
                            let p = scheduler.policy().profile();
                            log_info!(
                                "QoS profile loaded from {} (hw=0x{:016x}, model={} layers={} hidden={} vocab={} kv={}): prefill_by_ctx={:?} max_concurrent_prefill={} decode_solo_by_ctx={:?} decode_batch_by_n={:?} SLO={:.1}ms",
                                path.display(),
                                hw.hash,
                                model.model_family,
                                model.num_layers,
                                model.hidden_size,
                                model.vocab_size,
                                model.kv_dtype,
                                p.prefill_by_ctx,
                                p.max_concurrent_prefill,
                                p.decode_solo_by_ctx,
                                p.decode_batch_by_n,
                                p.itl_slo_ms()
                            );
                        }
                        Err(e) => {
                            log_warn!("QoS profile load from {} failed: {} (hw=0x{:016x}) (will calibrate)", path.display(), e, hw.hash);
                        }
                    }
                } else {
                    log_info!("QoS profile not persisted (--qos-profile-persist absent); the profile is re-measured at every boot");
                }
            }
        }
        let probe_num_ranks = econfig.device_ids.as_ref().map(|v| v.len()).unwrap_or(1);
        let probe_is_pd_server = econfig.pd_config.as_ref().is_some_and(|p| matches!(p.role, PdRole::Server));
        let engine = Arc::new(RwLock::new(Self {
            fp8_cache,
            runners,
            scheduler,
            tokenizer,
            stream_tokenizer,
            econfig,
            default_chat_template,
            template,
            prompt_replay_candidates,
            stream_decoders: HashMap::new(),
            stream_senders: HashMap::new(),
            request_types: HashMap::new(),
            decode_start_times: HashMap::new(),
            decode_length: HashMap::new(),
            seq_prefilled_reasoning_end: HashMap::new(),
            seq_prompt_replays: HashMap::new(),
            last_check_throughput_time: 0,
            telemetry: None,
            weight_bytes,
            draft_source,
            active_requests: HashSet::new(),
            cancelled_sequences: Vec::new(),
            work_ready: Arc::new(tokio::sync::Notify::new()),
            worker: None,
            stop_flag: stop_flag.clone(),
            has_vision: config.is_multi_model.unwrap_or(false),
            model_type,
            tool_config,
            img_cfg,
            model_name,
            guidance_tokens,
            metrics: MetricsRegistry::new(),
            probe_queue: if probe_is_pd_server {
                Some(Arc::new(std::sync::Mutex::new(VecDeque::new())))
            } else {
                None
            },
        }));

        // Register the probe callback on the in-engine Transfer (the
        // Thread-runner case) so its comm thread can answer routing probes
        // via the scheduler. The Process-runner case has no in-engine
        // Transfer (the runner process owns it), so `t_opt` stays `None`
        // here; that side registers its own `probe_fn` at runner init over
        // the per-rank probe sockets spawned below (src/runner/mod.rs).
        if probe_is_pd_server {
            let eng = engine.clone();
            let t_opt: Option<Arc<Transfer>> = {
                let engine_guard = eng.read();
                let runners_guard = engine_guard.runners.read();
                if let crate::core::runner::RunnerType::Thread(ref r) = *runners_guard {
                    r.transfer().cloned()
                } else {
                    None
                }
            };
            if let Some(t) = t_opt {
                t.set_probe_fn(Arc::new(move |prefix: &[u32]| {
                    eng.write().scheduler.probe_answer(prefix)
                }));
            }
        }

        // Spawn the per-rank probe listeners if this engine is a PD server.
        if let (Some(queue), Some(seed)) = (&engine.write().probe_queue, &probe_uuid) {
            spawn_probe_listeners(seed, probe_num_ranks, queue.clone());
        }

        // Run the QoS calibration (measures optimal chunk + decode throughput).
        // Only when QoS is active AND the profile was not loaded from disk AND
        // the operator explicitly requested persistence (--qos-profile). Without
        // the flag, calibration is skipped entirely: the profile is re-measured
        // at every boot (the prior behavior) but the boot-time cost is avoided.
        {
            let mut engine_ref = engine.write();
            if engine_ref.scheduler.policy().active()
                && !engine_ref.scheduler.policy().calibrated()
                && qos_profile_path.is_some()
            {
                log_info!("Running QoS calibration (~30s)...");
                if let Err(e) = engine_ref.calibrate_qos(
                    qos_profile_path.as_deref(),
                    &hw_fingerprint,
                    &qos_model_fingerprint,
                ) {
                    log_warn!("QoS calibration failed: {e} (running uncalibrated)");
                }
            }
        }

        Self::start_engine(engine.clone());
        Ok(engine)
    }

    fn add_request_(
        &mut self,
        params: &SamplingParams,
        prompt: &str,
        request_type: &RequestType,
        images: &Option<ImageData>,
        image_idx: i32,
    ) -> Result<(usize, usize)> {
        let tokens = self
            .tokenizer
            .encode_fast(prompt, true)
            .expect("encode failed!");
        let token_ids: Vec<u32> = tokens.get_ids().to_vec();
        self.add_request_pretokenized_(params, prompt, token_ids, request_type, images, image_idx)
    }

    /// Same body as `add_request_` but accepts a pre-computed `token_ids`
    /// so the caller can run tokenize outside the engine write lock. Hot-path
    /// serialization of concurrent server handlers gets cut by ~
    /// chat-template + tokenize wall × concurrency in chat-template-heavy
    /// workloads.
    fn add_request_pretokenized_(
        &mut self,
        params: &SamplingParams,
        prompt: &str,
        token_ids: Vec<u32>,
        request_type: &RequestType,
        images: &Option<ImageData>,
        image_idx: i32,
    ) -> Result<(usize, usize)> {
        self.econfig
            .lora
            .validate_selection(&params.lora_adapters)?;
        if !params.lora_adapters.is_empty() && images.is_some() {
            candle_core::bail!("LoRA supports text inputs only");
        }
        let length = token_ids.len();
        if length == 0 {
            candle_core::bail!("Cannot generate from an empty token sequence");
        }
        // A closed empty thinking block belongs to the prompt, not the
        // assistant's reply. Only replay an open reasoning prefix.
        let raw_replay_token_ids = self
            .match_prompt_replay_candidate(&token_ids)
            .filter(|ids| {
                !ids.iter()
                    .any(|id| self.guidance_tokens.reasoning_end_ids.contains(id))
            });
        if let Some(max_model_len) = self.econfig.max_model_len {
            if length >= max_model_len {
                candle_core::bail!(
                    "Inputs token length {} exceed max_model_len {}",
                    length,
                    max_model_len
                );
            }
        }
        let mut params = params.clone();

        let mut max_tokens = if let Some(max_t) = params.max_tokens {
            max_t
        } else {
            let default_max = self.econfig.max_tokens.unwrap_or(16384);
            params.max_tokens = Some(default_max);
            default_max
        };
        let requested_max_tokens = max_tokens;

        let max_model_len = self
            .econfig
            .max_model_len
            .unwrap_or(self.econfig.max_kv_cache_tokens);
        //we also need to consider prompt length
        if max_tokens > max_model_len.saturating_sub(length) {
            max_tokens = max_model_len.saturating_sub(length);
            params.max_tokens = Some(max_tokens);
            log_warn!(
                "Adjusted max_tokens to {} to fit within max_model_len {} (with prompt length {}, requested max_tokens {})",
                max_tokens,
                max_model_len,
                length,
                requested_max_tokens
            );
        }
        if max_tokens == 0 {
            candle_core::bail!(
                "Inputs token length {} leaves no room for generated tokens within max_model_len {}",
                length,
                max_model_len
            );
        }

        if let Some(gen_cfg) = &self.econfig.generation_cfg {
            let temperature = params.temperature.or(gen_cfg.temperature);
            let top_k = params.top_k.or(gen_cfg.top_k);
            let top_p = params.top_p.or(gen_cfg.top_p);
            let frequency_penalty = params.frequency_penalty.or(gen_cfg.frequency_penalty);
            let presence_penalty = params.presence_penalty.or(gen_cfg.presence_penalty);
            params.temperature = temperature;
            params.top_k = top_k;
            params.top_p = top_p;
            params.frequency_penalty = frequency_penalty;
            params.presence_penalty = presence_penalty;
        }

        if let Some(stop_sequences) = &params.stop_sequences {
            let mut stop_token_ids = Vec::new();
            let mut resolved_stop_sequences = Vec::new();
            for sequence in stop_sequences {
                if sequence.is_empty() {
                    continue;
                }
                match self.tokenizer.encode(sequence.as_str(), false) {
                    Ok(encoding) => {
                        let ids = encoding.get_ids();
                        if !ids.is_empty() {
                            stop_token_ids.push(ids.to_vec());
                            resolved_stop_sequences.push(sequence.clone());
                        }
                    }
                    Err(err) => {
                        crate::log_warn!(
                            "Failed to encode stop sequence '{}': {:?}",
                            sequence,
                            err
                        );
                    }
                }
            }
            if !stop_token_ids.is_empty() {
                params.stop_token_ids = Some(stop_token_ids);
                params.stop_sequences = Some(resolved_stop_sequences);
            }
        }
        let prefilled = prefilled_reasoning_end(prompt, &token_ids, &self.tokenizer);
        let mut seq = Sequence::new(
            token_ids,
            self.econfig.block_size,
            params,
            images,
            image_idx,
        );

        // The Agent appends a one-step reminder to some tool results. A
        // checkpoint after it cannot match once the reminder disappears.
        // Only tokenize this short suffix. The actual prompt and KV hashes
        // always use the original token IDs, even if BPE merges at the join.
        if seq.sampling_params.mcp_mode == Some(true) && images.is_none() {
            if let Some(start) = prompt.rfind("\n<system-reminder>") {
                let suffix = &prompt[start..];
                if suffix.len() <= 1024 && suffix.contains("</system-reminder>") {
                    if let Ok(tokens) = self.tokenizer.encode_fast(suffix, false) {
                        seq.tool_prefix_limit = length.checked_sub(tokens.len() + 1);
                    }
                }
            }
        }

        // The output ceiling is not a prediction of actual decode length.
        // Make room only for the existing admission minimum. The scheduler
        // allocates additional KV pages as the sequence grows.
        let minimum_decode_budget_tokens = max_tokens.min(REQUEST_ADMISSION_DECODE_BUDGET_TOKENS);
        let minimum_decode_blocks =
            initial_decode_blocks(length, self.econfig.block_size, max_tokens);
        let (prompt_required_blocks, evicted) = self
            .scheduler
            .block_manager
            .make_room_for_prompt(&seq, minimum_decode_blocks);
        let minimum_required_blocks = prompt_required_blocks.saturating_add(minimum_decode_blocks);
        let available_blocks = self.scheduler.block_manager.get_num_free_blocks();
        if evicted > 0 {
            crate::log_warn!(
                "Evicted {} prefix cache block(s) to reserve {} KV tokens for request admission (prompt + {} initial decode tokens).",
                evicted,
                minimum_required_blocks * self.econfig.block_size,
                minimum_decode_budget_tokens
            );
        }

        if minimum_required_blocks > available_blocks {
            let available_tokens = available_blocks * self.econfig.block_size;
            let required_tokens = minimum_required_blocks * self.econfig.block_size;
            candle_core::bail!(
                "Remaining {} kvcache tokens, but your request requires at least {} tokens (prompt plus {} decode budget tokens), please request later!",
                available_tokens,
                required_tokens,
                minimum_decode_budget_tokens
            );
        }
        let seq_id = self.scheduler.add(seq);
        if let Some(end_marker) = prefilled {
            self.seq_prefilled_reasoning_end.insert(seq_id, end_marker);
        }
        if let Some(replay_ids) = raw_replay_token_ids {
            self.seq_prompt_replays.insert(seq_id, replay_ids);
        }

        if *request_type == RequestType::Stream {
            self.stream_decoders
                .insert(seq_id, super::StreamDecoder::for_model(&self.model_type));
        }
        self.active_requests.insert(seq_id);
        self.work_ready.notify_one();
        Ok((seq_id, length))
    }

    pub fn add_request(
        &mut self,
        params: &SamplingParams,
        prompt: &str,
        request_type: RequestType,
        images: &Option<ImageData>,
        image_idx: i32,
    ) -> Result<(usize, usize, Receiver<StreamItem>)> {
        let (seq_id, prompt_length) =
            self.add_request_(params, prompt, &request_type, images, image_idx)?;
        let (tx, rx) = channel(1024);
        self.stream_senders.insert(seq_id, tx);
        self.request_types.insert(seq_id, request_type.clone());
        if self.econfig.server_mode.unwrap_or(true) && request_type != RequestType::Completion {
            log_warn!(
                "[{:?}] New request [Seq_id {}, {} tokens] received! (session_id: {:?})\n",
                request_type,
                seq_id,
                prompt_length,
                params.session_id,
            );
        }
        Ok((seq_id, prompt_length, rx))
    }

    /// Pretokenized variant of `add_request`. Caller has already done
    /// tokenize (typically via `preprocess`) outside the engine write
    /// lock, so the only work that needs `&mut self` is the scheduler-add.
    pub fn add_request_pretokenized(
        &mut self,
        params: &SamplingParams,
        prompt: &str,
        token_ids: Vec<u32>,
        request_type: RequestType,
        images: &Option<ImageData>,
        image_idx: i32,
    ) -> Result<(usize, usize, Receiver<StreamItem>)> {
        let (seq_id, prompt_length) = self.add_request_pretokenized_(
            params,
            prompt,
            token_ids,
            &request_type,
            images,
            image_idx,
        )?;
        let (tx, rx) = channel(1024);
        self.stream_senders.insert(seq_id, tx);
        self.request_types.insert(seq_id, request_type.clone());
        if self.econfig.server_mode.unwrap_or(true) && request_type != RequestType::Completion {
            log_warn!(
                "[{:?}] New request [Seq_id {}, {} tokens] received! (session_id: {:?})\n",
                request_type,
                seq_id,
                prompt_length,
                params.session_id,
            );
        }
        Ok((seq_id, prompt_length, rx))
    }

    /// Apply chat template + tokenize each `(params, messages)` pair under
    /// shared access (`&self`) so N concurrent server handlers can run this
    /// in parallel under their own `engine.read()` guards. Returns a list
    /// of `PreprocessedRequest`s that feed `generate_sync`
    /// or `generate_stream`, which acquire `engine.write()`
    /// only briefly for the scheduler-add step.
    pub fn preprocess(
        &self,
        params: &[SamplingParams],
        message_list: &[Vec<Message>],
        tools: &[Tool],
        log: bool,
    ) -> Result<Vec<PreprocessedRequest>> {
        if params.len() != message_list.len() {
            candle_core::bail!("size of sampling parameters is not match with size of prompts!");
        }
        let tools_vec: Vec<Tool> = tools.to_vec();
        params
            .iter()
            .zip(message_list)
            .map(|(param, messages)| self.preprocess_one(param, messages, &tools_vec, log))
            .collect()
    }

    pub(crate) fn preprocess_one(
        &self,
        params: &SamplingParams,
        messages: &Vec<Message>,
        tools: &Vec<Tool>,
        log: bool,
    ) -> Result<PreprocessedRequest> {
        let (prompt, token_ids) = self
            .render_prompt(params, messages, tools, log)
            .encode(&self.tokenizer, true)?;
        if log {
            log_info!(
                "Prompt after applying Chat Template: {}",
                prompt.replace("\n", "")
            );
        }
        Ok(PreprocessedRequest {
            params: params.clone(),
            prompt,
            image_idx: 0,
            token_ids,
        })
    }

    pub fn get_num_cached_tokens(&self) -> usize {
        self.scheduler.get_num_cached_tokens()
    }

    /// See [`Scheduler::get_num_cached_tokens_for_seq`].
    pub fn get_num_cached_tokens_for_seq(&self, seq_id: usize) -> Option<usize> {
        self.scheduler.get_num_cached_tokens_for_seq(seq_id)
    }

    fn trim_prompt_replay_prefix(
        replay_ids: &[u32],
        guidance_tokens: &GuidanceTokens,
    ) -> Option<Vec<u32>> {
        let start_idx = replay_ids
            .iter()
            .position(|token_id| guidance_tokens.reasoning_start_ids.contains(token_id))?;
        Some(replay_ids[start_idx..].to_vec())
    }

    fn build_prompt_replay_candidates(
        tokenizer: &Tokenizer,
        template: &ChatTemplate,
        tools: &Vec<Tool>,
        guidance_tokens: &GuidanceTokens,
    ) -> Vec<Vec<u32>> {
        let synthetic_messages = vec![Message {
            role: "user".to_string(),
            content: "__XINFER_REPLAY_PROBE__".to_string(),
            num_images: 0,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        let mut candidates = Vec::new();

        for enable_thinking in [true, false] {
            let mut replay_template = template.clone();
            replay_template.set_enable_thinking(enable_thinking);
            replay_template.set_messages(&synthetic_messages);
            let rendered = match replay_template.apply_chat_template(tools, false) {
                Ok(rendered) => rendered,
                Err(_) => continue,
            };
            let Some(replay_suffix) =
                replay_template.generation_prompt_replay_suffix(tools, &rendered)
            else {
                continue;
            };
            let Ok(encoding) = tokenizer.encode_fast(replay_suffix.as_str(), true) else {
                continue;
            };
            let ids = encoding.get_ids().to_vec();
            if let Some(replay_ids) = Self::trim_prompt_replay_prefix(&ids, guidance_tokens) {
                // crate::log_info!(
                //     "Missing suffix detected {} -> {:?}",
                //     replay_suffix,
                //     replay_ids
                // );
                candidates.push(replay_ids);
            }
        }

        candidates.sort_by_key(|ids| std::cmp::Reverse(ids.len()));
        candidates.dedup();
        candidates
    }

    fn match_prompt_replay_candidate(&self, prompt_token_ids: &[u32]) -> Option<Vec<u32>> {
        self.prompt_replay_candidates
            .iter()
            .find(|candidate| prompt_token_ids.ends_with(candidate.as_slice()))
            .cloned()
    }

    /// Output token count and elapsed milliseconds since first token.
    pub(crate) fn agent_decode_progress(&self, id: usize, now: usize) -> Option<(usize, usize)> {
        let start = *self.decode_start_times.get(&id)?;
        Some((*self.decode_length.get(&id)?, now.saturating_sub(start)))
    }

    pub(crate) fn agent_snapshot(&self) -> serde_json::Value {
        let total = self.scheduler.get_total_kv_tokens();
        let remaining = self.get_available_kv_tokens();
        let now = chrono::Utc::now().timestamp_millis() as usize;
        let mut requests = Vec::new();
        for id in &self.active_requests {
            let progress = self.agent_decode_progress(*id, now);
            let tokens = progress.map_or(0, |(tokens, _)| tokens);
            let rate =
                progress.map(|(_, ms)| tokens.saturating_sub(1) as f64 * 1000.0 / ms.max(1) as f64);
            requests.push(serde_json::json!({"id":id,"tokens":tokens,"rate":rate}));
        }
        serde_json::json!({"active":requests, "kv_total":total, "kv_free":remaining,
            "kv_used":total.saturating_sub(remaining),"prefix":self.get_num_cached_tokens()})
    }

    pub fn get_available_kv_tokens(&self) -> usize {
        self.scheduler.get_available_kv_tokens()
    }

    fn take_prompt_replay_token_ids(&mut self, seq_id: usize) -> Option<Vec<u32>> {
        self.seq_prompt_replays.remove(&seq_id)
    }

    pub fn notify_runner_finished(&mut self, id: usize) -> Result<()> {
        match &mut *self.runners.write() {
            RunnerType::Thread(model_runner) => Ok(model_runner.finished(id)),
            RunnerType::Process(ref mut runner_streams) => {
                for stream in runner_streams {
                    send_local(
                        &mut vec![stream.try_clone()?],
                        &MessageType::FinishDecode(id))?;
                }
                Ok(())
            }
            RunnerType::MultiNodeMaster {
                ref mut local_streams,
                ref mut remote_streams,
            } => {
                let msg = MessageType::FinishDecode(id);
                for stream in local_streams.iter_mut() {
                    send_local(&mut vec![stream.try_clone()?], &msg)?;
                }
                let serialized = rmp_serde::to_vec(&msg).expect("MsgPack serialization failed");
                for tcp_stream in remote_streams.iter_mut() {
                    crate::utils::multi_node::send_tcp(tcp_stream, &serialized)?;
                }
                Ok(())
            }
        }
    }

    /// Release hybrid GDN/Mamba active slots queued by scheduler-side abort paths.
    pub fn drain_pending_runner_releases(&mut self) {
        let pending = self.scheduler.take_pending_runner_releases();
        for seq_id in pending {
            // Route scheduler-side aborts through the normal cancellation path
            // so the request bookkeeping and response channel are cleaned up as
            // well as the runner slot. Avoid a second notification when the
            // request was already cancelled by another path.
            if !self.cancelled_sequences.contains(&seq_id) {
                self.cancelled_sequences.push(seq_id);
            }
        }
        if !self.cancelled_sequences.is_empty() {
            self.check_canceled(Some("Insufficient resources to resume generation".into()));
        }
    }

    /// Answer the pending master-bridge requests (the probes + the east-west
    /// leg-1 index queries). The main loop calls this each iteration under
    /// the engine write lock, so the scheduler stays single-writer.
    fn drain_master_bridge(&mut self) {
        let Some(queue) = &self.probe_queue else {
            return;
        };
        let mut pending = queue.lock().expect("probe queue poisoned");
        while let Some(request) = pending.pop_front() {
            match request {
                MasterBridgeRequest::Probe { prefix_tokens, reply } => {
                    let answer = self.scheduler.probe_answer(&prefix_tokens);
                    if reply.send(BridgeReply::Answer(answer)).is_err() {
                        crate::log_warn!("probe reply dropped: the listener for the request is gone");
                    }
                }
                MasterBridgeRequest::ShipPrefix { seq_id, prefix_tokens, reply } => {
                    let (ok, blocks, prefix_len, hash) =
                        self.scheduler.ship_prefix_indices(seq_id, &prefix_tokens);
                    // The data build (the runner's caches; the master supplies
                    // the block ids it owns): the package ships P -> D on the
                    // PD channel; the D re-slices it for the target.
                    let built = if ok {
                        self.scheduler
                            .try_ship_prefix_state(seq_id as usize, &blocks, prefix_len, hash)
                    } else {
                        false
                    };
                    let res = ShipPrefixResult { ok: built, cached_blocks: blocks, prefix_len };
                    if reply.send(BridgeReply::Ship(res)).is_err() {
                        crate::log_warn!("ship-prefix reply dropped: the listener for the request is gone");
                    }
                }
            }
        }
    }

    /// Phase 1: Schedule sequences and prepare data for the forward pass.
    /// Returns (scheduled_ids, is_prefill, cloned_sequences) or None if no work.
    pub fn prepare_step(&mut self) -> Result<Option<(Vec<usize>, bool, Vec<Sequence>)>> {
        let Some((scheduled_ids, is_prefill)) = self.schedule_step()? else {
            return Ok(None);
        };
        let seqs = self.scheduler.get_sequences(&scheduled_ids);
        let owned_seqs: Vec<Sequence> = seqs
            .iter()
            .map(|s| {
                if is_prefill {
                    s.clone_for_prefill_forward()
                } else {
                    (*s).clone()
                }
            })
            .collect();
        Ok(Some((scheduled_ids, is_prefill, owned_seqs)))
    }

    fn schedule_step(&mut self) -> Result<Option<(Vec<usize>, bool)>> {
        self.check_canceled(None);
        let (scheduled_ids, is_prefill) = self.scheduler.schedule()?;
        if scheduled_ids.is_empty() {
            return Ok(None);
        }

        if is_prefill {
            let downgraded = self
                .scheduler
                .fallback_missing_mamba_prefix_snapshots(&scheduled_ids)?;
            if downgraded > 0 {
                crate::log_warn!(
                    "Prefill fallback: {} sequence(s) downgraded to full prefill due to missing mamba snapshots.",
                    downgraded
                );
            }
        }

        // Pre-allocate blocks for speculative verify positions before cloning sequences
        if !is_prefill && scheduled_ids.len() == 1 {
            if self.econfig.num_speculative_tokens.unwrap_or(0) > 0
                && (!self.econfig.lora.enabled()
                    || self
                        .scheduler
                        .get_sequences(&scheduled_ids)
                        .iter()
                        .all(|s| s.sampling_params.lora_adapters.is_empty()))
                && (crate::speculative::uses_builtin_mtp(&self.econfig)
                    || crate::speculative::uses_dflash(&self.econfig))
            {
                let spec_tokens = self.econfig.num_speculative_tokens.unwrap_or(0);
                self.scheduler
                    .pre_allocate_mtp_blocks(&scheduled_ids, spec_tokens + 1);
            }
        }

        Ok(Some((scheduled_ids, is_prefill)))
    }

    // Release the engine lock for inference without copying prompt, output
    // history and image data on every decode step.
    fn prepare_inputs(&mut self) -> Result<Option<(Vec<usize>, ForwardInputs)>> {
        let Some((ids, prefill)) = self.schedule_step()? else {
            return Ok(None);
        };
        let rows = self.scheduler.get_sequences(&ids);
        let inputs = if prefill {
            // Local runners can use the actual warmup boundary so a partial
            // prompt never consumes a sample. IPC omits that field.
            let local = matches!(&*self.runners.read(), RunnerType::Thread(_));
            ForwardInputs::Prefill(
                rows.into_iter()
                    .map(|seq| {
                        if local {
                            seq.clone()
                        } else {
                            seq.clone_for_prefill_forward()
                        }
                    })
                    .collect(),
            )
        } else {
            ForwardInputs::Decode(rows.into_iter().map(DecodeSequence::new).collect())
        };
        Ok(Some((ids, inputs)))
    }

    /// Phase 2: Run the forward pass. Does NOT require the engine lock - only the runner lock.
    pub fn run_forward(
        runners: &Arc<RwLock<RunnerType>>,
        owned_seqs: &[Sequence],
        is_prefill: bool,
    ) -> Result<Vec<u32>> {
        let inputs = if is_prefill {
            ForwardInputs::Prefill(owned_seqs.to_vec())
        } else {
            ForwardInputs::Decode(owned_seqs.iter().map(DecodeSequence::new).collect())
        };
        Self::run_inputs(runners, inputs, true, None)
    }

    fn run_inputs(
        runners: &Arc<RwLock<RunnerType>>,
        inputs: ForwardInputs,
        lora_enabled: bool,
        telemetry: Option<&Recorder>,
    ) -> Result<Vec<u32>> {
        match &mut *runners.write() {
            RunnerType::Thread(model_runner) => match inputs {
                ForwardInputs::Prefill(rows) => {
                    let refs: Vec<_> = rows.iter().collect();
                    model_runner.run(Seqs::SeqRefs(&refs), true)
                }
                ForwardInputs::Decode(rows) => model_runner.run(Seqs::DecodeVec(&rows), false),
            },
            RunnerType::Process(runner_streams) => Self::run_forward_on_local_streams(
                runner_streams,
                &inputs.into_request(lora_enabled),
                telemetry,
            ),
            RunnerType::MultiNodeMaster {
                local_streams,
                remote_streams,
            } => {
                let request = inputs.into_request(lora_enabled);
                let serialized =
                    rmp_serde::to_vec(&request).expect("MsgPack serialization failed");

                // Send to remote worker nodes via TCP (fire-and-forget the responses;
                // NCCL all-reduce synchronizes the actual computation)
                for tcp_stream in remote_streams.iter_mut() {
                    if let Err(e) = crate::utils::multi_node::send_tcp(tcp_stream, &serialized) {
                        candle_core::bail!("Failed to send forward to remote worker: {}", e);
                    }
                }

                // Run on local runners (which also participate in the NCCL collective)
                let result = Self::run_forward_on_local_streams(local_streams, &request, telemetry);

                // Collect acks from remote workers
                for tcp_stream in remote_streams.iter_mut() {
                    match crate::utils::multi_node::recv_tcp(tcp_stream) {
                        Ok(data) => {
                            let resp: MessageType = rmp_serde::from_slice::<MessageType>(&data)
                                .expect("Failed to deserialize remote worker response");
                            match resp {
                                MessageType::RunResponse(ref ids) if ids.is_empty() => {
                                    candle_core::bail!("Remote worker returned empty response");
                                }
                                MessageType::RunResponse(_) => {} // OK
                                other => {
                                    candle_core::bail!("Unexpected remote response: {:?}", other);
                                }
                            }
                        }
                        Err(e) => {
                            candle_core::bail!("Failed to receive from remote worker: {}", e);
                        }
                    }
                }

                result
            }
        }
    }

    fn step_response(
        stream: &mut LocalStream,
        telemetry: Option<&Recorder>,
    ) -> std::io::Result<MessageType> {
        loop {
            match receive_local(stream)? {
                MessageType::CacheStatus(event) => {
                    if let Some(rec) = telemetry {
                        rec.cache_event(event);
                    }
                }
                response => return Ok(response),
            }
        }
    }

    fn run_forward_on_local_streams(
        runner_streams: &mut Vec<LocalStream>,
        request: &MessageType,
        telemetry: Option<&Recorder>,
    ) -> Result<Vec<u32>> {
        let cloned_streams: Vec<LocalStream> = runner_streams
            .iter_mut()
            .map(|s| s.try_clone().expect("clone failed"))
            .collect();

        let all_outputs: Result<Vec<Vec<u32>>> = cloned_streams
            .into_par_iter()
            .map(|mut stream| {
send_local(&mut vec![stream.try_clone()?], request)?;
                let response = Self::step_response(&mut stream, telemetry)?;

                match response {
                    MessageType::RunResponse(output_ids) => {
                        if output_ids.len() == 0 {
                            candle_core::bail!("Runner step error, no response!")
                        } else {
                            Ok(output_ids)
                        }
                    }
                    other => {
                        candle_core::bail!("Unexpected response type: {:?}", other)
                    }
                }
            })
            .collect();

        let all_outputs = all_outputs.map_err(candle_core::Error::wrap)?;
        if let Some(output_ids) = all_outputs.first() {
            Ok(output_ids.clone())
        } else {
            candle_core::bail!("No output ids received from model runners");
        }
    }

    fn run_mtp_on_local_streams(
        runner_streams: &mut Vec<LocalStream>,
        request: &MessageType,
        telemetry: Option<&Recorder>,
    ) -> Result<Vec<Vec<u32>>> {
        // MTP executes tensor-parallel attention/MoE kernels and therefore every
        // local runner must enter the same NCCL collectives. Send the request to
        // all ranks before waiting for any response; waiting on rank 0 first would
        // deadlock while the other ranks are still idle.
        let cloned_streams: Vec<LocalStream> = runner_streams
            .iter_mut()
            .map(|s| s.try_clone().expect("clone failed"))
            .collect();

        let all_outputs: Result<Vec<Vec<Vec<u32>>>> = cloned_streams
            .into_par_iter()
            .map(|mut stream| {
send_local(&mut vec![stream.try_clone()?], request)?;
                match Self::step_response(&mut stream, telemetry)? {
                    MessageType::RunResponseMTP(multi_tokens) if !multi_tokens.is_empty() => {
                        Ok(multi_tokens)
                    }
                    MessageType::RunResponseMTP(_) => {
                        candle_core::bail!("MTP runner returned empty response")
                    }
                    other => {
                        candle_core::bail!("Unexpected MTP response type: {:?}", other)
                    }
                }
            })
            .collect();

        let all_outputs = all_outputs.map_err(candle_core::Error::wrap)?;
        all_outputs
            .into_iter()
            .next()
            .ok_or_else(|| candle_core::Error::Msg("No response from local MTP runners".into()))
    }

    /// Run MTP speculative decode forward pass.
    /// Returns Vec<Vec<u32>> where each inner vec contains all accepted tokens for that sequence.
    fn run_forward_mtp(
        runners: &Arc<RwLock<RunnerType>>,
        sequences: Vec<DecodeSequence>,
        telemetry: Option<&Recorder>,
    ) -> Result<Vec<Vec<u32>>> {
        match &mut *runners.write() {
            RunnerType::Thread(model_runner) => {
                model_runner.run_mtp_decode(Seqs::DecodeVec(&sequences))
            }
            RunnerType::Process(ref mut runner_streams) => {
                use crate::runner::MessageType;

                let request = MessageType::RunDecodeMTP(sequences);
                Self::run_mtp_on_local_streams(runner_streams, &request, telemetry)
            }
            RunnerType::MultiNodeMaster {
                ref mut local_streams,
                ref mut remote_streams,
            } => {
                use crate::runner::MessageType;

                let request = MessageType::RunDecodeMTP(sequences);
                let serialized =
                    rmp_serde::to_vec(&request).expect("MsgPack serialization failed");

                for tcp_stream in remote_streams.iter_mut() {
                    if let Err(e) = crate::utils::multi_node::send_tcp(tcp_stream, &serialized) {
                        candle_core::bail!("Failed to send MTP forward to remote worker: {}", e);
                    }
                }

                let result = Self::run_mtp_on_local_streams(local_streams, &request, telemetry);

                for tcp_stream in remote_streams.iter_mut() {
                    let _ = crate::utils::multi_node::recv_tcp(tcp_stream);
                }

                result
            }
        }
    }

    fn run_dflash_on_local_streams(
        runner_streams: &mut Vec<LocalStream>,
        request: &MessageType,
    ) -> Result<Vec<Vec<u32>>> {
        let cloned_streams: Vec<LocalStream> = runner_streams
            .iter_mut()
            .map(|stream| stream.try_clone().expect("clone failed"))
            .collect();
        let all_outputs: Result<Vec<Vec<Vec<u32>>>> = cloned_streams
            .into_par_iter()
            .map(|mut stream| {
                send_local(&mut vec![stream.try_clone()?], request)?;
                match receive_local(&mut stream)? {
                    MessageType::RunResponseDFlash(tokens) if !tokens.is_empty() => Ok(tokens),
                    MessageType::RunResponseDFlash(_) => {
                        candle_core::bail!("DFlash runner returned empty response")
                    }
                    other => candle_core::bail!("Unexpected DFlash response type: {:?}", other),
                }
            })
            .collect();
        all_outputs
            .map_err(candle_core::Error::wrap)?
            .into_iter()
            .next()
            .ok_or_else(|| candle_core::Error::Msg("No response from local DFlash runners".into()))
    }

    fn run_forward_dflash(
        runners: &Arc<RwLock<RunnerType>>,
        sequences: Vec<DecodeSequence>,
    ) -> Result<Vec<Vec<u32>>> {
        match &mut *runners.write() {
            RunnerType::Thread(model_runner) => {
                model_runner.run_dflash_decode(Seqs::DecodeVec(&sequences))
            }
            RunnerType::Process(runner_streams) => {
                let request = MessageType::RunDecodeDFlash(sequences);
                Self::run_dflash_on_local_streams(runner_streams, &request)
            }
            RunnerType::MultiNodeMaster {
                local_streams,
                remote_streams,
            } => {
                let request = MessageType::RunDecodeDFlash(sequences);
                let serialized =
                    rmp_serde::to_vec(&request).expect("MsgPack serialization failed");
                for stream in remote_streams.iter_mut() {
                    crate::utils::multi_node::send_tcp(stream, &serialized)?;
                }
                let result = Self::run_dflash_on_local_streams(local_streams, &request);
                for stream in remote_streams.iter_mut() {
                    let _ = crate::utils::multi_node::recv_tcp(stream);
                }
                result
            }
        }
    }

    /// Phase 3: Postprocess forward pass results, deliver tokens, and do maintenance.
    /// Handles both single-token (normal decode/prefill) and multi-token (MTP) outputs.
    pub fn finish_step(
        &mut self,
        scheduled_ids: Vec<usize>,
        is_prefill: bool,
        multi_output_ids: Vec<Vec<u32>>,
    ) -> Result<usize> {
        if scheduled_ids.len() != multi_output_ids.len() {
            candle_core::bail!(
                "Forward output count mismatch: {} scheduled sequence(s), {} output row(s)",
                scheduled_ids.len(),
                multi_output_ids.len()
            );
        }

        // Keep the dense output order through prefill compaction.
        let (indices, outputs) = if is_prefill {
            let (positions, indices) = self.scheduler.filter_prefill_finished(&scheduled_ids);
            if indices.is_empty() {
                self.check_canceled(None);
                return Ok(scheduled_ids.len());
            }
            let mut rows = multi_output_ids;
            let outputs = positions
                .into_iter()
                .map(|i| std::mem::take(&mut rows[i]))
                .collect();
            (indices, outputs)
        } else {
            (scheduled_ids, multi_output_ids)
        };
        self.scheduler.postprocess(&indices, &outputs);
        let mut prefill_batch: Vec<(usize, usize, f32, bool)> = Vec::new();
        for (&idx, step_tokens) in indices.iter().zip(&outputs) {
            let sq = self.scheduler.get_running(idx);
            if let Some(s) = sq {
                let seq_id = s.id;
                if s.is_finished() {
                    if let Some(sender) = self.stream_senders.get_mut(&seq_id) {
                        if let Some(request_type) = self.request_types.get(&seq_id) {
                            let prompt_start_time = s.created_time();

                            let decode_finish_time = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .expect("Time went backwards")
                                .as_millis()
                                as usize;
                            let decode_start_time = if let Some(decode_start_time) =
                                self.decode_start_times.get(&seq_id)
                            {
                                *decode_start_time
                            } else {
                                decode_finish_time
                            };

                            if let Some(recorder) = &self.telemetry {
                                recorder.completed(
                                    seq_id,
                                    s.len().saturating_sub(s.output_len()),
                                    s.output_len(),
                                    s.prefix_hit_tokens,
                                    decode_start_time.saturating_sub(prompt_start_time),
                                    decode_finish_time.saturating_sub(decode_start_time),
                                );
                            }
                            // Limit and tool-call termination may append tokens in
                            // this very step. EOS and stop markers append nothing.
                            let previous = self.decode_length.get(&seq_id).copied().unwrap_or(0);
                            let appended = &s.output_ids[previous.min(s.output_len())..];
                            let replay =
                                self.seq_prompt_replays.remove(&seq_id).unwrap_or_default();
                            for tok in replay.into_iter().chain(appended.iter().copied()) {
                                if let Some(item) = stream_item(
                                    self.stream_decoders.get_mut(&seq_id),
                                    &self.tokenizer,
                                    tok,
                                )? {
                                    let _ = sender.try_send(item);
                                }
                            }
                            if *request_type == RequestType::Stream {
                                let _ = sender.try_send(StreamItem::Done((
                                    prompt_start_time,
                                    decode_start_time,
                                    decode_finish_time,
                                    s.output_ids.len(),
                                    s.stop_sequence.clone(),
                                )));
                            } else {
                                let _ = sender.try_send(StreamItem::Completion((
                                    prompt_start_time,
                                    decode_start_time,
                                    decode_finish_time,
                                    s.output_ids.clone(),
                                    s.stop_sequence.clone(),
                                )));
                            }
                        }
                    }

                    self.stream_senders.remove(&seq_id);
                    self.request_types.remove(&seq_id);
                    self.stream_decoders.remove(&seq_id);
                    self.active_requests.remove(&seq_id);
                    self.decode_start_times.remove(&seq_id);
                    self.decode_length.remove(&seq_id);
                    self.seq_prefilled_reasoning_end.remove(&seq_id);
                    self.seq_prompt_replays.remove(&seq_id);
                    let _ = self.notify_runner_finished(seq_id);
                } else {
                    if !self.decode_start_times.contains_key(&seq_id) {
                        let cur_time = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .expect("Time went backwards")
                            .as_millis() as usize;
                        self.decode_start_times.insert(seq_id, cur_time);

                        let time_costs = cur_time.saturating_sub(s.created_time());
                        if time_costs / 100 > 0 && s.len() > 0 {
                            prefill_batch.push((
                                seq_id,
                                s.len().saturating_sub(s.output_len()),
                                time_costs as f32 / 1000f32,
                                s.num_cached_tokens > 0,
                            ));
                        }
                    }

                    self.decode_length.insert(seq_id, s.output_len());

                    let mut token_ids = if step_tokens.len() > 1 {
                        step_tokens.to_vec()
                    } else if self.is_pd_mode() && s.pd_first_token.is_some() && s.output_len() == 2
                    {
                        vec![s.pd_first_token.unwrap_or(s.last_token), s.last_token]
                    } else {
                        vec![s.last_token]
                    };
                    if let Some(mut replay_ids) = self.take_prompt_replay_token_ids(seq_id) {
                        replay_ids.extend(token_ids);
                        token_ids = replay_ids;
                    }

                    if let Some(sender) = self.stream_senders.get_mut(&seq_id) {
                        for id in token_ids {
                            if let Some(item) = stream_item(
                                self.stream_decoders.get_mut(&seq_id),
                                &self.tokenizer,
                                id,
                            )? {
                                if sender.try_send(item).is_err() {
                                    crate::log_error!(
                                        "Error when sending token to client [seq_id {}]",
                                        seq_id
                                    );
                                    self.cancelled_sequences.push(seq_id);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        if !prefill_batch.is_empty() {
            let seq_ids: Vec<usize> = prefill_batch.iter().map(|(id, _, _, _)| *id).collect();
            let total_tokens: usize = prefill_batch.iter().map(|(_, t, _, _)| *t).sum();
            let max_time: f32 = prefill_batch
                .iter()
                .map(|(_, _, t, _)| *t)
                .fold(0.0f32, f32::max);
            if max_time > 0.0 {
                crate::log_info!(
                    "Prefilling {} seq(s) {:?}: {} total tokens in {:.2}s ({:.2} tokens/s)",
                    prefill_batch.len(),
                    seq_ids,
                    total_tokens,
                    max_time,
                    total_tokens as f32 / max_time,
                );
            }
        }
        if self.econfig.server_mode.unwrap_or(true) {
            self.may_print_decoding_throughput(&indices);
        }
        self.scheduler.clear_finished();
        self.check_canceled(None);
        Ok(indices.len())
    }

    pub fn try_release_cache(&mut self, tokens_required: usize) -> bool {
        if tokens_required == 0 {
            return self.scheduler.evict_prefix_cache_blocks(1) > 0;
        }

        let required_blocks = tokens_required.div_ceil(self.econfig.block_size);
        self.scheduler
            .evict_prefix_cache_until_free(required_blocks)
            > 0
    }

    pub fn check_canceled(&mut self, reason: Option<String>) {
        if !self.cancelled_sequences.is_empty() {
            for i in 0..self.cancelled_sequences.len() {
                let seq_id = self.cancelled_sequences[i];
                if reason.is_none() {
                    self.scheduler.cache_interrupted_prompt(seq_id);
                }
                self.scheduler.cancel(seq_id);
                // Ensure model-side per-sequence state (e.g., Qwen3.5 Mamba cache slot) is released.
                let _ = self.notify_runner_finished(seq_id);
                self.active_requests.remove(&seq_id);
                self.request_types.remove(&seq_id);
                self.decode_length.remove(&seq_id);
                self.stream_decoders.remove(&seq_id);
                self.decode_start_times.remove(&seq_id);
                self.seq_prefilled_reasoning_end.remove(&seq_id);
                self.seq_prompt_replays.remove(&seq_id);
                if let (Some(r), Some(sender)) = (&reason, self.stream_senders.get(&seq_id)) {
                    let _ = sender.try_send(StreamItem::Error(r.clone()));
                }
                self.stream_senders.remove(&seq_id);
            }
            self.scheduler.clear_finished();
            self.cancelled_sequences.clear();
        }
        self.drain_pending_runner_releases();
    }

    pub fn may_print_decoding_throughput(&mut self, active_indices: &Vec<usize>) {
        if active_indices.is_empty() || self.active_requests.is_empty() {
            return;
        }
        let cur_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("Time went backwards")
            .as_millis() as usize;
        if cur_time.saturating_sub(self.last_check_throughput_time) < 10000 {
            return;
        }
        self.last_check_throughput_time = cur_time;

        let mut total_decoded_length = 0;
        let mut total_decoded_time_costs = 0;

        let mut seq_ids = Vec::new();
        for &idx in active_indices {
            if let Some(seq) = self.scheduler.get_running(idx) {
                if let Some(length) = self.decode_length.get(&seq.id) {
                    total_decoded_length += length;
                }
                if let Some(start_time) = self.decode_start_times.get(&seq.id) {
                    total_decoded_time_costs += cur_time.saturating_sub(*start_time);
                }
                seq_ids.push(seq.id);
            }
        }

        if total_decoded_length > 0 && total_decoded_time_costs / 1000 > 0 {
            let avg_throughput = total_decoded_length * 1000 / total_decoded_time_costs;
            crate::log_info!(
                "Decoding: {} active request(s) [Seq: {:?}], avg. {} tokens/s per request (total: {} tokens/s)",
                active_indices.len(),
                seq_ids,
                avg_throughput,
                avg_throughput * active_indices.len()
            )
        }

        if total_decoded_length % 100 > 50 {
            self.scheduler.print_free_blocks();
        }
    }

    pub fn cancel(&mut self, seq_id: usize) {
        self.cancelled_sequences.push(seq_id);
    }

    pub fn cancel_all_with_reason(&mut self, reason: Option<String>) -> bool {
        for seq_id in &self.active_requests {
            self.cancelled_sequences.push(*seq_id);
        }
        let has_requests_to_cancel = self.cancelled_sequences.len() > 0;
        self.check_canceled(reason);
        has_requests_to_cancel
    }

    pub fn apply_chat_template(
        &self,
        params: &SamplingParams,
        messages: &Vec<Message>,
        tools: &Vec<Tool>,
        log: bool,
    ) -> (String, i32) {
        (
            self.render_prompt(params, messages, tools, log).into_text(),
            0,
        )
    }

    pub(crate) fn render_prompt(
        &self,
        params: &SamplingParams,
        messages: &Vec<Message>,
        tools: &Vec<Tool>,
        log: bool,
    ) -> RenderedPrompt {
        let mut prompt_template = self.get_chat_template();
        let default_enable_thinking = self.template.enable_thinking();
        if let Some(grammar) = &params.grammar {
            if is_reasoning_grammar(&grammar) {
                prompt_template.set_enable_thinking(true);
            } else {
                // Grammar without reasoning rules: thinking is handled at the mask
                // level (GuidanceState defers grammar until after </think>), so use
                // the default thinking setting — same as the no-grammar path.
                prompt_template
                    .set_enable_thinking(params.thinking.unwrap_or(default_enable_thinking));
            }
        } else {
            prompt_template.set_enable_thinking(params.thinking.unwrap_or(default_enable_thinking));
        };
        prompt_template.set_reasoning_effort(
            params
                .reasoning_effort
                .as_ref()
                .and_then(|effort| effort.chat_template_value()),
        );
        prompt_template.set_messages(messages);
        let mut rendered = prompt_template
            .render_prompt(tools, log)
            .unwrap_or_else(|err| {
                if log {
                    crate::log_error!(
                        "Applying Chat Template failed: {err:?}, using default template"
                    );
                }
                prompt_template.render_default(&self.default_chat_template)
            });
        rendered.trim_suffix(|prompt| self.aligned_prompt_len(prompt, params));
        rendered
    }

    fn aligned_prompt_len(&self, prompt: &str, params: &SamplingParams) -> usize {
        // Generation alignment and open/close parity enforcement
        if let Some(grammar) = &params.grammar {
            if self.guidance_tokens.add_bos_token {
                // BOS-based trimming: trim the last BOS token from the prompt tail.
                // Only trim if the prompt actually ends with the BOS string to avoid
                // splitting in the middle of a multi-turn conversation.
                if let Ok(bos_string) = self
                    .tokenizer
                    .decode(&self.guidance_tokens.bos_token_ids, false)
                {
                    if prompt.trim_end().ends_with(&bos_string) {
                        if let Some((prefix, _)) = prompt.rsplit_once(&bos_string) {
                            return prefix.len();
                        }
                    }
                }
                for bos_token in self.guidance_tokens.bos_token_ids.iter() {
                    if let Ok(bos_string) = self.tokenizer.decode(&[*bos_token], false) {
                        if prompt.trim_end().ends_with(&bos_string) {
                            if let Some((prefix, _)) = prompt.rsplit_once(&bos_string) {
                                return prefix.len();
                            }
                        }
                    }
                }
            } else {
                // Reasoning tag-based trimming: check for reasoning start/end tokens
                if let Some((start_str, end_str)) =
                    get_reasoning_token_strings(&self.guidance_tokens, &self.tokenizer)
                {
                    if is_reasoning_grammar(&grammar) {
                        // Control entire reasoning block via guidance
                        if prompt.trim().ends_with(&start_str) || prompt.trim().ends_with(&end_str)
                        {
                            if let Some((prompt, _trimmed)) = prompt.rsplit_once(&start_str) {
                                return prompt.len();
                            }
                        }
                    } else if params.guidance_reasoning_end_ids.is_empty() {
                        // Only trim <think> when NOT using two-phase reasoning.
                        // With two-phase reasoning, the model needs the <think> prefix
                        // to generate reasoning freely before grammar constraints kick in.
                        if prompt.trim().ends_with(&start_str) {
                            if let Some((prompt, _trimmed)) = prompt.rsplit_once(&start_str) {
                                return prompt.len();
                            }
                        }
                    }
                }
            }
        }
        prompt.len()
    }

    pub fn is_idle(&self) -> bool {
        self.active_requests.is_empty()
    }

    pub fn is_pd_mode(&self) -> bool {
        self.econfig.pd_config.is_some()
    }

    pub fn is_pd_server(&self) -> bool {
        if let Some(p_cfg) = &self.econfig.pd_config {
            matches!(p_cfg.role, PdRole::Server)
        } else {
            false
        }
    }

    /// Registers preprocessed completion requests. Callers should run
    /// `preprocess(...)` under `engine.read()` first, then call this under
    /// `engine.write()` so the write lock is held only for request admission.
    pub fn generate_sync(
        &mut self,
        preprocessed: Vec<PreprocessedRequest>,
        images: Option<ImageData>,
        logger: &Option<Arc<ChatCompletionLogger>>,
    ) -> Result<Vec<(usize, usize, mpsc::Receiver<StreamItem>)>> {
        let mut receivers = Vec::with_capacity(preprocessed.len());
        for pp in preprocessed {
            if let Some(ref l) = logger {
                l.log_prompt(&pp.prompt);
            }
            match self.add_request_pretokenized(
                &pp.params,
                &pp.prompt,
                pp.token_ids,
                RequestType::Completion,
                &images,
                pp.image_idx,
            ) {
                Ok(receiver) => receivers.push(receiver),
                Err(err) => {
                    // The write lock is still held. None of the earlier
                    // rows in this batch has reached a runner yet.
                    for (id, _, _) in receivers {
                        self.scheduler.cancel(id);
                        self.active_requests.remove(&id);
                        self.stream_senders.remove(&id);
                        self.request_types.remove(&id);
                        self.seq_prefilled_reasoning_end.remove(&id);
                        self.seq_prompt_replays.remove(&id);
                    }
                    return Err(err);
                }
            }
        }
        Ok(receivers)
    }

    pub async fn collect_sync_results(
        receivers: Vec<(usize, usize, mpsc::Receiver<StreamItem>)>,
        tokenizer: Arc<Tokenizer>,
        logger: Option<Arc<ChatCompletionLogger>>,
    ) -> Result<Vec<GenerationOutput>> {
        Ok(Self::collect_results_with_ids(receivers, tokenizer, logger)
            .await?
            .into_iter()
            .map(|(output, _)| output)
            .collect())
    }

    // The HTTP adapters need the actual completion IDs for native control
    // detection. Keep the public GenerationOutput and Python ABI unchanged.
    pub(crate) async fn collect_results_with_ids(
        receivers: Vec<(usize, usize, mpsc::Receiver<StreamItem>)>,
        tokenizer: Arc<Tokenizer>,
        logger: Option<Arc<ChatCompletionLogger>>,
    ) -> Result<Vec<(GenerationOutput, Vec<u32>)>> {
        // Create futures for each receiver (do NOT spawn detached tasks)
        let tasks = receivers
            .into_iter()
            .map(|(seq_id, prompt_length, mut rx)| {
                let tokenizer = Arc::clone(&tokenizer);
                let logger = logger.clone();
                async move {
                    let mut output = None;

                    // Initialize decoder for incremental logging if needed
                    let mut decoder = logger.as_ref().map(|_| tokenizer.decode_stream(true));

                    while let Some(msg) = rx.recv().await {
                        match msg {
                            StreamItem::Completion((
                                prompt_start,
                                decode_start,
                                decode_finish,
                                decoded_ids,
                                stop_sequence,
                            )) => {
                                let decoded_len = decoded_ids.len();
                                let decode_output = if tokenizer
                                    .token_to_id("<|content_model_end_sampling|>")
                                    .is_some()
                                {
                                    let mut decoder = super::StreamDecoder {
                                        neutrino: Some(Default::default()),
                                        ..Default::default()
                                    };
                                    let mut text = String::new();
                                    for &id in &decoded_ids {
                                        if let Some(chunk) = decoder.step(&tokenizer, id)? {
                                            text.push_str(&chunk);
                                        }
                                    }
                                    text
                                } else {
                                    crate::utils::muse_chat::decode(&tokenizer, &decoded_ids)?
                                };

                                output = Some((
                                    GenerationOutput {
                                        seq_id,
                                        prompt_length,
                                        prompt_start_time: prompt_start,
                                        decode_start_time: decode_start,
                                        decode_finish_time: decode_finish,
                                        decoded_length: decoded_len,
                                        decode_output,
                                        stop_sequence,
                                    },
                                    decoded_ids,
                                ));
                                break;
                            }
                            StreamItem::Token(_, _) => {}
                            StreamItem::TokenID(id) => {
                                if let Some(d) = decoder.as_mut() {
                                    if let Ok(Some(text)) = d.step(id) {
                                        if let Some(l) = &logger {
                                            l.log_stream_token(&text);
                                        }
                                    }
                                }
                            }
                            StreamItem::Done(_) => {
                                crate::log_info!("Sequence [seq_id {}] finished!", seq_id);
                                break;
                            }
                            StreamItem::Error(e) => {
                                candle_core::bail!("Error in sequence {seq_id}: {e}");
                            }
                        }
                    }

                    output.ok_or_else(|| {
                        candle_core::Error::msg(format!(
                            "Sequence {seq_id} closed before completion"
                        ))
                    })
                }
            });

        // Wait for all decoding tasks
        let outputs = join_all(tasks).await;

        // Never silently shift responses into the wrong batch positions.
        outputs.into_iter().collect()
    }

    pub fn free_resources(&mut self) {
        crate::log_error!("***Release all resources for future usage!");
        self.scheduler.clear_finished();
        let released_ids = self.scheduler.release_waitings();
        for seq_id in released_ids {
            let _ = self.notify_runner_finished(seq_id);
        }
        self.seq_prefilled_reasoning_end.clear();
        self.seq_prompt_replays.clear();
    }

    /// Returns the reasoning end marker when the prompt for this sequence
    /// already ended with an opening think marker.
    pub fn get_prefilled_reasoning_end_marker(&self, seq_id: usize) -> Option<String> {
        self.seq_prefilled_reasoning_end.get(&seq_id).cloned()
    }

    /// Registers a preprocessed streaming request. Callers should run
    /// `preprocess(...)` under `engine.read()` first, then call this under
    /// `engine.write()` so the write lock is held only for request admission.
    pub fn generate_stream(
        &mut self,
        preprocessed: PreprocessedRequest,
        images: Option<ImageData>,
        logger: &Option<Arc<ChatCompletionLogger>>,
    ) -> Result<(usize, usize, Option<String>, mpsc::Receiver<StreamItem>)> {
        if let Some(ref l) = logger {
            l.log_prompt(&preprocessed.prompt);
        }
        match self.add_request_pretokenized(
            &preprocessed.params,
            &preprocessed.prompt,
            preprocessed.token_ids,
            RequestType::Stream,
            &images,
            preprocessed.image_idx,
        ) {
            Ok((seq_id, prompt_length, rx)) => {
                let prefilled_reasoning_end = self.get_prefilled_reasoning_end_marker(seq_id);
                Ok((seq_id, prompt_length, prefilled_reasoning_end, rx))
            }
            Err(e) => {
                candle_core::bail!("{:?}", e)
            }
        }
    }

    /// Transfer the decoder before releasing the admission lock. No engine
    /// step can race this handoff, including for prompt replay and final IDs.
    pub(crate) fn generate_api_stream(
        &mut self,
        preprocessed: PreprocessedRequest,
        images: Option<ImageData>,
        logger: &Option<Arc<ChatCompletionLogger>>,
    ) -> Result<(
        usize,
        usize,
        Option<String>,
        crate::server::streaming::ApiStream,
    )> {
        let (seq, len, end, rx) = self.generate_stream(preprocessed, images, logger)?;
        let decoder = self
            .stream_decoders
            .remove(&seq)
            .ok_or_else(|| candle_core::Error::msg("Missing request decoder at admission"))?;
        let stream =
            crate::server::streaming::ApiStream::new(rx, self.stream_tokenizer.clone(), decoder);
        Ok((seq, len, end, stream))
    }

    pub fn get_usage_stats(&self, session_id: Option<String>) -> Result<UsageResponse> {
        let max_model_len = self
            .econfig
            .max_model_len
            .ok_or_else(|| candle_core::Error::msg("max_model_len not set!"))?;
        let total_kv_cache_tokens = self.scheduler.get_total_kv_tokens();
        let (swap_used, total_swap_memory) = self.scheduler.get_cpu_swap_usage();

        // The chat UI polls saved sessions even after clear_finished() or a restart.
        // Global cache counters remain valid without a resident sequence.
        let sequence = session_id
            .as_deref()
            .filter(|id| !id.trim().is_empty())
            .and_then(|id| self.scheduler.sequence_for_session(id));
        let (token_used, session_status) = session_usage(sequence);

        Ok(UsageResponse {
            token_used,
            max_model_len,
            used_kvcache_tokens: total_kv_cache_tokens - self.scheduler.get_available_kv_tokens(),
            total_kv_cache_tokens,
            swap_used,
            total_swap_memory,
            session_status,
        })
    }

    pub fn embed(
        &mut self,
        inputs: &[String],
        strategy: EmbeddingStrategy,
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        let mut outputs = Vec::new();
        let mut prompt_tokens = 0;

        for input in inputs {
            let tokens = self
                .tokenizer
                .encode_fast(input.as_str(), true)
                .map_err(candle_core::Error::wrap)?;
            let token_ids: Vec<u32> = tokens.get_ids().to_vec();
            if token_ids.is_empty() {
                candle_core::bail!("Embedding input cannot be empty");
            }

            if let Some(max_model_len) = self.econfig.max_model_len {
                if token_ids.len() > max_model_len - 1 {
                    candle_core::bail!(
                        "Embedding input length {} exceeds max_model_len {}",
                        token_ids.len(),
                        max_model_len
                    );
                }
            }

            let mut seq = Sequence::new(
                token_ids.clone(),
                self.econfig.block_size,
                SamplingParams::default(),
                &None,
                -1,
            );
            let required_blocks = self.scheduler.block_manager.required_blocks(&seq);
            let available_blocks = self.scheduler.block_manager.get_num_free_blocks();
            if required_blocks > available_blocks {
                let available_tokens = available_blocks * self.econfig.block_size;
                let required_tokens = required_blocks * self.econfig.block_size;
                candle_core::bail!(
                    "Remaining {} kvcache tokens, but embedding requires {} new tokens, please retry later",
                    available_tokens,
                    required_tokens
                );
            }
            self.scheduler.block_manager.allocate(&mut seq)?;

            let mut chunked_mean: Option<Vec<f32>> = None;
            let mut last_vec: Option<Vec<f32>> = None;
            let mut processed_tokens = 0usize;
            let chunk_size = self.econfig.effective_prefill_chunk_size();

            while seq.num_cached_tokens < seq.len() {
                let remaining = seq.len() - seq.num_cached_tokens;
                let chunk_tokens = std::cmp::min(chunk_size, remaining);
                let embedding_result = match &mut *self.runners.write() {
                    RunnerType::Thread(model_runner) => model_runner.embed(&[&seq], &strategy),
                    RunnerType::Process(ref mut runner_streams) => {
                        let request = MessageType::RunEmbed((vec![seq.clone()], strategy.clone()));
                        let cloned_streams: Vec<LocalStream> = runner_streams
                            .iter_mut()
                            .map(|s| s.try_clone().expect("clone failed"))
                            .collect();

                        let all_outputs: Result<Vec<Vec<Vec<f32>>>> = cloned_streams
                            .into_par_iter()
                            .map(|mut stream| {
                                let msg = request.clone();
                                send_local(&mut vec![stream.try_clone()?], &msg)?;
                                let response = receive_local(&mut stream)?;

                                match response {
                                    MessageType::RunResponseEmbed(output_embed) => {
                                        if output_embed.len() == 0 {
                                            candle_core::bail!("Runner step error, no response!")
                                        } else {
                                            Ok(output_embed)
                                        }
                                    }
                                    other => {
                                        candle_core::bail!("Unexpected response type: {:?}", other)
                                    }
                                }
                            })
                            .collect();
                        let all_outputs = all_outputs.map_err(candle_core::Error::wrap)?;
                        if let Some(output_embed) = all_outputs.first() {
                            Ok(output_embed.clone())
                        } else {
                            candle_core::bail!(
                                "No output embedding states received from model runners"
                            );
                        }
                    }
                    RunnerType::MultiNodeMaster {
                        local_streams: ref mut runner_streams,
                        ref mut remote_streams,
                    } => {
                        let request = MessageType::RunEmbed((vec![seq.clone()], strategy.clone()));
                        let serialized =
                            rmp_serde::to_vec(&request).expect("MsgPack serialization failed");

                        for tcp_stream in remote_streams.iter_mut() {
                            crate::utils::multi_node::send_tcp(tcp_stream, &serialized)?;
                        }

                        let cloned_streams: Vec<LocalStream> = runner_streams
                            .iter_mut()
                            .map(|s| s.try_clone().expect("clone failed"))
                            .collect();

                        let all_outputs: Result<Vec<Vec<Vec<f32>>>> = cloned_streams
                            .into_par_iter()
                            .map(|mut stream| {
                                let msg = request.clone();
                                send_local(&mut vec![stream.try_clone()?], &msg)?;
                                let response = receive_local(&mut stream)?;

                                match response {
                                    MessageType::RunResponseEmbed(output_embed) => {
                                        if output_embed.is_empty() {
                                            candle_core::bail!("Runner step error, no response!")
                                        } else {
                                            Ok(output_embed)
                                        }
                                    }
                                    other => {
                                        candle_core::bail!("Unexpected response type: {:?}", other)
                                    }
                                }
                            })
                            .collect();
                        let all_outputs = all_outputs.map_err(candle_core::Error::wrap);

                        for tcp_stream in remote_streams.iter_mut() {
                            let data = crate::utils::multi_node::recv_tcp(tcp_stream)?;
                            let response: MessageType = rmp_serde::from_slice::<MessageType>(&data)
                                .expect("Failed to deserialize remote worker response");
                            match response {
                                MessageType::RunResponseEmbed(output_embed) => {
                                    if output_embed.is_empty() {
                                        candle_core::bail!(
                                            "Remote worker returned empty embedding response"
                                        );
                                    }
                                }
                                MessageType::Error(err) => {
                                    candle_core::bail!("Remote worker embedding failed: {}", err);
                                }
                                other => {
                                    candle_core::bail!(
                                        "Unexpected remote embedding response: {:?}",
                                        other
                                    );
                                }
                            }
                        }

                        if let Some(output_embed) = all_outputs?.first() {
                            Ok(output_embed.clone())
                        } else {
                            candle_core::bail!(
                                "No output embedding states received from model runners"
                            );
                        }
                    }
                };
                let embedding_vecs = match embedding_result {
                    Ok(v) => v,
                    Err(e) => {
                        self.scheduler.block_manager.deallocate(&seq);
                        return Err(e);
                    }
                };
                if let Some(vec) = embedding_vecs.into_iter().next() {
                    match strategy {
                        EmbeddingStrategy::Mean => {
                            if chunked_mean.is_none() {
                                chunked_mean = Some(vec![0.0; vec.len()]);
                            }
                            if let Some(sum) = chunked_mean.as_mut() {
                                for (dst, val) in sum.iter_mut().zip(vec.iter()) {
                                    *dst += val * chunk_tokens as f32;
                                }
                            }
                        }
                        EmbeddingStrategy::Last => {
                            last_vec = Some(vec);
                        }
                    }
                }

                seq.num_cached_tokens += chunk_tokens;
                processed_tokens += chunk_tokens;
                if seq.len() > chunk_size {
                    if chunk_tokens < chunk_size {
                        crate::log_info!(
                            "Embedding chunk prefilled finished {}/{} (Seq {})",
                            seq.num_cached_tokens,
                            seq.len(),
                            seq.id
                        );
                    } else {
                        crate::log_info!(
                            "Embedding chunk prefilled {}/{} (Seq {})",
                            seq.num_cached_tokens,
                            seq.len(),
                            seq.id
                        );
                    }
                }
            }

            self.scheduler.block_manager.deallocate(&seq);
            prompt_tokens += seq.len();

            let final_vec = match strategy {
                EmbeddingStrategy::Mean => {
                    let mut sum = chunked_mean.unwrap_or_default();
                    if processed_tokens > 0 {
                        for v in sum.iter_mut() {
                            *v /= processed_tokens as f32;
                        }
                    }
                    sum
                }
                EmbeddingStrategy::Last => last_vec.unwrap_or_default(),
            };
            outputs.push(final_vec);
        }

        Ok((outputs, prompt_tokens))
    }

    /// Wait for the scheduler to release its runner references before CLI exit.
    /// Otherwise the CUDA driver can shut down during tensor destruction.
    pub async fn shutdown(engine: &Arc<RwLock<Self>>) -> Result<()> {
        let worker = {
            let mut guard = engine.write();
            guard.stop_flag.store(true, Ordering::Release);
            guard.work_ready.notify_one();
            guard.worker.take()
        };
        if let Some(worker) = worker {
            worker.await.map_err(candle_core::Error::wrap)?;
        }
        Ok(())
    }

    pub fn start_engine(engine: Arc<RwLock<Self>>) {
        let owner = engine.clone();
        let worker = GLOBAL_RT.spawn(async move {
            let weak_engine = Arc::downgrade(&engine);
            let mut engine = engine;
let (is_pd_server, runners, mtp_enabled, dflash_enabled, lora_enabled, work_ready, static_prefill_chunk) = {
                let guard = engine.read();
                let has_mtp = crate::speculative::uses_builtin_mtp(&guard.econfig);
                let has_dflash = crate::speculative::uses_dflash(&guard.econfig);
                (
                    guard.is_pd_mode() && guard.is_pd_server(),
                    guard.runners.clone(),
                    has_mtp,
                    has_dflash,
                    guard.econfig.lora.enabled(),
                    guard.work_ready.clone(),
                    guard.econfig.effective_prefill_chunk_size(),
                )
            };
            loop {
                let idle = {
                    let guard = engine.read();
                    if guard.stop_flag.load(Ordering::Acquire) {
                        break;
                    }
                    guard.is_idle() && !is_pd_server
                };

                if idle {
                    // Waiting must not keep an unused model resident. Notify
                    // retains a permit if admission races the idle check.
                    drop(engine);
                    work_ready.notified().await;
                    let Some(active) = weak_engine.upgrade() else {
                        break;
                    };
                    engine = active;
                    continue;
                }

                let mut task_processed = 0;

                // Phase 0: Answer any pending live-probe requests.
                {
                    let mut guard = engine.write();
                    guard.drain_master_bridge();
                }

                // Phase 1: Schedule (engine lock held briefly)
                let (prep, telemetry) = {
                    let mut guard = engine.write();
                    let prep = match guard.prepare_inputs() {
                        Ok(p) => p,
                        Err(e) => {
                            crate::log_error!("[Engine Loop] Prepare error: {:?}", e);
                            guard.cancel_all_with_reason(Some(e.to_string()));
                            None
                        }
                    };
                    (prep, guard.telemetry.clone())
                };
                // Engine lock released -- server can accept new requests during forward pass

                if let Some((scheduled_ids, inputs)) = prep {
                    let is_prefill = matches!(inputs, ForwardInputs::Prefill(_));
                    let prefill_trace = match &inputs {
                        ForwardInputs::Prefill(rows) => {
                            let ids = rows.iter().map(|s| s.id).collect::<Vec<_>>();
                            crate::log_info!(
                                "Dispatching prefill for {} sequence(s) {:?}",
                                rows.len(),
                                ids
                            );
                            Some((ids, Instant::now(), rows.clone()))
                        }
                        _ => None,
                    };
                    let forward = || -> Result<Vec<Vec<u32>>> {
                        match inputs {
                            ForwardInputs::Decode(rows)
                                if dflash_enabled
                                    && rows.len() == 1
                                    && rows[0].sampling_params.lora_adapters.is_empty() =>
                            {
                                Self::run_forward_dflash(&runners, rows)
                            }
                            ForwardInputs::Decode(rows)
                                if mtp_enabled
                                    && rows.len() == 1
                                    && rows[0].sampling_params.lora_adapters.is_empty() =>
                            {
                                Self::run_forward_mtp(&runners, rows, telemetry.as_ref())
                            }
                            inputs => {
                                Self::run_inputs(&runners, inputs, lora_enabled, telemetry.as_ref())
                                    .map(|ids| ids.into_iter().map(|t| vec![t]).collect())
                            }
                        }
                    };
                    // Tokio workers can outlive the server. Release temporary
                    // Metal encoders and command buffers after each step.
                    #[cfg(feature = "metal")]
                    let forward_result = metal::objc::rc::autoreleasepool(forward);
                    #[cfg(not(feature = "metal"))]
                    let forward_result = forward();
                    if let Some((seq_ids, started, owned_seqs)) = &prefill_trace {
                        let elapsed = started.elapsed().as_secs_f32();
                        // The per-seq stamped chunk (the QoS plan for this step);
                        // the static fallback when QoS is off (the no stamp).
                        let total_tokens: usize = owned_seqs
                            .iter()
                            .map(|s| {
                                s.prefill_chunk_tokens(
                                    s.active_prefill_chunk
                                        .unwrap_or(static_prefill_chunk),
                                )
                            })
                            .sum();
                        let tok_s = if elapsed > 0.0 { total_tokens as f32 / elapsed } else { 0.0 };
                        crate::log_info!(
                            "Prefill: {:?} {} tokens in {:.3}s ({:.0} tok/s)",
                            seq_ids, total_tokens, elapsed, tok_s
                        );
                    }

                    match forward_result {
                        Ok(multi_output_ids) => {
                            let mut guard = engine.write();
                            match guard.finish_step(scheduled_ids, is_prefill, multi_output_ids) {
                                Ok(n) => task_processed = n,
                                Err(e) => {
                                    crate::log_error!("[Engine Loop] Finish error: {:?}", e);
                                    guard.cancel_all_with_reason(Some(e.to_string()));
                                }
                            }
                        }
                        Err(e) => {
                            crate::log_error!("[Engine Loop] Forward error: {:?}", e);
                            let mut guard = engine.write();
                            guard.cancel_all_with_reason(Some(e.to_string()));
                        }
                    }
                } else {
                    let mut guard = engine.write();
                    guard.check_canceled(None);
                }

                if task_processed == 0 {
                    tokio::time::sleep(tokio::time::Duration::from_millis(if is_pd_server {
                        PD_PREFILL_STATUS_CHECK_COOLING_PERIOD as u64
                    } else {
                        1
                    }))
                    .await;
                }
                tokio::task::yield_now().await;
            }
        });
        owner.write().worker = Some(worker);
    }

    pub fn get_model_info(&self) -> (bool, String, Option<usize>) {
        (
            self.has_vision,
            self.model_name.clone(),
            self.econfig.max_model_len,
        )
    }

    /// Get a clone of the chat template for external use (e.g., tokenization without generation)
    pub fn get_chat_template(&self) -> ChatTemplate {
        self.template.clone()
    }

    /// Get a clone of the default chat template for grammar generation
    pub fn get_default_chat_template(&self) -> String {
        self.default_chat_template.clone()
    }

    /// Resolve the QoS profile path from `--qos-profile`:
    /// - flag absent (`None`): no persistence — the profile is re-measured at
    ///   every boot (returns `None`), calibration is skipped.
    /// - flag without a value (`Some("")`): the default filename
    ///   `xinfer_qos_profile.json` in the model directory.
    /// - flag with a value: a directory receives `xinfer_qos_profile.json`; a
    ///   file path is used as-is.
    fn resolve_qos_profile_path(econfig: &EngineConfig, model_dir: &std::path::Path) -> Option<std::path::PathBuf> {
        let persist = econfig.qos_profile_persist.as_deref()?;
        const DEFAULT_FILENAME: &str = "xinfer_qos_profile.json";
        if persist.is_empty() {
            return Some(model_dir.join(DEFAULT_FILENAME));
        }
        let pb = std::path::Path::new(persist);
        Some(if pb.is_dir() || persist.ends_with('/') || persist.ends_with(std::path::MAIN_SEPARATOR) {
            pb.join(DEFAULT_FILENAME)
        } else {
            pb.to_path_buf()
        })
    }

    /// Run the QoS calibration: measure prefill throughput at various chunk sizes
    /// + solo/batch decode throughput. Takes ~30 seconds. The results are stored
    /// in the QosController's profile and saved to disk (the `profile_path`).
    ///
    /// Per MuxWise §3.3: "a solo-run predictor + a contention guard derived from
    /// one-time offline profiling." The solo-run measures the GPU's peak prefill
    /// throughput (the optimal chunk) and its decode throughput (the SLO baseline).
    ///
    /// The synthetic prompts use SEQUENTIAL vocabulary tokens (0, 1, 2, ..., N-1)
    /// to avoid prefix cache hits and attention shortcuts.
    pub fn calibrate_qos(
        &mut self,
        profile_path: Option<&std::path::Path>,
        hw: &HardwareFingerprint,
        model: &ModelFingerprint,
    ) -> Result<()> {
        use std::time::Instant;

        let policy = self.scheduler.policy();
        if !policy.active() {
            crate::log_info!("[qos] calibration skipped (controller inactive)");
            return Ok(());
        }

        crate::log_info!("[qos] starting calibration (~30s)...");
        let t0 = Instant::now();

        // The calibration is CONSTRAINED to the memory the boot process already
        // planned — it probes within that envelope, never past it, so no probe
        // can OOM (a probe past the boot workspace plan is the failure class).
        // The boot-reported inputs: the KV pool (bytes), the pool in tokens, and
        // the per-token size their ratio gives. The transient workspace was
        // planned for the STATIC prefill chunk, so no probe uses a larger chunk.
        let bytes_per_token = self
            .econfig
            .kvcache_memory_bytes
            .max(1)
            / self.econfig.max_kv_cache_tokens.max(1);
        let available_pool = self.econfig.kvcache_memory_bytes;
        // The probe uses the FULL pool capacity (no arbitrary halving). The workspace
        // reserve is separate; the KV pool IS the KV budget.
        let max_probe_ctx = available_pool / bytes_per_token.max(1);
        // Probe chunk fractions of the SET (or DEFAULT) chunk: 1/4, 1/2, 1×, 2×, 4×, 8×.
        // The calibration CHECKS if there is enough KV for larger chunk probes.
        // It emits the maths if there isn't. It probes the default chunk_size * 2 and * 4
        // IF MEMORY allows. The proactive guard excludes only the chunks that would OOM,
        // not the chunks that would be faster.
        let static_chunk = self.econfig.effective_prefill_chunk_size();
        let all_candidates: Vec<usize> = vec![
            static_chunk / 4, static_chunk / 2, static_chunk,
            static_chunk * 2, static_chunk * 4, static_chunk * 8,
        ];
        let mut chunk_candidates: Vec<usize> = Vec::new();
        for &c in &all_candidates {
            let needed_blocks = c.div_ceil(self.econfig.block_size);
            let free_blocks = self.scheduler.block_manager.get_num_free_blocks();
            if free_blocks >= needed_blocks {
                chunk_candidates.push(c);
            } else {
                crate::log_warn!(
                    "[qos] calibration: chunk {c} EXCLUDED: need {needed_blocks} blocks, have {free_blocks} free (shortfall: {})",
                    needed_blocks.saturating_sub(free_blocks)
                );
            }
        }
        let max_model_len = self.econfig.max_model_len.unwrap_or(32768);
        // Context classes: the REAL workload shapes the operator cares about.
        // Not hardcoded [16384, 65536]. Filter by max_model_len and pool capacity.
        let ctx_classes: Vec<usize> = [16384usize, 65536]
            .iter()
            .copied()
            .filter(|&l| l <= max_model_len && l <= max_probe_ctx)
            .collect();
        let decode_steps = 1;
        crate::log_info!(
            "[qos] calibration envelope (boot-reported): pool={} MiB, {} B/token, max_probe_ctx={}, chunk candidates {:?} (memory-checked, not default-filtered), ctx classes {:?} concurrent ≤ 2",
            available_pool / (1024 * 1024),
            bytes_per_token,
            max_probe_ctx,
            chunk_candidates,
            ctx_classes
        );

        /// One scratch sequence of `len` tokens (a distinct token stream per
        /// `id` — the no prefix-cache hits between concurrent probes).
        fn scratch(len: usize, id: usize, block_size: usize, steps: usize) -> Sequence {
            let token_ids: Vec<u32> = (0..len as u32).map(|t| t + id as u32 * len as u32).collect();
            let mut seq = Sequence::new(token_ids, block_size, SamplingParams::new_with_max_tokens(steps), &None, 0);
            seq.id = id;
            seq
        }

        // ---- 1. Prefill KPI: the FULL prefill at the real context class, measured
        // end-to-end. One dispatch, no chunking, no sweep. The scratch holds the
        // class's full KV (the request-time condition). prefill_by_ctx[L] = (L,
        // the static chunk, the end-to-end rate).
        let mut prefill_by_ctx: Vec<(usize, usize, f64)> = Vec::new();
        for &ctx in &ctx_classes {
            let mut seq = scratch(ctx, 0, self.econfig.block_size, 1);
            self.scheduler.block_manager.allocate(&mut seq)?;
            let seqs = std::slice::from_ref(&seq);
            let t = Instant::now();
            match Self::run_forward(&self.runners, seqs, true) {
                Ok(_) => {
                    let elapsed = t.elapsed().as_secs_f64().max(0.001);
                    let tps = ctx as f64 / elapsed;
                    crate::log_info!("[qos] calibration: prefill ctx={ctx} → {tps:.0} tok/s (end-to-end {elapsed:.1}s)");
                    prefill_by_ctx.push((ctx, static_chunk, tps));
                }
                Err(e) => {
                    crate::log_info!("[qos] calibration: prefill (ctx={ctx}) not serviceable ({e}); excluded");
                }
            }
            self.scheduler.block_manager.deallocate(&seq);
            self.notify_runner_finished(0)?;
        }
        if prefill_by_ctx.is_empty() {
            crate::log_warn!("[qos] calibration: no prefill shape serviceable; running uncalibrated");
            self.save_qos_profile(profile_path, hw, model);
            return Ok(());
        }

        // ---- 2. Concurrent prefill KPI: the largest n×chunk step total the
        // boot envelope serves (the shared-step admission budget). n=2 is the
        // boot-safe concurrent width (4-wide exceeds the planned workspace);
        // probe the largest chunk first, descend until one fits.
        let mut max_concurrent_prefill = 0usize;
        let mut max_concurrent_seqs = 0usize;
        for &chunk in chunk_candidates.iter().rev() {
            let width = self.econfig.max_num_seqs;
            let mut seqs: Vec<Sequence> = (0..width)
                .map(|i| scratch(16384, i + 1, self.econfig.block_size, 1))
                .collect();
            for s in seqs.iter_mut() {
                self.scheduler.block_manager.allocate(s)?;
            }
            let mut ok = Self::run_forward(&self.runners, &seqs, true).is_ok();
            if ok {
                for s in seqs.iter_mut() {
                    s.active_prefill_chunk = Some(chunk);
                }
                ok = Self::run_forward(&self.runners, &seqs, true).is_ok();
            }
            for s in &seqs {
                self.scheduler.block_manager.deallocate(s);
                self.notify_runner_finished(s.id)?;
            }
            if ok {
                max_concurrent_prefill = width * chunk;
                max_concurrent_seqs = width;
                crate::log_info!(
                    "[qos] calibration: concurrent prefill {width}×{chunk} = {} tok/step serviceable",
                    max_concurrent_prefill
                );
                break; // the largest chunk that fits at the safe width
            } else {
                crate::log_info!("[qos] calibration: concurrent prefill {width}×{chunk} not serviceable; descending");
            }
        }

        // ---- 3. Decode KPI: solo + batch rates at the real context classes,
        // measured end-to-end. One dispatch per step, no repetition, no sweep.
        let mut decode_solo_by_ctx: Vec<(usize, f64)> = Vec::new();
        let skip_decode = self.is_pd_server();
        for &ctx in &ctx_classes {
            if skip_decode { break; }
            let mut seq = scratch(ctx, 10, self.econfig.block_size, decode_steps);
            self.scheduler.block_manager.allocate(&mut seq)?;
            let seqs = vec![seq];
            let t = Instant::now();
            let mut ok = true;
            if Self::run_forward(&self.runners, &seqs, true).is_err() { ok = false; }
            if ok {
                for _ in 0..decode_steps {
                    if Self::run_forward(&self.runners, &seqs, false).is_err() { break; }
                }
            }
            let elapsed = t.elapsed().as_secs_f64().max(0.001);
            self.scheduler.block_manager.deallocate(&seqs[0]);
            self.notify_runner_finished(10)?;
            if ok {
                let tps = decode_steps as f64 / elapsed;
                crate::log_info!("[qos] calibration: decode_solo ctx={ctx} = {tps:.0} tok/s (end-to-end {elapsed:.1}s)");
                decode_solo_by_ctx.push((ctx, tps));
            } else {
                crate::log_info!("[qos] calibration: decode_solo ctx={ctx} not serviceable; excluded");
            }
        }
        let mut decode_batch_by_n: Vec<(usize, f64)> = Vec::new();
        if max_concurrent_seqs >= 2 {
            // The batch decode probe runs at the measured safe width (n ≤
            // max_concurrent_seqs) and a minimal context (1024): its KPI is
            // informational (the /metrics batch-scaling curve — the SLO comes
            // from decode_solo), and the minimal context keeps both the batch
            // prefill and the decode graph replay inside the boot-planned pool.
            let ctx = 1024usize;
            let mut seqs: Vec<Sequence> = (0..max_concurrent_seqs)
                .map(|i| scratch(ctx, 20 + i, self.econfig.block_size, decode_steps))
                .collect();
            for s in seqs.iter_mut() {
                self.scheduler.block_manager.allocate(s)?;
            }
            let mut tps = 0.0;
            if Self::run_forward(&self.runners, &seqs, true).is_ok() {
                let t = Instant::now();
                for _ in 0..decode_steps {
                    if Self::run_forward(&self.runners, &seqs, false).is_err() {
                        break;
                    }
                }
                tps = (decode_steps * max_concurrent_seqs) as f64 / t.elapsed().as_secs_f64().max(0.001);
            }
            for s in &seqs {
                self.scheduler.block_manager.deallocate(s);
                self.notify_runner_finished(s.id)?;
            }
            if tps > 0.0 {
                crate::log_info!("[qos] calibration: decode_batch n={max_concurrent_seqs} = {:.0} tok/s", tps);
                decode_batch_by_n.push((max_concurrent_seqs, tps));
            } else {
                crate::log_info!("[qos] calibration: decode_batch n={max_concurrent_seqs} not serviceable; excluded");
            }
        }
        if decode_solo_by_ctx.is_empty() {
            crate::log_warn!("[qos] calibration: no decode shape serviceable; running uncalibrated");
            self.save_qos_profile(profile_path, hw, model);
            return Ok(());
        }

        // Feed the measured KPI tables into the controller (the selection + the
        // SLO derivation live with the profile).
        self.scheduler
            .policy_mut()
            .calibrate(
                &prefill_by_ctx,
                max_concurrent_prefill,
                max_concurrent_seqs,
                &decode_solo_by_ctx,
                &decode_batch_by_n,
                skip_decode || decode_solo_by_ctx.is_empty(),
            );

        // Persist the profile (the hardware + model fingerprinted file). A zero
        // hash means the fingerprint is unavailable: never clobber a good file.
        // The full calibrated state: what was measured, what was selected, and
        // the fingerprint the selection is bound to.
        let p = self.scheduler.policy().profile();
        crate::log_info!(
            "[qos] calibration complete in {:.1}s: prefill_by_ctx={:?} max_concurrent_prefill={} max_concurrent_seqs={} decode_solo_by_ctx={:?} decode_batch_by_n={:?} SLO={:.1}ms hw=0x{:016x} model={} layers={}",
            t0.elapsed().as_secs_f64(),
            p.prefill_by_ctx,
            p.max_concurrent_prefill,
            p.max_concurrent_seqs,
            p.decode_solo_by_ctx,
            p.decode_batch_by_n,
            p.itl_slo_ms(),
            hw.hash,
            model.model_family,
            model.num_layers
        );
        if let Some(path) = profile_path {
            self.save_qos_profile(Some(path), hw, model);
        }
        Ok(())
    }

    /// Persist the current QoS profile to disk. Extracted so every calibration
    /// exit point (prefill-only, decode-empty, full) can reach the save path.
    fn save_qos_profile(
        &mut self,
        profile_path: Option<&std::path::Path>,
        hw: &HardwareFingerprint,
        model: &ModelFingerprint,
    ) {
        let Some(path) = profile_path else { return };
        if hw.hash == 0 {
            crate::log_warn!("[qos] profile not saved (the hardware fingerprint is unavailable)");
        } else {
            match self.scheduler.policy_mut().save_profile(path, hw, model) {
                Ok(()) => crate::log_info!(
                    "[qos] profile saved to {} (hw=0x{:016x})",
                    path.display(),
                    hw.hash
                ),
                Err(e) => crate::log_warn!("[qos] profile save to {} failed: {e}", path.display()),
            }
        }
    }
}

fn session_usage(sequence: Option<&Sequence>) -> (usize, String) {
    let Some(seq) = sequence else {
        return (0, "Idle".to_string());
    };
    let status = match seq.status {
        SequenceStatus::FinishSwapped => SequenceStatus::Swapped,
        status => status,
    };
    (seq.len(), status.to_string())
}

/// Spawn one probe-listener thread per rank (the prefiller live-signal bridge).
fn spawn_probe_listeners(
    seed: &str,
    num_ranks: usize,
    queue: Arc<std::sync::Mutex<VecDeque<MasterBridgeRequest>>>,
) {
    for rank in 0..num_ranks {
        let seed = seed.to_string();
        let queue = queue.clone();
        std::thread::Builder::new()
            .name(format!("probe-listener-{seed}-{rank}"))
            .spawn(move || run_probe_listener(&seed, rank, queue))
            .expect("failed to spawn the probe listener");
    }
}

/// The per-rank probe listener: bind the probe socket, accept the runner connection,
/// and serve probe requests by forwarding them to the main loop over the shared queue.
fn run_probe_listener(
    seed: &str,
    rank: usize,
    queue: Arc<std::sync::Mutex<VecDeque<MasterBridgeRequest>>>,
) {
    use interprocess::local_socket::traits::Listener;
    use interprocess::local_socket::{GenericNamespaced, ListenerOptions};
    let sock_name = format!("{seed}@xinfer-probe-{rank}");
    let ns = match sock_name.to_ns_name::<GenericNamespaced>() {
        Ok(ns) => ns,
        Err(e) => {
            crate::log_error!("probe listener rank {rank}: invalid socket name: {e}");
            return;
        }
    };
    let listener = match ListenerOptions::new().name(ns).create_sync() {
        Ok(l) => l,
        Err(e) => {
            crate::log_error!("probe listener rank {rank}: bind failed: {e}");
            return;
        }
    };
    crate::log_info!("probe listener rank {rank} bound on the probe socket");
    loop {
        let stream = match listener.accept() {
            Ok(s) => s,
            Err(e) => {
                crate::log_error!("probe listener rank {rank}: accept failed: {e}");
                return;
            }
        };
        serve_probe_stream(rank, stream, &queue);
    }
}

/// Serve one master-bridge connection: read a request (the probe or the
/// east-west index query), forward it to the main loop, block on the reply,
/// and write the response.
fn serve_probe_stream(
    rank: usize,
    mut stream: interprocess::local_socket::Stream,
    queue: &Arc<std::sync::Mutex<VecDeque<MasterBridgeRequest>>>,
) {
    loop {
        // The request kind (the response writer needs the carried id).
        enum Kind { Probe(u64), Ship(u64) }
        let (mut req, kind) = match crate::runner::receive_formal(&mut stream) {
            Ok(MessageType::ProbeAnswerRequest { probe_id, prefix_tokens }) => {
                let (tx, _) = std::sync::mpsc::channel();
                (
                    MasterBridgeRequest::Probe { prefix_tokens, reply: tx },
                    Kind::Probe(probe_id),
                )
            }
            Ok(MessageType::ShipPrefixRequest { seq_id, prefix_tokens }) => {
                let (tx, _) = std::sync::mpsc::channel();
                (
                    MasterBridgeRequest::ShipPrefix { seq_id, prefix_tokens, reply: tx },
                    Kind::Ship(seq_id),
                )
            }
            Ok(other) => {
                crate::log_error!("probe listener rank {rank}: unexpected message {other:?}");
                return;
            }
            Err(e) => {
                crate::log_info!("probe listener rank {rank}: connection closed ({e})");
                return;
            }
        };
        // The real reply pair (the `reply` field above is a throwaway sender).
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        match &mut req {
            MasterBridgeRequest::Probe { reply, .. } => *reply = reply_tx,
            MasterBridgeRequest::ShipPrefix { reply, .. } => *reply = reply_tx,
        }
        queue.lock().expect("probe queue poisoned").push_back(req);
        let reply = match reply_rx.recv() {
            Ok(r) => r,
            Err(_) => BridgeReply::Answer(ProbeAnswer::default()),
        };
        let resp = match (reply, kind) {
            (BridgeReply::Answer(answer), Kind::Probe(probe_id)) => {
                MessageType::ProbeAnswerResp { probe_id, answer }
            }
            (BridgeReply::Ship(res), Kind::Ship(seq_id)) => MessageType::ShipPrefixResp {
                seq_id,
                ok: res.ok,
                cached_blocks: res.cached_blocks,
                prefix_len: res.prefix_len,
            },
            // The main loop answers the matching kind (the reply is per-request).
            _ => continue,
        };
        if crate::runner::send_formal(&mut stream, &resp).is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::LLMEngine;
    use crate::utils::guidance::GuidanceTokens;

    #[test]
    fn session_usage_tracks_resident_tokens_and_returns_to_idle() {
        use super::{session_usage, SamplingParams, Sequence, SequenceStatus};

        let mut seq = Sequence::new(vec![1, 2, 3], 64, SamplingParams::default(), &None, -1);
        assert_eq!(session_usage(Some(&seq)), (3, "Waiting".into()));
        seq.status = SequenceStatus::Running;
        seq.append_token(4);
        assert_eq!(session_usage(Some(&seq)), (4, "Running".into()));
        seq.status = SequenceStatus::FinishSwapped;
        assert_eq!(session_usage(Some(&seq)), (4, "Swapped".into()));
        assert_eq!(session_usage(None), (0, "Idle".into()));
    }

    #[test]
    fn high_output_ceiling_does_not_increase_initial_cache_eviction() {
        use super::{initial_decode_blocks, REQUEST_ADMISSION_DECODE_BUDGET_TOKENS as budget};
        assert_eq!(initial_decode_blocks(32, 32, 1), 0);
        assert_eq!(initial_decode_blocks(31, 32, 2), 0);
        assert_eq!(initial_decode_blocks(32, 32, 2), 1);
        assert_eq!(
            initial_decode_blocks(32, 32, 8 * budget),
            budget.div_ceil(32)
        );
        assert_eq!(
            initial_decode_blocks(33, 32, 8 * budget),
            initial_decode_blocks(33, 32, budget)
        );
    }

    #[test]
    fn trim_prompt_replay_prefix_accepts_single_reasoning_token() {
        let guidance_tokens = GuidanceTokens {
            bos_token_ids: Vec::new(),
            eos_token_ids: Vec::new(),
            reasoning_start_ids: vec![42, 99],
            reasoning_end_ids: vec![100],
            tool_call_start_ids: Vec::new(),
            tool_call_end_ids: Vec::new(),
            add_bos_token: false,
        };

        assert_eq!(
            LLMEngine::trim_prompt_replay_prefix(&[99], &guidance_tokens),
            Some(vec![99])
        );
    }

    #[test]
    fn trim_prompt_replay_prefix_accepts_multi_token_suffix_when_first_token_is_reasoning() {
        let guidance_tokens = GuidanceTokens {
            bos_token_ids: Vec::new(),
            eos_token_ids: Vec::new(),
            reasoning_start_ids: vec![42],
            reasoning_end_ids: vec![100],
            tool_call_start_ids: Vec::new(),
            tool_call_end_ids: Vec::new(),
            add_bos_token: false,
        };

        assert_eq!(
            LLMEngine::trim_prompt_replay_prefix(&[42, 7], &guidance_tokens),
            Some(vec![42, 7])
        );
    }

    #[test]
    fn trim_prompt_replay_prefix_trims_leading_non_reasoning_tokens() {
        let guidance_tokens = GuidanceTokens {
            bos_token_ids: Vec::new(),
            eos_token_ids: Vec::new(),
            reasoning_start_ids: vec![42],
            reasoning_end_ids: vec![100],
            tool_call_start_ids: Vec::new(),
            tool_call_end_ids: Vec::new(),
            add_bos_token: false,
        };

        assert_eq!(
            LLMEngine::trim_prompt_replay_prefix(&[7, 42, 8], &guidance_tokens),
            Some(vec![42, 8])
        );
    }

    #[test]
    fn trim_prompt_replay_prefix_rejects_suffix_without_reasoning_token() {
        let guidance_tokens = GuidanceTokens {
            bos_token_ids: Vec::new(),
            eos_token_ids: Vec::new(),
            reasoning_start_ids: vec![42],
            reasoning_end_ids: vec![100],
            tool_call_start_ids: Vec::new(),
            tool_call_end_ids: Vec::new(),
            add_bos_token: false,
        };

        assert_eq!(
            LLMEngine::trim_prompt_replay_prefix(&[7, 8], &guidance_tokens),
            None
        );
    }

    #[test]
    fn trim_prompt_replay_prefix_rejects_empty_suffix() {
        let guidance_tokens = GuidanceTokens {
            bos_token_ids: Vec::new(),
            eos_token_ids: Vec::new(),
            reasoning_start_ids: vec![42],
            reasoning_end_ids: vec![100],
            tool_call_start_ids: Vec::new(),
            tool_call_end_ids: Vec::new(),
            add_bos_token: false,
        };

        assert_eq!(
            LLMEngine::trim_prompt_replay_prefix(&[], &guidance_tokens),
            None
        );
    }
}
