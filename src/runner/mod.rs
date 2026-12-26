use crate::core::sequence::{DecodeSequence, Sequence};
use crate::models::layers::distributed::Id;
use crate::server::EmbeddingStrategy;
use crate::utils::config::{Config, EngineConfig, ModelType};
use crate::utils::downloader::ModelPaths;
#[cfg(feature = "nccl")]
use base64::{engine::general_purpose::STANDARD_NO_PAD, Engine as _};
use candle_core::DType;
use interprocess::local_socket::Stream as LocalStream;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct RunnerInitRequest {
    #[cfg(target_os = "linux")]
    pub ple_fds: Vec<std::os::fd::RawFd>,
    pub rank: usize,
    pub dev_id: usize,
    pub num_shards: usize,
    pub model_type: ModelType,
    pub config: Config,
    pub econfig: EngineConfig,
    pub model_pathes: ModelPaths,
    pub is_gguf: bool,
    pub dtype: SerializableDType,
    pub is_rope_i: bool,
    #[cfg(feature = "nccl")]
    pub nccl_id: NcclId,
}

#[derive(Debug, Clone)]
pub struct NcclId(pub Id);

#[cfg(feature = "nccl")]
impl Serialize for NcclId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        // Detect if JSON serializer
        if serializer.is_human_readable() {
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    self.0.internal().as_ptr() as *const u8,
                    self.0.internal().len(),
                )
            };
            let encoded = STANDARD_NO_PAD.encode(bytes);
            serializer.serialize_str(&encoded)
        } else {
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    self.0.internal().as_ptr() as *const u8,
                    self.0.internal().len(),
                )
            };
            serializer.serialize_bytes(bytes)
        }
    }
}

#[cfg(feature = "nccl")]
impl<'de> Deserialize<'de> for NcclId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        if deserializer.is_human_readable() {
            let s: &str = Deserialize::deserialize(deserializer)?;
            let bytes = STANDARD_NO_PAD
                .decode(s)
                .map_err(serde::de::Error::custom)?;
            if bytes.len() != 128 {
                return Err(serde::de::Error::custom(format!(
                    "Expected 128 bytes but got {}",
                    bytes.len()
                )));
            }
            let mut arr = [0i8; 128];
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), arr.as_mut_ptr() as *mut u8, 128);
            }
            #[cfg(not(target_arch = "aarch64"))]
            return Ok(NcclId(Id::uninit(arr)));
            #[cfg(target_arch = "aarch64")]
            {
                let arr_u8 = arr.map(|b| b as u8);
                return Ok(NcclId(Id::uninit(arr_u8)));
            }
        } else {
            struct Visitor;
            impl<'de> serde::de::Visitor<'de> for Visitor {
                type Value = NcclId;

                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    write!(f, "128-byte NCCL ID")
                }

                fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
                where
                    E: serde::de::Error,
                {
                    if v.len() != 128 {
                        return Err(E::custom(format!("Expected 128 bytes but got {}", v.len())));
                    }
                    let mut arr = [0i8; 128];
                    unsafe {
                        std::ptr::copy_nonoverlapping(v.as_ptr(), arr.as_mut_ptr() as *mut u8, 128);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    return Ok(NcclId(Id::uninit(arr)));
                    #[cfg(target_arch = "aarch64")]
                    {
                        let arr_u8 = arr.map(|b| b as u8);
                        return Ok(NcclId(Id::uninit(arr_u8)));
                    }
                }
            }

            deserializer.deserialize_bytes(Visitor)
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[repr(u8)]
pub enum SerializableDType {
    U8 = 0,
    U32 = 1,
    I64 = 2,
    BF16 = 3,
    F16 = 4,
    F32 = 5,
    F64 = 6,
    F8E8M0 = 7,
    F8E4M3 = 8,
}

impl From<DType> for SerializableDType {
    fn from(dt: DType) -> Self {
        match dt {
            DType::U8 => Self::U8,
            DType::U32 => Self::U32,
            DType::I64 => Self::I64,
            DType::BF16 => Self::BF16,
            DType::F16 => Self::F16,
            DType::F32 => Self::F32,
            DType::F64 => Self::F64,
            DType::F8E8M0 => Self::F8E8M0,
            DType::F8E4M3 => Self::F8E4M3,
        }
    }
}

impl From<SerializableDType> for DType {
    fn from(sdt: SerializableDType) -> Self {
        match sdt {
            SerializableDType::U8 => DType::U8,
            SerializableDType::U32 => DType::U32,
            SerializableDType::I64 => DType::I64,
            SerializableDType::BF16 => DType::BF16,
            SerializableDType::F16 => DType::F16,
            SerializableDType::F32 => DType::F32,
            SerializableDType::F64 => DType::F64,
            SerializableDType::F8E8M0 => DType::F8E8M0,
            SerializableDType::F8E4M3 => DType::F8E4M3,
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct InitAck {
    pub ok: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum MessageType {
    /// Sent by main process to initialize the runner.
    Init(RunnerInitRequest),

    /// Sent by runner in response to `Init` with initialization status.
    InitAck(bool),

    /// Sent by main to query the runner's GPU hardware identity (the QoS profile
    /// fingerprint). The runner owns the CUDA context, so it answers from its device.
    HwFingerprint,

    /// Sent by runner in response to `HwFingerprint`.
    HwFingerprintResp(crate::core::qos::HardwareFingerprint),

    LoadingProgress((usize, usize)),

    /// Sent by main process to request prefill on sequences.
    RunPrefill((Vec<Sequence>, bool)),

    /// Sent by main process to request inference on sequences.
    RunDecode((Vec<DecodeSequence>, bool)),

    /// Sent by main process to request MTP speculative decode on sequences.
    RunDecodeMTP(Vec<DecodeSequence>),

    /// Sent by runner in response to `Run` with generated token IDs.
    RunResponse(Vec<u32>),

    /// Sent by runner in response to `RunDecodeMTP` with multiple tokens per sequence.
    RunResponseMTP(Vec<Vec<u32>>),
    /// Sent by the main process to request external DFlash speculative decode.
    RunDecodeDFlash(Vec<DecodeSequence>),
    /// Sent by a runner in response to `RunDecodeDFlash`.
    RunResponseDFlash(Vec<Vec<u32>>),

    /// Sent by main process to request embedding on sequences.
    RunEmbed((Vec<Sequence>, EmbeddingStrategy)),

    /// Sent by runner in response to `Run` with generated embedding states
    RunResponseEmbed(Vec<Vec<f32>>),

    /// Sent by main process to notify the finished decoding sequences.
    FinishDecode(usize),

    // Hybrid mamba-prefix state management.
    CaptureMambaPrefixState((usize, u64, bool)),
    CaptureMambaPrefixStateResponse(bool),
    HasMambaPrefixState(u64),
    HasMambaPrefixStateResponse(bool),
    RemoveMambaPrefixState(u64),
    RemoveMambaPrefixStateResponse(bool),

    /// Optional: runner can send back an error message.
    Error(String),

    Heartbeat,

    // Prefill transfer to PD server
    TransferPrefill(Sequence),
    TransferPrefillResponse(bool),

    // Prefill transfer receive
    ReceivePrefill(usize),
    ReceivePrefillResponse((bool, Option<Sequence>)),

    // Client: Check PD prefill status
    CheckPrefillStatus(usize),
    CheckPrefillStatusResponse(bool),

    RunSpecDecode(Vec<Sequence>),
    RunDraftAndVerify((Vec<Sequence>, Vec<u32>)),

    RunSpecDecodeResponse(Vec<Vec<u32>>),

    KVCacheSwap((HashMap<usize, usize>, bool)),

    KVCacheSwapResponse(bool),

    // send kvcache to client (seq_id, first_token)
    KvCacheSend((Sequence, u32)),
    KvCacheSendResponse(bool),

    // receive kvcache from PD server
    KvCacheReceive(Sequence),
    KvCacheReceiveResponse((bool, u32, usize, usize)),

    // notify PD server to release kvcache
    KvCacheRelease(usize),
    KvCacheReleaseResponse(bool),

    // Server: Check if a prefilled seq need to release kvcache
    CheckKvCacheRelease(usize),
    CheckKvCacheReleaseResponse(bool),

    ClearBlocks(Vec<u32>),
    ClearBlocksResponse(bool),

    UsableMemoryLeft(EngineConfig),
    /// shutdown subprocesses
    Shutdown,
    // Preserve the base wire format and all existing msgpack (rmp-serde) discriminants.
    RunLoraPrefill(Vec<(Sequence, Vec<String>)>),
    RunLoraDecode(Vec<(DecodeSequence, Vec<String>)>),
    InitCachePlan(crate::utils::kvcache_allocator::KVCacheAllocation),
    CacheStatus(crate::core::CacheStatus),
    EngramProgress {
        rank: usize,
        load: crate::utils::progress::EngramLoad,
    },
}

impl MessageType {
    fn restore_lora(self) -> Self {
        match self {
            Self::RunLoraPrefill(rows) => Self::RunPrefill((
                rows.into_iter()
                    .map(|(mut row, names)| {
                        row.sampling_params.lora_adapters = names;
                        row
                    })
                    .collect(),
                true,
            )),
            Self::RunLoraDecode(rows) => Self::RunDecode((
                rows.into_iter()
                    .map(|(mut row, names)| {
                        row.sampling_params.lora_adapters = names;
                        row
                    })
                    .collect(),
                false,
            )),
            other => other,
        }
    }
}

/// Only forward-pass callbacks send progress frames. They are emitted by
/// the runner thread, in order, before the final response on this stream.
pub fn observe_cache(
    runner: &crate::core::runner::ModelRunner,
    stream: &LocalStream,
) -> std::io::Result<()> {
    use interprocess::TryClone;
    let mut socket = vec![stream.try_clone()?];
    runner.observe_cache(move |event| {
        if let Err(err) = send_local(&mut socket, &MessageType::CacheStatus(event)) {
            crate::log_warn!("Cache status delivery failed: {err}");
        }
    });
    Ok(())
}

//inter-node communication
pub fn send_local(
    streams: &mut Vec<LocalStream>,
    message: &MessageType,
) -> std::io::Result<()> {
    let serialized = rmp_serde::to_vec(message).expect("MsgPack serialization failed");

    for stream in streams.iter_mut() {
        stream.write_all(&(serialized.len() as u32).to_le_bytes())?;
        stream.write_all(&serialized)?;
        stream.flush()?; // Ensure data is sent immediately
                         // Wait for acknowledgment
        let mut ack_buf = [0u8; 1];
        if let Err(e) = stream.read_exact(&mut ack_buf) {
            eprintln!(
                "Timeout waiting for acknowledgment from subprocess: {:?}",
                e
            );
        } else if ack_buf[0] != 1 {
            eprintln!("Unexpected acknowledgment value from subprocess");
        }
    }
    Ok(())
}

pub fn receive_local(stream: &mut LocalStream) -> std::io::Result<MessageType> {
    let mut length_buf = [0u8; 4];
    stream.read_exact(&mut length_buf)?;
    let length = u32::from_le_bytes(length_buf) as usize;

    let mut serialized = vec![0u8; length];
    stream.read_exact(&mut serialized)?;

    let message: MessageType = rmp_serde::from_slice(&serialized).map_err(|err| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("MsgPack deserialization failed: {err}"),
        )
    })?;

    // Send acknowledgment
    stream.write_all(&[1])?;
    stream.flush()?;
    Ok(message.restore_lora())
}

pub fn send_and_expect_ack(
    stream: &mut LocalStream,
    msg: &MessageType,
    stage: &str,
    rank: usize,
) -> candle_core::Result<Option<crate::utils::kvcache_allocator::KVCacheAllocation>> {
    use interprocess::TryClone;
    send_local(&mut vec![stream.try_clone()?], msg)?;

    crate::log_info!("Waiting runner {} {} response...", rank, stage);

match receive_local(stream)? {
        MessageType::InitAck(true) => Ok(None),
        MessageType::InitCachePlan(plan) if matches!(msg, MessageType::Init(_)) => Ok(Some(plan)),
        _ => candle_core::bail!("Runner {} failed during {}", rank, stage),
    }
}

///
/// Defines a function that broadcasts an operation to all runners and expects a `Result<T>`.
/// It handles both `Thread` (direct call) and `Process` (IPC message) runners.
///
/// In Process mode, it expects the response variant to contain the value `T`.
/// It collects all values and verifies they are identical before returning one.
///
#[macro_export]
macro_rules! def_broadcast_message_to_runners {
    (
        // The visibility (e.g., `pub`)
        $vis:vis,
        // The name of the function to create (e.g., `try_receive_kv_cache`)
        $fn_name:ident,
        // The name of the method on the thread-mode runner (e.g., `receive_kv_cache`)
        $thread_fn_name:ident,
        // The arguments for the function (e.g., `(seq: Sequence)`)
        ($($arg_name:ident: $arg_type:ty),*),
        // The MessageType variant to send (e.g., `MessageType::KvCacheReceive`)
        $msg_variant:path,
        // The expression to build the message payload (e.g., `(seq.clone())`)
        ($($msg_arg:expr),*),
        // The MessageType response variant to match (e.g., `MessageType::KvCacheReceiveResponse`)
        $resp_variant:path,
        // The inner return type (e.g., `u32`)
        $return_ty:ty
        // Sharded snapshots must be present on every rank.
        $(, $combine:expr)?
    ) => {
        $vis fn $fn_name(&self, $($arg_name: $arg_type),*) -> Result<$return_ty>
        where
            $return_ty: std::fmt::Debug + Send,
        {
            match &mut *self.runners.write() {
                RunnerType::Thread(model_runner) => {
                    // Thread Mode: Call the method directly.
                    model_runner.$thread_fn_name($($arg_name),*)
                }
                RunnerType::Process(ref mut runner_streams) => {
                    // Process Mode: Broadcast to all subprocess runners.
                    let cloned_streams: Vec<LocalStream> = runner_streams
                        .iter_mut()
                        .map(|s| s.try_clone().expect("Failed to clone runner stream"))
                        .collect();

                    // Use Rayon for parallel broadcast
                    let all_results: Result<Vec<$return_ty>> = cloned_streams
                        .into_par_iter()
                        .map(|mut stream| {
                            // Send the message
                            send_local(
                                &mut vec![stream.try_clone()?],
                                &$msg_variant($($msg_arg),*))?;

                            // Wait for the response
                            let response = receive_local(&mut stream)?;
                            match response {
                                // Match on the expected response containing the value
                                $resp_variant(value) => {
                                    Ok(value)
                                }
                                other => {
                                    candle_core::bail!("Unexpected response for {}: {:?}", stringify!($fn_name), other)
                                }
                            }
                        })
                        .collect(); // Collects into a Result<Vec<T>>

                    match all_results {
                        Ok(mut values) => {
                            if values.is_empty() {
                                candle_core::bail!("No values received from runners for {}", stringify!($fn_name));
                            }
                            let first_val = values.pop().unwrap();
                            $(let first_val = values.into_iter().fold(first_val, $combine);)?
                            Ok(first_val)
                        }
                        Err(e) => Err(e),
                    }
                }
                RunnerType::MultiNodeMaster {
                    local_streams: ref mut runner_streams,
                    remote_streams: ref mut remote_streams,
                } => {
                    let request = $msg_variant($($msg_arg),*);
                    let cloned_streams: Vec<LocalStream> = runner_streams
                        .iter_mut()
                        .map(|s| s.try_clone().expect("Failed to clone runner stream"))
                        .collect();

                    let local_results: Result<Vec<$return_ty>> = cloned_streams
                        .into_par_iter()
                        .map(|mut stream| {
                            let msg = request.clone();
                            send_local(&mut vec![stream.try_clone()?], &msg)?;

                            let response = receive_local(&mut stream)?;
                            match response {
                                $resp_variant(value) => Ok(value),
                                other => {
                                    candle_core::bail!("Unexpected local response for {}: {:?}", stringify!($fn_name), other)
                                }
                            }
                        })
                        .collect();

                    let mut values = local_results?;
                    let serialized = rmp_serde::to_vec(&request).expect("MsgPack serialization failed");

                    for tcp_stream in remote_streams.iter_mut() {
                        crate::utils::multi_node::send_tcp(tcp_stream, &serialized)?;
                    }

                    for tcp_stream in remote_streams.iter_mut() {
                        let data = crate::utils::multi_node::recv_tcp(tcp_stream)?;
                        let response: MessageType = rmp_serde::from_slice(&data)
                            .expect("MsgPack deserialization failed");
                        match response {
                            $resp_variant(value) => values.push(value),
                            MessageType::Error(err) => {
                                candle_core::bail!("Remote worker failed for {}: {}", stringify!($fn_name), err)
                            }
                            other => {
                                candle_core::bail!("Unexpected remote response for {}: {:?}", stringify!($fn_name), other)
                            }
                        }
                    }

                    if values.is_empty() {
                        candle_core::bail!("No values received from runners for {}", stringify!($fn_name));
                    }
                    let first_val = values.remove(0);
                    $(let first_val = values.into_iter().fold(first_val, $combine);)?
                    Ok(first_val)
                }
            }
        }
    };
}

pub fn run_runner_process(args: Vec<String>) -> anyhow::Result<()> {
    use interprocess::local_socket::traits::Stream;
    use interprocess::local_socket::Stream as LocalStream;
    use interprocess::local_socket::{GenericNamespaced, ToNsName};
    use interprocess::TryClone;
    use parking_lot::RwLock;
    use std::io::Write;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tokenizers::Tokenizer;

    use crate::core::runner::{ModelRunner, Seqs};
    use crate::models::layers::distributed::Comm;
    use crate::models::layers::VarBuilderX;
    use crate::transfer::PdRole;
    use crate::transfer::Transfer;
    use crate::utils::gguf_helper::load_gguf_info_from_files;
    use crate::utils::guidance::build_llg_factory;
    use crate::utils::heartbeat::heartbeat_worker;
    use crate::utils::new_device;
    use crate::utils::progress::{ProgressLike, ProgressReporter, RemoteProgressReporter};

    crate::log_info!("runner started");
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let sock = args
        .iter()
        .position(|s| s == "--sock")
        .and_then(|i| args.get(i + 1))
        .expect("Socket name missing");
    let uuid_str: String = args
        .iter()
        .position(|s| s == "--uuid")
        .and_then(|i| args.get(i + 1))
        .map_or("", |v| v)
        .to_string();
    let sock_name = sock.clone().to_ns_name::<GenericNamespaced>()?;
    let mut stream = LocalStream::connect(sock_name.clone());
    let model_loaded = Arc::new(AtomicBool::new(false));
    let model_loaded_ctrlc = model_loaded.clone();

    loop {
        if stream.is_ok() {
            break;
        }
        crate::log_info!("Runner retry connecting to socket: {}", sock);
        stream = LocalStream::connect(sock_name.clone());
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let mut stream = stream.expect("Failed to connect to socket");
    stream.write_all(b"ready\n")?;
    stream.flush()?;

    ctrlc::set_handler(move || {
        if model_loaded_ctrlc.load(Ordering::SeqCst) {
            crate::log_info!("Runner break session!");
        } else {
            crate::log_warn!("Runner break model loading (Ctrl+C detected)!");
            std::process::exit(0);
        }
    })
    .expect("Error setting Ctrl+C handler");

    crate::log_info!("Runner connected to socket: {}", sock);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let _ = heartbeat_worker(None, true, stop_flag.clone(), &uuid_str);

    let msg = receive_local(&mut stream)?;
    // The device identity for the HwFingerprint answer (the Init arm carries it out).
    let (runner, runner_dev) = match msg {
        MessageType::Init(mut init_req) => {
            crate::log_info!("Received init request: {:?}", init_req);
            #[cfg(target_os = "linux")]
            crate::models::layers::qwen4::ple::shared::init(std::mem::take(&mut init_req.ple_fds))?;
            let device = new_device(init_req.dev_id)?;

            #[cfg(feature = "nccl")]
            let comm = Rc::new(
                Comm::from_rank(
                    device.as_cuda_device().unwrap().cuda_device(),
                    init_req.rank,
                    init_req.num_shards,
                    init_req.nccl_id.0,
                )
                .unwrap(),
            );

            #[cfg(not(feature = "nccl"))]
            let comm = Rc::new(Comm::default());

            crate::log_info!("Loading model at rank {}", init_req.rank);

            let progress_sock_name = format!("{}@xinfer-progress", uuid_str);
            let progress_reporter = match RemoteProgressReporter::new(
                init_req.rank,
                init_req.num_shards,
                progress_sock_name,
                true,
            ) {
                Ok(reporter) => {
                    let reporter: Arc<RwLock<Box<dyn ProgressLike>>> =
                        Arc::new(RwLock::new(Box::new(reporter)));
                    reporter
                }
                _ => {
                    crate::log_error!("Unable to create remote progress reporter!");
                    let reporter: Arc<RwLock<Box<dyn ProgressLike>>> =
                        Arc::new(RwLock::new(Box::new(ProgressReporter::new(init_req.rank))));
                    reporter
                }
            };

            let (transfer, is_pd_server) = if let Some(t_cfg) = &init_req.econfig.pd_config {
                (
                    Some(Arc::new(Transfer::new(
                        t_cfg.clone(),
                        init_req.rank,
                        model_loaded.clone(),
                        stop_flag.clone(),
                    )?)),
                    matches!(t_cfg.role, PdRole::Server),
                )
            } else {
                (None, false)
            };

            let stream_kv = Some(stream.try_clone()?);
            let mut econfig = init_req.econfig.clone();
            let tokenizer_path = init_req.model_pathes.get_tokenizer_filename();
            let llg_factory = if init_req.is_gguf {
                match load_gguf_info_from_files(&init_req.model_pathes.get_weight_filenames()) {
                    Ok(info) => {
                        match build_llg_factory(info.tokenizer, init_req.config.vocab_size) {
                            Ok(f) => Some(f),
                            Err(e) => {
                                crate::log_warn!("Failed to build llguidance factory: {}", e);
                                None
                            }
                        }
                    }
                    Err(e) => {
                        crate::log_warn!(
                            "Failed to load GGUF tokenizer metadata; disabling optional llguidance: {}",
                            e
                        );
                        None
                    }
                }
            } else if tokenizer_path.exists() {
                match Tokenizer::from_file(&tokenizer_path) {
                    Ok(tokenizer) => {
                        match build_llg_factory(tokenizer, init_req.config.vocab_size) {
                            Ok(f) => Some(f),
                            Err(e) => {
                                crate::log_warn!("Failed to build llguidance factory: {}", e);
                                None
                            }
                        }
                    }
                    Err(e) => {
                        crate::log_warn!(
                            "Failed to load tokenizer from {:?}; disabling optional llguidance: {}",
                            tokenizer_path,
                            e
                        );
                        None
                    }
                }
            } else {
                crate::log_warn!(
                    "Tokenizer file {:?} not found; disabling optional llguidance",
                    tokenizer_path
                );
                None
            };
            #[allow(unused_mut)]
            let mut runner = {
                let _guard = candle_core::InferenceMode::enter();
                let vb = VarBuilderX::new(
                    &init_req.model_pathes,
                    init_req.is_gguf,
                    init_req.dtype.into(),
                    &device,
                )?;
                let runner = ModelRunner::new(
                    init_req.model_type,
                    &vb,
                    comm,
                    &mut econfig,
                    &mut init_req.config,
                    init_req.dtype.into(),
                    init_req.is_rope_i,
                    device,
                    progress_reporter,
                    transfer,
                    llg_factory,
                    stream_kv,
                )?;
                // Async CUDA weight H2D keeps mmap live until this sync.
                #[cfg(feature = "cuda")]
                vb.device().synchronize()?;
                drop(vb);
                runner
            };

            crate::log_info!(
                "Runner at rank {} created (PD config: {:?})!",
                init_req.rank,
                init_req.econfig.pd_config
            );

            runner.warmup(&init_req.config, is_pd_server)?;

            send_local(
                &mut vec![stream.try_clone()?],
                &MessageType::InitAck(true))?;
            (runner, (init_req.dev_id, init_req.num_shards))
        }
        _ => {
            crate::log_error!("Unexpected message type: {:?}", msg);
            panic!("Unexpected message type");
        }
    };

    observe_cache(&runner, &stream)?;
    model_loaded.store(true, Ordering::SeqCst);
    loop {
        match receive_local(&mut stream) {
            Ok(MessageType::Shutdown) => {
                crate::log_info!("Runner exit");
                break;
            }
            Ok(MessageType::HwFingerprint) => {
                let (dev_id, num_shards) = runner_dev;
                let hw = crate::core::qos::HardwareFingerprint::capture(dev_id, num_shards);
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::HwFingerprintResp(hw),
                )?;
            }
            Ok(MessageType::RunPrefill((sequences, is_prefill))) => {
                // Start the runner's profiler at the first request (not at
                // boot — the ~50s model load would drown the decode frames).
                // Idempotent: only the first RunPrefill starts it.
                crate::utils::profiler::start();
                let outputs = runner.run(
                    Seqs::SeqRefs(&sequences.iter().collect::<Vec<_>>()),
                    is_prefill,
                );
                if outputs.is_err() {
                    crate::log_error!("Runner prefill error: {:?}", outputs);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::RunResponse(outputs.unwrap_or(vec![])))?;
            }
            Ok(MessageType::RunDecode((sequences, is_prefill))) => {
                let outputs = runner.run(Seqs::DecodeVec(&sequences), is_prefill);
                if outputs.is_err() {
                    crate::log_error!("Runner decode error: {:?}", outputs);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::RunResponse(outputs.unwrap_or(vec![])))?;
            }
            Ok(MessageType::RunDecodeDFlash(sequences)) => {
                let outputs = runner.run_dflash_decode(Seqs::DecodeVec(&sequences));
                if outputs.is_err() {
                    crate::log_error!("Runner DFlash decode error: {:?}", outputs);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::RunResponseDFlash(outputs.unwrap_or_default()))?;
            }
            Ok(MessageType::RunEmbed((sequences, strategy))) => {
                use crate::core::sequence::Sequence;
                let refs: Vec<&Sequence> = sequences.iter().collect();
                let slice: &[&Sequence] = &refs;
                let outputs = runner.embed(&slice, &strategy);
                if outputs.is_err() {
                    crate::log_error!("Runner embedding error: {:?}", outputs);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::RunResponseEmbed(outputs.unwrap_or(vec![vec![]])))?;
            }
            Ok(MessageType::LoadingProgress(_)) => {
                crate::log_info!("Received loading progress message");
            }
            Ok(MessageType::KVCacheSwap((mappings, swap_in))) => {
                crate::log_info!(
                    "Received KVCacheSwap message: {} kv cache blocks need to {}!",
                    mappings.len(),
                    if swap_in { "swap in" } else { "swap out" },
                );
                let ret = runner.swap_kvcache(mappings, swap_in);
                if ret.is_err() {
                    crate::log_error!("KvCache Swap failed: {:?}", ret);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::KVCacheSwapResponse(ret.is_ok()))?;
            }
            Ok(MessageType::FinishDecode(id)) => {
                runner.finished(id);
                // The runner-side flamegraph for this sequence (the profile
                // feature; a no-op twin when off). The runner holds the
                // forward/sampling/GDN frames the master's graph cannot see.
                crate::utils::profiler::dump("runner", id);
            }
            Ok(MessageType::CaptureMambaPrefixState((seq_id, hash, preserve))) => {
                let ret = runner.capture_mamba_prefix_state(seq_id, hash, preserve);
                if ret.is_err() {
                    crate::log_error!(
                        "CaptureMambaPrefixState failed for seq {} hash {} preserve={} : {:?}",
                        seq_id,
                        hash,
                        preserve,
                        ret
                    );
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::CaptureMambaPrefixStateResponse(ret.unwrap_or(false)))?;
            }
            Ok(MessageType::HasMambaPrefixState(hash)) => {
                let ret = runner.has_mamba_prefix_state(hash);
                if ret.is_err() {
                    crate::log_error!("HasMambaPrefixState failed for hash {}: {:?}", hash, ret);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::HasMambaPrefixStateResponse(ret.unwrap_or(false)))?;
            }
            Ok(MessageType::RemoveMambaPrefixState(hash)) => {
                let ret = runner.remove_mamba_prefix_state(hash);
                if ret.is_err() {
                    crate::log_error!("RemoveMambaPrefixState failed for hash {}: {:?}", hash, ret);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::RemoveMambaPrefixStateResponse(ret.unwrap_or(false)))?;
            }
            Ok(MessageType::TransferPrefill(sequence)) => {
                let ret = runner.transfer_prefill(&sequence);
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::TransferPrefillResponse(ret.is_ok()))?;
            }
            Ok(MessageType::ReceivePrefill(id)) => {
                let ret = runner.try_receive_prefill(id);
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::ReceivePrefillResponse(ret.unwrap_or((false, None))))?;
            }
            Ok(MessageType::CheckPrefillStatus(id)) => {
                let status = runner.check_prefill_status(id);
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::CheckPrefillStatusResponse(
                        status.is_ok() && status.unwrap_or(false),
                    ))?;
            }
            Ok(MessageType::KvCacheSend((sequence, token))) => {
                let ret = runner.send_kvcache(&sequence, token);
                if ret.is_err() {
                    crate::log_error!("KvCacheSend failed: {:?}", ret);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::KvCacheSendResponse(ret.is_ok()))?;
            }
            Ok(MessageType::KvCacheReceive(sequence)) => {
                let ret = runner.receive_kvcache(&sequence);
                if ret.is_err() {
                    crate::log_error!("KvCacheReceive failed: {:?}", ret);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::KvCacheReceiveResponse(ret.unwrap_or((false, 0, 0, 0))))?;
            }
            Ok(MessageType::KvCacheRelease(id)) => {
                let status = runner.release_remote_kvcache(id);
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::KvCacheReleaseResponse(status.is_ok() && status.unwrap_or(false)))?;
            }
            Ok(MessageType::CheckKvCacheRelease(id)) => {
                let status = runner.check_kvcache_release(id);
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::CheckKvCacheReleaseResponse(
                        status.is_ok() && status.unwrap_or(false),
                    ))?;
            }
            Ok(MessageType::RunDecodeMTP(sequences)) => {
                let outputs = runner.run_mtp_decode(Seqs::DecodeVec(&sequences));
                match outputs {
                    Ok(multi_tokens) => {
                        send_local(
                            &mut vec![stream.try_clone()?],
                            &MessageType::RunResponseMTP(multi_tokens))?;
                    }
                    Err(e) => {
                        crate::log_error!("Runner MTP decode error: {:?}", e);
                        send_local(
                            &mut vec![stream.try_clone()?],
                            &MessageType::RunResponseMTP(vec![]))?;
                    }
                }
            }
            Ok(MessageType::ClearBlocks(block_ids)) => {
                let ret = runner.clear_blocks(block_ids);
                if ret.is_err() {
                    crate::log_error!("ClearBlocks failed: {:?}", ret);
                }
                send_local(
                    &mut vec![stream.try_clone()?],
                    &MessageType::ClearBlocksResponse(ret.is_ok()))?;
            }
            Err(e) => {
                if e.kind() != std::io::ErrorKind::UnexpectedEof {
                    crate::log_error!("Runner exit with error: {:?}", e);
                }
                break;
            }
            _ => {
                crate::log_error!("Unexpected message type");
            }
        }
    }
    stop_flag.store(true, Ordering::Relaxed);
    crate::log_info!("Runner finished");
    std::process::exit(0);
}

#[cfg(test)]
mod lora_tests {
    use super::*;

    #[test]
    fn ipc_preserves_selections_and_the_base_wire_layout() {
        let mut seq = Sequence::new(vec![1, 2, 3], 4, Default::default(), &None, -1);
        seq.block_table.push(0);
        let plain = rmp_serde::to_vec(&seq).unwrap();
        let names = vec!["a".to_owned(), "b".to_owned()];
        seq.sampling_params.lora_adapters = names.clone();
        assert_eq!(rmp_serde::to_vec(&seq).unwrap(), plain);
        let roundtrip = |msg: MessageType| {
            let bytes = rmp_serde::to_vec(&msg).unwrap();
            rmp_serde::from_slice::<MessageType>(&bytes)
                .unwrap()
                .restore_lora()
        };
        let decode = DecodeSequence::new(&seq);
        let prefill = roundtrip(MessageType::RunLoraPrefill(vec![(seq, names.clone())]));
        let MessageType::RunPrefill((rows, true)) = prefill else {
            panic!("expected prefill")
        };
        assert_eq!(rows[0].sampling_params.lora_adapters, names);
        let decode = roundtrip(MessageType::RunLoraDecode(vec![(decode, names.clone())]));
        let MessageType::RunDecode((rows, false)) = decode else {
            panic!("expected decode")
        };
        assert_eq!(rows[0].sampling_params.lora_adapters, names);
    }
}

mod ipc_tests {
    use super::*;
    use interprocess::local_socket::traits::{Listener, Stream};
    use interprocess::local_socket::{GenericNamespaced, ListenerOptions, ToNsName};
    use interprocess::TryClone;

    /// The HwFingerprint exchange round-trips through the real send/receive
    /// protocol (the 4-byte length frame + the 1-byte ack each direction).
    /// This is the contract the engine's boot sequence depends on: a runner
    /// loop missing the arm hangs the master at readiness.
    #[test]
    fn hw_fingerprint_round_trips() {
        let name = format!("@xinfer-ipc-test-{}", std::process::id());
        let ns = name.to_ns_name::<GenericNamespaced>().expect("ns name");
        let listener = ListenerOptions::new().name(ns.clone()).create_sync().expect("listener");
        let mut runner_side = LocalStream::connect(ns).expect("connect");
        let mut master = listener.accept().expect("accept");
        let runner = std::thread::spawn(move || {
            match receive_local(&mut runner_side).expect("runner receive") {
                MessageType::HwFingerprint => {}
                other => panic!("runner expected HwFingerprint, got {:?}", other),
            }
            send_local(
                &mut vec![runner_side.try_clone().expect("clone")],
                &MessageType::HwFingerprintResp(crate::core::qos::HardwareFingerprint::default()),
            )
            .expect("runner send");
        });
        send_local(&mut vec![master.try_clone().expect("clone")], &MessageType::HwFingerprint)
            .expect("master send");
        match receive_local(&mut master).expect("master receive") {
            MessageType::HwFingerprintResp(hw) => {
                assert_eq!(hw, crate::core::qos::HardwareFingerprint::default())
            }
            other => panic!("master expected HwFingerprintResp, got {:?}", other),
        }
        runner.join().expect("runner thread");
    }

    /// The types whose serde behavior differs between human-readable (JSON, the
    /// removed path) and non-human-readable (MsgPack, the only wire format) —
    /// plus the former-JSON wire message itself — round-trip losslessly.
    /// (The full `Init` payload is exercised empirically by every container
    /// boot in the docker QA: the runner receives it as MsgPack and loads.)
    #[test]
    fn former_json_payloads_round_trip_msgpack() {
        use crate::utils::config::{EosTokenId, EngineConfig};

        // EosTokenId: custom serde (untagged for human-readable, tagged for
        // non-human-readable) — the format-dependent type.
        for eos in [
            EosTokenId::Single(248044),
            EosTokenId::Multiple(vec![248046, 248044]),
        ] {
            let bytes = rmp_serde::to_vec(&eos).expect("serialize EosTokenId");
            let back: EosTokenId = rmp_serde::from_slice(&bytes).expect("deserialize EosTokenId");
            assert_eq!(
                rmp_serde::to_vec(&back).expect("re-serialize"),
                bytes,
                "EosTokenId round-trip is not byte-stable"
            );
        }

        // EngineConfig: the UsableMemoryLeft payload, via the real constructor.
        let econfig = EngineConfig::new(
            Some("test/model".into()),
            None,
            None,
            None,
            None,
            None,
            Some(4),
            None,
            None,
            None,
            None,
            Some(1),
            Some(vec![0]),
            Some(crate::utils::config::GenerationConfig {
                temperature: Some(1.0),
                top_p: Some(0.95),
                top_k: Some(20),
                frequency_penalty: None,
                presence_penalty: None,
                bos_token_id: Some(248044),
                eos_token_id: Some(EosTokenId::Multiple(vec![248046, 248044])),
            }),
            Some(42),
            true,
            None,
            Some("fp8".into()),
            Some(true),
            Some(0.0),
            Some(0.8),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            false,
            Some(8192),
            1,
            0,
            None,
            29500,
            false,
            Some(4),
            Some("test/draft".into()),
            crate::utils::config::LoraConfig::default(),
            None,
        );
        let msg = MessageType::UsableMemoryLeft(econfig.clone());
        let bytes = rmp_serde::to_vec(&msg).expect("serialize UsableMemoryLeft");
        let back: MessageType = rmp_serde::from_slice(&bytes).expect("deserialize UsableMemoryLeft");
        assert_eq!(
            rmp_serde::to_vec(&back).expect("re-serialize"),
            bytes,
            "UsableMemoryLeft round-trip is not byte-stable"
        );
        match back {
            MessageType::UsableMemoryLeft(ec) => assert_eq!(
                rmp_serde::to_vec(&ec).expect("econfig"),
                rmp_serde::to_vec(&econfig).expect("econfig orig"),
                "the EngineConfig payload survives the round-trip"
            ),
            other => panic!("wrong variant after round-trip: {:?}", other),
        }
    }
}
