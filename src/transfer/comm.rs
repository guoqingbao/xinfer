// src/core/transfer/comm.rs
use super::{
    FinishedPrefillData, PdConfig, PdRole, ProbeAnswer, ProbeSnapshot, ShipPrefixResult,
    StateStreamHeader, StreamKind, TransferMessage, MAX_FRAME_BYTES,
};
use super::swap::SwapState;
use candle_core::Result;
use interprocess::local_socket::traits::Listener;
use interprocess::local_socket::traits::Stream;
use interprocess::local_socket::{
    GenericFilePath, ListenerOptions, Stream as LocalStream, ToFsName,
};
use interprocess::TryClone;
use parking_lot::{Mutex, RwLock};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use url::Url;
/// An internal enum to abstract over the two stream types.
/// It implements Read and Write to be used generically.
enum CommStream {
    Local(LocalStream),
    Remote(TcpStream),
}

impl Read for CommStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            CommStream::Local(s) => s.read(buf),
            CommStream::Remote(s) => s.read(buf),
        }
    }
}

impl Write for CommStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            CommStream::Local(s) => s.write(buf),
            CommStream::Remote(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            CommStream::Local(s) => s.flush(),
            CommStream::Remote(s) => s.flush(),
        }
    }
}

/// The main Communicator struct.
/// This holds a thread-safe, persistent connection (once established)
/// and can be cloned to share between the main thread (for sending)
/// and the listener thread (for receiving).
#[derive(Clone)]
pub struct Communicator {
    /// The stream is None until a connection is established.
    /// Read-half of the connection
    reader: Arc<Mutex<Option<CommStream>>>,
    /// Write-half of the connection
    writer: Arc<Mutex<Option<CommStream>>>,
    config: PdConfig,
    role: PdRole,
    rank: usize,
    /// This side's registration (the capability + shape signature, set by the
    /// runner at init); sent to the peer on every (re)connect.
    register_info: Arc<RwLock<Option<super::RegisterInfo>>>,
    /// The peer's registration (the last `Register` received on the current
    /// connection; cleared on (re)connect).
    peer_info: Arc<RwLock<Option<super::RegisterInfo>>>,
    /// Whether the PEER completed the `Register` handshake on the current
    /// connection (reset on (re)connect; set when the peer's message arrives).
    registered: Arc<std::sync::atomic::AtomicBool>,
    /// Monotonic source of `stream_id` for outbound bulk streams.
    next_stream_id: Arc<AtomicU64>,
}

impl Communicator {
    /// Creates a new Communicator, ready to connect.
    pub fn new(config: PdConfig, role: PdRole, rank: usize) -> Self {
        Self {
            reader: Arc::new(Mutex::new(None)),
            writer: Arc::new(Mutex::new(None)),
            config,
            role,
            rank,
            register_info: Arc::new(RwLock::new(None)),
            peer_info: Arc::new(RwLock::new(None)),
            registered: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            next_stream_id: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Set this side's registration (the capability + shape signature).
    pub fn set_register_info(&self, info: super::RegisterInfo) {
        *self.register_info.write() = Some(info);
    }

    /// Send this side's registration to the peer (the (re)connect handshake).
    /// `Ok(false)` when not set yet (the init ordering: the post-connect path
    /// re-sends it once the runner sets it).
    pub fn send_register(&self) -> Result<bool> {
        if let Some(info) = self.register_info.read().clone() {
            self.send(&TransferMessage::RegisterMsg { info })
        } else {
            Ok(false)
        }
    }

    /// Whether the peer completed the handshake on the current connection.
    pub fn is_registered(&self) -> bool {
        self.registered.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The peer's registration (the last `Register` received on this connection).
    pub fn peer_info(&self) -> Option<super::RegisterInfo> {
        self.peer_info.read().clone()
    }

    /// Whether the connection is currently established (the `reader` is `Some`).
    pub fn is_connected(&self) -> bool {
        self.reader.lock().is_some()
    }

    /// Public method to send a message.
    /// This is called from the *main thread* (e.g., Scheduler).
    /// It locks the stream, sends the data, and unlocks.
    pub fn send(&self, msg: &TransferMessage) -> Result<bool> {
        let mut guard = self.writer.lock();
        if let Some(stream) = guard.as_mut() {
            send_message_generic(stream, msg)
        } else {
            candle_core::bail!(
                "[{:?} Rank {}] Communicator not connected, cannot send message.",
                self.role,
                self.rank
            );
        }
    }

    /// Allocate the next outbound `stream_id`.
    pub fn next_stream_id(&self) -> u64 {
        self.next_stream_id.fetch_add(1, Ordering::SeqCst)
    }

    /// Send a bulk state stream: a `StateStreamHeader` (msgpack) frame followed by
    /// the payload as raw `[4B len][bytes]` spans - one per `layout` entry,
    /// sliced straight off `payload` (no per-segment copy). An out-of-band
    /// (`DataPath::RDMA`) transport delivers the bytes itself and emits only the
    /// header (`layout` empty), so the receiver pulls from the advertised buffer.
    pub fn send_stream(&self, header: &StateStreamHeader, payload: &[u8]) -> Result<bool> {
        let mut guard = self.writer.lock();
        let stream = guard.as_mut().ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "[{:?} Rank {}] Communicator not connected, cannot stream.",
                self.role, self.rank
            ))
        })?;
        // Control-plane descriptor: 4B length prefix + msgpack header frame.
        let hdr = rmp_serde::to_vec(&TransferMessage::StateStreamHeader(header.clone()))
            .map_err(candle_core::Error::wrap)?;
        stream.write_all(&(hdr.len() as u32).to_le_bytes())?;
        stream.write_all(&hdr)?;
        if header.datapath.is_out_of_band() {
            // Future: write `payload` into the registered RDMA buffer here; the
            // header's descriptor tells the peer how to pull it (no in-band spans).
            return Ok(true);
        }
        // Data-plane: raw [4B len][bytes] spans sliced straight off `payload`
        // (no per-segment copy, no msgpack re-serialization). One flush for the
        // whole burst; the writer lock is held across it so control frames
        // interleave between streams, not mid-run.
        let mut off = 0usize;
        for &len in &header.layout {
            let len = len as usize;
            stream.write_all(&(len as u32).to_le_bytes())?;
            stream.write_all(&payload[off..off + len])?;
            off += len;
        }
        stream.flush()?;
        Ok(true)
    }

    /// Read the contiguous raw-span run that follows a `StateStreamHeader`
    /// straight into one pre-allocated buffer. Length-delimited (`read_exact`
    /// never runs dry or over-reads); `n_segments` bounds the loop; the final
    /// span is clamped to `total_bytes`. `Err` on a truncated/corrupt stream
    /// (the caller tears down + re-establishes).
    fn read_stream_payload(&self, h: &StateStreamHeader) -> Result<Vec<u8>> {
        let mut guard = self.reader.lock();
        let stream = guard.as_mut().ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "[{:?} Rank {}] not connected mid-stream.",
                self.role, self.rank
            ))
        })?;
        let mut buf = vec![0u8; h.total_bytes]; // allocate ONCE, exact size
        let mut off = 0usize;
        for _ in 0..h.n_segments {
            let mut lb = [0u8; 4];
            stream.read_exact(&mut lb)?; // exact 4B length prefix
            let n = u32::from_le_bytes(lb) as usize;
            let take = n.min(h.total_bytes - off); // clamp the final short span
            stream.read_exact(&mut buf[off..off + take])?; // lands in place (no copy)
            off += take;
        }
        debug_assert_eq!(off, h.total_bytes); // completion proof
        Ok(buf)
    }

    /// Internal method to receive a message.
    /// This is called from the *listener thread* in a loop.
    fn receive(&self) -> Result<TransferMessage> {
        let mut guard = self.reader.lock();
        if let Some(stream) = guard.as_mut() {
            receive_message_generic(stream)
        } else {
            // This should ideally not happen if called from run_listener_loop
            // as the stream is guaranteed to be Some.
            candle_core::bail!(
                "[{:?} Rank {}] Communicator not connected, cannot receive message.",
                self.role,
                self.rank
            );
        }
    }

    /// The main listener loop, intended to be run in a separate thread.
    /// It handles establishing the connection and then transitions
    /// into a loop to receive and dispatch messages.
    /// It also handles connection drops and retries.
    pub fn run_listener_loop(
        &self,
        pending_prefills: Arc<Mutex<VecDeque<(crate::core::sequence::Sequence, bool)>>>,
        finished_data: Arc<RwLock<HashMap<usize, FinishedPrefillData>>>,
        server_tasks: Arc<RwLock<Vec<usize>>>,
        shipped_state: Arc<RwLock<HashMap<usize, SwapState>>>,
        probe_fn: Arc<RwLock<Option<Arc<dyn Fn(&[u32]) -> ProbeAnswer + Send + Sync>>>>,
        last_probe: Arc<std::sync::Mutex<Option<ProbeSnapshot>>>,
        ship_prefix_fn: Arc<RwLock<Option<Arc<dyn Fn(u64, &[u32]) -> ShipPrefixResult + Send + Sync>>>>,
        ship_prefix_resps: Arc<std::sync::Mutex<std::collections::HashMap<u64, bool>>>,
        nacks: Arc<std::sync::Mutex<std::collections::HashSet<u64>>>,
        available_tokens: Arc<RwLock<usize>>,
        model_loaded: Arc<AtomicBool>,
        stop_flag: Arc<AtomicBool>,
    ) {
        // --- Outer loop: Connection Establishing ---
        loop {
            match self.establish_connection() {
                Ok(_) => {
                    if self.rank == 0 {
                        crate::log_info!("[{:?}] PD Connection established.", self.role,);
                    }
                    // The (re)connect handshake: the peer's handshaked state
                    // resets with the connection; send this side's
                    // registration (the D's pool marks a peer eligible only
                    // after handshake + a fresh probe answer).
                    self.registered.store(false, std::sync::atomic::Ordering::SeqCst);
                    *self.peer_info.write() = None;
                    // (No stream accumulator to clear: the header arm reads the
                    // span run synchronously into a local buffer, so a dropped
                    // connection leaves no partial state behind.)
                    if let Err(e) = self.send_register() {
                        crate::log_warn!("[{:?}] PD register send failed on connect: {e}", self.role);
                    }
                }
                Err(e) => {
                    if model_loaded.load(Ordering::SeqCst) {
                        if self.rank == 0 {
                            crate::log_error!(
                                "[{:?}] Failed to establish PD connection: {}. Retrying in 5s...",
                                self.role,
                                e
                            );
                        }
                    }
                    if stop_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    std::thread::sleep(Duration::from_secs(5));
                    continue; // Retry connection
                }
            }

            // --- Inner loop: Message Receiving ---
            // Now that connection is established, self.stream is Some.
            loop {
                match self.receive() {
                    Ok(msg) => self.handle_received_message(
                        msg,
                        &pending_prefills,
                        &finished_data,
                        &server_tasks,
                        &shipped_state,
                        &probe_fn,
                        &last_probe,
                        &ship_prefix_fn,
                        &ship_prefix_resps,
                        &nacks,
                        &available_tokens,
                    ),
                    Err(e) => {
                        crate::log_error!(
                            "[{:?} Rank {}] Connection error: {}. Re-establishing...",
                            self.role,
                            self.rank,
                            e
                        );
                        *self.reader.lock() = None;
                        *self.writer.lock() = None;
                        break; // Break inner loop to re-establish connection
                    }
                }
            }
        }
    }

    /// Blocks until a connection is established based on role and config.
    /// On success, it populates `self.stream`.
    ///
    /// Connection modes:
    /// - `http://` or `tcp://` → RemoteIPC (TCP connection)
    /// - `file://` → LocalIPC with filesystem-based socket at the specified path
    /// - `None` → LocalIPC with filesystem-based socket at default path
    fn establish_connection(&self) -> Result<()> {
        let (read_stream, write_stream) = match &self.config.url {
            Some(url_str) => {
                if let Ok(url) = Url::parse(url_str) {
                    match url.scheme() {
                        "http" | "tcp" => {
                            // --- Remote (TCP) Mode ---
                            self.connect_remote_tcp(&url)?
                        }
                        "file" => {
                            // --- Local (File-based IPC) Mode ---
                            let sock_name = format!("{}@xinfer-transfer-{}", url.path(), self.rank);
                            self.connect_local_ipc(&sock_name)?
                        }
                        _ => {
                            panic!("{} is not a supported URL scheme", url.scheme());
                        }
                    }
                } else {
                    // URL parsing failed, treat as invalid
                    panic!("Invalid pd_url: {}", url_str);
                }
            }
            None => {
                // --- Local (File-based IPC) Mode with default path ---
                let sock_name = format!("@xinfer-transfer-{}", self.rank);
                self.connect_local_ipc(&sock_name)?
            }
        };

        // Store the newly established streams
        *self.reader.lock() = Some(read_stream);
        *self.writer.lock() = Some(write_stream);
        Ok(())
    }

    /// Establishes a TCP connection for remote IPC.
    fn connect_remote_tcp(&self, url: &Url) -> Result<(CommStream, CommStream)> {
        match self.role {
            PdRole::Client => {
                let addr = format!(
                    "{}:{}",
                    url.host_str().unwrap_or("127.0.0.1"),
                    url.port().unwrap_or(8100)
                );
                let stream = TcpStream::connect(&addr)?;
                stream.set_nodelay(true)?;
                crate::log_info!(
                    "[PD Client Rank {}] Connected to TCP server at {}",
                    self.rank,
                    addr
                );
                Ok((
                    CommStream::Remote(stream.try_clone()?),
                    CommStream::Remote(stream),
                ))
            }
            PdRole::Server => {
                let addr = format!(
                    "{}:{}",
                    url.host_str().unwrap_or("0.0.0.0"),
                    url.port().unwrap_or(8100)
                );
                let listener = TcpListener::bind(&addr)?;
                crate::log_info!(
                    "[PD Server Rank {}] TCP listener bound. Waiting for client on {}",
                    self.rank,
                    addr
                );
                let (stream, client_addr) = listener.accept()?;
                stream.set_nodelay(true)?;
                crate::log_info!(
                    "[PD Server Rank {}] Accepted TCP connection from {}",
                    self.rank,
                    client_addr
                );
                Ok((
                    CommStream::Remote(stream.try_clone()?),
                    CommStream::Remote(stream),
                ))
            }
        }
    }

    /// Establishes a local IPC connection using filesystem-based sockets.
    fn connect_local_ipc(&self, sock_name: &str) -> Result<(CommStream, CommStream)> {
        let fs_name = sock_name.to_string().to_fs_name::<GenericFilePath>()?;
        match self.role {
            PdRole::Client => {
                // Retry connecting to the local socket
                loop {
                    match LocalStream::connect(fs_name.clone()) {
                        Ok(stream) => {
                            if self.rank == 0 {
                                crate::log_info!(
                                    "PD Client: Connected to LocalIPC server at {}",
                                    sock_name
                                );
                            }
                            break Ok((
                                CommStream::Local(stream.try_clone()?),
                                CommStream::Local(stream),
                            ));
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            // Server might not be ready, wait and retry
                            std::thread::sleep(Duration::from_millis(500));
                            continue;
                        }
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            PdRole::Server => {
                // Ensure the socket file is removed before binding
                if std::path::Path::new(sock_name).exists() {
                    let _ = std::fs::remove_file(sock_name);
                }
                let listener = ListenerOptions::new().name(fs_name).create_sync()?;
                let stream = listener.accept()?;
                if self.rank == 0 {
                    crate::log_info!("PD Server: Accepted LocalIPC connection at {}", sock_name);
                }
                Ok((
                    CommStream::Local(stream.try_clone()?),
                    CommStream::Local(stream),
                ))
            }
        }
    }

    /// Internal helper to dispatch received messages to the correct queue.
    fn handle_received_message(
        &self,
        msg: TransferMessage,
        pending_prefills: &Arc<Mutex<VecDeque<(crate::core::sequence::Sequence, bool)>>>,
        finished_data: &Arc<RwLock<HashMap<usize, FinishedPrefillData>>>,
        server_tasks: &Arc<RwLock<Vec<usize>>>,
        shipped_state: &Arc<RwLock<HashMap<usize, SwapState>>>,
        probe_fn: &Arc<RwLock<Option<Arc<dyn Fn(&[u32]) -> ProbeAnswer + Send + Sync>>>>,
        last_probe: &Arc<std::sync::Mutex<Option<ProbeSnapshot>>>,
        ship_prefix_fn: &Arc<RwLock<Option<Arc<dyn Fn(u64, &[u32]) -> ShipPrefixResult + Send + Sync>>>>,
        ship_prefix_resps: &Arc<std::sync::Mutex<std::collections::HashMap<u64, bool>>>,
        nacks: &Arc<std::sync::Mutex<std::collections::HashSet<u64>>>,
        available_tokens: &Arc<RwLock<usize>>,
    ) {
        // The handshake (both roles, both directions): store the peer's
        // capability signature + mark the peer handshaked on this connection.
        if let TransferMessage::RegisterMsg { info } = &msg {
            *self.peer_info.write() = Some(info.clone());
            self.registered.store(true, std::sync::atomic::Ordering::SeqCst);
            if self.rank == 0 {
                crate::log_info!(
                    "[{:?}] PD handshake: peer registered (model={:?}, kv_dtype={:?}, layers={}, hybrid={})",
                    self.role,
                    info.model_sig.model_type,
                    info.model_sig.kv_dtype,
                    info.model_sig.num_layers,
                    info.model_sig.is_hybrid_mamba
                );
            }
            return;
        }

        // Segmented state stream: the header declares the layout; the data-plane
        // run (raw [4B len][bytes] spans) is read straight into one buffer.
        if let TransferMessage::StateStreamHeader(header) = &msg {
            let h = header.clone();
            // Out-of-band datapaths (future RDMA) and empty payloads carry no
            // in-band spans: dispatch immediately with an empty buffer.
            if h.datapath.is_out_of_band() || h.total_bytes == 0 {
                self.dispatch_reassembled(h, Vec::new(), finished_data, shipped_state);
                return;
            }
            match self.read_stream_payload(&h) {
                Ok(payload) => self.dispatch_reassembled(h, payload, finished_data, shipped_state),
                Err(e) => {
                    // Truncated / corrupt run: drop the partial buffer and force
                    // the listener to re-establish (next receive() sees None).
                    crate::log_error!(
                        "[{:?} Rank {}] state-stream read failed: {}. Re-establishing...",
                        self.role,
                        self.rank,
                        e
                    );
                    *self.reader.lock() = None;
                    *self.writer.lock() = None;
                }
            }
            return;
        }

        match (&self.role, msg) {
            // Server receives Prefill request
            (PdRole::Server, TransferMessage::TransferPrefill(payload)) => {
                let seq = &payload.seq;
                if self.rank == 0 && crate::utils::env::pd_debug() {
                    crate::log_info!(
                        "PD Server: received TransferPrefill for Seq {} ({} tokens)",
                        seq.id,
                        seq.len()
                    );
                }
                server_tasks.write().push(seq.id); // indicate working in progress
                // The awareness bit survives: the P gates this prefill on its
                // state package when the D marked it `needs_state`.
                pending_prefills.lock().push_back((seq.clone(), payload.ship));
            }
            (PdRole::Client, TransferMessage::AvailableTokenResponse(num_tokens)) => {
                *available_tokens.write() = num_tokens;
            }
            (PdRole::Server, TransferMessage::AvailableTokenResponse(_)) => {
                crate::log_warn!(
                    "[PD Client Rank {}] Received unexpected AvailableTokenResponse msg",
                    self.rank
                );
            }
            (PdRole::Server, TransferMessage::ReleaseKvCache(seq_id)) => {
                // if self.rank == 0 {
                //     crate::log_info!("PD Server: received ReleaseKvCache for Seq {}", seq_id);
                // }
                server_tasks.write().retain(|&id| id != seq_id); // remove, indicate the server need to release this cache
            }
            // Mismatched messages (warn and drop)
            (PdRole::Client, TransferMessage::TransferPrefill(_)) => {
                crate::log_warn!(
                    "[PD Client Rank {}] Received unexpected TransferPrefill msg",
                    self.rank
                );
            }
            (PdRole::Client, TransferMessage::ReleaseKvCache(_)) => {
                crate::log_warn!(
                    "[PD Client Rank {}] Received unexpected ReleaseKvCache msg",
                    self.rank
                );
            }
            (PdRole::Server, TransferMessage::Probe { probe_id, prefix_tokens }) => {
                if self.rank == 0 && crate::utils::env::pd_debug() {
                    crate::log_info!(
                        "[disag-pd] P probe received: id={} prefix_len={} probe_fn={}",
                        probe_id, prefix_tokens.len(), probe_fn.read().is_some(),
                    );
                }
                if let Some(fn_) = probe_fn.read().as_ref() {
                    let ans = fn_(&prefix_tokens);
                    if let Err(e) = self.send(&TransferMessage::ProbeResp {
                        probe_id,
                        prefix_match_tokens: ans.prefix_match_tokens,
                        free_kv_tokens: ans.free_kv_tokens,
                        free_gdn_slots: ans.free_gdn_slots,
                        busy_seqs: ans.busy_seqs,
                        busy_tokens: ans.busy_tokens,
                        remaining_tokens: ans.remaining_tokens,
                        prefill_tps: ans.prefill_tps,
                    }) {
                        crate::log_warn!("[{:?}] PD probe response send failed: {e}", self.role);
                    }
                }
            }
            (PdRole::Client, TransferMessage::ProbeResp { probe_id, prefix_match_tokens, free_kv_tokens, free_gdn_slots, busy_seqs, busy_tokens, remaining_tokens, prefill_tps }) => {
                let mut lp = last_probe.lock().unwrap_or_else(|e| e.into_inner());
                *lp = Some(ProbeSnapshot {
                    probe_id,
                    answer: ProbeAnswer { prefix_match_tokens, free_kv_tokens, free_gdn_slots, busy_seqs, busy_tokens, remaining_tokens, prefill_tps },
                    at: std::time::Instant::now(),
                });
            }
            (PdRole::Server, TransferMessage::ProbeResp { .. }) => {}
            (PdRole::Client, TransferMessage::Probe { .. }) => {}
            // The east-west leg 1 (the D asks the holder to ship its cached
            // prefix state): the registered bridge answers with the indices;
            // the package itself follows on this stream as `ShipState`.
            (PdRole::Server, TransferMessage::ShipPrefixState { seq_id, prefix_tokens }) => {
                let res = if let Some(fn_) = ship_prefix_fn.read().as_ref() {
                    fn_(seq_id, &prefix_tokens)
                } else {
                    ShipPrefixResult { ok: false, cached_blocks: Vec::new(), prefix_len: 0 }
                };
                if let Err(e) = self.send(&TransferMessage::ShipPrefixStateResp { seq_id, ok: res.ok }) {
                    crate::log_warn!("[{:?}] PD ship-prefix response send failed: {e}", self.role);
                }
            }
            (PdRole::Client, TransferMessage::ShipPrefixStateResp { seq_id, ok }) => {
                // The east-west leg-1 answer (take-once at the D's relay).
                ship_prefix_resps.lock().unwrap_or_else(|e| e.into_inner()).insert(seq_id, ok);
            }
            // The awareness-gate NACK (the P held a `needs_state` prefill for
            // its package past the gate window): the D re-dispatches.
            (PdRole::Client, TransferMessage::PrefillNack { seq_id }) => {
                nacks.lock().unwrap_or_else(|e| e.into_inner()).insert(seq_id);
            }
            (PdRole::Server, TransferMessage::ShipPrefixStateResp { .. }) => {}
            (PdRole::Server, TransferMessage::PrefillNack { .. }) => {}
            (PdRole::Client, TransferMessage::ShipPrefixState { .. }) => {}
            // Unknown variants (the mixed-version peers): warn + drop.
            _ => {
                if self.rank == 0 {
                    crate::log_warn!("[{:?}] PD comm: unhandled message dropped", self.role);
                }
            }
        }
    }

    /// Deserialize a reassembled bulk payload and land it in the same maps the
    /// old monolithic `TransferKvCache` / `ShipState` arms populated, so the
    /// downstream take-once consumers (`take_shipped_state`, `receive_kvcache`)
    /// are unchanged.
    fn dispatch_reassembled(
        &self,
        header: StateStreamHeader,
        payload: Vec<u8>,
        finished_data: &Arc<RwLock<HashMap<usize, FinishedPrefillData>>>,
        shipped_state: &Arc<RwLock<HashMap<usize, SwapState>>>,
    ) {
        match header.kind {
            StreamKind::SwapState => match rmp_serde::from_slice::<SwapState>(&payload) {
                Ok(state) => {
                    if self.rank == 0 {
                        crate::log_info!(
                            "PD [{:?}] reassembled ShipState seq={} ({} bytes, delta_start={}, {} kv + {} gdn blobs)",
                            self.role,
                            header.seq_id,
                            payload.len(),
                            state.delta_start,
                            state.kv_blobs.len(),
                            state.gdn_blobs.len(),
                        );
                    }
                    shipped_state.write().insert(header.seq_id, state);
                }
                Err(e) => crate::log_error!(
                    "[{:?} Rank {}] ShipState stream reassemble failed: {}",
                    self.role,
                    self.rank,
                    e
                ),
            },
            StreamKind::KvReturn => match rmp_serde::from_slice::<FinishedPrefillData>(&payload) {
                Ok(data) => {
                    if self.rank == 0 {
                        crate::log_info!(
                            "PD [{:?}] reassembled KvCache seq={} ({} bytes)",
                            self.role,
                            header.seq_id,
                            payload.len(),
                        );
                    }
                    finished_data.write().insert(data.seq_id, data);
                }
                Err(e) => crate::log_error!(
                    "[{:?} Rank {}] KvReturn stream reassemble failed: {}",
                    self.role,
                    self.rank,
                    e
                ),
            },
            StreamKind::Generic => crate::log_warn!(
                "[{:?} Rank {}] Unhandled stream kind for seq {}",
                self.role,
                self.rank,
                header.seq_id
            ),
        }
    }
}

/// Generic, standardized function to send a message.
/// Uses a 4-byte LE length prefix followed by MsgPack data.
fn send_message_generic(stream: &mut (impl Read + Write), msg: &TransferMessage) -> Result<bool> {
    let serialized: Vec<u8> = rmp_serde::to_vec(msg).map_err(candle_core::Error::wrap)?;
    let len = serialized.len() as u32;
    stream.write_all(&len.to_le_bytes())?;
    stream.write_all(&serialized)?;
    stream.flush()?;
    Ok(true)
}

/// Generic, standardized function to receive a message.
/// Reads a 4-byte LE length prefix then MsgPack data.
fn receive_message_generic(stream: &mut (impl Read + Write)) -> Result<TransferMessage> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;

    if len > MAX_FRAME_BYTES {
        // Per-frame garbage guard. Bulk state now streams as raw
        // `[4B len][bytes]` spans read directly by the stream path (bypassing
        // this guard); a single msgpack frame above this cap is corrupt or
        // malicious, never a legitimate control message or stream header.
        candle_core::bail!("Message size too large: {} bytes", len);
    }

    let mut msg_buf = vec![0u8; len];
    stream.read_exact(&mut msg_buf)?;

    let msg = rmp_serde::from_slice::<TransferMessage>(&msg_buf).map_err(candle_core::Error::wrap)?;
    Ok(msg)
}
