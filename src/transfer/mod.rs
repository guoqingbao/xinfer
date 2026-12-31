// src/core/transfer/mod.rs
use crate::core::scheduler::{PD_LOCAL_PREFILL_NEW_TOKEN_THRESHOLD, PD_PREFILL_TRANSFER_NUM_TOKEN_THRESHOLD};
use crate::core::sequence::Sequence;
use crate::runner::SerializableDType;
use crate::transfer::comm::Communicator;
use crate::utils::env::{pd_debug, pd_dispatch_probe_ms, pd_ew_gain, pd_max_local_prefill_tokens, pd_ready_threshold_ms};
use candle_core::{DType, Result, Tensor, WithDType};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::AtomicBool;

/// A raw byte payload that serializes compactly via `serialize_bytes` (the bin
/// form) rather than as a MsgPack integer array (~50% overhead on random data).
/// Deserializes from either a byte string or a legacy integer sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawBytes(pub Vec<u8>);

impl RawBytes {
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
    pub fn into_inner(self) -> Vec<u8> {
        self.0
    }
}

impl From<Vec<u8>> for RawBytes {
    fn from(v: Vec<u8>) -> Self {
        Self(v)
    }
}

impl AsRef<[u8]> for RawBytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Serialize for RawBytes {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_bytes(&self.0)
    }
}

impl<'de> Deserialize<'de> for RawBytes {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = RawBytes;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a byte string or a byte sequence")
            }
            fn visit_bytes<E>(self, v: &[u8]) -> std::result::Result<RawBytes, E>
            where
                E: serde::de::Error,
            {
                Ok(RawBytes(v.to_vec()))
            }
            fn visit_byte_buf<E>(self, v: Vec<u8>) -> std::result::Result<RawBytes, E>
            where
                E: serde::de::Error,
            {
                Ok(RawBytes(v))
            }
            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<RawBytes, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut out = Vec::new();
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(RawBytes(out))
            }
        }
        deserializer.deserialize_bytes(V)
    }
}
use std::sync::Arc;
use std::thread::JoinHandle;
mod comm;
pub mod swap;
pub mod stream;
pub use stream::{
    DataPath, StateStreamHeader, StreamKind, StreamReassembler, DEFAULT_SEGMENT_BYTES,
    MAX_FRAME_BYTES,
};

#[cfg(feature = "cuda")]
mod cuda_remote;
#[cfg(feature = "cuda")]
use candle_core::cuda_backend::CudaDType as MsgDtype;
#[cfg(feature = "python")]
use pyo3::pyclass;
use std::time::{SystemTime, UNIX_EPOCH};
#[cfg(not(feature = "cuda"))]
use Sized as MsgDtype;

/// Defines the role of the current inference engine instance.
#[cfg_attr(feature = "python", pyclass)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum PdRole {
    /// The main instance, handles decoding and orchestrates prefills.
    Client = 1,
    /// A worker instance, dedicated to executing prefills.
    Server = 2,
}

/// The mechanism used to transfer KV cache data.
#[cfg_attr(feature = "python", pyclass)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum PdMethod {
    /// Use CUDA IPC handles for D2D transfer (fastest, local machine only).
    LocalIpc = 1,
    /// Use TCP for remote transfer (inter-machine).
    RemoteTcp = 2,
}

#[cfg(not(feature = "python"))]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PdConfig {
    /// Is this instance a Client or a PDServer?
    pub role: PdRole,
    /// The chosen transfer method.
    pub method: PdMethod,
    // The network address for the PD Server or client to listen on/connect to (e.g., "0.0.0.0:9000")
    pub url: Option<String>,
    /// The D-side list of prefiller endpoints (the multi-prefiller pool). When empty, the
    /// single `url` is used (the prior 1:1 behavior). Each entry is a prefiller's address.
    #[serde(default)]
    pub prefiller_urls: Vec<String>,
}

/// Configuration for the Transfer sub-system.
#[cfg(feature = "python")]
#[pyclass]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PdConfig {
    /// Is this instance a Client or a PDServer?
    #[pyo3(get, set)]
    pub role: PdRole,
    /// The chosen transfer method.
    #[pyo3(get, set)]
    pub method: PdMethod,
    // The network address for the PD Server or client to listen on/connect to (e.g., "0.0.0.0:9000")
    #[pyo3(get, set)]
    pub url: Option<String>,
    /// The D-side list of prefiller endpoints (the multi-prefiller pool).
    #[pyo3(get, set)]
    #[serde(default)]
    pub prefiller_urls: Vec<String>,
}

/// Serializable handle for a CUDA IPC memory region.
/// This is a wrapper around the `cudaIpcMemHandle_t` struct.
#[cfg(target_arch = "aarch64")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CudaIpcMemHandle(Vec<u8>, Vec<usize>, SerializableDType); // Simplified as bytes. See cuda.rs for real impl.
#[cfg(not(target_arch = "aarch64"))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CudaIpcMemHandle(Vec<i8>, Vec<usize>, SerializableDType); // Simplified as bytes. See cuda.rs for real impl.

/// TurboQuant buffer handles for a single layer (IPC path).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TqLayerIpcHandles {
    pub k_absmax: Option<CudaIpcMemHandle>,
    pub k_quant: Option<CudaIpcMemHandle>,
    pub v_absmax: CudaIpcMemHandle,
    pub v_quant: CudaIpcMemHandle,
}

/// TurboQuant buffer data for a single layer (TCP path).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TqLayerTcpData {
    pub k_absmax: Option<RawBytes>,
    pub k_quant: Option<RawBytes>,
    pub v_absmax: RawBytes,
    pub v_quant: RawBytes,
}

/// A handle abstracting *how* to get the KV cache data.
/// This is serialized and sent from the PDServer to the Client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum KVTransferHandle {
    /// For local D2D copy. Contains IPC handles for all layers' K/V tensors.
    LocalIpc {
        /// `Vec` is over `num_layers`. Each `(k, v)` is an IPC handle.
        /// These handles are specific to the server's *rank*.
        layer_handles: Vec<(CudaIpcMemHandle, CudaIpcMemHandle)>,
        /// The *server's* GPU block IDs that contain the data for this sequence.
        server_block_ids: Vec<u32>,
        /// TurboQuant buffer IPC handles (one per layer). Present when TQ is active.
        tq_layer_handles: Option<Vec<TqLayerIpcHandles>>,
        /// The GDN (hybrid-mamba) state as linearized pool ranges. Present for hybrid models.
        gdn_state: Option<GdnStateRef>,
        /// The GDN range bytes (the socket host-bounce fallback). One blob per range.
        gdn_range_blobs: Option<Vec<KvTensorBlob>>,
    },
    /// For remote HtoD copy. Contains the raw KV cache data.
    RemoteTcp {
        /// Raw bytes of the KV cache data, copied block-by-block from the server's CPU.
        /// `Vec` is over `num_layers`. `(k_bytes, v_bytes)`.
        /// The inner `RawBytes` (msgpack bin form) contains all blocks for that
        /// layer, concatenated - compact, unlike a `Vec<u8>` u8-array encoding.
        layer_data: Vec<(RawBytes, RawBytes)>,
        /// The number of blocks (tokens) in the sequence.
        num_blocks: usize,
        /// TurboQuant buffer data (one per layer). Present when TQ is active.
        tq_layer_data: Option<Vec<TqLayerTcpData>>,
        /// The GDN (hybrid-mamba) state as linearized pool ranges. Present for hybrid models.
        gdn_state: Option<GdnStateRef>,
        /// The GDN range bytes (the socket host-bounce; RemoteTcp always carries them).
        gdn_range_blobs: Option<Vec<KvTensorBlob>>,
    },
}

/// Data sent from the PDServer to the Client upon prefill completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinishedPrefillData {
    pub seq_id: usize,
    pub first_token: u32,
    pub transfer_handle: KVTransferHandle,
    pub sending_time: usize,
    /// Prefix-cache hit length recorded on the prefill server. Restored onto
    /// the decode-side seq so `Usage.prompt_tokens_details.cached_tokens`
    /// reports the right value across PD.
    pub num_cached_tokens: usize,
    /// The P-side prefill wall (ms, the `prefill_start_ms` -> the ship time).
    pub prefill_ms: u64,
}

/// Messages for communication between Client and PDServer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TransferMessage {
    /// Client -> Server: Request to prefill a new sequence.
    TransferPrefill(crate::runner::TransferPrefillPayload),
    AvailableTokenResponse(usize),
    /// Segmented state stream: the descriptor frame (first on the wire). The
    /// bulk `TransferKvCache` (P->D KV return) and `ShipState` (D->P package)
    /// payloads travel as this header followed by N raw `[4B len][bytes]`
    /// spans (the data plane) - not as msgpack frames.
    StateStreamHeader(StateStreamHeader),
    // Client -> Server: Request to release prefill kvcache
    ReleaseKvCache(usize),
    /// Client -> Server: probe this prefiller's prefix-residence + free capacity.
    Probe { probe_id: u64, prefix_tokens: Vec<u32> },
    /// Server -> Client: the P's dispatch signal answering a `Probe`.
    /// `remaining_tokens` + `prefill_tps` are the P's load signals (how much work
    /// is left in its running seqs + the measured prefill rate) for the
    /// next-most-ready ranking; `#[serde(default)]` keeps older peers decodable.
    ProbeResp {
        probe_id: u64,
        prefix_match_tokens: usize,
        free_kv_tokens: usize,
        free_gdn_slots: usize,
        busy_seqs: usize,
        busy_tokens: usize,
        #[serde(default)]
        remaining_tokens: usize,
        #[serde(default)]
        prefill_tps: f32,
    },
    /// Both -> Both: the capability + shape handshake (sent on every
    /// (re)connect; the D's pool marks a peer dispatch-eligible only after
    /// this + a fresh probe answer).
    RegisterMsg { info: RegisterInfo },
    /// Client -> Server: the east-west control (leg 1): "ship me the state of
    /// your cached prefix for this seq" (the D relays the holder's package to
    /// the target prefiller; the P's master supplies the block indices, the
    /// P's runner builds the package from its own caches).
    ShipPrefixState { seq_id: u64, prefix_tokens: Vec<u32> },
    /// Server -> Client: the east-west leg 1 answer (`ok`: the package is in
    /// flight on this stream; not ok: the state is not shippable there).
    ShipPrefixStateResp { seq_id: u64, ok: bool },
    /// Server -> Client: the awareness-gate NACK (the `needs_state` prefill
    /// never received its package within the gate window; the D re-dispatches).
    PrefillNack { seq_id: u64 },
}

/// The state package source (who holds the prefix state the target needs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShipSource {
    /// The D's own cache (the north-south ship).
    D,
    /// A prefiller's cache, relayed through the D (the east-west ship).
    Prefiller(usize),
}

/// The east-west leg-1 result (the P's answer to `ShipPrefixState`): the
/// cached-prefix block indices the P's runner will ship (the package follows
/// on the PD channel as `ShipState`), or `ok=false` (the state is not
/// shippable there; the D degrades to a no-ship dispatch).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct ShipPrefixResult {
    pub ok: bool,
    pub cached_blocks: Vec<u32>,
    pub prefix_len: usize,
}

/// The ship instruction that accompanies a `Target` dispatch: the package
/// covers tokens `[delta_start, delta_end)` (the target already holds
/// `[0, delta_start)`; the GDN state is the holder's, wholesale at
/// `delta_end`; the target then prefills only `[delta_end, L)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShipInstruction {
    pub from: ShipSource,
    pub delta_start: usize,
    pub delta_end: usize,
}

/// The dispatch decision (the instant weighing of the fresh probe round + the
/// D's own signals; `Queue` is the master's admission backpressure, the only
/// wait in the design - no per-request wait loops).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchDecision {
    /// The D prefills locally (the reason distinguishes the case:
    /// `no_transfer_gate`, `served_local`, `local_delta`, `local_escape`,
    /// `all_down`).
    Local { reason: &'static str },
    /// Nothing can serve the request right now: hold it in the D's waiting
    /// queue (re-probe on the next admission tick: `all_down`,
    /// `no_capable_peer`, `all_busy`, `all_peers_busy`).
    Queue { reason: &'static str },
    /// Dispatch to the peer, shipping the state package first when `ship` is
    /// set (the target is `needs_state`-aware and gates its prefill on it).
    Target {
        peer: usize,
        reason: &'static str,
        ship: Option<ShipInstruction>,
    },
}

/// The prefiller's dispatch signal: the prefix-residence + headroom + load for
/// one request's prefix. Pure data, no logic.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProbeAnswer {
    pub prefix_match_tokens: usize,
    pub free_kv_tokens: usize,
    pub free_gdn_slots: usize,
    pub busy_seqs: usize,
    pub busy_tokens: usize,
    /// The work left in the P's RUNNING seqs (sum of the per-seq prefill
    /// remainder): the "how much is left in them" load signal.
    #[serde(default)]
    pub remaining_tokens: usize,
    /// The P's measured prefill rate (tokens/s, the EMA over prefill steps;
    /// 0.0 until the first measured step): the "rate of prefill" load signal.
    #[serde(default)]
    pub prefill_tps: f32,
}

/// The correlated probe answer (the D-side freshness check): the `probe_id`
/// echoes the `Probe` that produced it, so a dispatch round can distinguish a
/// FRESH answer from a stale one (the fire-and-forget responses race the sends).
#[derive(Debug, Clone, Copy)]
pub struct ProbeSnapshot {
    pub probe_id: u64,
    pub answer: ProbeAnswer,
    pub at: std::time::Instant,
}

/// The model capability + shape signature (the typed handshake).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSignature {
    pub model_type: crate::utils::config::ModelType,
    pub kv_dtype: crate::utils::config::KvCacheDtype,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub hidden_size: usize,
    pub is_hybrid_mamba: bool,
}

/// The capability + shape handshake (the Register message payload).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterInfo {
    pub model_sig: ModelSignature,
    pub data_plane: u8,
}

/// The typed handshake message (both directions, sent on every (re)connect):
/// the peer's capability + shape signature. The D's pool marks a peer
/// handshaked when this arrives; a peer that never handshakes (or re-connects
/// and re-handshakes) is not dispatch-eligible.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterMsg {
    pub info: RegisterInfo,
}

/// The multi-prefiller pool (the D-side router over N prefiller peers).
pub struct PrefillerPool {
    peers: Vec<Arc<Transfer>>,
    affinity: Mutex<HashMap<usize, usize>>,
    rr: std::sync::atomic::AtomicUsize,
    /// The per-peer probe id source (the correlation: the round's answers are
    /// matched against the ids it sent).
    probe_counter: std::sync::atomic::AtomicU64,
}

impl PrefillerPool {
    pub fn new(peers: Vec<Arc<Transfer>>) -> Self {
        Self { peers, affinity: Mutex::new(HashMap::new()), rr: std::sync::atomic::AtomicUsize::new(0), probe_counter: std::sync::atomic::AtomicU64::new(1) }
    }
    pub fn peers(&self) -> &[Arc<Transfer>] { &self.peers }
    pub fn len(&self) -> usize { self.peers.len() }
    pub fn is_empty(&self) -> bool { self.peers.is_empty() }
    pub fn peer(&self, i: usize) -> &Arc<Transfer> { &self.peers[i] }
    pub fn affinity(&self, seq_id: usize) -> Option<usize> { self.affinity.lock().get(&seq_id).copied() }

    /// Fire a bounded probe round and return the FRESH per-peer answers.
    ///
    /// Every connected+registered peer gets a `Probe` with a unique id; the
    /// round then polls the correlated `last_probe` snapshots until each peer
    /// answered THIS round's id or the budget (ms) expires. The decision
    /// consumes only fresh values (a stale answer is treated as no answer).
    /// The budget is the per-decision bound (`pd_dispatch_probe_ms`): dispatch
    /// runs under the D's engine write lock, so this - not the liveness budget
    /// - caps the decision's wait.
    fn probe_round(&self, prefix: &[u32], budget_ms: u64) -> Vec<Option<ProbeAnswer>> {
        let n = self.peers.len();
        let mut sent: Vec<Option<u64>> = vec![None; n];
        for (i, peer) in self.peers.iter().enumerate() {
            if !peer.is_connected() || !peer.is_registered() {
                continue;
            }
            let id = self.probe_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if peer.send_probe(id, prefix).is_ok() {
                sent[i] = Some(id);
            }
        }
        let pending = sent.iter().filter(|s| s.is_some()).count();
        if pending == 0 {
            return vec![None; n];
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(budget_ms);
        loop {
            let mut fresh: Vec<Option<ProbeAnswer>> = vec![None; n];
            let mut missing = 0;
            for (i, peer) in self.peers.iter().enumerate() {
                if let Some(id) = sent[i] {
                    if let Some(snap) = peer.last_probe_snapshot() {
                        if snap.probe_id == id {
                            fresh[i] = Some(snap.answer);
                        } else {
                            missing += 1;
                        }
                    } else {
                        missing += 1;
                    }
                }
            }
            if missing == 0 || std::time::Instant::now() >= deadline {
                return fresh;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }

    /// The instant dispatch decision (the FSM): one bounded probe round, then
    /// the pure weighing (`decide`) of the fresh per-peer signals + the D's
    /// own residence. The round is bounded by `pd_dispatch_probe_ms` (the
    /// decision runs under the D's engine write lock); a peer without a fresh
    /// answer this round is excluded from the decision only (not
    /// sticky-offline while its connection + handshake stand).
    pub fn dispatch(&self, seq_id: usize, prefix_tokens: &[u32], request_len: usize, d_residence: usize) -> DispatchDecision {
        // The bounded probe round (fresh values only).
        let fresh = self.probe_round(prefix_tokens, pd_dispatch_probe_ms());
        // The ONLINE peers (connected + handshaked + a fresh answer this
        // round) with their signals; a missing answer drops the peer for
        // this decision only.
        let mut online: Vec<PeerSig> = Vec::new();
        // The parallel original-pool indices: `decide` works on the filtered
        // vector (its `Target.peer` is a position WITHIN it); the dispatch
        // maps the result back to the pool's peer indices (the ship target,
        // the EW holder, and the affinity record are all pool-indexed).
        let mut online_orig: Vec<usize> = Vec::new();
        for (i, ans) in fresh.iter().enumerate() {
            let Some(ans) = ans.as_ref() else { continue };
            let peer = &self.peers[i];
            if !(peer.is_connected() && peer.is_registered()) {
                continue;
            }
            online.push(PeerSig {
                res: ans.prefix_match_tokens,
                free_kv: ans.free_kv_tokens,
                free_gdn: ans.free_gdn_slots,
                hybrid: peer.peer_model_signature().map_or(true, |sig| sig.is_hybrid_mamba),
                remaining: ans.remaining_tokens,
                tps: ans.prefill_tps,
            });
            online_orig.push(i);
        }
        if pd_debug() {
            let peers_txt: Vec<String> = (0..self.peers.len())
                .map(|i| {
                    let p = &self.peers[i];
                    format!(
                        "P{}[conn={} reg={} fresh={} res={} rem={} tps={:.0} kv={} gdn={}]",
                        i, p.is_connected(), p.is_registered(),
                        fresh[i].is_some(),
                        fresh[i].as_ref().map(|a| a.prefix_match_tokens).unwrap_or(0),
                        fresh[i].as_ref().map(|a| a.remaining_tokens).unwrap_or(0),
                        fresh[i].as_ref().map(|a| a.prefill_tps).unwrap_or(0.0),
                        fresh[i].as_ref().map(|a| a.free_kv_tokens).unwrap_or(0),
                        fresh[i].as_ref().map(|a| a.free_gdn_slots).unwrap_or(0),
                    )
                })
                .collect();
            crate::log_info!(
                "[disag-pd] dispatch: seq={} L={} r_D={} online={} peers: {}",
                seq_id, request_len, d_residence, online.len(), peers_txt.join(" "),
            );
        }
        let affinity = self.affinity.lock().get(&seq_id).copied();
        let rr = self.rr.load(std::sync::atomic::Ordering::Relaxed);
        let decision = decide(
            &online,
            d_residence,
            request_len,
            pd_max_local_prefill_tokens(),
            pd_ready_threshold_ms(),
            pd_ew_gain(),
            affinity,
            rr,
        );
        // The remap back to the pool's peer indices (the ship target, the EW
        // holder source, and the affinity record are all pool-indexed).
        let map = |filtered: usize| -> usize {
            *online_orig.get(filtered).unwrap_or(&filtered)
        };
        let decision = match decision {
            DispatchDecision::Target { peer, reason, ship } => DispatchDecision::Target {
                peer: map(peer),
                reason,
                ship: ship.map(|s| match s.from {
                    ShipSource::Prefiller(h) => ShipInstruction {
                        from: ShipSource::Prefiller(map(h)),
                        delta_start: s.delta_start,
                        delta_end: s.delta_end,
                    },
                    from => ShipInstruction { from, delta_start: s.delta_start, delta_end: s.delta_end },
                }),
            },
            other => other,
        };
        if let DispatchDecision::Target { peer, .. } = &decision {
            self.affinity.lock().insert(seq_id, *peer);
        }
        self.rr.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        decision
    }
}

/// The per-peer snapshot the decision weighs (the fresh probe answer + the
/// peer's capability signature).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PeerSig {
    pub res: usize,
    pub free_kv: usize,
    pub free_gdn: usize,
    pub hybrid: bool,
    pub remaining: usize,
    pub tps: f32,
}

/// The pure dispatch decision core (the FSM's weighing, testable in
/// isolation): `peers` are the ONLINE peers (connected + handshaked + a
/// fresh probe answer this round) with their signals; `d_residence` is the
/// D's own `r_D` (the D is a first-class candidate - the residence may be on
/// itself). The env statics are parameters (the tests drive them directly).
pub fn decide(
    peers: &[PeerSig],
    d_residence: usize,
    request_len: usize,
    budget: usize,
    ready_threshold_ms: u64,
    ew_gain: f32,
    affinity: Option<usize>,
    rr: usize,
) -> DispatchDecision {
    let len = request_len;
    // --- Pre-gates (no probe needed) ---
    if len < PD_PREFILL_TRANSFER_NUM_TOKEN_THRESHOLD {
        return DispatchDecision::Local { reason: "no_transfer_gate" };
    }
    if d_residence > 0 && len.saturating_sub(d_residence) < PD_LOCAL_PREFILL_NEW_TOKEN_THRESHOLD {
        return DispatchDecision::Local { reason: "served_local" };
    }
    let ready_thr = ready_threshold_ms as f64;
    #[derive(Clone, Copy)]
    struct Cand {
        i: Option<usize>, // None = the D itself
        res: usize,
        free_kv: usize,
        free_gdn: usize,
        hybrid: bool,
        eta_ms: f64,
    }
    let cands: Vec<Cand> = peers
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let eta_ms = if p.remaining == 0 {
                0.0
            } else {
                p.remaining as f64 * 1000.0 / (p.tps as f64).max(1.0)
            };
            Cand { i: Some(i), res: p.res, free_kv: p.free_kv, free_gdn: p.free_gdn, hybrid: p.hybrid, eta_ms }
        })
        .collect();
        let d_ready = len.saturating_sub(d_residence) <= budget;
    // R2: no online peer at all (none connected / none handshaked / no fresh
    // answer this round): the D escape or the queue.
    if cands.is_empty() {
        if d_ready {
            return DispatchDecision::Local { reason: "all_down" };
        }
        return DispatchDecision::Queue { reason: "all_down" };
    }
 // The per-candidate readiness (work it would do + the ETA + the headroom).
    let ready = |c: &Cand, work: usize| -> bool {
        if c.i.is_none() {
            return d_ready;
        }
        c.eta_ms <= ready_thr && c.free_kv >= work + 1 && (!c.hybrid || c.free_gdn >= 1)
    };
    let d_cand = Cand { i: None, res: d_residence, free_kv: usize::MAX, free_gdn: usize::MAX, hybrid: false, eta_ms: 0.0 };

    let all: Vec<Cand> = std::iter::once(d_cand).chain(cands.iter().cloned()).collect();
    let m_res = all.iter().map(|c| c.res).max().unwrap_or(0);
    let max_set: Vec<Cand> = all.iter().filter(|c| c.res == m_res).cloned().collect();

    // Pick the best candidate within a set: ready first, then min-ETA,
    // then affinity, then RR. `work_override` is the per-candidate prefill
    // work when the set is evaluated under a fixed work (the ship case:
    // the target's work is the SHIPPED delta, not its own); `None` uses
    // each candidate's own `L - res`.
    let pick = |set: &[Cand], work_override: Option<usize>| -> Option<Cand> {
        let ready_set: Vec<Cand> = set
            .iter()
            .cloned()
            .filter(|c| ready(c, work_override.unwrap_or_else(|| len.saturating_sub(c.res))))
            .collect();
        if ready_set.is_empty() {
            return None;
        }
        let top_res = ready_set.iter().map(|c| c.res).max().unwrap();
        let res_tied: Vec<Cand> = ready_set.into_iter().filter(|c| c.res == top_res).collect();
        let best_eta = res_tied.iter().map(|c| c.eta_ms).fold(f64::INFINITY, f64::min);
        let eta_tied: Vec<Cand> = res_tied.into_iter().filter(|c| (c.eta_ms - best_eta).abs() < 1e-9).collect();
        if let Some(a) = affinity {
            if let Some(hit) = eta_tied.iter().find(|c| c.i == Some(a)) {
                return Some(*hit);
            }
        }
        let rr_pos = rr % eta_tied.len().max(1);
        eta_tied.get(rr_pos).cloned()
    };

    if max_set.iter().any(|c| c.i.is_some()) {
        // --- A P holds the max residence (the tie incl. D prefers the P) ---
        let max_peers: Vec<Cand> = max_set.iter().filter(|c| c.i.is_some()).cloned().collect();
        if let Some(p) = pick(&max_peers, None) {
            // The residence holder is ready: dispatch directly (it prefills its delta).
            return DispatchDecision::Target { peer: p.i.unwrap(), reason: "direct", ship: None };
        }
        // The residence holder is NOT ready: the next-most-ready worker.
        let others: Vec<Cand> = all.iter().filter(|c| c.res < m_res).cloned().collect();
        if let Some(q) = pick(&others, None) {
            if q.i.is_none() {
                if d_ready {
                    return DispatchDecision::Local { reason: "local_escape" };
                }
                return DispatchDecision::Queue { reason: "all_peers_busy" };
            }
            let qi = q.i.unwrap();
            let q_res = q.res;
            // The ship-source precedence: the stuck max-holder P_h first
            // (east-west, via the D relay) when its lead justifies the ship;
            // else the D's own north-south ship; else no ship.
            let h: Option<&Cand> = cands.iter().find(|c| c.res == m_res);
            if let Some(h) = h {
                let hi = h.i.unwrap();
                if hi != qi && h.res > d_residence && (h.res >= (q_res as f32 * ew_gain) as usize || (q_res == 0 && h.res > 0)) {
                    return DispatchDecision::Target {
                        peer: qi,
                        reason: "ew_ship",
                        ship: Some(ShipInstruction { from: ShipSource::Prefiller(hi), delta_start: q_res, delta_end: h.res }),
                    };
                }
            }
            if d_residence > q_res {
                return DispatchDecision::Target {
                    peer: qi,
                    reason: "next_most_ready_ship_ns",
                    ship: Some(ShipInstruction { from: ShipSource::D, delta_start: q_res, delta_end: d_residence }),
                };
            }
            return DispatchDecision::Target { peer: qi, reason: "next_most_ready", ship: None };
        }
        // No next-most-ready peer: the D escape or the queue.
        if d_ready {
            return DispatchDecision::Local { reason: "local_escape" };
        }
        return DispatchDecision::Queue { reason: "all_busy" };
    }

    // --- The D holds the max residence (alone) ---
    let d = len.saturating_sub(d_residence);
    if d <= budget {
        return DispatchDecision::Local { reason: "local_delta" };
    }
    // Delta-only ship: the target prefills the D's delta; the D ships the
    // state package first (the target is `needs_state`-aware).
    let capable: Vec<Cand> = cands.iter().filter(|c| ready(c, d)).cloned().collect();
    if let Some(t) = pick(&capable, Some(d)) {
        if t.i.is_some() {
            let ti = t.i.unwrap();
            return DispatchDecision::Target {
                peer: ti,
                reason: "ship_delta_ns",
                ship: Some(ShipInstruction { from: ShipSource::D, delta_start: t.res, delta_end: d_residence }),
            };
        }
    }
    DispatchDecision::Queue { reason: "no_capable_peer" }
}

/// The main Transfer struct that orchestrates PD disaggregation.
#[allow(dead_code)]
pub struct Transfer {
    config: PdConfig,
    /// (Client-side) Holds completed prefill data from the server.
    finished_data: Arc<RwLock<HashMap<usize, FinishedPrefillData>>>,
    /// (Server-side) Holds incoming prefill requests from the client.
    pending_prefills: Arc<Mutex<VecDeque<(Sequence, bool)>>>,
    /// (Server-side) Holds sequences that kvcache unreleased
    server_tasks: Arc<RwLock<Vec<usize>>>,
    /// (Server-side) The decoder's shipped state, keyed by seq_id. Take-once.
    shipped_state: Arc<RwLock<HashMap<usize, swap::SwapState>>>,
    /// (Server-side) The probe provider (the engine-registered callback into the scheduler).
    probe_fn: Arc<RwLock<Option<Arc<dyn Fn(&[u32]) -> ProbeAnswer + Send + Sync>>>>,
    /// (Client-side) The peer's last probe answer (the correlated, fresh dispatch signal).
    last_probe: Arc<std::sync::Mutex<Option<ProbeSnapshot>>>,
    available_tokens: Arc<RwLock<usize>>,
    /// The D-side NACK set (the P's awareness-gate NACKs; the re-dispatch signal).
    nacks: Arc<std::sync::Mutex<std::collections::HashSet<u64>>>,
    /// (Client) The east-west leg-1 answers (the P's `ShipPrefixStateResp`,
    /// take-once per seq).
    ship_prefix_resps: Arc<std::sync::Mutex<std::collections::HashMap<u64, bool>>>,
    /// (Server) The east-west bridge (the runner-registered callback into the
    /// master's block manager over the probe socket; the pkg build happens in
    /// the runner, this supplies the indices).
    ship_prefix_fn: Arc<RwLock<Option<Arc<dyn Fn(u64, &[u32]) -> ShipPrefixResult + Send + Sync>>>>,
    /// Handle to the background communication thread.
    comm_handle: Option<JoinHandle<()>>,
    rank: usize,
    communicator: Communicator,
}

impl Transfer {
    /// Creates a new Transfer instance and starts its communication thread.
    pub fn new(
        config: PdConfig,
        rank: usize,
        model_loaded: Arc<AtomicBool>,
        stop_flag: Arc<AtomicBool>,
    ) -> Result<Self> {
        let finished_data = Arc::new(RwLock::new(HashMap::new()));
        let pending_prefills: Arc<Mutex<VecDeque<(Sequence, bool)>>> = Arc::new(Mutex::new(VecDeque::new()));
        let server_tasks = Arc::new(RwLock::new(Vec::new()));
        let shipped_state = Arc::new(RwLock::new(HashMap::new()));
        let probe_fn: Arc<RwLock<Option<Arc<dyn Fn(&[u32]) -> ProbeAnswer + Send + Sync>>>> = Arc::new(RwLock::new(None));
        let last_probe: Arc<std::sync::Mutex<Option<ProbeSnapshot>>> = Arc::new(std::sync::Mutex::new(None));
        let nacks: Arc<std::sync::Mutex<std::collections::HashSet<u64>>> = Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        let ship_prefix_resps: Arc<std::sync::Mutex<std::collections::HashMap<u64, bool>>> = Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
        let ship_prefix_fn: Arc<RwLock<Option<Arc<dyn Fn(u64, &[u32]) -> ShipPrefixResult + Send + Sync>>>> = Arc::new(RwLock::new(None));
        let available_tokens = Arc::new(RwLock::new(0));
        // Clone Arcs for the background thread
        let thread_finished_data = finished_data.clone();
        let thread_pending_prefills = pending_prefills.clone();
        let thread_server_tasks = server_tasks.clone();
        let thread_shipped_state = shipped_state.clone();
        let thread_probe_fn = probe_fn.clone();
        let thread_last_probe = last_probe.clone();
        let thread_ship_prefix_fn = ship_prefix_fn.clone();
        let thread_ship_prefix_resps = ship_prefix_resps.clone();
        let thread_nacks = nacks.clone();
        let thread_available_tokens = available_tokens.clone();

        let communicator = Communicator::new(config.clone(), config.role.clone(), rank);
        // Start the background communication thread
        let thread_comm = communicator.clone();
        let comm_handle = Some(std::thread::spawn(move || {
            thread_comm.run_listener_loop(
                thread_pending_prefills,
                thread_finished_data,
                thread_server_tasks,
                thread_shipped_state,
                thread_probe_fn,
                thread_last_probe,
                thread_ship_prefix_fn,
                thread_ship_prefix_resps,
                thread_nacks,
                thread_available_tokens,
                model_loaded,
                stop_flag,
            );
        }));

        Ok(Self {
            config,
            finished_data,
            pending_prefills,
            server_tasks,
            shipped_state,
            probe_fn,
            last_probe,
            nacks,
            ship_prefix_resps,
            ship_prefix_fn,
            comm_handle,
            rank,
            communicator,
            available_tokens,
        })
    }

    pub fn is_client(&self) -> bool {
        matches!(self.config.role, PdRole::Client)
    }

    pub fn is_server(&self) -> bool {
        matches!(self.config.role, PdRole::Server)
    }

    // --- Client-side API ---

    /// (Client) Sends a sequence to the PDServer for prefill. `needs_state`
    /// marks the awareness gate: the P must not start the prefill until its
    /// state package (the `ShipState`, sent first on this same in-order
    /// stream) has been absorbed. `d_cached_tokens` is the D's own residence
    /// for this prefix (the master-computed value, exact).
    pub fn transfer_prefill(&self, seq: &Sequence, needs_state: bool, d_cached_tokens: usize) -> Result<bool> {
        if !self.is_client() {
            return Ok(false);
        }
        let available_tokens = *self.available_tokens.read();
        if available_tokens != 0 && seq.len() + 1 > available_tokens {
            candle_core::bail!("PD Client: transfer prefill failed because prefill length {} > available tokens {} on PD Server", seq.len(), available_tokens);
        }
        self.communicator
            .send(&TransferMessage::TransferPrefill(crate::runner::TransferPrefillPayload {
                seq: seq.clone(),
                d_cached_blocks: Vec::new(),
                ship: needs_state,
                d_cached_tokens,
            }))
    }

    /// (Client) Checks if a specific prefill has finished.
    pub fn check_prefill_finished(&self, seq_id: usize) -> Result<bool> {
        Ok(self.finished_data.read().contains_key(&seq_id))
    }

    /// (Client) The GDN state reference for a finished prefill.
    pub fn gdn_state_ref(&self, seq_id: usize) -> Option<GdnStateRef> {
        let guard = self.finished_data.read();
        guard.get(&seq_id).and_then(|data| match &data.transfer_handle {
            KVTransferHandle::LocalIpc { gdn_state, .. } => gdn_state.clone(),
            KVTransferHandle::RemoteTcp { gdn_state, .. } => gdn_state.clone(),
        })
    }

    /// (Client) The GDN range blobs for a finished prefill.
    pub fn gdn_range_blobs(&self, seq_id: usize) -> Option<Vec<KvTensorBlob>> {
        let guard = self.finished_data.read();
        guard.get(&seq_id).and_then(|data| match &data.transfer_handle {
            KVTransferHandle::LocalIpc { gdn_range_blobs, .. } => gdn_range_blobs.clone(),
            KVTransferHandle::RemoteTcp { gdn_range_blobs, .. } => gdn_range_blobs.clone(),
        })
    }

    /// (Client) The received payload byte sizes for a seq.
    pub fn payload_bytes(&self, seq_id: usize) -> (usize, usize) {
        let guard = self.finished_data.read();
        let Some(data) = guard.get(&seq_id) else { return (0, 0); };
        match &data.transfer_handle {
            KVTransferHandle::RemoteTcp { layer_data, gdn_range_blobs, .. } => {
                let kv = layer_data.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>();
                let gdn = gdn_range_blobs.as_ref().map(|blobs| blobs.iter().map(|b| b.bytes.len()).sum::<usize>()).unwrap_or(0);
                (kv, gdn)
            }
            _ => (0, 0),
        }
    }

    /// (Client) The P-side prefill wall (ms) for a finished prefill.
    pub fn prefill_ms(&self, seq_id: usize) -> u64 {
        self.finished_data.read().get(&seq_id).map(|d| d.prefill_ms).unwrap_or(0)
    }

    /// (Client) Remove finished data for a seq after successful receive to avoid unbounded memory.
    pub fn cleanup_finished_data(&self, seq_id: usize) {
        self.finished_data.write().remove(&seq_id);
    }

    /// (Client) Receives the KV cache data and copies it into local GPU blocks.
    /// Returns `(success, first_token, sending_time, num_cached_tokens)`.
    #[allow(unused)]
    pub fn receive_kv_cache(
        &self,
        seq: &Sequence,
        local_gpu_cache: &Vec<(Tensor, Tensor)>,
    ) -> Result<(bool, u32, usize, usize, usize, usize, u64)> {
        let status = self.check_prefill_finished(seq.id)?;
        if crate::utils::env::disagpd_debug() {
            crate::log_info!("[disagpd] receive_kv_cache: seq={} check_prefill_finished={}", seq.id, status);
        }
        if !status {
            candle_core::bail!("Unable to receive kvcache from the PD server since this sequence is not prefill completed!")
        }

        fn read_data<T: WithDType + MsgDtype>(
            sf: &Transfer,
            seq: &Sequence,
            local_gpu_cache: &Vec<(Tensor, Tensor)>,
        ) -> Result<(bool, u32, usize, usize, usize, usize, u64)> {
            let local_gpu_ids = seq.block_table.clone();
            let local_device = local_gpu_cache[0].0.device();
            if crate::utils::env::disagpd_debug() {
                crate::log_info!("[disagpd] read_data: seq={} BEFORE finished_data read blocks={}", seq.id, local_gpu_ids.len());
            }

            let data_guard = sf.finished_data.read();
            let data = &data_guard.get(&seq.id).unwrap();
            let token = data.first_token;
            if crate::utils::env::disagpd_debug() {
                crate::log_info!("[disagpd] read_data: seq={} AFTER finished_data read transfer_handle={:?}", seq.id, std::mem::discriminant(&data.transfer_handle));
            }
            match &data.transfer_handle {
                KVTransferHandle::LocalIpc {
                    layer_handles,
                    server_block_ids,
                    tq_layer_handles,
                    ..
                } => {
                    let mapping: HashMap<usize, usize> = server_block_ids
                        .iter()
                        .zip(local_gpu_ids)
                        .map(|(server_id, local_id)| (*server_id as usize, local_id as usize))
                        .collect();

                    let tq_full = matches!(
                        attention_rs::get_turboquant_mode(),
                        Some(attention_rs::TurboquantMode::Turbo4)
                            | Some(attention_rs::TurboquantMode::Turbo3)
                    );
                    #[cfg(feature = "cuda")]
                    if !tq_full {
                        for (i, (k_handle, v_handle)) in layer_handles.iter().enumerate() {
                            if crate::utils::env::disagpd_debug() {
                                crate::log_info!("[disagpd] read_data: seq={} layer={} BEFORE open_ipc_handle", seq.id, i);
                            }
                            let remote_k_tensor =
                                cuda_remote::open_ipc_handle::<T>(k_handle, local_device)?;
                            let remote_v_tensor =
                                cuda_remote::open_ipc_handle::<T>(v_handle, local_device)?;
                            if crate::utils::env::disagpd_debug() {
                                crate::log_info!("[disagpd] read_data: seq={} layer={} AFTER open_ipc_handle BEFORE swap_blocks", seq.id, i);
                            }

                            attention_rs::cache::swap_blocks(
                                &remote_k_tensor,
                                &local_gpu_cache[i].0,
                                &mapping,
                            )?;
                            attention_rs::cache::swap_blocks(
                                &remote_v_tensor,
                                &local_gpu_cache[i].1,
                                &mapping,
                            )?;
                        }
                    }

                    #[cfg(feature = "cuda")]
                    if let Some(tq_handles) = tq_layer_handles {
                        for (layer_idx, tq_h) in tq_handles.iter().enumerate() {
                            attention_rs::with_turboquant_layer(layer_idx, |tq, _| -> Result<()> {
                                let remote_va =
                                    cuda_remote::open_ipc_handle_any(&tq_h.v_absmax, local_device)?;
                                let remote_vq =
                                    cuda_remote::open_ipc_handle_any(&tq_h.v_quant, local_device)?;
                                attention_rs::cache::swap_blocks(
                                    &remote_va,
                                    &tq.v_absmax,
                                    &mapping,
                                )?;
                                attention_rs::cache::swap_blocks(
                                    &remote_vq,
                                    &tq.v_quant,
                                    &mapping,
                                )?;

                                if let (Some(ka_handle), Some(local_ka)) =
                                    (&tq_h.k_absmax, &tq.k_absmax)
                                {
                                    let remote_ka =
                                        cuda_remote::open_ipc_handle_any(ka_handle, local_device)?;
                                    attention_rs::cache::swap_blocks(
                                        &remote_ka, local_ka, &mapping,
                                    )?;
                                }
                                if let (Some(kq_handle), Some(local_kq)) =
                                    (&tq_h.k_quant, &tq.k_quant)
                                {
                                    let remote_kq =
                                        cuda_remote::open_ipc_handle_any(kq_handle, local_device)?;
                                    attention_rs::cache::swap_blocks(
                                        &remote_kq, local_kq, &mapping,
                                    )?;
                                }
                                Ok(())
                            })
                            .transpose()?;
                        }
                    }
                }
                KVTransferHandle::RemoteTcp {
                    layer_data,
                    num_blocks,
                    tq_layer_data,
                    ..
                } => {
                    if local_gpu_ids.len() < *num_blocks {
                        candle_core::bail!("Not enough blocks allocated to receive KV cache");
                    }

                    let mapping: HashMap<usize, usize> = (0..*num_blocks)
                        .zip(local_gpu_ids)
                        .map(|(i, local_id)| (i, local_id as usize))
                        .collect();

                    let tq_full = matches!(
                        attention_rs::get_turboquant_mode(),
                        Some(attention_rs::TurboquantMode::Turbo4)
                            | Some(attention_rs::TurboquantMode::Turbo3)
                    );
                    if !tq_full {
                        for (i, (k_bytes, v_bytes)) in layer_data.into_iter().enumerate() {
                            let (local_k_cache, local_v_cache) = &local_gpu_cache[i];

                            let remote_k_tensor = super::transfer::bytes_to_cpu_tensor(
                                k_bytes.as_slice(),
                                *num_blocks,
                                local_k_cache,
                            )?;
                            let remote_v_tensor = super::transfer::bytes_to_cpu_tensor(
                                v_bytes.as_slice(),
                                *num_blocks,
                                local_v_cache,
                            )?;

                            attention_rs::cache::swap_blocks(
                                &remote_k_tensor,
                                &local_k_cache,
                                &mapping,
                            )?;
                            attention_rs::cache::swap_blocks(
                                &remote_v_tensor,
                                &local_v_cache,
                                &mapping,
                            )?;
                        }
                    }

                    if let Some(tq_data) = tq_layer_data {
                        for (layer_idx, tq_d) in tq_data.iter().enumerate() {
                            attention_rs::with_turboquant_layer(layer_idx, |tq, _| -> Result<()> {
                                let va_cpu = super::transfer::bytes_to_tq_cpu_tensor(
                                    tq_d.v_absmax.as_slice(),
                                    *num_blocks,
                                    &tq.v_absmax,
                                )?;
                                let vq_cpu = super::transfer::bytes_to_tq_cpu_tensor(
                                    tq_d.v_quant.as_slice(),
                                    *num_blocks,
                                    &tq.v_quant,
                                )?;
                                attention_rs::cache::swap_blocks(&va_cpu, &tq.v_absmax, &mapping)?;
                                attention_rs::cache::swap_blocks(&vq_cpu, &tq.v_quant, &mapping)?;

                                if let (Some(ka_bytes), Some(local_ka)) =
                                    (&tq_d.k_absmax, &tq.k_absmax)
                                {
                                    let ka_cpu = super::transfer::bytes_to_tq_cpu_tensor(
                                        ka_bytes.as_slice(),
                                        *num_blocks,
                                        local_ka,
                                    )?;
                                    attention_rs::cache::swap_blocks(&ka_cpu, local_ka, &mapping)?;
                                }
                                if let (Some(kq_bytes), Some(local_kq)) =
                                    (&tq_d.k_quant, &tq.k_quant)
                                {
                                    let kq_cpu = super::transfer::bytes_to_tq_cpu_tensor(
                                        kq_bytes.as_slice(),
                                        *num_blocks,
                                        local_kq,
                                    )?;
                                    attention_rs::cache::swap_blocks(&kq_cpu, local_kq, &mapping)?;
                                }
                                Ok(())
                            })
                            .transpose()?;
                        }
                    }
                }
            }
            let (kv_bytes, gdn_bytes) = {
                match &data.transfer_handle {
                    KVTransferHandle::RemoteTcp { layer_data, gdn_range_blobs, .. } => {
                        let kv = layer_data.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>();
                        let gdn = gdn_range_blobs.as_ref().map(|blobs| blobs.iter().map(|b| b.bytes.len()).sum::<usize>()).unwrap_or(0);
                        (kv, gdn)
                    }
                    _ => (0, 0),
                }
            };
            Ok((true, token, data.sending_time, data.num_cached_tokens, kv_bytes, gdn_bytes, data.prefill_ms))
        }

        let dtype = local_gpu_cache[0].0.dtype();
        let result = match dtype {
            DType::F16 => read_data::<half::f16>(&self, seq, local_gpu_cache),
            DType::BF16 => read_data::<half::bf16>(&self, seq, local_gpu_cache),
            DType::U8 => read_data::<u8>(&self, seq, local_gpu_cache),
            _ => candle_core::bail!("Invalid kvcache dtype!"),
        };
        self.cleanup_finished_data(seq.id);
        result
    }

    /// (Client) Notify the server to release kvcache
    pub fn release_remote_kvcache(&self, seq_id: usize) -> Result<bool> {
        self.communicator
            .send(&TransferMessage::ReleaseKvCache(seq_id))
    }

    /// The prefiller's endpoint URL (the operator-facing identity for routing).
    pub fn url(&self) -> Option<String> { self.config.url.clone() }

    /// (Client) The peer's last probe answer (the full dispatch signal).
    pub fn last_probe(&self) -> Option<ProbeAnswer> {
        self.last_probe_snapshot().map(|s| s.answer)
    }

    /// (Client) The correlated probe answer (the `probe_id` the D's dispatch
    /// round sent, so a fresh response is distinguishable from a stale one).
    pub fn last_probe_snapshot(&self) -> Option<ProbeSnapshot> {
        *self.last_probe.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// (Client) Whether the peer's connection is currently established.
    pub fn is_connected(&self) -> bool { self.communicator.is_connected() }

    /// (Client) Send a prefix-residence probe to this peer. Fire-and-forget.
    pub fn send_probe(&self, probe_id: u64, prefix_tokens: &[u32]) -> Result<bool> {
        self.communicator.send(&TransferMessage::Probe {
            probe_id,
            prefix_tokens: prefix_tokens.to_vec(),
        })
    }

    /// (Server) Register the probe provider (the engine's prefix-match + capacity callback).
    pub fn set_probe_fn(&self, fn_: Arc<dyn Fn(&[u32]) -> ProbeAnswer + Send + Sync>) {
        *self.probe_fn.write() = Some(fn_);
    }

    /// (Server) Answer a probe using the registered probe_fn.
    pub fn probe_answer(&self, prefix_tokens: &[u32]) -> ProbeAnswer {
        if let Some(fn_) = self.probe_fn.read().as_ref() {
            fn_(prefix_tokens)
        } else {
            ProbeAnswer::default()
        }
    }

    /// Build this side's registration (the `Register` handshake payload).
    pub fn build_register_info(&self, model_sig: ModelSignature) -> RegisterInfo {
        RegisterInfo { model_sig, data_plane: self.config.method.clone() as u8 }
    }

    /// Set this side's registration (the capability + shape signature). The
    /// comm thread sends it to the peer on every (re)connect.
    pub fn set_register_info(&self, info: RegisterInfo) {
        self.communicator.set_register_info(info);
    }

    /// Send this side's registration to the peer now (the connect handshake;
    /// the comm thread also re-sends it on every (re)connect).
    pub fn send_register(&self) -> Result<()> {
        self.communicator.send_register()?;
        Ok(())
    }

    /// Whether the peer completed the `Register` handshake on the current
    /// connection (reset on reconnect; the D's pool dispatch eligibility).
    pub fn is_registered(&self) -> bool {
        self.communicator.is_registered()
    }
    /// Ship the D->P state package as a segmented stream (KV delta + GDN
    /// wholesale). The payload is the exact `SwapState` serialization; the
    /// header carries the boundary + hash so the receiver can validate.
    pub fn ship_state(&self, seq_id: usize, state: &swap::SwapState) -> Result<bool> {
        let payload = state.to_bytes()?;
        // The wholesale boundary `n` rides in `num_cached_tokens` by the
        // caller convention (SwapState::new(.., .., 0, delta_end)).
        self.send_state_stream(
            seq_id,
            StreamKind::SwapState,
            &payload,
            state.delta_start,
            state.num_cached_tokens,
            state.prefix_hash,
            true,
        )
    }

    /// Emit a bulk state stream: a `StateStreamHeader` (datapath = the current
    /// `TcpSegmented` transport; a future RDMA path fills `DataPath::RDMA` and
    /// delivers the bytes out-of-band) followed by the payload segments.
    /// Small payloads still stream (header + one segment) so there is a single
    /// wire path; the per-frame `send` remains for control messages.
    fn send_state_stream(
        &self,
        seq_id: usize,
        kind: StreamKind,
        payload: &[u8],
        delta_start: usize,
        delta_end: usize,
        prefix_hash: u64,
        gdn_first: bool,
    ) -> Result<bool> {
        let stream_id = self.communicator.next_stream_id();
        let header = StateStreamHeader::build(
            stream_id,
            seq_id,
            kind,
            DataPath::TcpSegmented,
            payload.len(),
            delta_start,
            delta_end,
            prefix_hash,
            gdn_first,
        );
        self.communicator.send_stream(&header, payload)
    }

    /// (Server) Take the shipped SwapState for a sequence (take-once, apply).
    pub fn take_shipped_state(&self, seq_id: usize) -> Option<swap::SwapState> {
        self.shipped_state.write().remove(&seq_id)
    }

    /// (Server) Requeue a taken package (the pending hold: it survives until
    /// the next pop / the gate service).
    pub fn requeue_shipped_state(&self, seq_id: usize, pkg: &swap::SwapState) {
        self.shipped_state.write().insert(seq_id, pkg.clone());
    }

    /// (Client) Whether the P NACKed this seq (the awareness gate timed out /
    /// the package was lost): the D re-dispatches. Take-once.
    pub fn take_nack(&self, seq_id: u64) -> bool {
        self.nacks.lock().unwrap_or_else(|e| e.into_inner()).remove(&seq_id)
    }

    /// (Server) Register the east-west bridge (the runner's callback into the
    /// master's block manager over the probe socket).
    pub fn set_ship_prefix_fn(&self, fn_: Arc<dyn Fn(u64, &[u32]) -> ShipPrefixResult + Send + Sync>) {
        *self.ship_prefix_fn.write() = Some(fn_);
    }

    /// (Client) The east-west leg-1 control: ask the holder to ship its cached
    /// prefix state (the answer is `take_ship_prefix_resp`; the package
    /// arrives as `ShipState` on this stream).
    pub fn send_ship_prefix_state(&self, seq_id: u64, prefix_tokens: &[u32]) -> Result<bool> {
        self.communicator
            .send(&TransferMessage::ShipPrefixState { seq_id, prefix_tokens: prefix_tokens.to_vec() })
    }

    /// (Client) The holder's east-west leg-1 answer (take-once).
    pub fn take_ship_prefix_resp(&self, seq_id: u64) -> Option<bool> {
        self.ship_prefix_resps.lock().unwrap_or_else(|e| e.into_inner()).remove(&seq_id)
    }

    /// (Server) The awareness-gate NACK to the D (the package never arrived
    /// within the gate window; the D re-dispatches).
    pub fn send_prefill_nack(&self, seq_id: u64) -> Result<bool> {
        self.communicator.send(&TransferMessage::PrefillNack { seq_id })
    }

    /// The peer's capability signature (the last `Register` handshake; the
    /// hybrid flag the ready-capability check uses).
    pub fn peer_model_signature(&self) -> Option<ModelSignature> {
        self.communicator.peer_info().map(|i| i.model_sig)
    }

    // --- Server-side API ---

    /// (Server) Tries to receive a new prefill request from the queue.
    /// (Server) Pop the pending prefill request (the awareness bit + the
    /// state package when it has already arrived on this stream - in-order
    /// delivery makes the package-first ordering the normal case).
    pub fn try_receive_prefill_request(
        &self,
        available_tokens: usize,
    ) -> Result<(bool, Option<(Sequence, bool, Option<swap::SwapState>)>)> {
        *self.available_tokens.write() = available_tokens;
        self.communicator
            .send(&TransferMessage::AvailableTokenResponse(available_tokens))?;
        if let Some((seq, needs_state)) = self.pending_prefills.lock().pop_front() {
            let pkg = if needs_state {
                self.take_shipped_state(seq.id)
            } else {
                None
            };
            if seq.len() + 1 < available_tokens {
                Ok((true, Some((seq, needs_state, pkg))))
            } else {
                crate::log_warn!(
                    "A new prefill request requires {} KvCache tokens, but KvCache only left {}",
                    seq.len() + 1,
                    available_tokens
                );
                Ok((false, Some((seq, needs_state, pkg))))
            }
        } else {
            Ok((true, None))
        }
    }

    /// (Server) Creates the KVTransferHandle and sends it to the client.
    #[allow(unused)]
    pub fn transfer_kv_cache(
        &self,
        seq: &Sequence,
        server_gpu_cache: &Vec<(Tensor, Tensor)>,
        first_token: u32,
        gdn_state: Option<&GdnStateRef>,
        gdn_pool_bases: &[Tensor],
    ) -> Result<bool> {
        fn transfer_data<T: WithDType + MsgDtype>(
            sf: &Transfer,
            config: &PdConfig,
            seq: &Sequence,
            server_gpu_cache: &Vec<(Tensor, Tensor)>,
            first_token: u32,
            gdn_state: Option<&GdnStateRef>,
            gdn_pool_bases: &[Tensor],
        ) -> Result<bool> {
            let sending_time = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time went backwards")
                .as_millis() as usize;
            let tq_mode = attention_rs::get_turboquant_mode();
            let num_layers = server_gpu_cache.len();

            let transfer_handle = match config.method {
                PdMethod::LocalIpc => {
                    let mut layer_handles = Vec::new();
                    #[cfg(feature = "cuda")]
                    for (k_tensor, v_tensor) in server_gpu_cache.iter() {
                        let k_handle = cuda_remote::get_ipc_handle::<T>(k_tensor)?;
                        let v_handle = cuda_remote::get_ipc_handle::<T>(v_tensor)?;
                        layer_handles.push((k_handle, v_handle));
                    }

                    let tq_layer_handles = if tq_mode.is_some() {
                        let mut tq_handles = Vec::with_capacity(num_layers);
                        #[cfg(feature = "cuda")]
                        for layer_idx in 0..num_layers {
                            let h = attention_rs::with_turboquant_layer(
                                layer_idx,
                                |tq, _mode| -> Result<TqLayerIpcHandles> {
                                    let va_handle = cuda_remote::get_ipc_handle_any(&tq.v_absmax)?;
                                    let vq_handle = cuda_remote::get_ipc_handle_any(&tq.v_quant)?;
                                    let ka_handle = tq
                                        .k_absmax
                                        .as_ref()
                                        .map(|t| cuda_remote::get_ipc_handle_any(t))
                                        .transpose()?;
                                    let kq_handle = tq
                                        .k_quant
                                        .as_ref()
                                        .map(|t| cuda_remote::get_ipc_handle_any(t))
                                        .transpose()?;
                                    Ok(TqLayerIpcHandles {
                                        k_absmax: ka_handle,
                                        k_quant: kq_handle,
                                        v_absmax: va_handle,
                                        v_quant: vq_handle,
                                    })
                                },
                            )
                            .ok_or_else(|| {
                                candle_core::Error::Msg(format!(
                                    "TQ layer {} not found on server",
                                    layer_idx
                                ))
                            })??;
                            tq_handles.push(h);
                        }
                        Some(tq_handles)
                    } else {
                        None
                    };

                    KVTransferHandle::LocalIpc {
                        layer_handles,
                        server_block_ids: seq.block_table.clone(),
                        tq_layer_handles,
                        gdn_state: gdn_state.cloned(),
                        gdn_range_blobs: gdn_state.map(|gs| gdn_range_blobs_to_cpu(gs, gdn_pool_bases)).transpose()?,
                    }
                }
                PdMethod::RemoteTcp => {
                    let server_block_ids = &seq.block_table;

                    let mapping: HashMap<usize, usize> = server_block_ids
                        .iter()
                        .enumerate()
                        .map(|(i, &server_id)| (server_id as usize, i))
                        .collect();

                    let tq_full = matches!(
                        tq_mode,
                        Some(attention_rs::TurboquantMode::Turbo4)
                            | Some(attention_rs::TurboquantMode::Turbo3)
                    );

                    let mut layer_data = Vec::new();
                    if !tq_full {
                        for (k_tensor, v_tensor) in server_gpu_cache.iter() {
                            let k_cpu_tensor = super::transfer::copy_blocks_to_cpu(
                                k_tensor,
                                &mapping,
                                server_block_ids.len(),
                            )?;
                            let v_cpu_tensor = super::transfer::copy_blocks_to_cpu(
                                v_tensor,
                                &mapping,
                                server_block_ids.len(),
                            )?;

                            layer_data.push((
                                RawBytes::from(super::transfer::cpu_tensor_to_bytes::<T>(&k_cpu_tensor)?),
                                RawBytes::from(super::transfer::cpu_tensor_to_bytes::<T>(&v_cpu_tensor)?),
                            ));
                        }
                    }

                    let tq_layer_data = if tq_mode.is_some() {
                        let mut tq_data = Vec::with_capacity(num_layers);
                        for layer_idx in 0..num_layers {
                            let d = attention_rs::with_turboquant_layer(
                                layer_idx,
                                |tq, _mode| -> Result<TqLayerTcpData> {
                                    let va_cpu = super::transfer::copy_blocks_to_cpu(
                                        &tq.v_absmax,
                                        &mapping,
                                        server_block_ids.len(),
                                    )?;
                                    let vq_cpu = super::transfer::copy_blocks_to_cpu(
                                        &tq.v_quant,
                                        &mapping,
                                        server_block_ids.len(),
                                    )?;
                                    let ka_cpu = tq
                                        .k_absmax
                                        .as_ref()
                                        .map(|t| {
                                            super::transfer::copy_blocks_to_cpu(
                                                t,
                                                &mapping,
                                                server_block_ids.len(),
                                            )
                                        })
                                        .transpose()?;
                                    let kq_cpu = tq
                                        .k_quant
                                        .as_ref()
                                        .map(|t| {
                                            super::transfer::copy_blocks_to_cpu(
                                                t,
                                                &mapping,
                                                server_block_ids.len(),
                                            )
                                        })
                                        .transpose()?;
                                    Ok(TqLayerTcpData {
                                        k_absmax: ka_cpu
                                            .map(|t| {
                                                super::transfer::cpu_tensor_to_bytes_any(&t)
                                                    .map(RawBytes::from)
                                            })
                                            .transpose()?,
                                        k_quant: kq_cpu
                                            .map(|t| {
                                                super::transfer::cpu_tensor_to_bytes_any(&t)
                                                    .map(RawBytes::from)
                                            })
                                            .transpose()?,
                                        v_absmax: RawBytes::from(
                                            super::transfer::cpu_tensor_to_bytes_any(&va_cpu)?,
                                        ),
                                        v_quant: RawBytes::from(
                                            super::transfer::cpu_tensor_to_bytes_any(&vq_cpu)?,
                                        ),
                                    })
                                },
                            )
                            .ok_or_else(|| {
                                candle_core::Error::Msg(format!(
                                    "TQ layer {} not found on server",
                                    layer_idx
                                ))
                            })??;
                            tq_data.push(d);
                        }
                        Some(tq_data)
                    } else {
                        None
                    };

                    KVTransferHandle::RemoteTcp {
                        layer_data,
                        num_blocks: seq.block_table.len(),
                        tq_layer_data,
                        gdn_state: gdn_state.cloned(),
                        gdn_range_blobs: gdn_state.map(|gs| gdn_range_blobs_to_cpu(gs, gdn_pool_bases)).transpose()?,
                    }
                }
            };

            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time went backwards")
                .as_millis() as u64;
            let prefill_start = seq.pd_stats.as_ref().map(|p| p.prefill_start_ms).unwrap_or(0);
            let prefill_ms = if prefill_start > 0 { now_ms.saturating_sub(prefill_start) } else { 0 };
            let data = FinishedPrefillData {
                seq_id: seq.id,
                first_token,
                transfer_handle,
                sending_time,
                num_cached_tokens: seq.prefix_hit_tokens,
                prefill_ms,
            };
            // Stream the whole KV return as a segmented payload (the handle +
            // GDN blobs can exceed any single-frame cap). The boundary is
            // wholesale from the P's view (delta_start = 0).
            let payload = rmp_serde::to_vec(&data).map_err(candle_core::Error::wrap)?;
            sf.send_state_stream(seq.id, StreamKind::KvReturn, &payload, 0, seq.len(), 0, true)
        }

        let dtype = server_gpu_cache[0].0.dtype();
        match dtype {
            DType::F16 => {
                transfer_data::<half::f16>(&self, &self.config, seq, server_gpu_cache, first_token, gdn_state, gdn_pool_bases)?
            }
            DType::BF16 => transfer_data::<half::bf16>(
                &self,
                &self.config,
                seq,
                server_gpu_cache,
                first_token,
                gdn_state,
                gdn_pool_bases,
            )?,
            DType::U8 => {
                transfer_data::<u8>(&self, &self.config, seq, server_gpu_cache, first_token, gdn_state, gdn_pool_bases)?
            }
            _ => candle_core::bail!("Invalid kvcache dtype!"),
        };
        Ok(true)
    }

    /// (Server) Checks if a specific prefill need to release kvcache.
    pub fn check_kvcache_release(&self, seq_id: usize) -> Result<bool> {
        Ok(!self.server_tasks.read().contains(&seq_id))
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        // TODO: Add logic to gracefully shut down the comm_handle thread
    }
}

/// (Client) Converts raw TQ bytes back into a CPU tensor for HtoD copy.
/// Uses the GPU tensor's shape with dim(0) replaced by `num_blocks`.
pub fn bytes_to_tq_cpu_tensor(
    bytes: &[u8],
    num_blocks: usize,
    gpu_tensor_template: &Tensor,
) -> Result<Tensor> {
    let dtype = gpu_tensor_template.dtype();
    let mut cpu_shape = gpu_tensor_template.shape().dims().to_vec();
    cpu_shape[0] = num_blocks;
    Tensor::from_raw_buffer(bytes, dtype, &cpu_shape, &candle_core::Device::Cpu)
}

/// (Client) Converts raw bytes back into a CPU tensor for HtoD copy.
pub fn bytes_to_cpu_tensor(
    bytes: &[u8],
    num_blocks: usize,
    gpu_tensor_template: &Tensor, // Used for shape/dtype
) -> Result<Tensor> {
    let dtype = gpu_tensor_template.dtype();
    let mut cpu_shape = gpu_tensor_template.shape().dims().to_vec();
    cpu_shape[0] = num_blocks;

    // This is a candle-specific way to create a tensor from raw bytes
    Tensor::from_raw_buffer(bytes, dtype, &cpu_shape, &candle_core::Device::Cpu)
}

/// (Server) Converts a CPU tensor to raw bytes for network transfer.
pub fn cpu_tensor_to_bytes<T: WithDType>(cpu_tensor: &Tensor) -> Result<Vec<u8>> {
    use candle_core::Storage;
    if !cpu_tensor.is_contiguous() {
        candle_core::bail!("CPU tensor must be contiguous to serialize");
    }
    let (storage, layout) = cpu_tensor.storage_and_layout();
    let Storage::Cpu(src_storage) = &*storage else {
        candle_core::bail!("Invalid source kvcache storage!")
    };
    let src_slice: &[T] = src_storage.as_slice()?;
    // The view's element range within the backing storage (the offset + the size).
    let start = layout.start_offset();
    let count = layout.shape().elem_count();
    if start + count > src_slice.len() {
        candle_core::bail!("CPU tensor view out of bounds");
    }
    let view = &src_slice[start..start + count];
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            view.as_ptr() as *const u8,
            view.len() * std::mem::size_of::<T>(),
        )
    };
    Ok(bytes.to_vec())
}

/// Dtype-dispatching version of cpu_tensor_to_bytes.
pub fn cpu_tensor_to_bytes_any(cpu_tensor: &Tensor) -> Result<Vec<u8>> {
    match cpu_tensor.dtype() {
        DType::U8 => cpu_tensor_to_bytes::<u8>(cpu_tensor),
        DType::F32 => cpu_tensor_to_bytes::<f32>(cpu_tensor),
        DType::F16 => cpu_tensor_to_bytes::<half::f16>(cpu_tensor),
        DType::BF16 => cpu_tensor_to_bytes::<half::bf16>(cpu_tensor),
        dt => candle_core::bail!("Unsupported dtype for tensor bytes: {:?}", dt),
    }
}

/// (Server) Copies specific blocks from a GPU tensor to a new, contiguous CPU tensor.
pub fn copy_blocks_to_cpu(
    gpu_tensor: &Tensor,
    mapping: &HashMap<usize, usize>,
    num_blocks: usize,
) -> Result<Tensor> {
    // Create a new destination tensor on the CPU
    let mut cpu_shape = gpu_tensor.shape().dims().to_vec();
    cpu_shape[0] = num_blocks;
    let cpu_tensor = Tensor::zeros(cpu_shape, gpu_tensor.dtype(), &candle_core::Device::Cpu)?;

    // Use swap_blocks to copy from sparse locations in `gpu_tensor` to
    //    contiguous locations in `cpu_tensor`.
    //    mapping: { server_block_id -> contiguous_index (0, 1, 2...) }
    attention_rs::cache::swap_blocks(gpu_tensor, &cpu_tensor, mapping)?;

    Ok(cpu_tensor)
}

// ---------------------------------------------------------------------------
// Self-describing tensor serialization (SwapState primitives)
// ---------------------------------------------------------------------------


/// A self-describing tensor payload: the source-side shape + dtype code + the
/// raw contiguous bytes. The receiving side reconstructs the EXACT tensor the
/// sender carried (not its own pool shape), which fixes the P/D pool-shape
/// divergence. The `dtype` is the `SerializableDType` code.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvTensorBlob {
    /// The source-side tensor shape (e.g. `[num_blocks, page, heads, dim]`).
    pub shape: Vec<usize>,
    /// The source-side dtype (the `crate::runner::SerializableDType` code).
    pub dtype: u32,
    /// The raw contiguous bytes (`shape.prod() * dtype_size`).
    pub bytes: RawBytes,
}

impl KvTensorBlob {
    /// Reconstruct the CPU tensor from the carried shape + dtype + bytes.
    /// Validates the byte count against the shape (no silent size mismatch).
    pub fn to_cpu_tensor(&self) -> Result<Tensor> {
        let sdt = SerializableDType::from_code(self.dtype).ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "KvTensorBlob: unknown dtype code {}",
                self.dtype
            ))
        })?;
        let dtype: DType = sdt.into();
        let elem = sdt.size_in_bytes();
        let expected = self.shape.iter().product::<usize>().saturating_mul(elem);
        if expected != 0 && self.bytes.len() != expected {
            candle_core::bail!(
                "KvTensorBlob: byte count {} does not match shape {:?} x {} bytes/elem = {}",
                self.bytes.len(),
                self.shape,
                elem,
                expected
            );
        }
        Tensor::from_raw_buffer(
            self.bytes.as_slice(),
            dtype,
            &self.shape,
            &candle_core::Device::Cpu,
        )
    }
}

impl SerializableDType {
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::U8),
            1 => Some(Self::U32),
            2 => Some(Self::I64),
            3 => Some(Self::BF16),
            4 => Some(Self::F16),
            5 => Some(Self::F32),
            6 => Some(Self::F64),
            7 => Some(Self::F8E8M0),
            8 => Some(Self::F8E4M3),
            _ => None,
        }
    }

    pub fn size_in_bytes(self) -> usize {
        match self {
            Self::U8 | Self::F8E8M0 | Self::F8E4M3 => 1,
            Self::BF16 | Self::F16 => 2,
            Self::U32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

/// (Source) Converts a CPU tensor to a self-describing `KvTensorBlob` (the
/// shape + dtype code + raw bytes) for transport. The receiving side
/// reconstructs the EXACT tensor via `KvTensorBlob::to_cpu_tensor`.
pub fn cpu_tensor_to_blob(cpu_tensor: &Tensor) -> Result<KvTensorBlob> {
    use candle_core::Storage;
    if !cpu_tensor.is_contiguous() {
        candle_core::bail!("CPU tensor must be contiguous to serialize");
    }
    let dtype_code = SerializableDType::from(cpu_tensor.dtype()) as u32;
    // Serialize ONLY the view's elements (the layout-respecting data), not the
    // entire backing storage. A `narrow` into a larger pool must not serialize
    // the whole pool.
    let (storage, layout) = cpu_tensor.storage_and_layout();
    let Storage::Cpu(src_storage) = &*storage else {
        candle_core::bail!("Invalid source tensor storage for blob serialization");
    };
    let start = layout.start_offset();
    let count = layout.shape().elem_count();
    let bytes: Vec<u8> = match cpu_tensor.dtype() {
        DType::U8 => {
            let src_slice: &[u8] = src_storage.as_slice()?;
            if start + count > src_slice.len() {
                candle_core::bail!("CPU tensor view out of bounds");
            }
            src_slice[start..start + count].to_vec()
        }
        DType::F32 => {
            let src_slice: &[f32] = src_storage.as_slice()?;
            if start + count > src_slice.len() {
                candle_core::bail!("CPU tensor view out of bounds");
            }
            let view = &src_slice[start..start + count];
            unsafe { std::slice::from_raw_parts(view.as_ptr() as *const u8, view.len() * std::mem::size_of::<f32>()) }.to_vec()
        }
        DType::F16 => {
            let src_slice: &[half::f16] = src_storage.as_slice()?;
            if start + count > src_slice.len() {
                candle_core::bail!("CPU tensor view out of bounds");
            }
            let view = &src_slice[start..start + count];
            unsafe { std::slice::from_raw_parts(view.as_ptr() as *const u8, view.len() * std::mem::size_of::<half::f16>()) }.to_vec()
        }
        DType::BF16 => {
            let src_slice: &[half::bf16] = src_storage.as_slice()?;
            if start + count > src_slice.len() {
                candle_core::bail!("CPU tensor view out of bounds");
            }
            let view = &src_slice[start..start + count];
            unsafe { std::slice::from_raw_parts(view.as_ptr() as *const u8, view.len() * std::mem::size_of::<half::bf16>()) }.to_vec()
        }
        dt => candle_core::bail!("Unsupported dtype for tensor blob: {:?}", dt),
    };
    Ok(KvTensorBlob {
        shape: cpu_tensor.dims().to_vec(),
        dtype: dtype_code,
        bytes: RawBytes(bytes),
    })
}

/// The linearized GDN (hybrid-mamba) state for a sequence: the source-side
/// pool slot + the per-pool byte ranges (conv + rec, layer-major). The receiving
/// side writes the range bytes into its own pool slot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GdnStateRef {
    /// The source-side pool slot (the sequence's MambaCache slot).
    pub slot: usize,
    /// The per-pool byte ranges (the `gdn_pool_ranges` output, layer-major conv + rec).
    pub ranges: Vec<attention_rs::GdnPoolRange>,
}

/// (Source) Converts GDN range bytes into self-describing `KvTensorBlob`s. Each
/// range becomes a blob carrying the source-side per-slot shape + dtype + bytes,
/// so the receiving side reconstructs the exact tensor (not its own pool shape).
pub fn gdn_range_blobs_to_cpu(
    gdn_state: &GdnStateRef,
    gdn_pool_bases: &[Tensor],
) -> Result<Vec<KvTensorBlob>> {
    let mut out = Vec::with_capacity(gdn_state.ranges.len());
    for r in &gdn_state.ranges {
        let pool = &gdn_pool_bases[r.pool_idx];
        let elem = pool.dtype().size_in_bytes();
        let start_el = r.offset / elem;
        let count_el = r.len / elem;
        let flat = pool.flatten_all()?;
        let slice = flat.narrow(0, start_el, count_el)?;
        let cpu = slice.to_device(&candle_core::Device::Cpu)?;
        let slot_shape: Vec<usize> = pool.dims().iter().skip(1).copied().collect();
        if crate::utils::env::disagpd_debug() {
            crate::log_info!(
                "[disagpd] gdn_range_blobs_to_cpu: pool_idx={} offset={} len={} start_el={} count_el={} pool_dims={:?} slot_shape={:?} cpu_dims={:?} cpu_elems={}",
                r.pool_idx, r.offset, r.len, start_el, count_el, pool.dims(), slot_shape, cpu.dims(), cpu.dims().iter().product::<usize>()
            );
        }
        let blob = KvTensorBlob {
            shape: slot_shape,
            dtype: SerializableDType::from(pool.dtype()) as u32,
            bytes: RawBytes(cpu_tensor_to_bytes_any(&cpu)?),
        };
        if crate::utils::env::disagpd_debug() {
            crate::log_info!(
                "[disagpd] gdn_range_blobs_to_cpu: blob shape={:?} bytes_len={} expected={}",
                blob.shape, blob.bytes.len(), blob.shape.iter().product::<usize>() * elem
            );
        }
        out.push(blob);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::config::SamplingParams;

    #[test]
    fn raw_bytes_round_trip() {
        let original = RawBytes(vec![1, 2, 3, 4, 5]);
        let serialized = rmp_serde::to_vec(&original).expect("serialize");
        let deserialized: RawBytes = rmp_serde::from_slice(&serialized).expect("deserialize");
        assert_eq!(original, deserialized);
        assert_eq!(deserialized.len(), 5);
        assert!(!deserialized.is_empty());
        assert_eq!(deserialized.as_slice(), &[1, 2, 3, 4, 5]);
    }

    /// Proof: `cpu_tensor_to_blob` serializes ONLY the view's elements, not the
    /// entire backing storage. A `narrow` into a larger pool must not serialize
    /// the whole pool.
    #[test]
    fn cpu_tensor_to_blob_serializes_view_only() {
        // A contiguous slice of the pool: the view's elements only.
        let pool = Tensor::from_vec(vec![0f32; 6144 * 3 * 26], (6144, 3, 26), &candle_core::Device::Cpu).unwrap();
        let view = pool.narrow(2, 0, 3).unwrap().force_contiguous().unwrap(); // [6144, 3, 3], contiguous
        let blob = cpu_tensor_to_blob(&view).unwrap();
        // The blob's shape is the view's shape, the bytes are the view's elements.
        assert_eq!(blob.shape, vec![6144, 3, 3]);
        assert_eq!(blob.bytes.len(), 6144 * 3 * 3 * 4); // NOT 6144 * 3 * 26 * 4
        // The validation passes: shape.prod() * elem == bytes.len().
        assert!(blob.to_cpu_tensor().is_ok());
    }

    #[test]
    fn raw_bytes_from_vec_and_as_ref() {
        let v = vec![0xAA, 0xBB];
        let rb: RawBytes = v.into();
        assert_eq!(rb.as_ref(), &[0xAA, 0xBB]);
        assert_eq!(rb.into_inner(), vec![0xAA, 0xBB]);
    }

    #[test]
    fn serializable_dtype_from_code_and_size() {
        assert!(matches!(SerializableDType::from_code(0), Some(SerializableDType::U8)));
        assert!(matches!(SerializableDType::from_code(3), Some(SerializableDType::BF16)));
        assert!(matches!(SerializableDType::from_code(4), Some(SerializableDType::F16)));
        assert!(matches!(SerializableDType::from_code(5), Some(SerializableDType::F32)));
        assert!(SerializableDType::from_code(99).is_none());
        assert_eq!(SerializableDType::U8.size_in_bytes(), 1);
        assert_eq!(SerializableDType::BF16.size_in_bytes(), 2);
        assert_eq!(SerializableDType::F32.size_in_bytes(), 4);
        assert_eq!(SerializableDType::I64.size_in_bytes(), 8);
    }

    #[test]
    fn kv_tensor_blob_byte_count_validation() {
        // Shape [4, 8] x F32 (4 bytes) = 128 expected. Wrong byte count must bail.
        let blob = KvTensorBlob {
            shape: vec![4, 8],
            dtype: SerializableDType::F32 as u32,
            bytes: RawBytes(vec![0u8; 64]), // too short
        };
        assert!(blob.to_cpu_tensor().is_err());

        // Correct byte count must succeed.
        let blob_ok = KvTensorBlob {
            shape: vec![4, 8],
            dtype: SerializableDType::F32 as u32,
            bytes: RawBytes(vec![0u8; 128]),
        };
        assert!(blob_ok.to_cpu_tensor().is_ok());
    }

    #[test]
    fn kv_tensor_blob_unknown_dtype_bails() {
        let blob = KvTensorBlob {
            shape: vec![4],
            dtype: 255, // not a valid SerializableDType code
            bytes: RawBytes(vec![0u8; 4]),
        };
        assert!(blob.to_cpu_tensor().is_err());
    }

    #[test]
    fn cpu_tensor_to_blob_u8_round_trip() {
        let t = Tensor::from_vec(vec![1u8, 2, 3, 4], (4,), &candle_core::Device::Cpu).unwrap();
        let blob = cpu_tensor_to_blob(&t).unwrap();
        assert_eq!(blob.shape, vec![4]);
        assert_eq!(blob.dtype, SerializableDType::U8 as u32);
        assert_eq!(blob.bytes.len(), 4);
        let reconstructed = blob.to_cpu_tensor().unwrap();
        assert_eq!(reconstructed.dims(), &[4]);
        assert_eq!(reconstructed.to_vec1::<u8>().unwrap(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn gdn_state_ref_round_trip() {
        let ranges = vec![
            attention_rs::GdnPoolRange { pool_idx: 0, offset: 0, len: 64 },
            attention_rs::GdnPoolRange { pool_idx: 1, offset: 128, len: 256 },
        ];
        let state = GdnStateRef { slot: 3, ranges };
        let serialized = rmp_serde::to_vec(&state).expect("serialize");
        let deserialized: GdnStateRef = rmp_serde::from_slice(&serialized).expect("deserialize");
        assert_eq!(deserialized.slot, 3);
        assert_eq!(deserialized.ranges.len(), 2);
        assert_eq!(deserialized.ranges[0].pool_idx, 0);
        assert_eq!(deserialized.ranges[1].offset, 128);
    }

    // --- The dispatch FSM (the pure `decide` core; the full row table) ---

    fn psig(res: usize, free_kv: usize, free_gdn: usize, hybrid: bool, remaining: usize, tps: f32) -> PeerSig {
        PeerSig { res, free_kv, free_gdn, hybrid, remaining, tps }
    }

    fn decide_d(peer: &[PeerSig], d_res: usize, l: usize, aff: Option<usize>, rr: usize) -> DispatchDecision {
        decide(peer, d_res, l, 4096, 5000, 2.0, aff, rr)
    }

    #[test]
    fn dispatch_fsm_no_transfer_gate() {
        // R0: a short request never transfers (the 128-token gate).
        assert_eq!(decide_d(&[psig(0, 100000, 4, false, 0, 0.0)], 0, 64, None, 0),
            DispatchDecision::Local { reason: "no_transfer_gate" });
    }

    #[test]
    fn dispatch_fsm_served_local_fast_path() {
        // R1: the D holds most of the prefix + a tiny delta -> local, no probe.
        assert_eq!(decide_d(&[psig(900, 100000, 4, false, 0, 0.0)], 1500, 2000, None, 0),
            DispatchDecision::Local { reason: "served_local" });
    }

    #[test]
    fn dispatch_fsm_all_down_local_and_queue() {
        // R2: no online peers. Delta fits the budget -> local; else the queue.
        assert_eq!(decide_d(&[], 4000, 6000, None, 0),
            DispatchDecision::Local { reason: "all_down" });
        assert_eq!(decide_d(&[], 0, 5000, None, 0),
            DispatchDecision::Queue { reason: "all_down" });
    }

    #[test]
    fn dispatch_fsm_local_delta_when_d_holds_max() {
        // R3a: the D holds the max residence and its delta fits the budget.
        assert_eq!(decide_d(&[psig(100, 100000, 4, false, 0, 0.0)], 5000, 7000, None, 0),
            DispatchDecision::Local { reason: "local_delta" });
    }

    #[test]
    fn dispatch_fsm_ship_delta_ns() {
        // R3b: the D holds the max residence, the delta exceeds the budget, a
        // ready capable peer takes the ship (the D's package first).
        let d = decide_d(&[psig(0, 50000, 4, false, 0, 0.0)], 5000, 10000, None, 0);
        assert_eq!(d, DispatchDecision::Target {
            peer: 0,
            reason: "ship_delta_ns",
            ship: Some(ShipInstruction { from: ShipSource::D, delta_start: 0, delta_end: 5000 }),
        });
        // No capable peer (KV headroom) -> the queue.
        assert_eq!(decide_d(&[psig(0, 100, 4, false, 0, 0.0)], 5000, 10000, None, 0),
            DispatchDecision::Queue { reason: "no_capable_peer" });
    }

    #[test]
    fn dispatch_fsm_direct_when_holder_ready() {
        // R4: the residence holder is ready (idle) -> direct, no ship.
        assert_eq!(decide_d(&[psig(900, 50000, 4, false, 0, 0.0)], 0, 1000, None, 0),
            DispatchDecision::Target { peer: 0, reason: "direct", ship: None });
    }

    #[test]
    fn dispatch_fsm_next_most_ready() {
        // R5: the holder is stuck (a huge ETA); the next-ready peer wins with
        // no ship (its residence lead is below the gain; the D holds nothing).
        let busy = psig(150, 50000, 4, false, 20000, 2000.0); // eta 10s > 5s
        let idle = psig(100, 50000, 4, false, 0, 0.0);
        assert_eq!(decide_d(&[busy, idle], 0, 1000, None, 0),
            DispatchDecision::Target { peer: 1, reason: "next_most_ready", ship: None });
    }

    #[test]
    fn dispatch_fsm_ew_ship_when_holder_lead_justifies() {
        // R5 + the east-west: the stuck holder's lead over the target >= the
        // gain (and > the D's own residence) -> the holder's package via the D.
        let busy = psig(900, 50000, 4, false, 20000, 2000.0);
        let idle = psig(100, 50000, 4, false, 0, 0.0);
        assert_eq!(decide_d(&[busy, idle], 0, 1000, None, 0),
            DispatchDecision::Target {
                peer: 1,
                reason: "ew_ship",
                ship: Some(ShipInstruction { from: ShipSource::Prefiller(0), delta_start: 100, delta_end: 900 }),
            });
    }

    #[test]
    fn dispatch_fsm_next_most_ready_ship_ns() {
        // R5: the D holds as much as the stuck holder (the tie) -> the D's
        // north-south ship (no east-west: the holder's lead over the D is 0).
        let busy = psig(500, 50000, 4, false, 20000, 2000.0);
        let idle = psig(100, 50000, 4, false, 0, 0.0);
        assert_eq!(decide_d(&[busy, idle], 500, 10000, None, 0),
            DispatchDecision::Target {
                peer: 1,
                reason: "next_most_ready_ship_ns",
                ship: Some(ShipInstruction { from: ShipSource::D, delta_start: 100, delta_end: 500 }),
            });
    }

    #[test]
    fn dispatch_fsm_local_escape_and_all_busy() {
        // R5: the only other candidate is the D.
        let busy = psig(900, 50000, 4, false, 20000, 2000.0);
        assert_eq!(decide_d(&[busy], 0, 1000, None, 0),
            DispatchDecision::Local { reason: "local_escape" });
        // The D's delta exceeds the budget too -> the queue.
        assert_eq!(decide_d(&[busy], 0, 10000, None, 0),
            DispatchDecision::Queue { reason: "all_busy" });
        // All candidates stuck + the D over budget + the D in the max set ->
        // the `all_busy` terminal.
        assert_eq!(decide_d(&[busy], 900, 15000, None, 0),
            DispatchDecision::Queue { reason: "all_busy" });
    }

    #[test]
    fn dispatch_fsm_affinity_wins_ready_tie() {
        // Two idle peers at equal residence: the affinity (the sticky peer)
        // wins the tie.
        let a = psig(300, 50000, 4, false, 0, 0.0);
        let b = psig(300, 50000, 4, false, 0, 0.0);
        assert_eq!(decide(&[a, b], 0, 1000, 4096, 5000, 2.0, Some(1), 0),
            DispatchDecision::Target { peer: 1, reason: "direct", ship: None });
        // No affinity: RR (the counter picks within the tie).
        assert_eq!(decide(&[a, b], 0, 1000, 4096, 5000, 2.0, None, 1),
            DispatchDecision::Target { peer: 1, reason: "direct", ship: None });
        assert_eq!(decide(&[a, b], 0, 1000, 4096, 5000, 2.0, None, 2),
            DispatchDecision::Target { peer: 0, reason: "direct", ship: None });
    }

    #[test]
    fn dispatch_fsm_unmeasured_rate_is_not_ready() {
        // Work in flight but no measured rate yet (the boot case): the ETA is
        // unbounded (the 1 tps floor) -> the peer is NOT ready.
        let warming = psig(0, 50000, 4, false, 20000, 0.0);
        assert_eq!(decide_d(&[warming], 0, 1000, None, 0),
            DispatchDecision::Local { reason: "local_escape" });
    }

    #[test]
    fn dispatch_fsm_gdn_headroom_gates_hybrid_peers() {
        // A hybrid peer with no free GDN slot cannot take a new prefill.
        let no_gdn = psig(0, 50000, 0, true, 0, 0.0);
        assert_eq!(decide_d(&[no_gdn], 0, 1000, None, 0),
            DispatchDecision::Local { reason: "local_escape" });
    }

    #[test]
    fn dispatch_fsm_kv_headroom_gates_targets() {
        // The peer cannot hold the prefill (KV exhausted) -> not ready; the D
        // (its delta fits) escapes locally.
        let no_kv = psig(900, 100, 4, false, 0, 0.0);
        assert_eq!(decide_d(&[no_kv], 0, 1000, None, 0),
            DispatchDecision::Local { reason: "local_escape" });
    }

    /// Probe wire format: ProbeResp round-trips all seven fields exactly
    /// (the load signals `remaining_tokens` + `prefill_tps` included).
    #[test]
    fn probe_resp_round_trip_all_fields() {
        let msg = TransferMessage::ProbeResp {
            probe_id: 7,
            prefix_match_tokens: 512,
            free_kv_tokens: 1000,
            free_gdn_slots: 4,
            busy_seqs: 2,
            busy_tokens: 100,
            remaining_tokens: 4096,
            prefill_tps: 1500.5,
        };
        let bytes = rmp_serde::to_vec(&msg).expect("serialize");
        let back: TransferMessage = rmp_serde::from_slice(&bytes).expect("deserialize");
        match back {
            TransferMessage::ProbeResp { probe_id, prefix_match_tokens, free_kv_tokens, free_gdn_slots, busy_seqs, busy_tokens, remaining_tokens, prefill_tps } => {
                assert_eq!(probe_id, 7);
                assert_eq!(prefix_match_tokens, 512);
                assert_eq!(free_kv_tokens, 1000);
                assert_eq!(free_gdn_slots, 4);
                assert_eq!(busy_seqs, 2);
                assert_eq!(busy_tokens, 100);
                assert_eq!(remaining_tokens, 4096);
                assert!((prefill_tps - 1500.5).abs() < 1e-4);
            }
            _ => panic!("expected ProbeResp"),
        }
    }

    /// Back-compat: an OLD peer's ProbeResp (the six original fields, no
    /// load signals) still decodes - the new fields take their defaults.
    /// (rmp-serde binary mode encodes a struct variant as a 1-entry map
    /// {name => positional field array}; the old payload array simply lacks
    /// the two trailing elements, which `#[serde(default)]` fills.)
    #[test]
    fn probe_resp_old_peer_shape_decodes_with_defaults() {
        #[derive(serde::Serialize)]
        struct OldFields {
            probe_id: u64,
            prefix_match_tokens: usize,
            free_kv_tokens: usize,
            free_gdn_slots: usize,
            busy_seqs: usize,
            busy_tokens: usize,
        }
        let mut shape: std::collections::HashMap<&str, OldFields> = std::collections::HashMap::new();
        shape.insert(
            "ProbeResp",
            OldFields { probe_id: 9, prefix_match_tokens: 64, free_kv_tokens: 100, free_gdn_slots: 2, busy_seqs: 1, busy_tokens: 40 },
        );
        let bytes = rmp_serde::to_vec(&shape).expect("serialize old shape");
        let back: TransferMessage = rmp_serde::from_slice(&bytes).expect("old peer shape must decode");
        match back {
            TransferMessage::ProbeResp { probe_id, prefix_match_tokens, remaining_tokens, prefill_tps, .. } => {
                assert_eq!(probe_id, 9);
                assert_eq!(prefix_match_tokens, 64);
                assert_eq!(remaining_tokens, 0);
                assert_eq!(prefill_tps, 0.0);
            }
            _ => panic!("expected ProbeResp"),
        }
    }

    /// Same-shape variants stay distinct on the wire (the discriminator is the
    /// variant name, not the payload): a bare-usize variant round-trips to
    /// itself, never to its same-shape sibling.
    #[test]
    fn transfer_message_same_shape_variants_are_discriminated() {
        for msg in [
            TransferMessage::ReleaseKvCache(5),
            TransferMessage::AvailableTokenResponse(5),
        ] {
            let bytes = rmp_serde::to_vec(&msg).expect("serialize");
            let back: TransferMessage = rmp_serde::from_slice(&bytes).expect("deserialize");
            assert_eq!(format!("{back:?}"), format!("{msg:?}"));
        }
    }

    /// Probe wire format: Probe round-trips probe_id + prefix_tokens exactly.
    #[test]
    fn probe_request_round_trip() {
        let msg = TransferMessage::Probe { probe_id: 42, prefix_tokens: vec![1, 2, 3, 4, 5] };
        let bytes = rmp_serde::to_vec(&msg).expect("serialize");
        let back: TransferMessage = rmp_serde::from_slice(&bytes).expect("deserialize");
        match back {
            TransferMessage::Probe { probe_id, prefix_tokens } => {
                assert_eq!(probe_id, 42);
                assert_eq!(prefix_tokens, vec![1, 2, 3, 4, 5]);
            }
            _ => panic!("expected Probe"),
        }
    }

    /// The EW relay re-slice (the D slices the holder's package to the
    /// target's `delta_start`): the block-major KV tensors narrow over the
    /// block range, the GDN blobs pass through wholesale, and the
    /// `SwapState` boundary fields carry the slice.
    #[test]
    fn ew_relay_slice_math() {
        use candle_core::Tensor;
        // A 4-block KV tensor (the holder's full cached prefix), values =
        // the block index (the slice check is exact).
        let data: Vec<f32> = (0..4).flat_map(|b| [b as f32, b as f32]).collect();
        let t = Tensor::from_vec(data, (4, 2), &candle_core::Device::Cpu).unwrap();
        let blob = cpu_tensor_to_blob(&t).unwrap();
        assert_eq!(blob.shape[0], 4);
        // The slice [1..3) (the target keeps block 0, receives blocks 1-2).
        let start_b = 1;
        let end_b = 3;
        let sliced = blob.to_cpu_tensor().unwrap().narrow(0, start_b, end_b - start_b).unwrap();
        let sliced_blob = cpu_tensor_to_blob(&sliced).unwrap();
        assert_eq!(sliced_blob.shape[0], 2);
        let back = sliced_blob.to_cpu_tensor().unwrap();
        let got: Vec<f32> = back.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(got, vec![1.0, 1.0, 2.0, 2.0]);
        // The package boundary (the target's `delta_start` = its residence).
        let bs = 16usize; // the block size
        let delta_start = bs; // the target holds 1 block
        let pkg = swap::SwapState::new(delta_start, vec![101, 102], vec![sliced_blob], Vec::new(), 0, 48);
        assert_eq!(pkg.delta_start, bs);
        assert_eq!(pkg.num_cached_tokens, 48);
        assert_eq!(pkg.d_block_ids, vec![101, 102]);
    }

    /// The K3-K6 wire additions round-trip + stay distinct (the additive
    /// variants on the existing PD channel).
    #[test]
    fn new_transfer_message_variants_round_trip() {
        let reg = TransferMessage::RegisterMsg {
            info: RegisterInfo {
                model_sig: ModelSignature {
                    model_type: crate::utils::config::ModelType::Qwen3,
                    kv_dtype: crate::utils::config::KvCacheDtype::Auto,
                    num_layers: 8,
                    num_kv_heads: 4,
                    head_dim: 64,
                    block_size: 16,
                    hidden_size: 512,
                    is_hybrid_mamba: true,
                },
                data_plane: 2,
            },
        };
        let bytes = rmp_serde::to_vec(&reg).unwrap();
        match rmp_serde::from_slice::<TransferMessage>(&bytes).unwrap() {
            TransferMessage::RegisterMsg { info } => {
                assert_eq!(info.model_sig.num_layers, 8);
                assert!(info.model_sig.is_hybrid_mamba);
                assert_eq!(info.data_plane, 2);
            }
            other => panic!("expected RegisterMsg, got {other:?}"),
        }
        for msg in [
            TransferMessage::ShipPrefixState { seq_id: 7, prefix_tokens: vec![1, 2, 3] },
            TransferMessage::ShipPrefixStateResp { seq_id: 7, ok: true },
            TransferMessage::PrefillNack { seq_id: 7 },
        ] {
            let bytes = rmp_serde::to_vec(&msg).unwrap();
            let back: TransferMessage = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(format!("{back:?}"), format!("{msg:?}"));
        }
    }

    /// The awareness bit rides the prefill payload (the P comm thread stores
    /// it; the P master gates on it).
    #[test]
    fn transfer_prefill_payload_carrys_needs_state() {
        let payload = crate::runner::TransferPrefillPayload {
            seq: Sequence::new(vec![1, 2, 3], 16, SamplingParams::default(), &None, -1),
            d_cached_blocks: vec![4, 5],
            ship: true,
            d_cached_tokens: 32,
        };
        let msg = TransferMessage::TransferPrefill(payload.clone());
        let bytes = rmp_serde::to_vec(&msg).unwrap();
        match rmp_serde::from_slice::<TransferMessage>(&bytes).unwrap() {
            TransferMessage::TransferPrefill(p) => {
                assert!(p.ship);
                assert_eq!(p.d_cached_tokens, 32);
                assert_eq!(p.d_cached_blocks, vec![4, 5]);
            }
            other => panic!("expected TransferPrefill, got {other:?}"),
        }
        // Back-compat: an old payload (no `d_cached_tokens`) decodes (default 0).
        #[derive(serde::Serialize)]
        struct OldPayload {
            seq: Sequence,
            d_cached_blocks: Vec<u32>,
            ship: bool,
        }
        let mut shape: std::collections::HashMap<&str, OldPayload> = std::collections::HashMap::new();
        shape.insert(
            "TransferPrefill",
            OldPayload { seq: payload.seq, d_cached_blocks: payload.d_cached_blocks, ship: payload.ship },
        );
        let bytes = rmp_serde::to_vec(&shape).unwrap();
        match rmp_serde::from_slice::<TransferMessage>(&bytes).unwrap() {
            TransferMessage::TransferPrefill(p) => assert_eq!(p.d_cached_tokens, 0),
            other => panic!("expected TransferPrefill, got {other:?}"),
        }
    }

    /// ProbeAnswer is Copy + Default + PartialEq: the stale-overwrite semantics.
    #[test]
    fn probe_answer_is_stale_overwrite_not_queued() {
        let first = ProbeAnswer { prefix_match_tokens: 100, free_kv_tokens: 1000, free_gdn_slots: 4, busy_seqs: 0, busy_tokens: 0, ..Default::default() };
        let second = ProbeAnswer { prefix_match_tokens: 200, free_kv_tokens: 1000, free_gdn_slots: 4, busy_seqs: 0, busy_tokens: 0, ..Default::default() };
        assert_ne!(first, second);
        assert_eq!(ProbeAnswer::default(), ProbeAnswer { ..Default::default() });
    }

}
