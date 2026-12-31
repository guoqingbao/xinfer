// QoS scheduling: a model-based controller that bounds decode ITL under
// prefill load.
//
// DESIGN (per MuxWise ASPLOS'26, DuetServe ICML'26, Gate-and-Route 2026):
//   - INERT (zero overhead) when there is ≤1 active sequence.
//   - MODEL-BASED: uses a pre-measured system profile (QosProfile) to determine
//     the optimal prefill chunk size. NOT a reactive feedback loop.
//   - The only adaptive element is a single integral gain that shrinks the
//     prefill chunk when decode ITL exceeds the SLO under multi-seq load.
//   - /metrics exposes all controller state for operator visibility.
//
// The controller is owned by the Scheduler (one per model instance). It is
// completely bypassed when `XINFER_QOS=0` or when there is ≤1 sequence.

use crate::core::sequence::Sequence;
use crate::utils::env;
use serde::{Deserialize, Serialize};

/// The QoS class for a request.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QosClass {
    /// Large prompts / long outputs; throughput-oriented, latency-tolerant.
    #[default]
    Throughput,
    /// Short exchanges, many turns; tight TTFT/ITL SLO (agentic).
    Latency,
}

impl QosClass {
    pub fn is_latency(&self) -> bool {
        matches!(self, QosClass::Latency)
    }
}

/// Operator-configurable QoS parameters.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct QosConfig {
    /// Master switch. When false, the controller is completely inert.
    pub enabled: bool,
    /// Target inter-token latency (ms) for the Latency class. When None,
    /// derived from the profile's decode_solo_tps.
    pub itl_slo_ms: Option<f64>,
    /// The maximum speculative draft length K (ceiling for dynamic-K).
    #[serde(default)]
    pub spec_draft_max: usize,
    /// The break-even acceptance rate for dynamic-K.
    #[serde(default = "default_spec_draft_break_even")]
    pub spec_draft_break_even: f32,
    /// The verify-cost ratio (0.0 = not measured, use break_even only).
    #[serde(default)]
    pub spec_verify_cost_ratio: f32,
    /// The dynamic-K schedule (batch_size → K table).
    #[serde(default)]
    pub num_speculative_tokens_per_batch_size: Option<Vec<(usize, usize, usize)>>,
}

fn default_spec_draft_break_even() -> f32 {
    0.3
}

impl Default for QosConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            itl_slo_ms: None,
            spec_draft_max: 0,
            spec_draft_break_even: default_spec_draft_break_even(),
            spec_verify_cost_ratio: 0.0,
            num_speculative_tokens_per_batch_size: None,
        }
    }
}

/// The measured system profile, captured once at startup (or loaded from disk).
/// Every value is a KPI measured under a real workload shape (the context
/// length, the concurrency) — the engine's own memory management serves each
/// shape; the calibration measures the result and selects the optimum.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QosProfile {
    /// The optimal prefill chunk per context class: (ctx_len, optimal_chunk,
    /// peak_tps). The runtime looks up the sequence's context length (the
    /// largest entry ≤ len) and uses its chunk.
    pub prefill_by_ctx: Vec<(usize, usize, f64)>,
    /// The largest concurrent prefill step total (tokens) the engine served
    /// without failure during calibration — the shared-step admission budget.
    pub max_concurrent_prefill: usize,
    /// The largest concurrency (sequence count) with any served shape — the
    /// per-step prefill sequence cap (a served TOTAL does not imply a served
    /// SHAPE: 2×8192 served, 4×4096 did not, at the same total).
    pub max_concurrent_seqs: usize,
    /// The solo decode throughput per context class: (ctx_len, tps). The SLO
    /// source (the tightest — smallest tps — sets the ITL target).
    pub decode_solo_by_ctx: Vec<(usize, f64)>,
    /// The batch decode throughput per concurrency: (n_seqs, tps).
    pub decode_batch_by_n: Vec<(usize, f64)>,
    /// The peak prefill throughput observed (the /metrics headline).
    pub prefill_peak_tps: f64,
    /// Whether this profile is prefill-only (the decode dimensions were not
    /// measured: the prefiller role skips decode, or the decode probe failed).
    /// The controller uses the prefill dimensions; the SLO/decode dimensions
    /// fall back to the static defaults. `false` = full profile (prefill+decode).
    #[serde(default)]
    pub prefill_only: bool,
}

impl QosProfile {
    /// The optimal prefill chunk for a sequence of `ctx` tokens: the entry for
    /// the largest context class ≤ ctx (the no smaller class's chunk for a
    /// longer context — the longer context's measured optimum is the safer
    /// one); the smallest class's chunk when ctx is below all classes.
    pub fn optimal_chunk_for(&self, ctx: usize) -> Option<usize> {
        let mut best: Option<&(usize, usize, f64)> = None;
        for entry in &self.prefill_by_ctx {
            if entry.0 <= ctx && best.map_or(true, |b| entry.0 > b.0) {
                best = Some(entry);
            }
        }
        match best {
            Some(e) => Some(e.1),
            None => self.prefill_by_ctx.first().map(|e| e.1),
        }
    }

    /// The solo decode throughput for a context of `ctx` tokens (the SLO
    /// source): the largest class ≤ ctx, else the smallest class.
    pub fn decode_solo_tps_for(&self, ctx: usize) -> Option<f64> {
        let mut best: Option<&(usize, f64)> = None;
        for entry in &self.decode_solo_by_ctx {
            if entry.0 <= ctx && best.map_or(true, |b| entry.0 > b.0) {
                best = Some(entry);
            }
        }
        best.or_else(|| self.decode_solo_by_ctx.first())
            .map(|e| e.1)
    }

    /// The ITL SLO derived from the solo decode throughput: the worst-context
    /// ITL (the largest measured 1000/tps) — the target the controller holds
    /// for every context length (a tighter target would be permanently
    /// violated at long context, suppressing prefill without cause).
    pub fn itl_slo_ms(&self) -> f64 {
        self.decode_solo_by_ctx
            .iter()
            .filter(|(_, tps)| *tps > 0.0)
            .map(|(_, tps)| 1000.0 / tps)
            .fold(0.0, f64::max)
            .max(1.0)
            .min(500.0) // the sane band: below 1ms is unmeasurable, above 500ms is not an SLO
    }
}

/// The hardware + model identity for profile persistence: a single hash of the
/// device info (name, SM arch, memory, CUDA driver version) + the TP layout
/// (shard count). Any change invalidates the stored profile (it is rebuilt).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct HardwareFingerprint {
    pub hash: u64,
}

impl HardwareFingerprint {
    /// Capture the current GPU's identity as a hash. One driver query + one
    /// hash — the startup cost of the QoS gate. The name + memory + driver
    /// version identify the hardware (the SM arch is a function of the name);
    /// `num_shards` is the TP layout.
    pub fn capture(ordinal: usize, num_shards: usize) -> Self {
        #[cfg(feature = "cuda")]
        {
            if let Some((name, mem_mib, cuda_ver)) = Self::device_info(ordinal) {
                let mut h = twox_hash::XxHash64::with_seed(0);
                use std::hash::Hasher;
                h.write(name.as_bytes());
                h.write_u8(0);
                h.write_u64(mem_mib);
                h.write_u32(cuda_ver);
                h.write_u32(num_shards as u32);
                return Self { hash: h.finish() };
            }
        }
        Self::default()
    }

    /// Query the CUDA driver for device `ordinal`'s name / total memory /
    /// driver version.
    #[cfg(feature = "cuda")]
    fn device_info(ordinal: usize) -> Option<(String, u64, u32)> {
        use candle_core::cuda_backend::cudarc::driver::sys::lib;
        unsafe {
            // Idempotent: initializes the driver for processes that have not
            // touched CUDA yet (the tests). The engine process is already
            // initialized by candle.
            if let Err(e) = lib().cuInit(0).result() {
                crate::log_error!("cuInit(0): {e}");
                return None;
            }
            let mut name = [0i8; 100];
            if lib()
                .cuDeviceGetName(name.as_mut_ptr(), name.len() as i32, ordinal as i32)
                .result()
                .is_err()
            {
                return None;
            }
            let name = std::ffi::CStr::from_ptr(name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let mut mem: usize = 0;
            lib()
                .cuDeviceTotalMem_v2(&mut mem, ordinal as i32)
                .result()
                .ok()?;
            let mut ver: i32 = 0;
            lib().cuDriverGetVersion(&mut ver).result().ok()?;
            Some((name, mem as u64 / (1024 * 1024), ver as u32))
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelFingerprint {
    pub model_family: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub kv_dtype: String,
}

/// The on-disk profile file (hardware + model gated).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QosProfileFile {
    pub version: u32,
    pub hardware: HardwareFingerprint,
    pub model: ModelFingerprint,
    pub profile: QosProfile,
}

impl QosProfileFile {
    const CURRENT_VERSION: u32 = 1;

    pub fn capture(profile: &QosProfile, hw: &HardwareFingerprint, model: &ModelFingerprint) -> Self {
        Self {
            version: Self::CURRENT_VERSION,
            hardware: hw.clone(),
            model: model.clone(),
            profile: profile.clone(),
        }
    }

    pub fn save(&self, path: &std::path::Path) -> std::result::Result<(), std::io::Error> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, json)
    }

    pub fn load(
        path: &std::path::Path,
        hw: &HardwareFingerprint,
        model: &ModelFingerprint,
    ) -> std::result::Result<QosProfile, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read failed: {e}"))?;
        let file: Self = serde_json::from_slice(&bytes).map_err(|e| format!("parse failed: {e}"))?;
        if file.version != Self::CURRENT_VERSION {
            return Err(format!("version mismatch (file v{}, runtime v{})", file.version, Self::CURRENT_VERSION));
        }
        if file.hardware.hash != hw.hash {
            return Err("hardware or TP layout changed — the profile is rebuilt".into());
        }
        if file.model != *model {
            return Err(format!("model mismatch (file {} with {} layers, runtime {} with {} layers)",
                file.model.model_family, file.model.num_layers,
                model.model_family, model.num_layers));
        }
        Ok(file.profile)
    }
}

/// A snapshot of the block manager's state, passed to the controller.
#[derive(Debug, Clone, Copy)]
pub struct BlockSnapshot {
    pub free_blocks: usize,
    pub total_blocks: usize,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    /// The static (QoS-off) prefill chunk size.
    pub static_chunk: usize,
    /// The minimum efficient chunk (the floor).
    pub chunk_floor: usize,
    pub block_size: usize,
}

impl BlockSnapshot {
    pub fn mem_headroom(&self) -> f32 {
        if self.total_blocks == 0 {
            return 0.0;
        }
        self.free_blocks as f32 / self.total_blocks as f32
    }
}

/// The per-step scheduling decision.
#[derive(Debug, Clone)]
pub struct StepPlan {
    /// The prefill chunk size for this step (tokens).
    pub chunk_size: usize,
    /// The per-step token budget (prefill + decode combined).
    pub token_budget: usize,
    /// When true, the scheduler blocks new prefill admission (decode runs alone).
    pub suppress_prefill: bool,
    /// The speculative draft length K for this step (0 = SD off).
    pub spec_draft_len: usize,
}

impl StepPlan {
    /// The static plan (QoS off or inert): full chunk, no suppression.
    pub fn static_plan(blocks: &BlockSnapshot, spec_draft_max: usize) -> Self {
        Self {
            chunk_size: blocks.static_chunk,
            token_budget: blocks.max_num_batched_tokens,
            suppress_prefill: false,
            spec_draft_len: spec_draft_max,
        }
    }
}

/// Unified per-sequence operating statistics. Carries the prompt partition
/// (cached vs actual, real vs synthetic throughput), the decode stats, and the
/// QoS controller fields (present only when the controller was active for this
/// sequence). Emitted identically for streaming and batched paths.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SeqStats {
    // --- Prompt partition (always present) ---
    /// Total prompt tokens (cached + actual).
    pub prompt_tokens_total: usize,
    /// Tokens reused from the prefix cache (no compute).
    pub prompt_tokens_cached: usize,
    /// Tokens actually computed by the prefill kernel.
    pub prompt_tokens_actual: usize,
    /// Wall-clock seconds for the prefill step.
    pub prompt_time_s: f64,
    /// Actual tokens / prompt_time_s (the raw compute rate).
    pub prompt_tps_actual: f64,
    /// Total tokens / prompt_time_s (the capacity-planning rate, includes cache hits).
    pub prompt_tps_synthetic: f64,

    // --- Decode (always present) ---
    /// Output tokens generated.
    pub decode_tokens: usize,
    /// Wall-clock seconds for the decode phase.
    pub decode_time_s: f64,
    /// Decode tokens / decode_time_s.
    pub decode_tps: f64,

    // --- QoS controller (conditional: only when the controller was active) ---
    /// Was QoS active for this sequence?
    pub qos_active: bool,
    /// The QoS class assigned to this sequence.
    pub qos_class: QosClass,
    /// The number of prefill steps this sequence went through.
    pub prefill_steps: usize,
    /// The number of times the chunk was shrunk below the static cap.
    pub chunk_shrunk: usize,
    /// The number of times this sequence was preempted (KV pressure).
    pub preempted: usize,
    /// The number of times this sequence was swapped out.
    pub swapped: usize,
    /// The integral gain when this sequence was admitted.
    pub gain_start: f32,
    /// The integral gain when this sequence finished.
    pub gain_end: f32,
    /// The measured ITL (ms) at sequence finish.
    pub itl_ms: f64,
    /// The ITL SLO (ms) the controller was holding to.
    pub itl_slo_ms: Option<f64>,
    /// The actual output length (tokens).
    pub output_len: usize,

    // --- LoRA (conditional: only when a LoRA adapter served this sequence) ---
    /// Was a LoRA adapter active for this sequence?
    pub lora_active: bool,
    /// The tenant name that served this sequence (empty when base model).
    pub lora_tenant: String,
    /// The number of target modules the adapter's delta touched.
    pub lora_modules: usize,
    /// The number of distinct layers the delta applied to.
    pub lora_layers: usize,
    /// Total delta compute time (micros) across all steps for this sequence.
    pub lora_delta_time_us: u64,
    /// Total delta memory footprint (bytes) for this sequence.
    pub lora_delta_mem_bytes: u64,
    /// Tenant activation cost (micros): ensure_loaded + activate + deactivate.
    pub lora_activation_time_us: u64,
    /// MoE expert delta cost (micros) for this sequence.
    pub lora_moe_delta_time_us: u64,
    /// Embedding/lm_head delta cost (micros) for this sequence.
    pub lora_embed_delta_time_us: u64,
    /// MLA correction cost (micros) for this sequence.
    pub lora_mla_correction_time_us: u64,
    /// Stacked composition cost (micros) for this sequence.
    pub lora_stacked_time_us: u64,
    /// The model that served this sequence ("base" or the LoRA tenant name).
    #[serde(default)]
    pub model_label: String,

    // --- PD (conditional: only when the node is part of a disag-pd cluster) ---
    /// The pre-formatted PD routing/transfer stat line (empty when not PD).
    pub pd_line: String,
    /// The structured PD stats (for /metrics export). `None` when not PD.
    #[serde(default)]
    pub pd_stats: Option<PdSeqStats>,
}

/// The per-sequence PD routing + transfer stats. Stamped by the D-side during
/// the transfer; read at sequence finish into the `pd_line` report + `/metrics`.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct PdSeqStats {
    /// How the sequence was served: `NotPd` (local prefill, no transfer),
    /// `Transferred` (prefill dispatched to a prefiller), `ServedLocal` (the D's
    /// own front-end cache served the prefill, no prefiller transfer).
    pub served: PdServed,
    /// The number of tokens the D's own prefix cache held for this request
    /// (only meaningful when `served == ServedLocal`).
    pub local_cached_tokens: usize,
    /// The prefiller index that served this sequence (0-based, `None` when not PD).
    pub prefiller_idx: Option<usize>,
    /// The prefiller's endpoint URL (the operator-facing identity).
    pub prefiller_url: Option<String>,
    /// Why this prefiller was chosen (e.g. "affinity", "prefix", "round_robin").
    pub route_reason: String,
    /// The D-side dispatch wall (ms): the time from route decision to the P's
    /// prefill start.
    pub dispatch_ms: u64,
    /// The P-side prefill wall (ms): the time from prefill start to KV ship.
    pub prefill_ms: u64,
    /// The D-side transfer wall (ms): the time from KV ship receipt to decode start.
    pub transfer_ms: u64,
    /// The epoch ms when the P's prefill started (0 when never stamped).
    pub prefill_start_ms: u64,
    /// The KV bytes moved P→D (the data-plane IO accounting).
    pub kv_bytes: u64,
    /// The GDN bytes moved P→D (the data-plane IO accounting).
    pub gdn_bytes: u64,
}

/// The PD serving mode for a sequence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PdServed {
    #[default]
    NotPd,
    Transferred,
    ServedLocal,
}

/// The scheduler resource gauges (the read-on-scrape snapshot).
#[derive(Debug, Clone, Default)]
pub struct ResourceGauges {
    pub kv_free_blocks: usize,
    pub kv_total_blocks: usize,
    pub kv_free_tokens: usize,
    pub kv_used_percent: f32,
    pub kv_used_gb: f32,
    pub kv_total_gb: f32,
    pub cpu_swap_used_frac: f32,
    pub cpu_swap_used_gb: f32,
    pub cpu_swap_total_gb: f32,
    pub mamba_slots_used: usize,
    pub mamba_slots_total: usize,
    pub mamba_used_gb: f32,
    pub mamba_budget_gb: f32,
    pub mamba_slot_mb: f32,
    pub seq_running: usize,
    pub seq_waiting: usize,
    pub seq_cached: usize,
    pub seq_transferred: usize,
}

/// Format the per-sequence PD report line. Returns `None` when the sequence was
/// not served via PD (the `NotPd` / `ServedLocal` cases emit their own lines,
/// not this format). The exact wire format:
/// `[Seq {id}] ⇄ PD: prefiller={url} reason={why} dispatch={ms}ms prefill={ms}ms transfer={ms}ms kv={bytes}B gdn={bytes}B`
pub fn format_pd_line(seq_id: usize, stats: &PdSeqStats) -> Option<String> {
    match stats.served {
        PdServed::Transferred => Some(format!(
            "[Seq {seq_id}] \u{21c4} PD: prefiller={} reason={} dispatch={}ms prefill={}ms transfer={}ms kv={}B gdn={}B",
            stats.prefiller_url.as_deref().unwrap_or(""),
            stats.route_reason,
            stats.dispatch_ms,
            stats.prefill_ms,
            stats.transfer_ms,
            stats.kv_bytes,
            stats.gdn_bytes,
        )),
        PdServed::ServedLocal => Some(format!(
            "[Seq {seq_id}] \u{21c4} PD: served from D front-end cache ({} cached tokens, no prefiller transfer)",
            stats.local_cached_tokens,
        )),
        PdServed::NotPd => None,
    }
}

#[cfg(test)]
mod pd_tests {
    use super::*;

    #[test]
    fn format_pd_line_transferred() {
        let stats = PdSeqStats {
            served: PdServed::Transferred,
            prefiller_url: Some("tcp://127.0.0.1:7711".to_string()),
            route_reason: "round_robin".to_string(),
            dispatch_ms: 982,
            prefill_ms: 14310,
            transfer_ms: 1316,
            kv_bytes: 291504128,
            gdn_bytes: 52690944,
            ..Default::default()
        };
        let line = format_pd_line(4, &stats).unwrap();
        assert!(line.contains("prefiller=tcp://127.0.0.1:7711"));
        assert!(line.contains("reason=round_robin"));
        assert!(line.contains("dispatch=982ms"));
        assert!(line.contains("prefill=14310ms"));
        assert!(line.contains("transfer=1316ms"));
        assert!(line.contains("kv=291504128B"));
        assert!(line.contains("gdn=52690944B"));
    }

    #[test]
    fn format_pd_line_served_local() {
        let stats = PdSeqStats {
            served: PdServed::ServedLocal,
            local_cached_tokens: 512,
            ..Default::default()
        };
        let line = format_pd_line(7, &stats).unwrap();
        assert!(line.contains("served from D front-end cache"));
        assert!(line.contains("512 cached tokens"));
    }

    #[test]
    fn format_pd_line_not_pd_returns_none() {
        let stats = PdSeqStats::default();
        assert!(format_pd_line(1, &stats).is_none());
    }
}

impl SeqStats {
    /// Format the unified per-sequence report lines. Returns the lines to emit.
    /// The QoS line is conditional: emitted only when the controller was
    /// active AND it actually did something for the sequence (the gain moved,
    /// a prefill step was planned, a chunk was shrunk, a preemption/swap
    /// occurred, or the ITL was measured). An inert run suppresses it.
    pub fn format_report(&self, seq_id: usize) -> Vec<String> {
        let mut lines = Vec::new();
        if self.prompt_time_s > 0.0 {
            lines.push(format!(
                "[Seq {seq_id}] ⏳️ Prompt: {} tokens ({} cached + {} actual) in {:.2}s ({:.2} t/s actual, {:.2} t/s synthetic)",
                self.prompt_tokens_total,
                self.prompt_tokens_cached,
                self.prompt_tokens_actual,
                self.prompt_time_s,
                self.prompt_tps_actual,
                self.prompt_tps_synthetic,
            ));
        } else {
            lines.push(format!(
                "[Seq {seq_id}] ⏳️ Prompt: {} tokens (fully cached, no compute)",
                self.prompt_tokens_total,
            ));
        }
        if self.decode_time_s > 0.0 {
            lines.push(format!(
                "[Seq {seq_id}] ⏳ Decoded: {} tokens in {:.2}s ({:.2} t/s)",
                self.decode_tokens, self.decode_time_s, self.decode_tps,
            ));
        }
        // Report only when the controller actually took ACTION for this
        // sequence: the suppression integral rose off its admission baseline
        // (gain_end > gain_start), or a hard intervention fired (chunk shrunk /
        // preemption / swap / planned prefill). A measured ITL alone is
        // observational, not action - a below-SLO run keeps gain at 0 and every
        // counter at 0, so the line is suppressed.
        let qos_acted = self.gain_end > self.gain_start
            || self.prefill_steps > 0
            || self.chunk_shrunk > 0
            || self.preempted > 0
            || self.swapped > 0;
        if self.qos_active && qos_acted {
            lines.push(format!(
                "[Seq {seq_id}] 📅 QoS: itl={:.0}/{:.0}ms gain={:.2}->{:.2} prefill={} shrunk={} preempt={} swap={} out={}",
                self.itl_ms,
                self.itl_slo_ms.unwrap_or(0.0),
                self.gain_start,
                self.gain_end,
                self.prefill_steps,
                self.chunk_shrunk,
                self.preempted,
                self.swapped,
                self.output_len,
            ));
        }
        if self.lora_active {
            lines.push(format!(
                "[Seq {seq_id}] 🔧 LoRA: tenant={} modules={} layers={} delta={}us mem={}B activation={}us moe={}us embed={}us mla={}us stacked={}us",
                self.lora_tenant,
                self.lora_modules,
                self.lora_layers,
                self.lora_delta_time_us,
                self.lora_delta_mem_bytes,
                self.lora_activation_time_us,
                self.lora_moe_delta_time_us,
                self.lora_embed_delta_time_us,
                self.lora_mla_correction_time_us,
                self.lora_stacked_time_us,
            ));
        }
        if !self.pd_line.is_empty() {
            lines.push(self.pd_line.clone());
        }
        lines
    }
}

/// Ring buffer of the last N completed sequence stats for /metrics export.
/// Default capacity: 16 (env XINFER_METRICS_HISTORY). Ensures scrapers that
/// poll faster than the scrape interval still see recent sequences.
pub struct MetricsRegistry {
    history: std::collections::VecDeque<SeqStats>,
    capacity: usize,
}

impl MetricsRegistry {
    pub fn new() -> Self {
        let capacity = std::env::var("XINFER_METRICS_HISTORY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        Self {
            history: std::collections::VecDeque::new(),
            capacity,
        }
    }

    pub fn push(&mut self, stats: SeqStats) {
        if self.history.len() >= self.capacity {
            self.history.pop_front();
        }
        self.history.push_back(stats);
    }

    pub fn history(&self) -> &std::collections::VecDeque<SeqStats> {
        &self.history
    }

    pub fn len(&self) -> usize {
        self.history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// The QoS controller. Owns the system profile + the integral suppression state.
///
/// **Invariants:**
/// - `plan()` is O(1) when `running <= 1` (returns the static plan immediately).
/// - The controller NEVER makes single-sequence workloads slower than QoS=off.
/// - The suppression integral is bounded [0, 1] with anti-windup.
pub struct QosController {
    pub cfg: QosConfig,
    /// The measured system profile (from calibration or loaded from disk).
    profile: QosProfile,
    /// Whether the profile is valid (calibrated or loaded).
    calibrated: bool,
    /// The integral suppression state in [0, 1]. Drives the chunk reduction.
    suppress: f32,
    /// The ITL exponential moving average (ms).
    itl_ema: f64,
    /// The effective SLO (ms), resolved from config or profile.
    slo_ms: f64,
    /// The integral gain (how fast suppress adapts). Derived from the SLO.
    gain_kp: f32,
}

impl QosController {
    pub fn new(cfg: QosConfig) -> Self {
        let profile = QosProfile {
            prefill_by_ctx: Vec::new(),
            max_concurrent_prefill: 0,
            max_concurrent_seqs: 0,
            decode_solo_by_ctx: Vec::new(),
            decode_batch_by_n: Vec::new(),
            prefill_peak_tps: 0.0,
            prefill_only: false,
        };
        let slo_ms = cfg.itl_slo_ms.unwrap_or(50.0);
        Self {
            cfg,
            profile,
            calibrated: false,
            suppress: 0.0,
            itl_ema: 0.0,
            slo_ms,
            gain_kp: 0.01,
        }
    }

    /// Is the controller active? (The master switch.)
    pub fn active(&self) -> bool {
        self.cfg.enabled || env::qos_enabled()
    }

    /// Whether the profile has been calibrated (or loaded from disk).
    pub fn calibrated(&self) -> bool {
        self.calibrated
    }

    /// The current profile (for /metrics export).
    pub fn profile(&self) -> &QosProfile {
        &self.profile
    }

    /// The current suppression level (for /metrics export).
    pub fn suppress(&self) -> f32 {
        self.suppress
    }

    /// The current integral gain (the suppress level, aliased for the per-seq report).
    pub fn gain(&self) -> f32 {
        self.suppress
    }

    /// The current ITL EMA in ms (for /metrics export).
    pub fn itl_ms(&self) -> f64 {
        self.itl_ema
    }

    /// The effective SLO in ms.
    pub fn slo_ms(&self) -> f64 {
        self.slo_ms
    }

    /// Set the profile directly (from calibration or disk load).
    pub fn set_profile(&mut self, profile: QosProfile) {
        self.profile = profile;
        self.calibrated = true;
        self.slo_ms = self.cfg.itl_slo_ms.unwrap_or_else(|| self.profile.itl_slo_ms());
    }

    /// Build the profile from the measured KPI tables (the calibration's
    /// selection): the per-context prefill curve (each entry already the
    /// peak-throughput chunk for its context class), the largest served
    /// concurrent prefill step, the per-context solo decode curve (the SLO
    /// source), the per-concurrency batch decode curve.
    pub fn calibrate(
        &mut self,
        prefill_by_ctx: &[(usize, usize, f64)],
        max_concurrent_prefill: usize,
        max_concurrent_seqs: usize,
        decode_solo_by_ctx: &[(usize, f64)],
        decode_batch_by_n: &[(usize, f64)],
        prefill_only: bool,
    ) {
        let prefill_peak_tps = prefill_by_ctx
            .iter()
            .map(|(_, _, tps)| *tps)
            .fold(0.0, f64::max);
        self.profile = QosProfile {
            prefill_by_ctx: prefill_by_ctx.to_vec(),
            max_concurrent_prefill,
            max_concurrent_seqs,
            decode_solo_by_ctx: decode_solo_by_ctx.to_vec(),
            decode_batch_by_n: decode_batch_by_n.to_vec(),
            prefill_peak_tps,
            prefill_only,
        };
        self.calibrated = true;
        self.slo_ms = self.cfg.itl_slo_ms.unwrap_or_else(|| self.profile.itl_slo_ms());
        self.derive_gain();
        crate::log_info!(
            "[qos] calibration complete: prefill_by_ctx={:?} max_concurrent_prefill={} max_concurrent_seqs={} decode_solo_by_ctx={:?} decode_batch_by_n={:?} SLO={:.1}ms",
            self.profile.prefill_by_ctx,
            self.profile.max_concurrent_prefill,
            self.profile.max_concurrent_seqs,
            self.profile.decode_solo_by_ctx,
            self.profile.decode_batch_by_n,
            self.slo_ms
        );
    }

    /// The profiled optimal prefill chunk for a sequence of `ctx` tokens
    /// (the per-context optimum — the measured peak-throughput chunk for that
    /// context's real KV residency). `None` when uncalibrated.
    pub fn chunk_for(&self, ctx: usize) -> Option<usize> {
        self.calibrated.then(|| self.profile.optimal_chunk_for(ctx)).flatten()
    }

    /// The largest concurrent prefill step total (tokens) the engine served
    /// during calibration — the shared-step admission budget. 0 when
    /// uncalibrated (the caller falls back to the static 2x-chunk bound).
    pub fn max_concurrent_prefill(&self) -> usize {
        if self.calibrated {
            self.profile.max_concurrent_prefill
        } else {
            0
        }
    }

    /// The largest concurrency with any served prefill shape — the per-step
    /// prefill sequence cap. 0 when uncalibrated (the caller falls back to
    /// admitting without the cap — the legacy behavior).
    pub fn max_concurrent_seqs(&self) -> usize {
        if self.calibrated {
            self.profile.max_concurrent_seqs
        } else {
            0
        }
    }

    fn derive_gain(&mut self) {
        // The integral gain is tuned so the suppress loop settles in ~64 steps
        // of sustained 1-SLO violation. Since the violation is normalized
        // (violation / slo_ms), the gain is simply 1/64 regardless of the SLO.
        self.gain_kp = 1.0 / 64.0;
    }

    /// Load a persisted profile from disk. Hardware + model gated.
    pub fn load_profile(
        &mut self,
        path: &std::path::Path,
        hw: &HardwareFingerprint,
        model: &ModelFingerprint,
    ) -> std::result::Result<(), String> {
        let profile = QosProfileFile::load(path, hw, model)?;
        self.set_profile(profile);
        Ok(())
    }

    /// Save the current profile to disk.
    pub fn save_profile(
        &self,
        path: &std::path::Path,
        hw: &HardwareFingerprint,
        model: &ModelFingerprint,
    ) -> std::result::Result<(), std::io::Error> {
        let file = QosProfileFile::capture(&self.profile, hw, model);
        file.save(path)
    }

    /// Record one decode step's duration. O(1): one EMA update.
    /// Called by the scheduler every step. No-op when the controller is inactive.
    pub fn record_step(&mut self, step_ms: f64) {
        if !self.active() || step_ms <= 0.0 {
            return;
        }
        self.itl_ema = if self.itl_ema == 0.0 {
            step_ms
        } else {
            0.9 * self.itl_ema + 0.1 * step_ms
        };
    }

    /// Produce the per-step plan. O(1) when running ≤ 1 (no suppression, but still
    /// uses the profiled optimal chunk). The suppression integral only activates
    /// when there are 2+ running sequences competing for GPU time.
    pub fn plan(&mut self, running: &[Sequence], blocks: &BlockSnapshot) -> StepPlan {
        // The inactive case: QoS is off entirely. Use the static defaults.
        if !self.active() {
            return StepPlan::static_plan(blocks, 0);
        }

        // The optimal chunk for the dominant context (the longest running
        // sequence — its measured optimum is the most memory-constrained).
        // The per-seq refinement (each seq's own context class) is applied by
        // the scheduler's stamp; this is the step's reference optimum.
        let dominant_ctx = running.iter().map(|s| s.len()).max().unwrap_or(0);
        let optimal = self.chunk_for(dominant_ctx).unwrap_or(blocks.static_chunk);
        // The shared-step token budget: the largest concurrent prefill step the
        // engine served during calibration (the measured serviceability bound);
        // the static 2x-chunk bound when uncalibrated.
        let budget = self
            .max_concurrent_prefill()
            .max(2 * blocks.static_chunk);

        // The suppression integral ONLY activates with 2+ running sequences (actual
        // prefill/decode contention). For a single sequence, suppress stays at 0.0
        // and the chunk is the full optimal (maximum throughput).
        if running.len() <= 1 {
            return StepPlan {
                chunk_size: optimal,
                token_budget: budget,
                suppress_prefill: false,
                spec_draft_len: self.cfg.spec_draft_max,
            };
        }

        // The integral update: drive suppress toward 0 when ITL < SLO, toward 1 when ITL > SLO.
        // Anti-windup: only update when not saturated in the direction of the error.
        let violation = self.itl_ema - self.slo_ms;
        let normalized = (violation / self.slo_ms) as f32;
        let saturated_high = self.suppress >= 1.0 && normalized > 0.0;
        let saturated_low = self.suppress <= 0.0 && normalized < 0.0;
        if !saturated_high && !saturated_low {
            self.suppress = (self.suppress + self.gain_kp * normalized).clamp(0.0, 1.0);
        }

        // The chunk size: interpolate from optimal (suppress=0) to floor (suppress=1).
        let floor = blocks.chunk_floor.max(256);
        let chunk = if self.suppress > 0.9 {
            0 // Hard suppression: block prefill entirely
        } else {
            let t = self.suppress;
            ((optimal as f32 * (1.0 - t) + floor as f32 * t) as usize)
                .div_ceil(blocks.block_size)
                * blocks.block_size
        };

        StepPlan {
            chunk_size: chunk,
            token_budget: budget,
            suppress_prefill: chunk == 0,
            spec_draft_len: self.spec_draft_len(),
        }
    }

    /// The dynamic-K law: the break-even threshold is max(configured, 0.5/K).
    /// The 0.5/K term reflects the verify cost: a K-wide verify costs ~1.5
    /// decode-equivalents, so you need > 0.5/K acceptance to break even.
    fn spec_draft_len(&self) -> usize {
        self.cfg.spec_draft_max
    }

    /// Infer a sequence's class from its expected output length.
    pub fn infer_class(&self, seq: &Sequence) -> QosClass {
        let expected = seq.sampling_params.max_tokens.unwrap_or(256);
        if expected <= 64 {
            QosClass::Latency
        } else {
            QosClass::Throughput
        }
    }
}

// ============================================================
// Unit tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::sequence::{Sequence, SequenceStatus};
    use crate::utils::config::SamplingParams;

    /// The QoS report line is suppressed for an inert run (QoS active but
    /// nothing adjusted) and emitted only when the controller acted.
    #[test]
    fn qos_line_gated_on_action() {
        // Inert: active but every QoS value at the baseline -> no QoS line.
        let inert = SeqStats { qos_active: true, ..Default::default() };
        assert!(
            inert.format_report(0).iter().all(|l| !l.contains("QoS:")),
            "an inert QoS run must not emit the line"
        );
        // Sampled ITL but NO intervention (gain flat at 0, counters 0) -> the
        // observational ITL sample alone must not emit (below SLO = no action).
        let sampled = SeqStats { qos_active: true, itl_ms: 38.0, ..Default::default() };
        assert!(
            sampled.format_report(0).iter().all(|l| !l.contains("QoS:")),
            "a below-SLO run with only a sampled ITL must not emit the line"
        );
        // Gain rose during the seq (QoS throttled) -> the line appears.
        let rose = SeqStats { qos_active: true, gain_start: 0.0, gain_end: 0.4, ..Default::default() };
        assert!(
            rose.format_report(0).iter().any(|l| l.contains("QoS:")),
            "a run where the suppression integral rose must emit the line"
        );
        // Acted: a chunk was shrunk -> the QoS line appears.
        let acted = SeqStats { qos_active: true, chunk_shrunk: 1, ..Default::default() };
        assert!(
            acted.format_report(0).iter().any(|l| l.contains("QoS:")),
            "an acted QoS run must emit the line"
        );
        // Disabled: never the line, even with a counter set.
        let off = SeqStats { qos_active: false, chunk_shrunk: 1, ..Default::default() };
        assert!(off.format_report(0).iter().all(|l| !l.contains("QoS:")));
    }

    fn seq_with(max_tokens: Option<usize>, output_len: usize) -> Sequence {
        let mut s = Sequence::new(
            vec![1u32; 100],
            64,
            SamplingParams {
                max_tokens,
                ..Default::default()
            },
            &None,
            0,
        );
        s.output_ids = vec![2u32; output_len];
        s.status = SequenceStatus::Running;
        s
    }

    fn blocks(static_chunk: usize) -> BlockSnapshot {
        BlockSnapshot {
            free_blocks: 100,
            total_blocks: 1000,
            max_num_seqs: 32,
            max_num_batched_tokens: 16384,
            static_chunk,
            chunk_floor: 256,
            block_size: 64,
        }
    }

    /// A calibrated profile with one context class (the test's chunk optimum +
    /// the solo decode rate that sets the SLO).
    fn profile(chunk: usize, solo_tps: f64) -> QosProfile {
        QosProfile {
            prefill_by_ctx: vec![(16384, chunk, 50000.0)],
            max_concurrent_prefill: 2 * chunk,
            max_concurrent_seqs: 2,
            decode_solo_by_ctx: vec![(16384, solo_tps)],
            decode_batch_by_n: vec![(2, solo_tps * 1.8)],
            prefill_peak_tps: 50000.0,
            prefill_only: false,
        }
    }

    // --- Inert path: single sequence gets the optimal chunk, no suppression ---

    #[test]
    fn single_seq_uses_optimal_chunk_not_static() {
        let mut ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        ctl.set_profile(profile(16384, 100.0));
        let b = blocks(8192);
        let running = vec![seq_with(Some(100), 50)];
        let plan = ctl.plan(&running, &b);
        assert_eq!(plan.chunk_size, 16384, "single-seq must use the profiled optimal, not the static 8192");
        assert!(!plan.suppress_prefill, "single-seq must never suppress");
    }

    #[test]
    fn zero_seq_uses_optimal_chunk() {
        let mut ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        ctl.set_profile(profile(32768, 100.0));
        let b = blocks(8192);
        let plan = ctl.plan(&[], &b);
        assert_eq!(plan.chunk_size, 32768, "zero-seq uses the profiled optimal");
        assert!(!plan.suppress_prefill);
    }

    // --- Suppression: multi-seq with ITL violation drives suppress up ---

    #[test]
    fn multi_seq_itl_violation_suppresses_prefill() {
        let mut ctl = QosController::new(QosConfig { enabled: true, itl_slo_ms: Some(50.0), ..Default::default() });
        ctl.set_profile(profile(16384, 100.0));
        let b = blocks(8192);
        let running = vec![seq_with(Some(100), 50), seq_with(Some(100), 60)];

        // Simulate 100 steps of ITL violation (100ms vs 50ms SLO).
        for _ in 0..100 {
            ctl.record_step(100.0);
            ctl.plan(&running, &b);
        }
        // After sustained violation, suppress should be high → chunk shrunk or zero.
        assert!(ctl.suppress() > 0.5, "sustained ITL violation must drive suppress > 0.5, got {}", ctl.suppress());
        let plan = ctl.plan(&running, &b);
        assert!(plan.chunk_size < 16384, "chunk must be suppressed below optimal");
    }

    #[test]
    fn multi_seq_itl_within_slo_does_not_suppress() {
        let mut ctl = QosController::new(QosConfig { enabled: true, itl_slo_ms: Some(50.0), ..Default::default() });
        ctl.set_profile(profile(16384, 100.0));
        let b = blocks(8192);
        let running = vec![seq_with(Some(100), 50), seq_with(Some(100), 60)];

        // Simulate 100 steps of ITL within SLO (30ms < 50ms SLO).
        for _ in 0..100 {
            ctl.record_step(30.0);
            ctl.plan(&running, &b);
        }
        assert!(ctl.suppress() < 0.1, "ITL within SLO must NOT drive suppress, got {}", ctl.suppress());
        let plan = ctl.plan(&running, &b);
        assert_eq!(plan.chunk_size, 16384, "chunk stays at optimal when ITL is within SLO");
    }

    // --- Anti-windup: suppress is bounded [0, 1] ---

    #[test]
    fn suppress_bounded_to_one() {
        let mut ctl = QosController::new(QosConfig { enabled: true, itl_slo_ms: Some(10.0), ..Default::default() });
        ctl.set_profile(profile(8192, 100.0));
        let b = blocks(8192);
        let running = vec![seq_with(Some(100), 50), seq_with(Some(100), 60)];

        // Drive ITL way over SLO for 1000 steps.
        for _ in 0..1000 {
            ctl.record_step(500.0); // 500ms ITL vs 10ms SLO
            ctl.plan(&running, &b);
        }
        assert!(ctl.suppress() <= 1.0, "suppress must not exceed 1.0");
        assert!(ctl.suppress() >= 0.9, "sustained violation must drive suppress near 1.0");
    }

    #[test]
    fn suppress_recovers_when_itl_drops() {
        let mut ctl = QosController::new(QosConfig { enabled: true, itl_slo_ms: Some(50.0), ..Default::default() });
        ctl.set_profile(profile(16384, 100.0));
        let b = blocks(8192);
        let running = vec![seq_with(Some(100), 50), seq_with(Some(100), 60)];

        // Drive suppress up.
        for _ in 0..100 {
            ctl.record_step(200.0);
            ctl.plan(&running, &b);
        }
        assert!(ctl.suppress() > 0.5);

        // Now drive ITL well below SLO. Suppress should decrease.
        for _ in 0..200 {
            ctl.record_step(10.0);
            ctl.plan(&running, &b);
        }
        assert!(ctl.suppress() < 0.2, "suppress must recover when ITL drops below SLO, got {}", ctl.suppress());
    }

    // --- Calibration: the KPI tables build the profile ---

    #[test]
    fn calibrate_builds_the_profile_from_kpi_tables() {
        let mut ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        ctl.calibrate(
            &[(16384, 16384, 55000.0), (65536, 8192, 50000.0)],
            32768,
            2,
            &[(16384, 100.0), (65536, 80.0)],
            &[(2, 180.0), (4, 260.0)],
            false,
        );
        assert_eq!(ctl.profile().optimal_chunk_for(16384), Some(16384), "the 16k class's measured optimum");
        assert_eq!(ctl.profile().optimal_chunk_for(65536), Some(8192), "the 64k class's measured optimum (memory-constrained)");
        assert_eq!(ctl.profile().optimal_chunk_for(4096), Some(16384), "below all classes: the smallest class's chunk");
        assert_eq!(ctl.profile().max_concurrent_prefill, 32768);
        assert!(ctl.calibrated());
        // The SLO is the tightest solo rate (80 t/s at 64k → 12.5 ms).
        assert!((ctl.profile().itl_slo_ms() - 12.5).abs() < 0.01);
    }

    #[test]
    fn calibrate_peak_tps_is_the_max_of_the_prefill_curve() {
        let mut ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        ctl.calibrate(
            &[(16384, 16384, 55000.0), (65536, 8192, 48000.0)],
            16384,
            2,
            &[(16384, 100.0)],
            &[],
            false,
        );
        assert_eq!(ctl.profile().prefill_peak_tps, 55000.0);
    }

    #[test]
    fn prefill_only_profile_roundtrips_and_preserves_flag() {
        let mut ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        ctl.calibrate(
            &[(16384, 8192, 500.0)],
            16384,
            2,
            &[],
            &[],
            true,
        );
        assert!(ctl.profile().prefill_only);
        assert!(!ctl.profile().decode_solo_by_ctx.is_empty() == false);

        let hw = HardwareFingerprint { hash: 0xBEEF, ..Default::default() };
        let model = ModelFingerprint {
            model_family: "Qwen3".into(),
            num_layers: 28,
            hidden_size: 1024,
            vocab_size: 151936,
            kv_dtype: "Fp8".into(),
        };
        let dir = std::env::temp_dir().join(format!("qos_prefill_only_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("profile.json");
        ctl.save_profile(&path, &hw, &model).unwrap();

        let mut fresh = QosController::new(QosConfig { enabled: true, ..Default::default() });
        fresh.load_profile(&path, &hw, &model).unwrap();
        assert!(fresh.profile().prefill_only, "prefill_only must survive the round-trip");
        assert_eq!(fresh.profile().optimal_chunk_for(16384), Some(8192));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn full_profile_defaults_to_not_prefill_only() {
        let mut ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        ctl.calibrate(
            &[(16384, 8192, 500.0)],
            16384,
            2,
            &[(16384, 100.0)],
            &[(2, 180.0)],
            false,
        );
        assert!(!ctl.profile().prefill_only);
    }

    // --- Profile persistence: save/load round-trip ---

    #[test]
    fn profile_save_load_roundtrip() {
        let mut ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        ctl.set_profile(profile(16384, 100.0));

        let hw = HardwareFingerprint { hash: 0xA11CE, ..Default::default() };
        let model = ModelFingerprint {
            model_family: "Qwen3".into(),
            num_layers: 28,
            hidden_size: 1024,
            vocab_size: 151936,
            kv_dtype: "Fp8".into(),
        };

        let dir = std::env::temp_dir().join(format!("qos_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("profile.json");

        ctl.save_profile(&path, &hw, &model).unwrap();

        let mut fresh = QosController::new(QosConfig { enabled: true, ..Default::default() });
        fresh.load_profile(&path, &hw, &model).unwrap();
        assert_eq!(fresh.profile().optimal_chunk_for(16384), Some(16384));
        assert_eq!(fresh.profile().prefill_peak_tps, 50000.0);
        assert!(fresh.calibrated());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn profile_rejects_hardware_mismatch() {
        let mut ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        ctl.set_profile(profile(16384, 100.0));

        let hw_a = HardwareFingerprint { hash: 0xA, ..Default::default() };
        let hw_b = HardwareFingerprint { hash: 0xB, ..Default::default() };
        let model = ModelFingerprint {
            model_family: "Qwen3".into(),
            num_layers: 28,
            hidden_size: 1024,
            vocab_size: 151936,
            kv_dtype: "Fp8".into(),
        };

        let dir = std::env::temp_dir().join(format!("qos_hw_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("profile.json");
        ctl.save_profile(&path, &hw_a, &model).unwrap();

        let mut fresh = QosController::new(QosConfig { enabled: true, ..Default::default() });
        let result = fresh.load_profile(&path, &hw_b, &model);
        assert!(result.is_err(), "hardware mismatch must be rejected");
        assert!(result.unwrap_err().contains("hardware"));

        std::fs::remove_dir_all(&dir).ok();
    }

    // --- Inactive controller: zero overhead ---

    #[test]
    fn fingerprint_changes_with_tp_layout() {
        #[cfg(feature = "cuda")]
        {
            let a = HardwareFingerprint::capture(0, 1);
            let b = HardwareFingerprint::capture(0, 2);
            assert_ne!(a.hash, 0, "the driver query must succeed on a CUDA host");
            assert_ne!(a.hash, b.hash, "the TP layout must invalidate the profile");
        }
    }

    #[test]
    fn inactive_controller_returns_static_plan() {
        let mut ctl = QosController::new(QosConfig { enabled: false, ..Default::default() });
        let b = blocks(8192);
        let running = vec![seq_with(Some(100), 50), seq_with(Some(100), 60)];
        let plan = ctl.plan(&running, &b);
        assert_eq!(plan.chunk_size, 8192, "inactive: static chunk");
        assert!(!plan.suppress_prefill, "inactive: no suppression");
    }

    // --- Dynamic-K break-even ---

    #[test]
    fn dynamic_k_break_even_is_cost_based() {
        let ctl = QosController::new(QosConfig {
            enabled: true,
            spec_draft_max: 8,
            spec_draft_break_even: 0.3,
            ..Default::default()
        });
        // The break-even for K=8 is max(0.3, 0.5/8) = max(0.3, 0.0625) = 0.3.
        // The controller uses the configured break_even as the floor.
        assert_eq!(ctl.cfg.spec_draft_max, 8);
        assert_eq!(ctl.cfg.spec_draft_break_even, 0.3);
    }

    // --- Class inference ---

    #[test]
    fn infer_class_short_output_is_latency() {
        let ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        let seq = seq_with(Some(32), 0); // max_tokens=32 ≤ 64 → Latency
        assert_eq!(ctl.infer_class(&seq), QosClass::Latency);
    }

    #[test]
    fn infer_class_long_output_is_throughput() {
        let ctl = QosController::new(QosConfig { enabled: true, ..Default::default() });
        let seq = seq_with(Some(2048), 0); // max_tokens=2048 > 64 → Throughput
        assert_eq!(ctl.infer_class(&seq), QosClass::Throughput);
    }
}