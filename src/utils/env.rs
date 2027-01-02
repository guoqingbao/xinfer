use std::env;
use std::sync::OnceLock;

pub const MAMBA_SNAPSHOT_BLOCK_STRIDE_ENV: &str = "XINFER_MAMBA_SNAPSHOT_STRIDE_BLOCKS";

pub const STREAM_AS_REASONING_CONTENT_ENV: &str = "XINFER_STREAM_AS_REASONING_CONTENT";

pub const SM90_LOWER_PRECISION_GDN_PREFILL_ENV: &str = "SM90_LOWER_PRECISION_GDN_PREFILL";
/// Select the GDN prefill algorithm: `auto`/`fast` uses the FlashInfer SM90
/// chunked kernel when the build and device support it, `exact` forces the
/// reference sequential recurrence.
pub const GDN_PREFILL_ENV: &str = "XINFER_GDN_PREFILL";

pub const CUDA_FFN_CACHE_ENV: &str = "XINFER_CUDA_FFN_CACHE_MB";
pub const MOE_OFFLOAD_ENV: &str = "XINFER_MOE_OFFLOAD";

static STREAM_AS_REASONING_CONTENT: OnceLock<bool> = OnceLock::new();
static MOE_OFFLOAD: OnceLock<Option<f32>> = OnceLock::new();

pub const MOE_OFFLOAD_PROFILE_ENV: &str = "XINFER_MOE_OFFLOAD_PROFILE";
static MOE_OFFLOAD_PROFILE: OnceLock<bool> = OnceLock::new();

/// Per-call timing breakdown for MoE expert offload (adds device syncs).
pub fn moe_offload_profile() -> bool {
    *MOE_OFFLOAD_PROFILE.get_or_init(|| {
        env::var(MOE_OFFLOAD_PROFILE_ENV)
            .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
            .unwrap_or(false)
    })
}

/// Fraction (0, 1) of each MoE layer's experts kept on GPU; the rest stay in host RAM.
/// `auto` returns 0.0: layers start with the minimum slots and grow to fill free VRAM
/// after loading (see `moe_offload::budget`).
pub fn moe_offload_rate() -> Option<f32> {
    *MOE_OFFLOAD.get_or_init(|| {
        let raw = env::var(MOE_OFFLOAD_ENV).ok()?;
        match raw.trim().parse::<f32>() {
            _ if raw.trim().eq_ignore_ascii_case("auto") => Some(0.0),
            Ok(r) if r > 0.0 && r < 1.0 => Some(r),
            _ => {
                crate::log_warn!(
                    "Invalid {MOE_OFFLOAD_ENV}='{raw}', expected auto or 0 < value < 1. Offload disabled."
                );
                None
            }
        }
    })
}

pub fn moe_offload_auto() -> bool {
    moe_offload_rate() == Some(0.0)
}

pub const MOE_OFFLOAD_RESERVE_ENV: &str = "XINFER_MOE_OFFLOAD_RESERVE_GB";

/// VRAM (bytes) that `XINFER_MOE_OFFLOAD=auto` leaves free for the KV cache and workspaces.
pub fn moe_offload_reserve_bytes() -> usize {
    let gb = env::var(MOE_OFFLOAD_RESERVE_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| *v >= 0.0)
        .unwrap_or(2.5);
    (gb * (1u64 << 30) as f64) as usize
}
static SM90_LOWER_PRECISION_GDN_PREFILL: OnceLock<bool> = OnceLock::new();

#[cfg(feature = "cuda")]
pub fn compensated_gdn_prefill() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        env::var(GDN_PREFILL_ENV)
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "exact" | "0" | "false" | "no"
                )
            })
            .unwrap_or(true)
    })
}

pub fn sm90_lower_precision_gdn_prefill() -> bool {
    *SM90_LOWER_PRECISION_GDN_PREFILL.get_or_init(|| {
        // New, explicit control wins. `auto`/`fast` enable the chunked
        // FlashInfer kernel (the launcher itself falls back when the device
        // or build lacks SM90 support). `exact` keeps the reference
        // recurrence. The legacy variable still overrides the default, so
        // existing deployments that set it keep their behavior.
        if let Ok(v) = env::var(GDN_PREFILL_ENV) {
            let v = v.trim().to_ascii_lowercase();
            return matches!(v.as_str(), "1" | "true" | "yes" | "fast" | "chunked");
        }
        // The chunked FlashInfer kernel is SM90-only and uses lower-precision
        // accumulation than the reference recurrence, so it stays opt-in.
        // It matches the reference to BF16 rounding on typical inputs (p50
        // diff 0, p99 ~0.3% of range) but the differential probe shows
        // non-exact states for some input distributions.
        env::var(SM90_LOWER_PRECISION_GDN_PREFILL_ENV)
            .map(|v| matches!(v.trim(), "1" | "true" | "yes" | "TRUE" | "YES"))
            .unwrap_or(false)
    })
}

pub fn stream_as_reasoning_content() -> bool {
    *STREAM_AS_REASONING_CONTENT.get_or_init(|| {
        env::var(STREAM_AS_REASONING_CONTENT_ENV)
            .map(|v| !matches!(v.trim().to_lowercase().as_str(), "0" | "false" | "no"))
            .unwrap_or(true)
    })
}

pub fn pd_debug() -> bool {
    static PD_DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PD_DEBUG.get_or_init(|| {
        env::var("XINFER_PD_DEBUG")
            .map(|v| matches!(v.trim().to_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false)
    })
}

pub fn disagpd_debug() -> bool {
    static DISAGPD_DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISAGPD_DEBUG.get_or_init(|| {
        env::var("XINFER_DISAGPD_DEBUG")
            .map(|v| matches!(v.trim().to_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false)
    })
}

pub fn pd_ship_threshold() -> usize {
    static PD_SHIP_THRESHOLD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PD_SHIP_THRESHOLD.get_or_init(|| {
        env::var("XINFER_PD_SHIP_THRESHOLD")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

pub fn pd_max_local_prefill_tokens() -> usize {
    static PD_MAX_LOCAL_PREFILL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PD_MAX_LOCAL_PREFILL.get_or_init(|| {
        env::var("XINFER_PD_MAX_LOCAL_PREFILL_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4096)
    })
}

pub fn pd_probe_timeout_ms() -> u64 {
    static PD_PROBE_TIMEOUT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PD_PROBE_TIMEOUT.get_or_init(|| {
        env::var("XINFER_PD_PROBE_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(500)
    })
}

/// The ETA ceiling (ms) for a prefiller to be "ready for the next request":
/// the next-most-ready ranking (`remaining_tokens / prefill_tps` must fit under
/// it). Static this pass; the SLO-derived budget is the follow-up.
pub fn pd_ready_threshold_ms() -> u64 {
    static PD_READY_THRESHOLD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PD_READY_THRESHOLD.get_or_init(|| {
        env::var("XINFER_PD_READY_THRESHOLD_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(5000)
    })
}

/// The per-decision probe wait (ms): dispatch runs under the D's engine write
/// lock, so this (not the 500 ms liveness budget) bounds the decision. A peer
/// that has not answered by then is excluded from THIS decision only.
pub fn pd_dispatch_probe_ms() -> u64 {
    static PD_DISPATCH_PROBE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PD_DISPATCH_PROBE.get_or_init(|| {
        env::var("XINFER_PD_DISPATCH_PROBE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(150)
    })
}

/// The P's hold window (ms) for a state package (`needs_state` prefill that
/// has not received its package yet): after it, the P NACKs and the D re-dispatches.
pub fn pd_state_gate_ms() -> u64 {
    static PD_STATE_GATE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PD_STATE_GATE.get_or_init(|| {
        env::var("XINFER_PD_STATE_GATE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2000)
    })
}

/// The east-west ship gain: a peer's residence must be at least
/// `r_target * gain` for the D to relay the holder's package to the target
/// (the ship cost must beat the prefill it saves).
pub fn pd_ew_gain() -> f32 {
    static PD_EW_GAIN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *PD_EW_GAIN.get_or_init(|| {
        env::var("XINFER_PD_EW_GAIN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2.0)
    })
}

/// The bound (ms) on waiting for the east-west relay package (holder -> D ->
/// target): exceeded degrades to a no-ship dispatch to the target (`ew_miss`).
pub fn pd_ship_wait_ms() -> u64 {
    static PD_SHIP_WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PD_SHIP_WAIT.get_or_init(|| {
        env::var("XINFER_PD_SHIP_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(500)
    })
}

/// The re-dispatch cap after a P NACK (the state gate timed out / the package
/// was lost): beyond it the D serves locally (if it fits) or fails the seq.
/// The bounded queue age (ms): a `Queue` decision re-probes each admission
/// tick; after this age the D serves the seq LOCALLY regardless of the local
/// budget (the budget is a preference, not a liveness invariant - an
/// unsatisfiable request must not spin forever).
pub fn pd_queue_max_ms() -> u64 {
    static PD_QUEUE_MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PD_QUEUE_MAX.get_or_init(|| {
        env::var("XINFER_PD_QUEUE_MAX_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(30000)
    })
}

pub fn pd_nack_retries() -> u32 {
    static PD_NACK_RETRIES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PD_NACK_RETRIES.get_or_init(|| {
        env::var("XINFER_PD_NACK_RETRIES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(3)
    })
}

pub fn mamba_snapshot_block_stride_blocks(default: usize) -> usize {
    let default = default.max(1);
    let Ok(raw) = env::var(MAMBA_SNAPSHOT_BLOCK_STRIDE_ENV) else {
        return default;
    };
    match raw.trim().parse::<usize>() {
        Ok(0) => {
            crate::log_warn!(
                "{} must be >= 1, got 0. Falling back to default {}.",
                MAMBA_SNAPSHOT_BLOCK_STRIDE_ENV,
                default
            );
            default
        }
        Ok(v) => v,
        Err(_) => {
            crate::log_warn!(
                "Invalid {}='{}'. Falling back to default {}.",
                MAMBA_SNAPSHOT_BLOCK_STRIDE_ENV,
                raw,
                default
            );
            default
        }
    }
}

pub const DEFAULT_REASONING_MAX_TOKENS_ENV: &str = "XINFER_DEFAULT_REASONING_MAX_TOKENS";
pub const DEFAULT_REASONING_MAX_TOKENS_VALUE: usize = 512;

static DEFAULT_REASONING_MAX_TOKENS: OnceLock<usize> = OnceLock::new();

pub fn default_reasoning_max_tokens() -> usize {
    *DEFAULT_REASONING_MAX_TOKENS.get_or_init(|| {
        env::var(DEFAULT_REASONING_MAX_TOKENS_ENV)
            .map(|raw| {
                raw.trim()
                    .parse::<usize>()
                    .map(|n| {
                        if n == 0 {
                            DEFAULT_REASONING_MAX_TOKENS_VALUE
                        } else {
                            n
                        }
                    })
                    .unwrap_or(DEFAULT_REASONING_MAX_TOKENS_VALUE)
            })
            .unwrap_or(DEFAULT_REASONING_MAX_TOKENS_VALUE)
    })
}

/// Environment variable to disable soft masking for gradient smoothing.
/// When NOT set: soft masking is ENABLED (default behavior).
/// When set to "1", "true", or "yes": soft masking is DISABLED (hard -inf masking).
/// When set to "0", "false", or "no": soft masking is ENABLED.
pub const SOFT_MASK_DISABLED_ENV: &str = "XINFER_SOFT_MASK_DISABLED";

static SOFT_MASK_DISABLED: OnceLock<bool> = OnceLock::new();

pub fn soft_mask_disabled() -> bool {
    *SOFT_MASK_DISABLED.get_or_init(|| {
        env::var(SOFT_MASK_DISABLED_ENV)
            .map(|v| !matches!(v.trim().to_lowercase().as_str(), "0" | "false" | "no"))
            .unwrap_or(false)
    })
}

/// Master switch for the QoS controller. When true, the controller is active
/// (measures ITL, suppresses prefill under contention). When false, the
/// scheduler uses static chunk sizes and FIFO admission (the prior behavior).
/// Default: true (QoS is on by default; set XINFER_QOS=0 to disable).
pub const QOS_ENV: &str = "XINFER_QOS";
static QOS: OnceLock<bool> = OnceLock::new();

pub fn qos_enabled() -> bool {
    *QOS.get_or_init(|| {
        env::var(QOS_ENV)
            .map(|v| !matches!(v.trim(), "0" | "false" | "no" | "FALSE" | "NO"))
            .unwrap_or(true)
    })
}
