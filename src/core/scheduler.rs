// src/core/scheduler.rs
use super::runner::RunnerType;
use super::{
    block_manager::BlockManager,
    prefix_cache::PrefixCacheConfig,
    qos::{BlockSnapshot, PdSeqStats, PdServed, QosController},
    sequence::{Sequence, SequenceStatus},
};
use crate::transfer::{swap::SwapState, PdConfig, PdRole};
use crate::utils::config::{Config, EngineConfig, EosTokenId};
use crate::utils::env::{disagpd_debug, pd_debug, pd_nack_retries, pd_queue_max_ms, pd_ship_threshold, pd_state_gate_ms, qos_enabled};
use candle_core::Result;
use parking_lot::RwLock;
use regex::Regex;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;
/// The D-side dispatch outcome (the FSM decision + the transfer attempt).
pub enum TransferOutcome {
    /// The prefill was handed to a prefiller (the seq is in `transferred`).
    Transferred,
    /// The FSM decided local (the D's own cache serves it): continue the
    /// local admission of the seq.
    Local,
    /// The seq must wait (the FSM queued it, or the transfer failed): it is
    /// already pushed back to `waiting`; the next tick re-probes.
    Held,
}

pub struct Scheduler {
    waiting: VecDeque<Sequence>,
    running: Vec<Sequence>,
    cached: Vec<Sequence>,
    transferred: VecDeque<Sequence>,
    pub block_manager: BlockManager,
    next_seq_id: usize,
    /// Per-seq cached-token count retained briefly after `clear_finished()`
    /// so response finalization can still read it. Bounded by
    /// `FINISHED_CACHED_TOKENS_MAX`.
    finished_cached_tokens: HashMap<usize, usize>,
    /// Per-seq PD routing/transfer stat line for response finalization. Bounded by
    /// `FINISHED_CACHED_TOKENS_MAX`.
    finished_pd_lines: HashMap<usize, String>,
    /// Per-seq PD stats for the /metrics export, retained after the sequence finishes.
    finished_pd_stats: HashMap<usize, PdSeqStats>,
    /// The awareness-gate holds: the `needs_state` prefills waiting on their
    /// state package (the seq + the hold start; served by `service_state_gated`).
    state_gated: HashMap<usize, (crate::core::sequence::Sequence, std::time::Instant)>,
    eos_token_id: Vec<u32>,
    /// Token IDs that represent the end of a tool call (e.g., </tool_call> tokens)
    tool_call_end_token_ids: Vec<u32>,
    /// Token IDs that represent the start of a tool call (used to avoid false end matches)
    tool_call_start_token_ids: Vec<u32>,
    /// Token ID for } character (used for JSON tool call detection)
    json_end_token_id: Option<u32>,
    /// Tokenizer for decoding output to check JSON tool call patterns
    tokenizer: Option<Arc<Tokenizer>>,
    /// Regex for detecting JSON tool calls
    tool_call_regex: Regex,
    cfg: EngineConfig,
    pd_config: Option<PdConfig>,
    is_last_prefill: bool,
    last_no_runnable_log: Option<Instant>,
    /// Sequence IDs whose hybrid GDN/Mamba active slots must be released on the
    /// runner after scheduler-side abort (swap-in failure, etc.).
    pending_runner_releases: Vec<usize>,
    /// The QoS controller (the model-based prefill/decode balancer).
    /// Inert (zero overhead) when there is ≤1 active sequence.
    policy: QosController,
    /// Controller gain captured at admission-to-running, keyed by seq id. The
    /// `gain_start` baseline for the per-seq "did QoS act?" delta; reclaimed
    /// take-once at finalization.
    qos_gain_at_admission: HashMap<usize, f32>,
    /// Wall-clock of the previous `schedule()` step; the delta is the ITL sensor.
    last_step: Option<Instant>,
    /// The measured prefill rate (tokens/s, EMA alpha 0.3 over steps that did
    /// prefill work): the "rate of prefill" load signal `probe_answer` reports.
    /// 0.0 until the first measured step.
    prefill_rate_ema: f64,
    /// The prefill work (tokens) of the previous step; the EMA numerator.
    last_step_tokens: usize,
    // Boot-time constants for the hot path (plain fields — the compiler sees
    // them directly, no OnceLock/env/cfg indirection per step):
    /// QoS active for the life of the process (the env + config are boot-fixed).
    qos_active: bool,
    /// The static prefill chunk (the CLI/config value, boot-fixed).
    static_chunk: usize,
    /// The admission limit (the memory-planned parallelism, boot-fixed).
    pub(crate) active_limit: usize,
}

/// Cap on `Scheduler::finished_cached_tokens`. Bounded memory beats LRU
/// here: dropping reporting on a small population is acceptable.
const FINISHED_CACHED_TOKENS_MAX: usize = 16_384;
pub const KVCACHE_SWAP_THRESHOLD: f32 = 0.95f32; // over 95%
const SWAP_COOLING_PERIOD: usize = 5000; // 5 seconds cooling time to prevent frequent swap out/in
const MIN_KVCACHE_TOKENS_LEFT_FOR_SWAP: usize = 1000; // to swap-in, at least 1000 kvcache tokens left for decoding
pub const PD_PREFILL_STATUS_CHECK_COOLING_PERIOD: usize = 50; // check prefill status every 50ms (data is pushed immediately)
pub const PD_PREFILL_TRANSFER_NUM_TOKEN_THRESHOLD: usize = 128; // do not transfer prefill length < 128
/// When prefix cache hit is high, prefer local prefill if new tokens < this threshold
pub const PD_LOCAL_PREFILL_NEW_TOKEN_THRESHOLD: usize = 1024;
const PREFIX_CACHE_RATIO_NORMAL: f32 = 0.75;
const PREFIX_CACHE_RATIO_PD_SERVER: f32 = 0.8;
const PREFIX_CACHE_RATIO_PD_CLIENT: f32 = 0.5;
const PREFIX_CACHE_PRESSURE_EVICT_PERCENT: f32 = 0.1; // evict 10% of prefix cache when under pressure

/// The prefill-rate EMA update (alpha 0.3): the measured "rate of prefill"
/// load signal. `tokens` is the previous step's prefill work, `step_ms` its
/// wall time. No update when either is 0 (the first step, or a non-prefill step).
fn prefill_rate_ema_update(prev: f64, tokens: usize, step_ms: f64) -> f64 {
    if tokens == 0 || step_ms <= 0.0 {
        return prev;
    }
    let rate = tokens as f64 / step_ms * 1e3;
    0.3 * rate + 0.7 * prev
}

fn active_sequence_limit(max_num_seqs: usize, mamba_cache_capacity: Option<usize>) -> usize {
    match mamba_cache_capacity {
        Some(mamba_cap) if mamba_cap > 0 => max_num_seqs.min(mamba_cap),
        _ => max_num_seqs,
    }
    .max(1)
}

fn build_prefix_cache_config(econfig: &EngineConfig) -> PrefixCacheConfig {
    let enabled = econfig.prefix_cache.unwrap_or(false);
    if !enabled {
        return PrefixCacheConfig {
            enabled: false,
            max_cached_blocks: 0,
        };
    }

    let mut max_cached_blocks = if let Some(max_tokens) = econfig.prefix_cache_max_tokens {
        max_tokens / econfig.block_size
    } else {
        let is_pd_server = if let Some(p_cfg) = &econfig.pd_config {
            matches!(p_cfg.role, PdRole::Server)
        } else {
            false
        };
        let is_pd_client = if let Some(p_cfg) = &econfig.pd_config {
            matches!(p_cfg.role, PdRole::Client)
        } else {
            false
        };

        let ratio = if is_pd_server {
            econfig
                .pd_server_prefix_cache_ratio
                .unwrap_or(PREFIX_CACHE_RATIO_PD_SERVER)
        } else if is_pd_client {
            econfig
                .pd_client_prefix_cache_ratio
                .unwrap_or(PREFIX_CACHE_RATIO_PD_CLIENT)
        } else {
            PREFIX_CACHE_RATIO_NORMAL
        };

        ((econfig.num_blocks as f32) * ratio) as usize
    };

    if max_cached_blocks > econfig.num_blocks {
        max_cached_blocks = econfig.num_blocks;
    }

    if max_cached_blocks == 0 {
        crate::log_warn!("Prefix cache enabled but max cached blocks is 0; disabling.");
        return PrefixCacheConfig {
            enabled: false,
            max_cached_blocks: 0,
        };
    }

    crate::log_warn!(
        "Prefix cache enabled: {} blocks ({} tokens).",
        max_cached_blocks,
        max_cached_blocks * econfig.block_size
    );

    PrefixCacheConfig {
        enabled: true,
        max_cached_blocks,
    }
}

impl Scheduler {
    pub fn new(runners: Arc<RwLock<RunnerType>>, econfig: &EngineConfig, config: &Config) -> Self {
        let prefix_cache_cfg = build_prefix_cache_config(econfig);
        let mamba_snapshot_default_stride_blocks = econfig
            .effective_prefill_chunk_size()
            .div_ceil(econfig.block_size)
            .max(1);
        Self {
            waiting: VecDeque::new(),
            running: Vec::new(),
            cached: Vec::new(),
            transferred: VecDeque::new(),
            block_manager: BlockManager::new(
                runners,
                econfig.num_blocks,
                (econfig.cpu_mem_fold.unwrap_or(0.5f32) * econfig.num_blocks as f32) as usize,
                econfig.block_size,
                prefix_cache_cfg,
                config
                    .architectures
                    .as_ref()
                    .and_then(|arches| arches.first())
                    .map(|arch| crate::utils::is_qwen3_hybrid_arch_name(arch))
                    .unwrap_or(false),
                mamba_snapshot_default_stride_blocks,
            ),
            next_seq_id: 0,
            finished_cached_tokens: HashMap::new(),
            finished_pd_lines: HashMap::new(),
            finished_pd_stats: HashMap::new(),
            state_gated: HashMap::new(),
            eos_token_id: match &config.eos_token_id {
                Some(EosTokenId::Single(eos)) => vec![*eos],
                Some(EosTokenId::Multiple(eos)) => eos.into_iter().map(|x| *x).collect(),
                _ => vec![],
            },
            // Tool call end tokens will be set by engine after tokenizer is initialized
            tool_call_end_token_ids: Vec::new(),
            tool_call_start_token_ids: Vec::new(),
            json_end_token_id: None,
            tokenizer: None,
            // Regex to match JSON tool call format: {"name": "...", "arguments": {...}}
            // We use (?s) to allow dot matching newlines
            tool_call_regex: Regex::new(r#"(?s)\{\s*"name"\s*:.*"arguments"\s*:.*\}\s*$"#).unwrap(),
            cfg: econfig.clone(),
            pd_config: econfig.pd_config.clone(),
            is_last_prefill: false,
            last_no_runnable_log: None,
            pending_runner_releases: Vec::new(),
            policy: QosController::new(econfig.qos.clone()),
            qos_gain_at_admission: HashMap::new(),
            last_step: None,
            prefill_rate_ema: 0.0,
            last_step_tokens: 0,
            qos_active: econfig.qos.enabled || qos_enabled(),
            static_chunk: econfig.effective_prefill_chunk_size(),
            active_limit: active_sequence_limit(
                econfig.max_num_parallel_reqs.max(1),
                econfig.mamba_cache_capacity,
            ),
        }
    }

    pub fn request_runner_release(&mut self, seq_id: usize) {
        if !self.pending_runner_releases.contains(&seq_id) {
            self.pending_runner_releases.push(seq_id);
        }
    }

    pub fn take_pending_runner_releases(&mut self) -> Vec<usize> {
        if self.pending_runner_releases.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut self.pending_runner_releases)
    }

    /// Mutable access to the QoS controller (for calibration + profile load at startup).
    pub fn policy_mut(&mut self) -> &mut QosController {
        &mut self.policy
    }

    /// Read-only access to the QoS controller (for /metrics export).
    pub fn policy(&self) -> &QosController {
        &self.policy
    }

    /// Take-once read of the QoS admission-baseline gain for `seq_id` (the
    /// `gain_start` the finish-time "did QoS act?" delta is measured against).
    /// Returns 0.0 when the seq was never admitted or already finalized.
    pub fn take_qos_gain_at_admission(&mut self, seq_id: usize) -> f32 {
        self.qos_gain_at_admission.remove(&seq_id).unwrap_or(0.0)
    }

    /// Set tool call end token IDs (called by engine after tokenizer is available)
    pub fn set_tool_call_end_tokens(&mut self, token_ids: Vec<u32>) {
        self.tool_call_end_token_ids = token_ids;
    }

    /// Set tool call start token IDs (called by engine after tokenizer is available)
    pub fn set_tool_call_start_tokens(&mut self, token_ids: Vec<u32>) {
        self.tool_call_start_token_ids = token_ids;
    }

    /// Set tokenizer for JSON tool call detection (called by engine after initialization)
    pub fn set_tokenizer(&mut self, tokenizer: Arc<Tokenizer>) {
        // Get the token ID for "}" character
        if let Ok(tokens) = tokenizer.encode("}", false) {
            if let Some(&token_id) = tokens.get_ids().last() {
                self.json_end_token_id = Some(token_id);
                crate::log_info!("JSON end token ID (}}) set to: {}", token_id);
            }
        }
        self.tokenizer = Some(tokenizer);
    }

    pub fn add(&mut self, mut seq: Sequence) -> usize {
        seq.id = self.next_seq_id;
        let id = seq.id;
        self.next_seq_id += 1;
        self.waiting.push_back(seq);
        id
    }

    pub fn is_finished(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    /// Schedule sequences and return their indexes in `running` along with prefill flag
    #[allow(non_snake_case)]
    pub fn schedule(&mut self) -> Result<(Vec<usize>, bool)> {
        let mut scheduled_ids = Vec::new();
        let mut num_tokens = 0;

        // The QoS plan: measure the step duration, ask the controller for the
        // chunk size + the shared-step budget. When QoS is inactive or there's
        // ≤1 sequence with no suppression, this takes the O(1) fast path (no
        // controller state mutation, no block-manager queries).
        // The wall-clock interval of the PREVIOUS step (always measured: the
        // QoS ITL sensor + the prefill-rate EMA timing source).
        let now = Instant::now();
        let step_ms = self
            .last_step
            .map(|t| now.duration_since(t).as_secs_f64() * 1e3)
            .unwrap_or(0.0);
        self.last_step = Some(now);
        // The measured prefill rate (EMA, alpha 0.3): the previous step's
        // prefill work over its wall time. The "rate of prefill" load signal
        // the probe answers with.
        self.prefill_rate_ema = prefill_rate_ema_update(self.prefill_rate_ema, self.last_step_tokens, step_ms);
        self.last_step_tokens = 0;
        let (chunk_size, suppress_prefill, token_budget) =
            if self.qos_active && self.running.len() <= 1 {
                // The fast path: the profiled optimal chunk for THIS sequence's
                // context (the per-context optimum — the measured peak-rate
                // chunk under that context's real KV residency), no suppression
                // (the integral is 0 by the guard), no shared cap (one sequence).
                let ctx = self
                    .running
                    .first()
                    .map(|s| s.len())
                    .or_else(|| self.waiting.front().map(|s| s.len()))
                    .unwrap_or(0);
                let chunk = self.policy.chunk_for(ctx).unwrap_or(self.static_chunk);
                (chunk, false, self.cfg.max_num_batched_tokens)
            } else {
                let blocks = BlockSnapshot {
                    free_blocks: self.block_manager.get_num_free_blocks(),
                    total_blocks: self.block_manager.get_num_total_blocks(),
                    max_num_seqs: self.active_limit,
                    max_num_batched_tokens: self.cfg.max_num_batched_tokens,
                    static_chunk: self.static_chunk,
                    chunk_floor: 256,
                    block_size: self.cfg.block_size,
                };
                let plan = self.policy.plan(&self.running, &blocks);
                self.policy.record_step(step_ms);
                (plan.chunk_size, plan.suppress_prefill, plan.token_budget)
            };
        // PD server: Check for new incoming prefill requests
        if self.is_pd_server() {
            if let Ok((fit, Some((mut seq, needs_state, pkg)))) = self
                .block_manager
                .try_receive_prefill(self.get_available_kv_tokens())
            {
                let seq_id = seq.id;
                if !fit {
                    crate::log_warn!(
                        "Prefill request (Seq {}) enter pending status because it require {} KvCache tokens (left {}).",
                        seq_id,
                        seq.len() + 1,
                        self.get_available_kv_tokens(),
                    );
                    if needs_state {
                        // The awareness gate: the P holds this prefill until
                        // its package arrives (requeued here) - or the gate
                        // window expires (the NACK, in `service_state_gated`).
                        if let Some(pkg) = pkg {
                            if let Err(e) = self.block_manager.try_requeue_shipped_state(seq_id, &pkg) {
                                crate::log_warn!("[disag-pd] P requeue shipped state failed for seq {seq_id}: {e}");
                            }
                        }
                        self.state_gated.insert(seq_id, (seq, std::time::Instant::now()));
                    } else {
                        // The package (if any) must survive the pending hold:
                        // requeue it so the next pop re-takes it.
                        if let Some(pkg) = pkg {
                            if let Err(e) = self.block_manager.try_requeue_shipped_state(seq_id, &pkg) {
                                crate::log_warn!("[disag-pd] P requeue shipped state failed for seq {seq_id}: {e}");
                            }
                        }
                        self.waiting.push_back(seq);
                    }
                } else {
                    crate::log_warn!(
                        "Prefill request (Seq {}, {} tokens) received from PD client.",
                        seq_id,
                        seq.len(),
                    );
                    if needs_state && pkg.is_none() {
                        // The awareness gate: the D marked this prefill as
                        // state-dependent, but the package has not arrived
                        // yet (it follows on the same in-order stream; the
                        // hold is bounded by `pd_state_gate_ms`, served by
                        // `service_state_gated`). The forward pass does NOT
                        // start until the package is absorbed.
                        self.state_gated.insert(seq_id, (seq, std::time::Instant::now()));
                    } else {
                        // The ShipState absorb (the master-orchestrated
                        // apply): the package's KV rows land in the seq's
                        // ALLOCATED blocks at its boundary (the receiver's
                        // own cache holds `[0, delta_start)`), the GDN state
                        // overwrites the slot wholesale, and the grafted
                        // segment is recorded in the P's own prefix cache
                        // with the P's OWN block ids (never the sender's -
                        // the block numberings are allocator-local).
                        if let Some(swap_state) = pkg {
                            self.absorb_shipped_state(&mut seq, &swap_state);
                        }
                        // The P-side prefill start (the epoch ms): the P's
                        // `send_kvcache` computes the prefill wall (the
                        // `prefill_ms`) from this + the ship time.
                        seq.pd_stats.get_or_insert_with(Default::default).prefill_start_ms =
                            SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .expect("Time went backwards")
                                .as_millis() as u64;
                        self.waiting.push_back(seq);
                    }
                }
            }
            // The awareness-gate holds (the `needs_state` prefills waiting
            // on their package, bounded by `pd_state_gate_ms`).
            self.service_state_gated();
        }

        // Prefill phase: move sequences from waiting to running if possible.
        // Use effective chunk tokens (not full sequence length) for budget accounting
        // to enable batched prefill of multiple sequences per step.
        // Preserve interleaving: when the previous step was prefill and decode
        // sequences already existed, give those sequences a decode step before
        // admitting another waiting prefill batch.
        let pre_existing_running = self.running.len();
        let max_seqs_limit = self.active_limit;
        // The first-admission cap (the A17/B04 OOM class): when QoS is active, a
        // SHARED prefill step (anything but a lone waiting seq with nothing
        // running) is capped at 2x the STATIC chunk — the measured safe boundary
        // on this GPU class (16384-token steps complete; 24576 OOM). The per-seq
        // chunk is capped to the same bound so a calibrated optimal chunk (32768)
        // cannot open a step wider than the boundary. A solo prefill keeps the
        // full calibrated chunk (a single 32768-token forward is memory-safe —
        // the 64k single-seq runs prove it). QoS-off keeps the legacy uncapped
        // budget (the baseline is the baseline).
        let solo_prefill = self.waiting.len() == 1 && self.running.is_empty();
        let (chunk_size, token_budget) = if self.qos_active && !solo_prefill {
            // The shared-step budget from the plan: the profiled
            // max_concurrent_prefill (the largest n×chunk step the engine
            // served during calibration) when calibrated, the static 2x-chunk
            // bound otherwise. The per-seq chunk is capped to the same bound
            // so a calibrated solo chunk cannot open a shared step wider than
            // the measured serviceable total.
            let cap = token_budget.max(1);
            (chunk_size.min(cap), self.cfg.max_num_batched_tokens.min(cap))
        } else {
            (chunk_size, self.cfg.max_num_batched_tokens)
        };
        // The per-step admitted-sequence cap: the measured safe concurrent width
        // (max_concurrent_seqs). A step's TOTAL can fit the budget in an
        // unserviceable SHAPE (4×4096 = 2×8192 total, but 4-wide exceeds the
        // planned per-seq workspace) — the width cap closes that. Uncalibrated
        // or QoS-off: no width cap (the legacy admission).
        let max_admit = if self.qos_active && self.policy.calibrated() {
            self.policy.max_concurrent_seqs().max(1)
        } else {
            usize::MAX
        };
        let mut admitted_prefills = 0usize;
        // Re-stamp the in-flight PREFILL sequences with THIS step's (capped)
        // chunk: the runner and the finish test read the stamp, and under
        // suppression the chunk shrinks step-to-step — a stale admission-time
        // stamp would let an in-flight prefill step exceed the current budget.
        // Decode-only sequences (prefill complete) are not re-stamped — the
        // stamp is read only by the prefill path, so a pure-decode step does no
        // stamping work at all (the fast path stays O(running-prefilling)).
        // A zero chunk (hard suppression) stamps nothing: it blocks NEW
        // admissions (the gate below), while in-flight prefills continue at
        // their prior stamp — stamping 0 would make filter_prefill_finished
        // mark them complete mid-prefill (chunk_tokens == 0 is the finished
        // condition).
        if self.qos_active && chunk_size > 0 && self.running.iter().any(|s| s.num_cached_tokens < s.len()) {
            for seq in self.running.iter_mut() {
                if seq.num_cached_tokens < seq.len() {
                    seq.active_prefill_chunk = Some(chunk_size);
                }
            }
        }
        let skip_kv_blocked_prefills = !self.is_pd_mode();
        let mut waiting_candidates = self.waiting.len();
        let mut blocked_prefill_reason = None;

        // In local mode, bypass a fresh request that cannot allocate KV this pass so
        // a later chunked prefill can use the blocks it already owns. Preserve the
        // existing FIFO transfer behavior in PD mode.
        while !self.waiting.is_empty() && (!skip_kv_blocked_prefills || waiting_candidates > 0) {
            // The QoS suppression gate: when the controller has determined that
            // decode ITL is exceeding the SLO, new prefill is blocked so the
            // decode can run alone and recover. This is the "clear to finish"
            // action from the thrash-log case.
            if suppress_prefill {
                blocked_prefill_reason = Some("qos prefill suppression");
                break;
            }
            if skip_kv_blocked_prefills {
                waiting_candidates -= 1;
            }
            let Some(mut seq) = self.waiting.pop_front() else {
                break;
            };
            // Try to transfer prefill requests to PD server when applicable
            // (the dispatch FSM: the local outcome continues the local
            // admission; the held outcome already re-pushed the seq).
            if self.is_pd_mode() && !self.is_pd_server() {
                match self.try_transfer(&mut seq) {
                    TransferOutcome::Transferred => break,
                    TransferOutcome::Local => {}
                    TransferOutcome::Held => break,
                }
            }

            if !scheduled_ids.is_empty()
                && (seq.images.is_some() || self.running[pre_existing_running].images.is_some())
            {
                self.waiting.push_front(seq);
                break;
            }

            let effective_tokens = seq.prefill_chunk_tokens(chunk_size);

            if self.running.len() >= max_seqs_limit
                || scheduled_ids.len() >= max_seqs_limit
                || num_tokens + effective_tokens > token_budget
                || admitted_prefills >= max_admit
            {
                blocked_prefill_reason = Some("sequence/token budget limit");
                self.waiting.push_front(seq);
                break;
            }

            if seq.block_table.is_empty() {
                let required_blocks = if skip_kv_blocked_prefills && self.running.is_empty() {
                    self.block_manager.make_room_for_prompt(&seq, 0).0
                } else {
                    self.block_manager.required_blocks(&seq)
                };
                let free_blocks = self.block_manager.get_num_free_blocks();
                if free_blocks < required_blocks {
                    blocked_prefill_reason.get_or_insert("insufficient GPU KV blocks");
                    if skip_kv_blocked_prefills {
                        self.waiting.push_back(seq);
                        continue;
                    } else {
                        self.waiting.push_front(seq);
                        break;
                    }
                }
            }

            // Interleaved scheduling: alternate prefill/decode for fairness, but
            // only block when there are pre-existing decode sequences.
            if self.is_last_prefill && pre_existing_running > 0 {
                blocked_prefill_reason = Some("decode fairness");
                self.waiting.push_front(seq);
                break;
            }

            if seq.block_table.is_empty() {
                self.block_manager.allocate(&mut seq)?;
            }

            // Stamp the QoS-planned chunk so the runner's prepare_prefill and
            // the scheduler's filter_prefill_finished agree on what was budgeted.
            seq.active_prefill_chunk = Some(chunk_size);
            seq.status = SequenceStatus::Running;
            num_tokens += effective_tokens;
            admitted_prefills += 1;
            self.qos_gain_at_admission.insert(seq.id, self.policy.gain());
            self.running.push(seq);
            scheduled_ids.push(self.running.len() - 1); // index of newly pushed seq
        }

        if !scheduled_ids.is_empty() {
            self.is_last_prefill = true;
            self.last_step_tokens = num_tokens;
            self.last_no_runnable_log = None;
            return Ok((scheduled_ids, true));
        }

        // Decode phase: pick sequences from running for decoding (up to max_num_seqs)
        let mut decode_ids = Vec::new();
        let mut preempt_ids = Vec::new();

        for (idx, seq) in self.running.iter().enumerate() {
            if !self.block_manager.can_append(seq)
                && seq.status != SequenceStatus::Swapped
                && seq.status != SequenceStatus::FinishSwapped
            {
                preempt_ids.push(idx);
            }
        }

        // Client: Check for finished prefills
        if self.is_pd_mode() && !self.is_pd_server() {
            self.try_receive_kvcache()?;
        }

        // Swap back seq from cpu memory if possible. Aggregate KV usage can stay high
        // under prefix cache because reusable prefix blocks occupy the GPU pool, so
        // already-swapped sequences must still get a chance to run the precise
        // suffix-allocation and prefix-eviction checks in `try_swap_in`.
        let has_swapped_seq = self
            .cached
            .iter()
            .any(|seq| seq.status == SequenceStatus::Swapped);
        let should_try_swap_in = cfg!(feature = "cuda")
            && preempt_ids.is_empty()
            && (has_swapped_seq
                || self.kv_cache_usage_percent() < KVCACHE_SWAP_THRESHOLD * 0.9
                || (self.running.is_empty() && self.kv_cache_usage_percent() <= 0.3f32));
        if should_try_swap_in {
            #[cfg(feature = "cuda")]
            self.try_swap_in();
        } else if !preempt_ids.is_empty() || self.kv_cache_usage_percent() > KVCACHE_SWAP_THRESHOLD
        {
            // Requests unable to be processed at the current moment
            // If we only have one sequence running and it has been preempt,
            // swap out to cpu memory make non-sense
            // in such case, the only option is either waiting resources or abort it
            let evicted = self.evict_prefix_cache_under_pressure();
            if evicted > 0 {
                crate::log_warn!("Evicted {} prefix cache block(s) under pressure.", evicted);
            } else {
                #[cfg(feature = "cuda")]
                if !preempt_ids.is_empty() && self.running.len() > 1 {
                    if let Some((idx, _)) = preempt_ids
                        .iter()
                        .map(|&i| (i, &self.running[i]))
                        .min_by_key(|(_, seq)| seq.id)
                    // swap-out the oldest sequence
                    {
                        crate::log_warn!(
                            "Trying to swap out preempt Seq {:?}",
                            self.running[idx].id
                        );
                        self.try_swap_out(idx, true);
                    }
                }
            }
        }

        let is_pd_server = self.is_pd_server();
        let decode_max_seqs = self.active_limit;
        let mut pd_finished_ids: Vec<usize> = Vec::new();
        for (idx, seq) in self.running.iter_mut().enumerate() {
            if decode_ids.len() >= decode_max_seqs {
                break;
            }
            if seq.status == SequenceStatus::Finished {
                continue;
            }
            if is_pd_server && seq.status == SequenceStatus::Cached {
                if let Ok(success) = self.block_manager.try_check_kvcache_release(seq.id) {
                    if success {
                        crate::log_warn!("PD Server: release prefilled kvcache for Seq {} (prefix cache retained)", seq.id);
                        seq.status = SequenceStatus::Finished;
                        self.block_manager.deallocate(seq);
                        pd_finished_ids.push(seq.id);
                    }
                }
                continue;
            }
            if !self.block_manager.can_append(seq) {
                continue;
            }
            self.block_manager.may_append(seq)?;
            decode_ids.push(idx - pd_finished_ids.len());
        }
        if !pd_finished_ids.is_empty() {
            self.running.retain(|s| !pd_finished_ids.contains(&s.id));
        }

        #[cfg(not(feature = "cuda"))]
        if decode_ids.is_empty()
            && !self.is_pd_mode()
            && !self.running.is_empty()
            && self.block_manager.prefix_cache_blocks() == 0
            && self.waiting.iter().all(|s| s.block_table.is_empty())
            && self
                .running
                .iter()
                .all(|s| !self.block_manager.can_append(s))
        {
            // Unified memory has no CPU swap pool. Fail just the newest
            // blocked request so older requests can finish and free pages.
            if let Some(id) = self.running.iter().map(|s| s.id).max() {
                crate::log_error!("KV capacity exhausted, releasing blocked sequence {id}");
                self.request_runner_release(id);
            }
        }

        if decode_ids.is_empty() && (!self.waiting.is_empty() || !self.running.is_empty()) {
            self.log_no_runnable_sequences(blocked_prefill_reason);
        } else if !scheduled_ids.is_empty() || !decode_ids.is_empty() {
            self.last_no_runnable_log = None;
        }

        // The prefill work of this step for the EMA: in-flight chunked prefills
        // are scheduled as "decode" steps, so count their chunks (not just the
        // admitted-from-waiting prefill).
        self.last_step_tokens = decode_ids
            .iter()
            .map(|&i| {
                let seq = &self.running[i];
                if seq.num_cached_tokens < seq.len() {
                    seq.prefill_chunk_tokens(chunk_size)
                        .min(seq.len() - seq.num_cached_tokens)
                } else {
                    1
                }
            })
            .sum();
        self.is_last_prefill = false;
        Ok((decode_ids, false))
    }

    fn log_no_runnable_sequences(&mut self, blocked_prefill_reason: Option<&str>) {
        let now = Instant::now();
        if self
            .last_no_runnable_log
            .is_some_and(|last| now.duration_since(last) < Duration::from_secs(5))
        {
            return;
        }
        self.last_no_runnable_log = Some(now);

        let waiting: Vec<String> = self
            .waiting
            .iter()
            .take(4)
            .map(|seq| {
                format!(
                    "{}:{}/{}t/{}b",
                    seq.id,
                    seq.num_cached_tokens,
                    seq.len(),
                    seq.block_table.len()
                )
            })
            .collect();
        let running: Vec<String> = self
            .running
            .iter()
            .take(4)
            .map(|seq| {
                format!(
                    "{}:+{}t/append={}",
                    seq.id,
                    seq.output_len(),
                    self.block_manager.can_append(seq)
                )
            })
            .collect();
        crate::log_warn!(
            "[Scheduler] No runnable work: reason={}; waiting={}/{} [{}]; running={}/{} [{}]; GPU KV free={}/{} blocks; prefix-cache={}",
            blocked_prefill_reason.unwrap_or("none"),
            waiting.len(),
            self.waiting.len(),
            waiting.join(", "),
            running.len(),
            self.running.len(),
            running.join(", "),
            self.block_manager.get_num_free_blocks(),
            self.block_manager.get_num_total_blocks(),
            self.block_manager.prefix_cache_blocks()
        );
    }

    /// Provide immutable access to sequences by indexes (for model inference)
    pub fn get_sequences(&self, ids: &[usize]) -> Vec<&Sequence> {
        ids.iter().map(|&i| &self.running[i]).collect()
    }

    /// For prefill sequences that rely on cached prefix tokens, verify mamba state snapshots
    /// still exist. If a snapshot is missing/evicted, downgrade that sequence to full prefill.
    pub fn fallback_missing_mamba_prefix_snapshots(
        &mut self,
        scheduled_ids: &[usize],
    ) -> Result<usize> {
        let (running, block_manager) = (&mut self.running, &mut self.block_manager);
        let mut downgraded = 0usize;

        for &idx in scheduled_ids {
            if idx >= running.len() {
                continue;
            }
            let seq = &mut running[idx];
            if seq.num_cached_tokens == 0 {
                continue;
            }
            let Some(hash) = seq.mamba_prefix_hash else {
                continue;
            };

            let has_snapshot = match block_manager.try_has_mamba_prefix_state(hash) {
                Ok(v) => v,
                Err(e) => {
                    crate::log_warn!(
                        "Seq {}: failed to query mamba prefix snapshot hash {}: {}. Falling back to full prefill.",
                        seq.id,
                        hash,
                        e
                    );
                    false
                }
            };
            if has_snapshot {
                continue;
            }

            let prev_cached = seq.num_cached_tokens;
            let required_blocks = seq.num_blocks();

            // Drop current block refs (including any shared prefix refs), then rebuild from scratch.
            block_manager.deallocate(seq);
            seq.clear_block_table();

            if !block_manager.can_allocate_without_prefix(seq) {
                let evicted = block_manager.evict_prefix_cache_until_free(required_blocks);
                if evicted > 0 {
                    crate::log_warn!(
                        "Seq {}: evicted {} prefix cache block(s) before mamba fallback reallocation.",
                        seq.id,
                        evicted
                    );
                }
            }
            block_manager.allocate_without_prefix(seq)?;
            downgraded += 1;
            crate::log_warn!(
                "Seq {}: missing mamba snapshot hash {} (cached {} tokens). Downgraded to full prefill.",
                seq.id,
                hash,
                prev_cached
            );
        }

        Ok(downgraded)
    }

    /// The number of currently running sequences (for /metrics).
    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    pub fn get_running(&self, idx: usize) -> Option<&Sequence> {
        if idx < self.running.len() {
            Some(&self.running[idx])
        } else {
            None
        }
    }

    pub fn get_waiting(&self, idx: usize) -> Option<&Sequence> {
        if idx < self.waiting.len() {
            Some(&self.waiting[idx])
        } else {
            None
        }
    }

    pub fn get_seq_token_usage(&self, seq_id: usize) -> Result<usize> {
        // search waiting
        if let Some(item) = self.waiting.iter().find(|x| x.id == seq_id) {
            return Ok(item.len());
        }

        // search running
        if let Some(item) = self.running.iter().find(|x| x.id == seq_id) {
            return Ok(item.len());
        }

        // search cached
        if let Some(item) = self.cached.iter().find(|x| x.id == seq_id) {
            return Ok(item.len());
        }

        // if nothing found
        Ok(0)
    }

    pub fn find_seq_by_session_id(&self, session_id: &str) -> Option<(usize, SequenceStatus)> {
        self.sequence_for_session(session_id)
            .map(|seq| (seq.id, seq.status))
    }

    pub(crate) fn sequence_for_session(&self, session_id: &str) -> Option<&Sequence> {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .chain(self.cached.iter())
            .find(|seq| seq.sampling_params.session_id.as_deref() == Some(session_id))
    }

    /// Postprocess output tokens for each sequence. Handles both single-token (normal decode)
    /// and multi-token (MTP speculative decode) outputs uniformly.
    pub fn postprocess(&mut self, ids: &[usize], multi_output_ids: &[Vec<u32>]) {
        let mut auto_released: Vec<usize> = Vec::new();
        for (i, &idx) in ids.iter().enumerate() {
            if idx >= self.running.len() {
                continue;
            }
            let tokens = &multi_output_ids[i];
            let seq_id = self.running[idx].id;

            // PD server: transfer KV cache on first token, then move to next sequence.
            if self.is_pd_server() {
                if let Some(&first_token) = tokens.first() {
                    match self
                        .block_manager
                        .try_send_kvcache(&self.running[idx], first_token)
                    {
                        Ok(success) => {
                            if pd_debug() {
                                crate::log_warn!(
                                    "PD Server: transferred KV cache for seq {} ({})",
                                    seq_id,
                                    if success { "success" } else { "faild" }
                                );
                            }
                            let seq = &mut self.running[idx];
                            if success {
                                let _ = self
                                    .block_manager
                                    .capture_mamba_prefix_state(seq, seq.len());
                                self.block_manager.cache_sequence(seq);
                                // The prefill is complete: advance the cursor to the end so
                                // the load signal (`remaining_prefill_tokens`) reports zero
                                // work for this seq while it waits for the release.
                                seq.num_cached_tokens = seq.len();
                                // Auto-release: the working set is P-side cleanup once the
                                // data has shipped. The prefix residence + the GDN snapshot
                                // survive it (the refcount protects the prefix blocks; the
                                // LRU eviction is the normal reclamation path), so the
                                // dispatch predicate keeps seeing the honest capacity and
                                // the residence signal. D's `ReleaseKvCache` stays as an
                                // idempotent ack - it must not be the liveness gate (a P
                                // that waits for it reports phantom "busy" forever and the
                                // pool can never re-admit it).
                                seq.status = SequenceStatus::Finished;
                                self.block_manager.deallocate(seq);
                                auto_released.push(seq.id);
                                let cur_time = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .expect("Time went backwards")
                                    .as_millis()
                                    as usize;
                                let time_costs = cur_time - seq.created_time();
                                if time_costs / 100 > 0 && seq.len() > 0 && pd_debug() {
                                    crate::log_info!(
                                        "PD Prefilling [seq_id {}]: {} tokens in {:.2}s ({:.2} tokens/s)",
                                        seq_id,
                                        seq.len(),
                                        time_costs as f32 / 1000f32,
                                        seq.len() as f32 / (time_costs as f32 * 1.0f32 / 1000f32),
                                    )
                                }
                            } else {
                                seq.status = SequenceStatus::Finished;
                                self.block_manager.deallocate(seq);
                            }
                        }
                        Err(e) => {
                            crate::log_error!(
                                "PD Server: failed to transfer KV cache for seq {}: {}",
                                seq_id,
                                e
                            );
                            let seq = &mut self.running[idx];
                            seq.status = SequenceStatus::Finished;
                            self.block_manager.deallocate(seq);
                        }
                    }
                }
                continue;
            }

            let model_limit = self
                .cfg
                .max_model_len
                .unwrap_or(self.cfg.max_kv_cache_tokens.max(1));
            for (i, &token) in tokens.iter().enumerate() {
                // Speculative verification leaves recurrent state at the end of the accepted run.
                let last = i + 1 == tokens.len();
                let seq = &self.running[idx];
                let output_limit = seq.sampling_params.max_tokens.unwrap_or(16384);
                let at_limit = seq.output_len() >= output_limit || seq.len() >= model_limit;
                let tool_end = !at_limit
                    && seq.sampling_params.mcp_mode == Some(true)
                    && self.is_tool_call_end(token, idx);
                let stop = self.stop_sequence_match_index(token, seq);
                let eos = !seq.sampling_params.ignore_eos && self.eos_token_id.contains(&token);
                let seq = &mut self.running[idx];
                let computed = seq.len();
                if !at_limit && (tool_end || (!eos && stop.is_none())) {
                    seq.append_token(token);
                    seq.is_tool_call_end = tool_end;
                } else if let Some(index) = stop {
                    seq.hit_stop_sequence = true;
                    seq.stop_sequence = seq
                        .sampling_params
                        .stop_sequences
                        .as_ref()
                        .and_then(|stops| stops.get(index))
                        .cloned();
                }
                if tool_end
                    || eos
                    || stop.is_some()
                    || seq.output_len() >= output_limit
                    || seq.len() >= model_limit
                {
                    seq.status = SequenceStatus::Finished;
                    if last {
                        self.block_manager.capture_mamba_prefix_state(seq, computed);
                    }
                    self.block_manager.cache_computed_prefix(seq, computed);
                    self.block_manager.deallocate(seq);
                    break;
                }
                if last && computed % self.cfg.block_size == 0 {
                    self.block_manager.capture_mamba_prefix_state(seq, computed);
                }
                // Decode scheduling allocates any missing page before the
                // next forward. No speculative or duplicate reservation here.
            }
        }
        if !auto_released.is_empty() {
            self.running.retain(|s| !auto_released.contains(&s.id));
        }
    }

    /// The live dispatch signal for a request's prefix (the multi-prefiller routing).
    pub fn probe_answer(&mut self, prefix_tokens: &[u32]) -> crate::transfer::ProbeAnswer {
        use crate::transfer::ProbeAnswer;
        let throwaway = crate::core::sequence::Sequence::new(
            prefix_tokens.to_vec(),
            self.cfg.block_size,
            crate::utils::config::SamplingParams::default(),
            &None,
            -1,
        );
        let prefix_match_tokens = self.block_manager.get_prefix_cache_match_tokens(&throwaway);
        let g = self.resource_gauges();
        let free_kv_tokens = g.kv_free_tokens;
        let free_gdn_slots = g.mamba_slots_total.saturating_sub(g.mamba_slots_used);
        let busy_seqs = g.seq_waiting;
        let busy_tokens = self.waiting.iter().map(|s| s.len()).sum();
        // The load signals: the work left in the RUNNING seqs (the prefill
        // remainder each) + the measured prefill rate (the EMA).
        let remaining_tokens = self.remaining_prefill_tokens();
        ProbeAnswer { prefix_match_tokens, free_kv_tokens, free_gdn_slots, busy_seqs, busy_tokens, remaining_tokens, prefill_tps: self.prefill_rate_ema as f32 }
    }

    /// The east-west leg-1 answer (the D relay source): the block indices of
    /// the cached prefix for `prefix_tokens` + its GDN-store hash. `ok` is
    /// false when this prefiller holds no cached blocks for the prefix (the D
    /// degrades to a no-ship dispatch).
    pub fn ship_prefix_indices(
        &mut self,
        _seq_id: u64,
        prefix_tokens: &[u32],
    ) -> (bool, Vec<u32>, usize, u64) {
        let throwaway = crate::core::sequence::Sequence::new(
            prefix_tokens.to_vec(),
            self.cfg.block_size,
            crate::utils::config::SamplingParams::default(),
            &None,
            -1,
        );
        let blocks = self.block_manager.get_prefix_cache_blocks(&throwaway);
        if blocks.is_empty() {
            return (false, Vec::new(), 0, 0);
        }
        let prefix_len = blocks.len() * self.cfg.block_size;
        let hash = self
            .block_manager
            .mamba_prefix_hash(&throwaway.token_ids, blocks.len())
            .unwrap_or(0);
        (true, blocks, prefix_len, hash)
    }

    /// The east-west leg-1 data build (the P runner ships the package to the
    /// D on the PD channel): the master supplies the block indices it owns,
    /// the runner builds the blobs from its own caches.
    pub fn try_ship_prefix_state(
        &mut self,
        seq_id: usize,
        cached_blocks: &[u32],
        prefix_len: usize,
        prefix_hash: u64,
    ) -> bool {
        self.block_manager
            .try_ship_prefix_state(seq_id, cached_blocks, prefix_len, prefix_hash)
            .unwrap_or(false)
    }

    /// The work left in the RUNNING seqs (the "how much is left in them" load
    /// signal): the sum of each non-finished seq's prefill remainder.
    pub fn remaining_prefill_tokens(&self) -> usize {
        self.running
            .iter()
            .filter(|s| s.status != SequenceStatus::Finished)
            .map(|s| s.len().saturating_sub(s.num_cached_tokens))
            .sum()
    }

    /// The master-orchestrated ShipState absorb (the package arrived with the
    /// prefill pop): allocate the seq's blocks (the P's own prefix match),
    /// copy the package's KV rows into them at the package's boundary,
    /// overwrite the GDN slot wholesale, record the grafted segment in the
    /// P's prefix cache with the P's OWN block ids, and set the prefill
    /// cursor to the package boundary (the prefill runs the remainder only).
    fn absorb_shipped_state(&mut self, seq: &mut Sequence, pkg: &SwapState) {
        if pd_debug() {
            crate::log_info!(
                "[disag-pd] P shipstate absorb: seq={} delta_start={} pkg_blocks={} kv_blobs={} gdn_blobs={} boundary={}",
                seq.id, pkg.delta_start, pkg.d_block_ids.len(), pkg.kv_blobs.len(), pkg.gdn_blobs.len(), pkg.num_cached_tokens
            );
        }
        if seq.block_table.is_empty() {
            if let Err(e) = self.block_manager.allocate(seq) {
                crate::log_error!("ShipState absorb: allocate failed for seq {}: {}", seq.id, e);
            }
        }
        let offset = pkg.delta_start / self.cfg.block_size.max(1);
        let n = pkg.d_block_ids.len();
        if n == 0 && pkg.gdn_blobs.is_empty() {
            return; // an empty package (the ship raced an eviction): prefill from the P's own state
        }
        if !pkg.d_block_ids.is_empty() || !pkg.gdn_blobs.is_empty() {
            if let Err(e) = self.block_manager.try_apply_shipped_state(
                seq,
                pkg.delta_start,
                &pkg.d_block_ids,
                &pkg.kv_blobs,
                &pkg.gdn_blobs,
            ) {
                crate::log_warn!("ShipState absorb: apply failed for seq {}: {}", seq.id, e);
            }
        }
        // The graft: record the segment in the P's prefix cache with the P's
        // OWN allocated block ids (the data now lives in them).
        if n > 0 {
            let p_blocks: Vec<u32> = seq.block_table.iter().skip(offset).take(n).copied().collect();
            if p_blocks.len() == n {
                self.block_manager
                    .insert_shipped_prefix(&seq.token_ids, pkg.delta_start, &p_blocks);
            }
        }
        // The prefill cursor: the prefill starts at the package boundary
        // (the GDN state is wholesale there; the KV rows cover up to it).
        seq.num_cached_tokens = pkg.num_cached_tokens.max(offset * self.cfg.block_size);
        seq.prefix_hit_tokens = seq.num_cached_tokens;
        // The GDN state is live in the slot (not the prefix store): the
        // restore pass must not re-fetch it under the sender's hash.
        seq.mamba_prefix_hash = None;
    }

    /// The awareness-gate service (the held `needs_state` prefills): the
    /// package arrived -> absorb + admit; the gate window expired -> the NACK
    /// (the D re-dispatches); otherwise hold.
    fn service_state_gated(&mut self) {
        if self.state_gated.is_empty() {
            return;
        }
        let gate_ms = pd_state_gate_ms() as u64;
        let now = std::time::Instant::now();
        for (seq_id, (seq, since)) in self.state_gated.clone() {
            let pkg = self.block_manager.take_shipped_state_for_prefix(seq_id).unwrap_or(None);
            match pkg {
                Some(pkg) => {
                    if seq.len() + 1 < self.get_available_kv_tokens() {
                        let mut seq = seq;
                        self.absorb_shipped_state(&mut seq, &pkg);
                        seq.pd_stats.get_or_insert_with(Default::default).prefill_start_ms = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0);
                        self.waiting.push_back(seq);
                        self.state_gated.remove(&seq_id);
                    } else {
                        // Still no room: requeue the package + hold.
                        if let Err(e) = self.block_manager.try_requeue_shipped_state(seq_id, &pkg) {
                            crate::log_warn!("[disag-pd] P requeue shipped state failed for seq {seq_id}: {e}");
                        }
                        self.state_gated.insert(seq_id, (seq, since));
                    }
                }
                None => {
                    if now.duration_since(since).as_millis() > u128::from(gate_ms) {
                        crate::log_warn!(
                            "[disag-pd] P state gate expired for seq {} (no package in {} ms): NACK",
                            seq_id, gate_ms
                        );
                        if let Err(e) = self.block_manager.try_send_prefill_nack(seq_id) {
                            crate::log_warn!("[disag-pd] P prefill NACK send failed for seq {seq_id}: {e}");
                        }
                        self.state_gated.remove(&seq_id);
                    } else {
                        self.state_gated.insert(seq_id, (seq, since));
                    }
                }
            }
        }
    }

    /// The scheduler resource gauges (the read-on-scrape snapshot).
    pub fn resource_gauges(&self) -> crate::core::qos::ResourceGauges {
        crate::core::qos::ResourceGauges {
            kv_free_blocks: self.block_manager.get_num_free_blocks(),
            kv_total_blocks: self.block_manager.get_num_total_blocks(),
            kv_free_tokens: self.get_available_kv_tokens(),
            kv_used_percent: self.kv_cache_usage_percent() * 100.0,
            kv_used_gb: 0.0,
            kv_total_gb: 0.0,
            cpu_swap_used_frac: 0.0,
            cpu_swap_used_gb: 0.0,
            cpu_swap_total_gb: 0.0,
            mamba_slots_used: if self.cfg.mamba_cache_capacity.unwrap_or(0) > 0 { self.running.len() } else { 0 },
            mamba_slots_total: self.cfg.mamba_cache_capacity.unwrap_or(0),
            mamba_used_gb: 0.0,
            mamba_budget_gb: 0.0,
            mamba_slot_mb: 0.0,
            seq_running: self.running.len(),
            seq_waiting: self.waiting.len(),
            seq_cached: self.cached.len(),
            seq_transferred: self.transferred.len(),
        }
    }

    /// Called before MTP runs to ensure the verification forward has room
    /// to write KV for speculative positions.
    pub fn pre_allocate_mtp_blocks(&mut self, ids: &[usize], extra_tokens: usize) {
        for &idx in ids {
            if idx >= self.running.len() {
                continue;
            }
            let seq = &mut self.running[idx];
            let needed_len = seq.len() + extra_tokens;
            let needed_blocks = needed_len.div_ceil(self.cfg.block_size);
            while seq.block_table.len() < needed_blocks {
                if let Some(block_id) = self.block_manager.alloc_free_block() {
                    seq.block_table.push(block_id as u32);
                } else {
                    break;
                }
            }
        }
    }

    pub fn postprocess_speculative_extra(&mut self, ids: &[usize], extras: &[Vec<u32>]) {
        for (i, extra_tokens) in extras.iter().enumerate() {
            if i >= ids.len() {
                break;
            }
            let idx = ids[i];
            if idx >= self.running.len() {
                continue;
            }
            if self.running[idx].status == SequenceStatus::Finished {
                continue;
            }
            let mut finished = false;
            for &tok in extra_tokens {
                if !self.running[idx].sampling_params.ignore_eos && self.eos_token_id.contains(&tok)
                {
                    self.running[idx].append_token(tok);
                    self.running[idx].status = SequenceStatus::Finished;
                    self.block_manager
                        .capture_mamba_prefix_state(&self.running[idx], self.running[idx].len());
                    self.block_manager.cache_sequence(&self.running[idx]);
                    self.block_manager.deallocate(&mut self.running[idx]);
                    finished = true;
                    break;
                }
                self.running[idx].append_token(tok);
            }
            if !finished {
                let _ = self.block_manager.ensure_allocate(&mut self.running[idx]);
            }
        }
    }

    pub fn clear_finished(&mut self) {
        let is_pd_server = self.is_pd_server();
        // Collect the finished sequences' report data (id, cached tokens, pd_stats) before the retain() drops them.
        let finished: Vec<(usize, usize, Option<PdSeqStats>)> = self
            .running
            .iter()
            .chain(self.waiting.iter())
            .filter(|s| s.status == SequenceStatus::Finished)
            .map(|s| (s.id, s.prefix_hit_tokens, s.pd_stats.clone()))
            .collect();
        if is_pd_server {
            self.print_free_blocks();
        }
        for (seq_id, cached_tokens, pd) in finished {
            if let Some(pd) = &pd {
                if self.is_pd_mode() {
                    let line = crate::core::qos::format_pd_line(seq_id, pd);
                    if let Some(line) = line {
                        self.finished_pd_lines.insert(seq_id, line);
                        while self.finished_pd_lines.len() > FINISHED_CACHED_TOKENS_MAX {
                            let Some(oldest) = self.finished_pd_lines.keys().min().copied() else { break; };
                            self.finished_pd_lines.remove(&oldest);
                        }
                    }
                    self.finished_pd_stats.insert(seq_id, pd.clone());
                    while self.finished_pd_stats.len() > FINISHED_CACHED_TOKENS_MAX {
                        let Some(oldest) = self.finished_pd_stats.keys().min().copied() else { break; };
                        self.finished_pd_stats.remove(&oldest);
                    }
                }
            }
            self.remember_finished_cached_tokens(seq_id, cached_tokens);
        }
        self.running
            .retain(|seq| seq.status != SequenceStatus::Finished);
        self.waiting
            .retain(|seq| seq.status != SequenceStatus::Finished);
    }

    pub fn release_waitings(&mut self) -> Vec<usize> {
        // Release all waiting sequences since there are no more resources (kv cache)
        let mut released_ids = Vec::with_capacity(self.waiting.len() + self.cached.len());
        for i in 0..self.waiting.len() {
            let seq = &mut self.waiting[i];
            released_ids.push(seq.id);
            seq.status = SequenceStatus::Finished;
            self.block_manager.deallocate(seq);
        }
        self.waiting.clear();
        for i in 0..self.cached.len() {
            let seq = &mut self.cached[i];
            released_ids.push(seq.id);
            seq.status = SequenceStatus::Finished;
            self.block_manager.deallocate(seq);
            // free gpu blocks and also free any CPU swap space
            self.block_manager.free_cpu_swap_for_seq(seq.id);
        }
        self.cached.clear();
        self.block_manager.clear_prefix_cache();
        released_ids
    }

    pub fn release_cache(&mut self, seq_id: usize) {
        if let Some(pos) = self.cached.iter().position(|seq| seq.id == seq_id) {
            let mut seq = self.cached.remove(pos);
            // also free cpu swap
            if seq.status == SequenceStatus::Swapped || seq.status == SequenceStatus::FinishSwapped
            {
                self.block_manager.free_cpu_swap_for_seq(seq_id);
            }
            seq.status = SequenceStatus::Finished;
            self.block_manager.deallocate(&seq);
        }
    }

    // Client disconnects (including agent steering) can arrive mid-prefill
    // or during decoding. Only the completed prompt is safe to reuse. Do not
    // publish generated text, unverified drafts, or pages from failed forwards.
    pub(super) fn cache_interrupted_prompt(&mut self, seq_id: usize) {
        if let Some(seq) = self
            .running
            .iter()
            .chain(&self.waiting)
            .find(|s| s.id == seq_id && !s.is_finished())
        {
            self.block_manager
                .cache_computed_prefix(seq, seq.processed_prompt_tokens());
        }
    }

    pub fn cancel(&mut self, seq_id: usize) {
        // A normal cancellation will release the runner slot itself. Do not
        // leave a scheduler-side release queued for the same sequence.
        self.pending_runner_releases.retain(|&id| id != seq_id);
        for i in 0..self.running.len() {
            let seq = &mut self.running[i];
            if seq.id == seq_id {
                crate::log_warn!("Seq {} - cancel requested (status {})", seq.id, seq.status);
                seq.status = SequenceStatus::Finished;
                self.block_manager.deallocate(seq);
                break;
            }
        }
        if let Some(pos) = self.waiting.iter().position(|seq| seq.id == seq_id) {
            let mut seq = self.waiting.remove(pos).unwrap();
            if seq.num_cached_tokens > 0 && seq.num_cached_tokens < seq.len() {
                crate::log_warn!(
                    "Seq {} - cancel requested mid-prefill (cached {} / {} tokens)",
                    seq.id,
                    seq.num_cached_tokens,
                    seq.len()
                );
            } else {
                crate::log_warn!("Seq {} - cancel requested (status {})", seq.id, seq.status);
            }
            seq.status = SequenceStatus::Finished;
            self.block_manager.deallocate(&seq);
        }
        if let Some(pos) = self.transferred.iter().position(|seq| seq.id == seq_id) {
            let seq = self.transferred.remove(pos).unwrap();
            crate::log_warn!(
                "Seq {} - cancel requested while awaiting PD transfer",
                seq.id
            );
            let _ = self.block_manager.try_release_remote_kvcache(seq.id);
        }
        self.release_cache(seq_id);
        self.running.retain(|seq| seq.id != seq_id);
    }

    pub fn filter_prefill_finished(&mut self, scheduled_ids: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let mut finished_seqs = Vec::new();
        let mut remove_ids = Vec::new();
        let mut chunked_info: Vec<(usize, usize, usize)> = Vec::new(); // (seq_id, cached, remain)
        let mut chunk_finished_info: Vec<(usize, usize)> = Vec::new(); // (seq_id, total_len)
        let chunk_size = self.cfg.effective_prefill_chunk_size();
        for (i, id) in scheduled_ids.iter().enumerate() {
            if *id < self.running.len() {
                let seq = &self.running[*id];
                // The stamped QoS chunk (the no the static default): the runner
                // prefilled with this exact budget, so the finish test must use it.
                let seq_chunk = seq.active_prefill_chunk.unwrap_or(chunk_size);
                let chunk_tokens = seq.prefill_chunk_tokens(seq_chunk);
                if chunk_tokens == 0 || seq.num_cached_tokens + chunk_tokens >= seq.len() {
                    self.block_manager
                        .capture_mamba_prefix_state(seq, seq.len());
                    if seq.len() > chunk_size {
                        chunk_finished_info.push((seq.id, seq.len()));
                    }
                    finished_seqs.push((i, seq.id));
                } else {
                    self.block_manager
                        .capture_mamba_prefix_state(seq, seq.num_cached_tokens + chunk_tokens);
                    remove_ids.push(seq.id);
                    let mut seq = seq.clone();
                    seq.num_cached_tokens += chunk_tokens;
                    // The active mamba slot already contains the state at this
                    // chunk boundary. Keep the captured snapshot available for
                    // other requests, but do not force this in-progress request
                    // to revalidate it on the next scheduling pass.
                    seq.mamba_prefix_hash = None;
                    if seq.active_mamba_prefix_warmup_target().is_none() {
                        seq.clear_mamba_prefix_warmup();
                    }
                    seq.status = SequenceStatus::Waiting;
                    chunked_info.push((
                        seq.id,
                        seq.num_cached_tokens,
                        seq.len() - seq.num_cached_tokens,
                    ));
                    self.waiting.push_back(seq);
                }
            }
        }

        // Per-chunk intermediate log suppressed (the engine's prefill_trace emits the
        // consolidated "Prefill: [seqs] N tokens in Xs (Y tok/s)" line).
        if !chunk_finished_info.is_empty() {
            let seq_ids: Vec<usize> = chunk_finished_info.iter().map(|(id, _)| *id).collect();
            let total: usize = chunk_finished_info.iter().map(|(_, len)| len).sum();
            crate::log_warn!(
                "Chunk prefill finished for {} seq(s) {:?} ({} total tokens)",
                chunk_finished_info.len(),
                seq_ids,
                total
            );
        }

        self.running.retain(|s| !remove_ids.contains(&s.id));
        let (indices, finished_ids): (Vec<usize>, Vec<usize>) = finished_seqs.into_iter().unzip();
        let finished_indices: Vec<usize> = finished_ids
            .iter()
            .filter_map(|&target_id| self.running.iter().position(|seq| seq.id == target_id))
            .collect();
        (indices, finished_indices)
    }

    pub fn try_transfer(&mut self, seq: &mut Sequence) -> TransferOutcome {
        if !self.is_suitable_for_transfer(seq) {
            return TransferOutcome::Local;
        }
        // The NACK cap (the awareness gate re-dispatch bound): a seq whose
        // prefills keep getting NACKed is served locally (no more transfers).
        if seq.pd_nack_retries > pd_nack_retries() {
            return TransferOutcome::Local;
        }
        let cur_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("Time went backwards")
            .as_millis() as usize;

        if let Some(tm) = seq.swapped_time {
            if cur_time - tm < SWAP_COOLING_PERIOD {
                return TransferOutcome::Local;
            }
        }
        // The D's cached prefix blocks (the FSM's `r_D` + the ship package
        // source). The dispatch FSM (the runner-side `PrefillerPool::dispatch`)
        // owns the ship decision now; the master's legacy `ship` flag is
        // passed through for the 1:1 path only.
        let d_cached_blocks = self.block_manager.get_prefix_cache_blocks(seq);
        let d_match_tokens = d_cached_blocks.len() * self.cfg.block_size;
        let delta = seq.len().saturating_sub(d_match_tokens);
        let ship = !d_cached_blocks.is_empty() && delta > pd_ship_threshold();
        if let Ok(result) = self.block_manager.try_transfer_prefill(seq, &d_cached_blocks, ship, d_match_tokens) {
            // The FSM's local outcome: the D's own cache serves the prefill
            // (stamp the ServedLocal mode + the reason; no prefiller transfer).
            if result.local {
                let pd = seq.pd_stats.get_or_insert_with(Default::default);
                pd.served = PdServed::ServedLocal;
                pd.local_cached_tokens = d_match_tokens;
                pd.route_reason = result.reason.clone();
                if pd_debug() {
                    crate::log_warn!(
                        "PD dispatch (Seq {}, {} tokens): local ({})",
                        seq.id, seq.len(), result.reason,
                    );
                }
                return TransferOutcome::Local;
            }
            // The FSM's queue outcome: hold the seq for the next tick
            // (re-probe; the peers may free up) - bounded by the queue age
            // (the liveness invariant: an unsatisfiable request must not
            // spin forever; the budget is a preference, not a hard gate).
            if result.queued {
                let now_ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .expect("Time went backwards")
                    .as_millis() as u64;
                if seq.pd_queue_since_ms == 0 {
                    seq.pd_queue_since_ms = now_ms;
                    if pd_debug() {
                        crate::log_warn!(
                            "PD dispatch (Seq {}, {} tokens): queued ({})",
                            seq.id, seq.len(), result.reason,
                        );
                    }
                } else if now_ms.saturating_sub(seq.pd_queue_since_ms) > pd_queue_max_ms() {
                    // The bounded fallback: serve locally (the D's own
                    // admission still gates the blocks; the local budget is
                    // waived for a request that cannot be served remotely).
                    let pd = seq.pd_stats.get_or_insert_with(Default::default);
                    pd.served = PdServed::ServedLocal;
                    pd.local_cached_tokens = d_match_tokens;
                    pd.route_reason = "local_fallback".to_string();
                    if pd_debug() {
                        crate::log_warn!(
                            "PD dispatch (Seq {}, {} tokens): queue age exceeded ({} ms) -> local fallback ({} was queued)",
                            seq.id, seq.len(), now_ms.saturating_sub(seq.pd_queue_since_ms), result.reason,
                        );
                    }
                    seq.pd_queue_since_ms = 0;
                    return TransferOutcome::Local;
                }
                self.waiting.push_front(seq.clone());
                return TransferOutcome::Held;
            }
            // Stamp the PD routing stats on the sequence for the end-of-seq report.
            let pd = seq.pd_stats.get_or_insert_with(Default::default);
            pd.served = PdServed::Transferred;
            pd.route_reason = result.reason.clone();
            pd.dispatch_ms = (SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time went backwards")
                .as_millis() as u64)
                .saturating_sub(cur_time as u64);
            if let Some((peer_idx, reason, url)) = &result.route {
                pd.prefiller_idx = Some(*peer_idx);
                pd.route_reason = reason.clone();
                pd.prefiller_url = Some(url.clone());
            }
            // Client: Offload prefill request to PD server
            seq.swapped_time = Some(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .expect("Time went backwards")
                    .as_millis() as usize,
            );
            if result.success {
                if pd_debug() {
                    crate::log_warn!(
                        "Prefill request (Seq {}, {} tokens) transfered to PD server: reason={}",
                        seq.id, seq.len(), result.reason,
                    );
                }
                seq.pd_first_token = None;
                seq.pd_queue_since_ms = 0;
                self.transferred.push_back(seq.clone());
                TransferOutcome::Transferred
            } else {
                crate::log_warn!(
                    "Unable transfer prefill request (Seq {}) to PD server. Retry later...",
                    seq.id
                );
                self.waiting.push_front(seq.clone()); // push back, retry later
                TransferOutcome::Held
            }
        } else {
            TransferOutcome::Local
        }
    }

    pub fn try_swap_in(&mut self) {
        let cur_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("Time went backwards")
            .as_millis() as usize;

        for i in 0..self.cached.len() {
            let (status, swapped_time, seq_id) = {
                let seq = &self.cached[i];
                (seq.status, seq.swapped_time().unwrap_or(cur_time), seq.id)
            };
            if status != SequenceStatus::Swapped || cur_time - swapped_time < SWAP_COOLING_PERIOD {
                continue;
            }

            let available_kvcache_tokens = self.get_available_kv_tokens();
            let swap_in_required_tokens = self
                .block_manager
                .swap_in_required_blocks(&self.cached[i])
                .saturating_mul(self.cfg.block_size);
            if !self.block_manager.can_swap_in(&self.cached[i])
                || (available_kvcache_tokens.saturating_sub(swap_in_required_tokens)
                    < MIN_KVCACHE_TOKENS_LEFT_FOR_SWAP)
            {
                if !self.running.is_empty() {
                    // Wait for swap in
                    continue;
                }

                let required_blocks = self
                    .block_manager
                    .swap_in_required_blocks(&self.cached[i])
                    .saturating_add(1);
                let evicted = self
                    .block_manager
                    .evict_prefix_cache_until_free(required_blocks);
                if evicted > 0 {
                    crate::log_warn!(
                        "Evicted {} prefix cache block(s) for swap-in Seq {}.",
                        evicted,
                        seq_id
                    );
                    break;
                }

                let seq_id = self.cached[i].id;
                crate::log_error!(
                    "No KvCache left for swap in Seq {} — cancelling request.",
                    seq_id
                );
                self.cancel(seq_id);
                break;
            }

            let mut seq = self.cached.remove(i);
            seq.swapped_time = Some(cur_time);
            let partial_swap = self.block_manager.has_partial_cpu_swap(seq.id);
            if !partial_swap {
                seq.clear_block_table(); // reallocate block table since previous gpu blocks were freed
            }

            if let Err(_) = self.block_manager.ensure_allocate(&mut seq) {
                // Transient: GPU blocks may be available on the next schedule pass.
                // Keep the swapped CPU KV and GDN slot so swap-in can retry.
                if partial_swap {
                    self.block_manager
                        .rollback_partial_swap_in_allocation(&mut seq);
                }
                seq.status = SequenceStatus::Swapped;
                self.cached.push(seq);
                break;
            }

            // Swap in data from CPU (if swapped out previously)
            match self.block_manager.swap_in(&mut seq) {
                Ok(_) => {
                    seq.status = SequenceStatus::Running;
                    crate::log_warn!("Seq {} is swapped in for execution!", seq.id);
                }
                Err(e) => {
                    crate::log_error!("Seq {} swap in failed: {:?}!", seq.id, e);
                    if partial_swap {
                        self.block_manager
                            .rollback_partial_swap_in_allocation(&mut seq);
                    } else {
                        self.block_manager.deallocate(&seq);
                        seq.clear_block_table();
                    }
                    if self.block_manager.has_cpu_swap(seq.id) {
                        // CPU swap data intact — retry on a later schedule pass.
                        seq.status = SequenceStatus::Swapped;
                        self.cached.push(seq);
                    } else {
                        // CPU swap state lost — abort and release the GDN slot.
                        self.request_runner_release(seq.id);
                    }
                    break;
                }
            }
            self.qos_gain_at_admission.insert(seq.id, self.policy.gain());
            self.running.push(seq);
            break;
        }
    }

    // swap out one sequence a time
    pub fn try_swap_out(&mut self, idx: usize, is_running: bool) -> bool {
        if (cfg!(feature = "metal") || is_running && idx >= self.running.len())
            || (!is_running && idx >= self.cached.len())
        {
            return false;
        }

        let mut seq = if is_running {
            &mut self.running[idx]
        } else {
            &mut self.cached[idx]
        };

        // If sequence has blocks, attempt to swap to CPU.
        // If cannot swap, fallback.
        if !seq.block_table.is_empty()
            && (seq.status == SequenceStatus::Running || seq.status == SequenceStatus::Cached)
            && self.block_manager.can_swap_out(&seq)
        {
            let prefix_mode = self.block_manager.prefix_cache_enabled();
            if !prefix_mode {
                // make sure we have identical number of blocks when swapping in
                // for decoding
                if let Err(_) = self.block_manager.ensure_allocate(&mut seq) {
                    return false;
                }
            }
            match self.block_manager.swap_out(&mut seq) {
                Ok(_) => {
                    let mut seq = if is_running {
                        self.running.remove(idx)
                    } else {
                        // Even though the cached sequence swapped out,
                        // no need remove it from cached list since it can be recoved
                        self.cached.remove(idx)
                    };
                    if seq.status == SequenceStatus::Running {
                        seq.status = SequenceStatus::Swapped;
                    } else {
                        seq.status = SequenceStatus::FinishSwapped;
                    }
                    // seq.num_cached_tokens = seq.len();
                    if !prefix_mode {
                        self.block_manager.deallocate(&seq);
                    }
                    // block table need to be reallocated when swapping in
                    self.cached.push(seq.clone());
                    return true;
                }
                Err(e) => {
                    crate::log_warn!("Swap out failed for seq {}: {:?}", seq.id, e);
                }
            }
        }
        return false;
    }

    pub fn try_swap_out_by_id(&mut self, seq_id: usize, is_running: bool) -> bool {
        if is_running {
            if let Some(pos) = self.running.iter().position(|seq| seq.id == seq_id) {
                return self.try_swap_out(pos, true);
            }
        } else {
            if let Some(pos) = self.cached.iter().position(|seq| seq.id == seq_id) {
                return self.try_swap_out(pos, false);
            }
        }
        false
    }

    pub fn is_pd_mode(&self) -> bool {
        self.pd_config.is_some()
    }

    pub fn is_pd_server(&self) -> bool {
        if let Some(p_cfg) = &self.pd_config {
            matches!(p_cfg.role, PdRole::Server)
        } else {
            false
        }
    }

    pub fn is_suitable_for_transfer(&mut self, seq: &mut Sequence) -> bool {
        if seq.status == SequenceStatus::Swapped // swapped out sequence
            || seq.status == SequenceStatus::FinishSwapped // swapped out and finished sequence
            || seq.len() < PD_PREFILL_TRANSFER_NUM_TOKEN_THRESHOLD
        // prefill length < 128
        {
            return false;
        }

        // Check prefix cache: if most tokens are already cached, do local prefill
        let cached_tokens = self.block_manager.get_prefix_cache_match_tokens(seq);
        let new_tokens = seq.len().saturating_sub(cached_tokens);
        if cached_tokens > 0 && new_tokens < PD_LOCAL_PREFILL_NEW_TOKEN_THRESHOLD {
            // The D's own front-end prefix cache may have served this prefill (the no a P
            // transfer). When the D holds most of the prompt, stamp the `ServedLocal` mode
            // so the report shows "served from the D front-end cache (N cached)".
            if self.is_pd_mode() {
                if cached_tokens > 0 {
                    let pd = seq.pd_stats.get_or_insert_with(Default::default);
                    pd.served = PdServed::ServedLocal;
                    pd.local_cached_tokens = cached_tokens;
                }
            }
            crate::log_info!(
                "Seq {} has {} cached tokens, {} new tokens - doing local prefill",
                seq.id,
                cached_tokens,
                new_tokens
            );
            return false;
        }

        true
    }

    /// Client: Check for finished prefills and move them to the running queue.
    pub fn try_receive_kvcache(&mut self) -> Result<()> {
        let mut finished_seq_ids = Vec::new();
        let cur_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("Time went backwards")
            .as_millis() as usize;
        for idx in 0..self.transferred.len() {
            let seq_id = self.transferred[idx].id;
            if cur_time - self.transferred[idx].swapped_time().unwrap_or(cur_time)
                < PD_PREFILL_STATUS_CHECK_COOLING_PERIOD
            {
                continue;
            }

            self.transferred[idx].swapped_time = Some(cur_time);
            let status = self.block_manager.try_check_prefill_status(seq_id);
            if disagpd_debug() {
                crate::log_info!("[disagpd] try_receive_kvcache: seq={} check_prefill_status={:?}", seq_id, status);
            }
            // The awareness-gate NACK (the P held the `needs_state` prefill
            // for its package past the gate window): re-dispatch (the full
            // FSM again; the bounded retry cap ends in the local escape or
            // the abort).
            if let Ok(2) = status {
                let seq = &mut self.transferred[idx];
                seq.pd_nack_retries += 1;
                if seq.pd_nack_retries > pd_nack_retries() {
                    crate::log_warn!(
                        "PD NACK retry cap for seq {} ({}): serving locally",
                        seq_id, seq.pd_nack_retries
                    );
                } else {
                    crate::log_warn!(
                        "PD NACK for seq {} (retry {}): re-dispatching",
                        seq_id, seq.pd_nack_retries
                    );
                }
                seq.status = SequenceStatus::Waiting;
                self.waiting.push_front(seq.clone());
                continue;
            }
            if status.is_err() || status.ok() != Some(1) {
                continue;
            }
            // We have the data. Can we allocate space for it?
            let can_alloc = self.block_manager.can_allocate_without_prefix(&self.transferred[idx]);
            if disagpd_debug() {
                crate::log_info!("[disagpd] try_receive_kvcache: seq={} can_allocate_without_prefix={} free_blocks={} needed={}", seq_id, can_alloc, self.block_manager.get_num_free_blocks(), self.transferred[idx].num_blocks());
            }
            if !can_alloc {
                // Not enough memory right now. Put data back and try later.
                let evicted = self
                    .block_manager
                    .evict_prefix_cache_until_free(self.transferred[idx].num_blocks());
                if evicted > 0 {
                    crate::log_warn!(
                        "Evicted {} prefix cache block(s) for Seq {} KvCache receiving!",
                        evicted,
                        seq_id
                    );
                    break;
                }

                crate::log_warn!(
                    "KvCache Transfer: Seq {} prefill finished on PD server, but no blocks to receive. Will retry.",
                    seq_id
                );
                // For simplicity, we just break and retry next cycle.
                break;
            }

            // Allocate GPU blocks for the sequence
            if disagpd_debug() {
                crate::log_info!("[disagpd] try_receive_kvcache: seq={} BEFORE allocate_without_prefix", seq_id);
            }
            self.block_manager
                .allocate_without_prefix(&mut self.transferred[idx])?;
            if disagpd_debug() {
                crate::log_info!("[disagpd] try_receive_kvcache: seq={} AFTER allocate_without_prefix blocks={}", seq_id, self.transferred[idx].block_table.len());
            }

            // Perform the actual KV cache data transfer
            let mut success = false;
            if disagpd_debug() {
                crate::log_info!("[disagpd] try_receive_kvcache: seq={} BEFORE try_receive_kvcache broadcast", seq_id);
            }
            match self
                .block_manager
                .try_receive_kvcache(&self.transferred[idx])
            {
                Ok((ret, first_token, sending_time, num_cached_tokens, kv_bytes, gdn_bytes, prefill_ms)) => {
                    if disagpd_debug() {
                        crate::log_info!("[disagpd] try_receive_kvcache: seq={} AFTER try_receive_kvcache ret={} first_token={} kv_bytes={} gdn_bytes={} prefill_ms={}", seq_id, ret, first_token, kv_bytes, gdn_bytes, prefill_ms);
                    }
                    let seq = &mut self.transferred[idx];
                    success = ret;
                    if success {
                        seq.num_cached_tokens = num_cached_tokens;
                        seq.prefix_hit_tokens = num_cached_tokens;
                        // The PD seq-stat: the D-side transfer wall (the `sending_time` -> now)
                        // + the P's prefix-hit count (the `num_cached_tokens`, the P's cached
                        // prefix, not the D's own) + the data-plane IO (the `kv_bytes` + the
                        // `gdn_bytes` moved P->D) + the P-side prefill wall (the `prefill_ms`).
                        let now_ms = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .expect("Time went backwards")
                            .as_millis() as u64;
                        let pd = seq.pd_stats.get_or_insert_with(Default::default);
                        pd.transfer_ms = now_ms.saturating_sub(sending_time as u64);
                        pd.kv_bytes = kv_bytes as u64;
                        pd.gdn_bytes = gdn_bytes as u64;
                        pd.prefill_ms = prefill_ms;
                        seq.pd_stats.get_or_insert_with(Default::default).served =
                            PdServed::Transferred;
                        // Update sequence and move to running
                        // The first token is generated on PD server,
                        // it has been transfered to client, but haven't been send to user
                        seq.append_token(first_token);
                        seq.pd_first_token = Some(first_token);
                        seq.status = SequenceStatus::Running;
                        self.qos_gain_at_admission.insert(seq.id, self.policy.gain());
                        self.running.push(seq.clone());
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .expect("Time went backwards")
                            .as_millis() as usize;
                        let transfer_duration = now - sending_time;

                        if transfer_duration > 10000 {
                            // Log a warning when a sequence takes an unusually long time to receive and swap-in.
                            // Possible causes: insufficient KV cache on server or client, or low communication bandwidth.
                            crate::log_warn!(
                                "KvCache Transfer: Seq {} prefill finished, but receive (with swap-in) time was unexpectedly long ({} s).",
                                seq.id,
                                transfer_duration / 1000
                            );
                        } else {
                            crate::log_info!(
                                "KvCache Transfer: Seq {} prefill finished and received in {} ms!",
                                seq.id,
                                transfer_duration
                            );
                        };

                        // Since KVCache Transfer involved here, the prefill speed might not accurate
                        // since receive remote kvcache requires sufficient local cache memory (sometime pending for kvcache)
                        // The actual prefill speed need to exclude the transfer time, for simplicity we didn't do that

                        self.block_manager.try_release_remote_kvcache(seq.id)?;
                    } else {
                        crate::log_error!(
                            "KvCache Transfer: Seq {} prefill finished but failed to receive. Aborting seq.",
                            seq.id,
                        );
                    }
                }
                Err(e) => {
                    crate::log_error!(
                        "KvCache Transfer: Failed to receive KV cache for seq {}: {}. Aborting seq.",
                        seq_id, e
                    );
                }
            }

            let seq = &mut self.transferred[idx];
            if !success {
                seq.status = SequenceStatus::Finished; // Mark as failed
                self.qos_gain_at_admission.insert(seq.id, self.policy.gain());
                self.running.push(seq.clone());
            }
            finished_seq_ids.push(seq.id);
        }

        // Remove all processed sequences from the transferred queue
        self.transferred
            .retain(|s| !finished_seq_ids.contains(&s.id));
        Ok(())
    }

    pub fn get_num_cached_tokens(&self) -> usize {
        self.block_manager.prefix_cache_blocks() * self.block_manager.get_block_size()
    }

    /// Monotonic progress for the agent's idle timer. During chunked prefill
    /// the whole input is already in token_ids, but only the cached prefix has
    /// been processed. Between chunks the sequence returns to the waiting queue.
    pub(crate) fn processed_tokens(&self, seq_id: usize) -> Option<usize> {
        self.running
            .iter()
            .chain(&self.waiting)
            .find(|s| s.id == seq_id)
            .map(|s| s.processed_prompt_tokens() + s.output_len())
    }

    /// Per-seq prefix-cache hit count for response finalization. Falls back
    /// to `finished_cached_tokens` for seqs already swept by `clear_finished`.
    pub fn get_num_cached_tokens_for_seq(&self, seq_id: usize) -> Option<usize> {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .chain(self.cached.iter())
            .chain(self.transferred.iter())
            .find(|s| s.id == seq_id)
            .map(|s| s.prefix_hit_tokens)
            .or_else(|| self.finished_cached_tokens.get(&seq_id).copied())
    }

    /// Per-seq PD routing/transfer stat line for response finalization.
    /// Searches the live lists first (the sequence is still resident at completion time),
    /// then falls back to `finished_pd_lines` for seqs already swept by `clear_finished`.
    pub fn get_pd_line_for_seq(&self, seq_id: usize) -> Option<String> {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .chain(self.cached.iter())
            .chain(self.transferred.iter())
            .find(|s| s.id == seq_id)
            .and_then(|s| s.pd_stats.as_ref())
            .and_then(|pd| crate::core::qos::format_pd_line(seq_id, pd))
            .or_else(|| self.finished_pd_lines.get(&seq_id).cloned())
    }

    /// Per-seq PD stats for the /metrics export.
    pub fn get_pd_stats_for_seq(&self, seq_id: usize) -> Option<PdSeqStats> {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .chain(self.cached.iter())
            .chain(self.transferred.iter())
            .find(|s| s.id == seq_id)
            .and_then(|s| s.pd_stats.clone())
            .or_else(|| self.finished_pd_stats.get(&seq_id).cloned())
    }

    fn remember_finished_cached_tokens(&mut self, seq_id: usize, num_cached_tokens: usize) {
        self.finished_cached_tokens
            .insert(seq_id, num_cached_tokens);
        while self.finished_cached_tokens.len() > FINISHED_CACHED_TOKENS_MAX {
            let Some(oldest_seq_id) = self.finished_cached_tokens.keys().min().copied() else {
                break;
            };
            self.finished_cached_tokens.remove(&oldest_seq_id);
        }
    }

    pub fn evict_prefix_cache_until_free(&mut self, min_free_blocks: usize) -> usize {
        self.block_manager
            .evict_prefix_cache_until_free(min_free_blocks)
    }

    pub fn evict_prefix_cache_blocks(&mut self, blocks: usize) -> usize {
        self.block_manager.evict_prefix_cache_blocks(blocks)
    }

    fn evict_prefix_cache_under_pressure(&mut self) -> usize {
        let cached_blocks = self.block_manager.prefix_cache_blocks();
        if cached_blocks == 0 {
            return 0;
        }
        let blocks = ((cached_blocks as f32) * PREFIX_CACHE_PRESSURE_EVICT_PERCENT).ceil() as usize;
        let blocks = blocks.max(1);
        self.block_manager.evict_prefix_cache_blocks(blocks)
    }

    pub fn get_available_kv_tokens(&self) -> usize {
        let free_blocks = self.block_manager.get_num_free_blocks();
        free_blocks * self.block_manager.get_block_size()
    }

    pub fn get_total_kv_tokens(&self) -> usize {
        let total_blocks = self.block_manager.get_num_total_blocks();
        total_blocks * self.block_manager.get_block_size()
    }

    pub fn get_cpu_swap_usage(&self) -> (f32, f32) {
        const SIZE_IN_GB: usize = 1024 * 1024 * 1024;
        let kvcache_memory_gb = self.cfg.kvcache_memory_bytes as f32 / SIZE_IN_GB as f32;
        if cfg!(feature = "metal") {
            // Metal use unified memory, no cpu swap memory used
            (0f32, 0f32)
        } else {
            let cpu_kvcache_memory_gb = kvcache_memory_gb * self.cfg.cpu_mem_fold.unwrap_or(0.5f32);
            (
                self.block_manager.get_cpu_swap_usage() * cpu_kvcache_memory_gb,
                cpu_kvcache_memory_gb,
            )
        }
    }

    pub fn print_free_blocks(&self) {
        const SIZE_IN_GB: usize = 1024 * 1024 * 1024;
        let total_blocks = self.block_manager.get_num_total_blocks();
        let free_blocks = self.block_manager.get_num_free_blocks();
        let used_percent =
            100.0f32 - (free_blocks as f32 * 1.0f32 / total_blocks as f32) * 100.0f32;
        let kvcache_memory_gb = self.cfg.kvcache_memory_bytes as f32 / SIZE_IN_GB as f32;
        #[cfg(feature = "cuda")]
        let cpu_swap_log = {
            let cpu_kvcache_memory_gb = kvcache_memory_gb * self.cfg.cpu_mem_fold.unwrap_or(0.5f32);
            format!(
                "CPU swap used {:.1}% ({:.2}GB/{:.2}GB)",
                self.block_manager.get_cpu_swap_usage() * 100.0f32,
                self.block_manager.get_cpu_swap_usage() * cpu_kvcache_memory_gb,
                cpu_kvcache_memory_gb,
            )
        };
        #[cfg(not(feature = "cuda"))]
        let cpu_swap_log = "".to_string();

        crate::log_info!(
            "GPU Kvcache: {} blocks ({} tokens) free, used {:.1}% ({:.2}GB/{:.2}GB); {}",
            free_blocks,
            free_blocks * self.block_manager.get_block_size(),
            used_percent,
            used_percent / 100.0f32 * kvcache_memory_gb,
            kvcache_memory_gb,
            cpu_swap_log,
        );
        if let Some(capacity) = self.cfg.mamba_cache_capacity {
            if capacity > 0 && self.cfg.mamba_slot_bytes > 0 {
                let active_slots = (self.running.len()
                    + self.waiting.len()
                    + self.cached.len()
                    + self.transferred.len())
                .min(capacity);
                let active_percent = active_slots as f32 * 100.0f32 / capacity as f32;
                let slot_mb = self.cfg.mamba_slot_bytes as f32 / 1024.0f32 / 1024.0f32;
                let used_gb = (active_slots * self.cfg.mamba_slot_bytes) as f32 / SIZE_IN_GB as f32;
                let budget_gb = self.cfg.mamba_memory_bytes as f32 / SIZE_IN_GB as f32;
                crate::log_info!(
                    "GPU MambaState: {} / {} slots used ({:.1}%), approx {:.2}GB/{:.2}GB (slot {:.2}MB)",
                    active_slots,
                    capacity,
                    active_percent,
                    used_gb,
                    budget_gb,
                    slot_mb
                );
            }
        }
    }

    pub fn kv_cache_usage_percent(&self) -> f32 {
        let total_blocks = self.block_manager.get_num_total_blocks();
        let free_blocks = self.block_manager.get_num_free_blocks();
        1.0f32 - (free_blocks as f32 * 1.0f32 / total_blocks as f32)
    }

    /// Check if the given token is a tool call end token
    /// This supports both:
    /// 1. Explicit tool call end tokens (e.g., </tool_call> in XML format)
    /// 2. JSON end token "}" combined with Regex validation for {..."name":..., "arguments":...} pattern
    ///    (only used as a fallback for models without explicit end token IDs)
    pub fn is_tool_call_end(&self, token: u32, idx: usize) -> bool {
        // 1. Check for explicit tool call end tokens (XML style)
        if self.tool_call_end_token_ids.contains(&token) {
            // If we know start token IDs for this model, only treat end markers as structural
            // when a start marker has already appeared in generated output.
            if !self.tool_call_start_token_ids.is_empty() {
                let has_start = self.running[idx]
                    .output_ids
                    .iter()
                    .any(|id| self.tool_call_start_token_ids.contains(id));
                if !has_start {
                    return false;
                }
            }
            return true;
        }

        // 2. JSON regex fallback — only for models without explicit end token IDs.
        // Models with known end tokens (e.g. Qwen3's </tool_call> = 151658) should
        // rely solely on the token ID check above. The regex
        //   \{\s*"name"\s*:.*"arguments"\s*:.*\}\s*$
        // can match prematurely at the inner `}` of the arguments dict before the
        // outer `}` and the actual end token are generated.
        if !self.tool_call_end_token_ids.is_empty() {
            return false;
        }

        if self.json_end_token_id == Some(token) {
            if let Some(tokenizer) = &self.tokenizer {
                let mut temp_output = self.running[idx].output_ids.to_vec();
                temp_output.push(token);

                if let Ok(decoded) = tokenizer.decode(&temp_output, true) {
                    if self.tool_call_regex.is_match(&decoded) {
                        return true;
                    }
                }
            }
        }

        false
    }

    fn stop_sequence_match_index(&self, token: u32, seq: &Sequence) -> Option<usize> {
        let Some(stop_sequences) = &seq.sampling_params.stop_token_ids else {
            return None;
        };
        if stop_sequences.is_empty() {
            return None;
        }

        for (idx, stop) in stop_sequences.iter().enumerate() {
            if stop.is_empty() {
                continue;
            }
            if stop.len() == 1 {
                if stop[0] == token {
                    return Some(idx);
                }
                continue;
            }

            let prior_len = seq.output_ids.len();
            if stop.len() - 1 > prior_len {
                continue;
            }
            let start_idx = prior_len + 1 - stop.len();
            if seq.output_ids[start_idx..] == stop[..stop.len() - 1]
                && stop[stop.len() - 1] == token
            {
                return Some(idx);
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::{active_sequence_limit, prefill_rate_ema_update};

    #[test]
    fn prefill_rate_ema_first_sample_and_update() {
        // First sample: prev 0 -> 30% of the measured rate.
        assert!((prefill_rate_ema_update(0.0, 1000, 100.0) - 3000.0).abs() < 1e-9);
        // Second sample blends 30/70.
        let e1 = prefill_rate_ema_update(0.0, 1000, 100.0); // 3000 tps
        let e2 = prefill_rate_ema_update(e1, 2000, 100.0); // 20000 tps
        assert!((e2 - (0.3 * 20000.0 + 0.7 * 3000.0)).abs() < 1e-9);
        // No update on zero tokens or zero/missing time.
        assert_eq!(prefill_rate_ema_update(500.0, 0, 100.0), 500.0);
        assert_eq!(prefill_rate_ema_update(500.0, 100, 0.0), 500.0);
    }

    #[test]
    fn active_sequence_limit_uses_mamba_capacity_for_hybrid_models() {
        assert_eq!(active_sequence_limit(8, Some(5)), 5);
        assert_eq!(active_sequence_limit(5, Some(9)), 5);
    }

    #[test]
    fn active_sequence_limit_respects_parallel_limit_for_non_hybrid_models() {
        assert_eq!(active_sequence_limit(1, None), 1);
    }

    #[test]
    fn active_sequence_limit_never_exceeds_mamba_or_parallel_capacity() {
        assert_eq!(active_sequence_limit(12, Some(4)), 4);
        assert_eq!(active_sequence_limit(0, None), 1);
    }

    #[test]
    fn active_sequence_limit_preserves_zero_mamba_as_disabled() {
        assert_eq!(active_sequence_limit(7, Some(0)), 7);
    }
}
