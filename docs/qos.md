# QoS Scheduling — the model-based prefill/decode balancer

The QoS controller bounds decode inter-token latency (ITL) under prefill load and
selects the prefill chunk size that maximizes measured throughput on the current
hardware. It is a **model-based** controller (per MuxWise ASPLOS'26, DuetServe
ICML'26, Gate-and-Route 2026): a one-time startup calibration profiles the system,
and a single integral gain adapts the prefill chunk when decode ITL exceeds the
profiled SLO under multi-sequence load. It is **inert (zero overhead) for a single
sequence** and **opt-in-off** via `XINFER_QOS=0`.

## The two operating regimes

- **Solo (≤1 running sequence):** the controller takes an O(1) fast path — no
  block-manager queries, no clock read, no integral update. It serves the
  calibrated optimal prefill chunk for the sequence's context length and never
  suppresses. A solo workload is bit-for-bit as fast as (and prefill-faster than)
  the static scheduler.
- **Contended (≥2 running sequences):** the integral gain drives the prefill chunk
  down (and eventually to a full prefill pause) whenever the measured decode ITL
  exceeds the SLO, protecting the decodes; it drives the chunk back up when ITL is
  under the SLO. A first-admission cap bounds any shared prefill step so a burst of
  new sequences cannot OOM the GPU.

## Calibration (startup, ~30–90 s, persisted)

On boot, if QoS is active and no valid profile is loaded, the engine profiles the
system under **real workload shapes** (synthetic sequential-token content — distinct
tokens, no prefix-cache hits, no attention shortcuts):

1. **Prefill curve** — for each context class (16k, 64k) and chunk candidate
   (2048…32768), a scratch sequence holds the class's full KV while the chunk steps
   through it; the per-chunk prefill tok/s is recorded. The peak-throughput chunk per
   context class is the `optimal_chunk` for that class.
2. **Solo decode** — 64 decode steps at each context class → `decode_solo_tps` (the
   SLO source: `SLO = 1000 / decode_solo_tps`).
3. **Batch decode** — `decode_steps` × the admission-limit sequences →
   `decode_batch_tps` (the /metrics batch-scaling curve).

The calibration is **constrained to the boot-planned memory envelope**: a probe only
runs if its estimated transient fits the free pool (the boot-reported free memory minus
the probe's own KV, at the boot-reported bytes/token). A probe that would exceed the
planned workspace is excluded rather than OOM'd — an OOM during a decode *graph
replay* taints the CUDA context (sticky illegal-address in the cudarc `Drop` → runner
abort), so the calibration never triggers one. The prefill probes are eager (a clean
OOM is recoverable); the decode probes are margin-preflighted.

The result is a `QosProfile` (the KPI tables) persisted to disk, gated by a single
**hardware/TP hash** (xx64 over the GPU name + memory + CUDA driver version + the TP
shard count) and a **model fingerprint** (family, layers, hidden, vocab, KV dtype). Any
change — GPU, driver, TP layout, or model — invalidates the profile and triggers a
re-calibration. Deleting the file also forces a re-calibration.

### Profile location (`--qos-profile`)

- **flag absent** (the default): no persistence — calibration is **skipped entirely**.
  The profile is re-measured at every boot. Zero file I/O, zero stale-profile risk,
  zero boot-time calibration cost.
- **flag, no value**: stored alongside the model weights
  (`<model-dir>/xinfer_qos_profile.json`). Calibration runs on the first boot,
  saves the profile, and loads it on subsequent boots.
- **flag, a directory**: `<dir>/xinfer_qos_profile.json`.
- **flag, a file path**: that exact path.

Deleting the profile file forces a re-calibration on the next boot. The profile is
fingerprinted (hardware + model): a change — GPU, driver, TP layout, or model —
invalidates the profile and triggers a re-calibration.

In the docker QA the profile dir is a compose-mounted workspace subtree
(`.xbot/qos-profiles` → `/qos-profiles`), host-visible and verifiable.

## The controller

`QosController` (one per model instance, owned by the `Scheduler`):

- `plan(running, blocks)` → the per-step `StepPlan { chunk_size, token_budget,
  suppress_prefill, spec_draft_len }`. Solo → the optimal chunk, no suppression.
  Contended → the integral update (`suppress += gain_kp × (itl_ema − SLO)/SLO`,
  anti-windup, bounded [0,1]) interpolates the chunk from optimal → floor (256), and
  `suppress > 0.9` hard-pauses prefill.
- `record_step(step_ms)` → the ITL EMA (0.9/0.1). Only the contended path records.
- `calibrate(…)` / `load_profile` / `save_profile` → the profile lifecycle.

The integral gain is `1/64` (settles in ~64 sustained-violation steps) — derived from
the SLO, not a blind constant.

## The admission cap (the OOM guard)

A **shared** prefill step (anything but a lone waiting sequence with nothing running)
is capped at `2 × static_chunk` tokens, and the per-sequence chunk is capped to the same
bound — so a calibrated solo chunk (e.g. 32768) cannot open a shared step wider than the
measured OOM boundary (16384-token steps complete; 24576 OOM on this GPU class). A solo
prefill keeps the full calibrated chunk (a single large forward is memory-safe — the 64k
single-seq runs prove it). QoS-off keeps the legacy uncapped budget (the baseline is the
baseline). A per-step admitted-sequence width cap (`max_concurrent_seqs`, the measured
safe width) closes the shape hole: a step's *total* can fit the token budget in an
unserviceable *shape* (4×4096 = 2×8192 total, but 4-wide exceeds the per-seq workspace).

## The per-sequence dynamic speculative K (the spec-decode bridge)

The scheduler owns a per-seq draft-length map (`last_spec_draft_len`). The runner reports
each sequence's next-step K (`SpecStepOut.next_k`, from the rolling prefix-acceptance
curve knee); the scheduler records it (`record_spec_k_feedback`) and pre-allocates the
verify KV per-seq (`prepare_step_view` → `pre_allocate_mtp_blocks`), stamping `spec_k`
onto the sequence so it travels over the DecodeSequence IPC. This is the transport the
spec-decode branch's dynamic-K + the basalt `draft_cum` window policy build on.

## The flamegraph profiler (`--features profile`)

A `pprof` CPU sampler (997 Hz, prime — avoids timer-interrupt aliasing), **off by default**
(zero-impact: not compiled, not branched, not allocated when the feature is off). When on,
each process (the master + the runner subprocess) samples from the first request and writes a
per-sequence flamegraph SVG to `$XINFER_GRAPH_DIR` (the compose-mounted `.xbot/graphs`
subtree) at every sequence-stats emission — so every sequence that runs produces a graph, in
both processes (the master's scheduler/IPC/server frames + the runner's forward/sampling/GDN
frames). This is the tool that localizes per-step costs (e.g. the QoS overhead question) to
actual frames instead of A/B inference.

## Performance gate (the acceptance bar)

QoS-ON must be **faster-or-equal to QoS-OFF in every test** (the absolute gate; boot time is
excluded — it is not runtime performance). Measured on the 9B hybrid-GDN model, repo-saturated
inputs (16k/32k/64k), one container at a time:

- **Solo decode:** parity (within ±2% run-to-run; the fast path does *less* per-step work than
  the QoS-off full path — no BlockSnapshot, no clock read, no integral update).
- **Solo prefill:** QoS-on ≥ QoS-off (the calibrated optimal chunk ≥ the static 8192).
- **Multi-seq (4×16k/32k/64k):** QoS-off OOMs (the uncapped one-shot prefill batch); QoS-on
  completes (the admission cap). Availability win.
- **Contended (2×32k decode + 64k prefill):** QoS-on protects the decodes (the integral
  suppresses the incoming prefill; the starved decodes recover to ~10–25 t/s vs ~2.4–3.1 t/s
  QoS-off) and completes where QoS-off OOMs. Latency + availability win.

The single-stream decode is power-capped on this GPU (150 W); run-to-run variance is ~±2%, so
"solo parity" is the honest bar there, and the wins are in the multi/contended regimes where the
static scheduler OOMs or starves.

## Configuration surface

| knob | default | effect |
|---|---|---|
| `XINFER_QOS` | on | master switch (off = the legacy static scheduler) |
| `XINFER_DEBUG_QOS` | off | the `[qos]` diagnostic log lines |
| `--qos-profile [path]` | absent | profile persistence (absent = calibration skipped, re-measure every boot) |
| `--prefill-chunk-size` | 8192 | the static chunk (the QoS-off baseline + the cap reference) |
| `QosConfig.itl_slo_ms` | profiled | override the derived SLO |
| `XINFER_METRICS_HISTORY` | 16 | the /metrics per-sequence ring buffer capacity |

## Metrics infrastructure (`/metrics`, per-sequence telemetry)

The `/metrics` endpoint is a Prometheus scrape target (`text/plain; version=0.0.4`). It exports:

**Controller state (live gauges):** `xinfer_qos_active`, `xinfer_qos_suppress`, `xinfer_qos_itl_ms`, `xinfer_qos_slo_ms`, `xinfer_qos_calibrated`.

**Calibration profile (static gauges):** `xinfer_qos_prefill_peak_tps`, `xinfer_qos_max_concurrent_prefill`, per-context `xinfer_qos_prefill_chunk{ctx}`, per-context `xinfer_qos_prefill_tps{ctx}`, per-context `xinfer_qos_decode_solo_tps{ctx}`, per-concurrency `xinfer_qos_decode_batch_tps{n}`.

**Per-sequence operating stats (ring buffer):** the last N completed sequences are exported as gauges with an `idx` label (0..N-1, most recent last). Fields: `xinfer_seq_prompt_tokens_total`, `xinfer_seq_prompt_tokens_cached`, `xinfer_seq_prompt_tps_actual`, `xinfer_seq_prompt_tps_synthetic`, `xinfer_seq_decode_tps`. The ring capacity is controlled by `XINFER_METRICS_HISTORY` (default 16) — this ensures scrapers that poll faster than the scrape interval still see recent sequences without cardinality explosion (bounded label set: one `idx` per metric name, max 16 values).

**System stats (live gauges, update on every scrape):** `xinfer_kv_pool_total_blocks` (boot-fixed), `xinfer_kv_pool_free_blocks` (live), `xinfer_kv_pool_used_blocks` (live), `xinfer_active_sequences` (live).

**Partition semantics:** `prompt_tps_actual` = actual computed tokens / prefill wall time (the raw kernel rate). `prompt_tps_synthetic` = total prompt tokens (cached + actual) / prefill wall time (the capacity-planning rate — how much the system served, including cache hits). Both are emitted; the operational distinction is: actual measures the compute cost, synthetic measures the delivered throughput.

**Unified emission:** the per-sequence report (`--- Performance Metrics ---` log block) is emitted identically for streaming (server) and batched (CLI) paths via `SeqStats::format_report()`. The QoS line (`📅`) is conditional on `qos_active` (only fires when `XINFER_QOS=1` and the controller participated). The prompt and decode lines always fire.

**`SeqStats` struct:** the single unified per-sequence statistics carrier. Fields: prompt partition (total, cached, actual, time, tps_actual, tps_synthetic), decode (tokens, time, tps), QoS controller (active, class, prefill_steps, shrunk, preempted, swapped, gain_start/end, itl_ms, slo_ms, output_len). The QoS fields are populated by the scheduler at sequence finish; the prompt/decode fields by the server/CLI at emission time. No feature-conditional dispatch beyond QoS itself — speculative-decoding stats are a later branch's concern.
