# Disaggregated Prefill (disag-pd)

disag-pd splits a serving cluster into a **decoder front-end (D)** and a pool
of **prefiller workers (P)**. When a request arrives, the front-end decides -
from one bounded probe round - which worker runs the prefill, ships any
cached prefix state the target lacks, and lets the target prefill **only the
delta**. The prefiller pools are the cluster's durable residence store: they
keep the prefilled prefixes (KV + GDN recurrent state) across requests, and
the dispatch routes to the longest-match, *ready*, *capable* worker.

## Topology

```
        +------------------ D (decoder front-end) ------------------+
client->| scheduler -> dispatch FSM -> PrefillerPool (peers xN)     |
        |   r_D (local residence)   probe round -> decide()         |
        +-------------------|---------------------------------------+
                            | PD channel (msgpack, 4-byte length-framed,
                            | in-order per peer): control msgs Probe/
                            | ProbeResp, Register, TransferPrefill,
                            | ShipPrefixState, PrefillNack,
                            | AvailableTokenResponse; the two bulk legs (the
                            | KV return + the ship package) as a segmented
                            | stream: StateStreamHeader + StateSegment*
        +-------------------v-------------+  +-------v---------------+
        | P1 (prefiller)                  |  | P2 (prefiller)        |
        |  master: scheduler + prefix     |  |  master: scheduler... |
        |          cache + GDN snapshot   |  |                       |
        |          store + probe bridge   |  |                       |
        |  runner: model, KV/GDN caches,  |  |  runner: ...          |
        |          Transfer + comm thread |  |                       |
        +---------------------------------+  +-----------------------+
```

Each master owns the scheduler, the prefix cache (residence) and the GDN
snapshot store; each runner owns the CUDA context, the KV/GDN pools and the
`Transfer` (the PD-channel endpoint). The P-side probe is answered by the
**master's scheduler** over a per-rank probe socket bridge; the D-side pool
runs the instant dispatch decision over the fresh answers.

## Dispatch rules (the FSM)

One bounded probe round (fresh answers only), then an instant decision:

1. **Pre-gates**: a request under 128 tokens never transfers; a tiny delta
   (`< 1024` new tokens over a cached prefix) is served from the D's own
   front-end cache (`served_local`).
2. **Residence-primary**: the candidate with the longest prefix match wins.
   On a tie between the D and a prefiller, the **prefiller** is preferred
   (it offloads the D's decode).
3. **Readiness**: a worker is *ready* when its in-flight work ETA
   (`remaining_tokens / prefill_tps`) fits under `XINFER_PD_READY_THRESHOLD_MS`
   and it has the headroom (free KV >= the delta, a free GDN slot for hybrid
   models). A busy holder is excluded; the **next-most-ready** worker takes
   the request.
4. **Ship source** (when the target's residence is shorter than the best
   holder's): the stuck holder's package first (east-west, relayed through
   the D, when its lead justifies the ship - `XINFER_PD_EW_GAIN`), else the
   D's own package (north-south), else no ship.
5. **D escape / queue**: if no worker is ready and the D's delta fits the
   local budget (`XINFER_PD_MAX_LOCAL_PREFILL_TOKENS`), the D prefills
   locally; otherwise the request queues with re-probes and falls back to a
   local prefill after `XINFER_PD_QUEUE_MAX_MS` (the bounded queue - TTFT is
   never infinite).

Reasons (closed vocabulary, logged + exported): `direct`, `next_most_ready`,
`next_most_ready_ship_ns`, `ship_delta_ns`, `ew_ship`, `served_local`,
`local_delta`, `local_escape`, `local_fallback`, `all_down`, `all_busy`,
`all_peers_busy`, `no_capable_peer`, `no_transfer_gate`, `ship_miss_degrade`,
`ew_miss`, `queued`.

## State packages (the awareness gate)

A target whose residence is shorter than the holder's receives the holder's
cached state as a package **before** the prefill request (in-order on the same
stream): the KV rows over `[delta_start, delta_end)` + the **wholesale** GDN
recurrent state at the boundary. The package is grafted onto the target's own
prefix chain (content-addressed, at the boundary depth) and the target's
prefill cursor is stamped to the boundary, so it prefills only the remainder.
A `needs_state` prefill is **held** by the target until its package is
absorbed (bounded by `XINFER_PD_STATE_GATE_MS`); on expiry the target NACKs
and the D re-dispatches (within `XINFER_PD_NACK_RETRIES`, then local).

## Bulk state framing (the segmented stream)

The two bulk legs - the P->D KV return (the `FinishedPrefillData` handle:
per-layer K/V rows + the TurboQuant buffers + the GDN range blobs) and the
D->P ship package (the `SwapState`: the KV delta + the wholesale GDN state) -
no longer travel as one monolithic msgpack frame. Each is emitted as a
**segmented stream**: a small `StateStreamHeader` descriptor frame followed by
N opaque `StateSegment` frames whose bytes reassemble, in order, into the exact
serialized payload (`src/transfer/stream.rs`).

- **Descriptor**: `stream_id` (the per-Communicator demux key), `seq_id` +
  `kind` (`SwapState` / `KvReturn`) for routing, `total_bytes` / `segment_bytes`
  / `n_segments` for the layout, the boundary (`delta_start` / `delta_end`) +
  `prefix_hash`, and a **`datapath`** enum.
- **`datapath`**: `TcpSegmented` today (the segments ride the PD control
  stream); the enum already carries `RDMA { rkey, vaddr, length }` so a future
  transport can deliver the bytes out-of-band and send only the header
  (`n_segments == 0`, the receiver pulls from the advertised buffer) with no
  wire-format break.
- **Segments**: `DEFAULT_SEGMENT_BYTES` (4 MiB), block-aligned so a completed
  segment maps to whole KV/GDN rows for rapid host->GPU clearing. Completion is
  byte-count driven (`received >= total_bytes`), independent of the per-segment
  `last` flag, so a truncated stream never falsely completes.
- **Compact extraction**: the bulk byte fields (`layer_data`, the TQ buffers,
  the GDN/swap blobs) are `RawBytes` (msgpack *bin* form), not `Vec<u8>` (which
  msgpack encodes as a u8 array at ~2x the wire size).
- **Receiver lifecycle**: the comm thread accumulates each stream in a
  pre-allocated `StreamReassembler`; on completion it deserializes and lands the
  package in the same per-peer maps (`shipped_state` / `finished_data`) the
  runners consume, then **removes** the accumulator (a late/duplicate segment
  cannot re-dispatch stale bytes). Partials are dropped on (re)connect.
- **Frame guard**: `MAX_FRAME_BYTES` (256 MiB) rejects a corrupt/malicious
  length prefix; legitimate bulk now streams in 4 MiB segments, far below it.

**Benefits**: the former hard 1 GB single-frame cap (which bailed multi-GB KV +
GDN returns with `Message size too large`) is gone. Host memory is bounded by
one pre-allocated reassembly buffer plus one segment; the sender streams
segments straight off the wire; and control frames (`Probe`, `Register`, NACK)
interleave between segments (the per-frame writer lock), so a bulk transfer
never head-of-line blocks the dispatch signals.

## Liveness

A worker is dispatch-eligible only when it is **connected**, **handshaked**
(the capability/shape `Register` exchange on every (re)connect) and it
**answered the current probe round**. A worker that stops answering is
excluded from the decision; when it reconnects and re-handshakes it is
re-admitted. Prefillers **auto-release** their working set on ship (the
prefix residence + GDN snapshot survive via refcount + LRU eviction), so the
probe's capacity accounting stays honest and an idle worker is never reported
phantom-busy.

## Memory model

- **Prefiller pools** = the durable residence store: completed prefills are
  inserted into the prefix cache (refcount-protected) and the GDN snapshot
  store; LRU eviction reclaims capacity under pressure and re-triggers
  residence re-ranking.
- **The D's cache** = the pressure-prone escape hatch (full conversations +
  decode load); it serves the `served_local`/`local_*` rows.
- **Working sets** (in-flight prefill blocks + GDN slots) recycle on
  auto-release, keeping `free_kv`/`free_gdn`/`remaining` truthful.

## Usage

**Prefiller worker:**

```bash
xinfer --log --pd-server --server 0.0.0.0:7000 \
       --pd-url tcp://0.0.0.0:7710 --d 0 --m <MODEL> \
       --kvcache-dtype fp8 --kv-fraction 0.2
```

**Decoder front-end (multi-prefiller):**

```bash
xinfer --log --server --port 7652 --pd-client \
       --prefiller tcp://P1:7710 --prefiller tcp://P2:7711 \
       --d 0 --m <MODEL> --kvcache-dtype fp8 --kv-fraction 0.2
```

`--prefiller` is repeatable (one peer per endpoint); `--pd-url` is the
single-peer (1:1) form. TCP for inter-host, `file://`/absent for local IPC.

**Environment knobs** (all `OnceLock`-latched at boot):

| env | default | meaning |
|---|---|---|
| `XINFER_PD_DEBUG` | off | the `[disag-pd]` trace (dispatch lines, shipstate, probe receipts, absorb) |
| `XINFER_PD_MAX_LOCAL_PREFILL_TOKENS` | 4096 | the D's local-prefill budget (delta-only ship gate) |
| `XINFER_PD_READY_THRESHOLD_MS` | 5000 | the ETA ceiling for a ready worker |
| `XINFER_PD_DISPATCH_PROBE_MS` | 150 | the per-decision probe wait (the lock hold bound) |
| `XINFER_PD_PROBE_TIMEOUT_MS` | 500 | the liveness probe budget |
| `XINFER_PD_STATE_GATE_MS` | 2000 | the target's hold window for the state package |
| `XINFER_PD_EW_GAIN` | 2.0 | the holder lead required for an east-west ship |
| `XINFER_PD_SHIP_WAIT_MS` | 500 | the bound on the relay package wait |
| `XINFER_PD_QUEUE_MAX_MS` | 30000 | the bounded queue age -> local fallback |
| `XINFER_PD_NACK_RETRIES` | 3 | the re-dispatch cap after a gate NACK |
| `XINFER_PD_SHIP_THRESHOLD` | 0 | the 1:1 legacy ship gate |

**Multi-turn residency** (the intended workload): a conversation with a long
shared preamble makes the residence real - turn 1 lands on a prefiller, the
KV+GDN return seeds the D's cache, and later turns are served locally
(`served_local`) or dispatched to the holder for the delta (`direct` /
`ship_delta_ns`). A 2P+1D compose reference lives in
`docker-compose.pd-dual.yml`.

**Observability:** the per-seq PD report line (`[Seq N] <-> PD: prefiller=...
reason=... dispatch/prefill/transfer/kv/gdn`), the `/metrics` `xinfer_pd_*`
gauges (served mode, route reason, the timing + byte accounting), and the
`[disag-pd]` debug traces under `XINFER_PD_DEBUG=1`.

## Compressed compose reference (2P + 1D, one host)

The qualification topology: two prefillers with **unbalanced KV pools** (so the
headroom gate is observable) + one decoder front-end. TCP transport (the
file-socket does not cross containers); `--kv-fraction` sizes each pool.

```yaml
services:
  xinfer-pd-p1:                       # large pool (the KV-capable target)
    image: ${XINFER_IMAGE}
    network_mode: host
    command: >-
      xinfer --log --pd-server --server 0.0.0.0:7000
      --pd-url tcp://0.0.0.0:7710 --d 0 --m ${MODEL}
      --kvcache-dtype fp8 --cpu-mem-fold 0 --kv-fraction 0.3
    environment: [RUST_LOG=info, XINFER_PD_DEBUG=1, HF_TOKEN=${HF_TOKEN}]
    deploy: {resources: {reservations: {devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]}}}
  xinfer-pd-p2:                       # small pool (excluded by KV headroom)
    image: ${XINFER_IMAGE}
    network_mode: host
    command: >-
      xinfer --log --pd-server --server 0.0.0.0:7001
      --pd-url tcp://0.0.0.0:7711 --d 0 --m ${MODEL}
      --kvcache-dtype fp8 --cpu-mem-fold 0 --kv-fraction 0.05
    environment: [RUST_LOG=info, XINFER_PD_DEBUG=1, HF_TOKEN=${HF_TOKEN}]
    deploy: {resources: {reservations: {devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]}}}
  xinfer-pd-d:                        # decoder front-end (the dispatch FSM)
    image: ${XINFER_IMAGE}
    network_mode: host
    command: >-
      xinfer --log --server --port 7652 --pd-client
      --prefiller tcp://127.0.0.1:7710 --prefiller tcp://127.0.0.1:7711
      --d 0 --m ${MODEL} --kvcache-dtype fp8 --cpu-mem-fold 0 --kv-fraction 0.2
    environment:
      - RUST_LOG=info
      - XINFER_PD_DEBUG=1
      - XINFER_QOS=1
      - XINFER_PD_READY_THRESHOLD_MS=1000
      - XINFER_PD_DISPATCH_PROBE_MS=150
      - XINFER_PD_STATE_GATE_MS=2000
      - XINFER_PD_EW_GAIN=2.0
      - XINFER_PD_SHIP_WAIT_MS=1000
      - XINFER_PD_QUEUE_MAX_MS=30000
      - XINFER_PD_NACK_RETRIES=3
      - XINFER_PD_MAX_LOCAL_PREFILL_TOKENS=4096
    depends_on: [xinfer-pd-p1, xinfer-pd-p2]
```

## Test matrix (the dispatch permutations)

Each row is an invariant of the dispatch FSM. "Trigger" is how the QA forces
the state; "Observable" is the D-side reason (and the P-side trace where the
state package is involved). The race/topology-dependent rows are additionally
pinned by the `decide()` unit table in `src/transfer/mod.rs`.

| # | Invariant (dispatch row) | Trigger | Observable |
|---|---|---|---|
| 1 | `no_transfer_gate` | a <128-token request | served on D, no prefiller transfer |
| 2 | `served_local` | tiny delta (<1024) over a cached prefix | `local (served_local)`, D front-end cache |
| 3 | `local_delta` | D holds the strict-best residence, delta in budget | `local (local_delta)` |
| 4 | `direct` | the longest-match holder, idle | `reason=direct` to the holder |
| 5 | `next_most_ready` | holder busy (ETA > threshold), a peer ready | routes to the available peer |
| 6 | `next_most_ready_ship_ns` | holder busy, D ships its state to the ready peer | ship + `P shipstate absorb` on the target |
| 7 | `ship_delta_ns` | D holds max residence, delta over budget | `reason=ship_delta_ns` + target absorb |
| 8 | `ew_ship` | stuck holder's lead >= gain over the target | east-west relay (holder -> D -> target) + absorb |
| 9 | `local_escape` | holder busy, no ready peer, D delta fits | `local (local_escape)` |
| 10 | `all_busy` / `all_peers_busy` | holder busy, no fallback, D over budget | `queued (...)` |
| 11 | `no_capable_peer` | D max, delta over budget, no capable peer | `queued (no_capable_peer)` |
| 12 | `all_down` | every prefiller stopped | `local (all_down)` |
| 13 | `local_fallback` | bounded queue age exceeded | `queue age exceeded ... local fallback` |
| 14 | KV-headroom gate | oversized prompt vs a small pool | routes to the large-pool prefiller |
| 15 | residence pinning | N transfer-band turns, one conversation | the same holder every turn |
| 16 | round-robin spread | fresh zero-residence prompts | traffic balances across the pool |
| 17 | rejoin handshake | prefiller restart | `PD handshake: peer registered`, re-admitted |
| 18 | awareness gate | `needs_state` prefill held for its package | hold -> absorb -> delta prefill (or NACK) |

## QA harness

`tests/test_pd_dispatch.py` (unittest, opt-in via `XINFER_PD_TEST_*`, matching
the repo's `test_lora_serving.py` conventions) drives the matrix above against
a live 2P+1D cluster. Run it with the compose up:

```bash
XINFER_PD_TEST_URL=http://127.0.0.1:7652 \
XINFER_PD_TEST_MODEL=AxionML/Qwen3.5-0.8B-NVFP4 \
XINFER_PD_TEST_D_LOG=xinfer-pd-d \
XINFER_PD_TEST_P1=xinfer-pd-p1 XINFER_PD_TEST_P2=xinfer-pd-p2 \
XINFER_PD_TEST_P1_PORT=7710 XINFER_PD_TEST_P2_PORT=7711 \
python3 -m unittest tests.test_pd_dispatch -v
```

The suite skips unless the env is set (so it is inert in CI without a cluster).
The procedural dev variants (`.pd_dispatch_qa2.py`, `.pd_fsm_qa.py`) print a
per-row PASS/FAIL table with the raw D/P log evidence; the unittest version is
the retained, regression-gated form.