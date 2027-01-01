# Speculative decoding with MTP, DSpark-3 and DFlash2

At each step a drafter proposes candidate tokens and the target model verifies them. The scheduler commits the accepted prefix and a target continuation. Speed depends on how many proposals are accepted and how much time verification saves.

| Mode | When to use | CLI |
|------|-------------|-----|
| **DSpark-3** | [DeepSeek V4.1 Flash](deepseek41.md#dspark-3) with original draft weights or a matching DSpark GGUF | `--num-speculative-tokens 5`, optionally `--draft-model <path>` |
| **Built-in MTP** | Target model ships MTP prediction heads (e.g. Qwen3.5 / Qwen3.6 with MTP weights) | `--num-speculative-tokens N` |
| **DFlash2** | External DFlash2 draft model (safetensors or GGUF) | `--draft-model <id_or_path>` |

For DeepSeek V4.1, use one GPU or [multiple CUDA GPUs with NCCL](deepseek41.md#dspark-3) (for example, `--d 0,1,2,3`) and greedy sampling (`--temperature 0`). The official model includes DSpark-3. For the [1214 GGUF repository](deepseek41.md#gguf-setup), choose DSpark in the draft model menu or [set `--ngram` and `--draft-model` manually](deepseek41.md#choose-files-manually) using repository filenames or local paths. See [DSpark-3 examples and limits](deepseek41.md#dspark-3).

For other supported targets, `--draft-model` selects DFlash2. DFlash1 checkpoints are unsupported. With no external drafter, `--num-speculative-tokens` selects the target's built-in MTP heads.

---

## Built-in MTP

MTP (Multi-Token Prediction) uses lightweight heads bundled in the target checkpoint. Each decode step:

1. Target model produces one **anchor** token and a hidden state.
2. MTP head drafts `N` tokens autoregressively (no extra KV growth).
3. Target model verifies `[anchor, draft₀, …, draftₙ₋₁]` in one forward pass.
4. Matching prefix is accepted; GDN/Mamba state is rolled back on partial rejection (Qwen3.5 hybrid models).

### CLI

```bash
# Qwen3.5 35B with 3 speculative tokens per step
xinfer --m Qwen/Qwen3.5-35B-A3B --d 0,1 \
  --num-speculative-tokens 3 --ui-server
```

Typical values: **3–7** draft tokens. Higher values increase acceptance variance and KV verify width.

### Requirements

- Target weights must include MTP layers (`mtp.*` or GGUF `nextn.*` tensors).
- Built-in MTP works with **Qwen3.5**, **Qwen3.5 MoE**, **Qwen3-VL** with a Qwen3.5 text backbone, and **Qwen4** safetensors with an MTP head.
- Recommended build: `./build.sh --release --features cuda,nccl,flashinfer,cutlass`

---

## DFlash2

[DFlash2](https://github.com/z-lab/dflash) uses a **separate draft model** that consumes projected intermediate hidden states from selected target layers. Draft tokens are chosen with a top-k candidate lattice (`selector_top_k` in the draft config).

### CLI

```bash
# Qwen4 FP8 with a matching local DFlash2 checkpoint (seven proposals)
xinfer --m /data/Qwen4-35B-A3B-FP8 --d 0 \
  --draft-model /data/Qwen4-35B-A3B-Dflash2 --ui-server

# Qwen3.8 target + DFlash2 draft (HuggingFace id or local path)
xinfer --m Qwen/Qwen3.8-... --d 0,1 \
  --draft-model <your-dflash2-draft-repo-or-path> \
  --num-speculative-tokens 7 --ui-server
```

`--draft-model` accepts a Hugging Face model ID, a local safetensors directory with `config.json`, or a local DFlash2 GGUF file. Use an assistant trained for the exact target model. Muse Glimmer and Qwen4 use different assistants.

`--num-speculative-tokens` is the number of draft tokens proposed per step (excluding the anchor). If omitted, xInfer uses the draft model config (`block_size - 1`).

A safetensors assistant must identify itself through `architectures` or `dflash_config.selector_top_k`. GGUF assistants use the `dflash` metadata namespace. GGUF target layer IDs count the embedding as hidden state zero. The loader converts these to zero-based decoder layer indices once.

For a single request on Metal, or a single Qwen4 or Muse Glimmer request on CUDA, the previous target token anchors the next block. The target samples each verification row using the request's sampling settings. Only matching drafts and the first target continuation are emitted. Requests with grammar constraints or active frequency or presence penalties fall back to ordinary decode.

On CUDA, xInfer replays a verification graph when it has captured the requested block width. Otherwise, it runs the target directly. The causal Qwen4 draft graph proposes the configured maximum and uses cumulative draft confidence to choose a shorter verification block when possible. With the default seven proposals, the target verifies two, four, or seven proposals plus the anchor.

### Muse Glimmer on CUDA

The Muse assistant uses noncausal attention across its trained 16-position block. A smaller proposal limit reduces how many rows the target verifies. The assistant still sees all mask positions. It takes raw token embeddings and scores candidates before the target logit multiplier and soft cap. Verification uses the target's normal output processing.

The optional `XINFER_GGUF_VERIFY_TILES=1` setting packs a second copy of eligible dense IQ3_S, IQ3_XXS, IQ2_S and Q4_K weights for small batches on SM80 and later. It trades VRAM for faster multi-row verification. The original matrices remain available for prefill and single-row decode. Leave the variable unset on memory-constrained devices.

#### CUDA settings and throughput

Pair Muse Glimmer 1.5 30B UD-IQ3_XXS with its [Q4_K DFlash2 draft](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394). Set `--num-speculative-tokens` to `4` or `15`.

```bash
XINFER_GGUF_VERIFY_TILES=1 xinfer --m /data/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  --draft-model ~/.cache/xinfer/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --num-speculative-tokens 15 --dtype f16 --max-num-seqs 1 \
  --max-model-len 16384 --prefill-chunk-size 4096 --disable-prefix-cache \
  --server 127.0.0.1:8000
```

xInfer and [Strata](https://github.com/Niko1221/Strata/tree/60ae5d102c20aa51bde0eeb77ab4cb21d935973b) ran the [same workload](../bench/bench_muse.py) on one Hopper 80G with FP16 KV, greedy sampling and FP8 prefill disabled. Rates are in tokens/s.

| Draft tokens | Input tokens | xInfer prefill | Strata prefill | xInfer decode | Strata decode |
|---:|---:|---:|---:|---:|---:|
| 4 | 1,024 | **5,094.5 (+29.2%)** | 3,944.0 | **156.99 (+16.0%)** | 135.32 |
| 4 | 4,096 | **5,859.8 (+6.7%)** | 5,489.4 | **157.86 (+16.8%)** | 135.16 |
| 4 | 8,192 | **5,634.1 (+4.5%)** | 5,393.3 | **159.38 (+32.2%)** | 120.57 |
| 4 | 15,872 | **5,482.6 (+5.5%)** | 5,195.1 | **163.22 (+22.5%)** | 133.21 |
| 15 | 1,024 | **5,094.5 (+29.1%)** | 3,946.3 | **210.08 (+1.2%)** | 207.67 |
| 15 | 4,096 | **5,801.7 (+8.0%)** | 5,370.1 | **217.39 (+5.0%)** | 206.99 |
| 15 | 8,192 | **5,622.5 (+4.6%)** | 5,372.7 | **173.03 (+18.9%)** | 145.49 |
| 15 | 15,872 | **5,486.4 (+6.1%)** | 5,169.7 | **210.16 (+1.8%)** | 206.49 |

### Apple Silicon

Metal runs verification directly at the configured width. The drafter reuses per-layer key and value projections from committed target rows. It applies rotary positions after trimming the sliding context window. Use a matching DFlash2 assistant and a target that fits in unified memory alongside the draft and both models' working buffers.

```bash
xinfer --m /path/to/target \
  --draft-model /path/to/matching-dflash2 --temperature 0 \
  --prompts "What is the capital of France?" --max-tokens 32
```

The standard `metal` build uses attention.rs for supported Q3_K, Q4_K and Q6_K prompt and verification projections, eight-row BF16 projections, and single-sequence convolution updates. Other shapes fall back to Candle. The `metal-kernels` feature remains available as an alias.

```bash
cargo build --release --features metal
```

On Metal, single-sequence prefill projects only the target rows inside the draft context window. The attention.rs kernels include tiled GGUF prompt projections and a recurrent scan for 128-wide Gated DeltaNet heads. Long causal chunks and verification blocks can use matrix attention directly on the paged F16 or BF16 cache for 256-wide heads. Set `XINFER_METAL_TILED_PREFILL=0` to compare with the vector path. The two kernels use different reduction orders, which can change greedy output near a tie.

Each completed sequence that used DFlash2 logs one `DFlash2 Stats` line with its acceptance rate, accepted and proposed counts, and number of verification steps. The anchor does not count as a proposal. Leave profiling off for benchmarks. For single-request diagnostics, `XINFER_DFLASH_PROFILE=1` adds average draft and verification timings to the summary. Use `XINFER_DFLASH_PROFILE=trace` for synchronized per-step `DF_PROFILE` lines. The `graph` field tracks whole-verification CUDA graph replay and stays false on Metal.

Metal checks the cost per emitted token during single-request decoding. After four verification steps averaging fewer than four emitted tokens per step, it measures two ordinary tokens at the current context length. If the second token is faster than the speculative average, the rest of that sequence uses ordinary decoding. The summary includes `fallback=ordinary` and counts only proposals actually verified. Set `XINFER_DFLASH_ADAPTIVE=0` to measure uninterrupted speculation.

### Metal startup and graph replay

Metal runners perform a short greedy prefill before reporting readiness. When the context has space, a decoding runner warms ordinary decode and, if enabled, one DFlash2 draft and verification step. Warmup releases the temporary sequence and synchronizes the device. It contributes no proposals to acceptance statistics. Startup takes longer while the GPU prepares the kernels.

The `metal-graph` feature adds graph replay in attention.rs.

```bash
cargo build --release --features metal-graph
```

The runner captures eligible MLPs during the decode part of warmup. A matching shape can replay afterward. Other shapes, attention, recurrent updates and sampling use the regular forward path. The startup log counts captured MLPs. Set `XINFER_METAL_GRAPH=0` before starting the same binary to measure the eager path with identical warmup and kernels.

The Metal graph covers the packed gate and up projections, SiLU multiplication and down projection. Compatible dense residual layers use Q3_K, Q4_K or Q6_K GGUF weights and one to eight rows. The BF16 drafter uses eight rows. Qwen4 target hyper-connections and routed experts run eagerly on Metal. RMS normalization or draft convolution writes directly into the graph input. The residual addition or second convolution consumes the graph output. Candle owns the indirect command buffer and resource lifetimes, attention.rs owns the kernels and their bindings, and xInfer selects layers and manages request state. CUDA continues to replay whole decode and verification graphs where available.

Replay reduces CPU encoding work. When GPU work dominates, a faster submission can have little effect on tokens per second. To measure both submission and completion time on an idle GPU, check out the pinned attention.rs revision in `../attention.rs` and run the isolated MLP benchmark from the xInfer root.

```bash
CANDLE_METAL_COMPUTE_PER_BUFFER=4096 cargo test \
  --manifest-path ../attention.rs/Cargo.toml --release --features metal-graph,metal-flash \
  --lib bench_graph_submission -- --ignored --nocapture
```

### Measure DFlash2 speedup

Run the same prompts on two sequential, warmed servers. The benchmark disables profiling and prefix caching, reports server decode tokens/s and full request seconds, and compares the returned text. Use local target and draft paths and stop competing GPU workloads first.

```bash
python3 bench/bench_dflash.py --model "$MODEL" --draft-model "$DRAFT" \
  --tasks python rust --repeats 2 --min-tps 40
```

For a long prompt, save the exact request text in a local file. The benchmark prints the input length, prefill time, time to first text and whether the request fell back. The server currently halves the requested chunk size on Metal, so 4096 gives 2048 rows per chunk. On a memory-constrained Mac with one active request, a KV multiplier of one limits the cache to one configured context.

```bash
XINFER_KV_BLOCK_MULTIPLIER=1 python3 bench/bench_dflash.py \
  --model "$MODEL" --draft-model "$DRAFT" --prompt-file prompt.txt \
  --max-model-len 36864 --prefill-chunk-size 4096 --tokens 96 --repeats 1
```

With a graph build, add `--compare-metal-graph` to measure all four combinations. The benchmark disables adaptive fallback for this comparison, checks capture counts at startup and fails if switching graph mode changes text or acceptance for a given decoding method.

The optional threshold checks both speedup and minimum decode throughput for every selected task. Omit `--tasks` to include prose. Low draft acceptance can make speculation slower. Check the identical response count separately, since greedy decoding may differ between batched verification and single-token decoding.

### Requirements

- Target: **Qwen3.5**, **Qwen3.5 MoE**, **Qwen3-VL**, **Qwen3.8** (dense), **Qwen4**, or **Muse Glimmer**.
- Draft: matching-family **DFlash2** checkpoint.
- Build with `metal` on Apple Silicon or `cuda,nccl,flashinfer,cutlass` on NVIDIA GPUs. Use `--disable-cuda-graph` to debug direct verification on CUDA.

---

## Python API

```python
from xinfer import Engine, EngineConfig

# Built-in MTP
cfg = EngineConfig(
    model_id="Qwen/Qwen3.5-35B-A3B",
    num_speculative_tokens=3,
)

# DFlash2 (draft_model enables DFlash2 instead of MTP)
cfg = EngineConfig(
    model_id="Qwen/Qwen3.8-...",
    draft_model="<dflash2-draft-id-or-path>",
    num_speculative_tokens=7,
)

engine = Engine(cfg, "bf16")
```

---

## Flags reference

| Flag | Description |
|------|-------------|
| `--num-speculative-tokens N` | Maximum number of proposals, 1–5 for DSpark-3. Enables **MTP** when the target has MTP heads and `--draft-model` is unset. With `--draft-model`, the default is five for DSpark-3 or the configured draft width for DFlash2. |
| `--draft-model <id_or_path>` | Local DSpark-3 source for DeepSeek V4.1 or an external DFlash2 model for other supported targets. |

**Removed:** `--mtp` (use `--num-speculative-tokens`), `--draft-model-id` / `--draft-model-path` (use `--draft-model`).

---

## Tips & limitations

- **Throughput:** Speedup depends on draft acceptance rate and model size. Monitor logs for `MTP Stats` / `DFlash2 Stats` acceptance summaries.
- **Memory:** Verify passes append up to `N+1` tokens per step; ensure KV budget via `--kv-fraction` and `--max-num-seqs`.
- **Hybrid models** restore the saved state for the accepted prefix when the target rejects a proposal. For Qwen4 this includes GDN, PLE and sparse attention state.
- **Batching** affects when the server uses DFlash2. The scheduler uses speculative decoding for a single active decode row and ordinary decoding when it batches multiple rows.
- **PD disaggregation:** Do not combine speculative decode with PD client/server modes on hybrid Mamba models.

---

## Quick test

```bash
# 1. Health check
curl -s http://localhost:8000/v1/models

# 2. Short completion (MTP or DFlash2 server)
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.5-35B-A3B","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

See also [test_model.md](./test_model.md) for full model validation workflows.
