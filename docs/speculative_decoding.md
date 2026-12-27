# Speculative Decoding (MTP & DFlash2)

xInfer speeds up autoregressive decode with **speculative decoding**: a small set of candidate tokens is proposed each step, then verified by the target model in a single batched forward pass. Accepted drafts advance the sequence without extra per-token decode rounds.

Two modes are supported:

| Mode | When to use | CLI |
|------|-------------|-----|
| **Built-in MTP** | Target model ships MTP prediction heads (e.g. Qwen3.5 / Qwen3.6 with MTP weights) | `--num-speculative-tokens N` |
| **DFlash2** | External DFlash2 draft model (separate safetensors checkpoint) | `--draft-model <id_or_path>` |

**Rule:** If `--draft-model` is set, xInfer uses **DFlash2** (DFlash1 checkpoints are not supported). Otherwise, `--num-speculative-tokens` enables **built-in MTP** when the target model has MTP layers.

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
- Model types with MTP support today: **Qwen3.5**, **Qwen3.5 MoE**, **Qwen3-VL** (Qwen3.5 text backbone).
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

`--draft-model` accepts either:

- A **HuggingFace model id** (downloads `config.json` + safetensors), or
- A **local directory** containing `config.json` and `model.safetensors` (or sharded index).

`--num-speculative-tokens` is the number of draft tokens proposed per step (excluding the anchor). If omitted, xInfer uses the draft model config (`block_size - 1`).

Draft weights must be **safetensors** (GGUF draft models are not supported). The checkpoint must be **DFlash2** (`architectures` contains `DFlash2` or `dflash_config.selector_top_k` is set).

For a single Qwen4 request, the previous target token anchors the next block. The target samples each verification row using the request's sampling settings. Only matching drafts and the first target continuation are emitted. Requests with grammar constraints or active repetition penalties fall back to ordinary decode. On CUDA, graph replay covers drafting and verification. The causal Qwen4 draft graph proposes the configured maximum and uses cumulative draft confidence to choose a shorter verification block when possible. With the default seven proposals, the target verifies two, four, or seven proposals plus the anchor.

### Requirements

- Target: **Qwen3.5**, **Qwen3.5 MoE**, **Qwen3-VL**, **Qwen3.8** (dense), or **Qwen4**.
- Draft: matching-family **DFlash2** checkpoint.
- Recommended build: `cuda,nccl,flashinfer,cutlass` (CUDA graphs optional; disable with `--disable-cuda-graph` for debugging).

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
| `--num-speculative-tokens N` | Draft tokens per decode step. Enables **MTP** when the target has MTP heads and `--draft-model` is unset. With `--draft-model`, sets DFlash2 draft width (optional; defaults from draft config). |
| `--draft-model <id_or_path>` | External **DFlash2** draft model. Enables DFlash2 and disables built-in MTP. |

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
