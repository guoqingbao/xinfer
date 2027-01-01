# Expert and feed-forward weight offload

On Apple silicon, use a [local SSD](#metal-gguf-disk-cache) for large GGUF models.
On NVIDIA GPUs, use [host RAM](#cuda-host-offload) for MoE and dense GGUF models that exceed VRAM.
Both options are off by default.

## Metal GGUF disk cache

Set `XINFER_METAL_DISK_CACHE_MB` to the memory budget in MiB for routed experts
in MoE models or feed-forward weights in supported dense models. Keep the GGUF
files on a local SSD and leave them unchanged while xInfer runs.

Start with one sequence and a short context. The budget covers only part of the
model. Leave room for the remaining weights, KV cache, optional draft and vision
models, macOS and other apps.

### Qwen4

On a 16 GiB Mac, start with a 4 GiB expert budget.

```bash
XINFER_METAL_DISK_CACHE_MB=4096 xinfer \
    --m unsloth/Qwen4-35B-A3B-GGUF --f UD-IQ1_M \
    --mmproj none --max-model-len 4096 --max-num-seqs 1 --agent
```

The [ISTA-DASLab release](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
requires a separate n-gram table. The IQ2_S model and Q8_0 table together need
about 35 GB of disk space.

```bash
XINFER_METAL_DISK_CACHE_MB=4096 XINFER_KV_BLOCK_MULTIPLIER=1 xinfer \
    --m ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
    --f Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
    --ngram Qwen4-35B-A3B-ngram-Q8_0.gguf \
    --mmproj none --max-model-len 4096 --max-num-seqs 1 --prefill-chunk-size 256 --agent
```

Omit `--ngram` to choose a table interactively. For local models, you can leave
the table in the `ngram/` subdirectory.

### Qwen4 n-gram reuse

Disk mode defaults to `XINFER_QWEN4_PLE_STORAGE=mmap`. Keep this setting on
memory-constrained Macs. Choose `ram` only if the entire table fits in memory.

For mapped tables, `--ngram-cache-mib` sets a separate cache budget per table
(default 32 MiB). Repeated text can benefit from this cache across requests.
Set it to `0` to disable reuse. This setting is independent of prefix caching.

### Muse Glimmer

Dense models such as Muse Glimmer read offloaded weights for every generated
token. A larger memory budget can improve decode speed.

```bash
XINFER_METAL_DISK_CACHE_MB=2048 XINFER_KV_BLOCK_MULTIPLIER=1 xinfer \
    --m ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
    --f Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf \
    --mmproj none --max-model-len 4096 --max-num-seqs 1 --prefill-chunk-size 256 --agent
```

Test the model alone first. If memory permits, add
`--draft-model dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --num-speculative-tokens 3`.
Omit `--f` to choose the model and optional draft interactively.
See [speculative decoding](speculative_decoding.md) for draft options.

### Tuning memory and speed

- **Memory pressure** — Lower the weight budget or shorten the context.
  With one sequence, `XINFER_KV_BLOCK_MULTIPLIER=1` limits the KV pool to one context.
- **Startup fails with a small budget** — Increase the budget for MoE models.
  Only supported dense models can use a zero budget.
- **Long prompts** — Try `--prefill-chunk-size 512` or `256` to reduce peak
  memory during prefill. Smaller chunks can increase disk reads.
- **Spare RAM** — Try `XINFER_METAL_DISK_IO=mmap` to let macOS cache repeated
  reads. Use the default `pread` when memory is tight.

## CUDA host offload

### Dense GGUF

On a single GPU, set `XINFER_CUDA_FFN_CACHE_MB` for dense GGUF models with separate, quantized gate, up and down projections. The value is the budget in MiB for resident feed-forward layers. The remaining layers stay in pinned CPU memory and transfer to shared GPU buffers on each forward pass. For example, `XINFER_CUDA_FFN_CACHE_MB=4096` leaves up to 4 GiB of feed-forward weights on the GPU. Allow additional space for the rest of the model, staging buffers and KV cache. Larger budgets reduce PCIe traffic.

The [Agent model library](agent.md#switching-with-offload) estimates the budgets and applies the selected setting only to the new worker.

### Routed experts

Use a CUDA build and enough host RAM for all routed experts. The GPU still
needs room for the rest of the model and the KV cache. Start with `auto` to
size the expert cache according to available VRAM.

```bash
XINFER_MOE_OFFLOAD=auto xinfer \
    --m Qwen/Qwen3.5-35B-A3B-FP8 --d 0 --max-model-len 8192 --ui-server
```

For tensor parallelism, build with NCCL and pass multiple devices, for example
`--d 0,1`. The setting applies to each GPU. Each rank needs local access to the
model files.

### Expert cache options

| Variable | When to use it |
|---|---|
| `XINFER_MOE_OFFLOAD=auto` | Let xInfer choose how many experts to keep on the GPU. |
| `XINFER_MOE_OFFLOAD=0.2` | Target 20% of each layer’s experts on the GPU. Choose a fraction greater than 0 and less than 1. Unset the variable to disable offload. |
| `XINFER_MOE_OFFLOAD_RESERVE_GB` | In auto mode, reserve VRAM for KV and temporary buffers. Increase the default of 2.5 GiB for longer contexts. |
| `XINFER_MOE_OFFLOAD_PROFILE=1` | Log detailed timings for diagnostics. Profiling disables CUDA graphs and affects performance. |

Keeping more experts on the GPU usually improves decode speed. For longer
contexts, consider `--kvcache-dtype fp8`, `turbo4` or `turbo3` on supported models.

### Supported MoE formats

- Single-GPU and tensor-parallel MoE inference with BF16, FP16, block FP8,
  MXFP4, ModelOpt NVFP4, ISQ, GGUF and WNA16 (GPTQ, AWQ or compressed-tensors).
- GGUF requires supported quantization formats and separate gate and up weights.
  NVFP4 offload is unavailable on SM100 and later.
- DeepSeek V4.1 Flash uses its own [automatic offloading and VRAM budget](deepseek41.md#memory-budgets).

Design based on [FreeToken](https://github.com/FlashML-org/FreeToken) (Apache-2.0).

## Benchmarks

Compare offload settings with [the benchmark script](../bench/bench_moe_offload.py).
In `--rates`, `0` runs the baseline without offload.

```bash
python3 bench/bench_moe_offload.py --bin xinfer \
    --model /models/Qwen3.6-35B-A3B-NVFP4 --rates 0,0.1,0.2,0.35,auto --out bench/qwen36
```

The script saves Markdown and JSON results. Add `--prompt-tokens N` for a
long-context retrieval test.

The results below used an RTX 3060 12 GB, PCIe 3.0 x16, Xeon E5-2650 v4,
64 GB DDR4-2400 and Windows 11. Each run generated 200 tokens with
`--max-model-len 8192`. These models required offload on this machine.
Run-to-run variation was about ±10%.

**Qwen3.6-35B-A3B NVFP4** (23.4 GB of weights)

| GPU experts | KV dtype | KV tokens | TTFT | Decode tok/s | Inter-token p50 / p99 ms |
|---|---|---|---|---|---|
| none | — | does not run | | | |
| 10% | bf16 | 192k | 2.1 s | 21.5 | 46 / 70 |
| 20% | bf16 | 134k | 2.0 s | 26.4 | 38 / 51 |
| 35% | bf16 | 46k | 0.8 s | 28.6 | 35 / 44 |
| auto (31%) | bf16 | 58k | 1.3 s | 26.9 | 37 / 49 |
| 20% | turbo4 | 520k | 2.1 s | 23.3 | 41 / 68 |
| 35% | turbo3 | 201k | 1.0 s | 26.8 | 37 / 45 |

At 20%, the model processed an 11.5k-token prompt at 333 tokens/s and found
the requested information. Greedy output matched across all tested fractions.

**Gemma-4-26B-A4B NVFP4** (18.8 GB) reached 16.7 tokens/s at 10% and
19.8 tokens/s at 15% with `turbo4`. With `fp8` at 10%, it reached 18.9 tokens/s.

**GLM-4.7-Flash NVFP4** (20.5 GB) reached 10.8 tokens/s at 10% and
11.2 tokens/s at 20% with CUDA graphs disabled.

**Qwen1.5-MoE-A2.7B-Chat BF16** (28.6 GB) used `auto` with
`XINFER_MOE_OFFLOAD_RESERVE_GB=1.5`.

| Experts | KV dtype | GPU experts | KV tokens | TTFT | Decode tok/s | Inter-token p50 / p99 ms |
|---|---|---|---|---|---|---|
| bf16 | fp8 | auto (~15%) | 8.4k | 2.5 s | 7.9 | 131 / 168 |
| bf16 | turbo4 | auto (~15%) | 12.5k | 2.4 s | 8.1 | 126 / 158 |
| ISQ `q8_0` | fp8 | auto (40%) | 14.8k | 1.9 s | 18.0 | 55 / 86 |
| ISQ `q8_0` | turbo4 | auto (40%) | 27.1k | 1.9 s | 20.5 | 49 / 74 |

On this model, `--isq q8_0` improved decode speed by about 2.5×.
Four-bit ISQ is unavailable for this checkpoint.
