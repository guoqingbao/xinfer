# Expert and feed-forward weight offload

## Metal GGUF disk cache

On Apple silicon, set `XINFER_METAL_DISK_CACHE_MB` to the **MiB of packed
feed-forward weights** to keep resident. Omit the variable for the normal
resident path. Use a local SSD and keep the original GGUF files available
and unchanged while the server runs. The loader reads their tensor ranges
directly, including across shards.

By default, `XINFER_METAL_DISK_IO=pread` uses parallel positional reads and
disables macOS file caching on the source shards to limit duplicate storage.
Set `XINFER_METAL_DISK_IO=mmap` to let macOS cache file pages. This can speed
up repeated reads when the working set fits in spare RAM. The OS may evict
those pages under memory pressure. Both modes use the same Metal slots.

On Apple silicon, xInfer automatically uses up to eight CPU workers for
single-token decode on large, disk-backed dense SiLU layers. This avoids
copying an entire layer into Metal buffers for one vector. The CPU reads
packed rows directly and returns the output vector to Metal. No additional
flag is needed.

The current threshold is 64 MiB of packed weights per layer and at least
four available CPU threads. Gate, up and down must all use supported formats
(`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K` or `Q3_K`).
The startup log reports eligible layers and worker count. Prefill, batches,
resident layers, routed experts, clipped activations and layers with active
LoRA adapters continue to use Metal.

The shared GGUF loader detects routed expert tensors and dense gate, up
and down projections by their tensor names and shapes. Models that use
`FusedMoeGGUF` or the standard three-projection `MLP` on a single Metal
device share the cache automatically once you set the budget. Models with
custom layer implementations or different weight layouts need an adapter.
When a model has routed experts, the budget applies to those experts and
dense and shared layers remain resident.

For Qwen4, a 4 GiB expert cache is a starting point on a 16 GiB Mac.

```bash
XINFER_METAL_DISK_CACHE_MB=4096 xinfer \
    --m unsloth/Qwen4-35B-A3B-GGUF --f UD-IQ1_M \
    --mmproj none --max-model-len 4096 --max-num-seqs 1 --agent
```

Each routed layer has a share of the budget. Its least recently used slots
are replaced on cache misses. One step must fit all experts selected by a
single token. Prefill batches that touch more experts are grouped by expert
and returned to their original token order before reduction. The Qwen4 PLE
table defaults to memory mapping in this mode. Leave
`XINFER_QWEN4_PLE_STORAGE` unset or choose `mmap` on small Macs.

The [ISTA-DASLab Qwen4 release](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
uses a shared n-gram table as shard two. Choose the IQ2_S backbone and
the Q8_0 table with the following command. Together they require about
35.15 GB of disk space, excluding the optional vision projector.

```bash
XINFER_METAL_DISK_CACHE_MB=4096 XINFER_KV_BLOCK_MULTIPLIER=1 xinfer \
    --m ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
    --f Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
    --ngram Qwen4-35B-A3B-ngram-Q8_0.gguf \
    --mmproj none --max-model-len 4096 --max-num-seqs 1 --prefill-chunk-size 256 --agent
```

Omit `--ngram` in an interactive terminal to choose between the Q8_0 and
BF16 tables when both are listed. Local directories and cached snapshots
use the same file layout. The loader accepts the table in the `ngram/`
subdirectory without renaming it. Qwen4 hashes token history to select
16 rows per token. Disk mode maps the table even if all experts fit in
memory. Only the selected rows are decoded. The OS manages the mapped
pages independently of the Metal expert cache.

### Qwen4 n-gram reuse

On Metal, mapped Qwen4 GGUF tables also use the same four-way host row
cache as DeepSeek V4.1. The default budget for Qwen4 is 32 MiB per mapped
table, allocated on demand. Set `--ngram-cache-mib 0` for uncached lookups
or specify a positive MiB budget. A full RAM preload is controlled by
`XINFER_QWEN4_PLE_STORAGE=ram` and requires room for the entire table.

Each lookup uses the hashed row ID within its table. For the 35B model,
eight heads use the last two tokens and eight use the last three. Repeating
a token pair can reuse eight rows, even with different preceding context.
Repeating all three tokens can reuse all 16 if the rows are still cached.
A new request can reuse these rows even when its prompt prefix differs.

The CPU gathers rows in their original format into shared Metal memory.
For Q8_0 the 16 rows occupy 2,176 bytes per token before OS page overhead.
One Metal kernel unpacks Q8_0 or IQ4_NL directly into the activation dtype.
Matching BF16 activations can use BF16 rows in place. A cache hit saves a
table read. It still requires filling the shared buffer and computing the
layer output. Long prompts with little repetition may benefit from disabling
the row cache when the OS already has the pages in memory.

The host row cache is separate from prefix KV reuse and the Metal expert
budget. Neither budget caps total memory.

### Muse Glimmer

Muse Glimmer is dense. Every generated token needs every feed-forward layer,
so each layer left on disk costs another read per token. The IQ2_S checkpoint
has a separate BF16 input embedding table. The loader maps it and reads only
the rows requested by the prompt or generated tokens.

```bash
XINFER_METAL_DISK_CACHE_MB=2048 XINFER_KV_BLOCK_MULTIPLIER=1 xinfer \
    --m ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
    --f Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf \
    --mmproj none --max-model-len 4096 --max-num-seqs 1 --prefill-chunk-size 256 --agent
```

With one sequence, `XINFER_KV_BLOCK_MULTIPLIER=1` limits the KV pool to
one context. For this checkpoint, 4,096 tokens of BF16 KV use 208 MiB.
On a 16 GiB M4 the example kept 2,013 MiB of feed-forward weights on Metal
and streamed 4,554 MiB per pass. Metal reported 6.12 GB after warmup and
reached 6.49 GB during a WebUI tool request. Raising the budget to 4,250 MiB
reduced reads to 2,322 MiB per pass and raised observed Metal use to 8.70 GB.
These are measurements on one machine. Memory pressure can still interrupt
inference below 10 GB of Metal allocations.

The IQ2_S checkpoint mixes quantization types. Its 16 Q2_0 matrices stay in their original packed format, including when streamed from disk.

GGUF and safetensors assistants use the same DFlash2 implementation.
Test the target alone first. If you have room for the assistant and its
working buffers, add
`--draft-model dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --num-speculative-tokens 3`
to the Muse command. You can also pass the local GGUF paths directly to
`--m` and `--draft-model`. For interactive Hugging Face selection, omit
`--f` and choose the target and optional assistant from the repository.
Use `HF_HUB_CACHE` to place the download on a volume with enough space.

The feed-forward budget applies to the target model. It excludes
attention weights, output head, shared experts, KV and
recurrent state, staging and scratch buffers, mapped pages and optional draft
or vision models. In disk mode KV planning respects the Metal working-set
limit and leaves at least 1 GiB of currently available system memory outside
the KV budget. The warmup log shows Metal allocations including weights and
KV at that point. Leave room for temporary buffers during real prompts and
for macOS and the browser. A longer context, a draft model or more parallel
sequences can increase the peak. Lower the feed-forward budget if memory
pressure rises. Metal accepts `--prefill-chunk-size 256` or `512` to reduce
temporary memory during prefill. Smaller chunks require more passes over the
streamed weights.

A zero budget streams all supported dense feed-forward layers.
For MoE models a budget below the minimum returns a startup error.

## CUDA host offload

Run Mixture-of-Experts models whose weights do not fit in VRAM. The routed
experts stay in pinned host RAM; each MoE layer keeps a fraction of its experts
in GPU *slots*. Attention, dense layers, shared experts and the KV cache stay on
the GPU as usual.

This feature requires a CUDA build. Tensor parallelism (`--d 0,1`, etc.) also
requires NCCL; dense models do not enter the offload path and are unaffected
when the variable is unset.

```bash
# Keep 20% of every layer's experts on GPU (at least one top-k decode step),
# and keep the remaining experts in host RAM. TP works rank-by-rank.
XINFER_MOE_OFFLOAD=0.2 xinfer \
    --m Qwen/Qwen3.5-35B-A3B-FP8 --d 0,1 --max-model-len 8192 --ui-server

# Or size the per-layer GPU caches automatically from free VRAM.
XINFER_MOE_OFFLOAD=auto xinfer \
    --m Qwen/Qwen3.5-35B-A3B-FP8 --d 0,1 --max-model-len 8192 --ui-server
```

Placement never changes routing or precision: with greedy decoding the output
is byte-identical for every `XINFER_MOE_OFFLOAD` value.

## How it works

- **Decode** — before each fused MoE GEMM, a CUDA kernel looks the routed experts
  up in a per-layer LRU table kept on the GPU, assigns least-recently-used slots
  to misses and rewrites expert ids to slot ids. A second kernel copies the
  missing experts straight from device-mapped pinned host memory into their
  slots. Both kernels have fixed launch shapes and read the miss count from
  device memory, so decode stays inside CUDA graphs with no host sync.
- **Prefill** — when a call touches more distinct experts than the layer has
  slots, the whole expert layer is copied (pinned async memcpy) into a staging
  buffer, and the unmodified GEMM runs on it.
- The GEMM kernels are unchanged: they read `[num_slots, N, K]` slot tensors
  instead of `[num_experts, N, K]`.

Design follows [FreeToken](https://github.com/FlashML-org/FreeToken) (Apache-2.0).

## Options

| Variable | Meaning |
|---|---|
| `XINFER_MOE_OFFLOAD=auto` | After loading, grow every layer's slots evenly into the free VRAM, leaving the reserve below for the KV cache and workspaces (recommended) |
| `XINFER_MOE_OFFLOAD=<0..1>` | Fixed fraction of each layer's experts kept on the GPU; for example, `0.2` means 20% (at least `num_experts_per_tok`). Unset = no offload |
| `XINFER_MOE_OFFLOAD_RESERVE_GB` | VRAM left free by `auto` (default 2.5). Raise it for longer contexts |
| `XINFER_MOE_OFFLOAD_PROFILE=1` | Logs a per-MoE-call time split (launch gap, GPU wait, host, copy). Adds device syncs and disables CUDA graphs; diagnostics only |

More experts on the GPU means faster decode; more reserve means a longer
context. TurboQuant (`--kvcache-dtype turbo4|turbo3`) stretches the reserve
~4x. Models with a large KV per token (e.g. Gemma 4) need `fp8` or `turbo*`.
MTP (`--num-speculative-tokens`) works but was slower in our tests.

For tensor-parallel inference, pass multiple devices with `--d 0,1` (or more
devices). Every rank must be able to read the model files locally. Each rank
loads and offloads its own expert shard, while NCCL continues to combine the
rank-local MoE results. The offload fraction applies independently to every
rank and every MoE layer.

## Supported

- Formats:
  - GGUF (`FusedMoeGGUF`, separate `ffn_gate_exps`/`ffn_up_exps`, quant types the
    GGUF MoE kernel reads natively) and ISQ (`--isq`, `FusedMoeISQ`: experts are
    quantized on the GPU at load, then moved to host RAM);
  - NVFP4 ModelOpt safetensors (`FusedMoeNvfp4`);
  - unquantized bf16/f16 (`FusedMoe`), block FP8 (`FusedMoeFp8`), MXFP4
    (`FusedMoeMxfp4`) and GPTQ/AWQ/compressed-tensors WNA16 (`FusedMoeWNA16`): all
    share one generic path that keeps every `[E, ...]` expert tensor (weights and
    scales, any dtype) in host RAM.
- DeepSeek V4.1 Flash uses [automatic offloading and a model VRAM budget](deepseek41.md#memory-budgets).
- CUDA single-GPU and tensor-parallel inference. NVFP4 on SM100+ (swizzled
  scales) is not supported yet.
- Tested on real models: GGUF, NVFP4, bf16, ISQ, and FP8 MoE safetensors,
  including Qwen3.5-35B-A3B-FP8 with two-rank tensor parallelism. MXFP4 and
  WNA16 are covered by the generic path's bit-exact GEMM test.
- Host RAM must hold every expert (pinned).

## Benchmarks

Reproduce with `bench/bench_moe_offload.py` (rate `0` = baseline without offload):

```bash
python3 bench/bench_moe_offload.py --bin xinfer \
    --model /models/Qwen3.6-35B-A3B-NVFP4 --rates 0,0.1,0.2,0.35,auto --out bench/qwen36
```

It runs the OpenAI-compatible server, sends a warm-up and one streamed request
(greedy) and records time to first token, decode speed and inter-token latency
percentiles; `--prompt-tokens N` adds a long-context needle test. It writes a
Markdown table and the raw JSON next to `--out` (not committed).

RTX 3060 12 GB, PCIe 3.0 x16, Xeon E5-2650 v4, 64 GB DDR4-2400, Windows 11,
200 decoded tokens, `--max-model-len 8192`. Without offload none of these
models runs on this card: the weights spill into the driver's sysmem fallback
and no VRAM is left for the KV cache.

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

Long context: an 11.5k-token needle prompt at 20% prefills at 333 tok/s and the
needle is found. Greedy output is byte-identical for every GPU fraction.

**Gemma-4-26B-A4B NVFP4** (18.8 GB): 10% / 15% with `turbo4` → 16.7 / 19.8 tok/s
(27k / 16k KV tokens); with `fp8` at 10% → 18.9 tok/s.
**GLM-4.7-Flash NVFP4** (20.5 GB, no CUDA graphs in xinfer for this model):
10% / 20% → 10.8 / 11.2 tok/s. Outputs identical across fractions for both.

**Qwen1.5-MoE-A2.7B-Chat bf16** (28.6 GB, 60 experts of 17 MB each), `auto` with
`XINFER_MOE_OFFLOAD_RESERVE_GB=1.5`:

| Experts | KV dtype | GPU experts | KV tokens | TTFT | Decode tok/s | Inter-token p50 / p99 ms |
|---|---|---|---|---|---|---|
| bf16 | fp8 | auto (~15%) | 8.4k | 2.5 s | 7.9 | 131 / 168 |
| bf16 | turbo4 | auto (~15%) | 12.5k | 2.4 s | 8.1 | 126 / 158 |
| ISQ `q8_0` | fp8 | auto (40%) | 14.8k | 1.9 s | 18.0 | 55 / 86 |
| ISQ `q8_0` | turbo4 | auto (40%) | 27.1k | 1.9 s | 20.5 | 49 / 74 |

bf16 experts are PCIe-bound (~1.4 GB of misses per token over PCIe 3.0);
`--isq q8_0` halves the expert size and fits 2.7x more experts on the GPU, so
decode is 2.5x faster. Q4K needs `moe_intermediate_size % 256 == 0` (1408 here)
and the GGUF MoE kernel has no Q4_0, so 4-bit ISQ is not available for this
model. bf16 greedy output is identical at 10% and auto (~15%).

Run-to-run variation on this machine is about ±10%.
