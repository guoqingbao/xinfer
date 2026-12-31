# Performance Benchmarks

## 🚀 CUDA Performance

### Single-request prefill and decode

Each model ran separately on one 80 GB Hopper GPU. The [DeepSeek results](#deepseek-v41-flash)
come from a separate counting benchmark. The other models ran on a PCIe GPU
with CUDA 13.0, xInfer `580e7f5` and attention.rs `e29cf75`, except for Muse
Glimmer, which used xInfer `d19f09e` and attention.rs `dfa4046`.
Each request generated **512 tokens** with greedy decoding and prefix caching
disabled. Input counts vary because each model applies its own chat template
and tokenizer.

| Model | Weight format | Input tokens | Prefill (tok/s) | Decode (tok/s) |
|---|---|---:|---:|---:|
| [DeepSeek V4.1 Flash 1017](#deepseek-v41-flash) | GGUF IQ1_M + FP8 Engram, DSpark-3 off | 4,096 | 1,703.83 | 75.80 |
| [DeepSeek V4.1 Flash 1017](#deepseek-v41-flash) | GGUF IQ1_M + FP8 Engram, DSpark-3 on | 4,096 | 1,690.47 | 149.49 |
| Qwen4-35B-A3B | FP8 | 1,024 | 8,982.46 | 119.74 |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | 1,024 | 5,361.26 | 118.24 |
| Qwen3.8-27B | FP8 | 1,024 | 5,851.43 | 52.37 |
| Qwen3.8-27B | GGUF Q4_K_M | 1,024 | 2,994.15 | 68.88 |
| Qwen3.6-35B-A3B | FP8 | 1,024 | 11,906.98 | 151.84 |
| Qwen3.5-35B-A3B | GGUF Q3_K_M | 1,024 | 3,953.67 | 135.31 |
| Muse-Glimmer-1.5-30B | GGUF UD-IQ3_XXS | 1,024 | 7,211.27 | 73.38 |
| Muse-Glimmer-1.5-30B | GGUF UD-IQ3_XXS | 2,560 | 8,231.51 | 73.31 |
| GLM-4.7-Flash | NVFP4 | 1,019 | 1,662.32 | 103.00 |
| Gemma-4-26B-A4B-it | NVFP4 | 1,029 | 1,628.16 | 88.50 |
| Gemma-4-31B-it | ISQ Q4K | 1,029 | 2,715.04 | 41.60 |
| Ministral-3-3B-Reasoning-2512 | ISQ Q4K | 1,141 | 21,129.63 | 257.93 |

Except for DeepSeek, prefill and decode rates are separate medians over three requests after one warmup. The NVFP4 models used software FP4 on Hopper.
The [original per-request CSV](../bench/xinfer-512-server-runs.csv)
contains the prompt lengths and both rates for all 39 runs, including the
historical 12-layer DeepSeek V4 diagnostic.

Both Qwen4 formats also returned the expected numbers for 24 multiplication
prompts and eight passcode retrieval prompts each. The retrieval prompts
covered 2,009 to 3,039 tokens. The check ignored surrounding whitespace,
Markdown emphasis and thousands separators.

#### Reproduce the measurements

Set `MODEL` to the checkpoint directory or the first GGUF shard. For the
two ISQ rows, use the BF16 checkpoint and add `--isq q4k` to the server command.
For Muse Glimmer, use an FP16 KV cache, one sequence and the two GGUF options
below. The prompts requested a long astronomy guide from repeated field notes.

- `XINFER_GGUF_REPACK_IQ3_S=1` trades 1.69 GiB of additional device memory on this checkpoint for faster decode. It preserves the IQ3_S weights exactly.
- `XINFER_GGUF_FP8_PREFILL=1` allows E4M3 rounding of supported weights and activations during prefill. This can change the generated text. Unsupported hardware and shapes retain the standard path.

```bash
cargo build --release --locked --features cuda,nccl,flashinfer,cutlass
target/release/xinfer --m "$MODEL" --d 0 --max-model-len 4096 \
  --disable-prefix-cache --server 127.0.0.1:9906
```

Run the [streaming benchmark](../bench/bench_batch.py) from this revision
in another terminal with Python and `requests` installed. The earlier script
at `580e7f5` used shorter outputs.

```bash
no_proxy=127.0.0.1 python3 bench/bench_batch.py --single --runs 3
```

Skip the warmup and take the median of the three `Prompt` rates and the
three `Decoded` rates in the server log separately. The client reports
streaming latency and counts decode tokens after the first visible token,
so its rates can differ from the table.

### DeepSeek V4.1 Flash

Both DeepSeek rows above used a 4,096-token counting prompt. The baseline is one request and the DSpark-3 result is the median of three requests. See the [full-model comparison with Strata](../ReadMe.md#deepseek41) for separate prefill and decode rates with DSpark-3 on and off. The [benchmark guide](deepseek41.md#benchmarks) covers the 512-token workload and GPU memory limits.

### Qwen4 FP8 batch throughput

One 80 GB PCIe GPU with compute capability 9.0 on device 1, CUDA 13.0, BF16 activations, CUDA graphs enabled.
The baseline used xInfer `6907886` and attention.rs `8f9456b`. Both binaries
used `cargo build --release --features cuda,nccl`. The optimized build uses
the sibling attention.rs checkout through a Cargo patch.

A separate CLI run submitted 32 different prompts together, totaling 5928
input tokens, with 96 greedy output tokens each. All 32 response texts
matched the baseline. The engine reported **570.77 → 1042.21 tokens/s**
for decode (+82.6%) and **7185.45 → 7749.02 tokens/s** for prefill (+7.8%).
One prompt exceeded the 2048-token QSA budget.

The streaming results are medians of three warm runs against the local chat
endpoint. Each request generated 96 tokens. The sampled runs used temperature
0.8, top-k 20 and top-p 0.95. The CUDA sampler now reads all sorted ranks,
so sampled continuations can change with the same seed.

| Concurrent requests | Strategy | Decode estimate before → after (tokens/s) | End-to-end output before → after (tokens/s) |
|---:|---|---:|---:|
| 1 | Greedy | 87.3 → 90.4 | 77.7 → 88.1 |
| 1 | Sampled | 85.1 → 91.2 | 76.6 → 88.7 |
| 8 | Greedy | 421.7 → 542.7 | 327.7 → 502.1 |
| 8 | Sampled | 413.6 → 540.9 | 321.7 → 499.9 |
| 32 | Greedy | 594.2 → 1082.2 | 441.1 → 998.1 |
| 32 | Sampled | 549.2 → 1059.2 | 415.2 → 978.7 |

The decode estimate divides 95 tokens per request by the interval from the
last first text chunk to the end of the batch. Staggered admission can affect
this estimate. End-to-end throughput includes HTTP, scheduling and prefill.
For 32 sampled requests, time until every request had produced text fell from
1861 ms to 269 ms.

With two output tokens per request, prompt tokens divided by time until all
requests had produced text rose from 4336 to 5456 tokens/s for one 2028-token
prompt and from 4234 to 6946 tokens/s for eight 508-token prompts. These
include request processing. Median runner time for the single 2028-token
prefill fell from 385 to 368 ms.

To reproduce the streaming measurements, start the server and run
[bench/bench_batch.py](../bench/bench_batch.py) in a second shell with Python
and `requests` installed.

```bash
xinfer --m /data/Qwen4-35B-A3B-FP8 --server 127.0.0.1:9906 \
    --d 1 --max-num-seqs 32 --max-model-len 4096 --disable-prefix-cache
```

```bash
no_proxy=127.0.0.1 python3 bench/bench_batch.py --runs 3
```

To reproduce the fixed CLI batch, pass all 32 prompts in one invocation.

```bash
prompts=$(python3 - <<'PYTHON'
print("|".join(
    f"Topic {i}: "
    + "The quick brown fox jumps over the lazy dog. " * (210 if i == 0 else 5 + i % 10)
    + "Write a long and detailed essay about the history of computers and mathematics."
    for i in range(32)
))
PYTHON
)
xinfer --m /data/Qwen4-35B-A3B-FP8 --d 1 --max-model-len 4096 \
    --max-num-seqs 32 --disable-prefix-cache --ignore-eos --prompts "$prompts" \
    --temperature 0 --max-tokens 96
```

### Other single-request decode results

These earlier measurements used different hardware or workloads. The
512-token protocol above applies only to the runs listed in the CSV.

| Model | Format | Size | Hardware | Decode speed |
|---|---|---|---|---:|
| Qwen3-VL-8B-Instruct (**Multimodal**) | Q8_0 | 8B | A100 | **112.51** tokens/s |
| Llama-3.1-8B | ISQ (BF16→Q4K) | 8B | A100 | **133.10** tokens/s |
| DeepSeek-R1-0528-Qwen3-8B | Q4_K_M | 8B | A100 | **139.25** tokens/s |
| GLM-4-9B-0414 | Q4_K_M | 9B | A100 | **77.48** tokens/s |
| QwQ-32B | Q4_K_M | 32B | A100 | **46.02** tokens/s |
| **Qwen3-30B-A3B** | NVFP4 | **30B (MoE)** | RTX 5090 | **197.29** tokens/s |
| **Qwen3-30B-A3B** | NVFP4 | **30B (MoE)** | V100 | **72.86** tokens/s (**Software FP4**) |
| **Qwen3.5-27B** (**Multimodal**) | Q4_K_M | **27B (Dense)** | Hopper | **49.33** tokens/s |
| **Qwen3.5-27B/Qwen3.6-27B** | FP8 | **27B (Dense)** | Hopper | **45** tokens/s |
| **Gemma4-26B-A4B** | NVFP4 | **26B (MoE)** | RTX 5090 | **137.23** tokens/s |
| **MiniMax-M2.5** | NVFP4 | **229B (MoE)** | Hopper | **64.50** tokens/s (**Software FP4, TP=2**) |

### V100 + NVFP4 + TurboQuant (First-Ever)

NVFP4 models running under low-bit KV cache on V100 (SM70) — no hardware FP4 support needed.

```bash
xinfer --m AxionML/Qwen3.5-4B-NVFP4 --ui-server
xinfer --m AxionML/Qwen3.5-4B-NVFP4 --kvcache-dtype turbo4 --ui-server
```

## 🍎 Metal Performance (Apple Silicon M4)

### Metal decode benchmark

| Model | Batch size | Output tokens | Decode time (s) | Throughput (tokens/s) |
|---|---:|---:|---:|---:|
| Qwen3-0.6B (F16) | 32 | 2,048 | 1.62 | **1,261.08** |
| Qwen3-0.6B (F16) | 16 | 1,024 | 1.44 | 712.60 |
| Qwen3-0.6B (F16) | 4 | 256 | 1.25 | 205.62 |
| Qwen3-0.6B (F16) | 1 | 64 | 1.19 | 53.83 |
| Qwen3-0.6B (BF16) | 1 | 456 | 9.74 | 46.81 |
| Qwen3-4B (Q8_0) | 1 | 1,683 | 77.01 | 21.85 |
| Qwen3-4B (Q4_K_M) | 1 | 1,683 | ≈53 | ≈32.0 |
| Qwen3-8B (Q2_K) | 1 | 1,300 | ≈62 | ≈20.9 |
| DeepSeek-R1-0528-Qwen3-8B (Q2_K) | 1 | 1,300 | 62.29 | 20.87 |
| Qwen3.5-4B (Q3_K_M) | 1 | 1,592 | 55.19 | 28.84 |
| Qwen3.5-2B (NVFP4) | 1 | 1,883 | 68.60 | 27.45 |
| Qwen3.5-2B (NVFP4) | 2 | 3,942 | 79.25 | 49.74 |

These runs used a 16 GB Apple M4 and the Metal release build with the default KV cache. The CLI reports total output tokens divided by the mean decode time per request in a concurrent batch. Model loading and prefill are excluded. Throughput uses the unrounded timing.

Each batch started together. Request `N` asked “What is N plus five?” with `N` starting at zero. Runs used greedy sampling, seed 42 and `--ignore-eos`. Qwen3-0.6B F16 shows the median of three runs at 64 tokens per request. Longer tests used a single run per configuration. GGUF and NVFP4 runs used F16 activations. The context limits were 512 for F16, 1,024 for BF16 batches 1 and 32, and 3,072 for the quantized models.

For the BF16 batch of 128, a temporary copy of the model configuration limited `max_position_embeddings` to 544. With `--kv-fraction 0.75 --prefill-chunk-size 1024`, the scheduler admitted all 128 requests together. The weights were unchanged.

The ≈ rows use local comparisons. Qwen3-4B Q4_K_M uses its previous rate scaled by the Q8_0 speed ratio between xinfer `0392b46` and this build. Qwen3-8B Q2_K uses the DeepSeek-R1-0528-Qwen3-8B Q2_K rate at the same output length.

To reproduce the BF16 batch of 32, run the following from the xinfer checkout in Bash or Zsh.

```sh
cargo build --release --features metal
prompts=()
for i in {0..31}; do
  prompts+=(--prompts "What is $i plus five?")
done
target/release/xinfer --m /path/to/Qwen3-0.6B --dtype bf16 \
  --max-num-seqs 32 --max-model-len 1024 --max-tokens 496 \
  --temperature 0 --seed 42 --ignore-eos "${prompts[@]}"
```

### Metal GGUF and Qwen4

The following M4 runs compare the same prompts before and after the Metal changes. The baseline used xinfer `0392b46`, attention.rs `2631edf` and Candle `8ac335c`. All runs used F16 activations, greedy sampling, seed 42 and `--ignore-eos`. The rates cover decode only.

| Model | Batch | Tokens per request | KV cache | Baseline tokens/s | Updated tokens/s | Runs |
|---|---:|---:|---|---:|---:|---:|
| Qwen3-4B GGUF Q8_0 | 2 | 40 | F16 | 23.64 | 37.65 | 3, median |
| Qwen3-4B GGUF Q8_0 | 2 | 40 | Q8_0 | — | 37.91 | 3, median |
| Qwen3.5-4B GGUF Q3_K_M | 2 | 40 | F16 | 18.73 | 30.03 | 1 |
| Qwen3-0.6B F16 | 32 | 64 | F16 | 1,161.66 | 1,211.12 | 1 |

With F16 KV, every response matched the corresponding baseline text. The two GGUF prompts were “What is the capital of France?” and “How much is 2 + 2?”. The 32 prompts asked “What is N plus five?” for N from 0 through 31. Repeat the GGUF test with a local file using the following command.

```sh
xinfer --m /path/to/Qwen3-4B-Q8_0.gguf --dtype f16 \
  --prompts 'What is the capital of France?' --prompts 'How much is 2 + 2?' \
  --temperature 0 --seed 42 --ignore-eos --max-model-len 1024 --max-tokens 40
```

Candle reads packed weights in supported GGUF projection kernels. Flash Attention reads K/V activations computed at runtime. Use `--kvcache-dtype q8_0` to store those activations in GGML blocks of 32 signed bytes and one FP16 scale. Metal decodes the values inside attention. Each block uses 34 bytes compared with 64 bytes for F16. This excludes page tables, Qwen4 index data and recurrent state.

Q8_0 can change the generated text. It supports local paged Metal attention with head dimensions divisible by 32 through 256, without MLA, ALiBi or prefill/decode disaggregation. Automatic allocation can use the saved space to increase context capacity.

Build with `cargo build --release --features metal` or use `--features metal-graph` to include graph replay. For 32-token pages and 128- or 256-wide heads, single-sequence causal prefill and DFlash2 verification unpack Q8_0 tiles directly into shared memory. Ordinary decode splits the KV scan across SIMD groups starting at 1,024 tokens. Both paths keep the full cache compressed. Sparse selections, packed prompt batches and unsupported shapes retain the indexed implementation. Set `XINFER_METAL_Q8_FAST=0` to compare against indexed attention with the same Q8_0 cache.

Check out the pinned attention.rs revision in `../attention.rs` and run the isolated Q8_0 comparison from the xInfer root. It checks outputs against indexed attention and times one layer at 4,096 and 32,768 tokens.

```sh
cargo test --manifest-path ../attention.rs/Cargo.toml \
  --release --features metal-graph,metal-flash --lib bench_q8_paged -- --ignored --nocapture
```

Qwen4 uses the regular paged path when all completed groups fit the index budget. For longer contexts Metal scores compressed keys in tiles, selects causal groups and includes the current incomplete group in attention. Qwen4 sparse attention supports native and Q8_0 pages. Tests used synthetic dense and four-expert Qwen4 models with PLE and GatedDeltaNet. Full-size Qwen4 checkpoints and CUDA equivalence remain unverified.

```sh
# From xinfer, with NumPy, safetensors and a local Qwen3-0.6B tokenizer
python3 tests/probes/metal_qwen4.py /path/to/Qwen3-0.6B

# From the sibling attention.rs checkout
cargo run --release --features metal-flash --example metal_gguf_probe -- gguf.bin
cargo run --release --features metal-flash --example metal_indexed_probe -- indexed.bin
```

### Embedding memory on CUDA and Metal

The shared loader chooses storage from each tensor. Dense safetensors use the inference dtype. A model labeled FP8 or FP4 can still have an FP16 or BF16 vocabulary. For example, the Qwen3-4B-Instruct-2507-FP8 checkpoint tested here has an FP16 embedding. The [GPT-OSS model card](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf#page=5) describes MXFP4 quantization of the expert weights.

Supported quantized GGUF and scaled FP8, NVFP4 and MXFP4 tables stay packed. Only selected rows are decoded. Floating-point GGUF embeddings keep the file precision and return FP32 rows. A single-device tied output head shares the table. Explicitly requesting the full dense embedding through the legacy weight accessor can still allocate a dense copy.

For a tied output head with tensor parallelism, each rank loads its vocabulary shard. If the vocabulary needs padding, the loader decodes only that rank’s rows in chunks and zeroes the padding.

#### CUDA storage check

The following sizes come from checkpoint shapes and block formats. They exclude allocator rounding, temporary buffers, lookup tables, output heads and the KV cache. Actual process memory depends on those allocations.

| Checkpoint | Token table | Dense table (MiB) | Packed weights and scales (MiB) |
|---|---|---:|---:|
| Qwen3.5-27B Q5_K_M | 248,320 × 5,120 Q5_K | 4,850.0 FP32 | 833.6 |
| Qwen3.5-35B-A3B Q3_K_M | 248,320 × 2,048 Q6_K | 1,940.0 FP32 | 397.9 |
| MLX Qwen3.5-0.8B NVFP4 | 248,320 × 1,024 NVFP4 | 485.0 BF16 | 136.4 |

To compare live CUDA allocations on a device with an asynchronous memory pool, run the following checks in isolation. Each test loads one token table, checks repeated and boundary token IDs against the previous dense lookup, and reports the bytes retained by each representation. Allow space for both the packed input and the dense output during reference conversion.

```bash
export XINFER_TEST_GGUF=/path/to/single-file-quantized-model.gguf
export XINFER_TEST_MLX_NVFP4=/path/to/model.safetensors
cargo test --release --locked --features cuda,nccl,flashinfer,cutlass \
  --test embedding_memory -- --ignored --nocapture --test-threads=1
```

#### Metal embedding memory and DFlash2

On a 16 GiB Apple M4, Qwen3.5-4B Q3_K_M stores its 248,320 × 2,560 token table as Q6_K. The former FP32 copy alone cost 2.37 GiB. Reusing the packed weight and releasing temporary Metal buffers reduced peak process memory from **14.3 to 9.9 GiB** in a 4,122-token comparison with DFlash2 at the original chunk size. The process used 9.1 GiB and 6.8 GiB respectively at readiness.

The following separate Agent runs used the standard Metal release build, 16,384 context, BF16 KV, no vision tower, one active request and `--prefill-chunk-size 4096` (2,048 effective rows on Metal). The draft was SpaceB-Lab/Qwen3.5-4B-DFlash2 with seven proposals. Each run included two browser turns, short prompts, then 4,131, 8,227, 12,323 and 4,131 input tokens. The macOS `vmmap` physical footprint includes CPU and GPU allocations in the inference process. Automatic recurrent cache budgets varied between runs.

| Metric | Ordinary | DFlash2 |
|---|---:|---:|
| Ready / peak footprint (GiB) | 4.9 / 7.1 | 7.0 / 9.2 |
| 4,131-token prefill (tok/s) | 374.83 | 373.81 |
| 12,323-token prefill (tok/s) | 339.22 | 341.79 |
| Counting decode (tok/s) | 29.32 | 82.62 |
| Python merge sort decode (tok/s) | 29.31 | 76.74 |
| Explanatory prose decode (tok/s) | 29.28 | 28.79 |

Each decode sample used 96 greedy tokens. Counting and code accepted 84/84 and 84/91 proposals. Prose accepted 13/56 before switching to ordinary decode. Repeating the 4K request after 12K left the peak unchanged in each run. These measurements describe one run per mode. Use the [DFlash2 benchmark](speculative_decoding.md#measure-dflash2-speedup) to check a representative workload.

### Chunked prefill and long-context decode on Metal

A query at row `i` of a new chunk can see the cached prefix plus the first `i + 1` tokens of that chunk. The default Metal kernels keep the FP32 accumulation order and split boundaries of the previous paged implementation. With 128-wide grouped query heads, a SIMD group can reuse one cache read for multiple heads. For chunks of 128 rows or more, neighboring workgroups process the same KV head to improve cache locality.

The local matrix kernel reads 16-token tiles directly from 32-token KV pages. It runs automatically for eligible 256-wide F16/BF16 continuation chunks at 1,024 or more context tokens and for eligible Q8_0 chunks. Set `XINFER_METAL_TILED_PREFILL=1` to also enable 128-wide F16 continuations of at least 32 rows. Packed batches, sliding windows and softcapping use their existing prefill algorithms.

The matrix kernel matched a full causal prefill bit for bit in tests with unaligned chunks and shuffled pages. Compared with the vector kernel, the largest absolute difference in the F16 long-context probe was 0.0001221. Set `XINFER_METAL_TILED_PREFILL=0` to disable tiled continuation and Q8_0 prefill.

The following times cover one F16 attention layer with 16 query heads and four KV heads on shuffled pages. Each value is the median of three runs. Each run measures seven warm samples. The KV length includes the current chunk. Decode timings include split reduction.

| Operation | Head dimension | KV tokens | Before | Default | Tiled prefill |
|---|---:|---:|---:|---:|---:|
| Prefill 256 tokens | 128 | 2,048 | 4.44 ms | 3.96 ms | 1.82 ms |
| Prefill 128 tokens | 128 | 8,192 | 9.59 ms | 8.75 ms | 3.75 ms |
| Prefill 17 tokens | 128 | 16,385 | 11.36 ms | 4.73 ms | — |
| Prefill 128 tokens | 256 | 8,192 | 23.36 ms | 23.08 ms | 9.46 ms |
| Decode one token | 128 | 16,384 | 361 µs | 368 µs | — |
| Decode one token | 128 | 32,768 | 655 µs | 654 µs | — |
| Decode one token | 256 | 16,384 | 992 µs | 818 µs | — |
| Decode one token | 256 | 32,768 | 1,944 µs | 1,605 µs | — |

Run the probe from the sibling attention.rs checkout. It captures the default outputs for bytewise comparisons and reports the tiled differences separately.

```sh
cargo run --release --features metal-flash --example metal_long_context -- long.bin
```

#### Qwen3-0.6B F16 with a cached prefix

The same 8,169-token prompt was processed in eight chunks. The table shows the second of two runs per configuration. All three generated identical text over 48 greedy tokens. The baseline used the local build immediately before the chunked prefill changes. Decode rates include the whole model.

| Configuration | Prefill time | Prompt tokens/s | Decode tokens/s |
|---|---:|---:|---:|
| Before | 13.87 s | 588.93 | 33.15 |
| Default | 9.65 s | 846.53 | 33.85 |
| Tiled prefill | 5.64 s | 1448.15 | 32.37 |

To reproduce the tiled run, replace the model path with a local Qwen3-0.6B snapshot. Unset `XINFER_METAL_TILED_PREFILL` for the default run.

```sh
prompt=$(python3 -c 'print("Remember the lighthouse code is 7142. " + " star " * 4068 + " What is the lighthouse code? Answer only the number.")')
XINFER_METAL_TILED_PREFILL=1 xinfer --m /path/to/Qwen3-0.6B \
  --max-model-len 8704 --prefill-chunk-size 1024 --dtype f16 \
  --max-tokens 48 --temperature 0 --seed 42 --ignore-eos --prompts "$prompt"
```

## 📊 Performance Notes

- **HW NVFP4**: Hardware-accelerated FP4 on Blackwell: SM100 (B100/B200), SM120 (RTX 5090/RTX PRO 6000), and SM121 (DGX Spark)
- **HW FP8**: Hardware-accelerated FP8 on Hopper (SM90)
- **SW FP4/NVFP4**: Software-emulated FP4 on Hopper (SM90) and V100 (SM70)
- V100 + NVFP4 + TurboQuant is a first-ever combination — no other engine has achieved this

## 🔧 Optimization Tips

1. **Use KV Cache Quantization** (`--kvcache-dtype fp8|turbo8|turbo4|turbo3`) for memory efficiency — turbo4 gives 3.7× compression with good quality
2. **Enable FlashInfer** (`flashinfer` feature, SM80+) for maximum CUDA performance
3. **Prefix Cache** is enabled by default for multi-turn conversations
4. **Tune `--kv-fraction`** to balance memory usage and batch size
5. **Use PD Disaggregation** for long-context workloads to prevent decoding stalls
6. **NVFP4 on V100** — works with TurboQuant KV cache for extended context on legacy hardware

## 🔧 Reproduce Benchmarks

See [python/ReadMe.md](../python/ReadMe.md) for reproducible benchmark steps.
