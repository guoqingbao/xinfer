# Performance Benchmarks

This document contains detailed performance benchmarks for xInfer across different hardware platforms.

## 🚀 CUDA Performance

> Tested on **V100-32G**, **A100-40G**, **Hopper-80G** and **RTX 5090**

### Qwen4 FP8 batch throughput on H800 PCIe

One H800 PCIe on device 1, CUDA 13.0, BF16 activations, CUDA graphs enabled.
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
target/release/xinfer --m /data/Qwen4-35B-A3B-FP8 --server 127.0.0.1:9906 \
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
target/release/xinfer --m /data/Qwen4-35B-A3B-FP8 --d 1 --max-model-len 4096 \
    --max-num-seqs 32 --disable-prefix-cache --ignore-eos --prompts "$prompts" \
    --temperature 0 --max-tokens 96
```

### Single Request Decoding Speed

| Model | Format | Size | Hardware | Decoding Speed |
|-------|--------|------|----------|----------------|
| Ministral-3-3B (**Multimodal**) | ISQ (BF16→Q4K) | 3B | A100| **193.67** tokens/s |
| Qwen3-VL-8B-Instruct (**Multimodal**) | Q8_0 | 8B | A100| **112.51** tokens/s |
| Llama-3.1-8B | ISQ (BF16→Q4K) | 8B | A100| **133.10** tokens/s |
| DeepSeek-R1-0528-Qwen3-8B | Q4_K_M | 8B | A100| **139.25** tokens/s |
| GLM-4-9B-0414 | Q4_K_M | 9B | A100| **77.48** tokens/s |
| QwQ-32B | Q4_K_M | 32B | A100| **46.02** tokens/s |
| **Qwen3-30B-A3B** | NVFP4 | **30B (MoE)** | RTX 5090 | **197.29** tokens/s|
| **Qwen3-30B-A3B** | NVFP4 | **30B (MoE)** | V100 | **72.86** tokens/s (**Software FP4**) |
| **Qwen3.5-27B** (**Multimodal**) | Q4_K_M | **27B (Dense)** | Hopper | **49.33** tokens/s |
| **Qwen3.5-27B/Qwen3.6-27B** | FP8 | **27B (Dense)** | Hopper | **45** tokens/s|
| **Qwen3.6-35B-A3B** (**Multimodal**) | FP8 | **35B (MoE)** | Hopper | **110** tokens/s |
| **GLM4.7 Flash** | NVFP4 | **30B (MoE)** | Hopper | **79** tokens/s (**Software FP4**) |
| **Gemma4-31B** | ISQ (BF16→Q4K) | **31B (Dense)** | Hopper| **47** tokens/s |
| **Gemma4-26B-A4B** | NVFP4 | **26B (MoE)** | RTX 5090 | **137.23** tokens/s|
| **MiniMax-M2.5** | NVFP4 | **229B (MoE)** | Hopper | **64.50** tokens/s (**Software FP4, TP=2**) |

### V100 + NVFP4 + TurboQuant (First-Ever)

NVFP4 models running under low-bit KV cache on V100 (SM70) — no hardware FP4 support needed.

```bash
xinfer --m AxionML/Qwen3.5-4B-NVFP4 --ui-server
xinfer --m AxionML/Qwen3.5-4B-NVFP4 --kvcache-dtype turbo4 --ui-server
```

## 🍎 Metal Performance (Apple Silicon M4)

| Model | Batch Size | Output Tokens | Time (s) | Throughput (tokens/s) |
|-------|------------|---------------|----------|----------------------|
| Qwen3-0.6B (F16) | 32 | 2,048 | 1.80s | **1,139.68** |
| Qwen3-0.6B (F16) | 16 | 1,024 | 1.57s | 650.57 |
| Qwen3-0.6B (F16) | 4 | 256 | 1.33s | 192.77 |
| Qwen3-0.6B (F16) | 1 | 64 | 1.22s | 52.46 |
| Qwen3-0.6B (BF16) | 128 | 63,488 | 83.13s | **763.73** |
| Qwen3-0.6B (BF16) | 32 | 15,872 | 23.53s | **674.43** |
| Qwen3-0.6B (BF16) | 1 | 456 | 9.23s | 49.42 |
| Qwen3-4B (Q4_K_M) | 1 | 1,683 | 52.62s | 31.98 |
| Qwen3-8B (Q2_K) | 1 | 1,300 | 80.88s | 16.07 |
| Qwen3.5-4B (Q3_K_M) | 1 | 1,592 | 69.04s | 23.06 |
| Qwen3.5-2B (NVFP4) | 1 | 1,883 | 60.76s | 30.99 |
| Qwen3.5-2B (NVFP4) | 2 | 3,942 | 81.96s | 48.10 |

Qwen3-0.6B F16 results show median decode throughput over three runs with 64 output tokens per request. The BF16 runs used longer outputs.

## 📊 Performance Notes

- **HW NVFP4**: Hardware-accelerated FP4 on Blackwell: SM100 (B100/B200), SM120 (RTX 5090/RTX PRO 6000), and SM121 (DGX Spark)
- **HW FP8**: Hardware-accelerated FP8 on Hopper (SM90, H800/H200)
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
