<p align="center">
  <img src="logo.svg" alt="xInfer" width="400"><br>
  <b>Blazing-fast LLM inference in pure Rust.</b> No PyTorch. No Python runtime. Just fast, portable, production-ready inference.<br>
  <a href="./ReadMe.md">English</a> | <a href="./ReadMe-CN.md">简体中文</a>
</p>

---

## ✨ Why xInfer?

| | Feature | Details |
|---|---|---|
| **0️⃣** | Zero Python dependencies | Pure Rust backend — no PyTorch, no CUDA Python bindings |
| **⚡** | Fast | [DeepSeek V4.1 Flash](#deepseek41) (IQ1_M + DSpark-3) reached **149.49 tok/s** on 80 GB Hopper. Consumer GPUs (15–32 GB VRAM) · [**105.22–133.82 tok/s** reference range](docs/deepseek41.md#benchmarks). |
| **🪶** | Tiny footprint | Core scheduling + attention logic in **< 5 000 lines** of Rust |
| **🌍** | Cross-platform | CUDA (Linux/Windows), Metal (macOS). Same binary, same API |
| **🏭** | Production-ready | OpenAI/Anthropic-compatible APIs, coding agent, chat and server monitoring, MCP tool calling, structured outputs, embedding + tokenizer endpoints, multi-token prediction (MTP) |
| **🗜️** | Aggressive KV compression | TurboQuant (`2–4 bit` KV cache) extends context up to **4.3×** with minimal quality loss. Run `30B+` MoE models with **millions of context** on single 24/32 GB GPUs |
| **🔥** | V100 + NVFP4 | First-ever NVFP4 + low-bit KV cache on V100 — no hardware FP4 needed, coherent output on legacy GPUs |
| **🐍** | Lightweight Python bindings | Optional PyO3 wheel when you need a Python entry point |

---

## 🚀 Quick Start

### 📦 Install

**macOS desktop app (Apple silicon, macOS 14 or later)**

Download `xinfer-desktop-*.dmg` from [GitHub Releases](https://github.com/guoqingbao/xinfer/releases/latest). Open the disk image, drag **xInfer** to **Applications**, then launch it. Choose a cached model or browse for a GGUF file or model folder and click **Start xInfer**. The app includes Agent, Chat and the Metal inference server. Choose English (default) or Simplified Chinese in the title bar. **LAN access** shares all three services on a trusted network. Click the URL to copy the OpenAI-compatible API base URL.

Builds ending in `-adhoc.dmg` are unnotarized and macOS may block them. See the [desktop guide](desktop/README.md) for details.

**Linux and macOS CLI**

**Option 1 — Install DEB or Python package**
```bash
curl -sSL https://guoqingbao.github.io/xinfer/install.sh | bash
```

**Option 2 — npm**
```bash
npm install -g xinfer-ai --allow-scripts=xinfer-ai
```

**Windows x64 (PowerShell)**

```powershell
irm https://guoqingbao.github.io/xinfer/install.ps1 | iex
```

The [Windows installer](docs/windows.md) selects the GeForce build for GPU 0 and downloads the shared CUDA runtime only if it cannot reuse installed libraries. It requires an NVIDIA driver compatible with CUDA 13 and the x64 Visual C++ Redistributable.

---

### ▶️ Run

Run these examples from a trusted project directory or specify one with `--agent-root`. [`--agent`](docs/agent.md) starts the inference API, chat and the coding workspace. Open the highlighted **Agent UI** link below Chat UI in the terminal. All three services listen on all IPv4 interfaces by default. Keep the link private because its token grants permission to run commands as your OS user. Add `--agent-bind 127.0.0.1` to restrict the workspace to this machine.

**Using HuggingFace Model ID:**
```bash
xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo4 --agent
```

**Run a local model on two GPUs (0 and 1)**
```bash
xinfer --m /home/Qwen4-35B-A3B-FP8 --d 0,1 --agent
```

**Python package** (omit `--agent` for API only)
```bash
python3 -m xinfer.server --m unsloth/Qwen4-35B-A3B-GGUF --kvcache-dtype turbo4 --agent
```

<a id="deepseek41"></a>

### ⚡ DeepSeek V4.1 Flash

Run this command in a terminal. Use ↑/↓ and Enter to choose IQ1_M, IQ1_S or IQ2_XXS. xInfer selects the IQ4_NL Engram automatically. For speculative decoding, choose DSpark in the draft model menu.

```bash
xinfer --m ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
```

**To run locally**, replace the repository ID after `--m` with your model directory. You can also specify Engram and DSpark files manually with `--ngram` and `--draft-model`.

The benchmarks below were run with DeepSeek V4.1 Flash 1017.

#### DSpark-3 off

| Input | VRAM | xInfer prefill t/s | Strata prefill t/s | xInfer decode t/s | Strata decode t/s | xInfer expert hits | Strata expert hits |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 80 GB | **722.1 (+61%)** | 448.7 | **76.07 (+20%)** | 63.21 | 99.50% | **99.63%** |
| 4,096 | 80 GB | **1703.8 (+63%)** | 1048.2 | **75.80 (+20%)** | 63.29 | 99.72% | **99.87%** |
| 8,192 | 80 GB | **2076.0 (+24%)** | 1671.3 | **74.96 (+19%)** | 63.12 | 99.76% | **99.94%** |
| 15,872 | 80 GB | **2007.6 (+8.2%)** | 1856.0 | **73.31 (+17%)** | 62.66 | 99.70% | **99.92%** |
| 1,024 | 30 GB | **541.5 (+6.4%)** | 508.9 | **63.31 (+6.0%)** | 59.75 | **92.75%** | 92.37% |
| 1,024 | 15 GB | **728.3 (+8.5%)** | 671.5 | **55.38 (+12%)** | 49.56 | **81.60%** | 70.87% |

***

#### DSpark-3 on

| Input | VRAM | xInfer prefill t/s | Strata prefill t/s | xInfer decode t/s | Strata decode t/s | xInfer expert hits | Strata expert hits |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 80 GB | **862.7 (+54%)** | 561.4 | **149.18 (+2.8%)** | 145.08 | 99.50% | 99.91% |
| 4,096 | 80 GB | **1690.5 (+20%)** | 1414.4 | **149.49 (+3.2%)** | 144.84 | 99.66% | 99.93% |
| 1,024 | 30 GB | **723.7 (+70%)** | 424.7 | 133.82 (-4.7%) | **140.38** | 96.50% | 88.45% |
| 1,024 | 15 GB | **723.2 (+9.2%)** | 662.4 | **105.22 (+6.3%)** | 99.02 | 74.45% | 55.64% |

[Settings and benchmark notes](docs/deepseek41.md#settings-and-benchmark-notes)

---

### Qwen4-35B-A3B with DFlash2

Keep both GGUF shards together and pass the first shard. [Prepare the benchmark draft](bench/export_qwen4_draft.py) from the Q8_0 DFlash2 pack.

```bash
xinfer --m /data/qwen4_unsloth_gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --draft-model ./qwen4-dflash2-q8_0.gguf --num-speculative-tokens 7 --d 0 --agent
```

xInfer and [Strata](https://github.com/Niko1221/Strata/tree/60ae5d102c20aa51bde0eeb77ab4cb21d935973b) used the same UD-Q4_K_XL GGUF target, Q8_0 DFlash2 draft and BF16 KV cache on one Hopper 80G. Both generated 192 tokens with one sequence, greedy sampling, up to seven proposals, 4,096-token prefill chunks and no prefix reuse. Rates are in tokens/s.

| Context | Input | xInfer prefill | Strata prefill | xInfer decode | Strata decode |
|---:|---:|---:|---:|---:|---:|
| 16K | 1,024 | **8,000.0 (+3.4%)** | 7,734.1 | **376.47 (+12.8%)** | 333.68 |
| 16K | 4,096 | **11,804.0 (+16.2%)** | 10,158.7 | **354.24 (+2.2%)** | 346.57 |
| 16K | 8,192 | **11,719.6 (+10.4%)** | 10,616.9 | 300.00 (-4.8%) | **315.12** |
| 16K | 15,872 | **11,560.1 (+7.2%)** | 10,779.0 | 294.03 (-2.5%) | **301.65** |
| 64K | 4,096 | **11,669.5 (+15.5%)** | 10,101.1 | **346.57 (+0.3%)** | 345.45 |
| 64K | 15,872 | **11,585.4 (+7.6%)** | 10,770.2 | 292.68 (-2.8%) | **300.99** |
| 64K | 32,256 | **11,337.8 (+5.3%)** | 10,764.9 | **332.76 (+11.5%)** | 298.51 |
| 64K | 65,024 | **10,873.6 (+2.6%)** | 10,600.1 | **315.79 (+12.4%)** | 280.91 |

---

<a id="muse-glimmer-cuda"></a>

### ⚡ Muse Glimmer 1.5 30B on CUDA

Enable DFlash2 with the [Q4_K draft model](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394).

```bash
xinfer --m /data/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  --draft-model ~/.cache/xinfer/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
```

Throughput in tokens/s on one Hopper 80G with 15 draft tokens per step.

| Input tokens | xInfer prefill | Strata prefill | xInfer decode | Strata decode |
|---:|---:|---:|---:|---:|
| 1,024 | **5,094.5 (+29.1%)** | 3,946.3 | **210.08 (+1.2%)** | 207.67 |
| 4,096 | **5,801.7 (+8.0%)** | 5,370.1 | **217.39 (+5.0%)** | 206.99 |
| 8,192 | **5,622.5 (+4.6%)** | 5,372.7 | **173.03 (+18.9%)** | 145.49 |
| 15,872 | **5,486.4 (+6.1%)** | 5,169.7 | **210.16 (+1.8%)** | 206.49 |

[Setup and full comparison](docs/speculative_decoding.md#muse-glimmer-on-cuda)

---

### 🧩 MoE Expert Offloading

MoE expert offloading is supported on CUDA only. Run a large MoE model with expert weights offloaded to host RAM. The value is a fraction: `0.2` keeps 20% of each layer's experts on the GPU; `auto` selects the cache size automatically. Tensor parallelism requires NCCL.

```bash
XINFER_MOE_OFFLOAD=0.2 xinfer \
  --m Qwen/Qwen3.5-35B-A3B-FP8 --d 0,1 --agent
```

See the [MoE expert offloading guide](docs/moe_offload.md) for configuration and TP details. DeepSeek V4.1 has its own [automatic expert cache and VRAM budget](docs/deepseek41.md#memory-budgets).

---

## 🧠 Supported Models

* ✅ LLaMa (LLaMa2, LLaMa3, **LLaMa4**, IQuest-Coder)
* ✅ Qwen (Qwen2, Qwen3)
* ✅ Qwen2/Qwen3 MoE
* ✅ Qwen3 Next
* ✅ Qwen3.5/3.6/3.8 Dense/MoE (27B, 35B, 122B, 397B, Multimodal model)
* ✅ Qwen3.8-Next
* ✅ Qwen4 (Dense/MoE, 27B, 35B, QSA attention, and PLE)
* ✅ **Tencent Hy4.1 Flash** (text and images, BF16 Safetensors, sparse MLA and memory-mapped Engram tables)
* ✅ [Neutrino-2](docs/neutrino2.md) (CUDA and Metal, text generation with native FERMV510 server weights)
* ✅ Muse-Glimmer-1.5-30B (text and images, Safetensors and GGUF)
* ✅ Mistral v1, v2
* ✅ Mistral-3-VL Reasoning (3B, 8B, 14B, Multimodal model)
* ✅ GLM4 (0414)
* ✅ GLM4 MoE (4.6/4.7)
* ✅ GLM4.7 Flash
* ✅ GLM 5.2 (DeepSeek V3.2 DSA architecture)
* ✅ DeepSeek V3/R1/V3.2
* ✅ **[DeepSeek V4.1 Flash](docs/deepseek41.md)** (DSpark-3, expert weight offloading, 1-bit and 2-bit GGUF)
* ✅ Phi3 / Phi4 (Phi-3, Phi-4, Phi-4-mini, etc.)
* ✅ Gemma3/**Gemma4** (Multimodal model)
* ✅ Qwen3-VL (Dense, Multimodal model)
* ✅ MiroThinker-v1.5 (30B, 235B)

**Formats:** Safetensors (BF16, `FP8-blockwise`, GPTQ, AWQ, MXFP4, `NVFP4`) | GGUF (supported types depend on the model) | `ISQ` (on-the-fly quantization)

### 🗜️ KV Cache Compression

Add `--kvcache-dtype` to compress KV cache and extend context length:

| Flag (`--kvcache-dtype`) | Compression | Quality | GPU Requirement |
|---|---|---|---|
| _(default)_ | 1× (BF16) | Baseline | All |
| `fp8` | **2×** | Near-lossless | SM70+ / Apple M1 |
| `turbo8` | **2.6×** | 79–100% throughput | SM70+ / Apple M1|
| `turbo4` | **3.7×** | Best balance | SM70+ / Apple M1|
| `turbo3` | **4.7×** | Max compression | SM70+ |

## 📈 Performance

> Tested on **V100-32G**, **A100-40G**, **Hopper-80G** and **RTX 5090**

| Model | Format | Size | Decoding Speed |
|---|---|---|---|
| **[DeepSeek V4.1 Flash](#deepseek41)** | GGUF IQ1_M + FP8 Engram | [763B (MoE)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | **75.80** tokens/s (DSpark-3 off), **149.49** tokens/s (DSpark-3 on) · **80 GB Hopper** |
| Ministral-3-3B (**Multimodal**) | ISQ (BF16→Q4K) | 3B | **257.93** tokens/s (**Hopper**) |
| Qwen3-VL-8B-Instruct (**Multimodal**) | Q8_0 | 8B | **112.51** tokens/s |
| **Qwen3-30B-A3B** | NVFP4 | **30B (MoE)** | **197.29** tokens/s (**RTX 5090**), **72.86** tokens/s (**V100, Software FP4**) |
| **Qwen3-Next-80B** | AWQ | **80B (MoE)** | **90** tokens/s (**Hopper**) |
| **Qwen3.5/3.6/3.8 27B** (**Multimodal**) | Q4_K_M/IQ4, FP8 | **27B (Dense)** | **68.88** tokens/s (Q4_K_M), **52.37** tokens/s (FP8) · **Qwen3.8, Hopper** |
| **Qwen3.6-35B-A3B** (**Multimodal**) | FP8 | **35B (MoE)** | **151.84** tokens/s (**Hopper**) |
| **Qwen4-35B-A3B-FP8** | FP8 MoE + FP8 PLE (host RAM) | **35B (3B active)** | **119.74** tokens/s (**Hopper**) |
| **Muse-Glimmer-1.5-30B** | GGUF UD-IQ3_XXS | **30B (Dense)** | **73.38** tokens/s (**Hopper**) |
| **GLM4.7 Flash** | NVFP4 | **30B (MoE)** | **103.00** tokens/s (**Hopper, Software FP4**) |
| **Gemma4-31B** | ISQ (BF16→Q4K) | **31B (Dense)** | **41.60** tokens/s (**Hopper**) |
| **Gemma4-26B-A4B** | NVFP4 | **26B (MoE)** | **137.23** tokens/s (**RTX 5090**), **88.50** tokens/s (**Hopper, Software FP4**) |
| **MiniMax-M2.5** | NVFP4 | **229B (MoE)** | **64.50** tokens/s (**Hopper, Software FP4, TP=2**) |

<details>
<summary><b>Apple Silicon (M4)</b></summary>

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

Throughput covers decode across the entire batch. [M4 benchmark setup](docs/performance.md#metal-decode-benchmark)

</details>

[Full benchmarks →](docs/performance.md)

---

## 📘 Usage
> For **Python installation**, running model with `python3 -m xinfer.server` 

> For Docker builds, refer to [**Run xInfer in Docker →**](docs/docker.md)

### Running Models

The inference API binds to `0.0.0.0:8000` by default in all server modes. With `--agent`, Chat UI uses port 8001 and Agent UI uses port 8002. Changing `--port` moves the two UIs to the next two ports. The workspace token protects Agent UI only. Restrict API and chat access to trusted networks. Use `--server 127.0.0.1` for a local-only API.

Use the workspace to review Git changes, pair remote executors and inspect inference statistics and logs. In **Settings**, restart or stop the server, browse the Hugging Face cache, add local model cache folders and switch models based on GPU capacity and availability. See the [workspace guide](docs/agent.md).

```bash
# FP8 model (SM90+ with CUTLASS) and agent workspace
xinfer --m Qwen/Qwen3.6-27B-FP8 --agent

# Qwen4-35B-A3B-FP8 (text inference; PLE defaults to host RAM, about 19.1 GiB)
# Allow up to four active requests to be batched together
xinfer --m /data/Qwen4-35B-A3B-FP8 --agent --max-num-seqs 4

xinfer --m unsloth/Qwen4-35B-A3B-GGUF --agent

# Optional: avoid eagerly copying the PLE table into RAM; accessed pages use OS page cache
XINFER_QWEN4_PLE_STORAGE=mmap xinfer --m /data/Qwen4-35B-A3B-FP8 --agent

# Unquantized Safetensors (multi-GPU)
xinfer --d 0,1 --m Qwen/Qwen3-30B-A3B-Instruct-2507 --kvcache-dtype fp8

# Tencent Hy4.1 Flash (BF16, text and images). Adjust the GPU list to your setup.
# Keep the default KV cache type and omit --isq. Engram tables are memory-mapped from the checkpoint.
xinfer --d 0,1,2,3,4,5,6,7 --m /path/Hy4.1-flash --agent

# ISQ on-the-fly quantization
xinfer --m Qwen/Qwen3.6-35B-A3B --isq q4k

# NVFP4 model
xinfer --m unsloth/Qwen3.6-27B-NVFP4

# MXFP4
xinfer --m olka-fi/Qwen3.5-4B-MXFP4

# GGUF model (4-bit KvCache)
xinfer --m unsloth/Qwen3.5-27B-GGUF --f Qwen3.5-27B-Q4_K_M.gguf --kvcache-dtype turbo4

# Multi-shard 5.2 GGUF (auto-detected from HF subfolder)
xinfer --d 0,1,2,3 --m unsloth/Qwen3.5-122B-A10B-GGUF --f Q3_K_M --kvcache-dtype fp8

# FP8 on Metal
xinfer --m Qwen/Qwen3.5-4B-FP8

# Gemma4 26B (NVFP4)
xinfer --m unsloth/gemma-4-26b-a4b-it-NVFP4

# MLA model (GLM4.7 Flash)
xinfer --m GadflyII/GLM-4.7-Flash-NVFP4

# Interactive CLI chat
xinfer --i --m unsloth/Qwen3.5-27B-GGUF --f Qwen3.5-27B-Q4_K_M.gguf

# Faster GDN prefill on Hopper with slight precision loss
SM90_LOWER_PRECISION_GDN_PREFILL=1 xinfer --m Qwen/Qwen3.5-35B-A3B-FP8

# AWQ (pack-quantized)
xinfer --m cyankiwi/Qwen3-Coder-Next-AWQ-4bit

# MultiNode: GLM 5.2 (DeepSeek V3.2 architecture, FP8)
# Master node
xinfer --d 0,1,2,3,4,5,6,7 --m zai-org/GLM-5.2-FP8 --num-nodes 2 --node-rank 0 --master-addr 192.168.xxx.xxx
# Other node(s)
xinfer --d 0,1,2,3,4,5,6,7 --m zai-org/GLM-5.2-FP8 --num-nodes 2 --node-rank 1 --master-addr 192.168.xxx.xxx
```

<details>
<summary><b>ISQ (on-the-fly quantization) + KV cache compression</b></summary>

```bash
# ISQ Q4K + FP8 KV cache
xinfer --m Qwen/Qwen3.6-35B-A3B --isq q4k --kvcache-dtype fp8

# ISQ Q4K + TurboQuant KV cache
xinfer --m Qwen/Qwen3.6-35B-A3B --isq q4k --kvcache-dtype turbo4

# Metal ISQ
xinfer --m /path/Qwen3-4B --isq q6k
```

</details>

<details>
<summary><b>GGUF models</b></summary>

```bash
# Multi-GPU GGUF (model ID + subfolder)
xinfer --d 0,1,2,3 --m unsloth/Qwen3.5-122B-A10B-GGUF --f Q3_K_M

# Remote GGUF — single-file model
xinfer --m unsloth/Qwen3.5-27B-GGUF --f Qwen3.5-27B-Q4_K_M.gguf

# Local GGUF file (direct path)
xinfer --d 0,1 --m /path/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf

# Muse Glimmer text inference on one CUDA GPU
xinfer --m /path/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf

# Local GGUF folder
xinfer --d 0,1,2,3 --m /path/to/Qwen3.5-122B-A10B-GGUF/Q3_K_M
```

</details>

<details>
<summary><b>TurboQuant KV cache (2–4 bit)</b></summary>

```bash
# turbo4: 4-bit K+V — 3.7× compression, best tradeoff
xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo4

# turbo3: 3-bit K + 4-bit V — 4.7× compression
xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo3

# turbo8: FP8 K + 4-bit V — 2.6× compression, highest quality
xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo8

# 35B MoE (NVFP4 + turbo4) — fits on single 24 GB GPU
xinfer --m unsloth/Qwen3.6-35B-A3B-NVFP4 --kvcache-dtype turbo4

# 30B MoE (GGUF Q4_K_M + turbo4) — consumer GPU
xinfer --m unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF \
  --f Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf --kvcache-dtype turbo4
```

</details>

<details>
<summary><b>Multimodal models (Qwen3-VL, Gemma4, Mistral3-VL)</b></summary>

```bash
# Upload images via built-in Chat UI or send image_url in API requests

# Qwen3.6 35B MoE (FP8, multimodal)
xinfer --m Qwen/Qwen3.6-35B-A3B-FP8 --agent

# Qwen3-VL 8B (GGUF)
xinfer --m unsloth/Qwen3-VL-8B-Instruct-GGUF --f Qwen3-VL-8B-Instruct-Q8_0.gguf --agent

# Gemma4 26B MoE (NVFP4, multimodal)
xinfer --m unsloth/gemma-4-26b-a4b-it-NVFP4 --agent

# Mistral-3 VL 3B (BF16, multimodal)
xinfer --m mistralai/Ministral-3-3B --agent
```

</details>

### Select a LoRA adapter per request

```bash
xinfer --m /data/Qwen4-35B-A3B-FP8 --server \
  --lora terse=Shockem/Qwen4-35b-A3B-Terse-Coder-LoRA
```

Set `model` to `Qwen4-35B-A3B-FP8:terse` to use the adapter, or omit `:terse` to use the base model. Repeat `--lora NAME=SOURCE` to load more adapters. Each request in a batch can select a different adapter. See [LoRA and Python examples](docs/lora.md).

---

## 📘 Build from source code

For native Windows x64, follow the [single-GPU CUDA build guide](docs/windows.md). Use MSVC and select the features for your GeForce GPU.

**Option 1 — Cargo**
```bash
# Prerequisites: Rust compiler, CUDA Toolkit (optional) or Metal Xcode command line tool
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
sudo apt-get install -y git build-essential

export XINFER_REPO="https://github.com/guoqingbao/xinfer"
# MacOS/Metal: replace features to `metal`
# SM_70/SM_75 (e.g., V100): remove `flashinfer` and `cutlass` features
cargo install --git $XINFER_REPO xinfer --features cuda,nccl,flashinfer,cutlass
```

**Option 2 — Docker**
```bash
# Turing/V100 (sm_70/sm_75): remove `flashinfer` and `cutlass` features
./build_docker.sh "cuda,nccl,flashinfer,cutlass"
```

See [Docker guide →](docs/docker.md)


<details>
<summary><b>Build Python wheel from source</b></summary>

```bash
pip install maturin maturin[patchelf]

# FlashInfer backend (SM80+)
./build.sh --release --features cuda,nccl,flashinfer,cutlass,python

# Flash Attention backend
./build.sh --release --features cuda,nccl,flashattn,cutlass,python

# macOS Metal
maturin build --release --features metal,python

# Install
pip install target/wheels/xinfer*.whl --force-reinstall
```

</details>

See [more Python examples →](python/ReadMe.md)

---

## 🌐 Multi-Node Tensor Parallelism

Distribute inference across multiple machines using TCP-based NCCL bootstrap. No MPI required.

```bash
# Node 0 (master, 192.168.1.100): scheduler + API
xinfer --d 0,1,2,3 --m /data/DeepSeek-R1/ \
  --num-nodes 2 --node-rank 0 --master-addr 192.168.1.100 --agent

# Node 1 (worker, 192.168.1.101): forward-only daemon
xinfer --d 0,1,2,3 --m /data/DeepSeek-R1/ \
  --num-nodes 2 --node-rank 1 --master-addr 192.168.1.100
```

All nodes must have model weights locally and be TCP-reachable on `--master-port` (default 29500). See [Get Started](docs/get_started.md) for details.

---

## 🔀 Prefill-Decode Disaggregation

Split prefill (prompt processing) and decode (token generation) across GPUs or machines. Eliminates decode stalls during long-context prefilling. PD Server and PD Client must use **same** KvCache type (`--kvcache-dtype`). API request(s) must send to PD Client and the PD Server only process internal prefill requests sent from PD Client.

| Mode | Config | Use Case |
|---|---|---|
| Local IPC | _(default, no flag)_ | Same machine, CUDA |
| File IPC | `--pd-url file:///path` | Docker containers, shared volume |
| Remote TCP | `--pd-url tcp://host:port` | Different machines |

**Local IPC** (multirank)
```bash
# PD Server (prefill GPU, default port 7000)
xinfer --d 0,1 --m Qwen/Qwen3-30B-A3B-Instruct-2507 --pd-server

# PD Client (decode GPU + API)
xinfer --d 2,3 --m /path/Qwen3-30B-A3B-Instruct-2507 --isq q4k --agent --port 8000 --pd-client
```

**Multinode** (tcp mode)
```bash
# Server machine (192.168.1.100)
xinfer --d 0,1 --m Qwen/... --pd-server --pd-url tcp://0.0.0.0:8100

# Client machine
xinfer --d 0,1 --m /path/... --pd-client --pd-url tcp://192.168.1.100:8100 --agent --port 8000
```

> Metal/macOS requires `--pd-url` (no LocalIPC support).

<details>
<summary><b>Multi-container (file:// mode)</b></summary>

```bash
mkdir -p /tmp/pd-sockets

# Server container
docker run --gpus '"device=0,1"' -v /tmp/pd-sockets:/sockets ...
xinfer --d 0,1 --m Qwen/... --pd-server --pd-url file:///sockets

# Client container
docker run --gpus '"device=2,3"' -v /tmp/pd-sockets:/sockets ...
xinfer --d 0,1 --m /path/... --pd-client --pd-url file:///sockets --agent --port 8000
```

</details>

---

## 🔌 MCP Tool Calling

```bash
xinfer --m unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF \
  --f Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf --agent --mcp-config ./mcp.json
```

[MCP documentation →](docs/mcp_tool_calling.md)

---

## 🔌 Structured Outputs & Guided Decoding

Constraint-based generation via llguidance — JSON Schema, regex, Lark grammars, choice lists.

```bash
# Enable structured outputs and tool grammar
xinfer --m Qwen/Qwen3.6-27B-FP8 --agent --enable-tool-grammar
```

[Structured outputs documentation →](docs/guided_decoding.md)

---

## 📚 Documentation

| Guide | Description |
|---|---|
| [Get Started](docs/get_started.md) | Build, run, and configure |
| [Docker](docs/docker.md) | Container builds and deployment |
| [Performance](docs/performance.md) | Full benchmark tables |
| [Prefix Cache](docs/prefix-cache.md) | Automatic KV cache reuse |
| [Multimodal](docs/multimodal.md) | Vision-language models |
| [Embedding](docs/embeddings.md) | Text embedding API |
| [Tokenizer API](docs/tokenizer_api.md) | Tokenize / detokenize endpoints |
| [Tool Parsing](docs/tool_parsing.md) | Tool call detection and parsing |
| [MCP Integration](docs/mcp_tool_calling.md) | Model Context Protocol |
| [Guided Decoding](docs/guided_decoding.md) | Structured outputs |
| [Rust Crate](docs/rust_crate.md) | Use as a library |
| [Add a Model](docs/add_model.md) | Port a new architecture (AI-assisted) |
| [Test a Model](docs/test_model.md) | Validate model quality (AI-assisted) |
| [CUDA Precision Probes](docs/precision_probes.md) | Isolate CUDA kernel precision problems |

**Using Agents under xInfer backend:** [xbot](docs/xbot.md) · [OpenCode](docs/opencode.md) · [Kilo Code](docs/kilocode.md) · [Claude Code](docs/claude_code.md) · [Goose](docs/goose.md)

---

## ⚙️ CLI Reference

| Flag | Description |
|---|---|
| `--m` | Model source: HuggingFace model ID, local Safetensors directory, local GGUF file, or local folder containing GGUF files |
| `--w` | Legacy alias for local Safetensors directory; prefer `--m <local_dir>` |
| `--f` | Local GGUF file alone, or a filename, subfolder or quantization under `--m`. |
| `--mmproj` | Vision projector GGUF name or path. Use `none` to skip. DeepSeek V4.1 runs text only. |
| `--refresh-gguf` | Check the Hub listing even when a matching snapshot is cached. |
| `--d` | Device IDs (e.g. `--d 0,1`) |
| `--agent` | Start the inference API, Chat UI and token-protected agent workspace |
| `--agent-root` | Initial workspace and optional shared executor root. Defaults to the current directory |
| `--agent-bind` | Workspace IPv4 bind address. Defaults to `0.0.0.0` |
| `--agent-data` | Separate profile outside all projects. By default, the Workspaces sidebar remembers folders and sessions across ports |
| `--ui-server` | Start the API and Chat UI only |
| `--server` | API server. Bare: `0.0.0.0:8000`; or `host[:port]`, `file:///path`, `socket:///path`, `unix:///path` |
| `--i` | Interactive CLI chat |
| `--isq` | On-the-fly quantization: `q2k`, `q3k`, `q4k`, `q5k`, `q6k`, `q8_0`, `w2` / `moe_w2` |
| `--kvcache-dtype` | KV cache quantization: `fp8`, `turbo8`, `turbo4`, `turbo3` |
| `--max-num-seqs` | Max concurrent requests (default: 32, macOS: 8) |
| `--max-tokens` | Max tokens per response (default: 16384) |
| `--kv-fraction` | GPU memory fraction for KV cache |
| `--cpu-mem-fold` | CPU swap memory ratio (default: 0.5) |
| `--pd-server` | Run as PD prefill server |
| `--pd-client` | Run as PD decode client |
| `--pd-url` | PD connection URL (`tcp://`, `http://`, `file://`) |
| `--disable-prefix-cache` | Disable prefix caching |
| `--prefix-cache-max-tokens` | Cap prefix cache size |
| `--prefill-chunk-size` | Cap prefill chunk size (default: CUDA 8K, Metal: 4k) |
| `--disable-cuda-graph` | Disable CUDA graph capture |
| `--yarn-scaling-factor` | YARN RoPE context extension factor |
| `--temperature` | Sampling temperature (0–1) |
| `--top-k` / `--top-p` | Top-k / nucleus sampling |
| `--presence-penalty` | Penalize repeated tokens (−2 to 2) |
| `--frequency-penalty` | Penalize frequent tokens (−2 to 2) |
| `--mcp-config` | MCP servers JSON config |
| `--mcp-command` / `--mcp-args` | Single MCP server command + args |
| `--ngram` | Engram GGUF file or original weights directory for [DeepSeek V4.1](docs/deepseek41.md#gguf-setup). |
| `--ngram-cache-mib` | Engram host cache in MiB. Defaults to 20% of available RAM. Use `-1` to preload all weights or `0` to disable the cache. |
| `--num-speculative-tokens` | Maximum draft tokens per step for built-in MTP, DFlash2 or DSpark-3 (1–5). |
| [`--lora NAME=SOURCE`](docs/lora.md) | Register a named PEFT adapter. Repeat for multiple adapters and select each request with `BASE:NAME`. |
| `--draft-model` | DSpark-3 GGUF filename, local path or official directory for DeepSeek V4.1. Other supported models accept a DFlash2 Hugging Face ID or local directory. |

### Environment Variables

| Variable | Description |
|---|---|
| `XINFER_NVFP4_FORCE_LUT=1` | Force software NVFP4 decode to use the LUT-based dequantization path (higher precision) instead of hardware FP4 intrinsics on Blackwell (SM100+). Useful when decode precision matters more than peak throughput. |
| `XINFER_V4_VRAM_MIB` | [DeepSeek V4.1 model VRAM budget](docs/deepseek41.md#memory-budgets) in MiB. Defaults to automatic sizing. |
| `XINFER_V4_NGRAM_GPU_CACHE_MIB` | [Engram GPU cache](docs/deepseek41.md#engram-cache) in MiB. Defaults to `500` for one sequence. |
| `XINFER_V4_DEMAND_EXPERTS` | Set to `1` to read missing V4.1 expert banks from storage on demand. |
| `XINFER_SSE_BUFFER_SIZE=256` | Size of the bounded SSE streaming buffer per client connection (default: 256). Increase for slow network proxies or high-throughput models. |
| `XINFER_QWEN4_PLE_STORAGE=ram` | Qwen4 PLE storage mode. Default `ram` eagerly loads the 19.07 GiB FP8 table into host RAM; set to `mmap` to use demand-paged safetensors-backed storage instead. |
| `SM90_LOWER_PRECISION_GDN_PREFILL=1` | Enable the FlashInfer SM90 persistent kernel for GatedDeltaNet (GDN) prefill on Hopper GPUs (SM90). Delivers faster prefill speedup for Qwen3.5/3.6, with a slight precision trade-off. |

**Example (Blackwell with high-precision NVFP4 decode):**
```bash
XINFER_NVFP4_FORCE_LUT=1 xinfer --m nvidia/Qwen3-30B-A3B-FP4 --agent
```

**Example (Hopper with faster GDN prefill):**
```bash
SM90_LOWER_PRECISION_GDN_PREFILL=1 xinfer --m Qwen/Qwen3.5-35B-A3B-FP8 --agent
```

---

## 🛠️ Roadmap

* [x] Batched inference (Metal)
* [x] GGUF format support
* [x] FlashAttention (CUDA)
* [x] CUDA Graph
* [x] OpenAI-compatible API (streaming support)
* [x] Continuous batching
* [x] Multi-gpu inference (Safetensors, GPTQ, AWQ, GGUF)
* [x] Multi-node tensor parallelism (TCP-based NCCL bootstrap, no MPI required)
* [x] Speedup prompt processing on Metal/macOS
* [x] Chunked Prefill
* [x] Prefix cache (available on `CUDA` when `prefix-cache` enabled)
* [x] Model loading from hugginface hub
* [ ] Model loading from ModelScope (China)
* [x] Prefix cache for Metal/macOS
* [x] FP8 KV Cache (CUDA, all backends including FlashInfer on SM80+)
* [x] FP8 KV Cache (Metal)
* [x] FP8 KV Cache (with FlashInfer, SM80+)
* [x] TurboQuant KV Cache (2-4 bit compression with WHT rotation)
* [x] FP8 Models (CUDA: MoE, Dense; Metal: Dense)
* [x] GLM 5.2 (DeepSeek V3.2 + DSA)
* [x] DeepSeek V4.1 Flash text inference on CUDA and Metal with paged KV and expert offloading
* [ ] Additional model support (Kimi K2, etc.)
* [x] CPU KV Cache Offloading
* [x] Prefill-decode Disaggregation (CUDA)
* [x] Prefill-decode Disaggregation (Metal)
* [x] Built-in coding workspace, chat and inference dashboard
* [x] Embedding API
* [x] Tokenize/Detokenize API
* [x] MCP Integration & Tool Calling
* [x] Prefix Caching
* [x] Claude/Anthropic-compatible API Server
* [x] Support CUDA 13
* [x] **Support FlashInfer backend**
* [x] **Support DeepGEMM backend (Hopper)**
* [x] **MXFP4/NVFP4 Model Support**
* [x] **Support Turboquant (4-bit, 3-bit) KvCache**
* [ ] TentorRT-LLM
* [x] **Multi-token Prediction (MTP) & DFlash2 speculative decoding**

---

## 📚 References

- [Candle-vLLM](https://github.com/EricLBuehler/candle-vllm)
- Python nano-vllm

## Star History

<a href="https://www.star-history.com/?repos=guoqingbao%2Fxinfer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=guoqingbao/xinfer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=guoqingbao/xinfer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=guoqingbao/xinfer&type=date&legend=top-left" />
 </picture>
</a>

**Like this project? Give it a ⭐ and contribute!**
