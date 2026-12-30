<p align="center">
  <img src="logo.svg" alt="xInfer" width="400"><br>
  <b>纯 Rust 实现的极速 LLM 推理引擎。</b>无需 PyTorch，无需 Python 运行时，开箱即用。<br>
  <a href="./ReadMe.md">English</a> | <a href="./ReadMe-CN.md">简体中文</a>
</p>

---

## ✨ 为什么选择 xInfer？

| | 特性 | 详情 |
|---|---|---|
| **0️⃣** | 零 Python 依赖 | 纯 Rust 后端 — 不需要 PyTorch 或 CUDA Python 绑定 |
| **⚡** | 极致性能 | 单张 H800 上的 [DeepSeek V4.1 Flash](#deepseek41)（IQ1_M，4K 输入）计数测试中，xInfer 的预填充吞吐量比 Strata 高 **63%**，解码吞吐量高 **20%**。开启 DSpark-3 后解码达 **149.49 tok/s**。消费级 GPU 上 `30B+` 模型解码可达 **197 tok/s**。 |
| **🪶** | 极简内核 | 核心调度 + 注意力逻辑仅 **< 5000 行** Rust 代码 |
| **🌍** | 跨平台 | CUDA（Linux/Windows）、Metal（macOS），统一二进制，统一 API |
| **🏭** | 生产就绪 | OpenAI/Anthropic 兼容 API、内置编程智能体、聊天和服务监控、MCP 工具调用、结构化输出、Embedding + 分词器端点、MTP |
| **🗜️** | 极致 KV 压缩 | TurboQuant（`2–4 位` KV 缓存）以极小的质量损失将上下文扩展至 **4.3 倍**。单卡 24/32 GB GPU 即可运行 `30B+` MoE 模型并支持**百万级上下文** |
| **🔥** | V100 + NVFP4 | 业界首创：V100 上运行 NVFP4 + 低位 KV 缓存推理 — 无需硬件 FP4，旧 GPU 重获新生 |
| **🐍** | 轻量 Python 绑定 | 需要 Python 入口时可选 PyO3 wheel 包 |

---

## 🚀 快速开始

### 📦 安装

**Linux 和 macOS**

**方式 1 — 安装 DEB 或 Python包**
```bash
curl -sSL https://guoqingbao.github.io/xinfer/install.sh | bash
```

**方式 2 — npm**
```bash
npm install -g xinfer-ai --allow-scripts=xinfer-ai
```
install.sh 和 npm 会自动检测 GPU 的 CUDA 计算能力并下载对应的预编译二进制文件。

**Windows x64（PowerShell）**

```powershell
irm https://guoqingbao.github.io/xinfer/install.ps1 | iex
```

[Windows 安装脚本](docs/windows.md) 根据 GPU 0 的计算能力选择对应的 GeForce 版本，校验 ZIP 后安装命令行程序和 CUDA 运行库。请先安装兼容 CUDA 13 的 NVIDIA 驱动和 x64 Visual C++ 可再发行组件。

---

### ▶️ 运行

在可信项目目录中运行以下示例，或用 `--agent-root` 指定项目路径。[`--agent`](docs/agent.md) 同时启动推理 API、聊天界面和智能体工作区。打开终端中 Chat UI 下方高亮显示的 **Agent UI** 链接。三个服务默认都监听所有 IPv4 接口。持有链接中令牌的用户可使用当前系统账户执行命令。请妥善保管链接。如需仅允许本机访问工作区，请添加 `--agent-bind 127.0.0.1`。

**使用 HuggingFace 模型 ID：**
```bash
xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo4 --agent
```

**使用本地模型路径：**
```bash
xinfer --m /home/Qwen3.6-35B-A3B --d 0,1 --agent
```

**Python 包**（仅启动 API 服务时省略 `--agent`）
```bash
python3 -m xinfer.server --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo4 --agent
```

**推测解码（MTP、DSpark-3 与 DFlash2）**

内置 MTP（目标模型需包含 MTP 层）：

```bash
xinfer --m Qwen/Qwen3.5-35B-A3B --d 0,1 --agent --num-speculative-tokens 3
```

外部 DFlash2 草稿模型：

```bash
xinfer --m Qwen/Qwen3.8-... --d 0,1 --agent \
  --draft-model <dflash2-草稿-id或路径> --num-speculative-tokens 7
```

详见[推测解码指南](docs/speculative_decoding.md)。

<a id="deepseek41"></a>

### ⚡ DeepSeek V4.1 Flash · CUDA

`DeepSeek-V4.1-Flash-1017` 和 `DeepSeek-V4.1-Flash-1214` 架构相同，启动方式一致。以下示例和测试使用 1017。使用 1214 时，主模型、Engram 和 DSpark-3 均选用 1214 版本。

以下示例使用单张 32 GiB 显卡。若已[下载配套 GGUF 和配置文件](docs/deepseek41.md#download-ready-to-use-gguf-files)，可跳过导出步骤。

**可选：从官方模型导出 Engram 和 DSpark-3。** 仅需执行一次，需约 120 GB 可用磁盘空间。

```bash
python3 -m pip install numpy ml_dtypes
python3 bench/export_deepseek41.py /data/models/DeepSeek-V4.1-Flash-1017 ./flash-aux
```

**每个主模型目录只放一种量化格式。** 例如，`DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` 只放 IQ1_M 分片，其他量化版本请分目录存放。Engram 和 DSpark-3 放在 `AUX` 中。若直接下载，请将下方文件名改为实际名称，并将三个 JSON 文件放在 Engram 文件旁。

```bash
GG=/data/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
AUX=./flash-aux

XINFER_V4_VRAM_MIB=30720 xinfer --m "$GG" \
  --ngram "$AUX/engram-IQ4_NL.gguf" --ngram-cache-mib 8192 \
  --draft-model "$AUX/dspark-3.gguf" --num-speculative-tokens 5 \
  --temperature 0 --agent
```

#### DSpark-3 关闭

| 输入 | 显存 | xInfer 预填充 t/s | Strata 预填充 t/s | xInfer 解码 t/s | Strata 解码 t/s | xInfer 专家命中率 | Strata 专家命中率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 80 GB | **722.1 (+61%)** | 448.7 | **76.07 (+20%)** | 63.21 | 99.50% | **99.63%** |
| 4,096 | 80 GB | **1703.8 (+63%)** | 1048.2 | **75.80 (+20%)** | 63.29 | 99.72% | **99.87%** |
| 8,192 | 80 GB | **2076.0 (+24%)** | 1671.3 | **74.96 (+19%)** | 63.12 | 99.76% | **99.94%** |
| 15,872 | 80 GB | **2007.6 (+8.2%)** | 1856.0 | **73.31 (+17%)** | 62.66 | 99.70% | **99.92%** |
| 1,024 | 30 GB | **541.5 (+6.4%)** | 508.9 | **63.31 (+6.0%)** | 59.75 | **92.75%** | 92.37% |
| 1,024 | 15 GB | **728.3 (+8.5%)** | 671.5 | **55.38 (+12%)** | 49.56 | **81.60%** | 70.87% |

***

#### DSpark-3 开启

| 输入 | 显存 | xInfer 预填充 t/s | Strata 预填充 t/s | xInfer 解码 t/s | Strata 解码 t/s | xInfer 专家命中率 | Strata 专家命中率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 80 GB | **862.7 (+54%)** | 561.4 | **149.18 (+2.8%)** | 145.08 | 99.50% | 99.91% |
| 4,096 | 80 GB | **1690.5 (+20%)** | 1414.4 | **149.49 (+3.2%)** | 144.84 | 99.66% | 99.93% |
| 1,024 | 30 GB | **723.7 (+70%)** | 424.7 | 133.82 (-4.7%) | **140.38** | 96.50% | 88.45% |
| 1,024 | 15 GB | **723.2 (+9.2%)** | 662.4 | **105.22 (+6.3%)** | 99.02 | 74.45% | 55.64% |

#### 运行参数与测试说明

启动后打开终端打印的 **Agent UI** 私密链接。请勿分享该链接。

| 参数 | 用法 |
|---|---|
| `--ngram` | GGUF 主模型必填。指定 Engram GGUF 文件或包含原始 Engram 权重的目录。 |
| `--ngram-cache-mib` | Engram 占用的主机内存预算。`8192` 为 8 GiB，默认 `2048`，`0` 关闭主机行缓存。 |
| `--draft-model` | 可选。指定匹配的 DSpark-3 GGUF 文件或官方模型目录，默认每步最多提议 5 个 token。 |
| `XINFER_V4_VRAM_MIB` | 模型显存预算，单位为 MiB。`30720` 为 30 GiB，需另留 CUDA 开销。省略时自动分配。 |
| `XINFER_V4_NGRAM_GPU_CACHE_MIB` | 单序列时的 Engram 显存缓存。默认 `500` MiB，设为 `0` 可关闭。计入模型显存预算。 |

**xInfer 会自动预热 Engram 缓存。** 首次预填充会按需从磁盘读取数据。增大 CPU 缓存可减少后续请求的重复读取，尤其适合多轮对话。详见[缓存大小选择](docs/deepseek41.md#engram-cache)、[低显存设置](docs/deepseek41.md#memory-budgets)和[官方 MXFP4 用法](docs/deepseek41.md#official-model)。

**单张 H800 · IQ1_M · 每层选 6 个专家 · 贪心计数 · 输出 512 token · 关闭前缀缓存**

测试使用官方 FP8 Engram，上方示例使用 IQ4_NL。括号内为 xInfer 相对 Strata 的吞吐量变化。开启 DSpark 时，xInfer 统计主模型专家命中率，Strata 同时计入草稿模型。[测试设置](docs/deepseek41.md#benchmarks)


---

### 🧩 MoE 专家卸载

MoE 专家卸载仅支持 CUDA。将大型 MoE 模型的专家权重卸载到主机内存。该值使用比例表示：`0.2` 表示每层 20% 的专家保留在 GPU，`auto` 表示自动选择缓存大小。张量并行需要 NCCL。

```bash
XINFER_MOE_OFFLOAD=0.2 xinfer \
  --m Qwen/Qwen3.5-35B-A3B-FP8 --d 0,1 --agent
```

配置选项和 TP 详情请参阅 [MoE 专家卸载指南](docs/moe_offload.md)。DeepSeek V4.1 使用独立的[自动专家缓存及显存预算](docs/deepseek41.md#memory-budgets)。

---

## 🧠 支持的模型

* ✅ LLaMa 系列（LLaMa2、LLaMa3、**LLaMa4**、IQuest-Coder）
* ✅ Qwen 系列（Qwen2、Qwen3）
* ✅ Qwen2/Qwen3 MoE 系列
* ✅ Qwen3-Next 系列
* ✅ Qwen3.5/3.6/3.8 Dense/MoE 系列（27B、35B、122B、397B、多模态）
* ✅ Qwen3.8-Next 系列
* ✅ Qwen4（Dense/MoE系列、27B、35B, QSA 注意力和 PLE）
* ✅ **腾讯混元 Hy4.1 Flash**（文本和图像，支持 BF16 Safetensors、稀疏 MLA 和 Engram 嵌入表内存映射）
* ✅ [Neutrino-2](docs/neutrino2.md)（CUDA 和 Metal，使用原生 FERMV510 服务端权重进行文本生成）
* ✅ Muse-Glimmer-1.5-30B（文本和图像，支持 Safetensors 和 GGUF）
* ✅ Mistral v1、v2
* ✅ Mistral-3-VL Reasoning（3B、8B、14B、多模态）
* ✅ GLM4（0414 版本）
* ✅ GLM4 MoE（4.6/4.7）
* ✅ GLM4.7 Flash
* ✅ GLM 5.2（DeepSeek V3.2 DSA 架构）
* ✅ DeepSeek V3/R1/V3.2
* ✅ **[DeepSeek V4.1 Flash](docs/deepseek41.md)**（DSpark-3 推测解码、专家权重卸载、1 位和 2 位 GGUF）
* ✅ Phi3 / Phi4（Phi-3、Phi-4、Phi-4-mini 等）
* ✅ Gemma3/**Gemma4**（多模态）
* ✅ Qwen3-VL（Dense、多模态）
* ✅ MiroThinker-v1.5（30B、235B）

**格式：** Safetensors（BF16、`FP8-blockwise`、GPTQ、AWQ、MXFP4、`NVFP4`）| GGUF（支持的量化类型取决于模型）| `ISQ`（即时量化）

### 🗜️ KV 缓存压缩

添加 `--kvcache-dtype` 参数压缩 KV 缓存，扩展上下文长度：

| 参数（`--kvcache-dtype`） | 压缩比 | 质量 | GPU 要求 |
|---|---|---|---|
| _（默认）_ | 1×（BF16） | 基线 | 全部 |
| `fp8` | **2×** | 近无损 | SM70+ / Apple M1 |
| `turbo8` | **2.6×** | 79–100% 基线吞吐 | SM70+ / Apple M1|
| `turbo4` | **3.7×** | 最佳平衡 | SM70+ / Apple M1|
| `turbo3` | **4.7×** | 最大压缩 | SM70+ |

## 📈 性能

> 测试平台：**V100-32G**、**A100-40G**、**Hopper-80G** 及 **RTX 5090**

| 模型 | 格式 | 大小 | 输出速度 (非MTP) |
|---|---|---|---|
| Ministral-3-3B (**多模态**) | ISQ (BF16→Q4K) | 3B | **257.93** tokens/s (**Hopper**) |
| Qwen3-VL-8B-Instruct (**多模态**) | Q8_0 | 8B | **112.51** tokens/s |
| Llama-3.1-8B | ISQ (BF16→Q4K) | 8B | **133.10** tokens/s |
| DeepSeek-R1-0528-Qwen3-8B | Q4_K_M | 8B | **161.60** tokens/s |
| GLM-4-9B-0414 | Q4_K_M | 9B | **92.10** tokens/s |
| QwQ-32B | Q4_K_M | 32B | **55.65** tokens/s |
| **Qwen3-30B-A3B** | NVFP4 | **30B (MoE)** | **197.29** tokens/s (**RTX 5090**) |
| **Qwen3-30B-A3B** | NVFP4 | **30B (MoE)** | **72.86** tokens/s (**V100, Software FP4**) |
| **Qwen3-Next-80B** | AWQ | **80B (MoE)** | **90** tokens/s (**Hopper**) |
| **Qwen3.5/3.6/3.8 27B** (**多模态**) | Q4_K_M/IQ4 | **27B (Dense)** | **68.88** tokens/s (**Qwen3.8 Q4_K_M, Hopper**) |
| **Qwen3.5/3.6/3.8 27B** | FP8 | **27B (Dense)** | **52.37** tokens/s (**Qwen3.8, Hopper**) |
| **Qwen3.6-35B-A3B** (**多模态**) | FP8 | **35B (MoE)** | **151.84** tokens/s (**Hopper**) |
| **Qwen4-35B-A3B-FP8** | FP8 MoE + FP8 PLE（主机 RAM） | **35B（激活 3B）** | **119.74** tokens/s (**Hopper**) |
| **Muse-Glimmer-1.5-30B** | GGUF UD-IQ3_XXS | **30B（稠密）** | **73.38** tokens/s (**Hopper**) |
| **GLM4.7 Flash** | NVFP4 | **30B (MoE)** | **103.00** tokens/s (**Hopper, Software FP4**) |
| **Gemma4-31B** | ISQ (BF16→Q4K) | **31B (Dense)** | **41.60** tokens/s (**Hopper**) |
| **Gemma4-26B-A4B** | NVFP4 | **26B (MoE)** | **137.23** tokens/s (**RTX 5090**), **88.50** tokens/s (**Hopper, Software FP4**) |
| **MiniMax-M2.5** | NVFP4 | **229B (MoE)** | **64.50** tokens/s (**Hopper, Software FP4, TP=2**) |

<details>
<summary><b>Apple Silicon (M4)</b></summary>

| 模型 | 并发数 | 总输出 token 数 | 解码耗时（秒） | 吞吐量（tokens/s） |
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

吞吐量按整个批次的解码速度计算，不含预填充。[M4 测试方法](docs/performance.md#metal-decode-benchmark)

</details>

[完整性能测试 →](docs/performance.md)

---

### TurboQuant KV 缓存 — 消费级 GPU 运行 30B+ 模型

TurboQuant 通过 Walsh-Hadamard 变换旋转 + 逐头 absmax 量化，将 KV 缓存压缩至 2–4 位。使用 `turbo4` 的最大上下文容量：

| 模型 | KV 预算 | BF16 | turbo4 | 提升 |
|---|---|---|---|---|
| **Qwen3.6-35B-A3B**（NVFP4） | 7 GB（24 GB GPU） | 70 万 | **270 万** | **3.9×** |
| | 15 GB（32 GB GPU） | 150 万 | **580 万** | **3.9×** |
| **Qwen3.6-27B**（FP8） | 7 GB | 11.2 万 | **43.4 万** | **3.9×** |
| | 15 GB | 24 万 | **93 万** | **3.9×** |
| **Qwen3-30B-A3B**（Q4_K_M） | 7 GB | 7.4 万 | **28.1 万** | **3.8×** |
| | 15 GB | 16 万 | **60.2 万** | **3.8×** |
| **Gemma4-26B-A4B**（NVFP4） | 7 GB | 3.2 万 | **12.5 万** | **3.9×** |
| | 15 GB | 7 万 | **27.1 万** | **3.9×** |

> 混合架构模型（Qwen3.6）全注意力层数远少于总层数，TurboQuant 压缩效果尤为显著。MLA 模型（DeepSeek、GLM4.7 Flash）请搭配 `fp8` 使用。表中 KV 预算为理论最大值，实际可用量最高为 KV 预算的 90%（`--kv-fraction 0.9`），需为运行时和批处理预留缓冲空间。

```bash
# 35B MoE 单卡 24/32 GB 即可运行
xinfer --m unsloth/Qwen3.6-35B-A3B-NVFP4 --kvcache-dtype turbo4

# FP8 精度
xinfer --m Qwen/Qwen3.6-35B-A3B-FP8 --kvcache-dtype fp8

# 27B Dense + turbo4
xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo4

# 26B Gemma4 (本地模型, 使用`--kv-fraction`选项增加kvcache占用)
xinfer --m /data/gemma-4-26B-A4B-it --agent --port 9000 --kv-fraction 0.8

# 30B MoE GGUF + turbo4
xinfer --m unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF \
  --f Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf --kvcache-dtype turbo4

# Metal/MacOS
xinfer --m unsloth/Qwen3.5-4B-GGUF --f Qwen3.5-4B-Q4_K_M.gguf
```

---

## 📘 使用方法
> **Python包安装后**请使用 `python3 -m xinfer.server` 方式运行

> Docker 内构建请参考 [**在 Docker 中运行 xInfer →**](docs/docker.md)

### 使用 DFlash2 加速 Qwen4

在 GPU 0 上使用 Qwen4-35B-A3B-FP8 和配套的 [DFlash2 草稿模型](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) 启动智能体。请将以下两个路径替换为本地模型目录。

```bash
xinfer --m /data/Qwen4-35B-A3B-FP8 --d 0 \
  --draft-model /data/Qwen4-35B-A3B-Dflash2 --agent
```

该草稿模型默认每步最多预测 7 个 token。启用 CUDA Graph 后，处理单个请求时，Qwen4 会根据草稿的置信度选择验证 2、4 或 7 个 token。如需将每步预测上限调低至 4 个 token，可添加 `--num-speculative-tokens 4`。详见[推测解码指南](docs/speculative_decoding.md)。

### 运行模型

所有服务模式下，推理 API 默认监听 `0.0.0.0:8000`。使用 `--agent` 时，Chat UI 使用端口 8001，Agent UI 使用端口 8002。可用 `--port` 修改 API 端口，两个界面分别使用其后的两个端口。工作区令牌仅保护 Agent UI。请将推理 API 和聊天界面的访问限制在可信网络内。如需仅允许本机访问推理 API，请添加 `--server 127.0.0.1`。

在智能体工作区中可以审查 Git 变更、连接远程执行器、查看推理统计和日志。在**设置**中可以重启或停止服务、浏览 Hugging Face 缓存、添加本地模型缓存目录，并根据 GPU 容量和可用显存切换模型。详见[工作区指南](docs/agent.md)。

```bash
# FP8 模型（SM90+ 需启用 CUTLASS）和智能体工作区
xinfer --m Qwen/Qwen3.6-27B-FP8 --agent

# Qwen4-35B-A3B-FP8（文本推理；PLE 默认放在主机 RAM，约需 19.1 GiB）
# 最多将四个活跃请求放入同一批次
xinfer --m /data/Qwen4-35B-A3B-FP8 --agent --max-num-seqs 4

xinfer --m unsloth/Qwen4-35B-A3B-GGUF --f UD-Q4_K_M

# 可选：不预先将整个 PLE 表复制到 RAM；访问到的数据页仍可能进入操作系统页缓存
XINFER_QWEN4_PLE_STORAGE=mmap xinfer --m /data/Qwen4-35B-A3B-FP8 --agent

# 未量化 Safetensors（多卡）
xinfer --d 0,1 --m Qwen/Qwen3-30B-A3B-Instruct-2507 --kvcache-dtype fp8

# 腾讯混元 Hy4.1 Flash（BF16，支持文本和图像），请按实际配置调整 GPU 列表。
# 保留默认 KV 缓存类型，不使用 --isq。引擎通过内存映射从权重文件读取 Engram 嵌入表。
xinfer --d 0,1,2,3,4,5,6,7 --m /path/Hy4.1-flash --agent

# ISQ 即时量化
xinfer --m Qwen/Qwen3.6-35B-A3B --isq q4k

# NVFP4 模型
xinfer --m unsloth/Qwen3.6-27B-NVFP4

# MXFP4
xinfer --m olka-fi/Qwen3.5-4B-MXFP4

# GGUF 模型（4 位 KV 缓存）
xinfer --m unsloth/Qwen3.5-27B-GGUF --f Qwen3.5-27B-Q4_K_M.gguf --kvcache-dtype turbo4

# GGUF 多分片（自动检测 HF 子文件夹）
xinfer --d 0,1,2,3 --m unsloth/Qwen3.5-122B-A10B-GGUF --f Q3_K_M --kvcache-dtype fp8

# FP8 Metal
xinfer --m Qwen/Qwen3.5-4B-FP8

# Gemma4 26B（NVFP4）
xinfer --m unsloth/gemma-4-26b-a4b-it-NVFP4

# MLA 模型（GLM4.7 Flash）
xinfer --m GadflyII/GLM-4.7-Flash-NVFP4

# 交互式 CLI 对话
xinfer --i --m unsloth/Qwen3.5-27B-GGUF --f Qwen3.5-27B-Q4_K_M.gguf

# Hopper 上加速 GDN 预填充，精度略有损失
SM90_LOWER_PRECISION_GDN_PREFILL=1 xinfer --m Qwen/Qwen3.5-35B-A3B-FP8

# AWQ (pack-quantized)
xinfer --m cyankiwi/Qwen3-Coder-Next-AWQ-4bit

# 多节点推理: GLM 5.2（DeepSeek V3.2 架构，FP8）
# 主节点
xinfer --d 0,1,2,3,4,5,6,7 --m zai-org/GLM-5.2-FP8 --num-nodes 2 --node-rank 0 --master-addr 192.168.xxx.xxx
# 次节点
xinfer --d 0,1,2,3,4,5,6,7 --m zai-org/GLM-5.2-FP8 --num-nodes 2 --node-rank 1 --master-addr 192.168.xxx.xxx
```

<details>
<summary><b>ISQ 即时量化 + KV 缓存压缩</b></summary>

```bash
# ISQ Q4K + FP8 KV 缓存
xinfer --m Qwen/Qwen3.6-35B-A3B --isq q4k --kvcache-dtype fp8

# ISQ Q4K + TurboQuant KV 缓存
xinfer --m Qwen/Qwen3.6-35B-A3B --isq q4k --kvcache-dtype turbo4

# Metal ISQ
xinfer --m /path/Qwen3-4B --isq q6k
```

</details>

<details>
<summary><b>GGUF 模型</b></summary>

```bash
# 多卡 GGUF（模型 ID + 子文件夹）
xinfer --d 0,1,2,3 --m unsloth/Qwen3.5-122B-A10B-GGUF --f Q3_K_M

# 远程 GGUF — 单文件模型
xinfer --m unsloth/Qwen3.5-27B-GGUF --f Qwen3.5-27B-Q4_K_M.gguf

# 本地 GGUF 文件（直接路径）
xinfer --d 0,1 --m /path/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf

# Muse Glimmer 文本推理（单卡 CUDA）
xinfer --m /path/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf

# 本地 GGUF 文件夹
xinfer --d 0,1,2,3 --m /path/to/Qwen3.5-122B-A10B-GGUF/Q3_K_M
```

</details>

<details>
<summary><b>TurboQuant KV 缓存（2–4 位压缩）— 详见 <a href="#turboquant-kv-缓存--消费级-gpu-运行-30b-模型">TurboQuant 专区</a></b></summary>

```bash
# turbo4: 4位 K+V — 3.7× 压缩，最佳平衡
xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo4

# turbo3: 3位 K + 4位 V — 4.7× 压缩
xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo3

# turbo8: FP8 K + 4位 V — 2.6× 压缩，最高质量
xinfer --m Qwen/Qwen3.6-27B-FP8 --kvcache-dtype turbo8

# 35B MoE（NVFP4 + turbo4）— 24 GB 单卡即可运行
xinfer --m unsloth/Qwen3.6-35B-A3B-NVFP4 --kvcache-dtype turbo4

# 30B MoE（GGUF Q4_K_M + turbo4）— 消费级 GPU
xinfer --m unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF \
  --f Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf --kvcache-dtype turbo4
```

</details>

<details>
<summary><b>多模态模型（Qwen3-VL, Gemma4, Mistral3-VL）</b></summary>

```bash
# 通过内置 Chat UI 上传图片或在 API 请求中传入 image_url

# Qwen3.6 35B MoE（FP8，多模态）
xinfer --m Qwen/Qwen3.6-35B-A3B-FP8 --agent

# Qwen3-VL 8B（GGUF）
xinfer --m unsloth/Qwen3-VL-8B-Instruct-GGUF --f Qwen3-VL-8B-Instruct-Q8_0.gguf --agent

# Gemma4 26B MoE（NVFP4，多模态）
xinfer --m unsloth/gemma-4-26b-a4b-it-NVFP4 --agent

# Mistral-3 VL 3B（BF16，多模态）
xinfer --m mistralai/Ministral-3-3B --agent
```

</details>

### 按请求选择 LoRA 适配器

```bash
xinfer --m /data/Qwen4-35B-A3B-FP8 --server \
  --lora terse=Shockem/Qwen4-35b-A3B-Terse-Coder-LoRA
```

请求中将 `model` 设为 `Qwen4-35B-A3B-FP8:terse` 即可使用适配器，去掉 `:terse` 即可使用基础模型。可重复指定 `--lora 名称=来源`，同一批次中的请求可选择不同的适配器。详见 [LoRA 与 Python 示例](docs/lora.md)。

---
## 📘 从源码编译安装

在原生 Windows x64 上，请参阅 [CUDA 单卡编译指南](docs/windows.md)，使用 MSVC 工具链并按 GeForce 显卡型号选择编译选项。

**方式 1 — Cargo**
```bash
# 依赖项: Rust 编译器、CUDA 工具链（可选）、Metal 需安装 Xcode 命令行工具（可选）
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
sudo apt-get install -y git build-essential

export XINFER_REPO="https://github.com/guoqingbao/xinfer"
# macOS/Metal：将特性替换为 `--features metal`
# SM_70/SM_75（如 V100）：去掉 `flashinfer` 和 `cutlass` 编译选项
cargo install --git $XINFER_REPO xinfer --features cuda,nccl,flashinfer,cutlass
```

**方式 2 — Docker**
```bash
# Turing/V100 (sm_70/sm_75)：去掉 `flashinfer` 和 `cutlass` 编译选项
./build_docker.sh "cuda,nccl,flashinfer,cutlass"
```

参考 [Docker 指南 →](docs/docker.md)

<details open>
<summary><b>从源码编译 Python wheel</b></summary>

```bash
pip install maturin maturin[patchelf]

# FlashInfer 后端（SM80+）
./build.sh --release --features cuda,nccl,flashinfer,cutlass,python

# Flash Attention 后端
./build.sh --release --features cuda,nccl,flashattn,cutlass,python

# macOS Metal
maturin build --release --features metal,python

# 安装
pip install target/wheels/xinfer_ai-*.whl --force-reinstall
```

</details>

---

## 🌐 多机张量并行推理

跨多台机器分布式推理，基于 TCP 的 NCCL 引导，无需 MPI。

```bash
# 节点 0（主节点，192.168.1.100）：调度器 + API 服务
xinfer --d 0,1,2,3 --m /data/DeepSeek-R1/ \
  --num-nodes 2 --node-rank 0 --master-addr 192.168.1.100 --agent

# 节点 1（工作节点，192.168.1.101）：仅执行前向推理
xinfer --d 0,1,2,3 --m /data/DeepSeek-R1/ \
  --num-nodes 2 --node-rank 1 --master-addr 192.168.1.100
```

所有节点需本地存放模型权重，并通过 TCP 连接 `--master-port`（默认 29500）。详见 [Get Started](docs/get_started.md)。

---

## 🔀 Prefill-Decode 分离（PD 分离）

将预填充（prompt 处理）和解码（token 生成）拆分到不同 GPU 或机器。消除长上下文预填充时的解码卡顿。PD 服务器与 PD 客户端必须使用相同 KvCache 数据类型（`--kvcache-dtype`）。对话请求需发送至 PD 客户端，PD 服务端只处理 PD 客户端发来的预填充请求。

| 模式 | 配置 | 适用场景 |
|---|---|---|
| 本地 IPC | _（默认，无需参数）_ | 同一机器，CUDA |
| 文件 IPC | `--pd-url file:///path` | Docker 容器，共享卷 |
| 远程 TCP | `--pd-url tcp://host:port` | 不同机器 |

**单机多卡部署**（无需指定 pd-url，默认使用 CUDA IPC）
```bash
# PD 服务器（预填充 GPU，默认端口 7000）
xinfer --d 0,1 --m Qwen/Qwen3-30B-A3B-Instruct-2507 --pd-server

# PD 客户端（解码 GPU + API 服务）
xinfer --d 2,3 --m /path/Qwen3-30B-A3B-Instruct-2507 --isq q4k --agent --port 8000 --pd-client
```

**多机部署**（tcp 模式）
```bash
# 服务器机器（192.168.1.100）
target/release/xinfer --d 0,1 --m Qwen/... --pd-server --pd-url tcp://0.0.0.0:8100

# 客户端机器
target/release/xinfer --d 0,1 --m /path/... --pd-client --pd-url tcp://192.168.1.100:8100 --agent --port 8000
```

> Metal/macOS 不支持 Local IPC，必须指定 `--pd-url`。

<details>
<summary><b>多容器部署（file:// 模式）</b></summary>

```bash
mkdir -p /tmp/pd-sockets

# 服务器容器
docker run --gpus '"device=0,1"' -v /tmp/pd-sockets:/sockets ...
target/release/xinfer --d 0,1 --m Qwen/... --pd-server --pd-url file:///sockets

# 客户端容器
docker run --gpus '"device=2,3"' -v /tmp/pd-sockets:/sockets ...
target/release/xinfer --d 0,1 --m /path/... --pd-client --pd-url file:///sockets --agent --port 8000
```

</details>

---

## 🔌 MCP 工具调用

```bash
xinfer --m unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF \
  --f Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf --agent --mcp-config ./mcp.json
```

[MCP 文档 →](docs/mcp_tool_calling.md)

---

## 🔌 结构化输出与引导解码

通过 llguidance 实现约束生成 — JSON Schema、正则表达式、Lark 语法、选项列表。

```bash
# 启用结构化输出和工具语法
xinfer --m Qwen/Qwen3.6-27B-FP8 --agent --enable-tool-grammar
```

[结构化输出文档 →](docs/guided_decoding.md)

---

## 📚 文档

| 指南 | 说明 |
|---|---|
| [快速开始](docs/get_started.md) | 编译、运行与配置 |
| [Docker](docs/docker.md) | 容器构建与部署 |
| [性能测试](docs/performance.md) | 完整性能表 |
| [前缀缓存](docs/prefix-cache.md) | 自动 KV 缓存复用 |
| [多模态](docs/multimodal.md) | 视觉语言模型 |
| [Embedding](docs/embeddings.md) | 文本嵌入 API |
| [分词器 API](docs/tokenizer_api.md) | Tokenize / Detokenize 端点 |
| [工具调用解析](docs/tool_parsing.md) | 工具调用检测与解析 |
| [MCP 集成](docs/mcp_tool_calling.md) | Model Context Protocol |
| [引导解码](docs/guided_decoding.md) | 结构化输出 |
| [Rust 库](docs/rust_crate.md) | 作为 Rust 库使用 |
| [添加模型](docs/add_model.md) | 移植新架构（AI 辅助） |
| [测试模型](docs/test_model.md) | 验证模型质量（AI 辅助） |
| [CUDA 精度探针](docs/precision_probes.md) | 定位 CUDA kernel 精度问题 |

**在 xInfer 后端下使用 Agent：** [xbot](docs/xbot.md) · [OpenCode](docs/opencode.md) · [Kilo Code](docs/kilocode.md) · [Claude Code](docs/claude_code.md) · [Goose](docs/goose.md)

---

## ⚙️ 命令行参数

| 参数 | 说明 |
|---|---|
| `--m` | 模型来源：HuggingFace 模型 ID、本地 Safetensors 目录、本地 GGUF 文件或包含 GGUF 文件的本地文件夹 |
| `--w` | 本地 Safetensors 目录的旧别名；新命令优先使用 `--m <local_dir>` |
| `--f` | 单独使用时为本地 GGUF 文件；配合 `--m <model_id>` 时为远程 GGUF 文件名 |
| `--d` | 设备 ID（如 `--d 0,1`） |
| `--agent` | 启动推理 API、Chat UI 和需要令牌的智能体工作区 |
| `--agent-root` | 初始工作区和可选的共享执行器根目录，默认为当前目录 |
| `--agent-bind` | 工作区 IPv4 监听地址，默认为 `0.0.0.0` |
| `--agent-data` | 指定独立的数据目录，必须位于所有项目之外。默认情况下，切换端口后，工作区侧栏仍保留各项目及其会话 |
| `--ui-server` | 仅启动 API 和 Chat UI |
| `--server` | API 服务器。无参数：`0.0.0.0:8000`；或 `host[:port]`、`file:///path`、`socket:///path`、`unix:///path` |
| `--i` | 交互式 CLI 对话 |
| `--isq` | 即时量化：`q2k`、`q3k`、`q4k`、`q5k`、`q6k`、`q8_0`、`w2` / `moe_w2` |
| `--kvcache-dtype` | KV 缓存量化：`fp8`、`turbo8`、`turbo4`、`turbo3` |
| `--max-num-seqs` | 最大并发请求数（默认 32，macOS 为 8） |
| `--max-tokens` | 单次最大输出 token 数（默认 16384） |
| `--kv-fraction` | GPU 显存用于 KV 缓存的比例 |
| `--cpu-mem-fold` | CPU 交换显存比例（默认 0.2） |
| `--pd-server` | 作为 PD 预填充服务器运行 |
| `--pd-client` | 作为 PD 解码客户端运行 |
| `--pd-url` | PD 连接 URL（`tcp://`、`http://`、`file://`） |
| `--disable-prefix-cache` | 禁用前缀缓存 |
| `--prefix-cache-max-tokens` | 前缀缓存大小上限 |
| `--prefill-chunk-size` | 预填充分块大小 (默认: CUDA 8K, Metal: 4k) |
| `--num-nodes` | 多机推理节点总数（默认 1） |
| `--node-rank` | 当前节点编号（0 = 主节点） |
| `--master-addr` | 主节点 IP（多机推理必填） |
| `--master-port` | NCCL 引导端口（默认 29500） |
| `--disable-cuda-graph` | 禁用 CUDA 图捕获 |
| `--yarn-scaling-factor` | YARN RoPE 上下文扩展因子 |
| `--temperature` | 采样温度（0–1） |
| `--top-k` / `--top-p` | Top-k / 核采样 |
| `--presence-penalty` | 重复惩罚（−2 到 2） |
| `--frequency-penalty` | 高频惩罚（−2 到 2） |
| `--mcp-config` | MCP 服务器 JSON 配置 |
| `--mcp-command` / `--mcp-args` | 单个 MCP 服务器命令及参数 |
| `--ngram` | [DeepSeek V4.1](docs/deepseek41.md#gguf-setup) 的 Engram GGUF 文件或原始权重目录。 |
| `--ngram-cache-mib` | Engram 主机缓存大小，单位为 MiB，默认 `2048`。 |
| `--num-speculative-tokens` | 每步最多提议的 token 数。支持内置 MTP、DFlash2 和 DSpark-3（1–5）。 |
| [`--lora NAME=SOURCE`](docs/lora.md) | 注册 PEFT 适配器。可重复指定多个适配器，每个请求通过 `基础模型ID:适配器名` 选择。 |
| `--draft-model` | DeepSeek V4.1 的 DSpark-3 GGUF 文件或官方模型目录。其他支持的模型可指定 DFlash2 的 Hugging Face ID 或本地目录。 |

### 环境变量

| 变量 | 描述 |
|---|---|
| `XINFER_NVFP4_FORCE_LUT=1` | 强制 NVFP4 软件解码使用 LUT（查找表）路径替代 Blackwell (SM100+) 硬件 FP4 指令。精度更高，适用于对解码精度有要求的场景。 |
| `XINFER_V4_VRAM_MIB` | [DeepSeek V4.1 模型显存预算](docs/deepseek41.md#memory-budgets)，单位为 MiB，默认自动分配。 |
| `XINFER_V4_NGRAM_GPU_CACHE_MIB` | [Engram 显存缓存](docs/deepseek41.md#engram-cache)，单序列默认 `500` MiB。 |
| `XINFER_V4_DEMAND_EXPERTS` | 设为 `1` 时，按需从磁盘读取未命中的 V4.1 专家权重。 |
| `XINFER_SSE_BUFFER_SIZE=256` | 每个客户端连接的 SSE 流式缓冲区大小（默认：256）。对于慢速网络代理或高吞吐模型，可适当增大。 |
| `XINFER_QWEN4_PLE_STORAGE=ram` | Qwen4 PLE 存储方式。默认 `ram` 会在启动时将 19.07 GiB FP8 表读入主机 RAM；设置为 `mmap` 可改用 safetensors 文件的按需映射读取。 |
| `SM90_LOWER_PRECISION_GDN_PREFILL=1` | 在 Hopper (SM90) GPU 上启用 FlashInfer SM90 持久化内核加速 GatedDeltaNet (GDN) 预填充。可为 Qwen3.5/3.6 等混合架构模型带来预填充加速，但精度略有损失。|

**示例（Blackwell 高精度 NVFP4 解码）：**
```bash
XINFER_NVFP4_FORCE_LUT=1 xinfer --m nvidia/Qwen3-30B-A3B-FP4 --agent
```

**示例（Hopper 上加速 GDN 预填充）：**
```bash
SM90_LOWER_PRECISION_GDN_PREFILL=1 xinfer --m Qwen/Qwen3.5-35B-A3B-FP8 --agent
```

---

## 🛠️ 开发计划

* [x] Metal 平台支持批量推理
* [x] 支持 GGUF 格式
* [x] CUDA 平台 Flash Attention 支持
* [x] CUDA Graph
* [x] OpenAI API 兼容服务器（支持流式输出）
* [x] 持续批处理
* [x] 多卡并行推理（Safetensors 模型、GPTQ/AWQ 及 GGUF 量化模型）
* [x] 多机张量并行推理（基于 TCP 的 NCCL 引导，无需 MPI）
* [x] Metal/macOS 平台 Prompt 处理加速
* [x] 分块预填充（Chunked Prefill）
* [x] 前缀缓存（使用 `prefix-cache` 参数）
* [x] 从 HuggingFace Hub 下载并加载模型
* [ ] 从 ModelScope 下载并加载（中国大陆地区）
* [x] Metal/macOS 平台前缀缓存
* [x] FP8 KV Cache（CUDA，所有后端，FlashInfer 支持 SM80+）
* [x] FP8 KV Cache（Metal）
* [x] FP8 KV Cache（FlashInfer，SM80+）
* [x] TurboQuant KV Cache（2-4 位压缩，WHT 旋转量化）
* [x] FP8 模型（CUDA: MoE, Dense; Metal: Dense）
* [x] **GLM 5.2（DeepSeek V3.2 + DSA）**
* [x] DeepSeek V4.1 Flash CUDA 文本推理，支持分页 KV 缓存和专家卸载
* [ ] 支持更多模型类型（Kimi K2 等）
* [x] CPU KV Cache 卸载
* [x] PD（Prefill/Decode）分离（CUDA）
* [x] PD（Prefill/Decode）分离（Metal）
* [x] 内置编程工作区、聊天界面和推理监控面板
* [x] Embedding API
* [x] Tokenize/Detokenize API
* [x] MCP 集成与工具调用
* [x] 公共前缀缓存
* [x] Claude/Anthropic API 兼容服务器
* [x] 支持 CUDA 13
* [x] **支持 FlashInfer 后端**
* [x] **支持 DeepGEMM 后端（Hopper）**
* [x] **MXFP4/NVFP4 模型支持**
* [x] **支持 Turboquant（4 位、3 位）KvCache**
* [ ] TentorRT-LLM
* [x] **多 token 预测（MTP）与 DFlash2 推测解码**
---

## 📚 参考项目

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

**喜欢这个项目？欢迎 ⭐ 收藏和参与贡献！**
