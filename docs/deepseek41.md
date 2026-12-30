# DeepSeek V4.1 Flash

[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json) and [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json) share the same architecture and launch options. The examples, download links and benchmark results below use 1017. For 1214, use the corresponding main model, tokenizer, configuration and auxiliary weights. You can also run the same exporter on the official 1214 directory with a fresh output directory.

Use a CUDA build of xInfer. From the repository root run `./build.sh --release --features "cuda,nccl,flashinfer,cutlass"` and use `target/release/xinfer` below. The examples use one GPU.

## GGUF setup

Use three matching inputs from the same model revision. Choose **one** of the download or export options below, then [start the server](#start-the-server).

| Input | What to pass |
|---|---|
| `--m "$GG"` | A directory containing one quantization of the main model, or a numbered shard. The tested GSQ-RCO IQ1_M pack uses 1-bit and 2-bit weights. |
| `--ngram "$NGRAM"` | Required Engram weights. Use an IQ4_NL or Q8_0 GGUF with `config.json`, `tokenizer.json` and `tokenizer_config.json` alongside it. The official directory or an extracted FP8 directory also works. |
| `--draft-model "$DRAFT"` | Optional DSpark-3 GGUF or complete official directory. Skip both draft flags for ordinary decoding. |

### Download ready-to-use GGUF files

Use the [ISTA GSQ-RCO files](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/tree/main), [Unsloth DSpark-3](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/dspark/README.md) and three small [official files](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main). No official weight shards are needed. Skip the backbone download if you already have the five IQ1_M files.

```bash
python3 -m pip install -U huggingface_hub
GG=./flash-iq1
AUX=./flash-aux
REPO=ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
hf download "$REPO" --include 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-*.gguf' --local-dir "$GG"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 config.json tokenizer.json tokenizer_config.json --local-dir "$AUX"
hf download "$REPO" DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf --local-dir "$AUX"
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF dspark/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf --local-dir "$AUX"
NGRAM="$AUX/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
DRAFT="$AUX/dspark/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf"
```

Keep each main model quantization in a separate directory. For this example, `GG` contains only IQ1_M shards. Store Engram and DSpark-3 separately in `AUX`. The five main shards end in `of-00006.gguf`. The separate Engram file supplies the remaining weights. Allow about 111 GB for IQ4_NL Engram.

For the smaller DSpark download, substitute the [Q8_0 file](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf). It lives at the repository root.

```bash
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --local-dir "$AUX"
DRAFT="$AUX/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
```

### Export both GGUF files from the official model

**Optional.** Skip this step if you already have both auxiliary GGUF files and the three JSON files.

The [official checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main) includes FP8 Engram tables and three DSpark blocks. Export both on CPU in one command. Choose a new directory with about 120 GB free.

```bash
HF=/data/models/DeepSeek-V4.1-Flash-1017
GG=/data/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
AUX=./flash-aux
python3 -m pip install numpy ml_dtypes
python3 bench/export_deepseek41.py "$HF" "$AUX"
NGRAM="$AUX/engram-IQ4_NL.gguf"
DRAFT="$AUX/dspark-3.gguf"
```

The [exporter](../bench/export_deepseek41.py) creates `$AUX` and copies the three JSON files. Keep the main GGUF shards in `GG`. Run the export only once. To reduce CPU and RAM use, add `--workers 4`. For Q8_0, add `--engram-type Q8_0`, allow about 218 GB and set `NGRAM="$AUX/engram-Q8_0.gguf"`. Quantizing Engram can change output.

### Start the server

Run this in the same shell as the download or export commands. This example allows 30 GiB for the model on a 32 GiB GPU and 8 GiB of host RAM for Engram.

```bash
XINFER_V4_VRAM_MIB=30720 target/release/xinfer --m "$GG" \
  --ngram "$NGRAM" --ngram-cache-mib 8192 \
  --draft-model "$DRAFT" --num-speculative-tokens 5 \
  --temperature 0 --agent
```

Run from a trusted project directory or select one with `--agent-root`. Open the **Agent UI** link printed in the terminal. Keep it private because it grants workspace access. By default, the API (8000), chat (8001) and agent (8002) listen on all IPv4 interfaces. Use a trusted network and review [workspace access](agent.md). Omit `--agent` for the API alone.

## Engram cache

With `--max-num-seqs 1` (the default), xInfer reserves **500 MiB of VRAM** for Engram within the model budget, including on 80 GB GPUs. To use 1 GiB, set `export XINFER_V4_NGRAM_GPU_CACHE_MIB=1024` before launch. Set it to `0` to disable the GPU cache or unset it to restore the default. Restart to apply changes. Larger values leave less VRAM for experts and KV. Multi-sequence configurations use the host cache only.

`--ngram-cache-mib` sets the total **host RAM** budget for Engram per runner. With the 8 GiB example, xInfer reads GGUF rows as prompts need them. A cold prompt may spend most of prefill waiting for storage, especially over a network. Use local SSD storage when possible. No manual warmup or file copying is required.

The cache persists across requests until the runner exits. Repeated words and phrases can reuse rows even when the full prompt prefix changes. A larger cache retains more rows between turns, reducing evictions and repeat reads. It cannot eliminate the first read of unseen rows unless the entire table fits.

| MiB | When to use it |
|---:|---|
| `0` | Disable the xInfer host row cache. The OS may still cache file reads. |
| `2048` (default) | Start here when host RAM is limited. |
| `8192` | Try 8 GiB for multi-turn GGUF use. With original FP8 Engram, startup loads about 5.72 GiB of scales within this budget and leaves the rest for rows. |
| `16384` or `32768` | Try 16 or 32 GiB when evictions and repeated reads are slowing later prompts. |
| `106496` | Preload all IQ4_NL Engram weights at startup (104 GiB budget). |
| `196608` | Preload all original FP8 Engram weights (192 GiB budget). |
| `204800` | Preload all Q8_0 Engram weights (200 GiB budget). |

Full preload moves the storage wait to startup. Reserve enough RAM for expert weights and the OS before choosing it.

Check the CLI logs or the agent’s **Logs → N-gram** and session status for misses, evictions and wait time. High misses with few evictions usually mean cold reads. Frequent evictions and long waits on later turns suggest trying a larger cache. Engram, expert weights and KV prefixes have separate caches.

## Memory budgets

`XINFER_V4_VRAM_MIB` sets the model’s GPU memory budget in MiB. Omit it to size automatically from available memory. CUDA and other process allocations can push `nvidia-smi` above the model budget. Leave headroom and check startup logs for the actual context length.

| GPU memory target | Suggested starting value |
|---|---|
| 15 GB | `XINFER_V4_VRAM_MIB=12400` |
| 30 GB | `XINFER_V4_VRAM_MIB=26624` |
| 32 GiB | `XINFER_V4_VRAM_MIB=30720` |

Start with one sequence (the default). On one GPU, xInfer sizes KV automatically. Use `--max-model-len` to request a specific context including output, up to 131,072 tokens. Larger contexts leave less room for cached experts. A smaller context can help if startup runs out of GPU memory.

Expert offloading is automatic. For the tested IQ1_M model, allow about 107 GiB of host RAM for expert weights **in addition to** the Engram budget, runtime and OS. Prefix caching also uses host RAM. If RAM is limited, `XINFER_V4_DEMAND_EXPERTS=1` reads missing experts from storage on demand, which can slow generation.

## DSpark-3

Set `--draft-model` to enable up to five proposals per step. Override with `--num-speculative-tokens 1` through `5`. Use one GPU and greedy sampling (`--temperature 0` in the request or CLI). Concurrent active sequences, constrained generation and stochastic sampling use ordinary decoding. To disable DSpark, omit both draft options.

## Official model

The official MXFP4 checkpoint includes both Engram and DSpark-3. No auxiliary files are needed. Select the built-in drafter with `--num-speculative-tokens 5`. The original weights require substantially more host memory than IQ1_M.

```bash
HF=/data/models/DeepSeek-V4.1-Flash-1017
target/release/xinfer --m "$HF" --ngram-cache-mib 8192 \
  --num-speculative-tokens 5 --temperature 0 --agent
```

### Reuse the original FP8 tables

With a GGUF main model, set `NGRAM="$HF"` and `DRAFT="$HF"` to read the official auxiliary weights directly. Alternatively, prepare separate paths for the server or benchmarks.

```bash
NGRAM=./flash-engram
DRAFT=./dspark-3.gguf
python3 bench/export_engram.py "$HF" "$NGRAM"
python3 bench/export_dspark.py "$HF" "$DRAFT"
```

The Engram helper links the source shards. Keep them in place or add `--copy` for an independent directory (about 189 GiB).

## Benchmarks

The [xInfer and Strata comparison](../ReadMe.md#deepseek41) used one H800 PCIe, all 40 layers, the same IQ1_M weights, **original FP8 Engram**, six routed experts and 512 generated tokens. Both engines used warm weights, a 16K context, 8K prefill chunks and no prefix caching. The counting prompt favors speculative decoding. These runs predate automatic context sizing and the Engram caches. They measure steady-state throughput and exclude startup and cold storage latency.

The [44 measurements](../bench/deepseek41-h800.csv) include the peak GPU memory in MiB for each server run. The 15 GB and 30 GB results used memory caps on the H800. Capped and DSpark results use the median of three requests per input length. Other results use one request after warmup. Rates come from xInfer’s server log and Strata’s phase timers. With DSpark enabled, xInfer counts target expert hits and Strata includes draft experts, so these percentages are not directly comparable.

To repeat the comparison, use the original FP8 paths above, set `GG` to the IQ1_M directory and point `ST` to Strata `60ae5d102`. Use fresh output directories for each run.

```bash
ST=/path/to/strata-dsv41
python3 -m pip install tokenizers

export XINFER_V4_PROMPT_SKIP=1
for engine in xinfer strata; do
  TABLES="$HF"
  if [ "$engine" = xinfer ]; then TABLES="$NGRAM"; fi
  python3 bench/bench_deepseek41_matrix.py --engine "$engine" --strata "$ST" \
    --m "$GG" --ngram "$TABLES" --gpu 0 --max-tokens 512 --output "/tmp/$engine-lengths"
  python3 bench/bench_deepseek41_matrix.py --engine "$engine" --strata "$ST" \
    --m "$GG" --ngram "$TABLES" --gpu 0 --max-tokens 512 --draft-model "$DRAFT" \
    --lengths 1024 4096 1024 4096 1024 4096 --output "/tmp/$engine-draft"
done
```

For the capped tests, use `--lengths 1024 1024 1024` with or without the draft model. Pass `--model-mib 12400` to xInfer and `--reserve-mib 67256` to Strata for 15 GB, or `26624` and `52950` respectively for 30 GB on the test H800. Adjust the reservation on other GPUs.
