# DeepSeek V4.1 Flash

These examples use [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main) and the [ISTA GSQ-RCO GGUF files](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/main). Use the same revision for the model, Engram, DSpark, tokenizer and configuration.

## GGUF setup

CUDA and Metal use the same GGUF launch command and options. The examples use one GPU. CUDA also supports [multiple GPUs](#dspark-3). If you build from source, see the [CUDA](get_started.md#build-cuda) or [Metal](get_started.md#build-metal) build instructions.

```bash
xinfer --m ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
```

The Python package uses the same selection menus, Hugging Face cache and download progress. To start the API server, run

```bash
python3 -m xinfer.server --m ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
```

Use ↑/↓ and Enter to choose IQ1_M, IQ1_S or IQ2_XXS. Each choice includes all five shards and shows their combined size. xInfer also recognizes repositories with a separate subfolder for each quantization.

xInfer selects the single matching IQ4_NL Engram automatically. Choose [DSpark-3](#dspark-3) for speculative decoding or **Skip** for ordinary decoding. Engram, DSpark and the vision projector have separate sizes.

For a local collection, use `xinfer --m /path/to/model-directory`. You can also [pass the Engram and DSpark paths manually](#choose-files-manually).

### Choose files manually

To skip the menus, specify the quantization with `--f`, the Engram with `--ngram` and the optional DSpark draft with `--draft-model`. Use `--mmproj none` to skip the projector. For ordinary decoding, omit `--draft-model`.

**Hugging Face filenames**

```bash
xinfer --m ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --f IQ1_S \
  --ngram DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --draft-model dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf \
  --mmproj none --temperature 0
```

**Local paths**

Set `MODEL` to the directory containing the five IQ1_M shards. The auxiliary files can live in a different directory.

```bash
MODEL=./DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
xinfer --m "$MODEL" --f IQ1_M \
  --ngram "$MODEL/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" \
  --draft-model "$MODEL/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf" \
  --mmproj none --temperature 0
```

* `--f` accepts a quantization, a subfolder or a filename. Selecting any shard loads its complete set. You can also pass a local GGUF directly with `--m /path/file.gguf` or `--f /path/file.gguf`.
* `--ngram` accepts the [IQ4_NL Engram filename](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/blob/main/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf), a local GGUF or an original Engram directory. A single matching Engram is selected automatically.
* `--draft-model` accepts the [MXFP4 DSpark filename](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf), a local draft GGUF or the official directory. DSpark is optional.
* `--mmproj` accepts `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf`, `mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, a local path or `none`. The DeepSeek runner currently supports text only. Explicit selection stages the projector for local use. Skip it to save bandwidth.

### Download ready-to-use GGUF files

The [interactive command](#gguf-setup) downloads selected files on demand. xInfer checks the Hugging Face snapshot under `HF_HUB_CACHE` or the standard `HF_HOME` cache first. xInfer saves the Hub file list so each interactive `--m` launch can show all formats, including uncached ones. Once the list is cached, running a complete selection needs no Hub connection. Use `HF_HUB_OFFLINE=1` to limit choices to local files. Use `--refresh-gguf` to check for new formats published since the last listing.

Choose **Download** for a new format or **Ready · Run** for a cached model. The optional vision projector menu lists each format separately and defaults to **Skip**.

If you interrupt a download with Ctrl+C, rerun the same command and select the **Partial** entry. Its percentage includes completed shards and saved bytes in the current shard. Answer `y` at `Resume download? [y/N]` to skip completed files and continue from the last saved byte. Answer `n` to exit and keep the partial download for later.

xInfer reads the decoder configuration, tokenizer and Engram token map from the GGUF metadata. No separate JSON files are required. A `chat_template.jinja` in the selected folder or repository root takes precedence over the embedded template. The built-in DeepSeek template is the fallback.

To prepare a local directory manually, download only the desired files. Skip the DSpark filename if unused.

```bash
GG=./DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
REPO=ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
NGRAM=DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf
DRAFT=dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf
hf download "$REPO" --include 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-*.gguf' --local-dir "$GG"
hf download "$REPO" "$NGRAM" "$DRAFT" chat_template.jinja --local-dir "$GG"
```

### Export both GGUF files from the official model

**Optional.** Skip this step if you already have both auxiliary GGUF files.

The [official checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main) includes FP8 Engram tables and three DSpark blocks. Export both on CPU in one command. Choose a new directory with about 120 GB free.

```bash
HF=/data/models/DeepSeek-V4.1-Flash-1214
GG=/data/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
AUX=./flash-aux
python3 -m pip install numpy ml_dtypes
python3 bench/export_deepseek41.py "$HF" "$AUX"
NGRAM="$AUX/engram-IQ4_NL.gguf"
DRAFT="$AUX/dspark-3.gguf"
```

The [exporter](../bench/export_deepseek41.py) writes the Engram and DSpark GGUF files to `$AUX`. Keep the main GGUF shards in `GG`. Run the export only once. To reduce CPU and RAM use, add `--workers 4`. For Q8_0, add `--engram-type Q8_0`, allow about 218 GB and set `NGRAM="$AUX/engram-Q8_0.gguf"`. Quantizing Engram can change output.

### Start the server

Run this in the same shell as the download or export commands. This example allows 30 GiB for the model on a 32 GiB GPU and 8 GiB of host RAM for Engram.

```bash
XINFER_V4_VRAM_MIB=30720 xinfer --m "$GG" --f IQ1_M \
  --ngram "$NGRAM" --ngram-cache-mib 8192 \
  --draft-model "$DRAFT" --num-speculative-tokens 5 \
  --mmproj none --temperature 0 --agent
```

Run from a trusted project directory or select one with `--agent-root`. Open the **Agent UI** link printed in the terminal. Keep it private because it grants workspace access. By default, the API (8000), chat (8001) and agent (8002) listen on all IPv4 interfaces. Use a trusted network and review [workspace access](agent.md). Omit `--agent` for the API alone.

## Settings and benchmark notes

| Setting | How to use it |
|---|---|
| `--ngram` | Specify an Engram GGUF filename, a local path or the original checkpoint directory. xInfer selects a single matching Engram GGUF automatically. |
| `--ngram-cache-mib` | Use 20% of available host RAM by default, `-1` to preload all Engram weights, `0` to disable the host row cache or a positive budget in MiB. |
| `--draft-model` | Select a matching DSpark-3 GGUF or the official checkpoint directory. DSpark proposes up to five tokens per step by default. |
| `XINFER_V4_VRAM_MIB` | Set the model memory budget in MiB or omit it for automatic sizing. On a 32 GiB CUDA GPU, `30720` reserves 30 GiB for the model. |
| `XINFER_V4_NGRAM_GPU_CACHE_MIB` | On CUDA with one active sequence, the Engram GPU cache defaults to `500` MiB within the model budget. Set it to `0` to disable it. |

In cache mode, xInfer reads Engram rows from disk on demand. A larger host cache can reduce repeated reads across turns. See [cache sizing](#engram-cache), [memory budgets](#memory-budgets) and [official MXFP4 usage](#official-model).

The [README benchmark tables](../ReadMe.md#deepseek41) report a greedy counting task on one H800 with IQ1_M, six experts per layer, 512 output tokens and prefix caching off. The benchmark used the original FP8 Engram. The 1214 GGUF examples use IQ4_NL.

Percentages in parentheses show the change in xInfer throughput relative to Strata. With DSpark enabled, xInfer counts expert hits for the target model alone. Strata includes both the target and the draft model. See [benchmark setup](#benchmarks) for the full methodology.

## Engram cache

On CUDA with `--max-num-seqs 1` (the default), xInfer reserves **500 MiB of VRAM** for Engram within the model budget, including on 80 GB GPUs. To use 1 GiB, set `export XINFER_V4_NGRAM_GPU_CACHE_MIB=1024` before launch. Set it to `0` to disable the GPU cache or unset it to restore the default. Restart to apply changes. Larger values leave less VRAM for experts and KV. Multi-sequence configurations use the host cache only.

`--ngram-cache-mib` sets one **host RAM** budget for Engram. xInfer splits this budget between the two Engram layers. Each runner caches only the layers it owns. When you omit the option, interactive launches offer a choice between caching rows with 20% of available RAM and loading all weights at startup. Unattended launches use the suggested budget. On Linux, a smaller cgroup memory limit also bounds the estimate. A budget at least as large as the packed codes and scales loads all weights into RAM. In the agent, change this under **Settings → Inference server → Engram host memory** and confirm the restart.

The cache stores each row at its packed width, including separate scales when present. The current GGUF layouts use 144 bytes per IQ4_NL row and 272 bytes per Q8_0 row. Original FP8 rows use 256 bytes of codes and 8 bytes of scales. The budget also covers the cache index and allocation overhead.

During prefill, xInfer looks ahead within the current prompt chunk. It queues layer 1 before layer 14, reads each missing row once per window in file order, and restores the original token and head order before use. The next window can load while the GPU processes the current one. Reuse within a window counts toward CPU hits even when the persistent row cache is disabled. A cold prompt can still spend most of its time waiting on network storage. Use local SSD storage when possible.

The cache persists across requests until the runner exits. Repeated words and phrases can reuse rows even when the full prompt prefix changes. A larger cache retains more rows between turns, reducing evictions and repeat reads. It cannot eliminate the first read of unseen rows unless the entire table fits.

| MiB | When to use it |
|---:|---|
| `0` | Disable the xInfer host row cache. The OS may still cache file reads. |
| `-1` | Load the entire table at startup. |
| `2048` | Limit the host cache to 2 GiB. |
| `8192` | Try 8 GiB for multi-turn GGUF use. With original FP8 Engram, startup loads about 5.72 GiB of scales within this budget and leaves the rest for rows. |
| `16384` or `32768` | Try 16 or 32 GiB when evictions and repeated reads are slowing later prompts. |
| `106496` | Preload all IQ4_NL Engram weights at startup (104 GiB budget). |
| `196608` | Preload all original FP8 Engram weights (192 GiB budget). |
| `204800` | Preload all Q8_0 Engram weights (200 GiB budget). |

Full preload moves the storage wait to startup. Reserve enough RAM for expert weights and the OS before choosing it. During a preload, the terminal reports the amount copied to RAM every five seconds and at completion. The agent startup page and reconnecting workspace show a separate Engram progress bar with the amount copied and percentage complete. After every Engram table is resident, **Settings** shows the total preloaded size and offers a switch back to on-demand caching. Preloading only the FP8 scales does not count as a full preload.

Check the CLI logs or the agent’s **Logs → N-gram** and session status for misses, evictions and wait time. High misses with few evictions usually mean cold reads. Frequent evictions and long waits on later turns suggest trying a larger cache. Engram, expert weights and KV prefixes have separate caches.

## Memory budgets

The single-sequence CUDA GGUF runner uses packed KV by default for long contexts on each device. It keeps recent rows in BF16 and stores shared long-range keys in the model’s native four-bit E2M1 format with scales. This storage is independent of the Engram caches.

`XINFER_V4_VRAM_MIB` sets the model’s GPU memory budget in MiB. Omit it to size automatically from available memory. CUDA and other process allocations can push `nvidia-smi` above the model budget. Leave headroom and check startup logs for the actual context length.

| GPU memory target | Suggested starting value |
|---|---|
| 15 GB | `XINFER_V4_VRAM_MIB=12400` |
| 30 GB | `XINFER_V4_VRAM_MIB=26624` |
| 32 GiB | `XINFER_V4_VRAM_MIB=30720` |

Start with one sequence (the default). Use `--max-model-len` to set a limit including input and output. Check `max_model_len` in `GET /v1/models` for the active limit. A smaller limit leaves more room for cached experts.

Expert offloading is automatic. For the tested IQ1_M model, allow about 107 GiB of host RAM for expert weights **in addition to** the Engram budget, runtime and OS. Prefix caching can use up to 59.44 GiB of additional host RAM at 1M tokens with DSpark. Use `--disable-prefix-cache` to avoid this allocation. If RAM is limited, `XINFER_V4_DEMAND_EXPERTS=1` reads missing experts from storage on demand, which can slow generation.

On Apple silicon, the Metal working set includes dense projections, paged KV and as many full layers of packed experts as fit. The decoder loads selected experts for other layers from memory-mapped files. Leave enough unified memory outside the model budget for the Engram host cache and the OS.

## DSpark-3

DSpark shares the target model’s embedding and vocabulary head. Its three layers keep separate context keys. Metal verifies proposed positions sequentially, so throughput depends on how many experts fit in memory and how many tokens the target accepts.

For multiple CUDA GPUs on one host, build with `cuda,nccl` and add the device list to the [server command](#start-the-server). Use `--d 0,1`, `--d 0,1,2,3` or `--d 0,1,2,3,4,5,6,7` for two, four or eight ranks. Metal uses one GPU.

xInfer reads the checkpoint depth and splits the backbone at layers that recompute the key selection. Each rank runs its local Engram tables. The last rank owns the final three target layers, the vocabulary head and DSpark, with a local copy of the token embedding. The draft must target those three layers. The number of available split points limits the rank count.

Ranks use the smallest context and batch limits reported by any device. `XINFER_V4_VRAM_MIB` applies to each GPU separately. Leave room for CUDA and NCCL outside that model budget. The Engram cache budget is divided between the two tables when different ranks own them.

Set `--draft-model` to enable up to five proposals per step. Override with `--num-speculative-tokens 1` through `5`. DSpark uses the same sampling settings as ordinary decoding. xInfer reads the checkpoint generation config or GGUF `general.sampling.temp`, `general.sampling.top_p` and `general.sampling.top_k`. Missing settings default to [DeepSeek’s recommendation](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) of temperature 1.0 and top-p 1.0 with no top-k cutoff. CLI options override model settings and request parameters override the CLI. Use temperature 0 for greedy decoding.

xInfer samples the target distribution at each proposed position. It commits matching drafts up to the first mismatch and emits the target token there. When all drafts match, it emits one additional target token. Higher temperatures can reduce draft acceptance. Concurrent active sequences, constrained generation and nonzero frequency or presence penalties use ordinary decoding. To disable DSpark, omit both draft options.

## Official model

Running the official MXFP4 backbone requires CUDA. The checkpoint includes both Engram and DSpark-3. No auxiliary files are needed. Select the built-in drafter with `--num-speculative-tokens 5`. The original weights require substantially more host memory than IQ1_M.

```bash
HF=/data/models/DeepSeek-V4.1-Flash-1214
xinfer --m "$HF" --ngram-cache-mib 8192 \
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

These benchmarks were run with DeepSeek V4.1 Flash 1017.

The [xInfer and Strata comparison](../ReadMe.md#deepseek41) used one H800 PCIe, all 40 layers, the same IQ1_M weights, **original FP8 Engram**, six routed experts and 512 generated tokens. Both engines used warm weights, a 16K context, 8K prefill chunks and no prefix caching. The counting prompt favors speculative decoding. These runs predate the Engram caches. They measure steady-state throughput and exclude startup and cold storage latency.

The 15 GB and 30 GB results used memory caps on the H800. Capped and DSpark results use the median of three requests per input length. Other results use one request after warmup. Rates come from xInfer’s server log and Strata’s phase timers. With DSpark enabled, xInfer counts target expert hits and Strata includes draft experts, so these percentages are not directly comparable.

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

## Testing with local weights

The Metal tests cover synthetic weights and individual kernels. To test a local checkpoint, set `GG` to a GGUF shard and `NGRAM` to the Engram GGUF file. To test proposal and verification, also set `XINFER_TEST_DSPARK` to your DSpark file path.

```bash
XINFER_TEST_GGUF="$GG" XINFER_TEST_NGRAM="$NGRAM" \
  cargo test --features metal --lib metal_gguf_prefill_and_decode -- --ignored
```
