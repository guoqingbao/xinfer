# Neutrino-2 in xInfer

Powered by Neutrino, Fermion Research

xInfer runs the native **FERMV510 server checkpoint** on one CUDA or Apple Silicon Metal GPU with BF16 support. The KV cache can use BF16 or Q8_0.

Use the **server** file on both backends. The separate Mac checkpoint, draft head and LoRA adapters for this native format remain unsupported.

## Running locally

Use the installed `xinfer` for your GPU or build from source for [Metal](get_started.md#build-metal) or [CUDA](get_started.md#build-cuda).

On Apple Silicon, start with a small context to leave room for the weights and prefill buffers in unified memory. The Metal backend uses eager execution.

```bash
xinfer --m /data/Neutrino-2 --kvcache-dtype q8_0 \
  --max-model-len 2048 --max-num-seqs 1 --temperature 0 \
  --disable-reasoning --max-tokens 64 --prompts 'What is the capital of France?'
```

On CUDA, use the same model directory.

```bash
CUDA_VISIBLE_DEVICES=0 xinfer --m /data/Neutrino-2 \
  --max-model-len 10240 --max-num-seqs 1 --temperature 0 \
  --disable-reasoning --max-tokens 64 --prompts 'What is the capital of France?'
```

* Place the server weights, `config.json`, `tokenizer.json` and `chat_template.jinja` together. A directory is searched for the FERMV510 magic. Pass the file itself to `--m` to select among several matches. Names and extensions are arbitrary. For a Hugging Face ID, the downloader intersects files in the repository with NVIDIA entries in its [release manifest](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/WEIGHTS_MANIFEST.json).
* The server file omits the rotation factors and normal-float centroids. xInfer reads `XINFER_NEUTRINO2_TABLES`, then the optional `neutrino2-ferm-v51.tables` beside the weights. Without these it invokes `python3` (override with `XINFER_NEUTRINO2_PYTHON`) using [fermion-research 0.3.26](https://pypi.org/project/fermion-research/0.3.26/) and PyTorch. This helper generates constants on CPU. The Rust loader and GPU kernels handle the weights and inference. The helper uses a private vendor API, so use the tested version. To prepare a local copy once, run the following in that environment.

```bash
CUDA_VISIBLE_DEVICES='' python3 scripts/neutrino2_tables.py > /tmp/ferm-v51.tables &&
  install -m 600 /tmp/ferm-v51.tables /data/Neutrino-2/neutrino2-ferm-v51.tables
```

* Use `--kvcache-dtype q8_0` when memory is limiting. BF16 is the default. To serve the model, replace `--prompts ...` with `--server`. The API listens on `0.0.0.0:8000` by default. For deterministic short answers use `reasoning_effort: "none"` and temperature zero.
* Use the [model card](https://huggingface.co/FermionResearch/Neutrino-2) and [license](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) when deploying or redistributing. This checkout includes no weights, tokenizer, derived tables or reference logits.

## Architecture and cache ownership

Fermion identifies [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) as the base model. The [published config](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/config.json) identifies the wrapper and the 200,058-token vocabulary but omits the block geometry. The implementation follows the [Transformers loop model](https://huggingface.co/docs/transformers/model_doc/inkling2_loop), [llama.cpp loop](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/inkling2-loop.cpp) and [base layer](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/inkling2.cpp). The name [inkling2-nf](https://github.com/sameer-manek/neutrino2-pascal-cuda/blob/9d3f6c2f52b48bcb0f96be7d815122e61d66a3d4/cuda/inkling2-nf.cu) refers to a normal-float projection kernel.

| Stage | Weight layers, zero-based | KV and convolution slots |
|---|---|---|
| Prelude | 0–5 | 0–5 |
| Core, first pass | 6–17 | 6–17 |
| Core, second pass | 6–17 | 18–29 |
| Core, third pass | 6–17 | 30–41 |
| Epilogue | 18–23 | 42–47 |

The 24 physical layers share parameters across 48 visits. Each core pass starts from the prelude output. The two completed core blocks of the preceding pass provide messages to four rank-64 controllers for Q, K, V and the feed-forward branch. These messages mix hidden states at the same token position. Each visit also reads its own earlier tokens. Reusing a physical layer's KV slot across passes would overwrite a different history.

The hidden width is 2,304. Each attention block uses 24 query heads and 8 KV heads of width 128. It uses learned relative bias, a query-dependent sink with zero value, Q/K clipping, value RMS normalization and gated output. There is no RoPE. Every sixth layer uses full attention with logarithmic scaling above 8,192 positions. The remaining 40 visits attend to at most 1,024 positions. Dynamic K/V taps are used on full layers. Four short convolutions per visit need three previous inputs each, about 3.66 MiB of FP32 state per sequence. Histories are keyed by sequence ID and validated against the next absolute position. A fresh prefill resets state and completion or cancellation releases it.

The scheduler assigns ordinary paged block IDs. All visits currently reserve full-length pages, even where reads are windowed. A token uses `48 × 2 × 8 × 128 × 2 = 196608` bytes in BF16. Q8_0 stores one FP16 scale and 32 signed bytes per 32 values, or 104,448 bytes per token. At 10,240 tokens the pools are 1,920 MiB and 1,020 MiB respectively. Both backends quantize during append and read the packed cache directly. This path uses symmetric per-group rounding, without the extra rotations in some llama.cpp forks. It is independent of Fermion-KV. The 131,072-token model limit would require 24 GiB of BF16 KV alone with this allocation policy. A bounded sliding-window pool is a useful next step.

## What gets compressed and what runs on the GPU

[Fermion's release](https://www.fermionresearch.com/research/neutrino-2/) describes a 26.4B model reduced from 52.14 GB at 16 bits to 4.80 GB. The following is based on the downloaded file's internal manifest, the [independent format notes](https://github.com/sameer-manek/neutrino2-pascal-cuda/blob/9d3f6c2f52b48bcb0f96be7d815122e61d66a3d4/FORMAT.md) and checks against the vendor codec. The wire format describes inference. It does not specify the complete calibration or training process.

* The loader memory-maps the checkpoint, verifies the compressed manifest SHA-256, decompresses bounded JSON, and validates offsets, lengths and per-entry digests. The embedded metadata defines the file size. For provenance also verify the external release digest when acquiring the file.
* Experts account for roughly 24.46B weights. The packed code streams occupy 4.09 GB, about 1.34 bits per weight before scales. Each expert selects a rate of 4–8 bits per four weights. A circular 16-bit state over each 576-weight tile indexes four signed codebook values. The GPU rotates activations using signed Hadamard and small orthogonal transforms, then reads codes and applies row scales directly. No dense expert cache is required.
* The other large matrices have different encodings. Attention uses NF4 in groups of 128 and NF5 in groups of 64 for core K/V. Core Q/O have rank-32 corrections. Vocabulary rows are tiered across NF4, NF3, trellis and 58 BF16 rows. xInfer undoes the rotations and folds corrections once at load, storing BF16 matrices for the attention projections, embeddings and output head. Smaller parameters are native or groupwise Q8 and run in FP32. Expect more device memory than the file size.
* The model selects 8 of 128 experts per token with bias-corrected sigmoid routing. The score normalization and clipped SiTU gate are fused. Small batches perform direct FP32 trellis products. From 64 rows, the GPU groups routes by expert. Metal shares each decoded weight across up to four routed inputs and accumulates in FP32. On CUDA at 128 or more rows on SM80+, the fast path computes 16×16 tiles with signed INT8 tensor cores. It retains the signed codebook and approximates rotated activations with two signed byte planes and a per-row scale. The two INT32 products combine in FP32. Set `XINFER_NEUTRINO2_EXACT_EXPERTS=1` to use the FP32 grouped implementation. The loader also falls back if a codebook component can overflow a signed byte.
* Other fusions include depth mixing, controller gates and normalization, convolution and residual addition, a combined Q/relative/gate projection, head normalization, and paged attention with output gating. Single-token decode splits the history into 128-token partitions and merges their softmax statistics with the sink counted once. Prefill is internally tiled at 512 tokens to bound temporary storage.

## Decode graph

The CUDA build captures single-request decode by default. Prefill and larger batches run eagerly. Use `--disable-cuda-graph` for comparison. The runner stages the new token, sequence length and physical page IDs at the same addresses on every replay. The captured grid is sized for the configured context. Excess partitions return early and the reduction only reads valid partitions. The sequence's convolution history is staged into a persistent buffer, then copied back on the same stream. The model checks the sequence ID and next position before enqueue. No request shares a history with a padded graph row.

On CUDA the K and V convolutions share one launch that reads BF16 projections directly. During decode the same kernel computes the four dynamic coefficients for each head. Prefill uses GEMMs for these coefficients to reuse weights across input rows. Post-MLP convolution directly consumes eight expert rows and adds the residual. Post-attention convolution accepts BF16 output directly. A final kernel converts BF16 vocabulary logits to FP32 and applies the tanh softcap.

## Performance and format choice

The [Pascal llama.cpp port](https://github.com/sameer-manek/neutrino2-pascal-cuda) uses GGUF to package rearranged streams and scales for custom operators. Its reported 715 prompt tokens/s is for a 512-token prompt with F16 cache. The reported 46 generation tokens/s excludes drafting. Its faster code results use a draft head. Stock GGUF matrix multiplication cannot interpret these custom trellis tensors. Converting them to conventional Q4 or Q8 would expand the expert payload and introduce a second quantization.

Other runtimes make different tradeoffs. The [Pascal format description](https://github.com/sameer-manek/neutrino2-pascal-cuda/blob/9d3f6c2f52b48bcb0f96be7d815122e61d66a3d4/FORMAT.md) describes packed attention and head kernels with rounded centroids and integer activations, plus re-encoded embeddings. [NInfer](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html) uses packed normal-float projections for short calls and BF16 tensor cores for wide calls. [Neutrino2-CUDA](https://github.com/hirokidesuyo/neutrino2-cuda) also specializes packed operations for INT8 tensor cores.

An isolated H800 test used the actual first query projection, 3,072 × 2,304, with random inputs. A prototype reading NF4 codes directly, including input rotation, took 21.1 µs for one row versus 8.3 µs for BF16 including input cast. At 512 rows the simple per-row packed implementation took 5.36 ms versus 19.1 µs. The one-row cosine similarities to the decoded FP32 projection were 0.9999999 and 0.9999958 respectively. This small repeated-matrix test favors cache reuse and does not measure an optimized packed MMA kernel or the vocabulary head. Keeping more matrices packed can save memory. The timing supports prioritizing expert reuse and retaining BF16 projections for this implementation.

### Long-context measurements

The release CUDA build ran one request at a time on H800 PCIe GPU 1 with greedy sampling, reasoning disabled, 10,240 KV slots, 9,479 actual prompt tokens and 512 generated tokens. Each row is one CLI run, excluding model load. One-second process samples during the timed runs showed no other compute process on that GPU.

| Decode | KV | Prefill tokens/s | Decode tokens/s | KV MiB | Max sampled process MiB |
|---|---|---:|---:|---:|---:|
| Eager | BF16 | 932.33 | 50.63 | 1,920 | 10,314 |
| CUDA graph | BF16 | 937.77 | 58.84 | 1,920 | 10,382 |
| CUDA graph | Q8_0 | 771.78 | 52.59 | 1,020 | 9,422 |

Graph replay increased BF16 decode throughput by 16.2% on this prompt. Repeating the BF16 graph test through the benchmark script on the original checkpoint directory gave 937.31 prefill and 58.78 decode tokens/s. Q8_0 saved 900 MiB of KV space at a cost of 10.6% lower decode throughput with graphs. The three decoded strings matched exactly. Each retrieved BLUEBERRY from the beginning of the prompt and counted consecutively through 169 before hitting the token budget. This checks long-context retrieval and sustained decode on one workload. The measured 10K configurations exceed an 8 GiB card's memory budget. SM86 kernel compilation succeeded, but an RTX 3070 runtime test was unavailable.

For comparison, the following development runs used idle H800 PCIe GPU 0, the same prompt, and eager execution before the final convolution and softcap fusions. These rows show how the prefill and attention changes affected throughput on that card.

| Expert prefill and attention path | KV | Prefill tokens/s | Decode tokens/s | KV MiB |
|---|---|---:|---:|---:|
| Per-route FP32, serial history scan | BF16 | 149.27 | 20.89 | 1,920 |
| Grouped FP32, split decode | BF16 | 547.79 | 48.86 | 1,920 |
| Grouped FP32, split decode | Q8_0 | 490.12 | 46.30 | 1,020 |
| Grouped INT8 MMA, split decode | BF16 | **947.33** | **48.68** | 1,920 |
| Grouped INT8 MMA, split decode | Q8_0 | **788.01** | **45.88** | 1,020 |

Reproduce the current graph and eager measurements on an idle device with the Python `tokenizers` package.

```bash
python3 bench/bench_neutrino2.py /data/Neutrino-2 --gpu 0
python3 bench/bench_neutrino2.py /data/Neutrino-2 --gpu 0 --kv q8_0
python3 bench/bench_neutrino2.py /data/Neutrino-2 --gpu 0 --eager
```

## Correctness and remaining work

Run the Metal tests without downloading a checkpoint. They cover all 48 visits with shared synthetic weights, interleaved sequences, BF16 and Q8_0 cache pages, full and local attention, biased routing and all five trellis rates against the scalar decoder. These tests do not establish generation quality with the published weights.

```bash
cargo test --release --features metal --lib neutrino2 -- \
  --include-ignored --skip server_reference --test-threads=1
```

For the real checkpoint reference test, substitute `metal` for `cuda` in the last command below.

```bash
cargo test --release --features cuda --lib neutrino2 -- --include-ignored --skip server_reference --test-threads=1

# Optional, with the vendor runtime, tokenizers, Jinja2 and torch installed.
export XINFER_NEUTRINO2_WEIGHTS=/path/to/server-checkpoint
export XINFER_NEUTRINO2_REFERENCE="$(mktemp -d)"
CUDA_VISIBLE_DEVICES='' python3 tests/probes/neutrino2_reference.py \
  "$XINFER_NEUTRINO2_WEIGHTS" "$XINFER_NEUTRINO2_REFERENCE"
cargo test --release --features cuda --lib server_reference -- --ignored --nocapture
```

* The synthetic model shares dummy weights while exercising the full 48-visit schedule, interleaved requests, noncontiguous pages and chunked prefill. A CUDA graph test alternates between two sequences across a page boundary and compares their logits to eager execution. Independent tests cover message boundaries, manifest corruption, discovery after renaming, fused math, split attention, and grouped experts. The two-plane MMA path had relative L2 error below 0.000034 against grouped FP32 in the synthetic all-rate test.
* On CUDA, against Fermion's compact BF16 CPU implementation, the single-token probe and France prompt selected the same top tokens. The turn ended with token 3967 (Paris), 200010 (end of message), then 200006 (end of sampling). Cosine similarities over the full logits were 0.99968–0.999997 including cached decode and chunked prefill. These short inputs exercise the FP32 expert path. Arithmetic and rounding differ across implementations.
* This version serves sequences serially within a batch. Prefix reuse is disabled. Prefix reuse and speculative rollback would need snapshots of the convolution state paired with the correct KV pages. Tensor parallelism, disaggregated serving, draft decoding, in-place requantization, vision, and other KV formats are unsupported. The real checkpoint on Metal, the full 131K window, tool calling and broad reasoning quality remain unvalidated. Future throughput work includes grouped-query KV reuse, packed head kernels and joint scheduling across requests.
