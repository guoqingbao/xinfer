# GLM-5.3, GLM-5.3-Flash and GLM-5.4 text inference

xInfer loads Hugging Face safetensors and GGUF through the same text decoder family. GLM-5.3 and GLM-5.4 share sparse attention and feed-forward blocks. GLM-5.4 repeats a region of those blocks. GLM-5.3-Flash uses a hybrid decoder. There is no inferred GLM-5.4-Flash profile.

**Validation scope, 2027-01-02.** Tests use the published metadata and reduced synthetic checkpoints on CUDA. The full model weights, model quality, maximum context, Metal and multimodal input remain unverified. Use native KV precision and eager execution. The new path excludes MTP, speculative verification, in-situ quantization and CUDA graphs. The two stateful decoders also exclude disaggregated prefill.

## Running a local checkpoint

Pass a safetensors directory, a single GGUF or a directory containing one complete GGUF split set. Keep auxiliary projectors and other quantizations separate. Size both host RAM and VRAM before running. For example, on two CUDA devices with half the routed expert bank offloaded to host RAM, start with a short context and one sequence.

```bash
XINFER_MOE_OFFLOAD=0.5 xinfer --m /models/glm5-text --d 0,1 \
    --max-model-len 4096 --max-num-seqs 1 --server 127.0.0.1:8000
```

## What the checkpoints contain

| Property | [5.3-Flash config](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json) | [5.3 config](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json) | [5.4 config](https://huggingface.co/zai-org/GLM-5.4/blob/76230bee7e48092fc83695c3eace8090793b94c8/config.json) |
|---|---|---|---|
| HF architecture | `Glm5NextForConditionalGeneration` | `GlmMoeDsaForCausalLM` | `GlmLoopForConditionalGeneration` |
| Model type / GGUF | `glm5_next` / `glm5-next` | `glm_moe_dsa` / `glm-dsa` | `glm_loop` / `glm-loop` |
| Language model root | `model.language_model` | `model` | `model.language_model` |
| Published model inputs | Text, image, video | Text | Text, image, video |
| Width / backbone layers / layer visits | 4,096 / 45 / 45 | 6,144 / 78 / 78 | 6,144 / 78 / 106 |
| Attention | 34 KDA and 11 pooled DSA | 78 DSA | 78 DSA, 28 revisited with a local window |
| Residual | 4-stream mHC | Standard | Standard plus two iteration gates |
| MLA query / KV ranks | 1,536 / 512 | 2,048 / 512 | 2,048 / 512 |
| Per-head QK nonrotary + rotary / V | 256 + 0 / 256 | 192 + 64 / 256 | 192 + 64 / 256 |
| Routed experts / selected / shared | 288 / 8 / 1 | 256 / 8 / 1 | 256 / 8 / 1 |
| Official quantization | Mixed block FP8 and BF16 | Mixed block FP8 and BF16 | MXFP8 and BF16 |
| Official safetensors files / index entries | 62 / 76,108 | 141 / 118,629 | 282 / 118,980 |

All three specify 64 attention heads, 32 index heads of width 128, a 2,048-token selection budget, 154,880 vocabulary entries and a maximum position of 1,048,576 tokens. This context limit is a config value. Allocation and speed need separate validation. All three have three initial dense FFNs of width 12,288, expert width 2,048 and one optional next-token prediction block beyond the backbone. Use explicit layer lists. The Flash config has a generic `head_dim` of zero and 5.3 has 192, neither of which gives the full QK dimension.

**No PLE or Engram sidecar is indicated.** The three complete HF indexes and sampled GGUF releases have ordinary embeddings, routers, experts and attention weights. I found no per-layer lookup table, n-gram embedding bank or external table requirement. Keep `--ngram` out of this path. The large objects to offload are the routed experts.

### Evidence and limits

I inspected the [Flash index](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/model.safetensors.index.json), [5.3 index](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/model.safetensors.index.json) and [5.4 index](https://huggingface.co/zai-org/GLM-5.4/blob/76230bee7e48092fc83695c3eace8090793b94c8/model.safetensors.index.json). HTTP byte ranges supplied 19, 24 and 25 safetensors shard headers respectively, plus the complete metadata and tensor directories of the GGUF sets below. Shapes and dtypes are sampled for HF. Name coverage is complete for these indexes. No tensor payloads were requested. Header inspection cannot verify values, quantization quality, perplexity or throughput.

| GGUF sample | Main shards / tensors | Notes |
|---|---|---|
| [Unsloth Flash UD-Q2_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/tree/a38483c8cd5df544f53d70fb281afe97369d5ab6/UD-Q2_K_XL) | 4 / 1,412 | Shard 1 holds metadata only. 46 blocks including one NextN. Separate [BF16 projector](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/blob/a38483c8cd5df544f53d70fb281afe97369d5ab6/mmproj-BF16.gguf) has 348 tensors and projector type `glm5v`. |
| [Unsloth 5.3 UD-Q2_K_XL](https://huggingface.co/unsloth/GLM-5.3-GGUF/tree/346b3591c7f28d1a23716f97a065ecf12ec14771/UD-Q2_K_XL) | 7 / 1,809 | Shard 1 holds metadata only. 79 blocks including one NextN. Indexer tensors exist on every block despite the shared schedule. |
| [Xylolabs 5.4 IQ1_M](https://huggingface.co/Xylolabs/GLM-5.4-GGUF/tree/660aab2e1f662098dad555826f1c47fa7f69236b) | 5 / 1,501 | Third-party text-only conversion from BF16. 78 physical blocks, no NextN, explicit indexer flags and loop gates. No public Unsloth 5.4 release was verified. |

## How the decoders work

### Shared blocks for 5.3 and 5.4

Use [Transformers GLM-MoE-DSA](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py) as the 5.3 reference. Store a 512-element normalized latent and 64 rotary elements per token per layer. Rotate the **last** 64 main QK channels and the **first** 64 indexer channels with interleaved RoPE, theta 8,000,000. Apply the QK scale from 256, even after projection into latent space.

* Layers 0, 1, 2 and 6, 10, …, 74 run the indexer. The other 57 reuse the most recent full layer's selected positions for the same query. Each layer retains its own KV. The three dense FFNs do not imply skipping the first three indexers.
* For each full indexer, compute queries from the normalized low-rank query, keys from the hidden state with LayerNorm and per-head score weights from the hidden state. Sum weighted positive dot products over heads with the reference scaling. Select at most 2,048 causal positions **per sequence and query**. Persist index keys through chunk boundaries and decode. Use dense attention only when every visible key is included, while still updating index history.
* Resolve HF `indexer_types` or GGUF `attention.indexer.types` first. The inspected 5.3 GGUF omits this array and lists 79 indexer sets. Use a validated 5.3 profile for this export. Never infer full selection from tensor presence alone. Other profiles retain the legacy dispatch. See [llama.cpp's compatibility logic](https://github.com/ggml-org/llama.cpp/blob/master/src/models/glm-dsa.cpp).

### 5.4 adds a loop

The [Z.ai architecture description](https://z.ai/blog/glm-5.4) and [pinned GGUF implementation](https://github.com/XylolabsInc/llama.cpp/blob/67ce250e9d576a90185001e307ecc5f0ef1655c0/src/models/glm-dsa.cpp) specify the following execution order, using zero-based half-open ranges.

```text
[0,26) → [26,54) pass 0 → gate 0 → [26,54) pass 1 → gate 1 → [54,78)
```

Load 78 physical layers. Both visits reference the same 28 sets of weights and expert caches. At each loop entrance save x and compute a scalar per token from sigmoid(linear(RMSNorm(x))) using that pass's weight and bias. Blend the candidate y at exit as x + gate × (y − x). The gate uses an unweighted FP32 RMS normalization with FP32 machine epsilon.

Pass 1 reads the corresponding pass-0 sparse KV using pass-0 indices and adds a separate 128-token causal window of pass-1 KV. The same absolute position may contribute **twice** with different representations. Normalize over the union with one softmax or merge by log-sum-exp. Do not overwrite pass-0 pages or deduplicate positions. Retain seven distinct index selections for the current query chunk across the two visits. During long prefill, keep the previous window and current chunk visible before committing the new ring.

### Flash needs a separate hybrid decoder

Follow [Transformers GLM5-Next](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm5_next/modeling_glm5_next.py) and [llama.cpp GLM5-Next](https://github.com/ggml-org/llama.cpp/blob/master/src/models/glm5-next.cpp). Sparse layers are 3, 7, …, 43. Layer 44 returns to KDA. Keep attention kind independent of dense versus routed FFN.

1. **mHC** expands the input into four residual streams. Before attention and again before FFN, normalize the flattened streams, project to 24 coefficients and use learned bases and scales for pre/post gates and a 4×4 mixing matrix. Match the reference Sinkhorn order, 20 iterations and epsilon 1e-6 in FP32. Merge after each sublayer. Average the streams before final RMSNorm and the LM head.
2. **KDA** uses 64 heads of width 128, separate Q/K/V projections, causal depthwise convolution of width 4 with SiLU, L2-normalized Q/K and a sigmoid beta per head. Decay is per key channel. With the HF parameterization, log-decay is −5 × sigmoid(exp(A_log) × (f_b(f_a(x)) + dt_bias)). Decay each state row, apply the beta-weighted delta update and read with the scaled query. Use gated RMSNorm with a sigmoid output gate from g_a/g_b. A scalar per-head decay changes the computation.
3. **KPool DSA** stores full 512-element latents without rotary channels. Pool only the index keys. Apply LayerNorm to projected keys, add learned positional bias to gate logits and softmax across groups of four valid tokens per channel. Score complete groups, select up to 512 groups, expand to token positions, then include the unfinished tail of 0–3 tokens outside the budget. Allow 2,051 indices. Preserve pending keys and gate logits across chunks. The first possible eviction occurs at 2,052 valid tokens.
4. **MoE** uses FP32 sigmoid routing, correction bias for ranking only, top eight, renormalized original scores scaled by 2.5 and one shared expert. This routing also applies to 5.3/5.4. Flash additionally caps the gate at +10 before SiLU and clamps up to [−10, 10] in dense, shared and routed FFNs.

## xInfer integration

### Dispatch and weights

`ModelType::Glm5Family` and `Model::Glm5Family` select `src/models/glm5/`. Its `Plan` validates HF text settings or GGUF metadata before loading. For Flash, the GGUF KV-head array encodes KDA versus sparse blocks. Only backbone layers are loaded. A split set can have a metadata-only first shard.

Existing `GlmMoeDsaForCausalLM` models keep their original dispatch unless their indexer schedule includes shared layers. A `glm-dsa` GGUF without this schedule gets the 5.3 fallback only for 78 backbone layers, width 6,144 and 1,048,576 positions. The remaining older profiles keep the legacy GLM-5 implementation.

| Logical role | HF name and representative shape | GGUF name and raw dimensions |
|---|---|---|
| Flash KDA | `self_attn.q_proj.weight` [8192,4096], `q_conv1d.weight` [8192,1,4] | `attn_q.weight` [4096,8192], `ssm_conv1d_q.weight` [4,1,8192] |
| Flash decay and gates | `A_log`, `dt_bias`, `b_proj`, `f_a_proj`, `f_b_proj`, `g_a_proj`, `g_b_proj`, `o_norm` | `ssm_a`, `ssm_dt.bias`, `ssm_beta`, `ssm_f_a/b`, `ssm_g_a/b`, `ssm_norm` |
| Flash mixing | `hc_attn_fn` [24,16384], `hc_attn_base` [24], `hc_attn_scale` [3], likewise FFN | Same names with `.weight`, projection [16384,24] |
| Flash pool | `self_attn.indexer.index_kpool_compress_gate` [128,4096], `…_ape` [4,128] | `indexer_compressor_gate.weight` [4096,128], `indexer_compressor_ape.weight` [128,4] |
| MLA expansion | `kv_b_proj.weight` [32768,512] Flash or [28672,512] full | `attn_k_b.weight` [256 or 192,512,64], `attn_v_b.weight` [512,256,64] |
| Routed experts | `mlp.experts.E.{gate,up,down}_proj.weight`, gate [2048,H] | `ffn_{gate,up,down}_exps.weight`, gate/up [H,2048,E_count], down [2048,H,E_count] |
| 5.4 gates | Root `loop_region_gate_1_{0,1}.weight` [1,6144] plus biases | Root `loop_gate_{0,1}.weight` [6144,1] plus biases |

HF uses output-first matrix dimensions. GGUF above uses on-disk GGML axis order. The [converter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/glm.py) already stores `ssm_a = -exp(A_log)` and splits the MLA expansion by head, transposing the K part.

For 5.3 and Flash, honor per-tensor exclusions and FP32 inverse scales on 128×128 E4M3 blocks. Flash's sampled expert gate is FP8 with scale shape [16,32], while its KDA Q and MLA KV expansion are BF16. For the primary 5.4 release, an expert gate [2048,6144] has **U8 UE8M0 scales [2048,192]** for 1×32 blocks. The loader converts these biased exponents to FP32 multipliers. [Z.ai's alternate 5.4-FP8 config](https://huggingface.co/zai-org/GLM-5.4-FP8/blob/main/config.json) uses ordinary 128×128 FP8.

### Execution and caching

* The Flash decoder batches the input projections into one GEMM and the two low-rank expansions into a batched GEMM. [attention.rs #155](https://github.com/guoqingbao/attention.rs/pull/155) fuses convolution, SiLU, Q/K normalization and gate preparation, runs an FP32 channel-wise delta scan and fuses gated RMSNorm with the output cast. Each sequence has independent convolution history and recurrent memory. The output projection and FFN run on the packed batch.
* The indexer scores queries in tiles and shares selections inside a forward call. The CUDA sparse kernel handles the unfinished Flash group and the second GLM-5.4 window in the attention reduction. Gathering past pages and pooling index keys still cost work proportional to context length.
* The paged cache holds latent KV, index keys and Flash pooling logits. GLM-5.3 uses ordinary page reuse. Flash and Loop also snapshot recurrent tensors or local windows at complete page boundaries. Reordered batches use sequence IDs. Resuming at a nonzero offset requires the matching state. The scheduler can split a prompt before its partial last page so the first repeat can reuse the complete pages.
* Tensor parallelism shards the routed experts across ranks. Attention, shared and dense projections, embeddings and KDA are replicated. Non-expert quantized matrices expand to the compute dtype at load time. The FP8 and GGUF expert banks reuse xInfer's MoE loaders and host offload. Fit estimates must account for this expansion and replication.

## Two-GPU memory plan

The host reports two H800 PCIe GPUs of 81,559 MiB each (159.3 GiB aggregate) and 503 GiB host RAM. Estimates below use binary GiB. File totals include all selected decoder shards. Official multimodal files include vision. GGUF projector files are separate. Expert estimates exclude NextN and use GGUF tensor spans or the configured FP8 weights plus scales.

| Release | Files | Backbone routed experts | Planning estimate |
|---|---:|---:|---|
| Flash UD-Q2_K_XL | 101.25 | 92.23 | About 46.1 GiB routed per GPU before replicated tensors. Reserve offload headroom. |
| Flash official FP8 | 305.79 | 283.57 | TP2 with host expert banks and a bounded GPU cache. |
| 5.3 UD-Q2_K_XL | 236.44 | 218.55 | TP2 with host expert banks. |
| 5.4 IQ1_M | 171.17 | 156.45 | TP2 with host expert banks. Reuse the same slots across loop visits. |
| 5.3 / 5.4 primary official | 703.74 / 726.65 | 675.16 / 696.09 | Exceeds combined physical memory. Plan for more RAM, additional hosts or a separate storage-backed expert tier. |

See [MoE offload](moe_offload.md) for host-backed expert caching. The on-disk expert sizes above exclude additional memory for FP32 scales, staging and workspace. Offload reduces VRAM pressure and requires available host RAM. It cannot make the largest checkpoints fit on this host.

The BF16 page layout per rank costs 19,072 bytes/token for Flash (11 × 768 elements plus 34 minimum-width page entries of 32 elements). Add 136 MiB per active sequence or retained snapshot for unsharded FP32 KDA memory and about 4.8 MiB for three BF16 convolution steps. Full DSA costs 95,232 bytes/token (2.91 GiB at 32K) including 21 index histories. The 5.4 local windows add about 3.94 MiB per sequence or snapshot. Budget temporary selections, gathered pages and index scores separately.

## Tool calls

All three profiles select the existing `glm47_moe` XML parser, including local checkpoints whose paths omit “glm”. Tests cover split XML tags, Unicode, incomplete calls and complete argument parsing.

The [5.3](https://huggingface.co/zai-org/GLM-5.3/blob/main/chat_template.jinja), [Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/chat_template.jinja) and [5.4](https://huggingface.co/zai-org/GLM-5.4/blob/main/chat_template.jinja) templates use the same tool protocol. The official tokenizer files have the same Hub blob ID. Observed marker pairs are 154841/154842 for thinking, 154843/154844 for calls, 154845/154846 for responses, 154847/154848 for argument keys and 154849/154850 for values. Honor generation stops 154820, 154827 and 154829. Check GGUF EOT/EOM separately from padding. The sampled 5.3 GGUF declares pad 154821 while HF declares 154820.

## Reproducing the CUDA checks

Install PyTorch, NumPy, safetensors, tokenizers and gguf in a Python environment. The generator writes small checkpoints and an independent PyTorch reference. It does not fetch model files.

```bash
python3 bench/glm5_fixtures.py /tmp/glm5-fixtures
export GLM5_FIXTURES=/tmp/glm5-fixtures
cargo test --features cuda,nccl --lib models::glm5::tests::checkpoints -- --ignored --nocapture
GLM5_TP=2 XINFER_MOE_OFFLOAD=0.5 cargo test --features cuda,nccl \
    --lib models::glm5::tests::checkpoints -- --ignored --nocapture
cargo build --features cuda,nccl --bin xinfer
python3 bench/glm5_server.py "$GLM5_FIXTURES"
XINFER_MOE_OFFLOAD=0.5 python3 bench/glm5_server.py "$GLM5_FIXTURES" --devices 0,1
```

The 12 fixtures cover each plan in BF16, FP8 or MXFP8, GGUF Q8_0 and mixed split GGUF with IQ expert projections. They keep eight selected experts, use a smaller attention budget to exercise eviction, and cross the 128-token loop window. Checks compare all-position logits to PyTorch and final logits across packed prefill, reordered decode and prefix restart. The cosine threshold is 0.985. A preliminary top-two experiment showed that near-tied router scores can change expert selection across batch shapes. Numerical agreement here does not guarantee identical generation.

The optional `production_profiles` test reads `GLM5_METADATA/{5.3,5.3-Flash,5.4}/` with the official JSON configs, a tokenizer and placeholder weights, plus matching `5.3.gguf`, `5.3-Flash.gguf` and `5.4.gguf` metadata files. It checks the full layer schedules and cache layouts without evaluating any released weights.

Additional local HTTP checks used a warm prompt followed by three concurrent requests. A separate run used the published 2,048-token budget and a 2,050-token prompt with six generated tokens. Strata at `60ae5d102` had no GLM-5.3-Flash runtime, so there is no cross-engine throughput comparison.
