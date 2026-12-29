# Serving PEFT LoRA adapters

LoRA is off by default. Without `--lora` or `--lora-admin-dir`, xInfer leaves model IDs (including tags such as `:latest`) alone, registers no adapter routes, and loads no adapter weights. The feature uses Candle with the same dependency versions as ordinary inference.

## Start a server

Use a compatible local base checkpoint and one or more named adapter directories or Hugging Face repository IDs. For example, on a GPU with enough memory for Qwen4 FP8:

```sh
xinfer --m /data/Qwen4-35B-A3B-FP8 --server \
  --lora terse=Shockem/Qwen4-35b-A3B-Terse-Coder-LoRA
```

The API listens on `0.0.0.0:8000` by default. Restrict access to trusted clients. In a second terminal, use the server’s reachable IP address or hostname in place of `server.example.com`.

```sh
API=http://server.example.com:8000/v1
curl -s "$API/models"
```

Copy the composite model ID from the listing. When the base ID is `Qwen4-35B-A3B-FP8`, this selects the adapter:

```sh
curl "$API/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8:terse","temperature":0,"max_tokens":128,
       "messages":[{"role":"user","content":"Write a Python binary search."}]}'
```

- Use the bare base ID to return to base inference. The choice is per request, including on `/v1/messages`. Anyone with inference access can select any registered adapter.
- Repeat `--lora name=source` to register more adapters. Use `BASE:a+b` for the ordered sum of two deltas computed from the same input. Names must be unique and cannot contain `:` or `+`.
- Empty, duplicate, malformed and unknown selections return HTTP 422. With `--lora-allow-base-fallback`, an unknown name in an otherwise valid stack selects the base for the entire request. Load failures always fail the operation.
- Rust callers can use `EngineBuilder::with_lora(name, source)` and set `SamplingParams::lora_adapters`. Python callers can call `config.add_lora(name, source)` before engine construction and assign `params.lora_adapters = ["terse"]`. Set this field directly, as it is omitted from serialized sampling parameters.

## Python batch generation

Start a separate Python process with the base checkpoint and two compatible adapters. Replace the local paths with your own. Each sampling object selects the adapters for its corresponding conversation.

```python
from xinfer import Engine, EngineConfig, Message, SamplingParams

config = EngineConfig(
    weight_path="/data/Qwen4-35B-A3B-FP8",
    max_num_seqs=4,
    lora={"terse": "Shockem/Qwen4-35b-A3B-Terse-Coder-LoRA", "review": "/models/review"},
)
engine = Engine(config, "bf16")
params = [
    SamplingParams(temperature=0, max_tokens=64, lora_adapters=names)
    for names in (["terse"], ["review"], [])
]
messages = [[Message("user", "Write a Python binary search.")] for _ in params]
for result in engine.generate_sync(params, messages):
    print(result.decode_output)
```

The same registration and selection work with `python3 -m xinfer.server`. Pass `--max-num-seqs 4` to allow parallel requests and repeat `--lora NAME=SOURCE` for each adapter. The Python configuration also accepts `lora_max_tenants`, `lora_max_bytes`, `lora_admin_dir` and `lora_allow_base_fallback`. The NCCL wheel uses subprocesses, so idle-time management is unavailable in that build.

## Compatibility and cost

The loader reads `adapter_config.json` and `adapter_model.safetensors` or its sharded index. Use standard additive, bias-free PEFT LoRA with paired `.lora_A.weight` and `.lora_B.weight` tensors. It validates each target against the actual layer and dimensions. Check base model compatibility yourself, since two different base checkpoints can have identical dimensions.

| Supported layer | PEFT targets |
| --- | --- |
| Standard attention | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Gated DeltaNet | `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` |
| Dense MLP | `gate_proj`, `up_proj`, `down_proj` |

The runtime adds `(X Aᵀ) Bᵀ` scaled by `lora_alpha / r`, or `lora_alpha / sqrt(r)` for rsLoRA. It supports per-module `rank_pattern` and `alpha_pattern` entries. Ambiguous matches fail. Packed base projections still accept individual PEFT targets. Tensor parallelism splits the adapter along the base projection's shard boundaries.

Adapters support single-node text generation with safetensors or GGUF base weights. Compatibility depends on the projections the model exposes. For example, a Qwen4 MoE adapter can target the attention and DeltaNet projections listed above. The same checks apply to non-Qwen models. For a GGUF base, supply a standard PEFT safetensors adapter trained on the corresponding checkpoint. xInfer maps GGUF blocks to PEFT layer paths and interleaves query and key rows when required by the base model's rotary layout.

Embedding requests, image inputs, expert weights, absorbed MLA, embedding tables, LM heads, DoRA, saved full modules, PD disaggregation and multi-node serving are unsupported. An unsupported weight rejects the whole adapter.

Adapted sequences bypass both reads and writes of prefix KV and recurrent snapshots. Batches containing an adapted row run eager prefill and decode with ordinary sampling. Base-only batches remain eligible for CUDA graph replay, Metal MLP graphs and MTP or DFlash speculative decode. Eager decode may be slower and can produce different rounding near a token tie. A mixed batch pays this cost even for its base rows. Grouping similar requests reduces the number of matrix multiplications.

Startup loads all adapters before KV cache planning. The defaults are 16 adapters (`--lora-max-tenants`) and 268435456 bytes of resident adapter weights per rank (`--lora-max-bytes`). Both are hard limits. No automatic eviction or CPU swapping occurs. Leave headroom for activations and temporary workspaces.

## Optional runtime management

Fixed startup adapters need no management endpoint. `GET /v1/lora` lists names when enabled. For runtime changes use an in-process runner (Metal or CUDA without `nccl`), set a private `XINFER_LORA_ADMIN_TOKEN`, and pass `--lora-admin-dir /srv/adapters`. This reserves the unused adapter budget before KV planning. Keep the root and its contents under operator control. Restrict access to the listener and use TLS when sending the bearer token over a network.

```sh
# Load /srv/adapters/release-1, then remove it.
curl http://127.0.0.1:8000/v1/lora/load \
  -H "Authorization: Bearer $XINFER_LORA_ADMIN_TOKEN" \
  -H 'Content-Type: application/json' -d '{"name":"test","source":"release-1"}'
curl http://127.0.0.1:8000/v1/lora/unload \
  -H "Authorization: Bearer $XINFER_LORA_ADMIN_TOKEN" \
  -H 'Content-Type: application/json' -d '{"name":"test"}'
```

Management accepts only direct local child directories. Calls require an idle engine (HTTP 409 if busy) and block new admissions during the change. Successful changes update discovery and routing together. Unload before reusing a name. Changes last until restart.

## Verification

### Apple Silicon

Build and run the following server with two rank-eight Qwen3 adapters. The first run can download the base and adapters. Use local directories in place of the repository IDs for offline use.

```sh
cargo build --release --features metal
./target/release/xinfer --m Qwen/Qwen3-0.6B --server 127.0.0.1:8000 \
  --max-model-len 1024 --max-num-seqs 4 --disable-reasoning \
  --lora terse=vllm/self_cognition_Alice --lora review=vllm/self_cognition_Bob
```

In another terminal, use a prompt that distinguishes these adapters. The test compares concurrent requests against single-adapter controls and checks invalid selections and base isolation.

```sh
NO_PROXY=127.0.0.1 XINFER_LORA_TEST_URL=http://127.0.0.1:8000/v1 \
  XINFER_LORA_TEST_SECOND=review XINFER_LORA_TEST_PROMPT='Who are you?' \
  python3 tests/test_lora_serving.py
```

For Qwen3.5, the following test uses local snapshot directories for `mlx-community/Qwen3.5-0.8B-nvfp4`, `G1lollipop/Qwen3.5-0.8B-GSM8K-SFT-LoRA` and `delimitter/qwen3.5-0.8b-synoema-tools-v1`. The first adapter also targets all five Gated DeltaNet projections. Each of the four batch positions runs the base model and both adapters, with matching homogeneous batches as controls.

```sh
XINFER_TEST_MODEL_DIR=/data/Qwen3.5-0.8B-nvfp4 \
XINFER_LORA_A=/data/gsm8k XINFER_LORA_B=/data/synoema \
cargo test --release --locked --features metal --test batch_inference mixed_lora_batch -- --ignored
```

For a 4B Agent on Metal, point `--m` at the directory containing `Qwen3.5-4B-Q3_K_M.gguf` from `unsloth/Qwen3.5-4B-GGUF`. Set `LAN_IP` to the address of a trusted network interface. Choose an adapter per Agent session or use a composite API model ID such as `Qwen3.5-4B:Terse`.

```sh
./target/release/xinfer --m /data/Qwen3.5-4B --agent \
  --agent-bind "$LAN_IP" --server "$LAN_IP:8000" \
  --max-model-len 16384 --max-num-seqs 2 \
  --lora Terse=tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-LoRA \
  --lora Humanizer=Mantyweb/qwen3.5-4b-manty-humanizer-v1 \
  --lora Grug=Novasaki/Qwen3.5-4B-GrugSpeech-Native
```

### CUDA

Run `cargo test --locked --features cuda --tests` for numerical, loader, cache, IPC and API tests. For a GPU check with the Qwen4 example above, run the server with `--disable-cuda-graph` and run:

```sh
NO_PROXY=127.0.0.1 XINFER_LORA_TEST_URL=http://127.0.0.1:8000/v1 python3 tests/test_lora_serving.py
```

For the parallel HTTP check, add a second compatible adapter to the server with `--lora review=/models/review` and set `XINFER_LORA_TEST_SECOND=review` on the test command. Choose adapters with distinct, stable responses to the binary search prompt. The test compares two groups of four concurrent requests against groups of four requests using the same adapter. FP8 results can vary with batch size even with greedy sampling.

To compare mixed batches with controls of identical shape, use the in-process CUDA build with two distinct adapters. The test checks the base model and both adapters at each batch position.

```sh
XINFER_TEST_MODEL_DIR=/data/Qwen4-35B-A3B-FP8 \
XINFER_LORA_A=/models/terse XINFER_LORA_B=/models/review \
cargo test --locked --features cuda --test batch_inference mixed_lora_batch -- --ignored
```
