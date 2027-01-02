"""Generate small GLM text checkpoints locally. No downloads.

Requires torch, tokenizers, safetensors, numpy and gguf.
"""

import json
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

torch.set_num_threads(2)
W = 256
H = 4
D = 64
E = 16
TOP = 32
ROUTES = 8
R = 128
I = 64
V = 512
TOKENS = [
    "<unk>",
    "<s>",
    "</s>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<think>",
    "</think>",
] + [f"w{i}" for i in range(11, V)]
TEMPLATE = "{% for m in messages %}{{ m.content }} {% endfor %}"
Q = gguf.GGMLQuantizationType


def iq(shape, kind, rng):
    # Synthetic codebook indices. Keep scales finite, including the four
    # split half-precision scale nibbles in IQ1_M.
    block, size = gguf.GGML_QUANT_SIZES[kind]
    data = rng.integers(
        256, size=(*shape[:-1], shape[-1] // block, size), dtype=np.uint8
    )
    if kind == Q.IQ1_M:
        scale = np.float16(0.002).view(np.uint16)
        for j in range(4):
            k = 49 + 2 * j
            data[..., k] = (data[..., k] & 15) | int(
                ((int(scale) >> (4 * j)) & 15) << 4
            )
    else:
        data[..., :2] = np.frombuffer(np.float16(0.00025).tobytes(), dtype=np.uint8)
    return data.reshape(*shape[:-1], -1)


def k_block(x, kind):
    # Fixed positive scales per 256-element block. Pack signed test
    # values into the ggml low/high bit planes and scale fields.
    a = x.numpy().reshape(-1, 256)
    if kind == Q.Q6_K:
        step = 0.004
        v = (
            np.clip(np.rint(a / step) + 32, 0, 63)
            .astype(np.uint8)
            .reshape(-1, 2, 4, 32)
        )
        lo = (v[:, :, :2, :] & 15) | ((v[:, :, 2:, :] & 15) << 4)
        hi = sum((v[:, :, j] >> 4) << (2 * j) for j in range(4))
        raw = np.ones((len(a), 210), np.uint8)
        raw[:, :128] = lo.reshape(-1, 128)
        raw[:, 128:192] = hi.reshape(-1, 64)
        raw[:, -2:] = np.frombuffer(np.float16(step).tobytes(), np.uint8)
    else:
        bits = 4 if kind == Q.Q4_K else 5
        mid = 1 << (bits - 1)
        step = 0.1 / mid
        v = (
            np.clip(np.rint(a / step) + mid, 0, 2 * mid - 1)
            .astype(np.uint8)
            .reshape(-1, 8, 32)
        )
        raw = np.ones((len(a), 144 + (bits - 4) * 32), np.uint8)
        raw[:, :4] = np.frombuffer(
            np.array([step, 0.1], np.float16).tobytes(), np.uint8
        )
        raw[:, 12:16] = 17
        if bits == 5:
            raw[:, 16:48] = sum((v[:, j] >> 4) << j for j in range(8))
        raw[:, -128:] = ((v[:, ::2] & 15) | ((v[:, 1::2] & 15) << 4)).reshape(-1, 128)
    return raw.reshape(*x.shape[:-1], -1)


def generate(root, arch, fmt):
    torch.manual_seed(814)
    rng = np.random.default_rng(742)
    folder = root / (arch + "-" + fmt)
    folder.mkdir(parents=True, exist_ok=True)
    flash = arch == "glm5-next"
    loop = arch == "glm-loop"
    mx = fmt == "mxfp8"
    gg = fmt in ("q8", "iq")
    b = 0 if flash else 32
    n = 4
    types = ["full"] * 4 if flash else ["full", "full", "shared", "full"]
    layers = [
        "linear_attention",
        "linear_attention",
        "deepseek_sparse_attention",
        "linear_attention",
    ]
    top = TOP
    t = {
        "num_attention_heads": H,
        "num_key_value_heads": H,
        "num_hidden_layers": n,
        "head_dim": 0 if flash else D,
        "hidden_size": W,
        "intermediate_size": W,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 4096,
        "vocab_size": V,
        "moe_intermediate_size": W,
        "n_shared_experts": 1,
        "n_routed_experts": E,
        "num_experts_per_tok": ROUTES,
        "n_group": 1,
        "topk_group": 1,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": True,
        "first_k_dense_replace": 1,
        "q_lora_rank": R,
        "kv_lora_rank": R,
        "qk_nope_head_dim": D,
        "qk_rope_head_dim": b,
        "v_head_dim": D,
        "index_head_dim": I,
        "index_n_heads": H,
        "index_topk": top,
        "indexer_types": types,
    }
    if flash:
        t.update(
            layer_types=layers,
            linear_attn_config={
                "num_heads": H,
                "head_dim": D,
                "short_conv_kernel_size": 4,
                "gate_lower_bound": -5.0,
            },
            hc_mult=4,
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
            swiglu_limit=10.0,
            index_kpool=4,
            index_kpool_always_select_tail=True,
        )
    else:
        t["rope_parameters"] = {"rope_theta": 8000000, "rope_type": "default"}
    if loop:
        t.update(
            loop_prelude_layers=1,
            loop_layers=2,
            loop_coda_layers=1,
            loop_cycles=2,
            loop_swa_window=128,
        )
    architecture = (
        "Glm5NextForConditionalGeneration"
        if flash
        else "GlmLoopForConditionalGeneration"
        if loop
        else "GlmMoeDsaForCausalLM"
    )
    config = {"text_config": t, "vision_config": {}} if flash or loop else t
    config.update(
        architectures=[architecture],
        model_type=arch.replace("-", "_"),
        eos_token_id=[2],
        tie_word_embeddings=False,
    )
    if fmt in ("fp8", "mxfp8"):
        config["quantization_config"] = {
            "quant_method": fmt,
            "fmt": "e4m3",
            "weight_block_size": [1, 32] if mx else [128, 128],
            "scale_fmt": "ue8m0" if mx else "float",
        }
    if gg:
        writer = gguf.GGUFWriter(
            folder / "model.gguf",
            arch,
            small_first_shard=flash and fmt == "iq",
            split_max_tensors=70 if fmt == "iq" else 0,
        )
        writer.add_name("glm-test")
        writer.add_tokenizer_model("llama")
        writer.add_token_list(TOKENS)
        writer.add_token_scores([-1.0] * V)
        writer.add_token_types([2, 3, 3] + [1] * (V - 3))
        writer.add_bos_token_id(1)
        writer.add_eos_token_id(2)
        writer.add_unk_token_id(0)
        writer.add_chat_template(TEMPLATE)
        meta = {
            "context_length": 4096,
            "embedding_length": W,
            "block_count": n + (0 if loop else 1),
            "nextn_predict_layers": 0 if loop else 1,
            "feed_forward_length": W,
            "attention.head_count": H,
            "attention.head_count_kv": [0, 0, 1, 0] if flash else 1,
            "attention.key_length": R + b,
            "attention.value_length": R,
            "attention.key_length_mla": D + b,
            "attention.value_length_mla": D,
            "attention.layer_norm_rms_epsilon": 1e-5,
            "expert_count": E,
            "expert_used_count": ROUTES,
            "expert_weights_norm": True,
            "expert_weights_scale": 2.5,
            "expert_feed_forward_length": W,
            "expert_gating_func": 2,
            "expert_shared_count": 1,
            "expert_group_count": 1,
            "expert_group_used_count": 1,
            "leading_dense_block_count": 1,
            "vocab_size": V,
            "rope.dimension_count": b,
            "attention.kv_lora_rank": R,
            "attention.q_lora_rank": R,
            "attention.indexer.head_count": H,
            "attention.indexer.key_length": I,
            "attention.indexer.top_k": top,
        }
        if flash:
            meta.update(
                {
                    "ssm.conv_kernel": 4,
                    "kda.head_dim": D,
                    "kda.gate_lower_bound": -5.0,
                    "attention.indexer.kpool": 4,
                    "hyper_connection.count": 4,
                    "hyper_connection.epsilon": 1e-6,
                    "hyper_connection.sinkhorn_iterations": 20,
                    "swiglu_clamp_exp": [10.0] * n,
                    "swiglu_clamp_shexp": [10.0] * n,
                }
            )
        else:
            meta.update(
                {
                    "rope.freq_base": 8000000.0,
                    "attention.indexer.types": [s == "full" for s in types],
                }
            )
        if loop:
            meta.update(
                {
                    "attention.sliding_window": 128,
                    "loop.start": 1,
                    "loop.end": 3,
                    "loop.count": 2,
                }
            )
        for key, val in meta.items():
            {
                int: writer.add_uint32,
                float: writer.add_float32,
                bool: writer.add_bool,
                list: writer.add_array,
            }[type(val)](arch + "." + key, val)
    tensors = {}
    weights = {}

    def put(hf, key, x, quant=False):
        x = x.contiguous()
        if gg:
            if fmt == "iq" and "_exps" in key:
                kind = Q.IQ1_M if loop else Q.IQ3_XXS if "down" in key else Q.IQ2_XS
                writer.add_tensor(key, iq(x.shape, kind, rng), raw_dtype=kind)
            elif (
                fmt == "iq"
                and x.ndim >= 2
                and x.size(-1) % 256 == 0
                and any(
                    s in key
                    for s in (
                        "token_embd",
                        "output.",
                        "attn_q.",
                        "attn_v.",
                        "attn_k.",
                        "attn_q_a.",
                        "ffn_gate.",
                        "ffn_down",
                        "ffn_up",
                        "ffn_gate_shexp",
                    )
                )
                and "indexer" not in key
            ):
                kind = (
                    Q.Q6_K
                    if loop or any(s in key for s in ("ffn_down", "attn_k.", "attn_v."))
                    else Q.Q4_K
                    if key == "output.weight"
                    else Q.Q5_K
                )
                if key == "token_embd.weight" and loop:
                    kind = Q.Q4_K
                writer.add_tensor(key, k_block(x, kind), raw_dtype=kind)
            elif (
                x.ndim >= 2
                and x.size(-1) % 32 == 0
                and not any(
                    k in key
                    for k in ("indexer.proj", "compressor_ape", "gate_inp", "loop_gate")
                )
            ):
                writer.add_tensor(
                    key, gguf.quantize(x.numpy(), Q.Q8_0), raw_dtype=Q.Q8_0
                )
            else:
                writer.add_tensor(key, x.numpy())
        elif quant and fmt != "bf16":
            by, bx = config["quantization_config"]["weight_block_size"]
            a, c = x.shape
            ex = torch.randint(-11, -8, ((a + by - 1) // by, (c + bx - 1) // bx))
            scales = 2.0**ex
            tensors[hf + "_scale_inv"] = (ex + 127).byte() if mx else scales
            tensors[hf] = (
                (x / scales.repeat_interleave(by, 0).repeat_interleave(bx, 1)[:a, :c])
                .clamp(-448, 448)
                .to(torch.float8_e4m3fn)
            )
        else:
            tensors[hf] = (
                x
                if "e_score" in hf
                or ".gate.weight" in hf
                or "hc_" in hf
                or "A_log" in hf
                or "dt_bias" in hf
                else x.bfloat16()
            )

        if not gg:
            y = tensors[hf].float()
            if hf + "_scale_inv" in tensors:
                y *= scales.repeat_interleave(by, 0).repeat_interleave(bx, 1)[:a, :c]
            if "kv_b_proj" in hf:
                y = y.view(H, 2 * D, R)
                weights[key + "attn_k_b.weight"] = y[:, :D].transpose(1, 2)
                weights[key + "attn_v_b.weight"] = y[:, D:]
            elif ".mlp.experts." in hf:
                _, idx, k, _ = hf.split("mlp.")[-1].split(".")
                weights.setdefault(
                    key + "ffn_" + k[:-5] + "_exps.weight", torch.empty(E, W, W)
                )[int(idx)] = y
            else:
                weights[key] = -y.exp() if "A_log" in hf else y

    base = "model.language_model." if loop or flash else "model."

    def rand(*shape):
        return torch.randn(*shape) * (0.5 / shape[-1] ** 0.5)

    put(base + "embed_tokens.weight", "token_embd.weight", rand(V, W))
    put(base + "norm.weight", "output_norm.weight", torch.ones(W))
    put("lm_head.weight", "output.weight", rand(V, W))
    if loop:
        for j in range(2):
            for suffix, x in [("weight", rand(1, W)), ("bias", rand(1))]:
                put(f"loop_region_gate_1_{j}.{suffix}", f"loop_gate_{j}.{suffix}", x)
    for i in range(n):
        a = f"{base}layers.{i}."
        g = f"blk.{i}."

        def add(name, key, x, quant=False, a=a, g=g):
            put(a + name, g + key, x, quant)

        def proj(name, key, x, quant=False):
            add("self_attn." + name + ".weight", key + ".weight", x, quant)

        for name, key in [
            ("input_layernorm", "attn"),
            ("post_attention_layernorm", "ffn"),
        ]:
            add(name + ".weight", key + "_norm.weight", torch.ones(W))
            if flash:
                for role, x in [
                    ("base", torch.randn(24) * 0.1),
                    ("scale", torch.ones(3) * 0.2),
                    ("fn", rand(24, 4 * W)),
                ]:
                    name = f"hc_{key}_{role}"
                    add(name, name + ".weight", x)
        if flash and layers[i] == "linear_attention":
            for k in "qkv":
                proj(k + "_proj", "attn_" + k, rand(H * D, W))
                proj(k + "_conv1d", "ssm_conv1d_" + k, rand(H * D, 1, 4))
            for k in "fg":
                proj(k + "_a_proj", "ssm_" + k + "_a", rand(D, W))
                proj(k + "_b_proj", "ssm_" + k + "_b", rand(H * D, D))
            proj("b_proj", "ssm_beta", rand(H, W))
            proj("o_norm", "ssm_norm", torch.ones(D))
            proj("o_proj", "attn_output", rand(W, H * D))
            log = rand(H)
            add("self_attn.A_log", "ssm_a", -log.exp() if gg else log)
            add("self_attn.dt_bias", "ssm_dt.bias", rand(H * D))
        else:
            proj("q_a_proj", "attn_q_a", rand(R, W), True)
            proj("q_a_layernorm", "attn_q_a_norm", torch.ones(R))
            proj("q_b_proj", "attn_q_b", rand(H * (D + b), R), True)
            proj("kv_a_proj_with_mqa", "attn_kv_a_mqa", rand(R + b, W), True)
            proj("kv_a_layernorm", "attn_kv_a_norm", torch.ones(R))
            kv = rand(H, 2 * D, R)
            if gg:
                proj("", "attn_k_b", kv[:, :D].transpose(1, 2))
                proj("", "attn_v_b", kv[:, D:])
            else:
                add("self_attn.kv_b_proj.weight", "", kv.flatten(0, 1), not flash)
            proj("o_proj", "attn_output", rand(W, H * D), True)
            if types[i] == "full":
                proj("indexer.wq_b", "indexer.attn_q_b", rand(H * I, R), not flash)
                proj("indexer.wk", "indexer.attn_k", rand(I, W), not flash)
                proj("indexer.weights_proj", "indexer.proj", rand(H, W))
                proj("indexer.k_norm", "indexer.k_norm", torch.ones(I))
                add("self_attn.indexer.k_norm.bias", "indexer.k_norm.bias", rand(I))
                if flash:
                    for k, x in [("ape", rand(4, I)), ("gate", rand(I, W))]:
                        add(
                            "self_attn.indexer.index_kpool_compress_" + k,
                            "indexer_compressor_" + k + ".weight",
                            x,
                        )
        if i:
            add("mlp.gate.weight", "ffn_gate_inp.weight", rand(E, W))
            add("mlp.gate.e_score_correction_bias", "exp_probs_b.bias", rand(E))
        for k in ["gate", "up", "down"]:
            add(
                "mlp." + ("shared_experts." if i else "") + k + "_proj.weight",
                "ffn_" + k + ("_shexp" if i else "") + ".weight",
                rand(W, W),
                True,
            )
            if i:
                x = rand(E, W, W)
                if gg:
                    add("", "ffn_" + k + "_exps.weight", x)
                else:
                    for j in range(E):
                        add(f"mlp.experts.{j}.{k}_proj.weight", "", x[j], True)
    if gg:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        for t in (
            t for f in sorted(folder.glob("*.gguf")) for t in gguf.GGUFReader(f).tensors
        ):
            weights[t.name] = torch.tensor(
                gguf.dequantize(t.data, t.tensor_type), dtype=torch.float32
            )
    else:
        (folder / "config.json").write_text(json.dumps(config))
        tok = Tokenizer(
            models.WordLevel({k: i for i, k in enumerate(TOKENS)}, unk_token="<unk>")
        )
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(folder / "tokenizer.json"))
        (folder / "tokenizer_config.json").write_text(
            json.dumps(
                {"chat_template": TEMPLATE, "eos_token": "</s>", "bos_token": "<s>"}
            )
        )
        save_file(tensors, folder / "model.safetensors")

    logits = reference(weights, flash, loop, types)
    (folder / "reference.json").write_text(
        json.dumps(logits.flatten().tolist(), allow_nan=False)
    )


def reference(weights, flash, loop, types):
    """Full causal PyTorch reference with expanded K/V, no caching or paging."""
    import torch.nn.functional as F

    n = 131 if loop else 67
    ids = (torch.arange(n) * 71 + 13) % 500 + 11
    x = weights["token_embd.weight"][ids]
    if flash:
        x = x[:, None, :].repeat(1, 4, 1)
    norm = lambda z: F.rms_norm(z, (z.size(-1),), eps=1e-5)
    pos = torch.arange(n)
    causal = pos[None, :] <= pos[:, None]
    first = {}

    def rope(z):
        if flash:
            return z
        freq = pos[:, None, None] * 8000000.0 ** (-torch.arange(16) / 16)
        a, b = z[..., ::2], z[..., 1::2]
        return torch.stack(
            [a * freq.cos() - b * freq.sin(), b * freq.cos() + a * freq.sin()], -1
        ).flatten(-2)

    def layer(x, i, second=False):
        nonlocal mask

        def w(k, suffix=".weight"):
            return weights[f"blk.{i}." + k + suffix]

        def mix(x, k, op):
            if not flash:
                return x + op(norm(x))
            a = "hc_" + k + "_"
            u = F.linear(norm(x.flatten(1)), w(a + "fn"))
            scale = w(a + "scale").repeat_interleave(torch.tensor([4, 4, 16]))
            pre, post, m = (u * scale + w(a + "base")).split([4, 4, 16], 1)
            m = m.view(n, 4, 4).softmax(-1) + 1e-6
            for j in range(20):
                if j:
                    m = m / (m.sum(2, True) + 1e-6)
                m = m / (m.sum(1, True) + 1e-6)
            z = ((pre.sigmoid() + 1e-6)[:, :, None] * x).sum(1)
            return (
                m.transpose(1, 2) @ x
                + 2 * post.sigmoid()[:, :, None] * op(norm(z))[:, None]
            )

        def kda(z):
            def conv(k):
                a = F.linear(z, w("attn_" + k)).T[None]
                b = F.conv1d(a, w("ssm_conv1d_" + k), padding=3, groups=H * D)
                return F.silu(b[0, :, :n].T).reshape(n, H, D)

            def unit(t):
                return t / (t.square().sum(-1, True) + 1e-6).sqrt()

            def low(k):
                return F.linear(
                    F.linear(z, w("ssm_" + k + "_a")), w("ssm_" + k + "_b")
                ).reshape(n, H, D)

            q, k, v = unit(conv("q")), unit(conv("k")), conv("v")
            beta = F.linear(z, w("ssm_beta")).sigmoid()
            f = low("f") + w("ssm_dt", ".bias").reshape(H, D)
            decay = (-5 * (-w("ssm_a", "")[:, None] * f).sigmoid()).exp()
            state = torch.zeros(H, D, D)
            out = []
            for j in range(n):
                state *= decay[j, :, :, None]
                delta = v[j] - (state * k[j, :, :, None]).sum(1)
                state += beta[j, :, None, None] * k[j, :, :, None] * delta[:, None, :]
                out.append((state * q[j, :, :, None]).sum(1) / D**0.5)
            return F.linear(
                (norm(torch.stack(out)) * low("g").sigmoid()).flatten(1),
                w("attn_output"),
            )

        def mla(z):
            nonlocal mask
            qa = norm(F.linear(z, w("attn_q_a")))
            q = F.linear(qa, w("attn_q_b")).view(n, H, -1)
            kv = F.linear(z, w("attn_kv_a_mqa"))
            a = norm(kv[:, :R])
            k = torch.einsum("nr,hrd->nhd", a, w("attn_k_b"))
            v = torch.einsum("nr,hdr->nhd", a, w("attn_v_b"))
            if not flash:
                q = torch.cat([q[:, :, :D], rope(q[:, :, D:])], 2)
                k = torch.cat([k, rope(kv[:, None, R:]).expand(-1, H, -1)], 2)
            if types[i] == "full" and not second:
                iq = F.linear(qa, w("indexer.attn_q_b")).view(n, H, I)
                ik = F.layer_norm(
                    F.linear(z, w("indexer.attn_k")),
                    (I,),
                    w("indexer.k_norm"),
                    w("indexer.k_norm", ".bias"),
                    1e-6,
                )
                g = 4 if flash else 1
                if flash:
                    m = n // g * g
                    gate = F.linear(z, w("indexer_compressor_gate"))[:m].reshape(
                        -1, g, I
                    )
                    p = (gate + w("indexer_compressor_ape")).softmax(1)
                    ik = (ik[:m].reshape(-1, g, I) * p).sum(1)
                else:
                    iq[:, :, :32] = rope(iq[:, :, :32])
                    ik[:, :32] = rope(ik[:, None, :32]).squeeze(1)
                scores = (
                    (iq @ ik.T).relu() * F.linear(z, w("indexer.proj"))[:, :, None]
                ).sum(1)
                mask = causal.clone()
                for j in range(n):
                    groups = (j + 1) // g
                    if groups > TOP // g:
                        picks = scores[j, :groups].topk(TOP // g).indices
                        mask[j, : groups * g] = False
                        mask[j, (picks[:, None] * g + torch.arange(g)).flatten()] = True
            if second:
                old_k, old_v, old_mask = first[i]
                k = torch.cat([old_k, k])
                v = torch.cat([old_v, v])
                mask = torch.cat(
                    [old_mask, causal & (pos[:, None] - pos[None, :] < 128)], 1
                )
            else:
                first[i] = (k, v, mask)
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask
            )
            return F.linear(out.transpose(0, 1).reshape(n, -1), w("attn_output"))

        def mlp(z):
            def ff(s):
                def lin(a, k):
                    return a @ w("ffn_" + k + s).transpose(-1, -2)

                g, u = lin(z, "gate"), lin(z, "up")
                if flash:
                    g, u = g.clamp(max=10), u.clamp(-10, 10)
                return lin(F.silu(g) * u, "down")

            if i == 0:
                return ff("")
            score = F.linear(z, w("ffn_gate_inp")).sigmoid()
            ids = (score + w("exp_probs_b", ".bias")).topk(ROUTES).indices
            score = score * torch.zeros_like(score).scatter_(1, ids, 1.0)
            return ff("_shexp") + 2.5 * (
                ff("_exps") * F.normalize(score, p=1).T[:, :, None]
            ).sum(0)

        return mix(mix(x, "attn", kda if flash and i != 2 else mla), "ffn", mlp)

    mask = None
    if loop:
        x = layer(x, 0)
        for j in range(2):
            a = f"loop_gate_{j}"
            gate = F.linear(
                F.rms_norm(x, (W,)), weights[a + ".weight"], weights[a + ".bias"]
            ).sigmoid()
            x = x + gate * (layer(layer(x, 1, j == 1), 2, j == 1) - x)
        x = layer(x, 3)
    else:
        for i in range(4):
            x = layer(x, i)
    if flash:
        x = x.mean(1)
    return F.linear(norm(x), weights["output.weight"])


if __name__ == "__main__":
    for family in ["glm5-next", "glm-dsa", "glm-loop"]:
        for fmt in ["bf16", "mxfp8" if family == "glm-loop" else "fp8", "q8", "iq"]:
            generate(Path(sys.argv[1]), family, fmt)
