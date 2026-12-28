"""Offline DFlash2 regression probe using a local Qwen3 tokenizer.

    cargo build --release --features metal
    python3 tests/probes/metal_dflash.py /path/to/Qwen3-0.6B

Requires NumPy and safetensors. Tiny synthetic weights exercise the hybrid
text backbones and Qwen4 PLE/QSA. This is not an acceptance rate benchmark.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from safetensors.numpy import load_file, save_file

from metal_qwen4 import fixture


def target(root, tokenizer, family, moe, case):
    fixture(root, tokenizer, moe)
    config = json.loads((root / "config.json").read_text())
    path = str(root / "model.safetensors")
    weights = load_file(path)
    if family != "4":
        # Dense Qwen3.8 uses the Qwen3.5 text decoder inside the multimodal
        # wrapper. Also test the standalone causal LM and MoE entry points.
        arch = "Qwen3_5Moe" if moe else "Qwen3_5"
        wrapped = family == "3.8"
        arch += "ForConditionalGeneration" if wrapped else "ForCausalLM"
        config.update(
            architectures=[arch], model_type="qwen3_5_moe" if moe else "qwen3_5",
            layer_types=["linear_attention", "full_attention"], output_gate_type="silu",
        )
        config = {k: v for k, v in config.items() if not k.startswith(("hc_", "ple_", "indexer_"))}
        (root / "config.json").write_text(json.dumps(config))
        weights = {k: v for k, v in weights.items()
                   if not any(x in k for x in ("hyper_connection", "indexer", ".ple."))}
        weights["model.norm.weight"] = np.zeros(128, np.float16)
        for layer in range(2):
            for norm in ("input", "post_attention"):
                weights[f"model.layers.{layer}.{norm}_layernorm.weight"] = np.zeros(128, np.float16)
        if wrapped:
            weights = {k.replace("model.", "model.language_model.", 1): v
                       for k, v in weights.items()}
    if case == "full":
        # Both greedy target and draft top-k break ties by lowest token ID.
        weights["lm_head.weight"].fill(0)
    elif case == "partial":
        # Limit the active vocabulary so some predictions match before
        # a rejection. The next step must resume from the retained prefix.
        active = 5 if family == "4" else 4
        weights["lm_head.weight"][active:].fill(0)
    save_file(weights, path)
    return config["vocab_size"]


def draft(root, vocab, causal, ties):
    config = dict(
        architectures=["DFlash2DraftModel"], hidden_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=64, intermediate_size=256,
        rms_norm_eps=1e-6, vocab_size=vocab, max_position_embeddings=1024, block_size=8,
        is_causal=causal, sliding_window=32 if causal else None,
        dflash_config=dict(target_layer_ids=[0, 1], mask_token_id=10, conv_group_size=32,
                           conv_kernel_size=3, selector_rank=16, selector_top_k=16),
    )
    (root / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(42)
    weights = {}

    def add(name, *shape):
        weights[name] = (rng.standard_normal(shape, dtype=np.float32) * 0.02).astype(np.float16)

    add("fc.weight", 128, 256)
    for name in ("norm", "hidden_norm", "layers.0.input_layernorm", "layers.0.post_attention_layernorm"):
        weights[name + ".weight"] = np.ones(128, np.float16)
    for name in ("q", "k"):
        weights[f"layers.0.self_attn.{name}_norm.weight"] = np.ones(64, np.float16)
    for name, n in (("q", 128), ("k", 64), ("v", 64)):
        add(f"layers.0.self_attn.{name}_proj.weight", n, 128)
    add("layers.0.self_attn.o_proj.weight", 128, 128)
    for name in ("up", "gate"):
        add(f"layers.0.mlp.{name}_proj.weight", 256, 128)
    add("layers.0.mlp.down_proj.weight", 128, 256)
    for name in ("attention", "mlp"):
        add(f"layers.0.{name}_conv.base_kernel", 2, 3, 128)
        add(f"layers.0.{name}_conv.kernel_projection.weight", 24, 128)
    for name in ("predecessor", "successor"):
        add(f"candidate_selector.{name}_codebook", vocab, 16)
    if ties:
        weights["candidate_selector.predecessor_codebook"].fill(0)
    add("candidate_selector.hidden_projection.weight", 16, 128)
    save_file(weights, str(root / "model.safetensors"))


def run(model, dtype, drafter=None):
    cmd = [
        "target/release/xinfer", "--m", str(model), "--prompts", "What is the capital of France?",
        "--max-model-len", "1024", "--max-tokens", "24", "--temperature", "0",
        "--seed", "42", "--ignore-eos", "--dtype", dtype,
    ]
    if drafter:
        cmd.extend(["--draft-model", str(drafter)])
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=dict(os.environ, HF_HUB_OFFLINE="1", XINFER_DFLASH_PROFILE="trace"),
                            text=True, timeout=90)
    text = result.stdout
    if result.returncode or "Decoded tokens: 24 " not in text or "Response: " not in text:
        raise RuntimeError(text[-2000:])
    startup, marker, request = text.partition("Metal warmup complete")
    assert marker and "Metal warmup complete" not in request, text[-1500:]
    assert "DF_PROFILE" not in startup and "DFlash2 Stats" not in startup
    assert "Sampling 1 row" not in startup
    expected = "prefill + DFlash2 verification" if drafter else "prefill + decode"
    assert expected in request.splitlines()[0], request[:200]
    accepted = re.findall(r"DF_PROFILE len=\d+ accept=(\d+) graph=false .* width=8", text)
    response = text.split("Response: ", 1)[1].rsplit("\n\n", 1)[0]
    return response, [int(n) for n in accepted]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        model, drafter = Path(tmp) / "target", Path(tmp) / "draft"
        model.mkdir()
        drafter.mkdir()
        for family, moe in [("3.5", False), ("3.5", True), ("3.8", False), ("4", False), ("4", True)]:
            cases = ["reject", "full"]
            if not moe and family != "3.8":
                cases.append("partial")
            for case in cases:
                vocab = target(model, Path(sys.argv[1]), family, moe, case)
                draft(drafter, vocab, family == "4", case == "full")
                dtype = "bf16" if case == "reject" else "f16"
                expected, _ = run(model, dtype)
                actual, accepted = run(model, dtype, drafter)
                assert actual == expected, (family, moe, dtype, actual, expected)
                if case == "partial":
                    assert any(0 < n < 7 for n in accepted), accepted
                else:
                    assert (7 if case == "full" else 0) in accepted, accepted
                print(f"Qwen{family} moe={moe} dtype={dtype} {case} passed", flush=True)
