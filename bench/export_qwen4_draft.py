#!/usr/bin/env python3
"""Wrap the Qwen4-35B-A3B DFlash2 Q8_0 benchmark pack as GGUF.

From the RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint directory, use the
Strata packer (60ae5d1) with the default Q8_0 weights and BF16 codebooks.

    python3 /path/to/Strata/terminal/tools/dflash2_pack.py model.safetensors config.json df2q8.pack
    python3 /path/to/xinfer/bench/export_qwen4_draft.py df2q8.pack qwen4-dflash2-q8_0.gguf

The two engines can then read the same tensor payloads without requantizing.
"""

import argparse
import math
import shutil
import struct
from pathlib import Path


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def tensors():
    # Keys in the pack, GGUF names, storage types and GGUF dimensions.
    yield "fc.weight", "fc.weight", "q8_0", (10240, 2048)
    yield "hidden_norm.weight", "enc.output_norm.weight", "f32", (2048,)
    yield "norm.weight", "output_norm.weight", "f32", (2048,)
    for i in range(5):
        prefix, block = f"layers.{i}.", f"blk.{i}."
        for proj, size in [("q", 2048), ("k", 256), ("v", 256), ("o", 2048)]:
            key = "output" if proj == "o" else proj
            yield (
                prefix + f"self_attn.{proj}_proj.weight",
                block + f"attn_{key}.weight",
                "q8_0",
                (2048, size),
            )
        for proj in ("gate", "up", "down"):
            shape = (6144, 2048) if proj == "down" else (2048, 6144)
            yield prefix + f"mlp.{proj}_proj.weight", block + f"ffn_{proj}.weight", "q8_0", shape
        for src, dst in [("attention", "attn"), ("mlp", "ffn")]:
            yield (
                prefix + src + "_conv.kernel_projection.weight",
                block + dst + "_conv_proj.weight",
                "q8_0",
                (2048, 512),
            )
            yield prefix + src + "_conv.base_kernel", block + dst + "_conv_base", "f32", (
                2048,
                2,
                2,
            )
        for src, dst in [
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "ffn_norm"),
        ]:
            yield prefix + src + ".weight", block + dst + ".weight", "f32", (2048,)
        for key in ("q", "k"):
            yield (
                prefix + f"self_attn.{key}_norm.weight",
                block + f"attn_{key}_norm.weight",
                "f32",
                (128,),
            )
    yield "candidate_selector.hidden_projection.weight", "selector_hidden.weight", "q8_0", (
        2048,
        256,
    )
    for key in ("predecessor", "successor"):
        yield f"candidate_selector.{key}_codebook", f"selector_{key}.weight", "bf16", (256, 248320)


def header(src, file_size):
    magic, version, length = struct.unpack("<4sII", src.read(12))
    if magic != b"DF2P" or version != 1 or not 0 < length <= 65536:
        raise ValueError("Expected a DFlash2 v1 pack")
    lines = src.read(length).decode().splitlines()
    cfg = dict(line.split()[1:] for line in lines if line.startswith("cfg "))
    expected = dict(
        hidden=2048,
        layers=5,
        heads=16,
        kv_heads=2,
        head_dim=128,
        inter=6144,
        window=2048,
        block=8,
        conv_group=16,
        conv_kernel=2,
        mask_token=248077,
        rank=256,
        top_k=16,
        vocab=248320,
        causal=1,
        taps="19,23,27,31,35",
    )
    if (
        any(cfg[key] != str(value) for key, value in expected.items())
        or float(cfg["rope_theta"]) != 1e7
        or float(cfg["eps"]) != 1e-6
    ):
        raise ValueError("Expected the Qwen4-35B-A3B DFlash2 architecture")

    remaining = {key: (name, kind, dims) for key, name, kind, dims in tensors()}
    count = len(remaining)
    info = bytearray()
    end = 0
    for line in lines:
        if not line.startswith("t "):
            continue
        _, key, dtype, *fields = line.split()
        rows, cols, offset, size = map(int, fields)
        name, kind, dims = remaining.pop(key)
        # DF2P flattens the first two axes of the convolution kernels.
        shape = (1, dims[0]) if len(dims) == 1 else (dims[0], math.prod(dims[1:]))
        type_id, block, width = {"q8_0": (8, 32, 34), "f32": (0, 1, 4), "bf16": (30, 1, 2)}[kind]
        if (
            dtype != kind
            or (cols, rows) != shape
            or size != cols * rows // block * width
            or offset < end
            or offset % 32
            or src.tell() + offset + size > file_size
        ):
            raise ValueError(f"Unexpected layout for {key}")
        end = offset + size
        info += string(name) + struct.pack("<I", len(dims))
        info += struct.pack(f"<{len(dims)}QIQ", *dims, type_id, offset)
    if remaining:
        raise ValueError(f"Missing tensors: {sorted(remaining)}")

    meta = {
        "general.architecture": struct.pack("<I", 8) + string("dflash"),
        "general.name": struct.pack("<I", 8) + string("Qwen4 DFlash2 Q8_0"),
        "tokenizer.ggml.mask_token_id": struct.pack("<II", 4, 248077),
    }
    for key, value in {
        "embedding_length": 2048,
        "block_count": 5,
        "attention.head_count": 16,
        "attention.head_count_kv": 2,
        "attention.key_length": 128,
        "attention.value_length": 128,
        "feed_forward_length": 6144,
        "selector_rank": 256,
        "selector_top_k": 16,
        "block_size": 8,
        "attention.sliding_window": 2048,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "context_length": 1048576,
    }.items():
        meta["dflash." + key] = struct.pack("<II", 4, value)
    meta["dflash.attention.causal"] = struct.pack("<I?", 7, True)
    # GGUF uses hidden-state indices, including the embedding at index zero.
    meta["dflash.target_layers"] = struct.pack("<IIQ5I", 9, 4, 5, 20, 24, 28, 32, 36)
    meta["dflash.rope.freq_base"] = struct.pack("<If", 6, 1e7)
    meta["dflash.attention.layer_norm_rms_epsilon"] = struct.pack("<If", 6, 1e-6)
    data = struct.pack("<4sIQQ", b"GGUF", 3, count, len(meta))
    data += b"".join(string(k) + v for k, v in meta.items()) + info
    return data + bytes(-len(data) % 32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        with args.pack.open("rb") as src:
            prefix = header(src, args.pack.stat().st_size)
            with args.output.open("xb") as dst:
                dst.write(prefix)
                shutil.copyfileobj(src, dst, length=1024 * 1024)
    except (OSError, ValueError, KeyError, struct.error) as exc:
        parser.error(f"Cannot export {args.pack} to {args.output} ({exc})")
