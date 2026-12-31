"""Export the DSpark-3 GGUF from the official DeepSeek V4.1 Flash checkpoint.

Requires NumPy and ml_dtypes. Use export_deepseek41.py to also export Engram.
"""
import argparse
import json
from pathlib import Path
import struct

import ml_dtypes
import numpy as np


def string(s):
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def export(model, output):
    config = json.loads((model / "config.json").read_text())["text_config"]
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted({v for k, v in index.items() if k.startswith("mtp.")}):
        path = model / shard
        with path.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        data = np.memmap(path, dtype="u1", mode="r", offset=8 + size)
        for k, v in header.items():
            if k.startswith("mtp."):
                a, b = v["data_offsets"]
                tensors[k] = (data[a:b], v["shape"], v["dtype"])

    entries = {}
    for i in range(3):
        prefix = f"mtp.{i}."
        out = f"blk.{i}."
        names = {
            "attn_norm": "attn_norm.weight", "attn_sinks": "attn.attn_sink",
            "attn_q_a": "attn.wq_a.weight", "attn_q_a_norm": "attn.q_norm.weight",
            "attn_q_b": "attn.wq_b.weight", "attn_kv": "attn.wkv.weight",
            "attn_kv_a_norm": "attn.kv_norm.weight", "attn_output_a": "attn.wo_a.weight",
            "attn_output_b": "attn.wo_b.weight", "ffn_norm": "ffn_norm.weight",
            "ffn_gate_inp": "ffn.gate.weight",
        }
        for side in ("ffn", "attn"):
            for param in ("fn", "base", "scale"):
                key = f"hc_{side}_{param}"
                names[key] = key
        for name, src in names.items():
            entries[out + name + ".weight"] = prefix + src
        entries[out + "exp_probs_b.bias"] = prefix + "ffn.gate.bias"
        for j, name in enumerate(("gate", "down", "up"), 1):
            entries[out + f"ffn_{name}_shexp.weight"] = prefix + f"ffn.shared_experts.w{j}.weight"
            entries[out + f"ffn_{name}_exps.weight"] = prefix + f"ffn.experts.{{}}.w{j}.weight"
    entries.update({
        "fc.weight": "mtp.0.main_proj.weight", "enc.output_norm.weight": "mtp.0.main_norm.weight",
        "output_norm.weight": "mtp.2.norm.weight", "conf_proj.weight": "mtp.2.confidence_head.proj.weight",
        "markov_w1.weight": "mtp.2.markov_head.embed.weight", "markov_w2.weight": "mtp.2.markov_head.head.weight",
    })
    meta = string("general.architecture") + struct.pack("<I", 8) + string("dflash")
    for key, val in (("block_count", 3), ("block_size", config["dspark_block_size"]),
                     ("expert_count", 128), ("expert_used_count", 3)):
        meta += string("dflash." + key) + struct.pack("<II", 4, val)
    meta += string("dflash.target_layers") + struct.pack("<IIQ3I", 9, 4, 3, *config["dspark_target_layer_ids"])
    desc = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(entries), 6) + meta)
    offset = 0
    for name, src in entries.items():
        data, dims, dtype = tensors[src.format(0)]
        kind = {"F32": 0, "BF16": 30, "F8_E4M3": 30, "I8": 39}[dtype]
        if kind == 39:
            dims = [128, dims[0], dims[1] * 2]
            size = data.size * 128 * 17 // 16
        else:
            size = data.size * (2 if dtype == "F8_E4M3" else 1)
        desc += string(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q"*len(dims), *dims[::-1])
        desc += struct.pack("<IQ", kind, offset)
        offset += (size + 31) & ~31
    with output.open("xb") as f:
        f.write(desc)
        for name, src in entries.items():
            f.write(bytes(-f.tell() % 32))
            for e in range(128 if "{}" in src else 1):
                k = src.format(e)
                data, shape, ty = tensors[k]
                if ty == "I8":
                    x = data.reshape(-1, 16)
                    out = np.empty((len(x), 17), dtype=np.uint8)
                    out[:, 0] = tensors[k.replace(".weight", ".scale")][0]
                    # GGML groups the first 16 values into low nibbles.
                    a, b = x[:, :8], x[:, 8:]
                    out[:, 1::2] = (a & 15) | (b << 4)
                    out[:, 2::2] = (a >> 4) | (b & 240)
                    f.write(out)
                elif ty == "F8_E4M3":
                    n, c = shape
                    sc = tensors[k.replace(".weight", ".scale")][0].reshape(n//32, 1, c//32, 1)
                    x = data.view(ml_dtypes.float8_e4m3fn).reshape(n//32, 32, c//32, 32)
                    f.write(np.ldexp(x.astype(np.float32), sc.astype(np.int32) - 127).astype(ml_dtypes.bfloat16))
                else:
                    f.write(data)
    print(f"DSpark-3: {output.name} ({output.stat().st_size:,} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.model, args.output)


if __name__ == "__main__":
    main()
