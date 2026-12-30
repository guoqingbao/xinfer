"""Export Engram and DSpark-3 GGUF files from DeepSeek V4.1 Flash on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

import ml_dtypes
import numpy as np

import export_dspark

TABLES = ((1, 384006168), (14, 384016682))
FORMATS = {"IQ4_NL": (20, 18), "Q8_0": (8, 34)}
CHUNK = 16384  # rows, 4 MiB of FP8 codes
DRAFT = "dspark-3.gguf"
LEVELS = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                   1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
FP8 = np.arange(256, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)


def codebook(kind):
    # A block shares its E8M0 exponent. Choose indices in unscaled E4M3
    # space so the table only needs the peak magnitude and the input byte.
    peak = FP8[:127, None]
    scale = peak / (120 if kind == "IQ4_NL" else 127)
    values = FP8[None, :] / np.where(scale > 0, scale, 1)
    if kind == "IQ4_NL":
        return np.searchsorted((LEVELS[1:] + LEVELS[:-1]) / 2, values).astype("u1")
    return np.rint(np.nan_to_num(values)).clip(-127, 127).astype("i1").view("u1")


def quantize(codes, exponents, kind, lut):
    """Convert groups of 32 FP8 codes and one E8M0 exponent to GGML blocks."""
    x = np.frombuffer(codes, dtype="u1").reshape(-1, 32)
    e = np.frombuffer(exponents, dtype="u1")
    peak = (x & 127).max(axis=1)
    if len(e) != len(x) or np.any(peak == 127) or np.any(e == 255):
        raise ValueError("Invalid Engram block or non-finite FP8 value")
    q = lut[peak[:, None], x]
    if kind == "IQ4_NL":
        # Least-squares scale for the selected nonlinear reconstruction levels.
        levels = LEVELS[q]
        d = np.einsum("ij,ij->i", FP8[x], levels) / np.einsum("ij,ij->i", levels, levels)
        q = q[:, :16] | (q[:, 16:] << 4)
    else:
        d = FP8[peak] / 127
    with np.errstate(over="raise"):
        scales = np.ldexp(d, e.astype("i2") - 127).astype("<f2")
    out = np.empty((len(e), FORMATS[kind][1]), dtype="u1")
    out[:, :2] = scales.view("u1").reshape(-1, 2)
    out[:, 2:] = q
    return out


def header(kind):
    string = export_dspark.string
    name = "DeepSeek V4.1 Flash Engram"
    data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 2)
    for key, value in (("general.name", name), ("general.architecture", "deepseek41")):
        data += string(key) + struct.pack("<I", 8) + string(value)
    data += string("per_layer_token_embd.weight")
    data += struct.pack("<IQQIQ", 2, 256, sum(n for _, n in TABLES), FORMATS[kind][0], 0)
    return data + bytes(-len(data) % 32)


def tensor(model, index, key, dtype, shape):
    shard = Path(index[key])
    if shard.name != str(shard):
        raise ValueError(f"Unexpected shard name {shard}")
    path = model / shard
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError(f"Invalid header in {path}")
        rec = json.loads(f.read(size))[key]
    a, b = rec["data_offsets"]
    if (rec["dtype"] != dtype or rec["shape"] != shape or a < 0
            or b - a != shape[0] * shape[1] or b + 8 + size > path.stat().st_size):
        raise ValueError(f"Invalid tensor {key} in {path}")
    return path, a + 8 + size


def engram(model, output, kind, workers):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    lut = codebook(kind)
    desc = header(kind)
    stride = 8 * FORMATS[kind][1]
    offset = len(desc)
    with output.open("xb", buffering=0) as dest, ThreadPoolExecutor(workers) as pool:
        dest.write(desc)
        for layer, rows in TABLES:
            prefix = f"layers.{layer}.engram.embed."
            wp, w = tensor(model, index, prefix + "weight", "F8_E4M3", [rows, 256])
            sp, s = tensor(model, index, prefix + "scale", "F8_E8M0", [rows, 8])
            with wp.open("rb") as weights, sp.open("rb") as scales:
                def convert(start):
                    count = min(CHUNK, rows - start)
                    x = os.pread(weights.fileno(), 256 * count, w + 256 * start)
                    e = os.pread(scales.fileno(), 8 * count, s + 8 * start)
                    if len(x) != 256 * count or len(e) != 8 * count:
                        raise IOError(f"Short read at layer {layer}, row {start}")
                    block = quantize(x, e, kind, lut)
                    if os.pwrite(dest.fileno(), block, offset + start * stride) != count * stride:
                        raise IOError("Short write to Engram GGUF")

                # Bound the queue and keep storage access mostly sequential.
                for first in range(0, rows, CHUNK * workers * 16):
                    end = min(first + CHUNK * workers * 16, rows)
                    list(pool.map(convert, range(first, end, CHUNK)))
                    print(f"Engram layer {layer}: {end:,}/{rows:,} rows", flush=True)
            offset += rows * stride
    if output.stat().st_size != offset:
        raise IOError("Incorrect Engram file length")


def export(model, output, kind, workers):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if workers < 1:
        raise ValueError("Use at least one worker")
    output.parent.mkdir(parents=True, exist_ok=True)
    table = f"engram-{kind}.gguf"
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(model / name, stage / name)
        with ThreadPoolExecutor(1) as pool:
            draft = pool.submit(export_dspark.export, model, stage / DRAFT)
            engram(model, stage / table, kind, workers)
            draft.result()
        stage.rename(output)
    print(f'--ngram "{output / table}" --draft-model "{output / DRAFT}" --num-speculative-tokens 5')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="official checkpoint directory")
    parser.add_argument("output", type=Path, help="new directory for both GGUFs and tokenizer")
    parser.add_argument("--engram-type", choices=FORMATS, default="IQ4_NL")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args()
    export(args.model, args.output, args.engram_type, args.workers)
