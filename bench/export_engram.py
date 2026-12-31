"""Prepare the official DeepSeek V4.1 Flash Engram shards for xinfer --ngram."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def export(model, output, copy=False):
    model = model.resolve()
    index = "model.safetensors.index.json"
    metadata = ("config.json", "tokenizer.json", "tokenizer_config.json")
    weights = json.loads((model / index).read_text())["weight_map"]
    tables = {
        f"layers.{layer}.engram.embed.{part}"
        for layer in (1, 14)
        for part in ("weight", "scale")
    }
    if not tables <= weights.keys():
        raise ValueError("Expected both Flash Engram tables and their scales")
    shards = {weights[k] for k in tables}
    selected = {k: v for k, v in weights.items() if v in shards}
    if any(".engram." not in key for key in selected):
        raise ValueError("Expected dedicated Engram shards")
    for name in (*metadata, *shards):
        if Path(name).name != name or not (model / name).is_file():
            raise ValueError(f"Missing or invalid checkpoint file: {name}")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        for name in metadata:
            shutil.copyfile(model / name, stage / name)
        for name in sorted(shards):
            if copy:
                shutil.copyfile(model / name, stage / name)
            else:
                (stage / name).symlink_to(model / name)
        (stage / index).write_text(json.dumps({"weight_map": selected}, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="new directory for --ngram")
    parser.add_argument("--copy", action="store_true", help="copy shards instead of linking")
    args = parser.parse_args()
    export(args.model, args.output, args.copy)
