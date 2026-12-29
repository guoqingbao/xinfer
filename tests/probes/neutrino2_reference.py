"""Produce CPU-only compact BF16 reference logits for the optional CUDA regression test."""

import argparse
import re
from pathlib import Path

import torch
from fermion._neutrino2._gpu import _model
from jinja2 import Environment
from tokenizers import Tokenizer


def prompt_ids(directory):
    template = (directory / "chat_template.jinja").read_text(encoding="utf-8")
    # Generation regions are tokenizer annotations. Preserve their whitespace controls.
    template = re.sub(r"{%(-?)\s*(?:end)?generation\s*(-?)%}", r"{#\1 generation \2#}", template)
    env = Environment(trim_blocks=True, lstrip_blocks=True)
    text = env.from_string(template).render(
        messages=[{"role": "user", "content": "What is the capital of France? Give only the city name."}],
        reasoning_effort="none",
        add_generation_prompt=True,
    )
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    return tokenizer.encode(text, add_special_tokens=False).ids


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prompt = prompt_ids(args.weights.parent)
    if len(prompt) != 47:
        raise ValueError("The chat template or tokenizer differs from the Rust test fixture")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    _model.set_forge_compile(False)
    weights = _model.load_packed_weights(
        str(args.weights), device="cpu", memory_mode="compact", dtype=torch.bfloat16
    )
    model = _model.Neutrino2ForgeModel(weights).eval()
    # Recompute each prefix to test the cached implementation independently.
    for ids in ([3], prompt, prompt + [3967], prompt + [3967, 200010]):
        hidden = model.forward_hidden(torch.tensor([ids]))
        logits = model.lm_logits(hidden[:, -1]).float()
        print(len(ids), torch.topk(logits, 8))
        logits.numpy().astype("<f4").tofile(args.output / f"ref{len(ids)}.bin")


if __name__ == "__main__":
    main()
