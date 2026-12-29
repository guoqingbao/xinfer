"""Reproduce the single-sequence Neutrino-2 long-context test on an idle GPU."""

import argparse
import os
import random
import re
import subprocess
from pathlib import Path

from tokenizers import Tokenizer


def make_prompt(tokenizer, count):
    head = (
        "I have an archive of event records. The project keyword is BLUEBERRY. "
        "Remember that keyword until I ask you about it at the end.\n"
    )
    tail = (
        "\nWhat was the project keyword given at the start? Write that keyword first on its own line. "
        "Then list the integers from 1 to 500 in ascending order, separated by commas. Do not skip any numbers."
    )
    words = (
        "archive meeting record contact calendar pending item report shipping desk inventory storage "
        "delivery research room budget reservation item document folder offices contract receipt workshop note"
    ).split()
    text = head + " ".join(random.Random(436).choices(words, k=count))
    return tokenizer.decode(tokenizer.encode(text, add_special_tokens=False).ids[:count]) + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--binary", default="./target/release/xinfer")
    parser.add_argument("--kv", choices=["auto", "q8_0"], default="auto")
    parser.add_argument("--eager", action="store_true", help="Disable CUDA graph replay")
    args = parser.parse_args()
    root = args.model if args.model.is_dir() else args.model.parent
    prompt = make_prompt(Tokenizer.from_file(str(root / "tokenizer.json")), 9400)

    def gpu_pids():
        return set(subprocess.check_output(
            ["nvidia-smi", "-i", args.gpu, "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).split())

    if gpu_pids():
        raise SystemExit(f"GPU {args.gpu} already has compute processes. Select an idle device.")
    observed = set()
    run = subprocess.Popen(
        [
            args.binary, "--m", str(args.model), "--max-model-len", "10240", "--max-num-seqs", "1",
            "--max-tokens", "512", "--temperature", "0", "--disable-reasoning",
            "--kvcache-dtype", args.kv, "--prompts", prompt,
            *(["--disable-cuda-graph"] if args.eager else []),
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        while True:
            try:
                output, _ = run.communicate(timeout=1)
                break
            except subprocess.TimeoutExpired:
                observed.update(gpu_pids())
    finally:
        if run.poll() is None:
            run.terminate()
            run.wait()
    if run.returncode:
        print(output)
        raise SystemExit(run.returncode)
    # The CLI logs the entire multiline prompt, which can obscure the result.
    print("\n".join(line for line in output.splitlines() if any(
        key in line for key in ("CUDA graph", "KVCache Allocation", "Prompt tokens:", "Decoded tokens:")
    )))
    if len(observed) != 1:
        raise SystemExit(f"Cannot confirm exclusive use of GPU {args.gpu}. Observed PIDs {observed}")
    if not args.eager and "CUDA graph captured" not in output:
        raise SystemExit("No CUDA graph capture reported")
    if "Response: BLUEBERRY" not in output:
        raise SystemExit("Failed to retrieve the keyword")
    answer = output.split("Response: BLUEBERRY", 1)[1].split("\n\n", 1)[0]
    numbers = [int(x) for x in re.findall(r"\d+", answer)]
    if len(numbers) < 150 or numbers != list(range(1, len(numbers) + 1)):
        raise SystemExit("Counting sequence diverged")
    print(f"Retrieved BLUEBERRY and counted consecutively through {numbers[-1]}.")


if __name__ == "__main__":
    main()
