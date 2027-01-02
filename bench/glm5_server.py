"""Check concurrent prefix reuse on checkpoints from glm5_fixtures.py."""

import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def check(args, name):
    model = args.fixtures / name
    if (model / "model.gguf").is_file():
        model /= "model.gguf"
    addr = f"127.0.0.1:{args.port}"
    url = f"http://{addr}/v1/"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(i):
        prompt = " ".join(f"w{v}" for v in range(11, 155)) + f" w{200 + i}"
        body = {
            "model": "test",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 6,
            "temperature": 0,
        }
        req = urllib.request.Request(
            url + "chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with client.open(req, timeout=60) as response:
            return json.load(response)

    cmd = [
        args.bin,
        "--m",
        model,
        "--d",
        args.devices,
        "--server",
        addr,
        "--max-num-seqs",
        "3",
        "--kv-fraction",
        "0.06",
        "--cpu-mem-fold",
        "0",
    ]
    process = subprocess.Popen(cmd, start_new_session=True)
    try:
        for _ in range(200):
            if process.poll() is not None:
                raise RuntimeError(f"{name} exited during startup")
            try:
                with client.open(url + "models", timeout=1) as response:
                    response.read()
                break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.25)
        else:
            raise TimeoutError(name)
        first = request(0)
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            batch = list(pool.map(request, range(3)))
        if first["choices"][0]["message"] != batch[0]["choices"][0]["message"]:
            raise AssertionError(f"{name} changed its greedy completion on replay")
        hits = [
            item["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            for item in batch
        ]
        if not all(hits):
            raise AssertionError(f"{name} missed prefix cache: {hits}")
        print(f"{name} passed, cached tokens {hits}", flush=True)
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--bin", default="target/debug/xinfer")
    parser.add_argument("--devices", default="0")
    parser.add_argument("--port", type=int, default=18954)
    args = parser.parse_args()
    for plan, dtype in [
        ("glm5-next", "fp8"),
        ("glm-loop", "mxfp8"),
        ("glm-dsa", "fp8"),
    ]:
        for fmt in [dtype, "iq"]:
            check(args, f"{plan}-{fmt}")
