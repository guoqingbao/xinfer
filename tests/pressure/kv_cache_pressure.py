#!/usr/bin/env python3
"""Run concurrent long-prompt KV-cache pressure requests against xInfer.

Works with any xInfer-supported model. It uses a local ``tokenizer.json`` when
available and otherwise uses the running server's tokenizer endpoint. By
default this starts ``target/release/xinfer`` with CUDA graphs enabled, sends
four waves of four unique 20K-token prompts, then replays wave A to exercise
the prefix cache.

Example:
    python3 tests/pressure/kv_cache_pressure.py --model /data/Qwen3.6-35B-A3B-FP8 --device 1
    python3 tests/pressure/kv_cache_pressure.py --model /models/llama --parallel-requests 8 --waves 6
    python3 tests/pressure/kv_cache_pressure.py --model /models/llama --server-url http://127.0.0.1:8794
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import signal
import string
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
BASE_PROBLEMS = (
    ((19, 23), (35, 37), (27, 29), (5, 7)),
    ((41, 47), (52, 56), (31, 32), (12, 13)),
    ((44, 57), (14, 25), (60, 57), (28, 36)),
    ((88, 112), (144, 180), (93, 93), (199, 213)),
)
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model path passed to xInfer; can be a model directory or GGUF file.",
    )
    parser.add_argument(
        "--xinfer-bin",
        type=Path,
        default=ROOT / "target/release/xinfer",
        help="xInfer binary to launch (default: target/release/xinfer).",
    )
    parser.add_argument(
        "--device", type=int, default=1, help="CUDA device index passed as --d (default: 1)."
    )
    parser.add_argument(
        "--bind", default="127.0.0.1:8794", help="Server bind address when launching xInfer."
    )
    parser.add_argument(
        "--server-url",
        help="Use an already-running server instead of launching xInfer; e.g. http://127.0.0.1:8794.",
    )
    parser.add_argument(
        "--served-model",
        help="Model name sent to the API (default: local model name or first server model).",
    )
    parser.add_argument(
        "--parallel-requests",
        "--parallel",
        type=int,
        default=4,
        help="Concurrent requests per wave; also sets --max-num-seqs (default: 4).",
    )
    parser.add_argument(
        "--waves",
        type=int,
        default=4,
        help="Number of distinct request waves (default: 4).",
    )
    parser.add_argument(
        "--repeat-first-wave",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Replay wave A after the distinct waves to check prefix reuse (default: enabled).",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=20020,
        help="Target tokenized chat-prompt length per request, including the chat template.",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=512, help="Max generated tokens per request (default: 512)."
    )
    parser.add_argument(
        "--kv-fraction", type=float, default=0.1, help="xInfer GPU KV fraction (default: 0.1)."
    )
    parser.add_argument(
        "--cpu-mem-fold", type=float, default=1.0, help="CPU KV fold (default: 1.0)."
    )
    parser.add_argument("--seed", type=int, default=20261211, help="Prompt-history seed.")
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=900,
        help="Seconds to wait for the launched server to become healthy (default: 900).",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=600,
        help="Per-request HTTP timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help="xInfer stdout/stderr log path (default: a timestamped file in /tmp).",
    )
    parser.add_argument(
        "--result-file",
        type=Path,
        help="JSON result path (default: next to --log-file).",
    )
    args = parser.parse_args()

    if args.parallel_requests < 1:
        parser.error("--parallel-requests must be at least 1")
    if args.waves < 1:
        parser.error("--waves must be at least 1")
    if args.device < 0:
        parser.error("--device cannot be negative")
    if args.prompt_tokens < 256 or args.max_tokens < 1:
        parser.error("--prompt-tokens must be at least 256 and --max-tokens at least 1")
    if not 0 < args.kv_fraction <= 1:
        parser.error("--kv-fraction must be in (0, 1]")
    if args.cpu_mem_fold < 0:
        parser.error("--cpu-mem-fold cannot be negative")
    if args.startup_timeout <= 0 or args.request_timeout <= 0:
        parser.error("--startup-timeout and --request-timeout must be positive")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    if args.log_file is None:
        args.log_file = Path("/tmp") / f"xinfer-kv-pressure-{stamp}.log"
    if args.result_file is None:
        args.result_file = args.log_file.with_suffix(".results.json")
    return args


def request_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with HTTP.open(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} for {url}: {detail[:1000]}") from error


def tail(path: Path, lines: int = 40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "<log unavailable>"


def wait_until_healthy(
    base_url: str, process: subprocess.Popen[bytes] | None, timeout: float, log: Path
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"xInfer exited with status {process.returncode}; log tail:\n{tail(log)}"
            )
        try:
            return request_json(f"{base_url}/v1/models", timeout=3)
        except Exception as error:
            last_error = error
            time.sleep(2)
    raise TimeoutError(
        f"xInfer did not become healthy within {timeout:g}s; last error={last_error!r}\n"
        f"log tail:\n{tail(log)}"
    )


def server_token_count(base_url: str, prompt: str) -> int:
    response = request_json(
        f"{base_url}/tokenize",
        {
            "messages": [{"role": "user", "content": prompt}],
            "add_special_tokens": True,
        },
        timeout=60,
    )
    return int(response["count"])


def make_prompt(
    tokenizer: Any | None,
    base_url: str,
    prompt_id: str,
    a: int,
    b: int,
    target_tokens: int,
    seed: int,
) -> tuple[str, int]:
    rng_seed = zlib.crc32(f"{seed}:{prompt_id}".encode("utf-8"))
    rng = random.Random(rng_seed)
    words = ["".join(rng.choices(string.ascii_lowercase, k=8)) for _ in range(6000)]
    max_words = max(len(words), target_tokens * 4)

    def add_words(count: int) -> None:
        words.extend("".join(rng.choices(string.ascii_lowercase, k=8)) for _ in range(count))

    prefix = f"Unique history {prompt_id}: "
    suffix = f"\nIgnore the history above. What is {a} + {b}? Reply exactly as ANSWER: {a + b}."

    def prompt_for(word_count: int) -> str:
        return prefix + " ".join(words[:word_count]) + suffix

    if tokenizer is None:
        # This supports GGUF files and model directories without tokenizer.json.
        # Counts come from xInfer, including its chat template and special tokens.
        counts: dict[int, int] = {}

        def server_count_for(word_count: int) -> int:
            if word_count not in counts:
                counts[word_count] = server_token_count(base_url, prompt_for(word_count))
            return counts[word_count]

        full_count = server_count_for(len(words))
        while full_count < target_tokens and len(words) < max_words:
            add_words(min(6000, max_words - len(words)))
            full_count = server_count_for(len(words))
        if full_count < target_tokens:
            raise ValueError(
                f"Could not construct a {target_tokens}-token prompt with the server tokenizer."
            )

        low, high = 0, len(words)
        while low < high:
            middle = (low + high) // 2
            if server_count_for(middle) < target_tokens:
                low = middle + 1
            else:
                high = middle
        candidates = {max(0, low - 1), min(len(words), low), min(len(words), low + 1)}
        best_word_count = min(candidates, key=lambda count: abs(server_count_for(count) - target_tokens))
        return prompt_for(best_word_count), server_count_for(best_word_count)

    # Calibrate chat-template/special-token overhead from xInfer itself so the
    # target count matches what the completion endpoint reports.
    probe = prefix + suffix
    local_probe_count = len(tokenizer.encode(probe, add_special_tokens=False).ids)
    template_overhead = server_token_count(base_url, probe) - local_probe_count
    local_target = max(1, target_tokens - template_overhead)
    local_full_count = len(tokenizer.encode(prompt_for(len(words)), add_special_tokens=False).ids)
    while local_full_count < local_target and len(words) < max_words:
        add_words(min(6000, max_words - len(words)))
        local_full_count = len(tokenizer.encode(prompt_for(len(words)), add_special_tokens=False).ids)
    if local_full_count < local_target:
        raise ValueError(f"Could not construct a {target_tokens}-token prompt with tokenizer.json.")

    def closest_local_prompt(target: int) -> tuple[str, int]:
        low, high = 0, len(words)
        while low < high:
            middle = (low + high) // 2
            text = prompt_for(middle)
            if len(tokenizer.encode(text, add_special_tokens=False).ids) < target:
                low = middle + 1
            else:
                high = middle
        candidates = {max(0, low - 1), min(len(words), low), min(len(words), low + 1)}
        best_text = ""
        best_count = 0
        for word_count in candidates:
            text = prompt_for(word_count)
            count = len(tokenizer.encode(text, add_special_tokens=False).ids)
            if not best_text or abs(count - target) < abs(best_count - target):
                best_text, best_count = text, count
        return best_text, best_count

    prompt, _ = closest_local_prompt(local_target)
    actual_tokens = server_token_count(base_url, prompt)
    for _ in range(3):
        if actual_tokens == target_tokens:
            break
        local_target = max(1, local_target + target_tokens - actual_tokens)
        prompt, _ = closest_local_prompt(local_target)
        actual_tokens = server_token_count(base_url, prompt)
    return prompt, actual_tokens


def wave_label(index: int) -> str:
    return chr(ord("A") + index) if index < 26 else f"W{index + 1}"


def make_wave(index: int, parallel: int, replay: bool = False) -> list[dict[str, Any]]:
    label = wave_label(index)
    requests = []
    for request_index in range(parallel):
        if index < len(BASE_PROBLEMS) and request_index < len(BASE_PROBLEMS[index]):
            a, b = BASE_PROBLEMS[index][request_index]
        else:
            a = 100 + (index + 1) * 17 + request_index * 13
            b = 19 + (index + 1) * 11 + request_index * 7
        prompt_id = f"{label}{request_index + 1}"
        requests.append(
            {
                "id": f"{prompt_id}-replay" if replay else prompt_id,
                "prompt_id": prompt_id,
                "a": a,
                "b": b,
            }
        )
    return requests


def run_request(base_url: str, model: str, item: dict[str, Any], max_tokens: int, timeout: float) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    started = time.monotonic()
    expected = item["a"] + item["b"]
    result: dict[str, Any] = {
        "wave": item["wave"],
        "id": item["id"],
        "expected": expected,
        "actual": None,
        "correct": False,
        "prompt_tokens_prepared": item["prompt_tokens_prepared"],
        "prompt_tokens_server": None,
        "completion_tokens": None,
    }
    try:
        body = request_json(f"{base_url}/v1/chat/completions", payload, timeout=timeout)
        content = body["choices"][0]["message"]["content"] or ""
        match = re.search(r"ANSWER:\s*(-?\d+)", content, flags=re.IGNORECASE)
        actual = int(match.group(1)) if match else None
        usage = body.get("usage", {})
        result.update(
            actual=actual,
            correct=actual == expected,
            prompt_tokens_server=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            content=content,
        )
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["seconds"] = round(time.monotonic() - started, 2)
    return result


def stop_server(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=60)
    except Exception:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=15)


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    tokenizer_path = model_path / "tokenizer.json"
    tokenizer = None
    if tokenizer_path.is_file():
        try:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except ImportError:
            print(
                "Python 'tokenizers' is unavailable; using the running server's tokenizer API.",
                flush=True,
            )
    else:
        print(
            f"No local tokenizer at {tokenizer_path}; using the running server's tokenizer API.",
            flush=True,
        )

    server_process = None
    log_handle = None
    results: list[dict[str, Any]] = []
    server_model = args.served_model or model_path.name or args.model
    base_url = (args.server_url or f"http://{args.bind}").rstrip("/")
    config = {
        "model_path": args.model,
        "served_model": server_model,
        "server_url": base_url,
        "device": None if args.server_url else args.device,
        "parallel_requests": args.parallel_requests,
        "distinct_waves": args.waves,
        "repeat_first_wave": args.repeat_first_wave,
        "prompt_tokens_target": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "kv_fraction": args.kv_fraction,
        "cpu_mem_fold": args.cpu_mem_fold,
        "cuda_graphs_enabled": True,
        "request_timeout_seconds": args.request_timeout,
        "server_log": str(args.log_file) if args.server_url is None else None,
    }

    def write_results(error: str | None = None) -> None:
        args.result_file.parent.mkdir(parents=True, exist_ok=True)
        report: dict[str, Any] = {"configuration": config, "results": results}
        if error is not None:
            report["error"] = error
        args.result_file.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    try:
        if args.server_url is None:
            if not args.xinfer_bin.is_file():
                raise FileNotFoundError(
                    f"xInfer binary not found: {args.xinfer_bin}; build with "
                    "cargo build --release --features cuda,nccl"
                )
            args.log_file.parent.mkdir(parents=True, exist_ok=True)
            command = [
                str(args.xinfer_bin),
                "--m",
                args.model,
                "--d",
                str(args.device),
                "--server",
                args.bind,
                "--max-num-seqs",
                str(args.parallel_requests),
                "--max-tokens",
                str(args.max_tokens),
                "--kv-fraction",
                str(args.kv_fraction),
                "--cpu-mem-fold",
                str(args.cpu_mem_fold),
                "--temperature",
                "0",
                "--disable-reasoning",
            ]
            print(f"Starting xInfer on CUDA device {args.device}; server log: {args.log_file}", flush=True)
            print("CUDA graphs remain enabled.", flush=True)
            print(f"Command: {json.dumps(command)}", flush=True)
            log_handle = args.log_file.open("w")
            server_process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        models_response = wait_until_healthy(
            base_url, server_process, args.startup_timeout, args.log_file
        )
        if args.server_url and not args.served_model:
            models = models_response.get("data", [])
            if models and models[0].get("id"):
                server_model = models[0]["id"]
                config["served_model"] = server_model
        waves = [make_wave(index, args.parallel_requests) for index in range(args.waves)]
        if args.repeat_first_wave:
            waves.append(make_wave(0, args.parallel_requests, replay=True))

        prompt_cache: dict[str, tuple[str, int]] = {}
        failures = 0
        for wave_index, wave in enumerate(waves, start=1):
            prepared = []
            for item in wave:
                if item["prompt_id"] not in prompt_cache:
                    prompt_cache[item["prompt_id"]] = make_prompt(
                        tokenizer,
                        base_url,
                        item["prompt_id"],
                        item["a"],
                        item["b"],
                        args.prompt_tokens,
                        args.seed,
                    )
                prompt, prompt_tokens = prompt_cache[item["prompt_id"]]
                item = {
                    **item,
                    "wave": wave_index,
                    "prompt": prompt,
                    "prompt_tokens_prepared": prompt_tokens,
                }
                prepared.append(item)
                print(
                    f"wave={wave_index} prepared={item['id']} prompt_tokens={prompt_tokens}",
                    flush=True,
                )

            print(
                f"wave={wave_index}/{len(waves)} dispatching {len(prepared)} concurrent requests",
                flush=True,
            )
            wave_started_at = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.parallel_requests
            ) as pool:
                futures = [
                    pool.submit(
                        run_request,
                        base_url,
                        server_model,
                        item,
                        args.max_tokens,
                        args.request_timeout,
                    )
                    for item in prepared
                ]
            wave_results = [future.result() for future in concurrent.futures.as_completed(futures)]

            wave_results.sort(key=lambda result: result["id"])
            wave_seconds = time.monotonic() - wave_started_at
            for result in wave_results:
                print(json.dumps(result, ensure_ascii=False), flush=True)
                failures += not result["correct"]
            results.extend(wave_results)
            write_results()
            wave_correct = sum(result["correct"] for result in wave_results)
            wave_errors = sum("error" in result for result in wave_results)
            print(
                f"wave={wave_index} complete: {wave_correct}/{len(wave_results)} correct, "
                f"{wave_errors} request errors; longest request "
                f"{max((result['seconds'] for result in wave_results), default=0.0):.2f}s "
                f"(wave wall-time {wave_seconds:.2f}s).",
                flush=True,
            )

        if failures:
            print(f"FAIL: {failures}/{len(results)} responses had an incorrect answer.", file=sys.stderr)
            return 1
        print(
            f"PASS: {len(results)} requests correct; {args.waves} distinct waves"
            f"{', wave A replayed' if args.repeat_first_wave else ''}.",
            flush=True,
        )
        print(f"Results: {args.result_file}", flush=True)
        return 0
    except Exception as error:
        write_results(repr(error))
        print(f"FAIL: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        stop_server(server_process)
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
