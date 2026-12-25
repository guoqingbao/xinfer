#!/usr/bin/env python3
"""Check mixed-length greedy decode and observable prefix reuse on an xInfer server.

Start a fresh server with --max-num-seqs 8 --prefill-chunk-size 2048 and
at least 12K tokens of context per request, then run
    python3 tests/pressure/decode_stress.py http://127.0.0.1:8000 > results.jsonl
Repeat with --disable-prefix-cache on the server and --no-cache on the client.
Use a trained instruction model. Each run uses a fresh prefix for the cold check.
"""
import argparse
import concurrent.futures
import json
import re
import secrets
import sys
import time
import urllib.error
import urllib.request

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def complete(url, model, prompt, limit, stream):
    payload = dict(model=model, messages=[dict(role="user", content=prompt)],
                   temperature=0, thinking=False, stream=stream, max_tokens=limit)
    if stream:
        payload["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(url + "/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=300) as response:
        if not stream:
            data = json.load(response)
            return data["choices"][0]["message"]["content"], data["usage"]
        parts = []
        usage = None
        finished = False
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                if finished and usage:
                    return "".join(parts), usage
                break
            data = json.loads(event)
            usage = data.get("usage") or usage
            for choice in data["choices"]:
                if choice.get("error"):
                    raise ValueError(choice["error"])
                parts.append(choice["delta"].get("content") or "")
                finished |= choice.get("finish_reason") is not None
        raise ValueError("incomplete SSE response")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--parallel", type=int, default=24)
    parser.add_argument("--waves", type=int, default=6)
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--seed", default=secrets.token_hex(8))
    args = parser.parse_args()
    if min(args.waves, args.parallel, args.count) < 1:
        parser.error("waves, parallel and count must be positive")
    url = args.server.rstrip("/") + "/v1"
    with HTTP.open(url + "/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    prefix = f"Document {args.seed}.\n" + "The river flows west through the valley. " * 1050

    def lookup(i):
        code = f"PINE-{100000 + i}"
        return prefix + "\nReply with only this exact identifier, without punctuation:\n" + code, code, 32

    def request(item):
        i, (prompt, expected, limit) = item
        stream = (i + wave) % 2 == 1
        row = dict(phase=phase, wave=wave, index=i, stream=stream, expected=expected,
                   model=model, seed=args.seed, ok=False)
        start = time.monotonic()
        try:
            text, usage = complete(url, model, prompt, limit, stream)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            row.update(usage=usage, cached=cached, text=text)
            if isinstance(expected, tuple):
                first, last = expected
                correct = re.findall(r"-?\d+", text) == [str(n) for n in range(first, last + 1)]
            else:
                correct = text.strip().rstrip(".") == expected
            cache_ok = 0 <= cached < usage["prompt_tokens"]
            if args.no_cache or phase == "cold":
                cache_ok &= cached == 0
            elif phase in ("replay", "branch", "recovery"):
                cache_ok &= cached > 0
            row.update(correct=correct, cache_ok=cache_ok,
                       ok=correct and cache_ok and 0 < usage["completion_tokens"] <= limit)
        except urllib.error.HTTPError as exc:
            row["error"] = f"HTTP {exc.code} {exc.read(512).decode(errors='replace')}"
        except Exception as exc:
            row["error"] = repr(exc)
        row["seconds"] = round(time.monotonic() - start, 3)
        return row

    def phases():
        yield "cold", [lookup(0)]
        yield "replay", [lookup(0)]
        for width in (2, 3, 5, 8):
            yield "branch", [lookup(width * 10 + i) for i in range(width)]
        for w in range(args.waves):
            batch = []
            for i in range(args.parallel):
                uid = 1000 + w * args.parallel + i
                if i % 4 == 0:
                    a = 10 + uid % 70
                    batch.append((f"What is {a} + 8? Reply only with the number.", str(a + 8), 24))
                elif i % 4 == 1:
                    code = f"BOX-{uid}"
                    records = "".join(f"Shelf {j}: {j + 3} books.\n" for j in range(uid % 60))
                    prompt = (f"Library inventory. The return bin is labeled {code}.\n{records}"
                              "What is the label of the return bin? Reply with the label only.")
                    batch.append((prompt, code, 32))
                else:
                    batch.append(lookup(uid))
            yield "burst", batch
        batch = []
        for i, n in enumerate((args.count, args.count, 11, 39, 70, 119, 160, 202)):
            a = 100 + i * 500
            b = a + n - 1
            prompt = (f"List every consecutive integer from {a} to {b} inclusive, one integer "
                      "per line. No other text. Do not skip any number or use ellipses.")
            batch.append((prompt, (a, b), 6 * n + 40))
        yield "count", batch
        yield "recovery", [lookup(0)]

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for wave, (phase, batch) in enumerate(phases()):
            start = time.monotonic()
            rows = list(pool.map(request, enumerate(batch)))
            for row in rows:
                print(json.dumps(row), flush=True)
            passed = sum(row["ok"] for row in rows)
            failures += len(rows) - passed
            print(f"{wave} {phase} {passed}/{len(rows)} in {time.monotonic()-start:.2f}s",
                  file=sys.stderr, flush=True)
            if all("error" in row for row in rows):
                break
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
