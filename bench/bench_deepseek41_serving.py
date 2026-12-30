"""Run fresh local servers sequentially. Compare two clients and a shared 1024-token prefix."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request

from tokenizers import Tokenizer

OUTPUT = 512
COUNT = ("Write the integers from 1 through 500 in ascending order, separated by a comma "
         "and a single space. Start at 1. Do not omit any number or use ellipses. Output only the list.")


def counting(start):
    return COUNT.replace("from 1 through", f"from {start} through").replace("Start at 1.", f"Start at {start}.")


BATCH = [COUNT, counting(11)]
CONTEXT = 16384
SHARED = 1024


def encode(tokenizer, prompt):
    s = f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>"
    return tokenizer.encode(s, add_special_tokens=False).ids


def workloads(tokenizer, workload, speculative=False):
    if workload == "suite":
        # Measure sequential requests independently. File cache warmup is
        # especially important for random Engram reads over network storage.
        for label, prompt in [
            ("list", COUNT),
            ("qa", "Write a 1200-word explanation of why the sky is blue."),
            ("code", "Write a complete Python package for testing primality with at least 25 unit tests."),
        ]:
            for j in range(4):
                yield (f"warmup_{label}" if not j else f"{label}{j}"), [prompt], OUTPUT, 0
        return
    if workload == "single":
        for label in ("warmup", "single0", "single1", "single2"):
            yield label, BATCH[:1], OUTPUT, 0
        return
    yield "warmup", BATCH[:1] if speculative else BATCH, OUTPUT, 0
    if workload == "batch":
        for j in range(3):
            yield f"batch{j}", BATCH, OUTPUT, 0
        return
    source = "Ignore the filler and follow the last instruction." + " one two three four five six seven eight nine ten" * 105
    prefix_ids = encode(tokenizer, source)[:SHARED]
    prefix = tokenizer.decode(prefix_ids[2:], skip_special_tokens=False)
    prompts = [prefix + " " + end + " " + counting(start) for end, start in
               [("End of filler.", 1), ("Done.", 11), ("Stop here.", 21), ("Finished.", 31)]]
    ids = [encode(tokenizer, p) for p in prompts]
    assert all(t[:SHARED] == prefix_ids for t in ids)
    assert len({t[SHARED] for t in ids}) == len(ids)
    for j, p in enumerate(prompts):
        yield "first" if not j else f"reuse{j}", [p], OUTPUT, SHARED


def http_client(args, process):
    url = f"http://127.0.0.1:{args.port}/v1/"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(600):
        if process.poll() is not None:
            raise RuntimeError("xInfer exited during startup")
        try:
            model = json.load(opener.open(url + "models", timeout=2))["data"][0]["id"]
            break
        except OSError:
            time.sleep(0.5)
    else:
        raise TimeoutError("No response from xInfer")

    def ask(prompt, n):
        data = json.dumps(dict(model=model, temperature=0, max_tokens=n, stream=False,
                               messages=[dict(role="user", content=prompt)])).encode()
        request = urllib.request.Request(url + "chat/completions", data, {"Content-Type": "application/json"})
        with opener.open(request, timeout=300) as conn:
            res = json.load(conn)
        usage = res["usage"]
        return dict(text=res["choices"][0]["message"]["content"], prompt=usage["prompt_tokens"],
                    count=usage["completion_tokens"],
                    reused=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))

    def submit(prompts, n, shared):
        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(lambda p: ask(p, n), prompts))
    return submit


def strata_client(tokenizer, process, trace, speculative):
    def read():
        line = process.stdout.readline()
        if not line or line.startswith("ERR"):
            raise RuntimeError(f"Strata exited or returned an error: {line}")
        trace.write(line)
        trace.flush()
        return line.split()

    while True:
        line = read()
        if line and line[0] == "READY":
            assert "multi=2" in line and int(line[1]) == CONTEXT
            break
    rid = 0

    def submit(prompts, n, shared):
        nonlocal rid
        tokens, results, lines = {}, {}, []
        for prompt in prompts:
            rid += 1
            tokens[rid] = []
            ids = ",".join(map(str, encode(tokenizer, prompt)))
            lines.append(f"GEN {n} rid={rid} spec={int(speculative)} temperature=0 shared={shared} {ids}\n")
        process.stdin.write("".join(lines))
        process.stdin.flush()
        while len(results) < len(prompts):
            fields = read()
            if fields[0] == "T":
                tokens[int(fields[1])].append(int(fields[2]))
            elif fields[0] == "DONE":
                key = int(fields[1])
                assert len(tokens[key]) == int(fields[2])
                results[key] = dict(text=tokenizer.decode(tokens[key], skip_special_tokens=False),
                                    count=int(fields[2]), prompt=int(fields[3]), reused=int(fields[9]),
                                    prompt_ms=float(fields[4]), decode_ms=float(fields[5]))
        return [results[k] for k in tokens]
    return submit


def run(args, tokenizer, name, command):
    xi = name == "xinfer"
    with (args.output / f"{name}.log").open("w") as log, (args.output / f"{name}.protocol").open("w") as trace:
        p = subprocess.Popen(command, text=True, stdin=subprocess.PIPE,
                             stdout=log if xi else subprocess.PIPE, stderr=log,
                             env=dict(os.environ, NO_COLOR="1", DS4_TOPK="6"))
        try:
            submit = http_client(args, p) if xi else strata_client(tokenizer, p, trace, bool(args.draft_model))
            results = {}
            for label, prompts, n, shared in workloads(tokenizer, args.workload, bool(args.draft_model)):
                start = time.perf_counter()
                rows = submit(prompts, n, shared)
                elapsed = time.perf_counter() - start
                assert [r["prompt"] for r in rows] == [len(encode(tokenizer, s)) for s in prompts]
                total = sum(r["count"] for r in rows)
                results[label] = dict(seconds=elapsed, tps=total / elapsed, rows=rows)
                print(name, label, round(elapsed, 3), round(total / elapsed, 2),
                      [(r["count"], r["reused"]) for r in rows], flush=True)
                (args.output / f"{name}.json").write_text(json.dumps(results, indent=2))
                assert all(r["count"] == n for r in rows), label
                if label.startswith("reuse"):
                    # Page boundaries can differ between engines.
                    assert all(0 < r["reused"] <= shared for r in rows), label
                else:
                    assert all(r["reused"] == 0 for r in rows), label
            if args.draft_model:
                log.flush()
                text = (args.output / f"{name}.log").read_text()
                if ("DSpark-3 accepted" if xi else "drafts ") not in text:
                    raise RuntimeError(f"Missing {name} DSpark activity in log")
            return results
        finally:
            if xi:
                p.terminate()
            elif p.poll() is None:
                with contextlib.suppress(BrokenPipeError):
                    p.stdin.write("QUIT\n")
                    p.stdin.flush()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            time.sleep(15 if xi else 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xinfer", default="target/release/xinfer")
    parser.add_argument("--strata", required=True)
    parser.add_argument("--m", required=True)
    parser.add_argument("--ngram", required=True)
    parser.add_argument("--d", default="0")
    parser.add_argument("--port", default=18147, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workload", required=True, choices=["batch", "prefix", "single", "suite"])
    parser.add_argument("--draft-model", help="DSpark-3 MXFP4 GGUF for single-request serving")
    parser.add_argument("--xinfer-first", action="store_true")
    args = parser.parse_args()
    aux = Path(args.ngram)
    tokenizer = Tokenizer.from_file(str((aux.parent if aux.is_file() else aux) / "tokenizer.json"))
    commands = {
        "strata": [args.strata, "--model", args.m, "--engram", args.ngram, "--gpus", args.d,
                   "--max-context", str(CONTEXT), "--vision", "off", "--dspark", "off",
                   "--decode-graphs", "on", "--gpu-mode", "split", "--expert-profile", "none", "--experts", "6",
                   "--parallel", "2", "--prefill-chunk", "8192", "--verbose", "--serve"],
        "xinfer": [args.xinfer, "--m", args.m, "--ngram", args.ngram, "--d", args.d,
                   "--max-model-len", str(CONTEXT), "--max-num-seqs", "2", "--prefill-chunk-size", "8192",
                   "--temperature", "0", "--server", f"127.0.0.1:{args.port}"],
    }
    if args.draft_model:
        if args.workload == "batch":
            parser.error("DSpark comparison needs one active request")
        st = commands["strata"]
        st[st.index("--dspark") + 1] = args.draft_model
        st.extend(["--dspark-depth", "5", "--dspark-conf", "0.5"])
        commands["xinfer"].extend(["--draft-model", args.draft_model, "--num-speculative-tokens", "5"])
    if args.workload != "prefix":
        commands["xinfer"].append("--disable-prefix-cache")
    if args.xinfer_first:
        commands = dict(reversed(list(commands.items())))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "commands.json").write_text(json.dumps(commands, indent=2))
    settings = dict(workload=args.workload, STRATA_DS4_REUSE=str(int(args.workload == "prefix")),
                    CUDA_VISIBLE_DEVICES=os.getenv("CUDA_VISIBLE_DEVICES"))
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2))
    os.environ["STRATA_DS4_REUSE"] = settings["STRATA_DS4_REUSE"]
    all_results = {name: run(args, tokenizer, name, cmd) for name, cmd in commands.items()}
    for name, data in all_results.items():
        for case, key in [("batch", "tps"), ("single", "tps"), ("list", "tps"), ("qa", "tps"), ("code", "tps"), ("reuse", "seconds")]:
            values = [v[key] for k, v in data.items() if k.startswith(case)]
            if values:
                print(name, case, key, statistics.median(values))
    for case in all_results["xinfer"]:
        a, b = [data[case]["rows"] for data in all_results.values()]
        print(case, "text matches", [x["text"] == y["text"] for x, y in zip(a, b)])


if __name__ == "__main__":
    main()
