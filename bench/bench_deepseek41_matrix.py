"""Measure uncached prefill, decode and expert cache hits on one GPU."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

from tokenizers import Tokenizer

from bench_deepseek41_serving import COUNT, encode

CTX = 16384


def requests(tokenizer, lengths):
    yield "warm", COUNT, encode(tokenizer, COUNT), 0
    body = " The trees near the river were green and the sky was blue."
    for length in lengths:
        start = f"Record {length}. Ignore the following filler and answer the final question."
        end = " End of the record. " + COUNT
        room = length - len(encode(tokenizer, start + end))
        prompt = start + body * (room // len(tokenizer.encode(body, add_special_tokens=False).ids))
        pad = length - len(encode(tokenizer, prompt + end))
        assert 0 <= pad < 512
        prompt += " one" * pad + end
        ids = encode(tokenizer, prompt)
        assert len(ids) == length
        yield "first", prompt, ids, 0


def strata(proc, tokenizer, trace, draft, limit):
    def read():
        line = proc.stdout.readline()
        if not line or line.startswith("ERR"):
            raise RuntimeError(f"Strata stopped: {line}")
        trace.write(line)
        trace.flush()
        return line.split()

    while read()[0] != "READY":
        pass

    def submit(prompt, ids, shared):
        cmd = f"GEN {limit} spec={int(draft)} temperature=0 shared={shared} "
        proc.stdin.write(cmd + ",".join(map(str, ids)) + "\n")
        proc.stdin.flush()
        out = []
        hit = None
        first_token = None
        while True:
            fields = read()
            if fields[0] == "STAT":
                hit = float(dict(pair.split("=", 1) for pair in fields[1:])["vram_hit"])
            elif fields[0] == "T":
                if not out:
                    first_token = time.perf_counter()
                out.append(int(fields[1]))
            elif fields[0] == "DONE":
                observed = 1000 * (time.perf_counter() - first_token)
                assert len(out) == int(fields[1]) and len(ids) == int(fields[2])
                return dict(generated=len(out), expert_hit_pct=100*hit, prefill_ms=float(fields[3]), decode_ms=float(fields[4]),
                            decode_tps=1000 * len(out) / float(fields[4]),
                            first_token_to_done_ms=round(observed, 3),
                            reused=int(fields[8]), accepted=int(fields[6]), offered=int(fields[7]),
                            text=tokenizer.decode(out, skip_special_tokens=False))
    return submit


def xinfer(proc, log, port, limit):
    url = f"http://127.0.0.1:{port}/v1/"
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(900):
        if proc.poll() is not None:
            raise RuntimeError("xInfer stopped during initialization")
        try:
            info = json.load(http.open(url + "models", timeout=2))["data"][0]
            model = info["id"]
            break
        except OSError:
            time.sleep(.5)
    else:
        raise TimeoutError("xInfer did not initialize")

    def submit(prompt, ids, shared):
        start = log.stat().st_size
        data = dict(model=model, temperature=0, max_tokens=limit, stream=False,
                    messages=[dict(role="user", content=prompt)])
        req = urllib.request.Request(url + "chat/completions", json.dumps(data).encode(),
                                     {"Content-Type": "application/json"})
        with http.open(req, timeout=1800) as r:
            result = json.load(r)
        usage = result["usage"]
        assert usage["prompt_tokens"] == len(ids)
        with log.open("rb") as f:
            f.seek(start)
            lines = f.read().decode(errors="replace")
        # Preserve the rates printed by xInfer, including the first output token.
        def rate(label, count):
            m = re.search(rf"{label} tokens: (\d+) in [\d.]+s \(([\d.]+) t/s\)", lines)
            if not m or int(m[1]) != count:
                raise ValueError(f"Missing {label} timing in {log}")
            return float(m[2])
        prefill = rate("Prompt", len(ids))
        decode = rate("Decoded", usage["completion_tokens"])
        drafts = re.findall(r"DSpark-3 accepted (\d+)/(\d+) drafts", lines)
        return dict(generated=usage["completion_tokens"], max_model_len=info.get("max_model_len"),
                    total_prompt_tps=prefill,
                    prefill_ms=round(1000 * len(ids) / prefill),
                    decode_ms=round(1000 * usage["completion_tokens"] / decode), decode_tps=decode,
                    reused=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                    accepted=sum(int(a) for a, _ in drafts), offered=sum(int(b) for _, b in drafts),
                    text=result["choices"][0]["message"]["content"])
    return submit


def sustained(tokenizer, prompt, repeats):
    for i in range(repeats + 1):
        yield "warm" if i == 0 else f"trial{i}", prompt, encode(tokenizer, prompt), 0


def run(args):
    limit = args.max_tokens
    xi = args.engine == "xinfer"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), NO_COLOR="1", STRATA_DS4_REUSE="0")
    allowed = {"XINFER_V4_PREFILL_ROWS", "XINFER_V4_PROMPT_SKIP",
               "XINFER_V4_CPU_EXPERT_THREADS", "XINFER_V4_CPU_DRAFT_THREADS"}
    for key in list(env):
        if key.startswith("XINFER_V4_") and key not in allowed:
            del env[key]
    # Strata can silently reduce the checkpoint's six experts to five below 16 GiB.
    env.pop("DS4_TOPK", None)
    if xi:
        cmd = [args.xinfer, "--m", args.m, "--ngram", args.ngram, "--d", "0",
               "--server", f"127.0.0.1:{args.port}", "--max-num-seqs", "1", "--temperature", "0",
               "--prefill-chunk-size", "8192", "--mmproj", "none",
               "--disable-prefix-cache", "--ngram-cache-mib", str(args.ngram_cache_mib)]
        if not args.auto_context:
            cmd += ["--max-model-len", str(CTX)]
        env["XINFER_V4_EXPERT_STATS"] = "1"
        if args.model_mib:
            env["XINFER_V4_VRAM_MIB"] = str(args.model_mib)
        if args.draft_model:
            cmd += ["--draft-model", args.draft_model, "--num-speculative-tokens", "5"]
    else:
        cmd = [args.strata, "--model", args.m, "--engram", args.ngram, "--gpus", "0", "--serve",
               "--max-context", str(CTX), "--parallel", "1", "--prefill-chunk", "8192", "--verbose",
               "--decode-graphs", "on", "--gpu-mode", "split", "--expert-profile", "none", "--experts", "6",
               "--vision", "off", "--dspark", args.draft_model or "off"]
        if args.reserve_mib:
            cmd += ["--reserve-mib", str(args.reserve_mib)]
        if args.draft_model:
            cmd += ["--dspark-depth", "5", "--dspark-conf", "0.5"]
    aux = Path(args.ngram)
    tokenizer = Tokenizer.from_file(str((aux.parent if aux.is_file() else aux) / "tokenizer.json"))
    cases = list(sustained(tokenizer, args.sustained, args.repeats) if args.sustained
                 else requests(tokenizer, args.lengths))
    if any(len(ids) + limit > CTX for _, _, ids, _ in cases):
        raise ValueError("Prompt and output exceed the context window")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "setup.json").write_text(json.dumps(dict(command=cmd, gpu=args.gpu, model_mib=args.model_mib, max_tokens=limit,
        prefix_cache=False, ngram_cache_mib=args.ngram_cache_mib if xi else None,
        cpu_expert_threads=env.get("XINFER_V4_CPU_EXPERT_THREADS") if xi else None,
        cpu_draft_threads=env.get("XINFER_V4_CPU_DRAFT_THREADS") if xi else None,
        prefill_rows=env.get("XINFER_V4_PREFILL_ROWS") if xi else None,
        prompt_skip=env.get("XINFER_V4_PROMPT_SKIP") if xi else env.get("DS4_YOCO"),
        prompts=[(label, prompt) for label, prompt, _, _ in cases]), indent=2))
    log = root / "server.log"
    with log.open("w") as err, (root / "protocol").open("w") as trace, (root / "memory").open("w") as mem:
        monitor = subprocess.Popen(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits", "-lms", "100"], stdout=mem)
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=err if xi else subprocess.PIPE,
                                 stderr=err, env=env, text=True)
            try:
                submit = (xinfer(p, log, args.port, limit) if xi
                          else strata(p, tokenizer, trace, bool(args.draft_model), limit))
                if not xi and "experts per word: 6 (full quality)" not in log.read_text():
                    raise RuntimeError("Strata did not confirm six routed experts per token")
                rows = []
                for label, prompt, ids, shared in cases:
                    start = time.perf_counter()
                    r = submit(prompt, ids, shared)
                    if r["generated"] < 2 or min(r["prefill_ms"], r["decode_ms"]) <= 0:
                        raise ValueError(f"Insufficient generated tokens or invalid timing: {r}")
                    r.setdefault("total_prompt_tps", 1000 * len(ids) / r["prefill_ms"])
                    r.update(engine=args.engine, case=label, prompt=len(ids), draft=bool(args.draft_model),
                             wall_ms=round((time.perf_counter()-start)*1000, 1),
                             prefill_tps=r["total_prompt_tps"] * (len(ids) - r["reused"]) / len(ids))
                    rows.append(r)
                    print(json.dumps(r), flush=True)
                    (root / "results.json").write_text(json.dumps(rows, indent=2))
                    if r["reused"]:
                        raise ValueError("Unintended prefix hit")
                    if r["generated"] != limit:
                        raise ValueError("Incomplete generation")
                if xi:
                    # Snapshot on the next prefill, outside the measured decode loop.
                    xinfer(p, log, args.port, 2)("Report the result.", encode(tokenizer, "Report the result."), 0)
                    snapshots = re.findall(r"expert totals before=(\d+),(\d+) after=(\d+),(\d+)", log.read_text())
                    cursor = 0
                    for row in rows:
                        # A long prefill emits one counter pair per scheduler chunk.
                        cursor += (row["prompt"] + 8191) // 8192
                        here, following = snapshots[cursor-1:cursor+1]
                        n, misses = (int(following[i])-int(here[i+2]) for i in range(2))
                        assert 0 <= misses <= n and n > 0
                        row.update(expert_hit_pct=100*(1-misses/n), expert_routes=n, expert_misses=misses)
                    assert len(snapshots) == cursor + 1, len(snapshots)
                    (root / "results.json").write_text(json.dumps(rows, indent=2))
                if args.draft_model and not any(r["offered"] for r in rows):
                    raise RuntimeError("No draft activity")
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
        finally:
            monitor.terminate()
            monitor.wait()
    print("Peak MiB", max(map(int, (root / "memory").read_text().split())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["strata", "xinfer"], required=True)
    parser.add_argument("--xinfer", default="target/release/xinfer")
    parser.add_argument("--strata", default="strata-dsv41")
    parser.add_argument("--m", required=True)
    parser.add_argument("--ngram", required=True)
    parser.add_argument("--ngram-cache-mib", type=int, default=0,
                        help="xInfer host Engram budget in MiB (default 0 for baseline runs)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=18147)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1024, 4096, 8192, 15872])
    parser.add_argument("--sustained", metavar="PROMPT", help="Repeat a prompt with prefix reuse disabled")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--draft-model")
    parser.add_argument("--model-mib", type=int)
    parser.add_argument("--auto-context", action="store_true",
                        help="Let xInfer size KV automatically for the standard benchmark prompts")
    parser.add_argument("--reserve-mib", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.auto_context and args.engine != "xinfer":
        parser.error("--auto-context is only available with xInfer")
    if args.repeats < 1 or args.max_tokens < 2:
        parser.error("Need at least one measured trial and two generated tokens")
    if not args.sustained and not all(128 <= n <= CTX - args.max_tokens for n in args.lengths):
        parser.error("Prompt lengths must start at 128 and leave room for the requested output")
    run(args)
