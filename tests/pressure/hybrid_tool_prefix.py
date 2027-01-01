"""Replay deterministic tool loops on an isolated xInfer server (Metal or CUDA).

Run once per server, using a fresh process and the same model and launch flags.
Use --disable-prefix-cache for the reference, then enable caching and pass
--reference reference.json. Adjust --mamba-fraction on the server until the
startup log shows one prefix slot to stress eviction. Test both one and many
slots. Use --stream-loop for a separate replay that feeds actual streamed calls
and reasoning back into the next request. Use --reminder-loop to also exercise
an expiring Agent reminder. Only synthetic histories are sent. No generated
tool is executed.

For example on CUDA, use a local Qwen3.5 GGUF and the same KV dtype throughout.
    cargo test --release --features cuda --test hybrid_snapshot -- --ignored
    cargo build --release --features cuda --bin xinfer
    target/release/xinfer --m "$MODEL" --server 127.0.0.1:8794 --seed 42 --disable-prefix-cache
    python3 tests/pressure/hybrid_tool_prefix.py --stream-loop --output cold.json
Restart without --disable-prefix-cache and check the logged prefix-state capacity.
    python3 tests/pressure/hybrid_tool_prefix.py --stream-loop --output warm.json --reference cold.json
Repeat with the default replay and --reminder-loop, keeping separate references.
Use --block-size to verify each reported hit against the server's page size.
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TOOL = {"type": "function", "function": {
    "name": "lookup", "description": "Read a numbered page.",
    "parameters": {"type": "object", "properties": {"page": {"type": "integer"}},
                   "required": ["page"]}}}


def history(label, lengths):
    messages = [{"role": "user", "content": (
        f"Task {label}. Read pages in order using lookup. "
        "Request the next page after each result. Begin with page 1.")}]
    for i, length in enumerate(lengths, 1):
        messages += [
            {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": f"c{i}", "function": {
                    "name": "lookup", "arguments": json.dumps({"page": i})}}]},
            {"role": "tool", "tool_call_id": f"c{i}",
             "content": f"Page {i}:" + " data" * length + f"\nNext page is {i + 1}."}]
    return messages


def cases():
    for label, sizes, thinking in [
        ("short", [5, 18, 3, 12, 24, 6], False),
        ("long", [521, 871, 1253, 618, 1079, 737], False),
        ("thinking", [297, 804, 615, 453], True),
    ]:
        for n in range(len(sizes) + 1):
            yield label, history(label, sizes[:n]), thinking
    # Revisit an evicted branch, then cross the 4096-token chunk boundary.
    for sizes in [[381], [381, 560], [381, 230], [381, 560], [4159], [4159, 31]]:
        yield "branch", history("branch", sizes), False


def read_stream(response, start):
    content, reasoning, calls = [], [], []
    usage = finish = first_delta = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        chunk = json.loads(payload)
        if chunk.get("error"):
            raise RuntimeError(chunk["error"])
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices", []):
            delta = choice["delta"]
            if first_delta is None and any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls")):
                first_delta = round(time.monotonic() - start, 4)
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
            calls.extend(delta.get("tool_calls") or [])
            finish = choice.get("finish_reason") or finish
    if not usage or not finish:
        raise RuntimeError("Incomplete streaming response")
    message = dict(content="".join(content), reasoning_content="".join(reasoning),
                   tool_calls=calls)
    return dict(usage=usage, first_delta=first_delta, choices=[dict(message=message, finish_reason=finish)])


def stream_loop(base, model, thinking, reminder=False):
    label = "stream-thinking" if thinking else "stream"
    messages = history(label, [])
    for page, length in enumerate([521, 871, 619, 0], 1):
        current = messages
        if reminder and page == 3:
            note = ("\n<system-reminder>Continue this task. Request the next page "
                    "with lookup. Do not repeat earlier calls.</system-reminder>")
            current = messages[:-1] + [dict(messages[-1], content=messages[-1]["content"] + note)]
        result = request(base, model, current, thinking, stream=True)
        if result["finish"] != "tool_calls" or len(result["calls"]) != 1:
            raise RuntimeError(f"Expected one streamed tool call, got {result}")
        call = result["calls"][0]
        arguments = call["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if call["name"] != "lookup" or arguments != {"page": page}:
            raise RuntimeError(f"Unexpected call {call}")
        yield label, result
        messages.append(dict(role="assistant", content=result["content"],
                             reasoning_content=result["reasoning"],
                             tool_calls=[dict(type="function", id=f"c{page}", function=call)]))
        messages.append(dict(role="tool", tool_call_id=f"c{page}",
                             content=f"Page {page}:" + " data" * length +
                                     f"\nNext page is {page + 1}."))


def request(base, model, messages, thinking, stream=False):
    body = dict(model=model, messages=messages, tools=[TOOL], temperature=0,
                max_tokens=32 if not thinking else 20, thinking=thinking)
    if stream:
        body.update(stream=True, stream_options={"include_usage": True}, max_tokens=512)
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with HTTP.open(req, timeout=180) as res:
        data = read_stream(res, start) if stream else json.load(res)
    elapsed = time.monotonic() - start
    choice, usage = data["choices"][0], data["usage"]
    message = choice["message"]
    calls = [c["function"] for c in message.get("tool_calls") or []]
    return dict(seconds=round(elapsed, 4), prompt=usage["prompt_tokens"],
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                output=usage["completion_tokens"], finish=choice["finish_reason"],
                content=message.get("content"), reasoning=message.get("reasoning_content"),
                calls=calls, first_delta=data.get("first_delta"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8794")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--block-size", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stream-loop", action="store_true")
    mode.add_argument("--reminder-loop", action="store_true")
    args = parser.parse_args()
    with HTTP.open(args.url + "/v1/models", timeout=10) as res:
        model = json.load(res)["data"][0]["id"]
    request(args.url, model, history("warmup", [32]), False)
    rows = []
    if args.reminder_loop:
        results = stream_loop(args.url, model, True, reminder=True)
    elif args.stream_loop:
        results = (pair for thinking in (False, True)
                   for pair in stream_loop(args.url, model, thinking))
    else:
        results = ((label, request(args.url, model, messages, thinking))
                   for label, messages, thinking in cases())
    for label, result in results:
        cached = result["cached"]
        if not 0 <= cached < result["prompt"] or (args.block_size and cached % args.block_size):
            raise RuntimeError(f"Invalid cached length {cached} on row {len(rows) + 1}")
        rows.append(dict(case=label, **result))
        print(label, len(rows), result["prompt"], result["cached"], result["output"],
              result["finish"], result["seconds"], flush=True)
    args.output.write_text(json.dumps(rows, indent=2))
    for case in dict.fromkeys(row["case"] for row in rows):
        group = [r for r in rows if r["case"] == case]
        total = sum(r["prompt"] for r in group)
        cached = sum(r["cached"] for r in group)
        print(case, f"{cached}/{total} cached, {total-cached} prefill,",
              f"{sum(r['seconds'] for r in group):.2f}s")
    if args.reference:
        ref = json.loads(args.reference.read_text())
        if not any(row["cached"] for row in rows):
            raise SystemExit("No prefix reuse observed during comparison")

        def signature(row):
            return {k: v for k, v in row.items() if k not in ("seconds", "cached", "first_delta")}
        diff = [i for i, (a, b) in enumerate(zip(rows, ref), 1)
                if signature(a) != signature(b)]
        if len(ref) != len(rows) or diff:
            raise SystemExit(f"Reference mismatch on rows {diff} ({len(ref)} vs {len(rows)})")


if __name__ == "__main__":
    main()
