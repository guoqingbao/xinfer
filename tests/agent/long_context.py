"""Exercise long prefills, parallel reads, steering and prefix reuse on a local agent."""
import json
import os
from pathlib import Path
import random
import re
import tempfile
import time
from urllib.parse import urldefrag
from urllib.request import Request, build_opener, ProxyHandler

base, fragment = urldefrag(os.environ["XINFER_DISPOSABLE_AGENT_URL"])
if not base.startswith("http://127.0.0.1:") or not fragment.startswith("token="):
    raise ValueError("Use the private URL of a disposable loopback agent")
http = build_opener(ProxyHandler({}))


def api(path, body=None):
    req = Request(f"{base.rstrip('/')}/api/{path}",
                  data=None if body is None else json.dumps(body).encode(),
                  headers={"Authorization": "Bearer " + fragment[6:], "Content-Type": "application/json"})
    with http.open(req, timeout=60) as response:
        return json.load(response)


def turn(path, prompt, steer=None, after_reads=0, required_tools=()):
    start = time.monotonic()
    events = []
    cursor = api(path + "?before=0")["events"]
    last = cursor[-1]["id"] if cursor else 0
    api(path + "/run", {"prompt": prompt})
    pending = steer
    previous = 0
    while True:
        state = api(f"{path}?after={last}")
        for event in state["events"]:
            events.append(event)
            last = event["id"]
            if event["kind"] in {"error", "stopped", "compaction"}:
                raise AssertionError((event["kind"], event["data"].get("message")))
        usage = (state.get("live_context") or {}).get("usage", {})
        count = usage.get("prompt_tokens", 0)
        if count and count != previous:
            print("Prefilling", count, "tokens", flush=True)
            previous = count
        reads = [e["data"] for e in events if e["kind"] == "tool" and e["data"]["name"] == "read_file"]
        if pending and len(reads) >= after_reads and len(state["partial"] or "") >= 24:
            api(path + "/steer", {"prompt": pending})
            print("Steered during decode at", count, flush=True)
            pending = None
        if not state["status"] and not state["more"]:
            break
        if state["approval"] or time.monotonic() - start > 7200:
            api(path + "/stop", {})
            raise TimeoutError("Unexpected approval or turn timeout")
        time.sleep(.15 if pending else .5)

    assert not pending, "Turn finished before steering"
    assert events[-1]["kind"] == "assistant" and events[-1]["data"].get("phase") == "final_answer"
    proposals = [call["id"] for e in events if e["kind"] == "assistant"
                 for call in e["data"].get("tool_calls", [])]
    results = [e["data"] for e in events if e["kind"] == "tool"]
    assert proposals == [r["id"] for r in results]
    assert set(required_tools) <= {r["name"] for r in results}
    assert all(not r["error"] and not r["skipped"] for r in results)
    usage = [e["data"]["usage"] for e in events if e["kind"] == "context"][-1]
    tokens = usage["prompt_tokens"]
    hits = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    answer = events[-1]["data"]["content"].strip()
    print(f"{len(reads)} reads, {hits}/{tokens} reused, {time.monotonic()-start:.1f}s, {answer[:120]!r}", flush=True)
    if steer:
        assert hits >= tokens * .98, "Lost completed prompt pages on steering"
    return tokens, answer, reads


state = api("state")
assert not state["jobs"] and state["limit"] >= 750_000
folder = Path(tempfile.mkdtemp(prefix="audit-", dir=state["root"]))
rng = random.Random(117)
codes = {}
for n in range(1, 24):
    name = f"batch{n:02}.txt"
    codes[n] = f"seal-{rng.randrange(100000, 999999)}"
    with (folder / name).open("w") as f:
        print(f"Audit header for {name}. Tracking code {codes[n]}.", file=f)
        for i in range(110):
            print(f"batch {i:03} [" + " ".join(str(rng.randrange(10000, 99999)) for _ in range(70)) + "]", file=f)
        print(f"End of {name}", file=f)
session = api("sessions", dict(mode="read", cwd=str(folder), executor="local", thinking=False))
path = "sessions/" + session["id"]
print("Session", session["id"], "fixture", folder.name, flush=True)
for start, end, minimum in [(1, 10, 220_000), (11, 23, 524_288)]:
    names = [f"batch{n:02}.txt" for n in range(start, end + 1)]
    prompt = ("Use the read tool on each of these small files, one call per file in a single parallel batch. "
              "Read each whole file, using only filePath, without offset or limit. Do not use grep or other tools. "
              "We need their complete contents for a later audit. Files: " + ", ".join(names) +
              ". After the reads, write a detailed 500-word introduction to inventory control in plain English.")
    steer = (f"Stop writing the introduction. From the read results already available, report the tracking "
             f"codes for {names[0]} and {names[-1]} in that order. Return only those two codes.")
    tokens, answer, reads = turn(path, prompt, steer, len(names))
    assert tokens >= minimum
    assert all(any("End of " + name in r["output"] for r in reads) for name in names)
    assert re.findall(r"seal-\d+", answer) == [codes[start], codes[end]]
    receipts = [str(rng.randrange(1000, 9999)) for _ in range(2)]
    for label, receipt in zip(("east", "west"), receipts):
        (folder / f"{label}.txt").write_text(f"{label} revision {end} audit receipt {receipt}\n")
    prompt = ("New task. Use the read tool now on east.txt and west.txt in one batch. The files have changed. "
              "Return only both audit receipt numbers in east then west order.")
    tokens, answer, reads = turn(path, prompt)
    assert len(reads) == 2 and tokens >= minimum
    assert re.findall(r"\d{4}", answer) == receipts

# Test dependent calls in the same context. The path of the settings file is
# available only after the model reads the directory's matching service note.
dispatch = folder / "dispatch"
dispatch.mkdir()
for month, region, number in [("July", "West", 18), ("August", "North", 43), ("September", "East", 21)]:
    source = f"srv-{number}.ini"
    (dispatch / f"{month}.md").write_text(
        f"Current service for {region} uses settings stored at {source} in the workspace root.\n")
    (folder / source).write_text(f"[server]\nport={7200 + number}\n")
prompt = ("Investigate a service configuration. First list the Markdown files in dispatch with glob and "
          "search that directory for the service for North. Read the matching Markdown file with the read tool, "
          "then use the read tool to inspect the settings file it points to. Which server port does North use? "
          "Reply only with the port.")
tokens, answer, reads = turn(path, prompt, required_tools=("glob", "search"))
assert tokens >= 524_288 and answer == "7243"
assert any("srv-43.ini" in r["output"] for r in reads)
assert any("port=7243" in r["output"] for r in reads)
