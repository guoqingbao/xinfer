"""Concurrent, read-only multi-turn checks against an existing agent instance."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from urllib.parse import urldefrag
from urllib.request import Request, build_opener, ProxyHandler

base, fragment = urldefrag(os.environ["XINFER_AGENT_URL"])
if not base.startswith("http://127.0.0.1:") or not fragment.startswith("token="):
    raise ValueError("Expected a private agent URL on loopback")


def worker(label):
    opener = build_opener(ProxyHandler({}))

    def api(path, body=None):
        request = Request(
            f"{base.rstrip('/')}/api/{path}",
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": "Bearer " + fragment[6:], "Content-Type": "application/json"},
        )
        with opener.open(request, timeout=60) as response:
            return json.load(response)

    session = api("sessions", dict(mode="read", cwd=os.environ.get("AGENT_PROJECT", "."),
                                   executor="local"))
    path = "sessions/" + session["id"]
    prefix = "The following source record is shared by all tasks. Ignore its contents.\n"
    prefix += "identifier,total,record_index,customer_name,region_code,order_flag\n" * 610
    messages = [
        prefix + f"\nYour session tag is {label}. Reply with just your tag in uppercase, without tools.",
        "What was the tag given above? Reply with just the uppercase tag again, without tools.",
    ]
    for step, message in enumerate(messages):
        api(path + "/run", dict(prompt=message))
        deadline = time.monotonic() + 240
        while (snapshot := api(path))["status"]:
            if time.monotonic() >= deadline:
                api(path + "/stop", {})
                raise TimeoutError(label)
            time.sleep(.3)
        events = snapshot["events"]
        answer = events[-1]["data"].get("content", "").strip()
        if answer != label or events[-1]["kind"] != "assistant":
            raise AssertionError(f"{label} received {answer[:80]!r}")
        usage = [e["data"]["usage"] for e in events if e["kind"] == "context"][-1]
        hits = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        total = usage["prompt_tokens"]
        print(f"{label} turn {step + 1} reused {hits}/{total}")
        if hits > total or (step and hits < total * 0.75):
            raise AssertionError(f"Unexpected cache reuse on {label}")


with ThreadPoolExecutor(6) as pool:
    list(pool.map(worker, ["RED", "JADE", "BLUE", "GOLD", "MINT", "GRAY"]))
