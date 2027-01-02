"""Disaggregated-prefill (disag-pd) dispatch FSM qualification.

Opt-in GPU/container test against a running 2P+1D disag-pd cluster. It proves
the dispatch invariants over multiple turns and concurrent requests:

  - residence-primary routing (the longest prefix match wins, multi-turn pinning)
  - readiness / next-most-ready (a busy holder is excluded by its in-flight ETA)
  - the state packages (north-south delta ship + the awareness-gate absorb)
  - available-KV + compute gating (unbalanced prefiller pools)
  - the terminals (no-transfer gate, served_local, all_down, rejoin handshake,
    bounded-queue local fallback)

Environment (all required to run; the suite skips otherwise):

  XINFER_PD_TEST_URL       the decoder front-end base URL (e.g. http://127.0.0.1:7652)
  XINFER_PD_TEST_MODEL     the served model id (e.g. AxionML/Qwen3.5-0.8B-NVFP4)
  XINFER_PD_TEST_D_LOG     the decoder container name (docker logs source)
  XINFER_PD_TEST_P1        prefiller container #1 (docker stop/start source)
  XINFER_PD_TEST_P2        prefiller container #2
  XINFER_PD_TEST_P1_PORT   prefiller #1 PD channel port (default 7710)
  XINFER_PD_TEST_P2_PORT   prefiller #2 PD channel port (default 7711)

The prefiller pools are expected to be UNBALANCED for the KV-capability rows
(P1 large --kv-fraction, P2 small), so a delta that fits P1 but exceeds P2's
free KV proves the headroom gate. Run against an idle cluster with the compose
in docs/disag-pd.md.
"""

import json
import os
import re
import subprocess
import time
import unittest
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

URL = os.environ.get("XINFER_PD_TEST_URL", "").rstrip("/")
MODEL = os.environ.get("XINFER_PD_TEST_MODEL", "")
D_LOG = os.environ.get("XINFER_PD_TEST_D_LOG", "xinfer-pd-d")
P1 = os.environ.get("XINFER_PD_TEST_P1", "xinfer-pd-p1")
P2 = os.environ.get("XINFER_PD_TEST_P2", "xinfer-pd-p2")
P1_PORT = os.environ.get("XINFER_PD_TEST_P1_PORT", "7710")
P2_PORT = os.environ.get("XINFER_PD_TEST_P2_PORT", "7711")
SEED = uuid.uuid4().hex[:8]

# Real source files give the prompts genuine multi-thousand-token residence.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def _src(rel, n=None):
    with open(os.path.join(_ROOT, rel)) as f:
        lines = f.readlines()
    return "".join(lines[:n]) if n else "".join(lines)


FILE1 = _src("src/transfer/comm.rs")
FILE2 = _src("src/core/prefix_cache.rs")
FILE3 = _src("src/core/scheduler.rs", 500)
LONG = (
    "Describe, in exhaustive detail, every message type in the PD protocol, the "
    "handshake, the probe, the state package, the NACK path, and the reconnect "
    "semantics, and how the dispatch FSM weighs residence against readiness. "
) * 60


def request(path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


class _AsyncReq:
    """A fire-and-forget request handle (the body rides urllib in a thread, so
    oversized prompts never hit the curl argv limit). `kill`/`wait` mirror the
    subprocess API the matrix uses; the daemon thread dies with the process."""

    def __init__(self, thread):
        self._t = thread

    def kill(self):
        pass

    def wait(self, timeout=None):
        self._t.join(timeout)


def _docker_logs(container, tail=None):
    cmd = ["docker", "logs"]
    if tail:
        cmd += ["--tail", str(tail)]
    cmd.append(container)
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def _full_d_log():
    return _docker_logs(D_LOG)


@unittest.skipUnless(URL and MODEL, "set XINFER_PD_TEST_URL and XINFER_PD_TEST_MODEL to run")
class PdDispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Wait for the decoder's API to come up.
        deadline = time.time() + 900
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(URL + "/metrics", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(5)
        else:
            raise RuntimeError("the decoder front-end did not become ready")
        cls.base = request("/models")["data"][0]["id"]

    # -- helpers ------------------------------------------------------------
    def complete(self, messages, max_tokens=48):
        return request(
            "/chat/completions",
            {
                "model": MODEL,
                "messages": messages,
                "temperature": 0,
                "max_tokens": max_tokens,
                "stream": False,
            },
        )["choices"][0]["message"]["content"]

    def complete_async(self, messages, max_tokens=16):
        body = json.dumps(
            {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        ).encode()

        def _run():
            try:
                req = urllib.request.Request(URL + "/v1/chat/completions", data=body,
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=900) as response:
                    response.read()
            except Exception:
                pass

        t = __import__("threading").Thread(target=_run, daemon=True)
        t.start()
        return _AsyncReq(t)

    @staticmethod
    def _mark():
        return len(_full_d_log())

    @staticmethod
    def _outcome_since(mark):
        """The most recent dispatch outcome since a log mark."""
        txt = _full_d_log()[mark:]
        t = re.findall(r"prefiller=tcp://127\.0\.0\.1:(\d+) reason=([a-z_0-9]+)", txt)
        if t:
            return ("P" + t[-1][0], t[-1][1])
        l = re.findall(r"\blocal \(([a-z_0-9]+)\)", txt)
        if l:
            return ("D", l[-1])
        q = re.findall(r"\bqueued \(([a-z_0-9]+)\)", txt)
        if q:
            return ("queued", q[-1])
        if "served from D front-end cache" in txt:
            return ("D", "served_local")
        return (None, None)

    @staticmethod
    def _poll_outcome(mark, timeout=150):
        deadline = time.time() + timeout
        while time.time() < deadline:
            o = PdDispatchTest._outcome_since(mark)
            if o[0] is not None:
                return o
            time.sleep(1)
        return (None, None)

    @staticmethod
    def _settle(timeout=90):
        """Wait until neither prefiller has an active prefill (drained)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            idle = all("No runnable work" in _docker_logs(c, 400) for c in (P1, P2))
            if idle:
                time.sleep(2)
                return True
            time.sleep(3)
        return False

    @staticmethod
    def _stop(container):
        subprocess.run(["docker", "stop", "-t", "2", container], capture_output=True)

    @staticmethod
    def _start(container):
        subprocess.run(["docker", "start", container], capture_output=True)

    @staticmethod
    def _wait_handshake(timeout=300):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if all("PD handshake: peer registered" in _docker_logs(c, 2500) for c in (P1, P2)):
                return True
            time.sleep(5)
        return False

    # -- the matrix ---------------------------------------------------------
    def test_01_no_residence_routes_to_a_prefiller(self):
        self._settle()
        mark = self._mark()
        ans = self.complete([{"role": "user", "content":
            f"<<<{SEED} T1>>>\n{FILE1}\n\n[Q] How does the P side stay in order? 2 sentences."}])
        time.sleep(1)
        out = self._outcome_since(mark)
        self.assertTrue(out[0] and out[0].startswith("P"), f"expected a prefiller route, got {out}")
        self.assertIn(out[1], ("direct", "next_most_ready"))
        self.assertTrue(ans.strip())

    def test_02_served_local_tiny_delta(self):
        # A tiny follow-up over a cached prefix is served from the D's front-end cache.
        self._settle()
        conv = [{"role": "user", "content": f"<<<{SEED} T1b>>>\n{FILE2}\n\n[Q] one sentence."}]
        a = self.complete(conv, max_tokens=24)
        conv.append({"role": "assistant", "content": a[:120]})
        conv.append({"role": "user", "content": "tiny follow-up?"})
        mark = self._mark()
        self.complete(conv, max_tokens=16)
        time.sleep(1)
        out = self._outcome_since(mark)
        self.assertEqual(out[0], "D")
        self.assertIn(out[1], ("served_local", "local_delta"))

    def test_03_multi_turn_residence_pinning(self):
        # The SAME conversation over transfer-band turns stays on its holder.
        self._settle()
        conv = []
        holder = None
        ports = []
        for i, f in enumerate([FILE1, FILE2, FILE3, FILE1 + FILE2]):
            conv.append({"role": "user", "content":
                f"<<<{SEED} turn{i}>>>\n{f}\n\n[Q{i}] what does this subsystem do? 2 sentences."})
            mark = self._mark()
            a = self.complete(conv)
            time.sleep(1)
            out = self._outcome_since(mark)
            ports.append(out[0])
            if i == 0:
                holder = out[0]
            conv.append({"role": "assistant", "content": a[:120]})
            self._settle()
        self.assertTrue(holder and holder.startswith("P"), f"no prefiller holder: {ports}")
        for p in ports:
            self.assertEqual(p, holder, f"turn left the holder {holder}: {ports}")

    def test_04_round_robin_spreads_fresh_traffic(self):
        # Fresh zero-residence prompts balance across the pool.
        self._settle()
        ports = set()
        for i in range(4):
            mark = self._mark()
            self.complete([{"role": "user", "content":
                f"<<<{SEED} rr{i}>>>\n{FILE3}\n\n[Q] one sentence."}], max_tokens=12)
            time.sleep(1)
            out = self._outcome_since(mark)
            if out[0] and out[0].startswith("P"):
                ports.add(out[0])
        self.assertGreaterEqual(len(ports), 2, f"fresh traffic did not spread: {ports}")

    def test_05_busy_holder_excluded_by_eta(self):
        # A holder mid-prefill on ANOTHER sequence is excluded; the request goes
        # to the available prefiller with a shipped package (delta-only).
        self._settle()
        # Isolate: stop P2 so a fresh turn lands on P1 (the holder).
        self._stop(P2)
        time.sleep(6)
        mark = self._mark()
        fresh = [{"role": "user", "content": f"<<<{SEED} S2>>>\n{FILE3}\n\n[Q] route me. 2 sentences."}]
        self.complete(fresh)
        time.sleep(1)
        h = self._outcome_since(mark)[0]
        self._start(P2)
        self.assertTrue(self._wait_handshake(), "P2 did not rejoin")
        time.sleep(2)
        # Make the holder busy on a long load sharing the conversation prefix.
        mload = self._mark()
        load = self.complete_async([{"role": "user", "content": fresh[0]["content"] + "\n" + LONG + (FILE1 * 12)}])
        # Wait until the load is genuinely in flight on the holder, then into the
        # prefill window so the holder is busy when the measured turn dispatches.
        deadline = time.time() + 60
        while time.time() < deadline and f"prefiller=tcp://127.0.0.1:{P1_PORT}" not in _full_d_log()[mload:]:
            time.sleep(1)
        time.sleep(8)
        mark = self._mark()
        test = fresh + [{"role": "assistant", "content": "routing"},
                        {"role": "user", "content": f"<<<{SEED} S2d>>>\n{FILE1}\n{LONG}\n\n[Q] delta. 2 sentences."}]
        self.complete(test, timeout=400)
        time.sleep(1)
        out = self._outcome_since(mark)
        load.wait(timeout=600)
        other = P2 if h == f"P{P1_PORT}" else P1
        absorbed = "P shipstate absorb" in (_docker_logs(P1, 8000) + _docker_logs(P2, 8000))
        self.assertNotEqual(out[0], h, f"the busy holder {h} was not excluded: {out}")
        self.assertIn(out[1], ("next_most_ready", "next_most_ready_ship_ns", "ew_ship", "ship_delta_ns"))
        self.assertTrue(absorbed, "the state package was not absorbed on the target")

    def test_06_kv_capability_unbalanced_pools(self):
        # A prompt that fits the large pool but exceeds the small pool's free KV
        # routes to the large prefiller (the headroom gate excludes the small one).
        self._settle()
        big = FILE1 * 24  # ~120k tokens: exceeds P2's small pool, fits P1's large one
        mark = self._mark()
        proc = self.complete_async([{"role": "user", "content":
            f"<<<{SEED} S4>>>\n{big}\n\n[Q] capacity. 2 sentences."}])
        out = self._poll_outcome(mark)
        proc.kill()
        self.assertEqual(out[0], f"P{P1_PORT}",
            f"the KV-capable (large-pool) prefiller should take an oversized prompt: {out}")

    def test_07_kv_compute_bind_to_queue(self):
        # With the large prefiller busy and the small one KV-starved, an
        # over-budget fresh prompt has no capable-ready peer -> queue -> fallback.
        self._settle()
        big = FILE1 * 24
        mload = self._mark()
        load = self.complete_async([{"role": "user", "content": big + LONG}])
        deadline = time.time() + 60
        while time.time() < deadline and f"prefiller=tcp://127.0.0.1:{P1_PORT}" not in _full_d_log()[mload:]:
            time.sleep(1)
        time.sleep(6)
        mark = self._mark()
        proc = self.complete_async([{"role": "user", "content":
            f"<<<{SEED} S4b>>>\n{big}\n{LONG}\n\n[Q] bind. 2 sentences."}])
        out = self._poll_outcome(mark, timeout=180)
        proc.kill()
        load.wait(timeout=600)
        self.assertIn(out[0], ("queued", "D"))
        self.assertIn(out[1], ("no_capable_peer", "all_busy", "all_peers_busy", "local_fallback", "all_down"))

    def test_08_no_transfer_gate_short_request(self):
        # A sub-128-token request never leaves the decoder.
        self._settle()
        mark = self._mark()
        self.complete([{"role": "user", "content": f"{SEED} hi what is 2+2?"}], max_tokens=8)
        time.sleep(1)
        self.assertNotIn("transfered to PD server", _full_d_log()[mark:],
            "a short request was dispatched to a prefiller")

    def test_09_all_down_and_rejoin_handshake(self):
        # Both prefillers stopped -> the D serves locally (all_down); restart ->
        # the reconnect + Register handshake re-admits them.
        self._settle()
        self._stop(P1)
        self._stop(P2)
        time.sleep(8)
        mark = self._mark()
        self.complete([{"role": "user", "content":
            f"<<<{SEED} down>>>\n{FILE2}\n{LONG}\n\n[Q] down. 2 sentences."}], max_tokens=16)
        time.sleep(1)
        out = self._outcome_since(mark)
        self.assertEqual(out[1], "all_down", f"expected the all_down terminal, got {out}")
        self._start(P1)
        self._start(P2)
        self.assertTrue(self._wait_handshake(), "the prefillers did not re-handshake on rejoin")

    def test_10_bounded_queue_local_fallback(self):
        # An unsatisfiable request queues with re-probes and falls back to a local
        # prefill after the bounded queue age (TTFT is never infinite).
        self._settle()
        # Occupy both prefillers with long loads.
        l1 = self.complete_async([{"role": "user", "content": LONG + FILE3 + (FILE1 * 12)}])
        l2 = self.complete_async([{"role": "user", "content": LONG + FILE2 + (FILE1 * 12)}])
        time.sleep(3)
        mark = self._mark()
        proc = self.complete_async([{"role": "user", "content":
            f"<<<{SEED} queue>>>\n{FILE1}\n{LONG}\n\n[Q] unsatisfiable. 2 sentences."}])
        out = self._poll_outcome(mark, timeout=180)
        proc.kill()
        l1.wait(timeout=600)
        l2.wait(timeout=600)
        self.assertIn(out[0], ("queued", "D"))
        self.assertIn(out[1], ("no_capable_peer", "all_busy", "all_peers_busy", "local_fallback", "all_down"))


if __name__ == "__main__":
    unittest.main()