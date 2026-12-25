"""Run independent acceptance tests AFTER reviewing the generated project."""
import json
from pathlib import Path
import subprocess
import sys

project = Path(sys.argv[1]).resolve(strict=True)


def check(events, expected):
    result = subprocess.run(
        [sys.executable, "-m", "ledger", "2026-02", "Asia/Tokyo"],
        input="\n".join(json.dumps(e) for e in events),
        cwd=project, text=True, capture_output=True, check=True, timeout=15,
    )
    actual = json.loads(result.stdout)
    if actual != expected:
        raise AssertionError(f"expected {expected}, got {actual}")


def event(key, timestamp="2026-02-01T00:00:00+00:00", amount="1.005", kind="charge"):
    return dict(id=key, timestamp=timestamp, kind=kind, amount=amount, customer="A")


a, b, c = event(1), event(2), event(3, amount="0.005", kind="refund")
check([a, b, a, b, c, c], {"A": 201})
check([a, dict(c, amount="1.005")], {"A": 0})
check([event(4, "2026-01-31T15:00:00+00:00")], {"A": 101})
check([event(4, "2026-02-28T15:00:00+00:00")], {})
check([event(5, "2026-03-01T00:30:00+11:00")], {"A": 101})
check([event(k, amount="0.005") for k in range(120)], {"A": 120})
check([c], {"A": -1})
print("All seven independent checks passed")
subprocess.run([sys.executable, "-m", "unittest", "discover", "-v"],
               cwd=project, check=True, timeout=30)
