#!/bin/bash
set -eu
# Refuse to change any existing project.
mkdir -- "$1"
mkdir "$1"/{ledger,tests}
cd "$1"
git init -q -b main;git config user.name 'Developer';git config user.email 'dev@example.invalid'
cat > README.md <<'MD'
# Station ledger

Invoice summary CLI for co-working space subscriptions. Each JSON Lines event has
a stable id, a kind (charge or refund), a decimal USD amount, a customer and
an ISO 8601 timestamp with offset. The export worker sends overlapping batches.
It may retry an event but never changes its contents. Reports use the merchant's
local calendar. Every individual line is rounded to cents, halves away from zero.
Refunds arrive as positive amounts. Include zero-balance accounts.

    python3 -m ledger 2026-02 Asia/Shanghai < events.jsonl
    python3 -m unittest discover -v

Keep the public API and use the Python standard library.
MD
cat >ledger/__init__.py <<'PY'
from .report import monthly
PY
cat >ledger/events.py <<'PY'
import json
from datetime import datetime
from zoneinfo import ZoneInfo

def read(stream):
    for line in stream:
        if line.strip():
            yield json.loads(line)

def by_month(events, month, timezone):
    zone = ZoneInfo(timezone)
    for event in events:
        local = datetime.fromisoformat(event['timestamp']).replace(tzinfo=zone)
        if local.strftime('%Y-%m') == month:
            yield event
PY
cat >ledger/money.py <<'PY'
def cents(event):
    amount = round(float(event['amount']) * 100)
    return amount if event['kind'] == 'charge' else -amount
PY
cat >ledger/report.py <<'PY'
from collections import defaultdict
from .events import by_month
from .money import cents

def monthly(events, month, timezone):
    totals = defaultdict(int)
    for event in by_month(events, month, timezone):
        totals[event['customer']] += cents(event)
    return dict(sorted(totals.items()))
PY
cat >ledger/__main__.py <<'PY'
import json
import sys
from .events import read
from .report import monthly

def main():
    month, zone = sys.argv[1:]
    print(json.dumps(monthly(read(sys.stdin), month, zone)))

if __name__ == '__main__':
    main()
PY
touch tests/__init__.py
cat >tests/test_report.py <<'PY'
import unittest
from ledger import monthly

class ReportTest(unittest.TestCase):
    def test_charge(self):
        e = dict(id='c1', kind='charge', customer='Ada', amount='4.25', timestamp='2026-02-05T09:30:00+00:00')
        self.assertEqual(monthly([e], '2026-02', 'UTC'), {'Ada': 425})
PY
echo '__pycache__/' >.gitignore
git add .; git commit -qm "Monthly reporting CLI"
git branch release
