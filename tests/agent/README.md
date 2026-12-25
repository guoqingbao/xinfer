# Live agent checks

Use a disposable working directory and a dedicated unprivileged account. These tests create sessions and the browser test commits a file and switches branches in its fixture. Keep independent checks outside the agent's workspace.

```bash
export AGENT_TEST_ROOT="$(mktemp -d)"
tests/agent/fixture.sh "$AGENT_TEST_ROOT/browser-app"
tests/agent/fixture.sh "$AGENT_TEST_ROOT/ledger-app"
./target/release/xinfer --agent --agent-root "$AGENT_TEST_ROOT" \
  --agent-data "$(mktemp -d)" --server 127.0.0.1:19100 \
  --m /data/Qwen4-35B-A3B-FP8 --max-num-seqs 6 --kv-fraction 0.55
```

In another terminal set `AGENT_TEST_ROOT` to the same directory. Install Playwright and Chromium in a temporary location. Use the private URL printed in the first terminal, including its fragment. Avoid storing the token in shell history.

```bash
read -rsp "Private agent URL " XINFER_AGENT_URL
export XINFER_AGENT_URL
tools="$(mktemp -d)"
npm install --prefix "$tools" playwright
"$tools/node_modules/.bin/playwright" install chromium
NODE_PATH="$tools/node_modules" node tests/agent/browser.cjs
AGENT_PROJECT=ledger-app python3 tests/agent/parallel.py
unset XINFER_AGENT_URL
```

The browser test redirects a pending write, confirms the original file is absent, approves a named write, reviews the diff, stages and commits the change, switches branches and checks statistics and preferences. Optional `CHROMIUM_PATH` selects an installed browser. Set `SCREENSHOTS` to an existing directory to capture the permission and diff views. Run once per fresh fixture.

The parallel test creates six read-only sessions with a shared long prefix. It checks all 12 responses against distinct tags and requires at least 75% prompt reuse on each follow-up. Run with prefix caching enabled and enough free capacity for the batch. This threshold is a regression check for the fixture.

## Coding task

Open a new session in `ledger-app`, select **Ask to write**, then send the following request.

> Our February ledger is wrong. Retry deliveries sometimes inflate revenue, a Tokyo customer's late UTC charges land in the wrong month, and several refunds are off by one cent. Investigate the repository and repair all three issues in the code, keeping the CLI compatible. Read the README first. Add meaningful regression tests in tests/test_report.py, then run python3 -m unittest discover -v and summarize what you changed. Work directly with files using read_file and edit_file or write_file, no shell command except the unittest run.

Inspect proposed edits and the resulting working tree before authorizing any command. After the model finishes, review all generated code before executing it independently.

```bash
git -C "$AGENT_TEST_ROOT/ledger-app" status --short
git -C "$AGENT_TEST_ROOT/ledger-app" diff
python3 tests/agent/verify.py "$AGENT_TEST_ROOT/ledger-app"
```

The original fixture fails the independent checks. A complete repair passes all seven cases plus the project's own tests. Repeat on a separate root, data path, API port and GPU for Qwen3.6.
