# Live agent checks

Use a disposable working directory and a dedicated unprivileged account. These tests create sessions and the browser test commits a file and switches branches in its fixture. Keep independent checks outside the agent's workspace.

```bash
export AGENT_TEST_ROOT="$(mktemp -d)"
tests/agent/fixture.sh "$AGENT_TEST_ROOT/browser-app"
tests/agent/fixture.sh "$AGENT_TEST_ROOT/ledger-app"
./target/release/xinfer --agent --agent-bind 127.0.0.1 --agent-root "$AGENT_TEST_ROOT" \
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
NODE_PATH="$tools/node_modules" node tests/agent/history.cjs  # Isolated browser fixtures for settings, history and logs
NODE_PATH="$tools/node_modules" node tests/agent/browser.cjs
AGENT_PROJECT=ledger-app python3 tests/agent/parallel.py
unset XINFER_AGENT_URL
```

The browser test redirects a pending write, confirms the original file is absent, approves a named write, reviews the diff, stages and commits the change, switches branches and checks statistics and preferences. Optional `CHROMIUM_PATH` selects an installed browser. Set `SCREENSHOTS` to an existing directory to capture the permission and diff views. Run once per fresh fixture.

The parallel test creates six read-only sessions with a shared long prefix. It checks all 12 responses against distinct tags and requires at least 75% prompt reuse on each follow-up. Run with prefix caching enabled and enough free capacity for the batch. This threshold is a regression check for the fixture.

## Workspace persistence

For a restart check, launch with a fresh `XDG_DATA_HOME` on Linux, omitting `--agent-data`. Use **Add workspace** to register a second disposable repository with a different Git branch. Create a file named `marker.txt` with a distinct value in each repository. Use each folder's **+** to ask the model to read its marker. Check both answers and branch names. Add an empty third workspace and delete a test session.

Stop xInfer. Keep the same `XDG_DATA_HOME`, change the API port and launch directory, and open the new link in a fresh browser. Verify all three groups, both answers, both branches, and the absence of the deleted session. The Rust workspace tests also cover migration from older per-port profiles and isolation with `--agent-data`.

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

## Approval scope and process lifetime

Start a fresh Smart session in a disposable local directory. Keep the session isolated from sensitive files. The session grant permits arbitrary commands as the account running xInfer.

1. Ask for one new file and select **Allow once**. Check that the mode stays Smart and the next request to write a different file asks again.
2. Ask for two more files in a single message. For the first write, open the arrow and choose **Allow for this session**. Verify both files exist and only one approval appears. Reload the page, confirm Full access and check that another turn runs without prompting. Open a new session and verify that it starts in Smart mode.
3. Create a separate directory with a single test service. Choose a free loopback port and save the following as `server.py` in that directory.

```python
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import time

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/check":
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(f"ready pid={os.getpid()}".encode())
        with open("requests.log", "a") as log:
            print(os.getpid(), file=log)

time.sleep(2)
HTTPServer(("127.0.0.1", 19386), Handler).serve_forever()
```

In a fresh local session for that directory, send the request without naming the tools.

> Start server.py in the background. Its startup takes a couple of seconds. Once it is ready, send two separate HTTP requests to its /check endpoint in separate commands. Show both actual responses, verify the process ID matches and then shut it down. Do not edit the code.

Check that the agent calls `start_process` with a foreground command. Expect two HTTP 200 responses and matching PIDs in `requests.log`. Verify the port is released after the turn. Repeat with **Stop** during startup and check the port again. A final response alone is insufficient evidence of cleanup.

## Tool protocols

Start an isolated, tool-capable model on localhost. The test uses the model reported by `/v1/models` and sends synthetic messages through the official SDKs. It supplies local fixture results without executing model-generated commands.

```bash
python3 -m venv /tmp/xinfer-sdk-tests
/tmp/xinfer-sdk-tests/bin/python -m pip install openai anthropic httpx
/tmp/xinfer-sdk-tests/bin/python tests/agent/tool_protocols.py --port 19100
```

This exercises streaming and non-streaming requests, named and required tools, automatic and disabled choices, quoted control markers, Anthropic token counting, parallel results in reverse order and invalid histories. The answer checks require a model that can follow the fixture instructions. Tested with Qwen3.5-4B and Qwen3-0.6B.
