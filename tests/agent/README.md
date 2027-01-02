# Live agent checks

Use a disposable working directory and a dedicated unprivileged account. These tests create sessions and the browser test commits a file and switches branches in its fixture. Keep independent checks outside the agent's workspace.

```bash
export AGENT_TEST_ROOT="$(mktemp -d)"
tests/agent/fixture.sh "$AGENT_TEST_ROOT/browser-app"
tests/agent/fixture.sh "$AGENT_TEST_ROOT/ledger-app"
xinfer --agent --agent-bind 127.0.0.1 --agent-root "$AGENT_TEST_ROOT" \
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
NODE_PATH="$tools/node_modules" node tests/agent/draft.cjs    # Isolated DFlash2 discovery and restart checks
NODE_PATH="$tools/node_modules" node tests/agent/history.cjs  # Isolated browser fixtures for settings, history and logs
NODE_PATH="$tools/node_modules" node tests/agent/browser.cjs
AGENT_PROJECT=ledger-app python3 tests/agent/parallel.py
unset XINFER_AGENT_URL
```

The browser test redirects a pending write, confirms the original file is absent, approves a named write, reviews the diff, stages and commits the change, switches branches and checks statistics and preferences. Optional `CHROMIUM_PATH` selects an installed browser. Set `SCREENSHOTS` to an existing directory to capture the permission and diff views. Run once per fresh fixture.

The parallel test creates six read-only sessions with a shared long prefix. It checks all 12 responses against distinct tags and requires at least 75% prompt reuse on each follow-up. Run with prefix caching enabled and enough free capacity for the batch. This threshold is a regression check for the fixture.

## DeepSeek V4.1 long-context agent

Use a disposable loopback agent on this host, with a writable test workspace, prefix caching, the 1017 tokenizer and a 1M context. This test writes 23 synthetic audit files and creates a read-only session. It can take tens of minutes on two GPUs.

```bash
read -rsp "Disposable local agent URL " XINFER_DISPOSABLE_AGENT_URL
XINFER_DISPOSABLE_AGENT_URL="$XINFER_DISPOSABLE_AGENT_URL" python3 tests/agent/long_context.py
unset XINFER_DISPOSABLE_AGENT_URL
```

The model reads the files in batches. Above 220,000 and 524,288 prompt tokens the test interrupts an answer during decode, steers to a retrieval task and checks the returned codes. It requires at least 98% prefix reuse after steering, matched tool results and a fresh pair of reads at each size. Finally, it checks that the agent can find a service with glob and grep, follow a reference into a settings file and report the correct port. A timeout, early compaction or incomplete answer fails the test.

## Live Stop and Restart during inference

This check **restarts and then stops** a disposable local Agent. Give it a separate workspace and profile. Use an instruction model such as Qwen3.5-4B GGUF with `--max-model-len 8192 --prefill-chunk-size 8192`. The test needs a long enough prefill to observe a GPU request after session cancellation. It checks that Restart saves an interrupted turn, the same browser reconnects, and Stop works even after the session has disappeared from the active jobs.

```bash
read -rsp "Disposable local agent URL " XINFER_DISPOSABLE_AGENT_URL
XINFER_DISPOSABLE_AGENT_URL="$XINFER_DISPOSABLE_AGENT_URL" NODE_PATH="$tools/node_modules" node tests/agent/control-live.cjs
unset XINFER_DISPOSABLE_AGENT_URL
```

## Live CUDA or Metal KV-cache restart

Launch a disposable local Agent with a compatible CUDA target using Auto or FP8, or a Metal GGUF target using Auto or Q8_0. Redirect the server output to a private log and set `XINFER_AGENT_URL` as above. The test cancels each change first, then restarts twice, checks the live cache dtype in the log, requests a completion after each restart, and verifies that the original model, draft and cache mode return.

```bash
export AGENT_SERVER_LOG=/path/to/private-server.log
NODE_PATH="$tools/node_modules" node tests/agent/kv-cache-live.cjs
```

For Qwen instruction models with at least 24,576 tokens of context, set `XINFER_LONG_KV_TEST=1` and launch with `--prefill-chunk-size 4096`. In both cache modes the test checks retrieval from a multi-chunk inventory and verifies all 400 numbers in a response longer than 1,000 tokens. It accepts either whitespace or comma separators. The short test also checks usage polling for saved sessions after restart.

## Live DFlash2 restart

Use a dedicated local Agent server and a disposable workspace. Start the target without a draft and redirect its output to a private log. Pick a matching draft visible in Settings. Set `XINFER_AGENT_URL`, `AGENT_TEST_ROOT`, and the Playwright paths as above. The test restarts this server and leaves DFlash2 enabled.

```bash
printf 'The release marker is MANGO-742.\n' > "$AGENT_TEST_ROOT/marker.txt"
export AGENT_DRAFT_PATH=/path/to/Qwen3.5-4B-DFlash2
export AGENT_SERVER_LOG=/path/to/private-server.log
NODE_PATH="$tools/node_modules" node tests/agent/dflash-live.cjs baseline
NODE_PATH="$tools/node_modules" node tests/agent/dflash-live.cjs enable
```

Both runs send the same read-only task through the composer and check the tool output and final answer. The second run selects **Restart with DFlash2**, checks the draft path before confirming, and waits for **DFlash2 active** after reconnection. Use `active` to repeat the task without restarting. With `AGENT_SERVER_LOG` set, the test checks verification activity during each turn and reports the accepted and proposed token counts. Keep other requests off this server during the test.

## Web tools

The offline browser fixtures cover one-click toggling, persistence across reopens, session isolation and source links. Rust tests use recorded response shapes for JSON and SSE. To exercise the live provider with a model, create a fresh **Read only** session in a disposable workspace. Enable **Web** and send the following request.

> Search for the Rust Option enum in the official Rust documentation. Open the official page with web_fetch to check its two variants and cite the source.

Expand the tool results and check that the search and page both link to the Rust documentation and the answer identifies `Some` and `None`. Start a separate session to verify Web defaults to off. Reopen the first session and turn Web off.

## Candidate agent tools

The private agent has separate tools for [path discovery, text search and web research](https://opencode.ai/docs/tools/). The following candidates are still missing from its function list. The names below describe proposed interfaces.

| Priority | Proposed tool | Implementation and regression check |
| --- | --- | --- |
| 1 | `apply_patch` | Use [context-based patches](https://developers.openai.com/api/docs/guides/tools-apply-patch) for related edits. Check every path, old context and approval before writing. A stale second file should leave the first untouched. |
| 2 | `update_plan` | Persist [task progress](https://code.claude.com/docs/en/tools-reference) as session events. Restore unfinished steps after compaction and reopen. Keep plans isolated across sessions. |
| 3 | `lsp` | Use a [language server](https://code.claude.com/docs/en/tools-reference) for definitions, references and diagnostics. Require approval to start a server. Check same-name symbols in different scopes, and keep text search usable without a server. |
| 4 | `view_image` | Offer local image inspection only to vision-capable models. Reuse the workspace boundary and cap image dimensions and decoded size. Test links outside the workspace and malformed images. |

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
/tmp/xinfer-sdk-tests/bin/python -m pip install openai anthropic
/tmp/xinfer-sdk-tests/bin/python tests/agent/tool_protocols.py --port 19100
```

This exercises streaming and non-streaming requests on Responses, Chat Completions and Anthropic Messages, assistant phases, manual and stored history, strict schemas, allowed, named and required tools, automatic and disabled choices, quoted control markers, Anthropic token counting, parallel results in reverse order and invalid histories. The answer checks require a model that can follow the fixture instructions. Tested with Qwen3-4B and Qwen3.5-4B.

For a focused check of prompt encoding and generated control IDs, run
`/tmp/xinfer-sdk-tests/bin/python tests/agent/marker_roundtrip.py --url http://127.0.0.1:19100`.
It compares the model's native markers with identical user text, checks
streamed answers and calls with thinking enabled and disabled, then replays
a synthetic tool result in streaming and non-streaming chat. This test
requires a tokenizer with known control IDs and a model that supports
automatic tool selection. It does not run commands from the model.

## Agent context and file paging

Use a fresh, disposable project and a server with `--max-model-len 4096`. Generate these two UTF-8 files in the empty project.

```python
from pathlib import Path
Path("file.txt").write_text("tag RED. " + "test passed. " * 1550 + " final build tag RED.")
Path("update.txt").write_text("red\nblue\nred\ngreen\n")
Path("task.txt").write_text("old\n" * 250 + "MARKER\nTAG=NAVY\nEND\n")
```

1. Create a read-only session with thinking off. In **Session settings**, confirm that auto-compaction defaults to 80%. Ask “Call the read_file tool exactly once with path file.txt. Then reply with only the final build tag in the file.”
2. Confirm one file read, one compaction notice and an answer containing `RED`. With the Qwen tokenizer, the prompt before compaction exceeds 4,096 tokens. The next prompt should be below 3,277 tokens. The original result should still be visible in the tool details.
3. Reopen the session and ask for the same tag without tools. Verify `RED` again without another compaction or file read.
4. In a separate session ask “Use search on task.txt with the literal query MARKER and context=0. Then use read_file with start_line from search and limit=2. Tell me the TAG value on the next line.” Verify the tool arguments include `start_line=251` and `limit=2`. The result should contain `NAVY` and `[Lines 251-252 of 253]`. Verify there is no automatic read of line 253.
5. In a new **Ask to write** session, ask “Read update.txt and use edit_file with start_line=3 to change red on line 3 to gold. Leave the other lines unchanged. Do not use the shell.” Check the proposed edit and allow it once. Confirm that only the second occurrence changed in the file and the returned diff.
