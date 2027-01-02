# xInfer agent workspace

Start xInfer from a trusted project directory or specify one with `--agent-root`. The workspace is intended for one trusted operator. Use a dedicated unprivileged account or an isolated container with only the needed project mounted.

```bash
xinfer --m /data/Qwen4-35B-A3B-FP8 \
  --agent --agent-root /path/to/project
```

With the Python wheel, run `python3 -m xinfer.server --m /path/to/model --agent`. Python starts the workspace and Chat UI on the same engine as the API. Omit `--agent` for the API alone or use `--ui-server` for chat and the API. On macOS and Linux, both the native CLI and `python3 -m xinfer.server --agent` support restart, stop and model switching from Settings. Calling `Engine.start_server` directly leaves process management to the embedding application.

Open the highlighted **Agent UI** link immediately below the Chat UI link. The default listener prints the LAN link first and the loopback link second. Both include the same 16-character access token in the URL fragment (`#token=…`). The browser removes its secret fragment from the address bar and stores the bearer token in session storage. Starting a new CLI process generates a new URL. Restarts and model switches from Settings retain the current token. Protect terminal output and service logs. Anyone with the URL can change permissions and run commands as the service account.

| Port | Role | Access |
| --- | --- | --- |
| API port, default 8000 | Inference API | Listens on all IPv4 interfaces by default. The agent token does not protect this port. |
| API port + 1 | Existing chat UI, linked from Chat | rustchatui listens on all interfaces. Firewall this port on shared networks. |
| API port + 2 | Agent, statistics, logs and settings | All IPv4 interfaces by default. Private API routes require the operator bearer token. |
| Operator-selected address | Optional executor service | Off by default. Uses HTTPS and a separate pairing credential. |

The native and Python launchers default to `0.0.0.0` for the inference API in all server modes. Agent mode requires TCP. Limit HTTP access to trusted networks. To restrict both the API and workspace to loopback, use `--server 127.0.0.1 --agent-bind 127.0.0.1` in the native CLI or `--host 127.0.0.1 --agent-bind 127.0.0.1` in Python. Protect the separate Chat UI listener with a firewall.

The agent calls the API from the server. Chat UI calls it from the browser, so remote chat needs a reachable API address. Choose **LAN Access** if prompted. When specifying a bind address explicitly, use the server’s LAN address for remote chat.

## Managing the server

Open **Settings → Inference server** to restart or stop the server. Confirming **Stop**, **Restart**, a model switch or a restart with a draft interrupts active inference and agent turns and cancels pending approvals. You can switch even while a cancelled request is still running on the GPU. The server accepts the command immediately. Releasing GPU resources and reloading the model can take longer. Allow any explicit Git operation to finish first. Changing the KV cache or Engram memory settings still requires an idle server. Restart reloads the current model and retains the API address, workspace, history and login. The native CLI also reuses the GGUF quantization, Engram, draft model and vision projector selections with the original launch settings. Restarting from Settings requires no terminal input. Executor sharing ends at shutdown. **Stop** closes all three listeners. Start xInfer from the terminal to bring them back.

**LoRA** appears beside the message box when [adapters are loaded](lora.md). Choose an adapter by name or select **Base model**. Each session remembers its own choice. New sessions start on the base model. The choice is locked during a turn, including tool calls and summaries. If a saved adapter is unavailable, select another adapter or the base before sending. Switching base models clears the previous model’s LoRA launch options.

**Quantized KV cache** switches a managed, single-node server between Auto and a compatible cache format. The switch is hidden for unsupported layouts, disaggregated serving and other explicit cache modes.

- **CUDA** offers FP8 for compatible paged attention on SM80 and newer, for both GGUF and safetensors. Model weight precision is independent of cache precision. Every selected GPU must support the cache. Settings shows the GPU architecture and the FP8 backend. Software conversion can reduce throughput.
- **Metal** offers Q8_0 for supported GGUF models. It stores 32 values in 34 bytes, compared with 64 bytes for BF16 or F16.

FlashInfer requires E4M3 support in the compiled kernels and a compatible attention shape. On SM8x, FlashInfer software FP8 is a build option (`ENABLE_FLASHINFER_SOFTWARE_FP8=1` when building attention.rs). FlashAttention uses FP8 on SM90 only. Native CUDA kernels handle supported fallback shapes and Qwen4 sparse attention.

Confirming a change restarts the same model with `--kvcache-dtype=fp8` or `--kvcache-dtype=q8_0`. **Off · Auto** removes that option. The draft model and other launch settings are preserved. Quantization can change generated text. If startup fails, the launcher restores the previous arguments. When upgrading from an older launcher, stop it and launch the new binary once so the supervisor can advertise its cache controls.

**Model library** groups models into three tabs.

- **ModelScope** uses `MODELSCOPE_CACHE` or `~/.cache/modelscope` following the [ModelScope SDK](https://github.com/modelscope/modelscope/blob/master/modelscope/hub/utils/utils.py#L164-L231). It recognizes snapshots under `models/owner--name/snapshots` and older layouts such as `hub/models/owner/name`.
- **Hugging Face** scans the local hub cache, including cached snapshots and their linked files. The search path follows `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, then `HF_HOME/hub`, with the usual default of `~/.cache/huggingface/hub` on Linux and macOS.
- **Folders** lists directories you add. Choose **Add model cache folder** for a trusted absolute path on the server. The library checks the folder and its immediate subfolders. Add a deeper directory directly if needed. Removing a folder only removes its saved scan location. Use **Rescan models** after changing files or GPU workloads.

For a split GGUF, **Model details** lists the files in shard order. The library checks each header, including a metadata-only first shard, and checks the split indices and tensor totals when present. A missing intermediate shard blocks switching.

* For **DeepSeek V4.1 Flash 1017**, keep the five numbered backbone files and `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` together. This release counts Engram as part six. Add a matching `dspark-*.gguf` in the same folder. Switching uses the validated Engram table and automatically enables DSpark when one compatible draft is found.
* For **Qwen4**, the library identifies the PLE table by its tensor. If the second numbered shard is absent, a single matching `<model>-ngram-<quant>.gguf` beside the model or in its `ngram/` subfolder can supply the table. The numbered shard takes precedence. The library excludes the CPU-backed PLE table from the GPU weight estimate.

For DeepSeek V4.1, **Engram host memory** lets you cache rows on demand with a suggested 20% of available RAM or load all weights at startup. Confirm the restart after active jobs finish. DSpark supports one active sequence on a single GPU or on [multiple CUDA GPUs with NCCL](deepseek41.md#dspark-3) (for example, `--d 0,1,2,3`). Multiple chats on that server queue for inference.

**DFlash2** drafts in GGUF files or safetensors directories appear alongside matching Qwen3.5, Qwen3-VL and Qwen4 targets. Discovery checks the model family, hidden size, vocabulary and target layers. Keep the Qwen version in the draft folder name if the checkpoint does not identify its target. For a directly launched local model, xInfer also checks adjacent folders with `dflash` in their names. Older DFlash checkpoints appear with an explanation and cannot be enabled.

If the active model has a compatible draft, choose **Restart with DFlash2** to keep the target and GPU placement and use the draft’s default proposal count. For another target, choose **Switch with DFlash2**. Review both paths and the GPUs before confirming. The server checks the draft and available memory again. **DFlash2 active** shows the configured draft when acceleration is already enabled.

Expand **Model details** to check the architecture, disk size, path and planned GPU placement. The support check uses architecture, quantization, build features and required files. It cannot verify every tensor or tokenizer without loading the model. Model discovery never downloads weights.

* **Fits on** compares estimated GPU weights against CUDA device capacity or the Metal recommended working set. It includes a reserve of 10% of each shard or 2 GiB per GPU, whichever is larger. Qwen4 safetensors estimates exclude CPU-backed n-gram tables. NCCL builds can split weights across compatible GPUs.
* **Ready to switch** also checks free memory plus the estimated allocation released by the current instance. On Macs with unified memory, the planner caps free space by available system memory and counts only this worker’s Metal allocations as reclaimable. On CUDA, the planner tracks GPU processes that appear during loading and caps the estimate at the startup memory change. Other processes starting during that interval can affect the estimate. Actual memory needs depend on context size, KV cache, CUDA graphs and runtime buffers.
* **Switch** is available for eligible local models on a single-node server with Metal memory reporting or NVIDIA telemetry. The server checks placement again on confirmation. A switch resets model-specific options such as the previous draft model, in-place quantization and KV dtype. If the replacement exits before becoming ready, the supervisor attempts to restore the previous launch once. Check terminal output if startup fails.

### Switching with offload

The **Ready to switch** filter includes models marked **Fits with offload** when their full weights exceed the available GPU budget. When a full load fits, the optional offload button is under **Model details**. Open **Disk offload** on Metal or **CPU offload** on CUDA. For models with automatic expert caching, use **Switch with CPU offload**. The runner sizes the cache after reserving space for context. For adjustable caches, the slider starts at the largest estimated safe GPU allocation after unloading the current worker. Move it left to leave more room for context and temporary buffers. Moving more weights off the GPU can slow generation.

* **Metal** reads eligible packed GGUF feed-forward layers or routed experts from the model files on demand. Use a local SSD. For dense models such as Muse-Glimmer, the slider moves in whole layers.
* **CUDA** uses pinned CPU RAM. With routed experts it keeps a full host bank, including GPU-cached experts. With a supported dense GGUF it keeps only the offloaded feed-forward layers in RAM. The dialog shows available RAM and the estimated remainder after allocating those weights.
* On both platforms, dense GGUF offload uses one GPU and keeps at least 20% of the feed-forward weights on it. For routed experts, the slider keeps at least 10% of the experts per layer and enough for one token. Both backends allow for staging buffers in addition to the normal GPU reserve. Unknown layouts, insufficient host memory or too little room for the minimum GPU allocation can prevent a switch.

After upgrading xInfer, relaunch the agent from the command line once so the supervisor can apply offload settings. The server checks the selected budget again on confirmation. Restart keeps it, switching to another model replaces it, and a failed load restores the previous setting with the previous model. See [offload settings](moe_offload.md) for command-line equivalents and supported formats.

## Activity log

Open **Logs** to see the most recent 150 matching events. The chart counts only the events currently displayed. Search the recorded message or select an event type. Expand a row to inspect and copy the original record. API timings measure time to response headers. Inference rows show time to first token and decode speed.

Use **Pause** to freeze the list. Loading **Older events** also pauses live updates. **Resume** returns to the latest matching page.

## Workspaces

The **Workspaces** sidebar groups saved sessions by project folder. The initial folder is the current directory or the one passed to `--agent-root`. Starting from another directory adds it to the same list. Expand a folder to reopen a session, use its **+** to start one there, or search by path or session title.

**Add workspace** opens at the server user's home directory. Type part of a folder name to narrow the list, or paste an absolute path. Click a folder or use ↑, ↓ and Enter to open it. Use the home and up buttons to return home or go up one level. Only the **Add workspace** confirmation registers the selected folder. Folders containing the agent's private data are available for navigation only.

In **Working directory**, `.` means the selected workspace root. Enter a subfolder such as `src` to work inside it. For a separate project, add or select its workspace in the sidebar.

Reopening a session shows the latest messages and context immediately. Earlier messages load automatically in the background. You can scroll up to read them while new messages arrive.

Each local session keeps its original workspace and working directory, including for Git and background processes. If a folder goes missing, you can still read its history. Restore the folder before running tools. Remote sessions use the paired executor's directory. When you enable executor sharing, only the initial workspace is shared.

## Sessions and actions

The session footer shows live decoding speed in tokens per second. It samples the active request over roughly one second, including reasoning and tool-call tokens. Prefill, tool execution and approval waits are excluded. During a turn, the footer keeps the most recent speed visible for five seconds between decoding steps. Longer pauses show **—** until decoding resumes. **Last** shows the average for the most recent completed model response in this session.

1. Choose Local or a paired executor and a project directory beneath that executor's root. Both stay fixed for that session. Start another session to change them. Use separate working copies for simultaneous edits.
2. Session settings provide Engineer, Reviewer and Planner prompts. Edit the prompt, auto-compaction threshold or session name between turns. The permission selector controls actual capabilities independently of prompt wording.
3. Send instructions. Each sequence of calls between messages appears as one group. Expand it to see individual arguments, approvals, results and diffs. A pending approval stays visible even with the group closed. Clicking a file revision opens its recorded diff. The workspace panel shows the current repository, including changes made outside xInfer.
4. While the agent works, send **Steer** to redirect it. Steering interrupts generation, supersedes outstanding approval and skips remaining calls in that batch. A tool already executing may finish. Stop cancels the turn. Neither operation rolls back changes. Inspect the working tree after interruption.
5. Use the trash icon beside a saved session or open **Session settings** and choose **Delete**. Confirm the title, directory and timestamp. Stop active sessions first. Deletion removes the conversation and tool history. Workspace files, server logs and usage statistics remain.
6. Verify the tool results and tests. A model may claim completion without performing an edit. The footer counts successful tools and recorded file revisions. Commands can also change files directly.
7. Use the sidebar to review staged and unstaged changes, stage or unstage a file, commit the index, inspect recent commits, create a branch or switch local branches. Commit includes everything already staged. Branch changes require a clean tree. Git operations apply to the entire repository within the executor root. Linked worktrees and bare repositories are unsupported. The built-in Git commands disable hooks and commit signing.

| Mode | File tools | Local shell |
| --- | --- | --- |
| Read only | List, read, search, inspect Git | Unavailable |
| Ask to write | Approve every change | Approve each command |
| Smart, default | Approve first change per path in a turn. Steering clears per-file grants. | Recognized inspections run automatically. Approve other commands. |
| Full access | Automatic | Automatic |

Choose **Allow once** for the proposed action, or use the arrow beside it and select **Allow for this session**. This grants Full access to that session immediately, including the pending action, future turns and reopens. Change the permission selector between turns to revoke it. Other sessions keep their own modes. Executor-side restrictions still apply.

Smart mode handles a restricted set of local inspections directly, without passing the submitted text to a shell. These include workspace file listings, file previews, simple filename searches, Git status, log and diff, and GPU status. Filters such as `head` and literal `grep` are supported for selected commands. External paths, interpreters, project builds, arbitrary pipelines and unrecognized commands require approval.

Shell commands use `sh -c` and have the operating system permissions of xInfer, including access outside the project. The file tool path checks do not sandbox shell commands. Review generated code before approving tests. Do not expose secrets, private keys or untrusted repositories to this service. Git project and global configuration, including filters, must be trusted.

For local test servers on Unix, the system prompt instructs the model to use `start_process` with a foreground command. The executor keeps one process group alive across calls in that turn and captures the last 8 KiB of output. The model can use `process_status` to check startup logs, probe readiness and run tests with `run`, then use `stop_process`. Stopping or ending the turn also cleans up the group. The time limit is 15 minutes. Ordinary `run` calls clean up their process group on return, including commands launched with `&` or `nohup`. Their timeout defaults to 60 seconds and can be raised to 600 seconds with `timeout_seconds`.

### Web search

Select **Web** beside **Thinking** before sending a message. On narrow screens the globe icon represents Web. One click enables search and public page retrieval for this session, including in Read only mode. Click again between turns to disable both tools. New and older sessions default to off. The setting persists across reopens. Turning it off preserves previous results in the transcript. Changing the available tools changes the prompt prefix.

The operator host contacts [Exa MCP](https://exa.ai/mcp) over HTTPS, including when the workspace is on a paired executor. No API key is required and rate limits apply. The provider receives model-generated search terms, URLs and optional focus terms. The client does not attach chat history or workspace files, but the model could include sensitive text in its arguments. Keep Web off for confidential sessions. Shell commands have separate permissions and can still use the network.

* `web_search` accepts `{"query":"Rust Option enum official documentation","limit":3}`. It returns titles, URLs and short excerpts. The default is four results and the range is one to eight.
* `web_fetch` accepts `{"url":"https://doc.rust-lang.org/std/option/enum.Option.html","query":"enum variants"}`. Omit `query` for the beginning of the page. Use focused queries to retrieve relevant passages on long pages. Only public HTTP(S) domain URLs are supported. The agent sends the URL to Exa for retrieval.
* Expand a web call in **Tool activity** to see its sources. Check the linked page before relying on a summary. A website can contain misleading text or instructions.

These tools run in the private agent. Clients of the inference APIs continue to execute their own function tools.

### Reading and editing files

Local sessions with write access accept absolute paths and parent-relative paths such as `../other-project/src/lib.rs` for file tools and shell working directories. In **Full access**, the agent can read and edit other projects without prompting. **Smart** and **Ask to write** show the absolute destination and ask before each external operation, including reads. **Allow once** applies to that operation only. The session folder and Git sidebar stay on the original project.

Read-only sessions and paired executors keep file tools inside the session directory. File tools require UTF-8 paths, accept text files up to 1 MiB and reject symlinks and Git metadata paths.

* Use `glob` to find files by path, for example `{"path":"src","pattern":"**/*.rs"}`. Patterns are relative to `path`, which defaults to the working directory. Returned paths work directly with `read_file`. Within one path component, `*` matches any number of characters and `?` matches one. Use `**/` for zero or more folders. Results default to 50 paths and allow up to 100. Both recursive tools stop after 3,000 entries and skip symlinks, `.git`, `target`, `.venv` and `node_modules`.
* Use `search` to find a symbol or error in a file or directory. It matches literal text by default. For example, `{"path":"src","query":"^fn (open|save)","mode":"regex","context":2,"limit":10}` finds up to ten matching lines with two lines on each side. Regex mode uses Rust syntax. The default is 30 matches with no surrounding lines. The maximum is 100 matches and five lines on either side. Narrow the path or pattern if the search reports truncation.
* Read a range with `read_file`, for example `{"path":"src/main.rs","start_line":42,"limit":40}` for lines 42 through 81. Line numbers start at 1 and match `search` results. The `42: ` prefix is a display label. Reads default to 120 lines with a maximum of 500 lines and 24,000 source bytes. The range label reports which lines were returned and the total line count. Omitted positions always mean line 1. Request another range explicitly only when more evidence is needed.
* Use `offset` for legacy raw reads and for a long line that spans pages. It remains a zero-based UTF-8 byte position. Copy `next_offset` exactly. A request can specify either `offset` or `start_line`.
* To revise a small section, pass the original text, including indentation, as `old` and the replacement as `new` to `edit_file`. Leave out display labels. The match must be unique. For repeated code, include surrounding context or provide `start_line` to restrict where the match can begin. The tool checks the text again before writing. If an edit fails, search for the current text before retrying. Review the returned diff and run the relevant tests.

The numbered view follows [OpenCode’s read tool](https://github.com/anomalyco/opencode/blob/dev/packages/core/src/tool/plugin/read.ts). Matching source text before a change follows [Anthropic’s text editor](https://platform.claude.com/docs/en/agents-and-tools/tool-use/text-editor-tool). OpenAI’s [patch tool](https://developers.openai.com/api/docs/guides/tools-apply-patch) also relies on source context to locate edits. xInfer uses its existing exact replacement tool with a line constraint for repeated code.

Approvals expire after 15 minutes. There is no fixed step limit per turn. The agent uses the server’s `--max-tokens` setting and the space remaining in the model context for each response. A response can contain multiple tool calls. The agent validates the whole batch before execution, then checks permissions and runs each call in order. If a tool name or argument fails validation, the agent skips the entire batch and returns the error and available tools to the model so it can correct the request. Duplicate requests are skipped. After two consecutive batches with no executed calls, the agent requests a plain-text answer without tool definitions. Steering resets duplicate detection. One turn runs per session with up to 16 active sessions. Interrupted calls are never replayed automatically.

Shell commands, file edits and Git changes can run concurrently in separate workspaces. They wait for one another when the workspace roots match or one contains the other, so each shell command can record its own file changes. Explicit external paths and working directories use the target path for coordination. xInfer cannot track paths a shell script accesses internally. Use separate working copies for concurrent builds and edits. Read-only tools and web requests remain available while a command runs.

The harness marks progress messages as `commentary` and completed answers as `final_answer`. The same phases are available through the [OpenAI Responses endpoint](tool_parsing.md#openai-responses-and-assistant-phases).

### Consecutive tool calls

In **Session settings → Maximum consecutive tool calls before review**, choose how often the agent should pause to assess the evidence. New and existing sessions default to **100 calls**. You can change this between turns.

Each requested tool call counts, including calls grouped in a single response. When a batch reaches or crosses the threshold, the agent finishes the batch and resets the count. The next request asks the model to answer if it has enough evidence. If more work is needed, it asks the model to explain what is missing and take a focused next step. Tools remain available. The reminder appears only in that request. A new user instruction starts a fresh count. Duplicate detection and the two-batch stall rule still apply.

The **Session prompt cache hit rate** divides the session’s total cached input tokens by its total input tokens across all recorded agent steps. The rate carries across turns, compaction and reopening a session. The context meter shows only the current window. Background summarization and generated output are excluded from the session rate.

### Automatic context compaction

Choose **Session settings → Auto-compact context at** to set a threshold from **50% to 95%** for the session. New and existing sessions default to **80%**. The context bar marks this threshold. The footer warns within five percentage points, and the timeline shows the token counts before and after compaction.

Before each model call, including after a batch of tools, the agent counts the rendered prompt with the system instructions, tool definitions and chat template. When the threshold is reached, the loaded model summarizes earlier work with tools disabled. The agent keeps the latest instruction intact and retains the latest complete tool exchange and most recent confirmed file change when space permits. A new steering message stays separate from the summary of earlier actions. The agent can keep calling tools after compaction. Long results may be excerpted. The timeline indicates when the agent used excerpts because the summary was unavailable. Compaction takes an extra model call and can lose details. Check the original transcript or read a specific range again for exact text.

Reopening the session reuses the compacted history. The full conversation and tool results remain visible. If the fixed instructions, tools and latest request alone fill the model window, shorten the prompt or increase the model context length.

## Pair two xInfer instances

On the executor host, open **Settings**, choose a specific interface IP and port, leave writes off unless needed and enable sharing. Transfer the displayed credential privately. On the operator host add the executor using its name, the exact IP and port, and that credential. Choose it in a new session.

The credential contains a random bearer secret and the listener's certificate. The client trusts that certificate for the configured IP and disables redirects and proxies. Stop sharing to revoke access. Sharing also ends on restart. Pair again with the new credential. Removing a saved executor only forgets it on the operator host.

A paired client has access to the entire shared root. The sharing host enforces read-only or read/write file and Git operations. Remote shell commands are unavailable. Share only an isolated directory with trusted peers. Treat write access as permission to change code that you might later execute.

## Statistics and storage

The server records completed inference sequences for the active model, including calls made outside the agent. Recent logs include HTTP status and header latency, inference times, token counts, tool timing and errors. They omit request bodies. Session history contains prompts, model text, command output, file contents and diffs. Paired credentials are stored locally in the same SQLite database without application-level encryption.

The default profile is stored under `xinfer/agent/private` in the OS user's local data directory. Workspaces, transcripts, paired executors, model folders, logs and usage are shared across API ports. Every operator login for this profile can access all its workspaces. To isolate them, use a separate `--agent-data` directory outside all project folders.

On startup the default profile imports each older `xinfer/agent-<api-port>/private/workspace.sqlite` once. Original databases remain on disk. Stop older versions before migrating so their last changes are included. Explicit profiles upgrade in place and skip the port scan.

The private directory must be owner-only on Unix. Protect SQLite WAL files and backups too. Delete individual sessions from session settings. Usage aggregates persist and the activity log retains approximately 10,000 entries. Monitor disk usage.

- Token volume and the overview totals use the browser’s local time zone, matching the activity log. Weeks begin on Monday and months begin on the first day. The current interval is partial. Hourly tooltips show the local offset to distinguish repeated hours when daylight saving time ends. The hit rate divides reused input tokens by all input tokens.
- Prefill uses uncached prompt tokens divided by request time to first token, including queue time. Decode excludes the first token. Aggregate rates are weighted by request duration. Active rates and hardware readings are live snapshots. The UI reports telemetry dropped if the bounded queue fills or storage fails.
- Global KV counts are token slots shared across all requests. Prefix cache is part of occupied capacity. During inference, session context shows the current prompt plus tokens generated so far. Between requests it shows the latest completed usage. A cancelled request can leave reusable prefix blocks in the global cache. Category sizes are tokenizer estimates adjusted for template serialization.
- Weight size sums model files on disk. CPU process ranking uses CPU usage. NVIDIA GPU ranking uses process VRAM reported by `nvidia-smi`. The hardware view covers visible host devices. Missing GPU telemetry is shown as unavailable.

## Development and testing

The Rust binary embeds the checked-in bundle. After changing `web/agent/src`, run `cd web/agent && npm ci && npm run build`, then rebuild xInfer. No Node runtime is needed to serve the site. See [the integration tests](../tests/agent/README.md) for browser, coding and parallel cache checks.
