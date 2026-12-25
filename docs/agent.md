# xInfer agent workspace

Start xInfer with a trusted project directory and a separate history directory. The workspace is intended for one trusted operator. Use a dedicated unprivileged account or an isolated container with only the needed project mounted.

```bash
./target/release/xinfer --m /data/Qwen4-35B-A3B-FP8 \
  --agent --agent-root /path/to/project --agent-data /path/to/private-history \
  --server 127.0.0.1:8000
```

Open the private URL printed at startup. The browser removes its secret fragment from the address bar and stores the bearer token in session storage. A restart generates a new URL. Protect terminal output and service logs. Anyone with the URL can change permissions and run commands as the service account.

| Port | Role | Access |
| --- | --- | --- |
| API port, default 8000 | Inference API | Existing API access rules. Agent mode defaults to loopback. |
| API port + 1 | Existing chat UI, linked from Chat | rustchatui listens on all interfaces. Firewall this port on shared networks. |
| API port + 2 | Agent, statistics, logs and settings | IPv4 loopback. Private API routes require the operator bearer token. |
| Operator-selected address | Optional executor service | Off by default. Uses HTTPS and a separate pairing credential. |

For a remote browser, forward the agent and chat ports over SSH using the same local port numbers. The private URL uses loopback. Agent mode requires TCP. Standalone `--ui-server` works as before.

## Sessions and actions

1. Choose Local or a paired executor and a project directory beneath that executor's root. Both stay fixed for that session. Start another session to change them. Use separate working copies for simultaneous edits.
2. Session settings provide Engineer, Reviewer and Planner prompts. Edit the prompt or session name between turns. The permission selector controls actual capabilities independently of prompt wording.
3. Send instructions. Expand a tool row for the arguments and result. Clicking a file revision opens its recorded diff. The workspace panel shows the current repository, including changes made outside xInfer.
4. While the agent works, send **Steer** to redirect it. Steering interrupts generation, supersedes outstanding approval and skips remaining calls in that batch. A tool already executing may finish. Stop cancels the turn. Neither operation rolls back changes. Inspect the working tree after interruption.
5. Verify the tool results and tests. A model may claim completion without performing an edit. The footer counts successful tools and recorded file revisions. Commands can also change files directly.
6. Use the sidebar to review staged and unstaged changes, stage or unstage a file, commit the index, inspect recent commits, create a branch or switch local branches. Commit includes everything already staged. Branch changes require a clean tree. Git operations apply to the entire repository within the executor root. Linked worktrees and bare repositories are unsupported. The built-in Git commands disable hooks and commit signing.

| Mode | File tools | Local shell |
| --- | --- | --- |
| Read only | List, read, search, inspect Git | Unavailable |
| Ask to write | Approve every change | Approve each command |
| Smart, default | Approve first change per path in a turn. Steering clears approvals. | Approve each command |
| Full access | Automatic | Automatic |

Shell commands use `sh -c` and have the operating system permissions of xInfer, including access outside the project. The file tool path checks do not sandbox shell commands. Review generated code before approving tests. Do not expose secrets, private keys or untrusted repositories to this service. Git project and global configuration, including filters, must be trusted.

File tools accept relative UTF-8 paths and text files up to 1 MiB. They reject parent traversal, symlinks and Git metadata paths. Large outputs and diffs are truncated. Commands have a 60-second timeout. Approvals expire after 15 minutes. Each turn allows 48 inference steps with up to 16 calls per batch and 4,096 generated tokens per step. One turn runs per session with up to 16 active sessions. Local tools serialize across sessions. The model context uses recent history, capped at 192 messages or about 1 MiB, and drops older exchanges when nearing the context limit. Saved transcripts remain available independently. Interrupted calls are never replayed automatically.

## Pair two xInfer instances

On the executor host, open **Settings**, choose a specific interface IP and port, leave writes off unless needed and enable sharing. Transfer the displayed credential privately. On the operator host add the executor using its name, the exact IP and port, and that credential. Choose it in a new session.

The credential contains a random bearer secret and the listener's certificate. The client trusts that certificate for the configured IP and disables redirects and proxies. Stop sharing to revoke access. Sharing also ends on restart. Pair again with the new credential. Removing a saved executor only forgets it on the operator host.

A paired client has access to the entire shared root. The sharing host enforces read-only or read/write file and Git operations. Remote shell commands are unavailable. Share only an isolated directory with trusted peers. Treat write access as permission to change code that you might later execute.

## Statistics and storage

The server records completed inference sequences for the active model, including calls made outside the agent. Recent logs include HTTP status and header latency, inference times, token counts, tool timing and errors. They omit request bodies. Session history contains prompts, model text, command output, file contents and diffs. Paired credentials are stored locally in the same SQLite database without application-level encryption.

The default root is the current directory. History defaults to the platform's local data directory under `xinfer/agent-<api-port>/private`. Choose `--agent-data` outside the root and use a distinct directory for each workspace. The private directory must be owner-only on Unix. Protect SQLite WAL files and backups too. Delete individual sessions from session settings. Usage aggregates persist and the activity log retains approximately 10,000 entries. Monitor disk usage.

- Traffic uses UTC hours, days, Monday-based weeks and calendar months. The current bucket is partial. The hit rate divides reused input tokens by all input tokens.
- Prefill uses uncached prompt tokens divided by request time to first token, including queue time. Decode excludes the first token. Aggregate rates are weighted by request duration. Active rates and hardware readings are live snapshots. The UI reports telemetry dropped if the bounded queue fills or storage fails.
- Global KV counts are token slots shared across all requests. Prefix cache is part of occupied capacity. Session context totals and hits come from the latest inference usage. Category sizes are tokenizer estimates adjusted for template serialization.
- Weight size sums model files on disk. CPU process ranking uses CPU usage. NVIDIA GPU ranking uses process VRAM reported by `nvidia-smi`. The hardware view covers visible host devices. Missing GPU telemetry is shown as unavailable.

## Development and testing

The Rust binary embeds the checked-in bundle. After changing `web/agent/src`, run `cd web/agent && npm ci && npm run build`, then rebuild xInfer. No Node runtime is needed to serve the site. See [the integration tests](../tests/agent/README.md) for browser, coding and parallel cache checks.
