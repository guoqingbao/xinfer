//! The same operation contract is used for model calls and the Git sidebar.
use super::*;
mod inspection;
#[cfg(unix)]
mod managed;
use cap_std::{ambient_authority, fs::Dir};
pub(super) use inspection::Inspection;
#[cfg(unix)]
pub(super) use managed::TurnProcess;
use std::{
    io::{Read, Write},
    path::Component,
    process::Stdio,
};
use tokio::io::AsyncReadExt;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    Read,
    Ask,
    Smart,
    Full,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Call {
    pub name: String,
    #[serde(default)]
    pub args: Value,
}
#[derive(Serialize, Deserialize, Default, Debug)]
pub(super) struct Outcome {
    pub output: String,
    #[serde(default)]
    pub diff: String,
    #[serde(default)]
    pub error: bool,
    #[serde(default)]
    pub repo: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
}
impl Outcome {
    pub fn text(output: String) -> Self {
        Self {
            output,
            ..Self::default()
        }
    }
    pub fn failed(e: impl std::fmt::Display) -> Self {
        Self {
            output: format!("Error: {e}"),
            error: true,
            ..Self::default()
        }
    }
}
impl Call {
    pub fn arg(&self, key: &str) -> Result<&str> {
        self.args
            .get(key)
            .and_then(Value::as_str)
            .with_context(|| format!("Missing string argument {key}"))
    }
    pub fn action(&self) -> Result<&str> {
        if self.name == "git" {
            self.arg("action")
        } else {
            Ok(&self.name)
        }
    }
    pub fn writes(&self) -> bool {
        !matches!(
            self.action(),
            Ok("read_file" | "list_files" | "search" | "status" | "diff" | "log")
        )
    }
    // Report invalid plans to the model before asking the operator for a
    // permission that cannot make them work. Never rewrite a shell command.
    pub fn preflight(&self) -> Result<()> {
        match self.name.as_str() {
            "write_file" | "edit_file" => {
                relative(self.arg("path")?).context("Use a relative path inside the current workspace. For temporary tests prefer inline scripts via run.")?;
            }
            #[cfg(unix)]
            "run" | "start_process" => {
                let cmd = self.arg("command")?;
                ensure!(!detached_launch(cmd), "Nothing started. run cleans up its process group, including nohup and &. Call start_process with just the foreground server command, no & or log redirection. Then call process_status and test via run.");
            }
            _ => {}
        }
        Ok(())
    }
    pub fn needs_approval(&self, mode: &Mode, grants: &std::collections::HashSet<String>) -> bool {
        if !self.writes()
            || *mode == Mode::Full
            || matches!(self.name.as_str(), "process_status" | "stop_process")
        {
            return false;
        }
        if *mode == Mode::Smart && matches!(self.name.as_str(), "write_file" | "edit_file") {
            return !self.arg("path").is_ok_and(|p| grants.contains(p));
        }
        true
    }
}

// Catch common attempts to leave a service behind after a shell returns.
// This is a model hint, not a shell parser or a security boundary. Preserve
// self-contained scripts that wait for, test or clean up their children.
#[cfg(unix)]
fn detached_launch(cmd: &str) -> bool {
    if cmd.contains("<<") {
        return false;
    }
    let mut lines = cmd.trim().lines().rev().map(str::trim);
    let Some(last) = lines.next() else {
        return false;
    };
    let background =
        |line: &str| line.ends_with('&') && !line.ends_with("&&") && !line.ends_with(r"\&");
    for line in std::iter::once(last).chain(lines) {
        if background(line) {
            return true;
        }
        if !line.is_empty()
            && !line.starts_with('#')
            && !line.split(';').all(|part| {
                matches!(
                    part.split_whitespace().next(),
                    None | Some("echo" | "sleep" | "tail" | "head" | "cat" | "ps" | "jobs")
                )
            })
        {
            return false;
        }
    }
    false
}

pub(super) fn tools(write: bool, commands: bool) -> Vec<Value> {
    fn spec(name: &str, description: &str, keys: &[(&str, &str)], required: &[&str]) -> Value {
        let mut props = json!({});
        for (k, d) in keys {
            props[*k] = json!({"type":"string","description":d});
        }
        json!({"type":"function","function":{"name":name,"description":description,"parameters":{
        "type":"object","properties":props,"required":required,"additionalProperties":false}}})
    }
    let path = ("path", "Relative path inside the current working directory");
    let mut list = vec![
        spec(
            "list_files",
            "List the contents of a directory. Defaults to the current directory.",
            &[path],
            &[],
        ),
        spec(
            "read_file",
            "Read a page of a UTF-8 file. For more use the exact next_offset from the previous page. Repeating a path without offset continues a partial read.",
            &[path, ("offset", "Start at this byte number")],
            &["path"],
        ),
        spec(
            "search",
            "Search a single file or directory for a literal string. Returns matching line numbers.",
            &[path, ("query", "Text to find")],
            &["query"],
        ),
        spec(
            "git",
            "Inspect the current repository. Actions: status, diff, log.",
            &[("action", "status, diff or log"), path],
            &["action"],
        ),
    ];
    if write {
        list.push(spec(
            "write_file",
            "Create or replace a text file with complete contents. Creates parent directories.",
            &[path, ("content", "Entire new file")],
            &["path", "content"],
        ));
        list.push(spec(
            "edit_file",
            "Replace one unique exact match in an existing file.",
            &[path, ("old", "Text to replace"), ("new", "Replacement")],
            &["path", "old", "new"],
        ));
        if commands {
            list.push(spec(
                "run",
                "Run a foreground shell command in the session directory. Default timeout 60 seconds. Never use & or nohup to launch a service here. The command group is cleaned up on return. Prefer built-in file and Git tools for inspection.",
                &[("command", "Shell command"), ("timeout_seconds", "1 to 600 seconds")],
                &["command"],
            ));
            #[cfg(unix)]
            list.extend([
                spec("start_process", "Launch a test server or long job that stays running across tool calls in this turn. One at a time. Use a foreground command without & or nohup. Check readiness with process_status or run before testing. Automatically stopped at turn end or after 15 minutes.", &[("command", "Foreground shell command")], &["command"]),
                spec("process_status", "Wait briefly and get the managed command's running or exit status and recent stdout and stderr. Running does not guarantee readiness.", &[("wait_seconds", "0 to 30 seconds, default 1")], &[]),
                spec("stop_process", "Stop only the process group launched by start_process in this turn.", &[], &[]),
            ]);
        }
    }
    list
}
fn relative(p: &str) -> Result<&Path> {
    let p = Path::new(p);
    ensure!(
        p.components().all(|c| match c {
            Component::CurDir => true,
            Component::Normal(v) => !v.eq_ignore_ascii_case(".git"),
            _ => false,
        }),
        "Expected a relative workspace path outside .git"
    );
    Ok(p)
}
pub(super) fn directory(root: &Path, cwd: &str) -> Result<PathBuf> {
    let p = Path::new(cwd);
    let p = if p.is_absolute() {
        p.strip_prefix(root).map_err(|_| {
            anyhow::anyhow!(
                "This folder is outside the selected workspace. Use '.' for the workspace root \
                 or enter a subfolder. For another local project, choose Add workspace in the sidebar."
            )
        })?
    } else {
        p
    };
    relative(p.to_str().context("Expected a UTF-8 path")?)?;
    let full = root
        .join(p)
        .canonicalize()
        .context("Working directory does not exist")?;
    ensure!(
        full.starts_with(root) && full.is_dir(),
        "Invalid workspace directory"
    );
    relative(full.strip_prefix(root)?.to_str().context("Invalid path")?)?;
    Ok(full)
}
pub(super) fn clip(mut s: String, size: usize) -> String {
    if s.len() > size {
        let mut end = size;
        while !s.is_char_boundary(end) {
            end -= 1
        }
        s.truncate(end);
        s.push_str("\n… [truncated]");
    }
    s
}
fn checked(dir: &Dir, path: &Path) -> Result<()> {
    let mut prefix = PathBuf::new();
    for part in path.components() {
        prefix.push(part);
        match dir.symlink_metadata(&prefix) {
            Ok(m) => ensure!(!m.is_symlink(), "Symlinks are not supported"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}
fn read(dir: &Dir, path: &Path) -> Result<String> {
    let m = dir.symlink_metadata(path)?;
    ensure!(
        m.is_file() && m.len() <= 1024 * 1024,
        "Expected a regular text file up to 1 MiB"
    );
    let mut text = String::new();
    dir.open(path)?
        .take(1024 * 1024 + 1)
        .read_to_string(&mut text)?;
    ensure!(text.len() <= 1024 * 1024, "File too large");
    Ok(text)
}
fn search_lines(output: &mut String, file: &Path, text: &str, query: &str) {
    for (idx, line) in text.lines().enumerate() {
        if line.contains(query) {
            output.push_str(&format!(
                "{}:{}: {}\n",
                file.display(),
                idx + 1,
                clip(line.into(), 240)
            ));
        }
        if output.len() > 16000 {
            break;
        }
    }
}
fn files(cwd: &Path, call: &Call) -> Result<Outcome> {
    let dir = Dir::open_ambient_dir(cwd, ambient_authority())?;
    let path = relative(if matches!(call.name.as_str(), "list_files" | "search") {
        call.arg("path").unwrap_or(".")
    } else {
        call.arg("path")?
    })?;
    checked(&dir, path)?;
    match call.name.as_str() {
        "list_files" => {
            let mut lines = vec![];
            for e in dir.read_dir(path)?.take(501) {
                let e = e?;
                let name = e.file_name().to_string_lossy().into_owned();
                if name == ".git" || e.file_type()?.is_symlink() {
                    continue;
                }
                lines.push(if e.file_type()?.is_dir() {
                    format!("{name}/")
                } else {
                    name
                });
            }
            lines.sort();
            if lines.len() > 500 {
                lines.push("… [truncated]".into())
            }
            Ok(Outcome::text(clip(lines.join("\n"), 24000)))
        }
        "search" => {
            let query = call.arg("query")?;
            ensure!(!query.is_empty(), "Search text is empty");
            let mut output = String::new();
            let mut bytes = 0;
            let mut count = 0;
            if dir.symlink_metadata(path)?.is_file() {
                search_lines(&mut output, path, &read(&dir, path)?, query);
                return Ok(Outcome::text(output));
            }
            let mut stack = vec![path.to_path_buf()];
            while let Some(p) = stack.pop() {
                for e in dir.read_dir(&p)? {
                    count += 1;
                    if count > 3000 || bytes > 32 * 1024 * 1024 || output.len() > 16000 {
                        output.push_str("… [truncated]");
                        return Ok(Outcome::text(output));
                    }
                    let e = e?;
                    if matches!(
                        e.file_name().to_str(),
                        Some(".git" | "target" | "node_modules" | ".venv")
                    ) {
                        continue;
                    }
                    let file = p.join(e.file_name());
                    if e.file_type()?.is_dir() {
                        stack.push(file);
                        continue;
                    }
                    if !e.file_type()?.is_file() {
                        continue;
                    }
                    if let Ok(text) = read(&dir, &file) {
                        bytes += text.len();
                        search_lines(&mut output, &file, &text, query);
                    }
                }
            }
            Ok(Outcome::text(output))
        }
        "read_file" => {
            let text = read(&dir, path)?;
            let pos = call.arg("offset").unwrap_or("0").parse::<usize>()?;
            let remaining = text.get(pos..).context("Invalid UTF-8 offset")?;
            const PAGE: usize = 24000;
            if pos == 0 && remaining.len() <= PAGE {
                return Ok(Outcome::text(text));
            }
            let mut end = text.len().min(pos + PAGE);
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            // Prefer a whole source line when a newline is near the page boundary.
            if end < text.len() {
                if let Some(i) = text[pos..end].rfind('\n').filter(|i| *i >= PAGE - 1024) {
                    end = pos + i + 1;
                }
            }
            let next_offset = (end < text.len()).then_some(end);
            let hint = if let Some(next) = next_offset {
                format!("next_offset={next}. To continue, call read_file with the same path and offset=\"{next}\".")
            } else {
                "End of file. Do not request this page again.".into()
            };
            Ok(Outcome {
                output: format!(
                    "{}\n[Read bytes {pos}..{end} of {}. {hint}]",
                    &text[pos..end],
                    text.len()
                ),
                next_offset,
                ..Default::default()
            })
        }
        "write_file" | "edit_file" => {
            let exists = dir.try_exists(path)?;
            let before = if exists {
                read(&dir, path)?
            } else {
                String::new()
            };
            let after = if call.name == "edit_file" {
                let old = call.arg("old")?;
                ensure!(
                    !old.is_empty() && before.matches(old).count() == 1,
                    "Expected one exact match. Read the file again."
                );
                before.replacen(old, call.arg("new")?, 1)
            } else {
                call.arg("content")?.to_string()
            };
            ensure!(after.len() <= 1024 * 1024, "File too large");
            if exists && before == after {
                return Ok(Outcome::text(format!("Unchanged: {}", path.display())));
            }
            let parent = path.parent().context("File path required")?;
            if !parent.as_os_str().is_empty() {
                dir.create_dir_all(parent)?;
            }
            let tmp = parent.join(format!(".xinfer-{}", uuid()));
            let mut file = dir.open_with(
                &tmp,
                cap_std::fs::OpenOptions::new().write(true).create_new(true),
            )?;
            let result = (|| -> Result<()> {
                file.write_all(after.as_bytes())?;
                if exists {
                    file.set_permissions(dir.metadata(path)?.permissions())?;
                }
                file.sync_all()?;
                drop(file);
                dir.rename(&tmp, &dir, path)?;
                Ok(())
            })();
            if result.is_err() {
                let _ = dir.remove_file(&tmp);
            }
            result?;
            let diff = similar::TextDiff::configure()
                .timeout(Duration::from_millis(350))
                .diff_lines(&before, &after)
                .unified_diff()
                .context_radius(3)
                .header(if exists { "before" } else { "/dev/null" }, "after")
                .to_string();
            Ok(Outcome {
                output: format!("Wrote {} bytes to {}", after.len(), path.display()),
                diff: clip(diff, 160000),
                ..Default::default()
            })
        }
        _ => anyhow::bail!("Unknown tool"),
    }
}

// Kill descendants as well as the immediate shell on cancellation and timeout.
#[cfg(unix)]
struct ChildGroup(i32);
#[cfg(unix)]
impl Drop for ChildGroup {
    fn drop(&mut self) {
        // SAFETY: this child was started as its own process group.
        unsafe {
            libc::kill(-self.0, libc::SIGKILL);
        }
    }
}
fn seconds(call: &Call, key: &str, default: u64, max: u64) -> Result<u64> {
    let Some(value) = call.args.get(key) else {
        return Ok(default);
    };
    let n = value.as_str().context("Expected seconds")?.parse::<u64>()?;
    ensure!(n <= max, "Maximum {max} seconds");
    Ok(n)
}
fn spawn(cwd: &Path, program: &str, args: &[&str]) -> Result<tokio::process::Child> {
    let mut c = tokio::process::Command::new(program);
    c.args(args)
        .current_dir(cwd)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    c.env_clear()
        .env("LANG", "C.UTF-8")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_OPTIONAL_LOCKS", "0");
    for name in ["PATH", "HOME", "USER", "TMPDIR", "SystemRoot"] {
        if let Some(v) = std::env::var_os(name) {
            c.env(name, v);
        }
    }
    #[cfg(unix)]
    c.process_group(0);
    Ok(c.spawn()?)
}
async fn process(cwd: &Path, program: &str, args: &[&str]) -> Result<(bool, String)> {
    timed_process(cwd, program, args, 60).await
}
async fn timed_process(
    cwd: &Path,
    program: &str,
    args: &[&str],
    seconds: u64,
) -> Result<(bool, String)> {
    let mut child = spawn(cwd, program, args)?;
    #[cfg(unix)]
    let _group = ChildGroup(child.id().context("No PID")? as i32);
    async fn collect(mut pipe: impl tokio::io::AsyncRead + Unpin) -> std::io::Result<Vec<u8>> {
        let mut data = vec![];
        let mut buf = [0u8; 8192];
        loop {
            let n = pipe.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            let left = 256000usize.saturating_sub(data.len());
            data.extend_from_slice(&buf[..n.min(left)]);
        }
        Ok(data)
    }
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let (status, mut out, err) = tokio::time::timeout(Duration::from_secs(seconds), async {
        tokio::try_join!(child.wait(), collect(stdout), collect(stderr))
    })
    .await
    .with_context(|| format!("Process timed out after {seconds}s. Use timeout_seconds for longer jobs or start_process for test servers."))??;
    if !status.success() || program != "git" {
        out.extend(err);
    }
    Ok((status.success(), String::from_utf8_lossy(&out).into_owned()))
}
async fn git(cwd: &Path, args: &[&str]) -> Result<String> {
    let mut cmd = vec![
        "--no-pager",
        "--literal-pathspecs",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "color.ui=false",
        "-c",
        "commit.gpgSign=false",
        "-c",
        "diff.renames=false",
    ];
    cmd.extend_from_slice(args);
    let (ok, text) = process(cwd, "git", &cmd).await?;
    ensure!(ok, "{}", clip(text, 4096));
    Ok(text)
}
async fn repository(root: &Path, cwd: &Path, call: &Call) -> Result<Outcome> {
    let base = git(cwd, &["rev-parse", "--show-toplevel"]).await?;
    let repo = Path::new(base.trim_end()).canonicalize()?;
    ensure!(
        repo.starts_with(root),
        "Repository extends outside executor root"
    );
    let dir = repo.join(".git");
    ensure!(
        dir.symlink_metadata()?.is_dir() && dir.canonicalize()?.starts_with(&repo),
        "Only standard Git working trees are supported"
    );
    let action = call.action()?;
    let path = call.arg("path").unwrap_or("");
    if !path.is_empty() {
        relative(path)?;
    }
    let (output, diff) = match action {
        "status" => {
            let (status, branch, branches) = tokio::try_join!(
                git(
                    &repo,
                    &["status", "--porcelain=v1", "-z", "--untracked-files=all"]
                ),
                git(&repo, &["branch", "--show-current"]),
                git(
                    &repo,
                    &["for-each-ref", "--format=%(refname:short)", "refs/heads"]
                )
            )?;
            let branch = if branch.trim().is_empty() {
                "Detached HEAD"
            } else {
                branch.trim()
            };
            let files: Vec<_> = status
                .split_terminator('\0')
                .filter_map(|s| Some(json!({"status":s.get(..2)?,"path":s.get(3..)?})))
                .collect();
            let meta = json!({"branch":branch.trim(),"branches":branches.lines().collect::<Vec<_>>(),"files":files,"root":repo});
            return Ok(Outcome {
                output: clip(
                    format!("Branch {}\n{}", branch.trim(), status.replace('\0', "\n")),
                    16000,
                ),
                repo: meta,
                ..Default::default()
            });
        }
        "diff" => {
            let mut args = vec!["diff", "--no-ext-diff", "--no-textconv", "--no-color"];
            if call.args["staged"] == true {
                args.push("--cached");
            }
            args.push("--");
            if !path.is_empty() {
                args.push(path);
            }
            let mut diff = git(&repo, &args).await?;
            if diff.is_empty()
                && !path.is_empty()
                && git(&repo, &["status", "--porcelain", "--", path])
                    .await?
                    .starts_with("??")
            {
                let d = Dir::open_ambient_dir(&repo, ambient_authority())?;
                checked(&d, Path::new(path))?;
                let new = read(&d, Path::new(path))?;
                diff = similar::TextDiff::from_lines("", &new)
                    .unified_diff()
                    .header("/dev/null", path)
                    .to_string();
            }
            (clip(diff.clone(), 18000), clip(diff, 180000))
        }
        "log" => (
            git(&repo, &["log", "-25", "--oneline", "--decorate"]).await?,
            String::new(),
        ),
        "switch" | "branch" => {
            let branch = call.arg("branch")?;
            ensure!(
                !branch.starts_with('-') && !branch.contains("@{") && branch.len() <= 200,
                "Invalid branch name"
            );
            git(&repo, &["check-ref-format", "--branch", branch]).await?;
            ensure!(
                git(&repo, &["status", "--porcelain"]).await?.is_empty(),
                "Commit or move your changes before switching branches"
            );
            if action == "switch" {
                git(&repo, &["switch", "--no-guess", branch]).await?;
            } else {
                git(&repo, &["switch", "-c", branch]).await?;
            }
            (format!("Switched to {branch}"), String::new())
        }
        "stage" | "unstage" => {
            ensure!(!path.is_empty(), "Choose a file");
            if action == "stage" {
                git(&repo, &["add", "--", path]).await?;
            } else {
                git(&repo, &["reset", "-q", "--", path]).await?;
            }
            (format!("{action} · {path}"), String::new())
        }
        "commit" => {
            let msg = call.arg("message")?;
            ensure!(
                !msg.trim().is_empty() && msg.len() < 4096,
                "Commit message required"
            );
            (git(&repo, &["commit", "-m", msg]).await?, String::new())
        }
        _ => anyhow::bail!("Unsupported Git action"),
    };
    Ok(Outcome {
        output,
        diff,
        ..Default::default()
    })
}

pub(super) async fn execute(
    root: &Path,
    cwd: &str,
    call: Call,
    write: bool,
    commands: bool,
) -> Result<Outcome> {
    ensure!(write || !call.writes(), "Executor is read-only");
    call.preflight()?;
    let path = directory(root, cwd)?;
    match call.name.as_str() {
        "git" => repository(root, &path, &call).await,
        "run" => {
            ensure!(commands, "Shell commands unavailable on this executor");
            let cmd = call.arg("command")?;
            let timeout = seconds(&call, "timeout_seconds", 60, 600)?;
            ensure!(timeout > 0, "Set timeout_seconds between 1 and 600");
            let (ok, text) = timed_process(&path, "sh", &["-c", cmd], timeout).await?;
            Ok(Outcome {
                output: clip(text, 24000),
                error: !ok,
                ..Default::default()
            })
        }
        _ => tokio::task::spawn_blocking(move || files(&path, &call)).await?,
    }
}
