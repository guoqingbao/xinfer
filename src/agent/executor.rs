//! The same operation contract is used for model calls and the Git sidebar.
use super::*;
mod inspection;
#[cfg(unix)]
mod managed;
mod revisions;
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub revisions: Vec<revisions::Revision>,
    #[serde(default)]
    pub error: bool,
    // A client shell can exit zero after a server error. This local signal
    // guides the next step without changing the command's reported status.
    #[serde(skip)]
    pub service_diagnostic: bool,
    #[serde(default)]
    pub repo: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_line: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<web::Source>,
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
    pub fn file_read(&self) -> bool {
        matches!(
            self.name.as_str(),
            "read_file" | "list_files" | "search" | "glob"
        )
    }

    // Normalize before duplicate detection, parallel reads and Smart grants so
    // all three see the same path the confined executor will actually use.
    pub fn normalize_local(mut self, session: &Session) -> Self {
        if let Ok(Some((key, path))) = self.local_path(session) {
            if let Ok(relative) = path.strip_prefix(session.workspace.join(&session.cwd)) {
                self.args[key] = if relative.as_os_str().is_empty() {
                    json!(".")
                } else {
                    json!(relative)
                };
            }
        }
        self
    }

    pub fn plan(&self, session: &Session) -> Result<Option<LocalTarget<'_>>> {
        if let Some((key, path)) = self.local_path(session)? {
            if key == "workdir" {
                self.preflight()?;
            }
            return Ok(Some(LocalTarget { path, call: self }));
        }
        self.preflight()?;
        Ok(None)
    }

    // Paired executors and read-only sessions retain the confined path policy.
    fn local_path(&self, session: &Session) -> Result<Option<(&'static str, PathBuf)>> {
        if session.executor != "local" || session.mode == Mode::Read {
            return Ok(None);
        }
        let key = match self.name.as_str() {
            "run" => "workdir",
            "write_file" | "edit_file" => "path",
            _ if self.file_read() => "path",
            _ => return Ok(None),
        };
        let Some(raw) = self.args[key].as_str().filter(|p| relative(p).is_err()) else {
            return Ok(None);
        };
        let absolute = session.workspace.join(&session.cwd).join(raw);
        let mut path = PathBuf::new();
        for part in absolute.components() {
            match part {
                Component::CurDir => (),
                Component::ParentDir => {
                    path.pop();
                }
                Component::Normal(name) if name.eq_ignore_ascii_case(".git") => {
                    anyhow::bail!("Git metadata paths are not supported")
                }
                _ => path.push(part),
            }
        }
        ensure!(path.is_absolute(), "Expected an absolute local path");
        Ok(Some((key, path)))
    }

    pub fn arg(&self, key: &str) -> Result<&str> {
        self.args
            .get(key)
            .and_then(Value::as_str)
            .with_context(|| format!("Missing string argument {key}"))
    }
    pub fn number(&self, key: &str, default: usize, min: usize, max: usize) -> Result<usize> {
        if self.args.get(key).is_none() {
            return Ok(default);
        }
        let value = &self.args[key];
        value
            .as_str()
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| value.as_u64().and_then(|n| n.try_into().ok()))
            .filter(|n| (min..=max).contains(n))
            .with_context(|| format!("{key} must be an integer from {min} to {max}"))
    }
    pub fn action(&self) -> Result<&str> {
        if self.name == "git" {
            self.arg("action")
        } else {
            Ok(&self.name)
        }
    }
    // Reads see the live working tree, including while another session builds.
    // Serialize mutations and arbitrary shell commands across their before/after
    // snapshots so each command reports only its own revisions.
    pub(super) async fn workspace_guard<'a>(
        &self,
        gate: &'a AsyncMutex<()>,
    ) -> Option<tokio::sync::MutexGuard<'a, ()>> {
        if self.writes() {
            Some(gate.lock().await)
        } else {
            None
        }
    }

    pub fn writes(&self) -> bool {
        !matches!(
            self.action(),
            Ok("todowrite"
                | "read_file"
                | "list_files"
                | "search"
                | "glob"
                | "web_search"
                | "web_fetch"
                | "status"
                | "diff"
                | "log")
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

// Keep the displayed target bound to this specific tool invocation. A model
// cannot request the expanded scope through a field in its tool arguments.
pub(super) struct LocalTarget<'a> {
    pub path: PathBuf,
    call: &'a Call,
}

impl LocalTarget<'_> {
    pub fn needs_approval(&self, mode: &Mode) -> bool {
        // An external "Allow once" must never populate or reuse Smart grants.
        *mode != Mode::Full
    }

    pub async fn execute(
        self,
        gate: &AsyncMutex<()>,
        session: &Session,
        approved: bool,
    ) -> Result<Outcome> {
        ensure!(
            session.executor == "local"
                && session.mode != Mode::Read
                && (approved || !self.needs_approval(&session.mode)),
            "Local path requires approval"
        );
        let mut call = self.call.clone();
        let target = self.path;
        if call.name == "run" {
            call.args
                .as_object_mut()
                .context("Expected shell arguments")?
                .remove("workdir");
            return execute_local(gate, &target, ".", call, true).await;
        }
        let _guard = call.workspace_guard(gate).await;
        tokio::task::spawn_blocking(move || {
            // Walk from the volume root with directory handles. Never follow a
            // swapped parent link to a different project after approval.
            let volume = target.ancestors().last().context("Missing path root")?;
            let mut dir = Dir::open_ambient_dir(volume, ambient_authority())?;
            let mut path = target.strip_prefix(volume)?;
            while let Some(first) = path.iter().next() {
                let rest = path.strip_prefix(first)?;
                if rest.as_os_str().is_empty() || !dir.try_exists(first)? {
                    break;
                }
                ensure!(
                    !dir.symlink_metadata(first)?.is_symlink(),
                    "Symlinks are not supported"
                );
                dir = dir.open_dir(first)?;
                path = rest;
            }
            let path = if path.as_os_str().is_empty() {
                Path::new(".")
            } else {
                path
            };
            files_at(dir, path, &target, &call)
        })
        .await?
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

pub(super) fn tools(write: bool, commands: bool, web: bool) -> Vec<Value> {
    fn spec(name: &str, description: &str, keys: &[(&str, &str)], required: &[&str]) -> Value {
        let mut props = json!({});
        for (k, d) in keys {
            props[*k] = match *k {
                "start_line" => json!({"type":"integer","minimum":1,"description":d}),
                "offset" => json!({"type":"integer","minimum":0,"description":d}),
                "limit" => {
                    json!({"type":"integer","minimum":1,"maximum":match name {"read_file"=>500,"web_search"=>8,_=>100},"description":d})
                }
                "context" => json!({"type":"integer","minimum":0,"maximum":12,"description":d}),
                "mode" => json!({"type":"string","enum":["literal","regex"],"description":d}),
                _ => json!({"type":"string","description":d}),
            };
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
            "Read numbered UTF-8 lines. Request the relevant section in one call, up to 500 lines for a small file. Reuse text already in the conversation.",
            &[path, ("start_line", "First line, 1-based, default 1"), ("limit", "Number of lines, 1-500, default 120. Up to 24000 source bytes"),
                ("offset", "Legacy raw byte mode. Use only for a returned next_offset or long-line offset. Never combine with start_line")],
            &["path"],
        ),
        spec(
            "glob",
            "Find files recursively by relative path pattern. Returns paths usable by read_file.",
            &[("pattern", "Example **/*.rs or src/*/test?.py. **/ matches zero or more folders"),path,("limit","Maximum paths, 1-100, default 50")],
            &["pattern"],
        ),
        spec(
            "search",
            "Find text in a file or directory recursively. Returns path:line: text. Use context for nearby code and mode=regex for alternatives.",
            &[path, ("query", "Text or pattern to find"), ("mode", "literal (default) or regex (Rust syntax)"), ("context", "Surrounding lines per match, 0-12, default 0"), ("limit", "Maximum matches, 1-100, default 30")],
            &["query"],
        ),
        spec(
            "git",
            "Inspect the current repository. Actions: status, diff, log.",
            &[("action", "status, diff or log"), path],
            &["action"],
        ),
    ];
    if web {
        list.push(spec(
            "web_search",
            "Search the public web via Exa. Returns titles, source URLs and excerpts.",
            &[
                ("query", "Public search terms only"),
                ("limit", "Number of results, 1-8, default 4"),
            ],
            &["query"],
        ));
        list.push(spec(
            "web_fetch",
            "Read a public page via Exa. Optionally focus on passages relevant to a query.",
            &[
                ("url", "Public HTTP or HTTPS URL"),
                ("query", "Optional public terms to find in the page"),
            ],
            &["url"],
        ));
    }
    if write {
        list.push(spec(
            "write_file",
            "Create or replace a text file with complete contents. Creates parent directories.",
            &[path, ("content", "Entire new file")],
            &["path", "content"],
        ));
        list.push(spec(
            "edit_file",
            "Replace one exact match using source from a read, previous write or edit diff. Keep indentation, omit line numbers. Include unique context or start_line for repeated text.",
            &[path, ("old", "Exact original source text"), ("new", "Replacement"), ("start_line", "Optional 1-based line where old must begin")],
            &["path", "old", "new"],
        ));
        if commands {
            list.push(spec(
                "run",
                "Run a foreground command in the session directory for builds, tests or other shell tasks. Prefer read_file, search, glob and git for inspection. No background jobs.",
                &[("command", "Shell command"), ("description", "Briefly describe what this command will accomplish"), ("timeout_seconds", "1 to 600 seconds, default 60")],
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
// Cargo and other builds put the useful diagnostic at the end of a long log.
fn command_output(mut text: String) -> String {
    if text.len() > 24000 {
        let mut end = text.len() - 16000;
        while !text.is_char_boundary(end) {
            end += 1;
        }
        let tail = text.split_off(end);
        text = clip(text, 8000);
        text.push('\n');
        text.push_str(&tail);
    }
    text
}

pub(super) fn guidance(root: &Path, cwd: &str) -> Result<String> {
    let dir = Dir::open_ambient_dir(directory(root, cwd)?, ambient_authority())?;
    let path = Path::new("AGENTS.md");
    checked(&dir, path)?;
    read(&dir, path)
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
const SEARCH_TRUNCATED: &str = "… [search truncated; narrow the query or path]";

struct Search {
    pattern: regex::Regex,
    remaining: usize,
    context: usize,
    only_match: Option<(PathBuf, usize)>,
    output: String,
}

impl Search {
    fn new(call: &Call) -> Result<Self> {
        let query = call.arg("query")?;
        ensure!(
            !query.is_empty() && query.len() <= 512,
            "Use a search query of 1 to 512 bytes"
        );
        let pattern = match call.arg("mode").unwrap_or("literal") {
            "literal" => regex::escape(query),
            "regex" => query.to_owned(),
            _ => anyhow::bail!("Search mode must be literal or regex"),
        };
        Ok(Self {
            pattern: regex::RegexBuilder::new(&pattern)
                .size_limit(1024 * 1024)
                .build()?,
            remaining: call.number("limit", 30, 1, 100)?,
            context: call.number("context", 0, 0, 12)?,
            only_match: None,
            output: String::new(),
        })
    }

    // Retain up to the requested number of preceding lines. Overlapping matches share context.
    fn scan(&mut self, file: &Path, text: &str) -> bool {
        fn snippet(line: &str) -> &str {
            let mut end = line.len().min(240);
            while !line.is_char_boundary(end) {
                end -= 1;
            }
            &line[..end]
        }
        let file = file.strip_prefix(".").unwrap_or(file);
        let mut previous = std::collections::VecDeque::new();
        let mut after = 0;
        let mut offset = 0;
        for (i, raw) in text.split_inclusive('\n').enumerate() {
            let line = raw.trim_end_matches(['\r', '\n']);
            let n = i + 1;
            if let Some(hit) = self.pattern.find(line) {
                if self.remaining == 0 {
                    return false;
                }
                self.remaining -= 1;
                for (number, context) in previous.drain(..) {
                    self.output.push_str(&format!(
                        "{}-{number}- {}\n",
                        file.display(),
                        snippet(context)
                    ));
                }
                after = self.context;
                // Jump directly to a useful snippet even on minified lines.
                let mut start = if line.len() > 240 {
                    hit.start().saturating_sub(80)
                } else {
                    0
                };
                while !line.is_char_boundary(start) {
                    start -= 1;
                }
                self.only_match =
                    (self.output.is_empty() && start == 0).then(|| (file.to_owned(), n));
                let found = snippet(&line[start..]);
                let suffix = if start + found.len() < line.len() {
                    "…"
                } else {
                    ""
                };
                self.output
                    .push_str(&format!("{}:{n}: {found}{suffix}", file.display()));
                if start > 0 {
                    self.output
                        .push_str(&format!(" [offset={}]", offset + start));
                }
                self.output.push('\n');
            } else if after > 0 {
                after -= 1;
                self.output
                    .push_str(&format!("{}-{n}- {}\n", file.display(), snippet(line)));
            } else if self.context > 0 {
                if previous.len() == self.context {
                    previous.pop_front();
                }
                previous.push_back((n, line));
            }
            if self.output.len() >= 16000 {
                return false;
            }
            offset += raw.len();
        }
        true
    }

    fn finish(mut self, complete: bool) -> Outcome {
        if !complete {
            self.output.push_str(SEARCH_TRUNCATED);
        } else if self.output.is_empty() {
            self.output
                .push_str("No matches in the text files searched.");
        } else if let Some((path, line)) = self.only_match {
            if self.context == 0 {
                self.output.push_str(&format!(
                    "[Match location: path={}, start_line={line}. No surrounding context requested.]",
                    json!(path.to_string_lossy())
                ));
            }
        }
        Outcome::text(self.output)
    }
}

// Source line numbers start at one. Do not invent a line after the final LF.
fn line_start(text: &str, line: usize) -> Result<usize> {
    if line == 1 {
        return Ok(0);
    }
    let offset = text.match_indices('\n').nth(line - 2).map(|(i, _)| i + 1);
    offset.filter(|&n| n < text.len()).with_context(|| {
        format!(
            "start_line {line} exceeds the file's {} lines",
            text.lines().count()
        )
    })
}

fn read_page(text: &str, call: &Call) -> Result<Outcome> {
    let page_size = if call.args.get("offset").is_some() {
        24000
    } else {
        50 * 1024
    };
    let limit = call.number("limit", 120, 1, 2000)?;
    let raw = call.args.get("offset").is_some();
    ensure!(
        !raw || call.args.get("start_line").is_none(),
        "Choose start_line or offset, never both"
    );
    let line = call.number("start_line", 1, 1, usize::MAX)?;
    let pos = if raw {
        call.number("offset", 0, 0, text.len())?
    } else {
        line_start(text, line)?
    };
    let remaining = text
        .get(pos..)
        .context("Invalid UTF-8 boundary. Copy next_offset exactly or use start_line.")?;
    let mut end = pos;
    let mut count = 0;
    for source in remaining.split_inclusive('\n').take(limit) {
        if end + source.len() > pos + page_size {
            // Avoid splitting a source line unless that single line exceeds
            // the page. In that case a byte cursor can resume within it.
            if count == 0 {
                end = pos + page_size;
                while !text.is_char_boundary(end) {
                    end -= 1;
                }
                count = 1;
            }
            break;
        }
        end += source.len();
        count += 1;
    }
    let page = &text[pos..end];
    let more = end < text.len();
    let next_offset = (more && (raw || !page.ends_with('\n'))).then_some(end);
    let next_line = (more && next_offset.is_none()).then_some(line + count);
    let mut output = String::new();
    if raw {
        // Keep the original byte API and raw output for older clients.
        if pos == 0 && !more {
            return Ok(Outcome::text(page.to_owned()));
        }
        output.push_str(page);
        output.push_str(&format!("\n[Read bytes {pos}..{end} of {}. ", text.len()));
    } else {
        if page.is_empty() {
            return Ok(Outcome::text("[Empty file]".into()));
        }
        for (i, content) in page.split_inclusive('\n').enumerate() {
            output.push_str(&format!("{}: {content}", line + i));
        }
        if !output.ends_with('\n') {
            output.push('\n');
        }
        output.push('[');
    }
    if let Some(n) = next_line {
        output.push_str(&format!(
            "Lines {line}-{} of {}]",
            n - 1,
            text.lines().count()
        ));
    } else if let Some(n) = next_offset {
        output.push_str(&format!("next_offset={n}]"));
    } else {
        output.push_str("End of file.]");
    }
    Ok(Outcome {
        output,
        next_line,
        next_offset,
        ..Default::default()
    })
}

fn edit(before: &str, call: &Call) -> Result<String> {
    // A model typically sends LF for a CRLF file. Keep uniform CRLF files
    // uniform without changing mixed endings or any untouched bytes.
    let crlf = before.contains("\r\n") && !before.replace("\r\n", "").contains('\n');
    let source = |s: &str| {
        if crlf {
            s.replace("\r\n", "\n").replace('\n', "\r\n")
        } else {
            s.to_owned()
        }
    };
    let old = source(call.arg("old")?);
    ensure!(!old.is_empty(), "Expected nonempty old text");
    if call.args["replaceAll"] == true {
        ensure!(
            before.contains(&old),
            "Original text not found. Check the current source and indentation."
        );
        return Ok(before.replace(&old, &source(call.arg("new")?)));
    }
    let (base, section) = if call.args.get("start_line").is_some() {
        let line = call.number("start_line", 1, 1, usize::MAX)?;
        let start = line_start(before, line)?;
        let first = before[start..].split('\n').next().unwrap_or("");
        // Only consider matches starting on this line. Include enough
        // subsequent source for a multi-line exact match.
        let mut end = (start + first.len() + old.len()).min(before.len());
        while !before.is_char_boundary(end) {
            end -= 1;
        }
        (start, &before[start..end])
    } else {
        (0, before)
    };
    let at = section.find(&old).context(
        "Old text does not match. Read the current lines, preserve indentation and omit line-number prefixes.",
    )?;
    ensure!(
        section.rfind(&old) == Some(at),
        "Multiple matches. Supply start_line or include unique surrounding source."
    );
    let mut after = before.to_owned();
    after.replace_range(base + at..base + at + old.len(), &source(call.arg("new")?));
    Ok(after)
}

// Both recursive tools skip links and generated trees, even in read-only sessions.
fn walk_files(dir: &Dir, path: &Path, mut visit: impl FnMut(&Path) -> bool) -> Result<bool> {
    let mut stack = vec![path.to_path_buf()];
    let mut count = 0;
    while let Some(p) = stack.pop() {
        for e in dir.read_dir(&p)? {
            count += 1;
            if count > 3000 {
                return Ok(false);
            }
            let e = e?;
            if matches!(
                e.file_name().to_str(),
                Some(".git" | "target" | "node_modules" | ".venv")
            ) {
                continue;
            }
            let file = p.join(e.file_name());
            let kind = e.file_type()?;
            if kind.is_dir() {
                stack.push(file);
            } else if kind.is_file() && !visit(&file) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn glob_pattern(pattern: &str) -> Result<regex::Regex> {
    ensure!(
        !pattern.is_empty() && pattern.len() <= 512,
        "Use a pattern of 1 to 512 bytes"
    );
    relative(pattern)?;
    // Compile the documented subset to a bounded, non-backtracking matcher.
    let mut expr = String::from(r"\A");
    for part in pattern.trim_start_matches("./").split_inclusive('/') {
        if part == "**/" {
            expr.push_str("(?:[^/]+/)*");
        } else if part == "**" {
            expr.push_str("(?s:.*)");
        } else {
            for c in part.chars() {
                match c {
                    '*' => expr.push_str("[^/]*"),
                    '?' => expr.push_str("[^/]"),
                    _ => expr.push_str(&regex::escape(&c.to_string())),
                }
            }
        }
    }
    expr.push_str(r"\z");
    Ok(regex::Regex::new(&expr)?)
}

fn glob_files(dir: &Dir, path: &Path, display: &Path, call: &Call) -> Result<Outcome> {
    let limit = call.number("limit", 50, 1, 100)?;
    let matcher = glob_pattern(call.arg("pattern")?)?;
    let mut paths = Vec::new();
    let complete = walk_files(dir, path, |file| {
        if let Ok(name) = file.strip_prefix(path) {
            if matcher.is_match(
                &name
                    .to_string_lossy()
                    .replace(std::path::MAIN_SEPARATOR, "/"),
            ) {
                let found = display.join(name);
                paths.push(
                    found
                        .strip_prefix(".")
                        .unwrap_or(&found)
                        .display()
                        .to_string(),
                );
            }
        }
        true
    })?;
    paths.sort();
    let truncated = !complete || paths.len() > limit;
    paths.truncate(limit);
    if truncated {
        paths.push("… [glob truncated, narrow the pattern or path]".into());
    } else if paths.is_empty() {
        paths.push("No matching files.".into());
    }
    Ok(Outcome::text(clip(paths.join("\n"), 24000)))
}

fn files(cwd: &Path, call: &Call) -> Result<Outcome> {
    let path = relative(
        if matches!(call.name.as_str(), "list_files" | "search" | "glob") {
            call.arg("path").unwrap_or(".")
        } else {
            call.arg("path")?
        },
    )?;
    files_at(
        Dir::open_ambient_dir(cwd, ambient_authority())?,
        path,
        path,
        call,
    )
}

fn files_at(dir: Dir, path: &Path, display: &Path, call: &Call) -> Result<Outcome> {
    checked(&dir, path)?;
    match call.name.as_str() {
        "list_files" | "read_file"
            if call.name == "list_files" || dir.symlink_metadata(path)?.is_dir() =>
        {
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
        "glob" => glob_files(&dir, path, display, call),
        "search" => {
            let mut search = Search::new(call)?;
            let include = call.args["include"]
                .as_str()
                .map(glob_pattern)
                .transpose()?;
            let matches = |file: &Path| {
                include.as_ref().is_none_or(|pattern| {
                    pattern.is_match(&file.strip_prefix(path).unwrap_or(file).to_string_lossy())
                        || file
                            .file_name()
                            .is_some_and(|name| pattern.is_match(&name.to_string_lossy()))
                })
            };
            if dir.symlink_metadata(path)?.is_file() {
                let complete = !matches(path) || search.scan(display, &read(&dir, path)?);
                return Ok(search.finish(complete));
            }
            let mut bytes = 0;
            let complete = walk_files(&dir, path, |file| {
                if !matches(file) {
                    return true;
                }
                if let Ok(text) = read(&dir, file) {
                    bytes += text.len();
                    let found = display.join(file.strip_prefix(path).unwrap_or(file));
                    return bytes <= 32 * 1024 * 1024 && search.scan(&found, &text);
                }
                true
            })?;
            Ok(search.finish(complete))
        }
        "read_file" => read_page(&read(&dir, path)?, call),
        "write_file" | "edit_file" => {
            let exists = dir.try_exists(path)?;
            let before = if exists {
                read(&dir, path)?
            } else {
                String::new()
            };
            let after = if call.name == "edit_file" {
                edit(&before, call)?
            } else {
                call.arg("content")?.to_string()
            };
            ensure!(after.len() <= 1024 * 1024, "File too large");
            if exists && before == after {
                return Ok(Outcome::text(format!("Unchanged: {}", display.display())));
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
                if call.name == "edit_file" {
                    ensure!(
                        read(&dir, path)? == before,
                        "File changed during the edit. Read it again."
                    );
                }
                dir.rename(&tmp, &dir, path)?;
                Ok(())
            })();
            if result.is_err() {
                let _ = dir.remove_file(&tmp);
            }
            result?;
            let mut diff = similar::TextDiff::configure()
                .timeout(Duration::from_millis(350))
                .diff_lines(&before, &after)
                .unified_diff()
                .context_radius(3)
                .header(if exists { "before" } else { "/dev/null" }, "after")
                .to_string();
            if !exists && diff.is_empty() {
                diff = format!("--- /dev/null\n+++ {}\n", display.display());
            }
            let mut output = format!("Wrote {} bytes to {}", after.len(), display.display());
            if call.name == "edit_file" && !diff.is_empty() {
                output.push('\n');
                output.push_str(&clip(diff.clone(), 2000));
            }
            Ok(Outcome {
                output,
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
    // Keep the agent's device isolation and build toolchain, not arbitrary
    // server credentials. Managed processes share this exact environment.
    for name in [
        "PATH",
        "HOME",
        "USER",
        "TMPDIR",
        "SystemRoot",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_COMPUTE_CAP",
        "CARGO_BUILD_JOBS",
        "RAYON_NUM_THREADS",
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
    ] {
        if let Some(v) = std::env::var_os(name) {
            c.env(name, v);
        }
    }
    #[cfg(unix)]
    c.process_group(0);
    Ok(c.spawn()?)
}
const PROCESS_OUTPUT_LIMIT: usize = 256_000;

async fn process(cwd: &Path, program: &str, args: &[&str]) -> Result<(bool, String)> {
    timed_process(cwd, program, args, 60, PROCESS_OUTPUT_LIMIT).await
}
async fn timed_process(
    cwd: &Path,
    program: &str,
    args: &[&str],
    seconds: u64,
    stdout_limit: usize,
) -> Result<(bool, String)> {
    let mut child = spawn(cwd, program, args)?;
    #[cfg(unix)]
    let _group = ChildGroup(child.id().context("No PID")? as i32);
    async fn collect(
        mut pipe: impl tokio::io::AsyncRead + Unpin,
        limit: usize,
    ) -> std::io::Result<Vec<u8>> {
        let mut data = vec![];
        let mut tail = std::collections::VecDeque::<u8>::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = pipe.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            let left = limit.saturating_sub(data.len());
            data.extend_from_slice(&buf[..n.min(left)]);
            if n > left {
                tail.extend(&buf[left..n]);
                tail.drain(..tail.len().saturating_sub(16384));
            }
        }
        if !tail.is_empty() {
            data.extend_from_slice(b"\n[output truncated]\n");
            data.extend(tail);
        }
        Ok(data)
    }
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let (status, mut out, err) = tokio::time::timeout(Duration::from_secs(seconds), async {
        tokio::try_join!(child.wait(), collect(stdout, stdout_limit), collect(stderr, PROCESS_OUTPUT_LIMIT))
    })
    .await
    .with_context(|| format!("Process timed out after {seconds}s. Use timeout_seconds for longer jobs or start_process for test servers."))??;
    if !status.success() || program != "git" {
        out.extend(err);
    }
    Ok((status.success(), String::from_utf8_lossy(&out).into_owned()))
}
async fn git(cwd: &Path, args: &[&str]) -> Result<String> {
    git_with_limit(cwd, args, PROCESS_OUTPUT_LIMIT).await
}
async fn git_with_limit(cwd: &Path, args: &[&str], limit: usize) -> Result<String> {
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
    let (ok, text) = timed_process(cwd, "git", &cmd, 60, limit).await?;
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

pub(super) async fn execute_local(
    gate: &AsyncMutex<()>,
    root: &Path,
    cwd: &str,
    call: Call,
    write: bool,
) -> Result<Outcome> {
    let _guard = call.workspace_guard(gate).await;
    execute(root, cwd, call, write, true).await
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
            let dir = match call.args["workdir"].as_str() {
                Some(wd) => directory(&path, wd)?,
                None => path.clone(),
            };
            let shell = if cfg!(unix) && Path::new("/bin/bash").is_file() {
                "/bin/bash"
            } else {
                "sh"
            };
            let workspace = dir
                .ancestors()
                .take_while(|p| p.starts_with(root))
                .find(|p| p.join(".git").exists())
                .unwrap_or(&path);
            let before = revisions::snapshot(workspace).await;
            let result =
                timed_process(&dir, shell, &["-c", cmd], timeout, PROCESS_OUTPUT_LIMIT).await;
            let mut out = match result {
                Ok((ok, text)) => Outcome {
                    output: command_output(text),
                    error: !ok,
                    ..Default::default()
                },
                Err(err) => Outcome::failed(err),
            };
            if let Some(before) = before {
                if let Some(after) = revisions::snapshot(workspace).await {
                    out.revisions = revisions::changes(workspace, before, after).await;
                }
            }
            Ok(out)
        }
        _ => tokio::task::spawn_blocking(move || files(&path, &call)).await?,
    }
}
