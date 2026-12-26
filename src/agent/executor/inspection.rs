//! Smart mode uses a small command language for read-only inspections.
//! A parsed plan can only run the operations below, never the original shell
//! string. Any unsupported syntax goes through normal approval instead.
use super::*;

pub(in crate::agent) struct Inspection {
    source: Source,
    filters: Vec<Filter>,
}

enum Source {
    Pwd,
    Git(String),
    Gpu(Vec<String>),
    List(String, Vec<String>),
    File(String),
    Find(String, Vec<String>),
}
enum Filter {
    First(usize),
    Last(usize),
    Lines,
    Grep(String, bool, bool),
}

fn count(args: &[String]) -> Option<usize> {
    let n = match args {
        [] => 10,
        [n] => n.strip_prefix('-')?.parse().ok()?,
        [opt, n] if opt == "-n" => n.parse().ok()?,
        _ => return None,
    };
    (n <= 10000).then_some(n)
}
fn filter(words: &[String]) -> Option<Filter> {
    let (cmd, args) = words.split_first()?;
    match cmd.as_str() {
        "head" => Some(Filter::First(count(args)?)),
        "tail" => Some(Filter::Last(count(args)?)),
        "wc" if args == ["-l"] => Some(Filter::Lines),
        "grep" => {
            let (text, opts) = args.split_last()?;
            if opts
                .iter()
                .any(|o| !matches!(o.as_str(), "-i" | "-v" | "-iv" | "-vi" | "-F"))
                || text.starts_with('-')
                || text.is_empty()
                || text.len() > 512
                || !opts.iter().any(|o| o == "-F")
                    && text.contains(['^', '$', '[', ']', '.', '*', '\\'])
            {
                return None;
            }
            Some(Filter::Grep(
                text.clone(),
                opts.iter().any(|o| o.contains('i')),
                opts.iter().any(|o| o.contains('v')),
            ))
        }
        _ => None,
    }
}
impl Inspection {
    pub(in crate::agent) fn parse(command: &str, cwd: &str) -> Option<Self> {
        if command.len() > 4096 || command.contains(['\n', '\r', ';', '`', '$', '\0']) {
            return None;
        }
        let command = if let Some((prefix, rest)) = command.split_once("&&") {
            let cd = shlex::split(prefix)?;
            if cd.len() != 2 || cd[0] != "cd" || (cd[1] != cwd && cd[1] != ".") {
                return None;
            }
            rest
        } else {
            command
        };
        if command.contains('&') {
            return None;
        }
        let mut parts = command.split('|');
        let first = parts.next()?.trim();
        let first = first.strip_suffix(" 2>/dev/null").unwrap_or(first);
        if first.contains(['>', '<']) {
            return None;
        }
        let words = shlex::split(first)?;
        let (cmd, args) = words.split_first()?;
        let path = |raw: &str| -> Option<String> {
            if raw.is_empty() || raw.starts_with('-') {
                return None;
            }
            let p = Path::new(raw);
            let p = if p.is_absolute() {
                p.strip_prefix(cwd).ok()?
            } else {
                p
            };
            if p.as_os_str().is_empty() {
                return Some(".".into());
            }
            Some(relative(p.to_str()?).ok()?.to_str()?.to_owned())
        };
        let mut filters = vec![];
        let source = match cmd.as_str() {
            "pwd" if args.is_empty() => Source::Pwd,
            "git" if args.len() == 1 && matches!(args[0].as_str(), "status" | "log" | "diff") => {
                Source::Git(args[0].clone())
            }
            "nvidia-smi"
                if args.is_empty()
                    || (args.len() == 2
                        && args[0].strip_prefix("--query-gpu=").is_some_and(|fields| {
                            fields.split(',').all(|f| {
                                matches!(
                                    f,
                                    "index"
                                        | "name"
                                        | "memory.total"
                                        | "memory.used"
                                        | "memory.free"
                                        | "utilization.gpu"
                                        | "temperature.gpu"
                                        | "power.draw"
                                )
                            })
                        })
                        && matches!(
                            args[1].as_str(),
                            "--format=csv"
                                | "--format=csv,noheader"
                                | "--format=csv,noheader,nounits"
                        )) =>
            {
                Source::Gpu(args.to_vec())
            }
            "ls" => {
                let mut flags = vec![];
                let mut target = None;
                for arg in args {
                    if let Some(f) = arg.strip_prefix('-') {
                        if f.is_empty() || !f.chars().all(|c| "alhA1".contains(c)) {
                            return None;
                        }
                        flags.push(arg.clone());
                    } else if target.replace(path(arg)?).is_some() {
                        return None;
                    }
                }
                Source::List(target.unwrap_or_else(|| ".".into()), flags)
            }
            "find" => {
                let (dir, conditions) = args.split_first()?;
                let mut opts = vec![];
                for pair in conditions.chunks(2) {
                    match pair {
                        [flag, v]
                            if (flag == "-type" && matches!(v.as_str(), "f" | "d"))
                                || matches!(flag.as_str(), "-name" | "-iname")
                                || (flag == "-maxdepth"
                                    && v.parse::<u8>().is_ok_and(|n| n <= 32)) =>
                        {
                            opts.extend_from_slice(pair)
                        }
                        _ => return None,
                    }
                }
                Source::Find(path(dir)?, opts)
            }
            "cat" if args.len() == 1 => Source::File(path(&args[0])?),
            "head" | "tail" | "wc" => {
                let (file, operation) = words.split_last()?;
                filters.push(filter(operation)?);
                Source::File(path(file)?)
            }
            _ => return None,
        };
        for part in parts {
            if part.contains(['>', '<']) || filters.len() >= 4 {
                return None;
            }
            filters.push(filter(&shlex::split(part)?)?);
        }
        Some(Self { source, filters })
    }

    pub(in crate::agent) async fn execute(self, root: &Path, cwd: &str) -> Result<Outcome> {
        let cwd = directory(root, cwd)?;
        let mut text = match self.source {
            Source::Pwd => cwd.display().to_string(),
            Source::Git(action) => {
                repository(
                    root,
                    &cwd,
                    &Call {
                        name: "git".into(),
                        args: json!({"action":action}),
                    },
                )
                .await?
                .output
            }
            Source::Gpu(args) => fixed_command(&cwd, "/usr/bin/nvidia-smi", args).await?,
            Source::File(path) => {
                tokio::task::spawn_blocking(move || {
                    let dir = Dir::open_ambient_dir(&cwd, ambient_authority())?;
                    checked(&dir, Path::new(&path))?;
                    read(&dir, Path::new(&path))
                })
                .await??
            }
            Source::List(path, mut args) => {
                let dir = Dir::open_ambient_dir(&cwd, ambient_authority())?;
                checked(&dir, Path::new(&path))?;
                args.extend(["--".to_owned(), path]);
                let ls = if cfg!(target_os = "macos") {
                    "/bin/ls"
                } else {
                    "/usr/bin/ls"
                };
                fixed_command(&cwd, ls, args).await?
            }
            Source::Find(path, opts) => {
                let dir = Dir::open_ambient_dir(&cwd, ambient_authority())?;
                checked(&dir, Path::new(&path))?;
                let mut args = vec![
                    format!("./{path}"),
                    "-name".into(),
                    ".git".into(),
                    "-prune".into(),
                    "-o".into(),
                ];
                args.extend(opts);
                args.push("-print".into());
                fixed_command(&cwd, "/usr/bin/find", args).await?
            }
        };
        for filter in self.filters {
            text = match filter {
                Filter::First(n) => text.split_inclusive('\n').take(n).collect::<String>(),
                Filter::Last(n) => text
                    .split_inclusive('\n')
                    .skip(text.lines().count().saturating_sub(n))
                    .collect::<String>(),
                Filter::Lines => text.matches('\n').count().to_string(),
                Filter::Grep(pattern, ignore_case, invert) => {
                    let re = regex::RegexBuilder::new(&regex::escape(&pattern))
                        .case_insensitive(ignore_case)
                        .build()?;
                    text.split_inclusive('\n')
                        .filter(|line| re.is_match(line) != invert)
                        .collect::<String>()
                }
            };
        }
        Ok(Outcome::text(clip(text, 24000)))
    }
}

async fn fixed_command(cwd: &Path, bin: &str, args: Vec<String>) -> Result<String> {
    let args = args.iter().map(String::as_str).collect::<Vec<_>>();
    let (ok, out) = process(cwd, bin, &args).await?;
    ensure!(ok, "{}", clip(out, 4096));
    Ok(out)
}
