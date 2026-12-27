//! File revisions for the activity timeline. Compare the two sides of a shell
//! call under the workspace gate. Never stage files or feed patches to the model.
use super::*;
use std::collections::BTreeMap;

#[derive(Debug, Serialize, Deserialize)]
pub(in crate::agent) struct Revision {
    path: String,
    kind: String,
    diff: String,
}

#[derive(PartialEq)]
enum File {
    // Clean tracked files already have an immutable preimage in Git.
    Blob(String),
    Text(String),
    Unavailable,
}

pub(super) struct Snapshot(BTreeMap<String, File>);

async fn names(dir: &Path, args: &[&str]) -> Option<String> {
    // The index lists an object ID and path for every tracked file, even
    // when only a single file changed. Keep its budget separate from tool output.
    const INVENTORY_LIMIT: usize = 8 * 1024 * 1024;
    let list = git_with_limit(dir, args, INVENTORY_LIMIT).await.ok()?;
    // The process reader truncates large outputs. Never infer deletions
    // from an incomplete inventory.
    (list.len() < INVENTORY_LIMIT && !list.contains('\u{fffd}')).then_some(list)
}

pub(super) async fn snapshot(root: &Path) -> Option<Snapshot> {
    let root = root.to_owned();
    tokio::time::timeout(Duration::from_secs(2), async move {
        let mut files = BTreeMap::new();
        let pending = if root.join(".git").exists() {
            if !root.join(".git").symlink_metadata().ok()?.is_dir() {
                return None;
            }
            let (tracked, dirty) = tokio::join!(
                names(&root, &["ls-files", "--stage", "-z"]),
                names(
                    &root,
                    &[
                        "ls-files",
                        "--modified",
                        "--others",
                        "--exclude-standard",
                        "-z"
                    ]
                )
            );
            for entry in tracked?.split_terminator('\0') {
                let (metadata, name) = entry.split_once('\t')?;
                if metadata.starts_with("100") {
                    let oid = metadata.split_whitespace().nth(1)?;
                    files.insert(name.to_owned(), File::Blob(oid.to_owned()));
                }
            }
            Some(dirty?)
        } else {
            None
        };
        tokio::task::spawn_blocking(move || {
            let dir = Dir::open_ambient_dir(&root, ambient_authority()).ok()?;
            let mut room = 8 * 1024 * 1024;
            let mut visit = |path: &Path| {
                let Some(name) = path.to_str() else {
                    return false;
                };
                let Ok(path) = relative(name) else {
                    return false;
                };
                match dir.symlink_metadata(path) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        files.remove(name);
                    }
                    Err(_) => return false,
                    Ok(meta) if meta.is_file() => {
                        let contents = if meta.len() <= room && checked(&dir, path).is_ok() {
                            read(&dir, path)
                                .ok()
                                .filter(|s| !s.contains('\0'))
                                .map(|s| {
                                    room = room.saturating_sub(s.len() as u64);
                                    File::Text(s)
                                })
                        } else {
                            None
                        };
                        files.insert(name.to_owned(), contents.unwrap_or(File::Unavailable));
                    }
                    _ => {
                        files.remove(name);
                    }
                }
                true
            };
            if let Some(dirty) = pending {
                if !dirty.split_terminator('\0').all(|s| visit(Path::new(s))) {
                    return None;
                }
            } else if !walk_files(&dir, Path::new("."), |p| {
                visit(p.strip_prefix(".").unwrap_or(p))
            })
            .ok()?
            {
                return None;
            }
            Some(Snapshot(files))
        })
        .await
        .ok()?
    })
    .await
    .ok()?
}

async fn text<'a>(root: &Path, file: Option<&'a File>) -> Option<std::borrow::Cow<'a, str>> {
    match file {
        None => Some("".into()),
        Some(File::Text(s)) => Some(s.as_str().into()),
        Some(File::Blob(oid)) => {
            let s = git(root, &["cat-file", "blob", oid]).await.ok()?;
            (s.len() < PROCESS_OUTPUT_LIMIT && !s.contains(['\0', '\u{fffd}'])).then(|| s.into())
        }
        Some(File::Unavailable) => None,
    }
}

pub(super) async fn changes(root: &Path, before: Snapshot, after: Snapshot) -> Vec<Revision> {
    let mut revisions = Vec::new();
    let mut room = 160_000usize;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    let paths = before
        .0
        .keys()
        .chain(after.0.keys().filter(|p| !before.0.contains_key(*p)));
    for path in paths {
        let old = before.0.get(path);
        let new = after.0.get(path);
        if old == new {
            continue;
        }
        let (kind, from, to) = match (old, new) {
            (None, _) => ("added", "/dev/null", path.as_str()),
            (_, None) => ("deleted", path.as_str(), "/dev/null"),
            _ => ("modified", path.as_str(), path.as_str()),
        };
        let preview = async {
            let a = text(root, old).await?;
            let b = text(root, new).await?;
            Some((a, b))
        };
        let diff = if room == 0 || tokio::time::Instant::now() >= deadline {
            if kind == "modified" {
                continue;
            }
            String::new()
        } else if let Ok(Some((a, b))) = tokio::time::timeout_at(deadline, preview).await {
            if kind == "modified" && a == b {
                continue;
            }
            let patch = similar::TextDiff::configure()
                .timeout(Duration::from_millis(150))
                .diff_lines(a.as_ref(), b.as_ref())
                .unified_diff()
                .header(from, to)
                .to_string();
            clip(patch, room)
        } else {
            if kind == "modified" {
                continue;
            }
            String::new()
        };
        room = room.saturating_sub(diff.len());
        revisions.push(Revision {
            path: path.clone(),
            kind: kind.to_owned(),
            diff,
        });
        if revisions.len() == 100 {
            break;
        }
    }
    revisions.sort_by(|a, b| a.path.cmp(&b.path));
    revisions
}
