//! Resolve one GGUF family before any weight transfer. Local directories,
//! snapshots and Hub listings all use the same repository-relative names.
use super::{hub_api, Downloader, ModelPaths};
use anyhow::{bail, ensure, Context, Result};
use indicatif::DecimalBytes;
use inquire::ui::{Attributes, Color, RenderConfig};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{self, IsTerminal, Write},
    path::{Component, Path, PathBuf},
    sync::LazyLock,
};

pub(crate) static SHARD: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$").unwrap());

// Early V4.1 packs counted the separate Engram table as the sixth shard.
pub(crate) fn legacy_engram(prefix: &str, total: usize) -> bool {
    total == 6 && prefix.to_ascii_lowercase().contains("deepseek-v4.1")
}

pub(crate) fn family_name(path: &str) -> &str {
    SHARD
        .captures(path)
        .map_or(path, |c| c.get(1).unwrap().as_str())
}

pub(crate) fn menu_style() -> RenderConfig<'static> {
    let mut style = RenderConfig::default();
    if env::var_os("NO_COLOR").is_none() {
        style.prompt = style
            .prompt
            .with_fg(Color::LightYellow)
            .with_attr(Attributes::BOLD);
    }
    style
}

fn progress_percent(saved: u64, total: u64) -> String {
    if saved == 0 {
        return "0%".into();
    }
    if saved >= total {
        return "100%".into();
    }
    let percent = saved as f64 / total as f64 * 100.;
    if percent < 0.1 {
        "<0.1%".into()
    } else {
        format!("{:.1}%", percent.min(99.9))
    }
}

// A quantization alone can be ambiguous when a repo contains multiple models.
fn model_labels(names: &[String]) -> Vec<&str> {
    static QUANT: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)^(?:[IT]?Q[0-9][A-Z0-9_]*|BF16|F16|F32|MXFP4)$").unwrap()
    });
    let families: Vec<_> = names.iter().map(|n| family_name(n)).collect();
    let mut seen = BTreeSet::new();
    let mut labels = Vec::new();
    for &family in &families {
        let file = basename(family);
        let stem = file.strip_suffix(".gguf").unwrap_or(file);
        let suffix = stem.rsplit('-').next().unwrap();
        let label = if QUANT.is_match(suffix) {
            suffix
        } else {
            family
        };
        if !seen.insert(label.to_ascii_lowercase()) {
            return families;
        }
        labels.push(label);
    }
    labels
}

// The default hf-hub RepoInfo drops the per-file sizes returned by blobs=true.
#[derive(serde::Serialize, serde::Deserialize)]
struct HubListing {
    sha: String,
    siblings: Vec<HubFile>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct HubFile {
    rfilename: String,
    size: Option<u64>,
    #[serde(rename = "blobId")]
    blob_id: Option<String>,
    lfs: Option<LfsBlob>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct LfsBlob {
    sha256: String,
}

fn save_json(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    fs::write(&tmp, serde_json::to_vec(value)?)?;
    fs::rename(tmp, path)?;
    Ok(())
}

impl HubListing {
    // Cache names, sizes and blob identifiers, never credentials or signed URLs.
    fn load(repo: &Path, current: Option<&Path>) -> Option<Self> {
        let data = fs::read(repo.join("xinfer-gguf-catalog.json")).ok()?;
        let info: Self = serde_json::from_slice(&data).ok()?;
        (valid_commit(&info.sha) && current.is_none_or(|root| root.ends_with(&info.sha)))
            .then_some(info)
    }

    fn catalog(&self, repo: &Path, external_engram: Option<&str>) -> Result<Catalog> {
        ensure!(valid_commit(&self.sha), "Invalid snapshot ID");
        let sizes = self
            .siblings
            .iter()
            .map(|f| (f.rfilename.clone(), f.size))
            .collect();
        let mut cat = Catalog::from_listing(sizes, external_engram)?;
        let root = repo.join("snapshots").join(&self.sha);
        for f in &self.siblings {
            if root.join(&f.rfilename).is_file() {
                cat.downloaded.insert(f.rfilename.clone());
                continue;
            }
            // hf-hub names resumable blobs after the linked ETag (LFS SHA-256)
            // or the ordinary Git blob ID for small files.
            let id = f.lfs.as_ref().map(|l| &l.sha256).or(f.blob_id.as_ref());
            if let Some(id) = id.filter(|id| valid_commit(id)) {
                let blob = repo.join("blobs").join(id);
                if let Ok(m) = blob.with_extension("part").metadata() {
                    cat.partial.insert(f.rfilename.clone(), m.len());
                }
            }
        }
        if let Some(pending) = Pending::load(repo).filter(|p| p.commit == self.sha) {
            cat.preferred = pending.files;
        }
        Ok(cat)
    }
}

type FileSizes = BTreeMap<String, Option<u64>>;

#[derive(Default)]
struct Catalog {
    sizes: FileSizes,
    downloaded: BTreeSet<String>,
    partial: BTreeMap<String, u64>,
    preferred: BTreeSet<String>,
    // The first shard is the lookup key for a complete family.
    models: BTreeMap<String, Vec<String>>,
    incomplete: Vec<String>,
    engram: Vec<String>,
    // Some publishers share a selectable second shard across quantizations.
    tables: BTreeMap<String, Vec<String>>,
    draft: Vec<String>,
    vision: Vec<String>,
    files: BTreeSet<String>,
}

fn basename(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

pub(crate) fn matching_table(backbone: &str, table: &str) -> bool {
    let name = basename(table).to_ascii_lowercase();
    let Some((stem, _)) = name.split_once("-ngram-") else {
        return false;
    };
    !stem.is_empty()
        && basename(backbone)
            .to_ascii_lowercase()
            .strip_prefix(stem)
            .is_some_and(|tail| tail.is_empty() || tail.starts_with('-'))
}

fn cache_dir() -> PathBuf {
    env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| hf_hub::Cache::from_env().path().clone())
}
fn repo_dir(id: &str) -> PathBuf {
    cache_dir().join(format!("models--{}", id.replace('/', "--")))
}

pub(super) fn snapshot(id: &str, revision: &str) -> Option<PathBuf> {
    let dir = repo_dir(id);
    let commit = fs::read_to_string(dir.join("refs").join(revision)).ok()?;
    let commit = commit.trim();
    if commit.is_empty() || commit.contains(['/', '\\']) || matches!(commit, "." | "..") {
        return None;
    }
    let path = dir.join("snapshots").join(commit);
    path.is_dir().then_some(path)
}

pub(super) fn offline() -> bool {
    env::var("HF_HUB_OFFLINE")
        .is_ok_and(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

fn scan(root: &Path, recurse: bool) -> Result<FileSizes> {
    let mut files = FileSizes::new();
    let mut dirs = vec![root.to_owned()];
    while let Some(dir) = dirs.pop() {
        for item in fs::read_dir(dir)? {
            let entry = item?;
            let p = entry.path();
            let name = entry.file_name();
            if name.as_encoded_bytes().starts_with(b".") {
                continue;
            }
            if (recurse || name == "ngram") && entry.file_type()?.is_dir() {
                dirs.push(p);
            } else if Downloader::has_gguf_extension(&p) || name == "chat_template.jinja" {
                if let Some(meta) = p.metadata().ok().filter(|m| m.is_file()) {
                    files.insert(
                        p.strip_prefix(root)?.to_string_lossy().replace('\\', "/"),
                        Some(meta.len()),
                    );
                }
            }
        }
    }
    Ok(files)
}

impl Catalog {
    fn from_listing(sizes: FileSizes, external_engram: Option<&str>) -> Result<Self> {
        let mut cat = Self::new(sizes.keys().cloned().collect(), external_engram)?;
        cat.sizes = sizes;
        Ok(cat)
    }

    fn bytes(&self, name: &str) -> Option<u64> {
        let size = |file: &str| self.sizes.get(file).copied().flatten();
        // An unknown shard size must never produce a misleading partial total.
        match self.models.get(name) {
            Some(parts) => parts
                .iter()
                .try_fold(0u64, |total, part| total.checked_add(size(part)?)),
            None => size(name),
        }
    }

    fn size_label(&self, name: &str) -> String {
        self.bytes(name)
            .map(|n| format!(" ({:.2} GB)", n as f64 / 1_000_000_000.0))
            .unwrap_or_default()
    }

    fn file_progress(&self, name: &str) -> String {
        // The first shard's menu entry represents the entire model. Here we
        // need the individual file size, including for that first shard.
        let saved = self.partial.get(name).copied().unwrap_or(0);
        match self.sizes.get(name).copied().flatten().filter(|n| *n > 0) {
            Some(total) => format!(
                "{:>5}  {} / {}",
                progress_percent(saved, total),
                DecimalBytes(saved),
                DecimalBytes(total)
            ),
            None => format!("{} saved / size unknown", DecimalBytes(saved)),
        }
    }

    fn status(&self, name: &str) -> String {
        let model = self.models.get(name);
        let files: Vec<&str> = match model {
            Some(shards) => shards.iter().map(String::as_str).collect(),
            None => vec![name],
        };
        let complete = files
            .iter()
            .filter(|p| self.downloaded.contains(**p))
            .count();
        if complete == files.len() {
            return if self.tables.get(name).is_some_and(|tables| {
                !tables.is_empty() && !tables.iter().any(|path| self.downloaded.contains(path))
            }) {
                "Backbone ready · Select table"
            } else if model.is_some() {
                "Ready · Run"
            } else {
                "Ready · Use"
            }
            .into();
        }
        if complete == 0 && !files.iter().any(|p| self.partial.contains_key(*p)) {
            return "Download".into();
        }
        let progress = if let Some(total) = self.bytes(name).filter(|n| *n != 0) {
            let saved: u64 = files
                .iter()
                .map(|&p| {
                    let size = self.sizes[p].unwrap();
                    if self.downloaded.contains(p) {
                        size
                    } else {
                        self.partial.get(p).copied().unwrap_or(0).min(size)
                    }
                })
                .sum();
            progress_percent(saved, total)
        } else {
            format!("{complete}/{} files", files.len())
        };
        format!("Partial · {progress} · Resume")
    }

    fn new(files: BTreeSet<String>, external_engram: Option<&str>) -> Result<Self> {
        let mut cat = Self::default();
        let mut tables = Vec::new();
        let mut families = BTreeMap::<(&str, usize), Vec<String>>::new();
        for path in &files {
            ensure!(
                Path::new(path)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
                    && !path.contains('\\'),
                "Invalid repository path {path:?}"
            );
            let name = basename(path).to_ascii_lowercase();
            if !name.ends_with(".gguf") {
                continue;
            }
            if name.starts_with("mmproj") {
                cat.vision.push(path.clone());
            } else if name.contains("-ngram-") {
                tables.push(path.clone());
            } else if name.contains("engram") || name.starts_with("ngram") {
                cat.engram.push(path.clone());
            } else if name.starts_with("dspark")
                || name.starts_with("dflash")
                || name.starts_with("mtp-")
            {
                cat.draft.push(path.clone());
            } else if let Some(c) = SHARD.captures(path) {
                families
                    .entry((c.get(1).unwrap().as_str(), c[3].parse()?))
                    .or_default()
                    .push(path.clone());
            } else {
                cat.models.insert(path.clone(), vec![path.clone()]);
            }
        }
        for ((prefix, total), parts) in families {
            let legacy = legacy_engram(prefix, total)
                && parts.len() == 5
                && (external_engram.is_some() || !cat.engram.is_empty());
            let ordered = parts
                .iter()
                .enumerate()
                .all(|(i, s)| *s == format!("{prefix}-{:05}-of-{total:05}.gguf", i + 1));
            // Only pair an unnumbered table with a matching model stem.
            // A normal numbered second shard always takes precedence.
            if ordered && total == 2 && parts.len() == 1 {
                let matches = |path: &str| matching_table(prefix, path);
                let options: Vec<_> = tables.iter().filter(|s| matches(s)).cloned().collect();
                if !options.is_empty() || external_engram.is_some_and(matches) {
                    cat.tables.insert(parts[0].clone(), options);
                }
            }
            if ordered && (parts.len() == total || legacy || cat.tables.contains_key(&parts[0])) {
                cat.models.insert(parts[0].clone(), parts);
            } else {
                cat.incomplete
                    .push(format!("{prefix} ({}/{total} shards)", parts.len()));
            }
        }
        cat.files = files;
        Ok(cat)
    }

    fn candidates(&self, selector: Option<&str>) -> Vec<String> {
        let Some(sel) = selector.map(|s| s.trim_end_matches('/')) else {
            return self.models.keys().cloned().collect();
        };
        let mut matches = self
            .models
            .iter()
            .filter(|(k, parts)| {
                parts.iter().any(|p| p == sel) || k.starts_with(&format!("{sel}/"))
            })
            .map(|(k, _)| k.clone())
            .collect::<Vec<_>>();
        if matches.is_empty() {
            let suffix = format!("-{}", sel.to_ascii_lowercase());
            for (key, parts) in &self.models {
                let family = family_name(key);
                let file = basename(family).to_ascii_lowercase();
                let stem = file.strip_suffix(".gguf").unwrap_or(&file);
                if family == sel
                    || parts.iter().any(|p| basename(p) == sel)
                    || stem.eq_ignore_ascii_case(sel)
                    || stem.ends_with(&suffix)
                {
                    matches.push(key.clone());
                }
            }
        }
        matches
    }

    fn choose(
        &self,
        flag: &str,
        names: &[String],
        optional: bool,
        prompt: bool,
    ) -> Result<Option<String>> {
        if !optional && names.len() == 1 {
            return Ok(Some(names[0].clone()));
        }
        if names.is_empty() || (!prompt && optional) {
            return Ok(None);
        }
        let labels = if matches!(flag, "--f" | "--mmproj") {
            model_labels(names)
        } else {
            names.iter().map(String::as_str).collect()
        };
        let mut rows = labels
            .iter()
            .enumerate()
            .map(|(i, n)| {
                format!(
                    "{}. {n}{}  ·  {}",
                    i + 1,
                    self.size_label(&names[i]),
                    self.status(&names[i])
                )
            })
            .collect::<Vec<_>>();
        ensure!(
            prompt,
            "Multiple choices for {flag}. Specify one by name.\n  {}",
            rows.join("\n  ")
        );
        let title = match flag {
            "--f" => "Model quantization",
            "--ngram" if names[0].to_ascii_lowercase().contains("-ngram-") => "N-gram table",
            "--ngram" => "Engram",
            "--draft-model" => "Draft model",
            "--mmproj" if !self.engram.is_empty() => "Vision projector (download only)",
            "--mmproj" => "Vision projector",
            _ => "Model file",
        };
        if optional {
            rows.insert(0, "0. Skip".into());
        }
        if io::stderr().is_terminal() && !env::var("TERM").is_ok_and(|s| s == "dumb") {
            let initial = names
                .iter()
                .position(|n| self.preferred.contains(n))
                .map(|i| i + usize::from(optional))
                .unwrap_or(0);
            let selected = inquire::Select::new(title, rows)
                .with_render_config(menu_style())
                .with_starting_cursor(initial)
                .with_help_message("↑/↓ to move · Enter to select · Type to filter")
                .with_scorer(&|input, option, text, index| {
                    if let Ok(n) = input.parse::<usize>() {
                        return (index + usize::from(!optional) == n).then_some(1);
                    }
                    inquire::Select::<String>::DEFAULT_SCORER(input, option, text, index)
                })
                .raw_prompt()?;
            return Ok(selected
                .index
                .checked_sub(usize::from(optional))
                .map(|i| names[i].clone()));
        }
        eprintln!("{title}\n  {}", rows.join("\n  "));
        loop {
            eprint!("> ");
            io::stderr().flush()?;
            let mut answer = String::new();
            ensure!(
                io::stdin().read_line(&mut answer)? > 0,
                "Selection cancelled"
            );
            let input = answer.trim();
            if optional && matches!(input, "" | "0") {
                return Ok(None);
            }
            if let Ok(n) = input.parse::<usize>() {
                if let Some(s) = n.checked_sub(1).and_then(|i| names.get(i)) {
                    return Ok(Some(s.clone()));
                }
            }
            if let Some(s) = names.iter().find(|s| s.as_str() == input) {
                return Ok(Some(s.clone()));
            }
            if let Some(i) = labels.iter().position(|label| *label == input) {
                return Ok(Some(names[i].clone()));
            }
            eprintln!("Choose a number from the list.");
        }
    }
}

fn auxiliary(flag: &str, name: &str, options: &[String]) -> Result<String> {
    if options.iter().any(|s| s == name) {
        return Ok(name.to_owned());
    }
    ensure!(!name.is_empty(), "Missing value for {flag}");
    let local = Path::new(name);
    if (local.is_file() && Downloader::has_gguf_extension(local))
        || (flag != "--mmproj" && local.is_dir())
    {
        return Ok(std::path::absolute(local)?.to_string_lossy().into_owned());
    }
    let mut found = options.iter().filter(|p| basename(p) == name);
    if let (Some(s), None) = (found.next(), found.next()) {
        return Ok(s.clone());
    }
    bail!(
        "Missing or ambiguous {flag} {name:?}. Available files: {}",
        options.join(", ")
    )
}

// hf-hub keeps partial bytes in blobs/<etag>.part, but only creates the
// snapshot link after a file completes. Preserve the selection even if the
// first shard is interrupted before refs/main exists. Never store credentials.
#[derive(serde::Serialize, serde::Deserialize)]
struct Pending {
    commit: String,
    files: BTreeSet<String>,
}

fn valid_commit(commit: &str) -> bool {
    !commit.is_empty()
        && commit
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

impl Pending {
    fn path(repo: &Path) -> PathBuf {
        repo.join("xinfer-pending-gguf.json")
    }

    fn save(&self, repo: &Path) -> Result<()> {
        save_json(&Self::path(repo), self)
    }

    fn load(repo: &Path) -> Option<Self> {
        let pending: Self = serde_json::from_slice(&fs::read(Self::path(repo)).ok()?).ok()?;
        valid_commit(&pending.commit).then_some(pending)
    }
}

fn confirm_resume(cat: &Catalog, missing: &[&str]) -> Result<()> {
    eprintln!("Incomplete GGUF download. Remaining files:");
    for name in missing {
        if Downloader::has_gguf_extension(Path::new(name)) {
            eprintln!("  {:<28}  {name}", cat.file_progress(name));
        } else {
            eprintln!("  {:28}  {name}", "");
        }
    }
    let question = "Resume download? [y/N]";
    if io::stderr().is_terminal()
        && env::var_os("NO_COLOR").is_none()
        && !env::var("TERM").is_ok_and(|s| s == "dumb")
    {
        eprint!("\x1b[1;95m{question}\x1b[0m ");
    } else {
        eprint!("{question} ");
    }
    io::stderr().flush()?;
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    ensure!(
        matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes"),
        "Download cancelled. Cached files and partial downloads were kept."
    );
    Ok(())
}

#[derive(Default, Clone)]
pub(crate) struct Request<'a> {
    pub source: &'a str,
    pub selector: Option<&'a str>,
    pub engram: Option<&'a str>,
    pub draft: Option<&'a str>,
    pub speculative: bool,
    pub vision: Option<&'a str>,
    pub refresh: bool,
    pub interactive: bool,
    pub native_loader: bool,
    pub token: Option<String>,
    pub token_path: Option<String>,
    pub revision: Option<String>,
}

pub(crate) struct Selected {
    #[cfg(unix)]
    pub selector: String,
    pub primary: PathBuf,
    pub engram: Option<PathBuf>,
    pub draft: Option<PathBuf>,
    pub paths: ModelPaths,
}

impl Request<'_> {
    fn api(&self, repo: &str, revision: &str) -> Result<hf_hub::api::sync::ApiRepo> {
        ensure!(
            !offline(),
            "HF_HUB_OFFLINE is set and {repo} is missing required files"
        );
        Ok(
            hub_api(true, self.token.clone(), self.token_path.clone())?.repo(
                hf_hub::Repo::with_revision(repo.into(), hf_hub::RepoType::Model, revision.into()),
            ),
        )
    }

    fn cached_selection(&self, cat: &Catalog) -> bool {
        let choices = cat.candidates(self.selector);
        if choices.is_empty() {
            return false;
        }
        let native = choices.iter().any(|name| self.is_v4(cat, name));
        if native && self.engram.is_none() && cat.engram.is_empty() {
            return false;
        }
        if native
            && self.speculative
            && self.draft.is_none()
            && cat.draft.is_empty()
            && !self.engram.is_some_and(|s| Path::new(s).is_dir())
        {
            return false;
        }
        self.engram.is_none_or(|n| {
            choices.iter().any(|first| {
                auxiliary("--ngram", n, cat.tables.get(first).unwrap_or(&cat.engram)).is_ok()
            })
        }) && self
            .vision
            .is_none_or(|n| n == "none" || auxiliary("--mmproj", n, &cat.vision).is_ok())
            && self.draft.is_none_or(|n| {
                (!native && !Downloader::has_gguf_extension(Path::new(n)))
                    || auxiliary("--draft-model", n, &cat.draft).is_ok()
            })
    }

    fn is_v4(&self, cat: &Catalog, first: &str) -> bool {
        if cat.tables.contains_key(first) {
            return false;
        }
        self.engram.is_some()
            || first.to_ascii_lowercase().contains("deepseek-v4.1-flash")
            || (!cat.engram.is_empty()
                && (cat.models.len() == 1
                    || first.to_ascii_lowercase().contains("deepseek")
                    || self.source.to_ascii_lowercase().contains("deepseek-v4.1")))
    }

    fn prompt(&self) -> bool {
        self.interactive && io::stdin().is_terminal()
    }

    fn hub_listing(&self, revision: &str) -> Result<HubListing> {
        self.api(self.source, revision)?
            .info_request()
            .query("blobs", "true")
            .call()
            .with_context(|| format!("Cannot list {}", self.source))?
            .into_json()
            .map_err(Into::into)
    }

    pub fn resolve(mut self) -> Result<Option<Selected>> {
        let source = Path::new(self.source);
        let file = source.is_file();
        let local = source.exists();
        let revision = self.revision.as_deref().unwrap_or("main");
        let mut root = if local {
            if file && !Downloader::has_gguf_extension(source) {
                return Ok(None);
            }
            if file {
                ensure!(
                    self.selector.is_none(),
                    "Use --f with a repository or directory"
                );
                self.selector = source.file_name().and_then(|n| n.to_str());
            }
            Some(std::path::absolute(if file {
                source
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."))
            } else {
                source
            })?)
        } else {
            snapshot(self.source, revision)
        };
        let explicit = self.selector.is_some() || self.engram.is_some() || self.vision.is_some();
        if !explicit
            && root.as_deref().is_some_and(|dir| {
                dir.join("model.safetensors").is_file()
                    || dir.join("model.safetensors.index.json").is_file()
                    || super::neutrino_config(&dir.join("config.json"))
            })
        {
            return Ok(None);
        }
        let files = root
            .as_deref()
            .map(|dir| scan(dir, !file))
            .transpose()?
            .unwrap_or_default();
        let mut cat = Catalog::from_listing(files, self.engram)?;
        cat.downloaded.clone_from(&cat.files);
        let mut remote = None;
        let repo = repo_dir(self.source);
        let online = !local && !offline();
        // Interactive launches need the whole catalog, even when the snapshot
        // only contains a single quantization or an interrupted download.
        let browse = self.prompt() && (self.selector.is_none() || self.vision.is_none());
        let complete = self.cached_selection(&cat);
        if online && (self.refresh || browse || !complete) {
            if revision == "main" && !self.refresh {
                if let Some(info) = HubListing::load(&repo, root.as_deref()) {
                    let saved = info.catalog(&repo, self.engram)?;
                    if self.cached_selection(&saved) {
                        cat = saved;
                        remote = Some(info.sha);
                    }
                }
            }
            if remote.is_none() {
                match self.hub_listing(revision) {
                    Err(_) if complete && !self.refresh => {} // Older cache without a catalog.
                    Err(e) => return Err(e),
                    Ok(info) => {
                        if !explicit
                            && info.siblings.iter().any(|f| {
                                matches!(
                                    f.rfilename.as_str(),
                                    "model.safetensors" | "model.safetensors.index.json"
                                )
                            })
                        {
                            return Ok(None);
                        }
                        cat = info.catalog(&repo, self.engram)?;
                        if revision == "main" && !cat.models.is_empty() {
                            if let Err(e) = save_json(&repo.join("xinfer-gguf-catalog.json"), &info)
                            {
                                crate::log_warn!("Could not cache the GGUF listing: {e}");
                            }
                        }
                        remote = Some(info.sha);
                    }
                }
            }
            if let Some(commit) = &remote {
                root = Some(repo.join("snapshots").join(commit));
            }
        }
        if cat.models.is_empty() && cat.incomplete.is_empty() && !explicit {
            ensure!(cat.engram.is_empty() && cat.draft.is_empty() && cat.vision.is_empty(),
                "Only auxiliary GGUF files found in {}. Select a directory or repository with backbone weights.",self.source);
            ensure!(
                local || !offline() || root.is_some(),
                "No cached model for {} (HF_HUB_OFFLINE)",
                self.source
            );
            return Ok(None);
        }
        let names = cat.candidates(self.selector);
        ensure!(
            !names.is_empty(),
            "No complete GGUF family for --f {:?} in {}. Available: {:?}. Incomplete: {:?}",
            self.selector,
            self.source,
            cat.models.keys(),
            cat.incomplete
        );
        self.materialize(&cat, &names, root.as_deref(), remote)
    }

    fn materialize(
        &self,
        cat: &Catalog,
        names: &[String],
        root: Option<&Path>,
        mut remote: Option<String>,
    ) -> Result<Option<Selected>> {
        let prompt = self.prompt();
        let first = cat
            .choose("--f", names, false, prompt)?
            .context("No GGUF selected")?;
        crate::log_info!("Selected GGUF {} from {}", family_name(&first), self.source);
        let native = self.is_v4(cat, &first);
        ensure!(
            !native || self.native_loader,
            "Use paired local GGUF and Engram paths or the xInfer CLI for DeepSeek V4.1"
        );
        let sources = &cat.models[&first];
        let tables = cat.tables.get(&first);
        let options = tables.unwrap_or(&cat.engram);
        let engram = if let Some(s) = self.engram {
            let file = auxiliary("--ngram", s, options)?;
            ensure!(
                tables.is_none() || (!Path::new(&file).is_dir() && matching_table(&first, &file)),
                "Expected a matching n-gram GGUF for {first}"
            );
            Some(file)
        } else if let Some(options) = tables {
            Some(
                cat.choose("--ngram", options, false, prompt)?
                    .context("Supply --ngram <GGUF table>")?,
            )
        } else if native {
            Some(
                cat.choose("--ngram", &cat.engram, false, prompt)?
                    .context("Supply --ngram <Engram GGUF or checkpoint directory>")?,
            )
        } else {
            None
        };
        if prompt && self.engram.is_none() && options.len() == 1 {
            if let Some(name) = &engram {
                eprintln!(
                    "{}  {name}{}  ·  {}",
                    if native { "Engram" } else { "N-gram table" },
                    cat.size_label(name),
                    cat.status(name)
                );
            }
        }
        // External safetensors IDs and directories are resolved independently.
        // A GGUF assistant can be a local file or an entry in this repository.
        let draft = if let Some(name) = self.draft {
            if native || Downloader::has_gguf_extension(Path::new(name)) {
                Some(auxiliary("--draft-model", name, &cat.draft)?)
            } else {
                None
            }
        } else if native
            && self.speculative
            && !engram.as_ref().is_some_and(|n| Path::new(n).is_dir())
        {
            Some(
                cat.choose("--draft-model", &cat.draft, false, prompt)?
                    .context("Supply --draft-model <DSpark GGUF or checkpoint directory>")?,
            )
        } else if self.selector.is_none() {
            let drafts = cat
                .draft
                .iter()
                .filter(|name| native || basename(name).to_ascii_lowercase().starts_with("dflash"))
                .cloned()
                .collect::<Vec<_>>();
            cat.choose("--draft-model", &drafts, true, prompt)?
        } else {
            None
        };
        let vision = match self.vision {
            Some("none") => None,
            Some(s) => Some(auxiliary("--mmproj", s, &cat.vision)?),
            None if native => cat.choose(
                "--mmproj",
                &cat.vision,
                true,
                prompt && (self.selector.is_none() || cat.vision.len() > 1),
            )?,
            None if cat.vision.len() > 1 && prompt => {
                cat.choose("--mmproj", &cat.vision, true, true)?
            }
            None => Downloader::pick_mmproj_filename(
                cat.vision.iter().map(String::as_str),
                Some(&first),
            ),
        };
        let folder = Path::new(&first).parent().unwrap();
        let template = [
            folder.join("chat_template.jinja"),
            PathBuf::from("chat_template.jinja"),
        ]
        .into_iter()
        .filter_map(|p| p.into_os_string().into_string().ok())
        .find(|p| cat.files.contains(p));
        let cached_path = |name: &str| -> Option<PathBuf> {
            let path = Path::new(name);
            if path.is_absolute() {
                Some(path.to_owned())
            } else {
                root.map(|p| p.join(path)).filter(|p| p.is_file())
            }
        };
        let repo = repo_dir(self.source);
        let remember = self.interactive && self.revision.as_deref().unwrap_or("main") == "main";
        if let Some(commit) = &remote {
            let files: BTreeSet<_> = sources
                .iter()
                .chain(engram.iter())
                .chain(draft.iter())
                .chain(vision.iter())
                .chain(template.iter())
                .filter(|p| !Path::new(p).is_absolute())
                .cloned()
                .collect();
            let missing = files
                .iter()
                .filter(|n| cached_path(n).is_none())
                .map(String::as_str)
                .collect::<Vec<_>>();
            let partial = (tables.is_some()
                && cat.downloaded.contains(&first)
                && engram
                    .as_ref()
                    .is_some_and(|n| missing.contains(&n.as_str())))
                || missing.iter().any(|n| {
                    cat.partial.contains_key(*n)
                        || (cat.preferred.contains(&first) && cat.preferred.contains(*n))
                })
                || (sources.iter().any(|s| cat.downloaded.contains(s))
                    && sources.iter().any(|s| !cat.downloaded.contains(s)));
            if prompt && partial && !missing.is_empty() {
                confirm_resume(cat, &missing)?;
            }
            if missing.is_empty()
                && snapshot(self.source, self.revision.as_deref().unwrap_or("main")).as_deref()
                    == root
            {
                // A fully cached choice needs neither a Hub client nor any writes.
                remote = None;
            } else if remember {
                Pending {
                    commit: commit.clone(),
                    files,
                }
                .save(&repo)?;
            }
        }
        let api = remote
            .as_ref()
            .map(|commit| self.api(self.source, commit))
            .transpose()?;
        let fetch = |name: &str| -> Result<PathBuf> {
            if let Some(path) = cached_path(name) {
                return Ok(path);
            }
            let api = api.as_ref().context("Missing file in local snapshot")?;
            Ok(Downloader::hf_get_with_retry(
                api,
                name,
                5,
                std::time::Duration::from_secs(5),
            )?)
        };
        let mut weights = sources
            .iter()
            .map(|s| fetch(s))
            .collect::<Result<Vec<_>>>()?;
        let engram = engram.as_deref().map(fetch).transpose()?;
        let draft = draft.as_deref().map(fetch).transpose()?;
        let vision = vision.as_deref().map(fetch).transpose()?;
        let template = template.as_deref().map(fetch).transpose()?;
        if let Some(commit) = remote {
            let cache = hf_hub::Cache::new(cache_dir());
            cache
                .repo(hf_hub::Repo::with_revision(
                    self.source.into(),
                    hf_hub::RepoType::Model,
                    self.revision.clone().unwrap_or_else(|| "main".into()),
                ))
                .create_ref(&commit)?;
            if remember {
                let _ = fs::remove_file(Pending::path(&repo));
            }
        }
        let primary = weights[0].clone();
        if tables.is_some() {
            weights.push(engram.clone().context("Missing n-gram shard")?);
        }
        if native && vision.is_some() {
            crate::log_warn!(
                "DeepSeek V4.1 runs text only. The selected projector is available locally."
            );
        }
        let paths = ModelPaths {
            filenames: weights,
            deepseek_engram: engram.as_ref().filter(|_| native).map(|aux| {
                if aux.is_dir() {
                    aux.join("model.safetensors.index.json")
                } else {
                    aux.clone()
                }
            }),
            auxiliary_filenames: vision.into_iter().collect(),
            chat_template_filename: template,
            ..Default::default()
        };
        Ok(Some(Selected {
            #[cfg(unix)]
            selector: first,
            primary,
            engram,
            draft,
            paths,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENGRAM: &str = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf";
    const DSPARK: &str = "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf";
    const PROJECTOR: &str = "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf";
    fn shard(q: &str, n: usize) -> String {
        format!("DeepSeek-V4.1-Flash-1214-GSQ-RCO-{q}-{n:05}-of-00005.gguf")
    }
    fn listing() -> BTreeSet<String> {
        let mut files = BTreeSet::from([
            ENGRAM.to_owned(),
            DSPARK.to_owned(),
            PROJECTOR.to_owned(),
            "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf".to_owned(),
            "chat_template.jinja".to_owned(),
        ]);
        for q in ["IQ1_M", "IQ1_S", "IQ2_XXS"] {
            files.extend((1..=5).map(|n| shard(q, n)));
        }
        files
    }

    #[test]
    fn shared_second_shard_pairs_only_with_its_backbone() -> Result<()> {
        let first = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
        let q8 = "Qwen4-35B-A3B-ngram-Q8_0.gguf";
        let bf16 = "Qwen4-35B-A3B-ngram-BF16.gguf";
        let root = env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let tables = root.join("ngram");
        fs::create_dir_all(&tables)?;
        fs::write(root.join(first), [])?;
        fs::write(tables.join("other-ngram-Q8_0.gguf"), [])?;
        let req = Request {
            source: root.to_str().unwrap(),
            selector: Some(first),
            ..Default::default()
        };
        let catalog = || Catalog::from_listing(scan(&root, true)?, None);
        assert!(!req.cached_selection(&catalog()?));
        fs::write(tables.join(q8), [])?;
        let direct = root.join(first);
        let local = Request {
            source: direct.to_str().unwrap(),
            ..Default::default()
        }
        .resolve()?
        .unwrap();
        assert_eq!(local.paths.filenames, [direct, tables.join(q8)]);
        fs::write(tables.join(bf16), [])?;
        assert!(req.clone().resolve().is_err());
        let req = Request {
            engram: Some(q8),
            ..req
        };
        let mut cat = catalog()?;
        cat.downloaded.insert(first.to_owned());
        assert_eq!(cat.status(first), "Backbone ready · Select table");
        cat.downloaded.insert(format!("ngram/{q8}"));
        assert_eq!(cat.status(first), "Ready · Run");
        assert_eq!(cat.candidates(None), [first]);
        assert!(req.cached_selection(&cat));
        let selected = req.clone().resolve()?.unwrap();
        assert_eq!(selected.paths.filenames, local.paths.filenames);
        assert_eq!(selected.engram, Some(tables.join(q8)));
        assert!(selected.paths.deepseek_engram.is_none());
        let other = tables.join("other-ngram-Q8_0.gguf");
        assert!(Request {
            engram: other.to_str(),
            ..req.clone()
        }
        .resolve()
        .is_err());
        fs::remove_file(tables.join(q8))?;
        assert!(!req.cached_selection(&catalog()?));
        let second = first.replace("00001", "00002");
        fs::write(root.join(&second), [])?;
        let cat = catalog()?;
        assert!(cat.tables.is_empty());
        assert_eq!(cat.models[first], [first, &second]);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn flat_selection_never_mixes_quantizations_or_auxiliaries() -> Result<()> {
        let cat = Catalog::new(listing(), None)?;
        assert_eq!(cat.models.len(), 3);
        assert_eq!(cat.vision.len(), 2);
        assert_eq!(cat.draft, [DSPARK]);
        assert_eq!(cat.engram, [ENGRAM]);
        let names = cat.candidates(None);
        let error = cat
            .choose("--f", &names, false, false)
            .unwrap_err()
            .to_string();
        assert!(error.ends_with(
            "  1. IQ1_M  ·  Download\n  2. IQ1_S  ·  Download\n  3. IQ2_XXS  ·  Download"
        ));
        for q in ["IQ1_M", "IQ1_S", "IQ2_XXS"] {
            let key = shard(q, 1);
            assert_eq!(cat.candidates(Some(q)), [key.clone()]);
            assert_eq!(cat.candidates(Some(&shard(q, 4))), [key.clone()]);
            assert_eq!(
                cat.models[&key],
                (1..=5).map(|i| shard(q, i)).collect::<Vec<_>>()
            );
        }
        assert!(cat.candidates(Some(ENGRAM)).is_empty());
        assert!(cat.candidates(Some(DSPARK)).is_empty());
        assert!(cat.candidates(Some(PROJECTOR)).is_empty());
        Ok(())
    }

    #[test]
    fn menu_sums_all_shards_and_keeps_auxiliary_sizes_separate() -> Result<()> {
        let key = shard("IQ1_M", 1);
        let mut sizes = FileSizes::new();
        for (i, bytes) in [
            5_779_749,
            39_906_244_064,
            39_052_700_384,
            39_715_165_312,
            2_359_809_152,
        ]
        .into_iter()
        .enumerate()
        {
            sizes.insert(shard("IQ1_M", i + 1), Some(bytes));
        }
        sizes.insert(ENGRAM.into(), Some(110_595_290_720));
        sizes.insert(PROJECTOR.into(), Some(518_043_616));
        sizes.insert("model-Q4_K_M.gguf".into(), Some(4_500_000_000));
        let mut cat = Catalog::from_listing(sizes, None)?;
        assert_eq!(cat.size_label(&key), " (121.04 GB)");
        assert_eq!(cat.size_label(ENGRAM), " (110.60 GB)");
        assert_eq!(cat.size_label(PROJECTOR), " (0.52 GB)");
        assert_eq!(cat.size_label("model-Q4_K_M.gguf"), " (4.50 GB)");
        cat.sizes.insert(shard("IQ1_M", 4), None);
        assert_eq!(cat.size_label(&key), "");
        Ok(())
    }

    #[test]
    fn model_labels_keep_duplicate_quantizations_distinct() -> Result<()> {
        let cat = Catalog::new(
            ["base", "coder"]
                .into_iter()
                .flat_map(|dir| (1..=5).map(move |n| format!("{dir}/{}", shard("IQ1_M", n))))
                .collect(),
            None,
        )?;
        let names = cat.candidates(None);
        let labels = model_labels(&names);
        for (i, dir) in ["base", "coder"].iter().enumerate() {
            assert_eq!(
                labels[i],
                format!("{dir}/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M")
            );
            assert_eq!(cat.candidates(Some(labels[i])), [names[i].clone()]);
        }
        Ok(())
    }

    #[test]
    fn incomplete_cache_or_missing_auxiliary_requires_lookup() -> Result<()> {
        let mut files = listing();
        let req = Request {
            selector: Some("IQ1_M"),
            draft: Some(DSPARK),
            vision: Some(PROJECTOR),
            ..Default::default()
        };
        assert!(req.cached_selection(&Catalog::new(files.clone(), None)?));
        for name in [ENGRAM, DSPARK, PROJECTOR, &shard("IQ1_M", 3)] {
            let mut partial = files.clone();
            partial.remove(name);
            assert!(!req.cached_selection(&Catalog::new(partial, None)?));
        }
        files.remove(&shard("IQ1_M", 5));
        let cat = Catalog::new(files, None)?;
        assert!(cat.candidates(Some("IQ1_M")).is_empty());
        assert_eq!(cat.models.len(), 2);
        assert!(Catalog::new(BTreeSet::from(["../outside.gguf".into()]), None).is_err());
        Ok(())
    }

    #[test]
    fn first_shard_interruption_preserves_selection_without_main_ref() -> Result<()> {
        let repo = env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let mut files = (1..=5).map(|i| shard("IQ1_S", i)).collect::<BTreeSet<_>>();
        files.extend([ENGRAM, DSPARK, PROJECTOR, "chat_template.jinja"].map(String::from));
        Pending {
            commit: "abc123".into(),
            files,
        }
        .save(&repo)?;
        assert!(!repo.join("refs/main").exists());
        let saved = Pending::load(&repo).unwrap();
        assert_eq!(saved.commit, "abc123");
        let cat = Catalog::new(saved.files, None)?;
        assert_eq!(cat.candidates(None), [shard("IQ1_S", 1)]);
        assert_eq!(cat.models[&shard("IQ1_S", 1)].len(), 5);
        assert_eq!(cat.engram, [ENGRAM]);
        assert_eq!(cat.draft, [DSPARK]);
        assert_eq!(cat.vision, [PROJECTOR]);
        assert!(cat.files.contains("chat_template.jinja"));
        fs::remove_dir_all(repo)?;
        Ok(())
    }

    #[test]
    fn cached_listing_reports_progress_only_for_the_correct_family() -> Result<()> {
        let repo = env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let root = repo.join("snapshots/abc123");
        let blobs = repo.join("blobs");
        fs::create_dir_all(&blobs)?;
        let info = HubListing {
            sha: "abc123".into(),
            siblings: listing()
                .into_iter()
                .enumerate()
                .map(|(i, rfilename)| HubFile {
                    rfilename,
                    size: Some(100),
                    blob_id: None,
                    lfs: Some(LfsBlob {
                        sha256: format!("{i:064x}"),
                    }),
                })
                .collect(),
        };
        save_json(&repo.join("xinfer-gguf-catalog.json"), &info)?;
        let saved = HubListing::load(&repo, None).unwrap();
        let part = |name: &str| {
            let f = saved.siblings.iter().find(|f| f.rfilename == name).unwrap();
            blobs
                .join(&f.lfs.as_ref().unwrap().sha256)
                .with_extension("part")
        };
        fs::write(part(&shard("IQ1_S", 1)), [0; 25])?;
        let cat = saved.catalog(&repo, None)?;
        assert_eq!(cat.status(&shard("IQ1_S", 1)), "Partial · 5.0% · Resume");
        assert_eq!(cat.file_progress(&shard("IQ1_S", 1)), "25.0%  25 B / 100 B");
        assert_eq!(
            cat.file_progress(&shard("IQ1_S", 2)).trim(),
            "0%  0 B / 100 B"
        );
        assert_eq!(
            cat.file_progress("unknown.gguf"),
            "0 B saved / size unknown"
        );
        assert_eq!(cat.status(&shard("IQ1_M", 1)), "Download");
        fs::create_dir_all(&root)?;
        fs::write(root.join(shard("IQ1_S", 1)), [0; 100])?;
        fs::write(part(&shard("IQ1_S", 2)), [0; 50])?;
        fs::write(part(PROJECTOR), [0; 75])?;
        for i in 1..=5 {
            fs::write(root.join(shard("IQ2_XXS", i)), [0; 100])?;
        }
        let cat = saved.catalog(&repo, None)?;
        assert_eq!(cat.status(&shard("IQ1_S", 1)), "Partial · 30.0% · Resume");
        assert_eq!(cat.status(&shard("IQ2_XXS", 1)), "Ready · Run");
        assert_eq!(cat.status(PROJECTOR), "Partial · 75.0% · Resume");
        assert_eq!(cat.file_progress(PROJECTOR), "75.0%  75 B / 100 B");
        assert!(HubListing::load(&repo, Some(Path::new("snapshots/other"))).is_none());
        fs::remove_dir_all(repo)?;
        Ok(())
    }

    #[test]
    fn gguf_draft_selection_requires_the_requested_file() -> Result<()> {
        let root = env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let target = "target-IQ2_S.gguf";
        let draft = "dflash-assistant-Q4_K.gguf";
        fs::create_dir(&root)?;
        fs::write(root.join(target), b"")?;
        let request = Request {
            source: root.to_str().unwrap(),
            selector: Some(target),
            draft: Some(draft),
            vision: Some("none"),
            ..Default::default()
        };
        assert!(request.clone().resolve().is_err());
        fs::write(root.join(draft), b"")?;
        let selected = request.resolve()?.unwrap();
        assert_eq!(selected.draft, Some(root.join(draft)));
        assert_eq!(selected.primary, root.join(target));
        assert_eq!(selected.paths.filenames, [root.join(target)]);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn local_subfolder_and_root_auxiliaries_reach_native_loader() -> Result<()> {
        use clap::Parser;
        let root = env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir(&root)?;
        for name in listing() {
            let path = if name.contains("-GSQ-RCO-") {
                let q = name
                    .split("-GSQ-RCO-")
                    .nth(1)
                    .unwrap()
                    .split('-')
                    .next()
                    .unwrap();
                root.join(q).join(name)
            } else {
                root.join(name)
            };
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, b"")?;
        }
        fs::write(root.join("chat_template.jinja"), "repository template")?;
        let mut args = crate::server::Args::try_parse_from([
            "xinfer",
            "--m",
            root.to_str().unwrap(),
            "--f",
            "IQ2_XXS/",
            "--ngram",
            ENGRAM,
            "--draft-model",
            DSPARK,
            "--mmproj",
            PROJECTOR,
        ])?;
        let paths = args.prepare_model_args()?.unwrap();
        assert!(paths.uses_native_loader());
        assert_eq!(paths.deepseek_engram, Some(root.join(ENGRAM)));
        assert_eq!(paths.filenames.len(), 5);
        assert_eq!(
            paths.filenames[0],
            root.join("IQ2_XXS").join(shard("IQ2_XXS", 1))
        );
        assert!(paths.config_filename.as_os_str().is_empty());
        assert!(paths.tokenizer_filename.as_os_str().is_empty());
        assert_eq!(paths.auxiliary_filenames, [root.join(PROJECTOR)]);
        assert_eq!(
            paths.chat_template_filename,
            Some(root.join("chat_template.jinja"))
        );
        assert_eq!(
            args.weight_file.as_deref(),
            root.join("IQ2_XXS").join(shard("IQ2_XXS", 1)).to_str()
        );
        assert_eq!(args.draft_model.as_deref(), root.join(DSPARK).to_str());
        assert_eq!(args.weight_path.as_deref(), root.join(ENGRAM).to_str());
        assert_eq!(
            crate::models::deepseek4::gguf_files(Path::new(args.weight_file.as_ref().unwrap()))?
                .len(),
            5
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn generic_gguf_and_safetensors_keep_their_loaders() -> Result<()> {
        let root = env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir_all(root.join("Q4"))?;
        for file in [
            "Q4/model.gguf",
            "Q4/chat_template.jinja",
            "chat_template.jinja",
            "mmproj-Q8_0.gguf",
            "mmproj-BF16.gguf",
        ] {
            fs::write(root.join(file), b"")?;
        }
        let req = Request {
            source: root.to_str().unwrap(),
            vision: Some("mmproj-Q8_0.gguf"),
            ..Default::default()
        };
        let paths = req.resolve()?.unwrap().paths;
        assert_eq!(paths.filenames, [root.join("Q4/model.gguf")]);
        assert_eq!(paths.auxiliary_filenames, [root.join("mmproj-Q8_0.gguf")]);
        assert_eq!(
            paths.chat_template_filename,
            Some(root.join("Q4/chat_template.jinja"))
        );
        assert!(!paths.uses_native_loader());
        fs::write(root.join("model.safetensors"), b"")?;
        assert!(Request {
            source: root.to_str().unwrap(),
            ..Default::default()
        }
        .resolve()?
        .is_none());
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
