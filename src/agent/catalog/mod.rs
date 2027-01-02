//! Model management lives on the authenticated agent listener only.
use super::*;
use crate::utils::config::EngineConfig;
use std::{collections::HashSet, fs};
mod discover;
mod draft;
mod gpu;
pub(super) mod offload;
use gpu::Gpu;
pub(super) use gpu::{snapshot, Snapshot};

pub(super) struct Inventory {
    scan: AsyncMutex<()>,
    current: Option<PathBuf>,
    repo: Option<String>,
    draft: Option<String>,
    dspark_tokens: Option<usize>,
    pub(super) has_engram: bool,
    engram: Option<PathBuf>,
    ranks: Vec<usize>,
    single_node: bool,
    owned: gpu::Ownership,
}
impl Inventory {
    pub fn new(before: Snapshot, after: Snapshot, engine: &LLMEngine) -> Self {
        let c = &engine.econfig;
        let v4 = matches!(
            engine.model_type,
            crate::utils::config::ModelType::DeepSeekV4
        );
        let dspark_tokens = c.num_speculative_tokens.filter(|&n| v4 && n > 0);
        let draft = if dspark_tokens.is_some() {
            engine
                .draft_source
                .clone()
                .or_else(|| c.weight_path.clone())
        } else {
            c.draft_model.clone()
        };
        let ranks = c.device_ids.clone().unwrap_or_else(|| vec![0]);
        Self {
            scan: Default::default(),
            current: c
                .weight_file
                .as_ref()
                .or(c.weight_path.as_ref())
                .and_then(|p| {
                    // HF snapshot symlinks carry the shard family name.
                    if c.gguf_paths.is_some() {
                        std::path::absolute(p).ok()
                    } else {
                        fs::canonicalize(p).ok()
                    }
                }),
            repo: c.model_id.clone(),
            draft: draft.filter(|name| !name.is_empty()),
            dspark_tokens,
            has_engram: v4,
            engram: if v4 && c.weight_file.is_some() {
                c.weight_path.as_ref().map(PathBuf::from)
            } else {
                None
            },
            owned: gpu::ownership(before, after, &ranks),
            ranks,
            single_node: c.num_nodes == 1,
        }
    }
}

#[derive(Serialize, Default, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Source {
    HuggingFace,
    ModelScope,
    #[default]
    Custom,
}

#[derive(Serialize, Default)]
pub(super) struct Model {
    source: Source,
    pub id: String,
    pub path: PathBuf,
    name: String,
    arch: String,
    format: String,
    bytes: u64,
    gpu_bytes: u64,
    #[serde(skip)]
    heads: usize,
    supported: bool,
    reason: Option<String>,
    pub current: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engram: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dspark: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ple: Option<PathBuf>,
    #[serde(skip)]
    pub ngram: Option<PathBuf>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    shards: Vec<PathBuf>,
    #[serde(skip)]
    shape: draft::Shape,
    #[serde(skip)]
    draft_config: Option<crate::models::dflash::DFlashModelConfig>,
    #[serde(skip)]
    draft_family: Option<String>,
    draft_kind: Option<&'static str>,
    pub drafts: Vec<draft::Companion>,
    required: Option<usize>,
    pub devices: Vec<usize>,
    #[serde(skip)]
    weights: Option<offload::Weights>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offload: Option<offload::Plan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resident_bytes: Option<u64>,
}

#[derive(Serialize)]
pub(super) struct Catalog {
    hub: PathBuf,
    modelscope: PathBuf,
    engram_suggested_mib: Option<usize>,
    engram_preloaded_bytes: Option<usize>,
    folders: Vec<PathBuf>,
    gpus: Vec<Gpu>,
    metal: bool,
    pub models: Vec<Model>,
    active_draft: Option<String>,
    dspark_tokens: Option<usize>,
    truncated: bool,
    single_node: bool,
}
pub(super) fn display_name(config: &EngineConfig) -> Option<String> {
    let p = Path::new(config.weight_path.as_ref()?);
    if p.parent()?.file_name()? == "snapshots" {
        discover::repo(p)
    } else {
        None
    }
}
fn hub() -> PathBuf {
    std::env::var_os("HF_HUB_CACHE")
        .or_else(|| std::env::var_os("HUGGINGFACE_HUB_CACHE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("HF_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    // Hugging Face uses ~/.cache on macOS, not ~/Library/Caches.
                    #[cfg(target_os = "macos")]
                    let cache = dirs::home_dir().unwrap_or_default().join(".cache");
                    #[cfg(not(target_os = "macos"))]
                    let cache = dirs::cache_dir().unwrap_or_default();
                    cache.join("huggingface")
                })
                .join("hub")
        })
}

fn modelscope() -> PathBuf {
    let home = dirs::home_dir().unwrap_or_default();
    let root = std::env::var_os("MODELSCOPE_CACHE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/modelscope"));
    match root.strip_prefix("~") {
        Ok(path) => home.join(path),
        Err(_) => root,
    }
}

fn placement(model: &mut Model, gpus: &[Gpu], allow_offload: bool, host: Option<u64>) {
    model.devices = gpu::plan(model, gpus, true).unwrap_or_default();
    if allow_offload {
        let host = host.map(|free| {
            if model.engram.is_some() {
                free - free / 5 // The default Engram host cache.
            } else {
                free.saturating_sub(model.bytes.saturating_sub(model.gpu_bytes))
            }
        });
        model.offload = model
            .weights
            .as_ref()
            .and_then(|w| w.plan(model, gpus, host))
            .filter(|p| model.devices.is_empty() || !p.devices.is_empty());
    }
}

fn host_memory() -> Option<u64> {
    #[cfg(feature = "cuda")]
    let host = Some(crate::models::deepseek4::host_cache::available());
    #[cfg(feature = "metal")]
    let host = None;
    host
}

/// The desktop picker runs before there is an engine or an agent profile.
pub async fn local_models() -> Value {
    let (mut models, truncated) = discover::library((hub(), modelscope(), vec![]), None, None);
    let gpus = snapshot().await.gpus;
    models.retain(|m| m.draft_kind.is_none());
    let host = host_memory();
    for model in &mut models {
        if model.supported {
            placement(model, &gpus, true, host);
        }
    }
    json!({"models": models, "gpus": gpus, "truncated": truncated})
}

pub(super) async fn catalog(app: &App) -> Result<Catalog> {
    let inv = &app.inventory;
    let _guard = inv.scan.try_lock().context("Scan in progress")?;
    let folders: Vec<PathBuf> = {
        let db = app.db.0.lock();
        let mut stmt = db.prepare("SELECT path FROM model_folders ORDER BY path")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0).map(PathBuf::from))?;
        rows.collect::<rusqlite::Result<_>>()?
    };
    let hub = hub();
    let modelscope = modelscope();
    let roots = (hub.clone(), modelscope.clone(), folders.clone());
    let current = inv.current.clone();
    let engram = inv.engram.clone();
    let (mut models, truncated) =
        tokio::task::spawn_blocking(move || discover::library(roots, current, engram)).await?;
    let gpus = gpu::available(snapshot().await, inv);
    let current = inv
        .current
        .as_ref()
        .and_then(|p| {
            models
                .iter()
                .position(|m| &m.path == p || m.path.canonicalize().ok().as_ref() == Some(p))
        })
        .or_else(|| {
            inv.repo
                .as_ref()
                .and_then(|repo| models.iter().position(|m| m.name == *repo))
        });
    let host = host_memory();
    for (i, model) in models.iter_mut().enumerate() {
        model.current = Some(i) == current;
        model.required = if model.current {
            model.resident_bytes = model
                .weights
                .as_ref()
                .and_then(|w| w.resident(model.gpu_bytes));
            Some(inv.ranks.len())
        } else {
            gpu::plan(model, &gpus, false).map(|v| v.len())
        };
        if model.current && model.engram.is_some() {
            model.dspark = inv.dspark_tokens.and(inv.draft.as_ref().map(PathBuf::from));
        }
        if inv.single_node && model.supported && !model.current && app.control.available() {
            placement(model, &gpus, app.control.offload_actions(), host);
        }
    }
    draft::pair(
        &mut models,
        &gpus,
        &inv.ranks,
        inv.draft.is_some(),
        inv.single_node && app.control.draft_actions(),
    );
    models.sort_by_key(|m| {
        (
            !m.current,
            m.devices.is_empty() && !m.offload.as_ref().is_some_and(|p| !p.devices.is_empty()),
            !m.supported,
            m.name.to_lowercase(),
        )
    });
    Ok(Catalog {
        hub,
        modelscope,
        engram_suggested_mib: (inv.has_engram && app.control.engram_actions())
            .then(crate::models::deepseek4::host_cache::suggested_mib),
        engram_preloaded_bytes: inv
            .has_engram
            .then(crate::utils::progress::engram_preloaded_bytes)
            .flatten(),
        folders,
        models,
        active_draft: inv.draft.clone(),
        dspark_tokens: inv.dspark_tokens,
        gpus,
        metal: cfg!(feature = "metal"),
        truncated,
        single_node: inv.single_node,
    })
}
pub(super) async fn list(State(app): State<App>) -> Result<Json<Catalog>, Fault> {
    Ok(Json(catalog(&app).await?))
}
#[derive(Deserialize)]
pub(super) struct Folder {
    path: String,
    #[serde(default)]
    remove: bool,
}
pub(super) async fn folder(State(app): State<App>, Json(req): Json<Folder>) -> Reply {
    if req.remove {
        app.db
            .0
            .lock()
            .execute("DELETE FROM model_folders WHERE path=?", [req.path])?;
    } else {
        let path = PathBuf::from(req.path.trim());
        ensure!(
            path.is_absolute(),
            "Enter an absolute folder path on the server"
        );
        let path = path.canonicalize().context("Cannot open folder")?;
        ensure!(
            path.is_dir()
                && path.parent().is_some()
                && !["/proc", "/sys", "/dev"]
                    .iter()
                    .any(|s| path.starts_with(s)),
            "Choose a model directory"
        );
        let db = app.db.0.lock();
        ensure!(
            db.query_row("SELECT COUNT(*) FROM model_folders", [], |r| r
                .get::<_, usize>(0))?
                < 32,
            "Too many folders"
        );
        ensure!(
            hub().canonicalize().as_ref().ok() != Some(&path),
            "Hugging Face cache is already scanned"
        );
        ensure!(
            modelscope().canonicalize().as_ref().ok() != Some(&path),
            "ModelScope cache is already scanned"
        );
        db.execute(
            "INSERT OR IGNORE INTO model_folders VALUES (?)",
            [path.to_str().context("Invalid folder name")?],
        )?;
    }
    Ok(Json(json!({"ok":true})))
}
