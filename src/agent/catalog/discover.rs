use super::*;
use crate::utils::{canonical_gguf_arch, config::QuantConfig, get_arch_rope};
use std::{
    collections::{BTreeMap, VecDeque},
    hash::{DefaultHasher, Hash, Hasher},
    io::{BufReader, Read},
};

fn json_file(p: &Path) -> Result<Value> {
    let meta = p.metadata()?;
    ensure!(
        meta.is_file() && meta.len() <= 64 << 20,
        "Invalid model metadata"
    );
    let mut buf = Vec::new();
    fs::File::open(p)?.take(64 << 20).read_to_end(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}
fn file_size(p: &Path) -> Option<u64> {
    let m = p.metadata().ok()?;
    (m.is_file() && m.len() > 0).then_some(m.len())
}
pub(super) fn repo(path: &Path) -> Option<String> {
    path.ancestors().find_map(|p| {
        Some(
            p.file_name()?
                .to_str()?
                .strip_prefix("models--")?
                .replace("--", "/"),
        )
    })
}
fn quant(config: &Value) -> (String, bool) {
    let text = &config["text_config"];
    let Some(raw) = [config, text].iter().find_map(|c| {
        c.get("quantization_config")
            .or_else(|| c.get("quantization"))
            .filter(|v| v.is_object())
    }) else {
        let dtype = [text, config]
            .iter()
            .find_map(|c| c.get("torch_dtype").or_else(|| c.get("dtype"))?.as_str())
            .unwrap_or("")
            .to_uppercase();
        return (
            format!(
                "Unquantized {}",
                dtype.replace("BFLOAT16", "BF16").replace("FLOAT16", "F16")
            )
            .trim()
            .to_owned(),
            true,
        );
    };
    if let Ok(mut q) = serde_json::from_value::<QuantConfig>(raw.clone()) {
        if q.normalize_compressed_tensors().is_ok() {
            let name = q.quant_method.to_uppercase();
            match name.as_str() {
                "NVFP4" | "MXFP4" => return (name, cfg!(feature = "flashinfer")),
                "FP8" => return (name, cfg!(feature = "cuda")),
                "GPTQ" | "AWQ" | "COMPRESSED-TENSORS" => {
                    return (
                        format!("{name} {}-bit", q.bits),
                        cfg!(feature = "cuda")
                            && matches!(q.bits, 4 | 8)
                            && !q.desc_act.unwrap_or(false),
                    )
                }
                _ => {}
            }
        }
    }
    (
        raw["quant_method"]
            .as_str()
            .unwrap_or("Unknown")
            .to_uppercase(),
        false,
    )
}

// Qwen4's n-gram embedding tables are always RAM-backed or memory mapped.
fn tensor_sizes(p: &Path, mut banks: Option<&mut offload::Banks>) -> Result<u64> {
    let mut f = fs::File::open(p)?;
    let n = u64le(&mut f)?;
    ensure!(n <= 32 << 20, "Invalid tensor header");
    let v: Value = serde_json::from_reader(BufReader::new(f.take(n)))?;
    let mut bytes = 0u64;
    for (k, t) in v.as_object().context("Missing tensors")? {
        if k == "__metadata__" {
            continue;
        }
        let off = &t["data_offsets"];
        let len = off[1]
            .as_u64()
            .and_then(|end| end.checked_sub(off[0].as_u64()?))
            .context("Invalid tensor range")?;
        if k.contains(".ple_embedding.ngram_embedding.") {
            bytes = bytes.saturating_add(len);
        } else if let Some(b) = banks.as_deref_mut() {
            b.safetensor(k, len).context("Invalid expert bank")?;
        }
    }
    Ok(bytes)
}

fn safetensors(m: &mut Model) -> Result<()> {
    let p = m.path.clone();
    let config = json_file(&p.join("config.json")).context("Missing or invalid config.json")?;
    let text = &config["text_config"];
    m.arch = config["architectures"][0]
        .as_str()
        .or(text["architectures"][0].as_str())
        .unwrap_or_default()
        .to_owned();
    m.heads = text["num_attention_heads"]
        .as_u64()
        .or(config["num_attention_heads"].as_u64())
        .unwrap_or(0) as usize;
    let dim = |field: &str| {
        text[field]
            .as_u64()
            .or_else(|| config[field].as_u64())
            .unwrap_or(0) as usize
    };
    m.shape = draft::Shape {
        hidden: dim("hidden_size"),
        layers: dim("num_hidden_layers"),
        vocab: dim("vocab_size"),
    };
    let draft_result = draft::inspect(m, &config);
    let (format, ok) = quant(&config);
    m.format = format;
    let index = p.join("model.safetensors.index.json");
    let mut files = BTreeMap::new();
    let mut expected = 0;
    if index.exists() {
        let idx = json_file(&index)?;
        expected = idx["metadata"]["total_size"].as_u64().unwrap_or(0);
        for (key, file) in idx["weight_map"]
            .as_object()
            .context("Invalid shard index")?
        {
            let file = file.as_str().context("Invalid shard name")?;
            ensure!(
                Path::new(file).file_name().and_then(|f| f.to_str()) == Some(file)
                    && file.ends_with(".safetensors"),
                "Invalid shard path"
            );
            *files.entry(file.to_owned()).or_insert(false) |=
                key.contains(".ple_embedding.ngram_embedding.");
        }
    } else {
        files.insert("model.safetensors".to_string(), m.arch.starts_with("Qwen4"));
    }
    let mut cpu = 0;
    let mut banks = (cfg!(feature = "cuda") && !m.arch.starts_with("DeepseekV4"))
        .then(|| {
            offload::Banks::experts(
                dim("num_experts")
                    .max(dim("num_local_experts"))
                    .max(dim("n_routed_experts")),
                dim("num_experts_per_tok"),
            )
        })
        .flatten();
    let mut missing = files.is_empty();
    for (name, ple) in files {
        let path = p.join(name);
        if let Some(size) = file_size(&path) {
            m.bytes = m.bytes.saturating_add(size);
            if ple || banks.is_some() {
                match tensor_sizes(&path, banks.as_mut()) {
                    Ok(n) => cpu += n.min(size),
                    Err(_) => banks = None,
                }
            }
        } else {
            missing = true
        }
    }
    ensure!(
        !missing && m.bytes >= expected,
        "Missing or incomplete weights"
    );
    m.gpu_bytes = m.bytes.saturating_sub(cpu);
    m.weights = banks.and_then(|b| b.finish(m.shape.layers));
    ensure!(ok, "Unsupported quantization for this build");
    if m.draft_kind.is_some() {
        return draft_result;
    }
    ensure!(
        ["tokenizer.json", "tokenizer-compat/tokenizer.json"]
            .iter()
            .any(|f| file_size(&p.join(f)).is_some()),
        "Missing tokenizer"
    );
    Ok(())
}

fn u64le(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn u32le(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn string(r: &mut impl Read) -> Result<String> {
    let n = u64le(r)?;
    ensure!(n <= 4096, "Oversized key");
    let mut v = vec![0; n as usize];
    r.read_exact(&mut v)?;
    Ok(String::from_utf8(v)?)
}
fn skip(r: &mut BufReader<fs::File>, ty: u32, n: u64) -> Result<()> {
    ensure!(n <= 2_000_000, "Oversized array");
    let width = match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            for _ in 0..n {
                let len = u64le(r)?;
                ensure!(len <= 64 << 20, "Oversized string");
                r.seek_relative(len as i64)?;
            }
            return Ok(());
        }
        _ => anyhow::bail!("Unsupported GGUF data type"),
    };
    r.seek_relative((width * n) as i64)?;
    Ok(())
}

// Read tensor descriptors across shards without decoding the vocabulary or
// touching weight data. A failed estimate must not block normal loading.
fn gguf_banks(parts: &[PathBuf], layers: usize) -> Result<offload::Weights> {
    let mut banks = offload::Banks::default();
    for path in parts {
        let mut r = BufReader::with_capacity(256 << 10, fs::File::open(path)?);
        ensure!(
            u32le(&mut r)? == 0x46554747 && matches!(u32le(&mut r)?, 2 | 3),
            "Invalid GGUF"
        );
        let tensors = u64le(&mut r)?;
        let count = u64le(&mut r)?;
        ensure!(count <= 4096 && tensors <= 200_000, "Oversized GGUF header");
        let mut padded = false;
        for _ in 0..count {
            let key = string(&mut r)?;
            let ty = u32le(&mut r)?;
            if ty == 8 && key == "general.architecture" {
                padded = crate::utils::gguf_varbuilder::padded_dims(&string(&mut r)?);
            } else if ty == 4 && key.ends_with(".expert_count") {
                banks.experts = u32le(&mut r)? as u64;
            } else if ty == 4 && key.ends_with(".expert_used_count") {
                banks.topk = u32le(&mut r)? as u64;
            } else if ty == 9 {
                let elem = u32le(&mut r)?;
                let n = u64le(&mut r)?;
                skip(&mut r, elem, n)?;
            } else {
                skip(&mut r, ty, 1)?;
            }
        }
        for _ in 0..tensors {
            let name = string(&mut r)?;
            let mut rank = u32le(&mut r)? as usize;
            ensure!(rank <= 4, "Invalid GGUF rank");
            let mut dims = [0; 4];
            for d in &mut dims[..rank] {
                *d = u64le(&mut r)?;
            }
            let ty = u32le(&mut r)?;
            let _offset = u64le(&mut r)?;
            // GGUF stores dimensions in reverse order from Candle.
            while padded && rank > 1 && dims[rank - 1] == 1 {
                rank -= 1;
            }
            banks
                .gguf_tensor(&name, &dims[..rank], ty)
                .context("Unsupported FFN layout")?;
        }
    }
    banks.finish(layers).context("Missing feed-forward weights")
}

// Read only the metadata prefix. Avoid materializing tokenizer arrays or
// trusting file-supplied vector lengths while browsing a directory.
fn gguf(m: &mut Model, parts: &[PathBuf]) -> Result<()> {
    m.format = "GGUF".into();
    let mut missing = false;
    for p in parts {
        match file_size(p) {
            Some(n) => m.bytes = m.bytes.saturating_add(n),
            None => missing = true,
        }
    }
    ensure!(!missing, "Missing GGUF shard");
    let mut r = BufReader::new(fs::File::open(
        parts.first().context("Missing GGUF shard")?,
    )?);
    ensure!(
        u32le(&mut r)? == 0x46554747
            && matches!(u32le(&mut r)?, 2 | 3)
            && (u64le(&mut r)? > 0 || parts.len() > 1),
        "Invalid GGUF header"
    );
    let mut ftype = None;
    let mut nextn = 0;
    let count = u64le(&mut r)?;
    for _ in 0..count.min(4096) {
        let key = string(&mut r)?;
        let ty = u32le(&mut r)?;
        match (key.as_str(), ty) {
            ("general.architecture", 8) => m.arch = canonical_gguf_arch(&string(&mut r)?),
            ("general.file_type", 4) => ftype = Some(u32le(&mut r)?),
            (_, 4) if key.ends_with(".attention.head_count") => m.heads = u32le(&mut r)? as usize,
            (_, 4) if key.ends_with(".embedding_length") => {
                m.shape.hidden = u32le(&mut r)? as usize
            }
            (_, 4) if key.ends_with(".block_count") => m.shape.layers = u32le(&mut r)? as usize,
            (_, 4) if key.ends_with(".nextn_predict_layers") => nextn = u32le(&mut r)? as usize,
            (_, 4) if key.ends_with(".vocab_size") => m.shape.vocab = u32le(&mut r)? as usize,
            (_, 9) => {
                let element = u32le(&mut r)?;
                let n = u64le(&mut r)?;
                if key == "tokenizer.ggml.tokens" {
                    m.shape.vocab = n as usize;
                    // A large vocabulary is often the last metadata field we need.
                    if !m.arch.is_empty()
                        && ftype.is_some()
                        && m.heads > 0
                        && m.shape.layers > 0
                        && m.shape.hidden > 0
                    {
                        break;
                    }
                }
                skip(&mut r, element, n)?
            }
            _ => skip(&mut r, ty, 1)?,
        }
        if !m.arch.is_empty()
            && ftype.is_some()
            && m.heads > 0
            && m.shape.layers > 0
            && (!m.arch.starts_with("Qwen") || (m.shape.vocab > 0 && m.shape.hidden > 0))
        {
            break;
        }
    }
    m.shape.layers = m.shape.layers.saturating_sub(nextn);
    let kind = match ftype.unwrap_or(u32::MAX) {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => "Unknown",
    };
    m.format = format!("GGUF · {kind}");
    m.gpu_bytes = m.bytes;
    if !m.arch.starts_with("DeepseekV4") {
        m.weights = gguf_banks(parts, m.shape.layers).ok();
    }
    ensure!(
        kind != "Unknown" && !m.arch.is_empty() && m.heads > 0,
        "Unsupported GGUF metadata"
    );
    Ok(())
}

fn inspect(path: PathBuf, parts: Option<Vec<PathBuf>>) -> Model {
    let name = if parts.is_some() && !path.is_dir() {
        path.file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    } else {
        repo(&path).unwrap_or_else(|| {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        })
    };
    let mut m = Model {
        name,
        path,
        format: "Safetensors".into(),
        ..Default::default()
    };
    let result = match parts {
        Some(files) => gguf(&mut m, &files),
        None => safetensors(&mut m),
    };
    let tokenizer = tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default());
    m.reason = if m.draft_kind.is_some() {
        result.err().map(|e| e.to_string())
    } else if !m.arch.is_empty() && get_arch_rope(&tokenizer, m.arch.clone()).is_err() {
        Some("Unsupported architecture".into())
    } else if let Err(e) = result {
        Some(e.to_string())
    } else if m.arch.is_empty() || m.heads == 0 || m.gpu_bytes == 0 {
        Some("Incomplete model configuration".into())
    } else {
        None
    };
    m.supported = m.reason.is_none() && m.draft_kind.is_none();
    let mut h = DefaultHasher::new();
    (&m.path, &m.arch, &m.format, m.bytes).hash(&mut h);
    m.id = format!("{:016x}", h.finish());
    m
}

// ModelScope SDKs use both hub/[models/]owner/name and the newer
// models/owner--name/snapshots/revision format. Keep the path intact for
// loading, even when the SDK escaped dots in the legacy directory name.
fn scope_repo(relative: &Path) -> Option<String> {
    let relative = relative.strip_prefix("hub").unwrap_or(relative);
    let relative = relative.strip_prefix("models").unwrap_or(relative);
    let mut parts = relative.iter().map(|v| v.to_str());
    let owner = parts.next()??;
    let name = parts.next()??;
    if name == "snapshots" {
        parts.next()??;
        let (owner, name) = owner.split_once("--")?;
        return Some(format!("{owner}/{name}"));
    }
    Some(format!("{owner}/{}", name.replace("___", ".")))
}

pub(super) fn library(
    (hub, scope, mut roots): (PathBuf, PathBuf, Vec<PathBuf>),
    current: Option<PathBuf>,
    engram: Option<PathBuf>,
) -> (Vec<Model>, bool) {
    roots.push(hub.clone());
    roots.push(scope.clone());
    let hub = hub.canonicalize().unwrap_or(hub);
    let scope = scope.canonicalize().unwrap_or(scope);
    let (mut models, truncated) = include_current(scan_roots(roots, Some(&scope)), current, engram);
    for m in &mut models {
        // Resolve only the parent of a GGUF. The file itself can point at a
        // blob outside the revision directory.
        let path = if m.path.is_file() {
            m.path
                .parent()
                .and_then(|p| p.canonicalize().ok())
                .zip(m.path.file_name())
                .map(|(p, n)| p.join(n))
        } else {
            m.path.canonicalize().ok()
        };
        let path = path.as_ref().unwrap_or(&m.path);
        if path.starts_with(&hub) {
            m.source = Source::HuggingFace;
        } else if let Ok(relative) = path.strip_prefix(&scope) {
            m.source = Source::ModelScope;
            if !path.is_file() {
                if let Some(name) = scope_repo(relative) {
                    m.name = name;
                }
            }
        }
    }
    (models, truncated)
}

#[cfg(test)]
pub(super) fn scan_current(
    roots: Vec<PathBuf>,
    current: Option<PathBuf>,
    engram: Option<PathBuf>,
) -> (Vec<Model>, bool) {
    include_current(scan(roots), current, engram)
}

// A directly launched target may live outside the configured library. Include
// it and only DFlash sibling folders, without registering its entire parent.
fn include_current(
    (mut models, mut truncated): (Vec<Model>, bool),
    current: Option<PathBuf>,
    engram: Option<PathBuf>,
) -> (Vec<Model>, bool) {
    let Some(path) = current else {
        return (models, truncated);
    };
    // Use the same main shards as the running model. Engram is supplied
    // separately and the first split may carry metadata only.
    if let Some(aux) = engram {
        if let Ok(parts) = crate::models::deepseek4::gguf_files(&path) {
            #[cfg(feature = "cuda")]
            models.retain(|m| m.path != path && !parts.contains(&m.path));
            #[cfg(feature = "metal")]
            {
                // scan() resolves root aliases (e.g. /var -> /private/var on
                // macOS). Keep the original shard names for loading HF symlinks.
                let canonical = |p: &PathBuf| p.canonicalize().unwrap_or_else(|_| p.clone());
                let mut paired: HashSet<_> = parts.iter().map(canonical).collect();
                paired.insert(canonical(&path));
                if aux.is_file() {
                    paired.insert(canonical(&aux));
                }
                models.retain(|m| !paired.contains(&canonical(&m.path)));
            }
            let mut active = inspect(path.clone(), Some(parts));
            active.engram = Some(aux);
            // Disk bytes include offloaded weights, so they cannot be used
            // as the GPU residency estimate for this active model.
            active.gpu_bytes = 0;
            models.push(active);
            return (models, truncated);
        }
    }
    if !models
        .iter()
        .any(|m| m.path.canonicalize().ok().as_ref() == Some(&path))
    {
        let parts = path.is_file().then(|| vec![path.clone()]);
        models.push(inspect(path.clone(), parts));
    }
    // GGUF checkpoints can sit beside the draft or in their own subdirectory.
    let levels = if path.is_file() { 2 } else { 1 };
    for parent in path
        .ancestors()
        .skip(1)
        .take(levels)
        .filter(|p| p.parent().is_some())
    {
        if let Ok(entries) = fs::read_dir(parent) {
            for e in entries.take(8192).flatten() {
                if models.len() >= 512 {
                    truncated = true;
                    break;
                }
                if e.file_type().is_ok_and(|ty| ty.is_dir())
                    && e.file_name()
                        .to_string_lossy()
                        .to_lowercase()
                        .contains("dflash")
                    && !models.iter().any(|m| m.path == e.path())
                    && e.path().join("config.json").is_file()
                {
                    let draft = inspect(e.path(), None);
                    if draft.draft_kind.is_some() {
                        models.push(draft);
                    }
                }
            }
        }
    }
    (models, truncated)
}

#[cfg(test)]
pub(super) fn scan(roots: Vec<PathBuf>) -> (Vec<Model>, bool) {
    scan_roots(roots, None)
}

fn scan_roots(roots: Vec<PathBuf>, scope: Option<&Path>) -> (Vec<Model>, bool) {
    let split = regex::Regex::new(r"^(.+)-\d{5}-of-(\d{5})\.gguf$").unwrap();
    let mut queue: VecDeque<_> = roots
        .into_iter()
        .filter_map(|p| p.canonicalize().ok().map(|p| (p, 0)))
        .collect();
    let mut seen = HashSet::new();
    let mut models = vec![];
    let mut budget = 100_000;
    let mut truncated = false;
    while let Some((dir, depth)) = queue.pop_front() {
        if !seen.insert(dir.clone()) {
            continue;
        }
        if budget == 0 || models.len() >= 512 || seen.len() > 8192 {
            truncated = true;
            break;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut groups = BTreeMap::new();
        let mut config = false;
        let mut weights = false;
        for e in entries.flatten() {
            if budget == 0 {
                truncated = true;
                break;
            }
            budget -= 1;
            let Ok(name) = e.file_name().into_string() else {
                continue;
            };
            if name.starts_with('.')
                || matches!(
                    name.as_str(),
                    "blobs" | "refs" | "target" | "node_modules" | "__pycache__"
                )
            {
                continue;
            }
            let Ok(ty) = e.file_type() else { continue };
            if ty.is_dir() {
                // Scan a user folder and its immediate model directories. HF
                // caches have an extra models--.../snapshots/revision hierarchy.
                let descend = if let Some(rel) = scope.and_then(|p| dir.strip_prefix(p).ok()) {
                    let rel = rel.strip_prefix("hub").unwrap_or(rel);
                    let rel = rel.strip_prefix("models").unwrap_or(rel);
                    let level = rel.components().count();
                    match level {
                        0 => !matches!(name.as_str(), "datasets" | "spaces" | "modules" | "temp"),
                        1 | 2 => true, // model, revision or GGUF quantization folder
                        3 => rel.parent().is_some_and(|p| p.ends_with("snapshots")),
                        _ => false,
                    }
                } else {
                    depth == 0
                        || (depth < 5 && (name.starts_with("models--") || repo(&dir).is_some()))
                };
                if descend {
                    queue.push_back((e.path(), depth + 1))
                }
                continue;
            }
            if !ty.is_file() && !ty.is_symlink() {
                continue;
            }
            match name.as_str() {
                "config.json" => config = true,
                "model.safetensors" | "model.safetensors.index.json" => weights = true,
                _ if name.to_lowercase().ends_with(".gguf")
                    && !name.to_lowercase().contains("mmproj") =>
                {
                    if let Some(c) = split.captures(&name) {
                        let count = c[2].parse::<usize>().unwrap_or(0);
                        let prefix = &c[1];
                        if !(1..=1024).contains(&count) {
                            continue;
                        }
                        let first = dir.join(format!("{prefix}-00001-of-{count:05}.gguf"));
                        groups.entry(first).or_insert_with(|| {
                            (1..=count)
                                .map(|i| dir.join(format!("{prefix}-{i:05}-of-{count:05}.gguf")))
                                .collect()
                        });
                    } else {
                        groups.insert(e.path(), vec![e.path()]);
                    }
                }
                _ => {}
            }
        }
        let mixed = weights && !groups.is_empty();
        if weights
            || (config
                && groups.is_empty()
                && (repo(&dir).is_some()
                    || dir.join("tokenizer.json").is_file()
                    || json_file(&dir.join("config.json"))
                        .ok()
                        .is_some_and(|v| v["architectures"].is_array())))
        {
            let mut m = inspect(dir, None);
            if mixed {
                // The CLI auto-selects GGUF for a directory containing both.
                m.supported = false;
                m.reason = Some("Mixed GGUF and safetensors directory".into());
            }
            models.push(m);
        }
        for (first, parts) in groups {
            if models.len() >= 512 {
                return (models, true);
            }
            models.push(inspect(first, Some(parts)))
        }
    }
    (models, truncated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "metal")]
    #[ignore = "set XINFER_TEST_GGUF to a local Muse GGUF"]
    fn muse_disk_budget() -> Result<()> {
        let path = PathBuf::from(std::env::var("XINFER_TEST_GGUF")?);
        let model = inspect(path.clone(), Some(vec![path]));
        assert!(model.supported, "{:?}", model.reason);
        let cards = [gpu::test_device(0, 12_713_115_648)];
        assert!(gpu::plan(&model, &cards, true).is_none());
        let weights = model.weights.as_ref().context("Missing Muse weights")?;
        let plan = weights.plan(&model, &cards, None).unwrap();
        assert_eq!(plan.devices, [0]);
        let json = serde_json::to_value(&plan)?;
        let choices = json["choices"].as_array().unwrap();
        println!(
            "{} bytes, {} bank, {} layers, {} to {}",
            model.gpu_bytes,
            json["bank_bytes"],
            weights.layers.len(),
            choices.first().unwrap(),
            choices.last().unwrap()
        );
        assert!(choices.len() > 1);
        Ok(())
    }

    #[test]
    fn cache_sources_and_modelscope_layouts() -> Result<()> {
        let root = std::env::temp_dir().join(uuid());
        let hf = root.join("hf");
        let ms = root.join("ms");
        let other = root.join("local");
        for path in [
            hf.join("models--org--HF/snapshots/123"),
            ms.join("models/org--New/snapshots/456"),
            ms.join("hub/models/org/Model___1"),
            ms.join("hub/org/Old"),
            ms.join("org/Flat"),
            ms.join("datasets/org/Ignore"),
            ms.join("models/org--New/blobs"),
            other.join("Local"),
            other.join("nested/Skipped"),
        ] {
            fs::create_dir_all(&path)?;
            fs::write(path.join("model.safetensors"), b"partial")?;
        }
        let (v, truncated) = library((hf, ms.clone(), vec![other, ms.join("hub")]), None, None);
        assert!(!truncated);
        assert_eq!(v.len(), 6);
        for name in ["org/New", "org/Model.1", "org/Old", "org/Flat"] {
            assert!(
                v.iter()
                    .any(|m| m.name == name && m.source == Source::ModelScope),
                "{name}"
            );
        }
        assert!(v
            .iter()
            .any(|m| m.name == "org/HF" && m.source == Source::HuggingFace));
        assert!(v
            .iter()
            .any(|m| m.name == "Local" && m.source == Source::Custom));
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn indexed_hf_snapshot_and_partial_downloads() -> Result<()> {
        let root = std::env::temp_dir().join(uuid());
        let model = root.join("models--example--Qwen4/snapshots/123");
        fs::create_dir_all(&model)?;
        fs::write(
            model.join("config.json"),
            r#"{"architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{"num_attention_heads":16,"torch_dtype":"bfloat16"}}"#,
        )?;
        fs::write(model.join("tokenizer.json"), "{}")?;
        fs::write(
            model.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":150},"weight_map":{"a":"one.safetensors","b":"two.safetensors","c":"one.safetensors"}}"#,
        )?;
        fs::write(model.join("one.safetensors"), [0; 100])?;
        let (v, _) = scan(vec![root.clone()]);
        assert_eq!(v.len(), 1);
        assert!(!v[0].supported);
        fs::write(model.join("two.safetensors"), [0; 50])?;
        let (v, _) = scan(vec![root.clone(), model.clone()]);
        assert_eq!(v.len(), 1);
        assert!(v[0].supported);
        assert_eq!(v[0].name, "example/Qwen4");
        assert_eq!(v[0].gpu_bytes, 150);
        assert_eq!(v[0].format, "Unquantized BF16");
        fs::write(
            model.join("config.json"),
            r#"{"architectures":["UnsupportedForCausalLM"],"num_attention_heads":8}"#,
        )?;
        assert!(!scan(vec![root.clone()]).0[0].supported);
        fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn active_gguf_with_external_engram_is_one_model() -> Result<()> {
        let root = std::env::temp_dir().join(uuid());
        let dir = root.join("model");
        fs::create_dir_all(&dir)?;
        let aux = root.join("engram.gguf");
        let first = dir.join("model-IQ1_M-00001-of-00003.gguf");
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(0u64.to_le_bytes()); // Metadata-only first shard
        data.extend(3u64.to_le_bytes());
        for (key, number) in [
            ("general.architecture", None),
            ("general.file_type", Some(31u32)),
            ("deepseek41.attention.head_count", Some(64)),
        ] {
            data.extend((key.len() as u64).to_le_bytes());
            data.extend(key.as_bytes());
            if let Some(n) = number {
                data.extend(4u32.to_le_bytes());
                data.extend(n.to_le_bytes());
            } else {
                data.extend(8u32.to_le_bytes());
                data.extend(10u64.to_le_bytes());
                data.extend(b"deepseek41");
            }
        }
        fs::write(&first, &data)?;
        fs::write(dir.join("model-IQ1_M-00002-of-00003.gguf"), [0; 42])?;
        assert_eq!(
            scan(vec![dir.clone()]).0[0].reason.as_deref(),
            Some("Missing GGUF shard")
        );
        for current in [dir.clone(), first] {
            let (models, _) =
                scan_current(vec![dir.clone()], Some(current.clone()), Some(aux.clone()));
            assert_eq!(models.len(), 1);
            let m = &models[0];
            assert!(m.supported, "{:?}", m.reason);
            assert_eq!(m.path, current);
            assert_eq!(m.format, "GGUF · IQ1_M");
            assert_eq!(m.bytes, data.len() as u64 + 42);
            assert_eq!(m.engram.as_ref(), Some(&aux));
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn gguf_header_and_shard_validation() -> Result<()> {
        let root = std::env::temp_dir().join(uuid());
        fs::create_dir(&root)?;
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        data.extend(7u64.to_le_bytes());
        for (key, val) in [
            ("general.architecture", None),
            ("general.file_type", Some(25u32)),
            ("qwen35.attention.head_count", Some(16)),
            ("qwen35.embedding_length", Some(2048)),
            ("qwen35.block_count", Some(41)),
            ("qwen35.nextn_predict_layers", Some(1)),
            ("qwen35.vocab_size", Some(248320)),
        ] {
            data.extend((key.len() as u64).to_le_bytes());
            data.extend(key.as_bytes());
            if let Some(n) = val {
                data.extend(4u32.to_le_bytes());
                data.extend(n.to_le_bytes());
            } else {
                data.extend(8u32.to_le_bytes());
                data.extend(6u64.to_le_bytes());
                data.extend(b"qwen35");
            }
        }
        fs::write(root.join("test-00001-of-00002.gguf"), &data)?;
        fs::write(root.join("mmproj.gguf"), &data)?;
        assert!(!scan(vec![root.clone()]).0[0].supported);
        fs::write(root.join("test-00002-of-00002.gguf"), &data)?;
        let (v, _) = scan(vec![root.clone()]);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].format, "GGUF · IQ4_NL");
        assert_eq!(v[0].shape.hidden, 2048);
        assert_eq!(v[0].shape.layers, 40);
        assert_eq!(v[0].shape.vocab, 248320);
        assert_eq!(v[0].gpu_bytes, 2 * data.len() as u64);
        assert!(v[0].supported);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
