mod deepseek;
use super::*;
use crate::utils::downloader::selection::{self, SHARD};
use crate::utils::{canonical_gguf_arch, config::QuantConfig, get_arch_rope};
use candle_core::quantized::gguf_file::Value as GgufValue;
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

// Scan each header once. Tokenizer arrays and weight payloads stay on disk.
#[derive(Default)]
struct Header {
    tensors: u64,
    total: Option<u64>,
    index: Option<usize>,
    count: Option<usize>,
    alignment: u64,
    arch: String,
    file_type: Option<u32>,
    heads: usize,
    shape: draft::Shape,
    experts: u64,
    topk: u64,
    family: Option<String>,
    draft: HashMap<String, GgufValue>,
}

fn header(r: &mut BufReader<fs::File>) -> Result<Header> {
    ensure!(
        u32le(r)? == 0x46554747 && matches!(u32le(r)?, 2 | 3),
        "Invalid GGUF header"
    );
    let mut h = Header {
        tensors: u64le(r)?,
        alignment: 32,
        ..Default::default()
    };
    let fields = u64le(r)?;
    ensure!(
        fields <= 4096 && h.tensors <= 200_000,
        "Oversized GGUF header"
    );
    let mut nextn = 0;
    for _ in 0..fields {
        let key = string(r)?;
        let ty = u32le(r)?;
        if (key.starts_with("dflash.") || key == "tokenizer.ggml.mask_token_id")
            && (matches!(ty, 4..=7 | 10 | 11) || key == "dflash.target_layers")
        {
            let value = match ty {
                4 => GgufValue::U32(u32le(r)?),
                5 => GgufValue::I32(u32le(r)? as i32),
                6 => GgufValue::F32(f32::from_bits(u32le(r)?)),
                7 => {
                    let mut b = [0];
                    r.read_exact(&mut b)?;
                    GgufValue::Bool(b[0] != 0)
                }
                10 => GgufValue::U64(u64le(r)?),
                11 => GgufValue::I64(u64le(r)? as i64),
                9 => {
                    ensure!(matches!(u32le(r)?, 4 | 5), "Invalid draft layer IDs");
                    let n = u64le(r)?;
                    ensure!(n <= 4096, "Oversized draft layer list");
                    GgufValue::Array(
                        (0..n)
                            .map(|_| u32le(r).map(GgufValue::U32))
                            .collect::<std::io::Result<_>>()?,
                    )
                }
                _ => anyhow::bail!("Invalid draft metadata"),
            };
            h.draft.insert(key, value);
            continue;
        }
        match (key.as_str(), ty) {
            ("split.no" | "split.count", 2 | 4) => {
                let value = if ty == 2 {
                    let mut b = [0; 2];
                    r.read_exact(&mut b)?;
                    u16::from_le_bytes(b) as usize
                } else {
                    u32le(r)? as usize
                };
                if key == "split.no" {
                    h.index = Some(value)
                } else {
                    h.count = Some(value)
                }
            }
            ("split.tensors.count", 4 | 5) => h.total = Some(u32le(r)? as u64),
            ("general.alignment", 4) => h.alignment = u32le(r)? as u64,
            ("general.architecture", 8) => h.arch = string(r)?,
            ("general.name" | "general.base_model.0.name", 8) => {
                let name = string(r)?;
                if let Some(family) = draft::family(&name) {
                    h.family = Some(family);
                }
            }
            ("general.file_type", 4) => h.file_type = Some(u32le(r)?),
            (_, 4) if key.ends_with(".expert_count") => h.experts = u32le(r)? as u64,
            (_, 4) if key.ends_with(".expert_used_count") => h.topk = u32le(r)? as u64,
            (_, 4) if key.ends_with(".attention.head_count") => h.heads = u32le(r)? as usize,
            (_, 4) if key.ends_with(".embedding_length") => h.shape.hidden = u32le(r)? as usize,
            (_, 4) if key.ends_with(".block_count") => h.shape.layers = u32le(r)? as usize,
            (_, 4) if key.ends_with(".nextn_predict_layers") => nextn = u32le(r)? as usize,
            (_, 4) if key.ends_with(".vocab_size") => h.shape.vocab = u32le(r)? as usize,
            (_, 9) => {
                let elem = u32le(r)?;
                let n = u64le(r)?;
                if key == "tokenizer.ggml.tokens" {
                    h.shape.vocab = n as usize;
                }
                skip(r, elem, n)?;
            }
            _ => skip(r, ty, 1)?,
        }
    }
    h.shape.layers = h.shape.layers.saturating_sub(nextn);
    Ok(h)
}

fn gguf(m: &mut Model, parts: &[PathBuf], aux: &[PathBuf]) -> Result<()> {
    m.format = "GGUF".into();
    for p in parts {
        if let Some(n) = file_size(p) {
            m.bytes = m.bytes.saturating_add(n);
            m.shards.push(p.clone());
        }
    }
    let first = parts
        .first()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let legacy = selection::legacy_engram(first, parts.len())
        && m.shards == parts[..5]
        && !parts[5].exists();
    if parts.len() == 2 && m.shards == parts[..1] && !parts[1].exists() {
        let tables: Vec<_> = aux
            .iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|name| selection::matching_table(&m.name, name))
                    && file_size(p).is_some()
            })
            .collect();
        if let [table] = tables.as_slice() {
            m.bytes = m.bytes.saturating_add(file_size(table).unwrap_or_default());
            m.shards.push((*table).clone());
            m.ngram = Some((*table).clone());
        }
    }
    ensure!(
        !m.shards.is_empty() && (legacy || m.shards.len() == parts.len()),
        "Missing GGUF shard"
    );
    let mut banks = Some(offload::Banks::default());
    let mut total = None;
    let mut tensors = 0;
    let mut ftype = None;
    let mut ple_bytes = 0;
    for (index, path) in m.shards.iter().enumerate() {
        let mut r = BufReader::with_capacity(256 << 10, fs::File::open(path)?);
        let h = header(&mut r)?;
        if index == 0 {
            ensure!(h.tensors > 0 || parts.len() > 1, "Invalid GGUF header");
            m.arch = canonical_gguf_arch(&h.arch);
            m.shape = h.shape;
            m.heads = h.heads;
            ftype = h.file_type;
            if let Some(b) = &mut banks {
                b.experts = h.experts;
                b.topk = h.topk;
            }
        }
        ensure!(
            h.index.is_none_or(|i| i == index)
                && h.count.is_none_or(|count| count == parts.len())
                && (index == 0 || h.tensors > 0),
            "Invalid GGUF shard"
        );
        if let Some(n) = h.total {
            ensure!(
                total.replace(n).is_none_or(|old| old == n),
                "Inconsistent GGUF tensor count"
            );
        }
        tensors += h.tensors;
        let padded = crate::utils::gguf_varbuilder::padded_dims(&h.arch);
        let mut selector = vec![];
        for _ in 0..h.tensors {
            let name = string(&mut r)?;
            let mut rank = u32le(&mut r)? as usize;
            ensure!(rank <= 4, "Invalid GGUF rank");
            let mut dims = [0; 4];
            for d in &mut dims[..rank] {
                *d = u64le(&mut r)?;
            }
            let ty = u32le(&mut r)?;
            let offset = u64le(&mut r)?;
            // GGUF stores dimensions in reverse order from Candle.
            while padded && rank > 1 && dims[rank - 1] == 1 {
                rank -= 1;
            }
            if name == "selector_predecessor.weight" {
                selector = dims[..rank].iter().rev().map(|d| *d as usize).collect();
            }
            if name == "per_layer_token_embd.weight" && crate::utils::is_qwen4_arch_name(&m.arch) {
                ensure!(rank == 2 && m.ple.is_none(), "Invalid Qwen4 PLE table");
                let (block, bytes) = match ty {
                    20 => (32, 18),
                    8 => (32, 34),
                    1 | 30 => (1, 2),
                    0 => (1, 4),
                    _ => anyhow::bail!("Invalid Qwen4 PLE table"),
                };
                ple_bytes = (dims[0] / block)
                    .saturating_mul(dims[1])
                    .saturating_mul(bytes);
                ensure!(
                    ple_bytes > 0
                        && offset.saturating_add(ple_bytes) <= r.get_ref().metadata()?.len(),
                    "Invalid Qwen4 PLE table"
                );
                m.ple = Some(path.clone());
            }
            if let Some(b) = &mut banks {
                if b.gguf_tensor(&name, &dims[..rank], ty).is_none() {
                    banks = None;
                }
            }
        }
        if h.arch == "dflash" {
            m.draft_kind = Some("DFlash");
            let cfg = crate::utils::gguf_dflash::from_metadata(&h.draft, &selector)
                .context("Incomplete draft configuration")?;
            m.draft_kind = Some("DFlash2");
            m.draft_config = Some(cfg);
            m.draft_family = h.family.or_else(|| draft::family(&m.name));
            m.gpu_bytes = m.bytes;
            m.format = "GGUF · DFlash2".into();
            return Ok(());
        }
    }
    ensure!(
        total.is_none_or(|n| n == tensors + u64::from(legacy)),
        "Missing GGUF shard"
    );
    if m.ngram.is_some() {
        ensure!(m.ple == m.ngram, "Invalid Qwen4 PLE table");
    }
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
    let native = crate::utils::is_deepseek_v4_arch_name(&m.arch);
    ensure!(!legacy || native, "Missing GGUF shard");
    ensure!(
        kind != "Unknown" && !m.arch.is_empty() && m.heads > 0,
        "Unsupported GGUF metadata"
    );
    if native && m.engram.is_none() {
        deepseek::pair(m, aux)?;
    }
    m.gpu_bytes = m.bytes.saturating_sub(ple_bytes);
    m.weights = banks.and_then(|b| b.finish(m.shape.layers));
    if native {
        if let Some(weights) = &mut m.weights {
            weights.automatic = true;
            weights.staging = weights
                .staging
                .saturating_add(m.dspark.as_deref().and_then(file_size).unwrap_or(0));
        } else if m.shape.layers > 0 {
            anyhow::bail!("Missing feed-forward weights");
        }
    }
    Ok(())
}

fn inspect(path: PathBuf, parts: Option<Vec<PathBuf>>) -> Model {
    inspect_with_aux(path, parts, &[], None)
}

fn inspect_with_aux(
    path: PathBuf,
    parts: Option<Vec<PathBuf>>,
    aux: &[PathBuf],
    engram: Option<PathBuf>,
) -> Model {
    let name = if parts.is_some() && !path.is_dir() {
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        let family = selection::family_name(&file);
        family.strip_suffix(".gguf").unwrap_or(family).to_owned()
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
        engram,
        format: "Safetensors".into(),
        ..Default::default()
    };
    let result = match parts {
        Some(files) => gguf(&mut m, &files, aux),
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
    if let Some(path) = &m.ngram {
        path.hash(&mut h);
    }
    if let Some(path) = &m.engram {
        (path, &m.dspark).hash(&mut h);
    }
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
        if let Ok(mut parts) = crate::models::deepseek4::gguf_files(&path) {
            // The loader lists only existing files. Restore the declared
            // split for validation when Engram replaces the final part.
            if parts.len() == 5 {
                let expected = shard_paths(&parts[0]);
                if expected.len() == 6 && parts == expected[..5] {
                    parts = expected;
                }
            }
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
            models.push(inspect_with_aux(path, Some(parts), &[], Some(aux)));
            return (models, truncated);
        }
    }
    if !models
        .iter()
        .any(|m| m.path == path || m.path.canonicalize().ok().as_ref() == Some(&path))
    {
        let parts = path.is_file().then(|| shard_paths(&path));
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

fn shard_paths(path: &Path) -> Vec<PathBuf> {
    let Some(c) = path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| SHARD.captures(n))
    else {
        return vec![path.to_owned()];
    };
    let count = c[3].parse::<usize>().unwrap_or(0);
    if !(1..=1024).contains(&count) {
        return vec![];
    }
    (1..=count)
        .map(|i| path.with_file_name(format!("{}-{i:05}-of-{count:05}.gguf", &c[1])))
        .collect()
}

fn scan_roots(roots: Vec<PathBuf>, scope: Option<&Path>) -> (Vec<Model>, bool) {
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
        let mut aux = Vec::new();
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
                if name == "ngram" {
                    if let Ok(files) = fs::read_dir(e.path()) {
                        aux.extend(
                            files
                                .take(1024)
                                .flatten()
                                .map(|f| f.path())
                                .filter(|p| p.extension().is_some_and(|s| s == "gguf")),
                        );
                    }
                } else if descend {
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
                    let lower = name.to_ascii_lowercase();
                    if lower.contains("-ngram-")
                        || lower.contains("engram")
                        || lower.starts_with("ngram")
                        || lower.starts_with("dspark")
                    {
                        aux.push(e.path());
                        continue;
                    }
                    let first = if let Some(c) = SHARD.captures(&name) {
                        dir.join(format!("{}-00001-of-{}.gguf", &c[1], &c[3]))
                    } else {
                        e.path()
                    };
                    groups
                        .entry(first.clone())
                        .or_insert_with(|| shard_paths(&first));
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
            if !parts.is_empty() {
                models.push(inspect_with_aux(first, Some(parts), &aux, None));
            }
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
        let mut second = b"GGUF".to_vec();
        second.extend(3u32.to_le_bytes());
        second.extend(1u64.to_le_bytes());
        second.extend([0; 32]);
        fs::write(dir.join("model-IQ1_M-00002-of-00003.gguf"), &second)?;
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
            assert_eq!(m.bytes, (data.len() + second.len()) as u64);
            assert_eq!(m.engram.as_ref(), Some(&aux));
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn qwen4_shared_ple_and_numbered_shard_precedence() -> Result<()> {
        let root = std::env::temp_dir().canonicalize()?.join(uuid());
        let tables = root.join("ngram");
        fs::create_dir_all(&tables)?;
        let first = root.join("Qwen4-35B-A3B-Q4_K-00001-of-00002.gguf");
        let second = root.join("Qwen4-35B-A3B-Q4_K-00002-of-00002.gguf");
        let table = tables.join("Qwen4-35B-A3B-ngram-Q8_0.gguf");
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        data.extend(3u64.to_le_bytes());
        for (key, n) in [
            ("general.architecture", None),
            ("general.file_type", Some(15u32)),
            ("qwen4exp.attention.head_count", Some(16)),
        ] {
            data.extend((key.len() as u64).to_le_bytes());
            data.extend(key.as_bytes());
            if let Some(n) = n {
                data.extend(4u32.to_le_bytes());
                data.extend(n.to_le_bytes());
            } else {
                data.extend(8u32.to_le_bytes());
                data.extend(8u64.to_le_bytes());
                data.extend(b"qwen4exp");
            }
        }
        fs::write(&first, data)?;
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        let key = b"per_layer_token_embd.weight";
        data.extend((key.len() as u64).to_le_bytes());
        data.extend(key);
        data.extend(2u32.to_le_bytes());
        data.extend(32u64.to_le_bytes());
        data.extend(2u64.to_le_bytes());
        data.extend(8u32.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        data.resize(data.len().next_multiple_of(32) + 68, 0);
        fs::write(tables.join("Wrong-ngram-Q8_0.gguf"), &data)?;
        assert!(!scan(vec![root.clone()]).0[0].supported);
        fs::write(&table, &data)?;
        let (v, _) = scan(vec![root.clone()]);
        assert_eq!(v.len(), 1);
        assert!(v[0].supported, "{:?}", v[0].reason);
        assert_eq!(v[0].ngram.as_ref(), Some(&table));
        assert_eq!(v[0].bytes - v[0].gpu_bytes, 68);
        fs::write(&second, data)?;
        let (v, _) = scan(vec![root.clone()]);
        assert!(v[0].ngram.is_none());
        assert_eq!(v[0].ple.as_ref(), Some(&second));
        assert_eq!(v[0].shards, [first, second]);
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
        data.extend(0u64.to_le_bytes());
        data.extend([0; 16]);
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
