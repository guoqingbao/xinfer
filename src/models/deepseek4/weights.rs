use anyhow::{ensure, Context, Result};
use attention_rs::deepseek_v4::decoder::{
    index_source, Weights, ENGRAM_LAYERS, KV_SOURCES, LAST_COMPRESSOR,
};
use candle_core::quantized::gguf_file::Content;
use memmap2::Mmap;
use std::{
    collections::HashMap,
    fs::File,
    io::Cursor,
    path::{Path, PathBuf},
    sync::Arc,
};
const D: usize = 5120;

pub(super) fn map(path: &Path) -> Result<Arc<Mmap>> {
    let f = File::open(path)?;
    // Read-only checkpoints must remain unchanged while inference is running.
    Ok(Arc::new(unsafe { Mmap::map(&f) }?))
}
// The final numbered shard can contain only Engram weights and be absent.
// Select available siblings of the requested quantization and let tensor
// validation below report any missing text weights.
pub(crate) fn gguf_files(path: &Path) -> Result<Vec<PathBuf>> {
    let (dir, split) = if path.is_dir() {
        (path, None)
    } else {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .context("invalid GGUF filename")?;
        ensure!(name.ends_with(".gguf"), "expected a GGUF file or directory");
        let pattern = regex::Regex::new(r"^(.+)-[0-9]{5}-of-([0-9]{5})\.gguf$")?;
        let Some(parts) = pattern.captures(name) else {
            return Ok(vec![path.to_owned()]);
        };
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let family = regex::Regex::new(&format!(
            r"^{}-[0-9]{{5}}-of-{}\.gguf$",
            regex::escape(&parts[1]),
            &parts[2]
        ))?;
        (parent, Some(family))
    };
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
            n.starts_with("dspark")
                || n.starts_with("mmproj")
                || n.to_ascii_lowercase().contains("engram")
        }) {
            continue;
        }
        if p.extension().is_some_and(|x| x == "gguf")
            && split.as_ref().is_none_or(|re| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| re.is_match(n))
            })
        {
            files.push(p);
        }
    }
    files.sort();
    ensure!(
        !files.is_empty(),
        "no GGUF weights found in {}",
        path.display()
    );
    Ok(files)
}

// A different depth can use the V4.1 kernels, but a different source
// layout would read the wrong compressor or Engram table on a split.
fn validate_layout(w: &Weights, text: &serde_json::Value, end: usize) -> Result<()> {
    let depth = if w.gguf {
        w.metadata
            .get("deepseek41.block_count")
            .context("missing block count")?
            .to_u32()? as usize
    } else {
        text["num_hidden_layers"]
            .as_u64()
            .context("missing layer count")? as usize
    };
    ensure!(end <= depth, "V4.1 stage exceeds checkpoint depth");
    let array = |gguf: &str, hf: &str| -> Result<Option<Vec<usize>>> {
        if w.gguf {
            if !w.metadata.contains_key(gguf) {
                return Ok(None);
            }
            Ok(Some(
                super::engram::array(w, gguf)?
                    .into_iter()
                    .map(|i| i as usize)
                    .collect(),
            ))
        } else {
            Ok(text
                .get(hf)
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()?)
        }
    };
    for (gguf, hf, expected) in [
        (
            "deepseek41.attention.kv_source_layers",
            "kv_source_layer_ids",
            KV_SOURCES.as_slice(),
        ),
        (
            "deepseek41.ple.layers",
            "engram_layer_ids",
            ENGRAM_LAYERS.as_slice(),
        ),
    ] {
        if let Some(ids) = array(gguf, hf)? {
            ensure!(
                ids.into_iter()
                    .eq(expected.iter().copied().filter(|&i| i < depth)),
                "unsupported V4.1 {hf}"
            );
        }
    }
    if let Some(ids) = array(
        "deepseek41.attention.indexer.source_layers",
        "index_source_layer_ids",
    )? {
        ensure!(
            ids.into_iter().eq((0..depth).filter(|&i| index_source(i))),
            "unsupported V4.1 index sources"
        );
    }
    if let Some(ratios) = array("deepseek41.attention.compress_ratios", "compress_ratios")? {
        // HF also lists the draft layers after the target.
        ensure!(
            ratios
                .into_iter()
                .take(depth)
                .eq((0..depth).map(|i| if i < KV_SOURCES[0] {
                    0
                } else if i < LAST_COMPRESSOR {
                    2
                } else {
                    1
                })),
            "unsupported V4.1 compressor ratios"
        );
    }
    Ok(())
}

pub(super) fn load_weights(
    path: &Path,
    hf: &Path,
    layers: std::ops::Range<usize>,
    last: bool,
    draft: bool,
) -> Result<Weights> {
    let mut w = Weights::default();
    w.gguf = path != hf;
    if w.gguf {
        for p in gguf_files(path)? {
            if p == hf {
                continue;
            }
            let data = map(&p)?;
            let h = Content::read(&mut Cursor::new(&data[..]))
                .with_context(|| p.display().to_string())?;
            if h.metadata.contains_key("general.architecture") {
                w.metadata = h.metadata;
            }
            for (name, info) in h.tensor_infos {
                // Engram always comes from the explicit auxiliary source,
                // even if the directory also has a linked sixth shard.
                if name == "per_layer_token_embd.weight" || name.ends_with(".engram_embd.weight") {
                    continue;
                }
                if let Some(layer) = name
                    .strip_prefix("blk.")
                    .and_then(|s| s.split('.').next()?.parse::<usize>().ok())
                {
                    if !layers.contains(&layer) {
                        continue;
                    }
                }

                let start = usize::try_from(
                    h.tensor_data_offset
                        .checked_add(info.offset)
                        .context("GGUF offset overflow")?,
                )?;
                w.insert_gguf(
                    name,
                    data.clone(),
                    start,
                    info.shape.dims().to_vec(),
                    info.ggml_dtype,
                )?;
            }
        }
        ensure!(
            w.metadata
                .get("general.architecture")
                .context("missing GGUF metadata shard")?
                .to_string()?
                == "deepseek41",
            "expected deepseek41 GGUF"
        );
        validate_layout(&w, &serde_json::Value::Null, layers.end)?;
    } else {
        let cfg: serde_json::Value = serde_json::from_reader(File::open(hf.join("config.json"))?)?;
        ensure!(
            cfg["model_type"] == "deepseek_v41" && cfg["text_config"]["hidden_size"] == D,
            "expected DeepSeek V4.1 Flash"
        );
        validate_layout(&w, &cfg["text_config"], layers.end)?;
    }
    if hf.is_file() {
        ensure!(w.gguf, "a standalone Engram file requires a GGUF backbone");
        if ENGRAM_LAYERS.iter().any(|i| layers.contains(i)) {
            read_engram(&mut w, hf)?;
        }
        return Ok(w);
    }
    let idx: serde_json::Value =
        serde_json::from_reader(File::open(hf.join("model.safetensors.index.json"))?)?;
    let mut paths = std::collections::BTreeSet::new();
    for (name, file) in idx["weight_map"]
        .as_object()
        .context("missing weight_map")?
    {
        let layer = name
            .strip_prefix("layers.")
            .and_then(|x| x.split('.').next()?.parse::<usize>().ok());
        let needed = if w.gguf {
            name.contains(".engram.embed.") && layer.is_some_and(|l| layers.contains(&l))
        } else {
            layer.is_some_and(|l| layers.contains(&l))
                || ((layers.start == 0 || draft) && name == "embed.weight")
                || (last && matches!(name.as_str(), "head.weight" | "norm.weight"))
        };
        if needed {
            paths.insert(file.as_str().context("invalid shard")?);
        }
    }
    for p in paths {
        read_shard(&mut w, &hf.join(p), false)?;
    }
    Ok(w)
}

pub(super) fn read_shard(w: &mut Weights, path: &Path, draft: bool) -> Result<()> {
    let data = map(path)?;
    let size = u64::from_le_bytes(data.get(..8).context("short header")?.try_into()?) as usize;
    ensure!(size <= data.len() - 8);
    let start = 8 + size;
    let h: HashMap<String, serde_json::Value> = serde_json::from_slice(&data[8..start])?;
    for (name, v) in h {
        if name == "__metadata__" || draft != name.starts_with("mtp.") {
            continue;
        }
        let [a, b]: [usize; 2] = serde_json::from_value(v["data_offsets"].clone())?;
        ensure!(a <= b && b <= data.len() - start);
        let name = if draft {
            name.replacen("mtp.", "layers.", 1)
        } else {
            name
        };
        w.insert_original(
            name,
            data.clone(),
            start + a..start + b,
            serde_json::from_value(v["shape"].clone())?,
            v["dtype"].as_str().context("missing tensor dtype")?,
        )?;
    }
    Ok(())
}

// IQ4_NL and Q8_0 keep a block scale per 32 values. Split the mmap by
// whole rows, with no repacking or conversion of the full vocabulary.
fn read_engram(w: &mut Weights, path: &Path) -> Result<()> {
    read_engram_tables(w, path, super::engram::ROWS)
}

fn read_engram_tables(w: &mut Weights, path: &Path, rows: [usize; 2]) -> Result<()> {
    use candle_core::quantized::GgmlDType;
    let data = map(path)?;
    let h =
        Content::read(&mut Cursor::new(&data[..])).with_context(|| path.display().to_string())?;
    let joined = h.tensor_infos.get("per_layer_token_embd.weight");
    for (li, index) in ENGRAM_LAYERS.into_iter().enumerate() {
        let key = format!("blk.{index}.engram_embd.weight");
        let info = joined
            .or_else(|| h.tensor_infos.get(&key))
            .with_context(|| format!("missing {key} in {}", path.display()))?;
        let n = if joined.is_some() {
            rows[0] + rows[1]
        } else {
            rows[li]
        };
        ensure!(
            info.shape.dims() == [n, 256],
            "unexpected Engram dimensions for layer {index}"
        );
        let stride = match info.ggml_dtype {
            GgmlDType::IQ4_NL => 144,
            GgmlDType::Q8_0 => 272,
            other => anyhow::bail!("expected IQ4_NL or Q8_0 Engram, got {other:?}"),
        };
        let delta = if li == 1 && joined.is_some() {
            rows[0] * stride
        } else {
            0
        };
        let start = usize::try_from(
            h.tensor_data_offset
                .checked_add(info.offset)
                .context("invalid Engram offset")?,
        )?
        .checked_add(delta)
        .context("Engram offset overflow")?;
        w.insert_gguf(
            key,
            data.clone(),
            start,
            vec![rows[li], 256],
            info.ggml_dtype,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_layout_extends_with_depth() -> Result<()> {
        let mut text = serde_json::json!({
            "num_hidden_layers":43,
            "kv_source_layer_ids":[2,8,14,20],
            "index_source_layer_ids":[2,8,14,20,24,28,32,36,40],
            "engram_layer_ids":[1,14]
        });
        let w = Weights::default();
        validate_layout(&w, &text, 43)?;
        assert!(validate_layout(&w, &text, 44).is_err());
        text["index_source_layer_ids"][8] = serde_json::json!(41);
        assert!(validate_layout(&w, &text, 43).is_err());
        Ok(())
    }

    #[test]
    fn joined_iq4_nl_tables_use_packed_row_offsets() -> Result<()> {
        use candle_core::quantized::{ggml_file::qtensor_from_ggml, gguf_file, GgmlDType};
        let path = std::env::temp_dir().join(format!("{}.gguf", uuid::Uuid::new_v4()));
        let mut bytes = vec![1u8; 5 * 144];
        bytes[2 * 144..].fill(14);
        let table = qtensor_from_ggml(
            GgmlDType::IQ4_NL,
            &bytes,
            vec![5, 256],
            &candle_core::Device::Cpu,
        )?;
        gguf_file::write(
            &mut File::create(&path)?,
            &[],
            &[("per_layer_token_embd.weight", &table)],
        )?;
        let mut w = Weights::default();
        let result = read_engram_tables(&mut w, &path, [2, 3]);
        std::fs::remove_file(&path)?;
        result?;
        assert_eq!(w.packed_table(1, 2)?.unwrap().bytes(), &[1; 288]);
        assert_eq!(w.packed_table(14, 3)?.unwrap().bytes(), &[14; 432]);
        Ok(())
    }

    // A tiny mixed GGUF exercises the actual xInfer header/read-only mmap
    // path and the specialized attention.rs adapter without a full model.
    #[test]
    fn mixed_q1_0_expert_gguf_reaches_deepseek_loader() -> Result<()> {
        use candle_core::quantized::{ggml_file::qtensor_from_ggml, gguf_file, GgmlDType as G};
        use gguf_file::Value;
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir(&dir)?;
        let result = (|| -> Result<()> {
            let path = dir.join("mixed.gguf");
            let aux = dir.join("engram.gguf");
            // Layer zero does not require an Engram table. An existing file
            // selects the standalone auxiliary-file path in load_weights.
            File::create(&aux)?;
            let q1 = qtensor_from_ggml(
                G::Q1_0,
                &[0; 18],
                vec![1, 1, 128],
                &candle_core::Device::Cpu,
            )?;
            let iq1 = qtensor_from_ggml(
                G::IQ1_S,
                &[0; 50],
                vec![1, 1, 256],
                &candle_core::Device::Cpu,
            )?;
            gguf_file::write(
                &mut File::create(&path)?,
                &[
                    ("general.architecture", &Value::String("deepseek41".into())),
                    ("deepseek41.block_count", &Value::U32(1)),
                ],
                &[
                    ("blk.0.ffn_gate_exps.weight", &q1),
                    ("blk.0.ffn_up_exps.weight", &iq1),
                ],
            )?;
            let weights = load_weights(&path, &aux, 0..1, true, false)?;
            assert!(weights.gguf);
            assert_eq!(
                weights.metadata["general.architecture"].to_string()?,
                "deepseek41"
            );
            Ok(())
        })();
        std::fs::remove_dir_all(dir)?;
        result
    }

    #[test]
    fn numbered_shard_selects_only_its_quantization() -> Result<()> {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir(&dir)?;
        for q in ["IQ1_M", "IQ2_XXS"] {
            for i in 1..=5 {
                File::create(dir.join(format!("Coder-{q}-{i:05}-of-00006.gguf")))?;
            }
        }
        File::create(dir.join("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"))?;
        for q in ["IQ1_M", "IQ2_XXS"] {
            let parts = gguf_files(&dir.join(format!("Coder-{q}-00003-of-00006.gguf")))?;
            assert_eq!(parts.len(), 5);
            assert_eq!(parts[0], dir.join(format!("Coder-{q}-00001-of-00006.gguf")));
            assert_eq!(parts[4], dir.join(format!("Coder-{q}-00005-of-00006.gguf")));
        }
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    #[ignore = "set XINFER_TEST_GGUF, XINFER_TEST_NGRAM and XINFER_TEST_DSPARK"]
    fn auxiliary_gguf_layouts() -> Result<()> {
        let mut w = Weights::default();
        read_engram(&mut w, Path::new(&std::env::var("XINFER_TEST_NGRAM")?))?;
        let [a, b] = super::super::engram::ROWS;
        let first = w.packed_table(1, a)?.unwrap();
        let second = w.packed_table(14, b)?.unwrap();
        assert!(first.range.end <= second.range.start || second.range.end <= first.range.start);
        assert!(
            super::super::dspark::load(
                Path::new(&std::env::var("XINFER_TEST_DSPARK")?),
                super::super::test_gguf_depth()?
            )?
            .gguf
        );
        Ok(())
    }
}
