//! V4.1 stores Engram separately, including in the original six-way split.
use super::*;
use crate::models::deepseek4;
use std::io::Seek;

// Inspect the small tensor directory without mapping the 100+ GiB table.
fn check_engram(path: &Path) -> Result<()> {
    let mut r = BufReader::new(fs::File::open(path)?);
    let h = header(&mut r)?;
    ensure!(
        matches!(h.tensors, 1 | 2) && h.alignment.is_power_of_two(),
        "Invalid Engram header"
    );
    let mut rows = deepseek4::ENGRAM_ROWS;
    let mut end = 0;
    for _ in 0..h.tensors {
        let n = match string(&mut r)?.as_str() {
            "per_layer_token_embd.weight" if h.tensors == 1 => rows.iter().sum(),
            "blk.1.engram_embd.weight" if h.tensors == 2 => std::mem::take(&mut rows[0]),
            "blk.14.engram_embd.weight" if h.tensors == 2 => std::mem::take(&mut rows[1]),
            _ => anyhow::bail!("Invalid Engram tensor"),
        };
        ensure!(
            n != 0 && u32le(&mut r)? == 2 && u64le(&mut r)? == 256 && u64le(&mut r)? == n as u64,
            "Invalid Engram shape"
        );
        let stride = match u32le(&mut r)? {
            20 => 144, // IQ4_NL
            8 => 272,  // Q8_0
            _ => anyhow::bail!("Invalid Engram type"),
        };
        end = end.max(u64le(&mut r)?.saturating_add(n as u64 * stride));
    }
    let start = r.stream_position()?.next_multiple_of(h.alignment);
    ensure!(
        r.get_ref().metadata()?.len() >= start.saturating_add(end),
        "Truncated Engram table"
    );
    Ok(())
}

pub(super) fn pair(m: &mut Model, aux: &[PathBuf]) -> Result<()> {
    // The original 1017 Engram has no revision in its filename. Newer
    // exports put the release number in both companion names.
    let revision = |name: &str| {
        name.split('-')
            .find(|s| s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|s| s.parse::<u32>().ok())
    };
    let release = revision(&m.name);
    let mut tables = vec![];
    let mut drafts = vec![];
    for path in aux {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        if revision(&name).is_some_and(|v| Some(v) != release)
            || (name.starts_with("deepseek-v4.1-flash-engram-")
                && release.is_some_and(|v| v != 1017))
        {
            continue;
        }
        if file_size(path).is_none() || name.contains("-ngram-") {
            continue;
        }
        if name.starts_with("dspark") {
            if deepseek4::check_dspark(path, m.shape.layers).is_ok() {
                drafts.push(path);
            }
        } else if check_engram(path).is_ok() {
            tables.push(path);
        }
    }
    if tables.is_empty() && m.shards.len() == 6 && check_engram(&m.shards[5]).is_ok() {
        tables.push(&m.shards[5]);
    }
    ensure!(!tables.is_empty(), "Missing or invalid DeepSeek Engram");
    ensure!(tables.len() == 1, "Multiple matching DeepSeek Engram files");
    m.engram = Some(tables[0].clone());
    if let [draft] = drafts.as_slice() {
        m.dspark = Some((*draft).clone());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn string(buf: &mut Vec<u8>, key: &str) {
        buf.extend((key.len() as u64).to_le_bytes());
        buf.extend(key.as_bytes());
    }

    fn fixture(tensors: u64, arch: &str, fields: &[(&str, u32)]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(tensors.to_le_bytes());
        b.extend((fields.len() as u64 + 1).to_le_bytes());
        string(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        string(&mut b, arch);
        for (key, n) in fields {
            string(&mut b, key);
            b.extend(4u32.to_le_bytes());
            b.extend(n.to_le_bytes());
        }
        b
    }

    #[test]
    fn split_backbone_requires_every_shard_and_matching_engram() -> Result<()> {
        let dir = std::env::temp_dir().canonicalize()?.join(uuid());
        fs::create_dir(&dir)?;
        let shard = |n| {
            dir.join(format!(
                "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-{n:05}-of-00006.gguf"
            ))
        };
        let scan_one = || {
            let (mut models, _) = scan(vec![dir.clone()]);
            assert_eq!(models.len(), 1);
            models.pop().unwrap()
        };
        for i in 0..5 {
            let mut data = fixture(
                if i == 0 { 0 } else { 3 },
                "deepseek41",
                &[
                    ("general.file_type", 31),
                    ("deepseek41.attention.head_count", 64),
                    ("deepseek41.block_count", 40),
                    ("split.count", 6),
                    ("split.no", i),
                    ("split.tensors.count", 13),
                    ("deepseek41.expert_count", 2),
                    ("deepseek41.expert_used_count", 1),
                ],
            );
            if i != 0 {
                for role in ["gate", "up", "down"] {
                    string(&mut data, &format!("blk.{i}.ffn_{role}_exps.weight"));
                    data.extend(3u32.to_le_bytes());
                    for n in [256u64, 1, 2] {
                        data.extend(n.to_le_bytes());
                    }
                    data.extend(19u32.to_le_bytes());
                    data.extend(0u64.to_le_bytes());
                }
            }
            fs::write(shard(i + 1), data)?;
        }
        assert_eq!(
            scan_one().reason.as_deref(),
            Some("Missing or invalid DeepSeek Engram")
        );
        let table = dir.join("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf");
        let mut b = fixture(1, "deepseek41", &[]);
        string(&mut b, "per_layer_token_embd.weight");
        let rows = deepseek4::ENGRAM_ROWS.iter().sum::<usize>() as u64;
        b.extend(2u32.to_le_bytes());
        b.extend(256u64.to_le_bytes());
        b.extend(rows.to_le_bytes());
        b.extend(20u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        fs::write(&table, &b)?;
        assert!(!scan_one().supported);
        // Only the directory is read. Use a sparse file for the packed rows.
        fs::OpenOptions::new()
            .write(true)
            .open(&table)?
            .set_len((b.len() as u64).next_multiple_of(32) + 144 * rows)?;
        let draft = dir.join("dspark-DeepSeek-V4.1-Flash-1017-MXFP4.gguf");
        let mut d = fixture(1, "dflash", &[("dflash.block_count", 3)]);
        string(&mut d, "blk.0.attn_norm.weight");
        d.extend(1u32.to_le_bytes());
        d.extend(1u64.to_le_bytes());
        d.extend(0u32.to_le_bytes());
        d.extend(0u64.to_le_bytes());
        d.resize(d.len().next_multiple_of(32) + 4, 0);
        fs::write(&draft, d)?;
        let model = scan_one();
        assert!(model.supported, "{:?}", model.reason);
        assert_eq!(model.shards, (1..=5).map(shard).collect::<Vec<_>>());
        assert_eq!(model.engram, Some(table.clone()));
        assert_eq!(model.dspark, Some(draft.clone()));
        assert_eq!(model.format, "GGUF · IQ1_M");
        let id = model.id;
        fs::rename(
            &draft,
            dir.join("dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"),
        )?;
        let plain = scan_one();
        assert!(plain.supported && plain.dspark.is_none());
        assert_ne!(plain.id, id);
        fs::copy(shard(2), shard(3))?;
        assert_eq!(scan_one().reason.as_deref(), Some("Invalid GGUF shard"));
        fs::remove_file(shard(3))?;
        assert_eq!(scan_one().reason.as_deref(), Some("Missing GGUF shard"));
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    #[ignore = "set XINFER_TEST_DEEPSEEK_GGUF to a local 1017 folder with Engram and DSpark"]
    fn local_deepseek_switch() -> Result<()> {
        let root = PathBuf::from(std::env::var("XINFER_TEST_DEEPSEEK_GGUF")?);
        let (models, _) = scan(vec![root]);
        let mut m = models
            .into_iter()
            .find(|m| m.name.ends_with("IQ1_M"))
            .unwrap();
        assert!(m.supported, "{:?}", m.reason);
        assert_eq!(m.shards.len(), 5);
        assert!(m.engram.is_some() && m.dspark.is_some());
        let (active, _) = scan_current(vec![], Some(m.path.clone()), m.engram.clone());
        let current = active.iter().find(|a| a.path == m.path).unwrap();
        assert!(current.supported, "{:?}", current.reason);
        assert_eq!(current.shards, m.shards);
        placement(
            &mut m,
            &[gpu::test_device(0, 75 << 30)],
            true,
            Some(350 << 30),
        );
        let plan = m.offload.as_ref().context("Missing expert bank")?;
        assert!(plan.automatic);
        assert_eq!(plan.devices, [0]);
        println!("{}", serde_json::to_string(&m)?);
        let selected = selection::Request {
            source: m.path.to_str().unwrap(),
            engram: m.engram.as_ref().unwrap().to_str(),
            draft: m.dspark.as_ref().unwrap().to_str(),
            native_loader: true,
            ..Default::default()
        }
        .resolve()?
        .unwrap();
        assert_eq!(selected.paths.filenames, m.shards);
        assert_eq!(selected.engram, m.engram);
        assert_eq!(selected.draft, m.dspark);
        Ok(())
    }
}
