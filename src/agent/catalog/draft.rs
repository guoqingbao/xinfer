//! Pair local draft checkpoints with their targets without loading weights.
use super::*;
use crate::models::dflash::DFlashModelConfig;
use std::sync::LazyLock;

#[derive(Default)]
pub(super) struct Shape {
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
}

#[derive(Serialize)]
pub(in crate::agent) struct Companion {
    pub id: String,
    name: String,
    pub path: PathBuf,
    bytes: u64,
    proposals: usize,
    pub devices: Vec<usize>,
}

// The generic "qwen3" model_type of a DFlash2 checkpoint describes its
// decoder, not its target. Several different Qwen generations share shapes.
pub(super) fn family(name: &str) -> Option<String> {
    static RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)qwen[-_ ]?(3[._][0-9]+|3[-_ ]?vl|4(?:[._][0-9]+)?)").unwrap()
    });
    Some(
        RE.captures(name)?
            .get(1)?
            .as_str()
            .to_lowercase()
            .replace('_', ".")
            .replace(['-', ' '], "")
            .replace("3.vl", "3vl"),
    )
}

pub(super) fn inspect(model: &mut Model, config: &Value) -> Result<()> {
    let value = &config["dflash_config"];
    if !model.arch.to_lowercase().contains("dflash") && !value.is_object() {
        return Ok(());
    }
    model.draft_kind = Some("DFlash");
    let cfg: DFlashModelConfig =
        serde_json::from_value(config.clone()).context("Incomplete draft configuration")?;
    ensure!(cfg.is_dflash2(), "Requires a DFlash2 checkpoint");
    model.draft_kind = Some("DFlash2");
    let selector = cfg
        .dflash_config
        .as_ref()
        .context("Incomplete draft configuration")?;
    ensure!(
        selector
            .selector_top_k
            .is_some_and(|k| (1..=32).contains(&k))
            && selector.selector_rank.is_some_and(|n| n > 0)
            && cfg.mask_token_id().is_some()
            && cfg.num_hidden_layers > 0
            && cfg.num_attention_heads > 0
            && cfg.num_key_value_heads > 0
            && cfg.num_attention_heads % cfg.num_key_value_heads == 0
            // Bound the allocation and arithmetic for inferred target layer IDs.
            && (selector.target_layer_ids.is_some() || (cfg.num_hidden_layers <= 1024
                && cfg.num_target_layers.is_some_and(|n| n.checked_mul(cfg.num_hidden_layers).is_some())))
            && cfg.block_size() > 1
            && cfg.block_size() < cfg.max_position_embeddings,
        "Incomplete draft configuration"
    );
    model.draft_family = [value, config]
        .iter()
        .find_map(|v| {
            [
                "target_model_name_or_path",
                "target_model",
                "base_model_name_or_path",
            ]
            .iter()
            .find_map(|key| family(v[*key].as_str()?))
        })
        .or_else(|| family(&model.name));
    model.draft_config = Some(cfg);
    Ok(())
}

fn compatible(m: &Model, draft: &Model) -> Option<usize> {
    let cfg = draft.draft_config.as_ref()?;
    let generation = draft.draft_family.as_deref()?;
    let target = if crate::utils::is_qwen4_arch_name(&m.arch) {
        "4"
    } else if m.arch.starts_with("Qwen3_5") {
        "3.5"
    } else if m.arch.starts_with("Qwen3VL") {
        "3vl"
    } else {
        return None;
    };
    if generation != family(&m.name).as_deref().unwrap_or(target)
        || generation.starts_with('4') != (target == "4")
        || (generation == "3vl") != (target == "3vl")
        || cfg.num_target_layers.is_some_and(|n| n != m.shape.layers)
        || m.shape.vocab == 0
        || m.shape.layers == 0
        || m.shape.hidden == 0
    {
        return None;
    }
    cfg.validate_target(m.shape.layers, m.shape.hidden, Some(m.shape.vocab), None)
        .ok()
}

pub(super) fn pair(
    models: &mut Vec<Model>,
    gpus: &[Gpu],
    ranks: &[usize],
    active: bool,
    managed: bool,
) {
    let mut drafts = Vec::new();
    models.retain_mut(|m| {
        if m.draft_kind.is_some() && m.reason.is_none() {
            drafts.push(std::mem::take(m));
            false
        } else {
            true
        }
    });
    drafts.sort_by(|a, b| a.name.cmp(&b.name).then(a.path.cmp(&b.path)));
    let mut paired = HashSet::new();
    for m in models.iter_mut().filter(|m| m.supported || m.current) {
        for d in &drafts {
            let Some(proposals) = compatible(m, d) else {
                continue;
            };
            paired.insert(d.id.clone());
            // Selector codebooks are stored as FP32 on CUDA, and the draft is
            // replicated per rank. Include that expansion in capacity planning.
            let cfg = d.draft_config.as_ref().unwrap();
            let rank = cfg
                .dflash_config
                .as_ref()
                .and_then(|c| c.selector_rank)
                .unwrap_or_default();
            let extra = if cfg!(feature = "cuda") {
                (rank as u64)
                    .saturating_mul(cfg.vocab_size as u64)
                    .saturating_mul(4)
            } else {
                0
            };
            let bytes = d.gpu_bytes.saturating_add(extra);
            let devices = if !managed {
                vec![]
            } else if m.current {
                if !active && gpu::can_add_draft(gpus, ranks, bytes) {
                    ranks.to_vec()
                } else {
                    vec![]
                }
            } else {
                gpu::plan_with_draft(m, gpus, true, bytes).unwrap_or_default()
            };
            m.drafts.push(Companion {
                id: d.id.clone(),
                name: d.name.clone(),
                path: d.path.clone(),
                bytes: d.bytes,
                proposals,
                devices,
            });
        }
    }
    // Unpaired and legacy drafts are still discoverable, never standalone switch targets.
    for mut draft in drafts {
        if !paired.contains(&draft.id) {
            draft.reason = Some("No matching target in the library".into());
            models.push(draft);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint(root: &Path, name: &str, config: Value, target: bool) -> Result<PathBuf> {
        let path = root.join(name);
        fs::create_dir_all(&path)?;
        fs::write(path.join("config.json"), config.to_string())?;
        fs::write(path.join("model.safetensors"), [1; 128])?;
        if target {
            fs::write(path.join("tokenizer.json"), "{}")?;
        }
        Ok(path.canonicalize()?)
    }
    fn target(arch: &str) -> Value {
        json!({"architectures":[arch],"text_config":{"num_attention_heads":16,"hidden_size":2048,"num_hidden_layers":40,"vocab_size":248320}})
    }
    fn config() -> Value {
        json!({"architectures":["DFlash2DraftModel"],"model_type":"qwen3","num_target_layers":null,"num_hidden_layers":5,"hidden_size":2048,"intermediate_size":6144,"num_attention_heads":16,"num_key_value_heads":2,"rms_norm_eps":1e-6,"vocab_size":248320,"max_position_embeddings":1048576,"block_size":8,"dflash_config":{"target_layer_ids":[19,23,27,31,35],"mask_token_id":248077,"selector_rank":256,"selector_top_k":16}})
    }

    #[test]
    fn dflash_pairs_by_family_and_shape_across_local_and_hub_folders() -> Result<()> {
        let root = std::env::temp_dir().join(uuid());
        let current = checkpoint(
            &root,
            "Qwen4-35B-A3B-FP8",
            target("Qwen4MoeForConditionalGeneration"),
            true,
        )?;
        checkpoint(
            &root,
            "Qwen3.5-35B-A3B",
            target("Qwen3_5MoeForConditionalGeneration"),
            true,
        )?;
        checkpoint(
            &root,
            "Qwen3.6-35B-A3B",
            target("Qwen3_5MoeForConditionalGeneration"),
            true,
        )?;
        checkpoint(
            &root,
            "Qwen3.8-27B",
            target("Qwen3_5ForConditionalGeneration"),
            true,
        )?;
        checkpoint(&root, "Qwen3.8-27B-DFlash2", config(), false)?;
        checkpoint(&root, "Qwen4-35B-A3B-Dflash2", config(), false)?;
        checkpoint(
            &root,
            "models--lab--Qwen3.5-35B-A3B-DFlash2/snapshots/abc",
            config(),
            false,
        )?;
        let (mut models, _) = discover::scan(vec![root.clone()]);
        for model in &mut models {
            model.current = model.path == current;
        }
        pair(
            &mut models,
            &[gpu::test_device(2, 80 << 30)],
            &[2],
            false,
            true,
        );
        assert_eq!(models.len(), 4);
        let q38 = models.iter().find(|m| m.name == "Qwen3.8-27B").unwrap();
        assert_eq!(q38.drafts.len(), 1);
        assert_eq!(q38.drafts[0].name, "Qwen3.8-27B-DFlash2");
        let q4 = models.iter().find(|m| m.current).unwrap();
        assert_eq!(q4.drafts.len(), 1);
        assert_eq!(q4.drafts[0].devices, [2]);
        assert_eq!(q4.drafts[0].proposals, 7);
        assert_eq!(q4.drafts[0].name, "Qwen4-35B-A3B-Dflash2");
        assert_eq!(
            models
                .iter()
                .find(|m| m.name.starts_with("Qwen3.5"))
                .unwrap()
                .drafts[0]
                .name,
            "lab/Qwen3.5-35B-A3B-DFlash2"
        );
        assert!(models
            .iter()
            .find(|m| m.name.starts_with("Qwen3.6"))
            .unwrap()
            .drafts
            .is_empty());
        for (active, free, enabled) in [
            (false, 80 << 30, true),
            (true, 80 << 30, false),
            (false, 1, false),
        ] {
            let (mut models, _) = discover::scan_current(vec![], Some(current.clone()), None);
            let m = models.iter_mut().find(|m| m.path == current).unwrap();
            m.current = true;
            pair(
                &mut models,
                &[gpu::test_device(2, free)],
                &[2],
                active,
                true,
            );
            let draft = &models.iter().find(|m| m.current).unwrap().drafts[0];
            assert_eq!(!draft.devices.is_empty(), enabled);
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn dflash_rejects_legacy_missing_and_mismatched_drafts() -> Result<()> {
        let root = std::env::temp_dir().join(uuid());
        checkpoint(
            &root,
            "Qwen4",
            target("Qwen4MoeForConditionalGeneration"),
            true,
        )?;
        for (field, val) in [
            ("num_target_layers", 41),
            ("hidden_size", 5120),
            ("vocab_size", 200000),
        ] {
            let mut cfg = config();
            cfg[field] = json!(val);
            checkpoint(&root, &format!("Qwen4-{field}"), cfg, false)?;
        }
        let mut legacy = config();
        legacy["architectures"] = json!(["DFlashDraftModel"]);
        legacy["dflash_config"]["selector_top_k"] = Value::Null;
        checkpoint(&root, "Qwen4-legacy", legacy, false)?;
        let missing = checkpoint(&root, "Qwen4-incomplete", config(), false)?;
        fs::remove_file(missing.join("model.safetensors"))?;
        let (mut models, _) = discover::scan(vec![root.clone()]);
        pair(
            &mut models,
            &[gpu::test_device(0, 80 << 30)],
            &[0],
            false,
            true,
        );
        assert_eq!(models.len(), 6);
        assert!(models.iter().all(|m| m.drafts.is_empty()));
        assert_eq!(models.iter().filter(|m| m.supported).count(), 1);
        assert!(models
            .iter()
            .any(|m| m.reason.as_deref() == Some("Requires a DFlash2 checkpoint")));
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
