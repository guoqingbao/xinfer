use super::{canonical, Adapter, Catalog, Projection, Weights};
use crate::utils::{config::EngineConfig, downloader::hub_api};
use candle_core::{bail, DType, Device, Error, Result, Tensor};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Peft {
    peft_type: String,
    r: usize,
    lora_alpha: f64,
    #[serde(default)]
    rank_pattern: BTreeMap<String, usize>,
    #[serde(default)]
    alpha_pattern: BTreeMap<String, f64>,
    #[serde(default)]
    use_rslora: bool,
    #[serde(default)]
    use_dora: bool,
    #[serde(default)]
    fan_in_fan_out: bool,
    #[serde(default)]
    lora_bias: bool,
    bias: Option<String>,
    modules_to_save: Option<Vec<String>>,
    alora_invocation_tokens: Option<Vec<u32>>,
}

fn pattern<T: Copy>(map: &BTreeMap<String, T>, key: &str, default: T) -> Result<T> {
    let mut found = None;
    for (pat, value) in map {
        if regex::Regex::new(&format!(r"(?:^|\.)({pat})$"))
            .map_err(Error::wrap)?
            .is_match(key)
        {
            if found.is_some() {
                bail!("Ambiguous PEFT pattern for {key}")
            }
            found = Some(*value);
        }
    }
    Ok(found.unwrap_or(default))
}

impl Peft {
    fn scale(&self, key: &str, rank: usize) -> Result<f64> {
        let expected = pattern(&self.rank_pattern, key, self.r)?;
        let alpha = pattern(&self.alpha_pattern, key, self.lora_alpha)?;
        if rank == 0 || rank != expected || !alpha.is_finite() {
            bail!("Invalid LoRA rank or scale for {key}: expected rank {expected}, got {rank}")
        }
        Ok(alpha
            / if self.use_rslora {
                (rank as f64).sqrt()
            } else {
                rank as f64
            })
    }
}

fn paths(source: &str, cfg: &EngineConfig) -> Result<(PathBuf, Vec<PathBuf>)> {
    let dir = Path::new(source);
    let repo = if dir.is_dir() {
        None
    } else {
        if dir.is_absolute() {
            bail!("Missing local LoRA directory")
        }
        Some(
            hub_api(true, cfg.hf_token.clone(), cfg.hf_token_path.clone())?
                .model(source.to_owned()),
        )
    };
    let file = |name: &str| -> Result<PathBuf> {
        if let Some(repo) = &repo {
            return repo.get(name).map_err(Error::wrap);
        }
        let path = dir.join(name).canonicalize()?;
        if cfg.lora.admin_dir.is_some() && !path.starts_with(dir.canonicalize()?) {
            bail!("Adapter file outside its directory")
        }
        Ok(path)
    };
    let config = file("adapter_config.json")?;
    let weights = if let Ok(single) = file("adapter_model.safetensors") {
        vec![single]
    } else {
        #[derive(Deserialize)]
        struct Index {
            weight_map: BTreeMap<String, String>,
        }
        let index: Index = serde_json::from_slice(&std::fs::read(file(
            "adapter_model.safetensors.index.json",
        )?)?)
        .map_err(Error::wrap)?;
        let mut files = Vec::new();
        for name in index.weight_map.into_values().collect::<BTreeSet<_>>() {
            if name.contains(['/', '\\']) || !name.ends_with(".safetensors") {
                bail!("Invalid adapter shard name")
            }
            files.push(file(&name)?)
        }
        files
    };
    Ok((config, weights))
}

impl Projection {
    fn prepare(
        &self,
        a: &Tensor,
        b: &Tensor,
        scale: f64,
        device: &Device,
        dtype: DType,
        interleaved_head_dim: Option<usize>,
    ) -> Result<Weights> {
        let (start, len) = self.input_range;
        let a = a.narrow(1, start, len)?.t()?.contiguous()?;
        // PEFT stores the two rotary halves separately. Match the GGUF
        // projection's paired rows once at load time, before sharding B.
        let b = if let Some(dim) = interleaved_head_dim {
            if dim == 0 || dim % 2 != 0 || self.output % dim != 0 {
                bail!(
                    "Invalid interleaved LoRA head width {dim} for {} rows",
                    self.output
                )
            }
            b.reshape((self.output / dim, 2, dim / 2, b.dim(1)?))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape(b.shape())?
        } else {
            b.clone()
        };
        let pieces = self
            .output_ranges
            .iter()
            .map(|&(start, len)| b.narrow(0, start, len))
            .collect::<Result<Vec<_>>>()?;
        let b = Tensor::cat(&pieces, 0)?.t()?.contiguous()?;
        // Apply the per-module scale once, before upload. The forward path only
        // needs the two local contiguous matrices, even for grouped Q/K/V.
        let b = b.to_dtype(DType::F32)?.affine(scale, 0.)?;
        Ok(Weights {
            a: a.to_dtype(dtype)?.to_device(device)?,
            b: b.to_dtype(dtype)?.to_device(device)?,
        })
    }
}

pub(super) fn load(catalog: &Catalog, source: &str, cfg: &EngineConfig) -> Result<Adapter> {
    let (config, files) = paths(source, cfg)?;
    let max_bytes = cfg.lora.max_bytes;
    let peft: Peft = serde_json::from_slice(&std::fs::read(config)?).map_err(Error::wrap)?;
    if peft.peft_type != "LORA"
        || peft.use_dora
        || peft.fan_in_fan_out
        || peft.lora_bias
        || peft.bias.as_deref().is_some_and(|b| b != "none")
        || peft.modules_to_save.as_ref().is_some_and(|m| !m.is_empty())
        || peft.alora_invocation_tokens.is_some()
    {
        bail!("Only additive, bias-free PEFT LoRA is supported")
    }
    // Validate the complete checkpoint on CPU. No partial adapter is published
    // and no device allocation takes place before enforcing the resident limit.
    let mut tensors = BTreeMap::new();
    for path in files {
        for (key, tensor) in candle_core::safetensors::load(path, &Device::Cpu)? {
            if !matches!(tensor.dtype(), DType::F32 | DType::BF16 | DType::F16)
                || !(key.ends_with(".lora_A.weight") || key.ends_with(".lora_B.weight"))
            {
                bail!("Unsupported LoRA tensor {key}")
            }
            if tensors.insert(key, tensor).is_some() {
                bail!("Duplicate LoRA tensor")
            }
        }
    }
    let mut bytes = 0u64;
    let mut pending = BTreeMap::new();
    for (key, a) in &tensors {
        let Some(path) = key.strip_suffix(".lora_A.weight") else {
            continue;
        };
        let Some(b) = tensors.get(&format!("{path}.lora_B.weight")) else {
            bail!("Missing LoRA B for {path}")
        };
        let target = canonical(path);
        let Some((site, spec)) = catalog.sites.get(target) else {
            bail!("Unsupported LoRA target {path}")
        };
        let (rank, input) = a.dims2()?;
        if input != spec.input || b.dims2()? != (spec.output, rank) {
            bail!(
                "LoRA shape mismatch for {path}: expected {} -> {}, got {:?} and {:?}",
                spec.input,
                spec.output,
                a.dims(),
                b.dims()
            )
        }
        let scale = peft.scale(path.strip_prefix("base_model.model.").unwrap_or(path), rank)?;
        let output: usize = spec.output_ranges.iter().map(|&(_, len)| len).sum();
        bytes += ((spec.input_range.1 + output) * rank * catalog.dtype.size_in_bytes()) as u64;
        let interleaved = catalog.interleaved_head_dim.filter(|_| {
            target.ends_with(".self_attn.q_proj") || target.ends_with(".self_attn.k_proj")
        });
        if pending
            .insert(site.0, (spec, a, b, scale, interleaved))
            .is_some()
        {
            bail!("Duplicate LoRA target {path}")
        }
    }
    if pending.is_empty() || pending.len() * 2 != tensors.len() {
        bail!("Expected nonempty, complete LoRA A/B pairs")
    }
    if bytes > max_bytes.saturating_sub(catalog.bytes) {
        bail!("LoRA adapter needs {bytes} additional bytes, exceeding --lora-max-bytes")
    }
    let mut weights: Vec<_> = (0..catalog.sites.len()).map(|_| None).collect();
    for (i, (spec, a, b, scale, interleaved)) in pending {
        weights[i] =
            Some(spec.prepare(a, b, scale, &catalog.device, catalog.dtype, interleaved)?);
    }
    Ok(Adapter { weights, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_uses_layer_overrides_and_rank_stabilization() -> Result<()> {
        let mut config: Peft = serde_json::from_str(
            r#"{"peft_type":"LORA","r":4,"lora_alpha":8,
                "rank_pattern":{"layers.1.self_attn.q_proj":16},
                "alpha_pattern":{"layers.1.self_attn.q_proj":12}}"#,
        )
        .map_err(Error::wrap)?;
        let q = "model.layers.1.self_attn.q_proj";
        assert_eq!(config.scale(q, 16)?, 0.75);
        assert_eq!(config.scale("model.layers.11.self_attn.q_proj", 4)?, 2.);
        assert!(config.scale(q, 4).is_err());
        config.use_rslora = true;
        assert_eq!(config.scale(q, 16)?, 3.);
        config.alpha_pattern.insert("q_proj".into(), 8.);
        assert!(config.scale(q, 16).is_err());
        Ok(())
    }
}
