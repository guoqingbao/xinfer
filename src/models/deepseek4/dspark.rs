//! Flash 1017 DSpark-3 checkpoint handling. The trunk supplies the embedding and LM head.
use super::weights::map;
use anyhow::{ensure, Context, Result};
use attention_rs::deepseek_v4::decoder::{Weights, DSPARK_TAPS};
use candle_core::quantized::GgmlDType;
use std::{collections::BTreeSet, fs::File, path::Path};

fn check_targets(ids: [usize; DSPARK_TAPS], layers: usize) -> Result<()> {
    ensure!(
        layers >= DSPARK_TAPS && ids.into_iter().eq(layers - DSPARK_TAPS..layers),
        "DSpark targets {ids:?} do not match the final {DSPARK_TAPS} of {layers} layers"
    );
    Ok(())
}

pub(super) fn load(path: &Path, layers: usize) -> Result<Weights> {
    if path.is_file() {
        return gguf(path, layers);
    }
    if path.join("config.json").is_file() {
        let config: serde_json::Value =
            serde_json::from_reader(File::open(path.join("config.json"))?)?;
        if let Some(ids) = config["text_config"].get("dspark_target_layer_ids") {
            check_targets(serde_json::from_value(ids.clone())?, layers)?;
        }
    }
    let index: serde_json::Value =
        serde_json::from_reader(File::open(path.join("model.safetensors.index.json"))?)?;
    let files = index["weight_map"]
        .as_object()
        .context("no weight_map")?
        .iter()
        .filter(|(name, _)| name.starts_with("mtp."))
        .map(|(_, file)| file.as_str().context("invalid DSpark shard"))
        .collect::<Result<BTreeSet<_>>>()?;
    ensure!(!files.is_empty(), "no DSpark weights in {}", path.display());
    let mut w = Weights::default();
    for file in files {
        super::weights::read_shard(&mut w, &path.join(file), true)?;
    }
    Ok(w)
}

// This version of Candle rejects the GGML MXFP4 tag (39). Read the
// dflash directory separately, keeping the packed expert payloads mapped.
struct Header<'a>(&'a [u8]);
impl<'a> Header<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (bytes, tail) = self
            .0
            .split_at_checked(n)
            .context("truncated DSpark GGUF")?;
        self.0 = tail;
        Ok(bytes)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn size(&mut self) -> Result<usize> {
        Ok(usize::try_from(u64::from_le_bytes(
            self.take(8)?.try_into()?,
        ))?)
    }
    fn name(&mut self) -> Result<&'a str> {
        let size = self.size()?;
        Ok(std::str::from_utf8(self.take(size)?)?)
    }
    fn skip(&mut self, ty: u32) -> Result<()> {
        let (kind, count) = if ty == 9 {
            (self.u32()?, self.size()?)
        } else {
            (ty, 1)
        };
        let width = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                ensure!(count <= self.0.len() / 8);
                for _ in 0..count {
                    self.name()?;
                }
                return Ok(());
            }
            _ => anyhow::bail!("unsupported GGUF metadata type {kind}"),
        };
        self.take(count.checked_mul(width).context("invalid GGUF array")?)?;
        Ok(())
    }
}
fn gguf(path: &Path, layers: usize) -> Result<Weights> {
    let data = map(path)?;
    let mut h = Header(&data);
    ensure!(
        h.take(4)? == b"GGUF" && matches!(h.u32()?, 2 | 3),
        "expected a DSpark GGUF"
    );
    let count = h.size()?;
    let fields = h.size()?;
    ensure!((1..=4096).contains(&count) && fields <= 65536);
    let mut alignment = 32;
    let mut arch = false;
    for _ in 0..fields {
        let key = h.name()?;
        let ty = h.u32()?;
        match (key, ty) {
            ("general.architecture", 8) => arch = h.name()? == "dflash",
            ("general.alignment", 4) => alignment = h.u32()? as usize,
            ("dflash.block_count" | "dflash.expert_used_count", 4 | 5) => ensure!(h.u32()? == 3),
            ("dflash.block_size", 4 | 5) => ensure!(h.u32()? == 5),
            ("dflash.expert_count", 4 | 5) => ensure!(h.u32()? == 128),
            ("dflash.target_layers", 9) => {
                ensure!(matches!(h.u32()?, 4 | 5) && h.size()? == DSPARK_TAPS);
                let mut ids = [0; DSPARK_TAPS];
                for id in &mut ids {
                    *id = h.u32()? as usize;
                }
                check_targets(ids, layers)?;
            }
            _ => h.skip(ty)?,
        }
    }
    ensure!(arch && alignment.is_power_of_two(), "expected dflash GGUF");
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let name = h.name()?;
        let rank = h.u32()?;
        ensure!((1..=4).contains(&rank));
        let mut dims = (0..rank).map(|_| h.size()).collect::<Result<Vec<_>>>()?;
        dims.reverse();
        records.push((name, dims, h.u32()?, h.size()?));
    }
    let start = (data.len() - h.0.len())
        .checked_next_multiple_of(alignment)
        .context("invalid alignment")?;
    let mut w = Weights::default();
    w.gguf = true;
    for (name, dims, kind, offset) in records {
        let offset = start.checked_add(offset).context("invalid DSpark offset")?;
        let dtype = match kind {
            0 => GgmlDType::F32,
            1 => GgmlDType::F16,
            8 => GgmlDType::Q8_0,
            30 => GgmlDType::BF16,
            39 => {
                w.insert_mxfp4(name.into(), data.clone(), offset, dims)?;
                continue;
            }
            _ => anyhow::bail!("unsupported type {kind} for DSpark {name}"),
        };
        w.insert_gguf(name.into(), data.clone(), offset, dims, dtype)?;
    }
    Ok(w)
}

/// A poor streak triggers a short target-only probe. Compare elapsed time
/// per committed token and retry drafting periodically if the probe wins.
/// The scheduler invokes MTP for one active request at a time.
#[derive(Default)]
pub(super) struct Policy {
    request: Option<usize>,
    rounds: usize,
    accepted: usize,
    elapsed: std::time::Duration,
    probes: usize,
    plain: std::time::Duration,
    cooldown: usize,
}

impl Policy {
    pub fn enable(&mut self, request: usize) -> bool {
        if self.request != Some(request) {
            *self = Self {
                request: Some(request),
                ..Default::default()
            };
        }
        self.probes == 0 && self.cooldown == 0
    }

    pub fn observe(&mut self, elapsed: std::time::Duration, accepted: usize) {
        if self.cooldown > 0 {
            self.cooldown -= 1;
        } else if self.probes > 0 {
            self.plain += elapsed;
            self.probes -= 1;
            if self.probes == 0 {
                // Require a 10% advantage over speculation before backing off.
                if self.plain.as_secs_f64() * ((self.accepted + self.rounds) as f64)
                    < 0.9 * 4.0 * self.elapsed.as_secs_f64()
                {
                    self.cooldown = 16;
                }
                self.reset_window();
            }
        } else {
            self.rounds += 1;
            self.elapsed += elapsed;
            self.accepted += accepted;
            if self.rounds == 4 {
                if self.accepted < self.rounds {
                    self.probes = 4;
                } else {
                    self.reset_window();
                }
            }
        }
    }

    fn reset_window(&mut self) {
        self.rounds = 0;
        self.accepted = 0;
        self.elapsed = std::time::Duration::ZERO;
        self.plain = std::time::Duration::ZERO;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn targets_must_match_backbone_depth() -> Result<()> {
        check_targets([40, 41, 42], 43)?;
        assert!(check_targets([37, 38, 39], 43).is_err());
        assert!(check_targets([40, 42, 41], 43).is_err());
        assert!(check_targets([0, 1, 2], 2).is_err());
        Ok(())
    }

    #[test]
    fn slow_drafts_back_off_only_for_the_current_request() {
        let mut policy = Policy::default();
        for _ in 0..4 {
            assert!(policy.enable(1));
            policy.observe(Duration::from_millis(30), 0);
        }
        for _ in 0..20 {
            assert!(!policy.enable(1));
            policy.observe(Duration::from_millis(10), 0);
        }
        assert!(policy.enable(1));
        for _ in 0..4 {
            policy.observe(Duration::from_millis(30), 0);
        }
        assert!(!policy.enable(1));
        assert!(policy.enable(2));
    }
}
