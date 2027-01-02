//! Model-switch planning. Only the FFN/expert bank can move off the GPU.
//! The launcher receives a validated cache size, not a fraction of the GGUF file.
use super::*;
use std::collections::BTreeMap;

pub(in crate::agent) const ENV: &str = if cfg!(feature = "metal") {
    "XINFER_METAL_DISK_CACHE_MB"
} else {
    crate::utils::env::MOE_OFFLOAD_ENV
};
const MIB: u64 = 1 << 20;
const GIB: u64 = 1024 * MIB;

#[derive(Default)]
pub(super) struct Weights {
    // Numeric block order matches disk::Plan::build. One expert means dense.
    pub layers: Vec<u64>,
    pub experts: u64,
    pub topk: u64,
    pub staging: u64,
    pub automatic: bool,
}

#[derive(Serialize, Debug)]
struct Choice {
    // Cache MiB for disk or dense offload, slots per layer for CUDA MoE.
    value: u64,
    gpu_bytes: u64,
}

#[derive(Serialize, Debug)]
pub(in crate::agent) struct Plan {
    backend: &'static str,
    pub cpu_dense: bool,
    pub automatic: bool,
    pub devices: Vec<usize>,
    available: u64,
    bank_bytes: u64,
    host_available: Option<u64>,
    host_short: bool,
    minimum_gpu: u64,
    choices: Vec<Choice>,
    #[serde(skip)]
    experts: u64,
}

impl Plan {
    pub(in crate::agent) fn resolve(&self, value: u64) -> Result<String> {
        ensure!(
            self.choices.iter().any(|c| c.value == value),
            "Offload budget no longer fits. Refresh the library."
        );
        if self.backend == "disk" || self.cpu_dense {
            Ok(value.to_string())
        } else {
            // CUDA rounds up to whole slots. Use the midpoint of the slot
            // interval so an f32 round trip cannot allocate an extra expert.
            Ok(((value as f64 - 0.5) / self.experts as f64).to_string())
        }
    }
}

impl Weights {
    fn kept_dense(&self, budget: u64) -> u64 {
        self.layers.iter().fold(
            0,
            |used, &n| {
                if n <= budget - used {
                    used + n
                } else {
                    used
                }
            },
        )
    }

    pub(super) fn resident(&self, total: u64) -> Option<u64> {
        if self.automatic {
            return None;
        }
        let dense = self.experts == 1 && cfg!(feature = "cuda");
        let raw = std::env::var(if dense {
            crate::utils::env::CUDA_FFN_CACHE_ENV
        } else {
            ENV
        })
        .ok()?;
        let bank = self
            .layers
            .iter()
            .try_fold(0u64, |a, b| a.checked_add(*b))?;
        if bank == 0 || bank >= total || !(1..=4096).contains(&self.experts) {
            return None;
        }
        let kept = if cfg!(feature = "metal") || dense {
            let budget = raw.parse::<u64>().ok()?.checked_mul(MIB)?.min(bank);
            if self.experts == 1 {
                self.kept_dense(budget)
            } else {
                let slots = self.experts as u128 * budget as u128 / bank as u128;
                (bank as u128 * slots).div_ceil(self.experts as u128) as u64
            }
        } else {
            let rate = raw.trim().parse::<f32>().ok()?;
            let slots = ((rate * self.experts as f32).ceil() as u64).max(self.topk);
            if !(rate > 0. && rate < 1.) || slots >= self.experts {
                return None;
            }
            (bank as u128 * slots as u128).div_ceil(self.experts as u128) as u64
        };
        (kept < bank).then_some(total - bank + kept)
    }

    fn choices(&self, disk: bool, fixed: u64, bank: u64) -> Vec<Choice> {
        let mut choices = vec![];
        if self.experts == 1 {
            // Make the slider snap to whole layers. For mixed sizes, replay
            // the same first-fit policy as the disk loader at each boundary.
            let mut prefix = 0u64;
            for &size in &self.layers {
                prefix += size;
                let value = prefix.div_ceil(MIB);
                let kept = self.kept_dense(value.saturating_mul(MIB));
                if kept >= bank.div_ceil(5) && kept < bank {
                    choices.push(Choice {
                        value,
                        gpu_bytes: fixed + kept,
                    });
                }
            }
        } else {
            // Leave at least one decode step and 10% of the expert bank resident.
            for slots in self.topk.max(self.experts.div_ceil(10))..self.experts {
                let bytes = (bank as u128 * slots as u128).div_ceil(self.experts as u128) as u64;
                let value = if disk { bytes.div_ceil(MIB) } else { slots };
                let actual = if disk {
                    (self.experts as u128 * value as u128 * MIB as u128 / bank as u128) as u64
                } else {
                    slots
                };
                if actual < self.experts {
                    choices.push(Choice {
                        value,
                        gpu_bytes: fixed
                            + (bank as u128 * actual as u128).div_ceil(self.experts as u128) as u64,
                    });
                }
            }
        }
        choices.dedup_by_key(|c| c.value);
        choices
    }

    pub(super) fn plan(&self, model: &Model, cards: &[Gpu], host: Option<u64>) -> Option<Plan> {
        let bank = self
            .layers
            .iter()
            .try_fold(0u64, |a, b| a.checked_add(*b))?;
        if bank == 0
            || bank >= model.gpu_bytes
            || !(1..=4096).contains(&self.experts)
            || self.topk == 0
            || self.topk > self.experts
        {
            return None;
        }
        let disk = host.is_none();
        // Models with a native cache allocate the remaining VRAM to experts
        // themselves. Check the minimum route and companion overhead with
        // the same host, staging, reserve and device rules as slider plans.
        let automatic = self.automatic;
        let mut choices = if automatic {
            let route = (bank as u128 * self.topk as u128).div_ceil(self.experts as u128) as u64;
            vec![Choice {
                value: 0,
                gpu_bytes: model.gpu_bytes - bank + route,
            }]
        } else {
            self.choices(disk, model.gpu_bytes - bank, bank)
        };
        if choices.is_empty() {
            return None;
        }
        let largest = self.layers.iter().copied().max()?;
        let staging = self.staging.max(largest);
        let cpu_dense = !disk && self.experts == 1;
        // Dense CUDA layers use pinned RAM only for the streamed portion.
        // MoE keeps a complete host bank, including all GPU-cached experts.
        let minimum_gpu = choices[0].gpu_bytes;
        if let Some(free) = host {
            choices.retain(|c| {
                let pinned = if cpu_dense {
                    model.gpu_bytes - c.gpu_bytes
                } else {
                    bank
                };
                free.saturating_sub(pinned) >= largest.saturating_add(2 * GIB)
            });
        }
        let mut plan = Plan {
            automatic,
            cpu_dense,
            backend: if disk { "disk" } else { "cpu" },
            available: 0,
            devices: vec![],
            bank_bytes: bank,
            host_available: host,
            host_short: choices.is_empty(),
            minimum_gpu: choices.first().map_or(minimum_gpu, |c| c.gpu_bytes),
            choices: vec![],
            experts: self.experts,
        };
        if plan.host_short {
            return Some(plan);
        }
        for ranks in 1..=cards.len() {
            if !gpu::valid_ranks(model, ranks) || ((disk || cpu_dense || automatic) && ranks != 1) {
                continue;
            }
            let fits = |g: &Gpu, bytes: u64| {
                let shard = bytes.div_ceil(ranks as u64);
                g.budget()
                    >= gpu::with_reserve(shard).saturating_add(staging.div_ceil(ranks as u64))
            };
            let mut candidates: Vec<_> = cards
                .iter()
                .filter(|g| g.supports_offload(&model.format) && fits(g, choices[0].gpu_bytes))
                .collect();
            if candidates.len() < ranks {
                continue;
            }
            candidates.sort_by_key(|g| (std::cmp::Reverse(g.budget()), !g.active, g.id));
            candidates.truncate(ranks);
            choices.retain(|c| candidates.iter().all(|g| fits(g, c.gpu_bytes)));
            plan.available = candidates
                .iter()
                .map(|g| g.budget())
                .min()?
                .saturating_mul(ranks as u64);
            plan.devices = candidates.iter().map(|g| g.id).collect();
            plan.devices.sort_unstable();
            plan.choices = choices;
            break;
        }
        Some(plan)
    }
}

// Header-only inspection. Exclude shared experts, routers, draft layers and
// auxiliary embeddings. Unknown layouts retain the normal resident path.
#[derive(Default)]
pub(super) struct Banks {
    dense: BTreeMap<u64, [u64; 3]>,
    routed: BTreeMap<u64, [u64; 3]>,
    // Mixed GGUF formats cannot share a staging tensor across every layer.
    // Group identical (bank, projection, type, shape) allocations once.
    scratch: BTreeMap<(bool, usize, u32, u64, u64), u64>,
    pub experts: u64,
    pub topk: u64,
}

impl Banks {
    pub fn experts(experts: usize, topk: usize) -> Option<Self> {
        (experts > 1 && topk > 0 && topk < experts).then(|| Self {
            experts: experts as u64,
            topk: topk as u64,
            ..Default::default()
        })
    }

    pub fn safetensor(&mut self, name: &str, bytes: u64) -> Option<()> {
        let Some((prefix, suffix)) = name.split_once(".experts.") else {
            return Some(());
        };
        let Some((_, layer)) = prefix.rsplit_once(".layers.") else {
            return Some(());
        };
        let part = suffix
            .split('.')
            .find(|key| !key.bytes().all(|b| b.is_ascii_digit()))?;
        let row = self
            .routed
            .entry(layer.split('.').next()?.parse().ok()?)
            .or_default();
        let role = match part {
            "gate_proj" | "w1" => 0,
            "up_proj" | "w3" => 1,
            "down_proj" | "w2" => 2,
            "gate_up_proj" | "gate_up_proj_bias" => {
                row[0] = row[0].checked_add(bytes / 2)?;
                row[1] = row[1].checked_add(bytes - bytes / 2)?;
                return Some(());
            }
            _ => return Some(()),
        };
        row[role] = row[role].checked_add(bytes)?;
        Some(())
    }

    pub fn gguf_tensor(&mut self, name: &str, dims: &[u64], ty: u32) -> Option<()> {
        use candle_core::quantized::GgmlDType::*;
        let Some((index, part)) = name.strip_prefix("blk.").and_then(|s| s.split_once('.')) else {
            return Some(());
        };
        let (moe, role) = match part {
            "ffn_gate.weight" => (false, 0),
            "ffn_up.weight" => (false, 1),
            "ffn_down.weight" => (false, 2),
            "ffn_gate_exps.weight" => (true, 0),
            "ffn_up_exps.weight" => (true, 1),
            "ffn_down_exps.weight" => (true, 2),
            "ffn_gate_up_exps.weight" if cfg!(feature = "metal") => (true, 3),
            "ffn_gate_up_exps.weight" => return None,
            _ => return Some(()),
        };
        let dtype = [
            Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2K, Q3K, Q4K, Q5K, Q6K, Q8K, IQ2_XXS, IQ2_XS,
            IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0,
            Q2_0, F8_E4M3, PTQ1_0,
        ]
        .into_iter()
        .find(|t| t.to_u32() == ty)?;
        if dims.len() != 2 + usize::from(moe)
            || dims.contains(&0)
            || dims[0] % dtype.block_size() as u64 != 0
            || (moe
                && (dims[2] != self.experts
                    || !crate::models::layers::moe::moe_gemm_gguf_supports(dtype)))
        {
            return None;
        }
        let bytes = dims
            .iter()
            .try_fold(1u64, |a, b| a.checked_mul(*b))?
            .checked_div(dtype.block_size() as u64)?
            .checked_mul(dtype.type_size() as u64)?;
        self.scratch
            .insert((moe, role, ty, dims[0], dims[1]), bytes);
        let bank = if moe {
            &mut self.routed
        } else {
            &mut self.dense
        };
        let row = bank.entry(index.parse().ok()?).or_default();
        if role == 3 {
            if row[0] != 0 || row[1] != 0 {
                return None;
            }
            row[0] = bytes / 2;
            row[1] = bytes / 2;
        } else {
            if row[role] != 0 {
                return None;
            }
            row[role] = bytes;
        }
        Some(())
    }

    pub fn finish(self, layers: usize) -> Option<Weights> {
        let (rows, experts, topk) = if !self.routed.is_empty() {
            (self.routed, self.experts, self.topk)
        } else {
            (self.dense, 1, 1)
        };
        if rows.is_empty() || rows.len() > 4096 {
            return None;
        }
        let layers = rows
            .into_iter()
            .filter(|(i, _)| *i < layers as u64)
            .map(|(_, parts)| {
                if parts.contains(&0) {
                    None
                } else {
                    parts.into_iter().try_fold(0u64, u64::checked_add)
                }
            })
            .collect::<Option<Vec<_>>>()?;
        let staging = self
            .scratch
            .into_iter()
            .filter(|((routed, ..), _)| *routed == (experts > 1))
            .try_fold(0u64, |sum, (_, n)| sum.checked_add(n))?;
        Some(Weights {
            staging,
            automatic: false,
            layers,
            experts,
            topk,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_requires_full_host_bank_and_round_trips_slot_count() {
        let weights = Weights {
            layers: vec![GIB; 16],
            experts: 64,
            topk: 8,
            ..Default::default()
        };
        let model = Model {
            gpu_bytes: 20 * GIB,
            ..Default::default()
        };
        let cards = [gpu::test_device(2, 10 * GIB)];
        assert!(
            weights
                .plan(&model, &cards, Some(18 * GIB))
                .unwrap()
                .host_short
        );
        let plan = weights.plan(&model, &cards, Some(19 * GIB)).unwrap();
        assert_eq!(plan.devices, [2]);
        assert!(plan.resolve(7).is_err());
        assert!(plan.resolve(13).is_err());
        for slots in 8..=12 {
            let rate = plan.resolve(slots).unwrap().parse::<f32>().unwrap();
            assert_eq!((rate * 64.).ceil() as u64, slots);
        }
    }

    #[test]
    fn automatic_cache_requires_a_full_host_bank_and_space_for_one_route() {
        let weights = Weights {
            layers: vec![GIB; 16],
            experts: 64,
            topk: 8,
            staging: 3 * GIB,
            automatic: true,
        };
        let model = Model {
            gpu_bytes: 20 * GIB,
            ..Default::default()
        };
        let plan = |gpu: u64, host: u64| {
            weights
                .plan(&model, &[gpu::test_device(2, gpu * GIB)], Some(host * GIB))
                .unwrap()
        };
        assert!(plan(11, 18).host_short);
        assert!(plan(10, 19).devices.is_empty());
        // 4 GiB fixed + 2 GiB route + 2 GiB reserve + 3 GiB staging.
        let ready = plan(11, 19);
        assert!(ready.automatic);
        assert_eq!(ready.devices, [2]);
        assert_eq!(ready.choices.len(), 1);
        assert_eq!(ready.choices[0].value, 0);
        assert_eq!(ready.minimum_gpu, 6 * GIB);
    }

    #[test]
    fn dense_cpu_ram_limits_the_lower_end_of_the_slider() {
        let weights = Weights {
            layers: vec![GIB; 10],
            experts: 1,
            topk: 1,
            ..Default::default()
        };
        let model = Model {
            gpu_bytes: 14 * GIB,
            ..Default::default()
        };
        let plan = weights
            .plan(&model, &[gpu::test_device(0, 13 * GIB)], Some(8 * GIB))
            .unwrap();
        assert!(plan.cpu_dense);
        assert_eq!(plan.choices.len(), 2);
        assert_eq!(plan.resolve(5120).unwrap(), "5120");
        assert!(plan.resolve(4096).is_err());
        assert!(plan.resolve(7168).is_err());
    }

    #[test]
    fn bank_uses_numeric_order_and_excludes_shared_experts_and_draft_layers() {
        let mut banks = Banks::experts(64, 8).unwrap();
        for layer in [10, 1, 11] {
            for part in [
                "experts.gate_up_proj",
                "experts.down_proj",
                "shared_experts.gate_proj",
            ] {
                banks
                    .safetensor(
                        &format!("model.layers.{layer}.mlp.{part}.weight"),
                        layer * 10,
                    )
                    .unwrap();
            }
        }
        assert_eq!(banks.finish(11).unwrap().layers, [20, 200]);
        let mut broken = Banks::default();
        assert!(broken
            .gguf_tensor("blk.0.ffn_down_exps.weight", &[1], 999)
            .is_none());
        assert!(broken.finish(1).is_none());
    }
}
