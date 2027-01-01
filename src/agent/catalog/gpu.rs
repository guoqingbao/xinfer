use super::*;
const MIB: u64 = 1 << 20;

#[derive(Serialize, Default, Debug)]
pub(super) struct Gpu {
    pub(super) id: usize,
    total: u64,
    free: u64,
    reclaim: u64,
    pub(super) active: bool,
}

#[derive(Default)]
pub(in crate::agent) struct Snapshot {
    pub(super) gpus: Vec<Gpu>,
    processes: HashMap<usize, HashMap<String, u64>>,
}

// Use the driver's logical order, including CUDA_VISIBLE_DEVICES remapping.
// Querying UUIDs doesn't create contexts on idle GPUs.
#[cfg(feature = "cuda")]
fn ordinals() -> HashMap<String, usize> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    let mut map = HashMap::new();
    let mut count = 0;
    // SAFETY: CUDA writes only to the initialized output parameters below.
    unsafe {
        let lib = sys::lib();
        if lib.cuInit(0).result().is_err() || lib.cuDeviceGetCount(&mut count).result().is_err() {
            return map;
        }
        for i in 0..count {
            let mut dev = 0;
            let mut uuid = sys::CUuuid { bytes: [0; 16] };
            if lib.cuDeviceGet(&mut dev, i).result().is_ok()
                && lib.cuDeviceGetUuid_v2(&mut uuid, dev).result().is_ok()
            {
                map.insert(
                    format!(
                        "GPU-{}",
                        uuid::Uuid::from_bytes(uuid.bytes.map(|b| b as u8))
                    ),
                    i as usize,
                );
            }
        }
    }
    map
}

#[cfg(any(feature = "metal", test))]
fn metal_budget(total: u64, allocated: u64, available: u64) -> Gpu {
    // Metal reports this process's allocations. The supervised worker exits
    // on switch, releasing those buffers, but never other apps' allocations.
    let reclaim = allocated.min(total);
    Gpu {
        total,
        free: (total - reclaim).min(available),
        reclaim,
        ..Default::default()
    }
}

#[cfg(feature = "metal")]
pub(in crate::agent) async fn snapshot() -> Snapshot {
    let Some(device) = metal::Device::system_default() else {
        return Snapshot::default();
    };
    let mut total = device.recommended_max_working_set_size();
    let mut available = total;
    if device.has_unified_memory() {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        total = total.min(sys.total_memory());
        available = sys.available_memory();
    }
    if total == 0 {
        return Snapshot::default();
    }
    Snapshot {
        gpus: vec![metal_budget(
            total,
            device.current_allocated_size(),
            available,
        )],
        ..Default::default()
    }
}

#[cfg(feature = "cuda")]
pub(in crate::agent) async fn snapshot() -> Snapshot {
    let ids = ordinals();
    if ids.is_empty() {
        return Snapshot::default();
    }
    let (cards, processes) = tokio::join!(
        metrics::smi("--query-gpu=uuid,memory.total,memory.free"),
        metrics::smi("--query-compute-apps=gpu_uuid,pid,used_gpu_memory")
    );
    let mut s = Snapshot::default();
    for row in cards {
        if let [uuid, total, free] = row.as_slice() {
            if let (Some(&id), Ok(total), Ok(free)) =
                (ids.get(uuid), total.parse::<u64>(), free.parse::<u64>())
            {
                s.gpus.push(Gpu {
                    id,
                    total: total * MIB,
                    free: free * MIB,
                    ..Default::default()
                })
            }
        }
    }
    for row in processes {
        if let [uuid, pid, used] = row.as_slice() {
            if let (Some(&id), Ok(used)) = (ids.get(uuid), used.parse::<u64>()) {
                s.processes
                    .entry(id)
                    .or_default()
                    .insert(pid.clone(), used * MIB);
            }
        }
    }
    s
}
pub(super) type Ownership = HashMap<usize, (HashSet<String>, u64)>;
pub(super) fn ownership(before: Snapshot, after: Snapshot, ranks: &[usize]) -> Ownership {
    // NVML can report host PIDs inside containers. Capture new allocations
    // once, bound by the actual free-memory delta on this launch's devices.
    let mut owned = Ownership::new();
    for g in after.gpus {
        if !ranks.contains(&g.id) {
            continue;
        }
        let Some(old) = before.gpus.iter().find(|x| x.id == g.id) else {
            continue;
        };
        let new: HashSet<_> = after
            .processes
            .get(&g.id)
            .into_iter()
            .flatten()
            .filter(|(pid, _)| {
                !before
                    .processes
                    .get(&g.id)
                    .is_some_and(|p| p.contains_key(*pid))
            })
            .map(|(pid, _)| pid.clone())
            .collect();
        if !new.is_empty() && new.len() <= 2 {
            // The old runner can still be releasing VRAM at the first sample.
            // Its replacement can own the same bytes even if free VRAM barely
            // changed. Count only new PIDs, bounded by their launch footprint.
            let now = &after.processes[&g.id];
            let departed: u64 = before
                .processes
                .get(&g.id)
                .into_iter()
                .flatten()
                .filter(|(pid, _)| !now.contains_key(*pid))
                .map(|(_, bytes)| bytes)
                .sum();
            let delta = old.free.saturating_add(departed).saturating_sub(g.free);
            let footprint: u64 = new.iter().map(|pid| now[pid]).sum();
            let cap = if new.len() == 1 && now.len() == 1 {
                // NVML can drop the old PID before its pages become free.
                footprint
            } else {
                delta.min(footprint)
            };
            owned.insert(g.id, (new, cap));
        }
    }
    owned
}
pub(super) fn available(s: Snapshot, inv: &Inventory) -> Vec<Gpu> {
    let mut gpus = s.gpus;
    for g in &mut gpus {
        g.active = inv.ranks.contains(&g.id);
        if let Some((pids, cap)) = inv.owned.get(&g.id) {
            g.reclaim = s
                .processes
                .get(&g.id)
                .into_iter()
                .flatten()
                .filter(|(pid, _)| pids.contains(*pid))
                .map(|(_, bytes)| bytes)
                .sum::<u64>()
                .min(*cap)
                .min(g.total.saturating_sub(g.free));
        }
    }
    gpus.sort_by_key(|g| g.id);
    gpus
}

impl Gpu {
    pub(super) fn supports_offload(&self, _format: &str) -> bool {
        #[cfg(feature = "cuda")]
        if _format == "NVFP4" {
            use candle_core::cuda_backend::cudarc::driver::{
                result::device, sys::CUdevice_attribute,
            };
            // SM100 uses swizzled scales which the host cache cannot stream.
            return device::get(self.id as i32)
                .and_then(|dev| unsafe {
                    device::get_attribute(
                        dev,
                        CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    )
                })
                .is_ok_and(|major| major < 10);
        }
        true
    }

    pub(super) fn budget(&self) -> u64 {
        self.free.saturating_add(self.reclaim).min(self.total)
    }
}

pub(super) fn valid_ranks(m: &Model, n: usize) -> bool {
    n == 1 || (cfg!(feature = "nccl") && n.is_power_of_two() && m.heads != 0 && m.heads % n == 0)
}

// Equal tensor-parallel shards must fit individually. Reserve at least 2 GiB
// per rank, or 10% of its weights, for context, workspace and a small KV pool.
pub(super) fn with_reserve(shard: u64) -> u64 {
    shard.saturating_add((shard / 10).max(2048 * MIB))
}

pub(super) fn plan(m: &Model, gpus: &[Gpu], live: bool) -> Option<Vec<usize>> {
    plan_with_draft(m, gpus, live, 0)
}

pub(super) fn can_add_draft(gpus: &[Gpu], ranks: &[usize], bytes: u64) -> bool {
    // A restart keeps the active ranks. Even if process accounting is unavailable,
    // the running target already fits and its KV budget will be recalculated.
    !ranks.is_empty()
        && ranks
            .iter()
            .all(|id| gpus.iter().any(|g| g.id == *id && g.free >= bytes))
}

pub(super) fn plan_with_draft(
    m: &Model,
    gpus: &[Gpu],
    live: bool,
    draft: u64,
) -> Option<Vec<usize>> {
    if m.gpu_bytes == 0 || m.weights.as_ref().is_some_and(|w| w.automatic) {
        return None;
    }
    for n in 1..=gpus.len() {
        if !valid_ranks(m, n) {
            continue;
        }
        let shard = m.gpu_bytes.div_ceil(n as u64).saturating_add(draft);
        let needed = with_reserve(shard);
        let mut choices: Vec<_> = gpus
            .iter()
            .filter(|g| {
                let budget = if live { g.budget() } else { g.total };
                budget >= needed
            })
            .collect();
        if choices.len() >= n {
            choices.sort_by_key(|g| (!g.active, g.id));
            return Some(choices[..n].iter().map(|g| g.id).collect());
        }
    }
    None
}

#[cfg(test)]
pub(super) fn test_device(id: usize, free: u64) -> Gpu {
    Gpu {
        id,
        total: free,
        free,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1024 * MIB;
    fn gpu(id: usize, free: u64, reclaim: u64) -> Gpu {
        Gpu {
            id,
            total: 80 * GIB,
            free: free * GIB,
            reclaim: reclaim * GIB,
            active: reclaim > 0,
        }
    }
    fn model(gib: u64) -> Model {
        Model {
            gpu_bytes: gib * GIB,
            heads: 16,
            ..Default::default()
        }
    }
    #[test]
    fn disk_plan_rechecks_reclaim_and_reserves_staging() {
        let weights = offload::Weights {
            layers: vec![GIB; 10],
            experts: 1,
            topk: 1,
            ..Default::default()
        };
        let target = model(14);
        let plan = |card| weights.plan(&target, &[card], None).unwrap();
        assert!(plan(gpu(0, 5, 3)).devices.is_empty());
        let large = plan(gpu(0, 5, 7));
        assert_eq!(large.devices, [0]);
        // 4 GiB fixed, 2 GiB workspace and one 1 GiB staging layer.
        assert!(large.resolve(1024).is_err());
        assert_eq!(large.resolve(2048).unwrap(), "2048");
        assert!(large.resolve(5120).is_ok());
        assert!(large.resolve(6144).is_err());
        assert!(plan(gpu(0, 4, 7)).resolve(5120).is_err());
    }

    #[test]
    fn metal_switch_is_bounded_by_working_set_and_available_ram() {
        let card = metal_budget(12 * GIB, 4 * GIB, 3 * GIB);
        assert_eq!((card.free, card.reclaim), (3 * GIB, 4 * GIB));
        let cards = [card];
        assert_eq!(plan(&model(5), &cards, true), Some(vec![0]));
        assert_eq!(plan(&model(6), &cards, true), None);
        let card = metal_budget(12 * GIB, 4 * GIB, 14 * GIB);
        assert_eq!(card.free + card.reclaim, card.total);
        let card = metal_budget(12 * GIB, 14 * GIB, 1 * GIB);
        assert_eq!((card.free, card.reclaim), (0, 12 * GIB));
    }

    #[test]
    fn capacity_and_live_placement_are_independent() {
        let cards = [gpu(0, 10, 55), gpu(1, 20, 0)];
        assert_eq!(plan(&model(55), &cards, true), Some(vec![0]));
        assert_eq!(plan(&model(64), &cards, false), Some(vec![0]));
        assert_eq!(plan(&model(64), &cards, true), None);
        assert_eq!(
            plan(&model(18), &[gpu(0, 2, 0), gpu(1, 28, 0)], true),
            Some(vec![1])
        );
        assert_eq!(plan(&model(0), &cards, false), None);
        assert_eq!(plan(&model(160), &cards, false), None);
    }
    #[cfg(feature = "nccl")]
    #[test]
    fn balanced_shards_must_each_fit() {
        let cards = [gpu(0, 79, 0), gpu(1, 40, 0)];
        assert_eq!(plan(&model(100), &cards, false), Some(vec![0, 1]));
        assert_eq!(plan(&model(100), &cards, true), None);
        let cards = [gpu(0, 79, 0), gpu(1, 40, 25)];
        assert_eq!(plan(&model(100), &cards, true), Some(vec![1, 0]));
        let mut m = model(100);
        m.heads = 15;
        assert_eq!(plan(&m, &cards, false), None);
    }
    #[test]
    fn draft_must_fit_on_each_selected_rank() {
        let gpus = [gpu(2, 15, 0), gpu(0, 1, 0)];
        assert!(can_add_draft(&gpus, &[2], 2 * GIB));
        assert!(!can_add_draft(&gpus, &[2, 0], 2 * GIB));
        assert_eq!(plan(&model(12), &gpus, true), Some(vec![2]));
        assert_eq!(plan_with_draft(&model(12), &gpus, true, 2 * GIB), None);
    }
    #[test]
    fn replacement_runner_reclaims_its_own_footprint() {
        let snapshot = |pid: &str| Snapshot {
            gpus: vec![gpu(0, 1, 0)],
            processes: HashMap::from([(0, HashMap::from([(pid.to_owned(), 77 * GIB)]))]),
        };
        let owned = ownership(snapshot("retiring"), snapshot("replacement"), &[0]);
        let (pids, cap) = &owned[&0];
        assert_eq!(*cap, 77 * GIB);
        assert_eq!(pids, &HashSet::from(["replacement".to_owned()]));
        assert!(ownership(snapshot("other"), snapshot("other"), &[0]).is_empty());
    }

    #[test]
    fn never_reclaim_existing_or_later_processes() {
        let snapshot = |free, values: &[(&str, u64)]| Snapshot {
            gpus: vec![gpu(0, free, 0), gpu(1, 5, 0)],
            processes: HashMap::from([(
                0,
                values
                    .iter()
                    .map(|(pid, n)| (pid.to_string(), n * GIB))
                    .collect(),
            )]),
        };
        let inv = Inventory {
            has_engram: false,
            draft: None,
            dspark_tokens: None,
            engram: None,
            current: None,
            repo: None,
            scan: Default::default(),
            ranks: vec![0],
            single_node: true,
            owned: ownership(
                snapshot(65, &[("old", 14)]),
                snapshot(20, &[("old", 14), ("runner", 50)]),
                &[0],
            ),
        };
        let cards = available(
            snapshot(8, &[("old", 14), ("runner", 50), ("new", 12)]),
            &inv,
        );
        assert_eq!(cards[0].reclaim, 45 * GIB);
        assert_eq!(cards[1].reclaim, 0);
        assert_eq!(
            available(snapshot(30, &[("old", 14), ("new", 30)]), &inv)[0].reclaim,
            0
        );
    }
}
