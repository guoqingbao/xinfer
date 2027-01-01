//! File-backed feed-forward weights on Apple silicon. Only packed bytes cross
//! the disk boundary. GPU uploads and consumers share Candle's Metal queue.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod arm;
use crate::utils::gguf_varbuilder::VarBuilder;
use candle_core::{
    quantized::{metal::QMetalStorage, GgmlDType, QStorage, QTensor},
    Device, Result, Tensor,
};
use parking_lot::Mutex;
use rayon::prelude::*;
use std::{collections::HashMap, fs::File, os::unix::fs::FileExt, sync::Arc};

const MIB: usize = 1 << 20;
const STAGING: usize = 32 * MIB;
const ENV: &str = "XINFER_METAL_DISK_CACHE_MB";
type Weights = [Arc<QTensor>; 3];

/// Large auxiliary tables and KV planning must still respect disk mode when
/// every expert fits and the builder can omit the expert cache.
pub(crate) fn requested() -> bool {
    std::env::var_os(ENV).is_some_and(|v| !v.is_empty())
}

struct Part {
    file: Arc<File>,
    mapping: Option<memmap2::Mmap>,
    offset: u64,
    start: usize,
    stride: usize,
    bytes: usize,
    dtype: GgmlDType,
}

impl Part {
    fn read(&self, src: usize, dst: &mut [u8]) -> std::io::Result<()> {
        let start = self.start + src;
        if let Some(data) = &self.mapping {
            dst.copy_from_slice(
                data.get(start..start + dst.len())
                    .ok_or(std::io::ErrorKind::UnexpectedEof)?,
            );
            return Ok(());
        }
        self.file.read_exact_at(dst, self.offset + start as u64)
    }

    fn open(v: &VarBuilder, name: &str, shape: &[usize], half: Option<usize>) -> Result<Self> {
        let (file, offset, dtype, dims) = v.disk_tensor(name)?;
        let cols = shape[shape.len() - 1];
        let count = if shape.len() == 3 { shape[0] } else { 1 };
        let invalid = || {
            candle_core::Error::Msg(format!(
                "invalid packed GGUF tensor {name}: {dims:?} {dtype:?}, expected {shape:?}"
            ))
        };
        if dims != shape
            || dims.contains(&0)
            || cols % dtype.block_size() != 0
            || (dtype.block_size() == 1 && !dtype.is_extended_gguf())
        {
            return Err(invalid());
        }
        let stride = (cols / dtype.block_size())
            .checked_mul(dtype.type_size())
            .and_then(|x| x.checked_mul(dims[dims.len() - 2]))
            .ok_or_else(invalid)?;
        let bytes = stride / if half.is_some() { 2 } else { 1 };
        let end = offset
            .checked_add(count.checked_mul(stride).ok_or_else(invalid)? as u64)
            .ok_or_else(invalid)?;
        if end > file.metadata()?.len() || (half.is_some() && stride % 2 != 0) {
            return Err(invalid());
        }
        let mapping = match std::env::var("XINFER_METAL_DISK_IO").as_deref() {
            Ok("mmap") => {
                // SAFETY: as with PLE and native GGUF embeddings, checkpoints
                // must stay immutable for the lifetime of these mappings.
                let data = unsafe {
                    memmap2::MmapOptions::new()
                        .offset(offset)
                        .len((end - offset) as usize)
                        .map(file.as_ref())?
                };
                if count > 1 {
                    data.advise(memmap2::Advice::Random)?;
                }
                Some(data)
            }
            Ok("pread") | Err(std::env::VarError::NotPresent) => None,
            _ => candle_core::bail!("XINFER_METAL_DISK_IO must be pread or mmap"),
        };
        #[cfg(target_os = "macos")]
        if mapping.is_none() {
            use std::os::fd::AsRawFd;
            // Don't keep a second copy of the expert bank in the file cache.
            if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
                let err = std::io::Error::last_os_error();
                if matches!(
                    err.raw_os_error(),
                    Some(libc::ENOTSUP | libc::EINVAL | libc::EOPNOTSUPP)
                ) {
                    crate::log_warn!(
                        "Metal GGUF disk cache: fcntl(F_NOCACHE) unsupported for {name} ({err}); continuing with page cache"
                    );
                } else {
                    return Err(err.into());
                }
            }
        }
        Ok(Self {
            file,
            mapping,
            offset,
            start: half.unwrap_or(0) * bytes,
            stride,
            bytes,
            dtype,
        })
    }
}

struct Layer {
    parts: [Part; 3],
    hidden: usize,
    width: usize,
    count: usize,
}
impl Layer {
    fn bytes(&self) -> usize {
        self.parts.iter().map(|p| p.bytes).sum()
    }
    fn open(v: &VarBuilder, prefix: &str, moe: bool) -> Result<Self> {
        let name = |part: &str| {
            format!(
                "{prefix}ffn_{part}{}.weight",
                if moe { "_exps" } else { "" }
            )
        };
        let dims = v.tensor_shape(&name("down")).unwrap_or_default();
        let (count, hidden, width) = match (moe, dims.as_slice()) {
            (true, [n, h, w]) => (*n, *h, *w),
            (false, [h, w]) => (1, *h, *w),
            _ => candle_core::bail!("invalid GGUF down projection at {prefix}"),
        };
        let down = Part::open(v, &name("down"), &dims, None)?;
        let packed = moe && v.contains_key(&name("gate_up"));
        let mut shape = dims;
        let n = shape.len();
        shape.swap(n - 1, n - 2);
        if packed {
            shape[n - 2] = width
                .checked_mul(2)
                .ok_or_else(|| candle_core::Error::Msg("packed width overflow".into()))?;
        }
        let open = |key: &str, i| {
            if packed {
                Part::open(v, &name("gate_up"), &shape, Some(i))
            } else {
                Part::open(v, &name(key), &shape, None)
            }
        };
        let parts = [open("gate", 0)?, open("up", 1)?, down];
        if moe
            && parts
                .iter()
                .any(|p| !super::super::moe::moe_gemm_gguf_supports(p.dtype))
        {
            candle_core::bail!("unsupported Metal GGUF expert format at {prefix}");
        }
        Ok(Self {
            parts,
            hidden,
            width,
            count,
        })
    }
}

#[derive(Default)]
struct Traffic {
    pending: usize,
    hits: u64,
    misses: u64,
    bytes: u64,
}
struct Reader {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    arm_decode: bool,
    pool: rayon::ThreadPool,
    traffic: Mutex<Traffic>,
}
struct Copy<'a> {
    part: &'a Part,
    src: usize,
    dst: &'a metal::Buffer,
    offset: usize,
    len: usize,
}

impl Reader {
    fn upload(&self, dev: &Device, ops: &[Copy<'_>], hits: usize, misses: usize) -> Result<()> {
        let metal = dev.as_metal_device()?;
        let mut traffic = self.traffic.lock();
        let mut bytes = 0;
        let mut pending = ops;
        while !pending.is_empty() {
            let mut size = 0;
            let count = pending
                .iter()
                .take_while(|op| {
                    if size + op.len > STAGING {
                        return false;
                    }
                    size += op.len;
                    true
                })
                .count();
            if count == 0 {
                candle_core::bail!("GGUF copy exceeds staging size")
            }
            let (batch, rest) = pending.split_at(count);
            pending = rest;
            if traffic.pending + size > STAGING * 3 {
                metal.wait_until_completed()?;
                traffic.pending = 0;
            }
            let buffer = metal.device().new_buffer(
                size.next_multiple_of(4) as u64,
                metal::MTLResourceOptions::StorageModeShared,
            );
            // SAFETY: newly allocated shared storage, never submitted to Metal
            // until all disjoint positional reads finish. The blit retains it.
            let mut data =
                unsafe { std::slice::from_raw_parts_mut(buffer.contents().cast::<u8>(), size) };
            let mut jobs = Vec::with_capacity(batch.len());
            for op in batch {
                let (dst, tail) = data.split_at_mut(op.len);
                data = tail;
                jobs.push((op, dst));
            }
            self.pool.install(|| {
                jobs.into_par_iter()
                    .try_for_each(|(op, dst)| op.part.read(op.src, dst))
            })?;
            let cmd = metal.command_buffer()?;
            let blit = cmd.new_blit_command_encoder();
            let mut offset = 0;
            for op in batch {
                blit.copy_from_buffer(&buffer, offset, op.dst, op.offset as u64, op.len as u64);
                offset += op.len as u64;
            }
            blit.end_encoding();
            traffic.pending += size;
            bytes += size as u64;
        }
        traffic.record(bytes, hits, misses);
        Ok(())
    }
}

impl Traffic {
    fn record(&mut self, bytes: u64, hits: usize, misses: usize) {
        let before = self.hits + self.misses;
        self.bytes += bytes;
        self.hits += hits as u64;
        self.misses += misses as u64;
        if before.leading_zeros() != (self.hits + self.misses).leading_zeros() {
            crate::log_info!(
                "Metal GGUF disk cache: {} hits, {} misses, {} MiB read",
                self.hits,
                self.misses,
                self.bytes / MIB as u64
            );
        }
    }
}

// A plan belongs to a single checkpoint, including all its GGUF shards.
pub(crate) struct Plan {
    uploaded: Mutex<usize>,
    layers: HashMap<String, Arc<Layer>>,
    reader: Arc<Reader>,
    budget: usize,
    total: usize,
    moe: bool,
    // Reuse individual projections across mixed quantizations. An entire
    // scratch FFN per (gate, up, down) combination can approach model size.
    dense: Mutex<HashMap<(usize, usize, usize, GgmlDType), Arc<QTensor>>>,
}

impl Plan {
    // Reclaim upload staging and temporary repacks during model construction.
    // Account by bytes across all shards instead of synchronizing each layer.
    pub(crate) fn track_upload(&self, dev: &candle_core::MetalDevice, bytes: usize) -> Result<()> {
        let mut uploaded = self.uploaded.lock();
        *uploaded += bytes;
        if *uploaded >= 128 * MIB {
            dev.wait_until_completed()?;
            dev.drop_unused_buffers()?;
            *uploaded = 0;
        }
        Ok(())
    }

    pub(crate) fn from_env<'a>(
        v: &VarBuilder,
        names: impl Iterator<Item = &'a String>,
    ) -> Result<Option<Arc<Self>>> {
        let Some(value) = std::env::var_os(ENV) else {
            return Ok(None);
        };
        let Some(budget) = value
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .and_then(|x| x.checked_mul(MIB))
        else {
            candle_core::bail!("{ENV} must be an integer MiB budget");
        };
        Self::build(v, names, budget)
    }

    fn build<'a>(
        v: &VarBuilder,
        names: impl Iterator<Item = &'a String>,
        budget: usize,
    ) -> Result<Option<Arc<Self>>> {
        let mut routed = Vec::new();
        let mut dense = Vec::new();
        for name in names {
            if let Some(prefix) = name.strip_suffix("ffn_down_exps.weight") {
                routed.push(prefix)
            }
            if let Some(prefix) = name.strip_suffix("ffn_down.weight") {
                if v.contains_key(&format!("{prefix}ffn_gate.weight"))
                    && v.contains_key(&format!("{prefix}ffn_up.weight"))
                {
                    dense.push(prefix)
                }
            }
        }
        let moe = !routed.is_empty();
        let mut keys = if moe { routed } else { dense };
        if keys.is_empty() {
            return Ok(None);
        }
        keys.sort_unstable_by_key(|k| layer_sort_key(k));
        let mut layers = HashMap::new();
        let mut total = 0usize;
        let mut kept = 0;
        for key in keys {
            let layer = Layer::open(v, key, moe)?;
            let bytes = layer
                .bytes()
                .checked_mul(layer.count)
                .ok_or_else(|| candle_core::Error::Msg("GGUF layer size overflow".into()))?;
            total = total
                .checked_add(bytes)
                .ok_or_else(|| candle_core::Error::Msg("GGUF size overflow".into()))?;
            if !moe && kept + bytes <= budget {
                kept += bytes;
            } else {
                layers.insert(key.to_owned(), Arc::new(layer));
            }
        }
        let disk_layers = if moe && budget >= total {
            0
        } else {
            layers.len()
        };
        crate::log_info!(
            "Metal GGUF disk cache: {} MiB budget for {} MiB of {} weights, {} disk-backed layers",
            budget / MIB,
            total / MIB,
            if moe { "routed expert" } else { "dense FFN" },
            disk_layers
        );
        if disk_layers == 0 {
            return Ok(None);
        }
        if !moe {
            crate::log_info!(
                "Dense FFN weights: {} MiB resident, {} MiB streamed per forward pass",
                kept / MIB,
                (total - kept) / MIB
            );
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let workers = if moe { 0 } else { arm::workers(&layers) };
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let workers = 0;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers.max(4))
            .thread_name(|i| format!("gguf-read-{i}"))
            .build()
            .map_err(candle_core::Error::wrap)?;
        Ok(Some(Arc::new(Self {
            uploaded: Default::default(),
            layers,
            reader: Arc::new(Reader {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                arm_decode: workers > 0,
                pool,
                traffic: Default::default(),
            }),
            budget,
            total,
            moe,
            dense: Default::default(),
        })))
    }
}

fn layer_sort_key(prefix: &str) -> (u8, usize, &str) {
    if let Some(num) = prefix
        .strip_prefix("blk.")
        .and_then(|s| s.strip_suffix('.'))
        .and_then(|s| s.parse::<usize>().ok())
    {
        (0, num, prefix)
    } else {
        (1, 0, prefix)
    }
}

fn allocate(dev: &Device, dtype: GgmlDType, dims: &[usize]) -> Result<Arc<QTensor>> {
    let storage = QMetalStorage::zeros(dev.as_metal_device()?, dims.iter().product(), dtype)?;
    Ok(Arc::new(QTensor::new(QStorage::Metal(storage), dims)?))
}

pub(crate) struct Dense {
    layer: Arc<Layer>,
    reader: Arc<Reader>,
    pub weights: Weights,
}

impl Dense {
    pub fn new(v: &VarBuilder, hidden: usize, width: usize) -> Result<Option<Self>> {
        let Some(plan) = v.disk.as_ref().filter(|p| !p.moe) else {
            return Ok(None);
        };
        let Some(layer) = plan.layers.get(&v.path("")) else {
            return Ok(None);
        };
        if (hidden, width) != (layer.hidden, layer.width) {
            candle_core::bail!("GGUF disk FFN shape mismatch")
        }
        let types = layer.parts.each_ref().map(|p| p.dtype);
        let mut scratch = plan.dense.lock();
        let mut projection = |i: usize, r, c| -> Result<Arc<QTensor>> {
            let key = (i, r, c, types[i]);
            if let Some(t) = scratch.get(&key) {
                return Ok(t.clone());
            }
            let t = allocate(v.device(), types[i], &[r, c])?;
            scratch.insert(key, t.clone());
            Ok(t)
        };
        let packed = types[0] == types[1];
        let gate = projection(0, if packed { 2 * width } else { width }, hidden)?;
        let up = if packed {
            gate.clone()
        } else {
            projection(1, width, hidden)?
        };
        let weights = [gate, up, projection(2, hidden, width)?];
        Ok(Some(Self {
            layer: layer.clone(),
            reader: plan.reader.clone(),
            weights,
        }))
    }
    pub fn load(&self, dev: &Device) -> Result<()> {
        let mut copies = Vec::new();
        for (i, part) in self.layer.parts.iter().enumerate() {
            let dst = self.weights[i].metal_buffer()?;
            let base = if i == 1 && Arc::ptr_eq(&self.weights[0], &self.weights[1]) {
                part.bytes
            } else {
                0
            };
            let chunk = 2 * MIB;
            for src in (0..part.bytes).step_by(chunk) {
                copies.push(Copy {
                    part,
                    src,
                    dst,
                    offset: base + src,
                    len: (part.bytes - src).min(chunk),
                });
            }
        }
        self.reader.upload(dev, &copies, 0, 1)
    }
}

struct Slots {
    location: Vec<Option<usize>>,
    lru: Vec<usize>, // oldest first
    capacity: usize,
}

impl Slots {
    fn new(experts: usize, capacity: usize) -> Self {
        Self {
            location: vec![None; experts],
            lru: Vec::with_capacity(capacity),
            capacity,
        }
    }

    // Reserve all hits before choosing victims. No miss can evict another
    // expert referenced by this dispatch. Input IDs are unique.
    fn reserve(&mut self, ids: &[usize]) -> Vec<(usize, usize)> {
        let mut loads = Vec::new();
        self.lru.retain(|id| !ids.contains(id));
        let mut free = self.location.iter().filter(|s| s.is_some()).count();
        for &id in ids {
            if self.location[id].is_some() {
                continue;
            }
            let slot = if free < self.capacity {
                free += 1;
                free - 1
            } else {
                let victim = self.lru.remove(0);
                self.location[victim].take().unwrap()
            };
            self.location[id] = Some(slot);
            loads.push((id, slot));
        }
        self.lru.extend_from_slice(ids);
        loads
    }
}

pub(crate) struct Experts {
    layer: Arc<Layer>,
    reader: Arc<Reader>,
    slots: Mutex<Slots>,
    pub weights: Weights,
}

impl Experts {
    pub fn new(
        v: &VarBuilder,
        hidden: usize,
        width: usize,
        count: usize,
        topk: usize,
    ) -> Result<Option<Self>> {
        let Some(plan) = v.disk.as_ref().filter(|p| p.moe) else {
            return Ok(None);
        };
        let Some(layer) = plan.layers.get(&v.path("")) else {
            return Ok(None);
        };
        if (layer.hidden, layer.width, layer.count) != (hidden, width, count)
            || topk == 0
            || topk > count
        {
            candle_core::bail!("GGUF disk expert shape mismatch at {}", v.path(""));
        }
        if plan.budget >= plan.total {
            return Ok(None);
        }
        // Proportional by bytes, allowing mixed formats and layer widths.
        let capacity = ((count as u128 * plan.budget as u128) / plan.total as u128) as usize;
        if capacity < topk {
            candle_core::bail!(
                "{ENV} too small for {topk} active experts per layer; use at least {} MiB",
                (plan.total as u128 * topk as u128).div_ceil(count as u128 * MIB as u128)
            );
        }
        let alloc = |i: usize, r, c| allocate(v.device(), layer.parts[i].dtype, &[capacity, r, c]);
        Ok(Some(Self {
            layer: layer.clone(),
            reader: plan.reader.clone(),
            slots: Mutex::new(Slots::new(count, capacity)),
            weights: [
                alloc(0, width, hidden)?,
                alloc(1, width, hidden)?,
                alloc(2, hidden, width)?,
            ],
        }))
    }

    fn fill(&self, dev: &Device, slots: &mut Slots, ids: &[usize]) -> Result<()> {
        let loads = slots.reserve(ids);
        let mut ops = Vec::with_capacity(loads.len() * 3);
        for (i, part) in self.layer.parts.iter().enumerate() {
            let dst = self.weights[i].metal_buffer()?;
            for &(expert, slot) in &loads {
                for start in (0..part.bytes).step_by(STAGING) {
                    ops.push(Copy {
                        part,
                        src: expert * part.stride + start,
                        dst,
                        offset: slot * part.bytes + start,
                        len: (part.bytes - start).min(STAGING),
                    });
                }
            }
        }
        if let Err(err) = self
            .reader
            .upload(dev, &ops, ids.len() - loads.len(), loads.len())
        {
            // A failed read can leave partially copied slots. Never serve them.
            *slots = Slots::new(self.layer.count, slots.capacity);
            return Err(err);
        }
        Ok(())
    }

    /// The callback returns one weighted output per route, before reduction.
    /// Oversized prefills group all assignments to an expert together, so one
    /// forward reads each cold expert once even with a very small cache.
    pub fn run(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: Tensor,
        compute: impl Fn(&Tensor, Tensor, Tensor, usize) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (rows, k) = ids.dims2()?;
        let dev = x.device();
        let routes = ids.flatten_all()?.to_vec1::<u32>()?;
        let mut counts = vec![0usize; self.layer.count];
        let mut active = Vec::new();
        for &id in &routes {
            let id = id as usize;
            if id >= counts.len() {
                candle_core::bail!("GGUF expert {id} out of range")
            }
            if counts[id] == 0 {
                active.push(id)
            }
            counts[id] += 1;
        }
        let mut slots = self.slots.lock();
        if active.len() <= slots.capacity {
            self.fill(dev, &mut slots, &active)?;
            let mapped: Vec<_> = routes
                .iter()
                .map(|&id| slots.location[id as usize].unwrap() as u32)
                .collect();
            return compute(x, weights, Tensor::from_vec(mapped, (rows, k), dev)?, k);
        }
        // Consume existing hits first, then leave popular cold experts hot.
        active.sort_unstable_by_key(|&i| (slots.location[i].is_none(), counts[i]));
        let mut by_expert = vec![Vec::new(); counts.len()];
        for (row, &id) in routes.iter().enumerate() {
            by_expert[id as usize].push(row as u32)
        }
        let weights = weights.flatten_all()?;
        let mut output = Vec::new();
        let mut inverse = vec![0u32; routes.len()];
        let mut next = 0;
        for group in active.chunks(slots.capacity) {
            self.fill(dev, &mut slots, group)?;
            let mut indices = Vec::new();
            let mut mapped = Vec::new();
            let mut tokens = Vec::new();
            for &id in group {
                let slot = slots.location[id].unwrap() as u32;
                for &pos in &by_expert[id] {
                    inverse[pos as usize] = next;
                    next += 1;
                    indices.push(pos);
                    tokens.push(pos / k as u32);
                    mapped.push(slot);
                }
            }
            let n = indices.len();
            let xs = x.index_select(&Tensor::from_vec(tokens, n, dev)?, 0)?;
            let ws = weights
                .index_select(&Tensor::from_vec(indices, n, dev)?, 0)?
                .reshape((n, 1))?;
            output.push(compute(&xs, ws, Tensor::from_vec(mapped, (n, 1), dev)?, 1)?);
        }
        Tensor::cat(&output, 0)?.index_select(&Tensor::from_vec(inverse, routes.len(), dev)?, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::layers::moe::sort_expert_assignments;
    use candle_core::{quantized::gguf_file, DType};

    #[test]
    fn dense_scratch_reloads_packed_gate_up_and_mixed_down() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let _guard = candle_core::InferenceMode::enter();
        let n = 256usize;
        let names = [
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "blk.1.ffn_gate.weight",
            "blk.1.ffn_up.weight",
            "blk.1.ffn_down.weight",
        ];
        let cpu = (0..6)
            .map(|i| {
                let x = Tensor::arange(0u32, (n * n) as u32, &Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .reshape((n, n))?
                    .affine(1e-5, i as f64)?;
                QTensor::quantize(
                    &x,
                    if i % 3 == 2 {
                        GgmlDType::Q4K
                    } else {
                        GgmlDType::Q8_0
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let path = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        gguf_file::write(
            &mut File::create(&path)?,
            &[],
            &names.into_iter().zip(&cpu).collect::<Vec<_>>(),
        )?;
        let mut v = VarBuilder::from_gguf(&path, &dev)?;
        std::fs::remove_file(path)?;
        v.disk = Plan::build(&v, names.map(String::from).iter(), 0)?;
        let a = Dense::new(&v.pp("blk.0"), n, n)?.unwrap();
        let b = Dense::new(&v.pp("blk.1"), n, n)?.unwrap();
        assert!(Arc::ptr_eq(&a.weights[0], &b.weights[0]));
        for (layer, index) in [(&a, 0), (&b, 3), (&a, 0)] {
            layer.load(&dev)?;
            let gate_up = layer.weights[0].dequantize(&dev)?;
            let down = layer.weights[2].dequantize(&dev)?;
            for (i, t) in [gate_up.narrow(0, 0, n)?, gate_up.narrow(0, n, n)?, down]
                .into_iter()
                .enumerate()
            {
                let r = v.get_no_shape(names[index + i])?.dequantize(&dev)?;
                assert_eq!(t.to_vec2::<f32>()?, r.to_vec2::<f32>()?);
            }
        }
        Ok(())
    }

    #[test]
    fn pins_hits_before_evicting() {
        let mut slots = Slots::new(5, 3);
        assert_eq!(slots.reserve(&[4, 1, 3]), [(4, 0), (1, 1), (3, 2)]);
        assert_eq!(slots.reserve(&[2, 4]), [(2, 1)]);
        assert_eq!(slots.reserve(&[0]), [(0, 2)]);
        assert_eq!(slots.location, [Some(2), None, Some(1), None, Some(0)]);
    }

    #[test]
    fn routed_prefill_and_decode_match_resident_across_shards() -> Result<()> {
        use GgmlDType::*;
        for types in [
            [Q8_0, Q4K, Q2K],
            [Q8_0, Q4K, Q2_0],
            [IQ1_M, IQ1_M, IQ2_XS],
            [IQ1_S, IQ1_S, IQ2_XXS],
            [IQ2_S, IQ2_S, IQ3_S],
            [IQ3_XXS, IQ3_XXS, Q4K],
        ] {
            routed_roundtrip(types)?;
        }
        Ok(())
    }

    fn routed_roundtrip([gate_type, up_type, down_type]: [GgmlDType; 3]) -> Result<()> {
        let dev = Device::new_metal(0)?;
        let _guard = candle_core::InferenceMode::enter();
        let w = 256;
        let count = 6;
        let mat = |seed: usize, dtype: GgmlDType| -> Result<QTensor> {
            if matches!(
                dtype,
                GgmlDType::IQ1_M
                    | GgmlDType::IQ1_S
                    | GgmlDType::IQ2_XXS
                    | GgmlDType::IQ2_XS
                    | GgmlDType::IQ2_S
                    | GgmlDType::IQ3_S
                    | GgmlDType::IQ3_XXS
            ) {
                // Native IQ blocks, with different patterns per expert and finite scales.
                let stride = w * w / dtype.block_size() * dtype.type_size();
                let packed: Vec<u8> = (0..count * stride)
                    .map(|i| 0x20 | ((i / stride + i * seed) % 5) as u8)
                    .collect();
                return candle_core::quantized::ggml_file::qtensor_from_ggml(
                    dtype,
                    &packed,
                    vec![count, w, w],
                    &Device::Cpu,
                );
            }
            let values = (0..count * w * w)
                .map(|i| ((i * seed % 193) as f32 - 96.) / 1100.)
                .collect();
            QTensor::quantize(
                &Tensor::from_vec(values, (count, w, w), &Device::Cpu)?,
                dtype,
            )
        };
        let gate = mat(13, gate_type)?;
        let up = mat(11, up_type)?;
        let down = if down_type == GgmlDType::Q2_0 {
            // Build native blocks with distinct rows and experts.
            let mut packed = vec![0u8; count * w * w / 64 * 18];
            for (i, b) in packed.chunks_exact_mut(18).enumerate() {
                b[..2].copy_from_slice(&[0, 0x28]);
                for (j, byte) in b[2..].iter_mut().enumerate() {
                    *byte = (i * 13 + i / 7 + j * 31) as u8;
                }
            }
            candle_core::quantized::ggml_file::qtensor_from_ggml(
                down_type,
                &packed,
                vec![count, w, w],
                &Device::Cpu,
            )?
        } else {
            mat(29, down_type)?
        };
        let names = [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ];
        let files = [
            std::env::temp_dir().join(uuid::Uuid::new_v4().to_string()),
            std::env::temp_dir().join(uuid::Uuid::new_v4().to_string()),
        ];
        gguf_file::write(
            &mut File::create(&files[0])?,
            &[],
            &[(names[0], &gate), (names[1], &up)],
        )?;
        gguf_file::write(&mut File::create(&files[1])?, &[], &[(names[2], &down)])?;
        let mut v = VarBuilder::from_gguf_files(&files, &dev)?;
        let total = gate.storage_size_in_bytes()
            + up.storage_size_in_bytes()
            + down.storage_size_in_bytes();
        v.disk = Plan::build(&v, names.map(String::from).iter(), total / 3)?;
        let bank = Experts::new(&v.pp("blk.0"), w, w, count, 2)?.unwrap();
        let resident = [
            v.get_no_shape(names[0])?,
            v.get_no_shape(names[1])?,
            v.get_no_shape(names[2])?,
        ];
        assert_eq!(bank.weights[0].shape().dims(), [2, w, w]);
        let truncate = std::fs::OpenOptions::new().write(true).open(&files[1])?;
        for file in files {
            std::fs::remove_file(file)?
        }
        let run =
            |b: &Weights, x: &Tensor, weights: Tensor, ids: Tensor, k: usize| -> Result<Tensor> {
                let (ids, sorted) = sort_expert_assignments(&ids, true)?;
                let mul = |input: &Tensor, i: usize, tw| {
                    attention_rs::moe::moe_gemm_gguf(
                        input,
                        &b[i],
                        &tw,
                        &sorted,
                        &ids,
                        k,
                        true,
                        DType::F16,
                    )
                };
                let gate = mul(x, 0, None)?;
                let up = mul(x, 1, None)?;
                mul(&(gate.silu()? * up)?, 2, Some(weights))
            };
        let check = |route: &[u32]| -> Result<()> {
            let rows = route.len() / 2;
            let x = Tensor::arange(0u32, (rows * w) as u32, &dev)?
                .to_dtype(DType::F32)?
                .reshape((rows, w))?
                .affine(0.001, -0.1)?;
            let ids = Tensor::from_slice(route, (rows, 2), &dev)?;
            let weights = Tensor::from_vec(
                (0..route.len()).map(|i| 0.05 * (1 + i) as f32).collect(),
                (rows, 2),
                &dev,
            )?;
            let expected = run(&resident, &x, weights.clone(), ids.clone(), 2)?.to_vec2::<f32>()?;
            let actual = bank
                .run(&x, &ids, weights, |x, ws, is, k| {
                    run(&bank.weights, x, ws, is, k)
                })?
                .to_vec2::<f32>()?;
            assert!(expected.iter().flatten().any(|v| v.abs() > 1e-6));
            assert_eq!(actual, expected);
            Ok(())
        };
        check(&[2, 5])?;
        check(&[5, 2])?;
        assert_eq!(bank.reader.traffic.lock().misses, 2);
        check(&[0, 5, 3, 2, 1, 5, 0, 3, 4, 3])?;
        assert_eq!(bank.reader.traffic.lock().misses, 6);
        check(&[1, 4])?;
        if bank.layer.parts[2].mapping.is_some() {
            return Ok(());
        }
        truncate.set_len(0)?;
        assert!(check(&[2, 5]).is_err());
        assert!(bank.slots.lock().location.iter().all(Option::is_none));
        Ok(())
    }

    #[test]
    fn sorts_layers_numerically_and_skips_plan_when_budget_covers_all() -> Result<()> {
        let mut keys = ["blk.10.", "blk.2.", "blk.0.", "blk.1.", "other."];
        keys.sort_unstable_by_key(|k| layer_sort_key(k));
        assert_eq!(keys, ["blk.0.", "blk.1.", "blk.2.", "blk.10.", "other."]);

        let dev = Device::new_metal(0)?;
        let _guard = candle_core::InferenceMode::enter();
        // 33 rows x 32 cols of MXFP4 = 561 bytes (not a multiple of 4).
        let gate_data: Vec<u8> = (0..32 * 33).map(|i| (i % 120) as u8).collect();
        let gate = candle_core::quantized::ggml_file::qtensor_from_ggml(
            GgmlDType::F8_E4M3,
            &gate_data,
            vec![32, 33],
            &Device::Cpu,
        )?;
        let up = candle_core::quantized::ggml_file::qtensor_from_ggml(
            GgmlDType::F8_E4M3,
            &gate_data,
            vec![32, 33],
            &Device::Cpu,
        )?;
        let down = candle_core::quantized::ggml_file::qtensor_from_ggml(
            GgmlDType::MXFP4,
            &vec![126u8; 33 * 17],
            vec![33, 32],
            &Device::Cpu,
        )?;
        // Verify non-4-byte-aligned MXFP4 part opens and uploads cleanly when budget = 0,
        // and that Plan::build returns None when budget covers the layer.
        let names = [
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ];
        let path = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        gguf_file::write(
            &mut File::create(&path)?,
            &[],
            &[(names[0], &gate), (names[1], &up), (names[2], &down)],
        )?;
        let mut v = VarBuilder::from_gguf(&path, &dev)?;
        std::fs::remove_file(&path)?;
        assert!(Plan::build(&v, names.map(String::from).iter(), MIB)?.is_none());
        v.disk = Plan::build(&v, names.map(String::from).iter(), 0)?;
        let dense = Dense::new(&v.pp("blk.0"), 33, 32)?.unwrap();
        dense.load(&dev)?;
        let loaded = dense.weights[2].dequantize(&dev)?.to_vec2::<f32>()?;
        let expected = v
            .get_no_shape(names[2])?
            .dequantize(&dev)?
            .to_vec2::<f32>()?;
        assert_eq!(loaded, expected);
        Ok(())
    }
}
