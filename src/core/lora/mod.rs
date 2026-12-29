//! LoRA weights live on the runner. Only the synchronous model construction and
//! forward calls need a thread-local view, just like the linear prefill flag.
mod loader;

use crate::utils::config::{EngineConfig, SamplingParams};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::var_builder::Shard;
use std::{cell::RefCell, collections::HashMap, sync::Arc};

#[derive(Clone, Debug)]
struct Projection {
    input: usize,
    output: usize,
    // A row-parallel projection shards A. Other projections shard B, with
    // separate ranges for the Q, K and V pieces of a packed GDN projection.
    input_range: (usize, usize),
    output_ranges: Vec<(usize, usize)>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Site(usize);

type Sites = HashMap<String, (Site, Projection)>;

thread_local! {
    static BUILD: RefCell<Option<Sites>> = const { RefCell::new(None) };
    static ACTIVE: RefCell<Option<Batch>> = const { RefCell::new(None) };
}

#[cfg(any(test, feature = "cuda", feature = "metal-graph"))]
pub(crate) fn active() -> bool {
    ACTIVE.with(|slot| slot.borrow().is_some())
}

/// Record only sites actually constructed by this model. No paths or site tables
/// are allocated for engines without adapters.
pub(crate) struct Capture;
impl Capture {
    pub fn start() -> Self {
        BUILD.with(|s| s.replace(Some(Sites::new())));
        Self
    }

    pub fn finish(
        self,
        cfg: &EngineConfig,
        device: &Device,
        dtype: DType,
        interleaved_head_dim: Option<usize>,
    ) -> Result<Catalog> {
        let sites = BUILD.with(|s| s.take()).unwrap_or_default();
        let mut catalog = Catalog {
            sites,
            interleaved_head_dim,
            device: device.clone(),
            dtype,
            adapters: HashMap::new(),
            bytes: 0,
        };
        for (name, source) in &cfg.lora.adapters {
            catalog.load(name, source, cfg)?;
        }
        Ok(catalog)
    }
}
impl Drop for Capture {
    fn drop(&mut self) {
        BUILD.with(|s| s.take());
    }
}

/// Map PEFT and runtime prefixes to the same full layer-relative path. Keep
/// the enclosing block so that an expert or indexer cannot match a dense layer.
fn canonical(path: &str) -> &str {
    let path = path.strip_prefix("base_model.model.").unwrap_or(path);
    for prefix in [
        "model.layers.",
        "model.language_model.layers.",
        "language_model.model.layers.",
        "language_model.layers.",
        "layers.",
    ] {
        if let Some(rest) = path.strip_prefix(prefix) {
            return rest;
        }
    }
    path
}

/// GGUF stores standard projections directly under blk.N. Restore the
/// logical module only for runtime sites, keeping PEFT target validation strict.
fn site_key(path: &str, leaf: &str) -> Option<String> {
    if let Some(block) = path.strip_prefix("blk.") {
        let layer = block.parse::<usize>().ok()?;
        let module = match leaf {
            "q_proj" | "k_proj" | "v_proj" | "o_proj" => "self_attn",
            "gate_proj" | "up_proj" | "down_proj" => "mlp",
            "in_proj_qkv" | "in_proj_z" | "in_proj_b" | "in_proj_a" | "out_proj" => "linear_attn",
            _ => return None,
        };
        return Some(format!("{layer}.{module}.{leaf}"));
    }
    Some(format!("{}.{leaf}", canonical(path)))
}

impl Site {
    pub fn new(path: &str, leaf: &str, input: usize, output: usize, shard: Shard) -> Option<Self> {
        Self::packed(path, leaf, input, &[output], shard)
    }

    pub fn packed(
        path: &str,
        leaf: &str,
        input: usize,
        widths: &[usize],
        shard: Shard,
    ) -> Option<Self> {
        BUILD.with(|cell| {
            let mut table = cell.borrow_mut();
            let sites = table.as_mut()?;
            let key = site_key(path, leaf)?;
            let site = Self(sites.len());
            let world = shard.world_size.max(1);
            let mut offset = 0;
            let mut output_ranges = Vec::new();
            for &width in widths {
                let local = if shard.dim == 0 { width / world } else { width };
                let start = if shard.dim == 0 {
                    shard.rank * local
                } else {
                    0
                };
                output_ranges.push((offset + start, local));
                offset += width;
            }
            let input_range = if shard.dim == 1 {
                (shard.rank * (input / world), input / world)
            } else {
                (0, input)
            };
            Some(
                sites
                    .entry(key)
                    .or_insert_with(|| {
                        (
                            site,
                            Projection {
                                input,
                                output: offset,
                                input_range,
                                output_ranges,
                            },
                        )
                    })
                    .0,
            )
        })
    }

    pub fn selected(self) -> bool {
        ACTIVE.with(|slot| {
            slot.borrow()
                .as_ref()
                .is_some_and(|batch| batch.targets(self))
        })
    }

    pub fn apply(self, x: &Tensor, base: Tensor) -> Result<Tensor> {
        ACTIVE.with(|cell| match cell.borrow().as_ref() {
            None => Ok(base),
            Some(batch) => batch.apply(self, x, base),
        })
    }
}

struct Weights {
    a: Tensor,
    b: Tensor,
}
struct Adapter {
    weights: Vec<Option<Weights>>,
    bytes: u64,
}

pub(crate) struct Catalog {
    sites: Sites,
    interleaved_head_dim: Option<usize>,
    device: Device,
    dtype: DType,
    adapters: HashMap<String, Arc<Adapter>>,
    bytes: u64,
}

impl Catalog {
    pub fn load(&mut self, name: &str, source: &str, cfg: &EngineConfig) -> Result<()> {
        if !valid_name(name) || self.adapters.contains_key(name) {
            candle_core::bail!("Invalid or duplicate LoRA name '{name}'");
        }
        if self.adapters.len() >= cfg.lora.max_tenants {
            candle_core::bail!("LoRA adapter count exceeds --lora-max-tenants");
        }
        let adapter = loader::load(self, source, cfg)?;
        self.bytes += adapter.bytes;
        crate::log_info!(
            "LoRA '{name}' loaded {} projections ({} bytes on this rank)",
            adapter.weights.iter().flatten().count(),
            adapter.bytes
        );
        self.adapters.insert(name.to_owned(), Arc::new(adapter));
        Ok(())
    }

    // Startup weights already count against free device memory.
    pub fn remaining_reserve(&self, cfg: &EngineConfig) -> u64 {
        if cfg.lora.admin_dir.is_some() {
            cfg.lora.max_bytes.saturating_sub(self.bytes)
        } else {
            0
        }
    }

    pub fn unload(&mut self, name: &str) -> bool {
        if let Some(adapter) = self.adapters.remove(name) {
            self.bytes -= adapter.bytes;
            true
        } else {
            false
        }
    }

    pub fn enter<'a>(
        &self,
        rows: impl Iterator<Item = (&'a SamplingParams, usize)>,
    ) -> Result<Option<Guard>> {
        let mut batch = Batch::default();
        for (params, len) in rows {
            if params.lora_adapters.is_empty() {
                batch.rows += len;
                continue;
            }
            let adapters = params
                .lora_adapters
                .iter()
                .map(|name| {
                    self.adapters.get(name).cloned().ok_or_else(|| {
                        candle_core::Error::msg(format!("LoRA '{name}' is unavailable"))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            batch.push(adapters, len);
        }
        if batch.segments.is_empty() {
            return Ok(None);
        }
        Ok(Some(Guard(ACTIVE.with(|slot| slot.replace(Some(batch))))))
    }
}

pub(crate) fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.trim() == name
        && !name.contains([':', '+'])
        && !name.chars().any(char::is_control)
}

pub(crate) struct Guard(Option<Batch>);
impl Drop for Guard {
    fn drop(&mut self) {
        ACTIVE.with(|s| s.replace(self.0.take()));
    }
}

#[derive(Default)]
struct Batch {
    rows: usize,
    segments: Vec<Segment>,
}
struct Segment {
    start: usize,
    len: usize,
    adapters: Vec<Arc<Adapter>>,
}

impl Batch {
    // Coalesce adjacent requests with the same ordered stack. The common
    // homogeneous case needs just two matmuls per targeted projection.
    fn push(&mut self, adapters: Vec<Arc<Adapter>>, len: usize) {
        let start = self.rows;
        self.rows += len;
        if let Some(last) = self.segments.last_mut() {
            if last.start + last.len == start
                && last.adapters.len() == adapters.len()
                && last
                    .adapters
                    .iter()
                    .zip(&adapters)
                    .all(|(a, b)| Arc::ptr_eq(a, b))
            {
                last.len += len;
                return;
            }
        }
        self.segments.push(Segment {
            start,
            len,
            adapters,
        });
    }

    fn targets(&self, site: Site) -> bool {
        self.segments
            .iter()
            .any(|s| s.adapters.iter().any(|a| a.weights[site.0].is_some()))
    }

    fn apply(&self, site: Site, x: &Tensor, base: Tensor) -> Result<Tensor> {
        if !self.targets(site) {
            return Ok(base);
        }
        let (rows, _) = x.dims2()?;
        if rows != self.rows || base.dim(0)? != rows {
            candle_core::bail!(
                "LoRA token count mismatch: expected {}, got {rows}",
                self.rows
            );
        }
        if let [segment] = self.segments.as_slice() {
            if segment.len == rows {
                return segment.apply(site, x, base);
            }
        }
        let mut parts = Vec::new();
        let mut cursor = 0;
        for segment in &self.segments {
            let Segment { start, len, .. } = segment;
            if *start > cursor {
                parts.push(base.narrow(0, cursor, *start - cursor)?);
            }
            let y = segment.apply(
                site,
                &x.narrow(0, *start, *len)?,
                base.narrow(0, *start, *len)?,
            )?;
            cursor = *start + *len;
            parts.push(y);
        }
        if cursor < rows {
            parts.push(base.narrow(0, cursor, rows - cursor)?);
        }
        Tensor::cat(&parts, 0)
    }
}

impl Segment {
    fn apply(&self, site: Site, x: &Tensor, mut y: Tensor) -> Result<Tensor> {
        for w in self
            .adapters
            .iter()
            .filter_map(|a| a.weights[site.0].as_ref())
        {
            let input = x.to_dtype(w.a.dtype())?.contiguous()?;
            let delta = input.matmul(&w.a)?.matmul(&w.b)?.to_dtype(y.dtype())?;
            y = y.add(&delta)?;
        }
        Ok(y)
    }
}

pub(crate) fn admin_source(root: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
    let path = std::path::Path::new(name);
    if path.file_name()? != path.as_os_str() {
        return None;
    }
    let dir = root.join(path).canonicalize().ok()?;
    (dir.is_dir() && dir.parent() == Some(root)).then_some(dir)
}
