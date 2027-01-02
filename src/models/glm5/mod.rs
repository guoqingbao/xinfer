//! Text backbones for GLM-5.3 (shared DSA), Flash (KDA + KPool) and 5.4 (loop).
mod attention;
pub(crate) mod config;
mod flash;
mod weights;
use crate::models::layers::{distributed::Comm, VarBuilderX};
use crate::utils::{
    config::{Config, KvCacheDtype},
    image::ImageData,
    progress::ProgressLike,
};
use attention::{Cache, Mla, Scratch, Step};
use attention_rs::InputMetadata;
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Linear, RmsNorm};
use config::Plan;
use flash::{Hyper, Kda};
use parking_lot::{Mutex, RwLock};
use std::{
    collections::{HashMap, VecDeque},
    rc::Rc,
    sync::Arc,
};
use weights::{norm, weight, Ffn, Load};

enum Mixer {
    Kda(Kda),
    Sparse(Mla),
}
struct Layer {
    attn: Mixer,
    ffn: Ffn,
    an: RmsNorm,
    fnorm: RmsNorm,
    ah: Option<Hyper>,
    fh: Option<Hyper>,
    owner: usize,
}

// All updates allocate fresh tensors. Prefix snapshots can share the old
// storage even when several requests branch from the same boundary.
#[derive(Clone)]
struct State {
    offset: usize,
    linear: Vec<Option<flash::State>>,
    window: Vec<Option<Tensor>>,
}
#[derive(Default)]
struct States {
    active: HashMap<usize, State>,
    snapshots: VecDeque<(u64, State, bool)>,
    capacity: usize,
}
struct Row {
    id: usize,
    begin: usize,
    step: Step,
    state: State,
    scratch: Vec<Scratch>,
}

pub struct Glm5 {
    p: Plan,
    embedding: Tensor,
    layers: Vec<Layer>,
    gates: Vec<Linear>,
    norm: RmsNorm,
    output: Linear,
    theta: f64,
    states: Mutex<States>,
}
impl Glm5 {
    pub fn new(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        c: &Config,
        dt: DType,
        _: bool,
        _: &Device,
        reporter: Arc<RwLock<Box<dyn ProgressLike>>>,
    ) -> Result<Self> {
        let p = Plan::parse(c)?;
        if c.kvcache_dtype != KvCacheDtype::Auto || c.mtp_enabled || c.quant.is_some() {
            candle_core::bail!(
                "GLM-5 family requires native KV, no MTP and checkpoint quantization"
            )
        }
        let gg = vb.is_qvar_builder();
        let l = Load {
            c,
            p: &p,
            dt,
            gg,
            comm,
        };
        let w = c.hidden_size;
        let vocab = c
            .vocab_size
            .ok_or_else(|| candle_core::Error::Msg("missing GLM vocabulary size".into()))?;
        let v = if gg {
            vb.clone()
        } else if p.loop_layers > 0 || p.linear_attn_config.is_some() {
            vb.pp("model.language_model")
        } else {
            vb.pp("model")
        };
        let embedding = weight(
            &v,
            l.name("embed_tokens.weight", "token_embd.weight"),
            (vocab, w),
            dt,
        )?;
        let mut layers = vec![];
        let mut owner = 0;
        for i in 0..c.num_hidden_layers {
            let a = v.pp(&format!("{}.{i}", l.name("layers", "blk")));
            if p.full(i) {
                owner = i
            }
            let attn = if p.linear(i) {
                Mixer::Kda(Kda::load(&a, &l, p.linear_attn_config.as_ref().unwrap())?)
            } else {
                Mixer::Sparse(Mla::load(&a, &l, p.full(i))?)
            };
            let hyper = |role| {
                p.linear_attn_config
                    .as_ref()
                    .map(|_| Hyper::load(&a, role, &l))
                    .transpose()
            };
            layers.push(Layer {
                attn,
                owner,
                ffn: Ffn::load(&a, i, &l)?,
                an: norm(
                    &a,
                    l.name("input_layernorm", "attn_norm"),
                    w,
                    c.rms_norm_eps,
                    dt,
                )?,
                fnorm: norm(
                    &a,
                    l.name("post_attention_layernorm", "ffn_norm"),
                    w,
                    c.rms_norm_eps,
                    dt,
                )?,
                ah: hyper("attn")?,
                fh: hyper("ffn")?,
            });
            reporter.write().set_progress(i + 1);
        }
        let mut gates = vec![];
        for i in 0..p.loop_cycles {
            let g = vb.pp(&format!(
                "{}_{i}",
                l.name("loop_region_gate_1", "loop_gate")
            ));
            gates.push(Linear::new(
                weight(&g, "weight", (1, w), DType::F32)?,
                Some(weight(&g, "bias", 1, DType::F32)?),
            ));
        }
        let norm = norm(&v, l.name("norm", "output_norm"), w, c.rms_norm_eps, dt)?;
        let output = l.linear(vb, "lm_head", "output", w, vocab)?;
        Ok(Self {
            p,
            layers,
            embedding,
            output,
            norm,
            gates,
            theta: c.rope_theta.unwrap_or(8000000.),
            states: Mutex::default(),
        })
    }
    pub fn get_vocab_size(&self) -> usize {
        self.embedding.dims()[0]
    }
    pub(crate) fn stateful(&self) -> bool {
        !self.gates.is_empty() || self.p.linear_attn_config.is_some()
    }
    pub(crate) fn release_sequence_state(&self, id: usize) {
        self.states.lock().active.remove(&id);
    }
    pub(crate) fn set_mamba_prefix_cache_capacity(&self, n: usize) {
        self.states.lock().capacity = n;
    }
    pub(crate) fn has_mamba_prefix_state(&self, hash: u64) -> bool {
        self.states.lock().snapshots.iter().any(|e| e.0 == hash)
    }
    pub(crate) fn remove_mamba_prefix_state(&self, hash: u64) -> bool {
        let mut s = self.states.lock();
        let old = s.snapshots.len();
        s.snapshots.retain(|e| e.0 != hash);
        old != s.snapshots.len()
    }
    pub(crate) fn capture_mamba_prefix_state(
        &self,
        id: usize,
        hash: u64,
        preserve: bool,
    ) -> Result<bool> {
        let mut s = self.states.lock();
        let Some(state) = s.active.get(&id).cloned() else {
            return Ok(false);
        };
        if s.capacity == 0 {
            return Ok(false);
        }
        if s.snapshots.iter().any(|e| e.0 == hash) {
            return Ok(true);
        }
        if s.snapshots.len() >= s.capacity {
            let pos = s.snapshots.iter().position(|e| !e.2).unwrap_or(0);
            s.snapshots.remove(pos);
        }
        s.snapshots.push_back((hash, state, preserve));
        Ok(true)
    }
    pub(crate) fn restore_mamba_prefix_state(&self, id: usize, hash: u64) -> Result<bool> {
        let mut s = self.states.lock();
        let Some(i) = s.snapshots.iter().position(|e| e.0 == hash) else {
            return Ok(false);
        };
        let entry = s.snapshots.remove(i).unwrap();
        s.active.insert(id, entry.1.clone());
        s.snapshots.push_back(entry);
        Ok(true)
    }
    fn visit(
        &self,
        mut x: Tensor,
        range: std::ops::Range<usize>,
        second: bool,
        rows: &mut [Row],
        cache: Option<&[Cache]>,
        prefill: bool,
    ) -> Result<Tensor> {
        for i in range {
            let l = &self.layers[i];
            x = Hyper::apply(l.ah.as_ref(), &x, |z| {
                let inputs = l.an.forward(z)?;
                let m = match &l.attn {
                    Mixer::Kda(m) => return m.forward(&inputs, rows, i),
                    Mixer::Sparse(m) => m,
                };
                let mut outputs = Vec::with_capacity(rows.len());
                for row in rows.iter_mut() {
                    let input = inputs.narrow(0, row.begin, row.step.n)?;
                    let (prev, cur) = row.scratch.split_at_mut(i);
                    let shared = (l.owner < i).then(|| &prev[l.owner].picks);
                    outputs.push(m.forward(
                        &input,
                        &row.step,
                        &self.p,
                        cache.map(|c| &c[i]),
                        &mut cur[0],
                        shared,
                        second.then(|| &mut row.state.window[i]),
                    )?);
                }
                Tensor::cat(&outputs, 0)
            })?;
            x = Hyper::apply(l.fh.as_ref(), &x, |z| {
                l.ffn.forward(&l.fnorm.forward(z)?, prefill)
            })?;
        }
        Ok(x)
    }
    fn run(
        &self,
        ids: &Tensor,
        pos: &Tensor,
        cache: Option<&Vec<Cache>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
        embed: bool,
    ) -> Result<Tensor> {
        if images.is_some() || meta.is_mtp_verify {
            candle_core::bail!(
                "GLM-5 currently supports text generation without speculative verification"
            )
        }
        let num = self.layers.len();
        let n = ids.dim(0)?;
        let ends = meta
            .seqlens
            .clone()
            .unwrap_or_else(|| (1..=n as u32).collect());
        let positions = pos.to_dtype(DType::I64)?.to_vec1::<i64>()?;
        if n == 0
            || positions.len() != n
            || ends.last().copied() != Some(n as u32)
            || ends.first() == Some(&0)
            || ends.windows(2).any(|w| w[0] >= w[1])
            || cache.is_some_and(|c| c.len() != num)
            || meta
                .sequence_ids
                .as_ref()
                .is_some_and(|ids| ids.len() != ends.len())
        {
            candle_core::bail!("invalid GLM batch")
        }
        let mut x = self.embedding.index_select(ids, 0)?;
        let mut rows = vec![];
        let mut begin = 0;
        for (b, &end) in ends.iter().enumerate() {
            let len = end as usize - begin;
            let id = meta.sequence_ids.as_ref().map_or(b, |v| v[b]);
            let past = positions[begin] as usize;
            if past >= 1 << 24
                || positions[begin..end as usize]
                    .iter()
                    .enumerate()
                    .any(|(i, &v)| v != (past + i) as i64)
            {
                candle_core::bail!("invalid GLM positions")
            }
            let state = if self.stateful() && past > 0 {
                self.states
                    .lock()
                    .active
                    .get(&id)
                    .filter(|s| s.offset == past)
                    .cloned()
                    .ok_or_else(|| {
                        candle_core::Error::Msg(format!("missing GLM state at {past} for {id}"))
                    })?
            } else {
                State {
                    offset: 0,
                    linear: vec![None; num],
                    window: vec![None; num],
                }
            };
            let step = Step::new(
                len,
                past,
                cache.map(|c| &c[0]),
                meta.block_tables_host
                    .as_ref()
                    .and_then(|v| v.get(b))
                    .map(Vec::as_slice),
                self.p.qk_rope_head_dim,
                self.theta,
                &x,
            )?;
            rows.push(Row {
                id,
                begin,
                step,
                state,
                scratch: (0..num).map(|_| Scratch::default()).collect(),
            });
            begin = end as usize;
        }
        if self.p.linear_attn_config.is_some() {
            x = x.unsqueeze(1)?.repeat((1, 4, 1))?
        }
        let start = self.p.loop_prelude_layers;
        let end = start + self.p.loop_layers;
        let mut visit = |x, range, second| {
            self.visit(
                x,
                range,
                second,
                &mut rows,
                cache.map(Vec::as_slice),
                meta.is_prefill,
            )
        };
        if !self.gates.is_empty() {
            x = visit(x, 0..start, false)?;
            for (i, gate) in self.gates.iter().enumerate() {
                let a = x.to_dtype(DType::F32)?;
                let norm =
                    a.broadcast_div(&(a.sqr()?.mean_keepdim(1)? + f32::EPSILON as f64)?.sqrt()?)?;
                let beta = candle_nn::ops::sigmoid(&gate.forward(&norm)?)?;
                let y = visit(x, start..end, i > 0)?.to_dtype(DType::F32)?;
                x = (&a + (y - &a)?.broadcast_mul(&beta)?)?.to_dtype(self.embedding.dtype())?;
            }
        }
        x = visit(x, end..num, false)?;
        if !embed {
            let last =
                Tensor::from_vec(ends.iter().map(|v| v - 1).collect(), ends.len(), x.device())?;
            x = x.index_select(&last, 0)?;
        }
        if self.p.linear_attn_config.is_some() {
            x = x
                .to_dtype(DType::F32)?
                .mean(1)?
                .to_dtype(self.embedding.dtype())?
        }
        let y = self.norm.forward(&x)?;
        let y = if embed {
            y
        } else {
            self.output.forward(&y)?.to_dtype(DType::F32)?
        };
        if self.stateful() && cache.is_some() {
            let mut states = self.states.lock();
            for mut row in rows {
                row.state.offset = row.step.past + row.step.n;
                states.active.insert(row.id, row.state);
            }
        }
        Ok(y)
    }
    pub fn forward(
        &self,
        ids: &Tensor,
        pos: &Tensor,
        cache: Option<&Vec<Cache>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
    ) -> Result<Tensor> {
        self.run(ids, pos, cache, meta, images, false)
    }
    pub fn forward_embedding(
        &self,
        ids: &Tensor,
        pos: &Tensor,
        cache: Option<&Vec<Cache>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
    ) -> Result<Tensor> {
        self.run(ids, pos, cache, meta, images, true)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests;
