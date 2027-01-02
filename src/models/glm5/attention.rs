//! Absorbed MLA. Only index keys are pooled. Pass one of a loop reads
//! immutable pass-zero pages and appends a separate local attention window.
use super::*;
use candle_nn::{ops::softmax_last_dim, LayerNorm};

pub(super) type Cache = (Tensor, Tensor);
pub(super) struct Step {
    pub n: usize,
    pub past: usize,
    slots: Vec<u32>,
    indices: Option<Tensor>,
    rope: Option<(Tensor, Tensor)>,
}
impl Step {
    pub fn new(
        n: usize,
        past: usize,
        c: Option<&Cache>,
        table: Option<&[u32]>,
        r: usize,
        theta: f64,
        x: &Tensor,
    ) -> Result<Self> {
        let total = past + n;
        let mut slots = Vec::new();
        let indices = if let Some((k, v)) = c {
            let bs = if k.rank() == 5 { v.dim(3)? } else { k.dim(1)? };
            let blocks = k.dim(0)?;
            let table = table.unwrap_or_default();
            if bs == 0
                || table.len() < total.div_ceil(bs)
                || table[..total.div_ceil(bs)]
                    .iter()
                    .any(|&b| b as usize >= blocks)
                || blocks * bs > u32::MAX as usize
            {
                candle_core::bail!("invalid GLM page table")
            }
            slots.extend((0..total).map(|i| (table[i / bs] as usize * bs + i % bs) as u32));
            Some(Tensor::from_slice(&slots, total, x.device())?)
        } else {
            if past > 0 {
                candle_core::bail!("missing GLM cache")
            }
            None
        };
        let rope = if r == 0 {
            None
        } else {
            let inv = (0..r / 2)
                .map(|i| theta.powf(-((2 * i) as f64) / r as f64) as f32)
                .collect::<Vec<_>>();
            let a = Tensor::arange(past as f32, total as f32, x.device())?
                .unsqueeze(1)?
                .broadcast_mul(&Tensor::from_vec(inv, (1, r / 2), x.device())?)?;
            Some((a.cos()?, a.sin()?))
        };
        Ok(Self {
            n,
            past,
            slots,
            indices,
            rope,
        })
    }
    fn rotate(&self, t: &Tensor) -> Result<Tensor> {
        let Some((cos, sin)) = &self.rope else {
            return Ok(t.clone());
        };
        let x = t
            .transpose(0, 1)?
            .unsqueeze(0)?
            .contiguous()?
            .to_dtype(DType::F32)?;
        candle_nn::rotary_emb::rope_i(&x, cos, sin)?
            .squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?
            .to_dtype(t.dtype())
    }
    fn pages(&self, cache: &Cache, rows: &Tensor, write: bool) -> Result<Tensor> {
        let (k, v) = cache;
        let bs = if k.rank() == 5 { v.dim(3)? } else { k.dim(1)? };
        let len = k.dim(0)? * bs;
        let split = k.elem_count() / len;
        let width = rows.dim(1)?;
        if split * 2 < width
            || k.dtype() != rows.dtype()
            || v.dtype() != k.dtype()
            || v.elem_count() != k.elem_count()
        {
            candle_core::bail!("invalid GLM cache layout")
        }
        let idx = self.indices.as_ref().unwrap();
        let dest = idx.narrow(0, self.past, self.n)?;
        let count = if write { self.past } else { self.past + self.n };
        let data = rows.pad_with_zeros(1, 0, split * 2 - width)?;
        let mut parts = vec![];
        for (i, c) in [k, v].iter().enumerate() {
            let dst = c.reshape((len, split))?;
            if write {
                let source = data.narrow(1, i * split, split)?.contiguous()?;
                if dst.device().is_cuda() {
                    attention_rs::qwen4::qsa_store_groups(&source, &dst, &dest)?;
                } else {
                    for (j, &slot) in self.slots[self.past..].iter().enumerate() {
                        dst.slice_set(&source.narrow(0, j, 1)?, 0, slot as usize)?
                    }
                }
            }
            if count > 0 {
                let ids = idx.narrow(0, 0, count)?;
                parts.push(if dst.device().is_cuda() {
                    attention_rs::qwen4::qsa_gather_groups(&dst, &ids, split)?
                } else {
                    dst.index_select(&ids, 0)?
                });
            }
        }
        if count == 0 {
            return Ok(rows.clone());
        }
        let hist = Tensor::cat(&parts, 1)?.narrow(1, 0, width)?.contiguous()?;
        if write {
            Tensor::cat(&[&hist, rows], 0)
        } else {
            Ok(hist)
        }
    }
}

struct Indexer {
    q: Linear,
    k: Linear,
    norm: LayerNorm,
    weights: Linear,
    pool: Option<(Linear, Tensor)>,
}
type Picks = Option<Tensor>;
impl Indexer {
    fn load(v: &VarBuilderX, l: &Load) -> Result<Self> {
        let p = l.p;
        let (d, h, w) = (p.index_head_dim, p.index_n_heads, l.c.hidden_size);
        let a = v.pp("indexer");
        let norm = |suffix: &str| weight(&a, &format!("k_norm.{suffix}"), d, l.dt);
        Ok(Self {
            q: l.linear(&a, "wq_b", "attn_q_b", p.q_lora_rank, h * d)?,
            k: l.linear(&a, "wk", "attn_k", w, d)?,
            norm: LayerNorm::new(norm("weight")?, norm("bias")?, 1e-6),
            weights: l.linear(&a, "weights_proj", "proj", w, h)?,
            pool: if let Some(g) = p.index_kpool {
                Some((
                    Linear::new(
                        weight(
                            v,
                            l.name(
                                "indexer.index_kpool_compress_gate",
                                "indexer_compressor_gate.weight",
                            ),
                            (d, w),
                            l.dt,
                        )?,
                        None,
                    ),
                    weight(
                        v,
                        l.name(
                            "indexer.index_kpool_compress_ape",
                            "indexer_compressor_ape.weight",
                        ),
                        (g, d),
                        DType::F32,
                    )?,
                ))
            } else {
                None
            },
        })
    }
    fn rotate(&self, x: &Tensor, s: &Step, p: &Plan) -> Result<Tensor> {
        let r = p.qk_rope_head_dim;
        if r == 0 {
            return Ok(x.clone());
        }
        let a = s.rotate(&x.narrow(2, 0, r)?)?;
        if r == p.index_head_dim {
            return Ok(a);
        }
        Tensor::cat(&[a, x.narrow(2, r, p.index_head_dim - r)?], 2)
    }
    fn append(&self, rows: &mut Vec<Tensor>, x: &Tensor, s: &Step, p: &Plan) -> Result<()> {
        let k = self.norm.forward(&self.k.forward(x)?)?;
        rows.push(self.rotate(&k.unsqueeze(1)?, s, p)?.squeeze(1)?);
        if let Some((gate, _)) = &self.pool {
            rows.push(gate.forward(x)?)
        }
        Ok(())
    }
    fn select(
        &self,
        x: &Tensor,
        q: &Tensor,
        history: &Tensor,
        s: &Step,
        p: &Plan,
    ) -> Result<Picks> {
        let (h, d, g) = (
            p.index_n_heads,
            p.index_head_dim,
            p.index_kpool.unwrap_or(1),
        );
        let (budget, groups) = (p.index_topk / g, (s.past + s.n) / g);
        if groups <= budget {
            return Ok(None);
        }
        let offset = p.kv_lora_rank + p.qk_rope_head_dim;
        let part = |i| {
            history
                .narrow(0, 0, groups * g)?
                .narrow(1, offset + i * d, d)?
                .contiguous()?
                .to_dtype(DType::F32)
        };
        let keys = if let Some((_, ape)) = &self.pool {
            let logits = part(1)?.reshape((groups, g, d))?.broadcast_add(ape)?;
            let prob = candle_nn::ops::softmax(&logits, 1)?;
            (part(0)?.reshape((groups, g, d))? * prob)?.sum(1)?
        } else {
            part(0)?
        };
        let queries = self
            .rotate(&self.q.forward(q)?.reshape((s.n, h, d))?, s, p)?
            .to_dtype(DType::F32)?;
        let weights = self.weights.forward(x)?.to_dtype(DType::F32)?;
        use attention_rs::sort::ArgSortOp;
        // Bound the temporary [queries, index_heads, groups] matrix even
        // when a prefill chunk follows a long cached prefix.
        let tile = (8 * 1024 * 1024 / (h * groups)).max(1);
        let mut picks = Vec::new();
        let columns = Tensor::arange(0u32, groups as u32, x.device())?.unsqueeze(0)?;
        for start in (0..s.n).step_by(tile) {
            let n = (s.n - start).min(tile);
            let dots = queries
                .narrow(0, start, n)?
                .reshape((n * h, d))?
                .matmul(&keys.t()?)?
                .relu()?
                .reshape((n, h, groups))?;
            let scores = dots
                .broadcast_mul(&weights.narrow(0, start, n)?.unsqueeze(2)?)?
                .sum(1)?;
            let counts = (1..=n)
                .map(|j| ((s.past + start + j) / g) as u32)
                .collect::<Vec<_>>();
            let counts = Tensor::from_vec(counts, (n, 1), x.device())?;
            let mask = counts.broadcast_gt(&columns)?;
            let scores = mask.where_cond(
                &scores,
                &Tensor::full(f32::NEG_INFINITY, (n, groups), x.device())?,
            )?;
            picks.push(scores.arg_sort(false)?.narrow(1, 0, budget)?.contiguous()?);
        }
        Ok(Some(Tensor::cat(&picks, 0)?))
    }
}

#[derive(Default)]
pub(super) struct Scratch {
    pub picks: Picks,
    rows: Option<Tensor>,
}
pub(super) struct Mla {
    qa: Linear,
    qn: RmsNorm,
    qb: Linear,
    kva: Linear,
    kvn: RmsNorm,
    k: Tensor,
    v: Tensor,
    o: Linear,
    index: Option<Indexer>,
    heads: usize,
}
impl Mla {
    pub fn load(v: &VarBuilderX, l: &Load, full: bool) -> Result<Self> {
        let a = v.pp("self_attn");
        let v = if l.gg { v } else { &a };
        let p = l.p;
        let (h, w, e) = (l.c.num_attention_heads, l.c.hidden_size, l.c.rms_norm_eps);
        let (q, r, d, b, f) = (
            p.q_lora_rank,
            p.kv_lora_rank,
            p.qk_nope_head_dim,
            p.qk_rope_head_dim,
            p.v_head_dim,
        );
        let (k, val) = if l.gg {
            (
                weight(v, "attn_k_b.weight", (h, r, d), l.dt)?.transpose(1, 2)?,
                weight(v, "attn_v_b.weight", (h, f, r), l.dt)?.transpose(1, 2)?,
            )
        } else {
            let kv = l
                .matrix(&v.pp("kv_b_proj"), h * (d + f), r)?
                .reshape((h, d + f, r))?;
            (kv.narrow(1, 0, d)?, kv.narrow(1, d, f)?.transpose(1, 2)?)
        };
        Ok(Self {
            qa: l.linear(v, "q_a_proj", "attn_q_a", w, q)?,
            qn: norm(v, l.name("q_a_layernorm", "attn_q_a_norm"), q, e, l.dt)?,
            qb: l.linear(v, "q_b_proj", "attn_q_b", q, h * (d + b))?,
            kva: l.linear(v, "kv_a_proj_with_mqa", "attn_kv_a_mqa", w, r + b)?,
            kvn: norm(v, l.name("kv_a_layernorm", "attn_kv_a_norm"), r, e, l.dt)?,
            k: k.contiguous()?,
            v: val.contiguous()?,
            o: l.linear(v, "o_proj", "attn_output", h * f, w)?,
            index: if full {
                Some(Indexer::load(v, l)?)
            } else {
                None
            },
            heads: h,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: &Tensor,
        s: &Step,
        p: &Plan,
        cache: Option<&Cache>,
        scratch: &mut Scratch,
        shared: Option<&Picks>,
        ring: Option<&mut Option<Tensor>>,
    ) -> Result<Tensor> {
        let (n, h, r, d, b) = (
            s.n,
            self.heads,
            p.kv_lora_rank,
            p.qk_nope_head_dim,
            p.qk_rope_head_dim,
        );
        let qa = self.qn.forward(&self.qa.forward(x)?)?;
        let q = self.qb.forward(&qa)?.reshape((n, h, d + b))?;
        let kv = self.kva.forward(x)?;
        let mut rows = vec![self.kvn.forward(&kv.narrow(1, 0, r)?.contiguous()?)?];
        let mut query = q
            .narrow(2, 0, d)?
            .transpose(0, 1)?
            .contiguous()?
            .matmul(&self.k)?
            .transpose(0, 1)?
            .contiguous()?;
        if b > 0 {
            query = Tensor::cat(&[query, s.rotate(&q.narrow(2, d, b)?)?], 2)?;
            rows.push(s.rotate(&kv.narrow(1, r, b)?.unsqueeze(1)?)?.squeeze(1)?);
        }
        let first = ring.is_none();
        if let Some(index) = &self.index {
            if first {
                index.append(&mut rows, x, s, p)?
            }
        }
        let current = Tensor::cat(&rows, 1)?;
        let history = if let Some(c) = cache {
            s.pages(c, &current, first)?
        } else if first {
            if p.loop_layers > 0 {
                scratch.rows = Some(current.clone())
            }
            current.clone()
        } else {
            scratch
                .rows
                .take()
                .ok_or_else(|| candle_core::Error::Msg("missing first GLM visit".into()))?
        };
        if let Some(index) = &self.index {
            if first {
                scratch.picks = index.select(x, &qa, &history, s, p)?
            }
        }
        let picks = shared.unwrap_or(&scratch.picks);
        let local = if let Some(slot) = ring {
            let all = match slot.take() {
                Some(old) => Tensor::cat(&[old, current], 0)?,
                None => current,
            };
            let len = all.dim(0)?;
            let keep = len.min(p.loop_swa_window);
            *slot = Some(all.narrow(0, len - keep, keep)?.copy()?);
            Some(all)
        } else {
            None
        };
        let kv = history.narrow(1, 0, r + b)?.contiguous()?;
        let g = p.index_kpool.unwrap_or(1);
        let scale = ((d + b) as f64).sqrt().recip();
        #[cfg(feature = "cuda")]
        if x.device().is_cuda()
            && matches!(x.dtype(), DType::BF16 | DType::F16)
            && r + b <= 576
            && p.index_topk <= 2048
            && p.loop_swa_window <= 128
        {
            let window = if local.is_some() {
                p.loop_swa_window
            } else {
                0
            };
            let y = attention_rs::glm_sparse::attention(
                &query,
                &kv,
                picks.as_ref(),
                local.as_ref(),
                r,
                p.index_topk / g,
                g,
                window,
                scale as f32,
            )?;
            return self.project(&y);
        }
        let mut outputs = vec![];
        for i in 0..n {
            let count = s.past + i + 1;
            let mut k = if count / g > p.index_topk / g {
                let ids = picks.as_ref().unwrap().get(i)?;
                let complete = count / g * g;
                let top = kv
                    .narrow(0, 0, complete)?
                    .reshape((count / g, g * (r + b)))?
                    .index_select(&ids, 0)?
                    .reshape((p.index_topk, r + b))?;
                if complete < count {
                    Tensor::cat(&[top, kv.narrow(0, complete, count - complete)?], 0)?
                } else {
                    top
                }
            } else {
                kv.narrow(0, 0, count)?
            };
            if let Some(all) = &local {
                let end = all.dim(0)? - n + i + 1;
                let len = end.min(p.loop_swa_window);
                k = Tensor::cat(&[k, all.narrow(0, end - len, len)?], 0)?;
            }
            let logits = (query.get(i)?.matmul(&k.t()?)?.to_dtype(DType::F32)? * scale)?;
            let y = softmax_last_dim(&logits)?
                .to_dtype(k.dtype())?
                .matmul(&k.narrow(1, 0, r)?.contiguous()?)?;
            outputs.push(y);
        }
        self.project(&Tensor::stack(&outputs, 0)?)
    }
    fn project(&self, y: &Tensor) -> Result<Tensor> {
        let n = y.dim(0)?;
        let y = y.transpose(0, 1)?.contiguous()?.matmul(&self.v)?;
        self.o
            .forward(&y.transpose(0, 1)?.contiguous()?.reshape((n, ()))?)
    }
}
