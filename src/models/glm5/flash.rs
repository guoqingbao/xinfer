use super::*;
use attention_rs::deepseek_v4 as hc;
use candle_nn::ops::sigmoid;

pub(super) struct Hyper {
    projection: Tensor,
    base: Tensor,
    scale: Tensor,
    norm_eps: f64,
    eps: f64,
    iters: usize,
}
impl Hyper {
    pub fn load(v: &VarBuilderX, name: &str, l: &Load) -> Result<Self> {
        let get = |role: &str, s: Vec<usize>| {
            weight(
                v,
                &format!("hc_{name}_{role}{}", l.name("", ".weight")),
                s,
                DType::F32,
            )
        };
        Ok(Self {
            projection: get("fn", vec![24, 4 * l.c.hidden_size])?,
            base: get("base", vec![24])?,
            scale: get("scale", vec![3])?,
            norm_eps: l.c.rms_norm_eps,
            eps: l.p.hc_eps,
            iters: l.p.hc_sinkhorn_iters,
        })
    }

    pub fn apply(
        branch: Option<&Self>,
        x: &Tensor,
        f: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let Some(m) = branch else { return x + f(x)? };
        let (n, _, d) = x.dims3()?;
        if x.device().is_cuda() && x.dtype() == DType::BF16 && d % 128 == 0 {
            let mixes = hc::hc_mixes(&x.contiguous()?, &m.projection, 4, d, 24, m.norm_eps as f32)?;
            let (input, post, comb) =
                hc::hc_pre_from_mixes(x, &mixes, &m.scale, &m.base, 4, d, m.iters, m.eps as f32)?;
            return hc::hc_post(&f(&input)?, x, &post, &comb, 4, d);
        }
        let residual = x.to_dtype(DType::F32)?;
        let flat = residual.reshape((n, 4 * d))?;
        let normalized =
            flat.broadcast_div(&(flat.sqr()?.mean_keepdim(1)? + m.norm_eps)?.sqrt()?)?;
        let mixes = normalized.matmul(&m.projection.t()?)?;
        let part = |i: usize, offset, len| {
            mixes
                .narrow(1, offset, len)?
                .broadcast_mul(&m.scale.get(i)?)?
                .broadcast_add(&m.base.narrow(0, offset, len)?)
        };
        let pre = (sigmoid(&part(0, 0, 4)?)? + m.eps)?;
        let post = (sigmoid(&part(1, 4, 4)?)? * 2.)?;
        let mut comb = (candle_nn::ops::softmax(&part(2, 8, 16)?.reshape((n, 4, 4))?, 2)? + m.eps)?;
        for i in 0..m.iters {
            if i > 0 {
                comb = comb.broadcast_div(&(comb.sum_keepdim(2)? + m.eps)?)?;
            }
            comb = comb.broadcast_div(&(comb.sum_keepdim(1)? + m.eps)?)?;
        }
        let y = f(&pre
            .unsqueeze(1)?
            .matmul(&residual)?
            .squeeze(1)?
            .to_dtype(x.dtype())?)?;
        (comb.transpose(1, 2)?.contiguous()?.matmul(&residual)?
            + post
                .unsqueeze(2)?
                .broadcast_mul(&y.to_dtype(DType::F32)?.unsqueeze(1)?)?)?
        .to_dtype(x.dtype())
    }
}

pub(super) struct Kda {
    input: Linear,
    conv: Tensor,
    fg: Tensor,
    rate: Tensor,
    bias: Tensor,
    norm: Tensor,
    eps: f64,
    output: Linear,
    h: usize,
    d: usize,
    lower: f64,
}

#[derive(Clone)]
pub(super) struct State {
    history: Tensor,
    memory: Tensor,
}

impl Kda {
    pub fn load(v: &VarBuilderX, l: &Load, c: &config::LinearConfig) -> Result<Self> {
        let a = v.pp("self_attn");
        let v = if l.gg { v } else { &a };
        let (h, d, w) = (c.num_heads, c.head_dim, l.c.hidden_size);
        let inner = h * d;
        let conv = |key: &str| {
            weight(
                v,
                &l.name(
                    &format!("{key}_conv1d.weight"),
                    &format!("ssm_conv1d_{key}.weight"),
                ),
                (inner, 1, 4),
                DType::F32,
            )?
            .reshape((inner, 4))
        };
        let conv = Tensor::cat(&[conv("q")?, conv("k")?, conv("v")?], 0)?
            .t()?
            .contiguous()?;
        let a = weight(v, l.name("A_log", "ssm_a"), h, DType::F32)?;
        let rate = if l.gg { a.neg()? } else { a.exp()? };
        let pack = |a, b, o| l.matrix(&v.pp(l.name(a, b)), o, w);
        let input = Linear::new(
            Tensor::cat(
                &[
                    pack("q_proj", "attn_q", inner)?,
                    pack("k_proj", "attn_k", inner)?,
                    pack("v_proj", "attn_v", inner)?,
                    pack("b_proj", "ssm_beta", h)?,
                    pack("f_a_proj", "ssm_f_a", d)?,
                    pack("g_a_proj", "ssm_g_a", d)?,
                ],
                0,
            )?,
            None,
        );
        Ok(Self {
            input,
            fg: Tensor::stack(
                &[
                    l.matrix(&v.pp(l.name("f_b_proj", "ssm_f_b")), inner, d)?,
                    l.matrix(&v.pp(l.name("g_b_proj", "ssm_g_b")), inner, d)?,
                ],
                0,
            )?
            .transpose(1, 2)?
            .contiguous()?,
            norm: weight(v, l.name("o_norm.weight", "ssm_norm.weight"), d, DType::F32)?,
            eps: l.c.rms_norm_eps,
            output: l.linear(v, "o_proj", "attn_output", inner, w)?,
            conv,
            rate,
            bias: weight(v, l.name("dt_bias", "ssm_dt.bias"), inner, DType::F32)?,
            h,
            d,
            lower: c.gate_lower_bound,
        })
    }
    pub fn forward(&self, x: &Tensor, rows: &mut [Row], layer: usize) -> Result<Tensor> {
        let (n, h, d) = (x.dim(0)?, self.h, self.d);
        // All sequences share the input GEMM, the two low-rank up
        // projections (one batched GEMM) and the output GEMM.
        let packed = self.input.forward(x)?;
        let low = packed
            .narrow(1, 3 * h * d + h, 2 * d)?
            .reshape((n, 2, d))?
            .transpose(0, 1)?
            .contiguous()?;
        let fg = low.matmul(&self.fg)?;
        let mut outputs = Vec::with_capacity(rows.len());
        for row in rows {
            let slot = &mut row.state.linear[layer];
            let state = match slot.take() {
                Some(s) => s,
                None => State {
                    history: Tensor::zeros((3, h * d * 3), x.dtype(), x.device())?,
                    memory: Tensor::zeros((h, d, d), DType::F32, x.device())?,
                },
            };
            let chunk = |t: &Tensor| t.narrow(0, row.begin, row.step.n);
            let (y, history, memory) = attention_rs::kda::forward(
                &chunk(&packed)?,
                &chunk(&fg.get(0)?)?,
                &chunk(&fg.get(1)?)?,
                &state.history,
                &self.conv,
                &self.rate,
                &self.bias,
                &self.norm,
                &state.memory,
                self.lower,
                self.eps,
            )?;
            *slot = Some(State { history, memory });
            outputs.push(y);
        }
        self.output.forward(&Tensor::cat(&outputs, 0)?)
    }
}
