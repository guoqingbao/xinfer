use super::*;
use crate::models::layers::moe::{ue8m0_scales, FusedMoe, FusedMoeFp8, FusedMoeGGUF};

pub(super) fn weight(
    v: &VarBuilderX,
    name: &str,
    shape: impl Into<candle_core::Shape>,
    dt: DType,
) -> Result<Tensor> {
    v.get_with_hints_dtype(shape, name, Default::default(), dt)?
        .to_dtype(dt)
}

pub(super) fn norm(v: &VarBuilderX, name: &str, d: usize, eps: f64, dt: DType) -> Result<RmsNorm> {
    Ok(RmsNorm::new(
        weight(v, &format!("{name}.weight"), d, dt)?,
        eps,
    ))
}

pub(super) struct Load<'a> {
    pub c: &'a Config,
    pub p: &'a Plan,
    pub dt: DType,
    pub gg: bool,
    pub comm: Rc<Comm>,
}
impl Load<'_> {
    pub fn name<'a>(&self, hf: &'a str, gg: &'a str) -> &'a str {
        if self.gg {
            gg
        } else {
            hf
        }
    }
    // Only expand non-expert projections. Expert banks remain compressed.
    pub fn matrix(&self, v: &VarBuilderX, rows: usize, cols: usize) -> Result<Tensor> {
        if self.gg || !v.has_key("weight_scale_inv") {
            return weight(v, "weight", (rows, cols), self.dt);
        }
        let mx = self
            .c
            .quantization_config
            .as_ref()
            .is_some_and(|q| q.quant_method == "mxfp8");
        let (by, bx) = if mx { (1, 32) } else { (128, 128) };
        let shape = (rows.div_ceil(by), cols.div_ceil(bx));
        let mut scales = weight(v, "weight_scale_inv", shape, DType::F32)?;
        if mx {
            scales = ue8m0_scales(&scales)?
        }
        let bytes = weight(v, "weight", (rows, cols), DType::U8)?;
        let table = Tensor::from_vec(
            (0..=255)
                .map(candle_core::f8e4m3_decode)
                .collect::<Vec<_>>(),
            256,
            &v.device(),
        )?;
        let raw = table
            .index_select(&bytes.flatten_all()?.to_dtype(DType::U32)?, 0)?
            .reshape((rows, cols))?;
        let padded = raw
            .pad_with_zeros(0, 0, shape.0 * by - rows)?
            .pad_with_zeros(1, 0, shape.1 * bx - cols)?;
        padded
            .reshape((shape.0, by, shape.1, bx))?
            .broadcast_mul(&scales.reshape((shape.0, 1, shape.1, 1))?)?
            .reshape((shape.0 * by, shape.1 * bx))?
            .narrow(0, 0, rows)?
            .narrow(1, 0, cols)?
            .contiguous()?
            .to_dtype(self.dt)
    }
    pub fn linear(
        &self,
        v: &VarBuilderX,
        hf: &str,
        gg: &str,
        i: usize,
        o: usize,
    ) -> Result<Linear> {
        Ok(Linear::new(
            self.matrix(&v.pp(self.name(hf, gg)), o, i)?,
            None,
        ))
    }
}

enum Experts {
    Native(FusedMoe),
    Fp8(FusedMoeFp8),
    Gguf(FusedMoeGGUF),
}
pub(super) struct Ffn {
    gate: Linear,
    up: Linear,
    down: Linear,
    routed: Option<Experts>,
    limit: Option<f64>,
}
impl Ffn {
    pub fn load(v: &VarBuilderX, i: usize, l: &Load) -> Result<Self> {
        let c = l.c;
        let m = c.moe_cfg.as_ref().unwrap();
        let dense = i < m.first_k_dense_replace.unwrap_or(0);
        let limit = l.p.swiglu_limit;
        let routed = if dense {
            None
        } else if l.gg {
            let mut f = FusedMoeGGUF::new(c, v.clone(), l.comm.clone(), l.dt)?;
            f.swiglu_limit = limit;
            Some(Experts::Gguf(f))
        } else if let Some(q) = &c.quantization_config {
            let mut f = FusedMoeFp8::new(c, v.pp("mlp"), l.comm.clone(), l.dt, q)?;
            f.swiglu_limit = limit;
            Some(Experts::Fp8(f))
        } else {
            let mut f = FusedMoe::new(c, v.pp("mlp"), l.comm.clone(), l.dt)?;
            f.swiglu_limit = limit;
            Some(Experts::Native(f))
        };
        let w = if dense {
            c.intermediate_size
        } else {
            m.moe_intermediate_size * m.n_shared_experts.unwrap_or(1)
        };
        let d = c.hidden_size;
        let proj = |role: &str, input, output| {
            let hf = if dense { "mlp" } else { "mlp.shared_experts" };
            let suffix = if dense { "" } else { "_shexp" };
            l.linear(
                v,
                &format!("{hf}.{role}_proj"),
                &format!("ffn_{role}{suffix}"),
                input,
                output,
            )
        };
        Ok(Self {
            gate: proj("gate", d, w)?,
            up: proj("up", d, w)?,
            down: proj("down", w, d)?,
            routed,
            limit,
        })
    }
    pub fn forward(&self, x: &Tensor, prefill: bool) -> Result<Tensor> {
        let (mut gate, mut up) = (self.gate.forward(x)?, self.up.forward(x)?);
        let clipped = || {
            #[cfg(feature = "cuda")]
            if let Some(cap) = self.limit {
                if x.device().is_cuda() && x.dtype() == DType::BF16 {
                    return attention_rs::deepseek_v4::clipped_swiglu(&gate, &up, cap as f32);
                }
            }
            if let Some(cap) = self.limit {
                gate = gate.minimum(cap)?;
                up = up.clamp(-cap, cap)?
            }
            gate.silu()? * up
        };
        let shared = self.down.forward(&clipped()?)?;
        let experts = match &self.routed {
            None => return Ok(shared),
            Some(Experts::Native(m)) => m.forward(x, prefill)?,
            Some(Experts::Fp8(m)) => m.forward(x, prefill)?,
            Some(Experts::Gguf(m)) => m.forward(x, prefill)?,
        };
        shared + experts
    }
}
