use crate::models::layers::VarBuilderX;
use candle_core::{DType, IndexOp, Result, Tensor, WithDType};
use candle_nn::{var_builder::Shard, Module};
use candle_nn::{Embedding, LayerNorm, RmsNorm};
use either::Either;

pub struct NormX {
    norm: Either<RmsNorm, LayerNorm>,
    /// When set, forward uses DeepSeek-V4 ATen-order RMSNorm CUDA kernel
    /// (`rms_norm_v4`) instead of Candle's generic reduction. V4's 86 HC
    /// updates amplify last-bit F32 differences from the mean reduction.
    v4_weight: Option<Tensor>,
    v4_eps: f32,
    dtype: DType,
    /// Effective F32 RMSNorm weight for the fused CUDA and Metal kernels.  Set only for
    /// RMSNorm modules whose weight is F32, which is how quantized models keep
    /// norm statistics in F32 while activations stay BF16/F16.
    fused_weight: Option<Tensor>,
    eps: f32,
}
impl NormX {
    #[cfg(feature = "metal-graph")]
    pub(super) fn rms_parameters(&self) -> Option<(&Tensor, f32)> {
        self.fused_weight.as_ref().map(|weight| (weight, self.eps))
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        if let Some(weight) = &self.v4_weight {
            return self.forward_v4(xs, weight);
        }
        if let Some(weight) = &self.fused_weight {
            if let Some(out) = self.try_fused_forward(xs, weight)? {
                return Ok(out);
            }
        }
        let in_dtype = xs.dtype();
        if xs.dtype() != self.dtype {
            let converted = xs.to_dtype(self.dtype)?;
            let out = match &self.norm {
                Either::Left(norm) => norm.forward(&converted)?,
                Either::Right(norm) => norm.forward(&converted)?,
            };
            out.to_dtype(in_dtype)
        } else {
            let out = match &self.norm {
                Either::Left(norm) => norm.forward(xs)?,
                Either::Right(norm) => norm.forward(xs)?,
            };
            Ok(out)
        }
    }

    /// Fused residual-add + RMSNorm.
    ///
    /// Returns `(normalized, residual_sum)`; `residual_sum` is the dtype-rounded
    /// `x + residual` that the reference add produces before the norm.  Falls
    /// back to a separate add + norm on unsupported devices/layouts.
    pub fn forward_add(&self, x: &Tensor, residual: &Tensor) -> Result<(Tensor, Tensor)> {
        if let Some(weight) = &self.fused_weight {
            if let Some(out) = self.try_fused_add(x, residual, weight)? {
                return Ok(out);
            }
        }
        let sum = (x + residual)?;
        let normed = self.forward(&sum)?;
        Ok((normed, sum))
    }

    #[cfg(feature = "metal")]
    fn mixed_metal_norm(
        &self,
        x: &Tensor,
        residual: Option<&Tensor>,
        weight: &Tensor,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        if !x.device().is_metal()
            || !matches!(x.dtype(), DType::F16 | DType::BF16)
            || !x.is_contiguous()
            || !weight.is_contiguous()
            || x.elem_count() == 0
            || x.elem_count() > i32::MAX as usize
            || residual.is_some_and(|r| r.dtype() != x.dtype() || r.dims() != x.dims())
        {
            return Ok(None);
        }
        let dim = x.dim(candle_core::D::Minus1)?;
        let shape = (x.elem_count() / dim, dim);
        let residual = residual.map(|r| r.reshape(shape)).transpose()?;
        let (out, sum) = attention_rs::norm::rms_norm_mixed_metal(
            &x.reshape(shape)?,
            residual.as_ref(),
            weight,
            self.eps,
        )?;
        Ok(Some((
            out.reshape(x.shape())?,
            sum.map(|s| s.reshape(x.shape())).transpose()?,
        )))
    }

    /// One-launch RMSNorm for activations with F32 weights.
    fn try_fused_forward(&self, xs: &Tensor, weight: &Tensor) -> Result<Option<Tensor>> {
        #[cfg(feature = "metal")]
        if xs.device().is_metal() {
            return Ok(self.mixed_metal_norm(xs, None, weight)?.map(|(out, _)| out));
        }
        if !matches!(xs.device(), candle_core::Device::Cuda(_)) {
            return Ok(None);
        }
        let dims = xs.dims().to_vec();
        let Some(&dim) = dims.last() else {
            return Ok(None);
        };
        if dim == 0 || weight.dim(0)? != dim || xs.elem_count() % dim != 0 {
            return Ok(None);
        }
        let rows = xs.elem_count() / dim;
        let x = if xs.is_contiguous() {
            xs.clone()
        } else {
            xs.contiguous()?
        };
        let x = x.reshape((rows, dim))?;
        let out = attention_rs::norm::rms_norm(&x, weight, self.eps)?;
        Ok(Some(out.reshape(dims)?))
    }

    fn try_fused_add(
        &self,
        x: &Tensor,
        residual: &Tensor,
        weight: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        #[cfg(feature = "metal")]
        if x.device().is_metal() {
            return Ok(self
                .mixed_metal_norm(x, Some(residual), weight)?
                .and_then(|(out, sum)| sum.map(|s| (out, s))));
        }
        if !matches!(x.device(), candle_core::Device::Cuda(_)) {
            return Ok(None);
        }
        let dims = x.dims().to_vec();
        let Some(&dim) = dims.last() else {
            return Ok(None);
        };
        if residual.dims() != x.dims()
            || dim == 0
            || weight.dim(0)? != dim
            || x.elem_count() % dim != 0
        {
            return Ok(None);
        }
        let rows = x.elem_count() / dim;
        let x = if x.is_contiguous() {
            x.clone()
        } else {
            x.contiguous()?
        };
        let r = if residual.is_contiguous() {
            residual.clone()
        } else {
            residual.contiguous()?
        };
        let (normed, sum) = attention_rs::norm::add_rms_norm(
            &x.reshape((rows, dim))?,
            &r.reshape((rows, dim))?,
            weight,
            self.eps,
        )?;
        Ok(Some((normed.reshape(dims.clone())?, sum.reshape(dims)?)))
    }

    /// F32 weight tensor for DeepSeek-V4 ATen-order RMSNorm (used by fused HC pre+norm).
    pub fn v4_weight_f32(&self) -> Option<&Tensor> {
        self.v4_weight.as_ref()
    }

    pub fn v4_eps(&self) -> f32 {
        self.v4_eps
    }

    /// Single ATen-order CUDA RMSNorm launch. Hot path (contiguous BF16 2D +
    /// F32 weight) does no dtype/reshape/weight clones around the kernel.
    fn forward_v4(&self, xs: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let in_dtype = xs.dtype();
        let dims = xs.dims();
        let dim = *dims
            .last()
            .ok_or_else(|| candle_core::Error::Msg("NormX V4: expected non-empty dims".into()))?;
        let rows: usize = if dims.len() <= 1 {
            1
        } else {
            dims[..dims.len() - 1].iter().product::<usize>().max(1)
        };

        // Fast path: already BF16 [rows, dim] — one kernel, no host-side glue.
        if in_dtype == DType::BF16 && dims.len() == 2 && dims[0] == rows && dims[1] == dim {
            let x = if xs.is_contiguous() {
                xs.clone()
            } else {
                xs.contiguous()?
            };
            return attention_rs::deepseek_v4::rms_norm_v4(&x, weight, dim, self.v4_eps);
        }

        // Slow path: materialize BF16 2D, normalize in-place, restore shape/dtype.
        let x = if in_dtype == DType::BF16 {
            xs.clone()
        } else {
            xs.to_dtype(DType::BF16)?
        };
        let x = x.reshape((rows, dim))?;
        let x = if x.is_contiguous() {
            x
        } else {
            x.contiguous()?
        };
        attention_rs::deepseek_v4::rms_norm_v4_inplace(&x, weight, dim, self.v4_eps)?;
        let out = if dims.len() == 2 && dims[0] == rows && dims[1] == dim {
            x
        } else {
            x.reshape(dims.to_vec())?
        };
        if in_dtype == DType::BF16 {
            Ok(out)
        } else {
            out.to_dtype(in_dtype)
        }
    }

    /// In-place V4 RMSNorm on an owned contiguous BF16 `[rows, dim]` buffer.
    pub fn forward_v4_inplace(&self, xs: &Tensor) -> Result<()> {
        let weight = self.v4_weight.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("forward_v4_inplace requires V4 norm weight".into())
        })?;
        let dim = *xs
            .dims()
            .last()
            .ok_or_else(|| candle_core::Error::Msg("forward_v4_inplace: empty dims".into()))?;
        attention_rs::deepseek_v4::rms_norm_v4_inplace(xs, weight, dim, self.v4_eps)
    }
}

pub fn rms_norm(
    size: usize,
    eps: f64,
    vb: VarBuilderX,
    dtype: DType,
    is_gemma: bool,
) -> Result<NormX> {
    rms_norm_sharded(size, eps, vb, dtype, is_gemma, Shard::default())
}

/// DeepSeek-V4 RMSNorm with ATen (128,4) mean-reduction order.
pub fn rms_norm_v4(size: usize, eps: f64, vb: VarBuilderX, dtype: DType) -> Result<NormX> {
    rms_norm_v4_sharded(size, eps, vb, dtype, Shard::default())
}

pub fn rms_norm_v4_sharded(
    size: usize,
    eps: f64,
    vb: VarBuilderX,
    dtype: DType,
    shard: Shard,
) -> Result<NormX> {
    let (weight, dtype) = match &vb.0 {
        Either::Left(vb) => {
            let ws = vb.get_with_hints(size, "weight", shard)?;
            if ws.dtype() != dtype {
                (ws.to_dtype(dtype)?, dtype)
            } else {
                (ws, dtype)
            }
        }
        Either::Right(vb) => (vb.get(size, "weight")?.dequantize(vb.device())?, DType::F32),
    };
    let weight_f32 = weight.to_dtype(DType::F32)?;
    Ok(NormX {
        // Keep a candle RmsNorm as unused fallback placeholder so Either stays populated.
        norm: Either::Left(RmsNorm::new(weight_f32.clone(), eps)),
        v4_weight: Some(weight_f32),
        v4_eps: eps as f32,
        dtype,
        fused_weight: None,
        eps: eps as f32,
    })
}

pub fn rms_norm_sharded(
    size: usize,
    eps: f64,
    vb: VarBuilderX,
    dtype: DType,
    is_gemma: bool,
    shard: Shard,
) -> Result<NormX> {
    let weight = match &vb.0 {
        Either::Left(vb) => vb.get_with_hints(size, "weight", shard)?.to_dtype(dtype)?,
        Either::Right(vb) => vb.get(size, "weight")?.dequantize(vb.device())?,
    };

    let weight = if is_gemma { (weight + 1.0)? } else { weight };
    Ok(rms_norm_from_weight(weight, eps))
}

pub(crate) fn rms_norm_from_weight(weight: Tensor, eps: f64) -> NormX {
    let dtype = weight.dtype();
    let fused_weight = (dtype == DType::F32).then(|| weight.clone());
    NormX {
        norm: Either::Left(RmsNorm::new(weight, eps)),
        v4_weight: None,
        v4_eps: eps as f32,
        dtype,
        fused_weight,
        eps: eps as f32,
    }
}

pub fn layer_norm(
    size: usize,
    eps: f64,
    affine: bool,
    vb: VarBuilderX,
    dtype: DType,
) -> Result<NormX> {
    let (weight, dtype) = match &vb.0 {
        Either::Left(vb) => (
            vb.get_with_hints(size, "weight", Shard::default())?
                .to_dtype(dtype)?,
            dtype,
        ),
        Either::Right(vb) => (vb.get(size, "weight")?.dequantize(vb.device())?, DType::F32),
    };
    if affine {
        let bias = match &vb.0 {
            Either::Left(vb) => vb.get(size, "bias")?.to_dtype(dtype)?,
            Either::Right(vb) => vb.get(size, "bias")?.dequantize(vb.device())?,
        };
        Ok(NormX {
            norm: Either::Right(LayerNorm::new(weight, bias, eps)),
            v4_weight: None,
            v4_eps: eps as f32,
            dtype,
            fused_weight: None,
            eps: eps as f32,
        })
    } else {
        Ok(NormX {
            norm: Either::Right(LayerNorm::new_no_bias(weight, eps)),
            v4_weight: None,
            v4_eps: eps as f32,
            dtype,
            fused_weight: None,
            eps: eps as f32,
        })
    }
}

pub fn embedding(
    vocab_size: Option<usize>,
    hidden_size: usize,
    vb: VarBuilderX,
    dtype: DType,
) -> Result<(Embedding, usize)> {
    let (embeddings, vocab_size) = match &vb.0 {
        Either::Left(vb) => {
            assert!(
                vocab_size.is_some(),
                "vocab_size must be specified for safetensor models"
            );
            let vs = vocab_size.unwrap();
            if vb.contains_tensor("scales") {
                // MLX NVFP4: quantized embedding with U32 weights + U8 FP8 E4M3 scales.
                // Dequantize at load time since embeddings are looked up, not matmul'd.
                let emb = dequantize_mlx_nvfp4_embedding(vb, vs, hidden_size, dtype)?;
                (emb, vs)
            } else {
                (vb.get((vs, hidden_size), "weight")?.to_dtype(dtype)?, vs)
            }
        }
        Either::Right(vb) => {
            let weight = if vocab_size.is_some() {
                vb.get((vocab_size.unwrap(), hidden_size), "weight")?
            } else {
                vb.get_no_shape("weight")?
            }
            .dequantize(vb.device())?;
            let vocab_size = vocab_size.unwrap_or(weight.dim(0)?);
            (weight, vocab_size)
        }
    };
    Ok((Embedding::new(embeddings, hidden_size), vocab_size))
}

fn dequantize_mlx_nvfp4_embedding(
    vb: &candle_nn::var_builder::ShardedVarBuilder,
    vocab_size: usize,
    hidden_size: usize,
    dtype: DType,
) -> Result<Tensor> {
    use candle_nn::var_builder::Shard;
    let no_shard = Shard::default();
    let w_u32 = vb.get_with_hints_dtype(
        (vocab_size, hidden_size / 8),
        "weight",
        no_shard,
        DType::U32,
    )?;
    let scales = vb.get_with_hints_dtype(
        (vocab_size, hidden_size / 16),
        "scales",
        no_shard,
        DType::U8,
    )?;

    let out_dtype = match dtype {
        DType::F16 | DType::BF16 => dtype,
        _ => DType::BF16,
    };
    attention_rs::nvfp4_linear::mlx_dequant_embedding(
        &w_u32,
        &scales,
        vocab_size,
        hidden_size,
        out_dtype,
    )
}

pub fn conv2d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: candle_nn::Conv2dConfig,
    vb: VarBuilderX,
    bias: bool,
) -> Result<candle_nn::Conv2d> {
    let (ws, bs) = match vb.0 {
        Either::Left(v) => {
            let ws = v.get(
                (
                    out_channels,
                    in_channels / cfg.groups,
                    kernel_size,
                    kernel_size,
                ),
                "weight",
            )?;
            let bs = if bias {
                Some(v.get(out_channels, "bias")?)
            } else {
                None
            };
            (ws, bs)
        }
        _ => {
            todo!()
        }
    };

    Ok(candle_nn::Conv2d::new(ws, bs, cfg))
}

pub struct AvgPool2d {
    kernel_size: usize,
    stride: usize,
}

impl AvgPool2d {
    pub fn new(kernel_size: usize, stride: usize) -> Self {
        Self {
            kernel_size,
            stride,
        }
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.avg_pool2d_with_stride(self.kernel_size, self.stride)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv3dConfig {
    pub padding: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Default for Conv3dConfig {
    fn default() -> Self {
        Self {
            padding: 0,
            stride: 1,
            dilation: 1,
            groups: 1,
        }
    }
}

pub struct Conv3dNoBias {
    conv2d_1: candle_nn::Conv2d,
    conv2d_2: candle_nn::Conv2d,
}

impl Conv3dNoBias {
    pub fn from_conv2d_weights(
        w1: Tensor,
        w2: Tensor,
        cfg: candle_nn::Conv2dConfig,
    ) -> Result<Self> {
        Ok(Self {
            conv2d_1: candle_nn::Conv2d::new(w1, None, cfg),
            conv2d_2: candle_nn::Conv2d::new(w2, None, cfg),
        })
    }

    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_sizes: [usize; 3],
        cfg: Conv3dConfig,
        vb: VarBuilderX,
    ) -> Result<Self> {
        use candle_nn::Conv2dConfig;
        let expected_shape = (
            out_channels,
            in_channels / cfg.groups,
            kernel_sizes[0],
            kernel_sizes[1],
            kernel_sizes[2],
        );
        let ws = match vb.0 {
            Either::Left(v) => {
                match v.get(expected_shape, "weight") {
                    Ok(w) => w,
                    Err(_) => {
                        // MLX stores conv weights as (O, T, H, W, C) instead of (O, C, T, H, W).
                        let mlx_shape = (
                            out_channels,
                            kernel_sizes[0],
                            kernel_sizes[1],
                            kernel_sizes[2],
                            in_channels / cfg.groups,
                        );
                        let w = v.get(mlx_shape, "weight")?;
                        w.permute((0, 4, 1, 2, 3))?
                    }
                }
            }
            _ => {
                panic!("Unsupported quantized format for conv3d")
            }
        };

        let w1 = ws.i((.., .., 0, .., ..))?;
        let w2 = ws.i((.., .., 1, .., ..))?;

        let cfg = Conv2dConfig {
            padding: cfg.padding,
            stride: cfg.stride,
            dilation: cfg.dilation,
            groups: cfg.groups,
        };

        Ok(Self {
            conv2d_1: candle_nn::Conv2d::new(w1.contiguous()?, None, cfg),
            conv2d_2: candle_nn::Conv2d::new(w2.contiguous()?, None, cfg),
        })
    }

    pub fn weight(&self) -> Result<Tensor> {
        let w1 = self.conv2d_1.weight().clone().unsqueeze(2)?;
        let w2 = self.conv2d_2.weight().clone().unsqueeze(2)?;
        Tensor::cat(&[w1, w2], 2)
    }
}

impl Module for Conv3dNoBias {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs1 = xs.i((.., .., 0, .., ..))?;
        let xs2 = xs.i((.., .., 1, .., ..))?;

        (self.conv2d_1.forward(&xs1)? + self.conv2d_2.forward(&xs2)?)?.unsqueeze(2)
    }
}

pub fn masked_fill<D: WithDType>(xs: &Tensor, mask: &Tensor, value: D) -> Result<Tensor> {
    let on_true = Tensor::full(value, xs.shape(), xs.device())?.to_dtype(xs.dtype())?;
    let on_false = xs;
    let res = mask
        .broadcast_as(xs.shape())?
        .where_cond(&on_true, on_false)?;
    Ok(res)
}
