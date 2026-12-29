use crate::models::layers::linear::{
    is_channel_scale_shape, linear_b_x as linear_b, linear_no_bias_x as linear, LinearX as Linear,
    LnFp8, LnMxfp4, LnNvfp4, QLinear,
};
use crate::models::layers::{isq_high_precision_quant, VarBuilderX};
use crate::utils::config::QuantConfig;
use crate::utils::gguf_helper::restore_qwen35_qkv_weight;
use crate::core::lora::{apply_lora_delta, apply_lora_delta_fused, register_lora_site, LoraParallelism};
#[cfg(feature = "nccl")]
pub use candle_core::cuda_backend::cudarc::nccl::safe::{Comm, Id};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::CustomOp1;
use candle_core::{CpuStorage, DType, Layout, Module, Result, Shape, Tensor};
use candle_nn::var_builder::Shard;
use either::Either;
#[cfg(not(feature = "nccl"))]
pub struct Comm {}
#[cfg(not(feature = "nccl"))]
impl Comm {
    //dummy Comm
    pub fn default() -> Self {
        Self {}
    }
    pub fn dim(&self) -> usize {
        0
    }

    pub fn rank(&self) -> usize {
        0
    }
    pub fn world_size(&self) -> usize {
        1
    }
}

#[cfg(not(feature = "nccl"))]
#[derive(Debug, Clone, Copy)]
pub struct Id {
    pub internal: [::core::ffi::c_char; 128usize],
}

#[cfg(not(feature = "nccl"))]
impl Id {
    pub fn as_bytes(&self) -> &[u8] {
        // Safe reinterpretation of `c_char` as `u8`
        unsafe { std::slice::from_raw_parts(self.internal.as_ptr() as *const u8, 128) }
    }
}

pub use std::rc::Rc;

pub struct ReplicatedLinear {
    linear: Linear,
    /// The module name for the LoRA lookup (the `gate_proj`/`up_proj`/`down_proj`).
    /// The empty string means this layer is not a LoRA target (no delta, the
    /// fast path).
    lora_module: String,
}

pub struct TensorParallelColumnLinear {
    linear: Linear,
    /// The module name for the LoRA lookup (the `q_proj`, etc.). The empty string
    /// means this layer is not a LoRA target (no delta, the fast path).
    lora_module: String,
    /// The TP rank (the `comm.rank()`, the 0 for the single-GPU). The LoRA A/B
    /// sharding uses this to slice the B (the Column mode).
    tp_rank: usize,
    /// The TP world size (the `comm.world_size()`, the 1 for the single-GPU).
    tp_world: usize,
}

impl TensorParallelColumnLinear {
    pub fn new(linear: Linear) -> Self {
        Self {
            linear,
            lora_module: String::new(),
            tp_rank: 0,
            tp_world: 1,
        }
    }

    /// Set the TP rank/world (the `comm.rank()`/`comm.world_size()`). The LoRA A/B
    /// sharding (the Column mode) uses these to slice the B on the out dim, so the
    /// delta matches the per-rank base output. The merged/packed column linears
    /// (the `MergedParallelColumnLinear`) must set these from the `comm` so the
    /// LoRA delta is sharded to match the per-rank base (not the full-width
    /// delta against the sharded base, the broadcast shape mismatch).
    pub fn with_tp(mut self, tp_rank: usize, tp_world: usize) -> Self {
        self.tp_rank = tp_rank;
        self.tp_world = tp_world;
        self
    }

    /// Mark this layer as a LoRA target module (the `q_proj`, etc.). The layer
    /// then consults the global registry + the active tenant in its `forward`.
    /// The TP rank/world are set by the loader (the `load_with_hints`/
    /// `load_with_shard`, the TP sharding); this only sets the module name.
    pub fn with_lora_module(mut self, module: String) -> Self {
        self.lora_module = module.clone();
        // Register the site into the global LoRA site registry.
        // The parallelism is the Column (the q/k/v_proj, the gate/up_proj).
        register_lora_site(&module, LoraParallelism::Column, 0, 0);
        self
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let base = self.linear.forward_dense_dtype_compatible(x)?;
        // LoRA delta: batched multi-tenant when LoraExecution is set, single-tenant
        // otherwise, no-op when absent. Empty module name means this layer is not
        // a LoRA target (no lookup). Column mode shards B on the out dim (the rank's
        // slice), A is replicated.
        if !self.lora_module.is_empty() {
            #[cfg(feature = "cuda")]
            if let Some(delta) = apply_lora_delta_fused(
                &self.lora_module,
                x,
                LoraParallelism::Column,
                self.tp_rank,
                self.tp_world,
            )? {
                return Ok(base.broadcast_add(&delta)?);
            }
            if let Some(delta) = apply_lora_delta(
                &self.lora_module,
                x,
                LoraParallelism::Column,
                self.tp_rank,
                self.tp_world,
            )? {
                return Ok(base.broadcast_add(&delta)?);
            }
        }
        Ok(base)
    }

    pub fn fp8_weight_scale(&self) -> Option<(&Tensor, &Tensor)> {
        self.linear.fp8_weight_scale()
    }

    pub fn as_nvfp4(&self) -> Option<&crate::models::layers::linear::LnNvfp4> {
        self.linear.as_nvfp4()
    }

    pub fn as_qtensor(&self) -> Option<&std::sync::Arc<candle_core::quantized::QTensor>> {
        self.linear.as_qtensor()
    }

    pub fn qlinear_bias(&self) -> Option<&Tensor> {
        match &self.linear {
            crate::models::layers::linear::LinearX::QLinear(linear) => linear.bias(),
            _ => None,
        }
    }
}

pub fn tensor_parallel_chunk(
    x: &Tensor,
    dim: usize,
    rank: usize,
    world_size: usize,
    name: &str,
) -> Result<Tensor> {
    if world_size <= 1 {
        return Ok(x.clone());
    }
    let dim_size = x.dim(dim)?;
    if dim_size % world_size != 0 {
        candle_core::bail!(
            "tensor-parallel chunk for {} dim {} size {} is not divisible by world_size {}",
            name,
            dim,
            dim_size,
            world_size
        );
    }
    let chunk_size = dim_size / world_size;
    x.narrow(dim, rank * chunk_size, chunk_size)?.contiguous()
}

fn is_dense_gguf_dtype(dtype: GgmlDType) -> bool {
    matches!(dtype, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
}

// Restoring Qwen3.5/3.8 GDN heads permutes rows before tensor-parallel
// sharding.  IQ formats are supported natively for direct GGUF matmuls, but
// Candle intentionally does not implement IQ re-quantization.  Keep these
// restored tensors in dequantized form instead of silently converting them to
// another quantization format.
fn is_iq_gguf_dtype(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::IQ2_XXS
            | GgmlDType::IQ2_XS
            | GgmlDType::IQ3_XXS
            | GgmlDType::IQ1_S
            | GgmlDType::IQ4_NL
            | GgmlDType::IQ3_S
            | GgmlDType::IQ2_S
            | GgmlDType::IQ4_XS
            | GgmlDType::IQ1_M
    )
}

fn keep_restored_gguf_dense(dtype: GgmlDType) -> bool {
    is_dense_gguf_dtype(dtype) || is_iq_gguf_dtype(dtype)
}

/// Materialize a small GGUF projection once in the activation dtype. This
/// avoids switching activation quantization schemes with the batch size.
pub(crate) fn load_dense_gguf_linear(
    vb: &VarBuilderX,
    name: &str,
    shape: (usize, usize),
    sd: Shard,
    dtype: DType,
) -> Result<Linear> {
    let Either::Right(v) = &vb.0 else {
        candle_core::bail!("Expected GGUF weight {name}");
    };
    let w = match v.get_sharded(shape, name, sd.dim, sd.rank, sd.world_size)? {
        Some(w) => w.dequantize(v.device())?,
        None => tensor_parallel_chunk(&vb.get(shape, name)?, sd.dim, sd.rank, sd.world_size, name)?,
    };
    Linear::new(w.to_dtype(dtype)?, None, &None)
}

pub fn load_restored_gguf_column_linear(
    vb: &VarBuilderX,
    in_dim: usize,
    out_dim: usize,
    name: &str,
    comm: Rc<Comm>,
    dtype: DType,
    restore_weight: impl FnOnce(Tensor) -> Result<Tensor>,
) -> Result<TensorParallelColumnLinear> {
    let qvb = match &vb.pp(name).0 {
        Either::Right(vb) => vb.clone(),
        _ => candle_core::bail!("expected GGUF varbuilder for {}", name),
    };
    let ws = qvb.get((out_dim, in_dim), "weight")?;
    let wdtype = ws.dtype();
    let weight = if is_dense_gguf_dtype(wdtype) {
        restore_weight(ws.dequantize(qvb.device())?)?
    } else {
        restore_weight(ws.dequantize_f16(qvb.device())?)?
    };
    qvb.clear_cache();
    drop(ws);
    let local_weight = tensor_parallel_chunk(&weight, 0, comm.rank(), comm.world_size(), name)?;
    drop(weight);
    if keep_restored_gguf_dense(wdtype) {
        let linear = Linear::new(local_weight, None, &None)?;
        return Ok(TensorParallelColumnLinear::new(linear).with_tp(comm.rank(), comm.world_size()));
    }
    let mut wdtype = wdtype;
    let last_dim = local_weight.dim(candle_core::D::Minus1)?;
    if last_dim % wdtype.block_size() != 0 {
        wdtype = GgmlDType::Q8_0;
    }
    let qtensor = QTensor::quantize_owned(local_weight, wdtype)?;
    let qlinear = QLinear::from_qparts_x(qtensor, None, dtype)?;
    Ok(TensorParallelColumnLinear::new(Linear::QLinear(qlinear)).with_tp(comm.rank(), comm.world_size()))
}

pub struct MergedParallelColumnLinear {
    linears: Vec<TensorParallelColumnLinear>,
    biases: Vec<Option<Tensor>>,
    output_splits: Option<Vec<usize>>,
}

impl MergedParallelColumnLinear {
    #[cfg(feature = "metal-graph")]
    pub(super) fn graph_projection(&self) -> Option<(&Linear, usize)> {
        let [projection] = self.linears.as_slice() else {
            return None;
        };
        let [gate, up] = self.output_splits.as_deref()? else {
            return None;
        };
        (gate == up && self.biases.iter().all(Option::is_none))
            .then_some((&projection.linear, *gate))
    }

    pub fn new(linears: Vec<TensorParallelColumnLinear>) -> Self {
        Self {
            linears,
            biases: Vec::new(),
            output_splits: None,
        }
    }

    /// Mark this merged linear as a LoRA target module (the fused-module
    /// expansion). The `module` is the fused name (the `qkv_proj`, the
    /// `gate_up_proj`); the adapter's fused A/B (the combined constituent A/B) is
    /// looked up under this name. The inner `TensorParallelColumnLinear`s carry
    /// the module name (no delta is applied in their `forward`).
    pub fn with_lora_module(mut self, module: String) -> Self {
        for linear in &mut self.linears {
            linear.lora_module = module.clone();
        }
        // Register the fused site into the global LoRA site registry.
        // The parallelism is the Column (the fused qkv/gate_up is a column-parallel
        // output).
        register_lora_site(&module, LoraParallelism::Column, 0, 0);
        self
    }

    /// Set the TP rank/world on all inner column linears (the `comm.rank
    /// rank/world). The LoRA delta (the Column mode) shards the B on the out dim
    /// using these, so the merged/packed column linears must carry the actual TP
    /// rank/world (not the default 0/1, which would compute the full-width
    /// delta against the per-rank sharded base, the broadcast shape mismatch +
    /// the garbage activations).
    pub fn with_tp(mut self, tp_rank: usize, tp_world: usize) -> Self {
        for linear in &mut self.linears {
            linear.tp_rank = tp_rank;
            linear.tp_world = tp_world;
        }
        // Shard the bias to match the per-rank output width (the same TP
        // layout as the weight). Without this, the broadcast_add in forward
        // sees a full-width bias against the sharded output (the shape
        // mismatch: [batch, out/world] + [batch, out]).
        if tp_world > 1 {
            for bias in &mut self.biases {
                if let Some(b) = bias {
                    let total = b.dim(0).unwrap();
                    let per_rank = total / tp_world;
                    let start = tp_rank * per_rank;
                    *bias = Some(b.narrow(0, start, per_rank).unwrap().contiguous().unwrap());
                }
            }
        }
        self
    }

    pub fn from_packed_local(
        weight: Tensor,
        bias: Option<Tensor>,
        output_splits: Vec<usize>,
        quant: &Option<String>,
    ) -> Result<Self> {
        let linear = Linear::new(weight, None, quant)?;
        let tp_linear = TensorParallelColumnLinear::new(linear);
        Ok(Self {
            linears: vec![tp_linear],
            biases: vec![bias],
            output_splits: Some(output_splits),
        })
    }

    pub fn from_packed_local_qlinear(
        qlinear: Linear,
        bias: Option<Tensor>,
        output_splits: Vec<usize>,
    ) -> Result<Self> {
        let tp_linear = TensorParallelColumnLinear::new(qlinear.repack_gguf()?);
        Ok(Self {
            linears: vec![tp_linear],
            biases: vec![bias],
            output_splits: Some(output_splits),
        })
    }

    pub fn from_packed_local_fp8(
        weight: Tensor,
        weight_scale: Tensor,
        bias: Option<Tensor>,
        weight_block_size: Vec<usize>,
        sm_version: usize,
        output_splits: Vec<usize>,
    ) -> Result<Self> {
        #[cfg(feature = "cutlass")]
        let weight_scale_cutlass = if sm_version >= 100 {
            Some(weight_scale.t()?)
        } else if sm_version >= 90 {
            Some(weight_scale.t()?.contiguous()?)
        } else {
            None
        };

        #[cfg(not(feature = "cutlass"))]
        let weight_scale_cutlass = None;

        let linear = Linear::LnFp8(LnFp8 {
            weight,
            weight_scale,
            weight_scale_cutlass,
            input_scale: None,
            bias: None,
            weight_block_size,
            sm_version,
            ue8m0: false,
        });
        let tp_linear = TensorParallelColumnLinear::new(linear);
        Ok(Self {
            linears: vec![tp_linear],
            biases: vec![bias],
            output_splits: Some(output_splits),
        })
    }

    /// Return the packed projection output without splitting it.
    ///
    /// Callers that fuse the post-projection activation (dense MLP
    /// SiLU-and-mul) consume the packed `[.., sum(output_splits)]` tensor
    /// directly, avoiding one copy per split plus separate activation
    /// launches.
    pub fn forward_packed(&self, x: &Tensor) -> Result<Option<(Tensor, Vec<usize>)>> {
        let Some(output_splits) = &self.output_splits else {
            return Ok(None);
        };
        if self.linears.len() != 1 {
            return Ok(None);
        }
        let mut ys = self.linears[0].forward(x)?;
        if let Some(Some(bias)) = self.biases.first() {
            ys = ys.broadcast_add(bias)?;
        }
        let split_dim = ys.dims().len().saturating_sub(1);
        let total_dim = ys.dim(split_dim)?;
        if total_dim != output_splits.iter().sum::<usize>() {
            return Ok(None);
        }
        Ok(Some((ys, output_splits.clone())))
    }

    pub fn forward(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        if let Some(output_splits) = &self.output_splits {
            if self.linears.len() != 1 {
                candle_core::bail!(
                    "MergedParallelColumnLinear expected exactly 1 linear for split outputs, got {}",
                    self.linears.len()
                );
            }
            let mut ys = self.linears[0].forward(x)?;
            if let Some(Some(bias)) = self.biases.first() {
                ys = ys.broadcast_add(bias)?;
            }
            let split_dim = ys.dims().len().saturating_sub(1);
            let total_dim = ys.dim(split_dim)?;
            let expected_dim: usize = output_splits.iter().sum();
            if total_dim != expected_dim {
                candle_core::bail!(
                    "MergedParallelColumnLinear split mismatch: output dim {} vs expected {}",
                    total_dim,
                    expected_dim
                );
            }
            let mut outputs = Vec::with_capacity(output_splits.len());
            let mut start = 0usize;
            for split_size in output_splits {
                outputs.push(ys.narrow(split_dim, start, *split_size)?.contiguous()?);
                start += *split_size;
            }
            return Ok(outputs);
        }

        let mut xss = Vec::<Tensor>::new();
        for i in 0..self.linears.len() {
            let mut xs = self.linears[i].forward(x)?;
            if self.biases.len() > 0 && i < self.biases.len() {
                if let Some(bias) = &self.biases[i] {
                    xs = xs.broadcast_add(bias)?;
                }
            }
            xss.push(xs);
        }
        Ok(xss)
    }
}

pub fn load_restored_gguf_merged_qkv_linear(
    vb: &VarBuilderX,
    hidden_size: usize,
    key_dim_global: usize,
    value_dim_global: usize,
    num_k_heads_global: usize,
    num_v_heads_global: usize,
    head_v_dim: usize,
    name: &str,
    comm: Rc<Comm>,
    dtype: DType,
) -> Result<MergedParallelColumnLinear> {
    let qvb = match &vb.pp(name).0 {
        Either::Right(vb) => vb.clone(),
        _ => candle_core::bail!("expected GGUF varbuilder for {}", name),
    };
    let out_dim = key_dim_global * 2 + value_dim_global;
    let ws = qvb.get((out_dim, hidden_size), "weight")?;
    let mut wdtype = ws.dtype();
    let dense_weight = is_dense_gguf_dtype(wdtype);
    let keep_dense_weight = keep_restored_gguf_dense(wdtype);
    let weight = restore_qwen35_qkv_weight(
        &(if dense_weight {
            ws.dequantize(qvb.device())?
        } else {
            ws.dequantize_f16(qvb.device())?
        }),
        key_dim_global,
        num_k_heads_global,
        num_v_heads_global,
        head_v_dim,
    )?;
    qvb.clear_cache();
    drop(ws);

    let chunk_sizes = [key_dim_global, key_dim_global, value_dim_global];
    let mut local_chunks = Vec::with_capacity(chunk_sizes.len());
    let mut output_splits = Vec::with_capacity(chunk_sizes.len());
    let mut offset = 0usize;
    for (chunk_idx, &chunk_size) in chunk_sizes.iter().enumerate() {
        let chunk = weight.narrow(0, offset, chunk_size)?;
        let local_chunk = tensor_parallel_chunk(
            &chunk,
            0,
            comm.rank(),
            comm.world_size(),
            &format!("{name}[{chunk_idx}]"),
        )?;
        let chunk_last_dim = local_chunk.dim(candle_core::D::Minus1)?;
        if chunk_last_dim % wdtype.block_size() != 0 {
            wdtype = GgmlDType::Q8_0;
        }
        local_chunks.push(local_chunk);
        output_splits.push(local_chunks.last().unwrap().dim(0)?);
        offset += chunk_size;
    }

    let local_chunk_refs = local_chunks.iter().collect::<Vec<_>>();
    let local_weight = Tensor::cat(&local_chunk_refs, 0)?;
    drop(local_chunks);
    drop(weight);
    if keep_dense_weight {
        let merged = MergedParallelColumnLinear::from_packed_local(
            local_weight,
            None,
            output_splits,
            &None,
        )?;
        return Ok(merged.with_tp(comm.rank(), comm.world_size()));
    }
    let qtensor = QTensor::quantize_owned(local_weight, wdtype)?;
    let qlinear = QLinear::from_qparts_x(qtensor, None, dtype)?;
    let merged = MergedParallelColumnLinear::from_packed_local_qlinear(
        Linear::QLinear(qlinear),
        None,
        output_splits,
    )?;
    Ok(merged.with_tp(comm.rank(), comm.world_size()))
}

#[allow(dead_code)]
pub struct TensorParallelRowLinear {
    linear: Linear,
    #[cfg(feature = "nccl")]
    all_reduce: Option<AllReduce>,
    bias: Option<Tensor>,
    dtype: DType,
    /// The LoRA module name (the `o_proj`/`down_proj`). The empty string means
    /// this layer is not a LoRA target (the fast path, no registry lookup).
    lora_module: String,
    /// The TP rank (the `comm.rank()`, the 0 for the single-GPU). The LoRA A/B
    /// sharding uses this to slice the A (the Row mode).
    tp_rank: usize,
    /// The TP world size (the `comm.world_size()`, the 1 for the single-GPU).
    tp_world: usize,
}

#[derive(Clone)]
#[allow(dead_code)]
pub struct AllReduce {
    comm: Rc<Comm>,
}

unsafe impl Sync for AllReduce {}
unsafe impl Send for AllReduce {}

impl AllReduce {
    pub fn new(comm: Rc<Comm>) -> Self {
        Self { comm: comm.clone() }
    }
    pub fn world_size(&self) -> usize {
        self.comm.world_size()
    }
    pub fn apply(&self, xs: &Tensor) -> Result<Tensor> {
        xs.apply_op1_no_bwd(self)
    }
}

impl CustomOp1 for AllReduce {
    fn name(&self) -> &'static str {
        "allreduce"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("AllReduce is never used on cpu")
    }

    #[cfg(all(feature = "cuda", feature = "nccl"))]
    fn cuda_fwd(
        &self,
        s: &candle_core::CudaStorage,
        l: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::DeviceSlice;
        use candle_core::cuda_backend::cudarc::nccl::safe::ReduceOp;
        use candle_core::cuda_backend::WrapErr;
        use candle_core::DType;
        use half::{bf16, f16};

        let elem_count = l.shape().elem_count();
        let dev = s.device().clone();
        let start_offset = l.start_offset();

        let dst = match s.dtype() {
            DType::BF16 => {
                let full_slice = s.as_cuda_slice::<bf16>()?;
                let full_len = full_slice.len();
                let end_offset = start_offset.saturating_add(elem_count);
                if end_offset > full_len {
                    candle_core::bail!(
                        "all_reduce BF16 slice out of bounds: start={}, elem_count={}, len={}",
                        start_offset,
                        elem_count,
                        full_len
                    );
                }
                // Slice to only the valid elements (handles narrow/view tensors)
                let src_slice = full_slice.slice(start_offset..end_offset);
                let mut dst = unsafe { dev.alloc::<bf16>(elem_count) }.w()?;
                self.comm
                    .all_reduce(&src_slice, &mut dst, &ReduceOp::Sum)
                    .map_err(candle_core::Error::debug)?;
                candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
            }
            DType::F16 => {
                let full_slice = s.as_cuda_slice::<f16>()?;
                let full_len = full_slice.len();
                let end_offset = start_offset.saturating_add(elem_count);
                if end_offset > full_len {
                    candle_core::bail!(
                        "all_reduce F16 slice out of bounds: start={}, elem_count={}, len={}",
                        start_offset,
                        elem_count,
                        full_len
                    );
                }
                let src_slice = full_slice.slice(start_offset..end_offset);
                let mut dst = unsafe { dev.alloc::<f16>(elem_count) }.w()?;
                self.comm
                    .all_reduce(&src_slice, &mut dst, &ReduceOp::Sum)
                    .map_err(candle_core::Error::debug)?;
                candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
            }
            DType::F32 => {
                let full_slice = s.as_cuda_slice::<f32>()?;
                let full_len = full_slice.len();
                let end_offset = start_offset.saturating_add(elem_count);
                if end_offset > full_len {
                    candle_core::bail!(
                        "all_reduce F32 slice out of bounds: start={}, elem_count={}, len={}",
                        start_offset,
                        elem_count,
                        full_len
                    );
                }
                let src_slice = full_slice.slice(start_offset..end_offset);
                let mut dst = unsafe { dev.alloc::<f32>(elem_count) }.w()?;
                self.comm
                    .all_reduce(&src_slice, &mut dst, &ReduceOp::Sum)
                    .map_err(candle_core::Error::debug)?;
                candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
            }
            dtype => candle_core::bail!("unsupported dtype {dtype:?}"),
        };
        Ok((dst, l.shape().clone()))
    }
}

impl TensorParallelRowLinear {
    #[cfg(feature = "metal-graph")]
    pub(super) fn graph_projection(&self) -> Option<&Linear> {
        #[cfg(feature = "nccl")]
        if self.all_reduce.is_some() {
            return None;
        }
        self.bias.is_none().then_some(&self.linear)
    }

    /// A fused local projection may only replace the standard calls when
    /// there is no bias or collective left to apply before the output gate.
    #[cfg(feature = "cuda")]
    pub(super) fn try_gated_swiglu(
        &self,
        x: &Tensor,
        gate: &TensorParallelColumnLinear,
        up: &TensorParallelColumnLinear,
        router: &Linear,
    ) -> Result<Option<Tensor>> {
        #[cfg(feature = "nccl")]
        if self.all_reduce.is_some() {
            return Ok(None);
        }
        let [Linear::Linear(g), Linear::Linear(u), Linear::Linear(d), Linear::Linear(r)] =
            [&gate.linear, &up.linear, &self.linear, router]
        else {
            return Ok(None);
        };
        if self.bias.is_some() || [g, u, d, r].iter().any(|l| l.bias().is_some()) {
            return Ok(None);
        }
        attention_rs::qwen4::try_shared_decode(x, g.weight(), u.weight(), d.weight(), r.weight())
    }

    /// Run the local row-parallel shard without the collective. DeepSeek V4
    /// performs its output reduction in FP32 immediately before HC post.
    pub fn forward_local(&self, x: &Tensor) -> Result<Tensor> {
        self.linear.forward(x)
    }

    /// Match the official DeepSeek row-parallel linear: compute each local
    /// shard, promote it to FP32 for the collective and bias, then cast the
    /// reduced result back to the input dtype.
    pub fn forward_f32_reduce(&self, x: &Tensor) -> Result<Tensor> {
        let input_dtype = x.dtype();
        let xs = self.linear.forward(x)?;
        self.reduce_local_f32(xs, input_dtype)
    }

    /// Complete a row-parallel projection when the local GEMM was supplied by
    /// a precision oracle.  Keeping the collective here guarantees callbacks
    /// replace only the mathematical shard, not xInfer's TP synchronization.
    pub fn reduce_local_f32(&self, xs: Tensor, output_dtype: DType) -> Result<Tensor> {
        let mut xs = xs.to_dtype(DType::F32)?;
        #[cfg(feature = "nccl")]
        if let Some(all_reduce) = &self.all_reduce {
            xs = xs.apply_op1_no_bwd(all_reduce)?;
        }
        if let Some(bias) = &self.bias {
            xs = xs.broadcast_add(&bias.to_dtype(DType::F32)?)?;
        }
        xs.to_dtype(output_dtype)
    }

    #[allow(unused_variables)]
    pub fn new(linear: Linear, comm: Rc<Comm>, dtype: DType) -> Self {
        #[cfg(feature = "nccl")]
        let all_reduce = if comm.world_size() > 1 {
            Some(AllReduce { comm: comm.clone() })
        } else {
            None
        };
        Self {
            linear,
            #[cfg(feature = "nccl")]
            all_reduce,
            bias: None,
            dtype,
            lora_module: String::new(),
            tp_rank: comm.rank(),
            tp_world: comm.world_size(),
        }
    }

    #[allow(unused_variables)]
    pub fn new_with_bias(
        linear: Linear,
        bias: Option<Tensor>,
        comm: Rc<Comm>,
        dtype: DType,
    ) -> Self {
        #[cfg(feature = "nccl")]
        let all_reduce = if comm.world_size() > 1 {
            Some(AllReduce { comm: comm.clone() })
        } else {
            None
        };
        Self {
            linear,
            #[cfg(feature = "nccl")]
            all_reduce,
            bias,
            dtype,
            lora_module: String::new(),
            tp_rank: comm.rank(),
            tp_world: comm.world_size(),
        }
    }

    /// Mark this layer as a LoRA target module (the `o_proj`/`down_proj`). The
    /// `forward` then applies the active tenant's delta (the no-op when no
    /// tenant is active or the tenant has no adapter for this module).
    pub fn with_lora_module(mut self, module: String) -> Self {
        self.lora_module = module.clone();
        // Register the site into the global LoRA site registry.
        // The parallelism is the Row (the o_proj/down_proj, the row-parallel).
        register_lora_site(&module, LoraParallelism::Row, 0, 0);
        self
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut xs = self.linear.forward_dense_dtype_compatible(x)?;
        #[cfg(feature = "nccl")]
        if let Some(all_reduce) = &self.all_reduce {
            // AllReduce supports F32/BF16/F16. Perform in native dtype to avoid
            // precision loss from F32→BF16 truncation before summation (critical
            // for GGUF QMatMul which outputs F32).
            xs = xs.apply_op1_no_bwd(all_reduce)?;
        }
        if let Some(bias) = &self.bias {
            if bias.dtype() == xs.dtype() {
                xs = xs.broadcast_add(bias)?;
            } else {
                xs = xs.broadcast_add(&bias.to_dtype(xs.dtype())?)?;
            }
        }
        // LoRA delta: batched multi-tenant when LoraExecution is set, single-tenant
        // otherwise, no-op when absent. Row-parallel A is sharded on the in dim
        // (x is the sharded input), B is replicated. The per-rank delta is a
        // PARTIAL contribution (sum_r (x_shard_r @ A_r) @ B); like the base
        // row-parallel output, it must be all-reduced across ranks before adding
        // (no per-rank partial being added to the all-reduced base, which would
        // under-count the delta by a factor of the world_size). Single-GPU case
        // (world_size == 1) has the full A/B + no all-reduce (no-op).
        if !self.lora_module.is_empty() {
            #[cfg(feature = "cuda")]
            if let Some(delta) = apply_lora_delta_fused(
                &self.lora_module,
                x,
                LoraParallelism::Row,
                self.tp_rank,
                self.tp_world,
            )? {
                #[cfg(feature = "nccl")]
                {
                    let delta = if let Some(all_reduce) = &self.all_reduce {
                        delta.apply_op1_no_bwd(all_reduce)?
                    } else {
                        delta
                    };
                    xs = xs.broadcast_add(&delta)?;
                }
                #[cfg(not(feature = "nccl"))]
                {
                    xs = xs.broadcast_add(&delta)?;
                }
                return Ok(xs);
            }
            if let Some(delta) = apply_lora_delta(
                &self.lora_module,
                x,
                LoraParallelism::Row,
                self.tp_rank,
                self.tp_world,
            )? {
                #[cfg(feature = "nccl")]
                {
                    let delta = if let Some(all_reduce) = &self.all_reduce {
                        delta.apply_op1_no_bwd(all_reduce)?
                    } else {
                        delta
                    };
                    xs = xs.broadcast_add(&delta)?;
                }
                #[cfg(not(feature = "nccl"))]
                {
                    xs = xs.broadcast_add(&delta)?;
                }
            }
        }
        Ok(xs)
    }
}

pub fn load_restored_gguf_row_linear(
    vb: &VarBuilderX,
    in_dim: usize,
    out_dim: usize,
    name: &str,
    comm: Rc<Comm>,
    dtype: DType,
    restore_weight: impl FnOnce(Tensor) -> Result<Tensor>,
) -> Result<TensorParallelRowLinear> {
    let qvb = match &vb.pp(name).0 {
        Either::Right(vb) => vb.clone(),
        _ => candle_core::bail!("expected GGUF varbuilder for {}", name),
    };
    let ws = qvb.get((out_dim, in_dim), "weight")?;
    let wdtype = ws.dtype();
    let weight = if is_dense_gguf_dtype(wdtype) {
        restore_weight(ws.dequantize(qvb.device())?)?
    } else {
        restore_weight(ws.dequantize_f16(qvb.device())?)?
    };
    qvb.clear_cache();
    drop(ws);
    let local_weight = tensor_parallel_chunk(&weight, 1, comm.rank(), comm.world_size(), name)?;
    drop(weight);
    if keep_restored_gguf_dense(wdtype) {
        let linear = Linear::new(local_weight, None, &None)?;
        return Ok(TensorParallelRowLinear::new(linear, comm, dtype));
    }
    let mut wdtype = wdtype;
    if local_weight.dim(1)? % wdtype.block_size() != 0 {
        wdtype = GgmlDType::Q8_0;
    }
    let qtensor = QTensor::quantize_owned(local_weight, wdtype)?;
    let qlinear = QLinear::from_qparts_x(qtensor, None, dtype)?;
    Ok(TensorParallelRowLinear::new(
        Linear::QLinear(qlinear),
        comm,
        dtype,
    ))
}

pub fn shard(dim: usize, rank: usize, world_size: usize) -> candle_nn::var_builder::Shard {
    candle_nn::var_builder::Shard {
        dim,
        rank,
        world_size,
    }
}

/// Determine local KV heads and shard mapping for tensor-parallel attention.
///
/// In replicated KV mode (`total_num_kv_heads < world_size`), query heads are sharded in
/// contiguous rank ranges, so KV head replication must follow the same contiguous grouping.
pub fn kv_head_shard(
    total_num_kv_heads: usize,
    rank: usize,
    world_size: usize,
) -> Result<(usize, Shard)> {
    if total_num_kv_heads == 0 {
        candle_core::bail!("num_kv_heads must be > 0");
    }
    if world_size == 0 {
        candle_core::bail!("tensor parallel world_size must be > 0");
    }
    if rank >= world_size {
        candle_core::bail!(
            "rank out of bounds for tensor parallel group (rank={}, world_size={})",
            rank,
            world_size
        );
    }

    if total_num_kv_heads >= world_size {
        if total_num_kv_heads % world_size != 0 {
            candle_core::bail!(
                "kv heads must be divisible by tensor parallel world_size when partitioned (num_kv_heads={}, world_size={})",
                total_num_kv_heads,
                world_size
            );
        }
        Ok((total_num_kv_heads / world_size, shard(0, rank, world_size)))
    } else {
        if world_size % total_num_kv_heads != 0 {
            candle_core::bail!(
                "tensor parallel world_size must be divisible by kv heads when kv heads are replicated (num_kv_heads={}, world_size={})",
                total_num_kv_heads,
                world_size
            );
        }
        let ranks_per_kv_head = world_size / total_num_kv_heads;
        let kv_head_rank = rank / ranks_per_kv_head;
        Ok((1, shard(0, kv_head_rank, total_num_kv_heads)))
    }
}

impl TensorParallelColumnLinear {
    pub fn load_with_hints(
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        vb: VarBuilderX,
        comm: Rc<Comm>,
        quant_cfg: &Option<QuantConfig>,
        quant: &Option<String>,
        dtype: DType,
    ) -> Result<Self> {
        let linear = linear_b(
            in_dim,
            out_dim,
            bias,
            vb,
            shard(0, comm.rank(), comm.world_size()),
            quant_cfg,
            quant,
            dtype,
        )?;
        let mut self_ = Self::new(linear);
        self_.tp_rank = comm.rank();
        self_.tp_world = comm.world_size();
        Ok(self_)
    }

    pub fn load_with_shard(
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        vb: VarBuilderX,
        shard: Shard,
        quant_cfg: &Option<QuantConfig>,
        quant: &Option<String>,
        dtype: DType,
    ) -> Result<Self> {
        let linear = linear_b(in_dim, out_dim, bias, vb, shard, quant_cfg, quant, dtype)?;
        let mut self_ = Self::new(linear);
        // The shard carries the rank/world (the TP layout, the TP sharding).
        // Set the tp_rank/tp_world so the LoRA delta is sharded to match the
        // base column-parallel output. The single-GPU path (the `shard(0, 0, 1)`)
        // yields the tp_world of 1 (the full A/B, no sharding).
        self_.tp_rank = shard.rank;
        self_.tp_world = shard.world_size;
        Ok(self_)
    }
}

impl MergedParallelColumnLinear {
    pub fn load_merged_with_hints(
        in_dim: usize,
        out_dim: usize,
        chunk_dim: usize,
        chunks: usize,
        vb: VarBuilderX,
        comm: Rc<Comm>,
        quant_cfg: &Option<QuantConfig>,
        quant: &Option<String>,
        dtype: DType,
    ) -> Result<Self> {
        if quant.is_some() {
            candle_core::bail!("Merged quantized weight is not supported at the moment!");
        }
        let mut vec_linear = Vec::<TensorParallelColumnLinear>::new();
        for chunk_idx in 0..chunks {
            let linear = linear(
                in_dim,
                out_dim,
                vb.clone(),
                shard(
                    chunk_dim,
                    chunk_idx * comm.world_size() + comm.rank(),
                    comm.world_size() * chunks,
                ),
                quant_cfg,
                quant,
                dtype,
            )?;

            let ln = TensorParallelColumnLinear::new(linear).with_tp(comm.rank(), comm.world_size());
            vec_linear.push(ln);
        }
        Ok(Self {
            linears: vec_linear,
            biases: vec![None; chunks],
            output_splits: None,
        })
    }

    pub fn load_merged_chunks(
        in_dim: usize,
        out_dim: usize,
        chunk_dim: usize,
        chunks: Vec<usize>,
        chunk_shards: Option<Vec<Shard>>,
        vb: VarBuilderX,
        comm: Rc<Comm>,
        quant_cfg: &Option<QuantConfig>,
        quant: &Option<String>,
        dtype: DType,
    ) -> Result<Self> {
        let quant_cfg = quant_cfg
            .as_ref()
            .filter(|cfg| cfg.quant_method != "fp8" || !cfg.should_skip_module(vb.module_path()));
        let method = quant_cfg.map(|cfg| cfg.quant_method.as_str());
        let is_fp8_quant = method == Some("fp8");
        let is_nvfp4_quant = method == Some("nvfp4");
        let is_mxfp4_quant = method == Some("mxfp4");

        if vb.is_qvar_builder() {
            candle_core::bail!(
                "Merged quantized weight is not supported for GGUF varbuilder at the moment!"
            );
        }
        if quant_cfg.is_some() && !is_fp8_quant && !is_nvfp4_quant && !is_mxfp4_quant {
            candle_core::bail!(
                "Merged quantized weight is not supported at the moment, using ISQ instead!"
            );
        }
        if let Some(chunk_shards) = &chunk_shards {
            if chunk_shards.len() != chunks.len() {
                candle_core::bail!(
                    "chunk_shards length mismatch: expected {}, got {}",
                    chunks.len(),
                    chunk_shards.len()
                );
            }
        }
        let mut vec_linear = Vec::<TensorParallelColumnLinear>::new();
        let mut output_splits: Option<Vec<usize>> = None;
        use crate::models::layers::linear::{LinearX, LnFp8, QLinear};
        match vb.0 {
            Either::Left(ref v) => {
                if is_fp8_quant {
                    if chunk_dim != 0 {
                        candle_core::bail!(
                            "FP8 merged chunk loading currently supports chunk_dim=0 only, got {}",
                            chunk_dim
                        );
                    }
                    let quant_cfg = quant_cfg.ok_or_else(|| {
                        candle_core::Error::Msg(
                            "FP8 merged chunk loading requires quantization config".to_string(),
                        )
                    })?;

                    let mut block_size = quant_cfg.fp8_block_size(in_dim)?;

                    let weight = v
                        .get_with_hints_dtype(
                            (out_dim, in_dim),
                            "weight",
                            Shard::default(),
                            DType::F8E4M3,
                        )
                        .or_else(|_| {
                            v.get_with_hints_dtype(
                                (out_dim, in_dim),
                                "weight",
                                Shard::default(),
                                DType::U8,
                            )
                        })?;
                    let no_shard = Shard::default();
                    // compressed-tensors channel-wise FP8 uses one scale per
                    // output row, [out_dim, 1], rather than block scales.
                    let channel_scale = ["weight_scale", "weight_scale_inv", "scale"]
                        .into_iter()
                        .find_map(|name| {
                            let scale = v
                                .get_with_hints_dtype((out_dim, 1), name, no_shard, DType::F32)
                                .ok()?;
                            is_channel_scale_shape(scale.dims(), out_dim, no_shard).then_some(scale)
                        });
                    let (weight_scale, by) = if let Some(scale) = channel_scale {
                        block_size = vec![1, in_dim];
                        (scale, 1)
                    } else {
                        let by = block_size[0];
                        let bx = block_size[1];
                        let scale_dim0 = (out_dim + by - 1) / by;
                        let scale_dim1 = (in_dim + bx - 1) / bx;
                        let weight_scale = match v
                            .get_with_hints_dtype((), "weight_scale", no_shard, DType::F32)
                            .or_else(|_| {
                                v.get_with_hints_dtype((1,), "weight_scale", no_shard, DType::F32)
                            }) {
                            Ok(s) => s.broadcast_as((scale_dim0, scale_dim1))?.contiguous()?,
                            Err(_) => match v.get_with_hints_dtype(
                                (scale_dim0, scale_dim1),
                                "weight_scale",
                                no_shard,
                                DType::F32,
                            ) {
                                Ok(s) => s,
                                Err(_) => v
                                    .get_with_hints_dtype(
                                        (scale_dim0, scale_dim1),
                                        "weight_scale_inv",
                                        no_shard,
                                        DType::F32,
                                    )
                                    .map_err(|_| {
                                        candle_core::Error::Msg(
                                            "LnFp8: Missing weight_scale or weight_scale_inv"
                                                .into(),
                                        )
                                    })?,
                            },
                        };
                        (weight_scale, by)
                    };
                    let scale_dim0 = (out_dim + by - 1) / by;
                    let input_scale = crate::models::layers::linear::load_fp8_input_scale(v)?;

                    #[cfg(feature = "cuda")]
                    let sm_version =
                        attention_rs::cuda_utils::sm_version(v.device().as_cuda_device()?)
                            .unwrap_or(0) as usize;

                    #[cfg(not(feature = "cuda"))]
                    let sm_version = 0;

                    let mut chunk_start = 0;
                    let mut local_weight_chunks = Vec::<Tensor>::with_capacity(chunks.len());
                    let mut local_scale_chunks = Vec::<Tensor>::with_capacity(chunks.len());
                    let mut local_output_splits = Vec::<usize>::with_capacity(chunks.len());
                    for chunk_idx in 0..chunks.len() {
                        let chunk_size = chunks[chunk_idx];
                        let ws = weight.narrow(0, chunk_start, chunk_size)?;
                        let chunk_shard = if let Some(chunk_shards) = &chunk_shards {
                            chunk_shards[chunk_idx]
                        } else {
                            shard(0, comm.rank(), comm.world_size())
                        };
                        if chunk_shard.dim != 0 {
                            candle_core::bail!(
                                "FP8 merged chunk {} shard dim {} is unsupported, expected 0",
                                chunk_idx,
                                chunk_shard.dim
                            );
                        }
                        if ws.dim(0)? % chunk_shard.world_size != 0 {
                            candle_core::bail!(
                                "FP8 merged chunk {} dim {} is not divisible by shard world_size {}",
                                chunk_idx,
                                ws.dim(0)?,
                                chunk_shard.world_size
                            );
                        }
                        let local_out = ws.dim(0)? / chunk_shard.world_size;
                        if local_out == 0 {
                            candle_core::bail!(
                                "FP8 merged chunk {} produced empty shard",
                                chunk_idx
                            );
                        }
                        let local_out_start = chunk_start + chunk_shard.rank * local_out;
                        if local_out_start % by != 0 {
                            candle_core::bail!(
                                "FP8 merged chunk {} local start {} is not aligned to block_size_y {}",
                                chunk_idx,
                                local_out_start,
                                by
                            );
                        }
                        let ws_chunk = ws
                            .narrow(0, chunk_shard.rank * local_out, local_out)?
                            .contiguous()?;
                        local_output_splits.push(local_out);

                        let scale_row_start = local_out_start / by;
                        let scale_rows = (local_out + by - 1) / by;
                        if scale_row_start + scale_rows > scale_dim0 {
                            candle_core::bail!(
                                "FP8 merged chunk {} scale slice out of bounds: start={}, rows={}, total={}",
                                chunk_idx,
                                scale_row_start,
                                scale_rows,
                                scale_dim0
                            );
                        }
                        let ws_scale = weight_scale
                            .narrow(0, scale_row_start, scale_rows)?
                            .contiguous()?;
                        local_weight_chunks.push(ws_chunk);
                        local_scale_chunks.push(ws_scale);
                        chunk_start += chunk_size;
                    }

                    let merged_weight = if local_weight_chunks.len() == 1 {
                        local_weight_chunks.remove(0)
                    } else {
                        let weight_refs = local_weight_chunks.iter().collect::<Vec<_>>();
                        Tensor::cat(&weight_refs, 0)?
                    };

                    let merged_scale = if local_scale_chunks.len() == 1 {
                        local_scale_chunks.remove(0)
                    } else {
                        let scale_refs = local_scale_chunks.iter().collect::<Vec<_>>();
                        Tensor::cat(&scale_refs, 0)?
                    };

                    #[cfg(feature = "cutlass")]
                    let merged_scale_cutlass = if sm_version >= 100 {
                        Some(merged_scale.t()?)
                    } else if sm_version >= 90 {
                        Some(merged_scale.t()?.contiguous()?)
                    } else {
                        None
                    };

                    #[cfg(not(feature = "cutlass"))]
                    let merged_scale_cutlass = None;

                    let linear = LinearX::LnFp8(LnFp8 {
                        weight: merged_weight,
                        weight_scale: merged_scale,
                        weight_scale_cutlass: merged_scale_cutlass,
                        input_scale,
                        bias: None,
                        weight_block_size: block_size.clone(),
                        sm_version,
                        ue8m0: quant_cfg.scale_fmt.as_deref() == Some("ue8m0"),
                    });
                    let ln = TensorParallelColumnLinear::new(linear).with_tp(comm.rank(), comm.world_size());
                    vec_linear.push(ln);
                    output_splits = Some(local_output_splits);
                } else if is_nvfp4_quant || is_mxfp4_quant {
                    if chunk_dim != 0 {
                        candle_core::bail!(
                            "FP4 merged chunk loading currently supports chunk_dim=0 only, got {}",
                            chunk_dim
                        );
                    }

                    let is_mlx = quant_cfg.is_some_and(|c| c.is_mlx_nvfp4);
                    let pack_factor = 2; // 2 FP4 values per byte
                    let blocks = if is_mlx {
                        // MLX: weight is U32 [out_dim, in_dim/8], repack to U8 on GPU
                        let w_u32 = v.get_with_hints_dtype(
                            (out_dim, in_dim / 8),
                            "weight",
                            Shard::default(),
                            DType::U32,
                        )?;
                        attention_rs::nvfp4_linear::mlx_repack_u32_to_u8(&w_u32)?
                    } else if v.contains_tensor("weight_packed") {
                        v.get_with_hints_dtype(
                            (out_dim, in_dim / pack_factor),
                            "weight_packed",
                            Shard::default(),
                            DType::U8,
                        )?
                    } else if v.contains_tensor("weight") {
                        v.get_with_hints_dtype(
                            (out_dim, in_dim / pack_factor),
                            "weight",
                            Shard::default(),
                            DType::U8,
                        )?
                    } else {
                        v.get_with_hints_dtype(
                            (out_dim, in_dim / pack_factor),
                            "blocks",
                            Shard::default(),
                            DType::U8,
                        )?
                    };

                    let scale_block_size: usize = if is_nvfp4_quant { 16 } else { 32 };
                    let scale_cols = in_dim / scale_block_size;
                    let scale_dtype = if is_nvfp4_quant {
                        DType::F8E4M3
                    } else {
                        DType::U8
                    };
                    let scales = if v.contains_tensor("weight_scale") {
                        v.get_with_hints_dtype(
                            (out_dim, scale_cols),
                            "weight_scale",
                            Shard::default(),
                            scale_dtype,
                        )?
                    } else {
                        v.get_with_hints_dtype(
                            (out_dim, scale_cols),
                            "scales",
                            Shard::default(),
                            scale_dtype,
                        )?
                    };

                    #[allow(unused_variables)]
                    let (nvfp4_global_scale, nvfp4_input_scale, nvfp4_sm) = if is_nvfp4_quant {
                        if is_mlx {
                            #[cfg(feature = "cuda")]
                            let sm =
                                attention_rs::cuda_utils::sm_version(v.device().as_cuda_device()?)
                                    .unwrap_or(0) as usize;
                            #[cfg(not(feature = "cuda"))]
                            let sm = 0usize;
                            (1.0f32, 1.0f32, sm)
                        } else {
                            let no_shard = Shard::default();
                            let global_scale = if v.contains_tensor("weight_global_scale") {
                                let t = match v.get_with_hints_dtype(
                                    (1,),
                                    "weight_global_scale",
                                    no_shard,
                                    DType::F32,
                                ) {
                                    Ok(t) => t,
                                    Err(_) => v.get_with_hints_dtype(
                                        (),
                                        "weight_global_scale",
                                        no_shard,
                                        DType::F32,
                                    )?,
                                };
                                let raw = t.flatten_all()?.to_vec1::<f32>()?[0];
                                if raw != 0.0 {
                                    1.0 / raw
                                } else {
                                    1.0
                                }
                            } else if v.contains_tensor("weight_scale_2") {
                                let t = match v.get_with_hints_dtype(
                                    (1,),
                                    "weight_scale_2",
                                    no_shard,
                                    DType::F32,
                                ) {
                                    Ok(t) => t,
                                    Err(_) => v.get_with_hints_dtype(
                                        (),
                                        "weight_scale_2",
                                        no_shard,
                                        DType::F32,
                                    )?,
                                };
                                t.flatten_all()?.to_vec1::<f32>()?[0]
                            } else {
                                1.0f32
                            };

                            let input_scale = if v.contains_tensor("input_scale") {
                                let t = match v.get_with_hints_dtype(
                                    (1,),
                                    "input_scale",
                                    no_shard,
                                    DType::F32,
                                ) {
                                    Ok(t) => t,
                                    Err(_) => v.get_with_hints_dtype(
                                        (),
                                        "input_scale",
                                        no_shard,
                                        DType::F32,
                                    )?,
                                };
                                t.flatten_all()?.to_vec1::<f32>()?[0]
                            } else if v.contains_tensor("input_global_scale") {
                                let t = match v.get_with_hints_dtype(
                                    (1,),
                                    "input_global_scale",
                                    no_shard,
                                    DType::F32,
                                ) {
                                    Ok(t) => t,
                                    Err(_) => v.get_with_hints_dtype(
                                        (),
                                        "input_global_scale",
                                        no_shard,
                                        DType::F32,
                                    )?,
                                };
                                let raw = t.flatten_all()?.to_vec1::<f32>()?[0];
                                if raw != 0.0 {
                                    1.0 / raw
                                } else {
                                    1.0
                                }
                            } else {
                                1.0f32
                            };

                            #[cfg(feature = "cuda")]
                            let sm =
                                attention_rs::cuda_utils::sm_version(v.device().as_cuda_device()?)
                                    .unwrap_or(0) as usize;
                            #[cfg(not(feature = "cuda"))]
                            let sm = 0usize;

                            (global_scale, input_scale, sm)
                        }
                    } else {
                        (1.0f32, 1.0f32, 0usize)
                    };

                    let mut chunk_start = 0;
                    let mut local_block_chunks = Vec::<Tensor>::with_capacity(chunks.len());
                    let mut local_scale_chunks = Vec::<Tensor>::with_capacity(chunks.len());
                    let mut local_output_splits = Vec::<usize>::with_capacity(chunks.len());
                    for chunk_idx in 0..chunks.len() {
                        let chunk_size = chunks[chunk_idx];
                        let chunk_shard = if let Some(chunk_shards) = &chunk_shards {
                            chunk_shards[chunk_idx]
                        } else {
                            shard(0, comm.rank(), comm.world_size())
                        };
                        if chunk_size % chunk_shard.world_size != 0 {
                            candle_core::bail!(
                                "FP4 merged chunk {} dim {} is not divisible by shard world_size {}",
                                chunk_idx,
                                chunk_size,
                                chunk_shard.world_size
                            );
                        }
                        let local_out = chunk_size / chunk_shard.world_size;
                        let local_start = chunk_start + chunk_shard.rank * local_out;

                        local_block_chunks
                            .push(blocks.narrow(0, local_start, local_out)?.contiguous()?);
                        local_scale_chunks
                            .push(scales.narrow(0, local_start, local_out)?.contiguous()?);
                        local_output_splits.push(local_out);
                        chunk_start += chunk_size;
                    }

                    let merged_blocks = if local_block_chunks.len() == 1 {
                        local_block_chunks.remove(0)
                    } else {
                        let refs = local_block_chunks.iter().collect::<Vec<_>>();
                        Tensor::cat(&refs, 0)?
                    };
                    let merged_scales = if local_scale_chunks.len() == 1 {
                        local_scale_chunks.remove(0)
                    } else {
                        let refs = local_scale_chunks.iter().collect::<Vec<_>>();
                        Tensor::cat(&refs, 0)?
                    };

                    let linear = if is_nvfp4_quant {
                        #[cfg(feature = "cuda")]
                        let weight_scale_swizzled = if nvfp4_sm >= 100 {
                            Some(attention_rs::nvfp4_linear::swizzle_nvfp4_weight_scales(
                                &merged_scales,
                            )?)
                        } else {
                            None
                        };
                        #[cfg(not(feature = "cuda"))]
                        let weight_scale_swizzled: Option<Tensor> = None;

                        LinearX::LnNvfp4(LnNvfp4 {
                            blocks: merged_blocks,
                            scales: merged_scales,
                            global_scale: nvfp4_global_scale,
                            input_scale: nvfp4_input_scale,
                            bias: None,
                            weight_scale_swizzled,
                        })
                    } else {
                        LinearX::LnMxfp4(LnMxfp4 {
                            blocks: merged_blocks,
                            scales: merged_scales,
                            bias: None,
                        })
                    };

                    let ln = TensorParallelColumnLinear::new(linear).with_tp(comm.rank(), comm.world_size());
                    vec_linear.push(ln);
                    output_splits = Some(local_output_splits);
                } else {
                    let target_device = v.device().clone();
                    let use_native = if let Some(quantized_type) = quant {
                        let sample_last_dim = if chunk_dim == 0 {
                            in_dim
                        } else {
                            chunks[0] / comm.world_size()
                        };
                        QLinear::native_quantize_supported(
                            sample_last_dim,
                            quantized_type,
                            &target_device,
                        )?
                    } else {
                        true
                    };
                    let load_vb = if use_native {
                        v.clone()
                    } else {
                        vb.cpu_var_builder().unwrap_or_else(|| v.clone())
                    };
                    let weight = load_vb.get((out_dim, in_dim), "weight")?;
                    let weight = if weight.dtype() != dtype {
                        weight.to_dtype(dtype)?
                    } else {
                        weight
                    };
                    let mut chunk_start = 0;
                    for chunk_idx in 0..chunks.len() {
                        let chunk_size = chunks[chunk_idx];
                        let ws = weight.narrow(chunk_dim, chunk_start, chunk_size)?;
                        let ws_chunk = if let Some(chunk_shards) = &chunk_shards {
                            let chunk_shard = &chunk_shards[chunk_idx];
                            if ws.dim(0)? % chunk_shard.world_size != 0 {
                                candle_core::bail!(
                                    "merged chunk {} dim {} is not divisible by shard world_size {}",
                                    chunk_idx,
                                    ws.dim(0)?,
                                    chunk_shard.world_size
                                );
                            }
                            let c_chunk_size = ws.dim(0)? / chunk_shard.world_size;
                            ws.narrow(0, chunk_shard.rank * c_chunk_size, c_chunk_size)?
                                .contiguous()?
                        } else {
                            if ws.dim(0)? % comm.world_size() != 0 {
                                candle_core::bail!(
                                    "merged chunk {} dim {} is not divisible by comm world_size {}",
                                    chunk_idx,
                                    ws.dim(0)?,
                                    comm.world_size()
                                );
                            }
                            let c_chunk_size = ws.dim(0)? / comm.world_size();
                            ws.narrow(0, comm.rank() * c_chunk_size, c_chunk_size)?
                                .contiguous()?
                        };
                        chunk_start += chunk_size;

                        let ln = crate::models::layers::linear::Linear::new(ws_chunk, None);
                        let linear = if let Some(quantized_type) = quant {
                            let quantized_type = if chunk_idx == chunks.len() - 1 {
                                isq_high_precision_quant(quantized_type).to_string()
                            } else {
                                quantized_type.clone()
                            };
                            if use_native {
                                LinearX::QLinear(QLinear::from_linear_x(ln, quantized_type, dtype)?)
                            } else {
                                LinearX::QLinear(QLinear::from_linear_x_on_device(
                                    ln,
                                    quantized_type,
                                    dtype,
                                    &target_device,
                                )?)
                            }
                        } else {
                            LinearX::Linear(ln)
                        };
                        let ln = TensorParallelColumnLinear::new(linear).with_tp(comm.rank(), comm.world_size());
                        vec_linear.push(ln);
                    }
                }
            }
            _ => {
                candle_core::bail!("Quantized qkv weight not supported!")
            }
        }

        let linear_count = vec_linear.len();
        Ok(Self {
            linears: vec_linear,
            biases: vec![None; linear_count],
            output_splits,
        })
    }
}

impl TensorParallelRowLinear {
    pub fn load_with_hints(
        in_dim: usize,
        out_dim: usize,
        vb: VarBuilderX,
        comm: Rc<Comm>,
        quant_cfg: &Option<QuantConfig>,
        quant: &Option<String>,
        dtype: DType,
    ) -> Result<Self> {
        let linear = linear(
            in_dim,
            out_dim,
            vb,
            shard(1, comm.rank(), comm.world_size()),
            quant_cfg,
            quant,
            dtype,
        )?;
        Ok(Self::new(linear.repack_gguf()?, comm, dtype))
    }
}

impl ReplicatedLinear {
    pub fn from(linear: Linear) -> Result<Self> {
        Ok(Self { linear, lora_module: String::new() })
    }

    /// The base weight (the `[out_features, in_features]`, dequantized to dense).
    /// The MLA LoRA correction reads this to compute the effective
    /// weight (the base + the LoRA delta). The `dequantize` handles the quantized
    /// variants (the `QLinear`/`LnFp8`/etc) by producing the dense weight.
    pub fn weight(&self) -> Result<Tensor> {
        self.linear.dequantize()
    }

    pub fn from_weight_bias(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        let linear = Linear::new(weight, bias, &None)?;
        Ok(Self { linear, lora_module: String::new() })
    }

    pub fn load_no_bias(
        in_dim: usize,
        out_dim: usize,
        vb: VarBuilderX,
        quant_cfg: &Option<QuantConfig>,
        quant: &Option<String>,
        dtype: DType,
    ) -> Result<Self> {
        let linear = linear(in_dim, out_dim, vb, shard(0, 0, 1), quant_cfg, quant, dtype)?;
        Ok(Self { linear, lora_module: String::new() })
    }

    pub fn load_b(
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        vb: VarBuilderX,
        quant_cfg: &Option<QuantConfig>,
        quant: &Option<String>,
        dtype: DType,
    ) -> Result<Self> {
        if !bias {
            ReplicatedLinear::load_no_bias(in_dim, out_dim, vb, quant_cfg, quant, dtype)
        } else {
            let linear = linear_b(
                in_dim,
                out_dim,
                bias,
                vb,
                shard(0, 0, 1),
                quant_cfg,
                quant,
                dtype,
            )?;
            Ok(Self { linear, lora_module: String::new() })
        }
    }

    /// Mark this layer as a LoRA target module (the `gate_proj`/`up_proj`/
    /// `down_proj`). The `forward` then applies the active tenant's delta.
    pub fn with_lora_module(mut self, module: String) -> Self {
        self.lora_module = module.clone();
        // Register the site into the global LoRA site registry.
        // The parallelism is the Replicated (the single-GPU MLP, no TP).
        register_lora_site(&module, LoraParallelism::Replicated, 0, 0);
        self
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let base = self.linear.forward(x)?;
        // LoRA delta: batched multi-tenant when LoraExecution is set, single-tenant
        // otherwise, no-op when absent. Replicated mode (single-GPU MLP, no TP
        // sharding) uses the full A/B.
        if !self.lora_module.is_empty() {
            #[cfg(feature = "cuda")]
            if let Some(delta) = apply_lora_delta_fused(
                &self.lora_module,
                x,
                LoraParallelism::Replicated,
                0,
                1,
            )? {
                return Ok(base.broadcast_add(&delta)?);
            }
            if let Some(delta) = apply_lora_delta(
                &self.lora_module,
                x,
                LoraParallelism::Replicated,
                0,
                1,
            )? {
                return Ok(base.broadcast_add(&delta)?);
            }
        }
        Ok(base)
    }
}

/// Vocabulary-parallel linear layer for lm_head.
///
/// Shards the output (vocab) dimension across TP ranks. Each rank holds
/// `vocab_size_padded / world_size` rows of the weight matrix and computes
/// partial logits. An all-gather on the last dimension assembles the full
/// logits tensor, which is then trimmed to the original vocab_size.
///
#[allow(dead_code)]
pub struct VocabParallelLinear {
    linear: Linear,
    #[cfg(feature = "nccl")]
    all_gather: Option<AllGather>,
    org_vocab_size: usize,
    dtype: DType,
    /// The LoRA module name (the `lm_head`). The empty string means this layer
    /// is not a LoRA target (the fast path, no delta).
    lora_module: String,
    /// The TP rank (the `comm.rank()`, the 0 for the single-GPU). The LoRA A/B
    /// sharding uses this to slice the B on the vocab dim.
    tp_rank: usize,
    /// The TP world size (the `comm.world_size()`, the 1 for the single-GPU).
    tp_world: usize,
}

/// Return quantization metadata only when the vocabulary weight is natively
/// quantized in the checkpoint.  In particular, do not forward ISQ's `quant`
/// setting here: an lm_head that is stored as BF16/F16 must remain dense.
fn native_vocab_quant_config(
    vb: &VarBuilderX,
    quant_cfg: &Option<QuantConfig>,
) -> Option<QuantConfig> {
    let quant_cfg = quant_cfg.as_ref()?;
    if vb.is_qvar_builder() {
        return None;
    }

    let has_native_quantized_weight = [
        "weight_scale",
        "weight_scale_inv",
        "scale",
        "scales",
        "weight_packed",
        "weight_global_scale",
        "weight_scale_2",
        "blocks",
        "qweight",
    ]
    .into_iter()
    .any(|name| vb.has_key(name));

    has_native_quantized_weight.then(|| quant_cfg.clone())
}

#[allow(dead_code)]
pub struct AllGather {
    comm: Rc<Comm>,
    world_size: usize,
}

unsafe impl Sync for AllGather {}
unsafe impl Send for AllGather {}

impl AllGather {
    pub fn new(comm: Rc<Comm>) -> Self {
        let world_size = comm.world_size();
        Self { comm, world_size }
    }

    pub fn apply(&self, xs: &Tensor) -> Result<Tensor> {
        xs.apply_op1_no_bwd(self)
    }
}

impl CustomOp1 for AllGather {
    fn name(&self) -> &'static str {
        "allgather"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("AllGather is never used on cpu")
    }

    #[cfg(all(feature = "cuda", feature = "nccl"))]
    fn cuda_fwd(
        &self,
        s: &candle_core::CudaStorage,
        l: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::DeviceSlice;
        use candle_core::cuda_backend::WrapErr;
        use candle_core::DType;
        use half::{bf16, f16};

        let elem_count = l.shape().elem_count();
        let dev = s.device().clone();
        let start_offset = l.start_offset();
        let total_elems = elem_count * self.world_size;

        let dst = match s.dtype() {
            DType::BF16 => {
                let full_slice = s.as_cuda_slice::<bf16>()?;
                let full_len = full_slice.len();
                let end_offset = start_offset.saturating_add(elem_count);
                if end_offset > full_len {
                    candle_core::bail!(
                        "all_gather BF16 slice out of bounds: start={}, elem_count={}, len={}",
                        start_offset,
                        elem_count,
                        full_len
                    );
                }
                let src_slice = full_slice.slice(start_offset..end_offset);
                let mut dst = unsafe { dev.alloc::<bf16>(total_elems) }.w()?;
                self.comm
                    .all_gather(&src_slice, &mut dst)
                    .map_err(candle_core::Error::debug)?;
                candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
            }
            DType::F16 => {
                let full_slice = s.as_cuda_slice::<f16>()?;
                let full_len = full_slice.len();
                let end_offset = start_offset.saturating_add(elem_count);
                if end_offset > full_len {
                    candle_core::bail!(
                        "all_gather F16 slice out of bounds: start={}, elem_count={}, len={}",
                        start_offset,
                        elem_count,
                        full_len
                    );
                }
                let src_slice = full_slice.slice(start_offset..end_offset);
                let mut dst = unsafe { dev.alloc::<f16>(total_elems) }.w()?;
                self.comm
                    .all_gather(&src_slice, &mut dst)
                    .map_err(candle_core::Error::debug)?;
                candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
            }
            DType::F32 => {
                let full_slice = s.as_cuda_slice::<f32>()?;
                let full_len = full_slice.len();
                let end_offset = start_offset.saturating_add(elem_count);
                if end_offset > full_len {
                    candle_core::bail!(
                        "all_gather F32 slice out of bounds: start={}, elem_count={}, len={}",
                        start_offset,
                        elem_count,
                        full_len
                    );
                }
                let src_slice = full_slice.slice(start_offset..end_offset);
                let mut dst = unsafe { dev.alloc::<f32>(total_elems) }.w()?;
                self.comm
                    .all_gather(&src_slice, &mut dst)
                    .map_err(candle_core::Error::debug)?;
                candle_core::CudaStorage::wrap_cuda_slice(dst, dev)
            }
            dtype => candle_core::bail!("unsupported dtype for all_gather: {dtype:?}"),
        };

        // NCCL all_gather output layout: [rank0_chunk | rank1_chunk | ... | rankN_chunk]
        // Each chunk has `elem_count` elements. We report the raw gathered shape as
        // [world_size * dim0, dim1, ..., dimN] (concat along dim 0).
        // The caller (VocabParallelLinear::forward) handles the reshape/transpose
        // to get the correct [batch, full_vocab] layout.
        let dims = l.shape().dims();
        let mut out_dims = dims.to_vec();
        out_dims[0] *= self.world_size;
        Ok((dst, Shape::from_dims(&out_dims)))
    }
}

const VOCAB_PADDING_SIZE: usize = 64;

fn pad_vocab_size(vocab_size: usize, world_size: usize) -> usize {
    let padded = ((vocab_size + VOCAB_PADDING_SIZE - 1) / VOCAB_PADDING_SIZE) * VOCAB_PADDING_SIZE;
    let per_rank = ((padded + world_size - 1) / world_size) * world_size;
    ((per_rank + VOCAB_PADDING_SIZE - 1) / VOCAB_PADDING_SIZE) * VOCAB_PADDING_SIZE
}

impl VocabParallelLinear {
    #[allow(unused_variables)]
    pub fn load_no_bias(
        in_dim: usize,
        out_dim: usize,
        vb: VarBuilderX,
        comm: Rc<Comm>,
        quant_cfg: &Option<QuantConfig>,
        quant: &Option<String>,
        dtype: DType,
    ) -> Result<Self> {
        // Vocabulary heads are special: ISQ must never quantize them, while
        // checkpoint-native lm_head quantization must still be honored.  The
        // Callers provide the model-wide config, but this common loader owns
        // the decision whether the lm_head may actually use it.
        let native_quant_cfg = native_vocab_quant_config(&vb, quant_cfg);
        let quant_cfg = &native_quant_cfg;
        let quant = &None;
        let world_size = comm.world_size();
        if world_size <= 1 {
            let linear = linear(in_dim, out_dim, vb, shard(0, 0, 1), quant_cfg, quant, dtype)?;
            return Ok(Self {
                linear,
                #[cfg(feature = "nccl")]
                all_gather: None,
                org_vocab_size: out_dim,
                dtype,
                lora_module: String::new(),
                tp_rank: 0,
                tp_world: 1,
            });
        }

        // Keep the padded shape for the native sharded path.  Besides making
        // the local logits width agree with `from_weight_bias`, this is
        // important for backends which use the requested shape to select a
        // quantized shard.  Merely checking `out_dim % world_size` is not
        // sufficient: the vocabulary padding contract is a 64-row contract,
        // too.  If padding is needed, load the unsharded weight and pad it in
        // `from_weight_bias` (this is the path used by vocabularies such as
        // Qwen3-Embedding's 151665 entries).
        let padded_vocab = pad_vocab_size(out_dim, world_size);
        if padded_vocab == out_dim {
            let linear = linear(
                in_dim,
                padded_vocab,
                vb,
                shard(0, comm.rank(), world_size),
                quant_cfg,
                quant,
                dtype,
            )?;
            #[cfg(feature = "nccl")]
            let all_gather = Some(AllGather::new(comm.clone()));
            return Ok(Self {
                linear,
                #[cfg(feature = "nccl")]
                all_gather,
                org_vocab_size: out_dim,
                dtype,
                lora_module: String::new(),
                tp_rank: comm.rank(),
                tp_world: comm.world_size(),
            });
        }

        let full = linear(in_dim, out_dim, vb, shard(0, 0, 1), quant_cfg, quant, dtype)?;
        let (weight, bias) = match full {
            Linear::Linear(ln) => (ln.weight().clone(), ln.bias().cloned()),
            Linear::QLinear(qln) => {
                let weight = qln.dequantize()?;
                let weight = if weight.dtype() != dtype {
                    weight.to_dtype(dtype)?
                } else {
                    weight
                };
                (weight, qln.bias().cloned())
            }
            other => candle_core::bail!(
                "VocabParallelLinear TP padding path requires dense/GGUF lm_head weights, got {other:?}"
            ),
        };
        Self::from_weight_bias(weight, bias, comm, out_dim, dtype)
    }

    pub fn from_weight_bias(
        weight: Tensor,
        bias: Option<Tensor>,
        comm: Rc<Comm>,
        org_vocab_size: usize,
        dtype: DType,
    ) -> Result<Self> {
        let world_size = comm.world_size();
        if world_size <= 1 {
            let linear = Linear::new(weight, bias, &None)?;
            return Ok(Self {
                linear,
                #[cfg(feature = "nccl")]
                all_gather: None,
                org_vocab_size,
                dtype,
                lora_module: String::new(),
                tp_rank: 0,
                tp_world: 1,
            });
        }

        let vocab_dim = weight.dim(0)?;
        let padded_vocab = pad_vocab_size(org_vocab_size, world_size);
        let local_vocab = padded_vocab / world_size;
        let rank = comm.rank();

        let weight = if vocab_dim < padded_vocab {
            let hidden = weight.dim(1)?;
            let pad_rows = padded_vocab - vocab_dim;
            let padding = Tensor::zeros((pad_rows, hidden), weight.dtype(), weight.device())?;
            Tensor::cat(&[&weight, &padding], 0)?
        } else {
            weight
        };

        let local_weight = weight
            .narrow(0, rank * local_vocab, local_vocab)?
            .contiguous()?;

        let linear = Linear::new(local_weight, bias, &None)?;

        #[cfg(feature = "nccl")]
        let all_gather = Some(AllGather::new(comm));

        Ok(Self {
            linear,
            #[cfg(feature = "nccl")]
            all_gather,
            org_vocab_size,
            dtype,
            lora_module: String::new(),
            tp_rank: rank,
            tp_world: world_size,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let logits = self.linear.forward(x)?;
        // LoRA delta for the lm_head. The `lm` is the `[batch, seq, hidden]`
        // (3D) or the `[batch, hidden]` (2D). The delta is the
        // `scaling * (x @ A) @ B` where the A is the `[hidden, rank]` + the B is
        // the `[rank, vocab]`. The lm_head is vocab-column-parallel (the
        // out/vocab dim sharded across the ranks), so the B is sharded on the
        // out dim (Column mode): each rank holds `vocab/world` columns of B, the
        // A is replicated. The single-GPU case (`tp_world == 1`) uses the full B.
        if !self.lora_module.is_empty() {
            #[cfg(feature = "cuda")]
            if let Some(delta) = apply_lora_delta_fused(
                &self.lora_module,
                x,
                LoraParallelism::Column,
                self.tp_rank,
                self.tp_world,
            )? {
                let logits = logits.broadcast_add(&delta)?;
                return self.finish_logits(logits, x.dims());
            }
            if let Some(delta) = apply_lora_delta(
                &self.lora_module,
                x,
                LoraParallelism::Column,
                self.tp_rank,
                self.tp_world,
            )? {
                let logits = logits.broadcast_add(&delta)?;
                return self.finish_logits(logits, x.dims());
            }
        }
        self.finish_logits(logits, x.dims())
    }

    /// Mark this layer as a LoRA target module (the `lm_head`). The `forward`
    /// then applies the active tenant's delta (the no-op when no tenant is
    /// active or the tenant has no adapter for this module).
    pub fn with_lora_module(mut self, module: String) -> Self {
        self.lora_module = module.clone();
        // Register the site into the global LoRA site registry.
        // The parallelism is the Column (the lm_head shards the vocab/out dim).
        register_lora_site(&module, LoraParallelism::Column, 0, 0);
        self
    }

    /// BF16 input/weight projection with FP32 accumulation and FP32 logits.
    ///
    /// DeepSeek-V4 declares its vocabulary head as FP32 even though the
    /// checkpoint stores BF16 values. Keeping the stored weight in BF16 avoids
    /// a second, very large GPU allocation while cuBLAS still reproduces the
    /// official BF16-value x BF16-value -> FP32 projection semantics.
    pub fn forward_bf16_weight_f32(&self, x: &Tensor) -> Result<Tensor> {
        let logits = self.forward_bf16_weight_f32_local(x)?;
        self.finish_logits(logits, x.dims())
    }

    /// Compute only this rank's DeepSeek-V4 vocabulary shard.
    pub fn forward_bf16_weight_f32_local(&self, x: &Tensor) -> Result<Tensor> {
        let weight = self.linear.dense_weight()?;
        if x.dtype() != DType::BF16 || weight.dtype() != DType::BF16 {
            candle_core::bail!(
                "FP32 vocabulary projection expects BF16 input/weight, got {:?}/{:?}",
                x.dtype(),
                weight.dtype()
            );
        }
        let in_dim = weight.dim(1)?;
        let local_vocab = weight.dim(0)?;
        let batch = x.elem_count() / in_dim;
        let input = x.reshape((batch, in_dim))?.contiguous()?;
        attention_rs::deepseek_v4::compressor_bf16_linear_f32(
            &input,
            weight,
            batch,
            in_dim,
            local_vocab,
        )
    }

    /// Official DeepSeek-V4 ParallelHead: `F.linear(x.float(), weight.float())`.
    ///
    /// Run on CPU like the Python oracle: the rank-local head is ~0.5 GiB BF16
    /// and a temporary FP32 copy is ~1 GiB — doing that on GPU after V4 load
    /// leaves no KV budget. CPU F32 GEMM matches the golden path exactly.
    pub fn forward_f32_weight_f32_local(&self, x: &Tensor) -> Result<Tensor> {
        let weight = self.linear.dense_weight()?;
        let device = x.device();
        let in_dim = weight.dim(1)?;
        let batch = x.elem_count() / in_dim;
        let input = x
            .to_dtype(DType::F32)?
            .reshape((batch, in_dim))?
            .to_device(&candle_core::Device::Cpu)?
            .contiguous()?;
        let weight_f32 = weight
            .to_dtype(DType::F32)?
            .to_device(&candle_core::Device::Cpu)?
            .contiguous()?;
        input.matmul(&weight_f32.t()?)?.to_device(device)
    }

    /// Gather local vocabulary logits supplied by either Rust or the oracle.
    pub fn finish_local_logits(&self, logits: Tensor, input_dims: &[usize]) -> Result<Tensor> {
        self.finish_logits(logits, input_dims)
    }

    fn finish_logits(&self, logits: Tensor, input_dims: &[usize]) -> Result<Tensor> {
        #[cfg(not(feature = "nccl"))]
        let _ = input_dims;

        #[cfg(feature = "nccl")]
        if let Some(all_gather) = &self.all_gather {
            // logits shape: [batch, local_vocab]
            // After NCCL all_gather: [world_size * batch, local_vocab] (concat along dim 0)
            // We need to reshape to [world_size, batch, local_vocab], transpose to
            // [batch, world_size, local_vocab], then flatten last two dims to [batch, vocab]
            // AllGather in native dtype (F32 for GGUF QMatMul) to preserve precision.
            let gathered = all_gather.apply(&logits)?;

            let ws = all_gather.world_size;
            let local_vocab = logits.dim(logits.dims().len() - 1)?;
            let batch = logits.dims()[..logits.dims().len() - 1]
                .iter()
                .product::<usize>();

            // gathered is [ws * batch, local_vocab]
            // reshape to [ws, batch, local_vocab]
            let gathered = gathered.reshape((ws, batch, local_vocab))?;
            // transpose to [batch, ws, local_vocab]
            let gathered = gathered.transpose(0, 1)?.contiguous()?;
            // flatten to [batch, ws * local_vocab]
            let full_vocab = ws * local_vocab;
            let logits = gathered.reshape((batch, full_vocab))?;

            // Restore original batch dimensions if input was multi-dimensional
            let orig_dims = &input_dims[..input_dims.len() - 1];
            let logits = if orig_dims.len() > 1 {
                let mut shape = orig_dims.to_vec();
                shape.push(full_vocab);
                logits.reshape(shape)?
            } else {
                logits
            };

            if full_vocab > self.org_vocab_size {
                let last_dim = logits.dims().len() - 1;
                return logits.narrow(last_dim, 0, self.org_vocab_size);
            }
            return Ok(logits);
        }

        Ok(logits)
    }
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn gated_swiglu_preserves_projection_and_row_bias() -> Result<()> {
    use super::linear::Linear as Dense;
    let Ok(dev) = candle_core::Device::new_cuda(0) else {
        return Ok(());
    };
    if attention_rs::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
        return Ok(());
    }
    let zeros = |shape| Tensor::zeros(shape, DType::BF16, &dev);
    let x = zeros((1, 64))?;
    let gate = TensorParallelColumnLinear::new(Linear::Linear(Dense::new(zeros((32, 64))?, None)));
    let router = Linear::Linear(Dense::new(zeros((1, 64))?, None));
    let mut down = TensorParallelRowLinear {
        linear: Linear::Linear(Dense::new(zeros((64, 32))?, None)),
        #[cfg(feature = "nccl")]
        all_reduce: None,
        bias: None,
        dtype: DType::BF16,
        lora_module: String::new(),
        tp_rank: 0,
        tp_world: 1,
    };
    let run = |row: &TensorParallelRowLinear,
               gate: &TensorParallelColumnLinear,
               router: &Linear| { row.try_gated_swiglu(&x, gate, gate, router) };
    assert!(run(&down, &gate, &router)?.is_some());
    let biased_router = Linear::Linear(Dense::new(
        zeros((1, 64))?,
        Some(Tensor::ones(1, DType::BF16, &dev)?),
    ));
    assert!(run(&down, &gate, &biased_router)?.is_none());
    let biased_gate = TensorParallelColumnLinear::new(Linear::Linear(Dense::new(
        zeros((32, 64))?,
        Some(Tensor::ones(32, DType::BF16, &dev)?),
    )));
    assert!(run(&down, &biased_gate, &router)?.is_none());
    down.bias = Some(Tensor::ones(64, DType::BF16, &dev)?);
    assert!(run(&down, &gate, &router)?.is_none());
    Ok(())
}
