use crate::models::layers::distributed::{
    kv_head_shard, load_dense_gguf_linear, shard, Comm, MergedParallelColumnLinear,
    ReplicatedLinear, TensorParallelColumnLinear, TensorParallelRowLinear,
};
use crate::models::layers::others::{rms_norm, rms_norm_sharded, NormX};
use crate::models::layers::rotary_emb::ApplyRotaryEmbedding;
use crate::models::layers::{isq_high_precision_quant, VarBuilderX};
use crate::utils::config::Config;
use attention_rs::{InputMetadata, PagedAttention};
use candle_core::{DType, Result, Tensor, D};
use either::Either;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

enum QkvProjection {
    Separate {
        q_proj: TensorParallelColumnLinear,
        k_proj: TensorParallelColumnLinear,
        v_proj: TensorParallelColumnLinear,
    },
    Packed(MergedParallelColumnLinear),
    /// KV-shared layer (Gemma4 E2B/E4B): K/V come from an earlier layer.
    QOnly {
        q_proj: TensorParallelColumnLinear,
    },
}

pub struct Attention {
    lora: Option<[crate::core::lora::Site; 4]>,
    qkv_proj: QkvProjection,
    o_proj: TensorParallelRowLinear,
    q_norm: Option<NormX>,
    k_norm: Option<NormX>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    gate_proj: Option<TensorParallelColumnLinear>,
    attn: PagedAttention,
    softcapping: Option<f64>,
    dtype: DType,
    full_dim_qk_norm: bool,
    is_qvar_builder: bool,
    qk_l2_norm: bool,
    promote_qk_to_f32: bool,
    v_norm_eps: Option<f64>,
}

impl Attention {
    /// Pack native GGUF Q/K/V weights without requantizing their payloads.
    /// This reduces three small decode matvec dispatches to one.
    fn try_pack_gguf_qkv(
        q_proj: &TensorParallelColumnLinear,
        k_proj: &TensorParallelColumnLinear,
        v_proj: &TensorParallelColumnLinear,
        dtype: DType,
    ) -> Option<QkvProjection> {
        let (q, k, v) = (
            q_proj.as_qtensor()?,
            k_proj.as_qtensor()?,
            v_proj.as_qtensor()?,
        );
        if q.dtype() != k.dtype()
            || q.dtype() != v.dtype()
            || q.shape().dims().len() != 2
            || k.shape().dims().len() != 2
            || v.shape().dims().len() != 2
            || q.shape().dims()[1] != k.shape().dims()[1]
            || q.shape().dims()[1] != v.shape().dims()[1]
        {
            return None;
        }

        let bias = match (
            q_proj.qlinear_bias(),
            k_proj.qlinear_bias(),
            v_proj.qlinear_bias(),
        ) {
            (None, None, None) => None,
            (Some(qb), Some(kb), Some(vb)) => Some(Tensor::cat(&[qb, kb, vb], 0).ok()?),
            _ => return None,
        };
        let splits = vec![
            q.shape().dims()[0],
            k.shape().dims()[0],
            v.shape().dims()[0],
        ];
        let weight = candle_core::quantized::QTensor::cat_rows(&[q, k, v]).ok()?;
        let qlinear =
            crate::models::layers::linear::QLinear::from_qparts_x(weight, None, dtype).ok()?;
        let packed = MergedParallelColumnLinear::from_packed_local_qlinear(
            crate::models::layers::linear::LinearX::QLinear(qlinear),
            bias,
            splits,
        )
        .ok()?;
        Some(QkvProjection::Packed(packed))
    }

    fn normalize_sharded_2d(
        t: Tensor,
        shard: candle_nn::var_builder::Shard,
        global_dim0: usize,
        global_dim1: usize,
        name: &str,
    ) -> Result<Tensor> {
        if shard.world_size <= 1 {
            return Ok(t);
        }
        if shard.dim > 1 {
            candle_core::bail!("unexpected shard dim {} for {}", shard.dim, name);
        }
        let (d0, d1) = t.dims2()?;
        if shard.dim == 0 {
            let local = global_dim0 / shard.world_size;
            if d0 == local {
                return Ok(t);
            }
            if d0 == global_dim0 {
                return t.narrow(0, shard.rank * local, local)?.contiguous();
            }
            candle_core::bail!(
                "unexpected {} shape ({}, {}), shard dim 0 expects local {} or global {}",
                name,
                d0,
                d1,
                local,
                global_dim0
            );
        }

        let local = global_dim1 / shard.world_size;
        if d1 == local {
            return Ok(t);
        }
        if d1 == global_dim1 {
            return t.narrow(1, shard.rank * local, local)?.contiguous();
        }
        candle_core::bail!(
            "unexpected {} shape ({}, {}), shard dim 1 expects local {} or global {}",
            name,
            d0,
            d1,
            local,
            global_dim1
        );
    }

    fn normalize_sharded_1d(
        t: Tensor,
        shard: candle_nn::var_builder::Shard,
        global_dim: usize,
        name: &str,
    ) -> Result<Tensor> {
        if shard.world_size <= 1 {
            return Ok(t);
        }
        let d0 = t.dim(0)?;
        let local = global_dim / shard.world_size;
        if d0 == local {
            return Ok(t);
        }
        if d0 == global_dim {
            return t.narrow(0, shard.rank * local, local)?.contiguous();
        }
        candle_core::bail!(
            "unexpected {} shape ({}), expects local {} or global {}",
            name,
            d0,
            local,
            global_dim
        );
    }

    fn load_sharded_bias(
        vb: &VarBuilderX,
        out_dim: usize,
        shard: candle_nn::var_builder::Shard,
        dtype: DType,
    ) -> Result<Option<Tensor>> {
        let bias = match &vb.0 {
            Either::Left(inner) => {
                inner.get_with_hints_dtype((out_dim,), "bias", shard, DType::F32)
            }
            Either::Right(_) => return Ok(None),
        };
        let Ok(bias) = bias else {
            return Ok(None);
        };
        let bias = Self::normalize_sharded_1d(bias, shard, out_dim, "bias")?;
        if bias.dtype() != dtype {
            Ok(Some(bias.to_dtype(dtype)?))
        } else {
            Ok(Some(bias))
        }
    }

    fn try_load_sharded_fp8_weight_scale(
        vb: &VarBuilderX,
        out_dim: usize,
        in_dim: usize,
        shard: candle_nn::var_builder::Shard,
        block_size: &[usize],
    ) -> Result<Option<(Tensor, Tensor)>> {
        if !vb.has_key("weight_scale") && !vb.has_key("weight_scale_inv") {
            return Ok(None);
        }

        let by = block_size[0];
        let bx = block_size[1];
        let scale_dim0 = out_dim.div_ceil(by);
        let scale_dim1 = in_dim.div_ceil(bx);

        let weight = match vb
            .get_with_hints_dtype((out_dim, in_dim), "weight", shard, DType::F8E4M3)
            .or_else(|_| vb.get_with_hints_dtype((out_dim, in_dim), "weight", shard, DType::U8))
        {
            Ok(weight) => weight,
            Err(_) => return Ok(None),
        };
        let weight = Self::normalize_sharded_2d(weight, shard, out_dim, in_dim, "weight")?;

        let weight_scale = match vb.get_with_hints_dtype(
            (scale_dim0, scale_dim1),
            "weight_scale",
            shard,
            DType::F32,
        ) {
            Ok(scale) => scale,
            Err(_) => match vb.get_with_hints_dtype(
                (scale_dim0, scale_dim1),
                "weight_scale_inv",
                shard,
                DType::F32,
            ) {
                Ok(scale) => scale,
                Err(_) => return Ok(None),
            },
        };
        let weight_scale = Self::normalize_sharded_2d(
            weight_scale,
            shard,
            scale_dim0,
            scale_dim1,
            "weight_scale",
        )?;

        Ok(Some((weight, weight_scale)))
    }

    fn try_load_packed_qkv(
        vb: &VarBuilderX,
        hidden_size: usize,
        q_out_dim: usize,
        kv_out_dim: usize,
        attention_bias: bool,
        comm: Rc<Comm>,
        kv_shard: candle_nn::var_builder::Shard,
        dtype: DType,
        quant_cfg: &Option<crate::utils::config::QuantConfig>,
        quant: &Option<String>,
        k_eq_v: bool,
    ) -> Result<Option<QkvProjection>> {
        if vb.is_qvar_builder() || quant.is_some() {
            return Ok(None);
        }

        let q_shard = shard(0, comm.rank(), comm.world_size());
        let q_vb = vb.pp("q_proj");
        let k_vb = vb.pp("k_proj");
        let v_vb = if k_eq_v {
            vb.pp("k_proj")
        } else {
            vb.pp("v_proj")
        };

        if let Some(cfg) = quant_cfg {
            if cfg.quant_method != "fp8"
                || [&q_vb, &k_vb, &v_vb]
                    .iter()
                    .any(|v| cfg.should_skip_module(v.module_path()) || v.has_key("input_scale"))
            {
                return Ok(None);
            }
            let block_size = cfg.fp8_block_size(hidden_size)?;

            let Some((q_weight, q_scale)) = Self::try_load_sharded_fp8_weight_scale(
                &q_vb,
                q_out_dim,
                hidden_size,
                q_shard,
                &block_size,
            )?
            else {
                return Ok(None);
            };
            let Some((k_weight, k_scale)) = Self::try_load_sharded_fp8_weight_scale(
                &k_vb,
                kv_out_dim,
                hidden_size,
                kv_shard,
                &block_size,
            )?
            else {
                return Ok(None);
            };
            let Some((v_weight, v_scale)) = Self::try_load_sharded_fp8_weight_scale(
                &v_vb,
                kv_out_dim,
                hidden_size,
                kv_shard,
                &block_size,
            )?
            else {
                return Ok(None);
            };

            let local_q = q_weight.dim(0)?;
            let local_k = k_weight.dim(0)?;
            let local_v = v_weight.dim(0)?;
            let by = block_size[0];
            let q_global_start = q_shard.rank * local_q;
            let k_global_start = q_out_dim + kv_shard.rank * local_k;
            let v_global_start = q_out_dim + kv_out_dim + kv_shard.rank * local_v;
            if q_global_start % by != 0 || k_global_start % by != 0 || v_global_start % by != 0 {
                return Ok(None);
            }

            let packed_weight = Tensor::cat(&[&q_weight, &k_weight, &v_weight], 0)?;
            let packed_scale = Tensor::cat(&[&q_scale, &k_scale, &v_scale], 0)?;
            let packed_bias = if attention_bias {
                let q_bias = Self::load_sharded_bias(&q_vb, q_out_dim, q_shard, dtype)?;
                let k_bias = Self::load_sharded_bias(&k_vb, kv_out_dim, kv_shard, dtype)?;
                let v_bias = Self::load_sharded_bias(&v_vb, kv_out_dim, kv_shard, dtype)?;
                match (q_bias, k_bias, v_bias) {
                    (Some(qb), Some(kb), Some(vb)) => Some(Tensor::cat(&[&qb, &kb, &vb], 0)?),
                    (None, None, None) => None,
                    _ => return Ok(None),
                }
            } else {
                None
            };

            #[cfg(feature = "cuda")]
            let sm_version = attention_rs::cuda_utils::sm_version(vb.device().as_cuda_device()?)
                .unwrap_or(0) as usize;

            #[cfg(not(feature = "cuda"))]
            let sm_version = 0;

            let merged = MergedParallelColumnLinear::from_packed_local_fp8(
                packed_weight,
                packed_scale,
                packed_bias,
                block_size,
                sm_version,
                vec![local_q, local_k, local_v],
            )?;
            return Ok(Some(QkvProjection::Packed(merged)));
        }

        if quant_cfg.is_some() {
            return Ok(None);
        }

        let q_weight =
            q_vb.get_with_hints_dtype((q_out_dim, hidden_size), "weight", q_shard, dtype)?;
        let k_weight =
            k_vb.get_with_hints_dtype((kv_out_dim, hidden_size), "weight", kv_shard, dtype)?;
        let v_weight =
            v_vb.get_with_hints_dtype((kv_out_dim, hidden_size), "weight", kv_shard, dtype)?;

        let local_q = q_weight.dim(0)?;
        let local_k = k_weight.dim(0)?;
        let local_v = v_weight.dim(0)?;
        let packed_weight = Tensor::cat(&[&q_weight, &k_weight, &v_weight], 0)?;

        let packed_bias = if attention_bias {
            let q_bias = Self::load_sharded_bias(&q_vb, q_out_dim, q_shard, dtype)?;
            let k_bias = Self::load_sharded_bias(&k_vb, kv_out_dim, kv_shard, dtype)?;
            let v_bias = Self::load_sharded_bias(&v_vb, kv_out_dim, kv_shard, dtype)?;
            match (q_bias, k_bias, v_bias) {
                (Some(qb), Some(kb), Some(vb)) => Some(Tensor::cat(&[&qb, &kb, &vb], 0)?),
                (None, None, None) => None,
                _ => return Ok(None),
            }
        } else {
            None
        };

        let merged = MergedParallelColumnLinear::from_packed_local(
            packed_weight,
            packed_bias,
            vec![local_q, local_k, local_v],
            &None,
        )?;
        Ok(Some(QkvProjection::Packed(merged)))
    }

    pub fn new(
        vb: VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        attention_scale: Option<f32>,
        sliding_window: Option<usize>,
        dtype: DType,
    ) -> Result<Self> {
        Self::new_with_options(
            vb,
            comm,
            config,
            attention_scale,
            sliding_window,
            dtype,
            false,
            false,
            false,
        )
    }

    /// `kv_shared`: load only `q_proj`; `forward_with_kv` must then get `shared_kv`.
    pub fn new_with_options(
        vb: VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        attention_scale: Option<f32>,
        sliding_window: Option<usize>,
        dtype: DType,
        k_eq_v: bool,
        qk_l2_norm: bool,
        kv_shared: bool,
    ) -> Result<Self> {
        let hidden_size = config.hidden_size;
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim.unwrap_or(hidden_size / num_heads);
        let key_map: HashMap<&str, &str> = [
            ("q_proj", "attn_q"),
            ("k_proj", "attn_k"),
            ("v_proj", "attn_v"),
            ("o_proj", "attn_output"),
            ("q_norm", "attn_q_norm"),
            ("k_norm", "attn_k_norm"),
        ]
        .iter()
        .cloned()
        .collect();

        let is_qvar_builder = vb.is_qvar_builder();
        let arch = config.architectures.as_ref().unwrap()[0].clone();
        let is_qwen35_or_next = matches!(
            arch.as_str(),
            "Qwen3_5ForCausalLM"
                | "Qwen3_5ForConditionalGeneration"
                | "Qwen3_5MoeForCausalLM"
                | "Qwen3_5MoeForConditionalGeneration"
                | "Qwen3NextForCausalLM"
                | "Qwen3NextForConditionalGeneration"
                | "Qwen4ExpForConditionalGeneration"
                | "Qwen4ExpForCausalLM"
                | "Qwen4ForCausalLM"
                | "Qwen4ForConditionalGeneration"
                | "Qwen4MoeForCausalLM"
                | "Qwen4MoeForConditionalGeneration"
        );
        let attention_bias = if is_qwen35_or_next {
            config.qkv_bias.or(config.attention_bias).unwrap_or(false)
        } else {
            config.qkv_bias.or(config.attention_bias).unwrap_or(true)
        };
        let attn_output_gate = if is_qwen35_or_next {
            config.attn_output_gate.unwrap_or(true)
        } else {
            config.attn_output_gate.unwrap_or(false)
        };
        let q_out_dim = num_heads * head_dim * if attn_output_gate { 2 } else { 1 };
        let is_gemma = arch == "Gemma3ForConditionalGeneration".to_string()
            || arch == "Gemma3ForCausalLM".to_string();
        let is_mlx_nvfp4 = config
            .quantization_config
            .as_ref()
            .is_some_and(|q| q.is_mlx_nvfp4);
        // Qwen3.5/Qwen3Next HF weights use Gemma-style +1 weight semantics for
        // q/k norms. MLX-sanitized NVFP4 checkpoints store the actual weights.
        let qk_norm_add_one = is_gemma || (is_qwen35_or_next && !is_qvar_builder && !is_mlx_nvfp4);

        let world_size = comm.world_size();
        let attention_heads = num_heads / world_size;
        let (kv_heads, kv_shard) = kv_head_shard(num_kv_heads, comm.rank(), world_size)?;

        let qwen4_gguf = is_qvar_builder && crate::utils::is_qwen4_arch_name(&arch);
        let qkv_proj = if qwen4_gguf {
            let col = |name, rows, sd| {
                load_dense_gguf_linear(&vb, name, (rows, hidden_size), sd, dtype)
                    .map(TensorParallelColumnLinear::new)
            };
            QkvProjection::Separate {
                q_proj: col(
                    "attn_q.weight",
                    q_out_dim,
                    shard(0, comm.rank(), world_size),
                )?,
                k_proj: col("attn_k.weight", num_kv_heads * head_dim, kv_shard)?,
                v_proj: col("attn_v.weight", num_kv_heads * head_dim, kv_shard)?,
            }
        } else if kv_shared {
            QkvProjection::QOnly {
                q_proj: TensorParallelColumnLinear::load_with_hints(
                    hidden_size,
                    q_out_dim,
                    attention_bias,
                    if is_qvar_builder {
                        vb.pp(key_map["q_proj"])
                    } else {
                        vb.pp("q_proj")
                    },
                    comm.clone(),
                    &config.quantization_config,
                    &config.quant,
                    dtype,
                )?,
            }
        } else if let Some(packed) = Self::try_load_packed_qkv(
            &vb,
            hidden_size,
            q_out_dim,
            num_kv_heads * head_dim,
            attention_bias,
            comm.clone(),
            kv_shard,
            dtype,
            &config.quantization_config,
            &config.quant,
            k_eq_v,
        )? {
            packed
        } else {
            let q_proj = TensorParallelColumnLinear::load_with_hints(
                hidden_size,
                q_out_dim,
                attention_bias,
                if is_qvar_builder {
                    vb.pp(key_map["q_proj"])
                } else {
                    vb.pp("q_proj")
                },
                comm.clone(),
                &config.quantization_config,
                &config.quant,
                dtype,
            )?;
            let k_proj = TensorParallelColumnLinear::load_with_shard(
                hidden_size,
                num_kv_heads * head_dim,
                attention_bias,
                if is_qvar_builder {
                    vb.pp(key_map["k_proj"])
                } else {
                    vb.pp("k_proj")
                },
                kv_shard,
                &config.quantization_config,
                &config.quant,
                dtype,
            )?;
            let high_precision_quant = config
                .quant
                .as_deref()
                .map(|quant| isq_high_precision_quant(quant).to_string());
            let v_proj = TensorParallelColumnLinear::load_with_shard(
                hidden_size,
                num_kv_heads * head_dim,
                attention_bias,
                if is_qvar_builder {
                    vb.pp(key_map[if k_eq_v { "k_proj" } else { "v_proj" }])
                } else {
                    vb.pp(if k_eq_v { "k_proj" } else { "v_proj" })
                },
                kv_shard,
                &config.quantization_config,
                if config.quant.is_some() && config.quantization_config.is_none() {
                    &high_precision_quant
                } else {
                    &None
                },
                dtype,
            )?;
            if is_qvar_builder {
                if let Some(packed) = Self::try_pack_gguf_qkv(&q_proj, &k_proj, &v_proj, dtype) {
                    packed
                } else {
                    QkvProjection::Separate {
                        q_proj: q_proj.with_verify_tiles()?,
                        k_proj: k_proj.with_verify_tiles()?,
                        v_proj: v_proj.with_verify_tiles()?,
                    }
                }
            } else {
                QkvProjection::Separate {
                    q_proj,
                    k_proj,
                    v_proj,
                }
            }
        };

        let o_proj = if qwen4_gguf {
            let out = load_dense_gguf_linear(
                &vb,
                "attn_output.weight",
                (hidden_size, num_heads * head_dim),
                shard(1, comm.rank(), world_size),
                dtype,
            )?;
            TensorParallelRowLinear::new(out, comm.clone(), dtype)
        } else {
            TensorParallelRowLinear::load_with_hints(
                num_heads * head_dim,
                hidden_size,
                if is_qvar_builder {
                    vb.pp(key_map["o_proj"])
                } else {
                    vb.pp("o_proj")
                },
                comm.clone(),
                &config.quantization_config,
                &config.quant,
                dtype,
            )?
        };

        let norm_dtype = if is_qvar_builder
            || config.quant.is_some()
            || config.quantization_config.is_some()
            || config.is_f16_mode
        {
            DType::F32
        } else {
            dtype
        };
        let q_norm_vb = if is_qvar_builder {
            vb.pp(key_map["q_norm"])
        } else {
            vb.pp("q_norm")
        };
        let k_norm_vb = if is_qvar_builder {
            vb.pp(key_map["k_norm"])
        } else {
            vb.pp("k_norm")
        };

        let q_norm = rms_norm(
            head_dim,
            config.rms_norm_eps,
            q_norm_vb.clone(),
            norm_dtype,
            qk_norm_add_one,
        );
        let k_norm = rms_norm(
            head_dim,
            config.rms_norm_eps,
            k_norm_vb.clone(),
            norm_dtype,
            qk_norm_add_one,
        );

        let (q_norm, k_norm, full_dim_qk_norm) = if q_norm.is_ok() && k_norm.is_ok() {
            (Some(q_norm.unwrap()), Some(k_norm.unwrap()), false)
        } else {
            let q_shard = shard(0, comm.rank(), comm.world_size());
            let q_full = rms_norm_sharded(
                num_heads * head_dim,
                config.rms_norm_eps,
                q_norm_vb,
                norm_dtype,
                qk_norm_add_one,
                q_shard,
            );
            let k_full = rms_norm_sharded(
                num_kv_heads * head_dim,
                config.rms_norm_eps,
                k_norm_vb,
                norm_dtype,
                qk_norm_add_one,
                kv_shard,
            );
            if q_full.is_ok() && k_full.is_ok() {
                (Some(q_full.unwrap()), Some(k_full.unwrap()), true)
            } else {
                (None, None, false)
            }
        };

        let is_gemma4 = arch == "Gemma4ForConditionalGeneration" || arch == "Gemma4ForCausalLM";
        let v_norm_eps = if is_gemma4 {
            Some(config.rms_norm_eps)
        } else {
            None
        };

        let lora = if kv_shared {
            None
        } else {
            let path = vb.module_path();
            let kv = num_kv_heads * head_dim;
            use crate::core::lora::Site;
            (|| {
                Some([
                    Site::new(
                        path,
                        "q_proj",
                        hidden_size,
                        q_out_dim,
                        shard(0, comm.rank(), world_size),
                    )?,
                    Site::new(path, "k_proj", hidden_size, kv, kv_shard)?,
                    Site::new(path, "v_proj", hidden_size, kv, kv_shard)?,
                    Site::new(
                        path,
                        "o_proj",
                        num_heads * head_dim,
                        hidden_size,
                        shard(1, comm.rank(), world_size),
                    )?,
                ])
            })()
        };
        Ok(Self {
            lora,
            qkv_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: attention_heads,
            num_kv_heads: kv_heads,
            head_dim,
            attn_output_gate,
            gate_proj: None,
            attn: PagedAttention::new(
                attention_heads,
                head_dim,
                attention_scale.unwrap_or(1. / (head_dim as f32).sqrt()),
                Some(kv_heads),
                sliding_window,
                vb.device().clone(),
                None,
                config.kvcache_dtype.is_fp8_keys(),
            )?,
            softcapping: config.attn_logit_softcapping,
            dtype,
            full_dim_qk_norm,
            is_qvar_builder,
            qk_l2_norm,
            promote_qk_to_f32: is_qvar_builder || config.higher_precision_required() || qk_l2_norm,
            v_norm_eps,
        })
    }

    /// Separate, per-channel sigmoid gate projected from the attention input.
    pub(crate) fn with_output_gate(mut self, gate: TensorParallelColumnLinear) -> Self {
        self.gate_proj = Some(gate);
        self
    }

    pub(crate) fn require_head_norms(&self) -> Result<()> {
        if self.full_dim_qk_norm || self.q_norm.is_none() || self.k_norm.is_none() {
            candle_core::bail!("Expected per-head query and key normalization weights");
        }
        Ok(())
    }

    pub(crate) fn with_head_norms(mut self, q: NormX, k: NormX) -> Self {
        self.q_norm = Some(q);
        self.k_norm = Some(k);
        self.full_dim_qk_norm = false;
        self
    }

    fn apply_qkv_lora(
        &self,
        xs: &Tensor,
        q_raw: Tensor,
        k: Tensor,
        v: Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        // Apply the three independently scaled PEFT projections after the
        // base projection has been split, before gating, QK norm and RoPE.
        Ok(if let Some([q_site, k_site, v_site, _]) = self.lora {
            (
                q_site.apply(xs, q_raw)?,
                k_site.apply(xs, k)?,
                v_site.apply(xs, v)?,
            )
        } else {
            (q_raw, k, v)
        })
    }

    fn query_and_gate(
        &self,
        xs: &Tensor,
        q_raw: Tensor,
        seq_len: usize,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let local_q_dim = self.num_heads * self.head_dim;
        if self.attn_output_gate {
            let q_dim = q_raw.dim(1)?;
            if q_dim != local_q_dim * 2 {
                candle_core::bail!(
                    "q_proj output dim mismatch for gated attention, expected {}, got {}",
                    local_q_dim * 2,
                    q_dim
                );
            }
            let q_gate = q_raw.reshape((seq_len, self.num_heads, self.head_dim * 2))?;
            let q = q_gate.narrow(2, 0, self.head_dim)?;
            let gate = q_gate.narrow(2, self.head_dim, self.head_dim)?;
            Ok((
                q.reshape((seq_len, local_q_dim))?,
                Some(gate.reshape((seq_len, local_q_dim))?),
            ))
        } else {
            Ok((
                q_raw,
                self.gate_proj
                    .as_ref()
                    .map(|proj| proj.forward(xs))
                    .transpose()?,
            ))
        }
    }

    /// Promote Q/K to F32 when needed and apply per-token or per-head RMSNorm before RoPE.
    fn prepare_qk_for_rope(
        &self,
        q: Tensor,
        k: Tensor,
        seq_len: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (q, k) = if self.promote_qk_to_f32 && q.dtype() != DType::F32 {
            (q.to_dtype(DType::F32)?, k.to_dtype(DType::F32)?)
        } else {
            (q, k)
        };

        let (q, k) = if self.q_norm.is_some() && self.k_norm.is_some() {
            if self.full_dim_qk_norm {
                let q_2d = q.reshape((seq_len, self.num_heads * self.head_dim))?;
                let k_2d = k.reshape((seq_len, self.num_kv_heads * self.head_dim))?;
                let q_2d = self.q_norm.as_ref().unwrap().forward(&q_2d)?;
                let k_2d = self.k_norm.as_ref().unwrap().forward(&k_2d)?;
                (
                    q_2d.reshape((seq_len, self.num_heads, self.head_dim))?,
                    k_2d.reshape((seq_len, self.num_kv_heads, self.head_dim))?,
                )
            } else {
                // Per-head RMSNorm: flattening (S,H,D) -> (S*H,D) is equivalent to
                // applying norm directly on the 3D tensor when weight size is head_dim.
                let q_flat = q.flatten(0, 1)?;
                let k_flat = k.flatten(0, 1)?;
                let q_flat = self.q_norm.as_ref().unwrap().forward(&q_flat)?;
                let k_flat = self.k_norm.as_ref().unwrap().forward(&k_flat)?;
                (
                    q_flat.reshape((seq_len, self.num_heads, self.head_dim))?,
                    k_flat.reshape((seq_len, self.num_kv_heads, self.head_dim))?,
                )
            }
        } else {
            (q, k)
        };

        Ok((q, k))
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        rotary_emb: &Option<Arc<dyn ApplyRotaryEmbedding>>,
        attention_mask: Option<&Vec<Tensor>>,
        positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
    ) -> Result<Tensor> {
        self.forward_ext(
            xs,
            rotary_emb,
            attention_mask,
            positions,
            cache,
            input_metadata,
            None,
        )
    }

    pub fn forward_ext(
        &self,
        xs: &Tensor,
        rotary_emb: &Option<Arc<dyn ApplyRotaryEmbedding>>,
        attention_mask: Option<&Vec<Tensor>>,
        positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        q_scale: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_with_kv(
            xs,
            rotary_emb,
            attention_mask,
            positions,
            cache,
            input_metadata,
            q_scale,
            None,
        )
        .map(|(y, _)| y)
    }

    /// Like `forward_ext`, but returns the K/V written to the cache. With `shared_kv`
    /// (producer layer, its K/V), attends over the producer's K/V and cache instead of
    /// its own, as Gemma4 KV-shared layers do.
    pub fn forward_with_kv(
        &self,
        xs: &Tensor,
        rotary_emb: &Option<Arc<dyn ApplyRotaryEmbedding>>,
        attention_mask: Option<&Vec<Tensor>>,
        positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        q_scale: Option<&Tensor>,
        shared_kv: Option<(&Attention, &Tensor, &Tensor)>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        self.forward_with_kv_inner(
            xs,
            rotary_emb,
            attention_mask,
            positions,
            cache,
            input_metadata,
            q_scale,
            shared_kv,
            None,
        )
    }

    /// Qwen4 QSA path: use preselected compressed blocks with the same paged
    /// KV cache used by ordinary full attention.
    pub fn forward_qsa_sparse(
        &self,
        xs: &Tensor,
        rotary_emb: Arc<dyn ApplyRotaryEmbedding>,
        positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        selected_groups: &Tensor,
        compress_ratio: usize,
    ) -> Result<Tensor> {
        self.forward_with_kv_inner(
            xs,
            &Some(rotary_emb),
            None,
            positions,
            cache,
            input_metadata,
            None,
            None,
            Some((selected_groups, compress_ratio)),
        )
        .map(|(y, _)| y)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_kv_inner(
        &self,
        xs: &Tensor,
        rotary_emb: &Option<Arc<dyn ApplyRotaryEmbedding>>,
        attention_mask: Option<&Vec<Tensor>>,
        positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        q_scale: Option<&Tensor>,
        shared_kv: Option<(&Attention, &Tensor, &Tensor)>,
        qsa_sparse: Option<(&Tensor, usize)>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let (seq_len, _) = xs.dims2()?;

        let (q_raw, k, v) = match &self.qkv_proj {
            QkvProjection::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => (
                q_proj.forward(xs)?,
                k_proj.forward(xs)?,
                v_proj.forward(xs)?,
            ),
            QkvProjection::Packed(qkv_proj) => {
                let qkv = qkv_proj.forward(xs)?;
                if qkv.len() != 3 {
                    candle_core::bail!(
                        "Expected 3 outputs from packed qkv projection, got {}",
                        qkv.len()
                    );
                }
                (qkv[0].clone(), qkv[1].clone(), qkv[2].clone())
            }
            QkvProjection::QOnly { q_proj } => {
                if shared_kv.is_none() {
                    candle_core::bail!("KV-shared attention layer called without shared K/V");
                }
                // Zeros only feed the K norm/RoPE path below; `shared_kv` replaces them.
                let q = q_proj.forward(xs)?;
                let z = Tensor::zeros(
                    (seq_len, self.num_kv_heads * self.head_dim),
                    q.dtype(),
                    q.device(),
                )?;
                (q, z.clone(), z)
            }
        };

        let (q_raw, k, v) = self.apply_qkv_lora(xs, q_raw, k, v)?;
        let (q_linear, gate) = self.query_and_gate(xs, q_raw, seq_len)?;
        let q = q_linear.reshape((seq_len, self.num_heads, self.head_dim))?;
        let k = k.reshape((seq_len, self.num_kv_heads, self.head_dim))?;
        let v = v.reshape((seq_len, self.num_kv_heads, self.head_dim))?;

        let (q, k) = self.prepare_qk_for_rope(q, k, seq_len)?;

        // Apply rotary embeddings
        let (q, k) = if let Some(rotary_emb) = &rotary_emb {
            match rotary_emb.apply_rotary_emb_qkv(&q, &k, positions)? {
                Some((q_new, k_new)) => (q_new, k_new),
                None => (q, k),
            }
        } else {
            (q, k)
        };

        let (q, k) = if self.qk_l2_norm {
            let q_rms = (q.sqr()?.mean_keepdim(D::Minus1)? + 1e-5)?.sqrt()?;
            let k_rms = (k.sqr()?.mean_keepdim(D::Minus1)? + 1e-5)?.sqrt()?;
            let q = q.broadcast_div(&q_rms)?;
            let k = k.broadcast_div(&k_rms)?;
            (q, k)
        } else {
            (q, k)
        };

        let (mut q, k) = if q.dtype() != self.dtype {
            let q = q.to_dtype(self.dtype)?;
            let k = k.to_dtype(self.dtype)?;
            (q, k)
        } else {
            (q, k)
        };

        let v = if v.dtype() != self.dtype {
            v.to_dtype(self.dtype)?
        } else {
            v
        };

        let v = if let Some(eps) = self.v_norm_eps {
            let orig_dtype = v.dtype();
            let v_f32 = v.to_dtype(DType::F32)?;
            let mean_sq = v_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
            let rms = (mean_sq + eps)?.sqrt()?;
            v_f32.broadcast_div(&rms)?.to_dtype(orig_dtype)?
        } else {
            v
        };

        // A KV-shared layer runs on its producer's PagedAttention: same logical layer index
        // (TurboQuant buffers, FP8 KV scales) and split-K workspace as the cache it reads.
        let (attn, k, v) = match shared_kv {
            Some((producer, k, v)) => (&producer.attn, k.clone(), v.clone()),
            None => (&self.attn, k, v),
        };

        if let Some(rotary_emb) = &rotary_emb {
            if let (Some(original_max_position_embeddings), Some(llama_4_scaling_beta)) = (
                rotary_emb.get_original_max_position_embeddings(),
                rotary_emb.get_llama_4_scaling_beta(),
            ) {
                use crate::utils::get_llama4_attn_scale;
                let scale = get_llama4_attn_scale(
                    &positions,
                    llama_4_scaling_beta,
                    original_max_position_embeddings as f64,
                )?
                .to_dtype(q.dtype())?;
                let scale = scale.squeeze(0)?.squeeze(0)?.reshape((seq_len, 1, 1))?;
                q = q.broadcast_mul(&scale)?;
            }
        }

        if let Some(scale) = q_scale {
            let scale = scale.reshape((seq_len, 1, 1))?;
            q = q
                .to_dtype(DType::F32)?
                .broadcast_mul(&scale.to_dtype(DType::F32)?)?
                .to_dtype(q.dtype())?;
        }

        let y = if let Some((selected_groups, compress_ratio)) = qsa_sparse {
            let (key_cache, value_cache) = cache.ok_or_else(|| {
                candle_core::Error::Msg("Qwen4 QSA requires a paged K/V cache".into())
            })?;
            attn.forward_qsa_sparse(
                &q,
                &k,
                &v,
                key_cache,
                value_cache,
                selected_groups,
                positions,
                input_metadata,
                compress_ratio,
                self.num_kv_heads,
                self.head_dim,
                self.softcapping,
            )?
        } else {
            attn.forward(
                &q,
                &k,
                &v,
                attention_mask,
                cache.map(|(k_, _)| k_.clone()),
                cache.map(|(_, v_)| v_.clone()),
                input_metadata,
                self.softcapping,
            )?
        }
        .reshape((seq_len, ()))?;

        let y = if let Some(gate) = gate {
            let gate = if gate.dtype() != y.dtype() {
                gate.to_dtype(y.dtype())?
            } else {
                gate
            };
            y.broadcast_mul(&candle_nn::ops::sigmoid(&gate)?)?
        } else {
            y
        };

        let y = if self.is_qvar_builder {
            y
        } else {
            y.to_dtype(xs.dtype())?
        };
        Ok((
            self.o_proj
                .forward_with_lora(&y, self.lora.map(|sites| sites[3]))?,
            (k, v),
        ))
    }

    /// Optimized single-token attention without KV cache or paged attention.
    /// For seq_len=1, self-attention is trivially: softmax([1x1]) * V = V.
    /// We still compute Q/K/V projections and apply RoPE for correctness of
    /// the output projection, but skip the attention kernel entirely.
    pub fn forward_single_token_no_cache(
        &self,
        xs: &Tensor,
        rotary_emb: &Arc<dyn ApplyRotaryEmbedding>,
        positions: &Tensor,
    ) -> Result<Tensor> {
        let (seq_len, _) = xs.dims2()?;

        let (q_raw, k, v) = match &self.qkv_proj {
            QkvProjection::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => (
                q_proj.forward(xs)?,
                k_proj.forward(xs)?,
                v_proj.forward(xs)?,
            ),
            QkvProjection::Packed(qkv_proj) => {
                let qkv = qkv_proj.forward(xs)?;
                (qkv[0].clone(), qkv[1].clone(), qkv[2].clone())
            }
            QkvProjection::QOnly { .. } => {
                candle_core::bail!(
                    "forward_single_token_no_cache: KV-shared layers need shared K/V"
                )
            }
        };

        // Handle attn_output_gate (Qwen3.5 uses gated attention: Q proj outputs Q + gate)
        let (q_raw, k, v) = self.apply_qkv_lora(xs, q_raw, k, v)?;
        let (q_linear, gate) = self.query_and_gate(xs, q_raw, seq_len)?;
        let q = q_linear.reshape((seq_len, self.num_heads, self.head_dim))?;
        let k = k.reshape((seq_len, self.num_kv_heads, self.head_dim))?;
        let v = v.reshape((seq_len, self.num_kv_heads, self.head_dim))?;

        let (q, k) = self.prepare_qk_for_rope(q, k, seq_len)?;

        // Apply rotary embeddings (needed even for single token for positional encoding)
        let (_q, _k) = match rotary_emb.apply_rotary_emb_qkv(&q, &k, positions)? {
            Some((q_new, k_new)) => (q_new, k_new),
            None => (q, k),
        };

        // For seq_len=1: softmax(Q*K^T / sqrt(d)) * V = V (single element softmax = 1.0)
        // Output shape: (seq_len, num_heads * head_dim) after GQA expansion
        let n_rep = self.num_heads / self.num_kv_heads;
        let y = if n_rep > 1 {
            v.unsqueeze(2)?
                .expand((seq_len, self.num_kv_heads, n_rep, self.head_dim))?
                .reshape((seq_len, self.num_heads * self.head_dim))?
        } else {
            v.reshape((seq_len, self.num_heads * self.head_dim))?
        };

        // Apply gated attention if needed
        let y = if let Some(gate) = gate {
            let gate = if gate.dtype() != y.dtype() {
                gate.to_dtype(y.dtype())?
            } else {
                gate
            };
            y.broadcast_mul(&candle_nn::ops::sigmoid(&gate)?)?
        } else {
            y
        };

        let y = if self.is_qvar_builder {
            y
        } else {
            y.to_dtype(xs.dtype())?
        };
        self.o_proj
            .forward_with_lora(&y, self.lora.map(|sites| sites[3]))
    }
}

pub struct NaiveAttention {
    q_proj: ReplicatedLinear,
    k_proj: ReplicatedLinear,
    v_proj: ReplicatedLinear,
    o_proj: ReplicatedLinear,
    scale: f64,
    num_heads: usize,
    head_dim: usize,
    softcapping: Option<f64>,
}

impl NaiveAttention {
    pub fn new(
        vb: VarBuilderX,
        num_heads: usize,
        hidden_size: usize,
        head_dim: usize,
        softcapping: Option<f64>,
        dtype: DType,
        key_mappings: HashMap<String, String>,
    ) -> Result<Self> {
        let key_map: HashMap<&str, &str> = [
            ("q_proj", "attn_q"),
            ("k_proj", "attn_k"),
            ("v_proj", "attn_v"),
            ("o_proj", "attn_output"),
        ]
        .iter()
        .cloned()
        .collect();
        let is_qvar_builder = vb.is_qvar_builder();

        let q_proj = ReplicatedLinear::load_b(
            hidden_size,
            hidden_size,
            true,
            if is_qvar_builder {
                vb.pp(key_map["q_proj"])
            } else {
                vb.pp("q_proj")
            },
            &None,
            &None,
            dtype,
        )?;

        let k_proj = ReplicatedLinear::load_b(
            hidden_size,
            hidden_size,
            true,
            if is_qvar_builder {
                vb.pp(key_map["k_proj"])
            } else {
                vb.pp("k_proj")
            },
            &None,
            &None,
            dtype,
        )?;

        let v_proj = ReplicatedLinear::load_b(
            hidden_size,
            hidden_size,
            true,
            if is_qvar_builder {
                vb.pp(key_map["v_proj"])
            } else {
                vb.pp("v_proj")
            },
            &None,
            &None,
            dtype,
        )?;

        let o_proj = ReplicatedLinear::load_b(
            hidden_size,
            hidden_size,
            true,
            if is_qvar_builder {
                vb.pp(key_map["o_proj"])
            } else {
                if key_mappings.contains_key("o_proj") {
                    vb.pp(&key_mappings["o_proj"])
                } else {
                    vb.pp("o_proj")
                }
            },
            &None,
            &None,
            dtype,
        )?;

        let scale = (head_dim as f64).powf(-0.5);
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            scale,
            num_heads,
            head_dim,
            softcapping,
        })
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        emb: &Arc<dyn ApplyRotaryEmbedding>,
        positions: &Option<Tensor>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, seq_len, _) = xs.dims3()?;
        let q = self.q_proj.forward(xs)?;
        let k = self.k_proj.forward(xs)?;
        let v = self.v_proj.forward(xs)?;

        let shape = (b, seq_len, self.num_heads, self.head_dim);
        let q_packed = q
            .reshape(((), self.num_heads, self.head_dim))?
            .contiguous()?;
        let k_packed = k
            .reshape(((), self.num_heads, self.head_dim))?
            .contiguous()?;
        let v = v.reshape(shape)?.transpose(1, 2)?.contiguous()?;

        let (q_packed, k_packed) = if let Some(positions) = positions {
            match emb.apply_rotary_emb_qkv(&q_packed, &k_packed, positions)? {
                Some((q_new, k_new)) => (q_new, k_new),
                None => (q_packed, k_packed), // In-place operation, keep originals
            }
        } else {
            (q_packed, k_packed)
        };

        let q = q_packed
            .reshape((b, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k_packed
            .reshape((b, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let chunk_size = 1024;
        let mut attn_chunks = Vec::new();
        let num_chunks = (seq_len + chunk_size - 1) / chunk_size;
        for c in 0..num_chunks {
            let offset = c * chunk_size;
            let len = chunk_size.min(seq_len - offset);
            //chunk at query is correct for the following
            let q_chunk = q.narrow(2, offset, len)?.contiguous()?;
            let mut att = (q_chunk.matmul(&k.t()?)? * f64::from(self.scale))?;

            if let Some(sc) = self.softcapping {
                att = ((att / sc)?.tanh()? * sc)?;
            }
            if let Some(mask) = &mask {
                //mask needs to be chunked
                let q_chunk_mask = mask.narrow(2, offset, len)?; // shape: [1, 1, chunk_len, K_len]
                att = att.broadcast_add(&q_chunk_mask)?;
            }
            att = candle_nn::ops::softmax_last_dim(&att.to_dtype(candle_core::DType::F32)?)?
                .to_dtype(att.dtype())?;

            let att_chunk = att.matmul(&v)?;
            attn_chunks.push(att_chunk);
        }

        let att = Tensor::cat(&attn_chunks, 2)?
            .contiguous()?
            .squeeze(0)?
            .transpose(0, 1)?
            .reshape((b, seq_len, ()))?;
        self.o_proj.forward(&att)
    }
}
