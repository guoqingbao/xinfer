// src/models/layers/deltanet.rs
// Shared Qwen3.5/Qwen3Next GatedDeltaNet linear-attention layer.

use crate::models::layers::distributed::{
    load_restored_gguf_column_linear, load_restored_gguf_merged_qkv_linear,
    load_restored_gguf_row_linear, shard, tensor_parallel_chunk, Comm, MergedParallelColumnLinear,
    TensorParallelColumnLinear, TensorParallelRowLinear,
};
use crate::models::layers::{collect_key_map, VarBuilderX};
use crate::utils::config::Config;
use crate::utils::gguf_helper::{
    restore_qwen35_a_log_from_gguf, restore_qwen35_qkv_weight, undo_tiled_v_heads_first_dim,
    undo_tiled_v_heads_last_dim,
};
use crate::utils::resolve_qwen3_hybrid_config;
use attention_rs::gdn;
use attention_rs::mamba_cache::MambaCache;
use attention_rs::InputMetadata;
use candle_core::{DType, Result, Tensor};
use candle_nn::var_builder::Shard;
use std::rc::Rc;

enum GdnProjection {
    #[cfg(feature = "cuda")]
    Q8QkvzBa { qkvz: gdn::Q8Qkvz, ba: Tensor },
    // Qwen3Next: in_proj_qkvz + in_proj_ba
    FusedQkvzBa {
        in_proj_qkvz: TensorParallelColumnLinear,
        in_proj_ba: TensorParallelColumnLinear,
    },
    // Qwen3.5: in_proj_qkv + in_proj_z + in_proj_ba + in_proj_a
    SplitQkvZaLegacy {
        in_proj_qkv: TensorParallelColumnLinear,
        in_proj_z: TensorParallelColumnLinear,
        in_proj_b: TensorParallelColumnLinear,
        in_proj_a: TensorParallelColumnLinear,
    },
    // Qwen3.5 TP-safe split for packed in_proj_qkv [q|k|v].
    SplitQkvZaMerged {
        in_proj_qkv: MergedParallelColumnLinear,
        in_proj_z: TensorParallelColumnLinear,
        in_proj_b: TensorParallelColumnLinear,
        in_proj_a: TensorParallelColumnLinear,
    },
    // GGUF Qwen3.5: checkpoint rows packed on-device as [q|k|v|z] and [b|a].
    // This preserves quantized bytes while sharing input quantization/launches.
    PackedQkvzBa {
        in_proj_qkvz: MergedParallelColumnLinear,
        in_proj_ba: MergedParallelColumnLinear,
    },
}

struct ProjectedGdnInputs {
    qkv: Tensor,
    z: Tensor,
    b: Tensor,
    a: Tensor,
}

pub struct GatedDeltaNet {
    lora: Option<[crate::core::lora::Site; 5]>,
    #[cfg(feature = "cuda")]
    qwen4_verify: bool,
    projection: GdnProjection,
    out_proj: TensorParallelRowLinear,
    conv_weight: Tensor,
    conv_bias: Option<Tensor>,
    a_log: Tensor,
    dt_bias: Tensor,
    gdn_norm_weight: Tensor,
    gdn_norm_bias: Option<Tensor>,
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    value_dim: usize,
    kv_group_size: usize,
    gdn_layer_idx: usize,
    rms_norm_eps: f64,
    scale: f64,
    /// The dtype for GDN core ops (conv1d, gating, recurrence).
    /// For GGUF/F16 mode: F32; otherwise: model dtype (BF16/F16).
    gdn_dtype: DType,
    /// The model's native dtype (BF16/F16). Used for projection input and weight loading.
    /// Quantized projections (FP8/NVFP4/QLinear) handle dtype internally.
    model_dtype: DType,
    /// Output gate activation for the gated RMSNorm: false = silu (Qwen3.5),
    /// true = sigmoid (Qwen4 `output_gate_type = "sigmoid"`).
    gate_sigmoid: bool,
    conv_mtp_state: Option<Tensor>,
    recurrent_mtp_state: Option<Tensor>,
}

impl GatedDeltaNet {
    fn pack_gguf_qwen35_projection(
        in_proj_qkv: TensorParallelColumnLinear,
        in_proj_z: TensorParallelColumnLinear,
        in_proj_b: TensorParallelColumnLinear,
        in_proj_a: TensorParallelColumnLinear,
        key_dim: usize,
        value_dim: usize,
        num_v_heads: usize,
        dtype: DType,
    ) -> std::result::Result<
        GdnProjection,
        (
            TensorParallelColumnLinear,
            TensorParallelColumnLinear,
            TensorParallelColumnLinear,
            TensorParallelColumnLinear,
        ),
    > {
        let packed = (|| -> Result<GdnProjection> {
            let qkv = in_proj_qkv
                .as_qtensor()
                .ok_or_else(|| candle_core::Error::Msg("qkv is not a native GGUF tensor".into()))?;
            let z = in_proj_z
                .as_qtensor()
                .ok_or_else(|| candle_core::Error::Msg("z is not a native GGUF tensor".into()))?;
            let b = in_proj_b
                .as_qtensor()
                .ok_or_else(|| candle_core::Error::Msg("b is not a native GGUF tensor".into()))?;
            let a = in_proj_a
                .as_qtensor()
                .ok_or_else(|| candle_core::Error::Msg("a is not a native GGUF tensor".into()))?;
            let qkvz_weight =
                candle_core::quantized::QTensor::cat_rows(&[qkv.as_ref(), z.as_ref()])?;
            let ba_weight = candle_core::quantized::QTensor::cat_rows(&[b.as_ref(), a.as_ref()])?;
            let qkvz =
                crate::models::layers::linear::QLinear::from_qparts_x(qkvz_weight, None, dtype)?;
            let ba = crate::models::layers::linear::QLinear::from_qparts_x(ba_weight, None, dtype)?;
            Ok(GdnProjection::PackedQkvzBa {
                in_proj_qkvz: MergedParallelColumnLinear::from_packed_local_qlinear(
                    crate::models::layers::linear::LinearX::QLinear(qkvz),
                    None,
                    vec![key_dim, key_dim, value_dim, value_dim],
                )?,
                in_proj_ba: MergedParallelColumnLinear::from_packed_local_qlinear(
                    crate::models::layers::linear::LinearX::QLinear(ba),
                    None,
                    vec![num_v_heads, num_v_heads],
                )?,
            })
        })();
        packed.map_err(|_| (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a))
    }

    /// Check if a weight at the given VarBuilder path actually carries quantized data.
    /// Returns false when the weight is stored in its original dtype (BF16/F16/F32)
    /// even though the model-level quantization config is set.
    fn is_weight_quantized(vb: &VarBuilderX, quant_method: &str) -> bool {
        if vb.is_qvar_builder() {
            return false;
        }
        match quant_method {
            "fp8" => vb.has_key("weight_scale") || vb.has_key("weight_scale_inv"),
            "mxfp4" => vb.has_key("weight_packed") || vb.has_key("blocks"),
            "nvfp4" => {
                let has_packed = vb.has_key("weight_packed") || vb.has_key("blocks");
                let has_scale = vb.has_key("weight_scale") || vb.has_key("scales");
                let has_nvfp4_second_scale =
                    vb.has_key("weight_scale_2") || vb.has_key("weight_global_scale");
                // MLX NVFP4: just "weight" (U32) + "scales" (U8), no separate global scale
                let is_mlx_nvfp4 = vb.has_key("weight")
                    && vb.has_key("scales")
                    && !has_packed
                    && !has_nvfp4_second_scale;
                (has_packed && has_scale) || (has_nvfp4_second_scale && has_scale) || is_mlx_nvfp4
            }
            "gptq" | "awq" => vb.has_key("qweight") || vb.has_key("B"),
            "compressed-tensors" => vb.has_key("weight_packed") && vb.has_key("weight_scale"),
            _ => true,
        }
    }

    fn is_weight_fp8(vb: &VarBuilderX) -> bool {
        if vb.is_qvar_builder() {
            return false;
        }
        vb.has_key("weight_scale") || vb.has_key("weight_scale_inv")
    }

    /// Resolve effective quantization config for a specific weight.
    /// If the weight is not actually quantized, returns (None, None) so
    /// the loader falls back to the standard unquantized path.
    /// For mixed-precision models (nvfp4 global with FP8 per-weight), detects
    /// FP8 weights and returns an FP8 config so they load correctly.
    fn resolve_quant_for_weight(
        vb: &VarBuilderX,
        quantization_config: &Option<crate::utils::config::QuantConfig>,
        quant: &Option<String>,
    ) -> (Option<crate::utils::config::QuantConfig>, Option<String>) {
        if let Some(cfg) = quantization_config {
            if Self::is_weight_quantized(vb, &cfg.quant_method) {
                return (quantization_config.clone(), quant.clone());
            }
            if cfg.quant_method == "nvfp4" && Self::is_weight_fp8(vb) {
                let mut fp8_cfg = cfg.clone();
                fp8_cfg.quant_method = "fp8".to_string();
                return (Some(fp8_cfg), quant.clone());
            }
        }
        (None, None)
    }

    fn load_projection(
        vb: &VarBuilderX,
        hidden_size: usize,
        num_k_heads_global: usize,
        key_dim_global: usize,
        value_dim_global: usize,
        num_v_heads_global: usize,
        head_v_dim: usize,
        comm: Rc<Comm>,
        config: &Config,
        dtype: DType,
        is_quantized: bool,
    ) -> Result<GdnProjection> {
        let (quantization_config, quant) = if is_quantized {
            (config.quantization_config.clone(), config.quant.clone())
        } else {
            (None, None)
        };
        let mut load_errors = Vec::new();
        let projection_pairs = [
            ("in_proj_qkv", "attn_qkv"),
            ("in_proj_z", "attn_gate"),
            ("in_proj_b", "ssm_beta"),
            ("in_proj_a", "ssm_alpha"),
        ];
        let projection_key_map = collect_key_map(vb.is_qvar_builder(), projection_pairs);

        // Qwen3Next format: fused qkvz + fused ba
        let projection_size_qkvz = key_dim_global * 2 + value_dim_global * 2;
        let projection_size_ba = num_v_heads_global * 2;

        if vb.is_qvar_builder() && vb.has_key("attn_qkv_gate.weight") {
            // Qwen4 GGUF packs [Q,K,V,Z] and [beta,alpha] by projection.
            // Restore tiled V heads before taking the rank-local slice.
            let (rank, world) = (comm.rank(), comm.world_size());
            let k = key_dim_global;
            let v = value_dim_global;
            let n = num_v_heads_global;
            let local = |w: Tensor, head_dim: usize| {
                let w = undo_tiled_v_heads_first_dim(&w, num_k_heads_global, n, head_dim)?;
                tensor_parallel_chunk(&w, 0, rank, world, "Qwen4 GDN V heads")
            };
            let ba = vb
                .get((projection_size_ba, hidden_size), "ssm_beta_alpha.weight")?
                .to_dtype(dtype)?;
            let ba = Tensor::cat(
                &[
                    local(ba.narrow(0, 0, n)?, 1)?,
                    local(ba.narrow(0, n, n)?, 1)?,
                ],
                0,
            )?;
            #[cfg(feature = "cuda")]
            if world == 1
                && dtype == DType::BF16
                && (hidden_size, k, v, num_k_heads_global, n, head_v_dim)
                    == (2048, 2048, 4096, 16, 32, 128)
                && ba.device().is_cuda()
                && attention_rs::cuda_utils::sm_version(ba.device().as_cuda_device()?).unwrap_or(0)
                    >= 80
            {
                if let either::Either::Right(weights) = &vb.0 {
                    if weights.tensor_dtype("attn_qkv_gate.weight")
                        == Some(candle_core::quantized::GgmlDType::Q8_0)
                    {
                        let w = weights
                            .get((projection_size_qkvz, hidden_size), "attn_qkv_gate.weight")?;
                        return Ok(GdnProjection::Q8QkvzBa {
                            qkvz: gdn::Q8Qkvz::new(&w)?,
                            ba,
                        });
                    }
                }
            }
            let qkvz = vb
                .get((projection_size_qkvz, hidden_size), "attn_qkv_gate.weight")?
                .to_dtype(dtype)?;
            let qkvz = Tensor::cat(
                &[
                    qkvz.narrow(0, rank * (k / world), k / world)?,
                    qkvz.narrow(0, k + rank * (k / world), k / world)?,
                    local(qkvz.narrow(0, 2 * k, v)?, head_v_dim)?,
                    local(qkvz.narrow(0, 2 * k + v, v)?, head_v_dim)?,
                ],
                0,
            )?;
            return Ok(GdnProjection::PackedQkvzBa {
                in_proj_qkvz: MergedParallelColumnLinear::from_packed_local(
                    qkvz,
                    None,
                    vec![k / world, k / world, v / world, v / world],
                    &None,
                )?,
                in_proj_ba: MergedParallelColumnLinear::from_packed_local(
                    ba,
                    None,
                    vec![n / world, n / world],
                    &None,
                )?,
            });
        }

        let vb_qkvz = vb.pp("in_proj_qkvz");
        let (qc_qkvz, q_qkvz) =
            Self::resolve_quant_for_weight(&vb_qkvz, &quantization_config, &quant);
        let fused_qkvz = TensorParallelColumnLinear::load_with_hints(
            hidden_size,
            projection_size_qkvz,
            false,
            vb_qkvz,
            comm.clone(),
            &qc_qkvz,
            &q_qkvz,
            dtype,
        );

        let vb_ba = vb.pp("in_proj_ba");
        let (qc_ba, q_ba) = Self::resolve_quant_for_weight(&vb_ba, &quantization_config, &quant);
        let fused_ba = TensorParallelColumnLinear::load_with_hints(
            hidden_size,
            projection_size_ba,
            false,
            vb_ba,
            comm.clone(),
            &qc_ba,
            &q_ba,
            dtype,
        );

        match (fused_qkvz, fused_ba) {
            (Ok(in_proj_qkvz), Ok(in_proj_ba)) => {
                return Ok(GdnProjection::FusedQkvzBa {
                    in_proj_qkvz,
                    in_proj_ba,
                });
            }
            (qkvz, ba) => {
                if let Err(err) = qkvz {
                    load_errors.push(format!("in_proj_qkvz: {err}"));
                }
                if let Err(err) = ba {
                    load_errors.push(format!("in_proj_ba: {err}"));
                }
            }
        };

        // Qwen3.5 format: split qkv, z, b, a
        let split_z = if vb.is_qvar_builder() && num_k_heads_global != num_v_heads_global {
            load_restored_gguf_column_linear(
                vb,
                hidden_size,
                value_dim_global,
                projection_key_map["in_proj_z"],
                comm.clone(),
                DType::F32,
                |w| {
                    undo_tiled_v_heads_first_dim(
                        &w,
                        num_k_heads_global,
                        num_v_heads_global,
                        head_v_dim,
                    )
                },
            )
        } else {
            let vb_z = vb.pp(projection_key_map["in_proj_z"]);
            let (qc_z, q_z) = Self::resolve_quant_for_weight(&vb_z, &quantization_config, &quant);
            TensorParallelColumnLinear::load_with_hints(
                hidden_size,
                value_dim_global,
                false,
                vb_z,
                comm.clone(),
                &qc_z,
                &q_z,
                dtype,
            )
        };

        let split_b = if vb.is_qvar_builder() && num_k_heads_global != num_v_heads_global {
            load_restored_gguf_column_linear(
                vb,
                hidden_size,
                num_v_heads_global,
                projection_key_map["in_proj_b"],
                comm.clone(),
                DType::F32,
                |w| undo_tiled_v_heads_first_dim(&w, num_k_heads_global, num_v_heads_global, 1),
            )
        } else {
            let vb_b = vb.pp(projection_key_map["in_proj_b"]);
            let (qc_b, q_b) = Self::resolve_quant_for_weight(&vb_b, &quantization_config, &quant);
            TensorParallelColumnLinear::load_with_hints(
                hidden_size,
                num_v_heads_global,
                false,
                vb_b,
                comm.clone(),
                &qc_b,
                &q_b,
                dtype,
            )
        };
        let split_a = if vb.is_qvar_builder() && num_k_heads_global != num_v_heads_global {
            load_restored_gguf_column_linear(
                vb,
                hidden_size,
                num_v_heads_global,
                projection_key_map["in_proj_a"],
                comm.clone(),
                DType::F32,
                |w| undo_tiled_v_heads_first_dim(&w, num_k_heads_global, num_v_heads_global, 1),
            )
        } else {
            let vb_a = vb.pp(projection_key_map["in_proj_a"]);
            let (qc_a, q_a) = Self::resolve_quant_for_weight(&vb_a, &quantization_config, &quant);
            TensorParallelColumnLinear::load_with_hints(
                hidden_size,
                num_v_heads_global,
                false,
                vb_a,
                comm.clone(),
                &qc_a,
                &q_a,
                dtype,
            )
        };

        match (split_z, split_b, split_a) {
            (Ok(in_proj_z), Ok(in_proj_b), Ok(in_proj_a)) => {
                if comm.world_size() > 1 {
                    // TP-safe path for packed in_proj_qkv [q|k|v]:
                    // shard each semantic chunk independently (q, k, v), not as one contiguous block.
                    let split_qkv_merged = if vb.is_qvar_builder()
                        && num_k_heads_global != num_v_heads_global
                    {
                        load_restored_gguf_merged_qkv_linear(
                            vb,
                            hidden_size,
                            key_dim_global,
                            value_dim_global,
                            num_k_heads_global,
                            num_v_heads_global,
                            head_v_dim,
                            projection_key_map["in_proj_qkv"],
                            comm.clone(),
                            DType::F32,
                        )
                    } else {
                        let vb_qkv = vb.pp(projection_key_map["in_proj_qkv"]);
                        let (qc_qkv, q_qkv) =
                            Self::resolve_quant_for_weight(&vb_qkv, &quantization_config, &quant);
                        MergedParallelColumnLinear::load_merged_chunks(
                            hidden_size,
                            key_dim_global * 2 + value_dim_global,
                            0,
                            vec![key_dim_global, key_dim_global, value_dim_global],
                            None,
                            vb_qkv,
                            comm.clone(),
                            &qc_qkv,
                            &q_qkv,
                            dtype,
                        )
                    };

                    match split_qkv_merged {
                        Ok(in_proj_qkv) => {
                            return Ok(GdnProjection::SplitQkvZaMerged {
                                in_proj_qkv,
                                in_proj_z,
                                in_proj_b,
                                in_proj_a,
                            });
                        }
                        Err(err) => {
                            if is_quantized && !vb.is_qvar_builder() {
                                candle_core::bail!(
                                "Unable to load TP-safe quantized Qwen3.5 split in_proj_qkv: {}",
                                err
                            );
                            }
                        }
                    }
                }

                // Single GPU (or non-FP8 fallback): use legacy split loader.
                let split_qkv_legacy =
                    if vb.is_qvar_builder() && num_k_heads_global != num_v_heads_global {
                        load_restored_gguf_column_linear(
                            vb,
                            hidden_size,
                            key_dim_global * 2 + value_dim_global,
                            projection_key_map["in_proj_qkv"],
                            comm.clone(),
                            DType::F32,
                            |w| {
                                restore_qwen35_qkv_weight(
                                    &w,
                                    key_dim_global,
                                    num_k_heads_global,
                                    num_v_heads_global,
                                    head_v_dim,
                                )
                            },
                        )
                    } else {
                        let vb_qkv = vb.pp(projection_key_map["in_proj_qkv"]);
                        let (qc_qkv, q_qkv) =
                            Self::resolve_quant_for_weight(&vb_qkv, &quantization_config, &quant);
                        TensorParallelColumnLinear::load_with_hints(
                            hidden_size,
                            key_dim_global * 2 + value_dim_global,
                            false,
                            vb_qkv,
                            comm.clone(),
                            &qc_qkv,
                            &q_qkv,
                            dtype,
                        )
                    };

                if let Ok(in_proj_qkv) = split_qkv_legacy {
                    if vb.is_qvar_builder() {
                        match Self::pack_gguf_qwen35_projection(
                            in_proj_qkv,
                            in_proj_z,
                            in_proj_b,
                            in_proj_a,
                            key_dim_global,
                            value_dim_global,
                            num_v_heads_global,
                            DType::F32,
                        ) {
                            Ok(packed) => return Ok(packed),
                            Err((in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)) => {
                                return Ok(GdnProjection::SplitQkvZaLegacy {
                                    in_proj_qkv,
                                    in_proj_z,
                                    in_proj_b,
                                    in_proj_a,
                                });
                            }
                        }
                    }
                    return Ok(GdnProjection::SplitQkvZaLegacy {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_b,
                        in_proj_a,
                    });
                } else if let Err(err) = split_qkv_legacy {
                    load_errors.push(format!("in_proj_qkv: {err}"));
                }
            }
            (z, b, a) => {
                if let Err(err) = z {
                    load_errors.push(format!("in_proj_z: {err}"));
                }
                if let Err(err) = b {
                    load_errors.push(format!("in_proj_b: {err}"));
                }
                if let Err(err) = a {
                    load_errors.push(format!("in_proj_a: {err}"));
                }
            }
        }

        candle_core::bail!(
            "Unable to load Qwen3.5/Qwen3Next linear attention projection weights: {}",
            load_errors.join("; ")
        )
    }

    fn fix_qwen3next_projection_order(
        &self,
        mixed_qkvz: &Tensor,
        mixed_ba: &Tensor,
    ) -> Result<ProjectedGdnInputs> {
        let seq_len = mixed_qkvz.dim(0)?;
        let qkvz_group_dim =
            self.head_k_dim + self.head_k_dim + self.kv_group_size * self.head_v_dim * 2;
        let ba_group_dim = 2 * self.kv_group_size;

        let mixed_qkvz = mixed_qkvz.reshape((seq_len, self.num_k_heads, qkvz_group_dim))?;
        let mixed_ba = mixed_ba.reshape((seq_len, self.num_k_heads, ba_group_dim))?;

        let mut offset = 0usize;
        let query = mixed_qkvz.narrow(2, offset, self.head_k_dim)?;
        offset += self.head_k_dim;
        let key = mixed_qkvz.narrow(2, offset, self.head_k_dim)?;
        offset += self.head_k_dim;
        let value = mixed_qkvz.narrow(2, offset, self.kv_group_size * self.head_v_dim)?;
        offset += self.kv_group_size * self.head_v_dim;
        let z = mixed_qkvz.narrow(2, offset, self.kv_group_size * self.head_v_dim)?;

        let b = mixed_ba.narrow(2, 0, self.kv_group_size)?;
        let a = mixed_ba.narrow(2, self.kv_group_size, self.kv_group_size)?;

        let query = query.reshape((seq_len, self.key_dim))?;
        let key = key.reshape((seq_len, self.key_dim))?;
        let value = value.reshape((seq_len, self.value_dim))?;
        let qkv = Tensor::cat(&[&query, &key, &value], 1)?;
        Ok(ProjectedGdnInputs {
            qkv,
            z: z.reshape((seq_len, self.value_dim))?,
            b: b.reshape((seq_len, self.num_v_heads))?,
            a: a.reshape((seq_len, self.num_v_heads))?,
        })
    }

    fn gdn_gating(&self, a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
        let (a_expanded, b_expanded) = (a.unsqueeze(0)?, b.unsqueeze(0)?);
        let (g, beta) =
            gdn::fused_gdn_gating(&self.a_log, &a_expanded, &b_expanded, &self.dt_bias)?;
        Ok((g.squeeze(0)?, beta.squeeze(0)?))
    }

    fn finish_gdn_output(
        &self,
        output: Tensor,
        z: &Tensor,
        original_dtype: DType,
    ) -> Result<Tensor> {
        let token_count = output.dim(0)?;
        let output = output.reshape((token_count, self.value_dim))?;
        let gated_output = if self.gate_sigmoid {
            gdn::gated_rmsnorm_sigmoid_mul(
                &output,
                z,
                &self.gdn_norm_weight,
                self.gdn_norm_bias.as_ref(),
                self.rms_norm_eps,
                self.head_v_dim,
            )?
        } else {
            gdn::gated_rmsnorm_silu_mul(
                &output,
                z,
                &self.gdn_norm_weight,
                self.gdn_norm_bias.as_ref(),
                self.rms_norm_eps,
                self.head_v_dim,
            )?
        };
        let out = self.out_proj.forward_with_lora(
            &gated_output.to_dtype(self.model_dtype)?,
            self.lora.map(|sites| sites[4]),
        )?;
        if out.dtype() != original_dtype {
            out.to_dtype(original_dtype)
        } else {
            Ok(out)
        }
    }

    fn forward_decode_packed(
        &self,
        qkv: Tensor,
        z: Tensor,
        b: Tensor,
        a: Tensor,
        mamba_cache: &mut MambaCache,
        seq_slots: &Tensor,
        original_dtype: DType,
    ) -> Result<Tensor> {
        let token_count = qkv.dim(0)?;
        let d_conv = self.key_dim * 2 + self.value_dim;
        let conv_out = gdn::causal_conv1d_update_slots(
            &qkv,
            &self.conv_weight,
            self.conv_bias.as_ref(),
            mamba_cache.conv_state_mut(self.gdn_layer_idx),
            seq_slots,
            true,
        )?;

        let q = gdn::l2_norm_range(
            &conv_out,
            0,
            self.num_k_heads,
            d_conv,
            self.head_k_dim,
            1e-6,
        )?;
        let k = gdn::l2_norm_range(
            &conv_out,
            self.key_dim,
            self.num_k_heads,
            d_conv,
            self.head_k_dim,
            1e-6,
        )?;

        let (q, k) = match (q, k) {
            (Some(q), Some(k)) => (q, k),
            _ => {
                let q = conv_out
                    .narrow(1, 0, self.key_dim)?
                    .contiguous()?
                    .reshape((token_count, self.num_k_heads, self.head_k_dim))?;
                let k = conv_out
                    .narrow(1, self.key_dim, self.key_dim)?
                    .contiguous()?
                    .reshape((token_count, self.num_k_heads, self.head_k_dim))?;
                let v = conv_out
                    .narrow(1, self.key_dim * 2, self.value_dim)?
                    .contiguous()?
                    .reshape((token_count, self.num_v_heads, self.head_v_dim))?;
                let q = gdn::l2_norm_last_dim(&q, 1e-6)?;
                let k = gdn::l2_norm_last_dim(&k, 1e-6)?;
                let (g, beta) = self.gdn_gating(&a, &b)?;
                let global_state = mamba_cache.recurrent_state_mut(self.gdn_layer_idx);
                let output = gdn::gated_delta_rule_decode_slots_gqa(
                    &q,
                    &k,
                    &v,
                    &g,
                    &beta,
                    global_state,
                    seq_slots,
                    self.scale as f32,
                )?;
                return self.finish_gdn_output(output, &z, original_dtype);
            }
        };

        let (g, beta) = self.gdn_gating(&a, &b)?;
        let global_state = mamba_cache.recurrent_state_mut(self.gdn_layer_idx);
        let output = match gdn::gated_delta_rule_decode_slots_gqa_strided_v(
            &q,
            &k,
            &conv_out,
            self.key_dim * 2,
            d_conv,
            &g,
            &beta,
            global_state,
            seq_slots,
            self.scale as f32,
        )? {
            Some(out) => out,
            None => {
                let v = conv_out
                    .narrow(1, self.key_dim * 2, self.value_dim)?
                    .contiguous()?
                    .reshape((token_count, self.num_v_heads, self.head_v_dim))?;
                gdn::gated_delta_rule_decode_slots_gqa(
                    &q,
                    &k,
                    &v,
                    &g,
                    &beta,
                    global_state,
                    seq_slots,
                    self.scale as f32,
                )?
            }
        };
        self.finish_gdn_output(output, &z, original_dtype)
    }

    fn project_inputs(&self, xs: &Tensor) -> Result<ProjectedGdnInputs> {
        // Cast to model_dtype for projection input: unquantized (BF16 Linear), FP8, and
        // NVFP4 all accept BF16/F16. GGUF (QLinear) handles input dtype internally.
        let xs = &if xs.dtype() != self.model_dtype {
            xs.to_dtype(self.model_dtype)?
        } else {
            xs.clone()
        };
        match &self.projection {
            #[cfg(feature = "cuda")]
            GdnProjection::Q8QkvzBa { qkvz, ba } => {
                let qkvz = qkvz.forward(xs)?;
                let ba = xs.matmul(&ba.t()?)?;
                if let Some([qkv, z, b, a]) = gdn::try_unpack_projected(&qkvz, &ba, 8192, 4096, 32)?
                {
                    return Ok(ProjectedGdnInputs { qkv, z, b, a });
                }
                Ok(ProjectedGdnInputs {
                    qkv: qkvz.narrow(1, 0, 8192)?.contiguous()?,
                    z: qkvz.narrow(1, 8192, 4096)?.contiguous()?,
                    b: ba.narrow(1, 0, 32)?.contiguous()?,
                    a: ba.narrow(1, 32, 32)?.contiguous()?,
                })
            }
            GdnProjection::FusedQkvzBa {
                in_proj_qkvz,
                in_proj_ba,
            } => {
                let mixed_qkvz = in_proj_qkvz.forward(xs)?;
                let mixed_ba = in_proj_ba.forward(xs)?;
                self.fix_qwen3next_projection_order(&mixed_qkvz, &mixed_ba)
            }
            GdnProjection::SplitQkvZaLegacy {
                in_proj_qkv,
                in_proj_z,
                in_proj_b,
                in_proj_a,
            } => {
                let proj_qkv = in_proj_qkv.forward(xs)?;
                let z = in_proj_z.forward(xs)?;
                let b = in_proj_b.forward(xs)?;
                let a = in_proj_a.forward(xs)?;
                Ok(ProjectedGdnInputs {
                    qkv: proj_qkv,
                    z,
                    b,
                    a,
                })
            }
            GdnProjection::SplitQkvZaMerged {
                in_proj_qkv,
                in_proj_z,
                in_proj_b,
                in_proj_a,
            } => {
                let qkv = in_proj_qkv.forward(xs)?;
                if qkv.len() != 3 {
                    candle_core::bail!(
                        "Expected 3 chunks from merged in_proj_qkv, got {}",
                        qkv.len()
                    );
                }
                let packed_qkv = Tensor::cat(&[&qkv[0], &qkv[1], &qkv[2]], 1)?;
                let z = in_proj_z.forward(xs)?;
                let b = in_proj_b.forward(xs)?;
                let a = in_proj_a.forward(xs)?;
                Ok(ProjectedGdnInputs {
                    qkv: packed_qkv,
                    z,
                    b,
                    a,
                })
            }
            GdnProjection::PackedQkvzBa {
                in_proj_qkvz,
                in_proj_ba,
            } => {
                // Both packed constructors lay out Q, K, V, Z in that order.
                // Keep the convolution input together instead of splitting three
                // tensors and immediately concatenating them again.
                let (qkvz, splits) = in_proj_qkvz
                    .forward_packed(xs)?
                    .ok_or_else(|| candle_core::Error::msg("Expected a packed QKVZ projection"))?;
                let [q, k, v, z] = splits.as_slice() else {
                    candle_core::bail!("Expected four QKVZ projection widths")
                };
                let qkv = q + k + v;
                let ba = if let Some((packed, widths)) = in_proj_ba.forward_packed(xs)? {
                    let [b_width, a_width] = widths.as_slice() else {
                        candle_core::bail!("Expected two BA projections")
                    };
                    #[cfg(feature = "cuda")]
                    if b_width == a_width {
                        if let Some([qkv, z, b, a]) =
                            gdn::try_unpack_projected(&qkvz, &packed, qkv, *z, *b_width)?
                        {
                            return Ok(ProjectedGdnInputs { qkv, z, b, a });
                        }
                    }
                    vec![
                        packed.narrow(1, 0, *b_width)?.contiguous()?,
                        packed.narrow(1, *b_width, *a_width)?.contiguous()?,
                    ]
                } else {
                    in_proj_ba.forward(xs)?
                };
                if ba.len() != 2 {
                    candle_core::bail!("Expected two BA projections")
                }
                Ok(ProjectedGdnInputs {
                    qkv: qkvz.narrow(1, 0, qkv)?.contiguous()?,
                    z: qkvz.narrow(1, qkv, *z)?.contiguous()?,
                    b: ba[0].clone(),
                    a: ba[1].clone(),
                })
            }
        }
    }

    pub fn new(
        vb: VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        gdn_layer_idx: usize,
        dtype: DType,
    ) -> Result<Self> {
        let hidden_size = config.hidden_size;
        let hybrid = resolve_qwen3_hybrid_config(config);
        let world_size = comm.world_size();
        let rank = comm.rank();

        let num_v_heads_global = hybrid.num_v_heads;
        let num_k_heads_global = hybrid.num_k_heads;
        if num_v_heads_global % num_k_heads_global != 0 {
            candle_core::bail!(
                "linear_num_value_heads ({}) must be divisible by linear_num_key_heads ({})",
                num_v_heads_global,
                num_k_heads_global
            );
        }
        if num_v_heads_global % world_size != 0 || num_k_heads_global % world_size != 0 {
            candle_core::bail!(
                "linear attention heads must be divisible by tensor parallel world_size (num_v_heads={}, num_k_heads={}, world_size={})",
                num_v_heads_global,
                num_k_heads_global,
                world_size
            );
        }

        let is_quantized = config.quantization_config.is_some();
        let packed_gguf = vb.is_qvar_builder() && vb.has_key("attn_qkv_gate.weight");
        let gdn_dtype = if (vb.is_qvar_builder() && !packed_gguf) || config.is_f16_mode {
            DType::F32
        } else {
            dtype
        };

        let num_v_heads = num_v_heads_global / world_size;
        let num_k_heads = num_k_heads_global / world_size;
        let head_k_dim = hybrid.key_head_dim;
        let head_v_dim = hybrid.value_head_dim;
        let key_dim_global = num_k_heads_global * head_k_dim;
        let value_dim_global = num_v_heads_global * head_v_dim;
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let kv_group_size = num_v_heads / num_k_heads;
        let conv_kernel_size = hybrid.conv_kernel_size;
        let conv_dim_global = key_dim_global * 2 + value_dim_global;

        // Learned GDN parameters
        let sd = shard(0, comm.rank(), comm.world_size());
        let gdn_pairs = [
            ("A_log", "ssm_a"),
            ("dt_bias", "ssm_dt.bias"),
            ("conv1d.weight", "ssm_conv1d.weight"),
            ("conv1d.bias", "ssm_conv1d.bias"),
            ("out_proj", "ssm_out"),
            ("norm.weight", "ssm_norm.weight"),
            ("norm.bias", "ssm_norm.bias"),
        ];
        let gdn_key_map = collect_key_map(vb.is_qvar_builder(), gdn_pairs);
        let a_log_loaded =
            vb.get_with_hints_dtype((num_v_heads_global,), gdn_key_map["A_log"], sd, DType::F32)?;
        let mut a_log = if vb.is_qvar_builder() {
            restore_qwen35_a_log_from_gguf(&a_log_loaded)?
        } else {
            a_log_loaded
        };
        let mut dt_bias = vb.get_with_hints_dtype(
            (num_v_heads_global,),
            gdn_key_map["dt_bias"],
            sd,
            DType::F32,
        )?;
        if vb.is_qvar_builder() && num_k_heads_global != num_v_heads_global {
            a_log =
                undo_tiled_v_heads_first_dim(&a_log, num_k_heads_global, num_v_heads_global, 1)?;
            dt_bias =
                undo_tiled_v_heads_first_dim(&dt_bias, num_k_heads_global, num_v_heads_global, 1)?;
        }
        if vb.is_qvar_builder() {
            a_log = tensor_parallel_chunk(&a_log, 0, rank, world_size, gdn_key_map["A_log"])?;
            dt_bias = tensor_parallel_chunk(&dt_bias, 0, rank, world_size, gdn_key_map["dt_bias"])?;
        }

        let projection = Self::load_projection(
            &vb,
            hidden_size,
            num_k_heads_global,
            key_dim_global,
            value_dim_global,
            num_v_heads_global,
            head_v_dim,
            comm.clone(),
            config,
            dtype,
            is_quantized,
        )?;

        // Conv1D weights are stored global; slice rank-local q/k/v channel blocks.
        let conv_weight = if vb.is_qvar_builder() {
            vb.get_with_hints_dtype(
                (conv_dim_global, conv_kernel_size),
                gdn_key_map["conv1d.weight"],
                Default::default(),
                DType::F32,
            )?
            .unsqueeze(1)?
        } else {
            let w = vb.get(
                (conv_dim_global, 1, conv_kernel_size),
                gdn_key_map["conv1d.weight"],
            );
            match w {
                Ok(t) => t,
                Err(_) => {
                    // MLX stores conv1d weight as (out, kernel, 1) instead of (out, 1, kernel)
                    vb.get(
                        (conv_dim_global, conv_kernel_size, 1),
                        gdn_key_map["conv1d.weight"],
                    )?
                    .permute((0, 2, 1))?
                }
            }
        };
        let q_start = rank * key_dim;
        let k_start = key_dim_global + rank * key_dim;
        let q_w = conv_weight.narrow(0, q_start, key_dim)?;
        let k_w = conv_weight.narrow(0, k_start, key_dim)?;
        let mut v_w = conv_weight.narrow(0, key_dim_global * 2, value_dim_global)?;
        if vb.is_qvar_builder() && num_k_heads_global != num_v_heads_global {
            v_w = undo_tiled_v_heads_first_dim(
                &v_w,
                num_k_heads_global,
                num_v_heads_global,
                head_v_dim,
            )?;
        }
        v_w = tensor_parallel_chunk(&v_w, 0, rank, world_size, "linear_attn.conv1d.weight[v]")?;
        let conv_weight = Tensor::cat(&[&q_w, &k_w, &v_w], 0)?.to_dtype(gdn_dtype)?;

        let conv_bias = vb.get((conv_dim_global,), gdn_key_map["conv1d.bias"]).ok();
        let conv_bias = if let Some(cb) = conv_bias {
            let q_b = cb.narrow(0, q_start, key_dim)?;
            let k_b = cb.narrow(0, k_start, key_dim)?;
            let mut v_b = cb.narrow(0, key_dim_global * 2, value_dim_global)?;
            if vb.is_qvar_builder() && num_k_heads_global != num_v_heads_global {
                v_b = undo_tiled_v_heads_first_dim(
                    &v_b,
                    num_k_heads_global,
                    num_v_heads_global,
                    head_v_dim,
                )?;
            }
            v_b = tensor_parallel_chunk(&v_b, 0, rank, world_size, "linear_attn.conv1d.bias[v]")?;
            Some(Tensor::cat(&[&q_b, &k_b, &v_b], 0)?.to_dtype(gdn_dtype)?)
        } else {
            None
        };

        // Output projection
        let out_proj = if packed_gguf {
            let w = vb
                .get((hidden_size, value_dim_global), "ssm_out.weight")?
                .to_dtype(dtype)?;
            let w = undo_tiled_v_heads_last_dim(
                &w,
                num_k_heads_global,
                num_v_heads_global,
                head_v_dim,
            )?;
            let local = tensor_parallel_chunk(&w, 1, rank, world_size, "ssm_out.weight")?;
            let linear = crate::models::layers::linear::LinearX::new(local, None, &None)?;
            TensorParallelRowLinear::new(linear, comm.clone(), dtype)
        } else if vb.is_qvar_builder() && num_k_heads_global != num_v_heads_global {
            load_restored_gguf_row_linear(
                &vb,
                value_dim_global,
                hidden_size,
                gdn_key_map["out_proj"],
                comm.clone(),
                DType::F32,
                |w| {
                    undo_tiled_v_heads_last_dim(
                        &w,
                        num_k_heads_global,
                        num_v_heads_global,
                        head_v_dim,
                    )
                },
            )?
        } else {
            let vb_out = vb.pp(gdn_key_map["out_proj"]);
            let (qc_out, q_out) = if is_quantized {
                Self::resolve_quant_for_weight(&vb_out, &config.quantization_config, &config.quant)
            } else {
                (None, None)
            };
            TensorParallelRowLinear::load_with_hints(
                value_dim_global,
                hidden_size,
                vb_out,
                comm.clone(),
                &qc_out,
                &q_out,
                dtype,
            )?
        };

        // GDN output norm (gated RMSNorm): both Qwen3.5 and Qwen3Next use per-head params.
        let gdn_norm_weight = vb
            .get_with_hints_dtype(
                (head_v_dim,),
                gdn_key_map["norm.weight"],
                Shard::default(),
                DType::F32,
            )
            .map_err(|err| {
                candle_core::Error::Msg(format!(
                    "Unable to load linear_attn.norm.weight as per-head [{head_v_dim}]: {err}"
                ))
            })?;
        let gdn_norm_bias = vb
            .get_with_hints_dtype(
                (head_v_dim,),
                gdn_key_map["norm.bias"],
                Shard::default(),
                DType::F32,
            )
            .ok();
        let scale = 1.0f64 / (head_k_dim as f64).sqrt();
        let d_conv = key_dim * 2 + value_dim;
        let (conv_mtp_state, recurrent_mtp_state) = if config.mtp_enabled {
            // Must cover packed batch verify: batch_size * (num_speculative + 1).
            // Default 16 matches historical single-seq verify_len<=16; runner sets
            // mtp_max_verify_tokens from max_num_parallel_reqs before model build.
            let max_verify_tokens = config.mtp_max_verify_tokens.max(16);
            (
                Some(Tensor::zeros(
                    (max_verify_tokens, d_conv, conv_kernel_size - 1),
                    gdn_dtype,
                    &vb.device(),
                )?),
                Some(Tensor::zeros(
                    (max_verify_tokens, num_v_heads, head_k_dim, head_v_dim),
                    DType::F32,
                    &vb.device(),
                )?),
            )
        } else {
            (None, None)
        };
        use crate::core::lora::Site;
        let path = vb.module_path();
        let hidden = config.hidden_size;
        let lora = (|| {
            Some([
                Site::packed(
                    path,
                    "in_proj_qkv",
                    hidden,
                    &[key_dim_global, key_dim_global, value_dim_global],
                    sd,
                )?,
                Site::new(path, "in_proj_z", hidden, value_dim_global, sd)?,
                Site::new(path, "in_proj_b", hidden, num_v_heads_global, sd)?,
                Site::new(path, "in_proj_a", hidden, num_v_heads_global, sd)?,
                Site::new(
                    path,
                    "out_proj",
                    value_dim_global,
                    hidden,
                    shard(1, rank, world_size),
                )?,
            ])
        })();
        Ok(Self {
            lora,
            #[cfg(feature = "cuda")]
            qwen4_verify: config.mtp_enabled
                && config
                    .architectures
                    .as_ref()
                    .is_some_and(|a| a.iter().any(|name| crate::utils::is_qwen4_arch_name(name))),
            projection,
            out_proj,
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            gdn_norm_weight,
            gdn_norm_bias,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            key_dim,
            value_dim,
            kv_group_size,
            gdn_layer_idx,
            rms_norm_eps: config.rms_norm_eps,
            scale,
            gdn_dtype,
            model_dtype: if vb.is_qvar_builder() && !packed_gguf {
                DType::F32
            } else {
                dtype
            },
            gate_sigmoid: config
                .output_gate_type
                .as_deref()
                .is_some_and(|a| a.eq_ignore_ascii_case("sigmoid")),
            conv_mtp_state,
            recurrent_mtp_state,
        })
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        mamba_cache: &mut MambaCache,
        input_metadata: &InputMetadata,
        seq_slots: &Tensor,
    ) -> Result<Tensor> {
        let slot_count = seq_slots.dim(0)?;
        if slot_count == 0 {
            candle_core::bail!("Linear attention requires non-empty sequence slots");
        }
        let original_dtype = xs.dtype();

        let (token_count, _hidden) = xs.dims2()?;
        let is_prefill = input_metadata.is_prefill;
        // Every projection layout returns QKV packed in the same order, so
        // both prefill and decode can share the packed convolution input.
        let ProjectedGdnInputs { qkv, z, b, a } = self.project_inputs(xs)?;
        let (qkv, z, b, a) = if let Some([qkv_site, z_site, b_site, a_site, _]) = self.lora {
            (
                qkv_site.apply(xs, qkv)?,
                z_site.apply(xs, z)?,
                b_site.apply(xs, b)?,
                a_site.apply(xs, a)?,
            )
        } else {
            (qkv, z, b, a)
        };
        let (qkv, z, b, a) = if qkv.dtype() != self.gdn_dtype {
            (
                qkv.to_dtype(self.gdn_dtype)?,
                z.to_dtype(self.gdn_dtype)?,
                b.to_dtype(self.gdn_dtype)?,
                a.to_dtype(self.gdn_dtype)?,
            )
        } else {
            (qkv, z, b, a)
        };
        if !is_prefill && !input_metadata.is_mtp_verify {
            return self.forward_decode_packed(
                qkv,
                z,
                b,
                a,
                mamba_cache,
                seq_slots,
                original_dtype,
            );
        }
        let mixed_qkv = qkv;

        #[cfg(feature = "cuda")]
        let fast_verify =
            self.qwen4_verify && input_metadata.is_mtp_verify && is_prefill && slot_count == 1;
        #[cfg(feature = "metal")]
        let fast_verify = input_metadata.is_mtp_verify && is_prefill && slot_count == 1;
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let fast_conv = if fast_verify && self.conv_bias.is_none() {
            let snapshots = self
                .conv_mtp_state
                .as_ref()
                .ok_or_else(|| candle_core::Error::msg("Missing convolution snapshots"))?
                .narrow(0, 0, token_count)?;
            gdn::verify::conv(
                &mixed_qkv,
                &self.conv_weight,
                mamba_cache.conv_state_mut(self.gdn_layer_idx),
                seq_slots,
                &snapshots,
            )?
        } else {
            None
        };
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        let fast_conv = None;
        let (kv_conv, prefill_conv_state) = if let Some(out) = fast_conv {
            (out, None)
        } else if is_prefill {
            let mut conv_state = mamba_cache.get_batch_conv_state(self.gdn_layer_idx, seq_slots)?;
            let cu_seqlens = input_metadata
                .cu_seqlens_q
                .as_ref()
                .expect("cu_seqlens_q must be present in prefill!");

            let conv_snapshots = if input_metadata.is_mtp_verify {
                Some(
                    self.conv_mtp_state
                        .as_ref()
                        .ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "Missing MTP conv snapshot buffer for GDN layer {}",
                                self.gdn_layer_idx
                            ))
                        })?
                        .narrow(0, 0, token_count)?,
                )
            } else {
                None
            };
            let out = gdn::causal_conv1d_fwd(
                &mixed_qkv,
                &self.conv_weight,
                self.conv_bias.as_ref(),
                &mut conv_state,
                conv_snapshots.as_ref(),
                Some(cu_seqlens),
                true,
            )?;
            (out, Some(conv_state))
        } else {
            if token_count != slot_count {
                candle_core::bail!(
                    "Linear attention decode mismatch: {} tokens vs {} sequence slots",
                    token_count,
                    slot_count
                );
            }
            let out = gdn::causal_conv1d_update_slots(
                &mixed_qkv,
                &self.conv_weight,
                self.conv_bias.as_ref(),
                mamba_cache.conv_state_mut(self.gdn_layer_idx),
                seq_slots,
                true,
            )?;
            (out, None)
        };
        if let Some(conv_state) = prefill_conv_state {
            mamba_cache.set_batch_conv_state(self.gdn_layer_idx, seq_slots, &conv_state)?;
        }

        let (g, beta) = self.gdn_gating(&a, &b)?;
        #[cfg(feature = "cuda")]
        let normalized = if self.head_k_dim == 128 && self.head_v_dim == 128 {
            gdn::try_split_norm(&kv_conv, self.num_k_heads, self.num_v_heads)?
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let normalized = None;
        let (q, k, v) = if let Some(qkv) = normalized {
            qkv
        } else {
            // Split convolved output back into q', k', v'
            let q_conv = kv_conv.narrow(1, 0, self.key_dim)?;
            let k_conv = kv_conv.narrow(1, self.key_dim, self.key_dim)?;
            let v_conv = kv_conv.narrow(1, self.key_dim * 2, self.value_dim)?;

            let q = q_conv.reshape((token_count, self.num_k_heads, self.head_k_dim))?;
            let k = k_conv.reshape((token_count, self.num_k_heads, self.head_k_dim))?;
            let v = v_conv.reshape((token_count, self.num_v_heads, self.head_v_dim))?;
            let q = gdn::l2_norm_last_dim(&q, 1e-6)?;
            let k = gdn::l2_norm_last_dim(&k, 1e-6)?;
            (q, k, v)
        };

        let output = if is_prefill {
            let cu_seqlens = input_metadata
                .cu_seqlens_q
                .as_ref()
                .expect("cu_seqlens_q must be present in prefill!");

            let global_state = mamba_cache.recurrent_state_mut(self.gdn_layer_idx);
            let recurrent_snapshots = if input_metadata.is_mtp_verify {
                Some(
                    self.recurrent_mtp_state
                        .as_ref()
                        .ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "Missing MTP recurrent snapshot buffer for GDN layer {}",
                                self.gdn_layer_idx
                            ))
                        })?
                        .narrow(0, 0, token_count)?,
                )
            } else {
                None
            };

            if self.num_k_heads != self.num_v_heads {
                // FlashInfer's chunked GDN prefill is SM90-only by project
                // limitation. Check the device up front so other archs do not
                // pay for the exp(g) allocation before falling back.
                let sm90_device = match xs.device() {
                    candle_core::Device::Cuda(dev) => {
                        attention_rs::cuda_utils::sm_version(dev) == Some(90)
                    }
                    _ => false,
                };
                let flashinfer_result = if !input_metadata.is_mtp_verify
                    && sm90_device
                    && crate::utils::env::sm90_lower_precision_gdn_prefill()
                {
                    #[cfg(all(feature = "cuda", feature = "flashinfer"))]
                    {
                        let g_exp = g.exp()?;
                        gdn::gated_delta_rule_prefill_flashinfer_gqa(
                            &q,
                            &k,
                            &v,
                            &g_exp,
                            &beta,
                            global_state,
                            seq_slots,
                            &cu_seqlens,
                            self.scale as f32,
                        )?
                    }
                    #[cfg(not(all(feature = "cuda", feature = "flashinfer")))]
                    {
                        None
                    }
                } else {
                    None
                };
                #[cfg(feature = "cuda")]
                let fast_delta = if fast_verify {
                    gdn::verify::delta(
                        &q,
                        &k,
                        &v,
                        &g,
                        &beta,
                        global_state,
                        seq_slots,
                        self.scale as f32,
                        recurrent_snapshots.as_ref().ok_or_else(|| {
                            candle_core::Error::msg("Missing Qwen4 recurrent snapshots")
                        })?,
                    )?
                } else {
                    None
                };
                #[cfg(not(feature = "cuda"))]
                let fast_delta = None;
                #[cfg(feature = "cuda")]
                let fast_delta = if self.qwen4_verify
                    && !input_metadata.is_mtp_verify
                    && sm90_device
                    && slot_count == 1
                    && flashinfer_result.is_none()
                    && crate::utils::env::compensated_gdn_prefill()
                {
                    gdn::try_chunked_prefill(
                        &q,
                        &k,
                        &v,
                        &g,
                        &beta,
                        global_state,
                        seq_slots,
                        self.scale as f32,
                    )?
                } else {
                    fast_delta
                };
                if let Some(out) = fast_delta.or(flashinfer_result) {
                    out
                } else {
                    gdn::gated_delta_rule_recurrence_varlen_gqa(
                        &q,
                        &k,
                        &v,
                        &g,
                        &beta,
                        global_state,
                        seq_slots,
                        &cu_seqlens,
                        self.scale as f32,
                        recurrent_snapshots.as_ref(),
                    )?
                }
            } else {
                let q_scaled = (&q * self.scale)?;
                gdn::gated_delta_rule_recurrence_varlen(
                    &q_scaled,
                    &k,
                    &v,
                    &g,
                    &beta,
                    global_state,
                    seq_slots,
                    &cu_seqlens,
                    recurrent_snapshots.as_ref(),
                )?
            }
        } else {
            let batch = slot_count;
            let v_b = v.reshape((batch, self.num_v_heads, self.head_v_dim))?;
            let g_b = g.reshape((batch, self.num_v_heads))?;
            let beta_b = beta.reshape((batch, self.num_v_heads))?;
            let global_state = mamba_cache.recurrent_state_mut(self.gdn_layer_idx);
            let q_b = q.reshape((batch, self.num_k_heads, self.head_k_dim))?;
            let k_b = k.reshape((batch, self.num_k_heads, self.head_k_dim))?;
            gdn::gated_delta_rule_decode_slots_gqa(
                &q_b,
                &k_b,
                &v_b,
                &g_b,
                &beta_b,
                global_state,
                seq_slots,
                self.scale as f32,
            )?
        };

        self.finish_gdn_output(output, &z, original_dtype)
    }

    /// Roll back this layer's GDN state to the position after `keep_tokens` tokens
    /// were processed during MTP verification. Indexes into the per-token snapshot
    /// buffers written by the prefill kernels and restores the slot state.
    ///
    /// `snapshot_offset` is the starting row in the packed snapshot buffer for this
    /// sequence (0 for single-seq verify; `seq_idx * verify_len` for batch verify).
    pub fn rollback_mtp_verify(
        &self,
        mamba_cache: &mut MambaCache,
        seq_slots: &Tensor,
        keep_tokens: usize,
    ) -> Result<()> {
        self.rollback_mtp_verify_at(mamba_cache, seq_slots, keep_tokens, 0)
    }

    pub fn rollback_mtp_verify_at(
        &self,
        mamba_cache: &mut MambaCache,
        seq_slots: &Tensor,
        keep_tokens: usize,
        snapshot_offset: usize,
    ) -> Result<()> {
        if keep_tokens == 0 {
            return Ok(());
        }
        let idx = snapshot_offset
            .checked_add(keep_tokens - 1)
            .ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "MTP rollback index overflow for GDN layer {}",
                    self.gdn_layer_idx
                ))
            })?;

        let conv_mtp_state = self.conv_mtp_state.as_ref().ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "Missing MTP conv snapshot buffer for GDN layer {} rollback",
                self.gdn_layer_idx
            ))
        })?;
        if idx >= conv_mtp_state.dim(0)? {
            candle_core::bail!(
                "MTP conv snapshot index {} out of range (buffer len {}, offset {}, keep {})",
                idx,
                conv_mtp_state.dim(0)?,
                snapshot_offset,
                keep_tokens
            );
        }
        let conv_snapshot = conv_mtp_state.narrow(0, idx, 1)?;
        let conv_state_dtype = mamba_cache.conv_state(self.gdn_layer_idx).dtype();
        let conv_snapshot = if conv_snapshot.dtype() != conv_state_dtype {
            conv_snapshot.to_dtype(conv_state_dtype)?
        } else {
            conv_snapshot
        };
        mamba_cache.set_batch_conv_state(self.gdn_layer_idx, seq_slots, &conv_snapshot)?;

        let recurrent_mtp_state = self.recurrent_mtp_state.as_ref().ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "Missing MTP recurrent snapshot buffer for GDN layer {} rollback",
                self.gdn_layer_idx
            ))
        })?;
        if idx >= recurrent_mtp_state.dim(0)? {
            candle_core::bail!(
                "MTP recurrent snapshot index {} out of range (buffer len {}, offset {}, keep {})",
                idx,
                recurrent_mtp_state.dim(0)?,
                snapshot_offset,
                keep_tokens
            );
        }
        let rec_snapshot = recurrent_mtp_state.narrow(0, idx, 1)?;
        mamba_cache.set_batch_recurrent_state(self.gdn_layer_idx, seq_slots, &rec_snapshot)?;

        Ok(())
    }
}
