//! Token lookup with shared storage for tied language-model heads.
use super::linear::{load_ln_fp8_with_hints, LinearX, LnMxfp4, LnNvfp4};
use crate::utils::config::QuantConfig;
use attention_rs::scaled_embedding::{Format, ScaledEmbedding};
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::var_builder::{Shard, ShardedVarBuilder};

pub enum TokenEmbedding {
    Dense(candle_nn::Embedding),
    // GGUF consumers expect FP32 activations. Keep native weights for a tied head.
    NativeGguf(candle_nn::Embedding),
    #[cfg(feature = "metal")]
    MappedGguf {
        data: memmap2::Mmap,
        width: usize,
        storage: DType,
        device: Device,
        dense: once_cell::sync::OnceCell<Tensor>,
    },
    Scaled {
        rows: Box<ScaledEmbedding>,
        head: Box<LinearX>,
        dense: once_cell::sync::OnceCell<Tensor>,
    },
    Packed {
        table: std::sync::Arc<candle_core::quantized::QTensor>,
        dense: once_cell::sync::OnceCell<Tensor>,
    },
}

impl TokenEmbedding {
    pub(super) fn scaled(
        vb: &ShardedVarBuilder,
        vocab: usize,
        width: usize,
        dtype: DType,
        cfg: Option<&QuantConfig>,
    ) -> Result<Option<Self>> {
        // Quantization is per tensor. FP8/FP4 models often keep this table dense.
        let shard = Shard::default();
        let head = if vb.contains_tensor("scales")
            && vb.contains_tensor("weight")
            && cfg.is_none_or(|q| q.is_mlx_nvfp4)
        {
            LinearX::LnNvfp4(LnNvfp4::load_mlx(width, vocab, vb.clone(), shard, false)?)
        } else if let Some(q) = cfg {
            if vb.contains_tensor("weight_packed")
                || vb.contains_tensor("blocks")
                || vb.contains_tensor("weight_scale_2")
                || vb.contains_tensor("weight_global_scale")
            {
                match q.quant_method.as_str() {
                    "nvfp4" => {
                        LinearX::LnNvfp4(LnNvfp4::load(width, vocab, vb.clone(), shard, false)?)
                    }
                    "mxfp4" => {
                        LinearX::LnMxfp4(LnMxfp4::load(width, vocab, vb.clone(), shard, false)?)
                    }
                    _ => return Ok(None),
                }
            } else if matches!(q.quant_method.as_str(), "fp8" | "nvfp4")
                && ["weight_scale_inv", "weight_scale", "scale"]
                    .iter()
                    .any(|name| vb.contains_tensor(name))
            {
                LinearX::LnFp8(load_ln_fp8_with_hints(
                    width,
                    vocab,
                    vb.clone(),
                    shard,
                    q,
                    false,
                )?)
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        };
        let rows = match &head {
            LinearX::LnNvfp4(w) => ScaledEmbedding::new(
                &w.blocks,
                &w.scales,
                Format::Nvfp4 {
                    global: w.global_scale,
                },
                dtype,
            )?,
            LinearX::LnMxfp4(w) => {
                ScaledEmbedding::new(&w.blocks, &w.scales, Format::Mxfp4, dtype)?
            }
            LinearX::LnFp8(w) => ScaledEmbedding::new(
                &w.weight,
                &w.weight_scale,
                Format::Fp8 {
                    block: w
                        .weight_block_size
                        .as_slice()
                        .try_into()
                        .map_err(candle_core::Error::wrap)?,
                    ue8m0: w.ue8m0,
                },
                dtype,
            )?,
            _ => unreachable!(),
        };
        Ok(Some(Self::Scaled {
            rows: Box::new(rows),
            head: Box::new(head),
            dense: Default::default(),
        }))
    }

    pub fn device(&self) -> Device {
        match self {
            #[cfg(feature = "metal")]
            Self::MappedGguf { device, .. } => device.clone(),
            Self::Scaled { rows, .. } => rows.device().clone(),
            Self::Dense(emb) | Self::NativeGguf(emb) => emb.embeddings().device().clone(),
            Self::Packed { table, .. } => table.device(),
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            #[cfg(feature = "metal")]
            Self::MappedGguf { .. } => DType::F32,
            Self::Scaled { rows, .. } => rows.dtype(),
            Self::Dense(emb) => emb.embeddings().dtype(),
            Self::Packed { .. } | Self::NativeGguf(_) => DType::F32,
        }
    }

    pub(super) fn tied_linear(&self, dtype: DType) -> Result<LinearX> {
        match self {
            Self::Dense(emb) | Self::NativeGguf(emb) => {
                LinearX::new(emb.embeddings().clone(), None, &None)
            }
            #[cfg(feature = "metal")]
            Self::MappedGguf { .. } => LinearX::new(self.dense_weight()?.clone(), None, &None),
            Self::Scaled { head, .. } => Ok((**head).clone()),
            Self::Packed { table, .. } => Ok(LinearX::QLinear(super::linear::QLinear {
                inner: Some(candle_core::quantized::QMatMul::from_arc(table.clone())?),
                bias: None,
                wna16: None,
                dtype,
            })),
        }
    }

    // Padding prevents the usual checkpoint shard load. Decode only this
    // rank's rows, bounding the temporary FP32 workspace for scaled tables.
    pub(super) fn padded_head_shard(
        &self,
        start: usize,
        len: usize,
        vocab: usize,
        width: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let device = self.device();
        let weight = Tensor::zeros((len, width), dtype, &device)?;
        let end = vocab.min(start + len);
        const CHUNK: usize = 1024;
        for row in (start..end).step_by(CHUNK) {
            let ids = Tensor::arange(row as u32, end.min(row + CHUNK) as u32, &device)?;
            let rows = self.forward(&ids)?.to_dtype(dtype)?.contiguous()?;
            weight.slice_set(&rows, 0, row - start)?;
        }
        Ok(weight)
    }

    pub fn dense_weight(&self) -> Result<&Tensor> {
        match self {
            Self::Dense(emb) | Self::NativeGguf(emb) => Ok(emb.embeddings()),
            #[cfg(feature = "metal")]
            Self::MappedGguf {
                data,
                width,
                storage,
                device,
                dense,
            } => dense.get_or_try_init(|| {
                Tensor::from_raw_buffer(
                    data,
                    *storage,
                    &[data.len() / storage.size_in_bytes() / width, *width],
                    device,
                )
            }),
            // Only materialize the full table for callers explicitly requesting
            // the legacy embed_weight() accessor. Drafting uses forward().
            Self::Scaled { rows, dense, .. } => dense.get_or_try_init(|| {
                let ids = Tensor::arange(0u32, rows.rows() as u32, rows.device())?;
                rows.forward(&ids)
            }),
            Self::Packed { table, dense } => {
                dense.get_or_try_init(|| table.dequantize(&table.device()))
            }
        }
    }
}

impl Module for TokenEmbedding {
    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            #[cfg(feature = "metal")]
            Self::MappedGguf {
                data,
                width,
                storage,
                device,
                ..
            } => {
                use rayon::prelude::*;
                let indices = ids.flatten_all()?.to_dtype(DType::U32)?.to_vec1::<u32>()?;
                let stride = width * storage.size_in_bytes();
                let mut selected = vec![0; indices.len() * stride];
                selected.par_chunks_mut(stride).zip(&indices).try_for_each(
                    |(row, &id)| -> Result<()> {
                        if id as usize >= data.len() / stride {
                            candle_core::bail!("embedding id {id} outside GGUF table")
                        }
                        let start = id as usize * stride;
                        row.copy_from_slice(&data[start..start + stride]);
                        Ok(())
                    },
                )?;
                let mut dims = ids.dims().to_vec();
                dims.push(*width);
                Tensor::from_raw_buffer(&selected, *storage, &dims, device)?.to_dtype(DType::F32)
            }
            Self::Scaled { rows, .. } => rows.forward(ids),
            Self::Dense(emb) => emb.forward(ids),
            Self::NativeGguf(emb) => emb.forward(ids)?.to_dtype(DType::F32),
            Self::Packed { table, .. } => attention_rs::gguf_embedding::get_rows(table, ids),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::layers::{others::embedding, VarBuilderX};
    use candle_core::quantized::{GgmlDType, QTensor};

    #[test]
    fn packed_token_lookup_matches_dense_gguf() -> Result<()> {
        #[cfg(feature = "metal")]
        let device = Device::new_metal(0)?;
        #[cfg(feature = "cuda")]
        let device = Device::new_cuda(0)?;
        let width = 2560;
        let values = (0..width * 7)
            .map(|i| ((i * 37 % 997) as f32 - 490.) / 777.)
            .collect::<Vec<_>>();
        let source = Tensor::from_vec(values, (7, width), &Device::Cpu)?;
        let table = QTensor::quantize(&source, GgmlDType::Q6K)?;
        let path = std::env::temp_dir().join(format!("{}.gguf", uuid::Uuid::new_v4()));
        candle_core::quantized::gguf_file::write(
            &mut std::fs::File::create(&path)?,
            &[],
            &[("token_embd.weight", &table)],
        )?;
        let root = VarBuilderX::from_gguf_file(&path, &device)?;
        let vb = root.pp("token_embd");
        let (packed, _) = embedding(Some(7), width, vb.clone(), DType::BF16)?;
        vb.0.as_ref().right().unwrap().clear_cache();
        let head = packed.tied_linear(DType::BF16)?;
        let LinearX::QLinear(ref q) = head else {
            panic!("expected packed head")
        };
        let tied = q.qtensor().unwrap();
        drop(vb);
        drop(root);
        std::fs::remove_file(path)?;
        let TokenEmbedding::Packed {
            table,
            dense: cache,
        } = &packed
        else {
            panic!("expected packed embedding")
        };
        assert!(std::sync::Arc::ptr_eq(table, tied));
        let dense = candle_nn::Embedding::new(table.dequantize(&device)?, width);
        let tokens = Tensor::new(&[1u32, 6, 0, 2, 6, 5, 3], &device)?;
        for ids in [
            tokens.narrow(0, 1, 1)?,
            tokens.narrow(0, 1, 4)?.to_dtype(DType::I64)?,
            tokens.narrow(0, 1, 6)?.reshape((2, 3))?,
            tokens.narrow(0, 1, 6)?.reshape((2, 3))?.t()?,
        ] {
            let expected = dense.forward(&ids)?;
            let actual = packed.forward(&ids)?;
            assert_eq!(actual.dims(), expected.dims());
            assert_eq!(
                actual.flatten_all()?.to_vec1::<f32>()?,
                expected.flatten_all()?.to_vec1::<f32>()?
            );
        }
        let shard = packed.padded_head_shard(4, 4, 7, width, DType::F32)?;
        assert_eq!(
            shard.narrow(0, 0, 3)?.to_vec2::<f32>()?,
            dense.embeddings().narrow(0, 4, 3)?.to_vec2::<f32>()?
        );
        assert_eq!(shard.get(3)?.to_vec1::<f32>()?, vec![0.; width]);
        assert!(cache.get().is_none());
        Ok(())
    }
    #[test]
    fn safetensors_select_embedding_by_tensor_layout() -> Result<()> {
        use crate::models::layers::others::token_embedding;
        use candle_nn::var_builder::ShardedSafeTensors;
        #[cfg(feature = "metal")]
        let dev = Device::new_metal(0)?;
        #[cfg(feature = "cuda")]
        let dev = Device::new_cuda(0)?;
        let ids = Tensor::new(&[2u32, 0, 2], &dev)?;
        let cpu = &Device::Cpu;
        for kind in ["dense", "nvfp4", "mxfp4", "fp8"] {
            let mut tensors = std::collections::HashMap::new();
            let mut cfg: QuantConfig =
                serde_json::from_value(serde_json::json!({"quant_method":kind})).unwrap();
            match kind {
                "dense" => {
                    // A quantized model can retain a half-precision vocabulary.
                    cfg.quant_method = "fp8".into();
                    tensors.insert("weight", Tensor::ones((3, 128), DType::BF16, cpu)?);
                }
                "nvfp4" => {
                    cfg.is_mlx_nvfp4 = true;
                    tensors.insert(
                        "weight",
                        Tensor::from_vec(vec![0x22222222u32; 48], (3, 16), cpu)?,
                    );
                    tensors.insert("scales", Tensor::from_vec(vec![56u8; 24], (3, 8), cpu)?);
                }
                "mxfp4" => {
                    tensors.insert("blocks", Tensor::from_vec(vec![0x22u8; 192], (3, 64), cpu)?);
                    tensors.insert("scales", Tensor::from_vec(vec![127u8; 12], (3, 4), cpu)?);
                }
                _ => {
                    tensors.insert(
                        "weight",
                        Tensor::from_raw_buffer(&[56u8; 384], DType::F8E4M3, &[3, 128], cpu)?,
                    );
                    tensors.insert("weight_scale_inv", Tensor::ones((1, 1), DType::F32, cpu)?);
                }
            }
            let path = std::env::temp_dir().join(format!("{}.safetensors", uuid::Uuid::new_v4()));
            candle_core::safetensors::save(&tensors, &path)?;
            let vb = unsafe { ShardedSafeTensors::var_builder(&[&path], DType::BF16, &dev)? };
            let vb = VarBuilderX(either::Either::Left(vb), String::new(), None, None, None);
            let (emb, _) = token_embedding(Some(3), 128, vb, DType::BF16, &Some(cfg))?;
            std::fs::remove_file(path)?;
            let rows = emb.forward(&ids)?;
            assert_eq!(rows.dtype(), DType::BF16);
            assert_eq!(
                rows.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                vec![1f32; 384],
                "{kind}"
            );
            let shard = emb.padded_head_shard(2, 2, 3, 128, DType::BF16)?;
            assert_eq!(
                shard.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                vec![vec![1.; 128], vec![0.; 128]],
                "{kind}"
            );
            let head = emb.tied_linear(DType::BF16)?;
            match (&emb, head) {
                (TokenEmbedding::Dense(w), LinearX::Linear(h)) => {
                    assert_eq!(w.embeddings().id(), h.weight().id())
                }
                (TokenEmbedding::Scaled { dense, head, .. }, linear) => {
                    assert!(dense.get().is_none());
                    let storage = |l: &LinearX| match l {
                        LinearX::LnNvfp4(w) => w.blocks.id(),
                        LinearX::LnMxfp4(w) => w.blocks.id(),
                        LinearX::LnFp8(w) => w.weight.id(),
                        _ => panic!("expected scaled head"),
                    };
                    assert_eq!(storage(head), storage(&linear));
                }
                _ => panic!("unexpected storage for {kind}"),
            }
        }
        Ok(())
    }

    #[test]
    fn floating_gguf_preserves_storage_and_returns_f32() -> Result<()> {
        #[cfg(feature = "metal")]
        let dev = Device::new_metal(0)?;
        #[cfg(feature = "cuda")]
        let dev = Device::new_cuda(0)?;
        for (ggml, dtype) in [
            (GgmlDType::F16, DType::F16),
            (GgmlDType::BF16, DType::BF16),
            (GgmlDType::F32, DType::F32),
        ] {
            let path = std::env::temp_dir().join(format!("{}.gguf", uuid::Uuid::new_v4()));
            let data = Tensor::ones((4, 32), DType::F32, &Device::Cpu)?;
            let table = QTensor::quantize(&data, ggml)?;
            candle_core::quantized::gguf_file::write(
                &mut std::fs::File::create(&path)?,
                &[],
                &[("token_embd.weight", &table)],
            )?;
            let root = VarBuilderX::from_gguf_file(&path, &dev)?;
            let (emb, vocab) = embedding(None, 32, root.pp("token_embd"), DType::F32)?;
            drop(root);
            std::fs::remove_file(path)?;
            assert_eq!(vocab, 4);
            let w = emb.dense_weight()?;
            assert_eq!(w.dtype(), dtype);
            let head = emb.tied_linear(DType::F32)?;
            assert_eq!(w.id(), head.dense_weight()?.id());
            let rows = emb.forward(&Tensor::new(&[0u32, 2], &dev)?)?;
            assert_eq!(rows.flatten_all()?.to_vec1::<f32>()?, vec![1f32; 64]);
        }
        Ok(())
    }
}
