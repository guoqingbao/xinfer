//! CUDA dense GGUF offload. Retain the first whole MLPs that fit and stream
//! the rest from pinned RAM using the same ordering as expert staging.
use super::{cache::copy_htod, host_banks::HostBank, prefill::staging_quant};
use crate::utils::gguf_varbuilder::VarBuilder;
use candle_core::{quantized::QTensor, Device, Result};
use std::sync::{Arc, Mutex};

pub(crate) fn budget() -> Result<Option<Arc<Mutex<usize>>>> {
    let key = crate::utils::env::CUDA_FFN_CACHE_ENV;
    let Ok(value) = std::env::var(key) else {
        return Ok(None);
    };
    let Some(bytes) = value
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_mul(1 << 20))
    else {
        candle_core::bail!("{key} must be an integer MiB budget");
    };
    Ok(Some(Arc::new(Mutex::new(bytes))))
}

pub(crate) struct Dense {
    banks: [HostBank; 3],
    pub(crate) weights: [Arc<QTensor>; 3],
}

impl Dense {
    pub(crate) fn new(v: &VarBuilder, hidden: usize, width: usize) -> Result<Option<Self>> {
        let (Some(remaining), Device::Cuda(dev)) = (&v.ffn_remaining, v.device()) else {
            return Ok(None);
        };
        let names = ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];
        if !names.iter().all(|name| v.contains_key(name)) {
            return Ok(None);
        }
        let mut size = 0;
        for name in names {
            let ty = v.tensor_dtype(name).unwrap();
            size += hidden * width / ty.block_size() * ty.type_size();
        }
        // Layers are built in numeric order. A large layer may be skipped
        // while a smaller one later in the model can still fit.
        {
            let mut left = remaining.lock().unwrap();
            if size <= *left {
                *left -= size;
                return Ok(None);
            }
        }
        let cpu = v.with_device(&Device::Cpu);
        let projection = |i: usize, shape: [usize; 2]| -> Result<_> {
            let t = cpu.get(&shape[..], names[i])?;
            let host = HostBank::new(dev, &t.data()?, 1)?;
            let weight = staging_quant(dev, names[i], t.dtype(), &shape)?;
            Ok((host, weight))
        };
        let (gate, g) = projection(0, [width, hidden])?;
        let (up, u) = projection(1, [width, hidden])?;
        let (down, d) = projection(2, [hidden, width])?;
        Ok(Some(Self {
            banks: [gate, up, down],
            weights: [g, u, d],
        }))
    }

    pub(crate) fn load(&self, device: &Device) -> Result<()> {
        // The pinned sources outlive the CUDA graph. Copies and all three
        // matmuls use the same stream, so the next layer can reuse the buffers.
        let dev = device.as_cuda_device()?;
        for (bank, weight) in self.banks.iter().zip(&self.weights) {
            copy_htod(dev, weight.device_ptr()? as u64, bank.all())?;
        }
        Ok(())
    }
}

#[test]
fn streamed_dense_layers_reuse_buffers_and_match_resident_gguf() -> Result<()> {
    use candle_core::{
        quantized::{gguf_file, GgmlDType},
        DType, Tensor,
    };
    let Ok(dev) = Device::new_cuda(0) else {
        return Ok(());
    };
    let n = 256;
    let mut data = Vec::new();
    for i in 0..3 {
        for (role, dtype) in [
            ("gate", GgmlDType::Q8_0),
            ("up", GgmlDType::Q8_0),
            ("down", GgmlDType::Q4K),
        ] {
            let x = Tensor::randn(0f32, 1., (n, n), &Device::Cpu)?;
            data.push((
                format!("blk.{i}.ffn_{role}.weight"),
                QTensor::quantize(&x, dtype)?,
            ));
        }
    }
    let path = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
    gguf_file::write(
        &mut std::fs::File::create(&path)?,
        &[],
        &data
            .iter()
            .map(|(k, t)| (k.as_str(), t))
            .collect::<Vec<_>>(),
    )?;
    let mut v = VarBuilder::from_gguf(&path, &dev)?;
    std::fs::remove_file(path)?;
    let size = data[..3]
        .iter()
        .map(|(_, t)| t.storage_size_in_bytes())
        .sum();
    v.ffn_remaining = Some(Arc::new(Mutex::new(size)));
    assert!(Dense::new(&v.pp("blk.0"), n, n)?.is_none());
    let a = Dense::new(&v.pp("blk.1"), n, n)?.unwrap();
    let b = Dense::new(&v.pp("blk.2"), n, n)?.unwrap();
    assert!(Arc::ptr_eq(&a.weights[0], &b.weights[0]));
    for (layer, index) in [(&a, 3), (&b, 6), (&a, 3)] {
        layer.load(&dev)?;
        for (i, w) in layer.weights.iter().enumerate() {
            let expected = v.get_no_shape(&data[index + i].0)?.dequantize(&dev)?;
            assert_eq!(
                w.dequantize(&dev)?.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                expected.to_vec2::<f32>()?
            );
        }
    }
    Ok(())
}
