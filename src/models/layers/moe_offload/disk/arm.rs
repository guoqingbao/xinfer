//! Decode directly from packed rows instead of uploading a large FFN for one vector.
use super::*;
use attention_rs::metal_kernels::arm_gguf;
use candle_core::DType;

impl Layer {
    fn arm_eligible(&self) -> bool {
        // Synchronizing with Metal for a small layer can cost more than the
        // upload. Require at least two full staging buffers of packed weights.
        self.count == 1
            && self.bytes() >= 2 * STAGING
            && self.parts.iter().all(|p| arm_gguf::supports(p.dtype))
    }
}

pub(super) fn workers(layers: &HashMap<String, Arc<Layer>>) -> usize {
    let n = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    let eligible = layers.values().filter(|l| l.arm_eligible()).count();
    if eligible == 0 || n < 4 {
        return 0;
    }
    crate::log_info!("Metal GGUF disk cache: {eligible} dense layers eligible for single-token Arm decode with {n} workers");
    n
}

impl Part {
    fn project(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let stride = self.bytes / rows;
        let chunk = (2 * MIB / stride).max(1);
        let mut out = vec![0.; rows];
        out.par_chunks_mut(chunk).enumerate().try_for_each(|(i, dst)| {
            let off = i * chunk * stride;
            let len = stride * dst.len();
            if let Some(map) = &self.mapping {
                let start = self.start + off;
                return arm_gguf::gemv(self.dtype, &map[start..start + len], x, dst);
            }
            // One reusable read buffer per reader thread, released with the pool.
            thread_local! {
                static BUFFER: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            BUFFER.with_borrow_mut(|buf| {
                if buf.len() < len {
                    buf.resize(len, 0);
                }
                self.read(off, &mut buf[..len])?;
                arm_gguf::gemv(self.dtype, &buf[..len], x, dst)
            })
        })?;
        Ok(out)
    }
}

impl Dense {
    pub(crate) fn try_decode(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        let l = &self.layer;
        if !self.reader.arm_decode
            || xs.dims() != [1, l.hidden]
            || !l.arm_eligible()
            || crate::models::layers::linear::linear_is_prefill()
        {
            return Ok(None);
        }
        let x = xs.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let out = self.reader.pool.install(|| -> Result<Vec<f32>> {
            let [gate, up, down] = &l.parts;
            let mut g = gate.project(&x, l.width)?;
            let u = up.project(&x, l.width)?;
            for (g, u) in g.iter_mut().zip(u) {
                *g = (*g / (1. + (-*g).exp())) * u;
            }
            down.project(&g, l.hidden)
        })?;
        self.reader.traffic.lock().record(l.bytes() as u64, 0, 1);
        Ok(Some(
            Tensor::from_vec(out, (1, l.hidden), xs.device())?.to_dtype(xs.dtype())?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::layers::linear::set_linear_is_prefill;

    #[test]
    fn streamed_arm_decode_only_for_large_supported_single_token_layers() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let n = 8448;
        let dtype = GgmlDType::IQ2_S;
        let bytes = n * n / dtype.block_size() * dtype.type_size();
        // Sparse file with just one nonzero block. The first 256 weights
        // in row zero are exactly one, all other rows are zero.
        let path = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let file = Arc::new(
            File::options()
                .create_new(true)
                .read(true)
                .write(true)
                .open(&path)?,
        );
        std::fs::remove_file(path)?;
        file.set_len(bytes as u64 + 1)?;
        file.write_all_at(&[0, 0x3c], 1)?;
        let part = || Part {
            file: file.clone(),
            mapping: None,
            offset: 1,
            start: 0,
            stride: bytes,
            bytes,
            dtype,
        };
        let mut layer = Layer {
            parts: [part(), part(), part()],
            hidden: n,
            width: n,
            count: 1,
        };
        assert!(layer.arm_eligible());
        layer.parts[2].dtype = GgmlDType::Q4K;
        assert!(!layer.arm_eligible());
        layer.parts[2].dtype = dtype;
        layer.parts[2].bytes = 0;
        assert!(!layer.arm_eligible());
        layer.parts[2].bytes = bytes;
        let dummy = allocate(&dev, dtype, &[1, 256])?;
        let dense = Dense {
            layer: Arc::new(layer),
            reader: Arc::new(Reader {
                arm_decode: true,
                pool: rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .unwrap(),
                traffic: Default::default(),
            }),
            weights: [dummy.clone(), dummy.clone(), dummy],
        };
        let xs = Tensor::ones((1, n), DType::F32, &dev)?;
        {
            let _guard = set_linear_is_prefill(true);
            assert!(dense.try_decode(&xs)?.is_none());
        }
        assert!(dense
            .try_decode(&Tensor::ones((2, n), DType::F32, &dev)?)?
            .is_none());
        assert_eq!(dense.reader.traffic.lock().bytes, 0);
        let y = dense.try_decode(&xs)?.unwrap().to_vec2::<f32>()?;
        assert_eq!(y[0][0], 256. * 256.);
        assert!(y[0][1..].iter().all(|&v| v == 0.));
        assert_eq!(dense.reader.traffic.lock().bytes, 3 * bytes as u64);
        file.set_len(1)?;
        assert!(dense.try_decode(&xs).is_err());
        Ok(())
    }
}
