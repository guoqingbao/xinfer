//! Model-side binding for the Metal SwiGLU graph. Like CUDA, capture runs
//! during runner warmup only. An uncaptured shape always uses eager execution.
use super::distributed::{MergedParallelColumnLinear, TensorParallelRowLinear};
use super::linear::LinearX;
use attention_rs::metal_mlp::{Projection, SwiGluGraph};
use candle_core::{DType, Tensor};
use parking_lot::{Mutex, MutexGuard};
use std::{cell::Cell, sync::OnceLock};

thread_local! {
    static CAPTURING: Cell<bool> = const { Cell::new(false) };
    static CAPTURED: Cell<usize> = const { Cell::new(0) };
}

pub(crate) struct CaptureScope(bool);

impl CaptureScope {
    pub(crate) fn enter() -> Self {
        let enabled = std::env::var("XINFER_METAL_GRAPH").as_deref() != Ok("0");
        CAPTURED.set(0);
        Self(CAPTURING.replace(enabled))
    }

    pub(crate) fn captured() -> usize {
        CAPTURED.get()
    }
}

impl Drop for CaptureScope {
    fn drop(&mut self) {
        CAPTURING.set(self.0);
    }
}

struct Captured {
    shape: (usize, usize),
    dtype: DType,
    graph: Mutex<SwiGluGraph>,
}

#[derive(Default)]
pub(super) struct MlpGraph(OnceLock<Option<Captured>>);

fn projection(linear: &LinearX) -> Option<Projection<'_>> {
    match linear {
        LinearX::QLinear(l) if l.bias.is_none() && l.wna16.is_none() => {
            Some(Projection::Gguf(l.qtensor()?))
        }
        LinearX::Linear(l) if l.bias().is_none() => Some(Projection::Dense(l.weight())),
        _ => None,
    }
}

impl MlpGraph {
    pub(super) fn get(
        &self,
        xs: &Tensor,
        gate: &MergedParallelColumnLinear,
        down: &TensorParallelRowLinear,
    ) -> Option<MutexGuard<'_, SwiGluGraph>> {
        // Captured projections contain only the base weights. Skip both
        // capture and replay when even one row selects an adapter.
        if crate::core::lora::active() {
            return None;
        }
        let shape = xs.dims2().ok()?;
        if !matches!(shape.0, 1..=8) || !xs.is_contiguous() || !xs.device().is_metal() {
            return None;
        }
        let entry = if CAPTURING.get() {
            self.0.get_or_init(|| {
                let (gate, width) = gate.graph_projection()?;
                let down = down.graph_projection()?;
                let graph =
                    match SwiGluGraph::capture(xs, projection(gate)?, projection(down)?, width) {
                        Ok(graph) => graph?,
                        Err(err) => {
                            static WARN: std::sync::Once = std::sync::Once::new();
                            WARN.call_once(|| {
                                crate::log_warn!(
                                    "Metal graph capture failed, running eagerly: {err}"
                                )
                            });
                            return None;
                        }
                    };
                CAPTURED.set(CAPTURED.get() + 1);
                Some(Captured {
                    shape,
                    dtype: xs.dtype(),
                    graph: Mutex::new(graph),
                })
            })
        } else {
            self.0.get()?
        };
        let entry = entry.as_ref()?;
        (entry.shape == shape && entry.dtype == xs.dtype()).then(|| entry.graph.lock())
    }
}

#[test]
fn capture_only_during_warmup_and_replay_only_matching_shapes() -> candle_core::Result<()> {
    use super::distributed::Comm;
    use super::linear::{Linear, QLinear};
    use candle_core::{
        metal_backend::graph::MetalGraph,
        quantized::{GgmlDType, QTensor},
        Device, Result,
    };
    use std::rc::Rc;
    let dev = Device::new_metal(0)?;
    if !MetalGraph::supported(dev.as_metal_device()?)
        || std::env::var("XINFER_METAL_GRAPH").as_deref() == Ok("0")
    {
        return Ok(());
    }
    let _guard = candle_core::InferenceMode::enter();
    let random = |n, k| Tensor::randn(0f32, 0.1, (n, k), &Device::Cpu)?.to_device(&dev);
    for (rows, quant) in [(1, true), (8, true), (8, false)] {
        let graphs = MlpGraph::default();
        let dtype = if quant { DType::F32 } else { DType::BF16 };
        let projection = |n, k, ty| -> Result<LinearX> {
            let w = random(n, k)?;
            Ok(if quant {
                LinearX::QLinear(QLinear::from_qparts_x(
                    QTensor::quantize(&w, ty)?,
                    None,
                    dtype,
                )?)
            } else {
                LinearX::Linear(Linear::new(w.to_dtype(dtype)?, None))
            })
        };
        let gate = MergedParallelColumnLinear::from_packed_local_qlinear(
            projection(1536, 512, GgmlDType::Q3K)?,
            None,
            vec![768, 768],
        )?;
        let down = TensorParallelRowLinear::new(
            projection(512, 768, GgmlDType::Q6K)?,
            Rc::new(Comm::default()),
            dtype,
        );
        let x = random(rows, 512)?.to_dtype(dtype)?;
        assert!(graphs.get(&x, &gate, &down).is_none());
        {
            let _capture = CaptureScope::enter();
            assert!(graphs.get(&x, &gate, &down).is_some());
            assert!(graphs.get(&x, &gate, &down).is_some());
            assert_eq!(CaptureScope::captured(), 1);
        }
        assert!(graphs.get(&x, &gate, &down).is_some());
        if !quant {
            let _mixed = crate::core::lora_tests::mixed_batch(&dev)?;
            assert!(graphs.get(&x, &gate, &down).is_none());
            let _capture = CaptureScope::enter();
            assert!(MlpGraph::default().get(&x, &gate, &down).is_none());
            assert_eq!(CaptureScope::captured(), 0);
        }
        assert!(graphs.get(&x, &gate, &down).is_some());
        assert!(graphs
            .get(&random(3, 512)?.to_dtype(dtype)?, &gate, &down)
            .is_none());
        assert!(MlpGraph::default().get(&x, &gate, &down).is_none());
    }
    // This test only captures, so no output readback flushes the final cast.
    dev.synchronize()
}
