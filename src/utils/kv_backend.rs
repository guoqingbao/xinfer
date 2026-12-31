//! First-class KV cache backends: Flash (paged K/V), classical MLA, DeepSeek V4 hybrid.
//!
//! V4.1 reserves its pages alongside expert storage in attention.rs.
//! The engine schedules the physical page IDs for all three backends.

use candle_core::Tensor;

/// Which physical KV layout the engine allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheBackend {
    /// Standard paged `(K, V)` (FlashInfer / FlashAttention / Metal).
    Flash,
    /// Classical MLA `(ckv, kpe)` (DeepSeek V3 / GLM MoE DSA, etc.).
    Mla,
    /// DeepSeek V4 hybrid pages (SWA + compressed + residual + indexer).
    DeepSeekV4,
}

impl KvCacheBackend {
    pub fn is_mla(self) -> bool {
        matches!(self, Self::Mla)
    }

    pub fn is_deepseek_v4(self) -> bool {
        matches!(self, Self::DeepSeekV4)
    }

    pub fn is_flash(self) -> bool {
        matches!(self, Self::Flash)
    }
}

/// GPU-resident KV tensors owned by [`crate::core::runner::ModelRunner`].
///
/// V4.1 stores the layer count here and owns the backing memory in its decoder.
pub enum GpuKvCache {
    Flash(Vec<(Tensor, Tensor)>),
    Mla(Vec<(Tensor, Tensor)>),
    DeepSeekV4(usize),
}

impl GpuKvCache {
    pub fn backend(&self) -> KvCacheBackend {
        match self {
            Self::Flash(_) => KvCacheBackend::Flash,
            Self::Mla(_) => KvCacheBackend::Mla,
            Self::DeepSeekV4(_) => KvCacheBackend::DeepSeekV4,
        }
    }

    /// Layer `(K,V)` or `(ckv,kpe)` pairs — Flash / MLA only.
    pub fn as_pairs(&self) -> Option<&Vec<(Tensor, Tensor)>> {
        match self {
            Self::Flash(v) | Self::Mla(v) => Some(v),
            Self::DeepSeekV4(_) => None,
        }
    }

    pub fn as_pairs_mut(&mut self) -> Option<&mut Vec<(Tensor, Tensor)>> {
        match self {
            Self::Flash(v) | Self::Mla(v) => Some(v),
            Self::DeepSeekV4(_) => None,
        }
    }

    /// Number of attention layers represented (pairs len, or V4 layer count).
    pub fn num_layers(&self) -> usize {
        match self {
            Self::Flash(v) | Self::Mla(v) => v.len(),
            Self::DeepSeekV4(layers) => *layers,
        }
    }
}

/// CPU swap mirror for Flash / MLA. V4 CPU swap is deferred.
pub enum CpuKvCache {
    Flash(Vec<(Tensor, Tensor)>),
    Mla(Vec<(Tensor, Tensor)>),
    DeepSeekV4,
}

impl CpuKvCache {
    pub fn as_pairs(&self) -> Option<&Vec<(Tensor, Tensor)>> {
        match self {
            Self::Flash(v) | Self::Mla(v) => Some(v),
            Self::DeepSeekV4 => None,
        }
    }

    pub fn as_pairs_mut(&mut self) -> Option<&mut Vec<(Tensor, Tensor)>> {
        match self {
            Self::Flash(v) | Self::Mla(v) => Some(v),
            Self::DeepSeekV4 => None,
        }
    }
}
