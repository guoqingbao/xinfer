// src/utils/kvcache_allocator.rs
//!
//! KVCache Allocation Module
//!
//! This module provides a centralized, robust entry point for determining
//! available GPU memory, calculating KVCache blocks, and allocating KV cache tensors.
//!
//! # Usage
//!
//! ```ignore
//! // After model loading, create allocator and plan allocation
//! let allocator = KVCacheAllocator::new(&econfig, &config, dtype);
//! let available_memory = allocator.get_available_memory(&device_ids)?;
//! let allocation = allocator.plan_allocation(available_memory)?;
//! // Allocate tensors
//! let (gpu_cache, cpu_cache) = allocator.init_kv_cache(&allocation, dtype, &device)?;
//! ```

use super::{
    gemma4_kv_cache_layout, gemma4_num_kv_caches, gemma4_per_layer_cache_config,
    qwen3_hybrid_layer_types, resolve_qwen3_hybrid_config,
};
use crate::utils::config::{Config, EngineConfig, KvCacheDtype};
use candle_core::{DType, Device, Result, Tensor};
use std::fmt;

// Metal's working-set recommendation does not account for other apps.
// In disk mode constrain KV growth by both limits and allow room for I/O,
// activations, and the OS even when the user raises the cache fraction.
#[cfg(feature = "metal")]
fn metal_available_bytes(system: u64, working_set: u64, disk_cache: bool) -> u64 {
    if disk_cache {
        working_set.min(system.saturating_sub(1 << 30))
    } else {
        working_set.max(system)
    }
}

#[cfg(all(test, feature = "metal"))]
#[test]
fn disk_cache_limits_kv_to_remaining_unified_memory() {
    let gib = 1 << 30;
    assert_eq!(metal_available_bytes(gib / 2, 8 * gib, true), 0);
    assert_eq!(metal_available_bytes(3 * gib, 8 * gib, true), 2 * gib);
    assert_eq!(metal_available_bytes(8 * gib, 2 * gib, true), 2 * gib);
    assert_eq!(metal_available_bytes(3 * gib, 8 * gib, false), 8 * gib);
}

/// Reserved memory constants - used for post-allocation warnings
const CUDA_RESERVED_BYTES: u64 = 512 * 1024 * 1024; // 512 MB recommended minimum remaining memory
/// Minimum activation reserve when model-aware computation yields a very small value.
const MIN_ACTIVATION_RESERVE_BYTES: u64 = 256 * 1024 * 1024; // 256 MB floor
const SIZE_IN_MB: f64 = (1024 * 1024) as f64;
const SIZE_IN_GB: f64 = 1024.0 * 1024.0 * 1024.0;
const DEFAULT_HYBRID_MAMBA_FRACTION: f64 = 0.20;
const MAX_HYBRID_MAMBA_FRACTION: f64 = 0.35;
/// CUDA graph capture is planned for every exact batch up to 32. Keep hybrid
/// GDN/Mamba state capacity aligned with that exact capture limit.
#[cfg(all(feature = "cuda", feature = "graph"))]
pub(crate) const HYBRID_MAMBA_GRAPH_CAPTURE_MAX_BATCH: usize = 32;

pub(crate) fn hybrid_mamba_graph_capture_max_batch(max_num_seqs: usize) -> usize {
    let max_num_seqs = max_num_seqs.max(1);
    #[cfg(all(feature = "cuda", feature = "graph"))]
    {
        max_num_seqs.min(HYBRID_MAMBA_GRAPH_CAPTURE_MAX_BATCH)
    }
    #[cfg(not(all(feature = "cuda", feature = "graph")))]
    {
        max_num_seqs
    }
}

/// Per-category GPU memory budget computed deterministically from model config.
#[derive(Debug, Clone)]
pub struct GpuMemoryBudget {
    /// FlashInfer float+int workspace (fixed, 0 if disabled)
    pub flashinfer_bytes: u64,
    /// CUTLASS workspace (fixed, 0 if disabled)
    pub cutlass_bytes: u64,
    /// MoE activation pool peak estimate
    pub moe_pool_bytes: u64,
    /// Per-layer Flash split-K workspace total
    pub flash_splitk_bytes: u64,
    /// Qwen4 QSA tile scratch and selection buffers for one prefill chunk
    pub qsa_workspace_bytes: u64,
    /// Transient activation overhead (largest forward-pass intermediate)
    pub transient_bytes: u64,
    /// MLA prefill tensors retained per token (query absorption and attention output)
    pub mla_attention_bytes_per_token: u64,
    /// Total workspace reserve (sum of above)
    pub total_bytes: u64,
}

impl GpuMemoryBudget {
    pub fn report(&self, min_available_before: u64) {
        let mut parts = Vec::new();
        if self.flashinfer_bytes > 0 {
            parts.push(format!(
                "FlashInfer {:.0}M",
                self.flashinfer_bytes as f64 / SIZE_IN_MB
            ));
        }
        if self.cutlass_bytes > 0 {
            parts.push(format!(
                "CUTLASS {:.0}M",
                self.cutlass_bytes as f64 / SIZE_IN_MB
            ));
        }
        if self.moe_pool_bytes > 0 {
            parts.push(format!(
                "MoE pool {:.0}M",
                self.moe_pool_bytes as f64 / SIZE_IN_MB
            ));
        }
        if self.flash_splitk_bytes > 0 {
            parts.push(format!(
                "SplitK {:.0}M",
                self.flash_splitk_bytes as f64 / SIZE_IN_MB
            ));
        }
        if self.qsa_workspace_bytes > 0 {
            parts.push(format!(
                "QSA {:.0}M",
                self.qsa_workspace_bytes as f64 / SIZE_IN_MB
            ));
        }
        parts.push(format!(
            "Transient {:.0}M",
            self.transient_bytes as f64 / SIZE_IN_MB
        ));
        if self.mla_attention_bytes_per_token > 0 {
            parts.push(format!(
                "MLA prefill {:.1}K/token",
                self.mla_attention_bytes_per_token as f64 / 1024.0
            ));
        }
        crate::log_warn!(
            "GPU Memory Budget: {:.2} GB available → {:.2} GB workspace reserve ({}) → {:.2} GB for caches",
            min_available_before as f64 / SIZE_IN_GB,
            self.total_bytes as f64 / SIZE_IN_GB,
            parts.join(" + "),
            (min_available_before.saturating_sub(self.total_bytes)) as f64 / SIZE_IN_GB
        );
    }
}

/// Represents the result of KVCache allocation planning
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct KVCacheAllocation {
    /// Number of GPU blocks for KVCache
    pub num_gpu_blocks: usize,
    /// Number of CPU blocks for KVCache swap
    pub num_cpu_blocks: usize,
    /// Maximum number of concurrent sequences
    pub max_num_seqs: usize,
    /// Maximum model context length
    pub max_model_len: usize,
    /// Total GPU memory allocated for KVCache in bytes
    pub kvcache_memory_bytes: usize,
    /// Per-step scheduler token budget (vLLM `max_num_batched_tokens`).
    pub max_num_batched_tokens: usize,
    /// Total KV-cache token capacity (`num_gpu_blocks * block_size`).
    pub max_kv_cache_tokens: usize,
}

/// Error types for KVCache allocation
#[derive(Debug, Clone)]
pub enum KVCacheError {
    /// Not enough GPU memory to allocate KVCache
    InsufficientGpuMemory {
        available_mb: f64,
        required_mb: f64,
        reserved_mb: f64,
    },
    /// Invalid configuration parameters
    InvalidConfiguration { message: String },
    /// Platform-specific error (e.g., CUDA/Metal not available)
    PlatformError { message: String },
}

impl fmt::Display for KVCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KVCacheError::InsufficientGpuMemory {
                available_mb,
                required_mb,
                reserved_mb,
            } => {
                write!(
                    f,
                    "Insufficient GPU memory for KVCache allocation.\n\
                     Available: {:.2} MB, Required: {:.2} MB, Reserved: {:.2} MB.\n\
                     Tips: Try reducing --max-model-len or --max-num-seqs, \
                     or free GPU resources.",
                    available_mb, required_mb, reserved_mb
                )
            }
            KVCacheError::InvalidConfiguration { message } => {
                write!(f, "Invalid KVCache configuration: {}", message)
            }
            KVCacheError::PlatformError { message } => {
                write!(f, "Platform error: {}", message)
            }
        }
    }
}

impl std::error::Error for KVCacheError {}

#[cfg(feature = "metal")]
const DESKTOP_KV_STEP: usize = 4096;

#[cfg(feature = "metal")]
#[derive(Debug, PartialEq, serde::Serialize)]
pub struct DesktopKVRange {
    dtype: String,
    auto_tokens: usize,
    context_tokens: usize,
    recommended_tokens: usize,
    max_tokens: usize,
    step_bytes: usize,
}

/// Main allocator struct for platform-aware KVCache memory planning
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct KVCacheAllocator {
    // Model parameters
    num_hidden_layers: usize,
    /// Number of layers that need KV cache (excludes GDN/Mamba layers)
    num_kv_layers: usize,
    neutrino2: bool,
    cuda_q8: bool,
    qsa_bytes_per_block: usize,
    qsa_fixed_bytes: u64,
    qsa_bytes_per_token: u64,
    num_kv_heads: usize,
    head_dim: usize,
    num_shards: usize,
    block_size: usize,
    // User constraints (None = auto-decide)
    user_max_model_len: Option<usize>,
    #[cfg(feature = "metal")]
    desktop_kv_tokens: Option<usize>,
    user_max_num_seqs: Option<usize>,
    config_model_len: usize,
    kv_fraction: f64,
    kvcache_dtype: crate::utils::config::KvCacheDtype,
    cpu_mem_fold: f32,
    dtype_size: usize,
    model_dtype_size: usize,
    hybrid_mamba_slot_bytes: Option<usize>,
    hybrid_num_gdn_layers: usize,
    is_mla: bool,
    mla_kv_lora_rank: usize,
    mla_qk_rope_head_dim: usize,
    /// First-class KV backend (Flash / Mla / DeepSeekV4).
    kv_backend: crate::utils::KvCacheBackend,
    /// Per-layer KV cache config: (num_kv_heads, head_dim) per KV layer.
    /// When set, overrides uniform num_kv_heads/head_dim for cache allocation.
    per_layer_cache_config: Option<Vec<(usize, usize)>>,
    // MoE config for workspace budget computation
    num_attention_heads: usize,
    hidden_size: usize,
    moe_intermediate_size: usize,
    moe_num_experts_per_tok: usize,
    is_moe: bool,
    prefill_chunk_size: usize,
    /// Whether FlashInfer GPU workspace is actually initialized at runtime.
    /// When false, do not reserve FlashInfer memory in the KV-cache budget.
    pub(crate) use_flashinfer_workspace: bool,
    cutlass: CutlassUsage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CutlassUsage {
    None,
    Linear,
    Fp4,
}

impl CutlassUsage {
    fn for_model(native: bool, method: Option<&str>) -> Self {
        if native || !cfg!(feature = "cutlass") {
            return Self::None;
        }
        match method {
            Some("fp8") => Self::Linear,
            Some("nvfp4" | "mxfp4") => Self::Fp4,
            _ => Self::None,
        }
    }
}

/// The runner, memory planner and Agent must agree on whether the FP8
/// FlashInfer path is present in this binary. The build-time software FP8
/// option cannot be inferred from the process environment or GPU name.
#[cfg(any(feature = "flashinfer", test))]
fn uses_flashinfer(config: &Config, world: usize, cache: KvCacheDtype, is_mla: bool) -> bool {
    let arch = config
        .architectures
        .as_ref()
        .and_then(|v| v.first())
        .map(String::as_str)
        .unwrap_or("");
    if cache == KvCacheDtype::Q8_0
        || cache.is_turboquant()
        || matches!(
            arch,
            "Gemma3ForConditionalGeneration"
                | "Gemma3ForCausalLM"
                | "Gemma4ForConditionalGeneration"
                | "Gemma4ForCausalLM"
                | "DeepseekV41ForCausalLM"
                | "deepseek_v41"
                | "deepseek41"
                | "HYV4FlashForCausalLM"
                | "HYV4FlashForConditionalGeneration"
                | "hy_v4_flash"
                | "Glm5NextForConditionalGeneration"
                | "GlmLoopForConditionalGeneration"
                | "Glm5DsaForCausalLM"
        )
    {
        return false;
    }
    let qo = config.num_attention_heads / world;
    let kv = (config.num_key_value_heads / world).max(1);
    let group = qo / kv;
    if !matches!(group, 1 | 2 | 3 | 4 | 5 | 6 | 8 | 16 | 32 | 64) {
        return false;
    }
    if cache.is_fp8_keys() {
        let compiled = attention_rs::has_flashinfer_fp8_e4m3();
        if is_mla {
            return compiled;
        }
        // Qwen4's dense FlashInfer shortcut requires matching activation and
        // cache dtypes. FP8 pages always use its native sparse QSA kernel.
        if crate::utils::is_qwen4_arch_name(arch) {
            return false;
        }
        let width = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads);
        return flashinfer_fp8_shape(compiled, group, width);
    }
    true
}

#[cfg(any(feature = "flashinfer", test))]
fn flashinfer_fp8_shape(compiled: bool, group: usize, width: usize) -> bool {
    compiled && matches!(width, 64 | 128 | 256) && !(group == 64 && width > 128)
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Fp8Cache {
    pub enabled: bool,
    ranks: Vec<Fp8Rank>,
}

#[derive(Clone, Debug, serde::Serialize)]
struct Fp8Rank {
    sm: usize,
    backend: &'static str,
    software: bool,
}

#[cfg(any(feature = "cuda", test))]
fn fp8_rank(
    sm: usize,
    shared: usize,
    widths: &[usize],
    flashinfer: bool,
    flashattn: bool,
) -> Option<Fp8Rank> {
    if sm < 80 || widths.is_empty() {
        return None;
    }
    // FlashAttention's FP8 path is SM90-only. With either optional backend
    // unavailable, attention.rs falls back to its own paged flash kernels.
    let standard = widths.iter().all(|d| matches!(d, 64 | 128 | 256));
    let backend = if flashinfer && standard {
        "FlashInfer"
    } else if flashattn && sm == 90 && standard {
        "FlashAttention"
    } else {
        // Native FP8 prefill has no 64-wide instantiation. The 512-wide
        // kernel needs 98.75 KiB of opt-in shared memory per thread block.
        if !widths
            .iter()
            .all(|&d| matches!(d, 128 | 256) || (d == 512 && shared >= 101120))
        {
            return None;
        }
        "Native"
    };
    // CUDA's E4M3 conversion intrinsics use a software path before SM89.
    Some(Fp8Rank {
        sm,
        backend,
        software: sm < 89 || (flashinfer && sm < 90),
    })
}

#[cfg(feature = "cuda")]
impl Fp8Cache {
    pub(crate) fn for_model(
        e: &EngineConfig,
        config: &Config,
        dtype: DType,
        devices: &[usize],
    ) -> Option<Self> {
        use candle_core::cuda_backend::cudarc::driver::{
            result::{device, init},
            sys::CUdevice_attribute::*,
        };
        if e.num_nodes != 1
            || e.pd_config.is_some()
            || devices.is_empty()
            || !matches!(e.kvcache_dtype, KvCacheDtype::Auto | KvCacheDtype::Fp8)
            || !matches!(dtype, DType::F16 | DType::BF16)
        {
            return None;
        }
        let allocator = KVCacheAllocator::new(e, config, dtype);
        if !allocator.kv_backend.is_flash() || allocator.num_shards != devices.len() {
            return None;
        }
        let widths: Vec<_> = (0..allocator.num_kv_layers)
            .map(|idx| allocator.layer_kv_config(idx).1)
            .collect();
        #[cfg(feature = "flashinfer")]
        let fi = uses_flashinfer(config, allocator.num_shards, KvCacheDtype::Fp8, false);
        #[cfg(not(feature = "flashinfer"))]
        let fi = false;
        // Query CUDA ordinals in the scheduler, including subprocess mode.
        // Do not create a CUDA context or consider idle, unselected GPUs.
        init().ok()?;
        let ranks = devices
            .iter()
            .map(|&id| {
                let dev = device::get(id.try_into().ok()?).ok()?;
                let attr =
                    |key| usize::try_from(unsafe { device::get_attribute(dev, key) }.ok()?).ok();
                let sm = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? * 10
                    + attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
                let shared = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?;
                fp8_rank(
                    sm,
                    shared,
                    &widths,
                    fi,
                    cfg!(feature = "flashattn") && allocator.qsa_bytes_per_block == 0,
                )
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            enabled: e.kvcache_dtype == KvCacheDtype::Fp8,
            ranks,
        })
    }
}

impl KVCacheAllocator {
    fn kv_heads_per_shard_for(&self, num_kv_heads: usize) -> usize {
        if self.num_shards == 0 {
            return 1;
        }

        if num_kv_heads >= self.num_shards {
            num_kv_heads / self.num_shards
        } else {
            1
        }
    }

    fn kv_heads_per_shard(&self) -> usize {
        self.kv_heads_per_shard_for(self.num_kv_heads)
    }

    fn layer_kv_config(&self, layer_idx: usize) -> (usize, usize) {
        self.per_layer_cache_config
            .as_ref()
            .and_then(|configs| configs.get(layer_idx).copied())
            .unwrap_or((self.num_kv_heads, self.head_dim))
    }

    fn layer_flash_key_value_block_shape(&self, layer_idx: usize) -> (usize, usize, usize) {
        let (num_kv_heads, head_dim) = self.layer_kv_config(layer_idx);
        (
            self.block_size,
            self.kv_heads_per_shard_for(num_kv_heads),
            head_dim,
        )
    }

    fn layer_key_block_shape(
        &self,
        layer_idx: usize,
        cache_dtype: DType,
    ) -> (usize, usize, usize, usize) {
        let (_, kv_heads, head_dim) = self.layer_flash_key_value_block_shape(layer_idx);
        let element_size = cache_dtype.size_in_bytes();
        let x = 16 / element_size;
        (kv_heads, head_dim / x, self.block_size, x)
    }

    fn layer_value_block_shape(&self, layer_idx: usize) -> (usize, usize, usize) {
        let (_, kv_heads, head_dim) = self.layer_flash_key_value_block_shape(layer_idx);
        (kv_heads, head_dim, self.block_size)
    }

    /// Create a new KVCacheAllocator from engine and model configs
    pub fn new(econfig: &EngineConfig, config: &Config, dtype: DType) -> Self {
        let configured_num_shards = econfig.num_shards.unwrap_or(1);
        if configured_num_shards == 0 {
            crate::log_warn!(
                "EngineConfig.num_shards=0 is invalid; defaulting to 1 for KVCache allocation"
            );
        }
        let num_shards = configured_num_shards.max(1);
        let head_dim = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads);

        let fp8_kvcache = econfig.kvcache_dtype.is_fp8_keys();
        let dtype_size = if fp8_kvcache {
            1
        } else {
            dtype.size_in_bytes()
        };
        let model_dtype_size = dtype.size_in_bytes();

        let pinned = econfig.max_model_len.is_some();
        #[cfg(feature = "metal")]
        let pinned = pinned || econfig.desktop_kv_tokens.is_some();
        let kv_fraction = econfig
            .kv_fraction
            .unwrap_or(if cfg!(feature = "flashattn") {
                0.7
            } else {
                if cfg!(feature = "cuda") {
                    0.6
                } else {
                    0.4
                }
            }) as f64;

        let config_model_len = econfig
            .config_model_len
            .unwrap_or(config.max_position_embeddings);

        // For hybrid models (e.g., Qwen3.5), only count full-attention layers
        let neutrino2 = config
            .architectures
            .as_ref()
            .and_then(|a| a.first())
            .is_some_and(|a| a == "Neutrino2");
        let num_kv_layers = if neutrino2 {
            // Two extra visits to the twelve core layers.
            crate::models::neutrino2::VISITS
        } else if let Some(block_types) = qwen3_hybrid_layer_types(config) {
            block_types
                .iter()
                .filter(|t| matches!(t.as_str(), "full_attention" | "qwen_sparse_attention"))
                .count()
        } else if let Some(layout) = gemma4_kv_cache_layout(config) {
            // Gemma4 E2B/E4B: KV-shared layers reuse an earlier layer's cache.
            gemma4_num_kv_caches(&layout)
        } else {
            config.num_hidden_layers
        };

        // QSA retains a compressed index and one FP32 pending sum per
        // page per sparse layer. The index follows the rotary table dtype.
        let qsa = config
            .architectures
            .as_ref()
            .and_then(|v| v.first())
            .filter(|arch| crate::utils::is_qwen4_arch_name(arch))
            .and_then(|_| crate::utils::resolve_qwen4_config(config).ok());
        let qsa_bytes_per_block = qsa.as_ref().map_or(0, |qsa| {
            let index_size = if econfig.weight_file.is_some() || config.higher_precision_required()
            {
                DType::F32.size_in_bytes()
            } else {
                dtype.size_in_bytes()
            };
            let groups = econfig.block_size / qsa.indexer_compress_ratio.max(1);
            num_kv_layers
                * qsa.indexer_head_dim
                * (groups * index_size + DType::F32.size_in_bytes())
        });
        let (qsa_fixed_bytes, qsa_bytes_per_token) = if qsa_bytes_per_block == 0 {
            (0, 0)
        } else if cfg!(feature = "cuda") {
            // CUDA selects one sequence at a time. Allow for the gathered keys
            // and running top-k buffers in addition to the fused scoring tile.
            let scores = crate::models::layers::qwen4::qsa_attention::MAX_QSA_SCORE_SCRATCH_BYTES;
            (scores as u64 + (48 << 20), 0)
        } else {
            #[cfg(feature = "metal")]
            {
                // Metal selects the whole packed batch in one call.
                qsa.map_or((0, 0), |qsa| {
                    let ratio = qsa.indexer_compress_ratio.max(1);
                    attention_rs::qwen4::qsa_metal_workspace(
                        qsa.indexer_budget / ratio,
                        econfig.max_model_len.unwrap_or(config_model_len) / ratio,
                    )
                })
            }
            #[cfg(not(feature = "metal"))]
            (0, 0)
        };

        let (hybrid_mamba_slot_bytes, hybrid_num_gdn_layers) = if let Some((bytes, layers)) =
            crate::models::glm5::config::slot_size(config)
        {
            (Some(bytes), layers)
        } else if let Some(block_types) = qwen3_hybrid_layer_types(config) {
            let num_gdn_layers = block_types
                .iter()
                .filter(|t| t.as_str() == "linear_attention")
                .count();
            if num_gdn_layers == 0 {
                (None, 0)
            } else {
                let hybrid = resolve_qwen3_hybrid_config(config);
                let shard_count = num_shards.max(1);
                if hybrid.num_v_heads % shard_count != 0 || hybrid.num_k_heads % shard_count != 0 {
                    crate::log_warn!(
                            "Hybrid mamba heads are not divisible by num_shards (v_heads={}, k_heads={}, shards={}); memory estimate uses floor division.",
                            hybrid.num_v_heads,
                            hybrid.num_k_heads,
                            shard_count
                        );
                }
                let num_v_heads = std::cmp::max(1, hybrid.num_v_heads / shard_count);
                let num_k_heads = std::cmp::max(1, hybrid.num_k_heads / shard_count);
                let conv_window = hybrid.conv_kernel_size.saturating_sub(1);
                let d_conv = num_k_heads
                    .saturating_mul(hybrid.key_head_dim)
                    .saturating_mul(2)
                    .saturating_add(num_v_heads.saturating_mul(hybrid.value_head_dim));
                // Qwen GDN keeps both state tensors in F32, including GGUF models.
                let per_layer_conv_bytes = d_conv
                    .saturating_mul(conv_window)
                    .saturating_mul(DType::F32.size_in_bytes());
                let per_layer_recurrent_bytes = num_v_heads
                    .saturating_mul(hybrid.key_head_dim)
                    .saturating_mul(hybrid.value_head_dim)
                    .saturating_mul(DType::F32.size_in_bytes());
                let per_slot_bytes = num_gdn_layers
                    .saturating_mul(per_layer_conv_bytes.saturating_add(per_layer_recurrent_bytes));
                if per_slot_bytes == 0 {
                    (None, num_gdn_layers)
                } else {
                    (Some(per_slot_bytes), num_gdn_layers)
                }
            }
        } else {
            (None, 0)
        };

        let (is_mla, mla_kv_lora_rank, mla_qk_rope_head_dim, kv_backend) = {
            use crate::utils::KvCacheBackend;
            let extra: Option<serde_json::Value> = config
                .extra_config_json
                .as_ref()
                .and_then(|s| serde_json::from_str(s).ok());
            if config
                .architectures
                .as_ref()
                .and_then(|a| a.first())
                .is_some_and(|a| crate::utils::is_deepseek_v4_arch_name(a))
            {
                (false, 0, 0, KvCacheBackend::DeepSeekV4)
            } else if let Some(rank) = extra
                .as_ref()
                .and_then(|x| x.get("kv_lora_rank"))
                .and_then(|v| v.as_u64())
            {
                let rope_dim = extra
                    .as_ref()
                    .and_then(|x| x.get("qk_rope_head_dim"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(64);
                (true, rank as usize, rope_dim as usize, KvCacheBackend::Mla)
            } else {
                (false, 0, 0, KvCacheBackend::Flash)
            }
        };
        let block_size = econfig.block_size;

        let kvcache_dtype = if is_mla && econfig.kvcache_dtype.is_turboquant() {
            crate::log_warn!(
                "TurboQuant ({:?}) is not supported for MLA models (kv_lora_rank={}). \
                 MLA uses compressed KV cache layout incompatible with TurboQuant. \
                 Falling back to auto KV cache dtype.",
                econfig.kvcache_dtype,
                mla_kv_lora_rank,
            );
            crate::utils::config::KvCacheDtype::Auto
        } else if is_mla && econfig.kvcache_dtype.is_nvfp4() {
            crate::log_warn!(
                "KV cache dtype nvfp4 selected for MLA/V4. \
                 Using fp8-compatible allocator sizing for now; expand kernels TBD."
            );
            crate::utils::config::KvCacheDtype::Fp8
        } else {
            econfig.kvcache_dtype
        };

        let per_layer_cache_config = match crate::models::glm5::config::cache_layout(config)
            .ok()
            .flatten()
            .or_else(|| crate::models::hy_v4_flash::cache_layout(config))
            .or_else(|| gemma4_per_layer_cache_config(config))
        {
            Some(configs) if configs.len() == num_kv_layers => Some(configs),
            Some(_) => {
                crate::log_warn!(
                    "Ignoring per-layer KV cache config because it does not match num_kv_layers={}.",
                    num_kv_layers
                );
                None
            }
            None => None,
        };

        let is_moe = config.moe_cfg.is_some()
            && config
                .moe_cfg
                .as_ref()
                .is_some_and(|m| m.num_experts.unwrap_or(0) > 1);
        let moe_intermediate_size = config
            .moe_cfg
            .as_ref()
            .map(|m| m.moe_intermediate_size)
            .unwrap_or(0);
        let moe_num_experts_per_tok = config
            .moe_cfg
            .as_ref()
            .map(|m| m.num_experts_per_tok)
            .unwrap_or(0);

        Self {
            num_hidden_layers: config.num_hidden_layers,
            num_kv_layers,
            neutrino2,
            cuda_q8: if qsa_bytes_per_block > 0 {
                dtype == DType::BF16
                    && head_dim == 256
                    && config.num_attention_heads == 8 * config.num_key_value_heads
            } else {
                econfig.weight_file.is_some() && matches!(dtype, DType::BF16 | DType::F16)
            },
            qsa_bytes_per_block,
            qsa_fixed_bytes,
            qsa_bytes_per_token,
            num_kv_heads: config.num_key_value_heads,
            head_dim,
            num_shards,
            block_size,
            user_max_model_len: econfig.max_model_len,
            #[cfg(feature = "metal")]
            desktop_kv_tokens: econfig.desktop_kv_tokens,
            // The user request capacity is independent from the automatically
            // derived parallel-request limit. Auto-sizing may choose a shorter
            // context, but it must never silently turn the request preallocation
            // knob into a batching knob.
            user_max_num_seqs: Some(econfig.max_num_seqs.max(1)),
            config_model_len,
            kv_fraction: if pinned && econfig.kv_fraction.is_none() {
                if cfg!(feature = "cuda") {
                    0.8
                } else {
                    0.6
                }
            } else {
                kv_fraction
            },
            kvcache_dtype,
            cpu_mem_fold: econfig.cpu_mem_fold.unwrap_or(0.5),
            dtype_size,
            model_dtype_size,
            hybrid_mamba_slot_bytes,
            hybrid_num_gdn_layers,
            is_mla,
            mla_kv_lora_rank,
            mla_qk_rope_head_dim,
            kv_backend,
            per_layer_cache_config,
            num_attention_heads: config.num_attention_heads,
            hidden_size: config.hidden_size,
            moe_intermediate_size,
            moe_num_experts_per_tok,
            is_moe,
            prefill_chunk_size: econfig.effective_prefill_chunk_size(),
            #[cfg(feature = "flashinfer")]
            use_flashinfer_workspace: !neutrino2
                && uses_flashinfer(config, num_shards, kvcache_dtype, is_mla),
            #[cfg(not(feature = "flashinfer"))]
            use_flashinfer_workspace: false,
            cutlass: CutlassUsage::for_model(
                neutrino2 || matches!(kv_backend, crate::utils::KvCacheBackend::DeepSeekV4),
                config
                    .quantization_config
                    .as_ref()
                    .map(|q| q.quant_method.as_str()),
            ),
        }
    }

    pub fn resolved_kvcache_dtype(&self) -> crate::utils::config::KvCacheDtype {
        self.kvcache_dtype
    }

    pub fn kv_backend(&self) -> crate::utils::KvCacheBackend {
        self.kv_backend
    }

    /// Compute the deterministic workspace budget from model and engine config.
    ///
    /// This replaces the flat `ACTIVATION_RESERVE_BYTES` with a model-aware
    /// calculation that accounts for all known persistent and transient GPU
    /// memory consumers that are not tracked in KV cache or mamba budgets.
    pub fn compute_workspace_budget(&self) -> GpuMemoryBudget {
        #[cfg(feature = "cuda")]
        let (flashinfer_bytes, cutlass_bytes) = {
            let plan = attention_rs::workspace::BackendWorkspace::planned(
                self.use_flashinfer_workspace,
                self.is_mla,
                self.cutlass != CutlassUsage::None,
            );
            (plan.flashinfer as u64, plan.cutlass as u64)
        };
        #[cfg(not(feature = "cuda"))]
        let (flashinfer_bytes, cutlass_bytes) = (0, 0);

        // MoE activation pool: only for NVFP4/MXFP4 MoE models with cutlass
        // Peak = prefill_chunk_size × topk × max(hidden, 2×intermediate) × dtype_size
        // Covers: gathered, rep_out (largest buffers); act_packed and act_scales are smaller.
        let moe_pool_bytes: u64 =
            if self.cutlass == CutlassUsage::Fp4 && self.is_moe && self.moe_num_experts_per_tok > 0
            {
                let topk = self.moe_num_experts_per_tok;
                let size_m = self.prefill_chunk_size * topk;
                let hidden = self.hidden_size / self.num_shards.max(1);
                let inter = self.moe_intermediate_size / self.num_shards.max(1);
                let largest_dim = hidden.max(2 * inter);
                // gathered: size_m × hidden × dtype, rep_out: size_m × inter × dtype,
                // act_packed: size_m × hidden/2, act_scales: ~size_m × hidden/16
                let gathered = size_m * hidden * self.model_dtype_size;
                let rep_out = size_m * inter * self.model_dtype_size;
                let act_packed = size_m * hidden / 2;
                let act_scales = size_m * (hidden / 16 + 128);
                // Use sum of the four main pool buffers
                let pool_total = gathered + rep_out + act_packed + act_scales;
                // Also account for per-call transient output: size_m × largest_dim × dtype
                let transient_output = size_m * largest_dim * self.model_dtype_size;
                (pool_total + transient_output) as u64
            } else {
                0
            };

        // Flash split-K workspace: per KV layer, 64 seqs × q_heads × 8 splits × (head_dim+2) × 4 bytes
        let flash_splitk_bytes: u64 = if (cfg!(feature = "flash") || cfg!(feature = "flashattn"))
            && !matches!(self.kv_backend, crate::utils::KvCacheBackend::DeepSeekV4)
        {
            let q_heads_per_shard = self.num_attention_heads / self.num_shards.max(1);
            let splits = 8usize; // flash::NUM_SPLITS
                                 // One workspace per cache owner (Gemma4 KV-shared layers run on their producer's
                                 // PagedAttention), sized by that layer's own head_dim.
            (0..self.num_kv_layers)
                .map(|i| 64 * q_heads_per_shard * splits * (self.layer_kv_config(i).1 + 2) * 4)
                .sum::<usize>() as u64
        } else {
            0
        };

        let qsa_workspace_bytes = self.qsa_fixed_bytes.saturating_add(
            self.qsa_bytes_per_token
                .saturating_mul(self.prefill_chunk_size as u64),
        );

        // Transient activation overhead: largest intermediate tensor during forward pass.
        // Approximately 2 × prefill_chunk_size × hidden_size × dtype_size (for gate+up projections).
        let transient_bytes =
            (2 * self.prefill_chunk_size * self.hidden_size * self.model_dtype_size) as u64;

        // MLA prefill materializes large per-token tensors that are not part of
        // the generic transient estimate: absorbed Q [N, heads, kv_rank], Q_PE,
        // and the MLA output [N, heads, kv_rank]. These scale with the total
        // batched prefill tokens, not just the number of requests.
        let mla_attention_bytes_per_token = if self.is_mla {
            let heads_per_shard = self.num_attention_heads / self.num_shards.max(1);
            (3 * heads_per_shard
                * (self.mla_kv_lora_rank + self.mla_qk_rope_head_dim)
                * self.model_dtype_size) as u64
        } else {
            0
        };
        let mla_attention_bytes =
            mla_attention_bytes_per_token.saturating_mul(self.prefill_chunk_size.max(1) as u64);

        let total_bytes = flashinfer_bytes
            + cutlass_bytes
            + moe_pool_bytes
            + flash_splitk_bytes
            + qsa_workspace_bytes
            + transient_bytes
            + mla_attention_bytes;
        let total_bytes = total_bytes.max(MIN_ACTIVATION_RESERVE_BYTES);

        GpuMemoryBudget {
            flashinfer_bytes,
            cutlass_bytes,
            moe_pool_bytes,
            flash_splitk_bytes,
            qsa_workspace_bytes,
            transient_bytes,
            mla_attention_bytes_per_token,
            total_bytes,
        }
    }

    fn fixed_workspace_bytes(&self, workspace: &GpuMemoryBudget) -> u64 {
        // Transient estimates scale with the number of prefill tokens. Keep the
        // fixed backend workspaces and a safety floor separate from that budget.
        workspace
            .flashinfer_bytes
            .saturating_add(workspace.cutlass_bytes)
            .saturating_add(workspace.flash_splitk_bytes)
            .saturating_add(self.qsa_fixed_bytes)
            .saturating_add(MIN_ACTIVATION_RESERVE_BYTES)
    }

    fn prefill_bytes_per_token(&self, workspace: &GpuMemoryBudget) -> u64 {
        let chunk = self.prefill_chunk_size.max(1) as u64;
        let per_token = workspace
            .transient_bytes
            .saturating_add(workspace.moe_pool_bytes)
            .saturating_add(
                workspace
                    .mla_attention_bytes_per_token
                    .saturating_mul(chunk),
            )
            .saturating_add(chunk - 1)
            / chunk;
        per_token.saturating_add(self.qsa_bytes_per_token)
    }

    /// Estimate buffers retained by CUDA graph capture for a decode batch.
    /// Capture happens after KV-cache allocation, so this memory is reserved
    /// while choosing both the KV pool and the parallel-request limit.
    fn cuda_graph_bytes(&self, graph_batch: usize, max_model_len: usize) -> u64 {
        #[cfg(all(feature = "cuda", feature = "graph"))]
        {
            if graph_batch == 0 {
                return 0;
            }
            let max_blocks = max_model_len.div_ceil(self.block_size.max(1));
            crate::utils::graph::planned_graph_capture_batches(graph_batch)
                .into_iter()
                .map(|batch| {
                    let batch = batch as u64;
                    let metadata = batch * (max_blocks as u64 * 8 + 8 * 1024 * 1024);
                    let hidden = batch * self.hidden_size as u64 * self.model_dtype_size as u64 * 8;
                    let logits = batch
                        * self.num_attention_heads.max(1) as u64
                        * self.model_dtype_size as u64
                        * 4;
                    metadata.saturating_add(hidden).saturating_add(logits)
                })
                .sum()
        }

        #[cfg(not(all(feature = "cuda", feature = "graph")))]
        {
            let _ = (graph_batch, max_model_len);
            0
        }
    }

    fn runtime_reserve_bytes(&self, parallel_reqs: usize, max_model_len: usize) -> u64 {
        let workspace = self.compute_workspace_budget();
        let fixed = self.fixed_workspace_bytes(&workspace);
        let per_token = self.prefill_bytes_per_token(&workspace);
        let prefill_tokens = parallel_reqs
            .max(1)
            .saturating_mul(self.prefill_chunk_size.max(1));
        let graph_batch = hybrid_mamba_graph_capture_max_batch(parallel_reqs);
        fixed
            .saturating_add(per_token.saturating_mul(prefill_tokens as u64))
            .saturating_add(self.cuda_graph_bytes(graph_batch, max_model_len))
    }

    fn max_parallel_reqs(
        &self,
        available_memory: u64,
        kv_cache_bytes: u64,
        mamba_bytes: u64,
        max_kv_cache_tokens: usize,
        max_num_reqs: usize,
        max_model_len: usize,
        mamba_active_limit: usize,
    ) -> usize {
        let max_num_reqs = max_num_reqs.max(1);
        let remaining = available_memory
            .saturating_sub(kv_cache_bytes)
            .saturating_sub(mamba_bytes);

        let workspace = self.compute_workspace_budget();
        let fixed_runtime = self.fixed_workspace_bytes(&workspace);
        let per_request_prefill = self
            .prefill_bytes_per_token(&workspace)
            .saturating_mul(self.prefill_chunk_size.max(1) as u64)
            .max(1);
        let kv_parallel_limit = max_kv_cache_tokens / self.prefill_chunk_size.max(1);
        let memory_parallel_limit = remaining
            .saturating_sub(fixed_runtime)
            .checked_div(per_request_prefill)
            .unwrap_or(0) as usize;
        let parallel_limit = kv_parallel_limit.min(memory_parallel_limit);

        #[cfg(all(feature = "cuda", feature = "graph"))]
        // GraphCapturer captures every exact batch up to 32.
        let parallel_limit = parallel_limit.min(HYBRID_MAMBA_GRAPH_CAPTURE_MAX_BATCH);

        // max_num_seqs is a user KV/preallocation input, not a parallelism
        // ceiling. If it is above the resource-derived limit, it still has to
        // fit; otherwise fail instead of silently violating that lower bound.
        if max_num_reqs > parallel_limit {
            let graph_capacity = if self.hybrid_mamba_slot_bytes.is_some() {
                hybrid_mamba_graph_capture_max_batch(max_num_reqs)
            } else {
                max_num_reqs
            };
            return if graph_capacity <= mamba_active_limit
                && self.runtime_reserve_bytes(max_num_reqs, max_model_len) <= remaining
            {
                max_num_reqs
            } else {
                0
            };
        }

        for requested in (1..=parallel_limit).rev() {
            let graph_capacity = if self.hybrid_mamba_slot_bytes.is_some() {
                hybrid_mamba_graph_capture_max_batch(requested)
            } else {
                requested
            };
            if graph_capacity > mamba_active_limit {
                continue;
            }
            if self.runtime_reserve_bytes(requested, max_model_len) <= remaining {
                return requested;
            }
        }
        0
    }

    /// Per-step scheduler token budget (vLLM `max_num_batched_tokens`).
    ///
    /// Distinct from total KV-cache capacity (`num_blocks * block_size`). Accounts
    /// for activation workspace, FlashInfer / FlashAttention buffers, MoE pools,
    /// and the configured prefill chunk size so batched prefill does not OOM.
    pub fn compute_scheduling_token_budget(
        &self,
        max_num_seqs: usize,
        activation_reserve: u64,
    ) -> usize {
        let chunk = self.prefill_chunk_size;
        let workspace = self.compute_workspace_budget();
        let per_chunk_activation = self
            .prefill_bytes_per_token(&workspace)
            .saturating_mul(chunk.max(1) as u64)
            .max(1);
        let available = activation_reserve.saturating_sub(self.fixed_workspace_bytes(&workspace));
        let possible = (available / per_chunk_activation) as usize;
        possible
            .min(max_num_seqs.max(1))
            .max(1)
            .saturating_mul(chunk)
    }

    /// Set per-layer KV cache configuration for models with heterogeneous head dims
    /// (e.g., Gemma4 with SWA head_dim=256 and full-attention head_dim=512).
    /// Each entry is (num_kv_heads, head_dim) for one KV layer.
    pub fn set_per_layer_cache_config(&mut self, configs: Vec<(usize, usize)>) {
        assert_eq!(configs.len(), self.num_kv_layers);
        self.per_layer_cache_config = Some(configs);
    }

    // Both the pre-load preview and the live planner reserve workspace and
    // hybrid state out of the same fraction of available memory.
    fn cache_budgets(
        &self,
        available: u64,
        workspace: &GpuMemoryBudget,
        mamba_fraction: Option<f32>,
    ) -> (u64, Option<u64>) {
        let fraction = mamba_fraction
            .map(f64::from)
            .unwrap_or(DEFAULT_HYBRID_MAMBA_FRACTION)
            .clamp(0.0, MAX_HYBRID_MAMBA_FRACTION);
        let mamba = self.hybrid_mamba_slot_bytes.filter(|_| fraction > 0.0).map(|slot| {
            let target = (available as f64 * fraction) as u64;
            if target > 0 && target < slot as u64 {
                crate::log_warn!(
                    "Hybrid mamba budget {:.2} MB is smaller than one slot {:.2} MB; bumping to one slot.",
                    target as f64 / SIZE_IN_MB,
                    slot as f64 / SIZE_IN_MB
                );
                slot as u64
            } else {
                target
            }
        });
        let kv = available
            .saturating_sub(workspace.total_bytes)
            .saturating_sub(mamba.unwrap_or(0));
        (kv, mamba)
    }

    pub fn plan(&self, device_ids: &[usize], econfig: &mut EngineConfig) -> Result<()> {
        self.plan_with_reserve(device_ids, econfig, 0)
    }

    /// Exclude memory reserved for later adapter loads from both KV and workspace planning.
    pub(crate) fn plan_with_reserve(
        &self,
        device_ids: &[usize],
        econfig: &mut EngineConfig,
        reserve: u64,
    ) -> Result<()> {
        if self.kv_backend.is_deepseek_v4() {
            // V4.1 co-plans expert storage and KV before loading the weights.
            return Ok(());
        }
        match self.get_available_memory(device_ids) {
            Ok(available) => {
                let available_before_reserve = available.checked_sub(reserve).ok_or_else(|| {
                    candle_core::Error::msg("LoRA reserve exceeds available memory")
                })?;
                let workspace_budget = self.compute_workspace_budget();
                workspace_budget.report(available_before_reserve);
                // `kv_fraction` limits the physical KV pool. The memory outside
                // that fraction is runtime headroom for prefill activations,
                // attention workspaces, and CUDA graph buffers; do not spend it
                // on KV just to make a one-request estimate fit.
                let runtime_available = self.get_free_memory(device_ids)?.saturating_sub(reserve);
                let (kv_budget, mamba) = self.cache_budgets(
                    available_before_reserve,
                    &workspace_budget,
                    econfig.mamba_fraction,
                );
                let mamba_budget_enabled = mamba.is_some();
                let mamba_budget = mamba.unwrap_or(0);
                if mamba_budget_enabled && mamba_budget >= available_before_reserve {
                    candle_core::bail!(
                        "Hybrid mamba budget ({:.2} GB) leaves no memory for KV cache. Reduce mamba_fraction.",
                        mamba_budget as f64 / SIZE_IN_GB,
                    );
                }
                let mamba_budget_slots = self
                    .hybrid_mamba_slot_bytes
                    .and_then(|slot| (mamba_budget as usize).checked_div(slot))
                    .map_or(0, |slots| slots.max(1));

                match self.plan_allocation(kv_budget, device_ids.len()) {
                    Ok(allocation) => {
                        self.apply_to_config(&allocation, econfig);

                        if let Some(slot_bytes) = self.hybrid_mamba_slot_bytes {
                            if !mamba_budget_enabled {
                                econfig.mamba_slot_bytes = 0;
                                econfig.mamba_memory_bytes = 0;
                                econfig.mamba_cache_capacity = None;
                            } else {
                                econfig.mamba_slot_bytes = slot_bytes;
                                econfig.mamba_memory_bytes = mamba_budget as usize;
                            }
                        } else {
                            econfig.mamba_slot_bytes = 0;
                            econfig.mamba_memory_bytes = 0;
                            econfig.mamba_cache_capacity = None;
                        }

                        let prefix_cache_enabled = econfig.prefix_cache.unwrap_or(false);
                        let mamba_active_limit =
                            if self.hybrid_mamba_slot_bytes.is_some() && mamba_budget_enabled {
                                if prefix_cache_enabled {
                                    (mamba_budget_slots / 2).max(1)
                                } else {
                                    mamba_budget_slots.max(1)
                                }
                            } else {
                                usize::MAX
                            };
                        let max_parallel = self.max_parallel_reqs(
                            runtime_available,
                            allocation.kvcache_memory_bytes as u64,
                            mamba_budget,
                            allocation.max_kv_cache_tokens,
                            econfig.max_num_seqs,
                            allocation.max_model_len,
                            mamba_active_limit,
                        );
                        if max_parallel == 0 {
                            candle_core::bail!(
                                "GPU memory is insufficient for one prefill chunk after KV-cache, Mamba, attention, and graph buffers; reduce max_model_len, max_num_seqs, or prefill_chunk_size."
                            );
                        }
                        econfig.max_num_parallel_reqs = max_parallel;
                        econfig.max_num_batched_tokens = max_parallel
                            .saturating_mul(self.prefill_chunk_size.max(1))
                            .min(allocation.max_kv_cache_tokens)
                            .max(1);
                        if self.hybrid_mamba_slot_bytes.is_some() && mamba_budget_enabled {
                            // GDN/Mamba active state is sized to the largest
                            // CUDA graph capture, not merely the number of
                            // requests currently scheduled.
                            let graph_capture_capacity =
                                hybrid_mamba_graph_capture_max_batch(max_parallel);
                            econfig.mamba_cache_capacity = Some(graph_capture_capacity);
                            let prefix_budget_slots =
                                mamba_budget_slots.saturating_sub(graph_capture_capacity);
                            crate::log_warn!(
                                "Hybrid Mamba Allocation: {} active slot(s), {} prefix slot budget, {} total slot budget, {:.2} GB budget, {:.2} MB/slot, {} linear-attention layer(s), model dtype {} bytes",
                                graph_capture_capacity,
                                prefix_budget_slots,
                                mamba_budget_slots,
                                mamba_budget as f64 / SIZE_IN_GB,
                                self.hybrid_mamba_slot_bytes.unwrap_or(0) as f64 / SIZE_IN_MB,
                                self.hybrid_num_gdn_layers,
                                self.model_dtype_size
                            );
                        }
                        crate::log_warn!(
                            "Per-step scheduling budget: {} batched tokens (prefill chunk {}). KV-cache pool: {} tokens.",
                            econfig.max_num_batched_tokens,
                            econfig.effective_prefill_chunk_size(),
                            econfig.max_kv_cache_tokens
                        );
                        Ok(())
                    }
                    Err(e) => {
                        crate::log_error!("KVCache allocation failed: {}", e);
                        candle_core::bail!("KVCache allocation failed: {}", e)
                    }
                }
            }
            Err(e) => {
                crate::log_error!("Failed to get available memory: {:?}", e);
                Err(e)
            }
        }?;

        Ok(())
    }
    /// Calculate per-block memory size in bytes.
    /// For turbo4/turbo3, only TQ buffers are counted (standard cache is a 1-block dummy).
    /// For turbo8, standard FP8 cache + TQ V buffers.
    pub fn per_block_bytes(&self) -> usize {
        use crate::utils::config::KvCacheDtype;

        let tq_full = matches!(
            self.kvcache_dtype,
            KvCacheDtype::Turbo4 | KvCacheDtype::Turbo3
        );

        let base = if self.kvcache_dtype == KvCacheDtype::Q8_0 {
            (0..self.num_kv_layers)
                .map(|idx| {
                    let (page, heads, d) = self.layer_flash_key_value_block_shape(idx);
                    page * heads * d.div_ceil(32) * 34 * 2
                })
                .sum()
        } else if tq_full {
            // turbo4/turbo3: standard K/V cache is NOT allocated per-block
            0
        } else if self.kv_backend.is_deepseek_v4() {
            // Hybrid page pool (SWA + compressed + residual + indexer).
            crate::models::deepseek4::page_bytes(self.num_hidden_layers)
        } else if self.is_mla {
            self.block_size
                * (self.mla_kv_lora_rank + self.mla_qk_rope_head_dim)
                * self.dtype_size
                * self.num_kv_layers
        } else if let Some(ref configs) = self.per_layer_cache_config {
            let mut total = 0usize;
            for &(kv_heads, hd) in configs {
                let heads_per_shard = self.kv_heads_per_shard_for(kv_heads);
                total += self.block_size * heads_per_shard * hd * self.dtype_size * 2;
            }
            total
        } else {
            self.block_size
                * self.kv_heads_per_shard()
                * self.head_dim
                * self.dtype_size
                * 2 // K and V
                * self.num_kv_layers
        };

        let tq_extra = match self.kvcache_dtype {
            KvCacheDtype::Turbo8 => {
                let per_layer = |heads: usize, hd: usize| {
                    self.block_size * heads * 4          // v_absmax: f32 per head per token
                    + self.block_size * heads * (hd / 2) // v_quant: packed 4-bit
                };
                if let Some(ref configs) = self.per_layer_cache_config {
                    configs
                        .iter()
                        .map(|&(kv_heads, hd)| per_layer(self.kv_heads_per_shard_for(kv_heads), hd))
                        .sum()
                } else {
                    per_layer(self.kv_heads_per_shard(), self.head_dim) * self.num_kv_layers
                }
            }
            KvCacheDtype::Turbo4 => {
                // K and V each: absmax (f32 per head) + quant (hd/2 packed u8)
                let per_layer = |heads: usize, hd: usize| {
                    self.block_size * heads * 4 * 2          // k_absmax + v_absmax
                    + self.block_size * heads * (hd / 2) * 2 // k_quant + v_quant
                };
                if let Some(ref configs) = self.per_layer_cache_config {
                    configs
                        .iter()
                        .map(|&(kv_heads, hd)| per_layer(self.kv_heads_per_shard_for(kv_heads), hd))
                        .sum()
                } else {
                    per_layer(self.kv_heads_per_shard(), self.head_dim) * self.num_kv_layers
                }
            }
            KvCacheDtype::Turbo3 => {
                let per_layer = |heads: usize, hd: usize| {
                    self.block_size * heads * 4 * 2              // k_absmax + v_absmax
                    + self.block_size * heads * ((hd * 3 + 7) / 8) // k_quant (3-bit packed)
                    + self.block_size * heads * (hd / 2) // v_quant (4-bit packed)
                };
                if let Some(ref configs) = self.per_layer_cache_config {
                    configs
                        .iter()
                        .map(|&(kv_heads, hd)| per_layer(self.kv_heads_per_shard_for(kv_heads), hd))
                        .sum()
                } else {
                    per_layer(self.kv_heads_per_shard(), self.head_dim) * self.num_kv_layers
                }
            }
            _ => 0,
        };

        base + tq_extra + self.qsa_bytes_per_block
    }

    /// Calculate required memory for given parameters
    pub fn calculate_required_memory(&self, num_seqs: usize, model_len: usize) -> usize {
        let blocks_per_seq = (model_len + self.block_size - 1) / self.block_size;
        let num_blocks = num_seqs * blocks_per_seq;
        num_blocks * self.per_block_bytes()
    }

    /// All choices share one memory snapshot. The first is the desktop default.
    /// The live planner still validates the chosen size after loading the weights.
    #[cfg(feature = "metal")]
    pub fn desktop_kv_ranges(
        engine: &EngineConfig,
        config: &Config,
        dtype: DType,
        resident: u64,
        gguf: bool,
    ) -> Result<Vec<DesktopKVRange>> {
        // Model weights are the only input we have to estimate before loading.
        let free = Self::new(engine, config, dtype)
            .get_rank_free_memory(0)?
            .saturating_sub(resident);
        Ok(Self::desktop_kv_options(engine, config, dtype, free, gguf))
    }

    #[cfg(feature = "metal")]
    fn desktop_kv_options(
        engine: &EngineConfig,
        config: &Config,
        dtype: DType,
        free: u64,
        gguf: bool,
    ) -> Vec<DesktopKVRange> {
        use crate::utils::config::ModelType;
        use KvCacheDtype::*;
        let mut engine = engine.clone();
        engine.kvcache_dtype = Auto;
        let native = Self::new(&engine, config, dtype);
        if native.kv_backend.is_deepseek_v4() {
            return vec![];
        }
        let budget = (free as f64 * native.kv_fraction) as u64;
        let mut ranges = vec![native.desktop_kv_steps(budget, engine.mamba_fraction)];
        if !native.kv_backend.is_flash()
            || native.num_kv_layers == 0
            || matches!(
                config
                    .architectures
                    .as_deref()
                    .and_then(ModelType::from_architectures),
                Some(ModelType::HyV4Flash | ModelType::Glm5Family)
            )
        {
            return ranges;
        }
        // QSA and Neutrino2 can use native or Q8_0 pages. Metal FP8 and
        // TurboQuant kernels require 32-token pages and 128/256-wide heads.
        if native.supports_q8_0_layout() {
            engine.kvcache_dtype = Q8_0;
            let q8 =
                Self::new(&engine, config, dtype).desktop_kv_steps(budget, engine.mamba_fraction);
            ranges.insert(if gguf { 0 } else { 1 }, q8);
        }
        if !native.neutrino2
            && native.qsa_bytes_per_block == 0
            && native.block_size == 32
            && (0..native.num_kv_layers).all(|i| matches!(native.layer_kv_config(i).1, 128 | 256))
        {
            for cache in [Fp8, Turbo8, Turbo4, Turbo3] {
                engine.kvcache_dtype = cache;
                ranges.push(
                    Self::new(&engine, config, dtype)
                        .desktop_kv_steps(budget, engine.mamba_fraction),
                );
            }
        }
        ranges
    }

    #[cfg(feature = "metal")]
    fn desktop_kv_steps(&self, budget: u64, mamba_fraction: Option<f32>) -> DesktopKVRange {
        let (bytes, _) =
            self.cache_budgets(budget, &self.compute_workspace_budget(), mamba_fraction);
        let auto_tokens = self
            .plan_allocation(bytes, 1)
            .map_or(0, |plan| plan.max_kv_cache_tokens);
        let steps = auto_tokens / DESKTOP_KV_STEP;
        let mut max_steps = steps + steps * 3 / 10;
        // Neutrino2 cannot reuse prefixes and only allocates active contexts.
        if self.neutrino2 {
            max_steps = max_steps.min(self.config_model_len / DESKTOP_KV_STEP);
        }
        DesktopKVRange {
            dtype: self.kvcache_dtype.to_string(),
            auto_tokens,
            context_tokens: self.config_model_len,
            recommended_tokens: steps.min(max_steps) * DESKTOP_KV_STEP,
            max_tokens: max_steps * DESKTOP_KV_STEP,
            step_bytes: self.calculate_required_memory(1, DESKTOP_KV_STEP),
        }
    }

    /// Query available GPU memory for a single device (platform-aware)
    /// Returns usable memory AFTER applying kv_fraction (reserved memory check is done post-allocation)
    #[cfg(feature = "cuda")]
    pub fn get_rank_available_memory(&self, device_id: usize) -> Result<u64> {
        use candle_core::backend::BackendDevice;
        use candle_core::cuda_backend::cudarc::driver::sys;
        use candle_core::cuda_backend::CudaDevice;

        // Create a CUDA context for that device
        let _ = CudaDevice::new(device_id)?;

        unsafe {
            let mut free: usize = 0;
            let mut total: usize = 0;

            sys::lib()
                .cuMemGetInfo_v2(&mut free as *mut usize, &mut total as *mut usize)
                .result()
                .map_err(|e| candle_core::Error::Msg(format!("cuMemGetInfo_v2 failed: {e:?}")))?;

            // Apply kv_fraction only - reserved memory check is done post-allocation
            let usable = (free as f64 * self.kv_fraction) as u64;

            crate::log_warn!(
                "GPU {}: total {:.2} GB, free {:.2} GB, kv_fraction {:.0}%, Max usable cache budget {:.2} GB",
                device_id,
                total as f64 / SIZE_IN_GB,
                free as f64 / SIZE_IN_GB,
                self.kv_fraction * 100.0,
                usable as f64 / SIZE_IN_GB
            );

            Ok(usable)
        }
    }

    /// Query raw free GPU memory for a single device, before applying
    /// `kv_fraction`. This is the budget available to runtime allocations after
    /// the physical KV pool has been planned.
    #[cfg(feature = "cuda")]
    pub fn get_rank_free_memory(&self, device_id: usize) -> Result<u64> {
        use candle_core::backend::BackendDevice;
        use candle_core::cuda_backend::cudarc::driver::sys;
        use candle_core::cuda_backend::CudaDevice;

        let _ = CudaDevice::new(device_id)?;
        unsafe {
            let mut free: usize = 0;
            let mut total: usize = 0;
            sys::lib()
                .cuMemGetInfo_v2(&mut free as *mut usize, &mut total as *mut usize)
                .result()
                .map_err(|e| candle_core::Error::Msg(format!("cuMemGetInfo_v2 failed: {e:?}")))?;
            Ok(free as u64)
        }
    }

    /// Query available GPU memory for a single device (non-CUDA platforms)
    #[cfg(not(feature = "cuda"))]
    pub fn get_rank_available_memory(&self, _device_id: usize) -> Result<u64> {
        let avail_mem = self.get_rank_free_memory(_device_id)?;

        // Apply kv_fraction only - reserved memory check is done post-allocation
        let usable = (avail_mem as f64 * self.kv_fraction) as u64;

        crate::log_warn!(
            "Memory: available {:.2} GB, kv_fraction {:.0}%, Max usable cache budget {:.2} GB",
            avail_mem as f64 / SIZE_IN_GB,
            self.kv_fraction * 100.0,
            usable as f64 / SIZE_IN_GB
        );

        Ok(usable)
    }

    /// Query raw free memory on a single non-CUDA device.
    #[cfg(not(feature = "cuda"))]
    pub fn get_rank_free_memory(&self, _device_id: usize) -> Result<u64> {
        use sysinfo::System;

        let mut sys = System::new_all();
        sys.refresh_all();

        #[cfg(feature = "metal")]
        let avail_mem = {
            let device = metal::Device::system_default().expect("No Metal device found");
            let max_mem = device.recommended_max_working_set_size();
            let alloc_mem = device.current_allocated_size();
            metal_available_bytes(
                sys.available_memory(),
                max_mem.saturating_sub(alloc_mem),
                crate::models::layers::moe_offload::disk::requested(),
            )
        };

        #[cfg(not(feature = "metal"))]
        let avail_mem = sys.available_memory();

        Ok(avail_mem)
    }

    /// Query available GPU memory across all given device_ids
    /// Returns the MINIMUM usable memory across all devices
    pub fn get_available_memory(&self, device_ids: &[usize]) -> Result<u64> {
        let mut min_memory: Option<u64> = None;

        for &device_id in device_ids {
            let mem = self.get_rank_available_memory(device_id)?;
            min_memory = Some(min_memory.map_or(mem, |m| std::cmp::min(m, mem)));
        }

        min_memory.ok_or_else(|| candle_core::Error::msg("No device IDs provided"))
    }

    /// Return the minimum raw free memory across ranks.
    pub fn get_free_memory(&self, device_ids: &[usize]) -> Result<u64> {
        let mut min_memory: Option<u64> = None;

        for &device_id in device_ids {
            let mem = self.get_rank_free_memory(device_id)?;
            min_memory = Some(min_memory.map_or(mem, |m| std::cmp::min(m, mem)));
        }

        min_memory.ok_or_else(|| candle_core::Error::msg("No device IDs provided"))
    }

    /// Auto-decide optimal (max_num_seqs, max_model_len) within memory budget.
    ///
    /// When total KV tokens <= config_model_len, use all tokens as max_model_len
    /// with max_num_seqs=1 (maximize context for a single sequence).
    /// When total KV tokens > config_model_len, use the candidate list to pick
    /// how many concurrent sequences to support at various context lengths.
    fn auto_decide_params(
        &self,
        available_memory: u64,
    ) -> std::result::Result<(usize, usize), KVCacheError> {
        let per_block = self.per_block_bytes();
        let total_blocks = available_memory as usize / per_block;
        let total_tokens = total_blocks * self.block_size;

        if total_blocks == 0 {
            return Err(KVCacheError::InsufficientGpuMemory {
                available_mb: available_memory as f64 / SIZE_IN_MB,
                required_mb: per_block as f64 / SIZE_IN_MB,
                reserved_mb: CUDA_RESERVED_BYTES as f64 / SIZE_IN_MB,
            });
        }

        if total_tokens <= self.config_model_len {
            // The physical pool is shared by all requests. If the caller asked
            // for concurrency, reserve an equal context budget per request
            // instead of silently picking a one-sequence full-context plan.
            let requested = self.user_max_num_seqs.unwrap_or(1).max(1);
            if requested > 1 {
                return Ok((requested, (total_tokens / requested).max(1)));
            }
            return Ok((1, total_tokens));
        }

        // More KV capacity than one full context — use candidates to decide
        // how many concurrent sequences to support.
        let candidates = [
            self.config_model_len,
            self.config_model_len / 2,
            self.config_model_len / 4,
            self.config_model_len / 8,
            16 * 1024,
            8 * 1024,
            4 * 1024,
            1024,
        ];

        for &max_len in candidates.iter() {
            if max_len == 0 {
                continue;
            }
            let blocks_per_seq = (max_len + self.block_size - 1) / self.block_size;
            if total_blocks >= blocks_per_seq {
                let max_possible_seqs = total_blocks / blocks_per_seq;
                let max_seqs = std::cmp::min(
                    max_possible_seqs,
                    self.user_max_num_seqs.unwrap_or(8).max(1),
                );
                return Ok((max_seqs, max_len));
            }
        }

        // Should not reach here since total_tokens > config_model_len,
        // but handle gracefully.
        Ok((1, total_tokens))
    }

    /// Calculate allocation plan given the minimum available memory across ranks
    /// This is the main entry point - call AFTER collecting all rank memory reports
    #[allow(unused)]
    pub fn plan_allocation(
        &self,
        min_available_memory: u64,
        num_shards: usize,
    ) -> std::result::Result<KVCacheAllocation, KVCacheError> {
        let per_block = self.per_block_bytes();
        if per_block == 0 {
            return Err(KVCacheError::InvalidConfiguration {
                message: format!(
                    "Invalid KVCache block size: per_block=0 (num_kv_heads={}, num_shards={}, head_dim={}, block_size={}, dtype_size={}, num_kv_layers={})",
                    self.num_kv_heads,
                    self.num_shards,
                    self.head_dim,
                    self.block_size,
                    self.dtype_size,
                    self.num_kv_layers
                ),
            });
        }

        // Feed the exact pool budget through Auto's request planner. Pinning
        // max_model_len instead would tie prefix capacity to one context.
        #[cfg(feature = "metal")]
        let min_available_memory = if let Some(tokens) = self.desktop_kv_tokens {
            if tokens == 0
                || tokens % DESKTOP_KV_STEP != 0
                || tokens % self.block_size != 0
                || (self.neutrino2 && tokens > self.config_model_len)
            {
                return Err(KVCacheError::InvalidConfiguration {
                    message: format!("Invalid desktop KV pool size: {tokens} tokens"),
                });
            }
            let required = (tokens / self.block_size).saturating_mul(per_block) as u64;
            if required > min_available_memory {
                return Err(KVCacheError::InsufficientGpuMemory {
                    available_mb: min_available_memory as f64 / SIZE_IN_MB,
                    required_mb: required as f64 / SIZE_IN_MB,
                    reserved_mb: 0.0,
                });
            }
            required
        } else {
            min_available_memory
        };

        let (max_num_seqs, max_model_len) = if let (Some(max_num_seqs), Some(max_model_len)) =
            (self.user_max_num_seqs, self.user_max_model_len)
        {
            let required_bytes = self.calculate_required_memory(max_num_seqs, max_model_len);
            if required_bytes as u64 > min_available_memory {
                return Err(KVCacheError::InsufficientGpuMemory {
                    available_mb: min_available_memory as f64 / SIZE_IN_MB,
                    required_mb: required_bytes as f64 / SIZE_IN_MB,
                    reserved_mb: CUDA_RESERVED_BYTES as f64 / SIZE_IN_MB,
                });
            }
            (max_num_seqs, max_model_len)
        } else {
            self.auto_decide_params(min_available_memory)?
        };

        // The KV pool is a physical token budget shared by all requests. The
        // request preallocation limit is not a request-count-times-context
        // reservation: a request consumes blocks only for its actual tokens.
        let mut num_gpu_blocks = min_available_memory as usize / per_block;
        if self.neutrino2 {
            num_gpu_blocks = num_gpu_blocks
                .min(max_num_seqs.saturating_mul(max_model_len.div_ceil(self.block_size)));
        }

        // When the user pins the context length, spending the whole budget on
        // KV leaves the GPU short of memory for activations; on unified-memory
        // Macs that measurably slows both prefill and decode. Keep enough
        // blocks for the configured requests plus prefix-cache headroom.
        #[cfg(feature = "metal")]
        if self.user_max_model_len.is_some() {
            let blocks_per_seq = max_model_len.div_ceil(self.block_size.max(1));
            let active = max_num_seqs.saturating_mul(blocks_per_seq).max(1);
            let multiplier = std::env::var("XINFER_KV_BLOCK_MULTIPLIER")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(2);
            let capped = active.saturating_mul(multiplier.max(1));
            if capped < num_gpu_blocks {
                crate::log_info!(
                    "Capping KV-cache to {} blocks ({} tokens) for max_model_len {}; \
                     the rest of the budget is left for activations",
                    capped,
                    capped * self.block_size,
                    max_model_len
                );
                num_gpu_blocks = capped;
            }
        }

        if num_gpu_blocks == 0 {
            return Err(KVCacheError::InsufficientGpuMemory {
                available_mb: min_available_memory as f64 / SIZE_IN_MB,
                required_mb: per_block as f64 / SIZE_IN_MB,
                reserved_mb: CUDA_RESERVED_BYTES as f64 / SIZE_IN_MB,
            });
        }

        // Total KV-cache token capacity (shared pool for all configured requests).
        let max_kv_cache_tokens = num_gpu_blocks * self.block_size;
        let kvcache_memory_bytes = num_gpu_blocks * per_block;

        // Per-step scheduling budget is computed later in `plan()` once
        // `max_num_seqs` is finalized (including hybrid mamba clamping).
        let max_num_batched_tokens = 0;

        // CPU blocks for swap
        #[cfg(feature = "cuda")]
        let num_cpu_blocks = (num_gpu_blocks as f32 * self.cpu_mem_fold) as usize;
        #[cfg(not(feature = "cuda"))]
        let num_cpu_blocks = 1;

        // Final validation
        if num_gpu_blocks == 0 || max_num_seqs == 0 {
            return Err(KVCacheError::InsufficientGpuMemory {
                available_mb: min_available_memory as f64 / SIZE_IN_MB,
                required_mb: per_block as f64 / SIZE_IN_MB,
                reserved_mb: CUDA_RESERVED_BYTES as f64 / SIZE_IN_MB,
            });
        }

        let allocation = KVCacheAllocation {
            num_gpu_blocks,
            num_cpu_blocks,
            max_num_seqs,
            max_model_len,
            kvcache_memory_bytes,
            max_num_batched_tokens,
            max_kv_cache_tokens,
        };

        crate::log_warn!(
            "KVCache Allocation: {} GPU blocks ({:.2} GB x {}), max KV-cache tokens {} ({}k bytes per token), scheduling limits [{} seqs x {} tokens]",
            num_gpu_blocks,
            kvcache_memory_bytes as f64 / SIZE_IN_GB,
            num_shards,
            max_kv_cache_tokens,
            per_block / 1024 / self.block_size,
            max_num_seqs,
            max_model_len
        );

        Ok(allocation)
    }

    /// Apply allocation result to EngineConfig
    pub fn apply_to_config(&self, allocation: &KVCacheAllocation, econfig: &mut EngineConfig) {
        econfig.num_blocks = allocation.num_gpu_blocks;
        econfig.max_num_seqs = allocation.max_num_seqs;
        econfig.max_model_len = Some(allocation.max_model_len);
        econfig.kvcache_memory_bytes = allocation.kvcache_memory_bytes;
        econfig.max_kv_cache_tokens = allocation.max_kv_cache_tokens;
        econfig.max_num_batched_tokens = allocation.max_num_batched_tokens;
    }

    /// Check if auto-decide mode is needed
    pub fn needs_auto_decide(&self) -> bool {
        self.user_max_model_len.is_none()
    }

    //==========================================================================
    // Tensor Allocation Methods
    //==========================================================================

    /// Keep the Agent's cache controls in sync with the allocation checks.
    pub(crate) fn supports_q8_0(&self, device: &Device, pd: bool) -> bool {
        #[cfg(feature = "cuda")]
        let cuda = device.is_cuda()
            && (self.neutrino2
                || (self.cuda_q8
                    && device
                        .as_cuda_device()
                        .ok()
                        .and_then(|d| attention_rs::cuda_utils::sm_version(d))
                        .unwrap_or(0)
                        >= 80));
        #[cfg(not(feature = "cuda"))]
        let cuda = false;
        (device.is_metal() || cuda) && !pd && self.supports_q8_0_layout()
    }

    fn supports_q8_0_layout(&self) -> bool {
        self.kv_backend.is_flash()
            && self.num_kv_layers > 0
            && (0..self.num_kv_layers).all(|idx| {
                let (_, _, d) = self.layer_flash_key_value_block_shape(idx);
                (32..=256).contains(&d) && d % 32 == 0
            })
    }

    /// Initialize KV cache tensors on GPU and CPU.
    ///
    /// Returns first-class [`GpuKvCache`] / [`CpuKvCache`] backends
    /// (Flash, Mla, or DeepSeekV4 hybrid pages).
    pub fn init_kv_cache(
        &self,
        allocation: &KVCacheAllocation,
        dtype: DType,
        device: &Device,
        pd_config: Option<&crate::transfer::PdConfig>,
    ) -> Result<(crate::utils::GpuKvCache, crate::utils::CpuKvCache)> {
        use crate::utils::{CpuKvCache, GpuKvCache, KvCacheBackend};

        if self.kv_backend.is_deepseek_v4() {
            return Ok((
                GpuKvCache::DeepSeekV4(self.num_hidden_layers),
                CpuKvCache::DeepSeekV4,
            ));
        }
        let num_gpu_blocks = allocation.num_gpu_blocks;
        let num_cpu_blocks = allocation.num_cpu_blocks;

        #[cfg(not(feature = "cuda"))]
        let sync_alloc = true;

        #[allow(unused)]
        #[cfg(feature = "cuda")]
        let sync_alloc = if let Some(p_cfg) = pd_config {
            matches!(p_cfg.role, crate::transfer::PdRole::Server)
        } else {
            false
        };

        #[cfg(not(feature = "cuda"))]
        let _ = pd_config;

        #[cfg(all(feature = "flashattn", not(feature = "flashinfer"), feature = "cuda"))]
        if self.kvcache_dtype.is_fp8_keys() {
            let sm = device
                .as_cuda_device()
                .ok()
                .and_then(|d| attention_rs::cuda_utils::sm_version(d))
                .unwrap_or(0);
            if sm != 90 {
                tracing::warn!(
                    "FP8 KV cache with FlashAttention requires SM90 (Hopper), \
                     detected SM{sm}. Will fall back to native flash kernels.",
                    sm = sm,
                );
            }
        }

        let q8 = self.kvcache_dtype == crate::utils::config::KvCacheDtype::Q8_0;
        if q8 && !self.supports_q8_0(device, pd_config.is_some()) {
            candle_core::bail!("Q8_0 KV requires CUDA Neutrino2, local SM80+ GGUF (BF16 8:1 GQA for Qwen4), or Metal flash attention with head dimensions divisible by 32 up to 256");
        }
        let cache_dtype = if self.kvcache_dtype.is_fp8_keys() || q8 {
            DType::U8
        } else {
            dtype
        };
        if self.kvcache_dtype.is_turboquant() {
            crate::log_warn!(
                "TurboQuant mode: {:?}, standard cache dtype {:?} (dummy for turbo4/turbo3)",
                self.kvcache_dtype,
                cache_dtype
            );
        } else {
            crate::log_warn!(
                "KV cache dtype: {:?}, cache dtype {:?}, backend {:?}",
                self.kvcache_dtype,
                cache_dtype,
                self.kv_backend
            );
        }

        if self.kv_backend == KvCacheBackend::Mla {
            // MLA cache: (ckv_cache, kpe_cache) per layer
            let mut gpu_cache = Vec::new();
            let mut cpu_cache = Vec::new();
            for _ in 0..self.num_kv_layers {
                let ckv_blocks = Tensor::empty(
                    (num_gpu_blocks, self.block_size, 1, self.mla_kv_lora_rank),
                    cache_dtype,
                    device,
                    Some(sync_alloc),
                )?;
                let kpe_blocks = Tensor::empty(
                    (
                        num_gpu_blocks,
                        self.block_size,
                        1,
                        self.mla_qk_rope_head_dim,
                    ),
                    cache_dtype,
                    device,
                    Some(sync_alloc),
                )?;
                gpu_cache.push((ckv_blocks, kpe_blocks));
            }
            for _ in 0..self.num_kv_layers {
                let ckv_blocks = Tensor::zeros(
                    (num_cpu_blocks, self.block_size, 1, self.mla_kv_lora_rank),
                    cache_dtype,
                    &Device::Cpu,
                )?;
                let kpe_blocks = Tensor::zeros(
                    (
                        num_cpu_blocks,
                        self.block_size,
                        1,
                        self.mla_qk_rope_head_dim,
                    ),
                    cache_dtype,
                    &Device::Cpu,
                )?;
                cpu_cache.push((ckv_blocks, kpe_blocks));
            }
            return Ok((GpuKvCache::Mla(gpu_cache), CpuKvCache::Mla(cpu_cache)));
        }

        // Flash path — rest of the original init_kv_cache body continues below
        // by falling through... we'll replace the else branch structure.
        let (gpu_cache, cpu_cache) = self.init_flash_kv_cache(
            num_gpu_blocks,
            num_cpu_blocks,
            cache_dtype,
            device,
            sync_alloc,
        )?;
        Ok((GpuKvCache::Flash(gpu_cache), CpuKvCache::Flash(cpu_cache)))
    }

    fn init_flash_kv_cache(
        &self,
        num_gpu_blocks: usize,
        num_cpu_blocks: usize,
        cache_dtype: DType,
        device: &Device,
        sync_alloc: bool,
    ) -> Result<(Vec<(Tensor, Tensor)>, Vec<(Tensor, Tensor)>)> {
        if cfg!(feature = "flash")
            || cfg!(feature = "flashinfer")
            || cfg!(feature = "flashattn")
            || cfg!(feature = "metal")
        {
            // For turbo4/turbo3, the standard K/V cache is unused — all data lives
            // in TQ buffers. Allocate 1-block dummies so Option<Tensor> remains Some
            // (the forward path checks is_some to trigger store dispatch).
            let tq_full = matches!(
                self.kvcache_dtype,
                crate::utils::config::KvCacheDtype::Turbo4
                    | crate::utils::config::KvCacheDtype::Turbo3
            );
            let std_gpu_blocks = if tq_full { 1 } else { num_gpu_blocks };
            let std_cpu_blocks = if tq_full { 1 } else { num_cpu_blocks };

            let mut gpu_cache = Vec::new();
            let mut cpu_cache = Vec::new();
            for layer_idx in 0..self.num_kv_layers {
                let (_, kv_heads, hd) = self.layer_flash_key_value_block_shape(layer_idx);
                let hd = if self.kvcache_dtype == crate::utils::config::KvCacheDtype::Q8_0 {
                    hd / 32 * 34
                } else {
                    hd
                };
                let key_blocks = Tensor::empty(
                    (std_gpu_blocks, self.block_size, kv_heads, hd),
                    cache_dtype,
                    device,
                    Some(sync_alloc),
                )?;
                let value_blocks = Tensor::empty(
                    (std_gpu_blocks, self.block_size, kv_heads, hd),
                    cache_dtype,
                    device,
                    Some(sync_alloc),
                )?;
                gpu_cache.push((key_blocks, value_blocks));
            }
            for layer_idx in 0..self.num_kv_layers {
                let (_, kv_heads, hd) = self.layer_flash_key_value_block_shape(layer_idx);
                let hd = if self.kvcache_dtype == crate::utils::config::KvCacheDtype::Q8_0 {
                    hd / 32 * 34
                } else {
                    hd
                };
                let key_blocks = Tensor::zeros(
                    (std_cpu_blocks, self.block_size, kv_heads, hd),
                    cache_dtype,
                    &Device::Cpu,
                )?;
                let value_blocks = Tensor::zeros(
                    (std_cpu_blocks, self.block_size, kv_heads, hd),
                    cache_dtype,
                    &Device::Cpu,
                )?;
                cpu_cache.push((key_blocks, value_blocks));
            }

            if self.kvcache_dtype.is_turboquant() {
                self.init_turboquant_cache(num_gpu_blocks, device, sync_alloc)?;
            }

            Ok((gpu_cache, cpu_cache))
        } else {
            let mut gpu_cache = Vec::new();
            let mut cpu_cache = Vec::new();
            for layer_idx in 0..self.num_kv_layers {
                let kshape = self.layer_key_block_shape(layer_idx, cache_dtype);
                let vshape = self.layer_value_block_shape(layer_idx);
                let key_blocks = Tensor::empty(
                    (num_gpu_blocks, kshape.0, kshape.1, kshape.2, kshape.3),
                    cache_dtype,
                    device,
                    Some(sync_alloc),
                )?;
                let value_blocks = Tensor::empty(
                    (num_gpu_blocks, vshape.0, vshape.1, vshape.2),
                    cache_dtype,
                    device,
                    Some(sync_alloc),
                )?;
                gpu_cache.push((key_blocks, value_blocks));
            }
            for layer_idx in 0..self.num_kv_layers {
                let kshape = self.layer_key_block_shape(layer_idx, cache_dtype);
                let vshape = self.layer_value_block_shape(layer_idx);
                let key_blocks = Tensor::zeros(
                    (num_cpu_blocks, kshape.0, kshape.1, kshape.2, kshape.3),
                    cache_dtype,
                    &Device::Cpu,
                )?;
                let value_blocks = Tensor::zeros(
                    (num_cpu_blocks, vshape.0, vshape.1, vshape.2),
                    cache_dtype,
                    &Device::Cpu,
                )?;
                cpu_cache.push((key_blocks, value_blocks));
            }
            Ok((gpu_cache, cpu_cache))
        }
    }

    fn init_turboquant_cache(
        &self,
        num_gpu_blocks: usize,
        device: &Device,
        sync_alloc: bool,
    ) -> candle_core::Result<()> {
        use crate::utils::config::KvCacheDtype;

        let tq_mode = match self.kvcache_dtype {
            KvCacheDtype::Turbo8 => attention_rs::TurboquantMode::Turbo8,
            KvCacheDtype::Turbo4 => attention_rs::TurboquantMode::Turbo4,
            KvCacheDtype::Turbo3 => attention_rs::TurboquantMode::Turbo3,
            _ => return Ok(()),
        };

        let mut tq_layers = Vec::new();
        for layer_idx in 0..self.num_kv_layers {
            let (_, kv_heads, hd) = self.layer_flash_key_value_block_shape(layer_idx);
            let bs = self.block_size;

            let v_absmax = Tensor::empty(
                (num_gpu_blocks, bs, kv_heads),
                candle_core::DType::F32,
                device,
                Some(sync_alloc),
            )?;
            let v_quant = Tensor::empty(
                (num_gpu_blocks, bs, kv_heads, hd / 2),
                candle_core::DType::U8,
                device,
                Some(sync_alloc),
            )?;

            let (k_absmax, k_quant) = match tq_mode {
                attention_rs::TurboquantMode::Turbo4 => {
                    let ka = Tensor::empty(
                        (num_gpu_blocks, bs, kv_heads),
                        candle_core::DType::F32,
                        device,
                        Some(sync_alloc),
                    )?;
                    let kq = Tensor::empty(
                        (num_gpu_blocks, bs, kv_heads, hd / 2),
                        candle_core::DType::U8,
                        device,
                        Some(sync_alloc),
                    )?;
                    (Some(ka), Some(kq))
                }
                attention_rs::TurboquantMode::Turbo3 => {
                    let ka = Tensor::empty(
                        (num_gpu_blocks, bs, kv_heads),
                        candle_core::DType::F32,
                        device,
                        Some(sync_alloc),
                    )?;
                    let k_bytes_per_head = (hd * 3 + 7) / 8;
                    let kq = Tensor::empty(
                        (num_gpu_blocks, bs, kv_heads, k_bytes_per_head),
                        candle_core::DType::U8,
                        device,
                        Some(sync_alloc),
                    )?;
                    (Some(ka), Some(kq))
                }
                _ => (None, None),
            };

            tq_layers.push(attention_rs::TurboquantLayerCache {
                k_absmax,
                k_quant,
                v_absmax,
                v_quant,
            });
        }

        crate::log_warn!(
            "Initialized TurboQuant {} cache: {} layers, {} blocks",
            self.kvcache_dtype,
            self.num_kv_layers,
            num_gpu_blocks,
        );
        attention_rs::init_turboquant_cache(tq_mode, tq_layers, self.block_size);
        Ok(())
    }

    /// Allocate CPU-side TQ buffers for swap. Returns None if not TQ mode.
    pub fn init_cpu_tq_cache(
        &self,
        num_cpu_blocks: usize,
    ) -> candle_core::Result<Option<Vec<crate::core::runner::CpuTqLayerCache>>> {
        use crate::utils::config::KvCacheDtype;
        let tq_mode = match self.kvcache_dtype {
            KvCacheDtype::Turbo8 => attention_rs::TurboquantMode::Turbo8,
            KvCacheDtype::Turbo4 => attention_rs::TurboquantMode::Turbo4,
            KvCacheDtype::Turbo3 => attention_rs::TurboquantMode::Turbo3,
            _ => return Ok(None),
        };

        if num_cpu_blocks == 0 {
            return Ok(None);
        }

        let mut cpu_tq = Vec::new();
        for layer_idx in 0..self.num_kv_layers {
            let (_, kv_heads, hd) = self.layer_flash_key_value_block_shape(layer_idx);
            let bs = self.block_size;

            let v_absmax = Tensor::zeros(
                (num_cpu_blocks, bs, kv_heads),
                candle_core::DType::F32,
                &Device::Cpu,
            )?;
            let v_quant = Tensor::zeros(
                (num_cpu_blocks, bs, kv_heads, hd / 2),
                candle_core::DType::U8,
                &Device::Cpu,
            )?;

            let (k_absmax, k_quant) = match tq_mode {
                attention_rs::TurboquantMode::Turbo4 => {
                    let ka = Tensor::zeros(
                        (num_cpu_blocks, bs, kv_heads),
                        candle_core::DType::F32,
                        &Device::Cpu,
                    )?;
                    let kq = Tensor::zeros(
                        (num_cpu_blocks, bs, kv_heads, hd / 2),
                        candle_core::DType::U8,
                        &Device::Cpu,
                    )?;
                    (Some(ka), Some(kq))
                }
                attention_rs::TurboquantMode::Turbo3 => {
                    let ka = Tensor::zeros(
                        (num_cpu_blocks, bs, kv_heads),
                        candle_core::DType::F32,
                        &Device::Cpu,
                    )?;
                    let k_bytes_per_head = (hd * 3 + 7) / 8;
                    let kq = Tensor::zeros(
                        (num_cpu_blocks, bs, kv_heads, k_bytes_per_head),
                        candle_core::DType::U8,
                        &Device::Cpu,
                    )?;
                    (Some(ka), Some(kq))
                }
                _ => (None, None),
            };

            cpu_tq.push(crate::core::runner::CpuTqLayerCache {
                k_absmax,
                k_quant,
                v_absmax,
                v_quant,
            });
        }

        crate::log_warn!(
            "Initialized CPU TurboQuant {} swap cache: {} layers, {} blocks",
            self.kvcache_dtype,
            self.num_kv_layers,
            num_cpu_blocks,
        );
        Ok(Some(cpu_tq))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_slot_includes_fp32_convolution_and_recurrent_state() {
        let mut model: Config = serde_json::from_value(serde_json::json!({
            "architectures": ["Qwen3_5ForCausalLM"], "num_attention_heads": 16,
            "num_key_value_heads": 4, "max_position_embeddings": 32768,
            "hidden_size": 2048, "num_hidden_layers": 32, "rms_norm_eps": 1e-6,
            "hidden_act": "silu"
        }))
        .unwrap();
        model.extra_config_json = Some(
            serde_json::json!({
                "full_attention_interval": 4, "linear_num_key_heads": 16,
                "linear_num_value_heads": 32
            })
            .to_string(),
        );
        let engine = EngineConfig {
            block_size: 32,
            num_shards: Some(1),
            ..Default::default()
        };
        let allocator = KVCacheAllocator::new(&engine, &model, DType::F16);
        assert_eq!(
            allocator.hybrid_mamba_slot_bytes,
            Some(24 * (8192 * 3 + 32 * 128 * 128) * 4)
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn desktop_cache_range_rounds_down_shared_pool_after_workspace() {
        let model: Config = serde_json::from_value(serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "num_attention_heads": 16,
            "num_key_value_heads": 4, "max_position_embeddings": 10000,
            "hidden_size": 2048, "num_hidden_layers": 8, "rms_norm_eps": 1e-6,
            "hidden_act": "silu"
        }))
        .unwrap();
        let engine = EngineConfig {
            block_size: 32,
            num_shards: Some(1),
            ..Default::default()
        };
        let mut allocator = KVCacheAllocator::new(&engine, &model, DType::F16);
        let workspace = allocator.compute_workspace_budget().total_bytes;
        let step = 4096 * 8 * 4 * 128 * 2 * 2;
        let check = |allocator: &KVCacheAllocator, budget, recommended: usize, max: usize| {
            let preview = allocator.desktop_kv_steps(budget, None);
            assert_eq!(preview.step_bytes, step);
            assert_eq!(preview.recommended_tokens, recommended * 4096);
            assert_eq!(preview.max_tokens, max * 4096);
            preview.auto_tokens
        };
        let budget = |n: u64| workspace + n * step as u64;
        assert_eq!(check(&allocator, 0, 0, 0), 0);
        assert_eq!(check(&allocator, budget(2) - 1, 1, 1), 8192 - 32);
        assert_eq!(check(&allocator, budget(2), 2, 2), 8192);
        assert_eq!(check(&allocator, budget(3), 3, 3), 12288);
        allocator.config_model_len = 12 * 4096 + 4095;
        check(&allocator, budget(3), 3, 3);
        check(&allocator, budget(4), 4, 5);
        check(&allocator, budget(9), 9, 11);
        check(&allocator, budget(10), 10, 13);
        allocator.config_model_len = 64 * 4096;
        check(&allocator, budget(10), 10, 13);
        check(&allocator, budget(21), 21, 27);
        allocator.hybrid_mamba_slot_bytes = Some(2 * step);
        assert_eq!(check(&allocator, budget(2), 0, 0), 0);
        assert_eq!(check(&allocator, budget(3), 1, 1), 4096);
        assert_eq!(
            allocator.desktop_kv_steps(budget(3), Some(0.0)).auto_tokens,
            12288
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn desktop_custom_pool_preserves_request_limit_and_checks_post_load_memory() {
        let model: Config = serde_json::from_value(serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "num_attention_heads": 16,
            "num_key_value_heads": 4, "max_position_embeddings": 262144,
            "hidden_size": 2048, "num_hidden_layers": 8, "rms_norm_eps": 1e-6,
            "hidden_act": "silu"
        }))
        .unwrap();
        let mut engine = EngineConfig {
            block_size: 32,
            num_shards: Some(1),
            max_num_seqs: 1,
            kvcache_dtype: KvCacheDtype::Turbo3,
            ..Default::default()
        };
        let auto = KVCacheAllocator::new(&engine, &model, DType::F16);
        let bytes = |tokens: usize| (tokens / 32 * auto.per_block_bytes()) as u64;
        let preview = auto.desktop_kv_steps(
            auto.compute_workspace_budget().total_bytes + bytes(412960),
            None,
        );
        assert_eq!(preview.context_tokens, 262144);
        assert_eq!(preview.auto_tokens, 412960);
        assert_eq!(preview.recommended_tokens, 409600);
        assert_eq!(preview.max_tokens, 532480);
        for tokens in [4096, preview.recommended_tokens, preview.max_tokens] {
            engine.desktop_kv_tokens = Some(tokens);
            let allocator = KVCacheAllocator::new(&engine, &model, DType::F16);
            let plan = allocator.plan_allocation(bytes(600000), 1).unwrap();
            assert_eq!(plan.max_kv_cache_tokens, tokens);
            assert_eq!(plan.max_model_len, tokens.min(preview.context_tokens));
            assert_eq!(plan.kvcache_memory_bytes as u64, bytes(tokens));
            assert!(allocator.plan_allocation(bytes(tokens) - 1, 1).is_err());
        }
        for invalid in [0, 4097, 8192 - 32] {
            engine.desktop_kv_tokens = Some(invalid);
            let allocator = KVCacheAllocator::new(&engine, &model, DType::F16);
            assert!(allocator.plan_allocation(bytes(600000), 1).is_err());
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn desktop_cache_types_follow_metal_layout_and_model_format() {
        let mut model: Config = serde_json::from_value(serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "num_attention_heads": 16,
            "num_key_value_heads": 4, "max_position_embeddings": 131072,
            "hidden_size": 2048, "num_hidden_layers": 8, "rms_norm_eps": 1e-6,
            "hidden_act": "silu"
        }))
        .unwrap();
        let engine = EngineConfig {
            block_size: 32,
            num_shards: Some(1),
            ..Default::default()
        };
        let step = 4096 * 8 * 4 * 128 * 2 * 2;
        let options =
            KVCacheAllocator::desktop_kv_options(&engine, &model, DType::F16, 1 << 30, true);
        let sizes: Vec<_> = options
            .iter()
            .map(|r| (r.dtype.as_str(), r.step_bytes))
            .collect();
        let rows = 4096 * 8 * 4;
        assert_eq!(
            sizes,
            [
                ("q8_0", rows * 4 * 34 * 2),
                ("auto", step),
                ("fp8", rows * 256),
                ("turbo8", rows * (256 + 64 + 4)),
                ("turbo4", rows * (128 + 8)),
                ("turbo3", rows * (48 + 64 + 8))
            ]
        );
        let other =
            KVCacheAllocator::desktop_kv_options(&engine, &model, DType::F16, 1 << 30, false);
        assert_eq!(other[0].dtype, "auto");
        assert!(options[0].recommended_tokens > other[0].recommended_tokens);
        model.head_dim = Some(64);
        let options =
            KVCacheAllocator::desktop_kv_options(&engine, &model, DType::F16, 1 << 30, true);
        assert_eq!(options.len(), 2);
        assert_eq!(options[0].dtype, "q8_0");
        model.head_dim = Some(80);
        let options =
            KVCacheAllocator::desktop_kv_options(&engine, &model, DType::F16, 1 << 30, true);
        assert_eq!(options.len(), 1);
        assert_eq!(options[0].dtype, "auto");
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_qsa_workspace_tracks_packed_rows_and_topk() {
        let mut model: Config = serde_json::from_value(serde_json::json!({
            "architectures": ["Qwen4ForCausalLM"], "num_attention_heads": 16,
            "num_key_value_heads": 4, "max_position_embeddings": 131072,
            "hidden_size": 2048, "num_hidden_layers": 1, "rms_norm_eps": 1e-6,
            "hidden_act": "silu"
        }))
        .unwrap();
        model.extra_config_json = Some(r#"{"layers_block_type":["qwen_sparse_attention"]}"#.into());
        let mut engine = EngineConfig {
            prefill_chunk_size: 16384, // Metal uses 8192 rows
            block_size: 32,
            ..Default::default()
        };
        let allocator = KVCacheAllocator::new(&engine, &model, DType::F16);
        let options =
            KVCacheAllocator::desktop_kv_options(&engine, &model, DType::F16, 1 << 30, true);
        assert_eq!(
            options.iter().map(|r| r.dtype.as_str()).collect::<Vec<_>>(),
            ["q8_0", "auto"]
        );
        let budget = allocator.compute_workspace_budget();
        assert_eq!(budget.qsa_workspace_bytes, 48 << 20);
        assert_eq!(
            allocator.fixed_workspace_bytes(&budget),
            MIN_ACTIVATION_RESERVE_BYTES + (16 << 20)
        );
        assert_eq!(
            allocator.prefill_bytes_per_token(&budget),
            2 * 2048 * 2 + 512 * 8
        );
        let two_chunks = allocator.runtime_reserve_bytes(2, 131072);
        assert_eq!(
            two_chunks,
            MIN_ACTIVATION_RESERVE_BYTES + (16 << 20) + 2 * (96 << 20)
        );
        assert_eq!(
            allocator.compute_scheduling_token_budget(4, two_chunks - 1),
            8192
        );
        assert_eq!(
            allocator.compute_scheduling_token_budget(4, two_chunks),
            16384
        );

        let reserve = |engine: &EngineConfig, model: &Config| {
            KVCacheAllocator::new(engine, model, DType::F16)
                .compute_workspace_budget()
                .qsa_workspace_bytes
        };
        engine.prefill_chunk_size = 8192;
        assert_eq!(reserve(&engine, &model), 32 << 20);
        model.extra_config_json =
            Some(r#"{"layers_block_type":["qwen_sparse_attention"],"indexer_budget":4096}"#.into());
        assert_eq!(reserve(&engine, &model), 48 << 20);
        engine.max_model_len = Some(4096);
        assert_eq!(reserve(&engine, &model), 0);
        engine.max_model_len = None;
        model.architectures = Some(vec!["LlamaForCausalLM".into()]);
        assert_eq!(reserve(&engine, &model), 0);
    }

    #[test]
    fn workspace_follows_selected_kernels() {
        use CutlassUsage as Usage;
        for method in [None, Some("gguf"), Some("fp8"), Some("nvfp4")] {
            assert_eq!(Usage::for_model(true, method), Usage::None);
        }
        assert_eq!(Usage::for_model(false, None), Usage::None);
        assert_eq!(Usage::for_model(false, Some("gptq")), Usage::None);
        #[cfg(feature = "cutlass")]
        {
            assert_eq!(Usage::for_model(false, Some("fp8")), Usage::Linear);
            assert_eq!(Usage::for_model(false, Some("nvfp4")), Usage::Fp4);
            assert_eq!(Usage::for_model(false, Some("mxfp4")), Usage::Fp4);
        }
        #[cfg(feature = "cuda")]
        {
            use attention_rs::workspace::{allocated_backend_workspace, BackendWorkspace};
            let before = allocated_backend_workspace();
            assert_eq!(
                BackendWorkspace::planned(false, false, false),
                BackendWorkspace::default()
            );
            #[cfg(feature = "flashinfer")]
            {
                assert_eq!(
                    BackendWorkspace::planned(true, false, false).flashinfer,
                    384 << 20
                );
                assert_eq!(
                    BackendWorkspace::planned(true, true, false).flashinfer,
                    640 << 20
                );
            }
            #[cfg(feature = "cutlass")]
            assert_eq!(
                BackendWorkspace::planned(false, false, true).cutlass,
                512 << 20
            );
            assert_eq!(before, allocated_backend_workspace());
        }
    }

    #[test]
    fn glm5_and_hy4_keep_custom_cache_dispatch() {
        let mut c: Config = serde_json::from_value(serde_json::json!({
            "num_attention_heads":16,"num_key_value_heads":4,"max_position_embeddings":8192,
            "hidden_size":2048,"num_hidden_layers":8,"rms_norm_eps":1e-6,"hidden_act":"silu"
        }))
        .unwrap();
        for arch in [
            "HYV4FlashForCausalLM",
            "HYV4FlashForConditionalGeneration",
            "hy_v4_flash",
            "Glm5NextForConditionalGeneration",
            "GlmLoopForConditionalGeneration",
            "Glm5DsaForCausalLM",
        ] {
            c.architectures = Some(vec![arch.into()]);
            assert!(!uses_flashinfer(&c, 2, KvCacheDtype::Auto, false), "{arch}");
        }
        c.architectures = Some(vec!["LlamaForCausalLM".into()]);
        assert!(uses_flashinfer(&c, 2, KvCacheDtype::Auto, false));
    }

    #[test]
    fn fp8_flashinfer_requires_compiled_e4m3_and_supported_decode_shape() {
        assert!(!flashinfer_fp8_shape(false, 8, 128));
        assert!(flashinfer_fp8_shape(true, 8, 64));
        assert!(flashinfer_fp8_shape(true, 8, 256));
        assert!(!flashinfer_fp8_shape(true, 64, 256));
        assert!(!flashinfer_fp8_shape(true, 8, 512));
    }

    #[test]
    fn fp8_cache_checks_every_width_and_visible_rank() {
        let rank = |sm, widths: &[usize], fi, fa| fp8_rank(sm, 101376, widths, fi, fa);
        assert!(rank(75, &[128], true, false).is_none());
        assert!(rank(90, &[], true, false).is_none());
        assert!(rank(90, &[128, 64], false, false).is_none());
        assert!(rank(90, &[128, 208], true, false).is_none());
        assert!(rank(80, &[256], false, false).unwrap().software);
        assert!(rank(86, &[64], true, false).unwrap().software);
        assert_eq!(rank(89, &[256], false, false).unwrap().backend, "Native");
        assert_eq!(rank(90, &[256], true, false).unwrap().backend, "FlashInfer");
        assert_eq!(
            rank(90, &[128], false, true).unwrap().backend,
            "FlashAttention"
        );
        assert_eq!(rank(120, &[128], false, true).unwrap().backend, "Native");
        assert!(rank(100, &[64], false, true).is_none());
        assert!(rank(80, &[256, 512], false, false).is_some());
        assert!(fp8_rank(80, 98304, &[512], false, false).is_none());
    }

    #[test]
    fn hybrid_mamba_graph_capture_max_batch_scales_with_max_num_seqs() {
        assert_eq!(hybrid_mamba_graph_capture_max_batch(1), 1);
        assert_eq!(hybrid_mamba_graph_capture_max_batch(8), 8);
        #[cfg(all(feature = "cuda", feature = "graph"))]
        {
            assert_eq!(hybrid_mamba_graph_capture_max_batch(17), 17);
            assert_eq!(hybrid_mamba_graph_capture_max_batch(32), 32);
            assert_eq!(hybrid_mamba_graph_capture_max_batch(64), 32);
        }
        #[cfg(not(all(feature = "cuda", feature = "graph")))]
        {
            assert_eq!(hybrid_mamba_graph_capture_max_batch(17), 17);
            assert_eq!(hybrid_mamba_graph_capture_max_batch(32), 32);
            assert_eq!(hybrid_mamba_graph_capture_max_batch(64), 64);
        }
    }
}
