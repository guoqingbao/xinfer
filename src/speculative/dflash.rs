use crate::models::dflash::{DFlashDraftModel, DFlashModelConfig, DraftKvCache};
use crate::models::layers::distributed::Comm;
use crate::models::layers::VarBuilderX;
use candle_core::{DType, Device, Result, Tensor};
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Mutex;

/// DFlash2 drafts attend to a bounded projected-context window (matches reference training).
const DEFAULT_CONTEXT_WINDOW: usize = 512;

#[derive(Default)]
struct SequenceStats {
    steps: usize,
    proposed: usize,
    accepted: usize,
    draft_us: u128,
    verify_us: u128,
    speed: DraftSpeed,
}

/// Compare completed tokens at the same context length. A probe is an actual
/// decode step, so it must advance the target and update draft taps normally.
#[derive(Default)]
struct DraftSpeed {
    steps: usize,
    tokens: usize,
    elapsed_us: u128,
    probe_left: usize,
    disabled: bool,
}

impl DraftSpeed {
    fn verified(&mut self, emitted: usize, elapsed_us: u128) {
        self.steps += 1;
        self.tokens += emitted;
        self.elapsed_us += elapsed_us;
        if self.steps == 4 {
            // Avoid probes on a high-acceptance run. At lower acceptance the
            // cost of verification relative to ordinary decode varies by model.
            if self.tokens < 4 * self.steps {
                self.probe_left = 2;
            } else {
                *self = Self::default();
            }
        }
    }

    fn decoded(&mut self, elapsed_us: u128) {
        self.probe_left -= 1;
        if self.probe_left == 0 {
            // Discard the first probe, which can include pipeline compilation.
            let slower = self.elapsed_us > elapsed_us * self.tokens as u128;
            *self = Self {
                disabled: slower,
                ..Default::default()
            };
        }
    }
}

#[test]
fn metal_speed_uses_emitted_tokens_and_warmed_decode() {
    for (emitted, verify_us, disable) in [(2, 110, true), (3, 85, false), (1, 90, true)] {
        let mut speed = DraftSpeed::default();
        for _ in 0..4 {
            speed.verified(emitted, verify_us);
        }
        assert_eq!(speed.probe_left, 2);
        speed.decoded(10000);
        speed.decoded(35);
        assert_eq!(speed.disabled, disable);
        assert_eq!(speed.probe_left, 0);
    }
    let mut speed = DraftSpeed::default();
    for _ in 0..12 {
        speed.verified(5, 100);
    }
    assert_eq!(speed.probe_left, 0);
}

pub struct DFlashDrafter {
    stats: Mutex<HashMap<usize, SequenceStats>>,
    draft_kv: Mutex<HashMap<usize, DraftKvCache>>,
    profile: bool,
    trace: bool,
    adaptive: bool,
    pub draft_model: DFlashDraftModel,
    pub target_layer_ids: Vec<usize>,
    pub num_speculative_tokens: usize,
    pub mask_token_id: u32,
    context_window: usize,
    device: Device,
    dtype: DType,
    cached_target_hidden: Mutex<HashMap<usize, Tensor>>,
    #[cfg(all(feature = "cuda", feature = "graph"))]
    graph: Mutex<Option<DraftGraph>>,
}

// All mask positions in a noncausal draft attend to each other. Limiting
// how many proposals we verify must not shorten its trained noise block.
fn noise_width(config: &DFlashModelConfig, proposals: usize) -> usize {
    if config.is_causal == Some(false) {
        config.block_size()
    } else {
        proposals + 1
    }
}

#[test]
fn dflash_noncausal_noise_includes_the_entire_trained_block() {
    let mut cfg: DFlashModelConfig = serde_json::from_value(serde_json::json!({
        "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 1, "intermediate_size": 128, "rms_norm_eps": 1e-6,
        "vocab_size": 128, "max_position_embeddings": 256, "block_size": 16,
        "is_causal": false
    }))
    .unwrap();
    assert_eq!(noise_width(&cfg, 4), 16);
    assert_eq!(noise_width(&cfg, 15), 16);
    cfg.is_causal = Some(true);
    assert_eq!(noise_width(&cfg, 4), 5);
}

impl DFlashDrafter {
    pub fn new(
        draft_config: &DFlashModelConfig,
        draft_weight_files: &[PathBuf],
        comm: Rc<Comm>,
        dtype: DType,
        device: &Device,
        num_speculative_tokens: Option<usize>,
    ) -> Result<Self> {
        if !draft_config.is_dflash2() {
            candle_core::bail!(
                "Only DFlash2 draft models are supported (architecture DFlash2* or dflash_config.selector_top_k). \
                 For Qwen3.5 built-in speculative decoding, use --num-speculative-tokens without --draft-model."
            );
        }

        let paths = crate::utils::downloader::ModelPaths {
            filenames: draft_weight_files.to_vec(),
            ..Default::default()
        };
        let is_gguf = paths
            .filenames
            .first()
            .and_then(|p| p.extension())
            .is_some_and(|s| s.eq_ignore_ascii_case("gguf"));
        let draft_vb = VarBuilderX::new(&paths, is_gguf, dtype, device)?;

        let target_layer_ids = draft_config.target_layer_ids();
        let block_size =
            num_speculative_tokens.unwrap_or_else(|| draft_config.block_size().saturating_sub(1));
        let width = noise_width(draft_config, block_size);
        let mask_token_id = draft_config.mask_token_id().unwrap_or(0);
        // Draft positions restart at zero for each bounded context + proposal block.
        // Avoid building full million-position RoPE tables for Qwen4.
        let window = draft_config
            .sliding_window
            .filter(|&w| w > 0 && draft_config.is_causal.is_some())
            .unwrap_or(DEFAULT_CONTEXT_WINDOW);
        let context_window = window.min(
            draft_config
                .max_position_embeddings
                .checked_sub(width)
                .ok_or_else(|| {
                    candle_core::Error::Msg("DFlash2 block exceeds position limit".into())
                })?,
        );
        let mut config = draft_config.clone();
        config.max_position_embeddings = context_window + width;
        let draft_model = DFlashDraftModel::new(&draft_vb, comm, &config, dtype, device)?;

        crate::log_info!(
            "DFlash2 drafter initialized: {} layers, num_speculative_tokens={}, target_layer_ids={:?}, mask_token_id={}, context_window={}",
            draft_config.num_hidden_layers,
            block_size,
            target_layer_ids,
            mask_token_id,
            context_window,
        );

        let profiling = std::env::var("XINFER_DFLASH_PROFILE").unwrap_or_default();
        Ok(Self {
            stats: Mutex::new(HashMap::new()),
            draft_kv: Mutex::new(HashMap::new()),
            profile: matches!(profiling.as_str(), "1" | "trace"),
            trace: profiling == "trace",
            adaptive: device.is_metal()
                && std::env::var("XINFER_DFLASH_ADAPTIVE").as_deref() != Ok("0"),
            draft_model,
            target_layer_ids,
            num_speculative_tokens: block_size,
            mask_token_id,
            context_window,
            device: device.clone(),
            dtype,
            cached_target_hidden: Mutex::new(HashMap::new()),
            #[cfg(all(feature = "cuda", feature = "graph"))]
            graph: Mutex::new(None),
        })
    }

    pub fn extract_and_concat_hidden(&self, all_hidden_states: &[Tensor]) -> Result<Tensor> {
        self.draft_model
            .extract_and_project_hidden(all_hidden_states)
    }

    pub fn project_layer_hiddens(&self, layer_hiddens: &[Tensor]) -> Result<Tensor> {
        self.draft_model.project_layer_hiddens(layer_hiddens)
    }

    /// Run the DFlash2 draft block and select tokens via the top-k candidate lattice.
    pub fn draft_tokens(
        &self,
        target_hidden: &Tensor,
        embed_fn: &dyn Fn(&Tensor) -> Result<Tensor>,
        lm_head_fn: &dyn Fn(&Tensor) -> Result<Tensor>,
        anchor_token: u32,
    ) -> Result<Vec<u32>> {
        self.draft_tokens_for_seq(None, target_hidden, embed_fn, lm_head_fn, anchor_token)
    }

    fn draft_tokens_for_seq(
        &self,
        seq_id: Option<usize>,
        target_hidden: &Tensor,
        embed_fn: &dyn Fn(&Tensor) -> Result<Tensor>,
        lm_head_fn: &dyn Fn(&Tensor) -> Result<Tensor>,
        anchor_token: u32,
    ) -> Result<Vec<u32>> {
        let n = self.num_speculative_tokens;
        let width = noise_width(&self.draft_model.config, n);
        let mut block_ids = vec![self.mask_token_id; width];
        block_ids[0] = anchor_token;

        let block_tensor = Tensor::from_vec(
            block_ids.iter().map(|&x| x as i64).collect::<Vec<_>>(),
            (width,),
            &self.device,
        )?;

        let noise_embedding = embed_fn(&block_tensor)?.to_dtype(self.dtype)?;

        let target_hidden_2d = if target_hidden.rank() == 3 {
            let (_, ctx, h) = target_hidden.dims3()?;
            target_hidden.reshape((ctx, h))?
        } else {
            target_hidden.clone()
        };
        let target_hidden_typed = target_hidden_2d.to_dtype(self.dtype)?;

        let ctx_len = target_hidden_typed.dim(0)?;
        let noise_2d = if noise_embedding.rank() == 3 {
            let (_, s, h) = noise_embedding.dims3()?;
            noise_embedding.reshape((s, h))?
        } else {
            noise_embedding
        };

        let total_len = ctx_len + width;
        let positions: Vec<i64> = (0..total_len as i64).collect();
        let positions_tensor = Tensor::from_vec(positions, (total_len,), &self.device)?;

        let draft_hidden = if let Some(seq_id) = seq_id.filter(|_| self.device.is_metal()) {
            let mut cached = self.draft_kv.lock().unwrap();
            let kv = cached.entry(seq_id).or_default();
            self.draft_model.forward_cached(
                &target_hidden_typed,
                &noise_2d,
                &positions_tensor,
                Some(kv),
            )?
        } else {
            self.draft_model
                .forward(&target_hidden_typed, &noise_2d, &positions_tensor)?
        };
        let draft_hidden = draft_hidden.narrow(0, 1, n)?.force_contiguous()?;
        let draft_logits = lm_head_fn(&draft_hidden)?;
        self.draft_model
            .select_candidates(&draft_hidden, &draft_logits, anchor_token)
    }

    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    pub fn clear_cached_hidden(&self) {
        self.cached_target_hidden.lock().unwrap().clear();
        self.stats.lock().unwrap().clear();
        self.draft_kv.lock().unwrap().clear();
    }

    pub fn clear_seq_hidden(&self, seq_id: usize) {
        self.cached_target_hidden.lock().unwrap().remove(&seq_id);
        self.draft_kv.lock().unwrap().remove(&seq_id);
        if let Some(s) = self.stats.lock().unwrap().remove(&seq_id) {
            let timing = if self.profile && s.verify_us > 0 {
                format!(
                    " draft={:.2}ms/step verify={:.2}ms/step",
                    s.draft_us as f64 / s.steps as f64 / 1000.,
                    s.verify_us as f64 / s.steps as f64 / 1000.
                )
            } else {
                String::new()
            };
            crate::log_info!(
                "[Seq {}] DFlash2 Stats: acceptance_rate={:.1}% accepted={}/{} steps={}{}{}",
                seq_id,
                100. * s.accepted as f64 / s.proposed.max(1) as f64,
                s.accepted,
                s.proposed,
                s.steps,
                timing,
                if s.speed.disabled {
                    " fallback=ordinary"
                } else {
                    ""
                }
            );
        }
    }

    fn record_step(
        &self,
        seq_id: usize,
        result: &crate::speculative::MtpVerifyResult,
        emitted: usize,
        draft_us: u128,
        verify_us: u128,
        step_us: Option<u128>,
    ) {
        crate::speculative::verify::record_dflash_step(
            result.num_proposed,
            result.num_accepted,
            emitted,
        );
        let mut stats = self.stats.lock().unwrap();
        let s = stats.entry(seq_id).or_default();
        s.steps += 1;
        s.accepted += result.num_accepted;
        s.proposed += result.num_proposed;
        s.draft_us += draft_us;
        s.verify_us += verify_us;
        if self.adaptive {
            if let Some(elapsed) = step_us {
                s.speed.verified(emitted, elapsed);
            }
        }
    }

    pub(crate) fn context_window(&self) -> usize {
        self.context_window
    }

    pub(crate) fn disabled(&self, seq: usize) -> bool {
        self.adaptive
            && self
                .stats
                .lock()
                .unwrap()
                .get(&seq)
                .is_some_and(|s| s.speed.disabled)
    }

    pub fn build_draft_context(&self, seq_id: usize) -> Result<Option<Tensor>> {
        let cached = self.cached_target_hidden.lock().unwrap();
        Ok(cached.get(&seq_id).cloned())
    }

    pub fn append_context(&self, seq_id: usize, projected: &Tensor) -> Result<()> {
        let rows = projected.dim(0)?;
        if rows == 0 {
            return Ok(());
        }
        let mut cached = self.cached_target_hidden.lock().unwrap();
        let updated = match cached.get(&seq_id).cloned() {
            Some(prev) => Tensor::cat(&[prev, projected.clone()], 0)?,
            None => projected.clone(),
        };
        let total = updated.dim(0)?;
        let keep = std::cmp::min(total, self.context_window);
        cached.insert(seq_id, updated.narrow(0, total - keep, keep)?);
        if let Some(kv) = self.draft_kv.lock().unwrap().get_mut(&seq_id) {
            kv.pending += rows;
        }
        Ok(())
    }

    pub fn append_verified_context(
        &self,
        verify_hidden: &Tensor,
        accepted_count: usize,
        seq_id: usize,
    ) -> Result<()> {
        let vdim = verify_hidden.dim(0)?;
        // The verified anchor is committed even when all proposals are rejected.
        if vdim == 0 {
            return Ok(());
        }
        let keep = std::cmp::min(accepted_count + 1, vdim);
        self.append_context(seq_id, &verify_hidden.narrow(0, 0, keep)?)
    }

    pub fn store_decode_hidden(&self, hidden: &Tensor, seq_id: usize) -> Result<()> {
        self.append_context(seq_id, hidden)
    }
}

use crate::core::runner::{Model, ModelRunner, Seqs};
use crate::models::layers::linear::set_linear_is_prefill;
use crate::speculative::metadata::SpecSeqInfo;
use crate::speculative::verify::verify_draft_greedy;
use crate::utils::config::EngineConfig;
use attention_rs::InputMetadata;

/// Collect target-layer hidden states for DFlash2 context / verify refresh.
fn forward_collecting_target(
    model: &Model,
    input_ids: &Tensor,
    positions: &Tensor,
    kv_pairs: Option<&Vec<(Tensor, Tensor)>>,
    input_metadata: &InputMetadata,
    target_layer_ids: &[usize],
) -> Result<(Tensor, Vec<Tensor>)> {
    model.forward_collecting_layers(
        input_ids,
        positions,
        kv_pairs,
        input_metadata,
        false,
        target_layer_ids,
    )
}

// Capture every shorter width for the seven-proposal Qwen4 block. This
// avoids verifying extra low-confidence rows. Larger blocks still use the
// configured maximum above the last bucket.
#[cfg(any(test, all(feature = "cuda", feature = "graph")))]
pub(crate) const SHORT_WINDOWS: [usize; 6] = [1, 2, 3, 4, 5, 6];

#[cfg(any(test, all(feature = "cuda", feature = "graph")))]
fn verify_window(confidence: &[u32]) -> usize {
    // As in Strata, stop when the estimated joint probability of reaching
    // another proposal drops below 0.35. Round up to a captured width.
    let mut chain = 1.;
    let likely = confidence
        .iter()
        .take_while(|&&p| {
            chain *= p as f64 / 65535.;
            chain >= 0.35
        })
        .count();
    SHORT_WINDOWS
        .into_iter()
        .find(|&n| n >= likely && n < confidence.len())
        .unwrap_or(confidence.len())
}

#[test]
fn dflash_verify_window_uses_only_captured_widths() {
    assert_eq!(verify_window(&[65535; 7]), 7);
    assert_eq!(verify_window(&[20000; 7]), 1);
    assert_eq!(
        verify_window(&[65535, 65535, 65535, 10, 65535, 65535, 65535]),
        3
    );
    assert_eq!(verify_window(&[0]), 1);
    assert_eq!(verify_window(&[65535; 3]), 3);
}

// Draft blocks use relative RoPE positions. Left-padding the bounded
// window lets all context lengths share a single graph. The runtime mask
// excludes padding in addition to the checkpoint's attention window.
#[cfg(all(feature = "cuda", feature = "graph"))]
struct DraftGraph {
    graph: crate::utils::graph::CudaGraph,
    context: Tensor,
    kv: Option<DraftKvCache>,
    tokens: Tensor,
    padding: Tensor,
    output: Tensor,
    _positions: Tensor,
    _bias: Tensor,
}

#[cfg(all(feature = "cuda", feature = "graph"))]
impl DraftGraph {
    fn capture(
        drafter: &DFlashDrafter,
        embed: impl Fn(&Tensor) -> Result<Tensor>,
        head: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Self> {
        use crate::utils::graph::CudaGraph;
        use candle_core::cuda_backend::cudarc::driver::sys::{
            CUgraphInstantiate_flags, CUstreamCaptureMode,
        };
        let device = &drafter.device;
        let draft = &drafter.draft_model;
        let proposals = drafter.num_speculative_tokens;
        let width = noise_width(&draft.config, proposals);
        let capacity = drafter.context_window;
        let total = width + capacity;
        let tokens = Tensor::zeros(width, DType::U32, device)?;
        let positions = Tensor::arange(0i64, total as i64, device)?;
        let context = Tensor::zeros((capacity, draft.config.hidden_size), drafter.dtype, device)?;
        let padding = Tensor::zeros(total, DType::F32, device)?;
        let bias = crate::models::dflash::build_dflash_attn_bias(
            capacity,
            width,
            draft.config.sliding_window,
            draft.config.is_causal.unwrap_or(false),
            drafter.dtype,
            device,
        )?
        .map_or_else(|| Tensor::zeros((width, total), drafter.dtype, device), Ok)?;
        // Muse verifies one complete requested block. Only Qwen4 chooses
        // between captured widths based on the selector's confidence.
        let adaptive_width = draft.config.is_causal == Some(true);
        let output = Tensor::zeros(
            if adaptive_width {
                2 * proposals
            } else {
                proposals
            },
            DType::U32,
            device,
        )?;
        let kv = if draft.config.is_causal == Some(false) {
            let mut kv = DraftKvCache::default();
            draft.update_context_kv(&context, &mut kv)?;
            Some(kv)
        } else {
            None
        };
        let run = || -> Result<()> {
            let mut cache = kv.clone();
            let mask = bias.broadcast_add(&padding.to_dtype(drafter.dtype)?)?;
            let noise = embed(&tokens)?.to_dtype(drafter.dtype)?;
            let hidden = draft
                .forward_masked(&context, &noise, &positions, Some(&mask), cache.as_mut())?
                .narrow(0, 1, proposals)?
                .force_contiguous()?;
            let logits = head(&hidden)?;
            let selected =
                draft.select_device(&hidden, &logits, &tokens.narrow(0, 0, 1)?, adaptive_width)?;
            output.copy_(&selected, 0)
        };
        let _guard = candle_core::cuda_backend::cuda_param_cache_scope(true);
        let _mode = set_linear_is_prefill(false);
        run()?;
        device.synchronize()?;
        CudaGraph::begin_capture(
            *device.as_cuda_device()?.cu_stream(),
            CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
        )?;
        let result = run();
        let graph = CudaGraph::end_capture(
            *device.as_cuda_device()?.cu_stream(),
            CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH as u32 as u64,
        )?;
        result?;
        graph.launch()?;
        device.synchronize()?;
        Ok(Self {
            graph,
            kv,
            context,
            tokens,
            padding,
            output,
            _positions: positions,
            _bias: bias,
        })
    }

    fn replay(
        &self,
        drafter: &DFlashDrafter,
        seq_id: usize,
        context: &Tensor,
        anchor: u32,
    ) -> Result<Vec<u32>> {
        let capacity = self.context.dim(0)?;
        let rows = context.dim(0)?;
        let start = capacity
            .checked_sub(rows)
            .ok_or_else(|| candle_core::Error::Msg("DFlash2 context overflow".into()))?;
        let mut tokens = vec![drafter.mask_token_id; self.tokens.dim(0)?];
        tokens[0] = anchor;
        let mut padding = vec![0f32; self.padding.dim(0)?];
        padding[..start].fill(f32::NEG_INFINITY);
        let device = context.device();
        self.tokens
            .copy_(&Tensor::new(tokens.as_slice(), device)?, 0)?;
        self.padding
            .copy_(&Tensor::new(padding.as_slice(), device)?, 0)?;
        let input = context.to_dtype(self.context.dtype())?;
        if let Some(buffers) = &self.kv {
            let input = if input.layout().start_offset() == 0 {
                input
            } else {
                input.force_contiguous()?
            };
            let mut caches = drafter.draft_kv.lock().unwrap();
            let kv = caches.entry(seq_id).or_default();
            drafter.draft_model.update_context_kv(&input, kv)?;
            for ((dst_k, dst_v), (k, v)) in buffers.layers.iter().zip(&kv.layers) {
                for (dst, src) in [(dst_k, k), (dst_v, v)] {
                    dst.narrow(0, 0, rows)?.copy_(src, start * src.dim(1)?)?;
                }
            }
        } else {
            // A full sliding window is a contiguous view with a nonzero offset.
            // Copy from that offset directly into the captured context buffer.
            self.context.slice_set(&input.contiguous()?, 0, start)?;
        }
        self.graph.launch()?;
        self.output.to_vec1()
    }
}

impl ModelRunner {
    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn capture_dflash_draft(&self) -> Result<()> {
        let Some(drafter) = &self.dflash_drafter else {
            return Ok(());
        };
        let graph = match self.model() {
            Model::Qwen4(m) if drafter.draft_model.config.is_causal == Some(true) => {
                DraftGraph::capture(
                    drafter,
                    |ids| m.embed_forward(ids),
                    |xs| m.forward_lm_head(xs),
                )?
            }
            Model::MuseGlimmer(m) => DraftGraph::capture(
                drafter,
                |ids| m.embed_forward(ids),
                |xs| m.draft_lm_head(xs),
            )?,
            _ => return Ok(()),
        };
        *drafter.graph.lock().unwrap() = Some(graph);
        crate::log_info!("Captured DFlash2 draft graph");
        Ok(())
    }

    fn draft_from_target(
        &self,
        drafter: &DFlashDrafter,
        seq_id: usize,
        target_hidden: &Tensor,
        anchor_token: u32,
    ) -> Result<Vec<u32>> {
        let embed_fn = |tokens: &Tensor| -> Result<Tensor> {
            match self.model() {
                Model::Qwen3_5(model) => model.embed_forward(tokens),
                Model::Qwen3_5MoE(model) => model.embed_forward(tokens),
                Model::Qwen3VL(model) => model.embed_forward(tokens),
                Model::MuseGlimmer(model) => model.embed_forward(tokens),
                Model::Qwen4(model) => model.embed_forward(tokens),
                _ => candle_core::bail!("target does not support DFlash2"),
            }
        };
        let lm_head_fn = |hidden: &Tensor| -> Result<Tensor> {
            match self.model() {
                Model::Qwen3_5(model) => model.forward_lm_head(hidden),
                Model::Qwen3_5MoE(model) => model.forward_lm_head(hidden),
                Model::Qwen3VL(model) => model.forward_lm_head(hidden),
                Model::MuseGlimmer(model) => model.draft_lm_head(hidden),
                Model::Qwen4(model) => model.forward_lm_head(hidden),
                _ => candle_core::bail!("target does not support DFlash2"),
            }
        };
        drafter.draft_tokens_for_seq(
            Some(seq_id),
            target_hidden,
            &embed_fn,
            &lm_head_fn,
            anchor_token,
        )
    }

    /// One DFlash2 speculative decode step (anchor + draft + verify).
    pub fn run_dflash_decode(&self, seqs: Seqs) -> Result<Vec<Vec<u32>>> {
        let batch_size = match seqs {
            Seqs::SeqRefs(ref refs) => refs.len(),
            Seqs::DecodeVec(ref decoded) => decoded.len(),
        };
        if batch_size > 1 {
            return self.run_dflash_decode_batch(seqs);
        }
        let Some(drafter) = self.dflash_drafter.as_ref() else {
            let output = self.run(seqs, false)?;
            return Ok(output.into_iter().map(|token| vec![token]).collect());
        };

        let mut seq_info = match seqs {
            Seqs::SeqRefs(ref refs) if refs.len() == 1 => SpecSeqInfo {
                id: refs[0].id,
                len: refs[0].len(),
                block_table: refs[0].block_table.clone(),
            },
            Seqs::DecodeVec(ref decoded) if decoded.len() == 1 => SpecSeqInfo {
                id: decoded[0].id,
                len: decoded[0].len,
                block_table: decoded[0].block_tables.clone(),
            },
            _ => {
                let output = self.run(seqs, false)?;
                return Ok(output.into_iter().map(|token| vec![token]).collect());
            }
        };

        if drafter.adaptive && !self.warming_up {
            let (disabled, probe) = drafter
                .stats
                .lock()
                .unwrap()
                .get(&seq_info.id)
                .map_or((false, false), |s| {
                    (s.speed.disabled, s.speed.probe_left > 0)
                });
            if disabled || probe {
                let start = std::time::Instant::now();
                let tokens = self.run(seqs, false)?;
                if probe {
                    let elapsed = start.elapsed().as_micros();
                    if let Some(s) = drafter.stats.lock().unwrap().get_mut(&seq_info.id) {
                        s.speed.decoded(elapsed);
                    }
                }
                return Ok(tokens.into_iter().map(|id| vec![id]).collect());
            }
        }
        let profile = drafter.profile && !self.warming_up;
        let t = std::time::Instant::now();
        // Prefill or the preceding verify already sampled the next anchor. Its
        // KV and hidden states are not committed until this verification.
        let mut block_sampling = None;
        // Metal can verify the existing anchor in the same pass as the
        // proposals, including for hybrid Qwen3 targets. Sample every row
        // with the request strategy and emit only newly committed tokens.
        let anchor_token = if self.device().is_metal()
            || !self.model().uses_hybrid_mamba()
            || matches!(self.model(), Model::Qwen4(_))
        {
            block_sampling = self.block_sampling(&seqs);
            if block_sampling.is_none() || drafter.build_draft_context(seq_info.id)?.is_none() {
                return self
                    .run(seqs, false)
                    .map(|ids| ids.into_iter().map(|id| vec![id]).collect());
            }
            seq_info.len = seq_info
                .len
                .checked_sub(1)
                .ok_or_else(|| candle_core::Error::Msg("Empty DFlash2 sequence".into()))?;
            match &seqs {
                Seqs::SeqRefs(rows) => rows[0].last_token,
                Seqs::DecodeVec(rows) => rows[0].last_token,
            }
        } else {
            let (input_ids, positions, input_metadata) = match seqs {
                Seqs::SeqRefs(ref refs) => self.prepare_decode(refs.iter())?,
                Seqs::DecodeVec(ref decoded) => self.prepare_decode(decoded.iter())?,
            };
            #[cfg(feature = "flashinfer")]
            let mut input_metadata = input_metadata;
            #[cfg(feature = "flashinfer")]
            if let Some(flashinfer_metadata) = input_metadata.flashinfer_metadata.as_mut() {
                if flashinfer_metadata.decode_plan_info.is_none() {
                    if let Some(params) = self.flashinfer_kv_params() {
                        flashinfer_metadata.decode_plan_info =
                            Some(attention_rs::flashinfer::decode_plan(
                                self.device(),
                                params.kv_dtype,
                                params.out_dtype,
                                &flashinfer_metadata.indptr_host,
                                flashinfer_metadata.last_len_host.as_deref(),
                                flashinfer_metadata.kv_len_arr_host.as_deref(),
                                input_ids.dim(0)?,
                                params.num_qo_heads,
                                params.num_kv_heads,
                                params.head_dim,
                                params.page_size,
                                flashinfer_metadata.use_cuda_graph,
                            )?);
                    }
                }
            }
            let _decode_guard = set_linear_is_prefill(false);
            let (anchor_logits, anchor_hidden_states) = {
                let kv_cache = self.get_kv_cache();
                let kv_pairs = kv_cache.as_pairs();
                let result = forward_collecting_target(
                    self.model(),
                    &input_ids,
                    &positions,
                    kv_pairs,
                    &input_metadata,
                    drafter.target_layer_ids(),
                )?;
                drop(kv_cache);
                result
            };
            let anchor_token = self.sample(&anchor_logits, seqs, false)?[0];

            let projected_step_hidden = drafter.extract_and_concat_hidden(&anchor_hidden_states)?;
            let cached_context = drafter.build_draft_context(seq_info.id)?;
            if cached_context
                .as_ref()
                .map_or(true, |context| context.dim(0).unwrap_or(0) < seq_info.len)
            {
                drafter.append_context(seq_info.id, &projected_step_hidden)?;
            }
            anchor_token
        };
        let _decode_guard = set_linear_is_prefill(false);
        let target_hidden = drafter
            .build_draft_context(seq_info.id)?
            .ok_or_else(|| candle_core::Error::Msg("DFlash2 context cache is empty".into()))?;

        #[cfg(all(feature = "cuda", feature = "graph"))]
        let from_graph = if let Some(graph) = drafter.graph.lock().unwrap().as_ref() {
            let mut output = graph.replay(drafter, seq_info.id, &target_hidden, anchor_token)?;
            if output.len() > drafter.num_speculative_tokens {
                let width = verify_window(&output[drafter.num_speculative_tokens..]);
                output.truncate(width);
            }
            Some(output)
        } else {
            None
        };
        #[cfg(not(all(feature = "cuda", feature = "graph")))]
        let from_graph = None;
        let draft_tokens = match from_graph {
            Some(tokens) => tokens,
            None => self.draft_from_target(drafter, seq_info.id, &target_hidden, anchor_token)?,
        };
        let draft_time = t.elapsed();
        if draft_tokens.is_empty() {
            if block_sampling.is_some() {
                candle_core::bail!("DFlash2 produced no proposals");
            }
            return Ok(vec![vec![anchor_token]]);
        }

        let block = self.prepare_verify_block(&seq_info, anchor_token, &draft_tokens)?;
        let verify_len = draft_tokens.len() + 1;
        let _verify_guard = set_linear_is_prefill(true);
        let prep_time = t.elapsed();
        #[cfg(all(feature = "cuda", feature = "graph"))]
        let replayed = if let Some(logits) = self.try_replay_verify_graph(&block)? {
            let layer_hiddens = match self.model() {
                Model::Qwen4(model) => Some(model.verify_hiddens(verify_len)?),
                Model::MuseGlimmer(model) => Some(model.verify_hiddens(verify_len)?),
                Model::Qwen3_5(model) => model.take_dflash_verify_hiddens(verify_len),
                Model::Qwen3_5MoE(model) => model.take_dflash_verify_hiddens(verify_len),
                Model::Qwen3VL(model) => model.take_dflash_verify_hiddens(verify_len),
                _ => None,
            }
            .ok_or_else(|| {
                candle_core::Error::Msg(
                    "DFlash2 verify missing layer-hidden buffers after graph replay".into(),
                )
            })?;
            Some((logits, drafter.project_layer_hiddens(&layer_hiddens)?))
        } else {
            None
        };
        #[cfg(not(all(feature = "cuda", feature = "graph")))]
        let replayed = None;
        let (verify_logits, projected_verify_hidden) = if let Some(output) = replayed {
            output
        } else {
            let kv_cache = self.get_kv_cache();
            let kv_pairs = kv_cache.as_pairs();
            let (verify_logits, hidden_states) = forward_collecting_target(
                self.model(),
                &block.ids,
                &block.positions,
                kv_pairs,
                &block.metadata,
                drafter.target_layer_ids(),
            )?;
            drop(kv_cache);
            (
                verify_logits,
                drafter.extract_and_concat_hidden(&hidden_states)?,
            )
        };

        if profile {
            self.device().synchronize()?;
        }
        let verify_time = t.elapsed();
        let verify_result = if let Some(sampling) = &block_sampling {
            let sampled = self.sample_block(&verify_logits, sampling)?;
            crate::speculative::verify::verify_sampled_block(&sampled, &draft_tokens)?
        } else {
            verify_draft_greedy(&verify_logits, &draft_tokens)?
        };
        let sample_time = t.elapsed();
        let commit_len = 1 + verify_result.num_accepted;
        if verify_result.num_accepted < verify_result.num_proposed
            && self.model().uses_hybrid_mamba()
            && !self.rollback_mamba(seq_info.id, commit_len)?
        {
            candle_core::bail!(
                "DFlash2 failed to roll back mamba state for sequence {}",
                seq_info.id
            );
        }

        #[cfg(all(feature = "cuda", feature = "graph"))]
        if block.use_graph && commit_len == verify_len {
            if let Model::Qwen4(model) = self.model() {
                model.commit_graph_ple(seq_info.id, commit_len)?;
            }
        }
        drafter.append_verified_context(
            &projected_verify_hidden,
            verify_result.num_accepted,
            seq_info.id,
        )?;

        let mut result_tokens = Vec::with_capacity(commit_len + 1);
        if block_sampling.is_none() {
            result_tokens.push(anchor_token);
        }
        result_tokens.extend_from_slice(&verify_result.accepted_tokens);
        result_tokens.push(verify_result.continuation_token);
        if self.warming_up {
            return Ok(vec![result_tokens]);
        }
        if drafter.trace {
            self.device().synchronize()?;
            crate::log_info!("DF_PROFILE len={} accept={} graph={} draft={} prep={} verify={} sample={} commit={} width={}", seq_info.len, verify_result.num_accepted, block.use_graph, draft_time.as_micros(), (prep_time-draft_time).as_micros(), (verify_time-prep_time).as_micros(), (sample_time-verify_time).as_micros(), (t.elapsed()-sample_time).as_micros(), verify_len);
        }
        drafter.record_step(
            seq_info.id,
            &verify_result,
            result_tokens.len(),
            draft_time.as_micros(),
            (verify_time - prep_time).as_micros(),
            Some(t.elapsed().as_micros()),
        );
        Ok(vec![result_tokens])
    }

    fn run_dflash_decode_batch(&self, seqs: Seqs) -> Result<Vec<Vec<u32>>> {
        let Some(drafter) = self.dflash_drafter.as_ref() else {
            let output = self.run(seqs, false)?;
            return Ok(output.into_iter().map(|token| vec![token]).collect());
        };
        let seq_infos = match seqs {
            Seqs::SeqRefs(ref refs) => refs
                .iter()
                .map(|seq| SpecSeqInfo {
                    id: seq.id,
                    len: seq.len(),
                    block_table: seq.block_table.clone(),
                })
                .collect::<Vec<_>>(),
            Seqs::DecodeVec(ref decoded) => decoded
                .iter()
                .map(|seq| SpecSeqInfo {
                    id: seq.id,
                    len: seq.len,
                    block_table: seq.block_tables.clone(),
                })
                .collect::<Vec<_>>(),
        };
        let (input_ids, positions, input_metadata) = match seqs {
            Seqs::SeqRefs(ref refs) => self.prepare_decode(refs.iter())?,
            Seqs::DecodeVec(ref decoded) => self.prepare_decode(decoded.iter())?,
        };
        #[cfg(feature = "flashinfer")]
        let mut input_metadata = input_metadata;
        #[cfg(feature = "flashinfer")]
        if let Some(flashinfer_metadata) = input_metadata.flashinfer_metadata.as_mut() {
            if flashinfer_metadata.decode_plan_info.is_none() {
                if let Some(params) = self.flashinfer_kv_params() {
                    flashinfer_metadata.decode_plan_info =
                        Some(attention_rs::flashinfer::decode_plan(
                            self.device(),
                            params.kv_dtype,
                            params.out_dtype,
                            &flashinfer_metadata.indptr_host,
                            flashinfer_metadata.last_len_host.as_deref(),
                            flashinfer_metadata.kv_len_arr_host.as_deref(),
                            input_ids.dim(0)?,
                            params.num_qo_heads,
                            params.num_kv_heads,
                            params.head_dim,
                            params.page_size,
                            flashinfer_metadata.use_cuda_graph,
                        )?);
                }
            }
        }
        let _decode_guard = set_linear_is_prefill(false);
        let (anchor_logits, anchor_hidden_states) = {
            let kv_cache = self.get_kv_cache();
            let kv_pairs = kv_cache.as_pairs();
            let result = forward_collecting_target(
                self.model(),
                &input_ids,
                &positions,
                kv_pairs,
                &input_metadata,
                drafter.target_layer_ids(),
            )?;
            drop(kv_cache);
            result
        };
        let anchor_tokens = self.sample(&anchor_logits, seqs, false)?;
        let projected_step_hidden = drafter.extract_and_concat_hidden(&anchor_hidden_states)?;
        for (index, seq_info) in seq_infos.iter().enumerate() {
            drafter.append_context(seq_info.id, &projected_step_hidden.narrow(0, index, 1)?)?;
        }

        let mut draft_tokens = Vec::with_capacity(seq_infos.len());
        for (seq_info, &anchor_token) in seq_infos.iter().zip(&anchor_tokens) {
            let target_hidden = drafter
                .build_draft_context(seq_info.id)?
                .ok_or_else(|| candle_core::Error::Msg("DFlash2 context cache is empty".into()))?;
            draft_tokens.push(self.draft_from_target(
                drafter,
                seq_info.id,
                &target_hidden,
                anchor_token,
            )?);
        }
        let verify_len = 1 + drafter.num_speculative_tokens;
        if draft_tokens
            .iter()
            .any(|tokens| tokens.len() != drafter.num_speculative_tokens)
        {
            candle_core::bail!("DFlash2 batch produced an unexpected draft length");
        }
        let mut verify_tokens = Vec::with_capacity(seq_infos.len() * verify_len);
        for (anchor, drafts) in anchor_tokens.iter().zip(&draft_tokens) {
            verify_tokens.push(*anchor);
            verify_tokens.extend_from_slice(drafts);
        }
        let q_lens = vec![verify_len; seq_infos.len()];
        let slot_mappings = seq_infos
            .iter()
            .map(|seq_info| {
                self.compute_slot_mappings(
                    seq_info,
                    verify_len,
                    self.block_size(),
                    "DFlash2 batch verify",
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let verify_input_ids = Tensor::from_vec(
            verify_tokens,
            (seq_infos.len() * verify_len,),
            self.device(),
        )?;
        let mut verify_position_ids = Vec::with_capacity(seq_infos.len() * verify_len);
        for seq_info in &seq_infos {
            verify_position_ids
                .extend((seq_info.len..seq_info.len + verify_len).map(|position| position as i64));
        }
        let verify_positions = Tensor::from_vec(
            verify_position_ids,
            (seq_infos.len() * verify_len,),
            self.device(),
        )?;
        let verify_metadata =
            self.build_verify_metadata_batch(&seq_infos, &slot_mappings, &q_lens)?;
        let _verify_guard = set_linear_is_prefill(true);
        let (verify_logits, verify_hidden_states) = {
            let kv_cache = self.get_kv_cache();
            let kv_pairs = kv_cache.as_pairs();
            let result = forward_collecting_target(
                self.model(),
                &verify_input_ids,
                &verify_positions,
                kv_pairs,
                &verify_metadata,
                drafter.target_layer_ids(),
            )?;
            drop(kv_cache);
            result
        };
        let projected_verify_hidden = drafter.extract_and_concat_hidden(&verify_hidden_states)?;
        let mut result = Vec::with_capacity(seq_infos.len());
        for (index, ((seq_info, drafts), &anchor_token)) in seq_infos
            .iter()
            .zip(&draft_tokens)
            .zip(&anchor_tokens)
            .enumerate()
        {
            let offset = index * verify_len;
            let per_seq_logits = verify_logits.narrow(0, offset, verify_len)?;
            let verify_result = verify_draft_greedy(&per_seq_logits, drafts)?;
            let commit_len = 1 + verify_result.num_accepted;
            if verify_result.num_accepted < verify_result.num_proposed
                && self.model().uses_hybrid_mamba()
                && !self.rollback_mamba_at(seq_info.id, commit_len, offset)?
            {
                candle_core::bail!(
                    "DFlash2 failed to roll back mamba state for sequence {}",
                    seq_info.id
                );
            }
            drafter.append_verified_context(
                &projected_verify_hidden.narrow(0, offset, verify_len)?,
                verify_result.num_accepted,
                seq_info.id,
            )?;
            let mut output = Vec::with_capacity(commit_len + 1);
            output.push(anchor_token);
            output.extend_from_slice(&verify_result.accepted_tokens);
            output.push(verify_result.continuation_token);
            drafter.record_step(seq_info.id, &verify_result, output.len(), 0, 0, None);
            result.push(output);
        }
        Ok(result)
    }
}

pub(crate) fn prepare_dflash(
    econfig: &mut EngineConfig,
    target: &crate::utils::config::Config,
) -> Result<Option<(DFlashModelConfig, Vec<PathBuf>)>> {
    let Some(draft_model) = econfig.draft_model.as_ref() else {
        return Ok(None);
    };
    if draft_model.is_empty() {
        return Ok(None);
    }

    let (model_id, weight_path) = crate::speculative::resolve_draft_model(draft_model);
    let loader = crate::utils::downloader::Downloader::new(model_id, weight_path, None);
    let (draft_paths, is_gguf) = loader
        .prepare_draft_model_weights(econfig.hf_token.clone(), econfig.hf_token_path.clone())?;
    let draft_config: DFlashModelConfig = if is_gguf {
        crate::utils::gguf_dflash::config(&draft_paths.filenames[0])?
    } else {
        let data = std::fs::read(draft_paths.get_config_filename())
            .map_err(|e| candle_core::Error::Msg(format!("Failed to read DFlash2 config: {e}")))?;
        serde_json::from_slice(&data)
            .map_err(|e| candle_core::Error::Msg(format!("Failed to parse DFlash2 config: {e}")))?
    };
    let proposals = draft_config.validate_target(
        target.num_hidden_layers,
        target.hidden_size,
        target.vocab_size,
        econfig.num_speculative_tokens,
    )?;
    econfig.num_speculative_tokens = Some(proposals);
    Ok(Some((draft_config, draft_paths.get_weight_filenames())))
}

pub(crate) fn init_dflash_drafter(
    econfig: &mut EngineConfig,
    target: &crate::utils::config::Config,
    comm: Rc<Comm>,
    device: &Device,
) -> Result<Option<DFlashDrafter>> {
    let Some((draft_config, weights)) = prepare_dflash(econfig, target)? else {
        return Ok(None);
    };
    let draft_dtype = crate::utils::get_dtype(None);
    let drafter = DFlashDrafter::new(
        &draft_config,
        &weights,
        comm,
        draft_dtype,
        device,
        econfig.num_speculative_tokens,
    )?;
    Ok(Some(drafter))
}
