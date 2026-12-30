use super::{
    engram::{Engram, Pending},
    weights::load_weights,
    Settings, MAX_CONTEXT, V,
};
use crate::models::layers::distributed::{AllReduce, Comm, Rc};
use anyhow::{ensure, Context, Result};
use attention_rs::deepseek_v4::decoder::{Decoder, Plan, Token, BLOCK_SIZE};
use candle_core::{Device, Tensor};
use std::{collections::VecDeque, path::Path};
use tokenizers::Tokenizer;

/// Keep the three preceding Engram tokens accessible across chunk boundaries,
/// prefix reuse, and reassignment of requests to streams.
struct History(Vec<u32>);

impl History {
    fn append(&mut self, pages: &[u32], p: usize, id: u32) -> Result<[u32; 4]> {
        ensure!(
            (id as usize) < V && p < MAX_CONTEXT,
            "invalid token or position"
        );
        let mut window = [2; 4];
        for back in 0..=3.min(p) {
            let pos = p - back;
            let block = *pages.get(pos / BLOCK_SIZE).context("short block table")? as usize;
            let slot = self
                .0
                .get_mut(block * BLOCK_SIZE + pos % BLOCK_SIZE)
                .context("block out of range")?;
            if back == 0 {
                *slot = id;
            }
            ensure!(*slot != u32::MAX, "missing Engram prefix at {pos}");
            window[3 - back] = *slot;
        }
        Ok(window)
    }
}

pub(super) struct Backend {
    pub(super) decoder: Decoder,
    engram: Option<Engram>,
    pub(super) monitor: super::engram::Monitor,
    exchange: Option<AllReduce>,
    rank: usize,
    history: History,
    pub(super) policy: super::dspark::Policy,
    max_context: usize,
    report_experts: bool,
    skip_unused_rows: bool,
}
impl Settings {
    pub(super) fn plan(&self, local_layers: std::ops::Range<usize>) -> Plan {
        Plan {
            auto_context: self.auto_context,
            local_layers,
            max_context: self.max_context,
            layers: self.layers,
            num_blocks: self.max_context.div_ceil(BLOCK_SIZE) * self.parallelism,
            parallelism: self.parallelism,
            demand_experts: self.demand_experts,
            prefill_rows: self.prefill_rows,
            uncached_single: self.uncached_single,
            cpu_expert_threads: self.cpu_expert_threads,
            cpu_draft_threads: self.cpu_draft_threads,
            vram_mib: self.vram_mib,
            engram_cache_mib: self.ngram_gpu_cache_mib,
        }
    }
}

impl Backend {
    pub(super) fn new(
        opts: &Settings,
        original: &Path,
        device: &Device,
        comm: Rc<Comm>,
        mut progress: impl FnMut(usize),
    ) -> Result<Self> {
        let weights = opts.gguf.as_deref().unwrap_or(original);
        let rank = comm.rank();
        let split = comm.world_size() == 2;
        let layers = opts.layers;
        if layers < 40 {
            crate::log_warn!("Partial V4.1 diagnostic run with {layers} layers");
        }
        // Layer 20 starts an independent KV compressor. The only state
        // crossing this boundary is four residuals and the delayed pre-mix.
        let local_layers = match (comm.world_size(), rank) {
            (1, 0) => 0..layers,
            (2, 0) if layers > 20 => 0..20,
            (2, 1) if layers > 20 => 20..layers,
            _ => anyhow::bail!("invalid V4.1 runner partition"),
        };
        let mut w = load_weights(
            weights,
            original,
            local_layers.clone(),
            local_layers.end == layers,
        )?;
        if let Some(path) = &opts.draft {
            w.draft = Some(Box::new(super::dspark::load(path)?));
        }
        let mut engram = if rank == 0 {
            let base = if original.is_file() {
                original.parent().context("missing metadata directory")?
            } else {
                original
            };
            let tokenizer = Tokenizer::from_file(base.join("tokenizer.json"))
                .map_err(|e| anyhow::anyhow!("tokenizer in {}: {e}", original.display()))?;
            // Fully preloaded tables already have every row in CPU RAM.
            let budget = (!opts.engram_ram).then_some(opts.ngram_cache_mib.unwrap_or(2048));
            Some(Engram::new(&w, &tokenizer, layers, budget)?)
        } else {
            None
        };
        let decoder = Decoder::new_with_progress(&w, &opts.plan(local_layers), device, |loaded| {
            // Equal update counts are required across IPC ranks. Only
            // report intermediate layers for the single-shard loader.
            if !split && loaded < layers {
                progress(loaded);
            }
        })?;
        let num_blocks = decoder.num_blocks;
        let max_context = decoder.max_context;
        if let Some(table) = &mut engram {
            table.preload()?;
        }
        Ok(Self {
            decoder,
            exchange: split.then(|| AllReduce::new(comm)),
            rank,
            engram,
            monitor: Default::default(),
            max_context,
            skip_unused_rows: opts.skip_unused_rows,
            report_experts: std::env::var("XINFER_V4_EXPERT_STATS").as_deref() == Ok("1"),
            policy: Default::default(),
            history: History(vec![u32::MAX; num_blocks * BLOCK_SIZE]),
        })
    }

    pub(super) fn clear_blocks(&mut self, blocks: &[u32]) -> candle_core::Result<()> {
        for &block in blocks {
            let start = block as usize * BLOCK_SIZE;
            self.history
                .0
                .get_mut(start..start + BLOCK_SIZE)
                .ok_or_else(|| candle_core::Error::msg("invalid V4.1 page"))?
                .fill(u32::MAX);
        }
        Ok(())
    }

    // The draft and target use separate paged storage. Verification writes
    // only the current suffix. Unaccepted positions are outside the committed
    // sequence length and are overwritten before any later attention reads.
    pub(super) fn verify_dspark(
        &mut self,
        seq: usize,
        token: u32,
        position: usize,
        pages: &[u32],
        width: usize,
    ) -> Result<(Vec<u32>, Tensor)> {
        let room = self
            .max_context
            .min(pages.len() * BLOCK_SIZE)
            .saturating_sub(position);
        ensure!(room > 0 && width <= 5);
        // Overlap known-token Engram misses with the DSpark proposal.
        let lookup = self.engram.as_ref().context("missing Engram")?;
        let counts = self.monitor.begin(seq, false);
        let mut pending = Vec::with_capacity(width + 1);
        pending.push(lookup.request(
            &self.history.append(pages, position, token)?,
            true,
            &counts,
            |key| self.decoder.cached_rows(key),
        ));
        let mut draft = vec![];
        if width > 0 && self.max_context - position >= 5 && room > 1 {
            let (ids, confidence) = self.decoder.propose(position, token, pages)?;
            let n = confidence
                .iter()
                .take(width.min(room - 1))
                .take_while(|&&c| c >= 0.5)
                .count();
            draft.extend_from_slice(&ids[..n]);
        }
        let ids = std::iter::once(token)
            .chain(draft.iter().copied())
            .collect::<Vec<_>>();
        for (i, &id) in ids.iter().enumerate().skip(1) {
            pending.push(lookup.request(
                &self.history.append(pages, position + i, id)?,
                true,
                &counts,
                |key| self.decoder.cached_rows(key),
            ));
        }
        let mut logits = self.decoder.logits(ids.len())?;
        let rows = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| Token {
                position: position + i,
                id,
                pages,
                output: Some(i),
                uncached_following: 0,
            })
            .collect::<Vec<_>>();
        for (chunk, group) in rows.chunks(self.decoder.wave_size()).enumerate() {
            let base = chunk * self.decoder.wave_size();
            self.decoder
                .forward(group, false, None, &mut logits, |r, layer| {
                    self.monitor
                        .take(lookup, seq, false, &mut pending[base + r][layer])
                })?;
        }
        self.monitor.report(lookup, seq, false, false, false);
        Ok((draft, logits.into_tensor()))
    }

    pub(super) fn forward(
        &mut self,
        ids: &[u32],
        positions: &[i64],
        tables: &[Vec<u32>],
        ends: Option<&[u32]>,
        is_prefill: bool,
        seqs: &[usize],
    ) -> Result<Tensor> {
        ensure!(!tables.is_empty() && ids.len() == positions.len());
        ensure!(ends.map_or(ids.len(), <[u32]>::len) == tables.len());
        ensure!(seqs.len() == tables.len());
        let mut start = 0;
        let mut queries = Vec::with_capacity(tables.len());
        for (row, pages) in tables.iter().enumerate() {
            let end = ends.map_or(row + 1, |e| e[row] as usize);
            ensure!(
                start < end && end <= ids.len(),
                "invalid cumulative query lengths"
            );
            let first = usize::try_from(positions[start])?;
            ensure!(first < MAX_CONTEXT && first + end - start <= MAX_CONTEXT);
            ensure!(
                positions[start..end]
                    .iter()
                    .enumerate()
                    .all(|(i, &p)| p as usize == first + i),
                "non-contiguous positions"
            );
            if is_prefill && first > 0 {
                self.decoder.restore_prefix(first, pages)?;
            }
            let counts = self.monitor.begin(seqs[row], is_prefill);
            queries.push((row, pages, start..end, VecDeque::<Pending>::new(), counts));
            start = end;
        }
        ensure!(start == ids.len());
        // Read per-layer diagnostic counters only at prompt boundaries.
        let before = if self.report_experts && ids.len() > tables.len() {
            if let Some(engram) = &self.engram {
                let (hits, misses) = engram.stats();
                crate::log_info!("Engram cache rows hits={hits} misses={misses}");
            }
            Some(self.decoder.stats()?)
        } else {
            None
        };
        let mut logits = self.decoder.logits(tables.len())?;
        // Pipeline adjacent positions when there is a single prompt. Only the
        // last position of each row needs a vocabulary projection.
        while !queries.is_empty() {
            let mut wave = Vec::with_capacity(queries.len());
            let mut pending = Vec::with_capacity(queries.len());
            // A tile spanning different sequences has no common suffix.
            let single = queries.len() == 1;
            let width = if single {
                self.decoder.prefill_width(queries[0].2.len())
            } else {
                1
            };
            for (row, pages, range, queue, counts) in &mut queries {
                for _ in 0..width.min(range.len()) {
                    if let Some(engram) = &self.engram {
                        while queue.len() < 8.min(range.len()) {
                            let i = range.start + queue.len();
                            let history =
                                self.history.append(pages, positions[i] as usize, ids[i])?;
                            queue.push_back(engram.request(
                                &history,
                                ids.len() < 12,
                                counts,
                                |key| self.decoder.cached_rows(key),
                            ));
                        }
                        pending
                            .push((seqs[*row], queue.pop_front().context("empty Engram queue")?));
                    }
                    let i = range.start;
                    range.start += 1;
                    wave.push(Token {
                        position: positions[i] as usize,
                        id: ids[i],
                        pages,
                        output: (range.len() == 0).then_some(*row),
                        uncached_following: if single && self.skip_unused_rows {
                            range.len()
                        } else {
                            0
                        },
                    });
                }
            }
            let rows = |i: usize, li: usize| {
                let (seq, lookup) = &mut pending[i];
                self.monitor.take(
                    self.engram.as_ref().context("missing Engram")?,
                    *seq,
                    is_prefill,
                    &mut lookup[li],
                )
            };
            if let Some(exchange) = &self.exchange {
                // Only the producing rank writes to each zero-initialized
                // tensor. Use the runner's existing NCCL collective so both
                // ranks see identical logits for sampling.
                let mut state = self.decoder.activations(wave.len())?;
                if self.rank == 0 {
                    self.decoder
                        .forward(&wave, is_prefill, None, &mut state, rows)?;
                }
                let state = exchange.apply(&state.into_tensor())?;
                if self.rank == 1 {
                    self.decoder.forward(
                        &wave,
                        is_prefill,
                        Some(&state),
                        &mut logits,
                        |_, _| anyhow::bail!("unexpected Engram on rank 1"),
                    )?;
                }
            } else {
                self.decoder
                    .forward(&wave, is_prefill, None, &mut logits, rows)?;
            }
            if let Some(e) = &self.engram {
                for (row, _, range, _, _) in &queries {
                    self.monitor.report(
                        e,
                        seqs[*row],
                        is_prefill,
                        false,
                        is_prefill && range.len() == 0,
                    );
                }
            }
            queries.retain(|(_, _, range, _, _)| range.len() != 0);
        }
        if let Some([routes, misses, _]) = before {
            let [total, missed, _] = self.decoder.stats()?;
            let bytes = attention_rs::workspace::allocated_backend_workspace();
            crate::log_info!(
                "worker workspace bytes flashinfer={} cutlass={}",
                bytes.flashinfer,
                bytes.cutlass
            );
            crate::log_info!("expert totals before={routes},{misses} after={total},{missed}");
        }
        let logits = logits.into_tensor();
        match &self.exchange {
            Some(exchange) => Ok(exchange.apply(&logits)?),
            None => Ok(logits),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Run with --features cuda and set XINFER_TEST_GGUF and XINFER_TEST_NGRAM.
    #[cfg(not(feature = "nccl"))]
    #[test]
    #[ignore = "requires a V4.1 Flash GGUF, original Engram tables and one GPU"]
    fn uncached_suffix_matches_all_logits() -> Result<()> {
        let opts = Settings {
            gguf: Some(std::env::var("XINFER_TEST_GGUF")?.into()),
            auto_context: false,
            max_context: 4096,
            parallelism: 1,
            layers: 40,
            engram_ram: false,
            ngram_cache_mib: Some(0),
            ngram_gpu_cache_mib: None,
            demand_experts: false,
            uncached_single: true,
            skip_unused_rows: true,
            // Keep the expert dot-product implementation constant when comparing logits.
            prefill_rows: Some(64),
            cpu_expert_threads: None,
            cpu_draft_threads: None,
            vram_mib: None,
            draft: std::env::var_os("XINFER_TEST_DSPARK").map(Into::into),
        };
        let mut model = Backend::new(
            &opts,
            Path::new(&std::env::var("XINFER_TEST_NGRAM")?),
            &Device::new_cuda(0)?,
            Rc::new(Comm::default()),
            |_| {},
        )?;
        let pages: Vec<_> = (0..64u32).rev().collect();
        let run = |model: &mut Backend, skip| -> Result<_> {
            model.skip_unused_rows = skip;
            model.clear_blocks(&pages)?;
            let mut results = vec![];
            let mut drafts = vec![];
            let mut pos = 0;
            // A non-aligned long prompt, a continuation crossing another
            // window, then the first decode position on the same pages.
            for len in [2813u32, 133, 1] {
                let ids = (pos..pos + len).map(|i| 1000 + i % 113).collect::<Vec<_>>();
                let positions = (pos..pos + len).map(i64::from).collect::<Vec<_>>();
                let logits = model.forward(
                    &ids,
                    &positions,
                    std::slice::from_ref(&pages),
                    (len > 1).then_some(&[len][..]),
                    len > 1,
                    &[0],
                )?;
                results.push(logits.flatten_all()?.to_vec1::<f32>()?);
                pos += len;
                if opts.draft.is_some() {
                    drafts.push(model.decoder.propose(pos as usize, 1037, &pages)?);
                }
            }
            Ok((results, drafts))
        };
        let (skipped, skipped_drafts) = run(&mut model, true)?;
        let (full, full_drafts) = run(&mut model, false)?;
        assert_eq!(skipped_drafts, full_drafts);
        for (a, b) in skipped.iter().zip(&full) {
            assert_eq!(a.len(), V);
            assert!(b.iter().all(|x| x.is_finite()));
            let differences = a.iter().zip(b).filter(|(x, y)| x != y).count();
            assert_eq!(differences, 0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires one GPU, GGUF, Engram and DSpark"]
    fn prefix_window_roundtrip() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let run = |cap| -> Result<_> {
            let opts = Settings {
                gguf: Some(std::env::var("XINFER_TEST_GGUF")?.into()),
                auto_context: false,
                max_context: 4096,
                parallelism: 1,
                layers: 40,
                engram_ram: false,
                ngram_cache_mib: Some(64),
                ngram_gpu_cache_mib: None,
                demand_experts: false,
                uncached_single: false,
                skip_unused_rows: false,
                prefill_rows: Some(64),
                cpu_expert_threads: None,
                cpu_draft_threads: None,
                vram_mib: Some(cap),
                draft: Some(std::env::var("XINFER_TEST_DSPARK")?.into()),
            };
            #[cfg(feature = "nccl")]
            let comm = Comm::from_rank(
                device.as_cuda_device()?.cuda_device(),
                0,
                1,
                crate::models::layers::distributed::Id::new().unwrap(),
            )
            .unwrap();
            #[cfg(not(feature = "nccl"))]
            let comm = Comm::default();
            let mut model = Backend::new(
                &opts,
                Path::new(&std::env::var("XINFER_TEST_NGRAM")?),
                &device,
                Rc::new(comm),
                |_| {},
            )?;
            let pages: Vec<_> = (0..64u32).rev().collect();
            let mut query = |start: usize, n: usize, base: u32| -> Result<_> {
                let ids = (0..n).map(|i| base + (i % 31) as u32).collect::<Vec<_>>();
                let positions = (start..start + n).map(|i| i as i64).collect::<Vec<_>>();
                let logits = model.forward(
                    &ids,
                    &positions,
                    std::slice::from_ref(&pages),
                    Some(&[n as u32]),
                    true,
                    &[0],
                )?;
                let values = logits.flatten_all()?.to_vec1::<f32>()?;
                let draft = model.decoder.propose(start + n, 1037, &pages)?;
                Ok((values, draft))
            };
            query(0, 192, 1000)?;
            let first = query(192, 7, 2000)?;
            if cap < 20000 {
                query(192, 2176, 3000)?;
                let restored = query(192, 7, 2000)?;
                ensure!(
                    first == restored,
                    "restored prefix changed logits or proposals"
                );
            }
            ensure!(first.0.len() == V && first.0.iter().all(|x| x.is_finite()));
            Ok(first)
        };
        let paged = run(33000)?;
        let ring = run(18000)?;
        ensure!(
            paged == ring,
            "paged and compact logits or DSpark scores differ"
        );
        Ok(())
    }

    #[test]
    fn shared_prefix_independent_suffixes() -> Result<()> {
        let mut h = History(vec![u32::MAX; 3 * BLOCK_SIZE]);
        assert!(h.append(&[2, 1], 64, 101).is_err());
        assert_eq!(h.append(&[2], 0, 0)?, [2, 2, 2, 0]);
        for p in 1..64 {
            h.append(&[2], p, p as u32)?;
        }
        assert_eq!(h.append(&[2, 0], 64, 102)?, [61, 62, 63, 102]);
        assert_eq!(h.append(&[2, 1], 64, 103)?, [61, 62, 63, 103]);
        assert_eq!(h.append(&[2, 0], 65, 104)?, [62, 63, 102, 104]);
        assert_eq!(h.append(&[0], 0, 7)?, [2, 2, 2, 7]);
        assert!(h.append(&[3], 0, 7).is_err());
        Ok(())
    }
}
