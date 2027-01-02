use super::{
    engram::{Engram, Pending},
    weights::load_weights,
    Settings, MAX_CONTEXT, V,
};
use crate::models::layers::distributed::{AllReduce, Comm, Rc};
use anyhow::{ensure, Context, Result};
use attention_rs::deepseek_v4::decoder::{Decoder, Plan, Token, BLOCK_SIZE, ENGRAM_LAYERS};
use candle_core::{Device, Tensor};
use std::{collections::VecDeque, path::Path};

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

struct Split {
    exchange: AllReduce,
    rank: usize,
    device: Device,
}

impl Split {
    fn is_last(&self) -> bool {
        self.rank + 1 == self.exchange.world_size()
    }

    // All ranks must use the same page numbers and collective shapes, even
    // when available VRAM and the local prefill workspaces differ.
    fn limits(&self, local: [usize; 4]) -> Result<[usize; 4]> {
        let mut data = vec![0f32; 4 * self.exchange.world_size()];
        for (i, n) in local.iter().enumerate() {
            data[self.rank * 4 + i] = *n as f32;
        }
        let all = self
            .exchange
            .apply(&Tensor::from_slice(&data, data.len(), &self.device)?)?
            .to_vec1::<f32>()?;
        let limits = std::array::from_fn(|i| {
            all.chunks_exact(4)
                .map(|rank| rank[i] as usize)
                .min()
                .unwrap_or(0)
        });
        ensure!(limits.iter().all(|&n| n > 0), "empty V4.1 rank capacity");
        Ok(limits)
    }

    // Only the head rank proposes. Exchange the count even during policy
    // cooldown, so local timing differences can never desynchronize ranks.
    fn share_draft(&self, draft: &mut Vec<u32>) -> Result<()> {
        let mut packet = [0f32; 6];
        packet[0] = draft.len() as f32;
        for (dst, &id) in packet[1..].iter_mut().zip(draft.iter()) {
            *dst = id as f32;
        }
        let data = self
            .exchange
            .apply(&Tensor::from_slice(&packet, 6, &self.device)?)?
            .to_vec1::<f32>()?;
        let n = data[0] as usize;
        ensure!(n <= 5, "invalid DSpark proposal count");
        draft.clear();
        draft.extend(data[1..1 + n].iter().map(|&v| v as u32));
        Ok(())
    }
}

// Only the last rank owns the head. Share up to six exact token IDs so
// every rank commits the same prefix even with independent random seeds.
fn sample_target(
    split: Option<&Split>,
    logits: &Tensor,
    rows: usize,
    sample: impl FnOnce(&Tensor) -> candle_core::Result<Vec<u32>>,
) -> candle_core::Result<Vec<u32>> {
    let Some(pair) = split else {
        return sample(logits);
    };
    let ids = if pair.is_last() {
        let tokens = sample(logits)?;
        Tensor::from_vec(tokens, rows, &pair.device)?.to_dtype(candle_core::DType::F32)?
    } else {
        Tensor::zeros(rows, candle_core::DType::F32, &pair.device)?
    };
    pair.exchange
        .apply(&ids)?
        .to_dtype(candle_core::DType::U32)?
        .to_vec1()
}

pub(super) struct Backend {
    pub(super) decoder: Decoder,
    engram: Option<Engram>,
    pub(super) monitor: super::engram::Monitor,
    split: Option<Split>,
    prefill_limit: usize,
    verify_limit: usize,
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

pub(super) enum Loading {
    Layers(usize),
    Engram(crate::utils::progress::EngramLoad),
}

impl Backend {
    fn load_stage(
        opts: &Settings,
        original: &Path,
        device: &Device,
        rank: usize,
        world: usize,
        mut progress: impl FnMut(usize),
    ) -> Result<(Decoder, Option<Engram>)> {
        let weights = opts.gguf.as_deref().unwrap_or(original);
        let split = world > 1;
        let layers = opts.layers;
        let local_layers = super::partitions(layers, world, opts.draft.is_some())?
            .get(rank)
            .context("invalid V4.1 runner rank")?
            .clone();
        let draft = opts.draft.as_ref().filter(|_| local_layers.end == layers);
        let mut w = load_weights(
            weights,
            original,
            local_layers.clone(),
            local_layers.end == layers,
            draft.is_some(),
        )?;
        if let Some(path) = draft {
            w.draft = Some(Box::new(super::dspark::load(path, layers)?));
        }
        let tables = ENGRAM_LAYERS
            .iter()
            .filter(|&i| local_layers.contains(i))
            .count();
        let engram = if tables > 0 {
            // Fully preloaded tables already have every row in CPU RAM.
            let budget = (!opts.engram_ram).then(|| {
                opts.ngram_cache_mib
                    .unwrap_or_else(super::host_cache::suggested_mib)
                    / (ENGRAM_LAYERS.len() / tables)
            });
            Some(Engram::new(&w, original, local_layers.clone(), budget)?)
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
        Ok((decoder, engram))
    }

    pub(super) fn new(
        opts: &Settings,
        original: &Path,
        device: &Device,
        comm: Rc<Comm>,
        progress: impl Fn(Loading) + Sync,
    ) -> Result<Self> {
        let rank = comm.rank();
        let (mut decoder, mut engram) =
            Self::load_stage(opts, original, device, rank, comm.world_size(), |n| {
                progress(Loading::Layers(n))
            })?;
        let split = comm.world_size() > 1;
        let split = split.then(|| Split {
            exchange: AllReduce::new(comm),
            rank,
            device: device.clone(),
        });
        let mut prefill_limit = MAX_CONTEXT;
        let mut verify_limit = decoder.wave_size();
        if let Some(pair) = &split {
            [
                decoder.num_blocks,
                decoder.max_context,
                prefill_limit,
                verify_limit,
            ] = pair.limits([
                decoder.num_blocks,
                decoder.max_context,
                decoder.prefill_width(MAX_CONTEXT),
                verify_limit,
            ])?;
            crate::log_info!("V4.1 rank {rank}: {} tokens, {prefill_limit} prefill rows, {verify_limit} verification rows", decoder.max_context);
        }
        let num_blocks = decoder.num_blocks;
        let max_context = decoder.max_context;
        if let Some(table) = &mut engram {
            table.preload(rank, |load| progress(Loading::Engram(load)))?;
        }
        Ok(Self {
            decoder,
            split,
            prefill_limit,
            verify_limit,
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

    fn run_wave(
        &mut self,
        wave: &[Token<'_>],
        is_prefill: bool,
        logits: &mut attention_rs::deepseek_v4::decoder::Output,
        pending: &mut [(usize, Pending)],
    ) -> Result<()> {
        let rows = |i: usize, li: usize| {
            let (seq, lookup) = &mut pending[i];
            let engram = self.engram.as_ref().context("missing Engram")?;
            self.monitor.take(
                engram,
                *seq,
                is_prefill,
                &mut lookup[li - engram.first_table],
            )
        };
        match &self.split {
            None => self.decoder.forward(wave, is_prefill, None, logits, rows)?,
            #[cfg(not(all(feature = "cuda", feature = "nccl")))]
            Some(_) => anyhow::bail!("V4.1 layer sharding requires CUDA and NCCL"),
            #[cfg(all(feature = "cuda", feature = "nccl"))]
            Some(pair) => {
                let input = if pair.rank > 0 {
                    Some(pair.exchange.recv_f32(
                        &pair.device,
                        (wave.len(), self.decoder.input_width()),
                        pair.rank - 1,
                    )?)
                } else {
                    None
                };
                if pair.is_last() {
                    self.decoder
                        .forward(wave, is_prefill, input.as_ref(), logits, rows)?;
                } else {
                    let mut state = self.decoder.activations(wave.len())?;
                    self.decoder
                        .forward(wave, is_prefill, input.as_ref(), &mut state, rows)?;
                    pair.exchange
                        .send_f32(&state.into_tensor(), pair.rank + 1)?;
                }
            }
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
        let counts = self.monitor.begin(seq, false);
        let mut pending = Vec::with_capacity(width + 1);
        if let Some(lookup) = &self.engram {
            pending.push((
                seq,
                lookup.request(
                    &self.history.append(pages, position, token)?,
                    &counts,
                    |key| self.decoder.cached_rows(key),
                ),
            ));
        }
        let mut draft = vec![];
        if self.split.as_ref().is_none_or(|pair| pair.is_last())
            && width > 0
            && self.max_context - position >= 5
            && room > 1
        {
            let (ids, confidence) = self.decoder.propose(position, token, pages)?;
            let n = confidence
                .iter()
                .take(width.min(room - 1))
                .take_while(|&&c| c >= 0.5)
                .count();
            draft.extend_from_slice(&ids[..n]);
        }
        if let Some(pair) = &self.split {
            pair.share_draft(&mut draft)?;
            ensure!(
                draft.len() < room,
                "DSpark proposal exceeds available pages"
            );
        }
        let ids = std::iter::once(token)
            .chain(draft.iter().copied())
            .collect::<Vec<_>>();
        if let Some(lookup) = &self.engram {
            for (i, &id) in ids.iter().enumerate().skip(1) {
                pending.push((
                    seq,
                    lookup.request(
                        &self.history.append(pages, position + i, id)?,
                        &counts,
                        |key| self.decoder.cached_rows(key),
                    ),
                ));
            }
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
        for (chunk, group) in rows.chunks(self.verify_limit).enumerate() {
            let base = (chunk * self.verify_limit).min(pending.len());
            self.run_wave(group, false, &mut logits, &mut pending[base..])?;
        }
        if let Some(lookup) = &self.engram {
            self.monitor.report(lookup, seq, false, false, false);
        }
        Ok((draft, logits.into_tensor()))
    }

    pub(super) fn verify_result(
        &self,
        logits: &Tensor,
        draft: &[u32],
        sample: impl FnOnce(&Tensor) -> candle_core::Result<Vec<u32>>,
    ) -> candle_core::Result<crate::speculative::MtpVerifyResult> {
        // Proposals are deterministic. Sample each target row with the request's
        // normal sampler. Only rows through the first mismatch have valid context.
        let target = sample_target(self.split.as_ref(), logits, draft.len() + 1, sample)?;
        crate::speculative::verify::verify_sampled_block(&target, draft)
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
        // Bound lookahead across sequences. Two 1024-token windows hold
        // at most 25.5 MiB of host packets beyond the current decoder wave.
        let window = if is_prefill {
            (1024 / tables.len()).max(1)
        } else {
            1
        };
        while !queries.is_empty() {
            let mut wave = Vec::with_capacity(queries.len());
            let mut pending = Vec::with_capacity(queries.len());
            // A tile spanning different sequences has no common suffix.
            let single = queries.len() == 1;
            let width = if single {
                self.decoder
                    .prefill_width(queries[0].2.len().min(self.prefill_limit))
            } else {
                1
            };
            for (row, pages, range, queue, counts) in &mut queries {
                for _ in 0..width.min(range.len()) {
                    if let Some(engram) = &self.engram {
                        // Issue the next window before draining this one.
                        // History advances exactly once for each queued token.
                        if queue.len() <= window && queue.len() < range.len() {
                            let start = range.start + queue.len();
                            let end = (start + window).min(range.end);
                            let histories = (start..end)
                                .map(|i| self.history.append(pages, positions[i] as usize, ids[i]))
                                .collect::<Result<Vec<_>>>()?;
                            queue.extend(
                                engram.window(&histories, counts, |key| {
                                    self.decoder.cached_rows(key)
                                }),
                            );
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
            self.run_wave(&wave, is_prefill, &mut logits, &mut pending)?;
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
            #[cfg(feature = "cuda")]
            {
                let bytes = attention_rs::workspace::allocated_backend_workspace();
                crate::log_info!(
                    "worker workspace bytes flashinfer={} cutlass={}",
                    bytes.flashinfer,
                    bytes.cutlass
                );
            }
            crate::log_info!("expert totals before={routes},{misses} after={total},{missed}");
        }
        let logits = logits.into_tensor();
        match &self.split {
            Some(pair) => Ok(pair.exchange.apply(&logits)?),
            None => Ok(logits),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(feature = "cuda", feature = "nccl"))]
    #[test]
    #[ignore = "requires two CUDA devices and NCCL"]
    fn dspark_ranks_agree_on_limits_and_proposals() -> Result<()> {
        use crate::models::layers::distributed::Id;
        let id = Id::new().unwrap();
        let runners = [0, 1].map(|rank| {
            std::thread::spawn(move || -> Result<()> {
                let device = Device::new_cuda(rank)?;
                let comm =
                    Comm::from_rank(device.as_cuda_device()?.cuda_device(), rank, 2, id).unwrap();
                let pair = Split {
                    rank,
                    exchange: AllReduce::new(Rc::new(comm)),
                    device,
                };
                let local = [[4096, 262144, 256, 1], [2048, 131072, 1024, 6]];
                assert_eq!(pair.limits(local[rank])?, [2048, 131072, 256, 1]);
                // Simulate eight adjacent stages alternating between two GPUs.
                // Check NaN payloads and signed zero survive every hop.
                let bits = [0x7fc12345, 0x80000000, 0xffff0001, 0x12345678];
                let mut data = Tensor::from_slice(&bits.map(f32::from_bits), (1, 4), &pair.device)?;
                for hop in 0..7 {
                    if rank == hop % 2 {
                        pair.exchange.send_f32(&data, 1 - rank)?;
                    } else {
                        data = pair.exchange.recv_f32(&pair.device, (1, 4), 1 - rank)?;
                        assert!(data
                            .flatten_all()?
                            .to_vec1::<f32>()?
                            .into_iter()
                            .map(f32::to_bits)
                            .eq(bits));
                    }
                }
                // Include zero as a valid ID, the last vocabulary entry,
                // an empty cooldown step and a subsequent partial proposal.
                for expected in [vec![0, 2, 4, 6, V as u32 - 1], vec![], vec![12]] {
                    let mut draft = if rank == 1 { expected.clone() } else { vec![] };
                    pair.share_draft(&mut draft)?;
                    assert_eq!(draft, expected);
                    let mut target = expected.clone();
                    target.push(123);
                    let sampled = sample_target(Some(&pair), &data, target.len(), |_| {
                        assert_eq!(rank, 1);
                        Ok(target.clone())
                    })?;
                    assert_eq!(sampled, target);
                }
                Ok(())
            })
        });
        for runner in runners {
            runner.join().unwrap()?;
        }
        Ok(())
    }

    #[test]
    fn dspark_uses_sampled_target_even_on_mismatch_and_cooldown() -> Result<()> {
        use crate::speculative::verify::verify_sampled_block;
        use crate::utils::logits_processor::{LogitsProcessor, Sampling};
        // Both tokens are equally likely, but greedy always chooses the same ID.
        let strategy = Sampling::All { temperature: 0.7 };
        let processor = LogitsProcessor::from_sampling(42, strategy.clone());
        let logits = Tensor::zeros((3, 2), candle_core::DType::F32, &Device::Cpu)?;
        let mut first = [0; 2];
        for _ in 0..128 {
            let ids = sample_target(None, &logits, 3, |rows| {
                processor.sample_with_strategy(rows, &strategy)
            })?;
            let result = verify_sampled_block(&ids, &[0, 0])?;
            let emitted = result
                .accepted_tokens
                .first()
                .copied()
                .unwrap_or(result.continuation_token);
            assert_eq!(emitted, ids[0]);
            assert_eq!(result.continuation_token, ids[result.num_accepted]);
            first[emitted as usize] += 1;
        }
        assert!(first.iter().all(|&count| count > 0));
        let one = logits.narrow(0, 0, 1)?;
        let ids = sample_target(None, &one, 1, |_| Ok(vec![1]))?;
        assert_eq!(verify_sampled_block(&ids, &[])?.continuation_token, 1);
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_dspark_samples_all_six_target_rows_in_order() -> Result<()> {
        use crate::speculative::verify::verify_sampled_block;
        use crate::utils::logits_processor::{LogitsProcessor, Sampling};

        let dev = Device::new_metal(0)?;
        let strategy = Sampling::All { temperature: 1. };
        let batched = LogitsProcessor::from_sampling(42, strategy.clone());
        let serial = LogitsProcessor::from_sampling(42, strategy.clone());
        let logits = Tensor::zeros((6, V), candle_core::DType::F32, &dev)?;
        let ids = sample_target(None, &logits, 6, |rows| {
            batched.sample_with_strategy(rows, &strategy)
        })?;
        for (row, &id) in ids.iter().enumerate() {
            assert_eq!(
                serial.sample_with_strategy(&logits.narrow(0, row, 1)?, &strategy)?,
                [id]
            );
        }
        assert!(ids.iter().any(|&id| id >= 256));
        let mut draft = ids[..5].to_vec();
        assert_eq!(
            verify_sampled_block(&ids, &draft)?.continuation_token,
            ids[5]
        );
        draft[2] = (draft[2] + 1) % V as u32;
        let result = verify_sampled_block(&ids, &draft)?;
        assert_eq!(result.accepted_tokens, ids[..2]);
        assert_eq!(result.continuation_token, ids[2]);
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_dspark_keeps_matching_prefix_and_target_continuation() -> Result<()> {
        let mut scores = vec![0f32; 6 * V];
        for (row, id) in [11, 12, V - 1, 14, 15, 16].into_iter().enumerate() {
            scores[row * V + id] = 1.;
        }
        let logits = Tensor::from_vec(scores, (6, V), &Device::new_metal(0)?)?;
        let result = crate::speculative::verify_draft_greedy(&logits, &[11, 12, 13, 14, 15])?;
        assert_eq!(result.num_proposed, 5);
        assert_eq!(result.accepted_tokens, [11, 12]);
        assert_eq!(result.continuation_token, V as u32 - 1);
        let result =
            crate::speculative::verify_draft_greedy(&logits, &[11, 12, V as u32 - 1, 14, 15])?;
        assert_eq!(result.num_accepted, 5);
        assert_eq!(result.continuation_token, 16);
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "set XINFER_TEST_GGUF and XINFER_TEST_NGRAM to a matching V4.1 pair"]
    fn metal_gguf_prefill_and_decode() -> Result<()> {
        let cfg = crate::utils::config::EngineConfig {
            weight_file: Some(std::env::var("XINFER_TEST_GGUF")?),
            draft_model: std::env::var("XINFER_TEST_DSPARK").ok(),
            max_model_len: Some(128),
            max_num_seqs: 1,
            ..Default::default()
        };
        let mut model = Backend::new(
            &Settings::read(&cfg, super::super::test_gguf_depth()?)?,
            Path::new(&std::env::var("XINFER_TEST_NGRAM")?),
            &Device::new_metal(0)?,
            Rc::new(Comm::default()),
            |_| {},
        )?;
        let pages = [vec![1, 0]];
        let mut query = |ids: &[u32], positions: &[i64], prefill: bool| -> Result<Vec<f32>> {
            let ends = [ids.len() as u32];
            let logits = model
                .forward(
                    ids,
                    positions,
                    &pages,
                    prefill.then_some(&ends),
                    prefill,
                    &[0],
                )?
                .flatten_all()?
                .to_vec1::<f32>()?;
            ensure!(logits.len() == V && logits.iter().all(|x| x.is_finite()));
            ensure!(logits.iter().any(|&x| x != logits[0]));
            Ok(logits)
        };
        query(&[0, 1000], &[0, 1], true)?;
        let decoded = query(&[1001], &[2], false)?;
        let full = query(&[0, 1000, 1001], &[0, 1, 2], true)?;
        ensure!(decoded == full, "chunked decode changed Metal logits");
        if cfg.draft_model.is_some() {
            let (draft, logits) = model.verify_dspark(0, 1001, 2, &pages[0], 5)?;
            ensure!(logits.dims() == [draft.len() + 1, V]);
            ensure!(logits.get(0)?.to_vec1::<f32>()? == full);
            let verified = crate::speculative::verify_draft_greedy(&logits, &draft)?;
            ensure!(verified.num_accepted <= draft.len());
        }
        Ok(())
    }

    // Replay the same token waves through one stage at a time. Only the
    // boundary tensors survive between stages, so one GPU can exercise
    // every partition with the real checkpoint and CUDA kernels.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires one CUDA GPU, GGUF, Engram and DSpark"]
    fn dspark_logical_stages_match_single_gpu() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let original = std::env::var("XINFER_TEST_NGRAM")?;
        let cfg = crate::utils::config::EngineConfig {
            weight_file: Some(std::env::var("XINFER_TEST_GGUF")?),
            draft_model: Some(std::env::var("XINFER_TEST_DSPARK")?),
            max_model_len: Some(1024),
            max_num_seqs: 1,
            ..Default::default()
        };
        let mut opts = Settings::read(&cfg, super::super::test_gguf_depth()?)?;
        opts.vram_mib.get_or_insert(20000);
        opts.ngram_cache_mib = Some(16);
        opts.engram_ram = false;
        opts.ngram_gpu_cache_mib = Some(0);
        opts.prefill_rows = Some(64);
        opts.cpu_expert_threads = Some(0);
        opts.cpu_draft_threads = Some(0);
        let pages = (0..16u32).rev().collect::<Vec<_>>();
        // Below 16 rows the same expert dot product runs regardless of
        // the number of available slots per rank. Cross the first top-512
        // rerank, then check single decode and the full verification graph.
        let mut waves = vec![(6, true); 86];
        waves.extend([(1, false), (6, false)]);
        let run = |world| -> Result<_> {
            let mut states = vec![None; waves.len()];
            let mut proposal = None;
            for rank in 0..world {
                let (mut decoder, engram) =
                    Backend::load_stage(&opts, Path::new(&original), &device, rank, world, |_| {})?;
                let mut history = History(vec![u32::MAX; opts.max_context]);
                let mut monitor = super::super::engram::Monitor::default();
                let mut pos = 0;
                for (wave, (n, prefill)) in waves.iter().copied().enumerate() {
                    let last = rank + 1 == world;
                    let tokens = (0..n)
                        .map(|i| Token {
                            id: 1000 + ((pos + i) % 113) as u32,
                            position: pos + i,
                            pages: &pages,
                            output: if prefill {
                                (i + 1 == n).then_some(0)
                            } else {
                                Some(i)
                            },
                            uncached_following: 0,
                        })
                        .collect::<Vec<_>>();
                    let mut out = if last {
                        decoder.logits(if prefill { 1 } else { n })?
                    } else {
                        decoder.activations(n)?
                    };
                    let counts = monitor.begin(0, prefill);
                    let mut pending = Vec::new();
                    if let Some(e) = &engram {
                        for t in &tokens {
                            pending.push(e.request(
                                &history.append(&pages, t.position, t.id)?,
                                &counts,
                                |_| None,
                            ));
                        }
                    }
                    decoder.forward(
                        &tokens,
                        prefill,
                        states[wave].as_ref(),
                        &mut out,
                        |i, li| {
                            let e = engram.as_ref().context("missing Engram")?;
                            monitor.take(e, 0, prefill, &mut pending[i][li - e.first_table])
                        },
                    )?;
                    states[wave] = Some(out.into_tensor());
                    pos += n;
                }
                if rank + 1 == world {
                    proposal = Some(decoder.propose(pos, 1037, &pages)?);
                }
            }
            let logits = states
                .into_iter()
                .map(|t| t.unwrap().flatten_all()?.to_vec1::<f32>())
                .collect::<candle_core::Result<Vec<_>>>()?;
            Ok((logits, proposal.unwrap()))
        };
        let (expected, draft) = run(1)?;
        ensure!(expected.iter().flatten().all(|v| v.is_finite()));
        for ranks in [2, 4, 8] {
            let (actual, proposal) = run(ranks)?;
            for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                ensure!(
                    a == b,
                    "{ranks} stages differ at wave {i}, max logit delta {}",
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0f32, f32::max)
                );
            }
            assert_eq!(proposal, draft, "{ranks} stages");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn test_comm(device: &Device) -> Result<Comm> {
        #[cfg(feature = "nccl")]
        return Ok(Comm::from_rank(
            device.as_cuda_device()?.cuda_device(),
            0,
            1,
            crate::models::layers::distributed::Id::new().unwrap(),
        )
        .unwrap());
        #[cfg(not(feature = "nccl"))]
        {
            let _ = device;
            Ok(Comm::default())
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a V4.1 Flash GGUF, original Engram tables and one GPU"]
    fn uncached_suffix_matches_all_logits() -> Result<()> {
        let opts = Settings {
            gguf: Some(std::env::var("XINFER_TEST_GGUF")?.into()),
            auto_context: false,
            max_context: 4096,
            parallelism: 1,
            layers: super::super::test_gguf_depth()?,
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
        let device = Device::new_cuda(0)?;
        let mut model = Backend::new(
            &opts,
            Path::new(&std::env::var("XINFER_TEST_NGRAM")?),
            &device,
            Rc::new(test_comm(&device)?),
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
    #[cfg(feature = "cuda")]
    #[ignore = "requires one GPU, GGUF, Engram and DSpark"]
    fn prefix_window_roundtrip() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let run = |max_context, compact| -> Result<_> {
            let opts = Settings {
                gguf: Some(std::env::var("XINFER_TEST_GGUF")?.into()),
                auto_context: false,
                max_context,
                parallelism: 1,
                layers: super::super::test_gguf_depth()?,
                engram_ram: false,
                ngram_cache_mib: Some(64),
                ngram_gpu_cache_mib: None,
                demand_experts: false,
                uncached_single: false,
                skip_unused_rows: false,
                prefill_rows: Some(256),
                cpu_expert_threads: Some(0),
                cpu_draft_threads: Some(0),
                vram_mib: Some(60000),
                draft: Some(std::env::var("XINFER_TEST_DSPARK")?.into()),
            };
            let comm = test_comm(&device)?;
            let mut model = Backend::new(
                &opts,
                Path::new(&std::env::var("XINFER_TEST_NGRAM")?),
                &device,
                Rc::new(comm),
                |_| {},
            )?;
            assert_eq!(
                opts.plan(0..opts.layers).compact(true, true, 60000 << 20),
                compact
            );
            let pages: Vec<_> = (0..(max_context / BLOCK_SIZE) as u32).rev().collect();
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
            if compact {
                // Overwrite the rolling window repeatedly before restoring.
                query(192, 8448, 3000)?;
                let restored = query(192, 7, 2000)?;
                ensure!(
                    first == restored,
                    "restored prefix changed logits or proposals"
                );
            }
            ensure!(first.0.len() == V && first.0.iter().all(|x| x.is_finite()));
            Ok(first)
        };
        // Keep expert placement and draft execution identical across layouts.
        let paged = run(1024, false)?;
        let ring = run(12288, true)?;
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
