// src/core/block_manager.rs
use super::prefix_cache::{PrefixCache, PrefixCacheConfig, PrefixCacheUpdate, PrefixMatch};
use super::runner::RunnerType;
use super::sequence::{Sequence, SequenceStatus};
use crate::def_broadcast_message_to_runners;
use crate::runner::{receive_local, send_local, MessageType};
use crate::transfer::{swap::SwapState, KvTensorBlob};
use crate::utils::env::{mamba_snapshot_block_stride_blocks, MAMBA_SNAPSHOT_BLOCK_STRIDE_ENV};
use crate::utils::image::ImageData;
use candle_core::Result;
use interprocess::{local_socket::Stream as LocalStream, TryClone};
use parking_lot::RwLock;
use rayon::iter::IntoParallelIterator;
use rayon::iter::ParallelIterator;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct Block {
    pub id: usize,
    pub ref_count: usize,
}

impl Block {
    pub fn reset(&mut self) {
        self.ref_count = 1;
    }
}

#[derive(Debug, Clone)]
struct SeqSwapState {
    prefix_block_count: usize,
    cpu_block_ids: Vec<usize>,
}

pub struct BlockManager {
    blocks: Vec<Block>,
    free_block_ids: VecDeque<usize>,
    used_block_ids: HashSet<usize>,
    // CPU blocks (for swapping)
    cpu_blocks: Vec<Block>,
    free_cpu_block_ids: VecDeque<usize>,
    // mapping for swapped sequences: seq.id -> Vec<cpu_block_id>
    swapped_map: HashMap<usize, Vec<usize>>,
    // prefix-cache mode: sequence-owned suffix blocks swapped to CPU, prefix stays on GPU
    seq_swap_states: HashMap<usize, SeqSwapState>,
    block_size: usize,
    runners: Arc<RwLock<RunnerType>>,
    prefix_cache: Option<PrefixCache>,
    mamba_prefix_enabled: bool,
    mamba_snapshot_block_stride_blocks: usize,
    mamba_prefix_hashes_by_block: HashMap<usize, HashSet<u64>>,
    mamba_prefix_block_by_hash: HashMap<u64, usize>,
}

impl BlockManager {
    pub fn new(
        runners: Arc<RwLock<RunnerType>>,
        num_blocks: usize,
        num_cpu_blocks: usize,
        block_size: usize,
        prefix_cache: PrefixCacheConfig,
        mamba_prefix_enabled: bool,
        mamba_snapshot_default_stride_blocks: usize,
    ) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut free_block_ids = VecDeque::with_capacity(num_blocks);

        for i in 0..num_blocks {
            blocks.push(Block {
                id: i,
                ref_count: 0,
            });
            free_block_ids.push_back(i);
        }

        let mut cpu_blocks = Vec::with_capacity(num_cpu_blocks);
        let mut free_cpu_block_ids = VecDeque::with_capacity(num_cpu_blocks);
        for i in 0..num_cpu_blocks {
            cpu_blocks.push(Block {
                id: i,
                ref_count: 0,
            });
            free_cpu_block_ids.push_back(i);
        }

        let prefix_cache = if prefix_cache.enabled && prefix_cache.max_cached_blocks > 0 {
            Some(PrefixCache::new(block_size, prefix_cache))
        } else {
            None
        };
        let mamba_snapshot_block_stride_blocks =
            mamba_snapshot_block_stride_blocks(mamba_snapshot_default_stride_blocks);
        if mamba_prefix_enabled {
            crate::log_info!(
                "Hybrid mamba snapshot capture stride: {} block(s) ({} tokens), default follows prefill chunk size and can be overridden by {}.",
                mamba_snapshot_block_stride_blocks,
                mamba_snapshot_block_stride_blocks.saturating_mul(block_size),
                MAMBA_SNAPSHOT_BLOCK_STRIDE_ENV
            );
        }

        Self {
            blocks,
            free_block_ids,
            used_block_ids: HashSet::new(),
            cpu_blocks,
            free_cpu_block_ids,
            swapped_map: HashMap::new(),
            seq_swap_states: HashMap::new(),
            block_size,
            runners,
            prefix_cache,
            mamba_prefix_enabled,
            mamba_snapshot_block_stride_blocks,
            mamba_prefix_hashes_by_block: HashMap::new(),
            mamba_prefix_block_by_hash: HashMap::new(),
        }
    }

    fn allocate_block(&mut self, block_id: usize) -> &mut Block {
        let block = &mut self.blocks[block_id];
        assert_eq!(block.ref_count, 0);
        block.reset();
        self.used_block_ids.insert(block_id);
        block
    }

    fn allocate_fresh(&mut self, seq: &mut Sequence) -> Result<()> {
        if self.free_block_ids.len() < seq.num_blocks() {
            candle_core::bail!("Insufficient free KV blocks for prompt");
        }
        seq.num_cached_tokens = 0;
        seq.prefix_hit_tokens = 0;
        seq.mamba_prefix_hash = None;
        seq.clear_mamba_prefix_warmup();
        for _ in 0..seq.num_blocks() {
            let block_id = self
                .free_block_ids
                .pop_front()
                .ok_or_else(|| candle_core::Error::msg("No free blocks available, retry later!"))?;
            self.allocate_block(block_id);
            seq.block_table.push(block_id as u32);
        }
        if let Some(last_block_id) = seq.block_table.last() {
            self.clear_blocks_guard(vec![*last_block_id], "allocate_fresh/last_block");
        }
        Ok(())
    }

    fn deallocate_block(&mut self, block_id: usize) {
        assert_eq!(self.blocks[block_id].ref_count, 0);
        if self.used_block_ids.remove(&block_id) {
            self.free_block_ids.push_back(block_id);
        }
    }

    /// Allocate a single free block and return its ID, or None if no blocks available.
    pub fn alloc_free_block(&mut self) -> Option<usize> {
        let block_id = self.free_block_ids.pop_front()?;
        self.allocate_block(block_id);
        Some(block_id)
    }

    fn image_prefix_seed(images: &ImageData) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        images.raw.hash(&mut hasher);
        images.shape.hash(&mut hasher);
        images.patches.hash(&mut hasher);
        hasher.finish()
    }

    /// Compute the image seed and the block index at which it should be applied.
    /// Returns (None, None) when:
    ///  - no images are attached, or
    ///  - the model has no `image_token_id` (non-VL model where images don't
    ///    affect the KV cache), or
    ///  - no image placeholder tokens appear in the token sequence.
    ///
    /// When (Some(seed), Some(block)) is returned, blocks *before* `block` can
    /// be matched/inserted with the same hashes as the image-free case, while
    /// the seed is mixed in starting at `block`.
    fn image_seed_and_block(
        images: &ImageData,
        tokens: &[u32],
        block_size: usize,
    ) -> (Option<u64>, Option<usize>) {
        let Some(image_token_id) = images.image_token_id else {
            return (None, None);
        };
        let Some(first_pos) = tokens.iter().position(|&id| id == image_token_id) else {
            return (None, None);
        };
        let seed = Self::image_prefix_seed(images);
        (Some(seed), Some(first_pos / block_size))
    }

    fn reusable_prefix(&mut self, seq: &Sequence) -> PrefixMatch {
        let Some(mut cache) = self.prefix_cache.take() else {
            return PrefixMatch {
                matched_blocks: 0,
                last_hash: None,
            };
        };
        let (_, matched) = self.match_for_sequence(&mut cache, seq);
        self.prefix_cache = Some(cache);
        matched
    }

    pub fn required_blocks(&mut self, seq: &Sequence) -> usize {
        seq.num_blocks()
            .saturating_sub(self.reusable_prefix(seq).matched_blocks)
    }

    /// Evicting a reusable block costs at least as much prompt space as it
    /// frees, and losing a hybrid snapshot can invalidate many more blocks.
    pub(crate) fn make_room_for_prompt(
        &mut self,
        seq: &Sequence,
        decode_blocks: usize,
    ) -> (usize, usize) {
        let matched = self.reusable_prefix(seq);
        let prompt = seq.num_blocks().saturating_sub(matched.matched_blocks);
        let evicted =
            self.evict_until_free(prompt.saturating_add(decode_blocks), matched.last_hash);
        (prompt, evicted)
    }

    pub fn can_allocate(&mut self, seq: &Sequence) -> bool {
        self.free_block_ids.len() >= self.required_blocks(seq)
    }

    pub fn can_allocate_without_prefix(&self, seq: &Sequence) -> bool {
        self.free_block_ids.len() >= seq.num_blocks()
    }

    pub fn allocate(&mut self, seq: &mut Sequence) -> Result<()> {
        assert!(seq.block_table.is_empty());
        if self.prefix_cache.is_some() {
            let mut prefix_cache = self.prefix_cache.take().unwrap();
            let result = self.allocate_with_prefix(seq, &mut prefix_cache);
            self.prefix_cache = Some(prefix_cache);
            result
        } else {
            self.allocate_fresh(seq)
        }
    }

    pub fn allocate_without_prefix(&mut self, seq: &mut Sequence) -> Result<()> {
        assert!(seq.block_table.is_empty());
        self.allocate_fresh(seq)
    }

    pub fn deallocate(&mut self, seq: &Sequence) {
        for &block_id in seq.block_table.iter().rev() {
            self.decrement_block_ref(block_id as usize);
        }
    }

    fn split_prefix_suffix(&self, seq: &Sequence) -> (usize, usize) {
        let table_len = seq.block_table.len();
        if table_len == 0 {
            return (0, 0);
        }

        let mut prefix_blocks = if self.prefix_cache_enabled() {
            (seq.num_cached_tokens / self.block_size).min(table_len)
        } else {
            0
        };

        while prefix_blocks < table_len {
            let block_id = seq.block_table[prefix_blocks] as usize;
            if self.blocks[block_id].ref_count <= 1 {
                break;
            }
            prefix_blocks += 1;
        }

        (prefix_blocks, table_len.saturating_sub(prefix_blocks))
    }

    pub fn can_append(&self, seq: &Sequence) -> bool {
        self.free_block_ids.len() >= seq.num_blocks().saturating_sub(seq.block_table.len())
    }

    // Postprocessing, decode scheduling and speculative verification can
    // all visit the same boundary. Charge only pages we don't already own.
    pub fn may_append(&mut self, seq: &mut Sequence) -> Result<()> {
        if !self.can_append(seq) {
            candle_core::bail!("No free blocks available, retry later!");
        }
        while seq.block_table.len() < seq.num_blocks() {
            seq.block_table
                .push(self.alloc_free_block().expect("capacity checked") as u32);
        }
        Ok(())
    }

    pub fn ensure_allocate(&mut self, seq: &mut Sequence) -> Result<()> {
        let original_len = seq.block_table.len();
        let mut new_blocks = Vec::new();
        for i in seq.block_table.len()..seq.num_blocks() {
            let Some(block_id) = self.free_block_ids.pop_front() else {
                // Keep this operation transactional. Callers commonly retry after
                // a transient allocation failure, so partially extending the
                // sequence here would leak blocks and make the next retry worse.
                while seq.block_table.len() > original_len {
                    if let Some(block_id) = seq.block_table.pop() {
                        self.decrement_block_ref(block_id as usize);
                    }
                }
                candle_core::bail!("No free blocks available, retry later!");
            };
            self.allocate_block(block_id);
            seq.block_table.push(block_id as u32);
            if i + 5 >= seq.num_blocks() {
                new_blocks.push(block_id as u32);
            }
        }
        if !new_blocks.is_empty() {
            self.clear_blocks_guard(new_blocks, "ensure_allocate/new_blocks");
        }
        Ok(())
    }

    fn increment_block_ref(&mut self, block_id: usize) {
        let block = &mut self.blocks[block_id];
        if block.ref_count == 0 {
            self.free_block_ids.retain(|&id| id != block_id);
            self.used_block_ids.insert(block_id);
        }
        block.ref_count += 1;
    }

    fn decrement_block_ref(&mut self, block_id: usize) {
        let block = &mut self.blocks[block_id];
        block.ref_count = block.ref_count.saturating_sub(1);
        if block.ref_count == 0 {
            self.deallocate_block(block_id);
        }
    }

    fn adjusted_matched_blocks(&self, tokens_len: usize, matched_blocks: usize) -> usize {
        let full_blocks = tokens_len / self.block_size;
        if matched_blocks == full_blocks && tokens_len % self.block_size == 0 && matched_blocks > 0
        {
            matched_blocks - 1
        } else {
            matched_blocks
        }
    }

    // Admission and allocation must agree on the exact reusable boundary.
    // Hybrid models need a recurrent snapshot at the end of the matched KV.
    fn match_for_sequence(
        &mut self,
        cache: &mut PrefixCache,
        seq: &Sequence,
    ) -> (usize, PrefixMatch) {
        if !seq.sampling_params.lora_adapters.is_empty() {
            return (
                0,
                PrefixMatch {
                    matched_blocks: 0,
                    last_hash: None,
                },
            );
        }
        let (seed, seed_block) = seq
            .images
            .as_ref()
            .map(|img| Self::image_seed_and_block(img, &seq.token_ids, self.block_size))
            .unwrap_or((None, None));
        let mut hit = cache.match_prefix_with_seed(&seq.token_ids, seed, seed_block);
        let raw = self.adjusted_matched_blocks(seq.len(), hit.matched_blocks);
        while let Some(hash) = hit.last_hash {
            if hit.matched_blocks <= raw {
                if !self.mamba_prefix_enabled {
                    break;
                }
                if self
                    .mamba_prefix_block_by_hash
                    .get(&hash)
                    .is_some_and(|&block| cache.block_id(hash) == Some(block))
                {
                    match self.try_has_mamba_prefix_state(hash) {
                        Ok(true) => break,
                        Ok(false) => self.invalidate_mamba_prefix_hash(hash),
                        Err(e) => {
                            crate::log_warn!(
                                "Failed to query mamba prefix state for seq {}: {}",
                                seq.id,
                                e
                            );
                            return (
                                raw,
                                PrefixMatch {
                                    matched_blocks: 0,
                                    last_hash: None,
                                },
                            );
                        }
                    }
                }
            }
            hit.last_hash = cache.parent_hash(hash);
            hit.matched_blocks -= 1;
        }
        (raw, hit)
    }

    fn allocate_with_prefix(
        &mut self,
        seq: &mut Sequence,
        prefix_cache: &mut PrefixCache,
    ) -> Result<()> {
        let tokens = &seq.token_ids;
        let (raw_matched_blocks, hit) = self.match_for_sequence(prefix_cache, seq);
        let PrefixMatch {
            matched_blocks,
            last_hash,
        } = hit;
        seq.mamba_prefix_hash = if self.mamba_prefix_enabled {
            last_hash
        } else {
            None
        };
        if self.mamba_prefix_enabled {
            if raw_matched_blocks > 0 && matched_blocks == 0 {
                crate::log_info!(
                    "Prefix cache mamba-state miss seq {} (raw {} blocks matched, but no compatible mamba snapshot)",
                    seq.id,
                    raw_matched_blocks
                );
            } else if raw_matched_blocks > matched_blocks {
                crate::log_info!(
                    "Prefix cache mamba-compatible partial hit seq {} (raw {} blocks, mamba {} blocks)",
                    seq.id,
                    raw_matched_blocks,
                    matched_blocks
                );
            }
        }

        if self.free_block_ids.len() < seq.num_blocks().saturating_sub(matched_blocks) {
            candle_core::bail!("Insufficient free KV blocks for uncached prompt suffix");
        }
        let cached_tokens = matched_blocks * self.block_size;
        seq.mamba_prefix_warmup_tokens = self.prefill_checkpoint(
            seq,
            raw_matched_blocks,
            matched_blocks,
            prefix_cache.capacity(),
        );
        if matched_blocks > 0 {
            let cached_percent = cached_tokens as f64 * 100.0 / tokens.len().max(1) as f64;
            crate::log_info!(
                "Prefix cache hit seq {}: {}/{} cached tokens ({:.1}%, {} blocks); raw KV match={} tokens ({} blocks), mamba-compatible={} tokens ({} blocks), reuse boundaries: raw KV block {}, mamba block {}",
                seq.id,
                cached_tokens,
                tokens.len(),
                cached_percent,
                matched_blocks,
                raw_matched_blocks * self.block_size,
                raw_matched_blocks,
                cached_tokens,
                matched_blocks,
                raw_matched_blocks,
                matched_blocks,
            );
            if let Some(hash) = last_hash {
                for block_id in prefix_cache.blocks_for_match(hash) {
                    self.increment_block_ref(block_id);
                    seq.block_table.push(block_id as u32);
                }
            }
        } else if prefix_cache.enabled() && tokens.len() >= self.block_size {
            crate::log_info!(
                "Prefix cache miss seq {} ({} tokens, {} cached blocks, raw_match={} blocks)",
                seq.id,
                tokens.len(),
                prefix_cache.cached_blocks(),
                raw_matched_blocks
            );
        }

        seq.num_cached_tokens = cached_tokens;
        seq.prefix_hit_tokens = cached_tokens;

        let mut new_blocks = Vec::new();
        for _ in seq.block_table.len()..seq.num_blocks() {
            let block_id = self
                .free_block_ids
                .pop_front()
                .ok_or_else(|| candle_core::Error::msg("No free blocks available, retry later!"))?;
            self.allocate_block(block_id);
            seq.block_table.push(block_id as u32);
            new_blocks.push(block_id as u32);
        }
        if !new_blocks.is_empty() {
            self.clear_blocks_guard(new_blocks, "allocate_with_prefix/new_blocks");
        }

        Ok(())
    }

    // Spend at most one extra prefill split. On a continuing tool loop the
    // previous prompt's end is already behind us by the next request. Move
    // the split forward while the state still corresponds to this prompt.
    fn prefill_checkpoint(
        &self,
        seq: &Sequence,
        raw: usize,
        restored: usize,
        capacity: usize,
    ) -> Option<usize> {
        if !self.mamba_prefix_enabled || !seq.sampling_params.lora_adapters.is_empty() {
            return None;
        }
        const MIN_ADVANCE_TOKENS: usize = 256;
        let tail = seq.tool_prefix_limit.unwrap_or(seq.len()) / self.block_size;
        let advanced = tail.saturating_sub(raw) * self.block_size;
        // Avoid paying for an extra forward on small incremental requests.
        // A short shared preamble can match unrelated branches. If most
        // matched pages have no state, repair the known junction first
        // instead of spending the only slot on a speculative continuation.
        let continuing = restored > 0 && restored >= raw.saturating_sub(restored);
        if seq.sampling_params.mcp_mode == Some(true)
            && seq.images.is_none()
            && seq.output_ids.is_empty()
            && tail > 0
            && tail <= capacity
            && tail * self.block_size < seq.len()
            && (raw == 0 || (continuing && advanced >= MIN_ADVANCE_TOKENS))
        {
            return Some(tail * self.block_size);
        }
        let boundary = raw * self.block_size;
        (raw > restored && boundary < seq.len()).then_some(boundary)
    }

    fn snapshot_target(
        &self,
        seq: &Sequence,
        processed_tokens: usize,
    ) -> Option<(u64, usize, bool)> {
        if !self.mamba_prefix_enabled || !seq.sampling_params.lora_adapters.is_empty() {
            return None;
        }
        let Some(prefix_cache) = self.prefix_cache.as_ref() else {
            return None;
        };
        if !prefix_cache.enabled() {
            return None;
        }
        // Do not displace the stable checkpoint with the temporary suffix
        // when a later forward happens to end exactly on a page boundary.
        if processed_tokens > seq.token_ids.len()
            || seq
                .tool_prefix_limit
                .is_some_and(|limit| processed_tokens > limit)
        {
            return None;
        }
        // Recurrent state includes every processed token. A partial page
        // cannot be restored under the hash of the preceding full page.
        let full_blocks = processed_tokens / self.block_size;
        if full_blocks == 0 || processed_tokens % self.block_size != 0 {
            return None;
        }
        let page = *seq.block_table.get(full_blocks - 1)? as usize;
        if page >= self.blocks.len() || full_blocks > prefix_cache.capacity() {
            return None;
        }
        // Keep prompt/prefill captures dense. During decode, capture only at
        // chunk-size boundaries plus the final response boundary so intermediate
        // decode blocks do not churn useful prompt snapshots.
        let final_decode_snapshot = !seq.output_ids.is_empty()
            && matches!(
                seq.status,
                SequenceStatus::Finished | SequenceStatus::Cached | SequenceStatus::FinishSwapped
            );
        if !seq.output_ids.is_empty()
            && !final_decode_snapshot
            && self.mamba_snapshot_block_stride_blocks > 1
            && full_blocks % self.mamba_snapshot_block_stride_blocks != 0
        {
            return None;
        }
        let (seed, seed_block) = seq
            .images
            .as_ref()
            .map(|img| Self::image_seed_and_block(img, &seq.token_ids, self.block_size))
            .unwrap_or((None, None));
        let Some(hash) =
            prefix_cache.hash_for_blocks_with_seed(&seq.token_ids, full_blocks, seed, seed_block)
        else {
            return None;
        };
        // Recomputing an already-cached prefix can use a temporary KV page.
        // Insertion keeps the original page, so track its lifetime instead.
        let block_id = prefix_cache.block_id(hash).unwrap_or(page);
        let preserve_snapshot = seq.output_ids.is_empty() || final_decode_snapshot;
        Some((hash, block_id, preserve_snapshot))
    }

    pub fn capture_mamba_prefix_state(
        &mut self,
        seq: &Sequence,
        processed_tokens: usize,
    ) -> Option<u64> {
        let (hash, block_id, preserve_snapshot) = self.snapshot_target(seq, processed_tokens)?;
        match self.try_capture_mamba_prefix_state(seq.id, hash, preserve_snapshot) {
            Ok(true) => {
                self.bind_mamba_prefix(hash, block_id);
                Some(hash)
            }
            Ok(false) => {
                if processed_tokens == seq.token_ids.len() {
                    crate::log_info!(
                        "Seq {}: mamba prefix snapshot capture returned false at {} tokens (hash {}).",
                        seq.id,
                        processed_tokens,
                        hash
                    );
                }
                None
            }
            Err(e) => {
                crate::log_warn!(
                    "Failed to capture mamba prefix state for seq {} hash {}: {}",
                    seq.id,
                    hash,
                    e
                );
                None
            }
        }
    }

    fn bind_mamba_prefix(&mut self, hash: u64, block_id: usize) {
        if let Some(old) = self.mamba_prefix_block_by_hash.insert(hash, block_id) {
            if old == block_id {
                return;
            }
            if let Some(hashes) = self.mamba_prefix_hashes_by_block.get_mut(&old) {
                hashes.remove(&hash);
                if hashes.is_empty() {
                    self.mamba_prefix_hashes_by_block.remove(&old);
                }
            }
        }
        self.mamba_prefix_hashes_by_block
            .entry(block_id)
            .or_default()
            .insert(hash);
    }

    fn invalidate_mamba_prefix_hash(&mut self, hash: u64) {
        if let Some(block_id) = self.mamba_prefix_block_by_hash.remove(&hash) {
            if let Some(hashes) = self.mamba_prefix_hashes_by_block.get_mut(&block_id) {
                hashes.remove(&hash);
                if hashes.is_empty() {
                    self.mamba_prefix_hashes_by_block.remove(&block_id);
                }
            }
        }
        if let Err(e) = self.try_remove_mamba_prefix_state(hash) {
            crate::log_warn!(
                "Failed to remove invalidated mamba prefix snapshot hash {}: {}",
                hash,
                e
            );
        }
    }

    fn handle_mamba_prefix_evicted_blocks(&mut self, evicted_block_ids: &[usize]) {
        if !self.mamba_prefix_enabled || evicted_block_ids.is_empty() {
            return;
        }

        let mut removed_hashes = 0usize;
        for &block_id in evicted_block_ids {
            if let Some(hashes) = self.mamba_prefix_hashes_by_block.remove(&block_id) {
                for hash in hashes {
                    removed_hashes += 1;
                    self.mamba_prefix_block_by_hash.remove(&hash);
                    if let Err(e) = self.try_remove_mamba_prefix_state(hash) {
                        crate::log_warn!(
                            "Failed to remove mamba prefix snapshot hash {} for evicted block {}: {}",
                            hash,
                            block_id,
                            e
                        );
                    }
                }
            }
        }
        if removed_hashes > 0 {
            crate::log_info!(
                "Removed {} mamba prefix snapshot(s) for {} evicted prefix cache block(s)",
                removed_hashes,
                evicted_block_ids.len()
            );
        }
    }

    pub fn cache_sequence(&mut self, seq: &Sequence) {
        self.cache_computed_prefix(seq, seq.len());
    }

    // A sampled token has no KV entry until the next forward pass.
    pub(super) fn cache_computed_prefix(&mut self, seq: &Sequence, computed: usize) {
        if !seq.sampling_params.lora_adapters.is_empty() {
            return;
        }
        let Some(prefix_cache) = self.prefix_cache.as_mut() else {
            return;
        };
        if !prefix_cache.enabled() {
            return;
        }
        if matches!(
            seq.status,
            SequenceStatus::Swapped | SequenceStatus::FinishSwapped
        ) {
            return;
        }

        let tokens = &seq.token_ids[..computed.min(seq.len())];
        let full_blocks = tokens.len() / self.block_size;
        if full_blocks == 0 {
            return;
        }
        if seq.block_table.len() < full_blocks {
            return;
        }

        let blocks: Vec<usize> = seq
            .block_table
            .iter()
            .take(full_blocks)
            .map(|&id| id as usize)
            .collect();

        crate::log_info!(
            "Prefix cache insert seq {} ({} tokens, {} blocks)",
            seq.id,
            tokens.len(),
            full_blocks
        );

        let (seed, seed_block) = seq
            .images
            .as_ref()
            .map(|img| Self::image_seed_and_block(img, tokens, self.block_size))
            .unwrap_or((None, None));
        let PrefixCacheUpdate { inserted, evicted } =
            prefix_cache.insert_prefix_with_seed(tokens, &blocks, seed, seed_block);
        for block_id in inserted {
            self.increment_block_ref(block_id);
        }
        let evicted_blocks = evicted.clone();
        for block_id in evicted {
            self.decrement_block_ref(block_id);
        }
        self.handle_mamba_prefix_evicted_blocks(&evicted_blocks);
    }

    pub fn prefix_cache_enabled(&self) -> bool {
        self.prefix_cache
            .as_ref()
            .map_or(false, |cache| cache.enabled())
    }

    pub fn prefix_cache_blocks(&self) -> usize {
        self.prefix_cache
            .as_ref()
            .map_or(0, |cache| cache.cached_blocks())
    }

    /// Returns how many tokens of `seq` are already cached in the prefix cache.
    /// Used to decide whether to do local prefill vs transfer to PD server.
    pub fn get_prefix_cache_match_tokens(&mut self, seq: &Sequence) -> usize {
        self.reusable_prefix(seq).matched_blocks * self.block_size
    }

    /// Insert the prefix cache entries for an externally-sourced block set (the
    /// ShipState absorb path): the blocks are ALREADY in the local KV pool. No copy.
    /// No independent allocation. The prefix cache learns the hash→block_id mapping.
    /// Insert the shipped prefix package into the local prefix cache (the
    /// ShipState absorb). `delta_start` is the token boundary the receiver
    /// already holds (its own cached prefix `[0, delta_start)`); the package's
    /// `block_ids` cover the positions `[delta_start/bs, ...)` and are grafted
    /// onto the receiver's chain at that depth (the content-addressed graft,
    /// `PrefixCache::insert_prefix_at`). Returns the chain hash at the
    /// package boundary.
    pub fn insert_shipped_prefix(&mut self, tokens: &[u32], delta_start: usize, block_ids: &[u32]) -> Option<u64> {
        let start_block = (delta_start / self.block_size).min(tokens.len() / self.block_size);
        let n_blocks = block_ids.len().min(tokens.len() / self.block_size - start_block);
        if n_blocks == 0 {
            return None;
        }
        if !self.prefix_cache_enabled() {
            return None;
        }
        let blocks: Vec<usize> = block_ids[..n_blocks].iter().map(|&id| id as usize).collect();
        let hash = {
            let Some(prefix_cache) = self.prefix_cache.as_mut() else {
                return None;
            };
            let PrefixCacheUpdate { inserted, evicted } =
                prefix_cache.insert_prefix_at(tokens, &blocks, start_block, None, None);
            let boundary_hash =
                prefix_cache.hash_for_blocks_with_seed(tokens, start_block + n_blocks, None, None);
            (inserted, evicted, boundary_hash)
        };
        for block_id in hash.0 {
            self.increment_block_ref(block_id);
        }
        let evicted_blocks = hash.1.clone();
        for block_id in hash.1 {
            self.decrement_block_ref(block_id);
        }
        self.handle_mamba_prefix_evicted_blocks(&evicted_blocks);
        hash.2
    }

    /// The GDN (mamba) prefix-state store key for a cached prefix (the same
    /// hash the capture used: the content chain over the token blocks).
    pub fn mamba_prefix_hash(&self, tokens: &[u32], full_blocks: usize) -> Option<u64> {
        self.prefix_cache
            .as_ref()
            .and_then(|pc| pc.hash_for_blocks_with_seed(tokens, full_blocks, None, None))
    }

    /// The decoder's cached block ids for a prompt (the prefix-cache match, the block order).
    /// The reusable prefix blocks for `seq` - the dispatch residence AND the
    /// ShipState package source. For hybrid (GDN/mamba) models this is the
    /// mamba-COMPATIBLE boundary (the last block whose recurrent-state snapshot
    /// is restorable), not the raw KV chain match: a prefill can only resume
    /// where the GDN state is available, so the raw match would over-state the
    /// residence, under-count the delta (keeping an over-threshold follow-up
    /// local) and mis-bound the shipped package. Routes through
    /// `reusable_prefix` - the same primitive the probe, the allocation and the
    /// eviction paths use - so every residence consumer agrees.
    pub fn get_prefix_cache_blocks(&mut self, seq: &Sequence) -> Vec<u32> {
        let hit = self.reusable_prefix(seq);
        let Some(cache) = self.prefix_cache.as_ref() else {
            return Vec::new();
        };
        let blocks = hit
            .last_hash
            .map(|h| cache.blocks_for_match(h))
            .unwrap_or_default();
        blocks.into_iter().map(|b| b as u32).collect()
    }

    pub fn clear_prefix_cache(&mut self) {
        let Some(prefix_cache) = self.prefix_cache.as_mut() else {
            return;
        };
        let evicted = prefix_cache.clear();
        let evicted_blocks = evicted.clone();
        for block_id in evicted {
            self.decrement_block_ref(block_id);
        }
        self.handle_mamba_prefix_evicted_blocks(&evicted_blocks);
    }

    pub fn evict_prefix_cache_blocks(&mut self, num_blocks: usize) -> usize {
        let Some(prefix_cache) = self.prefix_cache.as_mut() else {
            return 0;
        };
        if num_blocks == 0 {
            return 0;
        }
        let evicted = prefix_cache.evict_blocks(num_blocks);
        let evicted_count = evicted.len();
        let evicted_blocks = evicted.clone();
        for block_id in evicted {
            self.decrement_block_ref(block_id);
        }
        self.handle_mamba_prefix_evicted_blocks(&evicted_blocks);
        evicted_count
    }

    pub fn evict_prefix_cache_until_free(&mut self, min_free_blocks: usize) -> usize {
        self.evict_until_free(min_free_blocks, None)
    }

    fn evict_until_free(&mut self, min_free_blocks: usize, keep: Option<u64>) -> usize {
        let mut total_evicted = 0;
        loop {
            if self.free_block_ids.len() >= min_free_blocks {
                break;
            }
            let evicted = {
                let Some(prefix_cache) = self.prefix_cache.as_mut() else {
                    break;
                };
                prefix_cache.evict_blocks_except(min_free_blocks - self.free_block_ids.len(), keep)
            };
            if evicted.is_empty() {
                break;
            }
            total_evicted += evicted.len();
            let evicted_blocks = evicted.clone();
            for block_id in evicted {
                self.decrement_block_ref(block_id);
            }
            self.handle_mamba_prefix_evicted_blocks(&evicted_blocks);
        }
        total_evicted
    }

    fn clear_blocks_guard(&mut self, block_ids: Vec<u32>, context: &str) {
        let mut safe = Vec::new();
        for block_id in block_ids {
            let idx = block_id as usize;
            if idx >= self.blocks.len() {
                crate::log_error!(
                    "ClearBlocks guard: invalid block id {} in {}",
                    block_id,
                    context
                );
                continue;
            }
            let ref_count = self.blocks[idx].ref_count;
            if ref_count > 1 {
                crate::log_error!(
                    "ClearBlocks guard: block {} has ref_count {} in {}, skipping",
                    block_id,
                    ref_count,
                    context
                );
                continue;
            }
            safe.push(block_id);
        }
        if safe.is_empty() {
            return;
        }
        let _ = self.try_clear_blocks(safe);
    }

    pub fn get_num_total_blocks(&self) -> usize {
        self.blocks.len()
    }

    // Retrieve the decoder's shipped state for a sequence (the ShipState absorb path).
    def_broadcast_message_to_runners!(
        pub,
        take_shipped_state_for_prefix,
        take_shipped_state_for_prefix,
        (seq_id: usize),
        MessageType::TakeShippedState,
        (seq_id),
        MessageType::TakeShippedStateResponse,
        Option<SwapState>
    );

    // Apply the decoder's shipped GDN state into the local Mamba slot.
    def_broadcast_message_to_runners!(
        pub,
        apply_shipped_gdn,
        apply_shipped_gdn,
        (seq_id: usize, gdn_blobs: &[KvTensorBlob]),
        MessageType::ApplyShippedGdn,
        ((seq_id, gdn_blobs.to_vec())),
        MessageType::ApplyShippedGdnResponse,
        bool
    );
    pub fn get_num_free_blocks(&self) -> usize {
        self.free_block_ids.len()
    }

    pub fn get_block_size(&self) -> usize {
        self.block_size
    }

    pub fn get_cpu_swap_usage(&self) -> f32 {
        let total_cpu_blocks = self.cpu_blocks.len();
        if total_cpu_blocks == 0 {
            return 0.0;
        }
        (total_cpu_blocks - self.free_cpu_block_ids.len()) as f32 / total_cpu_blocks as f32
    }

    // The east-west leg: the P runner builds the holder's cached-prefix package
    // (KV blobs over the master-supplied block ids + the GDN state restored
    // from the prefix store) and ships it to the D on the PD channel.
    def_broadcast_message_to_runners!(
        pub,
        try_ship_prefix_state,
        ship_prefix_state,
        (seq_id: usize, cached_blocks: &[u32], prefix_len: usize, prefix_hash: u64),
        MessageType::ShipPrefixState,
        (seq_id, cached_blocks.to_vec(), prefix_len, prefix_hash),
        MessageType::ShipPrefixStateResponse,
        bool
    );

    // The package requeue (the pending hold: the package survives until the
    // next pop / the gate service).
    def_broadcast_message_to_runners!(
        pub,
        try_requeue_shipped_state,
        requeue_shipped_state,
        (seq_id: usize, pkg: &SwapState),
        MessageType::RequeueShippedState,
        (seq_id, pkg.clone()),
        MessageType::RequeueShippedStateResponse,
        bool
    );

    // The awareness-gate NACK (the master -> P runner -> the D on the PD channel).
    def_broadcast_message_to_runners!(
        pub,
        try_send_prefill_nack,
        send_prefill_nack,
        (seq_id: usize),
        MessageType::SendPrefillNack,
        (seq_id),
        MessageType::SendPrefillNackResponse,
        bool
    );

    // The ShipState absorb (the master-orchestrated apply: the seq is
    // allocated first, then the package's KV rows + GDN state land in it).
    def_broadcast_message_to_runners!(
        pub,
        try_apply_shipped_state,
        apply_shipped_state,
        (seq: &Sequence, delta_start: usize, d_block_ids: &[u32], kv_blobs: &[KvTensorBlob], gdn_blobs: &[KvTensorBlob]),
        MessageType::ApplyShippedState,
        (seq.clone(), delta_start, d_block_ids.to_vec(), kv_blobs.to_vec(), gdn_blobs.to_vec()),
        MessageType::ApplyShippedStateResponse,
        bool
    );

    // def try_transfer_prefill
    def_broadcast_message_to_runners!(
        pub, // visibility
        try_transfer_prefill, // function name to create
        transfer_prefill, // thread-mode method name
        (seq: &Sequence, d_cached_blocks: &[u32], ship: bool, d_cached_tokens: usize), // arguments
        MessageType::TransferPrefill, // message to send
        (crate::runner::TransferPrefillPayload { seq: seq.clone(), d_cached_blocks: d_cached_blocks.to_vec(), ship, d_cached_tokens }), // message payload
        MessageType::TransferPrefillResponse, // response to match
        crate::runner::TransferPrefillResult // inner return type
    );

    // def try_receive_prefill
    def_broadcast_message_to_runners!(
        pub, // visibility
        try_receive_prefill,
        try_receive_prefill,
        (available_tokens: usize),
        MessageType::ReceivePrefill,
        (available_tokens),
        MessageType::ReceivePrefillResponse,
        (bool, Option<(Sequence, bool, Option<SwapState>)>)
    );

    // def try_check_prefill_status
    def_broadcast_message_to_runners!(
        pub,
        try_check_prefill_status,
        check_prefill_status,
        (seq_id: usize),
        MessageType::CheckPrefillStatus,
        (seq_id),
        MessageType::CheckPrefillStatusResponse,
        u8
    );

    // def try_swap_kvcache
    def_broadcast_message_to_runners!(
        pub,
        try_swap_kvcache,
        swap_kvcache,
        (mappings: HashMap<usize, usize>, swap_in: bool),
        MessageType::KVCacheSwap,
        ((mappings.clone(), swap_in)),
        MessageType::KVCacheSwapResponse,
        bool
    );

    // def try_send_kvcache
    def_broadcast_message_to_runners!(
        pub,
        try_send_kvcache,
        send_kvcache,
        (seq: &Sequence, token: u32),
        MessageType::KvCacheSend,
        ((seq.clone(), token)),
        MessageType::KvCacheSendResponse,
        bool
    );

    // def try_receive_kvcache
    def_broadcast_message_to_runners!(
        pub,
        try_receive_kvcache,
        receive_kvcache,
        (seq: &Sequence),
        MessageType::KvCacheReceive,
        (seq.clone()),
        MessageType::KvCacheReceiveResponse,
        (bool, u32, usize, usize, usize, usize, u64)
    );

    // After the client received prefill kvcache, it can call PD server to release
    // corresponding kvcache backup
    // def try_release_remote_kvcache
    def_broadcast_message_to_runners!(
        pub,
        try_release_remote_kvcache,
        release_remote_kvcache,
        (seq_id: usize),
        MessageType::KvCacheRelease,
        (seq_id),
        MessageType::KvCacheReleaseResponse,
        bool
    );

    // def try_check_kvcache_release
    def_broadcast_message_to_runners!(
        pub,
        try_check_kvcache_release,
        check_kvcache_release,
        (seq_id: usize),
        MessageType::CheckKvCacheRelease,
        (seq_id),
        MessageType::CheckKvCacheReleaseResponse,
        bool
    );

    // Capture and query mamba prefix states for hybrid models.
    def_broadcast_message_to_runners!(
        pub,
        try_capture_mamba_prefix_state,
        capture_mamba_prefix_state,
        (seq_id: usize, hash: u64, preserve: bool),
        MessageType::CaptureMambaPrefixState,
        ((seq_id, hash, preserve)),
        MessageType::CaptureMambaPrefixStateResponse,
        bool,
        |a, b| a && b
    );
    def_broadcast_message_to_runners!(
        pub,
        try_has_mamba_prefix_state,
        has_mamba_prefix_state,
        (hash: u64),
        MessageType::HasMambaPrefixState,
        (hash),
        MessageType::HasMambaPrefixStateResponse,
        bool,
        |a, b| a && b
    );
    def_broadcast_message_to_runners!(
        pub,
        try_remove_mamba_prefix_state,
        remove_mamba_prefix_state,
        (hash: u64),
        MessageType::RemoveMambaPrefixState,
        (hash),
        MessageType::RemoveMambaPrefixStateResponse,
        bool
    );
    // Zero specific blocks
    def_broadcast_message_to_runners!(
        pub,
        try_clear_blocks,
        clear_blocks,
        (block_ids: Vec<u32>),
        MessageType::ClearBlocks,
        (block_ids.clone()),
        MessageType::ClearBlocksResponse,
        bool
    );

    /// Can we swap-out `seq` (i.e., move its GPU blocks to CPU swap space)?
    #[allow(unused)]
    pub fn can_swap_out(&self, seq: &Sequence) -> bool {
        // Need at least as many free CPU blocks as the sequence currently owns.
        #[cfg(feature = "cuda")]
        {
            if self.prefix_cache_enabled() {
                let (prefix_blocks, suffix_blocks) = self.split_prefix_suffix(seq);
                if suffix_blocks == 0 || self.free_cpu_block_ids.len() < suffix_blocks {
                    return false;
                }
                return seq
                    .block_table
                    .iter()
                    .skip(prefix_blocks)
                    .all(|&id| self.blocks[id as usize].ref_count == 1);
            }
            if seq
                .block_table
                .iter()
                .any(|&id| self.blocks[id as usize].ref_count > 1)
            {
                return false;
            }
            let needed = seq.num_blocks();
            self.free_cpu_block_ids.len() > needed
        }
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// Can we swap-in `seq` (i.e., bring its blocks back from CPU to GPU)?
    #[allow(unused)]
    pub fn can_swap_in(&self, seq: &Sequence) -> bool {
        // Need at least as many free GPU blocks as seq.num_blocks()
        #[cfg(feature = "cuda")]
        {
            if let Some(state) = self.seq_swap_states.get(&seq.id) {
                return self.free_block_ids.len() >= state.cpu_block_ids.len();
            }
            self.free_block_ids.len() > seq.num_blocks()
        }
        #[cfg(not(feature = "cuda"))]
        false
    }

    pub fn swap_in_required_blocks(&self, seq: &Sequence) -> usize {
        self.seq_swap_states
            .get(&seq.id)
            .map_or(seq.num_blocks(), |state| state.cpu_block_ids.len())
    }

    pub fn has_partial_cpu_swap(&self, seq_id: usize) -> bool {
        self.seq_swap_states.contains_key(&seq_id)
    }

    pub fn rollback_partial_swap_in_allocation(&mut self, seq: &mut Sequence) {
        let Some(state) = self.seq_swap_states.get(&seq.id) else {
            return;
        };
        let prefix_block_count = state.prefix_block_count;
        while seq.block_table.len() > prefix_block_count {
            if let Some(block_id) = seq.block_table.pop() {
                self.decrement_block_ref(block_id as usize);
            } else {
                break;
            }
        }
    }

    /// Swap out the GPU blocks of `seq` into CPU swap space.
    /// Caller need to deallocate the gpu blocks used in this seq
    pub fn swap_out(&mut self, seq: &mut Sequence) -> Result<()> {
        if self.prefix_cache_enabled() {
            return self.swap_out_suffix(seq);
        }
        let num_blocks = seq.block_table.len();
        if self.free_cpu_block_ids.len() < num_blocks {
            candle_core::bail!("Not enough CPU swap blocks for seq {}", seq.id);
        }

        crate::log_warn!(
            "Swap out sequence {} ({} blocks) to CPU memory",
            seq.id,
            num_blocks,
        );

        // mapping GPU → CPU
        let mut mapping = std::collections::HashMap::new();
        let mut cpu_ids = Vec::with_capacity(num_blocks);

        for &gpu_bid_u32 in &seq.block_table {
            let gpu_bid = gpu_bid_u32 as usize;
            let cpu_bid = self
                .free_cpu_block_ids
                .pop_front()
                .ok_or_else(|| candle_core::Error::msg("No free CPU swap blocks"))?;

            mapping.insert(gpu_bid, cpu_bid);
            cpu_ids.push(cpu_bid);
        }

        // Actual data copy GPU → CPU. Return the CPU blocks to the free list if
        // the runner cannot complete the copy; otherwise a failed preemption
        // would permanently consume swap capacity.
        if let Err(e) = self.copy_kv_cache(mapping.clone(), false) {
            for cpu_bid in cpu_ids {
                self.free_cpu_block_ids.push_back(cpu_bid);
            }
            return Err(e);
        }
        seq.swapped_time = Some(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time went backwards")
                .as_millis() as usize,
        );

        // Update manager bookkeeping
        for (&gpu_bid, &cpu_bid) in &mapping {
            let gpu_block = &mut self.blocks[gpu_bid];
            let cpu_block = &mut self.cpu_blocks[cpu_bid];
            cpu_block.ref_count = gpu_block.ref_count;
        }

        self.swapped_map.insert(seq.id, cpu_ids);

        Ok(())
    }

    fn swap_out_suffix(&mut self, seq: &mut Sequence) -> Result<()> {
        let (prefix_blocks, suffix_blocks) = self.split_prefix_suffix(seq);
        if suffix_blocks == 0 {
            candle_core::bail!("Seq {} has no sequence-owned suffix blocks to swap", seq.id);
        }
        if self.free_cpu_block_ids.len() < suffix_blocks {
            candle_core::bail!("Not enough CPU swap blocks for seq {} suffix", seq.id);
        }

        let suffix_gpu_ids: Vec<usize> = seq
            .block_table
            .iter()
            .skip(prefix_blocks)
            .map(|&id| id as usize)
            .collect();
        if suffix_gpu_ids
            .iter()
            .any(|&block_id| self.blocks[block_id].ref_count != 1)
        {
            candle_core::bail!("Seq {} suffix contains shared KV blocks", seq.id);
        }

        let mut mapping = HashMap::with_capacity(suffix_blocks);
        let mut cpu_ids = Vec::with_capacity(suffix_blocks);
        for &gpu_bid in &suffix_gpu_ids {
            let cpu_bid = self
                .free_cpu_block_ids
                .pop_front()
                .ok_or_else(|| candle_core::Error::msg("No free CPU swap blocks"))?;
            mapping.insert(gpu_bid, cpu_bid);
            cpu_ids.push(cpu_bid);
        }

        if let Err(e) = self.copy_kv_cache(mapping.clone(), false) {
            for cpu_bid in cpu_ids {
                self.free_cpu_block_ids.push_back(cpu_bid);
            }
            return Err(e);
        }

        for (&gpu_bid, &cpu_bid) in &mapping {
            self.cpu_blocks[cpu_bid].ref_count = self.blocks[gpu_bid].ref_count;
        }

        for &gpu_bid in suffix_gpu_ids.iter().rev() {
            self.decrement_block_ref(gpu_bid);
        }
        seq.block_table.truncate(prefix_blocks);
        seq.swapped_time = Some(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time went backwards")
                .as_millis() as usize,
        );

        self.seq_swap_states.insert(
            seq.id,
            SeqSwapState {
                prefix_block_count: prefix_blocks,
                cpu_block_ids: cpu_ids,
            },
        );

        crate::log_warn!(
            "Swap out sequence {} suffix ({} blocks) to CPU; kept {} prefix block(s) on GPU",
            seq.id,
            suffix_blocks,
            prefix_blocks
        );

        Ok(())
    }

    /// Need to preallocate new spaces for the seq before calling this function
    pub fn swap_in(&mut self, seq: &mut Sequence) -> Result<()> {
        if self.seq_swap_states.contains_key(&seq.id) {
            return self.swap_in_suffix(seq);
        }
        let cpu_ids = self
            .swapped_map
            .remove(&seq.id)
            .ok_or_else(|| candle_core::Error::msg("No CPU-swap entry for seq"))?;

        if cpu_ids.len() > seq.block_table.len() {
            // Keep the CPU-side copy intact so the caller can retry after more
            // GPU blocks become available.
            self.swapped_map.insert(seq.id, cpu_ids);
            candle_core::bail!("Insufficient GPU blocks to swap in sequence {}", seq.id);
        }

        // mapping CPU → GPU (reverse)
        let mapping: std::collections::HashMap<usize, usize> = cpu_ids
            .iter()
            .enumerate()
            .map(|(i, &cpu_id)| (cpu_id, seq.block_table[i] as usize))
            .collect();

        // Actual data copy CPU → GPU. Keep the CPU ownership record on failure
        // so the scheduler can retry or explicitly release it.
        if let Err(e) = self.copy_kv_cache(mapping.clone(), true) {
            self.swapped_map.insert(seq.id, cpu_ids);
            return Err(e);
        }

        // Free CPU blocks now that data is back on GPU
        for cpu_bid in cpu_ids {
            let cpu_block = &mut self.cpu_blocks[cpu_bid];
            cpu_block.ref_count = 0;
            self.free_cpu_block_ids.push_back(cpu_bid);
        }

        Ok(())
    }

    fn swap_in_suffix(&mut self, seq: &mut Sequence) -> Result<()> {
        let state = self
            .seq_swap_states
            .get(&seq.id)
            .cloned()
            .ok_or_else(|| candle_core::Error::msg("No partial CPU-swap entry for seq"))?;

        let required_blocks = state
            .prefix_block_count
            .saturating_add(state.cpu_block_ids.len());
        if seq.block_table.len() < required_blocks {
            candle_core::bail!(
                "Insufficient GPU suffix blocks to swap in sequence {}",
                seq.id
            );
        }

        let mapping: HashMap<usize, usize> = state
            .cpu_block_ids
            .iter()
            .enumerate()
            .map(|(i, &cpu_id)| {
                (
                    cpu_id,
                    seq.block_table[state.prefix_block_count + i] as usize,
                )
            })
            .collect();
        let swapped_blocks = mapping.len();

        self.copy_kv_cache(mapping, true)?;

        self.seq_swap_states.remove(&seq.id);
        for cpu_bid in state.cpu_block_ids {
            let cpu_block = &mut self.cpu_blocks[cpu_bid];
            cpu_block.ref_count = 0;
            self.free_cpu_block_ids.push_back(cpu_bid);
        }

        crate::log_warn!(
            "Seq {} suffix swapped in ({} blocks); reused {} GPU prefix block(s).",
            seq.id,
            swapped_blocks,
            state.prefix_block_count
        );

        Ok(())
    }

    pub fn has_cpu_swap(&self, seq_id: usize) -> bool {
        self.swapped_map.contains_key(&seq_id) || self.seq_swap_states.contains_key(&seq_id)
    }

    /// Free CPU-side swap blocks for a seq (if any). Useful for aborts.
    pub fn free_cpu_swap_for_seq(&mut self, seq_id: usize) {
        if let Some(state) = self.seq_swap_states.remove(&seq_id) {
            for cpu_bid in state.cpu_block_ids {
                let cpu_block = &mut self.cpu_blocks[cpu_bid];
                cpu_block.ref_count = 0;
                self.free_cpu_block_ids.push_back(cpu_bid);
            }
        }
        if let Some(cpu_ids) = self.swapped_map.remove(&seq_id) {
            for cpu_bid in cpu_ids {
                let cpu_block = &mut self.cpu_blocks[cpu_bid];
                cpu_block.ref_count = 0;
                self.free_cpu_block_ids.push_back(cpu_bid);
            }
        }
    }

    fn copy_kv_cache(&self, mappings: HashMap<usize, usize>, swap_in: bool) -> Result<()> {
        if self.try_swap_kvcache(mappings, swap_in)? {
            Ok(())
        } else {
            candle_core::bail!(
                "KV cache swap {} was rejected by the runner",
                if swap_in { "in" } else { "out" }
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(blocks: usize) -> BlockManager {
        BlockManager::new(
            Arc::new(RwLock::new(RunnerType::Process(vec![]))),
            blocks,
            0,
            4,
            PrefixCacheConfig {
                enabled: true,
                max_cached_blocks: 4,
            },
            false,
            1,
        )
    }

    #[test]
    fn boundary_allocation_is_idempotent_even_with_no_spare_pages() -> Result<()> {
        let mut pool = pool(2);
        let mut seq = Sequence::new(vec![1; 4], 4, Default::default(), &None, -1);
        pool.may_append(&mut seq)?;
        seq.append_token(2);
        pool.may_append(&mut seq)?;
        assert_eq!(pool.get_num_free_blocks(), 0);
        for _ in 0..3 {
            pool.may_append(&mut seq)?;
            assert_eq!(seq.block_table, [0, 1]);
            seq.append_token(2);
        }
        assert!(pool.can_append(&seq));
        seq.append_token(3);
        assert!(!pool.can_append(&seq));
        assert!(pool.may_append(&mut seq).is_err());
        pool.deallocate(&seq);
        assert_eq!(pool.get_num_free_blocks(), 2);
        Ok(())
    }

    #[test]
    fn admission_protects_reusable_prefix_even_under_decode_pressure() -> Result<()> {
        let mut pool = pool(4);
        for token in [1, 2] {
            let mut seq = Sequence::new(vec![token; 8], 4, Default::default(), &None, -1);
            pool.allocate(&mut seq)?;
            pool.cache_computed_prefix(&seq, 8);
            pool.deallocate(&seq);
        }
        assert_eq!(pool.get_num_free_blocks(), 0);
        let mut prompt = vec![1; 8];
        prompt.push(3);
        let mut seq = Sequence::new(prompt, 4, Default::default(), &None, -1);
        assert_eq!(pool.required_blocks(&seq), 1);
        // Evict both unrelated blocks, even when the matched leaf comes
        // before the unrelated parent in the LRU queue.
        assert_eq!(pool.make_room_for_prompt(&seq, 1), (1, 2));
        assert_eq!(pool.make_room_for_prompt(&seq, 5), (1, 0));
        pool.allocate(&mut seq)?;
        assert_eq!(seq.prefix_hit_tokens, 8);
        assert_eq!(pool.get_num_free_blocks(), 1);
        Ok(())
    }

    #[test]
    fn adapted_requests_neither_read_nor_publish_base_prefixes() -> Result<()> {
        let mut pool = pool(8);
        let mut base = Sequence::new(vec![1; 9], 4, Default::default(), &None, -1);
        pool.allocate(&mut base)?;
        pool.cache_computed_prefix(&base, 8);
        pool.deallocate(&base);
        let mut adapted = Sequence::new(vec![1; 9], 4, Default::default(), &None, -1);
        assert_eq!(pool.get_prefix_cache_match_tokens(&adapted), 8);
        adapted.sampling_params.lora_adapters.push("a".into());
        assert_eq!(pool.get_prefix_cache_match_tokens(&adapted), 0);
        adapted.token_ids[0] = 2;
        pool.allocate(&mut adapted)?;
        assert_eq!(adapted.prefix_hit_tokens, 0);
        pool.cache_computed_prefix(&adapted, 8);
        pool.deallocate(&adapted);
        let next = Sequence::new(adapted.token_ids.clone(), 4, Default::default(), &None, -1);
        assert_eq!(pool.get_prefix_cache_match_tokens(&next), 0);
        Ok(())
    }

    #[test]
    fn matching_kv_without_recurrent_state_is_not_a_hybrid_hit() -> Result<()> {
        let mut pool = pool(6);
        let mut seq = Sequence::new(vec![1; 9], 4, Default::default(), &None, -1);
        pool.allocate(&mut seq)?;
        pool.cache_computed_prefix(&seq, 8);
        pool.deallocate(&seq);
        let mut changed = Sequence::new(vec![1; 9], 4, Default::default(), &None, -1);
        changed.token_ids[5] = 2;
        assert_eq!(pool.get_prefix_cache_match_tokens(&changed), 4);
        pool.mamba_prefix_enabled = true;
        assert_eq!(pool.get_prefix_cache_match_tokens(&changed), 0);
        assert_eq!(pool.make_room_for_prompt(&changed, 0).0, 3);
        pool.allocate(&mut changed)?;
        assert_eq!(changed.prefix_hit_tokens, 0);
        assert_eq!(changed.mamba_prefix_hash, None);
        assert_eq!(changed.mamba_prefix_warmup_tokens, Some(4));
        Ok(())
    }

    #[test]
    fn hybrid_tool_prompt_captures_a_complete_page_before_the_tail() -> Result<()> {
        let mut pool = pool(6);
        pool.mamba_prefix_enabled = true;
        let mut seq = Sequence::new(vec![1; 13], 4, Default::default(), &None, -1);
        seq.sampling_params.mcp_mode = Some(true);
        pool.allocate(&mut seq)?;
        assert_eq!(seq.prefill_chunk_tokens(4096), 12);
        assert_eq!(seq.prefix_hit_tokens, 0);
        seq.num_cached_tokens = 12;
        assert_eq!(seq.prefill_chunk_tokens(4096), 1);
        Ok(())
    }

    #[test]
    fn continuing_tool_loop_moves_only_one_split_and_respects_capacity() {
        let mut pool = pool(8);
        pool.mamba_prefix_enabled = true;
        let mut seq = Sequence::new(vec![1; 517], 4, Default::default(), &None, -1);
        seq.sampling_params.mcp_mode = Some(true);
        // All arguments except the returned target count KV pages.
        assert_eq!(pool.prefill_checkpoint(&seq, 64, 60, 129), Some(516));
        assert_eq!(pool.prefill_checkpoint(&seq, 64, 64, 129), Some(516));
        assert_eq!(pool.prefill_checkpoint(&seq, 64, 0, 129), Some(256));
        assert_eq!(pool.prefill_checkpoint(&seq, 64, 16, 129), Some(256));
        assert_eq!(pool.prefill_checkpoint(&seq, 64, 60, 128), Some(256));
        assert_eq!(pool.prefill_checkpoint(&seq, 100, 100, 129), None);
        seq.num_cached_tokens = 240;
        seq.mamba_prefix_warmup_tokens = pool.prefill_checkpoint(&seq, 64, 60, 129);
        for n in [128, 128, 20, 1] {
            assert_eq!(seq.prefill_chunk_tokens(128), n);
            seq.num_cached_tokens += n;
        }
        seq.sampling_params.mcp_mode = Some(false);
        assert_eq!(pool.prefill_checkpoint(&seq, 64, 64, 129), None);
        seq.sampling_params.mcp_mode = Some(true);
        seq.sampling_params.lora_adapters.push("a".into());
        assert_eq!(pool.prefill_checkpoint(&seq, 64, 60, 129), None);
        seq.sampling_params.lora_adapters.clear();
        pool.mamba_prefix_enabled = false;
        assert_eq!(pool.prefill_checkpoint(&seq, 64, 60, 129), None);
    }

    #[test]
    fn transient_tool_suffix_does_not_displace_a_stable_snapshot() -> Result<()> {
        let mut pool = pool(6);
        pool.mamba_prefix_enabled = true;
        let mut seq = Sequence::new(vec![1; 16], 4, Default::default(), &None, -1);
        seq.sampling_params.mcp_mode = Some(true);
        assert_eq!(pool.prefill_checkpoint(&seq, 0, 0, 4), None);
        seq.tool_prefix_limit = Some(11);
        pool.allocate(&mut seq)?;
        assert_eq!(seq.prefill_chunk_tokens(128), 8);
        assert!(pool.snapshot_target(&seq, 8).is_some());
        assert!(pool.snapshot_target(&seq, 16).is_none());
        Ok(())
    }

    #[test]
    fn snapshot_follows_the_retained_page_across_recompute_and_eviction() -> Result<()> {
        let mut pool = pool(8);
        pool.mamba_prefix_enabled = true;
        let mut seq = Sequence::new(vec![1; 9], 4, Default::default(), &None, -1);
        assert_eq!(pool.snapshot_target(&seq, 8), None);
        pool.allocate(&mut seq)?;
        assert_eq!(pool.snapshot_target(&seq, 0), None);
        assert_eq!(pool.snapshot_target(&seq, 7), None);
        assert_eq!(pool.snapshot_target(&seq, 12), None);
        let (hash, page, _) = pool.snapshot_target(&seq, 8).unwrap();
        pool.cache_computed_prefix(&seq, 8);
        pool.deallocate(&seq);
        seq.clear_block_table();
        seq.mamba_prefix_warmup_tokens = Some(4);
        pool.allocate_without_prefix(&mut seq)?;
        assert_eq!(seq.mamba_prefix_warmup_tokens, None);
        assert_ne!(seq.block_table[1] as usize, page);
        assert_eq!(pool.snapshot_target(&seq, 8), Some((hash, page, true)));
        pool.bind_mamba_prefix(hash, page);
        pool.cache_computed_prefix(&seq, 8);
        seq.token_ids[0] = 2; // same final page contents, different parent
        assert_ne!(pool.snapshot_target(&seq, 8).unwrap().0, hash);
        assert_eq!(pool.evict_prefix_cache_blocks(1), 1);
        assert!(!pool.mamba_prefix_block_by_hash.contains_key(&hash));
        assert!(!pool.mamba_prefix_hashes_by_block.contains_key(&page));
        Ok(())
    }

    #[test]
    fn prefix_usage_excludes_new_prefill_chunks_and_resets_on_fallback() -> Result<()> {
        let mut pool = pool(6);
        let mut seq = Sequence::new(vec![1; 13], 4, Default::default(), &None, -1);
        pool.allocate(&mut seq)?;
        seq.num_cached_tokens += seq.prefill_chunk_tokens(8);
        assert_eq!(seq.prefix_hit_tokens, 0);
        pool.cache_computed_prefix(&seq, 8);
        pool.deallocate(&seq);
        seq.clear_block_table();

        pool.allocate(&mut seq)?;
        assert_eq!(seq.num_cached_tokens, 8);
        seq.num_cached_tokens += seq.prefill_chunk_tokens(4);
        assert_eq!(seq.num_cached_tokens, 12);
        assert_eq!(seq.prefix_hit_tokens, 8);
        pool.deallocate(&seq);
        seq.clear_block_table();

        pool.allocate_without_prefix(&mut seq)?;
        assert_eq!(seq.prefix_hit_tokens, 0);
        Ok(())
    }

    #[test]
    fn steering_reuses_only_complete_prompt_pages() -> Result<()> {
        for (prefilled, generated, expected) in [(6, 0, 4), (8, 0, 8), (8, 5, 8)] {
            let mut pool = pool(6);
            let mut seq = Sequence::new(vec![1; 11], 4, Default::default(), &None, -1);
            pool.allocate(&mut seq)?;
            seq.num_cached_tokens = prefilled;
            for _ in 0..generated {
                seq.append_token(2);
                pool.ensure_allocate(&mut seq)?;
            }
            pool.cache_computed_prefix(&seq, seq.processed_prompt_tokens());
            pool.deallocate(&seq);
            assert_eq!(pool.prefix_cache_blocks() * 4, expected);
            // Even if the next instruction happens to match a discarded token,
            // that generation must never become part of the cached prompt.
            let mut steered =
                Sequence::new(seq.token_ids.clone(), 4, Default::default(), &None, -1);
            steered.append_token(3);
            pool.allocate(&mut steered)?;
            assert_eq!(steered.prefix_hit_tokens, expected);
            pool.deallocate(&steered);
            pool.clear_prefix_cache();
            assert_eq!(pool.get_num_free_blocks(), 6);
        }
        Ok(())
    }

    #[test]
    fn never_cache_an_uncomputed_final_token() -> Result<()> {
        let mut pool = pool(2);
        let mut seq = Sequence::new(vec![1; 7], 4, Default::default(), &None, -1);
        pool.may_append(&mut seq)?;
        seq.append_token(2);
        pool.cache_computed_prefix(&seq, 7);
        pool.deallocate(&seq);
        assert_eq!(pool.prefix_cache_blocks(), 1);
        assert_eq!(pool.get_num_free_blocks(), 1);
        assert_eq!(pool.evict_prefix_cache_blocks(1), 1);
        assert_eq!(pool.get_num_free_blocks(), 2);
        Ok(())
    }

    #[test]
    fn failed_prompt_allocation_keeps_free_list_intact() {
        let mut pool = pool(1);
        let mut seq = Sequence::new(vec![1; 5], 4, Default::default(), &None, -1);
        assert!(pool.allocate(&mut seq).is_err());
        assert!(pool.allocate_without_prefix(&mut seq).is_err());
        assert!(seq.block_table.is_empty());
        assert_eq!(pool.get_num_free_blocks(), 1);
    }
}
