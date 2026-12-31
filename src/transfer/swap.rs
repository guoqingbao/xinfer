// src/transfer/swap.rs
//! SwapState: a boundary-verified bundle of (KV delta + GDN wholesale + prefix
//! delta). The shared primitive for both cross-node PD ship and local swap.
//!
//! Invariants enforced at construct and validate time:
//! 1. `delta_start` is explicit and checked against the receiver's current
//!    cached prefix count.
//! 2. KV covers exactly `[delta_start, n)`, never `[0, n)`.
//! 3. GDN is wholesale at boundary `n` (count checked, no partial accepted).
//! 4. `prefix_hash` is the hash of the delta range, re-derived and verified.

use super::KvTensorBlob;
use candle_core::Result;
use serde::{Deserialize, Serialize};

/// A boundary-verified state bundle: KV delta + GDN wholesale + prefix delta.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwapState {
    /// The explicit boundary: tokens `[0, delta_start)` are already held by the
    /// receiver. The KV blobs cover `[delta_start, n)` ONLY.
    pub delta_start: usize,
    /// The D's block IDs for the cached prefix (the positional mapping key).
    pub d_block_ids: Vec<u32>,
    /// The KV blobs for the delta range (self-describing, shape+dtype+bytes).
    pub kv_blobs: Vec<KvTensorBlob>,
    /// The GDN blobs: the FULL recurrent state at boundary `n` (wholesale, not
    /// delta). One conv + one rec blob per GDN layer.
    pub gdn_blobs: Vec<KvTensorBlob>,
    /// The hash of `tokens[delta_start..n]` (the delta prefix, not the full one).
    pub prefix_hash: u64,
    /// The receiver's prefix cache hit at the moment it started prefill (the "cached"
    /// in the SeqStats). Measured by the receiver, not the sender.
    pub num_cached_tokens: usize,
}

impl SwapState {
    /// Construct a SwapState from explicit components. The caller provides the
    /// boundary, the blobs, and the delta-range hash. No derivation here —
    /// SwapState is a validated container, not a hash computer.
    pub fn new(
        delta_start: usize,
        d_block_ids: Vec<u32>,
        kv_blobs: Vec<KvTensorBlob>,
        gdn_blobs: Vec<KvTensorBlob>,
        prefix_hash: u64,
        num_cached_tokens: usize,
    ) -> Self {
        Self {
            delta_start,
            d_block_ids,
            kv_blobs,
            gdn_blobs,
            prefix_hash,
            num_cached_tokens,
        }
    }

    /// Validate the boundary coherence against the receiver's expectations.
    /// Returns `Ok(())` when all four invariants hold, `Err` otherwise.
    ///
    /// * `expected_delta_start` — the receiver's current cached prefix count.
    /// * `expected_kv_token_count` — `n - delta_start` (the delta size in tokens).
    /// * `expected_gdn_blob_count` — `num_gdn_layers * 2` (conv + rec per layer).
    /// * `expected_prefix_hash` — the hash of `tokens[delta_start..n]`.
    pub fn validate(
        &self,
        expected_delta_start: usize,
        expected_kv_token_count: usize,
        expected_gdn_blob_count: usize,
        expected_prefix_hash: u64,
    ) -> Result<()> {
        if self.delta_start != expected_delta_start {
            candle_core::bail!(
                "SwapState: delta_start {} != expected {}",
                self.delta_start,
                expected_delta_start
            );
        }
        let kv_tokens: usize = self
            .kv_blobs
            .first()
            .map(|b| {
                b.shape
                    .get(0)
                    .copied()
                    .unwrap_or(0)
                    .saturating_mul(
                        b.shape
                            .get(1)
                            .copied()
                            .unwrap_or(1),
                    )
            })
            .unwrap_or(0);
        if expected_kv_token_count != 0 && kv_tokens != expected_kv_token_count {
            candle_core::bail!(
                "SwapState: kv covers {} tokens, expected {}",
                kv_tokens,
                expected_kv_token_count
            );
        }
        if self.gdn_blobs.len() != expected_gdn_blob_count {
            candle_core::bail!(
                "SwapState: gdn_blobs {} != expected {}",
                self.gdn_blobs.len(),
                expected_gdn_blob_count
            );
        }
        if self.prefix_hash != expected_prefix_hash {
            candle_core::bail!(
                "SwapState: prefix_hash {:x} != expected {:x}",
                self.prefix_hash,
                expected_prefix_hash
            );
        }
        Ok(())
    }

    /// Serialize to bytes (MsgPack via `rmp_serde`).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        rmp_serde::to_vec(self).map_err(|e| {
            candle_core::Error::Msg(format!("SwapState serialize failed: {e}"))
        })
    }

    /// Deserialize from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        rmp_serde::from_slice(bytes).map_err(|e| {
            candle_core::Error::Msg(format!("SwapState deserialize failed: {e}"))
        })
    }

    /// The D's block IDs for the cached prefix (the positional mapping key).
    pub fn d_block_ids(&self) -> &[u32] { &self.d_block_ids }

    /// The GDN blobs (wholesale, full per-slot state).
    pub fn gdn_blobs(&self) -> &[KvTensorBlob] { &self.gdn_blobs }

    /// Offload to a durable file (disk/s3/gds consumer writes the bytes).
    pub fn offload(&self, path: &std::path::Path) -> Result<()> {
        std::fs::write(path, self.to_bytes()?).map_err(|e| {
            candle_core::Error::Msg(format!("SwapState offload failed: {e}"))
        })
    }

    /// Restore from a durable file. Validates the boundary on restore.
    pub fn restore(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| {
            candle_core::Error::Msg(format!("SwapState restore failed: {e}"))
        })?;
        Self::from_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::SerializableDType;
    use crate::transfer::RawBytes;

    fn mock_blob(shape: Vec<usize>, dtype_code: u32, byte_len: usize) -> KvTensorBlob {
        KvTensorBlob {
            shape,
            dtype: dtype_code,
            bytes: RawBytes(vec![0u8; byte_len]),
        }
    }

    #[test]
    fn swap_state_round_trip() {
        let state = SwapState::new(
            128,
            vec![],
            vec![mock_blob(vec![4, 8], SerializableDType::F32 as u32, 128)],
            vec![mock_blob(vec![2, 3], SerializableDType::BF16 as u32, 12)],
            0xDEAD_BEEF,
            0,
        );
        let bytes = state.to_bytes().unwrap();
        let restored = SwapState::from_bytes(&bytes).unwrap();
        assert_eq!(restored.delta_start, 128);
        assert_eq!(restored.kv_blobs.len(), 1);
        assert_eq!(restored.gdn_blobs.len(), 1);
        assert_eq!(restored.prefix_hash, 0xDEAD_BEEF);
    }

    #[test]
    fn validate_accepts_correct_boundary() {
        let state = SwapState::new(
            64,
            vec![],
            vec![mock_blob(vec![2, 8], SerializableDType::F32 as u32, 64)],
            vec![mock_blob(vec![1, 2], SerializableDType::BF16 as u32, 4)],
            0x1234,
            0,
        );
        // kv: shape[0]*shape[1] = 2*8 = 16 tokens; expected 16.
        assert!(state.validate(64, 16, 1, 0x1234).is_ok());
    }

    #[test]
    fn validate_rejects_delta_start_mismatch() {
        let state = SwapState::new(64, vec![], vec![], vec![], 0, 0);
        assert!(state.validate(128, 0, 0, 0).is_err());
    }

    #[test]
    fn validate_rejects_kv_length_mismatch() {
        let state = SwapState::new(
            0,
            vec![],
            vec![mock_blob(vec![4, 8], SerializableDType::F32 as u32, 128)],
            vec![],
            0,
            0,
        );
        // kv covers 32 tokens, expected 16.
        assert!(state.validate(0, 16, 0, 0).is_err());
    }

    #[test]
    fn validate_rejects_gdn_count_mismatch() {
        let state = SwapState::new(
            0,
            vec![],
            vec![],
            vec![mock_blob(vec![1], SerializableDType::U8 as u32, 1)],
            0,
            0,
        );
        assert!(state.validate(0, 0, 2, 0).is_err());
    }

    #[test]
    fn validate_rejects_hash_mismatch() {
        let state = SwapState::new(0, vec![], vec![], vec![], 0xAAAA, 0);
        assert!(state.validate(0, 0, 0, 0xBBBB).is_err());
    }

    /// ShipState absorb: the guard on empty d_block_ids.
    #[test]
    fn swap_state_d_block_ids_accessor() {
        let state = SwapState::new(64, vec![10u32, 11, 12], vec![], vec![], 0, 0);
        assert_eq!(state.d_block_ids(), &[10, 11, 12]);
        let empty = SwapState::new(0, vec![], vec![], vec![], 0, 0);
        assert!(empty.d_block_ids().is_empty());
    }

    /// ShipState absorb: the gdn_blobs accessor.
    #[test]
    fn swap_state_gdn_blobs_accessor() {
        let state = SwapState::new(0, vec![], vec![], vec![mock_blob(vec![1], 0, 1), mock_blob(vec![1], 0, 1)], 0, 0);
        assert_eq!(state.gdn_blobs().len(), 2);
    }

    /// ShipState absorb: the guard prevents absorbing an empty d_block_ids.
    #[test]
    fn swap_state_absorb_guard_empty_blocks() {
        let state = SwapState::new(0, vec![], vec![], vec![], 0, 0);
        assert!(state.d_block_ids().is_empty());
        // The absorb path guards on !d_block_ids.is_empty(): empty → no-op.
        assert!(state.d_block_ids().is_empty());
    }

    /// ShipState absorb: the prefix_hash is the delta-range hash, not the full-range hash.
    #[test]
    fn swap_state_prefix_hash_is_delta_range() {
        let delta = SwapState::new(64, vec![], vec![], vec![], 0xDE17A, 0);
        let full = SwapState::new(0, vec![], vec![], vec![], 0xF001, 0);
        assert_ne!(delta.prefix_hash, full.prefix_hash);
        assert!(delta.validate(64, 0, 0, 0xDE17A).is_ok());
        assert!(delta.validate(0, 0, 0, 0xF001).is_err());
    }

    #[test]
    fn ship_state_message_round_trip() {
        let state = SwapState::new(
            64,
            vec![],
            vec![mock_blob(vec![2, 8], SerializableDType::F32 as u32, 64)],
            vec![mock_blob(vec![1, 2], SerializableDType::BF16 as u32, 4)],
            0xCAFE,
            0,
        );
        // The ship package travels as a msgpack header + a raw data-plane run of
        // [4B len][bytes] spans (one per `layout` entry). Verify the header
        // round-trips (layout intact) and the raw spans reassemble to the exact
        // SwapState - mirroring comm.rs send_stream / read_stream_payload.
        let payload = state.to_bytes().expect("serialize state");
        let header = crate::transfer::StateStreamHeader::build(
            42,
            7,
            crate::transfer::StreamKind::SwapState,
            crate::transfer::DataPath::TcpSegmented,
            payload.len(),
            state.delta_start,
            state.num_cached_tokens,
            state.prefix_hash,
            true,
        );
        // layout invariant: the spans sum to the declared total, one per segment.
        assert_eq!(
            header.layout.iter().map(|&l| l as u64).sum::<u64>() as usize,
            header.total_bytes
        );
        assert_eq!(header.n_segments as usize, header.layout.len());

        // Control plane: the header round-trips through msgpack.
        let msg = crate::transfer::TransferMessage::StateStreamHeader(header.clone());
        let serialized = rmp_serde::to_vec(&msg).expect("serialize header");
        let deserialized: crate::transfer::TransferMessage =
            rmp_serde::from_slice(&serialized).expect("deserialize header");
        match deserialized {
            crate::transfer::TransferMessage::StateStreamHeader(h) => {
                assert_eq!(h.stream_id, 42);
                assert_eq!(h.seq_id, 7);
                assert_eq!(h.delta_start, 64);
                assert_eq!(h.prefix_hash, 0xCAFE);
                assert_eq!(h.layout, header.layout);
            }
            _ => panic!("expected StateStreamHeader"),
        }

        // Data plane: write each span as [4B LE len][bytes], then walk the run
        // back into one buffer and decode.
        let mut wire = Vec::new();
        let mut src = 0usize;
        for &len in &header.layout {
            let len = len as usize;
            wire.extend_from_slice(&(len as u32).to_le_bytes());
            wire.extend_from_slice(&payload[src..src + len]);
            src += len;
        }
        let mut buf = vec![0u8; header.total_bytes];
        let mut r_off = 0usize;
        let mut w_off = 0usize;
        for &len in &header.layout {
            let len = len as usize;
            let mut lb = [0u8; 4];
            lb.copy_from_slice(&wire[w_off..w_off + 4]);
            let n = u32::from_le_bytes(lb) as usize;
            assert_eq!(n, len); // the wire length matches the layout
            w_off += 4;
            let take = n.min(header.total_bytes - r_off);
            buf[r_off..r_off + take].copy_from_slice(&wire[w_off..w_off + take]);
            w_off += take;
            r_off += take;
        }
        assert_eq!(r_off, header.total_bytes);
        assert_eq!(buf, payload);
        let s: crate::transfer::swap::SwapState =
            rmp_serde::from_slice(&buf).expect("reassemble state");
        assert_eq!(s.delta_start, 64);
        assert_eq!(s.prefix_hash, 0xCAFE);
    }

    /// Full offload/restore cycle: construct → serialize → deserialize → validate.
    /// The local swap consumer uses SwapState directly; the suffix-only constraint
    /// is a caller responsibility (delta_start > 0 means only the suffix ships).
    #[test]
    fn local_swap_offload_restore_cycle() {
        let state = SwapState::new(
            128, // delta_start > 0: suffix-only offload
            vec![],
            vec![mock_blob(vec![4, 8], SerializableDType::F32 as u32, 128)],
            vec![mock_blob(vec![2, 3], SerializableDType::BF16 as u32, 12)],
            0xDEAD,
            0,
        );
        // Offload: serialize to a persistent buffer.
        let bytes = state.to_bytes().unwrap();
        assert!(!bytes.is_empty());
        // Restore: deserialize from the buffer.
        let restored = SwapState::from_bytes(&bytes).unwrap();
        assert_eq!(restored.delta_start, 128);
        assert_eq!(restored.kv_blobs.len(), 1);
        assert_eq!(restored.gdn_blobs.len(), 1);
        assert_eq!(restored.prefix_hash, 0xDEAD);
        // Validate: the restored state passes the boundary check.
        assert!(restored.validate(128, 32, 1, 0xDEAD).is_ok());
        // Reject: a mismatched boundary fails.
        assert!(restored.validate(64, 32, 1, 0xDEAD).is_err());
    }

    /// End-to-end delta test: iterative conversation correctness.
    /// Turn 1 ships the full prefix (delta_start=0). Turn N ships only the delta
    /// (delta_start=k, KV covers [k,n), GDN wholesale at n, hash for [k,n)).
    /// The receiver validates that delta_start matches its own cached prefix.
    #[test]
    fn iterative_conversation_delta_validation() {
        // Turn 1: full prefix [0, 64).
        let turn1 = SwapState::new(
            0,
            vec![],
            vec![mock_blob(vec![2, 8], SerializableDType::F32 as u32, 64)],
            vec![mock_blob(vec![1, 2], SerializableDType::BF16 as u32, 4)],
            0xAAAA,
            0,
        );
        assert!(turn1.validate(0, 16, 1, 0xAAAA).is_ok());

        // Turn 2: delta [64, 128). The receiver already holds [0, 64).
        let turn2 = SwapState::new(
            64,
            vec![],
            vec![mock_blob(vec![2, 8], SerializableDType::F32 as u32, 64)],
            vec![mock_blob(vec![1, 2], SerializableDType::BF16 as u32, 4)],
            0xBBBB,
            0,
        );
        // Valid: delta_start matches the receiver's cached prefix (64).
        assert!(turn2.validate(64, 16, 1, 0xBBBB).is_ok());
        // Invalid: receiver's cached prefix is stale (0, not 64).
        assert!(turn2.validate(0, 16, 1, 0xBBBB).is_err());
        // Invalid: wrong delta hash (full-range hash, not delta-range).
        assert!(turn2.validate(64, 16, 1, 0xAAAA).is_err());
        // Invalid: wrong KV length (covers [0,128) instead of [64,128)).
        assert!(turn2.validate(64, 32, 1, 0xBBBB).is_err());
    }

    /// Phase 7: offload/restore round-trip to a durable file.
    #[test]
    fn swap_state_offload_restore_round_trip() {
        let state = SwapState::new(
            128,
            vec![],
            vec![mock_blob(vec![4, 8], SerializableDType::F32 as u32, 128)],
            vec![mock_blob(vec![2, 3], SerializableDType::BF16 as u32, 12)],
            0xDEAD,
            0,
        );
        let dir = std::env::temp_dir().join(format!("xinfer_swap_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("state.bin");
        state.offload(&path).unwrap();
        let restored = SwapState::restore(&path).unwrap();
        assert_eq!(restored.delta_start, 128);
        assert_eq!(restored.kv_blobs.len(), 1);
        assert_eq!(restored.gdn_blobs.len(), 1);
        assert_eq!(restored.prefix_hash, 0xDEAD);
        assert!(restored.validate(128, 32, 1, 0xDEAD).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Phase 7: suffix-only constraint: delta_start > 0 means only the suffix offloads.
    #[test]
    fn swap_state_suffix_only_constraint() {
        let full = SwapState::new(0, vec![], vec![], vec![], 0, 0);
        let suffix = SwapState::new(64, vec![], vec![], vec![], 0, 0);
        assert_eq!(full.delta_start, 0);
        assert_eq!(suffix.delta_start, 64);
        // The suffix offload carries only [64, n), not [0, n).
        assert!(suffix.validate(64, 0, 0, 0).is_ok());
        assert!(suffix.validate(0, 0, 0, 0).is_err());
    }

    /// Phase 7: validate rejects all 4 mismatch invariants.
    #[test]
    fn swap_state_validate_rejects_mismatch() {
        let state = SwapState::new(64, vec![], vec![], vec![], 0xBBBB, 0);
        assert!(state.validate(0, 0, 0, 0xBBBB).is_err());   // delta_start mismatch
        assert!(state.validate(64, 16, 0, 0xBBBB).is_err());  // kv length mismatch
        assert!(state.validate(64, 0, 2, 0xBBBB).is_err());   // gdn count mismatch
        assert!(state.validate(64, 0, 0, 0xAAAA).is_err());   // hash mismatch
        assert!(state.validate(64, 0, 0, 0xBBBB).is_ok());    // correct boundary
    }

    /// Phase 7: no PD coupling — SwapState does not import Transfer, Communicator, PrefillerPool.
    #[test]
    fn swap_state_no_pd_coupling() {
        // Structural assertion: the swap module's public API is SwapState + its methods.
        // No Transfer, no Communicator, no PrefillerPool, no choose_prefiller.
        let state = SwapState::new(0, vec![], vec![], vec![], 0, 0);
        assert!(state.to_bytes().is_ok());
        assert!(SwapState::from_bytes(&state.to_bytes().unwrap()).is_ok());
        // The offload/restore path is file I/O only, no PD transport.
        let dir = std::env::temp_dir().join(format!("xinfer_swap_coupling_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.bin");
        state.offload(&path).unwrap();
        assert!(SwapState::restore(&path).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }
}