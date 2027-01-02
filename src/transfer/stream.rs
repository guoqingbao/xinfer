// src/transfer/stream.rs
//! Segmented state-stream transport.
//!
//! Bulk state (the `SwapState` ship package and the `FinishedPrefillData` KV
//! return) no longer travels as one monolithic msgpack frame. Instead the
//! sender emits a small `StateStreamHeader` frame followed by N raw
//! `[4B len][bytes]` spans whose bytes reassemble, in order, into the exact
//! serialized payload. The header carries:
//!   * the demux key (`stream_id`) + routing (`seq_id`, `kind`),
//!   * the **datapath** (`DataPath`) so the same framing can later carry an
//!     RDMA / GDS / Nvmesh transport that delivers the bytes out-of-band
//!     (the receiver then pulls from the advertised buffer instead of
//!     waiting for segments),
//!   * the size layout (`total_bytes`, `segment_bytes`, `n_segments`) so the
//!     receiver pre-allocates once and detects truncation by byte count.
//!
//! Segments are sized to a block-aligned multiple by the caller so a completed
//! segment maps to whole KV/GDN rows, enabling rapid host->GPU clearing.

use serde::{Deserialize, Serialize};

/// Default segment payload size (4 MiB). Kept a multiple of a typical KV block
/// so segments never straddle a pool row boundary.
pub const DEFAULT_SEGMENT_BYTES: usize = 4 * 1024 * 1024;

/// Per-frame garbage guard. Bulk now streams in `DEFAULT_SEGMENT_BYTES`
/// segments, so a single frame above this is corrupt/malicious, not state.
pub const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;

/// How the bytes of a stream reach the receiver.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DataPath {
    /// Segments ride the PD control stream (the current path).
    TcpSegmented,
    /// Future: the payload is written into a registered remote buffer and the
    /// peer pulls it over RDMA; only the header travels on the stream
    /// (`n_segments == 0`). The descriptor fields are carried today so a
    /// future transport can serialize them without a wire-format break.
    RDMA {
        rkey: u64,
        vaddr: u64,
        length: u64,
    },
}

impl DataPath {
    /// True when the bytes are delivered out-of-band (the receiver must pull,
    /// not wait for segments).
    pub fn is_out_of_band(&self) -> bool {
        matches!(self, DataPath::RDMA { .. })
    }
}

/// What the reassembled payload deserializes into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamKind {
    /// A `swap::SwapState` (the D->P ship package: KV delta + GDN wholesale).
    SwapState,
    /// A `FinishedPrefillData` (the P->D KV return: handle + GDN blobs).
    KvReturn,
    /// Untyped payload (reserved; dispatch warns and drops).
    Generic,
}

/// The stream descriptor (the first frame of every bulk transfer).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateStreamHeader {
    /// Demux key: unique per sender Communicator, per stream.
    pub stream_id: u64,
    /// Routing key (the sequence the state belongs to).
    pub seq_id: usize,
    /// The payload's logical type (drives receiver dispatch).
    pub kind: StreamKind,
    /// The transport that delivers the bytes.
    pub datapath: DataPath,
    /// Total reassembled payload length in bytes.
    pub total_bytes: usize,
    /// Per-segment payload size (block-aligned).
    pub segment_bytes: usize,
    /// Number of raw `[4B len][bytes]` spans that follow (0 for out-of-band).
    pub n_segments: u32,
    /// Per-segment byte lengths. The prefix-sum of `layout` is each segment's
    /// write offset on both sides, and `layout.sum() == total_bytes` (the
    /// completion / truncation invariant). Computed by [`StateStreamHeader::build`].
    pub layout: Vec<u32>,
    /// The boundary the receiver already holds (`[0, delta_start)`).
    pub delta_start: usize,
    /// The boundary the shipped state is wholesale at.
    pub delta_end: usize,
    /// Hash of `tokens[delta_start..delta_end)` (the GDN/validate hook).
    pub prefix_hash: u64,
    /// Schedule the GDN stream ahead of the KV tail (gate-critical).
    pub gdn_first: bool,
}

impl StateStreamHeader {
    /// Build a header for a payload of `total_bytes`, computing the segment
    /// layout. `segment_bytes` defaults to [`DEFAULT_SEGMENT_BYTES`].
    pub fn build(
        stream_id: u64,
        seq_id: usize,
        kind: StreamKind,
        datapath: DataPath,
        total_bytes: usize,
        delta_start: usize,
        delta_end: usize,
        prefix_hash: u64,
        gdn_first: bool,
    ) -> Self {
        let segment_bytes = DEFAULT_SEGMENT_BYTES.max(1);
        let mut layout = Vec::new();
        let mut off = 0usize;
        while off < total_bytes {
            let take = (total_bytes - off).min(segment_bytes) as u32;
            layout.push(take);
            off += take as usize;
        }
        // The layout must account for exactly `total_bytes` (sender writes these
        // spans; receiver fills `buf` to this count). Reject a drifting split early.
        debug_assert_eq!(
            layout.iter().map(|&l| l as u64).sum::<u64>() as usize,
            total_bytes
        );
        let n_segments = layout.len();
        Self {
            stream_id,
            seq_id,
            kind,
            datapath,
            total_bytes,
            segment_bytes,
            n_segments: n_segments as u32,
            layout,
            delta_start,
            delta_end,
            prefix_hash,
            gdn_first,
        }
    }
}

/// The receiver-side accumulator for one in-flight stream.
#[derive(Debug)]
pub struct StreamReassembler {
    header: StateStreamHeader,
    buf: Vec<u8>,
    received: usize,
}

impl StreamReassembler {
    pub fn new(header: StateStreamHeader) -> Self {
        // Pre-allocate once (no growth reallocation); clamp to a sane ceiling
        // so a corrupt header cannot force an unbounded allocation.
        let cap = header.total_bytes.min(MAX_FRAME_BYTES * 16);
        Self {
            header,
            buf: Vec::with_capacity(cap),
            received: 0,
        }
    }

    #[inline]
    pub fn header(&self) -> &StateStreamHeader {
        &self.header
    }

    /// Append a segment's bytes. Returns `true` once the full payload has
    /// arrived (byte-count complete, independent of the `last` flag).
    #[inline]
    pub fn push(&mut self, bytes: &[u8]) -> bool {
        self.buf.extend_from_slice(bytes);
        self.received += bytes.len();
        self.received >= self.header.total_bytes
    }

    /// Take the reassembled payload (leaves an empty buffer).
    #[inline]
    pub fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf)
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.received >= self.header.total_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_segment_layout() {
        let h = StateStreamHeader::build(1, 7, StreamKind::SwapState, DataPath::TcpSegmented, 10 * 1024 * 1024 + 5, 64, 128, 0xABCD, true);
        assert_eq!(h.n_segments, 3); // ceil(10MiB+5 / 4MiB)
        assert_eq!(h.segment_bytes, DEFAULT_SEGMENT_BYTES);
    }

    #[test]
    fn reassembler_completes_on_byte_count() {
        let h = StateStreamHeader::build(1, 0, StreamKind::KvReturn, DataPath::TcpSegmented, 6, 0, 0, 0, false);
        let mut r = StreamReassembler::new(h);
        assert!(!r.push(b"abc"));
        assert!(!r.push(b"de"));
        assert!(r.push(b"f"));
        assert_eq!(r.take(), b"abcdef".to_vec());
    }
}