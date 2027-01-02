//! Bounded cache of packed n-gram rows. Four-way sets grow lazily, and a
//! cold read locks only its own set to coalesce concurrent misses.
use anyhow::{ensure, Result};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const WAYS: usize = 4;
struct Set {
    keys: [u32; WAYS],
    rows: Box<[u8]>,
    credit: [u8; WAYS],
    hand: usize,
}
impl Set {
    fn empty(stride: usize) -> Self {
        Self {
            keys: [u32::MAX; WAYS],
            rows: vec![0; stride * WAYS].into_boxed_slice(),
            credit: [0; WAYS],
            hand: 0,
        }
    }
    fn get<const N: usize>(&mut self, key: u32) -> Option<[u8; N]> {
        let i = self.keys.iter().position(|&k| k == key)?;
        // Retain recurring n-grams across scans of unrelated text, but
        // bound the work needed to replace a previously popular entry.
        self.credit[i] = (self.credit[i] + 1).min(3);
        let stride = self.rows.len() / WAYS;
        let mut row = [0; N];
        row[..stride].copy_from_slice(&self.rows[i * stride..(i + 1) * stride]);
        Some(row)
    }
    fn put(&mut self, key: u32, row: &[u8]) -> bool {
        while self.credit[self.hand] > 0 {
            self.credit[self.hand] -= 1;
            self.hand = (self.hand + 1) % WAYS;
        }
        let evicted = self.keys[self.hand] != u32::MAX;
        self.keys[self.hand] = key;
        let stride = self.rows.len() / WAYS;
        let start = self.hand * stride;
        self.rows[start..start + stride].copy_from_slice(&row[..stride]);
        self.hand = (self.hand + 1) % WAYS;
        evicted
    }
}
type Bucket = Mutex<Option<Box<Set>>>;
/// N is the consumer's row width. Only the packed prefix is retained in RAM.
pub(crate) struct RowCache<const N: usize> {
    sets: Vec<Bucket>,
    stride: usize,
    pub(crate) used: AtomicU64,
    pub(crate) hits: AtomicU64,
    pub(crate) misses: AtomicU64,
}
impl<const N: usize> RowCache<N> {
    // Account for the directory, keys, packed bytes and both allocations.
    const fn cost(stride: usize) -> usize {
        std::mem::size_of::<Set>() + std::mem::size_of::<Bucket>() + stride * WAYS + 64
    }
    #[cfg(test)]
    pub(crate) const COST: usize = Self::cost(N);

    pub(crate) fn new(bytes: usize) -> Result<Self> {
        Self::packed(bytes, N)
    }

    pub(crate) fn packed(bytes: usize, stride: usize) -> Result<Self> {
        ensure!(
            (1..=N).contains(&stride),
            "invalid n-gram row size {stride} for {N}-byte output"
        );
        let count = bytes / Self::cost(stride);
        let mut sets = Vec::new();
        sets.try_reserve_exact(count)?;
        sets.resize_with(count, Default::default);
        Ok(Self {
            sets,
            stride,
            used: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }
    pub(crate) fn capacity(&self) -> usize {
        self.sets.len() * WAYS
    }
    fn bucket(&self, key: u32) -> &Bucket {
        let hash = key.wrapping_mul(0x9e3779b9);
        &self.sets[(u64::from(hash) * self.sets.len() as u64 >> 32) as usize]
    }
    #[cfg(test)]
    pub(crate) fn read(&self, key: u32, load: impl FnOnce() -> [u8; N]) -> [u8; N] {
        self.read_counted(key, &Counts::default(), load)
    }
    pub(crate) fn read_counted(
        &self,
        key: u32,
        counts: &Counts,
        load: impl FnOnce() -> [u8; N],
    ) -> [u8; N] {
        if self.sets.is_empty() {
            self.misses.fetch_add(1, Relaxed);
            counts.misses.fetch_add(1, Relaxed);
            return load();
        }
        let mut guard = self.bucket(key).lock();
        let set = guard.get_or_insert_with(|| Box::new(Set::empty(self.stride)));
        if let Some(row) = set.get(key) {
            self.hits.fetch_add(1, Relaxed);
            counts.hits.fetch_add(1, Relaxed);
            return row;
        }
        self.misses.fetch_add(1, Relaxed);
        counts.misses.fetch_add(1, Relaxed);
        let row = load();
        if set.put(key, &row) {
            counts.evictions.fetch_add(1, Relaxed);
        } else {
            self.used.fetch_add(1, Relaxed);
        }
        row
    }
    pub(crate) fn try_read(&self, key: u32) -> Option<[u8; N]> {
        if self.sets.is_empty() {
            return None;
        }
        let row = self.bucket(key).try_lock()?.as_mut()?.get(key)?;
        self.hits.fetch_add(1, Relaxed);
        Some(row)
    }
}

#[derive(Default)]
pub(crate) struct Counts {
    pub(crate) hits: AtomicU64,
    pub(crate) gpu: AtomicU64,
    pub(crate) misses: AtomicU64,
    pub(crate) evictions: AtomicU64,
}

/// Cache a mapped GGUF table's native bytes, never expanded activations.
/// Only the common 128-wide table formats allocate an application cache.
#[cfg(feature = "metal")]
pub(crate) enum PackedRows {
    Iq4(RowCache<72>),
    Q8(RowCache<136>),
    Half(RowCache<256>),
    Uncached,
}

#[cfg(feature = "metal")]
impl PackedRows {
    pub(crate) fn new(stride: usize, bytes: usize) -> Result<Self> {
        Ok(match (stride, bytes) {
            (_, 0) => Self::Uncached,
            (72, _) => Self::Iq4(RowCache::new(bytes)?),
            (136, _) => Self::Q8(RowCache::new(bytes)?),
            (256, _) => Self::Half(RowCache::new(bytes)?),
            _ => Self::Uncached,
        })
    }

    pub(crate) fn gather(
        &self,
        src: &[u8],
        ids: &[i64],
        dst: &mut [u8],
        stride: usize,
        mapped: bool,
    ) -> candle_core::Result<()> {
        use rayon::prelude::*;
        if stride == 0
            || ids.len().checked_mul(stride) != Some(dst.len())
            || ids
                .iter()
                .any(|&i| i < 0 || i >= i64::from(u32::MAX) || i as usize >= src.len() / stride)
        {
            candle_core::bail!("Invalid packed row extent or index");
        }
        match self {
            Self::Iq4(c) if stride == 72 => c.gather(src, ids, dst),
            Self::Q8(c) if stride == 136 => c.gather(src, ids, dst),
            Self::Half(c) if stride == 256 => c.gather(src, ids, dst),
            _ => {
                let copy = |(out, &id): (&mut [u8], &i64)| {
                    let offset = id as usize * stride;
                    out.copy_from_slice(&src[offset..offset + stride])
                };
                if mapped && ids.len() >= 8 {
                    dst.par_chunks_exact_mut(stride)
                        .zip(ids)
                        .with_min_len(2)
                        .for_each(copy);
                } else {
                    dst.chunks_exact_mut(stride).zip(ids).for_each(copy);
                }
            }
        }
        Ok(())
    }
}

#[cfg(feature = "metal")]
impl<const N: usize> RowCache<N> {
    fn gather(&self, src: &[u8], ids: &[i64], dst: &mut [u8]) {
        use rayon::prelude::*;
        // Decode often repeats every row. Probe locally before waking workers
        // to service the remaining independent page faults.
        let mut hits = 0u32;
        if ids.len() <= 32 {
            for (i, (out, &id)) in dst.chunks_exact_mut(N).zip(ids).enumerate() {
                if let Some(row) = self.try_read(id as u32) {
                    out.copy_from_slice(&row);
                    hits |= 1 << i;
                }
            }
        }
        let pending = ids.len() - hits.count_ones() as usize;
        if pending == 0 {
            return;
        }
        let counts = Counts::default();
        let copy = |(i, out): (usize, &mut [u8])| {
            if i < 32 && hits & (1 << i) != 0 {
                return;
            }
            let id = ids[i] as u32;
            let offset = id as usize * N;
            let row =
                self.read_counted(id, &counts, || src[offset..offset + N].try_into().unwrap());
            out.copy_from_slice(&row);
        };
        if pending >= 4 {
            dst.par_chunks_exact_mut(N)
                .enumerate()
                .with_min_len(2)
                .for_each(copy);
        } else {
            dst.chunks_exact_mut(N).enumerate().for_each(copy);
        }
    }
}

#[cfg(all(feature = "metal", test))]
#[test]
fn packed_rows_reuse_across_queries_and_preserve_order() -> candle_core::Result<()> {
    let cache = PackedRows::new(136, 64 * 1024).unwrap();
    let PackedRows::Q8(c) = &cache else {
        unreachable!()
    };
    let data: Vec<_> = (0..136 * 64).map(|i| (i / 136) as u8).collect();
    let check = |ids: &[i64], hits, misses| -> candle_core::Result<()> {
        let mut bytes = vec![0; ids.len() * 136];
        cache.gather(&data, ids, &mut bytes, 136, true)?;
        for (&id, row) in ids.iter().zip(bytes.chunks_exact(136)) {
            assert_eq!(row, [id as u8; 136]);
        }
        assert_eq!(
            (c.hits.load(Relaxed), c.misses.load(Relaxed)),
            (hits, misses)
        );
        Ok(())
    };
    let first: Vec<_> = (0..16).collect();
    let changed: Vec<_> = (0..8).chain(16..24).collect();
    check(&first, 0, 16)?;
    check(&changed, 8, 24)?;
    check(&first, 24, 24)?;
    check(&[7; 64], 88, 24)?;
    assert!(cache
        .gather(&data, &[-1], &mut [0; 136], 136, true)
        .is_err());
    assert!(cache
        .gather(&data, &[64], &mut [0; 136], 136, true)
        .is_err());
    Ok(())
}

#[test]
fn packed_stride_is_independent_of_output_width() -> Result<()> {
    assert!(RowCache::<64>::packed(4096, 0).is_err());
    assert!(RowCache::<64>::packed(4096, 65).is_err());
    for stride in [1, 13, 32, 63, 64] {
        let bytes = RowCache::<64>::cost(stride);
        let cache = RowCache::<64>::packed(bytes, stride)?;
        assert_eq!(cache.capacity(), WAYS);
        for i in 0..WAYS {
            let mut row = [0; 64];
            row[..stride].fill(1 + i as u8);
            assert_eq!(cache.read(i as u32, || row), row);
            assert_eq!(cache.try_read(i as u32), Some(row));
        }
    }
    Ok(())
}
