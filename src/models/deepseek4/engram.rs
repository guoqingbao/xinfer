use super::V;
use crate::core::CacheStatus;
use anyhow::{ensure, Context, Result};
use attention_rs::deepseek_v4::decoder::{EngramKey, EngramPacket, EngramRows};
use attention_rs::deepseek_v4::decoder::{Raw, Weights};
use candle_core::quantized::gguf_file::Value;
use parking_lot::Mutex;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};
use std::{
    collections::HashMap,
    sync::{
        mpsc::{channel, Receiver},
        Arc,
    },
};
use tokenizers::Tokenizer;
use tokenizers::{
    normalizers::{Lowercase, StripAccents, NFD, NFKC},
    NormalizedString, Normalizer,
};

const MIB: usize = 1 << 20;
pub(super) const ROWS: [usize; 2] = [384006168, 384016682];
// NumPy default_rng(10007 * layer), 2*integers(0, (i64::MAX/99092)/2)+1.
// These constants are specific to the 1017 tokenizer and layers 1 and 14.
const MULT: [[u64; 4]; 2] = [
    [
        76632096046245,
        4839876093313,
        35959672319349,
        73987337458391,
    ],
    [
        67716810739261,
        51510806800915,
        30921347202721,
        82619226485591,
    ],
];

fn token_map(t: &Tokenizer) -> Result<Vec<u64>> {
    let spaces = regex::Regex::new("[ \\t\\r\\n]+")?;
    let mut vocab = HashMap::new();
    let mut ids = Vec::with_capacity(V);
    for i in 0..V as u32 {
        let s = t.decode(&[i], false).map_err(|e| anyhow::anyhow!("{e}"))?;
        let key = if s.contains('\u{fffd}') {
            t.id_to_token(i).context("missing token")?
        } else {
            let mut n = NormalizedString::from(s.as_str());
            for op in [&NFKC as &dyn Normalizer, &NFD, &StripAccents, &Lowercase] {
                op.normalize(&mut n).map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            let text = spaces.replace_all(n.get(), " ");
            if text == " " {
                String::from(" ")
            } else if text.trim().is_empty() {
                s
            } else {
                text.trim().to_owned()
            }
        };
        let next = vocab.len() as u64;
        ids.push(*vocab.entry(key).or_insert(next));
    }
    ensure!(
        vocab.len() == 99092,
        "Engram vocabulary mismatch: {}",
        vocab.len()
    );
    Ok(ids)
}
fn primes() -> [u64; 48] {
    let mut n = 16000000;
    std::array::from_fn(|_| loop {
        n += 1;
        if (2..).take_while(|i| i * i <= n).all(|i| n % i != 0) {
            break n;
        }
    })
}
pub(super) fn array(w: &Weights, key: &str) -> Result<Vec<u64>> {
    w.metadata
        .get(key)
        .with_context(|| format!("missing {key}"))?
        .to_vec()?
        .iter()
        .map(|v| {
            Ok(match v {
                Value::I32(x) => u64::try_from(*x)?,
                Value::I64(x) => u64::try_from(*x)?,
                _ => v.to_u64()?,
            })
        })
        .collect()
}

// The cache owns the packed bytes, including the separate FP8 scales.
// Each layer has a separate key space. Sets grow lazily, and a cold read
// locks only its own four-way set, coalescing concurrent misses.
type Row = [u8; 272];
const WAYS: usize = 4;
struct Set {
    keys: [u32; WAYS],
    rows: [Row; WAYS],
    credit: [u8; WAYS],
    hand: usize,
}
impl Set {
    fn empty() -> Self {
        Self {
            keys: [u32::MAX; WAYS],
            rows: [[0; 272]; WAYS],
            credit: [0; WAYS],
            hand: 0,
        }
    }
    fn get(&mut self, key: u32) -> Option<Row> {
        let i = self.keys.iter().position(|&k| k == key)?;
        // Retain recurring n-grams across scans of unrelated text, but
        // bound the work needed to replace a previously popular entry.
        self.credit[i] = (self.credit[i] + 1).min(3);
        Some(self.rows[i])
    }
    fn put(&mut self, key: u32, row: Row) -> bool {
        while self.credit[self.hand] > 0 {
            self.credit[self.hand] -= 1;
            self.hand = (self.hand + 1) % WAYS;
        }
        let evicted = self.keys[self.hand] != u32::MAX;
        self.keys[self.hand] = key;
        self.rows[self.hand] = row;
        self.hand = (self.hand + 1) % WAYS;
        evicted
    }
}
type Bucket = Mutex<Option<Box<Set>>>;
struct RowCache {
    sets: Vec<Bucket>,
    used: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
}
impl RowCache {
    // Charge the directory as well as payload, keys, and allocation padding.
    const COST: usize = std::mem::size_of::<Set>() + std::mem::size_of::<Bucket>() + 32;
    fn new(bytes: usize) -> Result<Self> {
        let count = bytes / Self::COST;
        let mut sets = Vec::new();
        sets.try_reserve_exact(count)?;
        sets.resize_with(count, Default::default);
        Ok(Self {
            sets,
            used: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }
    fn bucket(&self, key: u32) -> &Bucket {
        let hash = key.wrapping_mul(0x9e3779b9);
        &self.sets[(u64::from(hash) * self.sets.len() as u64 >> 32) as usize]
    }
    #[cfg(test)]
    fn read(&self, key: u32, load: impl FnOnce() -> Row) -> Row {
        self.read_counted(key, &Counts::default(), load)
    }
    fn read_counted(&self, key: u32, counts: &Counts, load: impl FnOnce() -> Row) -> Row {
        if self.sets.is_empty() {
            counts.misses.fetch_add(1, Relaxed);
            return load();
        }
        let mut guard = self.bucket(key).lock();
        let set = guard.get_or_insert_with(|| Box::new(Set::empty()));
        if let Some(row) = set.get(key) {
            self.hits.fetch_add(1, Relaxed);
            counts.hits.fetch_add(1, Relaxed);
            return row;
        }
        self.misses.fetch_add(1, Relaxed);
        counts.misses.fetch_add(1, Relaxed);
        let row = load();
        if set.put(key, row) {
            counts.evictions.fetch_add(1, Relaxed);
        } else {
            self.used.fetch_add(1, Relaxed);
        }
        row
    }
    fn try_read(&self, key: u32) -> Option<Row> {
        if self.sets.is_empty() {
            return None;
        }
        let row = self.bucket(key).try_lock()?.as_mut()?.get(key)?;
        self.hits.fetch_add(1, Relaxed);
        Some(row)
    }
}

struct Table {
    codes: Raw,
    scales: Option<Raw>,
    stride: usize,
    cache: RowCache,
}
impl Table {
    fn raw_row(&self, r: usize) -> Row {
        let mut buf = [0; 272];
        let start = r * self.stride;
        buf[..self.stride].copy_from_slice(&self.codes.bytes()[start..start + self.stride]);
        if let Some(scales) = &self.scales {
            buf[256..264].copy_from_slice(&scales.bytes()[r * 8..r * 8 + 8]);
        }
        buf
    }

    fn read(&self, r: usize, counts: &Counts) -> Row {
        self.cache
            .read_counted(r as u32, counts, || self.raw_row(r))
    }

    // A prompt packet uses 24 independent, often distant file pages. Schedule
    // cold pages before waiting on the first fault. The hint can fail without
    // affecting the ordinary mmap read or the cache's duplicate-miss guard.
    fn packet(&self, rows: [usize; 24], counts: &Counts) -> Box<EngramPacket> {
        #[cfg(target_os = "linux")]
        {
            let mut out = Box::new([[0; 272]; 24]);
            let mut pending = 0u32;
            for (i, &r) in rows.iter().enumerate() {
                if let Some(row) = self.cache.try_read(r as u32) {
                    out[i] = row;
                } else {
                    pending |= 1 << i;
                    let offset = self.codes.range.start + r * self.stride;
                    let _ = self.codes.data.advise_range(
                        memmap2::Advice::WillNeed,
                        offset,
                        self.stride,
                    );
                }
            }
            counts
                .hits
                .fetch_add(24 - u64::from(pending.count_ones()), Relaxed);
            while pending != 0 {
                let i = pending.trailing_zeros() as usize;
                pending &= pending - 1;
                out[i] = self.read(rows[i], counts);
            }
            out
        }
        #[cfg(not(target_os = "linux"))]
        {
            Box::new(rows.map(|r| self.read(r, counts)))
        }
    }
}
#[derive(Default)]
pub(super) struct Counts {
    hits: AtomicU64,
    gpu: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}
#[derive(Default)]
struct Track {
    counts: Arc<Counts>,
    wait: Duration,
    update: Option<Instant>,
    log: Option<Instant>,
}
pub(super) type Observer = Box<dyn FnMut(CacheStatus) + Send + Sync>;
#[derive(Default)]
pub(super) struct Monitor {
    tracks: HashMap<(usize, bool), Track>,
    pub observer: Option<Observer>,
}
impl Monitor {
    pub fn finish(&mut self, seq: usize) {
        self.tracks.remove(&(seq, true));
        self.tracks.remove(&(seq, false));
    }
    pub fn begin(&mut self, seq: usize, prefill: bool) -> Arc<Counts> {
        self.tracks
            .entry((seq, prefill))
            .or_default()
            .counts
            .clone()
    }
    pub fn report(&mut self, e: &Engram, seq: usize, prefill: bool, waiting: bool, end: bool) {
        let Some(t) = self.tracks.get_mut(&(seq, prefill)) else {
            return;
        };
        let misses = t.counts.misses.load(Relaxed);
        if e.resident || (misses == 0 && !end) {
            return;
        }
        if !end
            && t.update
                .is_some_and(|at| at.elapsed() < Duration::from_secs(1))
        {
            return;
        }
        let now = Instant::now();
        t.update = Some(now);
        let log = misses > 0
            && (end
                || t.log
                    .is_none_or(|at| at.elapsed() >= Duration::from_secs(10)));
        let hits = t.counts.hits.load(Relaxed);
        let gpu_hits = t.counts.gpu.load(Relaxed);
        let evictions = t.counts.evictions.load(Relaxed);
        let capacity = e
            .tables
            .iter()
            .map(|t| (t.cache.sets.len() * WAYS) as u64)
            .sum();
        let used = e.tables.iter().map(|t| t.cache.used.load(Relaxed)).sum();
        let wait_ms = t.wait.as_millis() as u64;
        if log {
            t.log = Some(now);
            let phase = if prefill { "prefill" } else { "decode" };
            let rate = 100.0 * (hits + gpu_hits) as f64 / (hits + gpu_hits + misses) as f64;
            crate::log_info!("N-gram cache seq={seq} {phase} misses={misses} hit={rate:.2}% cpu_hits={hits} gpu_hits={gpu_hits} wait={wait_ms}ms evictions={evictions} cpu_rows={used}/{capacity}");
        }
        if let Some(send) = self.observer.as_mut() {
            send(CacheStatus {
                seq,
                prefill,
                hits,
                gpu_hits,
                misses,
                evictions,
                capacity,
                used,
                wait_ms,
                waiting,
                log,
            });
        }
    }
    pub fn take(
        &mut self,
        e: &Engram,
        seq: usize,
        prefill: bool,
        lookup: &mut Lookup,
    ) -> Result<EngramRows> {
        match lookup {
            Lookup::Ready(rows) => rows.take().context("Engram rows already consumed"),
            Lookup::Reading(key, rx) => {
                if let Ok(packet) = rx.try_recv() {
                    return Ok(EngramRows::Host(*key, packet));
                }
                // Measure the runner's exposed wait only. Reader threads run
                // concurrently and their summed I/O time can exceed wall time.
                loop {
                    let start = Instant::now();
                    let result = rx.recv_timeout(Duration::from_millis(250));
                    self.tracks.entry((seq, prefill)).or_default().wait += start.elapsed();
                    self.report(e, seq, prefill, result.is_err(), false);
                    match result {
                        Ok(packet) => return Ok(EngramRows::Host(*key, packet)),
                        Err(RecvTimeoutError::Timeout) => continue,
                        Err(e) => return Err(e.into()),
                    }
                }
            }
        }
    }
}
pub(super) type Pending = Vec<Lookup>;
pub(super) enum Lookup {
    Ready(Option<EngramRows>),
    Reading(EngramKey, Receiver<Box<EngramPacket>>),
}
pub(super) struct Engram {
    pub(super) first_table: usize,
    tables: Vec<Arc<Table>>,
    ids: Vec<u64>,
    sizes: [u64; 48],
    pool: rayon::ThreadPool,
    resident: bool,
    preload_bytes: usize,
}
fn hashes(ids: &[u64], sizes: &[u64; 48], li: usize, tokens: &[u32]) -> [usize; 24] {
    let mut h = 0;
    let mut offset = 0;
    let mut rows = [0; 24];
    for j in 0..4 {
        let token = tokens.iter().rev().nth(j).copied().unwrap_or(2);
        h ^= ids[token as usize] * MULT[li][j];
        if j == 0 {
            continue;
        }
        for a in 0..8 {
            let col = (j - 1) * 8 + a;
            let m = sizes[li * 24 + col];
            rows[col] = (offset + h % m) as usize;
            offset += m;
        }
    }
    rows
}
// Keep at least the default row budget when only the FP8 scales fit.
// A partial configuration never preloads unrelated rows to fill a budget.
fn cache_plan(codes: usize, scales: usize, budget: Option<usize>) -> (usize, usize) {
    let total = codes + scales;
    let budget = budget.unwrap_or(total);
    if budget >= total {
        (total, 0)
    } else if budget >= scales + 2048 * MIB {
        (scales, budget - scales)
    } else {
        (0, budget)
    }
}

fn resident_copy(src: &[u8]) -> Result<memmap2::Mmap> {
    let mut dst = memmap2::MmapMut::map_anon(src.len())?;
    const CHUNK: usize = 32 * MIB;
    dst.par_chunks_mut(CHUNK)
        .zip(src.par_chunks(CHUNK))
        .for_each(|(d, s)| d.copy_from_slice(s));
    Ok(dst.make_read_only()?)
}

impl Engram {
    pub fn new(
        w: &Weights,
        checkpoint: &std::path::Path,
        layers: std::ops::Range<usize>,
        cache_mib: Option<usize>,
    ) -> Result<Self> {
        let sizes = primes();
        let ids = if w.gguf {
            ensure!(array(w, "deepseek41.ple.layer_multipliers")? == MULT.concat());
            ensure!(array(w, "deepseek41.ple.head_vocab_sizes")? == sizes);
            array(w, "deepseek41.engram.token_map")?
        } else {
            let tokenizer = Tokenizer::from_file(checkpoint.join("tokenizer.json"))
                .map_err(|e| anyhow::anyhow!("tokenizer in {}: {e}", checkpoint.display()))?;
            token_map(&tokenizer)?
        };
        ensure!(ids.len() == V && ids.iter().all(|&x| x < 99092));
        let mut tables = vec![];
        // Any budget larger than the actual packed tensors means full preload.
        let bytes = cache_mib.map(|mib| mib.saturating_mul(MIB));
        use attention_rs::deepseek_v4::decoder::ENGRAM_LAYERS;
        let first_table = ENGRAM_LAYERS.partition_point(|&i| i < layers.start);
        for (li, i) in ENGRAM_LAYERS.into_iter().enumerate() {
            if !layers.contains(&i) {
                continue;
            }
            let table = if let Some(codes) = w.packed_table(i, ROWS[li])? {
                Table {
                    cache: RowCache::new(0)?,
                    stride: codes.bytes().len() / ROWS[li],
                    codes,
                    scales: None,
                }
            } else {
                Table {
                    codes: w.table(i, ROWS[li], false)?,
                    scales: Some(w.table(i, ROWS[li], true)?),
                    cache: RowCache::new(0)?,
                    stride: 256,
                }
            };
            tables.push(table);
        }
        // Use the actual packed size, including the separate FP8 scales.
        // A complete table needs neither hash keys nor a second copy of hot rows.
        let codes = tables.iter().map(|t| t.codes.range.len()).sum();
        let scales = tables
            .iter()
            .filter_map(|t| t.scales.as_ref())
            .map(|s| s.range.len())
            .sum();
        let (preload_bytes, row_budget) = cache_plan(codes, scales, bytes);
        let resident = codes > 0 && preload_bytes == codes + scales;
        if !resident && !tables.is_empty() {
            let per_table = row_budget / tables.len();
            for table in &mut tables {
                #[cfg(target_os = "linux")]
                table.codes.data.advise(memmap2::Advice::Random)?;
                table.cache = RowCache::new(per_table)?;
            }
            eprintln!(
                "Engram CPU row cache: {} MiB total, {} rows per table, allocated on demand",
                row_budget / MIB,
                per_table / RowCache::COST * WAYS
            );
        }
        Ok(Self {
            ids,
            sizes,
            first_table,
            tables: tables.into_iter().map(Arc::new).collect(),
            resident,
            preload_bytes,
            pool: rayon::ThreadPoolBuilder::new().num_threads(24).build()?,
        })
    }
    /// Optional for network mounts: faulting isolated pages of both the
    /// codes and scales can dominate decode time. Copy once per process.
    pub fn preload(&mut self) -> Result<()> {
        let bytes = self.preload_bytes;
        if bytes == 0 {
            return Ok(());
        }
        ensure!(
            super::host_cache::available() > bytes as u64 + (8u64 << 30),
            "not enough available RAM for {} MiB of Engram tables",
            bytes / MIB
        );
        eprintln!("Preloading {} MiB of Engram data", bytes / MIB);
        let start = std::time::Instant::now();
        let mut copied = 0;
        for table in &mut self.tables {
            let t = Arc::get_mut(table).context("Engram lookup already running")?;
            for r in self
                .resident
                .then_some(&mut t.codes)
                .into_iter()
                .chain(t.scales.iter_mut())
            {
                let len = r.range.len();
                #[cfg(target_os = "linux")]
                if self.resident {
                    r.data.advise(memmap2::Advice::Sequential)?;
                } else {
                    // The scale and code tensors can share a file mapping.
                    r.data.advise(memmap2::Advice::Normal)?;
                }
                // Contiguous ranges avoid small random requests on NFS.
                r.data = Arc::new(self.pool.install(|| resident_copy(r.bytes()))?);
                r.range = 0..len;
                copied += len;
                eprintln!(
                    "Engram in RAM: {} / {} MiB in {:.1}s",
                    copied / MIB,
                    bytes / MIB,
                    start.elapsed().as_secs_f32()
                );
            }
            #[cfg(target_os = "linux")]
            if !self.resident {
                t.codes.data.advise(memmap2::Advice::Random)?;
            }
        }
        Ok(())
    }
    pub fn stats(&self) -> (u64, u64) {
        self.tables.iter().fold((0, 0), |(h, m), t| {
            (
                h + t.cache.hits.load(Relaxed),
                m + t.cache.misses.load(Relaxed),
            )
        })
    }
    pub fn request(
        &self,
        tokens: &[u32],
        short: bool,
        counts: &Arc<Counts>,
        cached: impl Fn(EngramKey) -> Option<EngramRows>,
    ) -> Pending {
        self.tables
            .iter()
            .enumerate()
            .map(|(li, table)| {
                let li = self.first_table + li;
                let mut key = [li as u32; 5];
                for j in 0..4 {
                    key[j + 1] =
                        self.ids[tokens.iter().rev().nth(j).copied().unwrap_or(2) as usize] as u32;
                }
                if let Some(packet) = cached(key) {
                    counts.gpu.fetch_add(24, Relaxed);
                    return Lookup::Ready(Some(packet));
                }
                let rows = hashes(&self.ids, &self.sizes, li, tokens);
                if self.resident {
                    return Lookup::Ready(Some(EngramRows::Host(
                        key,
                        Box::new(rows.map(|r| table.raw_row(r))),
                    )));
                }
                if !short || table.cache.sets.is_empty() {
                    // Prompt tokens already keep the reader pool busy. Avoid
                    // spawning a separate job for every row of a long prompt.
                    let (tx, rx) = channel();
                    let table = table.clone();
                    let counts = counts.clone();
                    self.pool.spawn_fifo(move || {
                        let _ = tx.send(table.packet(rows, &counts));
                    });
                    return Lookup::Reading(key, rx);
                }
                // Never wait for I/O on the engine thread. Submit independent
                // cold reads immediately and restore the original head order.
                let mut out = Box::new([[0; 272]; 24]);
                let mut pending = 0u32;
                for (i, &r) in rows.iter().enumerate() {
                    if let Some(v) = table.cache.try_read(r as u32) {
                        out[i] = v;
                    } else {
                        pending |= 1 << i;
                    }
                }
                counts
                    .hits
                    .fetch_add(24 - u64::from(pending.count_ones()), Relaxed);
                if pending == 0 {
                    return Lookup::Ready(Some(EngramRows::Host(key, out)));
                }
                let (tx, rx) = channel();
                let group = Arc::new(Mutex::new((Some(out), pending.count_ones())));
                while pending != 0 {
                    let i = pending.trailing_zeros() as usize;
                    pending &= pending - 1;
                    let (group, table, tx) = (group.clone(), table.clone(), tx.clone());
                    let r = rows[i];
                    let counts = counts.clone();
                    self.pool.spawn_fifo(move || {
                        let row = table.read(r, &counts);
                        let mut lock = group.lock();
                        lock.0.as_mut().unwrap()[i] = row;
                        lock.1 -= 1;
                        if lock.1 == 0 {
                            let _ = tx.send(lock.0.take().unwrap());
                        }
                    });
                }
                Lookup::Reading(key, rx)
            })
            .collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_budget_covers_scales_and_rows_together() {
        let codes = ROWS.iter().sum::<usize>() * 256;
        let scales = codes / 32;
        assert_eq!(cache_plan(codes, scales, Some(0)), (0, 0));
        assert_eq!(cache_plan(codes, scales, Some(4096 * MIB)), (0, 4096 * MIB));
        assert_eq!(
            cache_plan(codes, scales, Some(8192 * MIB)),
            (scales, 8192 * MIB - scales)
        );
        assert_eq!(
            cache_plan(codes, scales, Some(196608 * MIB)),
            (codes + scales, 0)
        );
        assert_eq!(cache_plan(codes, scales, None), (codes + scales, 0));
        for bytes in [codes + scales, codes + scales + 1, usize::MAX] {
            assert_eq!(cache_plan(codes, scales, Some(bytes)), (codes + scales, 0));
        }
        assert_eq!(cache_plan(codes, 0, Some(4096 * MIB)), (0, 4096 * MIB));
    }
    #[test]
    fn fp8_scales_survive_async_and_resident_lookup() -> Result<()> {
        let n = 24;
        let mut data = memmap2::MmapMut::map_anon(7 + n * 264)?;
        for i in 0..n {
            data[7 + 256 * i..7 + 256 * (i + 1)].fill(i as u8);
            data[7 + 256 * n + 8 * i..7 + 256 * n + 8 * (i + 1)].fill(100 + i as u8);
        }
        let data = Arc::new(data.make_read_only()?);
        let mut w = Weights::default();
        w.insert_original(
            "layers.1.engram.embed.weight".into(),
            data.clone(),
            7..7 + n * 256,
            vec![n, 256],
            "F8_E4M3",
        )?;
        w.insert_original(
            "layers.1.engram.embed.scale".into(),
            data,
            7 + n * 256..7 + n * 264,
            vec![n, 8],
            "F8_E8M0",
        )?;
        for resident in [false, true] {
            let mut table = Table {
                codes: w.table(1, n, false)?,
                scales: Some(w.table(1, n, true)?),
                cache: RowCache::new(if resident { 0 } else { MIB })?,
                stride: 256,
            };
            let scale = table.scales.as_mut().unwrap();
            scale.data = Arc::new(resident_copy(scale.bytes())?);
            scale.range = 0..8 * n;
            let engram = Engram {
                first_table: 0,
                tables: vec![Arc::new(table)],
                ids: vec![0; 4],
                sizes: [1; 48],
                pool: rayon::ThreadPoolBuilder::new().num_threads(3).build()?,
                resident,
                preload_bytes: 0,
            };
            let mut monitor = Monitor::default();
            let counts = monitor.begin(7, true);
            for short in [true, false, true] {
                let mut lookup = engram.request(&[1], short, &counts, |_| None);
                let EngramRows::Host(_, rows) = monitor.take(&engram, 7, true, &mut lookup[0])?
                else {
                    unreachable!()
                };
                for (i, row) in rows.iter().enumerate() {
                    assert_eq!(row[..256], [i as u8; 256]);
                    assert_eq!(row[256..264], [100 + i as u8; 8]);
                }
            }
            if !resident {
                assert_eq!(engram.stats(), (48, 24));
                assert_eq!(counts.misses.load(Relaxed), 24);
                assert_eq!(counts.hits.load(Relaxed), 48);
                assert_eq!(counts.evictions.load(Relaxed), 0);
                let other = monitor.begin(8, true);
                let mut lookup = engram.request(&[1], true, &other, |key| {
                    Some(EngramRows::Cached(key, Arc::new(0)))
                });
                assert!(matches!(
                    monitor.take(&engram, 8, true, &mut lookup[0])?,
                    EngramRows::Cached(..)
                ));
                assert!(monitor.take(&engram, 8, true, &mut lookup[0]).is_err());
                assert_eq!(other.gpu.load(Relaxed), 24);
                assert_eq!(other.misses.load(Relaxed), 0);
                monitor.finish(7);
                assert_eq!(monitor.tracks.len(), 1);
            }
        }
        Ok(())
    }

    #[test]
    fn row_cache_bounds_and_eviction() -> Result<()> {
        let disabled = RowCache::new(0)?;
        assert_eq!(disabled.read(0, || [3; 272]), [3; 272]);
        assert!(disabled.try_read(0).is_none());
        let cache = RowCache::new(RowCache::COST)?;
        for i in 0..4 {
            cache.read(i, || [i as u8; 272]);
        }
        assert_eq!(cache.try_read(0), Some([0; 272]));
        let counts = Counts::default();
        cache.read_counted(4, &counts, || [4; 272]);
        assert_eq!(counts.evictions.load(Relaxed), 1);
        assert_eq!(cache.used.load(Relaxed), 4);
        assert!(cache.try_read(1).is_none());
        assert_eq!(cache.read(0, || panic!()), [0; 272]);
        assert_eq!(cache.misses.load(Relaxed), 5);
        Ok(())
    }
    #[test]
    fn concurrent_misses_read_once() -> Result<()> {
        let cache = RowCache::new(1 << 20)?;
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| assert_eq!(cache.read(47, || [17; 272]), [17; 272]));
            }
        });
        assert_eq!(cache.hits.load(Relaxed), 15);
        assert_eq!(cache.misses.load(Relaxed), 1);
        Ok(())
    }
    #[test]
    fn hot_rows_survive_a_stream_of_single_use_keys() -> Result<()> {
        let cache = RowCache::new(RowCache::COST)?;
        for key in 0..4 {
            cache.read(key, || [key as u8; 272]);
        }
        for _ in 0..10 {
            cache.read(0, || panic!());
        }
        for key in 4..13 {
            cache.read(key, || [1; 272]);
        }
        assert!(cache.try_read(0).is_some());
        for key in 13..32 {
            cache.read(key, || [1; 272]);
        }
        assert!(cache.try_read(0).is_none());
        Ok(())
    }
    #[test]
    fn resident_copy_preserves_unaligned_ranges() -> Result<()> {
        let src = vec![123u8; 32 * MIB + 17];
        let dst = resident_copy(&src[5..])?;
        assert_eq!(&dst[..], &src[5..]);

        Ok(())
    }
    #[test]
    fn layout_and_history() {
        let sizes = primes();
        let ids: Vec<_> = (0..10).collect();
        // Independent GGUF hash fixtures, including the restart of offsets
        // at the layer-14 safetensors boundary.
        assert_eq!(hashes(&ids, &sizes, 0, &[0, 1, 2, 3])[0], 7010988);
        assert_eq!(hashes(&ids, &sizes, 1, &[0, 1, 2, 3])[23], 381870940);
        for i in 0..2 {
            assert_eq!(
                sizes[i * 24..i * 24 + 24].iter().sum::<u64>(),
                ROWS[i] as u64
            );
            assert_eq!(
                hashes(&ids, &sizes, i, &[3]),
                hashes(&ids, &sizes, i, &[2, 2, 2, 3])
            );
            assert_eq!(
                hashes(&ids, &sizes, i, &[0, 1, 2, 3, 4]),
                hashes(&ids, &sizes, i, &[1, 2, 3, 4])
            );
        }
    }
}
