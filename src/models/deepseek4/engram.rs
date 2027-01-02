use super::V;
use crate::core::CacheStatus;
use crate::models::layers::row_cache::Counts;
use crate::utils::progress::EngramLoad;
use anyhow::{ensure, Context, Result};
use attention_rs::deepseek_v4::decoder::{EngramKey, EngramPacket, EngramRows};
use attention_rs::deepseek_v4::decoder::{Raw, Weights};
use candle_core::quantized::gguf_file::Value;
use parking_lot::Mutex;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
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

// Storage width follows the checkpoint. Padding is only needed at the
// decoder boundary, whose packet layout is defined by attention.rs.
const HEADS: usize = 24;
const ROW_BYTES: usize = std::mem::size_of::<EngramPacket>() / HEADS;
type Row = [u8; ROW_BYTES];
type RowCache = crate::models::layers::row_cache::RowCache<ROW_BYTES>;

struct Table {
    codes: Raw,
    scales: Option<Raw>,
    stride: usize,
    scale_stride: usize,
    cache: RowCache,
}
impl Table {
    fn new(codes: Raw, scales: Option<Raw>, rows: usize) -> Result<Self> {
        let code_bytes = codes.range.len();
        let scale_bytes = scales.as_ref().map_or(0, |s| s.range.len());
        ensure!(
            rows > 0 && code_bytes >= rows && code_bytes % rows == 0 && scale_bytes % rows == 0,
            "invalid Engram row layout"
        );
        let stride = code_bytes / rows;
        let scale_stride = scale_bytes / rows;
        ensure!(
            stride + scale_stride <= ROW_BYTES,
            "Engram row exceeds decoder packet width"
        );
        Ok(Self {
            codes,
            scales,
            stride,
            scale_stride,
            cache: RowCache::new(0)?,
        })
    }

    fn set_budget(&mut self, bytes: usize) -> Result<()> {
        self.cache = RowCache::packed(bytes, self.stride + self.scale_stride)?;
        Ok(())
    }

    fn raw_row(&self, r: usize) -> Row {
        let mut buf = [0; ROW_BYTES];
        let start = r * self.stride;
        buf[..self.stride].copy_from_slice(&self.codes.bytes()[start..start + self.stride]);
        if let Some(scales) = &self.scales {
            let start = r * self.scale_stride;
            buf[self.stride..self.stride + self.scale_stride]
                .copy_from_slice(&scales.bytes()[start..start + self.scale_stride]);
        }
        buf
    }

    fn read(&self, r: u32, counts: &Counts) -> Row {
        self.cache
            .read_counted(r, counts, || self.raw_row(r as usize))
    }
}

// One writer per unique row, potentially many destinations. Send a packet
// as soon as all of its heads are ready, independently of later layers.
struct Packet {
    rows: Option<Box<EngramPacket>>,
    left: usize,
    tx: std::sync::mpsc::Sender<Box<EngramPacket>>,
}
impl Packet {
    fn fill(&mut self, head: usize, row: Row) {
        self.rows.as_mut().unwrap()[head] = row;
        self.left -= 1;
        if self.left == 0 {
            let _ = self.tx.send(self.rows.take().unwrap());
        }
    }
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
        let capacity = e.tables.iter().map(|t| t.cache.capacity() as u64).sum();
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
fn hashes(ids: &[u64], sizes: &[u64; 48], li: usize, tokens: &[u32]) -> [usize; HEADS] {
    let mut h = 0;
    let mut offset = 0;
    let mut rows = [0; HEADS];
    for j in 0..4 {
        let token = tokens.iter().rev().nth(j).copied().unwrap_or(2);
        h ^= ids[token as usize] * MULT[li][j];
        if j == 0 {
            continue;
        }
        for a in 0..8 {
            let col = (j - 1) * 8 + a;
            let m = sizes[li * HEADS + col];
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

fn resident_copy(src: &[u8], report: impl Fn(usize) + Sync) -> Result<memmap2::Mmap> {
    let mut dst = memmap2::MmapMut::map_anon(src.len())?;
    const CHUNK: usize = 32 * MIB;
    dst.par_chunks_mut(CHUNK)
        .zip(src.par_chunks(CHUNK))
        .for_each(|(d, s)| {
            d.copy_from_slice(s);
            report(s.len());
        });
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
                Table::new(codes, None, ROWS[li])?
            } else {
                Table::new(
                    w.table(i, ROWS[li], false)?,
                    Some(w.table(i, ROWS[li], true)?),
                    ROWS[li],
                )?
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
                table.set_budget(per_table)?;
            }
            eprintln!(
                "Engram CPU row cache: {} MiB total, {} rows, allocated on demand",
                row_budget / MIB,
                tables.iter().map(|t| t.cache.capacity()).sum::<usize>()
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
    pub fn preload(&mut self, rank: usize, progress: impl Fn(EngramLoad) + Sync) -> Result<()> {
        let bytes = self.preload_bytes;
        // Include ranks with a zero copy budget when determining full residency.
        let load = EngramLoad {
            copied: 0,
            total: bytes,
            full: self.resident,
        };
        progress(load);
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
        let state = Mutex::new((0usize, start, start));
        // Rayon finishes chunks out of order. Count completed bytes, never
        // offsets. Throttle IPC and terminal output independently.
        let report = |chunk: usize| {
            let mut state = state.lock();
            let (copied, last_update, last_log) = &mut *state;
            *copied += chunk;
            let now = Instant::now();
            if *copied == bytes || now.duration_since(*last_update) >= Duration::from_millis(500) {
                progress(EngramLoad {
                    copied: *copied,
                    ..load
                });
                *last_update = now;
            }
            if *copied == bytes || now.duration_since(*last_log) >= Duration::from_secs(5) {
                eprintln!(
                    "Rank {rank} Engram in RAM: {:.1} / {:.1} GiB ({:.1}%) in {:.1}s",
                    *copied as f64 / (1u64 << 30) as f64,
                    bytes as f64 / (1u64 << 30) as f64,
                    100. * *copied as f64 / bytes as f64,
                    now.duration_since(start).as_secs_f32()
                );
                *last_log = now;
            }
        };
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
                r.data = Arc::new(self.pool.install(|| resident_copy(r.bytes(), &report))?);
                r.range = 0..len;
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
        tokens: &[u32; 4],
        counts: &Arc<Counts>,
        cached: impl Fn(EngramKey) -> Option<EngramRows>,
    ) -> Pending {
        self.window(std::slice::from_ref(tokens), counts, cached)
            .pop()
            .unwrap()
    }

    // Issue the entire first layer before the next. Only IDs are needed, so
    // the next window can be in flight while the decoder consumes this one.
    pub fn window(
        &self,
        histories: &[[u32; 4]],
        counts: &Arc<Counts>,
        cached: impl Fn(EngramKey) -> Option<EngramRows>,
    ) -> Vec<Pending> {
        let mut result: Vec<_> = histories
            .iter()
            .map(|_| Vec::with_capacity(self.tables.len()))
            .collect();
        for (li, table) in self.tables.iter().enumerate() {
            let li = self.first_table + li;
            let mut misses = Vec::new();
            let mut packets = Vec::new();
            for (tokens, pending) in histories.iter().zip(&mut result) {
                let mut key = [li as u32; 5];
                for (dst, &id) in key[1..].iter_mut().zip(tokens.iter().rev()) {
                    *dst = self.ids[id as usize] as u32;
                }
                if let Some(packet) = cached(key) {
                    counts.gpu.fetch_add(HEADS as u64, Relaxed);
                    pending.push(Lookup::Ready(Some(packet)));
                    continue;
                }
                let rows = hashes(&self.ids, &self.sizes, li, tokens);
                if self.resident {
                    pending.push(Lookup::Ready(Some(EngramRows::Host(
                        key,
                        Box::new(rows.map(|r| table.raw_row(r))),
                    ))));
                    continue;
                }
                let mut out = Box::new([[0; ROW_BYTES]; HEADS]);
                let start = misses.len();
                for (head, &row) in rows.iter().enumerate() {
                    if let Some(hit) = table.cache.try_read(row as u32) {
                        out[head] = hit;
                    } else {
                        misses.push((row as u32, packets.len() * HEADS + head));
                    }
                }
                let left = misses.len() - start;
                counts.hits.fetch_add((HEADS - left) as u64, Relaxed);
                if left == 0 {
                    pending.push(Lookup::Ready(Some(EngramRows::Host(key, out))));
                } else {
                    let (tx, rx) = channel();
                    packets.push(Mutex::new(Packet {
                        rows: Some(out),
                        left,
                        tx,
                    }));
                    pending.push(Lookup::Reading(key, rx));
                }
            }
            if !misses.is_empty() {
                self.submit(table, counts, misses, packets);
            }
        }
        result
    }

    fn submit(
        &self,
        table: &Arc<Table>,
        counts: &Arc<Counts>,
        mut misses: Vec<(u32, usize)>,
        packets: Vec<Mutex<Packet>>,
    ) {
        // Sorted row IDs follow the file layout. Workers claim successive
        // reads as they finish, so work stealing cannot scatter the I/O.
        misses.sort_unstable_by_key(|v| v.0);
        let workers = self.pool.current_num_threads().min(misses.len());
        let jobs = Arc::new((AtomicUsize::new(0), misses, packets));
        for _ in 0..workers {
            let (table, counts, jobs) = (table.clone(), counts.clone(), jobs.clone());
            self.pool.spawn_fifo(move || {
                let (next, misses, packets) = &*jobs;
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    let Some(&(id, _)) = misses.get(i) else { break };
                    // Only the first occurrence reads the row and scatters it
                    // to all matching heads, even with the host cache disabled.
                    if i > 0 && misses[i - 1].0 == id {
                        continue;
                    }
                    let row = table.read(id, &counts);
                    let mut end = i + 1;
                    while end < misses.len() && misses[end].0 == id {
                        end += 1;
                    }
                    if end > i + 1 {
                        let reused = (end - i - 1) as u64;
                        counts.hits.fetch_add(reused, Relaxed);
                        table.cache.hits.fetch_add(reused, Relaxed);
                    }
                    for &(_, dst) in &misses[i..end] {
                        packets[dst / HEADS].lock().fill(dst % HEADS, row);
                    }
                }
            });
        }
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
        for (resident, preload_scales) in [(false, false), (false, true), (true, true)] {
            let mut table = Table::new(w.table(1, n, false)?, Some(w.table(1, n, true)?), n)?;
            if !resident {
                table.set_budget(MIB)?;
            }
            if preload_scales {
                let scale = table.scales.as_mut().unwrap();
                scale.data = Arc::new(resident_copy(scale.bytes(), |_| {})?);
                scale.range = 0..8 * n;
            }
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
            let mut window = engram.window(&[[2, 2, 2, 1]; 2], &counts, |_| None);
            for i in 0..3 {
                if i == 2 {
                    window.push(engram.request(&[2, 2, 2, 1], &counts, |_| None));
                }
                let EngramRows::Host(_, rows) =
                    monitor.take(&engram, 7, true, &mut window[i][0])?
                else {
                    unreachable!()
                };
                for (i, row) in rows.iter().enumerate() {
                    assert_eq!(row[..256], [i as u8; 256]);
                    assert_eq!(row[256..264], [100 + i as u8; 8]);
                    assert_eq!(row[264..], [0; 8]);
                }
            }
            if !resident {
                assert_eq!(engram.stats(), (48, 24));
                assert_eq!(counts.misses.load(Relaxed), 24);
                assert_eq!(counts.hits.load(Relaxed), 48);
                assert_eq!(counts.evictions.load(Relaxed), 0);
                let other = monitor.begin(8, true);
                let mut lookup = engram.request(&[2, 2, 2, 1], &other, |key| {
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
    fn window_coalesces_rows_and_preserves_layer_and_head_order() -> Result<()> {
        use candle_core::quantized::GgmlDType;
        use std::collections::HashSet;

        let n = 24 * 7;
        let histories: Vec<_> = (0..129).map(|i| [0, i % 5, (i + 2) % 7, i % 3]).collect();
        for (ty, stride) in [(GgmlDType::IQ4_NL, 144), (GgmlDType::Q8_0, 272)] {
            let mut w = Weights::default();
            for layer in [1, 14] {
                let mut data = memmap2::MmapMut::map_anon(11 + n * stride)?;
                for (i, byte) in data[11..].iter_mut().enumerate() {
                    *byte = (layer + i / stride + i % stride) as u8;
                }
                w.insert_gguf(
                    format!("blk.{layer}.engram_embd.weight"),
                    Arc::new(data.make_read_only()?),
                    11,
                    vec![n, 256],
                    ty,
                )?;
            }
            for budget in [0, MIB] {
                let mut tables = Vec::new();
                for layer in [1, 14] {
                    let mut table = Table::new(w.packed_table(layer, n)?.unwrap(), None, n)?;
                    assert_eq!(table.stride, stride);
                    table.set_budget(budget)?;
                    tables.push(Arc::new(table));
                }
                let e = Engram {
                    first_table: 0,
                    tables,
                    ids: (0..7).collect(),
                    sizes: [7; 48],
                    pool: rayon::ThreadPoolBuilder::new().num_threads(4).build()?,
                    resident: false,
                    preload_bytes: 0,
                };
                let mut monitor = Monitor::default();
                for seq in 0..2 {
                    let counts = monitor.begin(seq, true);
                    let mut window = e.window(&histories, &counts, |key| {
                        (key[0] == 1 && key[1] == 2).then(|| EngramRows::Cached(key, Arc::new(0)))
                    });
                    let mut unique = HashSet::new();
                    let mut gpu = 0;
                    for (tokens, lookups) in histories.iter().zip(&mut window).rev() {
                        for (li, lookup) in lookups.iter_mut().enumerate() {
                            let result = monitor.take(&e, seq, true, lookup)?;
                            if li == 1 && tokens[3] == 2 {
                                assert!(matches!(result, EngramRows::Cached(..)));
                                gpu += 24;
                                continue;
                            }
                            let EngramRows::Host(key, packet) = result else {
                                unreachable!()
                            };
                            assert_eq!(
                                key,
                                [li as u32, tokens[3], tokens[2], tokens[1], tokens[0]]
                            );
                            for (row, id) in packet.iter().zip(hashes(&e.ids, &e.sizes, li, tokens))
                            {
                                assert_eq!(*row, e.tables[li].raw_row(id));
                                unique.insert((li, id));
                            }
                        }
                    }
                    let misses = if budget == 0 || seq == 0 {
                        unique.len() as u64
                    } else {
                        0
                    };
                    assert_eq!(counts.gpu.load(Relaxed), gpu);
                    assert_eq!(counts.misses.load(Relaxed), misses);
                    assert_eq!(
                        counts.hits.load(Relaxed) + gpu + misses,
                        histories.len() as u64 * 48
                    );
                    assert_eq!(counts.evictions.load(Relaxed), 0);
                }
            }
        }
        assert!(RowCache::packed(MIB, 144)?.capacity() > RowCache::packed(MIB, 272)?.capacity());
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
        let copied = AtomicUsize::new(0);
        let dst = resident_copy(&src[5..], |n| {
            copied.fetch_add(n, Relaxed);
        })?;
        assert_eq!(copied.load(Relaxed), src.len() - 5);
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
