use crate::runner::send_local;
use crate::runner::{receive_local, MessageType};
use candle_core::Result;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use interprocess::local_socket::traits::{Listener, Stream};
use interprocess::local_socket::{GenericNamespaced, ToNsName};
use interprocess::local_socket::{ListenerOptions, Stream as LocalStream};
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::{thread, time};
// The CLI workspace is served while the runner initializes. Publish only
// aggregate counts, without exposing model paths or holding the IPC lock.
pub(crate) static LOAD_PROGRESS: parking_lot::Mutex<(usize, usize)> =
    parking_lot::Mutex::new((0, 0));

// The two Engram layers can belong to different ranks. Each reports
// cumulative bytes, so repeated samples never count the same copy twice.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct EngramLoad {
    pub copied: usize,
    pub total: usize,
    // A completed FP8 scales-only copy still needs on-demand row reads.
    pub full: bool,
}

#[derive(Default)]
struct EngramProgress(HashMap<usize, EngramLoad>);

impl EngramProgress {
    fn update(&mut self, rank: usize, load: EngramLoad) {
        self.0.insert(rank, load);
    }

    fn preloaded_bytes(&self) -> Option<usize> {
        let (done, total) = self.bytes()?;
        (done == total && self.0.values().all(|load| load.full)).then_some(total)
    }

    fn bytes(&self) -> Option<(usize, usize)> {
        let (done, total) = self.0.values().fold((0, 0), |(d, t), load| {
            (d + load.copied.min(load.total), t + load.total)
        });
        (total > 0).then_some((done, total))
    }
}

static ENGRAM_PROGRESS: std::sync::LazyLock<parking_lot::Mutex<EngramProgress>> =
    std::sync::LazyLock::new(Default::default);

pub(crate) fn reset_loading(layers: usize) {
    *LOAD_PROGRESS.lock() = (0, layers);
    ENGRAM_PROGRESS.lock().0.clear();
}

pub(crate) fn engram_bytes() -> Option<(usize, usize)> {
    ENGRAM_PROGRESS.lock().bytes()
}

pub(crate) fn engram_preloaded_bytes() -> Option<usize> {
    ENGRAM_PROGRESS.lock().preloaded_bytes()
}

pub trait ProgressLike: Send + Sync {
    /// Returns Ok with progress values, or Err if the connection is broken
    /// (e.g. runner process crashed during model loading).
    fn get_progress(&mut self) -> std::result::Result<Vec<(usize, usize)>, String>;
    fn set_progress(&mut self, p: usize);
    fn set_engram_progress(&mut self, load: EngramLoad) {
        ENGRAM_PROGRESS.lock().update(0, load);
    }
}

pub struct ProgressReporter {
    pub rank: usize,
    pub progress: usize,
}

impl ProgressLike for ProgressReporter {
    fn get_progress(&mut self) -> std::result::Result<Vec<(usize, usize)>, String> {
        Ok(vec![(self.rank, self.progress)])
    }

    fn set_progress(&mut self, p: usize) {
        self.progress = p;
    }
}

impl ProgressReporter {
    pub fn new(rank: usize) -> Self {
        Self { rank, progress: 0 }
    }
}

unsafe impl Send for ProgressReporter {}
unsafe impl Sync for ProgressReporter {}

pub struct RemoteProgressReporter {
    pub rank: usize,
    pub progress: usize,
    pub streams: Vec<LocalStream>,
}

impl RemoteProgressReporter {
    pub fn new(rank: usize, shards: usize, sock_name: String, client: bool) -> Result<Self> {
        let mut streams = Vec::<LocalStream>::with_capacity(shards);
        if client {
            crate::log_info!("Remote progress reporter initialized for rank {}", rank);
            let name = sock_name.clone().to_ns_name::<GenericNamespaced>()?;
            let mut stream = LocalStream::connect(name.clone());

            loop {
                if stream.is_ok() {
                    break;
                }
                crate::log_info!("Runner retry connecting to socket: {}", sock_name);
                stream = LocalStream::connect(name.clone());
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            if let Ok(s) = stream {
                streams.push(s);
            } else {
                crate::log_error!("Failed to connect stream");
            }
        } else {
            let listener = ListenerOptions::new()
                .name(
                    sock_name
                        .clone()
                        .to_ns_name::<GenericNamespaced>()
                        .expect("Failed to to_ns_name"),
                )
                .create_sync()?;

            crate::log_info!("listener starting accepting runner {}", rank);
            for _ in 0..shards {
                match listener.accept() {
                    Ok(stream) => streams.push(stream),
                    Err(e) => {
                        crate::log_error!("Failed to accept connection: {}", e);
                    }
                }
            }
        }
        Ok(Self {
            rank,
            progress: 0,
            streams,
        })
    }
}

fn disconnected(e: std::io::Error) -> String {
    format!("Runner process disconnected during model loading: {e}")
}

fn read_engram_progress(stream: &mut LocalStream) -> std::result::Result<(usize, usize), String> {
    loop {
        match receive_local(stream, false).map_err(disconnected)? {
            MessageType::EngramProgress { rank, load } => {
                ENGRAM_PROGRESS.lock().update(rank, load);
            }
            MessageType::LoadingProgress(layer) => return Ok(layer),
            _ => return Err("Unexpected runner progress message".into()),
        }
    }
}

impl ProgressLike for RemoteProgressReporter {
    fn get_progress(&mut self) -> std::result::Result<Vec<(usize, usize)>, String> {
        // Each send waits for an acknowledgement. A rank loading a table
        // can send many byte updates while another rank is already done.
        // Drain those streams independently until the next layer event.
        thread::scope(|scope| {
            let mut layers = Vec::with_capacity(self.streams.len());
            let mut readers = Vec::new();
            for stream in &mut self.streams {
                match receive_local(stream, false).map_err(disconnected)? {
                    MessageType::LoadingProgress(layer) => layers.push(layer),
                    MessageType::EngramProgress { rank, load } => {
                        ENGRAM_PROGRESS.lock().update(rank, load);
                        readers.push(scope.spawn(move || read_engram_progress(stream)));
                    }
                    _ => return Err("Unexpected runner progress message".into()),
                }
            }
            for reader in readers {
                layers.push(
                    reader
                        .join()
                        .map_err(|_| "Engram progress reader failed")??,
                );
            }
            Ok(layers)
        })
    }

    fn set_engram_progress(&mut self, load: EngramLoad) {
        let _ = send_local(
            &mut self.streams,
            &MessageType::EngramProgress {
                rank: self.rank,
                load,
            },
            false,
        );
    }

    fn set_progress(&mut self, p: usize) {
        let _ = send_local(
            &mut self.streams,
            &MessageType::LoadingProgress((self.rank, p)),
            false,
        );
    }
}

unsafe impl Send for RemoteProgressReporter {}
unsafe impl Sync for RemoteProgressReporter {}

pub struct Progress {
    m: MultiProgress,
    bars: Vec<ProgressBar>,
    size: usize,
}

impl Progress {
    pub fn new(n: usize, size: usize) -> Progress {
        let m = MultiProgress::new();
        let sty = ProgressStyle::with_template(
            "[{elapsed_precise}] {bar:60.cyan/blue} {pos:>4}/{len:4} {msg}",
        )
        .unwrap()
        .progress_chars("##-");

        let mut bars = Vec::<ProgressBar>::new();
        for i in 0..n {
            let pb = m.add(ProgressBar::new(size as u64));
            pb.set_style(sty.clone());
            if n > 1 {
                pb.set_message(format!("On Rank {} Device", i));
            }
            bars.push(pb);
        }

        // if n > 1 {
        //     m.println(format!("Loading model in {} ranks!", n)).unwrap();
        // }
        Self { m, bars, size }
    }

    pub fn update(&self, idx: usize, progress: usize) {
        if idx < self.bars.len() && progress > 0 {
            let pos = self.bars[idx].position();
            self.bars[idx].inc(progress as u64 - pos);
            if self.bars.len() > 1 {
                if progress >= self.size {
                    self.bars[idx].set_message(format!("On Rank {} Device Finished", idx));
                } else {
                    self.bars[idx].set_message(format!("On Rank {} Device", idx));
                }
            }
        }
    }

    pub fn finish(&self) {
        for idx in 0..self.bars.len() {
            let pos = self.bars[idx].position();
            self.bars[idx].inc(self.size as u64 - pos);
            if self.bars.len() > 1 {
                self.bars[idx].set_message(format!("On Rank {} Device Finished", idx));
            }
        }
        let _ = self.m.clear();
    }
}

#[allow(unused_variables)]
pub fn progress_worker(
    num_shards: usize,
    length: usize,
    progress_reporter: &Arc<RwLock<Box<dyn ProgressLike>>>,
) -> std::thread::JoinHandle<()> {
    let mut finished_map = HashMap::<usize, usize>::new();
    reset_loading(length);
    let reporter = progress_reporter.clone();
    let progress_bar = Some(Progress::new(num_shards, length));
    let handle = thread::spawn(move || loop {
        {
            let _ = thread::sleep(time::Duration::from_millis(10 as u64));
            match reporter.write().get_progress() {
                Ok(progress) => {
                    for (rank, progress) in progress {
                        finished_map.insert(rank, progress);
                        if let Some(pb) = progress_bar.as_ref() {
                            pb.update(rank, progress);
                        }
                    }

                    if let Some(done) = finished_map.values().min() {
                        *LOAD_PROGRESS.lock() = ((*done).min(length), length);
                    }
                    if finished_map.values().all(|v| v >= &length) {
                        if let Some(pb) = progress_bar.as_ref() {
                            pb.finish();
                        }
                        break;
                    }
                }
                Err(e) => {
                    crate::log_error!("{}", e);
                    if let Some(pb) = progress_bar.as_ref() {
                        pb.finish();
                    }
                    break;
                }
            }
        }
    });

    handle
}

pub fn spawn_progress_thread(
    num_shards: usize,
    length: usize,
    progress_sock_name: String,
) -> JoinHandle<Option<JoinHandle<()>>> {
    thread::spawn(move || {
        match RemoteProgressReporter::new(0, num_shards, progress_sock_name, false) {
            Ok(reporter) => {
                let reporter: Arc<RwLock<Box<dyn ProgressLike>>> =
                    Arc::new(RwLock::new(Box::new(reporter)));

                // Call the real worker — assumed to return a JoinHandle
                let handle = progress_worker(num_shards, length, &reporter);
                Some(handle)
            }
            Err(e) => {
                eprintln!("Unable to create progress monitor: {e}");
                None
            }
        }
    })
}

#[test]
fn engram_rank_progress_counts_cumulative_bytes_once() {
    let mut progress = EngramProgress::default();
    let full = |copied, total| EngramLoad {
        copied,
        total,
        full: true,
    };
    assert_eq!(progress.bytes(), None);
    assert_eq!(progress.preloaded_bytes(), None);
    progress.update(0, full(4, 10));
    progress.update(2, full(1, 12));
    progress.update(0, full(4, 10));
    assert_eq!(progress.bytes(), Some((5, 22)));
    progress.update(2, full(12, 12));
    assert_eq!(progress.bytes(), Some((16, 22)));
    assert_eq!(progress.preloaded_bytes(), None);
    progress.update(0, full(10, 10));
    assert_eq!(progress.bytes(), Some((22, 22)));
    assert_eq!(progress.preloaded_bytes(), Some(22));
    // Another rank preloads only scales or caches all rows on demand.
    for bytes in [3, 0] {
        progress.update(
            2,
            EngramLoad {
                copied: bytes,
                total: bytes,
                full: false,
            },
        );
        assert_eq!(progress.preloaded_bytes(), None);
    }
}
