//! Keep database and system calls off the forward-pass thread.
use super::*;
use crate::core::CacheStatus;
use axum::middleware::Next;
use jiff::{tz::TimeZone, Timestamp, ToSpan};
use rusqlite::params;
use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc,
};
use sysinfo::{ProcessesToUpdate, System};

/// Transient session usage for a single inference, independent of KV blocks.
pub(super) struct LiveContext {
    prompt: usize,
    generated: usize,
    parts: Value,
}

impl LiveContext {
    pub fn new(prompt: usize, parts: Value) -> Self {
        Self {
            prompt,
            generated: 0,
            parts,
        }
    }

    pub fn snapshot(&mut self, tokens: Option<usize>) -> Value {
        // The engine can be busy or a slower concurrent poll can arrive late.
        self.generated = self.generated.max(tokens.unwrap_or_default());
        json!({
            "live":true, "parts":self.parts,
            "usage":{"prompt_tokens":self.prompt, "completion_tokens":self.generated,
                     "total_tokens":self.prompt + self.generated}
        })
    }
}

// The stream can coalesce token deltas or buffer a whole tool call. Sample
// the engine's sequence counter on session polls, never the number of chunks.
pub(super) struct Decode {
    pub id: usize,
    samples: VecDeque<(usize, usize)>,
}
impl Decode {
    pub fn new(id: usize) -> Self {
        Self {
            id,
            samples: VecDeque::from([(1, 0)]),
        }
    }

    pub fn sample(&mut self, tokens: usize, ms: usize) -> Option<f64> {
        // Keep the point just before the last second. Coalesce polls from
        // multiple tabs and discard old samples after a long polling gap.
        if self
            .samples
            .back()
            .is_some_and(|&(n, t)| tokens < n || ms < t || ms - t > 2000)
        {
            self.samples.clear();
        }
        while self.samples.get(1).is_some_and(|&(_, t)| ms - t >= 1000) {
            self.samples.pop_front();
        }
        if self.samples.back().is_none_or(|&(_, t)| ms - t >= 100) {
            self.samples.push_back((tokens, ms));
        }
        let &(n, t) = self.samples.front()?;
        (ms - t >= 100 && tokens > 1).then(|| (tokens - n) as f64 * 1000.0 / (ms - t) as f64)
    }
}

enum Record {
    Log(i64, String, String),
    Completion {
        ts: i64,
        id: usize,
        input: usize,
        output: usize,
        cached: usize,
        prefill: usize,
        decode: usize,
    },
}
#[derive(Clone)]
pub(crate) struct Recorder {
    // None closes admission before lifecycle changes.
    pub(super) requests: Arc<Mutex<Option<usize>>>,
    // The engine drops live sequence counters before the final SSE chunk.
    // Keep a bounded handoff for short completions between browser polls.
    recent: Arc<Mutex<VecDeque<(usize, f64)>>>,
    cache: Arc<Mutex<VecDeque<CacheStatus>>>,
    tx: mpsc::SyncSender<Record>,
    pub dropped: Arc<AtomicU64>,
}
impl Recorder {
    pub(super) fn start(db: Arc<Store>, model: String) -> Self {
        let (tx, rx) = mpsc::sync_channel(8192);
        let dropped = Arc::new(AtomicU64::new(0));
        let count = dropped.clone();
        std::thread::spawn(move || {
            for record in rx {
                if let Err(e) = write(&db, &model, record) {
                    count.fetch_add(1, Ordering::Relaxed);
                    tracing::error!("Agent telemetry: {e}");
                }
            }
        });
        Self {
            tx,
            recent: Default::default(),
            cache: Default::default(),
            dropped,
            requests: Arc::new(Mutex::new(Some(0))),
        }
    }
    fn send(&self, r: Record) {
        if self.tx.try_send(r).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn log(&self, kind: &str, text: String) {
        self.send(Record::Log(now(), kind.into(), text));
    }
    pub(crate) fn cache_event(&self, event: CacheStatus) {
        if event.log {
            if let Ok(message) = serde_json::to_string(&event) {
                self.log("ngram", message);
            }
        }
        let mut cache = self.cache.lock();
        if let Some(i) = cache
            .iter()
            .position(|s| s.seq == event.seq && s.prefill == event.prefill)
        {
            cache.remove(i);
        }
        if cache.len() >= 512 {
            cache.pop_front();
        }
        cache.push_back(event);
    }
    pub(super) fn cache_status(&self, id: usize, prefill_only: bool) -> Option<CacheStatus> {
        self.cache
            .lock()
            .iter()
            .rev()
            .find(|s| s.seq == id && (!prefill_only || s.prefill))
            .copied()
    }

    pub(super) fn final_rate(&self, id: usize) -> Option<f64> {
        self.recent
            .lock()
            .iter()
            .rev()
            .find(|(seq, _)| *seq == id)
            .map(|(_, rate)| *rate)
    }

    pub fn completed(
        &self,
        id: usize,
        input: usize,
        output: usize,
        cached: usize,
        prefill: usize,
        decode: usize,
    ) {
        if output > 1 && decode > 0 {
            let mut recent = self.recent.lock();
            if recent.len() >= 256 {
                recent.pop_front();
            }
            recent.push_back((id, (output - 1) as f64 * 1000.0 / decode as f64));
        }
        self.send(Record::Completion {
            ts: now(),
            id,
            input,
            output,
            cached,
            prefill,
            decode,
        });
    }
}
fn write(store: &Store, model: &str, record: Record) -> Result<()> {
    let db = store.0.lock();
    let (ts, kind, msg) = match record {
        Record::Log(ts, k, m) => (ts, k, m),
        Record::Completion {
            ts,
            id,
            input,
            output,
            cached,
            prefill,
            decode,
        } => {
            db.execute("INSERT INTO usage VALUES(?,?,1,?,?,?,?,?,?) ON CONFLICT(model,ts) DO UPDATE SET
                requests=requests+1,input=input+excluded.input,output=output+excluded.output,cached=cached+excluded.cached,
                prefill=prefill+excluded.prefill,decode=decode+excluded.decode,decoded=decoded+excluded.decoded",
                params![ts/60000*60000,model,input,output,cached,prefill,decode,output.saturating_sub(1)])?;
            let rate = |n: usize, ms: usize| {
                if ms == 0 {
                    "—".to_string()
                } else {
                    format!("{:.1}", n as f64 * 1000. / ms as f64)
                }
            };
            (ts,"inference".into(),format!("Sequence {id} · {model} · {input} input · {cached} cached · {output} output · first token {prefill} ms ({} tok/s) · decode {decode} ms ({} tok/s)",rate(input.saturating_sub(cached),prefill),rate(output.saturating_sub(1),decode)))
        }
    };
    db.execute(
        "INSERT INTO logs(ts,kind,message) VALUES(?,?,?)",
        params![ts, kind, msg],
    )?;
    let id = db.last_insert_rowid();
    if id % 256 == 0 {
        db.execute("DELETE FROM logs WHERE id<=?", [id - 10000])?;
    }
    Ok(())
}
pub(crate) async fn observe_api(
    State(rec): State<Recorder>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    struct RequestGuard(Arc<Mutex<Option<usize>>>);
    impl Drop for RequestGuard {
        fn drop(&mut self) {
            if let Some(n) = self.0.lock().as_mut() {
                *n -= 1
            }
        }
    }
    {
        let mut requests = rec.requests.lock();
        let Some(n) = requests.as_mut() else {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        };
        *n += 1;
    }
    let _guard = RequestGuard(rec.requests.clone());
    let start = std::time::Instant::now();
    let path = format!(
        "{} {}",
        req.method(),
        req.uri().path().chars().take(160).collect::<String>()
    );
    let res = next.run(req).await;
    rec.log(
        if res.status().is_success() {
            "api"
        } else {
            "error"
        },
        format!(
            "{path} · {} · headers {} ms",
            res.status(),
            start.elapsed().as_millis()
        ),
    );
    res
}
// Frequent title-bar polls only need the scheduler counters, not history,
// hardware monitoring or the session list.
pub(super) async fn runtime(State(app): State<App>) -> Json<Value> {
    let live = poll_snapshot(&app.engine, &app.last_live, LLMEngine::agent_snapshot);
    let last_rate = app.rec.recent.lock().back().map(|(_, rate)| *rate);
    Json(json!({"model":app.model, "live":live, "last_rate":last_rate}))
}

#[derive(Deserialize)]
pub(super) struct StatsQuery {
    range: String,
    tz: Option<String>,
}
pub(super) async fn stats(State(app): State<App>, Query(q): Query<StatsQuery>) -> Reply {
    let zone =
        q.tz.as_deref()
            .map(TimeZone::get)
            .transpose()
            .context("Invalid time zone")?
            .unwrap_or(TimeZone::UTC);
    let series = history(&app.db, &app.model, &q.range, now(), zone)?;
    let live = poll_snapshot(&app.engine, &app.last_live, LLMEngine::agent_snapshot);
    Ok(Json(
        json!({"series":series,"live":live,"hardware":app.hardware.read().clone(),
       "weights":app.weights,"dropped":app.rec.dropped.load(Ordering::Relaxed)}),
    ))
}
fn bucket_starts(range: &str, ts: i64, zone: TimeZone) -> Result<Vec<i64>> {
    let local = Timestamp::from_millisecond(ts)?.to_zoned(zone.clone());
    if range == "day" {
        // Count elapsed hours, retaining both occurrences of a repeated hour.
        // Align to the local clock even in zones with fractional-hour offsets.
        const HOUR: i64 = 3_600_000;
        let offset = i64::from(local.offset().seconds()) * 1000;
        let hour = ts - (ts + offset).rem_euclid(HOUR);
        return Ok((0..24).rev().map(|ago| hour - ago * HOUR).collect());
    }
    let today = local.date();
    let (start, step, count) = match range {
        "week" => (today, 1.day(), 7),
        "month" => (today, 1.day(), 30),
        "weeks" => (
            today.checked_sub(today.weekday().to_monday_zero_offset().days())?,
            1.week(),
            12,
        ),
        "months" => (today.first_of_month(), 1.month(), 12),
        _ => anyhow::bail!("Invalid period"),
    };
    // Resolve each midnight separately. Calendar days can have 23 or 25 hours.
    (0..count)
        .rev()
        .map(|ago| {
            let date = start.checked_sub(step.checked_mul(ago)?)?;
            Ok(date.to_zoned(zone.clone())?.timestamp().as_millisecond())
        })
        .collect()
}

fn history(db: &Store, model: &str, range: &str, ts: i64, zone: TimeZone) -> Result<Vec<Value>> {
    let starts = bucket_starts(range, ts, zone)?;
    // Read one snapshot and use the (model, ts) index for each half-open range.
    let mut db = db.0.lock();
    let tx = db.transaction()?;
    let mut data = Vec::with_capacity(starts.len());
    {
        let mut stmt = tx.prepare(
            "SELECT sum(input),sum(output),sum(cached),sum(requests),sum(prefill),sum(decode),sum(decoded)
             FROM usage WHERE model=?1 AND ts>=?2 AND ts<?3",
        )?;
        for (i, &start) in starts.iter().enumerate() {
            let end = starts.get(i + 1).copied().unwrap_or(ts + 1);
            let item = stmt.query_row(params![model, start, end], |row| {
                let mut item = json!({"ts": start});
                for (col, key) in [
                    "input", "output", "cached", "requests", "prefill", "decode", "decoded",
                ]
                .iter()
                .enumerate()
                {
                    item[*key] = json!(row.get::<_, Option<i64>>(col)?.unwrap_or_default());
                }
                Ok(item)
            })?;
            data.push(item);
        }
    }
    tx.commit()?;
    Ok(data)
}
#[derive(Deserialize)]
pub(super) struct LogQuery {
    #[serde(default)]
    before: i64,
    #[serde(default)]
    search: String,
    #[serde(default)]
    kind: String,
}
pub(super) async fn logs(State(app): State<App>, Query(q): Query<LogQuery>) -> Reply {
    let db = app.db.0.lock();
    let mut stmt=db.prepare("SELECT id,ts,kind,message FROM logs WHERE (?1=0 OR id<?1) AND (?2='' OR kind=?2) AND instr(lower(message),lower(?3))>0 ORDER BY id DESC LIMIT 150")?;
    let mut rows = stmt.query(params![q.before, q.kind, q.search])?;
    let mut out = vec![];
    while let Some(row) = rows.next()? {
        out.push(json!({"id":row.get::<_,i64>(0)?,"ts":row.get::<_,i64>(1)?,"kind":row.get::<_,String>(2)?,"message":row.get::<_,String>(3)?}));
    }
    Ok(Json(json!(out)))
}
pub(super) async fn smi(query: &str) -> Vec<Vec<String>> {
    let mut c = tokio::process::Command::new("nvidia-smi");
    c.args([query, "--format=csv,noheader,nounits"])
        .kill_on_drop(true);
    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(3), c.output()).await else {
        return vec![];
    };
    if !out.status.success() {
        return vec![];
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|s| s.split(", ").map(str::to_owned).collect())
        .collect()
}
pub(super) async fn monitor(slot: Arc<RwLock<Value>>) {
    let mut sys = System::new();
    loop {
        let (gpus, mut jobs) = tokio::join!(
            smi("--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu"),
            smi("--query-compute-apps=pid,process_name,used_gpu_memory")
        );
        jobs.retain(|j| j.len() == 3);
        jobs.sort_by_key(|j| std::cmp::Reverse(j[2].parse::<u64>().unwrap_or_default()));
        jobs.truncate(10);
        let Ok((s,mut v))=tokio::task::spawn_blocking(move||{
            sys.refresh_cpu_usage();sys.refresh_memory();
            sys.refresh_processes(ProcessesToUpdate::All,true);
            let mut ps:Vec<_>=sys.processes().values().collect();
            ps.sort_by(|a,b|b.cpu_usage().total_cmp(&a.cpu_usage()));
            let top:Vec<_>=ps.iter().take(10).map(|p|json!([p.pid().as_u32(),p.name().to_string_lossy(),p.cpu_usage(),p.memory()])).collect();
            let v=json!({"cpu":sys.global_cpu_usage(),"ram":sys.used_memory(),"total":sys.total_memory(),"processes":top});
            (sys,v)
        }).await else {return};
        sys = s;
        v["gpus"] = json!(gpus);
        v["jobs"] = json!(jobs);
        v["ts"] = json!(now());
        *slot.write() = v;
        tokio::time::sleep(Duration::from_secs(4)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_context_counts_the_full_prompt_and_only_this_steps_output() {
        let mut step = LiveContext::new(15_694, json!({"tool":12_449}));
        let prefill = step.snapshot(None);
        assert_eq!(prefill["usage"]["total_tokens"], 15_694);
        assert_eq!(prefill["parts"]["tool"], 12_449);
        let decoding = step.snapshot(Some(17));
        assert_eq!(decoding["usage"]["total_tokens"], 15_711);
        assert_eq!(decoding["usage"]["completion_tokens"], 17);
        assert_eq!(step.snapshot(None), decoding);
        assert_eq!(step.snapshot(Some(12)), decoding);
        let mut next = LiveContext::new(4_000, json!({}));
        assert_eq!(next.snapshot(None)["usage"]["total_tokens"], 4_000);
    }

    #[test]
    fn decode_rates_follow_each_sequence_and_exclude_prefill() {
        let mut first = Decode::new(1);
        let mut second = Decode::new(2);
        assert_eq!(first.sample(1, 0), None);
        assert_eq!(first.sample(21, 500), Some(40.0));
        assert_eq!(second.sample(51, 500), Some(100.0));
        assert_eq!(first.sample(41, 1000), Some(40.0));
        assert_eq!(first.sample(101, 1500), Some(80.0));
        assert_eq!(first.sample(101, 2500), Some(0.0));
        assert_eq!(first.sample(201, 5000), None);
        assert_eq!(first.sample(221, 5500), Some(40.0));
        assert_eq!(second.sample(101, 1000), Some(100.0));
    }

    #[test]
    fn cache_samples_are_isolated_and_keep_prefill_summary() -> Result<()> {
        let db = Arc::new(Store::open(Path::new(":memory:"))?);
        let rec = Recorder::start(db, "test".into());
        for (seq, prefill, misses) in [(1, true, 12), (2, true, 33), (1, true, 82), (1, false, 2)] {
            rec.cache_event(CacheStatus {
                seq,
                prefill,
                misses,
                ..Default::default()
            });
        }
        assert_eq!(rec.cache_status(1, false).unwrap().misses, 2);
        assert_eq!(rec.cache_status(1, true).unwrap().misses, 82);
        assert_eq!(rec.cache_status(2, false).unwrap().misses, 33);
        assert!(rec.cache_status(3, false).is_none());
        Ok(())
    }
    #[test]
    fn final_rate_survives_short_streams() -> Result<()> {
        let db = Arc::new(Store::open(Path::new(":memory:"))?);
        let rec = Recorder::start(db, "test".into());
        rec.completed(12, 100, 11, 0, 3000, 200);
        rec.completed(13, 10, 6, 0, 50, 1000);
        rec.completed(14, 10, 1, 0, 100, 0);
        assert_eq!(rec.final_rate(12), Some(50.0));
        assert_eq!(rec.final_rate(13), Some(5.0));
        assert_eq!(rec.final_rate(14), None);
        Ok(())
    }

    #[test]
    fn local_midnight_groups_usage_by_the_viewers_calendar() -> Result<()> {
        let db = Store::open(Path::new(":memory:"))?;
        // Midnight on Monday, January 1 in Shanghai is still Sunday in UTC.
        let ts = "2023-12-31T16:00:00Z"
            .parse::<Timestamp>()?
            .as_millisecond();
        for time in [ts - 60_000, ts] {
            db.0.lock().execute(
                "INSERT INTO usage VALUES(?, 'q', 1, 10, 2, 5, 100, 50, 1)",
                [time],
            )?;
        }
        for range in ["week", "month", "weeks", "months"] {
            let local = history(&db, "q", range, ts, TimeZone::get("Asia/Shanghai")?)?;
            let utc = history(&db, "q", range, ts, TimeZone::UTC)?;
            assert_eq!(local.last().unwrap()["ts"], ts);
            assert_eq!(local.last().unwrap()["input"], 10);
            assert_eq!(local[local.len() - 2]["input"], 10);
            assert_eq!(utc.last().unwrap()["input"], 20);
        }
        Ok(())
    }

    #[test]
    fn local_buckets_follow_dst_and_fractional_offsets() -> Result<()> {
        let ny = TimeZone::get("America/New_York")?;
        for (date, hours) in [("2024-03-11T05:00:00Z", 23), ("2024-11-04T06:00:00Z", 25)] {
            let ts = date.parse::<Timestamp>()?.as_millisecond();
            let days = bucket_starts("week", ts, ny.clone())?;
            assert_eq!(days[6] - days[5], hours * 3_600_000);
        }
        let ts = "2024-11-03T06:35:00Z"
            .parse::<Timestamp>()?
            .as_millisecond();
        let hours = bucket_starts("day", ts, ny.clone())?;
        assert_eq!(hours.len(), 24);
        assert_eq!(hours[23] - hours[22], 3_600_000);
        for &hour in &hours[22..] {
            assert_eq!(
                Timestamp::from_millisecond(hour)?
                    .to_zoned(ny.clone())
                    .hour(),
                1
            );
        }
        let kathmandu = TimeZone::get("Asia/Kathmandu")?;
        let hours = bucket_starts("day", ts, kathmandu.clone())?;
        assert_eq!(
            Timestamp::from_millisecond(hours[23])?
                .to_zoned(kathmandu)
                .minute(),
            0
        );
        Ok(())
    }

    #[test]
    fn calendar_buckets_keep_models_separate() -> Result<()> {
        let db = Store::open(Path::new(":memory:"))?;
        let ts = chrono::DateTime::parse_from_rfc3339("2024-01-01T00:00:00Z")?.timestamp_millis();
        for (model, time) in [("q", ts - 1), ("q", ts), ("q", ts), ("other", ts)] {
            write(
                &db,
                model,
                Record::Completion {
                    ts: time,
                    id: 1,
                    input: 128,
                    output: 9,
                    cached: 64,
                    prefill: 12,
                    decode: 36,
                },
            )?;
        }
        for range in ["day", "week", "month", "weeks", "months"] {
            let v = history(&db, "q", range, ts, TimeZone::UTC)?;
            let last = v.last().unwrap();
            assert_eq!(last["requests"], 2);
            assert_eq!(last["decoded"], 16);
            assert_eq!(last["cached"], 128);
            assert_eq!(v[v.len() - 2]["input"], 128);
        }
        Ok(())
    }
}
