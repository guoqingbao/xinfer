use super::*;
use parking_lot::Mutex;
use rusqlite::{params, Connection, OptionalExtension};

pub(super) const EVENT_PAGE: usize = 128;

pub(super) struct Store(pub Mutex<Connection>);

#[derive(Serialize, Deserialize, Clone, Debug)]
pub(super) struct Session {
    pub id: String,
    pub title: String,
    pub workspace: PathBuf,
    pub cwd: String,
    pub executor: String,
    #[serde(default)]
    pub system: String,
    pub mode: Mode,
    pub thinking: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<String>,
    #[serde(default = "default_compact_percent")]
    pub compact_percent: u8,
    #[serde(default = "default_max_continuous_tool_calls")]
    pub max_continuous_tool_calls: NonZeroU32,
    #[serde(default)]
    pub web: bool,
    pub updated: i64,
}

// Older Muse streams stored ATEM calls both as commentary and as structured
// calls. Clean only the read view, so the UI and model see the same message.
fn clean_muse_commentary(message: &mut Value) {
    if message["role"] != "assistant"
        || !message["tool_calls"]
            .as_array()
            .is_some_and(|calls| !calls.is_empty())
    {
        return;
    }
    let Some(text) = message["content"].as_str() else {
        return;
    };
    // Replayed, escaped markup can also start with a damaged recipient tag.
    let damaged = "<\u{200c}>\n<atem:parameter name=";
    let start = text.find(damaged).or_else(|| {
        let (prefix, xml) = text.split_once("<atem:function_calls>")?;
        (xml.trim_start().starts_with("<atem:invoke ")
            && xml.trim_end().ends_with("</atem:function_calls>"))
        .then_some(prefix.len())
    });
    if let Some(i) = start {
        message["content"] = json!(&text[..i]);
    }
}

// Older transcripts may contain many identical truncated pages. Only drop
// whole consecutive, text-free read exchanges. Keep the audit log unchanged.
fn duplicate_page(history: &[Value], batch: usize, result: &Value) -> bool {
    if batch < 2
        || history.len() != batch + 1
        || result["name"] != "read_file"
        // Current agents suppress duplicate calls during execution and record
        // that decision. Identical pages can be legitimate at different offsets.
        || result.get("skipped").is_some()
        || result["error"] == true
    {
        return false;
    }
    let previous = &history[batch - 2];
    let current = &history[batch];
    let read_only = |m: &Value| {
        m["role"] == "assistant"
            && m["content"] == ""
            && m["tool_calls"].as_array().is_some_and(|calls| {
                calls.len() == 1 && calls[0]["function"]["name"] == "read_file"
            })
    };
    read_only(previous)
        && read_only(current)
        && previous["tool_calls"][0]["function"] == current["tool_calls"][0]["function"]
        && history[batch - 1]["role"] == "tool"
        && history[batch - 1]["content"] == result["output"]
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        let c = Connection::open(path)?;
        c.busy_timeout(Duration::from_secs(5))?;
        c.execute_batch("PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, updated INTEGER, data TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,
            session TEXT REFERENCES sessions(id) ON DELETE CASCADE, ts INTEGER, kind TEXT, data TEXT);
        CREATE INDEX IF NOT EXISTS timeline ON events(session,id);
        CREATE TABLE IF NOT EXISTS executors(id TEXT PRIMARY KEY, data TEXT);
        CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, kind TEXT, message TEXT);
        CREATE TABLE IF NOT EXISTS usage(ts INTEGER, model TEXT, requests INTEGER, input INTEGER, output INTEGER,
            cached INTEGER, prefill INTEGER, decode INTEGER, decoded INTEGER, PRIMARY KEY(model, ts));")?;
        Ok(Self(Mutex::new(c)))
    }
    pub fn list(&self) -> Result<Vec<Session>> {
        let db = self.0.lock();
        let mut q = db.prepare("SELECT data FROM sessions ORDER BY updated DESC")?;
        let mut rows = q.query([])?;
        let mut out = vec![];
        while let Some(row) = rows.next()? {
            out.push(serde_json::from_str(&row.get::<_, String>(0)?)?);
        }
        Ok(out)
    }
    pub fn get(&self, id: &str) -> Result<Session> {
        let s: String = self
            .0
            .lock()
            .query_row("SELECT data FROM sessions WHERE id=?", [id], |r| r.get(0))
            .context("Session not found")?;
        Ok(serde_json::from_str(&s)?)
    }
    pub fn save(&self, s: &Session) -> Result<()> {
        self.0.lock().execute("INSERT INTO sessions VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET updated=excluded.updated,data=excluded.data",
            params![s.id,s.updated,serde_json::to_string(s)?])?;
        Ok(())
    }
    // Commit the grant and its audit record together before the approved action.
    // The running turn and subsequent turns must see the same permission mode.
    pub fn record_decision(&self, s: &mut Session, d: &Decision) -> Result<()> {
        let mut db = self.0.lock();
        let tx = db.transaction()?;
        if d.scope == ApprovalScope::Session {
            ensure!(
                d.allow && matches!(s.mode, Mode::Smart | Mode::Ask),
                "Invalid session grant"
            );
            s.mode = Mode::Full;
            ensure!(
                tx.execute(
                    "UPDATE sessions SET data=? WHERE id=?",
                    params![serde_json::to_string(&s)?, s.id]
                )? == 1,
                "Session not found"
            );
        }
        tx.execute(
            "INSERT INTO events(session,ts,kind,data) VALUES(?,?,'decision',?)",
            params![
                s.id,
                now(),
                json!({"allow":d.allow,"scope":d.scope}).to_string()
            ],
        )?;
        tx.commit()?;
        Ok(())
    }
    pub fn event(&self, id: &str, kind: &str, data: Value) -> Result<()> {
        self.0.lock().execute(
            "INSERT INTO events(session,ts,kind,data) VALUES(?,?,?,?)",
            params![id, now(), kind, data.to_string()],
        )?;
        Ok(())
    }
    fn event_row(row: &rusqlite::Row<'_>) -> Result<Value> {
        let kind: String = row.get(2)?;
        let mut data: Value = serde_json::from_str(&row.get::<_, String>(3)?)?;
        if kind == "assistant" {
            clean_muse_commentary(&mut data);
        }
        // Checkpoint messages are for model replay only. The original transcript
        // is already available to the UI, including all tool results.
        if kind == "compaction" {
            if let Some(fields) = data.as_object_mut() {
                fields.remove("messages");
            }
        }
        Ok(json!({"id":row.get::<_,i64>(0)?,"ts":row.get::<_,i64>(1)?,
            "kind":kind, "data":data}))
    }

    // Seed the session meter once when opening a paged transcript. The UI
    // adds the initial page and live events, never the older pages again.
    pub fn prompt_usage_before(&self, id: &str, before: i64) -> Result<Value> {
        let (input, cached): (u64, u64) = self.0.lock().query_row(
            "SELECT COALESCE(SUM(json_extract(data, '$.usage.prompt_tokens')), 0),
                    COALESCE(SUM(json_extract(data, '$.usage.prompt_tokens_details.cached_tokens')), 0)
             FROM events WHERE session=? AND kind='context' AND id<?",
            params![id, before],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        Ok(json!({"input":input,"cached":cached}))
    }

    // Forward cursor used by live polling and existing API clients.
    pub fn events(&self, id: &str, after: i64) -> Result<Vec<Value>> {
        let db = self.0.lock();
        let mut stmt = db.prepare(
            "SELECT id,ts,kind,data FROM events WHERE session=? AND id>? ORDER BY id LIMIT ?",
        )?;
        let mut rows = stmt.query(params![id, after, EVENT_PAGE])?;
        let mut out = vec![];
        while let Some(row) = rows.next()? {
            out.push(Self::event_row(row)?);
        }
        Ok(out)
    }

    // Open at the newest events (before=0), then page backwards by exclusive ID.
    // Read one extra row to distinguish a full page from the start of history.
    pub fn events_before(
        &self,
        id: &str,
        before: i64,
    ) -> Result<(Vec<Value>, bool, Option<Value>)> {
        let db = self.0.lock();
        let mut stmt = db.prepare(
            "SELECT id,ts,kind,data FROM events WHERE session=? AND id<? ORDER BY id DESC LIMIT ?",
        )?;
        let bound = if before == 0 { i64::MAX } else { before };
        let mut rows = stmt.query(params![id, bound, EVENT_PAGE + 1])?;
        let mut events = Vec::new();
        while let Some(row) = rows.next()? {
            events.push(Self::event_row(row)?);
        }
        let older = events.len() > EVENT_PAGE;
        if older {
            events.pop();
        }
        events.reverse();
        if older {
            // Prefer a complete turn. For a single very long turn keep the
            // bounded page but leave orphaned decisions/results with their call.
            let skip = events
                .iter()
                .position(|e| e["kind"] == "user")
                .unwrap_or_else(|| {
                    events
                        .iter()
                        .take_while(|e| e["kind"] == "decision" || e["kind"] == "tool")
                        .count()
                });
            if skip < events.len() {
                events.drain(..skip);
            }
        }
        // An interrupted or tool-heavy turn can push the most recent context
        // outside this page. Never make the UI replay the rest to recover it.
        let context = if before == 0 && older && !events.iter().any(|e| e["kind"] == "context") {
            db.query_row("SELECT data FROM events WHERE session=? AND kind='context' AND id<? ORDER BY id DESC LIMIT 1",
                params![id, events[0]["id"].as_i64()], |r| r.get::<_, String>(0))
                .optional()?.map(|raw| serde_json::from_str(&raw)).transpose()?
        } else {
            None
        };
        Ok((events, older, context))
    }
    // The successful tool result is the checkpoint. Do not restore a rejected
    // plan, an older instruction's checklist, or any cross-session data.
    pub fn checklist(&self, id: &str) -> Result<Option<String>> {
        let db = self.0.lock();
        let mut stmt = db.prepare(
            "SELECT kind,data FROM events WHERE session=? AND kind IN ('user','tool') ORDER BY id DESC"
        )?;
        let mut rows = stmt.query([id])?;
        while let Some(row) = rows.next()? {
            if row.get::<_, String>(0)? == "user" {
                break;
            }
            let data: Value = serde_json::from_str(&row.get::<_, String>(1)?)?;
            if data["name"] == "todowrite" && data["error"] == false {
                return Ok(data["output"].as_str().map(str::to_owned));
            }
        }
        Ok(None)
    }

    // Only complete model turns are replayed. Interrupted tool calls are never re-executed.
    pub fn history(&self, id: &str) -> Result<Vec<Value>> {
        let db = self.0.lock();
        let mut stmt=db.prepare("SELECT kind,data FROM events WHERE session=? AND kind IN ('user','assistant','tool','error','stopped','compaction') ORDER BY id DESC")?;
        let mut rows = stmt.query([id])?;
        // Reconstruct complete exchanges in chronological order. Keep valid earlier
        // turns after an interruption, and discard a dangling assistant tool batch
        // (e.g. the server restarted during an approval). Never retry side effects.
        let mut history = vec![];
        let mut tail = vec![];
        let mut size = 0;
        while let Some(row) = rows.next()? {
            let kind: String = row.get(0)?;
            let raw: String = row.get(1)?;
            if kind == "compaction" {
                let mut checkpoint: Value = serde_json::from_str(&raw)?;
                history = serde_json::from_value(checkpoint["messages"].take())?;
                break;
            }
            // A large diff belongs in the UI, not in the model's replay budget.
            // Stop at a user boundary so we never discard the entire preceding
            // task just because its first tool result fell outside the window.
            let mut data = serde_json::from_str::<Value>(&raw)?;
            if kind == "tool" {
                if let Some(fields) = data.as_object_mut() {
                    fields.remove("diff");
                    fields.remove("revisions");
                    fields.remove("sources");
                }
                size += data["output"].as_str().map_or(0, str::len);
            } else {
                size += raw.len();
            }
            let full = size >= 8 * 1024 * 1024 && kind == "user";
            tail.push((kind, data));
            if full {
                break;
            }
        }
        let mut pending = vec![];
        let mut batch = 0;
        for (kind, data) in tail.into_iter().rev() {
            if kind == "tool" {
                if pending.last() == Some(&data["id"]) {
                    pending.pop();
                    if duplicate_page(&history, batch, &data) {
                        history.truncate(batch);
                        continue;
                    }
                    history.push(
                        json!({"role":"tool","tool_call_id":data["id"],"content":data["output"]}),
                    );
                }
                continue;
            }
            if !pending.is_empty() {
                history.truncate(batch);
                pending.clear();
            }
            if kind == "user" {
                history.push(data);
            } else if kind == "assistant" && !history.is_empty() {
                if let Some(calls) = data["tool_calls"].as_array() {
                    batch = history.len();
                    pending.extend(calls.iter().rev().map(|c| c["id"].clone()));
                }
                history.push(data);
            } else if kind == "error" || kind == "stopped" {
                // Keep finished tool results, but not an unanswered instruction.
                if history.last().is_some_and(|m| m["role"] == "user") {
                    history.pop();
                }
            }
        }
        if !pending.is_empty() {
            history.truncate(batch);
        }
        for message in &mut history {
            clean_muse_commentary(message);
        }
        Ok(history)
    }
    pub fn executors(&self) -> Result<Vec<crate::agent::remote::Remote>> {
        let db = self.0.lock();
        let mut stmt = db.prepare("SELECT data FROM executors")?;
        let mut rows = stmt.query([])?;
        let mut out = vec![];
        while let Some(r) = rows.next()? {
            out.push(serde_json::from_str(&r.get::<_, String>(0)?)?);
        }
        Ok(out)
    }
}
