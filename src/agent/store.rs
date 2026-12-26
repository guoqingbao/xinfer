use super::*;
use parking_lot::Mutex;
use rusqlite::{params, Connection};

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
    pub updated: i64,
}

// Older transcripts may contain many identical truncated pages. Only drop
// whole consecutive, text-free read exchanges. Keep the audit log unchanged.
fn duplicate_page(history: &[Value], batch: usize, result: &Value) -> bool {
    if batch < 2
        || history.len() != batch + 1
        || result["name"] != "read_file"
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
    pub fn events(&self, id: &str, after: i64) -> Result<Vec<Value>> {
        let db = self.0.lock();
        let mut stmt = db.prepare(
            "SELECT id,ts,kind,data FROM events WHERE session=? AND id>? ORDER BY id LIMIT 128",
        )?;
        let mut rows = stmt.query(params![id, after])?;
        let mut out = vec![];
        while let Some(row) = rows.next()? {
            out.push(json!({"id":row.get::<_,i64>(0)?,"ts":row.get::<_,i64>(1)?,"kind":row.get::<_,String>(2)?,
              "data":serde_json::from_str::<Value>(&row.get::<_,String>(3)?)?}));
        }
        Ok(out)
    }
    // Only complete model turns are replayed. Interrupted tool calls are never re-executed.
    pub fn history(&self, id: &str) -> Result<Vec<Value>> {
        let db = self.0.lock();
        let mut stmt=db.prepare("SELECT kind,data FROM events WHERE session=? AND kind IN ('user','assistant','tool','error','stopped') ORDER BY id DESC LIMIT 192")?;
        let mut rows = stmt.query([id])?;
        // Reconstruct complete exchanges in chronological order. Keep valid earlier
        // turns after an interruption, and discard a dangling assistant tool batch
        // (e.g. the server restarted during an approval). Never retry side effects.
        let mut tail = vec![];
        let mut size = 0;
        while let Some(row) = rows.next()? {
            let kind: String = row.get(0)?;
            let raw: String = row.get(1)?;
            size += raw.len();
            if size > 1024 * 1024 && !tail.is_empty() {
                break;
            }
            tail.push((kind, serde_json::from_str::<Value>(&raw)?));
        }
        let mut history = vec![];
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
