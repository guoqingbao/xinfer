//! A profile holds many workspace roots. Each session keeps its own root
//! even when another tab selects a different workspace or the API port changes.
use super::*;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior};
use std::{fs, sync::Weak};
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock as AsyncRwLock};

// Register only active paths. Sessions, the Git sidebar and paired executors
// share these locks, independent of which tab selected the workspace.
#[derive(Default)]
pub(super) struct Gates {
    paths: Mutex<HashMap<PathBuf, Weak<AsyncRwLock<()>>>>,
}

pub(super) struct Guard {
    _root: OwnedRwLockWriteGuard<()>,
    _parents: Vec<OwnedRwLockReadGuard<()>>,
}

impl Gates {
    pub(super) async fn lock(&self, root: &Path) -> Guard {
        let mut locks = {
            let mut paths = self.paths.lock();
            paths.retain(|_, lock| lock.strong_count() != 0);
            root.ancestors()
                .map(|path| {
                    let entry = paths.entry(path.to_owned()).or_default();
                    entry.upgrade().unwrap_or_else(|| {
                        let lock = Arc::new(AsyncRwLock::new(()));
                        *entry = Arc::downgrade(&lock);
                        lock
                    })
                })
                .collect::<Vec<_>>()
        };
        // Acquire from the volume root down to avoid deadlocks. Siblings
        // share their ancestors, but a parent workspace excludes its subtree.
        let root = locks.remove(0);
        let mut parents = Vec::with_capacity(locks.len());
        for lock in locks.into_iter().rev() {
            parents.push(lock.read_owned().await);
        }
        Guard {
            _root: root.write_owned().await,
            _parents: parents,
        }
    }
}

fn path_key(path: &Path) -> Result<&str> {
    path.to_str().context("Expected a UTF-8 workspace path")
}

fn validate(root: &Path, data: &Path) -> Result<()> {
    ensure!(
        root.is_absolute() && root.parent().is_some() && root.is_dir(),
        "Choose an existing workspace directory"
    );
    ensure!(
        !data.starts_with(root) && !root.starts_with(data),
        "Use --agent-data outside the executor workspace"
    );
    ensure!(
        root.canonicalize()? == root,
        "Workspace directory has moved"
    );
    Ok(())
}

fn private_dir(data: &Path) -> Result<PathBuf> {
    let private = data.join("private");
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&private)?;
        let meta = private.symlink_metadata()?;
        ensure!(
            meta.is_dir()
                && meta.uid() == unsafe { libc::geteuid() }
                && meta.permissions().mode() & 0o077 == 0,
            "Agent private directory must be owner-only"
        );
    }
    #[cfg(not(unix))]
    fs::create_dir_all(&private)?;
    Ok(private)
}

// Older profiles had one workspace and stored sessions without the root.
fn upgrade(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS model_folders(path TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS workspaces(root TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS imports(source TEXT PRIMARY KEY);",
    )?;
    if tx.table_exists(None, "workspace")? {
        if let Some(root) = tx
            .query_row("SELECT root FROM workspace WHERE id=1", [], |r| {
                r.get::<_, String>(0)
            })
            .optional()?
        {
            tx.execute("INSERT OR IGNORE INTO workspaces(root) VALUES(?)", [&root])?;
            tx.execute("UPDATE sessions SET data=json_set(data,'$.workspace',?1) WHERE json_extract(data,'$.workspace') IS NULL",[root])?;
        }
    }
    tx.commit()?;
    Ok(())
}

fn import_ports(conn: &mut Connection, base: &Path) -> Result<()> {
    let mut sources = Vec::new();
    for entry in fs::read_dir(base)? {
        let entry = entry?;
        let name = entry.file_name();
        if !entry.file_type()?.is_dir()
            || name
                .to_str()
                .and_then(|n| n.strip_prefix("agent-"))
                .and_then(|n| n.parse::<u16>().ok())
                .is_none()
        {
            continue;
        }
        let dir = entry.path().join("private");
        let db = dir.join("workspace.sqlite");
        if !dir.symlink_metadata().is_ok_and(|m| m.is_dir())
            || !db.symlink_metadata().is_ok_and(|m| m.is_file())
        {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let meta = dir.metadata()?;
            let uid = unsafe { libc::geteuid() };
            if meta.uid() != uid
                || db.metadata()?.uid() != uid
                || meta.permissions().mode() & 0o077 != 0
            {
                continue;
            }
        }
        sources.push(db);
    }
    sources.sort();
    for db in sources {
        let source = path_key(&db)?;
        if conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM imports WHERE source=?)",
            [source],
            |r| r.get::<_, bool>(0),
        )? {
            continue;
        }
        // Copy each old history and record its import atomically. Never replay
        // a source after a user has removed a session from the new profile.
        let url = reqwest::Url::from_file_path(&db)
            .map_err(|_| anyhow::anyhow!("Invalid history path"))?;
        conn.execute("ATTACH DATABASE ? AS legacy", [format!("{url}?mode=ro")])?;
        let result = import_one(conn, source);
        conn.execute_batch("DETACH DATABASE legacy")?;
        result.with_context(|| format!("Importing {}", db.display()))?;
    }
    Ok(())
}

fn import_one(conn: &mut Connection, source: &str) -> Result<()> {
    let tx = conn.transaction()?;
    if tx.execute("INSERT OR IGNORE INTO imports VALUES(?)", [source])? == 0 {
        return Ok(());
    }
    // A previous launch may have exited partway through creating its
    // database. Leave it unmarked so a later launch can retry.
    if !tx.table_exists(Some("legacy"), "workspace")?
        || tx.table_exists(Some("legacy"), "workspaces")?
    {
        return Ok(());
    }
    let Some(root) = tx
        .query_row("SELECT root FROM legacy.workspace WHERE id=1", [], |row| {
            row.get::<_, String>(0)
        })
        .optional()?
    else {
        return Ok(());
    };
    tx.execute("INSERT OR IGNORE INTO workspaces VALUES(?)", [&root])?;
    // A port directory may be a copy of another one. Import each session
    // and its transcript together, without duplicating existing events.
    tx.execute_batch("CREATE TEMP TABLE incoming AS SELECT id FROM legacy.sessions EXCEPT SELECT id FROM main.sessions;")?;
    tx.execute(
        "INSERT INTO sessions SELECT id,updated,json_set(data,'$.workspace',?1)
                FROM legacy.sessions WHERE id IN incoming",
        [root],
    )?;
    tx.execute_batch("INSERT INTO events(session,ts,kind,data)
        SELECT session,ts,kind,data FROM legacy.events WHERE session IN incoming ORDER BY id;
        DROP TABLE temp.incoming;
        INSERT OR IGNORE INTO executors SELECT * FROM legacy.executors;
        INSERT INTO logs(ts,kind,message) SELECT ts,kind,message FROM legacy.logs ORDER BY id;
        INSERT INTO usage SELECT * FROM legacy.usage WHERE true ON CONFLICT(model,ts) DO UPDATE SET
        requests=requests+excluded.requests,input=input+excluded.input,output=output+excluded.output,
        cached=cached+excluded.cached,prefill=prefill+excluded.prefill,decode=decode+excluded.decode,decoded=decoded+excluded.decoded;")?;
    if tx.table_exists(Some("legacy"), "model_folders")? {
        tx.execute_batch(
            "INSERT OR IGNORE INTO model_folders SELECT path FROM legacy.model_folders",
        )?;
    }
    tx.commit()?;
    Ok(())
}

pub(super) fn open(root: &Path, data: Option<PathBuf>) -> Result<(Arc<Store>, PathBuf)> {
    let (data, legacy) = match data {
        Some(path) => (path, None),
        None => {
            let base = dirs::data_local_dir()
                .context("No user data directory")?
                .join("xinfer");
            (base.join("agent"), Some(base))
        }
    };
    open_profile(root, &data, legacy.as_deref())
}
fn open_profile(root: &Path, data: &Path, legacy: Option<&Path>) -> Result<(Arc<Store>, PathBuf)> {
    fs::create_dir_all(data)?;
    let data = data.canonicalize()?;
    validate(root, &data)?;
    let private = private_dir(&data)?;
    let db = Arc::new(Store::open(&private.join("workspace.sqlite"))?);
    {
        let mut conn = db.0.lock();
        upgrade(&mut conn)?;
        if let Some(base) = legacy {
            import_ports(&mut conn, &base.canonicalize()?)?
        }
        conn.execute(
            "INSERT OR IGNORE INTO workspaces VALUES(?)",
            [path_key(root)?],
        )?;
    }
    Ok((db, data))
}

impl Store {
    pub(super) fn roots(&self) -> Result<Vec<String>> {
        let db = self.0.lock();
        let mut stmt = db.prepare("SELECT root FROM workspaces ORDER BY root")?;
        let roots = stmt.query_map([], |r| r.get(0))?;
        Ok(roots.collect::<rusqlite::Result<_>>()?)
    }
    pub(super) fn check_root(&self, root: &Path, data: &Path) -> Result<()> {
        let known = self.0.lock().query_row(
            "SELECT EXISTS(SELECT 1 FROM workspaces WHERE root=?)",
            [path_key(root)?],
            |r| r.get::<_, bool>(0),
        )?;
        ensure!(known, "Unknown workspace. Add it first.");
        validate(root, data)
    }
}
#[derive(Deserialize)]
pub(super) struct Folder {
    path: PathBuf,
}

// The private folder picker lists one level at a time. Browsing a parent
// (including home) never registers it or changes an executor's access.
fn suggestions(path: &Path, data: &Path) -> Result<Value> {
    const LIMIT: usize = 100;
    ensure!(path.is_absolute(), "Enter an absolute folder path");
    let (dir, prefix) = if path.is_dir() {
        (path, String::new())
    } else {
        let raw = path_key(path)?;
        ensure!(!raw.ends_with(std::path::is_separator), "Folder not found");
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .context("Invalid folder name")?;
        (
            path.parent().context("Folder not found")?,
            name.to_lowercase(),
        )
    };
    let root = dir.canonicalize().context("Cannot open folder")?;
    ensure!(
        !root.starts_with(data),
        "Cannot browse the agent data folder"
    );
    let mut names = std::collections::BTreeSet::new();
    let mut truncated = false;
    for entry in fs::read_dir(&root)
        .context("Cannot list subfolders")?
        .flatten()
    {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.starts_with('.') && !prefix.starts_with('.') {
            continue;
        }
        let key = name.to_lowercase();
        if !key.starts_with(&prefix)
            || entry.path() == data
            || !entry.file_type().is_ok_and(|kind| kind.is_dir())
        {
            continue;
        }
        names.insert((key, name));
        if names.len() > LIMIT {
            names.pop_last();
            truncated = true;
        }
    }
    let folders = names
        .into_iter()
        .map(|(_, name)| json!({"name": name, "path": dir.join(&name).join("")}))
        .collect::<Vec<_>>();
    Ok(json!({
        "folders": folders,
        "parent": path.parent().map(|parent| parent.join("")),
        "partial": !prefix.is_empty(),
        "browse_only": prefix.is_empty() && (root.parent().is_none() || data.starts_with(&root)),
        "truncated": truncated,
    }))
}

pub(super) async fn browse(State(app): State<App>, Json(req): Json<Folder>) -> Reply {
    let result = tokio::task::spawn_blocking(move || suggestions(&req.path, &app.data)).await??;
    Ok(Json(result))
}

pub(super) async fn add(State(app): State<App>, Json(req): Json<Folder>) -> Reply {
    ensure!(
        req.path.is_absolute(),
        "Enter an absolute workspace path on the server"
    );
    let root = req
        .path
        .canonicalize()
        .context("Cannot open workspace folder")?;
    validate(&root, &app.data)?;
    app.db.0.lock().execute(
        "INSERT OR IGNORE INTO workspaces VALUES(?)",
        [path_key(&root)?],
    )?;
    Ok(Json(json!({"root":root})))
}

// Two servers on different ports may share a profile. Serialize mutations
// to the same session across processes, leaving unrelated sessions parallel.
pub(super) struct SessionLease(fs::File);

impl Drop for SessionLease {
    fn drop(&mut self) {
        // A concurrently spawned process may still hold a duplicate of the
        // descriptor between fork and exec. Closing our copy alone can leave
        // the session locked until that process releases its copy.
        let _ = self.0.unlock();
    }
}

pub(super) fn reserve(data: &Path, id: &str) -> Result<SessionLease> {
    let key = uuid::Uuid::parse_str(id)
        .context("Invalid session ID")?
        .simple();
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(data.join("private").join(format!("{key}.lock")))?;
    file.try_lock()
        .context("Session is busy on another server")?;
    Ok(SessionLease(file))
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("xinfer-workspaces-{}", uuid()));
            fs::create_dir(&path).unwrap();
            Self(path.canonicalize().unwrap())
        }
        fn project(&self, name: &str) -> PathBuf {
            let dir = self.0.join(name);
            fs::create_dir_all(&dir).unwrap();
            dir
        }
        fn legacy(&self, port: u16, root: &Path, id: &str) -> Result<()> {
            let dir = private_dir(&self.0.join(format!("agent-{port}")))?;
            let db = Store::open(&dir.join("workspace.sqlite"))?;
            let conn = db.0.lock();
            conn.execute_batch(
                "CREATE TABLE workspace(id INTEGER PRIMARY KEY,root TEXT);
             CREATE TABLE model_folders(path TEXT PRIMARY KEY);
             INSERT INTO model_folders VALUES('/data');
             INSERT INTO usage VALUES(5,'model',1,1,2,0,1,1,1);",
            )?;
            conn.execute("INSERT INTO workspace VALUES(1,?)", [path_key(root)?])?;
            let s = json!({"id":id,"title":"legacy","cwd":root,"executor":"local","mode":"smart","thinking":false,"updated":5});
            conn.execute("INSERT INTO sessions VALUES(?,5,?)", [id, &s.to_string()])?;
            drop(conn);
            db.event(id, "user", json!({"content":"hello"}))?;
            Ok(())
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn folder_picker_lists_children_and_filters_partial_paths() -> Result<()> {
        let f = Fixture::new();
        let data = f.project("profile");
        let project = f.project("Candle Tools");
        f.project("Candle Tools/src");
        f.project("another");
        f.project(".hidden");
        fs::write(f.0.join("file"), "")?;
        let home = suggestions(&f.0, &data)?;
        assert_eq!(home["browse_only"], true);
        assert_eq!(home["folders"].as_array().unwrap().len(), 2);
        assert_eq!(home["folders"][0]["name"], "another");
        let matches = suggestions(&f.0.join("can"), &data)?;
        assert_eq!(matches["partial"], true);
        assert_eq!(
            matches["folders"],
            json!([{"name":"Candle Tools","path":project.join("")}])
        );
        let nested = suggestions(&project, &data)?;
        assert_eq!(nested["parent"], json!(f.0.join("")));
        assert_eq!(nested["folders"][0]["name"], "src");
        assert_eq!(nested["browse_only"], false);
        assert_eq!(
            suggestions(&f.0.join(".h"), &data)?["folders"][0]["name"],
            ".hidden"
        );
        assert!(suggestions(Path::new("relative"), &data).is_err());
        assert!(suggestions(&data, &data).is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&data, f.0.join("alias"))?;
            assert!(suggestions(&f.0.join("alias"), &data).is_err());
        }
        Ok(())
    }

    #[test]
    fn migrate_once_across_ports_and_roots() -> Result<()> {
        let f = Fixture::new();
        let a = f.project("one");
        let b = f.project("two");
        let profile = f.0.join("agent");
        f.legacy(8200, &a, "a")?;
        f.legacy(8008, &b, "b")?;
        let partial = private_dir(&f.0.join("agent-8123"))?;
        drop(Store::open(&partial.join("workspace.sqlite"))?);
        let (db, _) = open_profile(&a, &profile, Some(&f.0))?;
        assert_eq!(db.roots()?.len(), 2);
        assert_eq!(db.get("a")?.workspace, a);
        assert_eq!(db.get("b")?.workspace, b);
        assert!(db.check_root(&f.project("unregistered"), &profile).is_err());
        assert!(validate(&f.0, &profile).is_err());
        assert!(validate(&profile.join("private"), &profile).is_err());
        assert_eq!(db.events("a", 0)?[0]["data"]["content"], "hello");
        db.0.lock()
            .execute("DELETE FROM sessions WHERE id='a'", [])?;
        drop(db);
        let (db, _) = open_profile(&b, &profile, Some(&f.0))?;
        assert_eq!(db.list()?.len(), 1);
        assert_eq!(db.events("b", 0)?.len(), 1);
        assert_eq!(
            db.0.lock()
                .query_row("SELECT requests FROM usage", [], |r| r.get::<_, usize>(0))?,
            2
        );
        assert_eq!(
            db.0.lock()
                .query_row("SELECT COUNT(*) FROM model_folders", [], |r| r
                    .get::<_, usize>(0))?,
            1
        );
        let original = Connection::open(f.0.join("agent-8200/private/workspace.sqlite"))?;
        assert_eq!(
            original.query_row("SELECT COUNT(*) FROM sessions", [], |r| r
                .get::<_, usize>(0))?,
            1
        );
        Ok(())
    }

    #[test]
    fn explicit_profile_isolated_and_session_lock_exclusive() -> Result<()> {
        let f = Fixture::new();
        let a = f.project("one");
        let b = f.project("two");
        f.legacy(8000, &a, "a")?;
        let (db, data) = open_profile(&b, &f.0.join("account"), None)?;
        assert!(db.list()?.is_empty());
        assert!(db.check_root(&a, &data).is_err());
        db.check_root(&b, &data)?;
        assert!(validate(&f.0, &data).is_err());
        assert!(validate(&data.join("private"), &data).is_err());
        let (upgraded, _) = open_profile(&b, &f.0.join("agent-8000"), None)?;
        assert_eq!(upgraded.get("a")?.workspace, a);
        assert_eq!(upgraded.roots()?.len(), 2);
        let id = uuid();
        let guard = reserve(&data, &id)?;
        assert!(reserve(&data, &id).is_err());
        assert!(reserve(&data, "../bad").is_err());
        #[cfg(unix)]
        let _inherited = guard.0.try_clone()?;
        drop(guard);
        reserve(&data, &id)?;
        Ok(())
    }
}
