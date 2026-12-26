use super::*;
use std::collections::HashSet;
struct Project(PathBuf);
impl Project {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("xi-tests-{}", uuid()));
        std::fs::create_dir(&dir).unwrap();
        Self(dir.canonicalize().unwrap())
    }
    async fn run(&self, name: &str, args: Value) -> Result<Outcome> {
        executor::execute(&self.0, ".", call(name, args), true, false).await
    }
    async fn git(&self, args: Value) -> Result<Outcome> {
        self.run("git", args).await
    }
}
impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn call(name: &str, args: Value) -> Call {
    Call {
        name: name.into(),
        args,
    }
}

#[test]
fn bearer_required() {
    let mut h = HeaderMap::new();
    let t = login_token();
    assert_eq!(t.len(), 16);
    assert!(t
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')));
    assert!(!authorized(&h, &t));
    h.insert(
        header::AUTHORIZATION,
        format!("Bearer {t}").parse().unwrap(),
    );
    assert!(authorized(&h, &t));
    assert!(!authorized(&h, &login_token()));
    assert!(!authorized(&h, &t[..15]));
}
#[test]
fn grants_are_scoped_to_file_and_mode() {
    let grants = HashSet::from(["lib.rs".to_string()]);
    let edit = call("edit_file", json!({"path":"lib.rs"}));
    assert!(!edit.needs_approval(&Mode::Smart, &grants));
    assert!(edit.needs_approval(&Mode::Ask, &grants));
    assert!(call("write_file", json!({"path":"main.rs"})).needs_approval(&Mode::Smart, &grants));
    let run = call("run", json!({}));
    assert!(run.needs_approval(&Mode::Smart, &grants));
    assert!(!run.needs_approval(&Mode::Full, &grants));
    assert!(!call("git", json!({"action":"diff"})).writes());
    assert!(call("git", json!({"action":"commit"})).writes());
}
#[test]
fn working_directory_is_relative_to_selected_workspace() -> Result<()> {
    let project = Project::new();
    let other = Project::new();
    let src = project.0.join("src");
    std::fs::create_dir(&src)?;
    assert_eq!(executor::directory(&project.0, ".")?, project.0);
    assert_eq!(executor::directory(&project.0, "src")?, src);
    assert_eq!(executor::directory(&project.0, src.to_str().unwrap())?, src);
    let err = executor::directory(&project.0, other.0.to_str().unwrap()).unwrap_err();
    assert!(err.to_string().contains("Add workspace"));
    Ok(())
}

#[tokio::test]
async fn paths_permissions_and_atomic_edits() -> Result<()> {
    let p = Project::new();
    for path in ["../escape", ".GiT/config", "/tmp", "sub/../../outside"] {
        assert!(p
            .run("write_file", json!({"path":path,"content":"x"}))
            .await
            .is_err());
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(std::env::temp_dir(), p.0.join("escape"))?;
        assert!(p.run("list_files", json!({"path":"escape"})).await.is_err());
    }
    assert!(executor::execute(
        &p.0,
        ".",
        call("write_file", json!({"path":"a","content":"foo"})),
        false,
        false
    )
    .await
    .is_err());
    assert!(p.run("run", json!({"command":"true"})).await.is_err());
    p.run(
        "write_file",
        json!({"path":"src/a","content":"foo\nfoo\nbar\n"}),
    )
    .await?;
    assert!(p
        .run("edit_file", json!({"path":"src/a","old":"foo","new":"baz"}))
        .await
        .is_err());
    let result = p
        .run("edit_file", json!({"path":"src/a","old":"bar","new":"baz"}))
        .await?;
    assert!(result.diff.contains("+baz"));
    assert!(p
        .run("search", json!({"query":"baz"}))
        .await?
        .output
        .contains("a:3: baz"));
    assert_eq!(
        std::fs::read_to_string(p.0.join("src/a"))?,
        "foo\nfoo\nbaz\n"
    );
    Ok(())
}
#[tokio::test]
async fn git_handles_unborn_dirty_and_staged_files() -> Result<()> {
    let p = Project::new();
    for args in [
        vec!["init", "-q", "-b", "main"],
        vec!["config", "user.name", "Tests"],
        vec!["config", "user.email", "test@example.invalid"],
    ] {
        assert!(std::process::Command::new("git")
            .args(args)
            .current_dir(&p.0)
            .status()?
            .success());
    }
    assert_eq!(
        p.git(json!({"action":"status"})).await?.repo["branch"],
        "main"
    );
    std::fs::write(p.0.join("a b"), "original")?;
    assert!(p
        .git(json!({"action":"diff","path":"a b"}))
        .await?
        .diff
        .contains("+original"));
    for op in ["stage", "unstage", "stage"] {
        p.git(json!({"action":op,"path":"a b"})).await?;
    }
    p.git(json!({"action":"commit","message":"first"})).await?;
    p.git(json!({"action":"branch","branch":"feature"})).await?;
    std::fs::write(p.0.join("a b"), "changed")?;
    assert!(p
        .git(json!({"action":"switch","branch":"main"}))
        .await
        .is_err());
    assert_eq!(
        p.git(json!({"action":"status"})).await?.repo["branch"],
        "feature"
    );
    Ok(())
}
#[test]
fn history_never_replays_incomplete_calls() -> Result<()> {
    let db = Store::open(Path::new(":memory:"))?;
    db.save(&Session {
        id: "1".into(),
        title: String::new(),
        workspace: "/test".into(),
        cwd: ".".into(),
        executor: "local".into(),
        system: String::new(),
        mode: Mode::Ask,
        thinking: false,
        updated: now(),
    })?;
    let user = json!({"role":"user","content":"debug"});
    let assistant = json!({"role":"assistant","content":"verified"});
    let calls = json!({"role":"assistant","tool_calls":[{"id":"a"},{"id":"b"}]});
    for (kind, msg) in [
        ("user", user.clone()),
        ("assistant", assistant.clone()),
        ("user", user.clone()),
        ("assistant", calls.clone()),
        ("tool", json!({"id":"a","output":"ok"})),
        ("stopped", json!({})),
        ("user", user.clone()),
    ] {
        db.event("1", kind, msg)?;
    }
    assert_eq!(db.history("1")?, vec![user.clone(), assistant, user]);
    db.event("1", "assistant", calls)?;
    db.event("1", "tool", json!({"id":"a","output":"ok"}))?;
    db.event("1", "tool", json!({"id":"b","output":"second"}))?;
    assert_eq!(db.history("1")?.last().unwrap()["content"], "second");
    Ok(())
}

#[test]
fn advertise_remote_first_and_only_reachable_addresses() {
    let any = SocketAddr::from(([0, 0, 0, 0], 8002));
    let lan = SocketAddr::from(([192, 0, 2, 5], 8002));
    let local = SocketAddr::from(([127, 0, 0, 1], 8002));
    assert_eq!(access_addresses(any, lan.ip()), [lan, local]);
    assert_eq!(access_addresses(any, local.ip()), [local]);
    assert_eq!(access_addresses(local, lan.ip()), [local]);
    assert_eq!(access_addresses(lan, lan.ip()), [lan]);
}

#[tokio::test]
async fn large_reads_resume_at_utf8_boundaries_without_gaps() -> Result<()> {
    let p = Project::new();
    let text = "a".repeat(23999) + "我" + &"b".repeat(24000) + "\nend";
    std::fs::write(p.0.join("source"), &text)?;
    let mut offset = 0;
    let mut rebuilt = String::new();
    loop {
        let result = p
            .run(
                "read_file",
                json!({"path":"source","offset":offset.to_string()}),
            )
            .await?;
        let (body, info) = result.output.rsplit_once("\n[Read bytes").unwrap();
        rebuilt.push_str(body);
        if let Some(next) = result.next_offset {
            assert!(next > offset && next <= offset + 24000);
            assert!(text.is_char_boundary(next));
            assert!(info.contains(&format!("next_offset={next}")));
            offset = next;
        } else {
            assert!(info.contains("End of file"));
            break;
        }
    }
    assert_eq!(rebuilt, text);
    Ok(())
}

#[test]
fn replay_compacts_identical_pages_without_changing_transcript() -> Result<()> {
    let db = Store::open(Path::new(":memory:"))?;
    db.save(&Session {
        id: "1".into(),
        title: String::new(),
        workspace: "/test".into(),
        cwd: ".".into(),
        executor: "local".into(),
        system: String::new(),
        mode: Mode::Smart,
        thinking: false,
        updated: now(),
    })?;
    db.event("1", "user", json!({"role":"user","content":"inspect"}))?;
    for i in 1..=34 {
        db.event("1","assistant",json!({"role":"assistant","content":"","tool_calls":[{"id":i,"function":{"name":"read_file","arguments":"{}"}}]}))?;
        db.event(
            "1",
            "tool",
            json!({"id":i,"name":"read_file","output":if i<=33{"repeated"}else{"different"}}),
        )?;
    }
    db.event("1", "error", json!({"message":"step limit"}))?;
    db.event("1", "user", json!({"role":"user","content":"continue"}))?;
    let history = db.history("1")?;
    assert_eq!(history.len(), 6);
    assert_eq!(history[2]["content"], "repeated");
    assert_eq!(history[4]["content"], "different");
    assert_eq!(db.events("1", 0)?.len(), 71);
    // Modern paginated reads must replay exactly, even for identical pages.
    for id in ["a", "b"] {
        db.event("1","assistant",json!({"role":"assistant","content":"","tool_calls":[{"id":id,"function":{"name":"read_file","arguments":"{}"}}]}))?;
        db.event(
            "1",
            "tool",
            json!({"id":id,"name":"read_file","output":"repeated","skipped":false}),
        )?;
    }
    let replay = db.history("1")?;
    assert_eq!(replay.len(), 10);
    assert_eq!(replay[7]["tool_call_id"], "a");
    assert_eq!(replay[9]["tool_call_id"], "b");
    Ok(())
}

#[test]
fn session_permission_applies_to_pending_and_later_calls_only_in_that_session() -> Result<()> {
    let db = Store::open(Path::new(":memory:"))?;
    let mut s = Session {
        id: uuid(),
        title: "".into(),
        workspace: "/test".into(),
        cwd: ".".into(),
        executor: "local".into(),
        system: "".into(),
        mode: Mode::Smart,
        thinking: false,
        updated: now(),
    };
    let other = Session {
        id: uuid(),
        ..s.clone()
    };
    db.save(&s)?;
    db.save(&other)?;
    let mut d: Decision = serde_json::from_value(json!({"approval":"ticket","allow":true}))?;
    let cmd = call("run", json!({"command":"cargo test"}));
    db.record_decision(&mut s, &d)?;
    assert!(cmd.needs_approval(&s.mode, &HashSet::new()));
    assert_eq!(db.get(&s.id)?.mode, Mode::Smart);
    d.scope = ApprovalScope::Session;
    d.allow = false;
    assert!(db.record_decision(&mut s, &d).is_err());
    assert_eq!(s.mode, Mode::Smart);
    d.allow = true;
    db.record_decision(&mut s, &d)?;
    assert!(!cmd.needs_approval(&s.mode, &HashSet::new()));
    assert_eq!(db.get(&s.id)?.mode, Mode::Full);
    assert_eq!(db.get(&other.id)?.mode, Mode::Smart);
    let events = db.events(&s.id, 0)?;
    assert_eq!(events[0]["data"]["scope"], "once");
    assert_eq!(events[1]["data"]["scope"], "session");
    Ok(())
}
#[tokio::test]
async fn smart_inspections_are_bounded_and_do_not_invoke_shell() -> Result<()> {
    use executor::Inspection;
    let p = Project::new();
    let cwd = p.0.to_str().unwrap();
    std::fs::write(p.0.join("sample.log"), "alpha\nbeta\ngamma\n")?;
    for (command, expected) in [
        ("cat sample.log | grep -i BETA", "beta"),
        ("find . -name '*.log' -type f | head -5", "sample.log"),
        ("ls -la 2>/dev/null | grep sample", "sample.log"),
        ("head -n 2 sample.log | tail -1", "beta"),
        ("cat sample.log | head -2 | wc -l", "2"),
    ] {
        let plan = Inspection::parse(&format!("cd {cwd} && {command}"), cwd).unwrap();
        let out = plan.execute(&p.0, cwd).await?;
        assert!(
            out.output.contains(expected),
            "{command} returned {}",
            out.output
        );
    }
    for command in [
        "cat ../file",
        "ls /.git",
        "cat .git/config",
        "cat /etc/passwd",
        "cd /tmp && ls",
        "find . -exec echo {} +",
        "find . -delete",
        "nvidia-smi -pl 1",
        "pwd && echo hello",
        "ls > sample.log",
        "ls | sh",
        "ls | grep x; pwd",
        "ls $(pwd)",
        "python3 -c 'print(1)'",
        "git checkout main",
        "cargo build",
        "tail -f sample.log",
    ] {
        assert!(Inspection::parse(command, cwd).is_none(), "{command}");
    }
    assert!(Inspection::parse(
        "nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits",
        cwd
    )
    .is_some());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("/tmp", p.0.join("other"))?;
        assert!(Inspection::parse("ls other", cwd)
            .unwrap()
            .execute(&p.0, cwd)
            .await
            .is_err());
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn local_background_lifecycle_and_foreground_isolation() -> Result<()> {
    use executor::TurnProcess;
    let p = Project::new();
    let mut active = TurnProcess::default();
    let start = call(
        "start_process",
        json!({"command":"echo started; echo log >&2; exec sleep 60"}),
    );
    let status = call("process_status", json!({"wait_seconds":"0"}));
    let stop = call("stop_process", json!({}));
    assert!(start.needs_approval(&Mode::Smart, &HashSet::new()));
    assert!(!start.needs_approval(&Mode::Full, &HashSet::new()));
    assert!(!status.needs_approval(&Mode::Smart, &HashSet::new()));
    assert!(!stop.needs_approval(&Mode::Smart, &HashSet::new()));
    let out = active.handle(&p.0, ".", &start).await?;
    assert!(out.output.starts_with("Running"));
    assert!(active.handle(&p.0, ".", &start).await.is_err());
    let mut other = TurnProcess::default();
    assert!(other.handle(&p.0, ".", &status).await.is_err());
    other.handle(&p.0, ".", &stop).await?;
    let cmd = call("run", json!({"command":"printf normal"}));
    let result = executor::execute(&p.0, ".", cmd, true, true).await?;
    assert_eq!(result.output, "normal");
    let out = active.handle(&p.0, ".", &status).await?;
    assert!(out.output.contains("started") && out.output.contains("log"));
    active.handle(&p.0, ".", &stop).await?;
    assert!(active.handle(&p.0, ".", &status).await.is_err());
    let failing = call(
        "start_process",
        json!({"command":"echo failed >&2; exit 7"}),
    );
    let mut out = active.handle(&p.0, ".", &failing).await?;
    if !out.error {
        out = active
            .handle(&p.0, ".", &call("process_status", json!({})))
            .await?;
    }
    assert!(out.error && out.output.contains("failed") && out.output.contains('7'));
    for cmd in ["start_process", "run"] {
        let bad = call(cmd, json!({"command":"sleep 120 &"}));
        if cmd == "start_process" {
            assert!(active.handle(&p.0, ".", &bad).await.is_err());
        } else {
            assert!(executor::execute(&p.0, ".", bad, true, true).await.is_err());
        }
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn dropping_turn_cleans_up_managed_process() -> Result<()> {
    let p = Project::new();
    let start = call(
        "start_process",
        json!({"command":"echo $$ > pid; exec sleep 90"}),
    );
    let mut process = executor::TurnProcess::default();
    process.handle(&p.0, ".", &start).await?;
    let pid: i32 = std::fs::read_to_string(p.0.join("pid"))?.trim().parse()?;
    drop(process);
    tokio::time::timeout(Duration::from_secs(3), async {
        // Signal zero only checks that the process still exists.
        while unsafe { libc::kill(pid, 0) } == 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await?;
    Ok(())
}

#[cfg(unix)]
#[test]
fn detached_launch_feedback_precedes_approval() {
    for cmd in [
        "nohup ./serve >log 2>&1 &",
        "./serve &\necho $!; sleep 3; tail log",
    ] {
        let err = call("run", json!({"command":cmd})).preflight().unwrap_err();
        assert!(err.to_string().contains("start_process"));
    }
    for cmd in [
        "./serve &\npid=$!\ncurl localhost:9000\nkill $pid",
        "sleep 2 &\nwait",
        "echo hello &&\necho world",
        "printf 'a&b'",
        "cat <<'END'\nHi &\nEND",
    ] {
        assert!(call("run", json!({"command":cmd})).preflight().is_ok());
    }
    assert!(call("write_file", json!({"path":"/tmp/invalid"}))
        .preflight()
        .is_err());
}

#[tokio::test]
async fn search_one_file() -> Result<()> {
    let p = Project::new();
    std::fs::write(p.0.join("main.rs"), "// header\nfn main() {}\n")?;
    let result = p
        .run("search", json!({"path":"main.rs","query":"fn main"}))
        .await?;
    assert_eq!(result.output, "main.rs:2: fn main() {}\n");
    Ok(())
}

#[test]
fn open_latest_page_then_recover_every_earlier_event_once() -> Result<()> {
    let db = Store::open(Path::new(":memory:"))?;
    for id in ["one", "two"] {
        db.save(&Session {
            id: id.into(),
            workspace: "/test".into(),
            cwd: ".".into(),
            executor: "local".into(),
            title: String::new(),
            system: String::new(),
            mode: Mode::Smart,
            thinking: false,
            updated: now(),
        })?;
    }
    assert_eq!(db.events_before("one", 0)?, (vec![], false, None));
    let mut count = 0;
    for i in 0..100 {
        db.event("two", "user", json!({"content":"unrelated"}))?;
        for kind in ["user", "context", "assistant"] {
            db.event("one", kind, json!({"seq":count,"turn":i}))?;
            count += 1;
        }
    }
    let (page, older, _) = db.events_before("one", 0)?;
    assert!(older);
    assert_eq!(page.first().unwrap()["kind"], "user");
    let last = page.last().unwrap();
    assert_eq!(last["data"]["seq"], count - 1);
    let after = last["id"].as_i64().unwrap();
    // One turn spans multiple pages, with no newer context.
    for i in 0..80 {
        for kind in ["call", "decision", "tool"] {
            db.event("one", kind, json!({"seq":count,"id":i}))?;
            count += 1;
        }
    }
    assert_eq!(db.events("one", after)?.len(), store::EVENT_PAGE);
    let mut before = 0;
    loop {
        let (page, older, fallback) = db.events_before("one", before)?;
        assert!(!page.is_empty() && page.len() <= store::EVENT_PAGE);
        assert!(matches!(page[0]["kind"].as_str(), Some("user" | "call")));
        if before == 0 {
            assert_eq!(fallback.unwrap()["turn"], 99);
        }
        for event in page.iter().rev() {
            count -= 1;
            assert_eq!(event["data"]["seq"], count);
        }
        if !older {
            break;
        }
        before = page[0]["id"].as_i64().unwrap();
    }
    assert_eq!(count, 0);
    Ok(())
}
