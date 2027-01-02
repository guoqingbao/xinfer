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
fn local_parent_paths_use_session_scoped_grants() -> Result<()> {
    let p = Project::new();
    let mut s: Session = serde_json::from_value(json!({
        "id":uuid(), "title":"test", "workspace":p.0, "cwd":"project",
        "mode":"smart", "executor":"local", "thinking":false, "updated":now()
    }))?;
    let write = |path: &str| call("write_file", json!({"path":path,"content":"text"}));
    let local = write("sub/../local.txt").normalize_local(&s);
    assert_eq!(local.arg("path")?, "local.txt");
    assert!(local.plan(&s)?.is_none());
    let grants = HashSet::from(["local.txt".to_string()]);
    assert!(!local.needs_approval(&Mode::Smart, &grants));
    assert!(local.needs_approval(&Mode::Ask, &grants));

    let run = call("run", json!({"workdir":"sub/..","command":"pwd"})).normalize_local(&s);
    assert_eq!(run.arg("workdir")?, ".");
    assert!(run.plan(&s)?.is_none());
    let sibling = write("../project-other/local.txt").normalize_local(&s);
    assert!(sibling.plan(&s)?.unwrap().needs_approval(&s.mode));
    assert!(write(".git/../local.txt")
        .normalize_local(&s)
        .plan(&s)
        .is_err());

    s.mode = Mode::Read;
    assert!(write("sub/../local.txt")
        .normalize_local(&s)
        .plan(&s)
        .is_err());
    s.mode = Mode::Smart;
    s.executor = "paired".into();
    assert!(write("sub/../local.txt")
        .normalize_local(&s)
        .plan(&s)
        .is_err());
    Ok(())
}

#[tokio::test]
async fn sibling_project_tools_follow_local_session_permissions() -> Result<()> {
    let p = Project::new();
    let gate = workspaces::Gates::default();
    let root = p.0.join("xinfer");
    std::fs::create_dir(&root)?;
    let mut s: Session = serde_json::from_value(json!({
        "id":uuid(), "title":"test", "workspace":root, "cwd":root,
        "mode":"full", "executor":"local", "thinking":false, "updated":now()
    }))?;
    let path = p.0.join("candle-vllm/src/openai/models/qwen4.rs");
    let write = call("write_file", json!({"path": path, "content":"before\n"}));
    let target = write.plan(&s)?.unwrap();
    assert!(!target.needs_approval(&s.mode));
    target.execute(&gate, &s, false).await?;
    let edit = call(
        "edit_file",
        json!({
            "path":"../candle-vllm/src/openai/models/qwen4.rs","old":"before","new":"after"
        }),
    );
    let target = edit.plan(&s)?.unwrap();
    assert_eq!(target.path, path);
    // An explicit edit outside the session must wait for the workspace
    // it targets, even though the source session has a different root.
    let busy = gate.lock(&p.0.join("candle-vllm")).await;
    assert!(
        tokio::time::timeout(Duration::from_millis(50), target.execute(&gate, &s, false))
            .await
            .is_err()
    );
    assert_eq!(std::fs::read_to_string(&path)?, "before\n");
    drop(busy);
    let out = edit.plan(&s)?.unwrap().execute(&gate, &s, false).await?;
    assert!(out.diff.contains("+after"));
    assert_eq!(std::fs::read_to_string(&path)?, "after\n");
    for (name, args) in [
        ("glob", json!({"path":"../candle-vllm","pattern":"**/*.rs"})),
        ("search", json!({"path":"../candle-vllm","query":"after"})),
    ] {
        let tool = call(name, args);
        let result = tool.plan(&s)?.unwrap().execute(&gate, &s, false).await?;
        assert!(
            result.output.contains(path.to_str().unwrap()),
            "{}",
            result.output
        );
    }
    #[cfg(unix)]
    {
        let shell = call(
            "run",
            json!({"workdir":"../candle-vllm","command":"cat src/openai/models/qwen4.rs"}),
        );
        let out = shell.plan(&s)?.unwrap().execute(&gate, &s, false).await?;
        assert_eq!(out.output.trim(), "after");
    }
    let read = call("read_file", json!({"path":path}));
    for mode in [Mode::Smart, Mode::Ask] {
        s.mode = mode;
        for tool in [&read, &write] {
            let target = tool.plan(&s)?.unwrap();
            assert!(target.needs_approval(&s.mode));
            assert!(target.execute(&gate, &s, false).await.is_err());
        }
        assert_eq!(std::fs::read_to_string(&path)?, "after\n");
        write.plan(&s)?.unwrap().execute(&gate, &s, true).await?;
        assert_eq!(std::fs::read_to_string(&path)?, "before\n");
        assert!(write.plan(&s)?.unwrap().needs_approval(&s.mode));
        edit.plan(&s)?.unwrap().execute(&gate, &s, true).await?;
    }
    s.mode = Mode::Read;
    assert!(edit.plan(&s).is_err());
    assert!(read.plan(&s)?.is_none());
    assert!(executor::execute(&root, ".", read.clone(), false, false)
        .await
        .is_err());
    s.mode = Mode::Full;
    s.executor = "paired".into();
    assert!(edit.plan(&s).is_err());
    assert!(executor::execute(&root, ".", write, true, false)
        .await
        .is_err());
    assert_eq!(std::fs::read_to_string(&path)?, "after\n");
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn approved_external_write_rejects_redirected_parent() -> Result<()> {
    let p = Project::new();
    let s: Session = serde_json::from_value(json!({
        "id":uuid(),"title":"test","workspace":p.0,"cwd":p.0.join("work"),
        "mode":"ask","executor":"local","thinking":false,"updated":now()
    }))?;
    std::fs::create_dir(&s.cwd)?;
    let write = call(
        "write_file",
        json!({"path":"../sibling/file","content":"hello"}),
    );
    let target = write.plan(&s)?.unwrap();
    std::os::unix::fs::symlink(&s.cwd, p.0.join("sibling"))?;
    assert!(target
        .execute(&workspaces::Gates::default(), &s, true)
        .await
        .is_err());
    assert!(!p.0.join("work/file").exists());
    assert!(
        call("write_file", json!({"path":"../.git/config","content":"x"}))
            .plan(&s)
            .is_err()
    );
    Ok(())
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
#[cfg(unix)]
#[tokio::test]
async fn shell_revisions_preserve_each_file_at_the_time_of_the_call() -> Result<()> {
    let p = Project::new();
    let gate = workspaces::Gates::default();
    let run = |command: &str| {
        executor::execute_local(
            &gate,
            &p.0,
            ".",
            call("run", json!({"command":command})),
            true,
        )
    };
    let setup = run("git init -q && echo gone > old && echo base > changed && git add old changed && echo dirty > changed && echo unrelated > existing && echo temporary > scratch").await?;
    assert!(!setup.error, "{}", setup.output);
    let result =
        run("rm old scratch && echo fresh > 'new file' && echo updated > changed && exit 1")
            .await?;
    assert!(result.error);
    let files = json!(result.revisions);
    assert_eq!(files.as_array().unwrap().len(), 4, "{files}");
    for (i, path, kind, line) in [
        (0, "changed", "modified", "-dirty"),
        (1, "new file", "added", "+fresh"),
        (2, "old", "deleted", "-gone"),
        (3, "scratch", "deleted", "-temporary"),
    ] {
        assert_eq!(files[i]["path"], path);
        assert_eq!(files[i]["kind"], kind);
        assert!(files[i]["diff"].as_str().unwrap().contains(line));
    }
    assert!(run("git add -A").await?.revisions.is_empty());
    assert!(run("cat existing").await?.revisions.is_empty());
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn revisions_outside_git_include_empty_and_binary_files() -> Result<()> {
    let p = Project::new();
    let created = p
        .run("write_file", json!({"path":"empty", "content":""}))
        .await?;
    assert!(created.diff.starts_with("--- /dev/null"));
    let result = executor::execute(
        &p.0,
        ".",
        call(
            "run",
            json!({"command":r"rm empty && printf '\000' > binary"}),
        ),
        true,
        true,
    )
    .await?;
    let files = json!(result.revisions);
    assert_eq!(
        files,
        json!([
            {"path":"binary","kind":"added","diff":""},
            {"path":"empty","kind":"deleted","diff":""}
        ])
    );
    Ok(())
}

#[tokio::test]
async fn workspace_locks_exclude_nested_roots_and_release_cancelled_waiters() -> Result<()> {
    use tokio::time::timeout;
    let project = Project::new();
    let gates = workspaces::Gates::default();
    let child = project.0.join("src");
    let sibling = project.0.join("src-other");
    let short = Duration::from_millis(50);
    let guard = gates.lock(&child).await;
    assert!(timeout(short, gates.lock(&project.0)).await.is_err());
    assert!(timeout(short, gates.lock(&child)).await.is_err());
    let other = timeout(Duration::from_secs(1), gates.lock(&sibling)).await?;
    drop((guard, other));
    let parent = timeout(Duration::from_secs(1), gates.lock(&project.0)).await?;
    assert!(timeout(short, gates.lock(&child)).await.is_err());
    drop(parent);
    timeout(Duration::from_secs(1), gates.lock(&child)).await?;
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn workspace_reads_stay_responsive_during_a_shell_command() -> Result<()> {
    use tokio::time::{sleep, timeout};
    let p = Project::new();
    let gate = workspaces::Gates::default();
    let run = |call| executor::execute_local(&gate, &p.0, ".", call, true);
    let git = |args| run(call("git", args));
    let setup = run(call("run", json!({"command":
        "git init -q && echo original > tracked && git add tracked && git -c user.name=Tests -c user.email=test@example.invalid commit -qm base"
    }))).await?;
    assert!(!setup.error, "{}", setup.output);
    let shell = run(call(
        "run",
        json!({"command":
            "echo staged > tracked && git add tracked && echo edited > tracked && echo created > new-file && sleep 30"
        }),
    ));
    tokio::pin!(shell);
    let review = async {
        while !p.0.join("new-file").exists() {
            sleep(Duration::from_millis(10)).await;
        }
        // A shell in a different workspace must complete while the first
        // command is still asleep, even though both calls use the same server.
        let other = Project::new();
        let shell = executor::execute_local(
            &gate,
            &other.0,
            ".",
            call(
                "run",
                json!({"command":"echo independent > result && grep independent result"}),
            ),
            true,
        )
        .await?;
        assert!(!shell.error, "{}", shell.output);
        assert!(shell.output.contains("independent"));
        assert_eq!(
            std::fs::read_to_string(other.0.join("result"))?,
            "independent\n"
        );
        for (name, args, expected) in [
            ("read_file", json!({"path":"tracked"}), "edited"),
            ("read_file", json!({"path":"."}), "new-file"),
            ("list_files", json!({}), "new-file"),
            ("glob", json!({"pattern":"new-*"}), "new-file"),
            ("search", json!({"query":"created"}), "new-file"),
        ] {
            let read = executor::execute_local(&gate, &p.0, ".", call(name, args), false).await?;
            assert!(read.output.contains(expected), "{name}: {}", read.output);
        }
        let status = git(json!({"action":"status"})).await?;
        assert_eq!(status.repo["files"].as_array().unwrap().len(), 2);
        for (path, staged, expected) in [
            ("tracked", true, "+staged"),
            ("tracked", false, "+edited"),
            ("new-file", false, "+created"),
        ] {
            let diff = git(json!({"action":"diff","path":path,"staged":staged})).await?;
            assert!(diff.diff.contains(expected), "{}", diff.diff);
        }
        assert!(git(json!({"action":"log"})).await?.output.contains("base"));
        for mutation in [
            call("git", json!({"action":"stage","path":"new-file"})),
            call("write_file", json!({"path":"tracked","content":"other"})),
            call("run", json!({"command":"echo other > tracked"})),
        ] {
            assert!(timeout(Duration::from_millis(50), run(mutation))
                .await
                .is_err());
        }
        Ok::<_, anyhow::Error>(())
    };
    tokio::select! {
        result = &mut shell => panic!("shell finished before inspection: {result:?}"),
        result = timeout(Duration::from_secs(5), review) => result??,
    }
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
        lora: None,
        compact_percent: default_compact_percent(),
        max_continuous_tool_calls: default_max_continuous_tool_calls(),
        web: false,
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
    let revisions = json!([{"path":"gone","kind":"deleted","diff":"-removed"}]);
    db.event(
        "1",
        "tool",
        json!({"id":"b","output":"second","revisions":revisions}),
    )?;
    let page = db.events_before("1", 0)?.0;
    assert_eq!(page.last().unwrap()["data"]["revisions"], revisions);
    let history = db.history("1")?;
    assert_eq!(history.last().unwrap()["content"], "second");
    assert!(!json!(history).to_string().contains("removed"));
    Ok(())
}

#[test]
fn muse_history_shows_commentary_and_replays_structured_calls_once() -> Result<()> {
    let db = Store::open(Path::new(":memory:"))?;
    db.save(&serde_json::from_value(json!({
        "id":"one","title":"","workspace":"/test","cwd":".","executor":"local",
        "mode":"read","thinking":false,"updated":0
    }))?)?;
    let xml =
        r#"<atem:function_calls><atem:invoke name="search"></atem:invoke></atem:function_calls>"#;
    db.event("one", "user", json!({"role":"user","content":xml}))?;
    for (i, suffix) in [
        xml,
        "<\u{200c}>\n<atem:parameter name=\"search\">\n</atem:invoke>\n<atem",
    ]
    .iter()
    .enumerate()
    {
        let id = i.to_string();
        let calls = json!([{"id":id,"function":{"name":"search","arguments":"{}"}}]);
        db.event(
            "one",
            "assistant",
            json!({"role":"assistant","content":format!("Searching.{suffix}"),"tool_calls":calls}),
        )?;
        db.event("one", "tool", json!({"id":id,"output":"found"}))?;
        let history = db.history("one")?;
        assert_eq!(history[0]["content"], xml);
        let message = &history[history.len() - 2];
        assert_eq!(message["content"], "Searching.");
        assert_eq!(message["tool_calls"], calls);
        let page = db.events_before("one", 0)?.0;
        assert_eq!(page[page.len() - 2]["data"], *message);
    }
    db.event(
        "one",
        "assistant",
        json!({"role":"assistant","content":xml}),
    )?;
    assert_eq!(db.history("one")?.last().unwrap()["content"], xml);
    Ok(())
}

#[test]
fn compacted_history_replays_only_the_latest_checkpoint() -> Result<()> {
    let db = Store::open(Path::new(":memory:"))?;
    let session: Session = serde_json::from_value(json!({
        "id":"one","title":"legacy","workspace":"/test","cwd":".","executor":"local",
        "system":"","mode":"read","thinking":false,"updated":0
    }))?;
    assert_eq!(session.compact_percent, 80);
    assert!(session.lora.is_none());
    assert!(compact_percent(49).is_err() && compact_percent(96).is_err());
    assert_eq!((compact_percent(50)?, compact_percent(95)?), (50, 95));
    db.save(&session)?;
    let answer = json!({"role":"assistant","content":"finished"});
    db.event(
        "one",
        "user",
        json!({"role":"user","content":"original prompt"}),
    )?;
    for summary in ["first summary", "second summary"] {
        let current = vec![
            json!({"role":"user","content":summary}),
            json!({"role":"user","content":"latest"}),
        ];
        db.event(
            "one",
            "compaction",
            json!({"before":5000,"after":850,"messages":current}),
        )?;
        assert_eq!(db.history("one")?, current);
        db.event("one", "assistant", answer.clone())?;
    }
    db.event("one", "user", json!({"role":"user","content":"follow-up"}))?;
    let history = db.history("one")?;
    assert_eq!(history.len(), 4);
    assert_eq!(history[0]["content"], "second summary");
    assert_eq!(history[2], answer);
    assert_eq!(history[3]["content"], "follow-up");
    let events = db.events("one", 0)?;
    assert_eq!(events.len(), 6);
    assert_eq!(events[0]["data"]["content"], "original prompt");
    assert_eq!(events[1]["data"], json!({"before":5000,"after":850}));
    assert_eq!(db.events_before("one", 0)?.0, events);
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
            assert!(!info.contains("Continue"));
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
        lora: None,
        compact_percent: default_compact_percent(),
        max_continuous_tool_calls: default_max_continuous_tool_calls(),
        web: false,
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
    let project = Project::new();
    let mut s = Session {
        id: uuid(),
        title: "".into(),
        workspace: project.0.clone(),
        cwd: ".".into(),
        executor: "local".into(),
        system: "".into(),
        mode: Mode::Smart,
        thinking: false,
        lora: None,
        compact_percent: default_compact_percent(),
        max_continuous_tool_calls: default_max_continuous_tool_calls(),
        web: false,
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
    let sibling = call(
        "edit_file",
        json!({"path":"../sibling/lib.rs","old":"A","new":"B"}),
    );
    let pending = sibling.plan(&s)?.unwrap();
    assert!(pending.needs_approval(&s.mode));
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
    assert!(!pending.needs_approval(&s.mode));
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
    assert!(result.output.starts_with("main.rs:2: fn main() {}\n"));
    assert!(result.output.contains("path=\"main.rs\", start_line=2"));
    assert!(!result.output.contains("call read_file"));
    Ok(())
}

#[tokio::test]
async fn range_metadata_does_not_request_another_read() -> Result<()> {
    let p = Project::new();
    std::fs::write(p.0.join("long.rs"), "// code\n".repeat(750))?;
    let page = p
        .run(
            "read_file",
            json!({"path":"long.rs","start_line":501,"limit":100}),
        )
        .await?;
    assert!(page
        .output
        .ends_with("600: // code\n[Lines 501-600 of 750]"));
    assert!(!page.output.contains("601"));
    assert_eq!(page.next_line, Some(601));
    let next = p
        .run(
            "read_file",
            json!({"path":"long.rs","start_line":601,"limit":1}),
        )
        .await?;
    assert!(next.output.starts_with("601: // code\n"));
    Ok(())
}

#[tokio::test]
async fn numbered_pages_and_guarded_edits_preserve_source() -> Result<()> {
    let p = Project::new();
    let path = p.0.join("example");
    let input = "文件\r\n  abc\r\n  abc\r\n\r\nend";
    std::fs::write(&path, input)?;
    let page = p
        .run(
            "read_file",
            json!({"path":"example","start_line":2,"limit":2}),
        )
        .await?;
    assert_eq!(page.output, "2:   abc\r\n3:   abc\r\n[Lines 2-3 of 5]");
    assert_eq!(page.next_line, Some(4));
    assert_eq!(page.next_offset, None);
    let page = p
        .run("read_file", json!({"path":"example","start_line":4}))
        .await?;
    assert!(page.output.starts_with("4: \r\n5: end\n[End of file."));
    assert!(p
        .run("read_file", json!({"path":"example","start_line":6}))
        .await
        .is_err());
    assert!(p
        .run(
            "read_file",
            json!({"path":"example","start_line":1,"offset":0})
        )
        .await
        .is_err());
    for args in [
        json!({"path":"example","old":"abc","new":"xyz"}),
        json!({"path":"example","old":"abc","new":"xyz","start_line":1}),
        json!({"path":"example","old":"2:   abc","new":"xyz","start_line":2}),
    ] {
        assert!(p.run("edit_file", args).await.is_err());
    }
    assert_eq!(std::fs::read_to_string(&path)?, input);
    p.run(
        "edit_file",
        json!({"path":"example","start_line":3,"old":"  abc\n","new":"  xyz\n  more\n"}),
    )
    .await?;
    assert_eq!(
        std::fs::read_to_string(&path)?,
        "文件\r\n  abc\r\n  xyz\r\n  more\r\n\r\nend"
    );
    Ok(())
}

#[tokio::test]
async fn search_context_is_not_repeated_and_legacy_byte_offsets_resume() -> Result<()> {
    let p = Project::new();
    let head = "文件\r\n// preface\r\n";
    let target = "fn start() {\r\n    call();\r\n}\r\n";
    let text = format!("{head}{target}fn stop() {{}}\n");
    std::fs::write(p.0.join("src.rs"), &text)?;
    let matches = p
        .run(
            "search",
            json!({"path":"src.rs","query":"^fn (start|stop)","mode":"regex","context":2}),
        )
        .await?
        .output;
    assert!(matches.contains("src.rs:3: fn start() {"));
    assert_eq!(matches.matches("call();").count(), 1);
    assert!(matches.contains("src.rs:6: fn stop"));
    let first = p
        .run(
            "read_file",
            json!({"path":"src.rs","offset":head.len(),"limit":3}),
        )
        .await?;
    assert!(first.output.starts_with(target));
    assert_eq!(first.next_offset, Some(head.len() + target.len()));
    let next = p
        .run(
            "read_file",
            json!({"path":"src.rs","offset":first.next_offset}),
        )
        .await?;
    assert!(next.output.starts_with("fn stop"));
    assert_eq!(next.next_offset, None);
    let one = p.run("search", json!({"query":"fn ","limit":1})).await?;
    assert!(one.output.contains("truncated") && !one.output.contains("fn stop"));
    let literal = p.run("search", json!({"query":"^fn"})).await?;
    assert!(literal.output.starts_with("No matches"));
    // Both read schemas use this executor. The local tool allows 2,000 lines.
    let page = p
        .run("read_file", json!({"path":"src.rs","limit":2000}))
        .await?;
    assert!(page.output.contains("6: fn stop"));
    for args in [
        json!({"offset":1}),
        json!({"limit":0}),
        json!({"limit":2001}),
    ] {
        let mut args = args;
        args["path"] = json!("src.rs");
        assert!(p.run("read_file", args).await.is_err());
    }
    // A DeepSeek agent commonly asks for six lines around a match.
    let around = p
        .run(
            "search",
            json!({"path":"src.rs","query":"fn stop","context":6}),
        )
        .await?;
    assert!(around.output.contains("src.rs-1-"));
    for args in [
        json!({"query":"[","mode":"regex"}),
        json!({"query":"fn","limit":101}),
        json!({"query":"fn","context":13}),
    ] {
        assert!(p.run("search", args).await.is_err());
    }
    Ok(())
}

#[test]
fn session_prompt_usage_spans_compaction_and_excludes_the_visible_page() -> Result<()> {
    let db = Store::open(Path::new(":memory:"))?;
    for id in ["one", "two"] {
        let session: Session = serde_json::from_value(json!({
            "id":id,"title":"","workspace":"/test","cwd":".","executor":"local",
            "mode":"read","thinking":false,"updated":0
        }))?;
        db.save(&session)?;
    }
    let hit = json!({"usage":{"prompt_tokens":1000,"prompt_tokens_details":{"cached_tokens":900}}});
    db.event("one", "context", hit.clone())?;
    db.event("two", "context", hit.clone())?;
    db.event("one", "compaction", json!({"before":1000,"after":100}))?;
    db.event("one", "context", json!({"usage":{"prompt_tokens":100}}))?;
    db.event("one", "user", json!({"content":"next turn"}))?;
    db.event("one", "context", hit.clone())?;
    let events = db.events("one", 0)?;
    let cursor = events.last().unwrap()["id"].as_i64().unwrap();
    db.event("one", "context", hit)?;
    assert_eq!(
        db.prompt_usage_before("one", cursor)?,
        json!({"input":1100,"cached":900})
    );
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
            lora: None,
            compact_percent: default_compact_percent(),
            max_continuous_tool_calls: default_max_continuous_tool_calls(),
            web: false,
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

#[tokio::test]
async fn glob_scopes_paths_and_respects_workspace() -> Result<()> {
    let p = Project::new();
    for file in [
        "a.rs",
        "src/a.rs",
        "src/z/b.rs",
        "src/z/b.rsx",
        "src/z/bb.rs",
        "target/out.rs",
        "node_modules/skip.rs",
    ] {
        let f = p.0.join(file);
        std::fs::create_dir_all(f.parent().unwrap())?;
        std::fs::write(f, "")?;
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(p.0.join("src"), p.0.join("link"))?;
    let all = executor::execute(
        &p.0,
        ".",
        call("glob", json!({"pattern":"**/*.rs"})),
        false,
        false,
    )
    .await?;
    assert_eq!(all.output, "a.rs\nsrc/a.rs\nsrc/z/b.rs\nsrc/z/bb.rs");
    let scoped = p
        .run("glob", json!({"path":"src","pattern":"*/?.rs"}))
        .await?;
    assert_eq!(scoped.output, "src/z/b.rs");
    assert!(p
        .run("glob", json!({"pattern":"**","limit":1}))
        .await?
        .output
        .contains("truncated"));
    for args in [
        json!({"pattern":"../*"}),
        json!({"pattern":"**","path":"../"}),
        json!({"pattern":"/etc/*"}),
        json!({"pattern":"*","limit":101}),
    ] {
        assert!(p.run("glob", args).await.is_err());
    }
    Ok(())
}

#[test]
fn continuous_tool_call_limit_defaults_and_persists_per_session() -> Result<()> {
    let db = Store::open(Path::new(":memory:"))?;
    let mut data = json!({"id":"legacy", "title":"", "workspace":"/test", "cwd":".",
        "executor":"local", "mode":"read", "thinking":false, "updated":0});
    let mut session: Session = serde_json::from_value(data.clone())?;
    assert_eq!(session.max_continuous_tool_calls.get(), 100);
    assert_eq!(
        serde_json::from_value::<Create>(data.clone())?
            .max_continuous_tool_calls
            .get(),
        100
    );
    db.save(&session)?;
    data["max_continuous_tool_calls"] = json!(12);
    let update: Update = serde_json::from_value(data.clone())?;
    session.max_continuous_tool_calls = update.max_continuous_tool_calls.unwrap();
    session.id = "second".into();
    db.save(&session)?;
    assert_eq!(db.get("second")?.max_continuous_tool_calls.get(), 12);
    assert_eq!(db.get("legacy")?.max_continuous_tool_calls.get(), 100);
    for invalid in [json!(0), json!(-1), json!(1.5)] {
        data["max_continuous_tool_calls"] = invalid;
        assert!(serde_json::from_value::<Create>(data.clone()).is_err());
        assert!(serde_json::from_value::<Update>(data.clone()).is_err());
    }
    Ok(())
}

#[test]
fn web_tools_are_opt_in_per_session() -> Result<()> {
    let db = Store::open(Path::new(":memory:"))?;
    let mut session: Session = serde_json::from_value(json!({
        "id":"legacy", "title":"", "workspace":"/test", "cwd":".", "executor":"local", "mode":"read", "thinking":false, "updated":0
    }))?;
    assert!(!session.web);
    db.save(&session)?;
    session.id = "second".into();
    session.web = true;
    db.save(&session)?;
    assert!(db.get("second")?.web && !db.get("legacy")?.web);
    for local in [true, false] {
        for web in [true, false] {
            let tools = executor::tools(false, local, web);
            for name in ["web_search", "web_fetch"] {
                assert_eq!(tools.iter().any(|t| t["function"]["name"] == name), web);
            }
            assert!(!tools.iter().any(|t| t["function"]["name"] == "run"));
        }
    }
    Ok(())
}

#[tokio::test]
async fn loading_workspace_is_responsive_until_ready() -> Result<()> {
    use crate::utils::progress::{reset_loading, ProgressLike, ProgressReporter};
    reset_loading(40);
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", socket.local_addr()?);
    let ready = serve_workspace(socket)?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()?;
    let page = client.get(&url).send().await?;
    assert_eq!(page.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(page.headers()[header::RETRY_AFTER], "3");
    let html = page.text().await?;
    assert!(
        html.contains("loading the model")
            && html.contains("elapsed")
            && html.contains("<progress")
    );
    assert!(!html.contains("#token="));
    let progress = client.get(format!("{url}/api/runtime")).send().await?;
    assert_eq!(progress.status(), StatusCode::SERVICE_UNAVAILABLE);
    let counts: Value = progress.json().await?;
    assert_eq!(counts.as_object().unwrap().len(), 2);
    assert!(counts["loaded"].is_u64() && counts["total"].is_u64());
    let mut reporter = ProgressReporter::new(0);
    let gib = 1usize << 30;
    let load = |copied| crate::utils::progress::EngramLoad {
        copied,
        total: 8 * gib,
        full: true,
    };
    reporter.set_engram_progress(load(2 * gib));
    let page = client.get(&url).send().await?.text().await?;
    assert!(page.contains("Loading Engram into RAM · 2.0 / 8.0 GiB (25.0%)"));
    assert!(page.contains(r#"value="2147483648" max="8589934592""#));
    reporter.set_engram_progress(load(5 * gib));
    let progress = client.get(format!("{url}/api/runtime")).send().await?;
    assert_eq!(progress.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        progress.json::<Value>().await?,
        json!({"loaded":40, "total":40, "engram":{"loaded":5 * gib, "total":8 * gib}})
    );
    reporter.set_engram_progress(load(8 * gib));
    assert!(client
        .get(&url)
        .send()
        .await?
        .text()
        .await?
        .contains("Starting the inference API"));
    reset_loading(0);
    assert!(crate::utils::progress::engram_bytes().is_none());

    let closing = CancellationToken::new();
    let shutdown = closing.clone();
    let app = Router::new().route("/", get(|| async { "ready" })).route(
        "/stop",
        post(move || async move {
            shutdown.cancel();
            "accepted"
        }),
    );
    ready.send((app, closing)).unwrap();
    for _ in 0..20 {
        if client.get(&url).send().await?.text().await? == "ready" {
            let response = client.post(format!("{url}/stop")).send().await?;
            assert_eq!(response.text().await?, "accepted");
            for _ in 0..20 {
                if tokio::net::TcpStream::connect(url.trim_start_matches("http://"))
                    .await
                    .is_err()
                {
                    return Ok(());
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            anyhow::bail!("workspace listener stayed open after shutdown");
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    anyhow::bail!("workspace did not start")
}

#[test]
fn polling_uses_last_snapshot_during_engine_write() {
    let engine = RwLock::new(5);
    let last = Mutex::new(0);
    assert_eq!(poll_snapshot(&engine, &last, |v| *v), 5);
    let mut writer = engine.write();
    *writer = 7;
    assert_eq!(poll_snapshot(&engine, &last, |v| *v), 5);
    drop(writer);
    assert_eq!(poll_snapshot(&engine, &last, |v| *v), 7);
}
