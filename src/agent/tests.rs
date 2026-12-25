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
    let t = token();
    assert!(!authorized(&h, &t));
    h.insert(
        header::AUTHORIZATION,
        format!("Bearer {t}").parse().unwrap(),
    );
    assert!(authorized(&h, &t));
    assert!(!authorized(&h, &token()));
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
