//! The native and Python --agent launchers supervise a disposable worker.
//! Embedded engines have no control socket and never exit on a UI request.
use super::*;
#[cfg(any(unix, test))]
use crate::utils::config::KvCacheDtype;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Default, Serialize, Deserialize)]
struct Offload {
    cache: Option<String>,
    dense: Option<String>,
}

#[cfg(unix)]
impl Offload {
    fn env(&self) -> Vec<(String, Option<String>)> {
        let mut vars = vec![(catalog::offload::ENV.to_owned(), self.cache.clone())];
        if cfg!(feature = "cuda") {
            vars.push((
                crate::utils::env::CUDA_FFN_CACHE_ENV.to_owned(),
                self.dense.clone(),
            ));
        }
        vars
    }
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    Stop,
    Restart,
    SetEngram {
        mib: i64,
    },
    SetFp8 {
        enabled: bool,
    },
    SetQ8_0 {
        enabled: bool,
    },
    EnableDraft {
        path: PathBuf,
    },
    Switch {
        path: PathBuf,
        devices: Vec<usize>,
        draft: Option<PathBuf>,
        engram: Option<PathBuf>,
        ngram: Option<PathBuf>,
        #[serde(default)]
        offload: Offload,
    },
}

impl Action {
    fn interrupts_inference(&self) -> bool {
        matches!(
            self,
            Self::Stop | Self::Restart | Self::Switch { .. } | Self::EnableDraft { .. }
        )
    }
}

#[cfg(unix)]
mod unix {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Read, Write},
        os::unix::{
            io::{AsRawFd, FromRawFd},
            net::UnixStream,
            process::CommandExt,
        },
        process::Command,
        sync::OnceLock,
    };
    const CHANNEL: &str = "XINFER_AGENT_CONTROL_FD";
    pub(super) static CHILD: OnceLock<(Mutex<UnixStream>, String, bool, u8)> = OnceLock::new();

    // Keep the fixed-size handoff so a running supervisor can reload an
    // upgraded server without invalidating its existing 64-character login.
    const SECRET_SIZE: usize = 64;
    // An older supervisor can start an upgraded worker. Only offer actions
    // advertised in the flags byte of the handoff.
    pub(super) const DRAFT_ACTIONS: u8 = 2;
    pub(super) const CACHE_ACTIONS: u8 = 4;
    pub(super) const FP8_ACTIONS: u8 = 8;
    const GGUF_SELECTION: u8 = 16;
    pub(super) const ENGRAM_ACTIONS: u8 = 32;
    pub(super) const OFFLOAD_ACTIONS: u8 = 64;
    const ACTIONS: u8 = OFFLOAD_ACTIONS
        | ENGRAM_ACTIONS
        | DRAFT_ACTIONS
        | CACHE_ACTIONS
        | FP8_ACTIONS
        | GGUF_SELECTION;

    // The supervisor already owns the full argv. Only send choices resolved
    // by the worker, on its private socket, after startup has succeeded.
    #[derive(Serialize, Deserialize, Default)]
    pub(crate) struct GgufSelection {
        pub file: Option<String>,
        pub engram: Option<PathBuf>,
        pub draft: Option<PathBuf>,
        pub vision: Option<PathBuf>,
        #[serde(default)]
        pub ngram_cache_mib: Option<i64>,
    }
    static SELECTION: Mutex<Option<GgufSelection>> = Mutex::new(None);

    pub(crate) fn remember_ngram(mib: i64) {
        if CHILD
            .get()
            .is_some_and(|child| child.3 & ENGRAM_ACTIONS != 0)
        {
            SELECTION
                .lock()
                .get_or_insert_with(Default::default)
                .ngram_cache_mib = Some(mib);
        }
    }

    impl GgufSelection {
        pub(crate) fn remember(self) {
            if CHILD
                .get()
                .is_some_and(|child| child.3 & GGUF_SELECTION != 0)
            {
                *SELECTION.lock() = Some(self);
            }
        }

        fn replay(&self, args: &[String]) -> Vec<String> {
            match self.ngram_cache_mib {
                // An original safetensors checkpoint has no GGUF selections.
                Some(mib) if self.engram.is_none() => with_engram(args, mib),
                Some(mib) => with_engram(&self.replay_files(args), mib),
                None => self.replay_files(args),
            }
        }

        fn replay_files(&self, args: &[String]) -> Vec<String> {
            let mut next = Vec::new();
            if let Some(file) = &self.file {
                next.push(format!("--f={file}"));
            }
            if let Some(path) = &self.engram {
                next.push(format!("--ngram={}", path.display()));
            }
            if let Some(path) = &self.draft {
                next.push(format!("--draft-model={}", path.display()));
            }
            // An explicit skip also suppresses automatic projector selection.
            next.push(format!(
                "--mmproj={}",
                self.vision
                    .as_deref()
                    .unwrap_or(Path::new("none"))
                    .display()
            ));
            let mut iter = args.iter();
            while let Some(arg) = iter.next() {
                if arg == "--" {
                    next.push(arg.clone());
                    next.extend(iter.cloned());
                    break;
                }
                let replace = match arg.split('=').next().unwrap_or_default() {
                    "--f" => self.file.is_some(),
                    "--ngram" => self.engram.is_some(),
                    "--draft-model" => self.draft.is_some(),
                    "--mmproj" => true,
                    "--refresh-gguf" => continue,
                    _ => false,
                };
                if replace {
                    if !arg.contains('=') {
                        iter.next();
                    }
                } else {
                    next.push(arg.clone());
                }
            }
            next
        }
    }

    pub(super) fn send_ready() -> Result<()> {
        if let Some(selection) = SELECTION.lock().as_ref() {
            send(&format!("ready {}", serde_json::to_string(selection)?))
        } else {
            send("ready")
        }
    }

    fn send_login(mut writer: impl Write, secret: &str, restored: bool) -> Result<()> {
        let mut frame = [0; 1 + SECRET_SIZE];
        frame[0] = u8::from(restored) | ACTIONS;
        frame[1..][..secret.len()].copy_from_slice(secret.as_bytes());
        writer.write_all(&frame)?;
        Ok(())
    }

    fn read_login(mut reader: impl Read) -> Result<(String, bool, u8)> {
        let mut frame = [0; 1 + SECRET_SIZE];
        reader.read_exact(&mut frame)?;
        let secret = std::str::from_utf8(&frame[1..])?.trim_end_matches('\0');
        ensure!(!secret.is_empty(), "Missing workspace login");
        Ok((secret.to_owned(), frame[0] & 1 != 0, frame[0] & ACTIONS))
    }

    #[test]
    fn login_survives_restart_and_supervisor_upgrade() -> Result<()> {
        let key = login_token();
        let mut frame = Vec::new();
        send_login(&mut frame, &key, true)?;
        assert_eq!(read_login(frame.as_slice())?, (key.clone(), true, ACTIONS));
        frame[0] = DRAFT_ACTIONS | CACHE_ACTIONS;
        assert_eq!(read_login(frame.as_slice())?.2 & FP8_ACTIONS, 0);
        frame[0] = DRAFT_ACTIONS;
        assert_eq!(read_login(frame.as_slice())?, (key, false, DRAFT_ACTIONS));
        let legacy = "a".repeat(64);
        let frame = format!("\0{legacy}");
        assert_eq!(read_login(frame.as_bytes())?, (legacy, false, 0));
        assert!(read_login(&[0; 65][..]).is_err());
        Ok(())
    }

    fn attach(socket: UnixStream) -> Result<()> {
        socket.peer_addr()?;
        let (secret, restored, actions) = read_login(&socket)?;
        if let Some(key) = desktop_key(&socket)? {
            ensure!(
                crate::server::DESKTOP_API_KEY.set(key).is_ok(),
                "Duplicate API key"
            );
        }
        ensure!(
            CHILD
                .set((Mutex::new(socket), secret, restored, actions))
                .is_ok(),
            "Duplicate controller"
        );
        Ok(())
    }

    // Only a desktop LAN launch appends a separate key to the private
    // handoff. Keep it out of argv, inherited environments and Agent tools.
    fn desktop_key(mut input: impl Read) -> Result<Option<String>> {
        if crate::server::desktop_chat_dir().is_none()
            || std::env::var_os("XINFER_DESKTOP_LAN").is_none()
        {
            return Ok(None);
        }
        let mut key = [0; 64];
        input.read_exact(&mut key)?;
        ensure!(
            key.iter().all(u8::is_ascii_hexdigit),
            "Invalid desktop LAN key"
        );
        Ok(Some(String::from_utf8(key.to_vec())?))
    }

    #[cfg_attr(feature = "python", pyo3::pyclass(name = "_AgentSupervisor"))]
    pub(crate) struct Supervisor {
        args: Vec<String>,
        offload: Offload,
        previous: Option<(Vec<String>, Offload)>,
        secret: String,
        restored: bool,
    }

    impl Supervisor {
        fn new(args: Vec<String>) -> Self {
            Self {
                args,
                offload: Offload {
                    cache: std::env::var(catalog::offload::ENV).ok(),
                    dense: std::env::var(crate::utils::env::CUDA_FFN_CACHE_ENV).ok(),
                },
                previous: None,
                secret: login_token(),
                restored: false,
            }
        }

        // Both launchers wait for the worker to exit before reading its decision.
        fn advance(&mut self, parent: UnixStream) -> Result<bool> {
            let mut lines = BufReader::new(parent).lines();
            self.restored = false;
            let ready = lines.next().and_then(|line| line.ok());
            if let Some(json) = ready
                .as_deref()
                .and_then(|line| line.strip_prefix("ready "))
            {
                let selection: GgufSelection = serde_json::from_str(json)?;
                self.args = selection.replay(&self.args);
            } else if ready.as_deref() != Some("ready") {
                let Some(old) = self.previous.take() else {
                    return Ok(false);
                };
                eprintln!("Model failed to start. Restoring the previous xInfer launch.");
                (self.args, self.offload) = old;
                self.restored = true;
                return Ok(true);
            }
            self.previous = None;
            let Some(Ok(line)) = lines.next() else {
                return Ok(false);
            };
            let mut offload = self.offload.clone();
            let next = match serde_json::from_str(&line)? {
                Action::Stop => return Ok(false),
                Action::Restart => return Ok(true),
                Action::SetEngram { mib } => with_engram(&self.args, mib),
                Action::SetQ8_0 { enabled } => with_cache(&self.args, KvCacheDtype::Q8_0, enabled),
                Action::SetFp8 { enabled } => with_cache(&self.args, KvCacheDtype::Fp8, enabled),
                Action::EnableDraft { path } => with_draft(&self.args, &path)?,
                Action::Switch {
                    path,
                    devices,
                    draft,
                    engram,
                    ngram,
                    offload: budget,
                } => {
                    offload = budget;
                    let mut next = switched_args(&self.args, &path, &devices)?;
                    if let Some(table) = ngram {
                        next.insert(0, format!("--ngram={}", table.display()));
                    } else if let Some(engram) = engram {
                        next = with_engram(
                            &next,
                            crate::models::deepseek4::host_cache::suggested_mib() as i64,
                        );
                        next.insert(0, format!("--ngram={}", engram.display()));
                        next.insert(0, "--mmproj=none".into());
                    }
                    if let Some(draft) = draft {
                        next = with_draft(&next, &draft)?;
                    }
                    next
                }
            };
            self.previous = Some((
                std::mem::replace(&mut self.args, next),
                std::mem::replace(&mut self.offload, offload),
            ));
            Ok(true)
        }
    }

    #[test]
    fn restart_replays_gguf_choices_and_keeps_launch_settings() -> Result<()> {
        use clap::Parser;
        let args = [
            "--agent",
            "--m",
            "org/repo",
            "--f=IQ1_S",
            "--ngram",
            "shared.gguf",
            "--refresh-gguf",
            "--mmproj=old.gguf",
            "--draft-model",
            "draft.gguf",
            "--num-speculative-tokens=5",
            "--ngram-cache-mib",
            "4096",
            "--max-model-len=8192",
        ];
        let mut supervisor = Supervisor::new(args.map(String::from).to_vec());
        let selection = GgufSelection {
            ngram_cache_mib: None,
            file: Some("IQ1_S/model-00001-of-00005.gguf".into()),
            engram: Some("/cache/engram.gguf".into()),
            draft: Some("/cache/dspark.gguf".into()),
            vision: Some("/cache/mmproj-Q8_0.gguf".into()),
        };
        let (parent, mut child) = UnixStream::pair()?;
        writeln!(
            child,
            "ready {}\n{}",
            serde_json::to_string(&selection)?,
            serde_json::to_string(&Action::Restart)?
        )?;
        drop(child);
        assert!(supervisor.advance(parent)?);
        let parsed = crate::server::Args::try_parse_from(
            std::iter::once("xinfer").chain(supervisor.args.iter().map(String::as_str)),
        )?;
        assert_eq!(parsed.model_id.as_deref(), Some("org/repo"));
        assert_eq!(parsed.weight_file, selection.file);
        assert_eq!(parsed.ngram.as_deref(), Some("/cache/engram.gguf"));
        assert_eq!(parsed.draft_model.as_deref(), Some("/cache/dspark.gguf"));
        assert_eq!(parsed.mmproj.as_deref(), Some("/cache/mmproj-Q8_0.gguf"));
        assert_eq!(parsed.ngram_cache_mib, Some(4096));
        assert_eq!(parsed.num_speculative_tokens, Some(5));
        assert_eq!(parsed.max_model_len, Some(8192));
        assert!(!parsed.refresh_gguf);
        assert_eq!(selection.replay(&supervisor.args), supervisor.args);
        Ok(())
    }

    #[test]
    fn restart_of_menu_launch_selects_the_same_files_in_a_multi_format_folder() -> Result<()> {
        use clap::Parser;
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir(&root)?;
        for name in [
            "model-Q4_K_M.gguf",
            "model-Q8_0.gguf",
            "mmproj-BF16.gguf",
            "mmproj-Q8_0.gguf",
        ] {
            std::fs::write(root.join(name), [])?;
        }
        let mut supervisor =
            Supervisor::new(vec!["--agent".into(), format!("--m={}", root.display())]);
        let selection = GgufSelection {
            ngram_cache_mib: None,
            file: Some("model-Q8_0.gguf".into()),
            engram: None,
            draft: None,
            vision: Some(root.join("mmproj-BF16.gguf")),
        };
        let (parent, mut worker) = UnixStream::pair()?;
        writeln!(
            worker,
            "ready {}\n{}",
            serde_json::to_string(&selection)?,
            serde_json::to_string(&Action::Restart)?
        )?;
        drop(worker);
        assert!(supervisor.advance(parent)?);
        let mut cli = crate::server::Args::try_parse_from(
            std::iter::once("xinfer").chain(supervisor.args.iter().map(String::as_str)),
        )?;
        let paths = cli.prepare_model_args()?.unwrap();
        assert_eq!(paths.filenames, [root.join("model-Q8_0.gguf")]);
        assert_eq!(paths.auxiliary_filenames, [root.join("mmproj-BF16.gguf")]);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn standalone_gguf_restart_keeps_file_and_explicit_projector_skip() {
        let selection = GgufSelection {
            ngram_cache_mib: None,
            file: None,
            engram: None,
            draft: None,
            vision: None,
        };
        let original = ["--agent", "--f", "/my model.gguf", "--", "--mmproj"].map(String::from);
        let replay = selection.replay(&original);
        assert_eq!(replay[0], "--mmproj=none");
        assert_eq!(replay[1..], original);
    }

    #[test]
    fn deepseek_switch_uses_both_companions_and_native_cache() -> Result<()> {
        use clap::Parser;
        let mut model = catalog::Model::default();
        model.path = "/library/target.gguf".into();
        model.devices = vec![0];
        model.engram = Some("/library/Engram.gguf".into());
        model.dspark = Some("/library/dspark-3.gguf".into());
        let action = switch_action(model, None, Some(&[0]), None)?;
        let mut supervisor = Supervisor::new("--agent --m old --draft-model=old --num-speculative-tokens 7 --kvcache-dtype=fp8 --ngram=old"
            .split_whitespace().map(String::from).collect());
        let (parent, mut child) = UnixStream::pair()?;
        writeln!(child, "ready\n{}", serde_json::to_string(&action)?)?;
        drop(child);
        assert!(supervisor.advance(parent)?);
        let parsed = crate::server::Args::try_parse_from(
            std::iter::once("xinfer".to_string()).chain(supervisor.args),
        )?;
        assert_eq!(parsed.ngram.as_deref(), Some("/library/Engram.gguf"));
        assert_eq!(
            parsed.draft_model.as_deref(),
            Some("/library/dspark-3.gguf")
        );
        assert!(parsed.num_speculative_tokens.is_none());
        assert!(parsed.ngram_cache_mib.is_some());
        assert!(supervisor.offload.cache.is_none());
        Ok(())
    }

    #[test]
    fn offload_follows_the_model_through_restart_and_rollback() -> Result<()> {
        let mut supervisor = Supervisor::new(vec!["--agent".into(), "--m=a".into()]);
        let switch = |budget| Action::Switch {
            path: "b.gguf".into(),
            devices: vec![0],
            draft: None,
            engram: None,
            ngram: None,
            offload: Offload {
                cache: budget,
                dense: None,
            },
        };
        for (action, expected) in [
            (Some(switch(Some("2048".into()))), Some("2048")),
            (Some(Action::Restart), Some("2048")),
            (Some(switch(None)), None),
            (None, Some("2048")),
        ] {
            let (parent, mut child) = UnixStream::pair()?;
            if let Some(action) = action {
                writeln!(child, "ready\n{}", serde_json::to_string(&action)?)?;
            }
            drop(child);
            assert!(supervisor.advance(parent)?);
            assert_eq!(supervisor.offload.cache.as_deref(), expected);
        }
        assert!(supervisor.restored);
        Ok(())
    }

    #[test]
    fn cache_restart_can_restore_the_exact_previous_launch() -> Result<()> {
        let original = vec![
            "--agent".into(),
            "--m=/models/a.gguf".into(),
            "--kvcache-dtype=q8_0".into(),
        ];
        let mut supervisor = Supervisor::new(original.clone());
        let (parent, mut child) = UnixStream::pair()?;
        let action = Action::SetQ8_0 { enabled: false };
        writeln!(child, "ready\n{}", serde_json::to_string(&action)?)?;
        drop(child);
        assert!(supervisor.advance(parent)?);
        assert_eq!(supervisor.args, &original[..2]);
        let (parent, child) = UnixStream::pair()?;
        drop(child);
        assert!(supervisor.advance(parent)?);
        assert!(supervisor.restored);
        assert_eq!(supervisor.args, original);
        Ok(())
    }

    #[test]
    fn fp8_restart_preserves_draft_and_rolls_back_on_failure() -> Result<()> {
        let original = vec![
            "--agent".into(),
            "--m=/model.gguf".into(),
            "--draft-model=/draft".into(),
            "--d=1".into(),
        ];
        let mut supervisor = Supervisor::new(original.clone());
        let (parent, mut child) = UnixStream::pair()?;
        let action = Action::SetFp8 { enabled: true };
        writeln!(child, "ready\n{}", serde_json::to_string(&action)?)?;
        drop(child);
        assert!(supervisor.advance(parent)?);
        assert_eq!(supervisor.args[0], "--kvcache-dtype=fp8");
        assert_eq!(supervisor.args[1..], original);
        let (parent, child) = UnixStream::pair()?;
        drop(child);
        assert!(supervisor.advance(parent)?);
        assert!(supervisor.restored);
        assert_eq!(supervisor.args, original);
        Ok(())
    }

    #[test]
    fn draft_action_can_restore_the_original_launch() -> Result<()> {
        let args = vec!["--agent".into(), "--m=/models/target".into()];
        let mut supervisor = Supervisor::new(args.clone());
        let (parent, mut worker) = UnixStream::pair()?;
        let action = Action::EnableDraft {
            path: "/models/draft".into(),
        };
        writeln!(worker, "ready\n{}", serde_json::to_string(&action)?)?;
        drop(worker);
        assert!(supervisor.advance(parent)?);
        assert_eq!(supervisor.args[0], "--draft-model=/models/draft");
        let (parent, worker) = UnixStream::pair()?;
        drop(worker);
        assert!(supervisor.advance(parent)?);
        assert!(supervisor.restored);
        assert_eq!(supervisor.args, args);
        Ok(())
    }

    #[cfg(feature = "python")]
    fn python_socket(fd: i32) -> std::io::Result<UnixStream> {
        // SAFETY: Python owns the original socket. Take ownership only of
        // the new, close-on-exec descriptor returned by a successful fcntl.
        let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
        if copy < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(unsafe { UnixStream::from_raw_fd(copy) })
    }

    #[cfg(feature = "python")]
    #[pyo3::pymethods]
    impl Supervisor {
        #[new]
        fn from_argv(args: Vec<String>) -> Self {
            Self::new(args)
        }

        fn login(&self, fd: i32) -> pyo3::PyResult<()> {
            send_login(python_socket(fd)?, &self.secret, self.restored)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
        }

        #[staticmethod]
        fn connect(fd: i32) -> pyo3::PyResult<()> {
            attach(python_socket(fd)?)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
        }

        fn offload_env(&self) -> Vec<(String, Option<String>)> {
            self.offload.env()
        }

        fn next_args(&mut self, fd: i32) -> pyo3::PyResult<Option<Vec<String>>> {
            let again = self
                .advance(python_socket(fd)?)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            Ok(again.then(|| self.args.clone()))
        }
    }

    // Called before Tokio starts. The private socket never reaches a runner or tool.
    pub fn supervise() -> Result<()> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if !args.iter().any(|a| a == "--agent") || args.first().is_some_and(|a| a == "runner") {
            return Ok(());
        }
        // macOS lacks Linux's PR_SET_PDEATHSIG. In a desktop bundle each
        // process watches its direct owner (app -> supervisor -> worker).
        // A crash must not leave an executor or GPU allocation behind.
        #[cfg(target_os = "macos")]
        if crate::server::desktop_chat_dir().is_some() {
            use std::os::unix::process::parent_id;
            let owner = parent_id();
            std::thread::spawn(move || {
                while owner != 1 && parent_id() == owner {
                    std::thread::sleep(Duration::from_secs(1));
                }
                // SAFETY: only exit this orphan. Avoid driver teardown
                // handlers racing with a forward pass on another thread.
                unsafe { libc::_exit(0) }
            });
        }
        if let Ok(fd) = std::env::var(CHANNEL) {
            std::env::remove_var(CHANNEL);
            let fd: i32 = fd.parse()?;
            // SAFETY: the supervisor transferred this socket across exec. Reserve
            // it for this process and take ownership exactly once, before threads.
            ensure!(
                fd >= 3 && unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } == 0,
                "Invalid control socket"
            );
            let socket = unsafe { UnixStream::from_raw_fd(fd) };
            return attach(socket);
        }
        let exe = std::env::current_exe()?;
        let api_key = desktop_key(std::io::stdin())?;
        let mut supervisor = Supervisor::new(args);
        loop {
            let (parent, child) = UnixStream::pair()?;
            let fd = child.as_raw_fd();
            let mut cmd = Command::new(&exe);
            cmd.args(&supervisor.args).env(CHANNEL, fd.to_string());
            // Configure only this worker. Never mutate the supervisor environment.
            for (key, value) in supervisor.offload.env() {
                if let Some(value) = value {
                    cmd.env(key, value);
                } else {
                    cmd.env_remove(key);
                }
            }
            // SAFETY: only async-signal-safe syscalls before exec. The child's
            // copy alone inherits the socket, leaving stdin and the TTY intact.
            unsafe {
                cmd.pre_exec(move || {
                    if libc::fcntl(fd, libc::F_SETFD, 0) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    #[cfg(target_os = "linux")]
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
            let mut server = cmd.spawn()?;
            drop(child);
            send_login(&parent, &supervisor.secret, supervisor.restored)?;
            if let Some(key) = &api_key {
                (&parent).write_all(key.as_bytes())?;
            }
            let status = server.wait()?;
            if !supervisor.advance(parent)? {
                std::process::exit(status.code().unwrap_or(1))
            }
            // IPC disconnect terminates GPU runners. Allow driver cleanup.
            std::thread::sleep(Duration::from_secs(2));
        }
    }
    pub(super) fn send(message: &str) -> Result<()> {
        let mut stream = CHILD.get().context("Server is not CLI-managed")?.0.lock();
        writeln!(stream, "{message}")?;
        Ok(())
    }
}
#[cfg(unix)]
pub use unix::supervise;
#[cfg(all(unix, feature = "python"))]
pub(crate) use unix::Supervisor;
#[cfg(unix)]
pub(crate) use unix::{remember_ngram, GgufSelection};

#[cfg(any(unix, test))]
fn with_cache(args: &[String], dtype: KvCacheDtype, enabled: bool) -> Vec<String> {
    replace_option(args, "--kvcache-dtype", enabled.then(|| dtype.to_string()))
}

#[cfg(any(unix, test))]
fn with_engram(args: &[String], mib: i64) -> Vec<String> {
    replace_option(args, "--ngram-cache-mib", Some(mib.to_string()))
}

#[cfg(any(unix, test))]
fn replace_option(args: &[String], flag: &str, value: Option<String>) -> Vec<String> {
    let mut next = Vec::with_capacity(args.len() + 1);
    if let Some(value) = value {
        next.push(format!("{flag}={value}"));
    }
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--" {
            next.push(arg.clone());
            next.extend(iter.cloned());
            break;
        } else if arg == flag {
            iter.next();
        } else if !arg.split_once('=').is_some_and(|(k, _)| k == flag) {
            next.push(arg.clone());
        }
    }
    next
}

#[cfg(any(unix, test))]
// Preserve all target flags on a same-model restart, including GGUF file,
// quantization and device order. Use the draft checkpoint's own default width.
fn with_draft(args: &[String], path: &Path) -> Result<Vec<String>> {
    let mut next = vec![format!(
        "--draft-model={}",
        path.to_str().context("Invalid draft path")?
    )];
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if matches!(
            arg.split('=').next(),
            Some("--draft-model" | "--num-speculative-tokens")
        ) {
            if !arg.contains('=') {
                iter.next();
            }
        } else {
            next.push(arg.clone());
        }
    }
    Ok(next)
}

#[cfg(any(unix, test))]
fn switched_args(args: &[String], path: &Path, devices: &[usize]) -> Result<Vec<String>> {
    let mut next = vec![
        format!("--m={}", path.to_str().context("Invalid model path")?),
        format!(
            "--d={}",
            devices
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        ),
    ];
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let key = arg.split('=').next().unwrap_or_default();
        match key {
            "--m"
            | "--f"
            | "--w"
            | "--d"
            | "--isq"
            | "--mmproj"
            | "--ngram"
            | "--ngram-cache-mib"
            | "--enforce-parser"
            | "--dtype"
            | "--draft-model"
            | "--num-speculative-tokens"
            | "--yarn-scaling-factor"
            | "--kvcache-dtype"
            | "--desktop-kv-tokens"
            | "--lora"
            | "--lora-admin-dir"
            | "--lora-max-tenants"
            | "--lora-max-bytes"
            | "--tool-prompt" => {
                if !arg.contains('=') {
                    iter.next();
                }
            }
            "--refresh-gguf" | "--cpu" | "--lora-allow-base-fallback" => {}
            _ => next.push(arg.clone()),
        }
    }
    Ok(next)
}

#[derive(Default)]
pub(super) struct Control {
    pub closing: CancellationToken,
    pub ready: AtomicBool,
}
pub(super) fn credentials() -> (String, bool) {
    #[cfg(unix)]
    if let Some((_, secret, restored, _)) = unix::CHILD.get() {
        return (secret.clone(), *restored);
    }
    (login_token(), false)
}
impl Control {
    pub fn mark_ready(&self) {
        #[cfg(unix)]
        if unix::send_ready().is_ok() {
            self.ready.store(true, Ordering::Release)
        }
    }
    pub fn draft_actions(&self) -> bool {
        #[cfg(unix)]
        if let Some((_, _, _, flags)) = unix::CHILD.get() {
            return flags & unix::DRAFT_ACTIONS != 0 && self.available();
        }
        false
    }
    pub fn cache_actions(&self) -> bool {
        #[cfg(unix)]
        if let Some((_, _, _, flags)) = unix::CHILD.get() {
            return flags & unix::CACHE_ACTIONS != 0 && self.available();
        }
        false
    }
    pub fn offload_actions(&self) -> bool {
        #[cfg(unix)]
        if let Some((_, _, _, flags)) = unix::CHILD.get() {
            return flags & unix::OFFLOAD_ACTIONS != 0 && self.available();
        }
        false
    }
    pub fn engram_actions(&self) -> bool {
        #[cfg(unix)]
        if let Some((_, _, _, flags)) = unix::CHILD.get() {
            return flags & unix::ENGRAM_ACTIONS != 0 && self.available();
        }
        false
    }
    pub fn fp8_actions(&self) -> bool {
        #[cfg(unix)]
        if let Some((_, _, _, flags)) = unix::CHILD.get() {
            return flags & unix::FP8_ACTIONS != 0 && self.available();
        }
        false
    }
    pub fn available(&self) -> bool {
        self.ready.load(Ordering::Acquire) && !self.closing.is_cancelled()
    }
}

#[derive(Deserialize)]
pub(super) struct Request {
    action: String,
    confirmed: bool,
    instance: String,
    enabled: Option<bool>,
    model: Option<String>,
    draft: Option<String>,
    devices: Option<Vec<usize>>,
    offload: Option<u64>,
}
// Resolve opaque IDs against a fresh scan. Neither the path nor the GPU
// placement comes from the browser.
fn switch_action(
    model: catalog::Model,
    draft: Option<&str>,
    devices: Option<&[usize]>,
    offload: Option<u64>,
) -> Result<Action> {
    let mut budget = Offload::default();
    let (path, planned) = if let Some(value) = offload {
        ensure!(
            !model.current && draft.is_none(),
            "Offload requires a new target without a draft"
        );
        let plan = model
            .offload
            .context("Offload unavailable. Refresh the library.")?;
        if plan.automatic {
            ensure!(value == 0, "Automatic offload has no manual budget");
        } else if plan.cpu_dense {
            budget.dense = Some(plan.resolve(value)?);
        } else {
            budget.cache = Some(plan.resolve(value)?);
        }
        (None, plan.devices)
    } else if let Some(id) = draft {
        let d = model
            .drafts
            .into_iter()
            .find(|d| d.id == id)
            .context("Draft no longer available for this model. Refresh the library.")?;
        (Some(d.path), d.devices)
    } else {
        (None, model.devices)
    };
    ensure!(
        !planned.is_empty() && Some(planned.as_slice()) == devices,
        "Model or GPU availability changed. Refresh the library."
    );
    if model.current {
        Ok(Action::EnableDraft {
            path: path.context("Choose a draft model")?,
        })
    } else {
        Ok(Action::Switch {
            path: model.path,
            devices: planned,
            draft: path.or(model.dspark),
            engram: model.engram,
            ngram: model.ngram,
            offload: budget,
        })
    }
}

// Dropping the parent process without reaping its runners can leave CUDA
// allocations alive well into the next load. Only wait for our own IPC peers.
#[cfg(unix)]
fn release_runners(engine: &RwLock<LLMEngine>) {
    use crate::core::runner::RunnerType;
    use interprocess::local_socket::traits::StreamCommon;
    let streams = {
        let engine = engine.read();
        let mut runners = engine.runners.write();
        match &mut *runners {
            RunnerType::Process(local) => std::mem::take(local),
            RunnerType::MultiNodeMaster { local_streams, .. } => std::mem::take(local_streams),
            RunnerType::Thread(_) => return,
        }
    };
    let children: Vec<_> = streams
        .iter()
        .filter_map(|s| s.peer_creds().ok()?.pid())
        .filter(|pid| *pid > 0)
        .collect();
    // Closing all ranks before waiting lets collective resources unwind.
    drop(streams);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    for pid in children {
        // SAFETY: positive pid, no status buffer. A non-child or an already
        // reaped process returns ECHILD without touching unrelated workers.
        while unsafe { libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG) } == 0 {
            if std::time::Instant::now() >= deadline {
                crate::log_warn!("Timed out waiting for GPU runner {pid} to exit");
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

// Hold both admission locks until the supervisor has the command. On a failed
// handoff, existing requests must retain their count and jobs must keep running.
fn submit_change(
    action: &Action,
    jobs: &HashMap<String, Job>,
    admission: &mut Option<usize>,
    idle: impl FnOnce() -> Result<bool>,
    submit: impl FnOnce() -> Result<()>,
) -> Result<()> {
    ensure!(admission.is_some(), "Already shutting down");
    if action.interrupts_inference() {
        // Explicit Git mutations have no cancellation handler.
        ensure!(
            !jobs.values().any(|job| job.status == "git"),
            "Wait for the Git operation to finish."
        );
    } else {
        ensure!(
            jobs.is_empty(),
            "An agent turn or Git operation is running. Finish it or stop the turn first."
        );
        ensure!(
            *admission == Some(0),
            "An API request is still in progress. Try again when it finishes."
        );
        ensure!(
            idle()?,
            "Wait for inference to finish before changing the server."
        );
    }
    submit()?;
    *admission = None;
    for job in jobs.values() {
        job.stop.cancel();
    }
    Ok(())
}

pub(super) async fn change(State(app): State<App>, Json(req): Json<Request>) -> Reply {
    ensure!(
        req.confirmed && req.instance == app.instance,
        "Confirm this operation for the current server"
    );
    ensure!(app.control.available(), "Server controls unavailable");
    let action = match req.action.as_str() {
        "stop" => Action::Stop,
        "restart" => Action::Restart,
        "set_engram" => {
            ensure!(
                app.control.engram_actions() && app.inventory.has_engram,
                "Engram controls unavailable"
            );
            let all = req.enabled.context("Choose an Engram memory mode")?;
            ensure!(
                !all || crate::utils::progress::engram_preloaded_bytes().is_none(),
                "All Engram weights are already in RAM"
            );
            Action::SetEngram {
                mib: if all {
                    -1
                } else {
                    crate::models::deepseek4::host_cache::suggested_mib() as i64
                },
            }
        }
        "set_fp8" => {
            ensure!(app.control.fp8_actions(), "FP8 controls unavailable");
            let current = app
                .fp8
                .as_ref()
                .context("FP8 is unavailable for this model and GPU configuration")?;
            let enabled = req.enabled.context("Choose a KV cache mode")?;
            ensure!(enabled != current.enabled, "KV cache mode already active");
            Action::SetFp8 { enabled }
        }
        "set_q8_0" => {
            ensure!(app.control.cache_actions(), "Cache controls unavailable");
            let current = app.q8_0.context("Q8_0 is unavailable for this model")?;
            let enabled = req.enabled.context("Choose a KV cache mode")?;
            ensure!(enabled != current, "KV cache mode already active");
            Action::SetQ8_0 { enabled }
        }
        "switch" => {
            let id = req.model.context("Choose a model")?;
            let model = super::catalog::catalog(&app)
                .await?
                .models
                .into_iter()
                .find(|m| m.id == id)
                .context("Model no longer available")?;
            switch_action(
                model,
                req.draft.as_deref(),
                req.devices.as_deref(),
                req.offload,
            )?
        }
        _ => return Err(anyhow::anyhow!("Unknown action").into()),
    };
    let message = serde_json::to_string(&action)?;
    submit_change(
        &action,
        &app.jobs.lock(),
        &mut app.rec.requests.lock(),
        || {
            Ok(app
                .engine
                .try_read()
                .context("Engine busy, try again")?
                .is_idle())
        },
        || {
            #[cfg(unix)]
            unix::send(&message)?;
            app.control.closing.cancel();
            Ok(())
        },
    )?;
    #[cfg(unix)]
    let (scheduler_stopped, watchdog) = std::sync::mpsc::channel::<()>();
    #[cfg(unix)]
    if action.interrupts_inference() {
        // Only interrupt a stuck forward. Once scheduling stops, release_runners
        // has its own deadline. Exiting during waitpid can let a replacement
        // allocate VRAM while the old runner is still tearing down CUDA.
        std::thread::spawn(move || {
            if watchdog.recv_timeout(Duration::from_secs(2)).is_ok() {
                return;
            }
            // SAFETY: only the disposable worker reaches here, after handoff.
            // Skip driver exit handlers while a kernel may still be running.
            unsafe { libc::_exit(0) }
        });
    }
    app.rec.log("system", format!("Server {}", req.action));
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(550)).await;
        #[cfg(unix)]
        {
            let _ = LLMEngine::shutdown(&app.engine).await;
            let _ = scheduler_stopped.send(());
            let _ = tokio::task::spawn_blocking(move || release_runners(&app.engine)).await;
        }
        std::process::exit(0);
    });
    Ok(Json(json!({"accepted":true})))
}

#[test]
fn stop_restart_and_switch_interrupt_busy_inference_only_after_handoff() {
    for action in [
        Action::Stop,
        Action::Restart,
        Action::Switch {
            path: "next.gguf".into(),
            devices: vec![0],
            draft: None,
            engram: None,
            ngram: None,
            offload: Offload::default(),
        },
        Action::EnableDraft {
            path: "draft.gguf".into(),
        },
    ] {
        let job = |status: &str| Job {
            steer: tokio::sync::mpsc::channel(1).0,
            status: status.into(),
            compacting_tokens: None,
            live_context: None,
            partial: String::new(),
            decode: None,
            stop: CancellationToken::new(),
            approval: (status == "approval").then(|| ("ticket".into(), oneshot::channel().0)),
        };
        let mut jobs = HashMap::from([
            ("one".into(), job("working")),
            ("two".into(), job("approval")),
        ]);
        let mut requests = Some(2);
        let idle = || panic!("interrupts must not acquire the engine lock");
        jobs.insert("git".into(), job("git"));
        assert!(submit_change(&action, &jobs, &mut requests, idle, || panic!()).is_err());
        jobs.remove("git");
        assert!(
            submit_change(&action, &jobs, &mut requests, idle, || anyhow::bail!(
                "disconnected"
            ))
            .is_err()
        );
        assert_eq!(requests, Some(2));
        assert!(jobs.values().all(|job| !job.stop.is_cancelled()));
        submit_change(&action, &jobs, &mut requests, idle, || Ok(())).unwrap();
        assert_eq!(requests, None);
        assert!(jobs.values().all(|job| job.stop.is_cancelled()));
        assert!(submit_change(&action, &jobs, &mut requests, idle, || panic!()).is_err());
    }
}

#[test]
fn cache_changes_still_require_idle_inference() {
    let action = Action::SetQ8_0 { enabled: true };
    let jobs = HashMap::new();
    let mut requests = Some(1);
    assert!(submit_change(&action, &jobs, &mut requests, || panic!(), || panic!()).is_err());
    requests = Some(0);
    assert!(submit_change(&action, &jobs, &mut requests, || Ok(false), || panic!()).is_err());
    submit_change(&action, &jobs, &mut requests, || Ok(true), || Ok(())).unwrap();
    assert_eq!(requests, None);
}

#[test]
fn cache_restart_only_changes_the_kv_argument() {
    let base = vec![
        "--agent",
        "--m",
        "/model folder/qwen.gguf",
        "--draft-model=/my draft",
        "--num-speculative-tokens",
        "7",
        "--prefill-chunk-size=4096",
        "--agent-bind",
        "0.0.0.0",
        "--server=127.0.0.1:8000",
        "--",
        "--kvcache-dtype=literal",
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<_>>();
    let fp8 = with_cache(&base, KvCacheDtype::Fp8, true);
    assert_eq!(fp8[0], "--kvcache-dtype=fp8");
    assert_eq!(fp8[1..], base);
    assert_eq!(with_cache(&fp8, KvCacheDtype::Fp8, false), base);
    let with_q8_0 = |args: &[String], enabled| with_cache(args, KvCacheDtype::Q8_0, enabled);
    let on = with_q8_0(&base, true);
    assert_eq!(on[0], "--kvcache-dtype=q8_0");
    assert_eq!(on[1..], base);
    assert_eq!(with_q8_0(&on, false), base);
    assert_eq!(with_q8_0(&on, true), on);
    let mut split = base.clone();
    split.splice(3..3, ["--kvcache-dtype".into(), "q8_0".into()]);
    assert_eq!(with_q8_0(&split, false), base);
    let mut explicit = base.clone();
    explicit.insert(1, "--kvcache-dtype=auto".into());
    assert_eq!(with_q8_0(&explicit, true), on);
}

#[test]
fn lora_is_preserved_on_cache_restart_but_removed_on_model_switch() -> Result<()> {
    let args = "--agent --m old --lora a=/one --lora=b=/two --lora-max-bytes 123 --lora-admin-dir=/models --lora-allow-base-fallback --lora-max-tenants=2"
        .split_whitespace().map(String::from).collect::<Vec<_>>();
    assert_eq!(with_cache(&args, KvCacheDtype::Fp8, true)[1..], args);
    assert_eq!(
        switched_args(&args, Path::new("new"), &[0])?,
        ["--m=new", "--d=0", "--agent"]
    );
    Ok(())
}

#[test]
fn switching_only_replaces_model_options() {
    let args="--agent --w old --desktop-kv-tokens=409600 --d=3 --isq q4 --ngram /aux --ngram-cache-mib=8192 --draft-model=draft --dtype bf16 --num-speculative-tokens 3 --server 127.0.0.1:8900 --agent-root /a --agent-data /b".split_whitespace().map(String::from).collect::<Vec<_>>();
    let next = switched_args(&args, Path::new("/model folder/one.gguf"), &[0, 2]).unwrap();
    assert_eq!(
        next,
        [
            "--m=/model folder/one.gguf",
            "--d=0,2",
            "--agent",
            "--server",
            "127.0.0.1:8900",
            "--agent-root",
            "/a",
            "--agent-data",
            "/b"
        ]
    );
}

#[test]
fn switching_from_dspark_drops_all_companion_arguments() -> Result<()> {
    let args = "--agent --m /model --ngram=/aux --ngram-cache-mib 8192 --draft-model /dspark.gguf --num-speculative-tokens=5".split_whitespace().map(String::from).collect::<Vec<_>>();
    let plain = switched_args(&args, Path::new("/other"), &[0])?;
    assert_eq!(plain, ["--m=/other", "--d=0", "--agent"]);
    assert_eq!(
        with_draft(&plain, Path::new("/matching-draft"))?,
        [
            "--draft-model=/matching-draft",
            "--m=/other",
            "--d=0",
            "--agent"
        ]
    );
    Ok(())
}

#[test]
fn draft_restart_preserves_target_options_and_resets_width() -> Result<()> {
    let args = "--agent --m old --d=2,0 --isq q4 --f model.gguf --num-speculative-tokens 3 --draft-model=old --port=9906".split_whitespace().map(String::from).collect::<Vec<_>>();
    let next = with_draft(&args, Path::new("/models/new draft"))?;
    assert_eq!(
        next,
        [
            "--draft-model=/models/new draft",
            "--agent",
            "--m",
            "old",
            "--d=2,0",
            "--isq",
            "q4",
            "--f",
            "model.gguf",
            "--port=9906"
        ]
    );
    Ok(())
}

#[test]
fn draft_switch_rejects_unknown_ids_and_stale_devices() {
    let mut model = catalog::Model::default();
    model.devices = vec![2];
    assert!(switch_action(model, Some("unknown"), Some(&[2]), None).is_err());
    let mut model = catalog::Model::default();
    model.devices = vec![2];
    assert!(switch_action(model, None, Some(&[0]), None).is_err());
}

#[test]
fn engram_restart_replaces_only_the_host_budget() {
    let args = [
        "--agent",
        "--ngram",
        "/aux",
        "--ngram-cache-mib",
        "8192",
        "--",
        "--ngram-cache-mib=literal",
    ]
    .map(String::from);
    let full = with_engram(&args, -1);
    assert_eq!(
        full,
        [
            "--ngram-cache-mib=-1",
            "--agent",
            "--ngram",
            "/aux",
            "--",
            "--ngram-cache-mib=literal"
        ]
    );
    assert_eq!(with_engram(&full, -1), full);
    assert_eq!(with_engram(&full, 512)[0], "--ngram-cache-mib=512");
}
