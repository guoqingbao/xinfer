//! One supervised local command per turn. Its owner is the turn future, so
//! cancellation, an error, or a normal final answer all release the command.
use super::*;
use std::collections::VecDeque;

const LOG_BYTES: usize = 8192;
#[derive(Default)]
struct Buffer {
    bytes: VecDeque<u8>,
    total: usize,
}
type Log = Arc<Mutex<Buffer>>;

async fn drain(mut pipe: impl tokio::io::AsyncRead + Unpin, log: Log) -> std::io::Result<()> {
    let mut buf = [0; LOG_BYTES];
    loop {
        let n = pipe.read(&mut buf).await?;
        if n == 0 {
            return Ok(());
        }
        let mut log = log.lock();
        log.total += n;
        let excess = (log.bytes.len() + n).saturating_sub(LOG_BYTES);
        log.bytes.drain(..excess);
        log.bytes.extend(&buf[..n]);
    }
}

struct Managed {
    task: tokio::task::JoinHandle<Result<std::process::ExitStatus>>,
    log: Log,
    started: std::time::Instant,
}
impl Drop for Managed {
    fn drop(&mut self) {
        self.task.abort();
    }
}
#[derive(Default)]
pub(in crate::agent) struct TurnProcess(Option<Managed>);

impl TurnProcess {
    pub(in crate::agent) fn log_cursor(&self) -> Option<usize> {
        self.0.as_ref().map(|p| p.log.lock().total)
    }

    // The client may exit successfully even though the service failed
    // (for example curl piped through head). Include only fresh diagnostics,
    // without changing the client exit status or repeating the startup log.
    pub(in crate::agent) fn with_diagnostics(&self, cursor: usize, mut out: Outcome) -> Outcome {
        if let Some(p) = &self.0 {
            let mut log = p.log.lock();
            let n = log.total.saturating_sub(cursor).min(log.bytes.len());
            let offset = log.bytes.len() - n;
            let text = String::from_utf8_lossy(&log.bytes.make_contiguous()[offset..]);
            let mut lines = text
                .lines()
                .filter(|l| {
                    let lower = l.to_ascii_lowercase();
                    [
                        "error",
                        "panicked",
                        "failed",
                        "exception",
                        "fatal",
                        "aborted",
                    ]
                    .iter()
                    .any(|s| lower.contains(s))
                })
                .rev()
                .take(8)
                .collect::<Vec<_>>();
            if !lines.is_empty() {
                lines.reverse();
                out.service_diagnostic = true;
                out.output
                    .push_str("\n[Managed process diagnostics during this command]\n");
                out.output.push_str(&clip(lines.join("\n"), 2400));
            }
        }
        out
    }

    pub(in crate::agent) fn has_handle(&self) -> bool {
        self.0.is_some()
    }
    fn running(&self) -> bool {
        self.0.as_ref().is_some_and(|p| !p.task.is_finished())
    }
    pub(in crate::agent) async fn handle(
        &mut self,
        root: &Path,
        cwd: &str,
        call: &Call,
    ) -> Result<Outcome> {
        match call.name.as_str() {
            "start_process" => {
                ensure!(
                    !self.running(),
                    "Already running. Use process_status or stop_process first."
                );
                let cwd = directory(root, cwd)?;
                let cmd = call.arg("command")?;
                call.preflight()?;
                let mut child = spawn(&cwd, "sh", &["-c", cmd])?;
                let group = ChildGroup(child.id().context("No PID")? as i32);
                let stdout = child.stdout.take().unwrap();
                let stderr = child.stderr.take().unwrap();
                let log = Log::default();
                let output = log.clone();
                let task = tokio::spawn(async move {
                    let _group = group;
                    let (status, _, _) = tokio::time::timeout(Duration::from_secs(900), async {
                        tokio::try_join!(
                            child.wait(),
                            drain(stdout, output.clone()),
                            drain(stderr, output)
                        )
                    })
                    .await
                    .context("Managed process exceeded 15 minutes")??;
                    Ok(status)
                });
                self.0 = Some(Managed {
                    task,
                    log,
                    started: std::time::Instant::now(),
                });
                self.status(Duration::from_millis(150)).await
            }
            "process_status" => {
                let secs = seconds(call, "wait_seconds", 1, 30)?;
                self.status(Duration::from_secs(secs)).await
            }
            "stop_process" => {
                if let Some(mut process) = self.0.take() {
                    process.task.abort();
                    let _ = (&mut process.task).await;
                }
                Ok(Outcome::text("No managed process running.".into()))
            }
            _ => anyhow::bail!("Invalid process operation"),
        }
    }

    async fn status(&mut self, wait: Duration) -> Result<Outcome> {
        let p = self
            .0
            .as_mut()
            .context("No managed process. Use start_process first.")?;
        let result = tokio::time::timeout(wait, &mut p.task).await;
        let log = String::from_utf8_lossy(p.log.lock().bytes.make_contiguous()).into_owned();
        let elapsed = p.started.elapsed().as_secs();
        match result {
            Err(_) => Ok(Outcome::text(format!("Running for {elapsed}s. Check readiness before testing. Automatically stopped at end of turn or after 15 minutes.\n{log}"))),
            Ok(done) => {
                self.0 = None;
                let status = done??;
                Ok(Outcome {error: !status.success(), output: format!("Exited after {elapsed}s ({status}).\n{log}"), ..Default::default()})
            }
        }
    }
}
