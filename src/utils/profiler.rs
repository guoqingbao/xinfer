// CPU flamegraph profiling (the `profile` cargo feature).
//
// When the feature is OFF (the default — every QA/prod build), this module
// compiles to no-op twins: no guard, no sampling, no file I/O, no branch in
// the hot path. Zero impact is a compile-time guarantee, not a runtime check.
//
// When the feature is ON, a single per-process `ProfilerGuard` samples the CPU
// at 997 Hz (prime — avoids aliasing with timer interrupts) for the process
// lifetime. `dump` writes a flamegraph SVG per sequence at the stats-emission
// points (the master's emit_seq_stats, the runner's FinishDecode), to
// $XINFER_GRAPH_DIR (the compose-mounted .xbot/graphs workspace subtree).

#[cfg(feature = "profile")]
mod imp {
    use std::sync::OnceLock;

    /// One process-lifetime CPU sampler (997 Hz — prime, avoids aliasing with
    /// timer interrupts). `pprof::ProfilerGuard` is RAII: it samples while alive
    /// and stops when dropped (process exit). `get_or_try_init` starts it once.
    static GUARD: OnceLock<pprof::ProfilerGuard<'static>> = OnceLock::new();

    fn guard() -> &'static pprof::ProfilerGuard<'static> {
        GUARD.get_or_init(|| {
            pprof::ProfilerGuardBuilder::default()
                .frequency(997)
                .blocklist(&["libc", "libgcc", "pthread", "vdso"])
                .build()
                .expect("failed to start the CPU profiler")
        })
    }

    pub fn start() {
        guard();
    }

    pub fn dump(proc_name: &str, seq_id: usize) {
        let g = guard();
        let dir = std::env::var("XINFER_GRAPH_DIR").unwrap_or_else(|_| "/data/graphs".into());
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = format!("{dir}/{proc_name}_seq{seq_id}_{ts}.svg");
        match g.report().build() {
            Ok(report) => {
                if let Ok(file) = std::fs::File::create(&path) {
                    match report.flamegraph(file) {
                        Ok(()) => crate::log_info!("[profile] flamegraph written: {path}"),
                        Err(e) => crate::log_warn!("[profile] flamegraph failed: {e}"),
                    }
                }
            }
            Err(e) => crate::log_warn!("[profile] report build failed: {e}"),
        }
    }
}

#[cfg(not(feature = "profile"))]
mod imp {
    pub fn start() {}
    pub fn dump(_proc_name: &str, _seq_id: usize) {}
}

pub use imp::{dump, start};
