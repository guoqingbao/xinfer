//! Resolve the host budget once in the launcher, before any GPU worker starts.
use anyhow::{ensure, Result};
use std::io::{self, IsTerminal, Write};

pub(super) fn available() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    if sys.total_memory() == 0 {
        return 0;
    }
    // An unlimited Linux cgroup reports host total minus its file cache as
    // free. Use MemAvailable in that case so reclaimable pages count.
    let limit = sys
        .cgroup_limits()
        .filter(|c| c.total_memory < sys.total_memory());
    sys.available_memory()
        .min(limit.map_or(u64::MAX, |c| c.free_memory))
}

fn budget_mib(bytes: u64) -> usize {
    (bytes / 5 >> 20) as usize
}

pub(crate) fn suggested_mib() -> usize {
    budget_mib(available())
}

fn choose(mib: usize) -> Result<i64> {
    let title = "Engram host memory";
    let choices = vec![
        format!("Cache {mib} MiB on demand (20% of available RAM, recommended)"),
        "Load all Engram weights into RAM at startup".to_owned(),
    ];
    let all = if io::stderr().is_terminal() && !std::env::var("TERM").is_ok_and(|v| v == "dumb") {
        inquire::Select::new(title, choices)
            .with_render_config(crate::utils::downloader::selection::menu_style())
            .raw_prompt()?
            .index
            == 1
    } else {
        eprintln!("{title}\n  1. {}\n  2. {}", choices[0], choices[1]);
        loop {
            eprint!("Select [1]: ");
            io::stderr().flush()?;
            let mut line = String::new();
            ensure!(io::stdin().read_line(&mut line)? > 0, "Selection cancelled");
            match line.trim() {
                "" | "1" => break false,
                "2" => break true,
                _ => continue,
            }
        }
    };
    Ok(if all { -1 } else { mib as i64 })
}

fn parse(value: &str) -> Result<Option<usize>> {
    if value == "-1" {
        return Ok(None);
    }
    Ok(Some(value.parse().map_err(|_| {
        anyhow::anyhow!("XINFER_V4_NGRAM_CACHE_MIB must be -1 or a nonnegative number of MiB")
    })?))
}

/// None means full preload. Zero is an explicit request for uncached reads.
pub(super) fn resolve(prompt: bool) -> Result<Option<usize>> {
    if let Ok(v) = std::env::var("XINFER_V4_NGRAM_CACHE_MIB") {
        return parse(&v);
    }
    if std::env::var("XINFER_V4_NGRAM_RAM").is_ok_and(|v| matches!(v.as_str(), "1" | "true")) {
        return Ok(None);
    }
    let mib = suggested_mib();
    if prompt && io::stdin().is_terminal() {
        let selected = choose(mib)?;
        #[cfg(unix)]
        crate::agent::control::remember_ngram(selected);
        return parse(&selected.to_string());
    }
    eprintln!("Engram host budget: {mib} MiB (20% of available RAM)");
    Ok(Some(mib))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn automatic_and_explicit_host_budgets() {
        assert_eq!(budget_mib(80u64 << 30), 16384);
        assert_eq!(budget_mib(0), 0);
        assert_eq!(budget_mib((5 << 20) - 1), 0);
        assert_eq!(parse("-1").unwrap(), None);
        assert_eq!(parse("0").unwrap(), Some(0));
        assert_eq!(parse("8192").unwrap(), Some(8192));
        assert!(parse("-2").is_err());
    }
}
