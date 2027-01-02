//! One anonymous RAM file per PLE layer and local engine. Only the parent
//! holds the original descriptors, until all child runners acknowledge init.
//! Reopening via procfs gives each rank independent offsets and flock locks.
use crate::utils::{config::Config, qwen4_has_ple, resolve_qwen4_config};
use memmap2::{Mmap, MmapOptions};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::sync::{Arc, OnceLock};

static PARENT_FDS: OnceLock<Vec<RawFd>> = OnceLock::new();
const SEALED: i32 =
    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

fn new_file() -> io::Result<File> {
    // SAFETY: the name is NUL-terminated and we take ownership of a fresh fd.
    let fd = unsafe {
        libc::memfd_create(
            c"xinfer-ple".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

pub(crate) fn create(config: &Config, ranks: usize) -> candle_core::Result<Vec<File>> {
    if ranks < 2 || !qwen4_has_ple(config) || !super::Qwen4Ple::ram_backed(false)? {
        return Ok(Vec::new());
    }
    let Some(ple) = resolve_qwen4_config(config)?.ple else {
        return Ok(Vec::new());
    };
    Ok(ple
        .layer_ids
        .iter()
        .map(|_| new_file())
        .collect::<io::Result<_>>()?)
}

// Each runner process handles exactly one Init request.
pub(crate) fn init(fds: Vec<RawFd>) -> io::Result<()> {
    PARENT_FDS
        .set(fds)
        .map_err(|_| io::Error::other("PLE runner initialized twice"))
}

pub(super) fn open(layer: usize) -> io::Result<Option<File>> {
    let Some(fds) = PARENT_FDS.get().filter(|fds| !fds.is_empty()) else {
        return Ok(None);
    };
    let fd = fds
        .get(layer)
        .ok_or_else(|| io::Error::other("Missing parent PLE descriptor"))?;
    // SAFETY: getppid takes no arguments and has no preconditions.
    let parent = unsafe { libc::getppid() };
    Ok(Some(
        OpenOptions::new()
            .read(true)
            .write(true)
            .open(format!("/proc/{parent}/fd/{fd}"))?,
    ))
}

pub(super) fn preload(
    mut file: File,
    len: usize,
    load: impl FnOnce(&mut File) -> io::Result<()>,
) -> io::Result<Arc<Mmap>> {
    file.lock()?;
    // SAFETY: F_GET_SEALS takes only a live descriptor and the operation.
    let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
    match seals {
        0 => {
            // A failed loader may have left a partial file. Sealing, rather
            // than file length, publishes the completed table to waiting ranks.
            file.set_len(0)?;
            load(&mut file)?;
            if file.metadata()?.len() != len as u64 {
                return Err(io::Error::other("Incomplete shared PLE preload"));
            }
            // SAFETY: F_ADD_SEALS takes a live descriptor and integer mask.
            if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, SEALED) } < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        SEALED if file.metadata()?.len() == len as u64 => {}
        -1 => return Err(io::Error::last_os_error()),
        _ => return Err(io::Error::other("Invalid shared PLE file or size")),
    }
    file.unlock()?;
    crate::log_info!(
        "{} shared read-only PLE table ({:.2} GiB)",
        if seals == 0 {
            "Preloaded"
        } else {
            "Attached to"
        },
        len as f64 / (1u64 << 30) as f64
    );
    // MAP_PRIVATE avoids a writable shared mapping on the read-write fd.
    // Both ranks read the same physical pages and never trigger copy-on-write.
    // SAFETY: the file is permanently sealed against writes and resizing.
    Ok(Arc::new(unsafe {
        MmapOptions::new().populate().map_copy_read_only(&file)
    }?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::Command;

    #[test]
    fn incomplete_load_is_replaced_and_published_once() -> io::Result<()> {
        let mut file = new_file()?;
        let reopen = || {
            OpenOptions::new()
                .read(true)
                .write(true)
                .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
        };
        assert!(preload(reopen()?, 4, |f| f.write_all(b"xx")).is_err());
        let first = preload(reopen()?, 4, |f| f.write_all(b"abcd"))?;
        assert!(preload(reopen()?, 3, |_| panic!()).is_err());
        let second = preload(reopen()?, 4, |_| panic!("reloaded sealed weights"))?;
        assert!(file.set_len(0).is_err());
        assert!(file.write_all(b"!").is_err());
        drop((first, file));
        assert_eq!(&second[..], b"abcd");
        Ok(())
    }

    #[test]
    fn separate_runners_share_one_preload() -> io::Result<()> {
        const KEY: &str = "XINFER_TEST_PLE_CHILD_FD";
        if let Ok(fd) = std::env::var(KEY) {
            init(vec![fd.parse().unwrap()])?;
            let mut writer = false;
            let map = preload(open(0)?.unwrap(), 4, |f| {
                writer = true;
                f.write_all(b"data")
            })?;
            assert_eq!(&map[..], b"data");
            if writer {
                println!("first loader");
            }
            return Ok(());
        }
        let file = new_file()?;
        let mut children = Vec::new();
        for _ in 0..2 {
            children.push(
                Command::new(std::env::current_exe()?)
                    .args(["separate_runners_share_one_preload", "--nocapture"])
                    .env(KEY, file.as_raw_fd().to_string())
                    .stdout(std::process::Stdio::piped())
                    .spawn()?,
            );
        }
        let mut loaders = 0;
        for child in children {
            let result = child.wait_with_output()?;
            assert!(result.status.success());
            loaders +=
                usize::from(String::from_utf8_lossy(&result.stdout).contains("first loader"));
        }
        assert_eq!(loaders, 1);
        Ok(())
    }
}
