// Exercise the launcher's final address after it has applied mode-specific defaults.
// Occupying the port stops startup at the bind check, before model loading.
use std::{net::TcpListener, process::Command};

#[test]
fn api_bind_address_is_consistent_across_launch_modes() {
    for (flags, expected) in [
        (&[][..], "0.0.0.0"),
        (&["--server"], "0.0.0.0"),
        (&["--server", "--lora", "terse=/models/terse"], "0.0.0.0"),
        (&["--ui-server"], "0.0.0.0"),
        (&["--agent"], "0.0.0.0"),
        (&["--agent", "--server", "127.0.0.1"], "127.0.0.1"),
    ] {
        // On macOS a loopback listener can coexist with a wildcard bind.
        // Occupy exactly the address under test and keep the probe offline.
        let listener = TcpListener::bind((expected, 0)).unwrap();
        let port = listener.local_addr().unwrap().port().to_string();
        let output = Command::new(env!("CARGO_BIN_EXE_xinfer"))
            .args(["--m", ".", "--port", &port])
            .args(flags)
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success());
        assert!(
            error.contains(&format!("Address {expected}:{port} is already in use")),
            "unexpected bind check for {flags:?}: {error}"
        );
    }
}
