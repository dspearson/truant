//! The Windows heap sanitiser DLL (`--heap-san` on a PE binary), run under wine.
//!
//! The DLL exports `truant_malloc`, `truant_free`, `truant_calloc` and `truant_realloc`.
//! These tests build it with mingw, compile the shared C fixtures against those exports
//! (a prelude header maps malloc and friends onto them) and run the result under wine.
//! They skip when mingw or wine is not installed.

#![cfg(feature = "coverage")]

mod common;

use std::process::{Command, Stdio};
use std::time::Duration;

use common::*;

const PRELUDE: &str = include_str!("fixtures/sanitiser_win_prelude.h");
const HUGE: &str = include_str!("fixtures/sanitiser_huge.c");

/// Calls the Windows DLL does not have.
const NO_ALIGNED: [&str; 3] = ["-DNO_MEMALIGN", "-DNO_ALIGNED_ALLOC", "-DNO_POSIX_MEMALIGN"];

/// Build the heap sanitiser DLL and `fixture` (compiled against it) into a temporary
/// directory and run the program under wine. A crash under wine can leave it waiting for a
/// debugger, so the run has a time limit. Returns None when mingw or wine is missing.
fn run_against_dll(fixture: &str, defines: &[&str]) -> Option<Outcome> {
    if !require_tools(&["x86_64-w64-mingw32-gcc", "wine64"]) {
        return None;
    }
    let dir = test_dir();
    let exe = dir.path().join("prog.exe");
    let dll = truant::preload::generate_preload_dll(&exe, false)
        .expect("the Windows heap sanitiser DLL must compile");
    let dll_name = dll.file_name().unwrap().to_str().unwrap().to_string();

    std::fs::write(dir.path().join("prelude.h"), PRELUDE).unwrap();
    std::fs::write(dir.path().join("fixture.c"), fixture).unwrap();
    let out = Command::new("x86_64-w64-mingw32-gcc")
        .current_dir(dir.path())
        .args([
            "-O1",
            "-Wall",
            "-D__USE_MINGW_ANSI_STDIO=1",
            "-include",
            "prelude.h",
        ])
        .arg(format!("-DTRUANT_DLL=\"{dll_name}\""))
        .args(defines)
        .args(["-o", "prog.exe", "fixture.c"])
        .output()
        .expect("mingw gcc should start");
    assert!(
        out.status.success(),
        "the fixture does not compile for Windows:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // The DLL sits next to the program, so LoadLibrary finds it by name.
    let mut cmd = Command::new("wine64");
    cmd.arg(&exe)
        .current_dir(dir.path())
        .stdin(Stdio::null())
        .env("WINEDEBUG", "-all");
    Some(run_command_with_limit(cmd, Duration::from_secs(90)))
}

/// Require the program to have printed `OK` as its last line and exited with 0.
fn assert_ok(got: &Outcome) {
    // msvcrt writes text-mode line endings, hence the trim.
    let stdout = String::from_utf8_lossy(&got.stdout);
    assert!(
        got.code == Some(0) && stdout.trim_end().ends_with("OK"),
        "{}",
        got.describe()
    );
}

#[test]
fn windows_huge_requests_fail_with_enomem() {
    if let Some(got) = run_against_dll(HUGE, &NO_ALIGNED) {
        assert_ok(&got);
    }
}
