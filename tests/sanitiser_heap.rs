//! The LD_PRELOAD guard-page heap sanitiser (`--heap-san` on a dynamically linked binary).
//!
//! Every test compiles a small C program, builds the preload library with
//! `truant::preload::generate_preload_lib`, runs the program with `LD_PRELOAD` and checks
//! what happened: the exit code, the fatal signal, or the lines the program printed.

#![cfg(target_os = "linux")]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use common::*;

const HUGE: &str = include_str!("fixtures/sanitiser_huge.c");

/// Build the heap sanitiser library into `dir` and return its path.
fn preload_lib(dir: &Path) -> PathBuf {
    truant::preload::generate_preload_lib(&dir.join("prog"), false)
        .expect("the heap sanitiser library must compile")
}

/// Run `bin` with the sanitiser preloaded.
fn run_preloaded(bin: &Path, lib: &Path, args: &[&str]) -> Outcome {
    let mut cmd = Command::new(bin);
    cmd.args(args).stdin(Stdio::null()).env("LD_PRELOAD", lib);
    run_command_with_limit(cmd, Duration::from_secs(120))
}

/// Compile `src` as a dynamically linked program, run it under the sanitiser and return
/// what happened.
fn build_and_run(name: &str, src: &str, args: &[&str]) -> Outcome {
    let dir = test_dir();
    let bin = compile_bin_flags(dir.path(), name, src, &["-O0"]);
    let lib = preload_lib(dir.path());
    run_preloaded(&bin, &lib, args)
}

#[test]
fn huge_requests_fail_with_enomem_instead_of_wrapping() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let got = build_and_run("huge", HUGE, &[]);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    assert_eq!(
        String::from_utf8_lossy(&got.stdout),
        "OK\n",
        "{}",
        got.describe()
    );
}
