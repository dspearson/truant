//! The LD_PRELOAD guard-page heap sanitiser (`--heap-san` on a dynamically linked binary).
//!
//! Every test compiles a small C program, builds the preload library with
//! `truant::preload::generate_preload_lib`, runs the program with `LD_PRELOAD` and checks
//! what happened: the exit code, the fatal signal, or the lines the program printed.
//!
//! A real crash costs 100 to 250 ms on a machine that pipes core dumps to a system handler,
//! so the fixtures that are run hundreds of times catch SIGSEGV themselves and exit with 139
//! (see `CRASHED`); the tests that look at the real signal run the program a few times only.

#![cfg(all(target_os = "linux", feature = "coverage"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use common::*;

const HUGE: &str = include_str!("fixtures/sanitiser_huge.c");

/// The exit code the fixtures use when their SIGSEGV handler ran.
const CRASHED: i32 = 139;

/// Build the heap sanitiser library into `dir` and return its path.
fn preload_lib(dir: &Path) -> PathBuf {
    truant::preload::generate_preload_lib(&dir.join("prog"), false)
        .expect("the heap sanitiser library must compile")
}

/// Run `bin` with the sanitiser preloaded and `env` added to the environment.
fn run_preloaded_env(bin: &Path, lib: &Path, args: &[&str], env: &[(&str, &str)]) -> Outcome {
    let mut cmd = Command::new(bin);
    cmd.args(args).stdin(Stdio::null()).env("LD_PRELOAD", lib);
    cmd.envs(env.iter().copied());
    run_command_with_limit(cmd, Duration::from_secs(120))
}

/// Run `bin` with the sanitiser preloaded.
fn run_preloaded(bin: &Path, lib: &Path, args: &[&str]) -> Outcome {
    run_preloaded_env(bin, lib, args, &[])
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

// ---------------------------------------------------------------------------------------
// C2: an overflow of the last bytes of a block is reported at every size
// ---------------------------------------------------------------------------------------

const CANARY: &str = include_str!("fixtures/sanitiser_canary.c");

/// The canary program built once, together with the sanitiser library.
struct CanaryProgram {
    _dir: tempfile::TempDir,
    bin: PathBuf,
    lib: PathBuf,
}

impl CanaryProgram {
    fn new() -> Self {
        let dir = test_dir();
        let bin = compile_bin_flags(dir.path(), "canary", CANARY, &["-O0"]);
        let lib = preload_lib(dir.path());
        CanaryProgram {
            _dir: dir,
            bin,
            lib,
        }
    }

    /// Run with the fixture's SIGSEGV handler installed (exit code 139 on a fault).
    fn run(&self, size: usize, mode: &str, extra: usize) -> Outcome {
        let (size, extra) = (size.to_string(), extra.to_string());
        run_preloaded(&self.bin, &self.lib, &[&size, mode, &extra])
    }

    /// Run without the handler: the fault kills the process.
    fn run_uncaught(&self, size: usize, mode: &str) -> Outcome {
        let size = size.to_string();
        run_preloaded_env(
            &self.bin,
            &self.lib,
            &[&size, mode, "1"],
            &[("CANARY_NO_HANDLER", "1")],
        )
    }
}

#[test]
fn one_byte_overflow_is_reported_at_every_size() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let prog = CanaryProgram::new();
    for size in 0..=64usize {
        for mode in ["free", "realloc"] {
            let got = prog.run(size, mode, 1);
            // The process faults: at the write itself when the block ends on the guard
            // page (size % 16 == 0), at free or realloc when the canary was hit.
            assert_eq!(
                got.code,
                Some(CRASHED),
                "a 1-byte overflow of a {size}-byte block went unnoticed ({mode}): {}",
                got.describe()
            );
            if size % 16 != 0 {
                let stderr = String::from_utf8_lossy(&got.stderr);
                assert!(
                    stderr.contains("heap-buffer-overflow"),
                    "size {size} ({mode}) faulted without saying why: {}",
                    got.describe()
                );
            }
        }
    }
}

#[test]
fn overflow_is_a_sigsegv_when_nothing_catches_it() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let prog = CanaryProgram::new();
    // 16 ends on the guard page; 17 and 1 end in the padding, which the canary covers.
    for size in [16usize, 17, 1] {
        for mode in ["free", "realloc"] {
            let got = prog.run_uncaught(size, mode);
            assert_eq!(
                got.signal,
                Some(11),
                "size {size} ({mode}) should die by SIGSEGV: {}",
                got.describe()
            );
        }
    }
}

#[test]
fn overflow_of_several_bytes_is_reported() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let prog = CanaryProgram::new();
    for size in [1usize, 5, 15, 17, 24, 33, 100] {
        for extra in [2usize, 3, 7, 15] {
            for mode in ["free", "realloc"] {
                let got = prog.run(size, mode, extra);
                assert_eq!(
                    got.code,
                    Some(CRASHED),
                    "a {extra}-byte overflow of a {size}-byte block went unnoticed ({mode}): {}",
                    got.describe()
                );
            }
        }
    }
}

#[test]
fn correct_programs_are_left_alone() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let prog = CanaryProgram::new();
    for size in 0..=64usize {
        for mode in ["clean-free", "clean-realloc"] {
            let got = prog.run(size, mode, 0);
            assert_eq!(
                got.code,
                Some(0),
                "size {size} ({mode}): {}",
                got.describe()
            );
            assert_eq!(
                String::from_utf8_lossy(&got.stdout),
                "SURVIVED\n",
                "size {size} ({mode}): {}",
                got.describe()
            );
            assert!(
                got.stderr.is_empty(),
                "size {size} ({mode}) wrote to stderr: {}",
                got.describe()
            );
        }
    }
}
