//! The Windows heap sanitiser DLL (`--heap-san` on a PE binary), run under wine.
//!
//! The DLL exports `truant_malloc`, `truant_free`, `truant_calloc` and `truant_realloc`.
//! These tests build it with mingw, compile the shared C fixtures against those exports
//! (a prelude header maps malloc and friends onto them) and run the result under wine.
//! They skip when mingw or wine is not installed.

#![cfg(feature = "coverage")]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use common::*;

const PRELUDE: &str = include_str!("fixtures/sanitiser_win_prelude.h");
const RUNNER: &str = include_str!("fixtures/sanitiser_win_runner.c");
const HUGE: &str = include_str!("fixtures/sanitiser_huge.c");
const CANARY: &str = include_str!("fixtures/sanitiser_canary.c");
const QUARANTINE: &str = include_str!("fixtures/sanitiser_win_quarantine.c");
const FOREIGN: &str = include_str!("fixtures/sanitiser_win_foreign.c");
const NOGUARD: &str = include_str!("fixtures/sanitiser_win_noguard.c");

/// Calls the Windows DLL does not have.
const NO_ALIGNED: [&str; 3] = ["-DNO_MEMALIGN", "-DNO_ALIGNED_ALLOC", "-DNO_POSIX_MEMALIGN"];

/// The exit code the fixtures' fault handler uses.
const CRASHED: i32 = 139;

/// A temporary directory holding the sanitiser DLL and a fixture program compiled against
/// it. The DLL sits next to the program, so LoadLibrary finds it by name.
struct WindowsFixture {
    dir: tempfile::TempDir,
}

impl WindowsFixture {
    /// Build the DLL and compile `fixture` (with `defines` as extra `-D` options) into
    /// `prog.exe`. Returns None when mingw or wine is missing.
    fn build(fixture: &str, defines: &[&str]) -> Option<Self> {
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
        Some(WindowsFixture { dir })
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// Run `wine64 args...` in the directory with `env` added to the environment. A crash
    /// under wine can leave it waiting for a debugger, so the run has a time limit.
    fn wine_env(&self, args: &[String], env: &[(&str, &str)]) -> Outcome {
        let mut cmd = Command::new("wine64");
        cmd.args(args)
            .current_dir(self.path())
            .stdin(Stdio::null())
            .env("WINEDEBUG", "-all")
            .envs(env.iter().copied());
        run_command_with_limit(cmd, Duration::from_secs(180))
    }

    fn wine(&self, args: &[String]) -> Outcome {
        self.wine_env(args, &[])
    }

    /// Run the program once.
    fn run(&self) -> Outcome {
        self.run_with(&[], &[])
    }

    /// Run the program once with arguments and extra environment variables.
    fn run_with(&self, args: &[&str], env: &[(&str, &str)]) -> Outcome {
        let mut all = vec!["prog.exe".to_string()];
        all.extend(args.iter().map(|a| a.to_string()));
        self.wine_env(&all, env)
    }

    /// Run the program once for each case (arguments joined by ':') inside a single wine
    /// session, and return what each run printed and its exit code.
    fn run_cases(&self, cases: &[String]) -> Vec<CaseResult> {
        let runner: PathBuf = self.path().join("runner.exe");
        std::fs::write(self.path().join("runner.c"), RUNNER).unwrap();
        let out = Command::new("x86_64-w64-mingw32-gcc")
            .current_dir(self.path())
            .args([
                "-O1",
                "-D__USE_MINGW_ANSI_STDIO=1",
                "-o",
                "runner.exe",
                "runner.c",
            ])
            .output()
            .expect("mingw gcc should start");
        assert!(
            out.status.success(),
            "the runner does not compile:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(runner.exists());

        let mut args = vec!["runner.exe".to_string(), "prog.exe".to_string()];
        args.extend(cases.iter().cloned());
        let got = self.wine(&args);
        assert_eq!(got.code, Some(0), "{}", got.describe());

        // The runner prints each program's output, then "[case] exit=<code>".
        let text = String::from_utf8_lossy(&got.stdout).replace("\r\n", "\n");
        let mut results = Vec::new();
        let mut pending = String::new();
        for line in text.lines() {
            let finished = cases.iter().find_map(|c| {
                let prefix = format!("[{c}] exit=");
                line.strip_prefix(&prefix)
                    .and_then(|code| code.trim().parse::<u32>().ok())
                    .map(|code| (c.clone(), code))
            });
            match finished {
                Some((case, code)) => results.push(CaseResult {
                    case,
                    code: code as i32,
                    output: std::mem::take(&mut pending),
                }),
                None => {
                    pending.push_str(line);
                    pending.push('\n');
                }
            }
        }
        assert_eq!(
            results.len(),
            cases.len(),
            "the runner lost some cases:\n{text}"
        );
        results
    }
}

/// What one run of the program inside the runner did.
struct CaseResult {
    case: String,
    code: i32,
    output: String,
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
    if let Some(fixture) = WindowsFixture::build(HUGE, &NO_ALIGNED) {
        assert_ok(&fixture.run());
    }
}

/// Blocks from the C runtime's own functions (`_strdup`) reach the DLL's realloc and free.
#[test]
fn windows_blocks_of_the_c_runtime_keep_their_data_in_realloc() {
    if let Some(fixture) = WindowsFixture::build(FOREIGN, &[]) {
        assert_ok(&fixture.run());
    }
}

/// When VirtualProtect fails for the guard page the DLL says so and ends the process (exit
/// code 134), instead of handing out a block without a guard.
#[test]
fn windows_aborts_when_the_guard_page_cannot_be_protected() {
    let Some(fixture) = WindowsFixture::build(NOGUARD, &[]) else {
        return;
    };
    let got = fixture.run();
    assert_eq!(got.code, Some(134), "{}", got.describe());
    let stderr = String::from_utf8_lossy(&got.stderr);
    assert!(
        stderr.contains("cannot protect the guard page") && stderr.contains("VirtualProtect"),
        "no explanation: {}",
        got.describe()
    );
    // The block before the failure was fine; the program did not carry on.
    assert_eq!(
        String::from_utf8_lossy(&got.stdout).trim_end(),
        "before",
        "{}",
        got.describe()
    );
}

#[test]
fn windows_reports_a_one_byte_overflow_at_every_size() {
    let Some(fixture) = WindowsFixture::build(CANARY, &[]) else {
        return;
    };
    let mut cases = Vec::new();
    for size in 0..=64usize {
        for mode in ["free", "realloc"] {
            cases.push(format!("{size}:{mode}:1"));
        }
        for mode in ["clean-free", "clean-realloc"] {
            cases.push(format!("{size}:{mode}:0"));
        }
    }
    for r in fixture.run_cases(&cases) {
        let mut parts = r.case.split(':');
        let size: usize = parts.next().unwrap().parse().unwrap();
        let mode = parts.next().unwrap();
        if mode.starts_with("clean") {
            assert!(
                r.code == 0 && r.output == "SURVIVED\n",
                "a correct program was disturbed [{}]: exit {} output {:?}",
                r.case,
                r.code,
                r.output
            );
        } else {
            assert_eq!(
                r.code, CRASHED,
                "a 1-byte overflow went unnoticed [{}]: {:?}",
                r.case, r.output
            );
            // A block that does not end on a 16-byte boundary ends in the canary padding.
            if size & 15 != 0 {
                assert!(
                    r.output.contains("heap-buffer-overflow"),
                    "faulted without saying why [{}]: {:?}",
                    r.case,
                    r.output
                );
            }
        }
    }
}

/// Run the quarantine program with the given arguments and environment; the verdict has one
/// character per block, oldest first: M = still allocated (in the quarantine), - = released.
fn windows_verdict(fixture: &WindowsFixture, args: &[&str], env: &[(&str, &str)]) -> String {
    let got = fixture.run_with(args, env);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    String::from_utf8_lossy(&got.stdout).trim_end().to_string()
}

#[test]
fn windows_quarantine_is_bounded() {
    let Some(fixture) = WindowsFixture::build(QUARANTINE, &NO_ALIGNED) else {
        return;
    };
    // Nothing configured: recently freed blocks stay.
    assert_eq!(
        windows_verdict(&fixture, &["20", "100"], &[]),
        "M".repeat(20)
    );
    // Entry limit: the 16 oldest of 20 go.
    assert_eq!(
        windows_verdict(
            &fixture,
            &["20", "100"],
            &[("TRUANT_HEAP_SAN_QUARANTINE_ENTRIES", "4")]
        ),
        format!("{}{}", "-".repeat(16), "M".repeat(4))
    );
    // Byte limit: 2560 KiB holds two blocks of 1 MiB (258 pages each) but not three.
    assert_eq!(
        windows_verdict(
            &fixture,
            &["6", "1048576"],
            &[("TRUANT_HEAP_SAN_QUARANTINE_BYTES", "2560K")]
        ),
        "----MM"
    );
    // A block bigger than the whole quarantine goes at once and pushes nothing out.
    assert_eq!(
        windows_verdict(
            &fixture,
            &["6", "100", "1048576"],
            &[("TRUANT_HEAP_SAN_QUARANTINE_BYTES", "64K")]
        ),
        "MMMMM-"
    );
    // No entries: everything is released at once.
    assert_eq!(
        windows_verdict(
            &fixture,
            &["5", "100"],
            &[("TRUANT_HEAP_SAN_QUARANTINE_ENTRIES", "0")]
        ),
        "-----"
    );
}
