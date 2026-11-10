//! The command line of `--heap-san` and `--sidecar-san`: what it prints for the user to run,
//! and what it says when the preload library cannot be compiled.
//!
//! The dynamic loader ignores a relative `LD_PRELOAD` in common cases (a bare file name is
//! looked up in the library path, not in the current directory, and a relative directory only
//! works from one working directory), so the hint has to carry an absolute path.

#![cfg(all(target_os = "linux", feature = "coverage"))]

mod common;

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Duration;

use common::*;

const PROGRAM: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv)
{
    char *p = malloc(16);
    if (!p)
        return 3;
    memset(p, 'A', 16);
    if (argc > 1 && strcmp(argv[1], "overflow") == 0)
        p[16] = 'X'; /* one past the end of a 16-byte block: the guard page */
    puts("ok");
    free(p);
    return 0;
}
"#;

/// Run the truant binary in `cwd`, retrying when a freshly written fake compiler is still
/// "Text file busy" (another test thread forked while the file was open for writing).
fn truant(cwd: &Path, path_env: Option<&Path>, args: &[&str]) -> Output {
    for attempt in 0..5 {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_truant"));
        cmd.current_dir(cwd).args(args).stdin(Stdio::null());
        if let Some(path) = path_env {
            cmd.env("PATH", path);
        }
        let out = cmd.output().expect("truant should start");
        if attempt < 4 && String::from_utf8_lossy(&out.stderr).contains("Text file busy") {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        }
        return out;
    }
    unreachable!()
}

/// The `LD_PRELOAD=<library> <program>` line truant prints: (library, program) as printed.
fn printed_command(stdout: &str) -> (String, String) {
    for line in stdout.lines() {
        if let Some(rest) = line.trim().strip_prefix("LD_PRELOAD=") {
            let (lib, program) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("no program after the library in {line:?}"));
            return (lib.to_string(), program.trim().to_string());
        }
    }
    panic!("truant printed no LD_PRELOAD line:\n{stdout}");
}

/// Run `program` with `LD_PRELOAD=lib` from `cwd`; the sanitiser must have been loaded (the
/// loader says "cannot be preloaded" on stderr when it ignored the library).
fn run_with_library(program: &Path, lib: &Path, cwd: &Path, arg: &str) -> Outcome {
    let mut cmd = Command::new(program);
    cmd.arg(arg)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .env("LD_PRELOAD", lib);
    run_command_with_limit(cmd, Duration::from_secs(60))
}

fn assert_not_ignored(got: &Outcome) {
    let stderr = String::from_utf8_lossy(&got.stderr);
    assert!(
        !stderr.contains("cannot be preloaded"),
        "the loader ignored the library: {}",
        got.describe()
    );
}

/// Both sanitisers print the library path in the same form; the heap sanitiser's library
/// also has to be active (an overflow of a 16-byte block hits its guard page).
struct Case {
    flag: &'static str,
    /// Whether the library is the heap sanitiser (so an overflow is fatal).
    detects_overflow: bool,
}

const CASES: [Case; 2] = [
    Case {
        flag: "--heap-san",
        detects_overflow: true,
    },
    Case {
        flag: "--sidecar-san",
        detects_overflow: false,
    },
];

#[test]
fn printed_library_path_is_absolute_even_for_relative_arguments() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for case in &CASES {
        let work = test_dir();
        compile_bin_flags(work.path(), "prog", PROGRAM, &["-O0"]);

        // Relative input, relative output, bare file names: the worst case for a hint.
        let out = truant(
            work.path(),
            None,
            &["prog", "-o", "out", "--no-forkserver", case.flag],
        );
        assert!(
            out.status.success(),
            "{}: {}",
            case.flag,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let (lib, program) = printed_command(&stdout);
        let lib = PathBuf::from(lib);
        assert!(
            lib.is_absolute(),
            "{}: the LD_PRELOAD path {lib:?} is not absolute\n{stdout}",
            case.flag
        );
        assert!(lib.exists(), "{}: {lib:?} does not exist", case.flag);
        // The program half of the line is absolute too: `out` alone is not even a command.
        let program = PathBuf::from(program);
        assert!(
            program.is_absolute(),
            "{}: the program {program:?} is not named by an absolute path\n{stdout}",
            case.flag
        );

        // The printed line works when it is run from another directory.
        let elsewhere = test_dir();
        let got = run_with_library(&program, &lib, elsewhere.path(), "overflow");
        assert_not_ignored(&got);
        if case.detects_overflow {
            assert_eq!(got.signal, Some(11), "{}: {}", case.flag, got.describe());
        } else {
            assert_eq!(got.code, Some(0), "{}: {}", case.flag, got.describe());
        }
    }
}

#[test]
fn printed_command_line_works_from_any_directory() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for case in &CASES {
        let work = test_dir();
        let input = compile_bin_flags(work.path(), "prog", PROGRAM, &["-O0"]);
        let output = work.path().join("out");

        // Started from an unrelated directory, with absolute paths.
        let somewhere = test_dir();
        let out = truant(
            somewhere.path(),
            None,
            &[
                input.to_str().unwrap(),
                "-o",
                output.to_str().unwrap(),
                "--no-forkserver",
                case.flag,
            ],
        );
        assert!(
            out.status.success(),
            "{}: {}",
            case.flag,
            String::from_utf8_lossy(&out.stderr)
        );
        let (lib, program) = printed_command(&String::from_utf8_lossy(&out.stdout));

        // Run exactly what was printed, from yet another directory.
        let elsewhere = test_dir();
        let got = run_with_library(
            Path::new(&program),
            Path::new(&lib),
            elsewhere.path(),
            "overflow",
        );
        assert_not_ignored(&got);
        if case.detects_overflow {
            assert_eq!(got.signal, Some(11), "{}: {}", case.flag, got.describe());
        } else {
            assert_eq!(got.code, Some(0), "{}: {}", case.flag, got.describe());
        }
    }
}

/// Write an executable shell script `name` into `dir`.
fn write_script(dir: &Path, name: &str, body: &str) {
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn every_compilers_error_is_reported() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for case in &CASES {
        let work = test_dir();
        let input = compile_bin_flags(work.path(), "prog", PROGRAM, &["-O0"]);
        let output = work.path().join("out");

        // Three compilers that each fail in their own way, and nothing else on PATH.
        let fake = test_dir();
        write_script(
            fake.path(),
            "cc",
            "echo 'fake-cc: error: from-cc' >&2; exit 1",
        );
        write_script(
            fake.path(),
            "gcc",
            "echo 'fake-gcc: error: from-gcc' >&2; exit 1",
        );
        write_script(
            fake.path(),
            "clang",
            "echo 'fake-clang: error: from-clang' >&2; exit 1",
        );
        let out = truant(
            work.path(),
            Some(fake.path()),
            &[
                input.to_str().unwrap(),
                "-o",
                output.to_str().unwrap(),
                "--no-forkserver",
                case.flag,
            ],
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "{}: truant succeeded without a working compiler",
            case.flag
        );
        for expected in ["from-cc", "from-gcc", "from-clang"] {
            assert!(
                stderr.contains(expected),
                "{}: the error of one compiler is missing ({expected}):\n{stderr}",
                case.flag
            );
        }
    }
}

#[test]
fn missing_compilers_are_all_named() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for case in &CASES {
        let work = test_dir();
        let input = compile_bin_flags(work.path(), "prog", PROGRAM, &["-O0"]);
        let output = work.path().join("out");

        let empty = test_dir();
        let out = truant(
            work.path(),
            Some(empty.path()),
            &[
                input.to_str().unwrap(),
                "-o",
                output.to_str().unwrap(),
                "--no-forkserver",
                case.flag,
            ],
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{}: {stderr}", case.flag);
        // One line per compiler, starting with its name ("gcc: " must not satisfy "cc: ").
        for compiler in ["cc", "gcc", "clang"] {
            let prefix = format!("{compiler}: ");
            assert!(
                stderr.lines().any(|l| l.trim_start().starts_with(&prefix)),
                "{}: no word about {compiler}:\n{stderr}",
                case.flag
            );
        }
    }
}
