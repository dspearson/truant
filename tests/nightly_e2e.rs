//! The lines of the nightly checks for the language runtimes, checked themselves.
//!
//! `tools/audit/nightly.sh` runs a fixed script through each runtime that is installed,
//! once as it is installed and once with its library (or itself) rewritten, and compares
//! what the two runs print and how they end. Two runs that are the same are a pass. But a
//! runtime that does not get through the script as it is installed (a script that the
//! version of the system does not take, a library that is missing) fails in the same way
//! after the rewrite: the two runs are the same and show nothing. That is no pass now.
//!
//! The tests put a stand-in in the place of the runtime (`bun`, which is rewritten
//! itself) and one in the place of truant.
//!
//! The bulk check rewrites the programs of `/usr/bin` and compares what `--version` or
//! `--help` prints. `groff --version` starts two programs that print at once, and their
//! lines come in either order: once in twenty runs or so the original itself prints
//! something else than it did the time before. On the runner of the nightly workflow that
//! was a finding one night and none the next. Where the two differ, the check now runs
//! both nine times more and compares what each prints most of the time.

#![cfg(target_os = "linux")]

mod common;

use common::*;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A script in `dir` that can be started.
fn script(dir: &Path, name: &str, text: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{text}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// The line that the nightly checks print for `bun`, and their exit status, with a `bun`
/// that is the shell text `runtime` and a rewriter that is the shell text `rewriter`
/// (called as truant is: `INPUT -o OUTPUT`).
fn the_check_of_a_runtime(runtime: &str, rewriter: &str) -> (Option<i32>, String) {
    let dir = test_dir();
    let tools = dir.path().join("tools");
    std::fs::create_dir(&tools).unwrap();
    script(&tools, "bun", runtime);
    let rewriter = script(dir.path(), "rewriter", rewriter);
    let mut path = vec![tools];
    path.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap()));
    let out = Command::new("bash")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/audit/nightly.sh"))
        .arg(&rewriter)
        .arg(dir.path().join("work"))
        .env("NIGHTLY_ONLY", "bun")
        .env("PATH", std::env::join_paths(path).unwrap())
        .output()
        .expect("bash");
    let said = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(
        said.lines().count(),
        1,
        "one line for the one check: {said}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code(), said)
}

/// A rewrite that changes nothing.
const COPIES: &str = r#"cp "$1" "$3""#;

#[test]
fn a_runtime_that_runs_alike_after_the_rewrite_passes() {
    if !require_tools(&["bash"]) {
        return;
    }
    let (status, said) = the_check_of_a_runtime("echo the script ran", COPIES);
    assert_eq!(status, Some(0), "{said}");
    assert!(said.starts_with("PASS  bun "), "{said}");
    assert!(
        said.contains("the same output (the script ran [exit 0]"),
        "{said}"
    );
}

#[test]
fn a_runtime_that_runs_differently_after_the_rewrite_fails() {
    if !require_tools(&["bash"]) {
        return;
    }
    let (status, said) = the_check_of_a_runtime(
        "echo the script ran",
        r#"printf '#!/bin/sh\necho something else\n' > "$3"; chmod +x "$3""#,
    );
    assert_eq!(status, Some(1), "{said}");
    assert!(said.starts_with("FAIL  bun "), "{said}");
    assert!(
        said.contains("the rewritten one does something else"),
        "{said}"
    );
}

#[test]
fn a_runtime_that_does_not_get_through_its_script_is_no_pass() {
    if !require_tools(&["bash"]) {
        return;
    }
    let (status, said) = the_check_of_a_runtime(
        "echo 'TypeError: the script is not for this version' >&2; exit 1",
        COPIES,
    );
    assert_eq!(status, Some(1), "{said}");
    assert!(said.starts_with("FAIL  bun "), "{said}");
    assert!(
        said.contains(
            "the original does not get through its script (TypeError: the script is not \
             for this version [exit 1]"
        ),
        "{said}"
    );
}

#[test]
fn a_runtime_that_is_not_rewritten_fails() {
    if !require_tools(&["bash"]) {
        return;
    }
    let (status, said) = the_check_of_a_runtime(
        "echo the script ran",
        "echo 'Error: not this file' >&2; exit 1",
    );
    assert_eq!(status, Some(1), "{said}");
    assert!(said.starts_with("FAIL  bun "), "{said}");
    assert!(said.contains(" is not rewritten: see "), "{said}");
}

/// The line that the nightly checks print for the bulk check, and their exit status,
/// with a rewriter that is the shell text `rewriter` and the programs of `bin` in the
/// place of those of `/usr/bin`.
#[cfg(target_arch = "x86_64")]
fn the_bulk_check(bin: &Path, rewriter: &str) -> (Option<i32>, String) {
    let dir = test_dir();
    let rewriter = script(dir.path(), "rewriter", rewriter);
    let out = Command::new("bash")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/audit/nightly.sh"))
        .arg(&rewriter)
        .arg(dir.path().join("work"))
        .env("NIGHTLY_ONLY", "bulk")
        .env("BULK_BIN", bin)
        .env_remove("NIGHTLY_BULK")
        .output()
        .expect("bash");
    let said = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(
        said.lines().count(),
        1,
        "one line for the one check: {said}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code(), said)
}

/// A rewrite after which the program prints something else.
#[cfg(target_arch = "x86_64")]
const BREAKS: &str = r#"printf '#!/bin/sh\necho something else\n' > "$3"; chmod +x "$3""#;

/// A directory with one program that prints the same every time.
#[cfg(target_arch = "x86_64")]
fn a_steady_program(dir: &Path) -> PathBuf {
    let bin = dir.join("bin");
    std::fs::create_dir(&bin).unwrap();
    compile_bin(
        &bin,
        "steady",
        "#include <stdio.h>\nint main(void) { puts(\"steady 1.0\"); return 0; }\n",
    );
    bin
}

/// A directory with one program that prints something else the second time it runs, and
/// the same as the first time from then on: it counts its runs in a file.
#[cfg(target_arch = "x86_64")]
fn a_program_that_differs_once(dir: &Path) -> PathBuf {
    let bin = dir.join("bin");
    std::fs::create_dir(&bin).unwrap();
    let count = format!("-DCOUNT=\"{}\"", dir.join("count").display());
    compile_bin_flags(
        &bin,
        "now-and-then",
        r#"
#include <stdio.h>
int main(void) {
    int n = 0;
    FILE *f = fopen(COUNT, "r");
    if (f) { if (fscanf(f, "%d", &n) != 1) n = 0; fclose(f); }
    n++;
    f = fopen(COUNT, "w");
    if (f) { fprintf(f, "%d\n", n); fclose(f); }
    puts(n == 2 ? "the other way round" : "as usual");
    return 0;
}
"#,
        &[count.as_str()],
    );
    bin
}

#[cfg(target_arch = "x86_64")]
#[test]
fn a_program_that_is_as_it_was_is_counted() {
    if !require_tools(&["bash", "python3", "gcc"]) {
        return;
    }
    let dir = test_dir();
    let (status, said) = the_bulk_check(&a_steady_program(dir.path()), COPIES);
    assert_eq!(status, Some(0), "{said}");
    assert!(said.starts_with("PASS  bulk "), "{said}");
    assert!(said.ends_with("1 binaries: {'OK': 1}"), "{said}");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn a_program_that_prints_something_else_after_the_rewrite_is_a_finding() {
    if !require_tools(&["bash", "python3", "gcc"]) {
        return;
    }
    let programs: [fn(&Path) -> PathBuf; 2] = [a_steady_program, a_program_that_differs_once];
    for program in programs {
        let dir = test_dir();
        let (status, said) = the_bulk_check(&program(dir.path()), BREAKS);
        assert_eq!(status, Some(1), "{said}");
        assert!(said.starts_with("FAIL  bulk "), "{said}");
        assert!(said.contains("1 binaries: {'MISMATCH': 1}: see "), "{said}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn a_program_that_does_not_print_the_same_every_time_is_no_finding() {
    if !require_tools(&["bash", "python3", "gcc"]) {
        return;
    }
    let dir = test_dir();
    let (status, said) = the_bulk_check(&a_program_that_differs_once(dir.path()), COPIES);
    assert_eq!(status, Some(0), "{said}");
    assert!(said.starts_with("PASS  bulk "), "{said}");
    assert!(said.ends_with("1 binaries: {'UNSTABLE': 1}"), "{said}");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn a_directory_without_programs_is_skipped_and_is_no_pass() {
    if !require_tools(&["bash", "python3"]) {
        return;
    }
    let dir = test_dir();
    let (status, said) = the_bulk_check(dir.path(), COPIES);
    assert_eq!(status, Some(0), "{said}");
    assert!(said.starts_with("SKIP  bulk "), "{said}");
}
