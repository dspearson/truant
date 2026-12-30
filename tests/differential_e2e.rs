//! Programs made at random behave alike after a rewrite.
//!
//! `tools/audit/checks/differential.py` writes a C program from a seed (switches, loops,
//! calls through tables, computed gotos, `setjmp`, a signal, threads), builds it several
//! ways, rewrites every build and compares what the original and the rewritten program
//! do. The nightly checks run it over other programs every night. Here a small sample
//! that is always the same goes through it with the build under test, and the check is
//! checked itself: it has to notice a rewrite that changes what a program does, and one
//! that fails.
//!
//! The programs are for the system and the processor the test runs on: ELF files on
//! Linux, Mach-O files on macOS (there also for x86-64, where such a program runs).

#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use common::*;
use std::path::{Path, PathBuf};
use std::process::Command;

/// What the check needs here. (On macOS the compiler is clang, and `nm` comes with it.)
#[cfg(target_os = "macos")]
const TOOLS: [&str; 2] = ["python3", "clang"];
#[cfg(not(target_os = "macos"))]
const TOOLS: [&str; 3] = ["python3", "gcc", "nm"];

/// What the check says about `count` programs from the seed `first` on, two builds each,
/// with `rewriter` in the place of truant: its exit status, and its lines. What differs
/// is kept in `kept`.
fn differential(
    rewriter: &Path,
    first: u32,
    count: u32,
    kept: &Path,
) -> (Option<i32>, Vec<String>) {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/audit/checks/differential.py");
    let out = Command::new("python3")
        .arg("-I")
        .arg(script)
        .arg(rewriter)
        .args([first.to_string(), count.to_string(), "2".to_string()])
        .env("DIFF_OUT", kept)
        .output()
        .expect("python3");
    let lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert!(
        !lines.is_empty(),
        "the check says nothing: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code(), lines)
}

/// How many builds the last line of the check counts under `verdict`.
fn counted(lines: &[String], verdict: &str) -> usize {
    let words: Vec<&str> = lines.last().map_or("", String::as_str).split(' ').collect();
    words
        .chunks(2)
        .find(|pair| pair[0] == verdict)
        .and_then(|pair| pair.get(1)?.parse().ok())
        .unwrap_or(0)
}

/// A program for the place of truant: a shell script that is called as truant is
/// (`INPUT -o OUTPUT ...`).
fn stand_in(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

#[test]
fn programs_made_at_random_behave_alike_after_a_rewrite() {
    if !require_tools(&TOOLS) {
        return;
    }
    let dir = test_dir();
    let (status, lines) = differential(Path::new(env!("CARGO_BIN_EXE_truant")), 1, 2, dir.path());
    let said = lines.join("\n");
    if counted(&lines, "OK") == 0 && counted(&lines, "SKIP") > 0 && status == Some(0) {
        eprintln!("SKIP: none of the builds of the sample links here:\n{said}");
        return;
    }
    assert_eq!(status, Some(0), "{said}");
    assert!(counted(&lines, "OK") > 0, "{said}");
    // (On Linux the first build of each of the two programs is one with symbols that is
    // linked dynamically, whichever of the compilers are installed; on macOS every build
    // has the name of `main` at least.)
    assert!(counted(&lines, "OK-HOOKED") > 0, "{said}");
    for verdict in ["MISMATCH", "REWRITE-FAIL", "GENERATOR"] {
        assert_eq!(counted(&lines, verdict), 0, "{said}");
    }
    // Nothing differs, so nothing is kept.
    let kept: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
    assert!(kept.is_empty(), "{kept:?}");
}

#[test]
fn the_check_notices_a_program_that_was_changed_and_a_rewrite_that_fails() {
    if !require_tools(&TOOLS) {
        return;
    }
    let dir = test_dir();
    let tools = dir.path().join("tools");
    std::fs::create_dir(&tools).unwrap();

    // A rewrite after which the program prints something else.
    let changes = stand_in(
        &tools,
        "changes",
        "printf '#!/bin/sh\\necho something else\\n' > \"$3\" && chmod +x \"$3\"",
    );
    let kept = dir.path().join("changed");
    let (status, lines) = differential(&changes, 1, 1, &kept);
    let said = lines.join("\n");
    if counted(&lines, "MISMATCH") == 0 && counted(&lines, "SKIP") > 0 {
        eprintln!("SKIP: none of the builds of the sample links here:\n{said}");
        return;
    }
    assert_eq!(status, Some(1), "{said}");
    assert!(counted(&lines, "MISMATCH") > 0, "{said}");
    assert_eq!(counted(&lines, "OK"), 0, "{said}");
    assert!(
        lines.iter().any(|line| line.starts_with("MISMATCH 1-")),
        "{said}"
    );
    // The case is kept: the source, how it was built, and what the two programs did.
    let case = std::fs::read_dir(&kept)
        .unwrap()
        .next()
        .expect("a case that is kept")
        .unwrap()
        .path();
    for file in ["p.c", "how.txt", "want.txt", "got.txt"] {
        assert!(case.join(file).is_file(), "{file} of {}", case.display());
    }
    let got = std::fs::read_to_string(case.join("got.txt")).unwrap();
    assert!(got.contains("something else"), "{got}");

    // A rewrite that leaves the program as it is, and changes it when it is given hooks.
    let hooked = stand_in(
        &tools,
        "hooked",
        "case \" $* \" in\n\
         *\" --dry-run \"*) exit 0 ;;\n\
         *\" --hooks \"*) printf '#!/bin/sh\\necho something else\\n' > \"$3\" && chmod +x \"$3\" ;;\n\
         *) cp \"$1\" \"$3\" ;;\n\
         esac",
    );
    let (status, lines) = differential(&hooked, 1, 1, &dir.path().join("hooked"));
    let said = lines.join("\n");
    assert_eq!(status, Some(1), "{said}");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("MISMATCH 1-") && line.contains(" hooks: ")),
        "{said}"
    );

    // A rewrite that fails, with a reason.
    let fails = stand_in(
        &tools,
        "fails",
        "echo 'error: no room for a patch' >&2; exit 1",
    );
    let (status, lines) = differential(&fails, 1, 1, &dir.path().join("failed"));
    let said = lines.join("\n");
    assert_eq!(status, Some(1), "{said}");
    assert!(counted(&lines, "REWRITE-FAIL") > 0, "{said}");
    assert_eq!(counted(&lines, "OK"), 0, "{said}");
    assert!(
        lines.iter().any(|line| line.starts_with("REWRITE-FAIL 1-")
            && line.ends_with("error: no room for a patch")),
        "{said}"
    );
}
