//! `--validate` rewrites a binary, runs it once and counts the coverage edges it recorded.
//!
//! The run used to have no time limit, so a binary that waits for something (input, a
//! connection, a lock) kept `--validate` waiting for ever, and the shared-memory segment
//! holding the bitmap was only removed on the paths that reached the end of the function.

#![cfg(all(
    feature = "coverage",
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use common::*;

/// A program that does a little work (so there are edges to count), records the shared-memory
/// id it was given and its own name, and then does `@END@`.
const FIXTURE: &str = r#"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <unistd.h>

static int work(int n) {
    int s = 0;
    for (int i = 0; i < n; i++) {
        if (i & 1) s += i; else s -= 1;
    }
    return s;
}

int main(int argc, char **argv) {
    (void)argv;
    prctl(PR_SET_NAME, "@NAME@", 0, 0, 0);
    const char *id = getenv("__AFL_SHM_ID");
    FILE *f = fopen("@ID_FILE@", "w");
    if (f) { fprintf(f, "%s\n", id ? id : ""); fclose(f); }
    int r = work(argc + 20);
    @END@
    return r == 12345;
}
"#;

/// Compile the fixture. The binary's process name is unique to the test (`name`), so that
/// the test can tell whether it is still running.
fn fixture(dir: &Path, name: &str, id_file: &Path, end: &str) -> std::path::PathBuf {
    let source = FIXTURE
        .replace("@NAME@", name)
        .replace("@ID_FILE@", &id_file.display().to_string())
        .replace("@END@", end);
    compile_bin_flags(dir, name, &source, &["-O1", "-no-pie"])
}

fn process_is_running(name: &str) -> bool {
    std::fs::read_dir("/proc")
        .unwrap()
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .bytes()
                .all(|b| b.is_ascii_digit())
        })
        .any(|entry| {
            std::fs::read_to_string(entry.path().join("comm"))
                .is_ok_and(|comm| comm.trim_end() == name)
        })
}

/// The shared-memory id the binary was given, as it wrote it down.
fn recorded_segment_id(id_file: &Path) -> i64 {
    std::fs::read_to_string(id_file)
        .unwrap_or_else(|e| panic!("the binary never recorded its segment id: {e}"))
        .trim()
        .parse()
        .expect("__AFL_SHM_ID was not a number")
}

fn assert_segment_removed(id_file: &Path) {
    let id = recorded_segment_id(id_file);
    let Ok(table) = std::fs::read_to_string("/proc/sysvipc/shm") else {
        eprintln!("cannot read /proc/sysvipc/shm: not checking that segment {id} is gone");
        return;
    };
    let exists = table.lines().skip(1).any(|line| {
        line.split_whitespace()
            .nth(1)
            .and_then(|f| f.parse::<i64>().ok())
            == Some(id)
    });
    assert!(!exists, "shared-memory segment {id} was leaked");
}

fn validating_config(original: &Path, dir: &Path) -> truant::RewriteConfig {
    let mut config = coverage_config(original, &dir.join("unused"));
    config.validate = true;
    config
}

#[test]
fn a_binary_that_hangs_is_killed_at_the_time_limit() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let name = format!("vh{}", std::process::id());
    let id_file = dir.path().join("segment");
    let original = fixture(dir.path(), &name, &id_file, "for (;;) pause();");

    let started = Instant::now();
    let result = truant::validate_with_timeout(
        &validating_config(&original, dir.path()),
        Duration::from_secs(2),
    )
    .expect("validate failed");
    let took = started.elapsed();

    assert!(result.timed_out, "{result:?}");
    assert!(!result.success, "a hang is not a success: {result:?}");
    assert!(
        result
            .error
            .as_deref()
            .is_some_and(|e| e.contains("still running after 2s")),
        "{result:?}"
    );
    assert!(
        result.edge_count > 0,
        "the edges recorded before the hang are reported: {result:?}"
    );
    assert!(took >= Duration::from_secs(2), "gave up early: {took:?}");
    assert!(
        took < Duration::from_secs(30),
        "took far too long: {took:?}"
    );
    assert!(
        !process_is_running(&name),
        "the hung binary was left running"
    );
    assert_segment_removed(&id_file);
}

#[test]
fn the_segment_is_removed_whether_the_binary_exits_or_crashes() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for (mode, end, crashes) in [("exit", "", false), ("crash", "abort();", true)] {
        let dir = test_dir();
        let name = format!("v{}{}", &mode[..2], std::process::id());
        let id_file = dir.path().join("segment");
        let original = fixture(dir.path(), &name, &id_file, end);

        let result = truant::validate(&validating_config(&original, dir.path()))
            .unwrap_or_else(|e| panic!("{mode}: validate failed: {e:#}"));

        assert!(!result.timed_out, "{mode}: {result:?}");
        assert!(result.edge_count > 0, "{mode}: {result:?}");
        assert_eq!(result.success, !crashes, "{mode}: {result:?}");
        assert_eq!(
            result
                .error
                .as_deref()
                .is_some_and(|e| e.contains("signal 6")),
            crashes,
            "{mode}: {result:?}"
        );
        assert_segment_removed(&id_file);
    }
}

/// A program with a handler from a library. The validation run starts the rewritten
/// program as it is, and the loader brings the companion library in with it. Nothing put
/// the companion into that run before: the first hook called address 0, and the verdict
/// was that the program crashes on trivial input.
#[test]
fn a_program_with_a_handler_from_a_library_is_validated() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let name = format!("vl{}", std::process::id());
    let id_file = dir.path().join("segment");
    let original = fixture(dir.path(), &name, &id_file, "");
    let seen = dir.path().join("seen");
    let handler = compile_so(
        dir.path(),
        "handler",
        &format!(
            "#include <stdio.h>\nvoid on_main(void *ctx) {{\n    (void)ctx;\n    FILE *f = fopen(\"{}\", \"a\");\n    if (f) {{ fputs(\"h\", f); fclose(f); }}\n}}\n",
            seen.display()
        ),
    );
    let hooks = write_hooks(
        dir.path(),
        "h",
        &format!(
            "[hooks]\nlibrary = \"{}\"\n\n[[hook]]\ntarget = \"main\"\nmode = \"pre\"\nhandler = \"on_main\"\n",
            handler.display()
        ),
    );
    let mut config = validating_config(&original, dir.path());
    config.hooks = Some(hooks);

    let result = truant::validate(&config).expect("validate failed");
    assert!(result.success, "{result:?}");
    assert!(result.edge_count > 0, "{result:?}");
    assert_eq!(
        std::fs::read_to_string(&seen).unwrap_or_default(),
        "h",
        "the handler ran in the validation run"
    );
    assert_segment_removed(&id_file);
}

fn truant() -> Command {
    Command::new(env!("CARGO_BIN_EXE_truant"))
}

#[test]
fn the_command_line_reports_a_timeout_and_accepts_a_limit() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let name = format!("vc{}", std::process::id());
    let hangs = fixture(
        dir.path(),
        &name,
        &dir.path().join("segment"),
        "for (;;) pause();",
    );

    let started = Instant::now();
    let out = truant()
        .arg(&hangs)
        .args(["--validate", "--validate-timeout", "2"])
        .output()
        .unwrap();
    assert!(started.elapsed() < Duration::from_secs(30));
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("validation: FAIL"), "{stderr}");
    assert!(stderr.contains("still running after 2s"), "{stderr}");
    assert!(!process_is_running(&name));

    // A program that finishes passes, and the limit does not get in its way.
    let finishes = fixture(
        dir.path(),
        &format!("vd{}", std::process::id()),
        &dir.path().join("segment2"),
        "",
    );
    let out = truant()
        .arg(&finishes)
        .args(["--validate", "--validate-timeout", "60"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("validation: PASS"),
        "{out:?}"
    );

    // A limit of zero seconds could never pass, so it is refused up front.
    let out = truant()
        .arg(&finishes)
        .args(["--validate", "--validate-timeout", "0"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "{out:?}");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("--validate-timeout"),
        "{out:?}"
    );
}

/// A shared library cannot be run. `--validate` started the rewritten library all the same
/// and reported what came of that: "binary exited with signal 11 (may indicate crash on
/// trivial input)".
#[test]
fn validating_a_shared_library_says_that_a_library_cannot_be_run() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let library = compile_bin_flags(
        dir.path(),
        "library",
        "int twice(int n) { return n > 0 ? 2 * n : 0; }\n",
        &["-shared", "-fPIC"],
    );
    let before = std::fs::read_dir(dir.path()).unwrap().count();

    let out = truant().arg(&library).arg("--validate").output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{out:?}");
    assert!(
        stderr.contains("--validate") && stderr.contains("is a shared library"),
        "{stderr}"
    );
    assert!(!stderr.contains("signal"), "the library was run: {stderr}");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), before);

    // The library interface says the same.
    let err = truant::validate(&validating_config(&library, dir.path()))
        .expect_err("a library cannot be validated");
    assert!(err.to_string().contains("is a shared library"), "{err}");
}
