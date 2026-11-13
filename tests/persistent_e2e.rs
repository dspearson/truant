//! Persistent mode and the forkserver, driven the way afl-fuzz drives them (see
//! `common::afl`), and run by hand the way a user checks a build.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use common::*;

const TARGET: &str = include_str!("fixtures/persistent_target.c");
const LINKS: [&str; 2] = ["-pie", "-no-pie"];

struct Built {
    original: PathBuf,
    rewritten: PathBuf,
}

/// Compile the target and rewrite it with `fuzz_one` as the persistent function.
fn build(dir: &Path, link: &str, count: u32, forkserver: bool, defer: bool) -> Built {
    let original = compile_bin_flags(dir, "target", TARGET, &["-O1", link]);
    let addr = find_symbol_va(&original, "fuzz_one").expect("symbol fuzz_one");
    let rewritten = dir.join("target.rewritten");
    let mut config = coverage_config(&original, &rewritten);
    config.forkserver = forkserver;
    config.persistent_addr = Some(addr);
    config.persistent_count = count;
    config.defer = defer;
    truant::rewrite(&config).expect("persistent rewrite failed");
    Built {
        original,
        rewritten,
    }
}

fn start_server(binary: &Path) -> (ForkServer, std::fs::File) {
    let out = tempfile::tempfile().unwrap();
    let server = ForkServer::start(Command::new(binary), Some(out.try_clone().unwrap()));
    (server, out)
}

fn contents(file: &mut std::fs::File) -> String {
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut text = String::new();
    file.read_to_string(&mut text).unwrap();
    text
}

/// Every way the forkserver and the persistent entry can be combined.
const SETUPS: [(bool, bool); 2] = [(true, true), (true, false)];

#[test]
fn run_by_hand_a_persistent_binary_executes_once_and_exits() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // Without a fuzzer there is nobody to resume it: it used to stop itself and hang.
    for link in LINKS {
        for (forkserver, defer) in [(true, true), (true, false), (false, false)] {
            let dir = test_dir();
            let b = build(dir.path(), link, 1000, forkserver, defer);
            let want = run_capture_with_limit(&b.original, &[], Duration::from_secs(10));
            let got = run_capture_with_limit(&b.rewritten, &[], Duration::from_secs(10));
            assert!(
                !got.timed_out,
                "{link} forkserver={forkserver} defer={defer}: hung\n{}",
                got.describe()
            );
            assert_eq!(
                (got.code, &got.stdout, &got.stderr),
                (want.code, &want.stdout, &want.stderr),
                "{link} forkserver={forkserver} defer={defer}"
            );
        }
    }
}

#[test]
fn with_a_bitmap_but_no_forkserver_the_binary_runs_once_and_records_coverage() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // What `--validate` does: the bitmap is there, the control pipes are not.
    for (forkserver, defer) in [(true, true), (true, false), (false, false)] {
        let dir = test_dir();
        let b = build(dir.path(), "-no-pie", 1000, forkserver, defer);
        let shm = Shm::new();
        let out = run_with_shm(&b.rewritten, &shm, b"ax", Duration::from_secs(10));
        assert!(
            !out.timed_out,
            "forkserver={forkserver} defer={defer}: hung"
        );
        assert_eq!(out.code, Some(0), "{}", out.describe());
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("done"),
            "{}",
            out.describe()
        );
        assert!(shm.edges() > 0, "no coverage recorded");
    }
}

#[test]
fn a_persistent_child_serves_count_executions_then_a_new_one_starts() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for (forkserver, defer) in SETUPS {
        let dir = test_dir();
        let b = build(dir.path(), "-no-pie", 5, forkserver, defer);
        let (mut server, _out) = start_server(&b.rewritten);
        let runs: Vec<Exec> = (0..11).map(|_| server.run(b"a")).collect();
        let pids: Vec<i32> = runs.iter().map(|r| r.pid).collect();
        let label = format!("forkserver={forkserver} defer={defer} pids={pids:?}");
        assert!(pids[..5].iter().all(|&p| p == pids[0]), "{label}");
        assert_ne!(pids[5], pids[4], "{label}");
        assert!(pids[5..10].iter().all(|&p| p == pids[5]), "{label}");
        assert_ne!(pids[10], pids[9], "{label}");
        assert!(runs.iter().all(|r| r.exit_code() == Some(0)), "{label}");
    }
}

#[test]
fn coverage_is_the_same_for_every_iteration_of_the_same_input() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // The first execution is a fresh process and the rest resume one. They have to record
    // the same edges, or the fuzzer sees noise: stability was 63.6% before.
    for (forkserver, defer) in SETUPS {
        let dir = test_dir();
        let b = build(dir.path(), "-no-pie", 1000, forkserver, defer);
        let (mut server, _out) = start_server(&b.rewritten);
        server.run(b"ax");
        let first = server.shm.snapshot();
        assert!(first.iter().any(|&b| b != 0), "no coverage recorded");
        for n in 1..20 {
            server.run(b"ax");
            let differing = first
                .iter()
                .zip(server.shm.snapshot())
                .filter(|(a, b)| *a != b)
                .count();
            assert_eq!(
                differing, 0,
                "forkserver={forkserver} defer={defer}: execution {n} differs in {differing} map bytes"
            );
        }
        // The map does reflect the input.
        server.run(b"b");
        assert_ne!(server.shm.snapshot(), first);
    }
}

#[test]
fn floating_point_arguments_are_restored_for_every_iteration() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // fuzz_one(2.5) returns 2.5 * 2 + n in xmm0. Starting the next iteration with that
    // value in xmm0 would print scale=5.xx; the registers have to be put back.
    for (forkserver, defer) in SETUPS {
        let dir = test_dir();
        let b = build(dir.path(), "-no-pie", 4, forkserver, defer);
        let (mut server, mut out) = start_server(&b.rewritten);
        for _ in 0..4 {
            server.run(b"a");
        }
        let text = contents(&mut out);
        assert_eq!(
            text,
            "scale=2.50 paths=1\n".repeat(4),
            "forkserver={forkserver} defer={defer}"
        );
    }
}

#[test]
fn a_crash_is_reported_and_the_next_execution_starts_a_new_process() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for (forkserver, defer) in SETUPS {
        let dir = test_dir();
        let b = build(dir.path(), "-no-pie", 1000, forkserver, defer);
        let (mut server, _out) = start_server(&b.rewritten);
        let fine = server.run(b"a");
        let crash = server.run(b"BOOM");
        assert_eq!(crash.signal(), Some(libc::SIGSEGV), "{crash:?}");
        let after = server.run(b"a");
        assert_ne!(after.pid, crash.pid);
        assert_ne!(after.pid, fine.pid);
        assert_eq!(after.exit_code(), Some(0));
    }
}

/// The state letter of a process from /proc, or `None` when it no longer exists.
fn process_state(pid: i32) -> Option<char> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // "pid (name) S ..." where the name may itself contain spaces or parentheses.
    stat.rsplit_once(')')?.1.trim_start().chars().next()
}

#[test]
fn hanging_up_ends_the_forkserver_and_the_child_parked_between_iterations() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for (forkserver, defer) in SETUPS {
        let dir = test_dir();
        let b = build(dir.path(), "-no-pie", 1000, forkserver, defer);
        let (mut server, mut out) = start_server(&b.rewritten);
        let run = server.run(b"a");
        let label = format!("forkserver={forkserver} defer={defer}");
        // After one execution the child is parked, waiting for the next one.
        assert_eq!(process_state(run.pid), Some('T'), "{label}");

        let status = server.hang_up();
        assert!(
            status.success(),
            "{label}: forkserver ended with {status:?}"
        );
        // Nobody is left to resume it, so it has to go away: gone or a zombie, not stopped.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !matches!(process_state(run.pid), None | Some('Z')) {
            assert!(
                std::time::Instant::now() < deadline,
                "{label}: the parked child {} is still around ({:?})",
                run.pid,
                process_state(run.pid)
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        // And the forkserver did not run the target itself on the way out.
        assert_eq!(contents(&mut out), "scale=2.50 paths=1\n", "{label}");
    }
}

#[test]
fn contradictory_persistent_settings_are_refused() {
    let dir = test_dir();
    let output = dir.path().join("out");
    let base = || coverage_config(Path::new("/usr/bin/true"), &output);

    let mut zero = base();
    zero.persistent_addr = Some(0x1000);
    zero.persistent_count = 0;
    let err = truant::rewrite(&zero).expect_err("a count of zero");
    assert!(format!("{err:#}").contains("persistent_count"), "{err:#}");

    let mut no_server = base();
    no_server.persistent_addr = Some(0x1000);
    no_server.defer = true;
    no_server.forkserver = false;
    let err = truant::rewrite(&no_server).expect_err("deferred without a forkserver");
    assert!(format!("{err:#}").contains("forkserver"), "{err:#}");

    let mut no_address = base();
    no_address.defer = true;
    let err = truant::rewrite(&no_address).expect_err("deferred without an address");
    assert!(format!("{err:#}").contains("persistent"), "{err:#}");

    assert!(
        !output.exists(),
        "nothing may be written for a refused config"
    );
}

/// The persistent loop and the forkserver belong to the program that runs, and a library is
/// loaded into it. A shared library was rewritten without either, and the result said
/// "persistent mode: addr=... (deferred forkserver)".
#[test]
fn a_persistent_address_in_a_shared_library_is_refused() {
    let dir = test_dir();
    let library = compile_bin_flags(dir.path(), "library", TARGET, &["-O1", "-shared", "-fPIC"]);
    let addr = find_symbol_va(&library, "fuzz_one").expect("symbol fuzz_one");
    let rewritten = dir.path().join("library.rewritten");

    // The library itself can be rewritten.
    truant::rewrite(&coverage_config(&library, &rewritten)).expect("plain rewrite");
    std::fs::remove_file(&rewritten).unwrap();

    for dry_run in [false, true] {
        let mut config = coverage_config(&library, &rewritten);
        config.persistent_addr = Some(addr);
        config.dry_run = dry_run;
        let err = truant::rewrite(&config)
            .expect_err("a persistent address in a library must be refused")
            .to_string();
        assert!(
            err.contains("not supported for a shared library")
                && err.contains("--persistent-addr")
                && err.contains("program that loads it"),
            "dry_run={dry_run}: {err}"
        );
        assert!(!rewritten.exists(), "dry_run={dry_run}: an output was left");
    }
}

#[test]
fn the_command_line_rejects_counts_that_do_not_fit() {
    // 4294967296 used to wrap to 0 on its way into the u32 field.
    for (bad, names_the_option) in [
        ("0", true),
        ("4294967296", true),
        ("lots", true),
        // clap reads a leading dash as the start of another option.
        ("-1", false),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_truant"))
            .args([
                "/usr/bin/true",
                "-o",
                "/dev/null",
                "--persistent-addr",
                "0x1000",
            ])
            .args(["--persistent-count", bad])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "--persistent-count {bad} was accepted"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        if names_the_option {
            assert!(stderr.contains("persistent-count"), "{bad}: {stderr}");
        }
    }
}

#[test]
fn without_a_forkserver_there_is_no_deferred_forkserver() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), "target", TARGET, &["-O1", "-no-pie"]);
    let addr = find_symbol_va(&original, "fuzz_one").unwrap();
    let run = |extra: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_truant"))
            .arg(&original)
            .arg("-o")
            .arg(dir.path().join("out"))
            .args(["--persistent-addr", &format!("{addr:#x}")])
            .args(extra)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    assert!(run(&[]).contains("(deferred forkserver)"));
    assert!(!run(&["--no-forkserver"]).contains("(deferred forkserver)"));
}

#[cfg(feature = "coverage")]
#[test]
fn validate_runs_a_persistent_binary_instead_of_hanging() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // --validate gives the binary a bitmap and no forkserver. A persistent binary used to
    // stop itself in the first iteration, and the wait for it never ended.
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), "target", TARGET, &["-O1", "-no-pie"]);
    let addr = find_symbol_va(&original, "fuzz_one").unwrap();
    let mut config = coverage_config(&original, &dir.path().join("unused"));
    config.persistent_addr = Some(addr);
    config.validate = true;

    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(truant::validate(&config));
    });
    let result = receiver
        .recv_timeout(Duration::from_secs(60))
        .expect("validate hung: nothing resumes a persistent binary that stops itself")
        .expect("validate failed");
    assert!(result.success, "{result:?}");
    assert!(result.edge_count > 0, "{result:?}");
}
