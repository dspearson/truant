//! The LD_PRELOAD sidecar memory sanitiser (`--sidecar-san` on a dynamically linked binary).
//!
//! It wraps the allocator and the memory functions and logs every call to a SysV shared
//! memory ring that a validator reads. These tests build the preload library with
//! `truant::sidecar_preload::generate_sidecar_preload_lib` and run programs under it, first
//! without the shared memory (pass-through mode, which has to be invisible) and then with a
//! ring and a consumer that reads it the way the validator does.

#![cfg(all(target_os = "linux", feature = "coverage"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use common::*;

// The consumer's side of the ring, shared with the unit tests of the macOS variant.
include!("fixtures/sanitiser_ring.rs");
use ring::{Record, Ring, check_stress, consume};

const EARLY_ALLOC: &str = include_str!("fixtures/sanitiser_early_alloc.c");
const RING_PRODUCER: &str = include_str!("fixtures/sanitiser_ring_producer.c");

/// Build the sidecar library into `dir` and return its path.
fn sidecar_lib(dir: &Path) -> PathBuf {
    truant::sidecar_preload::generate_sidecar_preload_lib(&dir.join("prog"), false)
        .expect("the sidecar sanitiser library must compile")
}

/// Run `argv` with `preload` (a LD_PRELOAD value, or None for a plain run).
fn run_with(argv: &[&str], preload: Option<&std::ffi::OsStr>) -> Outcome {
    let mut cmd = Command::new(argv[0]);
    cmd.args(&argv[1..]).stdin(Stdio::null());
    if let Some(p) = preload {
        cmd.env("LD_PRELOAD", p);
    }
    run_command_with_limit(cmd, Duration::from_secs(60))
}

// ---------------------------------------------------------------------------------------
// C7: allocations made before the sanitiser is initialised
// ---------------------------------------------------------------------------------------

#[test]
fn blocks_allocated_before_the_sanitiser_starts_keep_working() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let lib = sidecar_lib(dir.path());
    let probe = compile_so(dir.path(), "early", EARLY_ALLOC);
    let prog = compile_bin(dir.path(), "nothing", "int main(void) { return 0; }\n");

    // The loader runs the constructors of LD_PRELOAD=a:b as b, then a, so the probe's
    // constructor allocates while the sanitiser has not yet looked up the real allocator.
    // The other order is checked too.
    for order in [[&lib, &probe], [&probe, &lib]] {
        let preload = std::env::join_paths(order).unwrap();
        let got = run_with(&[prog.to_str().unwrap()], Some(&preload));
        assert_eq!(got.code, Some(0), "{order:?}: {}", got.describe());
        assert_eq!(
            String::from_utf8_lossy(&got.stdout),
            "early alloc ok\n",
            "{order:?}: {}",
            got.describe()
        );
    }
}

/// grep under the sidecar library aborted with "realloc(): invalid pointer": it calls calloc
/// early, the sanitiser served that from a static buffer, and a later realloc handed the
/// buffer to glibc. Other everyday programs have to behave the same under the library.
#[test]
fn everyday_programs_behave_the_same_under_the_sidecar_library() {
    if !require_tools(&["gcc", "grep", "ls", "sort", "sed", "awk", "find"]) {
        return;
    }
    let dir = test_dir();
    let lib = sidecar_lib(dir.path());
    let data = dir.path().join("data.txt");
    std::fs::write(
        &data,
        "banana 3\napple 10\ncherry 7\nbanana split\ndate 1\n",
    )
    .unwrap();
    let data = data.to_str().unwrap().to_string();
    let dirname = dir.path().to_str().unwrap().to_string();

    let commands: Vec<Vec<&str>> = vec![
        vec!["grep", "-c", "an", &data],
        vec!["grep", "-n", "-e", "banana", "-e", "date", &data],
        vec!["grep", "-E", "^(apple|cherry) [0-9]+$", &data],
        vec!["grep", "-rn", "an", &dirname],
        // No -a: the parent directory is the shared temp dir, which changes between runs.
        vec!["ls", "-l", &dirname],
        vec!["sort", "-k2", "-n", &data],
        vec!["sed", "-n", "s/a/A/gp", &data],
        vec!["awk", "{ n += NF } END { print n }", &data],
        vec!["find", &dirname, "-name", "*.txt"],
    ];
    for argv in &commands {
        let plain = run_with(argv, None);
        let preloaded = run_with(argv, Some(lib.as_os_str()));
        assert_eq!(
            (plain.code, plain.signal, &plain.stdout, &plain.stderr),
            (
                preloaded.code,
                preloaded.signal,
                &preloaded.stdout,
                &preloaded.stderr
            ),
            "`{}` behaves differently under the sidecar library\n--- plain:\n{}\n--- preloaded:\n{}",
            argv.join(" "),
            plain.describe(),
            preloaded.describe()
        );
    }
}

// ---------------------------------------------------------------------------------------
// The ring: a program under the library with a consumer reading the shared memory
// ---------------------------------------------------------------------------------------

/// Run `prog` with `args` under the sidecar library `lib` and a new ring that a consumer
/// thread reads while the program runs. Returns how the program ended, the records it logged
/// (in the order the ring delivered them), and the ring itself, for its final head.
fn run_with_ring(
    prog: &Path,
    lib: &Path,
    args: &[String],
    slow: bool,
) -> (Outcome, Vec<Record>, Ring) {
    let ring = Ring::new();
    let finished = AtomicBool::new(false);
    let (got, records) = std::thread::scope(|scope| {
        let consumer = scope.spawn(|| consume(&ring, &finished, slow));
        let mut cmd = Command::new(prog);
        cmd.args(args)
            .stdin(Stdio::null())
            .env("LD_PRELOAD", lib)
            .env("__TRUANT_SIDECAR_SHM_ID", ring.id().to_string());
        let got = run_command_with_limit(cmd, Duration::from_secs(300));
        finished.store(true, Ordering::Release);
        (got, consumer.join().expect("the consumer panicked"))
    });
    (got, records, ring)
}

// ---------------------------------------------------------------------------------------
// C6: the ring buffer, written by many threads and read by one consumer
// ---------------------------------------------------------------------------------------

/// Run `threads` producer threads of `calls` calls each under the sidecar library, with a
/// consumer reading the ring at the same time, and check what arrives.
fn ring_stress(threads: usize, calls: usize, slow: bool) {
    let dir = test_dir();
    let lib = sidecar_lib(dir.path());
    let prog = compile_bin_flags(
        dir.path(),
        "ring_producer",
        RING_PRODUCER,
        &["-O1", "-pthread"],
    );
    let args = [threads.to_string(), calls.to_string()];
    let (got, records, ring) = run_with_ring(&prog, &lib, &args, slow);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    let stdout = String::from_utf8_lossy(&got.stdout);
    assert!(stdout.ends_with("DONE\n"), "{}", got.describe());
    let head = ring.head().load(Ordering::Relaxed);
    check_stress(&stdout, &records, head, threads, calls);
    // The records went through the ring many times over.
    assert!(head > ring::RING_SLOTS * 10, "the ring was hardly used");
}

#[test]
fn many_producers_deliver_every_record_intact_and_in_order() {
    if !require_tools(&["gcc"]) {
        return;
    }
    ring_stress(8, 60_000, false);
}

/// The consumer stops now and then, so the ring is full and the producers wait for space.
#[test]
fn producers_wait_for_a_full_ring_without_overwriting_unread_records() {
    if !require_tools(&["gcc"]) {
        return;
    }
    ring_stress(8, 30_000, true);
}

// ---------------------------------------------------------------------------------------
// C8: a forked child, and what is logged for realloc
// ---------------------------------------------------------------------------------------

const FORK: &str = include_str!("fixtures/sanitiser_fork.c");
const REALLOC_LOG: &str = include_str!("fixtures/sanitiser_realloc_log.c");

/// Build `src`, run it under the sidecar library with a ring, and return what it printed and
/// the records it logged.
fn run_logged(name: &str, src: &str) -> (String, Vec<Record>) {
    let dir = test_dir();
    let lib = sidecar_lib(dir.path());
    let prog = compile_bin_flags(dir.path(), name, src, &["-O1"]);
    let (got, records, _ring) = run_with_ring(&prog, &lib, &[], false);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    let stdout = String::from_utf8_lossy(&got.stdout).into_owned();
    assert!(stdout.ends_with("DONE\n"), "{}", got.describe());
    (stdout, records)
}

/// A child made by fork shares the ring mapping with its parent. Its records would be taken
/// for the parent's, so it must not write any.
#[test]
fn a_forked_child_stops_logging_to_the_ring() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (stdout, records) = run_logged("fork", FORK);
    ring::check_fork(&stdout, &records);
}

/// A realloc that failed left the old block alone; logging it as a move to NULL made the
/// validator think the block was freed.
#[test]
fn realloc_is_logged_after_it_has_succeeded_with_the_old_and_the_new_pointer() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (stdout, records) = run_logged("realloc_log", REALLOC_LOG);
    ring::check_realloc_log(&stdout, &records);
}
