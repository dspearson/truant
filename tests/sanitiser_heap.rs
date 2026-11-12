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

// ---------------------------------------------------------------------------------------
// C3: the quarantine of freed blocks is bounded
// ---------------------------------------------------------------------------------------

const CHURN: &str = include_str!("fixtures/sanitiser_churn.c");
const QUARANTINE: &str = include_str!("fixtures/sanitiser_quarantine.c");

/// One "mid" or "end" line of the churn program.
#[derive(Debug)]
struct Snapshot {
    rss_kb: i64,
    vsize_kb: i64,
    maps: i64,
}

fn snapshot(stdout: &str, name: &str) -> Snapshot {
    let line = stdout
        .lines()
        .find(|l| l.starts_with(name))
        .unwrap_or_else(|| panic!("no {name} line in {stdout:?}"));
    let field = |key: &str| -> i64 {
        line.split_whitespace()
            .find_map(|w| w.strip_prefix(key))
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("no {key} in {line:?}"))
    };
    Snapshot {
        rss_kb: field("rss_kb="),
        vsize_kb: field("vsize_kb="),
        maps: field("maps="),
    }
}

#[test]
fn churning_allocations_keep_memory_and_mappings_flat() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let bin = compile_bin_flags(dir.path(), "churn", CHURN, &["-O0"]);
    let lib = preload_lib(dir.path());

    // 150000 blocks of 100 bytes, 16 of them live at a time. Without a bound every freed
    // block stays mapped: 2 pages of address space and one resident page each, 1.2 GB of
    // address space and 600 MB resident at the end, and a mapping per freed block.
    let got = run_preloaded(&bin, &lib, &["150000", "100", "16"]);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    let stdout = String::from_utf8_lossy(&got.stdout);
    let mid = snapshot(&stdout, "mid");
    let end = snapshot(&stdout, "end");

    // By the "mid" line (30000 blocks in) the quarantine is full; from there on nothing grows.
    assert!(
        end.rss_kb <= mid.rss_kb + 4096,
        "resident memory keeps growing: {mid:?} -> {end:?}"
    );
    assert!(
        end.vsize_kb <= mid.vsize_kb + 4096,
        "address space keeps growing: {mid:?} -> {end:?}"
    );
    assert!(
        end.maps <= mid.maps + 64,
        "the number of mappings keeps growing: {mid:?} -> {end:?}"
    );
    // And the plateau itself is modest: 4096 quarantined blocks of 2 pages (plus the live ones).
    assert!(end.maps < 12_000, "too many mappings at the end: {end:?}");
    assert!(
        end.vsize_kb < 128 * 1024,
        "too much address space at the end: {end:?}"
    );
}

/// Run the quarantine program (`count` blocks of `size` bytes, the last one `last_size`) and
/// return its verdict string, one character per block: M = still mapped, - = gone.
fn quarantine_verdict_with_last(
    count: usize,
    size: usize,
    last_size: usize,
    env: &[(&str, &str)],
) -> String {
    let dir = test_dir();
    let bin = compile_bin_flags(dir.path(), "quarantine", QUARANTINE, &["-O0"]);
    let lib = preload_lib(dir.path());
    let (count, size, last_size) = (count.to_string(), size.to_string(), last_size.to_string());
    let got = run_preloaded_env(&bin, &lib, &[&count, &size, &last_size], env);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    String::from_utf8_lossy(&got.stdout).trim_end().to_string()
}

fn quarantine_verdict(count: usize, size: usize, env: &[(&str, &str)]) -> String {
    quarantine_verdict_with_last(count, size, size, env)
}

#[test]
fn recently_freed_blocks_stay_in_the_quarantine_by_default() {
    if !require_tools(&["gcc"]) {
        return;
    }
    assert_eq!(quarantine_verdict(20, 100, &[]), "M".repeat(20));
}

#[test]
fn the_oldest_freed_blocks_are_unmapped_when_the_entry_limit_is_reached() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let got = quarantine_verdict(20, 100, &[("TRUANT_HEAP_SAN_QUARANTINE_ENTRIES", "4")]);
    assert_eq!(got, format!("{}{}", "-".repeat(16), "M".repeat(4)));
}

#[test]
fn the_oldest_freed_blocks_are_unmapped_when_the_byte_limit_is_reached() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // Blocks of 1 MiB map 258 pages each; 2560 KiB holds two of them but not three.
    let got = quarantine_verdict(6, 1 << 20, &[("TRUANT_HEAP_SAN_QUARANTINE_BYTES", "2560K")]);
    assert_eq!(got, "----MM");
}

#[test]
fn a_block_larger_than_the_byte_limit_is_released_without_flushing_the_others() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // Five 100-byte blocks map 8 KiB each, 40 KiB in all, which fits in 64 KiB. The sixth
    // block is 1 MiB: bigger than the whole quarantine, so it is unmapped at once, and the
    // five small ones stay.
    let got = quarantine_verdict_with_last(
        6,
        100,
        1 << 20,
        &[("TRUANT_HEAP_SAN_QUARANTINE_BYTES", "64K")],
    );
    assert_eq!(got, "MMMMM-");
}

#[test]
fn a_limit_below_the_size_of_one_block_holds_nothing() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // A 100-byte block maps 8192 bytes.
    let got = quarantine_verdict(3, 100, &[("TRUANT_HEAP_SAN_QUARANTINE_BYTES", "4096")]);
    assert_eq!(got, "---");
}

#[test]
fn zero_entries_release_every_block_at_once() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let got = quarantine_verdict(5, 100, &[("TRUANT_HEAP_SAN_QUARANTINE_ENTRIES", "0")]);
    assert_eq!(got, "-----");
}

#[test]
fn a_use_after_free_is_still_caught_with_the_quarantine_in_place() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // The block that was freed last is in the quarantine, whatever the limits are.
    let src = r#"
#include <stdlib.h>
#include <string.h>
int main(void) {
    for (int i = 0; i < 50; i++) {
        char *p = malloc(64);
        memset(p, 1, 64);
        free(p);
        if (i == 49)
            p[0] = 'X'; /* the newest freed block */
    }
    return 0;
}
"#;
    let dir = test_dir();
    let bin = compile_bin_flags(dir.path(), "uaf", src, &["-O0"]);
    let lib = preload_lib(dir.path());
    let got = run_preloaded_env(
        &bin,
        &lib,
        &[],
        &[("TRUANT_HEAP_SAN_QUARANTINE_ENTRIES", "3")],
    );
    assert_eq!(got.signal, Some(11), "{}", got.describe());
}

// ---------------------------------------------------------------------------------------
// C4: the other allocation functions, and blocks the library did not allocate
// ---------------------------------------------------------------------------------------

const INTERPOSERS: &str = include_str!("fixtures/sanitiser_interposers.c");

#[test]
fn every_allocation_function_is_covered_and_foreign_blocks_keep_their_data() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let got = build_and_run("interposers", INTERPOSERS, &[]);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    let stdout = String::from_utf8_lossy(&got.stdout);
    // "foreign ok" proves the foreign-block checks ran (they skip when libc.so.6 is missing).
    assert_eq!(stdout, "foreign ok\nOK\n", "{}", got.describe());
}

#[test]
fn overflowing_a_valloc_pvalloc_or_reallocarray_block_is_reported() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let bin = compile_bin_flags(dir.path(), "interposers", INTERPOSERS, &["-O0"]);
    let lib = preload_lib(dir.path());
    for (function, size) in [
        ("valloc", 100),
        ("valloc", 4096),
        ("pvalloc", 100),
        ("pvalloc", 4096),
        ("pvalloc", 5000),
        ("reallocarray", 100),
        ("reallocarray", 16),
    ] {
        let size_arg = size.to_string();
        let got = run_preloaded(&bin, &lib, &[function, &size_arg]);
        assert_eq!(
            got.code,
            Some(CRASHED),
            "an overflow of {function}({size}) went unnoticed: {}",
            got.describe()
        );
    }
}

// ---------------------------------------------------------------------------------------
// C5: aligned allocation (posix_memalign, aligned_alloc, memalign), and a guard page that
// cannot be protected
// ---------------------------------------------------------------------------------------

const ALIGNED: &str = include_str!("fixtures/sanitiser_aligned.c");
const NOGUARD: &str = include_str!("fixtures/sanitiser_noguard.c");

#[test]
fn aligned_allocation_validates_its_arguments_and_returns_what_posix_says() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let got = build_and_run("aligned", ALIGNED, &[]);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    assert_eq!(
        String::from_utf8_lossy(&got.stdout),
        "OK\n",
        "{}",
        got.describe()
    );
}

/// Overflowing an aligned block by one byte is reported, whatever the alignment; writing
/// exactly the requested size is not.
#[test]
fn aligned_blocks_are_guarded_like_the_others() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let bin = compile_bin_flags(dir.path(), "aligned", ALIGNED, &["-O0"]);
    let lib = preload_lib(dir.path());
    for function in ["posix_memalign", "aligned_alloc", "memalign"] {
        for alignment in [16usize, 32, 64, 256, 4096, 65536] {
            for size in [1usize, 15, 16, 17, 100, 4095, 4096, 5000] {
                let (a, s) = (alignment.to_string(), size.to_string());
                let got = run_preloaded(&bin, &lib, &[function, &a, &s, "1"]);
                assert_eq!(
                    got.code,
                    Some(CRASHED),
                    "an overflow of {function}({alignment}, {size}) went unnoticed: {}",
                    got.describe()
                );
                let got = run_preloaded(&bin, &lib, &[function, &a, &s, "0"]);
                assert!(
                    got.code == Some(0) && got.stdout == b"SURVIVED\n" && got.stderr.is_empty(),
                    "a correct use of {function}({alignment}, {size}) was disturbed: {}",
                    got.describe()
                );
            }
        }
    }
}

/// The library asks the system for the page size. A program that says its pages are 16 KiB
/// (as on some arm64 kernels) must get valloc blocks aligned to 16 KiB, and the guard page
/// that ends a block has to follow that size too. (The kernel here still has 4 KiB pages,
/// so this only shows that the number is not hard-coded.)
#[test]
fn the_page_size_comes_from_the_system() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let bin = compile_bin_flags(
        dir.path(),
        "aligned16k",
        ALIGNED,
        &["-O0", "-rdynamic", "-DFAKE_PAGE_SIZE=16384"],
    );
    let lib = preload_lib(dir.path());
    let got = run_preloaded(&bin, &lib, &[]);
    assert_eq!(got.code, Some(0), "{}", got.describe());
    assert_eq!(
        String::from_utf8_lossy(&got.stdout),
        "OK\n",
        "{}",
        got.describe()
    );
    for (function, alignment, size) in [
        ("posix_memalign", "64", "100"),
        ("posix_memalign", "16", "16384"),
        ("memalign", "16", "16"),
    ] {
        let got = run_preloaded(&bin, &lib, &[function, alignment, size, "1"]);
        assert_eq!(
            got.code,
            Some(CRASHED),
            "an overflow of {function}({alignment}, {size}) went unnoticed: {}",
            got.describe()
        );
    }
}

const FORK_LOCK: &str = include_str!("fixtures/sanitiser_fork_lock.c");

/// A fork while another thread is inside `free` must not leave the quarantine's lock held in
/// the child. The handlers that take the lock around a fork were registered through a weak
/// reference to `pthread_atfork`, which only resolves where libc.so exports a compatibility
/// symbol of that name: on x86-64, not on AArch64. There the handlers were never registered
/// and the child's next `free` never returned.
#[test]
fn a_fork_while_another_thread_frees_does_not_leave_the_child_stuck() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let bin = compile_bin_flags(dir.path(), "fork_lock", FORK_LOCK, &["-O0", "-pthread"]);
    let lib = preload_lib(dir.path());
    // A quarantine of four blocks: every free unmaps an old block while it holds the lock.
    let got = run_preloaded_env(
        &bin,
        &lib,
        &[],
        &[("TRUANT_HEAP_SAN_QUARANTINE_ENTRIES", "4")],
    );
    assert_eq!(got.code, Some(0), "{}", got.describe());
    let stdout = String::from_utf8_lossy(&got.stdout);
    assert!(
        stdout.contains("DONE 0"),
        "a forked child never finished: {}",
        got.describe()
    );
}

/// Exit status of the no-guard program when the system does not let it install a seccomp
/// filter.
const NO_SECCOMP: i32 = 77;

#[test]
fn a_guard_page_that_cannot_be_protected_aborts_with_a_message() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let got = build_and_run("noguard", NOGUARD, &[]);
    if got.code == Some(NO_SECCOMP) {
        eprintln!("SKIP: this system does not allow a seccomp filter");
        return;
    }
    assert_eq!(got.signal, Some(6), "{}", got.describe());
    let stderr = String::from_utf8_lossy(&got.stderr);
    assert!(
        stderr.contains("cannot protect the guard page") && stderr.contains("mprotect failed"),
        "no explanation: {}",
        got.describe()
    );
    // The block before the failure was fine; the program did not carry on.
    assert_eq!(got.stdout, b"before\n", "{}", got.describe());
}
