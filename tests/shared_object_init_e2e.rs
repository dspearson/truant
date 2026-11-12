//! The init code of a rewritten shared object finds the coverage bitmap through
//! /proc/self/environ, reading it in 8 KiB chunks. The variable can be anywhere in it,
//! including across the boundary between two reads, and the id must still be found.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use common::*;

const LIBRARY: &str = r#"
int work(int x)
{
    int s = 0;
    for (int i = 0; i < x; i++) {
        if (i % 3 == 0)
            s += i;
        else
            s -= 1;
    }
    return s;
}
"#;

const HOST: &str = r#"
#include <dlfcn.h>
#include <stdio.h>

int main(int argc, char **argv)
{
    (void)argc;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    int (*work)(int) = (int (*)(int))dlsym(lib, "work");
    if (!work)
        return 3;
    return work(10) == 12345 ? 1 : 0;
}
"#;

/// Run the host against `library` in an environment where `__AFL_SHM_ID` starts at byte
/// `offset` of /proc/self/environ, followed by `tail` more bytes of other variables, and
/// return the number of edges that were recorded.
fn edges_with_variable_at(host: &Path, library: &Path, offset: usize, tail: usize) -> usize {
    // The environment is "A_PAD=<padding>\0__AFL_SHM_ID=<id>\0Z_TAIL=<tail>\0" (sorted by name).
    const BEFORE: usize = "A_PAD=".len() + 1;
    assert!(offset == 0 || offset >= BEFORE);
    let shm = Shm::new();
    let mut cmd = Command::new(host);
    cmd.arg(library).env_clear();
    if offset > 0 {
        cmd.env("A_PAD", "x".repeat(offset - BEFORE));
    }
    cmd.env("__AFL_SHM_ID", shm.id().to_string());
    if tail > 0 {
        cmd.env("Z_TAIL", "y".repeat(tail));
    }
    let out = run_command_with_limit(cmd, Duration::from_secs(10));
    assert!(!out.timed_out, "offset {offset}: hung");
    assert_eq!(out.code, Some(0), "offset {offset}: {}", out.describe());
    shm.edges()
}

fn build() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let dir = test_dir();
    let library = compile_so(dir.path(), "libwork", LIBRARY);
    let host = compile_bin_flags(dir.path(), "host", HOST, &["-ldl"]);
    let rewritten = dir.path().join("libwork.rewritten.so");
    rewrite_coverage(&library, &rewritten);
    (dir, host, rewritten)
}

#[test]
fn the_bitmap_is_found_wherever_the_variable_sits_in_a_small_environment() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (_dir, host, library) = build();
    assert!(edges_with_variable_at(&host, &library, 0, 0) > 0);
    assert!(edges_with_variable_at(&host, &library, 100, 0) > 0);
    assert!(edges_with_variable_at(&host, &library, 0, 30) > 0);
    assert!(edges_with_variable_at(&host, &library, 100, 3) > 0);
}

#[test]
fn the_bitmap_is_found_when_the_variable_straddles_a_read_boundary() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (_dir, host, library) = build();
    // The init code reads 8192 bytes at a time. Put the start of the variable at every
    // offset from well before the boundary to just after it: the 13-byte prefix, the
    // digits and the terminator are cut at every possible place. Several used to be lost.
    // Once with nothing after the variable, once with more variables behind it.
    for tail in [0, 40] {
        let missed: Vec<usize> = (8192 - 40..=8192 + 10)
            .filter(|&offset| edges_with_variable_at(&host, &library, offset, tail) == 0)
            .collect();
        assert!(
            missed.is_empty(),
            "no coverage when the variable starts at offsets {missed:?} (tail {tail})"
        );
    }
}

#[test]
fn the_bitmap_is_found_deep_into_a_large_environment() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (_dir, host, library) = build();
    for offset in [8192 * 2 - 5, 8192 * 3 + 1, 50_000, 120_000] {
        assert!(
            edges_with_variable_at(&host, &library, offset, 25) > 0,
            "variable at offset {offset}"
        );
    }
}

#[test]
fn without_the_variable_the_library_still_loads_and_runs() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (_dir, host, library) = build();
    // An empty environment, one of exactly the prefix length, and one longer than a read.
    for pad in [None, Some(0), Some(5), Some(8192), Some(30_000)] {
        let mut cmd = Command::new(&host);
        cmd.arg(&library).env_clear();
        if let Some(len) = pad {
            cmd.env("A_PAD", "x".repeat(len));
        }
        let out = run_command_with_limit(cmd, Duration::from_secs(10));
        assert!(!out.timed_out, "pad {pad:?}: hung");
        assert_eq!(out.code, Some(0), "pad {pad:?}: {}", out.describe());
    }
}
