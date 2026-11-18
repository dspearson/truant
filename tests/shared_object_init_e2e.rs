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

/// Run the host against `library` with a coverage map: the number of edges that were
/// recorded, and what the run wrote to stderr.
fn edges_and_stderr(host: &Path, library: &Path) -> (usize, String) {
    let shm = Shm::new();
    let mut cmd = Command::new(host);
    cmd.arg(library)
        .env_clear()
        .env("__AFL_SHM_ID", shm.id().to_string());
    let out = run_command_with_limit(cmd, Duration::from_secs(10));
    assert!(!out.timed_out, "hung");
    assert_eq!(out.code, Some(0), "{}", out.describe());
    (
        shm.edges(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The section header of the dynamic section points somewhere else than the program
/// header does (here: at nothing, behind the end of the file's contents, and without the
/// flag of a section that is loaded: a header that claims to be loaded and is not where
/// the segments are gets the whole file refused). A loader goes by the program header,
/// and the library loads. The rewrite went by the section header: the address of the
/// init code was written to where that pointed, the entry the loader reads was left as it
/// was, and the library recorded nothing.
#[test]
fn the_init_code_is_entered_in_the_dynamic_section_the_loader_reads() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let library = compile_so(dir.path(), "libwork", LIBRARY);
    let host = compile_bin_flags(dir.path(), "host", HOST, &["-ldl"]);

    let mut image = std::fs::read(&library).unwrap();
    let elf = goblin::elf::Elf::parse(&image).unwrap();
    let index = elf
        .section_headers
        .iter()
        .position(|sh| sh.sh_type == goblin::elf::section_header::SHT_DYNAMIC)
        .expect(".dynamic");
    let header = elf.header.e_shoff as usize + index * 64;
    let elsewhere = image.len();
    const NOTHING: [u8; 512] = [0; 512];
    image.extend_from_slice(&NOTHING);
    // sh_flags is at 8, sh_offset at 24, sh_size at 32.
    image[header + 8..header + 16].copy_from_slice(&0u64.to_le_bytes());
    image[header + 24..header + 32].copy_from_slice(&(elsewhere as u64).to_le_bytes());
    image[header + 32..header + 40].copy_from_slice(&(NOTHING.len() as u64).to_le_bytes());
    let odd = dir.path().join("libodd.so");
    std::fs::write(&odd, &image).unwrap();
    assert_eq!(
        edges_and_stderr(&host, &odd),
        (0, String::new()),
        "it loads"
    );

    let rewritten = dir.path().join("libodd.rewritten.so");
    rewrite_coverage(&odd, &rewritten);
    let (edges, _) = edges_and_stderr(&host, &rewritten);
    assert!(edges > 0, "the init code found the map");
    let output = std::fs::read(&rewritten).unwrap();
    assert_eq!(
        output[elsewhere..elsewhere + NOTHING.len()],
        NOTHING,
        "what the section header points at was not the rewrite's to change"
    );
}

/// A dynamic section with two entries for init code. A loader takes the last entry of a
/// kind, so the function of the second one is what runs when the library is loaded. The
/// rewritten library has to run it as well, after its own init code: taking the first
/// entry for the one that counts either leaves the loader with the function it had (and
/// the library records nothing), or sends it to the wrong function afterwards.
#[test]
fn of_two_init_entries_the_one_the_loader_takes_counts() {
    if !require_tools(&["gcc", "nm"]) {
        return;
    }
    let dir = test_dir();
    let source = format!(
        "{LIBRARY}\n#include <unistd.h>\nvoid said_at_load(void) {{ write(2, \"I\", 1); }}\n"
    );
    let library = compile_so(dir.path(), "libwork", &source);
    let host = compile_bin_flags(dir.path(), "host", HOST, &["-ldl"]);
    let said_at_load = find_symbol_va(&library, "said_at_load").expect("the symbol");

    // A second DT_INIT where the section ended, and the end in the spare entry behind it.
    let mut image = std::fs::read(&library).unwrap();
    let elf = goblin::elf::Elf::parse(&image).unwrap();
    let dynamic = elf
        .program_headers
        .iter()
        .find(|ph| ph.p_type == goblin::elf::program_header::PT_DYNAMIC)
        .expect("PT_DYNAMIC")
        .file_range();
    let tag_at = |image: &[u8], entry: usize| {
        let at = dynamic.start + entry * 16;
        (at + 16 <= dynamic.end).then(|| u64::from_le_bytes(image[at..at + 8].try_into().unwrap()))
    };
    let end = (0..)
        .find(|&entry| tag_at(&image, entry).is_none_or(|tag| tag == 0))
        .unwrap();
    if tag_at(&image, end) != Some(0) || tag_at(&image, end + 1) != Some(0) {
        eprintln!("SKIP: no spare entry in the dynamic section to put a second DT_INIT in");
        return;
    }
    assert!(
        (0..end).any(|entry| tag_at(&image, entry) == Some(goblin::elf::dynamic::DT_INIT)),
        "the library has a DT_INIT of its own"
    );
    let at = dynamic.start + end * 16;
    image[at..at + 8].copy_from_slice(&goblin::elf::dynamic::DT_INIT.to_le_bytes());
    image[at + 8..at + 16].copy_from_slice(&said_at_load.to_le_bytes());
    let two = dir.path().join("libtwo.so");
    std::fs::write(&two, &image).unwrap();
    assert_eq!(
        edges_and_stderr(&host, &two),
        (0, "I".to_string()),
        "the loader runs the function of the last entry"
    );

    let rewritten = dir.path().join("libtwo.rewritten.so");
    rewrite_coverage(&two, &rewritten);
    let (edges, stderr) = edges_and_stderr(&host, &rewritten);
    assert!(edges > 0, "the init code found the map");
    assert_eq!(stderr, "I", "and the function the loader ran still runs");
}
