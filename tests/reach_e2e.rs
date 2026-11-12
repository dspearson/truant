//! The rewritten code must be within reach of the code it patches.
//!
//! The rewrite adds a segment after the last existing one. A `JMP rel32` spans 2 GiB, so a
//! binary with a multi-gigabyte `.bss` leaves the new code out of reach. The displacement
//! used to be truncated silently: the rewrite reported success and the output crashed (or
//! hooks were "applied" without taking effect). It must now be an error.

mod common;

use common::*;

const BIG_BSS: &str = include_str!("fixtures/big_bss.c");

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_segment_beyond_two_gib_is_refused_with_an_explanation() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    // ~3 GiB of zero-initialised data lands in .lbss with the medium code model.
    let original = compile_bin_flags(dir.path(), "bigbss", BIG_BSS, &["-O1", "-mcmodel=medium"]);

    // Coverage.
    let out = dir.path().join("bigbss.cov");
    let err = truant::rewrite(&coverage_config(&original, &out)).expect_err("must be refused");
    let msg = format!("{err:#}");
    assert!(msg.contains("GiB") && msg.contains("32-bit"), "{msg}");
    assert!(
        !out.exists(),
        "a refused rewrite must not leave an output file"
    );

    // Hooks without coverage fail the same way, and report it.
    let hooks = write_hooks(
        dir.path(),
        "bigbss",
        "[[hook]]\ntarget = \"main\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
    );
    let out = dir.path().join("bigbss.hook");
    let mut config = coverage_config(&original, &out);
    config.hooks = Some(hooks);
    config.no_coverage = true;
    let err = truant::rewrite(&config).expect_err("must be refused");
    assert!(format!("{err:#}").contains("GiB"), "{err:#}");
    assert!(!out.exists());
}

/// On AArch64 the limit is the 128 MiB of a `b` instruction. A program with more `.bss` than
/// that used to fail one block at a time, a warning each, and end with "all basic blocks
/// failed trampoline generation". With less it must simply work: the branches then span
/// about a hundred megabytes, which nothing else in the suite makes them do.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
fn an_aarch64_segment_beyond_128_mib_is_refused_and_one_within_reach_runs() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for link in ["-no-pie", "-pie"] {
        let dir = test_dir();
        let big = compile_bin_flags(
            dir.path(),
            "bigbss",
            BIG_BSS,
            &["-O1", link, "-DHUGE_BYTES=(200ULL<<20)"],
        );
        let out = dir.path().join("bigbss.cov");
        let err = truant::rewrite(&coverage_config(&big, &out)).expect_err("must be refused");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("128 MiB") && msg.contains(".bss"),
            "{link}: {msg}"
        );
        assert!(
            !out.exists(),
            "a refused rewrite must not leave an output file"
        );

        let near = compile_bin_flags(
            dir.path(),
            "nearbss",
            BIG_BSS,
            &["-O1", link, "-DHUGE_BYTES=(100ULL<<20)"],
        );
        let out = dir.path().join("nearbss.cov");
        let result = truant::rewrite(&coverage_config(&near, &out)).expect("within reach");
        assert!(
            result.blocks_instrumented > 0,
            "{link}: nothing instrumented"
        );
        assert_same_behaviour(&near, &out, &[]);
        assert_same_behaviour(&near, &out, &["a", "b"]);
    }
}

/// Set the load address of the executable `PT_LOAD` of an ELF64 image.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn set_code_segment_address(elf: &mut [u8], vaddr: u64) {
    let word = |at: usize, width: usize| -> u64 {
        let mut bytes = [0u8; 8];
        bytes[..width].copy_from_slice(&elf[at..at + width]);
        u64::from_le_bytes(bytes)
    };
    let phoff = word(0x20, 8) as usize;
    let phnum = word(0x38, 2) as usize;
    for i in 0..phnum {
        let header = phoff + i * 56;
        let (p_type, p_flags) = (word(header, 4), word(header + 4, 4));
        if p_type == 1 && p_flags & 1 != 0 {
            elf[header + 16..header + 24].copy_from_slice(&vaddr.to_le_bytes());
            return;
        }
    }
    panic!("no executable PT_LOAD");
}

/// A load address at the very top of the address space left no room for the new segment
/// after it, and the arithmetic that places it overflowed (a panic in debug builds, a
/// wrapped address in release builds). Found by `damaged_elf_files_give_errors_not_panics`.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_segment_at_the_top_of_the_address_space_is_refused_not_overflowed() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(
        dir.path(),
        "top",
        "int main(void) { return 3; }\n",
        &["-O1", "-no-pie"],
    );
    let config = coverage_config(&original, &dir.path().join("unused"));
    for vaddr in [
        0xFFFF_FFFF_FFFF_FF00,
        0xFFFF_FFFF_FFFF_F000,
        0x8000_0000_0000_0000,
        0x0001_0000_0000_0000,
    ] {
        let mut data = std::fs::read(&original).unwrap();
        set_code_segment_address(&mut data, vaddr);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            truant::rewrite_bytes(data, &config)
        }));
        let result = outcome.unwrap_or_else(|_| panic!("vaddr {vaddr:#x}: rewrite panicked"));
        assert!(
            result.is_err(),
            "vaddr {vaddr:#x}: a segment cannot be placed after the end of the address space"
        );
    }
}
