//! Coverage-instrumented code must stay unwindable.
//!
//! C++ exceptions and Rust panics walk the stack using `.eh_frame`. If a displaced
//! `call` is re-encoded inside a trampoline, the callee returns into code that has no
//! unwind information and the unwinder gives up (`terminate called ...`, "failed to
//! initiate panic"). These tests compare the rewritten program with the original at
//! several optimisation levels, because the problem only shows once the compiler
//! stops spilling a frame around every call.
//!
//! The tests run on x86-64 and on AArch64 Linux. On AArch64 a displaced `bl` becomes "load
//! the original return address into x30, then branch", so the callee returns into original
//! code as well.

mod common;

use common::*;

const CXX_SRC: &str = include_str!("fixtures/unwind_cxx.cpp");
const RUST_SRC: &str = include_str!("fixtures/unwind_rust.rs");

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn cxx_exceptions_unwind_through_instrumented_code() {
    if !require_tools(&["g++"]) {
        return;
    }
    for opt in ["-O0", "-O1", "-O2", "-O3"] {
        for pie in ["-no-pie", "-pie"] {
            let dir = test_dir();
            let original = compile_cxx(dir.path(), "unwind_cxx", CXX_SRC, &[opt, pie]);
            let rewritten = dir.path().join("unwind_cxx.cov");
            let result = rewrite_coverage(&original, &rewritten);
            assert!(
                result.blocks_instrumented > 0,
                "{opt} {pie}: nothing instrumented"
            );
            eprintln!("{opt} {pie}: {} blocks", result.blocks_instrumented);
            assert_same_behaviour(&original, &rewritten, &[]);
        }
    }
}

/// The text of `readelf -n` for `binary`.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn elf_notes(binary: &std::path::Path) -> String {
    let out = std::process::Command::new("readelf")
        .arg("-n")
        .arg(binary)
        .output()
        .expect("readelf failed to start");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Rewritten code returns into original code by hand-built control flow, which a CET
/// shadow stack would reject, so the output must not claim to be CET compatible.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn rewritten_binaries_are_not_marked_cet_compatible() {
    if !require_tools(&["gcc", "readelf"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(
        dir.path(),
        "cet",
        "int main(void) { return 3; }\n",
        &["-fcf-protection=full"],
    );
    let before = elf_notes(&original);
    if !before.contains("IBT") {
        eprintln!("SKIP: this toolchain does not mark binaries CET compatible");
        return;
    }
    assert!(before.contains("SHSTK"), "unexpected notes: {before}");

    let rewritten = dir.path().join("cet.cov");
    rewrite_coverage(&original, &rewritten);
    let after = elf_notes(&rewritten);
    assert!(
        !after.contains("IBT") && !after.contains("SHSTK"),
        "rewritten binary is still marked CET compatible:\n{after}"
    );
    assert_same_behaviour(&original, &rewritten, &[]);
}

/// Indirect calls and a dense `switch`: with branch protection the compiler starts every
/// function and every jump-table target with a landing pad.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const BRANCH_TARGETS_SRC: &str = r#"
#include <stdio.h>
#include <stdlib.h>

__attribute__((noinline)) static int twice(int x) { return 2 * x; }
__attribute__((noinline)) static int square(int x) { return x * x; }
__attribute__((noinline)) static int negate(int x) { return -x; }
static int (*const table[])(int) = { twice, square, negate };

__attribute__((noinline)) static int pick(int which, int x)
{
    switch (which) {
    case 0: return x + 11;
    case 1: return x * 3;
    case 2: return x - 7;
    case 3: return x ^ 0x55;
    case 4: return x << 2;
    case 5: return x / 3;
    case 6: return x % 5;
    case 7: return ~x;
    default: return x;
    }
}

int main(int argc, char **argv)
{
    int n = argc > 1 ? atoi(argv[1]) : 9;
    long sum = 0;
    for (int i = 0; i < 64; i++)
        sum += table[i % 3](pick(i % 9, n + i));
    printf("%ld\n", sum);
    return (int)(sum & 0x3f);
}
"#;

/// The AArch64 counterpart of the CET marks. A file marked as compatible with BTI runs with
/// guarded pages, where an indirect branch must land on a `bti` instruction: a patched
/// landing pad is a plain `b`. A file marked for GCS (a shadow stack) would have every
/// `ret` checked against a stack the displaced `bl` never pushed to. The rewritten file
/// must carry neither mark. PAC switches nothing on and stays.
///
/// On a processor with BTI the run at the end is the proof: with the mark left in place
/// the first indirect call into a patched function ends the program with SIGILL.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
fn rewritten_binaries_are_marked_for_neither_bti_nor_gcs() {
    if !require_tools(&["gcc", "readelf"]) {
        return;
    }
    for opt in ["-O0", "-O2"] {
        let dir = test_dir();
        let original = compile_bin_flags(
            dir.path(),
            "branch_targets",
            BRANCH_TARGETS_SRC,
            &[opt, "-mbranch-protection=standard"],
        );
        let before = elf_notes(&original);
        if !before.contains("BTI") {
            eprintln!("SKIP: this toolchain does not mark binaries BTI compatible");
            return;
        }

        let rewritten = dir.path().join("branch_targets.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(
            result.blocks_instrumented > 0,
            "{opt}: nothing instrumented"
        );
        let after = elf_notes(&rewritten);
        assert!(
            !after.contains("BTI") && !after.contains("GCS"),
            "{opt}: the rewritten binary is still marked for BTI or GCS:\n{after}"
        );
        if before.contains("PAC") {
            assert!(
                after.contains("PAC"),
                "{opt}: the PAC mark is gone:\n{after}"
            );
        }
        assert_same_behaviour(&original, &rewritten, &[]);
        assert_same_behaviour(&original, &rewritten, &["1234"]);
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn rust_panics_unwind_through_instrumented_code() {
    if !require_tools(&["rustc"]) {
        return;
    }
    for opt in ["opt-level=0", "opt-level=1", "opt-level=2", "opt-level=3"] {
        let dir = test_dir();
        let original = compile_rust(dir.path(), "unwind_rust", RUST_SRC, &["-C", opt]);
        let rewritten = dir.path().join("unwind_rust.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(
            result.blocks_instrumented > 0,
            "{opt}: nothing instrumented"
        );
        eprintln!("{opt}: {} blocks", result.blocks_instrumented);
        assert_same_behaviour(&original, &rewritten, &[]);
    }
}
