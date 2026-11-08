//! Coverage-instrumented code must stay unwindable.
//!
//! C++ exceptions and Rust panics walk the stack using `.eh_frame`. If a displaced
//! `call` is re-encoded inside a trampoline, the callee returns into code that has no
//! unwind information and the unwinder gives up (`terminate called ...`, "failed to
//! initiate panic"). These tests compare the rewritten program with the original at
//! several optimisation levels, because the problem only shows once the compiler
//! stops spilling a frame around every call.

mod common;

use common::*;

const CXX_SRC: &str = include_str!("fixtures/unwind_cxx.cpp");
const RUST_SRC: &str = include_str!("fixtures/unwind_rust.rs");

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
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
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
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

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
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
