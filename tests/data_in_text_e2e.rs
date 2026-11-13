//! Data in the text that nothing marks as data.
//!
//! The assembly sources of a crypto library keep constant tables and strings in the text,
//! behind the hand-written functions that use them. Once the file is stripped nothing says
//! that they are data: on AArch64 the mapping symbols are gone, and on x86-64 there never
//! were any. Their bytes decode as instructions, some of them as branches, and so they
//! were given block starts and patched like code. Seen in the libcrypto of two
//! distributions: on AArch64 four words of the SHA-256 and SHA-512 round constants were
//! overwritten, on x86-64 bytes of the strings that `RC4_options()` returns.
//!
//! A file says where its functions are: its unwind tables do (a stripped file keeps
//! them), and its function symbols. What lies between the functions is left alone.
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use common::*;

const SRC: &str = include_str!("fixtures/data_between_functions.c");

#[test]
fn data_between_the_functions_of_a_program_is_left_alone() {
    if !require_tools(&["strip"]) {
        return;
    }
    for flags in [&["-O1", "-no-pie"][..], &["-O1", "-pie"], &["-O2", "-pie"]] {
        for stripped in [false, true] {
            let what = format!("{flags:?}, stripped: {stripped}");
            let dir = test_dir();
            let original = compile_bin_flags(dir.path(), "data_between", SRC, flags);
            if stripped {
                let status = std::process::Command::new("strip")
                    .arg(&original)
                    .status()
                    .expect("strip failed to start");
                assert!(status.success(), "{what}: strip failed");
            }
            let rewritten = dir.path().join("data_between.cov");
            let result = rewrite_coverage(&original, &rewritten);
            assert!(result.blocks_instrumented > 10, "{what}");
            assert_same_behaviour(&original, &rewritten, &[]);
        }
    }
}
