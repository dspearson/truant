//! The output of a rewrite cannot be rewritten again.
//!
//! Every window the first rewrite patches (a 5-byte jump plus padding) is left through a
//! jump from the first rewrite's segment, back to just after the window. A second analysis
//! only reads the original code, takes that padding for dead code and patches over it, and
//! the first rewrite's trampolines then return into the middle of a jump. A static binary
//! crashed at its first use of `pthread_mutex_lock`; a static PIE hung. The rewrite now
//! recognises its own output and refuses.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use common::*;
use truant::TruantError;

const PROGRAM: &str = "#include <stdio.h>\n\
    int main(int argc, char **argv) { printf(\"hi %d\\n\", argc); return 3; }\n";

#[test]
fn a_second_rewrite_is_refused_instead_of_producing_a_broken_binary() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for link in ["-static", "-static-pie", "-pie", "-no-pie"] {
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "prog", PROGRAM, &["-O1", link]);
        let first = dir.path().join("first");
        rewrite_coverage(&original, &first);
        assert_same_behaviour(&original, &first, &[]);

        let second = dir.path().join("second");
        let err = truant::rewrite(&coverage_config(&first, &second))
            .expect_err("the output of a rewrite must not be rewritten");
        assert!(
            matches!(err, TruantError::AlreadyRewritten),
            "{link}: {err:#}"
        );
        assert!(
            err.to_string().contains("rewrite the original"),
            "the message has to say what to do: {err}"
        );
        assert!(!second.exists(), "{link}: nothing may be written");
    }
}

#[test]
fn hook_only_output_is_recognised_too() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin(
        dir.path(),
        "hooked",
        "__attribute__((noinline)) int target(int x) { return x + 1; }\n\
         int main(void) { return target(2); }\n",
    );
    let va = find_symbol_va(&original, "target").unwrap();
    let hooks = write_hooks(
        dir.path(),
        "hooked",
        &format!("[[hook]]\ntarget = \"0x{va:x}\"\nmode = \"pre\"\nshellcode = [195]\n"),
    );
    let first = dir.path().join("first");
    rewrite_no_cov(&original, &first, &hooks);

    // Neither another hook-only pass nor a coverage pass.
    let mut again = coverage_config(&first, &dir.path().join("second"));
    let err = truant::rewrite(&again).expect_err("coverage over hooks");
    assert!(matches!(err, TruantError::AlreadyRewritten), "{err:#}");
    again.no_coverage = true;
    again.hooks = Some(hooks);
    let err = truant::rewrite(&again).expect_err("hooks over hooks");
    assert!(matches!(err, TruantError::AlreadyRewritten), "{err:#}");
}

#[test]
fn an_ordinary_binary_is_not_mistaken_for_rewritten() {
    // The mark is a program header value; nothing in a normal executable has it.
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin(dir.path(), "plain", PROGRAM);
    rewrite_coverage(&original, &dir.path().join("out"));
    // And truant's own executable, which contains the value as an immediate.
    let this = std::path::Path::new(env!("CARGO_BIN_EXE_truant"));
    let mut config = coverage_config(this, &dir.path().join("self"));
    config.dry_run = true;
    let result = truant::rewrite(&config);
    assert!(
        !matches!(result, Err(TruantError::AlreadyRewritten)),
        "truant's own binary was taken for a rewritten one"
    );
}
