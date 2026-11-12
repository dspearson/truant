//! Indirect branch targets must never be swallowed by a patch.
//!
//! Coverage instrumentation overwrites the first five bytes of a basic block with a
//! `JMP rel32`. If a jump table case label, a computed-goto label or an exception
//! landing pad lies inside those bytes, the program jumps into the middle of the patch.
//! None of these targets is visible to a linear disassembler, so the rewriter has to
//! find them some other way. The fixtures are compiled at several optimisation levels,
//! with and without PIE, and with `endbr64` markers switched off, since those markers
//! happen to protect many case labels on CET-enabled toolchains.
//!
//! On AArch64 a patch is one instruction, so a label cannot end up inside one. What can go
//! wrong there is different: every case label is a block of its own, a single instruction
//! long, that the jump table enters directly, and with branch protection it starts with a
//! `bti j` landing pad that the patch replaces. The same fixtures run there, built with
//! and without branch protection.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use common::*;

const SWITCH_SRC: &str = include_str!("fixtures/jump_table_switch.c");
const GOTO_SRC: &str = include_str!("fixtures/computed_goto.c");

/// The two settings of the machine's control-flow protection: landing pads at indirect
/// branch targets switched off and on.
#[cfg(target_arch = "x86_64")]
const PROTECTION: [&str; 2] = ["-fcf-protection=none", "-fcf-protection=full"];
#[cfg(target_arch = "aarch64")]
const PROTECTION: [&str; 2] = ["-mbranch-protection=none", "-mbranch-protection=standard"];

/// Compile `src` with each flag combination, rewrite it with coverage, and require the
/// rewritten program to behave exactly like the original.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn check_matrix(name: &str, src: &str) {
    for opt in ["-O0", "-O1", "-O2", "-O3", "-Os"] {
        for pie in ["-no-pie", "-pie"] {
            for cf in PROTECTION {
                let dir = test_dir();
                let original = compile_bin_flags(dir.path(), name, src, &[opt, pie, cf]);
                let rewritten = dir.path().join(format!("{name}.cov"));
                let result = rewrite_coverage(&original, &rewritten);
                assert!(
                    result.blocks_instrumented > 0,
                    "{name} {opt} {pie} {cf}: nothing instrumented"
                );
                assert_same_behaviour(&original, &rewritten, &[]);
            }
        }
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn switch_jump_table_labels_are_not_clobbered() {
    if !require_tools(&["gcc"]) {
        return;
    }
    check_matrix("jump_table_switch", SWITCH_SRC);
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn computed_goto_labels_are_not_clobbered() {
    if !require_tools(&["gcc"]) {
        return;
    }
    check_matrix("computed_goto", GOTO_SRC);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const MODULES_ASM: &str = include_str!("fixtures/instrument_modules.s");

/// `--instrument-modules` selects which blocks are emitted; it must not change which code
/// is considered safe to patch. Filtering to `alpha_fn` used to drop the entry points of
/// the neighbouring function, so alpha's last block swallowed the start of `beta_fn`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn instrument_modules_filter_leaves_neighbouring_functions_intact() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), "modules", MODULES_ASM, &["-x", "assembler"]);

    for (modules, expected_blocks) in [
        (vec!["alpha_fn"], 1usize),
        (vec!["beta_fn"], 1),
        (vec!["alpha_fn", "beta_fn"], 2),
    ] {
        let rewritten = dir.path().join("modules.cov");
        let mut config = coverage_config(&original, &rewritten);
        config.instrument_modules = Some(modules.iter().map(|m| m.to_string()).collect());
        let result = truant::rewrite(&config).expect("rewrite with module filter failed");
        assert_eq!(
            result.blocks_instrumented, expected_blocks,
            "unexpected block count for filter {modules:?}"
        );
        assert_same_behaviour(&original, &rewritten, &[]);
    }

    // A filter that matches nothing is an error, not an empty success.
    let mut config = coverage_config(&original, &dir.path().join("none.cov"));
    config.instrument_modules = Some(vec!["no_such_function".to_string()]);
    let err = truant::rewrite(&config).expect_err("an unmatched filter must fail");
    let chain = format!("{err:#}");
    assert!(chain.contains("matched 0 symbols"), "{chain}");
}
