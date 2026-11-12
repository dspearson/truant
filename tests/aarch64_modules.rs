//! `--instrument-modules` on AArch64: which blocks a function-name filter selects.
//!
//! The AArch64 block finder had a copy of the filter of its own, with the defects the x86-64
//! one had lost:
//!
//! * a function symbol without a size was taken to be 64 KiB long, so a filter that named it
//!   also selected every function behind it;
//! * an imported function (a symbol in no section, with value 0) was taken to be a function
//!   at address 0, 64 KiB long: in a position-independent executable, which is linked at 0,
//!   that is all of a small program, so `--instrument-modules printf` instrumented
//!   everything;
//! * only `.symtab` was read, so a stripped shared library had no functions to name.
//!
//! Both finders now ask the same code. Static-only: the rewritten files are inspected, not
//! run (`indirect_targets_e2e` runs compiler output on an AArch64 machine).
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

/// Four functions of three instructions each: `alpha`, `beta` (whose symbol has no size),
/// `gamma` and `start`, the entry point. `memcpy` is only referred to.
fn four_functions() -> Vec<u8> {
    let text = words(&[NOP, NOP, RET].repeat(4));
    build_elf(
        &text,
        TEXT_VA + 36,
        &[
            Sym::func("alpha", TEXT_VA, 12),
            Sym::func("beta", TEXT_VA + 12, 0),
            Sym::func("gamma", TEXT_VA + 24, 12),
            Sym::func("start", TEXT_VA + 36, 12),
            Sym::import("memcpy"),
        ],
    )
}

/// How many blocks a rewrite with this filter instruments.
fn blocks_with(names: &[&str]) -> usize {
    let (result, _) = rewrite_bytes(&four_functions(), |c| {
        c.instrument_modules = Some(names.iter().map(|n| n.to_string()).collect());
    })
    .unwrap_or_else(|e| panic!("filter {names:?}: {e}"));
    result.blocks_instrumented
}

#[test]
fn a_filter_selects_the_named_functions_and_no_others() {
    let (all, _) = rewrite_bytes(&four_functions(), |_| {}).expect("rewrite");
    let one = blocks_with(&["gamma"]);
    assert!(one > 0);
    assert_eq!(all.blocks_instrumented, 4 * one, "four equal functions");
    assert_eq!(blocks_with(&["alpha"]), one);
    assert_eq!(blocks_with(&["alpha", "gamma"]), 2 * one);
    // A substring is enough: "a" is in every name.
    assert_eq!(blocks_with(&["a"]), 4 * one);
}

#[test]
fn a_function_symbol_without_a_size_ends_at_the_next_function() {
    // It used to be taken for 64 KiB long, which selected gamma and start as well.
    assert_eq!(blocks_with(&["beta"]), blocks_with(&["gamma"]));
}

#[test]
fn an_imported_function_names_no_code() {
    // The import has value 0. It used to count as a function at address 0: the filter
    // "matched", and what it selected depended on where the file happens to be linked.
    let err = rewrite_error(&four_functions(), |c| {
        c.instrument_modules = Some(vec!["memcpy".to_string()]);
    });
    assert!(err.contains("matched 0 symbols"), "{err}");

    // Next to a real function it changes nothing.
    assert_eq!(blocks_with(&["memcpy", "gamma"]), blocks_with(&["gamma"]));
}

#[test]
fn a_filter_that_names_nothing_is_an_error() {
    let err = rewrite_error(&four_functions(), |c| {
        c.instrument_modules = Some(vec!["no_such_function".to_string()]);
    });
    assert!(err.contains("matched 0 symbols"), "{err}");
}
