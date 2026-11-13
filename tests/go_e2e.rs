//! Programs built by the Go toolchain.
//!
//! Go code does not follow the conventions of C code, and its runtime looks at the program
//! in ways a C runtime does not. Two things went wrong with rewritten Go programs:
//!
//! * On AArch64 every one of them died as soon as the runtime started a second thread. Go
//!   code keeps live data below its stack pointer (the saved frame pointer of every
//!   function, and four words in `runtime.clone`), which is where the coverage code saved
//!   its registers.
//! * On AArch64 three functions in four of a program with its symbols got no coverage, as
//!   the Go linker counts the zero padding between functions into the function before it.
//!
//! The tests need the Go toolchain and are skipped without it.
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::path::Path;
use std::time::Duration;

use common::*;

const RUNTIME_SRC: &str = include_str!("fixtures/go_runtime.go");

/// Go programs start threads and collect garbage; on a loaded machine that takes a while.
const LIMIT: Duration = Duration::from_secs(180);

/// The ways to build a Go program that give the rewrite different things to look at.
const BUILDS: [(&str, &[&str]); 4] = [
    ("plain", &[]),
    // No symbol table: where functions start is not known.
    ("stripped", &["-ldflags=-s -w"]),
    ("pie", &["-buildmode=pie"]),
    ("unoptimised", &["-gcflags=all=-N -l"]),
];

fn assert_same(original: &Path, rewritten: &Path, args: &[&str], what: &str) {
    let want = run_capture_with_limit(original, args, LIMIT);
    assert!(!want.timed_out, "{what}: the original timed out");
    let got = run_capture_with_limit(rewritten, args, LIMIT);
    assert!(
        want.code == got.code
            && want.signal == got.signal
            && want.stdout == got.stdout
            && want.stderr == got.stderr
            && !got.timed_out,
        "{what}: the rewritten program behaves differently\n--- original:\n{}\n--- rewritten:\n{}",
        want.describe(),
        got.describe()
    );
}

#[test]
fn a_go_program_runs_as_before() {
    if !require_go() {
        return;
    }
    for (name, flags) in BUILDS {
        let dir = test_dir();
        let original = compile_go(dir.path(), "go_runtime", RUNTIME_SRC, None, flags);
        let rewritten = dir.path().join("go_runtime.cov");
        let result = rewrite_coverage(&original, &rewritten);
        eprintln!("{name}: {} blocks", result.blocks_instrumented);
        assert!(
            result.blocks_instrumented > 5000,
            "{name}: only {} blocks instrumented",
            result.blocks_instrumented
        );
        assert_same(&original, &rewritten, &[], name);
    }
}

#[test]
fn a_go_program_with_its_symbols_gets_as_much_coverage_as_a_stripped_one() {
    // The symbols say more about a program, not less. On AArch64 the sizes of the Go
    // function symbols (which include the padding behind a function) made most functions
    // look as if they held data, and the program with symbols got a quarter of the blocks.
    if !require_go() {
        return;
    }
    let dir = test_dir();
    let blocks = |suffix: &str, flags: &[&str]| {
        let original = compile_go(dir.path(), suffix, RUNTIME_SRC, None, flags);
        rewrite_coverage(&original, &dir.path().join(format!("{suffix}.cov"))).blocks_instrumented
    };
    let (with_symbols, stripped) = (blocks("sym", &[]), blocks("stripped", &["-ldflags=-s -w"]));
    eprintln!("{with_symbols} blocks with symbols, {stripped} without");
    assert!(
        with_symbols * 10 >= stripped * 9,
        "{with_symbols} blocks with symbols, {stripped} without"
    );
}
