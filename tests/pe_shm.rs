//! The coverage of a rewritten PE program must reach the shared memory a fuzzer creates.
//!
//! On Windows the fuzzer creates a named file mapping `afl_shm_<id>` and passes the id in
//! `__AFL_SHM_ID`; the init code the rewriter adds to the program looks the mapping up and
//! stores the pointer. `tests/fixtures/pe_shm_harness.c` plays the fuzzer. The tests run under
//! Wine and skip when Wine or MinGW is missing.

mod common;

use truant::rewrite;

/// A program with loops and branches, so a good many edges get recorded.
const SRC: &str = r#"
#include <stdio.h>
static int collatz(int n) {
    int steps = 0;
    while (n != 1) {
        n = (n % 2) ? 3 * n + 1 : n / 2;
        steps++;
    }
    return steps;
}
int main(int argc, char **argv) {
    (void)argv;
    int total = 0;
    for (int i = 1; i < 30 + argc; i++) total += collatz(i);
    printf("total=%d\n", total);
    return total % 7;
}
"#;

fn coverage_reaches_the_shared_memory(bits: u32) {
    if !common::require_wine_pe(bits == 32) {
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "cov", SRC, bits, &["-O1"])
        .expect("MinGW compile failed");
    let harness = common::compile_shm_harness(td.path()).expect("the harness must compile");
    let output = td.path().join("cov_out.exe");
    let result = rewrite(&common::coverage_config(&exe, &output)).expect("coverage rewrite");
    assert!(
        result.blocks_instrumented > 10,
        "too few blocks: {}",
        result.blocks_instrumented
    );

    let original =
        common::run_under_shm(&harness, &exe, &[]).expect("the harness must run the original");
    let rewritten =
        common::run_under_shm(&harness, &output, &[]).expect("the harness must run the rewrite");

    assert_eq!(
        original.edges, 0,
        "the original does not know about the shared memory"
    );
    assert!(
        rewritten.edges > 0,
        "no coverage reached the shared memory: {}",
        rewritten.outcome.describe()
    );
    // And the program itself behaves as before.
    assert_eq!(rewritten.target_exit, original.target_exit);
    assert_eq!(rewritten.target_stdout, original.target_stdout);
    assert!(original.target_stdout.contains("total="));
}

#[test]
fn pe64_coverage_reaches_the_shared_memory() {
    coverage_reaches_the_shared_memory(64);
}

#[test]
fn pe32_coverage_reaches_the_shared_memory() {
    coverage_reaches_the_shared_memory(32);
}
