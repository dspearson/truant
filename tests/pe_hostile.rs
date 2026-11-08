//! PE files with hostile or extreme headers: the rewrite must return an error that says what
//! is wrong, never panic, never allocate absurd amounts of memory, and never leave an output
//! file behind.

mod common;

use std::path::Path;

use truant::{RewriteConfig, rewrite};

fn config(input: &Path, output: &Path) -> RewriteConfig {
    common::coverage_config(input, output)
}

/// Rewrite and return the error text (the whole chain), asserting that it failed and left no
/// output.
fn rewrite_error(input: &Path, output: &Path) -> String {
    let err = rewrite(&config(input, output)).expect_err("the rewrite must be refused");
    assert!(
        !output.exists(),
        "a refused rewrite must not leave an output file"
    );
    format!("{err:#}")
}

const SMALL_SRC: &str = r#"
#include <stdio.h>
int main(int argc, char **argv) { (void)argv; printf("%d\n", argc); return argc; }
"#;

#[test]
fn a_huge_section_puts_the_new_code_out_of_reach_and_is_refused() {
    for bits in [64u32, 32] {
        if bits == 64 && !common::mingw_available() || bits == 32 && !common::mingw32_available() {
            eprintln!("SKIP: no MinGW compiler for {bits}-bit PE");
            continue;
        }
        let td = common::test_dir();
        let exe = common::compile_pe_with(td.path(), "small", SMALL_SRC, bits, &["-s"])
            .expect("MinGW compile failed");
        let mut data = std::fs::read(&exe).unwrap();
        // 3 GiB of zero-initialised data after the code (the new section goes after it).
        common::add_virtual_section(&mut data, ".zbig", 3_000_000_000);
        let hostile = td.path().join("hostile.exe");
        std::fs::write(&hostile, &data).unwrap();

        let output = td.path().join("out.exe");
        let msg = rewrite_error(&hostile, &output);
        assert!(
            msg.contains("in reach of the original") && msg.contains("GiB"),
            "{bits}-bit: the error should say the new code is out of reach, got: {msg}"
        );
    }
}
