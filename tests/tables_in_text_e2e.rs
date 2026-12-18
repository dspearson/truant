//! A table in the text, inside the function that uses it, is data.
//!
//! A compiler keeps its tables out of the code of an ELF file. Hand-written code keeps
//! them beside the routine that uses them: the routine takes the address of the table
//! (`lea table(%rip), %rdx`) and reads through it. Such an address was taken for that of a
//! function, like every address of the text that code takes, and what stood there got a
//! patch where it decoded as instructions: over the first entry of a jump table, and over
//! a constant.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use common::*;

const JUMP_TABLE: &str = include_str!("fixtures/table_in_text.c");
const CONSTANTS: &str = include_str!("fixtures/constants_in_text.c");

/// The program, built once as a file that is loaded anywhere and once as one that is not.
fn builds(dir: &std::path::Path, source: &str) -> Vec<(String, std::path::PathBuf)> {
    [
        ("pie", &["-O1", "-fPIE", "-pie"][..]),
        ("fixed", &["-O1", "-no-pie"]),
    ]
    .into_iter()
    .map(|(name, flags)| {
        let built = compile_bin_flags(dir, name, source, flags);
        (name.to_string(), built)
    })
    .collect()
}

/// A jump table in the text: the rewritten program jumps where the original does.
#[test]
fn a_jump_table_in_the_text_of_its_function_is_not_patched() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    for (name, original) in builds(dir.path(), JUMP_TABLE) {
        let want = run_capture(&original, &[]);
        assert_eq!(
            String::from_utf8_lossy(&want.stdout),
            "10 20\n",
            "{name}: {}",
            want.describe()
        );
        let rewritten = dir.path().join(format!("{name}.cov"));
        let result = rewrite_coverage(&original, &rewritten);
        assert!(result.blocks_instrumented > 0, "{name}");
        assert_same_behaviour(&original, &rewritten, &[]);
    }
}

/// A table of constants in the text of a function without an indirect jump: the numbers
/// stay what they are. (The first one was `54dfe9` for `a000000b8`, and the program ended
/// with status 0.) A hook over the table is refused.
#[test]
fn a_table_of_constants_in_the_text_of_its_function_is_not_patched() {
    if !require_tools(&["gcc", "nm"]) {
        return;
    }
    let dir = test_dir();
    for (name, original) in builds(dir.path(), CONSTANTS) {
        let want = run_capture(&original, &[]);
        assert_eq!(
            String::from_utf8_lossy(&want.stdout),
            "a000000b8 1122334455667788\n",
            "{name}: {}",
            want.describe()
        );
        let rewritten = dir.path().join(format!("{name}.cov"));
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        // `constant` is `lea; mov; ret`, twelve bytes, and the table stands behind it.
        let table = find_symbol_va(&original, "constant").expect("constant") + 12;
        let text =
            format!("[[hook]]\ntarget = \"0x{table:x}\"\nmode = \"pre\"\nshellcode = [0xC3]\n");
        let mut config = coverage_config(&original, &dir.path().join("hooked"));
        config.hooks = Some(write_hooks(dir.path(), &name, &text));
        let refused = truant::rewrite(&config).expect_err("a hook over the table");
        let message = format!("{refused:#}");
        assert!(message.contains("reads as data"), "{name}: {message}");
    }
}
