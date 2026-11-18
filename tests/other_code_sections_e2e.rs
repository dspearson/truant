//! Code in a section besides `.text`.
//!
//! The rewrite works on the section called `.text`. A file can keep code elsewhere: BOLT
//! puts the parts of functions that seldom run into `.text.cold` and `.text.warm`, a link
//! with `-z keep-text-section-prefix` keeps `.text.unlikely` apart, and a program can name a
//! section itself. That code is not instrumented. It jumps back into the middle of the
//! functions it was split from all the same, and a jump table of such a function names
//! both kinds of part side by side.
//!
//! Neither was looked at. The libraries of the Rust compiler are laid out like this, and
//! rewritten they crashed: in `libLLVM` a part in `.text.warm` came back four bytes into a
//! nine-byte patch, in `librustc_driver` a jump table was read up to its first entry for
//! `.text.cold` and a case behind that entry lay in a patch.
//!
//! The fixture has both, written by hand so that they go wrong for certain.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::process::Command;

use common::*;

const SRC: &str = include_str!("fixtures/split_function.c");

/// The names of the sections of `file` that hold code.
fn code_sections(file: &std::path::Path) -> Vec<String> {
    let bytes = std::fs::read(file).expect("read the program");
    let elf = goblin::elf::Elf::parse(&bytes).expect("an ELF file");
    elf.section_headers
        .iter()
        .filter(|sh| sh.sh_flags & u64::from(goblin::elf::section_header::SHF_EXECINSTR) != 0)
        .filter_map(|sh| elf.shdr_strtab.get_at(sh.sh_name))
        .map(str::to_string)
        .collect()
}

#[test]
fn a_function_with_a_part_in_another_section_runs_as_before() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for pie in ["-no-pie", "-pie"] {
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "split", SRC, &["-O1", pie]);
        // The fixture is what it says: the linker kept the section apart.
        let sections = code_sections(&original);
        assert!(
            sections.iter().any(|name| name == "cold_parts"),
            "{pie}: {sections:?}"
        );

        let rewritten = dir.path().join("split.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(
            result.blocks_instrumented > 0,
            "{pie}: nothing instrumented"
        );
        // Without an argument every part runs but the cold part's fourth call; with a
        // negative number that one runs too.
        assert_same_behaviour(&original, &rewritten, &[]);
        assert_same_behaviour(&original, &rewritten, &["-7"]);
        assert_same_behaviour(&original, &rewritten, &["7"]);
    }
}

/// The code that is left alone is named, with its size: a file that has most of its code
/// outside `.text` reports little coverage, and nothing else says why.
#[test]
fn code_that_is_not_instrumented_is_named() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), "split", SRC, &["-O1"]);
    let out = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&original)
        .arg("-o")
        .arg(dir.path().join("split.cov"))
        .env("NO_COLOR", "1")
        .output()
        .expect("run truant");
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    for words in [
        "cold_parts (",
        "bytes of code are in other sections than .text",
        "not instrumented",
    ] {
        assert!(said.contains(words), "{words:?} is missing:\n{said}");
    }

    // A program with nothing but `.text` gets no such line.
    let plain = compile_bin(dir.path(), "plain", "int main(void) { return 0; }\n");
    let out = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&plain)
        .arg("-o")
        .arg(dir.path().join("plain.cov"))
        .env("NO_COLOR", "1")
        .output()
        .expect("run truant");
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    assert!(!said.contains("other sections"), "{said}");
}
