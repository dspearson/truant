//! Options that a PE rewrite refuses, or accepts only with a warning.
//!
//! The tests need MinGW to build their inputs and skip without it; nothing is run.

mod common;

use std::path::{Path, PathBuf};

use truant::{RewriteConfig, rewrite};

const SRC: &str = r#"
#include <stdio.h>
__declspec(dllexport) int fuzz_one(int n) {
    int total = 0;
    for (int i = 0; i < n; i++) total += (i % 3 == 0) ? i : 1;
    return total;
}
int main(int argc, char **argv) {
    (void)argv;
    printf("%d\n", fuzz_one(argc + 20));
    return 0;
}
"#;

/// Build the program for `bits` and return it with the address of `fuzz_one`.
fn build(dir: &Path, bits: u32) -> Option<(PathBuf, u64)> {
    let have = if bits == 32 {
        common::mingw32_available()
    } else {
        common::mingw_available()
    };
    if !have {
        eprintln!("SKIP: no MinGW compiler for {bits}-bit Windows");
        return None;
    }
    let exe = common::compile_pe_with(dir, &format!("persist{bits}"), SRC, bits, &["-O1"])
        .expect("MinGW compile failed");
    let data = std::fs::read(&exe).unwrap();
    let pe = goblin::pe::PE::parse(&data).expect("the program parses");
    let export = pe
        .exports
        .iter()
        .find(|e| e.name == Some("fuzz_one"))
        .expect("the program exports fuzz_one");
    Some((exe, pe.image_base as u64 + export.rva as u64))
}

fn persistent_config(input: &Path, output: &Path, addr: u64, dry_run: bool) -> RewriteConfig {
    RewriteConfig {
        persistent_addr: Some(addr),
        persistent_count: 100,
        dry_run,
        ..common::coverage_config(input, output)
    }
}

/// The persistent wrapper generated for a 32-bit PE file does not work: the rewritten program
/// fails every time it reaches the function. Until the wrapper is rewritten the option is
/// refused, with the reason, instead of producing such a program.
#[test]
fn persistent_mode_is_refused_for_a_32_bit_pe_file() {
    let td = common::test_dir();
    let Some((exe, fuzz_one)) = build(td.path(), 32) else {
        return;
    };
    let output = td.path().join("out.exe");
    for dry_run in [false, true] {
        let err = rewrite(&persistent_config(&exe, &output, fuzz_one, dry_run))
            .expect_err("persistent mode on a 32-bit PE file must be refused");
        let message = format!("{err:#}");
        assert!(
            message.contains("--persistent-addr") && message.contains("32-bit PE"),
            "dry_run {dry_run}: {message}"
        );
        assert!(!output.exists(), "dry_run {dry_run}: an output was written");
    }

    // The same program is fine without the option.
    rewrite(&common::coverage_config(&exe, &output)).expect("plain coverage rewrite");
    assert!(output.exists());
}

/// A 64-bit PE file still gets its wrapper (it works for some targets when a fuzzer drives
/// it); the rewrite warns. This pins that the refusal above is for 32-bit files only.
#[test]
fn persistent_mode_is_still_generated_for_a_64_bit_pe_file() {
    let td = common::test_dir();
    let Some((exe, fuzz_one)) = build(td.path(), 64) else {
        return;
    };
    let output = td.path().join("out.exe");
    let result = rewrite(&persistent_config(&exe, &output, fuzz_one, false))
        .expect("persistent rewrite of a 64-bit PE file");
    assert!(result.persistent_mode);
    assert!(output.exists());
}

/// Two exported functions, so that hooks can name them.
const TWO_FUNCTIONS: &str = r#"
#include <stdio.h>
__declspec(dllexport) int first(int n) {
    int total = 0;
    for (int i = 0; i < n; i++) total += i ^ 5;
    return total;
}
__declspec(dllexport) int second(int n) {
    int total = 1;
    for (int i = 0; i < n; i++) total += i * 7;
    return total;
}
int main(int argc, char **argv) {
    (void)argv;
    printf("%d\n", first(argc + 20) + second(argc));
    return 0;
}
"#;

fn build_two_functions(dir: &Path, bits: u32) -> Option<PathBuf> {
    let have = if bits == 32 {
        common::mingw32_available()
    } else {
        common::mingw_available()
    };
    if !have {
        eprintln!("SKIP: no MinGW compiler for {bits}-bit Windows");
        return None;
    }
    Some(
        common::compile_pe_with(dir, &format!("two{bits}"), TWO_FUNCTIONS, bits, &["-O0"])
            .expect("MinGW compile failed"),
    )
}

const TWO_HANDLERS: &str = r#"
[hooks]
library = "handlers.dll"

[[hook]]
target = "first"
mode = "pre"
handler = "on_first"

[[hook]]
target = "second"
mode = "pre"
handler = "on_second"
"#;

const ONE_HANDLER: &str = r#"
[hooks]
library = "handlers.dll"

[[hook]]
target = "first"
mode = "pre"
handler = "on_first"

[[hook]]
target = "second"
mode = "pre"
shellcode = [0xC3]
"#;

/// The handler addresses of a 32-bit image are 4 bytes apart for the hook trampolines and
/// 8 bytes apart for the start-up code that fills them in, so only the first handler is
/// called through the slot that holds its address. That is not repaired; a second library
/// handler is refused instead of written into a program that calls a wrong address. One
/// library handler next to shellcode handlers is fine, and so are two in a 64-bit image.
#[test]
fn a_32_bit_pe_file_takes_one_library_handler() {
    let td = common::test_dir();
    let Some(exe) = build_two_functions(td.path(), 32) else {
        return;
    };
    let output = td.path().join("out32.exe");
    let two = common::write_hooks(td.path(), "two", TWO_HANDLERS);
    let one = common::write_hooks(td.path(), "one", ONE_HANDLER);

    for dry_run in [false, true] {
        let config = RewriteConfig {
            hooks: Some(two.clone()),
            dry_run,
            ..common::coverage_config(&exe, &output)
        };
        let err = format!(
            "{:#}",
            rewrite(&config).expect_err("two library handlers in a 32-bit image")
        );
        assert!(
            err.contains("32-bit PE") && err.contains("library handler"),
            "dry run {dry_run}: {err}"
        );
        assert!(!output.exists(), "a refused rewrite left an output");
    }

    let config = RewriteConfig {
        hooks: Some(one),
        ..common::coverage_config(&exe, &output)
    };
    let result = rewrite(&config).expect("one library handler and one shellcode handler");
    assert_eq!(result.hooks_applied, 2);

    let Some(exe64) = build_two_functions(td.path(), 64) else {
        return;
    };
    let output64 = td.path().join("out64.exe");
    let config = RewriteConfig {
        hooks: Some(two),
        ..common::coverage_config(&exe64, &output64)
    };
    let result = rewrite(&config).expect("two library handlers in a 64-bit image");
    assert_eq!(result.hooks_applied, 2);
}

/// `--instrument-modules` selects functions by symbol name. For a PE file the option was
/// ignored without a word and the whole image was instrumented. It is refused instead.
#[test]
fn a_function_name_filter_is_refused_for_a_pe_file() {
    for bits in [64, 32] {
        let dir = common::test_dir();
        let Some((exe, _)) = build(dir.path(), bits) else {
            return;
        };
        let out = dir.path().join("filtered.exe");
        let config = RewriteConfig {
            instrument_modules: Some(vec!["fuzz_one".to_string()]),
            ..common::coverage_config(&exe, &out)
        };
        let error = rewrite(&config).expect_err("the filter cannot be honoured");
        let message = format!("{error:#}");
        assert!(
            message.contains("--instrument-modules") && message.contains("PE"),
            "{bits}-bit: {message}"
        );
        assert!(
            !out.exists(),
            "{bits}-bit: a refused rewrite leaves no file"
        );
    }
}
