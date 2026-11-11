//! Hooking a function that a PE program imports, by its name.
//!
//! A program reaches an imported function through a thunk in its own code: one indirect
//! jump through the import's slot of the import address table, which the loader fills.
//! The thunk is to a PE file what a PLT stub is to an ELF file, and `target = "puts"` means
//! the same thing in both: hook the stub that the program calls the import through.
//!
//! The 64-bit thunk addresses the slot relative to the instruction (`jmp [rip + d]`), the
//! 32-bit one absolutely (`jmp [slot]`). The same two opcode bytes, read two ways.
//!
//! The tests run the programs under Wine and skip when Wine or MinGW is missing. The
//! handlers are the probes of `hook_probe`, which store a known value in the register
//! context.

mod common;
mod hook_probe;

use std::path::Path;

use hook_probe::{OK_VALUE, Style, exit_code_of, probe_win32, probe_win64, toml_bytes};
use truant::{RewriteConfig, rewrite};

/// Calls `puts`, which the C runtime DLL exports, and returns what it returned.
const SRC: &str = r#"
#include <stdio.h>
int main(void) {
    return puts("from puts");
}
"#;

fn hook_config(input: &Path, output: &Path, hooks: &Path) -> RewriteConfig {
    RewriteConfig {
        hooks: Some(hooks.to_path_buf()),
        no_coverage: true,
        ..common::coverage_config(input, output)
    }
}

/// A hook on `puts`, by name, with a probe as the handler. The probe stores `OK_VALUE` in
/// the context field that holds the return value (`rax` or `eax`).
fn hook_on_puts(dir: &Path, bits: u32, mode: &str) -> std::path::PathBuf {
    let probe = if bits == 32 {
        probe_win32(28, Style::Set)
    } else {
        probe_win64(0, Style::Set)
    };
    common::write_hooks(
        dir,
        mode,
        &format!(
            "[[hook]]\ntarget = \"puts\"\nmode = \"{mode}\"\nshellcode = {}\n",
            toml_bytes(&probe)
        ),
    )
}

fn an_import_is_hooked_by_name(bits: u32) {
    if !common::require_wine_pe(bits == 32) {
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "imp", SRC, bits, &["-O0"])
        .expect("MinGW compile failed");
    let original = common::run_wine_capture(&exe, &[]);
    assert_eq!(
        String::from_utf8_lossy(&original.stdout).trim_end(),
        "from puts",
        "the original: {}",
        original.describe()
    );
    assert_ne!(original.code, Some(exit_code_of(OK_VALUE as u32)));

    // A replace hook: the probe runs in place of `puts` and its value is what the program
    // returns. Nothing is printed, because `puts` itself never runs.
    let hooks = hook_on_puts(td.path(), bits, "replace");
    let output = td.path().join("replace_out.exe");
    let result = rewrite(&hook_config(&exe, &output, &hooks))
        .unwrap_or_else(|e| panic!("{bits}-bit: `target = \"puts\"` was not resolved: {e:#}"));
    assert_eq!(result.hooks_applied, 1);
    let replaced = common::run_wine_capture(&output, &[]);
    assert_eq!(
        replaced.code,
        Some(exit_code_of(OK_VALUE as u32)),
        "{bits}-bit: the hook on puts did not run: {}",
        replaced.describe()
    );
    assert!(
        replaced.stdout.is_empty(),
        "{bits}-bit: puts still ran: {}",
        replaced.describe()
    );

    // A pre hook: the probe runs, then the thunk's own jump, moved into the trampoline,
    // still has to reach `puts`. The program behaves as the original does.
    let hooks = hook_on_puts(td.path(), bits, "pre");
    let output = td.path().join("pre_out.exe");
    let result = rewrite(&hook_config(&exe, &output, &hooks)).expect("pre hook on puts");
    assert_eq!(result.hooks_applied, 1);
    let hooked = common::run_wine_capture(&output, &[]);
    assert_eq!(
        (hooked.code, &hooked.stdout),
        (original.code, &original.stdout),
        "{bits}-bit: with a pre hook on puts: {}",
        hooked.describe()
    );
}

#[test]
fn an_import_of_a_64_bit_program_is_hooked_by_name() {
    an_import_is_hooked_by_name(64);
}

#[test]
fn an_import_of_a_32_bit_program_is_hooked_by_name() {
    an_import_is_hooked_by_name(32);
}

/// The Windows headers declare every API function `__declspec(dllimport)`, so the compiler
/// calls it through the import address table and no thunk is needed. A 32-bit MinGW program
/// then has no thunk for it at all. The name is imported, but there is no code of the
/// program's own to hook, and the error has to say that rather than "not found".
#[test]
fn an_import_without_a_thunk_is_explained() {
    if !common::mingw32_available() {
        eprintln!("SKIP: i686-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let src = r#"
#include <windows.h>
int main(void) {
    Sleep(1);
    return 0;
}
"#;
    let exe =
        common::compile_pe_with(td.path(), "api", src, 32, &["-O0"]).expect("MinGW compile failed");
    let data = std::fs::read(&exe).unwrap();
    let ctx = truant::pe::PeContext::parse(&data).unwrap();
    let sleep = ctx
        .imports
        .iter()
        .find(|imp| imp.name == "Sleep")
        .expect("the program imports Sleep");
    if truant::pe::find_iat_thunk(&data, &ctx, sleep.iat_rva).is_some() {
        eprintln!("SKIP: this MinGW links a thunk for Sleep");
        return;
    }

    let hooks = common::write_hooks(
        td.path(),
        "sleep",
        "[[hook]]\ntarget = \"Sleep\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
    );
    let output = td.path().join("out.exe");
    let err = rewrite(&hook_config(&exe, &output, &hooks))
        .expect_err("there is no thunk of Sleep to hook");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("'Sleep' is imported from")
            && msg.to_ascii_lowercase().contains("kernel32")
            && msg.contains("import address table"),
        "unhelpful error: {msg}"
    );
    assert!(!output.exists());
}

/// A name that the program neither exports nor imports is still an error that says so.
#[test]
fn a_name_that_is_not_imported_is_not_found() {
    for bits in [64, 32] {
        let have = if bits == 32 {
            common::mingw32_available()
        } else {
            common::mingw_available()
        };
        if !have {
            eprintln!("SKIP: no MinGW compiler for {bits}-bit Windows");
            continue;
        }
        let td = common::test_dir();
        let exe = common::compile_pe_with(td.path(), "imp", SRC, bits, &["-O0"])
            .expect("MinGW compile failed");
        let hooks = common::write_hooks(
            td.path(),
            "missing",
            "[[hook]]\ntarget = \"no_such_function\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
        );
        let output = td.path().join("out.exe");
        let err = rewrite(&hook_config(&exe, &output, &hooks))
            .expect_err("an unknown name must not resolve");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("'no_such_function' not found"),
            "{bits}-bit: {msg}"
        );
        assert!(!output.exists());
    }
}
