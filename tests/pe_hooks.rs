//! Hooks in PE files: what the rewrite reports, when it refuses, and (under Wine) what the
//! hooked program does.

mod common;

use std::path::Path;

use truant::rewrite;

/// A function whose first instruction is a call. A post hook runs the displaced instructions
/// first and then its handler, so a call in the displaced bytes would never return to the
/// trampoline: no trampoline can be built for it.
///
/// `{p}` is what the compiler puts in front of a C name in assembly: nothing for 64-bit
/// Windows, an underscore for 32-bit.
const CALL_FIRST_SRC: &str = r#"
#include <stdio.h>
__attribute__((noinline)) int helper_fn(void) { puts("helper"); return 3; }
__asm__(".text\n"
        ".globl {p}callfirst\n"
        "{p}callfirst:\n"
        "  call {p}helper_fn\n"
        "  ret\n");
extern int callfirst(void);
int main(void) { return callfirst(); }
"#;

fn hook_config(input: &Path, output: &Path, hooks: &Path) -> truant::RewriteConfig {
    let mut cfg = common::coverage_config(input, output);
    cfg.hooks = Some(hooks.to_path_buf());
    cfg.no_coverage = true;
    cfg
}

/// True when the MinGW compiler for `bits`-bit Windows is installed; prints a note otherwise.
fn have_mingw(bits: u32) -> bool {
    let (have, gcc) = if bits == 32 {
        (common::mingw32_available(), "i686-w64-mingw32-gcc")
    } else {
        (common::mingw_available(), "x86_64-w64-mingw32-gcc")
    };
    if !have {
        eprintln!("SKIP: {gcc} is not installed");
    }
    have
}

fn a_hook_whose_trampoline_cannot_be_built_is_an_error(bits: u32) {
    if !have_mingw(bits) {
        return;
    }
    let td = common::test_dir();
    let src = CALL_FIRST_SRC.replace("{p}", if bits == 32 { "_" } else { "" });
    let exe = common::compile_pe_with(td.path(), "callfirst", &src, bits, &["-O1"])
        .expect("MinGW compile failed");
    let va = common::find_symbol_va(&exe, "callfirst").expect("nm finds callfirst");
    let hooks = common::write_hooks(
        td.path(),
        "post_on_call",
        &format!("[[hook]]\ntarget = \"{va:#x}\"\nmode = \"post\"\nshellcode = [0xC3]\n"),
    );

    let output = td.path().join("out.exe");
    let err = rewrite(&hook_config(&exe, &output, &hooks))
        .expect_err("a hook that cannot be applied must fail the rewrite");
    let msg = format!("{err:#}");
    assert!(
        msg.contains(&format!("hook at {va:#x}")) && msg.contains("trampoline generation failed"),
        "unhelpful error: {msg}"
    );
    assert!(!output.exists(), "no output may be left behind");

    // The same hook as a pre hook can be built (the call is the last displaced instruction
    // and is redirected), so it is the trampoline that was refused, not the target.
    let pre = common::write_hooks(
        td.path(),
        "pre_on_call",
        &format!("[[hook]]\ntarget = \"{va:#x}\"\nmode = \"pre\"\nshellcode = [0xC3]\n"),
    );
    let result = rewrite(&hook_config(&exe, &output, &pre)).expect("a pre hook on the call");
    assert_eq!(result.hooks_applied, 1);
    assert!(output.exists());
}

#[test]
fn a_hook_whose_trampoline_cannot_be_built_is_an_error_in_a_64_bit_image() {
    a_hook_whose_trampoline_cannot_be_built_is_an_error(64);
}

#[test]
fn a_hook_whose_trampoline_cannot_be_built_is_an_error_in_a_32_bit_image() {
    a_hook_whose_trampoline_cannot_be_built_is_an_error(32);
}

/// A function that traps behind its first two instructions, which are shorter than the
/// patch of a hook: the patch would take the trap along, and it would trap in the added
/// code, at an address that whatever handles it knows nothing of.
const TRAP_FIRST_SRC: &str = r#"
__asm__(".text\n"
        ".globl {p}trapfirst\n"
        "{p}trapfirst:\n"
        "  movl %ecx, %eax\n"
        "  incl %eax\n"
        "  ud2\n"
        "  ret\n");
extern int trapfirst(int);
int main(int argc, char **argv) { (void)argv; return argc > 5 ? trapfirst(argc) : 0; }
"#;

fn a_hook_that_would_carry_off_a_trap_is_refused(bits: u32) {
    if !have_mingw(bits) {
        return;
    }
    let td = common::test_dir();
    let src = TRAP_FIRST_SRC.replace("{p}", if bits == 32 { "_" } else { "" });
    let exe = common::compile_pe_with(td.path(), "trapfirst", &src, bits, &["-O1"])
        .expect("MinGW compile failed");
    let va = common::find_symbol_va(&exe, "trapfirst").expect("nm finds trapfirst");
    let hooks = common::write_hooks(
        td.path(),
        "over_a_trap",
        &format!("[[hook]]\ntarget = \"{va:#x}\"\nmode = \"pre\"\nshellcode = [0xC3]\n"),
    );
    let output = td.path().join("out.exe");
    let err = rewrite(&hook_config(&exe, &output, &hooks)).expect_err("a hook over a trap");
    let msg = format!("{err:#}");
    assert!(msg.contains("only traps"), "unhelpful error: {msg}");
    assert!(!output.exists(), "no output may be left behind");
}

#[test]
fn a_hook_that_would_carry_off_a_trap_is_refused_in_a_64_bit_image() {
    a_hook_that_would_carry_off_a_trap_is_refused(64);
}

#[test]
fn a_hook_that_would_carry_off_a_trap_is_refused_in_a_32_bit_image() {
    a_hook_that_would_carry_off_a_trap_is_refused(32);
}

/// The 32-bit generator has no trampoline for a pre and a post hook on one address (the
/// 64-bit one has). That, too, has to stop the rewrite: it used to be a warning, and the
/// output then ran without the hooks the user asked for.
#[test]
fn hooks_a_32_bit_image_cannot_chain_are_an_error() {
    if !have_mingw(32) {
        return;
    }
    let td = common::test_dir();
    let src = r#"
__declspec(dllexport) int target_func(void) { return 42; }
int main(void) { return target_func(); }
"#;
    let exe = common::compile_pe_with(td.path(), "mixed", src, 32, &["-O0"]).expect("compile");
    let hooks = common::write_hooks(
        td.path(),
        "mixed",
        r#"
[[hook]]
target = "target_func"
mode = "pre"
shellcode = [0xC3]

[[hook]]
target = "target_func"
mode = "post"
shellcode = [0xC3]
"#,
    );
    let output = td.path().join("out.exe");
    let err = rewrite(&hook_config(&exe, &output, &hooks))
        .expect_err("a chain the generator cannot build must fail the rewrite");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("chained hooks at") && msg.contains("trampoline generation failed"),
        "unhelpful error: {msg}"
    );
    assert!(!output.exists(), "no output may be left behind");

    // Two hooks of one mode are a chain the 32-bit generator does build, and both count.
    let same = common::write_hooks(
        td.path(),
        "same",
        r#"
[[hook]]
target = "target_func"
mode = "pre"
shellcode = [0xC3]

[[hook]]
target = "target_func"
mode = "pre"
shellcode = [0xC3]
"#,
    );
    let result = rewrite(&hook_config(&exe, &output, &same)).expect("a chain of two pre hooks");
    assert_eq!(result.hooks_applied, 2);
}

#[test]
fn every_hook_in_a_chain_counts_as_applied() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let src = r#"
__declspec(dllexport) int target_func(void) { return 42; }
int main(void) { return target_func(); }
"#;
    let exe = common::compile_pe_with(td.path(), "chain", src, 64, &["-O1"]).expect("compile");
    let hooks = common::write_hooks(
        td.path(),
        "chain",
        r#"
[[hook]]
target = "target_func"
mode = "pre"
shellcode = [0xC3]

[[hook]]
target = "target_func"
mode = "pre"
shellcode = [0xC3]

[[hook]]
target = "target_func"
mode = "post"
shellcode = [0xC3]
"#,
    );
    let output = td.path().join("out.exe");
    let result = common::rewrite_pe_no_cov(&exe, &output, &hooks);
    assert_eq!(
        result.hooks_applied, 3,
        "three hooks share one trampoline and all three are active"
    );
}
