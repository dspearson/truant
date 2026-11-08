//! Hooks in PE files: what the rewrite reports, when it refuses, and (under Wine) what the
//! hooked program does.

mod common;

use std::path::Path;

use truant::rewrite;

/// A function whose first instruction is a call. A post hook runs the displaced instructions
/// first and then its handler, so a call in the displaced bytes would never return to the
/// trampoline: no trampoline can be built for it.
const CALL_FIRST_SRC: &str = r#"
#include <stdio.h>
__attribute__((noinline)) int helper_fn(void) { puts("helper"); return 3; }
__asm__(".text\n"
        ".globl callfirst\n"
        "callfirst:\n"
        "  call helper_fn\n"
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

#[test]
fn a_hook_whose_trampoline_cannot_be_built_is_an_error() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "callfirst", CALL_FIRST_SRC, 64, &["-O1"])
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
