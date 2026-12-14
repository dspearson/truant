//! B4: which hooks may share a target.
//!
//! Hooks on one address are chained into a single trampoline. Pre and post hooks chain
//! (README: "called in declaration order"). Several `replace` hooks on one target used to
//! be accepted and run one after the other, so the later handler silently overwrote the
//! result of the earlier one and the original function never ran; `replace` mixed with
//! `pre`/`post` and `return` mixed with anything were refused only when the trampoline was
//! generated ("patching failed: ... trampoline generation failed"), and by the PE patcher
//! only with a warning.
//!
//! All three are now errors when the hooks are resolved, naming the hooks involved, for
//! ELF, Mach-O and PE alike. The chain generators refuse too (unit tests in
//! `hook_trampoline.rs`).
//!
//! Run with: cargo test --test hook_chain_e2e -- --test-threads=1

// The handlers are x86 machine code and the programs are built for the host: this runs
// where it was verified, on x86-64 Linux (the Windows cases run there too, under Wine).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;
mod hook_probe;
mod shellcode;

use std::path::Path;

use common::*;
use hook_probe::toml_bytes;
use shellcode::*;

const PROGRAM: &str = r#"
__attribute__((noinline)) int f(int x) { return x + 1; }
__attribute__((noinline)) int g(int x) { return x * 2; }
int main(void) { return f(1) + g(3); }
"#;

fn try_rewrite(input: &Path, output: &Path, hooks: &Path) -> Result<truant::RewriteResult, String> {
    let config = truant::RewriteConfig {
        input: input.to_path_buf(),
        output: output.to_path_buf(),
        forkserver: false,
        dry_run: false,
        heap_san: false,
        sidecar_san: false,
        persistent_addr: None,
        persistent_count: 1000,
        defer: false,
        #[cfg(feature = "coverage")]
        validate: false,
        instrument_modules: None,
        patch_filter: Default::default(),
        hooks: Some(hooks.to_path_buf()),
        no_coverage: true,
    };
    truant::rewrite(&config).map_err(|e| format!("{e:#}"))
}

fn hook(target: &str, mode: &str, code: &[u8]) -> String {
    format!(
        "[[hook]]\ntarget = \"{target}\"\nmode = \"{mode}\"\nshellcode = {}\n",
        toml_bytes(code)
    )
}

/// Rewrite `PROGRAM` with `config` and return the error, which must exist.
fn refused(name: &str, config: &str) -> String {
    let td = test_dir();
    let input = compile_bin_flags(td.path(), name, PROGRAM, &["-O0"]);
    let output = td.path().join("out");
    let hooks = write_hooks(td.path(), name, config);
    let err = try_rewrite(&input, &output, &hooks).expect_err(config);
    assert!(!output.exists(), "{name}: no output on error");
    assert!(
        !err.contains("panicked"),
        "{name}: refused with a panic: {err}"
    );
    err
}

#[test]
fn two_replace_hooks_on_one_target_are_refused() {
    let td = test_dir();
    let probe = compile_bin_flags(td.path(), "chain_probe", PROGRAM, &["-O0"]);
    let f_va = find_symbol_va(&probe, "f").expect("f");

    // By name twice, and by name plus the same function's address.
    for (name, second) in [
        ("by_name", "f".to_string()),
        ("by_address", format!("0x{f_va:x}")),
    ] {
        let err = refused(
            &format!("two_replace_{name}"),
            &format!(
                "{}{}",
                hook("f", "replace", RETURN_7),
                hook(&second, "replace", RETURN_99)
            ),
        );
        assert!(
            err.contains("hook[0]") && err.contains("hook[1]"),
            "{name}: the error must name both hooks: {err}"
        );
        assert!(err.contains("replace"), "{name}: {err}");
        assert!(
            err.contains(&format!("0x{f_va:x}")),
            "{name}: and the address: {err}"
        );
    }
}

#[test]
fn replace_cannot_share_a_target_with_other_hooks() {
    for (name, first, second) in [
        ("replace_then_pre", "replace", "pre"),
        ("pre_then_replace", "pre", "replace"),
        ("replace_then_post", "replace", "post"),
    ] {
        let err = refused(
            name,
            &format!("{}{}", hook("f", first, NOP), hook("f", second, NOP)),
        );
        assert!(err.contains("replace"), "{name}: {err}");
        assert!(err.contains("another hook"), "{name}: {err}");
        assert!(
            !err.contains("trampoline generation failed"),
            "{name}: refused when resolving, not when generating: {err}"
        );
    }
}

#[test]
fn return_cannot_share_a_target_with_other_hooks() {
    for (name, first, second) in [
        ("return_then_pre", "return", "pre"),
        ("pre_then_return", "pre", "return"),
        ("return_twice", "return", "return"),
    ] {
        let err = refused(
            name,
            &format!("{}{}", hook("f", first, NOP), hook("f", second, NOP)),
        );
        assert!(err.contains("return"), "{name}: {err}");
        assert!(err.contains("another hook"), "{name}: {err}");
        assert!(
            !err.contains("trampoline generation failed"),
            "{name}: {err}"
        );
    }
}

#[test]
fn pre_and_post_chains_and_separate_targets_still_work() {
    let td = test_dir();
    let input = compile_bin_flags(td.path(), "chain_ok", PROGRAM, &["-O0"]);
    // f(1) + g(3) = 2 + 6
    assert_eq!(run(&input), 8);

    let cases: [(&str, String, i32); 5] = [
        // two pre hooks: f's argument grows by 10 twice -> f(21) = 22
        (
            "pre_pre",
            format!(
                "{}{}",
                hook("f", "pre", ADD_10_TO_ARG),
                hook("f", "pre", ADD_10_TO_ARG)
            ),
            22 + 6,
        ),
        // pre + post on one target
        (
            "pre_post",
            format!(
                "{}{}",
                hook("f", "pre", ADD_10_TO_ARG),
                hook("f", "post", NOP)
            ),
            12 + 6,
        ),
        // post + pre, the other order
        (
            "post_pre",
            format!(
                "{}{}",
                hook("f", "post", NOP),
                hook("f", "pre", ADD_10_TO_ARG)
            ),
            12 + 6,
        ),
        // a replace on one function and a pre on another are not sharing anything
        (
            "replace_and_pre_elsewhere",
            format!(
                "{}{}",
                hook("f", "replace", RETURN_7),
                hook("g", "pre", ADD_10_TO_ARG)
            ),
            7 + 26,
        ),
        // a replace and a return hook on different functions
        (
            "replace_and_return_elsewhere",
            format!(
                "{}{}",
                hook("f", "replace", RETURN_99),
                hook("g", "return", NOP)
            ),
            99 + 6,
        ),
    ];
    for (name, config, expected) in cases {
        let output = td.path().join(format!("{name}_out"));
        let hooks = write_hooks(td.path(), name, &config);
        try_rewrite(&input, &output, &hooks).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(run(&output), expected, "{name}");
    }
}

// ---------------------------------------------------------------------------
// PE: the resolver refuses, whatever the patcher does with a failed hook
// ---------------------------------------------------------------------------

#[test]
fn pe_images_refuse_two_replace_hooks_too() {
    for (gcc, symbol, shellcode) in [
        ("x86_64-w64-mingw32-gcc", "f", RETURN_7),
        ("i686-w64-mingw32-gcc", "_f", RETURN_7),
    ] {
        let available = std::process::Command::new(gcc)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !available {
            eprintln!("SKIP: needs {gcc}");
            continue;
        }
        let td = test_dir();
        let input = hook_probe::mingw_compile(gcc, td.path(), "chain_pe", PROGRAM)
            .expect("compile the PE fixture");
        let va = find_symbol_va(&input, symbol).unwrap_or_else(|| panic!("{symbol} not found"));
        let target = format!("0x{va:x}");
        let config = format!(
            "{}{}",
            hook(&target, "replace", shellcode),
            hook(&target, "replace", shellcode)
        );
        let hooks = write_hooks(td.path(), "chain_pe", &config);
        let output = td.path().join("chain_pe_out.exe");
        let err = try_rewrite(&input, &output, &hooks).expect_err("two replace hooks");
        assert!(
            err.contains("hook[0]") && err.contains("hook[1]"),
            "{gcc}: {err}"
        );
        assert!(err.contains("replace"), "{gcc}: {err}");
        assert!(!output.exists(), "{gcc}: no output on error");
    }
}
