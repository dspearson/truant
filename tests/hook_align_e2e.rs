//! B1: a hook handler must be entered with an ABI-aligned stack, whatever `rsp` was at
//! the hook site.
//!
//! The trampolines used to align with a fixed `sub rsp, 8`, which is only right when the
//! site is a function entry (`rsp % 16 == 8`). A post hook behind `push rbp`, a hook in
//! the middle of a function and the chained forms entered the handler off by 8, which
//! faults on the first aligned SSE access in the handler (printf with floating-point
//! arguments, `movaps` spills, ...).
//!
//! The handlers here are shellcode probes (`hook_probe`): they test `rsp % 16` on entry
//! and record the verdict in a RegContext field that the hooked code then returns, so a
//! misaligned call changes the exit code. Each case also has the "no hook ran" answer, so
//! a probe that never fires cannot pass.
//!
//! Run with: cargo test --test hook_align_e2e -- --test-threads=1

// The handlers are x86 machine code and the programs are built for the host: this runs
// where it was verified, on x86-64 Linux (the Windows cases run there too, under Wine).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;
mod hook_probe;

use common::*;
use hook_probe::*;

/// Register offsets inside the x86-64 RegContext.
const RAX: u8 = 0;
const RDI: u8 = 40;

/// Functions written so that `rsp` at the hook site has a known alignment:
///
/// * `f_even`: the site is the function entry, `rsp % 16 == 8`.
/// * `f_odd_site`: the site is behind a `push`, `rsp % 16 == 0` (a mid-function hook, and
///   what a post hook sees after the displaced `push rbp`).
///
/// Both return their first argument, so a handler that edits `rdi` (pre/post) or `rax`
/// (replace/return) is visible in the exit code.
fn fixture(call: &str) -> String {
    format!(
        r#"
__attribute__((naked, noinline)) int f_even(int x) {{
    __asm__ volatile(
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"   /* 5-byte nop: the hook window */
        "mov %edi, %eax\n\t"
        "ret");
}}
__attribute__((naked, noinline)) int f_odd(int x) {{
    __asm__ volatile(
        "push %rbx\n\t"
        ".globl f_odd_site\n\t"
        ".type f_odd_site, @function\n\t"
        "f_odd_site:\n\t"
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"   /* 5-byte nop: the hook window */
        "mov %edi, %eax\n\t"
        "pop %rbx\n\t"
        "ret");
}}
int main(void) {{ return {call}; }}
"#
    )
}

/// Compile the fixture, hook `target` as described by `hooks` (TOML text without the
/// target line) and return the exit code of the hooked program.
fn run_hooked(name: &str, call: &str, hooks: &str) -> i32 {
    let td = test_dir();
    let input = compile_bin_flags(td.path(), name, &fixture(call), &["-O0"]);
    let output = bin_path(td.path(), &format!("{name}_out"));
    let hooks = write_hooks(td.path(), name, hooks);
    let result = rewrite_no_cov(&input, &output, &hooks);
    assert!(result.hooks_applied >= 1, "no hook applied");
    run(&output)
}

fn hook_toml(target: &str, mode: &str, probe: &[u8]) -> String {
    format!(
        "[[hook]]\ntarget = \"{target}\"\nmode = \"{mode}\"\nshellcode = {}\n",
        toml_bytes(probe)
    )
}

/// The exit code when every call into a handler is aligned: `5` plus one `OK_VALUE`
/// per probe.
fn aligned(probes: u32) -> i32 {
    exit_code_of(5 + OK_VALUE as u32 * probes)
}

#[test]
fn pre_hook_at_function_entry_is_aligned() {
    let code = run_hooked(
        "al_pre_entry",
        "f_even(5)",
        &hook_toml("f_even", "pre", &probe_sysv(RDI, Style::Add)),
    );
    assert_eq!(code, aligned(1), "pre hook at a function entry");
}

#[test]
fn post_hook_is_aligned() {
    let code = run_hooked(
        "al_post",
        "f_even(5)",
        &hook_toml("f_even", "post", &probe_sysv(RDI, Style::Add)),
    );
    assert_eq!(code, aligned(1), "post hook");
}

#[test]
fn pre_hook_in_the_middle_of_a_function_is_aligned() {
    let code = run_hooked(
        "al_pre_mid",
        "f_odd(5)",
        &hook_toml("f_odd_site", "pre", &probe_sysv(RDI, Style::Add)),
    );
    assert_eq!(code, aligned(1), "pre hook with rsp % 16 == 0 at the site");
}

#[test]
fn post_hook_in_the_middle_of_a_function_is_aligned() {
    let code = run_hooked(
        "al_post_mid",
        "f_odd(5)",
        &hook_toml("f_odd_site", "post", &probe_sysv(RDI, Style::Add)),
    );
    assert_eq!(code, aligned(1), "post hook with rsp % 16 == 0 at the site");
}

#[test]
fn replace_hook_is_aligned() {
    let code = run_hooked(
        "al_replace",
        "f_even(5)",
        &hook_toml("f_even", "replace", &probe_sysv(RAX, Style::Set)),
    );
    assert_eq!(code, exit_code_of(OK_VALUE as u32), "replace hook");
}

#[test]
fn return_hook_is_aligned() {
    let code = run_hooked(
        "al_return",
        "f_even(5)",
        &hook_toml("f_even", "return", &probe_sysv(RAX, Style::Add)),
    );
    assert_eq!(code, aligned(1), "return hook");
}

#[test]
fn chained_hooks_are_aligned() {
    let toml = format!(
        "{}\n{}",
        hook_toml("f_odd_site", "pre", &probe_sysv(RDI, Style::Add)),
        hook_toml("f_odd_site", "pre", &probe_sysv(RDI, Style::Add)),
    );
    assert_eq!(
        run_hooked("al_chain", "f_odd(5)", &toml),
        aligned(2),
        "two chained pre hooks"
    );
}

#[test]
fn mixed_pre_post_chain_is_aligned() {
    let toml = format!(
        "{}\n{}",
        hook_toml("f_odd_site", "pre", &probe_sysv(RDI, Style::Add)),
        hook_toml("f_odd_site", "post", &probe_sysv(RDI, Style::Add)),
    );
    assert_eq!(
        run_hooked("al_mixed", "f_odd(5)", &toml),
        aligned(2),
        "pre + post chain"
    );
}

/// A real compiled handler (what the README shows): `__builtin_frame_address(0)` of a
/// frame-pointer function is `rsp % 16 == 0` exactly when it was entered aligned. This is
/// the original report (R11); the handler lives in a library loaded by the companion.
#[cfg(target_os = "linux")]
#[test]
fn library_handler_in_post_mode_sees_an_aligned_frame() {
    let td = test_dir();
    let handler = compile_so_flags(
        td.path(),
        "al_handler",
        r#"
        #include <stdint.h>
        #include <stdio.h>
        __attribute__((noinline)) void probe(uint64_t *regs) {
            (void)regs;
            fprintf(stderr, "frame%%16=%lu\n",
                    (unsigned long)((uintptr_t)__builtin_frame_address(0) % 16));
        }
    "#,
        &["-O0", "-fno-omit-frame-pointer"],
    );
    let input = compile_bin_flags(
        td.path(),
        "al_lib_target",
        r#"
        __attribute__((noinline)) int f(int x) { volatile int v = x; return v + 10; }
        int main(void) { return f(1) == 11 ? 0 : 1; }
    "#,
        &["-O0", "-fno-omit-frame-pointer"],
    );
    let output = bin_path(td.path(), "al_lib_target_out");
    let hooks = write_hooks(
        td.path(),
        "al_lib_target",
        &format!(
            "[hooks]\nlibrary = \"{}\"\n\n[[hook]]\ntarget = \"f\"\nmode = \"post\"\nhandler = \"probe\"\n",
            handler.display()
        ),
    );
    let result = rewrite_no_cov(&input, &output, &hooks);
    let preload = result
        .hook_preload_lib_path
        .expect("a library handler needs the companion library");
    let out = std::process::Command::new(&output)
        .env("LD_PRELOAD", &preload)
        .output()
        .expect("run hooked program");
    assert_eq!(out.status.code(), Some(0), "program must still exit 0");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("frame%16=0"),
        "handler entered with a misaligned stack: {stderr:?}"
    );
}

// ---------------------------------------------------------------------------
// Windows x64 and x86 (PE), run under wine
// ---------------------------------------------------------------------------

/// What a Windows case hooks: (symbol, mode, how the probe reports).
type WinHook = (&'static str, &'static str, Style);

struct WinCase {
    name: &'static str,
    /// `f_even` (hook sites at a function entry) or `f_odd` (sites behind a `push`).
    callee: &'static str,
    hooks: &'static [WinHook],
    expected: i32,
}

fn win_cases() -> Vec<WinCase> {
    vec![
        WinCase {
            name: "pre_entry",
            callee: "f_even",
            hooks: &[("f_even", "pre", Style::Add)],
            expected: aligned(1),
        },
        WinCase {
            name: "post_entry",
            callee: "f_even",
            hooks: &[("f_even", "post", Style::Add)],
            expected: aligned(1),
        },
        WinCase {
            name: "pre_mid",
            callee: "f_odd",
            hooks: &[("f_odd_site", "pre", Style::Add)],
            expected: aligned(1),
        },
        WinCase {
            name: "post_mid",
            callee: "f_odd",
            hooks: &[("f_odd_site", "post", Style::Add)],
            expected: aligned(1),
        },
        WinCase {
            name: "replace",
            callee: "f_even",
            hooks: &[("f_even", "replace", Style::Set)],
            expected: exit_code_of(OK_VALUE as u32),
        },
        WinCase {
            name: "return",
            callee: "f_even",
            hooks: &[("f_even", "return", Style::Add)],
            expected: aligned(1),
        },
        WinCase {
            name: "chain",
            callee: "f_odd",
            hooks: &[
                ("f_odd_site", "pre", Style::Add),
                ("f_odd_site", "pre", Style::Add),
            ],
            expected: aligned(2),
        },
        WinCase {
            name: "mixed_chain",
            callee: "f_odd",
            hooks: &[
                ("f_odd_site", "pre", Style::Add),
                ("f_odd_site", "post", Style::Add),
            ],
            expected: aligned(2),
        },
    ]
}

/// Windows x64: `rcx` is the first argument (RegContext offset 16).
fn win64_source(callee: &str) -> String {
    format!(
        r#"
__declspec(dllexport) __attribute__((naked, noinline)) int f_even(int x) {{
    __asm__ volatile(
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "mov %ecx, %eax\n\t"
        "ret");
}}
__declspec(dllexport) __attribute__((naked, noinline)) int f_odd(int x) {{
    __asm__ volatile(
        "push %rbx\n\t"
        ".globl f_odd_site\n\t"
        "f_odd_site:\n\t"
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "mov %ecx, %eax\n\t"
        "pop %rbx\n\t"
        "ret");
}}
int main(void) {{ return {callee}(5); }}
"#
    )
}

/// Windows x86: the argument travels in `ecx` (RegContext offset 24), set by the caller.
fn win32_source(callee: &str) -> String {
    format!(
        r#"
__declspec(dllexport) __attribute__((naked, noinline)) int f_even(void) {{
    __asm__ volatile(
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "mov %ecx, %eax\n\t"
        "ret");
}}
__declspec(dllexport) __attribute__((naked, noinline)) int f_odd(void) {{
    __asm__ volatile(
        "push %ebx\n\t"
        ".globl _f_odd_site\n\t"
        "_f_odd_site:\n\t"
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "mov %ecx, %eax\n\t"
        "pop %ebx\n\t"
        "ret");
}}
/* The i386 convention wants esp 16-byte aligned at the call; make it so explicitly,
   because the Windows x86 runtime only promises 4 bytes and the call is hand-written. */
int main(void) {{
    int r;
    __asm__ volatile(
        "mov %%esp, %%esi\n\t"
        "and $-16, %%esp\n\t"
        "mov $5, %%ecx\n\t"
        "call _{callee}\n\t"
        "mov %%esi, %%esp"
        : "=a"(r) : : "ecx", "edx", "esi", "memory");
    return r;
}}
"#
    )
}

fn run_windows_cases(bits32: bool) {
    let (gcc, have_compiler) = if bits32 {
        ("i686-w64-mingw32-gcc", mingw32_available())
    } else {
        ("x86_64-w64-mingw32-gcc", mingw_available())
    };
    if !have_compiler || !wine_available() {
        eprintln!("SKIP: needs {gcc} and wine");
        return;
    }
    let td = test_dir();
    let source = |callee: &str| {
        if bits32 {
            win32_source(callee)
        } else {
            win64_source(callee)
        }
    };
    let even = mingw_compile(gcc, td.path(), "al_win_even", &source("f_even")).expect("compile");
    let odd = mingw_compile(gcc, td.path(), "al_win_odd", &source("f_odd")).expect("compile");

    let mut failures = Vec::new();
    for case in win_cases() {
        // The PE32 chain generator has no mixed pre + post form.
        if bits32 && case.name == "mixed_chain" {
            continue;
        }
        let input = if case.callee == "f_even" { &even } else { &odd };
        let mut toml = String::new();
        for &(symbol, mode, style) in case.hooks {
            let va = find_symbol_va(input, symbol).unwrap_or_else(|| panic!("{symbol} not found"));
            // pre/post handlers edit the argument register, replace/return the result.
            let arg = matches!(mode, "pre" | "post");
            let probe = match (bits32, arg) {
                (false, true) => probe_win64(16, style),
                (false, false) => probe_win64(0, style),
                (true, true) => probe_win32(24, style),
                (true, false) => probe_win32(28, style),
            };
            toml.push_str(&hook_toml(&format!("0x{va:x}"), mode, &probe));
            toml.push('\n');
        }
        let hooks = write_hooks(td.path(), case.name, &toml);
        let output = td.path().join(format!("{}_out.exe", case.name));
        let result = rewrite_pe_no_cov(input, &output, &hooks);
        // The PE patcher logs a failed hook and carries on, so check it was applied.
        assert!(
            result.hooks_applied >= 1,
            "{}: the PE patcher applied no hook",
            case.name
        );
        let (code, _, _) = run_wine(&output).expect("wine did not start");
        if code != case.expected {
            failures.push(format!(
                "{}: exit {code}, expected {} (aligned)",
                case.name, case.expected
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "handlers entered misaligned or not at all: {failures:#?}"
    );
}

#[test]
fn windows_x64_handlers_are_aligned() {
    run_windows_cases(false);
}

#[test]
fn windows_x86_handlers_are_aligned() {
    run_windows_cases(true);
}

/// Like `common::compile_so` with extra compiler flags.
#[cfg(target_os = "linux")]
fn compile_so_flags(
    dir: &std::path::Path,
    suffix: &str,
    src: &str,
    flags: &[&str],
) -> std::path::PathBuf {
    let src_path = dir.join(format!("{suffix}.c"));
    let lib = dir.join(format!("{suffix}.so"));
    std::fs::write(&src_path, src).unwrap();
    let status = std::process::Command::new("gcc")
        .args(["-shared", "-fPIC"])
        .args(flags)
        .arg("-o")
        .arg(&lib)
        .arg(&src_path)
        .status()
        .expect("gcc not available");
    assert!(
        status.success(),
        "failed to compile shared library {suffix}"
    );
    lib
}
