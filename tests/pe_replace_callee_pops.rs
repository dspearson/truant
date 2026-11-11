//! A replace hook in a 32-bit image has to return the way the function it replaces does.
//!
//! In the 32-bit Windows calling conventions it depends on the function who removes the
//! arguments from the stack. A cdecl function returns with `ret` and its caller cleans up.
//! A stdcall or fastcall function cleans up itself, with `ret N`. A replace hook returns
//! to the caller in the function's place, so its trampoline needs the same `ret N`:
//! otherwise every call leaves the caller's stack pointer N bytes away from where the
//! caller expects it.
//!
//! The rewriter reads N from the function's own code. Where the function has no `ret` of
//! its own to read (an import thunk is one jump), the decoration of its symbol name
//! decides, and where there is neither, the hook is refused.
//!
//! The Wine test skips when Wine or MinGW is missing; the handlers are the probes of
//! `hook_probe`.

mod common;
mod hook_probe;

use std::path::Path;

use hook_probe::{OK_VALUE, Style, probe_win32, toml_bytes};
use truant::{RewriteConfig, rewrite};

/// One function per calling convention, and for each a caller written in assembly that
/// passes 1, 2, 3 the way the convention wants, cleans up the way the convention makes the
/// caller clean up, and reports how far `esp` then is from where it was before the
/// arguments were pushed: 0 when caller and callee agree.
const SRC: &str = r#"
#include <stdio.h>

__declspec(dllexport) int __stdcall add3_std(int a, int b, int c) { return a + b + c; }
__declspec(dllexport) int __fastcall add3_fast(int a, int b, int c) { return a + b + c; }
__declspec(dllexport) int __cdecl add3_c(int a, int b, int c) { return a + b + c; }

/* stdcall: all three arguments on the stack, the callee removes them. */
__attribute__((naked, noinline)) int drift_std(int *result) {
    __asm__ volatile(
        "push %ebx\n\t"
        "mov %esp, %ebx\n\t"
        "push $3\n\t"
        "push $2\n\t"
        "push $1\n\t"
        "call _add3_std@12\n\t"
        "mov 8(%ebx), %edx\n\t"
        "mov %eax, (%edx)\n\t"
        "mov %ebx, %eax\n\t"
        "sub %esp, %eax\n\t"
        "mov %ebx, %esp\n\t"
        "pop %ebx\n\t"
        "ret");
}
/* fastcall: two arguments in ecx and edx, the third on the stack, the callee removes it. */
__attribute__((naked, noinline)) int drift_fast(int *result) {
    __asm__ volatile(
        "push %ebx\n\t"
        "mov %esp, %ebx\n\t"
        "push $3\n\t"
        "mov $2, %edx\n\t"
        "mov $1, %ecx\n\t"
        "call @add3_fast@12\n\t"
        "mov 8(%ebx), %edx\n\t"
        "mov %eax, (%edx)\n\t"
        "mov %ebx, %eax\n\t"
        "sub %esp, %eax\n\t"
        "mov %ebx, %esp\n\t"
        "pop %ebx\n\t"
        "ret");
}
/* cdecl: all three arguments on the stack, the caller removes them. */
__attribute__((naked, noinline)) int drift_c(int *result) {
    __asm__ volatile(
        "push %ebx\n\t"
        "mov %esp, %ebx\n\t"
        "push $3\n\t"
        "push $2\n\t"
        "push $1\n\t"
        "call _add3_c\n\t"
        "add $12, %esp\n\t"
        "mov 8(%ebx), %edx\n\t"
        "mov %eax, (%edx)\n\t"
        "mov %ebx, %eax\n\t"
        "sub %esp, %eax\n\t"
        "mov %ebx, %esp\n\t"
        "pop %ebx\n\t"
        "ret");
}
/* A stdcall function of another module (kernel32's MulDiv: 6 * 4 / 3), called through the
   program's import thunk for it. The thunk is one jump and has no `ret` of its own. */
__attribute__((naked, noinline)) int drift_import(int *result) {
    __asm__ volatile(
        "push %ebx\n\t"
        "mov %esp, %ebx\n\t"
        "push $3\n\t"
        "push $4\n\t"
        "push $6\n\t"
        "call _MulDiv@12\n\t"
        "mov 8(%ebx), %edx\n\t"
        "mov %eax, (%edx)\n\t"
        "mov %ebx, %eax\n\t"
        "sub %esp, %eax\n\t"
        "mov %ebx, %esp\n\t"
        "pop %ebx\n\t"
        "ret");
}
int main(void) {
    int std = -1, fast = -1, c = -1, imp = -1;
    int std_drift = drift_std(&std);
    int fast_drift = drift_fast(&fast);
    int c_drift = drift_c(&c);
    int imp_drift = drift_import(&imp);
    printf("stdcall=%d drift=%d fastcall=%d drift=%d cdecl=%d drift=%d import=%d drift=%d\n",
           std, std_drift, fast, fast_drift, c, c_drift, imp, imp_drift);
    return 0;
}
"#;

fn hook_config(input: &Path, output: &Path, hooks: &Path) -> RewriteConfig {
    RewriteConfig {
        hooks: Some(hooks.to_path_buf()),
        no_coverage: true,
        ..common::coverage_config(input, output)
    }
}

/// A replace hook on `target` whose handler stores `OK_VALUE` as the return value.
fn replace_hook(target: &str) -> String {
    format!(
        "[[hook]]\ntarget = \"{target}\"\nmode = \"replace\"\nshellcode = {}\n\n",
        toml_bytes(&probe_win32(28, Style::Set))
    )
}

#[test]
fn a_replaced_function_still_removes_its_arguments_from_the_stack() {
    if !common::require_wine_pe(true) || !common::require_tools(&["nm"]) {
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "conv", SRC, 32, &["-O0"])
        .expect("MinGW compile failed");
    let original = common::run_wine_capture(&exe, &[]);
    assert_eq!(
        String::from_utf8_lossy(&original.stdout).trim_end(),
        "stdcall=6 drift=0 fastcall=6 drift=0 cdecl=6 drift=0 import=8 drift=0",
        "the original: {}",
        original.describe()
    );

    // The program's own functions by address, the import by its name (which is its thunk).
    let mut toml = String::new();
    for symbol in ["add3_std@12", "@add3_fast@12", "add3_c"] {
        let va = common::find_symbol_va(&exe, symbol).unwrap_or_else(|| panic!("no {symbol}"));
        toml.push_str(&replace_hook(&format!("{va:#x}")));
    }
    toml.push_str(&replace_hook("MulDiv"));
    let hooks = common::write_hooks(td.path(), "conv", &toml);
    let output = td.path().join("conv_out.exe");
    let result = rewrite(&hook_config(&exe, &output, &hooks)).expect("the rewrite succeeds");
    assert_eq!(result.hooks_applied, 4);

    // Every function now returns the probe's value, and every caller still finds its stack
    // where it left it.
    let hooked = common::run_wine_capture(&output, &[]);
    let v = OK_VALUE;
    assert_eq!(
        String::from_utf8_lossy(&hooked.stdout).trim_end(),
        format!("stdcall={v} drift=0 fastcall={v} drift=0 cdecl={v} drift=0 import={v} drift=0"),
        "a replaced function left arguments on its caller's stack (drift is the number of \
         bytes): {}",
        hooked.describe()
    );
    assert_eq!(hooked.code, Some(0), "{}", hooked.describe());
}

/// The compiler writes the calling convention of a 32-bit function into its symbol name
/// (`_name@N` removes N bytes, `_name` removes none), which gives something to hold the
/// code reading against: for every function of a MinGW program that has such a name and
/// code of its own, the C runtime's start-up code included, what is read from the code
/// has to be what the name says. No function may come out as "returns in more than one
/// way" either.
#[test]
fn what_is_read_from_the_code_agrees_with_the_names_of_the_functions() {
    if !common::mingw32_available() || !common::require_tools(&["nm"]) {
        eprintln!("SKIP: needs i686-w64-mingw32-gcc and nm");
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "conv", SRC, 32, &["-O1"])
        .expect("MinGW compile failed");
    let data = std::fs::read(&exe).unwrap();
    let ctx = truant::pe::PeContext::parse(&data).unwrap();
    let nm = std::process::Command::new("nm")
        .arg(&exe)
        .output()
        .expect("nm");

    let mut checked = 0;
    let mut callee_pops = Vec::new();
    let mut problems = Vec::new();
    for line in String::from_utf8_lossy(&nm.stdout).lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let [address, "T" | "t", name] = parts[..] else {
            continue;
        };
        let va = u64::from_str_radix(address, 16).unwrap();
        // What the name says, for the two shapes that say something.
        let named: Option<u16> = match name.strip_prefix('_') {
            Some(rest) if !rest.starts_with("_Z") => match rest.split_once('@') {
                None => Some(0),
                Some((_, bytes)) => bytes.parse().ok(),
            },
            _ => None,
        };
        // An import thunk has no code to read; it is judged by this very name.
        let offset = truant::pe::va_to_file_offset_pe(va, &ctx).unwrap();
        let is_thunk = data[offset..].starts_with(&[0xFF, 0x25]);
        let Some(named) = named.filter(|_| !is_thunk) else {
            continue;
        };
        checked += 1;
        match truant::pe_disasm::callee_pop_bytes(&data, &ctx, va) {
            Ok(read) if read == named => {
                if read != 0 {
                    callee_pops.push(name.to_string());
                }
            }
            Ok(read) => problems.push(format!("{name}: the code says {read}")),
            Err(e) => problems.push(format!("{name}: {e:#}")),
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
    assert!(checked > 50, "only {checked} functions were checked");
    // The program's own stdcall function, and at least the stdcall callbacks of the
    // runtime (the TLS callbacks take three arguments).
    assert!(
        callee_pops.iter().any(|name| name == "_add3_std@12") && callee_pops.len() >= 3,
        "{callee_pops:?}"
    );

    // The fastcall function's name says nothing that can be used (its 12 counts the two
    // arguments in registers); the code says 4.
    let fast = common::find_symbol_va(&exe, "@add3_fast@12").expect("the fastcall function");
    assert_eq!(
        truant::pe_disasm::callee_pop_bytes(&data, &ctx, fast).unwrap(),
        4
    );

    // The import thunk has no code to read; the name the import library gave it does.
    let thunk = common::find_symbol_va(&exe, "MulDiv@12").expect("the thunk of MulDiv");
    assert_eq!(
        truant::pe_disasm::callee_pop_bytes(&data, &ctx, thunk).unwrap(),
        12
    );
}

/// An import thunk has no `ret` of its own: it is one jump through the import address
/// table. With symbols, the thunk's name says how the imported function returns (`_puts`
/// is a cdecl function). Without them nothing in the file does, and a replace hook on the
/// thunk is refused rather than guessed at. The other modes do not return in the
/// function's place and are not affected.
#[test]
fn a_replace_hook_is_refused_when_nothing_says_how_the_function_returns() {
    if !common::mingw32_available() {
        eprintln!("SKIP: i686-w64-mingw32-gcc is not installed");
        return;
    }
    let src = r#"
#include <stdio.h>
int main(void) {
    return puts("from puts");
}
"#;
    let td = common::test_dir();
    let hooks = common::write_hooks(td.path(), "replace", &replace_hook("puts"));
    let pre = common::write_hooks(
        td.path(),
        "pre",
        "[[hook]]\ntarget = \"puts\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
    );

    // With symbols: the thunk is `_puts`, a cdecl name.
    let exe = common::compile_pe_with(td.path(), "named", src, 32, &["-O0"])
        .expect("MinGW compile failed");
    let output = td.path().join("named_out.exe");
    let result = rewrite(&hook_config(&exe, &output, &hooks)).expect("replace on a named thunk");
    assert_eq!(result.hooks_applied, 1);

    // Stripped: the same thunk, and nothing to tell how `puts` returns.
    let stripped = common::compile_pe_with(td.path(), "stripped", src, 32, &["-O0", "-s"])
        .expect("MinGW compile failed");
    let output = td.path().join("stripped_out.exe");
    for dry_run in [false, true] {
        let config = RewriteConfig {
            dry_run,
            ..hook_config(&stripped, &output, &hooks)
        };
        let err = rewrite(&config).expect_err("nothing says how the function returns");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("hook[0]") && msg.contains("replace") && msg.contains("returns"),
            "dry_run {dry_run}: unhelpful error: {msg}"
        );
        assert!(!output.exists(), "dry_run {dry_run}: an output was written");
    }
    let result = rewrite(&hook_config(&stripped, &output, &pre)).expect("a pre hook is fine");
    assert_eq!(result.hooks_applied, 1);
}
