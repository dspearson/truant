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
#include <stdlib.h>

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
/* A stdcall function that is harder to read: every return lies behind a jump table, and the
   default case does not return. The optimising compiler moves that case out of the function,
   and nothing follows its call of abort but the code of the next function. */
__declspec(dllexport) int __stdcall pick_std(int which, int b) {
    switch (which) {
    case 0: return b + 1;
    case 1: return b * 3;
    case 2: return b - 7;
    case 3: return b ^ 5;
    case 4: return b << 2;
    case 5: return b | 9;
    case 6: return b & 3;
    default: abort();
    }
}
__attribute__((naked, noinline)) int drift_switch(int *result) {
    __asm__ volatile(
        "push %ebx\n\t"
        "mov %esp, %ebx\n\t"
        "push $10\n\t"
        "push $2\n\t"
        "call _pick_std@8\n\t"
        "mov 8(%ebx), %edx\n\t"
        "mov %eax, (%edx)\n\t"
        "mov %ebx, %eax\n\t"
        "sub %esp, %eax\n\t"
        "mov %ebx, %esp\n\t"
        "pop %ebx\n\t"
        "ret");
}
int main(void) {
    int std = -1, fast = -1, c = -1, imp = -1, sw = -1;
    int std_drift = drift_std(&std);
    int fast_drift = drift_fast(&fast);
    int c_drift = drift_c(&c);
    int imp_drift = drift_import(&imp);
    int sw_drift = drift_switch(&sw);
    printf("stdcall=%d drift=%d fastcall=%d drift=%d cdecl=%d drift=%d import=%d drift=%d "
           "switch=%d drift=%d\n",
           std, std_drift, fast, fast_drift, c, c_drift, imp, imp_drift, sw, sw_drift);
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
    // Optimised, so that the compiler moves the path of `pick_std` that does not return out
    // of the function.
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "conv", SRC, 32, &["-O2"])
        .expect("MinGW compile failed");
    let original = common::run_wine_capture(&exe, &[]);
    assert_eq!(
        String::from_utf8_lossy(&original.stdout).trim_end(),
        "stdcall=6 drift=0 fastcall=6 drift=0 cdecl=6 drift=0 import=8 drift=0 switch=3 drift=0",
        "the original: {}",
        original.describe()
    );

    // The program's own functions by address, the import by its name (which is its thunk).
    let mut toml = String::new();
    for symbol in ["add3_std@12", "@add3_fast@12", "add3_c", "pick_std@8"] {
        let va = common::find_symbol_va(&exe, symbol).unwrap_or_else(|| panic!("no {symbol}"));
        toml.push_str(&replace_hook(&format!("{va:#x}")));
    }
    toml.push_str(&replace_hook("MulDiv"));
    let hooks = common::write_hooks(td.path(), "conv", &toml);
    let output = td.path().join("conv_out.exe");
    let result = rewrite(&hook_config(&exe, &output, &hooks)).expect("the rewrite succeeds");
    assert_eq!(result.hooks_applied, 5);

    // Every function now returns the probe's value, and every caller still finds its stack
    // where it left it.
    let hooked = common::run_wine_capture(&output, &[]);
    let v = OK_VALUE;
    assert_eq!(
        String::from_utf8_lossy(&hooked.stdout).trim_end(),
        format!(
            "stdcall={v} drift=0 fastcall={v} drift=0 cdecl={v} drift=0 import={v} drift=0 \
             switch={v} drift=0"
        ),
        "a replaced function left arguments on its caller's stack (drift is the number of \
         bytes): {}",
        hooked.describe()
    );
    assert_eq!(hooked.code, Some(0), "{}", hooked.describe());
}

/// A program file, and what the rewriter reads from it about a function's return.
struct Image {
    data: Vec<u8>,
    ctx: truant::pe::PeContext,
    function_starts: std::collections::BTreeSet<u64>,
}

impl Image {
    fn load(exe: &Path) -> Self {
        let data = std::fs::read(exe).unwrap();
        let ctx = truant::pe::PeContext::parse(&data).unwrap();
        let function_starts = truant::pe_disasm::known_function_starts(&data, &ctx);
        Self {
            data,
            ctx,
            function_starts,
        }
    }

    /// The bytes of arguments the function at `va` removes when it returns.
    fn pops(&self, va: u64) -> anyhow::Result<u16> {
        truant::pe_disasm::callee_pop_bytes(&self.data, &self.ctx, &self.function_starts, va)
    }

    fn text(&self) -> &[u8] {
        let start = self.ctx.text.offset as usize;
        &self.data[start..start + self.ctx.text.size as usize]
    }
}

/// A function as `nm` lists it, and the bytes of arguments it removes by its name.
struct Named {
    va: u64,
    name: String,
    pops: u16,
}

/// The compiler writes the calling convention of a 32-bit function into its symbol name:
/// `_name@N` removes N bytes of arguments, `_name` removes none. This lists the functions
/// of `exe` that have such a name and code of their own. An import thunk is left out (it
/// is one jump, and judged by this very name), and so is a name that is not a C
/// identifier: `_name.cold` is a piece of a function, not one.
fn functions_named_by_convention(exe: &Path, image: &Image) -> Vec<Named> {
    let is_c_identifier = |s: &str| {
        !s.is_empty()
            && !s.starts_with(|c: char| c.is_ascii_digit())
            && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    };
    let nm = std::process::Command::new("nm")
        .arg(exe)
        .output()
        .expect("nm");
    let mut functions = Vec::new();
    for line in String::from_utf8_lossy(&nm.stdout).lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let [address, "T" | "t", name] = parts[..] else {
            continue;
        };
        let Some(rest) = name.strip_prefix('_') else {
            continue;
        };
        let pops: Option<u16> = match rest.split_once('@') {
            None => (is_c_identifier(rest) && !rest.starts_with("_Z")).then_some(0),
            Some((base, bytes)) if is_c_identifier(base) => bytes.parse().ok(),
            Some(_) => None,
        };
        let va = u64::from_str_radix(address, 16).unwrap();
        let offset = truant::pe::va_to_file_offset_pe(va, &image.ctx).unwrap();
        let is_thunk = image.data[offset..].starts_with(&[0xFF, 0x25]);
        if let Some(pops) = pops.filter(|_| !is_thunk) {
            functions.push(Named {
                va,
                name: name.to_string(),
                pops,
            });
        }
    }
    functions
}

/// The names give something to hold the reading against: for every function of a MinGW
/// program that has a name that says how it returns and code of its own, the C runtime's
/// start-up code included, what is read has to be what the name says. No function may
/// come out as "returns in more than one way" either.
#[test]
fn what_is_read_from_the_code_agrees_with_the_names_of_the_functions() {
    if !common::mingw32_available() || !common::require_tools(&["nm"]) {
        eprintln!("SKIP: needs i686-w64-mingw32-gcc and nm");
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "conv", SRC, 32, &["-O1"])
        .expect("MinGW compile failed");
    let image = Image::load(&exe);
    let functions = functions_named_by_convention(&exe, &image);

    let mut callee_pops = Vec::new();
    let mut problems = Vec::new();
    for function in &functions {
        match image.pops(function.va) {
            Ok(read) if read == function.pops => {
                if read != 0 {
                    callee_pops.push(function.name.as_str());
                }
            }
            Ok(read) => problems.push(format!("{}: read as {read}", function.name)),
            Err(e) => problems.push(format!("{}: {e:#}", function.name)),
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
    assert!(
        functions.len() > 50,
        "only {} functions were checked",
        functions.len()
    );
    // The program's own stdcall functions, and at least the stdcall callbacks of the
    // runtime (the TLS callbacks take three arguments).
    assert!(
        callee_pops.contains(&"_add3_std@12") && callee_pops.len() >= 3,
        "{callee_pops:?}"
    );

    // The fastcall function's name says nothing that can be used (its 12 counts the two
    // arguments in registers); the code says 4.
    let fast = common::find_symbol_va(&exe, "@add3_fast@12").expect("the fastcall function");
    assert_eq!(image.pops(fast).unwrap(), 4);

    // The import thunk has no code to read; the name the import library gave it does.
    let thunk = common::find_symbol_va(&exe, "MulDiv@12").expect("the thunk of MulDiv");
    assert_eq!(image.pops(thunk).unwrap(), 12);
}

/// Functions of both conventions, one behind the other, each with a path that does not
/// return. The compiler ends such a path with the call (of `abort`, or of a function it
/// knows not to return) and puts nothing behind it: what follows in the file is the next
/// function, or, when the optimiser has moved the path out of its function, the moved
/// path of the next function, and after the last of those `main`.
const NO_RETURN_SRC: &str = r#"
#include <stdio.h>
#include <stdlib.h>

#define NOINLINE __attribute__((noinline))
volatile int sink;

NOINLINE int __stdcall std_abort(int a, int b) {
    if (a < 0)
        abort();
    return a + b;
}
NOINLINE int c_abort(int a) {
    if (a < 0)
        abort();
    return a * 2;
}
/* Every return lies behind a jump table, and the default case does not return. */
NOINLINE int __stdcall std_switch(int a, int b) {
    switch (a) {
    case 0: return b + 1;
    case 1: return b * 3;
    case 2: return b - 7;
    case 3: return b ^ 5;
    case 4: return b << 2;
    case 5: return b | 9;
    case 6: return b & 3;
    default: abort();
    }
}
NOINLINE int c_switch(int a, int b) {
    switch (a) {
    case 0: sink = b + 1; return 1;
    case 1: sink = b * 3; return 2;
    case 2: sink = b - 7; return 3;
    case 3: sink = b ^ 5; return 4;
    case 4: sink = b << 2; return 5;
    case 5: sink = b | 9; return 6;
    case 6: sink = b & 3; return 7;
    default: abort();
    }
}
/* These never return. */
NOINLINE __attribute__((noreturn)) void __stdcall std_die(int code) {
    printf("die %d\n", code);
    exit(code);
}
NOINLINE __attribute__((noreturn)) void c_die(int code) {
    printf("die %d\n", code);
    exit(code);
}
NOINLINE int __stdcall std_calls_die(int a, int b) {
    if (a > b)
        std_die(a);
    return a ^ b;
}
NOINLINE int c_calls_die(int a, int b) {
    if (a > b)
        c_die(a);
    return a ^ b;
}
/* Every return lies behind a call, and one path does not return. */
NOINLINE int __stdcall std_behind_a_call(int a, int b) {
    int doubled = c_abort(a);
    if (b < 0)
        abort();
    return doubled + b;
}
NOINLINE int c_behind_a_call(int a, int b) {
    int sum = std_abort(a, b);
    if (b < 0)
        abort();
    return sum + b;
}

int main(int argc, char **argv) {
    (void)argv;
    int r = 0;
    r += std_abort(argc, 2);
    r += c_abort(argc);
    r += std_switch(argc, 4);
    r += c_switch(argc, 4);
    r += std_calls_die(argc, 9);
    r += c_calls_die(argc, 9);
    r += std_behind_a_call(argc, 3);
    r += c_behind_a_call(argc, 3);
    printf("%d\n", r);
    return 0;
}
"#;

/// A call that does not return must not lead the reading into the code that follows it,
/// which is another function's and can return differently.
///
/// With symbols, every function of the optimised program reads as its name says. Without
/// them (the same program linked with `-s`, the same code) a function is read right or
/// refused, and never read as something else: where its own returns cannot be found, the
/// returns of whatever follows are not taken for them.
#[test]
fn a_call_that_does_not_return_does_not_lead_into_the_next_function() {
    if !common::mingw32_available() || !common::require_tools(&["nm"]) {
        eprintln!("SKIP: needs i686-w64-mingw32-gcc and nm");
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "noreturn", NO_RETURN_SRC, 32, &["-O2"])
        .expect("MinGW compile failed");
    let image = Image::load(&exe);
    let functions = functions_named_by_convention(&exe, &image);
    let named = |name: &str| {
        functions
            .iter()
            .find(|function| function.name == name)
            .unwrap_or_else(|| panic!("no function {name}"))
    };

    let mut problems = Vec::new();
    for function in &functions {
        match image.pops(function.va) {
            Ok(read) if read == function.pops => {}
            Ok(read) => problems.push(format!("{}: read as {read}", function.name)),
            Err(e) => problems.push(format!("{}: {e:#}", function.name)),
        }
    }
    assert!(problems.is_empty(), "with symbols: {problems:#?}");
    // Two of them by name, so that they cannot drop out of the list unnoticed.
    assert_eq!(image.pops(named("_std_switch@8").va).unwrap(), 8);
    assert_eq!(image.pops(named("_std_abort@8").va).unwrap(), 8);

    // The same program without its symbols.
    let stripped_exe =
        common::compile_pe_with(td.path(), "stripped", NO_RETURN_SRC, 32, &["-O2", "-s"])
            .expect("MinGW compile failed");
    let stripped = Image::load(&stripped_exe);
    assert!(
        stripped.text() == image.text(),
        "the stripped program has other code"
    );
    assert!(
        truant::pe::coff_symbol_names_at(&stripped.data, &stripped.ctx, named("_c_abort").va)
            .is_empty(),
        "the stripped program still has symbols"
    );

    let mut wrong = Vec::new();
    let mut refused = Vec::new();
    for function in &functions {
        match stripped.pops(function.va) {
            Ok(read) if read == function.pops => {}
            Ok(read) => wrong.push(format!(
                "{} removes {} and was read as {read}",
                function.name, function.pops
            )),
            Err(_) => refused.push(function.name.as_str()),
        }
    }
    assert!(wrong.is_empty(), "without symbols: {wrong:#?}");
    // What the code shows is read without symbols too: a return that needs no call to be
    // reached, and a return behind a call when the code that follows the call that does
    // not return is known to be another function's.
    for name in [
        "_std_abort@8",
        "_c_abort",
        "_std_calls_die@8",
        "_c_calls_die",
        "_std_behind_a_call@8",
        "_c_behind_a_call",
    ] {
        assert!(
            !refused.contains(&name),
            "{name} was refused without symbols"
        );
    }
    // No return of these two can be found, and nothing else says how they return.
    for name in ["_std_switch@8", "_c_switch"] {
        assert!(
            refused.contains(&name),
            "{name} was not refused: {refused:?}"
        );
    }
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
