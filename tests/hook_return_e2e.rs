//! B3: return hooks.
//!
//! A return hook replaces the return address of the hooked function with a stub of its
//! own, so that it can call the handler when the function returns. The original return
//! address used to be saved in ONE data slot per hook: a recursive call or a second thread
//! inside the function overwrote it, and the first return went to the wrong place.
//!
//! Now each hook has a pool of 32 slots claimed with `lock cmpxchg`, and one tiny return
//! stub per slot. When the pool is exhausted the activation runs un-hooked. The hook's
//! condition is evaluated at the function ENTRY (behaviour change #5): at the return the
//! argument registers no longer hold the arguments.
//!
//! The handlers add 1000 to the return value, so every hooked return shows in the result
//! of the program and a return observed twice (or not at all when it should be) changes
//! the numbers. No globals are involved, which keeps the same test valid for PE images.
//!
//! Run with: cargo test --test hook_return_e2e -- --test-threads=1

// The handlers are x86 machine code and the programs are built for the host: this runs
// where it was verified, on x86-64 Linux (the Windows cases run there too, under Wine).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;
mod hook_probe;

use std::path::Path;
use std::time::Duration;

use common::*;
use hook_probe::*;

/// SysV handler: `add qword [rdi], 1000` (rdi = RegContext*, +0 = rax); ret.
const ADD_1000_SYSV: &[u8] = &[0x48, 0x81, 0x07, 0xE8, 0x03, 0x00, 0x00, 0xC3];
/// SysV handler: `add qword [rdi], 10000`; ret.
const ADD_10000_SYSV: &[u8] = &[0x48, 0x81, 0x07, 0x10, 0x27, 0x00, 0x00, 0xC3];
/// Win64 handler: `add qword [rcx], 1000`; ret.
const ADD_1000_WIN64: &[u8] = &[0x48, 0x81, 0x01, 0xE8, 0x03, 0x00, 0x00, 0xC3];
/// Win32 handler: `mov eax, [esp+4]; add dword [eax+28], 1000; ret` (RegContext.eax = +28).
const ADD_1000_WIN32: &[u8] = &[
    0x8B, 0x44, 0x24, 0x04, 0x81, 0x40, 0x1C, 0xE8, 0x03, 0x00, 0x00, 0xC3,
];

const LIMIT: Duration = Duration::from_secs(30);

fn hook_toml(target: &str, extra: &str, handler: &[u8]) -> String {
    format!(
        "[[hook]]\ntarget = \"{target}\"\nmode = \"return\"\nshellcode = {}\n{extra}",
        toml_bytes(handler)
    )
}

// ---------------------------------------------------------------------------
// Native x86-64
// ---------------------------------------------------------------------------

const PROGRAM: &str = r#"
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__attribute__((noinline)) long rec(long n) { return n == 0 ? 0 : 1 + rec(n - 1); }

__attribute__((noinline)) long work(long x) { sched_yield(); return x * 2 + 1; }

/* Two hooked functions, one recursive, calling the other. */
__attribute__((noinline)) long inner_fn(long x) { return x * 3; }
__attribute__((noinline)) long outer_fn(long n) {
    return n == 0 ? inner_fn(0) : outer_fn(n - 1) + inner_fn(n);
}

/* Four call sites with different return addresses and different effects on the result: a
   return that lands at somebody else's call site gives a wrong value (or crashes). */
__attribute__((noinline)) long site0(long x) { long r = work(x); return r; }
__attribute__((noinline)) long site1(long x) { long r = work(x); return r + 100000; }
__attribute__((noinline)) long site2(long x) { long r = work(x); return r + 200000; }
__attribute__((noinline)) long site3(long x) { long r = work(x); return r + 300000; }
static long (*const sites[4])(long) = { site0, site1, site2, site3 };

static pthread_barrier_t barrier;
__attribute__((noinline)) long work_barrier(long x) {
    pthread_barrier_wait(&barrier);
    return x * 2 + 1;
}

/* Clobbers rdi before it returns: a condition on rdi only means something at the entry. */
__attribute__((noinline)) long f(long x) {
    long r = x + 1;
    __asm__ volatile("xor %%edi, %%edi" ::: "rdi");
    return r;
}

/* Arguments in rdi, rsi, rdx, rcx, r8, r9, xmm0, xmm1 and on the stack. */
__attribute__((noinline)) double many(long a, long b, long c, long d, long e, long g,
                                      double h, double i, long j) {
    return a + b * 2 + c * 3 + d * 4 + e * 5 + g * 6 + h * 7 + i * 8 + j * 9;
}

/* A variadic call passes the number of vector registers in al. */
__attribute__((noinline)) int vfmt(char *buf, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, 64, fmt, ap);
    va_end(ap);
    return n;
}

typedef struct { int barrier; long tid, calls, hooked, bad; } Arg;

static void *thread_main(void *p) {
    Arg *a = p;
    for (long i = 0; i < a->calls; i++) {
        long v = a->barrier ? work_barrier(a->tid) : sites[a->tid % 4](a->tid);
        long base = a->tid * 2 + 1 + (a->barrier ? 0 : (a->tid % 4) * 100000);
        if (v == base + 1000) a->hooked++;
        else if (v != base) a->bad++;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = argv[1];
    if (!strcmp(mode, "rec")) {
        printf("rec=%ld\n", rec(atol(argv[2])));
    } else if (!strcmp(mode, "nest")) {
        printf("nest=%ld\n", outer_fn(atol(argv[2])));
    } else if (!strcmp(mode, "threads") || !strcmp(mode, "barrier")) {
        int threads = atoi(argv[2]);
        long calls = atol(argv[3]);
        int use_barrier = !strcmp(mode, "barrier");
        if (use_barrier) pthread_barrier_init(&barrier, 0, threads);
        static pthread_t th[256];
        static Arg args[256];
        for (int t = 0; t < threads; t++) {
            args[t] = (Arg){ use_barrier, t, calls, 0, 0 };
            pthread_create(&th[t], 0, thread_main, &args[t]);
        }
        long hooked = 0, bad = 0;
        for (int t = 0; t < threads; t++) {
            pthread_join(th[t], 0);
            hooked += args[t].hooked;
            bad += args[t].bad;
        }
        printf("hooked=%ld bad=%ld calls=%ld\n", hooked, bad, (long)threads * calls);
    } else if (!strcmp(mode, "cond")) {
        long a = f(7), b = f(8), c = f(7), d = f(9);
        printf("%ld %ld %ld %ld\n", a, b, c, d);
    } else if (!strcmp(mode, "args")) {
        char buf[64];
        vfmt(buf, "%.1f %.1f %d", 1.5, 2.5, 3);
        printf("%.1f [%s]\n", many(1, 2, 3, 4, 5, 6, 7.0, 8.0, 9), buf);
    }
    return 0;
}
"#;

fn build_hooked(td: &Path, name: &str, toml: &str, no_coverage: bool) -> std::path::PathBuf {
    let input = compile_bin_flags(td, name, PROGRAM, &["-O0", "-pthread"]);
    let output = bin_path(td, &format!("{name}_out"));
    let hooks = write_hooks(td, name, toml);
    let result = if no_coverage {
        rewrite_no_cov(&input, &output, &hooks)
    } else {
        rewrite_hooked(&input, &output, &hooks)
    };
    assert_eq!(result.hooks_applied, 1);
    output
}

fn stdout_of(binary: &Path, args: &[&str]) -> String {
    let out = run_capture_with_limit(binary, args, LIMIT);
    assert!(
        out.code == Some(0) && !out.timed_out,
        "{args:?}: {}",
        out.describe()
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// The result of `rec(depth)` with a +1000 return hook on `rec`: at most 32 activations
/// are in flight with a slot, the rest run un-hooked.
fn expected_rec(depth: u64) -> u64 {
    let hooked = (depth + 1).min(32);
    depth + 1000 * hooked
}

#[test]
fn recursion_below_at_and_above_the_pool_size() {
    let td = test_dir();
    let output = build_hooked(
        td.path(),
        "ret_rec",
        &hook_toml("rec", "", ADD_1000_SYSV),
        true,
    );
    for depth in [0u64, 1, 2, 10, 31, 32, 33, 100, 1000] {
        assert_eq!(
            stdout_of(&output, &["rec", &depth.to_string()]),
            format!("rec={}", expected_rec(depth)),
            "recursion depth {depth}: every hooked return observed once, the rest un-hooked"
        );
    }
}

/// Every return hook has its own pool, stubs and entry trampoline: a hooked function that
/// calls another hooked function, and recurses itself, returns through the right stubs.
#[test]
fn two_return_hooks_have_separate_pools() {
    let td = test_dir();
    let input = compile_bin_flags(td.path(), "ret_nest", PROGRAM, &["-O0", "-pthread"]);
    let output = bin_path(td.path(), "ret_nest_out");
    let toml = format!(
        "{}\n{}",
        hook_toml("outer_fn", "", ADD_1000_SYSV),
        hook_toml("inner_fn", "", ADD_10000_SYSV)
    );
    let hooks = write_hooks(td.path(), "ret_nest", &toml);
    assert_eq!(rewrite_no_cov(&input, &output, &hooks).hooks_applied, 2);
    for n in [0u64, 5, 31, 40] {
        // outer_fn(n) = sum of 3k for k = 0..=n; the n+1 outer activations are nested (only
        // the first 32 are hooked, +1000 each) and the n+1 inner calls follow each other
        // (all hooked, +10000 each).
        let expected = 3 * n * (n + 1) / 2 + 1000 * (n + 1).min(32) + 10000 * (n + 1);
        assert_eq!(
            stdout_of(&output, &["nest", &n.to_string()]),
            format!("nest={expected}"),
            "n = {n}"
        );
    }
}

#[test]
fn threads_never_share_a_return_slot() {
    let td = test_dir();
    let output = build_hooked(
        td.path(),
        "ret_threads",
        &hook_toml("work", "", ADD_1000_SYSV),
        true,
    );
    // 8 threads are far below 32: every call is hooked, none returns a wrong value.
    assert_eq!(
        stdout_of(&output, &["threads", "8", "3000"]),
        "hooked=24000 bad=0 calls=24000"
    );
}

#[test]
fn more_than_32_concurrent_activations_run_unhooked() {
    let td = test_dir();
    let output = build_hooked(
        td.path(),
        "ret_barrier",
        &hook_toml("work_barrier", "", ADD_1000_SYSV),
        true,
    );
    // 48 threads wait inside the function at the same time, twice: 32 of them hold a
    // slot each round, the other 16 run un-hooked, and all 96 return the right value.
    assert_eq!(
        stdout_of(&output, &["barrier", "48", "2"]),
        "hooked=64 bad=0 calls=96"
    );
}

/// With coverage on as well: the instrumented function entry, the stub and the
/// trampolines must not disturb each other.
#[test]
fn recursion_with_coverage_instrumentation() {
    let td = test_dir();
    let output = build_hooked(
        td.path(),
        "ret_cov",
        &hook_toml("rec", "", ADD_1000_SYSV),
        false,
    );
    assert_eq!(stdout_of(&output, &["rec", "10"]), "rec=11010");
    assert_eq!(stdout_of(&output, &["rec", "100"]), "rec=32100");
}

/// The condition looks at the arguments, so it runs at the function entry. `f` zeroes rdi
/// before it returns; a condition tested at the return would never see 7.
#[test]
fn the_condition_is_evaluated_at_function_entry() {
    let td = test_dir();
    let cond = "condition = { register = \"rdi\", op = \"eq\", value = 7 }\n";
    let output = build_hooked(
        td.path(),
        "ret_cond",
        &hook_toml("f", cond, ADD_1000_SYSV),
        true,
    );
    assert_eq!(stdout_of(&output, &["cond"]), "1008 9 1008 10");
}

#[test]
fn a_disabled_return_hook_does_not_fire() {
    let td = test_dir();
    let output = build_hooked(
        td.path(),
        "ret_off",
        &hook_toml("rec", "enabled = false\n", ADD_1000_SYSV),
        true,
    );
    assert_eq!(stdout_of(&output, &["rec", "10"]), "rec=10");
}

/// The entry trampoline sits in front of the function body: it must hand over every
/// argument register, the stack arguments, xmm0/xmm1 and `al` exactly as it found them.
#[test]
fn the_entry_trampoline_preserves_the_arguments() {
    // many(1, 2, 3, 4, 5, 6, 7.0, 8.0, 9) = 1 + 4 + 9 + 16 + 25 + 36 + 49 + 64 + 81.
    for (target, expected) in [("many", "285.0 [1.5 2.5 3]"), ("vfmt", "285.0 [1.5 2.5 3]")] {
        let td = test_dir();
        let output = build_hooked(
            td.path(),
            "ret_args",
            &hook_toml(target, "", ADD_1000_SYSV),
            true,
        );
        assert_eq!(stdout_of(&output, &["args"]), expected, "hooked {target}");
    }
}

/// A handler that does nothing: `ret`, in each of the three calling conventions.
const NOTHING: &[u8] = &[0xC3];

/// A program that says which registers a call of `quiet` changes. `quiet` gives back its
/// argument plus one and touches nothing but the register of the result; `probe` puts a
/// number of its own into every other register, calls `quiet`, and writes down what the
/// registers hold afterwards. The program prints the names of those that differ, or
/// `none`. `argument` is the register that the first argument is passed in (`%rdi`, and
/// `%rcx` on Windows) and `result` what `quiet` returns for the number that `probe` put
/// there; `elf` says whether the assembler takes the directives of an ELF file.
fn registers_program_64(argument: &str, result: u64, elf: bool) -> String {
    let kind = |name: &str| {
        if elf {
            format!("\"    .type {name}, @function\\n\"\n")
        } else {
            String::new()
        }
    };
    format!(
        r#"
#include <stdio.h>
void probe(long long *after);
__asm__(
"    .text\n"
"    .globl quiet\n"
{quiet_kind}"quiet:\n"
"    mov {argument}, %rax\n"
"    add $1, %rax\n"
"    ret\n"
"    .globl probe\n"
{probe_kind}"probe:\n"
"    push %rbx\n    push %rbp\n    push %rsi\n    push %rdi\n"
"    push %r12\n    push %r13\n    push %r14\n    push %r15\n"
"    push {argument}\n"
"    mov $0x101, %rcx\n    mov $0x102, %rdx\n    mov $0x103, %rsi\n    mov $0x104, %rdi\n"
"    mov $0x105, %r8\n    mov $0x106, %r9\n    mov $0x107, %r10\n    mov $0x108, %r11\n"
"    mov $0x109, %rbx\n    mov $0x10a, %rbp\n    mov $0x10b, %r12\n    mov $0x10c, %r13\n"
"    mov $0x10d, %r14\n    mov $0x10e, %r15\n"
"    lea -32(%rsp), %rsp\n"
"    call quiet\n"
"    lea 32(%rsp), %rsp\n"
"    xchg %rax, (%rsp)\n"
"    mov %rcx, 8(%rax)\n    mov %rdx, 16(%rax)\n    mov %rsi, 24(%rax)\n    mov %rdi, 32(%rax)\n"
"    mov %r8, 40(%rax)\n    mov %r9, 48(%rax)\n    mov %r10, 56(%rax)\n    mov %r11, 64(%rax)\n"
"    mov %rbx, 72(%rax)\n    mov %rbp, 80(%rax)\n    mov %r12, 88(%rax)\n    mov %r13, 96(%rax)\n"
"    mov %r14, 104(%rax)\n    mov %r15, 112(%rax)\n"
"    pop %rcx\n"
"    mov %rcx, (%rax)\n"
"    pop %r15\n    pop %r14\n    pop %r13\n    pop %r12\n"
"    pop %rdi\n    pop %rsi\n    pop %rbp\n    pop %rbx\n"
"    ret\n"
);
static const char *const names[15] = {{"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10",
                                      "r11", "rbx", "rbp", "r12", "r13", "r14", "r15"}};
int main(void) {{
    long long after[15];
    int changed = 0;
    probe(after);
    for (int i = 0; i < 15; i++) {{
        long long want = i == 0 ? {result} : 0x100 + i;
        if (after[i] != want) printf("%s%s", changed++ ? " " : "", names[i]);
    }}
    puts(changed ? "" : "none");
    return 0;
}}
"#,
        quiet_kind = kind("quiet"),
        probe_kind = kind("probe"),
    )
}

/// What a caller may rely on is more than its calling convention says. A compiler that
/// sees the function that is called (a local function of the same file) knows which
/// registers it leaves alone, and keeps values in them across the call although a call
/// may change them by the convention: GCC does so at `-O2` (`-fipa-ra`). The code that
/// runs when a hooked function returns therefore has to give every register back as the
/// function left it. It took the saved return address through r11, which the `sort` of
/// GNU coreutils 9.10 keeps a length in across the call of a local function: with a
/// return hook on that function `sort` read past its buffer and went down.
#[test]
fn a_return_hook_gives_every_register_back_as_the_function_left_it() {
    let td = test_dir();
    let program = registers_program_64("%rdi", 0x105, true);
    let input = compile_bin_flags(td.path(), "ret_regs", &program, &["-O0"]);
    assert_eq!(stdout_of(&input, &[]), "none", "the program as it is built");
    let hooks = write_hooks(td.path(), "ret_regs", &hook_toml("quiet", "", NOTHING));
    for no_coverage in [true, false] {
        let output = bin_path(td.path(), &format!("ret_regs_out_{no_coverage}"));
        let result = if no_coverage {
            rewrite_no_cov(&input, &output, &hooks)
        } else {
            rewrite_hooked(&input, &output, &hooks)
        };
        assert_eq!(result.hooks_applied, 1);
        assert_eq!(
            stdout_of(&output, &[]),
            "none",
            "registers that a return hook on `quiet` changed (without coverage: {no_coverage})"
        );
    }
}

/// The entry point of an ELF program is not called: `[rsp]` is `argc` there, not a return
/// address, and `_start` never returns. A return hook on it replaced `argc` with a stub
/// address (a sweep over every function of `ls` and `sort` found it: `ls` crashed, `sort`
/// waited for input). It is refused now; a `pre` hook at the same place is fine.
#[test]
fn a_return_hook_at_the_entry_point_is_refused() {
    let td = test_dir();
    let input = compile_bin_flags(td.path(), "ret_entry", PROGRAM, &["-O0", "-pthread"]);
    let output = bin_path(td.path(), "ret_entry_out");
    let entry = find_symbol_va(&input, "_start").unwrap();

    for target in ["_start".to_string(), format!("{entry:#x}")] {
        let hooks = write_hooks(
            td.path(),
            "ret_entry",
            &hook_toml(&target, "", ADD_1000_SYSV),
        );
        for no_coverage in [false, true] {
            let mut config = coverage_config(&input, &output);
            config.hooks = Some(hooks.clone());
            config.no_coverage = no_coverage;
            let err = format!(
                "{:#}",
                truant::rewrite(&config).expect_err("a return hook on _start must be refused")
            );
            assert!(
                err.contains("entry point") && err.contains("return hook"),
                "{target}: {err}"
            );
            assert!(
                !output.exists(),
                "{target}: a refused rewrite left an output"
            );
        }
    }

    // A pre hook there runs before the first instruction of the program.
    let hooks = write_hooks(
        td.path(),
        "pre_entry",
        "[[hook]]\ntarget = \"_start\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
    );
    let result = rewrite_no_cov(&input, &output, &hooks);
    assert_eq!(result.hooks_applied, 1);
    assert_eq!(stdout_of(&output, &["rec", "3"]), "rec=3");
}

// ---------------------------------------------------------------------------
// Windows x64 and x86 under wine
// ---------------------------------------------------------------------------

fn win_program(bits32: bool) -> String {
    if bits32 {
        r#"
#include <stdio.h>
#include <stdlib.h>
__attribute__((noinline)) long rec(long n) { return n == 0 ? 0 : 1 + rec(n - 1); }
/* fastcall: x arrives in ecx, which is clobbered before the return. */
__attribute__((noinline, fastcall)) long f(long x) {
    long r = x + 1;
    __asm__ volatile("xor %%ecx, %%ecx" ::: "ecx");
    return r;
}
int main(int argc, char **argv) {
    if (argc > 2 && argv[1][0] == 'r') {
        for (int i = 2; i < argc; i++) printf("rec=%ld\n", rec(atol(argv[i])));
        return 0;
    }
    long a = f(7), b = f(8), c = f(7), d = f(9);
    printf("%ld %ld %ld %ld\n", a, b, c, d);
    return 0;
}
"#
        .to_string()
    } else {
        r#"
#include <stdio.h>
#include <stdlib.h>
__attribute__((noinline)) long long rec(long long n) { return n == 0 ? 0 : 1 + rec(n - 1); }
/* x arrives in rcx, which is clobbered before the return. */
__attribute__((noinline)) long long f(long long x) {
    long long r = x + 1;
    __asm__ volatile("xor %%ecx, %%ecx" ::: "rcx");
    return r;
}
int main(int argc, char **argv) {
    if (argc > 2 && argv[1][0] == 'r') {
        for (int i = 2; i < argc; i++) printf("rec=%lld\n", rec(atoll(argv[i])));
        return 0;
    }
    long long a = f(7), b = f(8), c = f(7), d = f(9);
    printf("%lld %lld %lld %lld\n", a, b, c, d);
    return 0;
}
"#
        .to_string()
    }
}

fn run_windows(bits32: bool) {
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
    let input = mingw_compile(gcc, td.path(), "ret_win", &win_program(bits32)).expect("compile");
    let handler = if bits32 {
        ADD_1000_WIN32
    } else {
        ADD_1000_WIN64
    };
    let (rec_symbol, f_symbol, reg) = if bits32 {
        ("_rec", "@f@4", "ecx")
    } else {
        ("rec", "f", "rcx")
    };
    let run = |output: &Path, args: &[&str]| -> String {
        // `wine64` also starts the 32-bit images (the other PE tests rely on it).
        let out = std::process::Command::new("wine64")
            .arg(output)
            .args(args)
            .env("WINEDEBUG", "-all")
            .env("WINEDLLOVERRIDES", "winedbg.exe=d")
            .output()
            .expect("wine");
        assert!(
            out.status.success(),
            "{args:?}: exit {:?}, stderr {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .replace('\r', "")
            .trim()
            .to_string()
    };
    let hooked = |name: &str, symbol: &str, extra: &str| {
        let va = find_symbol_va(&input, symbol).unwrap_or_else(|| panic!("{symbol} not found"));
        let hooks = write_hooks(
            td.path(),
            name,
            &hook_toml(&format!("0x{va:x}"), extra, handler),
        );
        let output = td.path().join(format!("{name}.exe"));
        let result = rewrite_pe_no_cov(&input, &output, &hooks);
        assert!(result.hooks_applied >= 1, "{name}: no hook applied");
        output
    };

    // One process per image: starting wine is the expensive part.
    let rec = hooked("ret_win_rec", rec_symbol, "");
    let depths = [1u64, 10, 31, 32, 100];
    let mut args = vec!["r".to_string()];
    args.extend(depths.iter().map(|d| d.to_string()));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let expected: Vec<String> = depths
        .iter()
        .map(|&d| format!("rec={}", expected_rec(d)))
        .collect();
    assert_eq!(
        run(&rec, &args),
        expected.join("\n"),
        "recursion at depths {depths:?}"
    );
    let cond = format!("condition = {{ register = \"{reg}\", op = \"eq\", value = 7 }}\n");
    let f = hooked("ret_win_cond", f_symbol, &cond);
    assert_eq!(run(&f, &[]), "1008 9 1008 10", "entry-time condition");
}

#[test]
fn windows_x64_return_hooks() {
    run_windows(false);
}

#[test]
fn windows_x86_return_hooks() {
    run_windows(true);
}

/// [`registers_program_64`] for 32-bit x86: `quiet` takes its argument from the stack.
const REGISTERS_PROGRAM_32: &str = r#"
#include <stdio.h>
void probe(long *after);
__asm__(
"    .text\n"
"    .globl _quiet\n"
"_quiet:\n"
"    mov 4(%esp), %eax\n"
"    add $1, %eax\n"
"    ret\n"
"    .globl _probe\n"
"_probe:\n"
"    push %ebx\n    push %esi\n    push %edi\n    push %ebp\n"
"    mov $0x101, %ecx\n    mov $0x102, %edx\n    mov $0x103, %ebx\n"
"    mov $0x104, %esi\n    mov $0x105, %edi\n    mov $0x106, %ebp\n"
"    push $0x200\n"
"    call _quiet\n"
"    lea 4(%esp), %esp\n"
"    xchg %eax, 20(%esp)\n"
"    mov %ecx, 4(%eax)\n    mov %edx, 8(%eax)\n    mov %ebx, 12(%eax)\n"
"    mov %esi, 16(%eax)\n    mov %edi, 20(%eax)\n    mov %ebp, 24(%eax)\n"
"    mov 20(%esp), %ecx\n"
"    mov %ecx, (%eax)\n"
"    pop %ebp\n    pop %edi\n    pop %esi\n    pop %ebx\n"
"    ret\n"
);
static const char *const names[7] = {"eax", "ecx", "edx", "ebx", "esi", "edi", "ebp"};
int main(void) {
    long after[7];
    int changed = 0;
    probe(after);
    for (int i = 0; i < 7; i++) {
        long want = i == 0 ? 0x201 : 0x100 + i;
        if (after[i] != want) printf("%s%s", changed++ ? " " : "", names[i]);
    }
    puts(changed ? "" : "none");
    return 0;
}
"#;

/// [`a_return_hook_gives_every_register_back_as_the_function_left_it`] for a Windows
/// program: the 32-bit code took the saved return address through ecx.
fn windows_registers(bits32: bool) {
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
    let (program, symbol) = if bits32 {
        (REGISTERS_PROGRAM_32.to_string(), "_quiet")
    } else {
        (registers_program_64("%rcx", 0x102, false), "quiet")
    };
    let input = mingw_compile(gcc, td.path(), "ret_win_regs", &program).expect("compile");
    let said = |image: &Path| -> String {
        let out = std::process::Command::new("wine64")
            .arg(image)
            .env("WINEDEBUG", "-all")
            .env("WINEDLLOVERRIDES", "winedbg.exe=d")
            .output()
            .expect("wine");
        assert!(
            out.status.success(),
            "exit {:?}, stderr {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .replace('\r', "")
            .trim()
            .to_string()
    };
    assert_eq!(said(&input), "none", "the program as it is built");
    let va = find_symbol_va(&input, symbol).unwrap_or_else(|| panic!("{symbol} not found"));
    let hooks = write_hooks(
        td.path(),
        "ret_win_regs",
        &hook_toml(&format!("0x{va:x}"), "", NOTHING),
    );
    let output = td.path().join("ret_win_regs_out.exe");
    let result = rewrite_pe_no_cov(&input, &output, &hooks);
    assert_eq!(result.hooks_applied, 1);
    assert_eq!(
        said(&output),
        "none",
        "registers that a return hook on `quiet` changed"
    );
}

#[test]
fn a_windows_x64_return_hook_gives_every_register_back() {
    windows_registers(false);
}

#[test]
fn a_windows_x86_return_hook_gives_every_register_back() {
    windows_registers(true);
}
