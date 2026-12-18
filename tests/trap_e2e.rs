//! A trap instruction stays where it is, and so does what stands behind it.
//!
//! The program of these tests traps on purpose in five functions and keeps data behind
//! each trap: its handler reads a byte at the address of the fault and goes on behind the
//! data. A runtime that marks its error exits this way (a trap and a code for the reason)
//! works like that. A rewrite must leave the trap and the data where they are, and the
//! code behind the data as well: read from the data on, that code decodes as other
//! instructions than the ones it is.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use common::*;

/// Five functions of the same shape: four bytes of instructions, a trap, the reason, and
/// the rest of the function. The four bytes and the trap are long enough for a patch
/// between them, and the byte of data begins what decodes as an instruction of six bytes.
/// Eight single `nop`s keep that out of the next function.
///
/// In the fourth the byte and what follows it decode as a comparison, a return and two
/// short instructions, and only then is the decoding in step with the code again: the
/// return stands in the middle of the instruction that the function goes on with, and
/// what follows a return looks like the start of a block.
///
/// In the fifth the reason is two bytes, of which the first decodes as a `nop`: what
/// follows a `nop` looks like a place that is jumped to, as the first instruction behind
/// padding is, and here it is the second byte of the reason.
const TRAPS: &str = r#"
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <ucontext.h>
#include <unistd.h>

int with_ud2(int), with_int3(int), with_hlt(int), out_of_step(int), behind_a_nop(int);
__asm__(
    ".text\n"
    ".globl with_ud2\n.type with_ud2, @function\n"
    "with_ud2:\n  movl %edi, %eax\n  incl %eax\n  ud2\n  .byte 0x2a\n  addl $1, %eax\n  ret\n"
    ".size with_ud2, .-with_ud2\n  .fill 8, 1, 0x90\n"
    ".globl with_int3\n.type with_int3, @function\n"
    "with_int3:\n  movl %edi, %eax\n  incl %eax\n  int3\n  .byte 0x2b\n  addl $1, %eax\n  ret\n"
    ".size with_int3, .-with_int3\n  .fill 8, 1, 0x90\n"
    ".globl with_hlt\n.type with_hlt, @function\n"
    "with_hlt:\n  movl %edi, %eax\n  incl %eax\n  hlt\n  .byte 0x03\n  addl $1, %eax\n  ret\n"
    ".size with_hlt, .-with_hlt\n  .fill 8, 1, 0x90\n"
    ".globl out_of_step\n.type out_of_step, @function\n"
    "out_of_step:\n  movl %edi, %eax\n  incl %eax\n  ud2\n  .byte 0x3c\n"
    "  movl $0xf8c931c3, %ecx\n  addl $1, %eax\n  ret\n"
    ".size out_of_step, .-out_of_step\n  .fill 8, 1, 0x90\n"
    ".globl behind_a_nop\n.type behind_a_nop, @function\n"
    "behind_a_nop:\n  movl %edi, %eax\n  incl %eax\n  ud2\n  .byte 0x90, 0x3c\n"
    "  movl $0xf8c931c3, %ecx\n  addl $1, %eax\n  ret\n"
    ".size behind_a_nop, .-behind_a_nop\n  .fill 8, 1, 0x90\n"
);

static volatile int reasons[5];
static volatile int traps;

/* The reason stands behind the trap. Where the kernel reports the trap itself (ud2, hlt),
   that is behind its bytes; a breakpoint is reported with the address behind it. The
   reason 0x90 has a second byte. */
static void on_trap(int signal, siginfo_t *info, void *context) {
    ucontext_t *uc = context;
    const unsigned char *at = (const unsigned char *)uc->uc_mcontext.gregs[REG_RIP];
    int trap = signal == SIGILL ? 2 : signal == SIGSEGV ? 1 : 0;
    (void)info;
    if (traps >= 5) _exit(3);
    reasons[traps++] = at[trap];
    uc->uc_mcontext.gregs[REG_RIP] += trap + (at[trap] == 0x90 ? 2 : 1);
}

int main(void) {
    struct sigaction action = { .sa_sigaction = on_trap, .sa_flags = SA_SIGINFO };
    sigaction(SIGILL, &action, 0);
    sigaction(SIGTRAP, &action, 0);
    sigaction(SIGSEGV, &action, 0);
    int a = with_ud2(5), b = with_int3(6), c = with_hlt(7), d = out_of_step(8);
    int e = behind_a_nop(9);
    printf("%d %d %d %d %d reasons %x %x %x %x %x\n", a, b, c, d, e,
           reasons[0], reasons[1], reasons[2], reasons[3], reasons[4]);
    return 0;
}
"#;

const PRINTS: &str = "7 8 9 10 11 reasons 2a 2b 3 3c 90\n";

/// The rewritten program traps where the original does, finds the same reasons behind its
/// traps and goes on behind them, however it is linked.
#[test]
fn a_trap_and_the_byte_behind_it_stay_where_they_are() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    for (name, flags) in [
        ("traps", &["-O1"][..]),
        ("traps.pie", &["-O1", "-fPIE", "-pie"]),
        ("traps.static", &["-O1", "-static"]),
    ] {
        let original = compile_bin_flags(dir.path(), name, TRAPS, flags);
        let printed = run_capture(&original, &[]);
        assert_eq!(
            String::from_utf8_lossy(&printed.stdout),
            PRINTS,
            "the original ({name}): {}",
            printed.describe()
        );
        let rewritten = dir.path().join(format!("{name}.cov"));
        let result = rewrite_coverage(&original, &rewritten);
        assert!(result.blocks_instrumented > 0, "{name}");
        assert_same_behaviour(&original, &rewritten, &[]);
    }
}

/// A hook is a patch as well, put where its user says: one whose first instructions run
/// on into a trap is refused, and says why.
#[test]
fn a_hook_does_not_carry_off_a_trap() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), "traps", TRAPS, &["-O1"]);
    for function in [
        "with_ud2",
        "with_int3",
        "with_hlt",
        "out_of_step",
        "behind_a_nop",
    ] {
        let text =
            format!("[[hook]]\ntarget = \"{function}\"\nmode = \"pre\"\nshellcode = [0xC3]\n");
        let mut config = coverage_config(&original, &dir.path().join("hooked"));
        config.hooks = Some(write_hooks(dir.path(), function, &text));
        let refused = truant::rewrite(&config).expect_err("a hook over a trap");
        let message = format!("{refused:#}");
        assert!(message.contains("only traps"), "{function}: {message}");
    }
    // The function that calls them takes a hook like any other.
    let text = "[[hook]]\ntarget = \"main\"\nmode = \"pre\"\nshellcode = [0xC3]\n";
    let rewritten = dir.path().join("hooked");
    let mut config = coverage_config(&original, &rewritten);
    config.hooks = Some(write_hooks(dir.path(), "main", text));
    let result = truant::rewrite(&config).expect("a hook on main");
    assert_eq!(result.hooks_applied, 1);
    assert_same_behaviour(&original, &rewritten, &[]);
}
