//! The cancellable system call of a C library in AArch64 code stays where it is: the
//! handler of the cancellation signal knows it by its addresses. What that is about is
//! told in `cancellation_e2e`, which cancels a thread at every instruction on its way
//! into a system call (on x86-64, where a program can single-step itself).
//!
//! Static-only: the rewritten files are decoded with capstone. The routine is the one of
//! musl (`__syscall_cp_asm`), assembled from its source.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

/// Where the routine begins: behind a `_start` of two instructions.
const F: u64 = TEXT_VA + 8;

/// ```text
/// f: +0x00  ldr  w0, [x0]          the cancellation flag of the thread
///    +0x04  cbnz w0, +0x2c
///    +0x08  mov  x8, x1            the arguments go to their registers
///    ...
///    +0x20  mov  x5, x7
///    +0x24  svc  #0
///    +0x28  ret
///    +0x2c  b    _start            the thread is cancelled
/// ```
///
/// with `first` in the place of the first instruction.
fn text(first: u32) -> Vec<u8> {
    words(&[
        0x5280_0000, // mov w0, #0
        RET,
        first,
        0x3500_0140, // cbnz w0, +0x28
        0xAA01_03E8,
        0xAA02_03E0,
        0xAA03_03E1,
        0xAA04_03E2,
        0xAA05_03E3,
        0xAA06_03E4,
        0xAA07_03E5,
        0xD400_0001, // svc #0
        RET,
        0x17FF_FFF3, // b _start
    ])
}

/// `ldr w0, [x0]` and `ldr w0, [x1]`.
const FLAG_THROUGH_X0: u32 = 0xB940_0000;
const FLAG_THROUGH_X1: u32 = 0xB940_0020;

/// The offsets in the routine whose words the rewrite changed.
fn changed(before: &[u8], after: &[u8]) -> Vec<u64> {
    (0..0x30)
        .step_by(4)
        .filter(|&at| read_va(before, F + at, 4) != read_va(after, F + at, 4))
        .collect()
}

fn symbols(marks: bool) -> Vec<Sym> {
    let mut symbols = vec![Sym::func("_start", TEXT_VA, 8), Sym::func("f", F, 0x30)];
    if marks {
        symbols.push(Sym::func("__cp_begin", F, 0));
        symbols.push(Sym::func("__cp_end", F + 0x28, 0));
    }
    symbols
}

#[test]
fn the_cancellable_system_call_is_known_by_its_shape() {
    let elf = build_elf(&text(FLAG_THROUGH_X0), TEXT_VA, &symbols(false));
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    // Nothing up to the system call. The code that cancels is a block like any other.
    assert_eq!(changed(&elf, &out), [0x2c]);
}

#[test]
fn other_code_of_that_kind_is_instrumented() {
    // The same with the flag read through another register is not that routine: its
    // start and the block behind the branch are patched.
    let elf = build_elf(&text(FLAG_THROUGH_X1), TEXT_VA, &symbols(false));
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(changed(&elf, &out), [0, 8, 0x2c]);
}

#[test]
fn the_cancellable_system_call_is_known_by_the_symbols_that_mark_it() {
    // A file with symbols says where the routine is, whatever it looks like. (The `ret`
    // at its end has a symbol of its own here and is a block; it is behind the routine.)
    let elf = build_elf(&text(FLAG_THROUGH_X1), TEXT_VA, &symbols(true));
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(changed(&elf, &out), [0x28, 0x2c]);
}
