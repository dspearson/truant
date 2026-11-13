//! What the code of a Go program needs from a rewrite on AArch64, and code that follows the
//! calling convention of the platform does not.
//!
//! A Go program keeps live data below its stack pointer: its compiler saves the frame
//! pointer of every function at `[sp, #-8]`, and the runtime's start of a thread reads four
//! words from there (`runtime.clone`). The coverage code used to save its registers right
//! below the stack pointer, over that data, and every rewritten Go program died when it
//! started its second thread.
//!
//! The programs here are synthetic: a file counts as a Go program when it carries the
//! build information marker of the Go linker. They were assembled with llvm-mc (the
//! disassembly is in the comments). `tests/go_e2e.rs` runs programs built by the Go
//! toolchain.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::{Outcome, World};
use aarch64_common::*;

/// The start of the build information the Go linker puts into every program.
const GO_MARKER: &[u8] = b"\xff Go buildinf:\x08\x02";

/// Stores two words below the stack pointer, enters a new block, and exits with 0 if both
/// are still there, with 1 if not.
const BELOW_SP: &[u32] = &[
    // _start:
    0xD2824689, //  0  mov x9, #0x1234
    0xF81F83E9, //  4  stur x9, [sp, #-0x8]      where Go saves a frame pointer
    0xD28ACF0A, //  8  mov x10, #0x5678
    0xF81E03EA, //  c  stur x10, [sp, #-0x20]    as deep as runtime.clone goes
    0x14000001, // 10  b next
    // next:
    0xF85F83EB, // 14  ldur x11, [sp, #-0x8]
    0xEB09017F, // 18  cmp x11, x9
    0x540000E1, // 1c  b.ne bad
    0xF85E03EC, // 20  ldur x12, [sp, #-0x20]
    0xEB0A019F, // 24  cmp x12, x10
    0x54000081, // 28  b.ne bad
    0xD2800000, // 2c  mov x0, #0
    0xD2800BC8, // 30  mov x8, #94               exit_group
    0xD4000001, // 34  svc #0
    // bad:
    0xD2800020, // 38  mov x0, #1
    0xD2800BC8, // 3c  mov x8, #94
    0xD4000001, // 40  svc #0
];

fn below_sp_elf(data: &[u8]) -> Vec<u8> {
    let text = words(BELOW_SP);
    let symbols = [Sym::func("_start", TEXT_VA, text.len() as u64)];
    build_elf_with_data(&text, TEXT_VA, &symbols, data)
}

fn exit_code(elf: &[u8]) -> Outcome {
    World::from_elf(elf).run()
}

#[test]
fn a_go_program_keeps_what_it_has_below_the_stack_pointer() {
    let elf = below_sp_elf(GO_MARKER);
    assert_eq!(exit_code(&elf), Outcome::Exited(0), "the program itself");

    let (result, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert!(
        result.blocks_instrumented >= 3,
        "{} blocks",
        result.blocks_instrumented
    );
    assert_eq!(
        exit_code(&out),
        Outcome::Exited(0),
        "the coverage code of the block at `next` wrote over the words below the stack pointer"
    );
}

#[test]
fn the_marker_is_what_makes_a_go_program() {
    // The same code in a file without the marker follows the calling convention as far as
    // truant can tell, and by that nothing below the stack pointer is live: the coverage
    // code saves its registers there, as it always did.
    let elf = below_sp_elf(b"some other data");
    assert_eq!(exit_code(&elf), Outcome::Exited(0), "the program itself");
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(exit_code(&out), Outcome::Exited(1));
}
