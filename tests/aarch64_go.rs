//! What the code of a Go program needs from a rewrite on AArch64, and code that follows the
//! calling convention of the platform does not.
//!
//! A Go program keeps live data below its stack pointer: its compiler saves the frame
//! pointer of every function at `[sp, #-8]`, and the runtime's start of a thread reads four
//! words from there (`runtime.clone`). The coverage code used to save its registers right
//! below the stack pointer, over that data, and every rewritten Go program died when it
//! started its second thread.
//!
//! Its runtime also turns a fault on a nil pointer into a panic the program can recover
//! from, and looks up the address of the faulting instruction in the tables of the program
//! to do so. A load or store that can fault that way was moved to a trampoline like any
//! other first instruction of a block, to an address those tables do not know, and the
//! program died of a panic it would have recovered from (`traceback did not unwind
//! completely`).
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

/// Blocks that start with loads and stores of every kind that matters:
const FAULTS: &[u32] = &[
    // f:
    0xF9400B90, //  0  ldr x16, [x28, #0x10]     through the goroutine register
    0xB4000081, //  4  cbz x1, skip
    0xF9400420, //  8  ldr x0, [x1, #0x8]        can fault
    0x91000400, //  c  add x0, x0, #0x1
    0xD65F03C0, // 10  ret
    // skip:
    0xF9000040, // 14  str x0, [x2]              can fault
    0xF9400443, // 18  ldr x3, [x2, #0x8]        can fault
    0xD65F03C0, // 1c  ret
    // g:
    0xB4000041, // 20  cbz x1, h
    0xF9400020, // 24  ldr x0, [x1]              can fault, and is the whole block
    // h:
    0xF94007E0, // 28  ldr x0, [sp, #0x8]        through the stack pointer
    0xB4000060, // 2c  cbz x0, i
    0xF85F83FD, // 30  ldur x29, [sp, #-0x8]
    0xD65F03C0, // 34  ret
    // i:
    0x90000002, // 38  adrp x2, <page>
    0xF9400843, // 3c  ldr x3, [x2, #0x10]       through the page address: a variable
    0xB40000A3, // 40  cbz x3, j
    0x90000002, // 44  adrp x2, <page>
    0xF9400823, // 48  ldr x3, [x1, #0x10]       can fault
    0xAA0303E0, // 4c  mov x0, x3
    0xD65F03C0, // 50  ret
    // j:
    0xA9000480, // 54  stp x0, x1, [x4]          can fault
    0xA94107A0, // 58  ldp x0, x1, [x29, #0x10]  through the frame pointer
    0xD65F03C0, // 5c  ret
];

fn faults_elf(data: &[u8]) -> Vec<u8> {
    let text = words(FAULTS);
    let symbols = [
        Sym::func("f", TEXT_VA, 0x20),
        Sym::func("g", TEXT_VA + 0x20, 0x40),
    ];
    build_elf_with_data(&text, TEXT_VA, &symbols, data)
}

/// The offsets in the text at which an instruction was replaced by a branch.
fn patched_offsets(elf: &[u8]) -> Vec<u64> {
    let (_, out) = rewrite_bytes(elf, |_| {}).expect("rewrite");
    (0..FAULTS.len() as u64 * 4)
        .step_by(4)
        .filter(|&off| {
            let was = FAULTS[(off / 4) as usize];
            let now = u32::from_le_bytes(read_va(&out, TEXT_VA + off, 4).try_into().unwrap());
            now != was && decode(&now.to_le_bytes(), TEXT_VA + off)[0].mnemonic == "b"
        })
        .collect()
}

/// Where the patches of `FAULTS` are when no instruction that can fault is moved: each at
/// the first instruction of its block that cannot fault.
const FAULTS_STAY: [u64; 9] = [
    0x00, // through x28: at the start of the block
    0x0c, // behind the load at 0x08
    0x1c, // behind the store and the load at 0x14 and 0x18
    0x20, // not a load
    // 0x24: the load is all there is of that block, so it gets no patch
    0x28, // through sp
    0x30, // through sp
    0x38, // the adrp: the load through its page stays behind it
    0x44, // the adrp again: the load behind it, which can fault, stays where it is
    0x58, // behind the store pair; the load pair goes through x29
];

#[test]
fn a_load_that_can_fault_on_a_nil_pointer_stays_where_it_is_in_a_go_program() {
    // The Go runtime turns such a fault into a panic the program can recover from, and it
    // has to find the faulting instruction in the tables of the program for that. So the
    // patch goes to the first instruction of the block that cannot fault.
    assert_eq!(patched_offsets(&faults_elf(GO_MARKER)), FAULTS_STAY);
}

/// The runtime of a .NET program that was compiled ahead of time knows a fault by its
/// address as well: a store through a null reference faults in a helper of the runtime,
/// which throws an exception for it only at the addresses it knows (`dotnet_runtime_e2e`
/// tells the story and runs such a program on x86-64). The program says what it is by a
/// symbol that a debugger finds its runtime by. In its code x28 is a register like the
/// others, which may hold anything: it is the running goroutine in a Go program only.
#[test]
fn an_instruction_that_can_fault_stays_where_it_is_in_a_dotnet_program_compiled_ahead() {
    let symbols = |told_by: &str| {
        [
            Sym::func("f", TEXT_VA, 0x20),
            Sym::func("g", TEXT_VA + 0x20, 0x40),
            Sym::func(told_by, TEXT_VA, 0x20),
        ]
    };
    let text = words(FAULTS);
    let ahead = build_elf_with_data(
        &text,
        TEXT_VA,
        &symbols("DotNetRuntimeDebugHeader"),
        b"no Go here",
    );
    // As in a Go program, but for the first block: its load through x28 stays, and the
    // patch stands behind it.
    let mut stay = FAULTS_STAY;
    stay[0] = 0x04;
    assert_eq!(patched_offsets(&ahead), stay);
    // A symbol that only resembles it says nothing.
    let other = build_elf_with_data(
        &text,
        TEXT_VA,
        &symbols("DotNetRuntimeDebugHeaders"),
        b"no Go here",
    );
    assert_eq!(
        patched_offsets(&other),
        [0x00, 0x08, 0x14, 0x20, 0x24, 0x28, 0x30, 0x38, 0x44, 0x54]
    );
}

#[test]
fn other_programs_are_patched_at_the_start_of_every_block() {
    assert_eq!(
        patched_offsets(&faults_elf(b"not a Go program")),
        [0x00, 0x08, 0x14, 0x20, 0x24, 0x28, 0x30, 0x38, 0x44, 0x54]
    );
}
