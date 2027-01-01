//! Restartable sequences (`rseq(2)`) in AArch64 code: the sequence, the instruction in
//! front of it and the signature in front of its abort handler stay where they are. What
//! they are, and what happens when they do not, is told in `restartable_sequence_e2e`,
//! which runs such a sequence.
//!
//! Static-only: the rewritten files are decoded with capstone.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

/// `str x2, [x0, #8]`: the address of the descriptor goes to the thread's `rseq` area.
const ANNOUNCE: u32 = 0xF900_0402;
/// `ldr w9, [x1]`
const LDR_W9_X1: u32 = 0xB940_0029;
/// `str xzr, [x0, #8]`
const WITHDRAW: u32 = 0xF900_041F;
/// What the kernel wants to see in front of an abort handler (`brk #0x45e0`).
const SIGNATURE: u32 = 0xD428_BC00;

fn imm19(at: u64, target: u64) -> u32 {
    (((target as i64 - at as i64) / 4) as u32 & 0x7_FFFF) << 5
}

/// `cbz w9, target`
fn cbz_w9(at: u64, target: u64) -> u32 {
    0x3400_0009 | imm19(at, target)
}

/// `cbnz w9, target`
fn cbnz_w9(at: u64, target: u64) -> u32 {
    0x3500_0009 | imm19(at, target)
}

/// `mov w0, #value`
fn mov_w0(value: u32) -> u32 {
    0x5280_0000 | (value << 5)
}

/// `adrp x3, <the page this instruction is in>`
const ADRP_X3: u32 = 0x9000_0003;

fn patched(out: &[u8], va: u64) -> bool {
    decode(&read_va(out, va, 4), va)[0].mnemonic == "b"
}

/// Where the function with the sequence begins: behind a `_start` of two instructions.
const F: u64 = TEXT_VA + 8;

/// The function of `restartable_sequence_e2e`, with `first` as its first instruction:
///
/// ```text
/// f: +0x00  <first>
///    +0x04  str x2, [x0, #8]        announces the sequence
///    +0x08  ldr w9, [x1]            the sequence begins
///    +0x0c  cbnz w9, +0x24
///    +0x10  ldr w9, [x1]
///    +0x14  cbz w9, +0x10
///    +0x18  str xzr, [x0, #8]       the sequence has ended
///    +0x1c  mov w0, #0
///    +0x20  ret
///    +0x24  str xzr, [x0, #8]
///    +0x28  mov w0, #2
///    +0x2c  ret
///    +0x30  <signature>
///    +0x34  mov w0, #1              the abort handler
///    +0x38  ret
/// ```
///
/// The descriptor of the sequence is the contents of a section called `section`.
fn file_with_a_sequence(first: u32, section: &str) -> Vec<u8> {
    let text = words(&[
        mov_w0(0),
        RET,
        first,
        ANNOUNCE,
        LDR_W9_X1,
        cbnz_w9(F + 0xc, F + 0x24),
        LDR_W9_X1,
        cbz_w9(F + 0x14, F + 0x10),
        WITHDRAW,
        mov_w0(0),
        RET,
        WITHDRAW,
        mov_w0(2),
        RET,
        SIGNATURE,
        mov_w0(1),
        RET,
    ]);
    // Version and flags, where the sequence begins, how long it is, where it is aborted to.
    let mut descriptor = vec![0u8; 8];
    for field in [F + 8, 0x10, F + 0x34] {
        descriptor.extend_from_slice(&field.to_le_bytes());
    }
    build_elf_with_section(
        &text,
        TEXT_VA,
        &[Sym::func("_start", TEXT_VA, 8), Sym::func("f", F, 0x3c)],
        section,
        &descriptor,
    )
}

/// The offsets in `f` whose words differ between the two files.
fn changed(before: &[u8], after: &[u8]) -> Vec<u64> {
    (0..0x3c)
        .step_by(4)
        .filter(|&at| read_va(before, F + at, 4) != read_va(after, F + at, 4))
        .collect()
}

#[test]
fn a_restartable_sequence_and_what_belongs_to_it_stay_as_they_are() {
    let elf = file_with_a_sequence(NOP, "__rseq_cs");
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    // The function is instrumented at its start, behind the sequence, and where the
    // sequence leaves early. (Nothing in the file branches to the abort handler, and what
    // stands in front of it is no code: it is no block of its own.)
    assert_eq!(changed(&elf, &out), [0, 0x18, 0x24]);
    for at in [0, 0x18, 0x24] {
        assert!(
            patched(&out, F + at),
            "+{at:#x} is no branch to a trampoline"
        );
    }

    // The same words in a section of another name are no descriptor. The loop of the
    // sequence is a block like any other then.
    let plain = file_with_a_sequence(NOP, ".data");
    let (_, out) = rewrite_bytes(&plain, |_| {}).expect("rewrite");
    assert!(patched(&out, F + 0x10), "the loop is not instrumented");
}

#[test]
fn the_instruction_that_announces_a_sequence_is_not_displaced() {
    // A patch at an ADRP once displaced the instruction behind it as well. In front of a
    // sequence that is the one that announces it.
    let elf = file_with_a_sequence(ADRP_X3, "__rseq_cs");
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    // The ADRP is displaced alone.
    assert_eq!(changed(&elf, &out), [0, 0x18, 0x24]);
    assert!(patched(&out, F));

    let plain = file_with_a_sequence(ADRP_X3, ".data");
    let (_, out) = rewrite_bytes(&plain, |_| {}).expect("rewrite");
    assert!(patched(&out, F), "the function start is not instrumented");
    // Where there is no sequence, the instruction behind the ADRP stays as well.
    assert_eq!(
        read_va(&out, F + 4, 4),
        read_va(&plain, F + 4, 4),
        "the instruction behind the ADRP went with it"
    );
}
