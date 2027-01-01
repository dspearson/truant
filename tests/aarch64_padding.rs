//! What fills the rest of a displaced window after the branch to the trampoline.
//!
//! A coverage block that starts with `ADRP` once displaced two instructions (the pair was
//! relocated as a unit), while the branch that replaces them is one instruction long. The
//! patch loops filled everything after the branch with `0x90`, the x86 NOP: on AArch64 that
//! is a different instruction (`0x90909090` decodes as `adrp x16, ...`). The filler has to
//! be an AArch64 NOP, and the generator says so still. No window of AArch64 code is longer
//! than its branch any more: an `ADRP` is displaced alone (see `aarch64_one_instruction`),
//! and nothing is left to fill.
//!
//! Static-only: nothing AArch64 runs on the machine these tests are written on, so the
//! rewritten file is decoded with capstone instead.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

/// `ADRP x0, <page 1 ahead>` at the start of the text.
const ADRP_X0_NEXT_PAGE: u32 = 0xB000_0000;
/// `ADD x0, x0, #0x10`.
const ADD_X0_X0_16: u32 = 0x9100_4000;
/// `MOVZ w1, #0`.
const MOVZ_W1_0: u32 = 0x5280_0001;

/// A function that begins with an `ADRP` + `ADD` pair, then a second function.
fn adrp_pair_binary() -> Vec<u8> {
    let text = words(&[
        ADRP_X0_NEXT_PAGE, // 0x401000: block start, the `ADRP` is displaced
        ADD_X0_X0_16,      // 0x401004
        MOVZ_W1_0,         // 0x401008
        RET,               // 0x40100c
        NOP,               // 0x401010: second function
        RET,               // 0x401014
    ]);
    build_elf(
        &text,
        TEXT_VA,
        &[
            Sym::func("start", TEXT_VA, 0x10),
            Sym::func("second", TEXT_VA + 0x10, 8),
        ],
    )
}

#[test]
fn a_block_that_starts_with_an_adrp_leaves_no_padding() {
    let elf = adrp_pair_binary();
    let (result, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert!(
        result.blocks_instrumented >= 2,
        "both functions should be instrumented, got {}",
        result.blocks_instrumented
    );

    let head = decode(&out[TEXT_OFF..TEXT_OFF + 8], TEXT_VA);
    assert_eq!(head[0].mnemonic, "b", "the block start becomes a branch");
    let tramp = branch_target(&head[0]).expect("branch target");
    assert!(tramp > TEXT_VA, "the trampoline lives in the added segment");
    assert_eq!(
        head[1].word,
        ADD_X0_X0_16,
        "the instruction behind the `ADRP` stays where it is, got {:#010x} ({})",
        head[1].word,
        head[1].text()
    );

    // The code after the pair is untouched.
    assert_eq!(
        &out[TEXT_OFF + 8..TEXT_OFF + 12],
        &elf[TEXT_OFF + 8..TEXT_OFF + 12]
    );
}

#[test]
fn padding_unit_follows_the_architecture() {
    use truant::traits::TrampolineGenerator;
    use truant::{AArch64TrampolineGenerator, X86_64TrampolineGenerator};

    // AArch64: a window of 8 bytes keeps its first word (the branch is written over it) and
    // gets one NOP; a window of 12 gets two.
    let a64 = AArch64TrampolineGenerator::new();
    assert_eq!(a64.padding_unit(), &[0x1F, 0x20, 0x03, 0xD5]);
    let mut window = [0xAAu8; 12];
    a64.pad_after_branch(&mut window);
    assert_eq!(
        &window[..4],
        &[0xAA; 4],
        "the branch's own bytes are left alone"
    );
    assert_eq!(&window[4..8], &0xD503_201Fu32.to_le_bytes());
    assert_eq!(&window[8..12], &0xD503_201Fu32.to_le_bytes());

    // A window that is only the branch has nothing to pad.
    let mut window = [0xAAu8; 4];
    a64.pad_after_branch(&mut window);
    assert_eq!(window, [0xAA; 4]);

    // x86_64 stays one 0x90 per byte, after the 5-byte JMP.
    let x86 = X86_64TrampolineGenerator::new();
    assert_eq!(x86.padding_unit(), &[0x90]);
    let mut window = [0xCCu8; 8];
    x86.pad_after_branch(&mut window);
    assert_eq!(window, [0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0x90, 0x90, 0x90]);
}

#[test]
fn single_instruction_blocks_have_no_padding() {
    let elf = adrp_pair_binary();
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    // The second function is a plain one-instruction window: a branch, then its own
    // second instruction (the RET) exactly as before.
    let second = decode(&out[TEXT_OFF + 0x10..TEXT_OFF + 0x18], TEXT_VA + 0x10);
    assert_eq!(second[0].mnemonic, "b");
    assert_eq!(second[1].word, RET);
}
