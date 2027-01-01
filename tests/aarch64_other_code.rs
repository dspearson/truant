//! AArch64: code in a section besides `.text`.
//!
//! A block that starts with `ADRP` once displaced two instructions: the `ADRP` computes a
//! page address that the next instruction consumes, so the pair moved to the trampoline as
//! a unit and a NOP took the place of the second one. That is only right while nothing
//! branches to the second instruction. The branches of the text itself were looked at;
//! those of code in other sections were not. BOLT puts the cold parts of functions into
//! `.text.cold`, and such a part branches back into the middle of the part it was split
//! from: when it came back to the instruction behind an `ADRP`, it found the NOP.
//!
//! Now an `ADRP` is displaced alone, like every other instruction (see
//! `aarch64_one_instruction`), whatever branches to the instruction behind it.
//!
//! Static-only: the rewritten file is read, not run (`other_code_sections_e2e` runs the
//! same layout, built by a compiler, on an AArch64 machine).
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

/// `cmp w0, #0`
const CMP_W0_0: u32 = 0x7100_001F;
/// `adrp x1, <this page>`
const ADRP_X1: u32 = 0x9000_0001;
/// `ldr w1, [x1, #16]`
const LDR_W1_X1_16: u32 = 0xB940_1021;
/// `add w0, w0, w1`
const ADD_W0_W0_W1: u32 = 0x0B01_0000;
/// `movz w0, #41`
const MOVZ_W0_41: u32 = 0x5280_0520;

/// `b.lt` from word `from` to word `to`.
fn b_lt(from: i64, to: i64) -> u32 {
    0x5400_000B | (((to - from) as u32 & 0x7_FFFF) << 5)
}

/// `b` from word `from` to word `to`.
fn b(from: i64, to: i64) -> u32 {
    0x1400_0000 | ((to - from) as u32 & 0x03FF_FFFF)
}

/// How many instructions the hot part has; the cold part follows it.
const HOT_WORDS: usize = 6;

/// A function in two parts. The cold part ends with `last`.
///
/// ```text
///   0  cmp  w0, #0
///   1  b.lt 6
///   2  adrp x1, page        <- a block starts here
///   3  ldr  w1, [x1, #16]   <- the cold part comes back here
///   4  add  w0, w0, w1
///   5  ret
///   6  adrp x1, page        (the cold part)
///   7  movz w0, #41
///   8  b    3
/// ```
fn function(last: u32) -> Vec<u32> {
    vec![
        CMP_W0_0,
        b_lt(1, 6),
        ADRP_X1,
        LDR_W1_X1_16,
        ADD_W0_W0_W1,
        RET,
        ADRP_X1,
        MOVZ_W0_41,
        last,
    ]
}

/// Cut the `.text` of a file made by `build_elf` in two: its first `hot_words`
/// instructions stay `.text`, the rest becomes a code section of its own (called `text`:
/// the tail of the name `.text` in the name table). The file gets a new section header
/// table at its end.
fn split_text(elf: &[u8], hot_words: usize) -> Vec<u8> {
    let u64_at =
        |bytes: &[u8], at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let shoff = u64_at(elf, 0x28) as usize;
    let shnum = u16::from_le_bytes([elf[0x3C], elf[0x3D]]) as usize;
    let mut table = elf[shoff..shoff + 64 * shnum].to_vec();

    // Section 1 is `.text`: name at 0, address at 16, offset at 24, size at 32.
    let text = 64;
    let name = u32::from_le_bytes(table[text..text + 4].try_into().unwrap());
    let (addr, offset, size) = (
        u64_at(&table, text + 16),
        u64_at(&table, text + 24),
        u64_at(&table, text + 32),
    );
    let hot = hot_words as u64 * 4;
    assert!(hot < size);
    table[text + 32..text + 40].copy_from_slice(&hot.to_le_bytes());

    let mut cold = table[text..text + 64].to_vec();
    cold[0..4].copy_from_slice(&(name + 1).to_le_bytes());
    cold[16..24].copy_from_slice(&(addr + hot).to_le_bytes());
    cold[24..32].copy_from_slice(&(offset + hot).to_le_bytes());
    cold[32..40].copy_from_slice(&(size - hot).to_le_bytes());
    table.extend_from_slice(&cold);

    let mut out = elf.to_vec();
    out.resize(out.len().next_multiple_of(8), 0);
    let new_shoff = out.len() as u64;
    out.extend_from_slice(&table);
    out[0x28..0x30].copy_from_slice(&new_shoff.to_le_bytes());
    out[0x3C..0x3E].copy_from_slice(&(shnum as u16 + 1).to_le_bytes());
    out
}

/// The file for a function whose cold part ends with `last`: its hot part is `.text`, its
/// cold part a section of its own.
fn split_file(last: u32) -> Vec<u8> {
    let whole = build_elf(
        &words(&function(last)),
        TEXT_VA,
        &[Sym::func("classify", TEXT_VA, HOT_WORDS as u64 * 4)],
    );
    split_text(&whole, HOT_WORDS)
}

/// The split file for a function whose cold part ends with `last`, rewritten: the words
/// of the hot part and of the cold part as they are afterwards.
fn rewritten(last: u32) -> (Vec<u32>, Vec<u32>) {
    let program = function(last);
    let split = split_file(last);
    // The file is what the test says it is: two sections of code.
    let elf = goblin::elf::Elf::parse(&split).expect("the split file parses");
    let code: Vec<(&str, u64)> = elf
        .section_headers
        .iter()
        .filter(|sh| sh.sh_flags & 4 != 0)
        .map(|sh| {
            (
                elf.shdr_strtab.get_at(sh.sh_name).unwrap_or("?"),
                sh.sh_size,
            )
        })
        .collect();
    assert_eq!(code, [(".text", 24), ("text", 12)]);

    let (result, out) = rewrite_bytes(&split, |_| {}).expect("rewrite");
    assert!(result.blocks_instrumented > 0);
    let words_at = |va: u64, n: usize| -> Vec<u32> {
        read_va(&out, va, n * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect()
    };
    (
        words_at(TEXT_VA, HOT_WORDS),
        words_at(TEXT_VA + HOT_WORDS as u64 * 4, program.len() - HOT_WORDS),
    )
}

/// Is `word` a `b`?
fn is_branch(word: u32) -> bool {
    word >> 26 == 0b000101
}

#[test]
fn the_instruction_behind_an_adrp_stays_when_another_section_branches_to_it() {
    let (hot, cold) = rewritten(b(8, 3));
    assert!(
        is_branch(hot[2]),
        "the block at the ADRP is patched: {hot:08x?}"
    );
    assert_eq!(
        hot[3], LDR_W1_X1_16,
        "the cold part comes back to this instruction: {hot:08x?}"
    );
    // The other section is left as it was.
    assert_eq!(cold, [ADRP_X1, MOVZ_W0_41, b(8, 3)]);
}

/// The same function with a cold part that does not come back: the instruction behind
/// the `ADRP` stays all the same. Nothing that this file says branches to it, and that is
/// no reason to move it: a file does not say everything that enters its code.
#[test]
fn the_instruction_behind_an_adrp_stays_when_nothing_is_seen_to_branch_to_it() {
    let (hot, cold) = rewritten(RET);
    assert!(is_branch(hot[2]), "{hot:08x?}");
    assert_eq!(hot[3], LDR_W1_X1_16, "{hot:08x?}");
    assert_eq!(cold, [ADRP_X1, MOVZ_W0_41, RET]);
}

/// What the rewrite says of the other section: how much code it is, and that it is not
/// instrumented. Where that code comes into the text is nothing a patch of one instruction
/// has to keep clear of, so nothing is said of it (on x86 the line ends with the number of
/// such places).
#[test]
fn the_other_section_is_named_without_a_word_on_where_it_comes_in() {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("split");
    std::fs::write(&input, split_file(b(8, 3))).expect("write input");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&input)
        .arg("-o")
        .arg(dir.path().join("split.cov"))
        .env("NO_COLOR", "1")
        .output()
        .expect("run truant");
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    let line = said
        .lines()
        .find(|line| line.contains("other sections than .text"))
        .unwrap_or_else(|| panic!("no line on the other section:\n{said}"));
    assert!(
        line.ends_with(
            "12 bytes of code are in other sections than .text (24 bytes): text (12 bytes). \
             That code is not instrumented and reports no coverage"
        ),
        "{line}"
    );
}
