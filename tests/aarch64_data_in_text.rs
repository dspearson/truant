//! Data inside `.text` (literal pools, jump tables) must not be patched as code.
//!
//! The AArch64 block builder made the word after every `ret` and unconditional branch a
//! block start, so a literal pool right after a function was overwritten with a `b` to a
//! trampoline, and `ldr x1, <pool>` then loaded a branch instruction. It also decoded
//! with a sweep that stopped at the first word capstone could not decode, so a data word
//! (or an instruction capstone does not know) hid every branch after it from the analysis.
//!
//! The ELF mapping symbols (`$x` starts code, `$d` starts data) say where the data is.
//! Without them, a function that contains words that are not code is left alone.
//!
//! Static-only: the rewritten files are decoded with capstone.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

const MOVZ_X0_1: u32 = 0xD280_0020;
const ADD_X0_X0_X1: u32 = 0x8B01_0000;
/// A word capstone cannot decode, and the kind of thing a pool holds: an address, a
/// float, a hash.
const NOT_CODE: u32 = 0xFFFF_FFFF;

/// `ldr x1, <literal at target>` located at `at`.
fn ldr_literal(at: u64, target: u64) -> u32 {
    0x5800_0001 | ((((target - at) / 4) as u32 & 0x7_FFFF) << 5)
}

/// `b.eq target` located at `at`.
fn beq(at: u64, target: u64) -> u32 {
    0x5400_0000 | ((((target - at) / 4) as u32 & 0x7_FFFF) << 5)
}

fn rewritten(elf: &[u8]) -> Vec<u8> {
    rewrite_bytes(elf, |_| {}).expect("rewrite").1
}

/// Was the instruction at `va` replaced by a branch (to its trampoline)?
fn patched(out: &[u8], va: u64) -> bool {
    decode(&read_va(out, va, 4), va)[0].mnemonic == "b"
}

/// Are the `len` bytes at `va` as they were in `original`?
fn untouched(out: &[u8], original: &[u8], va: u64, len: usize) -> bool {
    let off = (va - BASE_VA) as usize;
    out[off..off + len] == original[off..off + len]
}

/// A function with a literal pool after its `ret`, then a second function:
///
/// ```text
/// f:    0x401000  movz x0, #1
///       0x401004  ldr x1, pool
///       0x401008  add x0, x0, x1
///       0x40100c  ret
/// pool: 0x401010  .quad <pool>
/// g:    0x401018  nop
///       0x40101c  ret
/// ```
fn pool_elf(pool: [u32; 2], mapping: bool) -> Vec<u8> {
    let text = words(&[
        MOVZ_X0_1,
        ldr_literal(TEXT_VA + 4, TEXT_VA + 0x10),
        ADD_X0_X0_X1,
        RET,
        pool[0],
        pool[1],
        NOP,
        RET,
    ]);
    let mut symbols = vec![
        // The size of a function includes the pool after its `ret`.
        Sym::func("f", TEXT_VA, 0x18),
        Sym::func("g", TEXT_VA + 0x18, 8),
    ];
    if mapping {
        symbols.push(Sym::mapping("$x", TEXT_VA));
        symbols.push(Sym::mapping("$d", TEXT_VA + 0x10));
        symbols.push(Sym::mapping("$x", TEXT_VA + 0x18));
    }
    build_elf(&text, TEXT_VA, &symbols)
}

#[test]
fn literal_pool_marked_with_mapping_symbols_is_not_patched() {
    let elf = pool_elf([0x0041_2345, 0], true);
    let out = rewritten(&elf);
    assert!(
        untouched(&out, &elf, TEXT_VA + 0x10, 8),
        "the pool was overwritten"
    );
    assert!(patched(&out, TEXT_VA), "f is still instrumented");
    assert!(patched(&out, TEXT_VA + 0x18), "g is still instrumented");
}

#[test]
fn pool_words_that_look_like_branches_are_not_analysed() {
    // Two `ret` words in the pool: without the mapping symbols the word after each would
    // be a block start.
    let elf = pool_elf([RET, RET], true);
    let out = rewritten(&elf);
    assert!(
        untouched(&out, &elf, TEXT_VA + 0x10, 8),
        "the pool was overwritten"
    );
    assert!(patched(&out, TEXT_VA));
    assert!(patched(&out, TEXT_VA + 0x18));
}

#[test]
fn function_with_a_pool_is_left_alone_without_mapping_symbols() {
    // A stripped binary: nothing says that 0x401010 is data, but the words there are not
    // code, so the function that contains them is not touched.
    let elf = pool_elf([0x0041_2345, 0], false);
    let out = rewritten(&elf);
    assert!(
        untouched(&out, &elf, TEXT_VA, 0x18),
        "f was modified: {:x?}",
        &out[TEXT_OFF..TEXT_OFF + 0x18]
    );
    assert!(
        patched(&out, TEXT_VA + 0x18),
        "g, which has no such words, is instrumented"
    );
}

#[test]
fn undecodable_word_in_a_function_without_mapping_symbols_skips_that_function() {
    //   f: nop; <not code>; ret       g: nop; ret
    let text = words(&[NOP, NOT_CODE, RET, NOP, RET]);
    let symbols = [
        Sym::func("f", TEXT_VA, 0xc),
        Sym::func("g", TEXT_VA + 0xc, 8),
    ];
    let elf = build_elf(&text, TEXT_VA, &symbols);
    let out = rewritten(&elf);
    assert!(untouched(&out, &elf, TEXT_VA, 0xc), "f was modified");
    assert!(patched(&out, TEXT_VA + 0xc), "g is instrumented");
}

#[test]
fn analysis_goes_on_after_a_word_capstone_does_not_know() {
    // The mapping symbols say that the word at 0x401004 is code (an instruction capstone
    // has no decoder for). The branch behind it still has to be analysed.
    //
    //   0x401000  nop
    //   0x401004  <unknown instruction>
    //   0x401008  b.eq 0x401014
    //   0x40100c  nop              block start: follows a branch
    //   0x401010  nop
    //   0x401014  ret              block start: target of the branch
    let text = words(&[
        NOP,
        NOT_CODE,
        beq(TEXT_VA + 8, TEXT_VA + 0x14),
        NOP,
        NOP,
        RET,
    ]);
    let symbols = [Sym::func("f", TEXT_VA, 0x18), Sym::mapping("$x", TEXT_VA)];
    let elf = build_elf(&text, TEXT_VA, &symbols);
    let out = rewritten(&elf);
    assert!(patched(&out, TEXT_VA));
    assert!(patched(&out, TEXT_VA + 0xc), "the word after the branch");
    assert!(patched(&out, TEXT_VA + 0x14), "the target of the branch");
    // The unknown instruction itself sits in the middle of the first block.
    assert!(untouched(&out, &elf, TEXT_VA + 4, 4));
}

#[test]
fn adrp_before_data_is_not_paired_with_a_data_word() {
    // An `adrp` was once displaced together with the instruction after it (the pair was
    // relocated as a unit). When that next word is data, it must stay where it is.
    //
    //   f: 0x401000  adrp x0, <page>
    //   d: 0x401004  .word <data>
    //   g: 0x401008  nop; ret
    let adrp_x0 = 0x9000_0000u32;
    let text = words(&[adrp_x0, 0x0041_2345, NOP, RET]);
    let symbols = [
        Sym::func("f", TEXT_VA, 8),
        Sym::func("g", TEXT_VA + 8, 8),
        Sym::mapping("$x", TEXT_VA),
        Sym::mapping("$d", TEXT_VA + 4),
        Sym::mapping("$x", TEXT_VA + 8),
    ];
    let elf = build_elf(&text, TEXT_VA, &symbols);
    let out = rewritten(&elf);
    assert!(patched(&out, TEXT_VA));
    assert!(
        untouched(&out, &elf, TEXT_VA + 4, 4),
        "the data word was overwritten"
    );
}

#[test]
fn a_word_that_is_loaded_as_a_literal_is_not_patched() {
    // No mapping symbols (a stripped file, or a Go program), and a pool whose words happen
    // to be valid instructions, so nothing looks wrong with the function. The word after
    // the `ret` is a block start like any other, and it was overwritten with a branch:
    // `ldr x1, <pool>` then loaded the branch. That an instruction loads the pool as a
    // literal is what says it is data.
    let elf = pool_elf([MOVZ_X0_1, ADD_X0_X0_X1], false);
    let out = rewritten(&elf);
    assert!(
        untouched(&out, &elf, TEXT_VA + 0x10, 8),
        "the pool was overwritten: {:x?}",
        &out[TEXT_OFF + 0x10..TEXT_OFF + 0x18]
    );
    assert!(patched(&out, TEXT_VA), "f is still instrumented");
    assert!(patched(&out, TEXT_VA + 0x18), "g is still instrumented");
}

#[test]
fn every_kind_of_literal_load_marks_its_literal() {
    // ldr w1, ldrsw x1, ldr d0 and ldr q0, each with a pool right behind a `ret` (so that
    // its first word is a block start) holding words that decode as instructions.
    //
    //   0x401000  ldr w1, a;  ldrsw x1, b;  ldr d0, c;  ldr q0, d;  ret
    //   0x401014  a: .word                 0x401018  ret
    //   0x40101c  b: .word                 0x401020  ret
    //   0x401024  c: .quad                 0x40102c  ret
    //   0x401030  d: .quad, .quad          0x401040  ret
    //   0x401044  nop; ret
    let lit = |at: u64, target: u64, op: u32| op | ((((target - at) / 4) as u32 & 0x7_FFFF) << 5);
    let text = words(&[
        lit(TEXT_VA, TEXT_VA + 0x14, 0x1800_0001),
        lit(TEXT_VA + 4, TEXT_VA + 0x1c, 0x9800_0001),
        lit(TEXT_VA + 8, TEXT_VA + 0x24, 0x5C00_0000),
        lit(TEXT_VA + 0xc, TEXT_VA + 0x30, 0x9C00_0000),
        RET,
        MOVZ_X0_1,
        RET,
        MOVZ_X0_1,
        RET,
        MOVZ_X0_1,
        ADD_X0_X0_X1,
        RET,
        MOVZ_X0_1,
        ADD_X0_X0_X1,
        MOVZ_X0_1,
        ADD_X0_X0_X1,
        RET,
        NOP,
        RET,
    ]);
    let elf = build_elf(&text, TEXT_VA, &[]);
    let out = rewritten(&elf);
    for (va, len) in [(0x14, 4), (0x1c, 4), (0x24, 8), (0x30, 16)] {
        assert!(
            untouched(&out, &elf, TEXT_VA + va, len),
            "the {len}-byte literal at +{va:#x} was overwritten"
        );
    }
    assert!(patched(&out, TEXT_VA), "the code that loads them");
    assert!(patched(&out, TEXT_VA + 0x44), "the code behind the pools");
}

#[test]
fn zero_padding_at_the_end_of_a_function_is_not_a_pool() {
    // The Go linker counts the padding between two functions into the size of the first.
    // Zero words are not code, and a function with words that are not code is left alone
    // when no mapping symbols say what they are: three functions in four of a Go program
    // got no coverage at all.
    //
    //   f: nop; ret; 0; 0        g: nop; ret
    let text = words(&[NOP, RET, 0, 0, NOP, RET]);
    let symbols = [
        Sym::func("f", TEXT_VA, 0x10),
        Sym::func("g", TEXT_VA + 0x10, 8),
    ];
    let elf = build_elf(&text, TEXT_VA, &symbols);
    let out = rewritten(&elf);
    assert!(patched(&out, TEXT_VA), "f is instrumented");
    assert!(
        untouched(&out, &elf, TEXT_VA + 8, 8),
        "the padding stays as it is"
    );
    assert!(patched(&out, TEXT_VA + 0x10), "g is instrumented");
}

#[test]
fn zero_words_in_the_middle_of_a_function_still_count() {
    //   f: nop; 0; ret; 0        g: nop; ret
    let text = words(&[NOP, 0, RET, 0, NOP, RET]);
    let symbols = [
        Sym::func("f", TEXT_VA, 0x10),
        Sym::func("g", TEXT_VA + 0x10, 8),
    ];
    let elf = build_elf(&text, TEXT_VA, &symbols);
    let out = rewritten(&elf);
    assert!(untouched(&out, &elf, TEXT_VA, 0x10), "f was modified");
    assert!(patched(&out, TEXT_VA + 0x10), "g is instrumented");
}

/// `b target` located at `at`.
fn b(at: u64, target: u64) -> u32 {
    0x1400_0000 | (((target.wrapping_sub(at) / 4) as u32) & 0x03FF_FFFF)
}

/// Two functions with a table of constants between them:
///
/// ```text
/// f:      0x401000  nop (x7); ret                      0x20 bytes
/// table:  0x401020  b <somewhere>; movz; add; movz     every word a valid instruction
/// g:      0x401030  nop (x7); ret                      0x20 bytes
/// ```
fn table_between_functions(symbols: &[Sym]) -> Vec<u8> {
    let mut w = vec![NOP; 7];
    w.push(RET);
    w.extend([
        b(TEXT_VA + 0x20, TEXT_VA + 0x34),
        MOVZ_X0_1,
        ADD_X0_X0_X1,
        MOVZ_X0_1,
    ]);
    w.extend([NOP; 7]);
    w.push(RET);
    build_elf(&words(&w), TEXT_VA, symbols)
}

#[test]
fn what_lies_between_the_functions_a_file_names_is_not_patched() {
    // A stripped library still says where its functions are (here symbols stand in for the
    // unwind tables). The table is in none of them. Its first word follows a `ret`, its
    // second a word that decodes as a branch: both were block starts, and both were
    // overwritten, as nothing about them looks wrong.
    let elf = table_between_functions(&[
        Sym::func("f", TEXT_VA, 0x20),
        Sym::func("g", TEXT_VA + 0x30, 0x20),
    ]);
    let out = rewritten(&elf);
    assert!(
        untouched(&out, &elf, TEXT_VA + 0x20, 0x10),
        "the table was overwritten: {:x?}",
        &out[TEXT_OFF + 0x20..TEXT_OFF + 0x30]
    );
    assert!(patched(&out, TEXT_VA), "f is instrumented");
    assert!(patched(&out, TEXT_VA + 0x30), "g is instrumented");
}

#[test]
fn a_file_that_names_few_functions_is_judged_by_its_words() {
    // Without symbols (and without unwind tables) there is no saying what a function is,
    // and what looks like code is taken for code, as before: the table of valid
    // instructions is patched. That is the limit of what such a file allows.
    let elf = table_between_functions(&[]);
    let out = rewritten(&elf);
    assert!(patched(&out, TEXT_VA), "the code before the table");
    assert!(
        !untouched(&out, &elf, TEXT_VA + 0x20, 8),
        "the first two words of the table are block starts like any other"
    );
}

#[test]
fn a_block_that_runs_into_a_word_that_is_no_instruction_is_not_code() {
    // The same without symbols, and with a table as tables are: some of its words decode,
    // some do not. The word behind the one that looks like a branch starts a block, and
    // that block runs into a word that is no instruction before it ends. It is left alone
    // (it was patched).
    //
    //   0x401000  nop; ret
    //   0x401008  b <somewhere>; movz; <not code>; movz
    //   0x401018  nop; ret
    let text = words(&[
        NOP,
        RET,
        b(TEXT_VA + 8, TEXT_VA + 0x18),
        MOVZ_X0_1,
        NOT_CODE,
        MOVZ_X0_1,
        NOP,
        RET,
    ]);
    let elf = build_elf(&text, TEXT_VA, &[]);
    let out = rewritten(&elf);
    assert!(
        untouched(&out, &elf, TEXT_VA + 0xc, 0xc),
        "the table was overwritten: {:x?}",
        &out[TEXT_OFF + 8..TEXT_OFF + 0x18]
    );
    assert!(patched(&out, TEXT_VA), "the code before it");
    assert!(patched(&out, TEXT_VA + 0x18), "the code behind it");
}
