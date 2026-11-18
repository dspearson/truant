//! A table of trampolines in AArch64 code that the program maps again at other addresses:
//! the table of libffi. What it is, and what a patch in it does, is told in
//! `trampoline_table_e2e`, which runs a program with such a table. In the libffi of an
//! AArch64 system 511 of the 512 trampolines began with a branch to the added code after a
//! rewrite.
//!
//! Static-only: the rewritten files are decoded with capstone.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

/// A trampoline of libffi for Linux, as it is in the library:
///
/// ```text
/// sub sp, sp, #16
/// str x17, [sp]
/// adr x17, . + 16376        the data of this trampoline, in the page behind the table
/// ldr x17, [x17]
/// str x17, [sp, #8]
/// adr x17, . + 16372        the code it goes to
/// ldr x17, [x17]
/// br  x17
/// ```
const LINUX: [u32; 8] = [
    0xD100_43FF,
    0xF900_03F1,
    0x1001_FFD1,
    0xF940_0231,
    0xF900_07F1,
    0x1001_FFB1,
    0xF940_0231,
    0xD61F_0220,
];

/// A trampoline of libffi for macOS: `adr x16, . - 16384; ldp x17, x16, [x16]; br x16; nop`.
const MACOS: [u32; 4] = [0x10FE_0010, 0xA940_4211, 0xD61F_0200, NOP];

/// A function that passes its call on to the object it is given, as a compiler writes it
/// many times alike: `ldr x16, [x0]; ldr x16, [x16, #16]; br x16; nop`. It works on what it
/// is given, not on where it stands.
const FORWARDER: [u32; 4] = [0xF940_0010, 0xF940_0A10, 0xD61F_0200, NOP];

/// `mov w0, #value`
fn mov_w0(value: u32) -> u32 {
    0x5280_0000 | (value << 5)
}

/// Where the table begins: on the page behind the one with `_start`.
const TABLE: u64 = TEXT_VA + 0x1000;
/// How long it is: 16 KiB, the page of the machines it is made for.
const TABLE_LEN: u64 = 0x4000;
/// The function behind it.
const AFTER: u64 = TABLE + TABLE_LEN;

/// ```text
/// _start: 0x401000  mov w0, #0
///                   ret
///                   nop ...              up to the end of the page
/// table:  0x402000  <piece> ...          16 KiB of it
/// after:  0x406000  mov w0, #1
///                   ret
/// ```
///
/// `named` says whether the file names its functions and says where its code is, as a
/// file with symbols does; a stripped file names next to nothing.
fn file_with_a_table(piece: &[u32], named: bool) -> Vec<u8> {
    let mut text = vec![mov_w0(0), RET];
    text.resize(0x1000 / 4, NOP);
    text.extend(piece.iter().cycle().take(TABLE_LEN as usize / 4));
    text.extend([mov_w0(1), RET]);
    let mut symbols = vec![Sym::func("_start", TEXT_VA, 8)];
    if named {
        symbols.extend([
            Sym::mapping("$x", TEXT_VA),
            Sym::func("trampoline_code_table", TABLE, TABLE_LEN),
            Sym::func("after", AFTER, 8),
        ]);
    }
    build_elf(&words(&text), TEXT_VA, &symbols)
}

/// How many words of the table differ between the two files.
fn changed_in_the_table(before: &[u8], after: &[u8]) -> usize {
    (TABLE..TABLE + TABLE_LEN)
        .step_by(4)
        .filter(|&va| read_va(before, va, 4) != read_va(after, va, 4))
        .count()
}

fn patched(out: &[u8], va: u64) -> bool {
    decode(&read_va(out, va, 4), va)[0].mnemonic == "b"
}

#[test]
fn the_trampoline_table_of_libffi_is_left_as_it_is() {
    for (piece, what) in [(&LINUX[..], "Linux"), (&MACOS[..], "macOS")] {
        for named in [true, false] {
            let elf = file_with_a_table(piece, named);
            let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
            assert_eq!(
                changed_in_the_table(&elf, &out),
                0,
                "{what}, functions named: {named}"
            );
            // The code around the table is instrumented as ever. (In the file that names
            // nothing, the function behind the table is known only if the word in front
            // of it is a branch.)
            assert!(patched(&out, TEXT_VA), "{what}, {named}: _start");
            if named {
                assert!(patched(&out, AFTER), "{what}: after");
            }
        }
    }
}

#[test]
fn a_page_of_functions_that_are_all_alike_is_no_table() {
    // Every one of them is a block of its own, and the first begins the function that
    // the symbol names.
    let elf = file_with_a_table(&FORWARDER, true);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    // One patch at the start of the first, and one for each at the word behind its jump.
    assert_eq!(
        changed_in_the_table(&elf, &out),
        1 + TABLE_LEN as usize / 16
    );
    assert!(patched(&out, TABLE) && patched(&out, TABLE + 12));

    // Nor is a page of padding, which is repeated as well: the code around it is
    // instrumented as ever.
    let elf = file_with_a_table(&[NOP], true);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert!(patched(&out, TEXT_VA) && patched(&out, AFTER));
}
