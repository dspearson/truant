//! Load-exclusive / store-exclusive sequences (the loops behind every atomic
//! read-modify-write without the LSE instructions) must not be cut up by block starts.
//!
//! A `stxr` only succeeds while the exclusive monitor set by the `ldxr` is intact. The
//! coverage trampoline of a block that starts at the `stxr` (the word after a conditional
//! branch is a block start) loads and stores before it runs the displaced `stxr`; that
//! clears the monitor on real cores, the store never succeeds, and the retry loop spins
//! forever.
//!
//! Static-only: the rewritten files are decoded with capstone.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

/// `cmp x1, x2`
const CMP_X1_X2: u32 = 0xEB02_003F;

fn bne(at: u64, target: u64) -> u32 {
    0x5400_0001 | ((((target as i64 - at as i64) / 4) as u32 & 0x7_FFFF) << 5)
}

/// `cbnz w3, target`
fn cbnz_w3(at: u64, target: u64) -> u32 {
    0x3500_0003 | ((((target as i64 - at as i64) / 4) as u32 & 0x7_FFFF) << 5)
}

fn patched(out: &[u8], va: u64) -> bool {
    decode(&read_va(out, va, 4), va)[0].mnemonic == "b"
}

/// The compare-and-swap loop
///
/// ```text
/// f: 0x401000  <load-exclusive>
///    0x401004  cmp x1, x2
///    0x401008  b.ne 0x401014          the word after a branch starts a block ...
///    0x40100c  <store-exclusive>      ... so does this one
///    0x401010  cbnz w3, 0x401000
///    0x401014  ret
/// ```
fn cas_loop(load: u32, store: u32) -> Vec<u8> {
    let text = words(&[
        load,
        CMP_X1_X2,
        bne(TEXT_VA + 8, TEXT_VA + 0x14),
        store,
        cbnz_w3(TEXT_VA + 0x10, TEXT_VA),
        RET,
    ]);
    build_elf(&text, TEXT_VA, &[Sym::func("f", TEXT_VA, 0x18)])
}

/// (load, store) pairs, assembled with llvm-mc.
const PAIRS: &[(&str, u32, u32)] = &[
    ("ldxr x / stxr x", 0xC85F_7C01, 0xC803_7C04),
    ("ldxr w / stxr w", 0x885F_7C01, 0x8803_7C04),
    ("ldxrb / stxrb", 0x085F_7C01, 0x0803_7C04),
    ("ldxrh / stxrh", 0x485F_7C01, 0x4803_7C04),
    ("ldaxr x / stlxr x", 0xC85F_FC01, 0xC803_FC04),
    ("ldaxr w / stxr w", 0x885F_FC01, 0x8803_7C04),
    ("ldxp / stxp", 0xC87F_0801, 0xC823_1404),
    ("ldaxp / stlxp", 0xC87F_8801, 0xC823_9404),
];

#[test]
fn no_block_starts_between_a_load_exclusive_and_its_store() {
    for &(name, load, store) in PAIRS {
        let elf = cas_loop(load, store);
        let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
        assert!(
            patched(&out, TEXT_VA),
            "{name}: the function start is instrumented"
        );
        assert!(
            patched(&out, TEXT_VA + 0x14),
            "{name}: the code after the loop is instrumented"
        );
        assert!(
            !patched(&out, TEXT_VA + 0xc),
            "{name}: the store-exclusive was patched"
        );
        let off = TEXT_OFF + 0xc;
        assert_eq!(
            out[off..off + 4],
            elf[off..off + 4],
            "{name}: the store-exclusive changed"
        );
    }
}

#[test]
fn instructions_that_only_look_like_exclusives_do_not_matter() {
    // Acquire/release loads and stores, LSE atomics: no monitor, nothing to protect.
    for (name, load, store) in [
        ("ldar / stlr", 0xC8DF_FC01u32, 0xC89F_FC01u32),
        ("ldadd / cas", 0xF821_0002, 0xC8A1_7C02),
        ("ldapr / stllr", 0xF8BF_C001, 0xC89F_7C01),
    ] {
        let elf = cas_loop(load, store);
        let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
        assert!(
            patched(&out, TEXT_VA + 0xc),
            "{name}: the block after the branch is instrumented"
        );
    }
}

#[test]
fn a_loop_without_branches_in_the_middle_is_instrumented_at_both_ends() {
    // The usual shape: ldxr; op; stxr; cbnz retry. The only block starts are the loop head
    // (the target of the cbnz) and the word after it.
    let text = words(&[
        0xC85F_7C01, // ldxr x1, [x0]
        0x9100_0421, // add x1, x1, #1
        0xC803_7C01, // stxr w3, x1, [x0]
        cbnz_w3(TEXT_VA + 0xc, TEXT_VA),
        RET,
    ]);
    let elf = build_elf(&text, TEXT_VA, &[Sym::func("f", TEXT_VA, 0x14)]);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert!(patched(&out, TEXT_VA));
    assert!(patched(&out, TEXT_VA + 0x10));
    for interior in [4, 8, 0xc] {
        assert!(
            !patched(&out, TEXT_VA + interior),
            "+{interior:#x} was patched"
        );
    }
}
