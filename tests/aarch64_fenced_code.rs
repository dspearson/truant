//! Code that is fenced in with pages of invalid words: what a tool of Valgrind keeps for
//! the program under it, in AArch64 code. What that code is, and what a patch in it does,
//! is told in `valgrind_tool_e2e`, which runs a rewritten memcheck on x86-64.
//!
//! On AArch64 the fences are pages of the word `0xFFFFFFFF`. In the memcheck of an
//! AArch64 system the code between them is 40 words. That file is stripped, and a rewrite
//! found nothing to patch there; with the names that a Valgrind built from its source has
//! for the routines, 18 of the 40 words were a branch to the added code after a rewrite.
//!
//! Static-only: the rewritten files are decoded with capstone.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

/// What Valgrind fills its fences with.
const INVALID: u32 = 0xFFFF_FFFF;

/// A page of them.
const PAGE: usize = 4096 / 4;

/// Code as it stands between the fences: a system call that does not come back, with an
/// invalid word behind it, a function with a loop and a function with a branch forward.
const KEPT: [u32; 12] = [
    0xD280_1168, // stub:   mov  x8, #139
    0xD400_0001, //         svc  #0
    INVALID,
    0xAA00_03E2, // length: mov  x2, x0
    0x3840_1441, //         ldrb w1, [x2], #1
    0x35FF_FFE1, //         cbnz w1, . - 4
    0xCB00_0040, //         sub  x0, x2, x0
    RET,
    0x3940_0000, // first:  ldrb w0, [x0]
    0x3400_0040, //         cbz  w0, . + 8
    0x5280_0020, //         mov  w0, #1
    RET,
];

/// `mov w0, #value`
fn mov_w0(value: u32) -> u32 {
    0x5280_0000 | (value << 5)
}

/// Where the parts of a file are.
struct Layout {
    /// The first word of the first fence.
    fence: u64,
    /// The code between the fences.
    kept: u64,
    /// The first word behind the second fence: the function `after`.
    after: u64,
}

/// ```text
/// _start: 0x401000  mov w0, #0
///                   ret
///                   nop ...              82 words: the fence does not begin on a page
///         0x401148  0xFFFFFFFF ...       `first` words
/// stub:             KEPT, then `more` words of padding
///                   0xFFFFFFFF ...       `second` words
/// after:            mov w0, #1
///                   ret
/// ```
///
/// `named` says whether the file names its functions and says where its code is, as a
/// tool of Valgrind does that was built from its source; a stripped file names next to
/// nothing.
fn file(first: usize, more: usize, second: usize, named: bool) -> (Vec<u8>, Layout) {
    let mut text = vec![mov_w0(0), RET];
    text.resize(0x148 / 4, NOP);
    let fence = TEXT_VA + text.len() as u64 * 4;
    text.resize(text.len() + first, INVALID);
    let kept = TEXT_VA + text.len() as u64 * 4;
    text.extend(KEPT);
    text.resize(text.len() + more, NOP);
    let second_fence = TEXT_VA + text.len() as u64 * 4;
    text.resize(text.len() + second, INVALID);
    let after = TEXT_VA + text.len() as u64 * 4;
    text.extend([mov_w0(1), RET]);

    let mut symbols = vec![Sym::func("_start", TEXT_VA, 8)];
    if named {
        symbols.push(Sym::mapping("$x", TEXT_VA));
        if first > 0 {
            symbols.push(Sym::mapping("$d", fence));
        }
        symbols.extend([
            Sym::mapping("$x", kept),
            Sym::func("stub", kept, 12),
            Sym::mapping("$d", kept + 8),
            Sym::mapping("$x", kept + 12),
            Sym::func("length", kept + 12, 20),
            Sym::func("first", kept + 32, 16),
        ]);
        if second > 0 {
            symbols.push(Sym::mapping("$d", second_fence));
        }
        symbols.extend([Sym::mapping("$x", after), Sym::func("after", after, 8)]);
    }
    let layout = Layout { fence, kept, after };
    (build_elf(&words(&text), TEXT_VA, &symbols), layout)
}

/// The addresses in `from..to` whose word is not the same in the two files.
fn changed(before: &[u8], after: &[u8], from: u64, to: u64) -> Vec<u64> {
    (from..to)
        .step_by(4)
        .filter(|&va| read_va(before, va, 4) != read_va(after, va, 4))
        .collect()
}

fn patched(out: &[u8], va: u64) -> bool {
    decode(&read_va(out, va, 4), va)[0].mnemonic == "b"
}

#[test]
fn fenced_code_that_the_file_names_is_left_as_it_is() {
    let (elf, at) = file(PAGE, 0, PAGE, true);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(changed(&elf, &out, at.fence, at.after), Vec::<u64>::new());
    // The code around it is instrumented as ever.
    assert!(patched(&out, TEXT_VA), "_start");
    assert!(patched(&out, at.after), "after");
}

#[test]
fn fenced_code_in_a_stripped_file_is_left_as_it_is() {
    // Nothing names the routines here, but the places their branches go to are known.
    let (elf, at) = file(PAGE, 0, PAGE, false);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(changed(&elf, &out, at.fence, at.after), Vec::<u64>::new());
    assert!(patched(&out, TEXT_VA), "_start");
}

#[test]
fn what_is_not_fenced_in_is_instrumented_as_ever() {
    // Fences that are a word short of a page, on either side; one fence alone; and two
    // that are further apart than a fence keeps anything in.
    let far = 64 * 1024 / 4;
    for (first, more, second, what) in [
        (PAGE - 1, 0, PAGE, "a short first fence"),
        (PAGE, 0, PAGE - 1, "a short second fence"),
        (PAGE, 0, 0, "no second fence"),
        (0, 0, PAGE, "no first fence"),
        (PAGE, far, PAGE, "fences far apart"),
    ] {
        let (elf, at) = file(first, more, second, true);
        let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
        for (name, va) in [
            ("stub", at.kept),
            ("length", at.kept + 12),
            ("first", at.kept + 32),
        ] {
            assert!(patched(&out, va), "{what}: {name}");
        }
        assert!(patched(&out, at.after), "{what}: after");

        // In the stripped file the places that the branches of the routines go to are
        // found and patched.
        let (elf, at) = file(first, more, second, false);
        let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
        let in_the_code = changed(&elf, &out, at.kept, at.kept + 48);
        assert!(!in_the_code.is_empty(), "{what}, stripped");
    }

    // Two fences that are as far apart as a fence keeps something in.
    let (elf, at) = file(PAGE, far - KEPT.len(), PAGE, true);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(changed(&elf, &out, at.fence, at.after), Vec::<u64>::new());
}
