//! A word that only traps stays where it is.
//!
//! What handles a trap is told the address at which it happened, and may look that address
//! up. A patch for coverage displaces the first instruction of a block, and so does the
//! patch of a hook: a `brk`, a `hlt` or a `udf` there was carried into the added code and
//! trapped at an address in it. (The entry of persistent mode is in
//! `persistent_addr_checks.rs`.)
//!
//! Static-only: nothing AArch64 runs on the machine these tests are written on, so the
//! rewritten file is compared with the original word by word.
#![cfg(feature = "aarch64")]

mod aarch64_common;
mod common;

use aarch64_common::*;

/// The start of the build information the Go linker puts into every program.
const GO_MARKER: &[u8] = b"\xff Go buildinf:\x08\x02";

/// `cbz w0, <three instructions on>`.
const CBZ_W0_PLUS_12: u32 = 0x3400_0060;
/// `cbz x1, <three instructions on>`.
const CBZ_X1_PLUS_12: u32 = 0xB400_0061;
/// `movz w0, #1`.
const MOVZ_W0_1: u32 = 0x5280_0020;
/// `ldr x0, [x1, #8]`: it faults when x1 is nil.
const LDR_X0_X1_8: u32 = 0xF940_0420;
/// `brk #1`: what a compiler puts where the program must not go on.
const BRK_1: u32 = 0xD420_0020;
/// `hlt #0`.
const HLT_0: u32 = 0xD440_0000;
/// `udf #1`: the word that is undefined for good.
const UDF_1: u32 = 0x0000_0001;
/// `adrp x0, <page 1 ahead>`.
const ADRP_X0_NEXT_PAGE: u32 = 0xB000_0000;
/// A hook that does nothing: `ret`.
const RET_SHELLCODE: &str = "[0xC0, 0x03, 0x5F, 0xD6]";

/// The word at `offset` of the text of a file.
fn word(file: &[u8], offset: usize) -> u32 {
    let at = TEXT_OFF + offset;
    u32::from_le_bytes(file[at..at + 4].try_into().unwrap())
}

/// A function that branches to a trap, and a second function behind it. With `mapped`
/// the file says that all of it is code (a mapping symbol).
fn branches_to(trap: u32, mapped: bool) -> Vec<u8> {
    let text = words(&[
        CBZ_W0_PLUS_12, // 0x00: goes to the trap
        MOVZ_W0_1,      // 0x04
        RET,            // 0x08
        trap,           // 0x0c: a block of its own, the target of the branch
        NOP,            // 0x10: second function
        RET,            // 0x14
    ]);
    let mut symbols = vec![
        Sym::func("start", TEXT_VA, 0x10),
        Sym::func("second", TEXT_VA + 0x10, 8),
    ];
    if mapped {
        symbols.push(Sym::mapping("$x", TEXT_VA));
    }
    build_elf(&text, TEXT_VA, &symbols)
}

#[test]
fn a_trap_at_the_start_of_a_block_is_not_displaced() {
    for trap in [BRK_1, HLT_0] {
        for mapped in [false, true] {
            let (result, out) = rewrite_bytes(&branches_to(trap, mapped), |_| {}).expect("rewrite");
            assert_eq!(word(&out, 0x0c), trap, "the trap was displaced");
            // The blocks around it are patched as usual.
            assert!(
                result.blocks_instrumented >= 2,
                "{}",
                result.blocks_instrumented
            );
            assert_ne!(word(&out, 0x00), CBZ_W0_PLUS_12);
            assert_ne!(word(&out, 0x10), NOP);
        }
    }
}

/// `udf` is no instruction to the sweep. In a file that does not say where its data is, a
/// word like it makes the function around it suspect, and nothing of that function is
/// patched. A file with mapping symbols says that the word is code: there it began a block
/// like any other instruction and was displaced.
#[test]
fn an_undefined_word_at_the_start_of_a_block_is_not_displaced() {
    let (result, out) = rewrite_bytes(&branches_to(UDF_1, true), |_| {}).expect("rewrite");
    assert_eq!(word(&out, 0x0c), UDF_1, "the word was displaced");
    assert!(
        result.blocks_instrumented >= 2,
        "{}",
        result.blocks_instrumented
    );
    assert_ne!(word(&out, 0x00), CBZ_W0_PLUS_12);
    assert_ne!(word(&out, 0x10), NOP);
}

/// An `adrp` was once displaced together with the instruction behind it, which uses the
/// page address. A trap behind it is not that instruction: the `adrp` goes alone, as it
/// does in front of everything else now.
#[test]
fn a_trap_is_not_displaced_as_the_second_word_behind_an_adrp() {
    let text = words(&[
        ADRP_X0_NEXT_PAGE, // 0x00: block start
        BRK_1,             // 0x04
        NOP,               // 0x08: second function
        RET,               // 0x0c
    ]);
    let elf = build_elf(
        &text,
        TEXT_VA,
        &[
            Sym::func("start", TEXT_VA, 8),
            Sym::func("second", TEXT_VA + 8, 8),
        ],
    );
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_ne!(word(&out, 0x00), ADRP_X0_NEXT_PAGE, "the block is patched");
    assert_eq!(
        word(&out, 0x04),
        BRK_1,
        "the trap was displaced with the adrp"
    );
}

/// Where an instruction that can fault stays in place (a Go program), the patch of its
/// block goes to the first instruction behind it that cannot fault. Not to a trap: the
/// block gets no patch then.
#[test]
fn the_patch_does_not_go_to_a_trap_behind_an_instruction_that_can_fault() {
    let text = words(&[
        CBZ_X1_PLUS_12, // 0x00: goes to the return
        LDR_X0_X1_8,    // 0x04: a block of two, and its first instruction can fault
        BRK_1,          // 0x08
        RET,            // 0x0c
    ]);
    let symbols = [Sym::func("f", TEXT_VA, 0x10)];
    let go = build_elf_with_data(&text, TEXT_VA, &symbols, GO_MARKER);
    let (_, out) = rewrite_bytes(&go, |_| {}).expect("rewrite");
    assert_eq!(word(&out, 0x04), LDR_X0_X1_8, "the load was displaced");
    assert_eq!(word(&out, 0x08), BRK_1, "the trap was displaced");
    assert_ne!(
        word(&out, 0x00),
        CBZ_X1_PLUS_12,
        "the block in front is patched"
    );

    // In another program the load is displaced, and the trap stays as well.
    let other = build_elf_with_data(&text, TEXT_VA, &symbols, b"no marker");
    let (_, out) = rewrite_bytes(&other, |_| {}).expect("rewrite");
    assert_ne!(
        word(&out, 0x04),
        LDR_X0_X1_8,
        "the block of the load is patched"
    );
    assert_eq!(word(&out, 0x08), BRK_1, "the trap was displaced");
}

/// A hook that does nothing, at `target`.
fn hook_at(dir: &std::path::Path, target: u64) -> std::path::PathBuf {
    common::write_hooks(
        dir,
        "hook",
        &format!(
            "[[hook]]\ntarget = \"{target:#x}\"\nmode = \"pre\"\nshellcode = {RET_SHELLCODE}\n"
        ),
    )
}

/// The patch of a hook is one word in AArch64 code: a hook on a word that only traps is
/// refused, and says why.
#[test]
fn a_hook_on_a_trap_is_refused() {
    for trap in [BRK_1, HLT_0, UDF_1] {
        let text = words(&[NOP, RET, trap, RET, NOP, RET]);
        let elf = build_elf(
            &text,
            TEXT_VA,
            &[
                Sym::func("start", TEXT_VA, 8),
                Sym::func("trapping", TEXT_VA + 8, 8),
                Sym::func("third", TEXT_VA + 16, 8),
                Sym::mapping("$x", TEXT_VA),
            ],
        );
        let dir = common::test_dir();
        let spec = hook_at(dir.path(), TEXT_VA + 8);
        let message = rewrite_error(&elf, |c| c.hooks = Some(spec));
        assert!(message.contains("only traps"), "{trap:#x}: {message}");

        // The same hook on the function behind it is applied.
        let spec = hook_at(dir.path(), TEXT_VA + 16);
        let (result, out) = rewrite_bytes(&elf, |c| c.hooks = Some(spec)).expect("a hook");
        assert_eq!(result.hooks_applied, 1);
        assert_eq!(word(&out, 0x08), trap);
    }
}

/// The same in a Mach-O file, whose hooks are resolved by other code.
#[test]
fn a_hook_on_a_trap_is_refused_in_a_mach_o_file() {
    let text = words(&[NOP, RET, BRK_1, RET, NOP, RET]);
    let builder = common::MachoBuilder::exe_arm64().text_bytes(&text);
    let t = builder.text_va();
    let built = builder.symbol("_main", t).build();
    let dir = common::test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let mut config = common::coverage_config(&input, &output);

    config.hooks = Some(hook_at(dir.path(), t + 8));
    let error = truant::rewrite(&config).expect_err("a hook on a brk");
    assert!(format!("{error:#}").contains("only traps"), "{error:#}");
    assert!(!output.exists());

    config.hooks = Some(hook_at(dir.path(), t + 16));
    let result = truant::rewrite(&config).expect("a hook on the function behind it");
    assert_eq!(result.hooks_applied, 1);
}
