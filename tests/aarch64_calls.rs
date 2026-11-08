//! A call that is displaced into a trampoline must still return into the original code.
//!
//! Relocating `bl f` or `blr x8` to the trampoline as it stood made the callee return into
//! the trampoline (x30 = the instruction after the relocated call), so for the whole life of
//! the call the return address pointed at code that no unwind table describes. C++
//! exceptions and Rust panics cannot unwind through such a frame and the process aborts.
//!
//! The call is instead turned into `x30 = <original return address>; branch to the callee`
//! (`b target` for `bl`, `br x16` for `blr`, where x16 holds the target so that BTI-guarded
//! callees that start with `bti c` accept the jump). Static-only: the generated code is
//! decoded with capstone and followed symbolically.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;
use truant::AArch64TrampolineGenerator;
use truant::disasm::BasicBlock;
use truant::hooks::{HookMode, HookSource, ResolvedHook};
use truant::traits::TrampolineGenerator;

const BLOCK_VA: u64 = 0x40_1000;
const CALLEE: u64 = 0x40_2000;

/// `bl <target>` located at `at`.
fn bl(at: u64, target: u64) -> u32 {
    let imm26 = ((target as i64 - at as i64) / 4) as u32 & 0x03FF_FFFF;
    0x9400_0000 | imm26
}

/// `blr xN`.
fn blr(n: u32) -> u32 {
    0xD63F_0000 | (n << 5)
}

fn block(raw: u32) -> BasicBlock {
    BasicBlock {
        va: BLOCK_VA,
        file_offset: BLOCK_VA - BASE_VA,
        displaced_len: 4,
        displaced_bytes: raw.to_le_bytes().to_vec(),
        block_id: 0x1234,
    }
}

/// Generate the coverage trampoline for a block that starts with `raw` and return the
/// instructions after its register restore, which are the displaced instruction and what
/// follows it.
fn coverage_tail(raw: u32, tramp_va: u64) -> Result<Vec<Insn>, String> {
    let gen_ = AArch64TrampolineGenerator::new();
    let t = gen_
        .generate_trampoline(tramp_va, tramp_va + 0x1000, &block(raw))
        .map_err(|e| format!("{e:#}"))?;
    let insns = decode(&t.code, tramp_va);
    let restore = insns
        .iter()
        .rposition(|i| i.mnemonic == "ldp" && i.ops.starts_with("x9, x10, [sp]"))
        .expect("register restore");
    Ok(insns[restore + 1..].to_vec())
}

/// Trampoline distances: near enough for `adr` (+-1 MiB) and too far for it.
const NEAR: u64 = BLOCK_VA + 0x1_0000;
const FAR: u64 = BLOCK_VA + 0x80_0000;

#[test]
fn bl_returns_to_the_original_code() {
    for tramp_va in [NEAR, FAR] {
        let tail = coverage_tail(bl(BLOCK_VA, CALLEE), tramp_va).unwrap();
        let t = trace(&tail);
        assert_eq!(t.links, 0, "no `bl` may remain: {tail:#?}");
        assert_eq!(
            t.x30,
            Val::Const(BLOCK_VA + 4),
            "x30 must be the address after the original call (tramp at {tramp_va:#x}): {tail:#?}"
        );
        assert_eq!(t.end, End::Direct(CALLEE), "{tail:#?}");
    }
}

#[test]
fn blr_returns_to_the_original_code() {
    for tramp_va in [NEAR, FAR] {
        let tail = coverage_tail(blr(8), tramp_va).unwrap();
        let t = trace(&tail);
        assert_eq!(t.links, 0, "no `blr` may remain: {tail:#?}");
        assert_eq!(t.x30, Val::Const(BLOCK_VA + 4), "{tail:#?}");
        // The target is x8's value from before the sequence, reached through x16.
        assert_eq!(t.end, End::Indirect(Val::Reg(8)), "{tail:#?}");
        assert!(
            tail.iter().any(|i| i.text() == "br x16"),
            "the jump goes through x16 so that `bti c` accepts it: {tail:#?}"
        );
    }
}

#[test]
fn blr_x30_keeps_the_target_before_x30_is_overwritten() {
    for tramp_va in [NEAR, FAR] {
        let tail = coverage_tail(blr(30), tramp_va).unwrap();
        let t = trace(&tail);
        assert_eq!(t.links, 0, "{tail:#?}");
        assert_eq!(t.x30, Val::Const(BLOCK_VA + 4), "{tail:#?}");
        // The target is the value x30 held on entry, moved aside before x30 changed.
        assert_eq!(t.end, End::Indirect(Val::Reg(30)), "{tail:#?}");
        let mov = tail.iter().position(|i| i.text() == "mov x16, x30");
        let set = tail.iter().position(|i| {
            (i.mnemonic == "adr" || i.mnemonic == "adrp") && i.ops.starts_with("x30,")
        });
        assert!(
            mov.is_some() && set.is_some() && mov < set,
            "x30 must be saved to x16 before it is overwritten: {tail:#?}"
        );
    }
}

#[test]
fn blr_x16_and_x17_need_no_copy() {
    for n in [16, 17] {
        let tail = coverage_tail(blr(n), NEAR).unwrap();
        let t = trace(&tail);
        assert_eq!(t.x30, Val::Const(BLOCK_VA + 4), "{tail:#?}");
        assert_eq!(t.end, End::Indirect(Val::Reg(n)), "{tail:#?}");
        assert!(
            tail.iter().all(|i| i.mnemonic != "mov"),
            "no register copy is needed for x{n}: {tail:#?}"
        );
    }
}

#[test]
fn pointer_authenticating_calls_are_not_relocated() {
    // BLRAAZ x8, BLRABZ x8, BLRAA x8, x9, BLRAB x8, x9: the call cannot be reproduced with
    // the registers the trampoline has, so the block is left alone (the generator reports
    // an error and the patcher skips the block).
    for raw in [0xD63F_091Fu32, 0xD63F_0D1F, 0xD73F_0909, 0xD73F_0D09] {
        let err = coverage_tail(raw, NEAR).unwrap_err();
        assert!(err.contains("pointer-authenticating"), "{raw:#010x}: {err}");
    }
}

#[test]
fn bl_out_of_branch_range_is_an_error() {
    // The callee is more than 128 MiB from the trampoline: neither a relocated `bl` nor
    // `b target` reaches it. This is an error, not a wrapped offset.
    let err = coverage_tail(bl(BLOCK_VA, CALLEE), BLOCK_VA + 0x1000_0000).unwrap_err();
    assert!(err.contains("out of range"), "{err}");
}

#[test]
fn ordinary_instructions_are_unchanged() {
    // `mov x0, x1` is copied; the trampoline ends with the branch back.
    let tail = coverage_tail(0xAA01_03E0, NEAR).unwrap();
    assert_eq!(tail[0].word, 0xAA01_03E0, "{tail:#?}");
    assert_eq!(tail[1].mnemonic, "b");
    assert_eq!(branch_target(&tail[1]), Some(BLOCK_VA + 4));
}

// ---------------------------------------------------------------------------
// Hooks: the displaced instruction of a pre hook runs after the handler, and a call there
// gets the same treatment. A post hook has to get control back after the call.
// ---------------------------------------------------------------------------

fn hook(mode: HookMode, raw: u32) -> ResolvedHook {
    ResolvedHook {
        target_va: BLOCK_VA,
        file_offset: BLOCK_VA - BASE_VA,
        displaced_bytes: raw.to_le_bytes().to_vec(),
        displaced_len: 4,
        mode,
        source: HookSource::Shellcode(vec![0xC0, 0x03, 0x5F, 0xD6]),
        condition: None,
        toggle_index: 0,
        initial_enabled: true,
        return_slot_index: None,
    }
}

fn hook_insns(mode: HookMode, raw: u32, tramp_va: u64) -> Vec<Insn> {
    let t = truant::hook_trampoline::generate_hook_trampoline(
        tramp_va,
        &hook(mode, raw),
        tramp_va + 0x4000,
        Some(tramp_va + 0x3000),
        truant::hook_trampoline::TargetAbi::Aarch64,
        None,
    )
    .expect("hook trampoline");
    decode(&t.code, tramp_va)
}

/// The instructions after the last stack adjustment that frees the register context.
fn after_context(insns: &[Insn]) -> Vec<Insn> {
    let end = insns
        .iter()
        .rposition(|i| i.text() == "add sp, sp, #0x110")
        .expect("context freed");
    insns[end + 1..].to_vec()
}

#[test]
fn pre_hook_on_a_call_returns_to_the_original_code() {
    for raw in [bl(BLOCK_VA, CALLEE), blr(8), blr(30)] {
        let insns = hook_insns(HookMode::Pre, raw, NEAR);
        let tail = after_context(&insns);
        let t = trace(&tail);
        assert_eq!(t.links, 0, "{raw:#010x}: {tail:#?}");
        assert_eq!(t.x30, Val::Const(BLOCK_VA + 4), "{raw:#010x}: {tail:#?}");
        assert!(matches!(t.end, End::Direct(CALLEE) | End::Indirect(_)));
    }
}

#[test]
fn post_hook_on_a_call_keeps_the_call_so_the_handler_runs_after_it() {
    let insns = hook_insns(HookMode::Post, bl(BLOCK_VA, CALLEE), NEAR);
    assert_eq!(
        insns[0].mnemonic, "bl",
        "a post hook runs after the call returns"
    );
}

// ---------------------------------------------------------------------------
// The whole pipeline: blocks that start with a call, in a rewritten file.
// ---------------------------------------------------------------------------

/// Follow the patched site at `block_va` to its trampoline in the rewritten file and
/// return the instructions after the trampoline's register restore.
fn rewritten_tail(out: &[u8], block_va: u64) -> Vec<Insn> {
    let site = decode(&read_va(out, block_va, 4), block_va);
    assert_eq!(
        site[0].mnemonic, "b",
        "block at {block_va:#x} was not patched"
    );
    let tramp_va = branch_target(&site[0]).unwrap();
    let insns = decode(&read_va(out, tramp_va, 0x80), tramp_va);
    let restore = insns
        .iter()
        .position(|i| i.mnemonic == "ldp" && i.ops.starts_with("x9, x10, [sp]"))
        .expect("register restore");
    insns[restore + 1..].to_vec()
}

#[test]
fn blocks_starting_with_calls_return_into_the_original_code() {
    let text = words(&[
        0xA9BF_7BFD,                     // 0x401000 stp x29, x30, [sp, #-16]!
        bl(TEXT_VA + 4, TEXT_VA + 0x20), // 0x401004 bl callee
        bl(TEXT_VA + 8, TEXT_VA + 0x20), // 0x401008 bl callee      (block start)
        blr(8),                          // 0x40100c blr x8         (block start)
        blr(30),                         // 0x401010 blr x30        (block start)
        0xA8C1_7BFD,                     // 0x401014 ldp x29, x30, [sp], #16
        RET,                             // 0x401018
        NOP,                             // 0x40101c
        RET,                             // 0x401020 callee
    ]);
    let elf = build_elf(
        &text,
        TEXT_VA,
        &[
            Sym::func("start", TEXT_VA, 0x20),
            Sym::func("callee", TEXT_VA + 0x20, 4),
        ],
    );
    let (result, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert!(
        result.blocks_instrumented >= 4,
        "{}",
        result.blocks_instrumented
    );

    let bl_tail = rewritten_tail(&out, TEXT_VA + 8);
    let t = trace(&bl_tail);
    assert_eq!(
        (t.links, t.x30),
        (0, Val::Const(TEXT_VA + 0xc)),
        "{bl_tail:#?}"
    );
    assert_eq!(t.end, End::Direct(TEXT_VA + 0x20));

    let blr_tail = rewritten_tail(&out, TEXT_VA + 0xc);
    let t = trace(&blr_tail);
    assert_eq!(
        (t.links, t.x30),
        (0, Val::Const(TEXT_VA + 0x10)),
        "{blr_tail:#?}"
    );
    assert_eq!(t.end, End::Indirect(Val::Reg(8)));

    let blr30_tail = rewritten_tail(&out, TEXT_VA + 0x10);
    let t = trace(&blr30_tail);
    assert_eq!(
        (t.links, t.x30),
        (0, Val::Const(TEXT_VA + 0x14)),
        "{blr30_tail:#?}"
    );
    assert_eq!(t.end, End::Indirect(Val::Reg(30)));
}
