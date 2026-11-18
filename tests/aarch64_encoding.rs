//! Condition-code and instruction-encoding slips in the AArch64 generators.
//!
//! * the loops that scan `/proc/self/environ` ended with `b.gt` after `cmp x22, x23`, so
//!   they looked at one byte beyond the data before stopping (the code and its comment said
//!   "GE");
//! * the decimal parser added its digit with `add x24, x24, w27, uxtb` where `uxtw` was
//!   meant;
//! * the branch-range check let a displacement of exactly +128 MiB through, which encodes
//!   as -128 MiB; hook trampolines had their own copies of the same off-by-one;
//! * `BC.cond` (a conditional branch with the consistency hint, ARMv8.8) was not
//!   recognised, so it was neither a block boundary nor relocated as a PC-relative
//!   instruction (the copy in the trampoline branched to the wrong place).
//!
//! Static-only: the generated code is decoded with capstone.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;
use truant::AArch64TrampolineGenerator;
use truant::disasm::BasicBlock;
use truant::hook_trampoline::{TargetAbi, generate_hook_trampoline};
use truant::hooks::{HookMode, HookSource, ResolvedHook};
use truant::traits::TrampolineGenerator;

const MIB: u64 = 1024 * 1024;

/// Init code for an executable and for a shared object, decoded.
fn init_codes() -> Vec<(&'static str, Vec<Insn>)> {
    let g = AArch64TrampolineGenerator::new();
    let exec = g
        .generate_init_code(0x50_0000, 0x4f_0000, 0x40_1000, false, None)
        .unwrap();
    let so = g
        .generate_so_init_code(0x50_0000, 0x4f_0000, None, 0x52_0000)
        .unwrap();
    vec![
        ("exec", decode(&exec.code, exec.va)),
        ("so", decode(&so.code, so.va)),
    ]
}

#[test]
fn environ_scan_judges_a_position_only_when_enough_data_follows() {
    for (name, insns) in init_codes() {
        // The bounds check of the scan loop: x9 = position + bytes needed, compared with
        // the end of the data. Behind the end there is stale buffer content, so the
        // position is judged only when it fits (`b.hi` leaves for the tail when it does
        // not); a `b.gt` here (the original slip: the code said GE, the encoding was GT)
        // or a `b.hs` would be off by one.
        let at = insns
            .iter()
            .position(|i| i.text() == "cmp x9, x23")
            .unwrap_or_else(|| panic!("{name}: no bounds check in the scan loop"));
        assert_eq!(
            insns[at + 1].mnemonic,
            "b.hi",
            "{name}: wrong branch after the bounds check (`{}`)",
            insns[at + 1].text()
        );
    }
}

#[test]
fn decimal_parser_adds_a_zero_extended_word() {
    for (name, insns) in init_codes() {
        let adds: Vec<_> = insns
            .iter()
            .filter(|i| i.mnemonic == "add" && i.ops.contains("w27"))
            .collect();
        assert!(!adds.is_empty(), "{name}: no digit accumulation found");
        for a in adds {
            assert!(
                a.ops.ends_with("uxtw"),
                "{name}: digit is added with `{}`, which is not a 32-bit zero extension",
                a.text()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Branch range
// ---------------------------------------------------------------------------

#[test]
fn branch_reaches_exactly_plus_minus_128_mib() {
    let g = AArch64TrampolineGenerator::new();
    let from = 0x2000_0000u64;
    let word = |to: u64| -> Result<u32, String> {
        g.encode_branch(from, to)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .map_err(|e| e.to_string())
    };
    // +128 MiB - 4 is the farthest forward target; +128 MiB would encode as -128 MiB.
    assert_eq!(word(from + 128 * MIB - 4), Ok(0x1400_0000 | 0x01FF_FFFF));
    assert!(word(from + 128 * MIB).unwrap_err().contains("out of range"));
    // -128 MiB is the farthest backward target.
    assert_eq!(word(from - 128 * MIB), Ok(0x1400_0000 | 0x0200_0000));
    assert!(word(from - 128 * MIB - 4).is_err());
    // Targets must be instruction aligned.
    assert!(word(from + 2).is_err());
    // An ordinary branch still encodes.
    assert_eq!(word(from + 0x100), Ok(0x1400_0040));
}

/// A hook on a NOP. The target is high in the address space so that a trampoline 128 MiB
/// below it still has a positive address.
fn nop_hook(mode: HookMode) -> ResolvedHook {
    ResolvedHook {
        target_va: 0x4000_1000,
        file_offset: 0x1000,
        displaced_bytes: NOP.to_le_bytes().to_vec(),
        displaced_len: 4,
        mode,
        source: HookSource::Shellcode(vec![0xC0, 0x03, 0x5F, 0xD6]),
        condition: None,
        toggle_index: 0,
        initial_enabled: true,
        return_slot_index: None,
    }
}

/// Generate a hook trampoline whose final `b` to the code after the hook sits `delta`
/// bytes from its target. The trampoline is placed relative to the target, and its length
/// does not depend on where it is, so the length found at one address holds at the next.
fn hook_with_return_branch(mode: HookMode, delta: i64) -> Result<usize, String> {
    let hook = nop_hook(mode);
    let gen_at = |va: u64| {
        generate_hook_trampoline(
            va,
            &hook,
            va + 0x2000,
            Some(va + 0x1000),
            TargetAbi::Aarch64,
            None,
        )
    };
    let len = gen_at(hook.target_va + 0x1_0000).unwrap().code.len() as u64;
    // The last instruction is the branch to `target_va + 4`.
    let return_va = hook.target_va + 4;
    let tramp_va = (return_va as i64 - delta - (len as i64 - 4)) as u64;
    gen_at(tramp_va)
        .map(|t| t.code.len())
        .map_err(|e| format!("{e:#}"))
}

#[test]
fn hook_trampoline_return_branch_range_is_exact() {
    for mode in [HookMode::Pre, HookMode::Post, HookMode::Replace] {
        let reach = (128 * MIB) as i64;
        // Within reach, forward and backward.
        hook_with_return_branch(mode, reach - 4).unwrap();
        hook_with_return_branch(mode, -reach).unwrap();
        // One instruction beyond the end of the range: an error, not a wrapped branch.
        let forward = hook_with_return_branch(mode, reach).unwrap_err();
        assert!(forward.contains("out of range"), "{mode:?}: {forward}");
        let backward = hook_with_return_branch(mode, -reach - 4).unwrap_err();
        assert!(backward.contains("out of range"), "{mode:?}: {backward}");
    }
}

#[test]
fn hook_on_a_conditional_branch_too_far_to_relocate_is_an_error() {
    // `tbz x1, #3, +0x10` reaches +-32 KiB; the trampoline is far away, so the displaced
    // copy cannot reach the branch's target. Hook generation must fail, not emit a branch
    // to the wrong address.
    let tbz = 0x3600_0000u32 | (3 << 19) | (4 << 5) | 1;
    let mut hook = nop_hook(HookMode::Pre);
    hook.displaced_bytes = tbz.to_le_bytes().to_vec();
    let err = generate_hook_trampoline(
        0x80_0000,
        &hook,
        0x80_2000,
        Some(0x80_1000),
        TargetAbi::Aarch64,
        None,
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("out of range"), "{err:#}");
}

// ---------------------------------------------------------------------------
// BC.cond
// ---------------------------------------------------------------------------

/// `bc.<cond> <target>` (or `b.<cond>` when `consistent` is false) located at `at`.
fn bcond(at: u64, target: u64, cond: u32, consistent: bool) -> u32 {
    let imm19 = (((target as i64 - at as i64) / 4) as u32) & 0x7_FFFF;
    0x5400_0000 | (imm19 << 5) | (u32::from(consistent) << 4) | cond
}

fn block_at(va: u64, raw: u32) -> BasicBlock {
    BasicBlock {
        va,
        file_offset: va - BASE_VA,
        displaced_len: 4,
        displaced_bytes: raw.to_le_bytes().to_vec(),
        block_id: 7,
    }
}

fn displaced(raw: u32, tramp_va: u64) -> Vec<Insn> {
    let g = AArch64TrampolineGenerator::new();
    let t = g
        .generate_trampoline(tramp_va, tramp_va + 0x1000, &block_at(TEXT_VA, raw))
        .unwrap();
    let insns = decode(&t.code, tramp_va);
    let restore = insns
        .iter()
        .rposition(|i| i.mnemonic == "ldp" && i.ops.starts_with("x9, x10, [sp]"))
        .unwrap();
    insns[restore + 1..].to_vec()
}

#[test]
fn bc_cond_keeps_its_hint_and_its_target_when_relocated() {
    let target = TEXT_VA + 0x20;
    // The trampoline is within reach of the target: the branch is relocated in place.
    let raw = bcond(TEXT_VA, target, 0 /* eq */, true);
    let tail = displaced(raw, TEXT_VA + 0x4000);
    assert_eq!(tail[0].mnemonic, "bc.eq", "{tail:#?}");
    assert_eq!(branch_target(&tail[0]), Some(target), "{tail:#?}");
    // A plain B.cond is still a plain B.cond.
    let raw = bcond(TEXT_VA, target, 1 /* ne */, false);
    let tail = displaced(raw, TEXT_VA + 0x4000);
    assert_eq!(tail[0].mnemonic, "b.ne", "{tail:#?}");
    assert_eq!(branch_target(&tail[0]), Some(target), "{tail:#?}");
}

#[test]
fn bc_cond_too_far_from_the_trampoline_uses_an_island() {
    // 4 MiB away is beyond the +-1 MiB of a conditional branch: the displaced branch is
    // pointed at an island (`b target`) after the branch back.
    let target = TEXT_VA + 0x20;
    let raw = bcond(TEXT_VA, target, 0xC /* gt */, true);
    let tail = displaced(raw, TEXT_VA + 4 * MIB);
    assert_eq!(tail[0].mnemonic, "bc.gt", "{tail:#?}");
    assert_eq!(
        branch_target(&tail[0]),
        Some(tail[2].addr),
        "the branch goes to the island: {tail:#?}"
    );
    assert_eq!(tail[1].mnemonic, "b");
    assert_eq!(branch_target(&tail[1]), Some(TEXT_VA + 4));
    assert_eq!(tail[2].mnemonic, "b");
    assert_eq!(branch_target(&tail[2]), Some(target));
}

#[test]
fn bc_cond_is_a_block_boundary_and_a_branch_target() {
    //   0x401000  nop                 (function symbol)
    //   0x401004  bc.eq 0x401010
    //   0x401008  nop                 block: follows a branch
    //   0x40100c  nop
    //   0x401010  ret                 block: branch target
    let text = words(&[
        NOP,
        bcond(TEXT_VA + 4, TEXT_VA + 0x10, 0, true),
        NOP,
        NOP,
        RET,
    ]);
    let elf = build_elf(&text, TEXT_VA, &[Sym::func("f", TEXT_VA, 0x14)]);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    let patched = |va: u64| decode(&read_va(&out, va, 4), va)[0].mnemonic == "b";
    assert!(patched(TEXT_VA), "the function start");
    assert!(patched(TEXT_VA + 8), "the instruction after the BC.cond");
    assert!(patched(TEXT_VA + 0x10), "the target of the BC.cond");
    // The BC.cond itself is in the middle of the first block and stays as it was.
    assert_eq!(
        &out[TEXT_OFF + 4..TEXT_OFF + 8],
        &elf[TEXT_OFF + 4..TEXT_OFF + 8]
    );
}
