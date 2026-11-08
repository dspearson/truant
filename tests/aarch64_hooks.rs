//! The AArch64 halves of three hook fixes:
//!
//! * `bit_set` means ALL bits of the mask are set, `(reg & mask) == mask` (it ran the hook
//!   when ANY of them was; `bit_clear`, `(reg & mask) == 0`, was right);
//! * several `replace` hooks on one target are an error (the chain called every handler in
//!   turn and returned to the caller, so no handler's result was the function's result);
//! * a return hook's context holds the stack pointer the function returned with (it was 64
//!   bytes too low: the 64 bytes that save d0-d7 sit between).
//!
//! The trampolines run in the AArch64 interpreter of `aarch64_common::emu`, with a handler
//! that records what it was passed.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::*;
use aarch64_common::*;
use truant::hook_trampoline::{
    ReturnHookContext, TargetAbi, generate_chained_hook_trampoline, generate_hook_trampoline,
    generate_return_hook_trampolines,
};
use truant::hooks::{CondOp, HookCondition, HookMode, HookSource, ResolvedHook};

const TARGET_VA: u64 = 0x40_1000;
const TRAMP_VA: u64 = 0x42_0000;
const HANDLER_VA: u64 = 0x43_0000;
const RET_TRAMP_VA: u64 = 0x44_0000;
const EXIT_VA: u64 = 0x45_0000;
const SLOT_VA: u64 = 0x4f_0100;
/// Scratch memory: [+0] number of handler calls, [+8] ctx->sp, [+16] ctx->x5.
const DATA: u64 = 0x60_0000;

/// The handler: count the call, record `ctx->sp` and `ctx->x5`, return. Assembled with llvm-mc.
const HANDLER: &[u32] = &[
    0xD2A0_0C09, // mov x9, #0x600000
    0xF940_012A, // ldr x10, [x9]
    0x9100_054A, // add x10, x10, #1
    0xF900_012A, // str x10, [x9]
    0xF940_7C0B, // ldr x11, [x0, #0xf8]
    0xF900_052B, // str x11, [x9, #8]
    0xF940_140B, // ldr x11, [x0, #0x28]
    0xF900_092B, // str x11, [x9, #0x10]
    0xD65F_03C0, // ret
];

/// exit_group(0)
const EXIT: &[u32] = &[0xD280_0000, 0xD280_0BC8, 0xD400_0001];

fn hook(mode: HookMode, condition: Option<HookCondition>) -> ResolvedHook {
    ResolvedHook {
        target_va: TARGET_VA,
        file_offset: 0x1000,
        displaced_bytes: NOP.to_le_bytes().to_vec(),
        displaced_len: 4,
        mode,
        source: HookSource::Shellcode(Vec::new()),
        condition,
        toggle_index: 0,
        initial_enabled: true,
        return_slot_index: None,
    }
}

fn base_memory() -> Mem {
    let mut mem = Mem::default();
    mem.map(HANDLER_VA, words(HANDLER));
    mem.map_zeroed(DATA, 0x1000);
    mem.map_zeroed(SLOT_VA & !0xFFF, 0x1000);
    mem
}

fn read(w: &World, va: u64) -> u64 {
    w.procs[0].m.mem.read_u64(va).unwrap()
}

// ---------------------------------------------------------------------------
// bit_set / bit_clear
// ---------------------------------------------------------------------------

/// Run a pre hook with `condition` on x5 = `value`; true if the handler ran.
fn runs(op: CondOp, mask: u64, value: u64) -> bool {
    let h = hook(
        HookMode::Pre,
        Some(HookCondition {
            register: "x5".to_string(),
            op,
            value: mask,
        }),
    );
    let tramp = generate_hook_trampoline(
        TRAMP_VA,
        &h,
        0x4f_0000,
        Some(HANDLER_VA),
        TargetAbi::Aarch64,
        None,
    )
    .expect("trampoline");
    let mut mem = base_memory();
    mem.map(TRAMP_VA, tramp.code);
    // The hooked instruction (a nop, displaced into the trampoline) and the code behind it.
    let mut after = vec![NOP];
    after.extend_from_slice(EXIT);
    mem.map(TARGET_VA, words(&after));
    let mut w = World::new(mem, TRAMP_VA, 0);
    w.procs[0].m.cpu.x[5] = value;
    assert_eq!(
        w.run(),
        Outcome::Exited(0),
        "op {op:?} mask {mask:#x} value {value:#x}"
    );
    let calls = read(&w, DATA);
    assert!(calls <= 1);
    if calls == 1 {
        assert_eq!(read(&w, DATA + 16), value, "the handler sees the register");
    }
    calls == 1
}

const MASKS: &[u64] = &[
    0,
    1,
    0x6,
    0xFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x1_0000_0000,
    0xF0F0_0000_0000_0000,
    u64::MAX,
];

/// Values worth trying against `mask`: none, all, each bit missing, extra bits, the rest.
fn values_for(mask: u64) -> Vec<u64> {
    let mut v = vec![0, mask, !mask, mask | 0x100, u64::MAX, 2, 7];
    for bit in 0..64 {
        if mask >> bit & 1 == 1 {
            v.push(mask & !(1 << bit)); // every bit but one
            v.push(1 << bit); // just that bit
        }
    }
    v
}

#[test]
fn bit_set_runs_the_hook_only_when_all_bits_are_set() {
    for &mask in MASKS {
        for value in values_for(mask) {
            assert_eq!(
                runs(CondOp::BitSet, mask, value),
                value & mask == mask,
                "bit_set mask {mask:#x} value {value:#x}"
            );
        }
    }
}

#[test]
fn bit_clear_runs_the_hook_only_when_all_bits_are_clear() {
    for &mask in MASKS {
        for value in values_for(mask) {
            assert_eq!(
                runs(CondOp::BitClear, mask, value),
                value & mask == 0,
                "bit_clear mask {mask:#x} value {value:#x}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Several replace hooks on one target
// ---------------------------------------------------------------------------

#[test]
fn several_replace_hooks_on_one_target_are_an_error() {
    let a = hook(HookMode::Replace, None);
    let b = hook(HookMode::Replace, None);
    let err = generate_chained_hook_trampoline(
        TRAMP_VA,
        &[&a, &b],
        0x4f_0000,
        &[Some(HANDLER_VA), Some(HANDLER_VA)],
        TargetAbi::Aarch64,
        &[None, None],
    )
    .expect_err("two replace hooks cannot both replace the function");
    let message = format!("{err:#}");
    assert!(
        message.contains("replace") && message.contains("0x401000"),
        "unhelpful error: {message}"
    );
}

#[test]
fn chains_of_pre_hooks_and_of_post_hooks_still_work() {
    for mode in [HookMode::Pre, HookMode::Post] {
        let a = hook(mode, None);
        let b = hook(mode, None);
        generate_chained_hook_trampoline(
            TRAMP_VA,
            &[&a, &b],
            0x4f_0000,
            &[Some(HANDLER_VA), Some(HANDLER_VA)],
            TargetAbi::Aarch64,
            &[None, None],
        )
        .unwrap_or_else(|e| panic!("{mode:?}: {e:#}"));
    }
    // One replace hook is fine, too.
    let a = hook(HookMode::Replace, None);
    generate_chained_hook_trampoline(
        TRAMP_VA,
        &[&a],
        0x4f_0000,
        &[Some(HANDLER_VA)],
        TargetAbi::Aarch64,
        &[None],
    )
    .unwrap();
}

// ---------------------------------------------------------------------------
// Return hook: the stack pointer in the context
// ---------------------------------------------------------------------------

#[test]
fn return_hook_context_holds_the_stack_pointer_the_function_returned_with() {
    let mut h = hook(HookMode::Return, None);
    h.return_slot_index = Some(0);
    let rctx = ReturnHookContext {
        entry_va: TRAMP_VA,
        ret_tramp_va: RET_TRAMP_VA,
        hook_data_va: 0x4f_0000,
        shellcode_va: Some(HANDLER_VA),
        toggle_va: None,
        return_slot_va: SLOT_VA,
    };
    let (entry, ret) = generate_return_hook_trampolines(&rctx, &h, TargetAbi::Aarch64).unwrap();
    let mut mem = base_memory();
    mem.map(entry.va, entry.code);
    mem.map(ret.va, ret.code);
    // The hooked function: its first instruction is displaced into the entry trampoline,
    // the rest is a `ret`.
    mem.map(TARGET_VA, words(&[NOP, RET]));
    mem.map(EXIT_VA, words(EXIT));
    // Call the function the way its caller would: x30 = the instruction after the call.
    let mut w = World::new(mem, TRAMP_VA, 0);
    w.procs[0].m.cpu.x[30] = EXIT_VA;
    let sp_at_call = w.procs[0].m.cpu.sp;
    assert_eq!(w.run(), Outcome::Exited(0));
    assert_eq!(read(&w, DATA), 1, "the handler ran once");
    assert_eq!(
        read(&w, DATA + 8),
        sp_at_call,
        "ctx->sp is the stack pointer the function returned with"
    );
}
