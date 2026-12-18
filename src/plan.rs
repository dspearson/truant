//! Reconciliation of everything that overwrites original code.
//!
//! Coverage blocks, hooks and the persistent-mode entry each replace the first bytes of
//! some code with a jump. Each was worked out on its own, so nothing stopped two of them
//! from covering the same bytes, a hook from cutting through an address that other code
//! branches to, or a hook from starting in the middle of an instruction. The result was
//! a rewritten program that crashed or silently miscomputed while the rewrite itself
//! reported success.
//!
//! [`reconcile`] looks at all the patch windows together, before any trampoline is
//! generated:
//!
//! * A conflict the user caused (two hooks a few bytes apart, a hook at a loop head) is an
//!   error that says what to change.
//! * A coverage block that collides with a hook or the persistent entry is dropped: the
//!   explicit request wins and coverage is only a best-effort extra.

use std::collections::HashSet;

use anyhow::{Result, bail};

use crate::disasm::{BasicBlock, CodeFacts};
use crate::hooks::{HookMode, ResolvedHook};

/// The code overwritten by the persistent-mode entry.
#[derive(Debug, Clone, Copy)]
pub struct PersistentWindow {
    pub va: u64,
    pub len: usize,
}

/// Outcome of [`reconcile`].
#[derive(Debug)]
pub struct Reconciled {
    /// The coverage blocks that remain.
    pub blocks: Vec<BasicBlock>,
    /// How many coverage blocks were dropped because a hook or the persistent entry
    /// overlaps them.
    pub dropped_blocks: usize,
}

#[derive(Debug, Clone)]
struct Window {
    va: u64,
    len: usize,
    what: String,
}

impl Window {
    fn end(&self) -> u64 {
        self.va.saturating_add(self.len as u64)
    }

    fn describe(&self) -> String {
        format!("{} (0x{:x}..0x{:x})", self.what, self.va, self.end())
    }
}

/// Check every patch window against the others and against the code, and drop the
/// coverage blocks that collide with an explicit request.
///
/// `facts` comes from the block builder when it has them; without facts only the
/// overlap checks run.
pub fn reconcile(
    blocks: Vec<BasicBlock>,
    hooks: &[ResolvedHook],
    persistent: Option<PersistentWindow>,
    facts: Option<&CodeFacts>,
) -> Result<Reconciled> {
    let mut windows: Vec<Window> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();

    for hook in hooks {
        if hook.displaced_len == 0 {
            bail!(
                "hook at 0x{:x} has an empty patch window; the target is not usable",
                hook.target_va
            );
        }
        // Hooks that share a target are chained into one trampoline and one patch.
        if seen.insert(hook.target_va) {
            windows.push(Window {
                va: hook.target_va,
                len: hook.displaced_len,
                what: format!("hook at 0x{:x}", hook.target_va),
            });
        }
    }

    if let Some(p) = persistent {
        if !seen.insert(p.va) {
            bail!(
                "the persistent-mode address 0x{:x} is also a hook target; \
                 both would patch the same bytes",
                p.va
            );
        }
        windows.push(Window {
            va: p.va,
            len: p.len,
            what: format!("persistent-mode entry at 0x{:x}", p.va),
        });
    }

    if let Some(facts) = facts {
        for w in &windows {
            check_against_code(w, facts)?;
        }
    }

    windows.sort_by_key(|w| w.va);
    for pair in windows.windows(2) {
        if pair[1].va < pair[0].end() {
            bail!(
                "{} and {} patch overlapping bytes; targets must be at least {} bytes apart \
                 (or choose different addresses)",
                pair[0].describe(),
                pair[1].describe(),
                pair[0].len
            );
        }
    }

    let before = blocks.len();
    let blocks: Vec<BasicBlock> = if windows.is_empty() {
        blocks
    } else {
        blocks
            .into_iter()
            .filter(|b| !overlaps_any(b.va, b.displaced_len, &windows))
            .collect()
    };
    let dropped_blocks = before - blocks.len();
    if dropped_blocks > 0 {
        tracing::info!(
            "dropped {dropped_blocks} coverage block(s) that overlap a hook or the persistent entry"
        );
    }

    Ok(Reconciled {
        blocks,
        dropped_blocks,
    })
}

/// True if `[va, va+len)` overlaps any window. `windows` is sorted by address and has no
/// overlaps among its own members.
fn overlaps_any(va: u64, len: usize, windows: &[Window]) -> bool {
    let end = va.saturating_add(len as u64);
    // The first window that starts at or after `end` cannot overlap; look at the one before.
    let idx = windows.partition_point(|w| w.va < end);
    idx > 0 && windows[idx - 1].end() > va
}

fn check_against_code(w: &Window, facts: &CodeFacts) -> Result<()> {
    // Addresses outside the swept text (a PLT stub, say) are not covered by the facts.
    if !facts.in_text(w.va) {
        return Ok(());
    }
    if !facts.is_instruction_start(w.va) {
        bail!(
            "{} is not at the start of an instruction, so the patch would cut one in half; \
             use the address of an instruction boundary",
            w.what
        );
    }
    if let Some(&entry) = facts.entries.range(w.va + 1..w.end()).next() {
        bail!(
            "{} overwrites 0x{:x}, which other code branches to or which starts another \
             function; patching it would break that entry point. Choose a target at least {} bytes \
             before it, or a different address",
            w.describe(),
            entry,
            w.len
        );
    }
    if let Some(&(from, to)) = facts
        .restartable
        .iter()
        .find(|&&(from, to)| w.va < to && from < w.end())
    {
        bail!(
            "{} reaches into a restartable sequence (rseq) or what belongs to one \
             (0x{from:x}..0x{to:x}). The kernel knows such a sequence by its addresses and \
             does not let it finish when it interrupts the thread inside it; the part of it \
             that would run in a trampoline is not inside it for the kernel. Choose a \
             target outside the sequence",
            w.describe()
        );
    }
    if let Some(&(from, to)) = facts
        .cancellable
        .iter()
        .find(|&&(from, to)| w.va < to && from < w.end())
    {
        bail!(
            "{} reaches into the cancellable system call of the C library \
             (0x{from:x}..0x{to:x}). The handler of the cancellation signal asks whether a \
             thread is in that routine, and the part of it that would run in a trampoline \
             is not: a thread that is cancelled there goes to sleep in its system call. \
             Choose the function that calls the routine instead",
            w.describe()
        );
    }
    if let Some(&(from, _)) = facts
        .relocated
        .iter()
        .find(|&&(from, to)| w.va < to && from < w.end())
    {
        bail!(
            "{} overwrites 0x{from:x}, where the loader puts an address into the code when \
             the file is loaded (a text relocation): the address would be written over the \
             patch. Choose a target whose first instructions hold no address, or link the \
             file as position-independent code",
            w.describe()
        );
    }
    if let Some(&(from, to)) = facts
        .replicated
        .iter()
        .find(|&&(from, to)| w.va < to && from < w.end())
    {
        bail!(
            "{} reaches into code that the program maps again or copies to other addresses \
             when it runs (0x{from:x}..0x{to:x}): a table of trampolines, as libffi has one \
             for its closures, a template of the .NET runtime, or the builtins of V8. A \
             patch in it would lead somewhere else from the copy. Choose the function that \
             this code goes to instead",
            w.describe()
        );
    }
    if let Some(&(from, to)) = facts
        .fenced
        .iter()
        .find(|&&(from, to)| w.va < to && from < w.end())
    {
        bail!(
            "{} reaches into code that the program has fenced in with pages of invalid \
             instructions (0x{from:x}..0x{to:x}): what a tool of Valgrind keeps for the \
             program under it. That program runs the code where it lies and is stopped when \
             it follows a patch out of it. Choose a function of the tool itself instead",
            w.describe()
        );
    }
    if let Some(&(from, to)) = facts
        .read_as_data
        .iter()
        .find(|&&(from, to)| w.va < to && from < w.end())
    {
        bail!(
            "{} overwrites 0x{from:x}..0x{to:x}, which the code itself reads as data (a \
             constant that lies in the code): the read would get the bytes of the patch. \
             Choose a target whose first instructions hold no such constant",
            w.describe()
        );
    }
    // An instruction that only traps, and that runs when the first one of the window
    // does: the first one itself, or one that the instructions of the window run on into.
    if let Some(trap) = facts
        .traps
        .iter()
        .find(|trap| trap.run_into_from <= w.va && w.va < trap.end && trap.start < w.end())
    {
        bail!(
            "{} takes in the instruction at 0x{:x}, which only traps (`ud2`, `int3`, `hlt` \
             or one of their kind). What handles a trap is told the address at which it \
             happened, and may look that address up or read what stands behind it: carried \
             into a trampoline, the instruction would trap at another address. Choose a \
             target with five bytes of other instructions at its start, or the function \
             that calls this one",
            w.describe(),
            trap.start.max(w.va)
        );
    }
    if let Some(probe) = facts.probes.range(w.va + 1..w.end()).next() {
        tracing::warn!(
            "{} overwrites the tracing probe (SDT) at 0x{probe:x}. Do not trace that probe \
             in the rewritten file: the breakpoint of the tracer would be written into the \
             patch",
            w.describe()
        );
    }
    if facts.is_tainted(w.va) {
        tracing::warn!(
            "{} is inside a function with an indirect jump whose targets could not be \
             determined; if that jump can land inside the patched bytes the program will fail",
            w.what
        );
    }
    Ok(())
}

/// Refuse the return hooks on AArch64 code that are certain to go wrong.
///
/// A return hook replaces the function's return address and has to remember the real one.
/// The x86 trampolines keep a pool of slots for that, one per activation of the function.
/// The AArch64 trampolines keep ONE per hook: when the function is entered again before it
/// has returned, the second activation overwrites what the first one saved and the first
/// return goes astray. (A clang-built recursive function with a return hook ended in a jump
/// to a garbage address at every optimisation level.)
///
/// What can be seen in the code is refused here: a function that calls, or branches to, its
/// own first instruction. Recursion through another function and two threads inside the
/// function at the same time cannot be seen; the README says so.
///
/// `text` is the code that starts at `text_va`. `function_starts` are the known function
/// entry points: the hooked function ends where the next one starts, and without a later
/// start there is nothing to go by and the hook is let through.
pub fn check_aarch64_return_hooks(
    hooks: &[ResolvedHook],
    text: &[u8],
    text_va: u64,
    function_starts: &[u64],
) -> Result<()> {
    let text_end = text_va.saturating_add(text.len() as u64);
    for hook in hooks.iter().filter(|h| h.mode == HookMode::Return) {
        let start = hook.target_va;
        if start < text_va || start >= text_end {
            continue;
        }
        let Some(next) = function_starts.iter().copied().filter(|&f| f > start).min() else {
            continue;
        };
        let end = next.min(text_end);
        let mut pc = start;
        while pc + 4 <= end {
            let at = (pc - text_va) as usize;
            let word = u32::from_le_bytes([text[at], text[at + 1], text[at + 2], text[at + 3]]);
            if aarch64_direct_branch_target(word, pc) == Some(start) {
                bail!(
                    "a return hook on 0x{start:x} cannot be used: the function calls itself or \
                     branches back to its first instruction (at 0x{pc:x}). On AArch64 a return \
                     hook remembers one return address per hook, so the function must have \
                     returned before it is entered again. Use a `pre` or `post` hook, or put the \
                     return hook on a function that calls this one"
                );
            }
            pc += 4;
        }
    }
    if hooks.iter().any(|h| h.mode == HookMode::Return) {
        tracing::warn!("{AARCH64_RETURN_HOOK_WARNING}");
    }
    Ok(())
}

/// What a rewrite with a return hook on AArch64 code says, whatever the function.
///
/// The refusal above covers what is certain to go wrong. On an AArch64 machine a return hook
/// with a handler that does nothing also ended the program with a fatal signal on a few
/// functions in a hundred of two system programs (`ls`, `sort`) that it lets through, and why
/// is not known. Until it is, the hook is applied and the user is told.
pub const AARCH64_RETURN_HOOK_WARNING: &str = "return hooks on AArch64 are not reliable: on \
    some functions the program ends with a fatal signal when the function returns (see \
    \"Known limitations\" in the README). `pre` and `post` hooks are not affected";

/// Refuse a return hook at the entry point of an ELF file.
///
/// The entry point is jumped to by the kernel or the dynamic loader, not called: where a
/// function has its return address the stack holds `argc`, and the entry code never
/// returns. The hook could never run, and on x86 its entry trampoline replaced `argc` with
/// the address of a stub (`ls` then crashed, and `sort` waited for input that never came).
pub fn check_return_hook_at_elf_entry(hooks: &[ResolvedHook], entry: u64) -> Result<()> {
    if hooks
        .iter()
        .any(|h| h.mode == HookMode::Return && h.target_va == entry)
    {
        bail!(
            "a return hook at the entry point (0x{entry:x}) cannot be used: the entry point is \
             not called, so it has no return address and never returns. Use a `pre` hook there, \
             or put the return hook on `main`"
        );
    }
    Ok(())
}

/// Where a direct branch at `pc` goes: `b`, `bl`, `b.cond`, `cbz`/`cbnz`, `tbz`/`tbnz`.
fn aarch64_direct_branch_target(word: u32, pc: u64) -> Option<u64> {
    let scaled = |field: u32, bits: u32| {
        let shift = 64 - bits;
        (((u64::from(field) << shift) as i64) >> shift) * 4
    };
    let offset = if word & 0x7C00_0000 == 0x1400_0000 {
        scaled(word & 0x03FF_FFFF, 26)
    } else if word & 0xFF00_0000 == 0x5400_0000 || word & 0x7E00_0000 == 0x3400_0000 {
        scaled(word >> 5 & 0x7_FFFF, 19)
    } else if word & 0x7E00_0000 == 0x3600_0000 {
        scaled(word >> 5 & 0x3FFF, 14)
    } else {
        return None;
    };
    Some(pc.wrapping_add(offset as u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::{HookMode, HookSource};

    fn a64(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn return_hook(target: u64) -> ResolvedHook {
        let mut h = hook(target, 4);
        h.mode = HookMode::Return;
        h
    }

    // Encodings from llvm-mc.
    const A64_NOP: u32 = 0xD503_201F;
    const A64_RET: u32 = 0xD65F_03C0;

    #[test]
    fn return_hook_at_the_elf_entry_point_is_refused() {
        let err = check_return_hook_at_elf_entry(&[hook(0x2000, 5), return_hook(0x1000)], 0x1000)
            .expect_err("a return hook at the entry point");
        assert!(
            format!("{err:#}").contains("entry point (0x1000)"),
            "{err:#}"
        );
        // Any other mode there, and a return hook anywhere else, are fine.
        check_return_hook_at_elf_entry(&[hook(0x1000, 5), return_hook(0x2000)], 0x1000).unwrap();
        check_return_hook_at_elf_entry(&[], 0x1000).unwrap();
    }

    #[test]
    fn aarch64_direct_branch_targets() {
        let pc = 0x40_1000;
        for (word, target, what) in [
            (0x9400_0002u32, Some(pc + 8), "bl .+8"),
            (0x97FF_FFFE, Some(pc - 8), "bl .-8"),
            (0x1400_0004, Some(pc + 16), "b .+16"),
            (0x17FF_FFFF, Some(pc - 4), "b .-4"),
            (0x54FF_FFC1, Some(pc - 8), "b.ne .-8"),
            (0xB400_0040, Some(pc + 8), "cbz x0, .+8"),
            (0x35FF_FFE1, Some(pc - 4), "cbnz w1, .-4"),
            (0x3600_0040, Some(pc + 8), "tbz w0, #0, .+8"),
            (0xB7FF_FFC0, Some(pc - 8), "tbnz x0, #63, .-8"),
            (A64_NOP, None, "nop"),
            (A64_RET, None, "ret"),
            (0xD63F_0200, None, "blr x16"),
            (0x9100_0421, None, "add x1, x1, #1"),
        ] {
            assert_eq!(aarch64_direct_branch_target(word, pc), target, "{what}");
        }
    }

    #[test]
    fn aarch64_return_hook_on_a_function_that_enters_itself_is_refused() {
        const TEXT: u64 = 0x40_1000;
        // f at +0 (5 words) calls itself at +8; g at +0x14 calls f; h at +0x20 loops back
        // to its own start with a conditional branch.
        let text = a64(&[
            0xA9BF_7BFD, // f:  stp x29, x30, [sp, #-16]!
            A64_NOP,
            0x97FF_FFFE, //     bl f
            0xA8C1_7BFD, //     ldp x29, x30, [sp], #16
            A64_RET,
            A64_NOP,     // g:
            0x97FF_FFFA, //     bl f
            A64_RET,
            0xF100_0400, // h:  subs x0, x0, #1
            0x54FF_FFE1, //     b.ne h
            A64_RET,
            A64_NOP, // i:
            A64_RET,
        ]);
        let starts = [TEXT, TEXT + 0x14, TEXT + 0x20, TEXT + 0x2C];

        let err = check_aarch64_return_hooks(&[return_hook(TEXT)], &text, TEXT, &starts)
            .expect_err("f calls itself");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("0x401000") && msg.contains("0x401008"),
            "{msg}"
        );
        assert!(msg.contains("calls itself"), "{msg}");

        let err = check_aarch64_return_hooks(&[return_hook(TEXT + 0x20)], &text, TEXT, &starts)
            .expect_err("h branches to its own start");
        assert!(format!("{err:#}").contains("0x401024"), "{err:#}");

        // g only calls another function.
        check_aarch64_return_hooks(&[return_hook(TEXT + 0x14)], &text, TEXT, &starts).unwrap();
        // Other modes run the handler in place: nothing is remembered between activations.
        let mut pre = return_hook(TEXT);
        pre.mode = HookMode::Pre;
        check_aarch64_return_hooks(&[pre], &text, TEXT, &starts).unwrap();
        // The last function has no known end, and a target outside the text has no code to
        // look at: both are let through.
        check_aarch64_return_hooks(&[return_hook(TEXT + 0x2C)], &text, TEXT, &starts).unwrap();
        check_aarch64_return_hooks(&[return_hook(TEXT)], &text, TEXT, &[]).unwrap();
        check_aarch64_return_hooks(&[return_hook(0x50_0000)], &text, TEXT, &starts).unwrap();
        // A function start past the end of the text bounds nothing beyond the text.
        check_aarch64_return_hooks(&[return_hook(TEXT + 0x2C)], &text, TEXT, &[u64::MAX]).unwrap();
    }

    fn hook(target: u64, len: usize) -> ResolvedHook {
        ResolvedHook {
            target_va: target,
            file_offset: 0,
            displaced_bytes: vec![0x90; len],
            displaced_len: len,
            mode: HookMode::Pre,
            source: HookSource::Shellcode(vec![0xC3]),
            condition: None,
            toggle_index: 0,
            initial_enabled: true,
            return_slot_index: None,
        }
    }

    fn block(va: u64, len: usize) -> BasicBlock {
        BasicBlock {
            va,
            file_offset: 0,
            displaced_len: len,
            displaced_bytes: vec![0x90; len],
            block_id: 0,
        }
    }

    fn facts(instruction_starts: &[u64], leaders: &[u64]) -> CodeFacts {
        CodeFacts {
            text_start: 0x1000,
            text_end: 0x2000,
            entries: leaders.iter().copied().collect(),
            instruction_starts: instruction_starts.to_vec(),
            ..Default::default()
        }
    }

    #[test]
    fn coverage_blocks_overlapping_a_hook_are_dropped() {
        let blocks = vec![
            block(0x1000, 5), // before
            block(0x1005, 5), // exactly the hook's first byte
            block(0x1008, 5), // inside the hook window
            block(0x100a, 5), // starts right after the hook window (0x1005..0x100a)
        ];
        let out = reconcile(blocks, &[hook(0x1005, 5)], None, None).unwrap();
        let starts: Vec<u64> = out.blocks.iter().map(|b| b.va).collect();
        assert_eq!(starts, vec![0x1000, 0x100a]);
        assert_eq!(out.dropped_blocks, 2);
    }

    #[test]
    fn a_block_that_straddles_the_start_of_a_window_is_dropped() {
        // Block 0x1000..0x1007 runs into the hook window starting at 0x1004.
        let out = reconcile(vec![block(0x1000, 7)], &[hook(0x1004, 5)], None, None).unwrap();
        assert!(out.blocks.is_empty());
    }

    #[test]
    fn the_persistent_entry_also_displaces_coverage() {
        let out = reconcile(
            vec![block(0x1000, 5), block(0x1002, 5)],
            &[],
            Some(PersistentWindow { va: 0x1000, len: 5 }),
            None,
        )
        .unwrap();
        assert!(out.blocks.is_empty());
    }

    #[test]
    fn overlapping_hooks_are_an_error_naming_both() {
        let err = reconcile(vec![], &[hook(0x1000, 5), hook(0x1003, 5)], None, None).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("0x1000") && msg.contains("0x1003"), "{msg}");
        assert!(msg.contains("overlapping"), "{msg}");
    }

    #[test]
    fn hooks_sharing_a_target_are_chained_not_conflicting() {
        let out = reconcile(vec![], &[hook(0x1000, 5), hook(0x1000, 5)], None, None);
        assert!(out.is_ok());
    }

    #[test]
    fn adjacent_windows_do_not_overlap() {
        assert!(reconcile(vec![], &[hook(0x1000, 5), hook(0x1005, 6)], None, None).is_ok());
    }

    #[test]
    fn hook_and_persistent_entry_at_the_same_address_conflict() {
        let err = reconcile(
            vec![],
            &[hook(0x1000, 5)],
            Some(PersistentWindow { va: 0x1000, len: 5 }),
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("persistent"), "{err}");
    }

    #[test]
    fn a_window_that_reaches_into_a_restartable_sequence_is_rejected() {
        // The sequence is 0x1010..0x1020, announced by the instruction at 0x100c; the
        // signature of its abort handler is 0x1030..0x1034.
        let starts: Vec<u64> = (0x1000..0x1040).step_by(4).collect();
        let mut f = facts(&starts, &[0x1000]);
        f.restartable = vec![(0x100f, 0x1020), (0x1030, 0x1034)];
        for target in [0x1008, 0x100c, 0x1010, 0x101c, 0x102c, 0x1030] {
            let err = reconcile(vec![], &[hook(target, 8)], None, Some(&f)).unwrap_err();
            assert!(err.to_string().contains("restartable sequence"), "{err}");
            let persistent = Some(PersistentWindow { va: target, len: 8 });
            let err = reconcile(vec![], &[], persistent, Some(&f)).unwrap_err();
            assert!(err.to_string().contains("restartable sequence"), "{err}");
        }
        // In front of the instruction that announces it, behind the sequence, and at the
        // abort handler itself.
        for target in [0x1004, 0x1020, 0x1028, 0x1034] {
            reconcile(vec![], &[hook(target, 8)], None, Some(&f))
                .unwrap_or_else(|e| panic!("0x{target:x}: {e}"));
        }
    }

    #[test]
    fn a_window_that_takes_in_a_trap_that_runs_is_rejected() {
        use crate::disasm::TrapRun;
        let starts: Vec<u64> = (0x1000..0x1040).collect();
        let mut f = facts(&starts, &[0x1000]);
        f.traps = vec![
            // Two instructions at 0x1010 run on into the trap at 0x1014.
            TrapRun {
                start: 0x1014,
                end: 0x1016,
                run_into_from: 0x1010,
            },
            // The padding behind a return at 0x1020: nothing runs on into it.
            TrapRun {
                start: 0x1021,
                end: 0x1030,
                run_into_from: 0x1021,
            },
        ];
        // From the straight line in front of the trap, and at the trap itself. The
        // message names the first trap that the window takes in.
        for (target, trap) in [
            (0x1010, 0x1014),
            (0x1012, 0x1014),
            (0x1014, 0x1014),
            (0x1015, 0x1015),
            (0x1021, 0x1021),
            (0x1028, 0x1028),
        ] {
            let names = format!("the instruction at 0x{trap:x}, which only traps");
            let err = reconcile(vec![], &[hook(target, 6)], None, Some(&f)).unwrap_err();
            assert!(err.to_string().contains(&names), "{err}");
            let persistent = Some(PersistentWindow { va: target, len: 6 });
            let err = reconcile(vec![], &[], persistent, Some(&f)).unwrap_err();
            assert!(err.to_string().contains(&names), "{err}");
        }
        // From in front of that line (what stands between does not run on into the
        // trap), short of the trap, behind it, and at the return in front of the padding:
        // a function of one byte is hooked with its padding.
        for (target, len) in [(0x100c, 10), (0x1010, 4), (0x1016, 6), (0x1020, 6)] {
            reconcile(vec![], &[hook(target, len)], None, Some(&f))
                .unwrap_or_else(|e| panic!("0x{target:x}: {e}"));
        }
    }

    #[test]
    fn a_window_that_reaches_into_the_cancellable_system_call_is_rejected() {
        let starts: Vec<u64> = (0x1000..0x1040).step_by(4).collect();
        let mut f = facts(&starts, &[0x1000]);
        f.cancellable = vec![(0x1010, 0x1020)];
        for target in [0x100c, 0x1010, 0x101c] {
            let err = reconcile(vec![], &[hook(target, 8)], None, Some(&f)).unwrap_err();
            assert!(err.to_string().contains("cancellable system call"), "{err}");
        }
        for target in [0x1008, 0x1020] {
            reconcile(vec![], &[hook(target, 8)], None, Some(&f))
                .unwrap_or_else(|e| panic!("0x{target:x}: {e}"));
        }
    }

    #[test]
    fn a_window_over_a_place_the_loader_relocates_is_rejected() {
        let starts: Vec<u64> = (0x1000..0x1040).step_by(4).collect();
        let mut f = facts(&starts, &[0x1000]);
        // `movabs $address, %rax` at 0x1010: the address is its last eight bytes.
        f.relocated = vec![(0x1012, 0x101a)];
        for target in [0x100c, 0x1010, 0x1014, 0x1018] {
            let err = reconcile(vec![], &[hook(target, 8)], None, Some(&f)).unwrap_err();
            assert!(err.to_string().contains("text relocation"), "{err}");
        }
        for target in [0x1008, 0x101c] {
            reconcile(vec![], &[hook(target, 8)], None, Some(&f))
                .unwrap_or_else(|e| panic!("0x{target:x}: {e}"));
        }
    }

    #[test]
    fn a_window_that_reaches_into_a_table_of_trampolines_is_rejected() {
        let starts: Vec<u64> = (0x1ff0..0x3010).step_by(4).collect();
        let mut f = facts(&starts, &[0x1ff0]);
        f.text_end = 0x4000;
        f.replicated = vec![(0x2000, 0x3000)];
        for target in [0x1ffc, 0x2000, 0x2800, 0x2ffc] {
            let err = reconcile(vec![], &[hook(target, 8)], None, Some(&f)).unwrap_err();
            assert!(err.to_string().contains("table of trampolines"), "{err}");
            let persistent = Some(PersistentWindow { va: target, len: 8 });
            let err = reconcile(vec![], &[], persistent, Some(&f)).unwrap_err();
            assert!(err.to_string().contains("table of trampolines"), "{err}");
        }
        for target in [0x1ff8, 0x3000] {
            reconcile(vec![], &[hook(target, 8)], None, Some(&f))
                .unwrap_or_else(|e| panic!("0x{target:x}: {e}"));
        }
    }

    #[test]
    fn a_window_that_reaches_into_fenced_code_is_rejected() {
        let starts: Vec<u64> = (0x1ff0..0x4110).step_by(4).collect();
        let mut f = facts(&starts, &[0x1ff0]);
        f.text_end = 0x5000;
        // A page of `ud2`, 0x100 bytes of code, and another page of `ud2`.
        f.fenced = vec![(0x2000, 0x4100)];
        for target in [0x1ffc, 0x2000, 0x3000, 0x30fc, 0x40fc] {
            let err = reconcile(vec![], &[hook(target, 8)], None, Some(&f)).unwrap_err();
            assert!(err.to_string().contains("fenced in"), "{err}");
            let persistent = Some(PersistentWindow { va: target, len: 8 });
            let err = reconcile(vec![], &[], persistent, Some(&f)).unwrap_err();
            assert!(err.to_string().contains("fenced in"), "{err}");
        }
        for target in [0x1ff8, 0x4100] {
            reconcile(vec![], &[hook(target, 8)], None, Some(&f))
                .unwrap_or_else(|e| panic!("0x{target:x}: {e}"));
        }
    }

    #[test]
    fn a_window_over_bytes_that_the_code_reads_as_data_is_rejected() {
        let starts: Vec<u64> = (0x1000..0x1040).step_by(4).collect();
        let mut f = facts(&starts, &[0x1000]);
        // `movabs $constant, %r12` at 0x1010: the constant is its last eight bytes, and
        // another instruction loads it from there.
        f.read_as_data = vec![(0x1012, 0x101a)];
        for target in [0x100c, 0x1010, 0x1014, 0x1018] {
            let err = reconcile(vec![], &[hook(target, 8)], None, Some(&f)).unwrap_err();
            assert!(err.to_string().contains("reads as data"), "{err}");
        }
        for target in [0x1008, 0x101c] {
            reconcile(vec![], &[hook(target, 8)], None, Some(&f))
                .unwrap_or_else(|e| panic!("0x{target:x}: {e}"));
        }
    }

    #[test]
    fn empty_window_is_rejected() {
        assert!(reconcile(vec![], &[hook(0x1000, 0)], None, None).is_err());
    }

    #[test]
    fn target_in_the_middle_of_an_instruction_is_rejected() {
        let f = facts(&[0x1000, 0x1003, 0x1008], &[0x1000]);
        let err = reconcile(vec![], &[hook(0x1001, 5)], None, Some(&f)).unwrap_err();
        assert!(err.to_string().contains("start of an instruction"), "{err}");
    }

    #[test]
    fn branch_target_inside_the_window_is_rejected() {
        // A loop head at 0x1002 lies inside a 5-byte window starting at 0x1000.
        let f = facts(&[0x1000, 0x1002, 0x1004], &[0x1000, 0x1002]);
        let err = reconcile(vec![], &[hook(0x1000, 5)], None, Some(&f)).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("0x1002") && msg.contains("branches to"),
            "{msg}"
        );
    }

    #[test]
    fn a_clean_window_passes_the_code_checks() {
        let f = facts(&[0x1000, 0x1005], &[0x1000, 0x1005]);
        assert!(reconcile(vec![], &[hook(0x1000, 5)], None, Some(&f)).is_ok());
    }

    #[test]
    fn targets_outside_the_swept_text_skip_the_code_checks() {
        // e.g. a PLT stub: no facts about it, so only the overlap rules apply.
        let f = facts(&[0x1000], &[0x1000]);
        assert!(reconcile(vec![], &[hook(0x5000, 5)], None, Some(&f)).is_ok());
    }
}
