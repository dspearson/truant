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
use crate::hooks::ResolvedHook;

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
    if facts.is_tainted(w.va) {
        tracing::warn!(
            "{} is inside a function with an indirect jump whose targets could not be \
             determined; if that jump can land inside the patched bytes the program will fail",
            w.what
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::{HookMode, HookSource};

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
