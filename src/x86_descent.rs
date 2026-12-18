//! A second look at where the patches of a rewrite go.
//!
//! The patches are placed by the linear sweep of [`crate::x86_blocks`]: the text is decoded
//! from its first byte to its last, and a block begins where one instruction of that
//! decoding ends and the next begins. Where the text holds something that is no code (a
//! table inside a function, a constant behind a call that does not return), the sweep
//! decodes it all the same, and the instructions behind it are decoded out of step for a
//! while: an instruction of the sweep can begin in the middle of a real one. The rules of
//! the sweep keep patches away from the places that are known to be entered. They do not
//! know that a boundary of the sweep is no boundary of the code.
//!
//! This module decodes the same bytes another way. From the entries that are code for
//! certain it follows what the code does: an instruction runs on into the next, jumps,
//! or calls. Nothing else is decoded, so data that the code jumps over is never taken for
//! an instruction, and what is decoded is what runs. It is not all of the code (what is
//! reached through a table or a pointer is not followed), but as far as it goes it says
//! where instructions begin and end.
//!
//! Every patch of the finished plan has to agree with it:
//!
//! * neither end of the bytes it displaces lies inside an instruction of the descent (the
//!   patch would overwrite a part of an instruction that runs, or leave the tail of one
//!   behind its jump);
//! * and no place that the descent saw entered lies inside those bytes.
//!
//! A patch that does not agree is withdrawn: the block reports no coverage, and the code
//! stays what it was.

use std::collections::BTreeSet;

use iced_x86::{Decoder, DecoderOptions};

use crate::disasm::{DisassemblyResult, SkipReason};
use crate::x86_blocks::{direct_target, runs_on};

/// One bit for every byte of the text.
struct Bits(Vec<u64>);

impl Bits {
    fn new(len: usize) -> Self {
        Bits(vec![0; len.div_ceil(64)])
    }

    fn get(&self, at: usize) -> bool {
        self.0
            .get(at / 64)
            .is_some_and(|word| word >> (at % 64) & 1 == 1)
    }

    /// Sets the bit. True if it was clear.
    fn set(&mut self, at: usize) -> bool {
        let (word, bit) = (&mut self.0[at / 64], 1u64 << (at % 64));
        let was_clear = *word & bit == 0;
        *word |= bit;
        was_clear
    }
}

/// What following the code from its certain entries found: see the module.
pub struct Descent {
    text_va: u64,
    len: usize,
    /// Where an instruction begins.
    starts: Bits,
    /// The bytes of an instruction behind its first.
    inside: Bits,
    /// The places that are entered: the entries, and what a jump or a call goes to.
    entered: Bits,
    /// How many instructions were decoded.
    pub instructions: usize,
}

/// Why a patch does not agree with a [`Descent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disagreement {
    /// The patch begins inside an instruction.
    BeginsInside,
    /// The bytes that the patch displaces end inside an instruction.
    EndsInside,
    /// The address, inside the displaced bytes, that is entered.
    Entered(u64),
}

/// Follow the code of `code` (mapped at `text_va`) from `entries`.
///
/// A path ends at a jump that is always taken, a return or a trap; at bytes that are no
/// instruction; and at an instruction that would lie across one of the entries: no real
/// instruction does, so what was decoded up to there was not code that runs on (data
/// behind a call that does not return, which is taken to return like every call).
pub fn descend(code: &[u8], text_va: u64, bitness: u32, entries: &BTreeSet<u64>) -> Descent {
    let len = code.len();
    let offset_of = |va: u64| {
        va.checked_sub(text_va)
            .and_then(|offset| usize::try_from(offset).ok())
            .filter(|&offset| offset < len)
    };
    let mut found = Descent {
        text_va,
        len,
        starts: Bits::new(len),
        inside: Bits::new(len),
        entered: Bits::new(len),
        instructions: 0,
    };
    let mut is_entry = Bits::new(len);
    let mut work: Vec<usize> = Vec::new();
    for offset in entries.iter().filter_map(|&va| offset_of(va)) {
        is_entry.set(offset);
        found.entered.set(offset);
        work.push(offset);
    }

    let mut decoder = Decoder::with_ip(bitness, code, text_va, DecoderOptions::NONE);
    while let Some(mut at) = work.pop() {
        // Along what runs on, up to where another path came before.
        while at < len && !found.starts.get(at) {
            if decoder.set_position(at).is_err() {
                break;
            }
            decoder.set_ip(text_va + at as u64);
            let instr = decoder.decode();
            let end = at + instr.len();
            if instr.is_invalid() || end > len || (at + 1..end).any(|byte| is_entry.get(byte)) {
                break;
            }
            found.starts.set(at);
            for byte in at + 1..end {
                found.inside.set(byte);
            }
            found.instructions += 1;
            if let Some(target) = direct_target(&instr).and_then(offset_of) {
                found.entered.set(target);
                work.push(target);
            }
            if !runs_on(&instr) {
                break;
            }
            at = end;
        }
    }
    found
}

impl Descent {
    /// Why a patch that displaces the `len` bytes at `va` does not agree with what was
    /// decoded, if it does not.
    pub fn disagrees(&self, va: u64, len: usize) -> Option<Disagreement> {
        let start = usize::try_from(va.checked_sub(self.text_va)?).ok()?;
        let end = start.checked_add(len)?;
        if start >= self.len || end > self.len {
            return None;
        }
        if self.inside.get(start) {
            return Some(Disagreement::BeginsInside);
        }
        if let Some(entered) = (start + 1..end).find(|&byte| self.entered.get(byte)) {
            return Some(Disagreement::Entered(self.text_va + entered as u64));
        }
        // (The byte behind the last one of the text is no byte of an instruction.)
        self.inside.get(end).then_some(Disagreement::EndsInside)
    }

    /// True if an instruction that was decoded begins at `va`.
    #[cfg(test)]
    pub fn begins_at(&self, va: u64) -> bool {
        va.checked_sub(self.text_va)
            .and_then(|offset| usize::try_from(offset).ok())
            .is_some_and(|offset| offset < self.len && self.starts.get(offset))
    }
}

/// Take out of `result` the patches that do not agree with a descent of `code` from
/// `entries` (see the module), and say so. Returns how many were withdrawn.
pub fn withdraw_what_disagrees(
    result: &mut DisassemblyResult,
    code: &[u8],
    text_va: u64,
    bitness: u32,
    entries: &BTreeSet<u64>,
) -> usize {
    let descent = descend(code, text_va, bitness, entries);
    let mut withdrawn: Vec<(u64, Disagreement)> = Vec::new();
    result.blocks.retain(
        |block| match descent.disagrees(block.va, block.displaced_len) {
            Some(why) => {
                withdrawn.push((block.va, why));
                false
            }
            None => true,
        },
    );
    result.skipped.extend(
        withdrawn
            .iter()
            .map(|&(va, _)| (va, SkipReason::DisagreesWithTheCode)),
    );
    if let Some(&(first, why)) = withdrawn.first() {
        let says = match why {
            Disagreement::BeginsInside => "it begins inside an instruction".to_string(),
            Disagreement::EndsInside => "it ends inside an instruction".to_string(),
            Disagreement::Entered(at) => format!("0x{at:x} inside it is jumped to or called"),
        };
        tracing::warn!(
            "{} patch(es) withdrawn: followed from its entries, the code does not agree \
             with where they were to go (the first at 0x{first:x}: {says}). The text holds \
             something there that is no code and was decoded with it; the blocks report \
             no coverage",
            withdrawn.len(),
        );
    }
    tracing::debug!(
        "the code was followed from {} entries through {} instructions",
        entries.len(),
        descent.instructions
    );
    withdrawn.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT_VA: u64 = 0x1000;

    fn from(entries: &[u64]) -> BTreeSet<u64> {
        entries.iter().map(|offset| TEXT_VA + offset).collect()
    }

    /// A function that holds a byte of data, which the code jumps over:
    ///
    /// ```text
    /// 0x00  jmp 0x03
    /// 0x02  .byte 0xb8            the sweep: mov eax, 0xb9909090 (five bytes)
    /// 0x03  nop; nop; nop
    /// 0x06  mov ecx, 0xc3         the sweep, from 0x07: ret
    /// 0x0b  mov edx, 0x11223344   the sweep, from 0x08: add [rax], al; add [rax], al; ...
    /// 0x10  ret
    /// ```
    const DATA_IN_A_FUNCTION: [u8; 17] = [
        0xEB, 0x01, 0xB8, 0x90, 0x90, 0x90, 0xB9, 0xC3, 0x00, 0x00, 0x00, 0xBA, 0x44, 0x33, 0x22,
        0x11, 0xC3,
    ];

    #[test]
    fn what_the_code_jumps_over_is_not_decoded() {
        let descent = descend(&DATA_IN_A_FUNCTION, TEXT_VA, 64, &from(&[0]));
        let begins: Vec<u64> = (0..17)
            .filter(|&at| descent.begins_at(TEXT_VA + at))
            .collect();
        assert_eq!(begins, [0x00, 0x03, 0x04, 0x05, 0x06, 0x0b, 0x10]);
        assert_eq!(descent.instructions, 7);
        // Nothing is known of what no entry leads to.
        let nothing = descend(&DATA_IN_A_FUNCTION, TEXT_VA, 64, &from(&[]));
        assert_eq!(nothing.instructions, 0);
        assert_eq!(nothing.disagrees(TEXT_VA + 8, 5), None);
    }

    /// The sweep has a `ret` at 0x07, in the middle of the `mov` at 0x06, and a block
    /// begins behind it. A patch there overwrites the number that the `mov` loads.
    #[test]
    fn a_patch_in_the_middle_of_an_instruction_does_not_agree() {
        let descent = descend(&DATA_IN_A_FUNCTION, TEXT_VA, 64, &from(&[0]));
        let disagrees = |at: u64, len: usize| descent.disagrees(TEXT_VA + at, len);
        assert_eq!(disagrees(0x08, 8), Some(Disagreement::BeginsInside));
        assert_eq!(disagrees(0x07, 9), Some(Disagreement::BeginsInside));
        // Whole instructions, at both ends: the two `mov`, and the second alone.
        assert_eq!(disagrees(0x06, 10), None);
        assert_eq!(disagrees(0x0b, 5), None);
        // One that ends in the middle of the second `mov`.
        assert_eq!(disagrees(0x06, 7), Some(Disagreement::EndsInside));
        // The data byte and what follows it: the code jumps to 0x03.
        assert_eq!(
            disagrees(0x02, 5),
            Some(Disagreement::Entered(TEXT_VA + 0x03))
        );
        // The last instruction of the text, and bytes that are not in the text.
        assert_eq!(disagrees(0x10, 1), None);
        assert_eq!(disagrees(0x10, 5), None);
        assert_eq!(descent.disagrees(TEXT_VA - 1, 5), None);
        assert_eq!(descent.disagrees(u64::MAX, 5), None);
    }

    /// The plan of the sweep for those bytes has that patch, and the second look takes it
    /// out: the two that are left are too short for a patch anyway.
    #[test]
    fn a_patch_of_the_sweep_that_does_not_agree_is_withdrawn() {
        use crate::x86_blocks::{EmitInput, TextRegion, emit_blocks, sweep};
        let code = &DATA_IN_A_FUNCTION;
        let entries = from(&[0]);
        let swept = sweep(code, TEXT_VA, 64, &entries);
        let text = TextRegion {
            va: TEXT_VA,
            file_offset: 0,
            size: code.len(),
        };
        let input = EmitInput {
            text: &text,
            code,
            bitness: 64,
            excluded: &[],
            tainted: &[],
            keep: None,
            faults_in_place: false,
            reached: None,
            entered: None,
        };
        let mut result = emit_blocks(&input, &swept, &swept.leaders());
        let planned: Vec<(u64, usize)> = result
            .blocks
            .iter()
            .map(|block| (block.va - TEXT_VA, block.displaced_len))
            .collect();
        assert_eq!(planned, [(0x08, 8)]);

        assert_eq!(
            withdraw_what_disagrees(&mut result, code, TEXT_VA, 64, &entries),
            1
        );
        assert!(result.blocks.is_empty());
        assert!(result.skipped.iter().any(|&(va, why)| {
            va == TEXT_VA + 8 && matches!(why, SkipReason::DisagreesWithTheCode)
        }));
        // A plan that agrees is left as it is.
        let code = [0xB8, 1, 0, 0, 0, 0xC3];
        let swept = sweep(&code, TEXT_VA, 64, &entries);
        let text = TextRegion {
            size: code.len(),
            ..text
        };
        let input = EmitInput {
            text: &text,
            code: &code,
            ..input
        };
        let mut result = emit_blocks(&input, &swept, &swept.leaders());
        assert_eq!(result.blocks.len(), 1);
        assert_eq!(
            withdraw_what_disagrees(&mut result, &code, TEXT_VA, 64, &entries),
            0
        );
        assert_eq!(result.blocks.len(), 1);
    }

    /// What a jump or a call of the code goes to must not lie inside a patch, and neither
    /// must an entry.
    #[test]
    fn a_patch_over_a_place_that_is_entered_does_not_agree() {
        // 0x00  call 0x0a
        // 0x05  je 0x08
        // 0x07  nop
        // 0x08  nop
        // 0x09  ret
        // 0x0a  mov eax, 1; ret
        let code = [
            0xE8, 0x05, 0, 0, 0, 0x74, 0x01, 0x90, 0x90, 0xC3, 0xB8, 1, 0, 0, 0, 0xC3,
        ];
        let descent = descend(&code, TEXT_VA, 64, &from(&[0]));
        assert_eq!(descent.instructions, 7);
        let disagrees = |at: u64, len: usize| descent.disagrees(TEXT_VA + at, len);
        assert_eq!(disagrees(0x00, 5), None);
        assert_eq!(
            disagrees(0x05, 5),
            Some(Disagreement::Entered(TEXT_VA + 0x08))
        );
        assert_eq!(
            disagrees(0x09, 6),
            Some(Disagreement::Entered(TEXT_VA + 0x0a))
        );
        assert_eq!(disagrees(0x0a, 5), None);
        // An entry that nothing jumps to counts the same.
        let descent = descend(&code, TEXT_VA, 64, &from(&[0, 7]));
        assert_eq!(
            descent.disagrees(TEXT_VA + 5, 3),
            Some(Disagreement::Entered(TEXT_VA + 7))
        );
    }

    /// A call is taken to return. Behind one that does not, the text may hold anything,
    /// and what is decoded there may reach into the next function. An instruction that
    /// would lie across an entry is where that shows: the path ends in front of it.
    #[test]
    fn a_path_ends_in_front_of_an_instruction_across_an_entry() {
        // 0x00  call 0x10          (it does not return)
        // 0x05  .byte 0xb8, 1, 2   data: `mov eax, imm32` with two bytes of the function
        // 0x08  mov edx, 3; ret    an entry
        // 0x10  ret
        let mut code = vec![0xE8, 0x0B, 0, 0, 0, 0xB8, 1, 2, 0xBA, 3, 0, 0, 0, 0xC3];
        code.resize(0x10, 0xCC);
        code.push(0xC3);
        let descent = descend(&code, TEXT_VA, 64, &from(&[0, 8]));
        assert!(!descent.begins_at(TEXT_VA + 5));
        assert!(descent.begins_at(TEXT_VA + 8));
        assert_eq!(descent.disagrees(TEXT_VA + 8, 5), None);
        // Without the entry the data is followed into the function, out of step.
        let descent = descend(&code, TEXT_VA, 64, &from(&[0]));
        assert!(descent.begins_at(TEXT_VA + 5));
        assert_eq!(
            descent.disagrees(TEXT_VA + 8, 5),
            Some(Disagreement::BeginsInside)
        );
    }

    /// A path ends at bytes that are no instruction and at the end of the text, and
    /// nothing of an instruction that does not fit is kept.
    #[test]
    fn a_path_ends_where_no_instruction_is() {
        // nop; (0x06 is no instruction in 64-bit code); nop
        let descent = descend(&[0x90, 0x06, 0x90], TEXT_VA, 64, &from(&[0]));
        assert_eq!(descent.instructions, 1);
        assert!(!descent.begins_at(TEXT_VA + 2));
        // `mov eax, imm32` cut off by the end of the text.
        let descent = descend(&[0x90, 0xB8, 1, 2], TEXT_VA, 64, &from(&[0]));
        assert_eq!(descent.instructions, 1);
        assert_eq!(descent.disagrees(TEXT_VA + 2, 2), None);
        // An entry outside the text is none.
        let descent = descend(&[0x90, 0xC3], TEXT_VA, 64, &from(&[2, 0x100]));
        assert_eq!(descent.instructions, 0);
    }
}
