use anyhow::{Context, Result};
use capstone::prelude::*;
use std::collections::{BTreeSet, HashSet};

use crate::disasm::{BasicBlock, DisassemblyResult, SkipReason};
use crate::traits::{BinaryContext, Disassembler};

/// AArch64 disassembler implementing the Disassembler trait.
///
/// Uses capstone-rs to perform a two-pass linear sweep over the .text section:
/// 1. Collect branch targets and detect ADRP+LDR+BR jump table patterns (forbidden regions).
/// 2. Build BasicBlock entries for all block-start addresses not in forbidden regions.
///
/// Data inside the text (literal pools, jump tables) is left alone. ELF mapping symbols
/// (`$x` starts code, `$d` starts data) say where it is, and in a Mach-O file the
/// `LC_DATA_IN_CODE` table does; where an ELF file has no mapping symbols, a function
/// containing words that are not code is skipped as a whole.
#[derive(Debug, Default)]
pub struct AArch64Disassembler;

impl AArch64Disassembler {
    pub fn new() -> Self {
        Self
    }
}

use crate::disasm::fnv_hash_u16;

/// Sorted, disjoint address ranges `[start, end)`.
#[derive(Debug, Default)]
struct Ranges(Vec<(u64, u64)>);

impl Ranges {
    /// Sort `ranges` and merge those that touch or overlap.
    fn new(mut ranges: Vec<(u64, u64)>) -> Self {
        ranges.retain(|&(start, end)| start < end);
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        Ranges(merged)
    }

    /// The number of addresses in the ranges.
    fn total(&self) -> u64 {
        self.0.iter().map(|&(start, end)| end - start).sum()
    }

    /// True if any range intersects `[start, end)`.
    fn overlaps(&self, start: u64, end: u64) -> bool {
        // The first range that ends after `start`.
        let i = self.0.partition_point(|&(_, range_end)| range_end <= start);
        self.0
            .get(i)
            .is_some_and(|&(range_start, _)| range_start < end)
    }
}

/// `Some(false)` for the name of a symbol that starts code (`$x`), `Some(true)` for one that
/// starts data (`$d`), each optionally followed by `.` and a suffix; `None` for any other.
fn mapping_symbol_kind(name: &str) -> Option<bool> {
    match name.as_bytes() {
        [b'$', b'x'] | [b'$', b'x', b'.', ..] => Some(false),
        [b'$', b'd'] | [b'$', b'd', b'.', ..] => Some(true),
        _ => None,
    }
}

/// The ELF mapping symbols (AArch64 ELF ABI) inside `[text_va, text_end)`, as
/// (address, is_data) in address order.
fn elf_mapping_symbols(file: &[u8], text_va: u64, text_end: u64) -> Vec<(u64, bool)> {
    let Ok(elf) = goblin::elf::Elf::parse(file) else {
        return Vec::new();
    };
    let mut mapping: Vec<(u64, bool)> = Vec::new();
    for sym in elf.syms.iter() {
        if sym.st_type() != goblin::elf::sym::STT_NOTYPE
            || sym.st_value < text_va
            || sym.st_value >= text_end
        {
            continue;
        }
        let Some(is_data) = elf.strtab.get_at(sym.st_name).and_then(mapping_symbol_kind) else {
            continue;
        };
        mapping.push((sym.st_value, is_data));
    }
    // Stable: of two symbols at one address the later one in the table wins.
    mapping.sort_by_key(|&(va, _)| va);
    mapping
}

/// The stretches of data the mapping symbols declare.
fn data_ranges(mapping: &[(u64, bool)], text_end: u64) -> Ranges {
    let mut ranges = Vec::new();
    let mut open: Option<u64> = None;
    for &(va, is_data) in mapping {
        match (open, is_data) {
            (None, true) => open = Some(va),
            (Some(start), false) => {
                ranges.push((start, va));
                open = None;
            }
            _ => {}
        }
    }
    if let Some(start) = open {
        ranges.push((start, text_end));
    }
    Ranges::new(ranges)
}

/// How many instructions at most may lie between a load-exclusive and its store-exclusive
/// for them to count as one sequence. Real sequences are a handful of instructions long
/// (the architecture recommends keeping them short).
const EXCLUSIVE_WINDOW: usize = 64;

/// Load/store exclusive class: `size 001000 o2 L o1 Rs o0 Rt2 Rn Rt` with o2 = 0. (With
/// o2 = 1 these are the ordered loads and stores and the compare-and-swap family, which have
/// no exclusive monitor.)
fn is_exclusive_access(word: u32) -> bool {
    word & 0x3F80_0000 == 0x0800_0000
}

/// LDXR, LDXRB, LDXRH, LDXP, LDAXR, LDAXRB, LDAXRH, LDAXP.
fn is_load_exclusive(word: u32) -> bool {
    is_exclusive_access(word) && word & 0x0040_0000 != 0
}

/// STXR, STXRB, STXRH, STXP, STLXR, STLXRB, STLXRH, STLXP.
fn is_store_exclusive(word: u32) -> bool {
    is_exclusive_access(word) && word & 0x0040_0000 == 0
}

/// What a PC-relative literal load at `va` reads, as (address, size in bytes): `LDR Wt`,
/// `LDR Xt`, `LDRSW Xt` and the loads of a SIMD register, each with a label. What is
/// loaded this way is data, whatever instruction its words happen to look like.
fn literal_load(word: u32, va: u64) -> Option<(u64, u64)> {
    let (opc, simd) = literal_load_class(word)?;
    let size = match (simd, opc) {
        (false, 0) | (false, 2) | (true, 0) => 4, // LDR Wt, LDRSW Xt, LDR St
        (false, 1) | (true, 1) => 8,              // LDR Xt, LDR Dt
        (true, 2) => 16,                          // LDR Qt
        _ => return None,                         // PRFM reads nothing; the rest is unallocated
    };
    // imm19, sign-extended, counts words.
    let offset = (((word >> 5) & 0x7_FFFF) as i64) << 45 >> 43;
    Some((va.wrapping_add_signed(offset), size))
}

/// True if `word` is a load or store through a register that can hold anything, so that
/// it faults on a nil pointer. The stack pointer always holds an address, and in the code
/// of a Go program so do the frame pointer (x29) and the register of the running
/// goroutine (x28). A literal load reads at a fixed distance from itself.
fn may_fault(word: u32) -> bool {
    // Loads and stores have bit 27 set and bit 25 clear; the base register is Rn.
    word & 0x0A00_0000 == 0x0800_0000
        && literal_load_class(word).is_none()
        && !matches!((word >> 5) & 31, 28 | 29 | 31)
}

/// Load register (literal), `opc 011 V 00 imm19 Rt`: Some(opc, V).
fn literal_load_class(word: u32) -> Option<(u32, bool)> {
    (word & 0x3B00_0000 == 0x1800_0000).then_some((word >> 30, word & 0x0400_0000 != 0))
}

/// True for the pseudo-instruction capstone emits for a word it cannot decode (skipdata
/// mode), and for `udf`, which is what zero padding and many small constants decode as.
fn is_not_code(insn: &capstone::Insn) -> bool {
    matches!(insn.mnemonic(), Some(".byte" | "udf")) || insn.id().0 == 0
}

impl Disassembler for AArch64Disassembler {
    fn find_basic_blocks(
        &self,
        binary_data: &[u8],
        ctx: &dyn BinaryContext,
        instrument_modules: &Option<Vec<String>>,
    ) -> Result<DisassemblyResult> {
        // Verify context is a supported type (ELF or Mach-O).
        let is_elf = ctx
            .as_any()
            .downcast_ref::<crate::elf_impl::context::ElfBinaryContext>()
            .is_some();
        let is_macho = ctx
            .as_any()
            .downcast_ref::<crate::macho_impl::MachOBinaryContext>()
            .is_some();
        if !is_elf && !is_macho {
            anyhow::bail!("AArch64Disassembler requires ElfBinaryContext or MachOBinaryContext");
        }

        let text_va = ctx.text_section_va();
        let text_offset = ctx.text_section_offset() as usize;
        let text_size = ctx.text_section_size() as usize;
        let entry_point = ctx.entry_point();
        let func_symbols = ctx.func_symbols();

        if text_offset + text_size > binary_data.len() {
            anyhow::bail!(
                ".text extends beyond file: offset {} + size {} > file size {}",
                text_offset,
                text_size,
                binary_data.len()
            );
        }

        let text_bytes = &binary_data[text_offset..text_offset + text_size];
        let text_end = text_va.saturating_add(text_size as u64);

        // Initialize capstone for AArch64.
        let mut cs = Capstone::new()
            .arm64()
            .mode(arch::arm64::ArchMode::Arm)
            .detail(true)
            .build()
            .context("failed to init capstone for AArch64")?;
        // A word that is not an instruction (data in the text, or an instruction capstone
        // does not know) must not end the sweep: it comes back as a four-byte `.byte`
        // pseudo-instruction and the sweep goes on.
        cs.set_skipdata(true)
            .context("capstone: cannot enable skipdata mode")?;

        // Where is the data in the text? ELF mapping symbols say so exactly. Without them
        // the words that are not code are the only hint (see `suspect_functions` below).
        let mapping = if is_elf {
            elf_mapping_symbols(binary_data, text_va, text_end)
        } else {
            Vec::new()
        };
        let have_mapping = !mapping.is_empty();
        // A Mach-O file lists its data in the text in `LC_DATA_IN_CODE`.
        let data = match ctx
            .as_any()
            .downcast_ref::<crate::macho_impl::MachOBinaryContext>()
        {
            Some(macho) => Ranges::new(crate::macho_disasm::data_in_code(
                macho.inner(),
                binary_data,
                &crate::x86_blocks::TextRegion {
                    va: text_va,
                    file_offset: text_offset,
                    size: text_size,
                },
            )),
            None => data_ranges(&mapping, text_end),
        };
        // Is the word at `va` (partly) declared data?
        let is_data = |va: u64| data.overlaps(va, va.saturating_add(4));

        // Phase 1: Linear sweep to collect instructions and branch targets.
        let insns = cs
            .disasm_all(text_bytes, text_va)
            .context("capstone disassembly failed")?;

        let mut block_starts: BTreeSet<u64> = BTreeSet::new();
        let mut forbidden: HashSet<u64> = HashSet::new();
        // Words that are not code and not declared data: sorted, as the sweep finds them.
        let mut not_code: Vec<u64> = Vec::new();
        // Words that an instruction loads as a literal. They are data for certain, also
        // where no mapping symbol says so (a Go program has none, nor has a stripped file).
        let mut literals: BTreeSet<u64> = BTreeSet::new();

        // Seed block starts with text section start, entry point, and function symbols.
        block_starts.insert(text_va);
        if entry_point >= text_va && entry_point < text_end {
            block_starts.insert(entry_point);
        }
        for &sym_va in func_symbols {
            if sym_va >= text_va && sym_va < text_end {
                block_starts.insert(sym_va);
            }
        }

        // Collect instructions as a Vec for jump-table detection (need look-ahead).
        let insn_vec: Vec<_> = insns.iter().collect();

        // Exclusive load-store sequences: the index and address of the latest
        // load-exclusive that has no store-exclusive yet, and the ranges found.
        let mut open_exclusive: Option<usize> = None;
        let mut exclusive_start = 0u64;
        let mut exclusive: Vec<(u64, u64)> = Vec::new();

        for (idx, insn) in insn_vec.iter().enumerate() {
            let va = insn.address();
            // Literal pools and jump tables are data: their words are not instructions,
            // whatever they happen to look like.
            if is_data(va) {
                continue;
            }
            if insn.bytes().len() != 4 || is_not_code(insn) {
                not_code.push(va);
                continue;
            }
            let mnemonic = insn.mnemonic().unwrap_or("");

            // Exclusive sequences: from a load-exclusive to the store-exclusive that
            // follows it in the straight-line code.
            let raw = u32::from_le_bytes([
                insn.bytes()[0],
                insn.bytes()[1],
                insn.bytes()[2],
                insn.bytes()[3],
            ]);
            if let Some((target, size)) = literal_load(raw, va) {
                literals.extend(
                    (target..target.saturating_add(size))
                        .step_by(4)
                        .filter(|&word| word >= text_va && word < text_end),
                );
            }
            if is_load_exclusive(raw) {
                open_exclusive = Some(idx);
                exclusive_start = va;
            } else if is_store_exclusive(raw) {
                if open_exclusive
                    .take()
                    .is_some_and(|l| idx - l <= EXCLUSIVE_WINDOW)
                {
                    // Everything behind the load, up to and including the store.
                    exclusive.push((exclusive_start.saturating_add(4), va.saturating_add(4)));
                }
            } else if matches!(mnemonic, "b" | "br" | "ret" | "eret") {
                // Control does not run on from here into the next word.
                open_exclusive = None;
            }

            // Classify instructions for block-start propagation.
            let is_unconditional_branch =
                matches!(mnemonic, "b" | "br" | "bl" | "blr" | "ret" | "eret");
            // "b.<cond>", and "bc.<cond>" (the ARMv8.8 branch-consistent form).
            let is_conditional_branch = mnemonic.starts_with("b.")
                || mnemonic.starts_with("bc.")
                || matches!(mnemonic, "cbz" | "cbnz" | "tbz" | "tbnz");

            if is_unconditional_branch || is_conditional_branch {
                // The instruction after any branch starts a new block.
                let next_va = va.saturating_add(4);
                if next_va >= text_va && next_va < text_end {
                    block_starts.insert(next_va);
                }

                // Extract branch target from operand detail.
                if let Ok(detail) = cs.insn_detail(insn) {
                    let arch_detail = detail.arch_detail();
                    let arm64_detail = arch_detail
                        .arm64()
                        .expect("instruction should have ARM64 detail when disassembled as ARM64");
                    for op in arm64_detail.operands() {
                        use capstone::arch::arm64::Arm64OperandType;
                        if let Arm64OperandType::Imm(target) = op.op_type {
                            let target_va = target as u64;
                            if target_va >= text_va && target_va < text_end {
                                block_starts.insert(target_va);
                            }
                        }
                    }
                }
            }

            // Jump table detection: ADRP+LDR+BR patterns use computed branch
            // targets that can't be statically resolved. Forbid all three.
            if mnemonic == "adrp" && idx + 2 < insn_vec.len() {
                let next_mnemonic = insn_vec[idx + 1].mnemonic().unwrap_or("");
                let next2_mnemonic = insn_vec[idx + 2].mnemonic().unwrap_or("");
                if next_mnemonic.starts_with("ldr") && next2_mnemonic == "br" {
                    forbidden.insert(va);
                    forbidden.insert(insn_vec[idx + 1].address());
                    forbidden.insert(insn_vec[idx + 2].address());
                    tracing::debug!(
                        "AArch64: jump table at 0x{:x} (adrp+ldr+br), marking forbidden",
                        va
                    );
                }
            }
        }

        // A block start inside an exclusive sequence would put the trampoline's own loads
        // and stores between the load-exclusive and the store-exclusive. That clears the
        // exclusive monitor on real cores, the store never succeeds, and the retry loop
        // never ends. Such starts are dropped: the sequence stays in the block around it
        // (the load-exclusive itself may still start a block: the trampoline runs it last).
        let exclusive = Ranges::new(exclusive);
        block_starts.retain(|&va| !exclusive.overlaps(va, va.saturating_add(1)));

        // Phase 2: Build BasicBlock list.
        let mut blocks: Vec<BasicBlock> = Vec::new();
        let mut skipped: Vec<(u64, SkipReason)> = Vec::new();

        // An ELF without mapping symbols does not say where its data is. Words that are not
        // code are then the hint: they may be a literal pool, and a block start is not
        // patched there, nor anywhere in a function that contains such words. (Zero
        // padding between functions is not in any function.)
        let judge_by_words = is_elf && !have_mapping;
        let word_at = |va: u64| -> Option<u32> {
            let off = usize::try_from(va.checked_sub(text_va)?).ok()?;
            let bytes = text_bytes.get(off..off.checked_add(4)?)?;
            Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        };
        // Where the functions of such a file are, as far as the file says: its function
        // symbols, and its unwind tables, which a stripped file keeps.
        let named_functions = if judge_by_words {
            crate::elf_targets::named_function_ranges(binary_data, text_va, text_end)
        } else {
            Vec::new()
        };
        let known_functions = Ranges::new(named_functions.clone());
        // A file that names at least half of its text as functions says where its code is.
        // What lies between its functions is padding, hand-written code without unwind
        // information, or data (the constant tables of a crypto library), and nothing
        // tells the three apart: it is left alone. A file that says little (no unwind
        // tables and few symbols: a stripped Go program, a program built without unwind
        // tables) leaves no choice but to go by the words.
        let functions_are_known = judge_by_words && known_functions.total() >= text_size as u64 / 2;
        let suspect_functions = if judge_by_words && !not_code.is_empty() {
            Ranges::new(
                named_functions
                    .iter()
                    .copied()
                    .filter(|&(start, end)| {
                        // Zero words at the end of a function are padding, not a pool: the
                        // Go linker counts the gap up to the next function into the size
                        // of a function.
                        let mut code_end = end;
                        while code_end >= start.saturating_add(4)
                            && word_at(code_end - 4) == Some(0)
                        {
                            code_end -= 4;
                        }
                        let i = not_code.partition_point(|&va| va < start);
                        not_code.get(i).is_some_and(|&va| va < code_end)
                    })
                    .collect(),
            )
        } else {
            Ranges::default()
        };
        let is_not_code_word = |va: u64| judge_by_words && not_code.binary_search(&va).is_ok();

        // The Go runtime turns a fault on a nil pointer into a panic the program can recover
        // from, and for that it looks up the address of the faulting instruction. In a Go
        // program such an instruction is therefore not moved: the patch goes to the first
        // instruction of the block that cannot fault that way.
        let faults_in_place = crate::detect::is_go_program(binary_data);

        for &block_va in &block_starts {
            if forbidden.contains(&block_va) {
                continue;
            }

            if block_va < text_va || block_va >= text_end {
                continue;
            }
            if is_data(block_va) || literals.contains(&block_va) {
                skipped.push((block_va, SkipReason::DataInText));
                continue;
            }
            if is_not_code_word(block_va)
                || suspect_functions.overlaps(block_va, block_va.saturating_add(1))
            {
                skipped.push((block_va, SkipReason::Undecodable));
                continue;
            }
            // Need at least 4 bytes for one AArch64 instruction.
            if text_offset + (block_va - text_va) as usize + 4 > binary_data.len() {
                continue;
            }

            let block_end = block_starts
                .range(block_va + 1..)
                .next()
                .copied()
                .unwrap_or(text_end)
                .min(text_end);

            // Outside every function the file names. In a file that names its functions
            // that is no place for a patch. In one that does not, the block is taken for
            // code only if every word of it is an instruction: a table of constants mostly
            // has a word that is none before the next word that looks like a branch.
            if judge_by_words && !known_functions.overlaps(block_va, block_va.saturating_add(1)) {
                if functions_are_known {
                    skipped.push((block_va, SkipReason::OutsideFunctions));
                    continue;
                }
                if (block_va..block_end)
                    .step_by(4)
                    .any(|va| is_not_code_word(va) || literals.contains(&va))
                {
                    skipped.push((block_va, SkipReason::Undecodable));
                    continue;
                }
            }

            // What is displaced when the patch goes to `va`, in bytes, and whether any of
            // it can fault on a nil pointer. An ADRP is displaced together with the
            // instruction after it (8 bytes): it computes a page address that the next
            // instruction consumes, so the two are relocated as a unit. The second word
            // has to be code of the same text: an ADRP at the end of a stretch of code is
            // displaced alone, the data behind it stays where it is. It must not be a block
            // start either (something branches to it independently).
            let window = |va: u64| -> (usize, bool) {
                let raw = word_at(va).unwrap_or(0);
                let next_va = va.saturating_add(4);
                let is_adrp = (raw & 0x9F00_0000) == 0x9000_0000;
                if is_adrp
                    && next_va.saturating_add(4) <= text_end
                    && !block_starts.contains(&next_va)
                    && !is_data(next_va)
                    && !literals.contains(&next_va)
                    && !is_not_code_word(next_va)
                    && let Some(next) = word_at(next_va)
                {
                    // What is read through the page address the ADRP computed is a
                    // variable of the program: no nil pointer there.
                    let through_page = (next >> 5) & 31 == raw & 31;
                    (8, may_fault(next) && !through_page)
                } else {
                    (4, may_fault(raw))
                }
            };

            // The patch goes to the start of the block; where faults have to stay in
            // place, to the first instruction further in that cannot fault. Everything in
            // a block before its last instruction runs on to the next one.
            let mut patch_va = block_va;
            let displaced_len = loop {
                let (len, faults) = window(patch_va);
                if !(faults_in_place && faults) {
                    break Some(len);
                }
                patch_va += 4;
                if patch_va >= block_end
                    || forbidden.contains(&patch_va)
                    || is_data(patch_va)
                    || literals.contains(&patch_va)
                    || is_not_code_word(patch_va)
                    || exclusive.overlaps(patch_va, patch_va.saturating_add(1))
                {
                    break None;
                }
            };
            let Some(displaced_len) = displaced_len else {
                skipped.push((block_va, SkipReason::FaultInWindow));
                continue;
            };

            let file_offset = text_offset + (patch_va - text_va) as usize;
            let displaced_bytes = binary_data[file_offset..file_offset + displaced_len].to_vec();

            blocks.push(BasicBlock {
                va: patch_va,
                file_offset: file_offset as u64,
                displaced_len,
                displaced_bytes,
                block_id: fnv_hash_u16(patch_va),
            });
        }

        // Apply instrument_modules filter if requested. Which addresses a name stands for is
        // decided by the same code as on x86-64; the blocks were found on the whole text.
        if let Some(filter) = instrument_modules
            && !filter.is_empty()
        {
            let region = crate::x86_blocks::TextRegion {
                va: text_va,
                file_offset: text_offset,
                size: text_size,
            };
            let allowed_ranges: Vec<(u64, u64)> = if let Some(macho) =
                ctx.as_any()
                    .downcast_ref::<crate::macho_impl::MachOBinaryContext>()
            {
                let starts =
                    crate::macho_disasm::function_starts(macho.inner(), binary_data, &region);
                crate::macho_disasm::module_ranges(binary_data, filter, &starts, &region)?
            } else {
                let elf = goblin::elf::Elf::parse(binary_data)
                    .context("goblin ELF parse failed during instrument_modules filter")?;
                // A function symbol without a size ends at the next function symbol.
                let starts: std::collections::BTreeSet<u64> = elf
                    .syms
                    .iter()
                    .chain(elf.dynsyms.iter())
                    .filter(|sym| {
                        sym.st_type() == goblin::elf::sym::STT_FUNC
                            && sym.st_shndx != 0
                            && region.contains(sym.st_value)
                    })
                    .map(|sym| sym.st_value)
                    .collect();
                crate::disasm::module_ranges(&elf, filter, &starts, &region)?
            };

            let before = blocks.len();
            blocks.retain(|b| {
                allowed_ranges
                    .iter()
                    .any(|&(start, end)| b.va >= start && b.va < end)
            });

            tracing::info!(
                "--instrument-modules: {} blocks retained after filtering ({} removed)",
                blocks.len(),
                before - blocks.len(),
            );

            if blocks.is_empty() {
                anyhow::bail!(
                    "instrument_modules filter {:?} matched symbols but no blocks align",
                    filter
                );
            }
        }

        tracing::debug!(
            "AArch64Disassembler: found {} basic blocks in text section (va=0x{:x}, size={})",
            blocks.len(),
            text_va,
            text_size
        );

        Ok(DisassemblyResult {
            blocks,
            skipped,
            facts: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_merge_and_answer_overlap_queries() {
        let r = Ranges::new(vec![(10, 20), (15, 30), (40, 50), (30, 35), (7, 7)]);
        assert_eq!(r.0, vec![(10, 35), (40, 50)]);
        assert!(r.overlaps(34, 36));
        assert!(r.overlaps(0, 11));
        assert!(r.overlaps(49, 60));
        assert!(!r.overlaps(0, 10));
        assert!(!r.overlaps(35, 40));
        assert!(!r.overlaps(50, 60));
        assert!(!Ranges::default().overlaps(0, u64::MAX));
    }

    #[test]
    fn exclusive_accesses_are_told_from_their_look_alikes() {
        // Assembled with llvm-mc.
        let loads = [
            0xC85F_7C01u32, // ldxr x1, [x0]
            0x885F_7C01,    // ldxr w1, [x0]
            0x085F_7C01,    // ldxrb w1, [x0]
            0x485F_7C01,    // ldxrh w1, [x0]
            0xC85F_FC01,    // ldaxr x1, [x0]
            0x885F_FC01,    // ldaxr w1, [x0]
            0xC87F_0801,    // ldxp x1, x2, [x0]
            0xC87F_8801,    // ldaxp x1, x2, [x0]
        ];
        let stores = [
            0xC803_7C04u32, // stxr w3, x4, [x0]
            0x8803_7C04,    // stxr w3, w4, [x0]
            0x0803_7C04,    // stxrb w3, w4, [x0]
            0x4803_7C04,    // stxrh w3, w4, [x0]
            0xC803_FC04,    // stlxr w3, x4, [x0]
            0xC823_1404,    // stxp w3, x4, x5, [x0]
            0xC823_9404,    // stlxp w3, x4, x5, [x0]
        ];
        let others = [
            0xC8DF_FC01u32, // ldar x1, [x0]
            0xC89F_FC01,    // stlr x1, [x0]
            0xF821_0002,    // ldadd x1, x2, [x0]
            0xC8A1_7C02,    // cas x1, x2, [x0]
            0xF8BF_C001,    // ldapr x1, [x0]
            0xC8DF_7C01,    // ldlar x1, [x0]
            0xC89F_7C01,    // stllr x1, [x0]
            0xD503_201F,    // nop
            0xF940_0001,    // ldr x1, [x0]
        ];
        for w in loads {
            assert!(is_load_exclusive(w) && !is_store_exclusive(w), "{w:#010x}");
        }
        for w in stores {
            assert!(is_store_exclusive(w) && !is_load_exclusive(w), "{w:#010x}");
        }
        for w in others {
            assert!(!is_load_exclusive(w) && !is_store_exclusive(w), "{w:#010x}");
        }
    }

    #[test]
    fn literal_loads_name_what_they_read() {
        // ldr w1, +0x20 / ldr x1, +0x20 / ldrsw x1, +0x20 at 0x1000.
        assert_eq!(literal_load(0x1800_0101, 0x1000), Some((0x1020, 4)));
        assert_eq!(literal_load(0x5800_0101, 0x1000), Some((0x1020, 8)));
        assert_eq!(literal_load(0x9800_0101, 0x1000), Some((0x1020, 4)));
        // ldr s0 / d0 / q0, +0x20.
        assert_eq!(literal_load(0x1C00_0100, 0x1000), Some((0x1020, 4)));
        assert_eq!(literal_load(0x5C00_0100, 0x1000), Some((0x1020, 8)));
        assert_eq!(literal_load(0x9C00_0100, 0x1000), Some((0x1020, 16)));
        // Backwards: ldr x1, -8.
        assert_eq!(literal_load(0x58FF_FFC1, 0x1000), Some((0xFF8, 8)));
        // prfm reads nothing; ldr x1, [x2] and nop are no literal loads.
        assert_eq!(literal_load(0xD800_0100, 0x1000), None);
        assert_eq!(literal_load(0xF940_0041, 0x1000), None);
        assert_eq!(literal_load(0xD503_201F, 0x1000), None);
    }

    #[test]
    fn loads_and_stores_through_a_general_register_can_fault() {
        for (word, what) in [
            (0xF940_0420u32, "ldr x0, [x1, #8]"),
            (0xF900_0040, "str x0, [x2]"),
            (0xA900_0480, "stp x0, x1, [x4]"),
            (0x3840_1420, "ldrb w0, [x1], #1"),
            (0xF863_6820, "ldr x0, [x1, x3]"),
            (0xC85F_7C20, "ldxr x0, [x1]"),
            (0x4C40_7020, "ld1 {v0.16b}, [x1]"),
        ] {
            assert!(may_fault(word), "{what}");
        }
        for (word, what) in [
            (0xF940_0B90u32, "ldr x16, [x28, #16]"),
            (0xF940_07E0, "ldr x0, [sp, #8]"),
            (0xF85F_83FD, "ldur x29, [sp, #-8]"),
            (0xA941_07A0, "ldp x0, x1, [x29, #16]"),
            (0x5800_0101, "ldr x1, <literal>"),
            (0x9100_0400, "add x0, x0, #1"),
            (0xD65F_03C0, "ret"),
            (0x9000_0002, "adrp x2, <page>"),
            (0xD63F_0020, "blr x1"),
        ] {
            assert!(!may_fault(word), "{what}");
        }
    }

    #[test]
    fn mapping_symbol_names() {
        assert_eq!(mapping_symbol_kind("$x"), Some(false));
        assert_eq!(mapping_symbol_kind("$x.12"), Some(false));
        assert_eq!(mapping_symbol_kind("$d"), Some(true));
        assert_eq!(mapping_symbol_kind("$d.rodata"), Some(true));
        for other in ["", "$", "x", "$xyz", "$data", "$t", "main", "$d_"] {
            assert_eq!(mapping_symbol_kind(other), None, "{other:?}");
        }
    }

    #[test]
    fn data_ranges_follow_the_mapping_symbols() {
        // $x at 0, $d at 0x10, $x at 0x18, $d at 0x20 (open to the end of the text), and an
        // empty data range at 0x30 that closes at the address it opens at.
        let mapping = [
            (0, false),
            (0x10, true),
            (0x18, false),
            (0x20, true),
            (0x30, false),
        ];
        assert_eq!(
            data_ranges(&mapping, 0x40).0,
            vec![(0x10, 0x18), (0x20, 0x30)]
        );
        let open = [(0x10, true)];
        assert_eq!(data_ranges(&open, 0x40).0, vec![(0x10, 0x40)]);
        assert!(data_ranges(&[], 0x40).0.is_empty());
    }
}
