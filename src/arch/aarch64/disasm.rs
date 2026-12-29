use anyhow::{Context, Result};
use capstone::prelude::*;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::detect::FaultsInPlace;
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
use crate::ranges::Ranges;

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

/// The cancellable system call of a C library in `text` (code at `text_va`), as
/// `[start, end)` ranges. What it is, and why it has to stay where it is, is told at
/// `x86_blocks::cancellable_syscalls`. On AArch64 the routine of musl and of glibc is
///
/// ```text
///     ldr  w0, [x0]            the flag
///     cbnz w0, <cancel>        glibc: tbnz w0, #<bit>, <cancel>
///     mov  x8, x1              the arguments go to their registers
///     ...
///     svc  #0
///     ret
/// ```
pub(crate) fn cancellable_syscalls(text: &[u8], text_va: u64) -> Vec<(u64, u64)> {
    const LDR_W0_X0: u32 = 0xB940_0000;
    const SVC_0: u32 = 0xD400_0001;
    const RET: u32 = 0xD65F_03C0;
    /// The most moves between the branch and the system call (seven in both libraries).
    const MOST_MOVES: usize = 16;
    // `cbnz w0, ...` or `tbnz w0, #bit, ...` (a bit below 32).
    let branches_on_the_flag =
        |w: u32| w & 0xFF00_001F == 0x3500_0000 || w & 0xFF00_001F == 0x3700_0000;
    // `mov xN, xM`, or `ldr xN, [sp, #offset]`.
    let moves_an_argument =
        |w: u32| w & 0xFFE0_FFE0 == 0xAA00_03E0 || w & 0xFFC0_03E0 == 0xF940_03E0;

    let (words, _) = text.as_chunks::<4>();
    let word = |i: usize| words.get(i).map(|w| u32::from_le_bytes(*w));
    let mut found = Vec::new();
    for at in 0..words.len() {
        if word(at) != Some(LDR_W0_X0) || !word(at + 1).is_some_and(branches_on_the_flag) {
            continue;
        }
        let moves = (at + 2..)
            .take(MOST_MOVES + 1)
            .take_while(|&i| word(i).is_some_and(moves_an_argument))
            .count();
        let svc = at + 2 + moves;
        if (1..=MOST_MOVES).contains(&moves)
            && word(svc) == Some(SVC_0)
            && word(svc + 1) == Some(RET)
        {
            let va = |i: usize| text_va.saturating_add(i as u64 * 4);
            found.push((va(at), va(svc + 1)));
        }
    }
    found
}

/// How many instructions at most may lie between a load-exclusive and its store-exclusive
/// for them to count as one sequence. Real sequences are a handful of instructions long
/// (the architecture recommends keeping them short).
const EXCLUSIVE_WINDOW: usize = 64;

/// The word that Valgrind fills its fences with on this machine, which is no instruction
/// (see [`crate::fenced`]).
const INVALID_WORD: u32 = 0xFFFF_FFFF;

/// Load/store exclusive class: `size 001000 o2 L o1 Rs o0 Rt2 Rn Rt` with o2 = 0. (With
/// o2 = 1 these are the ordered loads and stores and the compare-and-swap family, which have
/// no exclusive monitor.)
fn is_exclusive_access(word: u32) -> bool {
    word & 0x3F80_0000 == 0x0800_0000
}

/// A jump through a register: `br`, and its forms that authenticate the address first
/// (`braaz`, `brabz`, `braa`, `brab`).
fn is_indirect_jump(word: u32) -> bool {
    word & 0xFFFF_FC1F == 0xD61F_0000
        || word & 0xFFFF_F81F == 0xD61F_081F
        || word & 0xFFFF_F800 == 0xD71F_0800
}

/// An instruction that takes or reads an address at a distance from itself: `adr`,
/// `adrp`, and a load of a literal.
fn is_pc_relative(word: u32) -> bool {
    word & 0x1F00_0000 == 0x1000_0000 || literal_load_class(word).is_some()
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
/// it faults on a nil pointer. The stack pointer always holds an address, and so does the
/// frame pointer (x29) in the code that this is asked of. x28 does where it is the
/// register of the running goroutine, which `known` says: in a Go program. A literal load
/// reads at a fixed distance from itself.
fn may_fault(word: u32, known: FaultsInPlace) -> bool {
    // Loads and stores have bit 27 set and bit 25 clear; the base register is Rn.
    word & 0x0A00_0000 == 0x0800_0000
        && literal_load_class(word).is_none()
        && match (word >> 5) & 31 {
            29 | 31 => false,
            28 => !known.goroutine,
            _ => true,
        }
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

/// What the sweep keeps of a word of the text: the kind of instruction capstone takes it
/// for, as far as the block analysis tells instructions apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WordKind {
    /// No instruction: a word capstone cannot decode, or `udf`.
    NotCode,
    B,
    Br,
    Ret,
    Eret,
    Bl,
    Blr,
    /// `b.<cond>`, `bc.<cond>` (the ARMv8.8 branch-consistent form), `cbz`, `cbnz`, `tbz`,
    /// `tbnz`.
    Conditional,
    Adrp,
    /// Any load whose mnemonic starts with `ldr`.
    Ldr,
    Other,
}

impl WordKind {
    fn of(insn: &capstone::Insn) -> Self {
        if insn.bytes().len() != 4 || is_not_code(insn) {
            return Self::NotCode;
        }
        match insn.mnemonic().unwrap_or("") {
            "b" => Self::B,
            "br" => Self::Br,
            "ret" => Self::Ret,
            "eret" => Self::Eret,
            "bl" => Self::Bl,
            "blr" => Self::Blr,
            "cbz" | "cbnz" | "tbz" | "tbnz" => Self::Conditional,
            m if m.starts_with("b.") || m.starts_with("bc.") => Self::Conditional,
            "adrp" => Self::Adrp,
            m if m.starts_with("ldr") => Self::Ldr,
            _ => Self::Other,
        }
    }
}

/// How many words of the text capstone decodes in one go.
const SWEEP_CHUNK_WORDS: usize = 4096;

/// The kind of every whole word of the text, in address order.
///
/// Capstone hands back an array of decoded instructions: 240 bytes for each, and about two
/// kilobytes more with operand details. Decoded in one go, a text of 19 MB took 10 GB that
/// way, and one of 100 MB more than a machine has. So the text is decoded piece by piece,
/// without details, and one byte per word is kept.
///
/// What kind a word is depends on the word alone, and a program is made of far fewer
/// different words than words (one in six, in a big program): each is decoded once.
fn sweep_words(cs: &Capstone, text: &[u8]) -> Result<Vec<WordKind>> {
    let (words, _) = text.as_chunks::<4>();
    let mut kinds = Vec::with_capacity(words.len());
    let mut known: HashMap<[u8; 4], WordKind> = HashMap::new();
    // The words of a piece that were not seen before, each once.
    let mut fresh: Vec<u8> = Vec::new();
    for piece in words.chunks(SWEEP_CHUNK_WORDS) {
        fresh.clear();
        for word in piece {
            if let Entry::Vacant(unseen) = known.entry(*word) {
                // A word capstone says nothing about is no instruction. (In skipdata mode
                // it says something about every word: what it cannot decode comes back as
                // a four-byte pseudo-instruction.)
                unseen.insert(WordKind::NotCode);
                fresh.extend_from_slice(word);
            }
        }
        if !fresh.is_empty() {
            let insns = cs
                .disasm_all(&fresh, 0)
                .context("capstone disassembly failed")?;
            for insn in insns.iter() {
                if let Ok(offset) = usize::try_from(insn.address())
                    && offset % 4 == 0
                    && let Some(word) = fresh.get(offset..).and_then(|rest| rest.first_chunk::<4>())
                {
                    known.insert(*word, WordKind::of(insn));
                }
            }
        }
        kinds.extend(piece.iter().map(|word| known[word]));
    }
    Ok(kinds)
}

/// Where the PC-relative branch `word` at `va` goes: `B`, `BL`, `B.cond`, `BC.cond`, `CBZ`,
/// `CBNZ`, `TBZ` and `TBNZ`. `None` for every other word.
fn branch_target(word: u32, va: u64) -> Option<u64> {
    // The offsets count words; each is sign-extended from its field.
    let offset = if word & 0x7C00_0000 == 0x1400_0000 {
        // B, BL: imm26
        ((word & 0x03FF_FFFF) as i64) << 38 >> 36
    } else if word & 0xFF00_0000 == 0x5400_0000 || word & 0x7E00_0000 == 0x3400_0000 {
        // B.cond, BC.cond; CBZ, CBNZ: imm19 from bit 5
        (((word >> 5) & 0x7_FFFF) as i64) << 45 >> 43
    } else if word & 0x7E00_0000 == 0x3600_0000 {
        // TBZ, TBNZ: imm14 from bit 5
        (((word >> 5) & 0x3FFF) as i64) << 50 >> 48
    } else {
        return None;
    };
    Some(va.wrapping_add_signed(offset))
}

/// The addresses in the text that code in other sections of an ELF file branches to.
///
/// BOLT, and a link with `-z keep-text-section-prefix`, put the cold parts of functions
/// into sections of their own, and those parts branch back into the middle of the
/// functions they were split from. They are not instrumented, but where they enter the
/// text matters: the instruction behind an `ADRP` must not be displaced with it when
/// other code branches to it.
///
/// Every word of the other sections that is not declared data is read as an instruction.
/// A word that only looks like a branch gives an address too many, which costs nothing
/// but the pairing of one `ADRP`.
fn entered_from_other_code(
    file: &[u8],
    other_code: &[crate::elf_targets::OtherCode],
    text_va: u64,
    text_end: u64,
) -> BTreeSet<u64> {
    let mut entered = BTreeSet::new();
    for other in other_code {
        let region = &other.region;
        let Some(bytes) = file.get(region.file_offset..region.file_offset + region.size) else {
            continue;
        };
        let data = data_ranges(
            &elf_mapping_symbols(file, region.va, region.end()),
            region.end(),
        );
        for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let va = region.va.wrapping_add(i as u64 * 4);
            if data.overlaps(va, va.saturating_add(4)) {
                continue;
            }
            if let Some(target) = branch_target(u32::from_le_bytes(*word), va)
                && target >= text_va
                && target < text_end
            {
                entered.insert(target);
            }
        }
    }
    entered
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
        // Without operand details: the sweep wants to know what kind of instruction a word
        // is, and where a branch goes is read from the word itself.
        let mut cs = Capstone::new()
            .arm64()
            .mode(arch::arm64::ArchMode::Arm)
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

        // Code in other sections of an ELF file, and where it enters the text.
        // And its restartable sequences (see `elf_targets::restartable_sequences`) and
        // tracing probes (see `elf_targets::tracing_probes`).
        let (other_code, restartable, probes, mut cancellable, relocated) =
            match ctx
                .as_any()
                .downcast_ref::<crate::elf_impl::context::ElfBinaryContext>()
            {
                Some(elf_ctx) => goblin::elf::Elf::parse(binary_data)
                    .map(|elf| {
                        let other_code = crate::elf_targets::other_code_sections(
                            elf_ctx.inner(),
                            &elf,
                            binary_data,
                            &crate::x86_blocks::TextRegion {
                                va: text_va,
                                file_offset: text_offset,
                                size: text_size,
                            },
                        );
                        let restartable =
                            crate::elf_targets::restartable_sequences(&elf, binary_data);
                        let probes: HashSet<u64> =
                            crate::elf_targets::tracing_probes(&elf, binary_data)
                                .into_iter()
                                .collect();
                        let cancellable = crate::elf_targets::cancellable_syscalls(&elf);
                        let relocated = crate::elf_targets::relocated_by_the_loader(
                            &elf,
                            binary_data,
                            text_va,
                            text_end,
                        );
                        (other_code, restartable, probes, cancellable, relocated)
                    })
                    .unwrap_or_default(),
                None => Default::default(),
            };
        if !restartable.is_empty() {
            tracing::info!(
                "{} restartable sequence(s) (rseq) are left as they are",
                restartable.len()
            );
        }
        if !relocated.is_empty() {
            tracing::info!(
                "the loader relocates {} place(s) in the code of this file (text relocations): \
                 they stay as they are",
                relocated.len()
            );
        }
        cancellable.retain(|&(start, end)| text_va <= start && end <= text_end && start % 4 == 0);
        if is_elf {
            cancellable.extend(cancellable_syscalls(text_bytes, text_va));
        }
        cancellable.sort_unstable();
        cancellable.dedup();
        if !cancellable.is_empty() {
            tracing::info!(
                "the cancellable system call of the C library is left as it is ({} place(s))",
                cancellable.len()
            );
        }
        let entered = entered_from_other_code(binary_data, &other_code, text_va, text_end);
        crate::disasm::report_other_code(&other_code, text_size, entered.len());

        // Phase 1: Linear sweep to collect instructions and branch targets.
        let kinds = sweep_words(&cs, text_bytes)?;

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

        // Exclusive load-store sequences: the index and address of the latest
        // load-exclusive that has no store-exclusive yet, and the ranges found.
        let mut open_exclusive: Option<usize> = None;
        let mut exclusive_start = 0u64;
        let mut exclusive: Vec<(u64, u64)> = Vec::new();

        for (idx, &kind) in kinds.iter().enumerate() {
            let va = text_va.wrapping_add(idx as u64 * 4);
            // Literal pools and jump tables are data: their words are not instructions,
            // whatever they happen to look like.
            if is_data(va) {
                continue;
            }
            if kind == WordKind::NotCode {
                not_code.push(va);
                continue;
            }
            let raw = u32::from_le_bytes([
                text_bytes[idx * 4],
                text_bytes[idx * 4 + 1],
                text_bytes[idx * 4 + 2],
                text_bytes[idx * 4 + 3],
            ]);
            if let Some((target, size)) = literal_load(raw, va) {
                literals.extend(
                    (target..target.saturating_add(size))
                        .step_by(4)
                        .filter(|&word| word >= text_va && word < text_end),
                );
            }

            // Exclusive sequences: from a load-exclusive to the store-exclusive that
            // follows it in the straight-line code.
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
            } else if matches!(
                kind,
                WordKind::B | WordKind::Br | WordKind::Ret | WordKind::Eret
            ) {
                // Control does not run on from here into the next word.
                open_exclusive = None;
            }

            // Classify instructions for block-start propagation.
            let is_branch = matches!(
                kind,
                WordKind::B
                    | WordKind::Br
                    | WordKind::Bl
                    | WordKind::Blr
                    | WordKind::Ret
                    | WordKind::Eret
                    | WordKind::Conditional
            );
            if is_branch {
                // The instruction after any branch starts a new block.
                let next_va = va.saturating_add(4);
                if next_va >= text_va && next_va < text_end {
                    block_starts.insert(next_va);
                }
                // And so does the instruction a branch goes to, where the branch says it.
                if let Some(target_va) = branch_target(raw, va)
                    && target_va >= text_va
                    && target_va < text_end
                {
                    block_starts.insert(target_va);
                }
            }

            // Jump table detection: ADRP+LDR+BR patterns use computed branch
            // targets that can't be statically resolved. Forbid all three.
            if kind == WordKind::Adrp
                && kinds.get(idx + 1) == Some(&WordKind::Ldr)
                && kinds.get(idx + 2) == Some(&WordKind::Br)
            {
                forbidden.insert(va);
                forbidden.insert(va.wrapping_add(4));
                forbidden.insert(va.wrapping_add(8));
                tracing::debug!(
                    "AArch64: jump table at 0x{:x} (adrp+ldr+br), marking forbidden",
                    va
                );
            }
        }

        // A block start inside an exclusive sequence would put the trampoline's own loads
        // and stores between the load-exclusive and the store-exclusive. That clears the
        // exclusive monitor on real cores, the store never succeeds, and the retry loop
        // never ends. Such starts are dropped: the sequence stays in the block around it
        // (the load-exclusive itself may still start a block: the trampoline runs it last).
        // A restartable sequence must run where its descriptor says it is, the instruction
        // in front of it has to stay there, and the word in front of its abort handler is
        // a signature the kernel looks for: neither a block start nor a patch may fall
        // into them either.
        exclusive.extend(
            restartable
                .iter()
                .flat_map(|s| s.kept_as_they_are())
                .map(|(from, to)| (from & !3, to)),
        );
        // The cancellable system call of a C library stays where it is too, for the
        // handler of its cancellation signal.
        exclusive.extend(cancellable.iter().copied());
        let word_at = |va: u64| -> Option<u32> {
            let off = usize::try_from(va.checked_sub(text_va)?).ok()?;
            let bytes = text_bytes.get(off..off.checked_add(4)?)?;
            Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        };
        // A table of trampolines that the program maps again at other addresses has to
        // work wherever it lies (see `replicated`): a branch to the added code would go
        // somewhere else in the second mapping. A page that one piece of code fills is
        // such a table when the piece takes an address at a distance from itself and
        // leaves through a register; padding, and a page of functions that are all alike,
        // do not.
        let trampoline_pages: Vec<(u64, u64)> =
            crate::replicated::repeated_pages(text_bytes, text_va)
                .into_iter()
                .map(|page| (page, page.saturating_add(crate::replicated::PAGE as u64)))
                .filter(|&(page, end)| {
                    let words = || (page..end).step_by(4).filter_map(word_at);
                    words().any(is_indirect_jump) && words().any(is_pc_relative)
                })
                .collect();
        crate::disasm::report_trampoline_pages(&trampoline_pages);
        exclusive.extend(trampoline_pages.iter().copied());
        // So have the builtins of V8, which it runs from a second mapping when it cannot
        // have its code range within the reach of a call from them: see `v8_builtins`.
        let builtins = crate::v8_builtins::in_text(binary_data, text_offset, text_size, text_va);
        crate::v8_builtins::report(&builtins);
        exclusive.extend(builtins.iter().copied());
        // Code that the program has fenced in with pages of invalid words stays as it is
        // as well: someone else runs it, where it lies (see `fenced`). A tool of Valgrind
        // for this machine is an ELF file; nothing else was looked at.
        let fenced = if is_elf {
            crate::fenced::code(text_bytes, text_va, INVALID_WORD.to_le_bytes(), 4)
        } else {
            Vec::new()
        };
        crate::disasm::report_fenced_code(&fenced);
        exclusive.extend(fenced.iter().copied());
        // And a word that the loader puts an address into is no place for a patch.
        exclusive.extend(relocated.iter().map(|&(from, to)| (from & !3, to)));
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
        // from, and for that it looks up the address of the faulting instruction. So does
        // the runtime of a .NET program compiled ahead of time, for a fault in one of its
        // helpers. In such a program an instruction that can fault is therefore not moved:
        // the patch goes to the first instruction of the block that cannot fault that way.
        let faults_in_place = crate::detect::knows_faults_by_address(binary_data);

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

            // Whether a word has to stay where it is because it can fault on a nil pointer.
            let must_stay = |word: u32| faults_in_place.is_some_and(|known| may_fault(word, known));

            // What is displaced when the patch goes to `va`, in bytes, and whether any of
            // it has to stay for a fault. An ADRP is displaced together with the
            // instruction after it (8 bytes): it computes a page address that the next
            // instruction consumes, so the two are relocated as a unit. The second word
            // has to be code of the same text: an ADRP at the end of a stretch of code is
            // displaced alone, the data behind it stays where it is, and so does a word
            // that only traps (`aarch64_only_traps`). It must not be a block
            // start either (something branches to it independently), nor a place that
            // code in another section branches to, nor an instruction that has to stay
            // where it is: the one in front of a restartable sequence, and a tracing probe
            // (a tracer writes a breakpoint over that NOP, which has to be run for the
            // probe to be seen; behind a patch of two instructions it is not).
            let window = |va: u64| -> (usize, bool) {
                let raw = word_at(va).unwrap_or(0);
                let next_va = va.saturating_add(4);
                let is_adrp = (raw & 0x9F00_0000) == 0x9000_0000;
                if is_adrp
                    && next_va.saturating_add(4) <= text_end
                    && !block_starts.contains(&next_va)
                    && !entered.contains(&next_va)
                    && !is_data(next_va)
                    && !literals.contains(&next_va)
                    && !is_not_code_word(next_va)
                    && !exclusive.overlaps(next_va, next_va.saturating_add(1))
                    && !probes.contains(&next_va)
                    && let Some(next) = word_at(next_va)
                    && !crate::disasm::aarch64_only_traps(next)
                {
                    // What is read through the page address the ADRP computed is a
                    // variable of the program: no nil pointer there.
                    let through_page = (next >> 5) & 31 == raw & 31;
                    (8, must_stay(next) && !through_page)
                } else {
                    (4, must_stay(raw))
                }
            };

            // The patch goes to the start of the block; where faults have to stay in
            // place, to the first instruction further in that cannot fault. Everything in
            // a block before its last instruction runs on to the next one.
            // A word that only traps stays where it is, for whatever handles the trap, and
            // nothing behind it runs when the block does: the block gets no patch then.
            let mut patch_va = block_va;
            let displaced_len = loop {
                if word_at(patch_va).is_some_and(crate::disasm::aarch64_only_traps) {
                    break Err(SkipReason::TrapInWindow);
                }
                let (len, stays) = window(patch_va);
                if !stays {
                    break Ok(len);
                }
                patch_va += 4;
                if patch_va >= block_end
                    || forbidden.contains(&patch_va)
                    || is_data(patch_va)
                    || literals.contains(&patch_va)
                    || is_not_code_word(patch_va)
                    || exclusive.overlaps(patch_va, patch_va.saturating_add(1))
                {
                    break Err(SkipReason::FaultInWindow);
                }
            };
            let displaced_len = match displaced_len {
                Ok(len) => len,
                Err(why) => {
                    skipped.push((block_va, why));
                    continue;
                }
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

            let allowed = Ranges::new(allowed_ranges);
            let before = blocks.len();
            blocks.retain(|b| allowed.contains(b.va));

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
            short: Vec::new(),
            unreached: 0,
            behind_traps: 0,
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
    fn the_cancellable_system_call_of_a_c_library_is_known_by_its_shape() {
        const VA: u64 = 0x40_1000;
        let bytes =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        // `ldr w0, [x0]`, the branch on the flag, `mov x8, x1` ... `mov x5, x7`, `svc #0`,
        // `ret`, and the branch to the code that cancels: musl's `__syscall_cp_asm`, and
        // glibc's `__syscall_cancel_arch` with its `tbnz w0, #3`.
        let routine = |branch: u32| {
            vec![
                0xB940_0000,
                branch,
                0xAA01_03E8,
                0xAA02_03E0,
                0xAA03_03E1,
                0xAA04_03E2,
                0xAA05_03E3,
                0xAA06_03E4,
                0xAA07_03E5,
                0xD400_0001,
                0xD65F_03C0,
                0x1400_0010,
            ]
        };
        let (musl, glibc) = (routine(0x3500_0140), routine(0x3718_0140));
        for words in [&musl, &glibc] {
            // Behind other code, as in a library: `nop; ret` comes first.
            let text = bytes(&[&[0xD503_201F, 0xD65F_03C0][..], words].concat());
            // Up to the `ret`: a thread there has made its call.
            assert_eq!(cancellable_syscalls(&text, VA), [(VA + 8, VA + 8 + 40)]);
        }
        // A seventh argument comes from the stack: `ldr x6, [sp]`.
        let mut seven = musl.clone();
        seven.insert(9, 0xF940_03E6);
        assert_eq!(cancellable_syscalls(&bytes(&seven), VA), [(VA, VA + 44)]);

        // What only resembles it: the flag through another register, a branch on another
        // register, an addition among the moves, another system call number, no return.
        for (what, at, word) in [
            ("ldr w0, [x1]", 0, 0xB940_0020u32),
            ("cbnz w1", 1, 0x3500_0141),
            ("add x0, x0, #1", 4, 0x9100_0400),
            ("svc #1", 9, 0xD400_0021),
            ("no ret", 10, 0xD503_201F),
        ] {
            let mut words = musl.clone();
            words[at] = word;
            assert!(
                cancellable_syscalls(&bytes(&words), VA).is_empty(),
                "{what}"
            );
        }
        // The flag is looked at and nothing is moved, and a text that ends in the middle.
        let no_moves = [&musl[..2], &musl[9..]].concat();
        assert!(cancellable_syscalls(&bytes(&no_moves), VA).is_empty());
        assert!(cancellable_syscalls(&bytes(&musl[..9]), VA).is_empty());
        assert!(cancellable_syscalls(&bytes(&musl)[..37], VA).is_empty());
    }

    fn capstone_for_tests(detail: bool) -> Capstone {
        let mut cs = Capstone::new()
            .arm64()
            .mode(arch::arm64::ArchMode::Arm)
            .detail(detail)
            .build()
            .expect("capstone");
        cs.set_skipdata(true).expect("skipdata");
        cs
    }

    /// A fixed pseudo-random sequence.
    fn xorshift(seed: u64) -> impl FnMut() -> u32 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 16) as u32
        }
    }

    /// The sweep reads the target of a branch from the word itself. Capstone's operand
    /// details, from which the targets used to be taken, say the same for every form of
    /// branch: random operands, at a low, an ordinary and a high address.
    #[test]
    fn a_branch_target_read_from_the_word_is_the_one_capstone_names() {
        use capstone::arch::arm64::Arm64OperandType;
        let cs = capstone_for_tests(true);
        // (fixed bits, bits that are operands, mnemonic or its prefix)
        let forms: [(u32, u32, &str); 8] = [
            (0x1400_0000, 0x03FF_FFFF, "b"),
            (0x9400_0000, 0x03FF_FFFF, "bl"),
            (0x5400_0000, 0x00FF_FFEF, "b."),
            (0x5400_0010, 0x00FF_FFEF, "bc."),
            (0x3400_0000, 0x80FF_FFFF, "cbz"),
            (0x3500_0000, 0x80FF_FFFF, "cbnz"),
            (0x3600_0000, 0x80FF_FFFF, "tbz"),
            (0x3700_0000, 0x80FF_FFFF, "tbnz"),
        ];
        let mut next = xorshift(0x9E37_79B9_7F4A_7C15);
        let mut checked = [0usize; 8];
        for va in [0x1000u64, 0x40_1000, 0x7FFF_F7C0_0000] {
            for _ in 0..2000 {
                for (form, &(fixed, operands, mnemonic)) in forms.iter().enumerate() {
                    let word = fixed | (next() & operands);
                    let insns = cs.disasm_all(&word.to_le_bytes(), va).expect("decode");
                    let insn = insns.iter().next().expect("one entry");
                    let kind = WordKind::of(insn);
                    if kind == WordKind::NotCode {
                        // A form this capstone does not know is no branch for the sweep.
                        continue;
                    }
                    assert!(
                        insn.mnemonic().is_some_and(|m| m.starts_with(mnemonic)),
                        "0x{word:08x} is {:?}",
                        insn.mnemonic()
                    );
                    let detail = cs.insn_detail(insn).expect("detail");
                    let immediates: Vec<u64> = detail
                        .arch_detail()
                        .arm64()
                        .expect("arm64")
                        .operands()
                        .filter_map(|op| match op.op_type {
                            Arm64OperandType::Imm(value) => Some(value as u64),
                            _ => None,
                        })
                        .collect();
                    // The target is the last immediate (a test-bit branch has the number
                    // of the bit in front of it).
                    assert_eq!(
                        branch_target(word, va),
                        immediates.last().copied(),
                        "0x{word:08x} at 0x{va:x}: {:?} {:?}",
                        insn.mnemonic(),
                        insn.op_str()
                    );
                    checked[form] += 1;
                }
            }
        }
        // Every form but the ARMv8.8 one is known to any capstone.
        for (form, &n) in checked.iter().enumerate() {
            assert!(n == 6000 || form == 3, "form {form}: {n} checked");
        }

        // No other word has a target: the branches through a register, and no branches.
        for word in [
            0xD61F_0200u32, // br x16
            0xD63F_0200,    // blr x16
            0xD65F_03C0,    // ret
            0xD69F_03E0,    // eret
            0xD503_201F,    // nop
            0x9000_0010,    // adrp x16, 0
            0x1000_0010,    // adr x16, 0
            0x5800_0050,    // ldr x16, <literal>
            0xF940_0211,    // ldr x17, [x16]
            0x0000_0000,    // udf #0
        ] {
            assert_eq!(branch_target(word, 0x40_1000), None, "0x{word:08x}");
        }
    }

    /// The text is decoded in pieces. A word is of the same kind as when it is decoded
    /// alone, wherever the pieces end: a jump through a table whose three instructions lie
    /// on both sides of a boundary, words that are no instructions, and bytes behind the
    /// last whole word.
    #[test]
    fn the_sweep_in_pieces_sees_what_a_sweep_of_single_words_sees() {
        let cs = capstone_for_tests(false);
        let mut next = xorshift(0x2545_F491_4F6C_DD1D);
        // Two pieces and a bit: random words (many of them are no instructions) among
        // instructions of every kind the sweep tells apart.
        let known = [
            0xD503_201Fu32, // nop
            0x1400_0010,    // b
            0x9400_0010,    // bl
            0xD61F_0200,    // br x16
            0xD63F_0200,    // blr x16
            0xD65F_03C0,    // ret
            0xD69F_03E0,    // eret
            0x5400_0041,    // b.ne
            0xB400_0040,    // cbz x0
            0x3600_0040,    // tbz w0, #0
            0x9000_0010,    // adrp x16
            0xF940_0211,    // ldr x17, [x16]
            0x0000_0000,    // udf
            0xFFFF_FFFF,    // nothing
        ];
        let mut text_words: Vec<u32> = (0..SWEEP_CHUNK_WORDS * 2 + 77)
            .map(|i| {
                if i % 3 == 0 {
                    next()
                } else {
                    known[next() as usize % known.len()]
                }
            })
            .collect();
        let boundary = SWEEP_CHUNK_WORDS;
        text_words[boundary - 1] = 0x9000_0010; // adrp x16, 0
        text_words[boundary] = 0xF940_0211; // ldr x17, [x16]
        text_words[boundary + 1] = 0xD61F_0220; // br x17
        let mut text: Vec<u8> = text_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        text.extend_from_slice(&[0x1F, 0x20, 0x03]); // three bytes of a fourth

        let kinds = sweep_words(&cs, &text).expect("sweep");
        assert_eq!(kinds.len(), text_words.len());
        assert_eq!(
            kinds[boundary - 1..boundary + 2],
            [WordKind::Adrp, WordKind::Ldr, WordKind::Br]
        );
        let mut seen = std::collections::HashSet::new();
        for (i, &word) in text_words.iter().enumerate() {
            let va = 0x40_1000 + i as u64 * 4;
            let insns = cs.disasm_all(&word.to_le_bytes(), va).expect("decode");
            let alone = insns.iter().next().map_or(WordKind::NotCode, WordKind::of);
            assert_eq!(kinds[i], alone, "word {i}: 0x{word:08x}");
            seen.insert(format!("{alone:?}"));
        }
        // Every kind occurred.
        assert_eq!(seen.len(), 11, "{seen:?}");

        // Nothing to sweep: no words.
        assert!(sweep_words(&cs, &[]).expect("sweep").is_empty());
        assert!(sweep_words(&cs, &[0x1F, 0x20]).expect("sweep").is_empty());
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
    fn what_makes_a_trampoline_of_a_repeated_piece_is_read_from_the_word() {
        // Assembled with llvm-mc.
        let jumps = [
            0xD61F_0200u32, // br x16
            0xD61F_0220,    // br x17
            0xD61F_0A1F,    // braaz x16
            0xD61F_0E1F,    // brabz x16
            0xD71F_0A11,    // braa x16, x17
            0xD71F_0E11,    // brab x16, x17
        ];
        let pc_relative = [
            0x1001_FFD1u32, // adr x17, . + 16376
            0x10FE_0010,    // adr x16, . - 16384
            0x9000_0009,    // adrp x9, .
            0x5800_0040,    // ldr x0, . + 8
            0x1800_0040,    // ldr w0, . + 8
            0x9800_0040,    // ldrsw x0, . + 8
            0x5C00_0040,    // ldr d0, . + 8
        ];
        let others = [
            0xD63F_0200u32, // blr x16
            0xD63F_0A1F,    // blraaz x16
            0xD65F_03C0,    // ret
            0xD65F_0BFF,    // retaa
            0x1400_0002,    // b . + 8
            0xF940_0231,    // ldr x17, [x17]
            0xA940_4211,    // ldp x17, x16, [x16]
            0x9100_0400,    // add x0, x0, #1
            0xD503_201F,    // nop
            0x0000_0000,    // udf #0
        ];
        for w in jumps {
            assert!(is_indirect_jump(w) && !is_pc_relative(w), "{w:#010x}");
        }
        for w in pc_relative {
            assert!(is_pc_relative(w) && !is_indirect_jump(w), "{w:#010x}");
        }
        for w in others {
            assert!(!is_indirect_jump(w) && !is_pc_relative(w), "{w:#010x}");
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

    /// What holds an address in a Go program, and in the runtime of .NET.
    const GO: FaultsInPlace = FaultsInPlace {
        goroutine: true,
        frame: false,
    };
    const DOTNET: FaultsInPlace = FaultsInPlace {
        goroutine: false,
        frame: true,
    };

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
            assert!(may_fault(word, GO), "{what}");
            assert!(may_fault(word, DOTNET), "{what}");
        }
        // x28 is the running goroutine in a Go program, and a register like the others in
        // other code.
        let through_x28 = 0xF940_0B90u32; // ldr x16, [x28, #16]
        assert!(!may_fault(through_x28, GO));
        assert!(may_fault(through_x28, DOTNET));
        for (word, what) in [
            (0xF940_07E0u32, "ldr x0, [sp, #8]"),
            (0xF85F_83FD, "ldur x29, [sp, #-8]"),
            (0xA941_07A0, "ldp x0, x1, [x29, #16]"),
            (0x5800_0101, "ldr x1, <literal>"),
            (0x9100_0400, "add x0, x0, #1"),
            (0xD65F_03C0, "ret"),
            (0x9000_0002, "adrp x2, <page>"),
            (0xD63F_0020, "blr x1"),
        ] {
            assert!(!may_fault(word, GO), "{what}");
            assert!(!may_fault(word, DOTNET), "{what}");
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
            data_ranges(&mapping, 0x40),
            Ranges::new(vec![(0x10, 0x18), (0x20, 0x30)])
        );
        let open = [(0x10, true)];
        assert_eq!(data_ranges(&open, 0x40), Ranges::new(vec![(0x10, 0x40)]));
        assert_eq!(data_ranges(&[], 0x40), Ranges::default());
    }
}
