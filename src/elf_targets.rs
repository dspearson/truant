//! Places in an ELF image that can be entered other than by falling through.
//!
//! The linear sweep in [`crate::x86_blocks`] sees direct branches. This module adds what
//! the instruction stream does not show:
//!
//! * symbols,
//! * function starts and exception **landing pads** from `.eh_frame` and the LSDA
//!   (`.gcc_except_table`) that the unwinder resumes execution at,
//! * code pointers stored in data: relocation addends (PIE and shared objects), the words
//!   that the packed relative relocations name ([`packed_relocations`]), and, for non-PIE
//!   executables, the pointer-sized words of the loaded file that are no code
//!   ([`words_of_data`]).
//!
//! Every reader is bounds checked and treats malformed data as "no information": a
//! missing target only means a block is not instrumented, never a crash.

use std::collections::{BTreeSet, HashMap};

use goblin::elf::Elf;
use goblin::elf::header::ET_EXEC;
use goblin::elf::program_header::{PF_X, PT_LOAD};
use goblin::elf::sym::{STT_FUNC, STT_GNU_IFUNC, STT_NOTYPE};

use crate::elf::ElfContext;
use crate::ranges::Ranges;
use crate::x86_blocks::{ImageView, TextRegion};

const R_X86_64_64: u32 = 1;
const R_X86_64_GLOB_DAT: u32 = 6;
const R_X86_64_RELATIVE: u32 = 8;
const R_X86_64_IRELATIVE: u32 = 37;

/// The size in bytes and the address of the table of packed relative relocations, in the
/// dynamic section.
const DT_RELRSZ: u64 = 35;
const DT_RELR: u64 = 36;

/// One loadable segment's file-backed part.
#[derive(Debug, Clone, Copy)]
struct Load {
    vaddr: u64,
    offset: u64,
    filesz: u64,
    flags: u32,
}

/// The loaded image of an ELF file, for reading data by virtual address.
pub struct ElfImage<'a> {
    data: &'a [u8],
    loads: Vec<Load>,
}

impl<'a> ElfImage<'a> {
    pub fn new(elf: &Elf, data: &'a [u8]) -> Self {
        let loads = elf
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == PT_LOAD)
            .map(|ph| Load {
                vaddr: ph.p_vaddr,
                offset: ph.p_offset,
                filesz: ph.p_filesz,
                flags: ph.p_flags,
            })
            .collect();
        Self { data, loads }
    }
}

impl ImageView for ElfImage<'_> {
    fn slice_from(&self, va: u64) -> Option<&[u8]> {
        for l in &self.loads {
            if va >= l.vaddr && va - l.vaddr < l.filesz {
                let start = usize::try_from(l.offset.checked_add(va - l.vaddr)?).ok()?;
                let end = usize::try_from(l.offset.checked_add(l.filesz)?)
                    .ok()?
                    .min(self.data.len());
                return self.data.get(start..end);
            }
        }
        None
    }
}

/// What this module found.
#[derive(Default)]
pub struct ElfHints {
    /// Addresses in the text that may be entered indirectly.
    pub seeds: BTreeSet<u64>,
    /// Those of the seeds that are code for certain: the entry point, what a symbol or an
    /// unwind table names as a function, and landing pads. The others are addresses that
    /// the data of the file holds (a pointer, a relocation, a word that happens to equal
    /// an address of the text) and symbols without a type: mostly functions, but a table
    /// in the text has a symbol and pointers to it as well.
    pub certain: BTreeSet<u64>,
    /// Known function entry points, for sizing tainted functions.
    pub function_starts: BTreeSet<u64>,
    /// The ranges of the text that the file names as functions (see
    /// [`named_function_ranges`]).
    pub function_ranges: Vec<(u64, u64)>,
    /// The places in the text that something refers to which is no code: the entry point,
    /// what a relocation or a word of data points at, what the dynamic symbol table
    /// exports, and the functions of a Go program. A function start among them is a
    /// function of its own; one that is not, and that nothing calls, may be a part of
    /// another function ([`crate::x86_blocks::tainted_ranges`]).
    pub referenced: BTreeSet<u64>,
    pub stats: HintStats,
}

#[derive(Default, Debug)]
pub struct HintStats {
    pub symbols: usize,
    pub fde_starts: usize,
    /// Functions that only the function table of a Go program names.
    pub go_functions: usize,
    pub landing_pads: usize,
    pub reloc_pointers: usize,
    pub data_pointers: usize,
}

/// An executable section of the file besides the text the rewrite works on.
#[derive(Debug, Clone)]
pub struct OtherCode {
    pub name: String,
    pub region: TextRegion,
}

/// Where `elf` has code at all, as `[start, end)`: every section that is loaded and may be
/// run, the text and the PLT among them.
pub fn executable_sections(elf: &Elf) -> Vec<(u64, u64)> {
    use goblin::elf::section_header::{SHF_ALLOC, SHF_EXECINSTR};
    let flags = u64::from(SHF_ALLOC | SHF_EXECINSTR);
    elf.section_headers
        .iter()
        .filter(|sh| sh.sh_flags & flags == flags)
        .filter_map(|sh| Some((sh.sh_addr, sh.sh_addr.checked_add(sh.sh_size)?)))
        .collect()
}

/// The sections of `elf` that hold code, besides `text` and the PLT (whose stubs go
/// through the GOT and enter nothing but the starts of functions).
///
/// Such code is not instrumented. It matters all the same: the cold parts of functions
/// that BOLT, or a link with `-z keep-text-section-prefix`, puts into sections of their
/// own jump back into the middle of the functions in the text.
pub fn other_code_sections(
    ctx: &ElfContext,
    elf: &Elf,
    data: &[u8],
    text: &TextRegion,
) -> Vec<OtherCode> {
    use goblin::elf::section_header::{SHF_ALLOC, SHF_EXECINSTR, SHT_PROGBITS};
    let mut out = Vec::new();
    for sh in &elf.section_headers {
        let flags = u64::from(SHF_ALLOC | SHF_EXECINSTR);
        if sh.sh_type != SHT_PROGBITS || sh.sh_flags & flags != flags || sh.sh_size == 0 {
            continue;
        }
        let (Ok(file_offset), Ok(size)) =
            (usize::try_from(sh.sh_offset), usize::try_from(sh.sh_size))
        else {
            continue;
        };
        let region = TextRegion {
            va: sh.sh_addr,
            file_offset,
            size,
        };
        let in_file = file_offset
            .checked_add(size)
            .is_some_and(|end| end <= data.len());
        let overlaps_text = region.va < text.end() && text.va < region.end();
        let is_plt = ctx
            .plt_ranges
            .iter()
            .any(|plt| region.va < plt.va.saturating_add(plt.size) && plt.va < region.end());
        if !in_file || sh.sh_addr.checked_add(sh.sh_size).is_none() || overlaps_text || is_plt {
            continue;
        }
        let name = elf.shdr_strtab.get_at(sh.sh_name).unwrap_or("");
        // The start and the end of the functions the C runtime runs before and after the
        // program: a few instructions that every file has.
        if matches!(name, ".init" | ".fini") {
            continue;
        }
        out.push(OtherCode {
            name: name.to_string(),
            region,
        });
    }
    out
}

/// A restartable sequence of the file: its code is `[start, end)`, and `abort` is where
/// the kernel sends the thread when it does not let the sequence finish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestartableSequence {
    pub start: u64,
    pub end: u64,
    pub abort: u64,
}

impl RestartableSequence {
    /// The bytes that have to stay where they are, as `[from, to)` ranges:
    ///
    /// * the sequence;
    /// * the byte in front of it, which stands for the instruction it ends. That
    ///   instruction announces the sequence: it stores the address of the descriptor. The
    ///   kernel takes the announcement back when it interrupts the thread outside the
    ///   sequence, so nothing may run between the two. Displaced, the store would be
    ///   followed by the jump back to the sequence;
    /// * the signature in front of the abort handler, which the kernel compares before it
    ///   sends the thread there.
    pub fn kept_as_they_are(&self) -> [(u64, u64); 2] {
        [
            (self.start.saturating_sub(1), self.end),
            (self.abort.saturating_sub(4), self.abort),
        ]
    }
}

/// The restartable sequences of the file (`rseq(2)`), from the descriptors in its
/// `__rseq_cs` section, which is where librseq, the kernel's own examples and tcmalloc put
/// them.
///
/// A restartable sequence is a short stretch of code that the kernel restarts at its abort
/// handler when the thread is preempted, migrated or gets a signal while its program
/// counter is inside the stretch: per-CPU data is updated that way without a lock. The
/// stretch is named by address in a descriptor, and the kernel takes the abort handler
/// only if the four bytes in front of it are a signature that the thread has registered.
///
/// Neither survives a patch. An instruction that is moved to a trampoline runs outside the
/// stretch, where the kernel no longer restarts anything: the sequence then finishes with
/// data that is stale. And the signature, which the linear sweep takes for an instruction
/// like every other, must not be overwritten: the kernel ends the program at the first
/// abort when it is not there.
pub fn restartable_sequences(elf: &Elf, data: &[u8]) -> Vec<RestartableSequence> {
    use goblin::elf::header::{EM_AARCH64, EM_X86_64};
    use goblin::elf::section_header::SHT_PROGBITS;
    const R_AARCH64_RELATIVE: u32 = 1027;
    let relative = match elf.header.e_machine {
        EM_X86_64 => R_X86_64_RELATIVE,
        EM_AARCH64 => R_AARCH64_RELATIVE,
        _ => return Vec::new(),
    };

    let mut sequences = Vec::new();
    for sh in &elf.section_headers {
        if sh.sh_type != SHT_PROGBITS || elf.shdr_strtab.get_at(sh.sh_name) != Some("__rseq_cs") {
            continue;
        }
        let Some(bytes) = section_bytes(data, sh.sh_offset, sh.sh_size) else {
            continue;
        };
        // In a position-independent file the addresses are filled in when it is loaded.
        // The relocation has the address then; the word in the file need not.
        let section = sh.sh_addr..sh.sh_addr.saturating_add(sh.sh_size);
        let relocated: HashMap<u64, u64> = elf
            .dynrelas
            .iter()
            .filter(|r| r.r_type == relative && section.contains(&r.r_offset))
            .map(|r| (r.r_offset, r.r_addend.unwrap_or(0) as u64))
            .collect();
        sequences.extend(described_sequences(sh.sh_addr, bytes, &relocated));
    }
    sequences
}

/// The sequences that the descriptors in `bytes` describe, a `__rseq_cs` section loaded at
/// `section_va`. A descriptor is 32 bytes: version and flags (4 bytes each), the start of
/// the sequence, its length, and its abort handler. `relocated` has the addresses that
/// are filled in at load time, by the address of the word they go to.
fn described_sequences(
    section_va: u64,
    bytes: &[u8],
    relocated: &HashMap<u64, u64>,
) -> Vec<RestartableSequence> {
    const DESCRIPTOR: usize = 32;
    let mut sequences = Vec::new();
    for (i, descriptor) in bytes.as_chunks::<DESCRIPTOR>().0.iter().enumerate() {
        let at = section_va.saturating_add((i * DESCRIPTOR) as u64);
        let in_file = |field: usize| {
            u64::from_le_bytes(descriptor[field..field + 8].try_into().expect("8 bytes"))
        };
        let address = |field: usize| {
            relocated
                .get(&at.saturating_add(field as u64))
                .copied()
                .unwrap_or_else(|| in_file(field))
        };
        let (start, len, abort) = (address(8), in_file(16), address(24));
        if let Some(end) = start.checked_add(len).filter(|_| len > 0) {
            sequences.push(RestartableSequence { start, end, abort });
        }
    }
    sequences
}

/// The places in the code `[text_va, text_end)` that the loader writes to when it loads
/// the file, as `[start, end)`: the fields of the dynamic relocations that lie there
/// (text relocations, the `DT_TEXTREL` mark).
///
/// Code that is not position-independent has addresses in its instructions
/// (`movabs $table, %rdx`; on AArch64 in the literal pools between its functions). A
/// library or a position-independent program made of such code lets the loader put the
/// real address into every one of them. Such an instruction has to stay where it is: its
/// copy in a trampoline would keep the address the file was linked for, and the loader
/// would write the real one over the patch that stands in its place.
pub fn relocated_by_the_loader(
    elf: &Elf,
    data: &[u8],
    text_va: u64,
    text_end: u64,
) -> Vec<(u64, u64)> {
    /// The widest field a relocation of the two machines has.
    const FIELD: u64 = 8;
    let mut fields: Vec<u64> = elf
        .dynrelas
        .iter()
        .chain(elf.dynrels.iter())
        .chain(elf.pltrelocs.iter())
        .map(|reloc| reloc.r_offset)
        .collect();
    // A linker that packs relative relocations packs those of the code with the others.
    let image = ElfImage::new(elf, data);
    if let Some(table) = packed_relocations(elf, &image) {
        unpack_relocations(table, |word| fields.push(word));
    }
    fields
        .into_iter()
        .map(|field| (field, field.saturating_add(FIELD)))
        .filter(|&(start, end)| start < text_end && text_va < end)
        .collect()
}

/// The table of packed relative relocations of `elf` (`DT_RELR`), if it has one.
///
/// A position-independent file has a relocation for every pointer in its data, and most
/// of them are relative: the loader adds the address at which it loaded the file. A
/// linker can pack those into a table of their own (`-z pack-relative-relocs`), which is
/// a fraction of the size: the C library is linked so, and so is most of Android and of
/// ChromeOS. `Elf::dynrelas` does not have them. The table says which words are
/// relocated, and what the loader adds to is in the word itself
/// ([`unpack_relocations`]).
fn packed_relocations<'a>(elf: &Elf, image: &'a ElfImage) -> Option<&'a [u8]> {
    let dynamic = elf.dynamic.as_ref()?;
    let value = |tag: u64| {
        let entry = dynamic.dyns.iter().find(|entry| entry.d_tag == tag)?;
        Some(entry.d_val)
    };
    let table = image.slice_from(value(DT_RELR)?)?;
    let size = usize::try_from(value(DT_RELRSZ)?).ok()?;
    Some(&table[..size.min(table.len())])
}

/// Calls `relocated` with the address of every word that `table` names, a table of packed
/// relative relocations of a 64-bit file.
///
/// The table is a row of 64-bit entries. An even entry is the address of a word. An odd
/// entry stands for the 63 words behind the last one that was spoken of: bit `n` of it,
/// from 1, says that the `n`th of them is relocated; and the odd entry behind it goes on
/// with the 63 words after those. An odd entry with no address in front of it says
/// nothing, and neither does a word behind the end of the address space.
fn unpack_relocations(table: &[u8], mut relocated: impl FnMut(u64)) {
    const WORD: u64 = 8;
    // Where the words begin that the next odd entry stands for.
    let mut behind: Option<u64> = None;
    for entry in table.as_chunks::<8>().0 {
        let entry = u64::from_le_bytes(*entry);
        if entry & 1 == 0 {
            relocated(entry);
            behind = entry.checked_add(WORD);
            continue;
        }
        let Some(first) = behind else {
            continue;
        };
        for n in (1..64u64).filter(|n| entry >> n & 1 == 1) {
            if let Some(word) = first.checked_add((n - 1) * WORD) {
                relocated(word);
            }
        }
        behind = first.checked_add(63 * WORD);
    }
}

/// The cancellable system call of a C library that the file contains, as `[start, end)`,
/// from the symbols that mark it: musl's `__cp_begin` and `__cp_end`, and glibc's
/// `__syscall_cancel_arch_start` and `__syscall_cancel_arch_end` (2.41 and later). A
/// stripped file has no such symbols; `x86_blocks::cancellable_syscalls` and its AArch64
/// counterpart know the code by its shape, and tell what it is and why it has to stay
/// where it is.
pub fn cancellable_syscalls(elf: &Elf) -> Vec<(u64, u64)> {
    const MARKS: [(&str, &str); 2] = [
        ("__cp_begin", "__cp_end"),
        ("__syscall_cancel_arch_start", "__syscall_cancel_arch_end"),
    ];
    // The routine is a dozen instructions. Marks that are further apart are not its marks.
    const LONGEST: u64 = 256;
    let mut found = [(None, None); 2];
    for sym in elf.syms.iter().filter(|sym| sym.st_shndx != 0) {
        let Some(name) = elf.strtab.get_at(sym.st_name) else {
            continue;
        };
        for (marks, found) in MARKS.iter().zip(&mut found) {
            if name == marks.0 {
                found.0 = Some(sym.st_value);
            } else if name == marks.1 {
                found.1 = Some(sym.st_value);
            }
        }
    }
    found
        .into_iter()
        .filter_map(|(start, end)| Some((start?, end?)))
        .filter(|&(start, end)| start < end && end - start <= LONGEST)
        .collect()
}

/// The tracing probes of the file (SDT probes, USDT), from the notes of its
/// `.note.stapsdt` section: the address of each.
///
/// A probe is a NOP in the code and a note that says where it is. `perf`, bpftrace and
/// SystemTap put a breakpoint over the NOP while somebody traces the program. The address
/// therefore has to stay the first byte of an instruction: a breakpoint that is written
/// into the middle of a patch changes where its jump goes.
pub fn tracing_probes(elf: &Elf, data: &[u8]) -> Vec<u64> {
    use goblin::elf::section_header::SHT_NOTE;
    let named = |name: &str| {
        elf.section_headers
            .iter()
            .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(name))
    };
    let Some(bytes) = named(".note.stapsdt")
        .filter(|sh| sh.sh_type == SHT_NOTE)
        .and_then(|sh| section_bytes(data, sh.sh_offset, sh.sh_size))
    else {
        return Vec::new();
    };
    described_probes(bytes, named(".stapsdt.base").map(|sh| sh.sh_addr))
}

/// The addresses in the probe notes `notes`. A note says where its probe is and where the
/// section `.stapsdt.base` was when it was written; `base` is where that section is now.
/// A tool that moves the code of a finished file (prelink) leaves the notes as they are,
/// and the difference of the two puts the address right.
fn described_probes(notes: &[u8], base: Option<u64>) -> Vec<u64> {
    const NT_STAPSDT: usize = 3;
    let word = |at: usize| {
        let bytes = notes.get(at..at.checked_add(4)?)?;
        Some(u32::from_le_bytes(bytes.try_into().expect("4 bytes")) as usize)
    };
    let mut probes = Vec::new();
    let mut at = 0usize;
    // A note: the lengths of its name and of its description, its type, then the two,
    // each padded to four bytes.
    while let (Some(name_len), Some(desc_len), Some(kind)) = (
        word(at),
        at.checked_add(4).and_then(word),
        at.checked_add(8).and_then(word),
    ) {
        let Some((name_at, desc_at, next)) = (|| {
            let name_at = at.checked_add(12)?;
            let desc_at = name_at.checked_add(name_len.checked_next_multiple_of(4)?)?;
            let next = desc_at.checked_add(desc_len.checked_next_multiple_of(4)?)?;
            Some((name_at, desc_at, next))
        })() else {
            break;
        };
        let name = notes.get(name_at..name_at.saturating_add(name_len));
        let desc = notes.get(desc_at..desc_at.saturating_add(desc_len));
        // The description: the address of the probe, the address of the base section, the
        // address of a counter (or zero), then the names and the arguments as text.
        if kind == NT_STAPSDT
            && name == Some(b"stapsdt\0")
            && let Some(desc) = desc
            && let Some((addresses, _)) = desc.split_first_chunk::<16>()
        {
            let field =
                |i: usize| u64::from_le_bytes(addresses[i..i + 8].try_into().expect("8 bytes"));
            let (probe, written_base) = (field(0), field(8));
            probes.push(match base {
                Some(base) if written_base != 0 => {
                    probe.wrapping_add(base.wrapping_sub(written_base))
                }
                _ => probe,
            });
        }
        at = next;
    }
    probes
}

/// Gather indirect-entry hints for the text region of `elf`.
pub fn collect(
    ctx: &ElfContext,
    elf: &Elf,
    data: &[u8],
    image: &ElfImage,
    text: &TextRegion,
) -> ElfHints {
    collect_each(ctx, elf, data, image, std::slice::from_ref(text))
        .pop()
        .unwrap_or_default()
}

/// [`collect`] for several regions of one file, in their order. The unwind tables are
/// read once.
pub fn collect_each(
    ctx: &ElfContext,
    elf: &Elf,
    data: &[u8],
    image: &ElfImage,
    regions: &[TextRegion],
) -> Vec<ElfHints> {
    let unwind = unwind_functions(elf, data, image);
    regions
        .iter()
        .map(|text| collect_in(ctx, elf, data, image, text, &unwind))
        .collect()
}

fn collect_in(
    ctx: &ElfContext,
    elf: &Elf,
    data: &[u8],
    image: &ElfImage,
    text: &TextRegion,
    unwind: &UnwindInfo,
) -> ElfHints {
    let mut hints = ElfHints::default();
    let add_seed =
        |hints: &mut ElfHints, va: u64| -> bool { text.contains(va) && hints.seeds.insert(va) };

    // Entry point.
    if add_seed(&mut hints, ctx.entry_point) {
        hints.certain.insert(ctx.entry_point);
        hints.referenced.insert(ctx.entry_point);
    }

    // Symbols. What the dynamic table has is there for other files to refer to.
    let exported = elf
        .dynsyms
        .iter()
        .filter(|sym| sym.st_shndx != 0 && text.contains(sym.st_value));
    hints.referenced.extend(exported.map(|sym| sym.st_value));
    for sym in elf.syms.iter().chain(elf.dynsyms.iter()) {
        if sym.st_shndx == 0 || !text.contains(sym.st_value) {
            continue;
        }
        match sym.st_type() {
            STT_FUNC | STT_GNU_IFUNC => {
                hints.function_starts.insert(sym.st_value);
                hints.certain.insert(sym.st_value);
                if add_seed(&mut hints, sym.st_value) {
                    hints.stats.symbols += 1;
                }
            }
            STT_NOTYPE if add_seed(&mut hints, sym.st_value) => {
                hints.stats.symbols += 1;
            }
            _ => {}
        }
    }

    // The functions of a Go program, from the table that its runtime goes by.
    let go = go_functions(elf, data, image, (text.va, text.end()));
    for &(start, _end) in &go {
        hints.function_starts.insert(start);
        hints.certain.insert(start);
        // (A function of that table is one: the runtime finds it there, whether the
        // code of the file refers to it or not.)
        hints.referenced.insert(start);
        if add_seed(&mut hints, start) {
            hints.stats.go_functions += 1;
        }
    }

    // Function starts and landing pads from the unwind tables.
    hints.function_ranges = function_ranges(elf, unwind, &go, (text.va, text.end()));
    for &(start, _end) in &unwind.functions {
        if text.contains(start) {
            hints.function_starts.insert(start);
            hints.certain.insert(start);
            if add_seed(&mut hints, start) {
                hints.stats.fde_starts += 1;
            }
        }
    }
    // The record of a signal frame names code, but not where its routine begins (see
    // `UnwindInfo::signal_frames`). Its start is a place that no patch reaches over, like
    // the start of any record, and nothing more: the code is not followed from there, and
    // no function is taken to begin there.
    for &(start, _end) in &unwind.signal_frames {
        if add_seed(&mut hints, start) {
            hints.stats.fde_starts += 1;
        }
    }
    for &pad in &unwind.landing_pads {
        if text.contains(pad) {
            hints.certain.insert(pad);
        }
        if add_seed(&mut hints, pad) {
            hints.stats.landing_pads += 1;
        }
    }

    // Code pointers named by relocations (PIE, shared objects, static-PIE). Those of the
    // PLT are read as well: the relocation of a function that is chosen when the program
    // starts (an IFUNC) names the routine that chooses, which the loader calls, and it
    // stands there when the function is called through the PLT.
    for r in elf.dynrelas.iter().chain(elf.pltrelocs.iter()) {
        let addend = r.r_addend.unwrap_or(0) as u64;
        let target = match r.r_type {
            R_X86_64_RELATIVE | R_X86_64_IRELATIVE => Some(addend),
            R_X86_64_64 | R_X86_64_GLOB_DAT => elf
                .dynsyms
                .get(r.r_sym)
                .filter(|s| s.st_shndx != 0)
                .map(|s| s.st_value.wrapping_add(addend)),
            _ => None,
        };
        if let Some(t) = target.filter(|&t| text.contains(t)) {
            hints.referenced.insert(t);
            if add_seed(&mut hints, t) {
                hints.stats.reloc_pointers += 1;
            }
        }
    }
    // And by the relative relocations that the linker has packed: what the loader adds to
    // is the word in the file.
    if let Some(table) = packed_relocations(elf, image) {
        unpack_relocations(table, |word| {
            let target = image
                .read(word, 8)
                .map(|bytes| u64::from_le_bytes(bytes.try_into().expect("8 bytes")));
            if let Some(target) = target.filter(|&target| text.contains(target)) {
                hints.referenced.insert(target);
                if add_seed(&mut hints, target) {
                    hints.stats.reloc_pointers += 1;
                }
            }
        });
    }

    // Non-PIE executables keep absolute code pointers directly in their data.
    if elf.header.e_type == ET_EXEC {
        let code = Ranges::new(executable_sections(elf));
        words_of_data(&image.loads, data, &code, |word| {
            if text.contains(word) {
                hints.referenced.insert(word);
            }
            if add_seed(&mut hints, word) {
                hints.stats.data_pointers += 1;
            }
        });
    }

    hints
}

/// The parts of functions that the names of `elf` tell, in the sections `code` of it:
/// `(start of the part, start of the function)` for every symbol that is named as a part
/// of `f` ([`name_of_the_whole`]: `f.cold`, `f.cold.N` and `f.warm`, which is what GCC,
/// LLVM and BOLT call the parts that seldom run, and the parts that LLVM makes of
/// basic-block sections) and every symbol `f`. The part and the function need not lie in
/// one section.
/// (Two functions of a file can have one name, when they are local to two of its sources:
/// the part is taken for a part of each, which costs a little and risks nothing.)
pub fn parts_by_name(elf: &Elf, code: &[TextRegion]) -> Vec<(u64, u64)> {
    let mut named: HashMap<&str, Vec<u64>> = HashMap::new();
    for sym in elf.syms.iter() {
        if sym.st_shndx != 0
            && code.iter().any(|region| region.contains(sym.st_value))
            && let Some(name) = elf.strtab.get_at(sym.st_name)
        {
            named.entry(name).or_default().push(sym.st_value);
        }
    }
    let mut parts = Vec::new();
    for (name, starts) in &named {
        let Some(whole) = name_of_the_whole(name) else {
            continue;
        };
        for function in named.get(whole).into_iter().flatten() {
            parts.extend(starts.iter().map(|&part| (part, *function)));
        }
    }
    parts.sort_unstable();
    parts
}

/// The name of the function that the symbol `name` is a part of, if it is the name of a
/// part: `f` for `f.cold`, for `f.cold.7` and for `f.warm`; and for `f.__part.7` and
/// `f.eh`, which is what LLVM calls the parts of a function whose basic blocks it puts
/// into sections of their own (`-fbasic-block-sections`).
fn name_of_the_whole(name: &str) -> Option<&str> {
    for suffix in [".warm", ".eh"] {
        if let Some(whole) = name.strip_suffix(suffix) {
            return (!whole.is_empty()).then_some(whole);
        }
    }
    let numbered = |number: &str| number.bytes().all(|byte| byte.is_ascii_digit());
    if let Some((whole, number)) = name.rsplit_once(".__part.") {
        return (!whole.is_empty() && !number.is_empty() && numbered(number)).then_some(whole);
    }
    let (whole, number) = match name.rsplit_once(".cold") {
        Some((whole, "")) => (whole, ""),
        Some((whole, rest)) => (whole, rest.strip_prefix('.')?),
        None => return None,
    };
    (!whole.is_empty() && numbered(number)).then_some(whole)
}

/// Calls `found` with every 64-bit word of the data that `file` is loaded with: of each of
/// the segments `loads`, the words that lie at a multiple of eight in memory and in none
/// of the sections of `code`.
///
/// A pointer lies at a multiple of eight in memory, which need not be one from the start
/// of its segment. And data is not only what lies in a segment that cannot be run: a
/// linker that does not keep code and data apart (`-z noseparate-code`, and every linker
/// before that was an option) puts the data that is only read into the segment of the
/// code, in front of the code and behind it. There the sections say what is code.
fn words_of_data(loads: &[Load], file: &[u8], code: &Ranges, mut found: impl FnMut(u64)) {
    for load in loads {
        let Some(bytes) = section_bytes(file, load.offset, load.filesz) else {
            continue;
        };
        let skip = (load.vaddr.wrapping_neg() % 8) as usize;
        let first = load.vaddr.wrapping_add(skip as u64);
        let words = bytes.get(skip..).unwrap_or_default().as_chunks::<8>().0;
        for (i, word) in words.iter().enumerate() {
            let at = first.wrapping_add(i as u64 * 8);
            if load.flags & PF_X != 0 && code.overlaps(at, at.saturating_add(8)) {
                continue;
            }
            found(u64::from_le_bytes(*word));
        }
    }
}

/// The functions of `.eh_frame`: one address range for each FDE. A stripped file keeps
/// that section, as the program needs it at run time, so it says where the compiled
/// functions are when no symbol does.
fn unwind_functions(elf: &Elf, data: &[u8], image: &ElfImage) -> UnwindInfo {
    let mut unwind = UnwindInfo::default();
    if let Some(sh) = elf
        .section_headers
        .iter()
        .find(|s| elf.shdr_strtab.get_at(s.sh_name) == Some(".eh_frame"))
        && let Some(sec) = section_bytes(data, sh.sh_offset, sh.sh_size)
    {
        parse_eh_frame(sec, sh.sh_addr, image, &mut unwind);
    }
    unwind
}

/// The part of `range` inside `text`, if any.
fn clip(range: (u64, u64), text: (u64, u64)) -> Option<(u64, u64)> {
    let (start, end) = (range.0.max(text.0), range.1.min(text.1));
    (start < end).then_some((start, end))
}

/// The functions of a Go program in `text`, as `[start, end)` ranges, from the function
/// table that the Go linker writes for the runtime (see [`crate::go_functions`]). A
/// stripped Go program keeps the table, and has neither symbols nor unwind tables. Empty
/// if the file has no such table, or none that fits `text`.
///
/// Since Go 1.18 the table holds distances from the start of the Go text. Where that is,
/// the header of the table says up to Go 1.25. Later the module data of the runtime has
/// it, which begins with the address of the table; and it is the start of the section
/// that the text is in, unless the program was linked with C code by the system linker,
/// which puts its own code in front. Each of these is tried, and the first with which
/// the functions fit the text is taken: they lie in it in order and at multiples of
/// sixteen ([`crate::go_functions::functions`]), and what stands in front of most of
/// them is the padding that the Go linker puts between two functions
/// ([`go_padding_fits`]). (A start that is wrong by a multiple of the alignment would pass
/// without that.)
fn go_functions(elf: &Elf, data: &[u8], image: &ElfImage, text: (u64, u64)) -> Vec<(u64, u64)> {
    use crate::go_functions::{Entries, TEXT_IN_MODULE_DATA, entries, functions};
    let Some(section) = elf.section_headers.iter().find(|sh| {
        elf.shdr_strtab
            .get_at(sh.sh_name)
            .is_some_and(|name| name.ends_with(".gopclntab"))
    }) else {
        return Vec::new();
    };
    let Some(read) = section_bytes(data, section.sh_offset, section.sh_size).and_then(entries)
    else {
        return Vec::new();
    };
    let stored = match &read {
        Entries::Distances(_, stored) => *stored,
        Entries::Addresses(_) => return functions(&read, 0, text).unwrap_or_default(),
    };
    // The relocation that makes a pointer of a position-independent file.
    let relative = match elf.header.e_machine {
        goblin::elf::header::EM_AARCH64 => 1027,
        _ => R_X86_64_RELATIVE,
    };
    // What a pointer of the file at `va` points at: what a relocation puts there when the
    // file is loaded (a file that is position independent), else what the file has there.
    let pointer_at = |va: u64| {
        let relocated = elf
            .dynrelas
            .iter()
            .find(|r| r.r_offset == va && r.r_type == relative)
            .and_then(|r| r.r_addend)
            .map(|addend| addend as u64);
        relocated.or_else(|| {
            let bytes = image.slice_from(va)?.get(..8)?;
            Some(u64::from_le_bytes(bytes.try_into().ok()?))
        })
    };
    let symbol = elf
        .syms
        .iter()
        .find(|s| elf.strtab.get_at(s.st_name) == Some("runtime.text"))
        .map(|s| s.st_value);
    // The module data: wherever the data of the file has the address of the table.
    let table_va = section.sh_addr;
    let relocated_to_table = elf
        .dynrelas
        .iter()
        .filter(|r| r.r_type == relative && r.r_addend == Some(table_va as i64))
        .map(|r| r.r_offset);
    let holds_table = image
        .loads
        .iter()
        .filter(|load| load.flags & PF_X == 0)
        .flat_map(|load| {
            let bytes = section_bytes(data, load.offset, load.filesz).unwrap_or_default();
            // The words of the segment that lie at multiples of eight in memory.
            let skip = (load.vaddr.wrapping_neg() % 8) as usize;
            let words = bytes.get(skip..).unwrap_or_default().as_chunks::<8>().0;
            let first = load.vaddr.wrapping_add(skip as u64);
            words
                .iter()
                .enumerate()
                .filter(move |(_, word)| u64::from_le_bytes(**word) == table_va)
                .map(move |(i, _)| first.wrapping_add(i as u64 * 8))
        });
    let from_module_data = relocated_to_table
        .chain(holds_table)
        .filter_map(|module_data| pointer_at(module_data.checked_add(TEXT_IN_MODULE_DATA)?));
    let machine = elf.header.e_machine;
    let padding = go_padding_byte(machine);
    let behind_padding = |functions: &Vec<(u64, u64)>| {
        let padded = functions
            .iter()
            .skip(1)
            .filter(|&&(start, _)| {
                image
                    .slice_from(start - 1)
                    .is_some_and(|bytes| bytes.first() == Some(&padding))
            })
            .count();
        go_padding_fits(padded, functions.len().saturating_sub(1), machine)
    };
    stored
        .into_iter()
        .chain(symbol)
        .chain(from_module_data)
        .chain(std::iter::once(text.0))
        .filter_map(|text_start| functions(&read, text_start, text))
        .find(behind_padding)
        .unwrap_or_default()
}

/// The byte that the Go linker fills the room between two functions with: `int3` in a
/// program for x86-64, zeros elsewhere.
fn go_padding_byte(machine: u16) -> u8 {
    match machine {
        goblin::elf::header::EM_X86_64 => 0xCC,
        _ => 0,
    }
}

/// Whether the Go functions of a program for `machine` are where they are said to be, by
/// the padding in front of them: `padded` of the `followers` (every function but the
/// first) have the padding byte in front.
///
/// A function has no padding in front where the one before it ends at the alignment. In
/// a program for x86-64 that is one function in 32 (instructions of any length, functions
/// at multiples of 32): four in five must have it. In a program for AArch64 it is one in
/// four (instructions of four bytes, functions at multiples of 16; 1,371 of 1,781 were
/// counted in one program): one in two must have it, and four in five would turn every
/// such program away. A start of the text that is wrong puts hardly any function behind
/// padding, on either.
fn go_padding_fits(padded: usize, followers: usize, machine: u16) -> bool {
    let (share, of) = match machine {
        goblin::elf::header::EM_X86_64 => (4, 5),
        _ => (1, 2),
    };
    padded.saturating_mul(of) >= followers.saturating_mul(share)
}

/// The ranges of `text` that the file names as functions, from its function symbols, from
/// `unwind` and from the function table of a Go program (`go`). A symbol with a size
/// names that many bytes. A symbol without one (some hand-written assembly) names what
/// lies between it and the next function start.
fn function_ranges(
    elf: &Elf,
    unwind: &UnwindInfo,
    go: &[(u64, u64)],
    text: (u64, u64),
) -> Vec<(u64, u64)> {
    let symbols: Vec<(u64, u64)> = elf
        .syms
        .iter()
        .chain(elf.dynsyms.iter())
        .filter(|s| {
            s.st_shndx != 0
                && matches!(s.st_type(), STT_FUNC | STT_GNU_IFUNC)
                && s.st_value >= text.0
                && s.st_value < text.1
        })
        .map(|s| (s.st_value, s.st_size))
        .collect();
    let starts: BTreeSet<u64> = symbols
        .iter()
        .map(|&(start, _)| start)
        .chain(unwind.functions.iter().map(|&(start, _)| start))
        .collect();
    symbols
        .iter()
        .map(|&(start, size)| {
            let end = if size > 0 {
                start.saturating_add(size)
            } else {
                starts.range(start + 1..).next().copied().unwrap_or(text.1)
            };
            (start, end)
        })
        .chain(unwind.functions.iter().copied())
        .chain(unwind.signal_frames.iter().copied())
        .chain(go.iter().copied())
        .filter_map(|range| clip(range, text))
        .collect()
}

/// Symbols that only the runtime of .NET defines: the function a host calls to start it,
/// and the data that a debugger finds it by. A program with the runtime linked into it (a
/// "single-file" application, which is the program `singlefilehost` with the application
/// appended) has no function to offer to a host and no name of a library, but it has to
/// offer the data.
pub const DOTNET_RUNTIME_SYMBOLS: [&str; 4] = [
    "coreclr_initialize",
    "g_dacTable",
    "DotNetRuntimeContractDescriptor",
    "DotNetRuntimeInfo",
];

/// True if `name` is one of [`DOTNET_RUNTIME_SYMBOLS`].
pub fn is_dotnet_runtime_symbol(name: &str) -> bool {
    DOTNET_RUNTIME_SYMBOLS.contains(&name)
}

/// True if the file is the runtime of .NET: `libcoreclr.so` by the name it gives itself, or
/// a file that defines one of [`DOTNET_RUNTIME_SYMBOLS`] (the library under another name,
/// or a program with the runtime linked into it).
pub fn is_dotnet_runtime(elf: &Elf) -> bool {
    let defines = |syms: &goblin::elf::Symtab, names: &goblin::strtab::Strtab| {
        syms.iter().any(|s| {
            s.st_shndx != 0
                && names
                    .get_at(s.st_name)
                    .is_some_and(is_dotnet_runtime_symbol)
        })
    };
    elf.soname == Some("libcoreclr.so")
        || defines(&elf.dynsyms, &elf.dynstrtab)
        || defines(&elf.syms, &elf.strtab)
}

/// Why the runtime of .NET is not rewritten where its templates are not recognised.
pub fn dotnet_runtime_refusal(what: &str) -> String {
    format!(
        "this is the runtime of .NET ({what}). It copies parts of its code to other places \
         when it starts (the write barriers of its garbage collector, the stubs through \
         which methods are called), and a copy with a patch in it leads nowhere. Those \
         parts are recognised and left alone in an ELF file for x86-64 only: a runtime \
         rewritten from this file would not start. The native libraries that a .NET \
         program calls can be rewritten"
    )
}

/// The address ranges of the text `[text_va, text_end)` that an ELF file names as
/// functions: through its function symbols, and through its unwind tables. In no
/// particular order, and they may overlap. Empty when `data` is no ELF file.
pub fn named_function_ranges(data: &[u8], text_va: u64, text_end: u64) -> Vec<(u64, u64)> {
    let Ok(elf) = Elf::parse(data) else {
        return Vec::new();
    };
    let image = ElfImage::new(&elf, data);
    function_ranges(
        &elf,
        &unwind_functions(&elf, data, &image),
        &go_functions(&elf, data, &image, (text_va, text_end)),
        (text_va, text_end),
    )
}

/// What lies between the functions of a text, as address ranges: the parts of
/// `[text_va, text_end)` that none of `functions` covers. `None` when the functions cover
/// less than half of the text: such a file says too little about where its code is for
/// the rest to be judged by it.
///
/// A file that names its functions says where its code is. What lies between them is
/// padding, hand-written code without unwind information, or data (the constant tables
/// and the strings of a crypto library), and nothing tells the three apart.
pub fn between_functions(
    mut functions: Vec<(u64, u64)>,
    text_va: u64,
    text_end: u64,
) -> Option<Vec<(u64, u64)>> {
    functions.sort_unstable();
    let mut gaps = Vec::new();
    let mut covered = 0u64;
    let mut at = text_va;
    for (start, end) in functions {
        let (start, end) = (start.clamp(at, text_end), end.clamp(at, text_end));
        if start > at {
            gaps.push((at, start));
        }
        covered += end - start;
        at = at.max(end);
    }
    if at < text_end {
        gaps.push((at, text_end));
    }
    (covered >= (text_end.saturating_sub(text_va)) / 2).then_some(gaps)
}

fn section_bytes(data: &[u8], offset: u64, size: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(usize::try_from(size).ok()?)?;
    data.get(start..end)
}

// ---------------------------------------------------------------------------
// .eh_frame / LSDA parsing
// ---------------------------------------------------------------------------

/// A bounds-checked little-endian reader that knows the virtual address of its first byte
/// (needed for PC-relative pointer encodings).
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    base_va: u64,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], base_va: u64) -> Self {
        Self {
            bytes,
            pos: 0,
            base_va,
        }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn u16(&mut self) -> Option<u16> {
        self.take(2)
            .map(|b| u16::from_le_bytes(b.try_into().expect("2 bytes")))
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Option<u64> {
        self.take(8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
    }

    fn uleb(&mut self) -> Option<u64> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let b = self.u8()?;
            if shift < 64 {
                result |= u64::from(b & 0x7f) << shift;
            }
            if b & 0x80 == 0 {
                return Some(result);
            }
            shift += 7;
            if shift > 70 {
                return None;
            }
        }
    }

    fn sleb(&mut self) -> Option<i64> {
        let mut result = 0i64;
        let mut shift = 0u32;
        loop {
            let b = self.u8()?;
            if shift < 64 {
                result |= i64::from(b & 0x7f) << shift;
            }
            shift += 7;
            if b & 0x80 == 0 {
                if shift < 64 && b & 0x40 != 0 {
                    result |= -1i64 << shift;
                }
                return Some(result);
            }
            if shift > 70 {
                return None;
            }
        }
    }

    fn cstr_end(&mut self) -> Option<&'a [u8]> {
        let rest = self.bytes.get(self.pos..)?;
        let n = rest.iter().position(|&b| b == 0)?;
        self.pos += n + 1;
        Some(&rest[..n])
    }

    fn va(&self) -> u64 {
        self.base_va.wrapping_add(self.pos as u64)
    }
}

const DW_EH_PE_OMIT: u8 = 0xff;

/// Read a pointer in DWARF exception-header encoding `enc`. The reader always advances
/// by the encoded size; the result is `None` for encodings we cannot evaluate
/// (indirect, text/data/function-relative) or when the value is absent.
fn read_encoded(r: &mut Reader, enc: u8) -> Option<u64> {
    if enc == DW_EH_PE_OMIT {
        return None;
    }
    let field_va = r.va();
    let raw = match enc & 0x0f {
        0x00 | 0x04 => r.u64()?,
        0x01 => r.uleb()?,
        0x02 => u64::from(r.u16()?),
        0x03 => u64::from(r.u32()?),
        0x09 => r.sleb()? as u64,
        0x0a => i64::from(r.u16()? as i16) as u64,
        0x0b => i64::from(r.u32()? as i32) as u64,
        0x0c => r.u64()?,
        _ => return None,
    };
    if enc & 0x80 != 0 {
        return None; // indirect
    }
    match enc & 0x70 {
        0x00 => Some(raw),
        // Relative to the place of the field. A zero that is stored there is no pointer
        // and stays a zero: the unwinder adds the base to a value that is not zero only
        // (`read_encoded_value_with_base` in libgcc), and a function without an LSDA has
        // a zero where the pointer to one would stand.
        0x10 if raw == 0 => Some(0),
        0x10 => Some(raw.wrapping_add(field_va)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct Cie {
    fde_enc: u8,
    lsda_enc: u8,
    has_aug_data: bool,
    /// The records under it describe a signal frame (`S`).
    signal_frame: bool,
}

#[derive(Default)]
struct UnwindInfo {
    /// (start, end) of every function with an FDE.
    functions: Vec<(u64, u64)>,
    /// (start, end) of every FDE that describes a signal frame (a CIE with `S`): the
    /// routine that a signal handler returns into. Such a record may begin in front of
    /// its routine. The return address of the handler is the first byte of the routine,
    /// and an unwinder that does not know the mark looks a return address up one byte in
    /// front of it, where a call would stand; so that it finds the record, glibc begins
    /// the one of `__restore_rt` one byte early, in the padding. The range is code that
    /// the file names. Its start is no start of a function, and no place where an
    /// instruction is known to begin.
    signal_frames: Vec<(u64, u64)>,
    landing_pads: Vec<u64>,
}

fn parse_cie(rec: &[u8]) -> Option<Cie> {
    // `rec` starts at the CIE id field.
    let mut r = Reader::new(rec, 0);
    r.u32()?; // id
    let version = r.u8()?;
    let aug = r.cstr_end()?;
    if aug.starts_with(b"eh") {
        return None; // pre-standard augmentation we do not understand
    }
    r.uleb()?; // code alignment
    r.sleb()?; // data alignment
    if version == 1 {
        r.u8()?;
    } else {
        r.uleb()?;
    }
    let mut cie = Cie {
        fde_enc: 0x00,
        lsda_enc: DW_EH_PE_OMIT,
        has_aug_data: false,
        signal_frame: false,
    };
    if aug.first() == Some(&b'z') {
        cie.has_aug_data = true;
        r.uleb()?; // augmentation data length
        for &c in &aug[1..] {
            match c {
                b'L' => cie.lsda_enc = r.u8()?,
                b'R' => cie.fde_enc = r.u8()?,
                b'P' => {
                    let enc = r.u8()?;
                    read_encoded(&mut r, enc); // personality pointer: advance only
                }
                b'S' => cie.signal_frame = true,
                b'B' => {}
                _ => break,
            }
        }
    }
    Some(cie)
}

fn parse_eh_frame(sec: &[u8], sec_va: u64, image: &dyn ImageView, out: &mut UnwindInfo) {
    let mut cies: HashMap<usize, Option<Cie>> = HashMap::new();
    let mut pos = 0usize;
    while pos + 4 <= sec.len() {
        let len32 = u32::from_le_bytes(sec[pos..pos + 4].try_into().expect("4 bytes"));
        if len32 == 0 {
            break;
        }
        let (header, len) = if len32 == u32::MAX {
            let Some(b) = sec.get(pos + 4..pos + 12) else {
                break;
            };
            (12usize, u64::from_le_bytes(b.try_into().expect("8 bytes")))
        } else {
            (4usize, u64::from(len32))
        };
        let body = pos + header;
        let Some(end) = usize::try_from(len)
            .ok()
            .and_then(|l| body.checked_add(l))
            .filter(|&e| e <= sec.len())
        else {
            break;
        };
        if body + 4 > end {
            break;
        }
        let id = u32::from_le_bytes(sec[body..body + 4].try_into().expect("4 bytes"));
        if id == 0 {
            cies.insert(pos, parse_cie(&sec[body..end]));
        } else if let Some(cie_pos) = body.checked_sub(id as usize) {
            let cie = *cies
                .entry(cie_pos)
                .or_insert_with(|| cie_at(sec, cie_pos).and_then(parse_cie));
            if let Some(cie) = cie {
                // A hostile section address may sit at the very top of memory.
                parse_fde(
                    &sec[body..end],
                    sec_va.wrapping_add(body as u64),
                    cie,
                    image,
                    out,
                );
            }
        }
        pos = end;
    }
}

/// The bytes of the CIE record at `pos` (from its id field), if well formed.
fn cie_at(sec: &[u8], pos: usize) -> Option<&[u8]> {
    let len = u32::from_le_bytes(sec.get(pos..pos + 4)?.try_into().ok()?) as usize;
    sec.get(pos + 4..pos.checked_add(4)?.checked_add(len)?)
}

/// `rec` starts at the FDE's CIE-pointer field, whose address is `rec_va`.
fn parse_fde(rec: &[u8], rec_va: u64, cie: Cie, image: &dyn ImageView, out: &mut UnwindInfo) {
    let mut r = Reader::new(rec, rec_va);
    if r.u32().is_none() {
        return;
    }
    let Some(start) = read_encoded(&mut r, cie.fde_enc) else {
        return;
    };
    // The range uses the same format but is never PC-relative.
    let Some(range) = read_encoded(&mut r, cie.fde_enc & 0x0f) else {
        return;
    };
    let covered = (start, start.wrapping_add(range));
    if cie.signal_frame {
        out.signal_frames.push(covered);
    } else {
        out.functions.push(covered);
    }

    if cie.has_aug_data
        && r.uleb().is_some()
        && cie.lsda_enc != DW_EH_PE_OMIT
        && let Some(lsda) = read_encoded(&mut r, cie.lsda_enc)
        && lsda != 0
    {
        out.landing_pads.extend(landing_pads(image, lsda, start));
    }
}

/// Landing pad addresses listed in the LSDA (`.gcc_except_table`) at `lsda_va`.
fn landing_pads(image: &dyn ImageView, lsda_va: u64, func_start: u64) -> Vec<u64> {
    let mut pads = Vec::new();
    let Some(bytes) = image.slice_from(lsda_va) else {
        return pads;
    };
    let mut r = Reader::new(bytes, lsda_va);
    let Some(lpstart_enc) = r.u8() else {
        return pads;
    };
    let lpstart = if lpstart_enc == DW_EH_PE_OMIT {
        func_start
    } else {
        match read_encoded(&mut r, lpstart_enc) {
            Some(v) => v,
            None => return pads,
        }
    };
    let Some(ttype_enc) = r.u8() else {
        return pads;
    };
    if ttype_enc != DW_EH_PE_OMIT && r.uleb().is_none() {
        return pads;
    }
    let (Some(cs_enc), Some(cs_len)) = (r.u8(), r.uleb()) else {
        return pads;
    };
    let Some(table) = usize::try_from(cs_len).ok().and_then(|n| r.take(n)) else {
        return pads;
    };
    let mut t = Reader::new(table, 0);
    while t.pos < table.len() {
        // start, length, landing pad (all relative to lpstart/offsets), action
        let rec = (
            read_encoded(&mut t, cs_enc & 0x0f),
            read_encoded(&mut t, cs_enc & 0x0f),
            read_encoded(&mut t, cs_enc & 0x0f),
            t.uleb(),
        );
        let (Some(_), Some(_), Some(pad), Some(_)) = rec else {
            break;
        };
        if pad != 0 {
            pads.push(lpstart.wrapping_add(pad));
        }
    }
    pads
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_between_functions() {
        // Two functions and what is around them.
        assert_eq!(
            between_functions(vec![(0x1040, 0x1080), (0x1000, 0x1030)], 0x1000, 0x10c0),
            Some(vec![(0x1030, 0x1040), (0x1080, 0x10c0)])
        );
        // Overlapping and nested ranges (a symbol and the FDE of the same function), and
        // ranges that reach beyond the text.
        assert_eq!(
            between_functions(
                vec![
                    (0x1010, 0x1060),
                    (0x1010, 0x1060),
                    (0x1020, 0x1030),
                    (0x10c0, 0x2000)
                ],
                0x1000,
                0x1100
            ),
            Some(vec![(0x1000, 0x1010), (0x1060, 0x10c0)])
        );
        // A text that is all functions has nothing between them.
        assert_eq!(
            between_functions(vec![(0x1000, 0x1100)], 0x1000, 0x1100),
            Some(vec![])
        );
    }

    #[test]
    fn a_file_that_names_little_is_not_judged_by_it() {
        // Less than half of the text: the functions of the start-up code in a program
        // that was built without unwind tables.
        assert_eq!(
            between_functions(vec![(0x1000, 0x1040)], 0x1000, 0x1100),
            None
        );
        assert_eq!(between_functions(Vec::new(), 0x1000, 0x1100), None);
        // Exactly half is enough.
        assert!(between_functions(vec![(0x1000, 0x1080)], 0x1000, 0x1100).is_some());
    }

    struct Flat {
        base: u64,
        bytes: Vec<u8>,
    }

    impl ImageView for Flat {
        fn slice_from(&self, va: u64) -> Option<&[u8]> {
            self.bytes.get(va.checked_sub(self.base)? as usize..)
        }
    }

    /// The share of Go functions that stand behind padding is not the same on the two
    /// architectures, and the numbers of real programs pass on each.
    #[test]
    fn the_padding_between_go_functions_is_judged_by_the_architecture() {
        use goblin::elf::header::{EM_AARCH64, EM_X86_64};
        // Counted in one program built by Go 1.27 for each (1,782 and 1,821 functions).
        assert!(go_padding_fits(1371, 1781, EM_AARCH64), "77% on AArch64");
        assert!(go_padding_fits(1811, 1820, EM_X86_64), "99.5% on x86-64");
        // Three in four is what AArch64 has, and far too few for x86-64.
        assert!(go_padding_fits(3, 4, EM_AARCH64));
        assert!(!go_padding_fits(3, 4, EM_X86_64));
        // A wrong start of the text: hardly any function is behind padding.
        assert!(!go_padding_fits(89, 1781, EM_AARCH64), "5%");
        assert!(!go_padding_fits(854, 1820, EM_X86_64), "47%");
        // The limits themselves.
        assert!(go_padding_fits(1, 2, EM_AARCH64) && !go_padding_fits(49, 100, EM_AARCH64));
        assert!(go_padding_fits(4, 5, EM_X86_64) && !go_padding_fits(79, 100, EM_X86_64));
        assert_eq!(
            (go_padding_byte(EM_X86_64), go_padding_byte(EM_AARCH64)),
            (0xCC, 0)
        );
    }

    #[test]
    fn leb128_round_trips() {
        let mut r = Reader::new(&[0xe5, 0x8e, 0x26], 0);
        assert_eq!(r.uleb(), Some(624_485));
        let mut r = Reader::new(&[0x7f], 0);
        assert_eq!(r.sleb(), Some(-1));
        let mut r = Reader::new(&[0x80, 0x7f], 0);
        assert_eq!(r.sleb(), Some(-128));
        // Unterminated and over-long encodings are rejected, not looped on.
        assert_eq!(Reader::new(&[0x80; 3], 0).uleb(), None);
        assert_eq!(Reader::new(&[0x80; 20], 0).uleb(), None);
    }

    #[test]
    fn pc_relative_pointers_use_the_field_address() {
        // pcrel | sdata4 (0x1b), value -0x10 at VA 0x2000 -> 0x1ff0
        let bytes = (-0x10i32).to_le_bytes();
        let mut r = Reader::new(&bytes, 0x2000);
        assert_eq!(read_encoded(&mut r, 0x1b), Some(0x1ff0));
        // The reader advanced even for an encoding we cannot evaluate (indirect).
        let mut r = Reader::new(&[1, 0, 0, 0, 9], 0);
        assert_eq!(read_encoded(&mut r, 0x9b), None);
        assert_eq!(r.pos, 4);
        // Omitted
        assert_eq!(read_encoded(&mut Reader::new(&[], 0), DW_EH_PE_OMIT), None);
    }

    /// A probe note as `<sys/sdt.h>` writes it.
    fn probe_note(probe: u64, base: u64, names: &[u8]) -> Vec<u8> {
        let mut desc = Vec::new();
        for field in [probe, base, 0] {
            desc.extend_from_slice(&field.to_le_bytes());
        }
        desc.extend_from_slice(names);
        let mut note = Vec::new();
        for word in [8u32, desc.len() as u32, 3] {
            note.extend_from_slice(&word.to_le_bytes());
        }
        note.extend_from_slice(b"stapsdt\0");
        note.extend_from_slice(&desc);
        note.resize(note.len().next_multiple_of(4), 0);
        note
    }

    #[test]
    fn tracing_probes_are_read_from_their_notes() {
        let notes = [
            probe_note(0x939e4, 0x1b6060, b"libc\0cond_broadcast\08@%rdi\0"),
            probe_note(0xa26fc, 0x1b6060, b"libc\0memory_heap_more\0\0"),
        ]
        .concat();
        assert_eq!(described_probes(&notes, Some(0x1b6060)), [0x939e4, 0xa26fc]);
        assert_eq!(described_probes(&notes, None), [0x939e4, 0xa26fc]);
        // The code was moved up by 0x1000 after the notes were written.
        assert_eq!(described_probes(&notes, Some(0x1b7060)), [0x949e4, 0xa36fc]);

        // A note of another kind or owner between two probes is passed over.
        let mut other = probe_note(0x1000, 0, b"a\0b\0\0");
        other[8] = 4;
        let mut owner = probe_note(0x2000, 0, b"a\0b\0\0");
        owner[12..19].copy_from_slice(b"another");
        let mixed = [other, owner, probe_note(0x3000, 0, b"a\0b\0\0")].concat();
        assert_eq!(described_probes(&mixed, None), [0x3000]);

        // Half a note, a description shorter than its two addresses, and lengths that
        // lead out of the section or out of the address space.
        let whole = probe_note(0x4000, 0, b"a\0b\0\0");
        assert!(described_probes(&whole[..whole.len() - 8], None).is_empty());
        let mut short = probe_note(0x4000, 0, b"");
        short[4..8].copy_from_slice(&12u32.to_le_bytes());
        assert!(described_probes(&short, None).is_empty());
        for (at, len) in [
            (0, u32::MAX),
            (4, u32::MAX),
            (0, u32::MAX - 2),
            (4, 0x8000_0000),
        ] {
            let mut odd = whole.clone();
            odd[at..at + 4].copy_from_slice(&len.to_le_bytes());
            assert!(described_probes(&odd, None).is_empty());
        }
        assert!(described_probes(&[], None).is_empty());
    }

    /// A descriptor as the assembler writes it.
    fn rseq_descriptor(start: u64, len: u64, abort: u64) -> Vec<u8> {
        let mut bytes = vec![0u8; 8];
        for field in [start, len, abort] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn restartable_sequences_are_read_from_their_descriptors() {
        let seq = |start, end, abort| RestartableSequence { start, end, abort };
        // Addresses in the file itself: a program at a fixed address, or a linker that
        // writes them there as well (GNU ld).
        let section = [
            rseq_descriptor(0x1174, 0x12, 0x12e7),
            rseq_descriptor(0x2000, 0x40, 0x2100),
        ]
        .concat();
        let none = HashMap::new();
        assert_eq!(
            described_sequences(0x4040, &section, &none),
            [seq(0x1174, 0x1186, 0x12e7), seq(0x2000, 0x2040, 0x2100)]
        );
        assert_eq!(
            seq(0x1174, 0x1186, 0x12e7).kept_as_they_are(),
            [(0x1173, 0x1186), (0x12e3, 0x12e7)]
        );

        // Addresses that only the relocations have (lld leaves the words empty). The
        // length is a number and is in the file.
        let empty = rseq_descriptor(0, 0x12, 0);
        let relocated = HashMap::from([(0x4040 + 8, 0x1174), (0x4040 + 24, 0x12e7)]);
        assert_eq!(
            described_sequences(0x4040, &empty, &relocated),
            [seq(0x1174, 0x1186, 0x12e7)]
        );

        // No length, a length that leaves the address space, and half a descriptor.
        let odd = [
            rseq_descriptor(0x1000, 0, 0x1100),
            rseq_descriptor(u64::MAX - 4, 0x10, 0x1100),
            rseq_descriptor(0x3000, 8, 0x3100)[..20].to_vec(),
        ]
        .concat();
        assert!(described_sequences(0x4040, &odd, &none).is_empty());
    }

    #[test]
    fn lsda_call_sites_yield_landing_pads() {
        // lpstart omitted, ttype omitted, call-site encoding uleb128, two records.
        let mut lsda = vec![DW_EH_PE_OMIT, DW_EH_PE_OMIT, 0x01];
        let records = [
            // start, len, landing pad, action
            [0x00u8, 0x10, 0x20, 0x00],
            [0x10, 0x08, 0x00, 0x00], // no landing pad
            [0x18, 0x08, 0x30, 0x01],
        ];
        lsda.push((records.len() * 4) as u8);
        for rec in records {
            lsda.extend_from_slice(&rec);
        }
        let image = Flat {
            base: 0x5000,
            bytes: lsda,
        };
        let pads = landing_pads(&image, 0x5000, 0x1000);
        assert_eq!(pads, vec![0x1020, 0x1030]);
    }

    /// A function without an LSDA has a zero where the pointer to one would stand, also
    /// when pointers are stored relative to their own place. The zero is no pointer then,
    /// and not the address of the field: read as that, the bytes behind the field were
    /// taken for a table of landing pads, and what they named for block starts.
    #[test]
    fn a_zero_lsda_pointer_is_none_whatever_it_is_relative_to() {
        let rec_va = 0x2000u64;
        let mut rec = Vec::new();
        rec.extend_from_slice(&0x18u32.to_le_bytes()); // the pointer to the CIE
        let start_field = rec_va + rec.len() as u64;
        rec.extend_from_slice(&(0x40_1000u64.wrapping_sub(start_field) as u32).to_le_bytes());
        rec.extend_from_slice(&0x40u32.to_le_bytes()); // the length of the function
        rec.push(4); // four bytes of augmentation data
        let lsda_field = rec_va + rec.len() as u64;
        rec.extend_from_slice(&0u32.to_le_bytes()); // no LSDA
        // What stands behind reads as an LSDA from the field on: a start for the landing
        // pads (eight bytes, the rest of the field among them), no types, and a table of
        // call sites with one record that has a landing pad.
        rec.extend_from_slice(&[
            0,
            0,
            0,
            0,
            0,
            DW_EH_PE_OMIT,
            0x01,
            4,
            0x00,
            0x10,
            0x20,
            0x00,
        ]);
        let image = Flat {
            base: rec_va,
            bytes: rec.clone(),
        };
        assert!(
            !landing_pads(&image, lsda_field, 0x40_1000).is_empty(),
            "the bytes of the test are no table of landing pads"
        );
        let cie = Cie {
            fde_enc: 0x1b,
            lsda_enc: 0x1b,
            has_aug_data: true,
            signal_frame: false,
        };
        let mut out = UnwindInfo::default();
        parse_fde(&rec, rec_va, cie, &image, &mut out);
        assert_eq!(out.functions, [(0x40_1000, 0x40_1040)]);
        assert!(out.landing_pads.is_empty(), "{:x?}", out.landing_pads);

        // A pointer that is there is still followed: the same table, eight bytes on.
        let mut with = rec.clone();
        let at = (lsda_field - rec_va) as usize;
        with[at..at + 4].copy_from_slice(&8u32.to_le_bytes());
        with.extend_from_slice(&[
            DW_EH_PE_OMIT,
            DW_EH_PE_OMIT,
            0x01,
            4,
            0x00,
            0x10,
            0x20,
            0x00,
        ]);
        // (the bytes at the field + 8 are the last four above, then these: not a table
        // that begins there, so the table is put where the pointer leads)
        let table = rec_va + with.len() as u64 - 8;
        with[at..at + 4].copy_from_slice(&((table - lsda_field) as u32).to_le_bytes());
        let image = Flat {
            base: rec_va,
            bytes: with.clone(),
        };
        let mut out = UnwindInfo::default();
        parse_fde(&with, rec_va, cie, &image, &mut out);
        assert_eq!(out.landing_pads, [0x40_1020]);
    }

    #[test]
    fn malformed_lsda_gives_no_pads_instead_of_panicking() {
        for bytes in [
            vec![],
            vec![0xff],
            vec![0xff, 0xff, 0x01, 0xff],
            vec![0x00; 3],
        ] {
            let image = Flat { base: 0, bytes };
            let _ = landing_pads(&image, 0, 0x1000);
        }
    }

    /// An .eh_frame section placed at `sec_va`: one CIE ("zR": FDE encoding pcrel|sdata4) and one
    /// FDE with no LSDA, for a function at 0x401000 that is 0x40 bytes long.
    fn sample_eh_frame(sec_va: u64) -> Vec<u8> {
        eh_frame_under(sec_va, b"zR")
    }

    /// [`sample_eh_frame`] with the augmentation string `augmentation` in its CIE: "zR", and
    /// behind it letters that take no data.
    fn eh_frame_under(sec_va: u64, augmentation: &[u8]) -> Vec<u8> {
        let mut sec = Vec::new();
        // CIE
        let cie_body: Vec<u8> = {
            let mut b = Vec::new();
            b.extend_from_slice(&0u32.to_le_bytes()); // id = 0
            b.push(1); // version
            b.extend_from_slice(augmentation);
            b.push(0);
            b.push(1); // code align
            b.push(0x78); // data align -8
            b.push(16); // return address register
            b.push(1); // augmentation length
            b.push(0x1b); // R: pcrel | sdata4
            while (b.len() + 4) % 8 != 0 {
                b.push(0); // DW_CFA_nop padding
            }
            b
        };
        sec.extend_from_slice(&(cie_body.len() as u32).to_le_bytes());
        sec.extend_from_slice(&cie_body);
        // FDE for a function at 0x401000, 0x40 bytes long. The pc_begin field is at
        // section offset sec.len() + 4 (length) + 4 (cie pointer).
        let fde_start = sec.len();
        let field_va = sec_va.wrapping_add(fde_start as u64 + 8);
        let pc_rel = (0x401000i64.wrapping_sub(field_va as i64)) as i32;
        let mut fde = Vec::new();
        fde.extend_from_slice(&((fde_start + 4) as u32).to_le_bytes()); // distance back to the CIE
        fde.extend_from_slice(&pc_rel.to_le_bytes());
        fde.extend_from_slice(&0x40u32.to_le_bytes());
        fde.push(0); // augmentation data length
        while (fde.len() + 4) % 8 != 0 {
            fde.push(0);
        }
        sec.extend_from_slice(&(fde.len() as u32).to_le_bytes());
        sec.extend_from_slice(&fde);
        sec.extend_from_slice(&0u32.to_le_bytes()); // terminator
        sec
    }

    #[test]
    fn eh_frame_functions_and_landing_pads_are_extracted() {
        let sec_va = 0x402000u64;
        let sec = sample_eh_frame(sec_va);
        let image = Flat {
            base: 0,
            bytes: Vec::new(),
        };
        let mut out = UnwindInfo::default();
        parse_eh_frame(&sec, sec_va, &image, &mut out);
        assert_eq!(out.functions, vec![(0x401000, 0x401040)]);
        assert!(out.signal_frames.is_empty());
        assert!(out.landing_pads.is_empty());
    }

    #[test]
    fn the_record_of_a_signal_frame_is_not_among_the_functions() {
        // What glibc writes for `__restore_rt`: a CIE "zRS", and under it a record that
        // begins one byte in front of the routine.
        let sec_va = 0x402000u64;
        let sec = eh_frame_under(sec_va, b"zRS");
        let image = Flat {
            base: 0,
            bytes: Vec::new(),
        };
        let mut out = UnwindInfo::default();
        parse_eh_frame(&sec, sec_va, &image, &mut out);
        assert!(out.functions.is_empty(), "{:x?}", out.functions);
        assert_eq!(out.signal_frames, [(0x401000, 0x401040)]);
    }

    #[test]
    fn eh_frame_at_the_top_of_the_address_space_does_not_overflow() {
        // A damaged section header can claim any address; adding the record offset to it
        // used to overflow (a panic in debug builds).
        let image = Flat {
            base: 0,
            bytes: Vec::new(),
        };
        for sec_va in [u64::MAX, u64::MAX - 3, u64::MAX - 40, 1 << 63] {
            let sec = sample_eh_frame(sec_va);
            let mut out = UnwindInfo::default();
            parse_eh_frame(&sec, sec_va, &image, &mut out);
            assert_eq!(out.functions.len(), 1, "sec_va={sec_va:#x}");
        }
    }

    #[test]
    fn the_words_of_the_data_are_read_wherever_the_data_lies() {
        // A file of twelve words, each of which holds its own place in the file.
        let file: Vec<u8> = (0..12u64).flat_map(|i| (i * 8).to_le_bytes()).collect();
        let words = |loads: &[Load], code: &[(u64, u64)]| {
            let mut found = Vec::new();
            words_of_data(loads, &file, &Ranges::new(code.to_vec()), |word| {
                found.push(word)
            });
            found
        };
        let load = |vaddr: u64, offset: u64, filesz: u64, flags: u32| Load {
            vaddr,
            offset,
            filesz,
            flags,
        };
        let (data, run) = (6, 5); // read and written; read and run

        assert_eq!(
            words(&[load(0x1000, 0x10, 0x18, data)], &[]),
            [0x10, 0x18, 0x20]
        );
        // A segment that does not begin at a multiple of eight in memory: a pointer lies
        // at one.
        assert_eq!(words(&[load(0x1004, 0x14, 0x14, data)], &[]), [0x18, 0x20]);
        assert_eq!(
            words(&[load(0x1001, 0x11, 0x0f, data)], &[]),
            [0x18],
            "seven bytes, a word, nothing more"
        );
        // A segment that is run has data too, in front of its code and behind it. A word
        // that reaches into the code is none.
        let whole = [load(0x2000, 0, 0x60, run)];
        assert_eq!(
            words(&whole, &[(0x2010, 0x2030), (0x2044, 0x2050)]),
            [0x00, 0x08, 0x30, 0x38, 0x50, 0x58]
        );
        assert_eq!(words(&whole, &[(0x2000, 0x2060)]), [] as [u64; 0]);
        // What the sections call code counts in a segment that is run, and nowhere else.
        assert_eq!(
            words(&[load(0x2000, 0, 0x18, data)], &[(0x2000, 0x2060)]),
            [0x00, 0x08, 0x10]
        );
        // A segment that the file does not have in full says nothing; the others do.
        assert_eq!(
            words(
                &[load(0x3000, 0x58, 0x10, data), load(0x1000, 0, 8, data)],
                &[]
            ),
            [0x00]
        );
    }

    #[test]
    fn the_part_of_a_function_is_known_by_its_name() {
        for (name, whole) in [
            ("main.cold", Some("main")),
            ("parse.cold.3", Some("parse")),
            ("copy.isra.0.cold", Some("copy.isra.0")),
            ("_ZN3foo3barEv.cold.12", Some("_ZN3foo3barEv")),
            ("walk.warm", Some("walk")),
            ("walk.__part.3", Some("walk")),
            ("_ZN3foo3barEv.__part.12", Some("_ZN3foo3barEv")),
            ("walk.eh", Some("walk")),
            // Not the name of a part.
            ("main", None),
            ("cold", None),
            (".cold", None),
            ("main.colder", None),
            ("main.cold.", Some("main")),
            ("main.cold.x", None),
            ("main.cold.1.2", None),
            ("main.part.0", None),
            (".warm", None),
            (".eh", None),
            (".__part.1", None),
            ("walk.__part.", None),
            ("walk.__part.x", None),
            ("walk.__part.1.2", None),
            ("walk.ehs", None),
            ("main.warm.1", None),
            ("main.warmer", None),
        ] {
            assert_eq!(name_of_the_whole(name), whole, "{name}");
        }
    }

    /// The words that a table of packed relative relocations with these entries names.
    fn unpacked(entries: &[u64]) -> Vec<u64> {
        let table: Vec<u8> = entries
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect();
        let mut words = Vec::new();
        unpack_relocations(&table, |word| words.push(word));
        words
    }

    #[test]
    fn packed_relative_relocations_are_unpacked() {
        // An even entry is the address of one word.
        assert_eq!(unpacked(&[0x3d90]), [0x3d90]);
        // An odd entry behind it stands for the 63 words that follow: bit 1 for the first
        // of them, bit 63 for the last.
        assert_eq!(unpacked(&[0x3d90, 0b0111]), [0x3d90, 0x3d98, 0x3da0]);
        assert_eq!(unpacked(&[0x3d90, 1 | 1 << 63]), [0x3d90, 0x3d90 + 63 * 8]);
        // The next odd entry goes on behind those 63 words, and an address begins anew.
        assert_eq!(
            unpacked(&[0x1000, 0b11, 0b111, 0x8000, 0b101]),
            [
                0x1000,
                0x1008,
                0x1008 + 63 * 8,
                0x1008 + 64 * 8,
                0x8000,
                0x8010
            ]
        );
        // What a linker wrote for a program with five pointers, and what `readelf` says
        // of it.
        assert_eq!(
            unpacked(&[0x3d90, 0x0f, 0x2_0001]),
            [0x3d90, 0x3d98, 0x3da0, 0x3da8, 0x4010]
        );
    }

    #[test]
    fn a_damaged_table_of_packed_relocations_names_what_it_can() {
        // An odd entry with no address in front of it stands for nothing.
        assert_eq!(unpacked(&[0b111]), [] as [u64; 0]);
        assert_eq!(unpacked(&[0b111, 0x2000, 0b11]), [0x2000, 0x2008]);
        // Half an entry at the end is none.
        let mut words = Vec::new();
        let table = [0x2000u64.to_le_bytes().as_slice(), &[3, 0, 0, 0]].concat();
        unpack_relocations(&table, |word| words.push(word));
        assert_eq!(words, [0x2000]);
        // No word lies behind the end of the address space.
        let last = u64::MAX - 7;
        assert_eq!(unpacked(&[last, u64::MAX, u64::MAX]), [last]);
        assert_eq!(
            unpacked(&[last - 16, u64::MAX, u64::MAX]),
            [last - 16, last - 8, last]
        );
    }

    /// A position-independent file of one segment at address zero, which has `dynamic`
    /// for its dynamic section and `table` at [`PACKED_AT`]. The file is 0x400 bytes.
    fn file_with_dynamic(dynamic: &[(u64, u64)], table: &[u64]) -> Vec<u8> {
        const DYNAMIC_AT: u64 = 0x100;
        let mut file = vec![0u8; 0x400];
        let mut put = |at: usize, bytes: &[u8]| file[at..at + bytes.len()].copy_from_slice(bytes);
        // The header: a 64-bit little-endian shared object for x86-64 with two segments.
        put(0, &[0x7F, b'E', b'L', b'F', 2, 1, 1]);
        put(16, &3u16.to_le_bytes());
        put(18, &62u16.to_le_bytes());
        put(20, &1u32.to_le_bytes());
        put(32, &64u64.to_le_bytes()); // where the segments are described
        put(52, &64u16.to_le_bytes());
        put(54, &56u16.to_le_bytes());
        put(56, &2u16.to_le_bytes());
        put(58, &64u16.to_le_bytes());
        // The whole file as one segment that is read and run, and its dynamic section.
        let segment = |kind: u32, flags: u32, at: u64, size: u64| {
            let mut entry = Vec::new();
            entry.extend_from_slice(&kind.to_le_bytes());
            entry.extend_from_slice(&flags.to_le_bytes());
            for value in [at, at, at, size, size, 0x1000] {
                entry.extend_from_slice(&value.to_le_bytes());
            }
            entry
        };
        put(64, &segment(1, 5, 0, 0x400));
        let size = (dynamic.len() as u64 + 1) * 16;
        put(64 + 56, &segment(2, 6, DYNAMIC_AT, size));
        for (i, (tag, value)) in dynamic.iter().enumerate() {
            put(DYNAMIC_AT as usize + i * 16, &tag.to_le_bytes());
            put(DYNAMIC_AT as usize + i * 16 + 8, &value.to_le_bytes());
        }
        for (i, entry) in table.iter().enumerate() {
            put(PACKED_AT as usize + i * 8, &entry.to_le_bytes());
        }
        file
    }

    const PACKED_AT: u64 = 0x200;

    #[test]
    fn the_table_of_packed_relocations_is_found_through_the_dynamic_section() {
        let found = |dynamic: &[(u64, u64)]| {
            let file = file_with_dynamic(dynamic, &[0x300, 0b11]);
            let elf = Elf::parse(&file).expect("an ELF file");
            let image = ElfImage::new(&elf, &file);
            packed_relocations(&elf, &image).map(<[u8]>::to_vec)
        };
        let table = [0x300u64.to_le_bytes(), 0b11u64.to_le_bytes()].concat();
        assert_eq!(
            found(&[(DT_RELR, PACKED_AT), (DT_RELRSZ, 16)]),
            Some(table.clone())
        );
        // A file without one, and one that says half of it.
        assert_eq!(found(&[]), None);
        assert_eq!(found(&[(DT_RELR, PACKED_AT)]), None);
        assert_eq!(found(&[(DT_RELRSZ, 16)]), None);
        // A table that is not in the file, and one that is said to go on behind its end.
        assert_eq!(found(&[(DT_RELR, 0x5000), (DT_RELRSZ, 16)]), None);
        let to_the_end = found(&[(DT_RELR, PACKED_AT), (DT_RELRSZ, u64::MAX)]);
        assert_eq!(to_the_end.map(|table| table.len()), Some(0x200));
    }

    /// A packed relocation in the code is a place that the loader writes to, like any
    /// other relocation there.
    #[test]
    fn a_packed_relocation_in_the_code_is_one_that_the_loader_applies() {
        // The words at 0x300 and 0x310 and the one at 0x3f8, which reaches into the code
        // from in front of it only if it is eight bytes wide.
        let file = file_with_dynamic(
            &[(DT_RELR, PACKED_AT), (DT_RELRSZ, 24)],
            &[0x300, 0b101, 0x37c],
        );
        let elf = Elf::parse(&file).expect("an ELF file");
        assert_eq!(
            relocated_by_the_loader(&elf, &file, 0x300, 0x380),
            [(0x300, 0x308), (0x310, 0x318), (0x37c, 0x384)]
        );
        assert_eq!(
            relocated_by_the_loader(&elf, &file, 0x308, 0x310),
            [] as [(u64, u64); 0]
        );
        assert_eq!(
            relocated_by_the_loader(&elf, &file, 0x380, 0x400),
            [(0x37c, 0x384)]
        );
    }

    #[test]
    fn eh_frame_parser_survives_garbage() {
        let image = Flat {
            base: 0,
            bytes: Vec::new(),
        };
        for seed in 0u8..=255 {
            let sec: Vec<u8> = (0..200u32)
                .map(|i| (i as u8).wrapping_mul(seed).wrapping_add(seed ^ 0x5a))
                .collect();
            let mut out = UnwindInfo::default();
            parse_eh_frame(&sec, 0x1000, &image, &mut out);
        }
    }
}
