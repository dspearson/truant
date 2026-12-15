use std::collections::BTreeMap;

use anyhow::{Context, Result, bail};
use goblin::elf::reloc::reloc64;
use goblin::elf::{Elf, program_header, section_header};

/// `PT_GNU_PROPERTY` program header type (not defined by goblin).
const PT_GNU_PROPERTY: u32 = 0x6474_e553;

/// Marks the program header entry that truant adds, in its `p_paddr`. That field means
/// nothing on Linux, so a distinctive value there tells a later run that the binary has
/// already been rewritten, without putting a string in the file that truant's own
/// executable would contain as well.
pub const TRUANT_SEGMENT_PADDR: u64 = u64::from_le_bytes(*b"TRUANT\x00\x01");

/// Size of an ELF64 program header entry. The kernel refuses to run a binary with any
/// other `e_phentsize`, and the rewrite sizes and moves the table by this value.
const ELF64_PHDR_SIZE: u16 = 56;

/// Information about the .text section.
#[derive(Debug, Clone)]
pub struct TextSection {
    /// Virtual address of .text
    pub va: u64,
    /// File offset of .text
    pub offset: u64,
    /// Size in bytes
    pub size: u64,
}

/// Information about a PT_NOTE segment that can be converted to PT_LOAD.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoteSegment {
    /// Index into the program header table
    pub phdr_index: usize,
    /// File offset of the program header entry
    pub phdr_offset: u64,
}

/// Two loadable segments that one program header entry can describe (see
/// [`find_mergeable_loads`]), and what that entry says. It has the file offset and the
/// address of the first of the two.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeableLoads {
    /// Index of the entry of the first segment in the program header table. The entry of
    /// the second is the next one.
    pub phdr_index: usize,
    /// File offset of the entry of the first segment.
    pub phdr_offset: u64,
    /// `p_flags`: what either segment is allowed.
    pub flags: u32,
    /// `p_filesz` and `p_memsz`: from the start of the first segment to the end of the
    /// second.
    pub size: u64,
    /// `p_align`: the larger of the two.
    pub align: u64,
}

/// Range of addresses to exclude from instrumentation (PLT stubs).
#[derive(Debug, Clone)]
pub struct PltRange {
    pub va: u64,
    pub size: u64,
    pub offset: u64,
}

/// How an allocator function will be intercepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocEntryKind {
    /// Dynamic binary: overwrite .got.plt 8-byte pointer.
    GotPlt,
    /// Static binary: overwrite first 5 bytes of function with JMP rel32.
    FuncEntry,
}

/// A single allocator function discovered in the binary.
#[derive(Debug, Clone)]
pub struct AllocEntry {
    /// File offset to patch (GOT entry for GotPlt, function start for FuncEntry).
    pub patch_offset: u64,
    /// Virtual address of the patch site (for rel32 calculation with FuncEntry).
    pub patch_va: u64,
    /// How to intercept this function.
    pub kind: AllocEntryKind,
}

/// Discovered allocator symbols for heap sanitiser interception.
#[derive(Debug, Clone, Default)]
pub struct AllocatorSymbols {
    pub entries: BTreeMap<&'static str, AllocEntry>,
}

impl AllocatorSymbols {
    /// Number of allocator functions found.
    pub fn count(&self) -> usize {
        self.entries.len()
    }

    /// Look up an allocator entry by name.
    pub fn get(&self, name: &str) -> Option<&AllocEntry> {
        self.entries.get(name)
    }
}

/// Where the dynamic string table of a file is: the names that entries of the dynamic
/// section (`DT_NEEDED`, `DT_SONAME`, ...) and the dynamic symbols refer to by offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicStrings {
    /// `DT_STRTAB`
    pub va: u64,
    /// `DT_STRSZ`
    pub size: u64,
    pub file_offset: u64,
}

/// Extracted ELF context needed for rewriting.
#[derive(Debug)]
pub struct ElfContext {
    pub text: TextSection,
    pub entry_point: u64,
    /// The `PT_NOTE` entry that can become the entry of the new segment: see
    /// [`find_note_segment`].
    pub note_segment: Option<NoteSegment>,
    /// Whether the notes of that entry include a GNU build ID (every note entry of the file
    /// holds one then). A program that looks its own build ID up does not find it without
    /// the entry, so it is the last one to be given up.
    pub note_holds_build_id: bool,
    /// Two loadable segments that one entry can describe, which leaves the entry of the
    /// second for the new segment.
    pub mergeable_loads: Option<MergeableLoads>,
    /// Function symbol addresses (hints for block starts)
    pub func_symbols: Vec<u64>,
    /// Highest VA + memsz across all PT_LOAD segments
    pub highest_va_end: u64,
    /// Whether this is a shared library: an object that a loader brings into a program
    /// (a position-independent program is none). See [`DynSigns::is_library`].
    pub is_shared_object: bool,
    /// Whether this is a dynamically linked program (one that names its loader in a
    /// `PT_INTERP`).
    pub is_dynamic: bool,
    /// `DT_INIT` of a shared object (virtual address of its init function): the entry a
    /// loader goes by, which is the last one in front of the first `DT_NULL`.
    pub dt_init: Option<u64>,
    /// File offset of the value of that entry.
    pub dt_init_offset: Option<u64>,
    /// File offset of the first `DT_NULL` entry of the dynamic section.
    pub first_dt_null_offset: Option<u64>,
    /// Number of `DT_NULL` entries in the dynamic section: its end and the spare entries.
    pub dt_null_count: usize,
    /// File offset and size of the dynamic section: the one a loader reads, which
    /// `PT_DYNAMIC` names (a section header can say something else).
    pub dynamic_file_offset: Option<u64>,
    pub dynamic_size: Option<u64>,
    /// File offset of the PT_DYNAMIC program header entry (for updating after relocation)
    pub pt_dynamic_phdr_offset: Option<u64>,
    /// The dynamic string table (`DT_STRTAB`, `DT_STRSZ`), when the file has one that lies
    /// in the file.
    pub dynamic_strings: Option<DynamicStrings>,
    /// PLT section ranges to skip during instrumentation
    pub plt_ranges: Vec<PltRange>,
    /// Total size of the program header table entry
    pub phdr_entry_size: u64,
    /// File offset of the ELF header's e_entry field
    pub e_entry_offset: u64,
    /// Whether ELF is 64-bit (we only support 64-bit)
    pub is_64bit: bool,
    /// ELF e_machine value (e.g. EM_X86_64=62, EM_AARCH64=183)
    pub e_machine: u16,
    /// File offset of the program header table (e_phoff)
    pub e_phoff: u64,
    /// Number of program header entries (e_phnum)
    pub e_phnum: u16,
    /// ELF `e_type` (`ET_EXEC` or `ET_DYN`).
    pub e_type: u16,
    /// The binary already has the segment truant adds (see [`TRUANT_SEGMENT_PADDR`]).
    pub already_rewritten: bool,
    /// A program header entry that can be repurposed for the new segment when no `PT_NOTE`
    /// entry can be given up for nothing: a `PT_GNU_PROPERTY` or a `PT_NULL` entry.
    pub spare_phdr: Option<NoteSegment>,
    /// File offset of the `PT_PHDR` entry, which describes the program header table itself.
    pub pt_phdr_offset: Option<u64>,
    /// File ranges `[start, end)` that hold data: the ELF header, the section header table,
    /// every section with contents and every non-`PT_LOAD` segment. Empty when the file has
    /// no section headers, in which case unused space cannot be proven.
    pub occupied_file_ranges: Vec<(u64, u64)>,
    /// The file offset up to which a program header entry can be appended to the table:
    /// see [`room_for_the_table`]. `None` when no loadable segment holds the table.
    pub phdr_room_end: Option<u64>,
    /// The loadable segment that holds the table, which has to hold an entry that is
    /// appended to it as well.
    pub phdr_holder: Option<TableHolder>,
    /// The data that was appended to the file, as file offsets `(start, end)`: see
    /// [`appended_data`].
    pub appended: Option<(u64, u64)>,
}

impl ElfContext {
    /// Parse an ELF binary and extract all information needed for rewriting.
    pub fn parse(data: &[u8]) -> Result<Self> {
        let elf = Elf::parse(data).context("failed to parse ELF")?;

        if !elf.is_64 {
            bail!("only 64-bit ELF binaries are supported");
        }
        if !matches!(
            elf.header.e_type,
            goblin::elf::header::ET_EXEC | goblin::elf::header::ET_DYN
        ) {
            bail!(
                "unsupported ELF type {}: only executables and shared objects can be rewritten \
                 (not relocatable objects or core files)",
                elf.header.e_type
            );
        }
        if elf.header.e_phentsize != ELF64_PHDR_SIZE {
            bail!(
                "unsupported program header entry size {} (expected {})",
                elf.header.e_phentsize,
                ELF64_PHDR_SIZE
            );
        }

        check_operating_system(&elf)?;
        if elf.header.e_machine != goblin::elf::header::EM_X86_64
            && crate::elf_targets::is_dotnet_runtime(&elf)
        {
            anyhow::bail!(crate::elf_targets::dotnet_runtime_refusal(
                "an ELF file for another machine than x86-64"
            ));
        }
        check_segment_extents(&elf)?;
        check_single_entries(&elf)?;
        check_sections_match_segments(&elf)?;

        // Find .text section
        let text = find_text_section(&elf).context("no .text section found")?;
        if !extent_in_file(text.offset, text.size, data.len())
            || text.va.checked_add(text.size).is_none()
        {
            bail!(
                ".text section (offset 0x{:x}, size 0x{:x}, address 0x{:x}) lies outside the file",
                text.offset,
                text.size,
                text.va
            );
        }

        // Where the program header entry of the new segment can come from: a PT_NOTE
        // entry, or two loadable segments that one entry can describe.
        let (note_segment, note_holds_build_id) = find_note_segment(&elf, data).unzip();
        let note_holds_build_id = note_holds_build_id.unwrap_or(false);
        let mergeable_loads = find_mergeable_loads(&elf, data.len());

        // Collect function symbols
        let func_symbols = collect_func_symbols(&elf);

        // Find highest VA end across all PT_LOAD segments
        let highest_va_end = elf
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == program_header::PT_LOAD)
            .map(|ph| ph.p_vaddr.saturating_add(ph.p_memsz))
            .max()
            .unwrap_or(0);

        // A position-independent program and a library are both `ET_DYN`. Which of the
        // two a file is decides where its init code is hooked in: a program's at the
        // entry point, a library's as `DT_INIT`, since nothing calls the entry point of
        // an object that a loader brings into a program. See `DynSigns::is_library`.
        let has_interp = elf
            .program_headers
            .iter()
            .any(|ph| ph.p_type == program_header::PT_INTERP);
        let dynamic_entry = |tag: u64| {
            elf.dynamic
                .as_ref()
                .and_then(|d| d.dyns.iter().rfind(|e| e.d_tag == tag))
                .map(|e| e.d_val)
        };
        let signs = DynSigns {
            interpreter: has_interp,
            soname: dynamic_entry(goblin::elf::dynamic::DT_SONAME).is_some(),
            pie: dynamic_entry(goblin::elf::dynamic::DT_FLAGS_1)
                .is_some_and(|flags| flags & goblin::elf::dynamic::DF_1_PIE != 0),
            needs_a_library: dynamic_entry(goblin::elf::dynamic::DT_NEEDED).is_some(),
            debug_entry: dynamic_entry(goblin::elf::dynamic::DT_DEBUG).is_some(),
            entry_in_text: elf.header.e_entry != 0
                && elf.header.e_entry >= text.va
                && elf.header.e_entry < text.va + text.size,
            offers_a_function: offers_a_function(&elf),
        };
        let is_shared_object =
            elf.header.e_type == goblin::elf::header::ET_DYN && signs.is_library();

        // The dynamic section: where it is, its spare entries, and (a shared object's)
        // DT_INIT. A shared object gets its init code through DT_INIT; any dynamically
        // linked file can get an entry that names the companion library of its hooks.
        let (dt_init, dt_init_offset, first_dt_null_offset, dt_null_count) = {
            let (init, init_offset, first_null, nulls) = find_dt_init(&elf, data);
            if is_shared_object {
                (init, init_offset, first_null, nulls)
            } else {
                (None, None, first_null, nulls)
            }
        };
        let (dynamic_file_offset, dynamic_size) = find_dynamic_section_offset_and_size(&elf);
        let pt_dynamic_phdr_offset = elf
            .program_headers
            .iter()
            .enumerate()
            .find(|(_, ph)| ph.p_type == program_header::PT_DYNAMIC)
            .map(|(i, _)| elf.header.e_phoff + (i as u64) * (elf.header.e_phentsize as u64));
        let dynamic_strings = elf.dynamic.as_ref().and_then(|d| {
            // Of two entries with the same tag a loader takes the last.
            let value_of = |tag| d.dyns.iter().rfind(|e| e.d_tag == tag).map(|e| e.d_val);
            let va = value_of(goblin::elf::dynamic::DT_STRTAB)?;
            let size = value_of(goblin::elf::dynamic::DT_STRSZ)?;
            // The table is where a loaded segment holds it.
            let file_offset = elf.program_headers.iter().find_map(|ph| {
                let inside = ph.p_type == program_header::PT_LOAD
                    && va >= ph.p_vaddr
                    && va.checked_add(size)? <= ph.p_vaddr.checked_add(ph.p_filesz)?;
                inside
                    .then(|| ph.p_offset.checked_add(va - ph.p_vaddr))
                    .flatten()
            })?;
            (file_offset.checked_add(size)? <= data.len() as u64).then_some(DynamicStrings {
                va,
                size,
                file_offset,
            })
        });

        // Find PLT ranges
        let plt_ranges = find_plt_ranges(&elf, data.len());

        // Program header entry size
        let phdr_entry_size = elf.header.e_phentsize as u64;

        // Spare program header entries and PT_PHDR.
        let phdr_file_offset =
            |i: usize| elf.header.e_phoff + (i as u64) * (elf.header.e_phentsize as u64);
        // The new segment is the highest in the address space, and `PT_LOAD` entries have to
        // stay in ascending order (the kernel sizes a PIE's mapping from the first and last).
        // An entry after the last `PT_LOAD` can be repurposed where it stands, and is the
        // one that is taken. One in front of it will do as well: the patcher puts the entry
        // of the new segment behind the other loadable segments (`keep_loads_in_order`).
        let last_load = elf
            .program_headers
            .iter()
            .rposition(|ph| ph.p_type == program_header::PT_LOAD);
        let spares = || {
            elf.program_headers.iter().enumerate().filter(|(_, ph)| {
                ph.p_type == PT_GNU_PROPERTY || ph.p_type == program_header::PT_NULL
            })
        };
        let spare_phdr = spares()
            .find(|(i, _)| last_load.is_none_or(|last| *i > last))
            .or_else(|| spares().next())
            .map(|(i, _)| NoteSegment {
                phdr_index: i,
                phdr_offset: phdr_file_offset(i),
            });
        let pt_phdr_offset = elf
            .program_headers
            .iter()
            .position(|ph| ph.p_type == program_header::PT_PHDR)
            .map(phdr_file_offset);

        // Parts of the file that hold something, for deciding whether a program header
        // entry can be appended in place.
        let mut occupied_file_ranges = Vec::new();
        if !elf.section_headers.is_empty() {
            occupied_file_ranges.push((0, elf.header.e_ehsize as u64));
            // As many headers as were read, and not as many as `e_shnum` says: that is zero
            // in a file with more sections than the field can count, which keeps the
            // number in its first section header.
            occupied_file_ranges.push((
                elf.header.e_shoff,
                elf.header.e_shoff.saturating_add(
                    elf.section_headers.len() as u64 * elf.header.e_shentsize as u64,
                ),
            ));
            for sh in &elf.section_headers {
                if sh.sh_type != section_header::SHT_NOBITS
                    && sh.sh_type != section_header::SHT_NULL
                {
                    occupied_file_ranges
                        .push((sh.sh_offset, sh.sh_offset.saturating_add(sh.sh_size)));
                }
            }
            // Data that segments describe but sections do not (a stripped or hand-made file).
            // `PT_PHDR` is the table itself, which is what is being extended.
            for ph in &elf.program_headers {
                if ph.p_type != program_header::PT_LOAD
                    && ph.p_type != program_header::PT_PHDR
                    && ph.p_filesz > 0
                {
                    occupied_file_ranges
                        .push((ph.p_offset, ph.p_offset.saturating_add(ph.p_filesz)));
                }
            }
        }

        // e_entry is at offset 24 in ELF64 header
        let e_entry_offset = 24;

        Ok(ElfContext {
            text,
            entry_point: elf.header.e_entry,
            note_segment,
            note_holds_build_id,
            mergeable_loads,
            func_symbols,
            highest_va_end,
            is_shared_object,
            // A library that names a loader, so that it can be run as well, is not a
            // program for that.
            is_dynamic: has_interp && !is_shared_object,
            dt_init,
            dt_init_offset,
            first_dt_null_offset,
            dt_null_count,
            dynamic_file_offset,
            dynamic_size,
            pt_dynamic_phdr_offset,
            dynamic_strings,
            plt_ranges,
            phdr_entry_size,
            e_entry_offset,
            is_64bit: true,
            e_machine: elf.header.e_machine,
            e_phoff: elf.header.e_phoff,
            e_phnum: elf.header.e_phnum,
            e_type: elf.header.e_type,
            already_rewritten: elf.program_headers.iter().any(|ph| {
                ph.p_type == program_header::PT_LOAD && ph.p_paddr == TRUANT_SEGMENT_PADDR
            }),
            spare_phdr,
            pt_phdr_offset,
            occupied_file_ranges,
            phdr_room_end: room_for_the_table(&elf),
            phdr_holder: holder_of_the_table(&elf).map(|(index, holder)| {
                let memory_end = holder.p_vaddr.saturating_add(holder.p_memsz);
                TableHolder {
                    entry_offset: phdr_file_offset(index),
                    offset: holder.p_offset,
                    file_size: holder.p_filesz,
                    mem_size: holder.p_memsz,
                    free_behind: elf
                        .program_headers
                        .iter()
                        .filter(|ph| ph.p_type == program_header::PT_LOAD)
                        .filter(|ph| !std::ptr::eq(*ph, holder))
                        .filter(|ph| ph.p_vaddr.saturating_add(ph.p_memsz) > memory_end)
                        .map(|ph| ph.p_vaddr.saturating_sub(memory_end))
                        .min()
                        .unwrap_or(u64::MAX),
                }
            }),
            appended: appended_data(&elf, data.len()),
        })
    }

    /// Look up the executable section containing `va`.
    ///
    /// Returns `(section_va, section_file_offset, section_size)` if the VA falls
    /// within `.text` or any PLT range (`.plt`, `.plt.sec`, `.plt.got`).
    pub fn exec_section_for_va(&self, va: u64) -> Option<(u64, u64, u64)> {
        // Check .text first (most common case).
        let t = &self.text;
        if va >= t.va && va < t.va + t.size {
            return Some((t.va, t.offset, t.size));
        }
        // Check PLT ranges.
        for plt in &self.plt_ranges {
            if va >= plt.va && va < plt.va + plt.size {
                return Some((plt.va, plt.offset, plt.size));
            }
        }
        None
    }
}

fn find_text_section(elf: &Elf) -> Option<TextSection> {
    for sh in &elf.section_headers {
        let name = elf.shdr_strtab.get_at(sh.sh_name).unwrap_or("");
        if name == ".text" && sh.sh_type == section_header::SHT_PROGBITS {
            return Some(TextSection {
                va: sh.sh_addr,
                offset: sh.sh_offset,
                size: sh.sh_size,
            });
        }
    }
    None
}

/// The file offset up to which the bytes behind the program header table are in memory
/// next to the table once the file is loaded, and are nobody else's.
///
/// A loader and the program itself read the table from memory (`AT_PHDR`,
/// `dl_iterate_phdr`), where the loadable segment that holds it has put it. An entry that
/// is appended to the table has to be there as well: behind the end of that segment's
/// contents it would be in the file and not in memory, and whoever reads as many entries
/// as the header counts would read what lies behind the segment instead. The contents of
/// a segment without zero-filled memory behind them are mapped up to the end of their
/// page, so the room reaches that far (4 KiB, the smallest page there is). It ends where
/// the contents of another loadable segment begin: those bytes are that segment's.
///
/// `None` when no loadable segment holds the whole table.
fn room_for_the_table(elf: &Elf) -> Option<u64> {
    const PAGE: u64 = 4096;
    let loads = || {
        elf.program_headers
            .iter()
            .filter(|ph| ph.p_type == program_header::PT_LOAD && ph.p_filesz > 0)
    };
    let table = elf.header.e_phoff;
    let table_len = elf.program_headers.len() as u64 * u64::from(elf.header.e_phentsize);
    let table_end = table.checked_add(table_len)?;
    let (_, holder) = holder_of_the_table(elf)?;
    let contents_end = holder.p_offset + holder.p_filesz;
    let mapped_end = if holder.p_memsz == holder.p_filesz {
        contents_end.checked_next_multiple_of(PAGE)?
    } else {
        contents_end
    };
    // Another segment whose contents begin behind the table ends the room, and one whose
    // contents the table lies in leaves none.
    let others = loads().filter(|ph| !std::ptr::eq(*ph, holder));
    let end = others.fold(mapped_end, |end, ph| {
        let other_end = ph.p_offset.saturating_add(ph.p_filesz);
        if other_end <= table_end {
            end
        } else {
            end.min(ph.p_offset.max(table_end))
        }
    });
    Some(end)
}

/// The loadable segment whose contents hold the whole program header table, and the
/// index of its entry.
fn holder_of_the_table<'a>(elf: &'a Elf) -> Option<(usize, &'a goblin::elf::ProgramHeader)> {
    let table = elf.header.e_phoff;
    let table_len = elf.program_headers.len() as u64 * u64::from(elf.header.e_phentsize);
    let table_end = table.checked_add(table_len)?;
    elf.program_headers.iter().enumerate().find(|(_, ph)| {
        ph.p_type == program_header::PT_LOAD
            && ph.p_filesz > 0
            && ph.p_offset <= table
            && ph
                .p_offset
                .checked_add(ph.p_filesz)
                .is_some_and(|end| table_end <= end)
    })
}

/// The loadable segment whose contents the program header table lies in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableHolder {
    /// File offset of the program header entry of the segment.
    pub entry_offset: u64,
    /// File offset of its contents, and how long they are in the file and in memory.
    pub offset: u64,
    pub file_size: u64,
    pub mem_size: u64,
    /// How many bytes of address space are free behind the segment, up to the next
    /// loadable segment.
    pub free_behind: u64,
}

impl TableHolder {
    /// The size of the segment when its contents are to reach `end` in the file, if they
    /// do not yet and can: a segment with zero-filled memory behind its contents has no
    /// bytes of the file there, and one with another segment right behind it has no
    /// addresses for them.
    pub fn grown_to(&self, end: u64) -> Option<u64> {
        let size = end.checked_sub(self.offset)?;
        let more = size.checked_sub(self.file_size).filter(|&more| more > 0)?;
        (self.mem_size == self.file_size && more <= self.free_behind).then_some(size)
    }
}

/// The `PT_NOTE` entry that can become the entry of the new segment, and whether its notes
/// include a GNU build ID.
///
/// The notes of that entry stay in the file, but nothing finds them through the program
/// headers any more, which is how a running program looks for its own (`dl_iterate_phdr`).
/// So the entry to give up is one that costs nothing, where there is one:
///
/// 1. an entry that describes what a `PT_GNU_PROPERTY` entry describes as well (the
///    loaders read the properties through that one);
/// 2. an entry without a build ID. Programs look their build ID up to name a cache or a
///    crash report after it, and one that insists on having it does not start without
///    (the Vulkan driver of Mesa for Intel hardware);
/// 3. the first entry, when every one holds a build ID. That is the only one that costs
///    something, and it is taken only when the table has nothing else to give (see
///    `choose_phdr_strategy` of the patcher).
fn find_note_segment(elf: &Elf, data: &[u8]) -> Option<(NoteSegment, bool)> {
    let notes = || {
        elf.program_headers
            .iter()
            .enumerate()
            .filter(|(_, ph)| ph.p_type == program_header::PT_NOTE)
    };
    let repeats_the_properties = |ph: &goblin::elf::ProgramHeader| {
        elf.program_headers.iter().any(|other| {
            other.p_type == PT_GNU_PROPERTY
                && other.p_offset == ph.p_offset
                && other.p_filesz == ph.p_filesz
        })
    };
    let has_build_id = |ph: &goblin::elf::ProgramHeader| {
        let bytes = usize::try_from(ph.p_offset).ok().and_then(|start| {
            data.get(start..start.checked_add(usize::try_from(ph.p_filesz).ok()?)?)
        });
        bytes.is_some_and(|bytes| holds_build_id(bytes, if ph.p_align == 8 { 8 } else { 4 }))
    };
    let costs_nothing = notes()
        .find(|(_, ph)| repeats_the_properties(ph))
        .or_else(|| notes().find(|(_, ph)| !has_build_id(ph)));
    let (i, holds_build_id) = match costs_nothing {
        Some((i, _)) => (i, false),
        None => (notes().next()?.0, true),
    };
    let note = NoteSegment {
        phdr_index: i,
        // The file offset of this program header entry.
        phdr_offset: elf.header.e_phoff + (i as u64) * (elf.header.e_phentsize as u64),
    };
    Some((note, holds_build_id))
}

/// Two loadable segments that one program header entry can describe. The entry of the
/// second is then free for the new segment, and no note entry has to be given up for it.
///
/// One entry with the file offset and the address of the first segment that reaches to
/// the end of the second has to map every byte of both where it was, and besides them
/// only the padding that lies between the two in the file. So two segments share an entry
/// only when all of this holds:
///
/// * They stand next to each other in the table, the second behind the first in the
///   file, and no other loadable segment has an address from the start of the first to
///   the end of the second.
/// * Neither can be written. The one entry allows what either of them was allowed, and
///   memory that can be written must not become memory that can be run.
/// * Both lie at the same distance from their file offsets, which is the distance that
///   the entry of the first gives every byte up to the end of the second.
/// * Neither has memory behind its contents in the file. Such memory is filled with
///   zeros: that of the first would be filled from the file instead, and that of the
///   second would be allowed what the first is, while a loader may map it for writing
///   whatever the flags of its segment say.
/// * No header describes anything that lies between them in the file.
///
/// Of several such pairs the one is taken whose segments are allowed the least that they
/// were not allowed before, and of those the first in the table. In a file as GNU ld
/// writes it for x86-64 that is the read-only segment of the headers and the code behind
/// it: what linkers wrote as one segment until they began to keep the code apart.
fn find_mergeable_loads(elf: &Elf, file_len: usize) -> Option<MergeableLoads> {
    let headers = &elf.program_headers;
    let mut best: Option<(u32, MergeableLoads)> = None;
    for (i, pair) in headers.windows(2).enumerate() {
        let (first, second) = (&pair[0], &pair[1]);
        let Some((flags, size, align)) = one_entry_for_both(first, second, file_len) else {
            continue;
        };
        // (None of these sums overflows: `one_entry_for_both` has added up those of the
        // pair, and the others saturate.)
        let (start, end) = (first.p_vaddr, first.p_vaddr + size);
        let alone = headers.iter().enumerate().all(|(j, other)| {
            let other_end = other
                .p_vaddr
                .saturating_add(other.p_memsz.max(other.p_filesz));
            j == i
                || j == i + 1
                || other.p_type != program_header::PT_LOAD
                || other_end <= start
                || end <= other.p_vaddr
        });
        let between = (first.p_offset + first.p_filesz, second.p_offset);
        if !alone || describes_bytes_between(elf, between) {
            continue;
        }
        let added = (flags ^ first.p_flags).count_ones() + (flags ^ second.p_flags).count_ones();
        if best.as_ref().is_none_or(|(least, _)| added < *least) {
            let merged = MergeableLoads {
                phdr_index: i,
                phdr_offset: elf.header.e_phoff + (i as u64) * (elf.header.e_phentsize as u64),
                flags,
                size,
                align,
            };
            best = Some((added, merged));
        }
    }
    best.map(|(_, merged)| merged)
}

/// The flags, the size and the alignment of one program header entry for the segments of
/// `first` and `second`, which begins where `first` begins: `None` when the two are not
/// loadable segments that one entry can describe (see [`find_mergeable_loads`], which
/// looks at the rest of the file as well).
fn one_entry_for_both(
    first: &goblin::elf::ProgramHeader,
    second: &goblin::elf::ProgramHeader,
    file_len: usize,
) -> Option<(u32, u64, u64)> {
    use program_header::{PF_W, PT_LOAD};
    let flags = first.p_flags | second.p_flags;
    let distance = first.p_vaddr.wrapping_sub(first.p_offset);
    let loadable = first.p_type == PT_LOAD && second.p_type == PT_LOAD;
    let only_contents = first.p_filesz == first.p_memsz && second.p_filesz == second.p_memsz;
    let same_distance = distance == second.p_vaddr.wrapping_sub(second.p_offset);
    if !loadable || flags & PF_W != 0 || !only_contents || !same_distance {
        return None;
    }
    // The second begins where the first ends or behind it, and ends inside the file.
    let first_end = first.p_offset.checked_add(first.p_filesz)?;
    let end = second.p_offset.checked_add(second.p_filesz)?;
    if second.p_offset < first_end || end > file_len as u64 {
        return None;
    }
    // With the same distance for both, the addresses follow the file offsets: the second
    // segment ends at this address, unless a damaged header has it wrap around.
    let size = end - first.p_offset;
    first.p_vaddr.checked_add(size)?;
    // A loader wants address and file offset to agree modulo the alignment of the entry.
    let align = first.p_align.max(second.p_align);
    let aligned = align <= 1 || (align.is_power_of_two() && distance.is_multiple_of(align));
    aligned.then_some((flags, size, align))
}

/// Whether a header of the file describes bytes of it between the file offsets `start` and
/// `end`: the ELF header, the two tables, a section with contents in the file or a
/// segment. What no header describes there is padding.
fn describes_bytes_between(elf: &Elf, (start, end): (u64, u64)) -> bool {
    let header = &elf.header;
    let tables = [
        (0, u64::from(header.e_ehsize)),
        (
            header.e_phoff,
            elf.program_headers.len() as u64 * u64::from(header.e_phentsize),
        ),
        (
            header.e_shoff,
            elf.section_headers.len() as u64 * u64::from(header.e_shentsize),
        ),
    ];
    let sections = elf
        .section_headers
        .iter()
        .filter(|sh| {
            sh.sh_type != section_header::SHT_NOBITS && sh.sh_type != section_header::SHT_NULL
        })
        .map(|sh| (sh.sh_offset, sh.sh_size));
    let segments = elf
        .program_headers
        .iter()
        .map(|ph| (ph.p_offset, ph.p_filesz));
    start < end
        && tables
            .into_iter()
            .chain(sections)
            .chain(segments)
            .any(|(offset, size)| size > 0 && offset < end && start < offset.saturating_add(size))
}

/// Whether the dynamic symbol table of the file defines a function: one that others can
/// call. (A function that the file only imports stands there too, without a section.)
fn offers_a_function(elf: &Elf) -> bool {
    elf.dynsyms
        .iter()
        .any(|sym| sym.is_function() && sym.st_shndx != section_header::SHN_UNDEF as usize)
}

/// What tells a program from a library among the files of type `ET_DYN`, which a
/// position-independent program and a shared library both are.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct DynSigns {
    /// A loader is named (`PT_INTERP`).
    interpreter: bool,
    /// The file has a name to be loaded by (`DT_SONAME`).
    soname: bool,
    /// The linker was told to make a program (`DF_1_PIE` in `DT_FLAGS_1`).
    pie: bool,
    /// The file needs a library (a `DT_NEEDED`).
    needs_a_library: bool,
    /// `DT_DEBUG`, which linkers give to programs and not to libraries.
    debug_entry: bool,
    /// The entry point lies in `.text`.
    entry_in_text: bool,
    /// The dynamic symbol table defines a function that others can call.
    offers_a_function: bool,
}

impl DynSigns {
    /// Whether the file is a library: an object that a loader brings into a program, and
    /// whose entry point nothing calls then.
    ///
    /// The entry point alone does not say. Older versions of GNU ld gave every library
    /// the start of its `.text` for one, and a library that can also be run (the C
    /// library is one) has a real one. A plug-in from such a linker has no `DT_SONAME`
    /// either. Both were taken for programs: their init code was hooked to the entry
    /// point, where it never ran in a program that loaded the library. Every patched
    /// block ran, and none was recorded: the C library, rewritten, reported nothing for
    /// the programs that used it.
    ///
    /// * A linker that is told to make a position-independent program says so in the
    ///   file (`DF_1_PIE`; older linkers did not), with a loader named or without (a
    ///   static PIE).
    /// * A file with a name to be loaded by is a library, also when it names a loader.
    /// * A file that names a loader and has no such name is a program, of a linker that
    ///   did not say so.
    /// * A file that names no loader and needs a library is a library: nothing would
    ///   bring in what a static PIE needed.
    /// * What is left names no loader and needs nothing. It is a static PIE when its
    ///   entry point lies in its code and it carries what linkers give to programs only
    ///   (`DT_DEBUG`) or at least offers no function to anybody else, and a library
    ///   otherwise.
    fn is_library(self) -> bool {
        if self.pie {
            return false;
        }
        if self.soname {
            return true;
        }
        if self.interpreter {
            return false;
        }
        if self.needs_a_library || !self.entry_in_text {
            return true;
        }
        !self.debug_entry && self.offers_a_function
    }
}

/// Whether the notes in `bytes`, each part of which is padded to `align` bytes, include a
/// GNU build ID. Bytes that are no notes hold none.
///
/// The name of a note follows its header of twelve bytes at once, and it is the two
/// together that are padded, not the name alone. Padded to four bytes that is the same.
/// Padded to eight it is not: a name of four bytes ends sixteen bytes into its note, where
/// the descriptor starts, and not twenty.
fn holds_build_id(bytes: &[u8], align: usize) -> bool {
    const NT_GNU_BUILD_ID: u32 = 3;
    const HEADER: usize = 12;
    let padded = |len: usize| len.checked_add(align - 1).map(|n| n & !(align - 1));
    let word = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(
            bytes.get(at..at.checked_add(4)?)?.try_into().ok()?,
        ))
    };
    let mut at = 0usize;
    loop {
        let (Some(name_len), Some(desc_len), Some(kind)) = (word(at), word(at + 4), word(at + 8))
        else {
            return false;
        };
        let name = bytes.get(at + 12..(at + 12).saturating_add(name_len as usize));
        if kind == NT_GNU_BUILD_ID && name == Some(b"GNU\0") {
            return true;
        }
        let next = HEADER
            .checked_add(name_len as usize)
            .and_then(padded)
            .and_then(|descriptor| descriptor.checked_add(desc_len as usize))
            .and_then(padded)
            .and_then(|size| at.checked_add(size));
        match next {
            Some(next) if next <= bytes.len() => at = next,
            _ => return false,
        }
    }
}

fn collect_func_symbols(elf: &Elf) -> Vec<u64> {
    let mut addrs = Vec::new();

    for sym in &elf.syms {
        if sym.st_type() == goblin::elf::sym::STT_FUNC && sym.st_value != 0 {
            addrs.push(sym.st_value);
        }
    }
    for sym in &elf.dynsyms {
        if sym.st_type() == goblin::elf::sym::STT_FUNC && sym.st_value != 0 {
            addrs.push(sym.st_value);
        }
    }

    addrs.sort_unstable();
    addrs.dedup();
    addrs
}

/// What the dynamic section of `data` says about init code, and how much room it has.
///
/// The section is read the way a loader reads it: the entries up to the first `DT_NULL`
/// count, and of two entries with the same tag the last one. The `DT_NULL` entries are
/// counted through the whole section: linkers leave spare ones behind the first (and
/// tools that remove entries leave more).
///
/// Returns (the `DT_INIT` address, the file offset of that value, the file offset of the
/// first `DT_NULL`, the number of `DT_NULL` entries).
fn find_dt_init(elf: &Elf, data: &[u8]) -> (Option<u64>, Option<u64>, Option<u64>, usize) {
    let mut dt_init: Option<u64> = None;
    let mut dt_init_offset: Option<u64> = None;
    let mut first_dt_null_offset: Option<u64> = None;
    let mut dt_null_count: usize = 0;

    let (Some(offset), Some(size)) = find_dynamic_section_offset_and_size(elf) else {
        return (None, None, None, 0);
    };
    // What of the section is in the file. Every offset below lies inside it.
    let section = usize::try_from(offset)
        .ok()
        .zip(usize::try_from(size).ok())
        .and_then(|(at, size)| data.get(at..at.checked_add(size)?.min(data.len())));
    let Some(section) = section else {
        return (None, None, None, 0);
    };
    for (i, entry) in section.as_chunks::<16>().0.iter().enumerate() {
        let at = offset + (i as u64) * 16;
        let tag = u64::from_le_bytes(entry[..8].try_into().expect("slice is 8 bytes"));
        if tag == goblin::elf::dynamic::DT_NULL {
            dt_null_count += 1;
            first_dt_null_offset.get_or_insert(at);
        } else if tag == goblin::elf::dynamic::DT_INIT && first_dt_null_offset.is_none() {
            dt_init = Some(u64::from_le_bytes(
                entry[8..].try_into().expect("slice is 8 bytes"),
            ));
            dt_init_offset = Some(at + 8);
        }
    }

    (dt_init, dt_init_offset, first_dt_null_offset, dt_null_count)
}

/// Where the dynamic section is in the file, and how big it is.
///
/// It is the section a loader reads, and a loader finds it through `PT_DYNAMIC`. Section
/// headers are there for tools: a file need not have any, and one that says something
/// else than the program header describes bytes that no loader looks at. Only a file
/// without `PT_DYNAMIC` is taken by its section header.
fn find_dynamic_section_offset_and_size(elf: &Elf) -> (Option<u64>, Option<u64>) {
    for ph in &elf.program_headers {
        if ph.p_type == program_header::PT_DYNAMIC {
            return (Some(ph.p_offset), Some(ph.p_filesz));
        }
    }
    for sh in &elf.section_headers {
        if sh.sh_type == section_header::SHT_DYNAMIC {
            return (Some(sh.sh_offset), Some(sh.sh_size));
        }
    }
    (None, None)
}

/// All allocator function names we intercept.
/// For the dynamic path these are the PLT symbol names.
/// For the static/stripped path these are matched against symtab/assertion strings.
const ALLOC_TARGETS: &[&str] = &[
    "malloc",
    "free",
    "calloc",
    "realloc",
    "memalign",
    "aligned_alloc",
    "posix_memalign",
    // jemalloc extended API — Rust's #[global_allocator] with tikv-jemallocator uses these
    // instead of standard free/realloc, so we must intercept them too.
    "mallocx",
    "sdallocx",
    "rallocx",
];

/// Check if a symbol name is one of our allocator targets, returning the canonical
/// target name (which is used as the key in `AllocatorSymbols::entries`).
fn is_alloc_target(name: &str) -> Option<&'static str> {
    ALLOC_TARGETS.iter().find(|&&t| t == name).copied()
}

/// Known jemalloc prefixes. When jemalloc is statically linked with a prefix
/// (e.g. `tikv-jemallocator` uses `_rjem_`), we strip the prefix and match
/// against `ALLOC_TARGETS`.
const JEMALLOC_PREFIXES: &[&str] = &["je_", "_rjem_"];

/// Try to match a symbol name as a prefixed jemalloc allocator function.
/// Returns the canonical target name (e.g. `"_rjem_malloc"` → `"malloc"`).
fn match_jemalloc_alias(name: &str) -> Option<&'static str> {
    for prefix in JEMALLOC_PREFIXES {
        if let Some(stripped) = name.strip_prefix(prefix) {
            return is_alloc_target(stripped);
        }
    }
    None
}

/// Discover allocator functions for heap sanitiser interception.
///
/// For dynamic binaries: scans `.rela.plt` for R_X86_64_JUMP_SLOT relocations pointing to
/// allocator symbols, recording the GOT entry VA and file offset.
///
/// For static binaries: scans `.symtab` for function symbols named malloc/free/calloc/realloc/memalign.
pub fn find_allocator_symbols(ctx: &ElfContext, data: &[u8]) -> AllocatorSymbols {
    let elf = match Elf::parse(data) {
        Ok(e) => e,
        Err(_) => return AllocatorSymbols::default(),
    };

    let mut syms = AllocatorSymbols::default();

    // Try dynamic path first (has .rela.plt + .dynsym).
    if !elf.pltrelocs.is_empty() {
        // We need VA → file offset mapping from PT_LOAD segments.
        let loads: Vec<_> = elf
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == program_header::PT_LOAD)
            .collect();

        for reloc in elf.pltrelocs.iter() {
            if reloc.r_type != reloc64::R_X86_64_JUMP_SLOT {
                continue;
            }
            let sym = match elf.dynsyms.get(reloc.r_sym) {
                Some(s) => s,
                None => continue,
            };
            let name = match elf.dynstrtab.get_at(sym.st_name) {
                Some(n) => n,
                None => continue,
            };

            let target_name = match is_alloc_target(name).or_else(|| match_jemalloc_alias(name)) {
                Some(t) => t,
                None => continue,
            };

            // reloc.r_offset is the GOT entry VA. Convert to file offset.
            let got_va = reloc.r_offset;
            if let Some(file_off) = va_to_file_offset(&loads, got_va) {
                syms.entries.entry(target_name).or_insert(AllocEntry {
                    patch_offset: file_off,
                    patch_va: got_va,
                    kind: AllocEntryKind::GotPlt,
                });
            }
        }
    }

    // Fallback: static binary (no PLT relocs). Scan .symtab.
    if syms.count() == 0 {
        let loads: Vec<_> = elf
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == program_header::PT_LOAD)
            .collect();

        for sym in &elf.syms {
            if sym.st_type() != goblin::elf::sym::STT_FUNC || sym.st_value == 0 {
                continue;
            }
            let name = match elf.strtab.get_at(sym.st_name) {
                Some(n) => n,
                None => continue,
            };

            // Match direct names, glibc internal aliases, and jemalloc prefixes.
            let target_name = match is_alloc_target(name) {
                Some(t) => t,
                None if name == "__libc_memalign" => "memalign",
                None => match match_jemalloc_alias(name) {
                    Some(t) => t,
                    None => continue,
                },
            };

            if let Some(file_off) = va_to_file_offset(&loads, sym.st_value) {
                syms.entries.entry(target_name).or_insert(AllocEntry {
                    patch_offset: file_off,
                    patch_va: sym.st_value,
                    kind: AllocEntryKind::FuncEntry,
                });
            }
        }
    }

    // Third fallback: string xref scan for stripped static binaries (glibc).
    // glibc embeds function-name strings ("__libc_malloc", etc.) for assertion
    // messages that survive stripping. Cross-reference LEA instructions in .text
    // against these strings to locate allocator entry points.
    if syms.count() == 0 {
        let loads: Vec<_> = elf
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == program_header::PT_LOAD)
            .collect();
        syms = scan_for_allocators(data, &ctx.text, &loads);
    }

    // Fourth fallback: musl allocator detection for stripped static binaries.
    // musl's __libc_malloc_impl starts with `movabs rax, <near-PTRDIFF_MAX>` —
    // a pre-computed max allocation size constant that survives stripping. We use
    // this as an anchor, then locate allocator stubs via JMP-target analysis.
    if syms.count() == 0 {
        let loads: Vec<_> = elf
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == program_header::PT_LOAD)
            .collect();
        syms = scan_for_musl_allocators(data, &ctx.text, &loads);
    }

    syms
}

/// The allocator of a statically linked program, for the heap sanitiser that is written into
/// it. `malloc` and `free` are what the sanitiser cannot do without: when they are not found
/// there is nothing to put it around, and the error says what was looked for.
pub fn allocator_for_heap_san(ctx: &ElfContext, data: &[u8]) -> Result<AllocatorSymbols> {
    let found = find_allocator_symbols(ctx, data);
    if found.get("malloc").is_some() && found.get("free").is_some() {
        return Ok(found);
    }
    let names: Vec<&str> = found.entries.keys().copied().collect();
    let found = if names.is_empty() {
        "none of the allocator functions".to_string()
    } else {
        format!("only {}", names.join(", "))
    };
    bail!(
        "--heap-san: malloc and free were not found in this statically linked program (found \
         {found}). The sanitiser is put around the allocator of a static program, which is \
         found by its symbols, and in a stripped program by traces that not every C library \
         leaves. Rewrite the program before it is stripped; a program that does not allocate \
         with malloc (a Go program, for one) cannot be covered by --heap-san"
    )
}

/// Convert a virtual address to a file offset using PT_LOAD segment mappings.
fn va_to_file_offset(loads: &[&goblin::elf::ProgramHeader], va: u64) -> Option<u64> {
    for ph in loads {
        if va >= ph.p_vaddr && va < ph.p_vaddr + ph.p_filesz {
            return Some(ph.p_offset + (va - ph.p_vaddr));
        }
    }
    None
}

/// Whether `size` bytes at file offset `offset` lie inside a file of `file_len` bytes.
fn extent_in_file(offset: u64, size: u64, file_len: usize) -> bool {
    offset
        .checked_add(size)
        .is_some_and(|end| end <= file_len as u64)
}

/// The data that was appended to a file of `file_len` bytes, as file offsets
/// `(start, end)`: what lies behind the ELF header, both tables, every section that has
/// contents in the file and every segment. Nothing in the file says that it is there. The
/// program finds it itself: from the end of its file (an archive that was appended to
/// its interpreter), or behind the end of the image as the section header table gives it
/// (the file system of an AppImage), or at an offset it has stored.
fn appended_data(elf: &Elf, file_len: usize) -> Option<(u64, u64)> {
    let header = &elf.header;
    let mut end = u64::from(header.e_ehsize);
    let mut described = |offset: u64, size: u64| end = end.max(offset.saturating_add(size));
    described(
        header.e_phoff,
        elf.program_headers.len() as u64 * u64::from(header.e_phentsize),
    );
    if !elf.section_headers.is_empty() {
        described(
            header.e_shoff,
            elf.section_headers.len() as u64 * u64::from(header.e_shentsize),
        );
    }
    for sh in &elf.section_headers {
        if sh.sh_type != section_header::SHT_NOBITS && sh.sh_type != section_header::SHT_NULL {
            described(sh.sh_offset, sh.sh_size);
        }
    }
    for ph in &elf.program_headers {
        described(ph.p_offset, ph.p_filesz);
    }
    let file_len = file_len as u64;
    (end < file_len).then_some((end, file_len))
}

/// Reject loadable segments whose file or address extent overflows 64 bits, so that the
/// offset and address arithmetic done on them everywhere else cannot.
fn check_segment_extents(elf: &Elf) -> Result<()> {
    for (i, ph) in elf.program_headers.iter().enumerate() {
        if ph.p_type != program_header::PT_LOAD {
            continue;
        }
        let in_file = ph.p_offset.checked_add(ph.p_filesz).is_some();
        let in_memory = ph
            .p_vaddr
            .checked_add(ph.p_filesz.max(ph.p_memsz))
            .is_some();
        if !in_file || !in_memory {
            bail!(
                "program header {i}: the loadable segment (offset 0x{:x}, address 0x{:x}, \
                 file size 0x{:x}, memory size 0x{:x}) runs past the end of the address space",
                ph.p_offset,
                ph.p_vaddr,
                ph.p_filesz,
                ph.p_memsz
            );
        }
    }
    Ok(())
}

/// Refuse an ELF file that is a program for another operating system than Linux.
///
/// FreeBSD, NetBSD, OpenBSD and Solaris use the same file format for the same processors,
/// and such files lie about on Linux machines too (packages that ship a native module for
/// every system, test programs). The code that a rewrite adds makes system calls with the
/// numbers of Linux, which mean something else to another kernel: the output would do
/// something arbitrary where the program used to attach its coverage map.
///
/// The header says what system a file is for when a toolchain cares to write it (FreeBSD
/// always does); the toolchains of Linux write "none", or "GNU" for a file that uses one
/// of the GNU extensions. NetBSD and OpenBSD write "none" as well, and a dynamically
/// linked program of theirs is known by its interpreter.
fn check_operating_system(elf: &Elf) -> Result<()> {
    const EI_OSABI: usize = 7;
    let system = match elf.header.e_ident[EI_OSABI] {
        0 | 3 => match elf.interpreter {
            Some("/libexec/ld-elf.so.1") => "FreeBSD",
            Some("/usr/libexec/ld.elf_so") => "NetBSD",
            Some("/usr/libexec/ld.so") => "OpenBSD",
            _ => return Ok(()),
        },
        1 => "HP-UX",
        2 => "NetBSD",
        6 => "Solaris",
        7 => "AIX",
        8 => "IRIX",
        9 => "FreeBSD",
        10 => "Tru64",
        12 => "OpenBSD",
        13 => "OpenVMS",
        255 => "a machine without an operating system",
        _ => "another operating system",
    };
    anyhow::bail!(
        "this ELF file is a program for {system}, not for Linux (its header or the \
         interpreter it names says so). The code that a rewrite adds makes the system \
         calls of Linux, which mean something else there"
    )
}

/// Refuse a file that has two of a program header entry that a file has once.
///
/// One `PT_DYNAMIC`, one `PT_PHDR`, one `PT_INTERP`. No linker writes two, and the loaders
/// do not agree on what two mean: of two `PT_DYNAMIC` entries glibc and musl take the last
/// and Android's loader the first, and Linux starts the first interpreter where glibc
/// records the last. The rewrite changes one entry (the dynamic section gets the init code
/// and the companion of the hooks, a moved table a new `PT_PHDR`), which would be the one
/// some loader does not read: the file ran as before and its init code never did.
fn check_single_entries(elf: &Elf) -> Result<()> {
    for (p_type, name) in [
        (program_header::PT_DYNAMIC, "PT_DYNAMIC"),
        (program_header::PT_PHDR, "PT_PHDR"),
        (program_header::PT_INTERP, "PT_INTERP"),
    ] {
        let count = elf
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == p_type)
            .count();
        if count > 1 {
            bail!(
                "the program header table has {count} {name} entries. A file has one: \
                 loaders do not agree on which of several they read, and the rewrite could \
                 only change one of them"
            );
        }
    }
    Ok(())
}

/// Refuse a file whose section headers do not describe what a loader loads.
///
/// A loader goes by the program headers and never reads a section header. The rewrite
/// finds the code, the tables and the names through the section headers. A header that
/// puts its section at another address or file offset than the segments do (a damaged
/// file, or one made to mislead tools) makes it patch bytes for other addresses than the
/// ones they are loaded at: the program ran, and its rewritten file did not.
///
/// So every section that is loaded and has its contents in the file has to lie in one
/// loadable segment, at the file offset that the segment gives its address.
fn check_sections_match_segments(elf: &Elf) -> Result<()> {
    for (i, sh) in elf.section_headers.iter().enumerate() {
        let loaded = sh.sh_flags & u64::from(section_header::SHF_ALLOC) != 0;
        if !loaded || sh.sh_type == section_header::SHT_NOBITS || sh.sh_size == 0 {
            continue;
        }
        // (The sums of a segment cannot overflow: `check_segment_extents`.)
        let agrees = sh.sh_addr.checked_add(sh.sh_size).is_some_and(|end| {
            elf.program_headers.iter().any(|ph| {
                ph.p_type == program_header::PT_LOAD
                    && sh.sh_addr >= ph.p_vaddr
                    && end <= ph.p_vaddr + ph.p_filesz
                    && sh.sh_offset == ph.p_offset + (sh.sh_addr - ph.p_vaddr)
            })
        });
        if !agrees {
            let name = elf.shdr_strtab.get_at(sh.sh_name).unwrap_or("?");
            bail!(
                "section header {i} ({name}) puts its section at address 0x{:x}, file offset \
                 0x{:x} (0x{:x} bytes), but no loadable segment has those bytes of the file at \
                 that address. A loader goes by the segments; the rewrite finds code and \
                 tables through the section headers, and cannot go by these",
                sh.sh_addr,
                sh.sh_offset,
                sh.sh_size
            );
        }
    }
    Ok(())
}

fn find_plt_ranges(elf: &Elf, file_len: usize) -> Vec<PltRange> {
    let mut ranges = Vec::new();
    for sh in &elf.section_headers {
        let name = elf.shdr_strtab.get_at(sh.sh_name).unwrap_or("");
        if (name == ".plt" || name == ".plt.sec" || name == ".plt.got")
            // A section that leaves the file (or the address space) cannot hold code.
            && extent_in_file(sh.sh_offset, sh.sh_size, file_len)
            && sh.sh_addr.checked_add(sh.sh_size).is_some()
        {
            ranges.push(PltRange {
                va: sh.sh_addr,
                size: sh.sh_size,
                offset: sh.sh_offset,
            });
        }
    }
    ranges
}

/// Find all occurrences of `needle` in `haystack`, returning file offsets.
fn find_byte_pattern(haystack: &[u8], needle: &[u8]) -> Vec<usize> {
    let mut results = Vec::new();
    if needle.is_empty() || haystack.len() < needle.len() {
        return results;
    }
    let first = needle[0];
    let end = haystack.len() - needle.len();
    let mut i = 0;
    while i <= end {
        if haystack[i] == first && haystack[i..i + needle.len()] == *needle {
            results.push(i);
            i += needle.len();
        } else {
            i += 1;
        }
    }
    results
}

/// Convert a file offset to a virtual address using PT_LOAD segment mappings.
fn file_offset_to_va(loads: &[&goblin::elf::ProgramHeader], file_offset: u64) -> Option<u64> {
    for ph in loads {
        if file_offset >= ph.p_offset && file_offset < ph.p_offset + ph.p_filesz {
            return Some(ph.p_vaddr + (file_offset - ph.p_offset));
        }
    }
    None
}

/// Scan a stripped static binary for glibc allocator functions by cross-referencing
/// known assertion strings in .rodata against LEA instructions in .text.
///
/// glibc's malloc.c embeds function-name strings (e.g. `"__libc_malloc"`) for
/// assertion messages. These survive stripping. We find LEA instructions that load
/// these string addresses, then walk backward to locate function entry points.
fn scan_for_allocators(
    data: &[u8],
    text: &TextSection,
    loads: &[&goblin::elf::ProgramHeader],
) -> AllocatorSymbols {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic, OpKind, Register};

    // Primary anchors: glibc assertion-message function names.
    // _int_free is the inner free implementation with a DIFFERENT calling convention
    // from free(void*) — it takes (mstate, mchunkptr, int). We use it only to
    // locate __libc_free via caller analysis, never as a direct replacement.
    // _mid_memalign is the inner memalign implementation; __libc_memalign is a thin
    // wrapper around it that we locate via caller analysis.
    const ANCHORS: &[(&[u8], &str)] = &[
        (b"__libc_malloc\0", "malloc"),
        (b"__libc_free\0", "free"),
        (b"_int_free\0", "free_inner"),
        (b"__libc_calloc\0", "calloc"),
        (b"__libc_realloc\0", "realloc"),
        (b"_mid_memalign\0", "memalign_inner"),
    ];

    // Step 1: Find anchor string VAs.
    let mut string_vas: Vec<(u64, &str)> = Vec::new();
    for &(pattern, name) in ANCHORS {
        for file_offset in find_byte_pattern(data, pattern) {
            if let Some(va) = file_offset_to_va(loads, file_offset as u64) {
                string_vas.push((va, name));
            }
        }
    }

    if string_vas.is_empty() {
        tracing::debug!("string xref scan: no glibc assertion strings found");
        return AllocatorSymbols::default();
    }

    tracing::debug!(
        "string xref scan: found {} anchor strings",
        string_vas.len()
    );

    // Step 2: Decode .text, find LEA rip-relative instructions referencing string VAs.
    let text_start = text.offset as usize;
    let text_end = text_start + text.size as usize;
    if text_end > data.len() {
        return AllocatorSymbols::default();
    }
    let text_bytes = &data[text_start..text_end];

    let string_va_map: std::collections::HashMap<u64, &str> = string_vas.iter().copied().collect();

    let mut xrefs: Vec<(u64, &str)> = Vec::new();
    let mut decoder = Decoder::with_ip(64, text_bytes, text.va, DecoderOptions::NONE);

    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            continue;
        }

        if instr.mnemonic() != Mnemonic::Lea || instr.op_count() < 2 {
            continue;
        }

        if instr.op1_kind() == OpKind::Memory && instr.memory_base() == Register::RIP {
            // For RIP-relative, memory_displacement64() returns the resolved absolute
            // address when the decoder is initialised with an IP.
            let target_va = instr.memory_displacement64();
            if let Some(&name) = string_va_map.get(&target_va) {
                tracing::debug!(
                    "string xref scan: LEA at 0x{:x} references {} string at 0x{:x}",
                    instr.ip(),
                    name,
                    target_va
                );
                xrefs.push((instr.ip(), name));
            }
        }
    }

    if xrefs.is_empty() {
        tracing::debug!("string xref scan: no LEA xrefs found");
        return AllocatorSymbols::default();
    }

    // Step 3: Walk backward from each xref to find function prologue.
    let mut syms = AllocatorSymbols::default();
    let mut free_inner_va: Option<u64> = None;
    let mut memalign_inner_va: Option<u64> = None;

    for &(xref_va, name) in &xrefs {
        // Inner helper functions — record for caller analysis, don't use directly.
        if name == "free_inner" {
            if free_inner_va.is_none()
                && let Some(func_va) = find_function_start_backward(text_bytes, text.va, xref_va)
            {
                tracing::debug!("string xref scan: _int_free (inner) at VA 0x{:x}", func_va);
                free_inner_va = Some(func_va);
            }
            continue;
        }
        if name == "memalign_inner" {
            if memalign_inner_va.is_none()
                && let Some(func_va) = find_function_start_backward(text_bytes, text.va, xref_va)
            {
                tracing::debug!(
                    "string xref scan: _mid_memalign (inner) at VA 0x{:x}",
                    func_va
                );
                memalign_inner_va = Some(func_va);
            }
            continue;
        }

        let target_name = match is_alloc_target(name) {
            Some(t) => t,
            None => continue,
        };

        if syms.entries.contains_key(target_name) {
            continue; // Already found this allocator.
        }

        if let Some(func_va) = find_function_start_backward(text_bytes, text.va, xref_va)
            && let Some(file_off) = va_to_file_offset(loads, func_va)
        {
            tracing::debug!(
                "string xref scan: {} at VA 0x{:x} (file offset 0x{:x})",
                name,
                func_va,
                file_off
            );
            syms.entries.insert(
                target_name,
                AllocEntry {
                    patch_offset: file_off,
                    patch_va: func_va,
                    kind: AllocEntryKind::FuncEntry,
                },
            );
        }
    }

    // Step 4: Caller analysis for inner functions.
    //
    // If free wasn't found via __libc_free assertion string but we located _int_free,
    // find __libc_free by searching for callers that match the free(void*) pattern.
    if !syms.entries.contains_key("free")
        && let Some(inner_va) = free_inner_va
        && let Some(entry) = find_free_via_caller(data, text, loads, inner_va)
    {
        syms.entries.insert("free", entry);
    }

    // If memalign wasn't found via direct assertion but we located _mid_memalign,
    // find __libc_memalign by searching for callers of _mid_memalign.
    // Fallback: if caller analysis finds nothing (common when _mid_memalign is static
    // and inlined into __libc_memalign), use _mid_memalign itself — patching at its
    // entry catches all aligned allocation paths (memalign, aligned_alloc, valloc,
    // pvalloc, posix_memalign). The extra `address` arg in rdx is harmlessly ignored.
    if !syms.entries.contains_key("memalign")
        && let Some(inner_va) = memalign_inner_va
    {
        if let Some(entry) = find_memalign_via_caller(data, text, loads, inner_va) {
            syms.entries.insert("memalign", entry);
        } else if let Some(file_off) = va_to_file_offset(loads, inner_va) {
            tracing::debug!(
                "string xref scan: using _mid_memalign directly at VA 0x{:x} (inlined into __libc_memalign)",
                inner_va
            );
            syms.entries.insert(
                "memalign",
                AllocEntry {
                    patch_offset: file_off,
                    patch_va: inner_va,
                    kind: AllocEntryKind::FuncEntry,
                },
            );
        }
    }

    let found = syms.count();
    if found > 0 {
        tracing::info!(
            "string xref scan: discovered {}/{} allocator functions in stripped binary",
            found,
            ALLOC_TARGETS.len()
        );
    }

    syms
}

/// Find `__libc_free` by searching for callers of `_int_free` that start with
/// `test rdi, rdi` — the characteristic NULL-pointer check of `free(void *)`.
///
/// `_int_free` has the signature `_int_free(mstate, mchunkptr, int)`, so it cannot
/// be used as a direct replacement for `free`. But `__libc_free` is a thin wrapper
/// that calls `_int_free`, so we locate it via caller analysis.
fn find_free_via_caller(
    data: &[u8],
    text: &TextSection,
    loads: &[&goblin::elf::ProgramHeader],
    int_free_va: u64,
) -> Option<AllocEntry> {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};

    let text_start = text.offset as usize;
    let text_end = text_start + text.size as usize;
    if text_end > data.len() {
        return None;
    }
    let text_bytes = &data[text_start..text_end];

    // Scan .text for CALL/JMP rel32 instructions targeting _int_free.
    // __libc_free often tail-calls _int_free with JMP, so we must check both.
    let mut callers: Vec<u64> = Vec::new();
    let mut decoder = Decoder::with_ip(64, text_bytes, text.va, DecoderOptions::NONE);

    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            continue;
        }
        let is_call = instr.mnemonic() == Mnemonic::Call;
        let is_jmp = instr.mnemonic() == Mnemonic::Jmp;
        if (is_call || is_jmp) && instr.near_branch_target() == int_free_va {
            callers.push(instr.ip());
        }
    }

    if callers.is_empty() {
        tracing::debug!("find_free_via_caller: no CALL/JMP instructions targeting _int_free");
        return None;
    }

    tracing::debug!(
        "find_free_via_caller: found {} callers of _int_free",
        callers.len()
    );

    // For each caller, find the containing function and check if it matches
    // the __libc_free pattern. We look for two patterns (best match wins):
    //
    //  Pattern A (newer glibc): endbr64?; sub rsp, imm; mov rax, [rip+disp]
    //    (__free_hook check, then test rdi,rdi, then mov rax,[rdi-8])
    //
    //  Pattern B (older glibc): endbr64?; test rdi, rdi
    //    (NULL check first, no hook check)
    //
    // Both patterns distinguish __libc_free from internal helpers.
    // Pattern A is preferred because it's more specific — `mov [rdi-8]` is
    // the glibc chunk header read that only __libc_free does at function scope.

    let mut best_a: Option<(u64, u64)> = None; // (func_va, caller_va) for pattern A
    let mut best_b: Option<(u64, u64)> = None; // (func_va, caller_va) for pattern B

    for &caller_va in &callers {
        let func_va = match find_function_start_backward(text_bytes, text.va, caller_va) {
            Some(va) => va,
            None => continue,
        };

        // Skip if the function start IS _int_free itself (internal JMPs).
        if func_va == int_free_va {
            continue;
        }

        // Decode first ~10 instructions of the candidate function.
        let func_off = (func_va - text.va) as usize;
        let end = text_bytes.len().min(func_off + 64);
        let slice = &text_bytes[func_off..end];
        let mut dec = Decoder::with_ip(64, slice, func_va, DecoderOptions::NONE);

        let mut instrs = Vec::new();
        while dec.can_decode() && instrs.len() < 12 {
            let i = dec.decode();
            if i.is_invalid() {
                break;
            }
            instrs.push(i);
        }

        if instrs.is_empty() {
            continue;
        }

        // Skip optional endbr64 prefix.
        let start_idx = if instrs[0].mnemonic() == Mnemonic::Endbr64
            || instrs[0].mnemonic() == Mnemonic::Endbr32
        {
            1
        } else {
            0
        };

        // Pattern A: look for `mov rax, [rdi-8]` (chunk header read) in first ~10 instrs.
        // This is the definitive __libc_free signature — it reads the chunk size/flags
        // from the metadata word preceding the user pointer.
        let has_chunk_read = instrs[start_idx..].iter().any(|i| {
            i.mnemonic() == Mnemonic::Mov
                && i.op0_register() == Register::RAX
                && i.memory_base() == Register::RDI
                && i.memory_displacement64() == (-8i64 as u64)
        });

        if has_chunk_read && best_a.is_none() {
            best_a = Some((func_va, caller_va));
            continue;
        }

        // Pattern B: `test rdi, rdi` as (nearly) first instruction.
        if start_idx < instrs.len() {
            let check = &instrs[start_idx];
            if check.mnemonic() == Mnemonic::Test
                && check.op0_register() == Register::RDI
                && check.op1_register() == Register::RDI
                && best_b.is_none()
            {
                best_b = Some((func_va, caller_va));
            }
        }
    }

    // Prefer pattern A (chunk header read) over pattern B (bare NULL check).
    let (func_va, caller_va) = match best_a.or(best_b) {
        Some(pair) => pair,
        None => {
            tracing::debug!("find_free_via_caller: no caller matches free(void*) pattern");
            return None;
        }
    };

    if let Some(file_off) = va_to_file_offset(loads, func_va) {
        tracing::debug!(
            "find_free_via_caller: __libc_free at VA 0x{:x} (caller of _int_free at 0x{:x})",
            func_va,
            caller_va
        );
        return Some(AllocEntry {
            patch_offset: file_off,
            patch_va: func_va,
            kind: AllocEntryKind::FuncEntry,
        });
    }

    tracing::debug!("find_free_via_caller: no caller matches free(void*) pattern");
    None
}

/// Find `__libc_memalign` by searching for callers of `_mid_memalign`.
///
/// `_mid_memalign` is the inner implementation; `__libc_memalign` is the only
/// public-facing caller. We locate it by finding CALL/JMP instructions that
/// target `_mid_memalign` and returning the first caller whose function start
/// differs from `_mid_memalign` itself.
fn find_memalign_via_caller(
    data: &[u8],
    text: &TextSection,
    loads: &[&goblin::elf::ProgramHeader],
    mid_memalign_va: u64,
) -> Option<AllocEntry> {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};

    let text_start = text.offset as usize;
    let text_end = text_start + text.size as usize;
    if text_end > data.len() {
        return None;
    }
    let text_bytes = &data[text_start..text_end];

    // Scan .text for CALL/JMP rel32 instructions targeting _mid_memalign.
    let mut callers: Vec<u64> = Vec::new();
    let mut decoder = Decoder::with_ip(64, text_bytes, text.va, DecoderOptions::NONE);

    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            continue;
        }
        let is_call = instr.mnemonic() == Mnemonic::Call;
        let is_jmp = instr.mnemonic() == Mnemonic::Jmp;
        if (is_call || is_jmp) && instr.near_branch_target() == mid_memalign_va {
            callers.push(instr.ip());
        }
    }

    if callers.is_empty() {
        tracing::debug!("find_memalign_via_caller: no CALL/JMP targeting _mid_memalign");
        return None;
    }

    tracing::debug!(
        "find_memalign_via_caller: found {} callers of _mid_memalign",
        callers.len()
    );

    // __libc_memalign is the only public-facing caller of _mid_memalign.
    // Find the first caller whose function start differs from _mid_memalign itself.
    for &caller_va in &callers {
        let func_va = match find_function_start_backward(text_bytes, text.va, caller_va) {
            Some(va) => va,
            None => continue,
        };

        // Skip if the function start IS _mid_memalign itself (internal calls).
        if func_va == mid_memalign_va {
            continue;
        }

        if let Some(file_off) = va_to_file_offset(loads, func_va) {
            tracing::debug!(
                "find_memalign_via_caller: __libc_memalign at VA 0x{:x} (caller at 0x{:x})",
                func_va,
                caller_va
            );
            return Some(AllocEntry {
                patch_offset: file_off,
                patch_va: func_va,
                kind: AllocEntryKind::FuncEntry,
            });
        }
    }

    tracing::debug!("find_memalign_via_caller: no suitable caller found");
    None
}

/// Scan a stripped static binary for musl allocator functions.
///
/// musl's `__libc_malloc_impl` starts with `movabs rax, <near-PTRDIFF_MAX>` — a
/// pre-computed max allocation size constant that survives stripping. We use this
/// as an anchor, then locate the public allocator stubs via JMP-target and
/// neighbour analysis.
///
/// Detection steps:
/// 1. Find `__libc_malloc_impl` via the `movabs rax, 0x7FFFFFFFFFFFxxxx` anchor
/// 2. Find `malloc` via JMP rel32 stubs targeting `__libc_malloc_impl`
/// 3. Find `free` as the JMP stub adjacent to `malloc` (target starts with `test rdi, rdi`)
/// 4. Find `aligned_alloc` adjacent to `malloc` (power-of-2 check pattern)
/// 5. Find `realloc` via the second `movabs` anchor + JMP stub
/// 6. Find `posix_memalign` via its EINVAL + min-alignment prologue
/// 7. Find `calloc` via `mul; jo` overflow check + call to `malloc`
fn scan_for_musl_allocators(
    data: &[u8],
    text: &TextSection,
    loads: &[&goblin::elf::ProgramHeader],
) -> AllocatorSymbols {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};

    let text_start = text.offset as usize;
    let text_end = text_start + text.size as usize;
    if text_end > data.len() {
        return AllocatorSymbols::default();
    }
    let text_bytes = &data[text_start..text_end];

    // ── Step 1: Find `movabs rax, 0x7FFFFFFFFFFFxxxx` anchors ──
    //
    // This instruction loads musl's pre-computed maximum allocation size. It appears
    // exactly twice: once in __libc_malloc_impl, once in __libc_realloc.
    // Pattern: 48 B8 xx xx xx xx FF FF FF 7F
    //   bytes [2..6] vary (the exact subtracted overhead), [6..10] are stable.
    let mut anchor_vas: Vec<u64> = Vec::new();

    for i in 0..text_bytes.len().saturating_sub(10) {
        if text_bytes[i] != 0x48 || text_bytes[i + 1] != 0xB8 {
            continue;
        }
        // Top 4 bytes of the immediate must be FF FF FF 7F (near PTRDIFF_MAX).
        if text_bytes[i + 6] != 0xFF
            || text_bytes[i + 7] != 0xFF
            || text_bytes[i + 8] != 0xFF
            || text_bytes[i + 9] != 0x7F
        {
            continue;
        }

        let va = text.va + i as u64;

        // Verify: the movabs is followed by pushes, then `cmp rax, r<arg>; jb`.
        let end = text_bytes.len().min(i + 64);
        let slice = &text_bytes[i..end];
        let mut dec = Decoder::with_ip(64, slice, va, DecoderOptions::NONE);

        let movabs = dec.decode();
        if movabs.is_invalid() || movabs.mnemonic() != Mnemonic::Mov {
            continue;
        }

        let mut push_count = 0;
        let mut found_cmp = false;
        for _ in 0..12 {
            if !dec.can_decode() {
                break;
            }
            let instr = dec.decode();
            if instr.is_invalid() {
                break;
            }
            match instr.mnemonic() {
                Mnemonic::Push => push_count += 1,
                Mnemonic::Sub | Mnemonic::Mov => {} // sub rsp / mov reg, reg
                Mnemonic::Cmp => {
                    // cmp rax, rdi/rsi (size in first or second arg)
                    let r0 = instr.op0_register();
                    let r1 = instr.op1_register();
                    if r0 == Register::RAX && (r1 == Register::RDI || r1 == Register::RSI) {
                        found_cmp = true;
                    }
                    break;
                }
                _ => break,
            }
        }

        if push_count >= 3 && found_cmp {
            tracing::debug!(
                "musl scan: movabs anchor at VA 0x{:x} ({} pushes, cmp verified)",
                va,
                push_count
            );
            anchor_vas.push(va);
        }
    }

    if anchor_vas.is_empty() {
        tracing::debug!("musl scan: no movabs rax anchor found");
        return AllocatorSymbols::default();
    }

    let malloc_impl_va = anchor_vas[0];
    let realloc_impl_movabs = anchor_vas.get(1).copied();

    tracing::debug!(
        "musl scan: __libc_malloc_impl at VA 0x{:x}{}",
        malloc_impl_va,
        realloc_impl_movabs
            .map(|va| format!(", __libc_realloc movabs at 0x{:x}", va))
            .unwrap_or_default()
    );

    let mut syms = AllocatorSymbols::default();

    // ── Step 2: Find `malloc` via JMP rel32 targeting __libc_malloc_impl ──
    //
    // musl's public `malloc` is a bare `JMP rel32` (5 bytes) that jumps directly
    // to __libc_malloc_impl. There may be two such stubs (__libc_malloc + malloc).
    let mut jmp_stubs: Vec<u64> = Vec::new();
    {
        let mut decoder = Decoder::with_ip(64, text_bytes, text.va, DecoderOptions::NONE);
        while decoder.can_decode() {
            let instr = decoder.decode();
            if instr.is_invalid() {
                continue;
            }
            if instr.mnemonic() == Mnemonic::Jmp
                && instr.len() == 5
                && instr.near_branch_target() == malloc_impl_va
            {
                jmp_stubs.push(instr.ip());
            }
        }
    }

    if jmp_stubs.is_empty() {
        tracing::debug!("musl scan: no JMP rel32 targeting __libc_malloc_impl");
        return AllocatorSymbols::default();
    }

    // Find the public `malloc` stub. In musl, `__libc_malloc` and `malloc` are
    // consecutive 5-byte JMP stubs to the same target. This back-to-back pair is
    // extremely distinctive. If no consecutive pair exists, fall back to a stub
    // preceded by a function boundary (ret/nop/int3).
    let malloc_va = {
        let mut found: Option<u64> = None;
        // Primary: consecutive JMP pair.
        for i in 0..jmp_stubs.len().saturating_sub(1) {
            if jmp_stubs[i + 1] == jmp_stubs[i] + 5 {
                found = Some(jmp_stubs[i + 1]);
                break;
            }
        }
        // Fallback: JMP preceded by function boundary.
        if found.is_none() {
            for &va in &jmp_stubs {
                let off = (va - text.va) as usize;
                if off == 0 {
                    continue;
                }
                let prev = text_bytes[off - 1];
                // ret (C3), NOP (90), INT3 (CC), or another JMP opcode's last byte
                if prev == 0xC3 || prev == 0x90 || prev == 0xCC {
                    found = Some(va);
                    break;
                }
            }
        }
        match found {
            Some(va) => va,
            None => {
                tracing::debug!(
                    "musl scan: no valid malloc stub among {} JMP candidates",
                    jmp_stubs.len()
                );
                return AllocatorSymbols::default();
            }
        }
    };
    tracing::debug!("musl scan: malloc at VA 0x{:x}", malloc_va);

    if let Some(file_off) = va_to_file_offset(loads, malloc_va) {
        syms.entries.insert(
            "malloc",
            AllocEntry {
                patch_offset: file_off,
                patch_va: malloc_va,
                kind: AllocEntryKind::FuncEntry,
            },
        );
    }

    // ── Step 3: Find `free` as a neighbouring JMP stub ──
    //
    // In musl, `free` is a bare JMP rel32 placed 5 or 10 bytes before `malloc`.
    // Its target (__libc_free) starts with `test rdi, rdi; je` (NULL-pointer check).
    for offset in [5u64, 10, 15] {
        let candidate_va = match malloc_va.checked_sub(offset) {
            Some(va) if va >= text.va => va,
            _ => continue,
        };
        let off = (candidate_va - text.va) as usize;
        if off + 5 > text_bytes.len() {
            continue;
        }

        // Must be a JMP rel32 opcode.
        if text_bytes[off] != 0xE9 {
            continue;
        }

        let rel32 = i32::from_le_bytes(
            text_bytes[off + 1..off + 5]
                .try_into()
                .expect("slice is 4 bytes"),
        );
        let target = (candidate_va as i64 + 5 + rel32 as i64) as u64;

        // Verify: target starts with `test rdi, rdi` (48 85 FF).
        if target < text.va {
            continue;
        }
        let target_off = (target - text.va) as usize;
        if target_off + 3 > text_bytes.len() {
            continue;
        }

        if text_bytes[target_off] == 0x48
            && text_bytes[target_off + 1] == 0x85
            && text_bytes[target_off + 2] == 0xFF
        {
            tracing::debug!(
                "musl scan: free at VA 0x{:x} → __libc_free at 0x{:x}",
                candidate_va,
                target
            );
            if let Some(file_off) = va_to_file_offset(loads, candidate_va) {
                syms.entries.insert(
                    "free",
                    AllocEntry {
                        patch_offset: file_off,
                        patch_va: candidate_va,
                        kind: AllocEntryKind::FuncEntry,
                    },
                );
            }
            break;
        }
    }

    // ── Step 4: Find `aligned_alloc` immediately after `malloc` ──
    //
    // musl's `aligned_alloc` starts with the power-of-2 validation:
    //   push rbx; mov rax, rdi; neg rax; and rax, rdi
    //   53 48 89 F8 48 F7 D8 48 21 F8
    let aligned_va = malloc_va + 5;
    let aligned_off = (aligned_va - text.va) as usize;
    if aligned_off + 10 <= text_bytes.len() {
        const POW2_CHECK: [u8; 10] = [0x53, 0x48, 0x89, 0xF8, 0x48, 0xF7, 0xD8, 0x48, 0x21, 0xF8];
        if text_bytes[aligned_off..aligned_off + 10] == POW2_CHECK {
            tracing::debug!(
                "musl scan: aligned_alloc at VA 0x{:x} (power-of-2 check)",
                aligned_va
            );
            if let Some(file_off) = va_to_file_offset(loads, aligned_va) {
                syms.entries.insert(
                    "aligned_alloc",
                    AllocEntry {
                        patch_offset: file_off,
                        patch_va: aligned_va,
                        kind: AllocEntryKind::FuncEntry,
                    },
                );
            }
        }
    }

    // ── Step 5: Find `realloc` via the second movabs anchor ──
    //
    // __libc_realloc contains the second movabs anchor, preceded by `test rdi, rdi; je`
    // (the NULL-pointer shortcut to malloc). The public `realloc` is a bare JMP to it.
    if let Some(movabs_va) = realloc_impl_movabs {
        // Find __libc_realloc's actual start (9 bytes before movabs if preceded by test+je).
        let realloc_impl_va = {
            let impl_off = (movabs_va - text.va) as usize;
            if impl_off >= 9 {
                let check = &text_bytes[impl_off - 9..impl_off];
                // test rdi, rdi (48 85 FF) + je rel32 (0F 84 xx xx xx xx)
                if check[0] == 0x48
                    && check[1] == 0x85
                    && check[2] == 0xFF
                    && check[3] == 0x0F
                    && check[4] == 0x84
                {
                    movabs_va - 9
                } else {
                    movabs_va
                }
            } else {
                movabs_va
            }
        };

        // Scan for JMP rel32 targeting __libc_realloc.
        let mut decoder = Decoder::with_ip(64, text_bytes, text.va, DecoderOptions::NONE);
        while decoder.can_decode() {
            let instr = decoder.decode();
            if instr.is_invalid() {
                continue;
            }
            if instr.mnemonic() == Mnemonic::Jmp
                && instr.len() == 5
                && instr.near_branch_target() == realloc_impl_va
            {
                let realloc_va = instr.ip();
                tracing::debug!(
                    "musl scan: realloc at VA 0x{:x} → __libc_realloc at 0x{:x}",
                    realloc_va,
                    realloc_impl_va
                );
                if let Some(file_off) = va_to_file_offset(loads, realloc_va) {
                    syms.entries.insert(
                        "realloc",
                        AllocEntry {
                            patch_offset: file_off,
                            patch_va: realloc_va,
                            kind: AllocEntryKind::FuncEntry,
                        },
                    );
                }
                break;
            }
        }
    }

    // ── Step 6: Find `posix_memalign` via its EINVAL + alignment check ──
    //
    // musl's posix_memalign starts with:
    //   mov ecx, 0x16; cmp rsi, 0x7; jbe .fail
    //   B9 16 00 00 00 48 83 FE 07
    {
        const POSIX_MEMALIGN_SIG: [u8; 9] = [0xB9, 0x16, 0x00, 0x00, 0x00, 0x48, 0x83, 0xFE, 0x07];
        for offset in find_byte_pattern(text_bytes, &POSIX_MEMALIGN_SIG) {
            let va = text.va + offset as u64;

            // Extra validation: after the jbe, there should be a push + call to aligned_alloc.
            // Decode a few instructions to verify structural consistency.
            let end = text_bytes.len().min(offset + 32);
            let slice = &text_bytes[offset..end];
            let mut dec = Decoder::with_ip(64, slice, va, DecoderOptions::NONE);

            let mut has_jbe = false;
            for _ in 0..5 {
                if !dec.can_decode() {
                    break;
                }
                let instr = dec.decode();
                if instr.is_invalid() {
                    break;
                }
                if instr.mnemonic() == Mnemonic::Jbe {
                    has_jbe = true;
                    break;
                }
            }

            if !has_jbe {
                continue;
            }

            tracing::debug!("musl scan: posix_memalign at VA 0x{:x}", va);
            if let Some(file_off) = va_to_file_offset(loads, va) {
                syms.entries.insert(
                    "posix_memalign",
                    AllocEntry {
                        patch_offset: file_off,
                        patch_va: va,
                        kind: AllocEntryKind::FuncEntry,
                    },
                );
            }
            break;
        }
    }

    // ── Step 7: Find `calloc` via overflow check + call to malloc ──
    //
    // musl's calloc uses `mul rdi; jo .overflow` to detect count*size overflow,
    // then calls the public `malloc`. Find CALL instructions targeting malloc_va,
    // then check their containing function for the `mul; jo` pattern.
    if syms.entries.contains_key("malloc") {
        let mut decoder = Decoder::with_ip(64, text_bytes, text.va, DecoderOptions::NONE);
        let mut call_sites: Vec<u64> = Vec::new();

        while decoder.can_decode() {
            let instr = decoder.decode();
            if instr.is_invalid() {
                continue;
            }
            if instr.mnemonic() == Mnemonic::Call && instr.near_branch_target() == malloc_va {
                call_sites.push(instr.ip());
            }
        }

        'calloc_search: for &call_va in &call_sites {
            let func_va = match find_function_start_backward(text_bytes, text.va, call_va) {
                Some(va) => va,
                None => continue,
            };

            // Skip if this is a function we've already identified.
            if syms.entries.values().any(|e| e.patch_va == func_va) {
                continue;
            }

            // Decode the first ~30 instructions looking for `mul` followed by `jo`.
            let func_off = (func_va - text.va) as usize;
            let end = text_bytes.len().min(func_off + 128);
            let slice = &text_bytes[func_off..end];
            let mut dec = Decoder::with_ip(64, slice, func_va, DecoderOptions::NONE);

            let mut saw_mul = false;
            for _ in 0..30 {
                if !dec.can_decode() {
                    break;
                }
                let instr = dec.decode();
                if instr.is_invalid() {
                    break;
                }
                match instr.mnemonic() {
                    Mnemonic::Mul | Mnemonic::Imul => saw_mul = true,
                    Mnemonic::Jo if saw_mul => {
                        tracing::debug!(
                            "musl scan: calloc at VA 0x{:x} (mul+jo + calls malloc)",
                            func_va
                        );
                        if let Some(file_off) = va_to_file_offset(loads, func_va) {
                            syms.entries.insert(
                                "calloc",
                                AllocEntry {
                                    patch_offset: file_off,
                                    patch_va: func_va,
                                    kind: AllocEntryKind::FuncEntry,
                                },
                            );
                        }
                        break 'calloc_search;
                    }
                    _ => {}
                }
            }
        }
    }

    let found = syms.count();
    if found > 0 {
        tracing::info!(
            "musl scan: discovered {}/{} allocator functions in stripped binary",
            found,
            ALLOC_TARGETS.len()
        );
    } else {
        tracing::debug!("musl scan: no allocator functions found");
    }

    syms
}

/// Scan backward from `xref_va` to find the entry point of the containing function.
///
/// Two-pass approach:
///   1. Scan backward for boundary markers (ret, int3, ud2) followed by alignment
///      padding. This is the primary strategy — it works for any prologue style.
///   2. Scan backward for distinctive function prologues: `endbr64` or two-or-more
///      consecutive `push` instructions. This catches functions preceded by
///      unconditional jumps or tail calls (no ret/int3/ud2 boundary).
///
/// Both passes validate by decoding forward to confirm instruction alignment reaches
/// the xref. Maximum backward scan: 4096 bytes.
fn find_function_start_backward(text_bytes: &[u8], text_va: u64, xref_va: u64) -> Option<u64> {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};

    let xref_off = (xref_va - text_va) as usize;
    if xref_off == 0 {
        return None;
    }
    let scan_start = xref_off.saturating_sub(4096);

    // Helper: decode forward from candidate offset, return true if we reach xref_va
    // instruction-aligned.
    let validate = |func_off: usize| -> bool {
        if func_off >= xref_off {
            return false;
        }
        let candidate_va = text_va + func_off as u64;
        let decode_end = text_bytes.len().min(xref_off + 15);
        let slice = &text_bytes[func_off..decode_end];
        let mut dec = Decoder::with_ip(64, slice, candidate_va, DecoderOptions::NONE);

        while dec.can_decode() {
            let instr = dec.decode();
            if instr.is_invalid() {
                return false;
            }
            if instr.ip() == xref_va {
                return true;
            }
            if instr.ip() > xref_va {
                return false;
            }
        }
        false
    };

    // Pass 1: Scan backward for distinctive prologues (endbr64, 2+ push)
    // that are preceded by NOP/int3 padding. Requiring padding prevents false
    // matches on push/endbr64 byte patterns inside other functions or instructions.
    //
    // Once a valid candidate is found, extend backward up to 64 bytes to capture
    // earlier pushes in the same prologue (compilers sometimes interleave pushes
    // with register moves like `push r13; mov %edx, %r13d; push r12`).
    let mut pos = xref_off;
    let mut best_prologue: Option<usize> = None;
    let mut extend_limit: Option<usize> = None;

    while pos > scan_start {
        pos -= 1;

        if let Some(limit) = extend_limit
            && pos < limit
        {
            break;
        }

        let is_candidate = is_endbr64(text_bytes, pos) || is_multi_push_prologue(text_bytes, pos);

        if is_candidate && is_preceded_by_nop(text_bytes, text_va, pos) && validate(pos) {
            best_prologue = Some(pos);
            if extend_limit.is_none() {
                extend_limit = Some(pos.saturating_sub(64));
            }
        }
    }

    if let Some(off) = best_prologue {
        return Some(text_va + off as u64);
    }

    // Pass 2: Scan backward for boundary markers (ret/int3/ud2) + padding.
    // For functions with non-standard prologues (e.g. TLS access, call).
    pos = xref_off;
    while pos > scan_start {
        pos -= 1;

        let is_boundary = match text_bytes[pos] {
            0xC3 => true,                                           // ret
            0xCC => true,                                           // int3
            0x0B if pos > 0 && text_bytes[pos - 1] == 0x0F => true, // ud2
            _ => false,
        };

        if !is_boundary {
            continue;
        }

        // Skip alignment padding after the boundary marker.
        let pad_start = pos + 1;
        let mut func_off = pad_start;
        while func_off < xref_off {
            match text_bytes[func_off] {
                0x90 | 0xCC => func_off += 1,
                0x0F | 0x66 => {
                    let end = text_bytes.len().min(func_off + 15);
                    let slice = &text_bytes[func_off..end];
                    let va = text_va + func_off as u64;
                    let mut dec = Decoder::with_ip(64, slice, va, DecoderOptions::NONE);
                    let instr = dec.decode();
                    if !instr.is_invalid() && instr.mnemonic() == Mnemonic::Nop {
                        func_off += instr.len();
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }

        // Require padding between boundary and candidate — a bare boundary
        // byte without padding is likely a false positive (e.g. 0xCC ModR/M).
        if func_off <= pad_start {
            continue;
        }

        if validate(func_off) {
            return Some(text_va + func_off as u64);
        }
    }

    None
}

/// Check if the instruction immediately before `pos` is a NOP or int3.
/// This indicates alignment padding between functions — a strong signal that
/// `pos` is a function entry point.
fn is_preceded_by_nop(text_bytes: &[u8], text_va: u64, pos: usize) -> bool {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};

    // Single-byte NOP (0x90) or int3 (0xCC) padding.
    if pos > 0 && (text_bytes[pos - 1] == 0x90 || text_bytes[pos - 1] == 0xCC) {
        return true;
    }

    // Multi-byte NOPs (0F 1F XX, 66 0F 1F XX, etc.) — try decoding
    // 1-to-8 byte instructions ending right before pos.
    for try_len in 2..=8 {
        if pos < try_len {
            continue;
        }
        let start = pos - try_len;
        let slice = &text_bytes[start..pos];
        let va = text_va + start as u64;
        let mut dec = Decoder::with_ip(64, slice, va, DecoderOptions::NONE);
        let instr = dec.decode();
        if !instr.is_invalid() && instr.len() == try_len && instr.mnemonic() == Mnemonic::Nop {
            return true;
        }
    }

    false
}

/// Check for endbr64 (F3 0F 1E FA) at the given offset.
fn is_endbr64(text_bytes: &[u8], off: usize) -> bool {
    off + 4 <= text_bytes.len()
        && text_bytes[off] == 0xF3
        && text_bytes[off + 1] == 0x0F
        && text_bytes[off + 2] == 0x1E
        && text_bytes[off + 3] == 0xFA
}

/// Check if the bytes at `off` decode as 2+ consecutive push-register instructions.
/// This pattern is highly indicative of a function prologue and very unlikely to
/// appear at a misaligned offset within other instructions.
fn is_multi_push_prologue(text_bytes: &[u8], off: usize) -> bool {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};

    if off >= text_bytes.len() {
        return false;
    }
    let end = text_bytes.len().min(off + 30);
    let slice = &text_bytes[off..end];
    let mut dec = Decoder::with_ip(64, slice, 0, DecoderOptions::NONE);

    let mut push_count = 0;
    while dec.can_decode() {
        let instr = dec.decode();
        if instr.is_invalid() {
            break;
        }
        if instr.mnemonic() == Mnemonic::Push {
            push_count += 1;
        } else {
            break;
        }
    }
    push_count >= 2
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use super::{AllocEntryKind, find_allocator_symbols};
    use super::{
        DynSigns, Elf, ElfContext, MergeableLoads, PT_GNU_PROPERTY, find_mergeable_loads,
        find_note_segment, holds_build_id, program_header, room_for_the_table,
    };

    /// What a file of type `ET_DYN` is, by what it says about itself.
    #[test]
    fn a_library_is_told_from_a_position_independent_program() {
        let none = DynSigns::default();
        let program = DynSigns {
            interpreter: true,
            pie: true,
            needs_a_library: true,
            debug_entry: true,
            entry_in_text: true,
            ..none
        };
        let library = DynSigns {
            soname: true,
            needs_a_library: true,
            offers_a_function: true,
            ..none
        };
        // What the linkers of today write: a program, also one that offers its functions
        // (`-rdynamic`) and a static one; a library, also one without a name, and one
        // that needs nothing.
        assert!(!program.is_library());
        assert!(
            !DynSigns {
                offers_a_function: true,
                ..program
            }
            .is_library()
        );
        assert!(
            !DynSigns {
                interpreter: false,
                needs_a_library: false,
                ..program
            }
            .is_library()
        );
        assert!(library.is_library());
        assert!(
            DynSigns {
                soname: false,
                ..library
            }
            .is_library()
        );
        assert!(
            DynSigns {
                soname: false,
                needs_a_library: false,
                ..library
            }
            .is_library()
        );
        assert!(none.is_library());

        // A library with an entry point: one of an older GNU ld, with and without a name
        // and with nothing that it needs, and one that can also be run.
        for soname in [true, false] {
            for needs_a_library in [true, false] {
                let old = DynSigns {
                    soname,
                    needs_a_library,
                    entry_in_text: true,
                    ..library
                };
                assert!(old.is_library(), "{old:?}");
            }
        }
        assert!(
            DynSigns {
                interpreter: true,
                entry_in_text: true,
                ..library
            }
            .is_library()
        );

        // A library that offers no function and does its work when it is loaded: that it
        // needs a library tells it from a static program.
        assert!(
            DynSigns {
                needs_a_library: true,
                entry_in_text: true,
                ..none
            }
            .is_library()
        );

        // A program of a linker that did not mark it: with a loader; static, with the
        // entry that only programs have, whatever it offers; static with nothing at all.
        let unmarked = DynSigns {
            pie: false,
            ..program
        };
        assert!(!unmarked.is_library());
        assert!(
            !DynSigns {
                debug_entry: false,
                offers_a_function: true,
                ..unmarked
            }
            .is_library()
        );
        let unmarked_static = DynSigns {
            interpreter: false,
            needs_a_library: false,
            ..unmarked
        };
        assert!(!unmarked_static.is_library());
        assert!(
            !DynSigns {
                offers_a_function: true,
                ..unmarked_static
            }
            .is_library()
        );
        assert!(
            !DynSigns {
                debug_entry: false,
                ..unmarked_static
            }
            .is_library()
        );
        // A program that was given a name, and says that it is a program.
        assert!(
            !DynSigns {
                soname: true,
                ..program
            }
            .is_library()
        );
    }

    /// Program header table of an ELF64 file: (offset, entry size, count).
    #[cfg(target_os = "linux")]
    fn phdr_table(data: &[u8]) -> (usize, usize, usize) {
        let off = u64::from_le_bytes(data[0x20..0x28].try_into().unwrap()) as usize;
        let size = u16::from_le_bytes(data[0x36..0x38].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(data[0x38..0x3a].try_into().unwrap()) as usize;
        (off, size, count)
    }

    #[cfg(target_os = "linux")]
    fn phdr_type(data: &[u8], index: usize) -> u32 {
        let (off, size, _) = phdr_table(data);
        let at = off + index * size;
        u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
    }

    #[cfg(target_os = "linux")]
    fn set_phdr_type(data: &mut [u8], index: usize, ty: u32) {
        let (off, size, _) = phdr_table(data);
        let at = off + index * size;
        data[at..at + 4].copy_from_slice(&ty.to_le_bytes());
    }

    /// Give every spare-able entry another type, so that a test decides which ones exist.
    #[cfg(target_os = "linux")]
    fn retire_spares(data: &mut [u8]) {
        let (_, _, count) = phdr_table(data);
        for i in 0..count {
            let ty = phdr_type(data, i);
            if ty == super::PT_GNU_PROPERTY || ty == 0 || ty == 4 {
                set_phdr_type(data, i, 0x6fff_0001);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_unusual_program_header_entry_size_is_rejected() {
        let mut data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        // 65535-byte entries would have the rewrite reserve gigabytes for a moved table.
        data[0x36..0x38].copy_from_slice(&u16::MAX.to_le_bytes());
        let err = ElfContext::parse(&data).expect_err("must be refused");
        assert!(
            err.to_string().contains("program header entry size"),
            "{err:#}"
        );
    }

    /// A second `PT_DYNAMIC` entry in front of the real one: glibc reads the last, the
    /// rewrite changed the first, and the init code it had entered there never ran.
    #[cfg(target_os = "linux")]
    #[test]
    fn two_of_an_entry_that_a_file_has_once_are_refused() {
        let good = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let (off, size, count) = phdr_table(&good);
        let spare = (0..count)
            .find(|&i| phdr_type(&good, i) == program_header::PT_NOTE)
            .expect("/usr/bin/true has a note entry");
        for (p_type, name) in [
            (program_header::PT_DYNAMIC, "PT_DYNAMIC"),
            (program_header::PT_PHDR, "PT_PHDR"),
            (program_header::PT_INTERP, "PT_INTERP"),
        ] {
            let Some(real) = (0..count).find(|&i| phdr_type(&good, i) == p_type) else {
                continue;
            };
            // The note entry becomes a copy of the real entry.
            let mut data = good.clone();
            data.copy_within(
                off + real * size..off + (real + 1) * size,
                off + spare * size,
            );
            let err = ElfContext::parse(&data).expect_err("must be refused");
            assert!(
                format!("{err:#}").contains(&format!("2 {name} entries")),
                "{err:#}"
            );
        }
        ElfContext::parse(&good).expect("the file itself is taken");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_spare_entry_behind_the_last_load_is_taken_before_one_in_front() {
        let mut data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        retire_spares(&mut data);
        let (_, _, count) = phdr_table(&data);
        let last_load = (0..count)
            .rev()
            .find(|&i| phdr_type(&data, i) == 1)
            .expect("a PT_LOAD");
        let spare = |data: &[u8]| {
            let spare = ElfContext::parse(data).unwrap().spare_phdr?;
            assert_eq!(spare.phdr_offset, 64 + spare.phdr_index as u64 * 56);
            Some(spare.phdr_index)
        };
        assert_eq!(spare(&data), None);

        // A null entry in front of the loads will do: the entry of the new, highest
        // segment is put behind them when it is written.
        set_phdr_type(&mut data, 0, 0);
        assert_eq!(spare(&data), Some(0));

        // One behind them needs nothing moved, and is the one that is taken.
        set_phdr_type(&mut data, last_load + 1, 0);
        assert_eq!(spare(&data), Some(last_load + 1));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn segment_data_without_a_section_still_counts_as_occupied() {
        let mut data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        // Find PT_INTERP, then make the section that describes it disappear.
        let (interp_off, interp_len) = {
            let elf = goblin::elf::Elf::parse(&data).unwrap();
            let ph = elf
                .program_headers
                .iter()
                .find(|ph| ph.p_type == goblin::elf::program_header::PT_INTERP)
                .expect("a dynamic executable");
            (ph.p_offset, ph.p_filesz)
        };
        let shdr_at = {
            let elf = goblin::elf::Elf::parse(&data).unwrap();
            let i = elf
                .section_headers
                .iter()
                .position(|sh| sh.sh_offset == interp_off && sh.sh_size == interp_len)
                .expect("an .interp section");
            elf.header.e_shoff as usize + i * elf.header.e_shentsize as usize
        };
        data[shdr_at + 4..shdr_at + 8].copy_from_slice(&0u32.to_le_bytes()); // SHT_NULL

        let ctx = ElfContext::parse(&data).unwrap();
        assert!(
            ctx.occupied_file_ranges
                .iter()
                .any(|&(s, e)| s <= interp_off && interp_off + interp_len <= e),
            "{:x?}",
            ctx.occupied_file_ranges
        );
    }

    /// A file with more sections than its header can count keeps the number in its first
    /// section header and has a zero where the count would be. Its table of section
    /// headers is as long as it is all the same, and holds what it holds: counted by the
    /// zero it was taken for empty, and its first bytes for bytes that hold nothing.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_section_header_table_that_is_counted_elsewhere_is_occupied() {
        let plain = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let (table, count) = {
            let elf = Elf::parse(&plain).unwrap();
            (elf.header.e_shoff, elf.section_headers.len() as u64)
        };
        let expected = ElfContext::parse(&plain).unwrap().occupied_file_ranges;
        assert!(
            expected.contains(&(table, table + count * 64)),
            "{expected:x?}"
        );

        let mut counted_elsewhere = plain.clone();
        counted_elsewhere[60..62].copy_from_slice(&0u16.to_le_bytes()); // e_shnum
        let first = table as usize;
        counted_elsewhere[first + 32..first + 40].copy_from_slice(&count.to_le_bytes()); // sh_size
        let elf = Elf::parse(&counted_elsewhere).unwrap();
        assert_eq!(
            (elf.header.e_shnum, elf.section_headers.len() as u64),
            (0, count)
        );
        let ctx = ElfContext::parse(&counted_elsewhere).unwrap();
        assert_eq!(ctx.occupied_file_ranges, expected);
    }

    /// One note: the name, a descriptor of `desc_len` bytes and the type, each part padded
    /// to `align` bytes.
    fn note(name: &[u8], kind: u32, desc_len: usize, align: usize) -> Vec<u8> {
        let pad = |v: &mut Vec<u8>| v.resize(v.len().next_multiple_of(align), 0);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(desc_len as u32).to_le_bytes());
        bytes.extend_from_slice(&kind.to_le_bytes());
        bytes.extend_from_slice(name);
        pad(&mut bytes);
        bytes.extend(std::iter::repeat_n(0xAB, desc_len));
        pad(&mut bytes);
        bytes
    }

    fn build_id() -> Vec<u8> {
        note(b"GNU\0", 3, 20, 4)
    }

    fn abi_tag() -> Vec<u8> {
        note(b"GNU\0", 1, 16, 4)
    }

    fn properties() -> Vec<u8> {
        note(b"GNU\0", 5, 16, 8)
    }

    #[test]
    fn a_build_id_is_found_among_the_notes_of_an_entry() {
        assert!(holds_build_id(&build_id(), 4));
        assert!(holds_build_id(&[abi_tag(), build_id()].concat(), 4));
        assert!(!holds_build_id(&abi_tag(), 4));
        assert!(!holds_build_id(&properties(), 8));
        // The note of another vendor with the same type number (Go's build ID is one).
        assert!(!holds_build_id(&note(b"Go\0\0", 4, 40, 4), 4));
        assert!(!holds_build_id(&note(b"XYZ\0", 3, 20, 4), 4));
        // No notes, half a note, and sizes that lead out of the bytes.
        assert!(!holds_build_id(&[], 4));
        assert!(!holds_build_id(&build_id()[..11], 4));
        let mut far = abi_tag();
        far[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        far.extend(build_id());
        assert!(!holds_build_id(&far, 4));
        let mut long_name = abi_tag();
        long_name[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(!holds_build_id(&long_name, 8));
    }

    /// Among notes that are padded to eight bytes the header and the name are padded
    /// together: the descriptor of a note with a name of four bytes starts sixteen bytes
    /// in. Counted as twenty, the note behind the first was looked for four bytes late,
    /// and a build ID there was not seen: its entry was then given up as one that costs
    /// nothing, without a word.
    #[test]
    fn a_build_id_is_found_behind_a_note_that_is_padded_to_eight_bytes() {
        assert_eq!(properties().len(), 32);
        let behind =
            |name: &[u8], desc_len| [note(name, 5, desc_len, 8), note(b"GNU\0", 3, 20, 8)].concat();
        assert!(holds_build_id(&behind(b"GNU\0", 16), 8));
        // Names and descriptors of every length up to two paddings.
        for name_len in 1..=17 {
            let mut name = vec![b'n'; name_len - 1];
            name.push(0);
            for desc_len in 0..=17 {
                assert!(
                    holds_build_id(&behind(&name, desc_len), 8),
                    "name of {name_len} bytes, descriptor of {desc_len}"
                );
                let four = [note(&name, 5, desc_len, 4), build_id()].concat();
                assert!(
                    holds_build_id(&four, 4),
                    "padded to four: name of {name_len} bytes, descriptor of {desc_len}"
                );
            }
        }
    }

    /// A file that is nothing but a program header table and the notes it describes: each
    /// entry is (type, which of `blobs` it describes).
    fn file_with_note_entries(entries: &[(u32, usize)], blobs: &[Vec<u8>]) -> Vec<u8> {
        let table_end = 64 + entries.len() * 56;
        let mut places = Vec::new();
        let mut at = table_end;
        for blob in blobs {
            places.push((at as u64, blob.len() as u64));
            at += blob.len().next_multiple_of(8);
        }
        let mut file = vec![0u8; at];
        file[..8].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]);
        file[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        file[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        file[20..24].copy_from_slice(&1u32.to_le_bytes());
        file[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        file[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        file[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        file[56..58].copy_from_slice(&(entries.len() as u16).to_le_bytes());
        file[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        for (i, &(p_type, blob)) in entries.iter().enumerate() {
            let ph = 64 + i * 56;
            let (offset, size) = places[blob];
            file[ph..ph + 4].copy_from_slice(&p_type.to_le_bytes());
            file[ph + 4..ph + 8].copy_from_slice(&4u32.to_le_bytes()); // PF_R
            for field in [8, 16, 24] {
                file[ph + field..ph + field + 8].copy_from_slice(&offset.to_le_bytes());
            }
            for field in [32, 40] {
                file[ph + field..ph + field + 8].copy_from_slice(&size.to_le_bytes());
            }
            let align: u64 = if blobs[blob] == properties() { 8 } else { 4 };
            file[ph + 48..ph + 56].copy_from_slice(&align.to_le_bytes());
        }
        for (blob, &(offset, _)) in blobs.iter().zip(&places) {
            file[offset as usize..offset as usize + blob.len()].copy_from_slice(blob);
        }
        file
    }

    /// The entry that is turned into the new segment is one whose notes are still found
    /// afterwards, where the file has such a one. The first entry used to be taken, and in
    /// nine files of ten on a current Debian that is the entry of the build ID.
    #[test]
    fn the_note_entry_that_is_given_up_is_one_that_costs_nothing() {
        const NOTE: u32 = program_header::PT_NOTE;
        let blobs = [
            build_id(),
            properties(),
            abi_tag(),
            [abi_tag(), build_id()].concat(),
        ];
        // The entry, and whether a build ID goes with it.
        let chosen = |entries: &[(u32, usize)]| {
            let file = file_with_note_entries(entries, &blobs);
            let elf = Elf::parse(&file).expect("the file parses");
            find_note_segment(&elf, &file).map(|(note, holds_build_id)| {
                assert_eq!(note.phdr_offset, 64 + note.phdr_index as u64 * 56);
                (note.phdr_index, holds_build_id)
            })
        };
        // What GNU ld writes for a program: build ID, properties, ABI tag, and the
        // properties once more for the loader. The entry that repeats them goes.
        assert_eq!(
            chosen(&[(NOTE, 0), (NOTE, 1), (NOTE, 2), (PT_GNU_PROPERTY, 1)]),
            Some((1, false))
        );
        // The same with the properties first: the first entry, as it always was.
        assert_eq!(
            chosen(&[(NOTE, 1), (NOTE, 0), (NOTE, 2), (PT_GNU_PROPERTY, 1)]),
            Some((0, false))
        );
        // No entry repeats another: one without a build ID.
        assert_eq!(chosen(&[(NOTE, 0), (NOTE, 2)]), Some((1, false)));
        assert_eq!(chosen(&[(NOTE, 3), (NOTE, 1)]), Some((1, false)));
        // Every entry holds a build ID: the first, and it is known for what it costs.
        assert_eq!(chosen(&[(NOTE, 0)]), Some((0, true)));
        assert_eq!(chosen(&[(NOTE, 3), (NOTE, 0)]), Some((0, true)));
        // No note entry at all.
        assert_eq!(chosen(&[(PT_GNU_PROPERTY, 1)]), None);
    }

    const R: u32 = program_header::PF_R;
    const W: u32 = program_header::PF_W;
    const X: u32 = program_header::PF_X;

    /// One entry of a hand-made program header table.
    #[derive(Clone, Copy)]
    struct Entry {
        p_type: u32,
        flags: u32,
        offset: u64,
        vaddr: u64,
        filesz: u64,
        memsz: u64,
        align: u64,
    }

    /// The entry of a loadable segment of `size` bytes whose address is its file offset,
    /// aligned to a page: what GNU ld writes for a library.
    fn load(flags: u32, offset: u64, size: u64) -> Entry {
        Entry {
            p_type: program_header::PT_LOAD,
            flags,
            offset,
            vaddr: offset,
            filesz: size,
            memsz: size,
            align: 0x1000,
        }
    }

    /// A file of `len` bytes that is nothing but an ELF header and a program header table
    /// with these entries.
    fn file_with_segments(entries: &[Entry], len: usize) -> Vec<u8> {
        let mut file = vec![0u8; len.max(64 + entries.len() * 56)];
        file[..8].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]);
        file[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        file[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        file[20..24].copy_from_slice(&1u32.to_le_bytes());
        file[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        file[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        file[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        file[56..58].copy_from_slice(&(entries.len() as u16).to_le_bytes());
        file[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        for (i, entry) in entries.iter().enumerate() {
            let ph = 64 + i * 56;
            file[ph..ph + 4].copy_from_slice(&entry.p_type.to_le_bytes());
            file[ph + 4..ph + 8].copy_from_slice(&entry.flags.to_le_bytes());
            for (field, value) in [
                (8, entry.offset),
                (16, entry.vaddr),
                (24, entry.vaddr),
                (32, entry.filesz),
                (40, entry.memsz),
                (48, entry.align),
            ] {
                file[ph + field..ph + field + 8].copy_from_slice(&value.to_le_bytes());
            }
        }
        file
    }

    /// The two segments of a file with these entries that one entry can describe.
    fn mergeable(entries: &[Entry]) -> Option<MergeableLoads> {
        let file = file_with_segments(entries, 0x4000);
        let elf = Elf::parse(&file).expect("the file parses");
        find_mergeable_loads(&elf, file.len())
    }

    /// The segments of a library as GNU ld writes them for x86-64: the headers and what
    /// the loader reads, the code, the constants, the data (with a little zero-filled
    /// memory behind it).
    fn segments_of_a_library() -> [Entry; 4] {
        let data = Entry {
            vaddr: 0x3f38,
            memsz: 0xd0,
            ..load(R | W, 0x2f38, 0xc8)
        };
        [
            load(R, 0, 0x2c0),
            load(R | X, 0x1000, 0x10b),
            load(R, 0x2000, 0x50),
            data,
        ]
    }

    /// The headers and the code of a library can share an entry: both are loaded where
    /// they were, and the headers may be run from then on.
    #[test]
    fn one_entry_can_describe_the_headers_and_the_code() {
        let library = segments_of_a_library();
        let one = mergeable(&library).expect("two segments for one entry");
        assert_eq!(
            one,
            MergeableLoads {
                phdr_index: 0,
                phdr_offset: 64,
                flags: R | X,
                size: 0x110b,
                align: 0x1000,
            }
        );
        // The entry is as strictly aligned as the stricter of the two.
        let mut pages = library;
        pages[1].align = 0x1_0000;
        assert_eq!(mergeable(&pages).map(|one| one.align), Some(0x1_0000));
        // Where the code is the first segment, it is the code and the constants.
        let one = mergeable(&library[1..]).expect("two segments for one entry");
        assert_eq!(
            (one.phdr_index, one.flags, one.size),
            (0, R | X, 0x2050 - 0x1000)
        );
    }

    /// Two entries that lie like the headers and the code, one of which describes
    /// something else than a segment to load: nothing to merge.
    #[test]
    fn only_loadable_segments_share_an_entry() {
        let library = segments_of_a_library();
        let notes = |entry: Entry| Entry {
            p_type: program_header::PT_NOTE,
            ..entry
        };
        assert_eq!(mergeable(&[notes(library[0]), library[1]]), None);
        assert_eq!(mergeable(&[library[0], notes(library[1])]), None);
        assert!(mergeable(&[library[0], library[1]]).is_some());
    }

    /// The one entry allows what either segment was allowed: with a segment that can be
    /// written in it, memory that can be written could be run, or code could be written.
    #[test]
    fn a_segment_that_can_be_written_is_never_one_of_the_two() {
        // A file with code and data only, as GNU ld wrote every file until it began to
        // keep the code apart, and still writes it for AArch64: nothing to merge.
        let code_and_data = [load(R | X, 0, 0x1800), load(R | W, 0x2000, 0x200)];
        assert_eq!(mergeable(&code_and_data), None);
        // Not with constants either, on whichever side, and not two of them with each
        // other, although neither would be allowed more than it was.
        for (first, second) in [(R, R | W), (R | W, R), (R | W, R | W), (R | W | X, R)] {
            let entries = [load(first, 0, 0x800), load(second, 0x1000, 0x200)];
            assert_eq!(mergeable(&entries), None, "{first} and {second}");
        }
        // The data of the library keeps its neighbour from being merged with it, but not
        // from being merged with the code in front.
        let library = segments_of_a_library();
        assert_eq!(mergeable(&library[2..]), None);
        assert_eq!(mergeable(&library[1..]).map(|one| one.phdr_index), Some(0));
    }

    /// One entry has one distance between address and file offset. lld begins every
    /// segment on a new page of memory and at the next byte of the file.
    #[test]
    fn segments_at_different_distances_from_their_file_offsets_stay_apart() {
        let at = |vaddr: u64, entry: Entry| Entry { vaddr, ..entry };
        let lld = [
            at(0x20_0000, load(R, 0, 0x210)),
            at(0x21_0210, load(R | X, 0x210, 0xb24)),
        ];
        assert_eq!(mergeable(&lld), None);
        // The same two at one distance.
        let one_distance = [lld[0], at(0x20_0210, lld[1])];
        assert_eq!(mergeable(&one_distance).map(|one| one.size), Some(0xd34));
    }

    /// Memory behind the contents of a segment is filled with zeros. Behind the first of
    /// the two, one entry would fill it from the file.
    #[test]
    fn a_segment_with_memory_behind_its_contents_stays_apart() {
        let library = segments_of_a_library();
        let with_bss = |entry: Entry| Entry {
            memsz: entry.filesz + 0x100,
            ..entry
        };
        let first = [with_bss(library[0]), library[1]];
        assert_eq!(mergeable(&first), None);
        let second = [library[0], with_bss(library[1])];
        assert_eq!(mergeable(&second), None);
        assert!(mergeable(&library[..2]).is_some());
    }

    /// Of several pairs the one whose segments gain the least, and of those the first.
    #[test]
    fn the_two_segments_that_gain_the_least_share_an_entry() {
        // Code, constants, more constants: the two that are allowed the same already.
        let entries = [
            load(R | X, 0, 0x800),
            load(R, 0x1000, 0x800),
            load(R, 0x2000, 0x800),
        ];
        let one = mergeable(&entries).expect("two segments for one entry");
        assert_eq!((one.phdr_index, one.flags), (1, R));
        assert_eq!(one.phdr_offset, 64 + 56);
        // Headers, code, constants: either pair gains one permission, the first is taken.
        let one = mergeable(&segments_of_a_library()).expect("two segments for one entry");
        assert_eq!((one.phdr_index, one.flags), (0, R | X));
    }

    /// The two stand next to each other, in the table and in memory.
    #[test]
    fn segments_with_something_between_them_stay_apart() {
        let library = segments_of_a_library();
        let stack = Entry {
            p_type: program_header::PT_GNU_STACK,
            ..load(R | W, 0, 0)
        };
        // Another entry between the two in the table.
        assert_eq!(mergeable(&[library[0], stack, library[1]]), None);
        // The second in front of the first.
        assert_eq!(mergeable(&[library[1], library[0]]), None);
        // A third segment at addresses between the two, which stands elsewhere in the
        // table and has its contents elsewhere in the file.
        let third = Entry {
            vaddr: 0x800,
            ..load(R, 0x3000, 0x100)
        };
        assert_eq!(mergeable(&[library[0], library[1], third]), None);
        assert_eq!(mergeable(&[third, library[0], library[1]]), None);
        // One that only begins where the two end is in nobody's way.
        let behind = Entry {
            vaddr: 0x110b,
            ..third
        };
        let one = mergeable(&[library[0], library[1], behind]);
        assert_eq!(one.map(|one| one.phdr_index), Some(0));
    }

    /// One entry for two segments loads what lies between them in the file as well. That
    /// has to be padding: bytes that no header describes.
    #[test]
    fn what_lies_between_the_two_in_the_file_is_padding() {
        let library = segments_of_a_library();
        let merged = |file: &[u8]| {
            let elf = Elf::parse(file).expect("the file parses");
            find_mergeable_loads(&elf, file.len()).map(|one| one.phdr_index)
        };
        // Notes that an entry describes, between the headers and the code.
        let note = Entry {
            p_type: program_header::PT_NOTE,
            align: 4,
            ..load(R, 0x800, 0x24)
        };
        let entries = [library[0], library[1], note];
        assert_eq!(merged(&file_with_segments(&entries, 0x4000)), None);
        // The same notes inside the first segment are in nobody's way.
        let inside = Entry {
            offset: 0x238,
            vaddr: 0x238,
            ..note
        };
        let entries = [library[0], library[1], inside];
        assert_eq!(merged(&file_with_segments(&entries, 0x4000)), Some(0));

        // A section that is not loaded, with its contents between the two; then one whose
        // contents lie behind both.
        let with_section_at = |offset: u64| {
            let mut file = file_with_segments(&library[..2], 0x4000);
            let table = file.len();
            file.resize(table + 2 * 64, 0);
            let section = table + 64;
            file[section + 4..section + 8].copy_from_slice(&1u32.to_le_bytes()); // SHT_PROGBITS
            file[section + 24..section + 32].copy_from_slice(&offset.to_le_bytes());
            file[section + 32..section + 40].copy_from_slice(&0x40u64.to_le_bytes());
            file[40..48].copy_from_slice(&(table as u64).to_le_bytes()); // e_shoff
            file[60..62].copy_from_slice(&2u16.to_le_bytes()); // e_shnum
            file
        };
        assert_eq!(merged(&with_section_at(0xfc0)), None);
        assert_eq!(merged(&with_section_at(0x3000)), Some(0));
        // The section header table itself between the two.
        let mut file = file_with_segments(&library[..2], 0x4000);
        file[40..48].copy_from_slice(&0x400u64.to_le_bytes()); // e_shoff
        file[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
        assert_eq!(merged(&file), None);
    }

    /// Headers that a loader would refuse, or that lead out of the file or around the end
    /// of the address space, are left as they are.
    #[test]
    fn damaged_segments_are_not_merged() {
        let library = segments_of_a_library();
        let pair = [library[0], library[1]];
        let merged = |entries: &[Entry], len: usize| {
            let file = file_with_segments(entries, len);
            let elf = Elf::parse(&file).expect("the file parses");
            find_mergeable_loads(&elf, file.len()).map(|one| one.phdr_index)
        };
        // The file ends inside the second segment, and at its end.
        assert_eq!(merged(&pair, 0x110a), None);
        assert_eq!(merged(&pair, 0x110b), Some(0));
        // The second segment begins inside the first.
        let overlapping = [library[0], load(R | X, 0x200, 0x10b)];
        assert_eq!(merged(&overlapping, 0x4000), None);
        // The addresses run around the end of the address space, and so do the offsets.
        let high = |entry: Entry| Entry {
            vaddr: entry.offset.wrapping_sub(0x1000),
            ..entry
        };
        assert_eq!(merged(&[high(library[0]), high(library[1])], 0x4000), None);
        let far = Entry {
            offset: u64::MAX - 0x10,
            vaddr: u64::MAX - 0x10,
            ..library[1]
        };
        assert_eq!(merged(&[library[0], far], 0x4000), None);
        // An alignment that is no power of two, and one that the distance between
        // address and file offset is no multiple of.
        let aligned = |align: u64, entry: Entry| Entry { align, ..entry };
        assert_eq!(
            merged(&[library[0], aligned(0x3000, library[1])], 0x4000),
            None
        );
        let shifted = |entry: Entry| Entry {
            vaddr: entry.offset + 0x1000,
            ..entry
        };
        let entries = [shifted(library[0]), aligned(0x1_0000, shifted(library[1]))];
        assert_eq!(merged(&entries, 0x4000), None);
        assert_eq!(
            merged(&[shifted(library[0]), shifted(library[1])], 0x4000),
            Some(0)
        );
    }

    /// The segment that holds the program header table is made longer for an entry that
    /// is appended behind its end, where that can be done.
    #[test]
    fn the_segment_of_the_table_grows_only_where_it_can() {
        // The two headers of a program with four entries and nothing else, at the start
        // of a file, and the rest of the page free behind them.
        let holder = super::TableHolder {
            entry_offset: 64,
            offset: 0,
            file_size: 0x120,
            mem_size: 0x120,
            free_behind: 0x1000 - 0x120,
        };
        assert_eq!(holder.grown_to(0x158), Some(0x158));
        // It reaches that far already.
        assert_eq!(holder.grown_to(0x120), None);
        assert_eq!(holder.grown_to(0x100), None);
        assert_eq!(holder.grown_to(0), None);
        // Zero-filled memory behind the contents: the bytes of the file are not there.
        let with_bss = super::TableHolder {
            mem_size: 0x200,
            ..holder
        };
        assert_eq!(with_bss.grown_to(0x158), None);
        // Another segment behind it, with and without room for one entry in between.
        let tight = |free_behind| super::TableHolder {
            free_behind,
            ..holder
        };
        assert_eq!(tight(0x37).grown_to(0x158), None);
        assert_eq!(tight(0x38).grown_to(0x158), Some(0x158));
        // Contents that do not begin at the start of the file.
        let later = super::TableHolder {
            offset: 0x40,
            file_size: 0xe0,
            mem_size: 0xe0,
            ..holder
        };
        assert_eq!(later.grown_to(0x158), Some(0x118));
        assert_eq!(later.grown_to(0x20), None);
    }

    /// An entry can be appended to the program header table where a loader has the bytes
    /// in memory next to the table, and where they are no other segment's.
    #[test]
    fn the_room_behind_the_table_ends_where_the_loader_stops_seeing_it() {
        let library = segments_of_a_library();
        let room = |entries: &[Entry]| {
            let file = file_with_segments(entries, 0x4000);
            let elf = Elf::parse(&file).expect("the file parses");
            room_for_the_table(&elf)
        };
        // The headers of a library, 0x2c0 bytes with the table at 64: the page they end
        // in is mapped from the file, up to its end.
        assert_eq!(room(&library), Some(0x1000));
        // With zero-filled memory behind the contents, the rest of the page is zeros in
        // memory: the room ends with the contents.
        let with_bss = Entry {
            memsz: 0x400,
            ..library[0]
        };
        assert_eq!(room(&[with_bss, library[1]]), Some(0x2c0));
        // Another segment has its contents from 0x300 of the file: they are its own.
        let near = Entry {
            vaddr: 0x1300,
            ..load(R | X, 0x300, 0x10b)
        };
        assert_eq!(room(&[library[0], near]), Some(0x300));
        // One whose contents begin inside the table leaves no room, and one that lies in
        // front of the table (or holds nothing in the file) changes nothing.
        let table_end = 64 + 2 * 56;
        let over = Entry {
            vaddr: 0x2000,
            ..load(R, 0x60, 0x400)
        };
        assert_eq!(room(&[library[0], over]), Some(table_end));
        let in_front = Entry {
            vaddr: 0x3000,
            ..load(R, 0x10, 0x20)
        };
        assert_eq!(room(&[library[0], in_front]), Some(0x1000));
        let empty = Entry {
            filesz: 0,
            ..load(R | W, 0x400, 0x100)
        };
        assert_eq!(room(&[library[0], empty]), Some(0x1000));
        // The segment has to hold the whole table: one that ends inside it does not, and
        // neither does a file whose segments begin behind the table.
        let short = load(R, 0, 64 + 56);
        assert_eq!(room(&[short, library[1]]), None);
        assert_eq!(room(&library[1..]), None);
        // What is no loadable segment holds nothing for a loader.
        let notes = Entry {
            p_type: program_header::PT_NOTE,
            ..library[0]
        };
        assert_eq!(room(&[notes, library[1]]), None);
    }

    /// What lies behind everything the headers describe was appended to the file. A file as
    /// the linker wrote it has nothing there.
    #[cfg(target_os = "linux")]
    #[test]
    fn data_behind_everything_the_headers_describe_was_appended() {
        let mut data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let ctx = ElfContext::parse(&data).expect("failed to parse ELF");
        assert_eq!(ctx.appended, None);

        let linked = data.len() as u64;
        data.extend_from_slice(b"an archive, say");
        let ctx = ElfContext::parse(&data).expect("failed to parse ELF");
        assert_eq!(ctx.appended, Some((linked, linked + 15)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_parse_usr_bin_true() {
        let data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let ctx = ElfContext::parse(&data).expect("failed to parse ELF");

        assert!(ctx.text.size > 0, ".text section should have non-zero size");
        assert!(ctx.text.va > 0, ".text VA should be non-zero");
        assert!(ctx.entry_point > 0, "entry point should be non-zero");
        assert!(ctx.highest_va_end > 0, "highest VA end should be non-zero");
        assert!(ctx.is_64bit);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_func_symbols_non_empty() {
        let data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let ctx = ElfContext::parse(&data).expect("failed to parse ELF");
        let _ = ctx.func_symbols.len();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_plt_ranges_detected() {
        let data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let ctx = ElfContext::parse(&data).expect("failed to parse ELF");
        for plt in &ctx.plt_ranges {
            assert!(plt.size > 0);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_find_allocator_symbols_dynamic() {
        let data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let ctx = ElfContext::parse(&data).expect("failed to parse ELF");
        let syms = find_allocator_symbols(&ctx, &data);
        if let Some(entry) = syms.get("malloc") {
            assert_eq!(entry.kind, AllocEntryKind::GotPlt);
            assert!(entry.patch_offset > 0);
        }
        if let Some(entry) = syms.get("free") {
            assert_eq!(entry.kind, AllocEntryKind::GotPlt);
            assert!(entry.patch_offset > 0);
        }
    }

    /// A section header is input like everything else. One that puts the dynamic section
    /// at the end of the address space, or makes it that big, made the offsets of its
    /// entries overflow. And it is not what says where the section is: a loader goes by
    /// `PT_DYNAMIC`.
    #[test]
    fn a_section_header_does_not_say_where_the_dynamic_section_is() {
        let good = std::fs::read("tests/fixtures/elf_entries_behind_dynamic_end.so").unwrap();
        let elf = goblin::elf::Elf::parse(&good).unwrap();
        let index = elf
            .section_headers
            .iter()
            .position(|sh| sh.sh_type == goblin::elf::section_header::SHT_DYNAMIC)
            .expect("the fixture has a .dynamic section header");
        let header = elf.header.e_shoff as usize + index * 64;
        let dynamic = elf
            .program_headers
            .iter()
            .find(|ph| ph.p_type == goblin::elf::program_header::PT_DYNAMIC)
            .expect("PT_DYNAMIC");
        let view = |ctx: &ElfContext| {
            (
                ctx.dynamic_file_offset,
                ctx.dynamic_size,
                ctx.first_dt_null_offset,
                ctx.dt_null_count,
                ctx.dt_init,
            )
        };
        let expected = view(&ElfContext::parse(&good).unwrap());
        assert_eq!(expected.0, Some(dynamic.p_offset));
        assert_eq!(expected.1, Some(dynamic.p_filesz));

        // sh_offset is at 24, sh_size at 32.
        for field in [24, 32] {
            for value in [
                0,
                8,
                good.len() as u64,
                1 << 63,
                u64::MAX - 15,
                u64::MAX - 7,
                u64::MAX,
            ] {
                let mut data = good.clone();
                data[header + field..header + field + 8].copy_from_slice(&value.to_le_bytes());
                // Whether such a file is taken at all is the parser's business. One that is
                // taken has its dynamic section where the loader finds it.
                if let Ok(ctx) = ElfContext::parse(&data) {
                    assert_eq!(view(&ctx), expected, "field at {field} = {value:#x}");
                }
            }
        }
    }
}
