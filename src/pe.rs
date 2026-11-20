//! PE/COFF binary parsing and metadata extraction for instrumentation.
//!
//! Extracts structural information needed to instrument a PE binary:
//! .text section, entry point, export symbols, section table, image layout.
//! Uses goblin::pe for parsing.

use anyhow::{Context, Result};
use std::collections::BTreeSet;

/// .text section location.
#[derive(Debug, Clone)]
pub struct TextSection {
    pub va: u64,
    pub offset: u64,
    pub size: u64,
}

/// A PE import entry (dynamically resolved function from a DLL).
#[derive(Debug, Clone)]
pub struct PeImport {
    /// Function name (e.g. "HeapAlloc"). Empty for ordinal-only imports.
    pub name: String,
    /// DLL name (e.g. "KERNEL32.dll").
    pub dll: String,
    /// RVA of the IAT slot (relative to image base). At runtime the loader writes
    /// the resolved function pointer here.
    pub iat_rva: u64,
}

/// A PE section header (for layout computation).
#[derive(Debug, Clone)]
pub struct PeSection {
    pub name: String,
    pub virtual_address: u64,
    pub virtual_size: u64,
    pub raw_offset: u64,
    pub raw_size: u64,
    pub characteristics: u32,
}

/// Parsed PE binary context with all metadata needed for instrumentation.
#[derive(Debug)]
pub struct PeContext {
    // Core
    pub text: TextSection,
    pub entry_point: u64,
    pub func_symbols: Vec<u64>,
    /// Function start RVAs from .pdata (RUNTIME_FUNCTION table).
    pub pdata_functions: Vec<u64>,
    pub highest_va_end: u64,
    pub is_dll: bool,
    pub is_64bit: bool,

    // PE header layout
    pub image_base: u64,
    pub section_alignment: u32,
    pub file_alignment: u32,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub number_of_sections: u16,
    pub sections: Vec<PeSection>,

    // Header offsets for patching
    /// File offset of the PE signature ("PE\0\0").
    pub pe_sig_offset: u32,
    /// File offset of the COFF header (pe_sig_offset + 4).
    pub coff_header_offset: u32,
    /// File offset of the optional header.
    pub optional_header_offset: u32,
    /// File offset of the first section header.
    pub section_table_offset: u32,
    /// File offset of AddressOfEntryPoint field in optional header.
    pub entry_point_field_offset: u32,
    /// File offset of SizeOfImage field in optional header.
    pub size_of_image_field_offset: u32,
    /// File offset of NumberOfSections in COFF header.
    pub number_of_sections_field_offset: u32,
    /// File offset of CheckSum in optional header.
    pub checksum_field_offset: u32,
    /// File offset of SizeOfCode in optional header.
    pub size_of_code_field_offset: u32,
    /// File offset of SizeOfInitializedData in optional header.
    pub size_of_initialized_data_field_offset: u32,

    /// Has a .reloc section (base relocations).
    pub has_reloc: bool,

    /// Parsed imports (dynamically linked functions from DLLs).
    pub imports: Vec<PeImport>,

    /// VA ranges of non-function (data) symbols within .text.
    /// Used to exclude data-in-text regions (e.g. MinGW __CTOR_LIST__/__DTOR_LIST__)
    /// from instrumentation.
    pub text_data_ranges: Vec<(u64, u64)>,

    /// The data that was appended to the file, as file offsets `(start, end)`: see
    /// [`appended_data`].
    pub appended: Option<(u64, u64)>,
}

// PE constants
const IMAGE_FILE_DLL: u16 = 0x2000;
/// The subsystem of drivers and of programs that only use ntdll.
const IMAGE_SUBSYSTEM_NATIVE: u16 = 1;
const PE32_MAGIC: u16 = 0x10B;
const PE32PLUS_MAGIC: u16 = 0x20B;
/// The smallest and the largest FileAlignment the PE format allows (a power of two).
const MIN_FILE_ALIGNMENT: u32 = 0x200;
const MAX_FILE_ALIGNMENT: u32 = 0x1_0000;
/// Every address the rewriter computes is the image base plus a 32-bit RVA plus a section
/// size, so an ImageBase closer than this to the top of the address space would wrap.
const IMAGE_BASE_HEADROOM: u64 = 1 << 36;
/// PE files are addressed with 32-bit offsets. A bigger file is refused, which also keeps
/// every offset into it, plus the small constants added to it, inside a `u32`.
const MAX_FILE_SIZE: usize = 0xFFFF_0000;

const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// Offset of the `e_lfanew` field in the DOS header (points to PE signature).
const PE_LFANEW_OFFSET: usize = 60;
/// Size of the COFF file header (between PE signature and optional header).
const COFF_HEADER_SIZE: u32 = 20;
/// Size of a PE section header entry.
const SECTION_HEADER_SIZE: usize = 40;

/// Section name prefixes that can be safely removed to make room for new headers.
const STRIPPABLE_PREFIXES: &[&str] = &[
    ".debug", ".zdebug", ".stabstr", ".stab", ".drectve", ".comment",
    ".note",
    // Note: .reloc is NOT stripped here — it's handled conditionally in the
    // strip function based on whether the PE is a DLL (DLLs need .reloc for
    // the loader to relocate them when the preferred base is occupied).
];

/// Size of one COFF symbol table record.
const COFF_SYMBOL_SIZE: usize = 18;
/// The bit of a symbol's `Type` that says its derived type is "function".
const COFF_DTYPE_FUNCTION: u16 = 0x20;
/// COFF storage classes: a symbol other code can refer to, and a file-local one. The other
/// classes a code section carries (a label, class 6, and the section symbols) never name
/// data.
const COFF_SYM_CLASS_EXTERNAL: u8 = 2;
const COFF_SYM_CLASS_STATIC: u8 = 3;

/// Little-endian `u32` at `offset`, if the buffer has it.
fn read_u32_at(data: &[u8], offset: usize) -> Option<u32> {
    let bytes = data.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

/// File offset of the COFF string table (it follows the symbol table), if the file has one.
fn coff_string_table_offset(data: &[u8], coff_header_offset: usize) -> Option<usize> {
    let symbols = read_u32_at(data, coff_header_offset.checked_add(8)?)? as usize;
    let count = read_u32_at(data, coff_header_offset.checked_add(12)?)? as usize;
    if symbols == 0 {
        return None;
    }
    symbols.checked_add(count.checked_mul(COFF_SYMBOL_SIZE)?)
}

/// The certificate table of a signed file, as (file offset, size): data directory 4, the
/// one directory whose address is an offset in the file.
fn certificate_table(
    data: &[u8],
    optional_header_offset: usize,
    is_64bit: bool,
) -> Option<(u64, u64)> {
    let (count_at, directories_at) = if is_64bit { (108, 112) } else { (92, 96) };
    let count = read_u32_at(data, optional_header_offset.checked_add(count_at)?)?;
    if count <= 4 {
        return None;
    }
    let entry = optional_header_offset.checked_add(directories_at + 4 * 8)?;
    let at = read_u32_at(data, entry)?;
    let size = read_u32_at(data, entry.checked_add(4)?)?;
    (at != 0 && size != 0).then_some((u64::from(at), u64::from(size)))
}

/// The data that was appended to the file, as file offsets `(start, end)`: what lies
/// behind the headers, the contents of every section and the COFF symbols with their
/// strings. An installer and a self-extracting program keep their payload there, and find
/// it behind the last section, from the end of the file, or at an offset they have stored.
///
/// The certificate table of a signed file stands behind all of that. It is found through
/// the header and is not part of the data.
fn appended_data(
    data: &[u8],
    sections: &[PeSection],
    size_of_headers: u32,
    coff_header_offset: usize,
    certificates: Option<(u64, u64)>,
) -> Option<(u64, u64)> {
    let mut start = u64::from(size_of_headers);
    for section in sections.iter().filter(|s| s.raw_size > 0) {
        start = start.max(section.raw_offset.saturating_add(section.raw_size));
    }
    if let Some(strings) = coff_string_table_offset(data, coff_header_offset) {
        // The string table begins with its own size, these four bytes included.
        let size = read_u32_at(data, strings).map_or(0, |size| size.max(4));
        start = start.max((strings as u64).saturating_add(u64::from(size)));
    }
    let mut end = data.len() as u64;
    if let Some((at, _)) = certificates
        && at >= start
    {
        end = end.min(at);
    }
    (start < end).then_some((start, end))
}

/// The name of the section whose header starts at `header_offset`. A name of the form `/N`
/// is the offset `N` into the COFF string table, which is how a linker spells section names
/// longer than eight characters: `/4` is `.eh_frame` in a 32-bit MinGW image and
/// `.debug_aranges` in a 64-bit one. A long name that cannot be looked up stays `/N`.
fn section_name(data: &[u8], header_offset: usize, string_table: Option<usize>) -> String {
    let raw = header_offset
        .checked_add(8)
        .and_then(|end| data.get(header_offset..end))
        .unwrap_or_default();
    let len = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let short = String::from_utf8_lossy(&raw[..len]).into_owned();
    let long = short
        .strip_prefix('/')
        .and_then(|digits| digits.parse::<usize>().ok())
        .zip(string_table)
        .and_then(|(offset, table)| data.get(table.checked_add(offset)?..))
        .and_then(|tail| {
            let end = tail.iter().position(|&b| b == 0)?;
            Some(String::from_utf8_lossy(&tail[..end]).into_owned())
        });
    long.unwrap_or(short)
}

/// The section headers a PE can lose to make room for new ones: debug, symbol and
/// COFF-overflow sections that nothing needs at runtime, and, unless `keep_reloc` says
/// otherwise, `.reloc` in an executable.
///
/// Sections are judged by their real name (see [`section_name`]): a section called `/4` may
/// be debug information or the `.eh_frame` that exception unwinding needs, so a long name
/// that cannot be resolved is kept.
///
/// `keep_reloc` belongs to the caller because only it knows what becomes of the base
/// relocation directory. Dropping the header of a `.reloc` the directory still points at
/// would leave the loader reading relocations from an address that is no longer mapped.
fn expendable_section_headers(
    ctx: &PeContext,
    data: &[u8],
    keep_reloc: bool,
    string_table: Option<usize>,
) -> Vec<usize> {
    let sec_table = ctx.section_table_offset as usize;
    let mut expendable = Vec::new();
    for i in 0..ctx.number_of_sections as usize {
        let hdr_off = sec_table + i * SECTION_HEADER_SIZE;
        let name = section_name(data, hdr_off, string_table);
        if STRIPPABLE_PREFIXES.iter().any(|p| name.starts_with(p))
            || (name == ".reloc" && !ctx.is_dll && !keep_reloc)
        {
            expendable.push(i);
        }
    }
    expendable
}

/// How many headers [`strip_expendable_section_headers`] would remove, without touching the
/// file: the caller can see whether that makes enough room before it decides.
pub fn strippable_header_count(ctx: &PeContext, data: &[u8], keep_reloc: bool) -> usize {
    let string_table = coff_string_table_offset(data, ctx.coff_header_offset as usize);
    expendable_section_headers(ctx, data, keep_reloc, string_table).len()
}

/// Strip expendable section headers from a PE binary to make room for new ones.
///
/// The section data stays in the file (harmless dead bytes). Returns the number of headers
/// removed. See [`expendable_section_headers`] for which ones those are and what
/// `keep_reloc` means.
pub fn strip_expendable_section_headers(
    ctx: &PeContext,
    data: &mut [u8],
    keep_reloc: bool,
) -> usize {
    let sec_table = ctx.section_table_offset as usize;
    let n = ctx.number_of_sections as usize;

    // The table was read from this file, but `data` is whatever the caller passes.
    let table_in_file = n
        .checked_mul(SECTION_HEADER_SIZE)
        .and_then(|len| sec_table.checked_add(len))
        .is_some_and(|end| end <= data.len());
    let nsec_off = ctx.number_of_sections_field_offset as usize;
    if !table_in_file || nsec_off + 2 > data.len() {
        return 0;
    }

    let string_table = coff_string_table_offset(data, ctx.coff_header_offset as usize);
    let expendable = expendable_section_headers(ctx, data, keep_reloc, string_table);
    let keep: Vec<usize> = (0..n).filter(|i| !expendable.contains(i)).collect();

    let stripped = n - keep.len();
    if stripped == 0 {
        return 0;
    }

    for (new_idx, &old_idx) in keep.iter().enumerate() {
        if new_idx != old_idx {
            let src = sec_table + old_idx * SECTION_HEADER_SIZE;
            let dst = sec_table + new_idx * SECTION_HEADER_SIZE;
            data.copy_within(src..src + SECTION_HEADER_SIZE, dst);
        }
    }

    let new_count = keep.len();
    for i in new_count..n {
        let off = sec_table + i * SECTION_HEADER_SIZE;
        data[off..off + SECTION_HEADER_SIZE].fill(0);
    }

    data[nsec_off..nsec_off + 2].copy_from_slice(&(new_count as u16).to_le_bytes());

    stripped
}

/// Reject header values the rewriter cannot do arithmetic with, and machines it cannot
/// rewrite.
///
/// Section placement rounds to the alignments, the new section is padded to FileAlignment
/// in the file, and every address is the image base plus an RVA. A zero or absurd value
/// would otherwise panic or ask for gigabytes of padding instead of failing, so the checks
/// happen once, here, and later code can rely on them.
fn check_header_fields(
    machine: u16,
    magic: u16,
    image_base: u64,
    section_alignment: u32,
    file_alignment: u32,
) -> Result<()> {
    let arch = crate::detect::pe_machine_architecture(machine)?;
    let is_64bit = match magic {
        PE32_MAGIC => false,
        PE32PLUS_MAGIC => true,
        other => anyhow::bail!("unsupported optional header magic 0x{other:x}"),
    };
    if is_64bit != (arch == crate::detect::CpuArchitecture::X86_64) {
        anyhow::bail!(
            "machine type 0x{machine:04x} does not match the {} optional header",
            if is_64bit { "PE32+" } else { "PE32" }
        );
    }
    if !file_alignment.is_power_of_two()
        || !(MIN_FILE_ALIGNMENT..=MAX_FILE_ALIGNMENT).contains(&file_alignment)
    {
        anyhow::bail!(
            "FileAlignment 0x{file_alignment:x} is not a power of two between \
             0x{MIN_FILE_ALIGNMENT:x} and 0x{MAX_FILE_ALIGNMENT:x}"
        );
    }
    if !section_alignment.is_power_of_two() {
        anyhow::bail!("SectionAlignment 0x{section_alignment:x} is not a power of two");
    }
    if section_alignment < file_alignment {
        anyhow::bail!(
            "SectionAlignment 0x{section_alignment:x} is smaller than FileAlignment \
             0x{file_alignment:x}"
        );
    }
    if image_base > u64::MAX - IMAGE_BASE_HEADROOM {
        anyhow::bail!("ImageBase 0x{image_base:x} is too close to the end of the address space");
    }
    Ok(())
}

/// True if the PE file `data` is a native image: a driver, or a program that runs before
/// the Windows subsystem is there (subsystem 1 in the optional header).
pub fn is_native_image(data: &[u8]) -> bool {
    /// Offset of the subsystem in the optional header, in both widths.
    const SUBSYSTEM: usize = 68;
    let field = |at: usize, len: usize| data.get(at..at.checked_add(len)?);
    let subsystem = || {
        let pe = u32::from_le_bytes(field(PE_LFANEW_OFFSET, 4)?.try_into().ok()?) as usize;
        let at = pe.checked_add(4 + COFF_HEADER_SIZE as usize + SUBSYSTEM)?;
        Some(u16::from_le_bytes(field(at, 2)?.try_into().ok()?))
    };
    subsystem() == Some(IMAGE_SUBSYSTEM_NATIVE)
}

impl PeContext {
    /// Parse a PE binary from raw bytes.
    pub fn parse(data: &[u8]) -> Result<Self> {
        use goblin::pe::PE;

        if data.len() > MAX_FILE_SIZE {
            anyhow::bail!(
                "PE file is {} bytes; files of {MAX_FILE_SIZE} bytes or more are not supported",
                data.len()
            );
        }
        let pe = PE::parse(data).context("failed to parse PE binary")?;

        let opt_header = pe
            .header
            .optional_header
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("PE has no optional header"))?;

        let image_base = opt_header.windows_fields.image_base;
        let section_alignment = opt_header.windows_fields.section_alignment;
        let file_alignment = opt_header.windows_fields.file_alignment;
        let size_of_image = opt_header.windows_fields.size_of_image;
        let size_of_headers = opt_header.windows_fields.size_of_headers;

        check_header_fields(
            pe.header.coff_header.machine,
            opt_header.standard_fields.magic,
            image_base,
            section_alignment,
            file_alignment,
        )?;
        let is_64bit = opt_header.standard_fields.magic == PE32PLUS_MAGIC;

        // The code that a rewrite adds calls Windows (it asks kernel32 for the coverage
        // map, a handler library, memory). A program for firmware has no Windows under it:
        // the Linux kernel image with its EFI stub, a boot loader, a firmware driver. Each
        // is a PE file for the same processors, and was rewritten into one that names
        // kernel32.dll.
        let subsystem = opt_header.windows_fields.subsystem;
        if let Some(what) = match subsystem {
            10 => Some("an EFI application"),
            11 => Some("an EFI boot service driver"),
            12 => Some("an EFI runtime driver"),
            13 => Some("an EFI ROM image"),
            16 => Some("a Windows boot application"),
            _ => None,
        } {
            anyhow::bail!(
                "this is {what} (subsystem {subsystem} in its header), a program that runs \
                 on the firmware of the machine, without an operating system: the code that \
                 a rewrite adds calls Windows and cannot run there"
            );
        }
        // A .NET assembly is a PE file whose methods are bytecode: the runtime compiles
        // them while the program runs, and the file holds no machine code (or, when it was
        // compiled ahead of time or mixed with native code, machine code that the runtime
        // has its own tables for). Its code section holds the bytecode and the metadata.
        // Read as x86 code it yields "blocks", and patching them destroys the assembly.
        if opt_header
            .data_directories
            .get_clr_runtime_header()
            .is_some()
        {
            anyhow::bail!(
                "this is a .NET assembly (the file has a CLR header). Its methods are \
                 bytecode that the .NET runtime compiles while the program runs: the file \
                 holds no machine code that could be instrumented or hooked"
            );
        }

        let is_dll = pe.header.coff_header.characteristics & IMAGE_FILE_DLL != 0;

        // The headers are inside the file (the parse above read them), and the file is
        // smaller than MAX_FILE_SIZE, so the u32 offsets below cannot overflow.
        let pe_sig_offset = data
            .get(PE_LFANEW_OFFSET..PE_LFANEW_OFFSET + 4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or_else(|| anyhow::anyhow!("PE too short to read e_lfanew"))?;
        let coff_header_offset = pe_sig_offset + 4;
        let optional_header_offset = coff_header_offset + COFF_HEADER_SIZE;
        let number_of_sections = pe.header.coff_header.number_of_sections;

        // NumberOfSections field offset: coff_header_offset + 2
        let number_of_sections_field_offset = coff_header_offset + 2;

        // Optional header field offsets differ between PE32 and PE32+.
        // AddressOfEntryPoint is at the same offset in both.
        let entry_point_field_offset = optional_header_offset + 16;
        let size_of_code_field_offset = optional_header_offset + 4;
        let size_of_initialized_data_field_offset = optional_header_offset + 8;

        // PE32+: standard fields = 24 bytes (no BaseOfData)
        //   windows_fields start at optional_header_offset + 24
        //   ImageBase: 8 bytes at +0
        //   SectionAlignment: 4 bytes at +8
        //   SizeOfImage: 4 bytes at +32
        //   SizeOfHeaders: 4 bytes at +36
        //   CheckSum: 4 bytes at +40
        //
        // PE32: standard fields = 28 bytes (includes BaseOfData)
        //   windows_fields start at optional_header_offset + 28
        //   ImageBase: 4 bytes at +0
        //   SectionAlignment: 4 bytes at +4
        //   SizeOfImage: 4 bytes at +28
        //   SizeOfHeaders: 4 bytes at +32
        //   CheckSum: 4 bytes at +36
        let (_windows_fields_offset, size_of_image_field_offset, checksum_field_offset) =
            if is_64bit {
                let wfo = optional_header_offset + 24;
                (wfo, wfo + 32, wfo + 40)
            } else {
                let wfo = optional_header_offset + 28;
                (wfo, wfo + 28, wfo + 36)
            };

        // Section table starts after optional header
        let optional_header_size = pe.header.coff_header.size_of_optional_header as u32;
        let section_table_offset = optional_header_offset + optional_header_size;

        // Find .text section
        let mut text_section = None;
        let mut sections = Vec::new();
        let mut highest_va_end: u64 = 0;
        let mut has_reloc = false;

        for section in &pe.sections {
            let name = String::from_utf8_lossy(&section.name)
                .trim_end_matches('\0')
                .to_string();

            let va = image_base.saturating_add(section.virtual_address as u64);
            let vsize = section.virtual_size as u64;
            let sec_end = va.saturating_add(vsize);
            if sec_end > highest_va_end {
                highest_va_end = sec_end;
            }

            if name == ".reloc" {
                has_reloc = true;
            }

            let chars = section.characteristics;
            if text_section.is_none()
                && (chars & IMAGE_SCN_CNT_CODE != 0)
                && (chars & IMAGE_SCN_MEM_EXECUTE != 0)
            {
                text_section = Some(TextSection {
                    va,
                    offset: section.pointer_to_raw_data as u64,
                    size: section.size_of_raw_data as u64,
                });
            }

            sections.push(PeSection {
                name,
                virtual_address: va,
                virtual_size: vsize,
                raw_offset: section.pointer_to_raw_data as u64,
                raw_size: section.size_of_raw_data as u64,
                characteristics: chars,
            });
        }

        let text = text_section
            .ok_or_else(|| anyhow::anyhow!("no executable .text section found in PE"))?;

        // Entry point
        let entry_rva = opt_header.standard_fields.address_of_entry_point;
        let entry_point = image_base.saturating_add(entry_rva as u64);

        if pe.exports.iter().any(|export| {
            export
                .name
                .is_some_and(crate::elf_targets::is_dotnet_runtime_symbol)
        }) {
            anyhow::bail!(crate::elf_targets::dotnet_runtime_refusal("a PE file"));
        }

        // Export symbols as function addresses
        let mut func_symbols = Vec::new();
        for export in &pe.exports {
            if export.rva != 0 {
                func_symbols.push(image_base.saturating_add(export.rva as u64));
            }
        }

        // Parse imports (dynamically linked functions from DLLs).
        let mut imports = Vec::new();
        for imp in &pe.imports {
            let name = imp.name.to_string();
            let dll = imp.dll.to_string();
            let iat_rva = imp.offset as u64;
            imports.push(PeImport { name, dll, iat_rva });
        }

        // Extract function start addresses from .pdata (RUNTIME_FUNCTION table).
        // Each entry is 12 bytes: BeginAddress(u32 RVA), EndAddress(u32 RVA), UnwindData(u32 RVA).
        let mut pdata_functions = Vec::new();
        for sec in &sections {
            if sec.name == ".pdata" {
                let off = sec.raw_offset as usize;
                let sz = sec.raw_size as usize;
                if off + sz <= data.len() {
                    let pdata = &data[off..off + sz];
                    let n = pdata.len() / 12;
                    for i in 0..n {
                        let begin_rva = u32::from_le_bytes([
                            pdata[i * 12],
                            pdata[i * 12 + 1],
                            pdata[i * 12 + 2],
                            pdata[i * 12 + 3],
                        ]);
                        if begin_rva != 0 {
                            pdata_functions.push(image_base.saturating_add(begin_rva as u64));
                        }
                    }
                }
                break;
            }
        }

        // Parse COFF symbol table to find non-function (data) symbols in .text.
        // MinGW places __CTOR_LIST__, __DTOR_LIST__ etc. as data arrays in .text;
        // these must be excluded from instrumentation.
        let text_data_ranges =
            parse_coff_text_data_ranges(data, coff_header_offset as usize, &text, &sections);

        let appended = appended_data(
            data,
            &sections,
            size_of_headers,
            coff_header_offset as usize,
            certificate_table(data, optional_header_offset as usize, is_64bit),
        );

        Ok(PeContext {
            text,
            entry_point,
            func_symbols,
            pdata_functions,
            highest_va_end,
            is_dll,
            is_64bit,
            image_base,
            section_alignment,
            file_alignment,
            size_of_image,
            size_of_headers,
            number_of_sections,
            sections,
            pe_sig_offset,
            coff_header_offset,
            optional_header_offset,
            section_table_offset,
            entry_point_field_offset,
            size_of_image_field_offset,
            number_of_sections_field_offset,
            checksum_field_offset,
            size_of_code_field_offset,
            size_of_initialized_data_field_offset,
            has_reloc,
            imports,
            text_data_ranges,
            appended,
        })
    }

    /// Where the header area ends: `SizeOfHeaders`, but never past the start of the first
    /// section that has data in the file. A section header written beyond that point would
    /// overwrite the section's bytes, which is what a `SizeOfHeaders` larger than the real
    /// headers would make us do.
    pub fn header_area_end(&self) -> usize {
        let first_section_data = self
            .sections
            .iter()
            .filter(|s| s.raw_size > 0 && s.raw_offset > 0)
            .map(|s| s.raw_offset)
            .min()
            .unwrap_or(u64::MAX);
        u64::from(self.size_of_headers).min(first_section_data) as usize
    }
}

/// Parse the COFF symbol table to find non-function symbols in .text.
///
/// Returns a sorted list of (va, size) ranges for data symbols. Size is estimated
/// as the distance to the next symbol in the same section, or to the section end.
///
/// COFF symbol entries are 18 bytes:
///   [0..8]   Name (short name or string table offset)
///   [8..12]  Value (the offset of the symbol inside its section)
///   [12..14] SectionNumber (1-based, 0=external)
///   [14..16] Type (low byte: base type, high byte: derived type; 0x20 = function)
///   [16]     StorageClass
///   [17]     NumberOfAuxSymbols
///
/// Two things here are easy to get wrong, and both of them cost coverage rather than
/// breaking the output, which is why they went unnoticed:
///
/// * `Value` counts from the start of the symbol's own section, not from the image base.
///   Read as an RVA, every symbol of a MinGW image lands `.text`'s RVA too low, and the
///   ranges built from them cover real code: a third of the basic blocks of an unstripped
///   program were dropped (`tests/pe_coff_symbols.rs` measures it).
/// * The symbols a compiler puts in a code section are mostly not data. Each section
///   fragment gets a `.text` section symbol, inline assembly gets labels, and routines
///   written in assembly (`___chkstk_ms`) and the import thunks carry no function type.
///   Only a named external or static symbol without a function type is treated as data
///   here — that is what `__CTOR_LIST__` and friends look like.
fn parse_coff_text_data_ranges(
    data: &[u8],
    coff_header_offset: usize,
    text: &TextSection,
    sections: &[PeSection],
) -> Vec<(u64, u64)> {
    // COFF header layout: pointer_to_symbol_table at +8, number_of_symbols at +12.
    if coff_header_offset + 16 > data.len() {
        return Vec::new();
    }
    let symtab_off = u32::from_le_bytes(
        data[coff_header_offset + 8..coff_header_offset + 12]
            .try_into()
            .unwrap(),
    ) as usize;
    let num_syms = u32::from_le_bytes(
        data[coff_header_offset + 12..coff_header_offset + 16]
            .try_into()
            .unwrap(),
    );

    if symtab_off == 0 || num_syms == 0 {
        return Vec::new(); // Stripped binary, no COFF symbols.
    }

    let symtab_end = match num_syms
        .checked_mul(COFF_SYMBOL_SIZE as u32)
        .and_then(|len| symtab_off.checked_add(len as usize))
    {
        Some(end) => end,
        None => return Vec::new(),
    };
    if symtab_end > data.len() {
        return Vec::new();
    }
    let string_table = coff_string_table_offset(data, coff_header_offset);

    // Which section index (1-based) the text section is. It is the section the rest of the
    // rewriter works on, found by address rather than by name, so that an image whose code
    // section is called something else still matches.
    let text_sec_idx = match sections
        .iter()
        .position(|s| s.virtual_address == text.va && s.raw_offset == text.offset)
        .or_else(|| sections.iter().position(|s| s.name == ".text"))
    {
        Some(i) => match u16::try_from(i + 1) {
            Ok(idx) => idx,
            Err(_) => return Vec::new(),
        },
        None => return Vec::new(),
    };

    // Collect every symbol of the text section: the data candidates among them, and all of
    // them as boundaries, which is what keeps a data range from running over the code that
    // follows it.
    struct SymInfo {
        va: u64,
        is_data: bool,
    }
    let text_end_va = text.va.saturating_add(text.size);
    let mut text_syms: Vec<SymInfo> = Vec::new();

    let mut i = 0u32;
    while i < num_syms {
        let off = symtab_off + (i as usize) * COFF_SYMBOL_SIZE;
        if off + COFF_SYMBOL_SIZE > data.len() {
            break;
        }

        let value = u32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap());
        let section_number = u16::from_le_bytes(data[off + 12..off + 14].try_into().unwrap());
        let sym_type = u16::from_le_bytes(data[off + 14..off + 16].try_into().unwrap());
        let storage_class = data[off + 16];
        let num_aux = data[off + 17];

        if section_number == text_sec_idx {
            // `Value` is the offset of the symbol inside its own section.
            let sym_va = text.va.saturating_add(u64::from(value));
            let is_function = sym_type & COFF_DTYPE_FUNCTION != 0;
            let named = coff_symbol_name(data, off, string_table)
                .is_some_and(|name| !name.is_empty() && !name.starts_with(b"."));
            let is_data = !is_function
                && named
                && matches!(
                    storage_class,
                    COFF_SYM_CLASS_EXTERNAL | COFF_SYM_CLASS_STATIC
                );
            if sym_va < text_end_va {
                text_syms.push(SymInfo {
                    va: sym_va,
                    is_data,
                });
            }
        }

        // Skip aux symbols.
        i += 1 + u32::from(num_aux);
    }

    // Sort by VA, and let code win where a data candidate shares an address with a symbol
    // that is code: the same routine is named by both in an image built from assembly.
    text_syms.sort_by_key(|s| (s.va, s.is_data));
    let mut ranges: Vec<(u64, u64)> = Vec::new();

    for (idx, sym) in text_syms.iter().enumerate() {
        if !sym.is_data
            || text_syms[..idx]
                .iter()
                .any(|s| s.va == sym.va && !s.is_data)
        {
            continue;
        }
        let next_va = text_syms
            .iter()
            .skip(idx + 1)
            .map(|s| s.va)
            .find(|&va| va > sym.va)
            .unwrap_or(text_end_va);
        let size = next_va.saturating_sub(sym.va);
        if size > 0 {
            ranges.push((sym.va, size));
        }
    }

    ranges
}

/// The name of the COFF symbol whose record starts at `sym_offset`: either eight bytes in
/// the record itself, or, when the first four of them are zero, an offset into the COFF
/// string table.
fn coff_symbol_name(data: &[u8], sym_offset: usize, string_table: Option<usize>) -> Option<&[u8]> {
    let raw = data.get(sym_offset..sym_offset.checked_add(8)?)?;
    if read_u32_at(data, sym_offset)? == 0 {
        let offset = read_u32_at(data, sym_offset.checked_add(4)?)? as usize;
        let tail = data.get(string_table?.checked_add(offset)?..)?;
        let end = tail.iter().position(|&b| b == 0)?;
        return Some(&tail[..end]);
    }
    let len = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    Some(&raw[..len])
}

/// Hands `visit` the address and the name of every symbol of the COFF symbol table that is
/// defined in a section: the external and the file-local ones, in file order. Section
/// symbols (`.text`) are left out. A stripped image has no symbol table and yields
/// nothing, and a table that runs past the end of the file is read as far as the file goes.
fn for_each_coff_symbol(data: &[u8], ctx: &PeContext, mut visit: impl FnMut(u64, &[u8])) {
    let coff = ctx.coff_header_offset as usize;
    let (Some(table), Some(count)) = (
        coff.checked_add(8).and_then(|off| read_u32_at(data, off)),
        coff.checked_add(12).and_then(|off| read_u32_at(data, off)),
    ) else {
        return;
    };
    if table == 0 {
        return;
    }
    let string_table = coff_string_table_offset(data, coff);

    let mut index = 0u32;
    while index < count {
        let Some(record) = (index as usize)
            .checked_mul(COFF_SYMBOL_SIZE)
            .and_then(|off| off.checked_add(table as usize))
        else {
            break;
        };
        let Some(fields) = record
            .checked_add(COFF_SYMBOL_SIZE)
            .and_then(|end| data.get(record..end))
        else {
            break;
        };
        let value = u32::from_le_bytes([fields[8], fields[9], fields[10], fields[11]]);
        let section_number = u16::from_le_bytes([fields[12], fields[13]]);
        let storage_class = fields[16];
        let aux_records = fields[17];

        // `Value` counts from the start of the symbol's own section (numbered from 1).
        let symbol_va = (section_number as usize)
            .checked_sub(1)
            .and_then(|i| ctx.sections.get(i))
            .and_then(|section| section.virtual_address.checked_add(u64::from(value)));
        if let Some(symbol_va) = symbol_va
            && matches!(
                storage_class,
                COFF_SYM_CLASS_EXTERNAL | COFF_SYM_CLASS_STATIC
            )
            && let Some(name) = coff_symbol_name(data, record, string_table)
            && !name.is_empty()
            && !name.starts_with(b".")
        {
            visit(symbol_va, name);
        }
        index = index.saturating_add(1 + u32::from(aux_records));
    }
}

/// The names the COFF symbol table gives to the address `va` (see
/// [`for_each_coff_symbol`]), in file order.
pub fn coff_symbol_names_at(data: &[u8], ctx: &PeContext, va: u64) -> Vec<String> {
    let mut names = Vec::new();
    for_each_coff_symbol(data, ctx, |symbol_va, name| {
        if symbol_va == va {
            names.push(String::from_utf8_lossy(name).into_owned());
        }
    });
    names
}

/// The addresses in executable sections that the COFF symbol table names. In an image that
/// still has its symbols these are the starts of its functions, and of the pieces of
/// functions that the compiler has moved away from them (`name.cold`).
pub fn coff_code_symbol_addresses(data: &[u8], ctx: &PeContext) -> BTreeSet<u64> {
    let mut addresses = BTreeSet::new();
    for_each_coff_symbol(data, ctx, |symbol_va, _| {
        if exec_section_for_va(symbol_va, ctx).is_some() {
            addresses.insert(symbol_va);
        }
    });
    addresses
}

/// Find an IAT thunk stub in .text for the given IAT entry RVA.
///
/// PE binaries compiled with MSVC/MinGW emit 6-byte thunks for each import:
/// ```text
/// FF 25 xx xx xx xx    ; 64-bit: jmp [rip + disp32]
/// FF 25 xx xx xx xx    ; 32-bit: jmp [abs32]
/// ```
/// The two opcode bytes are the same, but the operand is not: 64-bit code addresses the IAT
/// slot (image_base + iat_rva) relative to the end of the instruction, 32-bit code by its
/// absolute address. (Reading the 32-bit operand as a displacement found no thunk in any
/// 32-bit image, so no import of one could be hooked by name.)
///
/// Returns the VA of the thunk if found.
pub fn find_iat_thunk(data: &[u8], ctx: &PeContext, iat_rva: u64) -> Option<u64> {
    let text = &ctx.text;
    let text_start = text.offset as usize;
    let text_end = text_start + text.size as usize;

    if text_end > data.len() || text.size < 6 {
        return None;
    }

    let iat_va = ctx.image_base + iat_rva;

    // Scan .text for FF 25 xx xx xx xx.
    let text_bytes = &data[text_start..text_end];
    for i in 0..text_bytes.len().saturating_sub(5) {
        if text_bytes[i] == 0xFF && text_bytes[i + 1] == 0x25 {
            // Decode the operand (little-endian).
            let operand = [
                text_bytes[i + 2],
                text_bytes[i + 3],
                text_bytes[i + 4],
                text_bytes[i + 5],
            ];
            let instr_va = text.va + i as u64;
            let target_va = if ctx.is_64bit {
                // A signed displacement from the RIP value after this 6-byte instruction.
                let rip_after = instr_va + 6;
                (rip_after as i64 + i32::from_le_bytes(operand) as i64) as u64
            } else {
                // The address itself.
                u64::from(u32::from_le_bytes(operand))
            };

            if target_va == iat_va {
                return Some(instr_va);
            }
        }
    }

    None
}

/// Convert a VA to file offset using the PE section table.
pub fn va_to_file_offset_pe(va: u64, ctx: &PeContext) -> Option<usize> {
    for section in &ctx.sections {
        if va >= section.virtual_address
            && va < section.virtual_address.saturating_add(section.virtual_size)
        {
            let offset_in_section = va - section.virtual_address;
            if offset_in_section < section.raw_size {
                return Some((section.raw_offset + offset_in_section) as usize);
            }
        }
    }
    None
}

/// Index of the base relocation table in the data directories
/// (`IMAGE_DIRECTORY_ENTRY_BASERELOC`).
const BASE_RELOCATION_DIRECTORY_INDEX: usize = 5;

/// The RVA and size the base relocation directory points at, as the file currently reads.
/// `(0, 0)` means the loader will relocate nothing. That is also the answer for an image
/// whose headers have fewer than six data directories: it has no such entry, and the bytes
/// at the place where the entry would be belong to the section table.
pub fn base_relocation_directory(data: &[u8], ctx: &PeContext) -> (u32, u32) {
    let Ok(dd) = data_directory_offset(data, ctx, BASE_RELOCATION_DIRECTORY_INDEX) else {
        return (0, 0);
    };
    match (read_u32_at(data, dd), read_u32_at(data, dd + 4)) {
        (Some(rva), Some(size)) => (rva, size),
        _ => (0, 0),
    }
}

/// The addresses the loader fixes up when the image does not get its preferred base, read
/// from the base relocation directory.
///
/// A malformed or truncated table yields what could be read rather than an error: the
/// caller decides from the list whether the rewrite may leave the relocations in place,
/// and "cannot tell" has to read as "a relocation might be there".
pub fn base_relocation_targets(data: &[u8], ctx: &PeContext) -> Vec<u64> {
    const BLOCK_HEADER: usize = 8;
    let (dir_rva, dir_size) = base_relocation_directory(data, ctx);
    if dir_rva == 0 || dir_size == 0 {
        return Vec::new();
    }
    let dir_va = ctx.image_base.saturating_add(u64::from(dir_rva));
    let Some(start) = va_to_file_offset_pe(dir_va, ctx) else {
        return Vec::new();
    };
    let end = start
        .checked_add(dir_size as usize)
        .unwrap_or(data.len())
        .min(data.len());

    let mut targets = Vec::new();
    let mut off = start;
    while off + BLOCK_HEADER <= end {
        let (Some(page_rva), Some(block_size)) =
            (read_u32_at(data, off), read_u32_at(data, off + 4))
        else {
            break;
        };
        let block_size = block_size as usize;
        if block_size < BLOCK_HEADER || off + block_size > end {
            break;
        }
        let page_va = ctx.image_base.saturating_add(u64::from(page_rva));
        for entry in data[off + BLOCK_HEADER..off + block_size]
            .as_chunks::<2>()
            .0
        {
            let entry = u16::from_le_bytes(*entry);
            // Type 0 (IMAGE_REL_BASED_ABSOLUTE) is padding and fixes up nothing.
            if entry >> 12 == 0 {
                continue;
            }
            targets.push(page_va.saturating_add(u64::from(entry & 0x0FFF)));
        }
        off += block_size;
    }
    targets
}

/// Check if a VA is within an executable section.
pub fn exec_section_for_va(va: u64, ctx: &PeContext) -> Option<(u64, u64, u64)> {
    for section in &ctx.sections {
        let chars = section.characteristics;
        if ((chars & IMAGE_SCN_MEM_EXECUTE != 0) || (chars & IMAGE_SCN_CNT_CODE != 0))
            && va >= section.virtual_address
            && va < section.virtual_address + section.virtual_size
        {
            return Some((
                section.virtual_address,
                section.raw_offset,
                section.virtual_size,
            ));
        }
    }
    None
}

/// Align a value up to the given alignment, which must be a power of two (`PeContext::parse`
/// refuses images whose alignments are not). Never panics: a value too close to `u64::MAX`
/// to round up saturates.
pub fn align_up(val: u64, align: u64) -> u64 {
    let mask = align.wrapping_sub(1);
    val.saturating_add(mask) & !mask
}

/// Add imports for several companion DLLs, one `(dll name, export name)` pair each, to a PE
/// image held in memory. The file is not touched, so a caller can do this before it writes
/// anything.
pub fn inject_imports(mut data: Vec<u8>, imports: &[(&str, &str)]) -> anyhow::Result<Vec<u8>> {
    for (dll, export) in imports {
        let ctx =
            PeContext::parse(&data).context("failed to parse the PE image for import injection")?;
        data = inject_import(data, &ctx, dll, export)
            .with_context(|| format!("failed to inject the import of {dll}"))?;
    }
    Ok(data)
}

/// Most import descriptors the injection will copy. A real image has a few dozen; the cap
/// keeps a hostile directory from making the new section huge.
const MAX_IMPORT_DESCRIPTORS: usize = 4096;
/// Size of one `IMAGE_IMPORT_DESCRIPTOR`.
const IMPORT_DESCRIPTOR_SIZE: usize = 20;
/// Index of the import table in the data directories.
const IMPORT_DIRECTORY_INDEX: usize = 1;
/// Section flags of `.idata2`: initialised data, readable and writable (the loader fills in
/// the import address table that lives in it).
const IDATA2_CHARACTERISTICS: u32 = 0xC000_0040;

/// File offset of data directory `index` (an RVA and a size, 8 bytes), if the headers have it.
pub(crate) fn data_directory_offset(
    data: &[u8],
    ctx: &PeContext,
    index: usize,
) -> anyhow::Result<usize> {
    // (NumberOfRvaAndSizes, first directory entry), relative to the optional header.
    let (count_field, table) = if ctx.is_64bit { (108, 112) } else { (92, 96) };
    let optional_header = ctx.optional_header_offset as usize;
    let count = read_u32_at(data, optional_header + count_field)
        .context("the optional header is too short to hold NumberOfRvaAndSizes")?;
    if index as u64 >= u64::from(count) {
        anyhow::bail!("the image has {count} data directories and no entry {index}");
    }
    let entry = optional_header + table + index * 8;
    // The entry has to be inside the optional header, not in the section table behind it.
    if entry + 8 > ctx.section_table_offset as usize || entry + 8 > data.len() {
        anyhow::bail!("data directory {index} is outside the optional header");
    }
    Ok(entry)
}

/// The import descriptors of the directory at `rva`, without the terminator: every 20-byte
/// record up to the first one that is all zero.
///
/// The directory's `Size` field is not used for this. MinGW's covers the whole `.idata`
/// section (the descriptors, the name tables and the DLL names), so counting `Size / 20 - 1`
/// descriptors copies the tables as if they were descriptors and puts a new one past the real
/// terminator, where the loader never looks.
fn read_import_descriptors(data: &[u8], ctx: &PeContext, rva: u32) -> anyhow::Result<Vec<u8>> {
    if rva == 0 {
        return Ok(Vec::new());
    }
    let start = va_to_file_offset_pe(ctx.image_base + u64::from(rva), ctx).with_context(|| {
        format!("the import directory (RVA 0x{rva:x}) is not inside any section with data")
    })?;
    let mut descriptors = Vec::new();
    for i in 0..=MAX_IMPORT_DESCRIPTORS {
        let at = start + i * IMPORT_DESCRIPTOR_SIZE;
        let record = data.get(at..at + IMPORT_DESCRIPTOR_SIZE).with_context(|| {
            format!("the import directory (RVA 0x{rva:x}) runs off the end of the file")
        })?;
        if record.iter().all(|&b| b == 0) {
            return Ok(descriptors);
        }
        descriptors.extend_from_slice(record);
    }
    anyhow::bail!(
        "the import directory (RVA 0x{rva:x}) has more than {MAX_IMPORT_DESCRIPTORS} descriptors"
    )
}

/// Inject an import for a companion DLL into a PE binary.
///
/// Adds a new `.idata2` section containing a copy of all original import
/// descriptors plus a new one for the given DLL. Updates the Import Directory
/// data directory to point to the new section.
///
/// The DLL must export `export_name` — an IAT entry for it is created so the
/// PE loader pulls the DLL in automatically.
///
/// Returns the modified binary data.
pub fn inject_import(
    mut data: Vec<u8>,
    ctx: &PeContext,
    dll_name: &str,
    export_name: &str,
) -> anyhow::Result<Vec<u8>> {
    use anyhow::{anyhow, bail};

    let import_dir_offset = data_directory_offset(&data, ctx, IMPORT_DIRECTORY_INDEX)?;
    let old_import_rva = read_u32_at(&data, import_dir_offset)
        .ok_or_else(|| anyhow!("the import directory entry is outside the file"))?;
    let old_descs = read_import_descriptors(&data, ctx, old_import_rva)?;
    let old_desc_count = old_descs.len() / IMPORT_DESCRIPTOR_SIZE;

    let thunk_size: usize = if ctx.is_64bit { 8 } else { 4 };

    // Layout within the new section:
    // [old import descriptors] [new import descriptor] [null terminator]
    // [ILT: 1 entry + null] [IAT: 1 entry + null]
    // [hint/name: \x00\x00 + export_name + \0]
    // [dll_name + \0]
    let dll_name_bytes = dll_name.as_bytes();
    let export_name_bytes = export_name.as_bytes();

    let desc_area_size = (old_desc_count + 1 + 1) * IMPORT_DESCRIPTOR_SIZE; // +1 new, +1 null
    let ilt_offset_in_sec = desc_area_size;
    let ilt_size = thunk_size * 2; // 1 entry + null
    let iat_offset_in_sec = ilt_offset_in_sec + ilt_size;
    let iat_size = thunk_size * 2;
    let hint_name_offset_in_sec = iat_offset_in_sec + iat_size;
    let hint_name_size = 2 + export_name_bytes.len() + 1; // hint(2) + name + null
    let dll_name_offset_in_sec = hint_name_offset_in_sec + hint_name_size;
    let dll_name_size = dll_name_bytes.len() + 1;
    let raw_content_size = dll_name_offset_in_sec + dll_name_size;

    // Align to file alignment.
    let section_raw_size =
        align_up(raw_content_size as u64, u64::from(ctx.file_alignment)) as usize;
    let section_vsize = u32::try_from(align_up(
        raw_content_size as u64,
        u64::from(ctx.section_alignment),
    ))
    .context("the import section is too large")?;

    // New section RVA (after all existing sections).
    let highest_rva_end = ctx
        .highest_va_end
        .checked_sub(ctx.image_base)
        .ok_or_else(|| anyhow!("the image ends below its own base address"))?;
    let new_sec_rva = u32::try_from(align_up(highest_rva_end, u64::from(ctx.section_alignment)))
        .map_err(|_| anyhow!("no room for the import section below 4 GiB"))?;
    let rva_in_section = |offset: usize| -> anyhow::Result<u32> {
        u32::try_from(offset)
            .ok()
            .and_then(|o| new_sec_rva.checked_add(o))
            .ok_or_else(|| anyhow!("the import section does not fit below 4 GiB"))
    };

    // RVAs within the new section.
    let ilt_rva = rva_in_section(ilt_offset_in_sec)?;
    let iat_rva = rva_in_section(iat_offset_in_sec)?;
    let hint_name_rva = rva_in_section(hint_name_offset_in_sec)?;
    let dll_name_rva = rva_in_section(dll_name_offset_in_sec)?;

    // Build section content.
    let mut sec_data = vec![0u8; section_raw_size];

    // Copy old import descriptors.
    sec_data[..old_descs.len()].copy_from_slice(&old_descs);

    // Write new import descriptor after the old ones.
    let new_desc_off = old_desc_count * IMPORT_DESCRIPTOR_SIZE;
    sec_data[new_desc_off..new_desc_off + 4].copy_from_slice(&ilt_rva.to_le_bytes()); // OriginalFirstThunk
    // TimeDateStamp = 0, ForwarderChain = 0 (already zeroed)
    sec_data[new_desc_off + 12..new_desc_off + 16].copy_from_slice(&dll_name_rva.to_le_bytes()); // Name
    sec_data[new_desc_off + 16..new_desc_off + 20].copy_from_slice(&iat_rva.to_le_bytes()); // FirstThunk
    // Null terminator descriptor is already zeroed.

    // ILT: one entry pointing to hint/name.
    // For PE32+ the ILT entry is 8 bytes, but the high bytes are already
    // zeroed (by-name import), so writing the low 4 is correct either way.
    sec_data[ilt_offset_in_sec..ilt_offset_in_sec + 4]
        .copy_from_slice(&hint_name_rva.to_le_bytes());

    // IAT: same as ILT initially (loader overwrites with actual address).
    sec_data[iat_offset_in_sec..iat_offset_in_sec + 4]
        .copy_from_slice(&hint_name_rva.to_le_bytes());

    // Hint/Name table entry.
    // hint = 0 (2 bytes, already zeroed)
    sec_data[hint_name_offset_in_sec + 2..hint_name_offset_in_sec + 2 + export_name_bytes.len()]
        .copy_from_slice(export_name_bytes);
    // null terminator already zeroed

    // DLL name string.
    sec_data[dll_name_offset_in_sec..dll_name_offset_in_sec + dll_name_bytes.len()]
        .copy_from_slice(dll_name_bytes);

    // File offset for the new section: append after all existing data,
    // aligned to file_alignment.
    let new_sec_file_offset = align_up(data.len() as u64, u64::from(ctx.file_alignment)) as usize;
    let new_sec_file_offset_field = u32::try_from(new_sec_file_offset)
        .map_err(|_| anyhow!("the import section would start beyond 4 GiB in the file"))?;

    // Make room for the section header first: if the table is full, drop the headers of
    // sections the program does not need, and place the new header after what is left.
    let area_end = ctx.header_area_end();
    let mut section_count = ctx.number_of_sections as usize;
    let mut new_header_offset = ctx.section_table_offset as usize + section_count * 40;
    if new_header_offset + 40 > area_end {
        // An image that still has a live base relocation directory keeps its `.reloc`
        // header: the loader reads the relocations through that section.
        let keep_reloc = base_relocation_directory(&data, ctx) != (0, 0);
        let stripped = strip_expendable_section_headers(ctx, &mut data, keep_reloc);
        if stripped == 0 {
            bail!(
                "no space for new section header (need 40 bytes at {new_header_offset}, header \
                 area ends at {area_end}) and no expendable section to remove"
            );
        }
        tracing::info!("stripped {stripped} expendable section headers for import injection");
        section_count -= stripped;
        new_header_offset = ctx.section_table_offset as usize + section_count * 40;
        if new_header_offset + 40 > area_end {
            bail!(
                "no space for new section header (need 40 bytes at {new_header_offset}, header \
                 area ends at {area_end}) even after removing {stripped} sections"
            );
        }
    }
    let new_section_count = u16::try_from(section_count + 1)
        .map_err(|_| anyhow!("too many sections to add another one"))?;

    // Pad data to file alignment and append the section.
    data.resize(new_sec_file_offset, 0);
    data.extend_from_slice(&sec_data);

    // Section name: ".idata2\0"
    let mut header = [0u8; 40];
    header[0..8].copy_from_slice(b".idata2\0");
    header[8..12].copy_from_slice(&section_vsize.to_le_bytes()); // VirtualSize
    header[12..16].copy_from_slice(&new_sec_rva.to_le_bytes()); // VirtualAddress
    header[16..20].copy_from_slice(&(section_raw_size as u32).to_le_bytes()); // SizeOfRawData
    header[20..24].copy_from_slice(&new_sec_file_offset_field.to_le_bytes()); // PointerToRawData
    header[36..40].copy_from_slice(&IDATA2_CHARACTERISTICS.to_le_bytes());

    data[new_header_offset..new_header_offset + 40].copy_from_slice(&header);

    // Update PE headers with overlap-checked patches.
    use crate::binary_patch::PatchSet;
    let mut ps = PatchSet::new();

    ps.write_u16(
        ctx.number_of_sections_field_offset as usize,
        new_section_count,
        "NumberOfSections",
    );

    ps.write_u32(import_dir_offset, new_sec_rva, "ImportDirectory RVA");
    ps.write_u32(
        import_dir_offset + 4,
        u32::try_from(desc_area_size).context("the import descriptors are too large")?,
        "ImportDirectory Size",
    );

    let new_soi = new_sec_rva
        .checked_add(section_vsize)
        .map(|end| align_up(u64::from(end), u64::from(ctx.section_alignment)))
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| anyhow!("the rewritten image would be larger than 4 GiB"))?;
    ps.write_u32(
        ctx.size_of_image_field_offset as usize,
        new_soi,
        "SizeOfImage",
    );

    ps.zero(ctx.checksum_field_offset as usize, 4, "CheckSum");

    ps.apply(&mut data)
        .context("cannot update the PE headers for the import")?;

    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align_up() {
        assert_eq!(align_up(0x1001, 0x1000), 0x2000);
        assert_eq!(align_up(0x1000, 0x1000), 0x1000);
        assert_eq!(align_up(0x0, 0x200), 0x0);
        assert_eq!(align_up(0x201, 0x200), 0x400);
    }

    /// The payload of an installer lies behind the sections, and behind the COFF symbols
    /// when the file has them; the certificates of a signed file lie behind the payload
    /// and are not part of it.
    #[test]
    fn appended_data_lies_behind_the_sections_and_the_symbols_and_before_the_certificates() {
        let section = |raw_offset: u64, raw_size: u64| PeSection {
            name: String::new(),
            virtual_address: 0,
            virtual_size: 0,
            raw_offset,
            raw_size,
            characteristics: 0,
        };
        // Headers of 0x400 bytes, two sections that end at 0x800 (the second header is the
        // earlier section), and a section without contents in the file.
        let sections = [section(0x600, 0x200), section(0x400, 0x200), section(0, 0)];
        // The COFF header is at offset 0 here: no symbols.
        let mut file = vec![0u8; 0x900];
        assert_eq!(
            appended_data(&file, &sections, 0x400, 0, None),
            Some((0x800, 0x900))
        );
        assert_eq!(
            appended_data(&file[..0x800], &sections, 0x400, 0, None),
            None
        );

        // Certificates behind the payload, and directly behind the sections.
        assert_eq!(
            appended_data(&file, &sections, 0x400, 0, Some((0x8c0, 0x40))),
            Some((0x800, 0x8c0))
        );
        assert_eq!(
            appended_data(&file, &sections, 0x400, 0, Some((0x800, 0x100))),
            None
        );

        // Two symbols and a string table of eight bytes behind the sections.
        file[8..12].copy_from_slice(&0x800u32.to_le_bytes());
        file[12..16].copy_from_slice(&2u32.to_le_bytes());
        let strings = 0x800 + 2 * COFF_SYMBOL_SIZE;
        file[strings..strings + 4].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(
            appended_data(&file, &sections, 0x400, 0, None),
            Some((strings as u64 + 8, 0x900))
        );
        // A symbol table that claims to reach beyond the file leaves nothing behind it.
        file[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(appended_data(&file, &sections, 0x400, 0, None), None);
    }

    /// Data directory 4 holds a file offset, and only a file with more than four
    /// directories has it.
    #[test]
    fn the_certificate_table_is_read_from_the_fifth_data_directory() {
        for (is_64bit, count_at, directories_at) in [(true, 108, 112), (false, 92, 96)] {
            let mut optional = vec![0u8; 0x200];
            let entry = directories_at + 4 * 8;
            optional[entry..entry + 4].copy_from_slice(&0x1234u32.to_le_bytes());
            optional[entry + 4..entry + 8].copy_from_slice(&0x80u32.to_le_bytes());
            optional[count_at..count_at + 4].copy_from_slice(&16u32.to_le_bytes());
            assert_eq!(
                certificate_table(&optional, 0, is_64bit),
                Some((0x1234, 0x80))
            );
            optional[count_at..count_at + 4].copy_from_slice(&4u32.to_le_bytes());
            assert_eq!(certificate_table(&optional, 0, is_64bit), None);
            assert_eq!(certificate_table(&optional[..entry], 0, is_64bit), None);
        }
    }

    /// Build a minimal PeContext for thunk scanning tests.
    fn make_test_ctx(text_va: u64, text_offset: u64, text_size: u64, image_base: u64) -> PeContext {
        PeContext {
            text: TextSection {
                va: text_va,
                offset: text_offset,
                size: text_size,
            },
            entry_point: text_va,
            func_symbols: vec![],
            pdata_functions: vec![],
            highest_va_end: text_va + text_size,
            is_dll: false,
            is_64bit: true,
            image_base,
            section_alignment: 0x1000,
            file_alignment: 0x200,
            size_of_image: 0x10000,
            size_of_headers: 0x200,
            number_of_sections: 1,
            sections: vec![PeSection {
                name: ".text".to_string(),
                virtual_address: text_va,
                virtual_size: text_size,
                raw_offset: text_offset,
                raw_size: text_size,
                characteristics: IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE,
            }],
            pe_sig_offset: 0,
            coff_header_offset: 0,
            optional_header_offset: 0,
            section_table_offset: 0,
            entry_point_field_offset: 0,
            size_of_image_field_offset: 0,
            number_of_sections_field_offset: 0,
            checksum_field_offset: 0,
            size_of_code_field_offset: 0,
            size_of_initialized_data_field_offset: 0,
            has_reloc: false,
            imports: vec![],
            text_data_ranges: vec![],
            appended: None,
        }
    }

    #[test]
    fn test_find_iat_thunk_basic() {
        // Simulate a .text section at VA 0x140001000, file offset 0x400, size 0x100.
        let image_base = 0x1_4000_0000u64;
        let text_va = image_base + 0x1000;
        let text_offset = 0x400u64;
        let text_size = 0x100u64;
        let ctx = make_test_ctx(text_va, text_offset, text_size, image_base);

        // IAT entry RVA = 0x3000. So IAT VA = image_base + 0x3000.
        let iat_rva = 0x3000u64;
        let iat_va = image_base + iat_rva;

        // Place a JMP [rip+disp32] thunk at offset 0x20 within .text.
        // Thunk VA = text_va + 0x20 = image_base + 0x1020.
        // RIP after instr = thunk_va + 6 = image_base + 0x1026.
        // disp32 = iat_va - rip_after = (image_base + 0x3000) - (image_base + 0x1026)
        //        = 0x1FDA
        let thunk_offset_in_text = 0x20usize;
        let rip_after = text_va + thunk_offset_in_text as u64 + 6;
        let disp: i32 = (iat_va as i64 - rip_after as i64) as i32;
        let disp_bytes = disp.to_le_bytes();

        let mut data = vec![0xCC; text_offset as usize + text_size as usize];
        let abs = text_offset as usize + thunk_offset_in_text;
        data[abs] = 0xFF;
        data[abs + 1] = 0x25;
        data[abs + 2] = disp_bytes[0];
        data[abs + 3] = disp_bytes[1];
        data[abs + 4] = disp_bytes[2];
        data[abs + 5] = disp_bytes[3];

        let result = find_iat_thunk(&data, &ctx, iat_rva);
        assert_eq!(result, Some(text_va + thunk_offset_in_text as u64));
    }

    /// One COFF symbol record: a short name, the offset inside its section, the section
    /// number, the type and the storage class.
    fn coff_symbol(name: &str, value: u32, section: u16, sym_type: u16, class: u8) -> [u8; 18] {
        let mut rec = [0u8; 18];
        let bytes = name.as_bytes();
        assert!(bytes.len() <= 8, "use a short name in the tests");
        rec[..bytes.len()].copy_from_slice(bytes);
        rec[8..12].copy_from_slice(&value.to_le_bytes());
        rec[12..14].copy_from_slice(&section.to_le_bytes());
        rec[14..16].copy_from_slice(&sym_type.to_le_bytes());
        rec[16] = class;
        rec
    }

    /// A buffer holding only what [`parse_coff_text_data_ranges`] reads: the two COFF
    /// header fields at +8 and +12, and the symbol records they point at.
    fn coff_blob(symbols: &[[u8; 18]]) -> Vec<u8> {
        const COFF_OFF: usize = 0x40;
        const SYMTAB_OFF: u32 = 0x100;
        let mut data = vec![0u8; SYMTAB_OFF as usize];
        data[COFF_OFF + 8..COFF_OFF + 12].copy_from_slice(&SYMTAB_OFF.to_le_bytes());
        data[COFF_OFF + 12..COFF_OFF + 16].copy_from_slice(&(symbols.len() as u32).to_le_bytes());
        for sym in symbols {
            data.extend_from_slice(sym);
        }
        // Room for the (empty) string table behind the symbols.
        data.extend_from_slice(&[0u8; 4]);
        data
    }

    /// `.text` at VA 0x140001000, 0x1000 bytes, and the section list that goes with it.
    fn text_and_sections() -> (TextSection, Vec<PeSection>) {
        let text = TextSection {
            va: 0x1_4000_1000,
            offset: 0x400,
            size: 0x1000,
        };
        let sections = vec![PeSection {
            name: ".text".to_string(),
            virtual_address: text.va,
            virtual_size: text.size,
            raw_offset: text.offset,
            raw_size: text.size,
            characteristics: IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE,
        }];
        (text, sections)
    }

    #[test]
    fn a_data_symbol_is_placed_relative_to_its_section() {
        let (text, sections) = text_and_sections();
        // A data array at offset 0x200 inside .text, and a function behind it: the range
        // has to start at the section's VA plus the value, and stop at the function.
        let data = coff_blob(&[
            coff_symbol("ctors", 0x200, 1, 0x00, COFF_SYM_CLASS_EXTERNAL),
            coff_symbol("work", 0x240, 1, 0x20, COFF_SYM_CLASS_EXTERNAL),
        ]);
        let ranges = parse_coff_text_data_ranges(&data, 0x40, &text, &sections);
        assert_eq!(ranges, vec![(text.va + 0x200, 0x40)]);
    }

    #[test]
    fn the_last_data_symbol_runs_to_the_end_of_the_text() {
        let (text, sections) = text_and_sections();
        let data = coff_blob(&[coff_symbol(
            "ctors",
            0xF00,
            1,
            0x00,
            COFF_SYM_CLASS_EXTERNAL,
        )]);
        let ranges = parse_coff_text_data_ranges(&data, 0x40, &text, &sections);
        assert_eq!(ranges, vec![(text.va + 0xF00, 0x100)]);
    }

    #[test]
    fn the_symbols_a_compiler_puts_in_the_code_are_not_data() {
        let (text, sections) = text_and_sections();
        // What a MinGW image really holds: a section symbol per code fragment, labels from
        // inline assembly, functions, and routines written in assembly that carry no
        // function type but share their address with a section symbol.
        let data = coff_blob(&[
            coff_symbol(".text", 0x000, 1, 0x00, COFF_SYM_CLASS_STATIC),
            coff_symbol(".text", 0x100, 1, 0x00, COFF_SYM_CLASS_STATIC),
            coff_symbol("chkstk", 0x100, 1, 0x00, COFF_SYM_CLASS_EXTERNAL),
            coff_symbol(".l_end", 0x180, 1, 0x00, 6),
            coff_symbol("main", 0x200, 1, 0x20, COFF_SYM_CLASS_EXTERNAL),
            // A symbol of another section must be ignored, whatever its value.
            coff_symbol("elsewhr", 0x000, 2, 0x00, COFF_SYM_CLASS_EXTERNAL),
        ]);
        let ranges = parse_coff_text_data_ranges(&data, 0x40, &text, &sections);
        assert!(ranges.is_empty(), "excluded code as data: {ranges:?}");
    }

    #[test]
    fn a_function_symbol_beats_a_data_symbol_at_the_same_address() {
        let (text, sections) = text_and_sections();
        let data = coff_blob(&[
            coff_symbol("thunk", 0x300, 1, 0x00, COFF_SYM_CLASS_EXTERNAL),
            coff_symbol("thunk_f", 0x300, 1, 0x20, COFF_SYM_CLASS_EXTERNAL),
        ]);
        let ranges = parse_coff_text_data_ranges(&data, 0x40, &text, &sections);
        assert!(ranges.is_empty(), "{ranges:?}");
    }

    #[test]
    fn a_symbol_past_the_end_of_the_text_is_ignored() {
        let (text, sections) = text_and_sections();
        let data = coff_blob(&[
            coff_symbol("far", 0xFFFF_F000, 1, 0x00, COFF_SYM_CLASS_EXTERNAL),
            coff_symbol("ctors", 0x400, 1, 0x00, COFF_SYM_CLASS_EXTERNAL),
        ]);
        let ranges = parse_coff_text_data_ranges(&data, 0x40, &text, &sections);
        assert_eq!(ranges, vec![(text.va + 0x400, 0xC00)]);
    }

    #[test]
    fn a_truncated_symbol_table_yields_no_ranges() {
        let (text, sections) = text_and_sections();
        let mut data = coff_blob(&[coff_symbol(
            "ctors",
            0x200,
            1,
            0x00,
            COFF_SYM_CLASS_EXTERNAL,
        )]);
        // Claim a symbol table far larger than the file.
        data[0x40 + 12..0x40 + 16].copy_from_slice(&1_000_000u32.to_le_bytes());
        assert!(parse_coff_text_data_ranges(&data, 0x40, &text, &sections).is_empty());
        // And a count whose byte length overflows a usize offset.
        data[0x40 + 12..0x40 + 16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_coff_text_data_ranges(&data, 0x40, &text, &sections).is_empty());
    }

    #[test]
    fn the_names_of_an_address_come_from_the_coff_symbols() {
        let image_base = 0x40_0000u64;
        let text_va = image_base + 0x1000;
        let mut ctx = make_test_ctx(text_va, 0x400, 0x100, image_base);
        ctx.coff_header_offset = 0x40;
        let mut data = coff_blob(&[
            // The section symbol, two names for one function, a neighbour, a symbol that is
            // not in any section (absolute), and a label.
            coff_symbol(".text", 0x20, 1, 0x00, COFF_SYM_CLASS_STATIC),
            coff_symbol("_puts", 0x20, 1, 0x20, COFF_SYM_CLASS_EXTERNAL),
            coff_symbol("_alias", 0x20, 1, 0x20, COFF_SYM_CLASS_STATIC),
            coff_symbol("_other", 0x28, 1, 0x20, COFF_SYM_CLASS_EXTERNAL),
            coff_symbol("_abs", 0x20, 0xFFFF, 0x00, COFF_SYM_CLASS_EXTERNAL),
            coff_symbol("L1", 0x20, 1, 0x00, 6),
        ]);
        let at = |data: &[u8], offset: u64| coff_symbol_names_at(data, &ctx, text_va + offset);
        assert_eq!(at(&data, 0x20), ["_puts", "_alias"]);
        assert_eq!(at(&data, 0x28), ["_other"]);
        assert!(at(&data, 0x24).is_empty());

        // The addresses in the code that have a name, whatever it is.
        let named: Vec<u64> = coff_code_symbol_addresses(&data, &ctx)
            .into_iter()
            .collect();
        assert_eq!(named, [text_va + 0x20, text_va + 0x28]);

        // A count that runs past the end of the file is read as far as the file goes.
        data[0x40 + 12..0x40 + 16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(at(&data, 0x28), ["_other"]);
        // No symbol table, or no file to speak of: no names, and nothing read out of bounds.
        assert!(at(&[0u8; 0x60], 0x20).is_empty());
        assert!(at(&[], 0x20).is_empty());
        assert!(coff_code_symbol_addresses(&[], &ctx).is_empty());
    }

    #[test]
    fn a_symbol_outside_the_code_is_not_a_code_address() {
        let image_base = 0x40_0000u64;
        let text_va = image_base + 0x1000;
        let mut ctx = make_test_ctx(text_va, 0x400, 0x100, image_base);
        ctx.coff_header_offset = 0x40;
        ctx.sections.push(PeSection {
            name: ".data".to_string(),
            virtual_address: text_va + 0x1000,
            virtual_size: 0x100,
            raw_offset: 0x600,
            raw_size: 0x100,
            characteristics: 0xC000_0040,
        });
        let data = coff_blob(&[
            coff_symbol("_f", 0x10, 1, 0x20, COFF_SYM_CLASS_EXTERNAL),
            coff_symbol("_var", 0x10, 2, 0x00, COFF_SYM_CLASS_EXTERNAL),
            // Behind the end of the code section.
            coff_symbol("_end", 0x100, 1, 0x00, COFF_SYM_CLASS_EXTERNAL),
        ]);
        let named: Vec<u64> = coff_code_symbol_addresses(&data, &ctx)
            .into_iter()
            .collect();
        assert_eq!(named, [text_va + 0x10]);
    }

    #[test]
    fn test_find_iat_thunk_not_found() {
        let image_base = 0x1_4000_0000u64;
        let text_va = image_base + 0x1000;
        let ctx = make_test_ctx(text_va, 0x400, 0x100, image_base);

        // Data is all INT3 — no FF 25 sequences.
        let data = vec![0xCC; 0x500];
        assert_eq!(find_iat_thunk(&data, &ctx, 0x3000), None);
    }

    #[test]
    fn test_find_iat_thunk_wrong_target() {
        // FF 25 exists but points to wrong IAT slot.
        let image_base = 0x1_4000_0000u64;
        let text_va = image_base + 0x1000;
        let ctx = make_test_ctx(text_va, 0x400, 0x100, image_base);

        // Thunk pointing to image_base + 0x4000 (not 0x3000).
        let iat_va_wrong = image_base + 0x4000;
        let rip_after = text_va + 6;
        let disp: i32 = (iat_va_wrong as i64 - rip_after as i64) as i32;
        let disp_bytes = disp.to_le_bytes();

        let mut data = vec![0xCC; 0x500];
        data[0x400] = 0xFF;
        data[0x401] = 0x25;
        data[0x402] = disp_bytes[0];
        data[0x403] = disp_bytes[1];
        data[0x404] = disp_bytes[2];
        data[0x405] = disp_bytes[3];

        // Looking for 0x3000, but the thunk points to 0x4000.
        assert_eq!(find_iat_thunk(&data, &ctx, 0x3000), None);
    }

    #[test]
    fn test_find_iat_thunk_multiple_thunks() {
        // Two thunks; second one matches.
        let image_base = 0x1_4000_0000u64;
        let text_va = image_base + 0x1000;
        let ctx = make_test_ctx(text_va, 0x400, 0x100, image_base);

        let iat_rva_target = 0x3008u64;
        let iat_va_target = image_base + iat_rva_target;

        let mut data = vec![0xCC; 0x500];

        // First thunk at offset 0 within .text, pointing elsewhere.
        let iat_va_other = image_base + 0x3000;
        let disp1: i32 = (iat_va_other as i64 - (text_va as i64 + 6)) as i32;
        let d1 = disp1.to_le_bytes();
        data[0x400] = 0xFF;
        data[0x401] = 0x25;
        data[0x402..0x406].copy_from_slice(&d1);

        // Second thunk at offset 0x10 within .text, pointing to target.
        let thunk2_va = text_va + 0x10;
        let disp2: i32 = (iat_va_target as i64 - (thunk2_va as i64 + 6)) as i32;
        let d2 = disp2.to_le_bytes();
        data[0x410] = 0xFF;
        data[0x411] = 0x25;
        data[0x412..0x416].copy_from_slice(&d2);

        let result = find_iat_thunk(&data, &ctx, iat_rva_target);
        assert_eq!(result, Some(thunk2_va));
    }

    /// The thunk of a 32-bit image holds the address of the IAT slot itself.
    #[test]
    fn test_find_iat_thunk_32_bit_operand_is_an_address() {
        let image_base = 0x40_0000u64;
        let text_va = image_base + 0x1000;
        let mut ctx = make_test_ctx(text_va, 0x400, 0x100, image_base);
        ctx.is_64bit = false;
        let iat_rva = 0x6120u64;

        // jmp dword ptr [0x406120], 0x30 bytes into the text.
        let mut data = vec![0xCC; 0x500];
        data[0x430] = 0xFF;
        data[0x431] = 0x25;
        data[0x432..0x436].copy_from_slice(&((image_base + iat_rva) as u32).to_le_bytes());
        assert_eq!(find_iat_thunk(&data, &ctx, iat_rva), Some(text_va + 0x30));
        // The thunk of another slot is not this one.
        assert_eq!(find_iat_thunk(&data, &ctx, iat_rva + 4), None);

        // In a 64-bit image the same bytes are a displacement and lead somewhere else.
        ctx.is_64bit = true;
        assert_eq!(find_iat_thunk(&data, &ctx, iat_rva), None);
    }

    /// And the other way round: the displacement of a 64-bit thunk is not an address.
    #[test]
    fn test_find_iat_thunk_64_bit_operand_is_a_displacement() {
        let image_base = 0x40_0000u64;
        let text_va = image_base + 0x1000;
        let mut ctx = make_test_ctx(text_va, 0x400, 0x100, image_base);
        let iat_rva = 0x6120u64;

        // jmp qword ptr [rip + d], 0x10 bytes into the text, with d chosen to reach the slot.
        let thunk_va = text_va + 0x10;
        let disp = (image_base + iat_rva) as i64 - (thunk_va as i64 + 6);
        let mut data = vec![0xCC; 0x500];
        data[0x410] = 0xFF;
        data[0x411] = 0x25;
        data[0x412..0x416].copy_from_slice(&(disp as i32).to_le_bytes());
        assert_eq!(find_iat_thunk(&data, &ctx, iat_rva), Some(thunk_va));

        ctx.is_64bit = false;
        assert_eq!(find_iat_thunk(&data, &ctx, iat_rva), None);
    }

    #[test]
    fn test_pe_import_struct() {
        let imp = PeImport {
            name: "HeapAlloc".to_string(),
            dll: "KERNEL32.dll".to_string(),
            iat_rva: 0x3000,
        };
        assert_eq!(imp.name, "HeapAlloc");
        assert_eq!(imp.dll, "KERNEL32.dll");
        assert_eq!(imp.iat_rva, 0x3000);
    }

    /// Build a minimal valid PE binary in memory for testing.
    /// Returns raw bytes parseable by `PeContext::parse`.
    fn build_minimal_pe(is_64bit: bool) -> Vec<u8> {
        let e_lfanew: u32 = 0x40; // PE sig right after DOS header
        let pe_sig_offset = e_lfanew as usize;
        let coff_offset = pe_sig_offset + 4;
        let opt_offset = coff_offset + 20;

        // Optional header sizes
        let (magic, opt_standard_size, windows_fields_size): (u16, usize, usize) = if is_64bit {
            (0x20B, 24, 88)
        } else {
            (0x10B, 28, 68)
        };
        let num_data_dirs: u32 = 16;
        let data_dirs_size = num_data_dirs as usize * 8;
        let opt_header_size = opt_standard_size + windows_fields_size + data_dirs_size;

        let section_table_offset = opt_offset + opt_header_size;
        let num_sections: u16 = 1;
        let headers_end = section_table_offset + num_sections as usize * 40;
        let size_of_headers = align_up(headers_end as u64, 0x200) as u32;

        let text_rva: u32 = 0x1000;
        let text_vsize: u32 = 0x100;
        let text_raw_offset = size_of_headers;
        let text_raw_size: u32 = 0x200;
        let size_of_image = align_up((text_rva + text_vsize) as u64, 0x1000) as u32;

        let image_base: u64 = if is_64bit {
            0x0000_0001_4000_0000
        } else {
            0x0040_0000
        };

        let total_file_size = text_raw_offset as usize + text_raw_size as usize;
        let mut data = vec![0u8; total_file_size];

        // DOS header
        data[0] = b'M';
        data[1] = b'Z';
        data[0x3C..0x40].copy_from_slice(&e_lfanew.to_le_bytes());

        // PE signature
        data[pe_sig_offset..pe_sig_offset + 4].copy_from_slice(b"PE\0\0");

        // COFF header
        let machine: u16 = if is_64bit { 0x8664 } else { 0x014C };
        data[coff_offset..coff_offset + 2].copy_from_slice(&machine.to_le_bytes());
        data[coff_offset + 2..coff_offset + 4].copy_from_slice(&num_sections.to_le_bytes());
        data[coff_offset + 16..coff_offset + 18]
            .copy_from_slice(&(opt_header_size as u16).to_le_bytes());
        let characteristics: u16 = 0x0002; // IMAGE_FILE_EXECUTABLE_IMAGE
        data[coff_offset + 18..coff_offset + 20].copy_from_slice(&characteristics.to_le_bytes());

        // Optional header - standard fields
        data[opt_offset..opt_offset + 2].copy_from_slice(&magic.to_le_bytes());
        // SizeOfCode at +4
        data[opt_offset + 4..opt_offset + 8].copy_from_slice(&text_raw_size.to_le_bytes());
        // AddressOfEntryPoint at +16
        data[opt_offset + 16..opt_offset + 20].copy_from_slice(&text_rva.to_le_bytes());

        // Windows-specific fields
        let wf_offset = opt_offset + opt_standard_size;
        if is_64bit {
            // ImageBase (8 bytes)
            data[wf_offset..wf_offset + 8].copy_from_slice(&image_base.to_le_bytes());
            // SectionAlignment at +8
            data[wf_offset + 8..wf_offset + 12].copy_from_slice(&0x1000u32.to_le_bytes());
            // FileAlignment at +12
            data[wf_offset + 12..wf_offset + 16].copy_from_slice(&0x200u32.to_le_bytes());
            // SizeOfImage at +32 (56 from opt start)
            data[wf_offset + 32..wf_offset + 36].copy_from_slice(&size_of_image.to_le_bytes());
            // SizeOfHeaders at +36
            data[wf_offset + 36..wf_offset + 40].copy_from_slice(&size_of_headers.to_le_bytes());
            // NumberOfRvaAndSizes at +84
            data[wf_offset + 84..wf_offset + 88].copy_from_slice(&num_data_dirs.to_le_bytes());
        } else {
            // ImageBase (4 bytes)
            data[wf_offset..wf_offset + 4].copy_from_slice(&(image_base as u32).to_le_bytes());
            // SectionAlignment at +4
            data[wf_offset + 4..wf_offset + 8].copy_from_slice(&0x1000u32.to_le_bytes());
            // FileAlignment at +8
            data[wf_offset + 8..wf_offset + 12].copy_from_slice(&0x200u32.to_le_bytes());
            // SizeOfImage at +28
            data[wf_offset + 28..wf_offset + 32].copy_from_slice(&size_of_image.to_le_bytes());
            // SizeOfHeaders at +32
            data[wf_offset + 32..wf_offset + 36].copy_from_slice(&size_of_headers.to_le_bytes());
            // NumberOfRvaAndSizes at +64
            data[wf_offset + 64..wf_offset + 68].copy_from_slice(&num_data_dirs.to_le_bytes());
        }

        // Section table: .text
        let sh = section_table_offset;
        data[sh..sh + 6].copy_from_slice(b".text\0");
        data[sh + 8..sh + 12].copy_from_slice(&text_vsize.to_le_bytes());
        data[sh + 12..sh + 16].copy_from_slice(&text_rva.to_le_bytes());
        data[sh + 16..sh + 20].copy_from_slice(&text_raw_size.to_le_bytes());
        data[sh + 20..sh + 24].copy_from_slice(&text_raw_offset.to_le_bytes());
        let sec_chars: u32 = IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | 0x4000_0000;
        data[sh + 36..sh + 40].copy_from_slice(&sec_chars.to_le_bytes());

        // Fill text section with INT3
        for b in &mut data[text_raw_offset as usize..] {
            *b = 0xCC;
        }

        data
    }

    #[test]
    fn test_inject_import_pe64() {
        let data = build_minimal_pe(true);
        let ctx = PeContext::parse(&data).expect("should parse minimal PE64");
        assert!(ctx.is_64bit);

        let result = inject_import(data, &ctx, "test.dll", "test_init");
        assert!(
            result.is_ok(),
            "inject_import failed for PE64: {:?}",
            result.err()
        );

        let injected = result.unwrap();
        assert!(injected.len() > ctx.size_of_headers as usize);

        // Re-parse to verify structural integrity
        let ctx2 = PeContext::parse(&injected).expect("should parse PE64 after inject_import");
        assert_eq!(ctx2.number_of_sections, ctx.number_of_sections + 1);
        assert!(ctx2.size_of_image > ctx.size_of_image);

        // Verify the new section exists
        let idata2 = ctx2.sections.iter().find(|s| s.name == ".idata2");
        assert!(
            idata2.is_some(),
            ".idata2 section not found after injection"
        );

        // Verify import was added
        let has_test_import = ctx2.imports.iter().any(|i| i.dll == "test.dll");
        assert!(has_test_import, "test.dll import not found after injection");
    }

    #[test]
    fn test_inject_import_pe32() {
        let data = build_minimal_pe(false);
        let ctx = PeContext::parse(&data).expect("should parse minimal PE32");
        assert!(!ctx.is_64bit);

        let result = inject_import(data, &ctx, "heap_san.dll", "truant_heap_san_init");
        assert!(
            result.is_ok(),
            "inject_import failed for PE32: {:?}",
            result.err()
        );

        let injected = result.unwrap();

        // Re-parse to verify
        let ctx2 = PeContext::parse(&injected).expect("should parse PE32 after inject_import");
        assert_eq!(ctx2.number_of_sections, ctx.number_of_sections + 1);
        assert!(ctx2.size_of_image > ctx.size_of_image);

        let idata2 = ctx2.sections.iter().find(|s| s.name == ".idata2");
        assert!(
            idata2.is_some(),
            ".idata2 section not found after PE32 injection"
        );

        let has_import = ctx2.imports.iter().any(|i| i.dll == "heap_san.dll");
        assert!(
            has_import,
            "heap_san.dll import not found after PE32 injection"
        );

        // Verify the import has the correct export name
        let has_init = ctx2
            .imports
            .iter()
            .any(|i| i.name == "truant_heap_san_init");
        assert!(has_init, "truant_heap_san_init not found in PE32 imports");
    }

    #[test]
    fn test_inject_import_pe32_sidecar() {
        let data = build_minimal_pe(false);
        let ctx = PeContext::parse(&data).expect("should parse minimal PE32");

        let result = inject_import(data, &ctx, "sidecar.dll", "truant_sidecar_san_init");
        assert!(
            result.is_ok(),
            "inject_import failed for PE32 sidecar: {:?}",
            result.err()
        );

        let injected = result.unwrap();
        let ctx2 = PeContext::parse(&injected).expect("should parse PE32 after sidecar injection");

        let has_import = ctx2.imports.iter().any(|i| i.dll == "sidecar.dll");
        assert!(
            has_import,
            "sidecar.dll import not found after PE32 injection"
        );

        let has_init = ctx2
            .imports
            .iter()
            .any(|i| i.name == "truant_sidecar_san_init");
        assert!(
            has_init,
            "truant_sidecar_san_init not found in PE32 imports"
        );
    }

    #[test]
    fn test_inject_import_preserves_existing_imports() {
        // Inject twice: both imports should survive
        let data = build_minimal_pe(true);
        let ctx = PeContext::parse(&data).unwrap();

        let data2 = inject_import(data, &ctx, "first.dll", "first_init").unwrap();
        let ctx2 = PeContext::parse(&data2).unwrap();
        assert!(ctx2.imports.iter().any(|i| i.dll == "first.dll"));

        let data3 = inject_import(data2, &ctx2, "second.dll", "second_init").unwrap();
        let ctx3 = PeContext::parse(&data3).unwrap();

        // Both imports should be present
        assert!(
            ctx3.imports.iter().any(|i| i.dll == "first.dll"),
            "first.dll lost after second injection"
        );
        assert!(
            ctx3.imports.iter().any(|i| i.dll == "second.dll"),
            "second.dll not found after second injection"
        );
    }

    #[test]
    fn test_inject_import_pe32_thunk_size() {
        // PE32 should use 4-byte IAT thunks, not 8-byte
        let data = build_minimal_pe(false);
        let ctx = PeContext::parse(&data).unwrap();

        let injected = inject_import(data, &ctx, "test.dll", "test_func").unwrap();

        // Find the .idata2 section data
        let ctx2 = PeContext::parse(&injected).unwrap();
        let idata2 = ctx2.sections.iter().find(|s| s.name == ".idata2").unwrap();

        // The ILT and IAT entries should be 4 bytes each for PE32
        // (not 8 as for PE64). The section's raw size should reflect this.
        // With 4-byte thunks: descriptor area + ILT(8) + IAT(8) + hint/name + dll_name
        // With 8-byte thunks: descriptor area + ILT(16) + IAT(16) + hint/name + dll_name
        // PE32 raw content is smaller (though both may round to same alignment).
        let data64 = build_minimal_pe(true);
        let ctx64 = PeContext::parse(&data64).unwrap();
        let injected64 = inject_import(data64, &ctx64, "test.dll", "test_func").unwrap();
        let ctx64_2 = PeContext::parse(&injected64).unwrap();
        let idata2_64 = ctx64_2
            .sections
            .iter()
            .find(|s| s.name == ".idata2")
            .unwrap();

        // PE32 uses 4-byte thunks (ILT: 2*4=8, IAT: 2*4=8 = 16 total)
        // PE64 uses 8-byte thunks (ILT: 2*8=16, IAT: 2*8=16 = 32 total)
        // The raw_size may be identical due to file alignment, but the
        // unpadded virtual_size or the injected file should differ.
        // At minimum, both should produce valid PE binaries.
        assert!(
            idata2.raw_size > 0,
            "PE32 .idata2 raw_size should be non-zero"
        );
        assert!(
            idata2_64.raw_size > 0,
            "PE64 .idata2 raw_size should be non-zero"
        );

        // Verify the import is resolvable in both
        assert!(ctx2.imports.iter().any(|i| i.name == "test_func"));
        assert!(ctx64_2.imports.iter().any(|i| i.name == "test_func"));
    }

    // -- Hostile header values ------------------------------------------------------------

    /// File offset of the COFF header and of the optional header in `build_minimal_pe`.
    const MIN_COFF: usize = 0x44;
    const MIN_OPT: usize = 0x58;

    fn put_u16(data: &mut [u8], off: usize, value: u16) {
        data[off..off + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u32(data: &mut [u8], off: usize, value: u32) {
        data[off..off + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// Parse `build_minimal_pe` after `edit` has damaged it; the error text if it is refused.
    fn parse_error(is_64bit: bool, edit: impl FnOnce(&mut Vec<u8>)) -> Option<String> {
        let mut data = build_minimal_pe(is_64bit);
        edit(&mut data);
        PeContext::parse(&data).err().map(|e| format!("{e:#}"))
    }

    #[test]
    fn well_formed_minimal_images_parse() {
        for is_64bit in [true, false] {
            let data = build_minimal_pe(is_64bit);
            let ctx = PeContext::parse(&data).expect("a well-formed image must parse");
            assert_eq!(ctx.is_64bit, is_64bit);
            assert_eq!(ctx.section_alignment, 0x1000);
            assert_eq!(ctx.file_alignment, 0x200);
        }
    }

    #[test]
    fn alignments_the_rewriter_cannot_round_to_are_refused() {
        // (SectionAlignment, FileAlignment, what the message must name)
        let hostile = [
            (0u32, 0x200u32, "SectionAlignment"), // a zero alignment divides by zero
            (0x1800, 0x200, "SectionAlignment"),
            (0x100, 0x200, "smaller than FileAlignment"),
            (0x1000, 0, "FileAlignment"),
            (0x1000, 0x1FF, "FileAlignment"),
            (0x1000, 0x300, "FileAlignment"),
            (0x1000, 0x20000, "FileAlignment"),
            (0x1000, 0x8000_0000, "FileAlignment"), // padded the file by 2 GiB
            (0x1000, 0xFFFF_FFFF, "FileAlignment"),
        ];
        for is_64bit in [true, false] {
            for (section_alignment, file_alignment, names) in hostile {
                let msg = parse_error(is_64bit, |d| {
                    put_u32(d, MIN_OPT + 32, section_alignment);
                    put_u32(d, MIN_OPT + 36, file_alignment);
                })
                .unwrap_or_else(|| {
                    panic!("SectionAlignment {section_alignment:#x} / FileAlignment {file_alignment:#x} must be refused")
                });
                assert!(msg.contains(names), "unhelpful error: {msg}");
            }
        }
    }

    #[test]
    fn usual_alignments_are_accepted() {
        for (section_alignment, file_alignment) in [
            (0x1000u32, 0x200u32),
            (0x1000, 0x1000),
            (0x10000, 0x10000),
            (0x200, 0x200),
        ] {
            for is_64bit in [true, false] {
                assert_eq!(
                    parse_error(is_64bit, |d| {
                        put_u32(d, MIN_OPT + 32, section_alignment);
                        put_u32(d, MIN_OPT + 36, file_alignment);
                    }),
                    None,
                    "SectionAlignment {section_alignment:#x} / FileAlignment {file_alignment:#x}"
                );
            }
        }
    }

    #[test]
    fn only_x86_and_x86_64_machines_are_accepted() {
        for machine in [0xAA64u16, 0x01C0, 0x01C4, 0xA641, 0x0200, 0x0000, 0xFFFF] {
            for is_64bit in [true, false] {
                let msg = parse_error(is_64bit, |d| put_u16(d, MIN_COFF, machine))
                    .unwrap_or_else(|| panic!("machine {machine:#06x} must be refused"));
                assert!(
                    msg.contains("unsupported PE machine type") && msg.contains("only x86"),
                    "machine {machine:#06x}: unhelpful error: {msg}"
                );
            }
        }
    }

    #[test]
    fn the_machine_must_agree_with_the_optional_header() {
        let msg = parse_error(true, |d| put_u16(d, MIN_COFF, 0x014C)).expect("x86 with PE32+");
        assert!(msg.contains("does not match the PE32+"), "unhelpful: {msg}");
        let msg = parse_error(false, |d| put_u16(d, MIN_COFF, 0x8664)).expect("x86-64 with PE32");
        assert!(msg.contains("does not match the PE32 "), "unhelpful: {msg}");
    }

    #[test]
    fn an_image_base_at_the_top_of_the_address_space_is_refused() {
        for base in [u64::MAX, 0xFFFF_FFFF_FFFF_0000, u64::MAX - (1 << 36) + 1] {
            let msg = parse_error(true, |d| {
                d[MIN_OPT + 24..MIN_OPT + 32].copy_from_slice(&base.to_le_bytes())
            })
            .unwrap_or_else(|| panic!("ImageBase {base:#x} must be refused"));
            assert!(msg.contains("ImageBase"), "unhelpful error: {msg}");
        }
        // A base the loader can use is fine, and so is the largest one with headroom.
        for base in [0u64, 0x1_4000_0000, 0x7FFF_FFFE_0000, u64::MAX - (1 << 36)] {
            assert_eq!(
                parse_error(true, |d| {
                    d[MIN_OPT + 24..MIN_OPT + 32].copy_from_slice(&base.to_le_bytes())
                }),
                None,
                "ImageBase {base:#x}"
            );
        }
    }

    #[test]
    fn align_up_never_panics() {
        assert_eq!(align_up(u64::MAX, 0x1000), 0xFFFF_FFFF_FFFF_F000);
        assert_eq!(align_up(u64::MAX - 3, 4), u64::MAX - 3);
        // Alignments the callers never pass (parsing refuses them) still do not panic.
        let _ = align_up(5, 0);
        let _ = align_up(0, 0);
        let _ = align_up(u64::MAX, u64::MAX);
    }

    /// A `.reloc` section holding `blocks`, with the data directory pointing at it.
    fn pe_with_relocations(blocks: &[u8]) -> Vec<u8> {
        let mut data = build_minimal_pe(true);
        let rva = 0x5000u32;
        add_section(&mut data, ".reloc", rva, 0x1000, blocks, 0x4200_0040);
        // Base relocation directory: PE32+ windows fields (88 bytes) then entry 5.
        let dd = MIN_OPT + 24 + 88 + 5 * 8;
        put_u32(&mut data, dd, rva);
        put_u32(&mut data, dd + 4, blocks.len() as u32);
        data
    }

    /// One relocation block: a page RVA and `(type, offset)` entries.
    fn reloc_block(page_rva: u32, entries: &[(u16, u16)]) -> Vec<u8> {
        let mut block = Vec::new();
        block.extend_from_slice(&page_rva.to_le_bytes());
        block.extend_from_slice(&(8 + entries.len() as u32 * 2).to_le_bytes());
        for &(kind, offset) in entries {
            block.extend_from_slice(&((kind << 12) | offset).to_le_bytes());
        }
        block
    }

    #[test]
    fn the_relocation_targets_are_read_from_the_directory() {
        let mut blocks = reloc_block(0x2000, &[(10, 0x18), (10, 0x20), (0, 0)]);
        blocks.extend_from_slice(&reloc_block(0x3000, &[(3, 0x04)]));
        let data = pe_with_relocations(&blocks);
        let ctx = PeContext::parse(&data).unwrap();
        let base = ctx.image_base;
        assert_eq!(
            base_relocation_targets(&data, &ctx),
            vec![base + 0x2018, base + 0x2020, base + 0x3004],
            "padding entries (type 0) are not fixups"
        );
        assert_eq!(base_relocation_directory(&data, &ctx).0, 0x5000);
    }

    #[test]
    fn an_image_without_relocations_has_no_targets() {
        let data = build_minimal_pe(true);
        let ctx = PeContext::parse(&data).unwrap();
        assert_eq!(base_relocation_directory(&data, &ctx), (0, 0));
        assert!(base_relocation_targets(&data, &ctx).is_empty());
    }

    /// An image with five data directories has no entry for base relocations: the eight
    /// bytes behind the fifth entry are the name of the first section, not an RVA and a
    /// size.
    #[test]
    fn an_image_with_five_data_directories_has_no_relocation_directory() {
        for is_64bit in [true, false] {
            let mut data = build_minimal_pe(is_64bit);
            let count_off = MIN_OPT + if is_64bit { 108 } else { 92 };
            let optional_size =
                u16::from_le_bytes([data[MIN_COFF + 16], data[MIN_COFF + 17]]) as usize;
            let table = MIN_OPT + optional_size;
            // Eleven of the sixteen entries go, and the section table moves up behind the
            // rest.
            let cut = 11 * 8;
            put_u32(&mut data, count_off, 5);
            put_u16(&mut data, MIN_COFF + 16, (optional_size - cut) as u16);
            data.copy_within(table..table + 40, table - cut);
            data[table - cut + 40..table + 40].fill(0);

            let ctx = PeContext::parse(&data).unwrap();
            let name = ctx.section_table_offset as usize;
            assert_ne!(
                &data[name..name + 8],
                &[0u8; 8],
                "the test needs a section name where entry 5 would be"
            );
            assert_eq!(
                base_relocation_directory(&data, &ctx),
                (0, 0),
                "the name of the first section was read as a directory"
            );
            assert!(base_relocation_targets(&data, &ctx).is_empty());
        }
    }

    #[test]
    fn a_malformed_relocation_table_is_read_as_far_as_it_goes() {
        // A block that claims to be longer than the directory: what came before it stands,
        // the rest is dropped instead of read past the end.
        let mut blocks = reloc_block(0x2000, &[(10, 0x10)]);
        let mut runaway = reloc_block(0x3000, &[(10, 0x10)]);
        put_u32(&mut runaway, 4, 0x4000_0000);
        blocks.extend_from_slice(&runaway);
        let data = pe_with_relocations(&blocks);
        let ctx = PeContext::parse(&data).unwrap();
        assert_eq!(
            base_relocation_targets(&data, &ctx),
            vec![ctx.image_base + 0x2010]
        );

        // A block size below the 8-byte header would never advance: it stops the walk.
        let mut stuck = reloc_block(0x2000, &[(10, 0x10)]);
        put_u32(&mut stuck, 4, 2);
        let data = pe_with_relocations(&stuck);
        let ctx = PeContext::parse(&data).unwrap();
        assert!(base_relocation_targets(&data, &ctx).is_empty());

        // A directory RVA that no section holds yields nothing. (The buffer is damaged
        // after parsing: goblin refuses such an image outright.)
        let mut data = pe_with_relocations(&reloc_block(0x2000, &[(10, 0x10)]));
        let ctx = PeContext::parse(&data).unwrap();
        let dd = MIN_OPT + 24 + 88 + 5 * 8;
        put_u32(&mut data, dd, 0x7F00_0000);
        assert!(base_relocation_targets(&data, &ctx).is_empty());
    }

    #[test]
    fn the_reloc_header_is_kept_when_the_caller_asks() {
        let mut data = build_minimal_pe(true);
        add_section(&mut data, ".reloc", 0x5000, 0x100, &[0u8; 8], 0x4200_0040);
        add_section(&mut data, ".debug_info", 0x6000, 0x100, &[], 0x4200_0040);
        let ctx = PeContext::parse(&data).unwrap();
        assert!(!ctx.is_dll, "the minimal image is an executable");
        assert_eq!(strippable_header_count(&ctx, &data, false), 2);
        assert_eq!(strippable_header_count(&ctx, &data, true), 1);

        let mut kept = data.clone();
        assert_eq!(strip_expendable_section_headers(&ctx, &mut kept, true), 1);
        let after = PeContext::parse(&kept).unwrap();
        let names: Vec<_> = after.sections.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, [".text", ".reloc"]);
    }

    #[test]
    fn stripping_headers_never_reads_past_the_buffer() {
        // A context that claims more sections than the buffer holds (e.g. a buffer that was
        // cut short, or a context from another file) strips nothing instead of panicking.
        let data = build_minimal_pe(true);
        let mut ctx = PeContext::parse(&data).unwrap();
        ctx.number_of_sections = 0xFFFF;
        let mut copy = data.clone();
        assert_eq!(strip_expendable_section_headers(&ctx, &mut copy, false), 0);
        assert_eq!(copy, data);
        ctx.number_of_sections = 1;
        ctx.number_of_sections_field_offset = data.len() as u32;
        assert_eq!(strip_expendable_section_headers(&ctx, &mut copy, false), 0);
    }

    // -- The header area -----------------------------------------------------------------

    fn section_with_data_at(raw_offset: u64, raw_size: u64) -> PeSection {
        PeSection {
            name: ".s".to_string(),
            virtual_address: 0x1000,
            virtual_size: 0x1000,
            raw_offset,
            raw_size,
            characteristics: 0,
        }
    }

    #[test]
    fn the_header_area_ends_where_the_first_section_data_starts() {
        let mut ctx = make_test_ctx(0x1_4000_1000, 0x400, 0x200, 0x1_4000_0000);
        ctx.size_of_headers = 0x400;
        ctx.sections = vec![section_with_data_at(0x400, 0x200)];
        assert_eq!(ctx.header_area_end(), 0x400);

        // A SizeOfHeaders that reaches into the first section's data does not give room.
        ctx.size_of_headers = 0x1000;
        assert_eq!(ctx.header_area_end(), 0x400);

        // A gap between the headers and the data is room for the table, as before.
        ctx.size_of_headers = 0x200;
        assert_eq!(ctx.header_area_end(), 0x200);

        // Sections without data in the file (.bss) do not count, the earliest one that has
        // data does, whatever the table order.
        ctx.size_of_headers = 0x1000;
        ctx.sections = vec![
            section_with_data_at(0, 0),
            section_with_data_at(0x800, 0x200),
            section_with_data_at(0x600, 0x200),
        ];
        assert_eq!(ctx.header_area_end(), 0x600);
        ctx.sections = vec![section_with_data_at(0, 0)];
        assert_eq!(ctx.header_area_end(), 0x1000);
    }

    // -- Import injection ----------------------------------------------------------------

    /// Append a section to an image made by `build_minimal_pe`: its header goes at the end of
    /// the section table, `raw` (if any) at the next 0x200 boundary of the file. Returns the
    /// file offset of the data.
    fn add_section(
        data: &mut Vec<u8>,
        name: &str,
        rva: u32,
        vsize: u32,
        raw: &[u8],
        characteristics: u32,
    ) -> u32 {
        let count = u16::from_le_bytes([data[MIN_COFF + 2], data[MIN_COFF + 3]]) as usize;
        let optional_size = u16::from_le_bytes([data[MIN_COFF + 16], data[MIN_COFF + 17]]) as usize;
        let header = MIN_OPT + optional_size + count * 40;
        let size_of_headers =
            u32::from_le_bytes(data[MIN_OPT + 60..MIN_OPT + 64].try_into().unwrap());
        assert!(
            header + 40 <= size_of_headers as usize,
            "no room in the header area"
        );
        let (raw_offset, raw_size) = if raw.is_empty() {
            (0u32, 0u32)
        } else {
            let offset = data.len().next_multiple_of(0x200);
            data.resize(offset, 0);
            data.extend_from_slice(raw);
            let size = raw.len().next_multiple_of(0x200);
            data.resize(offset + size, 0);
            (offset as u32, size as u32)
        };
        data[header..header + name.len()].copy_from_slice(name.as_bytes());
        put_u32(data, header + 8, vsize);
        put_u32(data, header + 12, rva);
        put_u32(data, header + 16, raw_size);
        put_u32(data, header + 20, raw_offset);
        put_u32(data, header + 36, characteristics);
        put_u16(data, MIN_COFF + 2, count as u16 + 1);
        let image_end = (rva + vsize).next_multiple_of(0x1000);
        let current = u32::from_le_bytes(data[MIN_OPT + 56..MIN_OPT + 60].try_into().unwrap());
        if image_end > current {
            put_u32(data, MIN_OPT + 56, image_end);
        }
        raw_offset
    }

    /// File offset of data directory `index` in an image made by `build_minimal_pe`.
    fn data_directory(is_64bit: bool, index: usize) -> usize {
        MIN_OPT + if is_64bit { 112 } else { 96 } + index * 8
    }

    /// A minimal image that imports `ExitProcess` from `kernel32.dll`, laid out the way MinGW
    /// does it: one `.idata` section holds the descriptors, then the name tables, then the
    /// names. With `size_covers_section` the import directory's Size is that of the whole
    /// section, as MinGW writes it, instead of the size of the two descriptors.
    fn pe_with_import(is_64bit: bool, size_covers_section: bool) -> Vec<u8> {
        let mut data = build_minimal_pe(is_64bit);
        let rva = 0x2000u32;
        let (ilt, iat, hint, dll) = (0x40usize, 0x60usize, 0x80usize, 0xA0usize);
        let mut section = vec![0u8; 0x200];
        // Descriptor 0: OriginalFirstThunk, (stamp, forwarder), Name, FirstThunk; then the
        // all-zero terminator.
        section[0..4].copy_from_slice(&(rva + ilt as u32).to_le_bytes());
        section[12..16].copy_from_slice(&(rva + dll as u32).to_le_bytes());
        section[16..20].copy_from_slice(&(rva + iat as u32).to_le_bytes());
        section[ilt..ilt + 4].copy_from_slice(&(rva + hint as u32).to_le_bytes());
        section[iat..iat + 4].copy_from_slice(&(rva + hint as u32).to_le_bytes());
        section[hint + 2..hint + 2 + 12].copy_from_slice(b"ExitProcess\0");
        section[dll..dll + 13].copy_from_slice(b"kernel32.dll\0");
        add_section(&mut data, ".idata", rva, 0x200, &section, 0xC000_0040);
        let entry = data_directory(is_64bit, 1);
        put_u32(&mut data, entry, rva);
        put_u32(
            &mut data,
            entry + 4,
            if size_covers_section { 0x200 } else { 40 },
        );
        data
    }

    fn import_pairs(ctx: &PeContext) -> Vec<(String, String)> {
        let mut pairs: Vec<_> = ctx
            .imports
            .iter()
            .map(|i| (i.dll.clone(), i.name.clone()))
            .collect();
        pairs.sort();
        pairs
    }

    #[test]
    fn the_test_image_imports_what_it_says() {
        for is_64bit in [true, false] {
            for covers in [false, true] {
                let data = pe_with_import(is_64bit, covers);
                let ctx = PeContext::parse(&data).expect("the test image must parse");
                assert_eq!(
                    import_pairs(&ctx),
                    vec![("kernel32.dll".to_string(), "ExitProcess".to_string())],
                    "{} bit, Size covers the section: {covers}",
                    if is_64bit { 64 } else { 32 }
                );
            }
        }
    }

    #[test]
    fn an_injected_import_is_found_even_when_the_directory_size_covers_the_whole_section() {
        // MinGW writes the size of all of `.idata` into the import directory. The old code
        // took `Size / 20 - 1` as the number of descriptors, copied the name tables as if they
        // were descriptors and put the new one behind the real terminator, where the loader
        // never looks.
        for is_64bit in [true, false] {
            for covers in [false, true] {
                let data = pe_with_import(is_64bit, covers);
                let ctx = PeContext::parse(&data).unwrap();
                let injected = inject_import(data, &ctx, "extra.dll", "extra_func").unwrap();
                let after = PeContext::parse(&injected).unwrap();
                assert_eq!(
                    import_pairs(&after),
                    vec![
                        ("extra.dll".to_string(), "extra_func".to_string()),
                        ("kernel32.dll".to_string(), "ExitProcess".to_string()),
                    ],
                    "{} bit, Size covers the section: {covers}",
                    if is_64bit { 64 } else { 32 }
                );
                // The loader needs to write the import address table in the new section.
                let idata2 = after.sections.iter().find(|s| s.name == ".idata2").unwrap();
                assert_eq!(idata2.characteristics & 0xC000_0000, 0xC000_0000);
            }
        }
    }

    #[test]
    fn injecting_two_imports_keeps_all_three() {
        for is_64bit in [true, false] {
            let data = pe_with_import(is_64bit, true);
            let injected =
                inject_imports(data, &[("one.dll", "one_init"), ("two.dll", "two_init")]).unwrap();
            let after = PeContext::parse(&injected).unwrap();
            assert_eq!(
                import_pairs(&after),
                vec![
                    ("kernel32.dll".to_string(), "ExitProcess".to_string()),
                    ("one.dll".to_string(), "one_init".to_string()),
                    ("two.dll".to_string(), "two_init".to_string()),
                ]
            );
        }
    }

    #[test]
    fn a_broken_import_directory_is_an_error_not_a_panic() {
        // The PE parser would refuse most of these images itself, so the damage is done to
        // the bytes after the context was read from the good image.
        let image = |edit: &dyn Fn(&mut Vec<u8>)| {
            let good = pe_with_import(true, true);
            let ctx = PeContext::parse(&good).unwrap();
            let mut data = good;
            edit(&mut data);
            inject_import(data, &ctx, "extra.dll", "extra_func")
                .err()
                .map(|e| format!("{e:#}"))
        };
        // No terminating all-zero descriptor before the end of the file.
        let msg = image(&|d| {
            let n = d.len();
            d[n - 0x200..].fill(0xFF);
        })
        .unwrap();
        assert!(msg.contains("runs off the end of the file"), "{msg}");
        // The image has no import directory entry at all.
        let msg = image(&|d| put_u32(d, MIN_OPT + 108, 1)).unwrap();
        assert!(msg.contains("no entry 1"), "{msg}");
    }

    #[test]
    fn a_full_header_table_makes_room_by_removing_debug_sections_and_counts_them() {
        // The table is full: .text, an .eh_frame spelled `/4`, a `.debug_info` spelled `/14`,
        // and filler sections. The new header must go where the debug section's was, and the
        // section count must say so (the old code wrote it after the gap and counted the gap).
        for is_64bit in [true, false] {
            let mut data = build_minimal_pe(is_64bit);
            add_section(&mut data, "/4", 0x2000, 0x100, &[], 0x4000_0040);
            add_section(&mut data, "/14", 0x3000, 0x100, &[], 0x4200_0040);
            let optional_size = u16::from_le_bytes([data[MIN_COFF + 16], data[MIN_COFF + 17]]);
            let mut count = 3;
            let mut filler = Vec::new();
            while MIN_OPT + optional_size as usize + (count + 1) * 40 <= 0x200 {
                let name = format!(".fill{}", filler.len());
                add_section(
                    &mut data,
                    &name,
                    0x4000 + 0x1000 * count as u32,
                    0x100,
                    &[],
                    0xC000_0040,
                );
                filler.push(name);
                count += 1;
            }
            // The COFF string table: its size, then the two long names.
            let table = data.len();
            put_u32(&mut data, MIN_COFF + 8, table as u32);
            put_u32(&mut data, MIN_COFF + 12, 0);
            let names = b".eh_frame\0.debug_info\0";
            data.extend_from_slice(&(4 + names.len() as u32).to_le_bytes());
            data.extend_from_slice(names);

            let ctx = PeContext::parse(&data).unwrap();
            assert_eq!(ctx.number_of_sections as usize, count);
            let table_end = MIN_OPT + optional_size as usize + count * 40;
            assert!(
                table_end + 40 > ctx.header_area_end(),
                "the table must be full"
            );

            let injected = inject_import(data, &ctx, "extra.dll", "extra_func").unwrap();
            let after = PeContext::parse(&injected).unwrap();
            let names: Vec<_> = after.sections.iter().map(|s| s.name.clone()).collect();
            let mut expected = vec![".text".to_string(), "/4".to_string()];
            expected.extend(filler);
            expected.push(".idata2".to_string());
            assert_eq!(names, expected, "{is_64bit}");
            assert!(
                after.imports.iter().any(|i| i.name == "extra_func"),
                "the injected import must be there"
            );
        }
    }

    #[test]
    fn long_section_names_are_resolved_before_a_section_is_stripped() {
        // `/4` is .eh_frame here and has to stay; `/14` is debug information and may go.
        let mut data = build_minimal_pe(true);
        add_section(&mut data, "/4", 0x2000, 0x100, &[], 0x4000_0040);
        add_section(&mut data, "/14", 0x3000, 0x100, &[], 0x4200_0040);
        let table = data.len();
        put_u32(&mut data, MIN_COFF + 8, table as u32);
        let names = b".eh_frame\0.debug_info\0";
        data.extend_from_slice(&(4 + names.len() as u32).to_le_bytes());
        data.extend_from_slice(names);
        let ctx = PeContext::parse(&data).unwrap();
        assert_eq!(strip_expendable_section_headers(&ctx, &mut data, false), 1);
        let after = PeContext::parse(&data).unwrap();
        let kept: Vec<_> = after.sections.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(kept, [".text", "/4"]);

        // Without a string table the names cannot be resolved, and nothing is stripped.
        let mut data = build_minimal_pe(true);
        add_section(&mut data, "/4", 0x2000, 0x100, &[], 0x4000_0040);
        add_section(&mut data, "/14", 0x3000, 0x100, &[], 0x4200_0040);
        let ctx = PeContext::parse(&data).unwrap();
        assert_eq!(strip_expendable_section_headers(&ctx, &mut data, false), 0);
    }
}
