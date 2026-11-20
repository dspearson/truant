//! Mach-O binary parsing and metadata extraction for instrumentation.
//!
//! Extracts all structural information needed to instrument a Mach-O binary:
//! text section, entry point, segments, load command offsets, stub ranges,
//! code signature location, and dylib init function info.

use anyhow::{Context, Result, bail};

/// __TEXT,__text section location.
#[derive(Debug, Clone)]
pub struct TextSection {
    pub va: u64,
    pub offset: u64,
    pub size: u64,
}

/// A Mach-O LC_SEGMENT_64 segment.
#[derive(Debug, Clone)]
pub struct MachOSegment {
    pub name: String,
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
}

/// A stub range to exclude from instrumentation (__stubs, __stub_helper, __auth_stubs).
#[derive(Debug, Clone)]
pub struct StubRange {
    pub va: u64,
    pub size: u64,
}

/// Information about __DATA,__mod_init_func section.
#[derive(Debug, Clone)]
pub struct ModInitFuncInfo {
    pub section_offset: u64,
    pub section_size: u64,
    pub section_va: u64,
    /// How the first entry is stored. A rewrite that hooks its init code in there has to
    /// write an entry of the same kind.
    pub first_entry: InitEntryEncoding,
}

/// How an entry of `__mod_init_func` is stored in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InitEntryEncoding {
    /// An address. The file has no chained fixups (rebase opcodes or relocations slide it).
    Plain,
    /// A rebase of the chained fixups (`LC_DYLD_CHAINED_FIXUPS`), in the pointer format
    /// (`DYLD_CHAINED_PTR_*`) of the segment that holds the section. Besides its target the
    /// entry holds the distance to the next fixup of its page and, for an authenticated
    /// arm64e pointer, how dyld signs it; see [`retarget_chained_rebase`].
    ChainedRebase { pointer_format: u16 },
    /// Not something that can be made to point elsewhere; the text says why.
    Unsupported(String),
}

/// Information about __TEXT,__init_offsets section (S_INIT_FUNC_OFFSETS = 0x16).
/// Modern macOS compilers (Xcode 15+) emit 32-bit offsets from __TEXT base
/// instead of 64-bit absolute pointers in __mod_init_func.
#[derive(Debug, Clone)]
pub struct InitOffsetsInfo {
    pub section_offset: u64,
    pub section_size: u64,
    pub section_va: u64,
    /// __TEXT segment vmaddr, used to convert offsets to absolute VAs.
    pub text_segment_vmaddr: u64,
}

/// Parsed Mach-O binary context with all metadata needed for instrumentation.
#[derive(Debug, Clone)]
pub struct MachOContext {
    // Core
    pub text: TextSection,
    pub entry_point: u64,
    pub func_symbols: Vec<u64>,
    pub highest_va_end: u64,
    pub is_dylib: bool,
    pub is_64bit: bool,

    // Segment/section layout
    pub segments: Vec<MachOSegment>,
    pub stubs_ranges: Vec<StubRange>,

    // Load command patching offsets
    pub header_size: usize,
    pub lc_end_offset: u64,
    pub first_section_offset: u64,
    pub available_lc_space: u64,

    // Entry point patching
    pub lc_main_entryoff_offset: Option<u64>,
    pub lc_unixthread_pc_offset: Option<u64>,
    pub text_segment_vmaddr: u64,

    // Dylib init
    pub mod_init_func_section: Option<ModInitFuncInfo>,
    pub init_offsets_section: Option<InitOffsetsInfo>,
    pub mod_init_func_pointers: Vec<u64>,

    // Code signature
    pub code_signature_lc_offset: Option<u64>,
    pub code_signature_lc_size: u32,

    // __LINKEDIT
    pub linkedit_segment_offset: Option<u64>,
    pub linkedit_vmaddr: u64,
    pub linkedit_fileoff: u64,
    pub linkedit_filesize: u64,

    // Mach header patching
    pub ncmds: u32,
    pub sizeofcmds: u32,
    pub ncmds_offset: u64,
    pub sizeofcmds_offset: u64,

    // Chained fixups (LC_DYLD_CHAINED_FIXUPS) — for adding _shmat import
    pub chained_fixups_lc_offset: Option<u64>,
    pub chained_fixups_dataoff: u32,
    pub chained_fixups_datasize: u32,

    // CPU type from mach_header (for page size determination)
    pub cputype: u32,

    // Library ordinal of libSystem.B.dylib (1-based index into LC_LOAD_DYLIB commands).
    // Used when adding _shmat import via chained fixups so dyld resolves from the correct dylib.
    // Defaults to 1 if no LC_LOAD_DYLIB commands are present (e.g. static or minimal binaries).
    pub libsystem_ordinal: u32,
}

// Mach-O constants
const MH_MAGIC_64: u32 = 0xFEEDFACF;
const MH_CIGAM_64: u32 = 0xCFFAEDFE;
const MH_EXECUTE: u32 = 2;
const MH_DYLIB: u32 = 6;
const MH_BUNDLE: u32 = 8;

const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x02;
const LC_MAIN: u32 = 0x80000028;
const LC_UNIXTHREAD: u32 = 0x05;
const LC_CODE_SIGNATURE: u32 = 0x1D;
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x80000034;
const LC_LOAD_DYLIB: u32 = 0x0C;
const LC_LOAD_WEAK_DYLIB: u32 = 0x80000018;
const LC_REEXPORT_DYLIB: u32 = 0x8000001F;
const LC_LOAD_UPWARD_DYLIB: u32 = 0x8000_0023;
const LC_LAZY_LOAD_DYLIB: u32 = 0x20;

const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;

/// Section types (the low byte of a section's flags) whose contents are not in the file.
const S_ZEROFILL: u32 = 0x01;
const S_GB_ZEROFILL: u32 = 0x0C;
const S_THREAD_LOCAL_ZEROFILL: u32 = 0x12;

/// The first address above the user address space of 64-bit macOS (47 bits). No image the
/// loader maps reaches it, so a segment that does is corrupt, and keeping every address of
/// the image below it means that sums and differences of addresses cannot overflow.
const MAX_USER_VA: u64 = 1 << 47;

/// Check that a segment's address range lies in the user address space and its file range
/// inside the file, as a loader requires. Everything the patcher computes from segment
/// fields relies on this.
fn check_segment(
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    file_len: usize,
) -> Result<()> {
    if vmaddr
        .checked_add(vmsize)
        .is_none_or(|end| end > MAX_USER_VA)
    {
        bail!(
            "segment {name}: address range 0x{vmaddr:x} + 0x{vmsize:x} is outside the user address space"
        );
    }
    // A segment with no size in memory is not mapped at all, and may have contents in the
    // file all the same: the Go linker keeps the debug information of a program in such a
    // segment (`__DWARF`).
    if filesize > vmsize && vmsize != 0 {
        bail!(
            "segment {name}: file size 0x{filesize:x} is larger than its size in memory 0x{vmsize:x}"
        );
    }
    if fileoff
        .checked_add(filesize)
        .is_none_or(|end| end > file_len as u64)
    {
        bail!(
            "segment {name}: file range 0x{fileoff:x} + 0x{filesize:x} extends past the end of the file ({file_len} bytes)"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Chained fixups (LC_DYLD_CHAINED_FIXUPS): pointers stored as fixups
// ---------------------------------------------------------------------------------------
//
// In a file with chained fixups a pointer that dyld has to relocate is not stored as an
// address. Its 8 bytes are a fixup: a *rebase* (a pointer into the image) or a *bind* (a
// pointer to an imported symbol), and in either case the distance to the next fixup of the
// same page (`next`), which is how dyld finds them: it starts at the offset that the
// per-segment record (`dyld_chained_starts_in_segment`) gives for the page and follows
// `next` until it is zero. The layout of the 64 bits is the *pointer format* of the
// segment (`<mach-o/fixup-chains.h>`):
//
//   DYLD_CHAINED_PTR_64 (2), DYLD_CHAINED_PTR_64_OFFSET (6), `next` in units of 4 bytes:
//     rebase: target:36  high8:8  reserved:7  next:12  bind:1 (= 0)
//     bind:   ordinal:24 addend:8 reserved:19 next:12  bind:1 (= 1)
//   DYLD_CHAINED_PTR_ARM64E (1), _ARM64E_USERLAND (9), _ARM64E_USERLAND24 (12), `next` in
//   units of 8 bytes:
//     rebase:               target:43  high8:8                    next:11 bind:1 (= 0) auth:1 (= 0)
//     authenticated rebase: target:32  diversity:16 addrDiv:1 key:2 next:11 bind:1 (= 0) auth:1 (= 1)
//     binds:                bind = 1
//
// The target of a rebase is an address of the image as linked in formats 2 and 1, and an
// offset from the start of the image (its header, at the start of __TEXT) in formats 6, 9
// and 12 and in every authenticated rebase. dyld puts `high8` into the top byte of the
// pointer.

const DYLD_CHAINED_PTR_ARM64E: u16 = 1;
const DYLD_CHAINED_PTR_64: u16 = 2;
const DYLD_CHAINED_PTR_64_OFFSET: u16 = 6;
const DYLD_CHAINED_PTR_ARM64E_USERLAND: u16 = 9;
const DYLD_CHAINED_PTR_ARM64E_USERLAND24: u16 = 12;

/// `page_start` of a page that has no fixups.
const DYLD_CHAINED_PTR_START_NONE: u16 = 0xFFFF;

/// Bit position of `next` in every 64-bit pointer format.
const CHAINED_NEXT_SHIFT: u32 = 51;

/// A little-endian field at an offset that comes from the file; `None` if it is not there.
fn le_bytes<const N: usize>(bytes: &[u8], at: u64) -> Option<[u8; N]> {
    let at = usize::try_from(at).ok()?;
    bytes.get(at..at.checked_add(N)?)?.try_into().ok()
}

fn le_u16(bytes: &[u8], at: u64) -> Option<u16> {
    le_bytes(bytes, at).map(u16::from_le_bytes)
}

fn le_u32(bytes: &[u8], at: u64) -> Option<u32> {
    le_bytes(bytes, at).map(u32::from_le_bytes)
}

fn le_u64(bytes: &[u8], at: u64) -> Option<u64> {
    le_bytes(bytes, at).map(u64::from_le_bytes)
}

/// How far apart two fixups are per unit of `next`, in bytes, and the mask of `next` (once
/// shifted down): `None` for a pointer format that is not one of the five above.
fn chained_link(pointer_format: u16) -> Option<(u64, u64)> {
    match pointer_format {
        DYLD_CHAINED_PTR_64 | DYLD_CHAINED_PTR_64_OFFSET => Some((4, 0xFFF)),
        DYLD_CHAINED_PTR_ARM64E
        | DYLD_CHAINED_PTR_ARM64E_USERLAND
        | DYLD_CHAINED_PTR_ARM64E_USERLAND24 => Some((8, 0x7FF)),
        _ => None,
    }
}

/// The error for a pointer format that is not one of the five (worded to follow "the entry
/// cannot be redirected:").
fn unsupported_pointer_format(pointer_format: u16) -> anyhow::Error {
    anyhow::anyhow!(
        "its segment uses chained-fixup pointer format {pointer_format}, which is not supported \
         (DYLD_CHAINED_PTR_64, _64_OFFSET, _ARM64E, _ARM64E_USERLAND and _ARM64E_USERLAND24 are)"
    )
}

/// Where the target of a rebase is in its 64 bits.
#[derive(Debug, Clone, Copy)]
struct RebaseTarget {
    /// Width of the target field, which starts at bit 0.
    bits: u32,
    /// True if the target is an offset from the start of the image, false if an address.
    from_image_base: bool,
    /// Bit position of `high8`; an authenticated rebase has none.
    high8_shift: Option<u32>,
}

/// The target field of the fixup `raw`, which has to be a rebase. An error (worded to follow
/// "the entry cannot be redirected:") if it is a bind, or the format is not a known one.
fn rebase_target(raw: u64, pointer_format: u16) -> Result<RebaseTarget> {
    const BIND: &str = "it is a bind (a pointer to an imported symbol), not a rebase";
    match pointer_format {
        DYLD_CHAINED_PTR_64 | DYLD_CHAINED_PTR_64_OFFSET => {
            if raw >> 63 != 0 {
                bail!(BIND);
            }
            Ok(RebaseTarget {
                bits: 36,
                from_image_base: pointer_format == DYLD_CHAINED_PTR_64_OFFSET,
                high8_shift: Some(36),
            })
        }
        DYLD_CHAINED_PTR_ARM64E
        | DYLD_CHAINED_PTR_ARM64E_USERLAND
        | DYLD_CHAINED_PTR_ARM64E_USERLAND24 => {
            if (raw >> 62) & 1 != 0 {
                bail!(BIND);
            }
            if raw >> 63 != 0 {
                // Authenticated: a 32-bit offset from the start of the image in all three
                // formats. The bits above it say how dyld signs the pointer.
                Ok(RebaseTarget {
                    bits: 32,
                    from_image_base: true,
                    high8_shift: None,
                })
            } else {
                Ok(RebaseTarget {
                    bits: 43,
                    from_image_base: pointer_format != DYLD_CHAINED_PTR_ARM64E,
                    high8_shift: Some(43),
                })
            }
        }
        other => Err(unsupported_pointer_format(other)),
    }
}

/// The address, in the image as linked, that the rebase `raw` resolves to. `image_base` is
/// the address of the start of the image (the `__TEXT` segment).
fn chained_rebase_address(raw: u64, pointer_format: u16, image_base: u64) -> Result<u64> {
    let field = rebase_target(raw, pointer_format)?;
    if let Some(shift) = field.high8_shift {
        let high8 = (raw >> shift) & 0xFF;
        if high8 != 0 {
            bail!(
                "dyld puts a tag into the top byte of its pointer (high8 = 0x{high8:02x}), so it \
                 does not hold the address of code"
            );
        }
    }
    let target = raw & ((1u64 << field.bits) - 1);
    if field.from_image_base {
        image_base.checked_add(target).with_context(|| {
            format!("its target, 0x{target:x} from the start of the image, overflows")
        })
    } else {
        Ok(target)
    }
}

/// The contents for a slot that holds the chained-fixup rebase `raw`, so that it resolves to
/// `target_va` instead: a rebase of the same kind in which everything but the target is as
/// it was. That keeps the distance to the next fixup of the page (without it dyld stops
/// there and never relocates the fixups behind) and, for an authenticated arm64e rebase, the
/// way the pointer is signed.
///
/// `image_base` is the address of the start of the image (the `__TEXT` segment), which some
/// formats store targets relative to. An error if `raw` is not a rebase of a pointer format
/// this code knows, or `target_va` does not fit in its target field.
pub fn retarget_chained_rebase(
    raw: u64,
    pointer_format: u16,
    target_va: u64,
    image_base: u64,
) -> Result<u64> {
    let field = rebase_target(raw, pointer_format)?;
    let target = if field.from_image_base {
        target_va.checked_sub(image_base).with_context(|| {
            format!(
                "the address 0x{target_va:x} lies below the start of the image (0x{image_base:x}), \
                 which this fixup counts from"
            )
        })?
    } else {
        target_va
    };
    let mask = (1u64 << field.bits) - 1;
    if target & !mask != 0 {
        bail!(
            "0x{target:x} does not fit in the {}-bit target of a rebase of chained-fixup pointer \
             format {pointer_format}",
            field.bits
        );
    }
    Ok((raw & !mask) | target)
}

/// The record of one segment in the chained fixups (`dyld_chained_starts_in_segment`): how
/// the pointers of the segment are encoded, and where the fixup chain of each page starts.
struct SegmentFixups<'a> {
    page_size: u64,
    pointer_format: u16,
    /// Distance of the segment from the start of the image, by which dyld finds its pages.
    segment_offset: u64,
    /// `page_start`: for every page, 2 bytes with the offset in the page of its first fixup.
    page_starts: &'a [u8],
}

impl<'a> SegmentFixups<'a> {
    /// The record of the segment that is number `seg_index` among the segment commands, in
    /// the fixups blob `blob`; `None` if the blob has none for it (no fixups in the segment).
    fn read(blob: &'a [u8], seg_index: usize) -> Result<Option<Self>> {
        const OUTSIDE: &str = "a field lies outside the blob";
        // dyld_chained_fixups_header.starts_offset, then dyld_chained_starts_in_image:
        // seg_count and one offset (from the start of that struct) per segment.
        let starts = u64::from(le_u32(blob, 4).context(OUTSIDE)?);
        let seg_count = le_u32(blob, starts).context(OUTSIDE)?;
        let seg_index = seg_index as u64;
        if seg_index >= u64::from(seg_count) {
            return Ok(None);
        }
        let record = le_u32(blob, starts + 4 + 4 * seg_index).context(OUTSIDE)?;
        if record == 0 {
            return Ok(None);
        }
        // size:4 page_size:2 pointer_format:2 segment_offset:8 max_valid_pointer:4
        // page_count:2 page_start[page_count]:2 each
        let at = starts + u64::from(record);
        let page_size = u64::from(le_u16(blob, at + 4).context(OUTSIDE)?);
        let pointer_format = le_u16(blob, at + 6).context(OUTSIDE)?;
        let segment_offset = le_u64(blob, at + 8).context(OUTSIDE)?;
        let page_count = usize::from(le_u16(blob, at + 20).context(OUTSIDE)?);
        let page_starts = usize::try_from(at + 22)
            .ok()
            .and_then(|from| blob.get(from..from.checked_add(page_count * 2)?))
            .context("the page starts of a segment lie outside the blob")?;
        Ok(Some(SegmentFixups {
            page_size,
            pointer_format,
            segment_offset,
            page_starts,
        }))
    }

    fn page_count(&self) -> u64 {
        (self.page_starts.len() / 2) as u64
    }

    /// Offset in page number `page` of its first fixup, if it has any.
    fn page_start(&self, page: u64) -> Option<u64> {
        let start = le_u16(self.page_starts, page.checked_mul(2)?)?;
        // The 64-bit formats have one chain per page, which starts inside the page (the
        // flag for several chains, 0x8000, belongs to the 32-bit formats).
        (start != DYLD_CHAINED_PTR_START_NONE && u64::from(start) < self.page_size)
            .then_some(u64::from(start))
    }
}

/// A `__mod_init_func` section as the load commands describe it, for
/// [`decode_chained_init_section`].
struct InitSectionRange {
    /// Index of its segment among the segment commands.
    seg_index: usize,
    section_va: u64,
    section_offset: u64,
    section_size: u64,
    /// The part of `mod_init_func_pointers` that was read from it.
    pointers: std::ops::Range<usize>,
}

/// Decode a `__mod_init_func` section of a file with chained fixups: the initialisers its
/// entries name (the address each rebase among them resolves to, in order), and how the
/// first entry is stored.
///
/// The fixups are found the way dyld finds them, by walking the chain of every page the
/// section touches. An entry that no chain reaches is not relocated by dyld, whatever its
/// bytes look like, and one that is a bind names an imported function: neither is an
/// address in the image, so neither is reported as an initialiser.
fn decode_chained_init_section(
    data: &[u8],
    blob: Option<&[u8]>,
    seg: &MachOSegment,
    section: &InitSectionRange,
    image_base: u64,
    cputype: u32,
) -> (Vec<u64>, InitEntryEncoding) {
    let on_chain = match chained_init_entries(data, blob, seg, section, image_base, cputype) {
        Ok(found) => found,
        Err(e) => return (Vec::new(), InitEntryEncoding::Unsupported(format!("{e:#}"))),
    };
    let (pointer_format, entries) = on_chain;

    let first_entry = match entries.first() {
        Some(&(va, raw)) if va == section.section_va => {
            match chained_rebase_address(raw, pointer_format, image_base) {
                Ok(_) => InitEntryEncoding::ChainedRebase { pointer_format },
                Err(e) => InitEntryEncoding::Unsupported(format!("{e:#}")),
            }
        }
        _ => InitEntryEncoding::Unsupported(
            "it is not a fixup: the fixup chain of its page does not reach it (a chain is \
             followed for as long as its fixups do not overlap), so dyld does not relocate it"
                .into(),
        ),
    };
    let pointers = entries
        .iter()
        .filter_map(|&(_, raw)| chained_rebase_address(raw, pointer_format, image_base).ok())
        .collect();
    (pointers, first_entry)
}

/// The entries of a `__mod_init_func` section that are chained fixups, as (address of the
/// entry, its 8 bytes), in order, and the pointer format of their segment. An error (worded
/// to follow "the entry cannot be redirected:") if the fixups of the segment cannot be read
/// or are in a format this code does not know.
fn chained_init_entries(
    data: &[u8],
    blob: Option<&[u8]>,
    seg: &MachOSegment,
    section: &InitSectionRange,
    image_base: u64,
    cputype: u32,
) -> Result<(u16, Vec<(u64, u64)>)> {
    let blob = blob.context("the chained fixups (LC_DYLD_CHAINED_FIXUPS) lie outside the file")?;
    let fixups = SegmentFixups::read(blob, section.seg_index)
        .context("the chained fixups cannot be read")?
        .context(
            "it is not a fixup: the chained fixups have none in its segment, so dyld does not \
             relocate it",
        )?;

    let format = fixups.pointer_format;
    let (stride, next_mask) =
        chained_link(format).ok_or_else(|| unsupported_pointer_format(format))?;
    if stride == 8 && cputype != CPU_TYPE_ARM64 {
        bail!(
            "its segment uses chained-fixup pointer format {format}, an arm64e format, in a file \
             that is not for arm64"
        );
    }
    let page_size = fixups.page_size;
    if page_size != 0x1000 && page_size != 0x4000 {
        bail!(
            "the chained fixups give its segment a page size of 0x{page_size:x} (4 KiB or 16 KiB \
             are valid)"
        );
    }
    // dyld finds the pages of the segment through `segment_offset`; the walk below uses the
    // segment command. They have to agree.
    if seg.vmaddr.checked_sub(image_base) != Some(fixups.segment_offset) {
        bail!(
            "the chained fixups place its segment 0x{:x} bytes into the image, but the segment \
             {} is at 0x{:x} (the image starts at 0x{image_base:x})",
            fixups.segment_offset,
            seg.name,
            seg.vmaddr
        );
    }
    // The section lies in its segment (checked when it was read). Its bytes have to be in
    // the file where the segment command puts that address, since the rewrite patches the
    // entry at the section's own file offset.
    let in_segment = section.section_va - seg.vmaddr;
    if seg.fileoff.checked_add(in_segment) != Some(section.section_offset) {
        bail!("the file offset of the section does not match its address in the segment");
    }
    let section_end = section.section_va + section.section_size;

    let mut entries = Vec::new();
    if section.section_size < 8 {
        return Ok((format, entries));
    }
    let first_page = in_segment / page_size;
    let last_page = ((in_segment + section.section_size - 1) / page_size)
        .min(fixups.page_count().saturating_sub(1));
    for page in first_page..=last_page {
        let Some(start) = fixups.page_start(page) else {
            continue;
        };
        // `page_base` is the offset of the page in the segment, `at` that of a fixup in the
        // page. A fixup lies inside its page, and in what the file holds of the segment.
        let page_base = page * page_size;
        let mut at = start;
        while at + 8 <= page_size && page_base + at + 8 <= seg.filesize {
            let Some(raw) = le_u64(data, seg.fileoff + page_base + at) else {
                break;
            };
            let va = seg.vmaddr + page_base + at;
            if va >= section_end {
                break;
            }
            // A pointer is 8 bytes. A fixup closer than that to the next one shares bytes
            // with it (possible where `next` counts in units of 4): neither can be changed
            // without the other, and dyld cannot apply both. The chain ends here for us.
            let step = ((raw >> CHAINED_NEXT_SHIFT) & next_mask) * stride;
            if step != 0 && step < 8 {
                break;
            }
            if va >= section.section_va
                && va + 8 <= section_end
                && (va - section.section_va).is_multiple_of(8)
            {
                entries.push((va, raw));
            }
            if step == 0 {
                break;
            }
            at += step;
        }
    }
    Ok((format, entries))
}

impl MachOContext {
    /// Parse a Mach-O binary and extract all metadata needed for instrumentation.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 32 {
            bail!("file too short for Mach-O header ({} bytes)", data.len());
        }

        // Determine endianness and bitness from magic
        let magic = u32::from_le_bytes(data[0..4].try_into().expect("slice is 4 bytes"));
        let (is_64bit, is_big_endian) = match magic {
            MH_MAGIC_64 => (true, false),
            MH_CIGAM_64 => (true, true),
            0xFEEDFACE => (false, false),
            0xCEFAEDFE => (false, true),
            _ => bail!("not a Mach-O binary (magic: 0x{:08x})", magic),
        };

        if !is_64bit {
            bail!("32-bit Mach-O not supported (only 64-bit)");
        }
        if is_big_endian {
            bail!("big-endian Mach-O not supported");
        }

        // Parse mach_header_64 (32 bytes)
        let cputype = u32::from_le_bytes(data[4..8].try_into().expect("slice is 4 bytes"));
        let _cpusubtype = u32::from_le_bytes(data[8..12].try_into().expect("slice is 4 bytes"));
        let filetype = u32::from_le_bytes(data[12..16].try_into().expect("slice is 4 bytes"));
        let ncmds = u32::from_le_bytes(data[16..20].try_into().expect("slice is 4 bytes"));
        let sizeofcmds = u32::from_le_bytes(data[20..24].try_into().expect("slice is 4 bytes"));
        let _flags = u32::from_le_bytes(data[24..28].try_into().expect("slice is 4 bytes"));
        // reserved at 28..32

        let header_size: usize = 32; // sizeof(mach_header_64)
        let ncmds_offset = 16u64;
        let sizeofcmds_offset = 20u64;

        // A program, a library and a bundle (a plug-in) run in a process, which is where
        // the code that a rewrite adds can run. Mach-O is also the format of files that do
        // not: an object file was only refused for what it lacks, and a kernel extension
        // has everything a library has.
        let other = match filetype {
            MH_EXECUTE | MH_DYLIB | MH_BUNDLE => None,
            1 => Some("an object file, which is not linked yet"),
            4 => Some("a core dump"),
            5 => Some("a firmware image"),
            7 => Some("a dynamic linker"),
            9 => Some("a library stub, which has no code"),
            10 => Some("a file of debug symbols"),
            11 => Some("a kernel extension"),
            12 => Some("a kernel collection"),
            _ => Some("neither a program nor a library"),
        };
        if let Some(other) = other {
            bail!(
                "this Mach-O file is {other} (file type {filetype} in its header). What a \
                 rewrite can work on is a program, a library or a bundle: something that \
                 runs in a process"
            );
        }
        let is_dylib = filetype == MH_DYLIB || filetype == MH_BUNDLE;

        // The load commands lie between the header and `lc_area_end`, inside the file.
        let lc_area_end = usize::try_from(sizeofcmds)
            .ok()
            .and_then(|n| header_size.checked_add(n))
            .filter(|&end| end <= data.len())
            .with_context(|| {
                format!(
                    "load commands (sizeofcmds {sizeofcmds}) extend past the end of the file ({} bytes)",
                    data.len()
                )
            })?;

        // Iterate load commands
        let mut offset = header_size;

        let mut text_section: Option<TextSection> = None;
        let mut text_segment_vmaddr: u64 = 0;
        let mut segments: Vec<MachOSegment> = Vec::new();
        let mut stubs_ranges: Vec<StubRange> = Vec::new();
        let mut highest_va_end: u64 = 0;
        let mut func_symbols: Vec<u64> = Vec::new();
        let mut entry_point: u64 = 0;
        let mut first_section_offset: u64 = u64::MAX;

        let mut lc_main_entryoff_offset: Option<u64> = None;
        let mut lc_unixthread_pc_offset: Option<u64> = None;
        let mut code_signature_lc_offset: Option<u64> = None;
        let mut code_signature_lc_size: u32 = 0;
        let mut linkedit_segment_offset: Option<u64> = None;
        let mut linkedit_vmaddr: u64 = 0;
        let mut linkedit_fileoff: u64 = 0;
        let mut linkedit_filesize: u64 = 0;
        let mut mod_init_func_section: Option<ModInitFuncInfo> = None;
        let mut init_offsets_section: Option<InitOffsetsInfo> = None;
        let mut mod_init_func_pointers: Vec<u64> = Vec::new();
        let mut init_sections: Vec<InitSectionRange> = Vec::new();

        let mut symtab_offset: u32 = 0;
        let mut symtab_nsyms: u32 = 0;
        let mut strtab_offset: u32 = 0;
        let mut _strtab_size: u32 = 0;

        let mut chained_fixups_lc_offset: Option<u64> = None;
        let mut chained_fixups_dataoff: u32 = 0;
        let mut chained_fixups_datasize: u32 = 0;

        // Track dylib ordinals (1-based): ordinal 1 = first LC_LOAD_DYLIB
        let mut dylib_ordinal: u32 = 0;
        let mut libsystem_ordinal: u32 = 1; // default: assume libSystem is first

        for index in 0..ncmds {
            if offset + 8 > lc_area_end {
                bail!(
                    "load command {index} of {ncmds} starts at {offset}, outside the load command area (sizeofcmds {sizeofcmds})"
                );
            }
            let cmd = u32::from_le_bytes(
                data[offset..offset + 4]
                    .try_into()
                    .expect("slice is 4 bytes"),
            );
            let cmdsize = u32::from_le_bytes(
                data[offset + 4..offset + 8]
                    .try_into()
                    .expect("slice is 4 bytes"),
            );

            if cmdsize < 8 || offset + cmdsize as usize > lc_area_end {
                bail!(
                    "load command {index} (cmd 0x{cmd:x}) at {offset} has size {cmdsize}, which does not fit in the load command area (sizeofcmds {sizeofcmds})"
                );
            }

            match cmd {
                LC_SEGMENT_64 => {
                    if cmdsize < 72 {
                        bail!(
                            "load command {index} (LC_SEGMENT_64) has size {cmdsize}, less than the 72 bytes of a segment command"
                        );
                    }
                    // Parse LC_SEGMENT_64
                    let segname_bytes = &data[offset + 8..offset + 24];
                    let segname = std::str::from_utf8(
                        &segname_bytes[..segname_bytes.iter().position(|&b| b == 0).unwrap_or(16)],
                    )
                    .unwrap_or("")
                    .to_string();

                    let vmaddr = u64::from_le_bytes(
                        data[offset + 24..offset + 32]
                            .try_into()
                            .expect("slice is 8 bytes"),
                    );
                    let vmsize = u64::from_le_bytes(
                        data[offset + 32..offset + 40]
                            .try_into()
                            .expect("slice is 8 bytes"),
                    );
                    let fileoff = u64::from_le_bytes(
                        data[offset + 40..offset + 48]
                            .try_into()
                            .expect("slice is 8 bytes"),
                    );
                    let filesize = u64::from_le_bytes(
                        data[offset + 48..offset + 56]
                            .try_into()
                            .expect("slice is 8 bytes"),
                    );
                    let nsects = u32::from_le_bytes(
                        data[offset + 64..offset + 68]
                            .try_into()
                            .expect("slice is 4 bytes"),
                    );

                    check_segment(&segname, vmaddr, vmsize, fileoff, filesize, data.len())?;
                    let sections_end = (nsects as usize)
                        .checked_mul(80)
                        .and_then(|n| n.checked_add(72));
                    if sections_end.is_none_or(|end| end > cmdsize as usize) {
                        bail!(
                            "segment {segname}: {nsects} sections do not fit in its load command (size {cmdsize})"
                        );
                    }

                    let va_end = vmaddr + vmsize;
                    if va_end > highest_va_end {
                        highest_va_end = va_end;
                    }

                    if segname == "__TEXT" {
                        text_segment_vmaddr = vmaddr;
                    }

                    if segname == "__LINKEDIT" {
                        linkedit_segment_offset = Some(offset as u64);
                        linkedit_vmaddr = vmaddr;
                        linkedit_fileoff = fileoff;
                        linkedit_filesize = filesize;
                    }

                    segments.push(MachOSegment {
                        name: segname.clone(),
                        vmaddr,
                        vmsize,
                        fileoff,
                        filesize,
                    });

                    // Parse sections within this segment
                    let mut sect_off = offset + 72; // past LC_SEGMENT_64 header
                    for _ in 0..nsects {
                        // `nsects` sections fit in the command, which fits in the file.
                        let sectname_bytes = &data[sect_off..sect_off + 16];
                        let sectname = std::str::from_utf8(
                            &sectname_bytes
                                [..sectname_bytes.iter().position(|&b| b == 0).unwrap_or(16)],
                        )
                        .unwrap_or("")
                        .to_string();

                        let seg_of_sect_bytes = &data[sect_off + 16..sect_off + 32];
                        let seg_of_sect = std::str::from_utf8(
                            &seg_of_sect_bytes
                                [..seg_of_sect_bytes.iter().position(|&b| b == 0).unwrap_or(16)],
                        )
                        .unwrap_or("")
                        .to_string();

                        let sect_addr = u64::from_le_bytes(
                            data[sect_off + 32..sect_off + 40]
                                .try_into()
                                .expect("slice is 8 bytes"),
                        );
                        let sect_size = u64::from_le_bytes(
                            data[sect_off + 40..sect_off + 48]
                                .try_into()
                                .expect("slice is 8 bytes"),
                        );
                        let sect_offset = u32::from_le_bytes(
                            data[sect_off + 48..sect_off + 52]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        );
                        let sect_flags = u32::from_le_bytes(
                            data[sect_off + 64..sect_off + 68]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        );

                        // A section lies inside its segment, and (unless it is zero-filled)
                        // inside the file. Later address and offset arithmetic relies on it.
                        // The sections of a segment that is not mapped (no size in
                        // memory) are nowhere in memory: their addresses mean nothing.
                        let inside_segment = sect_addr >= vmaddr
                            && sect_addr
                                .checked_add(sect_size)
                                .is_some_and(|end| end <= vmaddr + vmsize);
                        if !inside_segment && vmsize != 0 {
                            bail!(
                                "section {seg_of_sect},{sectname}: address range 0x{sect_addr:x} + 0x{sect_size:x} is outside its segment {segname}"
                            );
                        }
                        let zero_filled = matches!(
                            sect_flags & 0xFF,
                            S_ZEROFILL | S_GB_ZEROFILL | S_THREAD_LOCAL_ZEROFILL
                        );
                        if !zero_filled
                            && sect_offset != 0
                            && u64::from(sect_offset)
                                .checked_add(sect_size)
                                .is_none_or(|end| end > data.len() as u64)
                        {
                            bail!(
                                "section {seg_of_sect},{sectname}: file range 0x{sect_offset:x} + 0x{sect_size:x} extends past the end of the file ({} bytes)",
                                data.len()
                            );
                        }

                        // Track first section file offset for LC space calculation
                        if sect_offset > 0 && (sect_offset as u64) < first_section_offset {
                            first_section_offset = sect_offset as u64;
                        }

                        // __TEXT,__text
                        if seg_of_sect == "__TEXT" && sectname == "__text" {
                            // The loader maps the segment, and what runs at an address
                            // are the bytes the segment has there. The rewrite patches
                            // the bytes the section header points at: they have to be
                            // the same ones, or a program that runs is rewritten into
                            // one that does not. (Offset 0 is refused further down.)
                            if !inside_segment {
                                bail!(
                                    "section {seg_of_sect},{sectname}: its segment {segname} has no size in memory, so the code is not loaded"
                                );
                            }
                            let in_segment = fileoff.checked_add(sect_addr - vmaddr);
                            let in_file_part = u64::from(sect_offset)
                                .checked_add(sect_size)
                                .is_some_and(|end| end <= fileoff.saturating_add(filesize));
                            if sect_offset != 0
                                && (in_segment != Some(u64::from(sect_offset)) || !in_file_part)
                            {
                                bail!(
                                    "section {seg_of_sect},{sectname}: its header puts address 0x{sect_addr:x} (0x{sect_size:x} bytes) at file offset 0x{sect_offset:x}, but its segment {segname} (file offset 0x{fileoff:x}, 0x{filesize:x} bytes, address 0x{vmaddr:x}) does not have those bytes of the file there. The loader goes by the segment"
                                );
                            }
                            text_section = Some(TextSection {
                                va: sect_addr,
                                offset: sect_offset as u64,
                                size: sect_size,
                            });
                        }

                        // Stub sections to exclude from instrumentation
                        if sectname == "__stubs"
                            || sectname == "__stub_helper"
                            || sectname == "__auth_stubs"
                        {
                            stubs_ranges.push(StubRange {
                                va: sect_addr,
                                size: sect_size,
                            });
                        }

                        // __DATA,__mod_init_func (S_MOD_INIT_FUNC_POINTERS = 0x09)
                        if sectname == "__mod_init_func" {
                            mod_init_func_section = Some(ModInitFuncInfo {
                                section_offset: sect_offset as u64,
                                section_size: sect_size,
                                section_va: sect_addr,
                                first_entry: InitEntryEncoding::Plain,
                            });
                            let first_pointer = mod_init_func_pointers.len();
                            // Read existing init function pointers (64-bit absolute)
                            let ptr_start = sect_offset as usize;
                            let ptr_end = ptr_start.saturating_add(sect_size as usize);
                            if ptr_end <= data.len() {
                                let mut p = ptr_start;
                                while p + 8 <= ptr_end {
                                    let ptr_val = u64::from_le_bytes(
                                        data[p..p + 8].try_into().expect("slice is 8 bytes"),
                                    );
                                    if ptr_val != 0 {
                                        mod_init_func_pointers.push(ptr_val);
                                    }
                                    p += 8;
                                }
                            }
                            // If the file turns out to have chained fixups these are fixups,
                            // not addresses; they are decoded once every command is known.
                            init_sections.push(InitSectionRange {
                                seg_index: segments.len() - 1,
                                section_va: sect_addr,
                                section_offset: sect_offset as u64,
                                section_size: sect_size,
                                pointers: first_pointer..mod_init_func_pointers.len(),
                            });
                        }

                        // __TEXT,__init_offsets (S_INIT_FUNC_OFFSETS = 0x16)
                        // Contains 32-bit offsets from __TEXT segment base.
                        if sectname == "__init_offsets" {
                            init_offsets_section = Some(InitOffsetsInfo {
                                section_offset: sect_offset as u64,
                                section_size: sect_size,
                                section_va: sect_addr,
                                text_segment_vmaddr,
                            });
                            // Read 32-bit offsets, convert to absolute VA
                            let off_start = sect_offset as usize;
                            let off_end = off_start.saturating_add(sect_size as usize);
                            if off_end <= data.len() {
                                let mut p = off_start;
                                while p + 4 <= off_end {
                                    let offset32 = u32::from_le_bytes(
                                        data[p..p + 4].try_into().expect("slice is 4 bytes"),
                                    );
                                    if offset32 != 0 {
                                        let abs_va = text_segment_vmaddr + offset32 as u64;
                                        mod_init_func_pointers.push(abs_va);
                                    }
                                    p += 4;
                                }
                            }
                        }

                        sect_off += 80; // sizeof(section_64)
                    }
                }

                LC_SYMTAB => {
                    if cmdsize >= 24 {
                        symtab_offset = u32::from_le_bytes(
                            data[offset + 8..offset + 12]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        );
                        symtab_nsyms = u32::from_le_bytes(
                            data[offset + 12..offset + 16]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        );
                        strtab_offset = u32::from_le_bytes(
                            data[offset + 16..offset + 20]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        );
                        _strtab_size = u32::from_le_bytes(
                            data[offset + 20..offset + 24]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        );

                        // Both tables lie inside the file, as a loader requires. A symbol
                        // count the file cannot hold would otherwise keep every walk of the
                        // table (ours and goblin's) busy for billions of failed reads.
                        let symbols_end = u64::from(symtab_offset) + u64::from(symtab_nsyms) * 16;
                        let strings_end = u64::from(strtab_offset) + u64::from(_strtab_size);
                        if symbols_end.max(strings_end) > data.len() as u64 {
                            bail!(
                                "LC_SYMTAB: {symtab_nsyms} symbols at {symtab_offset} and {_strtab_size} bytes of strings at {strtab_offset} do not fit in the file ({} bytes)",
                                data.len()
                            );
                        }
                    }
                }

                LC_MAIN => {
                    if cmdsize >= 24 {
                        let entryoff = u64::from_le_bytes(
                            data[offset + 8..offset + 16]
                                .try_into()
                                .expect("slice is 8 bytes"),
                        );
                        // entryoff is relative to __TEXT segment vmaddr; the sum is checked
                        // once all the segments have been seen (below).
                        entry_point = text_segment_vmaddr.saturating_add(entryoff);
                        lc_main_entryoff_offset = Some(offset as u64 + 8);
                    }
                }

                LC_UNIXTHREAD => {
                    // Thread state contains register values; PC is at a format-specific offset.
                    // x86_64: flavor=4, count=42, state starts at offset+16, RIP at state+128 (=offset+144)
                    // ARM64: flavor=6, count=68, state starts at offset+16, PC at state+256 (=offset+272)
                    if cmdsize >= 16 {
                        let flavor = u32::from_le_bytes(
                            data[offset + 8..offset + 12]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        );
                        match cputype {
                            CPU_TYPE_X86_64 => {
                                // x86_THREAD_STATE64: flavor=4
                                if flavor == 4 && cmdsize >= 152 {
                                    // RIP is at offset 16 (state start) + 128 = 144 from LC start
                                    let rip = u64::from_le_bytes(
                                        data[offset + 144..offset + 152]
                                            .try_into()
                                            .expect("slice is 8 bytes"),
                                    );
                                    entry_point = rip;
                                    lc_unixthread_pc_offset = Some(offset as u64 + 144);
                                }
                            }
                            CPU_TYPE_ARM64 => {
                                // ARM_THREAD_STATE64: flavor=6
                                if flavor == 6 && cmdsize >= 280 {
                                    // PC is at offset 16 (state start) + 256 = 272 from LC start
                                    let pc = u64::from_le_bytes(
                                        data[offset + 272..offset + 280]
                                            .try_into()
                                            .expect("slice is 8 bytes"),
                                    );
                                    entry_point = pc;
                                    lc_unixthread_pc_offset = Some(offset as u64 + 272);
                                }
                            }
                            _ => {}
                        }
                    }
                }

                LC_CODE_SIGNATURE => {
                    code_signature_lc_offset = Some(offset as u64);
                    code_signature_lc_size = cmdsize;
                }

                LC_DYLD_CHAINED_FIXUPS => {
                    if cmdsize >= 16 {
                        chained_fixups_lc_offset = Some(offset as u64);
                        chained_fixups_dataoff = u32::from_le_bytes(
                            data[offset + 8..offset + 12]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        );
                        chained_fixups_datasize = u32::from_le_bytes(
                            data[offset + 12..offset + 16]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        );
                    }
                }

                // Count dylib load commands to determine each dylib's 1-based ordinal.
                // dylib_command layout: cmd(4) cmdsize(4) name_offset(4) ...
                // The dylib name is a C string at offset (name_offset) from the LC start.
                LC_LOAD_DYLIB | LC_LOAD_WEAK_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB
                | LC_LOAD_UPWARD_DYLIB => {
                    dylib_ordinal += 1;
                    // dylib_command: name is at offset 8+name_off from LC start (name_off at offset+8)
                    if cmdsize >= 16 {
                        let name_off = u32::from_le_bytes(
                            data[offset + 8..offset + 12]
                                .try_into()
                                .expect("slice is 4 bytes"),
                        ) as usize;
                        let name_start = offset + name_off;
                        if name_start < offset + cmdsize as usize && name_start < data.len() {
                            let name_end = data[name_start..offset + cmdsize as usize]
                                .iter()
                                .position(|&b| b == 0)
                                .map(|p| name_start + p)
                                .unwrap_or(offset + cmdsize as usize);
                            if let Ok(name) = std::str::from_utf8(&data[name_start..name_end]) {
                                // Match libSystem: /usr/lib/libSystem.B.dylib or /usr/lib/libSystem.dylib
                                if name.contains("libSystem") {
                                    libsystem_ordinal = dylib_ordinal;
                                }
                            }
                        }
                    }
                }

                _ => {}
            }

            offset += cmdsize as usize;
        }

        let lc_end_offset = offset as u64;

        // If LC_MAIN was encountered before __TEXT segment, re-calculate entry point
        // (LC_MAIN may appear before LC_SEGMENT_64 for __TEXT in some linker outputs)
        if let Some(entryoff_offset) = lc_main_entryoff_offset {
            let entryoff_file_pos = entryoff_offset as usize;
            if entryoff_file_pos + 8 <= data.len() {
                let entryoff = u64::from_le_bytes(
                    data[entryoff_file_pos..entryoff_file_pos + 8]
                        .try_into()
                        .expect("slice is 8 bytes"),
                );
                entry_point = text_segment_vmaddr
                    .checked_add(entryoff)
                    .with_context(|| format!("LC_MAIN entry offset 0x{entryoff:x} overflows"))?;
            }
        }
        if entry_point >= MAX_USER_VA {
            bail!("entry point 0x{entry_point:x} is outside the user address space");
        }

        let text = text_section.context("no __TEXT,__text section found")?;
        if text.offset == 0 && text.size > 0 {
            bail!("the __TEXT,__text section has no contents in the file (offset 0)");
        }

        // Calculate available LC space
        if first_section_offset == u64::MAX {
            first_section_offset = lc_end_offset;
        }
        let available_lc_space = first_section_offset.saturating_sub(lc_end_offset);

        // Parse symbol table for function addresses
        if symtab_offset > 0 && symtab_nsyms > 0 {
            func_symbols =
                parse_nlist_func_symbols(data, symtab_offset, symtab_nsyms, strtab_offset, &text);
        }

        // The runtime of .NET is known by the names of what it defines, each with the
        // underscore that a C name has here.
        if symbol_names(data).any(|name| {
            name.strip_prefix(b"_")
                .and_then(|name| std::str::from_utf8(name).ok())
                .is_some_and(crate::elf_targets::is_dotnet_runtime_symbol)
        }) {
            bail!(crate::elf_targets::dotnet_runtime_refusal("a Mach-O file"));
        }

        // With chained fixups the entries of __mod_init_func are fixups, not addresses:
        // replace what was read from each section with what its entries resolve to. Back to
        // front, so that the ranges of the sections in front stay valid.
        if chained_fixups_lc_offset.is_some() {
            let blob = (chained_fixups_dataoff as usize)
                .checked_add(chained_fixups_datasize as usize)
                .and_then(|end| data.get(chained_fixups_dataoff as usize..end));
            for (nth, section) in init_sections.iter().enumerate().rev() {
                let (pointers, first_entry) = decode_chained_init_section(
                    data,
                    blob,
                    &segments[section.seg_index],
                    section,
                    text_segment_vmaddr,
                    cputype,
                );
                mod_init_func_pointers.splice(section.pointers.clone(), pointers);
                // `mod_init_func_section` describes the last of them.
                if nth + 1 == init_sections.len()
                    && let Some(info) = mod_init_func_section.as_mut()
                {
                    info.first_entry = first_entry;
                }
            }
        }

        Ok(MachOContext {
            text,
            entry_point,
            func_symbols,
            highest_va_end,
            is_dylib,
            is_64bit,
            segments,
            stubs_ranges,
            header_size,
            lc_end_offset,
            first_section_offset,
            available_lc_space,
            lc_main_entryoff_offset,
            lc_unixthread_pc_offset,
            text_segment_vmaddr,
            mod_init_func_section,
            init_offsets_section,
            mod_init_func_pointers,
            code_signature_lc_offset,
            code_signature_lc_size,
            linkedit_segment_offset,
            linkedit_vmaddr,
            linkedit_fileoff,
            linkedit_filesize,
            ncmds,
            sizeofcmds,
            ncmds_offset,
            sizeofcmds_offset,
            chained_fixups_lc_offset,
            chained_fixups_dataoff,
            chained_fixups_datasize,
            cputype,
            libsystem_ordinal,
        })
    }
}

/// The names in the string table of the symbols (`LC_SYMTAB`) of a 64-bit Mach-O file, as
/// they stand there: a C name has an underscore in front. Nothing when the file has no
/// such table, or when its header or the table does not lie in the file.
pub fn symbol_names(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    symbol_strings(data)
        .unwrap_or(&[])
        .split(|&byte| byte == 0)
        .filter(|name| !name.is_empty())
}

/// The string table that `LC_SYMTAB` names.
fn symbol_strings(data: &[u8]) -> Option<&[u8]> {
    let word = |at: usize| -> Option<u32> {
        let bytes = data.get(at..at.checked_add(4)?)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };
    if word(0)? != MH_MAGIC_64 {
        return None;
    }
    let commands = word(16)?;
    // The commands follow the header of 32 bytes; each says how long it is.
    let mut at = 32usize;
    for _ in 0..commands {
        let (command, size) = (word(at)?, word(at.checked_add(4)?)? as usize);
        if command == LC_SYMTAB {
            let offset = word(at.checked_add(16)?)? as usize;
            let len = word(at.checked_add(20)?)? as usize;
            return data.get(offset..offset.checked_add(len)?);
        }
        if size < 8 {
            return None;
        }
        at = at.checked_add(size)?;
    }
    None
}

/// Parse nlist_64 entries from LC_SYMTAB to extract function symbol addresses.
fn parse_nlist_func_symbols(
    data: &[u8],
    symtab_offset: u32,
    nsyms: u32,
    _strtab_offset: u32,
    text: &TextSection,
) -> Vec<u64> {
    let mut result = Vec::new();
    let nlist_size = 16usize; // sizeof(nlist_64)
    let base = symtab_offset as usize;

    for i in 0..nsyms as usize {
        let off = base + i * nlist_size;
        if off + nlist_size > data.len() {
            break;
        }

        // nlist_64: n_strx(4) n_type(1) n_sect(1) n_desc(2) n_value(8)
        let n_type = data[off + 4];
        let n_value = u64::from_le_bytes(
            data[off + 8..off + 16]
                .try_into()
                .expect("slice is 8 bytes"),
        );

        // N_TYPE mask: 0x0E. N_SECT = 0x0E means symbol is defined in a section.
        // N_EXT (0x01) = external symbol.
        let n_type_masked = n_type & 0x0E;
        if n_type_masked == 0x0E && n_value > 0 {
            // Symbol defined in a section — check if it's in __text
            if n_value >= text.va && n_value < text.va + text.size {
                result.push(n_value);
            }
        }
    }

    result.sort_unstable();
    result.dedup();
    result
}

/// Map a virtual address to a file offset using Mach-O segment layout.
pub fn va_to_file_offset_macho(va: u64, ctx: &MachOContext) -> Option<usize> {
    // Quick path: VA in __text
    if va >= ctx.text.va && va < ctx.text.va + ctx.text.size {
        return Some((ctx.text.offset + (va - ctx.text.va)) as usize);
    }

    for seg in &ctx.segments {
        if seg.filesize > 0 && va >= seg.vmaddr && va < seg.vmaddr + seg.filesize {
            return Some((seg.fileoff + (va - seg.vmaddr)) as usize);
        }
    }
    None
}

/// All allocator function names we intercept (Mach-O variant).
/// Same targets as the ELF side, but Mach-O symbols have a leading underscore.
const MACHO_ALLOC_TARGETS: &[(&str, &str)] = &[
    ("_malloc", "malloc"),
    ("_free", "free"),
    ("_calloc", "calloc"),
    ("_realloc", "realloc"),
    ("_memalign", "memalign"),
    ("_aligned_alloc", "aligned_alloc"),
    ("_posix_memalign", "posix_memalign"),
    // jemalloc extended API
    ("_mallocx", "mallocx"),
    ("_sdallocx", "sdallocx"),
    ("_rallocx", "rallocx"),
    // jemalloc prefixed variants
    ("_je_malloc", "malloc"),
    ("_je_free", "free"),
    ("_je_calloc", "calloc"),
    ("_je_realloc", "realloc"),
    ("_je_memalign", "memalign"),
    ("_je_mallocx", "mallocx"),
    ("_je_sdallocx", "sdallocx"),
    ("_je_rallocx", "rallocx"),
];

/// Discover allocator functions in a Mach-O binary for heap sanitiser interception.
///
/// Scans the LC_SYMTAB nlist entries for function symbols matching allocator names.
/// Returns `AllocatorSymbols` with `FuncEntry` kind (direct function patching).
///
/// Mach-O symbols have a leading underscore (`_malloc`), which is stripped to produce
/// the canonical name used as key in `AllocatorSymbols::entries`.
pub fn find_allocator_symbols_macho(
    ctx: &MachOContext,
    data: &[u8],
) -> crate::elf::AllocatorSymbols {
    use crate::elf::{AllocEntry, AllocEntryKind, AllocatorSymbols};

    let mut syms = AllocatorSymbols::default();

    // We need to re-parse LC_SYMTAB to get string table access.
    // Walk load commands to find LC_SYMTAB.
    let header_size = 32usize; // sizeof(mach_header_64)
    let ncmds = u32::from_le_bytes(
        data.get(16..20)
            .and_then(|s| s.try_into().ok())
            .unwrap_or([0; 4]),
    );

    let mut symtab_off: u32 = 0;
    let mut symtab_nsyms: u32 = 0;
    let mut strtab_off: u32 = 0;
    let mut strtab_sz: u32 = 0;

    let mut offset = header_size;
    for _ in 0..ncmds {
        if offset + 8 > data.len() {
            break;
        }
        let cmd = u32::from_le_bytes(
            data[offset..offset + 4]
                .try_into()
                .expect("slice is 4 bytes"),
        );
        let cmdsize = u32::from_le_bytes(
            data[offset + 4..offset + 8]
                .try_into()
                .expect("slice is 4 bytes"),
        );
        if cmdsize < 8 || offset + cmdsize as usize > data.len() {
            break;
        }

        if cmd == 0x02 /* LC_SYMTAB */ && cmdsize >= 24 {
            symtab_off = u32::from_le_bytes(
                data[offset + 8..offset + 12]
                    .try_into()
                    .expect("slice is 4 bytes"),
            );
            symtab_nsyms = u32::from_le_bytes(
                data[offset + 12..offset + 16]
                    .try_into()
                    .expect("slice is 4 bytes"),
            );
            strtab_off = u32::from_le_bytes(
                data[offset + 16..offset + 20]
                    .try_into()
                    .expect("slice is 4 bytes"),
            );
            strtab_sz = u32::from_le_bytes(
                data[offset + 20..offset + 24]
                    .try_into()
                    .expect("slice is 4 bytes"),
            );
            break;
        }
        offset += cmdsize as usize;
    }

    if symtab_off == 0 || symtab_nsyms == 0 || strtab_off == 0 {
        tracing::debug!("find_allocator_symbols_macho: no LC_SYMTAB found");
        return syms;
    }

    let strtab_end = strtab_off as usize + strtab_sz as usize;
    if strtab_end > data.len() {
        tracing::warn!("find_allocator_symbols_macho: strtab extends beyond file");
        return syms;
    }

    let nlist_size = 16usize; // sizeof(nlist_64)
    let base = symtab_off as usize;

    for i in 0..symtab_nsyms as usize {
        let off = base + i * nlist_size;
        if off + nlist_size > data.len() {
            break;
        }

        // nlist_64: n_strx(4) n_type(1) n_sect(1) n_desc(2) n_value(8)
        let n_strx = u32::from_le_bytes(data[off..off + 4].try_into().expect("slice is 4 bytes"));
        let n_type = data[off + 4];
        let n_value = u64::from_le_bytes(
            data[off + 8..off + 16]
                .try_into()
                .expect("slice is 8 bytes"),
        );

        // N_SECT (0x0E) means defined in a section; skip undefined/external-only symbols.
        let n_type_masked = n_type & 0x0E;
        if n_type_masked != 0x0E || n_value == 0 {
            continue;
        }

        // Resolve symbol name from string table.
        // The name lies in the string table (an index past its end names nothing).
        let str_off = strtab_off as usize + n_strx as usize;
        let Some(name_area) = data.get(str_off..strtab_end) else {
            continue;
        };
        let name_len = name_area
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_area.len());
        let name = match std::str::from_utf8(&name_area[..name_len]) {
            Ok(s) => s,
            Err(_) => continue,
        };

        // Match against known allocator targets.
        let canonical = match MACHO_ALLOC_TARGETS
            .iter()
            .find(|&&(macho_name, _)| macho_name == name)
        {
            Some(&(_, canonical)) => canonical,
            None => continue,
        };

        // Convert VA to file offset.
        if let Some(file_off) = va_to_file_offset_macho(n_value, ctx) {
            syms.entries.entry(canonical).or_insert(AllocEntry {
                patch_offset: file_off as u64,
                patch_va: n_value,
                kind: AllocEntryKind::FuncEntry,
            });
        }
    }

    syms
}

/// Check if an address falls within a stub section.
pub fn is_in_stubs(addr: u64, ctx: &MachOContext) -> bool {
    for stub in &ctx.stubs_ranges {
        if addr >= stub.va && addr < stub.va + stub.size {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid Mach-O 64-bit x86_64 binary for testing.
    fn build_minimal_macho() -> Vec<u8> {
        let mut data = vec![0u8; 4096];

        // mach_header_64
        data[0..4].copy_from_slice(&MH_MAGIC_64.to_le_bytes()); // magic
        data[4..8].copy_from_slice(&CPU_TYPE_X86_64.to_le_bytes()); // cputype
        data[8..12].copy_from_slice(&0x03u32.to_le_bytes()); // cpusubtype (CPU_SUBTYPE_ALL)
        data[12..16].copy_from_slice(&0x02u32.to_le_bytes()); // filetype: MH_EXECUTE
        data[16..20].copy_from_slice(&2u32.to_le_bytes()); // ncmds = 2
        // sizeofcmds will be filled after building LCs
        // flags at 24..28 = 0
        // reserved at 28..32 = 0

        let header_size = 32usize;
        let mut lc_offset = header_size;

        // LC_SEGMENT_64 for __TEXT (contains __text section)
        let _text_seg_start = lc_offset;
        let text_lc_size = 72 + 80; // segment + 1 section
        data[lc_offset..lc_offset + 4].copy_from_slice(&LC_SEGMENT_64.to_le_bytes());
        data[lc_offset + 4..lc_offset + 8].copy_from_slice(&(text_lc_size as u32).to_le_bytes());
        // segname = "__TEXT"
        data[lc_offset + 8..lc_offset + 14].copy_from_slice(b"__TEXT");
        // vmaddr = 0x100000000
        data[lc_offset + 24..lc_offset + 32].copy_from_slice(&0x100000000u64.to_le_bytes());
        // vmsize = 0x1000
        data[lc_offset + 32..lc_offset + 40].copy_from_slice(&0x1000u64.to_le_bytes());
        // fileoff = 0
        data[lc_offset + 40..lc_offset + 48].copy_from_slice(&0u64.to_le_bytes());
        // filesize = 0x1000
        data[lc_offset + 48..lc_offset + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        // maxprot = 7 (RWX)
        data[lc_offset + 56..lc_offset + 60].copy_from_slice(&7u32.to_le_bytes());
        // initprot = 5 (RX)
        data[lc_offset + 60..lc_offset + 64].copy_from_slice(&5u32.to_le_bytes());
        // nsects = 1
        data[lc_offset + 64..lc_offset + 68].copy_from_slice(&1u32.to_le_bytes());
        // flags = 0
        data[lc_offset + 68..lc_offset + 72].copy_from_slice(&0u32.to_le_bytes());

        // section_64: __text
        let sect_off = lc_offset + 72;
        data[sect_off..sect_off + 6].copy_from_slice(b"__text");
        data[sect_off + 16..sect_off + 22].copy_from_slice(b"__TEXT");
        // addr = 0x100000800
        data[sect_off + 32..sect_off + 40].copy_from_slice(&0x100000800u64.to_le_bytes());
        // size = 0x100
        data[sect_off + 40..sect_off + 48].copy_from_slice(&0x100u64.to_le_bytes());
        // offset = 0x800
        data[sect_off + 48..sect_off + 52].copy_from_slice(&0x800u32.to_le_bytes());

        lc_offset += text_lc_size;

        // LC_MAIN
        let main_lc_size = 24u32;
        data[lc_offset..lc_offset + 4].copy_from_slice(&LC_MAIN.to_le_bytes());
        data[lc_offset + 4..lc_offset + 8].copy_from_slice(&main_lc_size.to_le_bytes());
        // entryoff = 0x800 (relative to __TEXT vmaddr)
        data[lc_offset + 8..lc_offset + 16].copy_from_slice(&0x800u64.to_le_bytes());

        lc_offset += main_lc_size as usize;

        // Update sizeofcmds
        let sizeofcmds = (lc_offset - header_size) as u32;
        data[20..24].copy_from_slice(&sizeofcmds.to_le_bytes());

        // Put some x86_64 instructions at offset 0x800 (NOP sled + RET)
        let text_file_off = 0x800;
        for i in 0..0xFFusize {
            data[text_file_off + i] = 0x90; // NOP
        }
        data[text_file_off + 0xFF] = 0xC3; // RET

        data
    }

    #[test]
    fn test_parse_minimal_macho() {
        let data = build_minimal_macho();
        let ctx = MachOContext::parse(&data).expect("failed to parse minimal Mach-O");

        assert_eq!(ctx.text.va, 0x100000800);
        assert_eq!(ctx.text.offset, 0x800);
        assert_eq!(ctx.text.size, 0x100);
        assert_eq!(ctx.entry_point, 0x100000800);
        assert_eq!(ctx.text_segment_vmaddr, 0x100000000);
        assert!(!ctx.is_dylib);
        assert!(ctx.is_64bit);
        assert_eq!(ctx.ncmds, 2);
        assert!(ctx.lc_main_entryoff_offset.is_some());
        assert_eq!(ctx.highest_va_end, 0x100001000);
    }

    #[test]
    fn test_va_to_file_offset() {
        let data = build_minimal_macho();
        let ctx = MachOContext::parse(&data).expect("failed to parse minimal Mach-O");

        // VA in __text section
        let off = va_to_file_offset_macho(0x100000800, &ctx);
        assert_eq!(off, Some(0x800));

        let off = va_to_file_offset_macho(0x100000850, &ctx);
        assert_eq!(off, Some(0x850));

        // VA outside any segment
        let off = va_to_file_offset_macho(0xDEADBEEF, &ctx);
        assert_eq!(off, None);
    }

    #[test]
    fn test_stub_range_detection() {
        let ctx = MachOContext {
            text: TextSection {
                va: 0x1000,
                offset: 0x1000,
                size: 0x100,
            },
            entry_point: 0x1000,
            func_symbols: vec![],
            highest_va_end: 0x2000,
            is_dylib: false,
            is_64bit: true,
            segments: vec![],
            stubs_ranges: vec![
                StubRange {
                    va: 0x1500,
                    size: 0x20,
                },
                StubRange {
                    va: 0x1600,
                    size: 0x30,
                },
            ],
            header_size: 32,
            lc_end_offset: 200,
            first_section_offset: 4096,
            available_lc_space: 3896,
            lc_main_entryoff_offset: None,
            lc_unixthread_pc_offset: None,
            text_segment_vmaddr: 0x1000,
            mod_init_func_section: None,
            init_offsets_section: None,
            mod_init_func_pointers: vec![],
            code_signature_lc_offset: None,
            code_signature_lc_size: 0,
            linkedit_segment_offset: None,
            linkedit_vmaddr: 0,
            linkedit_fileoff: 0,
            linkedit_filesize: 0,
            chained_fixups_lc_offset: None,
            chained_fixups_dataoff: 0,
            chained_fixups_datasize: 0,
            ncmds: 1,
            sizeofcmds: 100,
            ncmds_offset: 16,
            sizeofcmds_offset: 20,
            cputype: 0x01000007, // CPU_TYPE_X86_64
            libsystem_ordinal: 1,
        };

        assert!(is_in_stubs(0x1500, &ctx));
        assert!(is_in_stubs(0x1510, &ctx));
        assert!(!is_in_stubs(0x1520, &ctx)); // past first range
        assert!(is_in_stubs(0x1600, &ctx));
        assert!(!is_in_stubs(0x1000, &ctx)); // not in stubs
    }

    #[test]
    fn test_available_lc_space() {
        let data = build_minimal_macho();
        let ctx = MachOContext::parse(&data).expect("failed to parse minimal Mach-O");

        // first_section_offset = 0x800 (__text), lc_end = header + sizeofcmds
        // available = 0x800 - lc_end
        assert!(ctx.available_lc_space > 0);
        assert!(
            ctx.available_lc_space >= 72,
            "should have room for at least one LC_SEGMENT_64"
        );
    }

    /// Parse `data` after `damage` has changed it, and return the error text.
    fn parse_error(damage: impl FnOnce(&mut Vec<u8>)) -> String {
        let mut data = build_minimal_macho();
        damage(&mut data);
        format!(
            "{:#}",
            MachOContext::parse(&data).expect_err("the damaged file must be refused")
        )
    }

    // Offsets in `build_minimal_macho`: the __TEXT command at 32 (segment fields at +24, the
    // section at +72), LC_MAIN at 184.
    const SEGMENT: usize = 32;
    const SECTION: usize = SEGMENT + 72;
    const MAIN_AT: usize = SEGMENT + 152;

    fn put_u32(data: &mut [u8], at: usize, value: u32) {
        data[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u64(data: &mut [u8], at: usize, value: u64) {
        data[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn test_hostile_load_command_area_is_refused() {
        // sizeofcmds reaches past the end of the file.
        let e = parse_error(|d| put_u32(d, 20, 0xFFFF_FFF8));
        assert!(e.contains("extend past the end of the file"), "{e}");
        // More commands than sizeofcmds holds.
        let e = parse_error(|d| put_u32(d, 16, 3));
        assert!(e.contains("outside the load command area"), "{e}");
        // A command that runs past the area, and one that is too small to be one.
        let e = parse_error(|d| put_u32(d, SEGMENT + 4, 0x1000));
        assert!(e.contains("does not fit in the load command area"), "{e}");
        let e = parse_error(|d| put_u32(d, MAIN_AT + 4, 4));
        assert!(e.contains("does not fit in the load command area"), "{e}");
        // A segment command too small for its sections.
        let e = parse_error(|d| put_u32(d, SEGMENT + 4, 72));
        assert!(e.contains("sections do not fit"), "{e}");
    }

    #[test]
    fn test_hostile_segments_and_sections_are_refused() {
        // Outside the user address space, wrapping around it, or beyond the end of the file.
        let e = parse_error(|d| put_u64(d, SEGMENT + 24, 0xFFFF_FFFF_FFFF_F000));
        assert!(e.contains("outside the user address space"), "{e}");
        let e = parse_error(|d| put_u64(d, SEGMENT + 32, u64::MAX));
        assert!(e.contains("outside the user address space"), "{e}");
        let e = parse_error(|d| put_u64(d, SEGMENT + 48, 0x10_0000));
        assert!(
            e.contains("larger than its size in memory") || e.contains("past the end of the file"),
            "{e}"
        );
        let e = parse_error(|d| put_u64(d, SEGMENT + 40, 0x800));
        assert!(e.contains("extends past the end of the file"), "{e}");
        // A section that leaves its segment, wraps around, or reaches beyond the file.
        let e = parse_error(|d| put_u64(d, SECTION + 32, 0x1_0000_1000));
        assert!(e.contains("outside its segment"), "{e}");
        let e = parse_error(|d| put_u64(d, SECTION + 40, u64::MAX));
        assert!(e.contains("outside its segment"), "{e}");
        let e = parse_error(|d| put_u32(d, SECTION + 48, 0xFFFF_FF00));
        assert!(e.contains("past the end of the file"), "{e}");
        // The code of the program cannot be the header.
        let e = parse_error(|d| put_u32(d, SECTION + 48, 0));
        assert!(e.contains("no contents in the file"), "{e}");
        // Nor can it be in a segment that is not mapped.
        let e = parse_error(|d| put_u64(d, SEGMENT + 32, 0));
        assert!(e.contains("so the code is not loaded"), "{e}");
        // The header of the code and its segment have to mean the same bytes of the file:
        // the loader runs what the segment has at an address.
        let good = build_minimal_macho();
        let offset = u32::from_le_bytes(good[SECTION + 48..SECTION + 52].try_into().unwrap());
        for wrong in [offset + 4, offset - 4, offset + 0x10] {
            let e = parse_error(|d| put_u32(d, SECTION + 48, wrong));
            assert!(
                e.contains("The loader goes by the segment"),
                "{wrong:#x}: {e}"
            );
        }
    }

    /// A segment that is not mapped (no size in memory) can have contents in the file: the
    /// Go linker builds `__DWARF` that way. One that is mapped cannot have more in the file
    /// than in memory.
    #[test]
    fn a_segment_that_is_not_mapped_may_have_contents_in_the_file() {
        check_segment("__DWARF", 0x1_001a_0000, 0, 0x1000, 0x800, 0x2000).unwrap();
        let e = check_segment("__DATA", 0x1_001a_0000, 0x400, 0x1000, 0x800, 0x2000).unwrap_err();
        assert!(
            e.to_string().contains("larger than its size in memory"),
            "{e}"
        );
        // What it has in the file still has to be in the file.
        let e = check_segment("__DWARF", 0x1_001a_0000, 0, 0x1000, 0x1800, 0x2000).unwrap_err();
        assert!(e.to_string().contains("past the end of the file"), "{e}");
    }

    #[test]
    fn test_hostile_entry_point_is_refused() {
        // __TEXT is at 0x100000000, so this sum wraps around.
        let e = parse_error(|d| put_u64(d, MAIN_AT + 8, u64::MAX - 0x10));
        assert!(e.contains("overflows"), "{e}");
        let e = parse_error(|d| put_u64(d, MAIN_AT + 8, 1 << 47));
        assert!(e.contains("outside the user address space"), "{e}");
    }

    #[test]
    fn test_hostile_symbol_table_is_refused() {
        // A symbol count the file cannot hold used to keep every walk of the table busy for
        // billions of failed reads.
        // Add an LC_SYMTAB right behind LC_MAIN.
        let symtab = |d: &mut Vec<u8>, nsyms: u32, stroff: u32, strsize: u32| {
            let at = MAIN_AT + 24;
            d[at..at + 4].copy_from_slice(&LC_SYMTAB.to_le_bytes());
            d[at + 4..at + 8].copy_from_slice(&24u32.to_le_bytes());
            put_u32(d, at + 8, 0x900);
            put_u32(d, at + 12, nsyms);
            put_u32(d, at + 16, stroff);
            put_u32(d, at + 20, strsize);
            put_u32(d, 16, 3);
            put_u32(d, 20, (at + 24 - 32) as u32);
        };
        let e = parse_error(|d| symtab(d, 0x7FFF_FFFF, 0xA00, 16));
        assert!(e.contains("do not fit in the file"), "{e}");
        let e = parse_error(|d| symtab(d, 4, 0xFFFF_FFF0, 0x100));
        assert!(e.contains("do not fit in the file"), "{e}");
        // A table that fits is fine.
        let mut data = build_minimal_macho();
        symtab(&mut data, 4, 0xA00, 16);
        MachOContext::parse(&data).expect("a symbol table inside the file is accepted");
    }

    /// `next` of a chained fixup, at its place.
    fn next(n: u64) -> u64 {
        n << 51
    }

    #[test]
    fn test_chained_rebase_of_the_generic_formats() {
        let base = 0x1_0000_0000u64;
        // DYLD_CHAINED_PTR_64 (2): the 36-bit target is an address. The reserved bits (44 to
        // 50) and `next` stay as they are.
        let raw = 0x1_0000_05B8 | (0x55 << 44) | next(0xABC);
        assert_eq!(chained_rebase_address(raw, 2, base).unwrap(), 0x1_0000_05B8);
        assert_eq!(
            retarget_chained_rebase(raw, 2, 0x1_0000_8010, base).unwrap(),
            0x1_0000_8010 | (0x55 << 44) | next(0xABC)
        );
        // DYLD_CHAINED_PTR_64_OFFSET (6): the same bits hold an offset from the image base.
        let raw = 0x5B8 | next(2);
        assert_eq!(chained_rebase_address(raw, 6, base).unwrap(), 0x1_0000_05B8);
        assert_eq!(
            retarget_chained_rebase(raw, 6, 0x1_0000_8010, base).unwrap(),
            0x8010 | next(2)
        );
        // The last fixup of a page has no `next`; the entry stays the last.
        assert_eq!(
            retarget_chained_rebase(0x5B8, 6, 0x1_0000_8010, base).unwrap(),
            0x8010
        );
    }

    #[test]
    fn test_chained_rebase_of_the_arm64e_formats() {
        let base = 0x1_0000_0000u64;
        for format in [1u16, 9, 12] {
            // Plain rebase: target:43 high8:8 next:11 bind:1 auth:1. An address in format
            // 1, an offset from the image base in 9 and 12.
            let (stored, moved) = if format == 1 {
                (0x1_0000_05B8, 0x1_0000_8010)
            } else {
                (0x5B8, 0x8010)
            };
            let raw = stored | next(0x7FF);
            assert_eq!(
                chained_rebase_address(raw, format, base).unwrap(),
                0x1_0000_05B8,
                "format {format}"
            );
            assert_eq!(
                retarget_chained_rebase(raw, format, 0x1_0000_8010, base).unwrap(),
                moved | next(0x7FF),
                "format {format}"
            );

            // Authenticated rebase: target:32 diversity:16 addrDiv:1 key:2 next:11 bind:1
            // auth:1. Always an offset; how the pointer is signed is kept.
            let signing = (0xBEEFu64 << 32) | (1 << 48) | (2 << 49);
            let raw = 0x5B8 | signing | next(3) | (1 << 63);
            assert_eq!(
                chained_rebase_address(raw, format, base).unwrap(),
                0x1_0000_05B8,
                "format {format}, authenticated"
            );
            assert_eq!(
                retarget_chained_rebase(raw, format, 0x1_0000_8010, base).unwrap(),
                0x8010 | signing | next(3) | (1 << 63),
                "format {format}, authenticated"
            );
        }
    }

    #[test]
    fn test_chained_fixups_that_are_not_rebases_are_refused() {
        let base = 0x1_0000_0000u64;
        // Binds: bit 63 in the generic formats, bit 62 in the arm64e ones (authenticated
        // or not).
        for (format, raw) in [
            (2u16, 1u64 << 63),
            (6, (1 << 63) | 5),
            (1, 1 << 62),
            (9, (1 << 62) | (1 << 63)),
            (12, 1 << 62),
        ] {
            for error in [
                chained_rebase_address(raw, format, base).unwrap_err(),
                retarget_chained_rebase(raw, format, base + 0x8010, base).unwrap_err(),
            ] {
                assert!(
                    format!("{error:#}").contains("bind"),
                    "format {format}: {error:#}"
                );
            }
        }
        // 32-bit pointers, the kernel and firmware formats, and numbers that do not exist.
        for format in [0u16, 3, 4, 5, 7, 8, 10, 11, 13, 14, 0xFFFF] {
            for error in [
                chained_rebase_address(0x5B8, format, base).unwrap_err(),
                retarget_chained_rebase(0x5B8, format, base + 0x8010, base).unwrap_err(),
            ] {
                assert!(
                    format!("{error:#}").contains("pointer format"),
                    "format {format}: {error:#}"
                );
            }
        }
        // A tagged pointer (high8) is not the address of code.
        for (format, shift) in [(2u16, 36), (6, 36), (1, 43), (9, 43), (12, 43)] {
            let error = chained_rebase_address(0x5B8 | (0x80 << shift), format, base).unwrap_err();
            assert!(
                format!("{error:#}").contains("top byte"),
                "format {format}: {error:#}"
            );
        }
    }

    #[test]
    fn test_chained_rebase_target_that_does_not_fit_is_refused() {
        let base = 0x1_0000_0000u64;
        let fits = |raw: u64, format: u16, target: u64| {
            retarget_chained_rebase(raw, format, target, base).map_err(|e| format!("{e:#}"))
        };
        // 36 bits of address (format 2) or of offset (format 6).
        assert!(fits(0, 2, (1 << 36) - 1).is_ok());
        assert!(fits(0, 2, 1 << 36).unwrap_err().contains("36-bit"));
        assert!(fits(0, 6, base + (1 << 36) - 1).is_ok());
        assert!(fits(0, 6, base + (1 << 36)).unwrap_err().contains("36-bit"));
        // 43 bits in the arm64e formats, 32 bits of offset when authenticated.
        assert!(fits(0, 1, (1 << 43) - 1).is_ok());
        assert!(fits(0, 1, 1 << 43).unwrap_err().contains("43-bit"));
        assert!(fits(0, 9, base + (1 << 43)).unwrap_err().contains("43-bit"));
        let auth = 1u64 << 63;
        for format in [1u16, 9, 12] {
            assert!(fits(auth, format, base + 0xFFFF_FFFF).is_ok());
            assert!(
                fits(auth, format, base + (1 << 32))
                    .unwrap_err()
                    .contains("32-bit")
            );
        }
        // An offset cannot name an address below the image.
        for (raw, format) in [(0u64, 6u16), (0, 9), (0, 12), (auth, 1)] {
            assert!(
                fits(raw, format, base - 8)
                    .unwrap_err()
                    .contains("below the start of the image"),
                "format {format}"
            );
        }
    }

    #[test]
    fn test_reject_32bit() {
        let mut data = vec![0u8; 64];
        data[0..4].copy_from_slice(&0xFEEDFACEu32.to_le_bytes()); // 32-bit LE
        let result = MachOContext::parse(&data);
        assert!(result.is_err());
    }
}
