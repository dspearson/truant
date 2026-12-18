//! Mach-O basic block discovery for x86_64.
//!
//! The block builder is the one the ELF builder uses ([`crate::x86_blocks`]): a linear
//! sweep that records every address other code can enter, jump tables read from the image,
//! and the rule that a patch window must not contain such an address. This module supplies
//! what is specific to Mach-O:
//!
//! * where the code is (`__TEXT,__text`), and the segments, to read the image by address,
//! * the places that can be entered other than by falling through: the entry point,
//!   symbols, `LC_FUNCTION_STARTS` (the linker's own list of function boundaries, present
//!   even when the binary is stripped), the initialiser pointers, and code pointers stored
//!   in the data segments,
//! * the `LC_DATA_IN_CODE` regions, which hold data and must not be patched,
//! * whether the code may contain absolute addresses (executables built without `MH_PIE`).
//!
//! Every read is bounds checked and malformed data means "no information", so that a
//! hostile file can cost a block but never a panic.

use std::collections::BTreeSet;

use anyhow::Result;
use iced_x86::{Decoder, DecoderOptions};

use crate::disasm::{CodeFacts, DisassemblyResult};
use crate::macho::{MachOContext, MachOSegment};
use crate::ranges::Ranges;
use crate::x86_blocks::{self, ImageView, TextRegion};

/// `MH_PIE` in the flags of the Mach-O header: the image is loaded at a random slide, so
/// its code cannot hold absolute addresses of itself.
const MH_PIE: u32 = 0x0020_0000;
const LC_FUNCTION_STARTS: u32 = 0x26;
const LC_DATA_IN_CODE: u32 = 0x29;
/// The target of a chained rebase pointer: its low 36 bits are an address, or an offset
/// from the image base.
const CHAINED_TARGET_MASK: u64 = (1 << 36) - 1;

/// The mapped image of a Mach-O file, for reading data by virtual address.
pub struct MachoImage<'a> {
    data: &'a [u8],
    segments: &'a [MachOSegment],
}

impl<'a> MachoImage<'a> {
    pub fn new(ctx: &'a MachOContext, data: &'a [u8]) -> Self {
        Self {
            data,
            segments: &ctx.segments,
        }
    }
}

impl ImageView for MachoImage<'_> {
    fn slice_from(&self, va: u64) -> Option<&[u8]> {
        for seg in self.segments {
            if va >= seg.vmaddr && va - seg.vmaddr < seg.filesize {
                let start = usize::try_from(seg.fileoff.checked_add(va - seg.vmaddr)?).ok()?;
                let end = usize::try_from(seg.fileoff.checked_add(seg.filesize)?)
                    .ok()?
                    .min(self.data.len());
                return self.data.get(start..end);
            }
        }
        None
    }
}

/// What was found besides the instruction stream.
#[derive(Default)]
struct MachoHints {
    /// Addresses in the text that may be entered indirectly.
    seeds: BTreeSet<u64>,
    /// Known function entry points, for sizing tainted functions and module ranges.
    function_starts: BTreeSet<u64>,
    /// Ranges of the text that hold data and must not be patched.
    data_regions: Vec<(u64, u64)>,
    stats: HintStats,
}

#[derive(Default, Debug)]
struct HintStats {
    symbols: usize,
    function_starts: usize,
    init_pointers: usize,
    data_pointers: usize,
    data_regions: usize,
}

/// `size` bytes of the file at `offset`, if they are all there.
fn file_range(data: &[u8], offset: u64, size: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(usize::try_from(size).ok()?)?;
    data.get(start..end)
}

/// The contents of the first `linkedit_data_command` of kind `wanted` (its `dataoff` and
/// `datasize` name a blob in `__LINKEDIT`).
fn linkedit_blob<'a>(ctx: &MachOContext, data: &'a [u8], wanted: u32) -> Option<&'a [u8]> {
    let area_end = usize::try_from(ctx.lc_end_offset).ok()?.min(data.len());
    let mut at = ctx.header_size;
    for _ in 0..ctx.ncmds {
        let head = data.get(at..at.checked_add(8)?)?;
        let cmd = u32::from_le_bytes(head[0..4].try_into().ok()?);
        let size = u32::from_le_bytes(head[4..8].try_into().ok()?) as usize;
        if size < 8 || at.checked_add(size)? > area_end {
            return None;
        }
        if cmd == wanted && size >= 16 {
            let off = u32::from_le_bytes(data.get(at + 8..at + 12)?.try_into().ok()?);
            let len = u32::from_le_bytes(data.get(at + 12..at + 16)?.try_into().ok()?);
            return file_range(data, u64::from(off), u64::from(len));
        }
        at += size;
    }
    None
}

/// Decode the contents of `LC_FUNCTION_STARTS`: ULEB128 deltas, the first one from the
/// start of `__TEXT` (`base`), ended by a zero.
fn decode_function_starts(blob: &[u8], base: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let mut address = base;
    let mut pos = 0;
    while pos < blob.len() {
        let mut delta = 0u64;
        let mut shift = 0u32;
        loop {
            let Some(&byte) = blob.get(pos) else {
                return out;
            };
            pos += 1;
            if shift < 64 {
                delta |= u64::from(byte & 0x7F) << shift;
            }
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
            if shift > 70 {
                return out;
            }
        }
        if delta == 0 {
            break;
        }
        match address.checked_add(delta) {
            Some(next) => address = next,
            None => break,
        }
        out.push(address);
    }
    out
}

/// The parts of the text that `LC_DATA_IN_CODE` declares to be data, as address ranges.
/// On arm64 these are above all the jump tables of `switch` statements, which the compiler
/// puts right behind the function that uses them.
pub(crate) fn data_in_code(ctx: &MachOContext, data: &[u8], text: &TextRegion) -> Vec<(u64, u64)> {
    let Some(blob) = linkedit_blob(ctx, data, LC_DATA_IN_CODE) else {
        return Vec::new();
    };
    // data_in_code_entry { offset: u32 (from the start of __TEXT), length: u16, kind: u16 }
    blob.as_chunks::<8>()
        .0
        .iter()
        .filter_map(|entry| {
            let offset = u64::from(u32::from_le_bytes(entry[0..4].try_into().expect("4 bytes")));
            let length = u64::from(u16::from_le_bytes(entry[4..6].try_into().expect("2 bytes")));
            let start = ctx.text_segment_vmaddr.saturating_add(offset);
            let end = start.saturating_add(length);
            (length > 0 && start < text.end() && end > text.va).then_some((start, end))
        })
        .collect()
}

/// Gather the places in the text that are entered other than by falling through, and the
/// parts of it that are data.
fn collect_hints(ctx: &MachOContext, data: &[u8], text: &TextRegion) -> MachoHints {
    let mut hints = MachoHints::default();
    let add_seed = |hints: &mut MachoHints, va: u64| text.contains(va) && hints.seeds.insert(va);

    // The entry point.
    add_seed(&mut hints, ctx.entry_point);

    // The linker's list of functions: exact, and there when the symbols are stripped.
    if let Some(blob) = linkedit_blob(ctx, data, LC_FUNCTION_STARTS) {
        for va in decode_function_starts(blob, ctx.text_segment_vmaddr) {
            if text.contains(va) {
                hints.function_starts.insert(va);
                if add_seed(&mut hints, va) {
                    hints.stats.function_starts += 1;
                }
            }
        }
    }

    // Symbols. Without the linker's list they stand in for it.
    let symbols_name_functions = hints.function_starts.is_empty();
    for &va in &ctx.func_symbols {
        if symbols_name_functions && text.contains(va) {
            hints.function_starts.insert(va);
        }
        if add_seed(&mut hints, va) {
            hints.stats.symbols += 1;
        }
    }

    // Initialisers are called by dyld.
    for &va in &ctx.mod_init_func_pointers {
        if text.contains(va) {
            hints.function_starts.insert(va);
        }
        if add_seed(&mut hints, va) {
            hints.stats.init_pointers += 1;
        }
    }

    // Data embedded in the text (jump tables of assembly sources, constants): never code.
    hints.data_regions = data_in_code(ctx, data, text);
    hints.stats.data_regions = hints.data_regions.len();

    // Code pointers stored in the data: function pointers, vtables, method lists. With
    // chained fixups a rebase pointer holds its target in the low 36 bits, as an address
    // or as an offset from the image base; both readings are taken, since a seed that is
    // not an entry only costs a block.
    let chained = ctx.chained_fixups_lc_offset.is_some();
    for seg in ctx
        .segments
        .iter()
        .filter(|s| s.name != "__TEXT" && s.name != "__LINKEDIT")
    {
        let Some(bytes) = file_range(data, seg.fileoff, seg.filesize) else {
            continue;
        };
        for word in bytes.as_chunks::<8>().0 {
            let value = u64::from_le_bytes(*word);
            let mut found = add_seed(&mut hints, value);
            if chained {
                let target = value & CHAINED_TARGET_MASK;
                found |= add_seed(&mut hints, target);
                found |= add_seed(&mut hints, ctx.text_segment_vmaddr.wrapping_add(target));
            }
            if found {
                hints.stats.data_pointers += 1;
            }
        }
    }

    hints
}

/// Detect basic blocks in the __text section of a Mach-O binary.
///
/// A block is only reported if no other code can branch into the five bytes that will be
/// overwritten. Besides direct branches, the entry point, symbols, function starts,
/// initialisers, code pointers in the data, addresses the code itself takes and jump table
/// entries are treated as entry points. Functions with an indirect jump whose table cannot
/// be found only get single-instruction patches. See [`crate::x86_blocks`].
///
/// When `instrument_modules` is `Some(names)`, only blocks within functions whose symbol
/// name contains any of the given substrings are reported. The filter applies to the output
/// only; safety decisions always use the whole text. Fails if no symbols match (to avoid
/// silently returning zero blocks).
pub fn find_basic_blocks_macho(
    ctx: &MachOContext,
    data: &[u8],
    instrument_modules: &Option<Vec<String>>,
) -> Result<DisassemblyResult> {
    let text = &ctx.text;
    let range = match (usize::try_from(text.offset), usize::try_from(text.size)) {
        (Ok(start), Ok(len)) => start
            .checked_add(len)
            .filter(|&end| end <= data.len())
            .map(|end| (start, len, end)),
        _ => None,
    };
    let Some((text_start, text_len, text_end)) = range else {
        anyhow::bail!(
            "__text extends beyond file: offset {} + size {} > file size {}",
            text.offset,
            text.size,
            data.len()
        );
    };

    let code = &data[text_start..text_end];
    let region = TextRegion {
        va: text.va,
        file_offset: text_start,
        size: text_len,
    };

    let image = MachoImage::new(ctx, data);
    let hints = collect_hints(ctx, data, &region);

    let swept = x86_blocks::sweep(code, text.va, 64, &hints.seeds);

    // Non-PIE code can take absolute addresses as immediates.
    let flags = data
        .get(24..28)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")));
    let absolute_addresses = !ctx.is_dylib && flags & MH_PIE == 0;
    let taken = x86_blocks::code_pointer_targets(&swept.instructions, &region, absolute_addresses);
    let mut entries = swept.entries.clone();
    entries.extend(taken.iter().copied());
    // (A place whose address the code takes is come to with values that are not known,
    // like one that the file says is entered: the walk back from a jump to the table it
    // is made from ends there.)
    let entered: BTreeSet<u64> = hints.seeds.union(&taken).copied().collect();
    let tables = x86_blocks::resolve_jump_tables(&swept, &entered, &region, &image, &[]);
    entries.extend(tables.targets.iter().copied());
    let named_by_nothing = swept.named_by_nothing(&entered, &tables);
    let tainted = x86_blocks::tainted_ranges(
        &tables.unresolved,
        &hints.function_starts,
        &region,
        &x86_blocks::Parts {
            sweep: &swept,
            referenced: None,
            named: &[],
            cases: &[],
            certain: None,
            elsewhere: &[],
            from_elsewhere: &x86_blocks::FromOtherCode::default(),
        },
    );

    // A block ends at any entry or boundary.
    let mut leaders = entries.clone();
    leaders.extend(swept.boundaries.iter().copied());

    // Stubs are not application code, and data in the text is not code at all.
    let mut excluded: Vec<(u64, u64)> = ctx
        .stubs_ranges
        .iter()
        .map(|s| (s.va, s.va.saturating_add(s.size)))
        .chain(hints.data_regions.iter().copied())
        .chain(tables.in_text.iter().copied())
        .collect();
    // The builtins of V8 have to work wherever they lie: V8 runs them from a second
    // mapping when it cannot have its code range near them (see `v8_builtins`).
    let builtins = crate::v8_builtins::in_text(data, region.file_offset, region.size, region.va);
    excluded.extend(builtins.iter().copied());
    crate::v8_builtins::report(&builtins);
    // Nor is what the code reads as data out of its own text code, whatever it decodes
    // as. (What a builtin reads is in the builtins.)
    let mut read_as_data = x86_blocks::read_as_data(&swept.instructions, &region, &builtins);
    // And what the code reads through an address of the text that it took: a table that
    // hand-written code keeps beside the routine which uses it, and that the file does
    // not list as data in code. Where such a table ends is not known: nothing is patched
    // from there to the end of its function.
    let through =
        x86_blocks::read_through_an_address(&swept.instructions, &region, absolute_addresses);
    read_as_data.extend(through.iter().map(|&place| {
        let next_function = hints.function_starts.range(place + 1..).next();
        (
            place,
            next_function.map_or(region.end(), |&next| next.min(region.end())),
        )
    }));
    read_as_data.sort_unstable();
    read_as_data.dedup();
    excluded.extend(read_as_data.iter().copied());
    crate::disasm::report_read_as_data(&read_as_data);

    let allowed = match instrument_modules {
        Some(modules) => Some(Ranges::new(module_ranges(
            data,
            modules,
            &hints.function_starts,
            &region,
        )?)),
        None => None,
    };
    let keep = |va: u64| allowed.as_ref().is_none_or(|ranges| ranges.contains(va));

    // The Go runtime turns a fault on a nil pointer into a panic the program can recover
    // from, and for that it looks up the address of the faulting instruction. So does the
    // runtime of a .NET program compiled ahead of time, for a fault in one of its helpers.
    let faults_in_place = crate::detect::knows_faults_by_address(data);

    let mut result = x86_blocks::emit_blocks(
        &x86_blocks::EmitInput {
            text: &region,
            code,
            bitness: 64,
            excluded: &excluded,
            tainted: &tainted,
            keep: allowed.is_some().then_some(&keep),
            faults_in_place,
            // Whatever the sweep decodes is taken for code here.
            reached: None,
            entered: Some(x86_blocks::Entered {
                places: &entries,
                by_padding_alone: &named_by_nothing,
            }),
        },
        &swept,
        &leaders,
    );
    x86_blocks::report_behind_traps(result.behind_traps);
    // A second look at the plan: the code is followed from the functions that the file
    // names, and a patch that does not agree with where its instructions begin and end is
    // withdrawn.
    let mut named_starts = hints.function_starts.clone();
    if region.contains(ctx.entry_point) {
        named_starts.insert(ctx.entry_point);
    }
    crate::x86_descent::withdraw_what_disagrees(&mut result, code, region.va, 64, &named_starts);

    tracing::info!(
        "found {} instrumentable basic blocks ({} entry points; {} jump-table targets, \
         {} functions with unresolved indirect jumps, {} undecodable gaps) (Mach-O)",
        result.blocks.len(),
        leaders.len(),
        tables.targets.len(),
        tainted.len(),
        swept.gaps.len(),
    );
    tracing::debug!("entry-point sources: {:?}", hints.stats);

    result.facts = Some(CodeFacts {
        text_start: region.va,
        text_end: region.end(),
        entries,
        instruction_starts: swept.instructions.iter().map(|i| i.ip()).collect(),
        function_starts: hints.function_starts,
        tainted,
        restartable: Vec::new(),
        cancellable: Vec::new(),
        relocated: Vec::new(),
        replicated: builtins,
        fenced: Vec::new(),
        read_as_data,
        probes: BTreeSet::new(),
        traps: x86_blocks::trap_runs(&swept.instructions),
    });
    Ok(result)
}

/// The known function entry points of a Mach-O text: the linker's list (`LC_FUNCTION_STARTS`),
/// or the symbols when there is none, and the initialisers. For the AArch64 block finder,
/// which applies the same function-name filter.
#[cfg(feature = "aarch64")]
pub(crate) fn function_starts(ctx: &MachOContext, data: &[u8], text: &TextRegion) -> BTreeSet<u64> {
    collect_hints(ctx, data, text).function_starts
}

/// Address ranges of the functions whose symbol name contains any of `modules`: what
/// `--instrument-modules` selects in a Mach-O file, whatever the machine. A Mach-O symbol
/// has no size, so a function runs to the next known function start.
pub(crate) fn module_ranges(
    data: &[u8],
    modules: &[String],
    function_starts: &BTreeSet<u64>,
    text: &TextRegion,
) -> Result<Vec<(u64, u64)>> {
    let macho = goblin::mach::MachO::parse(data, 0)
        .map_err(|e| anyhow::anyhow!("goblin Mach-O parse failed: {}", e))?;

    let mut ranges: Vec<(u64, u64)> = Vec::new();
    if let Some(ref symbols) = macho.symbols {
        for (name, nlist) in symbols.iter().flatten() {
            // N_SECT type with non-zero value
            if (nlist.n_type & 0x0E) == 0x0E
                && nlist.n_value > 0
                && modules.iter().any(|m| name.contains(m.as_str()))
            {
                let end = function_starts
                    .range(nlist.n_value.saturating_add(1)..)
                    .next()
                    .copied()
                    .unwrap_or_else(|| text.end());
                ranges.push((nlist.n_value, end));
            }
        }
    }

    if ranges.is_empty() {
        anyhow::bail!(
            "--instrument-modules filter matched 0 symbols for modules {:?}; \
             check module names match Mach-O symbol table (use `nm <binary>` to list symbols)",
            modules
        );
    }
    tracing::info!(
        "--instrument-modules: {} symbols matched for {:?} (Mach-O)",
        ranges.len(),
        modules,
    );
    Ok(ranges)
}

/// Extract displaced bytes at a given VA for Mach-O binaries.
pub fn extract_displaced_bytes_macho(
    data: &[u8],
    ctx: &MachOContext,
    va: u64,
    min_bytes: usize,
) -> Result<(Vec<u8>, usize)> {
    let text = &ctx.text;
    if va < text.va || va >= text.va + text.size {
        anyhow::bail!(
            "address 0x{:x} is outside __text (0x{:x}..0x{:x})",
            va,
            text.va,
            text.va + text.size,
        );
    }

    let offset_in_text = (va - text.va) as usize;
    let text_start = text.offset as usize;
    let file_offset = text_start + offset_in_text;
    let remaining = text.size as usize - offset_in_text;
    let slice = &data[file_offset..file_offset + remaining];

    let mut decoder = Decoder::with_ip(64, slice, va, DecoderOptions::NONE);
    let mut total = 0usize;

    while decoder.can_decode() && total < min_bytes {
        let instr = decoder.decode();
        if instr.is_invalid() {
            anyhow::bail!(
                "invalid instruction at 0x{:x} while extracting displaced bytes",
                va + total as u64,
            );
        }
        total += instr.len();
    }

    if total < min_bytes {
        anyhow::bail!(
            "only {} bytes of valid instructions at 0x{:x}, need {}",
            total,
            va,
            min_bytes,
        );
    }

    Ok((data[file_offset..file_offset + total].to_vec(), total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn function_starts_are_decoded_from_the_start_of_text() {
        // 0x1000 from the base, then +0x20, +0x1, ended by a zero (and padding).
        let blob = [0x80, 0x20, 0x20, 0x01, 0x00, 0x00];
        assert_eq!(
            decode_function_starts(&blob, 0x1_0000_0000),
            vec![0x1_0000_1000, 0x1_0000_1020, 0x1_0000_1021]
        );
    }

    #[test]
    fn function_starts_stop_at_damage_instead_of_failing() {
        // A delta that runs off the end of the blob, an overlong one, and one that wraps.
        assert_eq!(decode_function_starts(&[0x10, 0x80], 0), vec![0x10]);
        assert_eq!(decode_function_starts(&[0xFF; 20], 0), Vec::<u64>::new());
        let wrapping = [
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x10, 0x00,
        ];
        assert_eq!(decode_function_starts(&wrapping, 1), Vec::<u64>::new());
        assert_eq!(decode_function_starts(&[], 0), Vec::<u64>::new());
    }

    #[test]
    fn file_ranges_do_not_wrap() {
        let data = [0u8; 16];
        assert_eq!(file_range(&data, 4, 8).map(<[u8]>::len), Some(8));
        assert!(file_range(&data, 8, 9).is_none());
        assert!(file_range(&data, u64::MAX, 2).is_none());
        assert!(file_range(&data, 2, u64::MAX).is_none());
    }
}
