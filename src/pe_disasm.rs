//! PE-aware basic block detection for x86 and x86_64.
//!
//! Decoding, leader discovery and the rules for a safe patch window are shared with the
//! ELF and Mach-O builders ([`crate::x86_blocks`]): a linear sweep that resynchronises after
//! undecodable bytes, entry points taken from branch targets and from addresses the code
//! itself takes, and windows that never hold a call that cannot be relocated. This module
//! adds what is specific to PE:
//!
//! * the **seeds**: the entry point, exports, the function table in `.pdata`, and every
//!   pointer-sized value in the image that points into the code (vtables, CRT init tables,
//!   function pointers, absolute jump table entries);
//! * data embedded in `.text` (MinGW's constructor lists, for example), which must never
//!   be patched.
//!
//! Supports both PE32 (32-bit) and PE32+ (64-bit) via `PeContext.is_64bit`.

use anyhow::{Result, bail};
use iced_x86::{Decoder, DecoderOptions, Mnemonic};
use std::collections::BTreeSet;

use crate::disasm::{CodeFacts, DisassemblyResult, SkipReason};
use crate::pe::{PeContext, va_to_file_offset_pe};
use crate::x86_blocks::{self, EmitInput, TextRegion};

/// What the PE headers and tables say about where code can be entered.
#[derive(Default)]
struct PeHints {
    /// Addresses in the text that may be entered indirectly.
    seeds: BTreeSet<u64>,
    /// Known function entry points.
    function_starts: BTreeSet<u64>,
}

/// True if `va` lies in a data-in-text range.
fn is_in_data_range(va: u64, ranges: &[(u64, u64)]) -> bool {
    ranges
        .iter()
        .any(|&(start, size)| va >= start && va < start.saturating_add(size))
}

/// True if `bytes` decode to nothing but `nop` and `int3`: the padding compilers put between
/// functions.
fn is_padding(bytes: &[u8], bitness: u32) -> bool {
    let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() || !matches!(instr.mnemonic(), Mnemonic::Nop | Mnemonic::Int3) {
            return false;
        }
    }
    true
}

/// Gather the entry points that the instruction stream does not show.
fn collect_hints(ctx: &PeContext, data: &[u8], text: &TextRegion) -> PeHints {
    let mut hints = PeHints::default();

    if text.contains(ctx.entry_point) {
        hints.seeds.insert(ctx.entry_point);
        hints.function_starts.insert(ctx.entry_point);
    }

    // Exports and the function table in .pdata (RUNTIME_FUNCTION entries) name function
    // starts. Seeding them stops a patch from displacing code across a function boundary.
    for &va in ctx.func_symbols.iter().chain(&ctx.pdata_functions) {
        if text.contains(va) {
            hints.seeds.insert(va);
            hints.function_starts.insert(va);
        }
    }

    // Scan ALL sections (including .text) for pointers into the code. This catches indirect
    // call targets (CRT init tables, vtables, function pointer arrays, absolute jump
    // tables) that are not visible as direct branches. Every byte offset is tried because
    // function pointers can also be unaligned immediates in x86 instructions.
    let ptr_size = if ctx.is_64bit { 8 } else { 4 };
    let text_end = text.end();
    for section in &ctx.sections {
        let Some(start) = usize::try_from(section.raw_offset).ok() else {
            continue;
        };
        let Some(end) = usize::try_from(section.raw_size)
            .ok()
            .and_then(|n| start.checked_add(n))
        else {
            continue;
        };
        if start >= data.len() || end > data.len() {
            continue;
        }
        for window in data[start..end].windows(ptr_size) {
            let ptr_val = if ctx.is_64bit {
                u64::from_le_bytes(window.try_into().expect("8 bytes"))
            } else {
                u64::from(u32::from_le_bytes(window.try_into().expect("4 bytes")))
            };
            if ptr_val >= text.va
                && ptr_val < text_end
                && !is_in_data_range(ptr_val, &ctx.text_data_ranges)
            {
                hints.seeds.insert(ptr_val);
            }
        }
    }

    hints
}

/// Detect basic blocks in the .text section of a PE binary.
///
/// `instrument_modules` is not used for PE: every block is a candidate.
pub fn find_basic_blocks_pe(
    ctx: &PeContext,
    data: &[u8],
    _instrument_modules: &Option<Vec<String>>,
) -> Result<DisassemblyResult> {
    let text = &ctx.text;
    let span = usize::try_from(text.offset)
        .ok()
        .zip(usize::try_from(text.size).ok())
        .and_then(|(start, len)| Some((start, len, start.checked_add(len)?)))
        .filter(|&(_, _, end)| end <= data.len());
    let Some((text_start, text_len, text_end)) = span else {
        bail!(
            ".text extends beyond file: offset {} + size {} > file size {}",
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
    let bitness = if ctx.is_64bit { 64 } else { 32 };

    let hints = collect_hints(ctx, data, &region);
    let swept = x86_blocks::sweep(code, text.va, bitness, &hints.seeds);

    // Code can take absolute addresses as immediates: the image is not position independent
    // once its relocations are gone, and PE32 code never was.
    let mut entries = swept.entries.clone();
    entries.extend(x86_blocks::code_pointer_targets(
        &swept.instructions,
        &region,
        true,
    ));

    // A block ends at any entry or boundary.
    let mut leaders = entries.clone();
    leaders.extend(swept.boundaries.iter().copied());

    // Data embedded in .text must never be patched.
    let excluded: Vec<(u64, u64)> = ctx
        .text_data_ranges
        .iter()
        .map(|&(start, size)| (start, start.saturating_add(size)))
        .collect();

    let mut result = x86_blocks::emit_blocks(
        &EmitInput {
            text: &region,
            code,
            bitness,
            excluded: &excluded,
            tainted: &[],
            keep: None,
        },
        &swept,
        &leaders,
    );

    for &va in &leaders {
        if is_in_data_range(va, &ctx.text_data_ranges) && swept.is_instruction_start(va) {
            result.skipped.push((va, SkipReason::DataInText));
        }
    }

    // A window of zero bytes is data (null-terminated pointer arrays such as __DTOR_LIST__
    // decode as `add [rax], al`), not code. This catches data in the text of stripped
    // binaries, where there are no COFF symbols to say so. A window of nothing but NOPs or
    // `int3` is the alignment padding between functions.
    let mut dropped = Vec::new();
    result.blocks.retain(|b| {
        let reason = if b.displaced_bytes.iter().all(|&byte| byte == 0) {
            Some(SkipReason::DataInText)
        } else if is_padding(&b.displaced_bytes, bitness) {
            Some(SkipReason::AlignmentNop)
        } else {
            None
        };
        if let Some(reason) = reason {
            dropped.push((b.va, reason));
        }
        reason.is_none()
    });
    result.skipped.extend(dropped);

    tracing::info!(
        "found {} instrumentable basic blocks ({} entry points, {} undecodable gaps)",
        result.blocks.len(),
        leaders.len(),
        swept.gaps.len(),
    );

    result.facts = Some(CodeFacts {
        text_start: region.va,
        text_end: region.end(),
        entries,
        instruction_starts: swept.instructions.iter().map(|i| i.ip()).collect(),
        function_starts: hints.function_starts,
        tainted: Vec::new(),
    });
    Ok(result)
}

/// Extract displaced bytes at a given VA for hook patching.
pub fn extract_displaced_bytes_pe(
    data: &[u8],
    ctx: &PeContext,
    va: u64,
    min_bytes: usize,
) -> Result<(Vec<u8>, usize)> {
    let file_offset = va_to_file_offset_pe(va, ctx)
        .ok_or_else(|| anyhow::anyhow!("VA 0x{:x} has no file mapping in PE", va))?;

    if file_offset
        .checked_add(min_bytes)
        .is_none_or(|end| end > data.len())
    {
        bail!(
            "VA 0x{:x} too close to end of file for {} displaced bytes",
            va,
            min_bytes,
        );
    }

    let remaining = &data[file_offset..std::cmp::min(file_offset + 15, data.len())];
    let bitness = if ctx.is_64bit { 64 } else { 32 };
    let mut dec = Decoder::with_ip(bitness, remaining, va, DecoderOptions::NONE);
    let mut total_len = 0usize;
    let mut displaced = Vec::new();

    while total_len < min_bytes && dec.can_decode() {
        let instr = dec.decode();
        if instr.is_invalid() {
            bail!("invalid instruction at VA 0x{:x} offset +{}", va, total_len);
        }
        let instr_len = instr.len();
        let start = file_offset + total_len;
        let end = start + instr_len;
        if end > data.len() {
            break;
        }
        displaced.extend_from_slice(&data[start..end]);
        total_len += instr_len;
    }

    if total_len < min_bytes {
        bail!(
            "could not extract {} displaced bytes at VA 0x{:x} (got {})",
            min_bytes,
            va,
            total_len,
        );
    }

    Ok((displaced, total_len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe::{PeSection, TextSection};

    const IMAGE_BASE: u64 = 0x40_0000;
    const TEXT_VA: u64 = IMAGE_BASE + 0x1000;
    const TEXT_OFFSET: usize = 0x200;

    /// A PE32 context and file image whose `.text` holds exactly `code`.
    fn synthetic(code: &[u8], data_ranges: Vec<(u64, u64)>) -> (PeContext, Vec<u8>) {
        let mut data = vec![0u8; TEXT_OFFSET];
        data.extend_from_slice(code);
        let size = code.len() as u64;
        let ctx = PeContext {
            text: TextSection {
                va: TEXT_VA,
                offset: TEXT_OFFSET as u64,
                size,
            },
            entry_point: TEXT_VA,
            func_symbols: vec![],
            pdata_functions: vec![],
            highest_va_end: TEXT_VA + size,
            is_dll: false,
            is_64bit: false,
            image_base: IMAGE_BASE,
            section_alignment: 0x1000,
            file_alignment: 0x200,
            size_of_image: 0x3000,
            size_of_headers: 0x200,
            number_of_sections: 1,
            sections: vec![PeSection {
                name: ".text".to_string(),
                virtual_address: TEXT_VA,
                virtual_size: size,
                raw_offset: TEXT_OFFSET as u64,
                raw_size: size,
                characteristics: 0x6000_0020,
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
            text_data_ranges: data_ranges,
        };
        (ctx, data)
    }

    fn blocks(code: &[u8], data_ranges: Vec<(u64, u64)>) -> DisassemblyResult {
        let (ctx, data) = synthetic(code, data_ranges);
        find_basic_blocks_pe(&ctx, &data, &None).expect("block detection")
    }

    fn starts(result: &DisassemblyResult) -> Vec<u64> {
        result.blocks.iter().map(|b| b.va).collect()
    }

    #[test]
    fn a_pointer_into_the_middle_of_an_instruction_does_not_start_a_block() {
        // mov ebx, 0x401004 ; the immediate looks like a pointer to the last byte of this very
        // instruction. Then `lea eax, [ebp+0]` (6 bytes), `ret`, and padding. Such a value
        // appears by chance in data, and decoding from the middle of an instruction gives
        // plausible-looking code.
        let mut code = vec![0xBB, 0x04, 0x10, 0x40, 0x00];
        code.extend_from_slice(&[0x8D, 0x85, 0x00, 0x00, 0x00, 0x00, 0xC3]);
        code.extend_from_slice(&[0x90; 8]);
        let result = blocks(&code, vec![]);
        let facts = result.facts.as_ref().expect("facts");
        for b in &result.blocks {
            assert!(
                facts.is_instruction_start(b.va),
                "block at {:#x} starts in the middle of an instruction",
                b.va
            );
        }
        assert!(
            !starts(&result).contains(&(TEXT_VA + 4)),
            "patching there would cut `mov ebx, imm32` in half"
        );
        // The instruction that holds the "pointer" is not patched either: something could
        // branch to its last byte.
        assert!(!starts(&result).contains(&TEXT_VA));
    }

    #[test]
    fn data_ranges_in_the_text_are_never_blocks() {
        // push ebp; mov ebp, esp; sub esp, 0x10; ret -- twice, the second copy declared data.
        let func = [0x55, 0x89, 0xE5, 0x83, 0xEC, 0x10, 0xC3];
        let mut code = Vec::new();
        code.extend_from_slice(&func);
        code.extend_from_slice(&[0xCC; 9]);
        let second = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&func);
        code.extend_from_slice(&[0xCC; 9]);

        let plain = blocks(&code, vec![]);
        assert!(starts(&plain).contains(&second));

        let with_data = blocks(&code, vec![(second, func.len() as u64)]);
        assert!(!starts(&with_data).contains(&second));
        assert!(
            with_data
                .skipped
                .iter()
                .any(|&(va, why)| va == second && matches!(why, SkipReason::DataInText))
        );
        // The code before the data is still instrumented.
        assert!(starts(&with_data).contains(&TEXT_VA));
    }

    #[test]
    fn alignment_padding_and_zero_fill_are_not_blocks() {
        let mut code = vec![0xC3];
        code.extend_from_slice(&[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00]); // nopw 0(%eax,%eax)
        code.extend_from_slice(&[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00]); // nopl 0(%eax)
        code.extend_from_slice(&[0xCC; 6]);
        code.extend_from_slice(&[0x00; 8]);
        let result = blocks(&code, vec![]);
        assert!(
            result.blocks.is_empty(),
            "padding got blocks: {:?}",
            starts(&result)
        );
    }

    #[test]
    fn undecodable_bytes_do_not_hide_the_code_after_them() {
        // A function, a run that does not decode, then a function the export table names.
        // Decoding must pick up again at the second function.
        let mut code = vec![0x55, 0x89, 0xE5, 0x83, 0xEC, 0x10, 0xC3];
        code.extend_from_slice(&[0x0F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]); // not instructions
        let second = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0x55, 0x89, 0xE5, 0x83, 0xEC, 0x20, 0xC3]);
        let (mut ctx, data) = synthetic(&code, vec![]);
        ctx.func_symbols.push(second);
        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        assert!(
            starts(&result).contains(&second),
            "blocks: {:?}",
            starts(&result)
        );
    }

    #[test]
    fn a_text_that_runs_past_the_end_of_the_file_is_an_error_not_a_panic() {
        let (mut ctx, data) = synthetic(&[0xC3; 16], vec![]);
        ctx.text.size = data.len() as u64 + 1;
        assert!(find_basic_blocks_pe(&ctx, &data, &None).is_err());
        ctx.text.size = u64::MAX;
        assert!(find_basic_blocks_pe(&ctx, &data, &None).is_err());
        ctx.text.offset = u64::MAX;
        ctx.text.size = 16;
        assert!(find_basic_blocks_pe(&ctx, &data, &None).is_err());
    }
}
