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
//! * **jump tables**. A 64-bit `switch` leaves no pointer in the image: GCC and LLVM store
//!   offsets relative to the table (the shared resolver reads those), MSVC stores RVAs,
//!   offsets from the image base ([`resolve_rva_tables`]). A function whose indirect jump
//!   stays unresolved only gets single-instruction patches;
//! * data embedded in `.text` (MinGW's constructor lists, MSVC's jump tables), which must
//!   never be patched.
//!
//! Supports both PE32 (32-bit) and PE32+ (64-bit) via `PeContext.is_64bit`.

use anyhow::{Result, bail};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use std::collections::BTreeSet;

use crate::disasm::{CodeFacts, DisassemblyResult, SkipReason};
use crate::pe::{PeContext, va_to_file_offset_pe};
use crate::x86_blocks::{self, EmitInput, ImageView, Sweep, TextRegion};

/// How many instructions before an indirect jump are searched for the code that loads its
/// table entry (the shared resolver looks back as far).
const JUMP_LOOKBACK: usize = 64;
/// Upper bound on the entries read from one jump table.
const MAX_TABLE_ENTRIES: u64 = 4096;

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

/// The targets of the direct calls in the text: function entry points. A `call` to the
/// instruction after itself (the way position-independent code reads its own address) is
/// not one.
fn direct_call_targets(sweep: &Sweep, text: &TextRegion) -> BTreeSet<u64> {
    sweep
        .instructions
        .iter()
        .filter(|i| {
            i.flow_control() == FlowControl::Call
                && matches!(
                    i.op0_kind(),
                    OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
                )
        })
        .map(|i| (i.near_branch_target(), i.next_ip()))
        .filter(|&(target, next)| {
            target != next && text.contains(target) && sweep.is_instruction_start(target)
        })
        .map(|(target, _)| target)
        .collect()
}

/// The bytes of the image that come from the file, addressed the way the loader maps them.
struct PeImage<'a> {
    ctx: &'a PeContext,
    data: &'a [u8],
}

impl ImageView for PeImage<'_> {
    fn slice_from(&self, va: u64) -> Option<&[u8]> {
        self.ctx.sections.iter().find_map(|s| {
            let offset = va.checked_sub(s.virtual_address)?;
            let backed = s.raw_size.min(s.virtual_size);
            if offset >= backed {
                return None;
            }
            let start = usize::try_from(s.raw_offset.checked_add(offset)?).ok()?;
            let end = usize::try_from(s.raw_offset.checked_add(backed)?).ok()?;
            self.data.get(start..end)
        })
    }
}

/// What [`resolve_rva_tables`] found.
#[derive(Default)]
struct RvaTables {
    /// Case labels read from the tables.
    targets: BTreeSet<u64>,
    /// Indirect jumps whose table was read in full.
    resolved: BTreeSet<u64>,
    /// Where a table starts inside the text: data from there on, not code.
    in_text: BTreeSet<u64>,
}

/// True if `reg` was last loaded, in `before`, with the address of the image base
/// (`lea reg, [rip + __ImageBase]`).
fn holds_image_base(before: &[Instruction], reg: Register, image_base: u64) -> bool {
    before
        .iter()
        .rev()
        .find(|i| {
            i.mnemonic() == Mnemonic::Lea
                && i.is_ip_rel_memory_operand()
                && i.op0_kind() == OpKind::Register
                && i.op0_register().full_register() == reg.full_register()
        })
        .is_some_and(|i| i.ip_rel_memory_address() == image_base)
}

/// Read the jump tables whose entries are 32-bit RVAs.
///
/// MSVC compiles a dense 64-bit `switch` to
///
/// ```text
/// lea  rdx, [rip + __ImageBase]
/// mov  ecx, [rdx + rax*4 + table_rva]      ; sometimes after a byte-sized index table:
/// add  rcx, rdx                            ;   movzx eax, byte [rdx + rax + index_rva]
/// jmp  rcx
/// ```
///
/// Table address and entries are offsets from the image base, so no pointer into the code is
/// stored anywhere and the shared resolver (tables relative to their own address, tables of
/// absolute pointers) does not recognise the form. `unresolved` are the indirect jumps it
/// gave up on.
///
/// MSVC puts these tables into the text, behind the function. A table found there is
/// reported in `in_text` so that it is never patched, its entries become entry points, and
/// its jump stays unresolved: the bytes of a table decode as instructions, the decoder may
/// not be back in step when the code resumes, and an entry that then looks invalid ends the
/// table early.
fn resolve_rva_tables(
    ctx: &PeContext,
    sweep: &Sweep,
    text: &TextRegion,
    image: &dyn ImageView,
    unresolved: &[u64],
) -> RvaTables {
    let insns = &sweep.instructions;
    let mut out = RvaTables::default();
    for &jump in unresolved {
        let Ok(idx) = insns.binary_search_by_key(&jump, |i| i.ip()) else {
            continue;
        };
        if insns[idx].op0_kind() != OpKind::Register {
            continue;
        }
        let jump_register = insns[idx].op0_register().full_register();
        let lookback = &insns[idx.saturating_sub(JUMP_LOOKBACK)..idx];
        let mut read_in_full = false;
        let mut embedded_table = false;
        for (n, load) in lookback.iter().enumerate() {
            let indexed = (0..load.op_count()).any(|op| load.op_kind(op) == OpKind::Memory)
                && load.memory_index() != Register::None;
            let base = load.memory_base();
            if !indexed
                || matches!(base, Register::None | Register::RIP | Register::EIP)
                || !holds_image_base(&lookback[..n], base, ctx.image_base)
            {
                continue;
            }
            let table = ctx.image_base.wrapping_add(load.memory_displacement64());
            let embedded = text.contains(table);
            // The entry is loaded into the register the jump goes through; other indexed
            // loads off the image base are array accesses (or the index table, below).
            let loads_entry = matches!(load.mnemonic(), Mnemonic::Mov | Mnemonic::Movsxd)
                && load.op0_kind() == OpKind::Register
                && load.op0_register().full_register() == jump_register;
            match load.memory_index_scale() {
                4 if loads_entry => {
                    let mut entries = 0u64;
                    while entries < MAX_TABLE_ENTRIES {
                        let Some(raw) = image.read(table.wrapping_add(4 * entries), 4) else {
                            break;
                        };
                        let rva = u32::from_le_bytes(raw.try_into().expect("4 bytes"));
                        let target = ctx.image_base.wrapping_add(u64::from(rva));
                        if !text.contains(target) || !sweep.is_instruction_start(target) {
                            break;
                        }
                        out.targets.insert(target);
                        entries += 1;
                    }
                    if embedded {
                        out.in_text.insert(table);
                        embedded_table = true;
                    } else if entries > 0 {
                        read_in_full = true;
                    }
                }
                // The byte-sized index table that selects an entry of the table above.
                1 if embedded => {
                    out.in_text.insert(table);
                    embedded_table = true;
                }
                _ => {}
            }
        }
        if read_in_full && !embedded_table {
            out.resolved.insert(jump);
        }
    }
    out
}

/// The first address at or after `resume` from which the sweep's instructions are the real
/// ones, where `resume` is known to start an instruction (a function start behind data).
///
/// The sweep decodes embedded data as if it were code, and the last "instruction" of the
/// data can run into the code behind it. Decoding again from `resume` gives the real
/// instructions; as soon as one of them starts where the sweep also has an instruction, the
/// two agree from there on.
fn back_in_step(sweep: &Sweep, code: &[u8], text: &TextRegion, bitness: u32, resume: u64) -> u64 {
    if !text.contains(resume) || sweep.is_instruction_start(resume) {
        return resume;
    }
    let offset = (resume - text.va) as usize;
    let mut decoder = Decoder::with_ip(bitness, &code[offset..], resume, DecoderOptions::NONE);
    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            break;
        }
        if sweep.is_instruction_start(instr.next_ip()) {
            return instr.next_ip();
        }
    }
    text.end()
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

    // Jump tables. What the shared resolver cannot read may be a table of RVAs (64-bit
    // only: 32-bit code uses absolute tables). A jump that is still unresolved after that
    // taints its function: only single-instruction patches are safe there.
    let image = PeImage { ctx, data };
    let mut tables = x86_blocks::resolve_jump_tables(&swept, &region, &image);
    let rva_tables = if ctx.is_64bit {
        resolve_rva_tables(ctx, &swept, &region, &image, &tables.unresolved)
    } else {
        RvaTables::default()
    };
    tables.targets.extend(rva_tables.targets.iter().copied());
    tables
        .unresolved
        .retain(|jump| !rva_tables.resolved.contains(jump));
    entries.extend(tables.targets.iter().copied());

    // A tainted function runs from one known function start to the next. A 64-bit image
    // has a function table (.pdata). Without one (every 32-bit image) the entry point and
    // the exports are all the headers name, and one unresolved jump (a tail call through a
    // register is enough) would taint nearly all of the text; the targets of direct calls
    // stand in.
    let mut function_starts = hints.function_starts;
    if ctx.pdata_functions.is_empty() {
        function_starts.extend(direct_call_targets(&swept, &region));
    }
    let tainted = x86_blocks::tainted_ranges(&tables.unresolved, &function_starts, &region);

    // A block ends at any entry or boundary.
    let mut leaders = entries.clone();
    leaders.extend(swept.boundaries.iter().copied());

    // Data embedded in .text must never be patched: what the symbols call data, and from a
    // jump table in the text to the function that follows it (the compiler puts all tables
    // of a function, and the padding, between the two).
    let mut excluded: Vec<(u64, u64)> = ctx
        .text_data_ranges
        .iter()
        .map(|&(start, size)| (start, start.saturating_add(size)))
        .collect();
    for &table in &rva_tables.in_text {
        let next_function = function_starts
            .range(table + 1..)
            .next()
            .copied()
            .unwrap_or_else(|| region.end());
        let end = back_in_step(&swept, code, &region, bitness, next_function);
        excluded.push((table, end));
    }
    let is_excluded = |va: u64| excluded.iter().any(|&(start, end)| va >= start && va < end);

    let mut result = x86_blocks::emit_blocks(
        &EmitInput {
            text: &region,
            code,
            bitness,
            excluded: &excluded,
            tainted: &tainted,
            keep: None,
        },
        &swept,
        &leaders,
    );

    for &va in &leaders {
        if is_excluded(va) && swept.is_instruction_start(va) {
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
        "found {} instrumentable basic blocks ({} entry points; {} jump-table targets, \
         {} functions with unresolved indirect jumps, {} undecodable gaps)",
        result.blocks.len(),
        leaders.len(),
        tables.targets.len(),
        tainted.len(),
        swept.gaps.len(),
    );

    result.facts = Some(CodeFacts {
        text_start: region.va,
        text_end: region.end(),
        entries,
        instruction_starts: swept.instructions.iter().map(|i| i.ip()).collect(),
        function_starts,
        tainted,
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

/// The most instructions [`callee_pop_bytes`] follows before it stops looking.
const MAX_FOLLOWED_INSTRUCTIONS: usize = 100_000;

/// How many bytes of arguments the 32-bit function at `va` takes off the stack when it
/// returns: the operand of its `ret`. A cdecl function returns with a plain `ret` (0) and
/// leaves the arguments to its caller; a stdcall or fastcall function removes its stack
/// arguments itself (`ret 12`).
///
/// A replace hook returns to the caller in the function's place, so it has to return the
/// same way: with a plain `ret` for a function that ends in `ret 12`, every call would
/// leave the caller's stack pointer 12 bytes from where the caller expects it.
///
/// The number is read from the function itself. Its code is followed from `va` to every
/// `ret` that can be reached without leaving through an indirect jump: across both sides
/// of a conditional jump, past calls, and along direct jumps (a tail call leads into a
/// function that has to return the same way, or the tail call would not be valid). All
/// the returns that are found have to agree.
///
/// A function with no return of its own to read (an import thunk is a single indirect
/// jump) is judged by its COFF symbol, whose name carries the calling convention
/// ([`pop_bytes_of_name`]).
///
/// An error means that nothing in the image says how the function returns, or that what
/// it says is not consistent: there is no default.
///
/// A call is stepped over as if it came back. Behind one that does not (a call of
/// `abort`), the code that follows in the file is read as well, which can be the next
/// function. Where that one returns differently, the answer is the "more than one way"
/// error and not a wrong number. Only a function that never returns at all can get the
/// number of its neighbour, and for such a function there is no right one.
pub fn callee_pop_bytes(data: &[u8], ctx: &PeContext, va: u64) -> Result<u16> {
    let mut pops: BTreeSet<u16> = BTreeSet::new();
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    let mut work = vec![va];
    while let Some(ip) = work.pop() {
        if seen.len() >= MAX_FOLLOWED_INSTRUCTIONS {
            break;
        }
        // Only code that the file holds, in a section that can be executed, is followed.
        if crate::pe::exec_section_for_va(ip, ctx).is_none() || !seen.insert(ip) {
            continue;
        }
        let Some(bytes) = va_to_file_offset_pe(ip, ctx).and_then(|offset| data.get(offset..))
        else {
            continue;
        };
        let bytes = &bytes[..bytes.len().min(15)];
        let instr = Decoder::with_ip(32, bytes, ip, DecoderOptions::NONE).decode();
        if instr.is_invalid() {
            continue;
        }
        match instr.flow_control() {
            FlowControl::Next | FlowControl::Call | FlowControl::IndirectCall => {
                work.push(instr.next_ip());
            }
            FlowControl::ConditionalBranch => {
                work.push(instr.next_ip());
                work.push(instr.near_branch_target());
            }
            FlowControl::UnconditionalBranch => {
                if matches!(
                    instr.op0_kind(),
                    OpKind::NearBranch16 | OpKind::NearBranch32
                ) {
                    work.push(instr.near_branch_target());
                }
            }
            FlowControl::Return => {
                if instr.mnemonic() == Mnemonic::Ret {
                    pops.insert(if instr.op_count() == 1 {
                        instr.immediate16()
                    } else {
                        0
                    });
                }
            }
            // An indirect jump, an interrupt or an undefined instruction ends the path.
            _ => {}
        }
    }

    let describe = |pop: &u16| match pop {
        0 => "ret".to_string(),
        n => format!("ret {n}"),
    };
    if pops.len() > 1 {
        bail!(
            "the function at 0x{va:x} returns in more than one way ({}), so it is not clear \
             how many bytes of arguments it removes from the stack",
            pops.iter().map(describe).collect::<Vec<_>>().join(", "),
        );
    }
    if let Some(&pop) = pops.first() {
        return Ok(pop);
    }

    // No return of its own: go by the name.
    let names = crate::pe::coff_symbol_names_at(data, ctx, va);
    let named: BTreeSet<u16> = names
        .iter()
        .filter_map(|name| pop_bytes_of_name(name))
        .collect();
    if named.len() > 1 {
        bail!(
            "the function at 0x{va:x} has no `ret` of its own, and its symbols ({}) do not \
             agree on how it returns",
            names.join(", "),
        );
    }
    named.first().copied().ok_or_else(|| {
        anyhow::anyhow!(
            "no `ret` of the function at 0x{va:x} can be reached (it leaves through an \
             indirect jump, as an import thunk does), and the image has no symbol for it \
             that says how it returns"
        )
    })
}

/// What the name of a 32-bit COFF symbol says about how its function returns. The compiler
/// writes the calling convention into the name: `_name@N` is a stdcall function, which
/// removes its N bytes of arguments from the stack, and `_name` is a cdecl function, which
/// removes none.
///
/// Every other shape says nothing that can be relied on here, and yields `None`: the N of
/// a fastcall name (`@name@N`) also counts the arguments that travel in registers, and a
/// C++ name (`?name@@...`, `__Z...`) may belong to a member function, which removes its
/// stack arguments whatever the name looks like.
fn pop_bytes_of_name(name: &str) -> Option<u16> {
    let is_c_identifier = |s: &str| {
        !s.is_empty()
            && !s.starts_with(|c: char| c.is_ascii_digit())
            && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    };
    let rest = name.strip_prefix('_')?;
    match rest.split_once('@') {
        None => (is_c_identifier(rest) && !rest.starts_with("_Z")).then_some(0),
        Some((base, bytes)) => {
            let decimal = !bytes.is_empty() && bytes.bytes().all(|b| b.is_ascii_digit());
            if is_c_identifier(base) && decimal {
                bytes.parse().ok()
            } else {
                None
            }
        }
    }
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

    // ----------------------------------------------------------------------------------
    // Jump tables
    // ----------------------------------------------------------------------------------

    const IMAGE_BASE_64: u64 = 0x1_4000_0000;
    const TEXT_VA_64: u64 = IMAGE_BASE_64 + 0x1000;
    const RDATA_VA_64: u64 = IMAGE_BASE_64 + 0x3000;

    /// A PE32+ context and file image with `code` as `.text`, `rdata` as a second section,
    /// and `functions` as the function table.
    fn synthetic64(code: &[u8], rdata: &[u8], functions: &[u64]) -> (PeContext, Vec<u8>) {
        let (mut ctx, mut data) = synthetic(code, vec![]);
        ctx.is_64bit = true;
        ctx.image_base = IMAGE_BASE_64;
        ctx.text.va = TEXT_VA_64;
        ctx.entry_point = TEXT_VA_64;
        ctx.sections[0].virtual_address = TEXT_VA_64;
        ctx.pdata_functions = functions.to_vec();
        ctx.sections.push(PeSection {
            name: ".rdata".to_string(),
            virtual_address: RDATA_VA_64,
            virtual_size: rdata.len() as u64,
            raw_offset: data.len() as u64,
            raw_size: rdata.len() as u64,
            characteristics: 0x4000_0040,
        });
        ctx.highest_va_end = RDATA_VA_64 + rdata.len() as u64;
        data.extend_from_slice(rdata);
        (ctx, data)
    }

    /// `lea reg, [rip + target]` (`prefix` is the REX, opcode and ModRM bytes) at `at`.
    fn lea_rip(prefix: [u8; 3], at: u64, target: u64) -> Vec<u8> {
        let mut bytes = prefix.to_vec();
        bytes.extend_from_slice(&((target as i64 - (at as i64 + 7)) as i32).to_le_bytes());
        bytes
    }

    /// No window may hold an address that other code can jump to.
    fn assert_no_entry_inside_a_window(result: &DisassemblyResult) {
        let facts = result.facts.as_ref().expect("facts");
        for b in &result.blocks {
            let end = b.va + b.displaced_len as u64;
            if let Some(inside) = facts.entries.range(b.va + 1..end).next() {
                panic!(
                    "{inside:#x} is an entry point inside the window at {:#x}",
                    b.va
                );
            }
        }
    }

    /// An MSVC-style switch: `lea rdx,[rip+__ImageBase]; mov ecx,[rdx+rax*4+table];
    /// add rcx,rdx; jmp rcx`, followed by six case labels with fall-throughs, padding and a
    /// second function. Returns the code and the offsets of the case labels.
    fn rva_switch(table_rva: u32) -> (Vec<u8>, [u64; 6]) {
        let mut code = lea_rip([0x48, 0x8D, 0x15], TEXT_VA_64, IMAGE_BASE_64);
        code.extend_from_slice(&[0x8B, 0x8C, 0x82]); // mov ecx, [rdx + rax*4 + disp32]
        code.extend_from_slice(&table_rva.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x01, 0xD1]); // add rcx, rdx
        code.extend_from_slice(&[0xFF, 0xE1]); // jmp rcx
        let mut cases = [0u64; 6];
        let mut case = |n: usize, code: &mut Vec<u8>, bytes: &[u8]| {
            cases[n] = code.len() as u64;
            code.extend_from_slice(bytes);
        };
        case(0, &mut code, &[0x83, 0xC1, 0x01]); // add ecx, 1
        case(1, &mut code, &[0x8D, 0x0C, 0x49]); // lea ecx, [rcx + rcx*2]
        case(2, &mut code, &[0x83, 0xF1, 0x55, 0x89, 0xC8, 0xC3]); // xor; mov eax, ecx; ret
        case(3, &mut code, &[0x83, 0xE9, 0x07]); // sub ecx, 7
        case(4, &mut code, &[0x01, 0xC9]); // add ecx, ecx
        case(5, &mut code, &[0x8D, 0x04, 0x11, 0xC3]); // lea eax, [rcx + rdx]; ret
        (code, cases)
    }

    fn rva_entries(cases: &[u64]) -> Vec<u8> {
        cases
            .iter()
            .flat_map(|&off| ((TEXT_VA_64 - IMAGE_BASE_64 + off) as u32).to_le_bytes())
            .collect()
    }

    #[test]
    fn a_table_of_rvas_is_read_and_its_cases_become_entry_points() {
        let (mut code, cases) = rva_switch((RDATA_VA_64 - IMAGE_BASE_64) as u32);
        code.extend_from_slice(&[0xCC; 8]);
        let second = TEXT_VA_64 + code.len() as u64;
        code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xC3]);
        let mut rdata = rva_entries(&cases);
        rdata.extend_from_slice(&[0xFF; 8]); // what follows the table is not an RVA
        let (ctx, data) = synthetic64(&code, &rdata, &[TEXT_VA_64, second]);

        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        let facts = result.facts.as_ref().expect("facts");
        for off in cases {
            assert!(
                facts.entries.contains(&(TEXT_VA_64 + off)),
                "case label at +{off} is not an entry point"
            );
        }
        assert_no_entry_inside_a_window(&result);
        // `add ecx, 1; lea ecx, [rcx+rcx*2]` is six bytes, but the second instruction is a
        // case label: the block at the first cannot be patched.
        assert!(!starts(&result).contains(&(TEXT_VA_64 + cases[0])));
        assert!(
            facts.tainted.is_empty(),
            "the jump is resolved: {:?}",
            facts.tainted
        );
        // The function behind it is instrumented as usual.
        assert!(starts(&result).contains(&second));
    }

    #[test]
    fn without_the_image_base_in_the_register_the_jump_stays_unresolved() {
        // The same code, but the `lea` loads some other address: this is not a table of RVAs,
        // so nothing is known about the jump and its function is tainted.
        let (mut code, cases) = rva_switch((RDATA_VA_64 - IMAGE_BASE_64) as u32);
        code[..7].copy_from_slice(&lea_rip(
            [0x48, 0x8D, 0x15],
            TEXT_VA_64,
            RDATA_VA_64 + 0x100,
        ));
        code.extend_from_slice(&[0xCC; 8]);
        let second = TEXT_VA_64 + code.len() as u64;
        code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xC3]);
        let (ctx, data) = synthetic64(&code, &rva_entries(&cases), &[TEXT_VA_64, second]);

        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        let facts = result.facts.as_ref().expect("facts");
        assert_eq!(facts.tainted, vec![(TEXT_VA_64, second)]);
        // Only single-instruction windows in the tainted function...
        for b in result.blocks.iter().filter(|b| b.va < second) {
            let mut decoder = Decoder::new(64, &b.displaced_bytes, DecoderOptions::NONE);
            assert_eq!(decoder.decode().len(), b.displaced_len, "at {:#x}", b.va);
        }
        // ...and the function behind it is not affected.
        assert!(starts(&result).contains(&second));
    }

    /// Where [`rva_switch_in_text`] puts its switch function. The offset is chosen so that
    /// the first case label is at RVA 0x1505: the table then begins with the bytes
    /// `05 15 00 00 08`, which decode as one five-byte instruction (`add eax, imm32`).
    const IN_TEXT_FUNCTION: u64 = TEXT_VA_64 + 0x4E2;

    /// The layout MSVC produces: RVA table and index table in the text, behind the function,
    /// with `next` (another function) right behind them. `tail` are the last two bytes of
    /// the index table. Returns (code, case offsets, table offset, offset of `next`).
    fn rva_switch_in_text(tail: [u8; 2], next: &[u8]) -> (Vec<u8>, [u64; 5], u64, u64) {
        let rva =
            |offset: usize| ((TEXT_VA_64 - IMAGE_BASE_64) as u32 + offset as u32).to_le_bytes();
        // A first function and padding in front.
        let mut code = vec![0xC3];
        code.resize((IN_TEXT_FUNCTION - TEXT_VA_64) as usize, 0xCC);
        code.extend_from_slice(&[0x89, 0xD0, 0x83, 0xE0, 0x0F]); // mov eax, edx; and eax, 15
        code.extend_from_slice(&lea_rip(
            [0x4C, 0x8D, 0x05], // lea r8, [rip + __ImageBase]
            TEXT_VA_64 + code.len() as u64,
            IMAGE_BASE_64,
        ));
        code.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x84, 0x00]); // movzx eax, byte [r8+rax+index]
        let index_disp = code.len();
        code.extend_from_slice(&[0; 4]);
        code.extend_from_slice(&[0x45, 0x8B, 0x8C, 0x80]); // mov r9d, [r8 + rax*4 + table]
        let table_disp = code.len();
        code.extend_from_slice(&[0; 4]);
        code.extend_from_slice(&[0x4D, 0x01, 0xC1, 0x41, 0xFF, 0xE1]); // add r9, r8; jmp r9
        let mut cases = [0u64; 5];
        for (n, bytes) in [
            &[0x83u8, 0xC1, 0x03][..],             // add ecx, 3
            &[0x8D, 0x0C, 0x89],                   // lea ecx, [rcx + rcx*4]
            &[0x83, 0xF1, 0x33, 0x89, 0xC8, 0xC3], // xor ecx, 0x33; mov eax, ecx; ret
            &[0x83, 0xE9, 0x05],                   // sub ecx, 5
            &[0x8D, 0x04, 0x4A, 0xC3],             // lea eax, [rdx + rcx*2]; ret
        ]
        .into_iter()
        .enumerate()
        {
            cases[n] = code.len() as u64;
            code.extend_from_slice(bytes);
        }
        code.extend_from_slice(&[0xCC, 0xCC]);
        let table = code.len();
        code.extend_from_slice(&rva_entries(&cases));
        assert_eq!(code[table..table + 5], [0x05, 0x15, 0x00, 0x00, 0x08]);
        let index = code.len();
        code.extend_from_slice(&[0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 2, 4, 1]);
        code.extend_from_slice(&tail);
        code[index_disp..index_disp + 4].copy_from_slice(&rva(index));
        code[table_disp..table_disp + 4].copy_from_slice(&rva(table));
        let next_function = code.len() as u64;
        code.extend_from_slice(next);
        (code, cases, table as u64, next_function)
    }

    #[test]
    fn a_jump_table_in_the_text_is_never_patched() {
        let next = [0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xC3];
        let (code, cases, table, next_function) = rva_switch_in_text([3, 2], &next);
        let function = IN_TEXT_FUNCTION;
        let (ctx, data) = synthetic64(
            &code,
            &[],
            &[TEXT_VA_64, function, TEXT_VA_64 + next_function],
        );

        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        let facts = result.facts.as_ref().expect("facts");
        let (table, next_function) = (TEXT_VA_64 + table, TEXT_VA_64 + next_function);
        for b in &result.blocks {
            let end = b.va + b.displaced_len as u64;
            assert!(
                end <= table || b.va >= next_function,
                "the window at {:#x}..{end:#x} overwrites the tables at {table:#x}..{next_function:#x}",
                b.va
            );
        }
        // The table begins with what decodes as a five-byte instruction, right behind
        // padding: a window of one instruction, which even a tainted function allows.
        assert!(
            result
                .skipped
                .iter()
                .any(|&(va, why)| va == table && matches!(why, SkipReason::DataInText)),
            "{:?}",
            result.skipped
        );
        for off in cases {
            assert!(
                facts.entries.contains(&(TEXT_VA_64 + off)),
                "case at +{off:#x}"
            );
        }
        assert_no_entry_inside_a_window(&result);
        // Decoding around embedded data is not reliable, so the function stays tainted.
        assert!(facts.is_tainted(function), "{:?}", facts.tainted);
        assert!(starts(&result).contains(&next_function));
    }

    #[test]
    fn code_behind_a_table_is_patched_only_where_decoding_is_back_in_step() {
        // The data ends in 0x90 0xEB. The sweep reads the last byte and the first byte of the
        // next function as a short jump, and what follows it, `83 EC 28`, as `sub esp, 0x28`:
        // an instruction that starts in the middle of the real `sub rsp, 0x28`, right behind
        // a jump, which makes it a block start as far as the sweep can tell.
        let next = [0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0xC4, 0x28, 0xC3];
        let (code, _, table, next_function) = rva_switch_in_text([0x90, 0xEB], &next);
        let (table, next_function) = (TEXT_VA_64 + table, TEXT_VA_64 + next_function);
        let (ctx, data) = synthetic64(&code, &[], &[TEXT_VA_64, IN_TEXT_FUNCTION, next_function]);

        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        // The sweep and the real instructions agree again at the second instruction of the
        // function; nothing before that may be patched.
        let in_step = next_function + 4;
        for b in &result.blocks {
            assert!(
                b.va + b.displaced_len as u64 <= table || b.va >= in_step,
                "the block at {:#x} starts where the sweep was out of step",
                b.va
            );
        }
        let facts = result.facts.as_ref().expect("facts");
        assert!(
            facts.is_instruction_start(next_function + 1),
            "the test no longer exercises the misdecoded instruction"
        );
    }

    #[test]
    fn without_a_function_table_a_tail_call_taints_one_function_not_the_text() {
        // f0 calls f1 and f2; f1 ends in `jmp eax`, a tail call through a register. A 32-bit
        // image has no function table, and its headers name only the entry point.
        let mut code = Vec::new();
        code.extend_from_slice(&[0xE8, 11, 0, 0, 0]); // call f1 (at 16)
        code.extend_from_slice(&[0xE8, 22, 0, 0, 0]); // call f2 (at 32)
        code.push(0xC3);
        code.resize(16, 0xCC);
        let f1 = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0x8B, 0x44, 0x24, 0x04]); // mov eax, [esp + 4]
        code.extend_from_slice(&[0x83, 0xC4, 0x04]); // add esp, 4
        code.extend_from_slice(&[0xFF, 0xE0]); // jmp eax
        code.resize(32, 0xCC);
        let f2 = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0x55, 0x89, 0xE5, 0x83, 0xEC, 0x10, 0xC9, 0xC3]);
        code.resize(48, 0xCC);

        let result = blocks(&code, vec![]);
        let facts = result.facts.as_ref().expect("facts");
        assert_eq!(facts.tainted, vec![(f1, f2)]);
        assert!(
            result
                .skipped
                .iter()
                .any(|&(va, why)| va == f1 && matches!(why, SkipReason::UnresolvedIndirectJump)),
            "{:?}",
            result.skipped
        );
        // `push ebp; mov ebp, esp; sub esp, 0x10` is a three-instruction window: fine in f2.
        assert!(starts(&result).contains(&f2));
    }

    #[test]
    fn the_image_view_reads_only_what_the_file_backs() {
        let (mut ctx, data) = synthetic64(&[0xC3; 16], &[1, 2, 3, 4, 5, 6, 7, 8], &[]);
        {
            let image = PeImage {
                ctx: &ctx,
                data: &data,
            };
            assert_eq!(image.read(RDATA_VA_64 + 4, 4), Some(&[5u8, 6, 7, 8][..]));
            assert_eq!(image.read(RDATA_VA_64 + 4, 5), None, "past the section");
            assert_eq!(image.read(RDATA_VA_64 - 1, 1), None, "between sections");
            assert_eq!(image.read(RDATA_VA_64 + 8, 1), None);
            assert_eq!(image.read(u64::MAX, 4), None);
        }
        // Bytes beyond VirtualSize are not part of the image.
        ctx.sections[1].virtual_size = 6;
        {
            let image = PeImage {
                ctx: &ctx,
                data: &data,
            };
            assert_eq!(image.read(RDATA_VA_64 + 4, 2), Some(&[5u8, 6][..]));
            assert_eq!(image.read(RDATA_VA_64 + 4, 3), None);
        }
        // A section that claims data beyond the end of the file (or of the address space)
        // has none.
        ctx.sections[1].raw_offset = u64::MAX - 2;
        ctx.sections[1].raw_size = 100;
        ctx.sections[1].virtual_size = 100;
        let image = PeImage {
            ctx: &ctx,
            data: &data,
        };
        assert_eq!(image.read(RDATA_VA_64, 1), None);
        assert_eq!(image.read(RDATA_VA_64 + 4, 1), None);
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

    // ---- How a 32-bit function returns ----

    /// What the function at the start of `code` removes from the stack when it returns.
    fn pop_of(code: &[u8]) -> Result<u16> {
        let (ctx, data) = synthetic(code, vec![]);
        callee_pop_bytes(&data, &ctx, TEXT_VA)
    }

    /// As [`pop_of`], for an image whose COFF symbol table names the start of the text
    /// with each of `names` (eight characters at most).
    fn pop_of_named(code: &[u8], names: &[&str]) -> Result<u16> {
        let (ctx, mut data) = synthetic(code, vec![]);
        // The context says that the COFF header is at offset 0: the symbol table pointer
        // is at +8 and the symbol count at +12.
        let table = data.len() as u32;
        data[8..12].copy_from_slice(&table.to_le_bytes());
        data[12..16].copy_from_slice(&(names.len() as u32).to_le_bytes());
        for name in names {
            let mut record = [0u8; 18];
            record[..name.len()].copy_from_slice(name.as_bytes());
            record[12] = 1; // section 1, value 0: the start of the text
            record[14] = 0x20; // a function
            record[16] = 2; // external
            data.extend_from_slice(&record);
        }
        callee_pop_bytes(&data, &ctx, TEXT_VA)
    }

    #[test]
    fn a_plain_ret_removes_nothing() {
        // mov eax, [esp+4] ; ret
        assert_eq!(pop_of(&[0x8B, 0x44, 0x24, 0x04, 0xC3]).unwrap(), 0);
    }

    #[test]
    fn the_operand_of_ret_is_read_on_every_path() {
        // cmp dword [esp+4], 0 ; je +3 ; ret 8 ; xor eax, eax ; ret 8
        let code = [
            0x83, 0x7C, 0x24, 0x04, 0x00, 0x74, 0x03, 0xC2, 0x08, 0x00, 0x31, 0xC0, 0xC2, 0x08,
            0x00,
        ];
        assert_eq!(pop_of(&code).unwrap(), 8);
    }

    #[test]
    fn returns_that_disagree_are_an_error() {
        // test eax, eax ; je +3 ; ret 8 ; ret
        let err = pop_of(&[0x85, 0xC0, 0x74, 0x03, 0xC2, 0x08, 0x00, 0xC3]).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("more than one way (ret, ret 8)"), "{msg}");
    }

    #[test]
    fn a_direct_jump_is_followed_and_a_call_is_stepped_over() {
        // jmp +3 ; int3 int3 int3 ; ret 4
        assert_eq!(
            pop_of(&[0xEB, 0x03, 0xCC, 0xCC, 0xCC, 0xC2, 0x04, 0x00]).unwrap(),
            4
        );
        // call +4 ; ret ; int3 int3 int3 ; the callee: ret 8
        let code = [
            0xE8, 0x04, 0x00, 0x00, 0x00, 0xC3, 0xCC, 0xCC, 0xCC, 0xC2, 0x08, 0x00,
        ];
        assert_eq!(pop_of(&code).unwrap(), 0);
    }

    #[test]
    fn code_behind_the_end_of_a_path_is_not_read() {
        // ret ; ret 8 (whatever follows the function)
        assert_eq!(pop_of(&[0xC3, 0xC2, 0x08, 0x00]).unwrap(), 0);
        // int3 ; ret 8: nothing can be reached
        assert!(pop_of(&[0xCC, 0xC2, 0x08, 0x00]).is_err());
        // A jump out of the image leads nowhere.
        assert!(pop_of(&[0xE9, 0x00, 0x00, 0x10, 0x00]).is_err());
    }

    #[test]
    fn a_function_without_a_return_of_its_own_goes_by_its_name() {
        // An import thunk: jmp dword ptr [0x402000]
        let thunk = [0xFF, 0x25, 0x00, 0x20, 0x40, 0x00];
        let err = pop_of(&thunk).unwrap_err();
        assert!(format!("{err:#}").contains("no `ret`"), "{err:#}");

        assert_eq!(pop_of_named(&thunk, &["_puts"]).unwrap(), 0);
        assert_eq!(pop_of_named(&thunk, &["_Sleep@4"]).unwrap(), 4);
        // A name that says nothing does not count, next to one that does or alone.
        assert_eq!(pop_of_named(&thunk, &["@f@8", "_f@8"]).unwrap(), 8);
        assert!(pop_of_named(&thunk, &["@f@8"]).is_err());
        // Two names that disagree.
        let err = pop_of_named(&thunk, &["_f", "_f@8"]).unwrap_err();
        assert!(format!("{err:#}").contains("do not agree"), "{err:#}");

        // The code decides where it can: a name is not consulted for a function that
        // returns itself.
        assert_eq!(pop_of_named(&[0xC2, 0x0C, 0x00], &["_f"]).unwrap(), 12);
    }

    #[test]
    fn what_a_symbol_name_says_about_the_return() {
        assert_eq!(pop_bytes_of_name("_puts"), Some(0));
        assert_eq!(pop_bytes_of_name("_Sleep@4"), Some(4));
        assert_eq!(pop_bytes_of_name("_add3@12"), Some(12));
        assert_eq!(pop_bytes_of_name("_GetTickCount@0"), Some(0));
        // fastcall, C++ (MSVC and Itanium), and things that are not names of C functions
        for name in [
            "@fast3@12",
            "?what@exception@@UBEPBDXZ",
            "__Z3addii",
            "__ZN3Foo3barEi",
            "puts",
            "_",
            "",
            "_f@",
            "_f@x",
            "_@4",
            "_f@4@8",
            "_f@99999999",
            "_3d",
            "_a.b",
        ] {
            assert_eq!(pop_bytes_of_name(name), None, "{name:?}");
        }
    }
}
