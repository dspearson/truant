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
//!   offsets relative to the table, MSVC stores RVAs, offsets from the image base. The
//!   shared resolver reads both, and says which jump is made from which table; what the
//!   compiler put into the text is found here ([`rva_tables_near`]). A function whose
//!   indirect jump stays unresolved only gets single-instruction patches;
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

    /// The tables of RVAs that MSVC makes for a 64-bit `switch` count from the image
    /// base. (32-bit code has tables of addresses, and takes no address relative to
    /// itself for anything to count from.)
    fn base_of_offsets(&self) -> Option<u64> {
        Some(self.ctx.image_base)
    }
}

/// What [`rva_tables_near`] found.
#[derive(Default)]
struct RvaTables {
    /// Case labels read from the tables.
    targets: BTreeSet<u64>,
    /// Indirect jumps in front of which a table in the text is read: where they go does
    /// not count as known.
    embedded: BTreeSet<u64>,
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

/// Read the jump tables whose entries are 32-bit RVAs, wherever the instructions in
/// front of one of `jumps` read one: for the places they name, and for the tables that
/// lie in the text.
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
/// stored anywhere. Which jump is made from which table is for the shared resolver to say
/// ([`x86_blocks::resolve_jump_tables`]), which follows the instructions back from the jump
/// along every way into it. This function looks only at the instructions that stand in
/// front of a jump, whatever leads from them to it, and so it decides nothing about where
/// a jump goes. What it finds is of use all the same: a place that a table names is an
/// entry point, whichever jump is made from that table.
///
/// And MSVC puts these tables into the text, behind the function, where the resolver does
/// not read them. A table found there is reported in `in_text` so that it is never
/// patched, its entries become entry points, and its jump stays unresolved (`embedded`):
/// the bytes of a table decode as instructions, the decoder may not be back in step when
/// the code resumes, and an entry that then looks invalid ends the table early.
///
/// `jumps` are the indirect jumps that the resolver made nothing of, and those that it
/// resolved through a table of RVAs (the index table of such a jump may lie in the text).
fn rva_tables_near(
    ctx: &PeContext,
    sweep: &Sweep,
    text: &TextRegion,
    image: &dyn ImageView,
    jumps: &[u64],
) -> RvaTables {
    let insns = &sweep.instructions;
    let mut out = RvaTables::default();
    for &jump in jumps {
        let Ok(idx) = insns.binary_search_by_key(&jump, |i| i.ip()) else {
            continue;
        };
        if insns[idx].op0_kind() != OpKind::Register {
            continue;
        }
        let jump_register = insns[idx].op0_register().full_register();
        let lookback = &insns[idx.saturating_sub(JUMP_LOOKBACK)..idx];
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
                    out.targets
                        .extend(rva_table_targets(ctx, sweep, text, image, table));
                    if embedded {
                        out.in_text.insert(table);
                        out.embedded.insert(jump);
                    }
                }
                // The byte-sized index table that selects an entry of the table above.
                1 if embedded => {
                    out.in_text.insert(table);
                    out.embedded.insert(jump);
                }
                _ => {}
            }
        }
    }
    out
}

/// The places that the table of RVAs at `table` names: its entries, as long as each is the
/// RVA of an instruction in the text.
fn rva_table_targets(
    ctx: &PeContext,
    sweep: &Sweep,
    text: &TextRegion,
    image: &dyn ImageView,
    table: u64,
) -> Vec<u64> {
    let mut targets = Vec::new();
    while (targets.len() as u64) < MAX_TABLE_ENTRIES {
        let at = table.wrapping_add(4 * targets.len() as u64);
        let Some(raw) = image.read(at, 4) else {
            break;
        };
        let rva = u32::from_le_bytes(raw.try_into().expect("4 bytes"));
        let target = ctx.image_base.wrapping_add(u64::from(rva));
        if !text.contains(target) || !sweep.is_instruction_start(target) {
            break;
        }
        targets.push(target);
    }
    targets
}

/// The tables of RVAs in the text that the code reads anywhere at all.
///
/// [`rva_tables_near`] finds the table whose entry is loaded in the instructions in front
/// of a jump. A compiler that merges the ends of two switches leaves one `add` and one
/// `jmp` for both, and the second load stands somewhere else: behind the jump, or far in
/// front of it. The table that it reads is data all the same, and a patch written over it
/// sends the program wherever the bytes of the patch say.
///
/// So every instruction counts that reads memory with an index at a displacement which,
/// counted from the image base, is a place in the text where the RVA of an instruction
/// stands. What its base register holds is not asked. (A displacement of that size is as
/// often the offset of an array in a large object. What stands at that place in the text
/// then is code, and four bytes of code are seldom the RVA of an instruction. Where
/// they are, a stretch of code is kept clear of for nothing.)
fn rva_tables_read_in_the_text(
    ctx: &PeContext,
    sweep: &Sweep,
    text: &TextRegion,
    image: &dyn ImageView,
    out: &mut RvaTables,
) {
    for load in &sweep.instructions {
        let indexed = (0..load.op_count()).any(|op| load.op_kind(op) == OpKind::Memory)
            && load.memory_index() != Register::None;
        if !indexed {
            continue;
        }
        let table = ctx.image_base.wrapping_add(load.memory_displacement64());
        if !text.contains(table) {
            continue;
        }
        let targets = rva_table_targets(ctx, sweep, text, image, table);
        if !targets.is_empty() {
            out.in_text.insert(table);
            out.targets.extend(targets);
        }
    }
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

/// The words in the text that the loader relocates although no instruction has them as its
/// address operand: pointers stored among the code, such as a jump table that the table
/// patterns did not recognise. The base relocations say where every absolute address in the
/// image is, so this is knowledge, not a guess; an image without relocations gives none.
fn relocated_data_words(
    ctx: &PeContext,
    data: &[u8],
    sweep: &Sweep,
    code: &[u8],
    text: &TextRegion,
    bitness: u32,
) -> Vec<(u64, u64)> {
    let word = if ctx.is_64bit { 8 } else { 4 };
    let insns = &sweep.instructions;
    let mut out = Vec::new();
    for at in crate::pe::base_relocation_targets(data, ctx) {
        if !text.contains(at) {
            continue;
        }
        // The instruction the sweep has over this address, if any.
        let idx = insns.partition_point(|i| i.ip() <= at);
        let is_operand = idx.checked_sub(1).map(|i| &insns[i]).is_some_and(|instr| {
            let offset = (instr.ip() - text.va) as usize;
            let Some(bytes) = code.get(offset..offset + instr.len()) else {
                return false;
            };
            let mut decoder = Decoder::with_ip(bitness, bytes, instr.ip(), DecoderOptions::NONE);
            let again = decoder.decode();
            let fields = decoder.get_constant_offsets(&again);
            let field_at = |present: bool, field_offset: usize, size: usize| {
                present && size == word && instr.ip() + field_offset as u64 == at
            };
            field_at(
                fields.has_displacement(),
                fields.displacement_offset(),
                fields.displacement_size(),
            ) || field_at(
                fields.has_immediate(),
                fields.immediate_offset(),
                fields.immediate_size(),
            )
        });
        if !is_operand {
            out.push((at, at + word as u64));
        }
    }
    out
}

/// Detect basic blocks in the .text section of a PE binary.
///
/// A function-name filter (`instrument_modules`) is refused: it used to be ignored without a
/// word, so a rewrite that was asked for a few functions instrumented the whole image.
pub fn find_basic_blocks_pe(
    ctx: &PeContext,
    data: &[u8],
    instrument_modules: &Option<Vec<String>>,
) -> Result<DisassemblyResult> {
    if let Some(names) = instrument_modules
        && !names.is_empty()
    {
        bail!(
            "--instrument-modules is not supported for PE files: the filter selects functions \
             by symbol name, and the symbols of a PE image are not read for it. Leave the \
             option out to instrument the whole image"
        );
    }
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
    let taken = x86_blocks::code_pointer_targets(&swept.instructions, &region, true);
    let mut entries = swept.entries.clone();
    entries.extend(taken.iter().copied());

    // Jump tables. The shared resolver says which jump is made from which table, a table
    // of RVAs among them (64-bit only: 32-bit code uses absolute tables). A jump that it
    // leaves unresolved taints its function: only single-instruction patches are safe
    // there. (A place whose address the code takes is come to with values that are not
    // known, like one that the file says is entered: the walk back from a jump to the
    // table it is made from ends there.) What stands in front of a jump is then looked at
    // for tables of RVAs without asking what leads where: the places that such a table
    // names are entry points, and a table in the text is data, with a jump whose targets
    // do not count as known.
    let image = PeImage { ctx, data };
    let entered: BTreeSet<u64> = hints.seeds.union(&taken).copied().collect();
    let mut tables = x86_blocks::resolve_jump_tables(&swept, &entered, &region, &image, &[]);
    let rva_tables = if ctx.is_64bit {
        let jumps: Vec<u64> = tables
            .unresolved
            .iter()
            .chain(&tables.based)
            .copied()
            .collect();
        let mut found = rva_tables_near(ctx, &swept, &region, &image, &jumps);
        // A table in the text is data wherever its entry is loaded.
        rva_tables_read_in_the_text(ctx, &swept, &region, &image, &mut found);
        found
    } else {
        RvaTables::default()
    };
    tables.targets.extend(rva_tables.targets.iter().copied());
    let unresolved: BTreeSet<u64> = tables.unresolved.iter().copied().collect();
    tables
        .unresolved
        .extend(rva_tables.embedded.difference(&unresolved).copied());
    entries.extend(tables.targets.iter().copied());
    let named_by_nothing = swept.named_by_nothing(&entered, &tables);

    // A tainted function runs from one known function start to the next. A 64-bit image
    // has a function table (.pdata). Without one (every 32-bit image) the entry point and
    // the exports are all the headers name, and one unresolved jump (a tail call through a
    // register is enough) would taint nearly all of the text; the targets of direct calls
    // stand in.
    // (What the headers name, for the second look at the plan below.)
    let named_starts = hints.function_starts.clone();
    let mut function_starts = hints.function_starts;
    if ctx.pdata_functions.is_empty() {
        function_starts.extend(direct_call_targets(&swept, &region));
    }
    let tainted = x86_blocks::tainted_ranges(
        &tables.unresolved,
        &function_starts,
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

    // Data embedded in .text must never be patched: what the symbols call data, and from a
    // jump table in the text to the function that follows it (the compiler puts all tables
    // of a function, and the padding, between the two). That holds for the tables of
    // addresses that 32-bit MSVC code keeps behind its functions as it does for tables of
    // RVAs: the address of such a table is an operand of the code that uses it, so the
    // pointer scan made it a block start, and the block was patched like any other.
    let mut excluded: Vec<(u64, u64)> = ctx
        .text_data_ranges
        .iter()
        .map(|&(start, size)| (start, start.saturating_add(size)))
        .collect();
    excluded.extend(relocated_data_words(
        ctx, data, &swept, code, &region, bitness,
    ));
    let tables_in_text: BTreeSet<u64> = rva_tables
        .in_text
        .iter()
        .copied()
        .chain(tables.in_text.iter().map(|&(start, _)| start))
        // What the code reads through an address of the text that it took is a table
        // like these, whatever it holds.
        .chain(x86_blocks::read_through_an_address(
            &swept.instructions,
            &region,
            true,
        ))
        .collect();
    for &table in &tables_in_text {
        let next_function = function_starts
            .range(table + 1..)
            .next()
            .copied()
            .unwrap_or_else(|| region.end());
        let end = back_in_step(&swept, code, &region, bitness, next_function);
        excluded.push((table, end));
    }
    // The builtins of V8 have to work wherever they lie: V8 copies them when it cannot
    // have its code range near them (see `v8_builtins`).
    let builtins = crate::v8_builtins::in_text(data, region.file_offset, region.size, region.va);
    excluded.extend(builtins.iter().copied());
    crate::v8_builtins::report(&builtins);
    // Nor may what the code reads as data out of its own text, whatever it decodes as.
    // (What a builtin reads is in the builtins.)
    let read_as_data = x86_blocks::read_as_data(&swept.instructions, &region, &builtins);
    excluded.extend(read_as_data.iter().copied());
    crate::disasm::report_read_as_data(&read_as_data);
    let excluded_lookup = crate::ranges::Ranges::new(excluded.clone());
    let is_excluded = |va: u64| excluded_lookup.contains(va);

    // The Go runtime turns a fault on a nil pointer into a panic the program can recover
    // from, and for that it looks up the address of the faulting instruction. So does the
    // runtime of a .NET program compiled ahead of time, for a fault in one of its helpers.
    let faults_in_place = crate::detect::knows_faults_by_address(data);

    let mut result = x86_blocks::emit_blocks(
        &EmitInput {
            text: &region,
            code,
            bitness,
            excluded: &excluded,
            tainted: &tainted,
            keep: None,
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
    // A second look at the plan: the code is followed from the entries that the headers
    // name, and a patch that does not agree with where its instructions begin and end is
    // withdrawn.
    crate::x86_descent::withdraw_what_disagrees(
        &mut result,
        code,
        region.va,
        bitness,
        &named_starts,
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

/// The bytes of `.text` in the file and where they are mapped, if the file holds them all.
fn text_in_file<'a>(ctx: &PeContext, data: &'a [u8]) -> Option<(&'a [u8], TextRegion)> {
    let start = usize::try_from(ctx.text.offset).ok()?;
    let len = usize::try_from(ctx.text.size).ok()?;
    let code = data.get(start..start.checked_add(len)?)?;
    let region = TextRegion {
        va: ctx.text.va,
        file_offset: start,
        size: len,
    };
    Some((code, region))
}

/// Where functions are known to start in the code of a 32-bit image: at its entry point
/// and its exports, at every target of a direct call in the text, and at every address in
/// the code that the COFF symbol table names. An image that still has its symbols names
/// all of its functions that way, and the pieces of functions that the compiler has moved
/// away from them (`name.cold`); in a stripped one the direct calls are what is left.
///
/// [`callee_pop_bytes`] needs them to see where the code of one function ends.
pub fn known_function_starts(data: &[u8], ctx: &PeContext) -> BTreeSet<u64> {
    let mut starts = crate::pe::coff_code_symbol_addresses(data, ctx);
    starts.insert(ctx.entry_point);
    starts.extend(ctx.func_symbols.iter().copied());
    if let Some((code, region)) = text_in_file(ctx, data) {
        let bitness = if ctx.is_64bit { 64 } else { 32 };
        let hints = collect_hints(ctx, data, &region);
        let swept = x86_blocks::sweep(code, region.va, bitness, &hints.seeds);
        starts.extend(direct_call_targets(&swept, &region));
    }
    starts
}

/// The operands of the `ret` instructions that can be reached from `va` in 32-bit code (0
/// for a plain `ret`).
///
/// The code is followed across both sides of a conditional jump and along direct jumps,
/// and with `past_calls` also past every call, as if it came back. A path ends at an
/// indirect jump, at an interrupt, at bytes that are not code, and where it runs on into
/// the start of a function: execution only gets there when the instruction in front of it
/// is a call that does not come back, and what follows such a call is not this function's
/// code.
fn reachable_returns(
    data: &[u8],
    ctx: &PeContext,
    function_starts: &BTreeSet<u64>,
    va: u64,
    past_calls: bool,
) -> BTreeSet<u16> {
    let mut pops: BTreeSet<u16> = BTreeSet::new();
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    // An address, and whether it is reached by running on from the instruction in front of
    // it (and not by a jump).
    let mut work = vec![(va, false)];
    while let Some((ip, ran_on)) = work.pop() {
        if seen.len() >= MAX_FOLLOWED_INSTRUCTIONS {
            break;
        }
        if ran_on && function_starts.contains(&ip) {
            continue;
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
            FlowControl::Next => work.push((instr.next_ip(), true)),
            FlowControl::Call | FlowControl::IndirectCall => {
                if past_calls {
                    work.push((instr.next_ip(), true));
                }
            }
            FlowControl::ConditionalBranch => {
                work.push((instr.next_ip(), true));
                work.push((instr.near_branch_target(), false));
            }
            FlowControl::UnconditionalBranch => {
                if matches!(
                    instr.op0_kind(),
                    OpKind::NearBranch16 | OpKind::NearBranch32
                ) {
                    work.push((instr.near_branch_target(), false));
                }
            }
            FlowControl::Return if instr.mnemonic() == Mnemonic::Ret => {
                pops.insert(if instr.op_count() == 1 {
                    instr.immediate16()
                } else {
                    0
                });
            }
            // An indirect jump, an interrupt or an undefined instruction ends the path.
            _ => {}
        }
    }
    pops
}

/// How many bytes of arguments the 32-bit function at `va` takes off the stack when it
/// returns: the operand of its `ret`. A cdecl function returns with a plain `ret` (0) and
/// leaves the arguments to its caller; a stdcall or fastcall function removes its stack
/// arguments itself (`ret 12`).
///
/// A replace hook returns to the caller in the function's place, so it has to return the
/// same way: with a plain `ret` for a function that ends in `ret 12`, every call would
/// leave the caller's stack pointer 12 bytes from where the caller expects it.
///
/// The number is read from the function's code ([`reachable_returns`]), in two steps.
///
/// 1. The returns that can be reached from `va` without passing a call. Nothing but the
///    function's own code lies on such a path (a direct jump out of it is a tail call, and
///    leads into a function that has to return the same way), so these returns decide
///    where there are any.
/// 2. Otherwise, the returns behind calls as well. A call is passed as if it came back.
///    Behind one that does not (a call of `abort`), the compiler puts nothing, and what
///    follows in the file is the next function, or the next of the pieces that the
///    optimiser moves out of functions. `function_starts` ([`known_function_starts`], of
///    the same image) is what keeps the reading out of there.
///
/// All the returns that a step finds have to agree. A function with no return to read (an
/// import thunk is a single indirect jump; the returns of a `switch` can all lie behind
/// its jump table) is judged by its COFF symbol, whose name carries the calling convention
/// ([`pop_bytes_of_name`]). Where both the code and a name say something, they have to say
/// the same.
///
/// An error means that nothing in the image says how the function returns, or that what
/// it says is not consistent: there is no default.
///
/// What is left open: a function that nothing calls directly and that no symbol names (in
/// a stripped image, one that is only reached through a pointer or a jump) is not known to
/// start where it does. If it follows a call that does not come back, step 2 reads its
/// code as part of the function in front of it. Returns of that function's own that step
/// 2 also finds then give the "more than one way" error when the two differ. Only for a
/// function none of whose returns can be found is the number of the other one taken.
pub fn callee_pop_bytes(
    data: &[u8],
    ctx: &PeContext,
    function_starts: &BTreeSet<u64>,
    va: u64,
) -> Result<u16> {
    let describe = |pop: &u16| match pop {
        0 => "ret".to_string(),
        n => format!("ret {n}"),
    };

    let mut read = None;
    for past_calls in [false, true] {
        let pops = reachable_returns(data, ctx, function_starts, va, past_calls);
        if pops.len() > 1 {
            bail!(
                "the function at 0x{va:x} returns in more than one way ({}), so it is not \
                 clear how many bytes of arguments it removes from the stack{}",
                pops.iter().map(describe).collect::<Vec<_>>().join(", "),
                if past_calls {
                    " (a call in it that never comes back can be the reason: what follows \
                     such a call is the code of another function)"
                } else {
                    ""
                },
            );
        }
        if let Some(&pop) = pops.first() {
            read = Some(pop);
            break;
        }
    }

    let names = crate::pe::coff_symbol_names_at(data, ctx, va);
    let named: BTreeSet<u16> = names
        .iter()
        .filter_map(|name| pop_bytes_of_name(name))
        .collect();
    if let Some(pop) = read {
        if !named.is_empty() && !named.contains(&pop) {
            bail!(
                "the code of the function at 0x{va:x} returns with `{}`, which is not what \
                 its symbol says ({})",
                describe(&pop),
                names.join(", "),
            );
        }
        return Ok(pop);
    }

    // No return to read: go by the name.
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
             indirect jump, as an import thunk and a `switch` do), and the image has no \
             symbol for it that says how it returns"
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
            appended: None,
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

    /// What stands right behind an instruction that only traps may be data that goes with
    /// the trap. It is a block only if something is known to enter it.
    #[test]
    fn what_stands_behind_a_trap_is_a_block_only_if_something_enters_it() {
        // mov eax, 1; ud2; five bytes that decode as `mov ecx, 2`; ret.
        let mut code = vec![0xB8, 1, 0, 0, 0, 0x0F, 0x0B];
        let behind = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0xB9, 2, 0, 0, 0, 0xC3]);
        let result = blocks(&code, vec![]);
        assert_eq!(starts(&result), vec![TEXT_VA]);
        assert_eq!(result.behind_traps, 1);

        // A call of the place says that code begins there.
        code[..5].copy_from_slice(&[0xE8, 2, 0, 0, 0]); // call +2
        let result = blocks(&code, vec![]);
        assert_eq!(starts(&result), vec![TEXT_VA, behind]);
        assert_eq!(result.behind_traps, 0);
    }

    /// A byte behind a trap that decodes as a `nop` is no padding for certain, and what
    /// follows it is a block only if something names it.
    #[test]
    fn what_follows_a_nop_behind_a_trap_is_a_block_only_if_something_names_it() {
        // mov eax, 1; ud2; nop; five bytes that decode as `mov ecx, 2`; ret.
        let mut code = vec![0xB8, 1, 0, 0, 0, 0x0F, 0x0B, 0x90];
        let behind = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0xB9, 2, 0, 0, 0, 0xC3]);
        let result = blocks(&code, vec![]);
        assert_eq!(starts(&result), vec![TEXT_VA]);
        assert_eq!(result.behind_traps, 2);

        // A call of the place says that code begins there.
        code[..5].copy_from_slice(&[0xE8, 3, 0, 0, 0]); // call +3
        let result = blocks(&code, vec![]);
        assert_eq!(starts(&result), vec![TEXT_VA, behind]);
        assert_eq!(result.behind_traps, 1);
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

    /// Two tables of RVAs, each read on its own way to one `add` and one `jmp`: a compiler
    /// that merges the ends of two switches makes this. The instructions that stand in
    /// front of the jump read the first table only. When they decided, the jump counted
    /// as one of known targets, and the place that only the second table names, two bytes
    /// into a block, was patched over.
    #[test]
    fn a_jump_that_two_tables_of_rvas_lead_to_stays_unresolved() {
        let second_table = RDATA_VA_64 + 0x20;
        let rva = |va: u64| ((va - IMAGE_BASE_64) as u32).to_le_bytes();
        let mut code = lea_rip([0x48, 0x8D, 0x15], TEXT_VA_64, IMAGE_BASE_64);
        code.extend_from_slice(&[0x85, 0xC9, 0x75, 0x18]); // test ecx, ecx; jne other
        code.extend_from_slice(&[0x8B, 0x8C, 0x82]); // mov ecx, [rdx + rax*4 + first table]
        code.extend_from_slice(&rva(RDATA_VA_64));
        let tail = code.len();
        code.extend_from_slice(&[0x48, 0x01, 0xD1, 0xFF, 0xE1]); // tail: add rcx, rdx; jmp rcx
        let mut cases = [0u64; 3];
        for (n, bytes) in [
            &[0x83u8, 0xC1, 0x01][..],             // add ecx, 1
            &[0x8D, 0x0C, 0x49],                   // lea ecx, [rcx + rcx*2]
            &[0x83, 0xF1, 0x55, 0x89, 0xC8, 0xC3], // xor ecx, 0x55; mov eax, ecx; ret
        ]
        .into_iter()
        .enumerate()
        {
            cases[n] = code.len() as u64;
            code.extend_from_slice(bytes);
        }
        assert_eq!(code.len(), 0x23, "where `jne other` goes");
        code.extend_from_slice(&[0x8B, 0x8C, 0x82]); // other: mov ecx, [rdx + rax*4 + second]
        code.extend_from_slice(&rva(second_table));
        let back = tail as i64 - (code.len() as i64 + 2);
        code.extend_from_slice(&[0xEB, back as i8 as u8]); // jmp tail
        // What the second table names: a block of two bytes, and the place behind it.
        let block = code.len() as u64;
        code.extend_from_slice(&[0x31, 0xD2, 0x83, 0xC0, 0x63, 0xC3]); // xor edx, edx; add eax, 99; ret
        code.extend_from_slice(&[0xCC; 4]);
        let second = TEXT_VA_64 + code.len() as u64;
        code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xC3]);
        let mut rdata = rva_entries(&cases);
        rdata.resize((second_table - RDATA_VA_64) as usize, 0xFF);
        rdata.extend_from_slice(&rva_entries(&[block, block + 2]));
        rdata.extend_from_slice(&[0xFF; 8]);
        let (ctx, data) = synthetic64(&code, &rdata, &[TEXT_VA_64, second]);

        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        let facts = result.facts.as_ref().expect("facts");
        assert_eq!(facts.tainted, vec![(TEXT_VA_64, second)]);
        let hidden = TEXT_VA_64 + block + 2;
        for b in &result.blocks {
            let end = b.va + b.displaced_len as u64;
            assert!(
                !(b.va < hidden && hidden < end),
                "{hidden:#x}, which the second table names, lies in the window at {:#x}..{end:#x}",
                b.va
            );
        }
        // What the first table names is known all the same.
        for off in cases {
            assert!(
                facts.entries.contains(&(TEXT_VA_64 + off)),
                "case label at +{off} is not an entry point"
            );
        }
        assert!(starts(&result).contains(&second));
    }

    /// The entries of the table lie in `.rdata`, and the jump is resolved through them.
    /// The table of bytes that picks the entry lies in the text: it is data there all the
    /// same, and where the jump goes does not count as known, as it did not before.
    #[test]
    fn an_index_table_in_the_text_is_never_patched_though_the_entries_lie_elsewhere() {
        let rva = |va: u64| ((va - IMAGE_BASE_64) as u32).to_le_bytes();
        let mut code = vec![0x89, 0xD0, 0x83, 0xE0, 0x0F]; // mov eax, edx; and eax, 15
        code.extend_from_slice(&lea_rip(
            [0x4C, 0x8D, 0x05], // lea r8, [rip + __ImageBase]
            TEXT_VA_64 + code.len() as u64,
            IMAGE_BASE_64,
        ));
        code.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x84, 0x00]); // movzx eax, byte [r8+rax+index]
        let index_disp = code.len();
        code.extend_from_slice(&[0; 4]);
        code.extend_from_slice(&[0x45, 0x8B, 0x8C, 0x80]); // mov r9d, [r8 + rax*4 + table]
        code.extend_from_slice(&rva(RDATA_VA_64));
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
        let index = TEXT_VA_64 + code.len() as u64;
        code.extend_from_slice(&[0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 2, 4, 1, 3, 2]);
        code[index_disp..index_disp + 4].copy_from_slice(&rva(index));
        let next_function = TEXT_VA_64 + code.len() as u64;
        code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xC3]);
        let mut rdata = rva_entries(&cases);
        rdata.extend_from_slice(&[0xFF; 8]);
        let (ctx, data) = synthetic64(&code, &rdata, &[TEXT_VA_64, next_function]);

        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        let facts = result.facts.as_ref().expect("facts");
        for b in &result.blocks {
            let end = b.va + b.displaced_len as u64;
            assert!(
                end <= index || b.va >= next_function,
                "the window at {:#x}..{end:#x} overwrites the index table at \
                 {index:#x}..{next_function:#x}",
                b.va
            );
        }
        assert!(
            result
                .skipped
                .iter()
                .any(|&(va, why)| va == index && matches!(why, SkipReason::DataInText)),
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
        assert!(facts.is_tainted(TEXT_VA_64), "{:?}", facts.tainted);
        assert!(starts(&result).contains(&next_function));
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

    /// Two switches whose ends a compiler has merged, with their tables in the text behind
    /// the function: one `add` and one `jmp` for both, and the second load behind the
    /// jump. Returns (code, offset of the function, of the four cases, of the second
    /// table, of the first table, of the function behind them).
    ///
    /// The function lies where the first case of the second table is at RVA 0x10B8: that
    /// table then begins with `B8` and four more bytes, which decode as one instruction
    /// of five bytes. A patch can be put there even in a function whose jump has no known
    /// targets.
    fn merged_rva_switches_in_text() -> (Vec<u8>, u64, [u64; 4], u64, u64, u64) {
        let rva =
            |offset: usize| ((TEXT_VA_64 - IMAGE_BASE_64) as u32 + offset as u32).to_le_bytes();
        let function = 0x93;
        let mut code = vec![0xC3];
        code.resize(function, 0xCC);
        code.extend_from_slice(&lea_rip(
            [0x4C, 0x8D, 0x05], // lea r8, [rip + __ImageBase]
            TEXT_VA_64 + function as u64,
            IMAGE_BASE_64,
        ));
        code.extend_from_slice(&[0x85, 0xC9, 0x75, 0x26]); // test ecx, ecx; jne second
        code.extend_from_slice(&[0x45, 0x8B, 0x8C, 0x80]); // mov r9d, [r8 + rax*4 + first]
        let first_disp = code.len();
        code.extend_from_slice(&[0; 4]);
        let tail = code.len();
        code.extend_from_slice(&[0x4D, 0x01, 0xC1, 0x41, 0xFF, 0xE1]); // tail: add r9, r8; jmp r9
        let mut cases = [0u64; 4];
        for (n, value) in [10u8, 20, 30, 40].into_iter().enumerate() {
            cases[n] = code.len() as u64;
            code.extend_from_slice(&[0xB8, value, 0, 0, 0, 0xC3]); // mov eax, value; ret
        }
        assert_eq!(
            cases[2], 0xB8,
            "where the first case of the second table lies"
        );
        assert_eq!(code.len(), function + 0x31, "where `jne second` goes");
        code.extend_from_slice(&[0x45, 0x8B, 0x8C, 0x80]); // second: mov r9d, [r8 + rax*4 + second]
        let second_disp = code.len();
        code.extend_from_slice(&[0; 4]);
        let back = tail as i64 - (code.len() as i64 + 2);
        code.extend_from_slice(&[0xEB, back as i8 as u8]); // jmp tail
        let second_table = code.len();
        code.extend_from_slice(&rva_entries(&cases[2..]));
        let first_table = code.len();
        code.extend_from_slice(&rva_entries(&cases[..2]));
        code[first_disp..first_disp + 4].copy_from_slice(&rva(first_table));
        code[second_disp..second_disp + 4].copy_from_slice(&rva(second_table));
        code.extend_from_slice(&[0xCC, 0xCC]);
        let next_function = code.len() as u64;
        code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xC3]);
        (
            code,
            function as u64,
            cases,
            second_table as u64,
            first_table as u64,
            next_function,
        )
    }

    /// The table that is read by the load behind the jump lies in front of the other one.
    /// Only the table whose load stands in front of the jump was found, and what was kept
    /// clear of began there: a patch was written over the first entry of the other.
    #[test]
    fn a_table_in_the_text_is_never_patched_wherever_its_entry_is_loaded() {
        let (code, function, cases, second_table, first_table, next_function) =
            merged_rva_switches_in_text();
        assert!(second_table < first_table);
        let starts_of = [
            TEXT_VA_64,
            TEXT_VA_64 + function,
            TEXT_VA_64 + next_function,
        ];
        let (ctx, data) = synthetic64(&code, &[], &starts_of);

        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        let facts = result.facts.as_ref().expect("facts");
        let (tables, behind) = (TEXT_VA_64 + second_table, TEXT_VA_64 + next_function);
        for b in &result.blocks {
            let end = b.va + b.displaced_len as u64;
            assert!(
                end <= tables || b.va >= behind,
                "the window at {:#x}..{end:#x} overwrites the tables at {tables:#x}..{behind:#x}",
                b.va
            );
        }
        // What both tables name is known, and where the jump goes is not.
        for off in cases {
            assert!(
                facts.entries.contains(&(TEXT_VA_64 + off)),
                "case at +{off:#x}"
            );
        }
        assert!(
            facts.is_tainted(TEXT_VA_64 + function),
            "{:?}",
            facts.tainted
        );
        assert!(starts(&result).contains(&behind));
    }

    /// What a read with an index names outside the text is not for this rule, whatever
    /// stands there: a table of RVAs in `.rdata` is the table of the jump that is made
    /// from it, and without such a jump its words are numbers. A place in the code that
    /// one of them happens to name is no entry point for that, and the block around it is
    /// patched whole.
    #[test]
    fn a_read_that_names_rvas_outside_the_text_makes_no_entry_points() {
        // mov eax, [rcx + rdx*4 + table]; ret
        let mut code = vec![0x8B, 0x84, 0x91];
        code.extend_from_slice(&((RDATA_VA_64 - IMAGE_BASE_64) as u32).to_le_bytes());
        code.push(0xC3);
        code.resize(0x10, 0xCC);
        let second = TEXT_VA_64 + code.len() as u64;
        // push rbp; mov rbp, rsp; sub rsp, 0x20; ret
        code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xC3]);
        // The RVA of the `sub`, four bytes into the second function.
        let mut rdata = rva_entries(&[0x14]);
        rdata.extend_from_slice(&[0xFF; 8]);
        let (ctx, data) = synthetic64(&code, &rdata, &[TEXT_VA_64, second]);
        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        let facts = result.facts.as_ref().expect("facts");
        assert!(
            !facts.entries.contains(&(second + 4)),
            "{:x?}",
            facts.entries
        );
        let block = result.blocks.iter().find(|b| b.va == second);
        assert_eq!(block.map(|b| b.displaced_len), Some(8));
    }

    /// A read with an index whose displacement only happens to name a place in the text is
    /// what most such reads are: an array in a large object. Where no RVA of an
    /// instruction stands at that place, nothing is kept clear of. Nor is anything for a
    /// read without an index, whatever stands there: that is no table.
    #[test]
    fn a_displacement_that_names_code_is_no_table_of_rvas() {
        let function = [0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xC3];
        for (what, read) in [
            // mov eax, [rcx + rdx*4 + 0x1010]: the second function is at that RVA, and its
            // first four bytes are no RVA of anything.
            (
                "an index, and code at the place",
                &[0x8B, 0x84, 0x91, 0x10, 0x10, 0, 0][..],
            ),
            // mov eax, [rcx + 0x1020]: the third function is at that RVA, and its first
            // four bytes are the RVA of the second.
            (
                "no index, and an RVA at the place",
                &[0x8B, 0x81, 0x20, 0x10, 0, 0],
            ),
        ] {
            let mut code = read.to_vec();
            code.push(0xC3);
            code.resize(0x10, 0xCC);
            let second = TEXT_VA_64 + code.len() as u64;
            code.extend_from_slice(&function);
            code.resize(0x20, 0xCC);
            let third = TEXT_VA_64 + code.len() as u64;
            // adc [rax], dl; add [rax], al; nop; ret: `10 10 00 00` is RVA 0x1010.
            code.extend_from_slice(&rva_entries(&[0x10]));
            code.extend_from_slice(&[0x90, 0xC3]);
            let (ctx, data) = synthetic64(&code, &[], &[TEXT_VA_64, second, third]);
            let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
            for start in [TEXT_VA_64, second, third] {
                assert!(
                    starts(&result).contains(&start),
                    "{what}: no patch at {start:#x}"
                );
            }
        }
    }

    /// A table of constants in the text that the function reads through its address
    /// (`lea rdx, [rip + table]; mov rax, [rdx + rcx*8]`): nothing is patched from there
    /// to the next function, as for the jump tables that the compiler puts there.
    #[test]
    fn what_the_code_reads_through_an_address_is_never_patched() {
        let mut code = vec![0x48, 0x8D, 0x15, 5, 0, 0, 0, 0x48, 0x8B, 0x04, 0xCA, 0xC3];
        let table = TEXT_VA_64 + code.len() as u64;
        // Bytes that decode as `mov eax, 0xa000000` and more, the last of which ends
        // where the table does: the function behind it is decoded as it is.
        code.extend_from_slice(&[0xB8, 0, 0, 0, 0x0A, 0, 0, 0]);
        code.extend_from_slice(&[0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x90]);
        let second = TEXT_VA_64 + code.len() as u64;
        code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0xC3]);
        let (ctx, data) = synthetic64(&code, &[], &[TEXT_VA_64, second]);
        let result = find_basic_blocks_pe(&ctx, &data, &None).expect("block detection");
        for b in &result.blocks {
            let end = b.va + b.displaced_len as u64;
            assert!(
                end <= table || b.va >= second,
                "the window at {:#x}..{end:#x} overwrites the table at {table:#x}",
                b.va
            );
        }
        assert_eq!(starts(&result), vec![TEXT_VA_64, second]);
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

    /// A PE32 image whose text is `code` and whose COFF symbol table gives each of
    /// `symbols` (a name of eight characters at most, and an offset into the text).
    fn synthetic_with_symbols(code: &[u8], symbols: &[(&str, u32)]) -> (PeContext, Vec<u8>) {
        let (ctx, mut data) = synthetic(code, vec![]);
        // The context says that the COFF header is at offset 0: the symbol table pointer
        // is at +8 and the symbol count at +12.
        let table = data.len() as u32;
        data[8..12].copy_from_slice(&table.to_le_bytes());
        data[12..16].copy_from_slice(&(symbols.len() as u32).to_le_bytes());
        for (name, offset) in symbols {
            let mut record = [0u8; 18];
            record[..name.len()].copy_from_slice(name.as_bytes());
            record[8..12].copy_from_slice(&offset.to_le_bytes());
            record[12] = 1; // section 1: the text
            record[14] = 0x20; // a function
            record[16] = 2; // external
            data.extend_from_slice(&record);
        }
        (ctx, data)
    }

    /// What the function at the start of `code` removes from the stack when it returns,
    /// in an image with `symbols`.
    fn pop_of_symbols(code: &[u8], symbols: &[(&str, u32)]) -> Result<u16> {
        let (ctx, data) = synthetic_with_symbols(code, symbols);
        callee_pop_bytes(&data, &ctx, &known_function_starts(&data, &ctx), TEXT_VA)
    }

    /// As [`pop_of_symbols`], for a stripped image.
    fn pop_of(code: &[u8]) -> Result<u16> {
        pop_of_symbols(code, &[])
    }

    /// As [`pop_of_symbols`], with each of `names` for the function itself.
    fn pop_of_named(code: &[u8], names: &[&str]) -> Result<u16> {
        let symbols: Vec<(&str, u32)> = names.iter().map(|name| (*name, 0)).collect();
        pop_of_symbols(code, &symbols)
    }

    /// A function whose only return lies behind a call, with a path that ends in a call
    /// of something that never comes back. Behind that call, at [`AFTER_NO_RETURN`], the
    /// next function starts (a plain `ret`). With `called`, some code calls that function.
    ///
    /// ```text
    /// 00  call 20            g, which returns
    /// 05  test eax, eax
    /// 07  jne  0c
    /// 09  ret  8
    /// 0c  call 30            h, which does not
    /// 11  ret                the next function
    /// 20  ret                g
    /// 30  jmp  30            h
    /// 32  call 11            (with `called`)
    /// 37  ret
    /// ```
    fn return_behind_a_call(called: bool) -> Vec<u8> {
        let mut code = vec![
            0xE8, 0x1B, 0x00, 0x00, 0x00, // 00
            0x85, 0xC0, // 05
            0x75, 0x03, // 07
            0xC2, 0x08, 0x00, // 09
            0xE8, 0x1F, 0x00, 0x00, 0x00, // 0c
            0xC3, // 11
        ];
        code.resize(0x20, 0xCC);
        code.push(0xC3); // 20
        code.resize(0x30, 0xCC);
        code.extend_from_slice(&[0xEB, 0xFE]); // 30
        if called {
            code.extend_from_slice(&[0xE8, 0xDA, 0xFF, 0xFF, 0xFF, 0xC3]); // 32, 37
        }
        code
    }
    const AFTER_NO_RETURN: u32 = 0x11;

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
    }

    #[test]
    fn the_code_and_the_name_have_to_say_the_same() {
        let ret_12 = [0xC2, 0x0C, 0x00];
        assert_eq!(pop_of_named(&ret_12, &["_f@12"]).unwrap(), 12);
        // A name that says nothing is no objection, and one name that agrees is enough.
        assert_eq!(pop_of_named(&ret_12, &["@f@20"]).unwrap(), 12);
        assert_eq!(pop_of_named(&ret_12, &["_f", "_f@12"]).unwrap(), 12);

        let err = pop_of_named(&ret_12, &["_f"]).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("returns with `ret 12`") && msg.contains("not what its symbol says (_f)"),
            "{msg}"
        );
        let err = pop_of_named(&[0xC3], &["_f@12"]).unwrap_err();
        assert!(format!("{err:#}").contains("returns with `ret`"), "{err:#}");
    }

    #[test]
    fn a_return_that_needs_no_call_decides() {
        // The next function is neither called nor named, so nothing says that it starts
        // behind the call that does not come back. The function's own `ret 8` needs no
        // call to be reached, and that is enough.
        //
        // 00  test eax, eax
        // 02  jne  07
        // 04  ret  8
        // 07  call 10            does not come back
        // 0c  ret                the next function
        // 10  jmp  10
        let mut code = vec![
            0x85, 0xC0, 0x75, 0x03, 0xC2, 0x08, 0x00, 0xE8, 0x04, 0x00, 0x00, 0x00, 0xC3,
        ];
        code.resize(0x10, 0xCC);
        code.extend_from_slice(&[0xEB, 0xFE]);
        assert_eq!(pop_of(&code).unwrap(), 8);
    }

    #[test]
    fn a_call_that_does_not_come_back_does_not_lead_into_the_next_function() {
        // The next function is the target of a call: its code is not read.
        assert_eq!(pop_of(&return_behind_a_call(true)).unwrap(), 8);
        // Or it has a symbol.
        let named = [("_next", AFTER_NO_RETURN)];
        assert_eq!(
            pop_of_symbols(&return_behind_a_call(false), &named).unwrap(),
            8
        );

        // Neither: its `ret` is found next to the function's own `ret 8`, and that is an
        // error, not one of the two.
        let err = pop_of(&return_behind_a_call(false)).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("more than one way (ret, ret 8)") && msg.contains("never comes back"),
            "{msg}"
        );
    }

    #[test]
    fn a_jump_into_another_function_is_a_tail_call_and_is_followed() {
        // 00  jmp  10
        // 10  ret  4             a function of its own: the call at 13 says so
        // 13  call 10
        // 18  ret
        let mut code = vec![0xEB, 0x0E];
        code.resize(0x10, 0xCC);
        code.extend_from_slice(&[0xC2, 0x04, 0x00, 0xE8, 0xF8, 0xFF, 0xFF, 0xFF, 0xC3]);
        let (ctx, data) = synthetic(&code, vec![]);
        let starts = known_function_starts(&data, &ctx);
        assert!(starts.contains(&(TEXT_VA + 0x10)));
        assert_eq!(callee_pop_bytes(&data, &ctx, &starts, TEXT_VA).unwrap(), 4);
    }

    #[test]
    fn where_functions_are_known_to_start() {
        let code = return_behind_a_call(true);
        let (mut ctx, data) = synthetic_with_symbols(&code, &[("_sym", 0x05)]);
        ctx.func_symbols.push(TEXT_VA + 0x09);
        let starts: Vec<u64> = known_function_starts(&data, &ctx)
            .into_iter()
            .map(|va| va - TEXT_VA)
            .collect();
        // The entry point, the symbol, the export, and the three targets of calls.
        assert_eq!(starts, [0x00, 0x05, 0x09, 0x11, 0x20, 0x30]);

        // A call of the next instruction (the way code reads its own address) starts no
        // function: `call +0 ; pop eax ; ret`.
        let (ctx, data) = synthetic(&[0xE8, 0x00, 0x00, 0x00, 0x00, 0x58, 0xC3], vec![]);
        let starts: Vec<u64> = known_function_starts(&data, &ctx).into_iter().collect();
        assert_eq!(starts, [TEXT_VA]);
        assert_eq!(
            callee_pop_bytes(&data, &ctx, &starts.into_iter().collect(), TEXT_VA).unwrap(),
            0
        );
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
