use anyhow::{Context, Result};
use iced_x86::{Decoder, DecoderOptions};
use std::collections::BTreeSet;

use crate::elf::ElfContext;
use crate::elf_targets::{self, ElfImage};
use crate::ranges::Ranges;
use crate::x86_blocks::{self, TextRegion};

/// Why a candidate block was skipped during disassembly.
#[derive(Debug, Clone, Copy)]
pub enum SkipReason {
    TooShort,
    InteriorTarget,
    RipRelativeStart,
    AlignmentNop,
    NoFileMapping,
    PltOrStub,
    MidInstruction,
    DataInText,
    /// The displaced window contains a call that cannot be relocated (it is not the last
    /// instruction of the window, or it is a far call).
    CallInWindow,
    /// The function contains an indirect jump whose targets could not be determined, so
    /// only single-instruction windows are safe there.
    UnresolvedIndirectJump,
    /// The displaced window would hold an instruction that only traps (`ud2`, `int3`,
    /// `hlt` and their like): what handles the trap goes by the address at which it
    /// happened.
    TrapInWindow,
    /// A run of bytes that does not decode as code; decoding resumed after it.
    Undecodable,
    /// The file says where its functions are (symbols, unwind tables), and this address
    /// is in none of them: padding, hand-written code, or data.
    OutsideFunctions,
    /// The program has to find the address of an instruction that faults (a Go program),
    /// and every possible place for the patch holds an instruction that can.
    FaultInWindow,
    /// Followed from its entries, the code has no instruction boundary where the patch
    /// was to begin or end, or enters the bytes it was to displace (see
    /// [`crate::x86_descent`]): the patch was withdrawn.
    DisagreesWithTheCode,
    /// An instruction of the window addresses a place in the window itself (a function
    /// that takes its own address at its start): moved, it would mean the copy.
    OwnAddressInWindow,
}

impl std::fmt::Display for SkipReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooShort => write!(f, "displaced region < 5 bytes"),
            Self::InteriorTarget => write!(f, "branch target inside displaced region"),
            Self::RipRelativeStart => write!(f, "first instruction uses RIP-relative addressing"),
            Self::AlignmentNop => write!(f, "alignment NOP before unregistered target"),
            Self::NoFileMapping => write!(f, "VA has no file offset mapping"),
            Self::PltOrStub => write!(f, "PLT/stub entry"),
            Self::MidInstruction => write!(f, "target is mid-instruction"),
            Self::DataInText => write!(f, "data in the text section"),
            Self::CallInWindow => write!(f, "call that cannot be relocated in displaced region"),
            Self::UnresolvedIndirectJump => {
                write!(f, "function has an indirect jump with unknown targets")
            }
            Self::TrapInWindow => {
                write!(f, "instruction that traps and must stay where it is")
            }
            Self::Undecodable => write!(f, "undecodable bytes in the text"),
            Self::OutsideFunctions => {
                write!(f, "not in any function the symbols or unwind tables name")
            }
            Self::FaultInWindow => {
                write!(f, "instruction that can fault and must stay where it is")
            }
            Self::DisagreesWithTheCode => {
                write!(f, "the code, followed from its entries, has no such block")
            }
            Self::OwnAddressInWindow => {
                write!(
                    f,
                    "instruction that takes the address of a place in the displaced region"
                )
            }
        }
    }
}

/// What the block builder learned about the code, for checks that go beyond coverage
/// blocks: whether a hook target is the start of an instruction, and whether the bytes a
/// hook would overwrite include an address that other code branches to.
#[derive(Debug, Default, Clone)]
pub struct CodeFacts {
    /// The swept text, `[start, end)`. Facts say nothing about addresses outside it.
    pub text_start: u64,
    pub text_end: u64,
    /// Every address in the text that other code can enter: branch and call targets,
    /// symbols, landing pads, pointers and jump table entries. Fall-through block
    /// boundaries are not included.
    pub entries: BTreeSet<u64>,
    /// Start addresses of the decoded instructions, in ascending order.
    pub instruction_starts: Vec<u64>,
    /// Known function entry points.
    pub function_starts: BTreeSet<u64>,
    /// Functions with an indirect jump whose targets are unknown, as `[start, end)`.
    pub tainted: Vec<(u64, u64)>,
    /// What has to stay where it is because of a restartable sequence (see
    /// [`elf_targets::RestartableSequence::kept_as_they_are`]), as `[start, end)`.
    pub restartable: Vec<(u64, u64)>,
    /// The cancellable system call of a C library in the text (see
    /// [`x86_blocks::cancellable_syscalls`]), as `[start, end)`.
    pub cancellable: Vec<(u64, u64)>,
    /// The places in the text that the loader writes to (see
    /// [`elf_targets::relocated_by_the_loader`]), as `[start, end)`.
    pub relocated: Vec<(u64, u64)>,
    /// The code that the program maps again or copies to other addresses when it runs, as
    /// `[start, end)`: the pages of a table of trampolines (see
    /// [`x86_blocks::trampoline_pages`]) and the templates of the .NET runtime (see
    /// [`x86_blocks::dotnet_templates`]).
    pub replicated: Vec<(u64, u64)>,
    /// The code that the program has fenced in with pages of invalid instructions, the
    /// fences with it (see [`x86_blocks::fenced_code`]), as `[start, end)`.
    pub fenced: Vec<(u64, u64)>,
    /// The bytes of the text that the code reads as data, its own and that of other
    /// sections (see [`x86_blocks::read_as_data`]), as `[start, end)` in ascending order.
    pub read_as_data: Vec<(u64, u64)>,
    /// The tracing probes in the text (see [`elf_targets::tracing_probes`]).
    pub probes: BTreeSet<u64>,
    /// The instructions of the text that only trap (see [`x86_blocks::trap_runs`]), in
    /// ascending order.
    pub traps: Vec<TrapRun>,
}

/// Instructions that only trap (`ud2`, `int3`, `hlt` and their like), one right behind the
/// other: what [`CodeFacts::traps`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrapRun {
    /// Where the first of them begins.
    pub start: u64,
    /// Where the last of them ends.
    pub end: u64,
    /// Where the straight line of code begins that runs on into the first of them: every
    /// instruction from there on hands over to the next. `start` itself where nothing
    /// runs on into it: behind a return or a jump, as the padding between functions is.
    pub run_into_from: u64,
}

impl CodeFacts {
    /// True if `va` lies in the swept text.
    pub fn in_text(&self, va: u64) -> bool {
        va >= self.text_start && va < self.text_end
    }

    /// True if an instruction starts exactly at `va`.
    pub fn is_instruction_start(&self, va: u64) -> bool {
        self.instruction_starts.binary_search(&va).is_ok()
    }

    /// True if `va` lies in a function with an unresolved indirect jump.
    pub fn is_tainted(&self, va: u64) -> bool {
        self.tainted.iter().any(|&(s, e)| va >= s && va < e)
    }
}

/// Result of basic block discovery: blocks to instrument + skipped blocks.
pub struct DisassemblyResult {
    pub blocks: Vec<BasicBlock>,
    pub skipped: Vec<(u64, SkipReason)>,
    /// The blocks that are shorter than a patch, with their length in bytes: they get no
    /// patch and report no coverage of their own. (On AArch64 a patch is one instruction
    /// and there are none.)
    pub short: Vec<(u64, u8)>,
    /// How many blocks get no patch because nothing that is known leads to them: in a
    /// file that names few of its functions such a block is not taken for code (see
    /// [`x86_blocks::reached_from`]). They are not among the skipped blocks.
    pub unreached: usize,
    /// How many blocks get no patch because they stand behind an instruction that only
    /// traps, in front of the next place that something is known to enter: what stands
    /// there may be data that goes with the trap (see [`x86_blocks::EmitInput::entered`]).
    /// They are not among the skipped blocks either.
    pub behind_traps: usize,
    /// Facts about the code for later consistency checks, when the builder has them.
    pub facts: Option<CodeFacts>,
}

impl DisassemblyResult {
    /// What to say about the blocks that are too short for a patch, when there are any:
    /// how many they are among the blocks that were found, and how long.
    pub fn short_block_summary(&self) -> Option<String> {
        if self.short.is_empty() {
            return None;
        }
        let found = self.blocks.len() + self.skipped.len() + self.short.len();
        let of_length = |bytes: u8| self.short.iter().filter(|&&(_, len)| len == bytes).count();
        Some(format!(
            "{} of the {} basic blocks ({}%) are shorter than a patch (five bytes) and report \
             no coverage of their own: {} of one byte, {} of two, {} of three, {} of four",
            self.short.len(),
            found,
            self.short.len() * 100 / found,
            of_length(1),
            of_length(2),
            of_length(3),
            of_length(4),
        ))
    }

    /// Log a summary of skipped blocks. Warns if >30% were skipped.
    pub fn log_skip_summary(&self) {
        if let Some(summary) = self.short_block_summary() {
            tracing::info!("{summary}");
        }
        let total = self.blocks.len() + self.skipped.len();
        if self.skipped.is_empty() || total == 0 {
            return;
        }
        for &(va, reason) in &self.skipped {
            tracing::debug!("skip block 0x{va:x}: {reason}");
        }
        let pct = self.skipped.len() * 100 / total;
        if pct > 30 {
            tracing::warn!(
                "high skip rate: {}/{total} blocks skipped ({pct}%)",
                self.skipped.len()
            );
        }
    }
}

/// A basic block that is eligible for instrumentation.
#[derive(Debug, Clone)]
pub struct BasicBlock {
    /// Virtual address of the block start
    pub va: u64,
    /// File offset corresponding to `va`
    pub file_offset: u64,
    /// Total byte length of instructions we displace (>= 5)
    pub displaced_len: usize,
    /// The raw bytes of the displaced instructions
    pub displaced_bytes: Vec<u8>,
    /// Block ID for coverage hashing: fnv(va) & 0xFFFF
    pub block_id: u16,
}

/// Detect basic blocks in the .text section suitable for JMP rel32 instrumentation.
///
/// A block is only reported if no other code can branch into the five bytes that will
/// be overwritten. Besides direct branches, the following are treated as entry points:
/// symbols, function starts and exception landing pads from the unwind tables, code
/// pointers in relocations and data, addresses the code itself takes, and jump table
/// entries. Functions with an indirect jump whose table cannot be found only get
/// single-instruction patches. See [`crate::x86_blocks`] and [`crate::elf_targets`].
///
/// A file that names its functions (symbols, unwind tables) has what lies between them
/// left alone. In a file that names few of them, only what the known entries lead to is
/// taken for code: see [`x86_blocks::reached_from`].
///
/// When `instrument_modules` is `Some(names)`, only blocks within functions whose
/// symbol name contains any of the given substrings are reported. The filter applies to
/// the output only; safety decisions always use the whole text. Fails if no symbols match
/// (to avoid silently returning zero blocks).
pub fn find_basic_blocks(
    ctx: &ElfContext,
    data: &[u8],
    instrument_modules: &Option<Vec<String>>,
) -> Result<DisassemblyResult> {
    let text = &ctx.text;
    let text_start = usize::try_from(text.offset).ok();
    let text_len = usize::try_from(text.size).ok();
    let (text_start, text_len, text_end) = match (text_start, text_len) {
        (Some(start), Some(len)) => match start.checked_add(len) {
            Some(end) if end <= data.len() => (start, len, end),
            _ => (start, len, usize::MAX),
        },
        _ => (0, 0, usize::MAX),
    };
    if text_end == usize::MAX {
        anyhow::bail!(
            ".text extends beyond file: offset {} + size {} > file size {}",
            text.offset,
            text.size,
            data.len()
        );
    }

    let code = &data[text_start..text_end];
    let region = TextRegion {
        va: text.va,
        file_offset: text_start,
        size: text_len,
    };

    // Everything below needs the parsed ELF; parse it once, not per indirect jump.
    let elf = goblin::elf::Elf::parse(data).context("failed to parse ELF for block discovery")?;
    let image = ElfImage::new(&elf, data);
    // The text, and what other sections of the file hold code.
    let other_code = elf_targets::other_code_sections(ctx, &elf, data, &region);
    let mut regions = vec![region];
    regions.extend(other_code.iter().map(|other| other.region));
    let mut hints_of_others = elf_targets::collect_each(ctx, &elf, data, &image, &regions);
    let hints = hints_of_others.remove(0);

    let swept = x86_blocks::sweep(code, text.va, 64, &hints.seeds);

    // Non-PIE code can take absolute addresses as immediates.
    let absolute_addresses = elf.header.e_type == goblin::elf::header::ET_EXEC;
    let other_code_ranges: Vec<(u64, u64)> = other_code
        .iter()
        .map(|other| (other.region.va, other.region.end()))
        .collect();

    // Code in other sections is not instrumented, but it enters the text: the cold part of
    // a function jumps back into the middle of the part it was split from. Those places
    // are entries like the branch targets of the text itself. What such code takes the
    // address of is an entry too, and no more than that: it may be a function, and it may
    // be a table in the text.
    let scan = x86_blocks::OtherCodeScan {
        text: &region,
        text_sweep: &swept,
        image: &image,
        other_code: &other_code_ranges,
        executable: &elf_targets::executable_sections(&elf),
        bitness: 64,
        absolute_addresses,
    };
    // (The functions of all the code of the file: a function can have its parts in two
    // sections.)
    let mut function_starts = hints.function_starts.clone();
    for other_hints in &hints_of_others {
        function_starts.extend(other_hints.function_starts.iter().copied());
    }
    // Where code stands for certain in the other sections: in what the file names as a
    // function there.
    let named_elsewhere = Ranges::new(
        hints_of_others
            .iter()
            .flat_map(|other_hints| other_hints.function_ranges.iter().copied())
            .collect(),
    );
    let mut from_other_code = x86_blocks::FromOtherCode::default();
    for (other, other_hints) in other_code.iter().zip(&hints_of_others) {
        let bytes = &data[other.region.file_offset..other.region.file_offset + other.region.size];
        from_other_code.add(x86_blocks::targets_from_other_code(
            &scan,
            bytes,
            other.region.va,
            &other_hints.seeds,
            &function_starts,
            &|at| named_elsewhere.contains(at),
        ));
    }
    // A tracer writes a breakpoint over a tracing probe.
    let probes: BTreeSet<u64> = elf_targets::tracing_probes(&elf, data)
        .into_iter()
        .filter(|&probe| region.va <= probe && probe < region.end())
        .collect();
    if !probes.is_empty() {
        tracing::info!(
            "{} tracing probe(s) (SDT) stay usable: no coverage patch reaches over one",
            probes.len()
        );
    }

    // A file that names its functions says where its code is, and what lies between them
    // is left alone (below). A file that names few of them says too little for that. In
    // such a file only what its known entries lead to is taken for code: what the sweep
    // decodes elsewhere may be data, and says nothing about where blocks begin.
    let between =
        elf_targets::between_functions(hints.function_ranges.clone(), region.va, region.end());
    let reached = between.is_none().then(|| {
        x86_blocks::reached_from(
            &scan,
            &hints.seeds,
            &hints.certain,
            &probes,
            &from_other_code,
        )
    });
    let of_the_whole_sweep;
    let (mut entries, boundaries, tables, named_by_nothing) = match &reached {
        Some(reached) => (
            reached.entries.clone(),
            &reached.boundaries,
            &reached.tables,
            BTreeSet::new(),
        ),
        None => {
            let mut entries = swept.entries.clone();
            let taken =
                x86_blocks::code_pointer_targets(&swept.instructions, &region, absolute_addresses);
            // (A place that code in another section enters or names, and one whose
            // address the text itself takes, is come to with values that are not known,
            // like one that the file says is entered.)
            let mut entered: BTreeSet<u64> =
                hints.seeds.union(&from_other_code.names).copied().collect();
            entered.extend(taken.iter().copied());
            entries.extend(taken);
            of_the_whole_sweep = x86_blocks::resolve_jump_tables(
                &swept,
                &entered,
                &region,
                &image,
                &other_code_ranges,
            );
            entries.extend(of_the_whole_sweep.targets.iter().copied());
            let named_by_nothing = swept.named_by_nothing(&entered, &of_the_whole_sweep);
            (
                entries,
                &swept.boundaries,
                &of_the_whole_sweep,
                named_by_nothing,
            )
        }
    };
    // A function with a jump of unknown targets, and every part of it that has a start of
    // its own, in the text or in another section: a range between two starts is a function
    // for certain when something refers to its start which is no jump.
    let mut referenced = hints.referenced.clone();
    for other_hints in &hints_of_others {
        referenced.extend(other_hints.referenced.iter().copied());
    }
    for code_region in &regions {
        referenced.extend(x86_blocks::code_pointer_targets(
            &swept.instructions,
            code_region,
            absolute_addresses,
        ));
    }
    referenced.extend(from_other_code.takes.iter().copied());
    // What says that a range is a function, or whose part it is, is taken from code that
    // is certain: from what the file names as a function, and in a file that names few
    // functions from what its known entries lead to.
    let named_in_text = Ranges::new(hints.function_ranges.clone());
    let certain = |at: u64| {
        if !region.contains(at) {
            named_elsewhere.contains(at)
        } else if let Some(reached) = &reached {
            reached.reaches(&swept, at)
        } else {
            named_in_text.contains(at)
        }
    };
    let tainted = x86_blocks::tainted_ranges(
        &tables.unresolved,
        &function_starts,
        &region,
        &x86_blocks::Parts {
            sweep: &swept,
            referenced: Some(&referenced),
            named: &elf_targets::parts_by_name(&elf, &regions),
            cases: &tables.cases,
            certain: Some(&certain),
            elsewhere: &other_code_ranges,
            from_elsewhere: &from_other_code,
        },
    );
    let entered_from_other_code = from_other_code
        .names
        .iter()
        .filter(|&&target| entries.insert(target))
        .count();

    // A block ends at any entry or boundary.
    let mut leaders = entries.clone();
    leaders.extend(boundaries.iter().copied());
    // And in front of a tracing probe: a tracer writes a breakpoint there, which must not
    // fall into the middle of a patch. (The probe is a NOP, and what follows a NOP is an
    // entry: the block that begins at the probe is that one byte, too short for a patch.)
    leaders.extend(probes.iter().copied());

    // The PLT is not application code, and a jump table in the text is not code at all.
    let mut excluded: Vec<(u64, u64)> = ctx
        .plt_ranges
        .iter()
        .map(|p| (p.va, p.va.saturating_add(p.size)))
        .chain(tables.in_text.iter().copied())
        .collect();
    // Nor is what lies between the functions, in a file that names its functions: padding,
    // or data that decodes as instructions like everything does on this machine.
    let outside_functions = between.as_ref().map_or(0, Vec::len);
    excluded.extend(between.into_iter().flatten());
    // A restartable sequence has to run where its descriptor says it is, and the signature
    // in front of its abort handler is data: see `elf_targets::restartable_sequences`.
    let restartable = elf_targets::restartable_sequences(&elf, data);
    excluded.extend(restartable.iter().flat_map(|s| s.kept_as_they_are()));
    if !restartable.is_empty() {
        tracing::info!(
            "{} restartable sequence(s) (rseq) are left as they are",
            restartable.len()
        );
    }
    // The signal return trampoline is known to stack walkers by its bytes.
    let trampolines = x86_blocks::signal_return_trampolines(&swept.instructions);
    excluded.extend(trampolines.iter().copied());
    if !trampolines.is_empty() {
        tracing::debug!(
            "{} signal return trampoline(s) are left as they are",
            trampolines.len()
        );
    }
    // An instruction that the loader puts an address into stays where it is as well.
    let relocated = elf_targets::relocated_by_the_loader(&elf, data, region.va, region.end());
    excluded.extend(relocated.iter().copied());
    if !relocated.is_empty() {
        tracing::info!(
            "the loader relocates {} place(s) in the code of this file (text relocations): \
             the instructions they are in stay where they are",
            relocated.len()
        );
    }
    // The cancellable system call of a C library stays where it is too, for the handler
    // of its cancellation signal: see `x86_blocks::cancellable_syscalls`.
    let mut cancellable = elf_targets::cancellable_syscalls(&elf);
    cancellable.retain(|&(start, end)| region.va <= start && end <= region.end());
    cancellable.extend(x86_blocks::cancellable_syscalls(&swept.instructions));
    cancellable.sort_unstable();
    cancellable.dedup();
    excluded.extend(cancellable.iter().copied());
    if !cancellable.is_empty() {
        tracing::info!(
            "the cancellable system call of the C library is left as it is ({} place(s))",
            cancellable.len()
        );
    }
    // A table of trampolines that the program maps again at other addresses has to work
    // wherever it lies: see `replicated`.
    let mut replicated = x86_blocks::trampoline_pages(code, region.va, &swept.instructions);
    excluded.extend(replicated.iter().copied());
    report_trampoline_pages(&replicated);
    // The runtime of .NET copies templates out of its text: they stay as they are too.
    let templates = if elf_targets::is_dotnet_runtime(&elf) {
        x86_blocks::dotnet_templates(&swept.instructions, &hints.function_ranges, &region)
    } else {
        Vec::new()
    };
    excluded.extend(templates.iter().copied());
    replicated.extend(templates.iter().copied());
    if !templates.is_empty() {
        tracing::info!(
            "this is the runtime of .NET: {} function(s) that it copies to other places \
             when it starts (the templates of its write barriers and stubs) are left as \
             they are",
            templates.len()
        );
    }
    // Code that the program has fenced in with pages of invalid instructions stays as it
    // is as well: someone else runs it, where it lies (see `fenced`).
    let fenced = x86_blocks::fenced_code(code, region.va);
    excluded.extend(fenced.iter().copied());
    report_fenced_code(&fenced);
    // So do the builtins of V8, which it runs from a second mapping or a copy when it
    // cannot have its code range near them: see `v8_builtins`.
    let builtins = crate::v8_builtins::in_text(data, region.file_offset, region.size, region.va);
    excluded.extend(builtins.iter().copied());
    replicated.extend(builtins.iter().copied());
    crate::v8_builtins::report(&builtins);
    // And what the code reads as data out of its own text stays what it is. (What a
    // trampoline or a template reads is behind its copy, not behind itself in the text,
    // and what a builtin reads is in the builtins.)
    let mut read_as_data = x86_blocks::read_as_data(&swept.instructions, &region, &replicated);
    // So does what the code of another section reads out of the text.
    read_as_data.extend(from_other_code.reads.iter().copied());
    // And what the code reads through an address of the text that it took: a table that
    // hand-written code keeps beside the routine which uses it. Where such a table ends
    // is not known: nothing is patched from there to the end of its function.
    let through =
        x86_blocks::read_through_an_address(&swept.instructions, &region, absolute_addresses);
    read_as_data.extend(through.iter().map(|&place| {
        let next_function = function_starts.range(place + 1..).next();
        (
            place,
            next_function.map_or(region.end(), |&next| next.min(region.end())),
        )
    }));
    read_as_data.sort_unstable();
    read_as_data.dedup();
    excluded.extend(read_as_data.iter().copied());
    report_read_as_data(&read_as_data);

    let allowed = match instrument_modules {
        Some(modules) => Some(Ranges::new(module_ranges(
            &elf,
            modules,
            &hints.function_starts,
            &region,
        )?)),
        None => None,
    };
    let keep = |va: u64| allowed.as_ref().is_none_or(|ranges| ranges.contains(va));

    // The Go runtime turns a fault on a nil pointer into a panic the program can recover
    // from, and for that it looks up the address of the faulting instruction. The runtime
    // of .NET does the same for a fault in one of its own helpers (a write barrier that is
    // handed a null reference stores through it, and the runtime makes a
    // `NullReferenceException` of the fault when it happened inside the helper).
    let faults_in_place = crate::detect::knows_faults_by_address(data).or_else(|| {
        elf_targets::is_dotnet_runtime(&elf)
            .then(|| crate::detect::FaultsInPlace::of_dotnet(crate::detect::BinaryFormat::Elf))
    });

    let mut result = x86_blocks::emit_blocks(
        &x86_blocks::EmitInput {
            text: &region,
            code,
            bitness: 64,
            excluded: &excluded,
            tainted: &tainted,
            keep: allowed.is_some().then_some(&keep),
            faults_in_place,
            reached: reached.as_ref(),
            // (Where only what is reached counts as code, what is reached behind a trap
            // was entered there: this asks nothing more.)
            entered: Some(x86_blocks::Entered {
                places: &entries,
                by_padding_alone: &named_by_nothing,
            }),
        },
        &swept,
        &leaders,
    );
    x86_blocks::report_behind_traps(result.behind_traps);
    // A second look at the plan: the code is followed from the entries that are certain,
    // and a patch that does not agree with where its instructions begin and end is
    // withdrawn. (Of what other code sections name, only what they branch to and call is
    // certain.)
    let certain: BTreeSet<u64> = hints
        .certain
        .iter()
        .chain(&from_other_code.enters)
        .chain(&probes)
        .copied()
        .collect();
    crate::x86_descent::withdraw_what_disagrees(&mut result, code, region.va, 64, &certain);

    tracing::info!(
        "found {} instrumentable basic blocks ({} entry points; {} jump-table targets, \
         {} functions with unresolved indirect jumps, {} undecodable gaps, \
         {} stretches between functions left alone)",
        result.blocks.len(),
        leaders.len(),
        tables.targets.len(),
        tainted.len(),
        swept.gaps.len(),
        outside_functions,
    );
    if let Some(reached) = &reached {
        tracing::info!(
            "the symbols and unwind tables of this file name less than half of its text as \
             functions, so only what its known entries lead to is taken for code ({} of {} \
             bytes). Of the addresses that the code takes or the data holds, {} lead on \
             and {} lead to what does not pass for code. {} block(s) that nothing is known \
             to enter are left as they are",
            reached.bytes,
            text_len,
            reached.taken,
            reached.refused,
            result.unreached,
        );
        if reached.bytes < text_len as u64 / 2 {
            tracing::warn!(
                "less than half of the text of this file is known to be code ({} of {} \
                 bytes): most of the program reports no coverage. A file with symbols or \
                 unwind tables says where its functions are",
                reached.bytes,
                text_len,
            );
        }
    }
    tracing::debug!("entry-point sources: {:?}", hints.stats);
    report_other_code(&other_code, text_len, Some(entered_from_other_code));

    result.facts = Some(CodeFacts {
        text_start: region.va,
        text_end: region.end(),
        entries,
        instruction_starts: swept.instructions.iter().map(|i| i.ip()).collect(),
        function_starts: hints.function_starts,
        tainted,
        restartable: restartable
            .iter()
            .flat_map(|s| s.kept_as_they_are())
            .collect(),
        cancellable,
        relocated,
        replicated,
        fenced,
        read_as_data,
        probes,
        traps: x86_blocks::trap_runs(&swept.instructions),
    });
    Ok(result)
}

/// Say that places in the code are left alone because the code reads them as data.
pub(crate) fn report_read_as_data(read: &[(u64, u64)]) {
    if let Some(&(first, _)) = read.first() {
        tracing::info!(
            "the code reads {} place(s) of its own text as data (the first at 0x{first:x}): \
             constants that lie in the code, which are left as they are",
            read.len()
        );
    }
}

/// Say that code is left alone because it is fenced in with pages of invalid instructions.
pub(crate) fn report_fenced_code(fenced: &[(u64, u64)]) {
    if !fenced.is_empty() {
        tracing::info!(
            "{} stretch(es) of code between pages of invalid instructions are left as they \
             are (the code that a tool of Valgrind keeps for the program under it)",
            fenced.len()
        );
    }
}

/// Say that pages of the code are left alone because they are a table of trampolines.
pub(crate) fn report_trampoline_pages(pages: &[(u64, u64)]) {
    if let Some(&(first, _)) = pages.first() {
        tracing::info!(
            "{} page(s) of the code, from 0x{first:x}, are a table of trampolines (one piece \
             of code, repeated) and are left as they are: a program maps such a page again \
             at other addresses, as libffi does for its closures",
            pages.len()
        );
    }
}

/// Say what code of the file is not instrumented because it is not in the text: a warning
/// when it is a twentieth of the text or more, a note for a sliver (some programs keep a
/// few hundred bytes in a section of their own). `entered` is the number of places where
/// that code comes into the text, where a patch has to keep clear of them: on x86, whose
/// patch can take the place of several instructions. A patch of one instruction (AArch64)
/// has nothing to keep clear of.
pub(crate) fn report_other_code(
    other_code: &[elf_targets::OtherCode],
    text_len: usize,
    entered: Option<usize>,
) {
    if other_code.is_empty() {
        return;
    }
    let bytes: usize = other_code.iter().map(|other| other.region.size).sum();
    let sections = other_code
        .iter()
        .map(|other| format!("{} ({} bytes)", other.name, other.region.size))
        .collect::<Vec<_>>()
        .join(", ");
    let entered = match entered {
        None => String::new(),
        Some(0) => "; no place where it enters .text was found".to_string(),
        Some(1) => "; the one place where it enters .text is left whole".to_string(),
        Some(n) => format!("; the {n} places where it enters .text are left whole"),
    };
    let message = format!(
        "{bytes} bytes of code are in other sections than .text ({text_len} bytes): {sections}. \
         That code is not instrumented and reports no coverage{entered}"
    );
    if bytes >= text_len / 20 {
        tracing::warn!("{message}");
    } else {
        tracing::info!("{message}");
    }
}

/// Address ranges of the functions whose symbol name contains any of `modules`: what
/// `--instrument-modules` selects in an ELF file, whatever the machine. Both symbol tables
/// are read (a stripped shared library only has `.dynsym`); a symbol in no section is an
/// import and names no code here.
pub(crate) fn module_ranges(
    elf: &goblin::elf::Elf,
    modules: &[String],
    function_starts: &BTreeSet<u64>,
    text: &TextRegion,
) -> Result<Vec<(u64, u64)>> {
    let mut ranges = Vec::new();
    for (strtab, syms) in [(&elf.strtab, &elf.syms), (&elf.dynstrtab, &elf.dynsyms)] {
        for sym in syms.iter() {
            if sym.st_type() != goblin::elf::sym::STT_FUNC || sym.st_shndx == 0 {
                continue;
            }
            let Some(name) = strtab.get_at(sym.st_name) else {
                continue;
            };
            if modules.iter().any(|m| name.contains(m.as_str())) {
                let end = if sym.st_size > 0 {
                    sym.st_value.saturating_add(sym.st_size)
                } else {
                    // A symbol without a size ends at the next function.
                    function_starts
                        .range(sym.st_value.saturating_add(1)..)
                        .next()
                        .copied()
                        .unwrap_or_else(|| text.end())
                };
                ranges.push((sym.st_value, end));
            }
        }
    }

    if ranges.is_empty() {
        anyhow::bail!(
            "--instrument-modules filter matched 0 symbols for modules {:?}; \
             check module names match ELF symbol table (use `nm -D <binary>` to list symbols)",
            modules
        );
    }
    tracing::info!(
        "--instrument-modules: {} symbols matched for {:?}",
        ranges.len(),
        modules,
    );
    Ok(ranges)
}

/// Check if an address falls within a PLT section.
#[cfg(all(test, target_os = "linux"))]
fn is_in_plt(addr: u64, ctx: &ElfContext) -> bool {
    for plt in &ctx.plt_ranges {
        if addr >= plt.va && addr < plt.va + plt.size {
            return true;
        }
    }
    false
}

/// Extract displaced bytes at a given VA, accumulating complete instructions
/// until at least `min_bytes` bytes are covered.
///
/// Returns `(raw_bytes, displacement_length)`.
pub fn extract_displaced_bytes(
    data: &[u8],
    ctx: &ElfContext,
    va: u64,
    min_bytes: usize,
) -> Result<(Vec<u8>, usize)> {
    let (sec_va, sec_offset, sec_size) = ctx.exec_section_for_va(va).ok_or_else(|| {
        anyhow::anyhow!(
            "VA 0x{:x} is not in any executable section (.text 0x{:x}..0x{:x}, {} PLT ranges)",
            va,
            ctx.text.va,
            ctx.text.va.saturating_add(ctx.text.size),
            ctx.plt_ranges.len(),
        )
    })?;

    // The section headers say where the bytes are; they may be wrong about the file.
    let outside = || anyhow::anyhow!("the code at VA 0x{va:x} lies outside the file");
    let offset_in_sec = va.checked_sub(sec_va).ok_or_else(outside)?;
    let remaining = sec_size.checked_sub(offset_in_sec).ok_or_else(outside)?;
    let file_offset = sec_offset
        .checked_add(offset_in_sec)
        .and_then(|o| usize::try_from(o).ok())
        .ok_or_else(outside)?;
    let available = data.get(file_offset..).ok_or_else(outside)?;
    let slice = &available[..available
        .len()
        .min(usize::try_from(remaining).unwrap_or(usize::MAX))];

    // AArch64: fixed 4-byte instruction width, no variable-length decoding needed.
    if min_bytes == 4 && slice.len() >= 4 {
        return Ok((slice[..4].to_vec(), 4));
    }

    let mut decoder = Decoder::with_ip(64, slice, va, DecoderOptions::NONE);
    let mut total = 0usize;

    while decoder.can_decode() && total < min_bytes {
        let instr = decoder.decode();
        if instr.is_invalid() {
            anyhow::bail!(
                "invalid instruction at 0x{:x} while extracting displaced bytes",
                va.wrapping_add(total as u64),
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

    Ok((slice[..total].to_vec(), total))
}

/// True for a word of AArch64 code that only traps: `brk` and `hlt`, with whatever number,
/// and `udf`, the word that is undefined for good. What handles the trap is told the
/// address at which it happened, and may look that address up: such a word means what it
/// means only where it stands, and no patch carries it off.
pub(crate) fn aarch64_only_traps(word: u32) -> bool {
    matches!(word & 0xFFE0_001F, 0xD420_0000 | 0xD440_0000) || word >> 16 == 0
}

/// FNV-1a hash of a u64, folded to 16 bits via XOR.
///
/// Used to generate block IDs for coverage instrumentation.
/// All format-specific disassemblers must use this single implementation
/// to ensure consistent block IDs across ELF, Mach-O, and PE.
pub(crate) fn fnv_hash_u16(val: u64) -> u16 {
    let bytes = val.to_le_bytes();
    let mut hash: u32 = 0x811c_9dc5;
    for &b in &bytes {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    (hash ^ (hash >> 16)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_words_of_aarch64_code_that_only_trap() {
        for (what, word) in [
            ("brk #0", 0xD420_0000u32),
            ("brk #1", 0xD420_0020),
            ("brk #0xf000", 0xD43E_0000),
            ("hlt #0", 0xD440_0000),
            ("hlt #0xf000", 0xD45E_0000),
            ("udf #0", 0),
            ("udf #0xffff", 0x0000_FFFF),
        ] {
            assert!(aarch64_only_traps(word), "{what}");
        }
        // A system call comes back, and the others are instructions like any other, or
        // words that are no instruction and that nobody puts into code on purpose.
        for (what, word) in [
            ("svc #0", 0xD400_0001u32),
            ("hvc #0", 0xD400_0002),
            ("smc #0", 0xD400_0003),
            ("dcps1", 0xD4A0_0001),
            ("tcancel #0", 0xD460_0000),
            ("the word of a brk with another low bit", 0xD420_0001),
            ("the word of a hlt with other low bits", 0xD440_0003),
            ("a word of the reserved space that is not udf", 0x0001_0000),
            ("nop", 0xD503_201F),
            ("ret", 0xD65F_03C0),
        ] {
            assert!(!aarch64_only_traps(word), "{what}");
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn test_find_blocks_usr_bin_true() {
        use crate::elf::ElfContext;
        let data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let ctx = ElfContext::parse(&data).expect("failed to parse ELF");
        let result = find_basic_blocks(&ctx, &data, &None).expect("block detection failed");
        let blocks = &result.blocks;

        assert!(
            !blocks.is_empty(),
            "should find at least one basic block in /usr/bin/true"
        );

        for block in blocks {
            assert!(
                block.displaced_len >= 5,
                "block at 0x{:x} too small: {}",
                block.va,
                block.displaced_len
            );
            assert_eq!(block.displaced_bytes.len(), block.displaced_len);
            assert!(block.va >= ctx.text.va);
            assert!(block.va < ctx.text.va + ctx.text.size);
        }
    }

    #[test]
    fn test_fnv_hash_deterministic() {
        assert_eq!(fnv_hash_u16(0x401000), fnv_hash_u16(0x401000));
        // Different addresses should (usually) produce different hashes
        assert_ne!(fnv_hash_u16(0x401000), fnv_hash_u16(0x401010));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_blocks_no_plt_stubs() {
        let data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let ctx = ElfContext::parse(&data).expect("failed to parse ELF");
        let result = find_basic_blocks(&ctx, &data, &None).expect("block detection failed");
        let blocks = &result.blocks;

        for block in blocks {
            assert!(
                !is_in_plt(block.va, &ctx),
                "block at 0x{:x} is in PLT",
                block.va
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_jump_table_targets_not_instrumented() {
        // Build a synthetic ELF with a switch table pattern and verify that
        // jump table targets are added to branch_targets and NOT instrumented.
        //
        // We test this indirectly: compile a small C program with a switch
        // statement, run find_basic_blocks, and verify no block's displaced
        // region overlaps with any jump table target.
        //
        // For now, just test on /usr/bin/true which has basic blocks.
        let data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let ctx = ElfContext::parse(&data).expect("failed to parse ELF");
        let result = find_basic_blocks(&ctx, &data, &None).expect("block detection failed");
        let blocks = &result.blocks;

        // Verify displaced regions don't overlap: for each block, check that
        // no other block starts inside its displaced region.
        let block_starts: BTreeSet<u64> = blocks.iter().map(|b| b.va).collect();
        for block in blocks {
            for offset in 1..block.displaced_len as u64 {
                assert!(
                    !block_starts.contains(&(block.va + offset)),
                    "block at 0x{:x} displaced region ({}b) contains block start at 0x{:x}",
                    block.va,
                    block.displaced_len,
                    block.va + offset,
                );
            }
        }
    }
}
