//! Format-independent x86 / x86-64 basic block discovery.
//!
//! Coverage instrumentation overwrites the first five bytes of a basic block with a
//! `JMP rel32`. That is only safe if no other code can branch into those five bytes.
//! Most targets are visible in the instruction stream, but some are not:
//!
//! * jump table case labels,
//! * computed-goto labels and function pointers,
//! * exception landing pads,
//! * return addresses of calls.
//!
//! The pieces here are shared by the ELF, Mach-O and PE block builders:
//!
//! 1. [`sweep`]: a linear sweep that records every address that can be entered
//!    other than by falling through (the *leaders*), and skips over undecodable bytes.
//! 2. [`code_pointer_targets`] and [`resolve_jump_tables`]: further leaders found by
//!    looking at how code takes addresses, and by reading jump tables.
//! 3. [`tainted_ranges`]: functions containing an indirect jump whose targets are still
//!    unknown. Inside them only single-instruction patches are allowed, because with one
//!    instruction there is no interior address for a hidden branch to land on.
//! 4. [`emit_blocks`]: turns all of that into patchable blocks.
//!
//! A format supplies its own *seeds* (symbols, unwind-table function starts, landing
//! pads, pointers in data, ...), which are also resynchronisation points.
//!
//! The sweep takes every byte of the text for code. Where nothing else says what is code
//! and what is data, [`reached_from`] does: only what the known entries lead to counts.

use std::collections::BTreeSet;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};

use crate::disasm::{BasicBlock, DisassemblyResult, SkipReason, fnv_hash_u16};
use crate::ranges::Ranges;
use crate::x86_reloc::{CallShape, classify_window};

/// Bytes a patch needs: a `JMP rel32`.
const PATCH_LEN: usize = 5;
/// How many instructions to look back from an indirect jump for its table setup.
const JUMP_LOOKBACK: usize = 64;
/// Upper bound on the entries read from one jump table.
const MAX_TABLE_ENTRIES: usize = 4096;

/// A contiguous run of code in the file and in memory.
#[derive(Debug, Clone, Copy)]
pub struct TextRegion {
    pub va: u64,
    pub file_offset: usize,
    pub size: usize,
}

impl TextRegion {
    pub fn end(&self) -> u64 {
        self.va.saturating_add(self.size as u64)
    }

    pub fn contains(&self, va: u64) -> bool {
        va >= self.va && va < self.end()
    }
}

/// Read access to the loaded image by virtual address, for reading jump tables.
pub trait ImageView {
    /// File-backed bytes starting at `va`, up to the end of the mapping containing it.
    fn slice_from(&self, va: u64) -> Option<&[u8]>;

    /// Exactly `len` bytes at `va`, if they are all file-backed.
    fn read(&self, va: u64, len: usize) -> Option<&[u8]> {
        self.slice_from(va)?.get(..len)
    }
}

/// Result of the linear sweep.
pub struct Sweep {
    /// Decoded instructions in address order.
    pub instructions: Vec<Instruction>,
    /// Addresses in the text that other code can enter: branch and call targets, and the
    /// seeds supplied by the caller. A patch must not cut through one of these.
    pub entries: BTreeSet<u64>,
    /// Addresses that merely end a block, such as the instruction after a conditional
    /// branch. They are reached by falling through, so a patch that relocates the whole
    /// window together is not harmed by one, but a coverage block still ends at one.
    pub boundaries: BTreeSet<u64>,
    /// Ranges that could not be decoded and were skipped.
    pub gaps: Vec<(u64, u64)>,
}

impl Sweep {
    /// Entries and boundaries together: every place a basic block can start or end.
    pub fn leaders(&self) -> BTreeSet<u64> {
        self.entries.union(&self.boundaries).copied().collect()
    }

    /// True if an instruction starts exactly at `va`.
    pub fn is_instruction_start(&self, va: u64) -> bool {
        self.instructions
            .binary_search_by_key(&va, |i| i.ip())
            .is_ok()
    }
}

fn is_nop(instr: &Instruction) -> bool {
    matches!(instr.mnemonic(), Mnemonic::Nop | Mnemonic::Fnop)
}

/// The cancellable system call of a C library among `instructions` (64-bit code in
/// ascending order), as `[start, end)` ranges.
///
/// A thread that is cancelled while it sleeps in a system call has to be woken up, and
/// one that is cancelled just before it makes the call must not go to sleep. musl and
/// glibc (2.41 and later) treat the two as one case. Every cancellable call goes through
/// one small routine, which looks at the cancellation flag of the thread and then makes
/// the system call:
///
/// ```text
///     mov  (%rdi), %eax        the flag
///     test ...
///     jne  <cancel>
///     mov  ...                 the arguments go to their registers
///     syscall
///     ret
/// ```
///
/// and the handler of the signal that carries a cancellation request asks whether the
/// program counter of the interrupted thread lies in that routine, before the `ret`. If
/// it does, the thread is cancelled there and then. If it does not, the thread is
/// elsewhere and will come to look at the flag.
///
/// An instruction of the routine that runs in a trampoline is not in the routine for
/// that handler. A request that arrives while the thread is there, with the flag already
/// looked at, is not acted on: the thread makes its system call and sleeps, for good if
/// nothing else wakes it. So the routine stays where it is.
///
/// It is hand-written assembly in both libraries and has kept this shape; in a file
/// with symbols `elf_targets::cancellable_syscalls` finds it by name as well. Code of
/// this shape that is something else loses the coverage of its two blocks.
pub fn cancellable_syscalls(instructions: &[Instruction]) -> Vec<(u64, u64)> {
    /// The most `mov` instructions between the branch and the system call (six arguments
    /// and the number of the call take nine in both libraries).
    const MOST_MOVES: usize = 16;
    let loads_the_flag = |i: &Instruction| {
        i.mnemonic() == Mnemonic::Mov
            && i.op0_kind() == OpKind::Register
            && i.op0_register() == Register::EAX
            && i.op1_kind() == OpKind::Memory
            && i.memory_base() == Register::RDI
            && i.memory_index() == Register::None
            && i.memory_displacement64() == 0
    };
    // A move between registers, or between a register and the stack of the caller.
    let moves_an_argument = |i: &Instruction| {
        i.mnemonic() == Mnemonic::Mov
            && (0..i.op_count()).all(|n| match i.op_kind(n) {
                OpKind::Register => true,
                OpKind::Memory => {
                    i.memory_base() == Register::RSP && i.memory_index() == Register::None
                }
                _ => false,
            })
    };
    let follows = |pair: &[Instruction]| pair[0].next_ip() == pair[1].ip();

    let mut found = Vec::new();
    for (at, first) in instructions.iter().enumerate() {
        if !loads_the_flag(first) {
            continue;
        }
        let rest = &instructions[at..];
        let moves = rest
            .iter()
            .skip(3)
            .take_while(|i| moves_an_argument(i))
            .count();
        let Some(routine) = rest.get(..3 + moves + 2) else {
            continue;
        };
        if rest[1].mnemonic() == Mnemonic::Test
            && rest[2].flow_control() == FlowControl::ConditionalBranch
            && (1..=MOST_MOVES).contains(&moves)
            && routine[3 + moves].mnemonic() == Mnemonic::Syscall
            && routine[3 + moves + 1].mnemonic() == Mnemonic::Ret
            && routine.windows(2).all(follows)
        {
            found.push((first.ip(), routine[3 + moves].next_ip()));
        }
    }
    found
}

/// The signal return trampolines among `instructions` (64-bit code in ascending order),
/// as `[start, end)` ranges: `mov $15, %rax; syscall`, the `__restore_rt` of a C library.
///
/// A signal handler returns into this code, and that return address is how a stack
/// walker knows that the frame above is a signal frame: a debugger and the unwinder of
/// GCC compare the bytes at the address with exactly these nine when nothing else tells
/// them (a stripped file; musl has no unwind information for the routine). With a patch
/// over them the frame is not recognised, and a backtrace out of a signal handler stops
/// there or goes astray.
pub fn signal_return_trampolines(instructions: &[Instruction]) -> Vec<(u64, u64)> {
    /// `rt_sigreturn`.
    const SIGRETURN: u64 = 15;
    /// The length of `mov $imm32, %rax` in the form that is compared (`48 c7 c0`).
    const MOV_LEN: usize = 7;
    instructions
        .windows(2)
        .filter(|pair| {
            let (mov, syscall) = (&pair[0], &pair[1]);
            mov.mnemonic() == Mnemonic::Mov
                && mov.len() == MOV_LEN
                && mov.op0_kind() == OpKind::Register
                && mov.op0_register() == Register::RAX
                && mov.op1_kind() == OpKind::Immediate32to64
                && mov.immediate(1) == SIGRETURN
                && syscall.mnemonic() == Mnemonic::Syscall
                && mov.next_ip() == syscall.ip()
        })
        .map(|pair| (pair[0].ip(), pair[1].next_ip()))
        .collect()
}

/// The code that `code` (at `text_va`) has fenced in with pages of `ud2`, as
/// `[start, end)` ranges that begin with the first fence and end with the second: what a
/// tool of Valgrind keeps for the program under it (see [`crate::fenced`]). A run of
/// `ud2` begins wherever its two bytes stand.
pub fn fenced_code(code: &[u8], text_va: u64) -> Vec<(u64, u64)> {
    crate::fenced::code(code, text_va, [0x0F, 0x0B], 1)
}

/// The pages of `code` (at `text_va`, decoded to `instructions` in ascending order) that
/// are a table of trampolines which the program maps again at other addresses, as
/// `[start, end)` ranges: see [`crate::replicated`].
///
/// A page that one piece of code fills is such a table when the piece reads something at
/// a distance from itself and leaves through a register or through memory. That is what
/// a trampoline does which is the same as its neighbours byte for byte and yet goes to a
/// place of its own. Padding fills pages too, and so do functions that the compiler made
/// a hundred times alike (a page of `ret`, or of one and the same forwarding function):
/// those work on what they are given, not on where they stand.
pub fn trampoline_pages(
    code: &[u8],
    text_va: u64,
    instructions: &[Instruction],
) -> Vec<(u64, u64)> {
    crate::replicated::repeated_pages(code, text_va)
        .into_iter()
        .map(|page| (page, page.saturating_add(crate::replicated::PAGE as u64)))
        .filter(|&(start, end)| {
            let first = instructions.partition_point(|i| i.ip() < start);
            let page = || instructions[first..].iter().take_while(|i| i.ip() < end);
            page().any(|i| i.flow_control() == FlowControl::IndirectBranch)
                && page().any(|i| i.is_ip_rel_memory_operand())
        })
        .collect()
}

/// The bytes of the text that its own code reads as data, as `[start, end)` ranges in
/// ascending order: what an instruction addresses relative to itself
/// (`mov table(%rip), %rax`) or by a plain address, when that lies in the text.
///
/// A compiler keeps its constants out of the code, but not everything is written by a
/// compiler. The code generator of V8 takes a 64-bit constant that an earlier instruction
/// of the same function has as its operand from there: `movabs $constant, %r12` first,
/// and further down `mov -0xcdf(%rip), %r12`, which reads the last eight bytes of that
/// `movabs`. The builtins it generates are part of every program that has V8 in it.
/// Hand-written code keeps tables beside the routine that uses them. Such bytes have to
/// stay what they are: under a patch the read gets the bytes of a jump.
///
/// The instructions in `elsewhere` are not asked: the trampolines of a table that is
/// mapped again at other addresses (see [`trampoline_pages`]) read what lies behind that
/// mapping, not what lies behind the table in the text.
pub fn read_as_data(
    instructions: &[Instruction],
    text: &TextRegion,
    elsewhere: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    let elsewhere = Ranges::new(elsewhere.to_vec());
    let mut read: Vec<(u64, u64)> = instructions
        .iter()
        .filter(|i| !elsewhere.contains(i.ip()))
        .filter_map(|i| {
            // `lea` takes the address and reads nothing; how much is read from it later
            // is not known here.
            let size = i.memory_size().size() as u64;
            if size == 0 || i.mnemonic() == Mnemonic::Lea {
                return None;
            }
            let address = if i.is_ip_rel_memory_operand() {
                i.ip_rel_memory_address()
            } else if (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory)
                && i.memory_base() == Register::None
                && i.memory_index() == Register::None
                && !matches!(i.memory_segment(), Register::FS | Register::GS)
            {
                i.memory_displacement64()
            } else {
                return None;
            };
            (text.va <= address && address < text.end())
                .then(|| (address, address.saturating_add(size).min(text.end())))
        })
        .collect();
    read.sort_unstable();
    read.dedup();
    read
}

/// The functions among `functions` (address ranges, in any order) that the runtime of .NET
/// copies out of its text, as `[start, end)` ranges: the templates of its write barriers
/// and of the stubs through which methods are called.
///
/// A write barrier is made for the heap as it is when the program starts: the runtime
/// copies one of several templates to where the barrier is called and writes the bounds
/// of the heap into the copy, over 64-bit placeholders (`movabs $0xf0f0f0f0f0f0f0f0, %rax`)
/// which it expects to find there. A stub is a few instructions that take what they need
/// from a page of data at a fixed distance behind the page they are copied to; in the
/// text that distance leads into other code. A template with a patch in it is copied with
/// the patch, which leads nowhere from the copy, and a placeholder under a patch is gone.
pub fn dotnet_templates(
    instructions: &[Instruction],
    functions: &[(u64, u64)],
    text: &TextRegion,
) -> Vec<(u64, u64)> {
    /// What the runtime writes real values over: one byte, eight times.
    const PLACEHOLDERS: [u64; 2] = [0xF0F0_F0F0_F0F0_F0F0, 0xCDCD_CDCD_CDCD_CDCD];
    /// A template is a few instructions. The function of the runtime that checks the
    /// placeholders has them as operands too, and is no template.
    const LONGEST_TEMPLATE: u64 = 512;
    let is_placeholder = |i: &Instruction| {
        (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Immediate64)
            && PLACEHOLDERS.contains(&i.immediate64())
    };
    let reads_the_text = |i: &Instruction| {
        i.is_ip_rel_memory_operand()
            && i.mnemonic() != Mnemonic::Lea
            && text.va <= i.ip_rel_memory_address()
            && i.ip_rel_memory_address() < text.end()
    };
    let marked: Vec<u64> = instructions
        .iter()
        .filter(|i| is_placeholder(i) || reads_the_text(i))
        .map(|i| i.ip())
        .collect();
    let mut templates: Vec<(u64, u64)> = functions
        .iter()
        .copied()
        .filter(|&(start, end)| {
            let first = marked.partition_point(|&ip| ip < start);
            end.saturating_sub(start) <= LONGEST_TEMPLATE
                && marked.get(first).is_some_and(|&ip| ip < end)
        })
        .collect();
    templates.sort_unstable();
    templates.dedup();
    templates
}

/// The address that `instr` names as the place it goes to: the target of a jump or of a
/// conditional jump, the callee of a call, and the fallback of an `xbegin`, which is
/// entered when a transaction aborts. The instruction after a call is *not* one: the
/// window rules deal with return addresses instead.
pub(crate) fn direct_target(instr: &Instruction) -> Option<u64> {
    match instr.flow_control() {
        FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch => {
            Some(instr.near_branch_target())
        }
        // (A system call is a call as well, and names no address.)
        FlowControl::Call if instr.is_call_near() => Some(instr.near_branch_target()),
        FlowControl::XbeginXabortXend if instr.mnemonic() == Mnemonic::Xbegin => {
            Some(instr.near_branch_target())
        }
        _ => None,
    }
}

/// True if whatever follows `instr` starts a new block.
fn ends_block(instr: &Instruction) -> bool {
    matches!(
        instr.flow_control(),
        FlowControl::ConditionalBranch
            | FlowControl::UnconditionalBranch
            | FlowControl::Return
            | FlowControl::Exception
            | FlowControl::Interrupt
            | FlowControl::IndirectBranch
            | FlowControl::IndirectCall
            | FlowControl::XbeginXabortXend
    )
}

/// Decode `code` (mapped at `text_va`) and collect leaders.
///
/// `seeds` are addresses known to be entered from elsewhere. Those inside the text
/// become leaders, and decoding resumes at the next one after an undecodable byte
/// instead of giving up on the rest of the text.
pub fn sweep(code: &[u8], text_va: u64, bitness: u32, seeds: &BTreeSet<u64>) -> Sweep {
    let text_end = text_va.saturating_add(code.len() as u64);
    let in_text = |a: u64| a >= text_va && a < text_end;

    let mut entries: BTreeSet<u64> = seeds.iter().copied().filter(|&a| in_text(a)).collect();
    // The first instruction of the text is always a block start.
    entries.insert(text_va);
    let mut boundaries: BTreeSet<u64> = BTreeSet::new();

    let mut decoder = Decoder::with_ip(bitness, code, text_va, DecoderOptions::NONE);
    let mut instructions = Vec::new();
    let mut gaps = Vec::new();
    let mut prev_was_nop = false;

    while decoder.can_decode() {
        let here = text_va + decoder.position() as u64;
        let instr = decoder.decode();
        if instr.is_invalid() {
            // Skip to the next address known to be code; never guess byte by byte.
            let next_known = entries
                .range(here + 1..)
                .next()
                .into_iter()
                .chain(boundaries.range(here + 1..).next())
                .min()
                .copied();
            match next_known {
                Some(next) if decoder.set_position((next - text_va) as usize).is_ok() => {
                    decoder.set_ip(next);
                    gaps.push((here, next));
                    prev_was_nop = false;
                    continue;
                }
                _ => {
                    gaps.push((here, text_end));
                    break;
                }
            }
        }

        // endbr64/endbr32 mark indirect branch targets (function entries, jump table
        // destinations). Treat each one as a block boundary.
        if matches!(instr.mnemonic(), Mnemonic::Endbr64 | Mnemonic::Endbr32) {
            entries.insert(instr.ip());
        }

        // Compilers pad with NOPs before jump table targets, function entries and loop
        // headers. The first non-NOP after padding may be an indirect branch target.
        if prev_was_nop && !is_nop(&instr) {
            entries.insert(instr.ip());
        }
        prev_was_nop = is_nop(&instr);

        if let Some(target) = direct_target(&instr).filter(|&a| in_text(a)) {
            entries.insert(target);
        }
        // Whatever follows a block-ending instruction starts a new block. Only a branch
        // target or the like can make it an entry, and that was recorded above or by
        // whoever supplied the seeds.
        if ends_block(&instr) && in_text(instr.next_ip()) {
            boundaries.insert(instr.next_ip());
        }

        instructions.push(instr);
    }

    Sweep {
        instructions,
        entries,
        boundaries,
        gaps,
    }
}

/// Addresses inside the text that the code itself takes: `lea reg, [rip+label]`
/// (function pointers, computed-goto labels) and, when `absolute_addresses` is set,
/// immediates and absolute displacements that equal a text address (non-PIE code).
///
/// Anything found is a place another instruction may jump or call to indirectly.
pub fn code_pointer_targets(
    instructions: &[Instruction],
    text: &TextRegion,
    absolute_addresses: bool,
) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    for instr in instructions {
        pointers_taken(instr, text, absolute_addresses, &mut out);
    }
    out
}

/// The addresses in `text` that `instr` takes (see [`code_pointer_targets`]).
fn pointers_taken(
    instr: &Instruction,
    text: &TextRegion,
    absolute_addresses: bool,
    out: &mut BTreeSet<u64>,
) {
    if instr.mnemonic() == Mnemonic::Lea && instr.is_ip_rel_memory_operand() {
        let a = instr.ip_rel_memory_address();
        if text.contains(a) {
            out.insert(a);
        }
    }
    if !absolute_addresses {
        return;
    }
    for op in 0..instr.op_count() {
        match instr.op_kind(op) {
            OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64 => {
                let v = instr.immediate(op);
                if text.contains(v) {
                    out.insert(v);
                }
            }
            OpKind::Memory
                if instr.memory_base() == Register::None
                    && instr.memory_index() == Register::None =>
            {
                let v = instr.memory_displacement64();
                if text.contains(v) {
                    out.insert(v);
                }
            }
            _ => {}
        }
    }
}

/// What a scan of code needs to know about the file: of code outside the text
/// ([`targets_from_other_code`]), and of the text for what is reached in it
/// ([`reached_from`]).
pub struct OtherCodeScan<'a> {
    pub text: &'a TextRegion,
    /// The sweep of the text: a jump table entry counts if an instruction starts there.
    pub text_sweep: &'a Sweep,
    pub image: &'a dyn ImageView,
    /// Where the file has code besides the text, as `[start, end)`.
    pub other_code: &'a [(u64, u64)],
    /// Where the file has code at all, the text and the PLT included: what a jump or a
    /// call of real code can go to ([`reached_from`]).
    pub executable: &'a [(u64, u64)],
    pub bitness: u32,
    /// Non-PIE code can take absolute addresses as immediates.
    pub absolute_addresses: bool,
}

/// The addresses in the text that code in another section of the file enters: what it
/// branches to and calls, what it takes the address of, and what it jumps to through a
/// table.
///
/// A file can keep code outside the section the rewrite works on: BOLT and
/// `-z keep-text-section-prefix` put the cold parts of functions into sections of their
/// own, and a program can name a section itself. That code is not instrumented, but it
/// jumps back into the middle of the functions it was split from, and a patch must not
/// cut through such a place any more than through a branch target of the text itself.
///
/// `code` is the other section, mapped at `va`; `seeds` are addresses in it that are known
/// to start code (functions, landing pads), where decoding resumes after bytes that are
/// no instruction. Nothing of the section is kept but the targets.
pub fn targets_from_other_code(
    scan: &OtherCodeScan<'_>,
    code: &[u8],
    va: u64,
    seeds: &BTreeSet<u64>,
) -> BTreeSet<u64> {
    let text = scan.text;
    let other_code = Ranges::new(scan.other_code.to_vec());
    let end = va.saturating_add(code.len() as u64);
    let mut targets = BTreeSet::new();
    // The instructions before the current one, for the search for a jump table.
    let mut lookback: Vec<Instruction> = Vec::with_capacity(2 * JUMP_LOOKBACK);
    let mut decoder = Decoder::with_ip(scan.bitness, code, va, DecoderOptions::NONE);
    while decoder.can_decode() {
        let here = va + decoder.position() as u64;
        let instr = decoder.decode();
        if instr.is_invalid() {
            // On to the next address known to be code; never guess byte by byte.
            lookback.clear();
            match seeds.range(here + 1..end).next() {
                Some(&next) if decoder.set_position((next - va) as usize).is_ok() => {
                    decoder.set_ip(next);
                    continue;
                }
                _ => break,
            }
        }
        // What the sweep of the text itself takes for an entry (see `sweep`).
        let branches = match instr.flow_control() {
            FlowControl::ConditionalBranch
            | FlowControl::UnconditionalBranch
            | FlowControl::Call => true,
            FlowControl::XbeginXabortXend => instr.mnemonic() == Mnemonic::Xbegin,
            _ => false,
        };
        if branches && text.contains(instr.near_branch_target()) {
            targets.insert(instr.near_branch_target());
        }
        pointers_taken(&instr, text, scan.absolute_addresses, &mut targets);
        let recent = &lookback[lookback.len().saturating_sub(JUMP_LOOKBACK)..];
        if let Some(candidates) = table_candidates(&instr, recent, text) {
            for table in candidates {
                let (entries, _) =
                    read_table(table, text, scan.image, Some(scan.text_sweep), &other_code);
                targets.extend(entries);
            }
        }

        if lookback.len() == 2 * JUMP_LOOKBACK {
            lookback.drain(..JUMP_LOOKBACK);
        }
        lookback.push(instr);
    }
    targets
}

/// Jump table targets found, and the indirect jumps whose targets are still unknown.
#[derive(Default)]
pub struct JumpTables {
    pub targets: BTreeSet<u64>,
    /// Addresses of indirect `jmp` instructions for which no table was found.
    pub unresolved: Vec<u64>,
    /// The tables that lie in the text itself, as `[start, end)` of the entries that were
    /// read. The sweep took those bytes for instructions; they must never be patched.
    pub in_text: Vec<(u64, u64)>,
}

/// How a candidate jump table is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Table {
    /// 32-bit signed offsets relative to the table's own address (position independent).
    Relative(u64),
    /// Absolute addresses of `size` bytes each (4 or 8).
    Absolute(u64, usize),
}

impl Table {
    /// Where the table starts and how large one entry is.
    fn layout(self) -> (u64, u64) {
        match self {
            Table::Relative(base) => (base, 4),
            Table::Absolute(base, size) => (base, size as u64),
        }
    }
}

/// Find jump tables behind indirect `jmp` instructions and read their targets.
///
/// For each `jmp reg` or indexed `jmp [mem]`, the preceding instructions are searched
/// for the table's address (a RIP-relative `lea`, or an absolute displacement), and the
/// table is read as long as its entries are valid instruction starts in the text.
/// A jump through a plain pointer (`jmp [rip+x]`, `jmp [reg+disp]`) is a tail call, not a
/// switch, and is ignored.
///
/// `other_code` is where the file has code besides the text, as `[start, end)`. A function that was split
/// (by BOLT, say) has the entries for its cold parts there, in between those for the
/// text: such an entry does not end the table.
pub fn resolve_jump_tables(
    sweep: &Sweep,
    text: &TextRegion,
    image: &dyn ImageView,
    other_code: &[(u64, u64)],
) -> JumpTables {
    let other_code = &Ranges::new(other_code.to_vec());
    let mut out = JumpTables::default();
    for (idx, jmp) in sweep.instructions.iter().enumerate() {
        if let Some(found) = table_jump(sweep, idx, text, image, other_code) {
            out.add(jmp.ip(), found);
        }
    }
    out
}

/// What the tables behind one indirect jump hold.
struct TableJump {
    /// The targets that were read. None: the targets of the jump are unknown.
    targets: Vec<u64>,
    /// The tables that lie in the text, as in [`JumpTables::in_text`].
    in_text: Vec<(u64, u64)>,
}

impl JumpTables {
    /// Take in what was found for the indirect jump at `jmp`.
    fn add(&mut self, jmp: u64, found: TableJump) {
        if found.targets.is_empty() {
            self.unresolved.push(jmp);
        }
        self.targets.extend(found.targets);
        self.in_text.extend(found.in_text);
    }
}

/// The tables that instruction `idx` of `sweep` jumps through, read. `None` if it is no
/// jump through a table (see [`table_candidates`]).
fn table_jump(
    sweep: &Sweep,
    idx: usize,
    text: &TextRegion,
    image: &dyn ImageView,
    other_code: &Ranges,
) -> Option<TableJump> {
    let insns = &sweep.instructions;
    let lookback = &insns[idx.saturating_sub(JUMP_LOOKBACK)..idx];
    let candidates = table_candidates(&insns[idx], lookback, text)?;
    let mut found = TableJump {
        targets: Vec::new(),
        in_text: Vec::new(),
    };
    let stated = stated_table(&insns[idx]);
    for table in candidates {
        let (entries, mut read) = read_table(table, text, image, Some(sweep), other_code);
        if Some(table) == stated {
            // The jump itself says where its table is, so the words there are data,
            // whatever the sweep made of them and of what follows: it took the table for
            // instructions, and where the code behind a table begins is where the last of
            // those happened to end. A word that names a place in the code is part of
            // the table then, an instruction start by the sweep or not. The first word is
            // read by the jump whatever it holds.
            read = read
                .max(read_table(table, text, image, None, other_code).1)
                .max(1);
        } else if entries.is_empty() {
            continue;
        }
        let (base, entry_size) = table.layout();
        if text.contains(base) {
            let end = base.saturating_add(read as u64 * entry_size);
            found.in_text.push((base, end));
        }
        found.targets.extend(entries);
    }
    Some(found)
}

/// The table that a jump names by itself: `jmp [index * 8 + table]`, an address and an
/// index and no register that something before the jump would have had to set.
fn stated_table(jmp: &Instruction) -> Option<Table> {
    (jmp.mnemonic() == Mnemonic::Jmp
        && jmp.op0_kind() == OpKind::Memory
        && jmp.memory_base() == Register::None
        && jmp.memory_index() != Register::None)
        .then(|| {
            Table::Absolute(
                jmp.memory_displacement64(),
                jmp.memory_index_scale() as usize,
            )
        })
}

/// The tables `jmp` may go through, judged by the instructions before it. `None` if `jmp`
/// is no jump through a table: not an indirect `jmp`, or one through a plain pointer.
fn table_candidates(
    jmp: &Instruction,
    lookback: &[Instruction],
    text: &TextRegion,
) -> Option<BTreeSet<Table>> {
    if jmp.mnemonic() != Mnemonic::Jmp || jmp.flow_control() != FlowControl::IndirectBranch {
        return None;
    }
    let mut candidates: BTreeSet<Table> = BTreeSet::new();
    match jmp.op0_kind() {
        OpKind::Memory => {
            let base = jmp.memory_base();
            if matches!(base, Register::RIP | Register::EIP) || jmp.memory_index() == Register::None
            {
                return None; // a pointer call-through, not a switch
            }
            let scale = jmp.memory_index_scale() as usize;
            if base == Register::None {
                candidates.insert(Table::Absolute(jmp.memory_displacement64(), scale));
            } else {
                add_base_candidates(
                    lookback,
                    base,
                    jmp.memory_displacement64(),
                    scale,
                    text,
                    &mut candidates,
                );
            }
        }
        OpKind::Register => collect_register_jump_candidates(lookback, text, &mut candidates),
        _ => return None,
    }
    Some(candidates)
}

/// Candidates for `jmp [base + idx*scale + disp]` where `base` was set by a RIP-relative `lea`.
fn add_base_candidates(
    lookback: &[Instruction],
    base: Register,
    disp: u64,
    scale: usize,
    text: &TextRegion,
    out: &mut BTreeSet<Table>,
) {
    for i in lookback.iter().rev() {
        if i.mnemonic() == Mnemonic::Lea
            && i.is_ip_rel_memory_operand()
            && i.op0_kind() == OpKind::Register
            && i.op0_register().full_register() == base.full_register()
        {
            let t = i.ip_rel_memory_address();
            if !text.contains(t) {
                out.insert(Table::Absolute(t.wrapping_add(disp), scale));
            }
            return;
        }
    }
}

/// Candidates for `jmp reg`: the register was computed from a table lookup somewhere in
/// the preceding instructions.
fn collect_register_jump_candidates(
    lookback: &[Instruction],
    text: &TextRegion,
    out: &mut BTreeSet<Table>,
) {
    for i in lookback {
        // lea reg, [rip+T] with T in data: a base for a relative or an absolute table.
        if i.mnemonic() == Mnemonic::Lea && i.is_ip_rel_memory_operand() {
            let t = i.ip_rel_memory_address();
            if !text.contains(t) {
                out.insert(Table::Relative(t));
                out.insert(Table::Absolute(t, 8));
            }
        }
        // An indexed load, e.g. `mov rax, [tbl + rcx*8]` or `movsxd rax, [rdx + rcx*4]`.
        for op in 0..i.op_count() {
            if i.op_kind(op) == OpKind::Memory
                && i.memory_index() != Register::None
                && !matches!(i.memory_base(), Register::RIP | Register::EIP)
            {
                let scale = i.memory_index_scale() as usize;
                if i.memory_base() == Register::None {
                    out.insert(Table::Absolute(i.memory_displacement64(), scale));
                } else {
                    let ahead = lookback
                        .iter()
                        .take_while(|j| j.ip() < i.ip())
                        .cloned()
                        .collect::<Vec<_>>();
                    add_base_candidates(
                        &ahead,
                        i.memory_base(),
                        i.memory_displacement64(),
                        scale,
                        text,
                        out,
                    );
                }
            }
        }
    }
}

/// Read a table: the entries that are valid instruction starts in the text, and how many
/// entries were read. An entry for code in another section of the file (`other_code`) is
/// read over; the first entry that is neither ends the table. Without a `sweep` to say
/// where instructions start, every address in the text counts as one.
fn read_table(
    table: Table,
    text: &TextRegion,
    image: &dyn ImageView,
    sweep: Option<&Sweep>,
    other_code: &Ranges,
) -> (Vec<u64>, usize) {
    let mut targets = Vec::new();
    let mut read = 0;
    for n in 0..MAX_TABLE_ENTRIES {
        let target = match table {
            Table::Relative(base) => {
                let Some(raw) = image.read(base.wrapping_add(4 * n as u64), 4) else {
                    break;
                };
                let off = i32::from_le_bytes(raw.try_into().expect("4 bytes"));
                (base as i64).wrapping_add(off as i64) as u64
            }
            Table::Absolute(base, 8) => {
                let Some(raw) = image.read(base.wrapping_add(8 * n as u64), 8) else {
                    break;
                };
                u64::from_le_bytes(raw.try_into().expect("8 bytes"))
            }
            Table::Absolute(base, 4) => {
                let Some(raw) = image.read(base.wrapping_add(4 * n as u64), 4) else {
                    break;
                };
                u32::from_le_bytes(raw.try_into().expect("4 bytes")) as u64
            }
            Table::Absolute(..) => break,
        };
        if text.contains(target) && sweep.is_none_or(|sweep| sweep.is_instruction_start(target)) {
            targets.push(target);
        } else if !other_code.contains(target) {
            break;
        }
        read = n + 1;
    }
    (targets, read)
}

/// The functions containing an unresolved indirect jump, as `[start, end)` ranges.
///
/// `function_starts` are the known function entry points. A function runs from the
/// greatest start at or below the jump to the next start.
pub fn tainted_ranges(
    unresolved: &[u64],
    function_starts: &BTreeSet<u64>,
    text: &TextRegion,
) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = unresolved
        .iter()
        .map(|&j| {
            let start = function_starts
                .range(..=j)
                .next_back()
                .copied()
                .unwrap_or(text.va);
            let end = function_starts
                .range(j + 1..)
                .next()
                .copied()
                .unwrap_or_else(|| text.end());
            (start, end)
        })
        .collect();
    ranges.sort_unstable();
    ranges.dedup();
    ranges
}

/// True if the instruction behind `instr` runs once `instr` has: not behind a jump that
/// is always taken, a return, or an instruction that only traps (`ud2`, `int3`, `hlt`). A
/// call is taken to come back, and so is a system call.
pub(crate) fn runs_on(instr: &Instruction) -> bool {
    match instr.flow_control() {
        FlowControl::UnconditionalBranch
        | FlowControl::IndirectBranch
        | FlowControl::Return
        | FlowControl::Exception => false,
        // `int $0x80` is a system call. `int3`, `int1` and `into` are traps.
        FlowControl::Interrupt => instr.mnemonic() == Mnemonic::Int,
        _ => instr.mnemonic() != Mnemonic::Hlt,
    }
}

/// The part of a sweep that the entries which are known lead to: see [`reached_from`].
pub struct Reached {
    /// For every instruction of the sweep, in its order, whether it is reached.
    instructions: Vec<bool>,
    /// The entries that the reached part of the sweep has: what [`Sweep::entries`],
    /// [`code_pointer_targets`] and the targets of [`resolve_jump_tables`] are together
    /// for a sweep that is taken whole.
    pub entries: BTreeSet<u64>,
    /// [`Sweep::boundaries`], of the reached instructions alone.
    pub boundaries: BTreeSet<u64>,
    /// The jump tables of the reached jumps: their targets, and the jumps whose targets
    /// are unknown. The tables that lie in the text are those of every jump of the sweep:
    /// a table is not patched, whoever uses it.
    pub tables: JumpTables,
    /// What the instructions that are not reached branch to, call, take the address of
    /// and jump to through a table. Those are no entries and start no block: they may
    /// come from data. They may also be what they look like (a function whose address is
    /// only ever taken is not reached, and it calls others), so no patch reaches over one.
    pub kept_clear: BTreeSet<u64>,
    /// How many bytes of the text the reached instructions are.
    pub bytes: u64,
    /// How many addresses that are not certain to be code (the code takes them, or the
    /// data of the file holds them) led on, because what they lead to passes for code.
    pub taken: usize,
    /// How many such addresses led nowhere: what lies there does not pass for code.
    pub refused: usize,
}

impl Reached {
    /// Entries and boundaries together, as [`Sweep::leaders`].
    pub fn leaders(&self) -> BTreeSet<u64> {
        self.entries.union(&self.boundaries).copied().collect()
    }

    /// Where the reached instructions that begin with instruction `first` of `insns` end,
    /// at `limit` at the latest: in front of the first instruction that is not reached,
    /// or of bytes that are no instruction.
    fn end_of_run(&self, insns: &[Instruction], first: usize, limit: u64) -> u64 {
        let mut last = first;
        while let Some(next) = insns.get(last + 1).filter(|next| next.ip() < limit) {
            if !self.instructions[last + 1] || next.ip() != insns[last].next_ip() {
                return insns[last].next_ip();
            }
            last += 1;
        }
        limit
    }
}

/// An address in the text that an instruction takes without going there.
struct Taken {
    address: u64,
    /// The register that holds the address afterwards, if it is put into one.
    into: Option<Register>,
}

/// The address in `text` that `instr` takes the way code takes the address of a function:
/// `lea reg, [rip+label]`, and where `absolute_addresses` is set (non-PIE code) a `mov` or
/// a `push` of an immediate that is an address of the text. The other immediates and the
/// absolute displacements that [`pointers_taken`] finds are operands of arithmetic and
/// places that are read.
fn address_taken(
    instr: &Instruction,
    text: &TextRegion,
    absolute_addresses: bool,
) -> Option<Taken> {
    let address = match instr.mnemonic() {
        Mnemonic::Lea if instr.is_ip_rel_memory_operand() => instr.ip_rel_memory_address(),
        Mnemonic::Mov | Mnemonic::Push if absolute_addresses => {
            let last = instr.op_count().checked_sub(1)?;
            match instr.op_kind(last) {
                OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64 => {
                    instr.immediate(last)
                }
                _ => return None,
            }
        }
        _ => return None,
    };
    let into = (instr.mnemonic() != Mnemonic::Push && instr.op0_kind() == OpKind::Register)
        .then(|| instr.op0_register().full_register());
    text.contains(address).then_some(Taken { address, into })
}

/// True if one of the instructions that follow instruction `at` in a row reads or writes
/// memory at an address made from `register`, before the register is given another value
/// and before the row ends at a jump or a call. That is what is done with the address of
/// a table, not with that of a function: `lea rdx, [rip+table]`, `mov eax, [rdx+rax*4]`.
fn addresses_memory_next(insns: &[Instruction], at: usize, register: Register) -> bool {
    /// How far the use of an address is looked for.
    const AHEAD: usize = 12;
    let same = |r: Register| r != Register::None && r.full_register() == register;
    for pair in insns[at..].windows(2).take(AHEAD) {
        let (before, instr) = (&pair[0], &pair[1]);
        if instr.ip() != before.next_ip() {
            return false;
        }
        let memory = (0..instr.op_count()).any(|n| instr.op_kind(n) == OpKind::Memory);
        if memory
            && instr.mnemonic() != Mnemonic::Lea
            && (same(instr.memory_base()) || same(instr.memory_index()))
        {
            return true;
        }
        let replaced = instr.op0_kind() == OpKind::Register
            && same(instr.op0_register())
            && matches!(
                instr.mnemonic(),
                Mnemonic::Mov
                    | Mnemonic::Lea
                    | Mnemonic::Pop
                    | Mnemonic::Movzx
                    | Mnemonic::Movsx
                    | Mnemonic::Movsxd
                    | Mnemonic::Xchg
            );
        if replaced || instr.flow_control() != FlowControl::Next {
            return false;
        }
    }
    false
}

/// True if `instr` is one that the code of a program does not contain, so that bytes
/// which decode as it are data: an instruction that only the kernel may run or that
/// reads and writes ports, a far jump, call or return, a software interrupt other than
/// the old system call, a load of a segment register or a look at the descriptor tables,
/// and what two zero bytes decode as (`add [rax], al`).
///
/// `hlt` is for the kernel alone too, and it is what programs put where they must never
/// get to: it passes.
fn not_of_a_program(instr: &Instruction) -> bool {
    use iced_x86::Code;
    let mnemonic = instr.mnemonic();
    if mnemonic == Mnemonic::Hlt {
        return false;
    }
    let far = instr.is_jmp_far()
        || instr.is_call_far()
        || instr.is_jmp_far_indirect()
        || instr.is_call_far_indirect();
    let interrupt = match mnemonic {
        Mnemonic::Int => instr.immediate8() != 0x80,
        Mnemonic::Int1 | Mnemonic::Into => true,
        _ => false,
    };
    let segment_loaded = matches!(mnemonic, Mnemonic::Mov | Mnemonic::Pop)
        && instr.op0_kind() == OpKind::Register
        && instr.op0_register().is_segment_register();
    let zeros = instr.code() == Code::Add_rm8_r8
        && instr.len() == 2
        && instr.memory_base() == Register::RAX
        && instr.op1_register() == Register::AL;
    instr.is_privileged()
        || far
        || interrupt
        || segment_loaded
        || zeros
        || matches!(
            mnemonic,
            Mnemonic::Retf
                | Mnemonic::Iret
                | Mnemonic::Iretd
                | Mnemonic::Iretq
                | Mnemonic::Sgdt
                | Mnemonic::Sidt
                | Mnemonic::Sldt
                | Mnemonic::Str
                | Mnemonic::Smsw
                | Mnemonic::Lar
                | Mnemonic::Lsl
                | Mnemonic::Verr
                | Mnemonic::Verw
        )
}

/// Decides whether what an address leads to passes for code: see [`reached_from`].
struct Claims<'a> {
    insns: &'a [Instruction],
    text: &'a TextRegion,
    /// Where the file has code at all.
    executable: Ranges,
    /// What the code reads as data ([`read_as_data`]).
    read: Ranges,
    /// For every instruction, the last claim that looked at it.
    seen_by: Vec<u32>,
    claim: u32,
    /// The instructions at which a claim began that did not pass.
    refused: BTreeSet<usize>,
}

impl Claims<'_> {
    /// So many instructions without anything that speaks against them are code.
    const ENOUGH: usize = 100_000;

    fn index_of(&self, va: u64) -> Option<usize> {
        self.insns.binary_search_by_key(&va, |i| i.ip()).ok()
    }

    /// Whether what instruction `start` leads to passes for code. Followed is what runs
    /// on and what is jumped to, through the instructions that are not `reached` yet (the
    /// others have passed); a call is looked at and not followed. It does not pass when
    ///
    /// * the address is read as data, or the claim began there before and did not pass;
    /// * one of the instructions is not of a program ([`not_of_a_program`]);
    /// * one runs on into bytes that are no instruction, or over the end of the text;
    /// * one jumps to or calls a place in the text where the sweep has no instruction,
    ///   or a place outside the code of the file;
    /// * one lies across an address of `out_of_step`: a place that is known to be
    ///   entered, and where the sweep has no instruction. Data in front of that place
    ///   was decoded into it.
    fn passes(&mut self, start: usize, reached: &[bool], out_of_step: &BTreeSet<u64>) -> bool {
        let passes = !self.refused.contains(&start)
            && !self.read.contains(self.insns[start].ip())
            && self.leads_to_code(start, reached, out_of_step);
        if !passes {
            self.refused.insert(start);
        }
        passes
    }

    /// What [`Claims::passes`] follows.
    fn leads_to_code(
        &mut self,
        start: usize,
        reached: &[bool],
        out_of_step: &BTreeSet<u64>,
    ) -> bool {
        self.claim += 1;
        let mut looked_at = 0usize;
        let mut work = vec![start];
        while let Some(mut at) = work.pop() {
            while !reached[at] && std::mem::replace(&mut self.seen_by[at], self.claim) != self.claim
            {
                looked_at += 1;
                if looked_at > Self::ENOUGH {
                    return true;
                }
                let instr = &self.insns[at];
                let across = out_of_step
                    .range(instr.ip() + 1..instr.next_ip())
                    .next()
                    .is_some();
                if across || not_of_a_program(instr) {
                    return false;
                }
                if let Some(target) = direct_target(instr) {
                    let goes_to_code = if self.text.contains(target) {
                        let index = self.index_of(target);
                        if instr.flow_control() != FlowControl::Call {
                            work.extend(index);
                        }
                        index.is_some()
                    } else {
                        self.executable.contains(target)
                    };
                    if !goes_to_code {
                        return false;
                    }
                }
                if !runs_on(instr) {
                    break;
                }
                match self.insns.get(at + 1) {
                    Some(next) if next.ip() == instr.next_ip() => at += 1,
                    _ => return false,
                }
            }
        }
        true
    }
}

/// What of the text the entries that are known lead to.
///
/// The sweep decodes the text from its first byte to its last, and whatever it decodes
/// is taken for code. A file that names its functions puts that right: what lies between
/// them is left alone. A file that names few of them has nothing to put it right with,
/// and its text need not be code throughout. JavaScriptCore keeps the number of every
/// operation of its interpreter in the four bytes in front of the routine for it. Decoded
/// as instructions, those bytes run on into the routine: what follows them is decoded
/// out of step, and a patch at such an instruction cuts a real one in two. The routine
/// itself is reached through a table that the program fills when it starts. Nothing in
/// the file leads to it.
///
/// So in such a file an instruction of the sweep counts as code only if something that is
/// known leads to it:
///
/// * it is entered for certain: one of `certain` (the entry point, what a symbol or an
///   unwind table names as a function, landing pads) or of `also` (what else is known to
///   be entered and is no entry of the sweep: the places where other code sections enter
///   the text, tracing probes);
/// * or the instruction in front of it is reached and runs on into it (it is not a jump
///   that is always taken, a return or a trap);
/// * or a reached instruction branches to it, calls it or jumps to it through a table;
/// * or it is an address that may be the start of code, and what it leads to passes for
///   code ([`Claims::passes`]). Such addresses are the other `seeds` (pointers in data
///   and in relocations, symbols without a type) and what a reached instruction takes
///   the address of ([`address_taken`]): the address of a function that is handed on
///   (`main` to the C library, a callback, a function literal), and just as well that
///   of a table in the text. An address whose register is used to address memory right
///   away is that of a table and leads nowhere.
///
/// An address counts where the sweep has an instruction; decoding does not start again
/// at one where it has none. What is certain is followed to its end first, so that an
/// address of the other kind is judged by what is left.
pub fn reached_from(
    scan: &OtherCodeScan<'_>,
    seeds: &BTreeSet<u64>,
    certain: &BTreeSet<u64>,
    also: &BTreeSet<u64>,
) -> Reached {
    let (sweep, text) = (scan.text_sweep, scan.text);
    let insns = &sweep.instructions;
    let other_code = &Ranges::new(scan.other_code.to_vec());
    let index_of = |va: u64| insns.binary_search_by_key(&va, |i| i.ip()).ok();
    let entered = |instr: &Instruction| direct_target(instr).filter(|&a| text.contains(a));

    let mut reached = vec![false; insns.len()];
    let mut tables = JumpTables::default();
    let mut claims = Claims {
        insns,
        text,
        executable: Ranges::new(scan.executable.to_vec()),
        read: Ranges::new(read_as_data(insns, text, &[])),
        seen_by: vec![0; insns.len()],
        claim: 0,
        refused: BTreeSet::new(),
    };
    // The places that are entered and where the sweep has no instruction.
    let mut out_of_step: BTreeSet<u64> = BTreeSet::new();
    let (mut taken, mut refused) = (0usize, 0usize);
    let mut work: Vec<usize> = Vec::new();
    for &va in certain.iter().chain(also).filter(|&&va| text.contains(va)) {
        match index_of(va) {
            Some(index) => work.push(index),
            None => {
                out_of_step.insert(va);
            }
        }
    }
    // What may be the start of code, and may be something else: where the sweep has an
    // instruction. (An address of this kind where it has none says nothing: it may be a
    // number that happens to equal an address of the text.)
    let mut maybe: Vec<usize> = seeds
        .difference(certain)
        .filter_map(|&va| index_of(va))
        .collect();
    loop {
        while let Some(mut at) = work.pop() {
            // Along what runs on, up to where something else led before.
            while !std::mem::replace(&mut reached[at], true) {
                let instr = &insns[at];
                let mut goes_to = |target: u64| match index_of(target) {
                    Some(index) => work.push(index),
                    None => {
                        out_of_step.insert(target);
                    }
                };
                if let Some(target) = entered(instr) {
                    goes_to(target);
                }
                if let Some(found) = table_jump(sweep, at, text, scan.image, other_code) {
                    found.targets.iter().for_each(|&target| goes_to(target));
                    tables.add(instr.ip(), found);
                }
                if let Some(address) = address_taken(instr, text, scan.absolute_addresses) {
                    let of_a_table = address
                        .into
                        .is_some_and(|register| addresses_memory_next(insns, at, register));
                    match index_of(address.address) {
                        Some(index) if !of_a_table => maybe.push(index),
                        Some(_) => {}
                        // An address that `lea` takes is one that the code means, of a
                        // function or of a table: nothing that is code lies across it.
                        None if instr.mnemonic() == Mnemonic::Lea => {
                            out_of_step.insert(address.address);
                        }
                        None => {}
                    }
                }
                match insns.get(at + 1) {
                    Some(next) if runs_on(instr) && next.ip() == instr.next_ip() => at += 1,
                    _ => break,
                }
            }
        }
        // Nothing that is certain is left to follow.
        let Some(start) = maybe.pop() else {
            break;
        };
        if reached[start] || claims.refused.contains(&start) {
            continue;
        }
        if claims.passes(start, &reached, &out_of_step) {
            taken += 1;
            work.push(start);
        } else {
            refused += 1;
        }
    }

    // What the sweep and `code_pointer_targets` record for every instruction, for the
    // reached ones; and what the others would enter, to be kept clear of.
    let mut entries: BTreeSet<u64> = seeds
        .iter()
        .copied()
        .filter(|&a| text.contains(a))
        .collect();
    entries.insert(text.va);
    let mut boundaries = BTreeSet::new();
    let mut kept_clear = BTreeSet::new();
    let mut bytes = 0u64;
    for (at, instr) in insns.iter().enumerate() {
        if !reached[at] {
            kept_clear.extend(entered(instr));
            pointers_taken(instr, text, scan.absolute_addresses, &mut kept_clear);
            if let Some(found) = table_jump(sweep, at, text, scan.image, other_code) {
                kept_clear.extend(found.targets);
                tables.in_text.extend(found.in_text);
            }
            continue;
        }
        bytes += instr.len() as u64;
        // As in the sweep: an `endbr`, and the first instruction behind padding.
        let behind_padding = at > 0
            && is_nop(&insns[at - 1])
            && insns[at - 1].next_ip() == instr.ip()
            && !is_nop(instr);
        if behind_padding || matches!(instr.mnemonic(), Mnemonic::Endbr64 | Mnemonic::Endbr32) {
            entries.insert(instr.ip());
        }
        entries.extend(entered(instr));
        pointers_taken(instr, text, scan.absolute_addresses, &mut entries);
        if ends_block(instr) && text.contains(instr.next_ip()) {
            boundaries.insert(instr.next_ip());
        }
    }
    entries.extend(tables.targets.iter().copied());

    Reached {
        instructions: reached,
        entries,
        boundaries,
        tables,
        kept_clear,
        bytes,
        taken,
        refused,
    }
}

/// The range sets of an [`EmitInput`], prepared for a lookup per block. A big program has
/// tens of thousands of excluded ranges (the stretches between its functions) and a
/// million blocks: walking through the ranges for every block took a minute where the
/// rest of the analysis takes two seconds.
struct Lookup {
    excluded: Ranges,
    tainted: Ranges,
}

/// Inputs to [`emit_blocks`] that do not come from the sweep.
pub struct EmitInput<'a> {
    pub text: &'a TextRegion,
    /// The bytes of the text region.
    pub code: &'a [u8],
    pub bitness: u32,
    /// Ranges that must never be patched (PLT stubs).
    pub excluded: &'a [(u64, u64)],
    /// Functions in which only single-instruction patches are allowed.
    pub tainted: &'a [(u64, u64)],
    /// If set, only blocks starting where this returns true are emitted. It filters
    /// the output only; safety decisions use every leader.
    pub keep: Option<&'a dyn Fn(u64) -> bool>,
    /// The program looks up the address of an instruction that faults (a Go program does,
    /// to turn a nil pointer into a panic), so no instruction that can fault on a bad
    /// pointer may be moved. The patch is then put further into the block where needed.
    pub faults_in_place: bool,
    /// If set, only what the known entries lead to is taken for code (see
    /// [`reached_from`]): a block that begins with an instruction that is not reached is
    /// not emitted, and no patch takes in such an instruction. For a file that does not
    /// say where its functions are.
    pub reached: Option<&'a Reached>,
}

/// True if `instr` reads or writes memory at an address taken from a general register, so
/// that it faults when the register holds no valid pointer. The stack and frame pointers
/// always do, and so does R14 in the code of a Go program (the running goroutine).
fn may_fault(instr: &Instruction) -> bool {
    if matches!(instr.mnemonic(), Mnemonic::Lea | Mnemonic::Nop) {
        return false;
    }
    let always_valid = |r: Register| {
        matches!(
            r,
            Register::None
                | Register::RSP
                | Register::ESP
                | Register::RBP
                | Register::EBP
                | Register::RIP
                | Register::EIP
                | Register::R14
        )
    };
    (0..instr.op_count()).any(|i| match instr.op_kind(i) {
        OpKind::Memory => {
            !always_valid(instr.memory_base()) || instr.memory_index() != Register::None
        }
        // The operands of the string instructions.
        OpKind::MemorySegSI
        | OpKind::MemorySegESI
        | OpKind::MemorySegRSI
        | OpKind::MemorySegDI
        | OpKind::MemorySegEDI
        | OpKind::MemorySegRDI
        | OpKind::MemoryESDI
        | OpKind::MemoryESEDI
        | OpKind::MemoryESRDI => true,
        _ => false,
    })
}

/// The patch window that starts at instruction `at`: whole instructions covering at least
/// five bytes, none of them at or after `block_end`. Returns its length in bytes, or why
/// there is none (`None` for a window that is merely too short: that is inherent to the
/// scheme and not reported).
fn window_at(
    input: &EmitInput<'_>,
    lookup: &Lookup,
    insns: &[Instruction],
    leaders: &BTreeSet<u64>,
    at: usize,
    block_end: u64,
) -> Result<usize, Option<SkipReason>> {
    let start = insns[at].ip();
    let mut total = 0usize;
    let mut idx = at;
    while idx < insns.len() && insns[idx].ip() < block_end {
        total += insns[idx].len();
        idx += 1;
        if total >= PATCH_LEN {
            break;
        }
    }
    if total < PATCH_LEN {
        return Err(None);
    }

    // A window that starts in code and runs on into embedded data (a jump table behind
    // a short last instruction) would overwrite the data.
    let window_end = start + total as u64;
    if lookup.excluded.overlaps(start, window_end) {
        return Err(Some(SkipReason::DataInText));
    }

    // Another entry point strictly inside the window would land in the middle of the patch.
    // So would what is no entry only because the instruction that names it is not reached.
    let inside = |entries: &BTreeSet<u64>| entries.range(start + 1..window_end).next().is_some();
    let kept_clear = input.reached.map(|reached| &reached.kept_clear);
    if inside(leaders) || kept_clear.is_some_and(inside) {
        return Err(Some(SkipReason::InteriorTarget));
    }

    // Inside a function with an unresolved indirect jump a hidden branch target may
    // exist anywhere; a single-instruction window has no interior to hit.
    if insns[at].len() < PATCH_LEN && lookup.tainted.contains(start) {
        return Err(Some(SkipReason::UnresolvedIndirectJump));
    }

    let offset = (start - input.text.va) as usize;
    if classify_window(&input.code[offset..offset + total], input.bitness) == CallShape::Unsupported
    {
        return Err(Some(SkipReason::CallInWindow));
    }

    // An instruction that takes the address of a place in the window means the program's
    // code, and its copy would mean the copy.
    if crate::x86_reloc::names_its_own_window(&insns[at..idx], start, window_end).is_some() {
        return Err(Some(SkipReason::OwnAddressInWindow));
    }

    if input.faults_in_place && insns[at..idx].iter().any(may_fault) {
        return Err(Some(SkipReason::FaultInWindow));
    }
    Ok(total)
}

/// Turn a sweep and a complete leader set into patchable blocks.
///
/// A block is a leader that starts an instruction; its patch window is the first whole
/// instructions covering at least five bytes. The block is rejected if another leader lies
/// strictly inside the window, if the window holds a call that cannot be relocated, or, in
/// a tainted function, if the window is made of more than one instruction.
pub fn emit_blocks(
    input: &EmitInput<'_>,
    sweep: &Sweep,
    leaders: &BTreeSet<u64>,
) -> DisassemblyResult {
    let text = input.text;
    let mut blocks = Vec::new();
    let mut short: Vec<(u64, u8)> = Vec::new();
    let mut unreached = 0usize;
    let insns = &sweep.instructions;
    // Bytes that are no instruction are a finding where code runs into them. Where only
    // what is reached counts as code, those behind what is not reached are data like
    // what stands in front of them.
    let behind_code = |gap: u64| {
        input.reached.is_none_or(|reached| {
            let behind = insns.partition_point(|i| i.ip() < gap);
            behind > 0 && insns[behind - 1].next_ip() == gap && reached.instructions[behind - 1]
        })
    };
    let mut skipped: Vec<(u64, SkipReason)> = sweep
        .gaps
        .iter()
        .filter(|&&(start, _)| behind_code(start))
        .map(|&(start, _)| (start, SkipReason::Undecodable))
        .collect();

    let lookup = Lookup {
        excluded: Ranges::new(input.excluded.to_vec()),
        tainted: Ranges::new(input.tainted.to_vec()),
    };
    for &start in leaders {
        let Ok(first) = insns.binary_search_by_key(&start, |i| i.ip()) else {
            continue; // not an instruction boundary (or inside a gap)
        };
        if lookup.excluded.contains(start) {
            continue;
        }
        // What no known entry leads to is not taken for code.
        if input
            .reached
            .is_some_and(|reached| !reached.instructions[first])
        {
            unreached += 1;
            continue;
        }

        let block_end = leaders
            .range(start + 1..)
            .next()
            .copied()
            .unwrap_or_else(|| text.end());
        // Nor is what follows where the reached instructions end: behind one that does
        // not run on (`hlt`), or behind bytes that are no instruction.
        let block_end = input.reached.map_or(block_end, |reached| {
            reached.end_of_run(insns, first, block_end)
        });

        // The patch goes to the start of the block. Where a window is refused there, it
        // goes further in: to the first instruction from which there is one, as long as
        // everything before that instruction falls through to it (so that it runs when the
        // block does, and nothing else leads to it). A block in a function with an indirect
        // jump of unknown targets is then patched at its first instruction of five bytes
        // or more, and a program that has to find its faults at the first instruction
        // that cannot fault.
        let mut at = first;
        let mut refusal = None;
        let placed = loop {
            match window_at(input, &lookup, insns, leaders, at, block_end) {
                Ok(total) => break Some((at, total)),
                // Too short from here: what is left of the block is shorter still.
                Err(None) => break None,
                Err(why) => {
                    if at == first {
                        refusal = why;
                    }
                    let next = at + 1;
                    if insns[at].flow_control() != FlowControl::Next
                        || next >= insns.len()
                        || insns[next].ip() >= block_end
                    {
                        break None;
                    }
                    at = next;
                }
            }
        };
        let Some((at, total)) = placed else {
            match refusal {
                Some(reason) => skipped.push((start, reason)),
                // The whole block is shorter than a patch.
                None => {
                    let bytes: usize = insns[first..]
                        .iter()
                        .take_while(|i| i.ip() < block_end)
                        .map(|i| i.len())
                        .sum();
                    short.push((start, bytes.min(PATCH_LEN) as u8));
                }
            }
            continue;
        };

        if let Some(keep) = input.keep
            && !keep(start)
        {
            continue;
        }

        let va = insns[at].ip();
        let offset = (va - text.va) as usize;
        blocks.push(BasicBlock {
            va,
            file_offset: (text.file_offset + offset) as u64,
            displaced_len: total,
            displaced_bytes: input.code[offset..offset + total].to_vec(),
            block_id: fnv_hash_u16(va),
        });
    }

    DisassemblyResult {
        blocks,
        skipped,
        short,
        unreached,
        facts: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image that is just bytes mapped at a base address.
    struct FlatImage {
        base: u64,
        bytes: Vec<u8>,
    }

    impl ImageView for FlatImage {
        fn slice_from(&self, va: u64) -> Option<&[u8]> {
            let off = va.checked_sub(self.base)? as usize;
            self.bytes.get(off..)
        }
    }

    const TEXT_VA: u64 = 0x1000;

    fn region(code: &[u8]) -> TextRegion {
        TextRegion {
            va: TEXT_VA,
            file_offset: 0,
            size: code.len(),
        }
    }

    fn no_seeds() -> BTreeSet<u64> {
        BTreeSet::new()
    }

    /// `lea rdx,[rip+T]; movsxd rax,[rdx+rax*4]; add rax,rdx; jmp rax` followed by
    /// `cases` 8-byte case bodies; returns (code, table_va).
    fn pic_switch(table_va: u64, cases: usize) -> Vec<u8> {
        let mut code = Vec::new();
        let rel = (table_va as i64 - (TEXT_VA as i64 + 7)) as i32;
        code.extend_from_slice(&[0x48, 0x8D, 0x15]);
        code.extend_from_slice(&rel.to_le_bytes()); // lea rdx, [rip+rel]
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x82]); // movsxd rax, [rdx+rax*4]
        code.extend_from_slice(&[0x48, 0x01, 0xD0]); // add rax, rdx
        code.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
        for _ in 0..cases {
            code.extend_from_slice(&[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3]);
        }
        code
    }

    #[test]
    fn relative_jump_table_targets_are_found() {
        let table_va = 0x2000;
        let code = pic_switch(table_va, 3);
        let first_case = TEXT_VA + 16;
        let mut data = Vec::new();
        for n in 0..3u64 {
            let target = first_case + 8 * n;
            data.extend_from_slice(&((target as i64 - table_va as i64) as i32).to_le_bytes());
        }
        let image = FlatImage {
            base: table_va,
            bytes: data,
        };
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        let jt = resolve_jump_tables(&swept, &region(&code), &image, &[]);
        assert!(jt.unresolved.is_empty(), "{:?}", jt.unresolved);
        assert_eq!(
            jt.targets.iter().copied().collect::<Vec<_>>(),
            vec![first_case, first_case + 8, first_case + 16]
        );
    }

    /// A function that was split has the table entries for its cold parts pointing into
    /// another code section, in between those for the text. Such an entry is read over:
    /// when it ended the table, the cases behind it were unknown, and a patch cut through
    /// one of them.
    #[test]
    fn a_jump_table_goes_on_over_entries_for_another_code_section() {
        let table_va = 0x2000u64;
        let cold = (0x8000u64, 0x9000u64);
        let code = pic_switch(table_va, 4);
        let case = |n: u64| TEXT_VA + 16 + 8 * n;
        let targets = [
            case(0),
            cold.0 + 0x10,
            case(2),
            cold.0 + 0x40,
            case(3),
            0x7000,
        ];
        let mut data = Vec::new();
        for target in targets {
            data.extend_from_slice(&((target as i64 - table_va as i64) as i32).to_le_bytes());
        }
        let image = FlatImage {
            base: table_va,
            bytes: data,
        };
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());

        let cut_short = resolve_jump_tables(&swept, &region(&code), &image, &[]);
        assert_eq!(
            cut_short.targets.iter().copied().collect::<Vec<_>>(),
            vec![case(0)]
        );

        let whole = resolve_jump_tables(&swept, &region(&code), &image, &[cold]);
        assert!(whole.unresolved.is_empty(), "{:?}", whole.unresolved);
        assert_eq!(
            whole.targets.iter().copied().collect::<Vec<_>>(),
            vec![case(0), case(2), case(3)]
        );
    }

    /// Code in another section enters the text by a jump, a conditional jump, a call, an
    /// address it takes and a jump through a table. What lies between bytes that are no
    /// instruction and the next known start of code is not read.
    #[test]
    fn code_in_another_section_names_the_places_where_it_enters_the_text() {
        // The text: 31 one-byte nops and a ret; an instruction starts at every byte.
        let mut text_code = vec![0x90u8; 31];
        text_code.push(0xC3);
        let text = region(&text_code);
        let swept = sweep(&text_code, TEXT_VA, 64, &no_seeds());

        let other_va = 0x8000u64;
        let table_va = 0x2000u64;
        let mut other: Vec<u8> = Vec::new();
        // A five- or six-byte instruction with a rel32 at its end, aimed at `target`.
        let rel32 = |other: &mut Vec<u8>, opcode: &[u8], target: u64| {
            let next = other_va + (other.len() + opcode.len() + 4) as u64;
            other.extend_from_slice(opcode);
            other.extend_from_slice(&((target as i64 - next as i64) as i32).to_le_bytes());
        };
        rel32(&mut other, &[0xE9], TEXT_VA + 3); // jmp
        rel32(&mut other, &[0x0F, 0x85], TEXT_VA + 5); // jne
        rel32(&mut other, &[0xE8], TEXT_VA + 8); // call
        rel32(&mut other, &[0x48, 0x8D, 0x05], TEXT_VA + 9); // lea rax, [rip+..]
        rel32(&mut other, &[0xE9], 0x5_0000); // jmp to somewhere else
        other.push(0x06); // no instruction in 64-bit code
        rel32(&mut other, &[0xE9], TEXT_VA + 20); // not read: no known start before it
        let resume = other_va + other.len() as u64;
        rel32(&mut other, &[0xE9], TEXT_VA + 11);
        // lea rdx,[rip+table]; movsxd rax,[rdx+rax*4]; add rax,rdx; jmp rax
        rel32(&mut other, &[0x48, 0x8D, 0x15], table_va);
        other.extend_from_slice(&[0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xD0, 0xFF, 0xE0]);

        let mut table = Vec::new();
        for target in [TEXT_VA + 12, other_va + 2, TEXT_VA + 13, 0x7000] {
            table.extend_from_slice(&((target as i64 - table_va as i64) as i32).to_le_bytes());
        }
        let image = FlatImage {
            base: table_va,
            bytes: table,
        };
        let other_code = [(other_va, other_va + other.len() as u64)];
        let scan = OtherCodeScan {
            text: &text,
            text_sweep: &swept,
            image: &image,
            other_code: &other_code,
            executable: &[],
            bitness: 64,
            absolute_addresses: false,
        };
        let seeds: BTreeSet<u64> = [resume].into_iter().collect();
        let entered = targets_from_other_code(&scan, &other, other_va, &seeds);
        assert_eq!(
            entered.iter().map(|va| va - TEXT_VA).collect::<Vec<_>>(),
            vec![3, 5, 8, 9, 11, 12, 13]
        );

        // Without the known start, decoding stops at the bytes that are no instruction.
        let entered = targets_from_other_code(&scan, &other, other_va, &no_seeds());
        assert_eq!(
            entered.iter().map(|va| va - TEXT_VA).collect::<Vec<_>>(),
            vec![3, 5, 8, 9]
        );
    }

    #[test]
    fn jump_through_an_unreadable_table_is_unresolved() {
        let code = pic_switch(0x2000, 2);
        let image = FlatImage {
            base: 0x9000, // table address is not mapped
            bytes: vec![0; 64],
        };
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        let jt = resolve_jump_tables(&swept, &region(&code), &image, &[]);
        assert!(jt.targets.is_empty());
        assert_eq!(jt.unresolved, vec![TEXT_VA + 14]);
    }

    #[test]
    fn absolute_table_through_memory_operand_is_found() {
        // jmp qword ptr [0x2000 + rax*8]
        let mut code = vec![0xFF, 0x24, 0xC5];
        code.extend_from_slice(&0x2000u32.to_le_bytes());
        let case0 = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0x90; 5]);
        code.push(0xC3);
        let case1 = case0 + 6;
        code.extend_from_slice(&[0x90; 5]);
        code.push(0xC3);

        let mut data = Vec::new();
        data.extend_from_slice(&case0.to_le_bytes());
        data.extend_from_slice(&case1.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes()); // end of table
        let image = FlatImage {
            base: 0x2000,
            bytes: data,
        };
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        let jt = resolve_jump_tables(&swept, &region(&code), &image, &[]);
        assert!(jt.unresolved.is_empty());
        assert_eq!(
            jt.targets.iter().copied().collect::<Vec<_>>(),
            vec![case0, case1]
        );
    }

    #[test]
    fn pointer_call_through_is_not_a_switch() {
        // jmp qword ptr [rax+8]; jmp qword ptr [rip+0x100]
        let code = [0xFF, 0x60, 0x08, 0xFF, 0x25, 0x00, 0x01, 0x00, 0x00];
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        let image = FlatImage {
            base: 0,
            bytes: Vec::new(),
        };
        let jt = resolve_jump_tables(&swept, &region(&code), &image, &[]);
        assert!(jt.unresolved.is_empty());
        assert!(jt.targets.is_empty());
    }

    /// The routine of glibc 2.43 (`__syscall_cancel_arch`) and of musl 1.2
    /// (`__syscall_cp_asm`), as their static libraries have them.
    const GLIBC_CANCELLABLE: &[u8] = &[
        0x8b, 0x07, 0xf6, 0x07, 0x08, 0x0f, 0x85, 0x85, 0x14, 0x03, 0x00, 0x49, 0x89, 0xfb, 0x48,
        0x89, 0xf0, 0x48, 0x89, 0xd7, 0x48, 0x89, 0xce, 0x4c, 0x89, 0xc2, 0x4d, 0x89, 0xca, 0x4c,
        0x8b, 0x44, 0x24, 0x08, 0x4c, 0x8b, 0x4c, 0x24, 0x10, 0x4c, 0x89, 0x5c, 0x24, 0x08, 0x0f,
        0x05, 0xc3,
    ];
    const MUSL_CANCELLABLE: &[u8] = &[
        0x8b, 0x07, 0x85, 0xc0, 0x75, 0x24, 0x49, 0x89, 0xfb, 0x48, 0x89, 0xf0, 0x48, 0x89, 0xd7,
        0x48, 0x89, 0xce, 0x4c, 0x89, 0xc2, 0x4d, 0x89, 0xca, 0x4c, 0x8b, 0x44, 0x24, 0x08, 0x4c,
        0x8b, 0x4c, 0x24, 0x10, 0x4c, 0x89, 0x5c, 0x24, 0x08, 0x0f, 0x05, 0xc3,
    ];

    #[test]
    fn the_cancellable_system_call_of_a_c_library_is_known_by_its_shape() {
        let found =
            |code: &[u8]| cancellable_syscalls(&sweep(code, TEXT_VA, 64, &no_seeds()).instructions);
        // Behind other code, as in a library: `push %rbx; pop %rbx; ret` comes first.
        for routine in [GLIBC_CANCELLABLE, MUSL_CANCELLABLE] {
            let code = [&[0x53, 0x5b, 0xc3][..], routine].concat();
            // Up to the `ret`, which is the last byte: a thread there has made its call.
            let end = TEXT_VA + code.len() as u64 - 1;
            assert_eq!(found(&code), [(TEXT_VA + 3, end)]);
        }

        // What only resembles it: the flag through another register, no test, something
        // other than a move among the moves, no system call, no return behind it.
        let musl = MUSL_CANCELLABLE;
        let syscall = musl.len() - 3;
        let mut other_register = musl.to_vec();
        other_register[1] = 0x06; // mov (%rsi), %eax
        let mut no_test = musl.to_vec();
        no_test[2..4].copy_from_slice(&[0x89, 0xc0]); // mov %eax, %eax
        let mut an_addition = musl.to_vec();
        an_addition[7] = 0x01; // add %r11, %rbx
        let mut no_syscall = musl.to_vec();
        no_syscall[syscall..syscall + 2].copy_from_slice(&[0x66, 0x90]); // 2-byte nop
        let mut no_return = musl.to_vec();
        no_return[syscall + 2] = 0x90; // nop
        // The flag is looked at and nothing is moved: a system call without arguments.
        let no_moves = [&musl[..6], &musl[syscall..]].concat();
        for (what, code) in [
            ("the flag through another register", other_register),
            ("no test", no_test),
            ("an addition among the moves", an_addition),
            ("no system call", no_syscall),
            ("no return", no_return),
            ("no moves", no_moves),
        ] {
            assert!(found(&code).is_empty(), "{what}");
        }
    }

    /// A trampoline of libffi: 34 bytes of code, padded to 40. It reads its data and the
    /// address of its code 4096 bytes behind itself and leaves through `%r10`.
    const LIBFFI_TRAMPOLINE: &[u8] = &[
        0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x83, 0xec, 0x10, 0x4c, 0x89, 0x14, 0x24, 0x4c, 0x8b, 0x15,
        0xed, 0x0f, 0x00, 0x00, 0x4c, 0x89, 0x54, 0x24, 0x08, 0x4c, 0x8b, 0x15, 0xe9, 0x0f, 0x00,
        0x00, 0x41, 0xff, 0xe2, 0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00,
    ];
    /// A function that passes its call on, as a compiler writes it many times alike (a
    /// Java runtime has pages of it): `endbr64; mov 0x38(%rdi), %rax; xor %esi, %esi;
    /// mov (%rax), %rdi; mov (%rdi), %rax; mov 0x10(%rax), %rax; jmp *%rax`, padded to 32.
    const FORWARDER: &[u8] = &[
        0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8b, 0x47, 0x38, 0x31, 0xf6, 0x48, 0x8b, 0x38, 0x48, 0x8b,
        0x07, 0x48, 0x8b, 0x40, 0x10, 0xff, 0xe0, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00,
        0x00, 0x00,
    ];

    #[test]
    fn a_page_of_trampolines_is_told_from_other_pages_of_one_piece() {
        const VA: u64 = 0x40_0000;
        const PAGE: usize = 4096;
        let page = |piece: &[u8]| -> Vec<u8> {
            // Whole pieces, and padding where the next would not fit in.
            let mut page = piece.repeat(PAGE / piece.len());
            page.resize(PAGE, 0x90);
            page
        };
        let found = |code: &[u8]| {
            trampoline_pages(code, VA, &sweep(code, VA, 64, &no_seeds()).instructions)
        };
        // Other code: `mov $n, %eax; ret`, no two alike.
        let other: Vec<u8> = (0..PAGE as u32 / 8)
            .flat_map(|n| {
                let mut function = vec![0xb8];
                function.extend(n.to_le_bytes());
                function.extend([0xc3, 0x66, 0x90]);
                function
            })
            .collect();

        // The table of libffi, as it lies in the library.
        let code = [&other[..], &page(LIBFFI_TRAMPOLINE), &other].concat();
        assert_eq!(found(&code), [(VA + 0x1000, VA + 0x2000)]);

        for (what, piece) in [
            // It leaves through a register, but works on its argument.
            ("functions that pass their call on", FORWARDER),
            // `endbr64; ret`, padded to 16: what a function is that does nothing.
            (
                "empty functions",
                &[
                    0xf3, 0x0f, 0x1e, 0xfa, 0xc3, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00,
                    0x00, 0x00, 0x00,
                ],
            ),
            // `mov 0x1000(%rip), %rax; ret`: it reads at a distance and returns.
            (
                "functions that read a variable",
                &[0x48, 0x8b, 0x05, 0x00, 0x10, 0x00, 0x00, 0xc3],
            ),
            ("padding", &[0x0f, 0x1f, 0x40, 0x00]),
        ] {
            let code = [&other[..], &page(piece), &other].concat();
            assert!(found(&code).is_empty(), "a page of {what}");
        }
    }

    #[test]
    fn what_the_code_reads_out_of_its_own_text_is_found() {
        const VA: u64 = 0x40_1000;
        let read = |code: &[u8], elsewhere: &[(u64, u64)]| {
            let text = TextRegion {
                va: VA,
                file_offset: 0,
                size: code.len(),
            };
            read_as_data(
                &sweep(code, VA, 64, &no_seeds()).instructions,
                &text,
                elsewhere,
            )
        };
        // movabs $0x7800000012345678, %rax; add %rdi, %rax; <the instruction under test>; ret
        let with = |instruction: &[u8]| {
            [
                &[0x48, 0xB8, 0x78, 0x56, 0x34, 0x12, 0x00, 0x00, 0x00, 0x78][..],
                &[0x48, 0x01, 0xF8],
                instruction,
                &[0xC3],
            ]
            .concat()
        };
        // The instruction under test begins 13 bytes into the code; `to(len, target)` is
        // the displacement that makes one of `len` bytes address `target` bytes in.
        let to = |len: i32, target: i32| (target - 13 - len).to_le_bytes();
        let instruction = |opcode: &[u8], len: i32, target: i32| {
            let mut bytes = opcode.to_vec();
            bytes.extend(to(len, target));
            bytes
        };

        // mov 2(%rip-relative), %rdx: the eight bytes of the constant.
        let load = instruction(&[0x48, 0x8B, 0x15], 7, 2);
        assert_eq!(read(&with(&load), &[]), [(VA + 2, VA + 10)]);
        // Not when the load is one of a table of trampolines that is mapped elsewhere.
        assert!(read(&with(&load), &[(VA, VA + 0x1000)]).is_empty());
        // cmp %eax, <there>: four bytes. movdqa <there>, %xmm0: sixteen. jmp *<there>:
        // eight.
        let compare = instruction(&[0x39, 0x05], 6, 2);
        assert_eq!(read(&with(&compare), &[]), [(VA + 2, VA + 6)]);
        let vector = instruction(&[0x66, 0x0F, 0x6F, 0x05], 8, 2);
        assert_eq!(read(&with(&vector), &[]), [(VA + 2, VA + 18)]);
        let jump = instruction(&[0xFF, 0x25], 6, 2);
        assert_eq!(read(&with(&jump), &[]), [(VA + 2, VA + 10)]);
        // mov 0x401002, %edx: the address itself, without a register.
        let absolute = [&[0x8B, 0x14, 0x25][..], &(VA as u32 + 2).to_le_bytes()].concat();
        assert_eq!(read(&with(&absolute), &[]), [(VA + 2, VA + 6)]);

        // What reads nothing out of the text: an address that is only taken (`lea`), a
        // read behind the text, and a read relative to the thread (`%fs:0x28`).
        let taken = instruction(&[0x48, 0x8D, 0x15], 7, 2);
        let outside = instruction(&[0x48, 0x8B, 0x15], 7, 0x10_0000);
        let thread = [0x64, 0x48, 0x8B, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00];
        for (what, code) in [
            ("lea", with(&taken)),
            ("a read behind the text", with(&outside)),
            ("a read relative to the thread", with(&thread)),
        ] {
            assert!(read(&code, &[]).is_empty(), "{what}");
        }
    }

    #[test]
    fn the_templates_of_the_dotnet_runtime_are_known_by_what_is_in_them() {
        const VA: u64 = 0x40_1000;
        // A write barrier as it is in libcoreclr.so (shortened): the bounds of the heap
        // are placeholders, aligned with NOPs so that they can be written in one piece.
        //   mov %rsi, (%rdi); nopl (%rax); movabs $0xf0f0f0f0f0f0f0f0, %rax; cmp %rax, %rsi;
        //   jb +1; nop; ret; ret
        let barrier: &[u8] = &[
            0x48, 0x89, 0x37, 0x0F, 0x1F, 0x00, 0x48, 0xB8, 0xF0, 0xF0, 0xF0, 0xF0, 0xF0, 0xF0,
            0xF0, 0xF0, 0x48, 0x39, 0xC6, 0x72, 0x02, 0x90, 0xC3, 0xC3,
        ];
        // movabs $0xcdcdcdcdcdcdcdcd, %r10; movabs $0xcdcdcdcdcdcdcdcd, %r11; jmp *%rax
        let filled_in: &[u8] = &[
            0x49, 0xBA, 0xCD, 0xCD, 0xCD, 0xCD, 0xCD, 0xCD, 0xCD, 0xCD, 0x49, 0xBB, 0xCD, 0xCD,
            0xCD, 0xCD, 0xCD, 0xCD, 0xCD, 0xCD, 0x48, 0xFF, 0xE0, 0xCC,
        ];
        // A stub: mov 0x80(%rip), %r10; jmp *0x82(%rip). What it reads lies in the text
        // here, as it does in the library, where it is other code a page further on.
        let stub: &[u8] = &[
            0x4C, 0x8B, 0x15, 0x80, 0x00, 0x00, 0x00, 0xFF, 0x25, 0x82, 0x00, 0x00, 0x00, 0xCC,
            0xCC, 0xCC,
        ];
        // An ordinary function: mov %rdi, %rax; add %rsi, %rax; ret, padded to sixteen.
        let ordinary: &[u8] = &[
            0x48, 0x89, 0xF8, 0x48, 0x01, 0xF0, 0xC3, 0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00,
            0x66, 0x90,
        ];
        // A long function that has the placeholder as an operand because it looks for it:
        // movabs $0xf0f0f0f0f0f0f0f0, %rax, then 600 bytes of other instructions.
        let checker: Vec<u8> =
            [&barrier[6..16], &ordinary[..6].repeat(100)[..], &[0xC3][..]].concat();

        let parts: [&[u8]; 6] = [
            barrier,
            filled_in,
            stub,
            ordinary,
            &checker,
            &ordinary.repeat(8),
        ];
        let code = parts.concat();
        let mut functions = Vec::new();
        let mut at = VA;
        for part in parts {
            functions.push((at, at + part.len() as u64));
            at += part.len() as u64;
        }
        let text = TextRegion {
            va: VA,
            file_offset: 0,
            size: code.len(),
        };
        let instructions = sweep(&code, VA, 64, &no_seeds()).instructions;
        assert_eq!(
            dotnet_templates(&instructions, &functions, &text),
            functions[..3]
        );
        // Whatever order the functions are named in, and however often.
        let mut shuffled = functions.clone();
        shuffled.reverse();
        shuffled.push(functions[1]);
        assert_eq!(
            dotnet_templates(&instructions, &shuffled, &text),
            functions[..3]
        );
        // The stub reads the text; what it reads is not kept for it.
        assert_eq!(
            read_as_data(&instructions, &text, &functions[..3]),
            [],
            "what a template reads lies behind its copy"
        );
        assert_eq!(read_as_data(&instructions, &text, &[]).len(), 2);
    }

    #[test]
    fn a_signal_return_trampoline_is_known_by_its_bytes() {
        let found = |code: &[u8]| {
            signal_return_trampolines(&sweep(code, TEXT_VA, 64, &no_seeds()).instructions)
        };
        // `ret`, then `mov $15, %rax; syscall` as glibc and musl have it.
        let restore_rt = [0xc3, 0x48, 0xc7, 0xc0, 0x0f, 0x00, 0x00, 0x00, 0x0f, 0x05];
        assert_eq!(found(&restore_rt), [(TEXT_VA + 1, TEXT_VA + 10)]);

        // Another system call, the number in the short form (`mov $15, %eax`) that no
        // stack walker looks for, and the number without a system call behind it.
        let exit = [0x48, 0xc7, 0xc0, 0x3c, 0x00, 0x00, 0x00, 0x0f, 0x05];
        let short = [0xb8, 0x0f, 0x00, 0x00, 0x00, 0x0f, 0x05];
        let no_syscall = [0x48, 0xc7, 0xc0, 0x0f, 0x00, 0x00, 0x00, 0xc3];
        for code in [&exit[..], &short[..], &no_syscall[..]] {
            assert!(found(code).is_empty(), "{code:02x?}");
        }
    }

    #[test]
    fn sweep_resumes_at_the_next_seed_after_undecodable_bytes() {
        // nop; <lone REX prefix at the very end of a run>; ... then valid code at a seed.
        // 0xF0 0xF0 ... is a run of lock prefixes followed by nothing decodable.
        let mut code = vec![0x90];
        code.extend_from_slice(&[0x0F, 0x0B, 0x06]); // ud2 is valid; 0x06 is invalid in 64-bit mode
        let seed = TEXT_VA + code.len() as u64 + 2;
        code.extend_from_slice(&[0x06, 0x06]);
        code.extend_from_slice(&[0x90, 0xC3]);
        let seeds: BTreeSet<u64> = [seed].into_iter().collect();
        let swept = sweep(&code, TEXT_VA, 64, &seeds);
        assert!(!swept.gaps.is_empty());
        assert!(
            swept.is_instruction_start(seed),
            "decoding must resume at the seed"
        );
        assert!(swept.is_instruction_start(TEXT_VA));
    }

    #[test]
    fn code_pointer_targets_find_lea_labels() {
        // lea rax, [rip+0x10] at 0x1000 -> 0x1017 (inside text)
        let mut code = vec![0x48, 0x8D, 0x05, 0x10, 0x00, 0x00, 0x00];
        code.extend_from_slice(&[0x90; 0x20]);
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        let got = code_pointer_targets(&swept.instructions, &region(&code), false);
        assert!(got.contains(&(TEXT_VA + 7 + 0x10)));
    }

    #[test]
    fn absolute_immediates_count_only_when_requested() {
        // mov edi, 0x1010
        let mut code = vec![0xBF, 0x10, 0x10, 0x00, 0x00];
        code.extend_from_slice(&[0x90; 0x20]);
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        let r = region(&code);
        assert!(code_pointer_targets(&swept.instructions, &r, false).is_empty());
        assert!(code_pointer_targets(&swept.instructions, &r, true).contains(&0x1010));
    }

    /// A table of absolute addresses that lies in the text, behind the code that uses it
    /// (the way 32-bit MSVC code keeps its jump tables), is reported with its extent: the
    /// sweep took those bytes for instructions and nothing must patch them.
    #[test]
    fn an_absolute_table_in_the_text_is_reported_with_its_extent() {
        // jmp dword ptr [eax*4 + table]; two cases; the table; the padding behind it.
        let table = TEXT_VA + 7 + 6 + 6;
        let mut code = vec![0xFF, 0x24, 0x85];
        code.extend_from_slice(&(table as u32).to_le_bytes());
        let case0 = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0x90, 0x90, 0x90, 0x90, 0x90, 0xC3]);
        let case1 = case0 + 6;
        code.extend_from_slice(&[0x90, 0x90, 0x90, 0x90, 0x90, 0xC3]);
        assert_eq!(TEXT_VA + code.len() as u64, table);
        code.extend_from_slice(&(case0 as u32).to_le_bytes());
        code.extend_from_slice(&(case1 as u32).to_le_bytes());
        code.extend_from_slice(&[0xCC; 8]);

        let image = FlatImage {
            base: TEXT_VA,
            bytes: code.clone(),
        };
        let swept = sweep(&code, TEXT_VA, 32, &no_seeds());
        let jt = resolve_jump_tables(&swept, &region(&code), &image, &[]);
        assert!(jt.unresolved.is_empty());
        assert_eq!(
            jt.targets.iter().copied().collect::<Vec<_>>(),
            vec![case0, case1]
        );
        assert_eq!(jt.in_text, vec![(table, table + 8)]);

        // A table outside the text is not listed.
        let outside = FlatImage {
            base: 0x2000,
            bytes: [case0.to_le_bytes(), case1.to_le_bytes(), [0; 8]].concat(),
        };
        let mut elsewhere = vec![0xFF, 0x24, 0xC5];
        elsewhere.extend_from_slice(&0x2000u32.to_le_bytes());
        elsewhere.extend_from_slice(&code[7..19]);
        let swept = sweep(&elsewhere, TEXT_VA, 64, &no_seeds());
        let jt = resolve_jump_tables(&swept, &region(&elsewhere), &outside, &[]);
        assert_eq!(jt.targets.len(), 2);
        assert!(jt.in_text.is_empty());
    }

    /// A table that the jump names by itself is data, also when the code it leads to
    /// stands right behind it: the sweep took the table for instructions, the last of
    /// them ran into the first case, and the first word of the table named no instruction
    /// start that the sweep knew. The table was then no table, and a patch could be put
    /// on its second word.
    #[test]
    fn a_table_that_the_jump_names_is_data_whatever_the_sweep_made_of_it() {
        // jmp qword ptr [rax*8 + table]; padding; the table; the two cases behind it.
        let table = TEXT_VA + 16;
        let (case0, case1) = (table + 16, table + 21);
        let mut code = vec![0xFF, 0x24, 0xC5];
        code.extend_from_slice(&(table as u32).to_le_bytes());
        code.extend_from_slice(&[0xCC; 9]);
        code.extend_from_slice(&case0.to_le_bytes());
        code.extend_from_slice(&case1.to_le_bytes());
        code.extend_from_slice(&[0xB8, 1, 0, 0, 0]); // mov eax, 1
        code.extend_from_slice(&[0xB8, 2, 0, 0, 0, 0xC3]); // mov eax, 2; ret
        let image = FlatImage {
            base: TEXT_VA,
            bytes: code.clone(),
        };
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        // What this is about: the first case is no instruction start for the sweep, and
        // the second word of the table is one.
        assert!(!swept.is_instruction_start(case0));
        assert!(swept.is_instruction_start(table + 8));
        let jt = resolve_jump_tables(&swept, &region(&code), &image, &[]);
        assert_eq!(jt.in_text, vec![(table, table + 16)]);
        // Where the jump goes is not known for that: it is one that is not resolved.
        assert_eq!(jt.unresolved, vec![TEXT_VA]);

        // The first word is the jump's whatever it holds, here nothing that names code.
        let mut odd = code.clone();
        odd[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        let image = FlatImage {
            base: TEXT_VA,
            bytes: odd.clone(),
        };
        let swept = sweep(&odd, TEXT_VA, 64, &no_seeds());
        let jt = resolve_jump_tables(&swept, &region(&odd), &image, &[]);
        assert_eq!(jt.in_text, vec![(table, table + 8)]);
    }

    /// Which jumps say by themselves where their table is.
    #[test]
    fn a_jump_names_its_table_with_an_address_and_an_index_alone() {
        let one = |bytes: &[u8], bitness: u32| {
            iced_x86::Decoder::with_ip(bitness, bytes, TEXT_VA, iced_x86::DecoderOptions::NONE)
                .decode()
        };
        let stated = |bytes: &[u8], bitness: u32| stated_table(&one(bytes, bitness));
        // jmp [rax*8 + 0x1010], and jmp [eax*4 + 0x1010] in 32-bit code
        assert_eq!(
            stated(&[0xFF, 0x24, 0xC5, 0x10, 0x10, 0, 0], 64),
            Some(Table::Absolute(0x1010, 8))
        );
        assert_eq!(
            stated(&[0xFF, 0x24, 0x85, 0x10, 0x10, 0, 0], 32),
            Some(Table::Absolute(0x1010, 4))
        );
        // With a register for the base, the table is where that register says.
        assert_eq!(stated(&[0xFF, 0x64, 0xC3, 0x10], 64), None); // jmp [rbx + rax*8 + 0x10]
        // No index: one pointer and no table.
        assert_eq!(stated(&[0xFF, 0x24, 0x25, 0x10, 0x10, 0, 0], 64), None); // jmp [0x1010]
        assert_eq!(stated(&[0xFF, 0xE0], 64), None); // jmp rax
        // A call through a table is no jump through one.
        assert_eq!(stated(&[0xFF, 0x14, 0xC5, 0x10, 0x10, 0, 0], 64), None);
    }

    /// The window of a block is made of whole instructions until five bytes are covered, so
    /// it can reach bytes that are known to be data although the block starts in front of
    /// them (a relocated word that no instruction owns, in a stretch that was decoded as
    /// code). A window that touches an excluded range is no block, wherever it starts.
    #[test]
    fn a_window_that_runs_into_excluded_data_is_not_a_block() {
        // Eight one-byte nops and a ret; the bytes at +3 and +4 are declared data.
        let code = [0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3];
        let data = (TEXT_VA + 3, TEXT_VA + 5);
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        let r = region(&code);
        let emit_with = |excluded: &[(u64, u64)]| {
            let input = EmitInput {
                text: &r,
                code: &code,
                bitness: 64,
                excluded,
                tainted: &[],
                keep: None,
                faults_in_place: false,
                reached: None,
            };
            emit_blocks(&input, &swept, &swept.leaders())
        };

        // Without the range the block at the start takes the first five bytes.
        let unprotected = emit_with(&[]);
        let first = unprotected.blocks.iter().find(|b| b.va == TEXT_VA).unwrap();
        assert_eq!(first.displaced_len, 5);

        let protected = emit_with(&[data]);
        assert!(protected.blocks.is_empty(), "{:x?}", protected.blocks);
        assert!(
            protected
                .skipped
                .iter()
                .any(|&(va, why)| va == TEXT_VA && matches!(why, SkipReason::DataInText))
        );
    }

    /// A big program has tens of thousands of stretches between its functions and a
    /// million blocks, and the excluded ranges are asked about for every block. When that
    /// was a walk through the ranges, the analysis of a 40 MB program took a minute instead
    /// of two seconds. Here: 50,000 functions with padding between them, all of it
    /// excluded, and nine times as many excluded ranges behind the text, which a lookup
    /// does not notice. A walk through them takes minutes in a test build and a lookup a
    /// fraction of a second, so the limit is far from both, on a fast machine as on a
    /// busy one.
    #[test]
    fn many_excluded_ranges_do_not_slow_the_blocks_down() {
        const FUNCTIONS: u64 = 50_000;
        const FUNCTION_LEN: u64 = 8;
        const RANGES_BEHIND: u64 = 450_000;
        let mut code = Vec::new();
        for i in 0..FUNCTIONS {
            code.push(0xB8); // mov eax, imm32
            code.extend_from_slice(&(i as u32).to_le_bytes());
            code.extend_from_slice(&[RET, 0xCC, 0xCC]); // ret; int3; int3
        }
        let starts: BTreeSet<u64> = (0..FUNCTIONS).map(|i| TEXT_VA + i * FUNCTION_LEN).collect();
        let mut excluded: Vec<(u64, u64)> = starts
            .iter()
            .map(|&start| (start + 6, start + FUNCTION_LEN))
            .collect();
        let behind = TEXT_VA + FUNCTIONS * FUNCTION_LEN + 16;
        excluded.extend((0..RANGES_BEHIND).map(|i| (behind + 2 * i, behind + 2 * i + 1)));
        // Every other function counts as one with an unresolved indirect jump.
        let tainted: Vec<(u64, u64)> = starts
            .iter()
            .step_by(2)
            .map(|&start| (start, start + 6))
            .collect();

        let swept = sweep(&code, TEXT_VA, 64, &starts);
        let r = region(&code);
        let input = EmitInput {
            text: &r,
            code: &code,
            bitness: 64,
            excluded: &excluded,
            tainted: &tainted,
            keep: None,
            faults_in_place: false,
            reached: None,
        };
        let begun = std::time::Instant::now();
        let result = emit_blocks(&input, &swept, &swept.leaders());
        let took = begun.elapsed();

        // One block per function, at its first instruction; nothing in the padding.
        assert_eq!(result.blocks.len() as u64, FUNCTIONS);
        assert!(
            result
                .blocks
                .iter()
                .all(|b| starts.contains(&b.va) && b.displaced_len == 5)
        );
        assert!(
            took < std::time::Duration::from_secs(20),
            "{} blocks among {} excluded ranges took {took:?}",
            result.blocks.len(),
            excluded.len()
        );
    }

    fn emit(code: &[u8], extra: &[u64], tainted: &[(u64, u64)]) -> DisassemblyResult {
        emit_with(code, extra, tainted, false)
    }

    /// A function that takes its own address with its first instruction, alone and behind
    /// a `push`: the instruction is not moved together with the place it names.
    #[test]
    fn an_instruction_that_takes_the_address_of_its_window_stays() {
        // lea rax, [rip - 7] ; ret
        let result = emit(&[0x48, 0x8D, 0x05, 0xF9, 0xFF, 0xFF, 0xFF, 0xC3], &[], &[]);
        assert!(result.blocks.is_empty(), "{:?}", result.blocks);
        assert!(
            result
                .skipped
                .iter()
                .any(|&(va, why)| va == TEXT_VA && matches!(why, SkipReason::OwnAddressInWindow)),
            "{:?}",
            result.skipped
        );
        // push rbp ; lea rax, [rip - 8] ; pop rbp ; ret: the patch goes behind the push,
        // where the lea is moved alone and names a place that stays.
        let result = emit(
            &[0x55, 0x48, 0x8D, 0x05, 0xF8, 0xFF, 0xFF, 0xFF, 0x5D, 0xC3],
            &[],
            &[],
        );
        let blocks: Vec<(u64, usize)> = result
            .blocks
            .iter()
            .map(|b| (b.va, b.displaced_len))
            .collect();
        assert_eq!(blocks, [(TEXT_VA + 1, 7)]);
    }

    /// The blocks of a Go program: faults stay in place.
    fn emit_go(code: &[u8]) -> DisassemblyResult {
        emit_with(code, &[], &[], true)
    }

    fn emit_with(
        code: &[u8],
        extra: &[u64],
        tainted: &[(u64, u64)],
        faults_in_place: bool,
    ) -> DisassemblyResult {
        let seeds: BTreeSet<u64> = extra.iter().copied().collect();
        let swept = sweep(code, TEXT_VA, 64, &seeds);
        let r = region(code);
        let input = EmitInput {
            text: &r,
            code,
            bitness: 64,
            excluded: &[],
            tainted,
            keep: None,
            faults_in_place,
            reached: None,
        };
        emit_blocks(&input, &swept, &swept.leaders())
    }

    /// The blocks of `code` as a file that names few of its functions gets them: only
    /// what the entries in `known` lead to is taken for code. With them, what is reached.
    fn emit_reached(code: &[u8], known: &[u64]) -> (DisassemblyResult, Reached) {
        let nothing = FlatImage {
            base: 0,
            bytes: Vec::new(),
        };
        emit_reached_in(code, known, &nothing)
    }

    /// [`emit_reached`] where the tables of jumps are read from `image`.
    fn emit_reached_in(
        code: &[u8],
        known: &[u64],
        image: &FlatImage,
    ) -> (DisassemblyResult, Reached) {
        emit_reached_as(code, known, &[], image, false)
    }

    /// [`emit_reached_in`] for a file that also has the addresses in `maybe` in its data
    /// (they may be the start of code and may be something else), and whose code takes
    /// absolute addresses if `absolute` is set (a program that is not position
    /// independent). The file has code in its text and in the sixteen bytes behind it.
    fn emit_reached_as(
        code: &[u8],
        known: &[u64],
        maybe: &[u64],
        image: &FlatImage,
        absolute: bool,
    ) -> (DisassemblyResult, Reached) {
        let certain: BTreeSet<u64> = known.iter().copied().collect();
        let seeds: BTreeSet<u64> = known.iter().chain(maybe).copied().collect();
        let swept = sweep(code, TEXT_VA, 64, &seeds);
        let r = region(code);
        let text_end = TEXT_VA + code.len() as u64;
        let scan = OtherCodeScan {
            text: &r,
            text_sweep: &swept,
            image,
            other_code: &[],
            executable: &[(TEXT_VA, text_end + 16)],
            bitness: 64,
            absolute_addresses: absolute,
        };
        let reached = reached_from(&scan, &seeds, &certain, &no_seeds());
        // No function start is known: a jump of unknown targets taints the whole text.
        let tainted = tainted_ranges(&reached.tables.unresolved, &no_seeds(), &r);
        let input = EmitInput {
            text: &r,
            code,
            bitness: 64,
            excluded: &[],
            tainted: &tainted,
            keep: None,
            faults_in_place: false,
            reached: Some(&reached),
        };
        let result = emit_blocks(&input, &swept, &reached.leaders());
        (result, reached)
    }

    /// Where the patches are, and how long.
    fn placed(result: &DisassemblyResult) -> Vec<(u64, usize)> {
        result
            .blocks
            .iter()
            .map(|b| (b.va - TEXT_VA, b.displaced_len))
            .collect()
    }

    /// JavaScriptCore keeps the number of an operation of its interpreter in the four
    /// bytes in front of the routine for it, and the routine is reached through a table
    /// that is filled when the program starts. These are the bytes of one such place in
    /// a program that has JavaScriptCore in it, and that is where it was patched: in the
    /// middle of the first instruction of the routine.
    #[test]
    fn data_in_front_of_a_routine_that_only_a_table_knows_is_not_patched() {
        let mut code = vec![0x43, 0x0F, 0xB6, 0x44, 0x05, 0x00]; // movzx eax, byte [r13+r8]
        code.extend_from_slice(&[0x48, 0x8D, 0x35, 0x00, 0x00, 0x01, 0x00]); // lea rsi, [rip+0x10000]
        code.extend_from_slice(&[0xFF, 0x24, 0xC6]); // jmp [rsi+rax*8]
        let number = code.len() as u64;
        code.extend_from_slice(&[0x5D, 0x00, 0x00, 0x00]); // the number of the operation
        let routine = code.len() as u64;
        code.extend_from_slice(&[0x4B, 0x0F, 0xBE, 0x54, 0x05, 0x02]); // movsx rdx, byte [r13+r8+2]
        code.extend_from_slice(&[0x43, 0x0F, 0xB6, 0x4C, 0x05, 0x01]); // movzx ecx, byte [r13+r8+1]
        code.extend_from_slice(&[0x48, 0x01, 0xCA, RET]); // add rdx, rcx; ret
        let end = code.len() as u64;

        // The number decodes as `pop rbp; add [rax], al; add [rbx+0xf], cl`, which takes
        // in two bytes of the routine. The four bytes that follow and one of the next
        // instruction make a `mov esi, imm32`, and that is an instruction a patch fits
        // in, also in a text whose indirect jumps lead nobody knows where.
        let everywhere = [(TEXT_VA, TEXT_VA + end)];
        let whole = emit(&code, &[], &everywhere);
        assert_eq!(placed(&whole), vec![(0, 6), (routine + 2, 5)]);

        // The entry leads to the jump and no further: nothing is known to enter what
        // lies behind it, and nothing of it is patched or taken for a block.
        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!(placed(&result), vec![(0, 6)]);
        assert_eq!(result.unreached, 1, "the block that begins at the number");
        assert!(result.skipped.is_empty(), "{:?}", result.skipped);
        assert!(result.short.is_empty(), "{:?}", result.short);
        assert_eq!(reached.bytes, number);
        assert_eq!(reached.tables.unresolved, vec![TEXT_VA + number - 3]);
        assert_eq!(
            reached.leaders().into_iter().collect::<Vec<_>>(),
            vec![TEXT_VA, TEXT_VA + number]
        );
    }

    #[test]
    fn what_a_reached_call_leads_to_is_code_and_what_nothing_leads_to_is_not() {
        let code = [
            0xB8, 1, 0, 0, 0, // 0x00  mov eax, 1       the known entry
            0xE8, 1, 0, 0, 0,   // 0x05  call 0x0b
            RET, // 0x0a
            0xB9, 2, 0, 0, 0,   // 0x0b  mov ecx, 2       behind a `ret`, and called
            RET, // 0x10
            0xBA, 3, 0, 0, 0,   // 0x11  mov edx, 3       behind a `ret`, and that is all
            RET, // 0x16
        ];
        // Taken whole, every one of the three is a block.
        assert_eq!(
            placed(&emit(&code, &[], &[])),
            vec![(0, 5), (0x0b, 5), (0x11, 5)]
        );

        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!(placed(&result), vec![(0, 5), (0x0b, 5)]);
        assert_eq!(result.unreached, 1);
        assert_eq!(reached.bytes, 0x11);
        // With no known entry nothing is code, the first byte of the text no more than
        // the rest.
        let (result, reached) = emit_reached(&code, &[]);
        assert!(result.blocks.is_empty(), "{:?}", result.blocks);
        assert_eq!((result.unreached, reached.bytes), (1, 0));
        // A known entry where the sweep has no instruction leads nowhere: decoding does
        // not start again there. It is still an entry.
        let (result, reached) = emit_reached(&code, &[TEXT_VA + 0x0c]);
        assert!(result.blocks.is_empty(), "{:?}", result.blocks);
        assert!(reached.entries.contains(&(TEXT_VA + 0x0c)));
    }

    #[test]
    fn a_branch_that_is_not_reached_names_no_entry() {
        let code = [
            0xB8, 1, 0, 0, 0, // 0x00  mov eax, 1       the known entry
            0xB9, 2, 0, 0, 0, // 0x05  mov ecx, 2
            0xBA, 3, 0, 0, 0,   // 0x0a  mov edx, 3
            RET, // 0x0f
            0x74, 0xF3, // 0x10  je 0x05          behind the `ret`: data, for all anyone knows
            RET,  // 0x12
        ];
        // Taken whole, the branch makes a block of the second instruction.
        assert_eq!(placed(&emit(&code, &[], &[])), vec![(0, 5), (0x05, 5)]);

        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!(placed(&result), vec![(0, 5)]);
        assert_eq!(result.unreached, 1);
        assert_eq!(
            reached.entries.iter().copied().collect::<Vec<_>>(),
            vec![TEXT_VA]
        );
        assert_eq!(
            reached.boundaries.iter().copied().collect::<Vec<_>>(),
            vec![TEXT_VA + 0x10],
            "what follows the branch begins no block either"
        );

        // The branch may be one after all. No patch reaches over the place it names: the
        // window of two instructions is given up for the one behind that place.
        let code = [
            0x31, 0xC0, // 0x00  xor eax, eax     the known entry
            0xB9, 2, 0, 0, 0,   // 0x02  mov ecx, 2
            RET, // 0x07
            0x74, 0xF8, // 0x08  je 0x02
            RET,  // 0x0a
        ];
        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!(placed(&result), vec![(0x02, 5)]);
        assert!(!reached.entries.contains(&(TEXT_VA + 2)));
        assert!(reached.kept_clear.contains(&(TEXT_VA + 2)));
    }

    #[test]
    fn a_patch_does_not_run_on_behind_an_instruction_that_only_traps() {
        // `hlt` ends no block for the sweep, and nothing runs behind it.
        let code = [
            0x31, 0xC0, // 0x00  xor eax, eax     the known entry
            0xF4, // 0x02  hlt
            0xB9, 2, 0, 0, 0,   // 0x03  mov ecx, 2       not reached
            RET, // 0x08
        ];
        assert_eq!(placed(&emit(&code, &[], &[])), vec![(0, 8)]);
        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert!(result.blocks.is_empty(), "{:?}", result.blocks);
        assert_eq!(result.short, vec![(TEXT_VA, 3)]);
        assert_eq!(reached.bytes, 3);

        // Nor over bytes that are no instruction, to where the sweep goes on: that place
        // is known from a jump which is not reached itself.
        let code = [
            0xEB, 0x05, // 0x00  jmp 0x07         not reached: the text begins here, no more
            0x31, 0xC0, // 0x02  xor eax, eax     the known entry
            0x90, 0x90, // 0x04  nop; nop
            0x06, // 0x06  no instruction in 64-bit code
            0xB9, 2, 0, 0, 0,   // 0x07  mov ecx, 2
            RET, // 0x0c
        ];
        let (result, reached) = emit_reached(&code, &[TEXT_VA + 2]);
        assert!(result.blocks.is_empty(), "{:?}", result.blocks);
        assert_eq!(result.short, vec![(TEXT_VA + 2, 4)]);
        assert_eq!((result.unreached, reached.bytes), (1, 4));

        // Nothing runs behind `ud2`, `int3`, a return or a jump either. Behind a call and
        // a system call something does: they come back, as far as anyone can tell.
        for (what, stops, instruction) in [
            ("ud2", true, &[0x0F, 0x0B][..]),
            ("int3", true, &[0xCC]),
            ("ret", true, &[RET]),
            ("jmp rax", true, &[0xFF, 0xE0]),
            ("jmp +0", true, &[0xEB, 0x00]),
            ("call rax", false, &[0xFF, 0xD0]),
            ("syscall", false, &[0x0F, 0x05]),
            ("int 0x80", false, &[0xCD, 0x80]),
            ("je +0", false, &[0x74, 0x00]),
        ] {
            // mov eax, 1; the instruction; mov ecx, 2; ret. A jump to the next instruction
            // reaches it as its target, so that one goes over the rest.
            let mut code = [&[0xB8, 1, 0, 0, 0][..], instruction].concat();
            if what == "jmp +0" {
                *code.last_mut().unwrap() = 6;
            }
            let behind = code.len() as u64;
            code.extend_from_slice(&[0xB9, 2, 0, 0, 0, RET]);
            let (_, reached) = emit_reached(&code, &[TEXT_VA]);
            let all = code.len() as u64;
            assert_eq!(reached.bytes, if stops { behind } else { all }, "{what}");
        }
    }

    #[test]
    fn the_cases_of_a_jump_table_are_reached_when_the_jump_is() {
        // The table names the first two of three cases.
        let table_va = 0x2000u64;
        let code = pic_switch(table_va, 3);
        let case = |n: u64| 16 + 8 * n;
        let mut table = Vec::new();
        for target in [TEXT_VA + case(0), TEXT_VA + case(1), 0x7000] {
            table.extend_from_slice(&((target as i64 - table_va as i64) as i32).to_le_bytes());
        }
        let image = FlatImage {
            base: table_va,
            bytes: table,
        };

        // A case is seven one-byte nops and a `ret`, which follows padding and begins a
        // block of its own.
        let (result, reached) = emit_reached_in(&code, &[TEXT_VA], &image);
        assert_eq!(placed(&result), vec![(0, 7), (case(0), 5), (case(1), 5)]);
        assert_eq!(result.unreached, 1, "the third case");
        assert_eq!(reached.tables.targets.len(), 2);
        assert!(reached.tables.unresolved.is_empty());

        // A jump that nothing leads to leads nowhere itself. What its table names is
        // kept clear of all the same.
        let (result, reached) = emit_reached_in(&code, &[], &image);
        assert!(result.blocks.is_empty(), "{:?}", placed(&result));
        assert!(reached.tables.targets.is_empty());
        assert!(reached.kept_clear.contains(&(TEXT_VA + case(1))));
    }

    /// `lea rax, [rip+..]` at offset `at` of the text, which takes the address of offset
    /// `to`.
    fn lea_rax(at: usize, to: usize) -> [u8; 7] {
        let distance = (to as i32 - (at as i32 + 7)).to_le_bytes();
        [
            0x48,
            0x8D,
            0x05,
            distance[0],
            distance[1],
            distance[2],
            distance[3],
        ]
    }

    /// A text whose entry takes the address of what stands at offset 0x10 and returns:
    /// `lea rax, [rip+..]; ret`, padding that is never run, and `there` from 0x10 on.
    fn takes_the_address_of(there: &[u8]) -> Vec<u8> {
        let mut code = lea_rax(0, 0x10).to_vec();
        code.push(RET);
        code.resize(0x10, 0xCC);
        code.extend_from_slice(there);
        code
    }

    const MOV_EDX_3: [u8; 5] = [0xBA, 3, 0, 0, 0];

    /// A function whose address the code takes is not called by anything in the file:
    /// `main` is handed to the C library, a callback to whoever calls it back. What the
    /// address leads to passes for code, and is taken for code.
    #[test]
    fn an_address_that_the_code_takes_leads_on_where_code_lies() {
        let code = takes_the_address_of(&[MOV_EDX_3.as_slice(), &[RET]].concat());
        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!(placed(&result), vec![(0, 7), (0x10, 5)]);
        assert_eq!((reached.taken, reached.refused), (1, 0));
        // The padding between the two is reached by nothing.
        assert_eq!(reached.bytes, 8 + 6);

        // What it leads to is followed like everything else: a jump, and a call whose
        // callee nothing else names.
        let mut code = takes_the_address_of(&[0xEB, 0x0E]); // 0x10  jmp 0x20
        code.resize(0x20, 0xCC);
        code.extend_from_slice(&[0xE8, 0x0B, 0, 0, 0, RET]); // 0x20  call 0x30; ret
        code.resize(0x30, 0xCC);
        code.extend_from_slice(&MOV_EDX_3); // 0x30
        code.push(RET);
        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!(placed(&result), vec![(0, 7), (0x20, 5), (0x30, 5)]);
        assert_eq!((reached.taken, reached.refused), (1, 0));
    }

    /// The address that the code takes is that of a table in the text as often as that
    /// of a function. What lies there is taken for code only if it passes for code.
    #[test]
    fn an_address_of_what_does_not_pass_for_code_leads_nowhere() {
        // What stands at the address, and whether it passes.
        let cases: [(&str, &[u8], bool); 19] = [
            ("text", b"hello, world\n\0", false),
            ("zeros", &[0; 8], false),
            // The first constants of SHA-256: the second byte is no instruction.
            (
                "constants",
                &[0x98, 0x2F, 0x8A, 0x42, 0x91, 0x44, 0x37, 0x71],
                false,
            ),
            ("a small number", &[1, 0, 0, 0, RET], false),
            ("it runs over the end of the text", &MOV_EDX_3, false),
            ("in al, dx", &[0xEC, RET], false),
            ("out dx, al", &[0xEE, RET], false),
            ("cli", &[0xFA, RET], false),
            ("iretq", &[0x48, 0xCF], false),
            ("retf", &[0xCB], false),
            ("int 0x21", &[0xCD, 0x21, RET], false),
            ("mov ds, eax", &[0x8E, 0xD8, RET], false),
            ("a jump out of the file", &[0xE9, 0, 0, 0, 0x10], false),
            ("a call out of the file", &[0xE8, 0, 0, 0, 0x10, RET], false),
            ("hlt", &[0xF4], true),
            ("int 0x80", &[0xCD, 0x80, RET], true),
            ("syscall", &[0x0F, 0x05, RET], true),
            ("ud2", &[0x0F, 0x0B], true),
            // Into the code that the file has behind its text (another section).
            ("a jump into other code", &[0xE9, 0x08, 0, 0, 0], true),
        ];
        for (what, there, passes) in cases {
            let code = takes_the_address_of(there);
            let (result, reached) = emit_reached(&code, &[TEXT_VA]);
            assert_eq!(
                (reached.taken, reached.refused),
                if passes { (1, 0) } else { (0, 1) },
                "{what}"
            );
            let patched_there = result.blocks.iter().any(|b| b.va >= TEXT_VA + 0x10);
            assert!(!patched_there || passes, "{what}: {:?}", placed(&result));
            // It is an entry all the same: no patch of what is reached lies across it.
            assert!(reached.entries.contains(&(TEXT_VA + 0x10)), "{what}");
            if !passes {
                assert_eq!(reached.bytes, 8, "{what}");
                assert!(result.skipped.is_empty(), "{what}: {:?}", result.skipped);
            }
        }

        // A jump or a call to where the sweep has no instruction: into the `mov` at 0x20.
        for goes in [[0xEB, 0x0F], [0x74, 0x0F]] {
            let mut code = takes_the_address_of(&goes); // 0x10  jmp / je 0x21
            code.push(RET);
            code.resize(0x20, 0xCC);
            code.extend_from_slice(&[MOV_EDX_3.as_slice(), &[RET]].concat());
            let (_, reached) = emit_reached(&code, &[TEXT_VA]);
            assert_eq!((reached.taken, reached.refused), (0, 1), "{goes:x?}");
        }
        // What it jumps to is judged with it.
        let mut code = takes_the_address_of(&[0x74, 0x0E, RET]); // 0x10  je 0x20; ret
        code.resize(0x20, 0xCC);
        code.extend_from_slice(&[0xEC, RET]); // 0x20  in al, dx
        let (_, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!((reached.taken, reached.refused), (0, 1));
    }

    /// What is entered for certain is followed first, and what an address leads to is
    /// judged by the rest: an instruction that real code has is real, also one that a
    /// program seldom has.
    #[test]
    fn what_is_certain_is_not_judged() {
        let mut code = takes_the_address_of(&[0xEB, 0x0E]); // 0x10  jmp 0x20
        code.resize(0x20, 0xCC);
        code.extend_from_slice(&[0xEC, RET]); // 0x20  in al, dx; ret
        let (_, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!((reached.taken, reached.refused), (0, 1));
        let (_, reached) = emit_reached(&code, &[TEXT_VA, TEXT_VA + 0x20]);
        assert_eq!((reached.taken, reached.refused), (1, 0));
        assert_eq!(reached.bytes, 8 + 2 + 2);
    }

    /// The address of a table is used to read from the table: the register it was put
    /// into addresses memory right away. Such an address is not asked what it leads to.
    #[test]
    fn an_address_that_memory_is_read_through_is_that_of_a_table() {
        // 0x00  lea rax, [rip+..]    the address of 0x20
        // 0x07  <what is done with rax>
        //       ret
        // 0x20  mov edx, 3; ret      what would pass for code
        let text = |with_rax: &[u8]| {
            let mut code = lea_rax(0, 0x20).to_vec();
            code.extend_from_slice(with_rax);
            code.push(RET);
            code.resize(0x20, 0xCC);
            code.extend_from_slice(&MOV_EDX_3);
            code.push(RET);
            code
        };
        let asked = |with_rax: &[u8]| {
            let (_, reached) = emit_reached(&text(with_rax), &[TEXT_VA]);
            (reached.taken, reached.refused)
        };
        // mov ecx, [rax+rcx*4]: a read through the address.
        assert_eq!(asked(&[0x8B, 0x0C, 0x88]), (0, 0));
        // add rax, rcx; mov cl, [rax]: through what was made from it.
        assert_eq!(asked(&[0x48, 0x01, 0xC8, 0x8A, 0x08]), (0, 0));
        // mov [rcx+rax*8], rdx: a write, with the address as the index.
        assert_eq!(asked(&[0x48, 0x89, 0x14, 0xC1]), (0, 0));
        // mov [rcx], rax: the address itself is stored, which is what is done with the
        // address of a function.
        assert_eq!(asked(&[0x48, 0x89, 0x01]), (1, 0));
        // mov rax, rcx; mov ecx, [rax]: the register has another value by then.
        assert_eq!(asked(&[0x48, 0x89, 0xC8, 0x8B, 0x08]), (1, 0));
        // lea rcx, [rax+8]: an address is made from it, nothing is read.
        assert_eq!(asked(&[0x48, 0x8D, 0x48, 0x08]), (1, 0));
        // call rax
        assert_eq!(asked(&[0xFF, 0xD0]), (1, 0));
    }

    /// What an instruction reads is data, whatever else takes its address.
    #[test]
    fn what_the_code_reads_is_no_code() {
        // 0x00  lea rax, [rip+..]    the address of 0x20
        // 0x07  mov ecx, [rip+..]    reads the four bytes at 0x20
        // 0x0d  ret
        // 0x20  mov edx, 3; ret
        let mut code = lea_rax(0, 0x20).to_vec();
        code.extend_from_slice(&[0x8B, 0x0D, 0x13, 0, 0, 0, RET]);
        code.resize(0x20, 0xCC);
        code.extend_from_slice(&MOV_EDX_3);
        code.push(RET);
        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!((reached.taken, reached.refused), (0, 1));
        assert_eq!(placed(&result), vec![(0, 7)]);
    }

    /// A pointer in the data of the file is the address of a function in most cases, and
    /// can be that of anything in the text. It leads on where code lies. An entry that a
    /// symbol or an unwind table names is not asked.
    #[test]
    fn a_pointer_in_data_leads_on_where_code_lies() {
        let nothing = FlatImage {
            base: 0,
            bytes: Vec::new(),
        };
        let mut code = vec![RET]; // 0x00  the entry point
        code.resize(0x10, 0xCC);
        code.extend_from_slice(&[MOV_EDX_3.as_slice(), &[RET]].concat()); // 0x10  code
        code.resize(0x20, 0xCC);
        code.extend_from_slice(b"hello, world\n\0"); // 0x20  a text
        code.push(RET);
        let (function, text) = (TEXT_VA + 0x10, TEXT_VA + 0x20);

        let (result, reached) =
            emit_reached_as(&code, &[TEXT_VA], &[function, text], &nothing, false);
        assert_eq!(placed(&result), vec![(0x10, 5)]);
        assert_eq!((reached.taken, reached.refused), (1, 1));
        // Named as a function, the text is taken for one.
        let (_, reached) = emit_reached_as(&code, &[TEXT_VA, text], &[function], &nothing, false);
        assert_eq!((reached.taken, reached.refused), (1, 0));
        assert!(reached.bytes > 1 + 6 + 14);
    }

    /// A program that is not position independent takes the address of a function as a
    /// number: `mov edi, offset main`, `push offset handler`. Such a number is asked what
    /// it leads to; one that is compared or added is a number.
    #[test]
    fn an_immediate_that_is_moved_or_pushed_may_be_an_address() {
        let nothing = FlatImage {
            base: 0,
            bytes: Vec::new(),
        };
        let there = (TEXT_VA as u32 + 0x10).to_le_bytes();
        let text = |opcode: &[u8]| {
            let mut code = [opcode, there.as_slice(), &[RET]].concat();
            code.resize(0x10, 0xCC);
            code.extend_from_slice(&MOV_EDX_3);
            code.push(RET);
            code
        };
        let asked = |opcode: &[u8], absolute: bool| {
            let (_, reached) = emit_reached_as(&text(opcode), &[TEXT_VA], &[], &nothing, absolute);
            (reached.taken, reached.refused)
        };
        assert_eq!(asked(&[0xBF], true), (1, 0), "mov edi, imm32");
        assert_eq!(asked(&[0x68], true), (1, 0), "push imm32");
        assert_eq!(
            asked(&[0x48, 0xC7, 0x01], true),
            (1, 0),
            "mov qword [rcx], imm32"
        );
        assert_eq!(asked(&[0x3D], true), (0, 0), "cmp eax, imm32");
        assert_eq!(asked(&[0x05], true), (0, 0), "add eax, imm32");
        // In a position-independent file such a number is no address.
        assert_eq!(asked(&[0xBF], false), (0, 0));
        assert_eq!(asked(&[0x68], false), (0, 0));
    }

    /// Data in front of a routine whose address the code takes (JavaScriptCore again,
    /// where the routines are found by `lea`). Where the data decodes into the routine,
    /// the sweep has no instruction at the start of the routine: the routine is known to
    /// be entered there, and nothing that lies across that place passes for code. Where
    /// the data ends with an instruction, the routine is taken for code from its start,
    /// and the data in front of it is not.
    #[test]
    fn data_in_front_of_a_routine_whose_address_is_taken_is_not_patched() {
        // 0x00  lea rax, [rip+..]   the address of the routine at 0x24
        // 0x07  lea rax, [rip+..]   the address of the number in front of it, at 0x20
        // 0x0e  ret
        // 0x20  .long number
        // 0x24  mov rax, rdi; add rax, rax; add rax, rax; ret
        let text = |number: [u8; 4]| {
            let mut code = lea_rax(0, 0x24).to_vec();
            code.extend_from_slice(&lea_rax(7, 0x20));
            code.push(RET);
            code.resize(0x20, 0xCC);
            code.extend_from_slice(&number);
            code.extend_from_slice(&[0x48, 0x89, 0xF8, 0x48, 0x01, 0xC0, 0x48, 0x01, 0xC0, RET]);
            code
        };

        // `mov eax, imm32` with the first byte of the routine as its last: what follows
        // is `mov eax, edi` and the rest of the routine, all of which is of a program.
        // The whole sweep has a patch over the number and the start of the routine.
        let code = text([0xB8, 1, 2, 3]);
        let whole = emit(&code, &[], &[]);
        assert!(placed(&whole).contains(&(0x20, 5)), "{:?}", placed(&whole));
        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!(placed(&result), vec![(0, 7)]);
        assert_eq!((reached.taken, reached.refused), (0, 1));
        assert_eq!(reached.bytes, 15);

        // `add [rax], eax; add [rax], al` ends where the routine begins.
        let code = text([1, 0, 0, 0]);
        let (result, reached) = emit_reached(&code, &[TEXT_VA]);
        assert_eq!(placed(&result), vec![(0, 7), (0x24, 6)]);
        assert_eq!((reached.taken, reached.refused), (1, 1));
        assert_eq!(reached.bytes, 15 + 10);
    }

    const MOV_RCX_AT_RAX_8: [u8; 4] = [0x48, 0x8B, 0x48, 0x08]; // mov rcx, [rax+8]
    const TEST_RCX_RCX: [u8; 3] = [0x48, 0x85, 0xC9];
    const JE_NEXT: [u8; 2] = [0x74, 0x00];
    const RET: u8 = 0xC3;

    #[test]
    fn the_patch_moves_behind_an_instruction_that_can_fault() {
        //   0x1000  mov rcx, [rax+8]     faults when rax is nil
        //   0x1004  test rcx, rcx
        //   0x1007  je 0x1009
        //   0x1009  ret
        let mut code = Vec::new();
        code.extend_from_slice(&MOV_RCX_AT_RAX_8);
        code.extend_from_slice(&TEST_RCX_RCX);
        code.extend_from_slice(&JE_NEXT);
        code.push(RET);

        // As a rule the window is the start of the block: the load and the test.
        let plain = emit(&code, &[], &[]);
        assert_eq!(plain.blocks[0].va, TEXT_VA);
        assert_eq!(plain.blocks[0].displaced_len, 7);

        // In a Go program the load stays, and the test and the branch are moved.
        let go = emit_go(&code);
        assert_eq!(go.blocks.len(), 1, "{:?}", go.blocks);
        let block = &go.blocks[0];
        assert_eq!(block.va, TEXT_VA + 4);
        assert_eq!(block.displaced_len, 5);
        assert_eq!(block.displaced_bytes, code[4..9]);
        assert_eq!(block.file_offset, 4);
        assert_eq!(block.block_id, fnv_hash_u16(TEXT_VA + 4));
    }

    #[test]
    fn a_block_with_no_place_free_of_faults_is_not_patched() {
        //   0x1000  mov rcx, [rax+8]; ret
        let mut code = MOV_RCX_AT_RAX_8.to_vec();
        code.push(RET);
        assert_eq!(emit(&code, &[], &[]).blocks.len(), 1);

        let go = emit_go(&code);
        assert!(go.blocks.is_empty(), "{:?}", go.blocks);
        assert!(
            go.skipped
                .iter()
                .any(|&(va, why)| va == TEXT_VA && matches!(why, SkipReason::FaultInWindow)),
            "the reason is on record"
        );
    }

    #[test]
    fn memory_that_is_always_there_does_not_hold_the_patch_back() {
        let cases: [(&str, &[u8]); 5] = [
            // The stack check at the start of every Go function: cmp rsp, [r14+0x10]; jbe.
            (
                "through r14, the running goroutine",
                &[0x49, 0x3B, 0x66, 0x10, 0x0F, 0x86, 0, 0, 0, 0],
            ),
            ("through rsp", &[0x48, 0x8B, 0x4C, 0x24, 0x08, RET]),
            ("through rbp", &[0x48, 0x8B, 0x4D, 0x08, 0x90, RET]),
            ("relative to rip", &[0x48, 0x8B, 0x0D, 0x10, 0, 0, 0, RET]),
            // lea computes an address and reads nothing.
            ("lea", &[0x48, 0x8D, 0x48, 0x08, 0x90, RET]),
        ];
        for (what, code) in cases {
            let go = emit_go(code);
            assert_eq!(
                go.blocks.first().map(|b| b.va),
                Some(TEXT_VA),
                "{what}: {:?}",
                go.skipped
            );
        }
    }

    #[test]
    fn a_string_instruction_and_an_indexed_access_can_fault() {
        // rep movsb; mov eax, 1; ret
        let go = emit_go(&[0xF3, 0xA4, 0xB8, 1, 0, 0, 0, RET]);
        assert_eq!(go.blocks[0].va, TEXT_VA + 2);
        // mov rcx, [rsp+rax*8]; mov eax, 1; ret: the index can be anything.
        let go = emit_go(&[0x48, 0x8B, 0x0C, 0xC4, 0xB8, 1, 0, 0, 0, RET]);
        assert_eq!(go.blocks[0].va, TEXT_VA + 4);
    }

    #[test]
    fn the_patch_does_not_move_behind_a_branch() {
        //   0x1000  mov rcx, [rax]       faults when rax is nil
        //   0x1003  call 0x1010          a window of its own
        //   0x1008  ret
        let mut code = vec![0x48, 0x8B, 0x08, 0xE8, 8, 0, 0, 0, RET];
        code.resize(0x10, 0x90);
        code.push(RET);
        let go = emit_go(&code);
        let first = go
            .blocks
            .iter()
            .find(|b| b.va < TEXT_VA + 8)
            .expect("a block");
        assert_eq!((first.va, first.displaced_len), (TEXT_VA + 3, 5));

        //   0x1000  mov rcx, [rax]
        //   0x1003  jmp 0x1005           too short for a patch, and nothing behind it
        //   0x1005  nop (x5); ret        belongs to this block
        let mut code = vec![0x48, 0x8B, 0x08, 0xEB, 0x00];
        code.extend_from_slice(&[0x90; 5]);
        code.push(RET);
        let go = emit_go(&code);
        assert!(
            go.blocks.iter().all(|b| b.va >= TEXT_VA + 5),
            "{:?}",
            go.blocks
        );
    }

    #[test]
    fn a_leader_ends_the_block_that_precedes_it() {
        // Eight one-byte nops then ret. A hidden target at +2 cuts the first block to two
        // bytes, which is too short to patch: no block there, and nothing is clobbered.
        let code = [0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3];
        assert_eq!(emit(&code, &[], &[]).blocks.len(), 1);
        let cut = emit(&code, &[TEXT_VA + 2], &[]);
        assert!(cut.blocks.iter().all(|b| b.va != TEXT_VA));
        // The block that starts at the hidden target is still fine.
        assert!(cut.blocks.iter().any(|b| b.va == TEXT_VA + 2));
    }

    #[test]
    fn leader_in_the_middle_of_an_instruction_blocks_the_patch() {
        // `mov eax, 1` is one five-byte instruction; something branches to byte +2 of it
        // (like glibc's lock-prefix trick). Patching it would break that entry point.
        let code = [0xB8, 1, 0, 0, 0, 0xC3];
        assert_eq!(emit(&code, &[], &[]).blocks.len(), 1);
        let hidden = emit(&code, &[TEXT_VA + 2], &[]);
        assert!(hidden.blocks.iter().all(|b| b.va != TEXT_VA));
        assert!(
            hidden
                .skipped
                .iter()
                .any(|&(va, why)| va == TEXT_VA && matches!(why, SkipReason::InteriorTarget))
        );
    }

    #[test]
    fn tainted_functions_only_allow_single_instruction_windows() {
        // Block A: five one-byte nops (window of five instructions).
        // Block B (seed): one 5-byte instruction `mov eax, 1`.
        let mut code = vec![0x90; 5];
        let b = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0xB8, 1, 0, 0, 0]);
        code.push(0xC3);
        let tainted = [(TEXT_VA, TEXT_VA + code.len() as u64)];
        let r = emit(&code, &[b], &tainted);
        let starts: Vec<u64> = r.blocks.iter().map(|b| b.va).collect();
        assert_eq!(
            starts,
            vec![b],
            "only the single-instruction window survives"
        );
        assert!(
            r.skipped.iter().any(
                |&(va, why)| va == TEXT_VA && matches!(why, SkipReason::UnresolvedIndirectJump)
            )
        );
    }

    #[test]
    fn module_filter_hides_blocks_but_not_leaders() {
        // Two functions of 6-byte bodies back to back; the second is excluded by `keep`.
        let mut code = Vec::new();
        code.extend_from_slice(&[0x90; 5]);
        code.push(0xC3);
        let second = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0x90; 5]);
        code.push(0xC3);
        let seeds: BTreeSet<u64> = [second].into_iter().collect();
        let swept = sweep(&code, TEXT_VA, 64, &seeds);
        let r = region(&code);
        let keep = |va: u64| va < second;
        let input = EmitInput {
            text: &r,
            code: &code,
            bitness: 64,
            excluded: &[],
            tainted: &[],
            keep: Some(&keep),
            faults_in_place: false,
            reached: None,
        };
        let out = emit_blocks(&input, &swept, &swept.leaders());
        assert_eq!(out.blocks.len(), 1);
        assert_eq!(out.blocks[0].va, TEXT_VA);
        // The first block's window still ends exactly at `second`, not past it.
        assert!(out.blocks[0].displaced_len <= 6);
    }

    #[test]
    fn tainted_ranges_span_the_enclosing_function() {
        let starts: BTreeSet<u64> = [0x1000, 0x1100, 0x1200].into_iter().collect();
        let text = TextRegion {
            va: 0x1000,
            file_offset: 0,
            size: 0x300,
        };
        let got = tainted_ranges(&[0x1150, 0x1160, 0x1250], &starts, &text);
        assert_eq!(got, vec![(0x1100, 0x1200), (0x1200, 0x1300)]);
    }

    #[test]
    fn a_refused_window_is_tried_again_further_into_the_block() {
        // xor eax, eax ; mov ecx, 1 ; ret, in a function with an indirect jump of unknown
        // targets: a window of two instructions is not safe there, the one of `mov` is.
        let code = [0x31, 0xC0, 0xB9, 1, 0, 0, 0, RET];
        let tainted = [(TEXT_VA, TEXT_VA + code.len() as u64)];
        let r = emit(&code, &[], &tainted);
        let placed: Vec<(u64, usize)> = r.blocks.iter().map(|b| (b.va, b.displaced_len)).collect();
        assert_eq!(placed, vec![(TEXT_VA + 2, 5)]);
        assert_eq!(r.blocks[0].displaced_bytes, [0xB9, 1, 0, 0, 0]);
        assert!(r.skipped.is_empty(), "{:?}", r.skipped);

        // Not behind an instruction that may not come back: syscall ; mov ecx, 1 ; ret.
        let code = [0x0F, 0x05, 0xB9, 1, 0, 0, 0, RET];
        let r = emit(&code, &[], &tainted);
        assert!(r.blocks.is_empty(), "{:?}", r.blocks.len());
        assert!(
            r.skipped.iter().any(
                |&(va, why)| va == TEXT_VA && matches!(why, SkipReason::UnresolvedIndirectJump)
            )
        );

        // And not into the next block: nop ; nop ; then a block that others enter.
        let code = [0x90, 0x90, 0xB9, 1, 0, 0, 0, RET];
        let r = emit(&code, &[TEXT_VA + 2], &tainted);
        let starts: Vec<u64> = r.blocks.iter().map(|b| b.va).collect();
        assert_eq!(starts, vec![TEXT_VA + 2]);
        assert_eq!(r.short, vec![(TEXT_VA, 2)]);
    }

    #[test]
    fn blocks_shorter_than_a_patch_are_counted() {
        // jmp to the next instruction (two bytes) ; ret (one byte) ; mov eax, 1 ; ret.
        let code = [0xEB, 0x00, RET, 0xB8, 1, 0, 0, 0, RET];
        let r = emit(&code, &[], &[]);
        let starts: Vec<u64> = r.blocks.iter().map(|b| b.va).collect();
        assert_eq!(starts, vec![TEXT_VA + 3]);
        assert_eq!(r.short, vec![(TEXT_VA, 2), (TEXT_VA + 2, 1)]);
        assert!(r.skipped.is_empty(), "{:?}", r.skipped);
        let said = r.short_block_summary().expect("a summary");
        assert!(said.starts_with("2 of the 3 basic blocks (66%)"), "{said}");
        assert!(
            said.ends_with("1 of one byte, 1 of two, 0 of three, 0 of four"),
            "{said}"
        );

        // Nothing is said where every block has room for its patch.
        let r = emit(&[0xB8, 1, 0, 0, 0, RET], &[], &[]);
        assert!(r.short.is_empty() && r.short_block_summary().is_none());
    }

    #[test]
    fn code_between_two_pages_of_invalid_instructions_is_fenced_in() {
        let fence = |bytes: usize| [0x0F, 0x0B].repeat(bytes / 2);
        // What a tool of Valgrind keeps for the program under it begins like this.
        let kept: &[u8] = &[
            0x48, 0xC7, 0xC0, 0x0F, 0x00, 0x00, 0x00, 0x0F, 0x05, 0x0F, 0x0B, 0x48, 0xC7, 0xC0,
            0x60, 0x00, 0x00, 0x00, 0x0F, 0x05, 0xC3,
        ];
        let with = |before: usize, first: usize, between: &[u8], second: usize| {
            let mut code = vec![0x90; before];
            code.extend(fence(first));
            code.extend_from_slice(between);
            code.extend(fence(second));
            code.extend([0xC3; 40]);
            code
        };
        let va = 0x5800_1000;
        // The fences need not begin on a page, nor at an even address.
        let code = with(0x1e9, 4096, kept, 4096);
        let end = 0x1e9 + 4096 + kept.len() as u64 + 4096;
        assert_eq!(fenced_code(&code, va), vec![(va + 0x1e9, va + end)]);
        // A fence shorter than a page is none, on either side.
        assert_eq!(fenced_code(&with(0x1e9, 4094, kept, 4096), va), vec![]);
        assert_eq!(fenced_code(&with(0x1e9, 4096, kept, 4094), va), vec![]);
        // One fence alone fences nothing in, and neither do two that are far apart.
        assert_eq!(fenced_code(&with(0x1e9, 4096, kept, 0), va), vec![]);
        let far = vec![0x90; crate::fenced::MOST_FENCED_IN + 1];
        assert_eq!(fenced_code(&with(0x1e9, 4096, &far, 4096), va), vec![]);
        // And code that only has `ud2` in it, as every program has behind a call that
        // does not return, is not fenced in.
        let plain: Vec<u8> = [0xE8, 0, 0, 0, 0, 0x0F, 0x0B, 0xC3].repeat(4096);
        assert_eq!(fenced_code(&plain, va), vec![]);
    }
}
