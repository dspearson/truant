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

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use iced_x86::{
    CodeSize, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};

use crate::detect::FaultsInPlace;
use crate::disasm::{BasicBlock, DisassemblyResult, SkipReason, TrapRun, fnv_hash_u16};
use crate::ranges::Ranges;
use crate::x86_reloc::{CallShape, classify_window};

/// Bytes a patch needs: a `JMP rel32`.
const PATCH_LEN: usize = 5;
/// How many instructions to look back from an indirect jump for anything that may name a
/// table, where it is enough that one may ([`table_candidates`]).
const JUMP_LOOKBACK: usize = 64;
/// How many instructions the walk back from one indirect jump looks at before it gives up
/// ([`Flow`]).
const WALK_LIMIT: usize = 16384;
/// How many instructions in a row hand a value on to the jump at most: a copy of a sum of
/// an entry that was read through a copy, and so on.
const WALK_DEPTH: usize = 8;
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

    /// The address that the entries of a jump table count from, where the format has
    /// tables whose entries are offsets from one address for the whole file: a 64-bit PE
    /// image, from where it is loaded. `None` where a table of offsets counts from its
    /// own address and from nothing else.
    fn base_of_offsets(&self) -> Option<u64> {
        None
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
    /// Those of the entries that are entries only by what stands in front of them: the
    /// first instruction behind padding, which is no seed and which no branch or call of
    /// the text goes to. That is where a compiler puts what is come to through a table
    /// or a pointer. Nothing names such a place: it is an entry by its looks.
    pub by_padding_alone: BTreeSet<u64>,
}

impl Sweep {
    /// Entries and boundaries together: every place a basic block can start or end.
    pub fn leaders(&self) -> BTreeSet<u64> {
        self.entries.union(&self.boundaries).copied().collect()
    }

    /// The entries that nothing names: [`Sweep::by_padding_alone`] without the places
    /// that the caller knows to be entered besides, which are `ways_in` (what the file
    /// says is entered and what the code takes the address of) and what the jump tables
    /// name.
    pub fn named_by_nothing(&self, ways_in: &BTreeSet<u64>, tables: &JumpTables) -> BTreeSet<u64> {
        self.by_padding_alone
            .iter()
            .copied()
            .filter(|place| !ways_in.contains(place) && !tables.targets.contains(place))
            .collect()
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
        .filter_map(|i| read_of_the_text(i, text))
        .collect();
    read.sort_unstable();
    read.dedup();
    read
}

/// The places of the text that its code reads or writes through an address it took, in
/// ascending order: `lea rdx, [rip + table]` and, in the instructions that follow, `mov
/// eax, [rdx + rax*4]`. In code that is not position independent the address may be a
/// number (`mov edx, table`), or stand in the read itself (`mov eax, [rax*4 + table]`).
///
/// An address of the text that code takes is that of a function as a rule. Where it is
/// used to address memory right away it is that of data: a jump table that hand-written
/// code keeps beside the routine which jumps through it, a table of constants, or code
/// that the program reads, to copy it or to check it. [`read_as_data`] knows the reads
/// that name their place by themselves, and how many bytes they read. Of what is read
/// through a register only where it begins is known: whoever asks keeps clear of it up
/// to the end of the function that it lies in.
pub fn read_through_an_address(
    instructions: &[Instruction],
    text: &TextRegion,
    absolute_addresses: bool,
) -> BTreeSet<u64> {
    let mut places = BTreeSet::new();
    let mut info = InstructionInfoFactory::new();
    for (at, instr) in instructions.iter().enumerate() {
        let place = match address_taken(instr, text, absolute_addresses) {
            Some(Taken {
                address,
                into: Some(register),
            }) => first_read_through(instructions, at, register, address, &mut info),
            _ => None,
        };
        // A read that names its table in its displacement, with an index that counts
        // the entries and nothing else. (With a base register as well, the displacement
        // is as often a distance into a very large object: the heap of a Go program is
        // one of several megabytes, and its fields are read at displacements that are
        // addresses of the text. What is read at an address alone is for
        // [`read_as_data`], which knows how much is read.)
        let stated = (absolute_addresses
            && !matches!(instr.mnemonic(), Mnemonic::Lea | Mnemonic::Nop)
            && (0..instr.op_count()).any(|n| instr.op_kind(n) == OpKind::Memory)
            && instr.memory_base() == Register::None
            && instr.memory_index() != Register::None
            && !matches!(instr.memory_segment(), Register::FS | Register::GS))
        .then(|| instr.memory_displacement64());
        places.extend(
            place
                .into_iter()
                .chain(stated)
                .filter(|&at| text.contains(at)),
        );
    }
    places
}

/// Where the first of the instructions that follow instruction `at` in a row reads or
/// writes memory through `register`, which holds `address`: at the address and the
/// displacement of the access, from where an index counts. `None` if the register is
/// given another value first, or the row ends at a jump or a call
/// ([`addresses_memory_next`]).
fn first_read_through(
    insns: &[Instruction],
    at: usize,
    register: Register,
    address: u64,
    info: &mut InstructionInfoFactory,
) -> Option<u64> {
    for pair in insns[at..].windows(2).take(USE_AHEAD) {
        let (before, instr) = (&pair[0], &pair[1]);
        if instr.ip() != before.next_ip() {
            return None;
        }
        match use_of_an_address(instr, register) {
            // A long `nop` names a register and reads nothing.
            Some(true) if is_nop(instr) => {}
            Some(true) if instr.memory_base().full_register() == register => {
                return Some(address.wrapping_add(instr.memory_displacement64()));
            }
            Some(true) => return Some(address),
            Some(false) => return None,
            // Given another value by an instruction that is no `mov` (`imul rdx, [rsp],
            // 0x48`, `xor edx, edx`): what is read through the register behind it is read
            // through something else.
            None if overwrites(info, instr, register) => return None,
            None => {}
        }
    }
    None
}

/// True if `instr` gives `register` (a full register), or a part of it, a value without
/// reading it for that: `imul rdx, [rsp], 0x48`, `xor edx, edx`, `setne dl`. (An `add`
/// reads what it writes: the address is still what the value is made from.)
fn overwrites(info: &mut InstructionInfoFactory, instr: &Instruction, register: Register) -> bool {
    info.info(instr)
        .used_registers()
        .iter()
        .any(|used| used.register().full_register() == register && used.access() == OpAccess::Write)
}

/// The bytes of `text` that `instr` reads or writes as data, as `[start, end)`: what it
/// addresses relative to itself or by a plain address (see [`read_as_data`]).
fn read_of_the_text(instr: &Instruction, text: &TextRegion) -> Option<(u64, u64)> {
    // `lea` takes the address and reads nothing; how much is read from it later is not
    // known here.
    let size = instr.memory_size().size() as u64;
    if size == 0 || instr.mnemonic() == Mnemonic::Lea {
        return None;
    }
    let address = if instr.is_ip_rel_memory_operand() {
        instr.ip_rel_memory_address()
    } else if (0..instr.op_count()).any(|n| instr.op_kind(n) == OpKind::Memory)
        && instr.memory_base() == Register::None
        && instr.memory_index() == Register::None
        && !matches!(instr.memory_segment(), Register::FS | Register::GS)
    {
        instr.memory_displacement64()
    } else {
        return None;
    };
    (text.va <= address && address < text.end())
        .then(|| (address, address.saturating_add(size).min(text.end())))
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

/// True if whatever follows `instr` starts a new block. (`hlt` is an instruction like any
/// other to the decoder, and nothing runs behind it in a program.)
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
    ) || instr.mnemonic() == Mnemonic::Hlt
}

/// True for an instruction that only traps: `ud2` and its kin, a breakpoint, `hlt`, and
/// every software interrupt but the old system call. What handles the trap is told the
/// address at which it happened. It may look that address up, or read what stands there
/// or behind it: a code for the reason, as some runtimes keep one. Such an instruction
/// means what it means only where it stands.
pub(crate) fn is_trap(instr: &Instruction) -> bool {
    match instr.mnemonic() {
        Mnemonic::Ud0
        | Mnemonic::Ud1
        | Mnemonic::Ud2
        | Mnemonic::Int3
        | Mnemonic::Int1
        | Mnemonic::Into
        | Mnemonic::Hlt => true,
        Mnemonic::Int => instr.immediate8() != 0x80,
        _ => false,
    }
}

/// What is known to be entered, for [`EmitInput::entered`].
#[derive(Clone, Copy)]
pub struct Entered<'a> {
    /// The addresses that something is known to enter: the entries of the sweep and what
    /// the caller added to them.
    pub places: &'a BTreeSet<u64>,
    /// Those of them that nothing names: entries only because padding stands in front of
    /// them ([`Sweep::named_by_nothing`]).
    pub by_padding_alone: &'a BTreeSet<u64>,
}

impl Entered<'_> {
    /// True if something names `va`: a jump or a call, a table, a symbol, a pointer. What
    /// merely follows padding is not named: behind a trap the padding may be data.
    fn names(&self, va: u64) -> bool {
        self.places.contains(&va) && !self.by_padding_alone.contains(&va)
    }
}

/// True if instruction `at` of `insns` only traps and what stands behind it may go with
/// it. That is so behind every such instruction but an `int3` that nothing gets to: one
/// that the instruction in front does not run on into and that nothing names. The space
/// between two functions is filled with those (by the Microsoft compiler, by the linker
/// of LLVM and by that of Go), and what follows them is the next function, whether
/// anything names that function or not. (An instruction that runs on is taken to run:
/// whether anything gets to it in turn is not asked.)
fn has_something_behind(insns: &[Instruction], at: usize, entered: Entered<'_>) -> bool {
    let trap = &insns[at];
    is_trap(trap)
        && (trap.mnemonic() != Mnemonic::Int3
            || entered.names(trap.ip())
            || insns[..at].last().is_some_and(runs_on))
}

/// The instructions of `insns` that only trap ([`is_trap`]), one right behind the other
/// as one run, each run with where the straight line of code begins that runs on into
/// it. A patch for a hook is put where its user says, and may take in what a patch for
/// coverage never does: the padding behind a function that is shorter than the patch.
/// What is carried off with it there never runs. An instruction that the first one of
/// the window runs on into does.
pub fn trap_runs(insns: &[Instruction]) -> Vec<TrapRun> {
    let mut runs: Vec<TrapRun> = Vec::new();
    // Where the instructions begin that run on, each into the next, up to the one that
    // is looked at.
    let mut line = 0;
    let mut before: Option<&Instruction> = None;
    for instr in insns {
        if !before.is_some_and(|before| before.next_ip() == instr.ip() && runs_on(before)) {
            line = instr.ip();
        }
        if is_trap(instr) {
            match runs.last_mut() {
                Some(run) if run.end == instr.ip() => run.end = instr.next_ip(),
                _ => runs.push(TrapRun {
                    start: instr.ip(),
                    end: instr.next_ip(),
                    run_into_from: line,
                }),
            }
        }
        before = Some(instr);
    }
    runs
}

/// Say how many blocks get no patch because they stand behind an instruction that only
/// traps, in front of the next place that something is known to enter.
pub(crate) fn report_behind_traps(blocks: usize) {
    if blocks > 0 {
        tracing::info!(
            "{blocks} block(s) behind an instruction that only traps (`ud2`, `int3`, `hlt`), \
             up to the next place that something is known to enter, are left as they are: \
             what stands there may be data that goes with the trap"
        );
    }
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
    // The first instructions behind padding. (They become entries at the end: none of
    // them lies ahead of where the decoder is, which is all it asks the entries for.)
    let mut padded: BTreeSet<u64> = BTreeSet::new();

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
            padded.insert(instr.ip());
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

    let by_padding_alone: BTreeSet<u64> = padded.difference(&entries).copied().collect();
    entries.extend(padded);
    Sweep {
        instructions,
        entries,
        boundaries,
        gaps,
        by_padding_alone,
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
        pointers_taken(instr, |a| text.contains(a), absolute_addresses, &mut out);
    }
    out
}

/// The addresses that `instr` takes, of those that lie `within` what is asked about (see
/// [`code_pointer_targets`]).
fn pointers_taken(
    instr: &Instruction,
    within: impl Fn(u64) -> bool,
    absolute_addresses: bool,
    out: &mut BTreeSet<u64>,
) {
    if instr.mnemonic() == Mnemonic::Lea && instr.is_ip_rel_memory_operand() {
        let a = instr.ip_rel_memory_address();
        if within(a) {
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
                if within(v) {
                    out.insert(v);
                }
            }
            OpKind::Memory
                if instr.memory_base() == Register::None
                    && instr.memory_index() == Register::None =>
            {
                let v = instr.memory_displacement64();
                if within(v) {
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

/// What the code of another section of the file does with the text: see
/// [`targets_from_other_code`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FromOtherCode {
    /// Where it goes: what it branches to and what it calls.
    pub enters: BTreeSet<u64>,
    /// Where it may go: an address that it takes the way the address of a function is
    /// taken ([`address_taken`]) and does not read memory through right away, and what a
    /// table names that may be one of its jump tables. Such an address is that of a
    /// function in most cases, and can be that of a table in the text, or a number.
    pub may_enter: BTreeSet<u64>,
    /// What it takes the address of with `lea`, whatever it does with the address then:
    /// a place that the code means, a function or a table.
    pub taken_by_lea: BTreeSet<u64>,
    /// Every address of the text that it names, those above among them. No patch lies
    /// across one.
    pub names: BTreeSet<u64>,
    /// The bytes of the text that it reads as data, as `[start, end)` in no order: a
    /// constant that lies in the code is a constant whoever reads it (see
    /// [`read_as_data`]).
    pub reads: Vec<(u64, u64)>,
    /// Its direct jumps that leave the range they stand in, for the text or for code in
    /// another section: where the jump stands and where it goes. (A range runs from one
    /// function start to the next.) They say which ranges of the file are parts of one
    /// function ([`tainted_ranges`]).
    pub jumps: Vec<(u64, u64)>,
    /// What it calls, in the text and in the code of other sections, where the call
    /// stands in code that is certain.
    pub calls: BTreeSet<u64>,
    /// The addresses of code that it takes, in the text and in other sections, as
    /// [`code_pointer_targets`] are those that the code of the text takes.
    pub takes: BTreeSet<u64>,
    /// Its indirect jumps through a table, by where they stand. Their targets are not
    /// known: the tables that are read for them are every table that is named in front
    /// of the jump, which is enough to keep clear of what they name and does not say
    /// that the jump goes nowhere else.
    pub unresolved: Vec<u64>,
}

impl FromOtherCode {
    /// Takes in what one more section does.
    pub fn add(&mut self, other: FromOtherCode) {
        self.enters.extend(other.enters);
        self.may_enter.extend(other.may_enter);
        self.taken_by_lea.extend(other.taken_by_lea);
        self.names.extend(other.names);
        self.reads.extend(other.reads);
        self.jumps.extend(other.jumps);
        self.calls.extend(other.calls);
        self.takes.extend(other.takes);
        self.unresolved.extend(other.unresolved);
    }
}

/// What code in another section of the file does with the text: where it goes (what it
/// branches to and calls), where it may go (what it takes the address of, what it may
/// jump to through a table), every address of the text that it names at all, and what of
/// the text it reads as data.
///
/// A file can keep code outside the section the rewrite works on: BOLT and
/// `-z keep-text-section-prefix` put the cold parts of functions into sections of their
/// own, and a program can name a section itself. That code is not instrumented, but it
/// jumps back into the middle of the functions it was split from, and a patch must not
/// cut through such a place any more than through a branch target of the text itself.
///
/// The kinds are told apart because only the first is code for certain. An address that
/// is taken is as often that of a table as that of a function, in this code as in the
/// text's own ([`reached_from`]); and the tables that are read here are every table that
/// the instructions in front of a jump name ([`table_candidates`]), the one the jump goes
/// through or not.
///
/// `code` is the other section, mapped at `va`; `seeds` are addresses in it that are known
/// to start code (functions, landing pads), where decoding resumes after bytes that are
/// no instruction. `function_starts` are the starts of the functions of the file: a jump
/// that stays between two of them says nothing about the parts of functions, and is not
/// kept. `certain` says where code stands for certain in the section (what the file names
/// as a function): the section is decoded from end to end, and a call that is read out of
/// what may be data makes no function of what it names. Nothing of the section is kept
/// but the addresses.
pub fn targets_from_other_code(
    scan: &OtherCodeScan<'_>,
    code: &[u8],
    va: u64,
    seeds: &BTreeSet<u64>,
    function_starts: &BTreeSet<u64>,
    certain: &dyn Fn(u64) -> bool,
) -> FromOtherCode {
    let text = scan.text;
    let other_code = Ranges::new(scan.other_code.to_vec());
    let end = va.saturating_add(code.len() as u64);
    let mut found = FromOtherCode::default();
    // The range that the instruction at hand stands in: from one function start to the
    // next, within the section.
    let mut range = va..va;
    // The instructions before the current one, for the search for a jump table.
    let mut lookback: Vec<Instruction> = Vec::with_capacity(2 * JUMP_LOOKBACK);
    // The addresses that were put into a register and of which it is not known yet what
    // is done with them: the address, the register, and how many more instructions are
    // looked at (as [`addresses_memory_next`] does for the text).
    let mut held: Vec<(u64, Register, usize)> = Vec::new();
    let mut decoder = Decoder::with_ip(scan.bitness, code, va, DecoderOptions::NONE);
    while decoder.can_decode() {
        let here = va + decoder.position() as u64;
        let instr = decoder.decode();
        if instr.is_invalid() {
            // On to the next address known to be code; never guess byte by byte.
            lookback.clear();
            found
                .may_enter
                .extend(held.drain(..).map(|(address, ..)| address));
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
        if !range.contains(&here) {
            let start = function_starts.range(..=here).next_back();
            let next = function_starts.range(here + 1..).next();
            range =
                start.map_or(va, |&start| start.max(va))..next.map_or(end, |&next| next.min(end));
        }
        let target = instr.near_branch_target();
        if branches && text.contains(target) {
            found.enters.insert(target);
        }
        // Where it goes from one range of the code of the file to another.
        if branches && (text.contains(target) || other_code.contains(target)) {
            if instr.flow_control() == FlowControl::Call {
                if certain(instr.ip()) {
                    found.calls.insert(target);
                }
            } else if !range.contains(&target) {
                found.jumps.push((instr.ip(), target));
            }
        }
        // What this instruction does with the addresses that the ones before it took: one
        // that memory is read through is that of a table.
        held.retain_mut(|(address, register, left)| {
            let done_with_it = use_of_an_address(&instr, *register);
            *left -= 1;
            if done_with_it.is_none() && *left > 0 {
                return true;
            }
            if done_with_it != Some(true) {
                found.may_enter.insert(*address);
            }
            false
        });
        pointers_taken(
            &instr,
            |address| text.contains(address) || other_code.contains(address),
            scan.absolute_addresses,
            &mut found.takes,
        );
        found.reads.extend(read_of_the_text(&instr, text));
        if let Some(taken) = address_taken(&instr, text, scan.absolute_addresses) {
            if instr.mnemonic() == Mnemonic::Lea {
                found.taken_by_lea.insert(taken.address);
            }
            match taken.into {
                Some(register) => held.push((taken.address, register, USE_AHEAD)),
                None => {
                    found.may_enter.insert(taken.address);
                }
            }
        }
        let recent = &lookback[lookback.len().saturating_sub(JUMP_LOOKBACK)..];
        if let Some(candidates) = table_candidates(&instr, recent, text) {
            found.unresolved.push(instr.ip());
            for table in candidates {
                let read = read_table(
                    table,
                    text,
                    scan.image,
                    Some(scan.text_sweep),
                    &other_code,
                    None,
                );
                found.may_enter.extend(read.targets);
            }
        }

        if lookback.len() == 2 * JUMP_LOOKBACK {
            lookback.drain(..JUMP_LOOKBACK);
        }
        lookback.push(instr);
    }
    found
        .may_enter
        .extend(held.into_iter().map(|(address, ..)| address));
    let of_the_text = found.takes.iter().filter(|&&taken| text.contains(taken));
    found.names.extend(of_the_text.copied());
    found.names.extend(found.enters.iter().copied());
    found.names.extend(found.may_enter.iter().copied());
    found
}

/// Jump table targets found, and the indirect jumps whose targets are still unknown.
#[derive(Default)]
pub struct JumpTables {
    pub targets: BTreeSet<u64>,
    /// Addresses of indirect `jmp` instructions for which no table was found.
    pub unresolved: Vec<u64>,
    /// Addresses of the indirect `jmp` instructions whose table holds offsets from the
    /// address that the image names ([`ImageView::base_of_offsets`]).
    pub based: Vec<u64>,
    /// The tables that lie in the text itself, as `[start, end)` of the entries that were
    /// read. The sweep took those bytes for instructions; they must never be patched.
    pub in_text: Vec<(u64, u64)>,
    /// What the tables that were read say of where the jumps go: where a jump stands, and
    /// a place that its table names, in the text or in the code of another section. A
    /// switch does not leave its function, so the two are places in one function, in
    /// whatever ranges they lie ([`tainted_ranges`]).
    pub cases: Vec<(u64, u64)>,
}

/// How a candidate jump table is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Table {
    /// Signed offsets of `size` bytes each (4 or 8) relative to the table's own address
    /// (position independent).
    Relative(u64, usize),
    /// Absolute addresses of `size` bytes each (4 or 8).
    Absolute(u64, usize),
    /// Offsets of four bytes each, without a sign, from the address `from`, in a table
    /// at `table` ([`ImageView::base_of_offsets`]).
    Based { from: u64, table: u64 },
}

impl Table {
    /// Where the table starts and how large one entry is.
    fn layout(self) -> (u64, u64) {
        match self {
            Table::Relative(base, size) | Table::Absolute(base, size) => (base, size as u64),
            Table::Based { table, .. } => (table, 4),
        }
    }
}

/// Find jump tables behind indirect `jmp` instructions and read their targets.
///
/// The table of a jump is the one that the address it jumps to was made from. An indexed
/// `jmp [mem]` names its table in its operand, or reads it through a register; `jmp reg`
/// goes to an entry of a table (tables of addresses), or to the sum of an entry and the
/// table's own address (tables of offsets, in position-independent code), or to the sum
/// of an entry and the address that all such tables of the image count from
/// ([`ImageView::base_of_offsets`]). The
/// instructions are followed back from the jump to the one that read the entry, and from
/// the register it read through to the `lea` that took the table's address ([`Flow`]).
/// No other `lea` counts, however near: when every one of them did, a string that
/// happened to hold the offset of an instruction made a jump count as resolved of which
/// no target was known. The table is read as long as its entries are valid instruction
/// starts in the text.
/// A jump through a plain pointer (`jmp [rip+x]`, `jmp [reg+disp]`) is a tail call, not a
/// switch, and is ignored.
///
/// `entered` is where the text is entered other than by a jump or a call of its own that
/// names the place: where the file says so (the seeds of the sweep), what the code
/// itself takes the address of ([`code_pointer_targets`]), and what code in another
/// section branches to, calls or names. `other_code` is where the file has code besides
/// the text, as `[start, end)`. A function that was split (by BOLT, say) has the entries
/// for its cold parts there, in between those for the text: such an entry does not end
/// the table.
pub fn resolve_jump_tables(
    sweep: &Sweep,
    entered: &BTreeSet<u64>,
    text: &TextRegion,
    image: &dyn ImageView,
    other_code: &[(u64, u64)],
) -> JumpTables {
    let other_code = &Ranges::new(other_code.to_vec());
    let flow = Flow::new(sweep, text, entered, image.base_of_offsets());
    let mut out = JumpTables::default();
    let mut jumps: Vec<(usize, Known)> = (0..sweep.instructions.len())
        .filter(|&idx| through_a_table(&sweep.instructions[idx]))
        .map(|idx| (idx, Known::Nothing))
        .collect();
    // Every jump is looked at until a round finds nothing new: a table that was read is
    // a way into its cases, and what stands in a case may be a jump through the same
    // table whose register was set in front of the first one.
    let mut first = Some((image, other_code));
    loop {
        let mut news = false;
        flow.note_tables(first.take());
        for (idx, known) in &mut jumps {
            let before = matches!(known, Known::Tables(_));
            let found = flow.look(*idx, known, image, other_code, &mut out).goes_to;
            news |= before != matches!(known, Known::Tables(_));
            out.targets.extend(found.into_iter().flatten());
        }
        if !news {
            break;
        }
    }
    for (idx, known) in &jumps {
        let jump = sweep.instructions[*idx].ip();
        match known {
            Known::Tables(tables) => {
                if tables
                    .iter()
                    .any(|table| matches!(table, Table::Based { .. }))
                {
                    out.based.push(jump);
                }
            }
            _ => out.unresolved.push(jump),
        }
    }
    out.in_text.sort_unstable();
    out.in_text.dedup();
    out.cases.sort_unstable();
    out.cases.dedup();
    out
}

/// True if `jmp` is a jump through a table, or may be one: an indirect `jmp` that does
/// not go through a plain pointer (`jmp [rip+x]`, `jmp [reg+disp]`: a tail call).
///
/// A pointer in the frame of the function is not a plain one (`jmp [rsp+disp]`,
/// `jmp [rbp+disp]`). clang looks the target of a `switch` up once when the value it
/// switches on does not change in a loop, keeps the target in the frame, and jumps through
/// that slot inside the loop: the jump goes to the cases of a table that nothing near it
/// names. Its targets count as unknown.
fn through_a_table(jmp: &Instruction) -> bool {
    jmp.mnemonic() == Mnemonic::Jmp
        && jmp.flow_control() == FlowControl::IndirectBranch
        && match jmp.op0_kind() {
            OpKind::Memory => {
                !matches!(jmp.memory_base(), Register::RIP | Register::EIP)
                    && (jmp.memory_index() != Register::None || in_the_frame(jmp))
            }
            OpKind::Register => true,
            _ => false,
        }
}

/// True if the pointer that `jmp` goes through lies in the frame of its function.
fn in_the_frame(jmp: &Instruction) -> bool {
    matches!(
        jmp.memory_base(),
        Register::RSP | Register::RBP | Register::ESP | Register::EBP
    )
}

/// What the tables behind one indirect jump hold.
struct TableJump {
    /// The targets that were read. None: the targets of the jump are unknown.
    targets: Vec<u64>,
    /// The entries that were read for code in another section of the file.
    elsewhere: Vec<u64>,
    /// The tables that lie in the text, as in [`JumpTables::in_text`].
    in_text: Vec<(u64, u64)>,
}

/// The tables `candidates` of the jump `jmp`, read. `starts` is where tables are known to
/// begin: a table has ended where the next one begins. (Nothing in a table of offsets
/// says how long it is. The tables of a function lie one behind the other, and the
/// offsets of the next, read from the wrong table, name places in the code often enough.)
fn read_tables(
    candidates: BTreeSet<Table>,
    jmp: &Instruction,
    sweep: &Sweep,
    text: &TextRegion,
    image: &dyn ImageView,
    other_code: &Ranges,
    starts: &BTreeSet<u64>,
) -> TableJump {
    let mut found = TableJump {
        targets: Vec::new(),
        elsewhere: Vec::new(),
        in_text: Vec::new(),
    };
    let stated = stated_table(jmp);
    for table in candidates {
        let end = starts
            .range(table.layout().0.saturating_add(1)..)
            .next()
            .copied();
        let TableRead {
            targets: entries,
            elsewhere,
            entries: mut read,
        } = read_table(table, text, image, Some(sweep), other_code, end);
        found.elsewhere.extend(elsewhere);
        if Some(table) == stated {
            // The jump itself says where its table is, so the words there are data,
            // whatever the sweep made of them and of what follows: it took the table for
            // instructions, and where the code behind a table begins is where the last of
            // those happened to end. A word that names a place in the code is part of
            // the table then, an instruction start by the sweep or not. The first word is
            // read by the jump whatever it holds.
            read = read
                .max(read_table(table, text, image, None, other_code, None).entries)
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
    found
}

/// The code around an indirect jump, for the walk back from the jump to the instruction
/// that names its table.
///
/// The walk asks one question at a time: which instruction gave this register the value
/// it has when that instruction runs ([`Flow::set_by`])? It goes back along every way
/// that the sweep shows into the place, and has an answer only if they all come from the
/// same instruction.
struct Flow<'a> {
    sweep: &'a Sweep,
    text: &'a TextRegion,
    /// Where the text is entered other than by a jump or a call of its own that names
    /// the place: functions, landing pads, addresses that the data of the file holds,
    /// addresses that the code takes. What a register holds on arriving there is not
    /// known.
    entered: &'a BTreeSet<u64>,
    /// The address that the tables of offsets of the image count from, if its format has
    /// one for them all ([`ImageView::base_of_offsets`]).
    offsets_from: Option<u64>,
    /// The jumps and calls of the sweep by where they go, as `(target, index of the
    /// instruction)` in order. Made when it is first asked for: most jumps have their
    /// table named in the instructions right before them, with no way in between.
    sources: OnceCell<Vec<(u64, usize)>>,
    /// The jumps whose table was read, by where they go: `(target, index of the jump)`.
    through_tables: RefCell<BTreeSet<(u64, usize)>>,
    /// For such a jump, the register that holds the address of its table when it jumps,
    /// and the `lea` that put it there: what the code it jumps to starts with.
    bases: RefCell<HashMap<usize, (Register, usize)>>,
    /// The register through which the table of the jump last asked about was read.
    read_through: Cell<Option<Register>>,
    /// Where the tables of the jumps begin, as far as they are known.
    starts: RefCell<BTreeSet<u64>>,
    /// What [`Flow::note_tables`] found for a jump, until it is looked at.
    noted: RefCell<HashMap<usize, Tables>>,
    /// The instructions that the walk back from the jump which is asked about has looked
    /// at so far, as indices into the sweep. Empty for a walk that was given up.
    looked_at: RefCell<Vec<usize>>,
    info: RefCell<InstructionInfoFactory>,
}

/// The tables of a jump, the register through which they were read, if through one, and
/// the instructions that the walk back from the jump looked at.
type Tables = (BTreeSet<Table>, Option<Register>, Vec<usize>);

/// What a look at a jump found ([`Flow::look`]).
#[derive(Default)]
struct Look {
    /// Where the jump goes, if that is new.
    goes_to: Option<Vec<u64>>,
    /// The instructions that the walk back from the jump looked at, as indices into the
    /// sweep, each once. A way into one of them that becomes known later (a table that is
    /// read names it) is all that can change what the walk finds: the jumps and the
    /// entries of the file stay what they are. Empty for a walk that was given up for
    /// its length, which more ways make no shorter.
    looked_at: Vec<usize>,
}

/// What is known of one jump through a table, from one look at it to the next
/// ([`Flow::look`]). A table that is read is a way into the code it names, and with more
/// ways known a jump that had no table may have one, and one that had a table may be
/// found to have two.
#[derive(Debug, PartialEq, Eq)]
enum Known {
    /// No table was found for it.
    Nothing,
    /// The tables it goes through.
    Tables(BTreeSet<Table>),
    /// It had a table, and with more ways into it known it has another or none: nothing
    /// is known of it, for good. What its table named stays known as places in the code.
    Unsteady,
}

/// What a register holds when an instruction is about to run, as far as the instructions
/// before it say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Held {
    /// The address that a `lea` took relative to the instruction pointer, outside the
    /// text.
    Address(u64),
    /// An entry of the table at `table`: `size` bytes that were read with an index, and
    /// extended with their sign to the width of an address if `signed`.
    Entry {
        table: u64,
        size: usize,
        signed: bool,
    },
    /// Bytes read at a fixed place, `at`: one entry of a table, if anything of one.
    Fixed { at: u64, size: usize, signed: bool },
    /// The address `base` and an entry of a table, added.
    Sum {
        base: u64,
        table: u64,
        size: usize,
        signed: bool,
    },
}

/// An address and an entry of a table, added in either order.
fn sum(one: Option<Held>, other: Option<Held>) -> Option<Held> {
    match (one?, other?) {
        (
            Held::Address(base),
            Held::Entry {
                table,
                size,
                signed,
            },
        )
        | (
            Held::Entry {
                table,
                size,
                signed,
            },
            Held::Address(base),
        ) => Some(Held::Sum {
            base,
            table,
            size,
            signed,
        }),
        // An entry that is read without an index is the first one of the table whose
        // address it is added to. A word that is read anywhere else is none: nothing says
        // that the program leaves it as the file has it.
        (Held::Address(base), Held::Fixed { at, size, signed })
        | (Held::Fixed { at, size, signed }, Held::Address(base))
            if at == base =>
        {
            Some(Held::Sum {
                base,
                table: at,
                size,
                signed,
            })
        }
        _ => None,
    }
}

/// True if what `instr` hands control to comes back with other values in the registers
/// that a caller may not rely on: a call, a system call.
fn calls(instr: &Instruction) -> bool {
    matches!(
        instr.flow_control(),
        FlowControl::Call | FlowControl::IndirectCall | FlowControl::Interrupt
    )
}

/// True if `register` (a full register) is one that a function hands back as it got it,
/// by every calling convention there is for x86: the System V one keeps `rdi` and `rsi`
/// for arguments, which the others preserve.
fn kept_over_a_call(register: Register) -> bool {
    matches!(
        register,
        Register::RBX
            | Register::RBP
            | Register::R12
            | Register::R13
            | Register::R14
            | Register::R15
    )
}

impl<'a> Flow<'a> {
    fn new(
        sweep: &'a Sweep,
        text: &'a TextRegion,
        entered: &'a BTreeSet<u64>,
        offsets_from: Option<u64>,
    ) -> Self {
        Flow {
            sweep,
            text,
            entered,
            offsets_from,
            sources: OnceCell::new(),
            through_tables: RefCell::new(BTreeSet::new()),
            bases: RefCell::new(HashMap::new()),
            read_through: Cell::new(None),
            starts: RefCell::new(BTreeSet::new()),
            noted: RefCell::new(HashMap::new()),
            looked_at: RefCell::new(Vec::new()),
            info: RefCell::new(InstructionInfoFactory::new()),
        }
    }

    /// The tables that instruction `idx` jumps through: one, or none where nothing names
    /// one. `None` if it is no jump through a table: not an indirect `jmp`, or one
    /// through a plain pointer.
    fn tables_of(&self, idx: usize) -> Option<BTreeSet<Table>> {
        let jmp = &self.sweep.instructions[idx];
        if !through_a_table(jmp) {
            return None;
        }
        let mut steps = 0;
        self.read_through.set(None);
        self.looked_at.borrow_mut().clear();
        let table = match jmp.op0_kind() {
            OpKind::Memory => {
                let base = jmp.memory_base();
                let scale = jmp.memory_index_scale() as usize;
                let named = match base {
                    Register::None => Some(0),
                    _ => self.address_through(base, idx, &mut steps, WALK_DEPTH),
                };
                named.map(|at| Table::Absolute(at.wrapping_add(jmp.memory_displacement64()), scale))
            }
            OpKind::Register => {
                // An entry of four bytes is an offset in 64-bit code only if it was
                // extended with its sign: the tables of offsets lie behind the code.
                let whole = match jmp.code_size() {
                    CodeSize::Code64 => 8,
                    _ => 4,
                };
                match self.held(jmp.op0_register(), idx, &mut steps, WALK_DEPTH) {
                    Some(Held::Entry { table, size, .. }) => Some(Table::Absolute(table, size)),
                    Some(Held::Sum {
                        base,
                        table,
                        size,
                        signed,
                    }) if base == table && (signed || size == whole) => {
                        Some(Table::Relative(table, size))
                    }
                    // An offset from where the image is loaded is four bytes that are
                    // read with or without their sign: an image is smaller than what
                    // the sign makes a difference for. A table of them in the text is
                    // left to the format: the sweep took its words for instructions,
                    // and an entry that looks like none would end it too early.
                    Some(Held::Sum {
                        base,
                        table,
                        size: 4,
                        ..
                    }) if self.offsets_from == Some(base) && !self.text.contains(table) => {
                        Some(Table::Based { from: base, table })
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        Some(table.into_iter().collect())
    }

    /// The address that `register` holds when instruction `at` is about to run, if a
    /// `lea` named it.
    fn address_in(
        &self,
        register: Register,
        at: usize,
        steps: &mut usize,
        depth: usize,
    ) -> Option<u64> {
        match self.held(register, at, steps, depth)? {
            Held::Address(address) => Some(address),
            _ => None,
        }
    }

    /// What `register` holds when instruction `at` is about to run: what the instruction
    /// that set it made.
    fn held(&self, register: Register, at: usize, steps: &mut usize, depth: usize) -> Option<Held> {
        let depth = depth.checked_sub(1)?;
        if !register.is_gpr() {
            return None;
        }
        // Whichever instruction set it, it made the same of the same.
        let set = self.set_by(register, at, steps);
        let mut made = set.iter().map(|&by| self.made_by(by, steps, depth));
        let first = made.next()??;
        made.all(|other| other == Some(first)).then_some(first)
    }

    /// What instruction `set` of the sweep puts into the register it sets, of what the
    /// registers it uses hold in their turn.
    fn made_by(&self, set: usize, steps: &mut usize, depth: usize) -> Option<Held> {
        let instr = &self.sweep.instructions[set];
        // Of the width of an address: what is narrower holds none.
        let wide = |register: Register| match instr.code_size() {
            CodeSize::Code64 => register.is_gpr64(),
            _ => register.is_gpr32(),
        };
        // Four bytes of an entry, moved on with or without their sign.
        let entry = |held: Option<Held>, signed: bool| match held? {
            Held::Entry { table, size: 4, .. } => Some(Held::Entry {
                table,
                size: 4,
                signed,
            }),
            _ => None,
        };
        if instr.mnemonic() == Mnemonic::Cdqe {
            return entry(self.held(Register::RAX, set, steps, depth), true);
        }
        if instr.op_count() != 2 || instr.op0_kind() != OpKind::Register {
            return None;
        }
        let into = instr.op0_register();
        match (instr.mnemonic(), instr.op1_kind()) {
            (Mnemonic::Lea, OpKind::Memory) if wide(into) => {
                let (base, index) = (instr.memory_base(), instr.memory_index());
                if instr.is_ip_rel_memory_operand() {
                    self.table_named(instr, into.full_register())
                        .map(Held::Address)
                } else if base != Register::None
                    && index != Register::None
                    && instr.memory_index_scale() == 1
                    && instr.memory_displacement64() == 0
                {
                    sum(
                        self.held(base, set, steps, depth),
                        self.held(index, set, steps, depth),
                    )
                } else {
                    None
                }
            }
            (Mnemonic::Mov, OpKind::Register) if wide(into) => {
                self.held(instr.op1_register(), set, steps, depth)
            }
            // Half an address is none, but an entry of four bytes is whole.
            (Mnemonic::Mov, OpKind::Register) if into.is_gpr32() => {
                entry(self.held(instr.op1_register(), set, steps, depth), false)
            }
            (Mnemonic::Movsxd, OpKind::Register) => {
                entry(self.held(instr.op1_register(), set, steps, depth), true)
            }
            (Mnemonic::Mov | Mnemonic::Movsxd, OpKind::Memory) => {
                self.entry_read(instr, set, steps, depth)
            }
            (Mnemonic::Add, OpKind::Register) if wide(into) => sum(
                self.held(into, set, steps, depth),
                self.held(instr.op1_register(), set, steps, depth),
            ),
            (Mnemonic::Add, OpKind::Memory) if wide(into) => sum(
                self.held(into, set, steps, depth),
                self.entry_read(instr, set, steps, depth),
            ),
            _ => None,
        }
    }

    /// What the memory operand of `instr` (instruction `at`) reads, if that is an entry
    /// of a table: as many bytes as the index counts in, of a table that the displacement
    /// names alone or that the entry is read through a register of.
    fn entry_read(
        &self,
        instr: &Instruction,
        at: usize,
        steps: &mut usize,
        depth: usize,
    ) -> Option<Held> {
        let size = instr.memory_size().size();
        let (base, index) = (instr.memory_base(), instr.memory_index());
        let scale = instr.memory_index_scale() as usize;
        let signed = instr.mnemonic() == Mnemonic::Movsxd;
        if matches!(instr.segment_prefix(), Register::FS | Register::GS) {
            return None;
        }
        if instr.is_ip_rel_memory_operand() {
            let at = instr.ip_rel_memory_address();
            return Some(Held::Fixed { at, size, signed });
        }
        if index == Register::None {
            return None;
        }
        let named = if base == Register::None {
            (scale == size).then_some(0)
        } else if scale == size {
            self.address_through(base, at, steps, depth)
        } else if scale == 1 {
            // Code that is not optimised scales the index beforehand, and has the two
            // registers in either order.
            match (
                self.address_in(base, at, steps, depth),
                self.address_in(index, at, steps, depth),
            ) {
                (Some(address), None) => {
                    self.read_through.set(Some(base));
                    Some(address)
                }
                (None, Some(address)) => {
                    self.read_through.set(Some(index));
                    Some(address)
                }
                _ => None,
            }
        } else {
            None
        }?;
        Some(Held::Entry {
            table: named.wrapping_add(instr.memory_displacement64()),
            size,
            signed,
        })
    }

    /// [`Flow::address_in`] for the register that a table is read through, which is
    /// taken note of.
    fn address_through(
        &self,
        register: Register,
        at: usize,
        steps: &mut usize,
        depth: usize,
    ) -> Option<u64> {
        let address = self.address_in(register, at, steps, depth)?;
        self.read_through.set(Some(register));
        Some(address)
    }

    /// The instructions that gave `register` the value it has when instruction `at` is
    /// about to run, as indices into the sweep: one for every way into `at` that is
    /// known, and mostly the same one for all of them. None if the value is not known
    /// along one of the ways, or if there are more than a few.
    ///
    /// The ways into an instruction are the instruction before it, if that one runs on,
    /// the jumps that go to it, and the jumps through a table that is already read and
    /// names it ([`Flow::goes_through`]). A place that the file says is entered from
    /// elsewhere (a function, a landing pad, an address that its data holds), one whose
    /// address the code takes, one that is called, and an `endbr` are come to with
    /// values that are not known, and so is the instruction after a call for the
    /// registers a callee may change. A way that ends with nothing before it and no
    /// jump to it is not followed: such a place is come to through a table (the cases of
    /// the very jump that is asked about are), and what goes through a table inside a
    /// function has the registers of that function.
    ///
    /// Two `lea` of the same address are one definition: a compiler takes the address
    /// again where the register was used for something else in between.
    ///
    /// **Behind a call.** Every call is taken to come back, and some do not: the one that
    /// reports an error and ends the program looks like any other. The code behind such
    /// a call belongs to something else, and the way back through it leads to what never
    /// gets to the jump: to a value the register had for another purpose, to the start of
    /// the function. So what a way finds at a call or behind one counts for less than
    /// what is found without passing a call. If the address of a table reaches the place
    /// (a `lea`, found either way), then another instruction that sets the register, a
    /// place where its value is not known, and a call that may change it are disregarded
    /// where the way to them passes a call. A `lea` of another address never is. The
    /// reason is what such a register is: the table of a switch is a constant of the
    /// program, and a register that holds its address is given another value only where
    /// the code is done with the table.
    fn set_by(&self, register: Register, at: usize, steps: &mut usize) -> Vec<usize> {
        /// How many instructions may set a register on the ways to one place.
        const A_FEW: usize = 4;
        let insns = &self.sweep.instructions;
        let register = register.full_register();
        let names = |index: usize| self.table_named(&insns[index], register);
        let same = |one: usize, other: usize| {
            one == other || (names(one).is_some() && names(one) == names(other))
        };
        // What sets the register on the ways that pass no call, what does on the ways that
        // pass one, and whether one of those came to where the value is not known.
        let mut plain: Vec<usize> = Vec::new();
        let mut behind_a_call: Vec<usize> = Vec::new();
        let mut lost_behind_a_call = false;
        // The instructions looked at, and whether on a way that passes no call: such a
        // way says more, and is gone again where the other kind was first.
        let mut seen: HashMap<usize, bool> = HashMap::new();
        let mut work = vec![(at, false)];
        while let Some((mut here, mut called)) = work.pop() {
            loop {
                if seen.get(&here).is_some_and(|&plainly| plainly || called) {
                    break;
                }
                seen.insert(here, !called);
                *steps += 1;
                if *steps > WALK_LIMIT {
                    self.looked_at.borrow_mut().clear();
                    return Vec::new();
                }
                self.looked_at.borrow_mut().push(here);
                let instr = &insns[here];
                // Come to with a value that is not known: the end of the walk, or of a
                // way that counts for less.
                let mut not_known = self.entered.contains(&instr.ip())
                    || matches!(instr.mnemonic(), Mnemonic::Endbr64 | Mnemonic::Endbr32);
                // (Only an entry of the sweep has a jump to it.)
                if !not_known && self.sweep.entries.contains(&instr.ip()) {
                    for &(_, source) in self.sources_of(instr.ip()) {
                        let jump = &insns[source];
                        if calls(jump) || self.writes(jump, register) {
                            not_known = true;
                        } else {
                            work.push((source, called));
                        }
                    }
                }
                let before = here.checked_sub(1);
                if not_known || before.is_none() {
                    if !called {
                        return Vec::new();
                    }
                    lost_behind_a_call = true;
                    break;
                }
                for (_, jump) in self.through_tables_to(instr.ip()) {
                    // The jump is known to come with the address of its table in this
                    // register: no need to go back from it once more.
                    let base = self.bases.borrow().get(&jump).copied();
                    match base {
                        Some((held, by)) if held == register => {
                            let found = if called {
                                &mut behind_a_call
                            } else {
                                &mut plain
                            };
                            if !found.iter().any(|&other| same(other, by)) {
                                found.push(by);
                            }
                        }
                        _ => work.push((jump, called)),
                    }
                }
                let Some(before) = before else {
                    break;
                };
                let prev = &insns[before];
                if prev.next_ip() != instr.ip() || !runs_on(prev) {
                    break;
                }
                if self.writes(prev, register) {
                    let found = if called {
                        &mut behind_a_call
                    } else {
                        &mut plain
                    };
                    if !found.iter().any(|&other| same(other, before)) {
                        found.push(before);
                    }
                    break;
                }
                if calls(prev) {
                    if !kept_over_a_call(register) {
                        lost_behind_a_call = true;
                        break;
                    }
                    called = true;
                }
                here = before;
            }
        }
        // A `lea` among what was found: the address of a table reaches the place. Then
        // every `lea` names that address, and what else there is lies behind a call.
        let table = plain
            .iter()
            .chain(&behind_a_call)
            .copied()
            .find(|&index| names(index).is_some());
        if let Some(table) = table {
            let one = plain.iter().all(|&other| same(other, table))
                && behind_a_call
                    .iter()
                    .all(|&other| names(other).is_none() || same(other, table));
            return if one { vec![table] } else { Vec::new() };
        }
        // No table: the instructions themselves, whichever way they were come to.
        for other in behind_a_call {
            if !plain.contains(&other) {
                plain.push(other);
            }
        }
        if lost_behind_a_call || plain.len() > A_FEW {
            plain.clear();
        }
        plain
    }

    /// The address that `instr` puts into `register` (a full register) as that of a
    /// table may be put there: `lea register, [rip + address]`, outside the text.
    fn table_named(&self, instr: &Instruction, register: Register) -> Option<u64> {
        let whole = match instr.code_size() {
            CodeSize::Code64 => instr.op0_register().is_gpr64(),
            _ => instr.op0_register().is_gpr32(),
        };
        (instr.mnemonic() == Mnemonic::Lea
            && instr.op0_kind() == OpKind::Register
            && whole
            && instr.op0_register().full_register() == register
            && instr.is_ip_rel_memory_operand()
            && !self.text.contains(instr.ip_rel_memory_address()))
        .then(|| instr.ip_rel_memory_address())
    }

    /// The jumps that go to `target` through a table that was read, as `(target, index
    /// of the jump)`.
    fn through_tables_to(&self, target: u64) -> Vec<(u64, usize)> {
        let all = self.through_tables.borrow();
        all.range((target, 0)..=(target, usize::MAX))
            .copied()
            .collect()
    }

    /// True if a jump goes to `target` through a table that was read.
    fn comes_through_a_table(&self, target: u64) -> bool {
        let all = self.through_tables.borrow();
        all.range((target, 0)..=(target, usize::MAX))
            .next()
            .is_some()
    }

    /// True if a look at the jump at `idx` would find where it goes now. (For the check
    /// of what [`TableJumps`] takes on trust.)
    fn has_a_table_now(&self, idx: usize, image: &dyn ImageView, other_code: &Ranges) -> bool {
        let Some(candidates) = self.tables_of(idx) else {
            return false;
        };
        // As a look reads them: each table ends where another one begins, its own
        // candidates among them. What the check adds to the starts it takes out again.
        let mut starts = self.starts.borrow_mut();
        let added: Vec<u64> = candidates
            .iter()
            .map(|table| table.layout().0)
            .filter(|&start| starts.insert(start))
            .collect();
        let jmp = &self.sweep.instructions[idx];
        let found = read_tables(
            candidates, jmp, self.sweep, self.text, image, other_code, &starts,
        );
        for start in added {
            starts.remove(&start);
        }
        !found.targets.is_empty()
    }

    /// Take note that the jump at `index` goes to `targets` through its table, which was
    /// read through `register` if through one: ways into those places from now on.
    fn goes_through(&self, index: usize, targets: &[u64], register: Option<Register>) {
        self.through_tables
            .borrow_mut()
            .extend(targets.iter().map(|&target| (target, index)));
        // What the register holds when the jump is taken, if still that address.
        let Some(register) = register.map(|register| register.full_register()) else {
            return;
        };
        if let [by] = self.set_by(register, index, &mut 0)[..]
            && self
                .table_named(&self.sweep.instructions[by], register)
                .is_some()
        {
            self.bases.borrow_mut().insert(index, (register, by));
        }
    }

    /// Find the tables of every jump of the sweep, as far as they can be found now, and
    /// take note of where they begin, before one of them is read. `image` and
    /// `other_code` are given the first time: then whatever may be a table of one of the
    /// jumps and reads as one ([`table_candidates`]) is where a table begins as well,
    /// whether the jump turns out to be made from it or not. The table of a jump that
    /// is not resolved ends the one in front of it all the same.
    fn note_tables(&self, loosely: Option<(&dyn ImageView, &Ranges)>) {
        let insns = &self.sweep.instructions;
        for (idx, jmp) in insns.iter().enumerate() {
            if !through_a_table(jmp) {
                continue;
            }
            if let Some((image, other_code)) = loosely {
                let lookback = &insns[idx.saturating_sub(JUMP_LOOKBACK)..idx];
                for table in table_candidates(jmp, lookback, self.text).unwrap_or_default() {
                    let read =
                        read_table(table, self.text, image, Some(self.sweep), other_code, None);
                    if read.targets.len() >= 2 {
                        self.starts.borrow_mut().insert(table.layout().0);
                    }
                }
            }
            let Some(tables) = self.tables_of(idx) else {
                continue;
            };
            self.starts
                .borrow_mut()
                .extend(tables.iter().map(|table| table.layout().0));
            let register = self.read_through.take();
            let looked_at = self.looked_at.take();
            self.noted
                .borrow_mut()
                .insert(idx, (tables, register, looked_at));
        }
    }

    /// Look at the jump through a table at `idx`, for the first time or again now that
    /// more ways through tables are known. Says where it goes if that is new, and what
    /// the walk back from it looked at ([`Look`]). The tables that lie in the text are
    /// added to `tables`, and so is what the tables name ([`JumpTables::cases`]).
    fn look(
        &self,
        idx: usize,
        known: &mut Known,
        image: &dyn ImageView,
        other_code: &Ranges,
        tables: &mut JumpTables,
    ) -> Look {
        let mut look = Look::default();
        if *known == Known::Unsteady {
            return look;
        }
        let jmp = &self.sweep.instructions[idx];
        let noted = self.noted.borrow_mut().remove(&idx);
        let (candidates, register, mut looked_at) = match noted {
            Some(noted) => noted,
            None => {
                let Some(candidates) = self.tables_of(idx) else {
                    return look;
                };
                let register = self.read_through.take();
                (candidates, register, self.looked_at.take())
            }
        };
        looked_at.sort_unstable();
        looked_at.dedup();
        look.looked_at = looked_at;
        self.starts
            .borrow_mut()
            .extend(candidates.iter().map(|table| table.layout().0));
        let found = read_tables(
            candidates.clone(),
            jmp,
            self.sweep,
            self.text,
            image,
            other_code,
            &self.starts.borrow(),
        );
        match known {
            Known::Tables(before) => {
                if found.targets.is_empty() || *before != candidates {
                    *known = Known::Unsteady;
                    self.bases.borrow_mut().remove(&idx);
                }
            }
            _ => {
                tables.in_text.extend(found.in_text);
                // What the table names is a place in the function of the jump, whether
                // the jump counts as one of known targets or not.
                let named = found.targets.iter().chain(&found.elsewhere);
                tables.cases.extend(named.map(|&case| (jmp.ip(), case)));
                if !found.targets.is_empty() {
                    self.goes_through(idx, &found.targets, register);
                    *known = Known::Tables(candidates);
                    look.goes_to = Some(found.targets);
                }
            }
        }
        look
    }

    /// The instructions of the sweep that jump to `target` or call it.
    fn sources_of(&self, target: u64) -> &[(u64, usize)] {
        let all = self.sources.get_or_init(|| {
            let mut all: Vec<(u64, usize)> = self
                .sweep
                .instructions
                .iter()
                .enumerate()
                .filter_map(|(index, instr)| Some((direct_target(instr)?, index)))
                .collect();
            all.sort_unstable();
            all
        });
        let from = all.partition_point(|&(to, _)| to < target);
        let behind = all.partition_point(|&(to, _)| to <= target);
        &all[from..behind]
    }

    /// True if `instr` gives `register` (a full register) a value, or a part of it one.
    fn writes(&self, instr: &Instruction, register: Register) -> bool {
        self.info
            .borrow_mut()
            .info(instr)
            .used_registers()
            .iter()
            .any(|used| {
                used.register().full_register() == register
                    && matches!(
                        used.access(),
                        OpAccess::Write
                            | OpAccess::CondWrite
                            | OpAccess::ReadWrite
                            | OpAccess::ReadCondWrite
                    )
            })
    }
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

/// The tables `jmp` may go through, judged by the instructions before it: every table
/// that one of them names or reads with an index, whether that is what the jump is made
/// from or not. This is for code that is kept clear of and not rewritten, where too many
/// places to keep clear do no harm; what decides whether the targets of a jump are known
/// is [`Flow::tables_of`]. `None` if `jmp` is no jump through a table: not an indirect
/// `jmp`, or one through a plain pointer.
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
                out.insert(Table::Relative(t, 4));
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

/// What was read of a table ([`read_table`]).
struct TableRead {
    /// The entries that are valid instruction starts in the text.
    targets: Vec<u64>,
    /// The entries for code in another section of the file.
    elsewhere: Vec<u64>,
    /// How many entries were read.
    entries: usize,
}

/// Read a table: the entries that are valid instruction starts in the text, those for
/// code in another section of the file (`other_code`), and how many entries were read.
/// The first entry that is neither ends the table, and so does `end`, where something
/// else is known to begin. Without a `sweep` to say where instructions start, every
/// address in the text counts as one.
fn read_table(
    table: Table,
    text: &TextRegion,
    image: &dyn ImageView,
    sweep: Option<&Sweep>,
    other_code: &Ranges,
    end: Option<u64>,
) -> TableRead {
    let mut read = TableRead {
        targets: Vec::new(),
        elsewhere: Vec::new(),
        entries: 0,
    };
    let (start, size) = table.layout();
    for n in 0..MAX_TABLE_ENTRIES {
        if end.is_some_and(|end| start.saturating_add(size * n as u64) >= end) {
            break;
        }
        let target = match table {
            Table::Relative(base, 4) => {
                let Some(raw) = image.read(base.wrapping_add(4 * n as u64), 4) else {
                    break;
                };
                let off = i32::from_le_bytes(raw.try_into().expect("4 bytes"));
                (base as i64).wrapping_add(off as i64) as u64
            }
            Table::Relative(base, 8) => {
                let Some(raw) = image.read(base.wrapping_add(8 * n as u64), 8) else {
                    break;
                };
                base.wrapping_add(u64::from_le_bytes(raw.try_into().expect("8 bytes")))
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
            Table::Based { from, table } => {
                let Some(raw) = image.read(table.wrapping_add(4 * n as u64), 4) else {
                    break;
                };
                let offset = u32::from_le_bytes(raw.try_into().expect("4 bytes"));
                from.wrapping_add(u64::from(offset))
            }
            Table::Relative(..) | Table::Absolute(..) => break,
        };
        if text.contains(target) && sweep.is_none_or(|sweep| sweep.is_instruction_start(target)) {
            read.targets.push(target);
        } else if other_code.contains(target) {
            read.elsewhere.push(target);
        } else {
            break;
        }
        read.entries = n + 1;
    }
    read
}

/// What is known of the ranges between the function starts of a file's code besides the
/// starts, for [`tainted_ranges`].
pub struct Parts<'a> {
    /// The sweep of the text, for the jumps and calls from one range to another.
    pub sweep: &'a Sweep,
    /// The starts that something refers to which is no jump: the entry point, what the
    /// data of the file points at, what the code takes the address of, what the file
    /// exports. (What is called is found in the sweep and in `from_elsewhere`.) A range
    /// with such a start is a function of its own. `None` where the file does not say:
    /// then only a jump into the interior of a range joins two ranges.
    pub referenced: Option<&'a BTreeSet<u64>>,
    /// Pairs of starts that the names of the file say are parts of one function (`f` and
    /// `f.cold`).
    pub named: &'a [(u64, u64)],
    /// What the jump tables that were read say: where a jump stands and a place that its
    /// table names ([`JumpTables::cases`]). Each counts as a jump from the one to the
    /// other.
    pub cases: &'a [(u64, u64)],
    /// Where code stands for certain: what the file names as a function, or, in a file
    /// that names few, what its known entries lead to. The text is decoded from end to
    /// end, and so is the code elsewhere, and what lies between the functions decodes as
    /// instructions like everything does. A call that is read there makes no function of
    /// what it names, and a jump that is read there does not tell whose part a range
    /// is: only what comes from certain code lessens what is patched an instruction at a
    /// time. `None`: everything counts.
    pub certain: Option<&'a dyn Fn(u64) -> bool>,
    /// Where the file has code besides the text, as `[start, end)`.
    pub elsewhere: &'a [(u64, u64)],
    /// What the code there does ([`targets_from_other_code`]): its jumps from one range
    /// to another, what it calls, and its jumps of unknown targets.
    pub from_elsewhere: &'a FromOtherCode,
}

/// The functions containing an unresolved indirect jump, as `[start, end)` ranges, each
/// with every part of it that has a start of its own.
///
/// `function_starts` are the known function entry points, and a range runs from one start
/// to the next. A range need not be a function. Compilers split a function into the part
/// that runs and the part that seldom does (`f` and `f.cold` with GCC and LLVM), and each
/// part has its own symbol and its own entry in the unwind tables. A jump table of the
/// function names places in both, so when the targets of its jump are not known, the
/// rule that follows from that (a patch of one instruction, see [`EmitInput::tainted`])
/// has to hold in both.
///
/// Nor need the parts lie in one section: BOLT, and a link with
/// `-z keep-text-section-prefix`, put the part that seldom runs into a section of its own.
/// So the ranges are those of all the code of the file, of `parts.elsewhere` as of the
/// text, and so are the starts and the jumps. Of the jumps through a table that the code
/// elsewhere has, none has known targets: no table is looked for there. What is returned
/// are the ranges of the text alone, which is all that is patched.
///
/// Two ranges are parts of one function
///
/// * when one jumps into the interior of the other (a call does not count): compilers
///   jump into the middle of another function only between the parts of one. A jump
///   through a table that was read is a jump to each place the table names
///   (`parts.cases`), here and below;
/// * when their names say so (`parts.named`);
/// * when one jumps to the start of the other and nothing refers to that start as to a
///   function: it is not called and not among `parts.referenced`.
///
/// A jump joins two ranges wherever it is read, in code or in what may be data: that
/// only adds to what is tainted. What makes a function of a range (a call of its start)
/// and what leads from one range to another (below) counts only where it is read in code
/// that is certain (`parts.certain`).
///
/// And a range that is no function, and that no function leads to, is either never run or
/// a part that is reached through a jump table alone. Whose part, is not known: it counts
/// with every function whose jump has unknown targets. A function leads to the ranges it
/// is joined with by a jump into an interior or by a name, and to the range whose start it
/// jumps to; and those lead on in the same way. A range that jumps to the start of
/// another is not led to by that, whatever the other is; and two ranges that are joined
/// with each other and with no function are parts of one that is not known, both. What
/// lies in front of the first start of a section is a range like the others.
pub fn tainted_ranges(
    unresolved: &[u64],
    function_starts: &BTreeSet<u64>,
    text: &TextRegion,
    parts: &Parts<'_>,
) -> Vec<(u64, u64)> {
    let elsewhere = parts.from_elsewhere;
    if unresolved.is_empty() && elsewhere.unresolved.is_empty() {
        return Vec::new();
    }
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for &(va, end) in std::iter::once(&(text.va, text.end())).chain(parts.elsewhere) {
        let mut start = va;
        for &next in function_starts.range(va..end) {
            if start < next {
                ranges.push((start, next));
            }
            start = next;
        }
        if start < end {
            ranges.push((start, end));
        }
    }
    ranges.sort_unstable();
    let range_of = |va: u64| {
        let range = ranges
            .partition_point(|&(start, _)| start <= va)
            .checked_sub(1)?;
        (va < ranges[range].1).then_some(range)
    };

    // The ranges that are parts of one function have one of them for their head.
    let mut head: Vec<usize> = (0..ranges.len()).collect();
    fn head_of(head: &mut [usize], mut range: usize) -> usize {
        while head[range] != range {
            head[range] = head[head[range]];
            range = head[range];
        }
        range
    }
    fn join(head: &mut [usize], one: usize, other: usize) {
        let (one, other) = (head_of(head, one), head_of(head, other));
        head[one] = other;
    }
    // What tells whose part a range is: (a range, one that is a part of whatever the
    // first is a part of).
    let mut leads: Vec<(usize, usize)> = Vec::new();
    let mut called = vec![false; ranges.len()];
    let certain = |at: u64| parts.certain.is_none_or(|certain| certain(at));
    // The jumps from one range to the start of another: (the range jumped to, from,
    // whether the jump stands in code that is certain).
    let mut to_a_start: Vec<(usize, usize, bool)> = Vec::new();
    let of_the_text = parts.sweep.instructions.iter().filter_map(|instr| {
        let is_call = instr.flow_control() == FlowControl::Call;
        Some((instr.ip(), direct_target(instr)?, is_call))
    });
    let from_elsewhere = elsewhere.jumps.iter().map(|&(at, to)| (at, to, false));
    let through_tables = parts.cases.iter().map(|&(at, to)| (at, to, false));
    for (at, target, is_call) in of_the_text.chain(from_elsewhere).chain(through_tables) {
        let (Some(from), Some(to)) = (range_of(at), range_of(target)) else {
            continue;
        };
        let at_the_start = target == ranges[to].0;
        if is_call {
            called[to] |= at_the_start && certain(at);
        } else if from != to && at_the_start {
            to_a_start.push((to, from, certain(at)));
        } else if from != to {
            if certain(at) {
                leads.push((from, to));
                leads.push((to, from));
            }
            join(&mut head, from, to);
        }
    }
    for &callee in &elsewhere.calls {
        if let Some(to) = range_of(callee) {
            called[to] |= callee == ranges[to].0;
        }
    }
    for &(one, other) in parts.named {
        if let (Some(one), Some(other)) = (range_of(one), range_of(other)) {
            leads.push((one, other));
            leads.push((other, one));
            join(&mut head, one, other);
        }
    }
    let mut alone = vec![false; ranges.len()];
    if let Some(referenced) = parts.referenced {
        let a_function = |range: usize| called[range] || referenced.contains(&ranges[range].0);
        for (to, from, in_certain_code) in to_a_start {
            if !a_function(to) {
                if in_certain_code {
                    leads.push((from, to));
                }
                join(&mut head, to, from);
            }
        }
        // The ranges that are accounted for: the functions, and what they lead to.
        leads.sort_unstable();
        let mut accounted: Vec<bool> = (0..ranges.len()).map(a_function).collect();
        let mut work: Vec<usize> = (0..ranges.len())
            .filter(|&range| accounted[range])
            .collect();
        while let Some(range) = work.pop() {
            let first = leads.partition_point(|&(from, _)| from < range);
            let led_to = leads[first..]
                .iter()
                .take_while(|&&(from, _)| from == range);
            for &(_, to) in led_to {
                if !accounted[to] {
                    accounted[to] = true;
                    work.push(to);
                }
            }
        }
        alone = accounted.iter().map(|&accounted| !accounted).collect();
    }

    let with_the_jump: BTreeSet<usize> = unresolved
        .iter()
        .chain(&elsewhere.unresolved)
        .filter_map(|&jump| range_of(jump))
        .map(|range| head_of(&mut head, range))
        .collect();
    (0..ranges.len())
        .filter(|&range| text.contains(ranges[range].0))
        .filter(|&range| alone[range] || with_the_jump.contains(&head_of(&mut head, range)))
        .map(|range| ranges[range])
        .collect()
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
    /// How many times a jump through a table was looked at for its table: once when it
    /// was reached, and again whenever a table that was read since named a place on the
    /// way back from it ([`TableJumps`]).
    pub looks: usize,
}

impl Reached {
    /// True if an instruction of `sweep`, which is the sweep that this was made of,
    /// starts at `va` and is reached.
    pub fn reaches(&self, sweep: &Sweep, va: u64) -> bool {
        let index = sweep
            .instructions
            .binary_search_by_key(&va, |instr| instr.ip());
        index.is_ok_and(|index| self.instructions[index])
    }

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

/// How many instructions behind the one that takes an address are looked at for what is
/// done with it.
const USE_AHEAD: usize = 12;

/// True if one of the instructions that follow instruction `at` in a row reads or writes
/// memory at an address made from `register`, before the register is given another value
/// and before the row ends at a jump or a call. That is what is done with the address of
/// a table, not with that of a function: `lea rdx, [rip+table]`, `mov eax, [rdx+rax*4]`.
fn addresses_memory_next(insns: &[Instruction], at: usize, register: Register) -> bool {
    for pair in insns[at..].windows(2).take(USE_AHEAD) {
        let (before, instr) = (&pair[0], &pair[1]);
        if instr.ip() != before.next_ip() {
            return false;
        }
        if let Some(reads) = use_of_an_address(instr, register) {
            return reads;
        }
    }
    false
}

/// What `instr` does with the address that `register` (a full register) holds, as far as
/// [`addresses_memory_next`] asks: `Some(true)` if it reads or writes memory at an address
/// made from it, `Some(false)` if it gives the register another value or is a jump or a
/// call, and `None` if it is neither.
fn use_of_an_address(instr: &Instruction, register: Register) -> Option<bool> {
    let same = |r: Register| r != Register::None && r.full_register() == register;
    let memory = (0..instr.op_count()).any(|n| instr.op_kind(n) == OpKind::Memory);
    if memory
        && instr.mnemonic() != Mnemonic::Lea
        && (same(instr.memory_base()) || same(instr.memory_index()))
    {
        return Some(true);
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
    (replaced || instr.flow_control() != FlowControl::Next).then_some(false)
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
    /// What the code reads as data ([`read_as_data`]), the code of other sections too.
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

/// The jumps through a table that [`reached_from`] has come to: what is known of each, and
/// which of them to look at again.
///
/// A table that is read is a way into the places it names, and with that way a jump that
/// had no table may have one. [`resolve_jump_tables`] looks at every jump again until
/// nothing changes. Here tables are read all the time the code is followed, so a jump is
/// looked at when it is reached, and again only when a table that is read names a place
/// which the walk back from the jump looked at: nothing else changes what the walk finds.
/// What the first look goes by was noted before any table was read
/// ([`Flow::note_tables`]), so a table that was read before the jump was reached counts
/// like one that is read after.
/// (Every jump without a table used to be looked at again whenever the entries ran out,
/// which is once for each address that is judged. A program of six megabytes took
/// seventeen seconds that way where it had taken less than one, and the analysis of a
/// browser did not end in a quarter of an hour.)
#[derive(Default)]
struct TableJumps {
    known: BTreeMap<usize, Known>,
    /// A place, and a jump whose walk back looked at it.
    waiting: BTreeSet<(u64, usize)>,
    /// The jumps at whose places a table that was read since leads: to look at again, if
    /// they have no table yet.
    again: BTreeSet<usize>,
    looks: usize,
}

impl TableJumps {
    /// Looks at the jump at `at` ([`Flow::look`]) and returns where it goes if that is
    /// new: those places are ways in from now on, and the jumps that wait at one of
    /// them are to be looked at again.
    fn look(
        &mut self,
        flow: &Flow,
        at: usize,
        image: &dyn ImageView,
        other_code: &Ranges,
        tables: &mut JumpTables,
    ) -> Vec<u64> {
        let first = !self.known.contains_key(&at);
        let known = self.known.entry(at).or_insert(Known::Nothing);
        let look = flow.look(at, known, image, other_code, tables);
        self.looks += 1;
        let insns = &flow.sweep.instructions;
        let places = || look.looked_at.iter().map(|&i| insns[i].ip());
        if first && places().any(|place| flow.comes_through_a_table(place)) {
            self.again.insert(at);
        }
        self.waiting.extend(places().map(|place| (place, at)));
        let goes_to = look.goes_to.unwrap_or_default();
        for &target in &goes_to {
            let here = self.waiting.range((target, 0)..=(target, usize::MAX));
            self.again.extend(here.map(|&(_, jump)| jump));
        }
        goes_to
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
///   unwind table names as a function, landing pads), of `also` (what else is known to
///   be entered and is no entry of the sweep: tracing probes), or a place that the code
///   of another section branches to or calls (`other.enters`);
/// * or the instruction in front of it is reached and runs on into it (it is not a jump
///   that is always taken, a return or a trap);
/// * or a reached instruction branches to it, calls it or jumps to it through a table;
/// * or it is an address that may be the start of code, and what it leads to passes for
///   code ([`Claims::passes`]). Such addresses are the other `seeds` (pointers in data
///   and in relocations, symbols without a type), what a reached instruction takes the
///   address of ([`address_taken`]), and what the code of another section takes the
///   address of or may jump to through a table (`other.may_enter`): the address of a
///   function that is handed on (`main` to the C library, a callback, a function
///   literal), and just as well that of a table in the text. An address whose register
///   is used to address memory right away is that of a table and leads nowhere.
///
/// An address counts where the sweep has an instruction; decoding does not start again
/// at one where it has none. What is certain is followed to its end first, so that an
/// address of the other kind is judged by what is left.
pub fn reached_from(
    scan: &OtherCodeScan<'_>,
    seeds: &BTreeSet<u64>,
    certain: &BTreeSet<u64>,
    also: &BTreeSet<u64>,
    other: &FromOtherCode,
) -> Reached {
    let (sweep, text) = (scan.text_sweep, scan.text);
    let insns = &sweep.instructions;
    let other_code = &Ranges::new(scan.other_code.to_vec());
    let index_of = |va: u64| insns.binary_search_by_key(&va, |i| i.ip()).ok();
    let entered = |instr: &Instruction| direct_target(instr).filter(|&a| text.contains(a));

    // A place that the code of another section enters or names is come to with values
    // that are not known, like one that the file says is entered: the walk back from a
    // jump through a table ends there. So is a place whose address the text itself
    // takes, whether what takes it is reached or not: it may be what it looks like.
    let mut ways_in: BTreeSet<u64> = seeds.union(&other.names).copied().collect();
    ways_in.extend(code_pointer_targets(insns, text, scan.absolute_addresses));
    let flow = Flow::new(sweep, text, &ways_in, scan.image.base_of_offsets());
    flow.note_tables(Some((scan.image, other_code)));
    let mut reached = vec![false; insns.len()];
    let mut tables = JumpTables::default();
    // The jumps through a table that are reached, and what is known of each.
    let mut table_jumps = TableJumps::default();
    let mut claims = Claims {
        insns,
        text,
        executable: Ranges::new(scan.executable.to_vec()),
        read: Ranges::new(
            read_as_data(insns, text, &[])
                .into_iter()
                .chain(other.reads.iter().copied())
                .collect(),
        ),
        seen_by: vec![0; insns.len()],
        claim: 0,
        refused: BTreeSet::new(),
    };
    // The places that are entered and where the sweep has no instruction.
    let mut out_of_step: BTreeSet<u64> = BTreeSet::new();
    let (mut taken, mut refused) = (0usize, 0usize);
    let mut work: Vec<usize> = Vec::new();
    let roots = certain.iter().chain(also).chain(&other.enters);
    for &va in roots.filter(|&&va| text.contains(va)) {
        match index_of(va) {
            Some(index) => work.push(index),
            None => {
                out_of_step.insert(va);
            }
        }
    }
    // An address that the code of another section takes with `lea` is one that the code
    // means, like one that a reached instruction of the text takes (below).
    out_of_step.extend(
        other
            .taken_by_lea
            .iter()
            .copied()
            .filter(|&va| text.contains(va) && index_of(va).is_none()),
    );
    // What may be the start of code, and may be something else: where the sweep has an
    // instruction. (An address of this kind where it has none says nothing: it may be a
    // number that happens to equal an address of the text.)
    let mut maybe: Vec<usize> = seeds
        .difference(certain)
        .chain(&other.may_enter)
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
                if through_a_table(instr) {
                    let found = table_jumps.look(&flow, at, scan.image, other_code, &mut tables);
                    for target in found {
                        goes_to(target);
                        tables.targets.insert(target);
                    }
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
        // A jump of which no table was found may have one by now: a table that was read
        // since is a way into the places it names (see [`TableJumps`]).
        while let Some(at) = table_jumps.again.pop_first() {
            if table_jumps.known[&at] != Known::Nothing {
                continue;
            }
            let found = table_jumps.look(&flow, at, scan.image, other_code, &mut tables);
            for target in found {
                tables.targets.insert(target);
                match index_of(target) {
                    Some(index) => work.push(index),
                    None => {
                        out_of_step.insert(target);
                    }
                }
            }
        }
        if !work.is_empty() {
            continue;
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

    // What [`TableJumps`] takes on trust, checked where the check is free: no jump that
    // was left without a table has one now.
    debug_assert!(
        table_jumps
            .known
            .iter()
            .all(|(&at, known)| *known != Known::Nothing
                || !flow.has_a_table_now(at, scan.image, other_code)),
        "a jump that was left without a table has one, and was not looked at again"
    );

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
            pointers_taken(
                instr,
                |a| text.contains(a),
                scan.absolute_addresses,
                &mut kept_clear,
            );
            // What is not reached is kept clear of, and so is whatever it may jump to.
            let lookback = &insns[at.saturating_sub(JUMP_LOOKBACK)..at];
            if let Some(candidates) = table_candidates(instr, lookback, text) {
                let nothing = BTreeSet::new();
                let found = read_tables(
                    candidates, instr, sweep, text, scan.image, other_code, &nothing,
                );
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
        pointers_taken(
            instr,
            |a| text.contains(a),
            scan.absolute_addresses,
            &mut entries,
        );
        if ends_block(instr) && text.contains(instr.next_ip()) {
            boundaries.insert(instr.next_ip());
        }
    }
    entries.extend(tables.targets.iter().copied());
    // With every way known, a jump that has a table is looked at once more: with two
    // tables now it has none for certain.
    for (&at, known) in &mut table_jumps.known {
        if matches!(known, Known::Tables(_)) {
            flow.look(at, known, scan.image, other_code, &mut tables);
        }
        if !matches!(known, Known::Tables(_)) {
            tables.unresolved.push(insns[at].ip());
        }
    }
    tables.in_text.sort_unstable();
    tables.in_text.dedup();
    tables.cases.sort_unstable();
    tables.cases.dedup();

    Reached {
        instructions: reached,
        entries,
        boundaries,
        tables,
        kept_clear,
        bytes,
        taken,
        refused,
        looks: table_jumps.looks,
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
    /// If set, the program looks up the address of an instruction that faults (a Go
    /// program does, to turn a nil pointer into a panic), so no instruction that can fault
    /// on a bad pointer may be moved. The patch is then put further into the block where
    /// needed. What is set says which registers always hold a good pointer.
    pub faults_in_place: Option<FaultsInPlace>,
    /// If set, only what the known entries lead to is taken for code (see
    /// [`reached_from`]): a block that begins with an instruction that is not reached is
    /// not emitted, and no patch takes in such an instruction. For a file that does not
    /// say where its functions are.
    pub reached: Option<&'a Reached>,
    /// If set, what is known to be entered. What stands behind an instruction which only
    /// traps ([`is_trap`]) is then not emitted, from there up to the next place that
    /// something names ([`has_something_behind`] says which traps that goes for). Nothing
    /// runs on into it and nothing is known to lead to it: it may be data that goes with
    /// the trap (a code for the reason, which the handler of the trap reads), and a
    /// patch would be written over it. Such data decodes as instructions that it is not,
    /// and what follows it is then read out of step with the code: where one of those is
    /// a return or a jump, the place behind it is the start of no block, and where one is
    /// a `nop`, the place behind that is none either.
    pub entered: Option<Entered<'a>>,
}

/// True if `instr` reads or writes memory at an address taken from a register that may
/// hold anything, so that it faults when the register holds no valid pointer. The stack
/// pointer always holds one, and `known` says whether the frame pointer and R14 do. (A
/// division is not asked about: the code that this is for tests a divisor itself and does
/// not go by the trap.)
fn may_fault(instr: &Instruction, known: FaultsInPlace) -> bool {
    if matches!(instr.mnemonic(), Mnemonic::Lea | Mnemonic::Nop) {
        return false;
    }
    let always_valid = |r: Register| match r {
        Register::None | Register::RSP | Register::ESP | Register::RIP | Register::EIP => true,
        Register::RBP | Register::EBP => known.frame,
        Register::R14 => known.goroutine,
        _ => false,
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

    // What handles a trap is told the address at which it happened: an instruction that
    // only traps stays where it is.
    if insns[at..idx].iter().any(is_trap) {
        return Err(Some(SkipReason::TrapInWindow));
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

    if let Some(known) = input.faults_in_place
        && insns[at..idx].iter().any(|instr| may_fault(instr, known))
    {
        return Err(Some(SkipReason::FaultInWindow));
    }
    Ok(total)
}

/// Turn a sweep and a complete leader set into patchable blocks.
///
/// A block is a leader that starts an instruction; its patch window is the first whole
/// instructions covering at least five bytes. The block is rejected if another leader lies
/// strictly inside the window, if the window holds a call that cannot be relocated or an
/// instruction that only traps, or, in a tainted function, if the window is made of more
/// than one instruction.
pub fn emit_blocks(
    input: &EmitInput<'_>,
    sweep: &Sweep,
    leaders: &BTreeSet<u64>,
) -> DisassemblyResult {
    let text = input.text;
    let mut blocks = Vec::new();
    let mut short: Vec<(u64, u8)> = Vec::new();
    let mut unreached = 0usize;
    let mut behind_traps = 0usize;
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
    // True from behind an instruction that only traps ([`has_something_behind`]) up to
    // the next place that something names.
    let mut behind_a_trap = false;
    for &start in leaders {
        let Ok(first) = insns.binary_search_by_key(&start, |i| i.ip()) else {
            continue; // not an instruction boundary (or inside a gap)
        };
        // (Behind bytes that are no instruction the sweep goes on at a known entry, so
        // the instruction in front of a place that is none is the one right in front.)
        if let Some(entered) = input.entered {
            if entered.names(start) {
                behind_a_trap = false;
            } else if first
                .checked_sub(1)
                .is_some_and(|trap| has_something_behind(insns, trap, entered))
            {
                behind_a_trap = true;
            }
        }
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
        // Nor is what stands behind an instruction that only traps, as far as nothing is
        // known to enter it. (A trap that follows one is not counted: it is no block that
        // had a patch, and padding is made of them.)
        if behind_a_trap {
            if !is_trap(&insns[first]) {
                behind_traps += 1;
            }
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
        behind_traps,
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

    /// An image that says what its tables of offsets count from
    /// ([`ImageView::base_of_offsets`]).
    struct BasedImage {
        image: FlatImage,
        from: u64,
    }

    impl ImageView for BasedImage {
        fn slice_from(&self, va: u64) -> Option<&[u8]> {
            self.image.slice_from(va)
        }

        fn base_of_offsets(&self) -> Option<u64> {
            Some(self.from)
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
        let jt = resolve_jump_tables(&swept, &no_seeds(), &region(&code), &image, &[]);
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

        let cut_short = resolve_jump_tables(&swept, &no_seeds(), &region(&code), &image, &[]);
        assert_eq!(
            cut_short.targets.iter().copied().collect::<Vec<_>>(),
            vec![case(0)]
        );
        let jump = TEXT_VA + 14;
        assert_eq!(cut_short.cases, vec![(jump, case(0))]);

        let whole = resolve_jump_tables(&swept, &no_seeds(), &region(&code), &image, &[cold]);
        assert!(whole.unresolved.is_empty(), "{:?}", whole.unresolved);
        assert_eq!(
            whole.targets.iter().copied().collect::<Vec<_>>(),
            vec![case(0), case(2), case(3)]
        );
        // What the table names are places in the function of the jump, those in the
        // other section as well.
        assert_eq!(
            whole.cases,
            vec![
                (jump, case(0)),
                (jump, case(2)),
                (jump, case(3)),
                (jump, cold.0 + 0x10),
                (jump, cold.0 + 0x40)
            ]
        );
    }

    /// A table that names places in another code section alone leaves the targets of its
    /// jump unknown: none of them is in the text. Where the jump goes is said all the
    /// same, for the parts of its function.
    #[test]
    fn a_table_for_another_section_alone_says_where_its_jump_goes() {
        let table_va = 0x2000u64;
        let cold = (0x8000u64, 0x9000u64);
        let code = pic_switch(table_va, 1);
        let mut data = Vec::new();
        for target in [cold.0 + 0x10, cold.0 + 0x40, 0x7000] {
            data.extend_from_slice(&((target as i64 - table_va as i64) as i32).to_le_bytes());
        }
        let image = FlatImage {
            base: table_va,
            bytes: data,
        };
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        let jt = resolve_jump_tables(&swept, &no_seeds(), &region(&code), &image, &[cold]);
        let jump = TEXT_VA + 14;
        assert_eq!(jt.unresolved, vec![jump]);
        assert!(jt.targets.is_empty(), "{:x?}", jt.targets);
        assert_eq!(jt.cases, vec![(jump, cold.0 + 0x10), (jump, cold.0 + 0x40)]);
    }

    /// Code in another section enters the text by a jump, a conditional jump and a call,
    /// and may enter it at an address it takes and through a table. What lies between
    /// bytes that are no instruction and the next known start of code is not read.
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
        let found =
            targets_from_other_code(&scan, &other, other_va, &seeds, &no_seeds(), &|_| true);
        assert_eq!(in_text(&found.names), vec![3, 5, 8, 9, 11, 12, 13]);
        // What it branches to and calls is entered. What it takes the address of, and
        // what a table names that the instructions in front of a jump name, may be.
        assert_eq!(in_text(&found.enters), vec![3, 5, 8, 11]);
        assert_eq!(in_text(&found.may_enter), vec![9, 12, 13]);
        assert_eq!(in_text(&found.taken_by_lea), vec![9]);
        // For the parts of functions: what it calls and what it takes the address of, its
        // jumps out of the range they stand in (here the section is one range), and its
        // jump through a table, of which nothing is known.
        assert_eq!(in_text(&found.calls), vec![8]);
        assert_eq!(in_text(&found.takes), vec![9]);
        let jumps: Vec<(u64, u64)> = found
            .jumps
            .iter()
            .map(|&(at, to)| (at - other_va, to - TEXT_VA))
            .collect();
        assert_eq!(jumps, vec![(0, 3), (5, 5), (resume - other_va, 11)]);
        assert_eq!(found.unresolved, vec![other_va + other.len() as u64 - 2]);

        // Without the known start, decoding stops at the bytes that are no instruction.
        let found =
            targets_from_other_code(&scan, &other, other_va, &no_seeds(), &no_seeds(), &|_| true);
        assert_eq!(in_text(&found.names), vec![3, 5, 8, 9]);
        assert_eq!(in_text(&found.enters), vec![3, 5, 8]);
        assert_eq!(in_text(&found.may_enter), vec![9]);
    }

    /// The addresses of `set` as distances from the start of the text.
    fn in_text(set: &BTreeSet<u64>) -> Vec<u64> {
        set.iter().map(|va| va - TEXT_VA).collect()
    }

    /// What code in another section does with the text when it is `lea rax, [rip+..]` of
    /// the address 0x10 of the text and then `behind`; or, with `number`, an instruction
    /// that has that address as a 32-bit number behind the bytes `number`, and then
    /// `behind`, in a file whose code takes absolute addresses.
    fn other_code_takes(number: Option<&[u8]>, behind: &[u8]) -> FromOtherCode {
        other_code_takes_from(number, behind, None)
    }

    /// [`other_code_takes`] where code is known to start `known` bytes into `behind`.
    fn other_code_takes_from(
        number: Option<&[u8]>,
        behind: &[u8],
        known: Option<usize>,
    ) -> FromOtherCode {
        let there = TEXT_VA + 0x10;
        let mut other = match number {
            Some(opcode) => [opcode, (there as u32).to_le_bytes().as_slice()].concat(),
            None => lea_rax(OTHER_VA as usize, there as usize).to_vec(),
        };
        other.extend_from_slice(behind);
        let first = other.len() - behind.len();
        let seeds: BTreeSet<u64> = known
            .map(|known| OTHER_VA + (first + known) as u64)
            .into_iter()
            .collect();
        scan_of_other_code(&other, number.is_some(), &seeds)
    }

    /// Where the code of the other section is in the tests that scan it.
    const OTHER_VA: u64 = 0x8000;

    /// What `other`, the code of another section at [`OTHER_VA`], does with a text of 63
    /// one-byte nops and a return (an instruction starts at every byte of it).
    fn scan_of_other_code(other: &[u8], absolute: bool, seeds: &BTreeSet<u64>) -> FromOtherCode {
        let mut text_code = vec![0x90u8; 63];
        text_code.push(0xC3);
        let text = region(&text_code);
        let swept = sweep(&text_code, TEXT_VA, 64, &no_seeds());
        let nothing = FlatImage {
            base: 0,
            bytes: Vec::new(),
        };
        let other_code = [(OTHER_VA, OTHER_VA + other.len() as u64)];
        let scan = OtherCodeScan {
            text: &text,
            text_sweep: &swept,
            image: &nothing,
            other_code: &other_code,
            executable: &[],
            bitness: 64,
            absolute_addresses: absolute,
        };
        targets_from_other_code(&scan, other, OTHER_VA, seeds, &no_seeds(), &|_| true)
    }

    /// A jump of the code in another section is kept when it leaves the range it stands
    /// in: for the text, for another range of its section, for a third section. What it
    /// calls and what it takes the address of is kept wherever in the code of the file
    /// that lies.
    #[test]
    fn code_in_another_section_says_where_it_leaves_its_range() {
        let text_code = [0x90u8, 0xC3];
        let text = region(&text_code);
        let swept = sweep(&text_code, TEXT_VA, 64, &no_seeds());
        let nothing = FlatImage {
            base: 0,
            bytes: Vec::new(),
        };
        // The section: two functions of 0x20 bytes. And a third section behind it.
        let (second, third) = (OTHER_VA + 0x20, OTHER_VA + 0x100);
        let mut other = vec![0x90u8; 0x40];
        let mut put = |at: usize, opcode: &[u8], to: u64| {
            let bytes = goes(opcode, OTHER_VA as usize + at, to as usize);
            other[at..at + bytes.len()].copy_from_slice(&bytes);
        };
        put(0x00, &JNE, OTHER_VA + 0x10); // within the first function
        put(0x06, &JMP, second + 4); // into the second
        put(0x0b, &JMP, third + 8); // into the third section
        put(0x10, &CALL, second); // calls
        put(0x15, &CALL, third);
        put(0x1a, &JMP, 0x9_0000); // to no code of the file
        put(0x20, &JNE, OTHER_VA); // the second function: back to the start of the first
        put(0x26, &JMP, second + 0x10); // and within itself
        put(0x30, &[0x48, 0x8D, 0x05], third + 0x10); // lea rax, [rip+..]
        put(0x37, &[0x48, 0x8D, 0x05], OTHER_VA + 0x3f);
        let other_code = [(OTHER_VA, OTHER_VA + 0x40), (third, third + 0x40)];
        let scan = OtherCodeScan {
            text: &text,
            text_sweep: &swept,
            image: &nothing,
            other_code: &other_code,
            executable: &[],
            bitness: 64,
            absolute_addresses: false,
        };
        let starts: BTreeSet<u64> = [OTHER_VA, second, third].into_iter().collect();
        let found =
            targets_from_other_code(&scan, &other, OTHER_VA, &no_seeds(), &starts, &|_| true);
        assert_eq!(
            found.jumps,
            vec![
                (OTHER_VA + 0x06, second + 4),
                (OTHER_VA + 0x0b, third + 8),
                (second, OTHER_VA)
            ]
        );
        assert_eq!(found.calls, [second, third].into_iter().collect());
        assert_eq!(
            found.takes,
            [OTHER_VA + 0x3f, third + 0x10].into_iter().collect()
        );
        // None of it is in the text.
        assert!(found.names.is_empty(), "{:x?}", found.names);
        assert!(found.unresolved.is_empty());

        // Where the file names no function, the section is one range: only what leaves
        // the section is kept.
        let found =
            targets_from_other_code(&scan, &other, OTHER_VA, &no_seeds(), &no_seeds(), &|_| true);
        assert_eq!(found.jumps, vec![(OTHER_VA + 0x0b, third + 8)]);
        // And a function start that lies in front of the section, or behind it, bounds no
        // range of it.
        // A call that is read where code is not certain is not kept. A jump is.
        let certain = |at: u64| at >= second;
        let found =
            targets_from_other_code(&scan, &other, OTHER_VA, &no_seeds(), &starts, &certain);
        assert!(found.calls.is_empty(), "{:x?}", found.calls);
        assert_eq!(found.jumps.len(), 3);
        let outside: BTreeSet<u64> = [TEXT_VA, third + 0x10].into_iter().collect();
        let found =
            targets_from_other_code(&scan, &other, OTHER_VA, &no_seeds(), &outside, &|_| true);
        assert_eq!(found.jumps, vec![(OTHER_VA + 0x0b, third + 8)]);
    }

    /// What code in another section reads out of the text is found like what the text's
    /// own code reads: by its distance from the instruction, or by its plain address.
    #[test]
    fn what_other_code_reads_out_of_the_text_is_found() {
        let reads = |other: &[u8]| scan_of_other_code(other, false, &no_seeds()).reads;
        // An instruction of `opcode` and a 32-bit distance to `to`, which stands `at` bytes
        // into the section and ends `more` bytes behind the distance.
        let relative = |at: usize, opcode: &[u8], to: u64, more: &[u8]| {
            let end = OTHER_VA + (at + opcode.len() + 4 + more.len()) as u64;
            let distance = (to as i64 - end as i64) as i32;
            [opcode, &distance.to_le_bytes(), more].concat()
        };
        let there = TEXT_VA + 0x10;
        // mov ecx, [rip+..]: four bytes.
        assert_eq!(
            reads(&relative(0, &[0x8B, 0x0D], there, &[])),
            [(there, there + 4)]
        );
        // mov rcx, [rip+..]; cmp byte [rip+..], 1: eight bytes and one.
        let two = [
            relative(0, &[0x48, 0x8B, 0x0D], there, &[]),
            relative(7, &[0x80, 0x3D], there + 0x20, &[1]),
        ]
        .concat();
        assert_eq!(
            reads(&two),
            [(there, there + 8), (there + 0x20, there + 0x21)]
        );
        // What is read up to the end of the text and beyond ends with the text.
        assert_eq!(
            reads(&relative(0, &[0x48, 0x8B, 0x0D], TEXT_VA + 60, &[])),
            [(TEXT_VA + 60, TEXT_VA + 64)]
        );
        // mov eax, [abs]: the plain address, in a program at a fixed one.
        let plain = [&[0x8B, 0x04, 0x25], (there as u32).to_le_bytes().as_slice()].concat();
        assert_eq!(reads(&plain), [(there, there + 4)]);
        // lea takes the address and reads nothing; and what is read elsewhere is not of
        // the text.
        assert_eq!(reads(&lea_rax(OTHER_VA as usize, there as usize)), []);
        assert_eq!(reads(&relative(0, &[0x8B, 0x0D], 0x5_0000, &[])), []);
    }

    /// An address that code in another section takes is asked what is done with it, as
    /// one that the text's own code takes: the address of a table is used to read from
    /// the table, and is no place the code may go to. It stays a place that is named.
    #[test]
    fn an_address_that_other_code_reads_through_is_that_of_a_table() {
        let may_enter = |behind: &[u8]| {
            let found = other_code_takes(None, behind);
            assert_eq!(in_text(&found.names), vec![0x10], "{behind:02x?}");
            assert_eq!(in_text(&found.taken_by_lea), vec![0x10], "{behind:02x?}");
            assert!(found.enters.is_empty(), "{behind:02x?}");
            in_text(&found.may_enter)
        };
        let (table, may_be_code): (Vec<u64>, Vec<u64>) = (vec![], vec![0x10]);
        // mov ecx, [rax+rcx*4]: a read through the address.
        assert_eq!(may_enter(&[0x8B, 0x0C, 0x88]), table);
        // add rax, rcx; mov cl, [rax]: through what was made from it.
        assert_eq!(may_enter(&[0x48, 0x01, 0xC8, 0x8A, 0x08]), table);
        // mov [rcx+rax*8], rdx: a write, with the address as the index.
        assert_eq!(may_enter(&[0x48, 0x89, 0x14, 0xC1]), table);
        // ret: the address is handed on. What reads through the register behind the
        // return is something else.
        assert_eq!(may_enter(&[RET]), may_be_code);
        assert_eq!(may_enter(&[RET, 0x8B, 0x08]), may_be_code);
        // jmp rax
        assert_eq!(may_enter(&[0xFF, 0xE0]), may_be_code);
        // mov [rcx], rax; ret: the address itself is stored.
        assert_eq!(may_enter(&[0x48, 0x89, 0x01, RET]), may_be_code);
        // mov rax, rcx; mov ecx, [rax]: the register has another value by then.
        assert_eq!(may_enter(&[0x48, 0x89, 0xC8, 0x8B, 0x08]), may_be_code);
        // Nothing behind it, and bytes that are no instruction behind it: a read behind
        // those is not a read of what the register holds here.
        assert_eq!(may_enter(&[]), may_be_code);
        assert_eq!(may_enter(&[0x06, 0x8B, 0x08]), may_be_code);
        let resumed = other_code_takes_from(None, &[0x06, 0x8B, 0x08], Some(1));
        assert_eq!(in_text(&resumed.may_enter), may_be_code);
        // The read is looked for as far as in the text, and no further.
        let read_behind = |nops: usize| [vec![0x90; nops], vec![0x8B, 0x08]].concat();
        assert_eq!(may_enter(&read_behind(USE_AHEAD - 1)), table);
        assert_eq!(may_enter(&read_behind(USE_AHEAD)), may_be_code);
        for nops in [USE_AHEAD - 1, USE_AHEAD] {
            let code = [lea_rax(0, 0x100).as_slice(), &read_behind(nops)].concat();
            let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
            assert_eq!(
                addresses_memory_next(&swept.instructions, 0, Register::RAX),
                nops < USE_AHEAD,
                "{nops} instructions in between, in the text"
            );
        }
    }

    /// In a file whose code takes absolute addresses, a number that other code moves or
    /// pushes may be the address of a function. One that it compares, or reads at, is a
    /// place that is named and no more.
    #[test]
    fn a_number_that_other_code_moves_or_pushes_may_be_an_address() {
        let found = |opcode: &[u8], behind: &[u8]| {
            let found = other_code_takes(Some(opcode), behind);
            assert_eq!(in_text(&found.names), vec![0x10], "{opcode:02x?}");
            assert!(found.enters.is_empty(), "{opcode:02x?}");
            assert!(found.taken_by_lea.is_empty(), "{opcode:02x?}");
            in_text(&found.may_enter)
        };
        assert_eq!(found(&[0xBF], &[RET]), vec![0x10], "mov edi, imm32");
        assert_eq!(found(&[0x68], &[RET]), vec![0x10], "push imm32");
        // mov edi, imm32; mov eax, [rdi]: read through.
        assert_eq!(found(&[0xBF], &[0x8B, 0x07]), vec![], "a table");
        assert_eq!(found(&[0x3D], &[RET]), vec![], "cmp eax, imm32");
        assert_eq!(found(&[0x8B, 0x04, 0x25], &[RET]), vec![], "mov eax, [abs]");
    }

    #[test]
    fn jump_through_an_unreadable_table_is_unresolved() {
        let code = pic_switch(0x2000, 2);
        let image = FlatImage {
            base: 0x9000, // table address is not mapped
            bytes: vec![0; 64],
        };
        let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
        let jt = resolve_jump_tables(&swept, &no_seeds(), &region(&code), &image, &[]);
        assert!(jt.targets.is_empty());
        assert_eq!(jt.unresolved, vec![TEXT_VA + 14]);
    }

    #[test]
    fn a_jump_through_a_slot_of_the_frame_has_unknown_targets() {
        let unresolved = |code: &[u8]| {
            let image = FlatImage {
                base: 0x9000,
                bytes: vec![0; 64],
            };
            let swept = sweep(code, TEXT_VA, 64, &no_seeds());
            resolve_jump_tables(&swept, &no_seeds(), &region(code), &image, &[]).unresolved
        };
        // jmp qword ptr [rsp+0x30], jmp qword ptr [rbp-8]: where clang keeps the target of
        // a `switch` that it looked up in front of a loop. The jump goes to the cases.
        assert_eq!(unresolved(&[0xFF, 0x64, 0x24, 0x30, RET]), vec![TEXT_VA]);
        assert_eq!(unresolved(&[0xFF, 0x65, 0xF8, RET]), vec![TEXT_VA]);
        // jmp qword ptr [rax+0x18]: a call through a pointer of an object that the
        // function does not come back from. It goes to a function.
        assert_eq!(unresolved(&[0xFF, 0x60, 0x18, RET]), vec![]);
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
        let jt = resolve_jump_tables(&swept, &no_seeds(), &region(&code), &image, &[]);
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
        let jt = resolve_jump_tables(&swept, &no_seeds(), &region(&code), &image, &[]);
        assert!(jt.unresolved.is_empty());
        assert!(jt.targets.is_empty());
    }

    /// Where the tests of the walk back from a jump have their table.
    const TABLE: u64 = 0x2000;
    /// Where those with a lot of code have it.
    const FAR: u64 = 0x10_0000;

    /// Code for those tests, put together piece by piece.
    #[derive(Default)]
    struct Asm(Vec<u8>);

    impl Asm {
        /// The address that the next instruction gets.
        fn here(&self) -> u64 {
            TEXT_VA + self.0.len() as u64
        }

        fn then(mut self, bytes: &[u8]) -> Self {
            self.0.extend_from_slice(bytes);
            self
        }

        /// `lea register, [rip + to]`, the register by its number (0 is `rax`, 1 `rcx`,
        /// 2 `rdx`, 3 `rbx`, 5 `rbp`, 6 `rsi`, 11 `r11`).
        fn lea(mut self, register: u8, to: u64) -> Self {
            let distance = (to as i64 - (self.here() as i64 + 7)) as i32;
            self.0.extend_from_slice(&[
                0x48 | (register >> 3) << 2,
                0x8D,
                0x05 | (register & 7) << 3,
            ]);
            self.0.extend_from_slice(&distance.to_le_bytes());
            self
        }

        /// An instruction of `bytes` and four more that say how far `to` is from its end:
        /// `48 63 05` is `movsxd rax, [rip + to]`, `48 8B 05` is `mov rax, [rip + to]`.
        fn rip(mut self, bytes: &[u8], to: u64) -> Self {
            let distance = (to as i64 - (self.here() as i64 + bytes.len() as i64 + 4)) as i32;
            self.0.extend_from_slice(bytes);
            self.0.extend_from_slice(&distance.to_le_bytes());
            self
        }

        /// A jump of two bytes to `to`: `opcode` 0xEB for one that is always taken, 0x74
        /// for `je`, 0xE2 for `loop`.
        fn jump(mut self, opcode: u8, to: u64) -> Self {
            let distance = i8::try_from(to as i64 - (self.here() as i64 + 2)).expect("near");
            self.0.extend_from_slice(&[opcode, distance as u8]);
            self
        }

        /// Three cases of eight bytes each behind the code so far, and where they are.
        fn cases(mut self) -> (Vec<u8>, Vec<u64>) {
            let mut cases = Vec::new();
            for _ in 0..3 {
                cases.push(self.here());
                self.0
                    .extend_from_slice(&[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3]);
            }
            (self.0, cases)
        }
    }

    /// What a table holds for `targets`.
    #[derive(Clone, Copy, Debug)]
    enum Entries {
        /// Offsets of four bytes from the table.
        Offsets,
        /// Offsets of eight bytes from the table.
        WideOffsets,
        /// Addresses of eight bytes.
        Addresses,
        /// Addresses of four bytes.
        ShortAddresses,
    }

    impl Entries {
        /// The table at [`TABLE`] for `targets`, and a zero behind them.
        fn of(self, targets: &[u64]) -> Vec<u8> {
            self.at(TABLE, targets)
        }

        /// The table at `table` for `targets`, and a zero behind them.
        fn at(self, table: u64, targets: &[u64]) -> Vec<u8> {
            let offset = |&target: &u64| target.wrapping_sub(table);
            match self {
                Entries::Offsets => targets
                    .iter()
                    .map(|target| offset(target) as u32)
                    .chain([0])
                    .flat_map(u32::to_le_bytes)
                    .collect(),
                Entries::WideOffsets => targets
                    .iter()
                    .map(offset)
                    .chain([0])
                    .flat_map(u64::to_le_bytes)
                    .collect(),
                Entries::Addresses => targets
                    .iter()
                    .copied()
                    .chain([0])
                    .flat_map(u64::to_le_bytes)
                    .collect(),
                Entries::ShortAddresses => targets
                    .iter()
                    .map(|&target| target as u32)
                    .chain([0])
                    .flat_map(u32::to_le_bytes)
                    .collect(),
            }
        }
    }

    /// What the resolver makes of `code`, with `data` at [`TABLE`] and the text entered
    /// from elsewhere at `entered`.
    fn resolved(code: &[u8], data: &[u8], entered: &[u64]) -> JumpTables {
        resolved_at(TABLE, code, data, entered)
    }

    /// The same with the data at `table`.
    fn resolved_at(table: u64, code: &[u8], data: &[u8], entered: &[u64]) -> JumpTables {
        let image = FlatImage {
            base: table,
            bytes: data.to_vec(),
        };
        let entered: BTreeSet<u64> = entered.iter().copied().collect();
        let swept = sweep(code, TEXT_VA, 64, &entered);
        resolve_jump_tables(&swept, &entered, &region(code), &image, &[])
    }

    /// The address that the tables of [`offsets_from_a_base`] count from. It lies in
    /// front of the text, as the base of a PE image does.
    const BASE: u64 = 0x400;

    /// `lea rdx, [rip + BASE]` at the start of the text, `load`, `add rcx, rdx; jmp rcx`
    /// and three places for the jump to go to. Returns the code, where the jump stands,
    /// and the three places.
    fn offsets_from_a_base(load: &[u8]) -> (Vec<u8>, u64, [u64; 3]) {
        let mut code = vec![0x48, 0x8D, 0x15];
        code.extend_from_slice(&((BASE as i64 - (TEXT_VA as i64 + 7)) as i32).to_le_bytes());
        code.extend_from_slice(load);
        code.extend_from_slice(&[0x48, 0x01, 0xD1]); // add rcx, rdx
        let jump = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0xFF, 0xE1]); // jmp rcx
        let first = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0x90, 0x90, 0xC3]);
        (code, jump, [first, first + 1, first + 2])
    }

    /// `mov ecx, [rdx + rax*4 + at - BASE]`: an entry of the table at `at`, read through
    /// the register that holds [`BASE`].
    fn load_through_the_base(at: u64) -> Vec<u8> {
        let mut load = vec![0x8B, 0x8C, 0x82];
        load.extend_from_slice(&((at - BASE) as u32).to_le_bytes());
        load
    }

    /// The offsets of `places` from [`BASE`], and behind them a word that is none.
    fn offsets_of(places: &[u64]) -> Vec<u8> {
        places
            .iter()
            .map(|place| (place - BASE) as u32)
            .chain([0])
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    /// What the resolver makes of `code` with `image`, the text entered nowhere.
    fn resolved_in(code: &[u8], image: &dyn ImageView) -> JumpTables {
        let swept = sweep(code, TEXT_VA, 64, &BTreeSet::new());
        resolve_jump_tables(&swept, &BTreeSet::new(), &region(code), image, &[])
    }

    /// A table of offsets from the address that the image says its tables count from (a
    /// 64-bit PE image: from where it is loaded) is the table of a jump like any other,
    /// if the register that the entry is added to holds that address.
    #[test]
    fn a_table_of_offsets_from_the_base_of_the_image_is_read() {
        let (code, jump, cases) = offsets_from_a_base(&load_through_the_base(TABLE));
        let image = |from: u64| BasedImage {
            image: FlatImage {
                base: TABLE,
                bytes: offsets_of(&cases),
            },
            from,
        };
        let jt = resolved_in(&code, &image(BASE));
        assert!(jt.unresolved.is_empty(), "{:x?}", jt.unresolved);
        assert_eq!(jt.based, vec![jump]);
        assert_eq!(jt.targets, cases.into_iter().collect());

        // An image that names no such address has no such table.
        let jt = resolved_in(&code, &image(BASE).image);
        assert_eq!(jt.unresolved, vec![jump]);
        assert!(jt.based.is_empty() && jt.targets.is_empty());

        // And an address that the image does not name is none to count from: no compiler
        // makes such a table, so nothing says that this is one.
        let jt = resolved_in(&code, &image(BASE + 8));
        assert_eq!(jt.unresolved, vec![jump]);
        assert!(jt.based.is_empty() && jt.targets.is_empty());
    }

    /// Such a table in the text is not for the walk to read. The sweep took its words for
    /// instructions, and an entry that names what looks like none would end it too early:
    /// the format knows what its compiler puts into the text, and keeps clear of it.
    #[test]
    fn a_table_of_offsets_from_the_base_that_lies_in_the_text_is_left_to_the_format() {
        let (mut code, jump, cases) = offsets_from_a_base(&[0; 7]);
        let table = TEXT_VA + code.len() as u64;
        code[7..14].copy_from_slice(&load_through_the_base(table));
        code.extend_from_slice(&offsets_of(&cases));
        let image = BasedImage {
            image: FlatImage {
                base: TEXT_VA,
                bytes: code.clone(),
            },
            from: BASE,
        };
        let jt = resolved_in(&code, &image);
        assert_eq!(jt.unresolved, vec![jump]);
        assert!(jt.based.is_empty() && jt.targets.is_empty() && jt.in_text.is_empty());
    }

    /// A word that is read without an index, anywhere but at the address it is added to,
    /// is a variable for all that the file says. What the program jumps to through it
    /// need not be what the file holds there.
    #[test]
    fn a_word_read_without_an_index_is_no_table_of_offsets_from_the_base() {
        let mut load = vec![0x8B, 0x0D]; // mov ecx, [rip + TABLE]
        load.extend_from_slice(&((TABLE as i64 - (TEXT_VA as i64 + 13)) as i32).to_le_bytes());
        let (code, jump, cases) = offsets_from_a_base(&load);
        let image = BasedImage {
            image: FlatImage {
                base: TABLE,
                bytes: offsets_of(&cases),
            },
            from: BASE,
        };
        let jt = resolved_in(&code, &image);
        assert_eq!(jt.unresolved, vec![jump]);
        assert!(jt.based.is_empty() && jt.targets.is_empty());
    }

    /// Two tables, each read on its own way to one `add` and one jump: the jump is made
    /// from either, and neither is its table. (Only the first is read in the instructions
    /// that stand in front of the jump.)
    #[test]
    fn a_jump_that_two_tables_of_offsets_from_the_base_lead_to_has_no_table() {
        let second = TABLE + 0x40;
        let mut code = vec![0x48, 0x8D, 0x15]; // lea rdx, [rip + BASE]
        code.extend_from_slice(&((BASE as i64 - (TEXT_VA as i64 + 7)) as i32).to_le_bytes());
        code.extend_from_slice(&[0x85, 0xFF, 0x75, 0x12]); // test edi, edi; jne other
        code.extend_from_slice(&load_through_the_base(TABLE));
        let tail = code.len();
        code.extend_from_slice(&[0x48, 0x01, 0xD1]); // tail: add rcx, rdx
        let jump = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0xFF, 0xE1]); // jmp rcx
        let first = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0x90, 0x90, 0xC3, 0x90, 0x90, 0xC3]);
        assert_eq!(code.len(), 0x1D, "where `jne other` goes");
        code.extend_from_slice(&load_through_the_base(second)); // other:
        let back = tail as i64 - (code.len() as i64 + 2);
        code.extend_from_slice(&[0xEB, back as i8 as u8]); // jmp tail

        let mut data = offsets_of(&[first, first + 1, first + 2]);
        data.resize((second - TABLE) as usize, 0);
        data.extend_from_slice(&offsets_of(&[first + 3, first + 4, first + 5]));
        let image = BasedImage {
            image: FlatImage {
                base: TABLE,
                bytes: data,
            },
            from: BASE,
        };
        let jt = resolved_in(&code, &image);
        assert_eq!(jt.unresolved, vec![jump]);
        assert!(jt.based.is_empty() && jt.targets.is_empty());
    }

    /// What the code reads through an address of the text that it took: where, and what
    /// is none.
    #[test]
    fn the_places_that_are_read_through_an_address_of_the_text() {
        // `lea rdx, [rip + X]` at the start of the text, where X is the text's byte 0x40.
        let lea = |to: u64| {
            let mut bytes = vec![0x48, 0x8D, 0x15];
            bytes.extend_from_slice(&((TEXT_VA + to) as i32 - (TEXT_VA as i32 + 7)).to_le_bytes());
            bytes
        };
        let places = |code: &[u8], absolute: bool| -> Vec<u64> {
            let mut code = code.to_vec();
            code.resize(0x60, 0x90);
            let swept = sweep(&code, TEXT_VA, 64, &no_seeds());
            read_through_an_address(&swept.instructions, &region(&code), absolute)
                .into_iter()
                .map(|place| place - TEXT_VA)
                .collect()
        };
        let then = |rest: &[u8]| [&lea(0x40)[..], rest].concat();
        // mov eax, [rdx + rax*4]; ret
        assert_eq!(places(&then(&[0x8B, 0x04, 0x82, RET]), false), [0x40]);
        // mov rax, [rdx + 8]; ret: from the displacement on
        assert_eq!(places(&then(&[0x48, 0x8B, 0x42, 0x08, RET]), false), [0x48]);
        // mov eax, [rax + rdx]; ret: the address is the index
        assert_eq!(places(&then(&[0x8B, 0x04, 0x10, RET]), false), [0x40]);
        // nop word [rax + rax]; mov eax, [rdx]; ret: other instructions in between
        let between = [0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00, 0x8B, 0x02, RET];
        assert_eq!(places(&then(&between), false), [0x40]);

        // The address is handed on, called, or put aside: that of a function.
        // mov [rdi], rdx; ret
        assert!(places(&then(&[0x48, 0x89, 0x17, RET]), false).is_empty());
        // call rdx; mov eax, [rdx]; ret
        assert!(places(&then(&[0xFF, 0xD2, 0x8B, 0x02, RET]), false).is_empty());
        // mov rdx, rsi; mov eax, [rdx]; ret
        assert!(places(&then(&[0x48, 0x89, 0xF2, 0x8B, 0x02, RET]), false).is_empty());
        // nop dword [rdx]; ret: a long `nop` reads nothing
        assert!(places(&then(&[0x0F, 0x1F, 0x02, RET]), false).is_empty());
        // The address of something that is not in the text.
        let elsewhere = [&lea(0x4000)[..], &[0x8B, 0x04, 0x82, RET]].concat();
        assert!(places(&elsewhere, false).is_empty());

        // A number is an address only in a file that is loaded where it says.
        // mov edx, TEXT_VA + 0x40; mov eax, [rdx + rax*4]; ret
        let mut number = vec![0xBA];
        number.extend_from_slice(&((TEXT_VA + 0x40) as u32).to_le_bytes());
        number.extend_from_slice(&[0x8B, 0x04, 0x82, RET]);
        assert_eq!(places(&number, true), [0x40]);
        assert!(places(&number, false).is_empty());
        // mov eax, [rax*4 + TEXT_VA + 0x40]; ret
        let mut stated = vec![0x8B, 0x04, 0x85];
        stated.extend_from_slice(&((TEXT_VA + 0x40) as u32).to_le_bytes());
        stated.push(RET);
        assert_eq!(places(&stated, true), [0x40]);
        assert!(places(&stated, false).is_empty());
        // What is none: a register that points at a large object, with a displacement
        // that happens to be an address of the text (the heap of a Go program is read
        // so), the stack, an address that is only computed, a long `nop`, the thread's
        // block, and what is read at an address alone or relative to the instruction
        // (which [`read_as_data`] knows).
        let at = |opcode: &[u8]| {
            let mut bytes = opcode.to_vec();
            bytes.extend_from_slice(&((TEXT_VA + 0x40) as u32).to_le_bytes());
            bytes.push(RET);
            bytes
        };
        // movzx eax, byte [rdi + TEXT_VA + 0x40]
        assert!(places(&at(&[0x0F, 0xB6, 0x87]), true).is_empty());
        // mov eax, [rdi + rax*4 + TEXT_VA + 0x40]: the same with an index
        assert!(places(&at(&[0x8B, 0x84, 0x87]), true).is_empty());
        // mov eax, [rsp + TEXT_VA + 0x40]
        assert!(places(&at(&[0x8B, 0x84, 0x24]), true).is_empty());
        // mov eax, [rax*4 + 0x70000000]; ret: a table that is not in the text
        let elsewhere = [0x8B, 0x04, 0x85, 0, 0, 0, 0x70, RET];
        assert!(places(&elsewhere, true).is_empty());
        // mov eax, [rdx + 0x100000]; ret: far behind the address that was taken
        let far = then(&[0x8B, 0x82, 0, 0, 0x10, 0, RET]);
        assert!(places(&far, false).is_empty());
        // lea eax, [rax*4 + TEXT_VA + 0x40]
        assert!(places(&at(&[0x8D, 0x04, 0x85]), true).is_empty());
        // nop dword [rax*4 + TEXT_VA + 0x40]
        assert!(places(&at(&[0x0F, 0x1F, 0x04, 0x85]), true).is_empty());
        // mov eax, fs:[rax*4 + TEXT_VA + 0x40]
        assert!(places(&at(&[0x64, 0x8B, 0x04, 0x85]), true).is_empty());
        // mov eax, [rip + 0x3a]: the text's byte 0x40
        assert!(places(&[0x8B, 0x05, 0x3A, 0, 0, 0, RET], true).is_empty());
        // mov eax, [TEXT_VA + 0x40]: a read at an address alone
        assert!(places(&at(&[0x8B, 0x04, 0x25]), true).is_empty());

        // The register is given another value by an instruction that is no `mov`, and
        // what is read through it then is read through something else.
        // imul rdx, [rsp], 0x48; mov eax, [rsi + rdx]; ret
        let other = [0x48, 0x6B, 0x14, 0x24, 0x48, 0x8B, 0x04, 0x16, RET];
        assert!(places(&then(&other), false).is_empty());
        // xor edx, edx; mov eax, [rsi + rdx]; ret
        assert!(places(&then(&[0x31, 0xD2, 0x8B, 0x04, 0x16, RET]), false).is_empty());
        // add rdx, 8; mov eax, [rdx]; ret: still made from the address
        assert_eq!(
            places(&then(&[0x48, 0x83, 0xC2, 0x08, 0x8B, 0x02, RET]), false),
            [0x40]
        );

        // The read has to follow in a row. Here a byte that is no instruction stands
        // between (`06`), and the sweep goes on behind it at a known entry.
        let mut broken = then(&[0x06, 0x8B, 0x02, RET]);
        broken.resize(0x60, 0x90);
        let swept = sweep(&broken, TEXT_VA, 64, &[TEXT_VA + 8].into());
        assert!(swept.is_instruction_start(TEXT_VA + 8) && !swept.gaps.is_empty());
        let found = read_through_an_address(&swept.instructions, &region(&broken), false);
        assert!(found.is_empty(), "{found:x?}");
    }

    /// The `lea` before this jump names a table, and the jump is made from another one:
    /// its entry is read through `rcx`, which nothing here sets. When every `lea` near a
    /// jump counted, the one word at 0x2000 that names an instruction made the jump count
    /// as resolved, and none of the places it really goes to was known.
    #[test]
    fn a_table_that_the_jump_is_not_made_from_resolves_nothing() {
        let code = [
            0x48, 0x8D, 0x05, 0xF9, 0x0F, 0x00, 0x00, // lea rax, [rip+0xff9]: 0x2000
            0x48, 0x63, 0x04, 0x91, // movsxd rax, dword ptr [rcx+rdx*4]
            0x48, 0x01, 0xC8, // add rax, rcx
            0xFF, 0xE0, // jmp rax
            0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3,
        ];
        let jt = resolved(&code, &0x1010u64.to_le_bytes(), &[]);
        assert_eq!(jt.unresolved, vec![TEXT_VA + 14]);
        assert!(jt.targets.is_empty(), "{:x?}", jt.targets);
    }

    /// The ways compilers and hand-written code get from a table to a jump.
    #[test]
    fn the_table_is_the_one_that_the_jump_is_made_from() {
        use Entries::*;
        let asm = Asm::default;
        let shapes: Vec<(&str, Asm, Entries)> = vec![
            (
                "GCC: lea rdx; movsxd rax, [rdx+rax*4]; add rax, rdx; jmp rax",
                asm()
                    .lea(2, TABLE)
                    .then(&[0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xD0, 0xFF, 0xE0]),
                Offsets,
            ),
            (
                "Clang -O0: lea rax; movsxd rcx, [rax+rcx*4]; add rax, rcx; jmp rax",
                asm()
                    .lea(0, TABLE)
                    .then(&[0x48, 0x63, 0x0C, 0x88, 0x48, 0x01, 0xC8, 0xFF, 0xE0]),
                Offsets,
            ),
            (
                "Clang: lea rdx; movsxd rcx, [rdx+rcx*4]; add rcx, rdx; xor r13d, r13d; jmp rcx",
                asm().lea(2, TABLE).then(&[
                    0x48, 0x63, 0x0C, 0x8A, 0x48, 0x01, 0xD1, 0x45, 0x31, 0xED, 0xFF, 0xE1,
                ]),
                Offsets,
            ),
            (
                "lea rdx; mov rcx, rdx; movsxd rax, [rcx+rax*4]; add rax, rdx; jmp rax",
                asm().lea(2, TABLE).then(&[
                    0x48, 0x89, 0xD1, 0x48, 0x63, 0x04, 0x81, 0x48, 0x01, 0xD0, 0xFF, 0xE0,
                ]),
                Offsets,
            ),
            (
                "glibc: lea r11; movsxd rdx, [r11+rdx*4]; lea rdx, [r11+rdx]; jmp rdx",
                asm()
                    .lea(11, TABLE)
                    .then(&[0x49, 0x63, 0x14, 0x93, 0x49, 0x8D, 0x14, 0x13, 0xFF, 0xE2]),
                Offsets,
            ),
            (
                "GCC -O0: lea rdx, [rax*4]; lea rax; mov eax, [rdx+rax]; cdqe; lea rdx; \
                 add rax, rdx; jmp rax",
                asm()
                    .then(&[0x48, 0x8D, 0x14, 0x85, 0, 0, 0, 0])
                    .lea(0, TABLE)
                    .then(&[0x8B, 0x04, 0x02, 0x48, 0x98])
                    .lea(2, TABLE)
                    .then(&[0x48, 0x01, 0xD0, 0xFF, 0xE0]),
                Offsets,
            ),
            (
                "the same with the registers the other way round: mov eax, [rax+rdx]",
                asm()
                    .then(&[0x48, 0x8D, 0x14, 0x85, 0, 0, 0, 0])
                    .lea(0, TABLE)
                    .then(&[0x8B, 0x04, 0x10, 0x48, 0x98])
                    .lea(2, TABLE)
                    .then(&[0x48, 0x01, 0xD0, 0xFF, 0xE0]),
                Offsets,
            ),
            (
                "lea rdx; mov eax, [rdx+rax*4]; movsxd rax, eax; add rax, rdx; jmp rax",
                asm().lea(2, TABLE).then(&[
                    0x8B, 0x04, 0x82, 0x48, 0x63, 0xC0, 0x48, 0x01, 0xD0, 0xFF, 0xE0,
                ]),
                Offsets,
            ),
            (
                "GCC, large model: lea rdx; add rdx, [rdx+rcx*8]; jmp rdx",
                asm()
                    .lea(2, TABLE)
                    .then(&[0x48, 0x03, 0x14, 0xCA, 0xFF, 0xE2]),
                WideOffsets,
            ),
            (
                "GCC, large model: lea rbp; mov rdx, [rbp+rax*8]; add rdx, rbp; jmp rdx",
                asm()
                    .lea(5, TABLE)
                    .then(&[0x48, 0x8B, 0x54, 0xC5, 0x00, 0x48, 0x01, 0xEA, 0xFF, 0xE2]),
                WideOffsets,
            ),
            (
                "Clang -O0, not position independent: mov rax, [rax*8+0x2000]; jmp rax",
                asm().then(&[0x48, 0x8B, 0x04, 0xC5, 0x00, 0x20, 0x00, 0x00, 0xFF, 0xE0]),
                Addresses,
            ),
            (
                "lea rdx; mov rax, [rdx+rax*8]; jmp rax",
                asm()
                    .lea(2, TABLE)
                    .then(&[0x48, 0x8B, 0x04, 0xC2, 0xFF, 0xE0]),
                Addresses,
            ),
            (
                "Go: lea rdx; jmp [rdx+rax*8]",
                asm().lea(2, TABLE).then(&[0xFF, 0x24, 0xC2]),
                Addresses,
            ),
            (
                "mov eax, [rax*4+0x2000]; mov ecx, eax; jmp rcx",
                asm().then(&[
                    0x8B, 0x04, 0x85, 0x00, 0x20, 0x00, 0x00, 0x89, 0xC1, 0xFF, 0xE1,
                ]),
                ShortAddresses,
            ),
            (
                "an index that the compiler knew: movsxd rax, [rip+table]; lea rcx; \
                 add rax, rcx; jmp rax",
                asm()
                    .rip(&[0x48, 0x63, 0x05], TABLE)
                    .lea(1, TABLE)
                    .then(&[0x48, 0x01, 0xC8, 0xFF, 0xE0]),
                Offsets,
            ),
        ];
        for (shape, asm, entries) in shapes {
            let (code, cases) = asm.cases();
            let jt = resolved(&code, &entries.of(&cases), &[]);
            assert!(jt.unresolved.is_empty(), "{shape}: {:x?}", jt.unresolved);
            assert_eq!(
                jt.targets.iter().copied().collect::<Vec<_>>(),
                cases,
                "{shape}"
            );
        }
    }

    /// Each of these has a table at 0x2000 that names its three cases, and a `lea` that
    /// takes the address of it right before the jump. None of the jumps is known to be
    /// made from that table, and every one of them counted as resolved by it.
    #[test]
    fn a_jump_is_not_resolved_by_a_table_it_need_not_be_made_from() {
        use Entries::*;
        let asm = Asm::default;
        // movsxd rax, [rdx+rax*4]; add rax, rdx; jmp rax
        let through_rdx = [0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xD0, 0xFF, 0xE0];
        let shapes: Vec<(&str, Asm, Entries, Vec<u64>)> = vec![
            (
                "the register is given another value: mov rdx, [rsp+8]",
                asm()
                    .lea(2, TABLE)
                    .then(&[0x48, 0x8B, 0x54, 0x24, 0x08])
                    .then(&through_rdx),
                Offsets,
                vec![],
            ),
            (
                "the file says that the text is entered behind the lea",
                asm().lea(2, TABLE).then(&through_rdx),
                Offsets,
                vec![TEXT_VA + 7],
            ),
            (
                "an endbr64 behind the lea: a place that is jumped to from anywhere",
                asm()
                    .lea(2, TABLE)
                    .then(&[0xF3, 0x0F, 0x1E, 0xFA])
                    .then(&through_rdx),
                Offsets,
                vec![],
            ),
            (
                "what follows the lea is called: ret; call +7 in front of it",
                asm()
                    .then(&[0xC3, 0xE8, 0x07, 0x00, 0x00, 0x00])
                    .lea(2, TABLE)
                    .then(&through_rdx),
                Offsets,
                vec![],
            ),
            (
                "a call between, and a register that a callee may change: \
                 lea rsi; call [rsp+8]; movsxd rax, [rsi+rax*4]; add rax, rsi; jmp rax",
                asm().lea(6, TABLE).then(&[
                    0xFF, 0x54, 0x24, 0x08, 0x48, 0x63, 0x04, 0x86, 0x48, 0x01, 0xF0, 0xFF, 0xE0,
                ]),
                Offsets,
                vec![],
            ),
            (
                "the lea is behind a ret, and nothing leads to what follows it",
                asm()
                    .then(&[0xC3])
                    .lea(2, TABLE)
                    .then(&[0xC3])
                    .then(&through_rdx),
                Offsets,
                vec![],
            ),
            (
                "a pointer that is read, not an entry: lea rdx; mov rax, [rdx]; jmp rax",
                asm().lea(2, TABLE).then(&[0x48, 0x8B, 0x02, 0xFF, 0xE0]),
                Addresses,
                vec![],
            ),
            (
                "a pointer at a fixed place: mov rax, [rip+table]; jmp rax",
                asm().rip(&[0x48, 0x8B, 0x05], TABLE).then(&[0xFF, 0xE0]),
                Addresses,
                vec![],
            ),
            (
                "offsets that are not extended with their sign: \
                 lea rdx; mov eax, [rdx+rax*4]; add rax, rdx; jmp rax",
                asm()
                    .lea(2, TABLE)
                    .then(&[0x8B, 0x04, 0x82, 0x48, 0x01, 0xD0, 0xFF, 0xE0]),
                Offsets,
                vec![],
            ),
            (
                "eight bytes read at an index that counts in fours: \
                 lea rdx; mov rax, [rdx+rax*4]; jmp rax",
                asm()
                    .lea(2, TABLE)
                    .then(&[0x48, 0x8B, 0x04, 0x82, 0xFF, 0xE0]),
                Addresses,
                vec![],
            ),
            (
                "the same with the table named outright: mov rax, [rax*4+0x2000]; jmp rax",
                asm().then(&[0x48, 0x8B, 0x04, 0x85, 0x00, 0x20, 0x00, 0x00, 0xFF, 0xE0]),
                Addresses,
                vec![],
            ),
            (
                "a table of the thread: mov rax, fs:[rax*8+0x2000]; jmp rax",
                asm().then(&[
                    0x64, 0x48, 0x8B, 0x04, 0xC5, 0x00, 0x20, 0x00, 0x00, 0xFF, 0xE0,
                ]),
                Addresses,
                vec![],
            ),
            (
                "the jump reads through a register with another value: \
                 lea rdx; mov rdx, [rsp+8]; jmp [rdx+rax*8]",
                asm()
                    .lea(2, TABLE)
                    .then(&[0x48, 0x8B, 0x54, 0x24, 0x08, 0xFF, 0x24, 0xC2]),
                Addresses,
                vec![],
            ),
            (
                "the address has gone through more instructions than are followed: \
                 six copies of it",
                asm().lea(2, TABLE).then(&[
                    0x48, 0x89, 0xD6, 0x48, 0x89, 0xF7, 0x49, 0x89, 0xF8, 0x4D, 0x89, 0xC1, 0x4D,
                    0x89, 0xCA, 0x4D, 0x89, 0xD3, // mov rsi, rdx; .. mov r11, r10
                    0x49, 0x63, 0x04, 0x83, 0x4C, 0x01, 0xD8, 0xFF, 0xE0,
                ]),
                Offsets,
                vec![],
            ),
        ];
        for (shape, asm, entries, entered) in shapes {
            let (code, cases) = asm.cases();
            let jt = resolved(&code, &entries.of(&cases), &entered);
            assert!(jt.targets.is_empty(), "{shape}: {:x?}", jt.targets);
            assert_eq!(jt.unresolved.len(), 1, "{shape}: {:x?}", jt.unresolved);
        }
        // Offsets that are added to another address than that of their table (MSVC has
        // them from the start of the image): lea rdx; movsxd rcx, [rdx+rax*4+0x40];
        // add rcx, rdx; jmp rcx. Read as offsets from the table, they would name the cases.
        let (code, cases) = asm()
            .lea(2, TABLE)
            .then(&[0x48, 0x63, 0x4C, 0x82, 0x40, 0x48, 0x01, 0xD1, 0xFF, 0xE1])
            .cases();
        let mut data = vec![0; 0x40];
        data.extend(Offsets.at(TABLE + 0x40, &cases));
        let jt = resolved(&code, &data, &[]);
        assert!(jt.targets.is_empty(), "{:x?}", jt.targets);
        assert_eq!(jt.unresolved.len(), 1);
        // Five copies are followed.
        let (code, cases) = asm()
            .lea(2, TABLE)
            .then(&[
                0x48, 0x89, 0xD6, 0x48, 0x89, 0xF7, 0x49, 0x89, 0xF8, 0x4D, 0x89, 0xC1, 0x4D, 0x89,
                0xCA, // mov rsi, rdx; .. mov r10, r9
                0x49, 0x63, 0x04, 0x82, 0x4C, 0x01, 0xD0, 0xFF, 0xE0,
            ])
            .cases();
        let jt = resolved(&code, &Offsets.of(&cases), &[]);
        assert!(jt.unresolved.is_empty(), "{:x?}", jt.unresolved);
    }

    /// A loop that jumps through a table every time round has the address of the table
    /// taken once, in front of it. The way back from the jump to that `lea` goes through
    /// the head of the loop, which the cases jump back to, and the cases themselves have
    /// no way in that the instructions show: they are come to through the table.
    #[test]
    fn a_table_that_is_named_in_front_of_a_loop_is_found() {
        /// `lea register, table`, the loop, and what `in_a_case` puts into the second of
        /// its three cases.
        fn the_loop(register: u8, in_a_case: &[u8], head_is: &[u8]) -> (Vec<u8>, Vec<u64>) {
            let through = match register {
                6 => [0x48, 0x63, 0x04, 0x86, 0x48, 0x01, 0xF0], // [rsi+rax*4], add rax, rsi
                3 => [0x48, 0x63, 0x04, 0x83, 0x48, 0x01, 0xD8], // [rbx+rax*4], add rax, rbx
                1 => [0x48, 0x63, 0x04, 0x81, 0x48, 0x01, 0xC8], // [rcx+rax*4], add rax, rcx
                _ => unreachable!(),
            };
            let asm = Asm::default().lea(register, TABLE);
            let head = asm.here();
            // movzx eax, byte ptr [rdi]; and eax, 7; movsxd rax, [..]; add rax, ..; jmp rax
            let asm = asm
                .then(head_is)
                .then(&[0x0F, 0xB6, 0x07, 0x83, 0xE0, 0x07])
                .then(&through)
                .then(&[0xFF, 0xE0]);
            let first = asm.here();
            let asm = asm.then(&[0x48, 0xFF, 0xC7]).jump(0xEB, head); // inc rdi; jmp head
            let second = asm.here();
            // In the loop that counts with `rcx`, this case goes back with `loop`.
            let back = if register == 1 { 0xE2 } else { 0xEB };
            let asm = asm.then(in_a_case).jump(back, head);
            let third = asm.here();
            (asm.then(&[0xC3]).0, vec![first, second, third])
        }
        let resolves = |code: &[u8], cases: &[u64]| {
            let jt = resolved(code, &Entries::Offsets.of(cases), &[]);
            let all = jt.targets.iter().copied().collect::<Vec<_>>() == cases;
            assert_eq!(all, jt.unresolved.is_empty(), "{:x?}", jt.targets);
            all
        };
        // GCC keeps the address in a register that a callee may change, in a loop that
        // calls nothing.
        let (code, cases) = the_loop(6, &[0x90], &[]);
        assert!(resolves(&code, &cases));
        // A call in one of the cases, which may change that register. The address of the
        // table reaches the jump as well, so the call is taken for one that leaves the
        // register alone or does not come back (`set_by`).
        let (code, cases) = the_loop(6, &[0xFF, 0x54, 0x24, 0x08], &[]);
        assert!(resolves(&code, &cases));
        // A register that every callee hands back as it got it.
        let (code, cases) = the_loop(3, &[0xFF, 0x54, 0x24, 0x08], &[]);
        assert!(resolves(&code, &cases));
        // The head of the loop is a place that anything may jump to.
        let (code, cases) = the_loop(6, &[0x90], &[0xF3, 0x0F, 0x1E, 0xFA]);
        assert!(!resolves(&code, &cases));
        // The jump back changes the register itself: `loop` counts `rcx` down.
        let (code, cases) = the_loop(1, &[0x90], &[]);
        assert!(!resolves(&code, &cases));
    }

    /// Two ways lead to the jump, and each of them names a table of its own.
    #[test]
    fn two_tables_on_two_ways_to_a_jump_resolve_nothing() {
        // test edi, edi; je other; lea rdx, TABLE; jmp both; other: lea rdx, TABLE + 0x40;
        // both: movsxd rax, [rdx+rax*4]; add rax, rdx; jmp rax
        let asm = Asm::default().then(&[0x85, 0xFF]);
        let other = asm.here() + 2 + 7 + 2;
        let both = other + 7;
        let (code, cases) = asm
            .jump(0x74, other)
            .lea(2, TABLE)
            .jump(0xEB, both)
            .lea(2, TABLE + 0x40)
            .then(&[0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xD0, 0xFF, 0xE0])
            .cases();
        let mut data = Entries::Offsets.of(&cases);
        data.resize(0x40, 0);
        let second: Vec<u8> = cases
            .iter()
            .map(|&case| (case.wrapping_sub(TABLE + 0x40)) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        data.extend(second);
        data.extend([0; 8]);
        let jt = resolved(&code, &data, &[]);
        assert!(jt.targets.is_empty(), "{:x?}", jt.targets);
        assert_eq!(jt.unresolved, vec![both + 7]);

        // The same table on both ways: a compiler takes the address again where the
        // register was used for something else in between.
        let (code, cases) = Asm::default()
            .then(&[0x85, 0xFF])
            .jump(0x74, other)
            .lea(2, TABLE)
            .jump(0xEB, both)
            .lea(2, TABLE)
            .then(&[0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xD0, 0xFF, 0xE0])
            .cases();
        let jt = resolved(&code, &Entries::Offsets.of(&cases), &[]);
        assert!(jt.unresolved.is_empty(), "{:x?}", jt.unresolved);
        assert_eq!(jt.targets.iter().copied().collect::<Vec<_>>(), cases);

        // Two instructions that read an entry of the same table, and one jump for both
        // (the interpreter of CPython starts like this): test edi, edi; je other;
        // mov rax, [rax*8+0x2000]; jmp both; other: mov rax, [rax*8+..]; both: jmp rax
        let of = |second: u8| {
            let asm = Asm::default().then(&[0x85, 0xFF]);
            let other = asm.here() + 2 + 8 + 2;
            asm.jump(0x74, other)
                .then(&[0x48, 0x8B, 0x04, 0xC5, 0x00, 0x20, 0x00, 0x00])
                .jump(0xEB, other + 8)
                .then(&[0x48, 0x8B, 0x04, 0xC5, second, 0x20, 0x00, 0x00, 0xFF, 0xE0])
                .cases()
        };
        let (code, cases) = of(0x00);
        let jt = resolved(&code, &Entries::Addresses.of(&cases), &[]);
        assert!(jt.unresolved.is_empty(), "{:x?}", jt.unresolved);
        assert_eq!(jt.targets.iter().copied().collect::<Vec<_>>(), cases);
        // On the other way a call stands in front of the jump: what it left in the
        // register is anything, and no address of a table says otherwise.
        let asm = Asm::default().then(&[0x85, 0xFF]);
        let other = asm.here() + 2 + 8 + 2;
        let (code, cases) = asm
            .jump(0x74, other)
            .then(&[0x48, 0x8B, 0x04, 0xC5, 0x00, 0x20, 0x00, 0x00])
            .jump(0xEB, other + 4)
            .then(&[0xFF, 0x54, 0x24, 0x08, 0xFF, 0xE0])
            .cases();
        let jt = resolved(&code, &Entries::Addresses.of(&cases), &[]);
        assert_eq!(jt.unresolved.len(), 1);
        // The second reads another table.
        let (code, cases) = of(0x40);
        let mut data = Entries::Addresses.of(&cases);
        data.resize(0x40, 0);
        data.extend(Entries::Addresses.of(&cases));
        let jt = resolved(&code, &data, &[]);
        assert_eq!(jt.unresolved.len(), 1);
    }

    /// A loop that jumps through a table, with the address of the table in `rbx`, and a
    /// case that ends in `ending` and is followed by code that goes back to the head of
    /// the loop: `test edi, edi; je fail; lea rbx, table; head: ..; jmp rax; first: inc
    /// rdi; jmp head; fail: (ending); nop; jmp head; last: ret`. Returns the code, the
    /// cases (`first`, `fail`, `last`) and the address of `fail`.
    fn a_loop_with_a_way_out(ending: &[u8]) -> (Vec<u8>, Vec<u64>) {
        let asm = Asm::default().then(&[0x85, 0xFF]);
        // (je, lea, the five instructions of the head, inc, jmp)
        let fail = asm.here() + 2 + 7 + 4 + 3 + 2 + 3 + 2;
        let asm = asm.jump(0x74, fail).lea(3, TABLE);
        let head = asm.here();
        let asm = asm.then(&[0x48, 0x63, 0x04, 0x83, 0x48, 0x01, 0xD8, 0xFF, 0xE0]);
        let first = asm.here();
        let asm = asm.then(&[0x48, 0xFF, 0xC7]).jump(0xEB, head);
        assert_eq!(asm.here(), fail);
        let asm = asm.then(ending).then(&[0x90]).jump(0xEB, head);
        let last = asm.here();
        (asm.then(&[0xC3]).0, vec![first, fail, last])
    }

    /// A call that reports an error and ends the program looks like any other call, and
    /// the code that stands behind it belongs to something else. The way back through
    /// such a call leads to what never gets to the jump: here to a value that the
    /// register was given for another purpose, and to the start of the function.
    #[test]
    fn what_a_way_finds_behind_a_call_counts_for_less_than_the_address_of_a_table() {
        let resolves = |code: &[u8], cases: &[u64], entered: &[u64]| {
            let jt = resolved(code, &Entries::Offsets.of(cases), entered);
            let all = jt.targets.iter().copied().collect::<Vec<_>>() == cases;
            assert_eq!(all, jt.unresolved.is_empty(), "{:x?}", jt.targets);
            all
        };
        let call = [0xFF, 0x54, 0x24, 0x08]; // call [rsp+8]
        // The register is used for something else, and then comes the call.
        let mut ending = vec![0x48, 0x89, 0xC3]; // mov rbx, rax
        ending.extend(call);
        let (code, cases) = a_loop_with_a_way_out(&ending);
        assert!(resolves(&code, &cases, &[]));
        // Without the call that other value gets to the jump.
        let (code, cases) = a_loop_with_a_way_out(&[0x48, 0x89, 0xC3]);
        assert!(!resolves(&code, &cases, &[]));
        // The function starts where the code does: by way of the call, the jump is come
        // to with whatever the caller of the function had in the register.
        let (code, cases) = a_loop_with_a_way_out(&call);
        assert!(resolves(&code, &cases, &[TEXT_VA]));
        // Without the call it really is.
        let (code, cases) = a_loop_with_a_way_out(&[]);
        assert!(!resolves(&code, &cases, &[TEXT_VA]));
        // The address of another table counts wherever it is found.
        let asm = Asm::default().then(&[0x85, 0xFF]);
        let fail = asm.here() + 2 + 7 + 4 + 3 + 2 + 3 + 2;
        let mut ending = Asm(vec![0; (fail - TEXT_VA) as usize])
            .lea(3, TABLE + 0x40)
            .0;
        ending.drain(..(fail - TEXT_VA) as usize);
        ending.extend(call);
        let (code, cases) = a_loop_with_a_way_out(&ending);
        assert!(!resolves(&code, &cases, &[]));
    }

    /// Code that jumps through the same table at the end of every case has the address
    /// of the table set once, in front of the first of those jumps. A case has no way in
    /// but the table: what its jump is made from is known once the first table is read.
    #[test]
    fn a_jump_in_a_case_is_made_from_the_table_that_leads_to_the_case() {
        // movsxd rax, [rbx+rax*4]; add rax, rbx; jmp rax
        let dispatch = [0x48, 0x63, 0x04, 0x83, 0x48, 0x01, 0xD8, 0xFF, 0xE0];
        // jmp start; first: inc rdi; (dispatch); start: lea rbx, table; (dispatch);
        // second: nop; (dispatch); third: ret
        let asm = Asm::default();
        let first = asm.here() + 2;
        let start = first + 3 + 9;
        let asm = asm
            .jump(0xEB, start)
            .then(&[0x48, 0xFF, 0xC7])
            .then(&dispatch)
            .lea(3, TABLE)
            .then(&dispatch);
        let second = asm.here();
        let asm = asm.then(&[0x90]).then(&dispatch);
        let third = asm.here();
        let code = asm.then(&[0xC3]).0;
        let cases = vec![first, second, third];
        let jt = resolved(&code, &Entries::Offsets.of(&cases), &[]);
        assert!(jt.unresolved.is_empty(), "{:x?}", jt.unresolved);
        assert_eq!(jt.targets.iter().copied().collect::<Vec<_>>(), cases);

        // Many cases, each long: a walk back from the jump of one case through all the
        // others would not come to an end in time. It need not go through them: every
        // jump that was read is known to come with the address of the table.
        let mut asm = Asm::default().lea(3, FAR).then(&dispatch);
        let mut cases = Vec::new();
        for _ in 0..40 {
            cases.push(asm.here());
            asm = asm.then(&[0x90; 500]).then(&dispatch);
        }
        assert!(40 * 500 > WALK_LIMIT && asm.here() < FAR);
        let jt = resolved_at(FAR, &asm.0, &Entries::Offsets.at(FAR, &cases), &[]);
        assert!(jt.unresolved.is_empty(), "{:x?}", jt.unresolved);
        assert_eq!(jt.targets.iter().copied().collect::<Vec<_>>(), cases);
    }

    /// Nothing in a table of offsets says how long it is, and the tables of a function
    /// lie one behind the other. Read from the first table, the offsets of the second
    /// name places in the code as well: other places than they mean.
    #[test]
    fn a_table_ends_where_the_next_one_begins() {
        // lea rdx, table; movsxd rax, [rdx+rax*4]; add rax, rdx; jmp rax; and the same
        // again for the table that follows it, behind `between`; four cases.
        let dispatch = [0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xD0, 0xFF, 0xE0];
        let targets = |between: &[u8]| {
            let asm = Asm::default()
                .lea(2, TABLE)
                .then(&dispatch)
                .lea(2, TABLE + 8);
            let mut code = asm.then(between).then(&dispatch).0;
            let first = TEXT_VA + code.len() as u64;
            for _ in 0..4 {
                code.extend([0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3]);
            }
            let case = |n: u64| first + 8 * n;
            // The first table names the first two cases, the second the last one twice.
            // Read from the first table, the second names the case in front of that.
            let mut data = Entries::Offsets.of(&[case(0), case(1)]);
            data.truncate(8);
            data.extend(Entries::Offsets.at(TABLE + 8, &[case(3), case(3)]));
            let jt = resolved(&code, &data, &[]);
            let found: Vec<u64> = jt
                .targets
                .iter()
                .map(|target| (target - first) / 8)
                .collect();
            (found, jt.unresolved.len())
        };
        assert_eq!(targets(&[]), (vec![0, 1, 3], 0));
        // The second jump is not known to be made from its table (`mov rdx, [rsp+8]`
        // stands between), and the table is one all the same.
        assert_eq!(targets(&[0x48, 0x8B, 0x54, 0x24, 0x08]), (vec![0, 1], 1));
    }

    /// A jump has a table until another table is read that leads to it by another way,
    /// on which its register holds another address.
    #[test]
    fn a_jump_that_a_second_table_leads_to_with_another_address_has_no_table() {
        // ret; lea rbx, table; again: movsxd rax, [rbx+rax*4]; add rax, rbx; jmp rax;
        // lea rbx, table + 0x40; lea rdx, table + 0x80; movsxd rax, [rdx+rax*4];
        // add rax, rdx; jmp rax; (three cases)
        let asm = Asm::default().then(&[0xC3]).lea(3, TABLE);
        let again = asm.here();
        let (code, cases) = asm
            .then(&[0x48, 0x63, 0x04, 0x83, 0x48, 0x01, 0xD8, 0xFF, 0xE0])
            .lea(3, TABLE + 0x40)
            .lea(2, TABLE + 0x80)
            .then(&[0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xD0, 0xFF, 0xE0])
            .cases();
        let mut data = Entries::Offsets.of(&cases);
        data.resize(0x80, 0);
        // The second table has one entry: `again`.
        data.extend((again.wrapping_sub(TABLE + 0x80) as u32).to_le_bytes());
        data.extend([0; 8]);
        let jt = resolved(&code, &data, &[]);
        assert_eq!(jt.unresolved, vec![again + 7]);
        // What its table named are places in the code all the same.
        let mut all = cases.clone();
        all.insert(0, again);
        assert_eq!(jt.targets.iter().copied().collect::<Vec<_>>(), all);
    }

    /// Bytes that are no instruction lie between the `lea` and what reads through its
    /// register: nothing runs from the one into the other.
    #[test]
    fn a_table_is_not_named_across_bytes_that_are_no_instruction() {
        // ret; jmp load; lea rdx, TABLE; (06); load: movsxd rax, [rdx+rax*4]; add; jmp rax
        let asm = Asm::default().then(&[0xC3]);
        let load = asm.here() + 2 + 7 + 1;
        let (code, cases) = asm
            .jump(0xEB, load)
            .lea(2, TABLE)
            .then(&[0x06])
            .then(&[0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xD0, 0xFF, 0xE0])
            .cases();
        let jt = resolved(&code, &Entries::Offsets.of(&cases), &[]);
        assert!(jt.targets.is_empty(), "{:x?}", jt.targets);
        assert_eq!(jt.unresolved, vec![load + 7]);
    }

    /// The walk back gives up after a number of instructions.
    #[test]
    fn the_walk_back_from_a_jump_has_an_end() {
        let with = |padding: usize| {
            let (code, cases) = Asm::default()
                .lea(3, FAR)
                .then(&vec![0x90; padding])
                .then(&[0x48, 0x63, 0x04, 0x83, 0x48, 0x01, 0xD8, 0xFF, 0xE0])
                .cases();
            resolved_at(FAR, &code, &Entries::Offsets.at(FAR, &cases), &[])
                .unresolved
                .is_empty()
        };
        assert!(with(WALK_LIMIT / 3));
        assert!(!with(WALK_LIMIT));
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
        let jt = resolve_jump_tables(&swept, &no_seeds(), &region(&code), &image, &[]);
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
        let jt = resolve_jump_tables(&swept, &no_seeds(), &region(&elsewhere), &outside, &[]);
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
        let jt = resolve_jump_tables(&swept, &no_seeds(), &region(&code), &image, &[]);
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
        let jt = resolve_jump_tables(&swept, &no_seeds(), &region(&odd), &image, &[]);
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
                faults_in_place: None,
                reached: None,
                entered: None,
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
            faults_in_place: None,
            reached: None,
            entered: None,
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
        emit_with(code, extra, tainted, None)
    }

    /// The blocks of `code` for a caller that says what is entered: the entries of the
    /// sweep, `extra` among them ([`EmitInput::entered`]).
    fn emit_entered(code: &[u8], extra: &[u64]) -> DisassemblyResult {
        emit_entered_without(code, extra, &[])
    }

    /// [`emit_entered`] with ranges that are never patched.
    fn emit_entered_without(
        code: &[u8],
        extra: &[u64],
        excluded: &[(u64, u64)],
    ) -> DisassemblyResult {
        let seeds: BTreeSet<u64> = extra.iter().copied().collect();
        let swept = sweep(code, TEXT_VA, 64, &seeds);
        let r = region(code);
        let input = EmitInput {
            text: &r,
            code,
            bitness: 64,
            excluded,
            tainted: &[],
            keep: None,
            faults_in_place: None,
            reached: None,
            entered: Some(Entered {
                places: &swept.entries,
                by_padding_alone: &swept.by_padding_alone,
            }),
        };
        emit_blocks(&input, &swept, &swept.leaders())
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

    /// What holds an address in a Go program for x86-64 (Go 1.18 and later): the running
    /// goroutine in R14, and nothing in the frame pointer.
    const GO: FaultsInPlace = FaultsInPlace {
        goroutine: true,
        frame: false,
    };

    /// The blocks of a Go program: faults stay in place.
    fn emit_go(code: &[u8]) -> DisassemblyResult {
        emit_with(code, &[], &[], Some(GO))
    }

    fn emit_with(
        code: &[u8],
        extra: &[u64],
        tainted: &[(u64, u64)],
        faults_in_place: Option<FaultsInPlace>,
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
            entered: None,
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

    /// [`emit_reached`] for a file with code in another section, which does `other`
    /// with the text.
    fn emit_reached_with(
        code: &[u8],
        known: &[u64],
        other: &FromOtherCode,
    ) -> (DisassemblyResult, Reached) {
        let nothing = FlatImage {
            base: 0,
            bytes: Vec::new(),
        };
        emit_reached_of(code, known, &[], &nothing, false, other)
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
        let no_other_code = FromOtherCode::default();
        emit_reached_of(code, known, maybe, image, absolute, &no_other_code)
    }

    /// What [`emit_reached_as`] and [`emit_reached_with`] do.
    fn emit_reached_of(
        code: &[u8],
        known: &[u64],
        maybe: &[u64],
        image: &FlatImage,
        absolute: bool,
        other: &FromOtherCode,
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
        let reached = reached_from(&scan, &seeds, &certain, &no_seeds(), other);
        // No function start is known: a jump of unknown targets taints the whole text.
        let parts = Parts {
            sweep: &swept,
            referenced: None,
            named: &[],
            cases: &[],
            certain: None,
            elsewhere: &[],
            from_elsewhere: &FromOtherCode::default(),
        };
        let tainted = tainted_ranges(&reached.tables.unresolved, &no_seeds(), &r, &parts);
        let input = EmitInput {
            text: &r,
            code,
            bitness: 64,
            excluded: &[],
            tainted: &tainted,
            keep: None,
            faults_in_place: None,
            reached: Some(&reached),
            entered: None,
        };
        // Every place that other code names is one where a block begins.
        let mut leaders = reached.leaders();
        leaders.extend(other.names.iter().copied());
        let result = emit_blocks(&input, &swept, &leaders);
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

    /// What counts as an instruction that only traps, and what does not.
    #[test]
    fn the_instructions_that_only_trap() {
        let decoded = |bitness: u32, bytes: &[u8]| {
            Decoder::with_ip(bitness, bytes, TEXT_VA, DecoderOptions::NONE).decode()
        };
        for (what, bitness, bytes, mnemonic) in [
            ("ud2", 64, &[0x0F, 0x0B][..], Mnemonic::Ud2),
            ("ud1 eax, eax", 64, &[0x0F, 0xB9, 0xC0], Mnemonic::Ud1),
            ("ud0", 64, &[0x0F, 0xFF, 0xC0], Mnemonic::Ud0),
            ("int3", 64, &[0xCC], Mnemonic::Int3),
            ("int1", 64, &[0xF1], Mnemonic::Int1),
            ("into", 32, &[0xCE], Mnemonic::Into),
            ("hlt", 64, &[0xF4], Mnemonic::Hlt),
            ("int 0x29", 64, &[0xCD, 0x29], Mnemonic::Int),
        ] {
            let instr = decoded(bitness, bytes);
            assert_eq!(instr.mnemonic(), mnemonic, "{what}");
            assert!(is_trap(&instr), "{what}");
        }
        // A system call comes back, and the rest is no trap at all.
        for (what, bitness, bytes, mnemonic) in [
            ("int 0x80", 32, &[0xCD, 0x80][..], Mnemonic::Int),
            ("syscall", 64, &[0x0F, 0x05], Mnemonic::Syscall),
            ("call rax", 64, &[0xFF, 0xD0], Mnemonic::Call),
            ("ret", 64, &[RET], Mnemonic::Ret),
            ("nop", 64, &[0x90], Mnemonic::Nop),
        ] {
            let instr = decoded(bitness, bytes);
            assert_eq!(instr.mnemonic(), mnemonic, "{what}");
            assert!(!is_trap(&instr), "{what}");
        }
    }

    /// The traps of a text for whoever plans a hook: which of them run when the
    /// instructions in front of them do.
    #[test]
    fn the_traps_of_a_text_and_what_runs_on_into_them() {
        let code = [
            0x89, 0xF8, // 0x00  mov eax, edi
            0xFF, 0xC0, // 0x02  inc eax
            0x0F, 0x0B, // 0x04  ud2              the two in front run on into it
            0x90, // 0x06  nop              behind a trap: a line of its own
            0xF4, // 0x07  hlt
            RET,  // 0x08
            0xCC, 0xCC, 0xCC, // 0x09  int3 x 3         padding: nothing runs on into it
            0xEB, 0x00, // 0x0c  jmp 0x0e
            0xCC, // 0x0e  int3             entered by the jump, not run on into
            0xE8, 0, 0, 0, 0,    // 0x0f  call 0x14
            0xCC, // 0x14  int3             a call is taken to come back
            0x89, 0xF8, // 0x15  mov eax, edi
            0x06, // 0x17  no instruction of 64-bit code
            0x0F, 0x0B, // 0x18  ud2              what runs on does so into the byte in front
        ];
        // The sweep goes on behind the byte that is no instruction at a place it knows.
        let swept = sweep(&code, TEXT_VA, 64, &BTreeSet::from([TEXT_VA + 0x18]));
        assert_eq!(swept.gaps, vec![(TEXT_VA + 0x17, TEXT_VA + 0x18)]);
        let run = |start: u64, end: u64, from: u64| TrapRun {
            start: TEXT_VA + start,
            end: TEXT_VA + end,
            run_into_from: TEXT_VA + from,
        };
        assert_eq!(
            trap_runs(&swept.instructions),
            vec![
                run(0x04, 0x06, 0x00),
                run(0x07, 0x08, 0x06),
                run(0x09, 0x0c, 0x09),
                run(0x0e, 0x0f, 0x0e),
                run(0x14, 0x15, 0x0f),
                run(0x18, 0x1a, 0x18),
            ]
        );
    }

    /// An instruction that only traps is not carried into a trampoline with the
    /// instructions in front of it: it would trap there, at an address that whatever
    /// handles the trap knows nothing of. A block that is too short without it gets no
    /// patch.
    #[test]
    fn a_patch_takes_in_no_instruction_that_only_traps() {
        for (what, trap) in [
            ("ud2", &[0x0F, 0x0B][..]),
            ("int3", &[0xCC]),
            ("hlt", &[0xF4]),
            ("int 0x29", &[0xCD, 0x29]),
        ] {
            // mov eax, edi; inc eax; the trap; and a function behind it.
            let mut code = vec![0x89, 0xF8, 0xFF, 0xC0];
            code.extend_from_slice(trap);
            let behind = code.len() as u64;
            code.extend_from_slice(&[0xB9, 2, 0, 0, 0, RET]); // mov ecx, 2; ret
            let result = emit(&code, &[TEXT_VA + behind], &[]);
            assert_eq!(placed(&result), vec![(behind, 5)], "{what}");
            assert!(
                result
                    .skipped
                    .iter()
                    .any(|&(va, why)| va == TEXT_VA && matches!(why, SkipReason::TrapInWindow)),
                "{what}: {:?}",
                result.skipped
            );
        }
        // The old system call is an instruction like any other.
        let code = [0x89, 0xF8, 0xFF, 0xC0, 0xCD, 0x80, RET];
        assert_eq!(placed(&emit(&code, &[], &[])), vec![(0, 6)]);
    }

    /// What stands right behind an instruction that only traps may be data that goes with
    /// the trap: a code for the reason, which the handler of the trap reads. It is a block
    /// only if something is known to enter it.
    #[test]
    fn what_stands_behind_a_trap_is_a_block_only_if_something_enters_it() {
        for (what, trap) in [
            ("ud2", &[0x0F, 0x0B][..]),
            ("int3", &[0xCC]),
            ("hlt", &[0xF4]),
        ] {
            // mov eax, 1; the trap; five bytes that decode as `mov ecx, 2`; ret.
            let mut code = vec![0xB8, 1, 0, 0, 0];
            code.extend_from_slice(trap);
            let behind = code.len() as u64;
            code.extend_from_slice(&[0xB9, 2, 0, 0, 0, RET]);

            let result = emit_entered(&code, &[]);
            assert_eq!(placed(&result), vec![(0, 5)], "{what}");
            assert_eq!(result.behind_traps, 1, "{what}");

            // A jump, a call or a pointer to the place says that code begins there.
            let result = emit_entered(&code, &[TEXT_VA + behind]);
            assert_eq!(placed(&result), vec![(0, 5), (behind, 5)], "{what}");
            assert_eq!(result.behind_traps, 0, "{what}");

            // A caller that does not say what is entered gets every block.
            let result = emit(&code, &[], &[]);
            assert_eq!(placed(&result), vec![(0, 5), (behind, 5)], "{what}");
        }
        // Behind a return or a jump the next block begins, entered or not: that is where
        // a compiler puts code that is come to through a table or from an unwinder.
        for stop in [&[RET][..], &[0xFF, 0xE0]] {
            let mut code = vec![0xB8, 1, 0, 0, 0];
            code.extend_from_slice(stop);
            let behind = code.len() as u64;
            code.extend_from_slice(&[0xB9, 2, 0, 0, 0, RET]);
            let result = emit_entered(&code, &[]);
            assert!(
                placed(&result).contains(&(behind, 5)),
                "{:?}",
                placed(&result)
            );
        }
    }

    /// Which of its entries a sweep has by padding alone: the first instruction behind a
    /// `nop` that is no seed and that no branch or call goes to.
    #[test]
    fn the_entries_that_only_padding_makes() {
        let code = [
            0x74, 0x08, // 0x00  jz 0x0a
            RET,  // 0x02
            0x90, // 0x03  nop
            0x31, 0xC0, // 0x04  xor eax, eax     behind padding, and nothing else
            RET,  // 0x06
            0x90, // 0x07  nop
            0x31, 0xC9, // 0x08  xor ecx, ecx     behind padding, and a seed
            0x90, // 0x0a  nop              the jump goes here
            0x31, 0xD2, // 0x0b  xor edx, edx     behind padding, and called from below
            RET,  // 0x0d
            0xE8, 0xF8, 0xFF, 0xFF, 0xFF, // 0x0e  call 0x0b
            RET,  // 0x13
            0x90, // 0x14  nop
            0xF3, 0x0F, 0x1E, 0xFA, // 0x15  endbr64          behind padding, and marked
            RET,  // 0x19
        ];
        let seeds: BTreeSet<u64> = [TEXT_VA + 0x08].into();
        let swept = sweep(&code, TEXT_VA, 64, &seeds);
        for behind in [0x04, 0x08, 0x0b, 0x15] {
            assert!(swept.entries.contains(&(TEXT_VA + behind)), "{behind:#x}");
        }
        assert_eq!(swept.by_padding_alone, [TEXT_VA + 0x04].into());

        // What the caller knows to be entered besides is named as well.
        let nothing = BTreeSet::new();
        let none = JumpTables::default();
        assert_eq!(
            swept.named_by_nothing(&nothing, &none),
            [TEXT_VA + 0x04].into()
        );
        let ways_in: BTreeSet<u64> = [TEXT_VA + 0x04].into();
        assert!(swept.named_by_nothing(&ways_in, &none).is_empty());
        let mut tables = JumpTables::default();
        tables.targets.insert(TEXT_VA + 0x04);
        assert!(swept.named_by_nothing(&nothing, &tables).is_empty());
    }

    /// A byte of data behind a trap may be the byte of a `nop`. What follows a `nop` is an
    /// entry by its looks, as the first instruction behind padding is: behind a trap that
    /// is the start of a block only if something names it.
    #[test]
    fn a_place_behind_padding_behind_a_trap_is_a_block_only_if_something_names_it() {
        let code = [
            0xB8, 1, 0, 0, 0, // 0x00  mov eax, 1
            0x0F, 0x0B, // 0x05  ud2
            0x90, // 0x07  a byte of data, or padding
            0xB9, 2, 0, 0, 0,   // 0x08  `mov ecx, 2`
            RET, // 0x0d
            0xBA, 3, 0, 0, 0,   // 0x0e  mov edx, 3: a place that is entered
            RET, // 0x13
        ];
        let result = emit_entered(&code, &[TEXT_VA + 0x0e]);
        assert_eq!(placed(&result), vec![(0, 5), (0x0e, 5)]);
        // (The byte itself and what follows it.)
        assert_eq!(result.behind_traps, 2);

        // With something that names the place it is padding, and code follows.
        let result = emit_entered(&code, &[TEXT_VA + 0x08, TEXT_VA + 0x0e]);
        assert_eq!(placed(&result), vec![(0, 5), (0x08, 5), (0x0e, 5)]);
        assert_eq!(result.behind_traps, 1);

        // Behind an instruction that is no trap the place behind padding is a block.
        let mut code = code;
        code[5..7].copy_from_slice(&[0x31, 0xC0]); // xor eax, eax
        let result = emit_entered(&code, &[TEXT_VA + 0x0e]);
        assert_eq!(placed(&result), vec![(0, 5), (0x08, 5), (0x0e, 5)]);
        assert_eq!(result.behind_traps, 0);
    }

    /// The padding between two functions is made of `int3`, and nothing gets to it: what
    /// follows it is a block as it ever was. An `int3` that the code gets to is one that
    /// the instruction in front runs on into, or one that something names. No other
    /// instruction that only traps is padding.
    #[test]
    fn a_trap_that_nothing_gets_to_is_padding() {
        // A return or a jump, three `int3`, and a function that nothing names.
        for stop in [&[RET][..], &[0xFF, 0xE0]] {
            let mut code = stop.to_vec();
            code.extend_from_slice(&[0xCC; 3]);
            let behind = code.len() as u64;
            code.extend_from_slice(&[0xB9, 2, 0, 0, 0, RET]); // mov ecx, 2; ret
            let result = emit_entered(&code, &[]);
            assert_eq!(placed(&result), vec![(behind, 5)], "{stop:x?}");
            assert_eq!(result.behind_traps, 0, "{stop:x?}");
        }

        // No other trap is padding: what stands behind one is left alone, whether
        // anything is known to get to the trap or not.
        for trap in [&[0x0F, 0x0B][..], &[0xF4], &[0xCD, 0x29]] {
            let mut code = vec![RET];
            code.extend_from_slice(trap);
            code.extend_from_slice(&[0xB9, 2, 0, 0, 0, RET]); // mov ecx, 2; ret
            let result = emit_entered(&code, &[]);
            assert_eq!(placed(&result), vec![], "{trap:x?}");
            assert_eq!(result.behind_traps, 1, "{trap:x?}");
        }

        // An `int3` that a branch goes to is one that the code gets to.
        let code = [
            0x74, 0x01, // 0x00  jz 0x03
            RET,  // 0x02
            0xCC, // 0x03  int3
            0xB9, 2, 0, 0, 0,   // 0x04  mov ecx, 2
            RET, // 0x09
        ];
        let result = emit_entered(&code, &[]);
        assert_eq!(placed(&result), vec![]);
        assert_eq!(result.behind_traps, 1);

        // So is one behind a call, which is taken to come back. The traps that follow it
        // are not counted: they are no blocks.
        let code = [
            0xFF, 0xD0, // 0x00  call rax
            0xCC, 0xCC, 0xCC, // 0x02  int3 x 3
            0xB9, 2, 0, 0, 0,   // 0x05  mov ecx, 2
            RET, // 0x0a
        ];
        let result = emit_entered(&code, &[]);
        assert_eq!(placed(&result), vec![]);
        assert_eq!(result.behind_traps, 1);
    }

    /// Data behind a trap decodes as instructions that it is not, and what follows it is
    /// then read out of step with the code. A return or a jump among those makes the
    /// place behind it look like the start of a block: nothing is one from behind a trap
    /// up to the next place that something is known to enter.
    #[test]
    fn what_stands_behind_a_trap_is_left_alone_up_to_the_next_place_that_is_entered() {
        let code = [
            0xB8, 1, 0, 0, 0, // 0x00  mov eax, 1
            0x0F, 0x0B, // 0x05  ud2
            0x3C, 0xB9, // 0x07  a byte of data, read with the next one as `cmp al, 0xb9`
            RET,  // 0x09  the second byte of the instruction that begins at 0x08
            0xB9, 2, 0, 0, 0,   // 0x0a  `mov ecx, 2`, behind a return that is none
            RET, // 0x0f
            0xBA, 3, 0, 0, 0,   // 0x10  mov edx, 3: a place that is entered
            RET, // 0x15
        ];
        let result = emit_entered(&code, &[TEXT_VA + 0x10]);
        assert_eq!(placed(&result), vec![(0, 5), (0x10, 5)]);
        assert_eq!(result.behind_traps, 2);

        // Whatever is entered is a block, and so is what follows it.
        let result = emit_entered(&code, &[TEXT_VA + 0x0a]);
        assert_eq!(placed(&result), vec![(0, 5), (0x0a, 5), (0x10, 5)]);
        assert_eq!(result.behind_traps, 1);

        // An entry that is no instruction of the sweep is the start of no block, and says
        // nothing about what follows it: the sweep is not in step with what is entered.
        let result = emit_entered(&code, &[TEXT_VA + 0x08, TEXT_VA + 0x10]);
        assert_eq!(placed(&result), vec![(0, 5), (0x10, 5)]);
        assert_eq!(result.behind_traps, 2);

        // A caller that does not say what is entered gets every block.
        let result = emit(&code, &[], &[]);
        assert_eq!(placed(&result), vec![(0, 5), (0x0a, 5), (0x10, 5)]);
        assert_eq!(result.behind_traps, 0);
    }

    /// A place behind a trap that is known for data is left out as data, and what
    /// follows it stands behind the trap like the place itself.
    #[test]
    fn what_follows_data_behind_a_trap_is_still_behind_the_trap() {
        let mut code = [
            0xB8, 1, 0, 0, 0, // 0x00  mov eax, 1
            0x0F, 0x0B, // 0x05  ud2
            RET,  // 0x07  a byte that the code is known to read
            0xB9, 2, 0, 0, 0,   // 0x08  mov ecx, 2
            RET, // 0x0d
        ];
        let data = [(TEXT_VA + 7, TEXT_VA + 8)];
        let result = emit_entered_without(&code, &[], &data);
        assert_eq!(placed(&result), vec![(0, 5)]);
        assert_eq!(result.behind_traps, 1);

        // Behind an instruction that is no trap, what follows the data is a block.
        code[5..7].copy_from_slice(&[0x31, 0xC0]); // xor eax, eax
        let result = emit_entered_without(&code, &[], &data);
        assert_eq!(placed(&result), vec![(0, 5), (8, 5)]);
        assert_eq!(result.behind_traps, 0);
    }

    #[test]
    fn a_patch_does_not_run_on_behind_an_instruction_that_only_traps() {
        // Nothing runs behind `hlt`: what follows it is a block of its own, which nothing
        // enters, and what stands in front of it is too short for a patch.
        let code = [
            0x31, 0xC0, // 0x00  xor eax, eax     the known entry
            0xF4, // 0x02  hlt
            0xB9, 2, 0, 0, 0,   // 0x03  mov ecx, 2       not reached
            RET, // 0x08
        ];
        let result = emit_entered(&code, &[]);
        assert!(result.blocks.is_empty(), "{:?}", result.blocks);
        assert_eq!(result.short, vec![(TEXT_VA, 3)]);
        assert_eq!(result.behind_traps, 1);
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
        let jump = TEXT_VA + 14;
        assert_eq!(
            reached.tables.cases,
            vec![(jump, TEXT_VA + case(0)), (jump, TEXT_VA + case(1))]
        );

        // A jump that nothing leads to leads nowhere itself. What its table names is
        // kept clear of all the same.
        let (result, reached) = emit_reached_in(&code, &[], &image);
        assert!(result.blocks.is_empty(), "{:?}", placed(&result));
        assert!(reached.tables.targets.is_empty());
        assert!(reached.tables.cases.is_empty());
        assert!(reached.kept_clear.contains(&(TEXT_VA + case(1))));
    }

    #[test]
    fn a_place_whose_address_the_code_takes_ends_the_walk_back_from_a_jump() {
        // The switch of `pic_switch` with two cases, and behind them an instruction that
        // takes the address of the place where the entry is read. What goes on there by
        // that address may have put the address of another table into the register.
        let table_va = 0x2000u64;
        let case = |n: u64| 16 + 8 * n;
        let mut table = Vec::new();
        for target in [TEXT_VA + case(0), TEXT_VA + case(1)] {
            table.extend_from_slice(&((target as i64 - table_va as i64) as i32).to_le_bytes());
        }
        let image = FlatImage {
            base: table_va,
            bytes: table,
        };
        let (read, jump, behind) = (TEXT_VA + 7, TEXT_VA + 14, TEXT_VA + case(2));
        let with = |taking: &[u8]| {
            let mut code = pic_switch(table_va, 2);
            code.extend_from_slice(taking);
            code.push(0xC3);
            code
        };
        // lea rcx, [rip + read]; mov ecx, read; and seven bytes that take nothing.
        let rel = (read as i64 - (behind as i64 + 7)) as i32;
        let lea = [&[0x48, 0x8D, 0x0D][..], &rel.to_le_bytes()].concat();
        let number = [&[0xB9][..], &(read as u32).to_le_bytes()].concat();
        let nothing = [0x0F, 0x1F, 0x80, 0, 0, 0, 0];

        // What takes the address, whether the code of the file takes absolute addresses,
        // whether that instruction is reached, and whether the jump has a table.
        let rows: [(&[u8], bool, bool, bool); 6] = [
            (&lea, false, true, false),
            // It may be what it looks like where nothing that is known leads to it.
            (&lea, false, false, false),
            (&number, true, true, false),
            (&number, true, false, false),
            // A number is no address in a file that is position independent.
            (&number, false, true, true),
            (&nothing, false, true, true),
        ];
        for (taking, absolute, reached_too, has_a_table) in rows {
            let what = format!("{taking:x?}, absolute: {absolute}, reached: {reached_too}");
            let code = with(taking);
            let known: &[u64] = if reached_too {
                &[TEXT_VA, behind]
            } else {
                &[TEXT_VA]
            };
            let (_, reached) = emit_reached_as(&code, known, &[], &image, absolute);
            if has_a_table {
                assert_eq!(reached.tables.unresolved, NONE, "{what}");
                assert_eq!(reached.tables.targets.len(), 2, "{what}");
            } else {
                assert_eq!(reached.tables.unresolved, [jump], "{what}");
                assert!(reached.tables.targets.is_empty(), "{what}");
            }
        }
    }

    #[test]
    fn a_jump_without_a_table_is_looked_at_once_where_no_table_is_read() {
        // Forty routines that end with a jump through a register. The first is known to
        // be entered, and the others are addresses that the data of the file holds: each
        // is judged by itself, and no table is ever read.
        const ROUTINES: usize = 40;
        // mov rax, [rdi]; jmp rax; and padding
        let routine = [0x48, 0x8B, 0x07, 0xFF, 0xE0, 0xCC, 0xCC, 0xCC];
        let code = routine.repeat(ROUTINES);
        let maybe: Vec<u64> = (1..ROUTINES as u64).map(|n| TEXT_VA + 8 * n).collect();
        let nothing = FlatImage {
            base: 0,
            bytes: Vec::new(),
        };
        let (_, reached) = emit_reached_as(&code, &[TEXT_VA], &maybe, &nothing, false);
        assert_eq!(reached.taken, ROUTINES - 1);
        assert_eq!(reached.tables.unresolved.len(), ROUTINES);
        // (Every one of them used to be looked at again for every address that was
        // judged, and once more at the end: 860 looks.)
        assert_eq!(reached.looks, ROUTINES);
    }

    #[test]
    fn a_jump_is_looked_at_again_when_a_table_that_is_read_names_a_place_on_its_way_back() {
        // first:   lea rbx, [rip + T]; movsxd rax, [rbx+rcx*4]; add rax, rbx; jmp rax
        // case:    ret
        // second:  push rbx; call helper
        // read:    movsxd rax, [rbx+rcx*4]; add rax, rbx; jmp rax
        // helper:  ret
        // third:   lea rdx, [rip + T3]; movsxd rax, [rdx+rcx*4]; add rax, rdx; jmp rax
        //
        // T names `read` and `case`, T3 names `second`. `second` is followed before
        // `first`: its jump has no table then, since `rbx` is what the caller of `second`
        // left in it. The table of `first` is a way into `read` that comes with the
        // address of T in `rbx`, which counts for more than what lies behind a call.
        // `third` is an address that the data holds, and is judged last.
        let (table, table3) = (0x2000u64, 0x2008u64);
        let (first, case, second, read, helper, third) = (0u64, 16, 24, 30, 48, 56);
        let rel = |to: u64, next: u64| ((to as i64 - (TEXT_VA + next) as i64) as i32).to_le_bytes();
        let mut code = Vec::new();
        code.extend_from_slice(&[0x48, 0x8D, 0x1D]);
        code.extend_from_slice(&rel(table, first + 7));
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x8B, 0x48, 0x01, 0xD8, 0xFF, 0xE0]);
        code.extend_from_slice(&[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]);
        code.extend_from_slice(&[0x53, 0xE8]);
        code.extend_from_slice(&rel(TEXT_VA + helper, read));
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x8B, 0x48, 0x01, 0xD8, 0xFF, 0xE0]);
        code.resize(helper as usize, 0xCC);
        code.extend_from_slice(&[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]);
        code.extend_from_slice(&[0x48, 0x8D, 0x15]);
        code.extend_from_slice(&rel(table3, third + 7));
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x8A, 0x48, 0x01, 0xD0, 0xFF, 0xE0]);
        let offset = |to: u64, from: u64| ((TEXT_VA + to) as i64 - from as i64) as i32;
        let entries = [
            offset(read, table),
            offset(case, table),
            offset(second, table3),
        ];
        let image = FlatImage {
            base: table,
            bytes: entries.iter().flat_map(|e| e.to_le_bytes()).collect(),
        };

        let known = [TEXT_VA + first, TEXT_VA + second];
        let (_, reached) = emit_reached_as(&code, &known, &[TEXT_VA + third], &image, false);
        assert_eq!(reached.taken, 1);
        assert_eq!(reached.tables.unresolved, NONE);
        let jump = |of: u64| TEXT_VA + of + 7;
        assert_eq!(
            reached.tables.cases,
            vec![
                (jump(first + 7), TEXT_VA + case),
                (jump(first + 7), TEXT_VA + read),
                (jump(read), TEXT_VA + case),
                (jump(read), TEXT_VA + read),
                (jump(third + 7), TEXT_VA + second),
            ]
        );
        // The jump of `second` when it was reached, the jump of `first`, the jump of
        // `second` again, the jump of `third`. That one names a place on the way back
        // from the jump of `second` as well, which has its table by then.
        assert_eq!(reached.looks, 4);
    }

    #[test]
    fn a_table_that_was_read_before_a_jump_was_reached_counts_like_one_read_after() {
        // second:  push rbx; call helper
        // read:    movsxd rax, [rbx+rcx*4]; add rax, rbx; jmp rax
        // helper:  ret
        // first:   lea rbx, [rip + T]; movsxd rax, [rbx+rcx*4]; add rax, rbx; jmp rax
        // case:    ret
        //
        // As above, in the other order: `first` is followed before `second`, and its
        // table T, which names `read` and `case`, is read before the jump of `read` is
        // reached. What the first look at that jump goes by was noted before any table
        // was read: `rbx` is what the caller of `second` left in it. The table of
        // `first` is a way into `read` all the same, and the jump is looked at again.
        let table = 0x2000u64;
        let (second, read, helper, first, case) = (0u64, 6u64, 16u64, 24u64, 40u64);
        let rel = |to: u64, next: u64| ((to as i64 - (TEXT_VA + next) as i64) as i32).to_le_bytes();
        let mut code = vec![0x53, 0xE8];
        code.extend_from_slice(&rel(TEXT_VA + helper, read));
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x8B, 0x48, 0x01, 0xD8, 0xFF, 0xE0]);
        code.resize(helper as usize, 0xCC);
        code.extend_from_slice(&[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]);
        code.extend_from_slice(&[0x48, 0x8D, 0x1D]);
        code.extend_from_slice(&rel(table, first + 7));
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x8B, 0x48, 0x01, 0xD8, 0xFF, 0xE0]);
        code.extend_from_slice(&[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]);
        let offset = |to: u64| ((TEXT_VA + to) as i64 - table as i64) as i32;
        let image = FlatImage {
            base: table,
            bytes: [offset(read), offset(case)]
                .iter()
                .flat_map(|e| e.to_le_bytes())
                .collect(),
        };

        let known = [TEXT_VA + second, TEXT_VA + first];
        let (_, reached) = emit_reached_as(&code, &known, &[], &image, false);
        assert_eq!(reached.tables.unresolved, NONE);
        let jump = |of: u64| TEXT_VA + of + 7;
        assert_eq!(
            reached.tables.cases,
            vec![
                (jump(read), TEXT_VA + read),
                (jump(read), TEXT_VA + case),
                (jump(first + 7), TEXT_VA + read),
                (jump(first + 7), TEXT_VA + case),
            ]
        );
        // The jump of `first`, the jump of `read` when it was reached, and that one again.
        assert_eq!(reached.looks, 3);
    }

    #[test]
    fn a_jump_that_a_table_leads_to_with_other_values_is_looked_at_again_once() {
        // second:  push rbx; call helper
        // read:    movsxd rax, [rbx+rcx*4]; add rax, rbx; jmp rax
        // helper:  ret
        // first:   lea rdx, [rip + T]; movsxd rax, [rdx+rcx*4]; add rax, rdx; jmp rax
        // case:    ret
        //
        // As above, but `first` has the address of its table in `rdx`. Its table is a
        // way into `read` that says nothing of `rbx`, so the jump of `read` has no table
        // when it is looked at again, and that is the end of it: a way through a table
        // into a place on the way back is a reason to look again at the first look only,
        // which went by what was noted before any table was read.
        let table = 0x2000u64;
        let (second, read, helper, first, case) = (0u64, 6u64, 16u64, 24u64, 40u64);
        let rel = |to: u64, next: u64| ((to as i64 - (TEXT_VA + next) as i64) as i32).to_le_bytes();
        let mut code = vec![0x53, 0xE8];
        code.extend_from_slice(&rel(TEXT_VA + helper, read));
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x8B, 0x48, 0x01, 0xD8, 0xFF, 0xE0]);
        code.resize(helper as usize, 0xCC);
        code.extend_from_slice(&[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]);
        code.extend_from_slice(&[0x48, 0x8D, 0x15]);
        code.extend_from_slice(&rel(table, first + 7));
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x8A, 0x48, 0x01, 0xD0, 0xFF, 0xE0]);
        code.extend_from_slice(&[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]);
        let offset = |to: u64| ((TEXT_VA + to) as i64 - table as i64) as i32;
        let image = FlatImage {
            base: table,
            bytes: [offset(read), offset(case)]
                .iter()
                .flat_map(|e| e.to_le_bytes())
                .collect(),
        };

        let known = [TEXT_VA + second, TEXT_VA + first];
        let (_, reached) = emit_reached_as(&code, &known, &[], &image, false);
        assert_eq!(reached.tables.unresolved, vec![TEXT_VA + read + 7]);
        // The jump of `first`, the jump of `read` when it was reached, and that one again.
        assert_eq!(reached.looks, 3);
    }

    /// What a look at a jump says it looked at is the walk back from that jump, and
    /// nothing of the walk before it: a jump that has its table is walked back from once
    /// more, for the register that holds the address of the table.
    #[test]
    fn what_a_look_looked_at_is_the_walk_back_from_that_jump_alone() {
        // first:  lea rbx, [rip + T]; movsxd rax, [rbx+rcx*4]; add rax, rbx; jmp rax
        // case:   ret
        // other:  mov rax, [rdi]; jmp rax
        let table = 0x2000u64;
        let (case, other) = (16u64, 24u64);
        let mut code = vec![0x48, 0x8D, 0x1D];
        code.extend_from_slice(&((table as i64 - (TEXT_VA + 7) as i64) as i32).to_le_bytes());
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x8B, 0x48, 0x01, 0xD8, 0xFF, 0xE0]);
        code.extend_from_slice(&[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]);
        code.extend_from_slice(&[0x48, 0x8B, 0x07, 0xFF, 0xE0]);
        let image = FlatImage {
            base: table,
            bytes: (((TEXT_VA + case) as i64 - table as i64) as i32)
                .to_le_bytes()
                .to_vec(),
        };
        let entered: BTreeSet<u64> = [TEXT_VA, TEXT_VA + other].into();
        let swept = sweep(&code, TEXT_VA, 64, &entered);
        let index_of = |va: u64| {
            let at = swept.instructions.iter().position(|i| i.ip() == va);
            at.expect("an instruction")
        };
        let r = region(&code);
        let flow = Flow::new(&swept, &r, &entered, None);
        let no_other_code = Ranges::new(Vec::new());
        let mut tables = JumpTables::default();
        let mut look = |jump: u64| {
            let mut known = Known::Nothing;
            let look = flow.look(
                index_of(jump),
                &mut known,
                &image,
                &no_other_code,
                &mut tables,
            );
            (known, look)
        };

        // The jump, the `add` and the load: every instruction that the walk asked the
        // ways into. (The `lea` sets the register however it is come to.)
        let (known, first) = look(TEXT_VA + 14);
        assert!(matches!(known, Known::Tables(_)));
        assert_eq!(first.goes_to, Some(vec![TEXT_VA + case]));
        assert_eq!(first.looked_at, vec![1, 2, 3]);

        let (known, second) = look(TEXT_VA + other + 3);
        assert_eq!(known, Known::Nothing);
        assert_eq!(second.goes_to, None);
        assert_eq!(second.looked_at, vec![index_of(TEXT_VA + other + 3)]);
    }

    #[test]
    fn a_walk_that_was_given_up_for_its_length_is_not_tried_again() {
        // first:  lea rbx, [rip + T]; movsxd rax, [rbx+rcx*4]; add rax, rbx; jmp rax
        // case:   ret
        // long:   more instructions than a walk looks at, and `jmp rax`
        //
        // `long` is followed first, and the walk back from its jump is given up. T names
        // `case` and a place in the middle of `long`: one that the walk looked at before
        // it gave up. Another way into that place makes the walk no shorter, so the jump
        // is not looked at again.
        const NOPS: usize = WALK_LIMIT + 16;
        let table = 0x10_0000u64;
        let (case, long) = (16u64, 24u64);
        let middle = long + NOPS as u64 / 2;
        let mut code = vec![0x48, 0x8D, 0x1D];
        code.extend_from_slice(&((table as i64 - (TEXT_VA + 7) as i64) as i32).to_le_bytes());
        code.extend_from_slice(&[0x48, 0x63, 0x04, 0x8B, 0x48, 0x01, 0xD8, 0xFF, 0xE0]);
        code.extend_from_slice(&[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]);
        code.resize(long as usize + NOPS, 0x90);
        let jump = TEXT_VA + code.len() as u64;
        code.extend_from_slice(&[0xFF, 0xE0]);
        let offset = |to: u64| ((TEXT_VA + to) as i64 - table as i64) as i32;
        let image = FlatImage {
            base: table,
            bytes: [offset(case), offset(middle)]
                .iter()
                .flat_map(|e| e.to_le_bytes())
                .collect(),
        };

        let known = [TEXT_VA, TEXT_VA + long];
        let (_, reached) = emit_reached_as(&code, &known, &[], &image, false);
        assert_eq!(reached.tables.unresolved, vec![jump]);
        assert!(reached.tables.targets.contains(&(TEXT_VA + middle)));
        // The jump of `long` when it was reached, and the jump of `first`.
        assert_eq!(reached.looks, 2);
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

    /// What code in another section of the file does with `addresses` of the text, when
    /// it `branches` to them or only takes their addresses with `lea`.
    fn other_code_at(addresses: &[u64], branches: bool) -> FromOtherCode {
        let set: BTreeSet<u64> = addresses.iter().copied().collect();
        let nothing = BTreeSet::new;
        FromOtherCode {
            enters: if branches { set.clone() } else { nothing() },
            may_enter: if branches { nothing() } else { set.clone() },
            taken_by_lea: if branches { nothing() } else { set.clone() },
            names: set,
            ..FromOtherCode::default()
        }
    }

    /// Code in another section of the file takes the address of a function of the text
    /// and that of a text in the text. Only what it branches to or calls is entered for
    /// certain: an address that it takes leads on where code lies, like one that the
    /// text's own code takes. Taken for an entry, the words had a patch over them.
    #[test]
    fn an_address_that_other_code_takes_leads_on_where_code_lies() {
        let mut code = vec![RET]; // 0x00  the entry point
        code.resize(0x10, 0xCC);
        code.extend_from_slice(&[MOV_EDX_3.as_slice(), &[RET]].concat()); // 0x10  code
        code.resize(0x20, 0xCC);
        code.extend_from_slice(b"hello, world\n\0"); // 0x20  a text
        code.push(RET);
        let (function, words) = (TEXT_VA + 0x10, TEXT_VA + 0x20);

        let takes = other_code_at(&[function, words], false);
        let (result, reached) = emit_reached_with(&code, &[TEXT_VA], &takes);
        assert_eq!(placed(&result), vec![(0x10, 5)]);
        assert_eq!((reached.taken, reached.refused), (1, 1));
        assert_eq!(reached.bytes, 1 + 6);

        // What it branches to is not asked: whatever lies there is code that runs.
        let branches = other_code_at(&[function, words], true);
        let (result, reached) = emit_reached_with(&code, &[TEXT_VA], &branches);
        assert_eq!((reached.taken, reached.refused), (0, 0));
        assert!(reached.bytes > 1 + 6 + 14);
        assert!(
            placed(&result).iter().any(|&(at, _)| at == 0x20),
            "{:?}",
            placed(&result)
        );
    }

    /// What code in another section reads is data, whatever takes its address: as for
    /// the text's own code.
    #[test]
    fn what_other_code_reads_is_no_code() {
        // 0x00  ret                  the entry point
        // 0x20  mov edx, 3; ret      what passes for code
        let mut code = vec![RET];
        code.resize(0x20, 0xCC);
        code.extend_from_slice(&MOV_EDX_3);
        code.push(RET);
        let there = TEXT_VA + 0x20;

        let takes = other_code_at(&[there], false);
        let (result, reached) = emit_reached_with(&code, &[TEXT_VA], &takes);
        assert_eq!(placed(&result), vec![(0x20, 5)]);
        assert_eq!((reached.taken, reached.refused), (1, 0));

        let reads_it = FromOtherCode {
            reads: vec![(there, there + 4)],
            ..takes
        };
        let (result, reached) = emit_reached_with(&code, &[TEXT_VA], &reads_it);
        assert_eq!(placed(&result), vec![]);
        assert_eq!((reached.taken, reached.refused), (0, 1));
    }

    /// An address that other code takes with `lea` is a place that the code means,
    /// whether the sweep has an instruction there or not: nothing that lies across it
    /// passes for code. (JavaScriptCore's routines once more, found from another
    /// section.)
    #[test]
    fn nothing_lies_across_an_address_that_other_code_takes() {
        // 0x00  ret                 the entry point
        // 0x20  .long number        `mov eax, imm32` with the first byte of the routine
        // 0x24  mov rax, rdi; add rax, rax; add rax, rax; ret
        let mut code = vec![RET];
        code.resize(0x20, 0xCC);
        code.extend_from_slice(&[0xB8, 1, 2, 3]);
        code.extend_from_slice(&[0x48, 0x89, 0xF8, 0x48, 0x01, 0xC0, 0x48, 0x01, 0xC0, RET]);
        let (number, routine) = (TEXT_VA + 0x20, TEXT_VA + 0x24);

        let takes = other_code_at(&[number, routine], false);
        let (result, reached) = emit_reached_with(&code, &[TEXT_VA], &takes);
        assert_eq!(placed(&result), vec![]);
        assert_eq!((reached.taken, reached.refused), (0, 1));
        assert_eq!(reached.bytes, 1);

        // Were the routine's address not known to be one that the code means, the number
        // would pass for the start of code, with the routine's first byte in it.
        let unaware = FromOtherCode {
            taken_by_lea: BTreeSet::new(),
            ..takes
        };
        let (result, reached) = emit_reached_with(&code, &[TEXT_VA], &unaware);
        assert_eq!((reached.taken, reached.refused), (1, 0));
        assert!(placed(&result).is_empty(), "{:?}", placed(&result));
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
            ("relative to rip", &[0x48, 0x8B, 0x0D, 0x10, 0, 0, 0, RET]),
            // A variable of the thread: mov rcx, fs:[0x28].
            (
                "at a fixed place of a segment",
                &[0x64, 0x48, 0x8B, 0x0C, 0x25, 0x28, 0, 0, 0, RET],
            ),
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

    /// What R14 and the frame pointer hold depends on what made the code. R14 is the
    /// running goroutine in the compiled code of a Go program and a register like the
    /// others elsewhere; the frame pointer holds a frame where every function has one,
    /// and in a Go program a routine written in assembly may keep any pointer in it.
    #[test]
    fn what_r14_and_the_frame_pointer_hold_depends_on_the_runtime() {
        // cmp rsp, [r14+0x10]; jbe: the jump is long enough for a patch of its own.
        const THROUGH_R14: &[u8] = &[0x49, 0x3B, 0x66, 0x10, 0x0F, 0x86, 0, 0, 0, 0];
        // mov rcx, [rbp+8]; nop; ret: nothing behind the load is long enough.
        const THROUGH_RBP: &[u8] = &[0x48, 0x8B, 0x4D, 0x08, 0x90, RET];
        let first_patch = |code: &[u8], goroutine: bool, frame: bool| {
            let known = FaultsInPlace { goroutine, frame };
            let blocks = emit_with(code, &[], &[], Some(known)).blocks;
            blocks.first().map(|b| b.va - TEXT_VA)
        };
        for frame in [false, true] {
            assert_eq!(first_patch(THROUGH_R14, true, frame), Some(0));
            assert_eq!(first_patch(THROUGH_R14, false, frame), Some(4));
        }
        for goroutine in [false, true] {
            assert_eq!(first_patch(THROUGH_RBP, goroutine, true), Some(0));
            assert_eq!(first_patch(THROUGH_RBP, goroutine, false), None);
        }
    }

    /// The same for single instructions, in 64-bit and in 32-bit code: whether each can
    /// fault when R14 is the running goroutine, and when the frame pointer holds a frame.
    #[test]
    fn an_instruction_can_fault_where_its_register_may_hold_anything() {
        // Each row: the instruction, the bits of its code, its bytes, and whether it can
        // fault where R14 may hold anything (and RBP holds a frame), where RBP may (and
        // R14 is the goroutine), and where both hold an address.
        const NEVER: [bool; 3] = [false; 3];
        const ALWAYS: [bool; 3] = [true; 3];
        let rows: [(&str, u32, &[u8], [bool; 3]); 12] = [
            ("mov rcx, [rax+8]", 64, &[0x48, 0x8B, 0x48, 0x08], ALWAYS),
            (
                "cmp rsp, [r14+0x10]",
                64,
                &[0x49, 0x3B, 0x66, 0x10],
                [true, false, false],
            ),
            (
                "mov rcx, [rbp+8]",
                64,
                &[0x48, 0x8B, 0x4D, 0x08],
                [false, true, false],
            ),
            (
                "mov ecx, [ebp+8]",
                32,
                &[0x8B, 0x4D, 0x08],
                [false, true, false],
            ),
            (
                "mov rcx, [rsp+8]",
                64,
                &[0x48, 0x8B, 0x4C, 0x24, 0x08],
                NEVER,
            ),
            ("mov ecx, [esp+8]", 32, &[0x8B, 0x4C, 0x24, 0x08], NEVER),
            (
                "mov rcx, [rip+0x10]",
                64,
                &[0x48, 0x8B, 0x0D, 0x10, 0, 0, 0],
                NEVER,
            ),
            (
                "mov ecx, [0x1000]",
                32,
                &[0x8B, 0x0D, 0x00, 0x10, 0, 0],
                NEVER,
            ),
            // An index can be anything, whatever the base is.
            (
                "mov rcx, [rsp+rax*8]",
                64,
                &[0x48, 0x8B, 0x0C, 0xC4],
                ALWAYS,
            ),
            (
                "mov rcx, [r14+rax*8]",
                64,
                &[0x49, 0x8B, 0x0C, 0xC6],
                ALWAYS,
            ),
            ("lea rcx, [rax+8]", 64, &[0x48, 0x8D, 0x48, 0x08], NEVER),
            ("rep movsb", 64, &[0xF3, 0xA4], ALWAYS),
        ];
        for (what, bits, bytes, [any_r14, any_rbp, neither]) in rows {
            let instr = Decoder::with_ip(bits, bytes, TEXT_VA, DecoderOptions::NONE).decode();
            assert_eq!(instr.len(), bytes.len(), "{what}");
            let faults = |goroutine, frame| may_fault(&instr, FaultsInPlace { goroutine, frame });
            assert_eq!(
                faults(false, true),
                any_r14,
                "{what}: R14 may hold anything"
            );
            assert_eq!(
                faults(true, false),
                any_rbp,
                "{what}: RBP may hold anything"
            );
            assert_eq!(faults(true, true), neither, "{what}: both hold an address");
            assert_eq!(faults(false, false), any_r14 || any_rbp, "{what}: both may");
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
            faults_in_place: None,
            reached: None,
            entered: None,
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
        let nothing = sweep(&[], 0x1000, 64, &no_seeds());
        let parts = Parts {
            sweep: &nothing,
            referenced: None,
            named: &[],
            cases: &[],
            certain: None,
            elsewhere: &[],
            from_elsewhere: &FromOtherCode::default(),
        };
        let got = tainted_ranges(&[0x1150, 0x1160, 0x1250], &starts, &text, &parts);
        assert_eq!(got, vec![(0x1100, 0x1200), (0x1200, 0x1300)]);
        // What lies in front of the first start is a range too.
        let later: BTreeSet<u64> = [0x1100].into_iter().collect();
        assert_eq!(
            tainted_ranges(&[0x1010], &later, &text, &parts),
            vec![(0x1000, 0x1100)]
        );
        assert_eq!(tainted_ranges(&[], &starts, &text, &parts), vec![]);
        // It is a range like the others where the file says what is referred to: a
        // function if something refers to where it starts, and else a part of one that
        // is not known.
        let referred_to: BTreeSet<u64> = [0x1100].into_iter().collect();
        let parts = Parts {
            referenced: Some(&referred_to),
            ..parts
        };
        assert_eq!(
            tainted_ranges(&[0x1150], &later, &text, &parts),
            vec![(0x1000, 0x1100), (0x1100, 0x1300)]
        );
        let referred_to: BTreeSet<u64> = [0x1000, 0x1100].into_iter().collect();
        let parts = Parts {
            referenced: Some(&referred_to),
            ..parts
        };
        assert_eq!(
            tainted_ranges(&[0x1150], &later, &text, &parts),
            vec![(0x1100, 0x1300)]
        );
    }

    /// Four ranges of 0x20 bytes each, with a jump of unknown targets at the start of the
    /// first and `pieces` of code at their places; the ranges that are tainted, by their
    /// number. `referenced` and `named` are numbers of ranges too.
    fn parts_tainted(
        pieces: &[(usize, &[u8])],
        referenced: Option<&[u64]>,
        named: &[(u64, u64)],
    ) -> Vec<u64> {
        let mut code = vec![0xCCu8; 0x80];
        code[..2].copy_from_slice(&[0xFF, 0xE0]); // jmp rax
        for (at, bytes) in pieces {
            code[*at..*at + bytes.len()].copy_from_slice(bytes);
        }
        let start_of = |range: u64| TEXT_VA + range * 0x20;
        let starts: BTreeSet<u64> = (0..4).map(start_of).collect();
        let swept = sweep(&code, TEXT_VA, 64, &starts);
        let referenced: Option<BTreeSet<u64>> =
            referenced.map(|ranges| ranges.iter().map(|&range| start_of(range)).collect());
        let named: Vec<(u64, u64)> = named
            .iter()
            .map(|&(part, whole)| (start_of(part), start_of(whole)))
            .collect();
        let parts = Parts {
            sweep: &swept,
            referenced: referenced.as_ref(),
            named: &named,
            cases: &[],
            certain: None,
            elsewhere: &[],
            from_elsewhere: &FromOtherCode::default(),
        };
        tainted_ranges(&[TEXT_VA], &starts, &region(&code), &parts)
            .into_iter()
            .map(|(start, end)| {
                assert_eq!(end, start + 0x20);
                (start - TEXT_VA) / 0x20
            })
            .collect()
    }

    /// `opcode` and a 32-bit distance: an instruction at `at` that goes to `to`.
    fn goes(opcode: &[u8], at: usize, to: usize) -> Vec<u8> {
        let distance = to as i32 - (at + opcode.len() + 4) as i32;
        [opcode, &distance.to_le_bytes()].concat()
    }

    const JMP: [u8; 1] = [0xE9];
    const JNE: [u8; 2] = [0x0F, 0x85];
    const CALL: [u8; 1] = [0xE8];

    /// A jump from one range into the interior of another makes the two parts of one
    /// function, whichever way it goes, and so on from part to part. A call does not.
    #[test]
    fn a_jump_into_the_interior_of_a_range_joins_two_ranges() {
        let everything: [u64; 4] = [0, 1, 2, 3];
        let tainted = |pieces: &[(usize, &[u8])]| parts_tainted(pieces, Some(&everything), &[]);
        assert_eq!(tainted(&[]), [0]);
        // The second range jumps back into the first; the first jumps into the second.
        assert_eq!(tainted(&[(0x24, &goes(&JMP, 0x24, 0x08))]), [0, 1]);
        assert_eq!(tainted(&[(0x04, &goes(&JNE, 0x04, 0x28))]), [0, 1]);
        // From part to part.
        assert_eq!(
            tainted(&[
                (0x24, &goes(&JMP, 0x24, 0x08)),
                (0x64, &goes(&JNE, 0x64, 0x2c))
            ]),
            [0, 1, 3]
        );
        // Ranges that are joined with each other and not with the one that has the jump.
        assert_eq!(tainted(&[(0x44, &goes(&JMP, 0x44, 0x68))]), [0]);
        // A call into the interior, and a jump to the start of a function.
        assert_eq!(tainted(&[(0x24, &goes(&CALL, 0x24, 0x08))]), [0]);
        assert_eq!(tainted(&[(0x04, &goes(&JNE, 0x04, 0x20))]), [0]);
    }

    /// A range that nothing refers to as to a function is a part of the range that jumps
    /// to its start. Where the file does not say what is referred to, a jump to a start
    /// says nothing.
    #[test]
    fn a_jump_to_a_start_that_nothing_refers_to_joins_two_ranges() {
        let to_the_second: [(usize, &[u8]); 1] = [(0x04, &goes(&JNE, 0x04, 0x20))];
        // (The two last ranges are functions throughout.)
        assert_eq!(parts_tainted(&to_the_second, Some(&[0, 2, 3]), &[]), [0, 1]);
        assert_eq!(parts_tainted(&to_the_second, Some(&[0, 1, 2, 3]), &[]), [0]);
        assert_eq!(parts_tainted(&to_the_second, None, &[]), [0]);
        // Called from the third range, the second is a function.
        let called = [to_the_second[0], (0x44, &goes(&CALL, 0x44, 0x20))];
        assert_eq!(parts_tainted(&called, Some(&[0, 2, 3]), &[]), [0]);
        // The jump may come from the part as well: the first is no function then.
        let from_the_second: [(usize, &[u8]); 1] = [(0x24, &goes(&JMP, 0x24, 0x00))];
        assert_eq!(
            parts_tainted(&from_the_second, Some(&[1, 2, 3]), &[]),
            [0, 1]
        );
    }

    /// A jump through a table that was read is a jump to each place the table names: into
    /// the interior of another range, or to its start.
    #[test]
    fn the_case_of_a_table_joins_two_ranges_like_a_jump() {
        // [`parts_tainted`] with what the tables say: a jump at `at` of the text that goes
        // to `to` through its table.
        let tainted = |cases: &[(u64, u64)], referenced: &[u64]| {
            let mut code = vec![0xCCu8; 0x80];
            code[..2].copy_from_slice(&[0xFF, 0xE0]); // jmp rax
            let start_of = |range: u64| TEXT_VA + range * 0x20;
            let starts: BTreeSet<u64> = (0..4).map(start_of).collect();
            let swept = sweep(&code, TEXT_VA, 64, &starts);
            let referenced: BTreeSet<u64> =
                referenced.iter().map(|&range| start_of(range)).collect();
            let cases: Vec<(u64, u64)> = cases
                .iter()
                .map(|&(at, to)| (TEXT_VA + at, TEXT_VA + to))
                .collect();
            let parts = Parts {
                sweep: &swept,
                referenced: Some(&referenced),
                named: &[],
                cases: &cases,
                certain: None,
                elsewhere: &[],
                from_elsewhere: &FromOtherCode::default(),
            };
            tainted_ranges(&[TEXT_VA], &starts, &region(&code), &parts)
                .into_iter()
                .map(|(start, _)| (start - TEXT_VA) / 0x20)
                .collect::<Vec<u64>>()
        };
        let everything: [u64; 4] = [0, 1, 2, 3];
        assert_eq!(tainted(&[], &everything), [0]);
        // From the range with the unknown jump into the interior of the second, and from
        // the third into the interior of the first.
        assert_eq!(tainted(&[(0x10, 0x28)], &everything), [0, 1]);
        assert_eq!(tainted(&[(0x50, 0x08)], &everything), [0, 2]);
        // A case within the range of its jump, and one between two other ranges.
        assert_eq!(tainted(&[(0x10, 0x18)], &everything), [0]);
        assert_eq!(tainted(&[(0x50, 0x68)], &everything), [0]);
        // To the start of a range: a part if nothing refers to it, and else a function
        // that the table is a list of.
        assert_eq!(tainted(&[(0x10, 0x20)], &everything), [0]);
        assert_eq!(tainted(&[(0x10, 0x20)], &[0, 2, 3]), [0, 1]);
    }

    /// A call makes a function of what it calls, and a jump leads from one range to
    /// another, only where they stand in code that is certain. A jump joins two ranges
    /// wherever it is read.
    #[test]
    fn what_is_read_outside_certain_code_accounts_for_nothing() {
        // Four ranges as in [`parts_tainted`], of which the third is no code for
        // certain, with the jump of unknown targets at `unknown`.
        let tainted = |pieces: &[(usize, &[u8])], referenced: &[u64], unknown: usize| {
            let mut code = vec![0xCCu8; 0x80];
            for (at, bytes) in pieces {
                code[*at..*at + bytes.len()].copy_from_slice(bytes);
            }
            code[unknown..unknown + 2].copy_from_slice(&[0xFF, 0xE0]); // jmp rax
            let start_of = |range: u64| TEXT_VA + range * 0x20;
            let starts: BTreeSet<u64> = (0..4).map(start_of).collect();
            let swept = sweep(&code, TEXT_VA, 64, &starts);
            let referenced: BTreeSet<u64> = referenced.iter().map(|&r| start_of(r)).collect();
            let certain = |at: u64| !(start_of(2)..start_of(3)).contains(&at);
            let parts = Parts {
                sweep: &swept,
                referenced: Some(&referenced),
                named: &[],
                cases: &[],
                certain: Some(&certain),
                elsewhere: &[],
                from_elsewhere: &FromOtherCode::default(),
            };
            tainted_ranges(&[TEXT_VA + unknown as u64], &starts, &region(&code), &parts)
                .into_iter()
                .map(|(start, _)| (start - TEXT_VA) / 0x20)
                .collect::<Vec<u64>>()
        };
        let functions: [u64; 3] = [0, 1, 2];
        // A call from the third range makes no function of the fourth. One from the
        // second does.
        let call = |from: usize| goes(&CALL, from, 0x60);
        assert_eq!(tainted(&[(0x44, &call(0x44))], &functions, 0), [0, 3]);
        assert_eq!(tainted(&[(0x24, &call(0x24))], &functions, 0), [0]);
        // A jump from there into the fourth, or to its start, does not lead to it.
        for to in [0x68, 0x60] {
            let jump = |from: usize| goes(&JMP, from, to);
            assert_eq!(tainted(&[(0x44, &jump(0x44))], &functions, 0), [0, 3]);
            assert_eq!(tainted(&[(0x24, &jump(0x24))], &functions, 0), [0]);
        }
        // It joins the two all the same: a jump of unknown targets in the third range
        // counts for the fourth.
        let everything: [u64; 4] = [0, 1, 2, 3];
        let joined = goes(&JMP, 0x48, 0x68);
        assert_eq!(tainted(&[(0x48, &joined)], &everything, 0x40), [2, 3]);
        assert_eq!(tainted(&[], &everything, 0x40), [2]);
    }

    /// The names of the file join two ranges, whatever refers to them.
    #[test]
    fn a_name_joins_two_ranges() {
        let everything: [u64; 4] = [0, 1, 2, 3];
        assert_eq!(parts_tainted(&[], Some(&everything), &[(2, 0)]), [0, 2]);
        assert_eq!(parts_tainted(&[], None, &[(2, 0)]), [0, 2]);
        assert_eq!(parts_tainted(&[], Some(&everything), &[(2, 3)]), [0]);
    }

    /// A range that nothing refers to, and that no jump and no name joins with another,
    /// may be a part of any function: it counts with the one whose jump is not known.
    #[test]
    fn a_range_that_nothing_leads_to_counts_with_every_unknown_jump() {
        assert_eq!(parts_tainted(&[], Some(&[0, 1, 2]), &[]), [0, 3]);
        assert_eq!(parts_tainted(&[], Some(&[0]), &[]), [0, 1, 2, 3]);
        // Not where the file does not say what is referred to.
        assert_eq!(parts_tainted(&[], None, &[]), [0]);
        // One that is called is a function, and one that is joined with another range
        // belongs to that.
        let called: [(usize, &[u8]); 1] = [(0x44, &goes(&CALL, 0x44, 0x60))];
        assert_eq!(parts_tainted(&called, Some(&[0, 1, 2]), &[]), [0]);
        let joined: [(usize, &[u8]); 1] = [(0x44, &goes(&JMP, 0x44, 0x68))];
        assert_eq!(parts_tainted(&joined, Some(&[0, 1, 2]), &[]), [0]);
    }

    /// What accounts for a range is a function that leads to it. Two ranges that are
    /// joined with each other and with no function are parts of one that is not known,
    /// both of them.
    #[test]
    fn a_range_is_accounted_for_by_a_function_that_leads_to_it() {
        // The third range jumps into the interior of the fourth, or the fourth into
        // that of the third: either is a function, or neither.
        let into: [(usize, &[u8]); 1] = [(0x44, &goes(&JMP, 0x44, 0x68))];
        let back: [(usize, &[u8]); 1] = [(0x64, &goes(&JMP, 0x64, 0x48))];
        for joined in [into, back] {
            assert_eq!(parts_tainted(&joined, Some(&[0, 1, 2]), &[]), [0]);
            assert_eq!(parts_tainted(&joined, Some(&[0, 1, 3]), &[]), [0]);
            assert_eq!(parts_tainted(&joined, Some(&[0, 1]), &[]), [0, 2, 3]);
        }
        // So with a name.
        assert_eq!(parts_tainted(&[], Some(&[0, 1, 2]), &[(3, 2)]), [0]);
        assert_eq!(parts_tainted(&[], Some(&[0, 1, 3]), &[(3, 2)]), [0]);
        assert_eq!(parts_tainted(&[], Some(&[0, 1]), &[(3, 2)]), [0, 2, 3]);

        // The range that jumps to the start of another leads to it, if it is led to
        // itself.
        let to_the_start: [(usize, &[u8]); 1] = [(0x44, &goes(&JMP, 0x44, 0x60))];
        assert_eq!(parts_tainted(&to_the_start, Some(&[0, 1, 2]), &[]), [0]);
        assert_eq!(parts_tainted(&to_the_start, Some(&[0, 1]), &[]), [0, 2, 3]);
        // It is not led to by the range it jumps to: the second range, a function, jumps
        // to the start of the fourth as well, which says nothing of the third.
        let two: [(usize, &[u8]); 2] = [to_the_start[0], (0x24, &goes(&JNE, 0x24, 0x60))];
        assert_eq!(parts_tainted(&two, Some(&[0, 1]), &[]), [0, 2]);
        // And so on from range to range: the second leads to the third, that to the
        // fourth.
        let chain: [(usize, &[u8]); 2] = [
            (0x24, &goes(&JMP, 0x24, 0x40)),
            (0x44, &goes(&JMP, 0x44, 0x60)),
        ];
        assert_eq!(parts_tainted(&chain, Some(&[0, 1]), &[]), [0]);
    }

    /// The ranges of the text that are tainted, by their number, in a file with a second
    /// code section: the text is four ranges of 0x20 bytes with `pieces` at their places
    /// and no jump of unknown targets unless a piece is one; the other section is 0x40
    /// bytes at [`OTHER_VA`] with `other` at their places and function starts at
    /// `other_starts` (distances from its start). `referenced` are addresses.
    fn tainted_across(
        pieces: &[(usize, &[u8])],
        other: &[(usize, &[u8])],
        other_starts: &[u64],
        referenced: &[u64],
    ) -> Vec<u64> {
        let filled = |pieces: &[(usize, &[u8])], len: usize| {
            let mut code = vec![0xCCu8; len];
            for (at, bytes) in pieces {
                code[*at..*at + bytes.len()].copy_from_slice(bytes);
            }
            code
        };
        let (code, other) = (filled(pieces, 0x80), filled(other, 0x40));
        let text = region(&code);
        let mut starts: BTreeSet<u64> = (0..4).map(|range| TEXT_VA + range * 0x20).collect();
        let swept = sweep(&code, TEXT_VA, 64, &starts);
        starts.extend(other_starts.iter().map(|at| OTHER_VA + at));
        let nothing = FlatImage {
            base: 0,
            bytes: Vec::new(),
        };
        let elsewhere = [(OTHER_VA, OTHER_VA + other.len() as u64)];
        let scan = OtherCodeScan {
            text: &text,
            text_sweep: &swept,
            image: &nothing,
            other_code: &elsewhere,
            executable: &[],
            bitness: 64,
            absolute_addresses: false,
        };
        let from_elsewhere =
            targets_from_other_code(&scan, &other, OTHER_VA, &no_seeds(), &starts, &|_| true);
        let unresolved: Vec<u64> = swept
            .instructions
            .iter()
            .filter(|instr| through_a_table(instr))
            .map(|instr| instr.ip())
            .collect();
        let referenced: BTreeSet<u64> = referenced.iter().copied().collect();
        let parts = Parts {
            sweep: &swept,
            referenced: Some(&referenced),
            named: &[],
            cases: &[],
            certain: None,
            elsewhere: &elsewhere,
            from_elsewhere: &from_elsewhere,
        };
        tainted_ranges(&unresolved, &starts, &text, &parts)
            .into_iter()
            .map(|(start, end)| {
                assert_eq!(end, start + 0x20);
                (start - TEXT_VA) / 0x20
            })
            .collect()
    }

    /// `opcode` and a 32-bit distance: an instruction at the address `at` that goes to
    /// the address `to`.
    fn goes_to(opcode: &[u8], at: u64, to: u64) -> Vec<u8> {
        goes(opcode, at as usize, to as usize)
    }

    const JMP_RAX: [u8; 2] = [0xFF, 0xE0];
    /// No range.
    const NONE: [u64; 0] = [];

    /// A function can have a part in another section. A jump of unknown targets there is
    /// one of the function, and the part in the text is tainted for it.
    #[test]
    fn a_jump_of_unknown_targets_in_another_section_taints_the_part_in_the_text() {
        // Every range of the text is a function, so that none counts for being alone.
        let functions: Vec<u64> = (0..4).map(|range| TEXT_VA + range * 0x20).collect();
        let jump_elsewhere: (usize, &[u8]) = (0x10, &JMP_RAX);
        // The second range of the text jumps into the interior of the other section.
        let into = goes_to(&JNE, TEXT_VA + 0x24, OTHER_VA + 0x08);
        let from_the_text: (usize, &[u8]) = (0x24, &into);
        assert_eq!(
            tainted_across(&[from_the_text], &[jump_elsewhere], &[0], &functions),
            [1]
        );
        // Not without the jump of unknown targets, and not without the way there.
        assert_eq!(
            tainted_across(&[from_the_text], &[], &[0], &functions),
            NONE
        );
        assert_eq!(
            tainted_across(&[], &[jump_elsewhere], &[0], &functions),
            NONE
        );
        // The code there jumps into the interior of the third range of the text.
        let back = goes_to(&JMP, OTHER_VA + 0x04, TEXT_VA + 0x48);
        assert_eq!(
            tainted_across(&[], &[(0x04, &back), jump_elsewhere], &[0], &functions),
            [2]
        );
        // A call does not make two ranges one function, whichever way it goes.
        let call = goes_to(&CALL, TEXT_VA + 0x24, OTHER_VA + 0x08);
        let called = goes_to(&CALL, OTHER_VA + 0x04, TEXT_VA + 0x48);
        assert_eq!(
            tainted_across(
                &[(0x24, &call)],
                &[(0x04, &called), jump_elsewhere],
                &[0],
                &functions
            ),
            NONE
        );
        // The jump of unknown targets is in another function of the other section than
        // the one that the text is joined with.
        assert_eq!(
            tainted_across(
                &[from_the_text],
                &[(0x30, &JMP_RAX)],
                &[0, 0x20],
                &functions
            ),
            NONE
        );
        assert_eq!(
            tainted_across(&[from_the_text], &[(0x30, &JMP_RAX)], &[0], &functions),
            [1]
        );
        // Unless the one jumps into the interior of the other.
        let on = goes_to(&JMP, OTHER_VA + 0x18, OTHER_VA + 0x28);
        assert_eq!(
            tainted_across(
                &[from_the_text],
                &[(0x18, &on), (0x30, &JMP_RAX)],
                &[0, 0x20],
                &functions
            ),
            [1]
        );
    }

    /// The parts of a function are joined through a part in another section: a jump of
    /// unknown targets in one range of the text counts for a second range of the text
    /// when both are joined with the same range elsewhere.
    #[test]
    fn two_ranges_of_the_text_are_joined_through_a_part_in_another_section() {
        let functions: Vec<u64> = (0..4).map(|range| TEXT_VA + range * 0x20).collect();
        let jump: (usize, &[u8]) = (0x00, &JMP_RAX);
        let into = goes_to(&JNE, TEXT_VA + 0x04, OTHER_VA + 0x08);
        let back = goes_to(&JMP, OTHER_VA + 0x10, TEXT_VA + 0x68);
        assert_eq!(
            tainted_across(&[jump, (0x04, &into)], &[(0x10, &back)], &[], &functions),
            [0, 3]
        );
        // The two are not joined when the code elsewhere is two functions.
        assert_eq!(
            tainted_across(
                &[jump, (0x04, &into)],
                &[(0x10, &back)],
                &[0, 0x10],
                &functions
            ),
            [0]
        );
        assert_eq!(
            tainted_across(&[jump], &[(0x10, &back)], &[], &functions),
            [0]
        );
    }

    /// A jump to the start of a range in another section, and one from there to the start
    /// of a range of the text, join the two when nothing refers to that start as to a
    /// function. What the code elsewhere calls is a function.
    #[test]
    fn a_jump_to_a_start_joins_across_sections_when_nothing_refers_to_the_start() {
        let functions: Vec<u64> = (0..4).map(|range| TEXT_VA + range * 0x20).collect();
        let jump_elsewhere: (usize, &[u8]) = (0x30, &JMP_RAX);
        // The second range of the text jumps to the start of the second function of the
        // other section, which has the jump.
        let to_a_start = goes_to(&JNE, TEXT_VA + 0x24, OTHER_VA + 0x20);
        let pieces: [(usize, &[u8]); 1] = [(0x24, &to_a_start)];
        assert_eq!(
            tainted_across(&pieces, &[jump_elsewhere], &[0, 0x20], &functions),
            [1]
        );
        // Something refers to that start: it is a function, and the jump a call of it.
        let with_it = [functions.as_slice(), &[OTHER_VA + 0x20]].concat();
        assert_eq!(
            tainted_across(&pieces, &[jump_elsewhere], &[0, 0x20], &with_it),
            NONE
        );
        // So it is when the code elsewhere calls it.
        let call = goes_to(&CALL, OTHER_VA + 0x04, OTHER_VA + 0x20);
        assert_eq!(
            tainted_across(
                &pieces,
                &[(0x04, &call), jump_elsewhere],
                &[0, 0x20],
                &functions
            ),
            NONE
        );
        // The start of the section is a start like the others, whether the file names a
        // function there or not.
        let to_the_section = goes_to(&JNE, TEXT_VA + 0x24, OTHER_VA);
        let pieces: [(usize, &[u8]); 1] = [(0x24, &to_the_section)];
        let (unnamed, named): (&[u64], &[u64]) = (&[], &[0]);
        for starts in [unnamed, named] {
            assert_eq!(
                tainted_across(&pieces, &[(0x10, &JMP_RAX)], starts, &functions),
                [1]
            );
        }
        // From the code elsewhere to the start of a range of the text: the third range
        // is a function when something refers to it, and when the code elsewhere calls it.
        let to_the_text = goes_to(&JMP, OTHER_VA + 0x04, TEXT_VA + 0x40);
        let others: Vec<u64> = [0, 1, 3]
            .iter()
            .map(|range| TEXT_VA + range * 0x20)
            .collect();
        assert_eq!(
            tainted_across(
                &[],
                &[(0x04, &to_the_text), (0x10, &JMP_RAX)],
                &[],
                &functions
            ),
            NONE
        );
        assert_eq!(
            tainted_across(&[], &[(0x04, &to_the_text), (0x10, &JMP_RAX)], &[], &others),
            [2]
        );
        let calls_it = goes_to(&CALL, OTHER_VA + 0x18, TEXT_VA + 0x40);
        assert_eq!(
            tainted_across(
                &[],
                &[(0x04, &to_the_text), (0x10, &JMP_RAX), (0x18, &calls_it)],
                &[],
                &others
            ),
            NONE
        );
    }

    /// A range of the text that nothing refers to and nothing joins with another counts
    /// with a jump of unknown targets in another section as with one in the text.
    #[test]
    fn a_range_that_nothing_leads_to_counts_with_an_unknown_jump_elsewhere() {
        let three: Vec<u64> = (0..3).map(|range| TEXT_VA + range * 0x20).collect();
        assert_eq!(tainted_across(&[], &[(0x10, &JMP_RAX)], &[0], &three), [3]);
        assert_eq!(tainted_across(&[], &[], &[0], &three), NONE);
        // What the code elsewhere calls is a function.
        let call = goes_to(&CALL, OTHER_VA + 0x04, TEXT_VA + 0x60);
        assert_eq!(
            tainted_across(&[], &[(0x04, &call), (0x10, &JMP_RAX)], &[0], &three),
            NONE
        );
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
