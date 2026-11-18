//! Windows x64 unwind information for the code a coverage rewrite adds.
//!
//! # The problem
//!
//! A 64-bit Windows image lists every function that has a stack frame in its function table
//! (data directory 3, usually the `.pdata` section): `RUNTIME_FUNCTION { BeginAddress,
//! EndAddress, UnwindInfoAddress }` records sorted by address, each pointing at an
//! `UNWIND_INFO` that says how the prologue built the frame. To get from an address to its
//! caller (to dispatch an exception, to unwind for `catch` or `__except`, or just to print a
//! backtrace) the system looks the address up there. An address with *no* entry is taken to
//! be in a leaf function, with the return address at `[rsp]`.
//!
//! A coverage rewrite overwrites the first instructions of every basic block with a jump to
//! a trampoline in a new section. The trampoline saves a few registers, counts the edge,
//! restores the registers, runs the *displaced* instructions and jumps back. None of that
//! code had a function table entry, so:
//!
//! * a fault at a displaced instruction (a bad pointer, a guard page) was unwound as if it
//!   had happened in a leaf function, with whatever happened to be at `[rsp]` as the return
//!   address: the handlers of the callers were never found;
//! * on Windows itself the patched block start is a problem even without a fault. Before
//!   it uses the unwind codes, the unwinder reads the code at the address to see whether it
//!   is inside an epilogue, and an unconditional jump to an address that is not part of the
//!   same function *is* one for it (a tail call). A return address that happens to be a
//!   patched block start therefore looked like the last instruction of an epilogue, and the
//!   frame was popped as if nothing were on the stack any more. "Part of the same function"
//!   is decided by looking the jump target up in the function table and comparing the
//!   primary entries, so the cure is the same: the trampoline needs an entry that leads
//!   back to the function it belongs to.
//!
//! # What this module writes
//!
//! A new function table in the added section, made of every original entry followed by
//! entries for the trampolines (the added section lies above all others, so the table stays
//! sorted), and the unwind information those entries point at. The exception directory is
//! pointed at the new table; the original table and all original unwind information stay
//! where they are and are referred to, never copied or changed.
//!
//! A trampoline is described piece by piece, and only where the description is exact:
//!
//! * **Displaced instructions behind the prologue** run with exactly the frame of their
//!   function, so their entry has an `UNWIND_INFO` with `UNW_FLAG_CHAININFO` and no codes of
//!   its own: "unwind this like the original function". The first instruction of the
//!   trampoline (which runs before anything is pushed) gets the same entry, which is what
//!   makes the jump at the patched block start a jump within the function.
//! * **The first block of a function** runs the start of its prologue in the trampoline.
//!   The copies are byte for byte the originals and as far from the start of their entry as
//!   the originals are from the start of the function, so the entry gets the function's own
//!   unwind codes for those instructions, at the function's offsets: the function's unwind
//!   information cut off where the window ends, without its handler. What the window holds
//!   behind the prologue is chained like any other displaced instruction.
//! * **The trampoline's own save code**, from behind the instruction that lowers the stack
//!   pointer up to and including the first one that gives some of it back, runs with the
//!   function's frame plus what the trampoline pushed. Its entry lists the trampoline's
//!   allocations followed by a copy of the function's unwind codes, all of them in force
//!   (in leaf code and in front of a prologue: the allocations alone, from the first byte
//!   of the trampoline). It is a copy and not a chained record because a chained record
//!   takes the establisher frame from the lowered stack pointer, and would hand that to the
//!   function's language handler. The copy has no handler: an exception raised in the save
//!   code itself (a stack overflow; no instruction of the program runs there) is not
//!   offered to the handler of the function the block is in, only to those of its callers.
//!   In a function that saved registers with `mov` and has no frame register the unwinder
//!   looks for them relative to the stack pointer it starts with, so there every depth of
//!   the save code gets unwind information of its own, with the save offsets that much
//!   larger.
//!
//! # How "exact" is decided
//!
//! The unwinder does not only read unwind codes. It first scans the machine code at the
//! address: `add rsp, n` or `lea rsp, [frame + n]`, then any number of `pop`, then `ret` or
//! a jump out of the function means "inside an epilogue", and those instructions are then
//! simulated instead of the unwind codes being used. A displaced copy of the start of an
//! epilogue ends in a jump back to the rest of it, which is a jump *within* the function, so
//! the same bytes are judged differently in the trampoline than in the original.
//!
//! [`scan`] is that decision, written after the algorithm in Microsoft's published sources
//! (the Windows Research Kernel's `RtlVirtualUnwind`, and the port of a later version of it
//! in the .NET runtime's `unwinder.cpp`; both variants of the one difference between them
//! are evaluated). For every instruction in a trampoline the decision the unwinder will take
//! there is compared with the decision it took for the same instruction in the original
//! image. An instruction is given an entry only if both are the same, or if they can be
//! shown to compute the same thing (a complete epilogue against the unwind codes it
//! mirrors, see [`epilogue_undoes_frame`]). Anything else stays without an entry, as before
//! the rewrite, and is counted in [`UnwindStats`]: no description rather than a wrong one.
//!
//! # What is not described
//!
//! At these instructions the unwinder finds no entry, as it did everywhere in a trampoline
//! before, and is wrong unless nothing but a return address is on the stack:
//!
//! * Hook trampolines and the persistent-mode wrapper: they call out with a realigned stack.
//! * The restore code, the three instructions that give the trampoline's stack back (`pop
//!   rax; popfq; lea rsp, [rsp + 128]`). Each runs at a depth of its own and would need a
//!   function table entry of its own, which would double the table; none of them can fault.
//! * The instruction that follows the push of a relocated `call` (`add [rsp], delta`, which
//!   turns the pushed address into the return address). The jump to the callee behind it
//!   needs no entry: the return address is at `[rsp]`, which is exactly what "no entry"
//!   means.
//! * An epilogue that the window cuts in two. Its first instruction is described when the
//!   instruction itself tells the unwinder that the frame is still whole (an `add rsp, n`
//!   or `lea rsp, [frame + n]` that undoes what the unwind codes say was allocated); what
//!   follows it in the window is not, and neither is a jump back into the rest of an
//!   epilogue.
//! * The jump back from a window that ends inside a prologue, and a prologue instruction
//!   that the unwinder takes for the start of an epilogue once the jump back follows it:
//!   `add rsp, -128`, which is how GCC allocates 128 bytes.
//! * Blocks that start in the middle of a prologue or where the unwinder sees a partly
//!   executed epilogue (a jump to a separately described cold part of the same function is
//!   one for it, in the original too), and blocks in functions whose unwind data cannot be
//!   read or is not version 1. They get no entry at all.
//! * The save code in a function whose own unwind information is chained or describes an
//!   interrupt frame.
//!
//! And one thing is described but cannot be right:
//!
//! * A handler *scope*. The function's language handler is called for a fault at a
//!   displaced instruction, as it is for the original instruction, but it is given the
//!   trampoline address, which is in none of the ranges (`__try` bodies, call sites, state
//!   maps) its tables list. `__C_specific_handler` then finds no scope: the fault is seen
//!   by the handlers of the callers, not by a `__try` in the same function that guards that
//!   instruction. GCC's handler leaves exceptions that are not its own alone, wherever
//!   they come from. A handler that maps every address to a state (the C++ handlers of
//!   MSVC, in code compiled to catch faults) is given an address its map does not cover;
//!   what it makes of that has not been tried.
//!
//! Everything read from the input goes through [`Image`], which only hands out bytes the
//! file really stores; offsets are added with overflow checks. A function table that is
//! not sorted, overlaps, or lies outside the file is left alone (with a warning) and the
//! image is written as it would have been without this module.

use std::collections::HashMap;

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    Register,
};

use crate::disasm::BasicBlock;
use crate::pe::PeContext;
use crate::trampoline::Trampoline;
use crate::x86_reloc::{CallPolicy, relocate_displaced};

/// Index of the exception directory (the function table) in the data directories.
const EXCEPTION_DIRECTORY: usize = 3;
/// Size of one `RUNTIME_FUNCTION`.
const RUNTIME_FUNCTION_SIZE: usize = 12;

const UNW_FLAG_EHANDLER: u8 = 1;
const UNW_FLAG_UHANDLER: u8 = 2;
const UNW_FLAG_CHAININFO: u8 = 4;

const UWOP_PUSH_NONVOL: u8 = 0;
const UWOP_ALLOC_LARGE: u8 = 1;
const UWOP_ALLOC_SMALL: u8 = 2;
const UWOP_SET_FPREG: u8 = 3;
const UWOP_SAVE_NONVOL: u8 = 4;
const UWOP_SAVE_NONVOL_FAR: u8 = 5;
const UWOP_SAVE_XMM128: u8 = 8;
const UWOP_SAVE_XMM128_FAR: u8 = 9;
const UWOP_PUSH_MACHFRAME: u8 = 10;

/// How many chained records the system follows before it gives up (`UNWIND_CHAIN_LIMIT`).
const CHAIN_LIMIT: usize = 32;
/// The trampoline's own code is a few dozen instructions; anything longer is not ours.
const MAX_OWN_INSTRUCTIONS: usize = 64;

// ---------------------------------------------------------------------------------------
// Reading the image
// ---------------------------------------------------------------------------------------

/// The bytes of an image by relative virtual address. Only what the file stores can be
/// read: an address in the zero-filled tail of a section, or in no section at all, yields
/// `None`, and so does a range that runs out of its section.
struct Image<'a> {
    data: &'a [u8],
    /// `(first RVA, file offset, stored bytes)` of each section.
    sections: Vec<(u32, usize, usize)>,
}

impl<'a> Image<'a> {
    fn new(data: &'a [u8], ctx: &PeContext) -> Self {
        let sections = ctx
            .sections
            .iter()
            .filter_map(|s| {
                let rva = u32::try_from(s.virtual_address.checked_sub(ctx.image_base)?).ok()?;
                let stored = s.raw_size.min(s.virtual_size);
                Some((
                    rva,
                    usize::try_from(s.raw_offset).ok()?,
                    usize::try_from(stored).ok()?,
                ))
            })
            .collect();
        Self { data, sections }
    }

    /// The stored bytes from `rva` to the end of its section.
    fn from(&self, rva: u32) -> Option<&'a [u8]> {
        for &(start, offset, stored) in &self.sections {
            let Some(delta) = rva.checked_sub(start) else {
                continue;
            };
            let delta = delta as usize;
            if delta >= stored {
                continue;
            }
            let begin = offset.checked_add(delta)?;
            let end = offset.checked_add(stored)?.min(self.data.len());
            return self.data.get(begin..end).filter(|b| !b.is_empty());
        }
        None
    }

    fn read(&self, rva: u32, len: usize) -> Option<&'a [u8]> {
        if len == 0 {
            // Nothing to read, even where a section ends (unwind information without
            // codes can be the last four bytes of one).
            return Some(&[]);
        }
        self.from(rva)?.get(..len)
    }
}

fn le_u32(bytes: &[u8]) -> u32 {
    let mut word = [0u8; 4];
    word.copy_from_slice(&bytes[..4]);
    u32::from_le_bytes(word)
}

/// The RVA and size of the function table, if the image has an exception directory.
pub fn exception_directory(data: &[u8], ctx: &PeContext) -> Option<(u32, u32)> {
    let entry = crate::pe::data_directory_offset(data, ctx, EXCEPTION_DIRECTORY).ok()?;
    let field = data.get(entry..entry.checked_add(8)?)?;
    let (rva, size) = (le_u32(field), le_u32(&field[4..]));
    (rva != 0 && size != 0).then_some((rva, size))
}

/// One record of the function table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFunction {
    pub begin: u32,
    pub end: u32,
    pub unwind_info: u32,
}

impl RuntimeFunction {
    fn parse(bytes: &[u8]) -> Self {
        Self {
            begin: le_u32(bytes),
            end: le_u32(&bytes[4..]),
            unwind_info: le_u32(&bytes[8..]),
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.begin.to_le_bytes());
        out.extend_from_slice(&self.end.to_le_bytes());
        out.extend_from_slice(&self.unwind_info.to_le_bytes());
    }
}

/// Read the function table at `rva` and check that it is one the system can search: whole
/// records, each a non-empty range below `image_end`, in ascending order without overlap.
/// All-zero records at the end (padding some linkers leave) are dropped.
fn read_function_table(
    image: &Image<'_>,
    rva: u32,
    size: u32,
    image_end: u32,
) -> Result<Vec<RuntimeFunction>, String> {
    let size = size as usize;
    if !size.is_multiple_of(RUNTIME_FUNCTION_SIZE) {
        return Err(format!(
            "its size ({size} bytes) is not a multiple of {RUNTIME_FUNCTION_SIZE}"
        ));
    }
    let bytes = image
        .read(rva, size)
        .ok_or_else(|| format!("its {size} bytes at RVA 0x{rva:x} are not stored in the file"))?;
    let mut entries: Vec<RuntimeFunction> = bytes
        .as_chunks::<RUNTIME_FUNCTION_SIZE>()
        .0
        .iter()
        .map(|entry| RuntimeFunction::parse(entry))
        .collect();
    while entries
        .last()
        .is_some_and(|e| e.begin == 0 && e.end == 0 && e.unwind_info == 0)
    {
        entries.pop();
    }
    let mut previous_end = 0u32;
    for (i, e) in entries.iter().enumerate() {
        if e.begin >= e.end {
            return Err(format!(
                "entry {i} is empty or reversed (0x{:x}..0x{:x})",
                e.begin, e.end
            ));
        }
        if e.end > image_end {
            return Err(format!(
                "entry {i} (0x{:x}..0x{:x}) lies outside the image",
                e.begin, e.end
            ));
        }
        if e.begin < previous_end {
            return Err(format!(
                "entry {i} (0x{:x}..0x{:x}) is out of order or overlaps the one before it",
                e.begin, e.end
            ));
        }
        previous_end = e.end;
    }
    Ok(entries)
}

/// One operation of a prologue, as its unwind code describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    /// `push reg`
    Push(u8),
    /// `sub rsp, n`
    Alloc(u32),
    /// The frame register was set from the stack pointer.
    SetFp,
    /// A register stored in the frame with a `mov` (integer or XMM); found again relative
    /// to the frame, not to the stack pointer.
    Save,
    /// An interrupt frame.
    MachFrame,
}

/// An unwind code with the slots it occupies, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
struct UnwindCode {
    /// Offset in the prologue of the end of the instruction (the code applies from there).
    offset: u8,
    op: Op,
    slots: Vec<u16>,
}

/// A parsed `UNWIND_INFO`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct UnwindInfo {
    flags: u8,
    prolog: u8,
    frame_register: u8,
    frame_offset: u8,
    codes: Vec<UnwindCode>,
    /// The record this one continues (`UNW_FLAG_CHAININFO`).
    chained: Option<RuntimeFunction>,
}

/// Read version 1 unwind information. Version 2 (epilogue codes) and unknown operations
/// are an error: nothing is derived from data this module cannot interpret in full.
fn read_unwind_info(image: &Image<'_>, rva: u32) -> Result<UnwindInfo, String> {
    if rva & 1 != 0 {
        return Err(format!("0x{rva:x} is an indirect function table reference"));
    }
    let missing = || format!("unwind information at RVA 0x{rva:x} is not stored in the file");
    let header = image.read(rva, 4).ok_or_else(missing)?;
    let version = header[0] & 7;
    if version != 1 {
        return Err(format!(
            "unwind information at RVA 0x{rva:x} has version {version}"
        ));
    }
    let flags = header[0] >> 3;
    let count = header[2] as usize;
    let codes_rva = rva.checked_add(4).ok_or_else(missing)?;
    let raw = image.read(codes_rva, count * 2).ok_or_else(missing)?;
    let slots: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();

    let mut codes = Vec::new();
    let mut i = 0;
    while i < slots.len() {
        let slot = slots[i];
        let offset = (slot & 0xFF) as u8;
        let operation = ((slot >> 8) & 0xF) as u8;
        let info = (slot >> 12) as u8;
        let len = match (operation, info) {
            (UWOP_PUSH_NONVOL | UWOP_ALLOC_SMALL | UWOP_SET_FPREG | UWOP_PUSH_MACHFRAME, _) => 1,
            (UWOP_ALLOC_LARGE, 0) | (UWOP_SAVE_NONVOL | UWOP_SAVE_XMM128, _) => 2,
            (UWOP_ALLOC_LARGE, 1) | (UWOP_SAVE_NONVOL_FAR | UWOP_SAVE_XMM128_FAR, _) => 3,
            _ => {
                return Err(format!(
                    "unwind information at RVA 0x{rva:x} uses operation {operation} (with \
                     operation info {info}), which is not a version 1 unwind code"
                ));
            }
        };
        let end = i + len;
        if end > slots.len() {
            return Err(format!(
                "unwind information at RVA 0x{rva:x}: an unwind code runs past the code count"
            ));
        }
        // "Behind the prologue every code is in force" is what the rest of this module
        // goes by. The unwinder itself compares each code's offset, not the prologue size.
        if offset > header[1] {
            return Err(format!(
                "unwind information at RVA 0x{rva:x}: an unwind code takes effect {offset} \
                 bytes into a prologue of {} bytes",
                header[1]
            ));
        }
        let op = match operation {
            UWOP_PUSH_NONVOL => Op::Push(info),
            UWOP_ALLOC_SMALL => Op::Alloc(u32::from(info) * 8 + 8),
            UWOP_ALLOC_LARGE if info == 0 => Op::Alloc(u32::from(slots[i + 1]) * 8),
            UWOP_ALLOC_LARGE => Op::Alloc(u32::from(slots[i + 1]) | u32::from(slots[i + 2]) << 16),
            UWOP_SET_FPREG => Op::SetFp,
            UWOP_PUSH_MACHFRAME => Op::MachFrame,
            _ => Op::Save,
        };
        codes.push(UnwindCode {
            offset,
            op,
            slots: slots[i..end].to_vec(),
        });
        i = end;
    }

    let chained = if flags & UNW_FLAG_CHAININFO != 0 {
        if flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0 {
            return Err(format!(
                "unwind information at RVA 0x{rva:x} is chained and has a handler"
            ));
        }
        // The codes are padded to an even number of slots; the parent record follows.
        let at = (count + 1) & !1;
        let parent_rva = u32::try_from(at * 2)
            .ok()
            .and_then(|o| codes_rva.checked_add(o))
            .ok_or_else(missing)?;
        let parent = image
            .read(parent_rva, RUNTIME_FUNCTION_SIZE)
            .ok_or_else(missing)?;
        Some(RuntimeFunction::parse(parent))
    } else {
        None
    };

    Ok(UnwindInfo {
        flags,
        prolog: header[1],
        frame_register: header[3] & 0xF,
        frame_offset: header[3] >> 4,
        codes,
        chained,
    })
}

/// A function table entry with everything its unwind information leads to.
#[derive(Debug, Clone)]
struct Function {
    entry: RuntimeFunction,
    info: UnwindInfo,
    /// `BeginAddress` of the record at the end of the chain. The system calls two entries
    /// parts of one function when these are equal.
    primary_begin: u32,
    /// What the unwinder undoes for an address behind the prologue, in the order it does
    /// it: the operations of this record, then those of each record it is chained to.
    ops: Vec<Op>,
    /// `(BeginAddress, SizeOfProlog)` of each record this entry is chained to, up to the
    /// end of the chain.
    parents: Vec<(u32, u8)>,
}

impl Function {
    /// True if the unwinder applies every unwind code of the function at `rva`, an address
    /// in the function's own entry: that is so behind its prologue. The codes of a record
    /// the entry is chained to are judged by how far the address is from the start of
    /// *that* record, wherever it is; nearly always that is far.
    fn applies_all_codes_at(&self, rva: u32) -> bool {
        self.entry.begin <= rva
            && rva < self.entry.end
            && rva - self.entry.begin >= u32::from(self.info.prolog)
            && self.parents_apply_at(rva)
    }

    /// The same for an address outside the function, in an entry chained to this one:
    /// there the function's own record is judged by the distance as well.
    fn applies_all_codes_through_a_chain_at(&self, rva: u32) -> bool {
        rva.wrapping_sub(self.entry.begin) >= u32::from(self.info.prolog)
            && self.parents_apply_at(rva)
    }

    fn parents_apply_at(&self, rva: u32) -> bool {
        self.parents
            .iter()
            .all(|&(begin, prolog)| rva.wrapping_sub(begin) >= u32::from(prolog))
    }
}

fn resolve_function(image: &Image<'_>, entry: RuntimeFunction) -> Result<Function, String> {
    let info = read_unwind_info(image, entry.unwind_info)?;
    let mut ops: Vec<Op> = info.codes.iter().map(|c| c.op).collect();
    let mut primary_begin = entry.begin;
    let mut parents = Vec::new();
    let mut next = info.chained;
    while let Some(parent) = next {
        if parents.len() == CHAIN_LIMIT {
            return Err(format!(
                "the unwind information of the function at RVA 0x{:x} is chained more than \
                 {CHAIN_LIMIT} times",
                entry.begin
            ));
        }
        let parent_info = read_unwind_info(image, parent.unwind_info)?;
        ops.extend(parent_info.codes.iter().map(|c| c.op));
        primary_begin = parent.begin;
        parents.push((parent.begin, parent_info.prolog));
        next = parent_info.chained;
    }
    Ok(Function {
        entry,
        info,
        primary_begin,
        ops,
        parents,
    })
}

/// The original function table, with each entry's unwind information resolved once.
struct FunctionTable {
    entries: Vec<RuntimeFunction>,
    /// Parallel to `entries`; `None` where the unwind information could not be read.
    functions: Vec<Option<Function>>,
    /// First RVA that is not part of the original image (the added section starts there).
    image_end: u32,
}

impl FunctionTable {
    fn index_of(&self, rva: u32) -> Option<usize> {
        let i = self.entries.partition_point(|e| e.end <= rva);
        (i < self.entries.len() && self.entries[i].begin <= rva).then_some(i)
    }

    /// True if an entry covers any address in `[start, end)`.
    fn covers_any(&self, start: u32, end: u32) -> bool {
        let i = self.entries.partition_point(|e| e.end <= start);
        i < self.entries.len() && self.entries[i].begin < end
    }

    /// What the system finds when it looks a jump target up to see whose code it is.
    fn target(&self, rva: i64) -> Target {
        let Ok(rva) = u32::try_from(rva) else {
            return Target::Unknown;
        };
        if rva >= self.image_end {
            return Target::Unknown;
        }
        match self.index_of(rva) {
            None => Target::NoEntry,
            Some(i) => match &self.functions[i] {
                Some(f) => Target::Primary(f.primary_begin),
                None => Target::Unknown,
            },
        }
    }
}

// ---------------------------------------------------------------------------------------
// What the unwinder decides at an address
// ---------------------------------------------------------------------------------------

/// The stack pointer adjustment an epilogue starts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Adjust {
    /// `add rsp, n`
    Add(i32),
    /// `lea rsp, [frame register + n]`
    Lea(i32),
}

/// What the unwinder does with an address once it has found its function table entry.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Decision {
    /// The address is not in an epilogue: the unwind codes are applied.
    Codes,
    /// The address is in an epilogue: these instructions are carried out on the context
    /// record (the adjustment, then the pops, by register number), then a return.
    Epilogue {
        adjust: Option<Adjust>,
        pops: Vec<u8>,
    },
}

/// The function table entry an address was found in, as far as the scan needs it.
#[derive(Debug, Clone, Copy)]
struct ScanEntry {
    begin: u32,
    end: u32,
    chained: bool,
    frame_register: u8,
    primary_begin: u32,
}

/// What a lookup of a jump target in the function table gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    /// No entry covers it.
    NoEntry,
    /// An entry covers it; this is the `BeginAddress` of its primary record.
    Primary(u32),
    /// It cannot be said (outside the original image, or unreadable unwind information).
    Unknown,
}

/// The epilogue test of `RtlVirtualUnwind` for unwind information of version 1.
///
/// `code` is the machine code at `pc` (an RVA), `entry` the function table entry `pc` was
/// found in. `skip_repne` selects the later variant of the algorithm, which steps over a
/// `repne` prefix in front of the final `ret` or `jmp`. Returns `None` if the decision
/// needs bytes or lookups that are not available.
fn scan(
    code: &[u8],
    pc: u32,
    entry: &ScanEntry,
    table: &FunctionTable,
    skip_repne: bool,
) -> Option<Decision> {
    let at = |i: usize| code.get(i).copied();
    let imm32 = |i: usize| code.get(i..i + 4).map(|b| le_u32(b) as i32);

    // One of: add rsp, imm8 / add rsp, imm32 / lea rsp, disp8[fp] / lea rsp, disp32[fp].
    let mut i = 0usize;
    let mut adjust = None;
    let (b0, b1, b2) = (at(0)?, at(1), at(2));
    if b0 == 0x48 && b1 == Some(0x83) && b2 == Some(0xC4) {
        adjust = Some(Adjust::Add(i32::from(at(3)? as i8)));
        i = 4;
    } else if b0 == 0x48 && b1 == Some(0x81) && b2 == Some(0xC4) {
        adjust = Some(Adjust::Add(imm32(3)?));
        i = 7;
    } else if b0 & 0xFE == 0x48 && b1 == Some(0x8D) {
        let modrm = b2?;
        let register = ((b0 & 1) << 3) | (modrm & 7);
        if register != 0 && register == entry.frame_register {
            if modrm & 0xF8 == 0x60 {
                adjust = Some(Adjust::Lea(i32::from(at(3)? as i8)));
                i = 4;
            } else if modrm & 0xF8 == 0xA0 {
                adjust = Some(Adjust::Lea(imm32(3)?));
                i = 7;
            }
        }
    }

    // Any number of: pop reg.
    let mut pops = Vec::new();
    loop {
        let b = at(i)?;
        if b & 0xF8 == 0x58 {
            pops.push(b & 7);
            i += 1;
        } else if b & 0xF0 == 0x40 && at(i + 1)? & 0xF8 == 0x58 {
            pops.push(((b & 1) << 3) | (at(i + 1)? & 7));
            i += 2;
        } else {
            break;
        }
    }

    if skip_repne && at(i)? == 0xF2 {
        i += 1;
    }

    // A return, or a jump that leaves the function, ends an epilogue.
    let b = at(i)?;
    let in_epilogue = match b {
        0xC3 | 0xC2 => true,
        0xF3 => at(i + 1)? == 0xC3,
        0xEB | 0xE9 => {
            let (len, rel) = if b == 0xEB {
                (2i64, i64::from(at(i + 1)? as i8))
            } else {
                (5i64, i64::from(imm32(i + 1)?))
            };
            let target = i64::from(pc) + i as i64 + len + rel;
            if target < i64::from(entry.begin) || target >= i64::from(entry.end) {
                // Outside this entry: a tail call unless the target belongs to another
                // part of the same function (and is not that function's first address).
                match table.target(target) {
                    Target::Unknown => return None,
                    Target::NoEntry => true,
                    Target::Primary(begin) => {
                        begin != entry.primary_begin || target == i64::from(begin)
                    }
                }
            } else {
                // A jump to the start of the function itself is a recursive tail call.
                target == i64::from(entry.begin) && !entry.chained
            }
        }
        // jmp [rip + disp]: a tail call through the import table.
        0xFF => at(i + 1)? == 0x25,
        // rex.W jmp r/m: the redundant prefix marks a tail call.
        _ if b & 0xF8 == 0x48 => at(i + 1)? == 0xFF && at(i + 2)? & 0x38 == 0x20,
        _ => false,
    };

    Some(if in_epilogue {
        Decision::Epilogue { adjust, pops }
    } else {
        Decision::Codes
    })
}

/// Both variants of [`scan`]: `[without, with]` the `repne` step.
fn decide(code: &[u8], pc: u32, entry: &ScanEntry, table: &FunctionTable) -> Option<[Decision; 2]> {
    Some([
        scan(code, pc, entry, table, false)?,
        scan(code, pc, entry, table, true)?,
    ])
}

/// True if carrying out the epilogue `adjust`, `pops`, `ret` gives the same caller context as
/// applying all unwind codes of `function` does.
///
/// That is the case when the epilogue is complete: it takes back every allocation and pops
/// every pushed register, in the order the unwind codes list them. Registers saved with a
/// `mov` are not restored by the pops; the function has reloaded them before its epilogue
/// begins, from the very slots the unwind codes name.
///
/// With a frame register, `lea rsp, [frame + n]` is compared with what the codes compute
/// from the frame register. `add rsp, n` is accepted when `n` is the function's whole
/// allocation: the compiler only emits it when the stack pointer is where the prologue left
/// it, and then both ways arrive at the same address.
fn epilogue_undoes_frame(adjust: Option<Adjust>, pops: &[u8], function: &Function) -> bool {
    let ops = &function.ops;
    let set_fp = ops.iter().position(|op| *op == Op::SetFp);
    // In unwind order, what precedes SET_FPREG happened after the frame register was set.
    let (later, earlier) = match set_fp {
        Some(i) => (&ops[..i], &ops[i + 1..]),
        None => (&ops[..0], &ops[..]),
    };

    let mut allocated_later = 0u64;
    for op in later {
        match op {
            Op::Alloc(n) => allocated_later += u64::from(*n),
            Op::Save => {}
            Op::Push(_) | Op::SetFp | Op::MachFrame => return false,
        }
    }
    let mut allocated_earlier = 0u64;
    let mut pushed = Vec::new();
    for op in earlier {
        match op {
            // The epilogue adjusts once and then pops: an allocation between pushes
            // cannot be mirrored by it.
            Op::Alloc(_) if !pushed.is_empty() => return false,
            Op::Alloc(n) => allocated_earlier += u64::from(*n),
            Op::Push(reg) => pushed.push(*reg),
            Op::Save => {}
            Op::SetFp | Op::MachFrame => return false,
        }
    }
    if pops != pushed.as_slice() {
        return false;
    }

    let total = allocated_later + allocated_earlier;
    match (set_fp.is_some(), adjust) {
        (false, None) => total == 0,
        (false, Some(Adjust::Add(n))) => n > 0 && n as u64 == total,
        (false, Some(Adjust::Lea(_))) => false,
        (true, None) => total == 0 && function.info.frame_offset == 0,
        (true, Some(Adjust::Add(n))) => n > 0 && n as u64 == total,
        (true, Some(Adjust::Lea(n))) => {
            i64::from(n) == allocated_earlier as i64 - 16 * i64::from(function.info.frame_offset)
        }
    }
}

// ---------------------------------------------------------------------------------------
// The shape of a trampoline
// ---------------------------------------------------------------------------------------

/// The trampoline's own instructions, the ones in front of the displaced code, as far as the
/// stack pointer is concerned.
#[derive(Debug, Clone, PartialEq, Eq)]
struct OwnCode {
    /// `(offset of the end of the instruction, bytes it moves the stack pointer down)` for
    /// each instruction that lowers the stack pointer, in order.
    steps: Vec<(u32, u32)>,
    /// Offset of the end of the first instruction that gives stack back. Up to here the
    /// stack pointer only ever went down.
    raised_at: u32,
    /// Offset of the first displaced instruction: the stack pointer is back where it was.
    displaced_at: u32,
    /// Offsets at which the instructions in front of `raised_at` start.
    starts: Vec<u32>,
}

impl OwnCode {
    /// Offset of the first instruction that runs with a lowered stack pointer.
    fn lowered_at(&self) -> u32 {
        self.steps[0].0
    }
}

/// How far an instruction of the trampoline's own code moves the stack pointer down
/// (negative: up), or `None` if it does something to the stack this module does not model.
fn stack_step(instr: &Instruction, factory: &mut InstructionInfoFactory) -> Option<i64> {
    if instr.code() == Code::Lea_r64_m
        && instr.op0_register() == Register::RSP
        && instr.memory_base() == Register::RSP
        && instr.memory_index() == Register::None
    {
        return Some(-(instr.memory_displacement64() as i64));
    }
    match instr.mnemonic() {
        Mnemonic::Push | Mnemonic::Pushfq | Mnemonic::Pop | Mnemonic::Popfq => {
            if instr.op_count() == 1 && instr.op0_register().full_register() == Register::RSP {
                return None;
            }
            return Some(-i64::from(instr.stack_pointer_increment()));
        }
        _ => {}
    }
    // Everything else has to leave the stack pointer alone.
    let info = factory.info(instr);
    let touches_stack_pointer = info
        .used_registers()
        .iter()
        .any(|r| r.register().full_register() == Register::RSP);
    (!touches_stack_pointer && instr.stack_pointer_increment() == 0).then_some(0)
}

/// Work out the stack depth at every instruction of the code in front of the displaced
/// instructions: the stack pointer goes down in steps, stays there, comes back up, and the
/// displaced code starts where it is back at the value the block was entered with. Returns
/// `None` for anything that does not have that shape.
fn analyse_own_code(code: &[u8]) -> Option<OwnCode> {
    let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    let mut factory = InstructionInfoFactory::new();
    let mut depth = 0i64;
    let mut depth_at: HashMap<u64, i64> = HashMap::new();
    let mut branches: Vec<(u64, i64)> = Vec::new();
    let mut steps = Vec::new();
    let mut starts = Vec::new();
    let mut raised_at = None;

    for _ in 0..MAX_OWN_INSTRUCTIONS {
        if !decoder.can_decode() {
            return None;
        }
        let instr = decoder.decode();
        if instr.is_invalid() {
            return None;
        }
        depth_at.insert(instr.ip(), depth);
        if raised_at.is_none() {
            starts.push(u32::try_from(instr.ip()).ok()?);
        }
        match instr.flow_control() {
            FlowControl::Next => {}
            // A branch inside the own code (the "no bitmap" skip). Checked below.
            FlowControl::ConditionalBranch => branches.push((instr.near_branch_target(), depth)),
            _ => return None,
        }
        let step = stack_step(&instr, &mut factory)?;
        let end = u32::try_from(instr.next_ip()).ok()?;
        if step > 0 {
            if raised_at.is_some() {
                return None;
            }
            steps.push((end, u32::try_from(step).ok()?));
        } else if step < 0 && raised_at.is_none() {
            raised_at = Some(end);
        }
        depth += step;
        if depth < 0 || depth % 8 != 0 {
            return None;
        }
        if depth == 0
            && let Some(raised_at) = raised_at
        {
            // A branch must land on an instruction that runs at the depth it left.
            let consistent = branches
                .iter()
                .all(|(target, at_depth)| depth_at.get(target) == Some(at_depth));
            return consistent.then_some(OwnCode {
                steps,
                raised_at,
                displaced_at: end,
                starts,
            });
        }
    }
    None
}

/// The displaced instructions of a block, side by side: where each is in the original and
/// where its copy is in the trampoline.
struct Displaced {
    /// `(offset in the window, offset in the trampoline)` of each instruction the original
    /// window has, in order.
    pairs: Vec<(u32, u32)>,
    /// True if the last instruction is a call: its copy is a push of the return address and
    /// a jump, and nothing after the push is described.
    trailing_call: bool,
    /// True if the jump back to the original code can be reached.
    falls_through: bool,
    /// Offset in the trampoline of the jump back.
    jump_back_at: u32,
}

fn decode_all(bytes: &[u8], ip: u64) -> Option<Vec<Instruction>> {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let mut out = Vec::new();
    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            return None;
        }
        out.push(instr);
    }
    Some(out)
}

/// Check that the code behind the trampoline's own instructions is the relocated window
/// followed by the jump back, and pair the instructions up. `None` if it is anything else.
fn pair_displaced(block: &BasicBlock, tramp: &Trampoline, displaced_at: u32) -> Option<Displaced> {
    let at = displaced_at as usize;
    let copy_va = tramp.va.checked_add(u64::from(displaced_at))?;
    let relocated = relocate_displaced(
        &block.displaced_bytes,
        block.va,
        copy_va,
        64,
        CallPolicy::Transform,
    )
    .ok()?;
    let jump_back_at = at.checked_add(relocated.len())?;
    let rest = tramp.code.get(at..)?;
    if rest.len() != relocated.len() + 5 || !rest.starts_with(&relocated) {
        return None;
    }
    let return_va = block.va.checked_add(block.displaced_len as u64)?;
    let jump = &rest[relocated.len()..];
    let jump_end = tramp.va.checked_add(tramp.code.len() as u64)?;
    let target = jump_end.wrapping_add(i64::from(le_u32(&jump[1..]) as i32) as u64);
    if jump[0] != 0xE9 || target != return_va || block.displaced_bytes.len() != block.displaced_len
    {
        return None;
    }

    let original = decode_all(&block.displaced_bytes, block.va)?;
    let copies = decode_all(&relocated, copy_va)?;
    let last = original.last()?;
    let trailing_call = last.mnemonic() == Mnemonic::Call;
    // A relocated call is three instructions; everything else is copied one for one.
    let expected = original.len() + if trailing_call { 2 } else { 0 };
    if copies.len() != expected {
        return None;
    }
    let mut pairs = Vec::with_capacity(original.len());
    for (o, c) in original.iter().zip(&copies) {
        if o.mnemonic() != c.mnemonic() {
            return None;
        }
        pairs.push((
            u32::try_from(o.ip() - block.va).ok()?,
            u32::try_from(c.ip() - tramp.va).ok()?,
        ));
    }
    let falls_through = !matches!(
        last.flow_control(),
        FlowControl::UnconditionalBranch
            | FlowControl::IndirectBranch
            | FlowControl::Return
            | FlowControl::Call
            | FlowControl::IndirectCall
    );
    Some(Displaced {
        pairs,
        trailing_call,
        falls_through,
        jump_back_at: u32::try_from(jump_back_at).ok()?,
    })
}

// ---------------------------------------------------------------------------------------
// Writing unwind information
// ---------------------------------------------------------------------------------------

fn unwind_slot(offset: u8, operation: u8, info: u8) -> u16 {
    u16::from(offset) | u16::from(operation | info << 4) << 8
}

/// The unwind code for "`size` bytes were taken off the stack pointer by the instruction
/// that ends at `offset`".
fn alloc_slots(offset: u8, size: u32) -> Vec<u16> {
    debug_assert!(size >= 8 && size.is_multiple_of(8));
    if size <= 128 {
        vec![unwind_slot(offset, UWOP_ALLOC_SMALL, (size / 8 - 1) as u8)]
    } else if size / 8 <= 0xFFFF {
        vec![unwind_slot(offset, UWOP_ALLOC_LARGE, 0), (size / 8) as u16]
    } else {
        vec![
            unwind_slot(offset, UWOP_ALLOC_LARGE, 1),
            size as u16,
            (size >> 16) as u16,
        ]
    }
}

/// Serialise version 1 unwind information. `None` if there are more slots than the count
/// field can hold.
fn unwind_info_bytes(
    flags: u8,
    prolog: u8,
    frame: (u8, u8),
    slots: &[u16],
    chained: Option<&RuntimeFunction>,
) -> Option<Vec<u8>> {
    let count = u8::try_from(slots.len()).ok()?;
    let mut out = vec![1 | flags << 3, prolog, count, frame.0 | frame.1 << 4];
    for slot in slots {
        out.extend_from_slice(&slot.to_le_bytes());
    }
    if slots.len() % 2 == 1 {
        out.extend_from_slice(&[0, 0]);
    }
    if let Some(parent) = chained {
        parent.write(&mut out);
    }
    Some(out)
}

/// "Unwind this like `function`": no codes, chained to the function's own entry. The frame
/// register is repeated, because the system takes the establisher frame and the base of
/// saved registers from the record it finds first.
fn chained_info(function: &Function) -> Option<Vec<u8>> {
    if function.parents.len() + 1 > CHAIN_LIMIT {
        return None;
    }
    unwind_info_bytes(
        UNW_FLAG_CHAININFO,
        0,
        (function.info.frame_register, function.info.frame_offset),
        &[],
        Some(&function.entry),
    )
}

/// A save code of a function (`UWOP_SAVE_NONVOL`, `UWOP_SAVE_XMM128` and their far forms)
/// for code that runs `depth` bytes further down the stack and to all of which it applies:
/// the save slot is that much further from the stack pointer. `None` for any other code.
fn deeper_save(code: &UnwindCode, depth: u32) -> Option<Vec<u16>> {
    let head = *code.slots.first()?;
    let operation = (head >> 8) as u8 & 0xF;
    let register = (head >> 12) as u8;
    let slot = |i: usize| code.slots.get(i).copied().map(u32::from);
    // The near forms hold the offset divided by the size of what is saved, the far forms
    // hold it as it is, in two slots.
    let (scale, near, far) = match operation {
        UWOP_SAVE_NONVOL | UWOP_SAVE_NONVOL_FAR => (8, UWOP_SAVE_NONVOL, UWOP_SAVE_NONVOL_FAR),
        UWOP_SAVE_XMM128 | UWOP_SAVE_XMM128_FAR => (16, UWOP_SAVE_XMM128, UWOP_SAVE_XMM128_FAR),
        _ => return None,
    };
    let offset = if operation == near {
        slot(1)?.checked_mul(scale)?
    } else {
        slot(1)? | slot(2)? << 16
    };
    let offset = offset.checked_add(depth)?;
    Some(if offset % scale == 0 && offset / scale <= 0xFFFF {
        vec![unwind_slot(0, near, register), (offset / scale) as u16]
    } else {
        vec![
            unwind_slot(0, far, register),
            offset as u16,
            (offset >> 16) as u16,
        ]
    })
}

/// Unwind information for the trampoline's save code: the steps its own instructions take
/// the stack pointer down, then, for a block inside a function, everything that function
/// has on the stack. The result is the pieces of the trampoline it describes, `(start,
/// end, unwind information)`.
///
/// With `frame`, the pieces begin at the first instruction that runs with a lowered stack
/// pointer (the instruction in front of it gets a chained entry). The function's unwind
/// codes are repeated rather than chained to: a chained record takes its establisher frame
/// from the stack pointer, which is not the function's here, and hands it to the function's
/// language handler. A copy has no handler: the function's is not called for an exception
/// raised by one of these instructions, none of which is the program's.
///
/// A function that saved registers with `mov` and has no frame register finds them again
/// relative to the stack pointer the unwinder starts with, not relative to the one its
/// codes arrive at. There every depth the save code runs at needs unwind information of
/// its own, in which the save slots are that much further away: one piece per instruction
/// that lowers the stack pointer.
///
/// Without `frame` (leaf code, or the first instruction of a function) nothing but the
/// return address is on the stack, and the result describes the code from its first byte.
fn save_code_pieces(own: &OwnCode, frame: Option<&Function>) -> Option<Vec<(u32, u32, Vec<u8>)>> {
    let start = if frame.is_some() { own.lowered_at() } else { 0 };
    let mut register = (0, 0);
    let mut of_function: &[UnwindCode] = &[];
    if let Some(function) = frame {
        let info = &function.info;
        let has = |op: Op| info.codes.iter().any(|c| c.op == op);
        if info.chained.is_some()
            || has(Op::MachFrame)
            || (info.frame_register != 0) != has(Op::SetFp)
        {
            return None;
        }
        register = (info.frame_register, info.frame_offset);
        of_function = &info.codes;
        if has(Op::Save) && info.frame_register == 0 {
            let mut pieces = Vec::with_capacity(own.steps.len());
            let mut depth = 0u32;
            for (i, &(from, size)) in own.steps.iter().enumerate() {
                depth = depth.checked_add(size)?;
                let to = own.steps.get(i + 1).map_or(own.raised_at, |next| next.0);
                let mut slots = alloc_slots(0, depth);
                for code in of_function {
                    match code.op {
                        Op::Save => slots.extend(deeper_save(code, depth)?),
                        _ => slots.extend(from_the_first_byte(code)?),
                    }
                }
                pieces.push((from, to, unwind_info_bytes(0, 0, (0, 0), &slots, None)?));
            }
            return Some(pieces);
        }
    }
    // Unwind codes are listed from the last prologue instruction to the first.
    let mut slots = Vec::new();
    for &(end, size) in own.steps.iter().rev() {
        let offset = u8::try_from(end.checked_sub(start)?).ok()?;
        slots.extend(alloc_slots(offset, size));
    }
    let prolog = u8::try_from(own.steps.last()?.0.checked_sub(start)?).ok()?;
    // All of the function's codes apply to every instruction here.
    for code in of_function {
        slots.extend(from_the_first_byte(code)?);
    }
    let info = unwind_info_bytes(0, prolog, register, &slots, None)?;
    Some(vec![(start, own.raised_at, info)])
}

/// The slots of `code` with its offset in the prologue set to 0: in force from the first
/// byte of an entry.
fn from_the_first_byte(code: &UnwindCode) -> Option<Vec<u16>> {
    let (head, rest) = code.slots.split_first()?;
    let mut slots = vec![head & 0xFF00];
    slots.extend_from_slice(rest);
    Some(slots)
}

// ---------------------------------------------------------------------------------------
// Describing the trampolines
// ---------------------------------------------------------------------------------------

/// What was done about the unwind information, in numbers.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UnwindStats {
    /// Entries of the original function table, all kept.
    pub original_entries: usize,
    /// Entries added for trampolines.
    pub added_entries: usize,
    /// Distinct `UNWIND_INFO` records written.
    pub unwind_infos: usize,
    /// Coverage trampolines looked at.
    pub blocks: usize,
    /// Blocks behind the prologue of their function: displaced instructions with a chained
    /// entry.
    pub chained: usize,
    /// First blocks of a function: displaced prologue instructions with unwind codes of
    /// their own.
    pub prologue: usize,
    /// Blocks outside every function table entry: leaf code, whose displaced instructions
    /// need no entry.
    pub leaf: usize,
    /// Blocks without an exact description: no entry at all.
    pub undescribed: usize,
    /// Of the chained and prologue blocks: those where a displaced instruction that can
    /// run, or the jump back, was left without an entry.
    pub incomplete: usize,
    /// Blocks that end in a relocated call (its two fix-up instructions have no entry).
    pub call_tails: usize,
    /// Trampolines whose own save code is described.
    pub save_code: usize,
}

/// Why a block got no entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Skip {
    /// The trampoline is not the code this module knows.
    Shape,
    /// The unwind information of the function could not be used.
    Unreadable,
    /// The window does not lie inside one function table entry.
    Straddles,
    /// The block starts inside a prologue (and is not the first block).
    InPrologue,
    /// The block starts where the unwinder sees a partly executed epilogue.
    InEpilogue,
    /// An address does not fit the image.
    Address,
}

impl Skip {
    fn reason(self) -> &'static str {
        match self {
            Skip::Shape => "the trampoline has an unexpected shape",
            Skip::Unreadable => "the function's unwind information cannot be used",
            Skip::Straddles => "the window is not inside one function",
            Skip::InPrologue => "the block starts inside a prologue",
            Skip::InEpilogue => "the block starts inside an epilogue",
            Skip::Address => "an address does not fit the image",
        }
    }
}

/// How one block was described.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Described {
    Chained,
    Prologue,
    Leaf,
}

/// Pieces of one trampoline that get a function table entry: `(start, end, unwind
/// information)`, as offsets into the trampoline, in ascending order.
#[derive(Debug, Default)]
struct Pieces {
    list: Vec<(u32, u32, Vec<u8>)>,
}

impl Pieces {
    /// Add `[start, end)`. A piece that continues the previous one with the same unwind
    /// information extends it instead of making a second entry.
    fn add(&mut self, start: u32, end: u32, info: &[u8]) {
        debug_assert!(start < end);
        debug_assert!(self.list.last().is_none_or(|p| p.1 <= start));
        match self.list.last_mut() {
            Some(last) if last.1 == start && last.2 == info => last.1 = end,
            _ => self.list.push((start, end, info.to_vec())),
        }
    }
}

/// One coverage trampoline and the block it belongs to.
struct Site<'t> {
    block_rva: u32,
    /// Length of the displaced window.
    window: u32,
    tramp: &'t Trampoline,
    tramp_rva: u32,
    own: OwnCode,
    displaced: Displaced,
}

struct Builder<'a> {
    image: Image<'a>,
    table: FunctionTable,
    image_base: u64,
}

impl Builder<'_> {
    fn rva(&self, va: u64) -> Option<u32> {
        u32::try_from(va.checked_sub(self.image_base)?).ok()
    }

    fn site<'t>(&self, block: &BasicBlock, tramp: &'t Trampoline) -> Result<Site<'t>, Skip> {
        let block_rva = self.rva(block.va).ok_or(Skip::Address)?;
        let tramp_rva = self.rva(tramp.va).ok_or(Skip::Address)?;
        let window = u32::try_from(block.displaced_len).map_err(|_| Skip::Address)?;
        let tramp_len = u32::try_from(tramp.code.len()).map_err(|_| Skip::Address)?;
        if window == 0
            || block_rva.checked_add(window).is_none()
            || tramp_rva.checked_add(tramp_len).is_none()
        {
            return Err(Skip::Address);
        }
        let own = analyse_own_code(&tramp.code).ok_or(Skip::Shape)?;
        let displaced = pair_displaced(block, tramp, own.displaced_at).ok_or(Skip::Shape)?;
        Ok(Site {
            block_rva,
            window,
            tramp,
            tramp_rva,
            own,
            displaced,
        })
    }

    /// What the unwinder decides at `rva` in the original image, where `function` is the
    /// entry it finds.
    fn decide_original(&self, rva: u32, function: &Function) -> Option<[Decision; 2]> {
        let entry = ScanEntry {
            begin: function.entry.begin,
            end: function.entry.end,
            chained: function.info.chained.is_some(),
            frame_register: function.info.frame_register,
            primary_begin: function.primary_begin,
        };
        decide(self.image.from(rva)?, rva, &entry, &self.table)
    }

    /// What the unwinder will decide at offset `at` of the trampoline when the entry it
    /// finds there has these properties. The entry is some part of the trampoline; jumps in
    /// a trampoline only go to original code, so its exact bounds make no difference.
    fn decide_in_trampoline(
        &self,
        site: &Site<'_>,
        at: u32,
        chained_to: Option<&Function>,
        frame_register: u8,
    ) -> Option<[Decision; 2]> {
        let entry = ScanEntry {
            begin: site.tramp_rva,
            end: site.tramp_rva + site.tramp.code.len() as u32,
            chained: chained_to.is_some(),
            frame_register,
            // A record that is not chained is a function of its own: no jump target
            // outside it has the same primary record.
            primary_begin: chained_to.map_or(site.tramp_rva, |f| f.primary_begin),
        };
        decide(
            site.tramp.code.get(at as usize..)?,
            site.tramp_rva + at,
            &entry,
            &self.table,
        )
    }

    /// True if the unwinder uses the unwind codes (and does not see an epilogue) at every
    /// one of the trampoline's own instructions in `[start, end)`.
    fn own_code_uses_codes(
        &self,
        site: &Site<'_>,
        (start, end): (u32, u32),
        chained_to: Option<&Function>,
        frame_register: u8,
    ) -> bool {
        site.own
            .starts
            .iter()
            .filter(|&&at| at >= start && at < end)
            .all(|&at| {
                self.decide_in_trampoline(site, at, chained_to, frame_register)
                    .is_some_and(|d| d.iter().all(|d| *d == Decision::Codes))
            })
    }

    /// True if an entry chained to `function` describes the copy at offset `at` of the
    /// trampoline exactly as the original image describes the instruction at `original`.
    fn chained_is_exact(
        &self,
        site: &Site<'_>,
        at: u32,
        original: u32,
        function: &Function,
    ) -> bool {
        // In the original the instruction has to be behind the prologue: only there are
        // all of the function's codes applied, which is what a chained entry is for. And
        // they have to be applied at the copy as well.
        if !function.applies_all_codes_at(original)
            || !function.applies_all_codes_through_a_chain_at(site.tramp_rva + at)
        {
            return false;
        }
        let (Some(was), Some(will)) = (
            self.decide_original(original, function),
            self.decide_in_trampoline(site, at, Some(function), function.info.frame_register),
        ) else {
            return false;
        };
        was.iter().zip(&will).all(|pair| match pair {
            (Decision::Codes, Decision::Codes) => true,
            (Decision::Epilogue { .. }, Decision::Epilogue { .. }) => pair.0 == pair.1,
            // The original is at the start of its epilogue and the copy is not seen as
            // one (the jump back is a jump inside the function): the codes say the same
            // as the epilogue if the epilogue takes the whole frame down.
            (Decision::Epilogue { adjust, pops }, Decision::Codes) => {
                epilogue_undoes_frame(*adjust, pops, function)
            }
            (Decision::Codes, Decision::Epilogue { .. }) => false,
        })
    }

    /// True if the block starts with the complete frame of `function`: the unwinder applies
    /// all codes there, or simulates an epilogue that undoes exactly what they describe.
    fn starts_with_complete_frame(&self, start: u32, function: &Function) -> bool {
        let Some(decisions) = self.decide_original(start, function) else {
            return false;
        };
        decisions.iter().all(|d| match d {
            Decision::Codes => true,
            Decision::Epilogue { adjust, pops } => epilogue_undoes_frame(*adjust, pops, function),
        })
    }

    /// Describe the trampoline's save code, with the frame of `frame` under it (or with
    /// nothing but a return address), if that can be done exactly: at every one of its
    /// instructions the unwinder has to use the unwind codes.
    fn save_code(
        &self,
        site: &Site<'_>,
        frame: Option<&Function>,
        pieces: &mut Pieces,
        stats: &mut UnwindStats,
    ) {
        let Some(list) = save_code_pieces(&site.own, frame) else {
            return;
        };
        let register = frame.map_or(0, |function| function.info.frame_register);
        let exact = list
            .iter()
            .all(|(start, end, _)| self.own_code_uses_codes(site, (*start, *end), None, register));
        if exact {
            for (start, end, info) in &list {
                pieces.add(*start, *end, info);
            }
            stats.save_code += 1;
        }
    }

    /// Give a chained entry to every displaced instruction from `from` on (an index into
    /// the pairs), and to the jump back, where that is exact. Returns false if an
    /// instruction that can run was left out.
    fn chained_pieces(
        &self,
        site: &Site<'_>,
        function: &Function,
        from: usize,
        info: &[u8],
        pieces: &mut Pieces,
    ) -> bool {
        let displaced = &site.displaced;
        let count = displaced.pairs.len();
        let mut complete = true;
        for i in from..count {
            let (in_window, in_tramp) = displaced.pairs[i];
            let end = if displaced.trailing_call && i + 1 == count {
                // The copy of a call starts with `call .L`: five bytes that still run
                // with the frame. What follows them is not described.
                in_tramp + 5
            } else if i + 1 < count {
                displaced.pairs[i + 1].1
            } else {
                displaced.jump_back_at
            };
            if self.chained_is_exact(site, in_tramp, site.block_rva + in_window, function) {
                pieces.add(in_tramp, end, info);
            } else {
                complete = false;
            }
        }
        if displaced.falls_through {
            let at = displaced.jump_back_at;
            if self.chained_is_exact(site, at, site.block_rva + site.window, function) {
                pieces.add(at, at + 5, info);
            } else {
                complete = false;
            }
        }
        complete
    }

    /// The first block of `function`: its displaced instructions are the start of the
    /// prologue. They get the function's unwind codes for those instructions, at the
    /// offsets the function has them (the copies are byte for byte the originals, at the
    /// same distances from the start of the entry). Whatever follows the prologue in the
    /// window runs with the complete frame and gets a chained entry.
    ///
    /// The jump back from a window that ends inside the prologue stays without an entry: an
    /// entry of its own makes it a jump out of a function, which the unwinder takes for the
    /// end of an epilogue.
    fn first_block(
        &self,
        site: &Site<'_>,
        block: &BasicBlock,
        function: &Function,
        pieces: &mut Pieces,
        stats: &mut UnwindStats,
    ) -> Result<bool, Skip> {
        let info = &function.info;
        // A code at offset 0 would already apply at the first instruction.
        if info.chained.is_some() || info.codes.iter().any(|c| c.offset == 0) {
            return Err(Skip::InPrologue);
        }
        // At the first instruction the unwinder must find nothing but the return address.
        let empty = Decision::Epilogue {
            adjust: None,
            pops: Vec::new(),
        };
        let at_entry = self
            .decide_original(site.block_rva, function)
            .ok_or(Skip::Unreadable)?;
        if !at_entry
            .iter()
            .all(|d| *d == Decision::Codes || *d == empty)
        {
            return Err(Skip::InEpilogue);
        }

        // The save code runs before any of the prologue: with nothing on the stack but the
        // return address, like leaf code.
        self.save_code(site, None, pieces, stats);

        let prolog = u32::from(info.prolog);
        let displaced = &site.displaced;
        let base = site.own.displaced_at;
        // How much of the prologue the window holds, and how much of it is copied
        // unchanged (a call is rewritten, and so is anything that addresses memory
        // relative to its own position).
        let held = prolog.min(site.window);
        let call_at = displaced
            .trailing_call
            .then(|| displaced.pairs.last().map(|p| p.0))
            .flatten();
        let unchanged = call_at.map_or(held, |at| at.min(held)) as usize;
        let copy = site.tramp.code.get(base as usize..);
        let same_bytes = copy
            .is_some_and(|copy| copy.get(..unchanged) == block.displaced_bytes.get(..unchanged));
        // The prologue has to end between two instructions of the window (or behind it).
        let ends_on_boundary =
            prolog >= site.window || displaced.pairs.iter().any(|p| p.0 == prolog);
        let included: Vec<&UnwindCode> = info
            .codes
            .iter()
            .filter(|c| u32::from(c.offset) <= held)
            .collect();
        let sets_frame = included.iter().any(|c| c.op == Op::SetFp);
        let register = if sets_frame {
            (info.frame_register, info.frame_offset)
        } else {
            (0, 0)
        };
        let slots: Vec<u16> = included.iter().flat_map(|c| c.slots.clone()).collect();
        let synthesised = (same_bytes && ends_on_boundary && (!sets_frame || register.0 != 0))
            .then(|| unwind_info_bytes(0, held as u8, register, &slots, None))
            .flatten();

        let mut complete = true;
        // The codes count from the start of the entry, which has to be the copy of the
        // function's first instruction: nothing behind an instruction that is left out
        // can use them.
        let mut from_the_start = true;
        let mut body_from = displaced.pairs.len();
        for (i, &(in_window, in_tramp)) in displaced.pairs.iter().enumerate() {
            if in_window >= prolog {
                body_from = i;
                break;
            }
            let is_call = call_at == Some(in_window);
            let end = if is_call {
                in_tramp + 5
            } else {
                displaced
                    .pairs
                    .get(i + 1)
                    .map_or(displaced.jump_back_at, |p| p.1)
            };
            // The instruction is where it was, relative to the start of the entry, and
            // the unwinder reads unwind codes there, in the original and in the copy.
            let exact = from_the_start
                && in_window as usize <= unchanged
                && in_tramp == base + in_window
                && self
                    .decide_original(site.block_rva + in_window, function)
                    .is_some_and(|d| d.iter().all(|d| *d == Decision::Codes))
                && self
                    .decide_in_trampoline(site, in_tramp, None, register.0)
                    .is_some_and(|d| d.iter().all(|d| *d == Decision::Codes));
            match (&synthesised, exact) {
                (Some(info), true) => pieces.add(in_tramp, end, info),
                _ => {
                    from_the_start = false;
                    complete = false;
                }
            }
        }

        let chained = chained_info(function).ok_or(Skip::Unreadable)?;
        complete &= self.chained_pieces(site, function, body_from, &chained, pieces);
        Ok(complete)
    }

    /// Describe one trampoline: the pieces that get an entry, or why there are none.
    fn describe(
        &self,
        block: &BasicBlock,
        tramp: &Trampoline,
        stats: &mut UnwindStats,
    ) -> Result<(Pieces, Described), Skip> {
        let site = self.site(block, tramp)?;
        let window_end = site.block_rva + site.window;
        let mut pieces = Pieces::default();

        let Some(index) = self.table.index_of(site.block_rva) else {
            // Leaf code: no entry in the original, and the displaced instructions need
            // none either, as long as the whole window is leaf code. The save code does:
            // it moves the stack pointer.
            if self.table.covers_any(site.block_rva, window_end) {
                return Err(Skip::Straddles);
            }
            self.save_code(&site, None, &mut pieces, stats);
            return Ok((pieces, Described::Leaf));
        };
        let function = self.table.functions[index]
            .as_ref()
            .ok_or(Skip::Unreadable)?;
        if window_end > function.entry.end {
            return Err(Skip::Straddles);
        }
        if site.displaced.trailing_call {
            stats.call_tails += 1;
        }

        let offset = site.block_rva - function.entry.begin;
        if offset < u32::from(function.info.prolog) {
            if offset != 0 {
                return Err(Skip::InPrologue);
            }
            if !self.first_block(&site, block, function, &mut pieces, stats)? {
                stats.incomplete += 1;
                tracing::debug!("first block at 0x{:x}: partly described", block.va);
            }
            return Ok((pieces, Described::Prologue));
        }

        if !self.starts_with_complete_frame(site.block_rva, function) {
            return Err(Skip::InEpilogue);
        }
        // Every unwind code of the function is in force at the block start, and has to be
        // at the trampoline, where a chained entry stands for all of them.
        if !function.applies_all_codes_at(site.block_rva)
            || !function.applies_all_codes_through_a_chain_at(site.tramp_rva)
        {
            return Err(Skip::Unreadable);
        }
        let chained = chained_info(function).ok_or(Skip::Unreadable)?;
        // The first instruction of the trampoline: nothing has been pushed yet. This entry
        // is also what tells the system that the jump at the patched block start stays
        // inside the function.
        let lowered_at = site.own.lowered_at();
        let frame_register = function.info.frame_register;
        if !self.own_code_uses_codes(&site, (0, lowered_at), Some(function), frame_register) {
            return Err(Skip::Shape);
        }
        pieces.add(0, lowered_at, &chained);
        self.save_code(&site, Some(function), &mut pieces, stats);
        if !self.chained_pieces(&site, function, 0, &chained, &mut pieces) {
            stats.incomplete += 1;
            tracing::debug!("block at 0x{:x}: partly described", block.va);
        }
        Ok((pieces, Described::Chained))
    }
}

/// The new function table and the unwind information it refers to, ready to be put into
/// the added section.
#[derive(Debug)]
pub struct UnwindData {
    va: u64,
    bytes: Vec<u8>,
    table_size: u32,
    pub stats: UnwindStats,
}

impl UnwindData {
    /// First address behind the data.
    pub fn end_va(&self) -> u64 {
        self.va + self.bytes.len() as u64
    }

    /// Copy the data into the added section, which starts at `section_va` and is stored at
    /// `section_offset` in `data`, and point the exception directory at the new table.
    pub fn install(
        &self,
        data: &mut [u8],
        ctx: &PeContext,
        section_va: u64,
        section_offset: u64,
    ) -> anyhow::Result<()> {
        let outside = || anyhow::anyhow!("the unwind data does not fit in the added section");
        let start = self
            .va
            .checked_sub(section_va)
            .and_then(|delta| section_offset.checked_add(delta))
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(outside)?;
        let end = start.checked_add(self.bytes.len()).ok_or_else(outside)?;
        data.get_mut(start..end)
            .ok_or_else(outside)?
            .copy_from_slice(&self.bytes);

        let table_rva = self
            .va
            .checked_sub(ctx.image_base)
            .and_then(|rva| u32::try_from(rva).ok())
            .ok_or_else(outside)?;
        let entry = crate::pe::data_directory_offset(data, ctx, EXCEPTION_DIRECTORY)?;
        let field = data
            .get_mut(entry..entry + 8)
            .ok_or_else(|| anyhow::anyhow!("the exception directory entry is outside the file"))?;
        field[..4].copy_from_slice(&table_rva.to_le_bytes());
        field[4..].copy_from_slice(&self.table_size.to_le_bytes());
        Ok(())
    }
}

/// Build the function table and unwind information for a rewritten 64-bit image.
///
/// `data` is the image *before* any block is patched, `trampolines` the coverage
/// trampolines in the order of their addresses, `section_va` the start of the added
/// section and `at_va` the first free address in it. Returns `None` when there is nothing
/// to do or nothing that can be done safely: a 32-bit image (no unwind tables), an image
/// without an exception directory (nothing unwinds through its code by table), no
/// trampoline that could be described, or a function table the system could not search
/// either.
pub fn build(
    ctx: &PeContext,
    data: &[u8],
    trampolines: &[(&BasicBlock, Trampoline)],
    section_va: u64,
    at_va: u64,
) -> Option<UnwindData> {
    if !ctx.is_64bit || trampolines.is_empty() {
        return None;
    }
    let started = std::time::Instant::now();
    let (table_rva, table_size) = exception_directory(data, ctx)?;
    let image = Image::new(data, ctx);
    let image_end = u32::try_from(section_va.checked_sub(ctx.image_base)?).ok()?;
    let entries = match read_function_table(&image, table_rva, table_size, image_end) {
        Ok(entries) => entries,
        Err(why) => {
            tracing::warn!(
                "the function table of the image cannot be extended ({why}): the rewritten \
                 code gets no unwind information"
            );
            return None;
        }
    };
    let functions = entries
        .iter()
        .map(|entry| resolve_function(&image, *entry).ok())
        .collect();
    let builder = Builder {
        image,
        table: FunctionTable {
            entries,
            functions,
            image_end,
        },
        image_base: ctx.image_base,
    };

    let mut stats = UnwindStats {
        original_entries: builder.table.entries.len(),
        ..UnwindStats::default()
    };
    // Unwind information is shared: every block of a function refers to the same records.
    let mut infos: Vec<u8> = Vec::new();
    let mut info_at: HashMap<Vec<u8>, u32> = HashMap::new();
    let mut added: Vec<(u32, u32, u32)> = Vec::new();
    let mut skipped: HashMap<Skip, usize> = HashMap::new();
    for (block, tramp) in trampolines {
        stats.blocks += 1;
        match builder.describe(block, tramp, &mut stats) {
            Ok((pieces, how)) => {
                match how {
                    Described::Chained => stats.chained += 1,
                    Described::Prologue => stats.prologue += 1,
                    Described::Leaf => stats.leaf += 1,
                }
                let tramp_rva = builder.rva(tramp.va)?;
                for (start, end, info) in pieces.list {
                    let at = match info_at.get(&info) {
                        Some(&at) => at,
                        None => {
                            let at = u32::try_from(infos.len()).ok()?;
                            infos.extend_from_slice(&info);
                            info_at.insert(info, at);
                            at
                        }
                    };
                    added.push((tramp_rva + start, tramp_rva + end, at));
                }
            }
            Err(skip) => {
                stats.undescribed += 1;
                *skipped.entry(skip).or_default() += 1;
                tracing::debug!(
                    "block at 0x{:x}: no unwind information ({})",
                    block.va,
                    skip.reason()
                );
            }
        }
    }
    if added.is_empty() {
        return None;
    }
    // The system searches the table by bisection: the new entries must follow the
    // original ones and each other.
    let in_order = added[0].0 >= image_end && added.windows(2).all(|w| w[0].1 <= w[1].0);
    if !in_order {
        tracing::warn!("the trampolines are not in address order: no unwind information");
        return None;
    }

    let va = crate::pe::align_up(at_va, 4);
    let new_table_rva = builder.rva(va)?;
    let count = builder.table.entries.len().checked_add(added.len())?;
    let new_table_size = u32::try_from(count.checked_mul(RUNTIME_FUNCTION_SIZE)?).ok()?;
    let infos_rva = new_table_rva.checked_add(new_table_size)?;
    infos_rva.checked_add(u32::try_from(infos.len()).ok()?)?;

    let mut bytes = Vec::with_capacity(new_table_size as usize + infos.len());
    for entry in &builder.table.entries {
        entry.write(&mut bytes);
    }
    for &(begin, end, info) in &added {
        RuntimeFunction {
            begin,
            end,
            unwind_info: infos_rva + info,
        }
        .write(&mut bytes);
    }
    bytes.extend_from_slice(&infos);

    stats.added_entries = added.len();
    stats.unwind_infos = info_at.len();
    tracing::info!(
        "unwind information: {} function table entries kept, {} added for {} blocks \
         ({} behind a prologue, {} first blocks, {} in leaf code, {} without an exact \
         description; {} with an instruction left out, {} save sequences described)",
        stats.original_entries,
        stats.added_entries,
        stats.blocks,
        stats.chained,
        stats.prologue,
        stats.leaf,
        stats.undescribed,
        stats.incomplete,
        stats.save_code,
    );
    let mut skipped: Vec<(&str, usize)> = skipped.iter().map(|(s, n)| (s.reason(), *n)).collect();
    skipped.sort_unstable();
    for (reason, count) in skipped {
        tracing::info!("  {count} blocks without unwind information: {reason}");
    }
    tracing::debug!(
        "unwind information: {} bytes, worked out in {:?}",
        bytes.len(),
        started.elapsed()
    );
    Some(UnwindData {
        va,
        bytes,
        table_size: new_table_size,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe::{PeSection, TextSection};

    const BASE: u64 = 0x1_4000_0000;
    /// RVAs of the sections of the synthetic image, and where the added section would go.
    const TEXT: u32 = 0x1000;
    const PDATA: u32 = 0x3000;
    const XDATA: u32 = 0x4000;
    const ADDED: u32 = 0x5000;
    /// File offsets of the same sections.
    const TEXT_AT: usize = 0x400;
    const PDATA_AT: usize = 0x1400;
    const XDATA_AT: usize = 0x1600;
    const FILE_LEN: usize = 0x1A00;
    /// Where the optional header of the synthetic image is (anywhere in the first 0x400).
    const OPT: usize = 0x98;

    /// A 64-bit image with code, a function table and unwind information, built by hand.
    struct Synthetic {
        text: Vec<u8>,
        table: Vec<RuntimeFunction>,
        xdata: Vec<u8>,
    }

    impl Synthetic {
        fn new() -> Self {
            Self {
                text: Vec::new(),
                table: Vec::new(),
                xdata: Vec::new(),
            }
        }

        /// Append unwind information; returns its RVA.
        fn info(&mut self, bytes: &[u8]) -> u32 {
            let rva = XDATA + self.xdata.len() as u32;
            self.xdata.extend_from_slice(bytes);
            while !self.xdata.len().is_multiple_of(4) {
                self.xdata.push(0);
            }
            rva
        }

        /// Append a function with a function table entry; returns its RVA.
        fn function(&mut self, code: &[u8], info: &[u8]) -> u32 {
            let unwind_info = self.info(info);
            let begin = self.leaf(code);
            self.table.push(RuntimeFunction {
                begin,
                end: begin + code.len() as u32,
                unwind_info,
            });
            begin
        }

        /// Append code without a function table entry; returns its RVA.
        fn leaf(&mut self, code: &[u8]) -> u32 {
            while !self.text.len().is_multiple_of(16) {
                self.text.push(0xCC);
            }
            let rva = TEXT + self.text.len() as u32;
            self.text.extend_from_slice(code);
            rva
        }

        fn finish(&self) -> (PeContext, Vec<u8>) {
            let mut pdata = Vec::new();
            for entry in &self.table {
                entry.write(&mut pdata);
            }
            self.finish_with_table(&pdata)
        }

        /// The image with `pdata` as the bytes of its function table.
        fn finish_with_table(&self, pdata: &[u8]) -> (PeContext, Vec<u8>) {
            let mut data = vec![0u8; FILE_LEN];
            data[TEXT_AT..TEXT_AT + self.text.len()].copy_from_slice(&self.text);
            data[PDATA_AT..PDATA_AT + pdata.len()].copy_from_slice(pdata);
            data[XDATA_AT..XDATA_AT + self.xdata.len()].copy_from_slice(&self.xdata);
            // NumberOfRvaAndSizes and the exception directory entry.
            data[OPT + 108..OPT + 112].copy_from_slice(&16u32.to_le_bytes());
            let entry = OPT + 112 + EXCEPTION_DIRECTORY * 8;
            data[entry..entry + 4].copy_from_slice(&PDATA.to_le_bytes());
            data[entry + 4..entry + 8].copy_from_slice(&(pdata.len() as u32).to_le_bytes());

            let section = |name: &str, rva: u32, at: usize, size: usize| PeSection {
                name: name.to_string(),
                virtual_address: BASE + u64::from(rva),
                virtual_size: size as u64,
                raw_offset: at as u64,
                raw_size: size as u64,
                characteristics: 0,
            };
            let ctx = PeContext {
                text: TextSection {
                    va: BASE + u64::from(TEXT),
                    offset: TEXT_AT as u64,
                    size: 0x1000,
                },
                entry_point: BASE + u64::from(TEXT),
                func_symbols: vec![],
                pdata_functions: vec![],
                highest_va_end: BASE + u64::from(XDATA) + 0x400,
                is_dll: false,
                is_64bit: true,
                image_base: BASE,
                section_alignment: 0x1000,
                file_alignment: 0x200,
                size_of_image: ADDED,
                size_of_headers: 0x400,
                number_of_sections: 3,
                sections: vec![
                    section(".text", TEXT, TEXT_AT, 0x1000),
                    section(".pdata", PDATA, PDATA_AT, pdata.len().max(12)),
                    section(".xdata", XDATA, XDATA_AT, self.xdata.len().max(4)),
                ],
                pe_sig_offset: (OPT - 24) as u32,
                coff_header_offset: (OPT - 20) as u32,
                optional_header_offset: OPT as u32,
                section_table_offset: (OPT + 240) as u32,
                entry_point_field_offset: (OPT + 16) as u32,
                size_of_image_field_offset: (OPT + 56) as u32,
                number_of_sections_field_offset: (OPT - 18) as u32,
                checksum_field_offset: (OPT + 64) as u32,
                size_of_code_field_offset: (OPT + 4) as u32,
                size_of_initialized_data_field_offset: (OPT + 8) as u32,
                has_reloc: false,
                imports: vec![],
                text_data_ranges: vec![],
                appended: None,
            };
            (ctx, data)
        }
    }

    /// Unwind information from slots, without a chained record or a handler.
    fn info(prolog: u8, frame: (u8, u8), slots: &[u16]) -> Vec<u8> {
        unwind_info_bytes(0, prolog, frame, slots, None).unwrap()
    }

    fn push(offset: u8, register: u8) -> u16 {
        unwind_slot(offset, UWOP_PUSH_NONVOL, register)
    }

    const RBX: u8 = 3;
    const RBP: u8 = 5;
    const RSI: u8 = 6;

    /// `push rbx; sub rsp, 0x20`, a body with two blocks, `add rsp, 0x20; pop rbx; ret`.
    ///
    /// ```text
    ///  +0  push rbx
    ///  +1  sub  rsp, 0x20         prologue ends at +5
    ///  +5  xor  ebx, ebx
    ///  +7  jmp  +9
    ///  +9  mov  rax, [rcx]        a block
    /// +12  add  rax, 1
    /// +16  add  rsp, 0x20         a block: the epilogue
    /// +20  pop  rbx
    /// +21  ret
    /// ```
    const PLAIN: &[u8] = &[
        0x53, 0x48, 0x83, 0xEC, 0x20, 0x31, 0xDB, 0xEB, 0x00, 0x48, 0x8B, 0x01, 0x48, 0x83, 0xC0,
        0x01, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3,
    ];

    fn plain_info() -> Vec<u8> {
        let mut slots = alloc_slots(5, 0x20);
        slots.push(push(1, RBX));
        info(5, (0, 0), &slots)
    }

    /// The block of `len` bytes at `rva`, as the block builder would hand it over.
    fn block(data: &[u8], rva: u32, len: usize) -> BasicBlock {
        let at = TEXT_AT + (rva - TEXT) as usize;
        BasicBlock {
            va: BASE + u64::from(rva),
            file_offset: at as u64,
            displaced_len: len,
            displaced_bytes: data[at..at + len].to_vec(),
            block_id: 7,
        }
    }

    /// Trampolines for `blocks`, laid out in the added section the way the patcher does.
    fn trampolines(blocks: &[BasicBlock]) -> (Vec<Trampoline>, u64) {
        let section = BASE + u64::from(ADDED);
        let mut va = section + 0x100;
        let mut out = Vec::new();
        for block in blocks {
            let tramp = crate::trampoline::generate_trampoline(va, section, block).unwrap();
            va = crate::pe::align_up(va + tramp.code.len() as u64, 8);
            out.push(tramp);
        }
        (out, va)
    }

    /// One entry the build added: where it is in its trampoline, and its unwind information.
    #[derive(Debug, PartialEq, Eq)]
    struct Added {
        /// Index of the trampoline.
        tramp: usize,
        start: u32,
        end: u32,
        info: Vec<u8>,
    }

    struct Built {
        ctx: PeContext,
        data: Vec<u8>,
        tramps: Vec<Trampoline>,
        unwind: Option<UnwindData>,
    }

    impl Built {
        /// Describe trampolines for the blocks `(rva, length)` of `image`.
        fn new(image: &Synthetic, blocks: &[(u32, usize)]) -> Self {
            let (ctx, data) = image.finish();
            Self::of(ctx, data, blocks)
        }

        fn of(ctx: PeContext, data: Vec<u8>, blocks: &[(u32, usize)]) -> Self {
            let blocks: Vec<BasicBlock> = blocks
                .iter()
                .map(|&(rva, len)| block(&data, rva, len))
                .collect();
            let (tramps, end) = trampolines(&blocks);
            let pairs: Vec<(&BasicBlock, Trampoline)> = blocks
                .iter()
                .zip(&tramps)
                .map(|(b, t)| {
                    (
                        b,
                        Trampoline {
                            va: t.va,
                            code: t.code.clone(),
                        },
                    )
                })
                .collect();
            let unwind = build(&ctx, &data, &pairs, BASE + u64::from(ADDED), end);
            Self {
                ctx,
                data,
                tramps,
                unwind,
            }
        }

        fn stats(&self) -> &UnwindStats {
            &self.unwind.as_ref().expect("unwind data").stats
        }

        /// The whole new table.
        fn table(&self) -> Vec<RuntimeFunction> {
            let unwind = self.unwind.as_ref().expect("unwind data");
            unwind.bytes[..unwind.table_size as usize]
                .as_chunks::<RUNTIME_FUNCTION_SIZE>()
                .0
                .iter()
                .map(|entry| RuntimeFunction::parse(entry))
                .collect()
        }

        /// The entries behind the original ones.
        fn added(&self) -> Vec<Added> {
            let unwind = self.unwind.as_ref().expect("unwind data");
            let base = (unwind.va - BASE) as u32;
            self.table()[unwind.stats.original_entries..]
                .iter()
                .map(|e| {
                    let tramp = self
                        .tramps
                        .iter()
                        .position(|t| {
                            let start = (t.va - BASE) as u32;
                            e.begin >= start && e.end <= start + t.code.len() as u32
                        })
                        .expect("an entry outside every trampoline");
                    let start = (self.tramps[tramp].va - BASE) as u32;
                    let at = (e.unwind_info - base) as usize;
                    let rest = &unwind.bytes[at..];
                    let mut len = 4 + ((rest[2] as usize + 1) & !1) * 2;
                    if rest[0] >> 3 & UNW_FLAG_CHAININFO != 0 {
                        len += RUNTIME_FUNCTION_SIZE;
                    }
                    Added {
                        tramp,
                        start: e.begin - start,
                        end: e.end - start,
                        info: rest[..len].to_vec(),
                    }
                })
                .collect()
        }

        /// The entries of trampoline `tramp` whose unwind information is chained, as ranges.
        fn chained(&self, tramp: usize) -> Vec<(u32, u32)> {
            self.added()
                .iter()
                .filter(|a| a.tramp == tramp && a.info[0] >> 3 & UNW_FLAG_CHAININFO != 0)
                .map(|a| (a.start, a.end))
                .collect()
        }
    }

    /// The chained unwind information for the function at `rva` of the synthetic image.
    fn chained_to(built: &Built, rva: u32, frame: (u8, u8)) -> Vec<u8> {
        let entry = built
            .table()
            .into_iter()
            .find(|e| e.begin == rva)
            .expect("no such function");
        unwind_info_bytes(UNW_FLAG_CHAININFO, 0, frame, &[], Some(&entry)).unwrap()
    }

    // -- Reading ---------------------------------------------------------------------------

    fn image_of<'a>(ctx: &PeContext, data: &'a [u8]) -> Image<'a> {
        Image::new(data, ctx)
    }

    #[test]
    fn unwind_information_of_a_real_function_is_read() {
        // `__tmainCRTStartup` of a MinGW program, as llvm-readobj prints it: prologue of
        // 16 bytes; sub rsp, 88 and eight pushes.
        let bytes = [
            0x01, 0x10, 0x09, 0x00, 0x10, 0xA2, 0x0C, 0x30, 0x0B, 0x60, 0x0A, 0x70, 0x09, 0x50,
            0x08, 0xC0, 0x06, 0xD0, 0x04, 0xE0, 0x02, 0xF0, 0x00, 0x00,
        ];
        let mut image = Synthetic::new();
        let rva = image.info(&bytes);
        let (ctx, data) = image.finish();
        let info = read_unwind_info(&image_of(&ctx, &data), rva).unwrap();
        assert_eq!((info.flags, info.prolog), (0, 16));
        assert_eq!((info.frame_register, info.frame_offset), (0, 0));
        assert_eq!(info.chained, None);
        let ops: Vec<(u8, Op)> = info.codes.iter().map(|c| (c.offset, c.op)).collect();
        assert_eq!(
            ops,
            [
                (0x10, Op::Alloc(88)),
                (0x0C, Op::Push(3)),
                (0x0B, Op::Push(6)),
                (0x0A, Op::Push(7)),
                (0x09, Op::Push(5)),
                (0x08, Op::Push(12)),
                (0x06, Op::Push(13)),
                (0x04, Op::Push(14)),
                (0x02, Op::Push(15)),
            ]
        );
    }

    #[test]
    fn every_version_1_unwind_code_is_read_with_its_slots() {
        let slots = [
            unwind_slot(30, UWOP_SAVE_XMM128_FAR, 6),
            0x1000,
            0x0000,
            unwind_slot(24, UWOP_SAVE_XMM128, 7),
            3,
            unwind_slot(20, UWOP_SAVE_NONVOL_FAR, RSI),
            0x2000,
            0x0001,
            unwind_slot(16, UWOP_SAVE_NONVOL, RBX),
            4,
            unwind_slot(12, UWOP_SET_FPREG, 0),
            unwind_slot(8, UWOP_ALLOC_LARGE, 1),
            0x0000,
            0x0010,
            unwind_slot(4, UWOP_ALLOC_LARGE, 0),
            0x0100,
            unwind_slot(2, UWOP_ALLOC_SMALL, 0),
            unwind_slot(1, UWOP_PUSH_NONVOL, RBP),
            unwind_slot(0, UWOP_PUSH_MACHFRAME, 1),
        ];
        let mut image = Synthetic::new();
        let rva = image.info(&info(30, (RBP, 2), &slots));
        let (ctx, data) = image.finish();
        let read = read_unwind_info(&image_of(&ctx, &data), rva).unwrap();
        assert_eq!((read.frame_register, read.frame_offset), (RBP, 2));
        let ops: Vec<(Op, usize)> = read.codes.iter().map(|c| (c.op, c.slots.len())).collect();
        assert_eq!(
            ops,
            [
                (Op::Save, 3),
                (Op::Save, 2),
                (Op::Save, 3),
                (Op::Save, 2),
                (Op::SetFp, 1),
                (Op::Alloc(0x10_0000), 3),
                (Op::Alloc(0x800), 2),
                (Op::Alloc(8), 1),
                (Op::Push(RBP), 1),
                (Op::MachFrame, 1),
            ]
        );
        // Every slot is accounted for, in order.
        let all: Vec<u16> = read.codes.iter().flat_map(|c| c.slots.clone()).collect();
        assert_eq!(all, slots);
    }

    #[test]
    fn a_chained_record_leads_to_the_primary_one() {
        let mut image = Synthetic::new();
        let mut slots = alloc_slots(5, 0x20);
        slots.push(push(1, RBX));
        let parent = image.function(PLAIN, &info(5, (0, 0), &slots));
        let parent_entry = image.table[0];
        // A second part of the same function: one more allocation, then "as the parent".
        let child_info = unwind_info_bytes(
            UNW_FLAG_CHAININFO,
            4,
            (0, 0),
            &alloc_slots(4, 0x10),
            Some(&parent_entry),
        )
        .unwrap();
        let child = image.function(&[0x48, 0x83, 0xEC, 0x10, 0x90, 0xC3], &child_info);
        let (ctx, data) = image.finish();
        let img = image_of(&ctx, &data);

        let function = resolve_function(&img, image.table[1]).unwrap();
        assert_eq!(function.entry.begin, child);
        assert_eq!(function.primary_begin, parent);
        assert_eq!(function.parents, [(parent, 5)]);
        assert_eq!(
            function.ops,
            [Op::Alloc(0x10), Op::Alloc(0x20), Op::Push(RBX)]
        );
        assert_eq!(function.info.chained, Some(parent_entry));
    }

    #[test]
    fn unwind_information_that_cannot_be_interpreted_is_an_error() {
        let mut image = Synthetic::new();
        // Version 2 (epilogue codes).
        let v2 = image.info(&[0x02, 0x00, 0x00, 0x00]);
        // Operation 6 is an epilogue code in version 2 and nothing in version 1.
        let op6 = image.info(&info(4, (0, 0), &[unwind_slot(4, 6, 0), 0]));
        // An allocation whose size slots are cut off by the count.
        let cut = image.info(&info(4, (0, 0), &[unwind_slot(4, UWOP_ALLOC_LARGE, 1), 0]));
        // An allocation with an operation info other than 0 or 1.
        let odd = image.info(&info(4, (0, 0), &[unwind_slot(4, UWOP_ALLOC_LARGE, 2), 0]));
        // A code that takes effect behind the end of the prologue.
        let late = image.info(&info(4, (0, 0), &[push(5, RBX)]));
        // Chained, and with a handler.
        let entry = RuntimeFunction {
            begin: TEXT,
            end: TEXT + 4,
            unwind_info: XDATA,
        };
        let both = image.info(
            &unwind_info_bytes(
                UNW_FLAG_CHAININFO | UNW_FLAG_EHANDLER,
                0,
                (0, 0),
                &[],
                Some(&entry),
            )
            .unwrap(),
        );
        // A code count that runs off the end of the section, and a chained record that does.
        let off_end = image.info(&[0x01, 0x00, 0xFF, 0x00]);
        let chain_off_end = image.info(&[0x01 | UNW_FLAG_CHAININFO << 3, 0x00, 0x00, 0x00]);
        let (ctx, data) = image.finish();
        let img = image_of(&ctx, &data);

        for (rva, what) in [
            (v2, "version 2"),
            (op6, "operation 6"),
            (cut, "runs past the code count"),
            (odd, "not a version 1 unwind code"),
            (late, "5 bytes into a prologue of 4 bytes"),
            (both, "chained and has a handler"),
            (off_end, "not stored in the file"),
            (chain_off_end, "not stored in the file"),
            (XDATA + 1, "indirect"),
            (XDATA + 0x400, "not stored in the file"),
            (0x10, "not stored in the file"),
            (0xFFFF_FFFC, "not stored in the file"),
        ] {
            let err = read_unwind_info(&img, rva).expect_err(what);
            assert!(err.contains(what), "RVA {rva:#x}: {err}");
        }
    }

    #[test]
    fn a_chain_that_does_not_end_is_an_error() {
        let mut image = Synthetic::new();
        // Unwind information chained to an entry that points back at it.
        let own = RuntimeFunction {
            begin: TEXT,
            end: TEXT + 4,
            unwind_info: XDATA,
        };
        image.function(
            &[0x90, 0x90, 0x90, 0xC3],
            &unwind_info_bytes(UNW_FLAG_CHAININFO, 0, (0, 0), &[], Some(&own)).unwrap(),
        );
        let (ctx, data) = image.finish();
        let err = resolve_function(&image_of(&ctx, &data), image.table[0]).unwrap_err();
        assert!(err.contains("chained more than"), "{err}");
    }

    #[test]
    fn only_bytes_the_file_stores_can_be_read() {
        let mut image = Synthetic::new();
        image.info(&[1, 0, 0, 0]);
        let (mut ctx, data) = image.finish();
        let img = image_of(&ctx, &data);
        // The last four bytes of a section, and nothing behind them.
        assert_eq!(img.read(XDATA, 4), Some(&[1u8, 0, 0, 0][..]));
        assert_eq!(img.read(XDATA + 4, 0), Some(&[][..]));
        assert_eq!(img.read(XDATA + 2, 4), None);
        assert_eq!(img.read(XDATA + 4, 1), None);
        // Between sections, below the first, and at the top of the address space.
        assert_eq!(img.read(0x2800, 1), None);
        assert_eq!(img.read(0, 1), None);
        assert_eq!(img.read(u32::MAX, 2), None);

        // Sections that lie about themselves: data beyond the end of the file, a file
        // offset that wraps, an address below the image base.
        ctx.sections[0].raw_offset = (FILE_LEN - 2) as u64;
        ctx.sections[1].raw_offset = u64::MAX - 1;
        ctx.sections[2].virtual_address = 0x1000;
        let img = image_of(&ctx, &data);
        assert_eq!(img.read(TEXT, 2).map(<[u8]>::len), Some(2));
        assert_eq!(img.read(TEXT, 3), None);
        assert_eq!(img.read(PDATA, 1), None);
        assert_eq!(img.read(XDATA, 1), None);
    }

    /// The function table of an image whose table is `records`, or why it is refused.
    fn table_of(records: &[(u32, u32, u32)], extra: &[u8]) -> Result<Vec<RuntimeFunction>, String> {
        let mut pdata = Vec::new();
        for &(begin, end, unwind_info) in records {
            RuntimeFunction {
                begin,
                end,
                unwind_info,
            }
            .write(&mut pdata);
        }
        pdata.extend_from_slice(extra);
        let (ctx, data) = Synthetic::new().finish_with_table(&pdata);
        let (rva, size) = exception_directory(&data, &ctx).expect("a directory");
        read_function_table(&image_of(&ctx, &data), rva, size, ADDED)
    }

    #[test]
    fn a_function_table_is_read_and_its_padding_dropped() {
        let table = table_of(
            &[
                (0x1000, 0x1010, 0x4000),
                (0x1010, 0x1020, 0x4004),
                (0x1040, 0x1050, 0x4000),
            ],
            &[0; 24],
        )
        .unwrap();
        assert_eq!(table.len(), 3);
        assert_eq!(
            table[1],
            RuntimeFunction {
                begin: 0x1010,
                end: 0x1020,
                unwind_info: 0x4004
            }
        );
    }

    #[test]
    fn a_function_table_the_system_could_not_search_is_refused() {
        type Case<'a> = (&'a [(u32, u32, u32)], &'a [u8], &'a str);
        let cases: &[Case<'_>] = &[
            (
                &[(0x1000, 0x1010, 0x4000)],
                &[0u8; 5],
                "not a multiple of 12",
            ),
            (
                &[(0x1010, 0x1020, 0x4000), (0x1000, 0x1008, 0x4000)],
                &[],
                "out of order",
            ),
            (
                &[(0x1000, 0x1020, 0x4000), (0x1010, 0x1030, 0x4000)],
                &[],
                "overlaps",
            ),
            (&[(0x1000, 0x1000, 0x4000)], &[], "empty or reversed"),
            (&[(0x1020, 0x1010, 0x4000)], &[], "empty or reversed"),
            (
                &[(0x1000, 0x1010, 0x4000), (0x4FF0, 0x5001, 0x4000)],
                &[],
                "outside the image",
            ),
            (
                &[(0x1000, 0x1010, 0x4000), (0xFFFF_FFF0, 0xFFFF_FFFF, 0)],
                &[],
                "outside the image",
            ),
            // A zero record in the middle is not padding.
            (
                &[(0, 0, 0), (0x1000, 0x1010, 0x4000)],
                &[],
                "empty or reversed",
            ),
        ];
        for (records, extra, what) in cases {
            let err = table_of(records, extra).expect_err(what);
            assert!(err.contains(what), "{records:x?}: {err}");
        }
    }

    #[test]
    fn a_function_table_outside_the_file_is_refused() {
        let image = Synthetic::new();
        let (ctx, data) = image.finish_with_table(&[0u8; 24]);
        let img = image_of(&ctx, &data);
        // The directory says the table is bigger than its section, or somewhere else.
        for (rva, size) in [
            (PDATA, 0x1200),
            (PDATA + 12, 24),
            (0x2000, 12),
            (0xFFFF_FFF8, 12),
        ] {
            let err = read_function_table(&img, rva, size, ADDED).unwrap_err();
            assert!(
                err.contains("not stored in the file"),
                "{rva:#x}+{size:#x}: {err}"
            );
        }
    }

    #[test]
    fn the_exception_directory_is_found_only_where_the_headers_have_one() {
        let mut image = Synthetic::new();
        image.function(PLAIN, &plain_info());
        let (ctx, mut data) = image.finish();
        assert_eq!(exception_directory(&data, &ctx), Some((PDATA, 12)));
        // Fewer directories than four.
        data[OPT + 108..OPT + 112].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(exception_directory(&data, &ctx), None);
        data[OPT + 108..OPT + 112].copy_from_slice(&16u32.to_le_bytes());
        // An empty entry.
        let entry = OPT + 112 + EXCEPTION_DIRECTORY * 8;
        data[entry..entry + 8].fill(0);
        assert_eq!(exception_directory(&data, &ctx), None);
        // Headers cut short.
        assert_eq!(exception_directory(&data[..entry + 4], &ctx), None);
    }

    // -- The epilogue test -----------------------------------------------------------------

    /// A table with one plain function at 0x1000..0x1100, a two-part function (primary at
    /// 0x2000..0x2100, a chained part at 0x2200..0x2300) and nothing else.
    fn scan_table() -> FunctionTable {
        let plain = |begin: u32, end: u32, primary: u32, chained: bool| {
            let entry = RuntimeFunction {
                begin,
                end,
                unwind_info: 0,
            };
            Some(Function {
                entry,
                info: UnwindInfo {
                    flags: 0,
                    prolog: 0,
                    frame_register: 0,
                    frame_offset: 0,
                    codes: vec![],
                    chained: chained.then_some(entry),
                },
                primary_begin: primary,
                ops: vec![],
                parents: if chained { vec![(primary, 0)] } else { vec![] },
            })
        };
        let functions = vec![
            plain(0x1000, 0x1100, 0x1000, false),
            plain(0x2000, 0x2100, 0x2000, false),
            plain(0x2200, 0x2300, 0x2000, true),
            // An entry whose unwind information could not be read.
            None,
        ];
        let mut entries: Vec<RuntimeFunction> =
            functions.iter().flatten().map(|f| f.entry).collect();
        entries.push(RuntimeFunction {
            begin: 0x3000,
            end: 0x3100,
            unwind_info: 0,
        });
        FunctionTable {
            entries,
            functions,
            image_end: 0x8000,
        }
    }

    fn entry_of(table: &FunctionTable, index: usize, frame_register: u8) -> ScanEntry {
        let f = table.functions[index].as_ref().unwrap();
        ScanEntry {
            begin: f.entry.begin,
            end: f.entry.end,
            chained: f.info.chained.is_some(),
            frame_register,
            primary_begin: f.primary_begin,
        }
    }

    fn epilogue(adjust: Option<Adjust>, pops: &[u8]) -> Decision {
        Decision::Epilogue {
            adjust,
            pops: pops.to_vec(),
        }
    }

    #[test]
    fn the_scan_sees_an_epilogue_where_the_system_does() {
        let table = scan_table();
        let plain = entry_of(&table, 0, 0);
        let with_rbp = entry_of(&table, 0, RBP);
        // Each case ends in a byte that is not part of it, as code in a section does.
        let cases: &[(&[u8], &ScanEntry, Decision)] = &[
            (&[0xC3], &plain, epilogue(None, &[])),
            (&[0xC2, 0x08, 0x00], &plain, epilogue(None, &[])),
            (&[0xF3, 0xC3], &plain, epilogue(None, &[])),
            (
                &[0x48, 0x83, 0xC4, 0x28, 0xC3],
                &plain,
                epilogue(Some(Adjust::Add(0x28)), &[]),
            ),
            (
                &[0x48, 0x81, 0xC4, 0x00, 0x01, 0x00, 0x00, 0x5B, 0xC3],
                &plain,
                epilogue(Some(Adjust::Add(0x100)), &[3]),
            ),
            (
                &[0x5B, 0x5E, 0x41, 0x5C, 0x41, 0x5F, 0xC3],
                &plain,
                epilogue(None, &[3, 6, 12, 15]),
            ),
            // lea rsp, [rbp + 8]: an epilogue only when rbp is the frame register.
            (
                &[0x48, 0x8D, 0x65, 0x08, 0x5B, 0x5D, 0xC3],
                &with_rbp,
                epilogue(Some(Adjust::Lea(8)), &[3, 5]),
            ),
            (
                &[0x48, 0x8D, 0xA5, 0x00, 0x02, 0x00, 0x00, 0x5D, 0xC3],
                &with_rbp,
                epilogue(Some(Adjust::Lea(0x200)), &[5]),
            ),
            (
                &[0x48, 0x8D, 0x65, 0x08, 0x5B, 0x5D, 0xC3],
                &plain,
                Decision::Codes,
            ),
            // jmp [rip + disp] and rex.W jmp rax are tail calls; jmp rax is not.
            (&[0xFF, 0x25, 0, 0, 0, 0], &plain, epilogue(None, &[])),
            (&[0x5B, 0x48, 0xFF, 0xE0], &plain, epilogue(None, &[3])),
            (&[0x5B, 0xFF, 0xE0], &plain, Decision::Codes),
            // Ordinary code, including what a trampoline starts and ends with.
            (&[0x90, 0xC3], &plain, Decision::Codes),
            (&[0x48, 0x8B, 0x01, 0xC3], &plain, Decision::Codes),
            (&[0x48, 0x83, 0xEC, 0x28, 0xC3], &plain, Decision::Codes),
            (
                &[0x48, 0x8D, 0xA4, 0x24, 0x80, 0xFF, 0xFF, 0xFF, 0x9C],
                &with_rbp,
                Decision::Codes,
            ),
            (
                &[0x59, 0x58, 0x9D, 0x48, 0x8D, 0xA4, 0x24, 0x80, 0, 0, 0],
                &plain,
                Decision::Codes,
            ),
            (
                &[0xE8, 0, 0, 0, 0, 0x48, 0x83, 0x04, 0x24, 0x10],
                &plain,
                Decision::Codes,
            ),
            (
                &[0x48, 0x83, 0x04, 0x24, 0x10, 0xC3],
                &plain,
                Decision::Codes,
            ),
        ];
        for (code, entry, expected) in cases {
            let mut code = code.to_vec();
            code.extend_from_slice(&[0xCC; 8]);
            for skip_repne in [false, true] {
                assert_eq!(
                    scan(&code, 0x1010, entry, &table, skip_repne).as_ref(),
                    Some(expected),
                    "{code:02x?}"
                );
            }
        }
    }

    #[test]
    fn the_two_variants_differ_only_for_a_repne_prefix() {
        let table = scan_table();
        let entry = entry_of(&table, 0, 0);
        let code = [0x5B, 0xF2, 0xC3, 0xCC, 0xCC, 0xCC];
        assert_eq!(
            scan(&code, 0x1010, &entry, &table, false),
            Some(Decision::Codes)
        );
        assert_eq!(
            scan(&code, 0x1010, &entry, &table, true),
            Some(epilogue(None, &[3]))
        );
        assert_eq!(
            decide(&code, 0x1010, &entry, &table),
            Some([Decision::Codes, epilogue(None, &[3])])
        );
    }

    /// `jmp rel32` at `pc` to `target`.
    fn jmp(pc: u32, target: u32) -> Vec<u8> {
        let mut code = vec![0xE9];
        code.extend_from_slice(&target.wrapping_sub(pc + 5).to_le_bytes());
        code
    }

    #[test]
    fn a_jump_is_an_epilogue_unless_it_stays_in_the_function() {
        let table = scan_table();
        let plain = entry_of(&table, 0, 0);
        let primary = entry_of(&table, 1, 0);
        let part = entry_of(&table, 2, 0);
        let tail_call = Some(epilogue(None, &[]));
        let stays = Some(Decision::Codes);
        for (entry, pc, target, expected) in [
            // Inside the entry; to its own first address (a recursive tail call).
            (&plain, 0x1010, 0x1080, &stays),
            (&plain, 0x1010, 0x1000, &tail_call),
            // To another function, to no function, to a function part of something else.
            (&plain, 0x1010, 0x2010, &tail_call),
            (&plain, 0x1010, 0x1800, &tail_call),
            (&plain, 0x1010, 0x2210, &tail_call),
            // Between the parts of one function, but not to its first address.
            (&primary, 0x2010, 0x2210, &stays),
            (&part, 0x2210, 0x2010, &stays),
            (&part, 0x2210, 0x2000, &tail_call),
            // To the first address of the part itself: not the function's first address.
            (&part, 0x2210, 0x2200, &stays),
            // Where the lookup cannot be answered: unreadable unwind information, outside
            // the original image.
            (&plain, 0x1010, 0x3010, &None),
            (&plain, 0x1010, 0x9000, &None),
        ] {
            assert_eq!(
                &scan(&jmp(pc, target), pc, entry, &table, false),
                expected,
                "jump from {pc:#x} to {target:#x}"
            );
        }
        // A short jump is judged the same way, and a jump below address 0 is unknown.
        assert_eq!(scan(&[0xEB, 0x10], 0x1010, &plain, &table, false), stays);
        assert_eq!(
            scan(&[0xEB, 0xEE], 0x1010, &plain, &table, false),
            tail_call
        );
        assert_eq!(
            scan(
                &jmp(0x10, 0u32.wrapping_sub(0x100)),
                0x10,
                &plain,
                &table,
                false
            ),
            None
        );
    }

    #[test]
    fn a_scan_that_runs_out_of_bytes_decides_nothing() {
        let table = scan_table();
        let entry = entry_of(&table, 0, 0);
        for code in [
            &[][..],
            &[0x48],
            &[0x48, 0x83, 0xC4],
            &[0x48, 0x83, 0xC4, 0x28],
            &[0x48, 0x81, 0xC4, 0x00],
            &[0x5B],
            &[0x41],
            &[0x5B, 0xE9, 0x00, 0x00],
            &[0xEB],
            &[0xF3],
            &[0xFF],
        ] {
            assert_eq!(
                scan(code, 0x1010, &entry, &table, false),
                None,
                "{code:02x?}"
            );
            assert_eq!(
                scan(code, 0x1010, &entry, &table, true),
                None,
                "{code:02x?}"
            );
        }
    }

    // -- An epilogue against the unwind codes ----------------------------------------------

    fn function_with(ops: &[Op], frame: (u8, u8)) -> Function {
        Function {
            entry: RuntimeFunction {
                begin: 0x1000,
                end: 0x1100,
                unwind_info: 0,
            },
            info: UnwindInfo {
                flags: 0,
                prolog: 0,
                frame_register: frame.0,
                frame_offset: frame.1,
                codes: vec![],
                chained: None,
            },
            primary_begin: 0x1000,
            ops: ops.to_vec(),
            parents: vec![],
        }
    }

    #[test]
    fn a_complete_epilogue_says_what_the_unwind_codes_say() {
        use Adjust::{Add, Lea};
        // push rsi; push rbx; sub rsp, 0x28 (codes in unwind order).
        let plain = function_with(&[Op::Alloc(0x28), Op::Push(RBX), Op::Push(RSI)], (0, 0));
        assert!(epilogue_undoes_frame(Some(Add(0x28)), &[RBX, RSI], &plain));
        let incomplete: &[(Option<Adjust>, &[u8])] = &[
            (Some(Add(0x28)), &[RBX]),
            (Some(Add(0x28)), &[RSI, RBX]),
            (Some(Add(0x28)), &[RBX, RSI, RBP]),
            (Some(Add(0x20)), &[RBX, RSI]),
            (Some(Add(-0x28)), &[RBX, RSI]),
            (None, &[RBX, RSI]),
            (None, &[]),
            (Some(Lea(0x28)), &[RBX, RSI]),
        ];
        for (adjust, pops) in incomplete {
            assert!(
                !epilogue_undoes_frame(*adjust, pops, &plain),
                "{adjust:?} {pops:?}"
            );
        }

        // Pushes only, and nothing at all.
        let pushes = function_with(&[Op::Push(RBX)], (0, 0));
        assert!(epilogue_undoes_frame(None, &[RBX], &pushes));
        assert!(!epilogue_undoes_frame(None, &[], &pushes));
        assert!(!epilogue_undoes_frame(Some(Add(8)), &[RBX], &pushes));
        let empty = function_with(&[], (0, 0));
        assert!(epilogue_undoes_frame(None, &[], &empty));
        assert!(!epilogue_undoes_frame(None, &[RBX], &empty));

        // Registers saved with a mov do not take part; two allocations add up.
        let saves = function_with(
            &[
                Op::Save,
                Op::Alloc(0x40),
                Op::Save,
                Op::Alloc(0x8),
                Op::Push(RBX),
            ],
            (0, 0),
        );
        assert!(epilogue_undoes_frame(Some(Add(0x48)), &[RBX], &saves));

        // What an epilogue cannot mirror: an allocation between pushes, an interrupt frame.
        let mixed = function_with(&[Op::Push(RBX), Op::Alloc(8), Op::Push(RSI)], (0, 0));
        assert!(!epilogue_undoes_frame(Some(Add(8)), &[RBX, RSI], &mixed));
        let interrupt = function_with(&[Op::Alloc(8), Op::MachFrame], (0, 0));
        assert!(!epilogue_undoes_frame(Some(Add(8)), &[], &interrupt));
    }

    #[test]
    fn an_epilogue_of_a_function_with_a_frame_register_is_compared_through_it() {
        use Adjust::{Add, Lea};
        // push rbp; mov rbp, rsp; sub rsp, 0x30 (what GCC emits without optimisation).
        let gcc = function_with(&[Op::Alloc(0x30), Op::SetFp, Op::Push(RBP)], (RBP, 0));
        assert!(epilogue_undoes_frame(Some(Add(0x30)), &[RBP], &gcc));
        assert!(epilogue_undoes_frame(Some(Lea(0)), &[RBP], &gcc));
        assert!(!epilogue_undoes_frame(Some(Add(0x20)), &[RBP], &gcc));
        assert!(!epilogue_undoes_frame(Some(Lea(8)), &[RBP], &gcc));
        assert!(!epilogue_undoes_frame(None, &[RBP], &gcc));

        // push rbp; push rbx; sub rsp, 0x28; lea rbp, [rsp + 0x20].
        let msvc = function_with(
            &[Op::SetFp, Op::Alloc(0x28), Op::Push(RBX), Op::Push(RBP)],
            (RBP, 2),
        );
        assert!(epilogue_undoes_frame(Some(Lea(8)), &[RBX, RBP], &msvc));
        assert!(epilogue_undoes_frame(Some(Add(0x28)), &[RBX, RBP], &msvc));
        assert!(!epilogue_undoes_frame(Some(Lea(0)), &[RBX, RBP], &msvc));
        assert!(!epilogue_undoes_frame(Some(Lea(8)), &[RBP, RBX], &msvc));

        // push rbp; mov rbp, rsp: nothing to adjust.
        let bare = function_with(&[Op::SetFp, Op::Push(RBP)], (RBP, 0));
        assert!(epilogue_undoes_frame(None, &[RBP], &bare));
        assert!(epilogue_undoes_frame(Some(Lea(0)), &[RBP], &bare));

        // A push after the frame register was set cannot be found by the epilogue's pops.
        let late_push = function_with(&[Op::Push(RBX), Op::SetFp, Op::Push(RBP)], (RBP, 0));
        assert!(!epilogue_undoes_frame(None, &[RBX, RBP], &late_push));
    }

    // -- The trampoline --------------------------------------------------------------------

    #[test]
    fn the_coverage_trampoline_has_the_stack_shape_this_module_describes() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        let (_, data) = image.finish();
        let block = block(&data, f + 9, 7);
        let (tramps, _) = trampolines(std::slice::from_ref(&block));
        let own = analyse_own_code(&tramps[0].code).expect("the trampoline is recognised");
        // lea rsp, [rsp - 128]; pushfq; push rax; push rcx ... pop rcx; pop rax; popfq;
        // lea rsp, [rsp + 128]; then the displaced instructions.
        assert_eq!(own.steps, [(8, 128), (9, 8), (10, 8), (11, 8)]);
        assert_eq!(own.lowered_at(), 8);
        assert_eq!(own.raised_at, 55);
        assert_eq!(own.displaced_at, 65);
        assert_eq!(own.starts.first(), Some(&0));
        assert_eq!(own.starts.last(), Some(&54));

        let displaced = pair_displaced(&block, &tramps[0], own.displaced_at).unwrap();
        assert_eq!(displaced.pairs, [(0, 65), (3, 68)]);
        assert_eq!(displaced.jump_back_at, 72);
        assert!(displaced.falls_through && !displaced.trailing_call);
    }

    #[test]
    fn code_that_does_not_save_and_restore_is_not_taken_for_a_trampoline() {
        let lower = [0x48, 0x8D, 0xA4, 0x24, 0x80, 0xFF, 0xFF, 0xFF];
        let raise = [0x48, 0x8D, 0xA4, 0x24, 0x80, 0x00, 0x00, 0x00];
        let with = |middle: &[u8]| [&lower[..], middle, &raise[..], &[0x90, 0x90]].concat();
        // The reference: lower, push, pop, raise.
        let own = analyse_own_code(&with(&[0x50, 0x58])).unwrap();
        assert_eq!((own.raised_at, own.displaced_at), (10, 18));

        for (code, why) in [
            (with(&[0x50]), "the stack pointer does not come back"),
            (vec![0x58, 0x50, 0x90], "more is popped than was pushed"),
            (
                with(&[0x50, 0x58, 0x50, 0x58]),
                "the stack pointer goes down a second time",
            ),
            (with(&[0x48, 0x89, 0xC4]), "mov rsp, rax"),
            (with(&[0x48, 0x83, 0xEC, 0x08, 0x58]), "sub rsp, 8"),
            (with(&[0xE8, 0, 0, 0, 0]), "a call"),
            (with(&[0xEB, 0x00]), "a jump"),
            (with(&[0xC3]), "a return"),
            (with(&[0x54, 0x58]), "push rsp"),
            // A branch over the pop lands at a different stack depth.
            (with(&[0x50, 0x74, 0x01, 0x58]), "a branch to another depth"),
            (with(&[0x06]), "not an instruction"),
            (vec![0x90; 200], "no stack use at all"),
            (lower.to_vec(), "cut off"),
            (vec![], "empty"),
        ] {
            assert_eq!(analyse_own_code(&code), None, "{why}");
        }
        // A branch inside the code is fine when both ways run at the same depth.
        assert!(analyse_own_code(&with(&[0x50, 0x74, 0x01, 0x90, 0x58])).is_some());
    }

    #[test]
    fn a_trampoline_whose_tail_is_not_the_displaced_window_is_not_described() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        let (_, data) = image.finish();
        let block = block(&data, f + 9, 7);
        let (tramps, _) = trampolines(std::slice::from_ref(&block));
        let good = &tramps[0];
        assert!(pair_displaced(&block, good, 65).is_some());

        let altered = |edit: &dyn Fn(&mut Vec<u8>)| {
            let mut code = good.code.clone();
            edit(&mut code);
            Trampoline { va: good.va, code }
        };
        // Another instruction, a jump back to another place, bytes missing or added.
        assert!(pair_displaced(&block, &altered(&|c| c[66] ^= 0x10), 65).is_none());
        assert!(pair_displaced(&block, &altered(&|c| *c.last_mut().unwrap() ^= 1), 65).is_none());
        assert!(pair_displaced(&block, &altered(&|c| c.truncate(c.len() - 1)), 65).is_none());
        assert!(pair_displaced(&block, &altered(&|c| c.push(0x90)), 65).is_none());
        assert!(pair_displaced(&block, good, 64).is_none());
        assert!(pair_displaced(&block, good, 1000).is_none());
        // A block that does not say how long it is.
        let mut short = block.clone();
        short.displaced_len = 6;
        assert!(pair_displaced(&short, good, 65).is_none());
    }

    #[test]
    fn an_allocation_is_written_in_the_shortest_code_that_holds_it() {
        assert_eq!(alloc_slots(3, 8), [unwind_slot(3, UWOP_ALLOC_SMALL, 0)]);
        assert_eq!(alloc_slots(3, 128), [unwind_slot(3, UWOP_ALLOC_SMALL, 15)]);
        assert_eq!(
            alloc_slots(3, 136),
            [unwind_slot(3, UWOP_ALLOC_LARGE, 0), 17]
        );
        assert_eq!(
            alloc_slots(3, 0x7_FFF8),
            [unwind_slot(3, UWOP_ALLOC_LARGE, 0), 0xFFFF]
        );
        assert_eq!(
            alloc_slots(3, 0x12_3458),
            [unwind_slot(3, UWOP_ALLOC_LARGE, 1), 0x3458, 0x12]
        );
        // What is written is read back as the same operation.
        for size in [8u32, 128, 136, 0x7_FFF8, 0x8_0000, 0x12_3458] {
            let mut image = Synthetic::new();
            let rva = image.info(&info(3, (0, 0), &alloc_slots(3, size)));
            let (ctx, data) = image.finish();
            let read = read_unwind_info(&image_of(&ctx, &data), rva).unwrap();
            assert_eq!(read.codes.len(), 1);
            assert_eq!(
                (read.codes[0].offset, read.codes[0].op),
                (3, Op::Alloc(size))
            );
        }
        // More slots than the count field holds cannot be written.
        assert!(unwind_info_bytes(0, 0, (0, 0), &[0; 255], None).is_some());
        assert!(unwind_info_bytes(0, 0, (0, 0), &[0; 256], None).is_none());
    }

    // -- Blocks behind the prologue --------------------------------------------------------

    #[test]
    fn a_block_behind_the_prologue_is_chained_to_its_function() {
        let mut image = Synthetic::new();
        let other = image.function(&[0x90, 0x90, 0x90, 0x90, 0x90, 0xC3], &info(0, (0, 0), &[]));
        let f = image.function(PLAIN, &plain_info());
        let built = Built::new(&image, &[(f + 9, 7)]);

        // The original entries come first, unchanged; the table is in ascending order.
        let table = built.table();
        assert_eq!(&table[..2], &image.table[..]);
        assert!(table.windows(2).all(|w| w[0].end <= w[1].begin));
        assert!(table[2..].iter().all(|e| e.begin >= ADDED));

        // The first instruction of the trampoline, the two displaced instructions and the
        // jump back are described as "like the function".
        assert_eq!(built.chained(0), [(0, 8), (65, 77)]);
        let chained = chained_to(&built, f, (0, 0));
        assert_eq!(
            chained,
            [
                &[0x21, 0, 0, 0][..],
                &f.to_le_bytes(),
                &(f + 22).to_le_bytes(),
                &table[1].unwind_info.to_le_bytes()
            ]
            .concat()
        );
        assert!(
            built
                .added()
                .iter()
                .filter(|a| a.info[0] >> 3 & UNW_FLAG_CHAININFO != 0)
                .all(|a| a.info == chained)
        );
        let _ = other;

        let stats = built.stats();
        assert_eq!(
            (stats.original_entries, stats.blocks, stats.chained),
            (2, 1, 1)
        );
        assert_eq!((stats.undescribed, stats.incomplete, stats.leaf), (0, 0, 0));
        assert_eq!(stats.added_entries, built.added().len());
    }

    #[test]
    fn blocks_of_one_function_share_their_unwind_information() {
        let mut image = Synthetic::new();
        // Two blocks behind the prologue of one function.
        let code = [
            &PLAIN[..16],
            &[0x48, 0x8B, 0x01, 0x48, 0x83, 0xC0, 0x01],
            &PLAIN[16..],
        ]
        .concat();
        let f = image.function(&code, &plain_info());
        let built = Built::new(&image, &[(f + 9, 7), (f + 16, 7)]);
        let added = built.added();
        let first: Vec<&Added> = added.iter().filter(|a| a.tramp == 0).collect();
        let second: Vec<&Added> = added.iter().filter(|a| a.tramp == 1).collect();
        assert_eq!(first.len(), second.len());
        // Same pieces, and the very same records (not copies).
        let table = built.table();
        let per_tramp = first.len();
        for i in 0..per_tramp {
            assert_eq!(first[i].info, second[i].info);
            assert_eq!(
                table[1 + i].unwind_info,
                table[1 + per_tramp + i].unwind_info
            );
        }
    }

    #[test]
    fn the_frame_register_is_repeated_in_the_chained_record() {
        // push rbp; push rbx; sub rsp, 0x28; lea rbp, [rsp + 0x20]; a block; the epilogue.
        let code = [
            0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x8D, 0x6C, 0x24, 0x20, // prologue: 11
            0x31, 0xDB, 0xEB, 0x00, // xor ebx, ebx; jmp
            0x48, 0x8B, 0x01, 0x48, 0x83, 0xC0, 0x01, // +15: mov rax, [rcx]; add rax, 1
            0x48, 0x8D, 0x65, 0x08, 0x5B, 0x5D, 0xC3, // +22: lea rsp, [rbp + 8]; pops; ret
        ];
        let mut slots = vec![unwind_slot(11, UWOP_SET_FPREG, 0)];
        slots.extend(alloc_slots(6, 0x28));
        slots.extend([push(2, RBX), push(1, RBP)]);
        let mut image = Synthetic::new();
        let f = image.function(&code, &info(11, (RBP, 2), &slots));
        // The block in the body, and the whole epilogue as a block of its own.
        let built = Built::new(&image, &[(f + 15, 7), (f + 22, 7)]);
        let chained = chained_to(&built, f, (RBP, 2));
        assert_eq!(chained[3], 0x25, "frame register 5, offset 2");
        assert_eq!(built.chained(0), [(0, 8), (65, 77)]);
        // lea rsp, [rbp + 8]; pop rbx; pop rbp; ret: the unwinder simulates the same
        // instructions in the copy as in the original, at each of them. Nothing comes
        // back through the jump behind the ret.
        assert_eq!(built.chained(1), [(0, 8), (65, 72)]);
        assert!(
            built
                .added()
                .iter()
                .filter(|a| a.info[0] >> 3 & UNW_FLAG_CHAININFO != 0)
                .all(|a| a.info == chained)
        );
        assert_eq!(built.stats().incomplete, 0);
    }

    #[test]
    fn a_part_of_a_function_is_chained_to_only_where_the_codes_of_all_parts_are_in_force() {
        // The second part of a function, with no prologue of its own: mov rax, [rcx];
        // add rax, 1; add rsp, 0x20; pop rbx; ret. Its unwind information is chained to
        // the first part (push rbx; sub rsp, 0x20), which starts at `first_part`.
        let built_with = |first_part: u32| {
            let mut image = Synthetic::new();
            let parent = RuntimeFunction {
                begin: first_part,
                end: first_part + 0x40,
                unwind_info: image.info(&plain_info()),
            };
            let chained =
                unwind_info_bytes(UNW_FLAG_CHAININFO, 0, (0, 0), &[], Some(&parent)).unwrap();
            let f = image.function(&PLAIN[9..], &chained);
            assert_eq!(f, TEXT);
            Built::new(&image, &[(f, 7)])
        };
        // Somewhere in the code, far from every trampoline: the system applies the codes of
        // the first part at the block and at its copy.
        let built = built_with(TEXT + 0x800);
        assert_eq!(built.chained(0), [(0, 8), (65, 77)]);
        assert_eq!(built.stats().incomplete, 0);

        // The system judges the codes of a record it is led to by the distance of the
        // address from that record's start. A record that claims to start in the middle of
        // the trampoline has its codes in force in front of itself (the distance wraps
        // around) and from five bytes behind its start, and not in between.
        let tramp = ADDED + 0x100;
        let built = built_with(tramp + 62);
        assert_eq!(built.chained(0), [(0, 8), (68, 77)]);
        assert_eq!(built.stats().incomplete, 1);

        // Right in front of the trampoline: not in force at its first instruction, and
        // right in front of the block: not in force in the original. No entry either way.
        assert!(built_with(tramp - 2).unwind.is_none());
        assert!(built_with(TEXT - 3).unwind.is_none());
    }

    #[test]
    fn an_epilogue_cut_in_two_is_described_up_to_its_first_instruction() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        // The window at the epilogue: add rsp, 0x20; pop rbx. The ret stays behind.
        let built = Built::new(&image, &[(f + 16, 5)]);
        // At the add, the frame is complete: the copy is described by the unwind codes,
        // which say what the original's epilogue does. Behind it the frame is half gone,
        // and the copy no longer looks like an epilogue: no entry.
        assert_eq!(built.chained(0), [(0, 8), (65, 69)]);
        assert_eq!((built.stats().chained, built.stats().incomplete), (1, 1));
    }

    #[test]
    fn a_whole_epilogue_in_the_window_is_described_at_every_instruction() {
        // sub rsp, 0x28; nop; add rsp, 0x28; ret
        let code = [0x48, 0x83, 0xEC, 0x28, 0x90, 0x48, 0x83, 0xC4, 0x28, 0xC3];
        let mut image = Synthetic::new();
        let f = image.function(&code, &info(4, (0, 0), &alloc_slots(4, 0x28)));
        let built = Built::new(&image, &[(f + 5, 5)]);
        // add and ret; the jump back behind the ret can never run and has no entry.
        assert_eq!(built.chained(0), [(0, 8), (65, 70)]);
        assert_eq!(built.stats().incomplete, 0);
    }

    #[test]
    fn the_jump_back_into_an_epilogue_is_described_when_the_frame_is_whole() {
        // sub rsp, 0x28; a block of two instructions; add rsp, 0x28; ret
        let code = [
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x01, 0x48, 0x83, 0xC0, 0x01, 0x48, 0x83, 0xC4,
            0x28, 0xC3,
        ];
        let mut image = Synthetic::new();
        let f = image.function(&code, &info(4, (0, 0), &alloc_slots(4, 0x28)));
        let built = Built::new(&image, &[(f + 4, 7)]);
        // The jump back lands on the first instruction of the epilogue: the original
        // simulates the epilogue there, the copy uses the codes, and they agree.
        assert_eq!(built.chained(0), [(0, 8), (65, 77)]);
        assert_eq!(built.stats().incomplete, 0);

        // With an epilogue that does not undo the frame the codes describe, they do not.
        let mut image = Synthetic::new();
        let f = image.function(&code, &info(4, (0, 0), &alloc_slots(4, 0x30)));
        let built = Built::new(&image, &[(f + 4, 7)]);
        assert_eq!(built.chained(0), [(0, 8), (65, 72)]);
        assert_eq!(built.stats().incomplete, 1);
    }

    #[test]
    fn a_call_at_the_end_of_the_window_is_described_up_to_the_push_of_its_return_address() {
        // push rbx; sub rsp, 0x20; jmp; mov r10, rcx; call [r10]; add rsp, 0x20; pop rbx; ret
        let code = [
            0x53, 0x48, 0x83, 0xEC, 0x20, 0xEB, 0x00, 0x49, 0x89, 0xCA, 0x41, 0xFF, 0x12, 0x48,
            0x83, 0xC4, 0x20, 0x5B, 0xC3,
        ];
        let mut image = Synthetic::new();
        let f = image.function(&code, &plain_info());
        let built = Built::new(&image, &[(f + 7, 6)]);
        // mov (3 bytes) and `call .L` (5 bytes). The two instructions that turn the pushed
        // address into the return address and jump to the callee have no entry, and
        // neither has the jump back, which nothing reaches.
        assert_eq!(built.chained(0), [(0, 8), (65, 73)]);
        let stats = built.stats();
        assert_eq!((stats.call_tails, stats.incomplete), (1, 0));
    }

    #[test]
    fn a_block_that_starts_inside_an_epilogue_gets_no_entry() {
        // push rbx; push rsi; push rdi; push rbp; sub rsp, 0x28; nop;
        // add rsp, 0x28; pop rbp; pop rdi; pop rsi; pop rbx; ret
        let code = [
            0x53, 0x56, 0x57, 0x55, 0x48, 0x83, 0xEC, 0x28, 0x90, 0x48, 0x83, 0xC4, 0x28, 0x5D,
            0x5F, 0x5E, 0x5B, 0xC3,
        ];
        let mut slots = alloc_slots(8, 0x28);
        slots.extend([push(4, RBP), push(3, 7), push(2, RSI), push(1, RBX)]);
        let mut image = Synthetic::new();
        let f = image.function(&code, &info(8, (0, 0), &slots));
        let g = image.function(&code, &info(8, (0, 0), &slots));
        // In `f` the block starts at the epilogue: the frame is whole. In `g` it starts at
        // the first pop: the allocation is gone already, the pushed registers are not.
        let built = Built::new(&image, &[(f + 9, 5), (g + 13, 5)]);
        assert_eq!(built.chained(0), [(0, 8), (65, 69)]);
        assert!(built.added().iter().all(|a| a.tramp == 0));
        let stats = built.stats();
        assert_eq!((stats.chained, stats.undescribed), (1, 1));
    }

    #[test]
    fn a_window_that_leaves_its_function_gets_no_entry() {
        let mut image = Synthetic::new();
        // A function table entry that ends in the middle of the block's window.
        let f = image.function(PLAIN, &plain_info());
        image.table[0].end = f + 12;
        let built = Built::new(&image, &[(f + 9, 7)]);
        assert!(built.unwind.is_none(), "nothing could be described");

        // Leaf code that runs into a function, next to a block that can be described.
        let mut image = Synthetic::new();
        let leaf = image.leaf(&[0x90; 16]);
        let f = image.function(PLAIN, &plain_info());
        assert_eq!(f, leaf + 16);
        let built = Built::new(&image, &[(leaf + 12, 5), (f + 9, 7)]);
        assert!(built.added().iter().all(|a| a.tramp == 1));
        assert_eq!(built.chained(1), [(0, 8), (65, 77)]);
        let stats = built.stats();
        assert_eq!((stats.chained, stats.leaf, stats.undescribed), (1, 0, 1));
    }

    #[test]
    fn a_function_whose_unwind_information_cannot_be_read_gets_no_entries() {
        let mut image = Synthetic::new();
        let good = image.function(PLAIN, &plain_info());
        let bad = image.function(PLAIN, &[0x02, 0, 0, 0]);
        let built = Built::new(&image, &[(good + 9, 7), (bad + 9, 7)]);
        assert_eq!(built.chained(0), [(0, 8), (65, 77)]);
        assert!(built.added().iter().all(|a| a.tramp == 0));
        let stats = built.stats();
        assert_eq!((stats.chained, stats.undescribed), (1, 1));
        // The entry itself is kept, as it was.
        assert_eq!(&built.table()[..2], &image.table[..]);
    }

    // -- The first block of a function -----------------------------------------------------

    /// The pieces of trampoline `tramp` with unwind information of their own (not chained):
    /// `(start, end, unwind information)`.
    fn own_pieces(built: &Built, tramp: usize) -> Vec<(u32, u32, Vec<u8>)> {
        built
            .added()
            .into_iter()
            .filter(|a| a.tramp == tramp && a.info[0] >> 3 & UNW_FLAG_CHAININFO == 0)
            .map(|a| (a.start, a.end, a.info))
            .collect()
    }

    /// Those among the displaced instructions: a displaced prologue.
    fn prologue_pieces(built: &Built, tramp: usize) -> Vec<(u32, u32, Vec<u8>)> {
        let mut pieces = own_pieces(built, tramp);
        pieces.retain(|p| p.0 >= 65);
        pieces
    }

    /// `push rbp; push rbx; sub rsp, 0x28; lea rbp, [rsp + 0x20]`, a body with a block at
    /// +15, and `lea rsp, [rbp + 8]; pop rbx; pop rbp; ret` at +22. Returns the code and the
    /// unwind codes.
    fn with_frame_register() -> (Vec<u8>, Vec<u16>) {
        let code = vec![
            0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x8D, 0x6C, 0x24, 0x20, // prologue: 11
            0x31, 0xDB, 0xEB, 0x00, // xor ebx, ebx; jmp
            0x48, 0x8B, 0x01, 0x48, 0x83, 0xC0, 0x01, // +15: mov rax, [rcx]; add rax, 1
            0x48, 0x8D, 0x65, 0x08, 0x5B, 0x5D, 0xC3, // +22: the epilogue
        ];
        let mut slots = vec![unwind_slot(11, UWOP_SET_FPREG, 0)];
        slots.extend(alloc_slots(6, 0x28));
        slots.extend([push(2, RBX), push(1, RBP)]);
        (code, slots)
    }

    #[test]
    fn the_first_block_is_described_with_the_unwind_codes_of_its_prologue() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        // The window is the whole prologue: push rbx; sub rsp, 0x20.
        let built = Built::new(&image, &[(f, 5)]);
        // The copies are as far from the start of their entry as the originals are from the
        // start of the function: the function's codes, at the function's offsets.
        assert_eq!(prologue_pieces(&built, 0), [(65, 70, plain_info())]);
        // The jump back runs with the complete frame: like the function.
        assert_eq!(built.chained(0), [(70, 75)]);
        let stats = built.stats();
        assert_eq!((stats.prologue, stats.chained), (1, 0));
        assert_eq!((stats.incomplete, stats.undescribed), (0, 0));
    }

    #[test]
    fn a_window_that_ends_inside_the_prologue_gets_the_codes_up_to_there() {
        let (code, slots) = with_frame_register();
        let mut image = Synthetic::new();
        let f = image.function(&code, &info(11, (RBP, 2), &slots));
        // The two pushes and the allocation. The frame register is set behind the window:
        // the description must not name it, or the unwinder would use it.
        let built = Built::new(&image, &[(f, 6)]);
        assert_eq!(
            prologue_pieces(&built, 0),
            [(65, 71, info(6, (0, 0), &slots[1..]))]
        );
        // The jump back leads into the rest of the prologue. An entry of its own would
        // make it a jump out of a function, the end of an epilogue for the unwinder; the
        // function's entry would say the frame is complete. It has none.
        assert_eq!(built.chained(0), []);
        assert_eq!((built.stats().prologue, built.stats().incomplete), (1, 1));

        // The whole prologue in the window: every code, the frame register with them, and
        // the jump back like the function.
        let built = Built::new(&image, &[(f, 11)]);
        assert_eq!(
            prologue_pieces(&built, 0),
            [(65, 76, info(11, (RBP, 2), &slots))]
        );
        assert_eq!(built.chained(0), [(76, 81)]);
        assert_eq!(built.stats().incomplete, 0);
    }

    #[test]
    fn what_follows_the_prologue_in_the_first_window_is_chained() {
        // sub rsp, 0x28; mov rax, [rcx]; add rax, 1; add rsp, 0x28; ret
        let code = [
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x01, 0x48, 0x83, 0xC0, 0x01, 0x48, 0x83, 0xC4,
            0x28, 0xC3,
        ];
        let mut image = Synthetic::new();
        let unwind = info(4, (0, 0), &alloc_slots(4, 0x28));
        let f = image.function(&code, &unwind);
        let built = Built::new(&image, &[(f, 7)]);
        // The allocation with the code that describes it; the load and the jump back with
        // the function's entry.
        assert_eq!(prologue_pieces(&built, 0), [(65, 69, unwind)]);
        assert_eq!(built.chained(0), [(69, 77)]);
        assert_eq!(built.stats().incomplete, 0);
    }

    #[test]
    fn a_prologue_that_is_not_copied_byte_for_byte_is_not_described() {
        // push rbx; mov rax, [rip + 0x10]; sub rsp, 0x20; ...: the load is encoded anew in
        // the trampoline, because it addresses memory relative to its own position.
        let code = [
            &[0x53, 0x48, 0x8B, 0x05, 0x10, 0x00, 0x00, 0x00][..],
            &PLAIN[1..],
        ]
        .concat();
        let mut slots = alloc_slots(12, 0x20);
        slots.push(push(1, RBX));
        let mut image = Synthetic::new();
        let f = image.function(&code, &info(12, (0, 0), &slots));
        let plain = image.function(PLAIN, &plain_info());
        let built = Built::new(&image, &[(f, 8), (plain + 9, 7)]);
        assert_eq!(prologue_pieces(&built, 0), []);
        assert_eq!(built.chained(0), []);
        let stats = built.stats();
        assert_eq!((stats.prologue, stats.incomplete), (1, 1));
        // The other block is not affected.
        assert_eq!(built.chained(1), [(0, 8), (65, 77)]);
    }

    #[test]
    fn an_allocation_the_unwinder_takes_for_an_epilogue_is_not_described() {
        // push rbx; add rsp, -128; mov rax, [rcx]; sub rsp, -128; pop rbx; ret. That is how
        // GCC takes 128 bytes: -128 fits in a byte. The unwinder knows `add rsp, n` as the
        // first instruction of an epilogue. In the function the load follows it, so it is
        // none; in the trampoline the jump back follows it, which for an entry of its own
        // is a jump out of the function: the end of an epilogue.
        let code = [
            0x53, 0x48, 0x83, 0xC4, 0x80, 0x48, 0x8B, 0x01, 0x48, 0x83, 0xEC, 0x80, 0x5B, 0xC3,
        ];
        let mut slots = alloc_slots(5, 128);
        slots.push(push(1, RBX));
        let unwind = info(5, (0, 0), &slots);
        let mut image = Synthetic::new();
        let f = image.function(&code, &unwind);
        let built = Built::new(&image, &[(f, 5)]);
        // The push is described, the allocation is not, and the jump back, behind the
        // whole prologue, is unwound like the function.
        assert_eq!(prologue_pieces(&built, 0), [(65, 66, unwind)]);
        assert_eq!(built.chained(0), [(70, 75)]);
        assert_eq!((built.stats().prologue, built.stats().incomplete), (1, 1));
    }

    #[test]
    fn a_block_that_starts_inside_a_prologue_gets_no_entry() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        let g = image.function(PLAIN, &plain_info());
        // In `f`: sub rsp, 0x20; xor ebx, ebx, behind the push.
        let built = Built::new(&image, &[(f + 1, 6), (g + 9, 7)]);
        assert!(built.added().iter().all(|a| a.tramp == 1));
        let stats = built.stats();
        assert_eq!(
            (stats.prologue, stats.chained, stats.undescribed),
            (0, 1, 1)
        );
    }

    // -- The trampoline's own code ---------------------------------------------------------

    /// The pieces of trampoline `tramp` in front of the displaced instructions that have
    /// unwind information of their own: the save code.
    fn save_pieces(built: &Built, tramp: usize) -> Vec<(u32, u32, Vec<u8>)> {
        let mut pieces = own_pieces(built, tramp);
        pieces.retain(|p| p.0 < 65);
        pieces
    }

    /// The unwind codes of the trampoline's own four steps down the stack, for a
    /// description that starts at offset `from` of the trampoline.
    fn own_slots(from: u8) -> Vec<u16> {
        [(11, 8), (10, 8), (9, 8), (8, 128)]
            .into_iter()
            .flat_map(|(end, size)| alloc_slots(end - from, size))
            .collect()
    }

    /// The unwind code `slots` (the first of them at prologue offset `offset`) as read.
    fn save_code_of(offset: u8, slots: &[u16]) -> UnwindCode {
        UnwindCode {
            offset,
            op: Op::Save,
            slots: slots.to_vec(),
        }
    }

    #[test]
    fn the_save_code_is_described_with_the_frame_of_the_function_under_it() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        let built = Built::new(&image, &[(f + 9, 7)]);
        // The trampoline's own steps, counted from the first instruction that runs with a
        // lowered stack pointer, then everything the function has on the stack, all of it
        // in force from the first byte. No handler and no chain.
        let mut slots = own_slots(8);
        slots.extend(alloc_slots(0, 0x20));
        slots.push(push(0, RBX));
        assert_eq!(save_pieces(&built, 0), [(8, 55, info(3, (0, 0), &slots))]);
        // Around it: the first instruction and the displaced code, like the function.
        assert_eq!(built.chained(0), [(0, 8), (65, 77)]);
        assert_eq!(built.stats().save_code, 1);
    }

    #[test]
    fn the_save_code_of_a_function_with_a_frame_register_names_it() {
        let (code, of_function) = with_frame_register();
        let mut image = Synthetic::new();
        let f = image.function(&code, &info(11, (RBP, 2), &of_function));
        let built = Built::new(&image, &[(f + 15, 7)]);
        // The frame and the saved registers are found from the frame register, wherever
        // the stack pointer is.
        let mut slots = own_slots(8);
        slots.push(unwind_slot(0, UWOP_SET_FPREG, 0));
        slots.extend(alloc_slots(0, 0x28));
        slots.extend([push(0, RBX), push(0, RBP)]);
        assert_eq!(save_pieces(&built, 0), [(8, 55, info(3, (RBP, 2), &slots))]);
    }

    #[test]
    fn the_save_code_in_front_of_a_prologue_and_in_leaf_code_has_only_its_own_codes() {
        let mut image = Synthetic::new();
        // mov eax, [rcx]; add eax, [rcx + 4]; ret
        let leaf = image.leaf(&[0x8B, 0x01, 0x03, 0x41, 0x04, 0xC3]);
        let f = image.function(PLAIN, &plain_info());
        let built = Built::new(&image, &[(leaf, 5), (f, 5)]);
        // Nothing but the return address is on the stack when either trampoline starts:
        // the description begins with the trampoline.
        let own = info(11, (0, 0), &own_slots(0));
        assert_eq!(save_pieces(&built, 0), [(0, 55, own.clone())]);
        assert_eq!(save_pieces(&built, 1), [(0, 55, own)]);
        // Leaf code gets nothing else: its displaced instructions need no entry.
        assert_eq!(built.added().iter().filter(|a| a.tramp == 0).count(), 1);
        let stats = built.stats();
        assert_eq!((stats.leaf, stats.prologue, stats.save_code), (1, 1, 2));
    }

    #[test]
    fn registers_saved_with_moves_are_found_from_every_depth_of_the_save_code() {
        // sub rsp, 0x48; mov [rsp + 0x20], rbx; movaps [rsp + 0x30], xmm6; xor ebx, ebx;
        // jmp; a block at +18; movaps xmm6, [rsp + 0x30]; mov rbx, [rsp + 0x20];
        // add rsp, 0x48; ret. No frame register.
        let code = [
            0x48, 0x83, 0xEC, 0x48, 0x48, 0x89, 0x5C, 0x24, 0x20, 0x0F, 0x29, 0x74, 0x24, 0x30,
            0x31, 0xDB, 0xEB, 0x00, 0x48, 0x8B, 0x01, 0x48, 0x83, 0xC0, 0x01, 0x0F, 0x28, 0x74,
            0x24, 0x30, 0x48, 0x8B, 0x5C, 0x24, 0x20, 0x48, 0x83, 0xC4, 0x48, 0xC3,
        ];
        const XMM6: u8 = 6;
        let mut of_function = vec![
            unwind_slot(14, UWOP_SAVE_XMM128, XMM6),
            0x30 / 16,
            unwind_slot(9, UWOP_SAVE_NONVOL, RBX),
            0x20 / 8,
        ];
        of_function.extend(alloc_slots(4, 0x48));
        let mut image = Synthetic::new();
        let f = image.function(&code, &info(14, (0, 0), &of_function));
        let built = Built::new(&image, &[(f + 18, 7)]);

        // The unwinder looks for the saved registers at their offsets from the stack
        // pointer it starts with. One description per depth, the offsets that much larger;
        // an XMM slot that is no longer at a multiple of 16 takes the far form.
        let at_depth = |depth: u16, xmm: &[u16]| {
            let mut slots = alloc_slots(0, u32::from(depth));
            slots.extend_from_slice(xmm);
            slots.extend([unwind_slot(0, UWOP_SAVE_NONVOL, RBX), (0x20 + depth) / 8]);
            slots.extend(alloc_slots(0, 0x48));
            info(0, (0, 0), &slots)
        };
        let near = unwind_slot(0, UWOP_SAVE_XMM128, XMM6);
        let far = unwind_slot(0, UWOP_SAVE_XMM128_FAR, XMM6);
        assert_eq!(
            save_pieces(&built, 0),
            [
                (8, 9, at_depth(128, &[near, (0x30 + 128) / 16])),
                (9, 10, at_depth(136, &[far, 0x30 + 136, 0])),
                (10, 11, at_depth(144, &[near, (0x30 + 144) / 16])),
                (11, 55, at_depth(152, &[far, 0x30 + 152, 0])),
            ]
        );
        assert_eq!(built.chained(0), [(0, 8), (65, 77)]);
        assert_eq!(built.stats().save_code, 1);
    }

    #[test]
    fn a_save_code_is_moved_down_the_stack_in_the_form_that_holds_its_offset() {
        let near =
            |operation: u8, scaled: u16| save_code_of(9, &[unwind_slot(9, operation, RBX), scaled]);
        let far = |operation: u8, offset: u32| {
            let slots = [
                unwind_slot(9, operation, RBX),
                offset as u16,
                (offset >> 16) as u16,
            ];
            save_code_of(9, &slots)
        };
        let int = unwind_slot(0, UWOP_SAVE_NONVOL, RBX);
        let int_far = unwind_slot(0, UWOP_SAVE_NONVOL_FAR, RBX);
        let xmm = unwind_slot(0, UWOP_SAVE_XMM128, RBX);
        let xmm_far = unwind_slot(0, UWOP_SAVE_XMM128_FAR, RBX);

        // Applied from the first byte (offset 0), the slot further away by the depth.
        assert_eq!(
            deeper_save(&near(UWOP_SAVE_NONVOL, 4), 152),
            Some(vec![int, (0x20 + 152) / 8])
        );
        assert_eq!(
            deeper_save(&near(UWOP_SAVE_XMM128, 3), 144),
            Some(vec![xmm, (0x30 + 144) / 16])
        );
        // The near forms hold the offset divided by 8 or 16 in one slot. What does not
        // divide, or does not fit, takes the far form; what fits again comes back.
        assert_eq!(
            deeper_save(&near(UWOP_SAVE_XMM128, 3), 152),
            Some(vec![xmm_far, 0x30 + 152, 0])
        );
        assert_eq!(
            deeper_save(&near(UWOP_SAVE_NONVOL, 0xFFFF), 8),
            Some(vec![int_far, 0, 8])
        );
        assert_eq!(
            deeper_save(&far(UWOP_SAVE_NONVOL_FAR, 0x9_0000), 8),
            Some(vec![int_far, 8, 9])
        );
        assert_eq!(
            deeper_save(&far(UWOP_SAVE_NONVOL_FAR, 0x1238), 8),
            Some(vec![int, 0x1240 / 8])
        );
        assert_eq!(
            deeper_save(&far(UWOP_SAVE_XMM128_FAR, 0x1_2358), 8),
            Some(vec![xmm, 0x1236])
        );
        // An offset that leaves the address space, a code cut short, another kind of code.
        assert_eq!(
            deeper_save(&far(UWOP_SAVE_NONVOL_FAR, 0xFFFF_FFF8), 8),
            None
        );
        let cut = save_code_of(9, &[unwind_slot(9, UWOP_SAVE_NONVOL_FAR, RBX), 8]);
        assert_eq!(deeper_save(&cut, 8), None);
        assert_eq!(deeper_save(&save_code_of(1, &[push(1, RBX)]), 8), None);
        assert_eq!(deeper_save(&save_code_of(1, &[]), 8), None);
    }

    #[test]
    fn the_save_code_is_not_described_over_a_frame_this_module_cannot_copy() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        let (_, data) = image.finish();
        let (tramps, _) = trampolines(&[block(&data, f + 9, 7)]);
        let own = analyse_own_code(&tramps[0].code).unwrap();

        let plain = function_with(&[], (0, 0));
        assert!(save_code_pieces(&own, Some(&plain)).is_some());
        assert!(save_code_pieces(&own, None).is_some());
        // Unwind information that is itself chained: its codes are only part of the frame.
        let mut chained = plain.clone();
        chained.info.chained = Some(chained.entry);
        assert!(save_code_pieces(&own, Some(&chained)).is_none());
        // An interrupt frame.
        let mut interrupt = plain.clone();
        interrupt.info.codes = vec![UnwindCode {
            offset: 0,
            op: Op::MachFrame,
            slots: vec![unwind_slot(0, UWOP_PUSH_MACHFRAME, 0)],
        }];
        assert!(save_code_pieces(&own, Some(&interrupt)).is_none());
        // A frame register that no code sets, and a code that sets one the header lacks.
        assert!(save_code_pieces(&own, Some(&function_with(&[], (RBP, 0)))).is_none());
        let mut unnamed = plain.clone();
        unnamed.info.codes = vec![UnwindCode {
            offset: 4,
            op: Op::SetFp,
            slots: vec![unwind_slot(4, UWOP_SET_FPREG, 0)],
        }];
        assert!(save_code_pieces(&own, Some(&unnamed)).is_none());
        // A saved register whose offset cannot be moved.
        let mut unreachable = plain;
        unreachable.info.codes = vec![save_code_of(
            4,
            &[unwind_slot(4, UWOP_SAVE_NONVOL_FAR, RBX), 0xFFF8, 0xFFFF],
        )];
        assert!(save_code_pieces(&own, Some(&unreachable)).is_none());
    }

    // -- No table, or one that cannot be used ----------------------------------------------

    #[test]
    fn an_image_without_a_function_table_gets_none() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        let (ctx, mut data) = image.finish();
        let entry = OPT + 112 + EXCEPTION_DIRECTORY * 8;
        data[entry..entry + 8].fill(0);
        assert!(Built::of(ctx, data, &[(f + 9, 7)]).unwind.is_none());

        // A 32-bit image has no unwind tables at all.
        let (mut ctx, data) = image.finish();
        ctx.is_64bit = false;
        assert!(Built::of(ctx, data, &[(f + 9, 7)]).unwind.is_none());

        // Nothing instrumented: nothing to describe.
        let (ctx, data) = image.finish();
        assert!(Built::of(ctx, data, &[]).unwind.is_none());
    }

    #[test]
    fn a_damaged_function_table_is_left_alone() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        let entry = image.table[0];
        let record = |begin: u32, end: u32| {
            let mut bytes = Vec::new();
            RuntimeFunction {
                begin,
                end,
                unwind_info: entry.unwind_info,
            }
            .write(&mut bytes);
            bytes
        };
        let good = record(entry.begin, entry.end);
        for (pdata, what) in [
            (good[..11].to_vec(), "truncated"),
            ([record(0x2000, 0x2010), good.clone()].concat(), "unsorted"),
            (
                [good.clone(), record(entry.end - 4, entry.end + 8)].concat(),
                "overlapping",
            ),
            (
                [good.clone(), record(0x9000, 0x9010)].concat(),
                "out of range",
            ),
            (record(entry.end, entry.begin), "reversed"),
        ] {
            let (ctx, data) = image.finish_with_table(&pdata);
            let built = Built::of(ctx, data, &[(f + 9, 7)]);
            assert!(
                built.unwind.is_none(),
                "{what}: the table must not be rebuilt"
            );
        }
        // A directory that points outside the file.
        let (ctx, mut data) = image.finish();
        let dir = OPT + 112 + EXCEPTION_DIRECTORY * 8;
        data[dir..dir + 4].copy_from_slice(&0x7000u32.to_le_bytes());
        assert!(Built::of(ctx, data, &[(f + 9, 7)]).unwind.is_none());
        let (ctx, mut data) = image.finish();
        data[dir + 4..dir + 8].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
        assert!(Built::of(ctx, data, &[(f + 9, 7)]).unwind.is_none());
    }

    #[test]
    fn the_table_is_installed_in_the_added_section_and_the_directory_points_at_it() {
        let mut image = Synthetic::new();
        let f = image.function(PLAIN, &plain_info());
        let built = Built::new(&image, &[(f + 9, 7)]);
        let unwind = built.unwind.as_ref().unwrap();
        assert_eq!(unwind.va % 4, 0);
        assert_eq!(unwind.end_va(), unwind.va + unwind.bytes.len() as u64);

        // The added section, stored at the end of the file.
        let section_va = BASE + u64::from(ADDED);
        let section_at = built.data.len() as u64;
        let mut data = built.data.clone();
        data.resize(data.len() + 0x1000, 0);
        unwind
            .install(&mut data, &built.ctx, section_va, section_at)
            .unwrap();
        let at = (section_at + unwind.va - section_va) as usize;
        assert_eq!(&data[at..at + unwind.bytes.len()], &unwind.bytes[..]);
        let table_rva = (unwind.va - BASE) as u32;
        assert_eq!(
            exception_directory(&data, &built.ctx),
            Some((table_rva, unwind.table_size))
        );
        assert_eq!(unwind.table_size as usize % RUNTIME_FUNCTION_SIZE, 0);

        // A section too small for the data is an error, not a write outside it.
        let mut short = built.data.clone();
        short.resize(short.len() + 16, 0);
        let before = short.clone();
        assert!(
            unwind
                .install(&mut short, &built.ctx, section_va, section_at)
                .is_err()
        );
        assert_eq!(short, before);
        assert!(
            unwind
                .install(&mut data, &built.ctx, section_va + 0x10_0000, section_at)
                .is_err()
        );
        assert!(
            unwind
                .install(&mut data, &built.ctx, section_va, u64::MAX - 8)
                .is_err()
        );
    }
}
