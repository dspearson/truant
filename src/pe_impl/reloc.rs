//! Base relocations of a rewritten PE image.
//!
//! # The problem
//!
//! An image that the loader may put anywhere lists every word that holds an absolute
//! address in its base relocation table (data directory 5, usually the `.reloc` section):
//! blocks of `(page RVA, block size)` followed by 16-bit entries, four bits of type and
//! twelve bits of offset into the page. When the image does not get its preferred base, the
//! loader adds the distance to each of those words.
//!
//! A coverage rewrite overwrites the first instructions of every basic block with a
//! `JMP rel32` and runs a copy of them at the end of a trampoline. An entry of the table
//! for a word in such a window then names bytes of a jump or of padding, and the address
//! the instruction used is in the copy, where no entry points. In 64-bit code that is rare
//! (addresses are RIP-relative; `movabs` and absolute `moffs` forms are the exceptions). In
//! 32-bit code it is nearly every block: `mov eax, [global]`, `push offset string`,
//! `call [import]`.
//!
//! The code the rewrite adds to a 32-bit image has absolute addresses of its own, which no
//! entry of the table knows: each trampoline loads the coverage map pointer and the
//! previous-location word from fixed addresses, and the init code takes the address of the
//! data area and of a string. (64-bit code reaches all of that RIP-relative.)
//!
//! # What this module does about it
//!
//! [`read_table`] reads the table exactly or not at all. [`moved_fixups`] takes the
//! entries of one window and says where each of them has to be in the trampoline, for the
//! copy of the instruction to be relocated as the original was. The generators of the added
//! code report the absolute words they write (a trampoline in its [`TrampolineNotes`]), for
//! each of them to get an entry of its own.
//!
//! [`plan`] puts that together: the entries of the image, without those in patched windows,
//! with those for the copies and with those for the added code. If that is no change at all
//! (a 64-bit image without an address in a patched window, which is nearly all of them),
//! the table of the image stays as it is. Otherwise the entries go into a new table
//! ([`RelocTable`], written by [`encode_table`]) in the section the rewrite adds, and the
//! data directory is pointed at it. The table of the image cannot grow where it is; it
//! stays in its section, unused.
//!
//! What this module does not cover, and the patcher therefore still answers by tying the
//! image to its preferred base: hook trampolines and shellcode, and the wrapper of
//! persistent mode (an entry in the window that persistent mode patches is refused here).
//!
//! # How "exact" is decided
//!
//! The copy is not the original bytes: the displaced instructions are decoded and encoded
//! again ([`crate::x86_reloc`]), which keeps most of them byte for byte but not all (a
//! padding `lea esi, [esi+eiz*1+0]` loses its SIB byte, a branch gets another displacement,
//! a trailing `call` becomes `call .L; add [sp], delta; jmp target`). So nothing is assumed
//! about offsets. The window and the copy are both decoded, and an entry is carried over
//! only if all of this holds:
//!
//! * the entry lies entirely inside the window, on the displacement or on the immediate of
//!   one instruction, and that constant has the size of the entry (the decoder reports where
//!   the constants of an instruction are);
//! * the constant is a plain number: not a branch target, and not a displacement that
//!   counts from the instruction pointer (their bytes change when the instruction moves, so
//!   an entry on one would have been wrong in the original already);
//! * the copy has as many instructions as the window (two more behind a relocated call),
//!   so that they pair up one for one;
//! * the instruction paired with the entry's instruction is the same instruction: same
//!   operation, operands, prefixes and constants, whatever its bytes are. For a relocated
//!   call that is the jump at the end, which must be the call with only the operation
//!   changed;
//! * the copy has the same constant, and it holds the same bytes.
//!
//! The entry then moves to the constant of the copy. Anything else is a [`Refusal`]: the
//! caller leaves the image tied to its preferred base, as it was before this module
//! existed, and says why. A wrong entry would only show when the image is actually moved.

use iced_x86::{ConstantOffsets, Decoder, DecoderOptions, Instruction, Mnemonic, OpKind};

use crate::disasm::BasicBlock;
use crate::pe::PeContext;
use crate::trampoline::Trampoline;
use crate::x86_reloc::{CallPolicy, relocate_displaced};

/// Index of the base relocation table in the data directories.
const BASE_RELOCATION_DIRECTORY: usize = 5;
/// Size of the header of a relocation block: the RVA of its page and its own size.
const BLOCK_HEADER: usize = 8;
/// `IMAGE_REL_BASED_ABSOLUTE`: an entry that fixes up nothing. Linkers pad blocks with it.
const REL_BASED_ABSOLUTE: u16 = 0;
/// `IMAGE_REL_BASED_HIGHLOW`: add the distance to a 32-bit word.
const REL_BASED_HIGHLOW: u16 = 3;
/// `IMAGE_REL_BASED_DIR64`: add the distance to a 64-bit word.
const REL_BASED_DIR64: u16 = 10;
/// Size of the `JMP rel32` back to the original code that ends a trampoline.
const JUMP_BACK: usize = 5;
/// Size of the `JMP rel32` that replaces the start of a block: at least that many bytes of
/// a patched block are overwritten.
const PATCH: usize = 5;
/// `IMAGE_FILE_RELOCS_STRIPPED` in the file header: the image has no base relocations and
/// can only be loaded at its preferred base.
const RELOCS_STRIPPED: u16 = 0x0001;

/// What a base relocation does to its word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FixupKind {
    /// `IMAGE_REL_BASED_HIGHLOW`: a 32-bit address.
    HighLow,
    /// `IMAGE_REL_BASED_DIR64`: a 64-bit address.
    Dir64,
}

impl FixupKind {
    /// Bytes of the word the loader changes.
    pub fn size(self) -> u32 {
        match self {
            FixupKind::HighLow => 4,
            FixupKind::Dir64 => 8,
        }
    }

    /// The `IMAGE_REL_BASED_*` number of the kind.
    fn type_code(self) -> u16 {
        match self {
            FixupKind::HighLow => REL_BASED_HIGHLOW,
            FixupKind::Dir64 => REL_BASED_DIR64,
        }
    }
}

/// One base relocation: the loader adds the distance the image was moved by to the word at
/// `rva`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fixup {
    pub rva: u32,
    pub kind: FixupKind,
}

impl Fixup {
    /// First RVA behind the word.
    pub fn end(self) -> u64 {
        u64::from(self.rva) + u64::from(self.kind.size())
    }
}

/// What the generator of a coverage trampoline knows about it beyond its bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrampolineNotes {
    /// Offsets into the trampoline of the 32-bit words of its own code that hold an absolute
    /// address of the image (where the coverage data is). The copy of the displaced
    /// instructions is not covered: what is an address in there is known from the base
    /// relocation table of the image alone.
    pub absolute_words: Vec<usize>,
    /// Where the copy of the displaced instructions is, as `(offset, length)`. `None` if the
    /// generator does not say (the 64-bit one, which the PE patcher shares with the other
    /// formats): [`moved_fixups`] then looks for the copy.
    pub displaced: Option<(usize, usize)>,
}

/// Why the base relocations of an image cannot be carried over to its rewritten form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The table of the image cannot be read exactly. The text says what is wrong with it.
    Table(String),
    /// The entry for the word at `va` belongs to code the rewrite moves, and where it
    /// belongs in the moved code cannot be told exactly. `why` completes the sentence "the
    /// base relocation at … lies in code that the rewrite moves, and …".
    NotMoved { va: u64, why: &'static str },
    /// What the rewrite is about to do does not add up. Not expected to happen; a wrong
    /// table is not written on the strength of it.
    Inconsistent(&'static str),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::Table(what) => {
                write!(f, "its base relocation table cannot be rebuilt: {what}")
            }
            Refusal::NotMoved { va, why } => write!(
                f,
                "the base relocation at 0x{va:x} lies in code that the rewrite moves, and {why}"
            ),
            Refusal::Inconsistent(what) => {
                write!(f, "no base relocation table can be written: {what}")
            }
        }
    }
}

/// Everything that stood in the way of a new table: the first [`Refusal`], and how many
/// more there were.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    pub first: Refusal,
    pub others: usize,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.first)?;
        match self.others {
            0 => Ok(()),
            others => write!(f, " ({others} more like it)"),
        }
    }
}

impl From<Refusal> for Refused {
    fn from(first: Refusal) -> Self {
        Refused { first, others: 0 }
    }
}

fn le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// File offset of the base relocation entry of the data directories, if the image has one.
fn directory_entry(data: &[u8], ctx: &PeContext) -> Option<usize> {
    crate::pe::data_directory_offset(data, ctx, BASE_RELOCATION_DIRECTORY).ok()
}

/// `len` bytes at `rva`, if one section stores all of them in the file.
fn stored<'a>(data: &'a [u8], ctx: &PeContext, rva: u32, len: usize) -> Option<&'a [u8]> {
    let va = ctx.image_base.checked_add(u64::from(rva))?;
    ctx.sections.iter().find_map(|section| {
        let offset = va.checked_sub(section.virtual_address)?;
        let end = offset.checked_add(len as u64)?;
        if end > section.virtual_size.min(section.raw_size) {
            return None;
        }
        let start = usize::try_from(section.raw_offset.checked_add(offset)?).ok()?;
        data.get(start..start.checked_add(len)?)
    })
}

/// Read the base relocation table of the image: every entry that makes the loader change a
/// word, in address order. An image without a table has no entries.
///
/// The result is either all of the table or an error that says what stands in the way; a
/// table that can only be read in part is of no use to a caller that has to write a new
/// one. Refused are: a table the file does not store, a block whose size is impossible, an
/// entry of a type other than `HIGHLOW` and `DIR64` (no linker for x86 writes one; `HIGHADJ`
/// would even take two slots), two entries whose words overlap (the order in which the
/// loader applies them would then matter), and an entry at or beyond `image_end_rva`,
/// where the rewrite puts its own section. Zero bytes behind the last block are padding.
pub fn read_table(data: &[u8], ctx: &PeContext, image_end_rva: u32) -> Result<Vec<Fixup>, String> {
    let Some(entry) = directory_entry(data, ctx) else {
        return Ok(Vec::new());
    };
    let (dir_rva, dir_size) = (le_u32(&data[entry..]), le_u32(&data[entry + 4..]));
    if dir_rva == 0 || dir_size == 0 {
        return Ok(Vec::new());
    }
    let table = stored(data, ctx, dir_rva, dir_size as usize).ok_or_else(|| {
        format!("the table (RVA 0x{dir_rva:x}, {dir_size} bytes) is not stored in the file")
    })?;

    let mut fixups = Vec::new();
    let mut at = 0usize;
    while at < table.len() {
        let rest = &table[at..];
        if rest.iter().all(|&byte| byte == 0) {
            break;
        }
        if rest.len() < BLOCK_HEADER {
            return Err(format!("{} stray bytes end the table", rest.len()));
        }
        let page = le_u32(rest);
        let size = le_u32(&rest[4..]) as usize;
        if size < BLOCK_HEADER || size > rest.len() || !size.is_multiple_of(2) {
            return Err(format!(
                "the block for page 0x{page:x} says it is {size} bytes long, with {} bytes of \
                 the table left",
                rest.len()
            ));
        }
        for slot in rest[BLOCK_HEADER..size].as_chunks::<2>().0 {
            let slot = u16::from_le_bytes(*slot);
            let rva = page
                .checked_add(u32::from(slot & 0x0FFF))
                .ok_or_else(|| format!("an entry of the block for page 0x{page:x} wraps around"))?;
            let kind = match slot >> 12 {
                REL_BASED_ABSOLUTE => continue,
                REL_BASED_HIGHLOW => FixupKind::HighLow,
                REL_BASED_DIR64 => FixupKind::Dir64,
                other => {
                    return Err(format!(
                        "the entry for RVA 0x{rva:x} has type {other}, and only HIGHLOW (3) and \
                         DIR64 (10) are understood"
                    ));
                }
            };
            fixups.push(Fixup { rva, kind });
        }
        at += size;
    }

    fixups.sort_unstable();
    if let Some(pair) = fixups
        .windows(2)
        .find(|pair| pair[0].end() > u64::from(pair[1].rva))
    {
        return Err(format!(
            "the entries for RVA 0x{:x} and RVA 0x{:x} change the same bytes",
            pair[0].rva, pair[1].rva
        ));
    }
    if let Some(last) = fixups.last()
        && last.end() > u64::from(image_end_rva)
    {
        return Err(format!(
            "the entry for RVA 0x{:x} is not inside the image",
            last.rva
        ));
    }
    Ok(fixups)
}

/// The two constants an instruction can carry in its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Constant {
    Displacement,
    Immediate,
}

/// One decoded instruction and where its constants are in its bytes.
struct Decoded {
    instr: Instruction,
    constants: ConstantOffsets,
}

impl Decoded {
    /// Offset inside the instruction of its `which` constant, if it has one of `size`
    /// bytes that is a plain number: not a displacement that counts from the instruction
    /// pointer and not a branch target, both of which change when the instruction moves.
    fn offset_of(&self, which: Constant, size: u32) -> Option<u32> {
        let size = size as usize;
        let constants = &self.constants;
        let offset = match which {
            Constant::Displacement => (constants.has_displacement()
                && constants.displacement_size() == size
                && !self.instr.is_ip_rel_memory_operand())
            .then(|| constants.displacement_offset()),
            Constant::Immediate => {
                let plain = (0..self.instr.op_count()).any(|op| {
                    matches!(
                        (self.instr.op_kind(op), size),
                        (OpKind::Immediate32 | OpKind::Immediate32to64, 4)
                            | (OpKind::Immediate64, 8)
                    )
                });
                (plain && constants.has_immediate() && constants.immediate_size() == size)
                    .then(|| constants.immediate_offset())
            }
        };
        offset.and_then(|offset| u32::try_from(offset).ok())
    }

    /// Which constant of `size` bytes starts `offset` bytes into the instruction.
    fn constant_at(&self, offset: u32, size: u32) -> Option<Constant> {
        [Constant::Displacement, Constant::Immediate]
            .into_iter()
            .find(|&which| self.offset_of(which, size) == Some(offset))
    }
}

/// Decode all of `bytes`, or nothing if a part of them is not an instruction.
fn decode_all(bytes: &[u8], ip: u64, bitness: u32) -> Option<Vec<Decoded>> {
    let mut decoder = Decoder::with_ip(bitness, bytes, ip, DecoderOptions::NONE);
    let mut out = Vec::new();
    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            return None;
        }
        let constants = decoder.get_constant_offsets(&instr);
        out.push(Decoded { instr, constants });
    }
    Some(out)
}

/// Find the copy of the displaced instructions in a trampoline whose generator does not say
/// where it put them: `(offset, length)`. A trampoline ends with the copy and a jump back,
/// and the copy at an address is what [`relocate_displaced`] makes of the window for that
/// address, so every offset is tried, and the answer only counts if exactly one fits.
fn locate_copy(block: &BasicBlock, tramp: &Trampoline, bitness: u32) -> Option<(usize, usize)> {
    let end = tramp.code.len().checked_sub(JUMP_BACK)?;
    let mut found = None;
    for at in 0..end {
        let Ok(copy) = relocate_displaced(
            &block.displaced_bytes,
            block.va,
            tramp.va.checked_add(at as u64)?,
            bitness,
            CallPolicy::Transform,
        ) else {
            continue;
        };
        if tramp.code[at..end] == copy[..] {
            if found.is_some() {
                return None;
            }
            found = Some((at, copy.len()));
        }
    }
    found
}

/// True if `jump` is `call` with nothing but the operation changed: the jump that
/// [`relocate_displaced`] makes of a trailing call.
fn is_the_call_as_a_jump(call: &Instruction, jump: &Instruction) -> bool {
    let mut as_call = *jump;
    as_call.set_code(call.code());
    jump.mnemonic() == Mnemonic::Jmp && as_call == *call
}

/// Where the base relocations of one patched window have to be once its instructions run
/// in the trampoline.
///
/// `in_window` are the entries of the table whose words overlap the window of `block`, the
/// first instructions of the block, which the rewrite replaces by a jump to `tramp`.
/// `reported` is where the generator of the trampoline says the copy of those instructions
/// is, as `(offset, length)`; without it the copy is searched for. Returns one entry per
/// entry of `in_window`, in the same order, for the same word in the copy. See the module
/// documentation for what is checked; an entry that fails a check is a [`Refusal`].
pub fn moved_fixups(
    block: &BasicBlock,
    tramp: &Trampoline,
    reported: Option<(usize, usize)>,
    in_window: &[Fixup],
    image_base: u64,
    bitness: u32,
) -> Result<Vec<Fixup>, Refusal> {
    let Some(first) = in_window.first() else {
        return Ok(Vec::new());
    };
    let va_of = |fixup: &Fixup| image_base.wrapping_add(u64::from(fixup.rva));
    let refuse = |fixup: &Fixup, why: &'static str| Refusal::NotMoved {
        va: va_of(fixup),
        why,
    };

    let window_end = block.va.wrapping_add(block.displaced_bytes.len() as u64);
    if let Some(outside) = in_window.iter().find(|fixup| {
        va_of(fixup) < block.va || va_of(fixup) + u64::from(fixup.kind.size()) > window_end
    }) {
        return Err(refuse(
            outside,
            "its word is only partly in the instructions that are moved",
        ));
    }

    let not_found = "the trampoline does not end with a copy of the moved instructions and a \
                     jump back";
    let (at, len) = reported
        .or_else(|| locate_copy(block, tramp, bitness))
        .filter(|&(at, len)| {
            at.checked_add(len)
                .and_then(|end| end.checked_add(JUMP_BACK))
                .is_some_and(|end| end == tramp.code.len())
        })
        .ok_or_else(|| refuse(first, not_found))?;
    let copy_va = tramp.va.wrapping_add(at as u64);
    let original = decode_all(&block.displaced_bytes, block.va, bitness)
        .ok_or_else(|| refuse(first, "the moved bytes are not all instructions"))?;
    let copies = decode_all(&tramp.code[at..at + len], copy_va, bitness)
        .ok_or_else(|| refuse(first, not_found))?;

    // A relocated call is three instructions (`call .L; add [sp], delta; jmp target`);
    // everything else is encoded one for one.
    let ends_in_call = original
        .last()
        .is_some_and(|last| last.instr.mnemonic() == Mnemonic::Call);
    if copies.len() != original.len() + if ends_in_call { 2 } else { 0 } {
        return Err(refuse(
            first,
            "the moved instructions became a different number of instructions",
        ));
    }

    let mut moved = Vec::with_capacity(in_window.len());
    for fixup in in_window {
        let va = va_of(fixup);
        let size = fixup.kind.size();
        let not_an_operand = "it is not on the address operand of one instruction";
        let index = original
            .iter()
            .position(|old| va >= old.instr.ip() && va < old.instr.next_ip())
            .ok_or_else(|| refuse(fixup, not_an_operand))?;
        let old = &original[index];
        let which = u32::try_from(va - old.instr.ip())
            .ok()
            .and_then(|offset| old.constant_at(offset, size))
            .ok_or_else(|| refuse(fixup, not_an_operand))?;

        let not_the_same = "the copy of its instruction is not the same instruction";
        let relocated_call = ends_in_call && index + 1 == original.len();
        let new = if relocated_call {
            &copies[index + 2]
        } else {
            &copies[index]
        };
        let same = if relocated_call {
            which == Constant::Displacement && is_the_call_as_a_jump(&old.instr, &new.instr)
        } else {
            new.instr == old.instr
        };
        let new_offset = new
            .offset_of(which, size)
            .filter(|_| same)
            .ok_or_else(|| refuse(fixup, not_the_same))?;

        // The word itself has to have come along unchanged.
        let new_va = new.instr.ip() + u64::from(new_offset);
        let old_at = (va - block.va) as usize;
        let old_word = &block.displaced_bytes[old_at..old_at + size as usize];
        let new_word = usize::try_from(new_va - tramp.va)
            .ok()
            .and_then(|start| tramp.code.get(start..start.checked_add(size as usize)?));
        if new_word != Some(old_word) {
            return Err(refuse(fixup, not_the_same));
        }
        let rva = new_va
            .checked_sub(image_base)
            .and_then(|rva| u32::try_from(rva).ok())
            .ok_or_else(|| refuse(fixup, "its new place is not inside the image"))?;
        moved.push(Fixup {
            rva,
            kind: fixup.kind,
        });
    }
    Ok(moved)
}

/// Encode base relocations the way the loader reads them: one block per 4 KiB page that
/// has entries, pages in ascending order, the entries of a page in ascending order, and
/// every block padded with an `IMAGE_REL_BASED_ABSOLUTE` entry to a multiple of four bytes.
/// The order of `fixups` does not matter.
pub fn encode_table(fixups: &[Fixup]) -> Vec<u8> {
    const PAGE_MASK: u32 = 0x0FFF;
    let mut sorted = fixups.to_vec();
    sorted.sort_unstable();

    let mut table = Vec::with_capacity(sorted.len() * 2 + 64);
    let mut rest = &sorted[..];
    while let Some(first) = rest.first() {
        let page = first.rva & !PAGE_MASK;
        let count = rest
            .iter()
            .take_while(|fixup| fixup.rva & !PAGE_MASK == page)
            .count();
        let (in_page, behind) = rest.split_at(count);
        let slots = count + count % 2;
        table.extend_from_slice(&page.to_le_bytes());
        table.extend_from_slice(&((BLOCK_HEADER + slots * 2) as u32).to_le_bytes());
        for fixup in in_page {
            let slot = (fixup.kind.type_code() << 12) | (fixup.rva & PAGE_MASK) as u16;
            table.extend_from_slice(&slot.to_le_bytes());
        }
        if slots != count {
            table.extend_from_slice(&(REL_BASED_ABSOLUTE << 12).to_le_bytes());
        }
        rest = behind;
    }
    table
}

/// A new base relocation table, ready to be put into the added section. The table of the
/// image stays where it is, unused: it cannot grow in its place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelocTable {
    va: u64,
    bytes: Vec<u8>,
}

impl RelocTable {
    /// The table for `fixups`, placed at the first address at or behind `at_va` that is a
    /// multiple of four.
    pub fn new(fixups: &[Fixup], at_va: u64) -> Self {
        RelocTable {
            va: crate::pe::align_up(at_va, 4),
            bytes: encode_table(fixups),
        }
    }

    /// First address behind the table.
    pub fn end_va(&self) -> u64 {
        self.va + self.bytes.len() as u64
    }

    /// Copy the table into the added section, which starts at `section_va` and is stored
    /// at `section_offset` in `data`, and point the base relocation directory at it.
    pub fn install(
        &self,
        data: &mut [u8],
        ctx: &PeContext,
        section_va: u64,
        section_offset: u64,
    ) -> anyhow::Result<()> {
        let outside = || anyhow::anyhow!("the base relocation table does not fit in the section");
        let start = self
            .va
            .checked_sub(section_va)
            .and_then(|delta| section_offset.checked_add(delta))
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(outside)?;
        let end = start.checked_add(self.bytes.len()).ok_or_else(outside)?;
        let rva = self
            .va
            .checked_sub(ctx.image_base)
            .and_then(|rva| u32::try_from(rva).ok())
            .ok_or_else(outside)?;
        let size = u32::try_from(self.bytes.len()).map_err(|_| outside())?;
        let entry = directory_entry(data, ctx).ok_or_else(|| {
            anyhow::anyhow!("the image has no base relocation directory to point at the table")
        })?;
        data.get_mut(start..end)
            .ok_or_else(outside)?
            .copy_from_slice(&self.bytes);
        data[entry..entry + 4].copy_from_slice(&rva.to_le_bytes());
        data[entry + 4..entry + 8].copy_from_slice(&size.to_le_bytes());
        Ok(())
    }
}

/// What a coverage rewrite is about to do to an image, as far as its base relocations are
/// concerned.
#[derive(Debug, Clone, Copy)]
pub struct Rewrite<'a> {
    pub ctx: &'a PeContext,
    /// The image before anything in it is patched.
    pub data: &'a [u8],
    /// The coverage trampolines, each with the block whose first instructions it takes.
    pub trampolines: &'a [(&'a BasicBlock, Trampoline)],
    /// What the generator said about each trampoline, in the same order.
    pub notes: &'a [TrampolineNotes],
    /// Where the init code is.
    pub init_va: u64,
    /// Offsets into the init code of the words that hold an absolute address.
    pub init_absolute_words: &'a [usize],
    /// A window whose instructions move into code this module knows nothing about (the
    /// entry of persistent mode, which runs in a wrapper), as `(address, length)`.
    pub opaque_window: Option<(u64, usize)>,
    /// Where the section that the rewrite adds starts: the end of the image as it is.
    pub section_va: u64,
}

/// What becomes of the base relocations of a rewritten image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    /// The table of the image is right for the rewritten image too: no entry lies in a
    /// patched window and the added code needs none. Or the image has no entries and says
    /// that its relocations were stripped: the loader never moves it.
    Unchanged,
    /// The rewritten image needs a new table with exactly these entries, which are in
    /// address order.
    Rebuilt(Vec<Fixup>),
}

/// Work out the base relocations of the rewritten image: the entries of the image, without
/// those in patched windows, with those for the copies of the patched instructions
/// ([`moved_fixups`]) and with one for each absolute word the added code holds.
///
/// Either every entry can be accounted for or the answer is [`Refused`]; there is no
/// table that is right "mostly". All refusals are logged at debug level.
pub fn plan(rewrite: &Rewrite<'_>) -> Result<Plan, Refused> {
    let Rewrite { ctx, data, .. } = *rewrite;

    let base = ctx.image_base;
    let rva_of = |va: u64| va.checked_sub(base).and_then(|rva| u32::try_from(rva).ok());
    let image_end = rva_of(rewrite.section_va).ok_or(Refusal::Inconsistent(
        "the added section is not inside the address range of the image",
    ))?;
    let table = read_table(data, ctx, image_end).map_err(Refusal::Table)?;

    // The loader never moves an image whose relocations were stripped: there is nothing
    // to keep right in it, and the added code needs no entries either. (An image that says
    // so and has entries all the same is treated like any other, so that its table is
    // right whichever of the two a loader believes.)
    let characteristics = (ctx.coff_header_offset as usize)
        .checked_add(18)
        .and_then(|at| data.get(at..at.checked_add(2)?));
    let stripped =
        characteristics.is_some_and(|c| u16::from_le_bytes([c[0], c[1]]) & RELOCS_STRIPPED != 0);
    if stripped && table.is_empty() {
        return Ok(Plan::Unchanged);
    }

    if rewrite.notes.len() != rewrite.trampolines.len() {
        return Err(Refusal::Inconsistent("not every trampoline has its notes").into());
    }
    let bitness = if ctx.is_64bit { 64 } else { 32 };

    // The entries whose words overlap the `len` bytes at `va`, as a range of the table.
    let entries_in = |va: u64, len: usize| {
        let start = va.saturating_sub(base);
        let end = start.saturating_add(len as u64);
        let first = table.partition_point(|fixup| fixup.end() <= start);
        let count = table[first..]
            .iter()
            .take_while(|fixup| u64::from(fixup.rva) < end)
            .count();
        first..first + count
    };
    // The entry for an absolute word that a generator reported.
    let own_word = |code_va: u64, offset: usize| {
        code_va
            .checked_add(offset as u64)
            .and_then(rva_of)
            .map(|rva| Fixup {
                rva,
                kind: FixupKind::HighLow,
            })
            .ok_or(Refusal::Inconsistent(
                "an absolute word of the added code is not inside the image",
            ))
    };

    let mut refused: Vec<Refusal> = Vec::new();
    let mut gone = vec![false; table.len()];
    let mut moved: Vec<Fixup> = Vec::new();
    let mut own: Vec<Fixup> = Vec::new();

    if let Some((va, len)) = rewrite.opaque_window {
        refused.extend(
            table[entries_in(va, len)]
                .iter()
                .map(|fixup| Refusal::NotMoved {
                    va: base + u64::from(fixup.rva),
                    why: "that code is the entry of persistent mode, which runs in a wrapper \
                          this is not worked out for",
                }),
        );
    }

    for ((block, tramp), notes) in rewrite.trampolines.iter().zip(rewrite.notes) {
        for &offset in &notes.absolute_words {
            match own_word(tramp.va, offset) {
                Ok(fixup) => own.push(fixup),
                Err(refusal) => refused.push(refusal),
            }
        }

        // The jump that replaces the window is at least five bytes long.
        let range = entries_in(block.va, block.displaced_len.max(PATCH));
        let in_window = &table[range.clone()];
        let Some(first) = in_window.first() else {
            continue;
        };
        // A window the file does not store is not patched (see `write_branch`).
        let stored = usize::try_from(block.file_offset)
            .ok()
            .and_then(|at| at.checked_add(block.displaced_len.max(PATCH)))
            .is_some_and(|end| end <= data.len());
        let result = if !stored {
            Err(Refusal::NotMoved {
                va: base + u64::from(first.rva),
                why: "the file does not store its block",
            })
        } else if block.displaced_bytes.len() != block.displaced_len {
            Err(Refusal::Inconsistent(
                "a block does not come with all of its bytes",
            ))
        } else if gone[range.clone()].contains(&true) {
            Err(Refusal::Inconsistent(
                "two patched windows share a relocation",
            ))
        } else {
            moved_fixups(block, tramp, notes.displaced, in_window, base, bitness)
        };
        match result {
            Ok(in_copy) => {
                gone[range].fill(true);
                moved.extend(in_copy);
            }
            Err(refusal) => refused.push(refusal),
        }
    }

    for &offset in rewrite.init_absolute_words {
        match own_word(rewrite.init_va, offset) {
            Ok(fixup) => own.push(fixup),
            Err(refusal) => refused.push(refusal),
        }
    }

    if let Some(first) = refused.first().cloned() {
        for refusal in &refused {
            tracing::debug!("base relocations: {refusal}");
        }
        return Err(Refused {
            first,
            others: refused.len() - 1,
        });
    }
    if moved.is_empty() && own.is_empty() {
        return Ok(Plan::Unchanged);
    }
    if directory_entry(data, ctx).is_none() {
        return Err(Refusal::Table(
            "the image has no base relocation directory that could point at a table".into(),
        )
        .into());
    }

    let mut fixups: Vec<Fixup> = table
        .iter()
        .zip(&gone)
        .filter(|&(_, &gone)| !gone)
        .map(|(&fixup, _)| fixup)
        .collect();
    let kept = fixups.len();
    fixups.extend_from_slice(&moved);
    fixups.extend_from_slice(&own);
    fixups.sort_unstable();
    if fixups
        .windows(2)
        .any(|pair| pair[0].end() > u64::from(pair[1].rva))
    {
        return Err(
            Refusal::Inconsistent("two entries of the new table change the same bytes").into(),
        );
    }
    tracing::info!(
        "base relocations: {kept} kept, {} moved into trampolines with their instructions, \
         {} added for the addresses in the new code",
        moved.len(),
        own.len(),
    );
    Ok(Plan::Rebuilt(fixups))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE32: u64 = 0x0040_0000;
    const BASE64: u64 = 0x1_4000_0000;
    /// RVA of the `.reloc` section of the test images.
    const RELOC_RVA: u32 = 0x3000;
    /// File offset of the optional header of the test images.
    const OPT: usize = 0x40 + 4 + 20;

    fn put_u16(data: &mut [u8], at: usize, value: u16) {
        data[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u32(data: &mut [u8], at: usize, value: u32) {
        data[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// File offset of the base relocation entry of the data directories of a test image.
    fn directory_offset(is_64bit: bool) -> usize {
        OPT + if is_64bit { 112 } else { 96 } + 5 * 8
    }

    /// A small image: `.text` at RVA 0x1000, and a `.reloc` section at RVA 0x3000 that holds
    /// `table`, with the base relocation directory pointing at all of it.
    fn image(is_64bit: bool, table: &[u8]) -> Vec<u8> {
        let (magic, windows_fields, optional_size): (u16, usize, usize) = if is_64bit {
            (0x20B, OPT + 24, 24 + 88 + 128)
        } else {
            (0x10B, OPT + 28, 28 + 68 + 128)
        };
        let section_table = OPT + optional_size;
        let reloc_raw = table.len().next_multiple_of(0x200).max(0x200);
        let mut data = vec![0u8; 0x400 + reloc_raw];
        data[..2].copy_from_slice(b"MZ");
        put_u32(&mut data, 0x3C, 0x40);
        data[0x40..0x44].copy_from_slice(b"PE\0\0");
        put_u16(&mut data, 0x44, if is_64bit { 0x8664 } else { 0x014C });
        put_u16(&mut data, 0x46, 2); // NumberOfSections
        put_u16(&mut data, 0x54, optional_size as u16);
        put_u16(&mut data, 0x56, 0x0002); // IMAGE_FILE_EXECUTABLE_IMAGE
        put_u16(&mut data, OPT, magic);
        put_u32(&mut data, OPT + 16, 0x1000); // AddressOfEntryPoint
        if is_64bit {
            data[windows_fields..windows_fields + 8].copy_from_slice(&BASE64.to_le_bytes());
        } else {
            put_u32(&mut data, windows_fields, BASE32 as u32);
        }
        put_u32(&mut data, OPT + 32, 0x1000); // SectionAlignment
        put_u32(&mut data, OPT + 36, 0x200); // FileAlignment
        put_u32(&mut data, OPT + 56, 0x4000); // SizeOfImage
        put_u32(&mut data, OPT + 60, 0x200); // SizeOfHeaders
        put_u32(&mut data, directory_offset(is_64bit) - 5 * 8 - 4, 16); // NumberOfRvaAndSizes
        put_u32(&mut data, directory_offset(is_64bit), RELOC_RVA);
        put_u32(
            &mut data,
            directory_offset(is_64bit) + 4,
            table.len() as u32,
        );

        let text = section_table;
        data[text..text + 5].copy_from_slice(b".text");
        put_u32(&mut data, text + 8, 0x200); // VirtualSize
        put_u32(&mut data, text + 12, 0x1000); // VirtualAddress
        put_u32(&mut data, text + 16, 0x200); // SizeOfRawData
        put_u32(&mut data, text + 20, 0x200); // PointerToRawData
        put_u32(&mut data, text + 36, 0x6000_0020);
        let reloc = section_table + 40;
        data[reloc..reloc + 6].copy_from_slice(b".reloc");
        put_u32(&mut data, reloc + 8, reloc_raw as u32);
        put_u32(&mut data, reloc + 12, RELOC_RVA);
        put_u32(&mut data, reloc + 16, reloc_raw as u32);
        put_u32(&mut data, reloc + 20, 0x400);
        put_u32(&mut data, reloc + 36, 0x4200_0040);
        data[0x400..0x400 + table.len()].copy_from_slice(table);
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

    fn read(is_64bit: bool, table: &[u8]) -> Result<Vec<Fixup>, String> {
        let data = image(is_64bit, table);
        let ctx = PeContext::parse(&data).expect("the test image parses");
        read_table(&data, &ctx, RELOC_RVA)
    }

    fn high_low(rva: u32) -> Fixup {
        Fixup {
            rva,
            kind: FixupKind::HighLow,
        }
    }

    fn dir64(rva: u32) -> Fixup {
        Fixup {
            rva,
            kind: FixupKind::Dir64,
        }
    }

    #[test]
    fn the_table_is_read_block_by_block_and_padding_is_dropped() {
        let mut table = reloc_block(0x2000, &[(3, 0x010), (3, 0xFFC), (0, 0)]);
        table.extend_from_slice(&reloc_block(0x1000, &[(3, 0x004), (3, 0x000)]));
        assert_eq!(
            read(false, &table),
            Ok(vec![
                high_low(0x1000),
                high_low(0x1004),
                high_low(0x2010),
                high_low(0x2FFC)
            ]),
            "the entries come back in address order, whatever order the blocks are in"
        );

        let table = reloc_block(0x1000, &[(10, 0x008), (3, 0x010), (10, 0x018)]);
        assert_eq!(
            read(true, &table),
            Ok(vec![dir64(0x1008), high_low(0x1010), dir64(0x1018)])
        );
    }

    #[test]
    fn an_image_without_a_table_has_no_entries() {
        assert_eq!(read(false, &[]), Ok(Vec::new()));

        // A directory with an address and no size, and one with a size and no address. (The
        // second is written after parsing: goblin refuses such an image outright.)
        for (rva, size) in [(RELOC_RVA, 0), (0, 16)] {
            let mut data = image(false, &reloc_block(0x1000, &[(3, 0x10), (0, 0)]));
            let ctx = PeContext::parse(&data).unwrap();
            put_u32(&mut data, directory_offset(false), rva);
            put_u32(&mut data, directory_offset(false) + 4, size);
            assert_eq!(read_table(&data, &ctx, RELOC_RVA), Ok(Vec::new()));
        }

        // Fewer data directories than six: the loader does not look for a table.
        let mut data = image(false, &reloc_block(0x1000, &[(3, 0x10), (0, 0)]));
        let ctx = PeContext::parse(&data).unwrap();
        put_u32(&mut data, directory_offset(false) - 5 * 8 - 4, 5);
        assert_eq!(read_table(&data, &ctx, RELOC_RVA), Ok(Vec::new()));
    }

    #[test]
    fn zero_bytes_behind_the_last_block_are_padding() {
        let mut table = reloc_block(0x1000, &[(3, 0x10), (0, 0)]);
        table.extend_from_slice(&[0; 20]);
        assert_eq!(read(false, &table), Ok(vec![high_low(0x1010)]));
    }

    #[test]
    fn a_table_that_cannot_be_read_exactly_is_an_error() {
        let good = reloc_block(0x1000, &[(3, 0x10), (0, 0)]);
        let message = |table: &[u8]| read(false, table).expect_err("the table is refused");

        // A block that claims to be longer than what is left of the table.
        let mut runaway = good.clone();
        put_u32(&mut runaway, 4, 0x4000);
        assert!(
            message(&runaway).contains("bytes long"),
            "{}",
            message(&runaway)
        );

        // A block shorter than its own header would never advance.
        let mut stuck = good.clone();
        put_u32(&mut stuck, 4, 4);
        assert!(message(&stuck).contains("bytes long"));

        // A block with half an entry.
        let mut odd = good.clone();
        odd.push(0x30);
        put_u32(&mut odd, 4, 13);
        assert!(message(&odd).contains("bytes long"));

        // Bytes that are neither a block nor padding.
        let mut stray = good.clone();
        stray.extend_from_slice(&[0, 0x10, 0, 0]);
        assert!(message(&stray).contains("stray"), "{}", message(&stray));

        // A type that is not written for x86, here HIGHADJ, whose second slot is not an entry.
        let other = reloc_block(0x1000, &[(4, 0x10), (0, 0x1234)]);
        assert!(message(&other).contains("type 4"), "{}", message(&other));

        // Two entries for overlapping words, and the same word twice.
        let overlap = reloc_block(0x1000, &[(3, 0x10), (3, 0x12)]);
        assert!(
            message(&overlap).contains("same bytes"),
            "{}",
            message(&overlap)
        );
        let twice = reloc_block(0x1000, &[(3, 0x10), (3, 0x10)]);
        assert!(message(&twice).contains("same bytes"));
        let wide = reloc_block(0x1000, &[(10, 0x10), (3, 0x14)]);
        assert!(read(true, &wide).unwrap_err().contains("same bytes"));

        // An entry whose word ends behind the image the caller knows.
        let outside = reloc_block(0x2000, &[(3, 0xFFD), (0, 0)]);
        assert!(message(&outside).contains("not inside the image"));
        let inside = reloc_block(0x2000, &[(3, 0xFFC), (0, 0)]);
        assert_eq!(read(false, &inside), Ok(vec![high_low(0x2FFC)]));
    }

    #[test]
    fn a_table_the_file_does_not_store_is_an_error() {
        // The directory is damaged after parsing: goblin refuses such an image outright.
        let table = reloc_block(0x1000, &[(3, 0x10), (0, 0)]);
        for (rva, size) in [
            (0x7F00_0000, 12),
            (RELOC_RVA, 0x1000),
            (RELOC_RVA + 0x1FC, 12),
        ] {
            let mut data = image(false, &table);
            let ctx = PeContext::parse(&data).unwrap();
            put_u32(&mut data, directory_offset(false), rva);
            put_u32(&mut data, directory_offset(false) + 4, size);
            let error = read_table(&data, &ctx, RELOC_RVA).expect_err("not stored");
            assert!(error.contains("not stored in the file"), "{error}");
        }
    }

    // -----------------------------------------------------------------------------------
    // Moving the entries of a window
    // -----------------------------------------------------------------------------------

    /// RVA of the window in the tests, and of the trampoline.
    const WINDOW: u32 = 0x1010;
    const TRAMPOLINE: u32 = 0x5000;

    fn block_at(base: u64, bytes: &[u8]) -> BasicBlock {
        BasicBlock {
            va: base + u64::from(WINDOW),
            file_offset: 0x210,
            displaced_len: bytes.len(),
            displaced_bytes: bytes.to_vec(),
            block_id: 7,
        }
    }

    /// A trampoline the way the generators build one: `own` bytes of its own code, the
    /// relocated window, the jump back. Returns it with where the copy is.
    fn trampoline(
        block: &BasicBlock,
        base: u64,
        own: usize,
        bitness: u32,
    ) -> (Trampoline, (usize, usize)) {
        let va = base + u64::from(TRAMPOLINE);
        let mut code = vec![0x90; own];
        let copy = relocate_displaced(
            &block.displaced_bytes,
            block.va,
            va + own as u64,
            bitness,
            CallPolicy::Transform,
        )
        .expect("the window can be relocated");
        code.extend_from_slice(&copy);
        let back = block.va + block.displaced_len as u64;
        let rel = back.wrapping_sub(va + code.len() as u64 + 5) as u32;
        code.push(0xE9);
        code.extend_from_slice(&rel.to_le_bytes());
        (Trampoline { va, code }, (own, copy.len()))
    }

    /// Move `fixups` (offsets into the window) of a 32-bit window. Returns the offsets of
    /// the new entries into the copy, and the copy.
    fn move32(window: &[u8], fixups: &[u32]) -> Result<(Vec<u32>, Vec<u8>), Refusal> {
        let block = block_at(BASE32, window);
        let (tramp, (at, len)) = trampoline(&block, BASE32, 46, 32);
        let in_window: Vec<Fixup> = fixups.iter().map(|&o| high_low(WINDOW + o)).collect();
        let moved = moved_fixups(&block, &tramp, Some((at, len)), &in_window, BASE32, 32)?;
        assert_eq!(moved.len(), in_window.len());
        assert!(moved.iter().all(|fixup| fixup.kind == FixupKind::HighLow));
        let copy_rva = TRAMPOLINE + at as u32;
        Ok((
            moved.iter().map(|fixup| fixup.rva - copy_rva).collect(),
            tramp.code[at..at + len].to_vec(),
        ))
    }

    fn why(refusal: Refusal) -> &'static str {
        match refusal {
            Refusal::NotMoved { why, .. } => why,
            other => panic!("unexpected refusal: {other:?}"),
        }
    }

    #[test]
    fn an_entry_follows_its_instruction_into_the_copy() {
        // mov eax, [0x403000]
        let (moved, copy) = move32(&[0xA1, 0x00, 0x30, 0x40, 0x00], &[1]).unwrap();
        assert_eq!(moved, [1]);
        assert_eq!(copy, [0xA1, 0x00, 0x30, 0x40, 0x00]);

        // push 0x404000 ; push 0x405000
        let window = [0x68, 0x00, 0x40, 0x40, 0x00, 0x68, 0x00, 0x50, 0x40, 0x00];
        assert_eq!(move32(&window, &[1, 6]).unwrap().0, [1, 6]);
        // Only the second one has an entry: the first is a number that looks like one.
        assert_eq!(move32(&window, &[6]).unwrap().0, [6]);

        // mov dword [0x403000], 0x404000: a displacement and an immediate in one instruction.
        let window = [0xC7, 0x05, 0x00, 0x30, 0x40, 0x00, 0x00, 0x40, 0x40, 0x00];
        assert_eq!(move32(&window, &[2, 6]).unwrap().0, [2, 6]);

        // push ebp ; mov ebp, esp ; mov eax, [0x403000 + ecx*4]
        let window = [0x55, 0x89, 0xE5, 0x8B, 0x04, 0x8D, 0x00, 0x30, 0x40, 0x00];
        assert_eq!(move32(&window, &[6]).unwrap().0, [6]);

        // jmp [0x406100]: an import thunk, a whole block in one instruction.
        let window = [0xFF, 0x25, 0x00, 0x61, 0x40, 0x00];
        assert_eq!(move32(&window, &[2]).unwrap().0, [2]);
    }

    #[test]
    fn an_entry_is_found_again_when_the_copy_is_encoded_differently() {
        // lea esi, [esi+eiz*1+0] (padding, four bytes with a SIB byte nobody needs) ;
        // mov eax, [0x403000]
        let window = [0x8D, 0x74, 0x26, 0x00, 0xA1, 0x00, 0x30, 0x40, 0x00];
        let (moved, copy) = move32(&window, &[5]).unwrap();
        assert_ne!(
            copy, window,
            "the encoder was expected to drop the SIB byte"
        );
        let at = moved[0] as usize;
        assert_eq!(copy[at..at + 4], [0x00, 0x30, 0x40, 0x00]);
        assert_eq!(copy[at - 1], 0xA1);

        // mov eax, [0x403000] with a SIB byte that names neither base nor index.
        let window = [0x8B, 0x04, 0x25, 0x00, 0x30, 0x40, 0x00];
        let (moved, copy) = move32(&window, &[3]).unwrap();
        let at = moved[0] as usize;
        assert_eq!(copy[at..at + 4], [0x00, 0x30, 0x40, 0x00]);
        assert_eq!(at + 4, copy.len(), "the address ends the instruction");
    }

    #[test]
    fn the_entry_of_a_relocated_call_moves_to_the_jump() {
        // push 1 ; call [0x406100]
        let window = [0x6A, 0x01, 0xFF, 0x15, 0x00, 0x61, 0x40, 0x00];
        let (moved, copy) = move32(&window, &[4]).unwrap();
        let at = moved[0] as usize;
        // push 1 ; call .L ; add dword [esp], delta ; jmp [0x406100]
        assert_eq!(copy[at - 2..at + 4], [0xFF, 0x25, 0x00, 0x61, 0x40, 0x00]);
        assert_eq!(at + 4, copy.len());
        assert_eq!(copy[2..7], [0xE8, 0, 0, 0, 0]);

        // call [0x406100 + eax*4]
        let window = [0xFF, 0x14, 0x85, 0x00, 0x61, 0x40, 0x00];
        let (moved, copy) = move32(&window, &[3]).unwrap();
        let at = moved[0] as usize;
        assert_eq!(
            copy[at - 3..at + 4],
            [0xFF, 0x24, 0x85, 0x00, 0x61, 0x40, 0x00]
        );
    }

    #[test]
    fn an_entry_that_is_not_on_an_address_operand_is_refused() {
        let not_an_operand = "it is not on the address operand of one instruction";
        // mov eax, [0x403000] ; nop ; nop: on the opcode, and one byte into the address.
        let window = [0xA1, 0x00, 0x30, 0x40, 0x00, 0x90, 0x90];
        assert_eq!(why(move32(&window, &[0]).unwrap_err()), not_an_operand);
        assert_eq!(why(move32(&window, &[2]).unwrap_err()), not_an_operand);
        assert_eq!(move32(&window, &[1]).unwrap().0, [1]);
        // Across two instructions: mov al, 1 ; mov ah, 2 ; nop
        let window = [0xB0, 0x01, 0xB4, 0x02, 0x90];
        assert_eq!(why(move32(&window, &[0]).unwrap_err()), not_an_operand);
        // A branch target is not a number that moves with the image: call rel32, jmp rel32.
        let window = [0xE8, 0x10, 0x00, 0x00, 0x00];
        assert_eq!(why(move32(&window, &[1]).unwrap_err()), not_an_operand);
        let window = [0xE9, 0x10, 0x00, 0x00, 0x00];
        assert_eq!(why(move32(&window, &[1]).unwrap_err()), not_an_operand);
        // A 16-bit immediate is too small for the entry: mov ax, 0x3000 ; nop ; nop
        let window = [0x66, 0xB8, 0x00, 0x30, 0x90, 0x90];
        assert_eq!(why(move32(&window, &[2]).unwrap_err()), not_an_operand);
        // An 8-bit displacement: mov eax, [ebp+8] ; nop ; nop
        let window = [0x8B, 0x45, 0x08, 0x90, 0x90];
        assert_eq!(why(move32(&window, &[1]).unwrap_err()), not_an_operand);
    }

    #[test]
    fn an_entry_that_reaches_out_of_the_window_is_refused() {
        let partly = "its word is only partly in the instructions that are moved";
        // mov eax, [0x403000], with entries that start in the window and end behind it,
        // and that start in front of it.
        let window = [0xA1, 0x00, 0x30, 0x40, 0x00];
        assert_eq!(why(move32(&window, &[2]).unwrap_err()), partly);
        let block = block_at(BASE32, &window);
        let (tramp, at) = trampoline(&block, BASE32, 46, 32);
        let before = [high_low(WINDOW - 2)];
        let refusal = moved_fixups(&block, &tramp, Some(at), &before, BASE32, 32).unwrap_err();
        assert_eq!(
            refusal,
            Refusal::NotMoved {
                va: BASE32 + u64::from(WINDOW) - 2,
                why: partly
            }
        );
        assert!(
            refusal.to_string().contains("0x40100e"),
            "the message names the address: {refusal}"
        );
    }

    #[test]
    fn a_trampoline_that_is_not_what_was_expected_is_refused() {
        let window = [0xA1, 0x00, 0x30, 0x40, 0x00];
        let block = block_at(BASE32, &window);
        let (tramp, (at, len)) = trampoline(&block, BASE32, 46, 32);
        let fixups = [high_low(WINDOW + 1)];
        let moved = |tramp: &Trampoline, reported| {
            moved_fixups(&block, tramp, reported, &fixups, BASE32, 32)
        };
        assert!(moved(&tramp, Some((at, len))).is_ok());
        // Without a report the copy is found by looking for it.
        assert_eq!(moved(&tramp, None), moved(&tramp, Some((at, len))));

        // A report that does not end where the jump back starts.
        assert!(moved(&tramp, Some((at, len - 1))).is_err());
        assert!(moved(&tramp, Some((at + 1, len))).is_err());
        assert!(moved(&tramp, Some((usize::MAX, 2))).is_err());
        // A copy that is another instruction: mov ecx, [0x403000] in its place.
        let mut other = Trampoline {
            va: tramp.va,
            code: tramp.code.clone(),
        };
        other
            .code
            .splice(at..at + len, [0x8B, 0x0D, 0x00, 0x30, 0x40, 0x00]);
        assert_eq!(
            why(moved(&other, Some((at, 6))).unwrap_err()),
            "the copy of its instruction is not the same instruction"
        );
        assert!(moved(&other, None).is_err(), "no copy to be found");
        // The same instruction with another address in it.
        let mut other = Trampoline {
            va: tramp.va,
            code: tramp.code.clone(),
        };
        other.code[at + 2] = 0x31;
        assert!(moved(&other, Some((at, len))).is_err());
    }

    #[test]
    fn sixty_four_bit_entries_move_with_their_instructions() {
        let move64 = |window: &[u8], fixups: &[Fixup]| {
            let block = block_at(BASE64, window);
            let (tramp, (at, len)) = trampoline(&block, BASE64, 37, 64);
            // The 64-bit generator does not say where the copy is.
            let moved = moved_fixups(&block, &tramp, None, fixups, BASE64, 64)?;
            let copy_rva = TRAMPOLINE + at as u32;
            Ok::<_, Refusal>((
                moved
                    .iter()
                    .map(|fixup| (fixup.rva - copy_rva, fixup.kind))
                    .collect::<Vec<_>>(),
                tramp.code[at..at + len].to_vec(),
            ))
        };

        // push rbp ; movabs rax, 0x140003000
        let window = [
            0x55, 0x48, 0xB8, 0x00, 0x30, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,
        ];
        let (moved, copy) = move64(&window, &[dir64(WINDOW + 3)]).unwrap();
        assert_eq!(moved, [(3, FixupKind::Dir64)]);
        assert_eq!(copy, window);

        // mov rax, [0x140003000] (the moffs64 form)
        let window = [0x48, 0xA1, 0x00, 0x30, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00];
        assert_eq!(
            move64(&window, &[dir64(WINDOW + 2)]).unwrap().0,
            [(2, FixupKind::Dir64)]
        );

        // mov eax, [0x403000] (an absolute 32-bit address in an image below 2 GiB)
        let window = [0x8B, 0x04, 0x25, 0x00, 0x30, 0x40, 0x00];
        assert_eq!(
            move64(&window, &[high_low(WINDOW + 3)]).unwrap().0,
            [(3, FixupKind::HighLow)]
        );

        // A 64-bit entry on a 32-bit immediate, and half of one in the window.
        let window = [0xB8, 0x00, 0x30, 0x40, 0x00];
        assert!(move64(&window, &[dir64(WINDOW + 1)]).is_err());
        // lea rax, [rip + 0x100]: the displacement counts from the instruction, it is no
        // address, and it is another number in the copy.
        let window = [0x48, 0x8D, 0x05, 0x00, 0x01, 0x00, 0x00];
        assert_eq!(
            why(move64(&window, &[high_low(WINDOW + 3)]).unwrap_err()),
            "it is not on the address operand of one instruction"
        );
        // call [rip + 0x200] likewise.
        let window = [0xFF, 0x15, 0x00, 0x02, 0x00, 0x00];
        assert!(move64(&window, &[high_low(WINDOW + 2)]).is_err());
        // mov edi, 1 ; call [0x406100] (absolute): the entry moves to the jump.
        let window = [
            0xBF, 0x01, 0x00, 0x00, 0x00, 0xFF, 0x14, 0x25, 0x00, 0x61, 0x40, 0x00,
        ];
        let (moved, copy) = move64(&window, &[high_low(WINDOW + 8)]).unwrap();
        let at = moved[0].0 as usize;
        assert_eq!(
            copy[at - 3..at + 4],
            [0xFF, 0x24, 0x25, 0x00, 0x61, 0x40, 0x00]
        );
    }

    #[test]
    fn a_window_without_entries_needs_nothing() {
        let block = block_at(BASE32, &[0x90; 5]);
        let tramp = Trampoline {
            va: BASE32 + u64::from(TRAMPOLINE),
            code: Vec::new(),
        };
        assert_eq!(
            moved_fixups(&block, &tramp, None, &[], BASE32, 32),
            Ok(Vec::new())
        );
    }

    // -----------------------------------------------------------------------------------
    // Writing a table
    // -----------------------------------------------------------------------------------

    /// The blocks of a table as `(page RVA, slots)`. Panics if the table is not made of
    /// whole blocks.
    fn blocks_of(table: &[u8]) -> Vec<(u32, Vec<u16>)> {
        let mut blocks = Vec::new();
        let mut rest = table;
        while !rest.is_empty() {
            let size = le_u32(&rest[4..]) as usize;
            assert!(
                size >= BLOCK_HEADER && size <= rest.len(),
                "block size {size}"
            );
            let slots = rest[BLOCK_HEADER..size]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|slot| u16::from_le_bytes(*slot))
                .collect();
            blocks.push((le_u32(rest), slots));
            rest = &rest[size..];
        }
        blocks
    }

    #[test]
    fn a_table_has_one_sorted_padded_block_for_each_page() {
        let fixups = [
            dir64(0x5008),
            high_low(0x2000),
            high_low(0x1FFC),
            high_low(0x1000),
            high_low(0x1004),
        ];
        let table = encode_table(&fixups);
        assert_eq!(
            blocks_of(&table),
            [
                // Three entries and a padding entry, so that the block is 16 bytes long.
                (0x1000, vec![0x3000, 0x3004, 0x3FFC, 0x0000]),
                (0x2000, vec![0x3000, 0x0000]),
                (0x5000, vec![0xA008, 0x0000]),
            ]
        );
        let mut expected = Vec::new();
        expected.extend_from_slice(&reloc_block(0x1000, &[(3, 0), (3, 4), (3, 0xFFC), (0, 0)]));
        expected.extend_from_slice(&reloc_block(0x2000, &[(3, 0), (0, 0)]));
        expected.extend_from_slice(&reloc_block(0x5000, &[(10, 8), (0, 0)]));
        assert_eq!(table, expected);

        // An even number of entries needs no padding; no entries, no table.
        assert_eq!(
            blocks_of(&encode_table(&[high_low(0x1010), high_low(0x1020)])),
            [(0x1000, vec![0x3010, 0x3020])]
        );
        assert!(encode_table(&[]).is_empty());
    }

    /// Entries spread over a few pages in a fixed, irregular pattern: `count` of them, from
    /// `start` on, 4 to 67 bytes apart.
    fn scattered(start: u32, count: usize, kind: FixupKind) -> Vec<Fixup> {
        let mut state = 0x2545_F491u32;
        let mut rva = start;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let fixup = Fixup { rva, kind };
                rva += kind.size() + (state >> 26);
                fixup
            })
            .collect()
    }

    #[test]
    fn a_written_table_is_read_back_as_the_same_entries() {
        for is_64bit in [false, true] {
            let kind = if is_64bit {
                FixupKind::Dir64
            } else {
                FixupKind::HighLow
            };
            let mut fixups = scattered(0x1000, 300, kind);
            // A word that starts in the last bytes of one page and ends in the next.
            fixups.retain(|fixup| fixup.end() <= 0x2FF0);
            fixups.push(high_low(0x2FFC));
            assert!(fixups.len() > 100, "{} entries", fixups.len());
            let mut shuffled = fixups.clone();
            shuffled.reverse();
            shuffled.swap(3, 40);
            let table = encode_table(&shuffled);
            assert_eq!(
                table,
                encode_table(&fixups),
                "the input order does not matter"
            );

            for (page, slots) in blocks_of(&table) {
                assert_eq!(page % 0x1000, 0);
                assert_eq!(
                    slots.len() % 2,
                    0,
                    "a block is a multiple of four bytes long"
                );
                let real: Vec<u16> = slots
                    .iter()
                    .copied()
                    .filter(|slot| slot >> 12 != 0)
                    .collect();
                assert!(
                    real.windows(2)
                        .all(|pair| pair[0] & 0xFFF < pair[1] & 0xFFF)
                );
                assert!(real.len() + 1 >= slots.len(), "at most one padding entry");
            }
            assert_eq!(read(is_64bit, &table), Ok(fixups));
        }
    }

    #[test]
    fn the_table_is_put_into_the_section_and_the_directory_points_at_it() {
        let fixups = scattered(0x1000, 40, FixupKind::HighLow);
        let mut data = image(false, &[0; 0x100]);
        let ctx = PeContext::parse(&data).unwrap();
        let section_va = BASE32 + u64::from(RELOC_RVA);

        // Asked for at an odd address, the table starts at the next multiple of four.
        let table = RelocTable::new(&fixups, section_va + 0x21);
        assert_eq!(
            table.end_va(),
            section_va + 0x24 + encode_table(&fixups).len() as u64
        );
        table.install(&mut data, &ctx, section_va, 0x400).unwrap();
        let dir = directory_offset(false);
        assert_eq!(le_u32(&data[dir..]), RELOC_RVA + 0x24);
        assert_eq!(
            le_u32(&data[dir + 4..]) as usize,
            encode_table(&fixups).len()
        );
        assert_eq!(
            data[0x424..0x424 + encode_table(&fixups).len()],
            encode_table(&fixups)[..]
        );
        assert_eq!(read_table(&data, &ctx, RELOC_RVA), Ok(fixups.clone()));

        // A table that does not fit where it is asked for changes nothing.
        let before = data.clone();
        let behind = RelocTable::new(&fixups, section_va + 0x1F0);
        assert!(behind.install(&mut data, &ctx, section_va, 0x400).is_err());
        let below = RelocTable::new(&fixups, section_va - 0x10);
        assert!(below.install(&mut data, &ctx, section_va, 0x400).is_err());
        // An image that declares fewer than six data directories has nowhere to point from.
        put_u32(&mut data, dir - 5 * 8 - 4, 5);
        let before_without = data.clone();
        assert!(table.install(&mut data, &ctx, section_va, 0x400).is_err());
        assert_eq!(data, before_without);
        put_u32(&mut data, dir - 5 * 8 - 4, 16);
        assert_eq!(data, before);
    }

    // -----------------------------------------------------------------------------------
    // The entries of a rewritten image
    // -----------------------------------------------------------------------------------

    /// RVA at which the rewrite of a test image adds its section: the end of the image.
    const ADDED: u32 = 0x4000;
    /// RVA of the init code in the tests.
    const INIT: u32 = 0x4010;
    /// `mov eax, [0x403000]`: a window with an address at offset 1.
    const LOAD: [u8; 5] = [0xA1, 0x00, 0x30, 0x40, 0x00];

    /// A block of five-byte window `bytes` at `rva` of the `.text` section of a test image.
    fn block_in_text(base: u64, rva: u32, bytes: &[u8]) -> BasicBlock {
        BasicBlock {
            va: base + u64::from(rva),
            file_offset: u64::from(rva - 0x1000 + 0x200),
            displaced_len: bytes.len(),
            displaced_bytes: bytes.to_vec(),
            block_id: 7,
        }
    }

    /// What a 32-bit generator says about a trampoline of [`trampoline`] with 46 bytes of
    /// its own: three absolute words, and where the copy is.
    fn notes32(copy: (usize, usize)) -> TrampolineNotes {
        TrampolineNotes {
            absolute_words: vec![3, 10, 20],
            displaced: Some(copy),
        }
    }

    /// The plan for a rewrite of `data` with these trampolines and nothing else.
    fn plan_for(
        data: &[u8],
        ctx: &PeContext,
        trampolines: &[(&BasicBlock, Trampoline)],
        notes: &[TrampolineNotes],
    ) -> Result<Plan, Refused> {
        plan(&Rewrite {
            ctx,
            data,
            trampolines,
            notes,
            init_va: ctx.image_base + u64::from(INIT),
            init_absolute_words: &[],
            opaque_window: None,
            section_va: ctx.image_base + u64::from(ADDED),
        })
    }

    #[test]
    fn the_new_table_keeps_moves_and_adds_entries() {
        // Entries: in the window, elsewhere in the code, and in another page.
        let mut table = reloc_block(0x1000, &[(3, 0x011), (3, 0x100)]);
        table.extend_from_slice(&reloc_block(0x2000, &[(3, 0x008), (0, 0)]));
        let data = image(false, &table);
        let ctx = PeContext::parse(&data).unwrap();
        let block = block_at(BASE32, &LOAD);
        let (tramp, copy) = trampoline(&block, BASE32, 46, 32);
        let trampolines = [(&block, tramp)];
        let notes = [notes32(copy)];

        let rewrite = Rewrite {
            ctx: &ctx,
            data: &data,
            trampolines: &trampolines,
            notes: &notes,
            init_va: BASE32 + u64::from(INIT),
            init_absolute_words: &[13, 38],
            opaque_window: None,
            section_va: BASE32 + u64::from(ADDED),
        };
        assert_eq!(
            plan(&rewrite),
            Ok(Plan::Rebuilt(vec![
                // Kept: the two entries outside the window.
                high_low(0x1100),
                high_low(0x2008),
                // Added: the two words of the init code and the three of the trampoline.
                high_low(INIT + 13),
                high_low(INIT + 38),
                high_low(TRAMPOLINE + 3),
                high_low(TRAMPOLINE + 10),
                high_low(TRAMPOLINE + 20),
                // Moved: the entry of the window, to the copy behind the 46 bytes.
                high_low(TRAMPOLINE + 46 + 1),
            ]))
        );

        // An image without a table of its own (but with a place to point at one from)
        // gets one for the added code.
        let mut bare = image(false, &[]);
        let bare_ctx = PeContext::parse(&bare).unwrap();
        put_u32(&mut bare, directory_offset(false), 0);
        assert_eq!(
            plan_for(&bare, &bare_ctx, &trampolines, &notes),
            Ok(Plan::Rebuilt(vec![
                high_low(TRAMPOLINE + 3),
                high_low(TRAMPOLINE + 10),
                high_low(TRAMPOLINE + 20),
            ]))
        );
    }

    #[test]
    fn a_64_bit_image_keeps_its_table_unless_a_window_holds_an_entry() {
        let data = image(true, &reloc_block(0x1000, &[(10, 0x013), (10, 0x100)]));
        let ctx = PeContext::parse(&data).unwrap();

        // push rbp ; mov rbp, rsp ; nop, and the entries are elsewhere: nothing changes.
        let plain = block_in_text(BASE64, 0x1040, &[0x55, 0x48, 0x89, 0xE5, 0x90]);
        let (tramp, _) = trampoline(&plain, BASE64, 37, 64);
        let trampolines = [(&plain, tramp)];
        let notes = [TrampolineNotes::default()];
        assert_eq!(
            plan_for(&data, &ctx, &trampolines, &notes),
            Ok(Plan::Unchanged)
        );

        // push rbp ; movabs rax, 0x140003000, with the entry on the address: a new table,
        // in which that entry is in the copy.
        let window = [
            0x55, 0x48, 0xB8, 0x00, 0x30, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,
        ];
        let block = block_at(BASE64, &window);
        let (tramp, _) = trampoline(&block, BASE64, 37, 64);
        let trampolines = [(&block, tramp)];
        assert_eq!(
            plan_for(&data, &ctx, &trampolines, &notes),
            Ok(Plan::Rebuilt(vec![
                dir64(0x1100),
                dir64(TRAMPOLINE + 37 + 3)
            ]))
        );
    }

    #[test]
    fn an_image_the_loader_never_moves_is_left_alone() {
        let block = block_at(BASE32, &LOAD);
        let (tramp, copy) = trampoline(&block, BASE32, 46, 32);
        let trampolines = [(&block, tramp)];
        let notes = [notes32(copy)];

        // IMAGE_FILE_RELOCS_STRIPPED and no entries: even the absolute words of the added
        // code need nothing.
        let mut fixed = image(false, &[]);
        put_u16(&mut fixed, 0x56, 0x0003);
        let ctx = PeContext::parse(&fixed).unwrap();
        assert_eq!(
            plan_for(&fixed, &ctx, &trampolines, &notes),
            Ok(Plan::Unchanged)
        );
        // Without the flag, an image without entries says that it can be put anywhere as
        // it is. The added code cannot, and gets its entries.
        put_u16(&mut fixed, 0x56, 0x0002);
        assert!(matches!(
            plan_for(&fixed, &ctx, &trampolines, &notes),
            Ok(Plan::Rebuilt(fixups)) if fixups.len() == 3
        ));

        // The flag on an image that has entries all the same: its table is kept right, for
        // a loader that reads it.
        let mut both = image(false, &reloc_block(0x1000, &[(3, 0x011), (3, 0x100)]));
        put_u16(&mut both, 0x56, 0x0003);
        let ctx = PeContext::parse(&both).unwrap();
        assert!(matches!(
            plan_for(&both, &ctx, &trampolines, &notes),
            Ok(Plan::Rebuilt(fixups)) if fixups.len() == 5 && fixups[0] == high_low(0x1100)
        ));
    }

    #[test]
    fn an_entry_in_the_window_of_persistent_mode_is_refused() {
        let data = image(true, &reloc_block(0x1000, &[(10, 0x013), (10, 0x100)]));
        let ctx = PeContext::parse(&data).unwrap();
        let with_window = |opaque_window| {
            plan(&Rewrite {
                ctx: &ctx,
                data: &data,
                trampolines: &[],
                notes: &[],
                init_va: BASE64 + u64::from(INIT),
                init_absolute_words: &[],
                opaque_window,
                section_va: BASE64 + u64::from(ADDED),
            })
        };
        let refused = with_window(Some((BASE64 + 0x1010, 11))).unwrap_err();
        assert_eq!(refused.others, 0);
        assert!(
            matches!(refused.first, Refusal::NotMoved { va, why }
                if va == BASE64 + 0x1013 && why.contains("persistent mode")),
            "{refused:?}"
        );
        // The last byte of the entry is enough, and so is its first.
        assert!(with_window(Some((BASE64 + 0x101A, 5))).is_err());
        assert!(with_window(Some((BASE64 + 0x100E, 6))).is_err());
        // A window next to the entry, on either side, is none of its business.
        assert_eq!(with_window(Some((BASE64 + 0x101B, 5))), Ok(Plan::Unchanged));
        assert_eq!(with_window(Some((BASE64 + 0x100E, 5))), Ok(Plan::Unchanged));
        assert_eq!(with_window(None), Ok(Plan::Unchanged));
    }

    #[test]
    fn every_refusal_is_counted_and_the_first_is_told() {
        // Two windows, each with an entry that is not on an address: on the opcode of the
        // first, and one byte into the address of the second (so that it ends behind it).
        let table = reloc_block(0x1000, &[(3, 0x010), (3, 0x042)]);
        let data = image(false, &table);
        let ctx = PeContext::parse(&data).unwrap();
        let first = block_at(BASE32, &[0xA1, 0x00, 0x30, 0x40, 0x00, 0x90, 0x90]);
        let second = block_in_text(BASE32, 0x1040, &LOAD);
        let (first_tramp, first_copy) = trampoline(&first, BASE32, 46, 32);
        let (mut second_tramp, second_copy) = trampoline(&second, BASE32, 46, 32);
        second_tramp.va += 0x100;
        let trampolines = [(&first, first_tramp), (&second, second_tramp)];
        let notes = [notes32(first_copy), notes32(second_copy)];

        let refused = plan_for(&data, &ctx, &trampolines, &notes).unwrap_err();
        assert_eq!(
            refused,
            Refused {
                first: Refusal::NotMoved {
                    va: BASE32 + 0x1010,
                    why: "it is not on the address operand of one instruction",
                },
                others: 1,
            }
        );
        let told = refused.to_string();
        assert!(
            told.starts_with("the base relocation at 0x401010 lies in code that the rewrite moves")
                && told.ends_with("(1 more like it)"),
            "{told}"
        );

        // A table that cannot be read stops everything, with what is wrong with it.
        let unread = image(false, &reloc_block(0x1000, &[(4, 0x010), (0, 0x1234)]));
        let refused = plan_for(&unread, &ctx, &trampolines, &notes).unwrap_err();
        assert!(
            matches!(&refused.first, Refusal::Table(what) if what.contains("type 4")),
            "{refused:?}"
        );
        assert!(
            refused
                .to_string()
                .starts_with("its base relocation table cannot be rebuilt: "),
            "{refused}"
        );
    }

    #[test]
    fn a_window_that_will_not_be_patched_keeps_the_image_where_it_is() {
        // The patcher leaves a block alone whose window the file does not hold to the end.
        // Its entry must then stay where it is, which is not worked out: refused.
        let data = image(false, &reloc_block(0x1000, &[(3, 0x011), (0, 0)]));
        let ctx = PeContext::parse(&data).unwrap();
        let mut block = block_at(BASE32, &LOAD);
        let (tramp, copy) = trampoline(&block, BASE32, 46, 32);
        block.file_offset = data.len() as u64 - 4;
        let trampolines = [(&block, tramp)];
        let notes = [notes32(copy)];
        let refused = plan_for(&data, &ctx, &trampolines, &notes).unwrap_err();
        assert!(
            matches!(refused.first, Refusal::NotMoved { va, why }
                if va == BASE32 + 0x1011 && why == "the file does not store its block"),
            "{refused:?}"
        );

        // Without an entry in its window, such a block is no obstacle.
        let elsewhere = image(false, &reloc_block(0x1000, &[(3, 0x100), (0, 0)]));
        assert!(matches!(
            plan_for(&elsewhere, &ctx, &trampolines, &notes),
            Ok(Plan::Rebuilt(fixups)) if fixups.len() == 4
        ));

        // A window shorter than the jump that replaces it: the jump takes five bytes, so
        // an entry behind the window's own bytes is hit too. `push eax ; nop`, then an
        // address the block does not own.
        let short = block_at(BASE32, &[0x50, 0x90]);
        let (tramp, copy) = trampoline(&short, BASE32, 46, 32);
        let trampolines = [(&short, tramp)];
        let notes = [notes32(copy)];
        let behind = image(false, &reloc_block(0x1000, &[(3, 0x013), (0, 0)]));
        let refused = plan_for(&behind, &ctx, &trampolines, &notes).unwrap_err();
        assert!(
            matches!(refused.first, Refusal::NotMoved { va, .. } if va == BASE32 + 0x1013),
            "{refused:?}"
        );
        let clear = image(false, &reloc_block(0x1000, &[(3, 0x015), (0, 0)]));
        assert!(plan_for(&clear, &ctx, &trampolines, &notes).is_ok());
    }

    #[test]
    fn what_does_not_add_up_is_refused() {
        let data = image(false, &reloc_block(0x1000, &[(3, 0x011), (0, 0)]));
        let ctx = PeContext::parse(&data).unwrap();
        let block = block_at(BASE32, &LOAD);
        let (tramp, copy) = trampoline(&block, BASE32, 46, 32);
        let trampolines = [(&block, tramp)];
        let inconsistent = |result: Result<Plan, Refused>| match result {
            Err(Refused {
                first: Refusal::Inconsistent(what),
                ..
            }) => what,
            other => panic!("expected an inconsistency, got {other:?}"),
        };

        // A trampoline without its notes.
        assert_eq!(
            inconsistent(plan_for(&data, &ctx, &trampolines, &[])),
            "not every trampoline has its notes"
        );
        // Two absolute words of the added code that overlap.
        let overlapping = [TrampolineNotes {
            absolute_words: vec![3, 5],
            displaced: Some(copy),
        }];
        assert_eq!(
            inconsistent(plan_for(&data, &ctx, &trampolines, &overlapping)),
            "two entries of the new table change the same bytes"
        );
        // A block that does not come with the bytes it says it has.
        let mut short = block_at(BASE32, &LOAD);
        short.displaced_bytes.pop();
        let (tramp, copy) = trampoline(&block, BASE32, 46, 32);
        assert_eq!(
            inconsistent(plan_for(&data, &ctx, &[(&short, tramp)], &[notes32(copy)])),
            "a block does not come with all of its bytes"
        );
        // Two blocks that both claim the entry.
        let (first, copy) = trampoline(&block, BASE32, 46, 32);
        let (mut second, _) = trampoline(&block, BASE32, 46, 32);
        second.va += 0x100;
        assert_eq!(
            inconsistent(plan_for(
                &data,
                &ctx,
                &[(&block, first), (&block, second)],
                &[notes32(copy), notes32(copy)]
            )),
            "two patched windows share a relocation"
        );
        // An added section that is not behind the image base, and added code that is not.
        let (tramp, copy) = trampoline(&block, BASE32, 46, 32);
        let trampolines = [(&block, tramp)];
        let notes = [notes32(copy)];
        let mut rewrite = Rewrite {
            ctx: &ctx,
            data: &data,
            trampolines: &trampolines,
            notes: &notes,
            init_va: BASE32 - 0x100,
            init_absolute_words: &[13],
            opaque_window: None,
            section_va: BASE32 + u64::from(ADDED),
        };
        assert_eq!(
            inconsistent(plan(&rewrite)),
            "an absolute word of the added code is not inside the image"
        );
        rewrite.section_va = BASE32 - 0x1000;
        assert_eq!(
            inconsistent(plan(&rewrite)),
            "the added section is not inside the address range of the image"
        );
    }

    #[test]
    fn an_image_with_no_directory_to_point_from_gets_no_new_table() {
        let mut data = image(false, &reloc_block(0x1000, &[(3, 0x100), (0, 0)]));
        let ctx = PeContext::parse(&data).unwrap();
        // Fewer than six data directories.
        put_u32(&mut data, directory_offset(false) - 5 * 8 - 4, 5);
        let block = block_at(BASE32, &LOAD);
        let (tramp, copy) = trampoline(&block, BASE32, 46, 32);
        let trampolines = [(&block, tramp)];
        let refused = plan_for(&data, &ctx, &trampolines, &[notes32(copy)]).unwrap_err();
        assert!(
            matches!(&refused.first, Refusal::Table(what) if what.contains("no base relocation directory")),
            "{refused:?}"
        );
        // If nothing has to be said, nothing is missing.
        assert_eq!(
            plan_for(&data, &ctx, &trampolines, &[TrampolineNotes::default()]),
            Ok(Plan::Unchanged)
        );
    }
}
