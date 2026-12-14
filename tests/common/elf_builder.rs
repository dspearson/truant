//! Build unusual ELF layouts from ordinary ones, to exercise code paths that compilers
//! rarely produce (no `PT_NOTE`, no spare program header entries, ...).

const PT_NOTE: u32 = 4;
const PT_GNU_PROPERTY: u32 = 0x6474_e553;

/// Asks the linker for a segment that holds the code alone, behind a read-only segment
/// with the headers: two segments that one program header entry can describe, which is
/// where a file without an entry to spare gets the entry of its new segment from. GNU ld
/// writes them for x86-64 unasked.
pub const CODE_APART: &str = "-Wl,-z,separate-code";

/// Asks the linker for the code in the segment of the headers, as GNU ld wrote it until
/// it began to keep the code apart, and still writes it for AArch64. Such a file has a
/// segment of code and one of data, and no two that can share an entry: the entry of the
/// new segment has to come from elsewhere.
pub const CODE_WITH_THE_HEADERS: &str = "-Wl,-z,noseparate-code";

/// Whether the first two loadable segments of an ELF64 file are its headers, which are
/// only read, and the code behind them, at one distance from their file offsets: what a
/// linker writes that keeps the code apart ([`CODE_APART`]).
pub fn headers_and_code_are_two_segments(data: &[u8]) -> bool {
    let phoff = phoff(data) as usize;
    let entsize = u16::from_le_bytes(data[0x36..0x38].try_into().unwrap()) as usize;
    let word = |entry: &[u8], at: usize| u64::from_le_bytes(entry[at..at + 8].try_into().unwrap());
    // (flags, the distance between address and file offset)
    let loads: Vec<(u32, u64)> = data[phoff..phoff + usize::from(phnum(data)) * entsize]
        .chunks_exact(entsize)
        .filter(|entry| entry[..4] == 1u32.to_le_bytes())
        .map(|entry| {
            let flags = u32::from_le_bytes(entry[4..8].try_into().unwrap());
            (flags, word(entry, 16).wrapping_sub(word(entry, 8)))
        })
        .collect();
    const R: u32 = 4;
    const X: u32 = 1;
    matches!(&loads[..], [(R, headers), (code, at), ..] if *code == R | X && headers == at)
}

/// What to do with a program header entry.
pub enum PhdrEdit {
    Keep,
    /// Change the entry's type.
    SetType(u32),
    /// Remove the entry; later ones move up and the table shrinks.
    Delete,
}

/// Apply `edit` to every program header entry of an ELF64 little-endian file, chosen by
/// the entry's current type. Removed entries leave zeroed space after the shortened table.
pub fn edit_phdrs(data: &[u8], edit: impl Fn(u32) -> PhdrEdit) -> Vec<u8> {
    let mut out = data.to_vec();
    let phoff = u64::from_le_bytes(data[0x20..0x28].try_into().unwrap()) as usize;
    let entsize = u16::from_le_bytes(data[0x36..0x38].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(data[0x38..0x3a].try_into().unwrap()) as usize;

    let mut kept: Vec<Vec<u8>> = Vec::new();
    for i in 0..count {
        let start = phoff + i * entsize;
        let mut entry = data[start..start + entsize].to_vec();
        let ty = u32::from_le_bytes(entry[0..4].try_into().unwrap());
        match edit(ty) {
            PhdrEdit::Keep => kept.push(entry),
            PhdrEdit::SetType(t) => {
                entry[0..4].copy_from_slice(&t.to_le_bytes());
                kept.push(entry);
            }
            PhdrEdit::Delete => {}
        }
    }

    out[phoff..phoff + count * entsize].fill(0);
    for (i, entry) in kept.iter().enumerate() {
        out[phoff + i * entsize..phoff + (i + 1) * entsize].copy_from_slice(entry);
    }
    out[0x38..0x3a].copy_from_slice(&(kept.len() as u16).to_le_bytes());
    out
}

/// Turn `PT_NOTE` and `PT_GNU_PROPERTY` entries into `PT_NULL` (spare entries remain).
pub fn notes_to_null(data: &[u8]) -> Vec<u8> {
    edit_phdrs(data, |ty| match ty {
        PT_NOTE | PT_GNU_PROPERTY => PhdrEdit::SetType(0),
        _ => PhdrEdit::Keep,
    })
}

/// Remove `PT_NOTE` and `PT_GNU_PROPERTY` entries (the freed bytes become unused space).
pub fn notes_deleted(data: &[u8]) -> Vec<u8> {
    edit_phdrs(data, |ty| match ty {
        PT_NOTE | PT_GNU_PROPERTY => PhdrEdit::Delete,
        _ => PhdrEdit::Keep,
    })
}

/// Turn `PT_NOTE` and `PT_GNU_PROPERTY` into an unknown type that loaders ignore. No
/// spare entry and no free space remain: two segments have to share an entry, and where
/// no two can, the table has to move to grow.
pub fn notes_to_unknown(data: &[u8]) -> Vec<u8> {
    edit_phdrs(data, |ty| match ty {
        PT_NOTE | PT_GNU_PROPERTY => PhdrEdit::SetType(0x6fff_0001),
        _ => PhdrEdit::Keep,
    })
}

/// `e_phoff` of an ELF64 file.
pub fn phoff(data: &[u8]) -> u64 {
    u64::from_le_bytes(data[0x20..0x28].try_into().unwrap())
}

/// `e_phnum` of an ELF64 file.
pub fn phnum(data: &[u8]) -> u16 {
    u16::from_le_bytes(data[0x38..0x3a].try_into().unwrap())
}

/// Put the `PT_NOTE` entries in front of the first `PT_LOAD` entry, where Go's linker has
/// its note (most linkers write them behind the loadable segments). The other entries
/// keep their order, and loaders do not mind where a note entry stands.
pub fn notes_first(data: &[u8]) -> Vec<u8> {
    const PT_LOAD: u32 = 1;
    let mut out = data.to_vec();
    let phoff = phoff(data) as usize;
    let entsize = u16::from_le_bytes(data[0x36..0x38].try_into().unwrap()) as usize;
    let table = &data[phoff..phoff + usize::from(phnum(data)) * entsize];
    let ty = |entry: &[u8]| u32::from_le_bytes(entry[..4].try_into().unwrap());
    let (notes, others): (Vec<&[u8]>, Vec<&[u8]>) =
        table.chunks_exact(entsize).partition(|e| ty(e) == PT_NOTE);
    let first_load = others
        .iter()
        .position(|e| ty(e) == PT_LOAD)
        .unwrap_or(others.len());
    let order = others[..first_load]
        .iter()
        .chain(&notes)
        .chain(&others[first_load..]);
    for (i, entry) in order.enumerate() {
        out[phoff + i * entsize..phoff + (i + 1) * entsize].copy_from_slice(entry);
    }
    out
}

/// Leave a file spare entries in front of its loadable segments and nowhere else: the
/// `PT_NOTE` entries are put in front of the first `PT_LOAD` entry ([`notes_first`]) and
/// become `PT_NULL` entries, and `PT_GNU_PROPERTY`, which stands behind the segments,
/// gets an unknown type that loaders ignore.
pub fn spare_entries_first(data: &[u8]) -> Vec<u8> {
    edit_phdrs(&notes_first(data), |ty| match ty {
        PT_NOTE => PhdrEdit::SetType(0),
        PT_GNU_PROPERTY => PhdrEdit::SetType(0x6fff_0001),
        _ => PhdrEdit::Keep,
    })
}

/// The type and the address of every program header entry of an ELF64 file, in the order
/// of the table.
pub fn phdr_types_and_addresses(data: &[u8]) -> Vec<(u32, u64)> {
    let phoff = phoff(data) as usize;
    let entsize = u16::from_le_bytes(data[0x36..0x38].try_into().unwrap()) as usize;
    data[phoff..phoff + usize::from(phnum(data)) * entsize]
        .chunks_exact(entsize)
        .map(|entry| {
            (
                u32::from_le_bytes(entry[..4].try_into().unwrap()),
                u64::from_le_bytes(entry[16..24].try_into().unwrap()),
            )
        })
        .collect()
}

/// The addresses of the loadable segments of an ELF64 file, in the order of the table.
pub fn load_addresses(data: &[u8]) -> Vec<u64> {
    phdr_types_and_addresses(data)
        .into_iter()
        .filter(|&(ty, _)| ty == 1)
        .map(|(_, address)| address)
        .collect()
}

/// Whether the `PT_NOTE` entry at `entry` of the table describes a GNU build ID.
fn describes_build_id(data: &[u8], entry: &[u8]) -> bool {
    let offset = u64::from_le_bytes(entry[8..16].try_into().unwrap()) as usize;
    let size = u64::from_le_bytes(entry[32..40].try_into().unwrap()) as usize;
    // A note begins with the length of its name, the length of its contents and its type.
    data[offset..offset + size].windows(16).step_by(4).any(|w| {
        w[..4] == 4u32.to_le_bytes() && w[8..12] == 3u32.to_le_bytes() && &w[12..] == b"GNU\0"
    })
}

/// Make the `PT_NOTE` entry of the build ID the first of the note entries, where older
/// linkers have it (and where the rewrite, which once took the first note entry for its
/// new segment, found it). Returns the file and the number of its note entries.
pub fn build_id_entry_first(data: &[u8]) -> (Vec<u8>, usize) {
    let mut out = data.to_vec();
    let phoff = phoff(data) as usize;
    let entsize = u16::from_le_bytes(data[0x36..0x38].try_into().unwrap()) as usize;
    let entry = |i: usize| &data[phoff + i * entsize..phoff + (i + 1) * entsize];
    let notes: Vec<usize> = (0..usize::from(phnum(data)))
        .filter(|&i| u32::from_le_bytes(entry(i)[..4].try_into().unwrap()) == PT_NOTE)
        .collect();
    if let Some(&with_id) = notes.iter().find(|&&i| describes_build_id(data, entry(i)))
        && with_id != notes[0]
    {
        let first = notes[0];
        out[phoff + first * entsize..phoff + (first + 1) * entsize].copy_from_slice(entry(with_id));
        out[phoff + with_id * entsize..phoff + (with_id + 1) * entsize]
            .copy_from_slice(entry(first));
    }
    (out, notes.len())
}

/// Leave a file the one note entry that most shared libraries have, the one of the build
/// ID: every other `PT_NOTE` entry, `PT_GNU_PROPERTY` and `PT_NULL` get an unknown type
/// that loaders ignore. No entry of the table is spare then, and the only note entry is
/// one that a program misses.
pub fn only_the_build_id_note(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    let phoff = phoff(data) as usize;
    let entsize = u16::from_le_bytes(data[0x36..0x38].try_into().unwrap()) as usize;
    for i in 0..usize::from(phnum(data)) {
        let entry = &data[phoff + i * entsize..phoff + (i + 1) * entsize];
        let ty = u32::from_le_bytes(entry[..4].try_into().unwrap());
        let spare = ty == PT_GNU_PROPERTY || ty == 0;
        if spare || (ty == PT_NOTE && !describes_build_id(data, entry)) {
            out[phoff + i * entsize..phoff + i * entsize + 4]
                .copy_from_slice(&0x6fff_0001u32.to_le_bytes());
        }
    }
    out
}
