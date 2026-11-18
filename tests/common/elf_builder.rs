//! Build unusual ELF layouts from ordinary ones, to exercise code paths that compilers
//! rarely produce (no `PT_NOTE`, no spare program header entries, ...).

const PT_NOTE: u32 = 4;
const PT_GNU_PROPERTY: u32 = 0x6474_e553;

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
/// spare entry and no free space remain, so the table has to move to grow.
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
