//! Section headers for what a rewrite adds to an ELF file.
//!
//! A program runs from its segments, and the new segment needs no section to work. But the
//! tools of GNU binutils (`strip`, `objcopy`) copy a file section by section: what no
//! section describes is not copied. A rewritten file that was stripped afterwards had lost
//! the contents of its new segment. The tool reported success, and the program died at its
//! first instruction.
//!
//! So the new segment gets a section header (`.truant`). When the dynamic section of a
//! shared library was moved into the segment, the header of `.dynamic` is pointed at the
//! copy the loader uses, for the same reason: `strip` writes `PT_DYNAMIC` from that header.
//!
//! The section header table and the table of section names both have to grow, and neither
//! has room where it is. New copies of both are appended to the file and the ELF header is
//! pointed at them; the old ones stay behind as bytes nothing refers to.

/// Name of the section that covers the new segment.
pub const SECTION_NAME: &str = ".truant";
/// Name of the part of the new segment behind a dynamic section that was moved into it.
pub const SECTION_NAME_TAIL: &str = ".truant.1";

const SHDR_SIZE: usize = 64;
const SHT_PROGBITS: u32 = 1;
const SHT_STRTAB: u32 = 3;
const SHT_DYNAMIC: u32 = 6;
const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
/// From this index on a section number does not fit the fields of the ELF header.
const SHN_LORESERVE: usize = 0xff00;

// Fields of the ELF64 header.
const E_SHOFF: usize = 0x28;
const E_SHENTSIZE: usize = 0x3A;
const E_SHNUM: usize = 0x3C;
const E_SHSTRNDX: usize = 0x3E;

// Fields of a section header.
const SH_NAME: usize = 0;
const SH_TYPE: usize = 4;
const SH_FLAGS: usize = 8;
const SH_ADDR: usize = 16;
const SH_OFFSET: usize = 24;
const SH_SIZE: usize = 32;
const SH_ADDRALIGN: usize = 48;

/// A stretch of the output file and the address it is loaded at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub va: u64,
    pub file_offset: u64,
    pub size: u64,
}

fn read_u16(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        data.get(at..at.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn read_u32(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        data.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn read_u64(data: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        data.get(at..at.checked_add(8)?)?.try_into().ok()?,
    ))
}

fn write_u64(entry: &mut [u8], at: usize, value: u64) {
    entry[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn pad_to_8(data: &mut Vec<u8>) {
    while !data.len().is_multiple_of(8) {
        data.push(0);
    }
}

/// A section header for a stretch of the new segment (code and data in one, as the segment
/// is).
fn progbits(name: u32, span: Span, align: u64) -> [u8; SHDR_SIZE] {
    let mut entry = [0u8; SHDR_SIZE];
    entry[SH_NAME..SH_NAME + 4].copy_from_slice(&name.to_le_bytes());
    entry[SH_TYPE..SH_TYPE + 4].copy_from_slice(&SHT_PROGBITS.to_le_bytes());
    write_u64(&mut entry, SH_FLAGS, SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR);
    write_u64(&mut entry, SH_ADDR, span.va);
    write_u64(&mut entry, SH_OFFSET, span.file_offset);
    write_u64(&mut entry, SH_SIZE, span.size);
    write_u64(&mut entry, SH_ADDRALIGN, align);
    entry
}

/// Describe the new segment (`segment`, already in `data`) in the section header table of
/// the ELF64 file `data`, and point the header of the dynamic section at `moved_dynamic`
/// when that section was moved into the segment.
///
/// Returns the number of section headers added. A file without a usable section header
/// table (none at all, damaged, or with more sections than the ELF header can count) is
/// left as it is and 0 is returned: such a file runs as before, there is just nothing in it
/// for a tool to go by.
pub fn describe_new_segment(
    data: &mut Vec<u8>,
    segment: Span,
    moved_dynamic: Option<Span>,
) -> usize {
    let Some(new_tables) = build_tables(data, segment, moved_dynamic) else {
        return 0;
    };
    let NewTables {
        names,
        mut headers,
        names_index,
        added,
    } = new_tables;

    pad_to_8(data);
    let names_offset = data.len() as u64;
    data.extend_from_slice(&names);
    pad_to_8(data);
    let table_offset = data.len() as u64;

    let names_entry = &mut headers[names_index * SHDR_SIZE..(names_index + 1) * SHDR_SIZE];
    write_u64(names_entry, SH_OFFSET, names_offset);
    write_u64(names_entry, SH_SIZE, names.len() as u64);
    let count = (headers.len() / SHDR_SIZE) as u16;
    data.extend_from_slice(&headers);

    data[E_SHOFF..E_SHOFF + 8].copy_from_slice(&table_offset.to_le_bytes());
    data[E_SHNUM..E_SHNUM + 2].copy_from_slice(&count.to_le_bytes());
    added
}

struct NewTables {
    /// The table of section names, with the new names at its end.
    names: Vec<u8>,
    /// The section header table, with the new headers at its end. The header of the name
    /// table still has its old offset and size.
    headers: Vec<u8>,
    /// Index of the header of the name table.
    names_index: usize,
    added: usize,
}

/// The grown tables, or `None` when the file has no table that can be grown.
fn build_tables(data: &[u8], segment: Span, moved_dynamic: Option<Span>) -> Option<NewTables> {
    let table_offset = usize::try_from(read_u64(data, E_SHOFF)?).ok()?;
    let entry_size = usize::from(read_u16(data, E_SHENTSIZE)?);
    let count = usize::from(read_u16(data, E_SHNUM)?);
    let names_index = usize::from(read_u16(data, E_SHSTRNDX)?);
    // No table; or a count or name index that is kept in section 0 because it does not fit
    // the header (`e_shnum` 0, `e_shstrndx` SHN_XINDEX).
    if table_offset == 0 || entry_size != SHDR_SIZE || count == 0 || names_index >= count {
        return None;
    }
    let table_end = table_offset.checked_add(count.checked_mul(SHDR_SIZE)?)?;
    let mut headers = data.get(table_offset..table_end)?.to_vec();

    let names_entry = names_index * SHDR_SIZE;
    if read_u32(&headers, names_entry + SH_TYPE)? != SHT_STRTAB {
        return None;
    }
    let names_offset = usize::try_from(read_u64(&headers, names_entry + SH_OFFSET)?).ok()?;
    let names_size = usize::try_from(read_u64(&headers, names_entry + SH_SIZE)?).ok()?;
    let mut names = data
        .get(names_offset..names_offset.checked_add(names_size)?)?
        .to_vec();
    // A name starts behind the terminator of the one before it.
    if names.last() != Some(&0) {
        names.push(0);
    }
    let mut add_name = |name: &str| -> Option<u32> {
        let at = u32::try_from(names.len()).ok()?;
        names.extend_from_slice(name.as_bytes());
        names.push(0);
        Some(at)
    };

    // The dynamic section the loader uses, if it lies in the new segment and leaves room
    // for the rest of the segment on both sides to be described.
    let segment_end = segment.va.checked_add(segment.size)?;
    let moved_dynamic = moved_dynamic.filter(|d| {
        d.size > 0
            && d.va >= segment.va
            && d.va
                .checked_add(d.size)
                .is_some_and(|end| end <= segment_end)
            && d.file_offset.checked_sub(segment.file_offset) == Some(d.va - segment.va)
    });

    let mut new_headers: Vec<[u8; SHDR_SIZE]> = Vec::new();
    match moved_dynamic {
        Some(dynamic) => {
            for entry in headers.as_chunks_mut::<SHDR_SIZE>().0 {
                if read_u32(entry, SH_TYPE) == Some(SHT_DYNAMIC) {
                    write_u64(entry, SH_ADDR, dynamic.va);
                    write_u64(entry, SH_OFFSET, dynamic.file_offset);
                    write_u64(entry, SH_SIZE, dynamic.size);
                }
            }
            let head = Span {
                size: dynamic.va - segment.va,
                ..segment
            };
            if head.size > 0 {
                new_headers.push(progbits(add_name(SECTION_NAME)?, head, 16));
            }
            let dynamic_end = dynamic.va + dynamic.size;
            let tail = Span {
                va: dynamic_end,
                file_offset: dynamic.file_offset.checked_add(dynamic.size)?,
                size: segment_end - dynamic_end,
            };
            if tail.size > 0 {
                new_headers.push(progbits(add_name(SECTION_NAME_TAIL)?, tail, 1));
            }
        }
        None => {
            if segment.size > 0 {
                new_headers.push(progbits(add_name(SECTION_NAME)?, segment, 16));
            }
        }
    }

    if new_headers.is_empty() || count + new_headers.len() >= SHN_LORESERVE {
        return None;
    }
    for entry in &new_headers {
        headers.extend_from_slice(entry);
    }
    Some(NewTables {
        names,
        headers,
        names_index,
        added: new_headers.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An ELF64 header followed by a name table and `sections` headers behind section 0 and
    /// in front of the header of the name table: (name, type, address, offset, size).
    fn file_with_sections(sections: &[(&str, u32, u64, u64, u64)]) -> Vec<u8> {
        let mut data = vec![0u8; 0x200];
        data[..4].copy_from_slice(b"\x7fELF");
        let mut names = vec![0u8];
        let mut headers = vec![0u8; SHDR_SIZE];
        for &(name, kind, va, offset, size) in sections {
            let mut entry = [0u8; SHDR_SIZE];
            entry[SH_NAME..SH_NAME + 4].copy_from_slice(&(names.len() as u32).to_le_bytes());
            names.extend_from_slice(name.as_bytes());
            names.push(0);
            entry[SH_TYPE..SH_TYPE + 4].copy_from_slice(&kind.to_le_bytes());
            write_u64(&mut entry, SH_ADDR, va);
            write_u64(&mut entry, SH_OFFSET, offset);
            write_u64(&mut entry, SH_SIZE, size);
            headers.extend_from_slice(&entry);
        }
        let mut entry = [0u8; SHDR_SIZE];
        entry[SH_NAME..SH_NAME + 4].copy_from_slice(&(names.len() as u32).to_le_bytes());
        names.extend_from_slice(b".shstrtab\0");
        entry[SH_TYPE..SH_TYPE + 4].copy_from_slice(&SHT_STRTAB.to_le_bytes());
        write_u64(&mut entry, SH_OFFSET, data.len() as u64);
        write_u64(&mut entry, SH_SIZE, names.len() as u64);
        headers.extend_from_slice(&entry);
        data.extend_from_slice(&names);
        let table_offset = data.len() as u64;
        let count = (headers.len() / SHDR_SIZE) as u16;
        data.extend_from_slice(&headers);
        data[E_SHOFF..E_SHOFF + 8].copy_from_slice(&table_offset.to_le_bytes());
        data[E_SHENTSIZE..E_SHENTSIZE + 2].copy_from_slice(&(SHDR_SIZE as u16).to_le_bytes());
        data[E_SHNUM..E_SHNUM + 2].copy_from_slice(&count.to_le_bytes());
        data[E_SHSTRNDX..E_SHSTRNDX + 2].copy_from_slice(&(count - 1).to_le_bytes());
        data
    }

    /// (name, type, flags, address, offset, size) of every section, read the way a tool
    /// reads them.
    fn sections_of(data: &[u8]) -> Vec<(String, u32, u64, u64, u64, u64)> {
        let table = read_u64(data, E_SHOFF).unwrap() as usize;
        let count = usize::from(read_u16(data, E_SHNUM).unwrap());
        let names_index = usize::from(read_u16(data, E_SHSTRNDX).unwrap());
        let field = |index: usize, at: usize| read_u64(data, table + index * SHDR_SIZE + at);
        let names_at = field(names_index, SH_OFFSET).unwrap() as usize;
        let names_size = field(names_index, SH_SIZE).unwrap() as usize;
        let names = &data[names_at..names_at + names_size];
        (0..count)
            .map(|i| {
                let at = table + i * SHDR_SIZE;
                let name_at = read_u32(data, at + SH_NAME).unwrap() as usize;
                let name_len = names[name_at..].iter().position(|&b| b == 0).unwrap();
                (
                    String::from_utf8_lossy(&names[name_at..name_at + name_len]).into_owned(),
                    read_u32(data, at + SH_TYPE).unwrap(),
                    field(i, SH_FLAGS).unwrap(),
                    field(i, SH_ADDR).unwrap(),
                    field(i, SH_OFFSET).unwrap(),
                    field(i, SH_SIZE).unwrap(),
                )
            })
            .collect()
    }

    const SEGMENT: Span = Span {
        va: 0x6000,
        file_offset: 0x4000,
        size: 0x300,
    };

    #[test]
    fn the_new_segment_gets_a_section_and_the_old_sections_stay_as_they_are() {
        let mut data = file_with_sections(&[
            (".text", SHT_PROGBITS, 0x1000, 0x100, 0x40),
            (".dynamic", SHT_DYNAMIC, 0x3000, 0x180, 0x60),
        ]);
        let before = sections_of(&data);
        assert_eq!(describe_new_segment(&mut data, SEGMENT, None), 1);

        let after = sections_of(&data);
        assert_eq!(after.len(), before.len() + 1);
        // Everything but the name table, which moved and grew, is as it was.
        assert_eq!(after[..3], before[..3]);
        assert_eq!(after[3].0, ".shstrtab");
        assert_eq!(
            after[4],
            (
                SECTION_NAME.to_string(),
                SHT_PROGBITS,
                SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR,
                0x6000,
                0x4000,
                0x300
            )
        );
    }

    #[test]
    fn a_dynamic_section_that_moved_into_the_segment_is_described_where_it_is_now() {
        let mut data = file_with_sections(&[
            (".text", SHT_PROGBITS, 0x1000, 0x100, 0x40),
            (".dynamic", SHT_DYNAMIC, 0x3000, 0x180, 0x60),
        ]);
        let dynamic = Span {
            va: 0x6240,
            file_offset: 0x4240,
            size: 0x70,
        };
        assert_eq!(describe_new_segment(&mut data, SEGMENT, Some(dynamic)), 2);

        let after = sections_of(&data);
        assert_eq!(after[2].0, ".dynamic");
        assert_eq!(after[2].3..after[2].3 + after[2].5, 0x6240..0x62b0);
        assert_eq!(after[2].4, 0x4240);
        // The rest of the segment, on both sides of it and without overlap.
        assert_eq!(after[4].0, SECTION_NAME);
        assert_eq!(
            (after[4].3, after[4].4, after[4].5),
            (0x6000, 0x4000, 0x240)
        );
        assert_eq!(after[5].0, SECTION_NAME_TAIL);
        assert_eq!((after[5].3, after[5].4, after[5].5), (0x62b0, 0x42b0, 0x50));
    }

    #[test]
    fn a_dynamic_section_at_the_end_of_the_segment_leaves_no_empty_section() {
        let mut data = file_with_sections(&[(".dynamic", SHT_DYNAMIC, 0x3000, 0x180, 0x60)]);
        let dynamic = Span {
            va: 0x6290,
            file_offset: 0x4290,
            size: 0x70,
        };
        assert_eq!(describe_new_segment(&mut data, SEGMENT, Some(dynamic)), 1);
        let after = sections_of(&data);
        assert_eq!(after.len(), 4);
        assert_eq!((after[3].3, after[3].5), (0x6000, 0x290));
    }

    #[test]
    fn a_dynamic_section_that_is_not_in_the_segment_is_left_alone() {
        let mut data = file_with_sections(&[(".dynamic", SHT_DYNAMIC, 0x3000, 0x180, 0x60)]);
        let elsewhere = Span {
            va: 0x9000,
            file_offset: 0x4240,
            size: 0x70,
        };
        assert_eq!(describe_new_segment(&mut data, SEGMENT, Some(elsewhere)), 1);
        let after = sections_of(&data);
        assert_eq!((after[1].3, after[1].4, after[1].5), (0x3000, 0x180, 0x60));
        assert_eq!((after[3].3, after[3].5), (0x6000, 0x300));
    }

    #[test]
    fn a_file_without_a_usable_table_is_left_as_it_is() {
        let good = file_with_sections(&[(".text", SHT_PROGBITS, 0x1000, 0x100, 0x40)]);
        type Damage = fn(&mut Vec<u8>);
        let damage: [(&str, Damage); 6] = [
            ("no table", |d| d[E_SHOFF..E_SHOFF + 8].fill(0)),
            ("no sections", |d| d[E_SHNUM..E_SHNUM + 2].fill(0)),
            ("table past the end of the file", |d| {
                d[E_SHOFF..E_SHOFF + 8].copy_from_slice(&u64::MAX.to_le_bytes())
            }),
            ("entries of another size", |d| d[E_SHENTSIZE] = 40),
            ("name table index out of range", |d| {
                d[E_SHSTRNDX..E_SHSTRNDX + 2].copy_from_slice(&0xffffu16.to_le_bytes())
            }),
            ("name table that is no string table", |d| {
                d[E_SHSTRNDX..E_SHSTRNDX + 2].copy_from_slice(&1u16.to_le_bytes())
            }),
        ];
        for (what, break_it) in damage {
            let mut data = good.clone();
            break_it(&mut data);
            let before = data.clone();
            assert_eq!(describe_new_segment(&mut data, SEGMENT, None), 0, "{what}");
            assert_eq!(data, before, "{what}: the file was changed");
        }

        // Names that run past the end of the file.
        let mut data = good.clone();
        let table = read_u64(&data, E_SHOFF).unwrap() as usize;
        let names_entry = table + 2 * SHDR_SIZE;
        write_u64(
            &mut data[names_entry..names_entry + SHDR_SIZE],
            SH_SIZE,
            u64::MAX,
        );
        let before = data.clone();
        assert_eq!(describe_new_segment(&mut data, SEGMENT, None), 0);
        assert_eq!(data, before);
    }

    #[test]
    fn a_name_table_without_its_last_terminator_does_not_run_names_together() {
        let mut data = file_with_sections(&[(".text", SHT_PROGBITS, 0x1000, 0x100, 0x40)]);
        // Cut the terminator of the last name off.
        let table = read_u64(&data, E_SHOFF).unwrap() as usize;
        let names_entry = table + 2 * SHDR_SIZE;
        let size = read_u64(&data, names_entry + SH_SIZE).unwrap();
        write_u64(
            &mut data[names_entry..names_entry + SHDR_SIZE],
            SH_SIZE,
            size - 1,
        );
        assert_eq!(describe_new_segment(&mut data, SEGMENT, None), 1);
        let after = sections_of(&data);
        assert_eq!(after[2].0, ".shstrtab");
        assert_eq!(after[3].0, SECTION_NAME);
    }
}
