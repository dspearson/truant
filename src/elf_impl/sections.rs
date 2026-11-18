//! Section headers for what a rewrite adds to an ELF file.
//!
//! A program runs from its segments, and the new segment needs no section to work. But the
//! tools of GNU binutils (`strip`, `objcopy`) copy a file section by section: what no
//! section describes is not copied. A rewritten file that was stripped afterwards had lost
//! the contents of its new segment. The tool reported success, and the program died at its
//! first instruction.
//!
//! So the new segment gets a section header (`.truant`). When the dynamic section was
//! moved into the segment, the header of `.dynamic` is pointed at the copy the loader
//! uses, for the same reason: `strip` writes `PT_DYNAMIC` from that header. The dynamic
//! string table that was copied into the segment to take another name is described the
//! same way: tools that print the names of the dynamic section read them through the
//! header of `.dynstr`.
//!
//! The section header table and the table of section names both have to grow, and neither
//! has room where it is. New copies of both are appended to the file and the ELF header is
//! pointed at them; the old ones stay behind as bytes nothing refers to.

/// Name of the section that covers the new segment.
pub const SECTION_NAME: &str = ".truant";
/// Name of the part of the new segment behind a section that was moved into it. The part
/// behind a second such section is `.truant.2`.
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

/// A section of the input that the loader now finds in the new segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Moved {
    /// The dynamic section.
    Dynamic(Span),
    /// The dynamic string table, which was at the address `old_va`.
    Strings { old_va: u64, now: Span },
}

impl Moved {
    fn span(&self) -> Span {
        match *self {
            Moved::Dynamic(span) | Moved::Strings { now: span, .. } => span,
        }
    }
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
/// the ELF64 file `data`, and point the headers of the sections in `moved` at where those
/// sections are now, inside the segment.
///
/// Returns the number of section headers added. A file without a usable section header
/// table (none at all, damaged, or with more sections than the ELF header can count) is
/// left as it is and 0 is returned: such a file runs as before, there is just nothing in it
/// for a tool to go by.
pub fn describe_new_segment(data: &mut Vec<u8>, segment: Span, moved: &[Moved]) -> usize {
    let Some(new_tables) = build_tables(data, segment, moved) else {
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
fn build_tables(data: &[u8], segment: Span, moved: &[Moved]) -> Option<NewTables> {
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

    // The moved sections that lie in the new segment, where the file has them, in the
    // order of their addresses; each has a header of its own, and the rest of the segment
    // on both sides of it is described without overlap. One that is somewhere else, or
    // that overlaps the one before it, is left alone.
    let segment_end = segment.va.checked_add(segment.size)?;
    let mut inside: Vec<Moved> = moved
        .iter()
        .copied()
        .filter(|m| {
            let s = m.span();
            s.size > 0
                && s.va >= segment.va
                && s.va
                    .checked_add(s.size)
                    .is_some_and(|end| end <= segment_end)
                && s.file_offset.checked_sub(segment.file_offset) == Some(s.va - segment.va)
        })
        .collect();
    inside.sort_by_key(|m| m.span().va);
    let mut covered = segment.va;
    inside.retain(|m| {
        let s = m.span();
        let apart = s.va >= covered;
        if apart {
            covered = s.va + s.size;
        }
        apart
    });

    let mut new_headers: Vec<[u8; SHDR_SIZE]> = Vec::new();
    let part_names = [SECTION_NAME, SECTION_NAME_TAIL, ".truant.2"];
    let mut part = |from: u64, to: u64, new_headers: &mut Vec<[u8; SHDR_SIZE]>| -> Option<()> {
        if to > from {
            let name = part_names.get(new_headers.len())?;
            let span = Span {
                va: from,
                file_offset: segment.file_offset + (from - segment.va),
                size: to - from,
            };
            let align = if new_headers.is_empty() { 16 } else { 1 };
            new_headers.push(progbits(add_name(name)?, span, align));
        }
        Some(())
    };
    let mut at = segment.va;
    for m in &inside {
        let now = m.span();
        let its_header = headers
            .as_chunks_mut::<SHDR_SIZE>()
            .0
            .iter_mut()
            .find(|entry| match *m {
                Moved::Dynamic(_) => read_u32(&entry[..], SH_TYPE) == Some(SHT_DYNAMIC),
                Moved::Strings { old_va, .. } => {
                    read_u32(&entry[..], SH_TYPE) == Some(SHT_STRTAB)
                        && read_u64(&entry[..], SH_ADDR) == Some(old_va)
                        && read_u64(&entry[..], SH_FLAGS).is_some_and(|f| f & SHF_ALLOC != 0)
                }
            });
        // A section the file has no header for stays part of what is around it: its
        // bytes are described either way.
        let Some(entry) = its_header else {
            continue;
        };
        write_u64(entry, SH_ADDR, now.va);
        write_u64(entry, SH_OFFSET, now.file_offset);
        write_u64(entry, SH_SIZE, now.size);
        part(at, now.va, &mut new_headers)?;
        at = now.va + now.size;
    }
    part(at, segment_end, &mut new_headers)?;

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
    /// in front of the header of the name table: (name, type, address, offset, size). A
    /// section with an address is one that is loaded.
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
            write_u64(&mut entry, SH_FLAGS, if va != 0 { SHF_ALLOC } else { 0 });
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
        assert_eq!(describe_new_segment(&mut data, SEGMENT, &[]), 1);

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
        assert_eq!(
            describe_new_segment(&mut data, SEGMENT, &[Moved::Dynamic(dynamic)]),
            2
        );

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
        assert_eq!(
            describe_new_segment(&mut data, SEGMENT, &[Moved::Dynamic(dynamic)]),
            1
        );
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
        assert_eq!(
            describe_new_segment(&mut data, SEGMENT, &[Moved::Dynamic(elsewhere)]),
            1
        );
        let after = sections_of(&data);
        assert_eq!((after[1].3, after[1].4, after[1].5), (0x3000, 0x180, 0x60));
        assert_eq!((after[3].3, after[3].5), (0x6000, 0x300));
    }

    /// (name, address, offset, size) of the sections named here, in the order of the table.
    fn where_are(data: &[u8], names: &[&str]) -> Vec<(String, u64, u64, u64)> {
        sections_of(data)
            .into_iter()
            .filter(|s| names.contains(&s.0.as_str()))
            .map(|s| (s.0, s.3, s.4, s.5))
            .collect()
    }

    /// The dynamic string table that took the name of a library, and the dynamic section
    /// behind it: each is described where it is now, and what is left of the segment in
    /// front of them and behind them.
    #[test]
    fn a_string_table_and_a_dynamic_section_that_moved_are_both_described() {
        let file = file_with_sections(&[
            (".dynstr", SHT_STRTAB, 0x300, 0x100, 0x40),
            (".dynamic", SHT_DYNAMIC, 0x3000, 0x180, 0x60),
            // The names of the symbol table: a string table too, and not a loaded one.
            (".strtab", SHT_STRTAB, 0, 0x1c0, 0x20),
        ]);
        let strings = Moved::Strings {
            old_va: 0x300,
            now: Span {
                va: 0x6028,
                file_offset: 0x4028,
                size: 0x58,
            },
        };
        let dynamic = |va: u64| {
            Moved::Dynamic(Span {
                va,
                file_offset: va - 0x2000,
                size: 0x70,
            })
        };
        let named = [
            ".dynstr",
            ".dynamic",
            ".strtab",
            SECTION_NAME,
            SECTION_NAME_TAIL,
            ".truant.2",
        ];
        let at = |name: &str, va: u64, size: u64| (name.to_string(), va, va - 0x2000, size);

        // One behind the other, as the patcher lays them out; and in either order of telling.
        for moved in [[strings, dynamic(0x6080)], [dynamic(0x6080), strings]] {
            let mut data = file.clone();
            assert_eq!(describe_new_segment(&mut data, SEGMENT, &moved), 2);
            assert_eq!(
                where_are(&data, &named),
                [
                    at(".dynstr", 0x6028, 0x58),
                    at(".dynamic", 0x6080, 0x70),
                    (".strtab".to_string(), 0, 0x1c0, 0x20),
                    at(SECTION_NAME, 0x6000, 0x28),
                    at(SECTION_NAME_TAIL, 0x60f0, 0x210),
                ]
            );
        }

        // With something of the segment between them.
        let mut data = file.clone();
        assert_eq!(
            describe_new_segment(&mut data, SEGMENT, &[strings, dynamic(0x6100)]),
            3
        );
        assert_eq!(
            where_are(&data, &named),
            [
                at(".dynstr", 0x6028, 0x58),
                at(".dynamic", 0x6100, 0x70),
                (".strtab".to_string(), 0, 0x1c0, 0x20),
                at(SECTION_NAME, 0x6000, 0x28),
                at(SECTION_NAME_TAIL, 0x6080, 0x80),
                at(".truant.2", 0x6170, 0x190),
            ]
        );
    }

    /// A moved section that the file has no header for is covered by the section around
    /// it: no stretch of the segment is left without a section.
    #[test]
    fn a_moved_section_without_a_header_of_its_own_stays_described() {
        let mut data = file_with_sections(&[
            (".text", SHT_PROGBITS, 0x1000, 0x100, 0x40),
            // A loaded string table, but not the one that moved.
            (".other", SHT_STRTAB, 0x400, 0x140, 0x40),
        ]);
        let strings = Moved::Strings {
            old_va: 0x300,
            now: Span {
                va: 0x6028,
                file_offset: 0x4028,
                size: 0x58,
            },
        };
        let dynamic = Moved::Dynamic(Span {
            va: 0x6080,
            file_offset: 0x4080,
            size: 0x70,
        });
        assert_eq!(
            describe_new_segment(&mut data, SEGMENT, &[strings, dynamic]),
            1
        );
        assert_eq!(
            where_are(&data, &[".other", SECTION_NAME]),
            [
                (".other".to_string(), 0x400, 0x140, 0x40),
                (SECTION_NAME.to_string(), 0x6000, 0x4000, 0x300),
            ]
        );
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
            assert_eq!(describe_new_segment(&mut data, SEGMENT, &[]), 0, "{what}");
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
        assert_eq!(describe_new_segment(&mut data, SEGMENT, &[]), 0);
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
        assert_eq!(describe_new_segment(&mut data, SEGMENT, &[]), 1);
        let after = sections_of(&data);
        assert_eq!(after[2].0, ".shstrtab");
        assert_eq!(after[3].0, SECTION_NAME);
    }
}
