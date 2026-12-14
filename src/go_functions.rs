//! The function table of a Go program.
//!
//! The Go linker writes a table of every function of a program into the file
//! (`runtime.pclntab`; the section `.gopclntab` of an ELF file). The runtime needs it for
//! stack traces and for its garbage collector, so a stripped program has it like any
//! other. A stripped Go program has no symbols and no unwind tables: without this table
//! nothing says where its functions are.
//!
//! The table begins with a header: a magic number that says which layout it has, two zero
//! bytes, the size of the smallest instruction, the size of a pointer, and then numbers of
//! that size. The functions follow further in, in the order of their addresses:
//!
//! * Go 1.18 and later: for each function its distance from the start of the Go text and
//!   the place of what else is known about it, four bytes each; behind the last function
//!   the distance of the end of the text. Where the Go text starts stood in the header up
//!   to Go 1.25 (as a number that the loader may have to put right in a file that is
//!   position independent) and is no longer stored: the runtime has it in its module data.
//! * Go 1.2 to 1.17: for each function its address and the place of what else is known
//!   about it, a pointer each; behind the last function the address of the end.
//!
//! Only 64-bit little-endian tables are read: those of the files that are rewritten.

/// The magic numbers of the layouts.
const GO_1_2: u32 = 0xffff_fffb;
const GO_1_16: u32 = 0xffff_fffa;
const GO_1_18: u32 = 0xffff_fff0;
const GO_1_20: u32 = 0xffff_fff1;

/// Where in the module data of the runtime (`runtime.moduledata`) the start of the text
/// stands, in a 64-bit program of Go 1.16 or later. The module data begins with a pointer
/// to the function table, which is how it is found.
pub(crate) const TEXT_IN_MODULE_DATA: u64 = 176;

/// Where the functions of a function table begin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Entries {
    /// Distances from the start of the Go text, the end of the text last. With them, the
    /// start of the text as the header has it, if it has it.
    Distances(Vec<u32>, Option<u64>),
    /// Addresses, the end of the text last.
    Addresses(Vec<u64>),
}

fn word(table: &[u8], at: usize) -> Option<u64> {
    let bytes = table.get(at..at.checked_add(8)?)?;
    Some(u64::from_le_bytes(bytes.try_into().ok()?))
}

/// The entries of the function table `table`. `None` if it is none that is read here.
pub(crate) fn entries(table: &[u8]) -> Option<Entries> {
    let magic = u32::from_le_bytes(table.get(..4)?.try_into().ok()?);
    let header = table.get(4..8)?;
    if header[..2] != [0, 0] || !matches!(header[2], 1 | 2 | 4) || header[3] != 8 {
        return None;
    }
    // No table has more functions than it has bytes.
    let functions = usize::try_from(word(table, 8)?)
        .ok()
        .filter(|&n| n <= table.len())?;
    match magic {
        GO_1_18 | GO_1_20 => {
            let text_start = word(table, 24)?;
            let at = usize::try_from(word(table, 64)?).ok()?;
            let len = functions.checked_add(1)?.checked_mul(8)?;
            let rows = table.get(at..at.checked_add(len)?)?;
            let distances = rows
                .as_chunks::<8>()
                .0
                .iter()
                .map(|row| u32::from_le_bytes([row[0], row[1], row[2], row[3]]))
                .collect();
            Some(Entries::Distances(
                distances,
                (text_start != 0).then_some(text_start),
            ))
        }
        GO_1_16 | GO_1_2 => {
            let at = if magic == GO_1_16 {
                usize::try_from(word(table, 56)?).ok()?
            } else {
                16
            };
            // A pair for each function, and the address of the end.
            let len = functions.checked_mul(16)?.checked_add(8)?;
            let rows = table.get(at..at.checked_add(len)?)?;
            let addresses = rows
                .chunks(16)
                .filter_map(|row| Some(u64::from_le_bytes(row.get(..8)?.try_into().ok()?)))
                .collect();
            Some(Entries::Addresses(addresses))
        }
        _ => None,
    }
}

/// The functions that `entries` name, as `[start, end)` ranges in ascending order, if they
/// are the functions of a text at `[text_va, text_end)`: `text_start` is where the Go text
/// begins, for a table that holds distances.
///
/// A table that is read with the wrong start, or that is not what it was taken for, does
/// not pass: the functions have to lie in the text in the order of their addresses, and
/// nearly all of them at a multiple of sixteen. The Go linker begins every function at
/// one (at a multiple of 32 for x86-64, of 16 for AArch64).
pub(crate) fn functions(
    entries: &Entries,
    text_start: u64,
    (text_va, text_end): (u64, u64),
) -> Option<Vec<(u64, u64)>> {
    let addresses: Vec<u64> = match entries {
        Entries::Distances(distances, _) => distances
            .iter()
            .map(|&distance| text_start.checked_add(u64::from(distance)))
            .collect::<Option<_>>()?,
        Entries::Addresses(addresses) => addresses.clone(),
    };
    let (&end, starts) = addresses.split_last()?;
    let in_order = addresses.is_sorted();
    let in_text = starts.first().is_some_and(|&first| first >= text_va) && end <= text_end;
    let aligned = starts.iter().filter(|&&start| start % 16 == 0).count();
    if starts.is_empty() || !in_order || !in_text || aligned * 10 < starts.len() * 9 {
        return None;
    }
    let ends = starts.iter().skip(1).chain(std::iter::once(&end));
    Some(
        starts
            .iter()
            .zip(ends)
            .filter(|(start, end)| start < end)
            .map(|(&start, &end)| (start, end))
            .collect(),
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A function table as Go 1.20 writes it, for functions at these distances from the
    /// start of the text (the last one is the end), with `text_start` in its header.
    pub(crate) fn table_1_20(distances: &[u32], text_start: u64) -> Vec<u8> {
        let mut table = GO_1_20.to_le_bytes().to_vec();
        table.extend_from_slice(&[0, 0, 1, 8]);
        let functab = 72u64 + 24; // behind the header and some of the other tables
        for field in [
            distances.len() as u64 - 1,
            3,
            text_start,
            72,
            76,
            80,
            84,
            functab,
        ] {
            table.extend_from_slice(&field.to_le_bytes());
        }
        table.resize(functab as usize, 0xAA);
        for (i, distance) in distances.iter().enumerate() {
            table.extend_from_slice(&distance.to_le_bytes());
            table.extend_from_slice(&(0x1000 + i as u32 * 40).to_le_bytes());
        }
        table.extend_from_slice(&[0xBB; 64]);
        table
    }

    /// One as Go 1.16 (`pairs_at` 56 in the header) or Go 1.2 writes it, for functions at
    /// these addresses (the last one is the end).
    fn table_of_addresses(magic: u32, addresses: &[u64]) -> Vec<u8> {
        let mut table = magic.to_le_bytes().to_vec();
        table.extend_from_slice(&[0, 0, 1, 8]);
        table.extend_from_slice(&(addresses.len() as u64 - 1).to_le_bytes());
        if magic == GO_1_16 {
            for field in [3u64, 64, 68, 72, 76, 80] {
                table.extend_from_slice(&field.to_le_bytes());
            }
            table.resize(80, 0xAA);
        }
        let (end, starts) = addresses.split_last().unwrap();
        for (i, start) in starts.iter().enumerate() {
            table.extend_from_slice(&start.to_le_bytes());
            table.extend_from_slice(&(0x2000 + i as u64 * 48).to_le_bytes());
        }
        table.extend_from_slice(&end.to_le_bytes());
        table.extend_from_slice(&[0xBB; 64]);
        table
    }

    const TEXT: (u64, u64) = (0x40_1000, 0x40_2000);

    #[test]
    fn the_functions_of_each_layout_are_read() {
        let ranges = vec![
            (0x40_1000, 0x40_1060),
            (0x40_1060, 0x40_1200),
            (0x40_1200, 0x40_1a40),
        ];
        // Go 1.20 and 1.18: distances, and where the text starts in the header or not.
        let distances = [0, 0x60, 0x200, 0xa40];
        let mut table = table_1_20(&distances, 0x40_1000);
        for magic in [GO_1_20, GO_1_18] {
            table[..4].copy_from_slice(&magic.to_le_bytes());
            let read = entries(&table).expect("a table");
            assert_eq!(
                read,
                Entries::Distances(distances.to_vec(), Some(0x40_1000))
            );
            assert_eq!(functions(&read, 0x40_1000, TEXT), Some(ranges.clone()));
        }
        let unstored = entries(&table_1_20(&distances, 0)).expect("a table");
        assert_eq!(unstored, Entries::Distances(distances.to_vec(), None));

        // Go 1.16 and 1.2: addresses.
        let addresses = [0x40_1000, 0x40_1060, 0x40_1200, 0x40_1a40];
        for magic in [GO_1_16, GO_1_2] {
            let read = entries(&table_of_addresses(magic, &addresses)).expect("a table");
            assert_eq!(read, Entries::Addresses(addresses.to_vec()), "{magic:x}");
            assert_eq!(functions(&read, 0, TEXT), Some(ranges.clone()), "{magic:x}");
        }
    }

    #[test]
    fn what_is_no_function_table_is_not_read() {
        let good = table_1_20(&[0, 0x60, 0x200], 0);
        assert!(entries(&good).is_some());
        let changed = |at: usize, to: u8| {
            let mut table = good.clone();
            table[at] = to;
            entries(&table)
        };
        // Another magic number, a byte that has to be zero, a size of an instruction that
        // no machine has, pointers of four bytes.
        assert_eq!(changed(0, 0xf2), None);
        assert_eq!(changed(4, 1), None);
        assert_eq!(changed(6, 3), None);
        assert_eq!(changed(7, 4), None);
        // More functions than the table has bytes, and functions behind its end.
        assert_eq!(changed(10, 1), None);
        assert_eq!(changed(65, 0x10), None);
        // Cut off: in the header, and in the functions.
        assert_eq!(entries(&good[..40]), None);
        assert_eq!(entries(&good[..96 + 20]), None);
        assert_eq!(entries(&[]), None);
        for magic in [GO_1_16, GO_1_2] {
            let table = table_of_addresses(magic, &[0x40_1000, 0x40_1060, 0x40_1200]);
            assert!(entries(&table).is_some());
            assert_eq!(entries(&table[..table.len() - 64 - 1]), None, "{magic:x}");
        }
    }

    /// A table that is read with the wrong start of the text, or bytes that only look
    /// like a table, name no functions.
    #[test]
    fn functions_that_do_not_fit_the_text_are_not_taken() {
        let distances: Vec<u32> = (0..40).map(|i| i * 0x40).collect();
        let read = Entries::Distances(distances.clone(), None);
        assert_eq!(
            functions(&read, 0x40_1000, TEXT).map(|ranges| ranges.len()),
            Some(39)
        );
        // The text starts elsewhere: in front of the text, behind its end, at an address
        // where no function begins at a multiple of sixteen.
        assert_eq!(functions(&read, 0x40_0000, TEXT), None);
        assert_eq!(functions(&read, 0x40_1800, TEXT), None);
        assert_eq!(functions(&read, 0x40_1004, TEXT), None);
        assert_eq!(functions(&read, u64::MAX - 8, TEXT), None);
        // Out of order.
        let mut disordered = distances.clone();
        disordered.swap(3, 4);
        assert_eq!(
            functions(&Entries::Distances(disordered, None), 0x40_1000, TEXT),
            None
        );
        // One function in ten may begin where it likes (none does, in a file of the Go
        // linker), more may not.
        let mut some_odd = distances.clone();
        for distance in some_odd.iter_mut().skip(1).step_by(13) {
            *distance += 8;
        }
        assert!(functions(&Entries::Distances(some_odd, None), 0x40_1000, TEXT).is_some());
        let mut many_odd = distances;
        for distance in many_odd.iter_mut().skip(1).step_by(5) {
            *distance += 8;
        }
        assert_eq!(
            functions(&Entries::Distances(many_odd, None), 0x40_1000, TEXT),
            None
        );
        // Nothing but an end.
        assert_eq!(
            functions(&Entries::Addresses(vec![0x40_1000]), 0, TEXT),
            None
        );
        assert_eq!(functions(&Entries::Addresses(Vec::new()), 0, TEXT), None);
    }
}
