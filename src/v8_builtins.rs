//! The builtins that V8 carries in the text of the program it is built into.
//!
//! V8 compiles its builtins when it is built, and the program that embeds it (Node,
//! Chromium, Electron, ...) carries their machine code in its text: the "embedded blob".
//! That code is written to run at any address, because V8 may run it somewhere else. V8
//! wants the code that it compiles at run time within the reach of a direct call from the
//! builtins ("short builtin calls"), and where it cannot have its code range near them it
//! puts the builtins into the code range instead (`CodeRange::RemapEmbeddedBuiltins`): on
//! Linux it opens its own file and maps the pages of the builtins once more there, on
//! macOS it has the kernel map its pages again, and elsewhere it copies them. On x86-64 a
//! call reaches 2 GiB, and that happens when nothing near the program is free; on AArch64
//! a call reaches 128 MiB, and there is much less room for the other way.
//!
//! A patch is a jump to the added code, relative to where the jump stands: in the second
//! mapping it goes somewhere else, and the program dies as soon as it runs a patched
//! builtin there. (Node, with the builtins of its library instrumented and nothing free
//! near the library, died of a segmentation fault when it started.) So the builtins are
//! left as they are. V8 knows them by their addresses in other ways too: a build of it
//! with assertions compares a hash of them when it starts.
//!
//! They are found by what the file says about them itself, whether it has symbols or
//! not. Beside the code of the blob stands its data, and behind that data the size of the
//! code and the size of the data, as two 32-bit numbers. The data begins with hashes and
//! a table that says of every builtin where in the code it lies and how long it is. In
//! the code the builtins follow each other, each aligned, and with at least one byte of
//! padding behind it. A file carries builtins where all of that holds together: the two
//! sizes, a table in front of them that tiles a code of that size exactly, and code in
//! the text whose padding is where the table says.

/// What V8 fills the room behind each builtin with (`ZapCode`), on every machine.
const PADDING: u8 = 0xCC;

/// The data of a blob begins with hashes, each of the size of a pointer: of the data, of
/// the code, and of the heap the builtins were made for. (Two of them were tried as well:
/// an older blob had no hash of its code.)
const HEADERS: [usize; 2] = [24, 16];

/// An entry of the table begins with the offset and the length of a builtin in the code,
/// two 32-bit numbers. What stands behind them changed with the version of V8, and with
/// it the size of an entry: 16 bytes in V8 9.4, 28 in 10.2, 32 in 11.3, 12 in 12.4 and
/// 13.6. Every size from two to sixteen such numbers is tried.
const SMALLEST_ENTRY: usize = 8;
const LARGEST_ENTRY: usize = 64;

/// The builtins are aligned to this many bytes: 64 on x86-64 (32 in V8 9.4), 32 on
/// AArch64.
const ALIGNMENTS: [usize; 3] = [64, 32, 16];

/// A table of fewer builtins is not taken for one. V8 has some two thousand, and the
/// fewer there are the less it says that they tile the code.
const FEWEST_BUILTINS: usize = 16;

/// A table of more builtins is not read to its end.
const MOST_BUILTINS: usize = 1 << 16;

/// How many entries are read in one file at most, over all the places where a table
/// could begin. Data that looks like a table for a while is read as one, and the data of
/// a blob is full of such places: six to seven million entries are read in Chromium, in
/// an Electron application and in the library of Node, a million in the library of
/// Firefox, which has no V8. A file made to keep the search busy is given up when forty
/// times that is spent.
const MOST_ENTRIES_READ: usize = 1 << 28;

/// A file with more blobs than this is not searched for another. A program has one; the
/// text is searched once for each.
const MOST_BLOBS: usize = 8;

/// The builtins of one blob: where each lies in the code, as offset and length, in the
/// order of the code; and what the code is aligned to.
struct Blob {
    code_size: usize,
    align: usize,
    builtins: Vec<(usize, usize)>,
}

/// The builtins of V8 in the text of `file`, as ranges of addresses. The text is `size`
/// bytes at `offset` of the file and lies at the address `va`.
pub(crate) fn in_text(file: &[u8], offset: usize, size: usize, va: u64) -> Vec<(u64, u64)> {
    if offset.checked_add(size).is_none_or(|end| end > file.len()) {
        return Vec::new();
    }
    let mut budget = MOST_ENTRIES_READ;
    let mut blobs = 0usize;
    let mut found = Vec::new();
    // The sizes are aligned like the data in front of them: every fourth byte is tried.
    let mut sizes = 0usize;
    while let (Some(code_size), Some(data_size)) = (word(file, sizes), word(file, sizes + 4)) {
        if let Some(blob) = blob_in_front_of(file, sizes, code_size, data_size, size, &mut budget) {
            for start in code_of(file, offset, size, va, &blob) {
                let start_va = va.saturating_add((start - offset) as u64);
                found.push((start_va, start_va.saturating_add(blob.code_size as u64)));
            }
            blobs += 1;
        }
        if budget == 0 || blobs == MOST_BLOBS {
            tracing::debug!("the search for builtins of V8 was given up at offset {sizes:#x}");
            break;
        }
        sizes += 4;
    }
    tracing::debug!(
        "builtins of V8: {} table(s), {} entries read at places where one could begin",
        blobs,
        MOST_ENTRIES_READ - budget
    );
    found.sort_unstable();
    found.dedup();
    found
}

/// Say that the builtins of V8 are left alone.
pub(crate) fn report(builtins: &[(u64, u64)]) {
    for &(start, end) in builtins {
        tracing::info!(
            "the builtins of V8 (0x{:x}..0x{:x}, {} bytes) are left as they are: V8 runs \
             them from a second mapping or a copy when it cannot have its code range near \
             them",
            start,
            end,
            end - start
        );
    }
}

fn word(file: &[u8], at: usize) -> Option<usize> {
    let bytes = file.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize)
}

/// Where the builtin that ends at `end` is padded to: the next multiple of `align` that
/// leaves at least one byte for the padding (`PadAndAlignCode`).
fn padded(end: usize, align: usize) -> usize {
    (end / align + 1) * align
}

/// The blob whose data ends in front of `sizes`, if the two numbers there are the sizes
/// of one: a code that fits into a text of `text_size` bytes, and data that begins with
/// a table of that code.
fn blob_in_front_of(
    file: &[u8],
    sizes: usize,
    code_size: usize,
    data_size: usize,
    text_size: usize,
    budget: &mut usize,
) -> Option<Blob> {
    let smallest = FEWEST_BUILTINS * *ALIGNMENTS.last()?;
    if code_size < smallest || !code_size.is_multiple_of(16) || code_size > text_size {
        return None;
    }
    if data_size < FEWEST_BUILTINS * SMALLEST_ENTRY || data_size > sizes {
        return None;
    }
    // The data is aligned to eight bytes, and so are the sizes behind it.
    let data = (sizes - data_size) & !7;
    // Where a builtin can be, whatever the alignment: this is asked of the first two
    // entries before a table is read, so that most places cost a few words.
    let builtin_at = |at: usize| {
        let (Some(offset), Some(length)) = (word(file, at), word(file, at + 4)) else {
            return false;
        };
        offset.is_multiple_of(16) && length != 0 && offset + length < code_size
    };
    for header in HEADERS {
        let table = data + header;
        // Whatever the size of an entry, the first one is here.
        if !builtin_at(table) {
            continue;
        }
        for entry in (SMALLEST_ENTRY..=LARGEST_ENTRY).step_by(4) {
            if !builtin_at(table + entry) {
                continue;
            }
            for align in ALIGNMENTS {
                if let Some(builtins) = tiling(file, table..sizes, entry, align, code_size, budget)
                {
                    return Some(Blob {
                        code_size,
                        align,
                        builtins,
                    });
                }
            }
        }
    }
    None
}

/// The builtins that a table at the start of `data` names, in the order of the code, if
/// its entries of `entry` bytes tile a code of `code_size` bytes exactly: every builtin
/// begins where the one before it is padded to, the first at the start and the last up
/// to the end. (The table is in the order in which V8 numbers its builtins, which need
/// not be the order of the code.)
///
/// The data of a blob holds more than the table: what the builtins need beside their
/// code follows it. A table that ends where the data ends is a piece of the table of a
/// blob. Every entry of that looks like a pair of sizes behind the entries in front of
/// it, because the offset of a builtin is the size of the code up to it.
fn tiling(
    file: &[u8],
    data: std::ops::Range<usize>,
    entry: usize,
    align: usize,
    code_size: usize,
    budget: &mut usize,
) -> Option<Vec<(usize, usize)>> {
    let mut builtins = Vec::new();
    let mut covered = 0usize;
    let mut at = data.start;
    while covered < code_size {
        if builtins.len() == MOST_BUILTINS || *budget == 0 {
            return None;
        }
        *budget -= 1;
        if at.checked_add(entry)? > data.end {
            return None;
        }
        let (offset, length) = (word(file, at)?, word(file, at + 4)?);
        // (Both are 32-bit numbers: their sum is no more than 33 bits.)
        if !offset.is_multiple_of(align) || length == 0 || offset + length >= code_size {
            return None;
        }
        let end = padded(offset + length, align);
        if end > code_size {
            return None;
        }
        covered = covered.checked_add(end - offset)?;
        builtins.push((offset, length));
        at += entry;
    }
    if covered != code_size || builtins.len() < FEWEST_BUILTINS || at >= data.end {
        return None;
    }
    builtins.sort_unstable();
    let mut expected = 0;
    for &(offset, length) in &builtins {
        if offset != expected {
            return None;
        }
        expected = padded(offset + length, align);
    }
    Some(builtins)
}

/// Where the code of `blob` begins in the text, as file offsets: every aligned place of
/// the text at which the padding behind each builtin is where the table says. The text
/// is `size` bytes at `offset` of the file and lies at the address `va`.
fn code_of(file: &[u8], offset: usize, size: usize, va: u64, blob: &Blob) -> Vec<usize> {
    let ends = blob.builtins.iter().map(|&(start, length)| start + length);
    let next = blob.builtins.iter().skip(1).map(|&(start, _)| start);
    let padding: Vec<(usize, usize)> = ends.zip(next.chain([blob.code_size])).collect();
    // How many bytes are looked at is counted: a text can be made so that every place in
    // it is the blob up to its last builtin, and the search gives up when it has read
    // several times the text.
    let read = std::cell::Cell::new(0usize);
    let most_read = size.saturating_mul(8).max(1 << 20);
    let is_padding = |from: usize, to: usize| {
        let Some(bytes) = file.get(from..to) else {
            return false;
        };
        let same = bytes.iter().take_while(|&&byte| byte == PADDING).count();
        read.set(read.get().saturating_add(same + 1));
        same == bytes.len()
    };

    let align = blob.align as u64;
    // The first place in the text whose address is aligned.
    let Ok(mut start) = usize::try_from((align - va % align) % align) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    while start
        .checked_add(blob.code_size)
        .is_some_and(|end| end <= size)
    {
        let at = offset + start;
        if padding
            .iter()
            .all(|&(from, to)| is_padding(at + from, at + to))
        {
            found.push(at);
            start += blob.code_size;
        } else {
            start += blob.align;
        }
        if read.get() > most_read {
            tracing::debug!("the search for the code of the builtins of V8 was given up");
            break;
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the text of the test files lies, in the file and in memory. The address is
    /// not the offset, and neither is a multiple of the other: what is aligned is the
    /// address.
    const TEXT_OFFSET: usize = 0x1000;
    const TEXT_VA: u64 = 0x40_1000;

    /// The lengths of the builtins of the test blobs: short ones, long ones, and two that
    /// are a multiple of what they are aligned to (those get a whole unit of padding).
    fn lengths() -> Vec<usize> {
        (0..40usize)
            .map(|i| match i {
                7 => 64,
                19 => 128,
                _ => 9 + (i * 37) % 150,
            })
            .collect()
    }

    /// The code of a blob (the builtins are 0x90, the padding 0xCC) and its data with
    /// the two sizes behind it. `order` says in which order the builtins lie in the code.
    fn blob(
        lengths: &[usize],
        order: &[usize],
        header: usize,
        entry: usize,
        align: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let mut code = Vec::new();
        let mut place = vec![(0usize, 0usize); lengths.len()];
        for &builtin in order {
            let offset = code.len();
            code.resize(offset + lengths[builtin], 0x90);
            // One byte of padding at least, then up to the alignment.
            code.push(PADDING);
            code.resize(code.len().next_multiple_of(align), PADDING);
            place[builtin] = (offset, lengths[builtin]);
        }
        let mut data = vec![0xA5u8; header];
        for &(offset, length) in &place {
            let at = data.len();
            data.extend_from_slice(&(offset as u32).to_le_bytes());
            data.extend_from_slice(&(length as u32).to_le_bytes());
            data.resize(at + entry, 0);
        }
        // What the builtins need beside their code.
        data.extend_from_slice(&[0x5A; 44]);
        let data_size = data.len() as u32;
        data.resize(data.len().next_multiple_of(8), 0);
        data.extend_from_slice(&(code.len() as u32).to_le_bytes());
        data.extend_from_slice(&data_size.to_le_bytes());
        (code, data)
    }

    /// A file: a header, a text with other code and then `code` at an aligned address,
    /// other data, and `data`. Returns the file, the size of its text and the address of
    /// `code`.
    fn file_with(code: &[u8], data: &[u8]) -> (Vec<u8>, usize, u64) {
        let mut file = vec![0u8; TEXT_OFFSET];
        // Other code, with padding of its own in it.
        file.extend((0..0x2c0u32).map(|i| if i % 7 == 0 { PADDING } else { i as u8 }));
        let code_va = TEXT_VA + 0x2c0;
        assert_eq!(code_va % 64, 0);
        file.extend_from_slice(code);
        file.extend_from_slice(&[0xC3; 100]);
        let text_size = file.len() - TEXT_OFFSET;
        file.resize(file.len().next_multiple_of(8), 0);
        file.extend_from_slice(&[0x11; 64]);
        file.extend_from_slice(data);
        file.extend_from_slice(&[0x22; 64]);
        (file, text_size, code_va)
    }

    fn in_order(count: usize) -> Vec<usize> {
        (0..count).collect()
    }

    #[test]
    fn the_builtins_are_found_in_the_layout_of_every_version() {
        let lengths = lengths();
        // (header, entry, alignment): V8 13.6 and 12.4 on x86-64 and on AArch64, 11.3,
        // 10.2, 9.4, and a blob with two hashes.
        for (header, entry, align) in [
            (24, 12, 64),
            (24, 12, 32),
            (24, 32, 64),
            (24, 28, 64),
            (24, 16, 32),
            (16, 16, 32),
        ] {
            let (code, data) = blob(&lengths, &in_order(lengths.len()), header, entry, align);
            let (file, text_size, code_va) = file_with(&code, &data);
            assert_eq!(
                in_text(&file, TEXT_OFFSET, text_size, TEXT_VA),
                vec![(code_va, code_va + code.len() as u64)],
                "header {header}, entry {entry}, aligned to {align}"
            );
        }
    }

    #[test]
    fn the_code_need_not_be_in_the_order_of_the_table() {
        let lengths = lengths();
        let mut order = in_order(lengths.len());
        order.reverse();
        order.swap(3, 30);
        let (code, data) = blob(&lengths, &order, 24, 12, 64);
        let (file, text_size, code_va) = file_with(&code, &data);
        assert_eq!(
            in_text(&file, TEXT_OFFSET, text_size, TEXT_VA),
            vec![(code_va, code_va + code.len() as u64)]
        );
    }

    #[test]
    fn a_piece_of_the_table_is_not_taken_for_a_blob() {
        // The offset of a builtin is the size of the code in front of it, and its length
        // can be the distance back to the start of the data: then the entry looks like
        // the two sizes of a blob that is the first builtins only. Node has such an
        // entry (its 66th builtin is 796 bytes long, and stands 804 bytes into the
        // data). Here it is the 21st: 24 + 20 * 12 = 264 bytes in, eight of which the
        // alignment forgives, with a header of 16 bytes.
        let mut lengths = lengths();
        lengths[20] = 256;
        let (code, data) = blob(&lengths, &in_order(lengths.len()), 24, 12, 64);
        let entry = 24 + 20 * 12;
        let offset = u32::from_le_bytes(data[entry..entry + 4].try_into().unwrap()) as usize;
        let mut budget = MOST_ENTRIES_READ;
        // The walk from the start of the data to this entry tiles the code up to it.
        assert!(tiling(&data, 24..entry + 8, 12, 64, offset, &mut budget).is_some());
        assert!(tiling(&data, 24..entry, 12, 64, offset, &mut budget).is_none());
        let (file, text_size, code_va) = file_with(&code, &data);
        assert_eq!(
            in_text(&file, TEXT_OFFSET, text_size, TEXT_VA),
            vec![(code_va, code_va + code.len() as u64)],
            "the whole blob and nothing else"
        );
    }

    #[test]
    fn code_that_is_not_padded_as_the_table_says_is_not_the_blob() {
        let lengths = lengths();
        let (code, data) = blob(&lengths, &in_order(lengths.len()), 24, 12, 64);
        // One byte of the padding behind the tenth builtin is something else.
        let mut other = code.clone();
        let behind: usize = lengths[..10]
            .iter()
            .map(|&l| (l / 64 + 1) * 64)
            .sum::<usize>()
            - 1;
        assert_eq!(other[behind], PADDING);
        other[behind] = 0x90;
        let (file, text_size, _) = file_with(&other, &data);
        assert_eq!(in_text(&file, TEXT_OFFSET, text_size, TEXT_VA), vec![]);
        // And a text without the code has no builtins, whatever the data says.
        let (file, text_size, _) = file_with(&[0x90; 4096], &data);
        assert_eq!(in_text(&file, TEXT_OFFSET, text_size, TEXT_VA), vec![]);
    }

    #[test]
    fn a_table_that_does_not_tile_the_code_is_no_table() {
        let lengths = lengths();
        let (code, data) = blob(&lengths, &in_order(lengths.len()), 24, 12, 64);
        let (file, text_size, _) = file_with(&code, &data);
        let table = file.len() - 64 - data.len() + 24;
        // A builtin one byte shorter than it is: the tiling holds, but its last byte is
        // no padding in the code.
        let mut shorter = file.clone();
        shorter[table + 12 * 5 + 4] -= 1;
        assert_eq!(in_text(&shorter, TEXT_OFFSET, text_size, TEXT_VA), vec![]);
        // A builtin that begins where none can: the tiling does not hold.
        let mut moved = file.clone();
        moved[table + 12 * 5] ^= 0x40;
        assert_eq!(in_text(&moved, TEXT_OFFSET, text_size, TEXT_VA), vec![]);
        // Too few builtins say too little.
        let few = &lengths[..FEWEST_BUILTINS - 1];
        let (code, data) = blob(few, &in_order(few.len()), 24, 12, 64);
        let (file, text_size, _) = file_with(&code, &data);
        assert_eq!(in_text(&file, TEXT_OFFSET, text_size, TEXT_VA), vec![]);
    }

    #[test]
    fn a_text_made_to_keep_the_search_busy_is_given_up() {
        // Forty builtins of 40 bytes and one of 65: only the padding behind the last
        // begins at the second byte of a unit of 64. A text of padding in which every
        // such byte is something else is the blob at every aligned place, up to its last
        // builtin.
        let mut lengths = vec![40; 40];
        lengths.push(65);
        let (code, data) = blob(&lengths, &in_order(lengths.len()), 24, 12, 64);
        let file_with_decoys = |decoys: usize| {
            let mut file = vec![0u8; TEXT_OFFSET];
            file.extend((0..decoys).map(|i| if i % 64 == 1 { 0x90 } else { PADDING }));
            file.extend_from_slice(&code);
            let text_size = file.len() - TEXT_OFFSET;
            file.resize(file.len().next_multiple_of(8), 0);
            file.extend_from_slice(&data);
            (file, text_size)
        };
        // Behind a few of them the blob is found: the address of the text is a multiple
        // of 64 here, and so is the length of the decoys.
        let va = 0x40_0000;
        let (file, text_size) = file_with_decoys(4096);
        assert_eq!(
            in_text(&file, TEXT_OFFSET, text_size, va),
            vec![(va + 4096, va + 4096 + code.len() as u64)]
        );
        // Behind a megabyte of them the search has read several times the text before
        // it gets there, and is over.
        let (file, text_size) = file_with_decoys(1 << 20);
        assert_eq!(in_text(&file, TEXT_OFFSET, text_size, va), vec![]);
    }

    #[test]
    fn the_search_stops_when_it_has_read_enough() {
        // A file can be made so that every place in it looks like the end of a long
        // table. What is read is counted over the whole file, and when the count is
        // spent the search is over.
        let lengths = lengths();
        let (code, data) = blob(&lengths, &in_order(lengths.len()), 24, 12, 64);
        let table = 24..data.len() - 8;
        let mut budget = lengths.len();
        assert!(tiling(&data, table.clone(), 12, 64, code.len(), &mut budget).is_some());
        assert_eq!(budget, 0);
        let mut budget = lengths.len() - 1;
        assert!(tiling(&data, table, 12, 64, code.len(), &mut budget).is_none());
        assert_eq!(budget, 0);
    }
}
