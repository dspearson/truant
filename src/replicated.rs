//! Code that a program maps again at other addresses.
//!
//! A closure of libffi is called through a trampoline. Memory that is writable and
//! executable at once is not to be had any more, so libffi does not write its trampolines
//! at run time: it has a table of them in its file, a page long, every one the same few
//! instructions. A trampoline finds the function it goes to at a fixed distance from
//! itself, in the page of data behind the page it is in. When the trampolines of a page
//! are used up, libffi maps that page of its file once more, at another address, with a
//! new page of data behind it (on Linux, for x86-64 and AArch64; on macOS on Apple
//! silicon it does the same with `vm_remap`).
//!
//! Such a page has to work wherever it lies, and a page with a patch in it does not. A
//! patch is a branch to the added code, relative to where the branch stands: in the second
//! mapping of the page it goes somewhere else. So the page is left as it is.
//!
//! It is known by its shape: a whole page that one short piece of code fills by being
//! repeated. That the pieces are the same byte for byte is what makes them usable at any
//! address, and no compiler writes a page like that. Whether the piece is a trampoline,
//! that is whether it leaves through a register or through memory, is for the caller to
//! say, who knows the instructions of the machine: padding fills a page by being repeated
//! too.

/// The pages are looked at in units of this size. The page size of the machines such a
/// table is made for (4 KiB and 16 KiB) is a multiple of it, and the table is aligned to
/// its own length.
pub(crate) const PAGE: usize = 4096;

/// The longest piece that is looked for. A trampoline of libffi is 16, 32 or 40 bytes.
const LONGEST_PIECE: usize = 256;

/// The whole pages of `code` (which lies at `va`) that consist of one piece of code,
/// repeated: the address of each. The end of a page may be something else, for less than
/// the length of a piece: the padding behind a table that does not fill its page exactly.
pub(crate) fn repeated_pages(code: &[u8], va: u64) -> Vec<u64> {
    // The first page boundary in the code.
    let page = PAGE as u64;
    let Ok(mut at) = usize::try_from((page - va % page) % page) else {
        return Vec::new();
    };
    let mut pages = Vec::new();
    while let Some(bytes) = at.checked_add(PAGE).and_then(|end| code.get(at..end)) {
        if is_repeated(bytes)
            && let Some(page_va) = va.checked_add(at as u64)
        {
            pages.push(page_va);
        }
        at += PAGE;
    }
    pages
}

/// True if `page` (of [`PAGE`] bytes) is one piece of at most [`LONGEST_PIECE`] bytes,
/// repeated: every byte is the byte one piece before it, except in a tail that is shorter
/// than a piece.
fn is_repeated(page: &[u8]) -> bool {
    // The piece is the shortest that the start of the page repeats. (A longer one that is
    // several of it would let a longer tail pass.)
    let start = &page[..2 * LONGEST_PIECE];
    let Some(piece) =
        (4..=LONGEST_PIECE).find(|&piece| start[piece..] == start[..start.len() - piece])
    else {
        return false;
    };
    let compared = page.len() - 2 * piece;
    page[piece..piece + compared] == page[..compared]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A trampoline of libffi for x86-64: 34 bytes of code, padded to 40.
    const X86_64: [u8; 40] = [
        0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x83, 0xec, 0x10, 0x4c, 0x89, 0x14, 0x24, 0x4c, 0x8b, 0x15,
        0xed, 0x0f, 0x00, 0x00, 0x4c, 0x89, 0x54, 0x24, 0x08, 0x4c, 0x8b, 0x15, 0xe9, 0x0f, 0x00,
        0x00, 0x41, 0xff, 0xe2, 0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00,
    ];

    /// Other code: no two stretches of it are the same.
    fn other(len: usize) -> Vec<u8> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect()
    }

    fn repeated(piece: &[u8], len: usize) -> Vec<u8> {
        piece.iter().copied().cycle().take(len).collect()
    }

    #[test]
    fn the_table_of_libffi_is_a_repeated_page() {
        // As it lies in the library: 102 trampolines, sixteen bytes of padding, and other
        // code on both sides.
        let mut code = other(PAGE);
        code.extend(repeated(&X86_64, 102 * 40));
        code.extend([0x90; 16]);
        code.extend(other(PAGE));
        assert_eq!(repeated_pages(&code, 0x3000), [0x4000]);
        // Where the code begins says where its pages are.
        assert_eq!(repeated_pages(&code[0x800..], 0x3800), [0x4000]);
        assert!(repeated_pages(&code[0x800..], 0x3000).is_empty());
        assert!(repeated_pages(&code[..2 * PAGE - 1], 0x3000).is_empty());
    }

    #[test]
    fn a_table_of_several_pages_is_found_page_by_page() {
        // For AArch64 the table is 16 KiB of trampolines of 32 bytes.
        let piece: Vec<u8> = (1..=32).collect();
        let mut code = repeated(&piece, 4 * PAGE);
        code.extend(other(PAGE));
        assert_eq!(
            repeated_pages(&code, 0x1_0000),
            [0x1_0000, 0x1_1000, 0x1_2000, 0x1_3000]
        );
        // A page does not have to begin where a piece begins.
        let code = repeated(&X86_64, 2 * PAGE);
        assert_eq!(repeated_pages(&code, 0), [0, 0x1000]);
    }

    #[test]
    fn a_page_with_something_else_in_it_is_no_table() {
        let table = repeated(&X86_64, PAGE);
        assert!(is_repeated(&table));
        // One byte that differs, anywhere but in the tail of the page.
        for at in [0, 39, 40, 2000, PAGE - 41] {
            let mut page = table.clone();
            page[at] ^= 1;
            assert!(!is_repeated(&page), "a different byte at {at}");
        }
        // The tail may be padding, or the start of what comes next.
        for at in [PAGE - 40, PAGE - 1] {
            let mut page = table.clone();
            page[at] ^= 1;
            assert!(is_repeated(&page), "a different byte at {at}");
        }
        assert!(!is_repeated(&other(PAGE)));
        // Padding is repeated as well; the caller tells it from trampolines.
        assert!(is_repeated(&[0x90; PAGE]));
        // A piece longer than the longest that is looked for.
        assert!(!is_repeated(&repeated(&other(LONGEST_PIECE + 4), PAGE)));
        assert!(is_repeated(&repeated(&other(LONGEST_PIECE), PAGE)));
    }
}
