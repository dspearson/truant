//! Code that a program has fenced in with pages of invalid instructions.
//!
//! A tool of Valgrind (memcheck and the others) is a program of its own, and it carries a
//! little code that it does not run itself: what a signal handler of the program under it
//! returns through, and replacements for a few functions of the dynamic loader. The
//! program under Valgrind runs that code where it lies, translated like the rest of its
//! code, and Valgrind lets it go nowhere else in the tool. With a patch there the program
//! follows a jump to the added code and is stopped ("Bad permissions for mapped region"):
//! a rewritten memcheck could not start a program, because the loader of every program is
//! given the replacement for `strlen`.
//!
//! Valgrind fences that code in with a page of invalid instructions on either side, so
//! that a program which goes astray near it faults at once, and by the fences it is known
//! here. What an invalid instruction is, is for the caller to say, who knows the machine:
//! `ud2` on x86, the word `0xFFFFFFFF` on AArch64.

/// A fence is at least this many bytes of invalid instructions: a page.
pub(crate) const FENCE: usize = 4096;

/// Two fences further apart than this do not fence anything in.
pub(crate) const MOST_FENCED_IN: usize = 64 * 1024;

/// The code that `code` (at `text_va`) has fenced in, as `[start, end)` ranges that begin
/// with the first fence and end with the second.
///
/// A fence is the instruction `invalid`, repeated for a page or more. It can begin at
/// every `step`th byte of the code: at any byte where instructions are of any length, at
/// a whole word where they are words. (The instruction is as long as a step or several:
/// behind a run the search is at a place where the next one can begin.)
pub(crate) fn code<const N: usize>(
    code: &[u8],
    text_va: u64,
    invalid: [u8; N],
    step: usize,
) -> Vec<(u64, u64)> {
    if N == 0 || step == 0 || !N.is_multiple_of(step) {
        return Vec::new();
    }
    let is_invalid = |at: usize| code.get(at..at + N).is_some_and(|bytes| bytes == invalid);
    // The fences: the runs of the invalid instruction that are a page long or longer.
    let mut fences: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    while at + N <= code.len() {
        if !is_invalid(at) {
            at += step;
            continue;
        }
        let start = at;
        while is_invalid(at) {
            at += N;
        }
        if at - start >= FENCE {
            fences.push((start, at));
        }
    }
    fences
        .windows(2)
        .filter(|pair| pair[1].0 - pair[0].1 <= MOST_FENCED_IN)
        .map(|pair| {
            (
                text_va.saturating_add(pair[0].0 as u64),
                text_va.saturating_add(pair[1].1 as u64),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const WORD: [u8; 4] = [0xFF; 4];

    /// `before` bytes of other code, a fence of `first` bytes, `between`, a fence of
    /// `second` bytes, and other code again.
    fn with(before: usize, first: usize, between: &[u8], second: usize) -> Vec<u8> {
        let mut code = vec![0x1F; before];
        code.extend(vec![0xFF; first]);
        code.extend_from_slice(between);
        code.extend(vec![0xFF; second]);
        code.extend([0xC0; 40]);
        code
    }

    #[test]
    fn words_between_two_pages_of_invalid_words_are_fenced_in() {
        let va = 0x5800_0180;
        let kept = [0x68, 0x11, 0x80, 0xD2, 0x01, 0x00, 0x00, 0xD4].repeat(20);
        // The fences need not begin on a page.
        let found = code(&with(0x148, 4096, &kept, 4096), va, WORD, 4);
        assert_eq!(found, vec![(va + 0x148, va + 0x148 + 4096 + 160 + 4096)]);
        // A fence shorter than a page is none, on either side.
        assert_eq!(code(&with(0x148, 4092, &kept, 4096), va, WORD, 4), vec![]);
        assert_eq!(code(&with(0x148, 4096, &kept, 4092), va, WORD, 4), vec![]);
        // One fence alone fences nothing in, and neither do two that are far apart.
        assert_eq!(code(&with(0x148, 4096, &kept, 0), va, WORD, 4), vec![]);
        let far = [0x1F, 0x20, 0x03, 0xD5].repeat(MOST_FENCED_IN / 4 + 1);
        assert_eq!(code(&with(0x148, 4096, &far, 4096), va, WORD, 4), vec![]);
        let near = [0x1F, 0x20, 0x03, 0xD5].repeat(MOST_FENCED_IN / 4);
        assert_eq!(code(&with(0x148, 4096, &near, 4096), va, WORD, 4).len(), 1);
    }

    #[test]
    fn a_fence_of_words_is_made_of_whole_words() {
        let va = 0x5800_0180;
        let kept = [0x68, 0x11, 0x80, 0xD2];
        // A page of the byte 0xFF that begins in the middle of a word is 1023 whole words
        // and the halves of two more: no fence.
        for before in [0x149, 0x14a, 0x14b] {
            assert_eq!(code(&with(before, 4096, &kept, 4096), va, WORD, 4), vec![]);
        }
        // With three bytes more it has its 1024 words, from the next whole word on.
        let found = code(&with(0x149, 4099, &kept, 4096), va, WORD, 4);
        assert_eq!(found, vec![(va + 0x14c, va + 0x149 + 4099 + 4 + 4096)]);
        // Where a fence can begin at any byte, it does.
        let found = code(&with(0x149, 4096, &kept, 4096), va, [0xFF, 0xFF], 1);
        assert_eq!(found, vec![(va + 0x149, va + 0x149 + 4096 + 4 + 4096)]);
    }

    #[test]
    fn code_that_ends_in_a_fence_or_is_shorter_than_one_is_read_to_its_end() {
        assert_eq!(code(&[], 0x1000, WORD, 4), vec![]);
        assert_eq!(code(&[0xFF; 3], 0x1000, WORD, 4), vec![]);
        assert_eq!(code(&[0xFF; 4096], 0x1000, WORD, 4), vec![]);
        let mut two = vec![0xFF; 4096];
        two.extend([0u8; 8]);
        two.extend([0xFF; 4098]);
        assert_eq!(
            code(&two, 0x1000, WORD, 4),
            vec![(0x1000, 0x1000 + 4096 + 8 + 4096)]
        );
        assert_eq!(
            code(&two, u64::MAX - 8, WORD, 4),
            vec![(u64::MAX - 8, u64::MAX)]
        );
    }
}
