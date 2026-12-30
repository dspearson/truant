//! The decoder for x86 on code that lies across a multiple of 4 GiB in memory.
//!
//! iced-x86 takes the length of an instruction from the low 32 bits of two addresses: where
//! the instruction began and where the next one begins. The difference is right when it
//! wraps around, and it is a panic ("attempt to subtract with overflow") when the
//! arithmetic is checked and a multiple of 4 GiB lies behind the first byte of the
//! instruction and not behind its last. truant is built with the checks, in a release build
//! too, and where a buffer lies in memory is chance: two of 100,000 rewrites of one
//! program with 64 KiB of code ended with that panic. The crate is therefore built without
//! the checks (`Cargo.toml`), and these tests map memory across such a place and decode
//! there. They run in a release build as well (the CI does that): the setting is one for
//! every profile.

#![cfg(all(unix, target_pointer_width = "64"))]

use iced_x86::{Decoder, DecoderOptions, Mnemonic};

/// Two pages of memory, one on either side of a multiple of 4 GiB.
struct Across {
    first: *mut u8,
    page: usize,
}

impl Across {
    fn map() -> Self {
        // SAFETY: asks for a constant of the system.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).expect("a page");
        // The system takes the address as a wish, and gives another one where the place is
        // taken: every multiple of 4 GiB is asked for in turn.
        for multiple in 2..1024_usize {
            let want = ((multiple << 32) - page) as *mut libc::c_void;
            // SAFETY: new memory that belongs to nothing else; the address is only a hint.
            let got = unsafe {
                libc::mmap(
                    want,
                    2 * page,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if got == want {
                return Self {
                    first: got.cast(),
                    page,
                };
            }
            if got != libc::MAP_FAILED {
                // SAFETY: the mapping that was made just now, which nothing uses.
                unsafe { libc::munmap(got, 2 * page) };
            }
        }
        panic!("the system gives no memory across a multiple of 4 GiB");
    }

    /// `code`, with `before` of its bytes in front of the multiple of 4 GiB.
    fn with_code(&mut self, before: usize, code: &[u8]) -> &[u8] {
        assert!(before <= self.page && code.len().saturating_sub(before) <= self.page);
        // SAFETY: both pages are mapped to read and to write, belong to this value alone,
        // and the range lies inside them.
        let memory = unsafe {
            std::slice::from_raw_parts_mut(self.first.add(self.page - before), code.len())
        };
        memory.copy_from_slice(code);
        memory
    }
}

impl Drop for Across {
    fn drop(&mut self) {
        // SAFETY: the two pages of `map`, which nothing refers to any more.
        unsafe { libc::munmap(self.first.cast(), 2 * self.page) };
    }
}

/// `nop`, `mov rax, rcx`, `ret`.
const CODE: [u8; 5] = [0x90, 0x48, 0x89, 0xC8, 0xC3];

/// The instructions of [`CODE`], decoded where `before` of its bytes lie in front of a
/// multiple of 4 GiB: what each is, and how long.
fn decoded(before: usize) -> Vec<(Mnemonic, usize)> {
    let mut memory = Across::map();
    let code = memory.with_code(before, &CODE);
    // The code lies where the test wants it.
    assert_eq!((code.as_ptr() as usize + before) & 0xFFFF_FFFF, 0);
    let mut decoder = Decoder::with_ip(64, code, 0x1000, DecoderOptions::NONE);
    let mut found = Vec::new();
    while decoder.can_decode() {
        let instruction = decoder.decode();
        found.push((instruction.mnemonic(), instruction.len()));
    }
    found
}

const INSTRUCTIONS: [(Mnemonic, usize); 3] =
    [(Mnemonic::Nop, 1), (Mnemonic::Mov, 3), (Mnemonic::Ret, 1)];

#[test]
fn an_instruction_that_ends_at_a_multiple_of_4_gib_is_decoded() {
    // The `nop`, and then the `mov`, ends where the low 32 bits of the address are zero.
    assert_eq!(decoded(1), INSTRUCTIONS);
    assert_eq!(decoded(4), INSTRUCTIONS);
}

#[test]
fn an_instruction_across_a_multiple_of_4_gib_is_decoded() {
    // The `mov` has one byte, and then two, in front of it.
    assert_eq!(decoded(2), INSTRUCTIONS);
    assert_eq!(decoded(3), INSTRUCTIONS);
}

#[test]
fn code_beside_a_multiple_of_4_gib_is_decoded() {
    // All of it behind, and all of it in front with a byte to spare: no instruction
    // reaches the place.
    assert_eq!(decoded(0), INSTRUCTIONS);
    assert_eq!(decoded(6), INSTRUCTIONS);
}
