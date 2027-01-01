//! AArch64: a block that begins with an instruction which names a place near itself.
//!
//! An `adr` reaches 1 MiB, and so does a load from a literal. The trampoline of a block
//! lies behind the whole file: in a program of more than a megabyte it is further from
//! the place that such an instruction names than the instruction reaches, and a block
//! that begins with one got no trampoline and reported no coverage. (Of forty programs
//! and libraries of Debian for AArch64 that were looked at, sixteen had such blocks, up
//! to five each, every one an `adr`; a Go program has a dozen that begin with a load from
//! a literal, in the assembly of its runtime.)
//!
//! The address can be made with an `adrp` and an `add` in the register that the
//! instruction writes anyway, and a load can go through that register.
//!
//! The program here is run in the interpreter of `aarch64_common::emu`, and for real on
//! an AArch64 Linux machine.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::{Outcome, World};
use aarch64_common::*;

/// What the program exits with: 7 + 7 + 11 - 3.
const STATUS: i32 = 22;

/// The blocks that begin with an `adr`, and with a load from a literal of 32 bits, of 64
/// bits and of 32 bits with their sign: where they are in the text.
const BLOCKS: [(u64, &str); 4] = [
    (0x04, "adr"),
    (0x10, "ldr w"),
    (0x18, "ldr x"),
    (0x20, "ldrsw"),
];

/// ```text
/// _start:
///   00  bl    f
///   04  adr   x1, word         a block (it follows the call)
///   08  ldr   w2, [x1]
///   0c  b     10
///   10  ldr   w3, word         a block
///   14  b     18
///   18  ldr   x4, quad         a block
///   1c  b     20
///   20  ldrsw x5, neg          a block
///   24  add   w0, w2, w3
///   28  add   x0, x0, x4
///   2c  add   x0, x0, x5
///   30  mov   x8, #94          exit_group
///   34  svc   #0
/// f:
///   38  ret
///   3c  nop
/// word:
///   40  .word 7
/// neg:
///   44  .word -3
/// quad:
///   48  .quad 11
/// ```
///
/// Assembled with llvm-mc. Behind it stands more than a megabyte of zeros, declared data
/// like the three literals, so that the code the rewrite adds is out of the reach of an
/// `adr` and of a literal load.
const CODE: [u32; 20] = [
    0x9400_000E,
    0x1000_01E1,
    0xB940_0022,
    0x1400_0001,
    0x1800_0183,
    0x1400_0001,
    0x5800_0184,
    0x1400_0001,
    0x9800_0125,
    0x0B03_0040,
    0x8B04_0000,
    0x8B05_0000,
    0xD280_0BC8,
    0xD400_0001,
    RET,
    NOP,
    7,
    0xFFFF_FFFD,
    11,
    0,
];
/// Where the literals begin.
const LITERALS: u64 = 0x40;
/// The zeros behind the program: more than the megabyte an `adr` reaches.
const PADDING: usize = 0x11_0000;

fn file() -> Vec<u8> {
    let mut text = words(&CODE);
    text.resize(text.len() + PADDING, 0);
    let symbols = [
        Sym::func("_start", TEXT_VA, 0x38),
        Sym::func("f", TEXT_VA + 0x38, 8),
        Sym::mapping("$x", TEXT_VA),
        Sym::mapping("$d", TEXT_VA + LITERALS),
    ];
    build_elf(&text, TEXT_VA, &symbols)
}

/// The instructions of the trampoline that the patch at `va` goes to.
fn trampoline(out: &[u8], va: u64) -> Vec<Insn> {
    let patch = &decode(&read_va(out, va, 4), va)[0];
    assert_eq!(patch.mnemonic, "b", "{va:#x}: {}", patch.text());
    let at = branch_target(patch).expect("the patch is a branch");
    decode(&read_va(out, at, 0x80), at)
}

#[test]
fn a_block_that_begins_with_an_adr_or_a_literal_load_is_instrumented_in_a_big_program() {
    let elf = file();
    assert_eq!(
        World::from_elf(&elf).run(),
        Outcome::Exited(STATUS),
        "the program itself"
    );

    let (result, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert!(
        result.blocks_instrumented >= 6,
        "{} blocks",
        result.blocks_instrumented
    );
    for (offset, what) in BLOCKS {
        let va = TEXT_VA + offset;
        let code = trampoline(&out, va);
        // The added code is out of the reach of the instruction...
        assert!(
            code[0].addr - (TEXT_VA + LITERALS) > 1 << 20,
            "{what}: the trampoline at {:#x} is within reach",
            code[0].addr
        );
        // ...so the address is made with an `adrp`, and the trampoline comes back to the
        // instruction behind the block's first.
        assert!(
            code.iter().any(|i| i.mnemonic == "adrp"),
            "{what}: no adrp in the trampoline: {:?}",
            code.iter().map(Insn::text).collect::<Vec<_>>()
        );
        assert!(
            code.iter()
                .filter(|i| i.mnemonic == "b")
                .filter_map(branch_target)
                .any(|target| target == va + 4),
            "{what}: the trampoline does not come back to {:#x}",
            va + 4
        );
    }
    // The literals are as they were.
    assert_eq!(
        read_va(&out, TEXT_VA + LITERALS, 16),
        read_va(&elf, TEXT_VA + LITERALS, 16)
    );

    assert_eq!(
        World::from_elf(&out).run(),
        Outcome::Exited(STATUS),
        "with coverage"
    );
    let (_, out) = rewrite_bytes(&elf, |c| c.forkserver = true).expect("rewrite");
    assert_eq!(
        World::from_elf(&out).run(),
        Outcome::Exited(STATUS),
        "with the forkserver, and no fuzzer"
    );
}

/// The same on the real thing, where there is one.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
fn the_program_runs_on_this_machine_before_and_after_a_rewrite() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let mut n = 0;
    let mut status_of = |file: &[u8], what: &str| -> i32 {
        n += 1;
        let path = dir.path().join(format!("prog{n}"));
        std::fs::write(&path, file).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        // A file that was just written can still be "busy" for a moment.
        for _ in 0..50 {
            match std::process::Command::new(&path)
                .env_remove("__AFL_SHM_ID")
                .status()
            {
                Ok(status) => {
                    return status
                        .code()
                        .unwrap_or_else(|| panic!("{what}: ended by a signal ({status})"));
                }
                Err(e) if e.raw_os_error() == Some(libc::ETXTBSY) => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("{what}: {e}"),
            }
        }
        panic!("{what}: the file stayed busy");
    };

    let elf = file();
    assert_eq!(status_of(&elf, "the program itself"), STATUS);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(status_of(&out, "with coverage"), STATUS);
    let (_, out) = rewrite_bytes(&elf, |c| c.forkserver = true).expect("rewrite");
    assert_eq!(status_of(&out, "with the forkserver"), STATUS);
}
