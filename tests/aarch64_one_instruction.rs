//! AArch64: a patch takes the place of one instruction, whatever the instruction is.
//!
//! A block that starts with `ADRP` once displaced two instructions: the `ADRP` and the one
//! behind it, which uses the page address, went to the trampoline together, and padding
//! took the place of the second. That is only right while nothing comes into the code at
//! the second instruction, and the sweep of the text does not know everything that does:
//! it reads no jump tables. A `switch` of a program for macOS (clang, `-Oz`) had a case
//! that begins behind an `ADRP`: the compiler had the page address in a register on that
//! path already, and gave the path that comes from above an `ADRP` of its own. The case
//! found the padding where its load had been and went on with whatever the register of
//! the load held: the program ran to its end and printed another sum.
//!
//! The program here has that shape. It is run in the interpreter of
//! `aarch64_common::emu`, and for real on an AArch64 Linux machine.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::{Outcome, World};
use aarch64_common::*;

/// What the program has at `DATA_VA + 8`, and adds to its selector.
const VALUE: u32 = 41;

/// `adrp <rd>, <the page of the data>` anywhere in the first page of the text.
fn adrp_data(rd: u32) -> u32 {
    let pages = ((DATA_VA - (TEXT_VA & !0xFFF)) >> 12) as u32;
    0x9000_0000 | (pages & 3) << 29 | (pages >> 2) << 5 | rd
}

/// The words of the program for the case `selector` (0 or 1).
///
/// ```text
/// _start:
///   00  mov  x0, #selector
///   04  adrp x9, table
///   08  add  x9, x9, #0x10
///   0c  adr  x10, base
///   10  ldrh w11, [x9, x0, lsl #1]
///   14  add  x10, x10, x11, lsl #2
///   18  adrp x26, value            the page address, for the case that needs it
///   1c  mov  w1, #0                what the case goes on with when its load does not run
///   20  br   x10
/// base:
///   24  adrp x26, value            case 0, and a block: it follows the `br`
///   28  ldr  w1, [x26, #8]         case 1 comes in here
///   2c  add  w0, w0, w1
///   30  mov  x8, #94               exit_group
///   34  svc  #0
/// ```
///
/// Assembled with llvm-mc but for the two `adrp`, whose distance the layout of the file
/// gives.
fn program(selector: u32) -> Vec<u32> {
    assert!(selector < 2);
    vec![
        0xD280_0000 | selector << 5,
        adrp_data(9),
        0x9100_4129,
        0x1000_00CA,
        0x7860_792B,
        0x8B0B_094A,
        adrp_data(26),
        0x5280_0001,
        0xD61F_0140,
        adrp_data(26),
        LOAD,
        0x0B01_0000,
        0xD280_0BC8,
        0xD400_0001,
    ]
}

/// `ldr w1, [x26, #8]`
const LOAD: u32 = 0xB940_0B41;
/// Where case 0 begins, and case 1: the `adrp` and the load behind it.
const CASES: [u64; 2] = [TEXT_VA + 0x24, TEXT_VA + 0x28];

/// The data: the value at 8, and at 0x10 the table of the `switch`, the distance of each
/// case from `base` in instructions.
fn data() -> Vec<u8> {
    let mut data = vec![0u8; 0x14];
    data[8..12].copy_from_slice(&VALUE.to_le_bytes());
    for (i, case) in CASES.iter().enumerate() {
        let distance = ((case - CASES[0]) / 4) as u16;
        data[0x10 + 2 * i..0x12 + 2 * i].copy_from_slice(&distance.to_le_bytes());
    }
    data
}

fn file(selector: u32) -> Vec<u8> {
    let text = words(&program(selector));
    let symbols = [Sym::func("_start", TEXT_VA, text.len() as u64)];
    build_elf_with_data(&text, TEXT_VA, &symbols, &data())
}

fn word(file: &[u8], va: u64) -> u32 {
    u32::from_le_bytes(read_va(file, va, 4).try_into().unwrap())
}

#[test]
fn a_case_that_begins_behind_an_adrp_finds_its_instruction() {
    for selector in 0..2 {
        let elf = file(selector);
        let status = Outcome::Exited((selector + VALUE) as i32);
        assert_eq!(
            World::from_elf(&elf).run(),
            status,
            "case {selector}: the program itself"
        );

        let (result, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
        assert!(
            result.blocks_instrumented >= 2,
            "{} blocks",
            result.blocks_instrumented
        );
        assert_eq!(
            decode(&read_va(&out, CASES[0], 4), CASES[0])[0].mnemonic,
            "b",
            "case {selector}: the block at the `adrp` is instrumented"
        );
        assert_eq!(
            World::from_elf(&out).run(),
            status,
            "case {selector}: with coverage"
        );

        let (_, out) = rewrite_bytes(&elf, |c| c.forkserver = true).expect("rewrite");
        assert_eq!(
            World::from_elf(&out).run(),
            status,
            "case {selector}: with the forkserver, and no fuzzer"
        );
    }
}

#[test]
fn the_instruction_behind_a_patch_is_the_one_that_was_there() {
    let elf = file(1);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(
        word(&out, CASES[1]),
        LOAD,
        "the load behind the `adrp` at {:#x}",
        CASES[0]
    );
    // The trampoline of the block has the `adrp`, for the same page, and comes back to the
    // load.
    let patch = &decode(&read_va(&out, CASES[0], 4), CASES[0])[0];
    let trampoline = branch_target(patch).expect("the patch is a branch");
    let code = decode(&read_va(&out, trampoline, 0x100), trampoline);
    assert!(
        code.iter().any(|i| i.mnemonic == "adrp"
            && i.ops.starts_with("x26,")
            && branch_target(i) == Some(DATA_VA)),
        "no `adrp x26` for the page of the data in the trampoline: {:?}",
        code.iter().map(Insn::text).collect::<Vec<_>>()
    );
    let back = code
        .iter()
        .filter(|i| i.mnemonic == "b")
        .filter_map(branch_target)
        .find(|target| (TEXT_VA..TEXT_VA + 0x38).contains(target));
    assert_eq!(back, Some(CASES[1]), "where the trampoline comes back to");

    // Every word of the text that the rewrite changed is a branch into the added code:
    // nothing else is written into the program.
    for (i, &was) in program(1).iter().enumerate() {
        let va = TEXT_VA + 4 * i as u64;
        let now = word(&out, va);
        if now != was {
            let insn = &decode(&now.to_le_bytes(), va)[0];
            assert_eq!(insn.mnemonic, "b", "{va:#x}: {}", insn.text());
            assert!(
                branch_target(insn).is_some_and(|target| target > TEXT_VA + 0x1000),
                "{va:#x}: {}",
                insn.text()
            );
        }
    }
}

/// The same on the real thing, where there is one.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
fn a_case_that_begins_behind_an_adrp_finds_its_instruction_on_this_machine() {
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

    for selector in 0..2 {
        let elf = file(selector);
        let status = (selector + VALUE) as i32;
        assert_eq!(
            status_of(&elf, "the program itself"),
            status,
            "case {selector}"
        );
        let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
        assert_eq!(
            status_of(&out, "with coverage"),
            status,
            "case {selector}: with coverage"
        );
        let (_, out) = rewrite_bytes(&elf, |c| c.forkserver = true).expect("rewrite");
        assert_eq!(
            status_of(&out, "with the forkserver"),
            status,
            "case {selector}: with the forkserver, and no fuzzer"
        );
    }
}
