//! Tracing probes (SDT, the notes of `.note.stapsdt`) in AArch64 code. A probe is a NOP
//! that a tracer puts a breakpoint over, and the breakpoint is only seen when the NOP is
//! run. A patch at an ADRP once displaced the instruction behind it as well and left
//! padding in its place: a probe there would never have been seen again. A patch is one
//! instruction now, with or without a probe behind it. `tracing_probe_e2e` runs a program
//! with such a probe.
//!
//! Static-only: the rewritten files are decoded with capstone.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

/// `adrp x9, <the page this instruction is in>`
const ADRP_X9: u32 = 0x9000_0009;
/// `add x0, x0, #1`
const ADD_X0_1: u32 = 0x9100_0400;

/// A probe note as `<sys/sdt.h>` writes it, for a probe at `probe`.
fn note(probe: u64) -> Vec<u8> {
    let mut desc = Vec::new();
    for field in [probe, 0, 0] {
        desc.extend_from_slice(&field.to_le_bytes());
    }
    desc.extend_from_slice(b"provider\0name\0\0");
    let mut note = Vec::new();
    for word in [8u32, desc.len() as u32, 3] {
        note.extend_from_slice(&word.to_le_bytes());
    }
    note.extend_from_slice(b"stapsdt\0");
    note.extend_from_slice(&desc);
    note.resize(note.len().next_multiple_of(4), 0);
    note
}

/// ```text
/// f: 0x401000  adrp x9, ...
///    0x401004  nop                  the probe
///    0x401008  add x0, x0, #1
///    0x40100c  ret
/// ```
///
/// with the note for the probe in a section called `section`.
fn file_with_a_probe(section: &str) -> Vec<u8> {
    let text = words(&[ADRP_X9, NOP, ADD_X0_1, RET]);
    build_elf_with_section(
        &text,
        TEXT_VA,
        &[Sym::func("f", TEXT_VA, 0x10)],
        section,
        &note(TEXT_VA + 4),
    )
}

fn patched(out: &[u8], va: u64) -> bool {
    decode(&read_va(out, va, 4), va)[0].mnemonic == "b"
}

/// Where the trampoline of the patch at the function start comes back to.
fn returns_to(out: &[u8]) -> Option<u64> {
    assert!(patched(out, TEXT_VA), "the function is instrumented");
    let trampoline = branch_target(&decode(&read_va(out, TEXT_VA, 4), TEXT_VA)[0])?;
    decode(&read_va(out, trampoline, 0x100), trampoline)
        .iter()
        .filter(|i| i.mnemonic == "b")
        .filter_map(branch_target)
        .find(|&target| (TEXT_VA..TEXT_VA + 0x10).contains(&target))
}

#[test]
fn a_probe_is_not_displaced_together_with_the_adrp_in_front_of_it() {
    // The ADRP goes alone: the trampoline comes back to the probe.
    let elf = file_with_a_probe(".note.stapsdt");
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(returns_to(&out), Some(TEXT_VA + 4));
    assert_eq!(read_va(&out, TEXT_VA + 4, 4), words(&[NOP]));

    // And so it does without the note: what is behind an ADRP stays where it is.
    let plain = file_with_a_probe(".note.other");
    let (_, out) = rewrite_bytes(&plain, |_| {}).expect("rewrite");
    assert_eq!(returns_to(&out), Some(TEXT_VA + 4));
    assert_eq!(read_va(&out, TEXT_VA + 4, 4), words(&[NOP]));
}
