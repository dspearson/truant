//! `--persistent-addr` has to name the first instruction of a function. An address that is
//! not code, or not the start of an instruction, is refused with the reason before anything
//! is written. (The x86-64 ELF and PE cases are in `persistent_e2e.rs` and `pe_hostile.rs`.)
//!
//! Static-only: synthetic Mach-O and AArch64 files; neither runs here.

#[cfg(feature = "aarch64")]
mod aarch64_common;
mod common;

use common::*;
use truant::{RewriteConfig, rewrite};

/// A small function with a conditional branch, so that there are blocks to instrument.
#[cfg(feature = "aarch64")]
fn arm64_text() -> Vec<u8> {
    let words: [u32; 7] = [
        0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
        0x9100_03FD, // mov x29, sp
        0x3400_0060, // cbz w0, .+12
        0x5280_0020, // mov w0, #1
        0xD503_201F, // nop
        0xA8C1_7BFD, // ldp x29, x30, [sp], #16
        0xD65F_03C0, // ret
    ];
    let mut text: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    while text.len() < 0x40 {
        text.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
    }
    text
}

fn x86_64_text() -> Vec<u8> {
    let mut text = vec![
        0x55, // push rbp
        0x48, 0x89, 0xE5, // mov rbp, rsp
        0x31, 0xC0, // xor eax, eax
        0x85, 0xFF, // test edi, edi
        0x74, 0x05, // je +5
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x5D, // pop rbp
        0xC3, // ret
    ];
    text.resize(0x40, 0x90);
    text
}

/// Rewrite `builder`'s file with a persistent entry at `addr(text_va)`.
fn persistent_at(builder: MachoBuilder, addr: impl Fn(u64) -> u64) -> Result<(), String> {
    let text_va = builder.text_va();
    let built = builder.symbol("_main", text_va).build();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let mut config: RewriteConfig = coverage_config(&input, &output);
    config.persistent_addr = Some(addr(text_va));
    let result = rewrite(&config).map(|_| ()).map_err(|e| format!("{e:#}"));
    if result.is_err() {
        assert!(!output.exists(), "a refused rewrite left an output file");
    }
    result
}

/// The persistent entry replaces the first instruction of a function. On arm64 nothing
/// checked the address: one outside `__text` (a typo, an address from another build) was
/// turned into a file offset all the same and whatever was there was overwritten with a
/// branch; one in the middle of an instruction cut it in half.
#[cfg(feature = "aarch64")]
#[test]
fn an_arm64_persistent_address_must_be_an_instruction_in_text() {
    let exe = || MachoBuilder::exe_arm64().text_bytes(&arm64_text());

    // The first instruction of the function, and one further in: fine.
    persistent_at(exe(), |text| text).expect("the start of __text is a valid address");

    for (what, addr) in [
        (
            "below __text",
            Box::new(|text: u64| text - 4) as Box<dyn Fn(u64) -> u64>,
        ),
        ("right behind __text", Box::new(|text: u64| text + 0x40)),
        ("far away", Box::new(|_| 0x10)),
        (
            "at the top of the address space",
            Box::new(|_| u64::MAX - 3),
        ),
    ] {
        let err = persistent_at(exe(), addr).expect_err(what);
        assert!(
            err.contains("--persistent-addr") && err.contains("__text"),
            "{what}: {err}"
        );
    }

    for offset in [1, 2, 3, 6] {
        let err = persistent_at(exe(), |text| text + offset)
            .expect_err("an address inside an instruction");
        assert!(
            err.contains("--persistent-addr") && err.contains("4 bytes"),
            "offset {offset}: {err}"
        );
    }
}

/// The x86-64 path always checked; pinned here so that both architectures stay in step.
#[test]
fn an_x86_64_persistent_address_outside_text_is_refused() {
    let exe = || MachoBuilder::exe_x86_64().text_bytes(&x86_64_text());
    persistent_at(exe(), |text| text).expect("the start of __text is a valid address");
    for addr in [0x10u64, u64::MAX - 3] {
        let err = persistent_at(exe(), |_| addr).expect_err("an address outside __text");
        assert!(
            err.contains("--persistent-addr") && err.contains("__text"),
            "0x{addr:x}: {err}"
        );
    }
}

/// The entry of persistent mode replaces one word in AArch64 code. One that only traps
/// would trap in the added code instead, at an address that whatever handles the trap
/// knows nothing of: such an address is refused, in both formats.
#[cfg(feature = "aarch64")]
#[test]
fn an_aarch64_persistent_address_at_a_trap_is_refused() {
    use aarch64_common::{NOP, RET, Sym, TEXT_VA, build_elf, rewrite_error, words};

    // brk #1, hlt #0, udf #1
    for trap in [0xD420_0020u32, 0xD440_0000, 0x0000_0001] {
        let text = words(&[NOP, RET, trap, RET]);
        let elf = build_elf(
            &text,
            TEXT_VA,
            &[
                Sym::func("start", TEXT_VA, 8),
                Sym::func("second", TEXT_VA + 8, 8),
            ],
        );
        let err = rewrite_error(&elf, |c| c.persistent_addr = Some(TEXT_VA + 8));
        assert!(
            err.contains("--persistent-addr") && err.contains("only traps"),
            "ELF, {trap:#x}: {err}"
        );
        // The word behind it is an instruction like any other.
        aarch64_common::rewrite_bytes(&elf, |c| c.persistent_addr = Some(TEXT_VA + 12))
            .expect("an address behind the trap");

        let mut text = arm64_text();
        text[0x20..0x24].copy_from_slice(&trap.to_le_bytes());
        let exe = || MachoBuilder::exe_arm64().text_bytes(&text);
        let err = persistent_at(exe(), |start| start + 0x20).expect_err("an address at a trap");
        assert!(
            err.contains("--persistent-addr") && err.contains("only traps"),
            "Mach-O, {trap:#x}: {err}"
        );
        // The word in front of it is an instruction like any other.
        persistent_at(exe(), |start| start + 0x1c).expect("an address in front of the trap");
    }
}

/// The bytes of x86 code are not words of AArch64 code: `mov eax, 1` begins with four
/// bytes that would be a `udf` there, and is a place for the entry like any other.
#[test]
fn x86_64_code_is_not_judged_by_the_words_of_another_machine() {
    let mut text = vec![
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x85, 0xFF, // test edi, edi
        0x74, 0x02, // je +2
        0xFF, 0xC0, // inc eax
        0xC3, // ret
    ];
    text.resize(0x40, 0x90);
    let exe = MachoBuilder::exe_x86_64().text_bytes(&text);
    persistent_at(exe, |text| text).expect("the start of a function");
}

/// An AArch64 ELF: the address has to be on a 4-byte boundary there as well.
#[cfg(feature = "aarch64")]
#[test]
fn an_aarch64_elf_persistent_address_must_be_aligned() {
    use aarch64_common::{NOP, RET, Sym, TEXT_VA, build_elf, rewrite_error, words};

    let text = words(&[NOP, NOP, RET, NOP, RET]);
    let elf = build_elf(
        &text,
        TEXT_VA,
        &[
            Sym::func("start", TEXT_VA, 12),
            Sym::func("second", TEXT_VA + 12, 8),
        ],
    );
    for offset in [1, 2, 3, 5] {
        let err = rewrite_error(&elf, |c| c.persistent_addr = Some(TEXT_VA + offset));
        assert!(
            err.contains("--persistent-addr") && err.contains("4 bytes"),
            "offset {offset}: {err}"
        );
    }
    let err = rewrite_error(&elf, |c| c.persistent_addr = Some(TEXT_VA - 4));
    assert!(
        err.contains("--persistent-addr") && err.contains(".text"),
        "below .text: {err}"
    );
}
