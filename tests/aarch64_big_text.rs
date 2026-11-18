//! The analysis of a big AArch64 text.
//!
//! The block finder had capstone decode the whole text in one go, with operand details.
//! Capstone hands back an array of decoded instructions: 240 bytes for each, and about two
//! kilobytes more with the details. The analysis of a program with 19 MB of text (the
//! `cargo` of an AArch64 Rust toolchain) took 12 GB that way, where the same analysis of
//! the x86-64 `cargo` takes half a gigabyte; a library of 143 MB (`libLLVM`) took all the
//! memory of the machine it was tried on, and the machine's other work with it.
//!
//! The text is now decoded piece by piece, and a byte per instruction is kept.
#![cfg(all(feature = "aarch64", target_os = "linux"))]

mod aarch64_common;

use std::os::unix::process::CommandExt;
use std::process::Command;

use aarch64_common::*;

/// Instructions in the text of the test program: 4 MB.
const WORDS: usize = 1 << 20;
/// A function of the test program, in instructions: it ends in a `ret`.
const FUNCTION_WORDS: usize = 256;
/// The address space the analysis gets: 256 MB. It needs less than a fifth of that;
/// decoded in one go, the text alone took eight times as much.
const ADDRESS_SPACE: u64 = 256 << 20;

#[test]
fn a_big_text_is_analysed_in_little_memory() {
    let mut text = vec![NOP; WORDS];
    for last in (FUNCTION_WORDS - 1..WORDS).step_by(FUNCTION_WORDS) {
        text[last] = RET;
    }
    let elf = build_elf(&words(&text), TEXT_VA, &[]);

    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("big");
    std::fs::write(&input, &elf).expect("write the program");

    let mut truant = Command::new(env!("CARGO_BIN_EXE_truant"));
    truant
        .arg("--dry-run")
        .arg(&input)
        .arg("-o")
        .arg(dir.path().join("big.out"));
    // SAFETY: between fork and exec only `setrlimit` is called, which is async-signal-safe.
    unsafe {
        truant.pre_exec(|| {
            let limit = libc::rlimit {
                rlim_cur: ADDRESS_SPACE,
                rlim_max: ADDRESS_SPACE,
            };
            if libc::setrlimit(libc::RLIMIT_AS, &limit) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let out = truant.output().expect("run truant");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "the analysis of {} MB of text did not fit into {} MB of address space:\n{stderr}",
        (WORDS * 4) >> 20,
        ADDRESS_SPACE >> 20
    );
    // A block for every function: its first instruction.
    let blocks = WORDS / FUNCTION_WORDS;
    assert!(
        stdout.contains(&format!("dry run: {blocks} basic blocks detected")),
        "{stdout}\n{stderr}"
    );
}
