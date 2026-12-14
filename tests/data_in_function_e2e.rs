//! Data inside a function, which the code jumps over.
//!
//! The patches of a rewrite go where the linear sweep of the text has the start of a
//! block. The sweep decodes every byte, so a byte of data inside a function is decoded
//! with the code, and what follows it is decoded out of step until the sweep happens to
//! meet the real instructions again. Out of step, an instruction of the sweep can begin
//! in the middle of a real one, and a block can begin behind it. A patch there overwrites
//! a part of an instruction that runs: in the program below, the number that a `mov`
//! loads.
//!
//! The finished plan is looked at a second time: the code is followed from its entries,
//! and a patch that does not agree with where the instructions of the code begin and end
//! is withdrawn.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use std::process::Command;

use common::*;

/// `weigh` has one byte of data behind its first jump. Decoded from that byte, the
/// sweep has `mov eax, imm32` (the byte and the three `nop`s and the first byte of the
/// next instruction), then `ret` (the `0xc3` that the real `mov ecx, 0xc3` loads), and
/// behind that `ret` a block begins: in the middle of the `mov`.
const PROGRAM: &str = r#"
#include <stdio.h>

long weigh(long with);

__asm__(
    ".text\n"
    ".globl weigh\n"
    ".type weigh, @function\n"
    "weigh:\n"
    "    .cfi_startproc\n"
    "    jmp 1f\n"
    "    .byte 0xb8\n"
    "1:  nop\n"
    "    nop\n"
    "    nop\n"
    "    movl $0xc3, %ecx\n"
    "    movl $0x11223344, %edx\n"
    "    leaq (%rcx,%rdx), %rax\n"
    "    addq %rdi, %rax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    ".size weigh, .-weigh\n"
);

int main(int argc, char **argv)
{
    (void)argv;
    printf("%lx %lx\n", weigh(argc), weigh(0x1000));
    return 0;
}
"#;

#[test]
fn a_patch_that_would_cut_an_instruction_is_withdrawn() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for flags in [&["-O1"][..], &["-O1", "-no-pie"], &["-O1", "-static"]] {
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "weigh", PROGRAM, flags);
        let want = run_capture(&original, &[]);
        assert_eq!(
            String::from_utf8_lossy(&want.stdout),
            "11223408 11224407\n",
            "{flags:?}: {}",
            want.describe()
        );
        let rewritten = dir.path().join("weigh.cov");
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        // The rewrite says that it withdrew a patch, and why.
        let out = Command::new(env!("CARGO_BIN_EXE_truant"))
            .arg("--dry-run")
            .arg("-o")
            .arg("/dev/null")
            .arg(&original)
            .env("NO_COLOR", "1")
            .output()
            .expect("run truant");
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{flags:?}: {said}");
        assert!(
            said.contains("patch(es) withdrawn") && said.contains("inside an instruction"),
            "{flags:?}: {said}"
        );
    }
}
