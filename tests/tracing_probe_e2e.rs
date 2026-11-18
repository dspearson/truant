//! Tracing probes (SDT, also called USDT).
//!
//! A probe is a NOP in the code and a note in the section `.note.stapsdt` that says where
//! the NOP is. The C library has them (`libc:setjmp`, `libc:memory_heap_more`), and so do
//! the C++ runtime, Python, the JVM, QEMU and the databases. `perf`, bpftrace and
//! SystemTap read the notes and, while somebody traces the program, the kernel puts a
//! breakpoint over the NOP in the running process.
//!
//! The rewrite took such a NOP for an instruction like any other:
//!
//! * x86-64: a patch is a jump of five bytes. A NOP one to four bytes behind the start of
//!   a block became part of the address in that jump, and the breakpoint of a tracer,
//!   written there, sends the jump somewhere else. Four of the 77 probes of the C library
//!   were of that kind, `libc:cond_broadcast` among them;
//! * AArch64: a patch at an ADRP displaces the instruction behind it as well. A probe
//!   there was run in the trampoline, the breakpoint went over padding that is never run,
//!   and the probe was never seen.
//!
//! Tracing needs privileges, so the test does what the kernel does to a traced process by
//! hand: it writes the breakpoint over the probe in a copy of the file, and the program
//! itself counts how often the breakpoint is hit.

mod common;

#[allow(unused_imports)]
use common::*;

/// A function with a probe as `<sys/sdt.h>` makes them, called a thousand times. The
/// handler does what a tracer does when the breakpoint is hit: it notes the hit and lets
/// the program go on behind the NOP that the breakpoint stands for.
///
/// On x86-64 the probe is the fifth byte of the function, as in `pthread_cond_broadcast`
/// of the C library (three pushes of four bytes, then the NOP): the block ends behind the
/// NOP, is just long enough for a patch, and the NOP is the last byte of it.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const PROGRAM: &str = r#"
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <ucontext.h>

long probed(long n);
__asm__(
    ".text\n"
    ".globl probed\n"
    ".type probed, %function\n"
    "probed:\n"
#if defined(__x86_64__)
    "    push %r12\n"
    "    push %r13\n"
    "990: nop\n"
    "    leaq 1(%rdi,%rdi,2), %rax\n"
    "    pop %r13\n"
    "    pop %r12\n"
    "    ret\n"
#else
    "    adrp x9, probed\n"
    "990: nop\n"
    "    add x0, x0, x0, lsl #1\n"
    "    add x0, x0, #1\n"
    "    ret\n"
#endif
    ".size probed, . - probed\n"
    ".pushsection .note.stapsdt, \"\", %note\n"
    ".balign 4\n"
    ".4byte 992f - 991f, 994f - 993f, 3\n"
    "991: .asciz \"stapsdt\"\n"
    "992: .balign 4\n"
    "993: .8byte 990b\n"
    "    .8byte _.stapsdt.base\n"
    "    .8byte 0\n"
    "    .asciz \"truant\"\n"
    "    .asciz \"probed\"\n"
    "    .asciz \"\"\n"
    "994: .balign 4\n"
    ".popsection\n"
    ".pushsection .stapsdt.base, \"aG\", %progbits, .stapsdt.base, comdat\n"
    ".weak _.stapsdt.base\n"
    ".hidden _.stapsdt.base\n"
    "_.stapsdt.base: .space 1\n"
    ".size _.stapsdt.base, 1\n"
    ".popsection\n");

static volatile int hits;

static void on_breakpoint(int sig, siginfo_t *info, void *context)
{
    (void)sig;
    (void)info;
    hits++;
#if defined(__aarch64__)
    ((ucontext_t *)context)->uc_mcontext.pc += 4;
#else
    (void)context; /* the program counter is behind an int3 already */
#endif
}

int main(void)
{
    struct sigaction sa = {0};
    sa.sa_sigaction = on_breakpoint;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGTRAP, &sa, 0);
    long sum = 0;
    for (long i = 0; i < 1000; i++)
        sum += probed(i);
    printf("sum %ld, the probe was hit %d times\n", sum, hits);
    return 0;
}
"#;

/// The file offset of the first probe that the notes of `file` name: what a tracer reads.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn probe_offset(file: &[u8]) -> usize {
    use goblin::elf::program_header::PT_LOAD;
    let elf = goblin::elf::Elf::parse(file).unwrap();
    let notes = elf
        .section_headers
        .iter()
        .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(".note.stapsdt"))
        .expect("the program has a probe note");
    let note = &file[notes.sh_offset as usize..][..notes.sh_size as usize];
    let word = |at: usize| u32::from_le_bytes(note[at..at + 4].try_into().unwrap()) as usize;
    assert_eq!((word(8), &note[12..20]), (3, &b"stapsdt\0"[..]));
    let desc = 12 + word(0).next_multiple_of(4);
    let probe = u64::from_le_bytes(note[desc..desc + 8].try_into().unwrap());
    elf.program_headers
        .iter()
        .find(|ph| ph.p_type == PT_LOAD && (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&probe))
        .map(|ph| (probe - ph.p_vaddr + ph.p_offset) as usize)
        .expect("the probe is in a segment")
}

/// The NOP of a probe, and the breakpoint that the kernel writes over it.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PROBE: (&[u8], &[u8]) = (&[0x90], &[0xCC]);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const PROBE: (&[u8], &[u8]) = (&[0x1F, 0x20, 0x03, 0xD5], &[0xA0, 0x00, 0x20, 0xD4]);

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_tracing_probe_can_still_be_traced() {
    use std::os::unix::fs::PermissionsExt;

    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let (nop, breakpoint) = PROBE;
    // A copy of `file` as a traced process has it in memory.
    let traced = |file: &std::path::Path| {
        let mut image = std::fs::read(file).unwrap();
        let at = probe_offset(&image);
        image[at..at + breakpoint.len()].copy_from_slice(breakpoint);
        let copy = file.with_extension("traced");
        std::fs::write(&copy, image).unwrap();
        std::fs::set_permissions(&copy, std::fs::Permissions::from_mode(0o755)).unwrap();
        copy
    };

    for (name, flags) in [("fixed", &[][..]), ("pie", &["-fPIE", "-pie"][..])] {
        let original = compile_bin_flags(dir.path(), name, PROGRAM, flags);
        let want = run_capture(&traced(&original), &[]);
        assert_eq!(
            String::from_utf8_lossy(&want.stdout),
            "sum 1499500, the probe was hit 1000 times\n",
            "{name}: {}",
            want.describe()
        );

        let rewritten = dir.path().join(format!("{name}_rewritten"));
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);
        assert_same_behaviour(&traced(&original), &traced(&rewritten), &[]);

        // The probe is the NOP it was, where the note says it is.
        let image = std::fs::read(&rewritten).unwrap();
        let at = probe_offset(&image);
        assert_eq!(&image[at..at + nop.len()], nop, "{name}");
    }
}
