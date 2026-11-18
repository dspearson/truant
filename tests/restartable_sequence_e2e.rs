//! Restartable sequences (`rseq(2)`).
//!
//! A restartable sequence is a short stretch of code that the kernel does not let finish
//! when it interrupts the thread inside it: the thread goes on at the abort handler of the
//! sequence instead. Allocators with a cache per CPU (tcmalloc) and librseq are built from
//! such sequences; they update data of the CPU they run on without a lock.
//!
//! The kernel knows a sequence by addresses. A descriptor in the section `__rseq_cs` has
//! its first address, its length and its abort handler, and the kernel asks whether the
//! program counter of the interrupted thread lies between the first two. Three things in
//! the file therefore have to stay exactly where they are:
//!
//! * the sequence. Part of a sequence that runs in a trampoline is not in the sequence for
//!   the kernel: the thread is interrupted there, goes on, and finishes with data of a CPU
//!   that it no longer runs on, or that another thread has changed meanwhile;
//! * the instruction in front of it, which announces the sequence (it stores the address
//!   of the descriptor). The kernel takes the announcement back when it interrupts the
//!   thread outside the sequence, so nothing may run between the two;
//! * the four bytes in front of the abort handler. They are a signature that the kernel
//!   compares before it sends a thread there, and it kills the program when they differ.
//!
//! All three were patched like any other code.

mod common;

#[allow(unused_imports)]
use common::*;

/// A sequence that waits for a signal, twenty times, and says how each time ended. The
/// kernel has to abort it every time: the signal comes while the sequence runs.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const PROGRAM: &str = r#"
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/time.h>

#if defined(__has_include)
#if __has_include(<sys/rseq.h>)
#include <sys/rseq.h>
#define HAVE_RSEQ 1
#endif
#endif

#ifdef HAVE_RSEQ
/* The sequence is announced by the store in front of it, begins at 1 and ends at 2. The
   kernel sends the thread to 4 when it interrupts it in between; the word in front of 4
   is the signature. What the function returns:
     1  the kernel aborted the sequence,
     0  the sequence ran to its end although the signal came while it ran,
     2  the signal had come before the sequence began (the caller tries again). */
int run_sequence(struct rseq *rs, const volatile int *fired, const void *descriptor);
extern const char sequence_descriptor[] __attribute__((visibility("hidden")));
__asm__(
    ".pushsection __rseq_cs, \"aw\"\n"
    ".balign 32\n"
    ".globl sequence_descriptor\n"
    ".hidden sequence_descriptor\n"
    "sequence_descriptor:\n"
    ".long 0, 0\n"
    ".quad 1f, (2f - 1f), 4f\n"
    ".popsection\n"
    ".text\n"
    ".globl run_sequence, sequence_end, sequence_abort\n"
    ".hidden sequence_end, sequence_abort\n"
    ".type run_sequence, %function\n"
    "run_sequence:\n"
#if defined(__x86_64__)
    "    xorl %eax, %eax\n"
    "    movq %rdx, 8(%rdi)\n"
    "1:\n"
    "    cmpl $0, (%rsi)\n"
    "    jne 5f\n"
    "3:\n"
    "    cmpl $0, (%rsi)\n"
    "    je 3b\n"
    "2:\n"
    "sequence_end:\n"
    "    movq $0, 8(%rdi)\n"
    "    ret\n"
    "5:\n"
    "    movq $0, 8(%rdi)\n"
    "    movl $2, %eax\n"
    "    ret\n"
    ".byte 0x0f, 0xb9, 0x3d\n"
    ".long 0x53053053\n"
    "4:\n"
    "sequence_abort:\n"
    "    movl $1, %eax\n"
    "    ret\n"
#else
    "    str x2, [x0, #8]\n"
    "1:\n"
    "    ldr w9, [x1]\n"
    "    cbnz w9, 5f\n"
    "3:\n"
    "    ldr w9, [x1]\n"
    "    cbz w9, 3b\n"
    "2:\n"
    "sequence_end:\n"
    "    str xzr, [x0, #8]\n"
    "    mov w0, #0\n"
    "    ret\n"
    "5:\n"
    "    str xzr, [x0, #8]\n"
    "    mov w0, #2\n"
    "    ret\n"
    ".inst 0xd428bc00\n"
    "4:\n"
    "sequence_abort:\n"
    "    mov w0, #1\n"
    "    ret\n"
#endif
    ".size run_sequence, . - run_sequence\n");

static volatile int fired;
static void on_alarm(int sig) { (void)sig; fired = 1; }

int main(void)
{
    if (__rseq_size == 0) { puts("no restartable sequences here"); return 77; }
    struct rseq *rs = (struct rseq *)((char *)__builtin_thread_pointer() + __rseq_offset);
    struct sigaction sa = {0};
    sa.sa_handler = on_alarm;
    sigaction(SIGALRM, &sa, 0);
    sigset_t alarm;
    sigemptyset(&alarm);
    sigaddset(&alarm, SIGALRM);
    sigprocmask(SIG_UNBLOCK, &alarm, 0);

    int aborted = 0, finished = 0;
    for (int round = 0; round < 20; round++) {
        int how;
        do {
            struct itimerval off = {{0, 0}, {0, 0}}, once = {{0, 0}, {0, 2000}};
            setitimer(ITIMER_REAL, &off, 0);
            fired = 0;
            setitimer(ITIMER_REAL, &once, 0);
            how = run_sequence(rs, &fired, sequence_descriptor);
        } while (how == 2);
        if (how == 1) aborted++; else finished++;
    }
    printf("the kernel aborted the sequence %d times, %d times it ran to its end\n",
           aborted, finished);
    return 0;
}
#else
int main(void) { puts("no restartable sequences here"); return 77; }
#endif
"#;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn the_kernel_still_aborts_a_restartable_sequence() {
    if !require_tools(&["gcc", "nm"]) {
        return;
    }
    let dir = test_dir();
    // The descriptor has its addresses in the file when the program is linked for a fixed
    // address, and gets them through relocations when it is position-independent.
    for (name, flags) in [("fixed", &[][..]), ("pie", &["-fPIE", "-pie"][..])] {
        let original = compile_bin_flags(dir.path(), name, PROGRAM, flags);
        let want = run_capture(&original, &[]);
        if want.code == Some(77) {
            eprintln!(
                "SKIP: the C library registers no restartable sequences here: {}",
                want.describe()
            );
            return;
        }
        assert_eq!(
            String::from_utf8_lossy(&want.stdout),
            "the kernel aborted the sequence 20 times, 0 times it ran to its end\n",
            "{name}: {}",
            want.describe()
        );

        let rewritten = dir.path().join(format!("{name}_rewritten"));
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        // What the kernel knows the sequence by is byte for byte what it was: the
        // instruction that announces it and the sequence itself (the function begins with
        // them), and the signature in front of the abort handler.
        let before = std::fs::read(&original).unwrap();
        let after = std::fs::read(&rewritten).unwrap();
        let elf = goblin::elf::Elf::parse(&before).unwrap();
        let offset_of = |symbol: &str| {
            let va = find_symbol_va(&original, symbol)
                .unwrap_or_else(|| panic!("{name}: no symbol {symbol}"));
            elf.program_headers
                .iter()
                .find(|ph| {
                    ph.p_type == goblin::elf::program_header::PT_LOAD
                        && (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&va)
                })
                .map(|ph| (va - ph.p_vaddr + ph.p_offset) as usize)
                .unwrap_or_else(|| panic!("{name}: {symbol} is in no segment"))
        };
        let (function, end, abort) = (
            offset_of("run_sequence"),
            offset_of("sequence_end"),
            offset_of("sequence_abort"),
        );
        assert_eq!(
            before[function..end],
            after[function..end],
            "{name}: the sequence or the instruction in front of it changed"
        );
        assert_eq!(
            before[abort - 4..abort],
            after[abort - 4..abort],
            "{name}: the signature in front of the abort handler changed"
        );
        // The code behind the sequence is instrumented as any other.
        assert_ne!(
            before[end..end + 4],
            after[end..end + 4],
            "{name}: the code behind the sequence is not instrumented"
        );

        // A hook is a patch as well. One that would take the instruction in front of the
        // sequence with it is refused; the abort handler can have one.
        #[cfg(target_arch = "x86_64")]
        {
            let hook = |target: &str| {
                let text = format!(
                    "[[hook]]\ntarget = \"{target}\"\nmode = \"pre\"\nshellcode = [0xC3]\n"
                );
                let mut config = coverage_config(&original, &dir.path().join("hooked"));
                config.hooks = Some(write_hooks(dir.path(), name, &text));
                truant::rewrite(&config)
            };
            let refused = hook("run_sequence").expect_err("a hook in front of the sequence");
            let message = format!("{refused:#}");
            assert!(
                message.contains("restartable sequence"),
                "{name}: {message}"
            );
            hook("sequence_abort").unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_same_behaviour(&original, &dir.path().join("hooked"), &[]);
        }
    }
}
