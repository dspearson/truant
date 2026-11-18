//! Thread cancellation through a rewritten C library.
//!
//! A thread that is cancelled while it sleeps in a system call has to be woken up, and
//! one that is cancelled just before it makes the call must not go to sleep. musl and
//! glibc (2.41 and later) make one case of the two: every cancellable call goes through
//! one small routine that looks at the cancellation flag of the thread and then makes the
//! system call, and the handler of the signal that carries a cancellation request asks
//! whether the interrupted thread is in that routine. If it is, the thread is cancelled
//! there and then.
//!
//! The rewrite patched the routine like any other code, in a statically linked program
//! and in the C library itself. The instructions that ran in a trampoline were not in the
//! routine for the handler. A request that arrived while a thread was there, with the
//! flag already looked at, was not acted on: the thread made its system call and slept,
//! for good when nothing else woke it. To a fuzzer that is a hang which the original
//! program does not have.

mod common;

#[allow(unused_imports)]
use common::*;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::process::Command;

/// A thread calls `read()` on a pipe that nobody writes to, and the main thread cancels
/// it, once for every instruction between the call of `read()` and the system call: the
/// reader single-steps itself, stops after that many instructions, is cancelled at
/// exactly that point and goes on. A request that is not acted on leaves the reader
/// asleep in its `read()`; the main thread notices after a while and gives it a byte.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const EVERY_POINT: &str = r#"
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

static int fds[2];
static _Atomic long steps_left, steps_taken;
static _Atomic int counting, stopped, go_on;

static void on_step(int sig, siginfo_t *info, void *context)
{
    ucontext_t *uc = context;
    (void)sig;
    (void)info;
    if (atomic_load(&counting)) {
        atomic_fetch_add(&steps_taken, 1);
        return;
    }
    if (atomic_fetch_sub(&steps_left, 1) > 1)
        return;
    uc->uc_mcontext.gregs[REG_EFL] &= ~0x100L; /* no more steps */
    atomic_store(&stopped, 1);
    while (!atomic_load(&go_on))
        ;
}

/* The handler is installed without the C library: the signal that carries a cancellation
   request has to wait until this handler has returned, so that it finds the reader where
   it stopped, and the C library does not let a program block that signal. */
__asm__(".text\n"
        ".type step_restorer, @function\n"
        "step_restorer:\n"
        "    mov $15, %eax\n"
        "    syscall\n"
        ".size step_restorer, . - step_restorer\n");
extern void step_restorer(void);

static void install_step_handler(void)
{
    struct {
        void (*handler)(int, siginfo_t *, void *);
        unsigned long flags;
        void (*restorer)(void);
        unsigned long mask;
    } action = {on_step, SA_SIGINFO | 0x04000000UL /* SA_RESTORER */, step_restorer,
                7UL << 31 /* signals 32, 33 and 34 */};
    syscall(SYS_rt_sigaction, SIGTRAP, &action, 0, 8);
}

static void *reader(void *arg)
{
    char c;
    (void)arg;
    __asm__ volatile("pushfq\n orq $0x100, (%rsp)\n popfq"); /* one instruction at a time */
    read(fds[0], &c, 1);
    __asm__ volatile("pushfq\n andq $~0x100, (%rsp)\n popfq");
    return 0;
}

static void *finish(pthread_t thread)
{
    struct timespec until;
    void *how;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_nsec += 300000000;
    if (until.tv_nsec >= 1000000000) {
        until.tv_sec++;
        until.tv_nsec -= 1000000000;
    }
    if (pthread_timedjoin_np(thread, &how, &until) == 0)
        return how;
    if (write(fds[1], "x", 1) != 1)
        _exit(3);
    pthread_join(thread, &how);
    return how;
}

int main(void)
{
    pthread_t thread;
    long points, lost = 0, last = -1;
    if (pipe(fds))
        return 2;
    install_step_handler();

    /* How many instructions are there before the system call? Count until the reader
       makes no more steps: it sleeps in the system call then. */
    atomic_store(&counting, 1);
    pthread_create(&thread, 0, reader, 0);
    for (;;) {
        long now;
        usleep(20000);
        now = atomic_load(&steps_taken);
        if (now == last)
            break;
        last = now;
    }
    points = last;
    finish(thread);
    atomic_store(&counting, 0);
    if (points < 10) {
        printf("single-stepping does not work here (%ld steps)\n", points);
        return 77;
    }

    for (long at = 1; at <= points; at++) {
        atomic_store(&steps_left, at);
        atomic_store(&stopped, 0);
        atomic_store(&go_on, 0);
        pthread_create(&thread, 0, reader, 0);
        while (!atomic_load(&stopped))
            ;
        pthread_cancel(thread);
        atomic_store(&go_on, 1);
        if (finish(thread) != PTHREAD_CANCELED)
            lost++;
    }
    printf("a cancellation request was lost at %ld of the points before the system call\n", lost);
    return 0;
}
"#;

/// Threads that sleep in `read()` are cancelled, right away and after a moment.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const CANCEL: &str = r#"
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>

static int fds[2];

static void *reader(void *arg)
{
    char c;
    (void)arg;
    for (;;)
        read(fds[0], &c, 1);
    return 0;
}

int main(void)
{
    int cancelled = 0;
    if (pipe(fds))
        return 2;
    for (int i = 0; i < 100; i++) {
        pthread_t thread;
        void *how;
        pthread_create(&thread, 0, reader, 0);
        if (i & 1)
            usleep(200);
        pthread_cancel(thread);
        pthread_join(thread, &how);
        cancelled += how == PTHREAD_CANCELED;
    }
    printf("cancelled %d of 100\n", cancelled);
    return 0;
}
"#;

/// The C libraries a program can be linked with statically here: a name, the compiler
/// and its flags.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const LIBRARIES: [(&str, &str, &[&str]); 2] = [
    ("glibc", "gcc", &["-O1", "-static", "-pthread"]),
    ("musl", "musl-gcc", &["-O1", "-static"]),
];

/// `source` as a statically linked program, or `None` when this compiler or its static
/// library is not installed.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn link_statically(
    dir: &Path,
    name: &str,
    source: &str,
    cc: &str,
    flags: &[&str],
) -> Option<PathBuf> {
    let c_file = dir.join(format!("{name}.c"));
    let program = dir.join(name);
    std::fs::write(&c_file, source).unwrap();
    let linked = Command::new(cc)
        .args(flags)
        .arg("-o")
        .arg(&program)
        .arg(&c_file)
        .output();
    match linked {
        Ok(out) if out.status.success() => Some(program),
        Ok(out) => {
            let said = String::from_utf8_lossy(&out.stderr);
            eprintln!(
                "SKIP {name}: {cc} does not link it statically: {}",
                said.lines().last().unwrap_or("")
            );
            None
        }
        Err(e) => {
            eprintln!("SKIP {name}: {cc}: {e}");
            None
        }
    }
}

/// `program` without its symbols, as most programs are when they reach a rewriter.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn stripped(program: &Path) -> PathBuf {
    let copy = program.with_extension("stripped");
    let status = Command::new("strip")
        .arg("-o")
        .arg(&copy)
        .arg(program)
        .status()
        .expect("strip");
    assert!(status.success(), "strip {}", program.display());
    copy
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_cancellation_request_is_lost_nowhere_on_the_way_into_a_system_call() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    let dir = test_dir();
    for (library, cc, flags) in LIBRARIES {
        let Some(linked) = link_statically(dir.path(), library, EVERY_POINT, cc, flags) else {
            continue;
        };
        for original in [stripped(&linked), linked] {
            let want = run_capture(&original, &[]);
            if want.code == Some(77) {
                eprintln!("SKIP {library}: {}", want.describe());
                return;
            }
            assert_eq!(
                String::from_utf8_lossy(&want.stdout),
                "a cancellation request was lost at 0 of the points before the system call\n",
                "{}: {}",
                original.display(),
                want.describe()
            );
            let rewritten = original.with_extension("rewritten");
            rewrite_coverage(&original, &rewritten);
            assert_same_behaviour(&original, &rewritten, &[]);
        }
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn the_cancellable_system_call_of_the_c_library_stays_where_it_is() {
    if !require_tools(&["gcc", "strip", "nm"]) {
        return;
    }
    let dir = test_dir();
    for (library, cc, flags) in LIBRARIES {
        let Some(linked) = link_statically(dir.path(), library, CANCEL, cc, flags) else {
            continue;
        };
        // The routine lies between two symbols of the library (glibc before 2.41 has no
        // such routine and no such symbols).
        let marks = [
            ("__cp_begin", "__cp_end"),
            ("__syscall_cancel_arch_start", "__syscall_cancel_arch_end"),
        ]
        .into_iter()
        .find_map(|(start, end)| {
            Some((
                find_symbol_va(&linked, start)?,
                find_symbol_va(&linked, end)?,
            ))
        });
        let image = std::fs::read(&linked).unwrap();
        let elf = goblin::elf::Elf::parse(&image).unwrap();
        let routine = marks.map(|(start, end)| {
            let segment = elf
                .program_headers
                .iter()
                .find(|ph| (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&start))
                .expect("the routine is in a segment");
            let offset = (start - segment.p_vaddr + segment.p_offset) as usize;
            offset..offset + (end - start) as usize
        });
        if routine.is_none() {
            eprintln!("{library}: no cancellable system call of this kind");
        }

        // With its symbols the routine is known by them, without by its shape. Stripping
        // leaves the code where it is in the file.
        for original in [stripped(&linked), linked.clone()] {
            let rewritten = original.with_extension("rewritten");
            rewrite_coverage(&original, &rewritten);
            assert_same_behaviour(&original, &rewritten, &[]);
            if let Some(routine) = routine.clone() {
                let before = std::fs::read(&original).unwrap();
                let after = std::fs::read(&rewritten).unwrap();
                assert_eq!(
                    before[routine.clone()],
                    after[routine],
                    "{}: the routine was patched",
                    original.display()
                );
            }
        }
    }
}
