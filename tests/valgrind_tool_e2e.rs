//! A tool of Valgrind after a rewrite.
//!
//! A tool of Valgrind (memcheck and the others) is a program of its own, and it carries a
//! little code that it does not run itself: what a signal handler of the program under it
//! returns through, and replacements for a few functions of the dynamic loader (`strlen`
//! and its like, which every program under memcheck is given). The program under Valgrind
//! runs that code where it lies, translated like the rest of its code, and Valgrind lets
//! it go nowhere else in the tool.
//!
//! A patch is a jump to the added code. The program under a rewritten memcheck followed
//! one out of the replacement for `strlen`, into memory that it may not run, and Valgrind
//! stopped it before its first line ("Jump to the invalid address ... Bad permissions for
//! mapped region"). Valgrind fences the code in with a page of invalid instructions on
//! either side; what lies between such fences is left as it is.
//!
//! The test needs Valgrind and is skipped without it.
//!
//! When it fails because the program under the rewritten memcheck is stopped, a crash is
//! recorded on a system that hands crashes to a helper, also under `prlimit --core=1:1`:
//! Valgrind ends with the signal of the program under it and sets its own core limit to
//! zero before, and only a limit of one byte keeps the kernel from starting the helper.

mod common;

#[allow(unused_imports)]
use common::*;

/// A program for memcheck: system calls that block and are interrupted by a signal, with
/// and without restart; a second thread; and two things to report, a read behind a block
/// and blocks that are lost.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PROGRAM: &str = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

static volatile sig_atomic_t ticks;
static void tick(int s) { (void)s; ticks++; }
static int pipes[2];

static void *writer(void *arg)
{
    (void)arg;
    for (int i = 0; i < 20; i++) {
        struct timespec t = { 0, 5 * 1000 * 1000 };
        while (nanosleep(&t, &t) && errno == EINTR) { }
        char c = 'a' + i % 26;
        if (write(pipes[1], &c, 1) != 1) abort();
    }
    close(pipes[1]);
    return 0;
}

static void phase(int restart)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = tick;
    sa.sa_flags = restart ? SA_RESTART : 0;
    sigaction(SIGALRM, &sa, 0);
    if (pipe(pipes)) abort();
    pthread_t t;
    pthread_create(&t, 0, writer, 0);
    long sum = 0, got = 0, interrupted = 0;
    for (;;) {
        char c;
        ssize_t n = read(pipes[0], &c, 1);
        if (n == 1) { sum = sum * 31 + c; got++; }
        else if (n == 0) break;
        else if (errno == EINTR) interrupted++;
        else { perror("read"); exit(1); }
    }
    pthread_join(t, 0);
    close(pipes[0]);
    /* A read that is restarted is never seen to be interrupted. */
    printf("%s: %ld bytes, sum %ld%s\n", restart ? "restarting" : "not restarting", got, sum,
           restart && interrupted ? ", but a read was interrupted" : "");
}

int main(void)
{
    struct itimerval every = { { 0, 2000 }, { 0, 2000 } };
    signal(SIGALRM, tick);
    setitimer(ITIMER_REAL, &every, 0);
    phase(1);
    phase(0);
    struct itimerval off = { { 0, 0 }, { 0, 0 } };
    setitimer(ITIMER_REAL, &off, 0);
    char *p = malloc(16);
    memset(p, 1, 16);
    volatile int behind = p[16];
    (void)behind;
    p = malloc(100);
    p = 0;
    puts("done");
    return 0;
}
"#;

/// Where the tools of the installed Valgrind are.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn tools_of_valgrind() -> Option<std::path::PathBuf> {
    [
        "/usr/libexec/valgrind",
        "/usr/lib/valgrind",
        "/usr/lib/x86_64-linux-gnu/valgrind",
        "/usr/lib64/valgrind",
        "/usr/local/libexec/valgrind",
    ]
    .iter()
    .map(std::path::PathBuf::from)
    .find(|dir| dir.join("memcheck-amd64-linux").is_file())
}

/// The long runs of `ud2` in `bytes`: the fences.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn fences(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    let mut at = 0;
    while at + 1 < bytes.len() {
        let mut end = at;
        while bytes.get(end..end + 2) == Some(&[0x0F, 0x0B]) {
            end += 2;
        }
        if end - at >= 4096 {
            found.push((at, end));
        }
        at = end.max(at + 1);
    }
    found
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_rewritten_memcheck_runs_the_program_under_it() {
    if !require_tools(&["gcc", "valgrind"]) {
        return;
    }
    let Some(tools) = tools_of_valgrind() else {
        eprintln!("SKIP: the tools of Valgrind were not found");
        return;
    };
    let dir = test_dir();
    let program = compile_bin_flags(dir.path(), "under", PROGRAM, &["-g", "-O0", "-pthread"]);

    // A directory like the one of the tools, with a rewritten memcheck in it.
    let private = dir.path().join("tools");
    std::fs::create_dir(&private).unwrap();
    for entry in std::fs::read_dir(&tools).unwrap() {
        let entry = entry.unwrap();
        if entry.file_name() != "memcheck-amd64-linux" {
            std::os::unix::fs::symlink(entry.path(), private.join(entry.file_name())).unwrap();
        }
    }
    let original = tools.join("memcheck-amd64-linux");
    let rewritten = private.join("memcheck-amd64-linux");
    let result = rewrite_coverage(&original, &rewritten);
    assert!(result.blocks_instrumented > 10_000, "{result:?}");

    // What the program prints, and what memcheck says about it.
    let under_memcheck = |tools: &std::path::Path| {
        // (Valgrind writes a core file of its own where it is run when the program
        // under it dies.)
        let run = std::process::Command::new("valgrind")
            .current_dir(dir.path())
            .env("VALGRIND_LIB", tools)
            .args(["--tool=memcheck", "--leak-check=full"])
            .arg(&program)
            .output()
            .expect("run valgrind");
        let report = String::from_utf8_lossy(&run.stderr).into_owned();
        let said: Vec<String> = report
            .lines()
            .filter(|line| {
                [
                    "Invalid",
                    "lost:",
                    "ERROR SUMMARY",
                    "Jump to",
                    "Process terminating",
                ]
                .iter()
                .any(|what| line.contains(what))
            })
            // Without the number of the process in front.
            .map(|line| line.trim_start_matches(|c: char| c == '=' || c.is_ascii_digit()))
            .map(|line| line.trim().to_string())
            .collect();
        (
            run.status.code(),
            String::from_utf8_lossy(&run.stdout).into_owned(),
            said,
            report,
        )
    };
    let (code, printed, said, report) = under_memcheck(&tools);
    assert!(
        code == Some(0)
            && printed.ends_with("done\n")
            && said.iter().any(|line| line.starts_with("Invalid read")),
        "the installed memcheck: {code:?}\n{printed}\n{report}"
    );
    let (new_code, new_printed, new_said, new_report) = under_memcheck(&private);
    assert_eq!(
        (new_code, &new_printed, &new_said),
        (code, &printed, &said),
        "the rewritten memcheck:\n{new_report}"
    );

    // The code that Valgrind keeps for the program under it is what it was.
    let (before, after) = (
        std::fs::read(&original).unwrap(),
        std::fs::read(&rewritten).unwrap(),
    );
    let fences = fences(&before);
    assert_eq!(fences.len(), 2, "the fences of this memcheck: {fences:x?}");
    let kept = fences[0].1..fences[1].0;
    assert!(!kept.is_empty() && kept.len() < 4096, "{kept:x?}");
    assert_eq!(before[kept.clone()], after[kept.clone()]);

    // A hook is a patch as well, and one on the first instruction of that code is refused.
    let elf = goblin::elf::Elf::parse(&before).unwrap();
    let text = elf
        .program_headers
        .iter()
        .find(|ph| ph.is_executable() && ph.file_range().contains(&kept.start))
        .expect("the segment of the code");
    let va = text.p_vaddr + (kept.start as u64 - text.p_offset);
    let hook = format!("[[hook]]\ntarget = \"0x{va:x}\"\nmode = \"pre\"\nshellcode = [0xC3]\n");
    let mut config = coverage_config(&original, &dir.path().join("hooked"));
    config.hooks = Some(write_hooks(dir.path(), "memcheck", &hook));
    let refused = truant::rewrite(&config).expect_err("a hook in the code of the program");
    let message = format!("{refused:#}");
    assert!(message.contains("tool of Valgrind"), "{message}");
}
