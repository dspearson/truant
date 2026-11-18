//! The signal return trampoline of a C library.
//!
//! A signal handler returns into two instructions of the C library, `mov $15, %rax;
//! syscall` (`__restore_rt`), and that return address is how a stack walker knows that
//! the frame above it is a signal frame. A debugger and the unwinder of GCC compare the
//! bytes there with exactly those nine when nothing else tells them: in a stripped file,
//! and with musl, which has no unwind information for the routine.
//!
//! The first of the two instructions is seven bytes long, enough for a patch, and was
//! patched. The handler still returned, but in a stripped static program a debugger no
//! longer saw the signal frame: its backtrace out of a handler had four frames of
//! nonsense where the original had the handler, the signal frame and the interrupted
//! functions.

mod common;

#[allow(unused_imports)]
use common::*;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::process::Command;

/// Waits in a system call of its own, is interrupted by a timer three times, and says
/// so. The handler returns, through the trampoline.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PROGRAM: &str = r#"
#include <signal.h>
#include <stdio.h>
#include <sys/time.h>
#include <unistd.h>

static volatile int alarms;

__attribute__((noinline)) long wait_here(void)
{
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(34L) : "rcx", "r11", "memory"); /* pause */
    return r;
}
__attribute__((noinline)) long middle(long n) { return wait_here() + n; }
__attribute__((noinline)) long outer(long n) { return middle(n) * 2 + 1; }
__attribute__((noinline)) void on_alarm(int sig) { (void)sig; alarms++; }

int main(void)
{
    struct sigaction sa = {0};
    struct itimerval timer = {{0, 20000}, {0, 20000}};
    sa.sa_handler = on_alarm;
    sigaction(SIGALRM, &sa, 0);
    setitimer(ITIMER_REAL, &timer, 0);
    while (alarms < 3)
        outer(1);
    printf("handled %d signals\n", alarms);
    return 0;
}
"#;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const LIBRARIES: [(&str, &str, &[&str]); 2] = [
    ("glibc", "gcc", &["-O1", "-static"]),
    ("musl", "musl-gcc", &["-O1", "-static"]),
];

/// `PROGRAM` linked statically, or `None` when this compiler or its static library is not
/// installed.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn link_statically(dir: &Path, name: &str, cc: &str, flags: &[&str]) -> Option<PathBuf> {
    let c_file = dir.join(format!("{name}.c"));
    let program = dir.join(name);
    std::fs::write(&c_file, PROGRAM).unwrap();
    let linked = Command::new(cc)
        .args(flags)
        .arg("-fasynchronous-unwind-tables")
        .arg("-o")
        .arg(&program)
        .arg(&c_file)
        .output();
    match linked {
        Ok(out) if out.status.success() => Some(program),
        _ => {
            eprintln!("SKIP {name}: {cc} does not link a static program here");
            None
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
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

/// The nine bytes a stack walker looks for.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const RESTORE_RT: [u8; 9] = [0x48, 0xc7, 0xc0, 0x0f, 0x00, 0x00, 0x00, 0x0f, 0x05];

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn the_signal_return_trampoline_keeps_its_bytes() {
    if !require_tools(&["gcc", "strip", "nm"]) {
        return;
    }
    let dir = test_dir();
    for (library, cc, flags) in LIBRARIES {
        let Some(linked) = link_statically(dir.path(), library, cc, flags) else {
            continue;
        };
        let image = std::fs::read(&linked).unwrap();
        let elf = goblin::elf::Elf::parse(&image).unwrap();
        let va = find_symbol_va(&linked, "__restore_rt")
            .unwrap_or_else(|| panic!("{library}: no __restore_rt"));
        let segment = elf
            .program_headers
            .iter()
            .find(|ph| (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&va))
            .expect("the trampoline is in a segment");
        let at = (va - segment.p_vaddr + segment.p_offset) as usize;
        assert_eq!(image[at..at + 9], RESTORE_RT, "{library}: what is there");

        // Stripping leaves the code where it is in the file.
        for original in [stripped(&linked), linked.clone()] {
            let want = run_capture(&original, &[]);
            assert_eq!(
                String::from_utf8_lossy(&want.stdout),
                "handled 3 signals\n",
                "{}: {}",
                original.display(),
                want.describe()
            );
            let rewritten = original.with_extension("rewritten");
            rewrite_coverage(&original, &rewritten);
            assert_same_behaviour(&original, &rewritten, &[]);
            let after = std::fs::read(&rewritten).unwrap();
            assert_eq!(after[at..at + 9], RESTORE_RT, "{}", original.display());
        }
    }
}

/// What a debugger makes of the stack in the signal handler of `program`: one word per
/// frame, `signal` for a frame it knows as a signal frame.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn backtrace_in_the_handler(program: &Path, handler: u64) -> Vec<&'static str> {
    let out = Command::new("gdb")
        .args(["-q", "-batch", "-nx"])
        .args(["-ex", "handle SIGALRM nostop noprint pass"])
        .args(["-ex", &format!("break *0x{handler:x}")])
        .args(["-ex", "run", "-ex", "bt"])
        .arg(program)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("gdb");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|line| line.starts_with('#'))
        .map(|line| {
            if line.contains("<signal handler called>") {
                "signal"
            } else {
                "frame"
            }
        })
        .collect()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_debugger_still_sees_the_signal_frame_of_a_stripped_program() {
    if !require_tools(&["gdb", "musl-gcc", "strip", "nm"]) {
        return;
    }
    let dir = test_dir();
    let (library, cc, flags) = LIBRARIES[1];
    let Some(linked) = link_statically(dir.path(), library, cc, flags) else {
        return;
    };
    let handler = find_symbol_va(&linked, "on_alarm").expect("on_alarm");
    let original = stripped(&linked);
    let want = backtrace_in_the_handler(&original, handler);
    if want.get(1) != Some(&"signal") {
        eprintln!("SKIP: this debugger does not show the signal frame of the original: {want:?}");
        return;
    }
    let rewritten = original.with_extension("rewritten");
    rewrite_coverage(&original, &rewritten);
    assert_eq!(backtrace_in_the_handler(&rewritten, handler), want);
}
