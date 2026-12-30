//! The hook sweeps of the nightly checks, checked themselves.
//!
//! `tools/audit/checks/run-sweeps.sh` puts a hook that does nothing into the functions of
//! `ls` and of `sort`, one function at a time, in the three kinds of hook and without and
//! with coverage, and compares what each hooked program does with what the original does.
//! `tools/audit/nightly.sh` runs it as one of its checks.
//!
//! Three things went wrong with it where it first ran outside the machine it was written
//! on, and none of them showed as a failure:
//!
//! * On Ubuntu 26.04 `ls` and `sort` are two names of one program that is all of the
//!   coreutils, with 23,794 functions where the `ls` of GNU has 339. The sweep of every
//!   function did not end in the two hours that a job has. A sweep takes a number of
//!   functions now (`sweep_funcs.py`): all of a small program, and of a large one first
//!   those that run for the command, which callgrind tells.
//! * A sweep that went down with an error of its own counted no difference, and the check
//!   passed.
//! * A rewriter that went down was counted with the hooks that are refused with a reason,
//!   which are no failure.
//!
//! The tests put stand-ins in the place of truant and of Valgrind, so that they say what
//! the tests need them to say; one test runs the sweep with the build under test.

#![cfg(target_os = "linux")]

mod common;

use common::*;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;

fn checks() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/audit/checks")
}

/// The full path of a program of the `PATH`.
fn found(tool: &str) -> PathBuf {
    std::env::split_paths(&std::env::var_os("PATH").expect("a PATH"))
        .map(|dir| dir.join(tool))
        .find(|path| path.is_file())
        .unwrap_or_else(|| panic!("{tool} is not installed"))
}

/// A script in `dir` that can be started.
fn script(dir: &Path, name: &str, text: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{text}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// A program for the place of truant, which is called as `INPUT -o OUTPUT ...`.
fn stand_in(dir: &Path, name: &str) -> PathBuf {
    let text = match name {
        // The rewrite changes nothing.
        "copies" => r#"cp "$1" "$3""#,
        // The rewritten program does something else.
        "breaks" => r#"printf '#!/bin/sh\necho something else\n' > "$3"; chmod +x "$3""#,
        // The hook is refused, with a reason.
        "refuses" => r#"echo "Error: the hook cannot be placed here" >&2; exit 1"#,
        // The rewriter goes down.
        "goes-down" => {
            r#"echo "thread 'main' panicked at src/somewhere.rs:1:2:" >&2
echo "the reason of the panic" >&2
exit 101"#
        }
        // It says that all is well and writes nothing.
        "says-yes" => "exit 0",
        // It does not end.
        "never-ends" => "exec sleep 30",
        other => panic!("no stand-in {other}"),
    };
    script(dir, name, text)
}

/// A list of `count` functions as `fde_funcs.py` writes it, 16 bytes apart from 0x1000 on.
fn a_list(dir: &Path, count: u64) -> PathBuf {
    let text: String = (0..count)
        .map(|i| format!("{:x} fde_{i}\n", 0x1000 + 16 * i))
        .collect();
    let path = dir.join("functions");
    std::fs::write(&path, text).unwrap();
    path
}

/// What `sweep_funcs.py` takes of the functions in `list` for a sweep of at most `max`
/// with the number `seed`: the addresses, and the line that says what was taken.
/// `path` is the `PATH` it runs with (where it finds Valgrind, or not).
fn taken(
    list: &Path,
    max: u32,
    seed: u32,
    binary: &Path,
    arguments: &[&str],
    path: &OsStr,
) -> (Vec<u64>, String) {
    let out = Command::new(found("python3"))
        .arg("-I")
        .arg(checks().join("sweep_funcs.py"))
        .arg(list)
        .args([max.to_string(), seed.to_string()])
        .arg(binary)
        .args(arguments)
        .env("PATH", path)
        .output()
        .expect("python3");
    let said = String::from_utf8_lossy(&out.stderr).trim().to_string();
    assert!(out.status.success(), "{said}");
    let addresses = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|line| {
            let address = line.split(' ').next().unwrap();
            u64::from_str_radix(address, 16).unwrap_or_else(|_| panic!("a line `{line}`"))
        })
        .collect();
    (addresses, said)
}

/// The functions of `binary`, as `fde_funcs.py` lists them, in a file beside it.
fn listed(binary: &Path) -> PathBuf {
    let out = Command::new("python3")
        .arg("-I")
        .arg(checks().join("fde_funcs.py"))
        .arg(binary)
        .output()
        .expect("python3");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let path = binary.with_extension("functions");
    std::fs::write(&path, out.stdout).unwrap();
    path
}

/// A `PATH` that has `dir` in front of what the test runs with.
fn in_front(dir: &Path) -> OsString {
    let mut dirs = vec![dir.to_path_buf()];
    dirs.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap()));
    std::env::join_paths(dirs).unwrap()
}

/// A program with two functions that run and ten that never do.
const USED_AND_NOT: &str = r#"
#include <stdio.h>
#define NEVER(n) __attribute__((noinline)) int never_##n(int x) { return x * n - 7; }
NEVER(1) NEVER(2) NEVER(3) NEVER(4) NEVER(5) NEVER(6) NEVER(7) NEVER(8) NEVER(9) NEVER(10)
__attribute__((noinline)) int used_one(int x) { return x * 3 + 1; }
__attribute__((noinline)) int used_two(int x) { return used_one(x) ^ 5; }
int main(int argc, char **argv) {
    volatile int a = argc;
    (void)argv;
    if (a > 7)
        return never_1(a) + never_2(a) + never_3(a) + never_4(a) + never_5(a) + never_6(a)
            + never_7(a) + never_8(a) + never_9(a) + never_10(a);
    printf("%d\n", used_two(a));
    return 0;
}
"#;

#[test]
fn a_program_with_few_functions_gets_a_hook_in_every_one() {
    if !require_tools(&["python3"]) {
        return;
    }
    let dir = test_dir();
    let list = a_list(dir.path(), 5);
    let nowhere = dir.path().join("ls");
    let nothing = dir.path().join("empty");
    std::fs::create_dir(&nothing).unwrap();
    for max in [0, 5, 600] {
        let (addresses, said) = taken(&list, max, 1, &nowhere, &[], nothing.as_os_str());
        assert_eq!(
            addresses,
            [0x1000, 0x1010, 0x1020, 0x1030, 0x1040],
            "at most {max}"
        );
        assert_eq!(
            said, "ls: a hook on every one of its 5 functions",
            "at most {max}"
        );
    }
}

#[test]
fn of_a_large_program_the_number_picks_the_functions() {
    if !require_tools(&["python3"]) {
        return;
    }
    let dir = test_dir();
    let list = a_list(dir.path(), 100);
    let nowhere = dir.path().join("ls");
    // A PATH without Valgrind: which functions run is not known.
    let nothing = dir.path().join("empty");
    std::fs::create_dir(&nothing).unwrap();
    let pick = |seed| taken(&list, 10, seed, &nowhere, &[], nothing.as_os_str());
    let (first, said) = pick(1);
    assert_eq!(first.len(), 10, "{first:x?}");
    assert!(first.is_sorted(), "{first:x?}");
    assert!(
        first
            .iter()
            .all(|a| (0x1000..0x1640).contains(a) && a % 16 == 0),
        "{first:x?}"
    );
    assert_eq!(
        said,
        "ls: a hook on 10 of its 100 functions: picked by the number 1 (Valgrind is not \
         installed: which of them run is not known)"
    );
    // The same number gives the same functions, and other numbers give others.
    assert_eq!(pick(1).0, first);
    assert!(
        (2..6).any(|seed| pick(seed).0 != first),
        "five numbers pick the same ten functions of a hundred"
    );
}

#[test]
fn the_functions_that_run_are_taken_first() {
    if !require_tools(&["python3"]) {
        return;
    }
    let dir = test_dir();
    let list = a_list(dir.path(), 100);
    let program = dir.path().join("ls");
    std::fs::write(&program, "a program").unwrap();
    // What callgrind writes: two functions of the program (one of them at a second level
    // of a recursion), one of another file at an address that the program has as well,
    // and one that is no function of the list.
    let tools = dir.path().join("tools");
    std::fs::create_dir(&tools).unwrap();
    script(
        &tools,
        "valgrind",
        &format!(
            r#"for a in "$@"; do case "$a" in --callgrind-out-file=*) out="${{a#--callgrind-out-file=}}";; esac; done
cat > "$out" <<'END'
version: 1
ob=/usr/lib/another.so
fn=0x0000000000001100
ob={program}
fn=0x0000000000001280
fn=0x0000000000001500'2
fn=0x0000000000001288
END"#,
            program = program.display()
        ),
    );
    let path = in_front(&tools);
    let (two, said) = taken(&list, 2, 1, &program, &["-la"], &path);
    assert_eq!(two, [0x1280, 0x1500], "{said}");
    assert_eq!(
        said,
        "ls: a hook on 2 of its 100 functions: 2 of the 2 that run for this command and 0 \
         others, picked by the number 1"
    );
    let (ten, said) = taken(&list, 10, 1, &program, &["-la"], &path);
    assert_eq!(ten.len(), 10, "{ten:x?}");
    assert!(ten.contains(&0x1280) && ten.contains(&0x1500), "{ten:x?}");
    assert!(
        said.ends_with("2 of the 2 that run for this command and 8 others, picked by the number 1"),
        "{said}"
    );
    // Fewer than run: some of those, and no other.
    let (one, said) = taken(&list, 1, 1, &program, &["-la"], &path);
    assert!(one == [0x1280] || one == [0x1500], "{one:x?}");
    assert!(
        said.ends_with("1 of the 2 that run for this command and 0 others, picked by the number 1"),
        "{said}"
    );
}

#[test]
fn a_function_that_callgrind_calls_by_its_name_is_found() {
    if !require_tools(&["python3", "gcc", "readelf", "nm"]) {
        return;
    }
    let dir = test_dir();
    let program = compile_bin_flags(dir.path(), "named", USED_AND_NOT, &["-O1"]);
    let list = listed(&program);
    let used = find_symbol_va(&program, "used_two").expect("used_two");
    let tools = dir.path().join("tools");
    std::fs::create_dir(&tools).unwrap();
    script(
        &tools,
        "valgrind",
        &format!(
            r#"for a in "$@"; do case "$a" in --callgrind-out-file=*) out="${{a#--callgrind-out-file=}}";; esac; done
printf 'ob=%s\nfn=used_two\n' '{program}' > "$out""#,
            program = program.display()
        ),
    );
    let (one, said) = taken(&list, 1, 1, &program, &[], &in_front(&tools));
    assert_eq!(one, [used], "{said}");
}

/// With the Valgrind that is installed: the functions of a program that run are the ones
/// that callgrind names, by their names where the program has them and by their
/// addresses where it has none.
#[test]
fn callgrind_says_which_functions_run() {
    if !require_tools(&["python3", "gcc", "readelf", "nm", "strip", "valgrind"]) {
        return;
    }
    let dir = test_dir();
    let with_names = compile_bin_flags(dir.path(), "used", USED_AND_NOT, &["-O1"]);
    let list = listed(&with_names);
    let address = |name: &str| find_symbol_va(&with_names, name).expect(name);
    let path = std::env::var_os("PATH").unwrap();
    for program in [with_names.clone(), without_names(&with_names)] {
        // How many run is in the line; exactly so many are asked for then.
        let (_, said) = taken(&list, 1, 1, &program, &[], &path);
        let run: u32 = said
            .split(" of the ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next()?.parse().ok())
            .unwrap_or_else(|| panic!("how many functions run: {said}"));
        let (those, said) = taken(&list, run, 1, &program, &[], &path);
        for used in ["main", "used_one", "used_two"] {
            assert!(
                those.contains(&address(used)),
                "{}: {used} runs and is not taken: {those:x?}\n{said}",
                program.display()
            );
        }
        for never in (1..=10).map(|n| format!("never_{n}")) {
            assert!(
                !those.contains(&address(&never)),
                "{}: {never} is taken with those that run\n{said}",
                program.display()
            );
        }
    }
}

/// A program that prints a line and ends.
const AS_EVER: &str = "#include <stdio.h>\nint main(void) { puts(\"as ever\"); return 0; }\n";

/// What `sweep.py` says about a hook in each of two functions of a small program, with
/// `rewriter` in the place of truant: its lines.
fn sweep(rewriter: &Path, dir: &Path, more: &[(&str, &str)]) -> Vec<String> {
    sweep_of(AS_EVER, rewriter, dir, more)
}

/// [`sweep`] of the program that `source` is.
fn sweep_of(source: &str, rewriter: &Path, dir: &Path, more: &[(&str, &str)]) -> Vec<String> {
    let program = compile_bin(dir, "swept", source);
    sweep_of_file(&program, rewriter, dir, more)
}

/// [`sweep`] of the file `program`.
fn sweep_of_file(
    program: &Path,
    rewriter: &Path,
    dir: &Path,
    more: &[(&str, &str)],
) -> Vec<String> {
    let list = a_list(dir, 2);
    let out = Command::new("python3")
        .arg("-I")
        .arg(checks().join("sweep.py"))
        .arg(program)
        .arg(&list)
        .env("TRUANT_BIN", rewriter)
        .env("SWEEP_WORK", dir.join("runs"))
        .env("HOOK_MODE", "pre")
        .envs(more.iter().copied())
        .output()
        .expect("python3");
    // What it says in the end when it stops is on stderr, as the driver reads it.
    let lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .chain(String::from_utf8_lossy(&out.stderr).lines())
        .map(str::to_string)
        .collect();
    assert!(!lines.is_empty(), "the sweep says nothing");
    lines
}

/// The lines of a sweep that begin with `kind`.
fn of_kind<'a>(lines: &'a [String], kind: &str) -> Vec<&'a str> {
    lines
        .iter()
        .map(String::as_str)
        .filter(|line| line.starts_with(kind))
        .collect()
}

#[test]
fn a_hook_that_changes_nothing_is_no_line_and_one_that_does_is() {
    if !require_tools(&["python3", "gcc"]) {
        return;
    }
    let dir = test_dir();
    let lines = sweep(&stand_in(dir.path(), "copies"), dir.path(), &[]);
    assert_eq!(
        lines.last().unwrap(),
        "done: 2 functions x 2 modes, 0 problems",
        "{lines:#?}"
    );
    assert_eq!(lines.len(), 2, "{lines:#?}");
    let lines = sweep(&stand_in(dir.path(), "breaks"), dir.path(), &[]);
    assert_eq!(of_kind(&lines, "MISMATCH").len(), 4, "{lines:#?}");
    assert_eq!(
        lines.last().unwrap(),
        "done: 2 functions x 2 modes, 4 problems"
    );
}

#[test]
fn a_rewriter_that_goes_down_is_no_refusal() {
    if !require_tools(&["python3", "gcc"]) {
        return;
    }
    let dir = test_dir();
    let lines = sweep(&stand_in(dir.path(), "refuses"), dir.path(), &[]);
    let refused = of_kind(&lines, "REWRITE-FAIL");
    assert_eq!(refused.len(), 4, "{lines:#?}");
    assert!(
        refused[0].ends_with("Error: the hook cannot be placed here"),
        "{lines:#?}"
    );
    assert!(of_kind(&lines, "REWRITER-DIED").is_empty(), "{lines:#?}");

    let lines = sweep(&stand_in(dir.path(), "goes-down"), dir.path(), &[]);
    let died = of_kind(&lines, "REWRITER-DIED");
    assert_eq!(died.len(), 4, "{lines:#?}");
    assert!(
        died[0].ends_with(
            "status 101: thread 'main' panicked at src/somewhere.rs:1:2: / the reason of the panic"
        ),
        "{lines:#?}"
    );
    assert!(of_kind(&lines, "REWRITE-FAIL").is_empty(), "{lines:#?}");

    // A rewriter that says all is well and wrote no file did not do its work either.
    let lines = sweep(&stand_in(dir.path(), "says-yes"), dir.path(), &[]);
    let died = of_kind(&lines, "REWRITER-DIED");
    assert_eq!(died.len(), 4, "{lines:#?}");
    assert!(
        died[0].ends_with("status 0, and no file is written"),
        "{lines:#?}"
    );
    assert_eq!(
        lines.last().unwrap(),
        "done: 2 functions x 2 modes, 4 problems"
    );
}

#[test]
fn a_rewriter_that_does_not_end_is_a_finding_and_the_sweep_goes_on() {
    if !require_tools(&["python3", "gcc"]) {
        return;
    }
    let dir = test_dir();
    let lines = sweep(
        &stand_in(dir.path(), "never-ends"),
        dir.path(),
        &[("SWEEP_TIMEOUT", "1")],
    );
    let died = of_kind(&lines, "REWRITER-DIED");
    assert_eq!(died.len(), 4, "{lines:#?}");
    assert!(died[0].ends_with("it did not end in 1 s"), "{lines:#?}");
    assert_eq!(
        lines.last().unwrap(),
        "done: 2 functions x 2 modes, 4 problems",
        "{lines:#?}"
    );
}

/// The handler of a hook is one instruction that returns, on the processor that the
/// program is for. The sweep wrote the one of x86 into every hook: where it first ran on
/// AArch64, a function with such a hook ran into bytes that are no instruction there, and
/// both functions of `sort` that the sweep took made `sort` do something else.
#[test]
fn the_hooks_have_a_handler_for_the_processor_of_the_program() {
    if !require_tools(&["python3", "gcc"]) {
        return;
    }
    let returns = if cfg!(target_arch = "x86_64") {
        "shellcode = [0xC3]"
    } else if cfg!(target_arch = "aarch64") {
        "shellcode = [0xC0, 0x03, 0x5F, 0xD6]"
    } else {
        eprintln!("SKIP: the sweep has no handler for this processor");
        return;
    };
    let dir = test_dir();
    // A stand-in that keeps the hooks it is given, and changes nothing.
    let seen = dir.path().join("hooks.seen");
    let keeps = script(
        dir.path(),
        "keeps",
        &format!(r#"cat "$5" >> '{}'; cp "$1" "$3""#, seen.display()),
    );
    let lines = sweep(&keeps, dir.path(), &[]);
    assert_eq!(
        lines.last().unwrap(),
        "done: 2 functions x 2 modes, 0 problems",
        "{lines:#?}"
    );
    let hooks = std::fs::read_to_string(&seen).unwrap();
    let handlers: Vec<&str> = hooks
        .lines()
        .filter(|line| line.starts_with("shellcode"))
        .collect();
    assert_eq!(handlers, [returns; 4], "{hooks}");
}

#[test]
fn a_file_that_is_no_program_for_a_processor_with_a_handler_stops_the_sweep() {
    if !require_tools(&["python3"]) {
        return;
    }
    let dir = test_dir();
    let program = script(dir.path(), "swept", "echo as ever");
    let lines = sweep_of_file(&program, &stand_in(dir.path(), "copies"), dir.path(), &[]);
    assert!(
        lines
            .last()
            .unwrap()
            .ends_with("is no ELF file for x86 or AArch64: there is no handler for its hooks"),
        "{lines:#?}"
    );
    assert!(of_kind(&lines, "done:").is_empty(), "{lines:#?}");
}

/// Every hooked program of a program that does not end is cut off as the original is, and
/// would count as the same: such a sweep has nothing to say, and says so.
#[test]
fn an_original_that_does_not_end_stops_the_sweep() {
    if !require_tools(&["python3", "gcc"]) {
        return;
    }
    let dir = test_dir();
    let lines = sweep_of(
        "#include <unistd.h>\nint main(void) { sleep(30); return 0; }\n",
        &stand_in(dir.path(), "copies"),
        dir.path(),
        &[("SWEEP_RUN_TIMEOUT", "1")],
    );
    assert_eq!(
        lines.last().unwrap(),
        "the original did not end in 1 s: there is nothing to compare with",
        "{lines:#?}"
    );
    assert!(of_kind(&lines, "done:").is_empty(), "{lines:#?}");
}

/// A directory with an `ls` and a `sort` of a few functions each, for the sweeps to take
/// in the place of the two of the system.
fn two_small_programs(dir: &Path) -> PathBuf {
    let bin = dir.join("bin");
    std::fs::create_dir(&bin).unwrap();
    for name in ["ls", "sort"] {
        let text = format!(
            "#include <stdio.h>\n\
             __attribute__((noinline)) int twice(int x) {{ return 2 * x; }}\n\
             int main(int argc, char **argv) {{ (void)argv; printf(\"{name} %d\\n\", twice(argc)); return 0; }}\n"
        );
        compile_bin(&bin, name, &text);
    }
    bin
}

/// The line that the nightly checks print for the sweeps, and their exit status, with
/// `rewriter` in the place of truant and the two small programs in the place of `ls` and
/// `sort`.
fn nightly_sweeps(rewriter: &Path, dir: &Path) -> (Option<i32>, String) {
    let bin = two_small_programs(dir);
    let out = Command::new("bash")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/audit/nightly.sh"))
        .arg(rewriter)
        .arg(dir.join("work"))
        .env("NIGHTLY_ONLY", "sweeps")
        .env("SWEEP_BIN", &bin)
        .env("SWEEP_SEED", "1")
        .env_remove("SWEEP_MAX")
        .env_remove("SWEEP_MODES")
        .output()
        .expect("bash");
    let said = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(
        said.lines().count(),
        1,
        "one line for the one check: {said}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code(), said)
}

#[test]
fn the_sweeps_pass_when_no_hooked_program_does_something_else() {
    if !require_tools(&["python3", "gcc", "readelf", "bash"]) {
        return;
    }
    let dir = test_dir();
    let (status, said) = nightly_sweeps(&stand_in(dir.path(), "copies"), dir.path());
    assert_eq!(status, Some(0), "{said}");
    assert!(said.starts_with("PASS  sweeps "), "{said}");
    // The line says what was swept, and counts. (The two small programs have a handful
    // of functions each; the `ls` of a system has hundreds.)
    assert!(
        said.contains("ls: a hook on every one of its ")
            && said.contains("; sort: a hook on every one of its "),
        "{said}"
    );
    let functions: u32 = said
        .split("ls: a hook on every one of its ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next()?.parse().ok())
        .unwrap_or_else(|| panic!("how many functions: {said}"));
    assert!(functions < 40, "{said}");
    assert!(
        said.ends_with(
            "pre post return: 0 hooked programs do something else, 0 hooks refused, 0 times \
             the rewriter went down, 0 sweeps not finished"
        ),
        "{said}"
    );
}

#[test]
fn a_hook_that_is_refused_is_counted_and_is_no_failure() {
    if !require_tools(&["python3", "gcc", "readelf", "bash"]) {
        return;
    }
    let dir = test_dir();
    let (status, said) = nightly_sweeps(&stand_in(dir.path(), "refuses"), dir.path());
    assert_eq!(status, Some(0), "{said}");
    assert!(said.starts_with("PASS  sweeps "), "{said}");
    assert!(
        said.contains(": 0 hooked programs do something else, ")
            && !said.contains(", 0 hooks refused,"),
        "{said}"
    );
}

#[test]
fn the_sweeps_fail_when_a_hooked_program_does_something_else() {
    if !require_tools(&["python3", "gcc", "readelf", "bash"]) {
        return;
    }
    let dir = test_dir();
    let (status, said) = nightly_sweeps(&stand_in(dir.path(), "breaks"), dir.path());
    assert_eq!(status, Some(1), "{said}");
    assert!(said.starts_with("FAIL  sweeps "), "{said}");
    assert!(
        !said.contains(" 0 hooked programs do something else"),
        "{said}"
    );
}

#[test]
fn the_sweeps_fail_when_the_rewriter_goes_down() {
    if !require_tools(&["python3", "gcc", "readelf", "bash"]) {
        return;
    }
    let dir = test_dir();
    let (status, said) = nightly_sweeps(&stand_in(dir.path(), "goes-down"), dir.path());
    assert_eq!(status, Some(1), "{said}");
    assert!(said.starts_with("FAIL  sweeps "), "{said}");
    assert!(
        said.contains("0 hooks refused, ") && !said.contains(" 0 times the rewriter went down"),
        "{said}"
    );
}

/// A sweep that goes down with an error of its own (here: there is no rewriter to
/// start) has counted no difference. That was a pass.
#[test]
fn the_sweeps_fail_when_a_sweep_does_not_run_to_its_end() {
    if !require_tools(&["python3", "gcc", "readelf", "bash"]) {
        return;
    }
    let dir = test_dir();
    let (status, said) = nightly_sweeps(&dir.path().join("no-such-rewriter"), dir.path());
    assert_eq!(status, Some(1), "{said}");
    assert!(said.starts_with("FAIL  sweeps "), "{said}");
    assert!(said.contains(", 6 sweeps not finished"), "{said}");
}

/// The sweep as it is run, with the build under test: a `pre` hook in two functions of
/// the `ls` and of the `sort` of this system, without and with coverage.
#[test]
fn two_functions_of_ls_and_of_sort_get_a_hook_from_the_build_under_test() {
    if !require_tools(&["python3", "readelf", "bash"]) {
        return;
    }
    if !Path::new("/usr/bin/ls").exists() || !Path::new("/usr/bin/sort").exists() {
        eprintln!("SKIP: no /usr/bin/ls and /usr/bin/sort");
        return;
    }
    let dir = test_dir();
    let out = Command::new("bash")
        .arg(checks().join("run-sweeps.sh"))
        .arg(env!("CARGO_BIN_EXE_truant"))
        .arg(dir.path().join("work"))
        .env("SWEEP_MAX", "2")
        .env("SWEEP_SEED", "1")
        .env("SWEEP_MODES", "pre")
        .env_remove("SWEEP_BIN")
        .output()
        .expect("bash");
    let said = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let lines: Vec<&str> = said.lines().collect();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{said}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(lines.len(), 5, "{said}");
    assert!(lines[0].starts_with("ls: a hook on 2 of its "), "{said}");
    assert!(lines[1].starts_with("sort: a hook on 2 of its "), "{said}");
    for (line, name) in [(lines[2], "ls"), (lines[3], "sort")] {
        assert!(
            line.starts_with(&format!("pre {name}: MISMATCH 0 "))
                && line.contains("REWRITER-DIED 0 ")
                && line.contains("| done: 2 functions x 2 modes, "),
            "{said}"
        );
    }
    assert!(
        lines[4].starts_with("0 hooked programs do something else, ")
            && lines[4].ends_with(" 0 times the rewriter went down, 0 sweeps not finished"),
        "{said}"
    );
}
