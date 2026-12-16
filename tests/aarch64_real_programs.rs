//! Real compiler output on AArch64.
//!
//! The other AArch64 tests run hand-written code: a few instructions around the one thing
//! each test is about. The programs here (`tests/fixtures/aarch64/prog_*.elf`) are what clang
//! makes of `prog.c` at four optimisation levels, and once more as a position-independent
//! executable: prologues and epilogues, a jump table,
//! calls through pointers, `adrp` pairs, compare-and-branch and test-and-branch forms,
//! recursion. The program's exit status depends on everything it computes, so a rewrite that
//! damages any path gives another status, a fault, or a program that never ends.
//!
//! They run in the interpreter of `aarch64_common::emu`, before and after a rewrite: with
//! coverage, under the forkserver, with persistent mode around every function in turn (and
//! no fuzzer), and with a hook on every function in turn. On an AArch64
//! Linux machine the same files are also run for real.
//!
//! The hook sweep found that a return hook breaks a recursive function on AArch64 (one saved
//! return address per hook, where the x86 trampolines keep one per activation). That is not
//! fixed: the rewrite refuses the case it can see, and the sweep expects the refusal. A
//! return hook on `_start` is refused as well: nothing calls the entry point.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::*;
use aarch64_common::target::Fuzzer;
use aarch64_common::*;

/// The exit status of `prog.c`: what the same source exits with when it is compiled for
/// another machine (`tests/fixtures/aarch64/build.sh` prints it; gcc and clang at several
/// levels agree).
const STATUS: i32 = 34;

/// The -O0 and -O2 builds have a build-id note, whose program header entry the rewrite takes
/// for its segment; the others have none, and their program header table is moved.
const PROGRAMS: &[(&str, &[u8])] = &[
    ("-O0", include_bytes!("fixtures/aarch64/prog_O0.elf")),
    ("-O1", include_bytes!("fixtures/aarch64/prog_O1.elf")),
    ("-O2", include_bytes!("fixtures/aarch64/prog_O2.elf")),
    ("-Os", include_bytes!("fixtures/aarch64/prog_Os.elf")),
    // Position-independent (a static-pie, `ET_DYN`), linked at address zero.
    (PIE, include_bytes!("fixtures/aarch64/prog_pie_O2.elf")),
];

/// The position-independent build. It has no start-up code that would relocate it, so it
/// only runs where it is mapped at the addresses in the file: in the interpreter.
const PIE: &str = "-O2 -fPIE";

/// `ret`: a handler that does nothing.
const RET_SHELLCODE: &str = "[0xC0, 0x03, 0x5F, 0xD6]";

/// The one function of `prog.c` that calls itself.
const RECURSIVE: &str = "fib";

/// Rewrite `program` with a do-nothing hook of this mode at `address`.
fn with_hook(
    program: &[u8],
    spec: &std::path::Path,
    address: u64,
    mode: &str,
) -> Result<(truant::RewriteResult, Vec<u8>), String> {
    std::fs::write(
        spec,
        format!(
            "[[hook]]\ntarget = \"{address:#x}\"\nmode = \"{mode}\"\n\
             shellcode = {RET_SHELLCODE}\n"
        ),
    )
    .unwrap();
    rewrite_bytes(program, |c| c.hooks = Some(spec.to_path_buf()))
}

/// A return hook at the entry point is refused on every architecture: nothing calls the
/// entry point, and it never returns.
fn assert_refused_at_entry(result: Result<(truant::RewriteResult, Vec<u8>), String>, what: &str) {
    let message = result
        .err()
        .unwrap_or_else(|| panic!("{what}: a return hook at the entry point was accepted"));
    assert!(message.contains("entry point"), "{what}: {message}");
}

/// A return hook on a function that calls itself is refused (see the top of this file).
fn assert_refused_as_recursive(
    result: Result<(truant::RewriteResult, Vec<u8>), String>,
    what: &str,
) {
    let message = result
        .err()
        .unwrap_or_else(|| panic!("{what}: a return hook on a recursive function was accepted"));
    assert!(
        message.contains("calls itself") && message.contains("return hook"),
        "{what}: {message}"
    );
}

/// The functions of an ELF file, from its symbol table: (name, address).
fn functions(file: &[u8]) -> Vec<(String, u64)> {
    let u16_at = |o: usize| u16::from_le_bytes(file[o..o + 2].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(file[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(file[o..o + 8].try_into().unwrap());
    let shoff = u64_at(0x28) as usize;
    let (shentsize, shnum) = (u16_at(0x3A) as usize, u16_at(0x3C) as usize);
    // (type, file offset, size, link)
    let section = |i: usize| {
        let h = shoff + i * shentsize;
        (
            u32_at(h + 4),
            u64_at(h + 0x18) as usize,
            u64_at(h + 0x20) as usize,
            u32_at(h + 0x28) as usize,
        )
    };
    let mut out = Vec::new();
    for i in 0..shnum {
        let (kind, off, size, link) = section(i);
        if kind != 2 {
            continue; // not SHT_SYMTAB
        }
        let strings = section(link).1;
        for sym in (off..off + size).step_by(24) {
            let (name, info) = (u32_at(sym) as usize, file[sym + 4]);
            let (value, sym_size) = (u64_at(sym + 8), u64_at(sym + 16));
            if info & 0xF != 2 || sym_size == 0 {
                continue; // not a function
            }
            let start = strings + name;
            let len = file[start..].iter().position(|b| *b == 0).unwrap();
            out.push((
                String::from_utf8_lossy(&file[start..start + len]).into_owned(),
                value,
            ));
        }
    }
    out.sort_by_key(|f| f.1);
    out
}

/// Run a file by hand (no fuzzer, nothing in the environment); returns how it ended and how
/// many instructions it took.
fn run_by_hand(file: &[u8]) -> (Outcome, u64) {
    let mut world = World::from_elf(file);
    let outcome = world.run();
    (outcome, world.procs[0].m.steps)
}

#[test]
fn the_programs_run_in_the_interpreter() {
    for (level, program) in PROGRAMS {
        let (outcome, steps) = run_by_hand(program);
        assert_eq!(outcome, Outcome::Exited(STATUS), "{level}");
        assert!(steps > 10_000, "{level}: only {steps} instructions");
        let names: Vec<String> = functions(program).into_iter().map(|f| f.0).collect();
        for expected in ["_start", "run", "pick", "fib", "walk", "wide"] {
            assert!(
                names.iter().any(|n| n == expected),
                "{level}: no function {expected} among {names:?}"
            );
        }
    }
}

#[test]
fn a_coverage_rewrite_computes_the_same() {
    for (level, program) in PROGRAMS {
        let (result, out) = rewrite_bytes(program, |_| {}).expect("rewrite");
        assert!(
            result.blocks_instrumented >= 30,
            "{level}: only {} blocks",
            result.blocks_instrumented
        );
        // Every block that was found got its trampoline: none is out of reach of a
        // branch in programs of this size.
        assert_eq!(result.blocks_skipped, 0, "{level}");

        // By hand: nothing in the environment names a map.
        let (outcome, _) = run_by_hand(&out);
        assert_eq!(outcome, Outcome::Exited(STATUS), "{level}, run by hand");

        // With a map: the same status, and the blocks that ran left their marks.
        let mut fuzzer = Fuzzer::by_hand(&out);
        assert_eq!(
            fuzzer.world.run(),
            Outcome::Exited(STATUS),
            "{level}, with a coverage map"
        );
        let hits = fuzzer.map_hits();
        assert!(
            hits.len() >= 20,
            "{level}: {} map entries for {} blocks",
            hits.len(),
            result.blocks_instrumented
        );
    }
}

#[test]
fn the_forkserver_runs_the_program_once_per_test_case() {
    for (level, program) in PROGRAMS {
        let (_, out) = rewrite_bytes(program, |c| c.forkserver = true).expect("rewrite");

        // Without a fuzzer the program simply runs.
        let (outcome, _) = run_by_hand(&out);
        assert_eq!(outcome, Outcome::Exited(STATUS), "{level}, run by hand");

        let mut fuzzer = Fuzzer::new(&out);
        fuzzer.handshake();
        let mut maps = Vec::new();
        for round in 0..3 {
            fuzzer.clear_map();
            let exec = fuzzer.exec();
            assert_eq!(exec.outcome, Outcome::WantsInput, "{level}, round {round}");
            assert_eq!(
                exec.status(),
                (STATUS as u32) << 8,
                "{level}, round {round}: the wait status of the child"
            );
            maps.push(fuzzer.map_hits());
        }
        assert!(
            maps[0].len() >= 20,
            "{level}: {} map entries",
            maps[0].len()
        );
        assert_eq!(maps[0], maps[1], "{level}: the same input, another map");
        assert_eq!(maps[0], maps[2], "{level}: the same input, another map");
    }
}

/// Persistent mode wraps one function in a loop for the fuzzer. Without a fuzzer the wrapper
/// has to stay out of the way: the program runs once and ends as it always does, whichever
/// function is wrapped (the recursive one too).
#[test]
fn persistent_mode_without_a_fuzzer_runs_the_program_once() {
    let mut runs = 0;
    for (level, program) in PROGRAMS {
        for (name, address) in functions(program) {
            if name == "_start" {
                continue;
            }
            for (forkserver, defer) in [(false, false), (true, false), (true, true)] {
                let what = format!(
                    "{level}: persistent mode on {name} ({address:#x}), forkserver {forkserver}, \
                     defer {defer}"
                );
                let (result, out) = rewrite_bytes(program, |c| {
                    c.persistent_addr = Some(address);
                    c.persistent_count = 5;
                    c.forkserver = forkserver;
                    c.defer = defer;
                })
                .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(result.persistent_mode, "{what}");

                let (outcome, _) = run_by_hand(&out);
                assert_eq!(outcome, Outcome::Exited(STATUS), "{what}, run by hand");
                // A coverage map in the environment, and nobody on the forkserver pipes.
                let mut fuzzer = Fuzzer::by_hand(&out);
                assert_eq!(
                    fuzzer.world.run(),
                    Outcome::Exited(STATUS),
                    "{what}, with a coverage map"
                );
                runs += 1;
            }
        }
    }
    assert!(runs >= PROGRAMS.len() * 11 * 3, "only {runs} runs");
}

/// A hook that does nothing, on every function of every program in turn, in each mode that
/// keeps the function: the program has to end with the status it always has. On x86-64 this
/// kind of sweep (over `ls`, `sort` and `python3`) found the hook bugs that no small test had.
#[test]
fn a_hook_on_any_function_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("hooks.toml");
    let (mut runs, mut refused) = (0, 0);
    for (level, program) in PROGRAMS {
        let (_, plain) = rewrite_bytes(program, |_| {}).expect("rewrite");
        let (_, plain_steps) = run_by_hand(&plain);

        for (name, address) in functions(program) {
            for mode in ["pre", "post", "return"] {
                let what = format!("{level}: {mode} hook on {name} ({address:#x})");
                let rewritten = with_hook(program, &spec, address, mode);
                if mode == "return" && (name == RECURSIVE || name == "_start") {
                    if name == RECURSIVE {
                        assert_refused_as_recursive(rewritten, &what);
                    } else {
                        assert_refused_at_entry(rewritten, &what);
                    }
                    refused += 1;
                    continue;
                }
                let (result, out) = rewritten.unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(result.hooks_applied, 1, "{what}");

                let (outcome, steps) = run_by_hand(&out);
                assert_eq!(outcome, Outcome::Exited(STATUS), "{what}");
                // Every function of the program is called, so the handler ran: the run is
                // longer than the one without the hook.
                assert!(
                    steps > plain_steps,
                    "{what}: {steps} instructions with the hook, {plain_steps} without"
                );
                runs += 1;
            }
        }
    }
    assert!(runs >= PROGRAMS.len() * 11 * 3, "only {runs} hooked runs");
    assert_eq!(refused, 2 * PROGRAMS.len(), "two refusals for each program");
}

/// The same checks on the real thing, where there is one.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
fn the_programs_run_natively_before_and_after_a_rewrite() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("hooks.toml");
    let mut n = 0;
    let mut status_of = |file: &[u8], what: &str| -> i32 {
        n += 1;
        let path = dir.path().join(format!("prog{n}"));
        std::fs::write(&path, file).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        // A file that was just written can still be "busy" for a moment.
        for _ in 0..50 {
            match std::process::Command::new(&path)
                .env_remove("__AFL_SHM_ID")
                .status()
            {
                Ok(status) => {
                    return status
                        .code()
                        .unwrap_or_else(|| panic!("{what}: ended by a signal ({status})"));
                }
                Err(e) if e.raw_os_error() == Some(libc::ETXTBSY) => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("{what}: {e}"),
            }
        }
        panic!("{what}: the file stayed busy");
    };

    for (level, program) in PROGRAMS.iter().filter(|(level, _)| *level != PIE) {
        assert_eq!(status_of(program, level), STATUS, "{level}: the original");

        let (_, out) = rewrite_bytes(program, |_| {}).expect("rewrite");
        assert_eq!(status_of(&out, level), STATUS, "{level}: with coverage");

        let (_, out) = rewrite_bytes(program, |c| c.forkserver = true).expect("rewrite");
        assert_eq!(
            status_of(&out, level),
            STATUS,
            "{level}: with the forkserver, and no fuzzer"
        );

        for (name, address) in functions(program) {
            for mode in ["pre", "post", "return"] {
                let what = format!("{level}: {mode} hook on {name} ({address:#x})");
                let rewritten = with_hook(program, &spec, address, mode);
                if mode == "return" && (name == RECURSIVE || name == "_start") {
                    // Refused; the sweep in the interpreter checks the messages.
                    assert!(rewritten.is_err(), "{what}");
                    continue;
                }
                let (_, out) = rewritten.unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(status_of(&out, &what), STATUS, "{what}");
            }
        }
    }
}
