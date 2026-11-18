//! Programs built by the Go toolchain.
//!
//! Go code does not follow the conventions of C code, and its runtime looks at the program
//! in ways a C runtime does not. Three things went wrong with rewritten Go programs:
//!
//! * On AArch64 every one of them died as soon as the runtime started a second thread. Go
//!   code keeps live data below its stack pointer (the saved frame pointer of every
//!   function, and four words in `runtime.clone`), which is where the coverage code saved
//!   its registers.
//! * A nil-pointer panic that the program recovers from killed it instead (`fatal error:
//!   unknown caller pc`, or `traceback did not unwind completely`). The Go runtime looks up
//!   the address of the faulting instruction in the tables of the program, and an
//!   instruction that was moved to a trampoline has an address those tables do not know.
//! * On AArch64 three functions in four of a program with its symbols got no coverage, as
//!   the Go linker counts the zero padding between functions into the function before it.
//!
//! The tests need the Go toolchain and are skipped without it. They run natively; the
//! Windows builds of the same fixture run under Wine (x86-64 hosts only).
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::path::Path;
use std::time::Duration;

use common::*;

const RUNTIME_SRC: &str = include_str!("fixtures/go_runtime.go");
const NIL_SRC: &str = include_str!("fixtures/go_nil_recover.go");

/// Go programs start threads and collect garbage; on a loaded machine that takes a while.
const LIMIT: Duration = Duration::from_secs(180);

/// The ways to build a Go program that give the rewrite different things to look at.
const BUILDS: [(&str, &[&str]); 4] = [
    ("plain", &[]),
    // No symbol table: where functions start is not known.
    ("stripped", &["-ldflags=-s -w"]),
    ("pie", &["-buildmode=pie"]),
    ("unoptimised", &["-gcflags=all=-N -l"]),
];

fn assert_same(original: &Path, rewritten: &Path, args: &[&str], what: &str) {
    let want = run_capture_with_limit(original, args, LIMIT);
    assert!(!want.timed_out, "{what}: the original timed out");
    let got = run_capture_with_limit(rewritten, args, LIMIT);
    assert!(
        want.code == got.code
            && want.signal == got.signal
            && want.stdout == got.stdout
            && want.stderr == got.stderr
            && !got.timed_out,
        "{what}: the rewritten program behaves differently\n--- original:\n{}\n--- rewritten:\n{}",
        want.describe(),
        got.describe()
    );
}

#[test]
fn a_go_program_runs_as_before() {
    if !require_go() {
        return;
    }
    for (name, flags) in BUILDS {
        let dir = test_dir();
        let original = compile_go(dir.path(), "go_runtime", RUNTIME_SRC, None, flags);
        let rewritten = dir.path().join("go_runtime.cov");
        let result = rewrite_coverage(&original, &rewritten);
        eprintln!("{name}: {} blocks", result.blocks_instrumented);
        assert!(
            result.blocks_instrumented > 5000,
            "{name}: only {} blocks instrumented",
            result.blocks_instrumented
        );
        assert_same(&original, &rewritten, &[], name);
        // Go's linker writes its note entry in front of the loadable segments. The entry of
        // the new segment, which is made from it, must not stay there (see `phdr_e2e`).
        let loads = load_addresses(&std::fs::read(&rewritten).unwrap());
        assert!(
            loads.is_sorted(),
            "{name}: the loadable segments are not in the order of their addresses: {loads:x?}"
        );
    }
}

#[test]
fn a_go_program_with_its_symbols_gets_as_much_coverage_as_a_stripped_one() {
    // The symbols say more about a program, not less. On AArch64 the sizes of the Go
    // function symbols (which include the padding behind a function) made most functions
    // look as if they held data, and the program with symbols got a quarter of the blocks.
    if !require_go() {
        return;
    }
    let dir = test_dir();
    let blocks = |suffix: &str, flags: &[&str]| {
        let original = compile_go(dir.path(), suffix, RUNTIME_SRC, None, flags);
        rewrite_coverage(&original, &dir.path().join(format!("{suffix}.cov"))).blocks_instrumented
    };
    let (with_symbols, stripped) = (blocks("sym", &[]), blocks("stripped", &["-ldflags=-s -w"]));
    eprintln!("{with_symbols} blocks with symbols, {stripped} without");
    assert!(
        with_symbols * 10 >= stripped * 9,
        "{with_symbols} blocks with symbols, {stripped} without"
    );
}

#[test]
fn a_go_program_recovers_from_a_nil_pointer_as_before() {
    if !require_go() {
        return;
    }
    for (name, flags) in BUILDS {
        let dir = test_dir();
        let original = compile_go(dir.path(), "go_nil", NIL_SRC, None, flags);
        let rewritten = dir.path().join("go_nil.cov");
        rewrite_coverage(&original, &rewritten);
        assert_same(&original, &rewritten, &[], name);
    }
}

#[test]
fn a_nil_pointer_nobody_recovers_from_is_reported_where_it_happened() {
    if !require_go() {
        return;
    }
    let dir = test_dir();
    let original = compile_go(dir.path(), "go_nil", NIL_SRC, None, &[]);
    let rewritten = dir.path().join("go_nil.cov");
    rewrite_coverage(&original, &rewritten);
    // With an argument the program ends with a nil dereference in `main.early`.
    let want = run_capture_with_limit(&original, &["die"], LIMIT);
    let got = run_capture_with_limit(&rewritten, &["die"], LIMIT);
    assert_eq!(want.code, Some(2), "{}", want.describe());
    assert_eq!(got.code, Some(2), "{}", got.describe());
    assert_eq!(got.stdout, want.stdout);
    // The Go runtime prints the stack of the goroutine. The function the fault happened
    // in is on it only if the runtime could tell where the faulting instruction belongs.
    let frames = |o: &Outcome| -> Vec<String> {
        String::from_utf8_lossy(&o.stderr)
            .lines()
            .filter(|l| l.starts_with("main.") || l.starts_with("panic:") || l.contains("pc=0x"))
            .map(|l| l.split('(').next().unwrap_or(l).to_string())
            .collect()
    };
    assert!(
        frames(&want).iter().any(|f| f == "main.early"),
        "{}",
        want.describe()
    );
    assert_eq!(frames(&got), frames(&want), "{}", got.describe());
}

/// The same fixture built for Windows, 64-bit and 32-bit, run under Wine.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_go_program_for_windows_recovers_from_a_nil_pointer_as_before() {
    if !require_go() {
        return;
    }
    if !wine_available() {
        eprintln!("SKIP: wine64 is not installed");
        return;
    }
    for arch in ["amd64", "386"] {
        let dir = test_dir();
        let original = compile_go(dir.path(), "go_nil", NIL_SRC, Some(("windows", arch)), &[]);
        let rewritten = dir.path().join("go_nil.cov.exe");
        let result = rewrite_pe(&original, &rewritten);
        assert!(result.blocks_instrumented > 5000, "{arch}");
        let want = run_wine_with_limit(&original, &[], &[], LIMIT);
        assert_eq!(
            want.code,
            Some(0),
            "{arch}: the original: {}",
            want.describe()
        );
        let got = run_wine_with_limit(&rewritten, &[], &[], LIMIT);
        assert!(
            got.code == want.code && got.stdout == want.stdout && !got.timed_out,
            "{arch}: the rewritten program behaves differently\n--- original:\n{}\n--- rewritten:\n{}",
            want.describe(),
            got.describe()
        );
    }
}

/// A Go program for macOS. The Go linker keeps the debug information in a segment that is
/// not mapped: `__DWARF` has contents in the file and no size in memory. A check that was
/// meant for damaged files (a segment cannot have more in the file than in memory) refused
/// every Go program that was built the plain way. Nothing here runs a Mach-O file: the
/// program is rewritten, and what comes out is read again.
#[test]
fn a_go_program_for_macos_is_rewritten() {
    if !require_go() {
        return;
    }
    for arch in ["arm64", "amd64"] {
        let dir = test_dir();
        let original = compile_go(dir.path(), "go_nil", NIL_SRC, Some(("darwin", arch)), &[]);
        let data = std::fs::read(&original).unwrap();
        let before = truant::macho::MachOContext::parse(&data)
            .unwrap_or_else(|e| panic!("{arch}: the program is not read: {e:#}"));
        let unmapped: Vec<_> = before
            .segments
            .iter()
            .filter(|seg| seg.vmsize == 0 && seg.filesize > 0)
            .collect();
        assert!(
            !unmapped.is_empty(),
            "{arch}: this Go toolchain no longer builds a segment that is not mapped"
        );

        let rewritten = dir.path().join("go_nil.cov");
        let result = truant::rewrite(&coverage_config(&original, &rewritten))
            .unwrap_or_else(|e| panic!("{arch}: the program is not rewritten: {e:#}"));
        assert!(result.blocks_instrumented > 5000, "{arch}: {result:?}");
        let output = std::fs::read(&rewritten).unwrap();
        let after = truant::macho::MachOContext::parse(&output)
            .unwrap_or_else(|e| panic!("{arch}: the rewritten program is not read: {e:#}"));
        // What is not mapped is where it was, and as it was.
        for seg in unmapped {
            let range = seg.fileoff as usize..(seg.fileoff + seg.filesize) as usize;
            assert!(
                after
                    .segments
                    .iter()
                    .any(|s| s.fileoff == seg.fileoff && s.filesize == seg.filesize),
                "{arch}: the segment at file offset {:#x} is still described",
                seg.fileoff
            );
            assert!(output[range.clone()] == data[range], "{arch}: its contents");
        }
    }
}
