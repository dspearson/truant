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
//! A stripped Go program has no symbols and no unwind tables, and it has a table of all
//! its functions all the same: the one that its runtime goes by. Read from there, the
//! functions of a stripped program are the ones that its symbols would name.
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
        // (On x86-64: a patch is one instruction on AArch64, and nothing is counted there.)
        if cfg!(target_arch = "x86_64") {
            // The functions of a Go program are functions: the table of its runtime says so.
            // Most of them are neither called nor pointed at by anything in the file, and
            // none is taken for a part of some other function for that, which would be
            // patched an instruction at a time as soon as the file has a jump of unknown
            // targets. (The runtime has five such jumps, in routines written by hand; with
            // the functions that nothing refers to it is forty and more in the smallest
            // program, and fourteen thousand in a big one.)
            let out = std::process::Command::new(env!("CARGO_BIN_EXE_truant"))
                .arg("--dry-run")
                .arg("-o")
                .arg("/dev/null")
                .arg(&original)
                .env("NO_COLOR", "1")
                .output()
                .expect("run truant");
            let said = String::from_utf8_lossy(&out.stderr);
            let words = " functions with unresolved indirect jumps";
            let front = &said[..said.find(words).unwrap_or_else(|| panic!("{name}: {said}"))];
            let one_at_a_time: usize = front
                .rsplit(' ')
                .next()
                .and_then(|number| number.parse().ok())
                .unwrap_or_else(|| panic!("{name}: {said}"));
            assert!(
                one_at_a_time < 20,
                "{name}: {one_at_a_time} functions are patched an instruction at a time"
            );
        }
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
    // And not much less either: the stripped program says where its functions are as
    // well, through the table of its runtime. (Without it, one jump whose targets are
    // not known made every patch of the program a patch of a single instruction.)
    assert!(
        stripped * 10 >= with_symbols * 9,
        "{with_symbols} blocks with symbols, {stripped} without"
    );
}

/// A Go program that calls C code, which makes the system linker put it together: the
/// code of the C runtime stands in front of the Go code in the text then.
const WITH_C_SRC: &str = r#"package main

/*
static int twice(int x) { return 2 * x; }
*/
import "C"

import (
	"fmt"
	"os"
	"sort"
	"strings"
)

func main() {
	words := append([]string{}, os.Args[1:]...)
	sort.Strings(words)
	fmt.Println(strings.Join(words, ","), int(C.twice(21)), len(words))
}
"#;

/// [`compile_go`] for a program that calls C code (the C compiler takes part).
fn compile_go_with_c(dir: &Path, suffix: &str, src: &str, flags: &[&str]) -> std::path::PathBuf {
    let src_path = dir.join(format!("{suffix}.go"));
    let bin = dir.join(suffix);
    std::fs::write(&src_path, src).unwrap();
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let out = std::process::Command::new("go")
        .arg("build")
        .args(flags)
        .arg("-o")
        .arg(&bin)
        .arg(&src_path)
        .env("GOCACHE", scratch.join("go-build-cache"))
        .env("GOPATH", scratch.join("go-path"))
        .env("GOFLAGS", "-buildvcs=false")
        .env("GOTOOLCHAIN", "local")
        .env("CGO_ENABLED", "1")
        .output()
        .expect("go");
    assert!(
        out.status.success(),
        "failed to build {suffix}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

/// The text section of an ELF file, as `(start, end)` addresses, and where it is in the
/// file.
fn text_of(image: &[u8]) -> ((u64, u64), usize) {
    let elf = goblin::elf::Elf::parse(image).expect("an ELF file");
    let text = elf
        .section_headers
        .iter()
        .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(".text"))
        .expect("a .text section");
    (
        (text.sh_addr, text.sh_addr + text.sh_size),
        text.sh_offset as usize,
    )
}

/// The address of every Go function that the symbols of `image` name in `text`: the
/// functions of the runtime and of the program itself.
fn go_function_symbols(image: &[u8], text: (u64, u64)) -> std::collections::BTreeSet<u64> {
    let elf = goblin::elf::Elf::parse(image).expect("an ELF file");
    elf.syms
        .iter()
        .filter(|sym| sym.st_type() == goblin::elf::sym::STT_FUNC)
        .filter(|sym| (text.0..text.1).contains(&sym.st_value))
        .filter(|sym| {
            let name = elf.strtab.get_at(sym.st_name).unwrap_or("");
            // (`runtime.etext` is where the text ends, and no function.)
            name != "runtime.etext" && (name.starts_with("runtime.") || name.starts_with("main."))
        })
        .map(|sym| sym.st_value)
        .collect()
}

/// `image` as a linker writes it that leaves the place of a relocated pointer empty (lld,
/// and GNU ld for AArch64): every word that a relative relocation fills in when the file
/// is loaded is zero in the file. A loader does not look at what stands there.
fn without_values_in_place(image: &[u8]) -> Vec<u8> {
    use goblin::elf::program_header::PT_LOAD;
    const RELATIVE: [u32; 2] = [8, 1027]; // x86-64, AArch64
    let elf = goblin::elf::Elf::parse(image).expect("an ELF file");
    let mut out = image.to_vec();
    for reloc in elf.dynrelas.iter().filter(|r| RELATIVE.contains(&r.r_type)) {
        let segment = elf.program_headers.iter().find(|ph| {
            ph.p_type == PT_LOAD && (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&reloc.r_offset)
        });
        if let Some(segment) = segment {
            let at = (reloc.r_offset - segment.p_vaddr + segment.p_offset) as usize;
            out[at..at + 8].fill(0);
        }
    }
    out
}

/// The function table of the runtime says where the functions of a stripped Go program
/// are: the ones that the symbols of the same program name. Without it such a file named
/// no function at all.
#[test]
fn a_stripped_go_program_names_its_functions() {
    use truant::elf_targets::{between_functions, named_function_ranges};
    if !require_go() {
        return;
    }
    const STRIP: &str = "-ldflags=-s -w";
    // The source, whether it calls C code, and how it is built besides being stripped.
    let mut builds: Vec<(&str, &str, bool, &[&str])> = vec![
        ("fixed", RUNTIME_SRC, false, &[]),
        ("pie", RUNTIME_SRC, false, &["-buildmode=pie"]),
    ];
    if require_tools(&["gcc"]) {
        builds.push(("c-fixed", WITH_C_SRC, true, &[]));
        builds.push(("c-pie", WITH_C_SRC, true, &["-buildmode=pie"]));
    }
    for (name, src, with_c, flags) in builds {
        let dir = test_dir();
        let build = |suffix: &str, flags: &[&str]| {
            if with_c {
                compile_go_with_c(dir.path(), suffix, src, flags)
            } else {
                compile_go(dir.path(), suffix, src, None, flags)
            }
        };
        let stripped_path = build("stripped", &[flags, &[STRIP]].concat());
        let stripped = std::fs::read(&stripped_path).unwrap();
        let with_symbols = std::fs::read(build("symbols", flags)).unwrap();
        let (text, _) = text_of(&stripped);
        assert_eq!(text, text_of(&with_symbols).0, "{name}: the two texts");

        let named = named_function_ranges(&stripped, text.0, text.1);
        let starts: std::collections::BTreeSet<u64> = named.iter().map(|range| range.0).collect();
        let wanted = go_function_symbols(&with_symbols, text);
        assert!(wanted.len() > 1000, "{name}: {} symbols", wanted.len());
        let missing: Vec<u64> = wanted.difference(&starts).copied().collect();
        assert!(
            missing.is_empty(),
            "{name}: {} of {} Go functions are not named, the first at {:#x}",
            missing.len(),
            wanted.len(),
            missing[0]
        );
        // The file names its functions, then: what lies between them is left alone, and
        // the rule for a file that names none is not the one at work.
        assert!(
            between_functions(named.clone(), text.0, text.1).is_some(),
            "{name}: less than half of the text is named"
        );

        // A header that says where the Go text starts and is wrong about it by the
        // length of two functions' alignment: every function would begin where none
        // does, in order and at a multiple of 32 like the real ones. What stands in
        // front of them is not the padding between two functions, and the start is
        // looked for elsewhere.
        let mut misled = stripped.clone();
        let elf = goblin::elf::Elf::parse(&stripped).unwrap();
        let table = elf
            .section_headers
            .iter()
            .find(|sh| {
                elf.shdr_strtab
                    .get_at(sh.sh_name)
                    .is_some_and(|name| name.ends_with(".gopclntab"))
            })
            .expect("a function table");
        let text_start = *wanted.first().unwrap();
        let field = table.sh_offset as usize + 24;
        if text_start >= text.0 + 0x40 {
            misled[field..field + 8].copy_from_slice(&(text_start - 0x40).to_le_bytes());
            let named = named_function_ranges(&misled, text.0, text.1);
            let starts: std::collections::BTreeSet<u64> =
                named.iter().map(|range| range.0).collect();
            assert!(
                wanted.is_subset(&starts),
                "{name}: a wrong start of the text in the header was believed"
            );
        }

        let rewritten = dir.path().join("stripped.cov");
        rewrite_coverage(&stripped_path, &rewritten);
        let args: &[&str] = if with_c {
            &["pear", "apple", "fig"]
        } else {
            &[]
        };
        assert_same(&stripped_path, &rewritten, args, name);

        // A position-independent file whose linker left the places of its pointers
        // empty: where the Go text starts is in the relocations then.
        let emptied = without_values_in_place(&stripped);
        if emptied != stripped {
            let named = named_function_ranges(&emptied, text.0, text.1);
            let starts: std::collections::BTreeSet<u64> =
                named.iter().map(|range| range.0).collect();
            assert!(
                wanted.is_subset(&starts),
                "{name}: the functions are not found through the relocations"
            );
            let emptied_path = dir.path().join("emptied");
            std::fs::write(&emptied_path, &emptied).unwrap();
            let mode = std::fs::metadata(&stripped_path).unwrap().permissions();
            std::fs::set_permissions(&emptied_path, mode).unwrap();
            let rewritten = dir.path().join("emptied.cov");
            rewrite_coverage(&emptied_path, &rewritten);
            assert_same(&emptied_path, &rewritten, args, name);
        } else {
            assert!(!name.contains("pie"), "{name}: no relative relocations");
        }
    }
}

/// The function table is read the same way on whatever machine the rewrite runs, and the
/// Go toolchain builds for another machine without further tools: so the tables of both
/// architectures are read here, on either. What stands between two Go functions is not
/// the same on the two (`int3` and zeros), and neither is how often there is anything:
/// one function in 32 ends where the next begins in a program for x86-64, one in four in
/// a program for AArch64. Judged by the first number, no Go program for AArch64 named its
/// functions, and nothing said so before the tests ran on such a machine.
#[test]
fn a_stripped_go_program_for_either_architecture_names_its_functions() {
    use truant::elf_targets::{between_functions, named_function_ranges};
    if !require_go() {
        return;
    }
    const STRIP: &str = "-ldflags=-s -w";
    let modes: [(&str, &[&str]); 2] = [("fixed", &[]), ("pie", &["-buildmode=pie"])];
    for arch in ["amd64", "arm64"] {
        for (mode, flags) in modes {
            let name = format!("{arch} {mode}");
            let dir = test_dir();
            let build = |suffix: &str, flags: &[&str]| {
                let path = compile_go(
                    dir.path(),
                    suffix,
                    RUNTIME_SRC,
                    Some(("linux", arch)),
                    flags,
                );
                std::fs::read(path).unwrap()
            };
            let stripped = build("stripped", &[flags, &[STRIP]].concat());
            let with_symbols = build("symbols", flags);
            let (text, _) = text_of(&stripped);
            assert_eq!(text, text_of(&with_symbols).0, "{name}: the two texts");
            let wanted = go_function_symbols(&with_symbols, text);
            assert!(wanted.len() > 1000, "{name}: {} symbols", wanted.len());

            // As the linker wrote it, and with the places of its relocated pointers empty.
            let emptied = without_values_in_place(&stripped);
            for (how, image) in [("as it is", &stripped), ("emptied", &emptied)] {
                let named = named_function_ranges(image, text.0, text.1);
                let starts: std::collections::BTreeSet<u64> =
                    named.iter().map(|range| range.0).collect();
                let missing: Vec<u64> = wanted.difference(&starts).copied().collect();
                assert!(
                    missing.is_empty(),
                    "{name}, {how}: {} of {} Go functions are not named, the first at {:#x}",
                    missing.len(),
                    wanted.len(),
                    missing[0]
                );
                assert!(
                    between_functions(named, text.0, text.1).is_some(),
                    "{name}, {how}: less than half of the text is named"
                );
            }
        }
    }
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
