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
const FIPS_SRC: &str = include_str!("fixtures/go_fips.go");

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

/// The same program as `fixtures/go_fips.go` with a call into C code, which makes the system
/// linker put it together: the Go linker makes the sum once more behind that linker, from
/// the file.
const FIPS_WITH_C_SRC: &str = r#"//go:debug fips140=on
package main

/*
static int twice(int x) { return 2 * x; }
*/
import "C"

import (
	"crypto/fips140"
	"crypto/sha256"
	"fmt"
	"os"
)

func main() {
	text := "truant"
	if len(os.Args) > 1 {
		text = os.Args[1]
	}
	fmt.Printf("fips140 %v %x %d\n", fips140.Enabled(), sha256.Sum256([]byte(text)), int(C.twice(21)))
}
"#;

/// True if the Go toolchain knows FIPS 140 mode, which came with Go 1.24; prints a note
/// otherwise.
fn go_has_fips_mode() -> bool {
    let version = std::process::Command::new("go")
        .arg("version")
        .output()
        .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
        .unwrap_or_default();
    // "go version go1.27.4 linux/amd64"
    let release = version
        .split_whitespace()
        .find_map(|word| word.strip_prefix("go1."))
        .and_then(|rest| {
            rest.split(|c: char| !c.is_ascii_digit())
                .next()?
                .parse::<u32>()
                .ok()
        });
    let has = release.is_some_and(|minor| minor >= 24);
    if !has {
        eprintln!(
            "SKIP: FIPS 140 mode came with Go 1.24, and this is `{}`",
            version.trim()
        );
    }
    has
}

/// The program says that it runs in FIPS 140 mode: otherwise the test would show nothing.
fn assert_in_fips_mode(original: &Outcome, what: &str) {
    assert!(
        original.code == Some(0)
            && String::from_utf8_lossy(&original.stdout).starts_with("fips140 true "),
        "{what}: the original does not run in FIPS 140 mode: {}",
        original.describe()
    );
}

/// A Go program in FIPS 140 mode checks the code and the data of its cryptographic module
/// at its start, against a sum that its linker made. A patch in that code changes the sum:
/// the rewritten program ended there with `fips140: verification mismatch`. The rewrite
/// makes the sum again when it has written its patches, as the linker does.
#[test]
fn a_go_program_in_fips_mode_runs_as_before() {
    if !require_go() || !go_has_fips_mode() {
        return;
    }
    for (name, flags) in BUILDS {
        let dir = test_dir();
        let original = compile_go(dir.path(), "go_fips", FIPS_SRC, None, flags);
        assert_in_fips_mode(&run_capture_with_limit(&original, &[], LIMIT), name);
        let rewritten = dir.path().join("go_fips.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(result.blocks_instrumented > 5000, "{name}");
        assert_same(&original, &rewritten, &[], name);
        assert_same(&original, &rewritten, &["another text"], name);

        // The image that is handed back in memory has the sum made again as well.
        let config = coverage_config(Path::new(""), Path::new(""));
        let image = truant::rewrite_bytes(std::fs::read(&original).unwrap(), &config).unwrap();
        let in_memory = dir.path().join("go_fips.mem");
        std::fs::write(&in_memory, &image.data).unwrap();
        let mode = std::os::unix::fs::PermissionsExt::from_mode(0o755);
        std::fs::set_permissions(&in_memory, mode).unwrap();
        assert_same(&original, &in_memory, &[], name);
    }
}

/// The same for a program that the system linker put together, at a fixed address and as
/// a position-independent program.
#[test]
fn a_go_program_in_fips_mode_that_calls_c_runs_as_before() {
    if !require_go() || !go_has_fips_mode() || !require_tools(&["gcc"]) {
        return;
    }
    for (name, flags) in [("plain", &[][..]), ("pie", &["-buildmode=pie"])] {
        let dir = test_dir();
        let original = compile_go_with_c(dir.path(), "go_fips_c", FIPS_WITH_C_SRC, flags);
        assert_in_fips_mode(&run_capture_with_limit(&original, &[], LIMIT), name);
        let rewritten = dir.path().join("go_fips_c.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(result.blocks_instrumented > 5000, "{name}");
        assert_same(&original, &rewritten, &[], name);
    }
}

/// The same for Windows: the record lies in the data of the program there, with addresses
/// that count from where the image is meant to be loaded.
#[test]
fn a_go_program_for_windows_in_fips_mode_runs_as_before() {
    if !require_go() || !go_has_fips_mode() {
        return;
    }
    if !wine_available() {
        eprintln!("SKIP: wine64 is not installed");
        return;
    }
    let dir = test_dir();
    let target = Some(("windows", "amd64"));
    let original = compile_go(dir.path(), "go_fips", FIPS_SRC, target, &[]);
    let rewritten = dir.path().join("go_fips.cov.exe");
    let result = rewrite_pe(&original, &rewritten);
    assert!(result.blocks_instrumented > 5000);
    let want = run_wine_with_limit(&original, &[], &[], LIMIT);
    assert_in_fips_mode(&want, "windows");
    let got = run_wine_with_limit(&rewritten, &[], &[], LIMIT);
    assert!(
        got.code == want.code && got.stdout == want.stdout && !got.timed_out,
        "the rewritten program behaves differently\n--- original:\n{}\n--- rewritten:\n{}",
        want.describe(),
        got.describe()
    );
}

/// What the command-line tool says of `file` when it rewrites it.
fn said_of(file: &Path, what: &str) -> String {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(file)
        .arg("-o")
        .arg(file.with_extension("cov"))
        .env("NO_COLOR", "1")
        .env_remove("RUST_LOG")
        .output()
        .expect("run truant");
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{what}: {said}");
    said
}

/// What the rewrite says of the self-check: that it made the sum again. It says so only
/// where it reads the record as the Go linker wrote it, which is where the sum that it makes
/// of the file as it came is the one in the record. That is so in a file of every kind that
/// the Go toolchain builds and that is rewritten here, also in those that the tests above
/// cannot run: for macOS, and for the other machine.
#[test]
fn the_sum_of_a_go_program_in_fips_mode_is_made_again_in_a_file_of_every_kind() {
    if !require_go() || !go_has_fips_mode() {
        return;
    }
    let targets = [
        ("linux", "amd64"),
        ("linux", "arm64"),
        ("windows", "amd64"),
        ("darwin", "amd64"),
        ("darwin", "arm64"),
    ];
    for target in targets {
        let what = format!("{}/{}", target.0, target.1);
        let dir = test_dir();
        let original = compile_go(dir.path(), "go_fips", FIPS_SRC, Some(target), &[]);
        let said = said_of(&original, &what);
        assert!(
            said.contains("the sum was made again for the rewritten code"),
            "{what}: {said}"
        );
        assert!(!said.contains("not understood"), "{what}: {said}");
        assert!(!said.contains("could not be made again"), "{what}: {said}");
    }
}

/// A file that holds a record which is not understood: the sixteen bytes that begin one, a
/// sum that is not the one of the file, and the pointer of a record to itself. The rewrite
/// says so, because a Go program would end at its start in FIPS 140 mode then. Without that
/// pointer the bytes are no record (a program that deals with such records has them in its
/// data), and nothing is said. Nor is it of a program for 32-bit Windows, which has no such
/// record at all: the Go toolchain makes none there.
#[test]
fn a_record_that_is_not_understood_is_spoken_of() {
    // The magic, a sum that is not empty, and the nine pointers: the first is `SELF`.
    const SRC: &str = r#"
#include <stdio.h>
struct record { unsigned char magic[16]; unsigned char sum[32]; const void *pointers[9]; };
extern const struct record record;
const struct record record = {
    "\xff Go fipsinfo \xff", "0123456789abcdef0123456789abcde", { SELF }
};
int main(int argc, char **argv) { (void)argv; printf("%d\n", record.sum[argc]); return 0; }
"#;
    const ITSELF: &str = "-DSELF=&record";
    const NOTHING: &str = "-DSELF=0";
    let check = |file: &Path, what: &str, spoken_of: bool| {
        let said = said_of(file, what);
        assert_eq!(
            said.contains("the record of that sum is not understood"),
            spoken_of,
            "{what}: {said}"
        );
        assert_eq!(said.contains("FIPS 140"), spoken_of, "{what}: {said}");
    };
    // For this machine, at a fixed address: the pointer stands in the file as it is.
    if require_tools(&["gcc"]) {
        for (itself, spoken_of) in [(ITSELF, true), (NOTHING, false)] {
            let dir = test_dir();
            let flags = ["-O0", "-no-pie", itself];
            let file = compile_bin_flags(dir.path(), "record", SRC, &flags);
            check(&file, itself, spoken_of);
        }
    }
    let cases = [
        (64, ITSELF, true, mingw_available()),
        (64, NOTHING, false, mingw_available()),
        (32, ITSELF, false, mingw32_available()),
    ];
    for (bits, itself, spoken_of, have) in cases {
        if !have {
            eprintln!("SKIP: the MinGW compiler for {bits}-bit Windows is not installed");
            continue;
        }
        let dir = test_dir();
        let flags = ["-O0", itself];
        let file = compile_pe_with(dir.path(), "record", SRC, bits, &flags).expect("MinGW");
        check(&file, &format!("{bits} bits, {itself}"), spoken_of);
    }
}

/// A routine written in assembly that keeps its pointer in the frame pointer register of
/// x86 code, and what a nil pointer there does.
#[cfg(target_arch = "x86_64")]
mod frame_pointer_register {
    use super::*;

    const SRC: &str = include_str!("fixtures/go_base_pointer.go");
    const LOAD_AMD64: &str = include_str!("fixtures/go_base_pointer_amd64.s");
    const LOAD_386: &str = include_str!("fixtures/go_base_pointer_386.s");

    /// What the program prints.
    const SAYS: &str =
        "42\nrecovered: runtime error: invalid memory address or nil pointer dereference\n";

    /// The load of the routine for x86-64 and what follows it: `ADDQ (BP), AX`, `DECQ CX`,
    /// `JNZ again`.
    const LOAD_THROUGH_BP: [u8; 9] = [0x48, 0x03, 0x45, 0x00, 0x48, 0xFF, 0xC9, 0x75, 0xF7];

    /// [`compile_go`] for a program of several files, which the Go toolchain builds as a
    /// package in a directory of its own: `files` are their names and what stands in them.
    fn compile_go_package(
        dir: &Path,
        name: &str,
        files: &[(&str, &str)],
        target: Option<(&str, &str)>,
    ) -> std::path::PathBuf {
        let package = dir.join(format!("{name}.package"));
        std::fs::create_dir(&package).unwrap();
        let module = format!("module {name}\n\ngo 1.18\n");
        std::fs::write(package.join("go.mod"), module).unwrap();
        for (file, contents) in files {
            std::fs::write(package.join(file), contents).unwrap();
        }
        let bin = match target {
            Some(("windows", _)) => dir.join(format!("{name}.exe")),
            _ => dir.join(name),
        };
        let scratch = Path::new(env!("CARGO_TARGET_TMPDIR"));
        let mut cmd = std::process::Command::new("go");
        cmd.arg("build")
            .arg("-o")
            .arg(&bin)
            .current_dir(&package)
            .env("GOCACHE", scratch.join("go-build-cache"))
            .env("GOPATH", scratch.join("go-path"))
            .env("GOFLAGS", "-buildvcs=false")
            .env("GOTOOLCHAIN", "local")
            .env("CGO_ENABLED", "0");
        if let Some((os, arch)) = target {
            cmd.env("GOOS", os).env("GOARCH", arch);
        }
        let out = cmd.output().expect("go");
        assert!(
            out.status.success(),
            "failed to build {name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        bin
    }

    /// The load is where it was in the rewritten file, and the patch of its block stands
    /// behind it. (The file has those instructions once.)
    fn assert_the_load_stays(original: &Path, rewritten: &Path, what: &str) {
        let before = std::fs::read(original).unwrap();
        let after = std::fs::read(rewritten).unwrap();
        let found: Vec<usize> = before
            .windows(LOAD_THROUGH_BP.len())
            .enumerate()
            .filter(|(_, bytes)| *bytes == LOAD_THROUGH_BP)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(found.len(), 1, "{what}: the load stands at {found:x?}");
        let at = found[0];
        assert_eq!(
            before[at..at + 4],
            after[at..at + 4],
            "{what}: the load was moved"
        );
        assert_ne!(
            before[at + 4..at + 9],
            after[at + 4..at + 9],
            "{what}: the instructions behind the load have no patch"
        );
    }

    /// A routine written in assembly may keep any pointer in the frame pointer register:
    /// for a routine with a frame the assembler saves the register and puts it back, and
    /// the block function of MD5 in the Go library keeps its digest there. A load through
    /// it with a nil pointer is a panic that the program recovers from, like any other.
    /// The register counted as one that always holds an address: the load was moved, and
    /// the program died of the fault.
    #[test]
    fn a_nil_pointer_there_is_recovered_from_as_before() {
        if !require_go() {
            return;
        }
        let dir = test_dir();
        let files = [("main.go", SRC), ("load_amd64.s", LOAD_AMD64)];
        let original = compile_go_package(dir.path(), "go_base_pointer", &files, None);
        let want = run_capture_with_limit(&original, &[], LIMIT);
        assert_eq!(
            String::from_utf8_lossy(&want.stdout),
            SAYS,
            "{}",
            want.describe()
        );
        let rewritten = dir.path().join("go_base_pointer.cov");
        rewrite_coverage(&original, &rewritten);
        assert_the_load_stays(&original, &rewritten, "linux");
        assert_same(&original, &rewritten, &[], "linux");

        // The same routine in a program for macOS, which is rewritten and not run.
        let target = Some(("darwin", "amd64"));
        let original = compile_go_package(dir.path(), "go_base_pointer_macos", &files, target);
        let rewritten = dir.path().join("go_base_pointer_macos.cov");
        truant::rewrite(&coverage_config(&original, &rewritten))
            .unwrap_or_else(|e| panic!("macos: the program is not rewritten: {e:#}"));
        assert_the_load_stays(&original, &rewritten, "macos");
    }

    /// The same in a program for 32-bit Windows. Code for 32-bit x86 has no frame
    /// pointer: the register is one like the others in all of it, and the Go compiler
    /// keeps pointers there as well.
    #[test]
    fn a_nil_pointer_there_is_recovered_from_on_32_bit_windows() {
        if !require_go() {
            return;
        }
        if !wine_available() {
            eprintln!("SKIP: wine64 is not installed");
            return;
        }
        let dir = test_dir();
        let files = [("main.go", SRC), ("load_386.s", LOAD_386)];
        let target = Some(("windows", "386"));
        let original = compile_go_package(dir.path(), "go_base_pointer", &files, target);
        let rewritten = dir.path().join("go_base_pointer.cov.exe");
        let result = rewrite_pe(&original, &rewritten);
        assert!(result.blocks_instrumented > 5000);
        let want = run_wine_with_limit(&original, &[], &[], LIMIT);
        assert_eq!(
            String::from_utf8_lossy(&want.stdout).replace("\r\n", "\n"),
            SAYS,
            "the original: {}",
            want.describe()
        );
        let got = run_wine_with_limit(&rewritten, &[], &[], LIMIT);
        assert!(
            got.code == want.code && got.stdout == want.stdout && !got.timed_out,
            "the rewritten program behaves differently\n--- original:\n{}\n--- rewritten:\n{}",
            want.describe(),
            got.describe()
        );
    }
}
