//! A rewritten ELF file is still a file the usual tools can work on.
//!
//! `strip` and `objcopy` of GNU binutils copy a file section by section. The segment a
//! rewrite adds had no section, so a rewritten program that was stripped afterwards (by
//! hand, by `install -s`, by the packaging tools of a distribution) lost it: the tool
//! reported success, and the program died at its first instruction. A shared library whose
//! dynamic section had been moved into the new segment lost that as well.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use goblin::elf::Elf;
use goblin::elf::program_header::{PT_DYNAMIC, PT_LOAD};
use goblin::elf::section_header::{SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE, SHT_DYNAMIC, SHT_PROGBITS};

use common::*;

const PROGRAM: &str = r#"
#include <stdio.h>
#include <string.h>

static int classify(const char *s)
{
    int n = 0;
    for (; *s; s++) {
        if (*s >= '0' && *s <= '9')
            n += 1;
        else if (*s == '-')
            n += 10;
        else
            n += 100;
    }
    return n;
}

int main(int argc, char **argv)
{
    int total = 0;
    for (int i = 1; i < argc; i++)
        total += classify(argv[i]);
    printf("total=%d\n", total);
    return total == 212 ? 0 : 3;
}
"#;

const LIBRARY: &str = r#"
int work(int x)
{
    int s = 0;
    for (int i = 0; i < x; i++) {
        if (i % 3 == 0)
            s += i;
        else
            s -= 1;
    }
    return s;
}
"#;

const HOST: &str = r#"
#include <dlfcn.h>
#include <stdio.h>

int main(int argc, char **argv)
{
    (void)argc;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    int (*work)(int) = (int (*)(int))dlsym(lib, "work");
    if (!work)
        return 3;
    printf("work=%d\n", work(10));
    return 0;
}
"#;

/// The tools, each as a command that works on a file in place or from one file to another.
const TOOLS: [&[&str]; 4] = [
    &["strip"],
    &["strip", "--strip-debug"],
    &["strip", "--strip-unneeded"],
    &["objcopy"],
];

/// A copy of `file` that went through `tool`.
fn processed(file: &Path, tool: &[&str]) -> PathBuf {
    let mut name = file.file_name().unwrap().to_os_string();
    name.push(format!(".{}", tool.join("")));
    let out = file.with_file_name(name);
    let mut cmd = Command::new(tool[0]);
    cmd.args(&tool[1..]);
    if tool[0] == "objcopy" {
        cmd.arg(file).arg(&out);
    } else {
        std::fs::copy(file, &out).unwrap();
        cmd.arg(&out);
    }
    let result = cmd.output().unwrap();
    assert!(
        result.status.success(),
        "{tool:?} on {}: {}",
        file.display(),
        String::from_utf8_lossy(&result.stderr)
    );
    out
}

/// What a run printed, how it ended, and the edges it reported (index and count).
#[derive(Debug, PartialEq)]
struct Run {
    stdout: String,
    stderr: String,
    code: Option<i32>,
    edges: Vec<(usize, u8)>,
}

fn run(cmd: &mut Command) -> Run {
    let shm = Shm::new();
    let out = output_retrying(cmd.env("__AFL_SHM_ID", shm.id().to_string()));
    Run {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        code: out.status.code(),
        edges: shm
            .snapshot()
            .into_iter()
            .enumerate()
            .filter(|&(_, count)| count != 0)
            .collect(),
    }
}

/// The section headers of a rewritten file describe what the rewrite added: the new
/// segment is covered by sections from end to end and without overlap, and the dynamic
/// section the loader uses has a header that says where it is.
fn assert_sections_describe_the_new_segment(file: &Path) {
    let data = std::fs::read(file).unwrap();
    let elf = Elf::parse(&data).unwrap();
    let what = file.display();

    let segment = elf
        .program_headers
        .iter()
        .find(|ph| ph.p_type == PT_LOAD && ph.p_paddr == u64::from_le_bytes(*b"TRUANT\x00\x01"))
        .unwrap_or_else(|| panic!("{what}: no new segment"));
    let (start, end) = (segment.p_vaddr, segment.p_vaddr + segment.p_filesz);

    let mut inside: Vec<_> = elf
        .section_headers
        .iter()
        .filter(|sh| sh.sh_flags & u64::from(SHF_ALLOC) != 0)
        .filter(|sh| sh.sh_addr >= start && sh.sh_addr < end)
        .collect();
    inside.sort_by_key(|sh| sh.sh_addr);
    let mut at = start;
    for sh in &inside {
        let name = elf.shdr_strtab.get_at(sh.sh_name).unwrap_or("?");
        assert_eq!(sh.sh_addr, at, "{what}: gap or overlap in front of {name}");
        assert_eq!(
            sh.sh_offset - segment.p_offset,
            sh.sh_addr - start,
            "{what}: {name} is not where the segment has it"
        );
        if sh.sh_type == SHT_DYNAMIC {
            assert_eq!(name, ".dynamic", "{what}");
        } else {
            assert!(name.starts_with(".truant"), "{what}: {name}");
            assert_eq!(sh.sh_type, SHT_PROGBITS, "{what}: {name}");
            let flags = u64::from(SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR);
            assert_eq!(sh.sh_flags, flags, "{what}: {name}");
        }
        at += sh.sh_size;
    }
    assert_eq!(
        at, end,
        "{what}: the sections stop short of the segment's end"
    );
    assert!(
        inside
            .iter()
            .any(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(".truant")),
        "{what}: no .truant section"
    );

    for dynamic in elf
        .program_headers
        .iter()
        .filter(|ph| ph.p_type == PT_DYNAMIC)
    {
        assert!(
            elf.section_headers
                .iter()
                .any(|sh| sh.sh_type == SHT_DYNAMIC
                    && sh.sh_addr == dynamic.p_vaddr
                    && sh.sh_offset == dynamic.p_offset
                    && sh.sh_size == dynamic.p_filesz),
            "{what}: no section header describes the dynamic section the loader uses"
        );
    }
}

/// Whether the dynamic section the loader uses lies in the segment the rewrite added.
fn dynamic_section_was_moved(file: &Path) -> bool {
    let data = std::fs::read(file).unwrap();
    let elf = Elf::parse(&data).unwrap();
    let segment = elf
        .program_headers
        .iter()
        .find(|ph| ph.p_type == PT_LOAD && ph.p_paddr == u64::from_le_bytes(*b"TRUANT\x00\x01"))
        .unwrap();
    elf.program_headers.iter().any(|ph| {
        ph.p_type == PT_DYNAMIC
            && ph.p_vaddr >= segment.p_vaddr
            && ph.p_vaddr < segment.p_vaddr + segment.p_filesz
    })
}

#[test]
fn a_rewritten_program_can_be_stripped() {
    if !require_tools(&["gcc", "strip", "objcopy"]) {
        return;
    }
    let dir = test_dir();
    for link in ["-pie", "-no-pie", "-static"] {
        let name = format!("program{link}");
        let original = compile_bin_flags(dir.path(), &name, PROGRAM, &["-O1", link]);
        let rewritten = dir.path().join(format!("{name}.rewritten"));
        truant::rewrite(&coverage_config(&original, &rewritten)).expect("rewrite");
        assert_sections_describe_the_new_segment(&rewritten);

        // Every file is run under the same name: the start-up code of a static program
        // works on the path it was started with, and a longer path is more coverage.
        let place = dir.path().join("program");
        let run_at_place = |file: &Path| {
            std::fs::copy(file, &place).unwrap();
            run(Command::new(&place).args(["12", "a-b"]))
        };
        let expected = run_at_place(&rewritten);
        assert_eq!(expected.stdout, "total=212\n", "{link}: {expected:?}");
        assert_eq!(expected.code, Some(0), "{link}");
        assert!(!expected.edges.is_empty(), "{link}: no coverage reported");

        for tool in TOOLS {
            let stripped = processed(&rewritten, tool);
            let run = run_at_place(&stripped);
            if link == "-static" {
                // The C library is part of a static program, and how often some of its
                // blocks run depends on where the system put the stack and the heap this
                // time. What the program does is the same, and so is nearly all of the map.
                assert_eq!(
                    (&run.stdout, run.code),
                    (&expected.stdout, expected.code),
                    "{link}, after {tool:?}: {}",
                    run.stderr
                );
                let (now, before) = (run.edges.len(), expected.edges.len());
                assert!(
                    now.abs_diff(before) * 20 <= before,
                    "{link}, after {tool:?}: {now} edges, {before} before"
                );
            } else {
                assert_eq!(run, expected, "{link}, after {tool:?}");
            }
            // It is still known as the output of a rewrite.
            let again = dir.path().join("again");
            let err = truant::rewrite(&coverage_config(&stripped, &again))
                .expect_err("a second rewrite must be refused");
            assert!(
                matches!(err, truant::TruantError::AlreadyRewritten),
                "{link}, after {tool:?}: {err}"
            );
        }
    }
}

#[test]
fn a_rewritten_shared_library_can_be_stripped() {
    if !require_tools(&["gcc", "strip", "objcopy"]) {
        return;
    }
    let dir = test_dir();
    let host = compile_bin_flags(dir.path(), "host", HOST, &["-O1", "-ldl"]);

    // How the init code of a library gets called depends on what its dynamic section has
    // to offer: an entry for an init function to replace, a spare entry to turn into one,
    // or neither, and then the section is moved into the new segment with one more entry.
    let variants: [(&str, &[&str]); 3] = [
        ("init", &[]),
        ("spare", &["-nostartfiles"]),
        ("moved", &["-nostartfiles", "-Wl,--spare-dynamic-tags=0"]),
    ];
    let mut moved = 0;
    for (name, flags) in variants {
        let mut all_flags = vec!["-O1", "-shared", "-fPIC"];
        all_flags.extend_from_slice(flags);
        let original = compile_bin_flags(dir.path(), &format!("lib{name}.so"), LIBRARY, &all_flags);
        let rewritten = dir.path().join(format!("lib{name}.rewritten.so"));
        truant::rewrite(&coverage_config(&original, &rewritten)).expect("rewrite");
        assert_sections_describe_the_new_segment(&rewritten);
        moved += usize::from(dynamic_section_was_moved(&rewritten));

        let place = dir.path().join("library.so");
        let run_at_place = |file: &Path| {
            std::fs::copy(file, &place).unwrap();
            run(Command::new(&host).arg(&place))
        };
        let expected = run_at_place(&rewritten);
        assert_eq!(expected.stdout, "work=12\n", "{name}: {expected:?}");
        assert!(!expected.edges.is_empty(), "{name}: no coverage reported");

        for tool in TOOLS {
            let stripped = processed(&rewritten, tool);
            assert_eq!(run_at_place(&stripped), expected, "{name}, after {tool:?}");
        }
    }
    assert_eq!(
        moved, 1,
        "one of the libraries was meant to have its dynamic section moved"
    );
}

/// A file without a note segment to turn into the new segment gets its program header
/// entry another way (see `phdr_e2e.rs`). Where the table stays in its place, the result
/// can be stripped like any other.
#[test]
fn a_program_that_got_its_header_entry_another_way_can_be_stripped() {
    if !require_tools(&["gcc", "strip", "objcopy"]) {
        return;
    }
    let dir = test_dir();
    type Edit = fn(&[u8]) -> Vec<u8>;
    // What is done to the note entries, where the linker is to put the code, and what the
    // table has more afterwards: entries, and loadable segments among them.
    type Way = (&'static str, Edit, &'static [&'static str], (usize, usize));
    let edits: [Way; 3] = [
        ("a spare entry", notes_to_null, &[], (0, 1)),
        (
            "two segments in one entry",
            notes_to_unknown,
            &[CODE_APART],
            (0, 0),
        ),
        ("an entry appended in place", notes_deleted, &[], (1, 1)),
    ];
    for (what, edit, layout, more) in edits {
        for link in ["-pie", "-no-pie"] {
            let flags = [&["-O1", link], layout].concat();
            let built = compile_bin_flags(dir.path(), "built", PROGRAM, &flags);
            let before = edit(&std::fs::read(&built).unwrap());
            if layout == [CODE_APART] && !headers_and_code_are_two_segments(&before) {
                eprintln!("SKIP {what} {link}: this linker does not keep the code apart");
                continue;
            }
            let edited = dir.path().join("edited");
            std::fs::write(&edited, &before).unwrap();
            let rewritten = dir.path().join("rewritten");
            truant::rewrite(&coverage_config(&edited, &rewritten)).expect("rewrite");
            assert_sections_describe_the_new_segment(&rewritten);
            let after = std::fs::read(&rewritten).unwrap();
            assert_eq!(
                phoff(&after),
                phoff(&before),
                "{what} {link}: the table moved"
            );
            let size = |image: &[u8]| (usize::from(phnum(image)), load_addresses(image).len());
            assert_eq!(
                size(&after),
                (size(&before).0 + more.0, size(&before).1 + more.1),
                "{what} {link}: the entry came from elsewhere"
            );

            let place = dir.path().join("program");
            let run_at_place = |file: &Path| {
                std::fs::copy(file, &place).unwrap();
                run(Command::new(&place).args(["12", "a-b"]))
            };
            let expected = run_at_place(&rewritten);
            assert_eq!(
                expected.stdout, "total=212\n",
                "{what} {link}: {expected:?}"
            );
            assert!(!expected.edges.is_empty(), "{what} {link}: no coverage");
            for tool in TOOLS {
                let stripped = processed(&rewritten, tool);
                assert_eq!(
                    run_at_place(&stripped),
                    expected,
                    "{what} {link}, after {tool:?}"
                );
            }
        }
    }
}

/// When the program header table had to move into the new segment, the section headers
/// still describe the segment. (binutils cannot write such a file: its tools put the table
/// behind the ELF header, where there was no room for it. The README says so.)
///
/// The table of a file moves when it has no entry to spare and no two segments that can
/// share one: the programs have their code in the segment of their headers.
#[test]
fn a_moved_program_header_table_is_inside_the_described_segment() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    for link in ["-pie", "-no-pie", "-static"] {
        let flags = ["-O1", link, CODE_WITH_THE_HEADERS];
        let built = compile_bin_flags(dir.path(), "built", PROGRAM, &flags);
        let edited = dir.path().join("edited");
        std::fs::write(&edited, notes_to_unknown(&std::fs::read(&built).unwrap())).unwrap();
        let rewritten = dir.path().join("rewritten");
        truant::rewrite(&coverage_config(&edited, &rewritten)).expect("rewrite");
        assert_sections_describe_the_new_segment(&rewritten);
        assert!(
            phoff(&std::fs::read(&rewritten).unwrap()) != phoff(&std::fs::read(&edited).unwrap()),
            "{link}: the table was meant to move"
        );
    }
}
