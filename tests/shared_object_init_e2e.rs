//! The init code of a rewritten shared object finds the coverage bitmap through
//! /proc/self/environ, reading it in 8 KiB chunks. The variable can be anywhere in it,
//! including across the boundary between two reads, and the id must still be found.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use common::*;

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
    return work(10) == 12345 ? 1 : 0;
}
"#;

/// Run the host against `library` in an environment where `__AFL_SHM_ID` starts at byte
/// `offset` of /proc/self/environ, followed by `tail` more bytes of other variables, and
/// return the number of edges that were recorded.
fn edges_with_variable_at(host: &Path, library: &Path, offset: usize, tail: usize) -> usize {
    // The environment is "A_PAD=<padding>\0__AFL_SHM_ID=<id>\0Z_TAIL=<tail>\0" (sorted by name).
    const BEFORE: usize = "A_PAD=".len() + 1;
    assert!(offset == 0 || offset >= BEFORE);
    let shm = Shm::new();
    let mut cmd = Command::new(host);
    cmd.arg(library).env_clear();
    if offset > 0 {
        cmd.env("A_PAD", "x".repeat(offset - BEFORE));
    }
    cmd.env("__AFL_SHM_ID", shm.id().to_string());
    if tail > 0 {
        cmd.env("Z_TAIL", "y".repeat(tail));
    }
    let out = run_command_with_limit(cmd, Duration::from_secs(10));
    assert!(!out.timed_out, "offset {offset}: hung");
    assert_eq!(out.code, Some(0), "offset {offset}: {}", out.describe());
    shm.edges()
}

fn build() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let dir = test_dir();
    let library = compile_so(dir.path(), "libwork", LIBRARY);
    let host = compile_bin_flags(dir.path(), "host", HOST, &["-ldl"]);
    let rewritten = dir.path().join("libwork.rewritten.so");
    rewrite_coverage(&library, &rewritten);
    (dir, host, rewritten)
}

#[test]
fn the_bitmap_is_found_wherever_the_variable_sits_in_a_small_environment() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (_dir, host, library) = build();
    assert!(edges_with_variable_at(&host, &library, 0, 0) > 0);
    assert!(edges_with_variable_at(&host, &library, 100, 0) > 0);
    assert!(edges_with_variable_at(&host, &library, 0, 30) > 0);
    assert!(edges_with_variable_at(&host, &library, 100, 3) > 0);
}

#[test]
fn the_bitmap_is_found_when_the_variable_straddles_a_read_boundary() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (_dir, host, library) = build();
    // The init code reads 8192 bytes at a time. Put the start of the variable at every
    // offset from well before the boundary to just after it: the 13-byte prefix, the
    // digits and the terminator are cut at every possible place. Several used to be lost.
    // Once with nothing after the variable, once with more variables behind it.
    for tail in [0, 40] {
        let missed: Vec<usize> = (8192 - 40..=8192 + 10)
            .filter(|&offset| edges_with_variable_at(&host, &library, offset, tail) == 0)
            .collect();
        assert!(
            missed.is_empty(),
            "no coverage when the variable starts at offsets {missed:?} (tail {tail})"
        );
    }
}

#[test]
fn the_bitmap_is_found_deep_into_a_large_environment() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (_dir, host, library) = build();
    for offset in [8192 * 2 - 5, 8192 * 3 + 1, 50_000, 120_000] {
        assert!(
            edges_with_variable_at(&host, &library, offset, 25) > 0,
            "variable at offset {offset}"
        );
    }
}

#[test]
fn without_the_variable_the_library_still_loads_and_runs() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let (_dir, host, library) = build();
    // An empty environment, one of exactly the prefix length, and one longer than a read.
    for pad in [None, Some(0), Some(5), Some(8192), Some(30_000)] {
        let mut cmd = Command::new(&host);
        cmd.arg(&library).env_clear();
        if let Some(len) = pad {
            cmd.env("A_PAD", "x".repeat(len));
        }
        let out = run_command_with_limit(cmd, Duration::from_secs(10));
        assert!(!out.timed_out, "pad {pad:?}: hung");
        assert_eq!(out.code, Some(0), "pad {pad:?}: {}", out.describe());
    }
}

/// Run the host against `library` with a coverage map: the number of edges that were
/// recorded, and what the run wrote to stderr.
fn edges_and_stderr(host: &Path, library: &Path) -> (usize, String) {
    let shm = Shm::new();
    let mut cmd = Command::new(host);
    cmd.arg(library)
        .env_clear()
        .env("__AFL_SHM_ID", shm.id().to_string());
    let out = run_command_with_limit(cmd, Duration::from_secs(10));
    assert!(!out.timed_out, "hung");
    assert_eq!(out.code, Some(0), "{}", out.describe());
    (
        shm.edges(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The section header of the dynamic section points somewhere else than the program
/// header does (here: at nothing, behind the end of the file's contents, and without the
/// flag of a section that is loaded: a header that claims to be loaded and is not where
/// the segments are gets the whole file refused). A loader goes by the program header,
/// and the library loads. The rewrite went by the section header: the address of the
/// init code was written to where that pointed, the entry the loader reads was left as it
/// was, and the library recorded nothing.
#[test]
fn the_init_code_is_entered_in_the_dynamic_section_the_loader_reads() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let library = compile_so(dir.path(), "libwork", LIBRARY);
    let host = compile_bin_flags(dir.path(), "host", HOST, &["-ldl"]);

    let mut image = std::fs::read(&library).unwrap();
    let elf = goblin::elf::Elf::parse(&image).unwrap();
    let index = elf
        .section_headers
        .iter()
        .position(|sh| sh.sh_type == goblin::elf::section_header::SHT_DYNAMIC)
        .expect(".dynamic");
    let header = elf.header.e_shoff as usize + index * 64;
    let elsewhere = image.len();
    const NOTHING: [u8; 512] = [0; 512];
    image.extend_from_slice(&NOTHING);
    // sh_flags is at 8, sh_offset at 24, sh_size at 32.
    image[header + 8..header + 16].copy_from_slice(&0u64.to_le_bytes());
    image[header + 24..header + 32].copy_from_slice(&(elsewhere as u64).to_le_bytes());
    image[header + 32..header + 40].copy_from_slice(&(NOTHING.len() as u64).to_le_bytes());
    let odd = dir.path().join("libodd.so");
    std::fs::write(&odd, &image).unwrap();
    assert_eq!(
        edges_and_stderr(&host, &odd),
        (0, String::new()),
        "it loads"
    );

    let rewritten = dir.path().join("libodd.rewritten.so");
    rewrite_coverage(&odd, &rewritten);
    let (edges, _) = edges_and_stderr(&host, &rewritten);
    assert!(edges > 0, "the init code found the map");
    let output = std::fs::read(&rewritten).unwrap();
    assert_eq!(
        output[elsewhere..elsewhere + NOTHING.len()],
        NOTHING,
        "what the section header points at was not the rewrite's to change"
    );
}

/// A dynamic section with two entries for init code. A loader takes the last entry of a
/// kind, so the function of the second one is what runs when the library is loaded. The
/// rewritten library has to run it as well, after its own init code: taking the first
/// entry for the one that counts either leaves the loader with the function it had (and
/// the library records nothing), or sends it to the wrong function afterwards.
#[test]
fn of_two_init_entries_the_one_the_loader_takes_counts() {
    if !require_tools(&["gcc", "nm"]) {
        return;
    }
    let dir = test_dir();
    let source = format!(
        "{LIBRARY}\n#include <unistd.h>\nvoid said_at_load(void) {{ write(2, \"I\", 1); }}\n"
    );
    let library = compile_so(dir.path(), "libwork", &source);
    let host = compile_bin_flags(dir.path(), "host", HOST, &["-ldl"]);
    let said_at_load = find_symbol_va(&library, "said_at_load").expect("the symbol");

    // A second DT_INIT where the section ended, and the end in the spare entry behind it.
    let mut image = std::fs::read(&library).unwrap();
    let elf = goblin::elf::Elf::parse(&image).unwrap();
    let dynamic = elf
        .program_headers
        .iter()
        .find(|ph| ph.p_type == goblin::elf::program_header::PT_DYNAMIC)
        .expect("PT_DYNAMIC")
        .file_range();
    let tag_at = |image: &[u8], entry: usize| {
        let at = dynamic.start + entry * 16;
        (at + 16 <= dynamic.end).then(|| u64::from_le_bytes(image[at..at + 8].try_into().unwrap()))
    };
    let end = (0..)
        .find(|&entry| tag_at(&image, entry).is_none_or(|tag| tag == 0))
        .unwrap();
    if tag_at(&image, end) != Some(0) || tag_at(&image, end + 1) != Some(0) {
        eprintln!("SKIP: no spare entry in the dynamic section to put a second DT_INIT in");
        return;
    }
    assert!(
        (0..end).any(|entry| tag_at(&image, entry) == Some(goblin::elf::dynamic::DT_INIT)),
        "the library has a DT_INIT of its own"
    );
    let at = dynamic.start + end * 16;
    image[at..at + 8].copy_from_slice(&goblin::elf::dynamic::DT_INIT.to_le_bytes());
    image[at + 8..at + 16].copy_from_slice(&said_at_load.to_le_bytes());
    let two = dir.path().join("libtwo.so");
    std::fs::write(&two, &image).unwrap();
    assert_eq!(
        edges_and_stderr(&host, &two),
        (0, "I".to_string()),
        "the loader runs the function of the last entry"
    );

    let rewritten = dir.path().join("libtwo.rewritten.so");
    rewrite_coverage(&two, &rewritten);
    let (edges, stderr) = edges_and_stderr(&host, &rewritten);
    assert!(edges > 0, "the init code found the map");
    assert_eq!(stderr, "I", "and the function the loader ran still runs");
}

/// The loader of this system's programs, for a `.interp` section.
#[cfg(target_arch = "x86_64")]
const LOADER: &str = "/lib64/ld-linux-x86-64.so.2";
#[cfg(target_arch = "aarch64")]
const LOADER: &str = "/lib/ld-linux-aarch64.so.1";

/// A program that loads the library it is given and does nothing else.
const LOADS: &str = r#"
#include <dlfcn.h>
int main(int argc, char **argv)
{
    (void)argc;
    return dlopen(argv[1], RTLD_NOW) ? 0 : 2;
}
"#;

/// A library that offers no function, only a number to look at: it does its work when it
/// is loaded, and needs the C library for it.
const KEEPS_TO_ITSELF: &str = r#"
#include <unistd.h>
static int work(int x)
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
int result;
__attribute__((visibility("hidden"))) void entry(void) {}
__attribute__((constructor)) static void at_load(void)
{
    result = work((int)(getpid() & 7) + 3);
}
"#;

/// `source` as a shared library `name`, linked with `flags`.
fn library_with(dir: &Path, name: &str, source: &str, flags: &[&str]) -> std::path::PathBuf {
    let c = dir.join(format!("{name}.c"));
    std::fs::write(&c, source).unwrap();
    let library = dir.join(format!("{name}.so"));
    let status = Command::new("gcc")
        .args(["-O1", "-shared", "-fPIC", "-o"])
        .arg(&library)
        .arg(&c)
        .args(flags)
        .status()
        .expect("gcc");
    assert!(status.success(), "{name}: not built");
    library
}

/// The value of the last entry with `tag` in the dynamic section of `image`.
fn dynamic_entry(image: &[u8], tag: u64) -> Option<u64> {
    let elf = goblin::elf::Elf::parse(image).unwrap();
    let dynamic = elf.dynamic.as_ref()?;
    dynamic
        .dyns
        .iter()
        .rfind(|entry| entry.d_tag == tag)
        .map(|entry| entry.d_val)
}

/// A library is not known by having no entry point. Older versions of GNU ld gave every
/// library the start of its code for one, and a plug-in has no name to be loaded by
/// either; a library that can also be run, as the C library can, names a loader and has
/// an entry point that means something. All of these were taken for programs: the init
/// code was hooked to the entry point, which nothing calls in a library that a loader
/// brings into a program, so it never ran.
#[test]
fn a_library_with_an_entry_point_is_rewritten_as_a_library() {
    use goblin::elf::dynamic::{DT_INIT, DT_NEEDED, DT_SONAME};
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let host = compile_bin_flags(dir.path(), "host", HOST, &["-ldl"]);
    let loads = compile_bin_flags(dir.path(), "loads", LOADS, &["-ldl"]);
    // A function of the C library is called, so that the library needs it whatever the
    // linker makes of a library that is named and not used.
    let plugin =
        format!("{LIBRARY}\n#include <unistd.h>\nint whose(void) {{ return (int)getpid(); }}\n");
    let runnable = format!(
        "{plugin}\nconst char loader[] __attribute__((section(\".interp\"))) = \"{LOADER}\";\n"
    );
    /// A library with an entry point, and what else it says about itself: whether it
    /// names a loader, has a name to be loaded by, needs a library, and offers a function
    /// (which `host` calls; `loads` only loads).
    struct Shape<'a> {
        name: &'a str,
        source: &'a str,
        flags: &'a [&'a str],
        loader: bool,
        soname: bool,
        needed: bool,
        offers: bool,
    }
    let shapes = [
        // A plug-in as an older GNU ld linked it.
        Shape {
            name: "plugin",
            source: &plugin,
            flags: &["-Wl,-e,work"],
            loader: false,
            soname: false,
            needed: true,
            offers: true,
        },
        // The same, and it needs nothing.
        Shape {
            name: "alone",
            source: LIBRARY,
            flags: &["-Wl,-e,work", "-nostdlib"],
            loader: false,
            soname: false,
            needed: false,
            offers: true,
        },
        // A library that can be run as well, as the C library can.
        Shape {
            name: "runnable",
            source: &runnable,
            flags: &["-Wl,-e,work", "-Wl,-soname,librunnable.so"],
            loader: true,
            soname: true,
            needed: true,
            offers: true,
        },
        // A plug-in that offers nothing and does its work when it is loaded: that it
        // needs a library is what tells it from a static program.
        Shape {
            name: "keeps-to-itself",
            source: KEEPS_TO_ITSELF,
            flags: &["-Wl,-e,entry"],
            loader: false,
            soname: false,
            needed: true,
            offers: false,
        },
    ];
    for shape in shapes {
        let Shape {
            name,
            source,
            flags,
            loader,
            soname,
            needed,
            offers,
        } = shape;
        let host = if offers { &host } else { &loads };
        let library = library_with(dir.path(), name, source, flags);
        let before = std::fs::read(&library).unwrap();
        let entry = goblin::elf::Elf::parse(&before).unwrap().header.e_entry;
        // The file has the shape that this is about.
        assert_ne!(entry, 0, "{name}: no entry point");
        let names_a_loader = goblin::elf::Elf::parse(&before)
            .unwrap()
            .program_headers
            .iter()
            .any(|ph| ph.p_type == goblin::elf::program_header::PT_INTERP);
        assert_eq!(names_a_loader, loader, "{name}: PT_INTERP");
        assert_eq!(
            dynamic_entry(&before, DT_SONAME).is_some(),
            soname,
            "{name}: DT_SONAME"
        );
        assert_eq!(
            dynamic_entry(&before, DT_NEEDED).is_some(),
            needed,
            "{name}: DT_NEEDED"
        );
        let offered = goblin::elf::Elf::parse(&before)
            .unwrap()
            .dynsyms
            .iter()
            .any(|sym| sym.is_function() && sym.st_shndx != 0);
        assert_eq!(
            offered, offers,
            "{name}: a function in the dynamic symbol table"
        );
        assert_eq!(
            edges_and_stderr(host, &library),
            (0, String::new()),
            "{name}: it loads"
        );

        let rewritten = dir.path().join(format!("{name}.rewritten.so"));
        rewrite_coverage(&library, &rewritten);
        let after = std::fs::read(&rewritten).unwrap();
        assert_eq!(
            goblin::elf::Elf::parse(&after).unwrap().header.e_entry,
            entry,
            "{name}: the entry point was changed, which nothing calls in a library"
        );
        let init = dynamic_entry(&after, DT_INIT);
        assert!(
            init.is_some() && init != dynamic_entry(&before, DT_INIT),
            "{name}: the init code is not what the loader runs (DT_INIT {init:x?})"
        );
        let (edges, stderr) = edges_and_stderr(host, &rewritten);
        assert!(edges > 0, "{name}: nothing recorded. stderr: {stderr}");

        // What is refused for a library is refused for this one.
        let mut persistent = coverage_config(&library, &dir.path().join("persistent.so"));
        persistent.persistent_addr = Some(entry);
        let err = truant::rewrite(&persistent).expect_err("a library has no persistent loop");
        assert!(
            err.to_string().contains("a shared library"),
            "{name}: {err:#}"
        );
        let mut sanitised = coverage_config(&library, &dir.path().join("sanitised.so"));
        sanitised.heap_san = true;
        let err = truant::rewrite(&sanitised).expect_err("a library has no allocator of its own");
        assert!(
            err.to_string().contains("shared library"),
            "{name}: {err:#}"
        );
        #[cfg(feature = "coverage")]
        {
            let mut validated = coverage_config(&library, &dir.path().join("validated.so"));
            validated.validate = true;
            let err = truant::validate(&validated).expect_err("a library is not run");
            assert!(
                format!("{err:#}").contains("is a shared library"),
                "{name}: {err:#}"
            );
        }
    }
}

/// A function that a file only imports is not one that it offers to others, and neither
/// is a variable. The library that keeps to itself imports a function and defines a
/// variable. With the entries that say what it needs made unreadable, it is a file that
/// names no loader, needs nothing and offers no function, and whose entry point lies in
/// its code: what a static program looks like that its linker did not mark as one.
#[test]
fn a_function_that_is_only_imported_is_not_offered() {
    use goblin::elf::dynamic::DT_NEEDED;
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let library = library_with(dir.path(), "keeps", KEEPS_TO_ITSELF, &["-Wl,-e,entry"]);
    let mut image = std::fs::read(&library).unwrap();
    let is_library = |image: &[u8]| {
        truant::elf::ElfContext::parse(image)
            .expect("an ELF file")
            .is_shared_object
    };
    {
        let elf = goblin::elf::Elf::parse(&image).unwrap();
        let imported = |sym: &goblin::elf::Sym| sym.is_function() && sym.st_shndx == 0;
        assert!(elf.dynsyms.iter().any(|sym| imported(&sym)));
        assert!(
            elf.dynsyms
                .iter()
                .all(|sym| !sym.is_function() || imported(&sym))
        );
        let defined = |sym: &goblin::elf::Sym| {
            sym.st_shndx != 0 && elf.dynstrtab.get_at(sym.st_name) == Some("result")
        };
        assert!(
            elf.dynsyms.iter().any(|sym| defined(&sym)),
            "the variable is not in the dynamic symbol table"
        );
    }
    assert!(is_library(&image), "it needs a library");

    let dynamic = goblin::elf::Elf::parse(&image)
        .unwrap()
        .program_headers
        .iter()
        .find(|ph| ph.p_type == goblin::elf::program_header::PT_DYNAMIC)
        .expect("PT_DYNAMIC")
        .file_range();
    // A tag that no loader knows, in the range that is left to systems.
    const UNKNOWN: u64 = 0x6000_0f00;
    for at in dynamic.step_by(16) {
        match u64::from_le_bytes(image[at..at + 8].try_into().unwrap()) {
            0 => break,
            DT_NEEDED => image[at..at + 8].copy_from_slice(&UNKNOWN.to_le_bytes()),
            _ => {}
        }
    }
    assert_eq!(dynamic_entry(&image, DT_NEEDED), None);
    assert!(
        !is_library(&image),
        "what it imports was taken for what it offers"
    );
}

const PROGRAM: &str = r#"
#include <stdio.h>
int main(int argc, char **argv)
{
    (void)argv;
    for (int i = 0; i < 5; i++)
        if (i % 2 == argc % 2)
            puts("tick");
    return 7;
}
"#;

/// The other side: a static PIE is a program, and stays one when its linker left out what
/// linkers of today say about a program (`DF_1_PIE`, and the `DT_DEBUG` entry). It names
/// no loader, needs nothing and offers nothing, and its entry point lies in its code.
#[test]
fn a_static_pie_without_the_marks_of_a_program_is_still_one() {
    use goblin::elf::dynamic::{DF_1_PIE, DT_DEBUG, DT_FLAGS_1};
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let marked = compile_bin_flags(dir.path(), "marked", PROGRAM, &["-O1", "-static-pie"]);
    let mut image = std::fs::read(&marked).unwrap();
    assert!(
        dynamic_entry(&image, DT_FLAGS_1).is_some_and(|flags| flags & DF_1_PIE != 0),
        "the linker here marks a static PIE"
    );
    let dynamic = goblin::elf::Elf::parse(&image)
        .unwrap()
        .program_headers
        .iter()
        .find(|ph| ph.p_type == goblin::elf::program_header::PT_DYNAMIC)
        .expect("PT_DYNAMIC")
        .file_range();
    // A tag that no loader knows, in the range that is left to systems.
    const UNKNOWN: u64 = 0x6000_0f00;
    for at in dynamic.step_by(16) {
        let tag = u64::from_le_bytes(image[at..at + 8].try_into().unwrap());
        let value = u64::from_le_bytes(image[at + 8..at + 16].try_into().unwrap());
        if tag == DT_FLAGS_1 {
            image[at + 8..at + 16].copy_from_slice(&(value & !DF_1_PIE).to_le_bytes());
        } else if tag == DT_DEBUG {
            image[at..at + 8].copy_from_slice(&UNKNOWN.to_le_bytes());
        } else if tag == 0 {
            break;
        }
    }
    assert!(dynamic_entry(&image, DT_FLAGS_1).is_none_or(|flags| flags & DF_1_PIE == 0));
    assert_eq!(dynamic_entry(&image, DT_DEBUG), None);
    let plain = dir.path().join("plain");
    std::fs::write(&plain, &image).unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    assert_same_behaviour(&marked, &plain, &[]);

    for (name, program) in [("marked", &marked), ("plain", &plain)] {
        let rewritten = dir.path().join(format!("{name}.rewritten"));
        rewrite_coverage(program, &rewritten);
        let entry = |path: &Path| {
            goblin::elf::Elf::parse(&std::fs::read(path).unwrap())
                .unwrap()
                .header
                .e_entry
        };
        assert_ne!(
            entry(&rewritten),
            entry(program),
            "{name}: the init code of a program starts at its entry point"
        );
        assert_same_behaviour(program, &rewritten, &[]);
        let shm = Shm::new();
        let mut cmd = Command::new(&rewritten);
        cmd.env_clear().env("__AFL_SHM_ID", shm.id().to_string());
        let out = run_command_with_limit(cmd, Duration::from_secs(10));
        assert_eq!(out.code, Some(7), "{name}: {}", out.describe());
        assert!(shm.edges() > 0, "{name}: nothing recorded");
    }
}
