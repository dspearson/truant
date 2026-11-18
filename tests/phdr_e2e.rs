//! The rewrite needs one more program header entry. Where it comes from must not damage
//! the binary.
//!
//! Normally a `PT_NOTE` is repurposed. Without one, the new entry used to be written
//! directly after the program header table, over whatever follows: `.interp` in a
//! dynamic executable, which then no longer ran. The strategies, in order: reuse a spare
//! entry, append in unused bytes, and otherwise move the table into the new segment.

mod common;

use common::*;

const PROGRAM: &str = "#include <stdio.h>\n\
    int main(int argc, char **argv) { printf(\"phdr test %d\\n\", argc); return 7; }\n";

/// How the rewrite found room for its extra program header entry.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// A spare entry was reused: same table, same entry count.
    Spare,
    /// One entry was appended to the table where it already was.
    InPlace,
    /// The table was moved (into the new segment) to make room for one more entry.
    Moved,
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn placement(before: &[u8], after: &[u8]) -> Placement {
    if phoff(before) != phoff(after) {
        assert_eq!(
            phnum(after),
            phnum(before) + 1,
            "a moved table gains one entry"
        );
        Placement::Moved
    } else if phnum(after) == phnum(before) {
        Placement::Spare
    } else {
        assert_eq!(
            phnum(after),
            phnum(before) + 1,
            "an appended table gains one entry"
        );
        Placement::InPlace
    }
}

/// For each link style, build the program, remove its notes in the given way, rewrite it
/// and require both that the result behaves like the edited original and that the room
/// was found the expected way.
///
/// A moved table needs Linux 5.18 or later: older kernels derive `AT_PHDR` from the first
/// `PT_LOAD` and would hand the program a table that is not there.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn check(name: &str, edit: fn(&[u8]) -> Vec<u8>, expected: Placement) {
    for link in [["-pie"].as_slice(), &["-no-pie"], &["-static"]] {
        let dir = test_dir();
        let built = compile_bin_flags(dir.path(), "src", PROGRAM, link);
        let edited_path = dir.path().join("edited");
        let data = std::fs::read(&built).unwrap();
        std::fs::write(&edited_path, edit(&data)).unwrap();
        make_executable(&edited_path);

        // The edited program must itself run, otherwise the comparison proves nothing.
        let baseline = run_capture(&edited_path, &[]);
        assert_eq!(
            baseline.code,
            Some(7),
            "{name} {link:?}: {}",
            baseline.describe()
        );

        let rewritten = dir.path().join("rewritten");
        rewrite_coverage(&edited_path, &rewritten);
        assert_same_behaviour(&edited_path, &rewritten, &[]);

        let before = std::fs::read(&edited_path).unwrap();
        let after = std::fs::read(&rewritten).unwrap();
        assert_eq!(
            placement(&before, &after),
            expected,
            "{name} {link:?}: unexpected table placement"
        );
    }
}

#[cfg(unix)]
fn make_executable(path: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_spare_null_entry_is_reused() {
    if !require_tools(&["gcc"]) {
        return;
    }
    check("notes->null", notes_to_null, Placement::Spare);
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn an_entry_is_appended_only_into_provably_unused_space() {
    if !require_tools(&["gcc"]) {
        return;
    }
    check("notes deleted", notes_deleted, Placement::InPlace);
}

/// The running kernel as (major, minor), from `/proc/sys/kernel/osrelease`.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn kernel_version() -> Option<(u32, u32)> {
    let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").ok()?;
    let mut parts = release.trim().split(['.', '-']);
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn the_table_moves_when_there_is_no_room() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // Older kernels hand the program `AT_PHDR = load address + e_phoff`, which is wrong
    // once the table lives in another segment.
    if kernel_version().is_some_and(|v| v < (5, 18)) {
        eprintln!("skipping: a moved program header table needs Linux 5.18 or later");
        return;
    }
    check("notes->unknown", notes_to_unknown, Placement::Moved);
}

/// A library whose dynamic section has neither an entry for init code nor a spare one gets
/// both in a copy of the section in the new segment, and the program header that says
/// where the dynamic section is points at the copy. When the program header table has to
/// move as well, the table the loader reads has to be the one that says so. The table was
/// copied first: the loader read the section the file came with, and the code that finds
/// the coverage map never ran.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_moved_table_says_where_a_moved_dynamic_section_is() {
    use goblin::elf::dynamic::DT_INIT;
    use goblin::elf::program_header::PT_DYNAMIC;
    use std::process::Command;

    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let source = dir.path().join("lib.c");
    std::fs::write(&source, "int answer(void) { return 42; }\n").unwrap();
    // (where PT_DYNAMIC says the section is, its DT_INIT, whether it ends with its last
    // entry)
    let dynamic = |image: &[u8]| {
        let elf = goblin::elf::Elf::parse(image).unwrap();
        let header = elf
            .program_headers
            .iter()
            .find(|ph| ph.p_type == PT_DYNAMIC)
            .expect("PT_DYNAMIC");
        let tags: Vec<u64> = image[header.file_range()]
            .as_chunks::<16>()
            .0
            .iter()
            .map(|entry| u64::from_le_bytes(entry[..8].try_into().unwrap()))
            .collect();
        let dyns = &elf.dynamic.as_ref().expect("a dynamic section").dyns;
        let init = dyns.iter().find(|e| e.d_tag == DT_INIT).map(|e| e.d_val);
        let full = tags.iter().position(|&tag| tag == 0) == Some(tags.len() - 1);
        (header.p_vaddr, init, full)
    };
    // No start files: no `_init`, so no DT_INIT. How many entries GNU ld leaves behind the
    // end of the section for a number it is given depends on the file: take what gives
    // none.
    let built = dir.path().join("built.so");
    let original = ["-Wl,--spare-dynamic-tags=1", "-Wl,--spare-dynamic-tags=0"]
        .into_iter()
        .find_map(|spare| {
            let linked = Command::new("gcc")
                .args(["-shared", "-fPIC", "-nostartfiles", spare, "-o"])
                .arg(&built)
                .arg(&source)
                .output()
                .expect("gcc");
            let image = linked
                .status
                .success()
                .then(|| notes_to_unknown(&std::fs::read(&built).unwrap()))?;
            let (_, init, full) = dynamic(&image);
            (init.is_none() && full).then_some(image)
        });
    let Some(original) = original else {
        eprintln!("SKIP: this linker leaves spare entries in every dynamic section");
        return;
    };
    let (was_at, _, _) = dynamic(&original);
    let library = dir.path().join("lib.so");
    std::fs::write(&library, &original).unwrap();
    let rewritten = dir.path().join("lib.rw.so");
    let result = rewrite_coverage(&library, &rewritten);

    let image = std::fs::read(&rewritten).unwrap();
    assert_ne!(
        phoff(&image),
        phoff(&original),
        "the table was meant to move"
    );
    let new_segment = result.segment_va..result.segment_va + result.segment_size;
    let (is_at, init, _) = dynamic(&image);
    assert_ne!(is_at, was_at, "the loader is sent to the copy");
    assert!(
        new_segment.contains(&is_at),
        "0x{is_at:x} in {new_segment:x?}"
    );
    let init = init.expect("the copy has a DT_INIT");
    assert!(
        new_segment.contains(&init),
        "0x{init:x} in {new_segment:x?}"
    );

    // The loader takes the file, runs its init code, and the library works.
    let host_source = dir.path().join("host.c");
    std::fs::write(
        &host_source,
        "#include <dlfcn.h>\n\
         int main(int argc, char **argv) {\n\
             void *lib = argc > 1 ? dlopen(argv[1], RTLD_NOW) : 0;\n\
             int (*answer)(void) = lib ? (int (*)(void))dlsym(lib, \"answer\") : 0;\n\
             return answer ? answer() : 1;\n\
         }\n",
    )
    .unwrap();
    let host = dir.path().join("host");
    let compiled = Command::new("gcc")
        .arg("-o")
        .arg(&host)
        .arg(&host_source)
        .arg("-ldl")
        .status()
        .expect("gcc");
    assert!(compiled.success(), "compile the host");
    for file in [&library, &rewritten] {
        let out = output_retrying(Command::new(&host).arg(file));
        assert_eq!(out.status.code(), Some(42), "{}", file.display());
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn relocatable_objects_and_core_files_are_rejected() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let src = dir.path().join("o.c");
    std::fs::write(&src, "int f(void) { return 1; }\n").unwrap();
    let obj = dir.path().join("o.o");
    assert!(
        std::process::Command::new("gcc")
            .args(["-c", "-o"])
            .arg(&obj)
            .arg(&src)
            .status()
            .unwrap()
            .success()
    );
    let err = truant::rewrite(&coverage_config(&obj, &dir.path().join("out")))
        .expect_err("an object file cannot be rewritten");
    assert!(
        format!("{err:#}").contains("unsupported ELF type"),
        "{err:#}"
    );
}
