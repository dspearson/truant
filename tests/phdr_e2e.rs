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
        // The new segment is the highest, so its entry has to be the last of the loadable
        // ones, wherever the entry it was made from stood.
        let loads = load_addresses(&after);
        assert!(
            loads.is_sorted(),
            "{name} {link:?}: the loadable segments are not in the order of their addresses: \
             {loads:x?}"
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
    let host = host_that_asks(dir.path());
    for file in [&library, &rewritten] {
        let out = output_retrying(Command::new(&host).arg(file));
        assert_eq!(out.status.code(), Some(42), "{}", file.display());
    }
}

/// A program that loads the library it is given, calls its `answer` and exits with what
/// that returns (with 1 when the library cannot be loaded, and says why).
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn host_that_asks(dir: &std::path::Path) -> std::path::PathBuf {
    let source = dir.join("host.c");
    std::fs::write(
        &source,
        "#include <dlfcn.h>\n\
         #include <stdio.h>\n\
         int main(int argc, char **argv) {\n\
             void *lib = argc > 1 ? dlopen(argv[1], RTLD_NOW) : 0;\n\
             int (*answer)(void) = lib ? (int (*)(void))dlsym(lib, \"answer\") : 0;\n\
             if (!answer) fprintf(stderr, \"%s\\n\", dlerror());\n\
             return answer ? answer() : 1;\n\
         }\n",
    )
    .unwrap();
    let host = dir.join("host");
    let compiled = std::process::Command::new("gcc")
        .arg("-o")
        .arg(&host)
        .arg(&source)
        .arg("-ldl")
        .status()
        .expect("gcc");
    assert!(compiled.success(), "compile the host");
    host
}

/// Go's linker writes its note entry in front of the loadable segments. The rewrite turns
/// the first note entry into the entry of its new segment, which lies above all others:
/// the table then named the highest segment first. Linux since 5.18 does not mind for a
/// program (older kernels sized the mapping of a position-independent one from the first
/// and the last entry and could not start it); the segments have to be in order all the
/// same.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_note_entry_in_front_of_the_segments_leaves_them_in_order() {
    if !require_tools(&["gcc"]) {
        return;
    }
    check("notes first", notes_first, Placement::Spare);
}

/// The loader of glibc sizes the mapping of a library from its first and its last
/// loadable segment, in the order of the table. A rewritten library whose note entry had
/// stood in front of them was refused: "failed to map segment from shared object".
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_library_whose_note_entry_stands_first_still_loads() {
    use std::process::Command;

    const PT_LOAD: u32 = 1;
    const PT_NOTE: u32 = 4;
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let source = dir.path().join("lib.c");
    std::fs::write(&source, "int answer(void) { return 42; }\n").unwrap();
    let built = dir.path().join("built.so");
    let linked = Command::new("gcc")
        .args(["-shared", "-fPIC", "-o"])
        .arg(&built)
        .arg(&source)
        .status()
        .expect("gcc");
    assert!(linked.success(), "link the library");
    let original = notes_first(&std::fs::read(&built).unwrap());
    let place = |wanted: u32| {
        phdr_types_and_addresses(&original)
            .iter()
            .position(|&(ty, _)| ty == wanted)
    };
    assert!(
        place(PT_NOTE).is_some() && place(PT_NOTE) < place(PT_LOAD),
        "the library was meant to have a note entry in front of its segments"
    );
    let library = dir.path().join("lib.so");
    std::fs::write(&library, &original).unwrap();
    let rewritten = dir.path().join("lib.rw.so");
    rewrite_coverage(&library, &rewritten);

    let image = std::fs::read(&rewritten).unwrap();
    assert_eq!(placement(&original, &image), Placement::Spare);
    let loads = load_addresses(&image);
    assert!(
        loads.is_sorted(),
        "the loadable segments are not in the order of their addresses: {loads:x?}"
    );
    let host = host_that_asks(dir.path());
    for file in [&library, &rewritten] {
        let out = output_retrying(Command::new(&host).arg(file));
        assert_eq!(
            out.status.code(),
            Some(42),
            "{}: {}",
            file.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Finds its own build ID the way a running program does: through the `PT_NOTE` entries of
/// the object that holds the function (Mesa names its shader cache after it this way, and
/// its Vulkan driver for Intel hardware does not start without one).
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const BUILD_ID_PROGRAM: &str = r#"
#define _GNU_SOURCE
#include <link.h>
#include <stdio.h>
#include <string.h>

static int look(struct dl_phdr_info *info, size_t size, void *out)
{
    (void)size;
    int mine = 0;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        ElfW(Addr) start = info->dlpi_addr + ph->p_vaddr;
        if (ph->p_type == PT_LOAD && (ElfW(Addr))look >= start && (ElfW(Addr))look < start + ph->p_memsz)
            mine = 1;
    }
    if (!mine) return 0;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_NOTE) continue;
        const char *p = (const char *)(info->dlpi_addr + ph->p_vaddr), *end = p + ph->p_memsz;
        size_t align = ph->p_align == 8 ? 8 : 4;
        while (p + sizeof(ElfW(Nhdr)) <= end) {
            const ElfW(Nhdr) *n = (const ElfW(Nhdr) *)p;
            const char *name = p + sizeof *n;
            const unsigned char *desc =
                (const unsigned char *)name + ((n->n_namesz + align - 1) & ~(align - 1));
            if (n->n_type == NT_GNU_BUILD_ID && n->n_namesz == 4 && !memcmp(name, "GNU", 4)) {
                char *o = out;
                for (unsigned k = 0; k < n->n_descsz && k < 20; k++) o += sprintf(o, "%02x", desc[k]);
                return 1;
            }
            p = (const char *)desc + ((n->n_descsz + align - 1) & ~(align - 1));
        }
    }
    return 1;
}

int main(void)
{
    char id[64] = "";
    dl_iterate_phdr(look, id);
    if (!id[0]) { puts("no build ID found"); return 1; }
    printf("build ID %s\n", id);
    return 0;
}
"#;

/// The note entry that becomes the entry of the new segment is no longer a note entry, and
/// a running program does not find its notes through the program headers any more. The
/// first note entry used to be taken, which in most programs of a current Debian is the
/// entry of the build ID, although the entry next to it repeats what `PT_GNU_PROPERTY`
/// says and costs nothing.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_program_still_finds_its_own_build_id() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for link in [["-pie"].as_slice(), &["-no-pie"], &["-static"]] {
        let dir = test_dir();
        let flags = [link, &["-Wl,--build-id"]].concat();
        let built = compile_bin_flags(dir.path(), "bid", BUILD_ID_PROGRAM, &flags);
        let (image, notes) = build_id_entry_first(&std::fs::read(&built).unwrap());
        if notes < 2 {
            eprintln!(
                "SKIP {link:?}: this linker writes one note entry, and a file with no other \
                 entry to spare loses that one"
            );
            continue;
        }
        let original = dir.path().join("original");
        std::fs::write(&original, image).unwrap();
        make_executable(&original);
        let baseline = run_capture(&original, &[]);
        assert!(
            baseline.code == Some(0) && baseline.stdout.starts_with(b"build ID "),
            "{link:?}: {}",
            baseline.describe()
        );

        let rewritten = dir.path().join("rewritten");
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);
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
