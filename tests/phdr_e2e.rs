//! The rewrite needs one more program header entry. Where it comes from must not damage
//! the binary.
//!
//! Normally a `PT_NOTE` is repurposed. Without one, the new entry used to be written
//! directly after the program header table, over whatever follows: `.interp` in a
//! dynamic executable, which then no longer ran. The strategies, in order: reuse an entry
//! that nothing misses (a note entry without a build ID, a spare entry), have two
//! loadable segments share an entry, give up the note entry of the build ID, append in
//! unused bytes, and otherwise move the table into the new segment.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use common::*;

const PROGRAM: &str = "#include <stdio.h>\n\
    int main(int argc, char **argv) { printf(\"phdr test %d\\n\", argc); return 7; }\n";

/// How the rewrite found room for its extra program header entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// A spare entry was reused: same table, same entry count.
    Spare,
    /// One entry describes two loadable segments now, and the new segment has the entry
    /// of the second: same table, same entry count, and as many loadable segments as
    /// before.
    Merged,
    /// One entry was appended to the table where it already was.
    InPlace,
    /// The table was moved (into the new segment) to make room for one more entry.
    Moved,
}

fn placement(before: &[u8], after: &[u8]) -> Placement {
    if phoff(before) != phoff(after) {
        assert_eq!(
            phnum(after),
            phnum(before) + 1,
            "a moved table gains one entry"
        );
        Placement::Moved
    } else if phnum(after) == phnum(before) {
        // An entry that was reused is one loadable segment more. Two segments in one
        // entry make up for that.
        if load_addresses(after).len() == load_addresses(before).len() {
            Placement::Merged
        } else {
            Placement::Spare
        }
    } else {
        assert_eq!(
            phnum(after),
            phnum(before) + 1,
            "an appended table gains one entry"
        );
        Placement::InPlace
    }
}

/// For each link style, build the program (with `layout`, which says where the linker is
/// to put the code: [`CODE_APART`], [`CODE_WITH_THE_HEADERS`] or as it likes), remove its
/// notes in the given way, rewrite it and require both that the result behaves like the
/// edited original and that the room was found the expected way.
///
/// A moved table needs Linux 5.18 or later: older kernels derive `AT_PHDR` from the first
/// `PT_LOAD` and would hand the program a table that is not there.
fn check(name: &str, layout: &[&str], edit: fn(&[u8]) -> Vec<u8>, expected: Placement) {
    for style in ["-pie", "-no-pie", "-static"] {
        let dir = test_dir();
        let link = [&[style], layout].concat();
        let built = compile_bin_flags(dir.path(), "src", PROGRAM, &link);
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
        if expected == Placement::Merged {
            assert_the_table_describes_what_it_did(&before, &after, &format!("{name} {link:?}"));
        }
    }
}

fn make_executable(path: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn a_spare_null_entry_is_reused() {
    if !require_tools(&["gcc"]) {
        return;
    }
    check("notes->null", &[], notes_to_null, Placement::Spare);
}

/// (Whether or not two segments of the file could share an entry: an entry in unused
/// bytes costs the file nothing, and two segments in one entry are allowed the same from
/// then on.)
#[test]
fn an_entry_is_appended_only_into_provably_unused_space() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for layout in [CODE_WITH_THE_HEADERS, CODE_APART] {
        check(
            "notes deleted",
            &[layout],
            notes_deleted,
            Placement::InPlace,
        );
    }
}

/// The running kernel as (major, minor), from `/proc/sys/kernel/osrelease`.
fn kernel_version() -> Option<(u32, u32)> {
    let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").ok()?;
    let mut parts = release.trim().split(['.', '-']);
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

/// (With the code in the segment of the headers, as for the appended entry: where two
/// segments can share an entry, the table does not have to move.)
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
    check(
        "notes->unknown",
        &[CODE_WITH_THE_HEADERS],
        notes_to_unknown,
        Placement::Moved,
    );
}

/// A program without a C library: it ends itself with the status that `work` computes.
const ALONE: &str = r#"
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

void _start(void)
{
    long status = work(10) & 0xff;
#if defined(__x86_64__)
    __asm__ volatile("syscall" : : "a"(60L), "D"(status) : "rcx", "r11", "memory");
#elif defined(__aarch64__)
    register long x8 __asm__("x8") = 93;
    register long x0 __asm__("x0") = status;
    __asm__ volatile("svc 0" : : "r"(x8), "r"(x0) : "memory");
#endif
    for (;;) {
    }
}
"#;

/// The room for an appended entry reaches to the end of the page that the table lies in,
/// which can be behind the end of the segment that holds the table: in a program whose
/// first segment is its two headers and nothing else, the table is the last thing in it.
/// The entry was appended and the segment left as long as it was, so the table reached
/// out of it. The kernel and glibc go by the page and saw the whole table. The loader of
/// musl takes such a table for missing, and whatever copies a file segment by segment
/// leaves the entry behind. The segment grows over the entry now.
#[test]
fn an_entry_appended_behind_the_end_of_its_segment_is_taken_into_it() {
    use goblin::elf::program_header::PT_LOAD;
    if !require_tools(&["gcc"]) {
        return;
    }
    // No notes, no unwind tables: nothing but the headers stands in front of the code.
    #[cfg(target_arch = "x86_64")]
    const NO_NOTES: &str = "-fcf-protection=none";
    #[cfg(target_arch = "aarch64")]
    const NO_NOTES: &str = "-mbranch-protection=none";
    let flags = [
        "-O1",
        "-static",
        "-nostdlib",
        "-fno-asynchronous-unwind-tables",
        "-fno-stack-protector",
        NO_NOTES,
        "-Wl,--build-id=none",
        CODE_APART,
    ];
    let dir = test_dir();
    let built = compile_bin_flags(dir.path(), "alone", ALONE, &flags);
    let before = std::fs::read(&built).unwrap();
    let table_end = |image: &[u8]| phoff(image) + u64::from(phnum(image)) * 56;
    let holder = |image: &[u8]| {
        program_headers(image)
            .into_iter()
            .find(|ph| ph.p_type == PT_LOAD && ph.p_offset <= phoff(image))
            .expect("a segment that holds the table")
    };
    // The shape that this is about: the table ends its segment.
    let first = holder(&before);
    assert_eq!(
        (first.p_offset + first.p_filesz, first.p_memsz),
        (table_end(&before), first.p_filesz),
        "the first segment is not the two headers alone: {:x?}",
        program_headers(&before)
    );
    let expected = run_capture(&built, &[]);
    assert_eq!(expected.code, Some(12), "{}", expected.describe());

    let rewritten = dir.path().join("alone.rewritten");
    rewrite_coverage(&built, &rewritten);
    let after = std::fs::read(&rewritten).unwrap();
    assert_eq!(placement(&before, &after), Placement::InPlace);
    let grown = holder(&after);
    assert_eq!(
        (grown.p_offset + grown.p_filesz, grown.p_memsz),
        (table_end(&after), grown.p_filesz),
        "the table reaches out of the segment that holds it: {:x?}",
        program_headers(&after)
    );
    // Nothing else about the segment changed, and no other segment starts in it.
    assert_eq!(
        (grown.p_offset, grown.p_vaddr, grown.p_flags, grown.p_align),
        (first.p_offset, first.p_vaddr, first.p_flags, first.p_align)
    );
    let loads = load_addresses(&after);
    assert!(loads.is_sorted(), "{loads:x?}");
    assert_same_behaviour(&built, &rewritten, &[]);
}

/// The file with its program header table at its end and `count` entries in it: the
/// entries it had, and behind them entries of a type that no loader knows.
fn with_a_table_of(data: &[u8], count: u16) -> Vec<u8> {
    const ENTRY: usize = 56;
    let (old, had) = (phoff(data) as usize, usize::from(phnum(data)));
    let mut out = data.to_vec();
    out.resize(out.len().next_multiple_of(8), 0);
    let table = out.len();
    out.extend_from_slice(&data[old..old + had * ENTRY]);
    for _ in had..usize::from(count) {
        let mut entry = [0u8; ENTRY];
        entry[..4].copy_from_slice(&0x6fff_0001u32.to_le_bytes());
        out.extend_from_slice(&entry);
    }
    out[0x20..0x28].copy_from_slice(&(table as u64).to_le_bytes());
    out[0x38..0x3a].copy_from_slice(&count.to_le_bytes());
    out
}

/// The header of a file has sixteen bits for the number of its program header entries, and
/// 0xffff is no number there (it says that the number is to be read elsewhere). A table
/// of 0xfffd entries without a spare one moves and has 0xfffe afterwards. One of 0xfffe
/// cannot take another: the rewrite wrote 0xffff into the header, and for a table of
/// 0xffff entries a zero (in a debug build it stopped with an overflow). Such a file is
/// refused now.
#[test]
fn a_table_that_is_full_is_not_made_longer() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    // No note entry, no spare one, no two segments for one entry, and a table without a
    // program header entry of its own (a static program has none), so that it can stand
    // anywhere in the file.
    let flags = ["-static", CODE_WITH_THE_HEADERS];
    let built = compile_bin_flags(dir.path(), "src", PROGRAM, &flags);
    let plain = notes_to_unknown(&std::fs::read(&built).unwrap());
    let rewrite = |count: u16| {
        let input = dir.path().join(format!("table-{count:x}"));
        std::fs::write(&input, with_a_table_of(&plain, count)).unwrap();
        let output = dir.path().join(format!("table-{count:x}.cov"));
        let result = truant::rewrite(&coverage_config(&input, &output));
        (result.map(|_| std::fs::read(&output).unwrap()), input)
    };

    let (grown, input) = rewrite(0xfffd);
    let grown = grown.expect("a table of 0xfffd entries can take one more");
    let before = std::fs::read(&input).unwrap();
    assert_eq!(placement(&before, &grown), Placement::Moved);
    assert_eq!(phnum(&grown), 0xfffe);
    assert_eq!(program_headers(&grown).len(), 0xfffe);

    for full in [0xfffe, 0xffff] {
        let (result, _) = rewrite(full);
        let err = result.expect_err("a full table cannot take one more entry");
        assert!(
            format!("{err:#}").contains("cannot take one more"),
            "{full:#x} entries: {err:#}"
        );
        assert!(
            !dir.path().join(format!("table-{full:x}.cov")).exists(),
            "{full:#x} entries: a refused rewrite left an output"
        );
    }
}

/// A program that is nothing but its headers and the instructions that end it with
/// status 0. Its program header table has `entries` entries: one loadable segment that
/// holds the whole file, and behind it entries of a type that no loader knows.
fn tiny_program(entries: u16) -> Vec<u8> {
    const BASE: u64 = 0x40_0000;
    const ENTRY: usize = 56;
    // `exit(0)` as a system call.
    #[cfg(target_arch = "x86_64")]
    const END: (u16, &[u8]) = (62, &[0x31, 0xff, 0xb8, 0x3c, 0, 0, 0, 0x0f, 0x05]);
    #[cfg(target_arch = "aarch64")]
    const END: (u16, &[u8]) = (
        183,
        &[
            0x00, 0x00, 0x80, 0xd2, 0xa8, 0x0b, 0x80, 0xd2, 0x01, 0x00, 0x00, 0xd4,
        ],
    );
    let (machine, code) = END;
    let code_at = 64 + usize::from(entries) * ENTRY;
    let mut file = vec![0u8; code_at];
    file.extend_from_slice(code);
    let len = file.len() as u64;
    file[..8].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]);
    file[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    file[18..20].copy_from_slice(&machine.to_le_bytes());
    file[20..24].copy_from_slice(&1u32.to_le_bytes());
    file[24..32].copy_from_slice(&(BASE + code_at as u64).to_le_bytes());
    file[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    file[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    file[54..56].copy_from_slice(&(ENTRY as u16).to_le_bytes());
    file[56..58].copy_from_slice(&entries.to_le_bytes());
    file[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    let load = &mut file[64..64 + ENTRY];
    load[..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    load[4..8].copy_from_slice(&5u32.to_le_bytes()); // read, execute
    load[16..24].copy_from_slice(&BASE.to_le_bytes());
    load[24..32].copy_from_slice(&BASE.to_le_bytes());
    load[32..40].copy_from_slice(&len.to_le_bytes());
    load[40..48].copy_from_slice(&len.to_le_bytes());
    load[48..56].copy_from_slice(&0x1000u64.to_le_bytes());
    for i in 1..usize::from(entries) {
        let at = 64 + i * ENTRY;
        file[at..at + 4].copy_from_slice(&0x6fff_0001u32.to_le_bytes());
    }
    file
}

/// Linux does not start a program whose program header table is longer than 64 KiB (1170
/// entries), and up to version 6.16 the table has to fit into one page: 73 entries where
/// pages have 4 KiB. A table of 73 entries without a spare one was given a 74th, the
/// rewrite said that it had gone well, and on such a kernel the file could not be started
/// ("Exec format error").
///
/// First what the kernel here does, with programs made by hand, so that the limits rest
/// on more than a reading of its source. Then the rewrite: a table grows up to a limit
/// and not over it, and a table that is over it already (that of no program such a
/// kernel starts: a library can have one) grows as it did.
#[test]
fn a_table_does_not_grow_out_of_what_linux_starts() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    // Whether a program with a table of `entries` entries starts.
    let starts = |entries: u16| {
        let path = dir.path().join(format!("tiny-{entries}"));
        std::fs::write(&path, tiny_program(entries)).unwrap();
        make_executable(&path);
        // A file that was only just written can be "busy" for a moment (another test
        // thread between `fork` and `exec` holds the descriptor it was written through).
        for _ in 0..200 {
            match std::process::Command::new(&path).status() {
                Err(e) if e.raw_os_error() == Some(libc::ETXTBSY) => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                // A caller that goes through `execvp` hands a file that the kernel
                // refuses to the shell, which makes nothing of it either.
                Err(e) => {
                    assert_eq!(e.raw_os_error(), Some(libc::ENOEXEC), "{entries}: {e}");
                    return false;
                }
                Ok(status) => return status.success(),
            }
        }
        panic!("{} stayed busy", path.display());
    };
    for entries in [1, 2, 72, 73] {
        assert!(starts(entries), "{entries} entries: not started");
    }
    assert!(!starts(1171), "a table of more than 64 KiB was started");
    // What lies between depends on the kernel and on the size of its pages.
    eprintln!(
        "Linux {:?}, pages of {} bytes: a table of 74 entries {}, one of 1170 {}",
        kernel_version(),
        // SAFETY: `sysconf` reads a number.
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) },
        if starts(74) { "starts" } else { "is refused" },
        if starts(1170) { "starts" } else { "is refused" },
    );

    let flags = ["-static", CODE_WITH_THE_HEADERS];
    let built = compile_bin_flags(dir.path(), "src", PROGRAM, &flags);
    let plain = notes_to_unknown(&std::fs::read(&built).unwrap());
    let rewrite = |count: u16| {
        let input = dir.path().join(format!("table-{count}"));
        std::fs::write(&input, with_a_table_of(&plain, count)).unwrap();
        let output = dir.path().join(format!("table-{count}.cov"));
        let result = truant::rewrite(&coverage_config(&input, &output));
        (result.map(|_| std::fs::read(&output).unwrap()), output)
    };
    for (count, limit) in [(73, "a page of 4096 bytes"), (1170, "65536 bytes")] {
        let (grown, _) = rewrite(count - 1);
        let grown = grown.unwrap_or_else(|e| panic!("{} entries and one more: {e:#}", count - 1));
        assert_eq!(phnum(&grown), count);
        let (refused, output) = rewrite(count);
        let err = refused.expect_err("one entry more is over the limit");
        assert!(
            format!("{err:#}").contains(&format!("longer than {limit}")),
            "{count} entries: {err:#}"
        );
        assert!(
            !output.exists(),
            "{count} entries: a refused rewrite left an output"
        );
        let (grown, _) = rewrite(count + 1);
        let grown = grown.unwrap_or_else(|e| panic!("{} entries and one more: {e:#}", count + 1));
        assert_eq!(phnum(&grown), count + 2);
    }
}

/// The program headers of an ELF file.
fn program_headers(image: &[u8]) -> Vec<goblin::elf::ProgramHeader> {
    goblin::elf::Elf::parse(image)
        .expect("an ELF file")
        .program_headers
}

/// What a rewrite may do to the program header table of a file that has no entry to
/// spare, where two of its segments can share one:
///
/// * the table is where it was and as long as it was;
/// * every entry that is no loadable segment says what it said and stands in the same
///   order, the note entries among them, and what stood in front of the segments stands
///   there (the entry of a dynamic section that was moved into the new segment aside);
/// * the loadable segments stand in the order of their addresses, the new one last;
/// * every byte that was loaded is loaded at the same address from the same place in the
///   file, and may do at least what it might.
fn assert_the_table_describes_what_it_did(before: &[u8], after: &[u8], what: &str) {
    use goblin::elf::ProgramHeader;
    use goblin::elf::program_header::{PT_DYNAMIC, PT_LOAD, PT_NOTE};
    const NEW_SEGMENT: u64 = u64::from_le_bytes(*b"TRUANT\x00\x01");
    let (old, new) = (program_headers(before), program_headers(after));
    let only = |table: &[ProgramHeader], wanted: fn(&ProgramHeader) -> bool| {
        let chosen: Vec<ProgramHeader> = table.iter().filter(|ph| wanted(ph)).cloned().collect();
        chosen
    };

    assert_eq!(phoff(after), phoff(before), "{what}: the table moved");
    assert_eq!(new.len(), old.len(), "{what}: the length of the table");

    let notes = |table: &[ProgramHeader]| only(table, |ph| ph.p_type == PT_NOTE);
    assert_eq!(notes(&new), notes(&old), "{what}: the note entries");
    let others =
        |table: &[ProgramHeader]| only(table, |ph| ph.p_type != PT_LOAD && ph.p_type != PT_DYNAMIC);
    assert_eq!(
        others(&new),
        others(&old),
        "{what}: the entries that are no loadable segments"
    );
    let in_front = |table: &[ProgramHeader]| {
        let first_load = table.iter().position(|ph| ph.p_type == PT_LOAD);
        table[..first_load.expect("a loadable segment")].to_vec()
    };
    assert_eq!(
        in_front(&new),
        in_front(&old),
        "{what}: the entries in front of the loadable segments"
    );

    let loads = |table: &[ProgramHeader]| only(table, |ph| ph.p_type == PT_LOAD);
    let (old_loads, new_loads) = (loads(&old), loads(&new));
    assert!(
        new_loads.is_sorted_by_key(|ph| ph.p_vaddr),
        "{what}: the loadable segments are not in the order of their addresses: {new_loads:x?}"
    );
    let (added, kept) = new_loads.split_last().expect("loadable segments");
    assert_eq!(
        added.p_paddr, NEW_SEGMENT,
        "{what}: the new segment is not the last loadable one: {new_loads:x?}"
    );
    assert!(
        kept.iter().all(|ph| ph.p_paddr != NEW_SEGMENT),
        "{what}: {new_loads:x?}"
    );
    for was in &old_loads {
        let (start, end) = (was.p_vaddr, was.p_vaddr + was.p_memsz);
        let now = kept
            .iter()
            .find(|now| now.p_vaddr <= start && end <= now.p_vaddr + now.p_memsz)
            .unwrap_or_else(|| {
                panic!("{what}: 0x{start:x}..0x{end:x} is not loaded any more: {kept:x?}")
            });
        assert_eq!(
            now.p_vaddr.wrapping_sub(now.p_offset),
            start.wrapping_sub(was.p_offset),
            "{what}: 0x{start:x} is loaded from another place in the file"
        );
        // What was filled from the file still is, and what was filled with zeros is not
        // filled from the file now.
        let (contents, contents_now) = (start + was.p_filesz, now.p_vaddr + now.p_filesz);
        assert!(
            contents <= contents_now && (contents == end || contents == contents_now),
            "{what}: 0x{start:x}..0x{end:x} has its contents up to 0x{contents:x}, and the \
             segment it is in now up to 0x{contents_now:x}"
        );
        assert_eq!(
            now.p_flags & was.p_flags,
            was.p_flags,
            "{what}: 0x{start:x} may do less than it might"
        );
        assert!(
            now.p_align >= was.p_align,
            "{what}: 0x{start:x} is aligned less strictly than it was"
        );
    }
}

/// A file without a note entry, without a spare one and without room behind its table
/// had the table moved into the new segment (an output that needs Linux 5.18, and that
/// GNU strip turns into a file which does not run). Where two of its segments can share
/// an entry, the table stays as it is.
#[test]
fn two_segments_share_an_entry_before_the_table_moves() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let probe = compile_bin_flags(dir.path(), "probe", PROGRAM, &[CODE_APART]);
    if !headers_and_code_are_two_segments(&std::fs::read(&probe).unwrap()) {
        eprintln!("SKIP: this linker does not keep the code apart from the headers");
        return;
    }
    check(
        "notes->unknown",
        &[CODE_APART],
        notes_to_unknown,
        Placement::Merged,
    );
}

/// A library whose dynamic section has neither an entry for init code nor a spare one gets
/// both in a copy of the section in the new segment, and the program header that says
/// where the dynamic section is points at the copy. When the program header table has to
/// move as well, the table the loader reads has to be the one that says so. The table was
/// copied first: the loader read the section the file came with, and the code that finds
/// the coverage map never ran.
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
    // none. The code goes into the segment of the headers: a library with two segments
    // that can share an entry keeps its table where it is.
    let built = dir.path().join("built.so");
    let original = ["-Wl,--spare-dynamic-tags=1", "-Wl,--spare-dynamic-tags=0"]
        .into_iter()
        .find_map(|spare| {
            let linked = Command::new("gcc")
                .args(["-shared", "-fPIC", "-nostartfiles"])
                .args([CODE_WITH_THE_HEADERS, spare, "-o"])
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
#[test]
fn a_note_entry_in_front_of_the_segments_leaves_them_in_order() {
    if !require_tools(&["gcc"]) {
        return;
    }
    check("notes first", &[], notes_first, Placement::Spare);
}

/// A spare entry in front of the loadable segments is as good as one behind them: the
/// entry of the new segment is put behind the segments whichever entry it was made from.
/// Such an entry was not looked at, and the file had two of its segments share an entry
/// or its table moved, with a spare entry in it.
#[test]
fn a_spare_entry_in_front_of_the_segments_is_reused() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for layout in [CODE_WITH_THE_HEADERS, CODE_APART] {
        check(
            "spare entries first",
            &[layout],
            spare_entries_first,
            Placement::Spare,
        );
    }
}

/// The loader of glibc sizes the mapping of a library from its first and its last
/// loadable segment, in the order of the table. A rewritten library whose note entry had
/// stood in front of them was refused: "failed to map segment from shared object".
///
/// (The library has its code in the segment of its headers, so that its note entry is
/// the one that is taken: with two segments that can share an entry, a library whose
/// only note is its build ID keeps the note entry where it stands.)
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
        .args(["-shared", "-fPIC", CODE_WITH_THE_HEADERS, "-o"])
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
                "SKIP {link:?}: this linker writes one note entry, and this test is about \
                 the choice among several"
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

/// A library that finds its own build ID as [`BUILD_ID_PROGRAM`] does, through the
/// `PT_NOTE` entries of the object that holds the function, and writes it where it is
/// told. It is linked without the C library and its start files, whose notes would give
/// it more note entries than most libraries have: `dl_iterate_phdr` comes from the
/// program that loads it.
const BUILD_ID_LIBRARY: &str = r#"
#define _GNU_SOURCE
#include <link.h>
#include <stddef.h>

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
            if (n->n_type == NT_GNU_BUILD_ID && n->n_namesz == 4
                && name[0] == 'G' && name[1] == 'N' && name[2] == 'U' && !name[3]) {
                char *o = out;
                for (unsigned k = 0; k < n->n_descsz && k < 20; k++) {
                    *o++ = "0123456789abcdef"[desc[k] >> 4];
                    *o++ = "0123456789abcdef"[desc[k] & 15];
                }
                *o = 0;
                return 1;
            }
            p = (const char *)desc + ((n->n_descsz + align - 1) & ~(align - 1));
        }
    }
    return 1;
}

/* The build ID of this library in hexadecimal digits, written to `out` (41 bytes). `out`
   stays as it is when the program headers of the library lead to no build ID. */
void own_build_id(char *out)
{
    dl_iterate_phdr(look, out);
}
"#;

/// How many `PT_NOTE` entries the table of `image` has, and how many entries that could
/// be spared (`PT_GNU_PROPERTY`, `PT_NULL`).
fn note_and_spare_entries(image: &[u8]) -> (usize, usize) {
    use goblin::elf::program_header::{PT_NOTE, PT_NULL};
    const PT_GNU_PROPERTY: u32 = 0x6474_e553;
    let count = |wanted: &[u32]| {
        program_headers(image)
            .iter()
            .filter(|ph| wanted.contains(&ph.p_type))
            .count()
    };
    (count(&[PT_NOTE]), count(&[PT_GNU_PROPERTY, PT_NULL]))
}

/// [`BUILD_ID_LIBRARY`] with the one note entry that most shared libraries have, the one
/// of its build ID, and no entry to spare. `layout` says where the linker is to put the
/// code ([`CODE_APART`] or [`CODE_WITH_THE_HEADERS`]).
fn library_with_one_note_entry(dir: &std::path::Path, layout: &str) -> Vec<u8> {
    let source = dir.join("lib.c");
    std::fs::write(&source, BUILD_ID_LIBRARY).unwrap();
    let built = dir.join("built.so");
    let mut gcc = std::process::Command::new("gcc");
    gcc.args(["-shared", "-fPIC", "-nostdlib", "-Wl,--build-id", layout]);
    // Code that is compiled for the control-flow protection of x86 brings a note along.
    if cfg!(target_arch = "x86_64") {
        gcc.arg("-fcf-protection=none");
    }
    let linked = gcc
        .arg("-o")
        .arg(&built)
        .arg(&source)
        .output()
        .expect("gcc");
    assert!(
        linked.status.success(),
        "link the library: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    // Whatever other notes this toolchain adds are not found through the table.
    let image = only_the_build_id_note(&std::fs::read(&built).unwrap());
    assert_eq!(
        note_and_spare_entries(&image),
        (1, 0),
        "the library was meant to have one note entry and no entry to spare"
    );
    image
}

/// A program that loads the library it is given and prints the build ID that the library
/// finds for itself. It exits with 3 when the library finds none, and with 1 (and says
/// why) when the library cannot be loaded.
fn host_that_prints_the_build_id(dir: &std::path::Path) -> std::path::PathBuf {
    let source = dir.join("host.c");
    std::fs::write(
        &source,
        "#include <dlfcn.h>\n\
         #include <stdio.h>\n\
         int main(int argc, char **argv) {\n\
             void *lib = argc > 1 ? dlopen(argv[1], RTLD_NOW) : 0;\n\
             void (*own)(char *) = lib ? (void (*)(char *))dlsym(lib, \"own_build_id\") : 0;\n\
             char id[64] = \"\";\n\
             if (!own) { fprintf(stderr, \"%s\\n\", dlerror()); return 1; }\n\
             own(id);\n\
             if (!id[0]) { puts(\"no build ID found\"); return 3; }\n\
             printf(\"build ID %s\\n\", id);\n\
             return 0;\n\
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

/// What a program printed, and how it ended.
fn printed(cmd: &mut std::process::Command) -> (String, String, Option<i32>) {
    let out = output_retrying(cmd);
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.code(),
    )
}

/// Most shared libraries have one note entry, the one of their build ID, and no entry to
/// spare. The rewrite turned that entry into the entry of its new segment: the library
/// ran, and whatever looks for a build ID through the program headers (the library
/// itself, the kernel, a crash reporter) found none.
///
/// Such a library keeps its note entry now. The headers and the code behind them, two
/// segments that are loaded next to each other, are described by one entry, and the new
/// segment has the entry of the second. The table is as long as it was, and GNU strip
/// writes the library anew as it does any other.
#[test]
fn a_library_with_one_note_entry_still_finds_its_own_build_id() {
    use goblin::elf::program_header::PT_NOTE;
    use std::process::Command;

    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = library_with_one_note_entry(dir.path(), CODE_APART);
    if !headers_and_code_are_two_segments(&original) {
        eprintln!("SKIP: this linker does not keep the code apart from the headers");
        return;
    }
    let library = dir.path().join("lib.so");
    std::fs::write(&library, &original).unwrap();
    let rewritten = dir.path().join("lib.rw.so");
    rewrite_coverage(&library, &rewritten);

    // The library finds the ID it found before.
    let host = host_that_prints_the_build_id(dir.path());
    let expected = printed(Command::new(&host).arg(&library));
    assert!(
        expected.0.starts_with("build ID ") && expected.2 == Some(0),
        "the library was meant to find its build ID: {expected:?}"
    );
    assert_eq!(printed(Command::new(&host).arg(&rewritten)), expected);

    // And its table says what it said, with two segments in one entry.
    let image = std::fs::read(&rewritten).unwrap();
    assert_eq!(placement(&original, &image), Placement::Merged);
    assert_the_table_describes_what_it_did(&original, &image, "the library");

    // GNU strip writes the file anew from its sections and its program headers. The
    // note entry is still one of them, and the library still loads and finds its ID.
    if !tool_available("strip") {
        eprintln!("SKIP: `strip` is not installed, the rewritten library was not stripped");
        return;
    }
    let stripped = dir.path().join("lib.stripped.so");
    let strip = Command::new("strip")
        .arg("-o")
        .arg(&stripped)
        .arg(&rewritten)
        .output()
        .expect("strip");
    assert!(
        strip.status.success(),
        "strip: {}",
        String::from_utf8_lossy(&strip.stderr)
    );
    let notes = |image: &[u8]| -> Vec<goblin::elf::ProgramHeader> {
        program_headers(image)
            .into_iter()
            .filter(|ph| ph.p_type == PT_NOTE)
            .collect()
    };
    let stripped_image = std::fs::read(&stripped).unwrap();
    assert_eq!(notes(&stripped_image), notes(&original), "after strip");
    assert_eq!(
        printed(Command::new(&host).arg(&stripped)),
        expected,
        "after strip"
    );
}

/// The same for a program, which the kernel loads: linked three ways, and left the one
/// note entry of its build ID.
#[test]
fn a_program_with_one_note_entry_still_finds_its_own_build_id() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for style in ["-pie", "-no-pie", "-static"] {
        let dir = test_dir();
        let flags = [style, "-Wl,--build-id", CODE_APART];
        let built = compile_bin_flags(dir.path(), "bid", BUILD_ID_PROGRAM, &flags);
        let image = only_the_build_id_note(&std::fs::read(&built).unwrap());
        assert_eq!(
            note_and_spare_entries(&image),
            (1, 0),
            "{style}: the program was meant to have one note entry and no entry to spare"
        );
        if !headers_and_code_are_two_segments(&image) {
            eprintln!("SKIP {style}: this linker does not keep the code apart from the headers");
            continue;
        }
        let original = dir.path().join("original");
        std::fs::write(&original, &image).unwrap();
        make_executable(&original);
        let baseline = run_capture(&original, &[]);
        assert!(
            baseline.code == Some(0) && baseline.stdout.starts_with(b"build ID "),
            "{style}: {}",
            baseline.describe()
        );

        let rewritten = dir.path().join("rewritten");
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        let after = std::fs::read(&rewritten).unwrap();
        assert_eq!(placement(&image, &after), Placement::Merged, "{style}");
        assert_the_table_describes_what_it_did(&image, &after, style);
    }
}

/// A library with its code in the segment of its headers has a segment of code and one
/// of data, and no two that can share an entry: data that can be written is not put into
/// one segment with code. Its only note entry is given up as it always was. The library
/// works, and does not find its build ID any more.
#[test]
fn a_library_without_two_segments_for_one_entry_gives_up_its_note_entry() {
    use goblin::elf::program_header::{PF_W, PT_LOAD, PT_NOTE};
    use std::process::Command;

    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = library_with_one_note_entry(dir.path(), CODE_WITH_THE_HEADERS);
    let loads: Vec<_> = program_headers(&original)
        .into_iter()
        .filter(|ph| ph.p_type == PT_LOAD)
        .collect();
    if loads
        .windows(2)
        .any(|pair| (pair[0].p_flags | pair[1].p_flags) & PF_W == 0)
    {
        eprintln!(
            "SKIP: this linker writes two segments next to each other that cannot be written"
        );
        return;
    }
    let library = dir.path().join("lib.so");
    std::fs::write(&library, &original).unwrap();
    let rewritten = dir.path().join("lib.rw.so");
    rewrite_coverage(&library, &rewritten);

    let image = std::fs::read(&rewritten).unwrap();
    assert_eq!(placement(&original, &image), Placement::Spare);
    let headers = program_headers(&image);
    assert!(
        headers.iter().all(|ph| ph.p_type != PT_NOTE),
        "the note entry was meant to become the entry of the new segment"
    );
    let loads = load_addresses(&image);
    assert!(loads.is_sorted(), "{loads:x?}");

    let host = host_that_prints_the_build_id(dir.path());
    let before = printed(Command::new(&host).arg(&library));
    assert!(
        before.0.starts_with("build ID ") && before.2 == Some(0),
        "the library was meant to find its build ID: {before:?}"
    );
    let after = printed(Command::new(&host).arg(&rewritten));
    assert_eq!(
        (after.0.as_str(), after.2),
        ("no build ID found\n", Some(3)),
        "{after:?}"
    );
}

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
