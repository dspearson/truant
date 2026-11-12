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
