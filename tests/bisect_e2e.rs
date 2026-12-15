//! `--bisect`: the search for the coverage patch that a program does not survive.
//!
//! The program of these tests reads its own code: it prints a number made from the first
//! bytes of two of its functions. A patch at the start of one of them changes its number,
//! which is all a test command needs to "fail" for a patch that is known.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::*;

/// Prints a number for the first sixteen bytes of `weigh`, one for those of `other`, and
/// what the functions compute. `between` has blocks of its own, which lie between the two.
const READS_ITS_CODE: &str = r#"
#include <stdio.h>
__attribute__((noinline)) int weigh(int x) { volatile int a = x; a = a * 3 + 1; a ^= 0x55; a += 9; return a; }
__attribute__((noinline)) int between(int x) { int s = 0; for (int i = 0; i < x; i++) { if (i & 1) s += i; else s ^= i; } return s; }
__attribute__((noinline)) int other(int x) { volatile int b = x; b = b * 5 - 2; b ^= 0x33; b -= 4; return b; }
static unsigned of(int (*code)(int)) {
    const unsigned char *p = (const unsigned char *)code;
    unsigned h = 0;
    for (int i = 0; i < 16; i++) h = h * 31 + p[i];
    return h;
}
int main(void) { printf("%u %u %d\n", of(weigh), of(other), weigh(7) + between(10) + other(9)); return 0; }
"#;

/// The program, what it prints, and where its two functions begin.
struct Subject {
    dir: tempfile::TempDir,
    original: PathBuf,
    weigh_number: String,
    other_number: String,
    result: String,
    weigh: u64,
    other: u64,
}

impl Subject {
    fn build() -> Option<Subject> {
        if !require_tools(&["gcc", "nm", "cmp"]) {
            return None;
        }
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "reads", READS_ITS_CODE, &["-O0"]);
        let printed = run_capture(&original, &[]);
        assert_eq!(printed.code, Some(0), "{}", printed.describe());
        let printed = String::from_utf8(printed.stdout).unwrap();
        let fields: Vec<&str> = printed.split_whitespace().collect();
        assert_eq!(fields.len(), 3, "{printed}");
        let (weigh, other) = (
            find_symbol_va(&original, "weigh").expect("weigh"),
            find_symbol_va(&original, "other").expect("other"),
        );
        assert!(weigh + 16 <= other, "weigh {weigh:#x}, other {other:#x}");
        Some(Subject {
            original,
            weigh_number: fields[0].to_string(),
            other_number: fields[1].to_string(),
            result: fields[2].to_string(),
            weigh,
            other,
            dir,
        })
    }

    fn output(&self) -> PathBuf {
        self.dir.path().join("reads.tried")
    }

    /// `truant --bisect COMMAND`, with more arguments if there are any.
    fn bisect(&self, command: &str, more: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_truant"))
            .arg(&self.original)
            .arg("-o")
            .arg(self.output())
            .args(["--bisect", command])
            .args(more)
            .env("NO_COLOR", "1")
            .output()
            .expect("run truant")
    }

    /// What the program at `path` prints, as its three fields.
    fn prints(&self, path: &Path) -> Vec<String> {
        let printed = run_capture(path, &[]);
        assert_eq!(printed.code, Some(0), "{}", printed.describe());
        String::from_utf8(printed.stdout)
            .unwrap()
            .split_whitespace()
            .map(str::to_string)
            .collect()
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The addresses of the patches that a report names: its lines of the form
/// `  0x401136: 55 48 89 e5 ...`.
fn named(report: &str) -> Vec<u64> {
    report
        .lines()
        .filter_map(|line| line.strip_prefix("  0x")?.split_once(": "))
        .filter(|(_, bytes)| {
            bytes
                .split(' ')
                .all(|byte| byte.len() == 2 && u8::from_str_radix(byte, 16).is_ok())
        })
        .map(|(address, _)| u64::from_str_radix(address, 16).unwrap())
        .collect()
}

/// How many blocks the first trial patched: the line `bisect:  1. all 23 blocks: fails`.
fn blocks_of_the_plan(report: &str) -> usize {
    let line = report
        .lines()
        .find(|line| line.contains(" 1. all "))
        .unwrap_or_else(|| panic!("no first trial in:\n{report}"));
    line.split_whitespace()
        .nth(3)
        .and_then(|count| count.parse().ok())
        .unwrap_or_else(|| panic!("{line}"))
}

fn trials(report: &str) -> usize {
    report
        .lines()
        .filter(|line| line.ends_with(": fails") || line.ends_with(": works"))
        .count()
}

/// One patch changes what the program prints. The search names it, the file it leaves
/// behind has that patch and no other, and leaving the patch out gives a program that
/// prints what the original prints.
#[test]
fn the_patch_that_a_program_does_not_survive_is_found() {
    let Some(subject) = Subject::build() else {
        return;
    };
    let test = format!(
        r#"[ "$("$TRUANT_REWRITTEN" | cut -d' ' -f1)" = "{}" ]"#,
        subject.weigh_number
    );
    let out = subject.bisect(&test, &[]);
    let (report, said) = (text(&out.stdout), text(&out.stderr));
    assert!(out.status.success(), "{report}\n{said}");
    assert!(
        report.contains("bisect: the original passes the test"),
        "{report}"
    );
    let blocks = blocks_of_the_plan(&report);
    assert!(blocks >= 8, "{report}");
    assert!(
        report.contains(&format!(" 1. all {blocks} blocks: fails")),
        "{report}"
    );
    assert!(
        report.contains("The program fails with one block patched and nothing else:"),
        "{report}"
    );
    let found = named(&report);
    assert_eq!(found.len(), 1, "{report}");
    let found = found[0];
    assert!(
        (subject.weigh..subject.weigh + 16).contains(&found),
        "{found:#x} is not at the start of weigh ({:#x}):\n{report}",
        subject.weigh
    );
    // The instructions of the original program under the patch are shown.
    assert!(
        report
            .lines()
            .any(|line| line.starts_with(&format!("      {found:#x}  "))),
        "{report}"
    );
    assert!(
        report.contains(&format!(
            "With every other block patched it works: --exclude {found:#x}"
        )),
        "{report}"
    );
    // A search by halves: a handful of rewrites, not one for every block.
    let most = 7 + 2 * (usize::BITS - blocks.leading_zeros()) as usize;
    assert!(
        report.contains(&format!("bisect: found with {} rewrites", trials(&report)))
            && trials(&report) <= most,
        "{report}"
    );

    // The file that is left has this patch and no other ...
    assert!(
        report.contains(&format!(
            "{} is the program with this patch alone.",
            subject.output().display()
        )),
        "{report}"
    );
    let printed = subject.prints(&subject.output());
    assert_ne!(printed[0], subject.weigh_number);
    assert_eq!(
        printed[1..],
        [subject.other_number.clone(), subject.result.clone()]
    );
    let only = subject.dir.path().join("reads.only");
    let config = truant::RewriteConfig {
        patch_filter: truant::PatchFilter {
            only: vec![(found, found + 1)],
            exclude: Vec::new(),
        },
        forkserver: true,
        ..coverage_config(&subject.original, &only)
    };
    assert_eq!(truant::rewrite(&config).unwrap().blocks_instrumented, 1);
    assert_eq!(
        std::fs::read(&only).unwrap(),
        std::fs::read(subject.output()).unwrap()
    );
    // ... and with what the report says to leave out, the program passes the test again:
    // `weigh` is as it was, whatever else is patched.
    let rest = subject.dir.path().join("reads.rest");
    let out = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&subject.original)
        .arg("-o")
        .arg(&rest)
        .args(["--exclude", &format!("{found:#x}")])
        .output()
        .expect("run truant");
    assert!(out.status.success(), "{}", text(&out.stderr));
    let printed = subject.prints(&rest);
    assert_eq!(printed[0], subject.weigh_number);
    assert_ne!(printed[1], subject.other_number, "`other` is patched");
    assert_eq!(printed[2], subject.result);
}

/// Two patches that break the program only together are both named, though other blocks
/// lie between them.
#[test]
fn two_patches_that_break_a_program_together_are_both_found() {
    let Some(subject) = Subject::build() else {
        return;
    };
    let test = format!(
        r#"set -- $("$TRUANT_REWRITTEN"); [ "$1" = "{}" ] || [ "$2" = "{}" ]"#,
        subject.weigh_number, subject.other_number
    );
    let out = subject.bisect(&test, &[]);
    let (report, said) = (text(&out.stdout), text(&out.stderr));
    assert!(out.status.success(), "{report}\n{said}");
    assert!(
        report.contains("The program fails with two blocks patched and nothing else"),
        "{report}"
    );
    let found = named(&report);
    assert_eq!(found.len(), 2, "{report}");
    assert!(
        (subject.weigh..subject.weigh + 16).contains(&found[0])
            && (subject.other..subject.other + 16).contains(&found[1]),
        "{found:x?}, weigh {:#x}, other {:#x}\n{report}",
        subject.weigh,
        subject.other
    );
    // Blocks of `between` lie between the two, so the two were tried on their own.
    assert!(
        report.contains(&format!(
            "the blocks at {:#x} and {:#x}: fails",
            found[0], found[1]
        )),
        "{report}"
    );
    assert!(
        report.contains(&format!(
            "With every other block patched it works: --exclude {:#x} {:#x}",
            found[0], found[1]
        )),
        "{report}"
    );
    let printed = subject.prints(&subject.output());
    assert_ne!(printed[0], subject.weigh_number);
    assert_ne!(printed[1], subject.other_number);
    assert_eq!(printed[2], subject.result);
}

/// When two patches each break the program, the search names one and says that there is
/// another; with the first left out, as the report says, it finds the second.
#[test]
fn a_second_patch_is_found_with_the_first_left_out() {
    let Some(subject) = Subject::build() else {
        return;
    };
    let test = format!(
        r#"[ "$("$TRUANT_REWRITTEN" | cut -d' ' -f1-2)" = "{} {}" ]"#,
        subject.weigh_number, subject.other_number
    );
    let out = subject.bisect(&test, &[]);
    let (report, said) = (text(&out.stdout), text(&out.stderr));
    assert!(out.status.success(), "{report}\n{said}");
    let blocks = blocks_of_the_plan(&report);
    let first = named(&report);
    assert_eq!(first.len(), 1, "{report}");
    assert!(
        (subject.weigh..subject.weigh + 16).contains(&first[0]),
        "{report}"
    );
    let exclude = format!("{:#x}", first[0]);
    assert!(
        report.contains(&format!(
            "With every other block patched it still fails: there is another patch that \
             it does not survive. Look for it with --exclude {exclude} added."
        )),
        "{report}"
    );

    let out = subject.bisect(&test, &["--exclude", &exclude]);
    let (report, said) = (text(&out.stdout), text(&out.stderr));
    assert!(out.status.success(), "{report}\n{said}");
    assert_eq!(blocks_of_the_plan(&report), blocks - 1, "{report}");
    let second = named(&report);
    assert_eq!(second.len(), 1, "{report}");
    assert!(
        (subject.other..subject.other + 16).contains(&second[0]),
        "{report}"
    );
    assert!(
        report.contains(&format!(
            "With every other block patched it works: --exclude {:#x}",
            second[0]
        )),
        "{report}"
    );
    // No trial of the second search patched what the caller left out.
    let printed = subject.prints(&subject.output());
    assert_eq!(printed[0], subject.weigh_number);
    assert_ne!(printed[1], subject.other_number);
}

/// A program that fails whenever its file is not the original fails with any patch. The
/// search says so after a few trials instead of naming a block.
#[test]
fn a_program_that_fails_with_any_patch_is_not_blamed_on_one() {
    let Some(subject) = Subject::build() else {
        return;
    };
    let test = format!(
        r#"cmp -s "$TRUANT_REWRITTEN" '{}'"#,
        subject.original.display()
    );
    let out = subject.bisect(&test, &[]);
    let (report, said) = (text(&out.stdout), text(&out.stderr));
    assert_eq!(out.status.code(), Some(1), "{report}\n{said}");
    assert!(
        said.contains("the program fails with a single block patched, whichever of these it is")
            && said.contains("It is no particular patch"),
        "{said}"
    );
    assert_eq!(trials(&report), 4, "{report}");
    assert!(!report.contains("found with"), "{report}");
}

/// The copy of the original that the search starts with is put at `--output` as every
/// rewrite is: a new file in place of what the name stood for, with the permissions of an
/// output. Written through the name, it emptied the input where `--output` was a second
/// name of it, and it carried the permissions of the input.
#[test]
fn the_original_is_put_at_the_output_as_a_rewrite_is() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let Some(subject) = Subject::build() else {
        return;
    };
    let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    let before = std::fs::read(&subject.original).unwrap();
    assert_eq!(mode(&subject.original) & 0o700, 0o700);
    std::fs::set_permissions(&subject.original, std::fs::Permissions::from_mode(0o755)).unwrap();

    // A second name of the input.
    std::fs::hard_link(&subject.original, subject.output()).unwrap();
    let out = subject.bisect("exit 3", &[]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert_eq!(
        std::fs::read(&subject.original).unwrap(),
        before,
        "the input was written to: {}",
        text(&out.stderr)
    );
    assert!(
        text(&out.stderr).contains("the original program does not pass the test"),
        "{}",
        text(&out.stderr)
    );
    let inode = |path: &Path| std::fs::metadata(path).unwrap().ino();
    assert_ne!(inode(&subject.original), inode(&subject.output()));
    assert_eq!(std::fs::read(subject.output()).unwrap(), before);

    // A file that is replaced keeps who may read and write it, and who may read it may
    // run it.
    std::fs::set_permissions(subject.output(), std::fs::Permissions::from_mode(0o600)).unwrap();
    let out = subject.bisect("exit 3", &[]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert_eq!(mode(&subject.output()), 0o700, "an output that was there");

    // A new file gets what the umask leaves, whatever the input has.
    std::fs::remove_file(subject.output()).unwrap();
    let out = Command::new("sh")
        .args(["-c", r#"umask 077; exec "$@""#, "sh"])
        .arg(env!("CARGO_BIN_EXE_truant"))
        .arg(&subject.original)
        .arg("-o")
        .arg(subject.output())
        .args(["--bisect", "exit 3"])
        .output()
        .expect("run truant");
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert_eq!(
        mode(&subject.output()),
        0o700,
        "a new output under umask 077"
    );
}

/// Nothing to look for: a rewritten program that passes the test, and an original that
/// does not.
#[test]
fn a_search_without_a_failure_or_without_a_working_original_says_so() {
    let Some(subject) = Subject::build() else {
        return;
    };
    let out = subject.bisect("true", &[]);
    let (report, said) = (text(&out.stdout), text(&out.stderr));
    assert_eq!(out.status.code(), Some(1), "{report}\n{said}");
    assert!(
        said.contains("the rewritten program passes the test: there is nothing to look for"),
        "{said}"
    );
    assert_eq!(trials(&report), 1, "{report}");
    // What is left is the ordinary rewrite.
    assert_eq!(subject.prints(&subject.output())[2], subject.result);

    let out = subject.bisect("exit 3", &[]);
    let said = text(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{said}");
    assert!(
        said.contains("the original program does not pass the test (exit status: 3)"),
        "{said}"
    );
    // The command reads the path of the file from its environment, and what it prints is
    // shown with --verbose only.
    let out = subject.bisect(r#"echo "tried $TRUANT_REWRITTEN"; exit 3"#, &[]);
    assert!(
        !text(&out.stdout).contains("tried "),
        "{}",
        text(&out.stdout)
    );
    let out = subject.bisect(r#"echo "tried $TRUANT_REWRITTEN"; exit 3"#, &["--verbose"]);
    assert!(
        text(&out.stdout).contains(&format!("tried {}", subject.output().display())),
        "{}",
        text(&out.stdout)
    );

    // The files that are tried are not written over the program that is searched.
    let out = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&subject.original)
        .arg("-o")
        .arg(&subject.original)
        .args(["--bisect", "true"])
        .output()
        .expect("run truant");
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(
        text(&out.stderr).contains("--output, which is the input"),
        "{}",
        text(&out.stderr)
    );
    assert_eq!(subject.prints(&subject.original)[0], subject.weigh_number);

    // A search needs a place for the files it tries, and has nothing to search without
    // coverage.
    let out = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&subject.original)
        .args(["--bisect", "true"])
        .output()
        .expect("run truant");
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
    let out = subject.bisect("true", &["--no-coverage"]);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
}
