//! Programs made at random behave alike after a rewrite.
//!
//! `tools/audit/checks/differential.py` writes a C program from a seed (switches, loops,
//! calls through tables, computed gotos, `setjmp`, a signal, threads), builds it several
//! ways, rewrites every build and compares what the original and the rewritten program
//! do. The nightly checks run it over other programs every night. Here a small sample
//! that is always the same goes through it with the build under test, and the check is
//! checked itself: it has to notice a rewrite that changes what a program does, one that
//! fails and a rewriter that goes down, and it must not take a program that Wine did not
//! start for one that behaves differently.
//!
//! The programs are for the system and the processor the test runs on: ELF files on
//! Linux, Mach-O files on macOS (there also for x86-64, where such a program runs).

#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use common::*;
use std::path::{Path, PathBuf};
use std::process::Command;

/// What the check needs here. (On macOS the compiler is clang, and `nm` comes with it.)
#[cfg(target_os = "macos")]
const TOOLS: [&str; 2] = ["python3", "clang"];
#[cfg(not(target_os = "macos"))]
const TOOLS: [&str; 3] = ["python3", "gcc", "nm"];

/// What the check says about `count` programs from the seed `first` on, two builds each,
/// with `rewriter` in the place of truant: its exit status, and its lines. What differs
/// is kept in `kept`.
fn differential(
    rewriter: &Path,
    first: u32,
    count: u32,
    kept: &Path,
) -> (Option<i32>, Vec<String>) {
    differential_with(rewriter, first, count, kept, &[])
}

/// [`differential`], with `more` in the environment of the check (`DIFF_PE=1`: the
/// programs are ones for Windows).
fn differential_with(
    rewriter: &Path,
    first: u32,
    count: u32,
    kept: &Path,
    more: &[(&str, String)],
) -> (Option<i32>, Vec<String>) {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/audit/checks/differential.py");
    let mut check = Command::new("python3");
    check
        .arg("-I")
        .arg(script)
        .arg(rewriter)
        .args([first.to_string(), count.to_string(), "2".to_string()])
        .env("DIFF_OUT", kept)
        .env_remove("DIFF_CC")
        .env_remove("DIFF_PE")
        .envs(more.iter().map(|(name, value)| (name, value)));
    let out = check.output().expect("python3");
    let lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert!(
        !lines.is_empty(),
        "the check says nothing: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code(), lines)
}

/// How many builds the last line of the check counts under `verdict`.
fn counted(lines: &[String], verdict: &str) -> usize {
    let words: Vec<&str> = lines.last().map_or("", String::as_str).split(' ').collect();
    words
        .chunks(2)
        .find(|pair| pair[0] == verdict)
        .and_then(|pair| pair.get(1)?.parse().ok())
        .unwrap_or(0)
}

/// A case that the check kept in `kept`: the directory of one build.
fn a_case(kept: &Path) -> PathBuf {
    std::fs::read_dir(kept)
        .unwrap()
        .next()
        .expect("a case that is kept")
        .unwrap()
        .path()
}

/// A program for the place of truant: a shell script that is called as truant is
/// (`INPUT -o OUTPUT ...`).
fn stand_in(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

#[test]
fn programs_made_at_random_behave_alike_after_a_rewrite() {
    if !require_tools(&TOOLS) {
        return;
    }
    let dir = test_dir();
    let (status, lines) = differential(Path::new(env!("CARGO_BIN_EXE_truant")), 1, 2, dir.path());
    let said = lines.join("\n");
    if counted(&lines, "OK") == 0 && counted(&lines, "SKIP") > 0 && status == Some(0) {
        eprintln!("SKIP: none of the builds of the sample links here:\n{said}");
        return;
    }
    assert_eq!(status, Some(0), "{said}");
    assert!(counted(&lines, "OK") > 0, "{said}");
    // (On Linux the first build of each of the two programs is one with symbols that is
    // linked dynamically, whichever of the compilers are installed; on macOS every build
    // has the name of `main` at least.)
    assert!(counted(&lines, "OK-HOOKED") > 0, "{said}");
    for verdict in ["MISMATCH", "REWRITE-FAIL", "GENERATOR"] {
        assert_eq!(counted(&lines, verdict), 0, "{said}");
    }
    // Nothing differs, so nothing is kept.
    let kept: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
    assert!(kept.is_empty(), "{kept:?}");
}

#[test]
fn the_check_notices_a_program_that_was_changed_and_a_rewrite_that_fails() {
    if !require_tools(&TOOLS) {
        return;
    }
    let dir = test_dir();
    let tools = dir.path().join("tools");
    std::fs::create_dir(&tools).unwrap();

    // A rewrite after which the program prints something else.
    let changes = stand_in(
        &tools,
        "changes",
        "printf '#!/bin/sh\\necho something else\\n' > \"$3\" && chmod +x \"$3\"",
    );
    let kept = dir.path().join("changed");
    let (status, lines) = differential(&changes, 1, 1, &kept);
    let said = lines.join("\n");
    if counted(&lines, "MISMATCH") == 0 && counted(&lines, "SKIP") > 0 {
        eprintln!("SKIP: none of the builds of the sample links here:\n{said}");
        return;
    }
    assert_eq!(status, Some(1), "{said}");
    assert!(counted(&lines, "MISMATCH") > 0, "{said}");
    assert_eq!(counted(&lines, "OK"), 0, "{said}");
    assert!(
        lines.iter().any(|line| line.starts_with("MISMATCH 1-")),
        "{said}"
    );
    // The case is kept: the source, how it was built, and what the two programs did.
    let case = a_case(&kept);
    for file in ["p.c", "how.txt", "want.txt", "got.txt"] {
        assert!(case.join(file).is_file(), "{file} of {}", case.display());
    }
    let got = std::fs::read_to_string(case.join("got.txt")).unwrap();
    assert!(got.contains("something else"), "{got}");

    // A rewrite that leaves the program as it is, and changes it when it is given hooks.
    let hooked = stand_in(
        &tools,
        "hooked",
        "case \" $* \" in\n\
         *\" --dry-run \"*) exit 0 ;;\n\
         *\" --hooks \"*) printf '#!/bin/sh\\necho something else\\n' > \"$3\" && chmod +x \"$3\" ;;\n\
         *) cp \"$1\" \"$3\" ;;\n\
         esac",
    );
    let (status, lines) = differential(&hooked, 1, 1, &dir.path().join("hooked"));
    let said = lines.join("\n");
    assert_eq!(status, Some(1), "{said}");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("MISMATCH 1-") && line.contains(" hooks: ")),
        "{said}"
    );

    // A rewrite that fails, with a reason. (The rewriter is asked to say where a panic
    // came from: the stand-in says what it was asked.)
    let fails = stand_in(
        &tools,
        "fails",
        "echo 'the first line' >&2\n\
         echo \"error: no room for a patch (backtraces: ${RUST_BACKTRACE:-not asked for})\" >&2\n\
         exit 1",
    );
    let kept = dir.path().join("failed");
    let (status, lines) = differential(&fails, 1, 1, &kept);
    let said = lines.join("\n");
    assert_eq!(status, Some(1), "{said}");
    assert!(counted(&lines, "REWRITE-FAIL") > 0, "{said}");
    assert_eq!(counted(&lines, "OK"), 0, "{said}");
    assert!(
        lines.iter().any(|line| line.starts_with("REWRITE-FAIL 1-")
            && line.ends_with(": error: no room for a patch (backtraces: 1)")),
        "{said}"
    );
    // The case is kept with how it was built and with all that the rewriter said.
    let case = a_case(&kept);
    for file in ["p.c", "how.txt"] {
        assert!(case.join(file).is_file(), "{file} of {}", case.display());
    }
    let all = std::fs::read_to_string(case.join("rewrite.txt")).unwrap();
    assert!(
        all.contains(" --no-forkserver\nstatus 1\nthe first line\nerror: no room for a patch"),
        "{all}"
    );

    // A rewrite that fails when it is given hooks.
    let fails_hooked = stand_in(
        &tools,
        "fails-hooked",
        "case \" $* \" in\n\
         *\" --dry-run \"*) exit 0 ;;\n\
         *\" --hooks \"*) echo 'error: the hooks do not fit' >&2; exit 1 ;;\n\
         *) cp \"$1\" \"$3\" ;;\n\
         esac",
    );
    let kept = dir.path().join("failed-hooked");
    let (status, lines) = differential(&fails_hooked, 1, 1, &kept);
    let said = lines.join("\n");
    assert_eq!(status, Some(1), "{said}");
    assert!(
        lines.iter().any(|line| line.starts_with("REWRITE-FAIL 1-")
            && line.contains(" hooks: ")
            && line.ends_with(": error: the hooks do not fit")),
        "{said}"
    );
    let all = std::fs::read_to_string(a_case(&kept).join("rewrite.txt")).unwrap();
    assert!(
        all.contains(" --hooks ") && !all.contains(" --dry-run ") && all.contains("\nstatus 1\n"),
        "{all}"
    );

    // A rewriter that goes down in the dry run of a hook. A hook that is refused (status
    // 1) is left out and nothing is said; a panic is not a refusal.
    let goes_down = stand_in(
        &tools,
        "goes-down",
        "case \" $* \" in\n\
         *\" --dry-run \"*)\n\
         echo \"thread 'main' panicked at src/somewhere.rs:1:2:\" >&2\n\
         echo 'a number that does not fit' >&2\n\
         echo 'note: this line says nothing about it' >&2\n\
         exit 101 ;;\n\
         *) cp \"$1\" \"$3\" ;;\n\
         esac",
    );
    let kept = dir.path().join("went-down");
    let (status, lines) = differential(&goes_down, 1, 1, &kept);
    let said = lines.join("\n");
    assert_eq!(status, Some(1), "{said}");
    assert!(
        lines.iter().any(|line| line.starts_with("REWRITE-FAIL 1-")
            && line.contains(": the dry run of a hook at 0x")
            && line.ends_with(
                ": thread 'main' panicked at src/somewhere.rs:1:2: a number that does not fit"
            )),
        "{said}"
    );
    let all = std::fs::read_to_string(a_case(&kept).join("rewrite.txt")).unwrap();
    assert!(
        all.contains(" --dry-run ") && all.contains("\nstatus 101\n"),
        "{all}"
    );

    // A rewriter that refuses every hook is not one that goes down.
    let refuses = stand_in(
        &tools,
        "refuses",
        "case \" $* \" in\n\
         *\" --dry-run \"*) echo 'error: no hook here' >&2; exit 1 ;;\n\
         *) cp \"$1\" \"$3\" ;;\n\
         esac",
    );
    let (status, lines) = differential(&refuses, 1, 1, &dir.path().join("refused"));
    let said = lines.join("\n");
    assert_eq!(status, Some(0), "{said}");
    assert!(counted(&lines, "OK") > 0, "{said}");
    assert_eq!(counted(&lines, "OK-HOOKED"), 0, "{said}");
    assert_eq!(counted(&lines, "REWRITE-FAIL"), 0, "{said}");
}

/// A rewriter that does not end in its time is a finding of the build it was given, and
/// the check goes on to the next build: it used to end there, with an error of its own,
/// and the programs behind that one were not looked at.
#[test]
fn a_rewriter_that_does_not_end_is_a_finding_and_the_check_goes_on() {
    if !require_tools(&TOOLS) {
        return;
    }
    let dir = test_dir();
    let never_ends = stand_in(dir.path(), "never-ends", "exec sleep 30");
    let kept = dir.path().join("kept");
    let limit = [("DIFF_TIMEOUT", "1".to_string())];
    let (status, lines) = differential_with(&never_ends, 1, 2, &kept, &limit);
    let said = lines.join("\n");
    if counted(&lines, "REWRITE-FAIL") == 0 && counted(&lines, "SKIP") > 0 && status == Some(0) {
        eprintln!("SKIP: none of the builds of the sample links here:\n{said}");
        return;
    }
    assert_eq!(status, Some(1), "{said}");
    // Both programs were gone through: a line for a build of each.
    for seed in [1, 2] {
        assert!(
            lines
                .iter()
                .any(|line| line.starts_with(&format!("REWRITE-FAIL {seed}-"))
                    && line.ends_with(": the rewriter did not end in 1 s")),
            "{said}"
        );
    }
    assert_eq!(counted(&lines, "OK"), 0, "{said}");
    let all = std::fs::read_to_string(a_case(&kept).join("rewrite.txt")).unwrap();
    assert!(
        all.contains("\nstatus timeout\nthe rewriter did not end in 1 s"),
        "{all}"
    );
}

/// A rewriter that ends with status 0 and has written no file has not rewritten the
/// program: that is a finding as well, and no error of the check when it goes to run the
/// file. A file that an earlier run of the check left in its place is not taken for it.
#[test]
fn a_rewriter_that_writes_no_file_is_a_finding() {
    if !require_tools(&TOOLS) {
        return;
    }
    let dir = test_dir();
    let kept = dir.path().join("kept");
    // What an earlier run left: a rewrite of every build that the check will make.
    let copies = stand_in(dir.path(), "copies", "cp \"$1\" \"$3\"");
    let breaks = stand_in(
        dir.path(),
        "breaks",
        "printf '#!/bin/sh\\necho something else\\n' > \"$3\"; chmod +x \"$3\"",
    );
    let (_, before) = differential(&breaks, 1, 1, &kept);
    assert!(counted(&before, "MISMATCH") > 0 || counted(&before, "SKIP") > 0);
    let says_yes = stand_in(dir.path(), "says-yes", "exit 0");
    let (status, lines) = differential(&says_yes, 1, 1, &kept);
    let said = lines.join("\n");
    if counted(&lines, "REWRITE-FAIL") == 0 && counted(&lines, "SKIP") > 0 && status == Some(0) {
        eprintln!("SKIP: none of the builds of the sample links here:\n{said}");
        return;
    }
    assert_eq!(status, Some(1), "{said}");
    assert!(
        lines.iter().any(|line| line.starts_with("REWRITE-FAIL 1-")
            && line.ends_with(": the rewriter ended with status 0 and wrote no file")),
        "{said}"
    );
    assert_eq!(counted(&lines, "MISMATCH"), 0, "{said}");
    assert_eq!(counted(&lines, "OK"), 0, "{said}");
    // (A rewrite that changes nothing is none of this.)
    let (status, lines) = differential(&copies, 1, 1, &dir.path().join("copied"));
    assert_eq!(status, Some(0), "{}", lines.join("\n"));
}

/// What tells the check to make programs for Windows.
#[cfg(target_os = "linux")]
/// A Mach-O file whose header has no room is refused, and that is a known limit: such a
/// build is counted and no failure. The refusals come in kinds (less room than one load
/// command needs; the room for one, and no segment that can take the page of data), and
/// the check says at its end how often each kind came.
#[test]
fn the_kinds_of_refusal_for_room_are_counted_at_the_end() {
    if !require_tools(&TOOLS) {
        return;
    }
    const HEAD: &str = "Error: patching failed: insufficient load command space: ";
    const NEEDED: &str = "160 needed for the new segment load commands and the one of the \
                          code signature.";
    const REASON: &str = "the segment in front of __LINKEDIT (__DATA_CONST) is read-only once \
                          the loader has put the addresses in";
    let dir = test_dir();
    for (name, said, kind) in [
        (
            "short",
            format!("{HEAD}72 bytes available in the header, {NEEDED}"),
            "72 bytes available in the header, 160 needed".to_string(),
        ),
        (
            "no-segment",
            format!(
                "{HEAD}88 bytes available in the header, {NEEDED} 88 bytes would do, with the \
                 page of data of the new code as the end of a segment of the file, but {REASON}."
            ),
            format!("88 bytes available in the header, 160 needed, but {REASON}"),
        ),
    ] {
        let refuses = stand_in(
            dir.path(),
            name,
            &format!("echo '{said}' >&2\necho 'Rebuild the binary' >&2\nexit 1"),
        );
        let (status, lines) =
            differential(&refuses, 1, 2, &dir.path().join(format!("{name}-kept")));
        let text = lines.join("\n");
        let refused = counted(&lines, "NO-ROOM");
        if refused == 0 && counted(&lines, "SKIP") > 0 {
            eprintln!("SKIP: none of the builds of the sample links here:\n{text}");
            return;
        }
        // No failure, no line for a single build, and one line for the kind.
        assert_eq!(status, Some(0), "{name}: {text}");
        assert!(refused > 0, "{name}: {text}");
        assert!(
            lines.contains(&format!("NOTE no room ({refused} times): {kind}")),
            "{name}: {text}"
        );
        assert_eq!(
            lines.iter().filter(|line| line.contains("no room")).count(),
            1,
            "{name}: {text}"
        );
        // (The last line is the one of the counts.)
        assert_eq!(
            lines.iter().filter(|l| l.starts_with("NO-ROOM ")).count(),
            1,
            "{name}: {text}"
        );
    }
}

fn windows() -> Vec<(&'static str, String)> {
    vec![("DIFF_PE", "1".to_string())]
}

/// The same sample as programs for Windows: PE files for x86-64 and, where its compiler
/// is installed, for 32-bit x86, built with MinGW and run under Wine.
#[cfg(target_os = "linux")]
#[test]
fn programs_for_windows_made_at_random_behave_alike_after_a_rewrite() {
    if !require_tools(&["python3"]) || !require_wine_pe(false) {
        return;
    }
    let dir = test_dir();
    let truant = Path::new(env!("CARGO_BIN_EXE_truant"));
    let (status, lines) = differential_with(truant, 1, 2, dir.path(), &windows());
    let said = lines.join("\n");
    // The programs were ones for Windows.
    assert!(
        lines[0].starts_with("NOTE programs for Windows, built with: x86_64-w64-mingw32-gcc"),
        "{said}"
    );
    assert_eq!(status, Some(0), "{said}");
    assert!(counted(&lines, "OK") > 0, "{said}");
    // (Every build has its symbols but the ones that are made without: of the four
    // builds of the sample at least one has them, whichever compilers are installed.)
    assert!(counted(&lines, "OK-HOOKED") > 0, "{said}");
    for verdict in ["MISMATCH", "REWRITE-FAIL", "GENERATOR", "SKIP"] {
        assert_eq!(counted(&lines, verdict), 0, "{said}");
    }
    let kept: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
    assert!(kept.is_empty(), "{kept:?}");
}

/// Wine loses its server now and then when many programs start at once, and says "wine
/// client error:0: recvmsg: Connection reset by peer". The program has not run then: the
/// check runs it again, and does not take that for what the program does (four of the
/// five findings of a campaign of 4,800 builds were this).
#[cfg(target_os = "linux")]
#[test]
fn a_program_that_wine_did_not_start_is_run_again() {
    if !require_tools(&["python3"]) || !require_wine_pe(false) {
        return;
    }
    let dir = test_dir();
    let tools = dir.path().join("tools");
    std::fs::create_dir(&tools).unwrap();
    // A `wine64` in front of the real one, which fails as Wine does the first time it is
    // called (that is the run of the first original) and is Wine from then on.
    let wine = stand_in(
        &tools,
        "wine64",
        "if [ ! -e \"$0.called\" ]; then\n\
         : > \"$0.called\"\n\
         echo 'wine client error:0: recvmsg: Connection reset by peer' >&2\n\
         exit 1\n\
         fi\n\
         PATH=\"${PATH#*:}\" exec wine64 \"$@\"",
    );
    let mut env = windows();
    let path = std::env::var("PATH").unwrap();
    env.push(("PATH", format!("{}:{path}", tools.display())));
    let truant = Path::new(env!("CARGO_BIN_EXE_truant"));
    let (status, lines) = differential_with(truant, 1, 1, &dir.path().join("kept"), &env);
    let said = lines.join("\n");
    assert!(
        wine.with_extension("called").is_file(),
        "the stand-in for Wine was not used: {said}"
    );
    assert_eq!(status, Some(0), "{said}");
    assert!(counted(&lines, "OK") > 0, "{said}");
    for verdict in ["MISMATCH", "REWRITE-FAIL", "GENERATOR", "SKIP"] {
        assert_eq!(counted(&lines, verdict), 0, "{said}");
    }
}

/// A compiler that is named by its path is run with the directory it lies in at the front
/// of the `PATH`. The 32-bit compiler of MSYS2 on a Windows runner needs that: it starts
/// programs that need the libraries beside it, the directory is not on the `PATH` there,
/// and the directory of the 64-bit compiler, which is, has libraries of the same names.
#[cfg(target_os = "linux")]
#[test]
fn a_compiler_that_is_named_by_its_path_finds_what_lies_beside_it() {
    if !require_tools(&["python3"]) || !require_wine_pe(false) {
        return;
    }
    let dir = test_dir();
    let tools = dir.path().join("tools");
    std::fs::create_dir(&tools).unwrap();
    // `front-gcc` starts `the-compiler`, which lies beside it and nowhere on the `PATH`.
    stand_in(&tools, "the-compiler", "exec x86_64-w64-mingw32-gcc \"$@\"");
    let front = stand_in(&tools, "front-gcc", "exec the-compiler \"$@\"");
    let mut env = windows();
    env.push(("DIFF_CC", front.display().to_string()));
    let truant = Path::new(env!("CARGO_BIN_EXE_truant"));
    let (status, lines) = differential_with(truant, 1, 1, &dir.path().join("kept"), &env);
    let said = lines.join("\n");
    assert_eq!(
        lines[0],
        format!("NOTE programs for Windows, built with: {}", front.display()),
        "{said}"
    );
    assert_eq!(status, Some(0), "{said}");
    assert!(counted(&lines, "OK") > 0, "{said}");
    for verdict in ["MISMATCH", "REWRITE-FAIL", "GENERATOR", "SKIP"] {
        assert_eq!(counted(&lines, verdict), 0, "{said}");
    }
}
