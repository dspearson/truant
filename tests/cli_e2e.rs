//! The command line: what it prints and which exit status it ends with.

mod common;

use std::process::Command;

use common::*;

fn truant() -> Command {
    Command::new(env!("CARGO_BIN_EXE_truant"))
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn info_describes_a_binary() {
    let out = truant().args(["/usr/bin/true", "--info"]).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Format:       ELF"), "{text}");
    let architecture = if cfg!(target_arch = "aarch64") {
        "Architecture: AArch64"
    } else {
        "Architecture: x86_64"
    };
    assert!(text.contains(architecture), "{text}");
    assert!(text.contains("/usr/bin/true"), "{text}");
}

#[test]
fn info_on_something_that_is_not_a_binary_fails_with_a_message() {
    // It used to print the Debug form of an `Err` and exit 0.
    let dir = test_dir();
    let text = dir.path().join("hello.txt");
    std::fs::write(&text, "hello, this is not a program\n").unwrap();
    let truncated = dir.path().join("truncated");
    std::fs::write(&truncated, b"\x7fELF").unwrap();
    let missing = dir.path().join("missing");

    for (path, mentions) in [
        (&text, "not a binary"),
        (&truncated, "architecture"),
        (&missing, "failed to read"),
    ] {
        let out = truant().arg(path).arg("--info").output().unwrap();
        assert!(
            !out.status.success(),
            "{}: exit status {:?}",
            path.display(),
            out.status
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(mentions) && stderr.contains(&path.display().to_string()),
            "{}: {stderr}",
            path.display()
        );
        assert!(
            !String::from_utf8_lossy(&out.stdout).contains("Format:"),
            "nothing may be reported for {}",
            path.display()
        );
    }
}

/// Log lines go to stderr. They used to carry ANSI escape sequences even when stderr was a
/// pipe or a file, which is what scripts and CI logs see.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn log_lines_are_plain_text_when_stderr_is_not_a_terminal() {
    for no_color in [None, Some("1")] {
        let mut command = truant();
        command.args(["/usr/bin/true", "--dry-run"]);
        if let Some(value) = no_color {
            command.env("NO_COLOR", value);
        } else {
            command.env_remove("NO_COLOR");
        }
        let out = command.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("INFO"), "expected log lines: {stderr}");
        assert!(
            !stderr.contains('\x1b'),
            "NO_COLOR={no_color:?}: escape sequences in redirected stderr: {stderr:?}"
        );
    }
}

/// `--dry-run --hooks` resolves the hooks and prints where each one lands. It used to stop
/// before looking at the hook file at all, so a dry run "passed" with a file full of
/// mistakes and told the user nothing about the hooks.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_dry_run_with_hooks_prints_the_plan_and_checks_the_hooks() {
    let dir = test_dir();
    let bin = compile_bin(
        dir.path(),
        "dry",
        r#"
__attribute__((noinline)) int twice(int x) { return x * 2 + 1; }
int main(int argc, char **argv) { (void)argv; return twice(argc + 20); }
"#,
    );
    let twice = find_symbol_va(&bin, "twice").expect("the symbol twice");
    let out_path = dir.path().join("dry.out");

    // A good hook file: the plan names the hook, its address, its mode and its handler.
    let hooks = write_hooks(
        dir.path(),
        "good",
        "[[hook]]\ntarget = \"twice\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
    );
    let out = truant()
        .arg(&bin)
        .arg("-o")
        .arg(&out_path)
        .arg("--dry-run")
        .arg("--hooks")
        .arg(&hooks)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains("dry run:"), "{stdout}");
    assert!(stdout.contains("hook plan: 1 hook"), "{stdout}");
    assert!(
        stdout.contains(&format!("hook[0] twice -> 0x{twice:x}")),
        "{stdout}"
    );
    assert!(stdout.contains("mode: pre"), "{stdout}");
    assert!(stdout.contains("handler: shellcode, 1 byte"), "{stdout}");
    assert!(stdout.contains("patch: displaces"), "{stdout}");
    assert!(!out_path.exists(), "a dry run writes nothing");

    // Without --hooks there is no plan.
    let out = truant().arg(&bin).arg("--dry-run").output().unwrap();
    assert!(out.status.success());
    assert!(!String::from_utf8_lossy(&out.stdout).contains("hook plan"));

    // Mistakes in the hook file fail the dry run with the reason, as they fail a rewrite.
    for (name, text, mentions) in [
        (
            "unknown",
            "[[hook]]\ntarget = \"no_such_function\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
            "no_such_function",
        ),
        (
            "typo",
            "[[hook]]\ntarget = \"twice\"\nmode = \"pre\"\nshellcod = [0xC3]\n",
            "shellcod",
        ),
        (
            "two-replaces",
            "[[hook]]\ntarget = \"twice\"\nmode = \"replace\"\nshellcode = [0xC3]\n\
             [[hook]]\ntarget = \"twice\"\nmode = \"replace\"\nshellcode = [0xC3]\n",
            "replace",
        ),
    ] {
        let hooks = write_hooks(dir.path(), name, text);
        let out = truant()
            .arg(&bin)
            .arg("-o")
            .arg(&out_path)
            .arg("--dry-run")
            .arg("--hooks")
            .arg(&hooks)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{name}: {stderr}");
        assert!(stderr.contains(mentions), "{name}: {stderr}");
        assert!(
            !String::from_utf8_lossy(&out.stdout).contains("hook plan"),
            "{name}: no plan for a hook file that is wrong"
        );
        assert!(!out_path.exists(), "{name}: a dry run writes nothing");
    }

    // The other options are checked too: a persistent address that is no code is refused.
    let out = truant()
        .arg(&bin)
        .args(["--dry-run", "--persistent-addr", "0x10"])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("--persistent-addr"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The help text of `--instrument-modules` described another feature ("only instrument named
/// shared libraries"). The option filters functions by symbol name.
#[test]
fn the_help_text_says_what_instrument_modules_filters() {
    let out = truant().arg("--help").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let at = text
        .find("--instrument-modules")
        .expect("the option is listed");
    let entry = text[at..].split("\n\n").next().unwrap_or("");
    let entry = entry.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        entry.contains("functions whose symbol name contains"),
        "{entry}"
    );
    assert!(!entry.contains("shared libraries"), "{entry}");
}

/// The help text of `--heap-san` said "GOT/PLT patching". No file is sanitised that way: a
/// dynamically linked program gets a preload library, a static one wrappers around its
/// allocator.
#[test]
fn the_help_text_says_what_the_sanitisers_are() {
    let out = truant().arg("--help").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let entry = |option: &str| {
        let at = text.find(option).expect("the option is listed");
        let entry = text[at..].split("\n\n").next().unwrap_or("");
        entry.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    let heap = entry("--heap-san");
    assert!(
        heap.contains("preload library") && heap.contains("statically linked"),
        "{heap}"
    );
    assert!(!heap.contains("GOT"), "{heap}");
    let sidecar = entry("--sidecar-san");
    assert!(sidecar.contains("dynamically linked"), "{sidecar}");
}

/// A return hook on AArch64 code is applied with a warning: on real hardware it failed on a
/// few functions in a hundred for reasons that are not understood. Other hook modes say
/// nothing of the kind.
#[cfg(feature = "aarch64")]
#[test]
fn a_return_hook_on_aarch64_code_comes_with_a_warning() {
    // A clang-built AArch64 program; `add3` is a small function that calls nothing.
    let program = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/aarch64/prog_O2.elf"
    );
    let warning = truant::plan::AARCH64_RETURN_HOOK_WARNING;
    for (mode, warned) in [("return", true), ("pre", false), ("post", false)] {
        let dir = test_dir();
        let hooks = write_hooks(
            dir.path(),
            "a64",
            &format!(
                "[[hook]]\ntarget = \"add3\"\nmode = \"{mode}\"\n\
                 shellcode = [0xC0, 0x03, 0x5F, 0xD6]\n"
            ),
        );
        let out = truant()
            .arg(program)
            .arg("-o")
            .arg(dir.path().join("out"))
            .arg("--no-coverage")
            .arg("--hooks")
            .arg(&hooks)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{mode}: {stderr}");
        assert_eq!(
            stderr.contains(warning),
            warned,
            "{mode} hook: unexpected log output:\n{stderr}"
        );
        if warned {
            assert!(stderr.contains("WARN"), "{stderr}");
        }
    }
}

/// Hooks in a Go program come with a warning: the hook code needs more stack than a
/// goroutine is sure to have left when a function is entered, and a return hook confuses
/// the Go runtime's stack walks. A file is a Go program when it carries the header of the
/// build information of the Go linker, which is all this test gives it: the marker, the
/// size of a pointer and a byte of flags, at a multiple of 16. The marker alone makes no
/// Go program: a program that looks for such headers has it as a text.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn hooks_in_a_go_program_come_with_a_warning() {
    let source = |build_info: &str| {
        format!(
            "#include <stdio.h>\n\
             __attribute__((used)) {build_info};\n\
             __attribute__((noinline)) int twice(int x) {{ return 2 * x; }}\n\
             int main(void) {{ printf(\"%d\\n\", twice(21)); return 0; }}\n"
        )
    };
    let cases = [
        (
            "__attribute__((aligned(16))) static const char build_info[32] = \
             \"\\377 Go buildinf:\\010\\002\"",
            true,
        ),
        (
            "static const char build_info[] = \"\\377 Go buildinf:\"",
            false,
        ),
        ("static const char build_info[] = \"no such thing\"", false),
    ];
    for (marker, warned) in cases {
        let dir = test_dir();
        let program = compile_bin(dir.path(), "marked", &source(marker));
        let hooks = write_hooks(
            dir.path(),
            "go",
            "[[hook]]\ntarget = \"twice\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
        );
        let out = truant()
            .arg(&program)
            .arg("-o")
            .arg(dir.path().join("out"))
            .arg("--hooks")
            .arg(&hooks)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{marker}: {stderr}");
        assert_eq!(
            stderr.contains(truant::GO_HOOK_WARNING),
            warned,
            "{marker}: unexpected log output:\n{stderr}"
        );
        // Without hooks there is nothing to warn about.
        let out = truant()
            .arg(&program)
            .arg("-o")
            .arg(dir.path().join("out2"))
            .output()
            .unwrap();
        assert!(out.status.success());
        assert!(!String::from_utf8_lossy(&out.stderr).contains(truant::GO_HOOK_WARNING));
    }
}

/// This program looks for Go programs, and for that it has the marker of their build
/// information in its own data. By the marker alone it took itself for one: rewritten by
/// itself, it left its instructions that can fault where they were.
#[test]
fn truant_is_no_go_program() {
    let own = std::fs::read(env!("CARGO_BIN_EXE_truant")).unwrap();
    assert!(!truant::detect::is_go_program(&own));
}

/// Options that only mean something next to another one were accepted without it and did
/// nothing: `--persistent-count 10000` without `--persistent-addr` gave an ordinary
/// forkserver binary, and nothing said that persistent mode was not on.
#[test]
fn an_option_that_needs_another_one_is_refused_without_it() {
    let dir = test_dir();
    let out_path = dir.path().join("out");
    for (args, needs) in [
        (&["--persistent-count", "5000"][..], "--persistent-addr"),
        (&["--no-defer"][..], "--persistent-addr"),
        (&["--validate-timeout", "5"][..], "--validate"),
    ] {
        let out = truant()
            .arg("/usr/bin/true")
            .arg("-o")
            .arg(&out_path)
            .args(args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{args:?} was accepted:\n{stderr}");
        assert!(
            stderr.contains(needs),
            "{args:?} should ask for {needs}:\n{stderr}"
        );
        assert!(!out_path.exists(), "{args:?}: nothing may be written");
    }
}

/// `--only` and `--exclude` choose the blocks that get a coverage patch by their
/// addresses; the program runs the same with any choice.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn only_and_exclude_choose_the_blocks_that_are_patched() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let src = "#include <stdio.h>\nint main(int c, char **v) { for (int i = 0; i < c + 2; i++) printf(\"%d %s\\n\", i, v[0] ? \"x\" : \"y\"); return c; }\n";
    let original = compile_bin_flags(dir.path(), "filtered", src, &["-O1"]);
    let image = std::fs::read(&original).unwrap();
    let elf = goblin::elf::Elf::parse(&image).unwrap();
    let text = elf
        .section_headers
        .iter()
        .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(".text"))
        .unwrap();
    let (start, end) = (text.sh_addr, text.sh_addr + text.sh_size);
    let middle = start + text.sh_size / 2;
    let blocks = |filter: truant::PatchFilter| {
        let rewritten = dir.path().join("filtered.cov");
        let config = truant::RewriteConfig {
            patch_filter: filter,
            ..coverage_config(&original, &rewritten)
        };
        let result = truant::rewrite(&config).map_err(|err| format!("{err:#}"))?;
        assert_same_behaviour(&original, &rewritten, &[]);
        Ok::<usize, String>(result.blocks_instrumented)
    };
    let filter = |only: &[(u64, u64)], exclude: &[(u64, u64)]| truant::PatchFilter {
        only: only.to_vec(),
        exclude: exclude.to_vec(),
    };
    let all = blocks(filter(&[], &[])).unwrap();
    assert!(all >= 4, "{all} blocks");
    assert_eq!(blocks(filter(&[(start, end)], &[])), Ok(all));
    // A choice that leaves nothing is an error that says so.
    for nothing in [
        filter(&[], &[(start, end)]),
        filter(&[(end, end + 0x1000)], &[]),
    ] {
        let err = blocks(nothing).expect_err("nothing is left to patch");
        assert!(
            err.contains(&format!("leave none of the {all} blocks")),
            "{err}"
        );
    }
    let (low, high) = (
        blocks(filter(&[(start, middle)], &[])).unwrap(),
        blocks(filter(&[], &[(start, middle)])).unwrap(),
    );
    assert!(
        low > 0 && high > 0 && low + high == all,
        "{low} + {high} of {all}"
    );

    // The same from the command line, and a range that is none.
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_truant"))
            .args(args)
            .arg("-o")
            .arg(dir.path().join("cli.cov"))
            .arg(&original)
            .env("NO_COLOR", "1")
            .output()
            .expect("run truant")
    };
    let half = format!("{start:#x}-{middle:#x}");
    let out = run(&["--only", &half]);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    assert!(
        said.contains(&format!("leave {low} of the {all} blocks")),
        "{said}"
    );
    let out = run(&["--exclude", "0x20-0x10"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("is an empty range"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    // An option may be given more than once: what `--bisect` says to do next is to add
    // an `--exclude` to the ones that are there. Two halves make the whole.
    let rest = format!("{middle:#x}-{end:#x}");
    let out = run(&["--only", &half, "--only", &rest]);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    assert!(
        said.contains(&format!("leave {all} of the {all} blocks")),
        "{said}"
    );
    let out = run(&["--exclude", &half, "--exclude", &rest]);
    let said = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{said}");
    assert!(
        said.contains(&format!("leave none of the {all} blocks")),
        "{said}"
    );

    // The other option that takes a list can be given twice as well.
    let out = run(&[
        "--instrument-modules",
        "main",
        "--instrument-modules",
        "no_such",
    ]);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");

    // Options that cannot both be meant are refused, not obeyed by halves: a dry run
    // writes nothing and --validate rewrites and runs; a choice of blocks to patch has
    // nothing to choose from without coverage.
    for together in [
        &["--dry-run", "--validate"][..],
        &["--no-coverage", "--only", &half],
        &["--no-coverage", "--exclude", &half],
    ] {
        let out = run(together);
        let said = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{together:?}: {said}");
        assert!(said.contains("cannot be used with"), "{together:?}: {said}");
    }
}
