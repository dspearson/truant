//! B9: the companion library that resolves library hook handlers.
//!
//! The companion's constructor dlopen()s the user's handler library and stores the
//! handler addresses into data slots of the rewritten binary. A rewritten ELF file names
//! its companion as a library it needs, so the loader brings the companion in with the
//! file. It used to be put into the process with LD_PRELOAD, and the handlers were only
//! connected when the rewritten object was already there as the companion's constructor
//! ran: a plug-in that a program loaded later called address 0 at its first hook, and so
//! did every hooked program that was started without LD_PRELOAD.
//!
//! The companion also used to
//!
//! * treat PIE executables as non-PIE (`is_pie` came from "is a shared object") and write
//!   to the unrelocated address, so the hooked program crashed at start-up (R12);
//! * run in every child process that inherited LD_PRELOAD (`system()`, fork + exec) and
//!   write into whatever program that was;
//! * generate invalid C for shared-object targets (a `static` nested function) and for two
//!   hooks naming the same handler (a redefined variable);
//! * embed the library path as written (relative paths broke when the program was started
//!   from another directory), leave its generated `.c` file behind, accept handler names
//!   that are not C identifiers, and put `-ldl` before the source on the command line.
//!
//! Run with: cargo test --test hook_preload_e2e -- --test-threads=1

#![cfg(target_os = "linux")]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;

const HANDLER_SRC: &str = r#"
#include <stdint.h>
#include <stdio.h>
__attribute__((constructor)) static void loaded(void) { fprintf(stderr, "HOOKLIB-LOADED\n"); }
void my_handler(void *ctx) { *(uint64_t *)ctx = 77; }
"#;

const TARGET_SRC: &str = r#"
#include <stdio.h>
#include <stdlib.h>
__attribute__((noinline)) int target(void) { return 42; }
int main(int argc, char **argv) {
    if (argc > 1 && argv[1][0] == 's') {
        int rc = system("true");
        if (rc != 0) { printf("child status %d\n", rc); return 99; }
    }
    return target();
}
"#;

/// Compile `src` with gcc; `pie` selects a position-independent executable.
fn compile(dir: &Path, name: &str, src: &str, pie: bool) -> PathBuf {
    let src_path = dir.join(format!("{name}.c"));
    let bin = dir.join(name);
    std::fs::write(&src_path, src).unwrap();
    let status = Command::new("gcc")
        .args(["-O0", if pie { "-pie" } else { "-no-pie" }, "-o"])
        .arg(&bin)
        .arg(&src_path)
        .status()
        .expect("gcc");
    assert!(status.success(), "compile {name}");
    let _ = std::fs::remove_file(&src_path);
    bin
}

fn replace_hook_toml(library: &Path, target: &str) -> String {
    format!(
        "[hooks]\nlibrary = \"{}\"\n\n[[hook]]\ntarget = \"{target}\"\nmode = \"replace\"\nhandler = \"my_handler\"\n",
        library.display()
    )
}

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn run_command(cmd: &mut Command) -> Run {
    let out = output_retrying(cmd);
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// Run `binary` the way anything is run: the loader finds the companion by itself.
fn run_as_is(binary: &Path, args: &[&str], envs: &[(&str, &Path)]) -> Run {
    let mut cmd = Command::new(binary);
    cmd.args(args).env_remove("LD_PRELOAD");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    run_command(&mut cmd)
}

/// Run `binary` with the companion preloaded as well, as it had to be once.
fn run_preloaded(binary: &Path, preload: &Path, args: &[&str], envs: &[(&str, &Path)]) -> Run {
    let mut cmd = Command::new(binary);
    cmd.args(args).env("LD_PRELOAD", preload);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    run_command(&mut cmd)
}

/// The names in `dir`, sorted.
fn names_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn count_loaded(stderr: &str) -> usize {
    stderr.matches("HOOKLIB-LOADED").count()
}

/// Rewrite `TARGET_SRC` (PIE or not) with a library replace hook and return
/// (rewritten binary, companion library).
fn hooked_target(td: &Path, pie: bool) -> (PathBuf, PathBuf) {
    let handler = compile_so(td, "handler", HANDLER_SRC);
    let input = compile(td, "target_prog", TARGET_SRC, pie);
    let output = bin_path(td, "target_prog_out");
    let hooks = write_hooks(td, "h", &replace_hook_toml(&handler, "target"));
    let result = rewrite_no_cov(&input, &output, &hooks);
    assert_eq!(result.hooks_applied, 1);
    let preload = result
        .hook_preload_lib_path
        .expect("a companion library is generated");
    (output, preload)
}

#[test]
fn library_handler_on_a_non_pie_executable() {
    let td = test_dir();
    let (output, _) = hooked_target(td.path(), false);
    let r = run_as_is(&output, &[], &[]);
    assert_eq!(r.code, Some(77), "stderr: {}", r.stderr);
    assert_eq!(count_loaded(&r.stderr), 1);
}

/// R12: the companion crashed at start-up because a PIE executable was treated as a
/// fixed-address one.
#[test]
fn library_handler_on_a_pie_executable() {
    let td = test_dir();
    let (output, _) = hooked_target(td.path(), true);
    let r = run_as_is(&output, &[], &[]);
    assert_eq!(r.code, Some(77), "stderr: {}", r.stderr);
    assert_eq!(count_loaded(&r.stderr), 1);
}

/// What had to be done once still works: a companion that is preloaded is the library
/// the file names, the loader has it once, and the handlers are connected once.
#[test]
fn preloading_the_companion_as_well_changes_nothing() {
    for pie in [false, true] {
        let td = test_dir();
        let (output, preload) = hooked_target(td.path(), pie);
        let r = run_preloaded(&output, &preload, &[], &[]);
        assert_eq!(r.code, Some(77), "pie={pie}, stderr: {}", r.stderr);
        assert_eq!(count_loaded(&r.stderr), 1, "pie={pie}");
    }
}

/// The file cannot do without its companion, and the loader says which file is missing.
/// (Without it the program used to start, and to call address 0 at its first hook.)
#[test]
fn a_missing_companion_is_named_by_the_loader() {
    let td = test_dir();
    let (output, preload) = hooked_target(td.path(), true);
    std::fs::remove_file(&preload).unwrap();
    let r = run_as_is(&output, &[], &[]);
    assert_eq!(
        r.code,
        Some(127),
        "stdout {:?} stderr {:?}",
        r.stdout,
        r.stderr
    );
    let name = preload.file_name().unwrap().to_string_lossy();
    assert!(r.stderr.contains(&*name), "stderr: {}", r.stderr);
}

/// A child that inherits LD_PRELOAD (`system()` starts /bin/sh) must be left alone: no
/// crash, no writes into the shell, and the handler library is not loaded into it.
#[test]
fn children_that_inherit_the_preload_are_untouched() {
    for pie in [false, true] {
        let td = test_dir();
        let (output, preload) = hooked_target(td.path(), pie);
        let r = run_preloaded(&output, &preload, &["s"], &[]);
        assert_eq!(
            r.code,
            Some(77),
            "pie={pie}: the child must run `true` fine; stdout {:?} stderr {:?}",
            r.stdout,
            r.stderr
        );
        assert_eq!(
            count_loaded(&r.stderr),
            1,
            "pie={pie}: the handler library must be loaded in the hooked process only: {}",
            r.stderr
        );
    }
}

/// A hooked shared object: the companion finds it by its truant segment, whatever its
/// name, and patches the slots at its load base.
#[test]
fn library_handler_on_a_shared_object_target() {
    let td = test_dir();
    let handler = compile_so(td.path(), "handler", HANDLER_SRC);
    let lib = compile_so(
        td.path(),
        "t",
        "__attribute__((noinline)) int lib_target(void) { return 42; }\n",
    );
    // The driver links against the original; the rewritten library replaces it by name.
    let driver_src = td.path().join("drv.c");
    std::fs::write(
        &driver_src,
        "extern int lib_target(void);\nint main(void) { return lib_target(); }\n",
    )
    .unwrap();
    let driver = td.path().join("drv");
    let status = Command::new("gcc")
        .args(["-O0", "-no-pie", "-o"])
        .arg(&driver)
        .arg(&driver_src)
        .arg(format!("-L{}", td.path().display()))
        .args(["-l:t.so"])
        .status()
        .expect("gcc");
    assert!(status.success(), "link driver");
    let _ = std::fs::remove_file(&driver_src);

    let rewritten_dir = td.path().join("rw");
    std::fs::create_dir(&rewritten_dir).unwrap();
    let rewritten = rewritten_dir.join("t.so");
    let hooks = write_hooks(td.path(), "so", &replace_hook_toml(&handler, "lib_target"));
    let result = rewrite_no_cov(&lib, &rewritten, &hooks);
    assert_eq!(result.hooks_applied, 1);
    let preload = result.hook_preload_lib_path.expect("companion library");

    let library_path = [("LD_LIBRARY_PATH", rewritten_dir.as_path())];
    let r = run_as_is(&driver, &[], &library_path);
    assert_eq!(r.code, Some(77), "stderr: {}", r.stderr);
    let r = run_preloaded(&driver, &preload, &[], &library_path);
    assert_eq!(r.code, Some(77), "preloaded as well; stderr: {}", r.stderr);
}

/// Two hooks that name the same handler used to define `my_handler_ptr` twice.
#[test]
fn two_hooks_may_share_a_handler() {
    let td = test_dir();
    let handler = compile_so(td.path(), "handler", HANDLER_SRC);
    let input = compile(
        td.path(),
        "two",
        r#"
        __attribute__((noinline)) int f1(void) { return 1; }
        __attribute__((noinline)) int f2(void) { return 2; }
        int main(void) { return f1() + f2(); }
    "#,
        false,
    );
    let output = bin_path(td.path(), "two_out");
    let toml = format!(
        "[hooks]\nlibrary = \"{}\"\n\n\
         [[hook]]\ntarget = \"f1\"\nmode = \"replace\"\nhandler = \"my_handler\"\n\n\
         [[hook]]\ntarget = \"f2\"\nmode = \"replace\"\nhandler = \"my_handler\"\n",
        handler.display()
    );
    let hooks = write_hooks(td.path(), "two", &toml);
    let result = rewrite_no_cov(&input, &output, &hooks);
    assert_eq!(result.hooks_applied, 2);
    assert!(result.hook_preload_lib_path.is_some(), "companion library");
    let r = run_as_is(&output, &[], &[]);
    assert_eq!(r.code, Some(154), "77 + 77; stderr: {}", r.stderr);
}

/// The generated C source and the directory the companion is built in are build
/// intermediates: nothing of them may be left next to the output.
#[test]
fn the_generated_source_file_is_removed() {
    let td = test_dir();
    let (output, preload) = hooked_target(td.path(), false);
    assert_eq!(
        names_in(td.path()),
        [
            "h.toml",
            "handler.so",
            "target_prog",
            "target_prog_out",
            "target_prog_out.hook_preload.so",
        ]
    );
    assert!(preload.exists() && output.exists());
    assert!(preload.is_absolute(), "companion path {preload:?}");
}

/// The GNU loader replaces `$ORIGIN`, `$LIB` and `$PLATFORM` in the name of a library it
/// is to load. An output in a directory with such a name got a companion that the loader
/// then looked for somewhere else (`a$LIB` became `alib/x86_64-linux-gnu`), and the
/// rewritten program did not start. Such a path is refused, for the companion and for the
/// handler library, and nothing is written.
#[test]
fn a_path_that_the_loader_would_change_is_refused() {
    let td = test_dir();
    let dir = td.path();
    let input = compile(dir, "target_prog", TARGET_SRC, true);

    let handler = compile_so(dir, "handler", HANDLER_SRC);
    let hooks = write_hooks(dir, "h", &replace_hook_toml(&handler, "target"));
    let odd = dir.join("a$LIB");
    std::fs::create_dir(&odd).unwrap();
    let mut config = coverage_config(&input, &odd.join("out"));
    config.hooks = Some(hooks);
    let err = truant::rewrite(&config).expect_err("the loader would look elsewhere");
    let msg = format!("{err:#}");
    assert!(msg.contains("`$LIB`") && msg.contains("companion"), "{msg}");
    assert!(
        names_in(&odd).is_empty(),
        "nothing is written: {:?}",
        names_in(&odd)
    );

    // The handler library: the companion gives its path to dlopen.
    let elsewhere = dir.join("${ORIGIN}");
    std::fs::create_dir(&elsewhere).unwrap();
    let handler = compile_so(&elsewhere, "handler", HANDLER_SRC);
    let hooks = write_hooks(dir, "h2", &replace_hook_toml(&handler, "target"));
    let plain = dir.join("plain");
    std::fs::create_dir(&plain).unwrap();
    let mut config = coverage_config(&input, &plain.join("out"));
    config.hooks = Some(hooks);
    let err = truant::rewrite(&config).expect_err("dlopen would look elsewhere");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("`$ORIGIN`") && msg.contains("handler library"),
        "{msg}"
    );
    assert!(
        names_in(&plain).is_empty(),
        "nothing is written: {:?}",
        names_in(&plain)
    );

    // A dollar sign that is no token of the loader is a character like any other.
    let fine = dir.join("b$x");
    std::fs::create_dir(&fine).unwrap();
    let handler = compile_so(dir, "handler", HANDLER_SRC);
    let hooks = write_hooks(dir, "h3", &replace_hook_toml(&handler, "target"));
    let output = fine.join("out");
    rewrite_no_cov(&input, &output, &hooks);
    let r = run_as_is(&output, &[], &[]);
    assert_eq!(r.code, Some(77), "stderr: {}", r.stderr);
}

/// The handler library is loaded when the rewritten file is, by the companion, and a
/// library that cannot be loaded ends the process there. What the loader is certain to
/// refuse is refused when the file is rewritten: the rewrite said "1 hook applied" for a
/// text file, a program and a library for another machine alike.
#[test]
fn a_handler_library_that_the_loader_cannot_load_is_refused() {
    let td = test_dir();
    let dir = td.path();
    let input = compile(dir, "target_prog", TARGET_SRC, true);

    let text = dir.join("text.so");
    std::fs::write(&text, "GROUP ( libhandlers.so.1 )\n").unwrap();
    let program = compile(dir, "a_program", TARGET_SRC, false);
    // The library of another machine: this one, with the other machine's number.
    let other = dir.join("other.so");
    let mut image = std::fs::read(compile_so(dir, "handler", HANDLER_SRC)).unwrap();
    let another: u16 = if cfg!(target_arch = "x86_64") {
        0xB7
    } else {
        0x3E
    };
    image[18..20].copy_from_slice(&another.to_le_bytes());
    std::fs::write(&other, &image).unwrap();

    for (library, said) in [
        (&text, "is not an ELF file"),
        (&program, "is not a shared library"),
        (&other, "is for another machine"),
    ] {
        let hooks = write_hooks(dir, "h", &replace_hook_toml(library, "target"));
        let output = dir.join("out");
        let mut config = coverage_config(&input, &output);
        config.hooks = Some(hooks);
        let err = truant::rewrite(&config).expect_err("the loader cannot load that library");
        let msg = format!("{err:#}");
        assert!(msg.contains(said), "{}: {msg}", library.display());
        assert!(
            msg.contains(&*library.to_string_lossy()),
            "the library is named: {msg}"
        );
        assert!(
            !output.exists(),
            "nothing is written for {}",
            library.display()
        );
        assert!(!dir.join("out.hook_preload.so").exists());
    }
}

/// What may still work is rewritten, with a warning that says what is in doubt: a handler
/// the library does not define itself (a library it needs may), and a library that is not
/// there when the file is rewritten (it may be when the file is loaded). Both were passed
/// over in silence; the rewritten program aborts when it starts if the doubt was right.
#[test]
fn a_handler_library_in_doubt_is_warned_about() {
    let td = test_dir();
    let dir = td.path();
    let input = compile(dir, "target_prog", TARGET_SRC, true);
    let handler = compile_so(dir, "handler", HANDLER_SRC);
    let rewrite = |hooks: &str, output: &str| {
        let hooks = write_hooks(dir, output, hooks);
        let out = Command::new(env!("CARGO_BIN_EXE_truant"))
            .arg(&input)
            .arg("-o")
            .arg(dir.join(output))
            .arg("--hooks")
            .arg(&hooks)
            .arg("--no-coverage")
            .env("NO_COLOR", "1")
            .output()
            .expect("run truant");
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };

    // Nothing in doubt: no warning about the library. (There can be another one: a
    // program for AArch64, as GNU ld lays it out, has no program header entry to spare
    // but the one of its build ID, and the rewrite says that it took it.)
    let (code, stderr) = rewrite(&replace_hook_toml(&handler, "target"), "fine");
    assert_eq!(code, Some(0), "{stderr}");
    assert!(!stderr.contains("the handler library"), "{stderr}");

    let misspelt = replace_hook_toml(&handler, "target").replace("my_handler", "my_handlr");
    let (code, stderr) = rewrite(&misspelt, "misspelt");
    assert_eq!(code, Some(0), "{stderr}");
    assert!(
        stderr.contains("WARN") && stderr.contains("does not define `my_handlr`"),
        "{stderr}"
    );
    // (That program is not started here: it aborts, and a test run crashes enough programs.)

    let absent = replace_hook_toml(&dir.join("not_built_yet.so"), "target");
    let (code, stderr) = rewrite(&absent, "absent");
    assert_eq!(code, Some(0), "{stderr}");
    assert!(
        stderr.contains("WARN") && stderr.contains("cannot be read"),
        "{stderr}"
    );
    // The library arrives before the program is started: nothing was wrong.
    std::fs::copy(&handler, dir.join("not_built_yet.so")).unwrap();
    let r = run_as_is(&dir.join("absent"), &[], &[]);
    assert_eq!(r.code, Some(77), "stderr: {}", r.stderr);
}

/// A rewrite that fails when the companion is already built (here: the output is a
/// directory) leaves a companion from before as it was. A file from before names that
/// companion, and would be left with one that is not its own, or with none.
#[test]
fn a_failed_rewrite_leaves_the_companion_from_before_alone() {
    let td = test_dir();
    let handler = compile_so(td.path(), "handler", HANDLER_SRC);
    let input = compile(td.path(), "target_prog", TARGET_SRC, true);
    let hooks = write_hooks(td.path(), "h", &replace_hook_toml(&handler, "target"));
    let output = td.path().join("out");
    std::fs::create_dir(&output).unwrap();
    let companion = td.path().join("out.hook_preload.so");
    std::fs::write(&companion, b"the companion from before").unwrap();
    let before = names_in(td.path());

    let mut config = coverage_config(&input, &output);
    config.hooks = Some(hooks);
    let err = truant::rewrite(&config).expect_err("a directory cannot be written as a file");
    let msg = format!("{err:#}");
    assert!(msg.contains("failed to write"), "{msg}");
    assert_eq!(
        std::fs::read(&companion).unwrap(),
        b"the companion from before"
    );
    assert_eq!(names_in(td.path()), before, "nothing new, nothing gone");
}

/// The hook library is named relative to the directory truant ran in, but the hooked
/// program is started from anywhere: the path in the companion must be absolute.
#[test]
fn a_relative_library_path_works_from_another_directory() {
    let td = test_dir();
    let handler = compile_so(td.path(), "handler", HANDLER_SRC);
    assert!(handler.ends_with("handler.so"));
    let input = compile(td.path(), "rel_prog", TARGET_SRC, false);
    let toml = "[hooks]\nlibrary = \"./handler.so\"\n\n\
                [[hook]]\ntarget = \"target\"\nmode = \"replace\"\nhandler = \"my_handler\"\n";
    std::fs::write(td.path().join("rel.toml"), toml).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_truant"))
        .current_dir(td.path())
        .args([
            "rel_prog",
            "-o",
            "rel_out",
            "--hooks",
            "rel.toml",
            "--no-coverage",
        ])
        .output()
        .expect("run truant");
    assert!(
        status.status.success(),
        "truant failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    let _ = input;
    let elsewhere = test_dir();
    // The output was named relative to that directory as well, and so was its companion:
    // the name of the companion in the file is absolute too.
    let r = {
        let mut cmd = Command::new(td.path().join("rel_out"));
        cmd.current_dir(elsewhere.path()).env_remove("LD_PRELOAD");
        let out = cmd.output().expect("run");
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    assert_eq!(r.0, Some(77), "started from another directory: {}", r.1);
}

/// Handler names are pasted into generated C: anything that is not an identifier is an
/// error, reported before a single byte is written.
#[test]
fn handler_names_must_be_c_identifiers() {
    let td = test_dir();
    let handler = compile_so(td.path(), "handler", HANDLER_SRC);
    let input = compile(td.path(), "ident", TARGET_SRC, false);
    let output = bin_path(td.path(), "ident_out");
    let hooks = write_hooks(
        td.path(),
        "ident",
        &format!(
            "[hooks]\nlibrary = \"{}\"\n\n[[hook]]\ntarget = \"target\"\nmode = \"pre\"\n\
             handler = \"a\\\"; system(\\\"id\\\"); //\"\n",
            handler.display()
        ),
    );
    let config = truant::RewriteConfig {
        input,
        output: output.clone(),
        forkserver: false,
        dry_run: false,
        heap_san: false,
        sidecar_san: false,
        persistent_addr: None,
        persistent_count: 1000,
        defer: false,
        #[cfg(feature = "coverage")]
        validate: false,
        instrument_modules: None,
        patch_filter: Default::default(),
        hooks: Some(hooks),
        no_coverage: true,
    };
    let err = truant::rewrite(&config).expect_err("an injected handler name must be refused");
    let msg = format!("{err:#}");
    assert!(msg.contains("C identifier"), "{msg}");
    assert!(!output.exists(), "no output may be written");
    assert_eq!(
        names_in(td.path()),
        ["handler.so", "ident", "ident.toml"],
        "no companion files may be written"
    );
}

/// A handler library whose one handler writes `mark` to stderr.
fn marking_handler(dir: &Path, name: &str, mark: char) -> PathBuf {
    compile_so(
        dir,
        name,
        &format!(
            "#include <unistd.h>\nvoid mark(void *ctx) {{ (void)ctx; write(2, \"{mark}\", 1); }}\n"
        ),
    )
}

fn pre_hook_toml(library: &Path, target: &str) -> String {
    format!(
        "[hooks]\nlibrary = \"{}\"\n\n[[hook]]\ntarget = \"{target}\"\nmode = \"pre\"\nhandler = \"mark\"\n",
        library.display()
    )
}

/// A rewritten program and a rewritten library in one process, each with handlers of its
/// own. The new segments of two small objects lie at the same address in their files, and
/// so do their first slots: each companion took the first rewritten object it met (the
/// program), the library's slot stayed empty and its hook called address 0.
#[test]
fn two_rewritten_objects_each_get_their_own_handlers() {
    for (how, rewrite) in REWRITES {
        let td = test_dir();
        let dir = td.path();
        let lib = compile_so(
            dir,
            "two",
            "__attribute__((noinline)) int in_library(int x) {\n    int s = 0;\n    for (int i = 0; i < x + 3; i++) s += i * x;\n    return s * 2 + 1;\n}\n",
        );
        let driver_src = dir.join("drv.c");
        std::fs::write(
            &driver_src,
            "#include <stdio.h>\nint in_library(int);\n__attribute__((noinline)) int in_program(int x) {\n    int s = 0;\n    for (int i = 0; i < x + 4; i++) s += i ^ x;\n    return s + 5;\n}\nint main(void) {\n    int a = in_program(1);\n    int b = in_library(2);\n    printf(\"%d %d\\n\", a, b);\n    return 0;\n}\n",
        )
        .unwrap();
        let driver = dir.join("drv");
        let status = Command::new("gcc")
            .args(["-O1", "-o"])
            .arg(&driver)
            .arg(&driver_src)
            .arg(format!("-L{}", dir.display()))
            .args(["-l:two.so"])
            .status()
            .expect("gcc");
        assert!(status.success(), "link driver");

        let rewritten_dir = dir.join("rw");
        std::fs::create_dir(&rewritten_dir).unwrap();
        let for_program = write_hooks(
            dir,
            "p",
            &pre_hook_toml(&marking_handler(dir, "hp", 'P'), "in_program"),
        );
        let for_library = write_hooks(
            dir,
            "l",
            &pre_hook_toml(&marking_handler(dir, "hl", 'L'), "in_library"),
        );
        let program = rewrite(&driver, &rewritten_dir.join("drv"), &for_program);
        let library = rewrite(&lib, &rewritten_dir.join("two.so"), &for_library);
        let companions = [
            program
                .hook_preload_lib_path
                .expect("the program's companion"),
            library
                .hook_preload_lib_path
                .expect("the library's companion"),
        ];

        // As the loader brings them in, and preloaded as well, in either order.
        let orders: [&[usize]; 3] = [&[], &[0, 1], &[1, 0]];
        for order in orders {
            let mut cmd = Command::new(rewritten_dir.join("drv"));
            cmd.env("LD_LIBRARY_PATH", &rewritten_dir);
            if order.is_empty() {
                cmd.env_remove("LD_PRELOAD");
            } else {
                let preload = std::env::join_paths(order.iter().map(|&i| &companions[i]));
                cmd.env("LD_PRELOAD", preload.unwrap());
            }
            let out = output_retrying(&mut cmd);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(
                out.status.code(),
                Some(0),
                "{how}, companions preloaded {order:?}: {:?}, stderr {stderr:?}",
                out.status
            );
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "16 41\n",
                "{how}, {order:?}"
            );
            // Each function ran its own handler, once.
            assert_eq!(stderr, "PL", "{how}, companions preloaded {order:?}");
        }
    }
}

const PLUGIN_SRC: &str = "__attribute__((noinline)) int in_plugin(int x) {\n    int s = 0;\n    for (int i = 0; i < x + 3; i++) s += i * x;\n    return s * 2 + 1;\n}\n";

/// Loads the plug-in named on its command line, calls it, and lets go of it: three times.
const HOST_SRC: &str = r#"
#include <dlfcn.h>
#include <stdio.h>
int main(int argc, char **argv) {
    if (argc < 2) return 1;
    for (int round = 0; round < 3; round++) {
        void *plugin = dlopen(argv[1], RTLD_NOW);
        if (!plugin) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        int (*in_plugin)(int) = (int (*)(int))dlsym(plugin, "in_plugin");
        if (!in_plugin) return 3;
        printf("%d\n", in_plugin(2));
        fflush(stdout);
        if (dlclose(plugin) != 0) return 4;
    }
    return 0;
}
"#;

/// Compile `src` to `name` in `dir` with these further arguments, or say why not.
fn gcc(dir: &Path, name: &str, src: &str, args: &[&str]) -> Result<PathBuf, String> {
    let src_path = dir.join(format!("{name}.c"));
    let out_path = dir.join(name);
    std::fs::write(&src_path, src).unwrap();
    let out = Command::new("gcc")
        .arg("-O1")
        .args(args)
        .arg("-o")
        .arg(&out_path)
        .arg(&src_path)
        .arg("-ldl")
        .output()
        .expect("gcc");
    let _ = std::fs::remove_file(&src_path);
    if out.status.success() {
        Ok(out_path)
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

/// Run the host on `plugin` and check that all three rounds ran the function and its
/// handler.
fn assert_three_rounds(host: &Path, plugin: &Path, what: &str) {
    let mut cmd = Command::new(host);
    cmd.arg(plugin).env_remove("LD_PRELOAD");
    let r = run_command(&mut cmd);
    assert_eq!(
        (r.code, r.stdout.as_str(), r.stderr.as_str()),
        (Some(0), "41\n41\n41\n", "MMM"),
        "{what}"
    );
}

type Rewrite = fn(&Path, &Path, &Path) -> truant::RewriteResult;
const REWRITES: [(&str, Rewrite); 2] =
    [("hooks only", rewrite_no_cov), ("coverage", rewrite_hooked)];

/// A program loads a rewritten plug-in when it is already running, lets go of it, and loads
/// it again. No companion that is preloaded can connect the handlers of an object that is
/// not there yet: its constructor ran when the program started. The first hook of the
/// plug-in called address 0.
#[test]
fn a_plugin_that_is_loaded_later_gets_its_handlers_every_time() {
    for (how, rewrite) in REWRITES {
        let td = test_dir();
        let dir = td.path();
        let host = gcc(dir, "host", HOST_SRC, &[]).expect("compile the host");
        let plugin = gcc(dir, "plugin.so", PLUGIN_SRC, &["-shared", "-fPIC"]).expect("plug-in");
        assert_three_rounds_unhooked(&host, &plugin);

        let hooks = write_hooks(
            dir,
            "h",
            &pre_hook_toml(&marking_handler(dir, "handler", 'M'), "in_plugin"),
        );
        let rewritten = dir.join("plugin.rw.so");
        let result = rewrite(&plugin, &rewritten, &hooks);
        assert_eq!(result.hooks_applied, 1, "{how}");
        assert_three_rounds(&host, &rewritten, how);

        // The name of the companion is in a string table that lies in the new segment:
        // what strip writes has to have it too.
        if require_tools(&["strip"]) {
            let stripped = dir.join("plugin.stripped.so");
            let status = Command::new("strip")
                .arg("-o")
                .arg(&stripped)
                .arg(&rewritten)
                .status()
                .expect("strip");
            assert!(status.success(), "{how}: strip");
            assert_three_rounds(&host, &stripped, &format!("{how}, stripped"));
        }
    }
}

/// The original plug-in: what the function returns, and no handler.
fn assert_three_rounds_unhooked(host: &Path, plugin: &Path) {
    let mut cmd = Command::new(host);
    cmd.arg(plugin).env_remove("LD_PRELOAD");
    let r = run_command(&mut cmd);
    assert_eq!(
        (r.code, r.stdout.as_str(), r.stderr.as_str()),
        (Some(0), "41\n41\n41\n", "")
    );
}

/// Where the loader finds the dynamic section of `file`, and the libraries it names.
fn dynamic_of(file: &Path) -> (u64, Vec<String>) {
    let data = std::fs::read(file).unwrap();
    let elf = goblin::elf::Elf::parse(&data).unwrap();
    let at = elf
        .program_headers
        .iter()
        .find(|ph| ph.p_type == goblin::elf::program_header::PT_DYNAMIC)
        .expect("PT_DYNAMIC")
        .p_vaddr;
    (at, elf.libraries.iter().map(|l| l.to_string()).collect())
}

/// Whether the dynamic section of `file` ends with its last entry: no spare one behind it.
fn dynamic_section_is_full(file: &Path) -> bool {
    let data = std::fs::read(file).unwrap();
    let elf = goblin::elf::Elf::parse(&data).unwrap();
    let section = elf
        .section_headers
        .iter()
        .find(|sh| sh.sh_type == goblin::elf::section_header::SHT_DYNAMIC)
        .expect(".dynamic");
    let bytes = &data[section.file_range().expect("in the file")];
    let entries: Vec<u64> = bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|e| u64::from_le_bytes(e[..8].try_into().unwrap()))
        .collect();
    entries.iter().position(|&tag| tag == 0) == Some(entries.len() - 1)
}

/// Compile `src` with `args` so that its dynamic section ends with its last entry. How
/// many entries GNU ld leaves behind the end for a number it is given depends on the file
/// (it counts the end among them, and a program at a fixed address gets one more): the
/// first number that leaves none is taken. `None`, with a note, when this linker leaves
/// some whatever it is asked: there is then nothing here to show.
fn without_spare_entries(dir: &Path, name: &str, src: &str, args: &[&str]) -> Option<PathBuf> {
    let mut why = String::new();
    for spare in ["-Wl,--spare-dynamic-tags=1", "-Wl,--spare-dynamic-tags=0"] {
        let mut all = args.to_vec();
        all.push(spare);
        match gcc(dir, name, src, &all) {
            Ok(built) if dynamic_section_is_full(&built) => return Some(built),
            Ok(_) => why.push_str(&format!("{spare}: spare entries all the same; ")),
            Err(e) => why.push_str(&format!("{spare}: {e}; ")),
        }
    }
    eprintln!("SKIP: no dynamic section without spare entries from this linker: {why}");
    None
}

/// A dynamic section in which the linker left no spare entry (lld leaves none; GNU ld is
/// asked not to here) has no room for the name of the companion, or for the init code of
/// a library. It is copied into the new segment with the new entries, and the program
/// header the loader goes by points at the copy. `strip` writes the file anew from its
/// sections: the copy and the string table with the companion's name have to be among
/// them.
#[test]
fn a_dynamic_section_without_a_spare_entry_moves_and_survives_strip() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    for (how, rewrite) in REWRITES {
        let td = test_dir();
        let dir = td.path();
        let host = gcc(dir, "host", HOST_SRC, &[]).expect("compile the host");
        let Some(plugin) =
            without_spare_entries(dir, "plugin.so", PLUGIN_SRC, &["-shared", "-fPIC"])
        else {
            return;
        };
        let (was_at, needed_before) = dynamic_of(&plugin);

        let hooks = write_hooks(
            dir,
            "h",
            &pre_hook_toml(&marking_handler(dir, "handler", 'M'), "in_plugin"),
        );
        let rewritten = dir.join("plugin.rw.so");
        let result = rewrite(&plugin, &rewritten, &hooks);
        let companion = result.hook_preload_lib_path.expect("companion library");
        let (is_at, needed) = dynamic_of(&rewritten);
        assert_ne!(is_at, was_at, "{how}: the section moved");
        assert!(is_at >= result.segment_va, "{how}: into the new segment");
        let mut expected = needed_before.clone();
        expected.push(companion.to_string_lossy().into_owned());
        assert_eq!(
            needed, expected,
            "{how}: what it needed, then the companion"
        );
        assert_three_rounds(&host, &rewritten, how);

        let stripped = dir.join("plugin.stripped.so");
        let status = Command::new("strip")
            .arg("-o")
            .arg(&stripped)
            .arg(&rewritten)
            .status()
            .expect("strip");
        assert!(status.success(), "{how}: strip");
        assert_eq!(dynamic_of(&stripped), (is_at, expected), "{how}: stripped");
        assert_three_rounds(&host, &stripped, &format!("{how}, stripped"));
    }
}

/// A file with neither a spare dynamic entry nor a spare program header: the dynamic
/// section moves, and so does the program header table. The table that the loader reads
/// has to be the one that says where the dynamic section is now. It was copied before
/// that was written into it: the loader read the section the file came with, which names
/// no companion (and, for a library, has no entry for the code that finds the coverage
/// map).
///
/// (The library has its code in the segment of its headers: with two segments that can
/// share a program header entry, the table stays where it is.)
#[test]
fn a_moved_dynamic_section_is_found_through_a_moved_program_header_table() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for (how, rewrite) in REWRITES {
        let td = test_dir();
        let dir = td.path();
        let host = gcc(dir, "host", HOST_SRC, &[]).expect("compile the host");
        let flags = ["-shared", "-fPIC", CODE_WITH_THE_HEADERS];
        let Some(built) = without_spare_entries(dir, "built.so", PLUGIN_SRC, &flags) else {
            return;
        };
        let plugin = dir.join("plugin.so");
        std::fs::write(&plugin, notes_to_unknown(&std::fs::read(&built).unwrap())).unwrap();
        assert_three_rounds_unhooked(&host, &plugin);

        let hooks = write_hooks(
            dir,
            "h",
            &pre_hook_toml(&marking_handler(dir, "handler", 'M'), "in_plugin"),
        );
        let rewritten = dir.join("plugin.rw.so");
        let result = rewrite(&plugin, &rewritten, &hooks);
        let companion = result.hook_preload_lib_path.expect("companion library");
        assert_ne!(
            phoff(&std::fs::read(&rewritten).unwrap()),
            phoff(&std::fs::read(&plugin).unwrap()),
            "{how}: the program header table was meant to move"
        );
        let (is_at, needed) = dynamic_of(&rewritten);
        assert_ne!(is_at, dynamic_of(&plugin).0, "{how}: the section moved");
        assert_eq!(
            needed.last().map(String::as_str),
            Some(&*companion.to_string_lossy()),
            "{how}: the loader reads the name of the companion"
        );
        assert_three_rounds(&host, &rewritten, how);

        // Without hooks: the entry for the code that finds the coverage map is one the
        // loader reads.
        let covered = dir.join("plugin.cov.so");
        let result = rewrite_coverage(&plugin, &covered);
        let data = std::fs::read(&covered).unwrap();
        let elf = goblin::elf::Elf::parse(&data).unwrap();
        let init = elf
            .dynamic
            .as_ref()
            .and_then(|d| {
                d.dyns
                    .iter()
                    .find(|e| e.d_tag == goblin::elf::dynamic::DT_INIT)
            })
            .map(|e| e.d_val)
            .expect("DT_INIT in the dynamic section the loader reads");
        assert!(
            (result.segment_va..result.segment_va + result.segment_size).contains(&init),
            "{how}: DT_INIT 0x{init:x} is the init code in the new segment"
        );
        assert_three_rounds_unhooked(&host, &covered);
    }
}

/// The same for a program, position independent or not: its companion is named in a
/// dynamic section that had to move, and the program runs its handler, stripped or not.
#[test]
fn a_program_without_a_spare_dynamic_entry_names_its_companion() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    for pie in ["-pie", "-no-pie"] {
        let td = test_dir();
        let dir = td.path();
        let handler = compile_so(dir, "handler", HANDLER_SRC);
        let Some(input) = without_spare_entries(dir, "prog", TARGET_SRC, &[pie]) else {
            continue;
        };
        let output = bin_path(dir, "prog_out");
        let hooks = write_hooks(dir, "h", &replace_hook_toml(&handler, "target"));
        let result = rewrite_hooked(&input, &output, &hooks);
        assert_eq!(result.hooks_applied, 1, "{pie}");
        assert_ne!(dynamic_of(&output).0, dynamic_of(&input).0, "{pie}: moved");
        let r = run_as_is(&output, &[], &[]);
        assert_eq!(r.code, Some(77), "{pie}, stderr: {}", r.stderr);

        let stripped = dir.join("prog_stripped");
        let status = Command::new("strip")
            .arg("-o")
            .arg(&stripped)
            .arg(&output)
            .status()
            .expect("strip");
        assert!(status.success(), "{pie}: strip");
        let r = run_as_is(&stripped, &[], &[]);
        assert_eq!(r.code, Some(77), "{pie}, stripped, stderr: {}", r.stderr);
    }
}
