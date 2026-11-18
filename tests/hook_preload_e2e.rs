//! B9: the companion LD_PRELOAD library that resolves library hook handlers.
//!
//! The companion's constructor dlopen()s the user's handler library and stores the
//! handler addresses into data slots of the rewritten binary. It used to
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

fn run_preloaded(binary: &Path, preload: &Path, args: &[&str], envs: &[(&str, &Path)]) -> Run {
    let mut cmd = Command::new(binary);
    cmd.args(args).env("LD_PRELOAD", preload);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = output_retrying(&mut cmd);
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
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
    let (output, preload) = hooked_target(td.path(), false);
    let r = run_preloaded(&output, &preload, &[], &[]);
    assert_eq!(r.code, Some(77), "stderr: {}", r.stderr);
    assert_eq!(count_loaded(&r.stderr), 1);
}

/// R12: the companion crashed at start-up because a PIE executable was treated as a
/// fixed-address one.
#[test]
fn library_handler_on_a_pie_executable() {
    let td = test_dir();
    let (output, preload) = hooked_target(td.path(), true);
    let r = run_preloaded(&output, &preload, &[], &[]);
    assert_eq!(r.code, Some(77), "stderr: {}", r.stderr);
    assert_eq!(count_loaded(&r.stderr), 1);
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

    let r = run_preloaded(
        &driver,
        &preload,
        &[],
        &[("LD_LIBRARY_PATH", rewritten_dir.as_path())],
    );
    assert_eq!(r.code, Some(77), "stderr: {}", r.stderr);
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
    let preload = result.hook_preload_lib_path.expect("companion library");
    let r = run_preloaded(&output, &preload, &[], &[]);
    assert_eq!(r.code, Some(154), "77 + 77; stderr: {}", r.stderr);
}

/// The generated C source is a build intermediate: it must not be left next to the output.
#[test]
fn the_generated_source_file_is_removed() {
    let td = test_dir();
    let (output, preload) = hooked_target(td.path(), false);
    let mut leftovers: Vec<_> = std::fs::read_dir(td.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "c"))
        .collect();
    leftovers.sort();
    assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
    assert!(preload.exists() && output.exists());
    assert!(preload.is_absolute(), "companion path {preload:?}");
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
    let r = {
        let mut cmd = Command::new(td.path().join("rel_out"));
        cmd.current_dir(elsewhere.path())
            .env("LD_PRELOAD", td.path().join("rel_out.hook_preload.so"));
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
        hooks: Some(hooks),
        no_coverage: true,
    };
    let err = truant::rewrite(&config).expect_err("an injected handler name must be refused");
    let msg = format!("{err:#}");
    assert!(msg.contains("C identifier"), "{msg}");
    assert!(!output.exists(), "no output may be written");
    assert!(
        !td.path().join("ident_out.hook_preload.so").exists()
            && !td.path().join("ident_out.hook_preload.c").exists(),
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
    type Rewrite = fn(&Path, &Path, &Path) -> truant::RewriteResult;
    let rewrites: [(&str, Rewrite); 2] =
        [("hooks only", rewrite_no_cov), ("coverage", rewrite_hooked)];
    for (how, rewrite) in rewrites {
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

        for order in [[0, 1], [1, 0]] {
            let preload = std::env::join_paths(order.map(|i| &companions[i])).unwrap();
            let mut cmd = Command::new(rewritten_dir.join("drv"));
            cmd.env("LD_PRELOAD", &preload)
                .env("LD_LIBRARY_PATH", &rewritten_dir);
            let out = output_retrying(&mut cmd);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(
                out.status.code(),
                Some(0),
                "{how}, companions in order {order:?}: {:?}, stderr {stderr:?}",
                out.status
            );
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "16 41\n",
                "{how}, {order:?}"
            );
            // Each function ran its own handler, once.
            assert_eq!(stderr, "PL", "{how}, companions in order {order:?}");
        }
    }
}
