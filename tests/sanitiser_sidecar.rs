//! The LD_PRELOAD sidecar memory sanitiser (`--sidecar-san` on a dynamically linked binary).
//!
//! It wraps the allocator and the memory functions and logs every call to a SysV shared
//! memory ring that a validator reads. These tests build the preload library with
//! `truant::sidecar_preload::generate_sidecar_preload_lib` and run programs under it, first
//! without the shared memory (pass-through mode, which has to be invisible).

#![cfg(all(target_os = "linux", feature = "coverage"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use common::*;

const EARLY_ALLOC: &str = include_str!("fixtures/sanitiser_early_alloc.c");

/// Build the sidecar library into `dir` and return its path.
fn sidecar_lib(dir: &Path) -> PathBuf {
    truant::sidecar_preload::generate_sidecar_preload_lib(&dir.join("prog"), false)
        .expect("the sidecar sanitiser library must compile")
}

/// Run `argv` with `preload` (a LD_PRELOAD value, or None for a plain run).
fn run_with(argv: &[&str], preload: Option<&std::ffi::OsStr>) -> Outcome {
    let mut cmd = Command::new(argv[0]);
    cmd.args(&argv[1..]).stdin(Stdio::null());
    if let Some(p) = preload {
        cmd.env("LD_PRELOAD", p);
    }
    run_command_with_limit(cmd, Duration::from_secs(60))
}

// ---------------------------------------------------------------------------------------
// C7: allocations made before the sanitiser is initialised
// ---------------------------------------------------------------------------------------

#[test]
fn blocks_allocated_before_the_sanitiser_starts_keep_working() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let lib = sidecar_lib(dir.path());
    let probe = compile_so(dir.path(), "early", EARLY_ALLOC);
    let prog = compile_bin(dir.path(), "nothing", "int main(void) { return 0; }\n");

    // The loader runs the constructors of LD_PRELOAD=a:b as b, then a, so the probe's
    // constructor allocates while the sanitiser has not yet looked up the real allocator.
    // The other order is checked too.
    for order in [[&lib, &probe], [&probe, &lib]] {
        let preload = std::env::join_paths(order).unwrap();
        let got = run_with(&[prog.to_str().unwrap()], Some(&preload));
        assert_eq!(got.code, Some(0), "{order:?}: {}", got.describe());
        assert_eq!(
            String::from_utf8_lossy(&got.stdout),
            "early alloc ok\n",
            "{order:?}: {}",
            got.describe()
        );
    }
}

/// grep under the sidecar library aborted with "realloc(): invalid pointer": it calls calloc
/// early, the sanitiser served that from a static buffer, and a later realloc handed the
/// buffer to glibc. Other everyday programs have to behave the same under the library.
#[test]
fn everyday_programs_behave_the_same_under_the_sidecar_library() {
    if !require_tools(&["gcc", "grep", "ls", "sort", "sed", "awk", "find"]) {
        return;
    }
    let dir = test_dir();
    let lib = sidecar_lib(dir.path());
    let data = dir.path().join("data.txt");
    std::fs::write(
        &data,
        "banana 3\napple 10\ncherry 7\nbanana split\ndate 1\n",
    )
    .unwrap();
    let data = data.to_str().unwrap().to_string();
    let dirname = dir.path().to_str().unwrap().to_string();

    let commands: Vec<Vec<&str>> = vec![
        vec!["grep", "-c", "an", &data],
        vec!["grep", "-n", "-e", "banana", "-e", "date", &data],
        vec!["grep", "-E", "^(apple|cherry) [0-9]+$", &data],
        vec!["grep", "-rn", "an", &dirname],
        // No -a: the parent directory is the shared temp dir, which changes between runs.
        vec!["ls", "-l", &dirname],
        vec!["sort", "-k2", "-n", &data],
        vec!["sed", "-n", "s/a/A/gp", &data],
        vec!["awk", "{ n += NF } END { print n }", &data],
        vec!["find", &dirname, "-name", "*.txt"],
    ];
    for argv in &commands {
        let plain = run_with(argv, None);
        let preloaded = run_with(argv, Some(lib.as_os_str()));
        assert_eq!(
            (plain.code, plain.signal, &plain.stdout, &plain.stderr),
            (
                preloaded.code,
                preloaded.signal,
                &preloaded.stdout,
                &preloaded.stderr
            ),
            "`{}` behaves differently under the sidecar library\n--- plain:\n{}\n--- preloaded:\n{}",
            argv.join(" "),
            plain.describe(),
            preloaded.describe()
        );
    }
}
