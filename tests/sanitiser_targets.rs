//! What a sanitiser option is refused for.
//!
//! A sanitiser that is asked for and left out, or put where it cannot work, gives a fuzzing
//! run that reports no memory errors because nothing looks for them. So a file an option
//! cannot be applied to is refused, with what to do instead, and nothing is written.

#![cfg(target_os = "linux")]

mod common;

use std::path::Path;
use std::process::{Command, Output, Stdio};

use common::*;

/// A library that hands memory to its caller and frees memory for it.
const LIBRARY: &str = r#"
#include <stdlib.h>
#include <string.h>
char *copy_of(const char *s)
{
    char *p = malloc(strlen(s) + 1);
    if (p)
        strcpy(p, s);
    return p;
}
void done_with(char *p)
{
    free(p);
}
"#;

fn truant(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_truant"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("truant should start")
}

/// The file names in `dir`, sorted.
fn files_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// `input` is rewritten without `option`, and refused with it: with a message that has all
/// of `words` in it, a failure status, and no file written. A dry run says the same.
fn assert_refused(dir: &Path, input: &Path, option: &str, words: &[&str]) {
    let before = files_in(dir);
    let output = dir.join("out");
    let (input, output) = (input.to_str().unwrap(), output.to_str().unwrap());

    let plain = truant(&[input, "-o", output]);
    assert!(
        plain.status.success(),
        "the file itself can be rewritten: {}",
        String::from_utf8_lossy(&plain.stderr)
    );
    std::fs::remove_file(output).unwrap();

    for extra in [&[][..], &["--dry-run"][..]] {
        let mut args = vec![input, "-o", output, option];
        args.extend_from_slice(extra);
        let refused = truant(&args);
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert!(
            !refused.status.success(),
            "{args:?} must fail, and said: {stderr}"
        );
        for word in words {
            assert!(
                stderr.contains(word),
                "{args:?}: no `{word}` in the message: {stderr}"
            );
        }
        assert_eq!(files_in(dir), before, "{args:?} left files behind");
    }
}

/// The allocator wrappers of `--heap-san` were written into a shared library like into a
/// static program, and its calls of malloc and free sent to them. With lazy binding that
/// gave the library an allocator of its own, and a program that frees what the library
/// allocated died of it (`free(): invalid size`); with immediate binding the loader bound
/// the calls to the C library again, and "2 allocator functions intercepted" was all there
/// was of the sanitiser.
#[test]
fn heap_san_on_a_shared_library_is_refused() {
    let dir = test_dir();
    for (name, flags) in [("lazy", "-Wl,-z,lazy"), ("now", "-Wl,-z,now")] {
        let library = compile_bin_flags(dir.path(), name, LIBRARY, &["-shared", "-fPIC", flags]);
        assert_refused(
            dir.path(),
            &library,
            "--heap-san",
            &["--heap-san", "shared library", "executable that loads it"],
        );
    }
}

/// A program with no C library in it: nothing allocates, and nothing is called malloc.
#[cfg(target_arch = "x86_64")]
const NO_ALLOCATOR: &str = r#"
static long system_call(long number, long a, long b, long c)
{
    long result;
    __asm__ volatile("syscall"
                     : "=a"(result)
                     : "a"(number), "D"(a), "S"(b), "d"(c)
                     : "rcx", "r11", "memory");
    return result;
}
void _start(void)
{
    system_call(1, 1, (long)"ok\n", 3);
    system_call(60, 0, 0, 0);
    for (;;) {
    }
}
"#;

/// `--heap-san` on a static program puts wrappers around the program's own malloc and
/// free (the wrappers are x86-64 code). When the two were not found, in a stripped program
/// whose C library leaves no trace of them or in a program that has no C library, a
/// warning said so and the program was written without a sanitiser, with exit status 0.
#[cfg(target_arch = "x86_64")]
#[test]
fn heap_san_on_a_static_program_without_an_allocator_is_refused() {
    let dir = test_dir();
    let program = compile_bin_flags(
        dir.path(),
        "bare",
        NO_ALLOCATOR,
        &[
            "-static",
            "-nostdlib",
            "-ffreestanding",
            "-fno-stack-protector",
        ],
    );
    assert_eq!(run_stdout(&program), "ok\n", "the program itself");
    assert_refused(
        dir.path(),
        &program,
        "--heap-san",
        &["--heap-san", "malloc and free were not found"],
    );
}

const PROGRAM: &str = r#"
#include <stdio.h>
#include <stdlib.h>
int main(void)
{
    char *p = malloc(16);
    if (!p)
        return 3;
    p[0] = 'o';
    printf("%ck\n", p[0]);
    free(p);
    return 0;
}
"#;

/// The sidecar sanitiser is a preload library: the dynamic loader puts it in front of the C
/// library. For a statically linked program a warning said that this cannot work, and the
/// program was written without a sanitiser, with exit status 0.
#[test]
fn sidecar_san_on_a_static_program_is_refused() {
    let dir = test_dir();
    let program = compile_bin_flags(dir.path(), "static", PROGRAM, &["-static"]);
    assert_eq!(run_stdout(&program), "ok\n", "the program itself");
    assert_refused(
        dir.path(),
        &program,
        "--sidecar-san",
        &["--sidecar-san", "dynamically linked program"],
    );
}

/// A shared library was taken for a static program (it has no interpreter either), and the
/// warning said that the sidecar sanitiser "requires a dynamically linked binary".
#[test]
fn sidecar_san_on_a_shared_library_is_refused() {
    let dir = test_dir();
    let library = compile_bin_flags(dir.path(), "library", LIBRARY, &["-shared", "-fPIC"]);
    assert_refused(
        dir.path(),
        &library,
        "--sidecar-san",
        &[
            "--sidecar-san",
            "shared library",
            "executable that loads it",
        ],
    );
}
