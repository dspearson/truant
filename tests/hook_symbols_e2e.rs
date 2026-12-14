//! B6: resolving a hook target given by name.
//!
//! * The README's first example, `target = "malloc"`, failed with "symbol not found": an
//!   imported function has no address of its own, only a PLT stub that the program calls
//!   it through. Imports are now resolved to that stub (classic `.plt`, IBT `.plt.sec`,
//!   `.plt.got`), and a clear error says when there is none (`-fno-plt`).
//! * A GNU ifunc symbol's address is its resolver, which runs while relocations are
//!   processed; hooking it by name silently hooked the wrong code. It is refused with an
//!   explanation.
//! * `static` functions with the same name in several files used to resolve to whichever
//!   came first in the symbol table. The name is now an error that lists every candidate.
//! * A library handler (`handler = ...`) is loaded through LD_PRELOAD, which a statically
//!   linked executable ignores: the handler slot stayed empty and the hook called address
//!   0. It is refused when the hooks are resolved.
//!
//! Run with: cargo test --test hook_symbols_e2e -- --test-threads=1

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;
mod hook_probe;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;
use hook_probe::toml_bytes;

/// Replace handler that makes the function return 42: `mov qword [rdi], 42; ret`
/// (the handler sets the result in the RegContext, `rax` is at offset 0).
const RETURN_42: &[u8] = &[0x48, 0xC7, 0x07, 0x2A, 0x00, 0x00, 0x00, 0xC3];
/// The same for 0 and 7.
const RETURN_0: &[u8] = &[0x48, 0xC7, 0x07, 0x00, 0x00, 0x00, 0x00, 0xC3];
const RETURN_7: &[u8] = &[0x48, 0xC7, 0x07, 0x07, 0x00, 0x00, 0x00, 0xC3];

/// Rewrite with hooks and report the error instead of panicking.
fn try_rewrite(
    input: &Path,
    output: &Path,
    hooks: &Path,
    no_coverage: bool,
) -> Result<truant::RewriteResult, String> {
    let config = truant::RewriteConfig {
        input: input.to_path_buf(),
        output: output.to_path_buf(),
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
        hooks: Some(hooks.to_path_buf()),
        no_coverage,
    };
    truant::rewrite(&config).map_err(|e| format!("{e:#}"))
}

fn gcc(dir: &Path, name: &str, sources: &[(&str, &str)], flags: &[&str]) -> PathBuf {
    let bin = dir.join(name);
    let mut cmd = Command::new("gcc");
    cmd.args(flags).arg("-o").arg(&bin);
    for (file, text) in sources {
        let path = dir.join(file);
        std::fs::write(&path, text).unwrap();
        cmd.arg(path);
    }
    let status = cmd.status().expect("gcc");
    assert!(status.success(), "compile {name} with {flags:?}");
    bin
}

fn output_of(binary: &Path) -> String {
    let out = output_retrying(&mut Command::new(binary));
    assert!(out.status.success(), "{binary:?} exited {:?}", out.status);
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

// ---------------------------------------------------------------------------
// Imports: through the PLT stub
// ---------------------------------------------------------------------------

const IMPORTS: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
int main(void) {
    char *p = malloc(100);
    strcpy(p, "hello");
    printf("%s pid=%ld\n", p, (long)getpid());
    free(p);
    return 0;
}
"#;

/// The README example (`malloc`, a pre hook that does nothing) plus a replace hook that
/// shows the stub really is hooked: `getpid` returns 42.
fn import_hooks() -> String {
    format!(
        "[[hook]]\ntarget = \"malloc\"\nmode = \"pre\"\nshellcode = [0xC3]\n\n\
         [[hook]]\ntarget = \"getpid\"\nmode = \"replace\"\nshellcode = {}\n",
        toml_bytes(RETURN_42)
    )
}

#[test]
fn imports_are_hooked_by_name_through_their_plt_stub() {
    // The PLT comes in several layouts: lazy `.plt` stubs, IBT `.plt.sec` stubs behind
    // `endbr64`, and eager binding.
    let variants: &[(&str, &[&str])] = &[
        ("classic", &["-no-pie"]),
        ("pie", &["-pie", "-fPIE"]),
        ("ibt", &["-no-pie", "-fcf-protection=full", "-Wl,-z,ibtplt"]),
        (
            "ibt_pie",
            &["-pie", "-fPIE", "-fcf-protection=full", "-Wl,-z,ibtplt"],
        ),
        ("now_pie", &["-pie", "-fPIE", "-Wl,-z,now"]),
    ];
    let mut failures = Vec::new();
    for &(name, flags) in variants {
        for no_coverage in [true, false] {
            let td = test_dir();
            let input = gcc(td.path(), name, &[("imports.c", IMPORTS)], flags);
            let unhooked = output_of(&input);
            assert!(unhooked.starts_with("hello pid="), "{unhooked}");
            let output = td.path().join(format!("{name}_hooked"));
            let hooks = write_hooks(td.path(), name, &import_hooks());
            match try_rewrite(&input, &output, &hooks, no_coverage) {
                Err(e) => failures.push(format!("{name} (no_coverage={no_coverage}): {e}")),
                Ok(result) => {
                    if result.hooks_applied != 2 {
                        failures.push(format!("{name}: {} hooks applied", result.hooks_applied));
                    } else if output_of(&output) != "hello pid=42" {
                        failures.push(format!(
                            "{name} (no_coverage={no_coverage}): the hooked program printed {:?}",
                            output_of(&output)
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A pre hook on an import sees the call's arguments: `strlen`-style check on `puts`.
#[test]
fn a_hook_on_an_import_runs_on_every_call_through_the_stub() {
    let td = test_dir();
    let input = gcc(
        td.path(),
        "puts_hooked",
        &[(
            "puts.c",
            r#"
            #include <stdio.h>
            int main(void) { puts("one"); puts("two"); puts("three"); return 0; }
            "#,
        )],
        &["-no-pie"],
    );
    // Replace puts by a handler that does not call it: nothing is printed, however often
    // the program calls it.
    let hooks = write_hooks(
        td.path(),
        "puts_hooked",
        &format!(
            "[[hook]]\ntarget = \"puts\"\nmode = \"replace\"\nshellcode = {}\n",
            toml_bytes(RETURN_0)
        ),
    );
    let output = td.path().join("puts_out");
    try_rewrite(&input, &output, &hooks, true).expect("hook puts by name");
    assert_eq!(output_of(&output), "");
}

#[test]
fn an_import_without_a_plt_stub_is_an_error_that_says_so() {
    let td = test_dir();
    // -fno-plt calls through the GOT: there is no stub to hook.
    let input = gcc(
        td.path(),
        "noplt",
        &[("imports.c", IMPORTS)],
        &["-no-pie", "-fno-plt"],
    );
    let hooks = write_hooks(td.path(), "noplt", &import_hooks());
    let err = try_rewrite(&input, &td.path().join("noplt_out"), &hooks, true)
        .expect_err("no stub to hook");
    assert!(err.contains("malloc"), "{err}");
    assert!(err.contains("PLT"), "the error must mention the PLT: {err}");
    assert!(!td.path().join("noplt_out").exists(), "no output on error");
}

#[test]
fn an_unknown_name_is_still_an_error() {
    let td = test_dir();
    let input = gcc(
        td.path(),
        "unknown",
        &[("imports.c", IMPORTS)],
        &["-no-pie"],
    );
    let hooks = write_hooks(
        td.path(),
        "unknown",
        "[[hook]]\ntarget = \"no_such_function\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
    );
    let err = try_rewrite(&input, &td.path().join("unknown_out"), &hooks, true)
        .expect_err("unknown symbol");
    assert!(err.contains("no_such_function"), "{err}");
}

// ---------------------------------------------------------------------------
// ifunc
// ---------------------------------------------------------------------------

const IFUNC: &str = r#"
#include <stdio.h>
#include <stdlib.h>
static int impl_a(int x) { return x + 1; }
static int impl_b(int x) { return x + 2; }
static int (*resolve_f(void))(int) { return getenv("USE_B") ? impl_b : impl_a; }
int f(int) __attribute__((ifunc("resolve_f")));
__attribute__((noinline)) int plain(int x) { return x * 2; }
int main(void) { printf("f(10)=%d plain(4)=%d\n", f(10), plain(4)); return 0; }
"#;

#[test]
fn an_ifunc_symbol_is_refused_with_an_explanation() {
    let td = test_dir();
    let input = gcc(td.path(), "ifunc", &[("ifunc.c", IFUNC)], &["-no-pie"]);
    assert_eq!(output_of(&input), "f(10)=11 plain(4)=8");
    let hooks = write_hooks(
        td.path(),
        "ifunc",
        "[[hook]]\ntarget = \"f\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
    );
    let err = try_rewrite(&input, &td.path().join("ifunc_out"), &hooks, true)
        .expect_err("ifunc must be refused");
    assert!(err.contains("'f'"), "{err}");
    assert!(err.contains("ifunc"), "{err}");
    assert!(
        err.contains("resolver"),
        "the error must explain why: {err}"
    );
    assert!(!td.path().join("ifunc_out").exists());

    // An ordinary function next to it still resolves.
    let hooks = write_hooks(
        td.path(),
        "plain",
        &format!(
            "[[hook]]\ntarget = \"plain\"\nmode = \"replace\"\nshellcode = {}\n",
            toml_bytes(RETURN_42)
        ),
    );
    let output = td.path().join("plain_out");
    try_rewrite(&input, &output, &hooks, true).expect("hook plain by name");
    assert_eq!(output_of(&output), "f(10)=11 plain(4)=42");
}

// ---------------------------------------------------------------------------
// Duplicate names
// ---------------------------------------------------------------------------

const DUP_A: &str = r#"
__attribute__((noinline)) static int helper(int x) { return x + 1; }
int via_a(int x) { return helper(x); }
"#;
const DUP_B: &str = r#"
__attribute__((noinline)) static int helper(int x) { return x + 2; }
int via_b(int x) { return helper(x); }
"#;
const DUP_MAIN: &str = r#"
#include <stdio.h>
int via_a(int);
int via_b(int);
int main(void) { printf("%d %d\n", via_a(10), via_b(10)); return 0; }
"#;

/// All addresses of local functions called `name`, from `nm`.
fn local_symbols(binary: &Path, name: &str) -> Vec<u64> {
    let out = Command::new("nm").arg(binary).output().expect("nm");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let parts: Vec<_> = line.split_whitespace().collect();
            (parts.len() == 3 && parts[1] == "t" && parts[2] == name)
                .then(|| u64::from_str_radix(parts[0], 16).unwrap())
        })
        .collect()
}

#[test]
fn a_name_with_several_local_definitions_lists_the_candidates() {
    let td = test_dir();
    let input = gcc(
        td.path(),
        "dup",
        &[("a.c", DUP_A), ("b.c", DUP_B), ("main.c", DUP_MAIN)],
        &["-no-pie", "-O0"],
    );
    assert_eq!(output_of(&input), "11 12");
    let addresses = local_symbols(&input, "helper");
    assert_eq!(addresses.len(), 2, "the fixture needs two local helpers");

    let hooks = write_hooks(
        td.path(),
        "dup",
        &format!(
            "[[hook]]\ntarget = \"helper\"\nmode = \"replace\"\nshellcode = {}\n",
            toml_bytes(RETURN_42)
        ),
    );
    let err = try_rewrite(&input, &td.path().join("dup_out"), &hooks, true)
        .expect_err("ambiguous name must be refused");
    assert!(err.contains("'helper'"), "{err}");
    for address in &addresses {
        assert!(
            err.contains(&format!("0x{address:x}")),
            "the error must list the candidate 0x{address:x}: {err}"
        );
    }
    assert!(
        err.contains("address"),
        "the error must point at the way out: {err}"
    );
    assert!(!td.path().join("dup_out").exists());

    // The address of either candidate works, and hooks only that one.
    for (i, &address) in addresses.iter().enumerate() {
        let hooks = write_hooks(
            td.path(),
            &format!("dup{i}"),
            &format!(
                "[[hook]]\ntarget = \"0x{address:x}\"\nmode = \"replace\"\nshellcode = {}\n",
                toml_bytes(RETURN_42)
            ),
        );
        let output = td.path().join(format!("dup_out{i}"));
        try_rewrite(&input, &output, &hooks, true).expect("hook by address");
        let printed = output_of(&output);
        assert!(
            printed == "42 12" || printed == "11 42",
            "exactly one helper is replaced: {printed}"
        );
    }
}

// ---------------------------------------------------------------------------
// Library handlers on static executables
// ---------------------------------------------------------------------------

#[test]
fn a_library_handler_on_a_static_executable_is_refused_up_front() {
    let td = test_dir();
    let input = gcc(
        td.path(),
        "static_target",
        &[(
            "t.c",
            "__attribute__((noinline)) int target(void) { return 42; }\nint main(void) { return target(); }\n",
        )],
        &["-static", "-O0"],
    );
    let handler = compile_so(
        td.path(),
        "static_handler",
        "void my_handler(void *ctx) { *(long *)ctx = 7; }\n",
    );
    let hooks = write_hooks(
        td.path(),
        "static_target",
        &format!(
            "[hooks]\nlibrary = \"{}\"\n\n[[hook]]\ntarget = \"target\"\nmode = \"replace\"\nhandler = \"my_handler\"\n",
            handler.display()
        ),
    );
    let output = td.path().join("static_out");
    let err = try_rewrite(&input, &output, &hooks, true).expect_err("handler on a static ELF");
    assert!(err.contains("statically linked"), "{err}");
    assert!(
        err.contains("shellcode"),
        "the error must name the alternative: {err}"
    );
    assert!(!output.exists(), "no output on error");

    // Shellcode hooks on the same binary are fine.
    let hooks = write_hooks(
        td.path(),
        "static_shellcode",
        &format!(
            "[[hook]]\ntarget = \"target\"\nmode = \"replace\"\nshellcode = {}\n",
            toml_bytes(RETURN_7)
        ),
    );
    try_rewrite(&input, &output, &hooks, true).expect("shellcode on a static ELF");
    let status = output_retrying(&mut Command::new(&output)).status;
    assert_eq!(status.code(), Some(7));
}
