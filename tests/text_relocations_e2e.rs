//! Code that the loader relocates (text relocations).
//!
//! Code that is not position-independent has addresses in its instructions:
//! `movabs $table, %rdx`. A shared library or a position-independent program made of such
//! code (old libraries, hand-written assembly, some compilers other than GCC and Clang)
//! carries the mark `DT_TEXTREL`, and the loader puts the real address into each of those
//! instructions when it loads the file.
//!
//! The rewrite moved such an instruction into a trampoline like any other. Its copy kept
//! the address the file was linked for, and the loader wrote the real one over the patch
//! that stood in its place: a program that printed `41 333` crashed in its rewritten
//! library, and the rewrite had said nothing.

mod common;

#[allow(unused_imports)]
use common::*;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const LIBRARY: &str = r#"
long table[4] = {11, 22, 33, 44};
static long counter = 7;
long pick(long i) { return table[i & 3] + counter; }
long *where(void) { return &counter; }
long sum(long n) { long s = 0; for (long i = 0; i < n; i++) s += pick(i); return s; }
"#;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PROGRAM: &str = r#"
#include <stdio.h>
long pick(long), sum(long), *where(void);
int main(void) { *where() += 1; printf("%ld %ld\n", pick(2), sum(10)); return 0; }
"#;

/// The flags that make GCC put absolute addresses into the code and the linker accept
/// them in a file that is loaded anywhere.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const ADDRESSES_IN_THE_CODE: [&str; 4] = ["-O1", "-fno-pic", "-mcmodel=large", "-Wl,-z,notext"];

/// The number of relocations that `readelf` shows in the executable part of `file`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn relocations_in_the_code(file: &std::path::Path) -> usize {
    use goblin::elf::program_header::{PF_X, PT_LOAD};
    let image = std::fs::read(file).unwrap();
    let elf = goblin::elf::Elf::parse(&image).unwrap();
    let executable = |at: u64| {
        elf.program_headers.iter().any(|ph| {
            ph.p_type == PT_LOAD
                && ph.p_flags & PF_X != 0
                && (ph.p_vaddr..ph.p_vaddr + ph.p_memsz).contains(&at)
        })
    };
    elf.dynrelas
        .iter()
        .filter(|reloc| executable(reloc.r_offset))
        .count()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_library_whose_code_the_loader_relocates_still_works() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let flags = [&ADDRESSES_IN_THE_CODE[..], &["-shared"]].concat();
    let library = compile_bin_flags(dir.path(), "libtable.so", LIBRARY, &flags);
    assert!(
        relocations_in_the_code(&library) > 0,
        "the library was meant to have relocations in its code"
    );
    // The program, linked with the library that is in `lib_dir`.
    let source = dir.path().join("program.c");
    std::fs::write(&source, PROGRAM).unwrap();
    let link = |lib_dir: &std::path::Path, name: &str| {
        let program = dir.path().join(name);
        let status = std::process::Command::new("gcc")
            .arg("-o")
            .arg(&program)
            .arg(&source)
            .arg(format!("-L{}", lib_dir.display()))
            .arg("-ltable")
            .arg(format!("-Wl,-rpath,{}", lib_dir.display()))
            .status()
            .expect("gcc");
        assert!(status.success(), "linking {name}");
        program
    };
    let original = link(dir.path(), "with_original");
    let want = run_capture(&original, &[]);
    assert_eq!(
        String::from_utf8_lossy(&want.stdout),
        "41 333\n",
        "{}",
        want.describe()
    );

    let rewritten_dir = dir.path().join("rewritten");
    std::fs::create_dir(&rewritten_dir).unwrap();
    let rewritten = rewritten_dir.join("libtable.so");
    let result = rewrite_coverage(&library, &rewritten);
    assert!(
        result.blocks_instrumented > 0,
        "the code without addresses is instrumented"
    );
    assert_same_behaviour(&original, &link(&rewritten_dir, "with_rewritten"), &[]);

    // A hook is a patch too. `where` is one instruction that holds an address.
    let hook = |target: &str| {
        let text = format!("[[hook]]\ntarget = \"{target}\"\nmode = \"pre\"\nshellcode = [0xC3]\n");
        let mut config = coverage_config(&library, &dir.path().join("hooked.so"));
        config.hooks = Some(write_hooks(dir.path(), target, &text));
        truant::rewrite(&config)
    };
    let refused = hook("where").expect_err("a hook over a relocated instruction");
    let message = format!("{refused:#}");
    assert!(message.contains("text relocation"), "{message}");
    hook("sum").unwrap_or_else(|e| panic!("a hook on a function without addresses: {e:#}"));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_program_whose_code_the_loader_relocates_still_works() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let source = format!("{LIBRARY}\n{PROGRAM}");
    let flags = [&ADDRESSES_IN_THE_CODE[..], &["-pie"]].concat();
    let original = compile_bin_flags(dir.path(), "program", &source, &flags);
    assert!(
        relocations_in_the_code(&original) > 0,
        "the program was meant to have relocations in its code"
    );
    let rewritten = dir.path().join("rewritten");
    rewrite_coverage(&original, &rewritten);
    assert_same_behaviour(&original, &rewritten, &[]);
}
