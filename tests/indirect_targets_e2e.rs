//! Indirect branch targets must never be swallowed by a patch.
//!
//! Coverage instrumentation overwrites the first five bytes of a basic block with a
//! `JMP rel32`. If a jump table case label, a computed-goto label or an exception
//! landing pad lies inside those bytes, the program jumps into the middle of the patch.
//! None of these targets is visible to a linear disassembler, so the rewriter has to
//! find them some other way. The fixtures are compiled at several optimisation levels,
//! with and without PIE, and with `endbr64` markers switched off, since those markers
//! happen to protect many case labels on CET-enabled toolchains.
//!
//! A pointer to code in the data of a position-independent file is one of those ways: the
//! file has a relocation for it. Linkers pack the relative ones into a table of their own
//! (`-z pack-relative-relocs`, `DT_RELR`), which was not read: a place that only such a
//! pointer named could lie inside a patch. A file at a fixed address has the pointer as it
//! is, in its data. That was read too, except where the data lay in the same segment as
//! the code: a linker that does not keep the two apart (`-z noseparate-code`, which was
//! what every linker did once) puts the read-only data there.
//!
//! On AArch64 a patch is one instruction, so a label cannot end up inside one. What can go
//! wrong there is different: every case label is a block of its own, a single instruction
//! long, that the jump table enters directly, and with branch protection it starts with a
//! `bti j` landing pad that the patch replaces. The same fixtures run there, built with
//! and without branch protection.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use common::*;

const SWITCH_SRC: &str = include_str!("fixtures/jump_table_switch.c");
const GOTO_SRC: &str = include_str!("fixtures/computed_goto.c");

/// The two settings of the machine's control-flow protection: landing pads at indirect
/// branch targets switched off and on.
#[cfg(target_arch = "x86_64")]
const PROTECTION: [&str; 2] = ["-fcf-protection=none", "-fcf-protection=full"];
#[cfg(target_arch = "aarch64")]
const PROTECTION: [&str; 2] = ["-mbranch-protection=none", "-mbranch-protection=standard"];

/// Compile `src` with each flag combination, rewrite it with coverage, and require the
/// rewritten program to behave exactly like the original.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn check_matrix(name: &str, src: &str) {
    for opt in ["-O0", "-O1", "-O2", "-O3", "-Os"] {
        for pie in ["-no-pie", "-pie"] {
            for cf in PROTECTION {
                let dir = test_dir();
                let original = compile_bin_flags(dir.path(), name, src, &[opt, pie, cf]);
                let rewritten = dir.path().join(format!("{name}.cov"));
                let result = rewrite_coverage(&original, &rewritten);
                assert!(
                    result.blocks_instrumented > 0,
                    "{name} {opt} {pie} {cf}: nothing instrumented"
                );
                assert_same_behaviour(&original, &rewritten, &[]);
            }
        }
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn switch_jump_table_labels_are_not_clobbered() {
    if !require_tools(&["gcc"]) {
        return;
    }
    check_matrix("jump_table_switch", SWITCH_SRC);
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn computed_goto_labels_are_not_clobbered() {
    if !require_tools(&["gcc"]) {
        return;
    }
    check_matrix("computed_goto", GOTO_SRC);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const MODULES_ASM: &str = include_str!("fixtures/instrument_modules.s");

/// `--instrument-modules` selects which blocks are emitted; it must not change which code
/// is considered safe to patch. Filtering to `alpha_fn` used to drop the entry points of
/// the neighbouring function, so alpha's last block swallowed the start of `beta_fn`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn instrument_modules_filter_leaves_neighbouring_functions_intact() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), "modules", MODULES_ASM, &["-x", "assembler"]);

    for (modules, expected_blocks) in [
        (vec!["alpha_fn"], 1usize),
        (vec!["beta_fn"], 1),
        (vec!["alpha_fn", "beta_fn"], 2),
    ] {
        let rewritten = dir.path().join("modules.cov");
        let mut config = coverage_config(&original, &rewritten);
        config.instrument_modules = Some(modules.iter().map(|m| m.to_string()).collect());
        let result = truant::rewrite(&config).expect("rewrite with module filter failed");
        assert_eq!(
            result.blocks_instrumented, expected_blocks,
            "unexpected block count for filter {modules:?}"
        );
        assert_same_behaviour(&original, &rewritten, &[]);
    }

    // A filter that matches nothing is an error, not an empty success.
    let mut config = coverage_config(&original, &dir.path().join("none.cov"));
    config.instrument_modules = Some(vec!["no_such_function".to_string()]);
    let err = truant::rewrite(&config).expect_err("an unmatched filter must fail");
    let chain = format!("{err:#}");
    assert!(chain.contains("matched 0 symbols"), "{chain}");
}

/// Two small functions next to `main`. `printf` and `atoi` are imports.
const MODULES_C: &str = r#"
#include <stdio.h>
#include <stdlib.h>
__attribute__((noinline)) int alpha_fn(int x) { return x > 3 ? x * 3 + 7 : x - 1; }
__attribute__((noinline)) int beta_fn(int x) { return x % 2 ? 42 : x + 5; }
#ifndef LIBRARY
int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : argc;
    int a = alpha_fn(n), b = beta_fn(n);
    printf("%d %d\n", a, b);
    return (a + b) & 0x7f;
}
#endif
"#;

/// A filter names functions of the file by their symbols. A name that only an import
/// carries (`printf`) stands for no code here. On AArch64 it used to: an import has address
/// 0 and no size, which was read as a function at address 0 that is 64 KiB long, and in a
/// position-independent executable, linked at 0, that is the whole program. `main` selected
/// everything there for the same reason (`__libc_start_main` is an import).
#[test]
fn a_filter_names_functions_of_the_file_and_not_its_imports() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for pie in ["-no-pie", "-pie"] {
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "modules_c", MODULES_C, &["-O1", pie]);
        let blocks = |names: &[&str]| -> Result<usize, String> {
            let out = dir.path().join(format!("modules_c.{}", names.join("+")));
            let mut config = coverage_config(&original, &out);
            config.instrument_modules = Some(names.iter().map(|n| n.to_string()).collect());
            let result = truant::rewrite(&config).map_err(|e| format!("{e:#}"))?;
            assert_same_behaviour(&original, &out, &[]);
            assert_same_behaviour(&original, &out, &["7"]);
            Ok(result.blocks_instrumented)
        };
        let all =
            rewrite_coverage(&original, &dir.path().join("modules_c.all")).blocks_instrumented;
        let alpha = blocks(&["alpha_fn"]).expect("alpha_fn");
        let beta = blocks(&["beta_fn"]).expect("beta_fn");
        let main = blocks(&["main"]).expect("main");
        assert!(
            alpha > 0 && beta > 0 && main > 0,
            "{pie}: {alpha} {beta} {main}"
        );
        assert_eq!(
            blocks(&["alpha_fn", "beta_fn"]).expect("both"),
            alpha + beta,
            "{pie}"
        );
        assert!(
            alpha + beta + main < all,
            "{pie}: the three functions are not the whole program: \
             {alpha} + {beta} + {main} of {all} blocks"
        );

        let err = blocks(&["printf"]).expect_err("printf is not in this file");
        assert!(err.contains("matched 0 symbols"), "{pie}: {err}");
        assert_eq!(
            blocks(&["printf", "alpha_fn"]).expect("both"),
            alpha,
            "{pie}"
        );
    }
}

/// A stripped shared library has no `.symtab`; its exported functions are named by `.dynsym`,
/// which the AArch64 filter did not read.
#[test]
fn a_filter_finds_the_exported_functions_of_a_stripped_library() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    let dir = test_dir();
    let library = compile_so(
        dir.path(),
        "modules_so",
        &format!("#define LIBRARY 1\n{MODULES_C}"),
    );
    let stripped = std::process::Command::new("strip")
        .arg(&library)
        .status()
        .expect("strip");
    assert!(stripped.success());

    let all = rewrite_coverage(&library, &dir.path().join("all.so")).blocks_instrumented;
    let mut config = coverage_config(&library, &dir.path().join("alpha.so"));
    config.instrument_modules = Some(vec!["alpha_fn".to_string()]);
    let alpha = truant::rewrite(&config)
        .expect("an exported function is named by .dynsym")
        .blocks_instrumented;
    assert!(alpha > 0 && alpha < all, "{alpha} of {all} blocks");
}

/// Two stretches of code that are reached through a table of pointers and through
/// nothing else. The second begins two bytes into a basic block: a patch at the start of
/// the block lies across it.
#[cfg(target_arch = "x86_64")]
const POINTERS_SRC: &str = r#"
#include <stdio.h>

long handler(long which, long x);

/* Where the table is: in data that is written to when the program is loaded, or in data
 * that is only read. */
#ifdef IN_RODATA
#define TABLE_SECTION "    .section .rodata\n"
#else
#define TABLE_SECTION "    .section .data.rel.ro,\"aw\",@progbits\n"
#endif

__asm__(
    "    .text\n"
    "    .globl handler\n"
    "    .type handler, @function\n"
    "handler:\n"                    /* handler(which, x): the stretch `which`, with x */
    "    lea  handlers(%rip), %rdx\n"
    "    mov  %esi, %eax\n"
    "    call *(%rdx,%rdi,8)\n"
    "    ret\n"
    "    .size handler, .-handler\n"
    "\n"
    "    .type stretches, @function\n"
    "stretches:\n"
    "    xor  %eax, %eax\n"         /* a basic block starts here, two bytes long ... */
    ".Lplus_one:\n"
    "    add  $1, %eax\n"           /* ... and only the table names this, no symbol */
    "    ret\n"
    "    .size stretches, .-stretches\n"
    "\n"
    TABLE_SECTION
    "    .balign 8\n"
    "handlers:\n"
    "    .quad stretches\n"
    "    .quad .Lplus_one\n"
    "    .text\n");

int main(void) {
    printf("%ld %ld\n", handler(0, 41), handler(1, 41));
    return 0;
}
"#;

/// Where `file` has its table of packed relative relocations and how long that is, if it
/// has one (`DT_RELR` and `DT_RELRSZ`).
#[cfg(target_arch = "x86_64")]
fn packed_relocations(file: &std::path::Path) -> Option<(u64, u64)> {
    let image = std::fs::read(file).expect("read the program");
    let elf = goblin::elf::Elf::parse(&image).expect("an ELF file");
    let dynamic = elf.dynamic.as_ref()?;
    let value = |tag: u64| {
        dynamic
            .dyns
            .iter()
            .find(|d| d.d_tag == tag)
            .map(|d| d.d_val)
    };
    Some((value(36)?, value(35)?))
}

/// The address of the symbol `name` of `file`.
#[cfg(target_arch = "x86_64")]
fn address_of(file: &std::path::Path, name: &str) -> u64 {
    find_symbol_va(file, name).unwrap_or_else(|| panic!("no symbol {name}"))
}

/// A pointer to code that the file relocates when it is loaded names a place where code
/// is entered, whichever of its relocation tables has it.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_code_pointer_in_the_packed_relocations_is_not_clobbered() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for packed in [false, true] {
        let dir = test_dir();
        let flags: &[&str] = if packed {
            &["-O1", "-pie", "-fPIE", "-Wl,-z,pack-relative-relocs"]
        } else {
            &["-O1", "-pie", "-fPIE"]
        };
        let original = compile_bin_flags(dir.path(), "pointers", POINTERS_SRC, flags);
        // The fixture is what it says: with the option the pointers are in the packed
        // table, and no other relocation names the second stretch.
        if packed {
            if packed_relocations(&original).is_none() {
                eprintln!("SKIP: this linker does not pack relative relocations");
                continue;
            }
            let image = std::fs::read(&original).unwrap();
            let elf = goblin::elf::Elf::parse(&image).unwrap();
            let plus_one = address_of(&original, "stretches") + 2;
            assert!(
                !elf.dynrelas
                    .iter()
                    .any(|reloc| reloc.r_addend == Some(plus_one as i64)),
                "a relocation with an addend names the stretch"
            );
        } else {
            assert_eq!(packed_relocations(&original), None);
        }
        let want = run_capture(&original, &[]);
        assert_eq!(
            (String::from_utf8_lossy(&want.stdout).as_ref(), want.code),
            ("1 42\n", Some(0)),
            "packed: {packed}, the original: {}",
            want.describe()
        );

        let rewritten = dir.path().join("pointers.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(result.blocks_instrumented > 0, "packed: {packed}");
        assert_same_behaviour(&original, &rewritten, &[]);
    }
}

/// True if `section` of `file` lies in a segment that may be run.
#[cfg(target_arch = "x86_64")]
fn in_a_segment_of_code(file: &std::path::Path, section: &str) -> bool {
    use goblin::elf::program_header::{PF_X, PT_LOAD};
    let image = std::fs::read(file).expect("read the program");
    let elf = goblin::elf::Elf::parse(&image).expect("an ELF file");
    let at = elf
        .section_headers
        .iter()
        .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(section))
        .unwrap_or_else(|| panic!("no section {section}"))
        .sh_addr;
    elf.program_headers.iter().any(|ph| {
        ph.p_type == PT_LOAD
            && ph.p_flags & PF_X != 0
            && (ph.p_vaddr..ph.p_vaddr + ph.p_memsz).contains(&at)
    })
}

/// A file at a fixed address has its pointers to code as they are, in its data, and the
/// data that is only read can lie in the segment of the code. A pointer there names a
/// place where code is entered like one anywhere else.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_code_pointer_in_the_segment_of_the_code_is_not_clobbered() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // The table in data that is written to, and in data that is only read: that apart
    // from the code, and together with it.
    let builds: [(&str, &[&str], Option<bool>); 3] = [
        ("written to", &[], None),
        (
            "read, apart from the code",
            &["-DIN_RODATA", "-Wl,-z,separate-code"],
            Some(false),
        ),
        (
            "read, with the code",
            &["-DIN_RODATA", "-Wl,-z,noseparate-code"],
            Some(true),
        ),
    ];
    for (what, flags, with_the_code) in builds {
        let dir = test_dir();
        let flags = [&["-O1", "-no-pie", "-fno-pie"], flags].concat();
        let original = compile_bin_flags(dir.path(), "pointers", POINTERS_SRC, &flags);
        // The fixture is what it says.
        if let Some(with_the_code) = with_the_code {
            assert_eq!(
                in_a_segment_of_code(&original, ".rodata"),
                with_the_code,
                "{what}"
            );
        }
        let want = run_capture(&original, &[]);
        assert_eq!(
            (String::from_utf8_lossy(&want.stdout).as_ref(), want.code),
            ("1 42\n", Some(0)),
            "{what}, the original: {}",
            want.describe()
        );

        let rewritten = dir.path().join("pointers.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(result.blocks_instrumented > 0, "{what}");
        assert_same_behaviour(&original, &rewritten, &[]);
    }
}
