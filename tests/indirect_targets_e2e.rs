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
#[cfg(target_arch = "x86_64")]
const PARTS_SRC: &str = include_str!("fixtures/function_in_parts.c");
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

/// A function that is chosen when the program starts (an IFUNC), local to the file. The
/// loader calls the routine that chooses, which one relocation names: one of the PLT,
/// since the function is called through it. (`stir` is there for its size: stripped, and
/// without unwind tables, the file names less than half of its text, whatever the start
/// files of the C library bring.)
#[cfg(target_arch = "x86_64")]
const LOCAL_IFUNC_SRC: &str = r#"
static int forty_two(void) { return 42; }
static int (*choose(void))(void) { return forty_two; }
static int answer(void) __attribute__((ifunc("choose")));
volatile unsigned v = 1;
#define S v = v * 31u + 7u;
#define S8 S S S S S S S S
__attribute__((noinline)) static unsigned stir(void) { S8 S8 S8 S8 S8 S8 S8 S8 return v; }
int main(void) { return answer() == 42 && stir() != 0 ? 0 : 1; }
"#;

/// The relocations of the PLT were not read. In a stripped file without unwind tables
/// nothing else names the routine that chooses: it was not among the entries of the file,
/// and where only what the known entries lead to is taken for code, it and the function
/// it chooses reported no coverage.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_routine_that_a_relocation_of_the_plt_names_is_an_entry() {
    if !require_tools(&["gcc", "strip", "nm"]) {
        return;
    }
    // Built without and with landing pads (`endbr64`), which a compiler puts in front of
    // every function that may be called through a pointer where the system asks for it.
    for landing_pads in ["-fcf-protection=none", "-fcf-protection=full"] {
        let dir = test_dir();
        let linked = compile_bin_flags(
            dir.path(),
            "ifunc",
            LOCAL_IFUNC_SRC,
            &[
                "-O1",
                "-pie",
                "-fPIE",
                "-fno-asynchronous-unwind-tables",
                "-fno-unwind-tables",
                landing_pads,
            ],
        );
        let choose = address_of(&linked, "choose");
        let chosen = address_of(&linked, "forty_two");
        // The fixture is what it says: the relocation is one of the PLT, and no other names
        // the routine.
        let image = std::fs::read(&linked).unwrap();
        let elf = goblin::elf::Elf::parse(&image).unwrap();
        let names = |relocs: &goblin::elf::RelocSection| {
            relocs
                .iter()
                .any(|reloc| reloc.r_addend == Some(choose as i64))
        };
        if !names(&elf.pltrelocs) {
            eprintln!("SKIP: this linker does not put the relocation among those of the PLT");
            continue;
        }
        assert!(
            !names(&elf.dynrelas),
            "another relocation names the routine"
        );

        let original = dir.path().join("ifunc.stripped");
        let strip = std::process::Command::new("strip")
            .arg("-o")
            .arg(&original)
            .arg(&linked)
            .status()
            .expect("strip");
        assert!(strip.success());
        // And it names few of its functions: where a file names most of them, what lies
        // between them is left alone, whether something is known to enter it or not.
        let image = std::fs::read(&original).unwrap();
        let elf = goblin::elf::Elf::parse(&image).unwrap();
        let text = elf
            .section_headers
            .iter()
            .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(".text"))
            .expect("a .text section");
        let (start, end) = (text.sh_addr, text.sh_addr + text.sh_size);
        let named = truant::elf_targets::named_function_ranges(&image, start, end);
        assert!(
            truant::elf_targets::between_functions(named, start, end).is_none(),
            "the file names half of its text or more"
        );
        let rewritten = dir.path().join("ifunc.cov");
        let result = rewrite_coverage(&original, &rewritten);
        for (what, va) in [
            ("the routine that chooses", choose),
            ("the function it chooses", chosen),
        ] {
            // A landing pad stays where it is: the patch stands behind it.
            let at = (text.sh_offset + (va - text.sh_addr)) as usize;
            let behind = if image[at..at + 4] == [0xf3, 0x0f, 0x1e, 0xfa] {
                va + 4
            } else {
                va
            };
            assert!(
                result.patch_plan.iter().any(|patch| patch.va == behind),
                "{what} has no patch ({landing_pads})"
            );
        }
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

/// A function whose jump has targets that are not known is patched one instruction at a
/// time, and so is every part of it that has a start of its own: the part is known by
/// its name, by a jump from the function to its start, by a jump back into the function,
/// or, where nothing says whose part it is, by nothing referring to it as a function.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_parts_of_a_function_with_an_unknown_jump_are_patched_alike() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    // What joins the parts, the flags for it, and whether the file keeps its names.
    let builds: [(&str, &[&str], bool); 5] = [
        (
            "the name and a jump to the start",
            &["-DJUMPS_TO_THE_START"],
            true,
        ),
        ("the name alone", &["-DADDRESS_TAKEN"], true),
        ("a jump to the start", &["-DJUMPS_TO_THE_START"], false),
        ("a jump back", &["-DJUMPS_BACK"], false),
        ("nothing", &[], false),
    ];
    for (what, flags, names) in builds {
        for pie in ["-no-pie", "-pie"] {
            let dir = test_dir();
            let flags = [&["-O1", pie], flags].concat();
            let linked = compile_bin_flags(dir.path(), "parts", PARTS_SRC, &flags);
            let original = if names {
                linked
            } else {
                let stripped = linked.with_extension("stripped");
                let status = std::process::Command::new("strip")
                    .arg("-o")
                    .arg(&stripped)
                    .arg(&linked)
                    .status()
                    .expect("strip");
                assert!(status.success(), "strip");
                stripped
            };
            // The file names its functions: the rule for one that names few, where what
            // nothing leads to is left alone, is not the one that is asked here.
            let image = std::fs::read(&original).unwrap();
            let elf = goblin::elf::Elf::parse(&image).unwrap();
            let text = elf
                .section_headers
                .iter()
                .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(".text"))
                .expect("a .text section");
            let (start, end) = (text.sh_addr, text.sh_addr + text.sh_size);
            let named = truant::elf_targets::named_function_ranges(&image, start, end);
            assert!(
                truant::elf_targets::between_functions(named, start, end).is_some(),
                "{what} {pie}: the file names too little"
            );

            let rewritten = dir.path().join("parts.cov");
            let result = rewrite_coverage(&original, &rewritten);
            assert!(result.blocks_instrumented > 0, "{what} {pie}");
            assert_same_behaviour(&original, &rewritten, &[]);
        }
    }
}

/// Five functions of two short instructions each, so that a patch at the start of one
/// covers both: one that the file exports, one whose address the code takes, one that the
/// data points at, one that is called, and one that nothing refers to.
#[cfg(target_arch = "x86_64")]
const REFERRED_TO_SRC: &str = r#"
#include <stdio.h>

long exported(void);
long (*get_taken(void))(void);
long call_it(void);
extern long (*const in_data[])(void);

#define FUNCTION(name, number)                  \
    "    .type " name ", @function\n"           \
    name ":\n"                                  \
    "    .cfi_startproc\n"                      \
    "    xor  %eax, %eax\n"                     \
    "    add  $" number ", %eax\n"              \
    "    ret\n"                                 \
    "    .cfi_endproc\n"                        \
    "    .size " name ", .-" name "\n"

__asm__(
    "    .text\n"
    "    .globl exported\n"
    FUNCTION("exported", "1")
    FUNCTION("taken", "2")
    FUNCTION("pointed_at", "3")
    FUNCTION("called", "4")
    FUNCTION("unused", "5")
    "    .globl get_taken\n"
    "    .type get_taken, @function\n"
    "get_taken:\n"
    "    .cfi_startproc\n"
    "    lea  taken(%rip), %rax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size get_taken, .-get_taken\n"
    "    .globl call_it\n"
    "    .type call_it, @function\n"
    "call_it:\n"
    "    .cfi_startproc\n"
    "    call called\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size call_it, .-call_it\n"
    "    .section .data.rel.ro,\"aw\",@progbits\n"
    "    .balign 8\n"
    "    .globl in_data\n"
    "in_data:\n"
    "    .quad pointed_at\n"
    "    .text\n");

/* (Nothing in the file uses `exported`: it is there for other files.) */
int main(void) {
    printf("%ld %ld %ld\n", get_taken()(), in_data[0](), call_it());
    return 0;
}
"#;

/// A range that something refers to as to a function is one, and is patched like one,
/// whatever jumps of unknown targets the file has elsewhere: what the file exports, what
/// the code takes the address of, what the data points at (in a file at a fixed address,
/// through a relocation, and through a packed relocation), and what is called. A range
/// that nothing refers to may be a part of any function, and is patched an instruction
/// at a time.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_range_that_is_referred_to_as_a_function_is_patched_as_one() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let builds: [&[&str]; 3] = [
        &["-no-pie", "-fno-pie"],
        &["-pie", "-fPIE"],
        &["-pie", "-fPIE", "-Wl,-z,pack-relative-relocs"],
    ];
    for flags in builds {
        let dir = test_dir();
        let flags = [&["-O1", "-rdynamic"], flags].concat();
        let original = compile_bin_flags(dir.path(), "referred", REFERRED_TO_SRC, &flags);
        let rewritten = dir.path().join("referred.cov");
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        let before = std::fs::read(&original).unwrap();
        let after = std::fs::read(&rewritten).unwrap();
        let elf = goblin::elf::Elf::parse(&before).unwrap();
        let in_file = |name: &str| {
            let va = address_of(&original, name);
            let segment = elf
                .program_headers
                .iter()
                .find(|ph| (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&va))
                .expect("the function is in a segment");
            (va - segment.p_vaddr + segment.p_offset) as usize
        };
        for name in ["exported", "taken", "pointed_at", "called"] {
            let at = in_file(name);
            assert_eq!(before[at], 0x31, "{flags:?}: {name} begins with xor");
            assert_eq!(
                after[at], 0xE9,
                "{flags:?}: {name} has no patch at its start"
            );
        }
        // (The file has jumps of unknown targets: those of the code that the C library
        // links into every program.)
        let at = in_file("unused");
        assert_eq!(before[at..at + 6], after[at..at + 6], "{flags:?}: unused");
    }
}

#[cfg(target_arch = "x86_64")]
const DISPATCH_SRC: &str = include_str!("fixtures/dispatch_in_a_part.c");

/// The second part of a function can be reached through a jump table alone, one that the
/// rewrite reads. Then the table is what says that the two are parts of one function: a
/// jump of unknown targets in the second part is a jump of the first as well.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_part_that_a_table_leads_to_belongs_to_the_function_of_the_jump() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    for names in [true, false] {
        for pie in ["-no-pie", "-pie"] {
            let what = format!("{pie}, names: {names}");
            let dir = test_dir();
            let linked = compile_bin_flags(dir.path(), "route", DISPATCH_SRC, &["-O1", pie]);
            let original = if names {
                linked
            } else {
                without_names(&linked)
            };
            assert_names_its_functions(&original, &what);
            let want = run_capture(&original, &[]);
            assert!(
                String::from_utf8_lossy(&want.stdout).ends_with("10 20 99\n")
                    && want.code == Some(0),
                "{what}, the original: {}",
                want.describe()
            );

            let rewritten = dir.path().join("route.cov");
            let result = rewrite_coverage(&original, &rewritten);
            assert!(result.blocks_instrumented > 0, "{what}");
            assert_same_behaviour(&original, &rewritten, &[]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
const THREE_PARTS_SRC: &str = include_str!("fixtures/function_in_three_parts.c");

/// Two parts of a function that are reached through its jump table alone and are joined
/// with each other (one jumps to the start of the other, or into its middle) are parts
/// of a function that is not known, both of them: that they are joined says nothing of
/// whose parts they are. They are patched an instruction at a time whenever a jump has
/// unknown targets.
#[cfg(target_arch = "x86_64")]
#[test]
fn parts_that_are_joined_with_each_other_alone_are_parts_of_any_function() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    // How the second part goes on in the third, and what the program prints for it.
    let builds: [(&[&str], &str); 2] = [(&[], "10 47 99\n"), (&["-DINTO_THE_MIDDLE"], "10 5 99\n")];
    for (flags, printed) in builds {
        for names in [true, false] {
            for pie in ["-no-pie", "-pie"] {
                let what = format!("{flags:?} {pie}, names: {names}");
                let dir = test_dir();
                let flags = [&["-O1", pie], flags].concat();
                let linked = compile_bin_flags(dir.path(), "three", THREE_PARTS_SRC, &flags);
                let original = if names {
                    linked
                } else {
                    without_names(&linked)
                };
                assert_names_its_functions(&original, &what);
                let want = run_capture(&original, &[]);
                assert!(
                    String::from_utf8_lossy(&want.stdout).ends_with(printed)
                        && want.code == Some(0),
                    "{what}, the original: {}",
                    want.describe()
                );

                let rewritten = dir.path().join("three.cov");
                let result = rewrite_coverage(&original, &rewritten);
                assert!(result.blocks_instrumented > 0, "{what}");
                assert_same_behaviour(&original, &rewritten, &[]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
const CONSTANT_SRC: &str = include_str!("fixtures/constant_that_reads_as_code.c");

/// What says that a range is a function, or whose part it is, is taken from code alone.
/// A constant that lies behind a function and reads as a call of the start of a part, as
/// a jump into its middle or as a jump to its start says nothing: the part is still one
/// that only the jump table leads to, and is patched an instruction at a time. So it is
/// when the constant lies in a code section of its own, and in a file that names too
/// little of its text, where the code that is certain is what the known entries lead to.
/// A call that is code makes a function of what it calls in each of them.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_constant_that_reads_as_a_call_makes_no_function_of_a_part() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    let no_tables: &[&str] = &["-fno-asynchronous-unwind-tables", "-fno-unwind-tables"];
    // The flags of a build, and whether the file names its functions.
    let builds: [(&[&str], bool); 6] = [
        (&["-DLOOKS_LIKE_A_CALL"], true),
        (&["-DLOOKS_LIKE_A_JUMP"], true),
        (&["-DLOOKS_LIKE_A_JUMP_TO_THE_START"], true),
        (&["-DLOOKS_LIKE_A_CALL", "-DELSEWHERE"], true),
        (&["-DLOOKS_LIKE_A_JUMP", "-DELSEWHERE"], true),
        (&[&["-DLOOKS_LIKE_A_CALL"], no_tables].concat(), false),
    ];
    for (flags, names_its_functions) in builds {
        for pie in ["-no-pie", "-pie"] {
            let what = format!("{flags:?} {pie}");
            let dir = test_dir();
            let flags = [&["-O1", pie], flags].concat();
            let linked = compile_bin_flags(dir.path(), "constant", CONSTANT_SRC, &flags);
            let original = without_names(&linked);
            if names_its_functions {
                assert_names_its_functions(&original, &what);
            } else {
                assert_names_too_little(&original, &what);
            }
            let want = run_capture(&original, &[]);
            assert!(
                String::from_utf8_lossy(&want.stdout).ends_with("10 99 7 7\n")
                    && want.code == Some(0),
                "{what}, the original: {}",
                want.describe()
            );

            let rewritten = dir.path().join("constant.cov");
            let result = rewrite_coverage(&original, &rewritten);
            assert!(result.blocks_instrumented > 0, "{what}");
            assert_same_behaviour(&original, &rewritten, &[]);

            // `quiet` is called by code, and is patched like a function: over its two
            // first instructions. (Not where it lies in the other section, which is
            // not patched.)
            if flags.contains(&"-DELSEWHERE") {
                continue;
            }
            let before = std::fs::read(&original).unwrap();
            let after = std::fs::read(&rewritten).unwrap();
            let elf = goblin::elf::Elf::parse(&before).unwrap();
            let va = address_of(&linked, "quiet");
            let segment = elf
                .program_headers
                .iter()
                .find(|ph| (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&va))
                .expect("the function is in a segment");
            let at = (va - segment.p_vaddr + segment.p_offset) as usize;
            assert_eq!(before[at], 0x31, "{what}: quiet begins with xor");
            assert_eq!(after[at], 0xE9, "{what}: quiet has no patch at its start");
        }
    }
}

#[cfg(target_arch = "x86_64")]
const TAKEN_SRC: &str = include_str!("fixtures/dispatch_entered_by_an_address.c");

/// A place whose address the code takes is come to with values that are not known. What
/// goes on there (a routine that jumps to the address it is handed, a return to an
/// address that was pushed) may come with the address of another table in the register
/// that the jump behind the place goes through. Such a jump is not resolved by the table
/// that the instructions in front of it name. So it is in a file that names its functions
/// and in one that names too little of its text, and where a file at a fixed address
/// takes the address as a number.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_jump_behind_a_place_whose_address_the_code_takes_is_not_resolved_by_what_is_in_front() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    let no_tables: &[&str] = &["-fno-asynchronous-unwind-tables", "-fno-unwind-tables"];
    // How the place is gone on at, and how its address is taken.
    let ways: [(&[&str], &[&str]); 4] = [
        (&[], &["-no-pie", "-pie"]),
        (&["-DBY_RETURN"], &["-no-pie", "-pie"]),
        (&["-DABSOLUTE"], &["-no-pie"]),
        (&["-DABSOLUTE", "-DBY_RETURN"], &["-no-pie"]),
    ];
    for (way, pies) in ways {
        for (tables, names_its_functions) in [(&[][..], true), (no_tables, false)] {
            for pie in pies {
                let what = format!("{way:?} {pie}, names its functions: {names_its_functions}");
                let dir = test_dir();
                let flags = [&["-O1", pie], way, tables].concat();
                let linked = compile_bin_flags(dir.path(), "taken", TAKEN_SRC, &flags);
                // (Without its symbols, the file that has no unwind tables for most of
                // its code names too little of it.)
                let original = if names_its_functions {
                    assert_names_its_functions(&linked, &what);
                    linked
                } else {
                    let stripped = without_names(&linked);
                    assert_names_too_little(&stripped, &what);
                    stripped
                };
                let want = run_capture(&original, &[]);
                assert!(
                    String::from_utf8_lossy(&want.stdout).ends_with("10 99 30 99\n")
                        && want.code == Some(0),
                    "{what}, the original: {}",
                    want.describe()
                );
                let rewritten = dir.path().join("taken.cov");
                let result = rewrite_coverage(&original, &rewritten);
                assert!(result.blocks_instrumented > 0, "{what}");
                assert_same_behaviour(&original, &rewritten, &[]);
            }
        }
    }
}
