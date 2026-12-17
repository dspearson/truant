//! Code in a section besides `.text`.
//!
//! The rewrite works on the section called `.text`. A file can keep code elsewhere: BOLT
//! puts the parts of functions that seldom run into `.text.cold` and `.text.warm`, a link
//! with `-z keep-text-section-prefix` keeps `.text.unlikely` apart, and a program can name a
//! section itself. That code is not instrumented. It jumps back into the middle of the
//! functions it was split from all the same, and a jump table of such a function names
//! both kinds of part side by side.
//!
//! Neither was looked at. The libraries of the Rust compiler are laid out like this, and
//! rewritten they crashed: in `libLLVM` a part in `.text.warm` came back four bytes into a
//! nine-byte patch, in `librustc_driver` a jump table was read up to its first entry for
//! `.text.cold` and a case behind that entry lay in a patch.
//!
//! The fixture has both, written by hand so that they go wrong for certain. It has a part
//! that comes back by way of an address it takes as well: such a place is kept whole like
//! one that is branched to. It is not code for certain, though, and a second program has
//! what else such an address can be: that of a table in the text. In a third the code of
//! the other section reads a constant that lies in the text, which has to stay what it is
//! like one that the text's own code reads.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::process::Command;

use common::*;

const SRC: &str = include_str!("fixtures/split_function.c");

/// The names of the sections of `file` that hold code.
fn code_sections(file: &std::path::Path) -> Vec<String> {
    let bytes = std::fs::read(file).expect("read the program");
    let elf = goblin::elf::Elf::parse(&bytes).expect("an ELF file");
    elf.section_headers
        .iter()
        .filter(|sh| sh.sh_flags & u64::from(goblin::elf::section_header::SHF_EXECINSTR) != 0)
        .filter_map(|sh| elf.shdr_strtab.get_at(sh.sh_name))
        .map(str::to_string)
        .collect()
}

#[test]
fn a_function_with_a_part_in_another_section_runs_as_before() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for pie in ["-no-pie", "-pie"] {
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "split", SRC, &["-O1", pie]);
        // The fixture is what it says: the linker kept the section apart.
        let sections = code_sections(&original);
        assert!(
            sections.iter().any(|name| name == "cold_parts"),
            "{pie}: {sections:?}"
        );

        let rewritten = dir.path().join("split.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(
            result.blocks_instrumented > 0,
            "{pie}: nothing instrumented"
        );
        // Without an argument every part runs but the cold part's fourth call; with a
        // negative number that one runs too.
        assert_same_behaviour(&original, &rewritten, &[]);
        assert_same_behaviour(&original, &rewritten, &["-7"]);
        assert_same_behaviour(&original, &rewritten, &["7"]);
    }
}

/// The code that is left alone is named, with its size: a file that has most of its code
/// outside `.text` reports little coverage, and nothing else says why.
#[test]
fn code_that_is_not_instrumented_is_named() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), "split", SRC, &["-O1"]);
    let out = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&original)
        .arg("-o")
        .arg(dir.path().join("split.cov"))
        .env("NO_COLOR", "1")
        .output()
        .expect("run truant");
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    for words in [
        "cold_parts (",
        "bytes of code are in other sections than .text",
        "not instrumented",
    ] {
        assert!(said.contains(words), "{words:?} is missing:\n{said}");
    }

    // A program with nothing but `.text` gets no such line.
    let plain = compile_bin(dir.path(), "plain", "int main(void) { return 0; }\n");
    let out = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&plain)
        .arg("-o")
        .arg(dir.path().join("plain.cov"))
        .env("NO_COLOR", "1")
        .output()
        .expect("run truant");
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    assert!(!said.contains("other sections"), "{said}");
}

/// A table in the text that only code in another section reads. The table lies between
/// two functions; a byte of data in front of it decodes together with it, and its own two
/// bytes, decoded from where the table begins, are a jump into the first instruction of
/// the function behind it.
#[cfg(target_arch = "x86_64")]
const TABLE_IN_TEXT: &str = r#"
#include <stdio.h>

int table_byte(long which);
long behind(void);

__asm__(
    "    .text\n"
    "    .balign 16\n"
    "    .byte 0xb8\n"                  /* with what follows: mov $0x90900eeb, %eax */
    "table_in_text:\n"
    "    .byte 0xeb, 0x0e\n"            /* from here: jmp behind+1 */
    "    .fill 13, 1, 0x90\n"
    "    .globl behind\n"
    "    .type behind, @function\n"
    "behind:\n"
    "    movabs $0x1122334455667788, %rax\n"
    "    ret\n"
    "    .size behind, .-behind\n"
    "\n"
    "    .section cold_parts,\"ax\",@progbits\n"
    "    .globl table_byte\n"
    "    .type table_byte, @function\n"
    "table_byte:\n"
    "    lea  table_in_text(%rip), %rdx\n"
    "    movzbl (%rdx,%rdi), %eax\n"
    "    ret\n"
    "    .size table_byte, .-table_byte\n"
    "    .text\n");

int main(void) {
    printf("%x %x %lx\n", table_byte(0), table_byte(1), behind());
    return 0;
}
"#;

/// What code in another section takes the address of is no code for certain: the second
/// look at the plan follows the code from what is, and a table is not followed. Followed,
/// this one jumped into the function behind it, and the patch at the start of that
/// function was withdrawn for it.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_table_that_another_section_reads_is_not_followed_as_code() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for pie in ["-no-pie", "-pie"] {
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "table", TABLE_IN_TEXT, &["-O1", pie]);
        let rewritten = dir.path().join("table.cov");
        let out = Command::new(env!("CARGO_BIN_EXE_truant"))
            .arg(&original)
            .arg("-o")
            .arg(&rewritten)
            .env("NO_COLOR", "1")
            .output()
            .expect("run truant");
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{pie}: {said}");
        assert!(said.contains("cold_parts ("), "{pie}: {said}");
        assert!(!said.contains("withdrawn"), "{pie}: {said}");
        assert_same_behaviour(&original, &rewritten, &[]);

        // The function behind the table has its patch, and the table is what it was.
        let before = std::fs::read(&original).unwrap();
        let after = std::fs::read(&rewritten).unwrap();
        let elf = goblin::elf::Elf::parse(&before).unwrap();
        let behind = elf
            .syms
            .iter()
            .find(|symbol| elf.strtab.get_at(symbol.st_name) == Some("behind"))
            .expect("the symbol `behind`");
        let segment = elf
            .program_headers
            .iter()
            .find(|ph| (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&behind.st_value))
            .expect("the function is in a segment");
        let at = (behind.st_value - segment.p_vaddr + segment.p_offset) as usize;
        assert_eq!(before[at..at + 2], [0x48, 0xB8], "{pie}: movabs");
        assert_eq!(after[at], 0xE9, "{pie}: no patch at the start of `behind`");
        assert_eq!(before[at - 16..at], after[at - 16..at], "{pie}: the table");
        assert_eq!(before[at - 16..at - 13], [0xB8, 0xEB, 0x0E], "{pie}");
    }
}

/// A constant in a function of the text, which the function jumps over and which code in
/// another section reads. Decoded, its bytes are a `mov` of five bytes and a return: a
/// block that would get a patch.
#[cfg(target_arch = "x86_64")]
const CONSTANT_IN_TEXT: &str = r#"
#include <stdio.h>

int holder(void);
unsigned read_constant(void);

/* How the other section names the constant: by its distance, or (in a program at a
 * fixed address) by its address. */
#ifdef BY_ADDRESS
#define THE_CONSTANT "constant_in_text"
#else
#define THE_CONSTANT "constant_in_text(%rip)"
#endif

__asm__(
    "    .text\n"
    "    .globl holder\n"
    "    .type holder, @function\n"
    "holder:\n"
    "    jmp  1f\n"
    "constant_in_text:\n"
    "    .byte 0xb8, 0x2a, 0x00, 0x00, 0x00\n"  /* as code: mov $42, %eax */
    "    .byte 0xc3\n"                          /*          ret */
    "1:  mov  $7, %eax\n"
    "    ret\n"
    "    .size holder, .-holder\n"
    "\n"
    "    .section cold_parts,\"ax\",@progbits\n"
    "    .globl read_constant\n"
    "    .type read_constant, @function\n"
    "read_constant:\n"
    "    mov  " THE_CONSTANT ", %eax\n"
    "    ret\n"
    "    .size read_constant, .-read_constant\n"
    "    .text\n");

int main(void) {
    printf("%d %x\n", holder(), read_constant());
    return 0;
}
"#;

/// What code in another section reads out of the text is data, and stays what it is.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_constant_that_another_section_reads_is_not_patched() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let builds: [&[&str]; 3] = [
        &["-pie", "-fPIE"],
        &["-no-pie", "-fno-pie"],
        &["-no-pie", "-fno-pie", "-DBY_ADDRESS"],
    ];
    for flags in builds {
        let dir = test_dir();
        let flags = [&["-O1"], flags].concat();
        let original = compile_bin_flags(dir.path(), "constant", CONSTANT_IN_TEXT, &flags);
        let want = run_capture(&original, &[]);
        assert_eq!(
            (String::from_utf8_lossy(&want.stdout).as_ref(), want.code),
            ("7 2ab8\n", Some(0)),
            "{flags:?}, the original: {}",
            want.describe()
        );

        let rewritten = dir.path().join("constant.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(result.blocks_instrumented > 0, "{flags:?}");
        assert_same_behaviour(&original, &rewritten, &[]);

        // The constant is what it was, and the code behind it has its patch.
        let before = std::fs::read(&original).unwrap();
        let after = std::fs::read(&rewritten).unwrap();
        let elf = goblin::elf::Elf::parse(&before).unwrap();
        let holder = elf
            .syms
            .iter()
            .find(|symbol| elf.strtab.get_at(symbol.st_name) == Some("holder"))
            .expect("the symbol `holder`");
        let segment = elf
            .program_headers
            .iter()
            .find(|ph| (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&holder.st_value))
            .expect("the function is in a segment");
        let at = (holder.st_value - segment.p_vaddr + segment.p_offset) as usize;
        assert_eq!(before[at..at + 3], [0xEB, 0x06, 0xB8], "{flags:?}");
        assert_eq!(before[at + 2..at + 8], after[at + 2..at + 8], "{flags:?}");
        assert_eq!(
            after[at + 8],
            0xE9,
            "{flags:?}: no patch behind the constant"
        );
    }
}

/// A function whose jump through a table is in another code section and whose cases are
/// in the text: the table is one that the rewrite does not find (its entries count from
/// the function, not from the table), and one case lies two bytes into a basic block.
#[cfg(target_arch = "x86_64")]
const DISPATCH_ELSEWHERE: &str = r#"#include <stdio.h>

long spread(long i);

/* spread(i): -1 for a negative i; else through a table that is read in the other section:
 * 10, 99. The dispatch is in `cold_parts`, the cases are in .text. */
__asm__(
    "    .text\n"
    "    .globl spread\n"
    "    .type spread, @function\n"
    "spread:\n"
    "    .cfi_startproc\n"
    "    test %rdi, %rdi\n"
    "    jns  .Lspread_dispatch\n"
    "    mov  $-1, %eax\n"
    "    ret\n"
    "    xor  %edx, %edx\n"         /* a basic block starts here, two bytes long ... */
    ".Lspread_1:\n"
    "    add  $99, %eax\n"          /* ... and the table names this */
    "    ret\n"
    ".Lspread_0:\n"
    "    mov  $10, %eax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size spread, .-spread\n"
    "\n"
    "    .section cold_parts,\"ax\",@progbits\n"
    ".Lspread_dispatch:\n"
    "    lea  spread_table(%rip), %rdx\n"
    "    movslq (%rdx,%rdi,4), %rcx\n"
    "    lea  spread(%rip), %rax\n"   /* the entries count from the function */
    "    add  %rax, %rcx\n"
    "    xor  %eax, %eax\n"
    "    jmp  *%rcx\n"
    "\n"
    "    .section .rodata\n"
    "    .balign 4\n"
    "spread_table:\n"
    "    .long .Lspread_0 - spread\n"
    "    .long .Lspread_1 - spread\n"
    "    .text\n");

int main(void) {
    printf("%ld %ld %ld\n", spread(-1), spread(0), spread(1));
    return 0;
}
"#;

/// A jump of unknown targets in another code section is a jump of the function that the
/// code there is a part of: the part in the text is patched an instruction at a time.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_jump_of_unknown_targets_in_another_section_counts_for_the_part_in_the_text() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for pie in ["-no-pie", "-pie"] {
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "spread", DISPATCH_ELSEWHERE, &["-O1", pie]);
        let want = run_capture(&original, &[]);
        assert_eq!(
            (String::from_utf8_lossy(&want.stdout).as_ref(), want.code),
            ("4294967295 10 99\n", Some(0)),
            "{pie}, the original: {}",
            want.describe()
        );
        let rewritten = dir.path().join("spread.cov");
        let result = rewrite_coverage(&original, &rewritten);
        assert!(result.blocks_instrumented > 0, "{pie}");
        assert_same_behaviour(&original, &rewritten, &[]);
    }
}

#[cfg(target_arch = "x86_64")]
const ELSEWHERE_SRC: &str = include_str!("fixtures/functions_elsewhere.c");

/// A jump from the text to the start of a range in another code section joins the two
/// when nothing says that the range is a function, and only then. What says so: the data
/// points at it, the code of the text or of its own section takes its address or calls
/// it. A jump into the middle of a function there joins the text with that function and
/// with no other of the section. And a name joins a function with its part there.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_function_in_another_section_is_told_from_a_part() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    for pie in ["-no-pie", "-pie"] {
        for names in [true, false] {
            let what = format!("{pie}, names: {names}");
            let dir = test_dir();
            let linked = compile_bin_flags(dir.path(), "elsewhere", ELSEWHERE_SRC, &["-O1", pie]);
            let original = if names {
                linked.clone()
            } else {
                without_names(&linked)
            };
            let want = run_capture(&original, &[]);
            let printed = String::from_utf8_lossy(&want.stdout).into_owned();
            assert!(
                printed.ends_with("11 21 31\n41 51 61\n81 8 1\n40 50 1\n91\n")
                    && want.code == Some(0),
                "{what}, the original: {}",
                want.describe()
            );

            let rewritten = dir.path().join("elsewhere.cov");
            let result = rewrite_coverage(&original, &rewritten);
            assert!(result.blocks_instrumented > 0, "{what}");
            assert_same_behaviour(&original, &rewritten, &[]);

            let before = std::fs::read(&original).unwrap();
            let after = std::fs::read(&rewritten).unwrap();
            let elf = goblin::elf::Elf::parse(&before).unwrap();
            assert_names_its_functions(&original, &what);
            // Whether the function `name` has a patch at its start: over its two first
            // instructions, which are five bytes together.
            let patched_at_its_start = |name: &str| {
                let va = find_symbol_va(&linked, name).unwrap_or_else(|| panic!("no {name}"));
                let segment = elf
                    .program_headers
                    .iter()
                    .find(|ph| (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&va))
                    .expect("the function is in a segment");
                let at = (va - segment.p_vaddr + segment.p_offset) as usize;
                assert_eq!(before[at], 0x31, "{what}: {name} begins with xor");
                assert!(
                    after[at] == 0xE9 || before[at..at + 5] == after[at..at + 5],
                    "{what}: {name}"
                );
                after[at] == 0xE9
            };
            for name in [
                "to_pointed_at",
                "to_taken_in_text",
                "to_taken_elsewhere",
                "to_called_in_text",
                "to_called_elsewhere",
                "to_the_interior",
            ] {
                assert!(
                    patched_at_its_start(name),
                    "{what}: {name} goes to a function"
                );
            }
            assert!(
                !patched_at_its_start("to_nothing_refers"),
                "{what}: nothing says that what it jumps to is a function"
            );
            assert!(
                !patched_at_its_start("to_a_chain"),
                "{what}: joined with the jump of unknown targets through two functions"
            );
            // The part of `named` is told by its name alone.
            assert_eq!(patched_at_its_start("named"), !names, "{what}: named");
        }
    }
}

#[cfg(target_arch = "x86_64")]
const DISPATCH_SRC: &str = include_str!("fixtures/dispatch_in_a_part.c");

/// The part of a function in another code section can be reached through a jump table of
/// the text alone, one that the rewrite reads: an entry of the table for the other
/// section says that the code there is a part of the function of the jump. A jump of
/// unknown targets there is a jump of that function.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_part_in_another_section_that_a_table_leads_to_belongs_to_the_function_of_the_jump() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    for names in [true, false] {
        for pie in ["-no-pie", "-pie"] {
            let what = format!("{pie}, names: {names}");
            let dir = test_dir();
            let flags = ["-O1", pie, "-DELSEWHERE"];
            let linked = compile_bin_flags(dir.path(), "route", DISPATCH_SRC, &flags);
            let sections = code_sections(&linked);
            assert!(
                sections.iter().any(|name| name == "cold_parts"),
                "{what}: {sections:?}"
            );
            let original = if names {
                linked
            } else {
                without_names(&linked)
            };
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
const ENTERED_SRC: &str = include_str!("fixtures/dispatch_entered_from_elsewhere.c");

/// A place that code in another section jumps to is come to with values that are not
/// known: the other section may have put the address of another table into the register
/// that the jump behind that place goes through. Such a jump is not resolved by the
/// table that the instructions of the text name. So it is in a file that names its
/// functions and in one that names too little of its text.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_jump_behind_a_place_that_another_section_enters_is_not_resolved_by_the_text_alone() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    let no_tables: &[&str] = &["-fno-asynchronous-unwind-tables", "-fno-unwind-tables"];
    for (tables, names_its_functions) in [(&[][..], true), (no_tables, false)] {
        for pie in ["-no-pie", "-pie"] {
            let what = format!("{pie}, names its functions: {names_its_functions}");
            let dir = test_dir();
            let flags = [&["-O1", pie], tables].concat();
            let linked = compile_bin_flags(dir.path(), "entered", ENTERED_SRC, &flags);
            // (Without its symbols, the file that has no unwind tables for most of its
            // code names too little of it.)
            let original = if names_its_functions {
                assert_names_its_functions(&linked, &what);
                linked
            } else {
                let stripped = without_names(&linked);
                let image = std::fs::read(&stripped).unwrap();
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
                    "{what}: the file names its functions"
                );
                stripped
            };
            let want = run_capture(&original, &[]);
            assert!(
                String::from_utf8_lossy(&want.stdout).ends_with("10 99 30 99\n")
                    && want.code == Some(0),
                "{what}, the original: {}",
                want.describe()
            );
            let rewritten = dir.path().join("entered.cov");
            let result = rewrite_coverage(&original, &rewritten);
            assert!(result.blocks_instrumented > 0, "{what}");
            assert_same_behaviour(&original, &rewritten, &[]);
        }
    }
}
