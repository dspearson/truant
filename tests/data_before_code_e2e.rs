//! Data in front of code that nothing in the file leads to.
//!
//! JavaScriptCore keeps the number of every operation of its interpreter in the four
//! bytes in front of the routine for it, and finds the number there again when it has
//! the address of a routine. A routine ends with a jump through a table to the routine
//! of the next operation, and the program fills that table when it starts, from the
//! distances of the routines to one place in the code. Nothing in the file points at a
//! routine.
//!
//! A file that names its functions has such places between them, where nothing is
//! patched. A file that names none (no unwind tables, no symbols) had every byte of its
//! text taken for code. The four bytes of a number decode as instructions that run on
//! into the routine, what follows is decoded out of step, and a patch there cuts a real
//! instruction in two: a program with JavaScriptCore in it (`bun`) ended with a
//! segmentation fault at its first line of JavaScript.
//!
//! In such a file only what the known entries lead to is taken for code now. The program
//! here is built the same way, small enough to read.
//!
//! A second program has what such a file is made of otherwise: a function that nothing
//! calls and whose address the code hands on (as the start-up code hands `main` to the C
//! library), and tables in the text whose addresses the code takes as well. An address
//! leads on only where what it leads to passes for code.
//!
//! In a third program the code that takes those addresses is in a section of its own,
//! beside `.text`. What such code branches to and calls is entered for certain. What it
//! takes the address of is a function or a table like everything else whose address is
//! taken, and it was all taken for code that runs: a table in the text that only code in
//! another section reads had a patch written over it.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;

/// Counts down from ten in steps of three, with five operations, and then says which
/// number stands in front of the routine of each. The numbers are chosen for what they
/// decode as: `0x5d` (the one that was seen in `bun`) is three short instructions, of
/// which the last takes in the first bytes of the routine; the others are the first byte
/// of an instruction of five bytes, which takes in the number and one byte of the routine.
const PROGRAM: &str = r#"
/* No C library and no unwind tables: the program starts at _start and makes its system
 * calls itself. */
long interpret(const unsigned char *program);
extern const int distances[];            /* of the routines, from `interpret` */
extern const unsigned char numbers[];    /* of the operations, in the same order */
void *routines[256];                     /* the table: by the number of the operation */

__asm__(
    ".text\n"
    ".globl _start\n"
    "_start:\n"
    "    xorl %ebp, %ebp\n"
    "    andq $-16, %rsp\n"
    "    call run\n"
    "    movl %eax, %edi\n"
    "    movl $231, %eax\n"              /* exit_group */
    "    syscall\n"
    "    hlt\n"

    /* On to the routine of the operation at (%r12). */
    ".macro NEXT\n"
    "    movzbl (%r12), %eax\n"
    "    leaq routines(%rip), %rsi\n"
    "    jmp *(%rsi,%rax,8)\n"
    ".endm\n"

    ".globl interpret\n"
    "interpret:\n"
    "    pushq %r12\n"
    "    pushq %r13\n"
    "    pushq %rbx\n"
    "    movq %rdi, %r12\n"              /* the operation that is next */
    "    xorl %r13d, %r13d\n"            /* the number the program works on */
    "    NEXT\n"

    "numbered:\n"
    "    .long 0x5d\n"
    "load:\n"                            /* the number is the operand */
    "    movzbl 1(%r12), %r13d\n"
    "    addq $2, %r12\n"
    "    NEXT\n"

    "    .long 0xb8\n"
    "print:\n"
    "    movq %r13, %rdi\n"
    "    call put_number\n"
    "    addq $1, %r12\n"
    "    NEXT\n"

    "    .long 0x05\n"
    "subtract:\n"                        /* the operand from the number */
    "    movzbl 1(%r12), %eax\n"
    "    subq %rax, %r13\n"
    "    addq $2, %r12\n"
    "    NEXT\n"

    "    .long 0x3d\n"
    "again:\n"                           /* back by the operand while the number is above zero */
    "    testq %r13, %r13\n"
    "    jle 1f\n"
    "    movzbl 1(%r12), %eax\n"
    "    subq %rax, %r12\n"
    "    NEXT\n"
    "1:  addq $2, %r12\n"
    "    NEXT\n"

    "    .long 0x68\n"
    "halt:\n"
    "    movq %r13, %rax\n"
    "    popq %rbx\n"
    "    popq %r13\n"
    "    popq %r12\n"
    "    ret\n"
    "numbered_end:\n"

    ".section .rodata\n"
    ".balign 4\n"
    "distances:\n"
    "    .long load - interpret, print - interpret, subtract - interpret\n"
    "    .long again - interpret, halt - interpret\n"
    "numbers:\n"
    "    .byte 0x5d, 0xb8, 0x05, 0x3d, 0x68\n"
    ".text\n"
);

static void put(const char *text, long length)
{
    long done;
    __asm__ volatile("syscall" : "=a"(done) : "a"(1L), "D"(1L), "S"(text), "d"(length)
                     : "rcx", "r11", "memory");
}

static void put_text(const char *text)
{
    long length = 0;
    while (text[length])
        length++;
    put(text, length);
}

/* `value` to the base `base`, and what follows it. */
static void put_in_base(long value, unsigned long base, const char *behind)
{
    char digits[24];
    int at = sizeof digits;
    unsigned long rest = value < 0 ? -(unsigned long)value : (unsigned long)value;
    do {
        digits[--at] = "0123456789abcdef"[rest % base];
        rest /= base;
    } while (rest);
    if (value < 0)
        digits[--at] = '-';
    put(digits + at, sizeof digits - at);
    put_text(behind);
}

void put_number(long value)
{
    put_in_base(value, 10, "\n");
}

static const unsigned char program[] = {
    0x5d, 10,   /* load 10 */
    0xb8,       /* print */
    0x05, 3,    /* subtract 3 */
    0x3d, 3,    /* back to the print while the number is above zero */
    0xb8,       /* print */
    0x68,       /* halt */
};

int run(void)
{
    long result;
    for (int i = 0; i < 5; i++)
        routines[numbers[i]] = (char *)interpret + distances[i];

    result = interpret(program);
    put_text("result ");
    put_number(result);

    /* The number of an operation is found in front of its routine. */
    put_text("operations");
    for (int i = 0; i < 5; i++) {
        int number;
        __builtin_memcpy(&number, (char *)routines[numbers[i]] - 4, sizeof number);
        put_text(" ");
        put_in_base(number, 16, "");
    }
    put_text("\n");
    return result == -2 ? 0 : 1;
}
"#;

const SAYS: &str = "10\n7\n4\n1\n-2\nresult -2\noperations 5d b8 5 3d 68\n";

/// Without a C library, without unwind tables.
const FLAGS: [&str; 7] = [
    "-O1",
    "-static",
    "-nostdlib",
    "-ffreestanding",
    "-fno-stack-protector",
    "-fno-asynchronous-unwind-tables",
    "-fno-unwind-tables",
];

/// The program at a fixed address, and as one that runs wherever it is loaded.
const BUILDS: [(&str, &[&str]); 2] = [("fixed", &[]), ("pie", &["-fPIE", "-static-pie"])];

/// `PROGRAM` with its symbols, and a copy of it without them.
fn build(dir: &Path, name: &str, flags: &[&str]) -> (PathBuf, PathBuf) {
    build_of(PROGRAM, dir, name, flags)
}

/// [`build`] of the program `source`.
fn build_of(source: &str, dir: &Path, name: &str, flags: &[&str]) -> (PathBuf, PathBuf) {
    let flags = [&FLAGS[..], flags].concat();
    let linked = compile_bin_flags(dir, name, source, &flags);
    let stripped = linked.with_extension("stripped");
    let status = Command::new("strip")
        .arg("-o")
        .arg(&stripped)
        .arg(&linked)
        .status()
        .expect("strip");
    assert!(status.success(), "strip {}", linked.display());
    (linked, stripped)
}

/// Where the symbol `name` of `image` is in the file, and how many bytes it names.
fn in_file(image: &[u8], name: &str) -> (usize, usize) {
    let elf = goblin::elf::Elf::parse(image).expect("an ELF file");
    let symbol = elf
        .syms
        .iter()
        .find(|symbol| elf.strtab.get_at(symbol.st_name) == Some(name))
        .unwrap_or_else(|| panic!("no symbol {name}"));
    let va = symbol.st_value;
    let segment = elf
        .program_headers
        .iter()
        .find(|ph| (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&va))
        .expect("the symbol is in a segment");
    let at = (va - segment.p_vaddr + segment.p_offset) as usize;
    (at, symbol.st_size as usize)
}

/// What the rewrite says about `program`, without writing anything.
fn says_of(program: &Path) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg("--dry-run")
        .arg("-o")
        .arg("/dev/null")
        .arg(program)
        .env("NO_COLOR", "1")
        .output()
        .expect("run truant");
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{said}");
    said
}

#[test]
fn routines_that_only_a_table_knows_run_as_before() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    for (name, flags) in BUILDS {
        let dir = test_dir();
        let (linked, original) = build(dir.path(), name, flags);
        let want = run_capture(&original, &[]);
        assert_eq!(
            (String::from_utf8_lossy(&want.stdout).as_ref(), want.code),
            (SAYS, Some(0)),
            "{name}, the original: {}",
            want.describe()
        );

        // The file names none of its functions: the rule for such a file is the one
        // that is at work here.
        let image = std::fs::read(&original).unwrap();
        let elf = goblin::elf::Elf::parse(&image).unwrap();
        let text = elf
            .section_headers
            .iter()
            .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(".text"))
            .expect("a .text section");
        let (start, end) = (text.sh_addr, text.sh_addr + text.sh_size);
        let named = truant::elf_targets::named_function_ranges(&image, start, end);
        assert_eq!(named, [], "{name}: functions that the file names");
        assert_eq!(
            truant::elf_targets::between_functions(named, start, end),
            None,
            "{name}"
        );

        let rewritten = dir.path().join(format!("{name}.cov"));
        let result = rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        // Nothing of the numbers and the routines is patched: they are as they were.
        // (Stripping leaves the code where it is in the file.)
        let with_symbols = std::fs::read(&linked).unwrap();
        let stretch =
            in_file(&with_symbols, "numbered").0..in_file(&with_symbols, "numbered_end").0;
        assert!(stretch.len() > 100, "{name}: {stretch:?}");
        let after = std::fs::read(&rewritten).unwrap();
        assert!(
            after[stretch.clone()] == image[stretch],
            "{name}: the routines were patched"
        );
        // What the entry point leads to is instrumented: the start of the program, the
        // functions it calls, and among them the one that the routines call as well.
        assert!(
            result.blocks_instrumented >= 5,
            "{name}: only {} blocks instrumented",
            result.blocks_instrumented
        );
        let (at, size) = in_file(&with_symbols, "put_number");
        assert!(
            (at..at + size).any(|byte| after[byte] != image[byte]),
            "{name}: `put_number` has no patch"
        );
    }
}

/// The rewrite says that it takes only a part of such a file for code, and how much.
#[test]
fn a_file_that_names_no_functions_is_told_apart() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    let dir = test_dir();
    for (name, flags) in BUILDS {
        let (linked, stripped) = build(dir.path(), name, flags);
        let said = says_of(&stripped);
        assert!(
            said.contains(" 0 stretches between functions left alone"),
            "{name}: {said}"
        );
        assert!(
            said.contains("only what its known entries lead to is taken for code"),
            "{name}: {said}"
        );
        // The routines begin where nothing is known to lead, and that is counted.
        let line = said
            .lines()
            .find(|line| line.contains("that nothing is known to enter"))
            .unwrap_or_else(|| panic!("{name}: {said}"));
        assert!(!line.contains(": 0 block(s)"), "{name}: {line}");

        // With its symbols the same program names functions: the ones written in C,
        // which are most of its text. The routines lie between them and are left alone
        // for that reason.
        let said = says_of(&linked);
        assert!(!said.contains("known entries"), "{name}: {said}");
        assert!(
            !said.contains(" 0 stretches between functions left alone"),
            "{name}: {said}"
        );
        let rewritten = dir.path().join(format!("{name}.symbols.cov"));
        rewrite_coverage(&linked, &rewritten);
        assert_same_behaviour(&linked, &rewritten, &[]);
    }
}

/// A function that nothing calls, and three tables in the text. The code takes the
/// address of each: of the function to hand it on, of the first table to read through
/// it, of the two others to hand them on as well.
const TAKEN: &str = r#"
long call_it(long (*what)(long), long with);
long twice(long number);
long nth(long which);
extern const char words[];
extern const int small[];

__asm__(
    ".text\n"
    ".globl _start\n"
    "_start:\n"
    "    xorl %ebp, %ebp\n"
    "    andq $-16, %rsp\n"
    "    call run\n"
    "    movl %eax, %edi\n"
    "    movl $231, %eax\n"              /* exit_group */
    "    syscall\n"
    "    hlt\n"

    ".globl call_it\n"
    "call_it:\n"
    "    movq %rdi, %rax\n"
    "    movq %rsi, %rdi\n"
    "    jmp *%rax\n"

    /* Nothing in the file calls this or jumps to it. */
    ".balign 16\n"
    ".globl twice\n"
    ".type twice, @function\n"
    "twice:\n"
    "    leaq 0x100(%rdi,%rdi), %rax\n"
    "    subq $0x100, %rax\n"
    "    ret\n"
    ".size twice, .-twice\n"

    ".balign 16\n"
    ".globl nth\n"
    "nth:\n"                             /* a byte of the table behind it */
    "    leaq like_code(%rip), %rdx\n"
    "    movzbl (%rdx,%rdi), %eax\n"
    "    ret\n"
    "like_code:\n"                       /* what `twice` begins with, and a return */
    "    .byte 0x48, 0x8d, 0x84, 0x3f, 0x00, 0x01, 0x00, 0x00, 0xc3\n"
    ".globl words\n"
    "words:\n"
    "    .ascii \"look, no code\\n\"\n"
    ".balign 4\n"
    ".globl small\n"
    "small:\n"
    "    .long 1, 2, 3, 5\n"
    "tables_end:\n"
);

static void put(const char *text, long length)
{
    long done;
    __asm__ volatile("syscall" : "=a"(done) : "a"(1L), "D"(1L), "S"(text), "d"(length)
                     : "rcx", "r11", "memory");
}

__attribute__((noinline)) static void put_number(const char *what, long value)
{
    char digits[24];
    int at = sizeof digits;
    long length = 0;
    digits[--at] = '\n';
    do {
        digits[--at] = '0' + value % 10;
        value /= 10;
    } while (value);
    while (what[length])
        length++;
    put(what, length);
    put(digits + at, sizeof digits - at);
}

__attribute__((noinline)) static long sum(const int *numbers, long count)
{
    long all = 0;
    for (long i = 0; i < count; i++)
        all += numbers[i];
    return all;
}

int run(void)
{
    put_number("twice ", call_it(twice, 21));
    for (long i = 0; i < 4; i++)
        put_number("nth ", nth(i));
    put(words, 14);
    put_number("sum ", sum(small, 4));
    return 0;
}
"#;

const TAKEN_SAYS: &str = "twice 42\nnth 72\nnth 141\nnth 132\nnth 63\nlook, no code\nsum 11\n";

/// The numbers of the line that says what became of the addresses that are not certain
/// to be code: how many led on, and how many led to what does not pass for code.
fn led_on_and_not(said: &str) -> (usize, usize) {
    let line = said
        .lines()
        .find(|line| line.contains("Of the addresses that the code takes"))
        .unwrap_or_else(|| panic!("{said}"));
    let behind = |words: &str| {
        let rest = &line[line.find(words).unwrap_or_else(|| panic!("{line}")) + words.len()..];
        let number: String = rest.chars().take_while(char::is_ascii_digit).collect();
        number.parse().unwrap_or_else(|_| panic!("{line}"))
    };
    (behind("the data holds, "), behind(" lead on and "))
}

/// A function that only its address is known of is instrumented, and a table that only
/// its address is known of stays what it is.
#[test]
fn an_address_that_the_code_takes_leads_on_where_code_lies() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    for (name, flags) in BUILDS {
        let dir = test_dir();
        let (linked, original) = build_of(TAKEN, dir.path(), name, flags);
        let want = run_capture(&original, &[]);
        assert_eq!(
            (String::from_utf8_lossy(&want.stdout).as_ref(), want.code),
            (TAKEN_SAYS, Some(0)),
            "{name}, the original: {}",
            want.describe()
        );

        let rewritten = dir.path().join(format!("{name}.cov"));
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        let image = std::fs::read(&original).unwrap();
        let after = std::fs::read(&rewritten).unwrap();
        let with_symbols = std::fs::read(&linked).unwrap();
        // The function that nothing calls is instrumented.
        let (at, size) = in_file(&with_symbols, "twice");
        assert!(size > 8, "{name}: {size}");
        assert!(
            (at..at + size).any(|byte| after[byte] != image[byte]),
            "{name}: `twice` has no patch"
        );
        // The tables are as they were, the one that would pass for code as well.
        let tables = in_file(&with_symbols, "like_code").0..in_file(&with_symbols, "tables_end").0;
        assert!(tables.len() >= 9 + 14 + 16, "{name}: {tables:?}");
        assert!(
            after[tables.clone()] == image[tables],
            "{name}: a table was patched"
        );

        // The address of the function led on, and that of the text did not. (The one
        // that memory is read through is not asked, and whether the numbers are asked is
        // up to the compiler: it may read them where they are.)
        let (led_on, not) = led_on_and_not(&says_of(&original));
        assert!(
            led_on >= 1 && (1..=2).contains(&not),
            "{name}: {led_on} led on, {not} not"
        );
    }
}

/// A function that nothing in the text names, and two tables in the text. The code that
/// takes their addresses is in a section of its own: of the function to jump there, of
/// the first table to read through it, of the second to hand it on.
const ELSEWHERE: &str = r#"
long doubled(long number);
long nth(long which);
const char *the_words(void);

__asm__(
    ".text\n"
    ".globl _start\n"
    "_start:\n"
    "    xorl %ebp, %ebp\n"
    "    andq $-16, %rsp\n"
    "    call run\n"
    "    movl %eax, %edi\n"
    "    movl $231, %eax\n"              /* exit_group */
    "    syscall\n"
    "    hlt\n"

    /* Nothing in the text calls this, jumps to it or takes its address. */
    ".balign 16\n"
    ".globl twice\n"
    ".type twice, @function\n"
    "twice:\n"
    "    leaq 0x100(%rdi,%rdi), %rax\n"
    "    subq $0x100, %rax\n"
    "    ret\n"
    ".size twice, .-twice\n"

    ".balign 16\n"
    "like_code:\n"                       /* what `twice` begins with, and a return */
    "    .byte 0x48, 0x8d, 0x84, 0x3f, 0x00, 0x01, 0x00, 0x00, 0xc3\n"
    "words:\n"
    "    .ascii \"look, no code\\n\"\n"
    "tables_end:\n"

    ".section elsewhere,\"ax\",@progbits\n"
    ".globl doubled\n"
    "doubled:\n"                         /* `twice`, by way of its address */
    "    leaq twice(%rip), %rax\n"
    "    jmp *%rax\n"
    ".globl nth\n"
    "nth:\n"                             /* a byte of the first table */
    "    leaq like_code(%rip), %rdx\n"
    "    movzbl (%rdx,%rdi), %eax\n"
    "    ret\n"
    ".globl the_words\n"
    "the_words:\n"                       /* the second table, handed on */
    "    leaq words(%rip), %rax\n"
    "    ret\n"
    ".text\n"
);

static void put(const char *text, long length)
{
    long done;
    __asm__ volatile("syscall" : "=a"(done) : "a"(1L), "D"(1L), "S"(text), "d"(length)
                     : "rcx", "r11", "memory");
}

__attribute__((noinline)) static void put_number(const char *what, long value)
{
    char digits[24];
    int at = sizeof digits;
    long length = 0;
    digits[--at] = '\n';
    do {
        digits[--at] = '0' + value % 10;
        value /= 10;
    } while (value);
    while (what[length])
        length++;
    put(what, length);
    put(digits + at, sizeof digits - at);
}

int run(void)
{
    put_number("twice ", doubled(21));
    for (long i = 0; i < 4; i++)
        put_number("nth ", nth(i));
    put(the_words(), 14);
    return 0;
}
"#;

const ELSEWHERE_SAYS: &str = "twice 42\nnth 72\nnth 141\nnth 132\nnth 63\nlook, no code\n";

/// What code in another section takes the address of is asked like what the text's own
/// code takes the address of: the function is instrumented, and the tables stay what
/// they are.
#[test]
fn an_address_that_code_in_another_section_takes_is_asked_as_well() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    for (name, flags) in BUILDS {
        let dir = test_dir();
        let (linked, original) = build_of(ELSEWHERE, dir.path(), name, flags);
        let want = run_capture(&original, &[]);
        assert_eq!(
            (String::from_utf8_lossy(&want.stdout).as_ref(), want.code),
            (ELSEWHERE_SAYS, Some(0)),
            "{name}, the original: {}",
            want.describe()
        );
        // The fixture is what it says: the linker kept the section apart, and the file
        // names none of its functions.
        let image = std::fs::read(&original).unwrap();
        let elf = goblin::elf::Elf::parse(&image).unwrap();
        let section = |wanted: &str| {
            elf.section_headers
                .iter()
                .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(wanted))
                .unwrap_or_else(|| panic!("{name}: no section {wanted}"))
        };
        let executable = u64::from(goblin::elf::section_header::SHF_EXECINSTR);
        assert!(section("elsewhere").sh_flags & executable != 0, "{name}");
        let text = section(".text");
        let (start, end) = (text.sh_addr, text.sh_addr + text.sh_size);
        let named = truant::elf_targets::named_function_ranges(&image, start, end);
        assert_eq!(
            truant::elf_targets::between_functions(named, start, end),
            None,
            "{name}"
        );

        let rewritten = dir.path().join(format!("{name}.cov"));
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        let after = std::fs::read(&rewritten).unwrap();
        let with_symbols = std::fs::read(&linked).unwrap();
        // The function that only the other section names is instrumented.
        let (at, size) = in_file(&with_symbols, "twice");
        assert!(size > 8, "{name}: {size}");
        assert!(
            (at..at + size).any(|byte| after[byte] != image[byte]),
            "{name}: `twice` has no patch"
        );
        // The tables are as they were, the one that would pass for code as well.
        let tables = in_file(&with_symbols, "like_code").0..in_file(&with_symbols, "tables_end").0;
        assert_eq!(tables.len(), 9 + 14, "{name}: {tables:?}");
        assert!(
            after[tables.clone()] == image[tables],
            "{name}: a table was patched"
        );

        // The address of the function led on and that of the words did not; the table
        // that memory is read through is not asked.
        assert_eq!(led_on_and_not(&says_of(&original)), (1, 1), "{name}");
    }
}
