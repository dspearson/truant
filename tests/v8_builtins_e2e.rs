//! The builtins that V8 carries in the text of a program, and runs somewhere else.
//!
//! V8 compiles its builtins when it is built, and the program that embeds it carries their
//! machine code in its text. V8 wants the code that it compiles at run time within the
//! reach of a direct call from them, and where it cannot have its code range near them it
//! puts the builtins into the code range instead: on Linux it opens its own file and maps
//! the pages of the builtins once more there, elsewhere it copies them.
//!
//! Code that runs from a second mapping has to work wherever it lies, and code with a patch
//! in it does not: a patch is a jump to the added code, relative to where the jump stands.
//! Node, with the builtins of its library instrumented and nothing free near the library,
//! died of a segmentation fault when it started, and ran with V8 told not to move them.
//! In the build of Node for macOS on Apple silicon a rewrite put 20,503 patches into the
//! builtins. They are found by what the file says about them (see `v8_builtins` in the
//! sources) and left as they are.
//!
//! The program below has a blob laid out as V8 lays out its own, and does with it what V8
//! does: it runs the builtins where they are, from a copy, and from a second mapping of
//! its file.

mod common;

#[allow(unused_imports)]
use common::*;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PROGRAM: &str = r#"
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* A blob as the build of V8 writes one into an assembly file: the code of the builtins
   in the text, each aligned to 64 bytes and with padding behind it; the data in the
   read-only data, which begins with three hashes and a table of where each builtin lies
   and how long it is; and behind the data the two sizes. A builtin runs at any address:
   it gives three times its argument, a constant, and its own number. */
#define BUILTINS 24
extern const unsigned char blob_code[];
extern const unsigned int blob_data[];
extern const unsigned int blob_code_size;

__asm__(
    ".macro builtin n\n"
    "    .type builtin_\\n, @function\n"
    "builtin_\\n:\n"
    "    leal \\n(%rdi,%rdi,2), %eax\n"
    "    addl $1000, %eax\n"
    "    .rept \\n\n"                       /* the builtins are of different lengths */
    "    addl $1, %eax\n"
    "    .endr\n"
    "    ret\n"
    "    .size builtin_\\n, . - builtin_\\n\n"
    "builtin_end_\\n:\n"
    "    .byte 0xcc\n"                      /* one byte of padding at least */
    "    .balign 64, 0xcc\n"
    ".endm\n"
    ".text\n"
    ".balign 4096\n"                        /* V8 maps whole pages */
    ".globl blob_code\n"
    "blob_code:\n"
    ".irp n, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23\n"
    "    builtin \\n\n"
    ".endr\n"
    "blob_code_end:\n"
    ".section .rodata\n"
    ".balign 8\n"
    ".globl blob_data\n"
    "blob_data:\n"
    "    .quad 0x1122334455667788, 0x99aabbccddeeff00, 0x0123456789abcdef\n"
    ".irp n, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23\n"
    "    .long builtin_\\n - blob_code, builtin_end_\\n - builtin_\\n, 0\n"
    ".endr\n"
    "    .fill 40, 1, 0x5a\n"               /* what the builtins need beside their code */
    "blob_data_end:\n"
    ".balign 8\n"
    ".globl blob_code_size\n"
    "blob_code_size:\n"
    "    .long blob_code_end - blob_code\n"
    "    .long blob_data_end - blob_data\n"
    ".text\n");

/* What the builtins give when they are run from `code`: the code of the blob, wherever
   it lies. */
static long run(const unsigned char *code)
{
    long sum = 0;
    for (int i = 0; i < BUILTINS; i++) {
        const unsigned int *entry = blob_data + 6 + 3 * i;
        int (*builtin)(int) = (int (*)(int))(code + entry[0]);
        sum = sum * 31 + builtin(i + 1);
    }
    return sum;
}

int main(void)
{
    size_t size = (blob_code_size + 4095UL) & ~4095UL;
    printf("in the text: %ld\n", run(blob_code));
    fflush(stdout);

    /* Copied, as V8 does where it cannot map. */
    unsigned char *copy = mmap(0, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (copy == MAP_FAILED) { perror("mmap"); return 2; }
    memcpy(copy, blob_code, blob_code_size);
    if (mprotect(copy, size, PROT_READ | PROT_EXEC)) { perror("mprotect"); return 2; }
    printf("copied: %ld\n", run(copy));
    fflush(stdout);

    /* Mapped again, as V8 does on Linux: it looks up the mapping that the code is in,
       opens the file of that mapping and maps the pages of the code at their offset. */
    FILE *maps = fopen("/proc/self/maps", "r");
    if (!maps) { perror("/proc/self/maps"); return 2; }
    unsigned long code = (unsigned long)blob_code, start, end, offset = 0;
    static char line[8192], path[4096];
    int found = 0;
    while (!found && fgets(line, sizeof line, maps))
        found = sscanf(line, "%lx-%lx %*s %lx %*s %*s %4095[^\n]", &start, &end, &offset, path) == 4
                && start <= code && code < end;
    fclose(maps);
    if (!found) { puts("the code is in no mapping of a file"); return 2; }
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return 2; }
    unsigned char *again = mmap(0, size, PROT_READ | PROT_EXEC, MAP_PRIVATE, fd,
                                (off_t)(offset + (code - start)));
    if (again == MAP_FAILED) { perror("mmap of the file"); return 2; }
    printf("mapped again: %ld\n", run(again));
    return 0;
}
"#;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn builtins_that_are_run_from_a_second_mapping_work_after_the_rewrite() {
    if !require_tools(&["gcc", "strip"]) {
        return;
    }
    let dir = test_dir();
    for (name, flags) in [("fixed", &[][..]), ("pie", &["-fPIE", "-pie"][..])] {
        let with_symbols = compile_bin_flags(dir.path(), name, PROGRAM, flags);
        let want = run_capture(&with_symbols, &[]);
        assert_eq!(want.code, Some(0), "{name}: {}", want.describe());
        let said = String::from_utf8_lossy(&want.stdout).into_owned();
        let sums: Vec<&str> = said
            .lines()
            .filter_map(|line| line.split(": ").nth(1))
            .collect();
        assert!(
            sums.len() == 3 && sums.iter().all(|sum| *sum == sums[0]),
            "{name}: the builtins give the same wherever they run: {said}"
        );
        let symbol = |symbol: &str| {
            find_symbol_va(&with_symbols, symbol)
                .unwrap_or_else(|| panic!("{name}: no symbol {symbol}"))
        };
        let (code, code_end, main) = (symbol("blob_code"), symbol("blob_code_end"), symbol("main"));

        // With its symbols, where every builtin is a function like any other, and
        // stripped, where nothing but the blob itself says what it is.
        let stripped = dir.path().join(format!("{name}_stripped"));
        let strip = std::process::Command::new("strip")
            .arg("-o")
            .arg(&stripped)
            .arg(&with_symbols)
            .status()
            .expect("strip");
        assert!(strip.success(), "{name}: strip failed");
        for (kind, original) in [("with symbols", &with_symbols), ("stripped", &stripped)] {
            let rewritten = dir.path().join(format!("{name}_rewritten"));
            let result = rewrite_coverage(original, &rewritten);
            assert!(result.blocks_instrumented > 0, "{name}, {kind}");
            assert_same_behaviour(original, &rewritten, &[]);

            // The builtins are byte for byte what they were, and the rest of the program
            // is instrumented as ever.
            let before = std::fs::read(original).unwrap();
            let after = std::fs::read(&rewritten).unwrap();
            let elf = goblin::elf::Elf::parse(&before).unwrap();
            let in_file = |va: u64| {
                elf.program_headers
                    .iter()
                    .find(|ph| {
                        ph.p_type == goblin::elf::program_header::PT_LOAD
                            && (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&va)
                    })
                    .map(|ph| (va - ph.p_vaddr + ph.p_offset) as usize)
                    .unwrap_or_else(|| panic!("{name}, {kind}: 0x{va:x} is in no segment"))
            };
            let builtins = in_file(code)..in_file(code) + (code_end - code) as usize;
            assert_eq!(
                before[builtins.clone()],
                after[builtins],
                "{name}, {kind}: the builtins changed"
            );
            assert_ne!(
                before[in_file(main)..in_file(main) + 5],
                after[in_file(main)..in_file(main) + 5],
                "{name}, {kind}: main is not instrumented"
            );
        }

        // A hook is a patch as well: one in a builtin is refused, one elsewhere is not.
        let hook = |target: &str| {
            let text =
                format!("[[hook]]\ntarget = \"{target}\"\nmode = \"pre\"\nshellcode = [0xC3]\n");
            let mut config = coverage_config(&with_symbols, &dir.path().join("hooked"));
            config.hooks = Some(write_hooks(dir.path(), name, &text));
            truant::rewrite(&config)
        };
        let refused = hook("builtin_5").expect_err("a hook in a builtin");
        let message = format!("{refused:#}");
        assert!(message.contains("builtins of V8"), "{name}: {message}");
        hook("main").unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert_same_behaviour(&with_symbols, &dir.path().join("hooked"), &[]);
    }
}

/// The same blob in a Windows program, which copies it: Windows has no way to map the
/// pages of a file again, and V8 copies its builtins there.
const PROGRAM_PE: &str = r#"
#include <stdio.h>
#include <string.h>
#include <windows.h>

#define BUILTINS 24
extern const unsigned char blob_code[];
extern const unsigned int blob_data[];
extern const unsigned int blob_code_size;

__asm__(
    ".macro builtin n\n"
    "    .def builtin_\\n; .scl 3; .type 32; .endef\n"
    "builtin_\\n:\n"
    "    leal \\n(%rcx,%rcx,2), %eax\n"
    "    addl $1000, %eax\n"
    "    .rept \\n\n"
    "    addl $1, %eax\n"
    "    .endr\n"
    "    ret\n"
    "builtin_end_\\n:\n"
    "    .byte 0xcc\n"
    "    .balign 64, 0xcc\n"
    ".endm\n"
    ".text\n"
    ".balign 64\n"
    ".globl blob_code\n"
    "blob_code:\n"
    ".irp n, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23\n"
    "    builtin \\n\n"
    ".endr\n"
    "blob_code_end:\n"
    ".section .rdata,\"dr\"\n"
    ".balign 8\n"
    ".globl blob_data\n"
    "blob_data:\n"
    "    .quad 0x1122334455667788, 0x99aabbccddeeff00, 0x0123456789abcdef\n"
    ".irp n, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23\n"
    "    .long builtin_\\n - blob_code, builtin_end_\\n - builtin_\\n, 0\n"
    ".endr\n"
    "    .fill 40, 1, 0x5a\n"
    "blob_data_end:\n"
    ".balign 8\n"
    ".globl blob_code_size\n"
    "blob_code_size:\n"
    "    .long blob_code_end - blob_code\n"
    "    .long blob_data_end - blob_data\n"
    ".text\n");

static unsigned run(const unsigned char *code)
{
    unsigned sum = 0;
    for (int i = 0; i < BUILTINS; i++) {
        const unsigned int *entry = blob_data + 6 + 3 * i;
        int (*builtin)(int) = (int (*)(int))(code + entry[0]);
        sum = sum * 31 + (unsigned)builtin(i + 1);
    }
    return sum;
}

int main(void)
{
    printf("in the text: %u\n", run(blob_code));
    fflush(stdout);
    unsigned char *copy = VirtualAlloc(NULL, blob_code_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    DWORD before;
    if (!copy) { puts("VirtualAlloc failed"); return 2; }
    memcpy(copy, blob_code, blob_code_size);
    if (!VirtualProtect(copy, blob_code_size, PAGE_EXECUTE_READ, &before)) {
        puts("VirtualProtect failed");
        return 2;
    }
    printf("copied: %u\n", run(copy));
    return 0;
}
"#;

#[test]
fn builtins_that_are_copied_work_after_the_rewrite_of_a_pe_program() {
    if !require_wine_pe(false) {
        return;
    }
    let dir = test_dir();
    let input = compile_pe_with(dir.path(), "builtins", PROGRAM_PE, 64, &["-O1"]).expect("MinGW");
    let output = dir.path().join("builtins_cov.exe");
    let result = rewrite_pe(&input, &output);
    assert!(result.blocks_instrumented > 0);
    let want = run_wine_capture(&input, &[]);
    let got = run_wine_capture(&output, &[]);
    let said = String::from_utf8_lossy(&want.stdout).into_owned();
    let sums: Vec<&str> = said
        .lines()
        .filter_map(|line| line.trim().split(": ").nth(1))
        .collect();
    assert!(
        want.code == Some(0) && sums.len() == 2 && sums[0] == sums[1],
        "the original: {}",
        want.describe()
    );
    assert_eq!(
        (want.code, &want.stdout),
        (got.code, &got.stdout),
        "{}\n{}",
        want.describe(),
        got.describe()
    );
}
