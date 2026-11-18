//! A table of trampolines that the program maps again at other addresses.
//!
//! A closure of libffi is called through a trampoline, and libffi has its trampolines in
//! its file: a table of them that is a page long, every one the same few instructions. A
//! trampoline finds what it is to do at a fixed distance from itself, in the page of data
//! behind the page it is in. When the trampolines of a page are used up, libffi maps that
//! page of its file once more at another address, with a new page of data behind it.
//!
//! Such a page has to work wherever it lies. With a patch in it, it does not: a patch is a
//! branch to the added code, relative to where the branch stands, and in the second
//! mapping of the page it goes somewhere else. In the libffi of an AArch64 system 511 of
//! the 512 trampolines began with such a branch after a rewrite, so the first callback
//! through a closure (a comparison function that Python hands to `qsort`, a signal handler
//! of a GObject) would have crashed. On x86-64 the trampolines of libffi escaped it by
//! their first instruction being four bytes long; one that begins with a longer
//! instruction, as the one here does, did not.
//!
//! The program below does what libffi does, with a table of its own.

mod common;

#[allow(unused_imports)]
use common::*;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const PROGRAM: &str = r#"
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* The table is as long as the pages it is made for, and so is its alignment. A
   trampoline is 16 bytes, and so are its parameters in the page behind: a value, which
   the trampoline leaves in a register, and the code it then jumps to. */
#if defined(__x86_64__)
#define TABLE 4096
#else
#define TABLE 16384
#endif
#define TRAMPOLINES (TABLE / 16)

struct parameters { long value; long (*code)(void); };

extern const char trampoline_table[];
long table_target(void);

__asm__(
    ".text\n"
#if defined(__x86_64__)
    ".balign 4096\n"
    ".globl trampoline_table\n"
    ".type trampoline_table, @function\n"
    "trampoline_table:\n"
    ".rept 4096 / 16\n"
    "    movq 4089(%rip), %r11\n"       /* the value: 4096 bytes behind this trampoline */
    "    jmp *4091(%rip)\n"             /* the code: 8 bytes further */
    "    .balign 16\n"
    ".endr\n"
    ".size trampoline_table, . - trampoline_table\n"
    ".balign 4096\n"
    ".globl table_target\n"
    ".type table_target, @function\n"
    "table_target:\n"
    "    movq %r11, %rax\n"
    "    addq $0, %rax\n"
    "    ret\n"
    ".size table_target, . - table_target\n"
#else
    ".balign 16384\n"
    ".globl trampoline_table\n"
    ".type trampoline_table, %function\n"
    "trampoline_table:\n"
    ".rept 16384 / 16\n"
    "    adr x16, . + 16384\n"          /* the parameters of this trampoline */
    "    ldr x17, [x16]\n"              /* the value */
    "    ldr x16, [x16, #8]\n"          /* the code */
    "    br x16\n"
    ".endr\n"
    ".size trampoline_table, . - trampoline_table\n"
    ".balign 16384\n"
    ".globl table_target\n"
    ".type table_target, %function\n"
    "table_target:\n"
    "    hint #34\n"                    /* bti c: the trampolines come here with `br` */
    "    mov x0, x17\n"
    "    ret\n"
    ".size table_target, . - table_target\n"
#endif
);

int main(void)
{
    if (TABLE % sysconf(_SC_PAGESIZE)) {
        puts("the pages of this machine are larger than the table");
        return 77;
    }

    /* Where the table is in the file: as libffi finds its own, from the mapping the
       table is in. */
    FILE *maps = fopen("/proc/self/maps", "r");
    if (!maps) { perror("/proc/self/maps"); return 2; }
    unsigned long table = (unsigned long)trampoline_table, start, end, offset = 0;
    static char line[8192], path[4096];
    int found = 0;
    while (!found && fgets(line, sizeof line, maps))
        found = sscanf(line, "%lx-%lx %*s %lx %*s %*s %4095[^\n]", &start, &end, &offset, path) == 4
                && start <= table && table < end;
    fclose(maps);
    if (!found) { puts("the table is in no mapping of a file"); return 2; }
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return 2; }
    off_t in_file = (off_t)(offset + (table - start));

    long sum = 0;
    for (int copy = 0; copy < 3; copy++) {
        /* The table and, behind it, a page for the parameters of its trampolines. */
        char *where = mmap(0, 2 * TABLE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (where == MAP_FAILED
            || mmap(where, TABLE, PROT_READ | PROT_EXEC, MAP_PRIVATE | MAP_FIXED, fd, in_file) != where
            || mmap(where + TABLE, TABLE, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != where + TABLE) {
            perror("mmap");
            return 2;
        }
        struct parameters *parameters = (struct parameters *)(where + TABLE);
        for (int i = 0; i < TRAMPOLINES; i++) {
            parameters[i].value = copy * 100000L + i;
            parameters[i].code = table_target;
        }
        for (int i = 0; i < TRAMPOLINES; i++) {
            long (*trampoline)(void) = (long (*)(void))(where + i * 16);
            long got = trampoline();
            if (got != copy * 100000L + i) {
                printf("trampoline %d of mapping %d gave %ld\n", i, copy, got);
                return 1;
            }
            sum += got;
        }
    }
    printf("%d trampolines in each of 3 mappings of the table gave their values, sum %ld\n",
           TRAMPOLINES, sum);
    return 0;
}
"#;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_table_of_trampolines_works_wherever_it_is_mapped() {
    if !require_tools(&["gcc", "nm", "strip"]) {
        return;
    }
    let dir = test_dir();
    let trampolines: usize = if cfg!(target_arch = "x86_64") {
        4096
    } else {
        16384
    };
    for (name, flags) in [("fixed", &[][..]), ("pie", &["-fPIE", "-pie"][..])] {
        let with_symbols = compile_bin_flags(dir.path(), name, PROGRAM, flags);
        let want = run_capture(&with_symbols, &[]);
        if want.code == Some(77) {
            eprintln!("SKIP: {}", want.describe());
            return;
        }
        assert_eq!(want.code, Some(0), "{name}: {}", want.describe());
        assert!(
            String::from_utf8_lossy(&want.stdout).contains("in each of 3 mappings"),
            "{name}: {}",
            want.describe()
        );
        let table = find_symbol_va(&with_symbols, "trampoline_table")
            .unwrap_or_else(|| panic!("{name}: no symbol trampoline_table"));

        // With its symbols, where the table is a function like any other, and stripped,
        // where nothing says what it is.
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
            rewrite_coverage(original, &rewritten);
            assert_same_behaviour(original, &rewritten, &[]);

            // The table is byte for byte what it was.
            let before = std::fs::read(original).unwrap();
            let after = std::fs::read(&rewritten).unwrap();
            let elf = goblin::elf::Elf::parse(&before).unwrap();
            let offset = elf
                .program_headers
                .iter()
                .find(|ph| {
                    ph.p_type == goblin::elf::program_header::PT_LOAD
                        && (ph.p_vaddr..ph.p_vaddr + ph.p_filesz).contains(&table)
                })
                .map(|ph| (table - ph.p_vaddr + ph.p_offset) as usize)
                .unwrap_or_else(|| panic!("{name}, {kind}: the table is in no segment"));
            assert_eq!(
                before[offset..offset + trampolines],
                after[offset..offset + trampolines],
                "{name}, {kind}: the table changed"
            );
            // What stands behind the table is instrumented as any other code, where the
            // file says that it is a function.
            if kind == "with symbols" {
                assert_ne!(
                    before[offset + trampolines..offset + trampolines + 4],
                    after[offset + trampolines..offset + trampolines + 4],
                    "{name}: the function behind the table is not instrumented"
                );
            }
        }

        // A hook is a patch as well: one in the table is refused, one at the function
        // that the trampolines go to is not.
        #[cfg(target_arch = "x86_64")]
        {
            let hook = |target: &str| {
                let text = format!(
                    "[[hook]]\ntarget = \"{target}\"\nmode = \"pre\"\nshellcode = [0xC3]\n"
                );
                let mut config = coverage_config(&with_symbols, &dir.path().join("hooked"));
                config.hooks = Some(write_hooks(dir.path(), name, &text));
                truant::rewrite(&config)
            };
            let refused = hook("trampoline_table").expect_err("a hook in the table");
            let message = format!("{refused:#}");
            assert!(
                message.contains("table of trampolines"),
                "{name}: {message}"
            );
            hook("table_target").unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_same_behaviour(&with_symbols, &dir.path().join("hooked"), &[]);
        }
    }
}
