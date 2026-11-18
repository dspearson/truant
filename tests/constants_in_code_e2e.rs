//! Constants that lie in the code and are read from there.
//!
//! A compiler keeps its constants out of the code. The code generator of V8 does not: a
//! 64-bit constant that an earlier instruction of a function has as its operand is taken
//! from there by the later ones (`movabs $constant, %r12` first, and further down
//! `mov -0xcdf(%rip), %r12`, which reads the last eight bytes of that `movabs`). The
//! builtins it generates are in every program that has V8 in it: Node, Chromium, Electron.
//! Hand-written code keeps a table beside the routine that uses it.
//!
//! A patch over such bytes changes what is read: the instruction that was there runs in a
//! trampoline and has its constant, but the one that reads the constant out of it gets the
//! bytes of a jump. A Node whose builtins were instrumented (they are when the file names
//! them as functions, which a build with a symbol table does) stopped at start-up, at the
//! `int3` behind a check of such a constant.
//!
//! The functions here do the same two things.

mod common;

#[allow(unused_imports)]
use common::*;

/// `constant_twice(x)` is `x` plus twice a constant: once from the operand of its first
/// instruction, once read out of that instruction. `beside()` returns a constant that
/// lies behind its `ret`. For the three ways arguments and names are spelt: Linux, and
/// 64-bit and 32-bit Windows.
const PROGRAM: &str = r#"
#include <stdio.h>

#if defined(__x86_64__)
typedef unsigned long long word;
#define CONSTANT 0x7800000012345678ULL
#define BESIDE 0x1122334455667788ULL
#else
typedef unsigned int word;
#define CONSTANT 0x12345678U
#define BESIDE 0x11223344U
#endif

word constant_twice(word x);
word beside(void);

__asm__(
    ".text\n"
#if defined(__x86_64__)
    ".globl constant_twice\n"
#if defined(_WIN32)
    ".def constant_twice; .scl 2; .type 32; .endef\n"
#else
    ".type constant_twice, @function\n"
#endif
    "constant_twice:\n"
    "    movabsq $0x7800000012345678, %rax\n"
    "1:\n"
#if defined(_WIN32)
    "    addq %rcx, %rax\n"
#else
    "    addq %rdi, %rax\n"
#endif
    "    movq 1b-8(%rip), %rdx\n"       /* the constant again, out of the instruction above */
    "    addq %rdx, %rax\n"
    "    ret\n"
#if !defined(_WIN32)
    ".size constant_twice, . - constant_twice\n"
#endif
    ".globl beside\n"
#if defined(_WIN32)
    ".def beside; .scl 2; .type 32; .endef\n"
#else
    ".type beside, @function\n"
#endif
    "beside:\n"
    "    movq 3f(%rip), %rax\n"
    "    ret\n"
    "    .balign 8\n"
    "3:  .quad 0x1122334455667788\n"
#if !defined(_WIN32)
    ".size beside, . - beside\n"
#endif
#else
    ".globl _constant_twice\n"
    ".def _constant_twice; .scl 2; .type 32; .endef\n"
    "_constant_twice:\n"
    "    movl $0x12345678, %eax\n"
    "1:\n"
    "    addl 4(%esp), %eax\n"
    "    movl 1b-4, %edx\n"             /* the constant again, by the address it has */
    "    addl %edx, %eax\n"
    "    ret\n"
    ".globl _beside\n"
    ".def _beside; .scl 2; .type 32; .endef\n"
    "_beside:\n"
    "    movl 3f, %eax\n"
    "    ret\n"
    "    .balign 4\n"
    "3:  .long 0x11223344\n"
#endif
);

int main(void)
{
    word twice = constant_twice(1), table = beside();
    printf("%llx %llx\n", (unsigned long long)twice, (unsigned long long)table);
    return twice == (word)(2 * CONSTANT + 1) && table == BESIDE ? 0 : 1;
}
"#;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_constant_that_the_code_reads_out_of_itself_stays_what_it_is() {
    if !require_tools(&["gcc", "nm"]) {
        return;
    }
    let dir = test_dir();
    for (name, flags) in [("fixed", &["-no-pie"][..]), ("pie", &["-fPIE", "-pie"][..])] {
        let original = compile_bin_flags(dir.path(), name, PROGRAM, flags);
        let want = run_capture(&original, &[]);
        assert_eq!(
            String::from_utf8_lossy(&want.stdout),
            "f00000002468acf1 1122334455667788\n",
            "{name}: {}",
            want.describe()
        );
        let rewritten = dir.path().join(format!("{name}_rewritten"));
        rewrite_coverage(&original, &rewritten);
        assert_same_behaviour(&original, &rewritten, &[]);

        // A hook is a patch as well: one over the instruction whose operand is read is
        // refused.
        let text = "[[hook]]\ntarget = \"constant_twice\"\nmode = \"pre\"\nshellcode = [0xC3]\n";
        let mut config = coverage_config(&original, &dir.path().join("hooked"));
        config.hooks = Some(write_hooks(dir.path(), name, text));
        let refused = truant::rewrite(&config).expect_err("a hook over the constant");
        let message = format!("{refused:#}");
        assert!(message.contains("reads as data"), "{name}: {message}");
    }
}

/// The same program as a Windows executable, run under Wine.
fn under_wine(bits: u32) {
    if !require_wine_pe(bits == 32) {
        return;
    }
    let dir = test_dir();
    let name = format!("constants{bits}");
    let input = compile_pe_with(dir.path(), &name, PROGRAM, bits, &["-O1"]).expect("MinGW");
    let output = dir.path().join(format!("{name}_cov.exe"));
    rewrite_pe(&input, &output);
    let want = run_wine_capture(&input, &[]);
    let got = run_wine_capture(&output, &[]);
    let expected = if bits == 64 {
        "f00000002468acf1 1122334455667788"
    } else {
        "2468acf1 11223344"
    };
    assert_eq!(
        String::from_utf8_lossy(&want.stdout).trim(),
        expected,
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

#[test]
fn a_constant_in_the_code_of_a_pe64_program_stays_what_it_is() {
    under_wine(64);
}

/// In 32-bit code the read names the address of the constant, and the image has a base
/// relocation for that address. What such an address points at in the text was kept out
/// of patches before; this is the same program for that rule.
#[test]
fn a_constant_in_the_code_of_a_pe32_program_stays_what_it_is() {
    under_wine(32);
}
