//! Code that takes the address of its own first instructions.
//!
//! A patch moves the first instructions of a block into a trampoline, and what they
//! address through the instruction pointer is re-encoded so that it is the same place
//! from there. One case is different: an instruction that addresses a place in the
//! moved instructions themselves. The encoder took such an address for a label in the
//! code it was moving and pointed the operand at the copy, so the program got an address
//! in the added segment where it meant its own code.
//!
//! Two kinds of code do that. A function that takes its own address at its start (to
//! register itself, or as the profiling hooks of `-finstrument-functions` are given it),
//! and all code of the large position-independent model (`-mcmodel=large -fPIC`), in
//! which every function that needs the GOT begins by taking the address of its first
//! instruction and adding a constant to it. The first got another address than its own;
//! the second computed a GOT that was not there.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use common::*;

/// Two functions in assembly that hand back their own address, taken with their first
/// instruction and with their second, and a C function that passes itself on.
const KNOWS_ITSELF: &str = r#"
#include <stdio.h>
void *first(void);
void *second(void);
__asm__(
    ".text\n"
    ".p2align 4\n"
    ".globl first\n"
    ".type first, @function\n"
    "first:\n"
    "    leaq first(%rip), %rax\n"
    "    ret\n"
    ".size first, .-first\n"
    ".p2align 4\n"
    ".globl second\n"
    ".type second, @function\n"
    "second:\n"
    "    pushq %rbp\n"
    "    leaq second(%rip), %rax\n"
    "    popq %rbp\n"
    "    ret\n"
    ".size second, .-second\n"
);
static void *seen;
__attribute__((noinline)) void note(void *who) { seen = who; }
__attribute__((noinline)) void registers_itself(void) { note((void *)registers_itself); }
int main(void) {
    registers_itself();
    printf("%s %s %s\n",
           first() == (void *)first ? "itself" : "another",
           second() == (void *)second ? "itself" : "another",
           seen == (void *)registers_itself ? "itself" : "another");
    return 0;
}
"#;

/// Calls into the C library and reads its own data, which in the large model both go
/// through a GOT whose address every function works out from its own.
const LARGE_MODEL: &str = r#"
#include <stdio.h>
#include <string.h>
static const char *words[] = {"alder", "birch", "cedar"};
int total;
__attribute__((noinline)) int weigh(const char *word) {
    total += (int)strlen(word);
    return total;
}
int main(int argc, char **argv) {
    (void)argv;
    for (int i = 0; i < 3; i++)
        printf("%s %d\n", words[i], weigh(words[i]) + argc);
    return total == 15 ? 0 : 1;
}
"#;

fn same_after_a_rewrite(name: &str, source: &str, flags: &[&str]) {
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), name, source, flags);
    let rewritten = dir.path().join(format!("{name}.cov"));
    let result = truant::rewrite(&coverage_config(&original, &rewritten))
        .unwrap_or_else(|err| panic!("{name} {flags:?}: {err:#}"));
    assert!(result.blocks_instrumented > 0, "{name} {flags:?}");
    assert_same_behaviour(&original, &rewritten, &[]);
}

#[test]
fn a_function_that_takes_its_own_address_gets_its_own_address() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for flags in [
        &["-O1", "-no-pie"][..],
        &["-O1", "-pie", "-fPIE"],
        &["-O2", "-static"],
    ] {
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "itself", KNOWS_ITSELF, flags);
        let said = run_capture(&original, &[]);
        assert_eq!(
            String::from_utf8_lossy(&said.stdout),
            "itself itself itself\n",
            "{flags:?}: the original"
        );
        same_after_a_rewrite("itself", KNOWS_ITSELF, flags);
    }
}

#[test]
fn code_of_the_large_position_independent_model_finds_its_got() {
    if !require_tools(&["gcc"]) {
        return;
    }
    for flags in [
        &["-O1", "-mcmodel=large", "-fPIC", "-pie"][..],
        &["-O2", "-mcmodel=large", "-fPIC", "-pie"],
        &["-O0", "-mcmodel=large", "-fPIC", "-pie"],
    ] {
        same_after_a_rewrite("large", LARGE_MODEL, flags);
    }
}
