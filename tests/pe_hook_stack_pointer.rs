//! The stack pointer a hook handler finds in its register context.
//!
//! `include/truant_regctx.h` promises that the context's stack pointer (`rsp`, or `esp` in
//! a 32-bit image) "holds the value the hooked code had at the hook site". A handler that
//! reads the hooked function's stack arguments, or its return address, depends on that.
//!
//! The functions below compare what a handler saw with their own stack pointer and return
//! the difference, for a pre, a post, a replace and a return hook. The handlers only copy
//! the context's stack pointer into another field of the context, which is how it gets
//! back to the hooked code. The programs run under Wine; the tests skip when Wine or MinGW
//! is missing.

mod common;
mod hook_probe;

use std::path::Path;

use hook_probe::toml_bytes;
use truant::hook_trampoline::{reg_context_offset_pe32, reg_context_offset_x86_64};
use truant::{RewriteConfig, rewrite};

/// The program for 32-bit Windows.
///
/// * `f_pre` and `f_post` are hooked at the label behind their first instruction; the
///   handler leaves the context's `esp` in `ecx`, and the function returns `ecx - esp`.
/// * `f_replace` is replaced and `f_return` gets a return hook; the handler leaves the
///   context's `esp` in `eax`, the return value, and the caller subtracts what `esp` was
///   when the function was entered, or what it is after the function has returned.
///
/// Every difference is 0 when the context holds the hooked code's own `esp`. Without the
/// hooks none of them is.
const SRC32: &str = r#"
#include <stdio.h>
__attribute__((naked, noinline)) int f_pre(void) {
    __asm__ volatile(
        "xor %ecx, %ecx\n\t"
        ".globl _f_pre_site\n\t"
        "_f_pre_site:\n\t"
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"   /* 5-byte nop: the hook window */
        "mov %ecx, %eax\n\t"
        "sub %esp, %eax\n\t"
        "ret");
}
__attribute__((naked, noinline)) int f_post(void) {
    __asm__ volatile(
        "xor %ecx, %ecx\n\t"
        ".globl _f_post_site\n\t"
        "_f_post_site:\n\t"
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "mov %ecx, %eax\n\t"
        "sub %esp, %eax\n\t"
        "ret");
}
__attribute__((naked, noinline)) int f_replace(void) {
    __asm__ volatile(
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "xor %eax, %eax\n\t"
        "ret");
}
__attribute__((naked, noinline)) int f_return(void) {
    __asm__ volatile(
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "xor %eax, %eax\n\t"
        "ret");
}
/* What f returns, minus esp as it was at f's first instruction. */
__attribute__((naked, noinline)) int minus_sp_at_entry(int (*f)(void)) {
    __asm__ volatile(
        "mov 4(%esp), %eax\n\t"
        "call *%eax\n\t"
        "lea -4(%esp), %edx\n\t"
        "sub %edx, %eax\n\t"
        "ret");
}
/* What f returns, minus esp as it is once f has returned. */
__attribute__((naked, noinline)) int minus_sp_after_return(int (*f)(void)) {
    __asm__ volatile(
        "mov 4(%esp), %eax\n\t"
        "call *%eax\n\t"
        "sub %esp, %eax\n\t"
        "ret");
}
int main(void) {
    int pre = f_pre();
    int post = f_post();
    int replace = minus_sp_at_entry(f_replace);
    int ret = minus_sp_after_return(f_return);
    printf("pre=%d post=%d replace=%d return=%d\n", pre, post, replace, ret);
    return 0;
}
"#;

/// The same program for 64-bit Windows (`rsp`, `rcx`, `rax`; the first argument in `rcx`).
const SRC64: &str = r#"
#include <stdio.h>
__attribute__((naked, noinline)) int f_pre(void) {
    __asm__ volatile(
        "xor %ecx, %ecx\n\t"
        ".globl f_pre_site\n\t"
        "f_pre_site:\n\t"
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"   /* 5-byte nop: the hook window */
        "mov %rcx, %rax\n\t"
        "sub %rsp, %rax\n\t"
        "ret");
}
__attribute__((naked, noinline)) int f_post(void) {
    __asm__ volatile(
        "xor %ecx, %ecx\n\t"
        ".globl f_post_site\n\t"
        "f_post_site:\n\t"
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "mov %rcx, %rax\n\t"
        "sub %rsp, %rax\n\t"
        "ret");
}
__attribute__((naked, noinline)) int f_replace(void) {
    __asm__ volatile(
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "xor %eax, %eax\n\t"
        "ret");
}
__attribute__((naked, noinline)) int f_return(void) {
    __asm__ volatile(
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"
        "xor %eax, %eax\n\t"
        "ret");
}
/* What f returns, minus rsp as it was at f's first instruction. */
__attribute__((naked, noinline)) int minus_sp_at_entry(int (*f)(void)) {
    __asm__ volatile(
        "sub $40, %rsp\n\t"
        "call *%rcx\n\t"
        "lea -8(%rsp), %rdx\n\t"
        "sub %rdx, %rax\n\t"
        "add $40, %rsp\n\t"
        "ret");
}
/* What f returns, minus rsp as it is once f has returned. */
__attribute__((naked, noinline)) int minus_sp_after_return(int (*f)(void)) {
    __asm__ volatile(
        "sub $40, %rsp\n\t"
        "call *%rcx\n\t"
        "sub %rsp, %rax\n\t"
        "add $40, %rsp\n\t"
        "ret");
}
int main(void) {
    int pre = f_pre();
    int post = f_post();
    int replace = minus_sp_at_entry(f_replace);
    int ret = minus_sp_after_return(f_return);
    printf("pre=%d post=%d replace=%d return=%d\n", pre, post, replace, ret);
    return 0;
}
"#;

/// A handler that copies the context's stack pointer into the context field `to` (the
/// name of a register) and returns.
fn copy_stack_pointer_to(bits: u32, to: &str) -> Vec<u8> {
    if bits == 32 {
        let from = reg_context_offset_pe32("esp").unwrap() as u8;
        let to = reg_context_offset_pe32(to).unwrap() as u8;
        vec![
            0x8B, 0x44, 0x24, 0x04, // mov eax, [esp+4]    the context
            0x8B, 0x50, from, // mov edx, [eax+from]
            0x89, 0x50, to,   // mov [eax+to], edx
            0xC3, // ret
        ]
    } else {
        let from = reg_context_offset_x86_64("rsp").unwrap() as u8;
        let to = reg_context_offset_x86_64(to).unwrap() as u8;
        vec![
            0x48, 0x8B, 0x41, from, // mov rax, [rcx+from]  (rcx: the context)
            0x48, 0x89, 0x41, to,   // mov [rcx+to], rax
            0xC3, // ret
        ]
    }
}

fn hook(input: &Path, symbol: &str, mode: &str, handler: &[u8]) -> String {
    let va = common::find_symbol_va(input, symbol).unwrap_or_else(|| panic!("no {symbol}"));
    format!(
        "[[hook]]\ntarget = \"{va:#x}\"\nmode = \"{mode}\"\nshellcode = {}\n\n",
        toml_bytes(handler)
    )
}

fn the_context_holds_the_stack_pointer_of_the_hooked_code(bits: u32) {
    if !common::require_wine_pe(bits == 32) || !common::require_tools(&["nm"]) {
        return;
    }
    let td = common::test_dir();
    let src = if bits == 32 { SRC32 } else { SRC64 };
    let exe = common::compile_pe_with(td.path(), "sp", src, bits, &["-O0"])
        .expect("MinGW compile failed");

    // Without the hooks nothing puts a stack pointer where the functions look for one.
    let original = common::run_wine_capture(&exe, &[]);
    let line = String::from_utf8_lossy(&original.stdout)
        .trim_end()
        .to_string();
    assert!(
        line.starts_with("pre=") && !line.contains("=0"),
        "the original: {}",
        original.describe()
    );

    let (counter, result) = if bits == 32 {
        ("ecx", "eax")
    } else {
        ("rcx", "rax")
    };
    let to_counter = copy_stack_pointer_to(bits, counter);
    let to_result = copy_stack_pointer_to(bits, result);
    let toml = [
        hook(&exe, "f_pre_site", "pre", &to_counter),
        hook(&exe, "f_post_site", "post", &to_counter),
        hook(&exe, "f_replace", "replace", &to_result),
        hook(&exe, "f_return", "return", &to_result),
    ]
    .concat();
    let hooks = common::write_hooks(td.path(), "sp", &toml);
    let output = td.path().join("sp_out.exe");
    let config = RewriteConfig {
        hooks: Some(hooks),
        no_coverage: true,
        ..common::coverage_config(&exe, &output)
    };
    let result = rewrite(&config).expect("the rewrite succeeds");
    assert_eq!(result.hooks_applied, 4);

    let hooked = common::run_wine_capture(&output, &[]);
    assert_eq!(
        String::from_utf8_lossy(&hooked.stdout).trim_end(),
        "pre=0 post=0 replace=0 return=0",
        "{bits}-bit: the stack pointer in the context is not the hooked code's \
         (each number is context minus real): {}",
        hooked.describe()
    );
    assert_eq!(hooked.code, Some(0), "{}", hooked.describe());
}

#[test]
fn a_64_bit_context_holds_the_stack_pointer_of_the_hooked_code() {
    the_context_holds_the_stack_pointer_of_the_hooked_code(64);
}

#[test]
fn a_32_bit_context_holds_the_stack_pointer_of_the_hooked_code() {
    the_context_holds_the_stack_pointer_of_the_hooked_code(32);
}
