//! B8: `include/truant_regctx.h` must describe the RegContext the trampolines really
//! build.
//!
//! The header used to describe a 128-byte x86-64 context without `rip` and `rflags`
//! (the trampolines save 144 bytes). Handler authors compile against the header, so a
//! wrong size or offset there silently reads the wrong register.
//!
//! These tests compile the header with gcc and compare `sizeof` and every `offsetof`
//! with the constants the trampoline generator uses, so the two cannot drift apart. The
//! header's own `static` assertions make the compiler reject a mismatch inside the
//! header; the last test shows that they do.
//!
//! Run with: cargo test --test hook_regctx_header

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::test_dir;
use truant::hook_trampoline::{
    REG_CONTEXT_RFLAGS, REG_CONTEXT_RIP, REG_CONTEXT_SIZE, REG_CONTEXT_SIZE_PE32,
    reg_context_offset_pe32, reg_context_offset_x86_64,
};

const X64_REGS: &[&str] = &[
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];
const X86_REGS: &[&str] = &[
    "edi", "esi", "ebp", "esp", "ebx", "edx", "ecx", "eax", "eip", "eflags",
];

fn include_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("include")
}

/// A C file that asserts, at compile time, that the header's structs have the sizes and
/// offsets the Rust trampoline generator uses.
fn assertions() -> String {
    let mut c = String::from("#include \"truant_regctx.h\"\n");
    let mut assert = |cond: String, what: &str| {
        // One per line: the fallback assertion macro is named after `__LINE__`.
        c.push_str(&format!("TRUANT_STATIC_ASSERT({cond}, \"{what}\");\n"));
    };
    assert(
        format!("sizeof(struct truant_regctx_x64) == {REG_CONTEXT_SIZE}"),
        "x64 size",
    );
    assert(
        format!("sizeof(truant_regctx_x64_t) == {REG_CONTEXT_SIZE}"),
        "x64 typedef size",
    );
    for reg in X64_REGS {
        let off = reg_context_offset_x86_64(reg).expect("known register");
        assert(
            format!("offsetof(struct truant_regctx_x64, {reg}) == {off}"),
            reg,
        );
    }
    assert(
        format!("offsetof(struct truant_regctx_x64, rip) == {REG_CONTEXT_RIP}"),
        "rip",
    );
    assert(
        format!("offsetof(struct truant_regctx_x64, rflags) == {REG_CONTEXT_RFLAGS}"),
        "rflags",
    );
    assert(
        format!("sizeof(struct truant_regctx_x86) == {REG_CONTEXT_SIZE_PE32}"),
        "x86 size",
    );
    for reg in X86_REGS {
        let off = reg_context_offset_pe32(reg).expect("known register");
        assert(
            format!("offsetof(struct truant_regctx_x86, {reg}) == {off}"),
            reg,
        );
    }
    // The AArch64 trampolines (src/arch/aarch64/hook_trampoline.rs) use a 272-byte
    // context: x0-x30, sp, pc, nzcv.
    assert(
        "sizeof(struct truant_regctx_aarch64) == 272".to_string(),
        "aarch64 size",
    );
    c
}

fn compiler_available(cc: &str) -> bool {
    Command::new(cc)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Compile `source` (syntax only) with `cc` and `flags`; the header is found in `include`.
fn compile(
    cc: &str,
    flags: &[&str],
    include: &Path,
    dir: &Path,
    source: &str,
) -> Result<(), String> {
    let ext = if cc.contains("++") { "cc" } else { "c" };
    let file = dir.join(format!("regctx_check.{ext}"));
    std::fs::write(&file, source).unwrap();
    let out = Command::new(cc)
        .args(["-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-pedantic"])
        .args(flags)
        .arg("-I")
        .arg(include)
        .arg(&file)
        .output()
        .unwrap_or_else(|e| panic!("{cc}: {e}"));
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

#[test]
fn header_matches_the_trampoline_constants_in_c11() {
    let td = test_dir();
    compile(
        "gcc",
        &["-std=c11"],
        &include_dir(),
        td.path(),
        &assertions(),
    )
    .unwrap_or_else(|e| panic!("header does not match the Rust constants:\n{e}"));
}

#[test]
fn header_still_compiles_as_older_c_and_as_c_plus_plus() {
    let td = test_dir();
    let src = assertions();
    // No _Static_assert in C99: the header falls back to a negative-size array.
    compile("gcc", &["-std=c99"], &include_dir(), td.path(), &src)
        .unwrap_or_else(|e| panic!("C99:\n{e}"));
    if compiler_available("g++") {
        compile("g++", &["-std=c++11"], &include_dir(), td.path(), &src)
            .unwrap_or_else(|e| panic!("C++11:\n{e}"));
    }
}

#[test]
fn truant_regctx_t_is_the_context_of_the_target_architecture() {
    let td = test_dir();
    // The host compiler picks the context of the host: x86-64 or AArch64 (whose 272 bytes
    // are a literal here because the AArch64 trampolines keep their constant private).
    let host_size = if cfg!(target_arch = "x86_64") {
        Some(REG_CONTEXT_SIZE)
    } else if cfg!(target_arch = "aarch64") {
        Some(272)
    } else {
        None
    };
    if let Some(host_size) = host_size {
        let src = format!(
            "#include \"truant_regctx.h\"\nTRUANT_STATIC_ASSERT(sizeof(truant_regctx_t) == {host_size}, \"host\");\n"
        );
        compile("gcc", &["-std=c11"], &include_dir(), td.path(), &src)
            .unwrap_or_else(|e| panic!("the host's truant_regctx_t:\n{e}"));
    }
    // 32-bit Windows: the PE32 context.
    if compiler_available("i686-w64-mingw32-gcc") {
        let src = format!(
            "#include \"truant_regctx.h\"\nTRUANT_STATIC_ASSERT(sizeof(truant_regctx_t) == {REG_CONTEXT_SIZE_PE32}, \"x86\");\n"
        );
        compile(
            "i686-w64-mingw32-gcc",
            &["-std=c11"],
            &include_dir(),
            td.path(),
            &src,
        )
        .unwrap_or_else(|e| panic!("x86 truant_regctx_t:\n{e}"));
    }
}

#[test]
fn a_header_that_drifts_from_the_trampolines_is_rejected() {
    // The old header: no rip, no rflags. Both its own assertions and the comparison with
    // the Rust constants must fail.
    let td = test_dir();
    let header = std::fs::read_to_string(include_dir().join("truant_regctx.h")).unwrap();
    let drifted: String = header
        .lines()
        .filter(|l| !l.contains("uint64_t rflags;"))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_ne!(drifted.len(), header.len(), "test edit did not apply");
    let dir = td.path().join("drifted");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("truant_regctx.h"), drifted).unwrap();
    let err = compile("gcc", &["-std=c11"], &dir, td.path(), &assertions())
        .expect_err("a 136-byte x86-64 context must not compile");
    assert!(
        err.contains("144") || err.contains("rflags"),
        "unexpected compiler output:\n{err}"
    );
}
