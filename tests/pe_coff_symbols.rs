//! What the COFF symbol table of an unstripped PE costs it.
//!
//! The symbols say where data sits inside the code section, so that the rewriter never
//! patches over it. A symbol's `Value`, though, is its offset inside its own section, and
//! reading it as an RVA puts every symbol of a MinGW image `.text`'s RVA too low: the
//! "data" ranges then cover real code, and an unstripped program loses a third of its
//! basic blocks — a DLL built without a CRT loses all of them and cannot be instrumented
//! at all.
//!
//! Each test compiles a program, makes a copy of it without the symbol table (what `-s`
//! would have produced, byte for byte identical otherwise), and compares. The Wine parts
//! skip when Wine or MinGW is missing.

mod common;

use std::path::Path;

use truant::rewrite;

/// The same file without its COFF symbol table: `PointerToSymbolTable` and
/// `NumberOfSymbols` zeroed, which is how a stripped image reads.
fn without_symbols(data: &[u8]) -> Vec<u8> {
    let mut stripped = data.to_vec();
    let layout = common::pe_layout(data);
    let symtab = u32::from_le_bytes(data[layout.coff + 8..layout.coff + 12].try_into().unwrap());
    let count = u32::from_le_bytes(data[layout.coff + 12..layout.coff + 16].try_into().unwrap());
    assert!(
        symtab != 0 && count != 0,
        "the fixture was expected to keep its symbols"
    );
    stripped[layout.coff + 8..layout.coff + 16].fill(0);
    stripped
}

fn blocks_of(input: &Path, output: &Path) -> usize {
    rewrite(&common::coverage_config(input, output))
        .expect("coverage rewrite")
        .blocks_instrumented
}

/// A program and the same program without symbols must come out with the same coverage,
/// and the instrumented unstripped one must still run.
fn symbols_do_not_cost_coverage(bits: u32) {
    if !common::require_wine_pe(bits == 32) {
        return;
    }
    let td = common::test_dir();
    let src = std::fs::read_to_string(common::fixture("pe_switch.c")).expect("fixture");
    let exe = common::compile_pe_with(td.path(), &format!("syms{bits}"), &src, bits, &["-O2"])
        .expect("MinGW compile failed");

    let bare = td.path().join("bare.exe");
    std::fs::write(&bare, without_symbols(&std::fs::read(&exe).unwrap())).unwrap();

    let with_syms = blocks_of(&exe, &td.path().join("with_syms_rw.exe"));
    let without = blocks_of(&bare, &td.path().join("bare_rw.exe"));
    // The symbols may cost the odd block — one routine written in assembly carries no
    // function type and is kept out of the instrumentation, which is the safe direction.
    // Reading the symbol values as RVAs cost 42% of them (1101 of 1910 here).
    let lost = without.saturating_sub(with_syms);
    assert!(
        lost * 50 < without,
        "the symbol table cost {lost} of {without} blocks"
    );

    // And the instrumented program still works: the symbols that really do name data are
    // left alone.
    let harness = common::compile_shm_harness(td.path()).expect("harness");
    let rewritten = td.path().join("with_syms_rw.exe");
    let original = common::run_wine_capture(&exe, &[]);
    let run = common::run_under_shm(&harness, &rewritten, &[]).expect("harness run");
    assert_eq!(
        (run.target_exit, run.target_stdout.replace("\r\n", "\n")),
        (
            i64::from(original.code.expect("the original exits normally")),
            String::from_utf8_lossy(&original.stdout).replace("\r\n", "\n")
        ),
        "the instrumented program behaves differently: {}",
        run.outcome.describe()
    );
    assert!(run.edges > 0, "no coverage: {}", run.outcome.describe());
}

#[test]
fn pe64_symbols_do_not_cost_coverage() {
    symbols_do_not_cost_coverage(64);
}

#[test]
fn pe32_symbols_do_not_cost_coverage() {
    symbols_do_not_cost_coverage(32);
}

/// A DLL without a CRT: every one of its symbols sits in the first few hundred bytes of
/// `.text`, so misreading them as RVAs covered the whole section and the rewrite failed
/// with "no basic blocks to instrument". No Wine needed — the rewrite itself is the proof.
fn a_crtless_dll_keeps_its_blocks(bits: u32) {
    if !common::mingw_available() || (bits == 32 && !common::mingw32_available()) {
        eprintln!("SKIP: the MinGW compiler is not installed");
        return;
    }
    const SRC: &str = r#"
__declspec(dllexport) int work(int x) {
    int s = 0;
    for (int i = 0; i < x; i++) s += (i % 3) ? i : -i;
    return s;
}
"#;
    let td = common::test_dir();
    let flags = ["-shared", "-nostartfiles", "-nodefaultlibs", "-O1"];
    let dll = common::compile_pe_with(td.path(), &format!("crtless{bits}"), SRC, bits, &flags)
        .expect("MinGW compile failed");
    let bare = td.path().join("bare.dll");
    std::fs::write(&bare, without_symbols(&std::fs::read(&dll).unwrap())).unwrap();

    let with_syms = blocks_of(&dll, &td.path().join("crtless_rw.dll"));
    let without = blocks_of(&bare, &td.path().join("bare_rw.dll"));
    assert!(
        with_syms >= without && without > 0,
        "unstripped: {with_syms} blocks, stripped: {without}"
    );
}

#[test]
fn pe64_a_crtless_dll_keeps_its_blocks() {
    a_crtless_dll_keeps_its_blocks(64);
}

#[test]
fn pe32_a_crtless_dll_keeps_its_blocks() {
    a_crtless_dll_keeps_its_blocks(32);
}
