//! PE basic block discovery on the shared x86 core.
//!
//! The structural tests check the properties the patcher relies on (disjoint windows made of
//! whole instructions, nothing branched to inside a window, no padding or data patched).
//! The Wine tests check that a rewritten program still behaves exactly like the original.

mod common;

use std::collections::BTreeSet;
use std::path::Path;

use truant::disasm::DisassemblyResult;
use truant::pe::PeContext;

const WORK_SRC: &str = r#"
#include <stdio.h>

static int collatz(int n) {
    int steps = 0;
    while (n != 1) {
        if (n & 1) n = 3 * n + 1; else n >>= 1;
        steps++;
    }
    return steps;
}

__declspec(dllexport) int exported_helper(int x) { return x ? x * 2 : 7; }

int main(int argc, char **argv) {
    (void)argv;
    int total = exported_helper(argc);
    for (int i = 1; i < 50; i++) total += collatz(i);
    printf("total=%d argc=%d\n", total, argc);
    return total & 0x7f;
}
"#;

/// Compile `WORK_SRC` for 64 or 32 bit (`-O1`, symbols kept for the 64-bit build, stripped
/// for the 32-bit one so both kinds of input are covered).
fn build(dir: &Path, bits: u32) -> std::path::PathBuf {
    let flags: &[&str] = if bits == 32 { &["-O1", "-s"] } else { &["-O1"] };
    common::compile_pe_with(dir, &format!("work{bits}"), WORK_SRC, bits, flags)
        .expect("MinGW compile failed")
}

fn find_blocks(path: &Path) -> (PeContext, Vec<u8>, DisassemblyResult) {
    let data = std::fs::read(path).unwrap();
    let ctx = PeContext::parse(&data).expect("input should parse");
    let result = truant::pe_disasm::find_basic_blocks_pe(&ctx, &data, &None).expect("blocks");
    (ctx, data, result)
}

fn check_block_properties(path: &Path) {
    let (ctx, data, result) = find_blocks(path);
    let facts = result
        .facts
        .as_ref()
        .expect("the PE builder reports facts about the code, like the ELF one");
    assert!(
        result.blocks.len() > 100,
        "a MinGW program has hundreds of blocks, got {}",
        result.blocks.len()
    );
    assert!(facts.in_text(ctx.text.va) && facts.in_text(ctx.text.va + ctx.text.size - 1));

    let mut prev_end = 0u64;
    for b in &result.blocks {
        assert!(
            b.displaced_len >= 5,
            "window at {:#x} too short: {}",
            b.va,
            b.displaced_len
        );
        assert_eq!(b.displaced_bytes.len(), b.displaced_len);
        assert_eq!(
            &data[b.file_offset as usize..b.file_offset as usize + b.displaced_len],
            &b.displaced_bytes[..],
            "displaced bytes at {:#x} are not what the file holds",
            b.va
        );
        assert!(
            b.va >= prev_end,
            "window at {:#x} overlaps the one before it (which ends at {:#x})",
            b.va,
            prev_end
        );
        prev_end = b.va + b.displaced_len as u64;

        // The patch replaces whole instructions only.
        assert!(
            facts.is_instruction_start(b.va),
            "block at {:#x} does not start on an instruction",
            b.va
        );
        assert!(
            facts.is_instruction_start(prev_end) || prev_end >= facts.text_end,
            "window at {:#x} ends in the middle of an instruction",
            b.va
        );
        // Nothing may branch into the middle of the overwritten bytes.
        if let Some(inside) = facts.entries.range(b.va + 1..prev_end).next() {
            panic!(
                "{:#x} is an entry point inside the window at {:#x}",
                inside, b.va
            );
        }
        // Padding and data are not code.
        assert!(
            b.displaced_bytes.iter().any(|&x| x != 0),
            "all-zero window at {:#x}",
            b.va
        );
    }

    // Every function start the headers name is a block boundary, never swallowed by the
    // window of the code before it.
    let starts: BTreeSet<u64> = result.blocks.iter().map(|b| b.va).collect();
    for &f in ctx.func_symbols.iter().chain(&ctx.pdata_functions) {
        if !facts.in_text(f) {
            continue;
        }
        let covering = result
            .blocks
            .iter()
            .find(|b| b.va < f && f < b.va + b.displaced_len as u64);
        assert!(
            covering.is_none(),
            "function start {:#x} lies inside the window at {:#x}",
            f,
            covering.map(|b| b.va).unwrap_or(0)
        );
        assert!(
            facts.entries.contains(&f),
            "function start {:#x} is not an entry point",
            f
        );
    }
    assert!(starts.contains(&ctx.text.va) || !starts.is_empty());
}

#[test]
fn pe64_blocks_are_disjoint_whole_instructions_without_interior_entries() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    check_block_properties(&build(td.path(), 64));
}

#[test]
fn pe32_blocks_are_disjoint_whole_instructions_without_interior_entries() {
    if !common::mingw32_available() {
        eprintln!("SKIP: i686-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    check_block_properties(&build(td.path(), 32));
}

#[test]
fn pe_blocks_skip_alignment_padding() {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};

    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let (_, _, result) = find_blocks(&build(td.path(), 64));
    // Compilers pad between functions with multi-byte NOPs. A window made of nothing else
    // never runs and is not worth a trampoline.
    for b in &result.blocks {
        let mut dec = Decoder::new(64, &b.displaced_bytes, DecoderOptions::NONE);
        let mut only_padding = true;
        while dec.can_decode() {
            let i = dec.decode();
            if !matches!(i.mnemonic(), Mnemonic::Nop | Mnemonic::Int3) {
                only_padding = false;
            }
        }
        assert!(!only_padding, "padding at {:#x} was given a block", b.va);
    }
}

#[test]
fn pe64_coverage_rewrite_behaves_like_the_original_under_wine() {
    if !common::require_wine_pe(false) {
        return;
    }
    let td = common::test_dir();
    let input = build(td.path(), 64);
    let output = td.path().join("work64_cov.exe");
    let result = common::rewrite_pe(&input, &output);
    assert!(result.blocks_instrumented > 100);

    let want = common::run_wine_capture(&input, &[]);
    let got = common::run_wine_capture(&output, &[]);
    assert_eq!(
        want.code,
        got.code,
        "{}\n{}",
        want.describe(),
        got.describe()
    );
    assert_eq!(want.stdout, got.stdout);
    assert!(
        String::from_utf8_lossy(&want.stdout).contains("total="),
        "the original printed nothing: {}",
        want.describe()
    );
}

#[test]
fn pe32_coverage_rewrite_behaves_like_the_original_under_wine() {
    if !common::require_wine_pe(true) {
        return;
    }
    let td = common::test_dir();
    let input = build(td.path(), 32);
    let output = td.path().join("work32_cov.exe");
    let result = common::rewrite_pe(&input, &output);
    assert!(result.blocks_instrumented > 100);

    let want = common::run_wine_capture(&input, &[]);
    let got = common::run_wine_capture(&output, &[]);
    assert_eq!(
        want.code,
        got.code,
        "{}\n{}",
        want.describe(),
        got.describe()
    );
    assert_eq!(want.stdout, got.stdout);
    assert!(String::from_utf8_lossy(&want.stdout).contains("total="));
}
