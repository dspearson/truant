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

/// A .NET program compiled ahead of time says what it is by a name it exports, which a
/// debugger finds its runtime by, and that runtime knows a fault by its address
/// (`dotnet_runtime_e2e` tells the story): no instruction that can fault is moved, as in a
/// Go program. In the code of such a runtime R14 is a register like the others, and so is
/// RBP as the compiler for Windows uses it where a function needs no frame pointer: a
/// store through either stays as well.
#[test]
fn an_instruction_that_can_fault_stays_where_it_is_in_a_dotnet_program_compiled_ahead() {
    if !common::mingw_available() {
        eprintln!("SKIP: MinGW is not installed");
        return;
    }
    // The helpers through which a reference is stored: the name, the register that holds
    // the place, and how long the store is. The first instruction of each faults when
    // the place is a null reference.
    const HELPERS: [(&str, &str, u64); 3] = [
        ("store", "%rcx", 3),
        ("store_through_rbp", "%rbp", 4),
        ("store_through_r14", "%r14", 3),
    ];
    let helpers: String = HELPERS
        .iter()
        .map(|(name, register, _)| {
            format!(
                r#"    ".globl {name}\n"
    ".def {name}; .scl 2; .type 32; .endef\n"
    "{name}:\n"
    "    movq %rdx, ({register})\n"
    "    movl $1, %eax\n"
    "    ret\n"
"#
            )
        })
        .collect();
    let exports: String = HELPERS
        .iter()
        .map(|(name, ..)| format!(" -export:{name}"))
        .collect();
    let td = common::test_dir();
    for (told_by, ahead) in [
        ("DotNetRuntimeDebugHeader", true),
        // A name that only resembles it says nothing.
        ("DotNetRuntimeDebugHeaders", false),
    ] {
        let source = format!(
            r#"
__declspec(dllexport) int {told_by} = 1;
long long store(long long *place, long long value);
__asm__(
    ".text\n"
{helpers}    ".section .drectve\n"
    ".ascii \"{exports}\"\n"
    ".text\n");
int main(void) {{ long long cell = 0; return (int)store(&cell, 7) - 1; }}
"#
        );
        let exe = common::compile_pe_with(td.path(), told_by, &source, 64, &["-O1"])
            .expect("MinGW compile failed");
        let (ctx, data, result) = find_blocks(&exe);
        assert_eq!(
            truant::detect::is_dotnet_compiled_ahead(&data),
            ahead,
            "{told_by}"
        );
        let pe = goblin::pe::PE::parse(&data).unwrap();
        let patches: BTreeSet<u64> = result.blocks.iter().map(|b| b.va).collect();
        for (name, _, len) in HELPERS {
            let store = pe
                .exports
                .iter()
                .find(|export| export.name == Some(name))
                .unwrap_or_else(|| panic!("the program exports {name}"))
                .rva as u64
                + ctx.image_base;
            let at_the_store = patches.contains(&store);
            let behind_it = patches.contains(&(store + len));
            assert_eq!(
                (at_the_store, behind_it),
                (!ahead, ahead),
                "{told_by}, {name}: a patch at the store: {at_the_store}, behind it: {behind_it}"
            );
        }
    }
}
