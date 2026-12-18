//! Jump tables in PE programs: a `switch` has to work after a coverage rewrite.
//!
//! A 64-bit jump table stores no pointer into the code. GCC and LLVM store offsets relative
//! to the table, MSVC stores RVAs (offsets from the image base), so the case labels are only
//! found by reading the table. A label that is missed can end up inside the five bytes a
//! coverage patch overwrites, and the jump then lands in the middle of the patch: the
//! program computes something else or crashes. 32-bit tables hold absolute addresses.
//!
//! The structural tests need MinGW only; the tests that run the programs need Wine as well.
//! All of them skip when a tool is missing.

mod common;

use std::path::{Path, PathBuf};

use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic};
use truant::disasm::DisassemblyResult;
use truant::pe::{PeContext, va_to_file_offset_pe};

/// Compile `tests/fixtures/<name>` with `-O2`, stripped (so no symbol table influences which
/// blocks are found).
fn build(dir: &Path, name: &str, bits: u32) -> PathBuf {
    let src = std::fs::read_to_string(common::fixture(name)).expect("fixture");
    let suffix = format!("{}{bits}", name.trim_end_matches(".c"));
    common::compile_pe_with(dir, &suffix, &src, bits, &["-O2", "-s"]).expect("MinGW compile failed")
}

fn find_blocks(path: &Path) -> (PeContext, Vec<u8>, DisassemblyResult) {
    let data = std::fs::read(path).unwrap();
    let ctx = PeContext::parse(&data).expect("input should parse");
    let result = truant::pe_disasm::find_basic_blocks_pe(&ctx, &data, &None).expect("blocks");
    (ctx, data, result)
}

/// Address of the exported function `name`.
fn export_va(data: &[u8], ctx: &PeContext, name: &str) -> u64 {
    let pe = goblin::pe::PE::parse(data).expect("the fixture must parse");
    let export = pe
        .exports
        .iter()
        .find(|e| e.name == Some(name))
        .unwrap_or_else(|| panic!("the fixture does not export {name}"));
    ctx.image_base + export.rva as u64
}

/// The address of the jump table of the `switch` at the start of `function`: the last
/// `lea reg, [rip + table]` before the first indirect jump.
fn relative_table_of(data: &[u8], ctx: &PeContext, function: u64) -> u64 {
    let offset = va_to_file_offset_pe(function, ctx).expect("the function is in the file");
    let mut decoder = Decoder::with_ip(64, &data[offset..], function, DecoderOptions::NONE);
    let mut table = None;
    for _ in 0..16 {
        let instr = decoder.decode();
        if instr.mnemonic() == Mnemonic::Lea && instr.is_ip_rel_memory_operand() {
            table = Some(instr.ip_rel_memory_address());
        }
        if instr.flow_control() == FlowControl::IndirectBranch {
            return table.expect("an indirect jump without a table address before it");
        }
    }
    panic!("the compiler no longer turns the fixture's switch into a jump table");
}

fn read_i32(data: &[u8], ctx: &PeContext, va: u64) -> i32 {
    let offset = va_to_file_offset_pe(va, ctx).expect("the table is in the file");
    i32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

#[test]
fn pe64_relative_jump_table_targets_are_entry_points() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let (ctx, data, result) = find_blocks(&build(td.path(), "pe_switch.c", 64));
    let facts = result.facts.as_ref().expect("facts");

    let step = export_va(&data, &ctx, "step");
    let table = relative_table_of(&data, &ctx, step);
    assert!(
        !facts.in_text(table),
        "the table is expected in .rdata, not at {table:#x}"
    );
    // `switch (x & 15)`: sixteen entries, each the offset of a case label from the table.
    let targets: Vec<u64> = (0..16u64)
        .map(|n| (table as i64 + read_i32(&data, &ctx, table + 4 * n) as i64) as u64)
        .collect();
    for &target in &targets {
        assert!(facts.in_text(target), "table entry {target:#x} is not code");
        assert!(
            facts.entries.contains(&target),
            "case label {target:#x} is not known as an entry point"
        );
        if let Some(b) = result
            .blocks
            .iter()
            .find(|b| b.va < target && target < b.va + b.displaced_len as u64)
        {
            panic!(
                "case label {target:#x} lies inside the patch window at {:#x}..{:#x}",
                b.va,
                b.va + b.displaced_len as u64
            );
        }
    }
    // The fixture's fall-throughs put labels closer together than a patch is long.
    let mut sorted = targets.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert!(
        sorted.windows(2).any(|w| w[1] - w[0] < 5),
        "the fixture no longer has case labels less than five bytes apart: {sorted:x?}"
    );
    // The table was read, so the function needs no special treatment.
    assert!(
        !facts.is_tainted(step),
        "step is tainted: {:x?}",
        facts.tainted
    );
}

#[test]
fn pe64_rva_jump_table_in_the_text_is_not_patched() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let input = build(td.path(), "pe_rva_switch.c", 64);
    let output = td.path().join("rva_cov.exe");
    let result = common::rewrite_coverage(&input, &output);
    assert!(result.blocks_instrumented > 100);

    // The index table of `rva_switch_text` is a unique byte pattern; the five RVAs of its
    // jump table are right in front of it. Both sit in .text behind the function.
    let before = std::fs::read(&input).unwrap();
    let after = std::fs::read(&output).unwrap();
    let index = [0u8, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 2, 4, 1, 3, 2];
    let hits: Vec<usize> = before
        .windows(index.len())
        .enumerate()
        .filter(|(_, w)| *w == index)
        .map(|(at, _)| at)
        .collect();
    assert_eq!(hits.len(), 1, "the index table should occur once: {hits:?}");
    let tables = hits[0] - 20..hits[0] + index.len();
    let ctx = PeContext::parse(&before).unwrap();
    let text = ctx.text.offset as usize..(ctx.text.offset + ctx.text.size) as usize;
    assert!(
        text.contains(&tables.start) && text.contains(&(tables.end - 1)),
        "the tables are expected inside .text"
    );
    assert_eq!(
        before[tables.clone()],
        after[tables],
        "the rewrite changed the jump tables in the text"
    );
}

/// Build `pe_abs_switch.c` for 32-bit Windows, stripped, with base relocations.
fn build_abs_switch(dir: &Path) -> PathBuf {
    let src = std::fs::read_to_string(common::fixture("pe_abs_switch.c")).expect("fixture");
    common::compile_pe_with(
        dir,
        "abs_switch32",
        &src,
        32,
        &["-O2", "-s", "-Wl,--dynamicbase"],
    )
    .expect("MinGW compile failed")
}

/// 32-bit MSVC code keeps the jump tables of a function in .text behind it. The address of
/// such a table is an operand of the code that uses it, so the scan for pointers into the
/// code made the table a block start, and the block was patched like any other: the first
/// entries became a `jmp` into the trampolines. A real MSVC-built program (the `t32.exe`
/// launcher of Python's distlib) died with a page fault at the first `switch` it ran.
///
/// The fixture has two such switches: one whose table address is in the jump instruction
/// (with a table of byte-sized indices behind the table of addresses), and one that takes
/// the table address from a register, where only the base relocations of the entries say
/// that these words are addresses.
#[test]
fn pe32_jump_tables_in_the_text_are_not_patched() {
    if !common::mingw32_available() {
        eprintln!("SKIP: i686-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let input = build_abs_switch(td.path());
    let output = td.path().join("abs_cov.exe");
    let result = common::rewrite_coverage(&input, &output);
    assert!(result.blocks_instrumented > 100);

    let before = std::fs::read(&input).unwrap();
    let after = std::fs::read(&output).unwrap();
    let ctx = PeContext::parse(&before).unwrap();
    let text = ctx.text.offset as usize..(ctx.text.offset + ctx.text.size) as usize;
    let text_va = ctx.text.va..ctx.text.va + ctx.text.size;

    // The index table of `abs_switch` is a unique byte pattern; the five addresses of its
    // jump table are right in front of it.
    let index = [0u8, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 2, 4, 1, 3, 2];
    let hits: Vec<usize> = before
        .windows(index.len())
        .enumerate()
        .filter(|(_, w)| *w == index)
        .map(|(at, _)| at)
        .collect();
    assert_eq!(hits.len(), 1, "the index table should occur once: {hits:?}");
    let tables = hits[0] - 20..hits[0] + index.len();
    assert!(text.contains(&tables.start) && text.contains(&(tables.end - 1)));
    for entry in before[tables.start..hits[0]].chunks(4) {
        let target = u64::from(u32::from_le_bytes(entry.try_into().unwrap()));
        assert!(
            text_va.contains(&target),
            "{target:#x} is not a code address"
        );
    }
    assert_eq!(
        before[tables.clone()],
        after[tables.clone()],
        "the rewrite changed the jump table or the index table of abs_switch"
    );

    // The table of `abs_switch_reg`: four relocated words in the text, one after the other,
    // that no instruction has as an operand. They are the only such run in the program.
    let relocated: std::collections::BTreeSet<u64> =
        truant::pe::base_relocation_targets(&before, &ctx)
            .into_iter()
            .filter(|va| text_va.contains(va))
            .collect();
    assert!(!relocated.is_empty(), "the fixture has no base relocations");
    let runs: Vec<u64> = relocated
        .iter()
        .copied()
        .filter(|&va| (1..4).all(|k| relocated.contains(&(va + 4 * k))))
        .filter(|&va| !relocated.contains(&(va - 4)))
        .collect();
    let abs_table_va = ctx.text.va + (tables.start as u64 - ctx.text.offset);
    let reg_tables: Vec<u64> = runs.into_iter().filter(|&va| va != abs_table_va).collect();
    assert_eq!(
        reg_tables.len(),
        1,
        "the table of abs_switch_reg: {reg_tables:x?}"
    );
    let at = va_to_file_offset_pe(reg_tables[0], &ctx).unwrap();
    assert_eq!(
        before[at..at + 16],
        after[at..at + 16],
        "the rewrite changed the jump table of abs_switch_reg"
    );
}

#[test]
fn pe32_switches_with_jump_tables_in_the_text_survive_the_rewrite() {
    if !common::require_wine_pe(true) {
        return;
    }
    let td = common::test_dir();
    let input = build_abs_switch(td.path());
    let output = td.path().join("abs_cov.exe");
    let result = common::rewrite_coverage(&input, &output);
    assert!(result.blocks_instrumented > 100);

    let want = common::run_wine_capture(&input, &[]);
    let got = common::run_wine_capture(&output, &[]);
    assert!(
        String::from_utf8_lossy(&want.stdout).contains("checksum="),
        "the original printed no checksum: {}",
        want.describe()
    );
    assert_eq!(
        (want.code, &want.stdout),
        (got.code, &got.stdout),
        "\n--- original: {}\n--- rewritten: {}",
        want.describe(),
        got.describe()
    );
}

/// Rewrite the fixture with coverage and check that it prints and returns what the original
/// does.
fn behaves_like_the_original(fixture: &str, bits: u32) {
    if !common::require_wine_pe(bits == 32) {
        return;
    }
    let td = common::test_dir();
    let input = build(td.path(), fixture, bits);
    let output = td.path().join(format!("switch{bits}_cov.exe"));
    let result = common::rewrite_coverage(&input, &output);
    assert!(result.blocks_instrumented > 100);

    let want = common::run_wine_capture(&input, &[]);
    let got = common::run_wine_capture(&output, &[]);
    assert!(
        String::from_utf8_lossy(&want.stdout).contains("checksum="),
        "the original printed no checksum: {}",
        want.describe()
    );
    assert_eq!(
        (want.code, &want.stdout),
        (got.code, &got.stdout),
        "\n--- original: {}\n--- rewritten: {}",
        want.describe(),
        got.describe()
    );
}

#[test]
fn pe64_switch_with_a_relative_jump_table_survives_the_rewrite() {
    behaves_like_the_original("pe_switch.c", 64);
}

/// 32-bit tables hold absolute addresses, which the scan for pointers into the code has
/// always found: this one passed before jump tables were read, and has to keep passing.
#[test]
fn pe32_switch_with_an_absolute_jump_table_survives_the_rewrite() {
    behaves_like_the_original("pe_switch.c", 32);
}

#[test]
fn pe64_switches_with_rva_jump_tables_survive_the_rewrite() {
    behaves_like_the_original("pe_rva_switch.c", 64);
}

/// A place whose address the code takes is come to with values that are not known: what
/// goes on there (a routine that jumps to the address it is handed, a return to an address
/// that was pushed) may come with the address of another table in the register that the
/// jump behind the place goes through. Such a jump is not resolved by the table that the
/// instructions in front of it name (`indirect_targets_e2e` has the same for ELF).
///
/// The second table of the fixture names a place two bytes into a block that the first
/// table names: no patch lies over it, and the program runs.
#[test]
fn pe64_jump_behind_a_place_whose_address_the_code_takes_has_no_table() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let src = std::fs::read_to_string(common::fixture("pe_dispatch_entered_by_an_address.c"))
        .expect("fixture");
    for by in [&[][..], &["-DBY_RETURN"][..]] {
        let td = common::test_dir();
        let flags = [&["-O1", "-s"], by].concat();
        let input = common::compile_pe_with(td.path(), "taken64", &src, 64, &flags)
            .expect("MinGW compile failed");
        let (ctx, data, result) = find_blocks(&input);
        // `xor %edx, %edx; add $99, %eax; ret`: the block of two bytes, and the place
        // behind it that the second table names.
        let pattern = [0x31u8, 0xD2, 0x83, 0xC0, 0x63, 0xC3];
        let hits: Vec<usize> = data
            .windows(pattern.len())
            .enumerate()
            .filter(|(_, w)| *w == pattern)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(hits.len(), 1, "{by:?}: the block should occur once");
        let hidden = ctx.text.va + (hits[0] as u64 - ctx.text.offset) + 2;
        if let Some(b) = result
            .blocks
            .iter()
            .find(|b| b.va < hidden && hidden < b.va + b.displaced_len as u64)
        {
            panic!(
                "{by:?}: {hidden:#x}, which the second table names, lies inside the patch \
                 window at {:#x}..{:#x}",
                b.va,
                b.va + b.displaced_len as u64
            );
        }
        let facts = result.facts.as_ref().expect("facts");
        assert!(
            facts.is_tainted(hidden),
            "{by:?}: the jump counts as one with a table: {:x?}",
            facts.tainted
        );

        if !common::require_wine_pe(false) {
            continue;
        }
        let output = td.path().join("taken_cov.exe");
        let rewritten = common::rewrite_coverage(&input, &output);
        assert!(rewritten.blocks_instrumented > 0, "{by:?}");
        let want = common::run_wine_capture(&input, &[]);
        let got = common::run_wine_capture(&output, &[]);
        assert!(
            String::from_utf8_lossy(&want.stdout)
                .trim_end()
                .ends_with("10 99 30 99")
                && want.code == Some(0),
            "{by:?}, the original: {}",
            want.describe()
        );
        assert_eq!(
            (want.code, &want.stdout),
            (got.code, &got.stdout),
            "{by:?}\n--- original: {}\n--- rewritten: {}",
            want.describe(),
            got.describe()
        );
    }
}

/// Where the bytes `pattern` lie in the text of the file, as an address. They occur once.
fn place_of(data: &[u8], ctx: &PeContext, pattern: &[u8], what: &str) -> u64 {
    let hits: Vec<usize> = data
        .windows(pattern.len())
        .enumerate()
        .filter(|(_, w)| *w == pattern)
        .map(|(at, _)| at)
        .collect();
    assert_eq!(hits.len(), 1, "{what} should occur once: {hits:?}");
    ctx.text.va + (hits[0] as u64 - ctx.text.offset)
}

/// A table of RVAs is the table of a jump when the jump is made from it on every way to
/// it: the instructions are followed back from the jump, as for the tables of the other
/// compilers. (Every load of an entry in the 64 instructions in front of a jump used to
/// count, and one of them made the jump a jump of known targets.) The switch of the
/// fixture that keeps its table in `.rdata` is resolved, and its function is patched like
/// any other. The one that keeps its tables in the text behind the function has a jump of
/// unknown targets, as before: what the sweep makes of a table in the text may hide the
/// start of a case.
#[test]
fn pe64_rva_table_is_the_table_of_the_jump_that_is_made_from_it() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let (ctx, data, result) = find_blocks(&build(td.path(), "pe_rva_switch.c", 64));
    let facts = result.facts.as_ref().expect("facts");
    // `movl %edx, %eax; andl $7, %eax` and `... andl $15, %eax`, each with the `lea` of
    // the image base behind it: the starts of the two functions.
    let in_rdata = place_of(
        &data,
        &ctx,
        &[0x89, 0xD0, 0x83, 0xE0, 0x07, 0x4C, 0x8D, 0x05],
        "rva_switch",
    );
    let in_text = place_of(
        &data,
        &ctx,
        &[0x89, 0xD0, 0x83, 0xE0, 0x0F, 0x4C, 0x8D, 0x05],
        "rva_switch_text",
    );
    assert!(
        !facts.is_tainted(in_rdata),
        "rva_switch has a jump of unknown targets: {:x?}",
        facts.tainted
    );
    assert!(
        facts.is_tainted(in_text),
        "rva_switch_text counts as resolved: {:x?}",
        facts.tainted
    );
}

/// Two loads of entries from two tables of RVAs that share the `add` and the `jmp`: the
/// compiler has merged the ends of two switches. Only one of the loads stands in front of
/// the jump, and the jump is made from either. It has no table, and the place that the
/// second table names, two bytes into a block that the first names, lies in no patch.
#[test]
fn pe64_jump_that_is_made_from_two_rva_tables_has_no_table() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let input = build(td.path(), "pe_rva_shared_dispatch.c", 64);
    let (ctx, data, result) = find_blocks(&input);
    // `xor %edx, %edx; add $99, %eax; ret`: the block of two bytes and the place behind it.
    let hidden = place_of(
        &data,
        &ctx,
        &[0x31, 0xD2, 0x83, 0xC0, 0x63, 0xC3],
        "the block",
    ) + 2;
    if let Some(b) = result
        .blocks
        .iter()
        .find(|b| b.va < hidden && hidden < b.va + b.displaced_len as u64)
    {
        panic!(
            "{hidden:#x}, which the second table names, lies inside the patch window at \
             {:#x}..{:#x}",
            b.va,
            b.va + b.displaced_len as u64
        );
    }
    let facts = result.facts.as_ref().expect("facts");
    assert!(
        facts.is_tainted(hidden),
        "the jump counts as one with a table: {:x?}",
        facts.tainted
    );

    if !common::require_wine_pe(false) {
        return;
    }
    let output = td.path().join("shared_cov.exe");
    let rewritten = common::rewrite_coverage(&input, &output);
    assert!(rewritten.blocks_instrumented > 0);
    let want = common::run_wine_capture(&input, &[]);
    let got = common::run_wine_capture(&output, &[]);
    assert!(
        String::from_utf8_lossy(&want.stdout)
            .trim_end()
            .ends_with("10 99 30 99")
            && want.code == Some(0),
        "the original: {}",
        want.describe()
    );
    assert_eq!(
        (want.code, &want.stdout),
        (got.code, &got.stdout),
        "\n--- original: {}\n--- rewritten: {}",
        want.describe(),
        got.describe()
    );
}

/// A table of RVAs in the text is data wherever its entry is loaded. The switch of the
/// fixture has two tables behind the function and one `add` and one `jmp` for both: the
/// load of the second stands behind the jump, and its table in front of the other one's.
/// (What was kept clear of began at the table whose load stands in front of the jump, and
/// a patch was written over the first entry of the other.)
#[test]
fn pe64_rva_table_in_the_text_is_not_patched_wherever_it_is_read() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let input = build(td.path(), "pe_rva_table_read_elsewhere.c", 64);
    let (ctx, data, result) = find_blocks(&input);
    // `mov $30, %eax; ret; mov $40, %eax; ret`: the two cases of the second table. Their
    // RVAs, one behind the other, are that table.
    let cases = [0xB8u8, 30, 0, 0, 0, 0xC3, 0xB8, 40, 0, 0, 0, 0xC3];
    let hits: Vec<usize> = data
        .windows(cases.len())
        .enumerate()
        .filter(|(_, w)| *w == cases)
        .map(|(at, _)| at)
        .collect();
    assert_eq!(hits.len(), 1, "the cases should occur once: {hits:?}");
    let first_case = ctx.text.va + (hits[0] as u64 - ctx.text.offset);
    let rva = |va: u64| ((va - ctx.image_base) as u32).to_le_bytes();
    let entries = [rva(first_case), rva(first_case + 6)].concat();
    let tables: Vec<usize> = data
        .windows(entries.len())
        .enumerate()
        .filter(|(_, w)| *w == entries)
        .map(|(at, _)| at)
        .collect();
    assert_eq!(tables.len(), 1, "the table should occur once: {tables:?}");
    let table = ctx.text.va + (tables[0] as u64 - ctx.text.offset);
    assert_eq!(
        data[tables[0]], 0xB8,
        "the table no longer begins with what decodes as one instruction of five bytes"
    );
    if let Some(b) = result
        .blocks
        .iter()
        .find(|b| b.va < table + 16 && table < b.va + b.displaced_len as u64)
    {
        panic!(
            "the patch window at {:#x}..{:#x} overwrites the tables at {table:#x}",
            b.va,
            b.va + b.displaced_len as u64
        );
    }

    if !common::require_wine_pe(false) {
        return;
    }
    let output = td.path().join("elsewhere_cov.exe");
    let rewritten = common::rewrite_coverage(&input, &output);
    assert!(rewritten.blocks_instrumented > 0);
    let want = common::run_wine_capture(&input, &[]);
    let got = common::run_wine_capture(&output, &[]);
    assert!(
        String::from_utf8_lossy(&want.stdout)
            .trim_end()
            .ends_with("10 20 30 40")
            && want.code == Some(0),
        "the original: {}",
        want.describe()
    );
    assert_eq!(
        (want.code, &want.stdout),
        (got.code, &got.stdout),
        "\n--- original: {}\n--- rewritten: {}",
        want.describe(),
        got.describe()
    );
}
