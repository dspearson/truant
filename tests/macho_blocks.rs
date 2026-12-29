//! Basic block discovery in x86-64 Mach-O files.
//!
//! Static-only (no Darwin loader here): synthetic files go through the block builder and the
//! blocks, the reasons for skipping and the facts it reports are checked. The builder is the
//! one shared with ELF (`x86_blocks`); these tests pin what Mach-O feeds it: function starts
//! from `LC_FUNCTION_STARTS`, symbols, code pointers in the data segments, data in the text.

mod common;

use common::*;
use truant::disasm::DisassemblyResult;
use truant::macho::MachOContext;
use truant::macho_disasm::find_basic_blocks_macho;
use truant::rewrite;

/// `xor r32, r32`, two bytes.
const XOR_EAX: [u8; 2] = [0x31, 0xC0];
const XOR_ECX: [u8; 2] = [0x31, 0xC9];
const XOR_EDX: [u8; 2] = [0x31, 0xD2];
const XOR_EBX: [u8; 2] = [0x31, 0xDB];
const RET: u8 = 0xC3;
const INT3: u8 = 0xCC;

/// An executable with `code` as its `__text`.
fn exe(code: &[u8]) -> MachoBuilder {
    MachoBuilder::exe_x86_64().text_bytes(code)
}

/// Run the block builder on a built file.
fn analyse(built: &Built) -> (MachOContext, DisassemblyResult) {
    let ctx = MachOContext::parse(&built.bytes).expect("the synthetic file parses");
    let result = find_basic_blocks_macho(&ctx, &built.bytes, &None).expect("block detection");
    (ctx, result)
}

fn block_vas(result: &DisassemblyResult) -> Vec<u64> {
    result.blocks.iter().map(|b| b.va).collect()
}

fn skip_reason(result: &DisassemblyResult, va: u64) -> Option<String> {
    result
        .skipped
        .iter()
        .find(|(v, _)| *v == va)
        .map(|(_, reason)| format!("{reason:?}"))
}

/// Concatenate byte runs.
fn code(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

#[test]
fn the_start_of_a_function_is_not_cut_by_the_block_before_it() {
    // Three two-byte instructions make a block of six bytes. The linker lists the second
    // as a function start (a callee reached through a pointer, say), though nothing in the
    // code branches to it and no symbol names it.
    let text = code(&[&XOR_EAX, &XOR_ECX, &XOR_EDX, &XOR_EBX, &[RET]]);
    let mut b = exe(&text);
    let t = b.text_va();
    b.function_starts = Some(vec![t, t + 2]);
    let built = b.symbol("_main", t).build();
    let (_, result) = analyse(&built);

    // A patch at the first block would overwrite the function start at +2: the block
    // ends there, and is too short to patch.
    assert_eq!(block_vas(&result), vec![t + 2]);
    let facts = result.facts.expect("facts");
    assert!(facts.function_starts.contains(&(t + 2)));
    assert!(facts.entries.contains(&(t + 2)));
}

#[test]
fn an_entry_in_the_middle_of_an_instruction_blocks_the_patch() {
    // The function start at +2 falls inside the five bytes of `mov eax, 1`: the patch would
    // cut it, and a block of one instruction is all there is.
    let text = code(&[&[0xB8, 1, 0, 0, 0], &XOR_EAX, &XOR_ECX, &[RET]]);
    let mut b = exe(&text);
    let t = b.text_va();
    b.function_starts = Some(vec![t, t + 2]);
    let built = b.symbol("_main", t).build();
    let (_, result) = analyse(&built);

    assert_eq!(skip_reason(&result, t).as_deref(), Some("InteriorTarget"));
    assert!(!block_vas(&result).contains(&t));
}

#[test]
fn a_stripped_binary_still_has_its_function_starts() {
    // No symbols at all, only LC_FUNCTION_STARTS.
    let text = code(&[&XOR_EAX, &XOR_ECX, &XOR_EDX, &XOR_EBX, &[RET]]);
    let mut b = exe(&text);
    let t = b.text_va();
    b.function_starts = Some(vec![t, t + 2]);
    let built = b.build();
    let (_, result) = analyse(&built);
    assert_eq!(block_vas(&result), vec![t + 2]);
}

#[test]
fn code_after_undecodable_bytes_is_found_again() {
    // 0x06 does not decode in 64-bit mode. The code behind it is labelled by a symbol, and
    // the sweep used to stop for good at the first byte it could not decode.
    let first = [0xB8, 1, 0, 0, 0, RET]; // mov eax, 1 ; ret
    let second = [0xB9, 2, 0, 0, 0, RET]; // mov ecx, 2 ; ret
    let text = code(&[&first, &[0x06, INT3], &second]);
    let b = exe(&text);
    let t = b.text_va();
    let built = b.symbol("_main", t).symbol("_second", t + 8).build();
    let (_, result) = analyse(&built);

    assert_eq!(block_vas(&result), vec![t, t + 8]);
    assert_eq!(skip_reason(&result, t + 6).as_deref(), Some("Undecodable"));
}

/// What stands right behind an instruction that only traps may be data that goes with the
/// trap: it is patched only if something is known to enter it, in a Mach-O file as in
/// the others.
#[test]
fn what_stands_behind_a_trap_is_patched_only_if_something_enters_it() {
    let first = [0xB8, 1, 0, 0, 0, 0x0F, 0x0B]; // mov eax, 1 ; ud2
    let second = [0xB9, 2, 0, 0, 0, RET]; // mov ecx, 2 ; ret
    let text = code(&[&first, &second]);
    let b = exe(&text);
    let t = b.text_va();
    let built = b.symbol("_main", t).build();
    let (_, result) = analyse(&built);
    assert_eq!(block_vas(&result), vec![t]);
    assert_eq!(result.behind_traps, 1);

    // A symbol says that code begins there.
    let built = exe(&text)
        .symbol("_main", t)
        .symbol("_second", t + 7)
        .build();
    let (_, result) = analyse(&built);
    assert_eq!(block_vas(&result), vec![t, t + 7]);
    assert_eq!(result.behind_traps, 0);
}

/// A byte behind a trap that decodes as a `nop` is no padding for certain, and what follows
/// it is patched only if something names it.
#[test]
fn what_follows_a_nop_behind_a_trap_is_patched_only_if_something_names_it() {
    let first = [0xB8, 1, 0, 0, 0, 0x0F, 0x0B, 0x90]; // mov eax, 1 ; ud2 ; nop
    let second = [0xB9, 2, 0, 0, 0, RET]; // mov ecx, 2 ; ret
    let text = code(&[&first, &second]);
    let b = exe(&text);
    let t = b.text_va();
    let built = b.symbol("_main", t).build();
    let (_, result) = analyse(&built);
    assert_eq!(block_vas(&result), vec![t]);
    assert_eq!(result.behind_traps, 2);

    let built = exe(&text)
        .symbol("_main", t)
        .symbol("_second", t + 8)
        .build();
    let (_, result) = analyse(&built);
    assert_eq!(block_vas(&result), vec![t, t + 8]);
    assert_eq!(result.behind_traps, 1);
}

#[test]
fn a_function_with_an_unknown_indirect_jump_only_gets_single_instruction_windows() {
    // `jmp rax` with no table in sight: it can land anywhere in the function, including
    // inside a five-byte patch. The second function is outside the doubt.
    let tainted = code(&[&XOR_EAX, &XOR_ECX, &XOR_EDX, &[0xFF, 0xE0]]); // ... ; jmp rax
    let clean = [0xB8, 1, 0, 0, 0, RET];
    let text = code(&[&tainted, &clean]);
    let mut b = exe(&text);
    let t = b.text_va();
    b.function_starts = Some(vec![t, t + 8]);
    let built = b.symbol("_f", t).symbol("_g", t + 8).build();
    let (_, result) = analyse(&built);

    assert_eq!(
        skip_reason(&result, t).as_deref(),
        Some("UnresolvedIndirectJump")
    );
    assert_eq!(block_vas(&result), vec![t + 8]);
    let facts = result.facts.expect("facts");
    assert_eq!(facts.tainted, vec![(t, t + 8)]);
    assert!(facts.is_tainted(t + 2));
    assert!(!facts.is_tainted(t + 8));
}

#[test]
fn a_code_pointer_in_the_data_is_an_entry_point() {
    // A function pointer to the second instruction of a block, in `__DATA,__const`.
    let text = code(&[&XOR_EAX, &XOR_ECX, &XOR_EDX, &[RET]]);
    let mut b = exe(&text).with_data();
    let t = b.text_va();
    b.data_sections = vec![DataSection {
        name: "__const".into(),
        segname: "__DATA".into(),
        flags: 0,
        content: (t + 2).to_le_bytes().to_vec(),
    }];
    let built = b.symbol("_main", t).build();
    let (_, result) = analyse(&built);

    assert_eq!(block_vas(&result), vec![t + 2]);
}

#[test]
fn the_target_of_a_chained_rebase_in_the_data_is_an_entry_point() {
    // Under chained fixups a pointer is stored with the chain in its upper bits; its
    // target is in the low 36 bits (here as an offset from the image base, format 6).
    let text = code(&[&XOR_EAX, &XOR_ECX, &XOR_EDX, &[RET]]);
    let mut b = exe(&text).with_data().chained();
    let t = b.text_va();
    let target_offset = t + 2 - b.base;
    let pointer = target_offset | (1 << 51); // next = 1 (in 4-byte strides), bind = 0
    b.data_sections = vec![DataSection {
        name: "__const".into(),
        segname: "__DATA".into(),
        flags: 0,
        content: pointer.to_le_bytes().to_vec(),
    }];
    let built = b.symbol("_main", t).build();
    let (_, result) = analyse(&built);

    assert_eq!(block_vas(&result), vec![t + 2]);
}

#[test]
fn an_address_taken_with_lea_is_an_entry_point() {
    // `lea rax, [rip + disp]` takes the address of the second instruction of the next
    // function (at +0x10): a function pointer or a computed-goto label.
    let lea_disp: u32 = 0x12 - 7; // rip is at +7 after the 7-byte lea
    let mut text = vec![0x48, 0x8D, 0x05];
    text.extend_from_slice(&lea_disp.to_le_bytes());
    text.push(RET);
    text.resize(0x10, INT3);
    text.extend_from_slice(&code(&[&XOR_EAX, &XOR_ECX, &XOR_EDX, &[RET]]));
    let b = exe(&text);
    let t = b.text_va();
    let built = b.symbol("_main", t).symbol("_next", t + 0x10).build();
    let (_, result) = analyse(&built);

    // The next function's block ends at the label, and a block that starts at it fits.
    assert!(!block_vas(&result).contains(&(t + 0x10)));
    assert!(block_vas(&result).contains(&(t + 0x12)));
}

/// A place whose address the code takes is come to with values that are not known: what
/// goes on there may have put the address of another table into the register that the
/// jump behind the place goes through (`indirect_targets_e2e` tells the story and runs
/// such a program). The jump is not resolved by the table that stands in front of it, and
/// its function is patched an instruction at a time.
#[test]
fn a_jump_behind_a_place_whose_address_the_code_takes_has_no_table() {
    // _route:    lea table_a(%rip), %rdx ; xor %eax, %eax ; test %rsi, %rsi ; jne other
    // dispatch:  movslq (%rdx,%rdi,4), %rcx ; add %rdx, %rcx ; jmp *%rcx
    // a0:        mov $10, %eax ; ret
    // a1:        xor %edx, %edx
    // hidden:    add $99, %eax ; ret               (the second table names this)
    // b0:        mov $30, %eax ; ret
    // other:     lea table_b(%rip), %rdx
    //            lea dispatch(%rip), %r8           (or seven bytes that take nothing)
    //            push %r8 ; ret
    const DISPATCH: u64 = 14;
    const A0: u64 = 23;
    const A1: u64 = 29;
    const HIDDEN: u64 = 31;
    const B0: u64 = 35;
    const OTHER: u64 = 41;
    const END: u64 = 58;
    // The function at `t` with its tables at `tables` and sixteen bytes behind that.
    let function = |t: u64, tables: u64, takes: bool| {
        let rel = |to: u64, next: u64| ((to as i64 - (t + next) as i64) as i32).to_le_bytes();
        let take = if takes {
            code(&[&[0x4C, 0x8D, 0x05], &rel(t + DISPATCH, 55)])
        } else {
            vec![0x0F, 0x1F, 0x80, 0, 0, 0, 0]
        };
        let text = code(&[
            &[0x48, 0x8D, 0x15],
            &rel(tables, 7),
            &XOR_EAX,
            &[0x48, 0x85, 0xF6],
            &[0x75, (OTHER - DISPATCH) as u8],
            &[0x48, 0x63, 0x0C, 0xBA],
            &[0x48, 0x01, 0xD1],
            &[0xFF, 0xE1],
            &[0xB8, 10, 0, 0, 0, RET],
            &XOR_EDX,
            &[0x83, 0xC0, 99, RET],
            &[0xB8, 30, 0, 0, 0, RET],
            &[0x48, 0x8D, 0x15],
            &rel(tables + 16, 48),
            &take,
            &[0x41, 0x50, RET],
        ]);
        assert_eq!(text.len() as u64, END);
        text
    };
    // Two tables of offsets from themselves, with a word between that ends the first.
    let tables_at = |t: u64, tables: u64| {
        let entry = |to: u64, table: u64| ((t + to) as i64 - table as i64) as i32;
        let (a, b) = (tables, tables + 16);
        [
            entry(A0, a),
            entry(A1, a),
            0,
            0,
            entry(B0, b),
            entry(HIDDEN, b),
            0,
            0,
        ]
        .iter()
        .flat_map(|e| e.to_le_bytes())
        .collect::<Vec<u8>>()
    };
    let build = |text: &[u8], content: Vec<u8>| {
        let mut b = exe(text).with_data();
        let t = b.text_va();
        b.function_starts = Some(vec![t]);
        b.data_sections = vec![DataSection {
            name: "__const".into(),
            segname: "__DATA".into(),
            flags: 0,
            content,
        }];
        (t, b.symbol("_route", t).build())
    };
    // (Where the text and the data lie is known from a first build.)
    let (t, first) = build(&vec![0x90; END as usize], vec![0; 32]);
    let tables = first.base + first.data_off as u64;
    let over_hidden = |result: &DisassemblyResult| {
        result
            .blocks
            .iter()
            .any(|b| b.va < t + HIDDEN && t + HIDDEN < b.va + b.displaced_len as u64)
    };

    let (_, built) = build(&function(t, tables, true), tables_at(t, tables));
    let (_, result) = analyse(&built);
    let facts = result.facts.as_ref().expect("facts");
    assert!(facts.is_tainted(t + A1), "{:x?}", facts.tainted);
    assert!(!over_hidden(&result), "{:x?}", block_vas(&result));

    // Where nothing takes the address, the table in front of the jump is the one that
    // the jump is made from: its cases are known, and the function is like any other.
    let (_, built) = build(&function(t, tables, false), tables_at(t, tables));
    let (_, result) = analyse(&built);
    let facts = result.facts.as_ref().expect("facts");
    assert!(facts.tainted.is_empty(), "{:x?}", facts.tainted);
    assert!(facts.entries.contains(&(t + A0)) && facts.entries.contains(&(t + A1)));
    assert!(block_vas(&result).contains(&(t + A1)));
}

#[test]
fn absolute_addresses_in_the_code_count_only_when_the_image_is_not_position_independent() {
    // `movabs rax, imm64` whose immediate is the address of the second instruction of the
    // next function. Meaningful only without MH_PIE (the image is not slid).
    let build = |pie: bool| {
        let probe = exe(&[RET]);
        let t = probe.text_va();
        let mut text = vec![0x48, 0xB8];
        text.extend_from_slice(&(t + 0x12).to_le_bytes());
        text.push(RET);
        text.resize(0x10, INT3);
        text.extend_from_slice(&code(&[&XOR_EAX, &XOR_ECX, &XOR_EDX, &[RET]]));
        let mut b = exe(&text);
        if !pie {
            b.flags &= !0x0020_0000;
        }
        let built = b.symbol("_main", t).symbol("_next", t + 0x10).build();
        (t, built)
    };

    // Position independent: the immediate is just a number.
    let (t, built) = build(true);
    let (_, result) = analyse(&built);
    assert!(block_vas(&result).contains(&(t + 0x10)));
    // Not position independent: the code may jump to it.
    let (t, built) = build(false);
    let (_, result) = analyse(&built);
    assert!(!block_vas(&result).contains(&(t + 0x10)));
    assert!(block_vas(&result).contains(&(t + 0x12)));
}

/// A table of constants in the text that the file does not list as data in code (what
/// hand-written code is assembled to): the function reads it through its address, and
/// nothing is patched from there to the next function.
#[test]
fn what_the_code_reads_through_an_address_is_never_patched() {
    // lea rdx, [rip + 5]; mov rax, [rdx + rdi*8]; ret; the table: bytes that decode as
    // `mov eax, 0xa000000` and more, the last of which ends where the table does (the
    // function behind it is decoded as it is).
    let function = [0x48, 0x8D, 0x15, 5, 0, 0, 0, 0x48, 0x8B, 0x04, 0xFA, RET];
    let table = [
        0xB8, 0, 0, 0, 0x0A, 0, 0, 0, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x90,
    ];
    let second = [0xB9, 2, 0, 0, 0, RET]; // mov ecx, 2 ; ret
    let text = code(&[&function, &table, &second]);
    let b = exe(&text);
    let t = b.text_va();
    let (at_table, at_second) = (
        t + function.len() as u64,
        t + (function.len() + table.len()) as u64,
    );
    let built = b.symbol("_main", t).symbol("_second", at_second).build();
    let (_, result) = analyse(&built);
    for block in &result.blocks {
        let end = block.va + block.displaced_len as u64;
        assert!(
            end <= at_table || block.va >= at_second,
            "the window at {:#x}..{end:#x} overwrites the table at {at_table:#x}",
            block.va
        );
    }
    assert_eq!(block_vas(&result), vec![t, at_second]);
}

#[test]
fn data_in_the_text_is_never_patched() {
    // LC_DATA_IN_CODE marks 0x20 bytes at +0x40 as data. A symbol inside it (a table label)
    // makes the data a candidate block, whose bytes decode as instructions.
    let b = MachoBuilder::exe_x86_64();
    let t = b.text_va();
    let base = b.base;
    let mut built = b
        .symbol("_main", t)
        .symbol("_table", t + 0x40)
        .symbol("_after", t + 0x80)
        .build();
    let (off, size) = built.blobs["data_in_code"];
    assert!(size >= 16);
    let entry_offset = (t + 0x40 - base) as u32;
    built.bytes[off..off + 4].copy_from_slice(&entry_offset.to_le_bytes());
    built.bytes[off + 4..off + 6].copy_from_slice(&0x20u16.to_le_bytes());
    built.bytes[off + 6..off + 8].copy_from_slice(&1u16.to_le_bytes());
    built.bytes[off + 8..off + 16].fill(0);
    let (_, result) = analyse(&built);

    assert_eq!(block_vas(&result), vec![t, t + 0x80]);
    assert!(result.facts.expect("facts").entries.contains(&(t + 0x40)));
}

#[test]
fn the_module_filter_ends_a_function_at_the_next_one() {
    // Symbols have no size. The filter used to take a fixed 64 KiB after the symbol, which
    // pulled in the functions behind it.
    let b = MachoBuilder::exe_x86_64();
    let t = b.text_va();
    let built = b
        .symbol("_main", t)
        .symbol("_helper", t + 0x40)
        .symbol("_other", t + 0x80)
        .build();
    let ctx = MachOContext::parse(&built.bytes).expect("parses");
    let result = find_basic_blocks_macho(&ctx, &built.bytes, &Some(vec!["_helper".to_string()]))
        .expect("block detection");
    assert_eq!(block_vas(&result), vec![t + 0x40]);

    // Names that match nothing are an error, not an empty result.
    let error = find_basic_blocks_macho(&ctx, &built.bytes, &Some(vec!["_nothing".to_string()]));
    assert!(error.is_err());
}

/// The same for an arm64 file, whose blocks the AArch64 block finder finds. It had a filter
/// of its own that still took 64 KiB after every symbol it matched.
#[cfg(feature = "aarch64")]
#[test]
fn the_module_filter_ends_an_arm64_function_at_the_next_one() {
    // Three functions of three instructions each: nop, nop, ret.
    let text: Vec<u8> = [0xD503_201Fu32, 0xD503_201F, 0xD65F_03C0]
        .repeat(3)
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let b = MachoBuilder::exe_arm64().text_bytes(&text);
    let t = b.text_va();
    let built = b
        .symbol("_main", t)
        .symbol("_helper", t + 12)
        .symbol("_other", t + 24)
        .build();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let blocks = |names: Option<&[&str]>| {
        let mut config = coverage_config(&input, &output);
        config.instrument_modules = names.map(|n| n.iter().map(|s| s.to_string()).collect());
        rewrite(&config)
            .map(|result| result.blocks_instrumented)
            .map_err(|e| format!("{e:#}"))
    };

    let all = blocks(None).expect("rewrite");
    let one = blocks(Some(&["_other"])).expect("the last function");
    assert!(one > 0);
    assert_eq!(all, 3 * one, "three equal functions");
    assert_eq!(blocks(Some(&["_helper"])).expect("the middle one"), one);
    assert_eq!(blocks(Some(&["_main"])).expect("the first one"), one);
    assert_eq!(blocks(Some(&["_main", "_other"])).expect("two"), 2 * one);

    let error = blocks(Some(&["_nothing"])).expect_err("no such function");
    assert!(error.contains("matched 0 symbols"), "{error}");
}

#[test]
fn a_hook_in_the_middle_of_an_instruction_is_refused() {
    // The block builder's facts are what tell the hook planner where instructions start.
    let text = code(&[&[0xB8, 1, 0, 0, 0], &XOR_EAX, &XOR_ECX, &XOR_EDX, &[RET]]);
    let b = exe(&text);
    let t = b.text_va();
    let built = b.symbol("_main", t).build();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();

    let hook = |target: u64| {
        write_hooks(
            dir.path(),
            "hook",
            &format!(
                "[[hook]]\ntarget = \"0x{target:x}\"\nmode = \"pre\"\nshellcode = [0x90, 0xC3]\n"
            ),
        )
    };
    let mut config = coverage_config(&input, &output);

    config.hooks = Some(hook(t + 1)); // inside the mov
    let error = rewrite(&config).expect_err("a hook inside an instruction");
    assert!(
        format!("{error:#}").contains("not at the start of an instruction"),
        "{error:#}"
    );
    assert!(!output.exists());

    // At a boundary the same hook is fine.
    config.hooks = Some(hook(t + 5));
    let result = rewrite(&config).expect("a hook at a boundary");
    assert_eq!(result.hooks_applied, 1);
}

#[test]
fn a_hook_that_overwrites_a_function_start_is_refused() {
    let text = code(&[&XOR_EAX, &XOR_ECX, &XOR_EDX, &XOR_EBX, &[RET]]);
    let mut b = exe(&text);
    let t = b.text_va();
    b.function_starts = Some(vec![t, t + 4]);
    let built = b.symbol("_main", t).build();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let hooks = write_hooks(
        dir.path(),
        "hook",
        &format!("[[hook]]\ntarget = \"0x{t:x}\"\nmode = \"pre\"\nshellcode = [0x90, 0xC3]\n"),
    );
    let mut config = coverage_config(&input, &output);
    config.hooks = Some(hooks);
    let error = rewrite(&config).expect_err("the hook window covers a function start");
    assert!(
        format!("{error:#}").contains("other code branches to"),
        "{error:#}"
    );
}

/// The patch of a hook is put where its user says. One that would take in an instruction
/// which only traps is refused when that instruction runs once the first one of the patch
/// does. The padding behind a function that is shorter than the patch is not such a one.
#[test]
fn a_hook_that_would_carry_off_a_trap_is_refused() {
    // xor eax, eax ; ud2 ; nop ; ret -- and a function of one byte with its padding.
    let first = [0x31, 0xC0, 0x0F, 0x0B, 0x90, RET];
    let second = [RET, INT3, INT3, INT3, INT3];
    let text = code(&[&first, &second, &XOR_EAX, &XOR_ECX, &XOR_EDX, &[RET]]);
    let mut b = exe(&text);
    let t = b.text_va();
    b.function_starts = Some(vec![t, t + 6, t + 11]);
    let built = b.symbol("_main", t).build();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let hook = |target: u64| {
        write_hooks(
            dir.path(),
            "hook",
            &format!(
                "[[hook]]\ntarget = \"0x{target:x}\"\nmode = \"pre\"\nshellcode = [0x90, 0xC3]\n"
            ),
        )
    };
    let mut config = coverage_config(&input, &output);

    config.hooks = Some(hook(t));
    let error = rewrite(&config).expect_err("the hook window takes in the ud2");
    assert!(format!("{error:#}").contains("only traps"), "{error:#}");
    assert!(!output.exists());

    // The return runs, and the padding behind it never does.
    config.hooks = Some(hook(t + 6));
    let result = rewrite(&config).expect("a hook on a function of one byte");
    assert_eq!(result.hooks_applied, 1);
}

/// The bytes of x86 code are not words of AArch64 code: `mov eax, 1` begins with four bytes
/// that would be a `udf` there, and takes a hook like any other instruction.
#[test]
fn a_hook_on_x86_code_is_not_judged_by_the_words_of_another_machine() {
    let text = code(&[&[0xB8, 1, 0, 0, 0], &XOR_ECX, &XOR_EDX, &[RET]]);
    let b = exe(&text);
    let t = b.text_va();
    let built = b.symbol("_main", t).build();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let mut config = coverage_config(&input, &output);
    config.hooks = Some(write_hooks(
        dir.path(),
        "hook",
        &format!("[[hook]]\ntarget = \"0x{t:x}\"\nmode = \"pre\"\nshellcode = [0x90, 0xC3]\n"),
    ));
    let result = rewrite(&config).expect("a hook on a mov");
    assert_eq!(result.hooks_applied, 1);
}

/// The jump table of a `switch` in an arm64 program: the compiler puts it right behind the
/// function and lists it in `LC_DATA_IN_CODE`. The AArch64 block finder did not read that
/// table (the x86-64 one does), so the first entry, which follows the `ret` and so looks
/// like the start of a block, was overwritten with a branch.
#[cfg(feature = "aarch64")]
#[test]
fn a_jump_table_in_the_text_of_an_arm64_file_is_never_patched() {
    const NOP: u32 = 0xD503_201F;
    const RET: u32 = 0xD65F_03C0;
    // _main: nop; nop; ret        the table: four entries        _next: nop; nop; ret
    // The entries are distances as a compiler writes them; three of the four decode as
    // instructions (`udf` with a small number, and a `b`).
    let table = [0x0000_0010u32, 0x0000_0024, 0xFFFF_FFF0, 0x1400_0003];
    let words: Vec<u32> = [NOP, NOP, RET]
        .into_iter()
        .chain(table)
        .chain([NOP, NOP, RET])
        .collect();
    let text: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let b = MachoBuilder::exe_arm64().text_bytes(&text);
    let (t, base) = (b.text_va(), b.base);
    let mut built = b.symbol("_main", t).symbol("_next", t + 28).build();
    let (off, size) = built.blobs["data_in_code"];
    assert!(size >= 16);
    built.bytes[off..off + 4].copy_from_slice(&((t + 12 - base) as u32).to_le_bytes());
    built.bytes[off + 4..off + 6].copy_from_slice(&16u16.to_le_bytes());
    built.bytes[off + 6..off + 8].copy_from_slice(&4u16.to_le_bytes()); // DICE_KIND_JUMP_TABLE32
    built.bytes[off + 8..off + 16].fill(0);

    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let result = rewrite(&coverage_config(&input, &output)).expect("rewrite");
    let out = std::fs::read(&output).unwrap();
    let text_off = built.text_off;
    let word = |bytes: &[u8], i: usize| {
        u32::from_le_bytes(
            bytes[text_off + 4 * i..text_off + 4 * i + 4]
                .try_into()
                .unwrap(),
        )
    };
    for (i, &entry) in words.iter().enumerate().take(7).skip(3) {
        assert_eq!(
            word(&out, i),
            entry,
            "entry {} of the jump table was overwritten",
            i - 3
        );
    }
    // The functions on both sides are instrumented.
    assert_ne!(word(&out, 0), NOP, "_main");
    assert_ne!(word(&out, 7), NOP, "_next");
    assert_eq!(result.blocks_instrumented, 2);
}

/// The table of trampolines of libffi in an arm64 file: a page of them, every one the same
/// four instructions, which libffi maps again at other addresses for its closures (with
/// `vm_remap`). A branch to the added code would go somewhere else in the second mapping,
/// so the page is left as it is. `trampoline_table_e2e` tells the whole story and runs a
/// program with such a table on Linux.
#[cfg(feature = "aarch64")]
#[test]
fn the_trampoline_table_of_libffi_in_an_arm64_file_is_left_as_it_is() {
    const NOP: u32 = 0xD503_201F;
    const RET: u32 = 0xD65F_03C0;
    // adr x16, . - 16384; ldp x17, x16, [x16]; br x16; nop
    const TRAMPOLINE: [u32; 4] = [0x10FE_0010, 0xA940_4211, 0xD61F_0200, NOP];
    const TABLE_WORDS: usize = 0x4000 / 4;

    // _main: nop; nop; ret; padding up to the next page        the table        _next
    let t = MachoBuilder::exe_arm64().text_bytes(&[]).text_va();
    let before_table = ((0x1000 - t % 0x1000) % 0x1000) as usize / 4;
    let before_table = if before_table < 3 {
        before_table + 0x400
    } else {
        before_table
    };
    let mut words = vec![NOP, NOP, RET];
    words.resize(before_table, NOP);
    words.extend(TRAMPOLINE.iter().cycle().take(TABLE_WORDS));
    words.extend([NOP, NOP, RET]);
    let text: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let b = MachoBuilder::exe_arm64().text_bytes(&text);
    assert_eq!(b.text_va(), t, "the text moved with its length");
    let table = t + 4 * before_table as u64;
    let next = table + 0x4000;
    let built = b
        .symbol("_main", t)
        .symbol("_ffi_closure_trampoline_table_page", table)
        .symbol("_next", next)
        .build();

    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    rewrite(&coverage_config(&input, &output)).expect("rewrite");
    let out = std::fs::read(&output).unwrap();
    let text_off = built.text_off;
    let word = |bytes: &[u8], i: usize| {
        u32::from_le_bytes(
            bytes[text_off + 4 * i..text_off + 4 * i + 4]
                .try_into()
                .unwrap(),
        )
    };
    let changed = (before_table..before_table + TABLE_WORDS)
        .filter(|&i| word(&out, i) != word(&built.bytes, i))
        .count();
    assert_eq!(changed, 0, "words of the table were overwritten");
    // The functions on both sides are instrumented.
    assert_ne!(word(&out, 0), NOP, "_main");
    assert_ne!(word(&out, before_table + TABLE_WORDS), NOP, "_next");
}

/// A constant that the code reads out of one of its own instructions, as the builtins of
/// V8 do (`constants_in_code_e2e` tells the story and runs such code on Linux and under
/// Wine): the instruction that holds it gets no patch.
#[test]
fn an_instruction_whose_operand_the_code_reads_is_not_patched() {
    // _main:  movabs $0x7800000012345678, %rax
    //         add %rdi, %rax
    //         mov <where>(%rip), %rdx
    //         add %rdx, %rax
    //         ret
    let function = |displacement: i32| {
        code(&[
            &[0x48, 0xB8, 0x78, 0x56, 0x34, 0x12, 0x00, 0x00, 0x00, 0x78],
            &[0x48, 0x01, 0xF8],
            &[0x48, 0x8B, 0x15],
            &displacement.to_le_bytes(),
            &[0x48, 0x01, 0xD0],
            &[RET],
        ])
    };
    // The load ends 20 bytes into the function, and the constant begins at its third byte.
    let b = exe(&function(2 - 20));
    let t = b.text_va();
    let (_, result) = analyse(&b.symbol("_main", t).build());
    assert!(
        !block_vas(&result).contains(&t),
        "{:x?}",
        block_vas(&result)
    );
    assert_eq!(result.facts.expect("facts").read_as_data, [(t + 2, t + 10)]);

    // The same function reading something outside the text: its first instruction is the
    // start of a block like any other.
    let b = exe(&function(0x10_0000));
    let t = b.text_va();
    let (_, result) = analyse(&b.symbol("_main", t).build());
    assert!(block_vas(&result).contains(&t), "{:x?}", block_vas(&result));
    assert!(result.facts.expect("facts").read_as_data.is_empty());
}

/// `mov $1, %eax`: long enough for a patch.
const MOV_EAX_1: [u8; 5] = [0xB8, 0x01, 0x00, 0x00, 0x00];

/// A .NET program compiled ahead of time says what it is by a symbol that a debugger finds
/// its runtime by, and that runtime knows a fault by its address (`dotnet_runtime_e2e` tells
/// the story): no instruction that can fault is moved, as in a Go program. In the code of
/// such a runtime R14 is a register like the others, and the frame pointer holds a frame
/// in every function as the runtime is built for macOS.
#[test]
fn an_instruction_that_can_fault_stays_where_it_is_in_a_dotnet_program_compiled_ahead() {
    // _main: a store; mov $1, %eax; ret. With each store, whether it can fault.
    let stores: [(&str, &[u8], bool); 3] = [
        ("mov %rsi, (%rdi)", &[0x48, 0x89, 0x37], true),
        ("mov %rsi, (%r14)", &[0x49, 0x89, 0x36], true),
        ("mov %rsi, 8(%rbp)", &[0x48, 0x89, 0x75, 0x08], false),
    ];
    for (what, store, can_fault) in stores {
        let function = code(&[store, &MOV_EAX_1, &[RET]]);
        let b = exe(&function);
        let t = b.text_va();
        let (_, result) = analyse(&b.symbol("_main", t).build());
        assert_eq!(block_vas(&result), [t], "{what}");

        let behind = t + store.len() as u64;
        for (told_by, ahead) in [
            ("_DotNetRuntimeDebugHeader", true),
            // A symbol that only resembles it says nothing.
            ("_DotNetRuntimeDebugHeaders", false),
        ] {
            let built = exe(&function).symbol("_main", t).symbol(told_by, t).build();
            assert_eq!(
                truant::detect::is_dotnet_compiled_ahead(&built.bytes),
                ahead,
                "{told_by}"
            );
            let (_, result) = analyse(&built);
            let patch = if ahead && can_fault { behind } else { t };
            assert_eq!(block_vas(&result), [patch], "{what}, {told_by}");
        }
    }
}

/// A Go program says what it is by the header of its build information, which lies in its
/// data. In its code for x86-64 R14 holds the running goroutine, from Go 1.18 on, which
/// the header tells; the frame pointer may hold anything in a routine written in
/// assembly.
#[test]
fn what_stays_in_a_go_program_depends_on_what_its_registers_hold() {
    const THROUGH_R14: [u8; 3] = [0x49, 0x89, 0x36]; // mov %rsi, (%r14)
    const THROUGH_RBP: [u8; 4] = [0x48, 0x89, 0x75, 0x08]; // mov %rsi, 8(%rbp)
    // The header as the linker writes it from Go 1.18 on, as it wrote it before, and the
    // marker as a program has it that looks for such headers.
    const GO_1_18: &[u8; 16] = b"\xff Go buildinf:\x08\x02";
    const GO_1_13: &[u8; 16] = b"\xff Go buildinf:\x08\x00";
    const NO_HEADER: &[u8; 16] = b"\xff Go buildinf:\0\0";
    // How far into `store; mov $1, %eax; ret` the patch is.
    let patch = |store: &[u8], header: &[u8]| {
        let function = code(&[store, &MOV_EAX_1, &[RET]]);
        let mut b = exe(&function).with_data();
        let t = b.text_va();
        b.data_sections = vec![DataSection {
            name: "__go_buildinfo".into(),
            segname: "__DATA".into(),
            flags: 0,
            content: header.to_vec(),
        }];
        let (_, result) = analyse(&b.symbol("_main", t).build());
        block_vas(&result).first().map(|va| va - t)
    };
    assert_eq!(patch(&THROUGH_R14, GO_1_18), Some(0));
    assert_eq!(patch(&THROUGH_R14, GO_1_13), Some(3));
    assert_eq!(patch(&THROUGH_R14, NO_HEADER), Some(0));
    assert_eq!(patch(&THROUGH_RBP, GO_1_18), Some(4));
    assert_eq!(patch(&THROUGH_RBP, GO_1_13), Some(4));
    assert_eq!(patch(&THROUGH_RBP, NO_HEADER), Some(0));
}
