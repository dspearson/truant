//! The builtins of V8 in files that cannot be run here: what the block finders and the
//! rewrite make of a blob in a Mach-O file and in a file for AArch64. What the builtins
//! are, why V8 runs them somewhere else, and what a patch in them does there is told in
//! `v8_builtins_e2e`, which runs programs with such a blob on Linux and under Wine.
//!
//! It matters most where nothing was run: on AArch64 a call reaches 128 MiB, so V8 has
//! little room to keep its code range near the builtins, and in the build of Node for
//! macOS on Apple silicon a rewrite put 20,503 patches into them.
//!
//! Static-only: the files are made here and looked at.

#[cfg(feature = "aarch64")]
mod aarch64_common;
mod common;

use common::*;
use truant::macho::MachOContext;
use truant::macho_disasm::find_basic_blocks_macho;

/// A blob as V8 lays one out.
struct Blob {
    /// The code of the builtins: each aligned, and with padding of 0xCC behind it, one
    /// byte at least.
    code: Vec<u8>,
    /// The data: three hashes, a table of where each builtin lies in the code and how
    /// long it is, what the builtins need beside their code, and behind all of it the
    /// size of the code and the size of the data.
    data: Vec<u8>,
    /// Where each builtin begins in the code.
    starts: Vec<usize>,
}

fn blob(builtins: &[Vec<u8>], align: usize) -> Blob {
    let (mut code, mut table, mut starts) = (Vec::new(), Vec::new(), Vec::new());
    for builtin in builtins {
        starts.push(code.len());
        for word in [code.len() as u32, builtin.len() as u32, 0] {
            table.extend_from_slice(&word.to_le_bytes());
        }
        code.extend_from_slice(builtin);
        code.resize((code.len() / align + 1) * align, 0xCC);
    }
    let mut data = vec![0xA5; 24];
    data.extend(table);
    data.extend([0x5A; 40]);
    let data_size = data.len() as u32;
    data.resize(data.len().next_multiple_of(8), 0);
    data.extend((code.len() as u32).to_le_bytes());
    data.extend(data_size.to_le_bytes());
    Blob { code, data, starts }
}

/// A builtin for x86-64, `10 + 3 * n` bytes long (so the 19th is as long as what it is
/// aligned to, and has a whole unit of padding behind it):
///
/// ```text
/// lea n(%rdi,%rdi,2), %eax
/// add $1000, %eax
/// add $1, %eax            n times
/// ret
/// ```
fn x86_builtin(n: u8) -> Vec<u8> {
    let mut code = vec![0x8D, 0x44, 0x7F, n, 0x05, 0xE8, 0x03, 0x00, 0x00];
    for _ in 0..n {
        code.extend([0x83, 0xC0, 0x01]);
    }
    code.push(0xC3);
    code
}

/// A builtin for AArch64, three to eight instructions long: `add w0, w0, #n` several
/// times, and `ret`.
#[cfg(feature = "aarch64")]
fn arm64_builtin(n: u32) -> Vec<u8> {
    let mut words = vec![0x1100_0000 | (n << 10); n as usize % 6 + 2];
    words.push(0xD65F_03C0);
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// How far behind `va + used` the next address is that is a multiple of `align`.
fn up_to(va: u64, used: usize, align: u64) -> usize {
    ((align - (va + used as u64) % align) % align) as usize
}

fn const_data(content: &[u8]) -> Vec<DataSection> {
    vec![DataSection {
        name: "__const".into(),
        segname: "__DATA".into(),
        flags: 0,
        content: content.to_vec(),
    }]
}

#[test]
fn the_builtins_of_v8_in_a_macho_file_are_no_blocks() {
    let builtins: Vec<Vec<u8>> = (0..24).map(x86_builtin).collect();
    let blob = blob(&builtins, 64);

    // _main:   xor %eax, %eax; xor %ecx, %ecx; xor %edx, %edx; ret
    //          nop ...                 up to the alignment of the builtins
    //          the builtins
    // _next:   as _main
    let function = [0x31, 0xC0, 0x31, 0xC9, 0x31, 0xD2, 0xC3];
    let file_with = |text: &[u8]| {
        let mut b = MachoBuilder::exe_x86_64().text_bytes(text).with_data();
        b.data_sections = const_data(&blob.data);
        b
    };
    let t = file_with(&[]).text_va();
    let mut text = function.to_vec();
    text.resize(text.len() + up_to(t, text.len(), 64), 0x90);
    let before = text.len();
    text.extend(&blob.code);
    let next = text.len();
    text.extend(function);

    let b = file_with(&text);
    assert_eq!(b.text_va(), t, "the text moved with its length");
    let mut b = b.symbol("_main", t);
    for (i, start) in blob.starts.iter().enumerate() {
        b = b.symbol(&format!("_Builtins_{i}"), t + (before + start) as u64);
    }
    let built = b.symbol("_next", t + next as u64).build();

    let ctx = MachOContext::parse(&built.bytes).expect("the synthetic file parses");
    let result = find_basic_blocks_macho(&ctx, &built.bytes, &None).expect("block detection");
    let (from, to) = (t + before as u64, t + next as u64);
    let blocks: Vec<u64> = result.blocks.iter().map(|b| b.va).collect();
    let inside: Vec<&u64> = blocks.iter().filter(|va| (from..to).contains(va)).collect();
    assert!(inside.is_empty(), "blocks in the builtins: {inside:x?}");
    // The functions on both sides are instrumented as ever.
    assert!(blocks.contains(&t) && blocks.contains(&to), "{blocks:x?}");
    // And a hook into the builtins will be refused: the plan knows where they are.
    assert_eq!(result.facts.expect("facts").replicated, vec![(from, to)]);

    // Code that only looks like it is instrumented: here the padding behind one builtin
    // is not what the table says.
    let mut other = built.bytes.clone();
    let padding = built.text_off + before + blob.starts[1] - 1;
    assert_eq!(other[padding], 0xCC);
    other[padding] = 0x90;
    let ctx = MachOContext::parse(&other).expect("the synthetic file parses");
    let result = find_basic_blocks_macho(&ctx, &other, &None).expect("block detection");
    let first = t + (before + blob.starts[0]) as u64;
    assert!(result.blocks.iter().any(|b| b.va == first));
    assert_eq!(result.facts.expect("facts").replicated, vec![]);
}

#[cfg(feature = "aarch64")]
#[test]
fn the_builtins_of_v8_in_an_arm64_macho_file_are_left_as_they_are() {
    const NOP: u32 = 0xD503_201F;
    const RET: u32 = 0xD65F_03C0;
    let function: Vec<u8> = [NOP, NOP, RET]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let builtins: Vec<Vec<u8>> = (0..24).map(arm64_builtin).collect();
    let blob = blob(&builtins, 32);

    // _main: nop; nop; ret      nop ... up to the alignment      the builtins      _next
    let file_with = |text: &[u8]| {
        let mut b = MachoBuilder::exe_arm64().text_bytes(text).with_data();
        b.data_sections = const_data(&blob.data);
        b
    };
    let t = file_with(&[]).text_va();
    let mut text = function.clone();
    let nops = up_to(t, text.len(), 32) / 4;
    text.extend(std::iter::repeat_n(NOP.to_le_bytes(), nops).flatten());
    let before = text.len();
    text.extend(&blob.code);
    let next = text.len();
    text.extend(&function);

    let b = file_with(&text);
    assert_eq!(b.text_va(), t, "the text moved with its length");
    let mut b = b.symbol("_main", t);
    for (i, start) in blob.starts.iter().enumerate() {
        b = b.symbol(&format!("_Builtins_{i}"), t + (before + start) as u64);
    }
    let built = b.symbol("_next", t + next as u64).build();

    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    truant::rewrite(&coverage_config(&input, &output)).expect("rewrite");
    let out = std::fs::read(&output).unwrap();
    let in_text = |bytes: &[u8], from: usize, to: usize| {
        bytes[built.text_off + from..built.text_off + to].to_vec()
    };
    assert_eq!(
        in_text(&out, before, next),
        in_text(&built.bytes, before, next),
        "the builtins were overwritten"
    );
    // The functions on both sides are instrumented.
    assert_ne!(in_text(&out, 0, 4), NOP.to_le_bytes(), "_main");
    assert_ne!(in_text(&out, next, next + 4), NOP.to_le_bytes(), "_next");
}

#[cfg(feature = "aarch64")]
#[test]
fn the_builtins_of_v8_in_an_aarch64_elf_file_are_left_as_they_are() {
    use aarch64_common::{
        NOP, RET, Sym, TEXT_VA, build_elf_with_data, decode, read_va, rewrite_bytes,
    };
    const MOV_W0_0: u32 = 0x5280_0000;
    let function: Vec<u8> = [MOV_W0_0, RET]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let builtins: Vec<Vec<u8>> = (0..24).map(arm64_builtin).collect();
    let blob = blob(&builtins, 32);

    // _start: mov w0, #0; ret      nop ... up to the next page      the builtins
    // after: as _start
    let mut text = function.clone();
    text.extend(std::iter::repeat_n(NOP.to_le_bytes(), (0x1000 - text.len()) / 4).flatten());
    let before = text.len();
    text.extend(&blob.code);
    let after = text.len();
    text.extend(&function);

    // A file that names its functions and says that its text is code throughout (the
    // build of Node for Linux says of its builtins that they are data, and they were
    // never patched there; no rule says that every build does).
    let mut symbols = vec![
        Sym::func("_start", TEXT_VA, 8),
        Sym::mapping("$x", TEXT_VA),
        Sym::func("after", TEXT_VA + after as u64, 8),
    ];
    for (i, (start, builtin)) in blob.starts.iter().zip(&builtins).enumerate() {
        let va = TEXT_VA + (before + start) as u64;
        symbols.push(Sym::func(
            &format!("Builtins_{i}"),
            va,
            builtin.len() as u64,
        ));
    }
    let elf = build_elf_with_data(&text, TEXT_VA, &symbols, &blob.data);
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");

    let from = TEXT_VA + before as u64;
    assert_eq!(
        read_va(&out, from, blob.code.len()),
        read_va(&elf, from, blob.code.len()),
        "the builtins were overwritten"
    );
    let patched = |va: u64| decode(&read_va(&out, va, 4), va)[0].mnemonic == "b";
    assert!(patched(TEXT_VA), "_start");
    assert!(patched(TEXT_VA + after as u64), "after");
}
