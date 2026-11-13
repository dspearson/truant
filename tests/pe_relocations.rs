//! The base relocations of a rewritten PE image, and what the user is told when the rewrite
//! has to take them away.
//!
//! An image with base relocations can be loaded anywhere: the loader adds the distance to
//! every word the relocation table names. A coverage rewrite moves instructions that hold
//! such words into trampolines and, in a 32-bit image, adds code with absolute addresses of
//! its own, so the rewritten image needs another table: without the entries of the patched
//! windows, with entries for the moved copies and for the added code. The first half of
//! this file checks that table: by reading it, by comparing the rewrite of an image with
//! the rewrite of the same image at another base, and by letting Wine load a rewritten DLL
//! at an address that is not its own.
//!
//! Where the rewrite cannot keep the relocations (hooks) it ties the image to its preferred
//! base: dynamic base off, relocation directory empty. An executable then loses
//! address-space randomisation; a DLL stops working whenever its preferred base is taken in
//! the process that loads it. Nothing about the output shows this, so the rewriter says it;
//! the second half of the file checks what it says.
//!
//! The tests need MinGW to build their inputs, some of them Wine, and skip without.

mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

use iced_x86::{Code, Decoder, DecoderOptions, Mnemonic, Register};
use truant::pe::PeContext;

/// A DLL with absolute addresses of its own, so that it really needs its relocations: a
/// table of pointers, strings reached through pointers, a counter and an import.
const DLL_SRC: &str = r#"
#include <windows.h>
static int table[4] = {1, 2, 3, 4};
static int *const pointers[4] = {&table[0], &table[1], &table[2], &table[3]};
static const char *const names[3] = {"zero", "one", "two"};
static int calls;
static int helper(int x) { calls++; return *pointers[x & 3] + x; }
__declspec(dllexport) int work(int x) {
    int s = 0;
    for (int i = 0; i < x; i++) s += (i % 3) ? helper(i) : -helper(i);
    return s + lstrlenA(names[x % 3]) + calls;
}
BOOL WINAPI DllMain(HINSTANCE h, DWORD reason, LPVOID reserved) {
    (void)h; (void)reason; (void)reserved;
    return TRUE;
}
"#;

/// The same work in a program.
const EXE_SRC: &str = r#"
#include <stdio.h>
#include <string.h>
static int table[4] = {1, 2, 3, 4};
static int *const pointers[4] = {&table[0], &table[1], &table[2], &table[3]};
static const char *const names[3] = {"zero", "one", "two"};
__declspec(dllexport) int work(int x) {
    int s = 0;
    for (int i = 0; i < x; i++) s += (i % 3) ? *pointers[i & 3] + i : -i;
    return s + (int)strlen(names[x % 3]);
}
int main(int argc, char **argv) {
    (void)argv;
    printf("work=%d\n", work(argc + 9));
    return 0;
}
"#;

/// A 64-bit DLL with an absolute address in its code. Compilers address data relative to
/// the instruction pointer in 64-bit code, so the function that takes the address of the
/// table as a 64-bit immediate is written in assembly. Its first instruction is the start of
/// a block the rewrite patches, and it carries a base relocation.
const MOVABS_DLL_SRC: &str = r#"
#include <windows.h>
int truant_test_table[4] = {1, 2, 3, 4};
static const char *const names[3] = {"zero", "one", "two"};
int *table_address(void);
__asm__(".text\n"
        ".globl table_address\n"
        ".def table_address; .scl 2; .type 32; .endef\n"
        "table_address:\n"
        "    movabsq $truant_test_table, %rax\n"
        "    ret\n");
__declspec(dllexport) int work(int x) {
    int s = 0;
    int *t = table_address();
    for (int i = 0; i < x; i++) s += (i % 3) ? t[i & 3] + i : -t[i & 3];
    return s + lstrlenA(names[x % 3]);
}
BOOL WINAPI DllMain(HINSTANCE h, DWORD reason, LPVOID reserved) {
    (void)h; (void)reason; (void)reserved;
    return TRUE;
}
"#;

/// Loads the DLL named on the command line after reserving the address range it wants, so
/// that the loader has to relocate it, calls `work(10)` and prints what happened and where
/// the DLL was loaded.
const REBASE_HOST_SRC: &str = r#"
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
typedef int (*work_t)(int);
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    setvbuf(stdout, NULL, _IONBF, 0);
    unsigned long long base = strtoull(argv[2], NULL, 16);
    unsigned long long size = strtoull(argv[3], NULL, 16);
    void *taken = VirtualAlloc((void *)(uintptr_t)base, (SIZE_T)size, MEM_RESERVE, PAGE_NOACCESS);
    HMODULE m = LoadLibraryA(argv[1]);
    if (!m) {
        printf("taken=%d loaded=0 error=%lu\n", taken != NULL, GetLastError());
        return 1;
    }
    work_t work = (work_t)GetProcAddress(m, "work");
    printf("taken=%d loaded=1 at=%llx work=%d\n", taken != NULL,
           (unsigned long long)(uintptr_t)m, work ? work(10) : -1);
    return 0;
}
"#;

/// A hook that does nothing, on the exported function.
const HOOK_ON_WORK: &str = r#"
[[hook]]
target = "work"
mode = "pre"
shellcode = [0xC3]
"#;

/// `IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE`.
const DYNAMIC_BASE: u16 = 0x0040;
/// `IMAGE_FILE_RELOCS_STRIPPED`.
const RELOCS_STRIPPED: u16 = 0x0001;
/// `IMAGE_REL_BASED_HIGHLOW` and `IMAGE_REL_BASED_DIR64`.
const HIGHLOW: u8 = 3;
const DIR64: u8 = 10;

/// One base relocation as the tests read it: the RVA of the word and the type.
type Entry = (u32, u8);

// ---------------------------------------------------------------------------------------
// Reading an image
// ---------------------------------------------------------------------------------------

/// What the headers say about where the image can be loaded.
struct Headers {
    is_64bit: bool,
    image_base: u64,
    size_of_image: u32,
    dll_characteristics: u16,
    reloc_rva: u32,
    reloc_size: u32,
}

/// File offsets of the fields [`headers`] reads: `(ImageBase, DllCharacteristics, base
/// relocation directory)`.
fn header_offsets(data: &[u8]) -> (usize, usize, usize) {
    let layout = common::pe_layout(data);
    let (windows_fields, directories) = if layout.is_64bit {
        (layout.opt + 24, layout.opt + 112)
    } else {
        (layout.opt + 28, layout.opt + 96)
    };
    // DllCharacteristics is 70 bytes into the optional header in both formats.
    (windows_fields, layout.opt + 70, directories + 5 * 8)
}

fn u32_at(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(data[off..off + 4].try_into().unwrap())
}

fn u64_at(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(data[off..off + 8].try_into().unwrap())
}

fn headers(data: &[u8]) -> Headers {
    let layout = common::pe_layout(data);
    let (base_off, flags_off, dir_off) = header_offsets(data);
    let image_base = if layout.is_64bit {
        u64_at(data, base_off)
    } else {
        u64::from(u32_at(data, base_off))
    };
    Headers {
        is_64bit: layout.is_64bit,
        image_base,
        size_of_image: u32_at(data, layout.size_of_image_off()),
        dll_characteristics: u16::from_le_bytes(data[flags_off..flags_off + 2].try_into().unwrap()),
        reloc_rva: u32_at(data, dir_off),
        reloc_size: u32_at(data, dir_off + 4),
    }
}

/// One section header.
#[derive(Debug, Clone)]
struct Section {
    name: String,
    rva: u32,
    virtual_size: u32,
    raw_offset: usize,
    raw_size: usize,
}

fn sections(data: &[u8]) -> Vec<Section> {
    let layout = common::pe_layout(data);
    (0..layout.number_of_sections)
        .map(|i| {
            let h = layout.sections + i * 40;
            let name = &data[h..h + 8];
            let end = name.iter().position(|&b| b == 0).unwrap_or(8);
            Section {
                name: String::from_utf8_lossy(&name[..end]).into_owned(),
                virtual_size: u32_at(data, h + 8),
                rva: u32_at(data, h + 12),
                raw_size: u32_at(data, h + 16) as usize,
                raw_offset: u32_at(data, h + 20) as usize,
            }
        })
        .collect()
}

/// File offset of the byte at `rva`, if a section stores it.
fn offset_of(sections: &[Section], rva: u32) -> Option<usize> {
    sections.iter().find_map(|s| {
        let within = rva.checked_sub(s.rva)? as usize;
        (within < s.raw_size.min(s.virtual_size as usize)).then_some(s.raw_offset + within)
    })
}

/// The base relocation table of an image as `(RVA, type)`, padding entries left out. This
/// is the test's own reading of the table, and it insists on the form a linker writes:
/// blocks for whole pages in ascending order, a multiple of four bytes long, their entries
/// in ascending order, padding only as the last entry of a block.
fn relocations(data: &[u8]) -> Vec<Entry> {
    let head = headers(data);
    if head.reloc_size == 0 {
        return Vec::new();
    }
    let start = offset_of(&sections(data), head.reloc_rva).expect("the table is stored");
    let table = &data[start..start + head.reloc_size as usize];
    let mut entries = Vec::new();
    let mut at = 0;
    let mut last_page = None;
    while at < table.len() {
        let page = u32_at(table, at);
        let size = u32_at(table, at + 4) as usize;
        assert!(
            size >= 8 && size.is_multiple_of(4) && at + size <= table.len(),
            "block at {at}: size {size}"
        );
        assert!(page.is_multiple_of(0x1000), "block at {at}: not a page");
        assert!(last_page < Some(page), "block at {at}: pages out of order");
        last_page = Some(page);
        let slots: Vec<u16> = table[at + 8..at + size]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|slot| u16::from_le_bytes([slot[0], slot[1]]))
            .collect();
        assert!(!slots.is_empty(), "block at {at}: no entries");
        let mut last_offset = None;
        for (i, slot) in slots.iter().enumerate() {
            let (kind, offset) = ((slot >> 12) as u8, slot & 0x0FFF);
            if kind == 0 {
                assert_eq!(
                    i,
                    slots.len() - 1,
                    "padding in the middle of page {page:#x}"
                );
                continue;
            }
            assert!(
                last_offset < Some(offset),
                "page {page:#x}: entries out of order"
            );
            last_offset = Some(offset);
            entries.push((page + u32::from(offset), kind));
        }
        at += size;
    }
    entries
}

fn size_of(kind: u8) -> u32 {
    match kind {
        HIGHLOW => 4,
        DIR64 => 8,
        other => panic!("relocation type {other}"),
    }
}

/// The image as the loader makes it when it puts it `delta` above its preferred base: every
/// word the relocation table names is raised by `delta`. The headers get the new base, so
/// that the result is the same program linked for the other address.
fn moved_by(data: &[u8], delta: u64) -> Vec<u8> {
    let mut moved = data.to_vec();
    let sections = sections(data);
    for (rva, kind) in relocations(data) {
        let at = offset_of(&sections, rva).expect("a relocated word is stored in the file");
        if kind == DIR64 {
            let word = u64_at(&moved, at).wrapping_add(delta);
            moved[at..at + 8].copy_from_slice(&word.to_le_bytes());
        } else {
            let word = u32_at(&moved, at).wrapping_add(delta as u32);
            moved[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    let head = headers(data);
    let (base_off, _, _) = header_offsets(data);
    let base = head.image_base + delta;
    if head.is_64bit {
        moved[base_off..base_off + 8].copy_from_slice(&base.to_le_bytes());
    } else {
        let base = u32::try_from(base).expect("a 32-bit image stays below 4 GiB");
        moved[base_off..base_off + 4].copy_from_slice(&base.to_le_bytes());
    }
    moved
}

/// A block whose first instructions the rewrite replaced by a jump to a trampoline.
#[derive(Debug, Clone, Copy)]
struct Window {
    /// RVAs of the replaced bytes.
    start: u32,
    end: u32,
    /// RVA of the trampoline the jump leads to.
    trampoline: u32,
}

/// The blocks the rewriter finds in `input`, in address order and without the ones that
/// overlap an earlier one: the blocks it patches.
fn blocks_of(input: &[u8]) -> Vec<truant::disasm::BasicBlock> {
    let ctx = PeContext::parse(input).expect("the input parses");
    let mut blocks = truant::pe_disasm::find_basic_blocks_pe(&ctx, input, &None)
        .expect("blocks")
        .blocks;
    blocks.sort_by_key(|b| b.va);
    let mut kept: Vec<truant::disasm::BasicBlock> = Vec::new();
    for block in blocks {
        if kept
            .last()
            .is_none_or(|prev| block.va >= prev.va + prev.displaced_len as u64)
        {
            kept.push(block);
        }
    }
    kept
}

/// The windows of `input` that are patched in `output`: the block starts where `output`
/// has a jump into its `.trcov` section.
fn patched_windows(input: &[u8], output: &[u8]) -> Vec<Window> {
    let base = headers(input).image_base;
    let trcov = sections(output)
        .into_iter()
        .find(|s| s.name == ".trcov")
        .expect("the rewritten image has a .trcov section");
    let mut windows = Vec::new();
    for block in blocks_of(input) {
        let at = block.file_offset as usize;
        let start = u32::try_from(block.va - base).unwrap();
        if output[at] != 0xE9 {
            continue;
        }
        let rel = i64::from(u32_at(output, at + 1) as i32);
        let target = i64::from(start) + 5 + rel;
        if target >= i64::from(trcov.rva) && target < i64::from(trcov.rva + trcov.virtual_size) {
            windows.push(Window {
                start,
                end: start + block.displaced_len as u32,
                trampoline: target as u32,
            });
        }
    }
    windows
}

/// The window that holds a byte of the word `(rva, kind)`, if there is one.
fn window_of(windows: &[Window], (rva, kind): Entry) -> Option<Window> {
    let behind = windows.partition_point(|w| w.end <= rva);
    windows
        .get(behind)
        .copied()
        .filter(|w| w.start < rva + size_of(kind))
}

// ---------------------------------------------------------------------------------------
// The new table, read
// ---------------------------------------------------------------------------------------

fn have_mingw(bits: u32) -> bool {
    let have = if bits == 32 {
        common::mingw32_available()
    } else {
        common::mingw_available()
    };
    if !have {
        eprintln!("SKIP: no MinGW compiler for {bits}-bit Windows");
    }
    have
}

/// What `llvm-readobj --coff-basereloc` lists, padding entries left out, or `None` if the
/// tool is not installed.
fn relocations_by_llvm_readobj(image: &Path) -> Option<Vec<Entry>> {
    if !common::tool_available("llvm-readobj") {
        eprintln!("SKIP: llvm-readobj is not installed, the table is only read by the test");
        return None;
    }
    let out = Command::new("llvm-readobj")
        .arg("--coff-basereloc")
        .arg(image)
        .output()
        .expect("llvm-readobj runs");
    assert!(
        out.status.success(),
        "llvm-readobj does not read the table: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let mut entries = Vec::new();
    let mut kind = None;
    for line in text.lines() {
        let line = line.trim();
        if let Some(name) = line.strip_prefix("Type: ") {
            kind = Some(match name {
                "ABSOLUTE" => 0,
                "HIGHLOW" => HIGHLOW,
                "DIR64" => DIR64,
                other => panic!("llvm-readobj lists an entry of type {other}"),
            });
        } else if let Some(address) = line.strip_prefix("Address: 0x") {
            let rva = u32::from_str_radix(address, 16).expect("an address");
            match kind.take().expect("a type in front of the address") {
                0 => {}
                kind => entries.push((rva, kind)),
            }
        }
    }
    Some(entries)
}

/// Rewrite `input` with coverage only and check the base relocation table of the result
/// against the table and the blocks of the input:
///
/// * the image is still relocatable, and its table is in the section the rewrite added;
/// * no entry names a byte of a patched window;
/// * every entry of the input that is not in a patched window is still there, and nothing
///   else is said about the sections the image had;
/// * the added section has an entry for every entry a window lost, and `own_words` more:
///   the absolute words of the added code;
/// * `llvm-readobj` reads the same table.
///
/// `in_windows` is the least number of entries that have to be in patched windows, so that
/// the test cannot pass on an input that does not have the case it is about. Returns the
/// number of entries that were.
fn check_the_table_of_a_rewrite(
    input: &Path,
    output: &Path,
    own_words: impl Fn(usize) -> usize,
    in_windows: usize,
) -> usize {
    let original = std::fs::read(input).unwrap();
    let before = headers(&original);
    assert!(
        before.dll_characteristics & DYNAMIC_BASE != 0 && before.reloc_size != 0,
        "the linker was expected to produce a relocatable image"
    );
    let result = common::rewrite_coverage(input, output);
    let rewritten = std::fs::read(output).unwrap();
    let after = headers(&rewritten);
    assert_eq!(
        after.dll_characteristics & DYNAMIC_BASE,
        DYNAMIC_BASE,
        "DllCharacteristics 0x{:04X} no longer allows a dynamic base",
        after.dll_characteristics
    );
    let trcov = sections(&rewritten)
        .into_iter()
        .find(|s| s.name == ".trcov")
        .expect(".trcov");
    assert!(
        after.reloc_rva >= trcov.rva
            && after.reloc_rva + after.reloc_size <= trcov.rva + trcov.virtual_size,
        "the base relocation directory ({:#x}, {} bytes) is not in .trcov",
        after.reloc_rva,
        after.reloc_size
    );
    assert!(
        sections(&rewritten).iter().any(|s| s.name == ".reloc"),
        "the old .reloc section was expected to stay"
    );

    let windows = patched_windows(&original, &rewritten);
    assert_eq!(
        windows.len(),
        result.blocks_instrumented,
        "the test and the rewriter disagree about what was patched"
    );
    let old = relocations(&original);
    let new = relocations(&rewritten);

    // No entry names a byte of a patched window.
    for &entry in &new {
        if let Some(window) = window_of(&windows, entry) {
            panic!(
                "the entry for {:#x} lies in the patched window {window:x?}",
                entry.0
            );
        }
    }

    // The entries of the input: those in a window are gone (and were entirely inside it),
    // all others are exactly the entries of the rewritten image below the added section.
    let (lost, kept): (Vec<Entry>, Vec<Entry>) = old
        .iter()
        .copied()
        .partition(|&entry| window_of(&windows, entry).is_some());
    for &(rva, kind) in &lost {
        let window = window_of(&windows, (rva, kind)).unwrap();
        assert!(
            rva >= window.start && rva + size_of(kind) <= window.end,
            "the entry for {rva:#x} is only partly in the window {window:x?}"
        );
    }
    let (below, added): (Vec<Entry>, Vec<Entry>) =
        new.iter().copied().partition(|&(rva, _)| rva < trcov.rva);
    assert_eq!(
        below, kept,
        "the entries outside the patched windows changed"
    );
    assert!(
        lost.len() >= in_windows,
        "only {} entries of the input lie in patched windows",
        lost.len()
    );

    // The added section: one entry for each that a window lost, and the code's own.
    assert_eq!(
        added.len(),
        lost.len() + own_words(windows.len()),
        "{} entries in .trcov for {} moved ones and {} trampolines",
        added.len(),
        lost.len(),
        windows.len()
    );
    // Each moved entry is in the trampoline of its window: an entry of the same type whose
    // word holds what the word in the window held.
    let stored = sections(&rewritten);
    let mut trampolines: Vec<u32> = windows.iter().map(|w| w.trampoline).collect();
    trampolines.sort_unstable();
    for &(rva, kind) in &lost {
        let window = window_of(&windows, (rva, kind)).unwrap();
        let next = trampolines
            .get(trampolines.partition_point(|&t| t <= window.trampoline))
            .copied()
            .unwrap_or(trcov.rva + trcov.virtual_size);
        let size = size_of(kind) as usize;
        let was = offset_of(&sections(&original), rva).unwrap();
        let word = &original[was..was + size];
        let found = added.iter().any(|&(new_rva, new_kind)| {
            let at = offset_of(&stored, new_rva).unwrap();
            new_kind == kind
                && new_rva >= window.trampoline
                && new_rva < next
                && rewritten[at..at + size] == *word
        });
        assert!(
            found,
            "the entry for {rva:#x} has no counterpart in its trampoline at {:#x}",
            window.trampoline
        );
    }

    if let Some(listed) = relocations_by_llvm_readobj(output) {
        assert_eq!(listed, new, "llvm-readobj reads another table");
    }
    lost.len()
}

/// In a 32-bit image every trampoline has three absolute words of its own (the coverage map
/// pointer once and the previous-location word twice), and the init code has two.
fn own_words_32(trampolines: usize) -> usize {
    3 * trampolines + 2
}

/// A 32-bit program rewritten with coverage keeps a relocation table that fits it.
#[test]
fn pe32_program_gets_a_table_for_the_moved_and_the_added_code() {
    if !have_mingw(32) {
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "reloc32", EXE_SRC, 32, &["-O1"])
        .expect("MinGW compile failed");
    let output = td.path().join("reloc32_rw.exe");
    let moved = check_the_table_of_a_rewrite(&exe, &output, own_words_32, 50);
    eprintln!("{moved} entries moved into trampolines");
}

/// And so does a 32-bit DLL.
#[test]
fn pe32_dll_gets_a_table_for_the_moved_and_the_added_code() {
    if !have_mingw(32) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "reloc32", DLL_SRC, 32, &["-shared", "-O1"])
        .expect("MinGW compile failed");
    let output = td.path().join("reloc32_rw.dll");
    let moved = check_the_table_of_a_rewrite(&dll, &output, own_words_32, 50);
    eprintln!("{moved} entries moved into trampolines");
}

/// A 64-bit image whose patched windows hold a relocation gets a new table too: the entry
/// of the `movabs` moves with it. The 64-bit code the rewrite adds has no absolute words.
#[test]
fn pe64_entry_in_a_patched_window_moves_to_the_trampoline() {
    if !have_mingw(64) {
        return;
    }
    let td = common::test_dir();
    let flags = ["-shared", "-O1"];
    let dll = common::compile_pe_with(td.path(), "movabs", MOVABS_DLL_SRC, 64, &flags)
        .expect("MinGW compile failed");
    let output = td.path().join("movabs_rw.dll");
    let moved = check_the_table_of_a_rewrite(&dll, &output, |_| 0, 1);
    assert_eq!(moved, 1, "the movabs is the only address in the code");
}

// ---------------------------------------------------------------------------------------
// The new table, against a rewrite of the same image at another base
// ---------------------------------------------------------------------------------------

/// The bytes of a trampoline that hold the number of its block, as `(file offset, length)`:
/// the immediates of `xor ecx, number` and of `mov word [previous], number >> 1` in the
/// code in front of the displaced instructions (which ends with `popf`). The number is a
/// hash of the block's address, the one thing in a rewrite that depends on the base
/// without being an address.
fn block_number_fields(image: &[u8], at: usize, bitness: u32) -> [(usize, usize); 2] {
    let mut decoder = Decoder::with_ip(bitness, &image[at..], 0, DecoderOptions::NONE);
    let mut fields = Vec::new();
    loop {
        let instr = decoder.decode();
        assert!(!instr.is_invalid(), "trampoline at file offset {at:#x}");
        let immediate =
            at + instr.ip() as usize + decoder.get_constant_offsets(&instr).immediate_offset();
        match instr.code() {
            Code::Xor_rm32_imm32 if instr.op0_register() == Register::ECX => {
                fields.push((immediate, 4));
            }
            Code::Mov_rm16_imm16 => fields.push((immediate, 2)),
            _ => {}
        }
        if matches!(instr.mnemonic(), Mnemonic::Popfd | Mnemonic::Popfq) {
            break;
        }
    }
    fields
        .try_into()
        .unwrap_or_else(|fields| panic!("trampoline at file offset {at:#x}: {fields:?}"))
}

/// The independent check of a new table: it must turn the rewritten image into what the
/// rewriter makes of the same input linked for another base.
///
/// The input is moved by a few distances the way a loader moves it (its own relocation
/// table, which the linker wrote, says how). Two of those images in which the rewriter
/// finds the same blocks are rewritten. Moving the first rewrite by the distance between
/// them, with the table *it* carries, must give the second rewrite byte for byte, except
/// for the block numbers in the trampolines. A word of the moved or added code that holds
/// an address and has no entry would differ by the distance; so would a word that has an
/// entry and is not an address.
fn check_the_table_against_a_rewrite_at_another_base(input: &Path, dir: &Path) {
    let original = std::fs::read(input).unwrap();
    let bitness = if headers(&original).is_64bit { 64 } else { 32 };

    // The block finder takes every word of the image that looks like a code address for
    // one. A number that only looks like one at one of the bases changes the blocks there,
    // and then two rewrites cannot be compared: take two bases that agree.
    let candidates: Vec<(u64, Vec<u8>, BTreeSet<u64>)> =
        [0u64, 0x0123_0000, 0x0345_0000, 0x0567_0000]
            .into_iter()
            .map(|delta| {
                let image = moved_by(&original, delta);
                let base = headers(&image).image_base;
                let rvas = blocks_of(&image).iter().map(|b| b.va - base).collect();
                (delta, image, rvas)
            })
            .collect();
    let (low, high) = candidates
        .iter()
        .enumerate()
        .find_map(|(i, low)| {
            let high = candidates[i + 1..].iter().find(|high| high.2 == low.2)?;
            Some((low, high))
        })
        .expect("two bases at which the rewriter finds the same blocks");
    let delta = high.0 - low.0;

    let rewrite = |tag: &str, image: &[u8]| {
        let moved_input = dir.join(format!("{tag}.bin"));
        let moved_output = dir.join(format!("{tag}_rw.bin"));
        std::fs::write(&moved_input, image).unwrap();
        common::rewrite_coverage(&moved_input, &moved_output);
        std::fs::read(&moved_output).unwrap()
    };
    let first = rewrite("low", &low.1);
    let second = rewrite("high", &high.1);
    assert_eq!(first.len(), second.len(), "the rewrites differ in size");
    assert_eq!(
        relocations(&first),
        relocations(&second),
        "the rewrites carry different tables"
    );
    assert!(
        relocations(&first).len() > relocations(&original).len() || bitness == 64,
        "the table was expected to grow by the words of the added code"
    );

    // What the loader makes of the first rewrite, `delta` above its base.
    let expected = moved_by(&first, delta);

    // The only differences allowed: the block numbers.
    let stored = sections(&first);
    let mut explained = vec![false; first.len()];
    for window in patched_windows(&low.1, &first) {
        let at = offset_of(&stored, window.trampoline).expect("a trampoline is stored");
        for (field, len) in block_number_fields(&first, at, bitness) {
            explained[field..field + len].fill(true);
        }
    }
    let unexplained: Vec<usize> = (0..expected.len())
        .filter(|&at| expected[at] != second[at] && !explained[at])
        .collect();
    if let Some(&at) = unexplained.first() {
        let place = stored
            .iter()
            .find(|s| at >= s.raw_offset && at < s.raw_offset + s.raw_size)
            .map(|s| {
                format!(
                    "{} + {:#x} (RVA {:#x})",
                    s.name,
                    at - s.raw_offset,
                    s.rva as usize + at - s.raw_offset
                )
            })
            .unwrap_or_else(|| "the headers".to_string());
        panic!(
            "{} bytes of the rewrite at the other base are not what the table makes of this \
             one, the first at file offset {at:#x}, in {place}: {:02x?} against {:02x?}",
            unexplained.len(),
            &second[at.saturating_sub(4)..(at + 8).min(second.len())],
            &expected[at.saturating_sub(4)..(at + 8).min(expected.len())],
        );
    }
}

#[test]
fn pe32_program_moved_by_its_new_table_is_the_rewrite_at_the_other_base() {
    if !have_mingw(32) {
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "moved32", EXE_SRC, 32, &["-O1"])
        .expect("MinGW compile failed");
    check_the_table_against_a_rewrite_at_another_base(&exe, td.path());
}

#[test]
fn pe32_dll_moved_by_its_new_table_is_the_rewrite_at_the_other_base() {
    if !have_mingw(32) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "moved32", DLL_SRC, 32, &["-shared", "-O1"])
        .expect("MinGW compile failed");
    check_the_table_against_a_rewrite_at_another_base(&dll, td.path());
}

#[test]
fn pe64_dll_moved_by_its_new_table_is_the_rewrite_at_the_other_base() {
    if !have_mingw(64) {
        return;
    }
    let td = common::test_dir();
    let flags = ["-shared", "-O1"];
    let dll = common::compile_pe_with(td.path(), "moved64", MOVABS_DLL_SRC, 64, &flags)
        .expect("MinGW compile failed");
    check_the_table_against_a_rewrite_at_another_base(&dll, td.path());
}

// ---------------------------------------------------------------------------------------
// The new table, used by a loader
// ---------------------------------------------------------------------------------------

/// What the host program reported: `(the address was reserved, the DLL was loaded, where,
/// the result of work(10))`.
fn host_report(stdout: &str) -> Option<(bool, bool, u64, i64)> {
    let line = stdout.lines().find(|line| line.starts_with("taken="))?;
    let field = |name: &str| {
        line.split_whitespace()
            .find_map(|word| word.strip_prefix(name)?.strip_prefix('='))
    };
    Some((
        field("taken")? == "1",
        field("loaded")? == "1",
        u64::from_str_radix(field("at")?, 16).ok()?,
        field("work")?.parse().ok()?,
    ))
}

/// Wine starts a debugger for a process that crashes, and the debugger keeps the pipes of
/// the test open long after the time limit of the run has passed. A DLL with a wrong
/// relocation crashes its process, and that is to be a failed test, not one that never
/// ends: the runs of this file do without the debugger.
const NO_CRASH_DEBUGGER: (&str, &str) = ("WINEDLLOVERRIDES", "winedbg.exe=d");

/// Run a Windows program under Wine, without the crash debugger.
fn run_under_wine(program: &Path, args: &[&str]) -> common::Outcome {
    common::run_wine_with_limit(program, args, &[NO_CRASH_DEBUGGER], common::WINE_LIMIT)
}

/// The number of bytes the shared-memory harness found set in the coverage bitmap, if it
/// got to say so (`edges=<n> exit=<code>`, behind what the program it ran printed).
fn edges_reported(stdout: &str) -> Option<usize> {
    let report = stdout
        .lines()
        .find_map(|line| line.strip_prefix("edges="))?;
    report.split_whitespace().next()?.parse().ok()
}

/// Build `src` as a DLL, rewrite it, and load both under Wine in a process that has
/// reserved the DLL's preferred address range first. The loader has to put the DLL
/// somewhere else and relocate it. The rewritten DLL must then load, away from its
/// preferred base, compute what the original computes from its relocated globals and its
/// import, and record coverage through its relocated trampolines.
fn a_rewritten_dll_loads_at_another_base(bits: u32, src: &str) {
    if !common::require_wine_pe(bits == 32) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "rebase", src, bits, &["-shared", "-O1"])
        .expect("MinGW compile failed");
    let host = common::compile_pe_with(td.path(), "rebase_host", REBASE_HOST_SRC, bits, &["-O1"])
        .expect("MinGW compile failed");
    let harness = common::compile_shm_harness(td.path()).expect("harness");

    let output = td.path().join("rebase_rw.dll");
    common::rewrite_coverage(&dll, &output);
    let after = headers(&std::fs::read(&output).unwrap());
    let base = format!("{:x}", after.image_base);
    let size = format!("{:x}", after.size_of_image);

    let original = run_under_wine(&host, &[&common::wine_path(&dll), &base, &size]);
    let original_report = host_report(&String::from_utf8_lossy(&original.stdout));
    let Some((true, true, original_at, work)) = original_report else {
        panic!(
            "the original DLL did not load with its base taken: {}",
            original.describe()
        );
    };
    assert_ne!(
        original_at, after.image_base,
        "the host did not take the base"
    );

    // The harness plays the fuzzer: it creates the coverage bitmap and runs the host.
    let run = run_under_wine(
        &harness,
        &[
            &common::wine_path(&host),
            &common::wine_path(&output),
            &base,
            &size,
        ],
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    let Some((true, true, at, rewritten_work)) = host_report(&stdout) else {
        panic!(
            "the rewritten DLL did not load with its base taken: {}",
            run.describe()
        );
    };
    assert_ne!(
        at, after.image_base,
        "the rewritten DLL was loaded at its preferred base after all"
    );
    assert_eq!(
        rewritten_work,
        work,
        "the relocated rewritten DLL computes something else: {}",
        run.describe()
    );
    let edges = edges_reported(&stdout)
        .unwrap_or_else(|| panic!("the harness reported nothing: {}", run.describe()));
    assert!(
        edges > 0,
        "the relocated DLL recorded no coverage: {}",
        run.describe()
    );
    eprintln!(
        "preferred base {:#x}: original loaded at {original_at:#x}, rewritten at {at:#x}, \
         work(10) = {work}, {edges} edges",
        after.image_base
    );
}

#[test]
fn pe32_a_rewritten_dll_loads_at_another_base() {
    a_rewritten_dll_loads_at_another_base(32, DLL_SRC);
}

#[test]
fn pe64_a_rewritten_dll_with_a_moved_relocation_loads_at_another_base() {
    a_rewritten_dll_loads_at_another_base(64, MOVABS_DLL_SRC);
}

// ---------------------------------------------------------------------------------------
// What the user is told when the relocations go
// ---------------------------------------------------------------------------------------

/// Rewrite `input` with the command-line tool and return what it logged. The warnings of
/// a rewrite go to stderr, which is the only place a user sees them.
fn rewrite_with_the_tool(input: &Path, output: &Path, extra: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(input)
        .arg("-o")
        .arg(output)
        .args(extra)
        .env_remove("RUST_LOG")
        .output()
        .expect("the truant binary runs");
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "truant failed on {}:\n{log}",
        input.display()
    );
    log
}

/// The warning about an image that is tied to its preferred base, if the log has one.
fn pinned_warning(log: &str) -> Option<&str> {
    log.lines()
        .find(|line| line.contains("WARN") && line.contains("preferred base"))
}

/// A DLL that is rewritten with hooks loses its relocations. The log says so, names the
/// address the DLL now depends on and the reason, and says what that means for a DLL.
fn a_dll_that_loses_its_relocations_is_told_so(bits: u32) {
    if !have_mingw(bits) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "pinned", DLL_SRC, bits, &["-shared", "-O1"])
        .expect("MinGW compile failed");
    let before = headers(&std::fs::read(&dll).unwrap());
    assert!(
        before.dll_characteristics & DYNAMIC_BASE != 0 && before.reloc_size != 0,
        "the linker was expected to produce a relocatable DLL"
    );
    let hooks = common::write_hooks(td.path(), "hooks", HOOK_ON_WORK);
    let output = td.path().join("pinned_rw.dll");
    let log = rewrite_with_the_tool(&dll, &output, &["--hooks", hooks.to_str().unwrap()]);

    let after = headers(&std::fs::read(&output).unwrap());
    assert_eq!(
        (
            after.dll_characteristics & DYNAMIC_BASE,
            after.reloc_rva,
            after.reloc_size
        ),
        (0, 0, 0),
        "hooks were expected to take the relocations away"
    );
    let warning = pinned_warning(&log)
        .unwrap_or_else(|| panic!("nothing says that the DLL lost its relocations:\n{log}"));
    assert!(
        warning.contains(&format!("0x{:x}", before.image_base)),
        "the warning does not name the preferred base 0x{:x}: {warning}",
        before.image_base
    );
    assert!(
        warning.contains("hooks"),
        "the warning does not name the reason: {warning}"
    );
    assert!(
        warning.contains("DLL") && warning.contains("already taken"),
        "the warning does not say what this means for a DLL: {warning}"
    );
}

/// The file characteristics (`IMAGE_FILE_HEADER.Characteristics`).
fn file_characteristics(data: &[u8]) -> u16 {
    let pe = u32_at(data, 0x3C) as usize;
    u16::from_le_bytes(data[pe + 22..pe + 24].try_into().unwrap())
}

/// A DLL that lost its relocations cannot be used at another address, and its file header
/// has to say so (`IMAGE_FILE_RELOCS_STRIPPED`): a loader that cannot give the DLL its
/// preferred base then refuses it. Only the relocation directory used to be emptied. Wine
/// took that for "nothing to relocate", mapped the DLL somewhere else as it was, and the
/// first use of an absolute address crashed the process.
fn a_pinned_dll_is_refused_when_its_base_is_taken(bits: u32) {
    if !common::require_wine_pe(bits == 32) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "pinned", DLL_SRC, bits, &["-shared", "-O1"])
        .expect("MinGW compile failed");
    let host = common::compile_pe_with(td.path(), "pinned_host", REBASE_HOST_SRC, bits, &["-O1"])
        .expect("MinGW compile failed");
    let hooks = common::write_hooks(td.path(), "hooks", HOOK_ON_WORK);
    let output = td.path().join("pinned_rw.dll");
    rewrite_with_the_tool(&dll, &output, &["--hooks", hooks.to_str().unwrap()]);

    let image = std::fs::read(&output).unwrap();
    let after = headers(&image);
    assert_eq!(after.dll_characteristics & DYNAMIC_BASE, 0);
    assert_eq!((after.reloc_rva, after.reloc_size), (0, 0));
    assert_ne!(
        file_characteristics(&image) & RELOCS_STRIPPED,
        0,
        "the file header does not say that the relocations are gone"
    );
    assert_eq!(
        file_characteristics(&std::fs::read(&dll).unwrap()) & RELOCS_STRIPPED,
        0,
        "the input was expected to have relocations"
    );

    // With its base free the DLL loads there and works like the original.
    let original = run_under_wine(&host, &[&common::wine_path(&dll), "0", "0"]);
    let Some((false, true, _, work)) = host_report(&String::from_utf8_lossy(&original.stdout))
    else {
        panic!("the original DLL did not load: {}", original.describe());
    };
    let free = run_under_wine(&host, &[&common::wine_path(&output), "0", "0"]);
    assert_eq!(
        host_report(&String::from_utf8_lossy(&free.stdout)),
        Some((false, true, after.image_base, work)),
        "the rewritten DLL at its preferred base: {}",
        free.describe()
    );

    // With its base taken it is refused; it is not loaded somewhere else unrelocated.
    let base = format!("{:x}", after.image_base);
    let size = format!("{:x}", after.size_of_image);
    let taken = run_under_wine(&host, &[&common::wine_path(&output), &base, &size]);
    let stdout = String::from_utf8_lossy(&taken.stdout);
    assert!(
        stdout.contains("taken=1 loaded=0") && taken.code == Some(1),
        "the loader was expected to refuse the DLL: {}",
        taken.describe()
    );
}

#[test]
fn a_32_bit_dll_without_relocations_is_refused_when_its_base_is_taken() {
    a_pinned_dll_is_refused_when_its_base_is_taken(32);
}

#[test]
fn a_64_bit_dll_without_relocations_is_refused_when_its_base_is_taken() {
    a_pinned_dll_is_refused_when_its_base_is_taken(64);
}

#[test]
fn a_64_bit_dll_that_loses_its_relocations_is_told_so() {
    a_dll_that_loses_its_relocations_is_told_so(64);
}

#[test]
fn a_32_bit_dll_that_loses_its_relocations_is_told_so() {
    a_dll_that_loses_its_relocations_is_told_so(32);
}

/// A program is told as well; what is said about a DLL does not apply to it.
#[test]
fn a_program_that_loses_its_relocations_is_told_so() {
    if !have_mingw(64) {
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "pinned", EXE_SRC, 64, &["-O1"])
        .expect("MinGW compile failed");
    let before = headers(&std::fs::read(&exe).unwrap());
    assert!(
        before.dll_characteristics & DYNAMIC_BASE != 0,
        "the linker was expected to produce a program with a dynamic base"
    );
    let hooks = common::write_hooks(td.path(), "hooks", HOOK_ON_WORK);
    let output = td.path().join("pinned_rw.exe");
    let log = rewrite_with_the_tool(&exe, &output, &["--hooks", hooks.to_str().unwrap()]);

    let warning = pinned_warning(&log)
        .unwrap_or_else(|| panic!("nothing says that the program lost its dynamic base:\n{log}"));
    assert!(
        warning.contains(&format!("0x{:x}", before.image_base)) && warning.contains("hooks"),
        "the warning names neither the base nor the reason: {warning}"
    );
    assert!(
        !warning.contains("DLL"),
        "a program is not a DLL: {warning}"
    );
}

/// An image that keeps its relocations is not warned about anything: a coverage rewrite of
/// either width.
#[test]
fn an_image_that_keeps_its_relocations_gets_no_warning() {
    for bits in [64, 32] {
        if !have_mingw(bits) {
            continue;
        }
        let td = common::test_dir();
        let dll = common::compile_pe_with(td.path(), "free", DLL_SRC, bits, &["-shared", "-O1"])
            .expect("MinGW compile failed");
        let output = td.path().join("free_rw.dll");
        let log = rewrite_with_the_tool(&dll, &output, &[]);

        let after = headers(&std::fs::read(&output).unwrap());
        assert!(
            after.dll_characteristics & DYNAMIC_BASE != 0 && after.reloc_size != 0,
            "a {bits}-bit coverage rewrite was expected to keep the relocations"
        );
        assert_eq!(
            pinned_warning(&log),
            None,
            "{bits}-bit: a warning without a cause"
        );
    }
}

/// The image without its relocations, taken away the way a linker does it: no directory, no
/// dynamic base, and the file header says that they were stripped.
fn without_relocations(image: &[u8]) -> Vec<u8> {
    let mut data = image.to_vec();
    let (_, flags_off, dir_off) = header_offsets(&data);
    let flags = headers(&data).dll_characteristics & !DYNAMIC_BASE;
    common::put_u16(&mut data, flags_off, flags);
    common::put_u32(&mut data, dir_off, 0);
    common::put_u32(&mut data, dir_off + 4, 0);
    let characteristics_off = common::pe_layout(&data).coff + 18;
    let characteristics = u16::from_le_bytes(
        data[characteristics_off..characteristics_off + 2]
            .try_into()
            .unwrap(),
    );
    common::put_u16(
        &mut data,
        characteristics_off,
        characteristics | RELOCS_STRIPPED,
    );
    data
}

/// An image that could not be relocated before the rewrite loses nothing: no warning.
#[test]
fn an_image_that_never_had_relocations_gets_no_warning() {
    if !have_mingw(64) {
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "fixed", EXE_SRC, 64, &["-O1"])
        .expect("MinGW compile failed");
    let fixed = td.path().join("fixed_base.exe");
    std::fs::write(&fixed, without_relocations(&std::fs::read(&exe).unwrap())).unwrap();

    let hooks = common::write_hooks(td.path(), "hooks", HOOK_ON_WORK);
    let output = td.path().join("fixed_rw.exe");
    let log = rewrite_with_the_tool(&fixed, &output, &["--hooks", hooks.to_str().unwrap()]);
    assert_eq!(
        pinned_warning(&log),
        None,
        "the image had no relocations to lose"
    );
}

/// The image with five data directories in place of sixteen: the optional header ends behind
/// the fifth and the section table moves up against it. Entry 5 would say where the base
/// relocations are, so this image has no place to say it (and is marked as one that cannot
/// be moved). Linkers write sixteen entries; fewer are allowed, and files that were packed
/// or made by hand have them.
fn with_five_data_directories(image: &[u8]) -> Vec<u8> {
    const KEPT: usize = 5;
    let mut data = without_relocations(image);
    let layout = common::pe_layout(&data);
    let count_off = layout.opt + if layout.is_64bit { 108 } else { 92 };
    let count = u32_at(&data, count_off) as usize;
    assert!(
        count > KEPT,
        "the linker was expected to write more than {KEPT} data directories"
    );
    let cut = (count - KEPT) * 8;
    let table_len = layout.number_of_sections * 40;
    common::put_u32(&mut data, count_off, KEPT as u32);
    let size_off = layout.coff + 16;
    let size = u16::from_le_bytes(data[size_off..size_off + 2].try_into().unwrap());
    common::put_u16(&mut data, size_off, size - cut as u16);
    data.copy_within(
        layout.sections..layout.sections + table_len,
        layout.sections - cut,
    );
    data[layout.sections - cut + table_len..layout.sections + table_len].fill(0);
    data
}

/// In an image with fewer than six data directories the eight bytes at the place of entry 5
/// are the name of the first section. A rewrite that ties the image to its base must
/// neither clear them as "the relocation directory" (a `.text` section without its name)
/// nor read them as one (a warning about relocations the image never had). The image is
/// odd but valid: it runs before and after.
fn an_image_with_five_data_directories_keeps_its_section_table(bits: u32, hooked: bool) {
    if !have_mingw(bits) {
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "five", EXE_SRC, bits, &["-O1"])
        .expect("MinGW compile failed");
    let input = with_five_data_directories(&std::fs::read(&exe).unwrap());
    let five = td.path().join("five_directories.exe");
    std::fs::write(&five, &input).unwrap();

    let hooks = common::write_hooks(td.path(), "hooks", HOOK_ON_WORK);
    let extra: &[&str] = if hooked {
        &["--hooks", hooks.to_str().unwrap()]
    } else {
        &[]
    };
    let output = td.path().join("five_directories_rw.exe");
    let log = rewrite_with_the_tool(&five, &output, extra);
    let rewritten = std::fs::read(&output).unwrap();

    let names =
        |image: &[u8]| -> Vec<String> { sections(image).into_iter().map(|s| s.name).collect() };
    let (before, after) = (names(&input), names(&rewritten));
    assert_eq!(before.first().map(String::as_str), Some(".text"));
    assert_eq!(
        after[..before.len()],
        before[..],
        "{bits}-bit: the rewrite changed the names of the sections it found"
    );
    assert_eq!(
        pinned_warning(&log),
        None,
        "{bits}-bit: the image had no relocations to lose"
    );

    if common::wine_available() {
        let (original, rewrite) = (run_under_wine(&five, &[]), run_under_wine(&output, &[]));
        assert_eq!(
            original.code,
            Some(0),
            "the image with five data directories does not run: {}",
            original.describe()
        );
        assert_eq!(
            (rewrite.code, &rewrite.stdout),
            (original.code, &original.stdout),
            "{bits}-bit: the rewritten image behaves differently: {}",
            rewrite.describe()
        );
    }
}

#[test]
fn a_hooked_64_bit_image_with_five_data_directories_keeps_its_section_table() {
    an_image_with_five_data_directories_keeps_its_section_table(64, true);
}

#[test]
fn a_hooked_32_bit_image_with_five_data_directories_keeps_its_section_table() {
    an_image_with_five_data_directories_keeps_its_section_table(32, true);
}

#[test]
fn a_32_bit_image_with_five_data_directories_keeps_its_section_table() {
    an_image_with_five_data_directories_keeps_its_section_table(32, false);
}

/// Nor does such an image get relocations from the rewrite: the loader never moves it, so
/// the absolute addresses in the code added to a 32-bit image are right as they are.
#[test]
fn pe32_image_without_relocations_gets_no_table() {
    if !have_mingw(32) {
        return;
    }
    let td = common::test_dir();
    let exe = common::compile_pe_with(td.path(), "fixed32", EXE_SRC, 32, &["-O1"])
        .expect("MinGW compile failed");
    let fixed = td.path().join("fixed32_base.exe");
    let input = without_relocations(&std::fs::read(&exe).unwrap());
    std::fs::write(&fixed, &input).unwrap();

    let output = td.path().join("fixed32_rw.exe");
    let log = rewrite_with_the_tool(&fixed, &output, &[]);
    let (before, after) = (headers(&input), headers(&std::fs::read(&output).unwrap()));
    assert_eq!(
        (after.reloc_rva, after.reloc_size, after.dll_characteristics),
        (0, 0, before.dll_characteristics),
        "an image that cannot be moved needs no table and loses no flag"
    );
    assert_eq!(pinned_warning(&log), None, "nothing was lost");
}
