//! The base relocations of a rewritten PE image, and what the user is told when the rewrite
//! has to take them away.
//!
//! An image with base relocations can be loaded anywhere. A rewrite that leaves absolute
//! addresses in the image which no relocation covers has to tie the image to its preferred
//! base instead (dynamic base off, relocation directory empty). An executable then loses
//! address-space randomisation; a DLL stops working whenever its preferred base is taken in
//! the process that loads it. Nothing about the output shows this, so the rewriter says it.
//!
//! The tests need MinGW to build their inputs and skip without it.

mod common;

use std::path::Path;
use std::process::Command;

/// A DLL with absolute addresses of its own, so that it really needs its relocations.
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

/// What the headers say about where the image can be loaded.
struct Headers {
    image_base: u64,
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

fn headers(data: &[u8]) -> Headers {
    let (base_off, flags_off, dir_off) = header_offsets(data);
    let u32_at = |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
    let image_base = if common::pe_layout(data).is_64bit {
        u64::from_le_bytes(data[base_off..base_off + 8].try_into().unwrap())
    } else {
        u64::from(u32_at(base_off))
    };
    Headers {
        image_base,
        dll_characteristics: u16::from_le_bytes(data[flags_off..flags_off + 2].try_into().unwrap()),
        reloc_rva: u32_at(dir_off),
        reloc_size: u32_at(dir_off + 4),
    }
}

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
#[test]
fn a_dll_that_loses_its_relocations_is_told_so() {
    if !have_mingw(64) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "pinned", DLL_SRC, 64, &["-shared", "-O1"])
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

/// A 32-bit image is tied to its base by the coverage code alone, and is told why.
#[test]
fn a_32_bit_image_is_told_that_coverage_ties_it_to_its_base() {
    if !have_mingw(32) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "pinned32", DLL_SRC, 32, &["-shared", "-O1"])
        .expect("MinGW compile failed");
    let before = headers(&std::fs::read(&dll).unwrap());
    let output = td.path().join("pinned32_rw.dll");
    let log = rewrite_with_the_tool(&dll, &output, &[]);

    let warning = pinned_warning(&log)
        .unwrap_or_else(|| panic!("nothing says that the DLL lost its relocations:\n{log}"));
    assert!(
        warning.contains(&format!("0x{:x}", before.image_base)) && warning.contains("32-bit"),
        "the warning names neither the base nor the reason: {warning}"
    );
}

/// An image that keeps its relocations is not warned about anything.
#[test]
fn an_image_that_keeps_its_relocations_gets_no_warning() {
    if !have_mingw(64) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "free", DLL_SRC, 64, &["-shared", "-O1"])
        .expect("MinGW compile failed");
    let output = td.path().join("free_rw.dll");
    let log = rewrite_with_the_tool(&dll, &output, &[]);

    let after = headers(&std::fs::read(&output).unwrap());
    assert!(
        after.dll_characteristics & DYNAMIC_BASE != 0 && after.reloc_size != 0,
        "a 64-bit coverage rewrite was expected to keep the relocations"
    );
    assert_eq!(pinned_warning(&log), None, "a warning without a cause");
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
    // Take the relocations away the way a linker does: no directory, no dynamic base, and
    // the file header says that they were stripped.
    let mut data = std::fs::read(&exe).unwrap();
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
    let fixed = td.path().join("fixed_base.exe");
    std::fs::write(&fixed, &data).unwrap();

    let hooks = common::write_hooks(td.path(), "hooks", HOOK_ON_WORK);
    let output = td.path().join("fixed_rw.exe");
    let log = rewrite_with_the_tool(&fixed, &output, &["--hooks", hooks.to_str().unwrap()]);
    assert_eq!(
        pinned_warning(&log),
        None,
        "the image had no relocations to lose"
    );
}
