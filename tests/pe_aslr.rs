//! A rewritten 64-bit image keeps its base relocations, so the loader can still put it
//! somewhere else than its preferred base.
//!
//! The rewriter used to clear `DYNAMIC_BASE` and zero the base relocation directory of
//! every image. For a DLL that is worse than losing address-space randomisation: a DLL
//! whose preferred base is occupied cannot be loaded at all any more. Nothing in a
//! rewritten 64-bit image needs a fixup — the coverage trampolines, the init code and the
//! patched jumps are all relative — so the relocations can stay exactly as they were.
//!
//! 32-bit images are a different matter: their trampolines address the coverage data by
//! absolute address, and nearly every block starts with an instruction that holds a
//! relocated address. Such an image, and a 64-bit one with a relocation in a patched
//! window, gets a new relocation table; `tests/pe_relocations.rs` holds those tests.
//!
//! The tests skip when Wine or MinGW is missing.

mod common;

/// Loads the DLL named on the command line after reserving the address range it wants, so
/// the loader has to relocate it. Prints what happened.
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
        printf("rebase taken=%d loaded=0 err=%lu\n", taken != NULL, GetLastError());
        return 1;
    }
    work_t work = (work_t)GetProcAddress(m, "work");
    int r = work ? work(10) : -1;
    printf("rebase taken=%d loaded=1 moved=%d work=%d\n", taken != NULL,
           (unsigned long long)(uintptr_t)m != base, r);
    return 0;
}
"#;

/// A DLL with a few absolute addresses of its own, so it really does need relocations.
const DLL_SRC: &str = r#"
#include <windows.h>
static int table[4] = {1, 2, 3, 4};
static int *const pointers[4] = {&table[0], &table[1], &table[2], &table[3]};
static int helper(int x) { return *pointers[x & 3] + x; }
__declspec(dllexport) int work(int x) {
    int s = 0;
    for (int i = 0; i < x; i++) s += (i % 3) ? helper(i) : -helper(i);
    return s;
}
BOOL WINAPI DllMain(HINSTANCE h, DWORD reason, LPVOID reserved) {
    (void)h; (void)reason; (void)reserved;
    return TRUE;
}
"#;

struct Headers {
    dll_characteristics: u16,
    reloc_rva: u32,
    reloc_size: u32,
    image_base: u64,
    size_of_image: u32,
}

fn headers(data: &[u8]) -> Headers {
    let layout = common::pe_layout(data);
    assert!(layout.is_64bit, "these tests are about 64-bit images");
    let windows_fields = layout.opt + 24;
    let u16_at = |off: usize| u16::from_le_bytes(data[off..off + 2].try_into().unwrap());
    let u32_at = |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
    let reloc_dd = windows_fields + 88 + 5 * 8;
    Headers {
        dll_characteristics: u16_at(windows_fields + 46),
        reloc_rva: u32_at(reloc_dd),
        reloc_size: u32_at(reloc_dd + 4),
        image_base: u64::from_le_bytes(
            data[windows_fields..windows_fields + 8].try_into().unwrap(),
        ),
        size_of_image: u32_at(windows_fields + 32),
    }
}

/// `IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE`.
const DYNAMIC_BASE: u16 = 0x0040;

/// The relocations and the ASLR flag of a 64-bit image survive the rewrite.
#[test]
fn pe64_rewrite_keeps_the_base_relocations() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let flags = ["-shared", "-O1"];
    let dll = common::compile_pe_with(td.path(), "aslr", DLL_SRC, 64, &flags)
        .expect("MinGW compile failed");
    let before = headers(&std::fs::read(&dll).unwrap());
    assert!(
        before.dll_characteristics & DYNAMIC_BASE != 0 && before.reloc_rva != 0,
        "the linker was expected to produce a relocatable DLL"
    );

    let output = td.path().join("aslr_rw.dll");
    common::rewrite_coverage(&dll, &output);
    let data = std::fs::read(&output).unwrap();
    let after = headers(&data);
    assert_eq!(
        after.dll_characteristics & DYNAMIC_BASE,
        DYNAMIC_BASE,
        "DllCharacteristics 0x{:04X} no longer allows a dynamic base",
        after.dll_characteristics
    );
    assert_eq!(
        (after.reloc_rva, after.reloc_size),
        (before.reloc_rva, before.reloc_size),
        "the base relocation directory changed"
    );
}

/// A rewritten DLL still loads when something else holds its preferred base, and its
/// instrumentation works from wherever the loader put it.
#[test]
fn pe64_a_rewritten_dll_loads_at_another_base() {
    if !common::require_wine_pe(false) {
        return;
    }
    let td = common::test_dir();
    let dll = common::compile_pe_with(td.path(), "rebase", DLL_SRC, 64, &["-shared", "-O1"])
        .expect("MinGW compile failed");
    let host = common::compile_pe_with(td.path(), "rebase_host", REBASE_HOST_SRC, 64, &["-O1"])
        .expect("MinGW compile failed");
    let harness = common::compile_shm_harness(td.path()).expect("harness");

    let output = td.path().join("rebase_rw.dll");
    common::rewrite_coverage(&dll, &output);
    let after = headers(&std::fs::read(&output).unwrap());
    let base = format!("{:x}", after.image_base);
    let size = format!("{:x}", after.size_of_image);

    let original = common::run_wine_capture(&host, &[&common::wine_path(&dll), &base, &size]);
    let original_line = String::from_utf8_lossy(&original.stdout)
        .replace("\r\n", "\n")
        .trim()
        .to_string();
    assert!(
        original_line.contains("loaded=1 moved=1"),
        "the original DLL did not load at another base: {}",
        original.describe()
    );

    let run = common::run_under_shm(
        &harness,
        &host,
        &[&common::wine_path(&output), &base, &size],
    )
    .expect("harness run");
    assert_eq!(
        run.target_stdout.replace("\r\n", "\n").trim(),
        original_line,
        "the rewritten DLL behaves differently when it is relocated: {}",
        run.outcome.describe()
    );
    assert!(
        run.edges > 0,
        "the relocated DLL recorded no coverage: {}",
        run.outcome.describe()
    );
}
