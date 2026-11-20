//! PE files with hostile or extreme headers: the rewrite must return an error that says what
//! is wrong, never panic, never allocate absurd amounts of memory, and never leave an output
//! file behind.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::OnceLock;

use truant::{RewriteConfig, rewrite};

fn config(input: &Path, output: &Path) -> RewriteConfig {
    common::coverage_config(input, output)
}

/// Rewrite and return the error text (the whole chain), asserting that it failed and left no
/// output.
fn rewrite_error(input: &Path, output: &Path) -> String {
    let err = rewrite(&config(input, output)).expect_err("the rewrite must be refused");
    assert!(
        !output.exists(),
        "a refused rewrite must not leave an output file"
    );
    format!("{err:#}")
}

const SMALL_SRC: &str = r#"
#include <stdio.h>
int main(int argc, char **argv) { (void)argv; printf("%d\n", argc); return argc; }
"#;

/// A small MinGW program of the given width, built once per test binary, or `None` (with a
/// note) when the compiler is not installed.
fn small_program(bits: u32) -> Option<&'static [u8]> {
    static PE64: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    static PE32: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    let cell = if bits == 64 { &PE64 } else { &PE32 };
    cell.get_or_init(|| {
        let available = if bits == 64 {
            common::mingw_available()
        } else {
            common::mingw32_available()
        };
        if !available {
            eprintln!("SKIP: no MinGW compiler for {bits}-bit PE");
            return None;
        }
        let td = common::test_dir();
        let exe = common::compile_pe_with(td.path(), "small", SMALL_SRC, bits, &["-s"])
            .expect("MinGW compile failed");
        Some(std::fs::read(exe).unwrap())
    })
    .as_deref()
}

/// Damage a copy of the small program of each available width with `edit` and rewrite it.
/// The rewrite must be refused; returns the error text for each width.
fn refused(edit: impl Fn(&mut Vec<u8>, &common::PeLayout)) -> Vec<(u32, String)> {
    let mut results = Vec::new();
    for bits in [64u32, 32] {
        let Some(original) = small_program(bits) else {
            continue;
        };
        let mut data = original.to_vec();
        let layout = common::pe_layout(&data);
        edit(&mut data, &layout);
        let td = common::test_dir();
        let input = td.path().join("hostile.exe");
        std::fs::write(&input, &data).unwrap();
        let output = td.path().join("out.exe");
        results.push((bits, rewrite_error(&input, &output)));
    }
    results
}

#[test]
fn a_huge_section_puts_the_new_code_out_of_reach_and_is_refused() {
    for bits in [64u32, 32] {
        if bits == 64 && !common::mingw_available() || bits == 32 && !common::mingw32_available() {
            eprintln!("SKIP: no MinGW compiler for {bits}-bit PE");
            continue;
        }
        let td = common::test_dir();
        let exe = common::compile_pe_with(td.path(), "small", SMALL_SRC, bits, &["-s"])
            .expect("MinGW compile failed");
        let mut data = std::fs::read(&exe).unwrap();
        // 3 GiB of zero-initialised data after the code (the new section goes after it).
        common::add_virtual_section(&mut data, ".zbig", 3_000_000_000);
        let hostile = td.path().join("hostile.exe");
        std::fs::write(&hostile, &data).unwrap();

        let output = td.path().join("out.exe");
        let msg = rewrite_error(&hostile, &output);
        assert!(
            msg.contains("in reach of the original") && msg.contains("GiB"),
            "{bits}-bit: the error should say the new code is out of reach, got: {msg}"
        );
    }
}

// -- Alignments ---------------------------------------------------------------------------

#[test]
fn a_zero_section_alignment_is_refused() {
    // The audit's crasher `pe_SectionAlignment_0.exe`: "attempt to subtract with overflow".
    for (bits, msg) in refused(|d, l| common::put_u32(d, l.section_alignment_off(), 0)) {
        assert!(
            msg.contains("SectionAlignment") && msg.contains("power of two"),
            "{bits}-bit: unhelpful error: {msg}"
        );
    }
}

#[test]
fn section_alignments_that_cannot_be_rounded_to_are_refused() {
    for (bits, msg) in refused(|d, l| common::put_u32(d, l.section_alignment_off(), 0x1800)) {
        assert!(
            msg.contains("SectionAlignment") && msg.contains("power of two"),
            "{bits}-bit: unhelpful error: {msg}"
        );
    }
    // A file alignment above the section alignment.
    for (bits, msg) in refused(|d, l| common::put_u32(d, l.file_alignment_off(), 0x2000)) {
        assert!(
            msg.contains("smaller than FileAlignment"),
            "{bits}-bit: unhelpful error: {msg}"
        );
    }
}

#[test]
fn a_file_alignment_that_would_pad_the_output_by_gigabytes_is_refused() {
    // The audit's crasher `pe32_FileAlignment_2GiB_huge_allocation.exe`: the new section was
    // padded to the file alignment, a 2 GiB allocation.
    for value in [0x8000_0000u32, 0xFFFF_FFFF, 0x2_0000, 0x300, 0x100, 0] {
        for (bits, msg) in refused(|d, l| common::put_u32(d, l.file_alignment_off(), value)) {
            // The PE parser itself gives up on the largest values (it uses the alignment to
            // map addresses to file offsets); the rest are refused by name.
            assert!(
                msg.contains("FileAlignment") || msg.contains("failed to parse PE binary"),
                "{bits}-bit, FileAlignment {value:#x}: unhelpful error: {msg}"
            );
        }
    }
}

#[test]
fn a_flat_image_cannot_get_a_section_that_is_not_at_its_file_offset() {
    // SectionAlignment below the page size means the image is mapped as it is in the file:
    // a section needs RVA == file offset, which the appended one does not have.
    let flat = |d: &mut Vec<u8>, l: &common::PeLayout| {
        common::put_u32(d, l.section_alignment_off(), 0x200);
        common::put_u32(d, l.file_alignment_off(), 0x200);
    };
    for (bits, msg) in refused(flat) {
        assert!(
            msg.contains("below the page size"),
            "{bits}-bit: unhelpful error: {msg}"
        );
    }
}

// -- Machine types and bases --------------------------------------------------------------

/// A .NET assembly is a PE file for x86 by its header, and its code section holds bytecode
/// and metadata. The rewrite read them as x86 code, found "blocks" and patched them; the
/// result was only stopped, by luck, because a patch had gone through the import table
/// (`failed to parse PE binary ... This may indicate a packed binary`). The fixture is a
/// program compiled by the C# compiler (`tests/fixtures/managed_hello.cs`).
#[test]
fn a_dotnet_assembly_is_refused_with_the_reason() {
    let dir = common::test_dir();
    let input = dir.path().join("managed_hello.dll");
    std::fs::copy(common::fixture("managed_hello.dll"), &input).unwrap();
    let msg = rewrite_error(&input, &dir.path().join("out.dll"));
    assert!(
        msg.contains(".NET assembly") && msg.contains("bytecode"),
        "unhelpful error: {msg}"
    );
}

/// The Linux kernel image is a PE file as well (its EFI stub), and so are boot loaders and
/// firmware drivers. `truant vmlinuz -o out` "instrumented 8109 blocks" and wrote a file
/// that asks the firmware for kernel32.dll.
#[test]
fn programs_for_firmware_are_refused_with_the_reason() {
    /// Offset of the subsystem in the optional header, in both widths.
    const SUBSYSTEM: usize = 68;
    for (subsystem, name) in [
        (10u16, "an EFI application"),
        (11, "an EFI boot service driver"),
        (12, "an EFI runtime driver"),
        (13, "an EFI ROM image"),
        (16, "a Windows boot application"),
    ] {
        for (bits, msg) in refused(|d, l| common::put_u16(d, l.opt + SUBSYSTEM, subsystem)) {
            assert!(
                msg.contains(name) && msg.contains("without an operating system"),
                "{bits}-bit, subsystem {subsystem}: unhelpful error: {msg}"
            );
        }
    }
}

/// The runtime of .NET copies parts of its code to other places when it starts, and a
/// rewritten one does not start (`dotnet_runtime_e2e` tells the story). The parts are
/// recognised in an ELF file for x86-64 only; `coreclr.dll` is refused, by the entry point
/// it exports.
#[test]
fn the_runtime_of_dotnet_is_refused_with_the_reason() {
    if !common::mingw_available() {
        eprintln!("SKIP: MinGW is not installed");
        return;
    }
    let td = common::test_dir();
    // The library by the function a host starts it with, and a program with the runtime
    // linked into it (a single-file application) by the data a debugger finds it by.
    for (name, export, refused) in [
        ("coreclr", "coreclr_initialize", true),
        ("singlefile", "DotNetRuntimeInfo", true),
        ("contract", "DotNetRuntimeContractDescriptor", true),
        ("other", "coreclr_initialize_later", false),
    ] {
        let source = format!("__declspec(dllexport) int {export}(void) {{ return 0; }}\n");
        let dll = common::compile_pe_dll(td.path(), name, &source).expect("MinGW compile failed");
        let config = common::coverage_config(&dll, &td.path().join(format!("{name}_cov.dll")));
        match (rewrite(&config), refused) {
            (Err(e), true) => {
                let msg = format!("{e:#}");
                assert!(
                    msg.contains("runtime of .NET") && msg.contains("would not start"),
                    "unhelpful error: {msg}"
                );
            }
            (Ok(_), false) => {}
            (Ok(_), true) => panic!("{name}.dll was rewritten"),
            (Err(e), false) => panic!("{name}.dll: {e:#}"),
        }
    }
}

/// A native image (a driver) is rewritten, with a warning: under Wine it runs in an
/// ordinary process.
#[test]
fn a_native_image_is_still_rewritten() {
    let Some(original) = small_program(64) else {
        return;
    };
    let mut data = original.to_vec();
    let layout = common::pe_layout(&data);
    common::put_u16(&mut data, layout.opt + 68, 1);
    let td = common::test_dir();
    let input = td.path().join("native.exe");
    std::fs::write(&input, &data).unwrap();
    let output = td.path().join("out.exe");
    truant::rewrite(&config(&input, &output)).expect("a native image is rewritten");
}

#[test]
fn arm_and_arm64_images_are_refused() {
    for (machine, name) in [(0xAA64u16, "ARM64"), (0x01C0, "ARM"), (0x01C4, "Thumb-2")] {
        for (bits, msg) in refused(|d, l| common::put_u16(d, l.machine_off(), machine)) {
            assert!(
                msg.contains("unsupported PE machine type") && msg.contains(name),
                "{bits}-bit, machine {machine:#06x}: unhelpful error: {msg}"
            );
        }
    }
}

#[test]
fn a_machine_type_that_contradicts_the_optional_header_is_refused() {
    let swap = |d: &mut Vec<u8>, l: &common::PeLayout| {
        let other = if l.is_64bit { 0x014C } else { 0x8664 };
        common::put_u16(d, l.machine_off(), other);
    };
    for (bits, msg) in refused(swap) {
        assert!(
            msg.contains("does not match"),
            "{bits}-bit: unhelpful error: {msg}"
        );
    }
}

#[test]
fn an_image_base_at_the_top_of_the_address_space_is_refused() {
    let Some(original) = small_program(64) else {
        return;
    };
    let mut data = original.to_vec();
    let layout = common::pe_layout(&data);
    data[layout.opt + 24..layout.opt + 32].copy_from_slice(&0xFFFF_FFFF_FFFF_0000u64.to_le_bytes());
    let td = common::test_dir();
    let input = td.path().join("hostile.exe");
    std::fs::write(&input, &data).unwrap();
    // The PE parser notices first when the TLS directory (which MinGW always writes) lies
    // below the base; `PeContext::parse` has its own check for images without one.
    let msg = rewrite_error(&input, &td.path().join("out.exe"));
    assert!(
        msg.contains("ImageBase") || msg.contains("image base"),
        "unhelpful error: {msg}"
    );
}

// -- Header area --------------------------------------------------------------------------

#[test]
fn a_size_of_headers_past_the_first_section_does_not_make_room() {
    // The header table is full: the first section's data starts right after it. A SizeOfHeaders
    // that claims more room must not let the new section header be written over that data.
    let full = |d: &mut Vec<u8>, l: &common::PeLayout| {
        // Keep .reloc, which the rewriter would otherwise drop to make room.
        common::rename_section(d, ".reloc", ".relocx");
        let mut n = 0;
        while common::free_section_slots(d) > 0 {
            common::add_virtual_section(d, &format!(".fill{n}"), 0x1000);
            n += 1;
        }
        common::put_u32(d, l.opt + 60, 0x1000);
    };
    for (bits, msg) in refused(full) {
        assert!(
            msg.contains("no room for new section header"),
            "{bits}-bit: unhelpful error: {msg}"
        );
    }
}

// -- Persistent mode on a DLL -------------------------------------------------------------

#[test]
fn a_persistent_address_on_a_dll_is_an_error() {
    let src = r#"
__declspec(dllexport) int work(int x) { int s = 0; for (int i = 0; i < x; i++) s += i * 3; return s; }
int __stdcall DllMain(void *h, unsigned long reason, void *p) { return 1; }
"#;
    for bits in [64u32, 32] {
        if bits == 64 && !common::mingw_available() || bits == 32 && !common::mingw32_available() {
            eprintln!("SKIP: no MinGW compiler for {bits}-bit PE");
            continue;
        }
        let td = common::test_dir();
        let dll = common::compile_pe_with(td.path(), "persist_dll", src, bits, &["-shared", "-O1"])
            .expect("MinGW compile failed");
        let data = std::fs::read(&dll).unwrap();
        let ctx = truant::pe::PeContext::parse(&data).unwrap();
        assert!(ctx.is_dll);

        let output = td.path().join("out.dll");
        let mut cfg = config(&dll, &output);
        cfg.persistent_addr = Some(ctx.text.va + 0x10);
        let err = rewrite(&cfg).expect_err("persistent mode on a DLL must be refused");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("not supported for a DLL") && msg.contains("--persistent-addr"),
            "{bits}-bit: unhelpful error: {msg}"
        );
        assert!(!output.exists(), "no output may be left behind");
    }
}

// -- Not a PE image -----------------------------------------------------------------------

#[test]
fn an_mz_file_without_a_pe_signature_is_not_a_pe() {
    let td = common::test_dir();
    let input = td.path().join("dos.exe");
    let mut data = vec![0u8; 512];
    data[..2].copy_from_slice(b"MZ");
    std::fs::write(&input, &data).unwrap();
    let err = rewrite(&config(&input, &td.path().join("out.exe"))).expect_err("not a PE");
    assert!(
        matches!(err, truant::TruantError::UnsupportedFormat),
        "an MZ stub is an unsupported format, not a PE with a broken header: {err:#}"
    );
}

// -- Extreme values anywhere in the headers -----------------------------------------------

/// Offsets (relative to the start of the file) of header fields worth setting to extreme
/// values, with their widths in bytes.
fn header_fields(layout: &common::PeLayout) -> Vec<(String, usize, usize)> {
    let mut fields = vec![
        ("e_lfanew".to_string(), 0x3C, 4),
        ("NumberOfSections".to_string(), layout.coff + 2, 2),
        ("PointerToSymbolTable".to_string(), layout.coff + 8, 4),
        ("NumberOfSymbols".to_string(), layout.coff + 12, 4),
        ("SizeOfOptionalHeader".to_string(), layout.coff + 16, 2),
        ("AddressOfEntryPoint".to_string(), layout.opt + 16, 4),
        ("SectionAlignment".to_string(), layout.opt + 32, 4),
        ("FileAlignment".to_string(), layout.opt + 36, 4),
        ("SizeOfImage".to_string(), layout.opt + 56, 4),
        ("SizeOfHeaders".to_string(), layout.opt + 60, 4),
    ];
    let number_of_rva_and_sizes = if layout.is_64bit {
        layout.opt + 108
    } else {
        layout.opt + 92
    };
    fields.push((
        "NumberOfRvaAndSizes".to_string(),
        number_of_rva_and_sizes,
        4,
    ));
    for s in 0..layout.number_of_sections.min(4) {
        let h = layout.sections + s * 40;
        for (name, off) in [
            ("VirtualSize", 8),
            ("VirtualAddress", 12),
            ("SizeOfRawData", 16),
            ("PointerToRawData", 20),
        ] {
            fields.push((format!("section {s} {name}"), h + off, 4));
        }
    }
    fields
}

#[test]
fn extreme_header_values_are_an_error_or_a_valid_rewrite_never_a_panic() {
    let td = common::test_dir();
    let input = td.path().join("hostile.exe");
    let output = td.path().join("out.exe");
    let mut cases = 0;
    for bits in [64u32, 32] {
        let Some(original) = small_program(bits) else {
            continue;
        };
        let layout = common::pe_layout(original);
        for (name, off, width) in header_fields(&layout) {
            for value in [0u64, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF] {
                if width == 2 && value > 0xFFFF {
                    continue;
                }
                let mut data = original.to_vec();
                data[off..off + width].copy_from_slice(&value.to_le_bytes()[..width]);
                std::fs::write(&input, &data).unwrap();
                let _ = std::fs::remove_file(&output);
                let result = catch_unwind(AssertUnwindSafe(|| rewrite(&config(&input, &output))));
                assert!(
                    result.is_ok(),
                    "{bits}-bit: the rewrite panicked with {name} set to {value:#x}"
                );
                cases += 1;
            }
        }
        // Files cut short anywhere in the headers and the first section.
        for len in (0..0x700usize).step_by(0x40).chain([original.len() - 1]) {
            std::fs::write(&input, &original[..len.min(original.len())]).unwrap();
            let result = catch_unwind(AssertUnwindSafe(|| rewrite(&config(&input, &output))));
            assert!(
                result.is_ok(),
                "{bits}-bit: the rewrite panicked on a file cut to {len:#x} bytes"
            );
            cases += 1;
        }
    }
    eprintln!("{cases} hostile-header cases");
}
