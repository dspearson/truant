//! The heap sanitiser companion DLL of a PE file: how the import that loads it is added, and
//! what the rewrite leaves behind when that goes wrong.

mod common;

use std::path::Path;

use truant::{RewriteConfig, rewrite};

const SRC: &str = r#"
#include <stdlib.h>
#include <stdio.h>
int main(void) {
    char *p = (char *)malloc(64);
    if (!p) return 1;
    p[0] = 'A';
    printf("%c\n", p[0]);
    free(p);
    return 0;
}
"#;

fn heap_san_config(input: &Path, output: &Path) -> RewriteConfig {
    let mut cfg = common::coverage_config(input, output);
    cfg.heap_san = true;
    cfg
}

fn dir_listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The companion DLL must load on a Windows system that has no MinGW installed: nothing
/// but system DLLs in its import table. The 32-bit build used to import
/// `libgcc_s_dw2-1.dll` (64-bit arithmetic helpers), so the loader refused to start the
/// rewritten program (STATUS_DLL_NOT_FOUND, exit status 53 under Wine).
#[test]
fn the_companion_dll_imports_only_system_dlls() {
    for bits in [64, 32] {
        if !common::mingw_available() || (bits == 32 && !common::mingw32_available()) {
            eprintln!("SKIP: no MinGW compiler for {bits}-bit Windows");
            continue;
        }
        let td = common::test_dir();
        let input = common::compile_pe_with(td.path(), "heap", SRC, bits, &["-O1"]).unwrap();
        let output = td.path().join("heap_out.exe");
        let result = rewrite(&heap_san_config(&input, &output)).expect("heap-san rewrite");
        let dll = result.preload_lib_path.expect("a companion DLL");

        let bytes = std::fs::read(&dll).unwrap();
        let pe = goblin::pe::PE::parse(&bytes).expect("the companion DLL parses");
        assert!(!pe.libraries.is_empty(), "{bits}-bit: no imports at all?");
        for library in &pe.libraries {
            let name = library.to_ascii_lowercase();
            let system = ["kernel32.dll", "msvcrt.dll", "ucrtbase.dll", "ntdll.dll"]
                .contains(&name.as_str())
                || name.starts_with("api-ms-win-");
            assert!(
                system,
                "{bits}-bit companion DLL imports {library}, which Windows does not ship \
                 (all imports: {:?})",
                pe.libraries
            );
        }
    }
}

#[test]
fn heap_san_rewrite_writes_the_output_once_with_its_import() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let input = common::compile_pe_with(td.path(), "heap", SRC, 64, &["-s", "-O1"]).unwrap();
    let outdir = td.path().join("out");
    std::fs::create_dir(&outdir).unwrap();
    let output = outdir.join("heap_out.exe");

    let result = rewrite(&heap_san_config(&input, &output)).expect("heap-san rewrite");
    let dll = result.preload_lib_path.expect("a companion DLL");
    assert!(dll.exists());

    // Nothing but the output and the DLL: no temporary file from a second write.
    assert_eq!(
        dir_listing(&outdir),
        vec![
            "heap_out.exe".to_string(),
            "heap_out.exe.heap_san.dll".to_string()
        ]
    );
    // The file that was written carries the new section that holds the import.
    let data = std::fs::read(&output).unwrap();
    let ctx = truant::pe::PeContext::parse(&data).unwrap();
    assert!(ctx.sections.iter().any(|s| s.name == ".idata2"));
    assert!(ctx.sections.iter().any(|s| s.name == ".trcov"));
}

#[test]
fn the_sidecar_sanitiser_is_refused_for_pe_files() {
    // There is no Windows sidecar runtime: the flag used to write a companion DLL that does
    // not do what it says. It is an error now, and nothing is written.
    for bits in [64u32, 32] {
        if bits == 64 && !common::mingw_available() || bits == 32 && !common::mingw32_available() {
            eprintln!("SKIP: no MinGW compiler for {bits}-bit PE");
            continue;
        }
        let td = common::test_dir();
        let input = common::compile_pe_with(td.path(), "sidecar", SRC, bits, &["-s", "-O1"])
            .expect("MinGW compile failed");
        let outdir = td.path().join("out");
        std::fs::create_dir(&outdir).unwrap();
        let output = outdir.join("sidecar_out.exe");
        let mut cfg = common::coverage_config(&input, &output);
        cfg.sidecar_san = true;
        let err = rewrite(&cfg).expect_err("--sidecar-san must be refused for a PE file");
        assert!(
            matches!(err, truant::TruantError::InvalidConfig(_)),
            "{bits}-bit: expected an invalid-configuration error, got: {err:#}"
        );
        let msg = format!("{err:#}");
        assert!(
            msg.contains("--sidecar-san") && msg.contains("PE"),
            "{bits}-bit: unhelpful error: {msg}"
        );
        assert_eq!(
            dir_listing(&outdir),
            Vec::<String>::new(),
            "{bits}-bit: a refused rewrite must leave nothing behind"
        );
    }
}

#[test]
fn a_failed_import_injection_leaves_no_output_and_no_companion() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let td = common::test_dir();
    let input = common::compile_pe_with(td.path(), "heap_full", SRC, 64, &["-s", "-O1"]).unwrap();
    let mut data = std::fs::read(&input).unwrap();
    // Leave room for the `.trcov` header and nothing else: the section the import needs
    // does not fit, and there is nothing expendable to strip.
    assert!(common::rename_section(&mut data, ".reloc", ".relocx"));
    let mut n = 0;
    while common::free_section_slots(&data) > 1 {
        common::add_virtual_section(&mut data, &format!(".fill{n}"), 0x1000);
        n += 1;
    }
    let tight = td.path().join("tight.exe");
    std::fs::write(&tight, &data).unwrap();

    let outdir = td.path().join("out");
    std::fs::create_dir(&outdir).unwrap();
    let output = outdir.join("tight_out.exe");
    let err = rewrite(&heap_san_config(&tight, &output)).expect_err("injection has no room");
    let msg = format!("{err:#}");
    assert!(msg.contains("import"), "unexpected error: {msg}");
    assert_eq!(
        dir_listing(&outdir),
        Vec::<String>::new(),
        "a failed rewrite must leave neither an output nor a companion DLL"
    );
}
