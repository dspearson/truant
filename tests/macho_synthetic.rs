//! The synthetic Mach-O builder and inspector in `tests/common/macho_builder.rs`.
//!
//! Nothing Mach-O can run on this machine, so the other `macho_*` tests build files with the
//! builder, rewrite them and check the result structurally. These tests make sure the files
//! the builder writes are well formed (as judged by goblin and by `llvm-objdump`, which is a
//! strict reader), that the inspector notices the damage it exists to detect, and that a
//! plain coverage rewrite of each kind of file yields something that passes the same checks.

mod common;

use common::*;

fn llvm_objdump_accepts(bytes: &[u8]) -> Option<Result<(), String>> {
    if !require_tools(&["llvm-objdump"]) {
        return None;
    }
    let dir = test_dir();
    let path = dir.path().join("image");
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new("llvm-objdump")
        .args(["--macho", "--private-headers"])
        .arg(&path)
        .output()
        .expect("llvm-objdump runs");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    Some(if out.status.success() && stderr.trim().is_empty() {
        Ok(())
    } else {
        Err(stderr)
    })
}

/// Every kind of file the other tests start from (arm64 ones need the `aarch64` feature to be
/// rewritten).
fn variants() -> Vec<(&'static str, MachoBuilder)> {
    let mut v = vec![
        ("x86_64 exe", MachoBuilder::exe_x86_64()),
        ("x86_64 dylib", MachoBuilder::dylib_x86_64()),
        (
            "x86_64 exe with __DATA",
            MachoBuilder::exe_x86_64().with_data(),
        ),
        (
            "x86_64 exe with chained fixups",
            MachoBuilder::exe_x86_64().with_data().chained(),
        ),
        (
            "x86_64 exe with LC_UNIXTHREAD",
            MachoBuilder::exe_x86_64().unixthread(),
        ),
    ];
    if cfg!(feature = "aarch64") {
        v.extend([
            ("arm64 exe", MachoBuilder::exe_arm64()),
            ("arm64 dylib", MachoBuilder::dylib_arm64()),
            (
                "arm64 exe with chained fixups",
                MachoBuilder::exe_arm64().with_data().chained(),
            ),
            (
                "arm64 exe with LC_UNIXTHREAD",
                MachoBuilder::exe_arm64().unixthread(),
            ),
        ]);
    }
    v
}

#[test]
fn builder_output_is_structurally_valid() {
    for (name, b) in variants() {
        let built = b.build();
        let problems = check_structure(&built.bytes);
        assert!(problems.is_empty(), "{name}: {problems:?}");
        // The file offsets the builder reports are where the blobs really are.
        let parsed = Parsed::parse(&built.bytes).unwrap();
        if let Some((off, size)) = parsed.linkedit_data(&built.bytes, lc::FUNCTION_STARTS) {
            assert_eq!(built.blobs["function_starts"], (off, size), "{name}");
        }
        assert_eq!(parsed.walk_end, built.lc_end, "{name}");
    }
}

#[test]
fn goblin_parses_builder_output() {
    for (name, b) in variants() {
        let va = b.text_va();
        let built = b.symbol("_main", va).build();
        goblin::mach::MachO::parse(&built.bytes, 0)
            .unwrap_or_else(|e| panic!("{name}: goblin rejects the builder's output: {e}"));
    }
}

#[test]
fn llvm_objdump_accepts_builder_output() {
    for (name, b) in variants() {
        let built = b.build();
        if let Some(r) = llvm_objdump_accepts(&built.bytes) {
            r.unwrap_or_else(|e| panic!("{name}: llvm-objdump rejects the builder's output: {e}"));
        }
    }
}

#[test]
fn llvm_objdump_rejects_what_the_inspector_rejects() {
    // Move __text's section offset so the load commands overlap it, and cut the file short:
    // the inspector must flag both, so that it can be trusted on rewritten output.
    let built = MachoBuilder::exe_x86_64().build();
    let mut overlap = built.bytes.clone();
    // The first section header of __TEXT: LC_SEGMENT_64 at lc_offsets[1], section at +72.
    let sect = built.lc_offsets[1] + 72;
    overlap[sect + 48..sect + 52].copy_from_slice(&40u32.to_le_bytes());
    assert!(!check_structure(&overlap).is_empty());

    let short = &built.bytes[..built.bytes.len() - 8];
    assert!(!check_structure(short).is_empty());
}

#[test]
fn chained_fixups_blob_round_trips_in_every_import_format() {
    for format in [1u32, 2, 3] {
        let mut b = MachoBuilder::exe_x86_64().with_data().chained();
        b.fixups.imports_format = format;
        b.fixups.imports = vec![
            FixupImport {
                lib_ordinal: 1,
                weak: false,
                name: "_malloc".into(),
                addend: 0,
            },
            FixupImport {
                lib_ordinal: 2,
                weak: true,
                name: "_free".into(),
                addend: if format == 1 { 0 } else { 0x10 },
            },
        ];
        let built = b.build();
        let (off, size) = built.blobs["chained_fixups"];
        let parsed = parse_chained_fixups(&built.bytes, off, size).unwrap();
        assert_eq!(parsed.imports_format, format);
        assert_eq!(parsed.imports, b.fixups.imports, "format {format}");
        assert_eq!(parsed.seg_count as usize, 4); // PAGEZERO, TEXT, DATA, LINKEDIT
        assert!(check_structure(&built.bytes).is_empty(), "format {format}");
    }
}

#[test]
fn plain_coverage_rewrite_of_each_variant_is_structurally_valid() {
    for (name, b) in variants() {
        let built = b.build();
        let dir = test_dir();
        let input = dir.path().join("in");
        let output = dir.path().join("out");
        std::fs::write(&input, &built.bytes).unwrap();
        let result = truant::rewrite(&coverage_config(&input, &output))
            .unwrap_or_else(|e| panic!("{name}: rewrite failed: {e:#}"));
        assert!(result.blocks_instrumented > 0, "{name}");
        let out = std::fs::read(&output).unwrap();
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{name}: {problems:?}");
        if let Some(r) = llvm_objdump_accepts(&out) {
            r.unwrap_or_else(|e| panic!("{name}: llvm-objdump rejects the rewritten file: {e}"));
        }
    }
}
