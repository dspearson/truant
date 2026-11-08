//! Data in `__LINKEDIT` when the rewrite moves it: the load commands that point into it, and
//! the chained fixups.
//!
//! Static-only (no Darwin loader here): synthetic files go through `truant::rewrite` and the
//! result is read back with the inspector in `tests/common/macho_builder.rs`.

mod common;

use common::*;
use truant::rewrite;

/// Rewrite `bytes`; the output, or the error text.
fn run(
    bytes: &[u8],
    edit: impl FnOnce(&mut truant::RewriteConfig, &std::path::Path),
) -> Result<Vec<u8>, String> {
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, bytes).unwrap();
    let mut config = coverage_config(&input, &output);
    edit(&mut config, dir.path());
    match rewrite(&config) {
        Ok(_) => Ok(std::fs::read(&output).unwrap()),
        Err(e) => Err(format!("{e:#}")),
    }
}

fn kinds() -> Vec<(&'static str, MachoBuilder)> {
    let mut v = vec![
        ("x86_64 exe", MachoBuilder::exe_x86_64()),
        ("x86_64 dylib", MachoBuilder::dylib_x86_64()),
    ];
    if cfg!(feature = "aarch64") {
        v.push(("arm64 exe", MachoBuilder::exe_arm64()));
        v.push(("arm64 dylib", MachoBuilder::dylib_arm64()));
    }
    v
}

#[test]
fn every_linkedit_data_command_follows_its_data() {
    // The commands the loader and the tools read data through. Each blob is filled with a
    // value of its own, so that a command pointing at the wrong place shows.
    let extras = [
        Lc::ExportsTrie,
        Lc::SplitInfo,
        Lc::LinkerOptHint,
        Lc::DylibCodeSignDrs,
        Lc::AtomInfo,
        Lc::FunctionVariants,
        Lc::FunctionVariantFixups,
    ];
    for (name, mut b) in kinds() {
        for extra in &extras {
            if !b.order.contains(extra) {
                b.order.push(extra.clone());
            }
        }
        let t = b.text_va();
        let built = b.symbol("_main", t).build();
        let before = Parsed::parse(&built.bytes).unwrap();
        let out = run(&built.bytes, |_, _| {}).unwrap_or_else(|e| panic!("{name}: {e}"));
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{name}: {problems:?}");

        let after = Parsed::parse(&out).unwrap();
        let mut compared = 0;
        for cmd in lc::LINKEDIT_DATA {
            if cmd == lc::CODE_SIGNATURE || cmd == lc::DYLD_CHAINED_FIXUPS {
                continue; // removed, and rebuilt
            }
            let Some((old_off, size)) = before.linkedit_data(&built.bytes, cmd) else {
                continue;
            };
            let (new_off, new_size) = after
                .linkedit_data(&out, cmd)
                .unwrap_or_else(|| panic!("{name}: load command 0x{cmd:x} is gone"));
            assert_eq!(new_size, size, "{name}: 0x{cmd:x}");
            assert_eq!(
                &out[new_off..new_off + size],
                &built.bytes[old_off..old_off + size],
                "{name}: the data of load command 0x{cmd:x} is not where it points"
            );
            compared += 1;
        }
        assert!(compared >= 8, "{name}: only {compared} blobs were compared");
    }
}

fn import(name: &str, ordinal: u32, weak: bool, addend: i64) -> FixupImport {
    FixupImport {
        lib_ordinal: ordinal,
        weak,
        name: name.into(),
        addend,
    }
}

/// A file with chained fixups of the given import format and a data segment that has some.
fn chained_file(mut b: MachoBuilder, format: u32) -> Built {
    b = b.with_data().chained();
    let data_index = b
        .order
        .iter()
        .filter(|l| matches!(l, Lc::PageZero | Lc::Text | Lc::Data | Lc::LinkEdit))
        .position(|l| *l == Lc::Data)
        .expect("a data segment");
    // A __LINKEDIT whose size is not a multiple of 8: the rebuilt blob goes behind it.
    b.linkedit_pad = 0x43;
    b.fixups.imports_format = format;
    b.fixups.imports = vec![
        import("_printf", 1, false, 0),
        import("_getenv", 1, true, if format == 1 { 0 } else { 5 }),
        import("_longer_symbol_name_to_move_the_strings", 1, false, 0),
    ];
    b.fixups.data_segment = Some((data_index, 0));
    let t = b.text_va();
    b.symbol("_main", t).build()
}

#[test]
fn chained_fixups_of_every_import_format_survive_the_rewrite() {
    for format in [1u32, 2, 3] {
        for (name, b) in kinds() {
            let exe_x86 = name == "x86_64 exe";
            let built = chained_file(b, format);
            let out = run(&built.bytes, |_, _| {})
                .unwrap_or_else(|e| panic!("{name}, imports format {format}: {e}"));
            let problems = check_structure(&out);
            assert!(problems.is_empty(), "{name}, format {format}: {problems:?}");

            let before = Parsed::parse(&built.bytes).unwrap();
            let (old_off, old_size) = before
                .linkedit_data(&built.bytes, lc::DYLD_CHAINED_FIXUPS)
                .unwrap();
            let old = parse_chained_fixups(&built.bytes, old_off, old_size).unwrap();
            let after = Parsed::parse(&out).unwrap();
            let (new_off, new_size) = after.linkedit_data(&out, lc::DYLD_CHAINED_FIXUPS).unwrap();
            let new = parse_chained_fixups(&out, new_off, new_size)
                .unwrap_or_else(|e| panic!("{name}, format {format}: {e}"));

            assert_eq!(new.imports_format, format, "{name}");
            // The imports are what they were; an executable with a GOT gets one more.
            assert_eq!(
                &new.imports[..old.imports.len()],
                &old.imports[..],
                "{name}, format {format}"
            );
            if exe_x86 {
                let shmat = &new.imports[old.imports.len()];
                assert_eq!(shmat.name, "_shmat");
                assert_eq!(shmat.lib_ordinal, 1, "libSystem is the first dylib");
                assert_eq!(shmat.addend, 0);
                assert!(!shmat.weak);
                assert_eq!(new.imports.len(), old.imports.len() + 1);
            } else {
                assert_eq!(new.imports.len(), old.imports.len(), "{name}");
            }
            // One entry for every segment of the output, and the data segment keeps its own.
            assert_eq!(new.seg_count as usize, after.segments.len(), "{name}");
            let kept: Vec<_> = old.pointer_formats.iter().flatten().collect();
            let now: Vec<_> = new.pointer_formats.iter().flatten().collect();
            assert!(now.len() >= kept.len(), "{name}");
            // The blob is a linkedit-data blob, which dyld wants aligned to 8 bytes.
            assert_eq!(new_off % 8, 0, "{name}, format {format}: blob at {new_off}");
        }
    }
}

#[test]
fn hooks_without_coverage_still_describe_the_new_segment_to_the_fixups() {
    // The segment that holds the hook is added whether or not coverage is on; the chained
    // fixups must have an entry for it (dyld refuses a file where they do not).
    for (name, b) in kinds() {
        if name.contains("exe") && name.starts_with("x86") {
            continue; // the GOT import makes this one rebuild its fixups anyway
        }
        let built = chained_file(b, 1);
        let arm = name.starts_with("arm64");
        let shellcode = if arm {
            "0x1F, 0x20, 0x03, 0xD5, 0xC0, 0x03, 0x5F, 0xD6"
        } else {
            "0x90, 0xC3"
        };
        let out = run(&built.bytes, |config, dir| {
            config.no_coverage = true;
            config.hooks = Some(write_hooks(
                dir,
                "hooks",
                &format!(
                    "[[hook]]\ntarget = \"_main\"\nmode = \"pre\"\nshellcode = [{shellcode}]\n"
                ),
            ));
        })
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{name}: {problems:?}");
    }
}
