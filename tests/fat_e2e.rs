//! Fat (universal) containers: `src/fat.rs`.
//!
//! Unlike the rest of the Mach-O work these run for real: the container is only bytes, and
//! the slices are synthetic Mach-O files that `truant::rewrite` can process on any host.
//! A universal file needs an arm64 slice, hence the feature.
#![cfg(feature = "aarch64")]

mod common;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use common::*;
use truant::{RewriteConfig, rewrite};

/// An x86-64 and an arm64 executable whose `__text` starts at the same address, each with
/// `_main` at its start and `_helper` 0x40 bytes in, and the fat file holding both.
/// Returns (fat bytes, text address).
fn universal() -> (Vec<u8>, u64) {
    let x = MachoBuilder::exe_x86_64();
    let a = MachoBuilder::exe_arm64();
    assert_eq!(x.text_va(), a.text_va());
    let va = x.text_va();
    let x86 = x
        .symbol("_main", va)
        .symbol("_helper", va + 0x40)
        .build()
        .bytes;
    let arm = a
        .symbol("_main", va)
        .symbol("_helper", va + 0x40)
        .build()
        .bytes;
    let fat = build_fat(
        &[
            FatSliceSpec::new(CPU_X86_64, 3, 12, x86),
            FatSliceSpec::new(CPU_ARM64, 0, 14, arm),
        ],
        false,
    );
    (fat, va)
}

struct Fixture {
    dir: tempfile::TempDir,
    input: PathBuf,
    output: PathBuf,
}

fn fixture(fat: &[u8]) -> Fixture {
    let dir = test_dir();
    let input = dir.path().join("app");
    let output = dir.path().join("app.out");
    std::fs::write(&input, fat).unwrap();
    Fixture { dir, input, output }
}

fn config(f: &Fixture) -> RewriteConfig {
    coverage_config(&f.input, &f.output)
}

fn names_in(dir: &Path) -> BTreeSet<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect()
}

fn slice_bytes<'a>(file: &'a [u8], e: &FatEntry) -> &'a [u8] {
    &file[e.offset..e.offset + e.size]
}

#[test]
fn dry_run_analyses_every_slice_and_writes_nothing() {
    let (fat, _) = universal();
    let f = fixture(&fat);
    let mut cfg = config(&f);
    cfg.dry_run = true;
    let result = rewrite(&cfg).expect("dry run of a fat binary");

    assert!(result.output_path.is_none(), "a dry run has no output path");
    assert!(!f.output.exists(), "a dry run must not write the output");
    assert_eq!(
        names_in(f.dir.path()),
        BTreeSet::from(["app".to_string()]),
        "nothing else may be created next to the input"
    );

    // Each slice contributed its blocks: compare with a dry run of each thin file.
    let entries = parse_fat(&fat).unwrap();
    let mut expected = 0;
    for e in &entries {
        let thin_dir = test_dir();
        let thin = thin_dir.path().join("thin");
        std::fs::write(&thin, slice_bytes(&fat, e)).unwrap();
        let mut c = coverage_config(&thin, &thin_dir.path().join("out"));
        c.dry_run = true;
        expected += rewrite(&c).unwrap().blocks_instrumented;
    }
    assert!(expected > 0);
    assert_eq!(result.blocks_instrumented, expected);
}

#[test]
fn rewrite_keeps_the_container_layout_and_every_slice_valid() {
    let (fat, _) = universal();
    let f = fixture(&fat);
    let result = rewrite(&config(&f)).expect("fat rewrite");
    assert_eq!(result.output_path.as_deref(), Some(f.output.as_path()));

    let out = std::fs::read(&f.output).unwrap();
    let before = parse_fat(&fat).unwrap();
    let after = parse_fat(&out).expect("the output is a fat container");
    assert_eq!(after.len(), before.len());
    let mut previous_end = 8 + after.len() * 20;
    for (b, a) in before.iter().zip(&after) {
        assert_eq!(
            (b.cputype, b.cpusubtype, b.align),
            (a.cputype, a.cpusubtype, a.align)
        );
        assert_eq!(
            a.offset % (1usize << a.align),
            0,
            "slice offset keeps its alignment"
        );
        assert!(a.offset >= previous_end, "slices do not overlap");
        previous_end = a.offset + a.size;
        let problems = check_structure(slice_bytes(&out, a));
        assert!(
            problems.is_empty(),
            "cputype 0x{:x}: {problems:?}",
            a.cputype
        );
        assert!(
            a.size > b.size,
            "the slice gained the instrumentation segment"
        );
    }
    assert_eq!(previous_end, out.len());
    assert!(result.blocks_instrumented > 0);
}

#[test]
fn a_failing_slice_leaves_no_work_files_and_no_output() {
    // Slice 1 is a static archive, which cannot be rewritten.
    let x = MachoBuilder::exe_x86_64().build().bytes;
    let mut archive = b"!<arch>\n".to_vec();
    archive.extend_from_slice(&[b'x'; 100]);
    let fat = build_fat(
        &[
            FatSliceSpec::new(CPU_X86_64, 3, 12, x),
            FatSliceSpec::new(CPU_ARM64, 0, 14, archive),
        ],
        false,
    );
    let f = fixture(&fat);

    // The slices go through files in the temporary directory. The rewrite runs as a process
    // of its own with a temporary directory of its own, so what is left there is its doing:
    // the system's directory is shared with everything else that runs on the machine (a
    // second test run, for one, whose work files this test used to take for leaked ones).
    let run = |tmp: &Path| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_truant"))
            .arg(&f.input)
            .arg("-o")
            .arg(&f.output)
            .env("TMPDIR", tmp)
            .env("TMP", tmp)
            .env("TEMP", tmp)
            .output()
            .unwrap();
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let tmp = test_dir();
    let (code, stderr) = run(tmp.path());
    assert_eq!(code, Some(1), "{stderr}");
    assert!(
        stderr.contains("slice 1"),
        "the error names the slice: {stderr}"
    );
    assert!(!f.output.exists());
    assert_eq!(names_in(f.dir.path()).len(), 1, "only the input remains");
    assert_eq!(
        names_in(tmp.path()),
        BTreeSet::new(),
        "work files were left in the temporary directory"
    );

    // The check above means something only if that directory is where the work files go:
    // without it the rewrite cannot even start.
    let (code, stderr) = run(&tmp.path().join("missing"));
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("temporary directory"), "{stderr}");
    assert!(!f.output.exists());
}

#[test]
fn sanitiser_flags_reach_every_slice() {
    // --heap-san and --sidecar-san exclude each other. Only the slices' own rewrite checks
    // that, so an error here proves both flags were passed on (they used to be dropped).
    let (fat, _) = universal();
    let f = fixture(&fat);
    let mut cfg = config(&f);
    cfg.heap_san = true;
    cfg.sidecar_san = true;
    let err = rewrite(&cfg).expect_err("conflicting sanitiser flags");
    assert!(
        format!("{err:#}").contains("mutually exclusive"),
        "unexpected error: {err:#}"
    );
    assert!(!f.output.exists());
}

#[test]
fn persistent_mode_and_defer_reach_every_slice() {
    let (fat, va) = universal();
    let f = fixture(&fat);
    let mut cfg = config(&f);
    cfg.forkserver = true;
    cfg.persistent_addr = Some(va + 0x20);
    cfg.defer = true;
    let result = rewrite(&cfg).expect("persistent fat rewrite");
    assert!(result.persistent_mode);

    let out = std::fs::read(&f.output).unwrap();
    for e in parse_fat(&out).unwrap() {
        let slice = slice_bytes(&out, &e);
        let parsed = Parsed::parse(slice).unwrap();
        let text = parsed.segment("__TEXT").unwrap().sections[0].offset as usize;
        let site = &slice[text + 0x20..text + 0x24];
        if e.cputype == CPU_X86_64 {
            assert_eq!(
                site[0], 0xE9,
                "x86-64 slice: persistent entry is a jmp to the wrapper"
            );
        } else {
            let word = u32::from_le_bytes(site.try_into().unwrap());
            assert_eq!(
                word >> 26,
                0b000101,
                "arm64 slice: persistent entry is a b to the wrapper"
            );
        }
    }
}

#[test]
fn defer_without_a_persistent_address_is_still_refused() {
    let (fat, _) = universal();
    let f = fixture(&fat);
    let mut cfg = config(&f);
    cfg.forkserver = true;
    cfg.defer = true;
    assert!(rewrite(&cfg).is_err());
    assert!(!f.output.exists());
}

#[test]
fn hooks_applied_are_counted_for_every_slice() {
    let (fat, _) = universal();
    let f = fixture(&fat);
    let hooks = write_hooks(
        f.dir.path(),
        "hooks",
        "[[hook]]\ntarget = \"_main\"\nmode = \"pre\"\nshellcode = [0x90, 0xC3]\n",
    );
    let mut cfg = config(&f);
    cfg.hooks = Some(hooks);
    let result = rewrite(&cfg).expect("fat rewrite with a hook");
    assert_eq!(
        result.hooks_applied, 2,
        "one hook in each of the two slices"
    );
    assert!(result.blocks_instrumented > 0);
}

#[test]
fn a_slice_that_is_the_container_itself_is_refused() {
    // Slice 0 spans the whole file, header included. Rewriting it means rewriting the same
    // fat file again, without end: this used to overflow the stack.
    let mut b = vec![0u8; 64];
    b[0..8].copy_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE, 0, 0, 0, 1]);
    b[8..12].copy_from_slice(&CPU_X86_64.to_be_bytes());
    b[12..16].copy_from_slice(&3u32.to_be_bytes());
    b[16..20].copy_from_slice(&0u32.to_be_bytes()); // offset
    b[20..24].copy_from_slice(&64u32.to_be_bytes()); // size
    b[24..28].copy_from_slice(&12u32.to_be_bytes());
    let f = fixture(&b);
    let err = rewrite(&config(&f)).expect_err("self-referential fat file");
    assert!(format!("{err:#}").contains("slice 0"), "{err:#}");
    assert!(!f.output.exists());
}

#[test]
fn a_slice_that_is_a_fat_container_is_refused() {
    // The slice sits after the header, but is itself a fat file.
    let inner = build_fat(
        &[FatSliceSpec::new(CPU_X86_64, 3, 12, vec![0u8; 32])],
        false,
    );
    let outer = build_fat(&[FatSliceSpec::new(CPU_X86_64, 3, 12, inner)], false);
    let f = fixture(&outer);
    let err = rewrite(&config(&f)).expect_err("nested fat file");
    assert!(
        format!("{err:#}").contains("fat"),
        "the error says what is wrong: {err:#}"
    );
}

fn fat64_with(offset: u64, size: u64) -> Vec<u8> {
    let mut b = vec![0u8; 64];
    b[0..4].copy_from_slice(&0xCAFE_BABFu32.to_be_bytes());
    b[4..8].copy_from_slice(&1u32.to_be_bytes());
    b[8..12].copy_from_slice(&CPU_X86_64.to_be_bytes());
    b[12..16].copy_from_slice(&3u32.to_be_bytes());
    b[16..24].copy_from_slice(&offset.to_be_bytes());
    b[24..32].copy_from_slice(&size.to_be_bytes());
    b[32..36].copy_from_slice(&12u32.to_be_bytes());
    b
}

#[test]
fn fat64_offset_plus_size_overflow_is_an_error_not_a_panic() {
    for (offset, size) in [
        (0xFFFF_FFFF_FFFF_FF00u64, 0x200u64),
        (0x40, u64::MAX),
        (u64::MAX, u64::MAX),
        (0x7FFF_FFFF_FFFF_FFFF, 1),
    ] {
        let f = fixture(&fat64_with(offset, size));
        let err = rewrite(&config(&f)).expect_err(&format!("offset 0x{offset:x} size 0x{size:x}"));
        assert!(format!("{err:#}").contains("slice 0"), "{err:#}");
        assert!(!f.output.exists());
    }
}

#[test]
fn a_slice_inside_the_fat_header_is_refused() {
    let (fat, _) = universal();
    let mut bad = fat.clone();
    // Point slice 1 at offset 8, in the middle of the header table. Its descriptor starts at
    // 8 + 20 = 28: cputype, cpusubtype, then the offset.
    bad[36..40].copy_from_slice(&8u32.to_be_bytes());
    let f = fixture(&bad);
    let err = rewrite(&config(&f)).expect_err("slice overlapping the header");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("slice 1") && msg.contains("inside the fat header"),
        "{msg}"
    );
}

#[test]
fn a_slice_beyond_the_end_of_the_file_is_refused() {
    let (fat, _) = universal();
    let truncated = &fat[..fat.len() - 100];
    let f = fixture(truncated);
    let err = rewrite(&config(&f)).expect_err("slice beyond the end of the file");
    assert!(format!("{err:#}").contains("slice"), "{err:#}");
}

/// `--bisect` goes by the blocks of one program. A universal file is refused before the
/// test command is run and before anything is written.
#[test]
fn a_search_for_a_bad_patch_is_refused_for_a_universal_file() {
    let (fat, _) = universal();
    let f = fixture(&fat);
    let ran = f.dir.path().join("ran");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&f.input)
        .arg("-o")
        .arg(&f.output)
        .args(["--bisect", &format!("touch '{}'", ran.display())])
        .output()
        .expect("run truant");
    let said = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{said}");
    assert!(
        said.contains("is a universal binary") && said.contains("lipo -thin"),
        "{said}"
    );
    assert!(!ran.exists() && !f.output.exists());
}
