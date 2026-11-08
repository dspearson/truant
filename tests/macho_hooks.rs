//! Hooks and reach in Mach-O files: what a rewrite reports, and what it refuses.
//!
//! Static-only (no Darwin loader here): synthetic files go through `truant::rewrite`.

mod common;

use std::path::Path;

use common::*;
use truant::{RewriteConfig, rewrite};

/// Hook `_main` with the given shellcode (two hooks on the same target are chained).
fn hook_file(dir: &Path, shellcode: &str, count: usize) -> std::path::PathBuf {
    let one = format!("[[hook]]\ntarget = \"_main\"\nmode = \"pre\"\nshellcode = [{shellcode}]\n");
    write_hooks(dir, "hooks", &one.repeat(count))
}

/// Put `__LINKEDIT`, and with it the segment the rewrite adds, `vmaddr` into the image.
fn move_linkedit(built: &mut Built, vmaddr: u64) {
    let at = built
        .order
        .iter()
        .position(|l| *l == Lc::LinkEdit)
        .expect("the file has __LINKEDIT");
    let off = built.lc_offsets[at] + 24;
    built.bytes[off..off + 8].copy_from_slice(&vmaddr.to_le_bytes());
}

fn run(built: &Built, edit: impl FnOnce(&mut RewriteConfig, &Path)) -> Result<(), String> {
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let mut config = coverage_config(&input, &output);
    edit(&mut config, dir.path());
    match rewrite(&config) {
        Ok(_) => Ok(()),
        Err(e) => {
            assert!(
                !output.exists(),
                "a failed rewrite must not leave an output"
            );
            Err(format!("{e:#}"))
        }
    }
}

fn exe_with_symbols() -> Built {
    let b = MachoBuilder::exe_x86_64();
    let t = b.text_va();
    b.symbol("_main", t).symbol("_helper", t + 0x40).build()
}

#[test]
fn hooks_on_one_target_are_all_counted() {
    // Hooks that share a target are served by one trampoline; each of them is applied.
    let built = exe_with_symbols();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let mut config = coverage_config(&input, &output);
    config.hooks = Some(hook_file(dir.path(), "0x90, 0xC3", 2));
    let result = rewrite(&config).expect("two hooks on one target");
    assert_eq!(result.hooks_applied, 2);
}

#[test]
fn a_segment_out_of_reach_of_the_code_is_refused() {
    // The new segment goes where __LINKEDIT was. 4 GiB above __text, a 32-bit jump cannot
    // reach it; the displacements used to be truncated.
    let mut built = exe_with_symbols();
    let base = 0x1_0000_0000u64;
    move_linkedit(&mut built, base + 0x1_0000_0000);
    let error = run(&built, |_, _| {}).expect_err("out of reach");
    assert!(error.contains("in reach of the original"), "{error}");
    assert!(error.contains("GiB"), "{error}");
}

#[test]
fn a_segment_just_within_reach_is_accepted() {
    let mut built = exe_with_symbols();
    let base = 0x1_0000_0000u64;
    move_linkedit(&mut built, base + 0x7000_0000);
    run(&built, |_, _| {}).expect("1.75 GiB is within reach");
}

#[cfg(feature = "aarch64")]
#[test]
fn a_hook_that_cannot_branch_to_its_trampoline_is_an_error() {
    // An arm64 branch reaches 128 MiB. With the new segment 256 MiB away the hook cannot be
    // installed; that used to be a warning, and the rewrite reported success without it.
    let b = MachoBuilder::exe_arm64();
    let t = b.text_va();
    let mut built = b.symbol("_main", t).symbol("_helper", t + 0x40).build();
    move_linkedit(&mut built, 0x1_0000_0000 + 0x1000_0000);
    let error = run(&built, |config, dir| {
        config.no_coverage = true;
        // nop ; ret
        config.hooks = Some(hook_file(
            dir,
            "0x1F, 0x20, 0x03, 0xD5, 0xC0, 0x03, 0x5F, 0xD6",
            1,
        ));
    })
    .expect_err("the hook cannot be installed");
    assert!(error.contains("hook at 0x"), "{error}");
}
