//! A dry run says what a rewrite would say.
//!
//! `--dry-run` checks the options, the hooks and the patch plan and writes nothing. It
//! used to stop in front of the step that makes the new image, and some refusals only
//! come from there: a hook whose first instruction cannot be moved to where the code of
//! the hook goes, and a Mach-O header without room for the new load commands. A dry run
//! accepted both, and the rewrite that followed failed.
#![cfg(feature = "aarch64")]

mod aarch64_common;
mod common;

use aarch64_common::*;
use truant::rewrite;

/// `tbz w0, #0, .+8`: a test of one bit and a branch that reaches 32 KiB.
const TBZ_W0_BIT0_OVER_ONE: u32 = 0x3600_0040;
/// `mov w8, #94` and `svc #0`: exit_group.
const EXIT: [u32; 2] = [0x5280_0BC8, 0xD400_0001];
/// A handler that returns at once.
const RET_SHELLCODE: &str = "[0xC0, 0x03, 0x5F, 0xD6]";

/// What a dry run of the same rewrite says: the error, or nothing.
fn dry_run_error(elf: &[u8], hooks: &std::path::Path) -> Option<String> {
    let dir = tempfile::tempdir().expect("temp dir");
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, elf).expect("write input");
    let mut cfg = config(&input, &output);
    cfg.hooks = Some(hooks.to_path_buf());
    cfg.dry_run = true;
    let said = rewrite(&cfg).err().map(|e| format!("{e:#}"));
    assert!(!output.exists(), "a dry run writes nothing");
    said
}

/// A hook on a function that begins with a test-and-branch: the instruction goes into the
/// code of the hook, which lies further from the function than such a branch reaches.
/// The rewrite refuses that, and so does the dry run, in the same words.
#[test]
fn a_hook_that_the_rewrite_refuses_is_refused_by_the_dry_run() {
    // _start: bl f; exit_group.  f: tbz w0, #0, over; nop; over: ret
    let text = words(&[
        0x9400_0003, // bl f
        EXIT[0],
        EXIT[1],
        TBZ_W0_BIT0_OVER_ONE,
        NOP,
        RET,
    ]);
    let f = TEXT_VA + 12;
    let elf = build_elf(
        &text,
        TEXT_VA,
        &[Sym::func("_start", TEXT_VA, 12), Sym::func("f", f, 12)],
    );
    let dir = tempfile::tempdir().expect("temp dir");
    let spec = common::write_hooks(
        dir.path(),
        "hook",
        &format!("[[hook]]\ntarget = \"{f:#x}\"\nmode = \"pre\"\nshellcode = {RET_SHELLCODE}\n"),
    );

    let refused = rewrite_error(&elf, |c| c.hooks = Some(spec.clone()));
    assert!(
        refused.contains("TBZ/TBNZ relocation out of range"),
        "{refused}"
    );
    let dry =
        dry_run_error(&elf, &spec).expect("the dry run accepts a hook that the rewrite refuses");
    assert_eq!(dry, refused);

    // A hook that the rewrite takes is taken by the dry run: the same function with a
    // first instruction that can be moved anywhere.
    let text = words(&[0x9400_0003, EXIT[0], EXIT[1], NOP, NOP, RET]);
    let elf = build_elf(
        &text,
        TEXT_VA,
        &[Sym::func("_start", TEXT_VA, 12), Sym::func("f", f, 12)],
    );
    let (result, _) = rewrite_bytes(&elf, |c| c.hooks = Some(spec.clone())).expect("a hook");
    assert_eq!(result.hooks_applied, 1);
    assert_eq!(dry_run_error(&elf, &spec), None);
}

/// A Mach-O file whose header has no room for the load commands of the new segments is
/// refused by the rewrite; the dry run says the same.
#[test]
fn a_header_without_room_is_refused_by_the_dry_run() {
    use common::*;
    let built = MachoBuilder::exe_arm64().slack(48).build();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();

    let refused = rewrite(&coverage_config(&input, &output))
        .err()
        .map(|e| format!("{e:#}"))
        .expect("the rewrite must not succeed");
    assert!(
        refused.contains("insufficient load command space"),
        "{refused}"
    );

    let mut cfg = coverage_config(&input, &output);
    cfg.dry_run = true;
    let dry = rewrite(&cfg)
        .err()
        .map(|e| format!("{e:#}"))
        .expect("the dry run accepts a file that the rewrite refuses");
    assert_eq!(dry, refused);
    assert!(!output.exists(), "a dry run writes nothing");

    // With room, both are content.
    let built = MachoBuilder::exe_arm64().build();
    std::fs::write(&input, &built.bytes).unwrap();
    let mut cfg = coverage_config(&input, &output);
    cfg.dry_run = true;
    let planned = rewrite(&cfg).expect("a dry run of a file with room");
    assert!(!output.exists(), "a dry run writes nothing");
    let done = rewrite(&coverage_config(&input, &output)).expect("a rewrite of a file with room");
    assert_eq!(planned.blocks_instrumented, done.blocks_instrumented);
}
