//! The rewritten code must be within reach of the code it patches.
//!
//! The rewrite adds a segment after the last existing one. A `JMP rel32` spans 2 GiB, so a
//! binary with a multi-gigabyte `.bss` leaves the new code out of reach. The displacement
//! used to be truncated silently: the rewrite reported success and the output crashed (or
//! hooks were "applied" without taking effect). It must now be an error.

mod common;

use common::*;

const BIG_BSS: &str = include_str!("fixtures/big_bss.c");

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_segment_beyond_two_gib_is_refused_with_an_explanation() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    // ~3 GiB of zero-initialised data lands in .lbss with the medium code model.
    let original = compile_bin_flags(dir.path(), "bigbss", BIG_BSS, &["-O1", "-mcmodel=medium"]);

    // Coverage.
    let out = dir.path().join("bigbss.cov");
    let err = truant::rewrite(&coverage_config(&original, &out)).expect_err("must be refused");
    let msg = format!("{err:#}");
    assert!(msg.contains("GiB") && msg.contains("32-bit"), "{msg}");
    assert!(
        !out.exists(),
        "a refused rewrite must not leave an output file"
    );

    // Hooks without coverage fail the same way, and report it.
    let hooks = write_hooks(
        dir.path(),
        "bigbss",
        "[[hook]]\ntarget = \"main\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
    );
    let out = dir.path().join("bigbss.hook");
    let mut config = coverage_config(&original, &out);
    config.hooks = Some(hooks);
    config.no_coverage = true;
    let err = truant::rewrite(&config).expect_err("must be refused");
    assert!(format!("{err:#}").contains("GiB"), "{err:#}");
    assert!(!out.exists());
}
