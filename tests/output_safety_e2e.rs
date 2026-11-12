//! Failed rewrites must fail loudly and leave nothing misleading behind.
//!
//! A hook that could not be applied used to be a warning: the rewrite exited 0 and the
//! output ran without the hook. A rewritten image that failed validation was written to
//! disk first, replacing any previous file. Neither may happen.

mod common;

use common::*;

// x86-64 assembly.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const HOOK_CALL_WINDOW: &str = include_str!("fixtures/hook_call_window.s");

fn dir_entries(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// `h` starts with a call. A pre-hook can carry that call into its trampoline, but a
/// post-hook cannot (code must run after it), so the hook cannot be applied.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_hook_that_cannot_be_applied_is_an_error_not_a_warning() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(
        dir.path(),
        "callwin",
        HOOK_CALL_WINDOW,
        &["-x", "assembler"],
    );

    // Pre-hook: the displaced call is rewritten to return into the original code.
    let pre = write_hooks(
        dir.path(),
        "pre",
        "[[hook]]\ntarget = \"h\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
    );
    let rewritten = dir.path().join("pre.out");
    let result = rewrite_hooked(&original, &rewritten, &pre);
    assert_eq!(result.hooks_applied, 1);
    assert_same_behaviour(&original, &rewritten, &[]);

    // Post-hook: refused. Nothing is written, and an existing file is left alone.
    let post = write_hooks(
        dir.path(),
        "post",
        "[[hook]]\ntarget = \"h\"\nmode = \"post\"\nshellcode = [0xC3]\n",
    );
    let out = dir.path().join("post.out");
    std::fs::write(&out, b"previous contents").unwrap();
    let mut config = coverage_config(&original, &out);
    config.hooks = Some(post);
    let err = truant::rewrite(&config).expect_err("an unapplicable hook must be an error");
    let msg = format!("{err:#}");
    assert!(msg.contains("0x") && msg.contains("call"), "{msg}");
    assert_eq!(std::fs::read(&out).unwrap(), b"previous contents");
}

/// An input whose patched image fails validation: the rewrite is refused and a previous
/// output is neither replaced nor accompanied by temporary files.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn an_invalid_rewritten_image_is_not_written() {
    let dir = test_dir();
    let input = dir.path().join("hostile.so");
    std::fs::copy("tests/fixtures/elf_output_fails_validation.so", &input).unwrap();
    let out = dir.path().join("out.so");
    std::fs::write(&out, b"previous contents").unwrap();
    let before = dir_entries(dir.path());

    let result = truant::rewrite(&coverage_config(&input, &out));
    assert!(result.is_err(), "the hostile input must not be accepted");
    assert_eq!(std::fs::read(&out).unwrap(), b"previous contents");
    assert_eq!(before, dir_entries(dir.path()), "no stray temporary files");
}

/// The counts in the result describe what was patched.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn reported_block_counts_match_the_patched_sites() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin(dir.path(), "counts", "int main(void) { return 0; }\n");
    let mut dry = coverage_config(&original, &dir.path().join("dry.out"));
    dry.dry_run = true;
    let detected = truant::rewrite(&dry).unwrap().blocks_instrumented;

    let result = rewrite_coverage(&original, &dir.path().join("counts.out"));
    assert_eq!(result.blocks_skipped, 0);
    assert_eq!(result.blocks_instrumented, detected);

    // Count the patched sites in the output: each is a JMP rel32 over a former block.
    let before = std::fs::read(&original).unwrap();
    let after = std::fs::read(dir.path().join("counts.out")).unwrap();
    let ctx = truant::elf::ElfContext::parse(&before).unwrap();
    let text = ctx.text.offset as usize..(ctx.text.offset + ctx.text.size) as usize;
    let changed_runs = before[text.clone()]
        .iter()
        .zip(&after[text])
        .fold((0usize, false), |(runs, inside), (a, b)| {
            match (a != b, inside) {
                (true, false) => (runs + 1, true),
                (false, _) => (runs, false),
                (true, true) => (runs, true),
            }
        })
        .0;
    assert!(
        changed_runs <= result.blocks_instrumented,
        "{changed_runs} patched runs for {} instrumented blocks",
        result.blocks_instrumented
    );
}
