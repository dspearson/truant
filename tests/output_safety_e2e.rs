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

/// The dynamic section of this input ends at its first entry, and more entries lie behind
/// that end. A loader does not read them in the input, and it does not read them in the
/// output: the output's own entry does not go where the end was. (It did, and brought them
/// to life: the image that came of it was refused, because nothing could load it.) The
/// previous output is replaced, with no temporary files left next to it.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn entries_behind_the_end_of_a_dynamic_section_stay_dead() {
    use goblin::elf::dynamic::{DT_INIT, DT_NULL};

    let dir = test_dir();
    let input = dir.path().join("hostile.so");
    std::fs::copy("tests/fixtures/elf_entries_behind_dynamic_end.so", &input).unwrap();
    let out = dir.path().join("out.so");
    std::fs::write(&out, b"previous contents").unwrap();
    let before = dir_entries(dir.path());

    truant::rewrite(&coverage_config(&input, &out)).expect("the input can be rewritten");
    assert_eq!(before, dir_entries(dir.path()), "no stray temporary files");

    let original = std::fs::read(&input).unwrap();
    let rewritten = std::fs::read(&out).unwrap();
    let section = |image: &[u8]| {
        let elf = goblin::elf::Elf::parse(image).unwrap();
        let header = elf
            .program_headers
            .iter()
            .find(|ph| ph.p_type == goblin::elf::program_header::PT_DYNAMIC)
            .expect("a dynamic section");
        let tags: Vec<u64> = elf.dynamic.unwrap().dyns.iter().map(|d| d.d_tag).collect();
        (header.file_range(), tags)
    };
    let (was_at, was) = section(&original);
    assert_eq!(was, [DT_NULL], "the input: nothing before the end");
    let (is_at, is) = section(&rewritten);
    assert_eq!(
        is,
        [DT_INIT, DT_NULL],
        "the output: its own entry, and the end"
    );
    assert_ne!(is_at, was_at, "the section the loader reads is another one");
    assert_eq!(
        rewritten[was_at.clone()],
        original[was_at],
        "the entries of the input are where they were, and as they were"
    );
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
