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

/// Every field of a dynamic section, of the program header that names it and of its
/// section header, set to values that are wrong in different ways; then a rewrite that
/// has to change the section (init code for coverage, and a companion library to name).
/// Whatever the input, the patcher refuses it or makes an image that can be read again.
/// It never panics: a section header that put the section at the end of the address
/// space did that, and a second entry for the string table sent the name of the companion
/// into a table that was none.
///
/// (The patcher is called directly: the fuzz targets have no hooks, and without a handler
/// from a library no companion is named.)
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_damaged_dynamic_section_is_refused_or_rewritten_into_an_image_that_parses() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use truant::patcher::InstrumentationOptions;

    if !require_tools(&["gcc"]) {
        return;
    }
    const LIBRARY: &str = "__attribute__((noinline)) int in_library(int x) {\n    int s = 0;\n    for (int i = 0; i < x + 3; i++) s += i * x;\n    return s * 2 + 1;\n}\n";
    let dir = test_dir();
    // With spare entries behind its end, without, and (GNU ld) without an end.
    let mut inputs = Vec::new();
    for (name, spare) in [("spare", None), ("full", Some(1)), ("no end", Some(0))] {
        let source = dir.path().join("library.c");
        std::fs::write(&source, LIBRARY).unwrap();
        let library = dir.path().join("library.so");
        let mut gcc = std::process::Command::new("gcc");
        gcc.args(["-shared", "-fPIC", "-o"])
            .arg(&library)
            .arg(&source);
        if let Some(count) = spare {
            gcc.arg(format!("-Wl,--spare-dynamic-tags={count}"));
        }
        if gcc.output().is_ok_and(|out| out.status.success()) {
            inputs.push((name, std::fs::read(&library).unwrap()));
        }
    }
    assert!(!inputs.is_empty(), "no library could be built");
    let hooks = write_hooks(
        dir.path(),
        "h",
        "[hooks]\nlibrary = \"/nonexistent/handlers.so\"\n\
         [[hook]]\ntarget = \"in_library\"\nmode = \"pre\"\nhandler = \"on_it\"\n",
    );
    let config = truant::hooks::parse_hook_config(&hooks).unwrap();
    let generator = truant::X86_64TrampolineGenerator::new();

    let (mut tried, mut patched, mut refused) = (0usize, 0usize, 0usize);
    let mut panicked: Vec<String> = Vec::new();
    let mut unreadable: Vec<String> = Vec::new();
    for (name, good) in &inputs {
        let elf = goblin::elf::Elf::parse(good).unwrap();
        let program_header = elf.header.e_phoff as usize
            + 56 * elf
                .program_headers
                .iter()
                .position(|ph| ph.p_type == goblin::elf::program_header::PT_DYNAMIC)
                .expect("PT_DYNAMIC");
        let (index, section) = elf
            .section_headers
            .iter()
            .enumerate()
            .find(|(_, sh)| sh.sh_type == goblin::elf::section_header::SHT_DYNAMIC)
            .expect(".dynamic");
        let section_header = elf.header.e_shoff as usize + 64 * index;
        let entries = section.sh_offset as usize;

        // (what, file offset of the 64-bit field)
        let mut fields: Vec<(String, usize)> = Vec::new();
        for entry in 0..section.sh_size as usize / 16 {
            fields.push((format!("tag of entry {entry}"), entries + entry * 16));
            fields.push((format!("value of entry {entry}"), entries + entry * 16 + 8));
        }
        for (what, at) in [
            ("p_offset", 8),
            ("p_vaddr", 16),
            ("p_filesz", 32),
            ("p_memsz", 40),
        ] {
            fields.push((format!("{what} of PT_DYNAMIC"), program_header + at));
        }
        for (what, at) in [("sh_addr", 16), ("sh_offset", 24), ("sh_size", 32)] {
            fields.push((format!("{what} of .dynamic"), section_header + at));
        }
        let size = good.len() as u64;
        for (what, at) in &fields {
            let was = u64::from_le_bytes(good[*at..*at + 8].try_into().unwrap());
            // Tags that matter (DT_NULL, DT_NEEDED, DT_STRTAB, DT_SYMTAB, DT_STRSZ, DT_INIT),
            // neighbours of the value, the ends of the file and of the address space.
            let values = [
                0,
                1,
                5,
                6,
                10,
                12,
                was.wrapping_add(1),
                was.wrapping_sub(1),
                was.wrapping_add(16),
                was.wrapping_sub(16),
                was ^ (1 << 63),
                size - 8,
                size - 1,
                size,
                size + 1,
                i64::MAX as u64,
                u64::MAX - 15,
                u64::MAX - 7,
                u64::MAX,
            ];
            for value in values.into_iter().filter(|&value| value != was) {
                let mut data = good.clone();
                data[*at..*at + 8].copy_from_slice(&value.to_le_bytes());
                let label = format!("{name}: {what} = {value:#x} (was {was:#x})");
                tried += 1;
                // `None`: not an input the rewrite takes. Otherwise whether the patcher
                // made an image, and whether that image can be read.
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    let ctx = truant::elf::ElfContext::parse(&data).ok()?;
                    let resolved = truant::hooks::resolve_hooks(&config, &data, &ctx, 5).ok()?;
                    let mut readable = Vec::new();
                    for no_coverage in [true, false] {
                        let options = InstrumentationOptions {
                            enable_forkserver: false,
                            enable_heap_san: false,
                            persistent_addr: None,
                            persistent_count: 10,
                            defer: false,
                            no_coverage,
                            needed_library: Some(b"/somewhere/out.hook_preload.so".to_vec()),
                        };
                        let image = truant::elf_impl::patcher::patch(
                            &ctx,
                            &[],
                            data.clone(),
                            &options,
                            &generator,
                            &resolved,
                        );
                        readable.push(
                            image.map(|done| truant::elf::ElfContext::parse(&done.data).is_ok()),
                        );
                    }
                    Some(readable)
                }));
                match outcome {
                    Err(_) => panicked.push(label),
                    Ok(None) => {}
                    Ok(Some(results)) => {
                        for result in results {
                            match result {
                                Ok(true) => patched += 1,
                                Ok(false) => unreadable.push(label.clone()),
                                Err(_) => refused += 1,
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        panicked.is_empty(),
        "the rewrite panicked for: {panicked:#?}"
    );
    assert!(
        unreadable.is_empty(),
        "images that cannot be read again came of: {unreadable:#?}"
    );
    // The inputs did get as far as the patcher, and some were more than it could take.
    assert!(
        tried > 1000 && patched > 500 && refused > 20,
        "{tried} tried, {patched} patched, {refused} refused"
    );
}
