//! Failed rewrites must fail loudly and leave nothing misleading behind.
//!
//! A hook that could not be applied used to be a warning: the rewrite exited 0 and the
//! output ran without the hook. A rewritten image that failed validation was written to
//! disk first, replacing any previous file. Neither may happen.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use common::*;

// x86-64 assembly.
#[cfg(target_arch = "x86_64")]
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
#[cfg(target_arch = "x86_64")]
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

/// Where the branch that stands at `va` goes, if `bytes` begin with the branch of a
/// coverage patch.
fn patch_branch_target(bytes: &[u8], va: u64) -> Option<u64> {
    if cfg!(target_arch = "x86_64") {
        // jmp rel32, from the end of the instruction
        let (&opcode, rest) = bytes.split_first()?;
        let rel = i32::from_le_bytes(*rest.first_chunk()?);
        (opcode == 0xE9).then(|| (va + 5).wrapping_add_signed(rel.into()))
    } else {
        // b imm26, in words from the instruction itself
        let word = u32::from_le_bytes(*bytes.first_chunk()?);
        let words = ((word << 6) as i32) >> 6;
        (word >> 26 == 0b00_0101).then(|| va.wrapping_add_signed(i64::from(words) * 4))
    }
}

/// The counts in the result describe what was patched: the plan has one patch for each
/// block that the result counts, each of them is a branch into the new segment where the
/// plan says it stands, and no byte of the text changed outside them.
///
/// (The bytes that differ between the two files do not count the patches. A branch holds
/// bytes that the code it replaces holds as well, at places that the layout of the
/// program decides: one patch is then two stretches of changed bytes, and a patch that
/// reaches up to the next one is one stretch with it.)
#[test]
fn reported_block_counts_match_the_patched_sites() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin(dir.path(), "counts", "int main(void) { return 0; }\n");
    let mut dry = coverage_config(&original, &dir.path().join("dry.out"));
    dry.dry_run = true;
    let planned = truant::rewrite(&dry).unwrap();

    let result = rewrite_coverage(&original, &dir.path().join("counts.out"));
    assert_eq!(result.blocks_skipped, 0);
    assert_eq!(result.blocks_instrumented, planned.blocks_instrumented);
    assert_eq!(result.patch_plan, planned.patch_plan);
    assert_eq!(result.patch_plan.len(), result.blocks_instrumented);

    let before = std::fs::read(&original).unwrap();
    let after = std::fs::read(dir.path().join("counts.out")).unwrap();
    let ctx = truant::elf::ElfContext::parse(&before).unwrap();
    let text = ctx.text.offset as usize..(ctx.text.offset + ctx.text.size) as usize;
    let segment = result.segment_va..result.segment_va + result.segment_size;
    let mut patched = vec![false; before.len()];
    for patch in &result.patch_plan {
        let at = patch.file_offset as usize..patch.file_offset as usize + patch.len;
        assert!(
            text.start <= at.start && at.end <= text.end,
            "the patch at {:#x} is not in the text",
            patch.va
        );
        assert!(
            !patched[at.clone()].contains(&true),
            "the patch at {:#x} shares bytes with the one in front of it",
            patch.va
        );
        let target = patch_branch_target(&after[at.clone()], patch.va);
        assert!(
            target.is_some_and(|target| segment.contains(&target)),
            "the patch at {:#x}: {:x?} is no branch into the new segment (it goes to {target:x?})",
            patch.va,
            &after[at.clone()]
        );
        patched[at].fill(true);
    }
    let strays: Vec<usize> = text
        .filter(|&at| !patched[at] && before[at] != after[at])
        .collect();
    assert!(
        strays.is_empty(),
        "bytes of the text changed outside every patch, at the file offsets {strays:x?}"
    );
}

/// A directory to find programs in that holds no C compiler, or one that does not work.
#[cfg(feature = "coverage")]
fn programs_without_a_compiler(dir: &std::path::Path, a_broken_one: bool) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let programs = dir.join("programs");
    std::fs::create_dir(&programs).unwrap();
    if a_broken_one {
        let cc = programs.join("cc");
        std::fs::write(&cc, "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(&cc, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    programs
}

/// The libraries that go with an output are built before the output is put in place, each
/// under another name. When one cannot be built (there is no C compiler, or the one there
/// is fails), the rewrite fails and everything stays as it was: a previous output, the
/// library that went with it, and a file of the user's that has the name the source of the
/// library once had.
///
/// (The output was put in place first: the rewrite then failed behind a new output that had
/// no library. And the source was written next to the output and removed again, over
/// whatever had its name.)
#[cfg(feature = "coverage")]
#[test]
fn a_companion_that_cannot_be_built_leaves_everything_as_it_was() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let elf = compile_bin(dir.path(), "plain", "int main(void) { return 0; }\n");
    let macho = dir.path().join("plain.macho");
    let builder = MachoBuilder::exe_x86_64();
    let text = builder.text_va();
    std::fs::write(&macho, builder.symbol("_main", text).build().bytes).unwrap();
    let hooks = write_hooks(
        dir.path(),
        "library",
        "[hooks]\nlibrary = \"/nonexistent/handlers.dylib\"\n\n\
         [[hook]]\ntarget = \"_main\"\nmode = \"pre\"\nhandler = \"on_main\"\n",
    );
    let hooks = hooks.to_str().unwrap();

    let cases: [(&str, &std::path::Path, &[&str], &str); 3] = [
        (
            "the heap sanitiser",
            &elf,
            &["--heap-san"],
            "out.heap_san.so",
        ),
        (
            "the sidecar sanitiser",
            &elf,
            &["--sidecar-san"],
            "out.sidecar_san.so",
        ),
        (
            "the companion of the hooks of a Mach-O file",
            &macho,
            &["--hooks", hooks],
            "out.hook_preload.dylib",
        ),
    ];
    for (n, (what, input, flags, library)) in cases.into_iter().enumerate() {
        for a_broken_one in [false, true] {
            let work = dir.path().join(format!("work-{n}-{a_broken_one}"));
            std::fs::create_dir(&work).unwrap();
            let programs = programs_without_a_compiler(&work, a_broken_one);
            let out = work.join("out");
            let library = work.join(library);
            let source = library.with_extension("c");
            std::fs::write(&out, b"the output before").unwrap();
            std::fs::write(&library, b"the library before").unwrap();
            std::fs::write(&source, b"a file of the user's").unwrap();
            let before = dir_entries(&work);

            let run = std::process::Command::new(env!("CARGO_BIN_EXE_truant"))
                .arg(input)
                .arg("-o")
                .arg(&out)
                .arg("--no-forkserver")
                .args(flags)
                .env("PATH", &programs)
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&run.stderr);
            assert!(!run.status.success(), "{what}: the rewrite went through");
            assert!(said.contains("no C compiler worked"), "{what}: {said}");
            assert_eq!(
                std::fs::read(&out).unwrap(),
                b"the output before",
                "{what}: {said}"
            );
            assert_eq!(
                std::fs::read(&library).unwrap(),
                b"the library before",
                "{what}"
            );
            assert_eq!(
                std::fs::read(&source).unwrap(),
                b"a file of the user's",
                "{what}"
            );
            assert_eq!(dir_entries(&work), before, "{what}: nothing is left behind");
        }
    }
}

/// A rewrite that goes through writes the output and its library, and nothing else: the
/// source of the library is not written next to the output, where a file of the user's
/// can have its name.
#[cfg(feature = "coverage")]
#[test]
fn the_source_of_a_companion_is_not_written_next_to_the_output() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin(dir.path(), "plain", "int main(void) { return 0; }\n");
    // (One sanitiser to a rewrite: the two exclude each other.)
    for kind in ["heap_san", "sidecar_san"] {
        let work = dir.path().join(kind);
        std::fs::create_dir(&work).unwrap();
        let (library, source) = (format!("out.{kind}.so"), format!("out.{kind}.c"));
        std::fs::write(work.join(&source), b"a file of the user's").unwrap();

        let mut config = coverage_config(&original, &work.join("out"));
        config.heap_san = kind == "heap_san";
        config.sidecar_san = kind == "sidecar_san";
        let result = truant::rewrite(&config).unwrap_or_else(|e| panic!("{kind}: {e:#}"));
        let built = if config.heap_san {
            result.preload_lib_path
        } else {
            result.sidecar_san_lib_path
        };
        assert_eq!(built, Some(work.join(&library)), "{kind}");
        assert_eq!(
            dir_entries(&work),
            ["out", source.as_str(), library.as_str()],
            "{kind}"
        );
        assert_eq!(
            std::fs::read(work.join(&source)).unwrap(),
            b"a file of the user's",
            "{kind}"
        );
    }
}

/// The DLL of the heap sanitiser waits like the other libraries. A rewrite of a Windows
/// program that fails behind the build of the DLL (here the output cannot be put in place:
/// its name is a directory's) leaves the DLL that a previous output imports as it was, and
/// so it leaves a file that has the name the source of the DLL once had.
#[cfg(feature = "coverage")]
#[test]
fn the_dll_of_a_previous_output_stays_when_the_rewrite_fails() {
    if !mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let dir = test_dir();
    let Some(original) = compile_pe(dir.path(), "plain", "int main(void) { return 0; }\n") else {
        panic!("the MinGW compiler could not build the program");
    };
    let work = dir.path().join("work");
    std::fs::create_dir_all(work.join("out.exe")).unwrap();
    std::fs::write(work.join("out.exe.heap_san.dll"), b"the DLL before").unwrap();
    std::fs::write(work.join("out.exe.heap_san.c"), b"a file of the user's").unwrap();
    let before = dir_entries(&work);

    let mut config = coverage_config(&original, &work.join("out.exe"));
    config.heap_san = true;
    truant::rewrite(&config).expect_err("the output is a directory");
    assert_eq!(dir_entries(&work), before, "nothing is left behind");
    assert_eq!(
        std::fs::read(work.join("out.exe.heap_san.dll")).unwrap(),
        b"the DLL before"
    );
    assert_eq!(
        std::fs::read(work.join("out.exe.heap_san.c")).unwrap(),
        b"a file of the user's"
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
#[cfg(target_arch = "x86_64")]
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

/// A loader never reads a section header, so a wrong one changes nothing about what a
/// program does. The rewrite finds the code through the section headers: with a header
/// for `.text` that gave another address or another file offset it patched the code for
/// addresses it is not loaded at, and the rewritten program crashed where the program had
/// run. A file whose section headers do not agree with its segments is refused.
///
/// Here the address, the file offset and the size in the header of every loaded section
/// of a program and of a library are set to wrong values, one at a time. What is not
/// refused has to behave as the program did.
#[test]
fn a_section_header_that_disagrees_with_the_segments_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Command;
    use std::time::Duration;

    if !require_tools(&["gcc"]) {
        return;
    }
    const WORK: &str = "int work(int n) {\n    int s = 0;\n    for (int i = 0; i < n; i++) {\n        switch (i % 5) {\n        case 0: s += i; break;\n        case 1: s -= 1; break;\n        case 2: s ^= i; break;\n        case 3: s += 7; break;\n        default: s *= 3; break;\n        }\n    }\n    return s;\n}\n";
    let dir = test_dir();
    let program = compile_bin_flags(
        dir.path(),
        "program",
        &format!(
            "#include <stdio.h>\n{WORK}int main(int argc, char **argv) {{ (void)argv; printf(\"%d\\n\", work(argc + 40)); return 0; }}\n"
        ),
        &["-O1", "-pie"],
    );
    let library = compile_so(dir.path(), "library", WORK);
    let host = compile_bin_flags(
        dir.path(),
        "host",
        "#include <dlfcn.h>\n#include <stdio.h>\nint main(int argc, char **argv) {\n    void *l = argc > 1 ? dlopen(argv[1], RTLD_NOW) : 0;\n    int (*work)(int) = l ? (int (*)(int))dlsym(l, \"work\") : 0;\n    if (!work) return 2;\n    printf(\"%d\\n\", work(41));\n    return 0;\n}\n",
        &["-ldl"],
    );
    // What the file `image` does when it is run (a library: by the host that loads it).
    let behaviour = |image: &[u8], is_library: bool| -> String {
        let file = dir.path().join(if is_library { "run.so" } else { "run" });
        let _ = std::fs::remove_file(&file);
        std::fs::write(&file, image).unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut cmd = if is_library {
            let mut cmd = Command::new(&host);
            cmd.arg(&file);
            cmd
        } else {
            Command::new(&file)
        };
        cmd.env_clear();
        run_command_with_limit(cmd, Duration::from_secs(10)).describe()
    };
    let u64_at =
        |image: &[u8], at: usize| u64::from_le_bytes(image[at..at + 8].try_into().unwrap());

    let (mut same, mut refused) = (0usize, 0usize);
    let mut different: Vec<String> = Vec::new();
    let mut text_was_refused = false;
    for (file, is_library) in [(&program, false), (&library, true)] {
        let good = std::fs::read(file).unwrap();
        let expected = behaviour(&good, is_library);
        let rewritten = truant::rewrite_bytes(good.clone(), &coverage_config(file, file))
            .expect("the file as it is can be rewritten");
        assert_eq!(behaviour(&rewritten.data, is_library), expected);

        let elf = goblin::elf::Elf::parse(&good).unwrap();
        let table = elf.header.e_shoff as usize;
        for (index, section) in elf.section_headers.iter().enumerate() {
            let loaded = section.sh_flags & u64::from(goblin::elf::section_header::SHF_ALLOC) != 0;
            if !loaded || section.sh_type == goblin::elf::section_header::SHT_NOBITS {
                continue;
            }
            let name = elf.shdr_strtab.get_at(section.sh_name).unwrap_or("?");
            // sh_addr is at 16, sh_offset at 24, sh_size at 32.
            for (what, field) in [("sh_addr", 16), ("sh_offset", 24), ("sh_size", 32)] {
                let at = table + index * 64 + field;
                let was = u64_at(&good, at);
                for value in [
                    was.wrapping_add(8),
                    was.wrapping_sub(8),
                    was.wrapping_add(0x1000),
                    was.wrapping_sub(0x1000),
                    was / 2,
                    was ^ (1 << 63),
                ] {
                    if value == was {
                        continue;
                    }
                    let mut data = good.clone();
                    data[at..at + 8].copy_from_slice(&value.to_le_bytes());
                    match truant::rewrite_bytes(data, &coverage_config(file, file)) {
                        Err(e) => {
                            refused += 1;
                            if name == ".text" && what != "sh_size" {
                                let msg = format!("{e:#}");
                                assert!(
                                    msg.contains("section header") && msg.contains("(.text)"),
                                    "{msg}"
                                );
                                text_was_refused = true;
                            }
                        }
                        Ok(image) => {
                            let got = behaviour(&image.data, is_library);
                            if got == expected {
                                same += 1;
                            } else {
                                different.push(format!(
                                    "{}: {what} of {name} = {value:#x} (was {was:#x}): {got}",
                                    file.display()
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        different.is_empty(),
        "rewritten files that do not behave as the program did: {different:#?}"
    );
    assert!(text_was_refused, "a wrong place for .text is refused");
    assert!(
        same > 50 && refused > 300,
        "{same} behave the same, {refused} refused"
    );
}

/// The permissions of the output. It used to be made readable and executable for everybody
/// whatever the user's umask said (a compiler gives 700 under `umask 077`, the rewrite gave
/// 755), and a file that was replaced handed its set-user-ID bit on to the new contents.
#[test]
fn the_output_has_the_permissions_the_user_asked_for() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::{Command, Stdio};

    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let input = compile_bin(dir.path(), "prog", "int main(void) { return 0; }");
    let mode_of =
        |file: &std::path::Path| std::fs::metadata(file).unwrap().permissions().mode() & 0o7777;

    // A new file gets what the umask leaves, as the output of a linker does.
    for (umask, want) in [
        ("022", 0o755),
        ("077", 0o700),
        ("027", 0o750),
        ("002", 0o775),
    ] {
        let before = dir_entries(dir.path()).len();
        let output = dir.path().join(format!("new_{umask}"));
        let status = Command::new("sh")
            .arg("-c")
            .arg(format!("umask {umask}; exec \"$0\" \"$@\""))
            .arg(env!("CARGO_BIN_EXE_truant"))
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("sh");
        assert!(status.success(), "the rewrite under umask {umask}");
        assert_eq!(mode_of(&output), want, "under umask {umask}");
        assert_eq!(
            dir_entries(dir.path()).len(),
            before + 1,
            "one file more: the output"
        );
    }

    // A file that is replaced keeps who may read and write it; whoever may read it may run
    // it; set-user-ID and set-group-ID do not pass to the new contents.
    for (before, want) in [
        (0o600, 0o700),
        (0o640, 0o750),
        (0o644, 0o755),
        (0o755, 0o755),
        (0o4755, 0o755),
        (0o2750, 0o750),
    ] {
        let output = dir.path().join("replaced");
        std::fs::write(&output, b"what was there before").unwrap();
        std::fs::set_permissions(&output, std::fs::Permissions::from_mode(before)).unwrap();
        rewrite_coverage(&input, &output);
        assert_eq!(mode_of(&output), want, "a file of mode {before:o} replaced");
    }
}
