//! `rewrite_bytes` runs the whole rewrite on a buffer: nothing is read from or written to
//! disk. It is the entry point for fuzzing, so the other half of these tests feeds it damaged
//! binaries and requires an `Err` or a valid result, never a panic.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::*;

const PROGRAM: &str = "#include <stdio.h>\n\
    int main(int argc, char **argv) { printf(\"bytes %d\\n\", argc); return 5; }\n";

/// A configuration with no files behind it: `rewrite_bytes` must not use the paths.
fn memory_config(output: &Path) -> truant::RewriteConfig {
    coverage_config(Path::new("/nonexistent/input"), output)
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn the_image_is_what_the_file_rewrite_writes_and_nothing_is_written() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), "program", PROGRAM, &["-O1", "-no-pie"]);
    let written = dir.path().join("written");
    let file_result = truant::rewrite(&coverage_config(&original, &written)).unwrap();

    let never = dir.path().join("never-written");
    let before = listing(dir.path());
    let image = truant::rewrite_bytes(std::fs::read(&original).unwrap(), &memory_config(&never))
        .expect("rewrite_bytes failed");

    assert_eq!(
        image.data,
        std::fs::read(&written).unwrap(),
        "the in-memory image differs from the file"
    );
    assert_eq!(
        image.result.blocks_instrumented,
        file_result.blocks_instrumented
    );
    assert_eq!(image.result.segment_va, file_result.segment_va);
    assert_eq!(image.result.output_path, None);
    assert!(image.result.preload_lib_path.is_none());
    assert!(!never.exists(), "rewrite_bytes wrote to config.output");
    assert_eq!(
        listing(dir.path()),
        before,
        "rewrite_bytes touched the disk"
    );

    // And it is a working program.
    let rewritten = dir.path().join("rewritten");
    std::fs::write(&rewritten, &image.data).unwrap();
    make_executable(&rewritten);
    assert_same_behaviour(&original, &rewritten, &[]);
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn make_executable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn options_that_need_a_file_are_refused_instead_of_dropped() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let dynamic = compile_bin_flags(dir.path(), "dynamic", PROGRAM, &["-O1", "-no-pie"]);
    let data = std::fs::read(&dynamic).unwrap();
    let out = dir.path().join("out");

    let mut sidecar = memory_config(&out);
    sidecar.sidecar_san = true;
    let mut heap = memory_config(&out);
    heap.heap_san = true; // a dynamic ELF: the sanitiser is an LD_PRELOAD library
    let hooks = write_hooks(
        dir.path(),
        "library",
        "[hooks]\nlibrary = \"./handlers.so\"\n\n[[hook]]\ntarget = \"main\"\nmode = \"pre\"\n\
         handler = \"on_main\"\n",
    );
    let mut library_hooks = memory_config(&out);
    library_hooks.hooks = Some(hooks);
    library_hooks.no_coverage = true;

    for (what, config) in [
        ("sidecar_san", sidecar),
        ("heap_san on a dynamic binary", heap),
        ("hooks in a library", library_hooks),
    ] {
        let err = truant::rewrite_bytes(data.clone(), &config)
            .err()
            .unwrap_or_else(|| panic!("{what}: expected an error"));
        let text = format!("{err:#}");
        assert!(text.contains("rewrite_bytes"), "{what}: {text}");
    }

    // A universal binary is rewritten slice by slice from a file.
    let mut fat = vec![0xCA, 0xFE, 0xBA, 0xBE, 0, 0, 0, 1];
    fat.extend_from_slice(&[0; 40]);
    let err = truant::rewrite_bytes(fat, &memory_config(&out))
        .expect_err("a fat binary cannot be rewritten in memory");
    assert!(format!("{err:#}").contains("fat"), "{err:#}");

    // The configuration errors of rewrite() apply as well.
    let mut persistent = memory_config(&out);
    persistent.persistent_addr = Some(0x401000);
    persistent.persistent_count = 0;
    assert!(truant::rewrite_bytes(data, &persistent).is_err());
}

/// xorshift64*: a fixed sequence, so a failure can be reproduced from its iteration number.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const INTERESTING: [u64; 12] = [
    0,
    1,
    2,
    0x7F,
    0x80,
    0xFF,
    0xFFFF,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
    u64::MAX,
];

/// Damage a copy of `seed` in a way that tends to reach the header parsing: most edits land
/// in the first 512 bytes (the ELF header and program headers) or the last 1 KiB (where
/// the section headers usually are), the rest anywhere.
fn mutate(seed: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut data = seed.to_vec();
    for _ in 0..1 + rng.below(4) {
        let len = data.len();
        if len == 0 {
            break;
        }
        let pos = match rng.below(10) {
            0..=4 => rng.below(len.min(512)),
            5..=7 => len - 1 - rng.below(len.min(1024)),
            _ => rng.below(len),
        };
        match rng.below(8) {
            0 => data[pos] = rng.next() as u8,
            1 => data[pos] ^= 1 << rng.below(8),
            2..=4 => {
                // A whole field at a boundary value.
                let width = [2usize, 4, 8][rng.below(3)];
                let value = INTERESTING[rng.below(INTERESTING.len())].to_le_bytes();
                let end = (pos + width).min(len);
                data[pos..end].copy_from_slice(&value[..end - pos]);
            }
            5 => data.truncate(pos.max(1)),
            6 => {
                let end = (pos + 1 + rng.below(64)).min(len);
                let chunk = data[pos..end].to_vec();
                let at = rng.below(data.len());
                data.splice(at..at, chunk);
            }
            _ => {
                let end = (pos + 1 + rng.below(32)).min(len);
                data[pos..end].fill(0);
            }
        }
    }
    data
}

/// How many damaged inputs to try per seed: `default`, unless TRUANT_SMOKE_ITERATIONS asks
/// for another number (a longer run than is sensible in the normal test suite).
fn iterations(default: usize) -> usize {
    std::env::var("TRUANT_SMOKE_ITERATIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Rewrite damaged copies of `seed`. Every call must return (`Ok` with a valid image, or
/// `Err`) without panicking and without taking forever. Returns how many were (accepted,
/// refused).
fn survive_damage(
    name: &str,
    seed: &[u8],
    iterations: usize,
    config: &truant::RewriteConfig,
) -> (usize, usize) {
    // A different damage sequence for every seed/configuration pair.
    let salt = name.bytes().fold(seed.len() as u64, |h, b| {
        h.wrapping_mul(31).wrapping_add(b as u64)
    });
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let (mut accepted, mut rejected) = (0usize, 0usize);
    for iteration in 0..iterations {
        let input = mutate(seed, &mut rng);
        let started = Instant::now();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            truant::rewrite_bytes(input.clone(), config)
        }));
        let took = started.elapsed();
        let report = || {
            // Keep the input that did it, so it can be run through the command line.
            let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
            let path = dir.join(format!("rewrite-bytes-{name}-{iteration}.bin"));
            let _ = std::fs::write(&path, &input);
            path.display().to_string()
        };
        match outcome {
            Err(_) => panic!(
                "{name} iteration {iteration}: rewrite_bytes panicked; the input is in {}",
                report()
            ),
            Ok(Ok(image)) => {
                accepted += 1;
                assert!(!image.data.is_empty(), "{name} iteration {iteration}");
            }
            Ok(Err(_)) => rejected += 1,
        }
        assert!(
            took < Duration::from_secs(20),
            "{name} iteration {iteration}: took {took:?}; the input is in {}",
            report()
        );
    }
    eprintln!("{name}: {iterations} damaged inputs, {accepted} rewritten, {rejected} refused");
    (accepted, rejected)
}

/// Like `survive_damage`, for a seed that can be rewritten itself: a test that refuses (or
/// accepts) everything is not looking at much.
fn survive_damage_of_a_working_seed(
    name: &str,
    seed: &[u8],
    iterations: usize,
    config: &truant::RewriteConfig,
) {
    truant::rewrite_bytes(seed.to_vec(), config)
        .unwrap_or_else(|e| panic!("{name}: the undamaged seed is refused: {e:#}"));
    let (accepted, rejected) = survive_damage(name, seed, iterations, config);
    assert!(rejected > 0, "{name}: no damaged input was refused");
    assert!(accepted > 0, "{name}: every damaged input was refused");
}

#[test]
fn damaged_elf_files_give_errors_not_panics() {
    let config = memory_config(Path::new("/nonexistent/output"));
    let mut forkserver_off = memory_config(Path::new("/nonexistent/output"));
    forkserver_off.forkserver = false;
    forkserver_off.no_coverage = false;

    // The checked-in seeds are too small to be rewritten at all; damage to their headers
    // still has to be refused politely.
    for seed in ["minimal_elf64.bin", "minimal_elf32.bin", "real_elf64.bin"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fuzz/seeds/elf")
            .join(seed);
        let data = std::fs::read(&path).unwrap();
        survive_damage(seed, &data, iterations(600), &config);
    }

    // A tiny static program that can be rewritten: it has neither a PT_NOTE nor room for another
    // program header entry, so the table has to be moved.
    let tiny = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/elf/rewritable_static.bin"),
    )
    .unwrap();
    survive_damage_of_a_working_seed("rewritable_static", &tiny, iterations(3000), &config);

    // A real program, so that the code analysis and the patching have something to do, with
    // the options that take different routes through the patcher.
    if require_tools(&["gcc"]) {
        let dir = test_dir();
        let hooks = write_hooks(
            dir.path(),
            "smoke",
            "[[hook]]\ntarget = \"main\"\nmode = \"pre\"\nshellcode = [0xC3]\n",
        );
        for (name, flags) in [
            ("nopie", ["-O1", "-no-pie"].as_slice()),
            ("pie", &["-O2", "-pie"]),
        ] {
            let built = compile_bin_flags(dir.path(), name, PROGRAM, flags);
            let data = std::fs::read(&built).unwrap();
            let main = find_symbol_va(&built, "main").unwrap();

            let mut persistent = config.clone();
            persistent.persistent_addr = Some(main);
            persistent.persistent_count = 7;
            let mut hooks_only = config.clone();
            hooks_only.hooks = Some(hooks.clone());
            hooks_only.no_coverage = true;
            let mut both = config.clone();
            both.hooks = Some(hooks.clone());

            for (variant, config) in [
                ("coverage", &config),
                ("no-forkserver", &forkserver_off),
                ("persistent", &persistent),
                ("hooks-only", &hooks_only),
                ("hooks+coverage", &both),
            ] {
                let label = format!("{name}/{variant}");
                survive_damage_of_a_working_seed(&label, &data, iterations(150), config);
            }
        }
    }
}

/// The same for AArch64 code: the seed is a clang-built static program (the -O1 build of
/// `tests/fixtures/aarch64/prog.c`), so the AArch64 block analysis, the trampolines, the
/// persistent wrapper and the hook trampolines all have real code to work on.
#[cfg(feature = "aarch64")]
#[test]
fn damaged_aarch64_elf_files_give_errors_not_panics() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/elf/rewritable_aarch64.bin");
    let data = std::fs::read(&path).unwrap();
    let config = memory_config(Path::new("/nonexistent/output"));
    let mut forkserver_off = config.clone();
    forkserver_off.forkserver = false;
    forkserver_off.no_coverage = false;

    let dir = test_dir();
    let hooks = write_hooks(
        dir.path(),
        "smoke",
        // `ret`
        "[[hook]]\ntarget = \"run\"\nmode = \"pre\"\nshellcode = [0xC0, 0x03, 0x5F, 0xD6]\n",
    );
    let mut persistent = config.clone();
    persistent.persistent_addr = Some(find_symbol_va(&path, "pick").unwrap());
    persistent.persistent_count = 7;
    let mut hooks_only = config.clone();
    hooks_only.hooks = Some(hooks.clone());
    hooks_only.no_coverage = true;
    let mut both = config.clone();
    both.hooks = Some(hooks.clone());

    for (variant, config) in [
        ("coverage", &config),
        ("no-forkserver", &forkserver_off),
        ("persistent", &persistent),
        ("hooks-only", &hooks_only),
        ("hooks+coverage", &both),
    ] {
        let label = format!("aarch64/{variant}");
        survive_damage_of_a_working_seed(&label, &data, iterations(600), config);
    }
}

/// The configuration the fuzz target of `format` derives from the last byte of its input
/// (`fuzz_elf_patch` also takes the entry point from the ELF header; the PE and Mach-O
/// targets only switch the forkserver and the coverage), so that the checked-in inputs
/// replay exactly what the fuzzer ran.
fn fuzz_config(format: &str, data: &[u8]) -> Option<truant::RewriteConfig> {
    let &flags = data.last()?;
    let mut config = memory_config(Path::new("/nonexistent/output"));
    config.forkserver = flags & 1 != 0;
    if format != "elf" {
        config.persistent_count = 1000;
        config.no_coverage = flags & 0x80 != 0;
        return Some(config);
    }
    let entry = data
        .get(0x18..0x20)
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes);
    config.heap_san = flags & 2 != 0;
    config.persistent_addr = if flags & 4 != 0 { entry } else { None };
    config.persistent_count = 1 + u32::from(flags >> 4);
    config.defer = flags & 8 != 0 && flags & 1 != 0 && flags & 4 != 0;
    config.no_coverage = flags & 0x80 != 0 && flags & 4 == 0;
    Some(config)
}

/// Every input in fuzz/regressions (inputs that once crashed a fuzz target) goes through the
/// same code as the fuzz targets and must not panic. Add new crashers there, in the directory
/// of their format.
#[test]
fn the_inputs_that_crashed_the_fuzzer_do_not_panic_any_more() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/regressions");
    let mut replayed = 0;
    for format in ["elf", "pe", "macho"] {
        let Ok(entries) = std::fs::read_dir(root.join(format)) else {
            continue;
        };
        for entry in entries.flatten() {
            let data = std::fs::read(entry.path()).unwrap();
            let Some(config) = fuzz_config(format, &data) else {
                continue;
            };
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                truant::rewrite_bytes(data.clone(), &config)
            }));
            assert!(
                outcome.is_ok(),
                "{} makes rewrite_bytes panic",
                entry.path().display()
            );
            replayed += 1;
        }
    }
    assert!(
        replayed >= 3,
        "regression inputs are missing from {} (found {replayed})",
        root.display()
    );
}

/// The PE seeds of the fuzzer, damaged: the two programs that can be rewritten (MinGW,
/// 64- and 32-bit) with and without the forkserver, and the header-only seeds.
#[test]
fn damaged_pe_files_give_errors_not_panics() {
    let seeds = Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/pe");
    let config = memory_config(Path::new("/nonexistent/output"));
    let mut forkserver_off = config.clone();
    forkserver_off.forkserver = false;

    for seed in [
        "minimal_pe64.bin",
        "minimal_pe32.bin",
        "real_pe64.bin",
        "real_pe32.bin",
    ] {
        let data = std::fs::read(seeds.join(seed)).unwrap();
        survive_damage(seed, &data, iterations(600), &config);
    }
    for seed in ["rewritable_pe64.bin", "rewritable_pe32.bin"] {
        let data = std::fs::read(seeds.join(seed)).unwrap();
        for (variant, config) in [("coverage", &config), ("no-forkserver", &forkserver_off)] {
            let label = format!("{seed}/{variant}");
            survive_damage_of_a_working_seed(&label, &data, iterations(1500), config);
        }
    }
}

/// The small function the synthetic Mach-O seeds are made of: a conditional branch, so that
/// there are blocks to instrument.
fn macho_text(arm64: bool) -> Vec<u8> {
    if arm64 {
        let words: [u32; 7] = [
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0x9100_03FD, // mov x29, sp
            0x3400_0060, // cbz w0, .+12
            0x5280_0020, // mov w0, #1
            0xD503_201F, // nop
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0xD65F_03C0, // ret
        ];
        let mut text: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        while text.len() < 0x40 {
            text.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
        }
        text
    } else {
        let mut text = vec![
            0x55, // push rbp
            0x48, 0x89, 0xE5, // mov rbp, rsp
            0x31, 0xC0, // xor eax, eax
            0x85, 0xFF, // test edi, edi
            0x74, 0x05, // je +5
            0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
            0x5D, // pop rbp
            0xC3, // ret
        ];
        text.resize(0x40, 0x90);
        text
    }
}

/// Mach-O files that can be rewritten, one per shape the patcher treats differently:
/// (name, file, address of the function in it).
fn macho_seeds() -> Vec<(&'static str, Vec<u8>, u64)> {
    let build = |name: &'static str, builder: MachoBuilder, arm64: bool| {
        let builder = builder.text_bytes(&macho_text(arm64));
        let text_va = builder.text_va();
        (
            name,
            builder.symbol("_main", text_va).build().bytes,
            text_va,
        )
    };
    vec![
        build("rewritable_x86_64", MachoBuilder::exe_x86_64(), false),
        build("rewritable_arm64", MachoBuilder::exe_arm64(), true),
        build(
            "rewritable_x86_64_chained",
            MachoBuilder::exe_x86_64().with_data().chained(),
            false,
        ),
        build(
            "rewritable_arm64_chained",
            MachoBuilder::exe_arm64().with_data().chained(),
            true,
        ),
        build(
            "rewritable_dylib_x86_64",
            MachoBuilder::dylib_x86_64(),
            false,
        ),
        build(
            "rewritable_dylib_arm64_chained",
            MachoBuilder::dylib_arm64().with_data().chained(),
            true,
        ),
    ]
}

/// Synthetic Mach-O files, damaged: executables and libraries for both architectures, with
/// and without chained fixups, with the options that take different routes through the
/// patcher.
#[test]
fn damaged_macho_files_give_errors_not_panics() {
    let config = memory_config(Path::new("/nonexistent/output"));
    let mut forkserver_off = config.clone();
    forkserver_off.forkserver = false;

    for seed in ["minimal_macho64.bin", "minimal_macho_arm64.bin"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fuzz/seeds/macho")
            .join(seed);
        let data = std::fs::read(&path).unwrap();
        survive_damage(seed, &data, iterations(600), &config);
    }

    for (name, data, text_va) in macho_seeds() {
        // An arm64 file can only be rewritten by a build with the `aarch64` feature.
        if name.contains("arm64") && !cfg!(feature = "aarch64") {
            continue;
        }
        let mut persistent = config.clone();
        persistent.persistent_addr = Some(text_va);
        persistent.persistent_count = 7;
        let mut variants = vec![("coverage", &config), ("no-forkserver", &forkserver_off)];
        // A library has no persistent mode.
        if !name.contains("dylib") {
            variants.push(("persistent", &persistent));
        }
        for (variant, config) in variants {
            let label = format!("{name}/{variant}");
            survive_damage_of_a_working_seed(&label, &data, iterations(1200), config);
        }
    }
}

/// Writes the files of `macho_seeds` into fuzz/seeds/macho, where `fuzz_macho_patch` starts
/// from. Run it by hand after a change to the synthetic builder:
/// `cargo test --test rewrite_bytes_e2e write_the_macho_fuzz_seeds -- --ignored`
#[test]
#[ignore = "regenerates the checked-in Mach-O fuzz seeds"]
fn write_the_macho_fuzz_seeds() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/macho");
    for (name, data, _) in macho_seeds() {
        std::fs::write(dir.join(format!("{name}.bin")), data).unwrap();
    }
}

/// Set a field of the `.text` section header of an ELF64 image.
fn set_text_header_field(elf: &mut [u8], field_offset: usize, value: u64) {
    let word = |elf: &[u8], at: usize, width: usize| -> usize {
        let mut bytes = [0u8; 8];
        bytes[..width].copy_from_slice(&elf[at..at + width]);
        u64::from_le_bytes(bytes) as usize
    };
    let shoff = word(elf, 0x28, 8);
    let shentsize = word(elf, 0x3A, 2);
    let shnum = word(elf, 0x3C, 2);
    let shstrndx = word(elf, 0x3E, 2);
    let strtab = word(elf, shoff + shstrndx * shentsize + 0x18, 8);
    for i in 0..shnum {
        let header = shoff + i * shentsize;
        let name = strtab + word(elf, header, 4);
        if elf[name..].starts_with(b".text\0") {
            elf[header + field_offset..header + field_offset + 8]
                .copy_from_slice(&value.to_le_bytes());
            return;
        }
    }
    panic!("no .text section");
}

/// A `.text` section header that claims bytes beyond the end of the file used to be trusted:
/// the persistent-mode entry (and others) sliced the file with it and panicked. Found by
/// `fuzz_elf_patch`.
#[test]
fn a_text_section_that_leaves_the_file_is_refused_not_sliced() {
    let seed = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/elf/rewritable_static.bin"),
    )
    .unwrap();
    let entry = u64::from_le_bytes(seed[0x18..0x20].try_into().unwrap());
    let healthy = truant::rewrite_bytes(seed.clone(), &memory_config(Path::new("/x")))
        .expect("the undamaged seed rewrites");
    assert!(healthy.result.blocks_instrumented > 0);

    for (what, field, value) in [
        ("sh_size", 0x20usize, 0x4000_0000u64),
        ("sh_size", 0x20, u64::MAX),
        ("sh_offset", 0x18, 0xFFFF_FFFF_0000),
        ("sh_offset", 0x18, u64::MAX - 4),
        ("sh_addr", 0x10, u64::MAX - 8),
    ] {
        let mut damaged = seed.clone();
        set_text_header_field(&mut damaged, field, value);
        for persistent in [None, Some(entry)] {
            let mut config = memory_config(Path::new("/x"));
            config.persistent_addr = persistent;
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                truant::rewrite_bytes(damaged.clone(), &config)
            }));
            let result = outcome.unwrap_or_else(|_| {
                panic!("{what}={value:#x} persistent={persistent:x?}: rewrite panicked")
            });
            assert!(
                result.is_err(),
                "{what}={value:#x} persistent={persistent:x?}: expected a refusal"
            );
        }
    }
}

/// A PLT stub is executable, so the persistent-mode entry accepted it as a place to patch and
/// then took its offset relative to `.text`, which comes after the PLT: an underflow. It must
/// be refused with a reason. (The fuzzer found it with a section header that put a PLT-like
/// section at address 0; fuzz/regressions/elf/persistent_address_below_text.bin.)
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_persistent_address_in_the_plt_is_refused() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let built = compile_bin_flags(dir.path(), "plt", PROGRAM, &["-O1", "-no-pie"]);
    let data = std::fs::read(&built).unwrap();
    let context = truant::elf::ElfContext::parse(&data).unwrap();
    let plt = context
        .plt_ranges
        .first()
        .expect("a dynamic program has a PLT");

    for addr in [plt.va, plt.va + 0x10] {
        let mut config = memory_config(Path::new("/x"));
        config.persistent_addr = Some(addr);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            truant::rewrite_bytes(data.clone(), &config)
        }));
        let err = outcome
            .unwrap_or_else(|_| panic!("persistent address {addr:#x} in the PLT: rewrite panicked"))
            .expect_err("a PLT stub is not a function to run in a loop");
        assert!(
            format!("{err:#}").contains("not in the .text section"),
            "{addr:#x}: {err:#}"
        );
    }
}
