//! Properties of the rewritten AArch64 ELF as a whole.
//!
//! * `--heap-san` on a statically linked AArch64 binary used to append the inline
//!   allocator wrappers, which are x86-64 machine code, and to overwrite the allocator
//!   entry points with an x86 `jmp`. It is refused with a clear message instead.
//! * The segment truant adds is declared with `p_align = 0x10000`, and its virtual address
//!   and file offset are both multiples of it. AArch64 kernels are built with 4, 16 or 64 KiB
//!   pages; the kernel maps a segment at page granularity, so on a 64 KiB kernel a segment
//!   whose address and file offset agree only modulo 4 KiB lands at the wrong place.
//!
//! * A patched instruction reaches its trampoline with a `b`, which spans 128 MiB. With a
//!   `.bss` larger than that between the code and the new segment no block can be patched;
//!   every block failed on its own (a warning each) and the rewrite ended with "all basic
//!   blocks failed trampoline generation". It is refused up front with the reason.
//!
//! Static-only: the rewritten files are inspected, not run.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::*;

fn small_binary() -> Vec<u8> {
    let text = words(&[NOP, NOP, RET]);
    build_elf(&text, TEXT_VA, &[Sym::func("start", TEXT_VA, 12)])
}

#[test]
fn heap_san_is_refused_on_a_static_aarch64_binary() {
    let err = rewrite_error(&small_binary(), |c| c.heap_san = true);
    assert!(
        err.contains("--heap-san") && err.contains("AArch64"),
        "the error should say what is unsupported: {err}"
    );
    assert!(
        err.contains("dynamic"),
        "the error should point at the supported alternative: {err}"
    );
}

#[test]
fn the_added_segment_is_aligned_to_64_kib() {
    let elf = small_binary();
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    let segments = load_segments(&out);
    assert_eq!(segments.len(), 2, "{segments:x?}");
    let (vaddr, offset, filesz, align) = segments[1];
    assert!(filesz > 0);
    assert_eq!(align, 0x1_0000, "p_align of the added segment");
    assert_eq!(vaddr % 0x1_0000, 0, "p_vaddr {vaddr:#x}");
    assert_eq!(offset % 0x1_0000, 0, "p_offset {offset:#x}");
    assert_eq!(vaddr % align, offset % align);
    // It still sits after everything that was there.
    assert!(vaddr >= segments[0].0 + segments[0].2);
}

#[test]
fn the_rewritten_file_keeps_the_original_segment_intact() {
    let elf = small_binary();
    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    let (orig, new) = (load_segments(&elf), load_segments(&out));
    assert_eq!(new[0], orig[0], "the first PT_LOAD is not touched");
}

/// A real program (clang -O2, see `aarch64_real_programs`): code, data and a small `.bss`.
const PROGRAM: &[u8] = include_bytes!("fixtures/aarch64/prog_O2.elf");

/// `elf` with a `.bss` of `memsz` bytes: the memory size of its last writable segment.
fn with_bss_of(elf: &[u8], memsz: u64) -> Vec<u8> {
    let mut out = elf.to_vec();
    let phoff = u64::from_le_bytes(out[0x20..0x28].try_into().unwrap()) as usize;
    let phnum = u16::from_le_bytes(out[0x38..0x3a].try_into().unwrap()) as usize;
    let writable_load = (0..phnum)
        .map(|i| phoff + i * 56)
        .rfind(|&ph| {
            let p_type = u32::from_le_bytes(out[ph..ph + 4].try_into().unwrap());
            let p_flags = u32::from_le_bytes(out[ph + 4..ph + 8].try_into().unwrap());
            p_type == 1 && p_flags & 2 != 0
        })
        .expect("a writable PT_LOAD");
    out[writable_load + 40..writable_load + 48].copy_from_slice(&memsz.to_le_bytes());
    out
}

#[test]
fn code_out_of_reach_of_the_new_segment_is_refused_with_the_reason() {
    for mib in [128u64, 200, 3000] {
        let err = rewrite_error(&with_bss_of(PROGRAM, mib << 20), |_| {});
        assert!(
            err.contains("128 MiB") && err.contains(".bss"),
            "{mib} MiB of .bss: the error should say what is out of reach: {err}"
        );
    }
}

#[test]
fn a_large_bss_within_reach_is_no_obstacle() {
    let (plain, _) = rewrite_bytes(PROGRAM, |_| {}).expect("rewrite");
    // 100 MiB between the code and its trampolines: every branch still arrives.
    let (far, out) = rewrite_bytes(&with_bss_of(PROGRAM, 100 << 20), |_| {}).expect("rewrite");
    assert_eq!(far.blocks_instrumented, plain.blocks_instrumented);
    let segments = load_segments(&out);
    let added = segments.last().expect("segments");
    assert!(
        added.0 > 0x21_0000 + (100 << 20),
        "the new segment lies behind the .bss: {segments:x?}"
    );
}

/// The runtime of .NET copies parts of its code to other places when it starts, and a
/// copy with a branch to a trampoline in it leads nowhere (`dotnet_runtime_e2e` tells the
/// story and runs the runtime for x86-64, where those parts are recognised). For AArch64
/// they are not, and the file is refused, by the entry point that tells what it is.
#[test]
fn the_runtime_of_dotnet_is_refused_with_the_reason() {
    let text = words(&[0x5280_0000, RET]);
    // The library by the function a host starts it with, and a program with the runtime
    // linked into it (a single-file application) by the data a debugger finds it by.
    for symbol in [
        "coreclr_initialize",
        "g_dacTable",
        "DotNetRuntimeContractDescriptor",
        "DotNetRuntimeInfo",
    ] {
        let runtime = build_elf(&text, TEXT_VA, &[Sym::func(symbol, TEXT_VA, 8)]);
        let message = rewrite_error(&runtime, |_| {});
        assert!(
            message.contains("runtime of .NET") && message.contains("x86-64 only"),
            "{symbol}: {message}"
        );
    }
    // A file that only has a name like it is rewritten.
    let other = build_elf(
        &text,
        TEXT_VA,
        &[Sym::func("coreclr_initialize_later", TEXT_VA, 8)],
    );
    rewrite_bytes(&other, |_| {}).expect("a file with another name");
}

/// A block that is out of the reach of the added code is skipped. Each such block got a
/// warning of its own, and in a big program most blocks can be out of reach: the rewrite
/// of a Node for AArch64 wrote a million and a half of them, a third of a gigabyte. The
/// first few are named now, and the rest are counted.
#[test]
fn blocks_out_of_reach_are_counted_and_only_a_few_are_named() {
    // A megabyte of text: 1,024 functions of 256 instructions.
    let mut text = vec![NOP; 1 << 18];
    for last in (255..text.len()).step_by(256) {
        text[last] = RET;
    }
    let elf = build_elf_with_data(
        &words(&text),
        TEXT_VA,
        &[Sym::func("start", TEXT_VA, 1024)],
        &[1, 2, 3, 4],
    );
    // The new segment begins 126.5 MiB behind the data: within the reach of the end of
    // the text, and out of the reach of its start.
    let elf = with_bss_of(&elf, 0x7E8_0000);
    let dir = tempfile::tempdir().expect("temp dir");
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &elf).expect("write the program");
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .output()
        .expect("run truant");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{stdout}\n{stderr}");

    // "rewritten: <file> (<n> blocks instrumented, <m> skipped)"
    let number_before = |what: &str| -> usize {
        let line = stdout.lines().find(|l| l.contains(what)).unwrap_or("");
        let front = &line[..line.find(what).unwrap_or(0)];
        let digits = front
            .rsplit(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap_or("");
        digits
            .parse()
            .unwrap_or_else(|_| panic!("no number before {what:?}: {stdout}"))
    };
    let instrumented = number_before(" blocks instrumented");
    let skipped = number_before(" skipped)");
    assert!(instrumented > 100 && skipped > 100, "{stdout}");
    let named = stderr
        .lines()
        .filter(|l| l.contains("skipping block at"))
        .count();
    assert_eq!(named, 20, "blocks named in warnings, of {skipped} skipped");
    assert!(
        stderr.contains("counted") && stderr.contains(&format!("{skipped} blocks skipped")),
        "the count is reported: {}",
        stderr.lines().rev().take(4).collect::<Vec<_>>().join(" | ")
    );
}
