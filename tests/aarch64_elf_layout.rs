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

/// [`small_binary`] as a linker writes it that keeps the code apart: the headers in a
/// read-only segment of their own, the code in the next one, and behind them one note
/// entry, which describes a build ID.
fn binary_with_its_code_apart_and_a_build_id() -> Vec<u8> {
    let mut elf = small_binary();
    let put = |elf: &mut Vec<u8>, at: usize, bytes: &[u8]| {
        elf[at..at + bytes.len()].copy_from_slice(bytes);
    };
    let (headers, code, note) = (64, 64 + 56, 64 + 2 * 56);
    let code_size = load_segments(&elf)[0].2 - TEXT_OFF as u64;

    // A build ID of 20 bytes where the file has its note of 16 bytes (and nothing behind
    // it up to the code). Its entry becomes the third.
    let mut build_id = [4u32, 20, 3].map(u32::to_le_bytes).concat();
    build_id.extend_from_slice(b"GNU\0");
    build_id.extend_from_slice(&[0xAB; 20]);
    put(&mut elf, 0x100, &build_id);
    elf.copy_within(code..code + 56, note);
    for size in [note + 32, note + 40] {
        put(&mut elf, size, &(build_id.len() as u64).to_le_bytes());
    }
    // The second entry is the code: what the first one says, from the code on.
    elf.copy_within(headers..headers + 56, code);
    put(&mut elf, code + 8, &(TEXT_OFF as u64).to_le_bytes());
    for address in [code + 16, code + 24] {
        put(&mut elf, address, &TEXT_VA.to_le_bytes());
    }
    for size in [code + 32, code + 40] {
        put(&mut elf, size, &code_size.to_le_bytes());
    }
    // The first entry is left the headers and the note, to be read only.
    put(&mut elf, headers + 4, &4u32.to_le_bytes());
    for size in [headers + 32, headers + 40] {
        put(&mut elf, size, &0x200u64.to_le_bytes());
    }
    put(&mut elf, 0x38, &3u16.to_le_bytes()); // e_phnum
    elf
}

/// A file whose only note entry describes its build ID keeps that entry, on AArch64 as
/// on x86-64. One entry describes the headers and the code, which lie next to each other,
/// and the new segment has the entry of the code: aligned to 64 KiB like every segment
/// that is added, and behind the segments that were there.
#[test]
fn two_segments_share_an_entry_and_the_note_of_the_build_id_stays() {
    let elf = binary_with_its_code_apart_and_a_build_id();
    let (orig, entry) = (load_segments(&elf), |file: &[u8], i: usize| {
        file[64 + i * 56..64 + (i + 1) * 56].to_vec()
    });
    assert_eq!(orig.len(), 2, "headers and code: {orig:x?}");

    let (_, out) = rewrite_bytes(&elf, |_| {}).expect("rewrite");
    assert_eq!(out[0x38..0x3a], elf[0x38..0x3a], "the length of the table");
    assert_eq!(entry(&out, 2), entry(&elf, 2), "the note entry");

    // Entry 0: what the headers were allowed and what the code was, from where the
    // headers begin to where the code ends.
    let segments = load_segments(&out);
    assert_eq!(segments.len(), 2, "{segments:x?}");
    let code_end = orig[1].0 + orig[1].2;
    assert_eq!(segments[0], (BASE_VA, 0, code_end - BASE_VA, 0x1_0000));
    let merged = entry(&out, 0);
    assert_eq!(merged[..8], [1u32, 5].map(u32::to_le_bytes).concat());
    assert_eq!(
        merged[32..40],
        merged[40..48],
        "no memory behind the contents"
    );

    // Entry 1: the new segment.
    let (vaddr, offset, filesz, align) = segments[1];
    assert!(filesz > 0 && vaddr >= code_end, "{segments:x?}");
    assert_eq!(
        (align, vaddr % 0x1_0000, offset % 0x1_0000),
        (0x1_0000, 0, 0)
    );
    assert_eq!(entry(&out, 1)[24..32], *b"TRUANT\x00\x01");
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
