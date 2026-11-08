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
