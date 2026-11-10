//! Options that a Mach-O rewrite has to refuse, with the reason, before it writes anything.
//!
//! Static-only: synthetic files; nothing Mach-O runs here.

mod common;

use common::*;
use truant::{RewriteConfig, rewrite};

fn x86_64_text() -> Vec<u8> {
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

fn arm64_text() -> Vec<u8> {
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
}

/// `--heap-san` on a dynamic library used to take the path of a static ELF: the allocator
/// wrappers that are written into the binary are Linux x86-64 code (raw Linux system
/// calls). An x86-64 dylib that defines malloc and free got them patched in; any other
/// dylib was rewritten without a sanitiser and only a warning said so.
#[test]
fn heap_san_on_a_dynamic_library_is_refused() {
    for (what, builder) in [
        (
            "x86-64",
            MachoBuilder::dylib_x86_64().text_bytes(&x86_64_text()),
        ),
        (
            "arm64",
            MachoBuilder::dylib_arm64().text_bytes(&arm64_text()),
        ),
    ] {
        let text_va = builder.text_va();
        let built = builder
            .symbol("_malloc", text_va)
            .symbol("_free", text_va + 0x20)
            .build();
        let dir = test_dir();
        let (input, output) = (dir.path().join("in.dylib"), dir.path().join("out.dylib"));
        std::fs::write(&input, &built.bytes).unwrap();

        // The same file is fine without the option.
        let config: RewriteConfig = coverage_config(&input, &output);
        rewrite(&config).unwrap_or_else(|e| panic!("{what}: plain rewrite failed: {e:#}"));
        std::fs::remove_file(&output).unwrap();

        let mut config: RewriteConfig = coverage_config(&input, &output);
        config.heap_san = true;
        let err = format!(
            "{:#}",
            rewrite(&config).expect_err("--heap-san on a dylib must be refused")
        );
        assert!(
            err.contains("--heap-san") && err.contains("Mach-O") && err.contains("librar"),
            "{what}: {err}"
        );
        assert!(!output.exists(), "{what}: a refused rewrite left an output");
        let left: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left.len(), 1, "{what}: files were left behind: {left:?}");
    }
}
