//! The forkserver code in Mach-O output: how many forkservers there are.
//!
//! Static-only: there is no Darwin loader here, so the generated code is found and decoded in
//! the output of a rewrite of a synthetic file. Darwin's BSD syscalls are `mov eax,
//! 0x2000000 | n; syscall` on x86-64 and `mov x16, n; svc #0x80` on arm64.

mod common;

use common::*;
use truant::{RewriteConfig, rewrite};

/// Darwin's BSD syscall numbers (XNU `syscalls.master`).
const SYS_FORK: u32 = 2;

/// Everything the rewrite added: the bytes of the `__TR_*` segments, in file order.
fn added_code(output: &[u8]) -> Vec<u8> {
    let parsed = Parsed::parse(output).expect("the output parses");
    let mut code = Vec::new();
    for name in ["__TR_COV", "__TR_COV2"] {
        if let Some((_, bytes)) = segment_bytes(output, &parsed, name) {
            code.extend_from_slice(bytes);
        }
    }
    assert!(!code.is_empty(), "the rewrite added no segment");
    code
}

fn count(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|w| *w == needle)
        .count()
}

/// `mov eax, 0x2000000 | n; syscall`
fn x86_syscall(n: u32) -> Vec<u8> {
    let mut v = vec![0xB8];
    v.extend_from_slice(&(0x0200_0000 | n).to_le_bytes());
    v.extend_from_slice(&[0x0F, 0x05]);
    v
}

/// `movz x16, #n; svc #0x80`
fn arm64_syscall(n: u32) -> Vec<u8> {
    let mut v = (0xD280_0000u32 | (n << 5) | 16).to_le_bytes().to_vec();
    v.extend_from_slice(&0xD400_1001u32.to_le_bytes());
    v
}

/// A function with a conditional branch (so that there are blocks to instrument), padded to
/// 0x40 bytes; the persistent address is its first instruction.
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

fn x86_64_exe() -> MachoBuilder {
    MachoBuilder::exe_x86_64().text_bytes(&x86_64_text())
}

fn arm64_exe() -> MachoBuilder {
    MachoBuilder::exe_arm64().text_bytes(&arm64_text())
}

struct Case {
    forkserver: bool,
    persistent: bool,
    defer: bool,
}

/// Rewrite a synthetic executable and return the code the rewrite added.
fn rewritten(builder: MachoBuilder, case: &Case) -> Vec<u8> {
    let main = builder.text_va();
    let built = builder.symbol("_main", main).build();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, &built.bytes).unwrap();
    let mut config: RewriteConfig = coverage_config(&input, &output);
    config.forkserver = case.forkserver;
    if case.persistent {
        config.persistent_addr = Some(main);
        config.defer = case.defer;
    }
    rewrite(&config).unwrap_or_else(|e| panic!("rewrite failed: {e:#}"));
    added_code(&std::fs::read(&output).unwrap())
}

/// Every combination of the options: the number of `fork` calls in the added code is the
/// number of forkservers. The init code starts one unless the persistent wrapper is to
/// (`defer`); it used to start one as well, and the program then ran under two.
fn forkservers_are_counted(builder: impl Fn() -> MachoBuilder, fork: &[u8]) {
    for (case, expected) in [
        (
            Case {
                forkserver: false,
                persistent: false,
                defer: false,
            },
            0,
        ),
        (
            Case {
                forkserver: true,
                persistent: false,
                defer: false,
            },
            1,
        ),
        (
            Case {
                forkserver: true,
                persistent: true,
                defer: false,
            },
            1,
        ),
        (
            Case {
                forkserver: true,
                persistent: true,
                defer: true,
            },
            1,
        ),
    ] {
        let code = rewritten(builder(), &case);
        assert_eq!(
            count(&code, fork),
            expected,
            "forkserver={} persistent={} defer={}: number of forkservers",
            case.forkserver,
            case.persistent,
            case.defer
        );
    }
}

#[test]
fn x86_64_runs_one_forkserver_not_two() {
    forkservers_are_counted(x86_64_exe, &x86_syscall(SYS_FORK));
}

#[cfg(feature = "aarch64")]
#[test]
fn arm64_runs_one_forkserver_not_two() {
    forkservers_are_counted(arm64_exe, &arm64_syscall(SYS_FORK));
}
