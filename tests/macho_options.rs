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

#[cfg(feature = "aarch64")]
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
    #[cfg_attr(not(feature = "aarch64"), allow(unused_mut))]
    let mut libraries = vec![(
        "x86-64",
        MachoBuilder::dylib_x86_64().text_bytes(&x86_64_text()),
    )];
    // An arm64 file can only be rewritten by a build with the `aarch64` feature.
    #[cfg(feature = "aarch64")]
    libraries.push((
        "arm64",
        MachoBuilder::dylib_arm64().text_bytes(&arm64_text()),
    ));
    for (what, builder) in libraries {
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

/// `--sidecar-san` on a dynamic library was taken for the case of a static program: a
/// warning that the option "requires a dynamically linked binary", no sanitiser library,
/// and a rewrite that reported success.
#[test]
fn sidecar_san_on_a_dynamic_library_is_refused() {
    let built = MachoBuilder::dylib_x86_64()
        .text_bytes(&x86_64_text())
        .build();
    let dir = test_dir();
    let (input, output) = (dir.path().join("in.dylib"), dir.path().join("out.dylib"));
    std::fs::write(&input, &built.bytes).unwrap();

    // The same file is fine without the option.
    let config: RewriteConfig = coverage_config(&input, &output);
    rewrite(&config).unwrap_or_else(|e| panic!("plain rewrite failed: {e:#}"));
    std::fs::remove_file(&output).unwrap();

    let mut config: RewriteConfig = coverage_config(&input, &output);
    config.sidecar_san = true;
    let err = format!(
        "{:#}",
        rewrite(&config).expect_err("--sidecar-san on a dylib must be refused")
    );
    assert!(
        err.contains("--sidecar-san")
            && err.contains("shared library")
            && err.contains("executable that loads it"),
        "{err}"
    );
    assert!(!output.exists(), "a refused rewrite left an output");
    let left: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(left.len(), 1, "files were left behind: {left:?}");
}

/// Run the truant binary with `tools` in front of PATH (a stand-in `codesign` lives
/// there), retrying while the freshly written script is still "text file busy".
#[cfg(all(unix, feature = "aarch64"))]
fn truant_with_tools(tools: &std::path::Path, args: &[&std::ffi::OsStr]) -> std::process::Output {
    let mut path = std::ffi::OsString::from(tools);
    path.push(":");
    path.push(std::env::var_os("PATH").unwrap_or_default());
    for _ in 0..50 {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_truant"))
            .args(args)
            .env("PATH", &path)
            .output()
            .unwrap();
        if !String::from_utf8_lossy(&out.stderr).contains("ext file busy") {
            return out;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    panic!("the stand-in codesign stayed busy");
}

#[cfg(all(unix, feature = "aarch64"))]
fn write_codesign(tools: &std::path::Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    let script = tools.join("codesign");
    std::fs::write(&script, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// A Mach-O file that `codesign` refuses does not start on Apple Silicon. A failed
/// signature used to be a warning: the rewrite reported success and left the unsigned file.
/// It is an error now, nothing replaces the previous output, and a thin file and a
/// universal one behave alike. (`codesign` is a stand-in script: there is none here.)
#[cfg(all(unix, feature = "aarch64"))]
#[test]
fn a_rewrite_whose_output_cannot_be_signed_fails_and_leaves_the_old_output() {
    use std::ffi::OsStr;

    let thin = MachoBuilder::exe_arm64()
        .text_bytes(&arm64_text())
        .build()
        .bytes;
    let x86 = MachoBuilder::exe_x86_64()
        .text_bytes(&x86_64_text())
        .build()
        .bytes;
    let fat = build_fat(
        &[
            FatSliceSpec::new(0x0100_0007, 3, 12, x86),
            FatSliceSpec::new(0x0100_000C, 0, 14, thin.clone()),
        ],
        false,
    );

    for (what, image) in [("thin", &thin), ("universal", &fat)] {
        let dir = test_dir();
        let tools = test_dir();
        let (input, output) = (dir.path().join("in"), dir.path().join("out"));
        std::fs::write(&input, image).unwrap();
        let args: [&OsStr; 4] = [
            input.as_os_str(),
            OsStr::new("-o"),
            output.as_os_str(),
            OsStr::new("--no-forkserver"),
        ];

        // A codesign that works: the output is what codesign made of the file.
        write_codesign(
            tools.path(),
            "for last; do :; done\nprintf SIGNED >> \"$last\"",
        );
        let out = truant_with_tools(tools.path(), &args);
        assert!(
            out.status.success(),
            "{what}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let signed = std::fs::read(&output).unwrap();
        assert!(
            signed.ends_with(b"SIGNED"),
            "{what}: the output is not signed"
        );

        // A codesign that fails: exit status 1, the reason, and the old output untouched.
        write_codesign(
            tools.path(),
            "echo 'main executable failed strict validation' >&2\nexit 1",
        );
        let out = truant_with_tools(tools.path(), &args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{what}: {stderr}");
        assert!(
            stderr.contains("codesign") && stderr.contains("failed strict validation"),
            "{what}: {stderr}"
        );
        assert_eq!(
            std::fs::read(&output).unwrap(),
            signed,
            "{what}: the previous output was replaced by a file that could not be signed"
        );
        let mut left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left, ["in", "out"], "{what}: files were left behind");
    }
}
