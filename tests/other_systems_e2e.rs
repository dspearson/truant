//! ELF files that are programs for another operating system.
//!
//! FreeBSD, NetBSD, OpenBSD and Solaris use ELF for the same processors as Linux, and such
//! files lie about on Linux machines: packages that ship a native module for every system
//! (`prebuilds/freebsd-x64/...`), test programs of the distribution. They were rewritten
//! like Linux programs, with code that makes the system calls of Linux, whose numbers mean
//! something else to another kernel.

mod common;

#[allow(unused_imports)]
use common::*;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const PROGRAM: &str = "int main(void) { return 0; }\n";

/// Where the header of an ELF file says what system it is for.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const EI_OSABI: usize = 7;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn rewrite_result(input: &std::path::Path) -> Result<truant::RewriteResult, String> {
    let output = input.with_extension("out");
    truant::rewrite(&coverage_config(input, &output)).map_err(|e| format!("{e:#}"))
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a_program_for_another_system_is_refused_with_the_reason() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let linux = std::fs::read(compile_bin(dir.path(), "linux", PROGRAM)).unwrap();

    // What the header says.
    for (mark, system) in [
        (2u8, "NetBSD"),
        (6, "Solaris"),
        (9, "FreeBSD"),
        (12, "OpenBSD"),
        (255, "a machine without an operating system"),
        (77, "another operating system"),
    ] {
        let mut image = linux.clone();
        image[EI_OSABI] = mark;
        let input = dir.path().join(format!("marked_{mark}"));
        std::fs::write(&input, image).unwrap();
        let message = rewrite_result(&input).expect_err("a program for another system");
        assert!(
            message.contains(&format!("a program for {system}, not for Linux")),
            "mark {mark}: {message}"
        );
    }
    // "None" and "GNU" are what the toolchains of Linux write.
    for mark in [0u8, 3] {
        let mut image = linux.clone();
        image[EI_OSABI] = mark;
        let input = dir.path().join(format!("marked_{mark}"));
        std::fs::write(&input, image).unwrap();
        rewrite_result(&input).unwrap_or_else(|e| panic!("mark {mark}: {e}"));
    }

    // NetBSD and OpenBSD leave the header alone; their programs name their interpreter.
    for (interpreter, system) in [
        ("/libexec/ld-elf.so.1", "FreeBSD"),
        ("/usr/libexec/ld.elf_so", "NetBSD"),
        ("/usr/libexec/ld.so", "OpenBSD"),
    ] {
        let flag = format!("-Wl,--dynamic-linker={interpreter}");
        let input = compile_bin_flags(dir.path(), system, PROGRAM, &["-pie", "-fPIE", &flag]);
        let message = rewrite_result(&input).expect_err("a program for another system");
        assert!(
            message.contains(&format!("a program for {system}, not for Linux")),
            "{interpreter}: {message}"
        );
    }
}
