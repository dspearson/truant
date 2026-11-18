//! Data that was appended to a program file.
//!
//! An AppImage is a small program with a file system behind it. A self-extracting archive,
//! an installer, a game that carries its scripts and a script that was packed together with
//! its interpreter are all made the same way: the data is appended to the program, and
//! nothing in the headers of the file says that it is there. The program finds it itself,
//! in one of three ways:
//!
//! * from the end of its file (an archive, a trailer with sizes),
//! * behind the end of the image as the headers give it: behind the section header table of
//!   an ELF file, behind the last section of a PE file,
//! * at an offset that it has stored.
//!
//! The rewrite puts its new segment (ELF) or sections (PE) at the end of the file, behind
//! that data. The data kept its offset, but it was no longer at the end of the file nor
//! behind the image: the program started and did not find what it carries, and the rewrite
//! had reported success. The data is now repeated at the end of the output, so that all
//! three ways lead to it.

mod common;

#[allow(unused_imports)]
use common::*;

#[allow(dead_code)]
const PAYLOAD: &[u8] = b"PAYLOAD-BEGINS-HERE:0123456789abcdef0123456789abcdef:PAYLOAD-ENDS-HERE";

/// What a program that looks for its data in the first two ways prints for [`PAYLOAD`].
#[allow(dead_code)]
const FOUND: &str = "from the end of the file: [AYLOAD-ENDS-HERE]\n\
                     behind the image:         [PAYLOAD-BEGINS-H]\n";

/// Prints the last sixteen bytes of its own file, and the sixteen bytes behind the end of
/// the image as the AppImage runtime works it out (the end of the section header table).
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const ELF_READER: &str = r#"
#include <elf.h>
#include <stdio.h>

static void show(const char *what, FILE *f)
{
    char bytes[17] = {0};
    size_t n = fread(bytes, 1, 16, f);
    for (size_t i = 0; i < n; i++)
        if (bytes[i] < 32 || bytes[i] > 126) bytes[i] = '.';
    printf("%s[%s]\n", what, bytes);
}

int main(void)
{
    FILE *f = fopen("/proc/self/exe", "rb");
    Elf64_Ehdr header;
    if (!f || fread(&header, sizeof header, 1, f) != 1) return 2;
    fseek(f, -16, SEEK_END);
    show("from the end of the file: ", f);
    fseek(f, (long)(header.e_shoff + (unsigned long)header.e_shentsize * header.e_shnum), SEEK_SET);
    show("behind the image:         ", f);
    return 0;
}
"#;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn an_elf_program_finds_the_data_that_was_appended_to_its_file() {
    use std::os::unix::fs::PermissionsExt;

    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let built = compile_bin(dir.path(), "reader", ELF_READER);
    let linked = std::fs::read(&built).unwrap();
    let original = dir.path().join("with_data");
    std::fs::write(&original, [&linked[..], PAYLOAD].concat()).unwrap();
    std::fs::set_permissions(&original, std::fs::Permissions::from_mode(0o755)).unwrap();
    let want = run_capture(&original, &[]);
    assert_eq!(
        String::from_utf8_lossy(&want.stdout),
        FOUND,
        "{}",
        want.describe()
    );

    let rewritten = dir.path().join("rewritten");
    rewrite_coverage(&original, &rewritten);
    assert_same_behaviour(&original, &rewritten, &[]);

    // The third way: the data is also still where it was.
    let image = std::fs::read(&rewritten).unwrap();
    assert_eq!(&image[linked.len()..][..PAYLOAD.len()], PAYLOAD);
    assert!(image.ends_with(PAYLOAD));

    // An image that is handed back in memory has the data as well.
    let config = coverage_config(std::path::Path::new(""), std::path::Path::new(""));
    let in_memory = truant::rewrite_bytes([&linked[..], PAYLOAD].concat(), &config).unwrap();
    assert!(in_memory.data.ends_with(PAYLOAD));

    // A program as the linker wrote it has nothing behind its image, before or after.
    let plain = dir.path().join("plain");
    rewrite_coverage(&built, &plain);
    let image = std::fs::read(&plain).unwrap();
    let elf = goblin::elf::Elf::parse(&image).unwrap();
    let table_end =
        elf.header.e_shoff + u64::from(elf.header.e_shnum) * u64::from(elf.header.e_shentsize);
    assert_eq!(table_end, image.len() as u64);
}

/// The same for a Windows program: the last sixteen bytes of its file, and the sixteen bytes
/// behind the contents of its last section, which is where an installer has its payload.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PE_READER: &str = r#"
#include <stdio.h>
#include <windows.h>

static void show(const char *what, FILE *f)
{
    char bytes[17] = {0};
    size_t n = fread(bytes, 1, 16, f);
    for (size_t i = 0; i < n; i++)
        if (bytes[i] < 32 || bytes[i] > 126) bytes[i] = '.';
    printf("%s[%s]\n", what, bytes);
}

int main(void)
{
    char path[MAX_PATH];
    unsigned char headers[4096];
    GetModuleFileNameA(NULL, path, sizeof path);
    FILE *f = fopen(path, "rb");
    if (!f || fread(headers, 1, sizeof headers, f) < 1024) return 2;
    unsigned pe = *(unsigned *)(headers + 0x3c);
    unsigned count = *(unsigned short *)(headers + pe + 6);
    unsigned char *section = headers + pe + 24 + *(unsigned short *)(headers + pe + 20);
    unsigned end = 0;
    for (unsigned i = 0; i < count; i++, section += 40) {
        unsigned size = *(unsigned *)(section + 16), at = *(unsigned *)(section + 20);
        if (size && at + size > end) end = at + size;
    }
    fseek(f, -16, SEEK_END);
    show("from the end of the file: ", f);
    fseek(f, (long)end, SEEK_SET);
    show("behind the image:         ", f);
    return 0;
}
"#;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_windows_program_finds_the_data_that_was_appended_to_its_file() {
    if !require_wine_pe(false) {
        return;
    }
    let dir = test_dir();
    // Stripped, as installers are: with a symbol table behind the sections the program
    // would not find the data behind its last section to begin with.
    let built = compile_pe_with(dir.path(), "reader", PE_READER, 64, &["-O1", "-s"])
        .expect("MinGW compile failed");
    let linked = std::fs::read(&built).unwrap();
    let original = dir.path().join("with_data.exe");
    std::fs::write(&original, [&linked[..], PAYLOAD].concat()).unwrap();
    let want = run_wine_capture(&original, &[]);
    assert_eq!(
        String::from_utf8_lossy(&want.stdout).replace("\r\n", "\n"),
        FOUND,
        "{}",
        want.describe()
    );

    let rewritten = dir.path().join("rewritten.exe");
    rewrite_coverage(&original, &rewritten);
    let got = run_wine_capture(&rewritten, &[]);
    assert_eq!(
        (want.code, &want.stdout),
        (got.code, &got.stdout),
        "\n--- original: {}\n--- rewritten: {}",
        want.describe(),
        got.describe()
    );

    let image = std::fs::read(&rewritten).unwrap();
    assert_eq!(&image[linked.len()..][..PAYLOAD.len()], PAYLOAD);
    assert!(image.ends_with(PAYLOAD));
}
