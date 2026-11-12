//! Helpers for the PE tests: MinGW builds, programs run under Wine, and edits to the PE
//! headers of a compiled program (for hostile-header tests).
//!
//! The Wine tests skip (they print `SKIP:` and return) when Wine or the MinGW cross
//! compilers are missing, so they run wherever the tools exist and never fail elsewhere.
//! Wine prints a lot of noise on stderr; compare exit codes and stdout.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use super::behaviour::{Outcome, run_command_with_limit};

/// Wall-clock limit for one Wine run. Starting Wine takes a second or two on a warm prefix.
pub const WINE_LIMIT: Duration = Duration::from_secs(60);

/// Path of a file in `tests/fixtures/`.
pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

/// True when Wine and the MinGW compiler(s) the test needs are installed. Prints a note and
/// returns false when something is missing so the caller can skip.
pub fn require_wine_pe(need_32bit: bool) -> bool {
    if !super::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return false;
    }
    if need_32bit && !super::mingw32_available() {
        eprintln!("SKIP: i686-w64-mingw32-gcc is not installed");
        return false;
    }
    if !super::wine_available() {
        eprintln!("SKIP: wine64 is not installed");
        return false;
    }
    true
}

/// Compile C `src` with the 64-bit or the 32-bit MinGW compiler and the given flags.
/// Unlike `compile_pe32` this does not strip, so the COFF symbol table stays.
pub fn compile_pe_with(
    dir: &Path,
    suffix: &str,
    src: &str,
    bits: u32,
    flags: &[&str],
) -> Option<PathBuf> {
    let compiler = if bits == 32 {
        "i686-w64-mingw32-gcc"
    } else {
        "x86_64-w64-mingw32-gcc"
    };
    let src_path = dir.join(format!("{suffix}.c"));
    let ext = if flags.contains(&"-shared") {
        "dll"
    } else {
        "exe"
    };
    let out = dir.join(format!("{suffix}.{ext}"));
    std::fs::write(&src_path, src).unwrap();
    let status = Command::new(compiler)
        .args(flags)
        .arg("-o")
        .arg(&out)
        .arg(&src_path)
        .output();
    let _ = std::fs::remove_file(&src_path);
    match status {
        Ok(o) if o.status.success() => Some(out),
        Ok(o) => {
            eprintln!(
                "{compiler} failed for {suffix}: {}",
                String::from_utf8_lossy(&o.stderr)
            );
            None
        }
        Err(_) => None,
    }
}

/// A host path as Windows code under Wine sees it (`Z:` is the Unix root).
pub fn wine_path(path: &Path) -> String {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    format!("Z:{}", abs.display().to_string().replace('/', "\\"))
}

/// Run a Windows program under Wine and capture what it did.
pub fn run_wine_capture(exe: &Path, args: &[&str]) -> Outcome {
    run_wine_with_limit(exe, args, &[], WINE_LIMIT)
}

/// As [`run_wine_capture`] with extra environment variables and an explicit limit.
///
/// Wine's crash debugger is switched off (`winedbg.exe=d`): when a program crashes, Wine
/// starts `winedbg --auto`, which inherits the pipes of the run and outlives the time limit
/// (only `wine64` is killed), so a test of a crashing program hung for ten minutes and
/// more instead of failing. Without the debugger the program just ends with its exception
/// code.
pub fn run_wine_with_limit(
    exe: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    limit: Duration,
) -> Outcome {
    let mut cmd = Command::new("wine64");
    cmd.arg(exe)
        .args(args)
        .env("WINEDEBUG", "-all")
        .env("WINEDLLOVERRIDES", "winedbg.exe=d");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    run_command_with_limit(cmd, limit)
}

/// Compile the shared-memory harness (`tests/fixtures/pe_shm_harness.c`), which plays the
/// part of the fuzzer for a Windows target. Always built as a 64-bit program; Wine runs
/// 32-bit targets from it just as well.
pub fn compile_shm_harness(dir: &Path) -> Option<PathBuf> {
    let src = std::fs::read_to_string(fixture("pe_shm_harness.c")).ok()?;
    compile_pe_with(dir, "pe_shm_harness", &src, 64, &["-O1"])
}

/// What the shared-memory harness observed about one run of a target.
#[derive(Debug)]
pub struct ShmRun {
    /// Bytes of the 64 KiB coverage bitmap that the target set.
    pub edges: usize,
    /// The target's exit code as the harness saw it.
    pub target_exit: i64,
    /// What the target printed (the harness's own report line removed).
    pub target_stdout: String,
    /// Everything on stdout and stderr, for assertion messages.
    pub outcome: Outcome,
}

/// Run `target` under Wine through the harness, with the named mapping the rewritten
/// program's init code looks for. Returns None when the harness itself failed.
pub fn run_under_shm(harness: &Path, target: &Path, args: &[&str]) -> Option<ShmRun> {
    let target_arg = wine_path(target);
    let mut all_args: Vec<&str> = vec![&target_arg];
    all_args.extend_from_slice(args);
    let outcome = run_wine_capture(harness, &all_args);
    let stdout = String::from_utf8_lossy(&outcome.stdout).into_owned();
    let mut target_stdout = String::new();
    let mut report = None;
    for line in stdout.lines() {
        if let Some(rest) = line.trim_end().strip_prefix("edges=") {
            report = Some(rest.to_string());
        } else {
            target_stdout.push_str(line);
            target_stdout.push('\n');
        }
    }
    let rest = report?;
    let (edges, exit) = rest.split_once(" exit=")?;
    Some(ShmRun {
        edges: edges.parse().ok()?,
        target_exit: exit.trim().parse().ok()?,
        target_stdout,
        outcome,
    })
}

// ---------------------------------------------------------------------------
// Editing the headers of a compiled PE
// ---------------------------------------------------------------------------

/// Where the interesting header structures of a PE file are.
#[derive(Debug, Clone, Copy)]
pub struct PeLayout {
    /// File offset of the COFF file header.
    pub coff: usize,
    /// File offset of the optional header.
    pub opt: usize,
    /// File offset of the first section header.
    pub sections: usize,
    pub number_of_sections: usize,
    /// True for PE32+ (64-bit).
    pub is_64bit: bool,
}

impl PeLayout {
    /// Offset of `SectionAlignment` (the same in PE32 and PE32+).
    pub fn section_alignment_off(&self) -> usize {
        self.opt + 32
    }
    /// Offset of `FileAlignment` (the same in PE32 and PE32+).
    pub fn file_alignment_off(&self) -> usize {
        self.opt + 36
    }
    /// Offset of `SizeOfImage` (the same in PE32 and PE32+).
    pub fn size_of_image_off(&self) -> usize {
        self.opt + 56
    }
    /// Offset of the `Machine` field.
    pub fn machine_off(&self) -> usize {
        self.coff
    }
}

/// Read the layout of a PE file. Panics if `data` is not a well-formed PE: this is for
/// editing known-good compiler output.
pub fn pe_layout(data: &[u8]) -> PeLayout {
    let e_lfanew = u32::from_le_bytes(data[0x3C..0x40].try_into().unwrap()) as usize;
    assert_eq!(&data[e_lfanew..e_lfanew + 4], b"PE\0\0");
    let coff = e_lfanew + 4;
    let number_of_sections = u16::from_le_bytes(data[coff + 2..coff + 4].try_into().unwrap());
    let opt_size = u16::from_le_bytes(data[coff + 16..coff + 18].try_into().unwrap()) as usize;
    let opt = coff + 20;
    let magic = u16::from_le_bytes(data[opt..opt + 2].try_into().unwrap());
    PeLayout {
        coff,
        opt,
        sections: opt + opt_size,
        number_of_sections: number_of_sections as usize,
        is_64bit: magic == 0x20B,
    }
}

/// How many more 40-byte section headers fit in the header area (`SizeOfHeaders`).
pub fn free_section_slots(data: &[u8]) -> usize {
    let layout = pe_layout(data);
    let size_of_headers =
        u32::from_le_bytes(data[layout.opt + 60..layout.opt + 64].try_into().unwrap()) as usize;
    let table_end = layout.sections + layout.number_of_sections * 40;
    size_of_headers.saturating_sub(table_end) / 40
}

/// Rename the section called `from` to `to` (both at most 8 bytes). Returns false if there
/// is no such section.
pub fn rename_section(data: &mut [u8], from: &str, to: &str) -> bool {
    let layout = pe_layout(data);
    for i in 0..layout.number_of_sections {
        let h = layout.sections + i * 40;
        let name = &data[h..h + 8];
        let end = name.iter().position(|&b| b == 0).unwrap_or(8);
        if &name[..end] == from.as_bytes() {
            data[h..h + 8].fill(0);
            data[h..h + to.len()].copy_from_slice(to.as_bytes());
            return true;
        }
    }
    false
}

/// Write a little-endian `u32` at `off`.
pub fn put_u32(data: &mut [u8], off: usize, value: u32) {
    data[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

/// Write a little-endian `u16` at `off`.
pub fn put_u16(data: &mut [u8], off: usize, value: u16) {
    data[off..off + 2].copy_from_slice(&value.to_le_bytes());
}

/// Append a section header for an uninitialised read/write section of `vsize` bytes after the
/// last section and grow `SizeOfImage` to match. The image still parses; it is just huge,
/// which pushes any section the rewriter appends far from the code. The file needs spare room
/// in its header area (link with `-s`, which leaves few sections).
pub fn add_virtual_section(data: &mut [u8], name: &str, vsize: u32) {
    let layout = pe_layout(data);
    let align = u32::from_le_bytes(
        data[layout.section_alignment_off()..][..4]
            .try_into()
            .unwrap(),
    );
    let mut next_va = 0u32;
    for i in 0..layout.number_of_sections {
        let h = layout.sections + i * 40;
        let virtual_size = u32::from_le_bytes(data[h + 8..h + 12].try_into().unwrap());
        let va = u32::from_le_bytes(data[h + 12..h + 16].try_into().unwrap());
        next_va = next_va.max(va + virtual_size);
    }
    let new_va = next_va.div_ceil(align) * align;
    let h = layout.sections + layout.number_of_sections * 40;
    assert!(
        data[h..h + 40].iter().all(|&b| b == 0),
        "no free section header slot at {h:#x}"
    );
    data[h..h + name.len()].copy_from_slice(name.as_bytes());
    put_u32(data, h + 8, vsize);
    put_u32(data, h + 12, new_va);
    // SizeOfRawData and PointerToRawData stay zero: nothing is stored in the file.
    // IMAGE_SCN_CNT_UNINITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE
    put_u32(data, h + 36, 0xC000_0080);
    put_u16(
        data,
        layout.coff + 2,
        (layout.number_of_sections + 1) as u16,
    );
    put_u32(
        data,
        layout.size_of_image_off(),
        (new_va + vsize).div_ceil(align) * align,
    );
}
