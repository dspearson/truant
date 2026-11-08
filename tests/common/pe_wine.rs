//! Helpers for the PE tests that run programs under Wine.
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

/// Run a Windows program under Wine and capture what it did.
pub fn run_wine_capture(exe: &Path, args: &[&str]) -> Outcome {
    run_wine_with_limit(exe, args, &[], WINE_LIMIT)
}

/// As [`run_wine_capture`] with extra environment variables and an explicit limit.
pub fn run_wine_with_limit(
    exe: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    limit: Duration,
) -> Outcome {
    let mut cmd = Command::new("wine64");
    cmd.arg(exe).args(args).env("WINEDEBUG", "-all");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    run_command_with_limit(cmd, limit)
}
