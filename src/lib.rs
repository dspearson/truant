//! Truant — static binary rewriter for arbitrary function hooking.
//!
//! Rewrites ELF, Mach-O, and PE binaries to insert hook trampolines at
//! specified function entry points. Supports pre/post/replace/return hook
//! modes, conditional hooks, hook chaining, and runtime toggle bytes.
//!
//! With the `coverage` feature enabled, also provides AFL-compatible coverage
//! instrumentation (SHM bitmaps, forkserver, persistent mode).

pub mod addr;
pub mod arch;
pub mod binary_patch;
pub mod bisect;
pub mod companion;
pub mod detect;
pub mod disasm;
pub mod elf;
pub mod elf_impl;
pub mod elf_targets;
pub mod error;
pub mod fat;
mod fenced;
mod go_fips;
mod go_functions;
pub mod hook_preload;
pub mod hook_trampoline;
pub mod hooks;
pub mod macho;
pub mod macho_disasm;
pub mod macho_impl;
pub mod macho_trampoline;
pub mod patcher;
pub mod pe;
pub mod pe_disasm;
pub mod pe_impl;
pub mod plan;
#[cfg(feature = "coverage")]
pub mod preload;
mod ranges;
mod replicated;
#[cfg(feature = "coverage")]
pub mod sidecar_preload;
pub mod traits;
pub mod trampoline;
mod v8_builtins;
pub mod x86_blocks;
mod x86_descent;
pub mod x86_reloc;

pub use arch::{X86_64Disassembler, X86_64TrampolineGenerator};
pub use detect::{BinaryFormat, CpuArchitecture, detect_architecture, detect_format};
pub use elf_impl::{ElfBinaryContext, ElfPatcher};
pub use error::TruantError;
pub use macho_impl::{MachOBinaryContext, MachOPatcher};
pub use pe_impl::{PeBinaryContext, PePatcher};

#[cfg(feature = "aarch64")]
pub use arch::{AArch64Disassembler, AArch64TrampolineGenerator};

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// What a rewrite that applies hooks to a Go program logs as a warning.
///
/// Measured on x86-64 with a handler that does nothing: a `pre` or a `post` hook on a
/// recursive function ended the program with a fatal error of the Go runtime as soon as
/// the stack of the goroutine had to grow, and a `return` hook as soon as the runtime
/// walked that stack. Hooks on a function that is only called near the top of a stack
/// worked.
pub const GO_HOOK_WARNING: &str = "hooks in a Go program are not reliable: the hook code runs \
    on the stack of a goroutine before the hooked function has checked that there is room \
    on it, and a return hook leaves a return address on that stack which the Go runtime does \
    not know (see \"Go programs\" in the README)";

/// Which of the blocks that could get a coverage patch do get one, by the address at which
/// the patch would begin. Ranges are `[start, end)`.
///
/// The filter is applied to the finished plan: what is safe to patch is decided for the
/// whole text first. It is for finding out which patch a program does not survive, and for
/// leaving code alone that must not be touched.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct PatchFilter {
    /// If not empty: only blocks whose patch begins in one of these ranges.
    pub only: Vec<(u64, u64)>,
    /// No block whose patch begins in one of these ranges.
    pub exclude: Vec<(u64, u64)>,
}

impl PatchFilter {
    /// True if the filter lets every block through.
    pub fn is_empty(&self) -> bool {
        self.only.is_empty() && self.exclude.is_empty()
    }

    /// True if a block whose patch begins at `va` is to be patched.
    pub fn allows(&self, va: u64) -> bool {
        let within =
            |ranges: &[(u64, u64)]| ranges.iter().any(|&(start, end)| start <= va && va < end);
        (self.only.is_empty() || within(&self.only)) && !within(&self.exclude)
    }

    /// A range as it is written on the command line: `0xSTART-0xEND` (the end is not part
    /// of it), `0xSTART+LENGTH`, or `0xADDRESS` for the one block that begins there.
    /// Numbers are hexadecimal with `0x` and decimal without.
    pub fn parse_range(text: &str) -> std::result::Result<(u64, u64), String> {
        let number = |text: &str| {
            let text = text.trim();
            let parsed = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
                Some(hex) => u64::from_str_radix(hex, 16),
                None => text.parse(),
            };
            parsed.map_err(|_| format!("`{text}` is no address"))
        };
        let (start, end) = if let Some((start, end)) = text.split_once('-') {
            (number(start)?, number(end)?)
        } else if let Some((start, length)) = text.split_once('+') {
            let start = number(start)?;
            let end = start
                .checked_add(number(length)?)
                .ok_or_else(|| format!("`{text}` runs over the end of the address space"))?;
            (start, end)
        } else {
            let start = number(text)?;
            (start, start.saturating_add(1))
        };
        if start >= end {
            return Err(format!("`{text}` is an empty range"));
        }
        Ok((start, end))
    }
}

/// Configuration for the rewrite operation.
#[derive(Debug, Clone)]
pub struct RewriteConfig {
    /// Path to the input binary.
    pub input: PathBuf,
    /// Path for the output binary.
    pub output: PathBuf,
    /// Whether to include the forkserver loop in the init code.
    pub forkserver: bool,
    /// Dry run: analyse, check the options, resolve the hooks and report, without writing
    /// anything. With `hooks` set the result carries the hook plan as text.
    pub dry_run: bool,
    /// Enable guard-page heap sanitiser (intercepts malloc/free/calloc/realloc/memalign/aligned_alloc/posix_memalign).
    pub heap_san: bool,
    /// Enable sidecar memory sanitiser (ring-buffer logging + shadow heap validation).
    /// Mutually exclusive with `heap_san`.
    pub sidecar_san: bool,
    /// Virtual address of function to wrap for persistent mode (skip re-fork).
    pub persistent_addr: Option<u64>,
    /// Number of iterations before re-forking in persistent mode (default 1000). Must be at
    /// least 1 when `persistent_addr` is set.
    pub persistent_count: u32,
    /// Defer forkserver to persistent entry point (requires `persistent_addr` and
    /// `forkserver`).
    /// Target runs all init code (dlopen, etc.) before forking — forked children
    /// inherit loaded libraries with zero re-init overhead.
    pub defer: bool,
    /// Ask for post-rewrite validation: run the rewritten binary once on a trivial input and
    /// require that it recorded at least one coverage edge (edge count > 0) and finished
    /// without being killed by a signal or by the time limit. The command-line tool calls
    /// [`validate`] when this is set and writes no output file; [`rewrite`] itself ignores the
    /// field, and [`validate`] works whatever it says.
    #[cfg(feature = "coverage")]
    pub validate: bool,
    /// Restrict coverage instrumentation to functions matching these module name substrings.
    /// None = instrument all blocks (default).
    pub instrument_modules: Option<Vec<String>>,
    /// Which of the blocks that could get a coverage patch do get one, by address.
    pub patch_filter: PatchFilter,
    /// Path to hook specification TOML file for arbitrary function hooking.
    pub hooks: Option<PathBuf>,
    /// Hook-only mode: apply hooks without coverage instrumentation.
    /// Skips SHM init, forkserver, coverage trampolines, and entry point redirection.
    pub no_coverage: bool,
}

/// Result of a successful rewrite.
#[derive(Debug)]
pub struct RewriteResult {
    /// Number of basic blocks instrumented.
    pub blocks_instrumented: usize,
    /// Number of blocks skipped.
    pub blocks_skipped: usize,
    /// Virtual address of the new segment.
    pub segment_va: u64,
    /// Size of the new segment in bytes.
    pub segment_size: u64,
    /// Output file path (None if dry run).
    pub output_path: Option<PathBuf>,
    /// Number of allocator functions intercepted by heap san (0–10).
    pub heap_san_intercepted: usize,
    /// Path to LD_PRELOAD heap sanitiser .so (for dynamically linked binaries).
    pub preload_lib_path: Option<PathBuf>,
    /// Path to LD_PRELOAD sidecar sanitiser .so (for dynamically linked binaries).
    pub sidecar_san_lib_path: Option<PathBuf>,
    /// Whether persistent mode was enabled.
    pub persistent_mode: bool,
    /// Number of hooks applied.
    pub hooks_applied: usize,
    /// Path to companion hook preload .so (for .so-based hooks).
    pub hook_preload_lib_path: Option<PathBuf>,
    /// For a dry run with `hooks` set: what the rewrite would do for every hook, as text
    /// (see [`hooks::describe_hook_plan`]). `None` in every other case.
    pub hook_plan: Option<String>,
    /// The coverage patches of the plan in address order: what [`PatchFilter`] chooses
    /// from, and what a dry run counts. A rewrite can still leave one of them out
    /// (`blocks_skipped`). Empty for a universal binary, whose slices each have a plan of
    /// their own.
    pub patch_plan: Vec<PlannedPatch>,
}

/// One coverage patch of the plan of a rewrite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedPatch {
    /// The address at which the patch begins.
    pub va: u64,
    /// Where that is in the input file.
    pub file_offset: u64,
    /// How many bytes of the original code the patch replaces.
    pub len: usize,
}

/// The plan as the result of a rewrite carries it.
fn patch_plan(blocks: &[disasm::BasicBlock]) -> Vec<PlannedPatch> {
    let mut plan: Vec<PlannedPatch> = blocks
        .iter()
        .map(|block| PlannedPatch {
            va: block.va,
            file_offset: block.file_offset,
            len: block.displaced_len,
        })
        .collect();
    plan.sort_by_key(|patch| patch.va);
    plan
}

/// Result of a post-rewrite validation run.
#[cfg(all(feature = "coverage", unix))]
#[derive(Debug)]
pub struct ValidateResult {
    /// Number of edges (non-zero bytes in coverage bitmap) observed during validation.
    pub edge_count: u64,
    /// Number of blocks instrumented in the rewritten binary.
    pub blocks_instrumented: usize,
    /// Whether validation succeeded: the binary ran to the end without a fatal signal and
    /// `edge_count > 0`.
    pub success: bool,
    /// Why the run failed: it could not be started, was killed by a signal, or was still
    /// running when the time limit expired. `None` when the run itself was fine (an
    /// `edge_count` of 0 can still make `success` false).
    pub error: Option<String>,
    /// The binary was still running when the time limit expired and was killed.
    /// `edge_count` then holds what it had recorded up to that point.
    pub timed_out: bool,
}

/// How long [`validate`] lets the rewritten binary run before it is killed.
#[cfg(all(feature = "coverage", unix))]
pub const DEFAULT_VALIDATE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// The 64 KiB SysV shared-memory segment that holds the coverage bitmap during validation,
/// attached to this process.
///
/// Dropping it detaches the segment and marks it for removal, so however `validate` is left
/// (an early `?`, a panic, the normal return) no segment is leaked in the kernel.
#[cfg(all(feature = "coverage", unix))]
struct ShmBitmap {
    id: libc::c_int,
    ptr: *mut libc::c_void,
}

#[cfg(all(feature = "coverage", unix))]
impl ShmBitmap {
    const SIZE: usize = 65536;

    fn create() -> Result<Self> {
        // SAFETY: shmget with IPC_PRIVATE always creates a new segment; no pointer is involved.
        // The result is checked straight away.
        let id = unsafe { libc::shmget(libc::IPC_PRIVATE, Self::SIZE, libc::IPC_CREAT | 0o600) };
        if id < 0 {
            anyhow::bail!("shmget failed: {}", std::io::Error::last_os_error());
        }
        // SAFETY: id is a valid segment id (checked above). The (void *)-1 error value is
        // handled below.
        let ptr = unsafe { libc::shmat(id, std::ptr::null(), 0) };
        if ptr as isize == -1 {
            let err = std::io::Error::last_os_error();
            // SAFETY: id is valid; IPC_RMID removes the segment (nothing is attached).
            unsafe {
                libc::shmctl(id, libc::IPC_RMID, std::ptr::null_mut());
            }
            anyhow::bail!("shmat failed: {err}");
        }
        // SAFETY: ptr is valid for SIZE bytes (shmat succeeded) and no other process has
        // attached yet.
        unsafe {
            std::ptr::write_bytes(ptr as *mut u8, 0, Self::SIZE);
        }
        Ok(Self { id, ptr })
    }

    /// The segment id, to hand to the target as `__AFL_SHM_ID`.
    fn id(&self) -> libc::c_int {
        self.id
    }

    /// Number of non-zero bytes in the bitmap.
    ///
    /// Call this only once every process that had the segment attached has been waited for:
    /// the read is not synchronised with writers.
    fn edge_count(&self) -> u64 {
        // SAFETY: ptr is valid for SIZE bytes until the guard is dropped, and the caller
        // guarantees that nothing writes to it any more.
        let bitmap = unsafe { std::slice::from_raw_parts(self.ptr as *const u8, Self::SIZE) };
        bitmap.iter().filter(|&&b| b != 0).count() as u64
    }
}

#[cfg(all(feature = "coverage", unix))]
impl Drop for ShmBitmap {
    fn drop(&mut self) {
        // SAFETY: ptr came from a successful shmat and is detached exactly once, here.
        // IPC_RMID marks the segment for removal once every process has detached.
        unsafe {
            libc::shmdt(self.ptr);
            libc::shmctl(self.id, libc::IPC_RMID, std::ptr::null_mut());
        }
    }
}

/// How a run under [`run_with_timeout`] ended.
#[cfg(all(feature = "coverage", unix))]
enum RunOutcome {
    Exited(std::process::ExitStatus),
    /// Still running at the deadline; it has been killed and reaped.
    TimedOut,
}

/// Run `command` with no stdin and its output discarded, killing it if it is still running
/// after `timeout`.
///
/// The child is always reaped before this returns, so nothing is left running or a zombie.
/// Only the child itself is killed, not processes it started: it stays in this process's
/// group so that Ctrl-C still reaches it.
#[cfg(all(feature = "coverage", unix))]
fn run_with_timeout(
    mut command: std::process::Command,
    timeout: std::time::Duration,
) -> std::io::Result<RunOutcome> {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    // `spawn` inherits stdin unless told otherwise (unlike `output`): a target that reads it
    // would block on the terminal.
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let deadline = Instant::now() + timeout;
    let mut nap = Duration::from_millis(1);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(RunOutcome::Exited(status)),
            Ok(None) => {}
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        }
        let now = Instant::now();
        if now >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(RunOutcome::TimedOut);
        }
        // Back off from 1 ms to 20 ms: quick programs are noticed quickly, slow ones do not
        // keep the CPU busy.
        std::thread::sleep(nap.min(deadline - now));
        nap = (nap * 2).min(Duration::from_millis(20));
    }
}

/// Validate a binary by rewriting it to a temp path and running it once, for at most
/// [`DEFAULT_VALIDATE_TIMEOUT`].
///
/// Rewrites to a secure temp directory, passes a trivial input file, sets up a SysV SHM
/// segment, runs the binary and counts the edges it recorded. Succeeds when the run ends
/// without a fatal signal and `edge_count > 0`; a binary still running at the time limit is
/// killed and reported as a failure (see [`ValidateResult::timed_out`]). The shared-memory
/// segment is always removed again.
#[cfg(all(feature = "coverage", unix))]
pub fn validate(config: &RewriteConfig) -> Result<ValidateResult> {
    validate_with_timeout(config, DEFAULT_VALIDATE_TIMEOUT)
}

/// [`validate`] with an explicit limit on how long the rewritten binary may run.
#[cfg(all(feature = "coverage", unix))]
pub fn validate_with_timeout(
    config: &RewriteConfig,
    timeout: std::time::Duration,
) -> Result<ValidateResult> {
    // Validation runs the rewritten file as a program. An ELF shared library is not one: it
    // was started all the same, and the failure read "binary exited with signal 11 (may
    // indicate crash on trivial input)". (A Mach-O library is loaded by a small program on
    // macOS, see below.)
    let is_elf_library = std::fs::read(&config.input).is_ok_and(|data| {
        matches!(detect_format(&data), Ok(BinaryFormat::Elf))
            && elf::ElfContext::parse(&data).is_ok_and(|ctx| ctx.is_shared_object)
    });
    if is_elf_library {
        anyhow::bail!(
            "--validate runs the rewritten file as a program, and {} is a shared library. \
             Rewrite it without --validate and look at it in a program that loads it: \
             `AFL_NO_FORKSRV=1 afl-showmap -o map -- <program>` shows the coverage the \
             library reports",
            config.input.display()
        );
    }

    // Use secure temp files to avoid predictable paths and symlink races.
    let tmp_dir = tempfile::tempdir().context("failed to create temp directory for validation")?;
    let tmp_output = tmp_dir.path().join("output");
    let tmp_input = tmp_dir.path().join("input");

    // Write trivial input (16 zero bytes)
    std::fs::write(&tmp_input, [0u8; 16])
        .with_context(|| format!("failed to write temp input {}", tmp_input.display()))?;

    // Build a rewrite config matching the user's actual settings, but targeting
    // the temp output and with validate/dry_run disabled to avoid recursion.
    let rewrite_cfg = RewriteConfig {
        input: config.input.clone(),
        output: tmp_output.clone(),
        forkserver: config.forkserver,
        dry_run: false,
        heap_san: config.heap_san,
        sidecar_san: config.sidecar_san,
        persistent_addr: config.persistent_addr,
        persistent_count: config.persistent_count,
        defer: config.defer,
        #[cfg(feature = "coverage")]
        validate: false,
        instrument_modules: config.instrument_modules.clone(),
        patch_filter: config.patch_filter.clone(),
        hooks: config.hooks.clone(),
        no_coverage: config.no_coverage,
    };

    let rewrite_result = match rewrite(&rewrite_cfg) {
        Ok(r) => r,
        Err(e) => {
            anyhow::bail!("rewrite failed during validation: {}", e);
        }
    };
    let blocks_instrumented = rewrite_result.blocks_instrumented;

    // Detect if the input is a Mach-O dylib (filetype = MH_DYLIB = 6).
    // For dylibs we cannot run them directly — build a minimal dlopen harness.
    let is_macho_dylib = {
        let input_data = std::fs::read(&config.input).with_context(|| {
            format!(
                "failed to read {} for dylib detection",
                config.input.display()
            )
        })?;
        // Mach-O magic: 0xFEEDFACF (64-bit LE) or 0xCEFAEDFE (64-bit BE)
        // MH_DYLIB = 6 at offset 12 (after magic, cputype, cpusubtype)
        if input_data.len() >= 16 {
            let magic = u32::from_le_bytes(input_data[0..4].try_into().unwrap_or([0; 4]));
            let filetype = u32::from_le_bytes(input_data[12..16].try_into().unwrap_or([0; 4]));
            (magic == 0xFEED_FACF || magic == 0xCEFA_EDFE) && filetype == 6
        } else {
            false
        }
    };

    // The coverage bitmap. The guard removes the segment however this function is left.
    let shm = ShmBitmap::create()?;

    // For dylibs: compile a dlopen harness that loads the rewritten dylib AND calls
    // its exported functions (to trigger trampolines and write coverage edges).
    // The dylib init code (called via LC_ROUTINES_64 or __mod_init_func) reads
    // __AFL_SHM_ID from KERN_PROCARGS2, attaches SHM, stores the pointer.
    // Trampolines only fire when code runs, so we must call exported functions.
    let command: std::io::Result<std::process::Command> = if is_macho_dylib {
        #[cfg(target_os = "macos")]
        {
            let tmp_harness = tmp_dir.path().join("harness");
            let harness_src_path = tmp_dir.path().join("harness.c");

            // Extract exported function symbols from the ORIGINAL input dylib using nm.
            // nm -g -j lists global symbols one per line (just names, no address/type).
            // Filter to those starting with '_' and strip the leading underscore for dlsym.
            let nm_out = std::process::Command::new("nm")
                .args(["-g", "-j", config.input.to_str().unwrap_or("")])
                .output()
                .ok();
            let exported_syms: Vec<String> = nm_out
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| {
                    s.lines()
                        .filter(|l| {
                            l.starts_with('_')
                            // Skip ObjC/C++ noise: +[, -[, __block_descriptor, etc.
                            && !l.contains("__block_descriptor")
                            && !l.starts_with("__Z")   // C++ mangled
                            && !l.starts_with("___Z")
                        }) // C++ mangled (macOS leading _)
                        .map(|l| l.trim_start_matches('_').to_string())
                        .take(32) // limit to first 32 symbols
                        .collect()
                })
                .unwrap_or_default();

            tracing::info!(
                "dylib validate: found {} exported symbols: {:?}",
                exported_syms.len(),
                &exported_syms[..exported_syms.len().min(8)]
            );

            // Build the call list — each symbol is called with (0,0,0,0,0,0) ints.
            // setjmp/signal protect against crashes from wrong argument types.
            let sym_calls: String = exported_syms.iter().map(|sym| {
                format!(
                    "    fn = dlsym(h, \"{sym}\"); \
                     if (fn && !setjmp(jmp_env)) {{ ((void(*)(long,long,long,long,long,long))fn)(0,0,0,0,0,0); }}\n"
                )
            }).collect();

            let harness_src = format!(
                r#"#include <dlfcn.h>
#include <setjmp.h>
#include <signal.h>
#include <stdlib.h>
#include <stdio.h>
static jmp_buf jmp_env;
static void crash_handler(int sig) {{ (void)sig; longjmp(jmp_env, 1); }}
int main(int argc, char **argv) {{
    (void)argc; (void)argv;
    void *h = dlopen("{dylib}", RTLD_LAZY | RTLD_LOCAL);
    if (!h) {{ fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }}
    signal(SIGSEGV, crash_handler);
    signal(SIGBUS, crash_handler);
    void *fn;
{sym_calls}    dlclose(h);
    return 0;
}}
"#,
                dylib = tmp_output.display(),
                sym_calls = sym_calls,
            );
            std::fs::write(&harness_src_path, &harness_src)
                .context("failed to write dlopen harness source")?;

            let cc_status = std::process::Command::new("cc")
                .args([
                    "-o",
                    tmp_harness
                        .to_str()
                        .ok_or_else(|| anyhow::anyhow!("harness path is not valid UTF-8"))?,
                    harness_src_path.to_str().unwrap_or(""),
                ])
                .status();
            let _ = std::fs::remove_file(&harness_src_path);

            match cc_status {
                Ok(s) if s.success() => {
                    tracing::info!(
                        "compiled dlopen harness for dylib validation ({} syms)",
                        exported_syms.len()
                    );
                    let mut harness = std::process::Command::new(&tmp_harness);
                    harness.env("__AFL_SHM_ID", shm.id().to_string());
                    Ok(harness)
                }
                Ok(s) => Err(std::io::Error::other(format!(
                    "cc failed to compile dlopen harness (exit {:?})",
                    s.code()
                ))),
                Err(e) => Err(e),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            // Non-macOS: dylibs are ELF .so files; run as executable is not supported.
            // Fall through to the standard path which will fail gracefully.
            let mut target = std::process::Command::new(&tmp_output);
            target
                .arg(&tmp_input)
                .env("__AFL_SHM_ID", shm.id().to_string());
            Ok(target)
        }
    } else {
        // Executables: run directly
        let mut target = std::process::Command::new(&tmp_output);
        target
            .arg(&tmp_input)
            .env("__AFL_SHM_ID", shm.id().to_string());
        Ok(target)
    };

    // run_with_timeout has reaped the child by the time it returns, so nothing writes to the
    // bitmap while it is counted.
    let run_result = command.and_then(|command| run_with_timeout(command, timeout));
    let edge_count = shm.edge_count();

    // tmp_dir is cleaned up on drop (tempfile::TempDir), the segment when `shm` drops.

    // Check execution result
    let mut timed_out = false;
    let error = match run_result {
        Err(e) => Some(format!("failed to execute binary: {}", e)),
        Ok(RunOutcome::TimedOut) => {
            timed_out = true;
            Some(format!(
                "binary was still running after {timeout:?} and was killed ({edge_count} edges \
                 recorded so far); a program that waits for input or serves requests needs a \
                 longer --validate-timeout"
            ))
        }
        Ok(RunOutcome::Exited(status)) => {
            use std::os::unix::process::ExitStatusExt;
            status.signal().map(|sig| {
                format!("binary exited with signal {sig} (may indicate crash on trivial input)")
            })
        }
    };

    // Success criterion: edge count > 0 means instrumentation is working.
    // We just need to observe at least one edge to confirm the SHM init code ran and
    // the coverage bitmap is being populated. The absolute threshold does not matter
    // since validation inputs are trivial (16 zero bytes, not representative workloads).
    let success = error.is_none() && edge_count > 0;

    tracing::info!(
        "validation: {} edges observed, {} blocks instrumented, {}",
        edge_count,
        blocks_instrumented,
        if success { "PASS" } else { "FAIL" }
    );

    Ok(ValidateResult {
        edge_count,
        blocks_instrumented,
        success,
        error,
        timed_out,
    })
}

/// Reject combinations of persistent-mode settings that cannot work, before touching the
/// input.
fn check_persistent_config(config: &RewriteConfig) -> error::Result<()> {
    if config.persistent_addr.is_some() && config.persistent_count == 0 {
        return Err(TruantError::InvalidConfig(
            "persistent_count must be at least 1".into(),
        ));
    }
    if config.defer {
        if config.persistent_addr.is_none() {
            return Err(TruantError::InvalidConfig(
                "defer places the forkserver at the persistent address, so it needs \
                 persistent_addr"
                    .into(),
            ));
        }
        if !config.forkserver {
            return Err(TruantError::InvalidConfig(
                "defer starts the forkserver at the persistent address, so it cannot be \
                 combined with forkserver: false (--no-forkserver)"
                    .into(),
            ));
        }
    }
    if config.persistent_addr.is_some() && !config.forkserver {
        tracing::warn!(
            "persistent mode without a forkserver cannot loop: the output runs the function \
             once, like the original"
        );
    }
    Ok(())
}

/// A binary rewritten in memory by [`rewrite_bytes`].
#[derive(Debug)]
pub struct RewrittenImage {
    /// The complete rewritten binary. It has been parsed again as the format it started as,
    /// the same check that guards the file [`rewrite`] writes. Empty for a dry run.
    pub data: Vec<u8>,
    /// What the rewrite did. `output_path` and the companion library paths are always `None`.
    pub result: RewriteResult,
}

/// Rewrite an ELF, Mach-O or PE binary with AFL-compatible coverage instrumentation and/or
/// hooks, reading and writing files.
pub fn rewrite(config: &RewriteConfig) -> error::Result<RewriteResult> {
    check_persistent_config(config)?;
    let data = std::fs::read(&config.input)
        .with_context(|| format!("failed to read {}", config.input.display()))?;
    rewrite_impl(config, data, None)
}

/// Rewrite the binary in `data` and return the result in memory: no input file is read and
/// no output file is written, and `config.input` and `config.output` are not used.
///
/// This is the same pipeline as [`rewrite`], which makes it the entry point for fuzzing and
/// for embedding. Hostile input gives an `Err`, never a panic. What cannot be done without
/// files is refused with [`TruantError::InvalidConfig`]: the companion libraries of
/// `sidecar_san` and of `heap_san` for anything but a static ELF, hooks whose handlers live
/// in a library, and a universal (fat) binary, which is rewritten slice by slice (pass a
/// slice). Mach-O output is not codesigned.
pub fn rewrite_bytes(data: Vec<u8>, config: &RewriteConfig) -> error::Result<RewrittenImage> {
    check_persistent_config(config)?;
    let mut image = Vec::new();
    let result = rewrite_impl(config, data, Some(&mut image))?;
    Ok(RewrittenImage {
        data: image,
        result,
    })
}

/// Whether the options need a companion library that is a file next to the output: the
/// sidecar sanitiser, and the heap sanitiser of anything but a static ELF.
fn wants_companion_library(config: &RewriteConfig, format: BinaryFormat, dynamic: bool) -> bool {
    config.sidecar_san || (config.heap_san && (format != BinaryFormat::Elf || dynamic))
}

/// The pipeline behind [`rewrite`] and [`rewrite_bytes`]. With `capture`, the rewritten image
/// is stored there and nothing is written to disk.
fn rewrite_impl(
    config: &RewriteConfig,
    data: Vec<u8>,
    capture: Option<&mut Vec<u8>>,
) -> error::Result<RewriteResult> {
    // Auto-detect binary format
    let binary_format = detect_format(&data).map_err(|_| TruantError::UnsupportedFormat)?;

    // The sidecar sanitiser has no Windows runtime. Refuse up front, instead of writing a
    // companion DLL that does not do what the flag says.
    if config.sidecar_san && binary_format == BinaryFormat::Pe {
        return Err(TruantError::InvalidConfig(
            "--sidecar-san is not supported for PE files (the sidecar sanitiser has no Windows \
             implementation); --heap-san works on PE files"
                .into(),
        ));
    }

    tracing::info!(
        "parsing {:?}: {} ({} bytes)",
        binary_format,
        config.input.display(),
        data.len()
    );

    // Fat binary: extract, instrument each slice, re-package
    if binary_format == BinaryFormat::Fat {
        if capture.is_some() {
            return Err(TruantError::InvalidConfig(
                "a universal (fat) binary is rewritten slice by slice from a file; pass one of \
                 its slices to rewrite_bytes"
                    .into(),
            ));
        }
        return fat::rewrite_fat(config).map_err(TruantError::Other);
    }

    // Create format-specific context
    let ctx: Box<dyn traits::BinaryContext> = match binary_format {
        BinaryFormat::Elf => {
            Box::new(ElfBinaryContext::parse(&data).context("ELF analysis failed")?)
        }
        BinaryFormat::MachO => {
            Box::new(MachOBinaryContext::parse(&data).context("Mach-O analysis failed")?)
        }
        BinaryFormat::Pe => {
            let ctx = PeBinaryContext::parse(&data).context("PE analysis failed")?;
            if pe::is_native_image(&data) {
                tracing::warn!(
                    "this is a native image (subsystem 1): a driver, or a program that runs \
                     before the Windows subsystem is there. On Windows such an image cannot \
                     import kernel32.dll, which the code that a rewrite adds calls; the output \
                     can work under Wine, where drivers run in an ordinary process"
                );
            }
            Box::new(ctx)
        }
        BinaryFormat::Fat => unreachable!("fat binaries handled above"),
    };

    tracing::info!(
        ".text: VA=0x{:x} size={} entry=0x{:x} symbols={}",
        ctx.text_section_va(),
        ctx.text_section_size(),
        ctx.entry_point(),
        ctx.func_symbols().len(),
    );

    // The output of a rewrite cannot be rewritten again (ELF only; see the error).
    if let Some(elf_ctx) = ctx.as_any().downcast_ref::<ElfBinaryContext>()
        && elf_ctx.inner().already_rewritten
    {
        return Err(TruantError::AlreadyRewritten);
    }

    // Where the program header entry of the new segment comes from (ELF only), which is
    // what a rewrite costs the file besides its patches.
    if let Some(elf_ctx) = ctx.as_any().downcast_ref::<ElfBinaryContext>() {
        let (source, costs) =
            elf_impl::patcher::phdr_entry_source(elf_ctx.inner(), data.len() as u64);
        if costs {
            tracing::warn!("the program header entry of the new segment is {source}");
        } else {
            tracing::info!("the program header entry of the new segment is {source}");
        }
    }

    // Create architecture-specific disassembler
    let disasm: Box<dyn traits::Disassembler> = match ctx.architecture() {
        CpuArchitecture::X86 | CpuArchitecture::X86_64 => Box::new(X86_64Disassembler::new()),
        CpuArchitecture::AArch64 => {
            #[cfg(feature = "aarch64")]
            {
                Box::new(AArch64Disassembler::new())
            }
            #[cfg(not(feature = "aarch64"))]
            {
                return Err(TruantError::UnsupportedFormat);
            }
        }
    };

    // Hooks and the persistent entry need facts about the code (instruction boundaries,
    // branch targets) even when coverage is off, so analyse in that case too.
    let needs_code_facts = config.hooks.is_some() || config.persistent_addr.is_some();
    let mut code_facts = None;
    let blocks = if config.no_coverage && !needs_code_facts {
        tracing::info!("--no-coverage: skipping basic block discovery");
        Vec::new()
    } else {
        let result = disasm
            .find_basic_blocks(&data, &*ctx, &config.instrument_modules)
            .context("basic block detection failed")?;
        let mut result = result;
        result.log_skip_summary();
        tracing::info!(
            "detected {} instrumentable basic blocks",
            result.blocks.len()
        );
        // What the user asked to have patched, or not patched. The analysis above went by
        // the whole text all the same. (Without coverage nothing is patched, and there
        // is nothing to choose from.)
        if !config.patch_filter.is_empty() && !config.no_coverage {
            let all = result.blocks.len();
            result
                .blocks
                .retain(|block| config.patch_filter.allows(block.va));
            if result.blocks.is_empty() && all > 0 {
                return Err(TruantError::InvalidConfig(format!(
                    "--only / --exclude leave none of the {all} blocks to be patched"
                )));
            }
            tracing::info!(
                "--only / --exclude leave {} of the {all} blocks to be patched",
                result.blocks.len()
            );
        }
        code_facts = result.facts;
        if config.no_coverage {
            Vec::new()
        } else {
            result.blocks
        }
    };

    // The persistent loop and the forkserver are part of the program that runs; a library is
    // loaded into it. An ELF shared library used to be rewritten without either, and the
    // result said that persistent mode was on.
    if let Some(addr) = config.persistent_addr
        && ctx.is_shared_object()
    {
        let library = match binary_format {
            BinaryFormat::Pe => "a DLL",
            BinaryFormat::MachO => "a Mach-O dynamic library",
            _ => "a shared library",
        };
        return Err(TruantError::InvalidConfig(format!(
            "persistent mode is not supported for {library} (--persistent-addr 0x{addr:x}): the \
             loop and the forkserver run in the program that loads it. Rewrite that program \
             with --persistent-addr, with the address of a function of its own (the one that \
             calls into the library, for one)"
        )));
    }

    // Mutual exclusivity check
    if config.heap_san && config.sidecar_san {
        return Err(TruantError::InvalidConfig(
            "--heap-san and --sidecar-san are mutually exclusive".into(),
        ));
    }

    // The sidecar sanitiser is a library of its own, which the dynamic loader puts in front
    // of the C library when a program starts. A library is not started, and a statically
    // linked program has no loader. Writing either without the sanitiser, with a warning,
    // hands back a file that looks sanitised and is not.
    if config.sidecar_san && ctx.is_shared_object() {
        return Err(TruantError::InvalidConfig(
            "--sidecar-san is not supported for a shared library: the sanitiser is a library \
             of its own that is loaded when a program starts (LD_PRELOAD, \
             DYLD_INSERT_LIBRARIES). Rewrite the library without --sidecar-san and use \
             --sidecar-san on the executable that loads it: the sanitiser covers every \
             library in the process"
                .into(),
        ));
    }
    if config.sidecar_san && !ctx.is_dynamic() {
        return Err(TruantError::InvalidConfig(
            "--sidecar-san needs a dynamically linked program: the sanitiser is a library \
             that the dynamic loader puts in front of the C library (LD_PRELOAD), and a \
             statically linked program has no dynamic loader. --heap-san works on a \
             statically linked x86-64 program"
                .into(),
        ));
    }

    // For dynamically linked binaries, GOT patching only intercepts calls through
    // the main binary's PLT. Shared libraries (Qt, glibc, etc.) resolve allocator
    // symbols through their own PLT, bypassing our wrappers entirely. This causes
    // crashes when a shared library realloc/frees a pointer from our guard-page
    // allocator. Use LD_PRELOAD instead — it overrides symbols globally.
    #[cfg(feature = "coverage")]
    let use_preload = config.heap_san && ctx.is_dynamic();
    let inline_heap_san = config.heap_san && !ctx.is_dynamic();

    // The allocator wrappers that are written into a binary are Linux x86-64 code: they get
    // their memory with raw Linux system calls. They are for a static ELF. The only Mach-O
    // file that would take this path is a dynamic library.
    if inline_heap_san && binary_format == BinaryFormat::MachO {
        return Err(TruantError::InvalidConfig(
            "--heap-san is not supported for a Mach-O dynamic library: the allocator wrappers \
             that would be written into it are Linux code. Rewrite the library without \
             --heap-san and use --heap-san on the executable that loads it: the sanitiser \
             library generated for the executable (DYLD_INSERT_LIBRARIES) covers every \
             library in the process"
                .into(),
        ));
    }
    // An ELF shared library would get them, through the slots its calls of malloc and free
    // go through. That gives one library an allocator of its own: memory that the rest of
    // the process frees, or that the library frees for it, is handed to an allocator that
    // never saw it. And a loader that binds every call when it loads the library (`-z now`,
    // `LD_BIND_NOW`) fills the slots again, which leaves no sanitiser at all.
    if inline_heap_san && binary_format == BinaryFormat::Elf && ctx.is_shared_object() {
        return Err(TruantError::InvalidConfig(
            "--heap-san is not supported for an ELF shared library: the allocator calls of one \
             library cannot be redirected on their own (the rest of the process frees what the \
             library allocates, and the dynamic loader may bind the calls again when it loads \
             the library). Rewrite the library without --heap-san and use --heap-san on the \
             executable that loads it: the sanitiser library generated for the executable \
             (LD_PRELOAD) covers every library in the process"
                .into(),
        ));
    }

    // A static program is covered by wrappers around its own malloc and free, and these have
    // to be found. (The wrappers are x86-64 code; what is said about another architecture is
    // said by the patcher.)
    if inline_heap_san
        && matches!(ctx.architecture(), CpuArchitecture::X86_64)
        && let Some(elf_ctx) = ctx.as_any().downcast_ref::<ElfBinaryContext>()
    {
        elf::allocator_for_heap_san(elf_ctx.inner(), &data)
            .map_err(|e| TruantError::InvalidConfig(format!("{e:#}")))?;
    }

    // The companion libraries (heap sanitiser for dynamic binaries and PE, the sidecar
    // sanitiser always) are generated by code that only exists with the `coverage` feature.
    // Quietly skipping them would hand back a binary with no sanitiser.
    #[cfg(not(feature = "coverage"))]
    if wants_companion_library(config, binary_format, ctx.is_dynamic()) {
        return Err(TruantError::InvalidConfig(
            "--sidecar-san, and --heap-san for anything but a static ELF, need the `coverage` \
             feature, which this build of truant was compiled without"
                .into(),
        ));
    }
    // ... and a rewrite held in memory has no place to put a library file.
    if capture.is_some() && wants_companion_library(config, binary_format, ctx.is_dynamic()) {
        return Err(TruantError::InvalidConfig(
            "the sanitiser options that generate a companion library (sidecar_san, and heap_san \
             for anything but a static ELF) need a file to put it next to; they cannot be used \
             with rewrite_bytes"
                .into(),
        ));
    }

    // The Go runtime looks up the address of an instruction that faults on a nil pointer,
    // so the block builders leave such instructions where they are in a Go program.
    let go_program = detect::is_go_program(&data);
    if go_program {
        tracing::info!("Go program: instructions that can fault on a nil pointer are not moved");
        if config.hooks.is_some() {
            tracing::warn!("{GO_HOOK_WARNING}");
        }
    }
    // The runtime of a .NET program compiled ahead of time knows a null reference in one
    // of its helpers by the address of the fault as well.
    if detect::is_dotnet_compiled_ahead(&data) {
        tracing::info!(
            ".NET program compiled ahead of time: instructions that can fault are not moved \
             (its runtime knows a null reference by the address of the fault)"
        );
    }

    // Create architecture-specific trampoline generator
    let tramp_gen: Box<dyn traits::TrampolineGenerator> = match ctx.architecture() {
        CpuArchitecture::X86 | CpuArchitecture::X86_64 => {
            Box::new(X86_64TrampolineGenerator::new())
        }
        CpuArchitecture::AArch64 => {
            #[cfg(feature = "aarch64")]
            {
                // The code of a Go program keeps data below its stack pointer, where the
                // coverage code would otherwise save its registers.
                if go_program {
                    tracing::info!(
                        "Go program: the coverage code leaves the {} bytes below the stack \
                         pointer alone",
                        arch::aarch64::trampoline_gen::GO_BELOW_SP
                    );
                    Box::new(AArch64TrampolineGenerator::keeping_below_sp(
                        arch::aarch64::trampoline_gen::GO_BELOW_SP,
                    ))
                } else {
                    Box::new(AArch64TrampolineGenerator::new())
                }
            }
            #[cfg(not(feature = "aarch64"))]
            {
                return Err(TruantError::UnsupportedFormat);
            }
        }
    };

    // --- Hook resolution (if configured) ---
    let mut hook_plan = None;
    let resolved_hooks = if let Some(ref hooks_path) = config.hooks {
        let hook_config =
            hooks::parse_hook_config(hooks_path).context("failed to parse hook config")?;
        if capture.is_some() && hooks::library_path(&hook_config).is_some() {
            return Err(TruantError::InvalidConfig(
                "hooks whose handlers live in a library need a companion library file next to \
                 the output; they cannot be used with rewrite_bytes"
                    .into(),
            ));
        }
        let resolved = match binary_format {
            BinaryFormat::Elf => {
                let elf_ctx = ctx
                    .as_any()
                    .downcast_ref::<ElfBinaryContext>()
                    .ok_or_else(|| anyhow::anyhow!("hook resolution requires ElfBinaryContext"))?;
                let min_displaced = match ctx.architecture() {
                    CpuArchitecture::AArch64 => 4,
                    CpuArchitecture::X86 | CpuArchitecture::X86_64 => 5,
                };
                let rh = hooks::resolve_hooks(&hook_config, &data, elf_ctx.inner(), min_displaced)
                    .context("failed to resolve hooks")?;
                tracing::info!("resolved {} hooks from {}", rh.len(), hooks_path.display());
                // A handler library that the loader cannot load is found out now, not
                // when the rewritten file is started.
                if let Some(library) = hooks::library_path(&hook_config) {
                    let library = std::path::absolute(library).unwrap_or(library.to_path_buf());
                    let doubts =
                        hooks::check_elf_handler_library(&library, &rh, elf_ctx.inner().e_machine)
                            .map_err(|e| TruantError::InvalidConfig(format!("{e:#}")))?;
                    for doubt in doubts {
                        tracing::warn!("{doubt}");
                    }
                }
                rh
            }
            BinaryFormat::MachO => {
                let macho_ctx = ctx
                    .as_any()
                    .downcast_ref::<MachOBinaryContext>()
                    .ok_or_else(|| {
                        anyhow::anyhow!("hook resolution requires MachOBinaryContext")
                    })?;
                let rh = hooks::resolve_hooks_macho(&hook_config, &data, macho_ctx.inner())
                    .context("failed to resolve hooks")?;
                tracing::info!("resolved {} hooks from {}", rh.len(), hooks_path.display());
                rh
            }
            BinaryFormat::Pe => {
                let pe_ctx = ctx
                    .as_any()
                    .downcast_ref::<PeBinaryContext>()
                    .ok_or_else(|| anyhow::anyhow!("hook resolution requires PeBinaryContext"))?;
                let rh = hooks::resolve_hooks_pe(&hook_config, &data, pe_ctx.inner())
                    .context("failed to resolve hooks")?;
                // The handler addresses of a 32-bit image are kept 4 bytes apart, but the
                // code that fills them in at start-up is told they are 8 apart. Only the
                // first one is where both expect it: a second handler would be called
                // through a slot that holds something else. Refused until that is repaired.
                if !pe_ctx.inner().is_64bit && hooks::count_library_hooks(&rh) > 1 {
                    return Err(TruantError::InvalidConfig(
                        "a 32-bit PE file can have one hook with a library handler only: with \
                         more, every handler but the first would be called through a wrong \
                         address. Use a single library handler, or `shellcode` handlers"
                            .into(),
                    ));
                }
                tracing::info!("resolved {} hooks from {}", rh.len(), hooks_path.display());
                rh
            }
            BinaryFormat::Fat => unreachable!("fat binaries handled above"),
        };
        if config.dry_run {
            hook_plan = Some(hooks::describe_hook_plan(&hook_config, &resolved));
        }
        resolved
    } else {
        Vec::new()
    };

    // Check every patch window against the others and against the code; coverage blocks
    // that collide with a hook or the persistent entry are dropped.
    let persistent_window = match config.persistent_addr {
        Some(addr) if !ctx.is_shared_object() => Some(
            persistent_window(binary_format, &*ctx, &data, addr)
                .context("cannot use --persistent-addr")?,
        ),
        _ => None,
    };
    let chosen = blocks.len();
    let blocks = plan::reconcile(
        blocks,
        &resolved_hooks,
        persistent_window,
        code_facts.as_ref(),
    )
    .map_err(|e| TruantError::InvalidConfig(format!("{e:#}")))?
    .blocks;
    // A choice of blocks that leaves none is an error, also when the last of them go here.
    if blocks.is_empty() && chosen > 0 && !config.patch_filter.is_empty() {
        return Err(TruantError::InvalidConfig(format!(
            "--only / --exclude leave no block to be patched: the {chosen} that they choose \
             lie where a hook or the persistent function is patched in"
        )));
    }
    if binary_format == BinaryFormat::Elf {
        plan::check_return_hook_at_elf_entry(&resolved_hooks, ctx.entry_point())
            .map_err(|e| TruantError::InvalidConfig(format!("{e:#}")))?;
    }
    if matches!(ctx.architecture(), CpuArchitecture::AArch64) {
        let start = ctx.text_section_offset() as usize;
        let text = start
            .checked_add(ctx.text_section_size() as usize)
            .and_then(|end| data.get(start..end));
        if let Some(text) = text {
            plan::check_aarch64_return_hooks(
                &resolved_hooks,
                text,
                ctx.text_section_va(),
                ctx.func_symbols(),
            )
            .map_err(|e| TruantError::InvalidConfig(format!("{e:#}")))?;
        }
    }

    // A dry run stops here: the options, the hooks and the patch plan have been checked
    // like a real rewrite would check them, and nothing has been written.
    if config.dry_run {
        return Ok(RewriteResult {
            blocks_instrumented: blocks.len(),
            blocks_skipped: 0,
            segment_va: 0,
            segment_size: 0,
            output_path: None,
            heap_san_intercepted: 0,
            preload_lib_path: None,
            sidecar_san_lib_path: None,
            persistent_mode: config.persistent_addr.is_some(),
            hooks_applied: 0,
            hook_preload_lib_path: None,
            hook_plan,
            patch_plan: patch_plan(&blocks),
        });
    }

    // Create format-specific patcher
    let patcher: Box<dyn traits::Patcher> = match binary_format {
        BinaryFormat::Elf => Box::new(ElfPatcher::new(tramp_gen)),
        BinaryFormat::MachO => Box::new(MachOPatcher::new(tramp_gen)),
        BinaryFormat::Pe => {
            let mut pe_patcher = PePatcher::new(tramp_gen);
            // For PE, set the hook library path so that init code can embed
            // LoadLibraryA + GetProcAddress calls (no companion DLL needed).
            if let Some(ref hooks_path) = config.hooks {
                let hook_config = hooks::parse_hook_config(hooks_path)?;
                if let Some(lib_path) = hooks::library_path(&hook_config) {
                    pe_patcher.set_hook_library_path(lib_path.to_string_lossy().into_owned());
                }
            }
            Box::new(pe_patcher)
        }
        BinaryFormat::Fat => unreachable!("fat binaries handled above"),
    };

    // An ELF file with handlers from a library names the companion library that connects
    // them as a library it needs. The companion is built further down, when the patcher
    // has said where the handler slots are; its path is known now. An image that is only
    // handed back in memory has no file for a companion to stand next to.
    let elf_hook_companion = (binary_format == BinaryFormat::Elf
        && capture.is_none()
        && hooks::count_library_hooks(&resolved_hooks) > 0)
        .then(|| {
            let path = hook_preload::hook_preload_lib_path(&config.output, false);
            std::path::absolute(&path).unwrap_or(path)
        });

    let instrumentation_opts = crate::patcher::InstrumentationOptions {
        enable_forkserver: config.forkserver,
        enable_heap_san: inline_heap_san,
        persistent_addr: config.persistent_addr,
        persistent_count: config.persistent_count,
        defer: config.defer,
        no_coverage: config.no_coverage,
        needed_library: elf_hook_companion.as_deref().map(path_bytes),
    };

    // What a Go program checks of its own code when it runs in FIPS 140 mode, as the file
    // has it now: the sum is made again behind the last change to the image.
    let go_self_check = go_fips::self_check(&data);

    // Data that was appended to the file: see `repeat_appended_data`.
    let appended = ctx
        .appended_data()
        .and_then(|(start, end)| data.get(usize::try_from(start).ok()?..usize::try_from(end).ok()?))
        .map(<[u8]>::to_vec);

    // Only the appended data, the PE companion-DLL step and the sum of a Go program's
    // self-check below change the patched image.
    let mut patch_result = patcher
        .patch(&*ctx, &blocks, data, &instrumentation_opts, &resolved_hooks)
        .context("patching failed")?;

    // In memory: the validated image is the result.
    if let Some(capture) = capture {
        repeat_appended_data(&mut patch_result.data, appended.as_deref());
        settle_go_self_check(go_self_check, &mut patch_result.data);
        validate_image(binary_format, &patch_result.data).map_err(TruantError::InvalidOutput)?;
        let result = RewriteResult {
            blocks_instrumented: patch_result.blocks_instrumented,
            blocks_skipped: patch_result.blocks_skipped,
            segment_va: patch_result.segment_va,
            segment_size: patch_result.segment_size,
            output_path: None,
            heap_san_intercepted: patch_result.heap_san_intercepted,
            preload_lib_path: None,
            sidecar_san_lib_path: None,
            persistent_mode: config.persistent_addr.is_some(),
            hooks_applied: patch_result.hooks_applied,
            hook_preload_lib_path: None,
            hook_plan: None,
            patch_plan: patch_plan(&blocks),
        };
        *capture = patch_result.data;
        return Ok(result);
    }

    // The PE heap sanitiser is a companion DLL that the loader pulls in through an import.
    // Build it and add the import to the image in memory, so that the output file is written
    // once, and only if everything worked. The DLL waits under another name: the one that a
    // previous output imports stays as it is until this output is in place.
    #[cfg(feature = "coverage")]
    let pending_pe_heap_san = if binary_format == BinaryFormat::Pe && config.heap_san {
        let is_32bit = ctx
            .as_any()
            .downcast_ref::<PeBinaryContext>()
            .map(|c| !c.inner().is_64bit)
            .unwrap_or(false);
        let dll = preload::build_preload_dll(&config.output, is_32bit)
            .context("failed to generate heap sanitiser companion DLL")?;
        let name = dll
            .path()
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        patch_result.data = pe::inject_imports(
            std::mem::take(&mut patch_result.data),
            &[(&name, "truant_heap_san_init")],
        )
        .context("failed to inject the heap sanitiser import")?;
        Some(dll)
    } else {
        None
    };

    repeat_appended_data(&mut patch_result.data, appended.as_deref());
    settle_go_self_check(go_self_check, &mut patch_result.data);

    // Nothing is built or written for an image that is not sound.
    validate_image(binary_format, &patch_result.data).map_err(TruantError::InvalidOutput)?;

    // What the companion library of library hooks has to do.
    // PE binaries don't need a companion DLL — hook resolution is embedded
    // directly in the PE init code via LoadLibraryA + GetProcAddress.
    let is_macho = binary_format == BinaryFormat::MachO;
    let hook_companion_spec = if binary_format == BinaryFormat::Pe {
        None
    } else if let Some(ref hooks_path) = config.hooks {
        let hook_config = hooks::parse_hook_config(hooks_path)?;
        hooks::library_path(&hook_config).and_then(|lib_path| {
            let is_pie = if is_macho {
                // All modern macOS executables (and dylibs) are PIE.
                true
            } else {
                // PIE executables and shared objects are both ET_DYN; `is_shared_object`
                // is only true for the latter.
                ctx.as_any()
                    .downcast_ref::<ElfBinaryContext>()
                    .map(|e| hook_preload::elf_is_pie(e.inner().e_type))
                    .unwrap_or(false)
            };
            hook_preload::build_preload_spec(
                &resolved_hooks,
                lib_path,
                patch_result.hook_data_va,
                patch_result.toggle_data_va,
                is_pie,
                is_macho,
                patch_result.hook_identity,
            )
        })
    } else {
        None
    };

    // Every companion library is built before the file is put in place, under another name:
    // a rewrite that fails from here on (no C compiler, a source that does not compile)
    // leaves a previous output and that output's companions as they were. An ELF file names
    // the companion of its hooks as a library it needs, and cannot be loaded without it; a
    // file of another format has its companion preloaded.
    let pending_hook_companion = match (&elf_hook_companion, &hook_companion_spec) {
        (Some(path), Some(spec)) => Some(
            hook_preload::build_named_hook_preload_lib(path, spec)
                .context("failed to generate hook companion library")?,
        ),
        (Some(path), None) => {
            return Err(anyhow::anyhow!(
                "the rewritten file names the hook companion library {}, which has nothing \
                 to connect",
                path.display()
            )
            .into());
        }
        (None, Some(spec)) => Some(
            hook_preload::build_hook_preload_lib(&config.output, spec, is_macho)
                .context("failed to generate hook companion preload library")?,
        ),
        (None, None) => None,
    };

    // The heap sanitiser library (for PE it was built, and imported, above).
    #[cfg(feature = "coverage")]
    let pending_heap_san = match pending_pe_heap_san {
        Some(dll) => Some(dll),
        None if use_preload => Some(
            preload::build_preload_lib(&config.output, is_macho)
                .context("failed to generate heap sanitiser preload library")?,
        ),
        None => None,
    };

    // The sidecar sanitiser library. (What the sanitiser cannot be loaded into was refused
    // before anything was written.)
    #[cfg(feature = "coverage")]
    let pending_sidecar_san = if config.sidecar_san {
        Some(
            sidecar_preload::build_sidecar_preload_lib(&config.output, is_macho)
                .context("failed to generate sidecar sanitiser preload library")?,
        )
    } else {
        None
    };

    // The image is validated (above, before anything was built for it), and only now put
    // in place (atomically), so that a failed rewrite never leaves a corrupt file behind or
    // destroys a previous output. A Mach-O file is signed on the way (required on Apple
    // Silicon, helpful on x86_64). The companions take their names behind it.
    put_in_place(&config.output, binary_format, &patch_result.data)?;
    let hook_preload_lib_path = pending_hook_companion
        .map(companion::PendingCompanion::put_in_place)
        .transpose()?;

    tracing::info!(
        "wrote {} ({} bytes, {} blocks instrumented, {} hooks applied)",
        config.output.display(),
        patch_result.data.len(),
        patch_result.blocks_instrumented,
        patch_result.hooks_applied,
    );

    #[cfg(feature = "coverage")]
    let preload_lib_path = pending_heap_san
        .map(companion::PendingCompanion::put_in_place)
        .transpose()?;
    #[cfg(feature = "coverage")]
    if binary_format == BinaryFormat::Pe && preload_lib_path.is_some() {
        tracing::info!(
            "injected heap sanitiser import into {}",
            config.output.display()
        );
    }
    #[cfg(not(feature = "coverage"))]
    let preload_lib_path: Option<PathBuf> = None;

    #[cfg(feature = "coverage")]
    let sidecar_san_lib_path = pending_sidecar_san
        .map(companion::PendingCompanion::put_in_place)
        .transpose()?;
    #[cfg(not(feature = "coverage"))]
    let sidecar_san_lib_path: Option<PathBuf> = None;

    Ok(RewriteResult {
        blocks_instrumented: patch_result.blocks_instrumented,
        blocks_skipped: patch_result.blocks_skipped,
        segment_va: patch_result.segment_va,
        segment_size: patch_result.segment_size,
        output_path: Some(config.output.clone()),
        heap_san_intercepted: patch_result.heap_san_intercepted,
        preload_lib_path,
        sidecar_san_lib_path,
        persistent_mode: config.persistent_addr.is_some(),
        hooks_applied: patch_result.hooks_applied,
        hook_preload_lib_path,
        hook_plan: None,
        patch_plan: patch_plan(&blocks),
    })
}

/// A path as the bytes the operating system knows it by.
fn path_bytes(path: &Path) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        path.to_string_lossy().into_owned().into_bytes()
    }
}

/// Make the sum of a Go program's self-check again for the rewritten image, where the
/// record of it was understood in the file as it came, and say what was done (see
/// [`go_fips`]).
fn settle_go_self_check(known: go_fips::SelfCheck, image: &mut [u8]) {
    const WHAT: &str = "this Go program checks the code of its cryptographic module against a \
                        sum when it runs in FIPS 140 mode";
    const ENDS: &str = "in that mode (`GODEBUG=fips140=on`) the rewritten program ends at its \
                        start with `fips140: verification mismatch`";
    match known {
        go_fips::SelfCheck::Absent => {}
        go_fips::SelfCheck::Understood { record } => match go_fips::renew(image, record) {
            Ok(true) => tracing::info!("{WHAT}: the sum was made again for the rewritten code"),
            Ok(false) => {}
            Err(why) => tracing::warn!(
                "{WHAT}, and the sum could not be made again for the rewritten code ({why}): {ENDS}"
            ),
        },
        go_fips::SelfCheck::NotUnderstood(why) => tracing::warn!(
            "{WHAT}, and the record of that sum is not understood ({why}): {ENDS} if a patch \
             lies in that code"
        ),
    }
}

/// The code the persistent-mode entry at `addr` overwrites, worked out the same way the
/// format's patcher will.
fn persistent_window(
    format: BinaryFormat,
    ctx: &dyn traits::BinaryContext,
    data: &[u8],
    addr: u64,
) -> Result<plan::PersistentWindow> {
    let aarch64 = ctx.architecture() == CpuArchitecture::AArch64;
    let min = if aarch64 { 4 } else { 5 };
    if aarch64 && !addr.is_multiple_of(4) {
        anyhow::bail!(
            "address 0x{addr:x} is not the start of an instruction (AArch64 instructions are \
             4 bytes long and 4-byte aligned)"
        );
    }
    let len = match format {
        BinaryFormat::Elf => {
            let elf = ctx
                .as_any()
                .downcast_ref::<ElfBinaryContext>()
                .ok_or_else(|| anyhow::anyhow!("expected an ELF context"))?;
            // A PLT stub is an executable address too, but not a function to run in a loop.
            let text = &elf.inner().text;
            if addr < text.va || addr - text.va >= text.size {
                anyhow::bail!(
                    "address 0x{addr:x} is not in the .text section (0x{:x}..0x{:x})",
                    text.va,
                    text.va.saturating_add(text.size)
                );
            }
            disasm::extract_displaced_bytes(data, elf.inner(), addr, min)?.1
        }
        BinaryFormat::Pe => {
            let pe_ctx = ctx
                .as_any()
                .downcast_ref::<PeBinaryContext>()
                .ok_or_else(|| anyhow::anyhow!("expected a PE context"))?;
            // The persistent wrappers for PE files are known not to work properly (the tests
            // that show it are on the branch wip/pe-persistent). The 32-bit one fails every
            // time the program reaches the function, so there is nothing to be had from it.
            if !pe_ctx.inner().is_64bit {
                anyhow::bail!(
                    "persistent mode is not available for 32-bit PE files: the wrapper that \
                     would be generated does not work (the rewritten program fails as soon as \
                     it reaches the function). Rewrite without --persistent-addr"
                );
            }
            tracing::warn!(
                "persistent mode for 64-bit PE files is unreliable: the rewritten program \
                 fails when no fuzzer drives it, and the function does not get its original \
                 arguments in every iteration (see the README, Known limitations)"
            );
            pe_disasm::extract_displaced_bytes_pe(data, pe_ctx.inner(), addr, min)?.1
        }
        BinaryFormat::MachO => {
            let macho = ctx
                .as_any()
                .downcast_ref::<MachOBinaryContext>()
                .ok_or_else(|| anyhow::anyhow!("expected a Mach-O context"))?;
            if aarch64 {
                // One instruction is displaced. Nothing further down checks where it is.
                let text = &macho.inner().text;
                if addr < text.va || addr - text.va >= text.size {
                    anyhow::bail!(
                        "address 0x{addr:x} is not in the __text section (0x{:x}..0x{:x})",
                        text.va,
                        text.va.saturating_add(text.size)
                    );
                }
                min
            } else {
                macho_disasm::extract_displaced_bytes_macho(data, macho.inner(), addr, min)?.1
            }
        }
        BinaryFormat::Fat => unreachable!("fat binaries are handled before this point"),
    };
    // In AArch64 code the entry replaces one word, and no later check looks at it (in x86
    // code the plan does). A word that only traps would trap in the added code instead.
    if aarch64 {
        let word = addr
            .checked_sub(ctx.text_section_va())
            .and_then(|at| at.checked_add(ctx.text_section_offset()))
            .and_then(|at| usize::try_from(at).ok())
            .and_then(|at| data.get(at..)?.first_chunk::<4>())
            .map(|word| u32::from_le_bytes(*word));
        if word.is_some_and(disasm::aarch64_only_traps) {
            anyhow::bail!(
                "the instruction at 0x{addr:x} only traps (`brk`, `hlt` or `udf`). What \
                 handles a trap is told the address at which it happened, and may look that \
                 address up: carried into the added code, the instruction would trap at \
                 another address. Name a function that does not begin with one"
            );
        }
    }
    Ok(plan::PersistentWindow { va: addr, len })
}

/// Parse `data` the way a loader would, to catch header corruption introduced by patching.
fn validate_image(format: BinaryFormat, data: &[u8]) -> std::result::Result<(), String> {
    let error = match format {
        BinaryFormat::Pe => pe::PeContext::parse(data).err(),
        BinaryFormat::Elf => elf::ElfContext::parse(data).err(),
        BinaryFormat::MachO => macho::MachOContext::parse(data).err(),
        BinaryFormat::Fat => None,
    };
    match error {
        Some(e) => Err(format!("{e:#}")),
        None => Ok(()),
    }
}

/// Put the data that was appended to the input file behind the rewritten image as well.
///
/// A program finds such data in one of three ways: from the end of its file (an archive
/// appended to its interpreter, a trailer with sizes), behind the end of the image as the
/// headers give it (the file system of an AppImage behind the section header table, the
/// payload of an installer behind the last section), or at an offset it has stored (the
/// setup data of an installer, a packed script). The rewrite adds its segment or sections
/// at the end of the file, behind that data: the data keeps its offset, which serves the
/// third way and breaks the other two. With a second copy at the very end of the output
/// all three hold. The price is the size of the data, once more.
fn repeat_appended_data(image: &mut Vec<u8>, appended: Option<&[u8]>) {
    let Some(appended) = appended.filter(|bytes| !bytes.is_empty()) else {
        return;
    };
    image.extend_from_slice(appended);
    tracing::info!(
        "the input has {} bytes of appended data behind what its headers describe: kept \
         where they are and repeated at the end of the output, where a program that looks \
         for them from the end of its file or behind its image finds them",
        appended.len()
    );
}

/// Store an image that was validated at `path` (a Mach-O file signed).
fn put_in_place(path: &Path, format: BinaryFormat, data: &[u8]) -> error::Result<()> {
    if format == BinaryFormat::MachO {
        write_signed_output(path, data)?;
    } else {
        write_output(path, data)?;
    }
    Ok(())
}

/// Write an executable to `path` atomically: the bytes go to a temporary file in the same
/// directory, which then replaces `path`. A previous file at `path` stays intact until the
/// new one is complete, and an interrupted write leaves no partial output.
pub(crate) fn write_output(path: &Path, bytes: &[u8]) -> Result<()> {
    write_output_then(path, bytes, |_| Ok(()))
}

/// Put a program at `path` the way a rewrite puts its output there: complete or not at
/// all, as a new file in place of whatever the name stood for, and with the permissions
/// of an output (what the umask leaves for a new file; who may read and write it for a
/// file that is replaced). Nothing is written through the name: another name of the same
/// file, the input of a rewrite among them, keeps what it has.
pub fn place_program(path: &Path, bytes: &[u8]) -> error::Result<()> {
    write_output(path, bytes)?;
    Ok(())
}

/// [`write_output`] for a Mach-O or universal file: the complete temporary file is ad-hoc
/// signed before it replaces `path`. A file that `codesign` refuses therefore never appears
/// at `path`, and a previous output stays as it was.
pub(crate) fn write_signed_output(path: &Path, bytes: &[u8]) -> Result<()> {
    // `codesign` names a signature after the file it signs, which here is a temporary file:
    // give it the name the file is going to have.
    let identifier = path
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("truant-output"))
        .to_os_string();
    write_output_then(path, bytes, |file| {
        codesign(Path::new("codesign"), file, &identifier)
    })
}

/// [`write_output`], with one more step: `finish` gets the complete temporary file (content
/// and permissions in place) before it replaces `path`, and its error stops the write.
fn write_output_then(
    path: &Path,
    bytes: &[u8],
    finish: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    use std::io::Write;

    // Special files (/dev/null, NUL) cannot be replaced by renaming over them.
    if std::fs::metadata(path).is_ok_and(|m| !m.is_file()) {
        return std::fs::write(path, bytes)
            .with_context(|| format!("failed to write {}", path.display()));
    }

    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    // The permissions of the output. A new file gets what the umask of the user leaves of
    // read, write and execute for everybody, as the output of a linker does. A file that
    // is replaced keeps who may read and write it, and whoever may read it may run it. Its
    // set-user-ID and set-group-ID bits are not carried over: the new contents are not
    // what they were given to (the kernel takes them from a file that is written to for
    // the same reason).
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::metadata(path) {
            Ok(replaced) => {
                let mode = replaced.permissions().mode() & 0o777;
                mode | (mode & 0o444) >> 2
            }
            // What the umask leaves is what the system gives a file that is created with
            // every permission asked for: an empty file is made to see it. (The output
            // itself stays private until it is complete.)
            Err(_) => {
                tempfile::Builder::new()
                    .prefix(".truant-")
                    .permissions(std::fs::Permissions::from_mode(0o777))
                    .tempfile_in(dir)
                    .and_then(|probe| probe.as_file().metadata())
                    .with_context(|| {
                        format!("failed to create a temporary file in {}", dir.display())
                    })?
                    .permissions()
                    .mode()
                    & 0o777
            }
        }
    };

    let mut tmp = tempfile::Builder::new()
        .prefix(".truant-")
        .tempfile_in(dir)
        .with_context(|| format!("failed to create a temporary file in {}", dir.display()))?;
    tmp.write_all(bytes)
        .and_then(|()| tmp.flush())
        .with_context(|| format!("failed to write {}", path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(tmp.path(), std::fs::Permissions::from_mode(mode))
            .with_context(|| format!("failed to make {} executable", path.display()))?;
    }

    finish(tmp.path())?;

    tmp.persist(path)
        .map_err(|e| e.error)
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

/// Ad-hoc sign the Mach-O file `file` with `program` (`codesign`). Apple Silicon does not run
/// unsigned code, and a rewrite invalidates the signature the input had.
///
/// `identifier` is the name recorded in the signature.
///
/// A missing `codesign` is not an error: the file is being rewritten on another system and
/// has to be signed on a Mac before it is used there. A `codesign` that runs and fails is
/// one: the file would not start, and the failure usually means its structure is wrong.
fn codesign(program: &Path, file: &Path, identifier: &std::ffi::OsStr) -> Result<()> {
    let run = std::process::Command::new(program)
        .args(["-f", "-s", "-", "-i"])
        .arg(identifier)
        .arg(file)
        .output();
    match run {
        Ok(output) if output.status.success() => {
            tracing::info!("ad-hoc codesigned {}", identifier.to_string_lossy());
            Ok(())
        }
        Ok(output) => anyhow::bail!(
            "codesign could not sign the rewritten file ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim(),
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!("codesign not found — skipping (cross-platform rewrite)");
            Ok(())
        }
        Err(e) => Err(e).with_context(|| format!("failed to run {}", program.display())),
    }
}

#[cfg(test)]
mod tests {
    /// A release build stops at an arithmetic overflow, as a debug build does, and as the
    /// builds do that the tests and the fuzz targets run.
    #[test]
    fn a_release_build_keeps_the_overflow_checks() {
        let manifest = include_str!("../Cargo.toml");
        let release = manifest
            .split("\n[")
            .find_map(|table| table.strip_prefix("profile.release]"))
            .expect("the manifest has a release profile");
        let settings: Vec<String> = release
            .lines()
            .map(|line| line.split('#').next().unwrap_or("").replace(' ', ""))
            .collect();
        assert!(
            settings.iter().any(|line| line == "overflow-checks=true"),
            "{settings:?}"
        );
    }

    /// The plan that a result carries is in address order, whatever order the blocks were
    /// found in: `--bisect` halves it by position.
    #[test]
    fn the_plan_of_a_result_is_in_address_order() {
        let block = |va: u64, len: usize| disasm::BasicBlock {
            va,
            file_offset: va - 0x40_0000,
            displaced_len: len,
            displaced_bytes: vec![0x90; len],
            block_id: 0,
        };
        let plan = patch_plan(&[
            block(0x40_1020, 6),
            block(0x40_1000, 5),
            block(0x40_1010, 9),
        ]);
        let patch = |va: u64, len: usize| PlannedPatch {
            va,
            file_offset: va - 0x40_0000,
            len,
        };
        assert_eq!(
            plan,
            [
                patch(0x40_1000, 5),
                patch(0x40_1010, 9),
                patch(0x40_1020, 6)
            ]
        );
    }

    /// The address filter of coverage patches: ranges as they are written, and which
    /// blocks they let through.
    #[test]
    fn the_filter_of_patches_goes_by_where_a_patch_begins() {
        let range = PatchFilter::parse_range;
        assert_eq!(range("0x1000-0x2000"), Ok((0x1000, 0x2000)));
        assert_eq!(range("0x1000+0x20"), Ok((0x1000, 0x1020)));
        assert_eq!(range("0X1000+32"), Ok((0x1000, 0x1020)));
        assert_eq!(range("4096"), Ok((4096, 4097)));
        assert_eq!(range("0xfffffffffffffffe"), Ok((u64::MAX - 1, u64::MAX)));
        for bad in [
            "",
            "x",
            "0x",
            "0x10-",
            "-0x10",
            "0x20-0x10",
            "0x10-0x10",
            "0x10+0",
            "1+2+3",
        ] {
            assert!(range(bad).is_err(), "{bad}");
        }
        assert!(range("0xffffffffffffffff+2").is_err());

        let everything = PatchFilter::default();
        assert!(everything.is_empty());
        assert!(everything.allows(0) && everything.allows(u64::MAX));
        let filter = PatchFilter {
            only: vec![(0x1000, 0x2000), (0x3000, 0x3001)],
            exclude: vec![(0x1800, 0x1900)],
        };
        assert!(!filter.is_empty());
        for (va, allowed) in [
            (0xfff, false),
            (0x1000, true),
            (0x17ff, true),
            (0x1800, false),
            (0x18ff, false),
            (0x1900, true),
            (0x1fff, true),
            (0x2000, false),
            (0x3000, true),
            (0x3001, false),
        ] {
            assert_eq!(filter.allows(va), allowed, "{va:#x}");
        }
        // Without `only`, everything that is not excluded.
        let filter = PatchFilter {
            only: Vec::new(),
            exclude: vec![(0x1800, 0x1900)],
        };
        assert!(filter.allows(0) && !filter.allows(0x1800) && filter.allows(0x1900));
    }

    use super::*;

    /// `cmd.status()` for a program that was only just written. While another test thread
    /// is between `fork` and `exec` it holds a copy of the descriptor the program was written
    /// through, and starting the program in that instant fails with ETXTBSY.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn status_retrying(cmd: &mut std::process::Command) -> std::process::ExitStatus {
        for _ in 0..200 {
            match cmd.status() {
                // ETXTBSY = 26 on Linux
                Err(e) if e.raw_os_error() == Some(26) => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => panic!("failed to run {:?}: {e}", cmd.get_program()),
                Ok(status) => return status,
            }
        }
        panic!("{:?} stayed busy", cmd.get_program());
    }

    /// Mark a file executable (the rewrite does this itself for the output it writes). Used by
    /// the tests that assemble an output file by hand, which are x86-64 Linux only.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn set_executable(path: &Path) -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(path)?.permissions();
        perms.set_mode(perms.mode() | 0o111);
        std::fs::set_permissions(path, perms)?;
        Ok(())
    }

    fn dir_listing(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn write_output_replaces_atomically_and_leaves_no_temporary_file() {
        let td = tempfile::tempdir().unwrap();
        let out = td.path().join("out");
        std::fs::write(&out, b"old").unwrap();
        write_output(&out, b"new contents").unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"new contents");
        assert_eq!(dir_listing(td.path()), vec!["out".to_string()]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&out).unwrap().permissions().mode();
            assert_eq!(
                mode & 0o111,
                0o111,
                "output must be executable, mode {mode:o}"
            );
        }
    }

    /// A stand-in for `codesign`: an executable shell script in `dir`.
    #[cfg(unix)]
    fn fake_codesign(dir: &Path, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let script = dir.join("codesign");
        std::fs::write(&script, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        script
    }

    /// Run `codesign(program, ...)` as the finishing step of a write, retrying while the
    /// freshly written script is still "text file busy" (another test thread forked while
    /// it was open for writing).
    #[cfg(unix)]
    fn write_signed_with(program: &Path, out: &Path, bytes: &[u8]) -> Result<()> {
        for _ in 0..50 {
            let result = write_output_then(out, bytes, |file| {
                codesign(program, file, std::ffi::OsStr::new("the-output"))
            });
            match &result {
                Err(e) if format!("{e:#}").contains("ext file busy") => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                _ => return result,
            }
        }
        panic!("the fake codesign stayed busy");
    }

    /// The signature goes into the temporary file, before it replaces the output: what
    /// arrives at the destination is the signed file.
    #[cfg(unix)]
    #[test]
    fn a_mach_o_output_is_signed_before_it_is_put_in_place() {
        let td = tempfile::tempdir().unwrap();
        let tools = tempfile::tempdir().unwrap();
        let out = td.path().join("out");
        std::fs::write(&out, b"previous").unwrap();
        // Records its arguments and whether the destination still had its old content, then
        // "signs" by appending to the file it was given (the last argument).
        let log = tools.path().join("log");
        let script = fake_codesign(
            tools.path(),
            &format!(
                "echo \"$@\" > '{log}'\ncat '{out}' >> '{log}'\nfor last; do :; done\n\
                 printf SIGNED >> \"$last\"",
                log = log.display(),
                out = out.display()
            ),
        );
        write_signed_with(&script, &out, b"image").unwrap();

        assert_eq!(std::fs::read(&out).unwrap(), b"imageSIGNED");
        assert_eq!(dir_listing(td.path()), vec!["out".to_string()]);
        let log = std::fs::read_to_string(&log).unwrap();
        let (args, seen) = log.split_once('\n').unwrap();
        assert!(args.starts_with("-f -s - -i the-output "), "{args}");
        let signed_file = args.rsplit(' ').next().unwrap();
        assert_ne!(Path::new(signed_file), out, "signed in place: {args}");
        assert!(
            Path::new(signed_file).starts_with(td.path()),
            "the temporary file is next to the output: {args}"
        );
        assert_eq!(
            seen, "previous",
            "the old output was replaced before signing"
        );
    }

    /// A file that cannot be signed would not start on Apple Silicon. It never reaches the
    /// destination, the previous output stays, and the error says why. (A failed
    /// signature used to be a warning, with the unsigned file left in place.)
    #[cfg(unix)]
    #[test]
    fn a_file_that_cannot_be_signed_is_an_error_and_never_replaces_the_output() {
        let td = tempfile::tempdir().unwrap();
        let tools = tempfile::tempdir().unwrap();
        let out = td.path().join("out");
        std::fs::write(&out, b"previous").unwrap();
        let script = fake_codesign(
            tools.path(),
            "echo 'main executable failed strict validation' >&2\nexit 1",
        );
        let err = write_signed_with(&script, &out, b"image").unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("codesign") && message.contains("failed strict validation"),
            "{message}"
        );
        assert_eq!(std::fs::read(&out).unwrap(), b"previous");
        assert_eq!(dir_listing(td.path()), vec!["out".to_string()]);
    }

    /// No `codesign` at all (a rewrite on another system) is not an error: the file is
    /// written, unsigned.
    #[test]
    fn a_missing_codesign_leaves_the_file_unsigned() {
        let td = tempfile::tempdir().unwrap();
        let out = td.path().join("out");
        let nowhere = td.path().join("no-such-dir").join("codesign");
        write_output_then(&out, b"image", |file| {
            codesign(&nowhere, file, std::ffi::OsStr::new("the-output"))
        })
        .unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"image");
        assert_eq!(dir_listing(td.path()), vec!["out".to_string()]);
    }

    #[cfg(unix)]
    #[test]
    fn write_output_can_target_a_special_file() {
        write_output(Path::new("/dev/null"), b"discarded").unwrap();
    }

    /// The check every image passes before anything is built or written for it.
    #[test]
    fn an_image_that_no_loader_would_take_is_not_valid() {
        let message = validate_image(BinaryFormat::Elf, b"not an elf at all").unwrap_err();
        assert!(!message.is_empty());
        let elf = std::fs::read("tests/fixtures/elf_entries_behind_dynamic_end.so").unwrap();
        validate_image(BinaryFormat::Elf, &elf).unwrap();
        assert!(validate_image(BinaryFormat::Elf, &elf[..elf.len() / 2]).is_err());
        assert!(validate_image(BinaryFormat::Pe, &elf).is_err());
        assert!(validate_image(BinaryFormat::MachO, &elf).is_err());
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn test_rewrite_dry_run() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let config = RewriteConfig {
            input: PathBuf::from("/usr/bin/true"),
            output: td.path().join("truant_test_dry"),
            forkserver: true,
            dry_run: true,
            heap_san: false,
            sidecar_san: false,
            persistent_addr: None,
            persistent_count: 1000,
            defer: false,
            #[cfg(feature = "coverage")]
            validate: false,
            instrument_modules: None,
            patch_filter: Default::default(),
            hooks: None,
            no_coverage: false,
        };

        let result = rewrite(&config).expect("dry run failed");
        assert!(result.blocks_instrumented > 0);
        assert!(result.output_path.is_none());
    }

    /// Compile a non-PIE test binary with a unique name into `dir`, returning the path.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn compile_test_binary(dir: &std::path::Path, suffix: &str) -> PathBuf {
        let src = dir.join(format!("{}.c", suffix));
        let input = dir.join(suffix);
        std::fs::write(&src, "int main() { return 0; }\n").expect("failed to write test source");
        let cc = std::process::Command::new("gcc")
            .args([
                "-o",
                input.to_str().expect("input path is not valid UTF-8"),
                "-no-pie",
                src.to_str().expect("source path is not valid UTF-8"),
            ])
            .status()
            .expect("gcc not available");
        assert!(cc.success(), "failed to compile test binary");
        let _ = std::fs::remove_file(&src);
        input
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn test_rewrite_nopatch_entry_only() {
        // Test: redirect entry to init code with NO block patching.
        // This isolates whether init code + segment loading works.
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_test_binary(td.path(), "entry_only");
        let output = td.path().join("entry_only_out");

        let data = std::fs::read(&input).expect("failed to read test binary");
        let ctx = elf::ElfContext::parse(&data).expect("failed to parse ELF");

        // Create a minimal init code that just jumps to original entry
        let segment_va = ((ctx.highest_va_end + 0xFFF) & !0xFFF) + 0x1000;
        let _data_va = segment_va;
        let init_va = segment_va + trampoline::DATA_SIZE;

        // Minimal init: lea rax, [rip + delta]; jmp rax
        let mut init_code = Vec::new();
        // lea rax, [rip + delta] ; 7 bytes: 48 8D 05 <disp32>
        init_code.extend_from_slice(&[0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]);
        let rip_after = init_va + 7;
        let delta = (ctx.entry_point as i64 - rip_after as i64) as i32;
        init_code[3..7].copy_from_slice(&delta.to_le_bytes());
        // jmp rax
        init_code.extend_from_slice(&[0xFF, 0xE0]);

        let segment_size = trampoline::DATA_SIZE as usize + init_code.len();
        let mut segment_data = vec![0u8; segment_size];
        let init_offset = trampoline::DATA_SIZE as usize;
        segment_data[init_offset..init_offset + init_code.len()].copy_from_slice(&init_code);

        let mut out_data = data;
        // Pad to page boundary (ELF requires p_offset % p_align == p_vaddr % p_align)
        let page_aligned = (out_data.len() + 0xFFF) & !0xFFF;
        out_data.resize(page_aligned, 0);
        let file_end = out_data.len() as u64;

        // Convert PT_NOTE to PT_LOAD
        let note = ctx.note_segment.as_ref().expect("no PT_NOTE");
        elf_impl::patcher::patch_phdr_note_to_load_test(
            &mut out_data,
            note.phdr_offset,
            segment_va,
            file_end,
            segment_size as u64,
        )
        .expect("failed to patch PT_NOTE to PT_LOAD");

        // Patch e_entry
        out_data[24..32].copy_from_slice(&init_va.to_le_bytes());

        // Append segment
        out_data.extend_from_slice(&segment_data);

        std::fs::write(&output, &out_data).expect("failed to write output binary");
        set_executable(&output).expect("failed to set executable permission");

        let status = status_retrying(&mut std::process::Command::new(&output));
        assert!(
            status.success(),
            "entry-only rewrite should exit 0, got {:?}",
            status
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn test_rewrite_init_code_only() {
        // Test: full init code with no block patching.
        // Isolates whether the init code (environ parsing) works.
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_test_binary(td.path(), "init_only");
        let output = td.path().join("initonly");

        let data = std::fs::read(&input).expect("failed to read test binary");
        let ctx = elf::ElfContext::parse(&data).expect("failed to parse ELF");

        let segment_va = ((ctx.highest_va_end + 0xFFF) & !0xFFF) + 0x1000;
        let data_va = segment_va;
        let init_va = segment_va + trampoline::DATA_SIZE;

        let init = trampoline::generate_init_code(init_va, data_va, ctx.entry_point, false, None)
            .expect("failed to generate init code");

        let total_size = trampoline::DATA_SIZE as usize + init.code.len();
        let mut segment_data = vec![0u8; total_size];
        let init_offset = trampoline::DATA_SIZE as usize;
        segment_data[init_offset..init_offset + init.code.len()].copy_from_slice(&init.code);

        let mut out_data = data;
        let page_aligned = (out_data.len() + 0xFFF) & !0xFFF;
        out_data.resize(page_aligned, 0);
        let file_end = out_data.len() as u64;

        let note = ctx.note_segment.as_ref().expect("no PT_NOTE");
        elf_impl::patcher::patch_phdr_note_to_load_test(
            &mut out_data,
            note.phdr_offset,
            segment_va,
            file_end,
            total_size as u64,
        )
        .expect("failed to patch PT_NOTE to PT_LOAD");

        // Patch e_entry to our init code
        out_data[24..32].copy_from_slice(&init_va.to_le_bytes());

        out_data.extend_from_slice(&segment_data);

        std::fs::write(&output, &out_data).expect("failed to write output binary");
        set_executable(&output).expect("failed to set executable permission");

        // Also test a minimal save/restore version (no syscalls)
        let output_stub = td.path().join("stub");
        {
            let mut stub = Vec::new();
            // Mirror the full init prologue/epilogue structure (no-op body)
            stub.push(0x52); // push rdx (preserve rtld_fini)
            stub.push(0x55); // push rbp
            stub.push(0x53); // push rbx
            stub.extend_from_slice(&[0x41, 0x54]); // push r12
            stub.extend_from_slice(&[0x41, 0x55]); // push r13
            stub.extend_from_slice(&[0x41, 0x56]); // push r14
            stub.extend_from_slice(&[0x41, 0x57]); // push r15
            stub.extend_from_slice(&[0x48, 0x81, 0xEC, 0x20, 0x10, 0x00, 0x00]); // sub rsp, 4128
            stub.extend_from_slice(&[0x48, 0x81, 0xC4, 0x20, 0x10, 0x00, 0x00]); // add rsp, 4128
            stub.extend_from_slice(&[0x41, 0x5F]); // pop r15
            stub.extend_from_slice(&[0x41, 0x5E]); // pop r14
            stub.extend_from_slice(&[0x41, 0x5D]); // pop r13
            stub.extend_from_slice(&[0x41, 0x5C]); // pop r12
            stub.push(0x5B); // pop rbx
            stub.push(0x5D); // pop rbp
            stub.push(0x5A); // pop rdx
            // lea rax, [rip + delta_to_entry]; jmp rax
            let stub_init_va = init_va;
            let lea_pos = stub.len();
            stub.extend_from_slice(&[0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]);
            let rip_after = stub_init_va + stub.len() as u64;
            let delta = (ctx.entry_point as i64 - rip_after as i64) as i32;
            stub[lea_pos + 3..lea_pos + 7].copy_from_slice(&delta.to_le_bytes());
            stub.extend_from_slice(&[0xFF, 0xE0]); // jmp rax

            let total = trampoline::DATA_SIZE as usize + stub.len();
            let mut seg = vec![0u8; total];
            let off = trampoline::DATA_SIZE as usize;
            seg[off..off + stub.len()].copy_from_slice(&stub);

            let data2 = std::fs::read(&input).expect("failed to read test binary");
            let ctx2 = elf::ElfContext::parse(&data2).expect("failed to parse ELF");
            let mut out2 = data2;
            let p2 = (out2.len() + 0xFFF) & !0xFFF;
            out2.resize(p2, 0);
            let fe2 = out2.len() as u64;
            let note2 = ctx2.note_segment.as_ref().expect("no PT_NOTE segment");
            elf_impl::patcher::patch_phdr_note_to_load_test(
                &mut out2,
                note2.phdr_offset,
                segment_va,
                fe2,
                total as u64,
            )
            .expect("failed to patch PT_NOTE to PT_LOAD");
            out2[24..32].copy_from_slice(&init_va.to_le_bytes());
            out2.extend_from_slice(&seg);
            std::fs::write(&output_stub, &out2).expect("failed to write stub binary");
            set_executable(&output_stub).expect("failed to set executable permission");

            let st = std::process::Command::new(&output_stub)
                .status()
                .expect("failed to run stub binary");
            assert!(
                st.success(),
                "stub (push/pop only) should exit 0, got {:?}",
                st
            );
        }

        // Test with the real generate_init_code (open/read/close/scan environ)
        let status = status_retrying(&mut std::process::Command::new(&output));
        assert!(
            status.success(),
            "init-only rewrite should exit 0, got {:?}",
            status
        );
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn test_rewrite_actual() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_test_binary(td.path(), "actual");
        let output = td.path().join("actual_out");

        let config = RewriteConfig {
            input: input.clone(),
            output: output.clone(),
            forkserver: false,
            dry_run: false,
            heap_san: false,
            sidecar_san: false,
            persistent_addr: None,
            persistent_count: 1000,
            defer: false,
            #[cfg(feature = "coverage")]
            validate: false,
            instrument_modules: None,
            patch_filter: Default::default(),
            hooks: None,
            no_coverage: false,
        };

        let result = rewrite(&config).expect("rewrite failed");
        assert!(result.blocks_instrumented > 0);
        assert_eq!(result.output_path, Some(output.clone()));

        let meta = std::fs::metadata(&output).expect("output file missing");
        assert!(meta.len() > 0);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert!(
                meta.permissions().mode() & 0o111 != 0,
                "output should be executable"
            );
        }

        let status = status_retrying(&mut std::process::Command::new(&output));
        assert!(
            status.success(),
            "rewritten binary should exit 0, got {:?}",
            status
        );
    }

    // ===================================================================
    // Shared object (.so) rewrite integration tests
    // ===================================================================

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn test_rewrite_shared_object() {
        // Compile a simple .so with a single exported function.
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let src = td.path().join("so_test_lib.c");
        let so_input = td.path().join("so_test_lib.so");
        let so_output = td.path().join("so_test_lib_instr.so");

        std::fs::write(
            &src,
            r#"
            int add_numbers(int a, int b) {
                int sum = 0;
                for (int i = 0; i < b; i++) { sum += a; }
                return sum;
            }
        "#,
        )
        .expect("failed to write .so source");

        let cc = std::process::Command::new("gcc")
            .args([
                "-shared",
                "-fPIC",
                "-O0",
                "-o",
                so_input.to_str().expect("so_input path is not valid UTF-8"),
                src.to_str().expect("source path is not valid UTF-8"),
            ])
            .status()
            .expect("gcc not available");
        assert!(cc.success(), "failed to compile test .so");

        // Rewrite the .so
        let config = RewriteConfig {
            input: so_input.clone(),
            output: so_output.clone(),
            forkserver: false,
            dry_run: false,
            heap_san: false,
            sidecar_san: false,
            persistent_addr: None,
            persistent_count: 1000,
            defer: false,
            #[cfg(feature = "coverage")]
            validate: false,
            instrument_modules: None,
            patch_filter: Default::default(),
            hooks: None,
            no_coverage: false,
        };

        let result = rewrite(&config).expect("rewrite .so failed");
        assert!(
            result.blocks_instrumented > 0,
            "should instrument some blocks in .so"
        );

        // Verify the output .so has DT_INIT (synthesised from DT_NULL if needed)
        let data = std::fs::read(&so_output).expect("failed to read rewritten .so");
        let elf = goblin::elf::Elf::parse(&data).expect("failed to parse rewritten ELF");
        let has_dt_init = elf
            .dynamic
            .as_ref()
            .map(|d| {
                d.dyns
                    .iter()
                    .any(|e| e.d_tag == goblin::elf::dynamic::DT_INIT)
            })
            .unwrap_or(false);
        assert!(
            has_dt_init,
            "rewritten .so should have DT_INIT (original or synthesised)"
        );

        // Compile a harness that dlopen's the .so using an absolute path
        let harness_src = td.path().join("so_test_harness.c");
        let harness_bin = td.path().join("so_test_harness");
        let so_output_abs = so_output
            .canonicalize()
            .expect("failed to canonicalize .so output path");
        std::fs::write(
            &harness_src,
            format!(
                r#"
            #include <dlfcn.h>
            #include <stdio.h>
            #include <stdlib.h>

            int main(void) {{
                void *lib = dlopen("{}", RTLD_NOW);
                if (!lib) {{ fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }}

                typedef int (*fn_t)(int, int);
                fn_t add = (fn_t)dlsym(lib, "add_numbers");
                if (!add) {{ fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }}

                int result = add(3, 4);
                if (result != 12) {{
                    fprintf(stderr, "add(3,4) = %d, expected 12\n", result);
                    return 1;
                }}
                dlclose(lib);
                return 0;
            }}
        "#,
                so_output_abs.display()
            ),
        )
        .expect("failed to write harness source");

        let cc = std::process::Command::new("gcc")
            .args([
                "-o",
                harness_bin
                    .to_str()
                    .expect("harness_bin path is not valid UTF-8"),
                harness_src
                    .to_str()
                    .expect("harness_src path is not valid UTF-8"),
                "-ldl",
            ])
            .status()
            .expect("gcc not available");
        assert!(cc.success(), "failed to compile harness");

        // Run the harness — the instrumented .so should load and work correctly
        let status = std::process::Command::new(&harness_bin)
            .status()
            .expect("failed to run harness");
        assert!(
            status.success(),
            "harness with instrumented .so should exit 0, got {:?}",
            status
        );
    }

    // ===================================================================
    // Heap sanitiser integration tests
    // ===================================================================

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", feature = "coverage")
        )
    ))]
    const HEAP_SAN_TARGET_SRC: &str = r#"
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) return 0;
    char *buf = malloc(16);
    if (!buf) return 1;
    if (argv[1][0] == 'o') {
        buf[16] = 'X';           /* heap overflow */
    } else if (argv[1][0] == 'u') {
        free(buf);
        buf[0] = 'X';           /* use-after-free */
    } else if (argv[1][0] == 'd') {
        free(buf);
        free(buf);              /* double-free */
    }
    free(buf);
    return 0;
}
"#;

    /// Without the `coverage` feature the companion libraries cannot be generated. The options
    /// that need them used to be dropped without a word.
    #[cfg(all(not(feature = "coverage"), target_os = "linux"))]
    #[test]
    fn sanitisers_that_need_the_coverage_feature_are_refused_without_it() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let output = td.path().join("out");
        for (heap_san, sidecar_san) in [(true, false), (false, true)] {
            let config = RewriteConfig {
                input: PathBuf::from("/usr/bin/true"), // a dynamic ELF
                output: output.clone(),
                forkserver: false,
                dry_run: false,
                heap_san,
                sidecar_san,
                persistent_addr: None,
                persistent_count: 1000,
                defer: false,
                instrument_modules: None,
                patch_filter: Default::default(),
                hooks: None,
                no_coverage: false,
            };
            let err = rewrite(&config).expect_err("must be refused");
            assert!(
                matches!(err, TruantError::InvalidConfig(_))
                    && err.to_string().contains("coverage"),
                "heap_san={heap_san} sidecar_san={sidecar_san}: {err}"
            );
            assert!(!output.exists());
        }
    }

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", feature = "coverage")
        )
    ))]
    fn compile_heap_san_target(dir: &std::path::Path, suffix: &str, static_link: bool) -> PathBuf {
        let src = dir.join(format!("{}.c", suffix));
        let bin = dir.join(suffix);
        std::fs::write(&src, HEAP_SAN_TARGET_SRC).expect("failed to write heap san source");
        let mut args = vec![
            "-o",
            bin.to_str().expect("bin path is not valid UTF-8"),
            "-no-pie",
        ];
        if static_link {
            args.push("-static");
        }
        args.push(src.to_str().expect("source path is not valid UTF-8"));
        let status = std::process::Command::new("gcc")
            .args(&args)
            .status()
            .expect("gcc not available");
        assert!(status.success(), "failed to compile heap san test target");
        let _ = std::fs::remove_file(&src);
        bin
    }

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", feature = "coverage")
        )
    ))]
    fn rewrite_with_heap_san(input: &Path, output: &Path) -> RewriteResult {
        let config = RewriteConfig {
            input: input.to_path_buf(),
            output: output.to_path_buf(),
            forkserver: false,
            dry_run: false,
            heap_san: true,
            sidecar_san: false,
            persistent_addr: None,
            persistent_count: 1000,
            defer: false,
            #[cfg(feature = "coverage")]
            validate: false,
            instrument_modules: None,
            patch_filter: Default::default(),
            hooks: None,
            no_coverage: false,
        };
        rewrite(&config).expect("rewrite with heap san failed")
    }

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", feature = "coverage")
        )
    ))]
    /// Helper: run a heap-san test binary, using LD_PRELOAD if a preload lib was generated.
    fn run_heap_san_binary(
        output: &Path,
        result: &RewriteResult,
        args: &[&str],
    ) -> std::process::ExitStatus {
        let mut cmd = std::process::Command::new(output);
        cmd.args(args);
        if let Some(ref so_path) = result.preload_lib_path {
            cmd.env("LD_PRELOAD", so_path);
        }
        status_retrying(&mut cmd)
    }

    // --- Static binary tests: inline GOT/function-entry patching ---

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn test_heap_san_clean_program() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_heap_san_target(td.path(), "clean", true);
        let output = td.path().join("heap_san_out_clean");

        let result = rewrite_with_heap_san(&input, &output);
        assert!(
            result.heap_san_intercepted >= 2,
            "should intercept at least malloc+free"
        );
        assert!(
            result.preload_lib_path.is_none(),
            "static binary should use inline patching"
        );

        let status = run_heap_san_binary(&output, &result, &["c"]);
        assert!(
            status.success(),
            "clean program should exit 0, got {:?}",
            status
        );

        let status = run_heap_san_binary(&output, &result, &[]);
        assert!(status.success(), "no-args should exit 0, got {:?}", status);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn test_heap_san_overflow() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_heap_san_target(td.path(), "overflow", true);
        let output = td.path().join("heap_san_out_overflow");

        let result = rewrite_with_heap_san(&input, &output);
        assert!(result.heap_san_intercepted >= 2);

        let status = run_heap_san_binary(&output, &result, &["o"]);

        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(
                status.signal(),
                Some(11),
                "heap overflow should trigger SIGSEGV (11), got {:?}",
                status
            );
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn test_heap_san_use_after_free() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_heap_san_target(td.path(), "uaf", true);
        let output = td.path().join("heap_san_out_uaf");

        let result = rewrite_with_heap_san(&input, &output);
        assert!(result.heap_san_intercepted >= 2);

        let status = run_heap_san_binary(&output, &result, &["u"]);

        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(
                status.signal(),
                Some(11),
                "use-after-free should trigger SIGSEGV (11), got {:?}",
                status
            );
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn test_heap_san_double_free() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_heap_san_target(td.path(), "dblf", true);
        let output = td.path().join("heap_san_out_dblf");

        let result = rewrite_with_heap_san(&input, &output);
        assert!(result.heap_san_intercepted >= 2);

        let status = run_heap_san_binary(&output, &result, &["d"]);

        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(
                status.signal(),
                Some(11),
                "double-free should trigger SIGSEGV (11), got {:?}",
                status
            );
        }
    }

    // --- Dynamic binary tests: LD_PRELOAD preload library ---

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    #[cfg(feature = "coverage")]
    fn test_heap_san_dynamic_clean() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_heap_san_target(td.path(), "dyn_clean", false);
        let output = td.path().join("heap_san_out_dyn_clean");

        let result = rewrite_with_heap_san(&input, &output);
        assert!(
            result.preload_lib_path.is_some(),
            "dynamic binary should generate preload .so"
        );
        assert_eq!(
            result.heap_san_intercepted, 0,
            "dynamic binary should not do inline patching"
        );

        let status = run_heap_san_binary(&output, &result, &["c"]);
        assert!(
            status.success(),
            "clean program should exit 0, got {:?}",
            status
        );
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    #[cfg(feature = "coverage")]
    fn test_heap_san_dynamic_overflow() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_heap_san_target(td.path(), "dyn_overflow", false);
        let output = td.path().join("heap_san_out_dyn_overflow");

        let result = rewrite_with_heap_san(&input, &output);
        assert!(result.preload_lib_path.is_some());

        let status = run_heap_san_binary(&output, &result, &["o"]);

        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(
                status.signal(),
                Some(11),
                "heap overflow should trigger SIGSEGV (11), got {:?}",
                status
            );
        }
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    #[cfg(feature = "coverage")]
    fn test_heap_san_dynamic_use_after_free() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let input = compile_heap_san_target(td.path(), "dyn_uaf", false);
        let output = td.path().join("heap_san_out_dyn_uaf");

        let result = rewrite_with_heap_san(&input, &output);
        assert!(result.preload_lib_path.is_some());

        let status = run_heap_san_binary(&output, &result, &["u"]);

        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(
                status.signal(),
                Some(11),
                "use-after-free should trigger SIGSEGV (11), got {:?}",
                status
            );
        }
    }

    // ===================================================================
    // Persistent mode integration tests
    // ===================================================================

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    const PERSISTENT_TARGET_SRC: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int parse_input(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char buf[64];
    size_t n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    if (n >= 4 && memcmp(buf, "CRASH", 4) == 0) {
        abort();
    }
    return (int)n;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    int ret = parse_input(argv[1]);
    return ret >= 0 ? 0 : 1;
}
"#;

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn test_rewrite_persistent_produces_valid_binary() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let src = td.path().join("persistent_test.c");
        let input_bin = td.path().join("persistent_test_input");
        let output_bin = td.path().join("persistent_test_output");

        std::fs::write(&src, PERSISTENT_TARGET_SRC)
            .expect("failed to write persistent target source");
        let cc = std::process::Command::new("gcc")
            .args([
                "-o",
                input_bin
                    .to_str()
                    .expect("input_bin path is not valid UTF-8"),
                "-no-pie",
                "-static",
                src.to_str().expect("source path is not valid UTF-8"),
            ])
            .status()
            .expect("gcc not available");
        assert!(cc.success(), "failed to compile persistent test target");
        let _ = std::fs::remove_file(&src);

        // Find parse_input address via nm
        let nm_output = std::process::Command::new("nm")
            .arg(&input_bin)
            .output()
            .expect("nm failed");
        let nm_stdout = String::from_utf8_lossy(&nm_output.stdout);
        let parse_input_addr = nm_stdout
            .lines()
            .find(|line| line.contains(" T parse_input"))
            .and_then(|line| {
                let addr_str = line.split_whitespace().next()?;
                u64::from_str_radix(addr_str, 16).ok()
            });

        let persistent_addr =
            parse_input_addr.expect("could not find parse_input symbol in nm output");

        let config = RewriteConfig {
            input: input_bin.clone(),
            output: output_bin.clone(),
            forkserver: true,
            dry_run: false,
            heap_san: false,
            sidecar_san: false,
            persistent_addr: Some(persistent_addr),
            persistent_count: 100,
            defer: false,
            #[cfg(feature = "coverage")]
            validate: false,
            instrument_modules: None,
            patch_filter: Default::default(),
            hooks: None,
            no_coverage: false,
        };

        let result = rewrite(&config).expect("rewrite with persistent mode failed");
        assert!(result.persistent_mode);
        assert!(result.blocks_instrumented > 0);
        assert!(result.segment_size > 0);

        // Verify output binary exists, is larger than input, and is executable
        let input_meta =
            std::fs::metadata(&input_bin).expect("failed to get input binary metadata");
        let output_meta =
            std::fs::metadata(&output_bin).expect("failed to get output binary metadata");
        assert!(
            output_meta.len() > input_meta.len(),
            "rewritten binary should be larger than original"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert!(
                output_meta.permissions().mode() & 0o111 != 0,
                "output should be executable"
            );
        }

        // Verify the persistent_addr was patched with a branch instruction
        let output_data = std::fs::read(&output_bin).expect("failed to read output binary");
        let output_ctx = elf::ElfContext::parse(&output_data).expect("failed to parse output ELF");
        let text = &output_ctx.text;
        let file_offset = (persistent_addr - text.va) as usize + text.offset as usize;
        if cfg!(target_arch = "aarch64") {
            // ARM64: B imm26 — top byte (byte[3]) >> 2 == 5 (opcode 000101xx)
            let opcode_byte = output_data[file_offset + 3];
            assert_eq!(
                opcode_byte >> 2,
                5,
                "persistent_addr should be patched with B imm26 (got 0x{:02x})",
                opcode_byte
            );
        } else {
            // x86_64: JMP rel32 (0xE9)
            assert_eq!(
                output_data[file_offset], 0xE9,
                "persistent_addr should be patched with JMP rel32 (0xE9)"
            );
        }

        // Note: we don't run the binary because persistent mode uses SIGSTOP,
        // which requires the forkserver loop to SIGCONT. Running without a
        // forkserver parent would leave the process stopped forever. Full
        // end-to-end testing is done via `truant fuzz --forkserver --persistent`.
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn test_rewrite_persistent_deferred() {
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let src = td.path().join("deferred_test.c");
        let input_bin = td.path().join("deferred_test_input");
        let output_bin = td.path().join("deferred_test_output");

        std::fs::write(&src, PERSISTENT_TARGET_SRC)
            .expect("failed to write persistent target source");
        let cc = std::process::Command::new("gcc")
            .args([
                "-o",
                input_bin
                    .to_str()
                    .expect("input_bin path is not valid UTF-8"),
                "-no-pie",
                "-static",
                src.to_str().expect("source path is not valid UTF-8"),
            ])
            .status()
            .expect("gcc not available");
        assert!(cc.success(), "failed to compile deferred test target");
        let _ = std::fs::remove_file(&src);

        // Find parse_input address via nm
        let nm_output = std::process::Command::new("nm")
            .arg(&input_bin)
            .output()
            .expect("nm failed");
        let nm_stdout = String::from_utf8_lossy(&nm_output.stdout);
        let persistent_addr = nm_stdout
            .lines()
            .find(|line| line.contains(" T parse_input"))
            .and_then(|line| {
                let addr_str = line.split_whitespace().next()?;
                u64::from_str_radix(addr_str, 16).ok()
            })
            .expect("could not find parse_input symbol in nm output");

        let config = RewriteConfig {
            input: input_bin.clone(),
            output: output_bin.clone(),
            forkserver: true,
            dry_run: false,
            heap_san: false,
            sidecar_san: false,
            persistent_addr: Some(persistent_addr),
            persistent_count: 100,
            defer: true,
            #[cfg(feature = "coverage")]
            validate: false,
            instrument_modules: None,
            patch_filter: Default::default(),
            hooks: None,
            no_coverage: false,
        };

        let result = rewrite(&config).expect("rewrite with deferred persistent mode failed");
        assert!(result.persistent_mode);
        assert!(result.blocks_instrumented > 0);

        // Verify output binary exists and is larger than input
        let input_meta =
            std::fs::metadata(&input_bin).expect("failed to get input binary metadata");
        let output_meta =
            std::fs::metadata(&output_bin).expect("failed to get output binary metadata");
        assert!(
            output_meta.len() > input_meta.len(),
            "rewritten binary should be larger than original"
        );

        // Verify the persistent_addr was patched with a branch instruction
        let output_data = std::fs::read(&output_bin).expect("failed to read output binary");
        let output_ctx = elf::ElfContext::parse(&output_data).expect("failed to parse output ELF");
        let text = &output_ctx.text;
        let file_offset = (persistent_addr - text.va) as usize + text.offset as usize;
        if cfg!(target_arch = "aarch64") {
            let opcode_byte = output_data[file_offset + 3];
            assert_eq!(
                opcode_byte >> 2,
                5,
                "persistent_addr should be patched with B imm26 (got 0x{:02x})",
                opcode_byte
            );
        } else {
            assert_eq!(
                output_data[file_offset], 0xE9,
                "persistent_addr should be patched with JMP rel32 (0xE9)"
            );
        }

        // Verify forkserver_started byte at persistent_data+2 is initialised to 0
        // persistent_data is at segment_va + DATA_SIZE
        let seg_va = result.segment_va;
        // Find the segment in the output file
        let elf_obj = goblin::elf::Elf::parse(&output_data)
            .expect("failed to parse output ELF for segment check");
        let new_seg = elf_obj
            .program_headers
            .iter()
            .find(|p| p.p_vaddr == seg_va)
            .expect("could not find new segment");
        let pd_file_offset = new_seg.p_offset as usize + trampoline::DATA_SIZE as usize;
        assert_eq!(output_data[pd_file_offset], 1, "first_pass should be 1");
        assert_eq!(
            output_data[pd_file_offset + 1],
            0,
            "child_stopped should be 0"
        );
        assert_eq!(
            output_data[pd_file_offset + 2],
            0,
            "forkserver_started should be 0"
        );
    }

    /// A dry run of a program for AArch64 says how many blocks it would patch, and
    /// writes nothing. (It looked for the program in two places of a cross toolchain,
    /// found it on no machine this ran on, and passed for that; and it asked that no
    /// block was skipped, which a dry run never says of any: blocks are skipped when
    /// their trampolines are made. The fixture is in the repository, and what a rewrite
    /// skips is asked in `aarch64_real_programs`.)
    #[cfg(all(target_os = "linux", feature = "aarch64"))]
    #[test]
    fn test_aarch64_dry_run() {
        let program = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/aarch64/prog_O2.elf"
        );
        let td = tempfile::tempdir().expect("failed to create temp dir");
        let output = td.path().join("aarch64_test_out");
        let config = RewriteConfig {
            input: program.into(),
            output: output.clone(),
            forkserver: false,
            dry_run: true,
            heap_san: false,
            sidecar_san: false,
            persistent_addr: None,
            persistent_count: 1000,
            defer: false,
            #[cfg(feature = "coverage")]
            validate: false,
            instrument_modules: None,
            patch_filter: Default::default(),
            hooks: None,
            no_coverage: false,
        };
        let result = rewrite(&config).expect("AArch64 dry-run rewrite failed");
        assert!(
            result.blocks_instrumented >= 30,
            "only {} blocks",
            result.blocks_instrumented
        );
        assert!(!output.exists(), "a dry run wrote its output");
    }

    /// Whether the kernel still knows the SysV segment `id`.
    #[cfg(all(feature = "coverage", unix))]
    fn segment_exists(id: libc::c_int) -> bool {
        // SAFETY: an all-zero shmid_ds is a valid value to pass to IPC_STAT, which only
        // writes into it.
        let mut info: libc::shmid_ds = unsafe { std::mem::zeroed() };
        // SAFETY: info is valid for the duration of the call.
        unsafe { libc::shmctl(id, libc::IPC_STAT, &mut info) == 0 }
    }

    #[cfg(all(feature = "coverage", unix))]
    #[test]
    fn the_bitmap_segment_is_removed_when_its_guard_is_dropped() {
        let shm = ShmBitmap::create().unwrap();
        let id = shm.id();
        assert!(segment_exists(id));
        assert_eq!(shm.edge_count(), 0, "a new bitmap is empty");

        // A second attachment stands in for the target process writing coverage.
        // SAFETY: id is a valid segment; the extra attachment is detached again below, and
        // the three offsets are inside the 64 KiB segment.
        unsafe {
            let other = libc::shmat(id, std::ptr::null(), 0) as *mut u8;
            assert_ne!(other as isize, -1);
            *other = 1;
            *other.add(7) = 255;
            *other.add(ShmBitmap::SIZE - 1) = 3;
            libc::shmdt(other as *const libc::c_void);
        }
        assert_eq!(shm.edge_count(), 3, "counts the non-zero bytes");

        drop(shm);
        assert!(!segment_exists(id), "segment {id} was leaked");
    }

    #[cfg(all(feature = "coverage", unix))]
    #[test]
    fn the_bitmap_segment_is_removed_when_unwinding() {
        let id = std::sync::atomic::AtomicI32::new(-1);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let shm = ShmBitmap::create().unwrap();
            id.store(shm.id(), std::sync::atomic::Ordering::SeqCst);
            panic!("simulated failure while the segment is in use");
        }));
        assert!(outcome.is_err());
        let id = id.load(std::sync::atomic::Ordering::SeqCst);
        assert!(id >= 0);
        assert!(!segment_exists(id), "segment {id} was leaked by a panic");
    }

    #[cfg(all(feature = "coverage", unix))]
    #[test]
    fn a_command_that_outlives_the_limit_is_killed_and_reaped() {
        use std::time::{Duration, Instant};
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let mut command = std::process::Command::new("sh");
        command
            .arg("-c")
            .arg(format!("echo $$ > {}; exec sleep 60", pid_file.display()));

        let started = Instant::now();
        let outcome = run_with_timeout(command, Duration::from_millis(1500)).unwrap();
        assert!(matches!(outcome, RunOutcome::TimedOut));
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "waited for the command instead of stopping it"
        );

        let pid: libc::pid_t = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        // SAFETY: signal 0 only tests whether the process exists. A killed child that had
        // not been waited for would still count as existing (a zombie).
        let exists = unsafe { libc::kill(pid, 0) } == 0;
        assert!(
            !exists,
            "process {pid} outlived the limit or was not reaped"
        );
    }

    #[cfg(all(feature = "coverage", unix))]
    #[test]
    fn a_command_that_finishes_reports_its_status_and_has_no_stdin() {
        use std::time::Duration;
        // `cat` would wait on an inherited terminal; with no stdin it ends at once.
        let mut command = std::process::Command::new("sh");
        command.arg("-c").arg("cat > /dev/null; exit 3");
        match run_with_timeout(command, Duration::from_secs(60)).unwrap() {
            RunOutcome::Exited(status) => assert_eq!(status.code(), Some(3)),
            RunOutcome::TimedOut => panic!("stdin was not closed for the child"),
        }

        let missing = std::process::Command::new("/nonexistent/truant-test-command");
        assert!(run_with_timeout(missing, Duration::from_secs(1)).is_err());
    }
}
