//! Helpers for "does the rewritten binary behave exactly like the original?" tests.
//!
//! Most of the older suite compares exit codes of tiny C programs. These helpers compare
//! the full observable behaviour (exit code or fatal signal, stdout, stderr), have a
//! timeout so a hung rewritten binary fails the test instead of the run, and can build
//! C++ and Rust fixtures. Those are the cases that exposed the unwinding bugs.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use truant::{RewriteConfig, rewrite};

/// Default wall-clock limit for one fixture run.
const RUN_LIMIT: Duration = Duration::from_secs(30);

/// True when `tool` can be started (`tool --version` succeeds).
pub fn tool_available(tool: &str) -> bool {
    Command::new(tool)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Check that every tool in `tools` is installed. When one is missing, print a note
/// on stderr and return false so the caller can return early (skip) instead of failing.
pub fn require_tools(tools: &[&str]) -> bool {
    for tool in tools {
        if !tool_available(tool) {
            eprintln!("SKIP: required tool `{tool}` is not installed");
            return false;
        }
    }
    true
}

/// A copy of the program `linked` without its symbol table (`strip`), beside it. The
/// addresses stay what they are.
pub fn without_names(linked: &Path) -> PathBuf {
    let stripped = linked.with_extension("stripped");
    let status = Command::new("strip")
        .arg("-o")
        .arg(&stripped)
        .arg(linked)
        .status()
        .expect("strip");
    assert!(status.success(), "strip");
    stripped
}

/// True if the ELF program `file` names its functions: if its symbols and its unwind
/// tables cover enough of `.text` for what lies between them to be left alone. (A file
/// that names few functions is analysed by another rule, where only what is reached
/// counts as code.)
#[cfg(target_os = "linux")]
fn names_its_functions(file: &Path) -> bool {
    let image = std::fs::read(file).expect("read the program");
    let elf = goblin::elf::Elf::parse(&image).expect("an ELF file");
    let text = elf
        .section_headers
        .iter()
        .find(|sh| elf.shdr_strtab.get_at(sh.sh_name) == Some(".text"))
        .expect("a .text section");
    let (start, end) = (text.sh_addr, text.sh_addr + text.sh_size);
    let named = truant::elf_targets::named_function_ranges(&image, start, end);
    truant::elf_targets::between_functions(named, start, end).is_some()
}

/// Asserts that the ELF program `file` names its functions ([`names_its_functions`]).
#[cfg(target_os = "linux")]
pub fn assert_names_its_functions(file: &Path, what: &str) {
    assert!(
        names_its_functions(file),
        "{what}: the file names too little"
    );
}

/// Asserts that the ELF program `file` names too little of its text to be analysed by
/// the rule for a file that names its functions ([`names_its_functions`]).
#[cfg(target_os = "linux")]
pub fn assert_names_too_little(file: &Path, what: &str) {
    assert!(
        !names_its_functions(file),
        "{what}: the file names its functions"
    );
}

/// Compile a C++ fixture with the host C++ compiler. `flags` carries optimisation and
/// PIE choices (`-O2`, `-no-pie`, ...). Panics when compilation fails.
pub fn compile_cxx(dir: &Path, suffix: &str, src: &str, flags: &[&str]) -> PathBuf {
    let src_path = dir.join(format!("{suffix}.cpp"));
    let bin = dir.join(suffix);
    std::fs::write(&src_path, src).unwrap();
    let cxx = if cfg!(target_os = "macos") {
        "c++"
    } else {
        "g++"
    };
    let out = Command::new(cxx)
        .args(flags)
        .arg("-o")
        .arg(&bin)
        .arg(&src_path)
        .output()
        .unwrap_or_else(|e| panic!("{cxx} not available: {e}"));
    assert!(
        out.status.success(),
        "failed to compile C++ fixture {suffix}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

/// Compile a Rust fixture with `rustc`. `flags` carries codegen options such as
/// `-C opt-level=2`. Panics when compilation fails.
pub fn compile_rust(dir: &Path, suffix: &str, src: &str, flags: &[&str]) -> PathBuf {
    let src_path = dir.join(format!("{suffix}.rs"));
    let bin = dir.join(suffix);
    std::fs::write(&src_path, src).unwrap();
    let out = Command::new("rustc")
        .args(["--edition", "2021", "-C", "panic=unwind"])
        .args(flags)
        .arg("-o")
        .arg(&bin)
        .arg(&src_path)
        .output()
        .unwrap_or_else(|e| panic!("rustc not available: {e}"));
    assert!(
        out.status.success(),
        "failed to compile Rust fixture {suffix}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

/// True when the Go toolchain is installed (`go version` succeeds: `go` has no
/// `--version`). Prints a note when it is not, so the caller can return early.
pub fn require_go() -> bool {
    let found = Command::new("go")
        .arg("version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !found {
        eprintln!("SKIP: the Go toolchain (`go`) is not installed");
    }
    found
}

/// Build a Go fixture: a program for this machine, or for `target` (the `GOOS` and
/// `GOARCH` to build for; the Go toolchain cross-compiles without further tools). `flags`
/// are options of `go build` such as `-buildmode=pie`. No C compiler takes part, the build
/// cache lives under the target directory of the test run, and nothing is downloaded.
/// Panics when the build fails.
pub fn compile_go(
    dir: &Path,
    suffix: &str,
    src: &str,
    target: Option<(&str, &str)>,
    flags: &[&str],
) -> PathBuf {
    let src_path = dir.join(format!("{suffix}.go"));
    let bin = match target {
        Some(("windows", _)) => dir.join(format!("{suffix}.exe")),
        _ => dir.join(suffix),
    };
    std::fs::write(&src_path, src).unwrap();
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let mut cmd = Command::new("go");
    cmd.arg("build")
        .args(flags)
        .arg("-o")
        .arg(&bin)
        .arg(&src_path)
        .env("GOCACHE", scratch.join("go-build-cache"))
        .env("GOPATH", scratch.join("go-path"))
        .env("GOFLAGS", "-buildvcs=false")
        .env("GOTOOLCHAIN", "local")
        .env("CGO_ENABLED", "0");
    if let Some((os, arch)) = target {
        cmd.env("GOOS", os).env("GOARCH", arch);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("go not available: {e}"));
    assert!(
        out.status.success(),
        "failed to build Go fixture {suffix}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

/// Everything observable about one run of a program.
#[derive(Debug)]
pub struct Outcome {
    /// Exit code, or `None` when the process was killed by a signal.
    pub code: Option<i32>,
    /// Fatal signal number, if any (Unix only).
    pub signal: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// True when the run was killed because it exceeded the time limit.
    pub timed_out: bool,
}

impl Outcome {
    /// Human-readable one-block summary used in assertion messages.
    pub fn describe(&self) -> String {
        let how = if self.timed_out {
            "TIMED OUT".to_string()
        } else if let Some(sig) = self.signal {
            format!("killed by signal {sig}")
        } else {
            format!("exit code {:?}", self.code)
        };
        format!(
            "{how}\n  stdout: {:?}\n  stderr: {:?}",
            String::from_utf8_lossy(&self.stdout),
            String::from_utf8_lossy(&self.stderr)
        )
    }
}

#[cfg(unix)]
fn signal_of(status: &ExitStatus) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    status.signal()
}

#[cfg(not(unix))]
fn signal_of(_status: &ExitStatus) -> Option<i32> {
    None
}

/// Spawn `cmd`, retrying on ETXTBSY (a just-written executable can still be "busy" for a
/// moment on Linux).
fn spawn_retrying(cmd: &mut Command) -> Child {
    for attempt in 0..5 {
        match cmd.spawn() {
            Ok(child) => return child,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 4 => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => panic!("failed to run {:?}: {e}", cmd.get_program()),
        }
    }
    unreachable!()
}

/// Run `binary` with `args` and capture its observable behaviour.
pub fn run_capture(binary: &Path, args: &[&str]) -> Outcome {
    run_capture_with_limit(binary, args, RUN_LIMIT)
}

/// As [`run_capture`] with an explicit time limit.
pub fn run_capture_with_limit(binary: &Path, args: &[&str], limit: Duration) -> Outcome {
    let mut cmd = Command::new(binary);
    cmd.args(args).stdin(Stdio::null());
    run_command_with_limit(cmd, limit)
}

/// Run a prepared command (arguments, environment and stdin are the caller's), capture
/// stdout and stderr, and kill it when it exceeds `limit`.
pub fn run_command_with_limit(mut cmd: Command, limit: Duration) -> Outcome {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = spawn_retrying(&mut cmd);
    let mut out_pipe = child.stdout.take().expect("piped stdout");
    let mut err_pipe = child.stderr.take().expect("piped stderr");
    let out_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out_pipe.read_to_end(&mut buf);
        buf
    });
    let err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err_pipe.read_to_end(&mut buf);
        buf
    });

    let start = Instant::now();
    let (status, timed_out) = loop {
        match child.try_wait().expect("try_wait failed") {
            Some(status) => break (status, false),
            None if start.elapsed() > limit => {
                let _ = child.kill();
                break (child.wait().expect("wait after kill failed"), true);
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    };

    Outcome {
        code: status.code(),
        signal: signal_of(&status),
        stdout: out_thread.join().unwrap_or_default(),
        stderr: err_thread.join().unwrap_or_default(),
        timed_out,
    }
}

/// Assert that `rewritten` behaves exactly like `original` for the given arguments:
/// same exit code or fatal signal, same stdout, same stderr.
pub fn assert_same_behaviour(original: &Path, rewritten: &Path, args: &[&str]) {
    let want = run_capture(original, args);
    assert!(
        !want.timed_out,
        "the original {} timed out, so the comparison is meaningless",
        original.display()
    );
    let got = run_capture(rewritten, args);
    let same = want.code == got.code
        && want.signal == got.signal
        && want.stdout == got.stdout
        && want.stderr == got.stderr
        && !got.timed_out;
    assert!(
        same,
        "rewritten binary {} behaves differently from the original\n\
         --- original:\n{}\n--- rewritten:\n{}",
        rewritten.display(),
        want.describe(),
        got.describe()
    );
}

/// A coverage-only configuration (no forkserver, no hooks, no sanitisers).
pub fn coverage_config(input: &Path, output: &Path) -> RewriteConfig {
    RewriteConfig {
        input: input.to_path_buf(),
        output: output.to_path_buf(),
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
    }
}

/// Rewrite `input` into `output` with coverage instrumentation only.
pub fn rewrite_coverage(input: &Path, output: &Path) -> truant::RewriteResult {
    rewrite(&coverage_config(input, output)).expect("coverage rewrite failed")
}
