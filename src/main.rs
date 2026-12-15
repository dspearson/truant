//! Truant — static binary rewriter for arbitrary function hooking.
//!
//! Usage:
//!   truant <input> -o <output> [--hooks <spec.toml>] [options]
//!   truant <input> --info
//!   truant <input> --dry-run

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Arg, ArgAction, Command};

fn main() -> Result<()> {
    let cli = Command::new("truant")
        .about("Truant — static binary rewriter for arbitrary function hooking")
        .version(env!("CARGO_PKG_VERSION"))
        .arg(
            Arg::new("input")
                .required(true)
                .value_parser(clap::value_parser!(PathBuf))
                .help("Input binary (ELF, Mach-O, or PE)"),
        )
        .arg(
            Arg::new("verbose")
                .short('v')
                .long("verbose")
                .action(ArgAction::SetTrue)
                .global(true)
                .help("Enable verbose logging"),
        )
        .arg(
            Arg::new("info")
                .long("info")
                .action(ArgAction::SetTrue)
                .help("Display binary format and architecture info, then exit"),
        )
        .arg(
            Arg::new("output")
                .short('o')
                .long("output")
                .value_parser(clap::value_parser!(PathBuf))
                .help("Output rewritten binary"),
        )
        .arg(
            Arg::new("hooks")
                .long("hooks")
                .value_parser(clap::value_parser!(PathBuf))
                .help("TOML hook specification file"),
        )
        .arg(
            Arg::new("no_coverage")
                .long("no-coverage")
                .action(ArgAction::SetTrue)
                .help("Apply hooks only — skip coverage instrumentation"),
        )
        .arg(
            Arg::new("no_forkserver")
                .long("no-forkserver")
                .action(ArgAction::SetTrue)
                .help(
                    "Omit forkserver from init code (persistent mode then runs the function \
                     once, like the original)",
                ),
        )
        .arg(
            Arg::new("dry_run")
                .long("dry-run")
                .action(ArgAction::SetTrue)
                .conflicts_with("validate")
                .help(
                    "Analyse, check the options and report without writing output; with \
                     --hooks, print where every hook lands",
                ),
        )
        .arg(
            Arg::new("validate")
                .long("validate")
                .action(ArgAction::SetTrue)
                .help(
                    "Rewrite to a temporary file, run it once and check that it recorded coverage \
                     edges (see --validate-timeout)",
                ),
        )
        .arg(
            Arg::new("validate_timeout")
                .long("validate-timeout")
                .value_name("SECONDS")
                .value_parser(clap::value_parser!(u64).range(1..=86_400))
                .default_value("30")
                .requires("validate")
                .help(
                    "With --validate: kill the rewritten binary if it is still running after this \
                     many seconds (the validation then fails)",
                ),
        )
        .arg(
            Arg::new("heap_san")
                .long("heap-san")
                .action(ArgAction::SetTrue)
                .help(
                    "Guard-page heap sanitiser: a preload library for a dynamically linked \
                     program (a companion DLL for a PE file), wrappers around the allocator of \
                     a statically linked x86-64 ELF program",
                ),
        )
        .arg(
            Arg::new("sidecar_san")
                .long("sidecar-san")
                .action(ArgAction::SetTrue)
                .help(
                    "Sidecar sanitiser: a preload library that logs allocator and memory \
                     operations (dynamically linked ELF and Mach-O programs)",
                ),
        )
        .arg(
            Arg::new("persistent_addr")
                .long("persistent-addr")
                .value_parser(parse_hex_u64)
                .help(
                    "Hex address of the function to run in a loop under a fuzzer: its first \
                     instruction, in the program itself and not in a library (e.g. 0x401000)",
                ),
        )
        .arg(
            Arg::new("persistent_count")
                .long("persistent-count")
                .value_parser(clap::value_parser!(u32).range(1..))
                .default_value("1000")
                .requires("persistent_addr")
                .help("With --persistent-addr: iterations per forkserver child (1 to 4294967295)"),
        )
        .arg(
            Arg::new("no_defer")
                .long("no-defer")
                .action(ArgAction::SetTrue)
                .requires("persistent_addr")
                .help(
                    "With --persistent-addr: place the forkserver at the entry point instead of \
                     at the persistent address",
                ),
        )
        .arg(
            Arg::new("instrument_modules")
                .long("instrument-modules")
                .num_args(1..)
                .action(ArgAction::Append)
                .value_name("NAME")
                .help(
                    "Only instrument functions whose symbol name contains one of these \
                     strings (ELF and Mach-O)",
                ),
        )
        .arg(
            Arg::new("only")
                .long("only")
                .num_args(1..)
                .action(ArgAction::Append)
                .conflicts_with("no_coverage")
                .value_name("RANGE")
                .help(
                    "Only patch the blocks that begin in one of these address ranges: \
                     0xSTART-0xEND (the end is not part of it), 0xSTART+LENGTH, or 0xADDRESS \
                     for one block",
                ),
        )
        .arg(
            Arg::new("exclude")
                .long("exclude")
                .num_args(1..)
                .action(ArgAction::Append)
                .conflicts_with("no_coverage")
                .value_name("RANGE")
                .help("Patch no block that begins in one of these address ranges (as --only)"),
        )
        .arg(
            Arg::new("bisect")
                .long("bisect")
                .value_name("COMMAND")
                .requires("output")
                .conflicts_with_all(["dry_run", "validate", "info", "no_coverage"])
                .help(
                    "Find the coverage patch that breaks the program: COMMAND is run by the \
                     shell on the original and on rewrites with ever fewer blocks patched, \
                     each at the path of --output (TRUANT_REWRITTEN holds it), and says with \
                     its exit status whether that file works (0) or not",
                ),
        );

    let matches = cli.get_matches();

    // Initialise tracing.
    let filter = if matches.get_flag("verbose") {
        "debug"
    } else {
        "info"
    };
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(filter)),
        )
        .with_writer(std::io::stderr)
        .with_ansi(stderr_colour())
        .init();

    let input: &PathBuf = matches
        .get_one("input")
        .context("input binary is required")?;

    // --info mode: display format/arch and exit.
    if matches.get_flag("info") {
        return cmd_info(input);
    }

    // Default: rewrite.
    cmd_rewrite(input, &matches)
}

/// Whether log lines may carry ANSI colour codes: only when stderr is a terminal, and never
/// when `NO_COLOR` is set to a non-empty value (<https://no-color.org>). The subscriber's own
/// default is "always", which put escape sequences into logs and CI output.
fn stderr_colour() -> bool {
    use std::io::IsTerminal;
    colour_allowed(
        std::io::stderr().is_terminal(),
        std::env::var_os("NO_COLOR").as_deref(),
    )
}

fn colour_allowed(is_terminal: bool, no_color: Option<&std::ffi::OsStr>) -> bool {
    is_terminal && no_color.is_none_or(|value| value.is_empty())
}

fn parse_hex_u64(s: &str) -> Result<u64, String> {
    let s = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    u64::from_str_radix(s, 16).map_err(|e| format!("invalid hex address: {}", e))
}

// ---------------------------------------------------------------------------
// --info
// ---------------------------------------------------------------------------

fn cmd_info(input: &PathBuf) -> Result<()> {
    let data =
        std::fs::read(input).with_context(|| format!("failed to read {}", input.display()))?;

    // A file that is not a supported binary is an error (non-zero exit), not a line of output.
    let format = truant::detect_format(&data).with_context(|| {
        format!(
            "{} is not a binary truant can read (ELF, Mach-O or PE)",
            input.display()
        )
    })?;
    let architecture = match format {
        // One file, several slices: each has its own architecture.
        truant::BinaryFormat::Fat => "several (universal binary)".to_string(),
        _ => match truant::detect_architecture(&data)
            .with_context(|| format!("cannot determine the architecture of {}", input.display()))?
        {
            truant::CpuArchitecture::X86 => "x86 (32-bit)".to_string(),
            truant::CpuArchitecture::X86_64 => "x86_64".to_string(),
            truant::CpuArchitecture::AArch64 => "AArch64".to_string(),
        },
    };
    let format = match format {
        truant::BinaryFormat::Elf => "ELF",
        truant::BinaryFormat::MachO => "Mach-O",
        truant::BinaryFormat::Fat => "Mach-O universal (fat)",
        truant::BinaryFormat::Pe => "PE",
    };

    println!("File:         {}", input.display());
    println!("Format:       {format}");
    println!("Architecture: {architecture}");
    println!("Size:         {} bytes", data.len());

    Ok(())
}

// ---------------------------------------------------------------------------
// rewrite (default operation)
// ---------------------------------------------------------------------------

fn cmd_rewrite(input: &Path, matches: &clap::ArgMatches) -> Result<()> {
    let validate = matches.get_flag("validate");
    let dry_run = matches.get_flag("dry_run");

    let output: PathBuf = if validate || dry_run {
        matches
            .get_one::<PathBuf>("output")
            .cloned()
            .unwrap_or_else(|| {
                if cfg!(windows) {
                    PathBuf::from("NUL")
                } else {
                    PathBuf::from("/dev/null")
                }
            })
    } else {
        matches
            .get_one::<PathBuf>("output")
            .cloned()
            .context("--output is required (or use --validate / --dry-run / --info)")?
    };

    let no_forkserver = matches.get_flag("no_forkserver");
    let heap_san = matches.get_flag("heap_san");
    let sidecar_san = matches.get_flag("sidecar_san");
    let persistent_count = matches
        .get_one::<u32>("persistent_count")
        .copied()
        .unwrap_or(1000);

    let persistent_addr: Option<u64> = matches.get_one::<u64>("persistent_addr").copied();

    let no_defer = matches.get_flag("no_defer");
    // The deferred forkserver is a forkserver: without one there is nothing to defer.
    let defer = persistent_addr.is_some() && !no_defer && !no_forkserver;

    let ranges = |name: &str| -> Vec<(u64, u64)> {
        matches
            .get_many::<String>(name)
            .into_iter()
            .flatten()
            .map(|text| {
                truant::PatchFilter::parse_range(text).unwrap_or_else(|why| {
                    eprintln!("error: --{name}: {why}");
                    std::process::exit(2);
                })
            })
            .collect()
    };
    let patch_filter = truant::PatchFilter {
        only: ranges("only"),
        exclude: ranges("exclude"),
    };
    let instrument_modules: Option<Vec<String>> = matches
        .get_many::<String>("instrument_modules")
        .map(|vals| vals.cloned().collect());

    let hooks: Option<PathBuf> = matches.get_one::<PathBuf>("hooks").cloned();

    let no_coverage = matches.get_flag("no_coverage");

    let config = truant::RewriteConfig {
        input: input.to_path_buf(),
        output: output.clone(),
        forkserver: !no_forkserver,
        dry_run,
        heap_san,
        sidecar_san,
        persistent_addr,
        persistent_count,
        defer,
        #[cfg(feature = "coverage")]
        validate,
        instrument_modules,
        patch_filter,
        hooks,
        no_coverage,
    };

    if validate && no_coverage {
        anyhow::bail!(
            "--validate and --no-coverage are incompatible: validation requires coverage edges"
        );
    }

    if let Some(command) = matches.get_one::<String>("bisect") {
        return cmd_bisect(&config, command, matches.get_flag("verbose"));
    }

    #[cfg(all(feature = "coverage", unix))]
    if validate {
        let timeout = std::time::Duration::from_secs(
            matches
                .get_one::<u64>("validate_timeout")
                .copied()
                .unwrap_or(30),
        );
        let validated = truant::validate_with_timeout(&config, timeout)?;
        println!(
            "validation: {} edges, {} blocks instrumented",
            validated.edge_count, validated.blocks_instrumented,
        );
        if validated.success {
            println!("validation: PASS (edge count > 0)");
        } else {
            if let Some(ref err) = validated.error {
                eprintln!("validation: FAIL -- {}", err);
            } else {
                eprintln!(
                    "validation: FAIL -- edge count {} == 0 (no coverage observed)",
                    validated.edge_count
                );
            }
            std::process::exit(1);
        }
        return Ok(());
    }

    #[cfg(not(all(feature = "coverage", unix)))]
    if validate {
        anyhow::bail!(
            "--validate requires the 'coverage' feature on Unix (compile with: cargo build --features coverage)"
        );
    }

    let result = truant::rewrite(&config)?;

    if dry_run {
        println!(
            "dry run: {} basic blocks detected",
            result.blocks_instrumented
        );
        // With --hooks: where every hook lands and what its patch displaces.
        if let Some(plan) = &result.hook_plan {
            print!("{plan}");
        }
    } else {
        println!(
            "rewritten: {} ({} blocks instrumented, {} skipped)",
            output.display(),
            result.blocks_instrumented,
            result.blocks_skipped,
        );
        if result.blocks_skipped > 0 {
            tracing::warn!(
                "{} blocks skipped due to relocation issues",
                result.blocks_skipped
            );
        }
        println!(
            "  new segment: VA=0x{:x} size={} bytes",
            result.segment_va, result.segment_size,
        );
        if result.persistent_mode {
            println!(
                "  persistent mode: addr=0x{:x} count={}{}",
                persistent_addr.expect("persistent_addr must be set when persistent_mode is true"),
                persistent_count,
                if defer { " (deferred forkserver)" } else { "" },
            );
        }
        if result.heap_san_intercepted > 0 {
            println!(
                "  heap sanitiser: {} allocator functions intercepted",
                result.heap_san_intercepted,
            );
        }
        // The hints below are command lines: they have to work from any directory, so the
        // program is named by its absolute path like the libraries are.
        let program = std::path::absolute(&output).unwrap_or_else(|_| output.clone());
        if let Some(ref lib) = result.preload_lib_path {
            for line in companion_hint("heap sanitiser", lib, &program) {
                println!("{line}");
            }
        }
        if let Some(ref lib) = result.sidecar_san_lib_path {
            for line in companion_hint("sidecar sanitiser", lib, &program) {
                println!("{line}");
            }
            println!("  (Auto-detected when present next to the target binary.)");
        }
        if result.hooks_applied > 0 {
            println!("  hooks: {} applied", result.hooks_applied);
        }
        if let Some(ref lib) = result.hook_preload_lib_path {
            for line in hook_companion_hint(lib, &program) {
                println!("{line}");
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// --bisect
// ---------------------------------------------------------------------------

/// Run the test command of `--bisect` on the program at `file`, and say how it ended.
/// What the command prints is shown only when `show` is set.
fn run_test(command: &str, file: &Path, show: bool) -> Result<std::process::ExitStatus> {
    use std::process::Stdio;
    let (shell, flag) = if cfg!(windows) {
        ("cmd", "/C")
    } else {
        ("sh", "-c")
    };
    let mut test = std::process::Command::new(shell);
    test.arg(flag)
        .arg(command)
        .env("TRUANT_REWRITTEN", file)
        .stdin(Stdio::null());
    if !show {
        test.stdout(Stdio::null()).stderr(Stdio::null());
    }
    test.status()
        .with_context(|| format!("failed to run the test command with `{shell} {flag}`"))
}

/// Find the coverage patch with which the program at `config.input` fails the test
/// `command`: see [`truant::bisect`]. Every file that is tried is put at `config.output`.
fn cmd_bisect(config: &truant::RewriteConfig, command: &str, verbose: bool) -> Result<()> {
    use truant::bisect::{Culprit, Finding};

    let input = &config.input;
    let output = std::path::absolute(&config.output).unwrap_or_else(|_| config.output.clone());
    let image =
        std::fs::read(input).with_context(|| format!("failed to read {}", input.display()))?;
    if matches!(truant::detect_format(&image), Ok(truant::BinaryFormat::Fat)) {
        anyhow::bail!(
            "--bisect goes by the blocks of one program, and {} is a universal binary with \
             several: take one slice out of it (`lipo -thin`) and search that",
            input.display()
        );
    }
    if let (Ok(from), Ok(to)) = (std::fs::canonicalize(input), std::fs::canonicalize(&output))
        && from == to
    {
        anyhow::bail!("--bisect writes every file it tries to --output, which is the input");
    }

    // The original, at the place where every rewrite is put: the test always sees one path.
    // It is put there as a rewrite is, a new file in place of what the name stood for. A
    // copy written through the name would empty the input where --output is a second name
    // of it (a hard link), and would give the output the permissions of the input.
    truant::place_program(&output, &image)
        .with_context(|| format!("failed to copy {} to {}", input.display(), output.display()))?;
    let status = run_test(command, &output, verbose)?;
    if !status.success() {
        anyhow::bail!(
            "the original program does not pass the test ({status}): there is nothing to \
             compare a rewrite with{}",
            if verbose {
                ""
            } else {
                " (--verbose shows what the test command prints)"
            }
        );
    }
    println!("bisect: the original passes the test");

    // Every block: an ordinary rewrite, which says once what a rewrite has to say.
    let plan = truant::rewrite(config)?.patch_plan;
    if plan.is_empty() {
        anyhow::bail!(
            "no block of {} is patched: there is nothing to look for",
            input.display()
        );
    }
    let addresses: Vec<u64> = plan.iter().map(|patch| patch.va).collect();
    let mut in_place = true;
    let mut trials = 0usize;
    let finding = truant::bisect::search(&addresses, &config.patch_filter, |trial| {
        trials += 1;
        if !(std::mem::take(&mut in_place) && trial.filter == config.patch_filter) {
            let candidate = truant::RewriteConfig {
                patch_filter: trial.filter.clone(),
                ..config.clone()
            };
            let rewrite = || truant::rewrite(&candidate);
            let rewritten = if verbose {
                rewrite()
            } else {
                tracing::subscriber::with_default(
                    tracing::subscriber::NoSubscriber::default(),
                    rewrite,
                )
            };
            let patched = rewritten
                .with_context(|| format!("the rewrite with {} patched failed", trial.what))?
                .patch_plan
                .len();
            // The search and the rewrite have to mean the same blocks by a filter.
            anyhow::ensure!(
                patched == trial.blocks,
                "the rewrite with {} patched has {patched} blocks in its plan where {} were meant",
                trial.what,
                trial.blocks
            );
        }
        let failed = !run_test(command, &output, verbose)?.success();
        println!(
            "bisect: {trials:>2}. {}: {}",
            trial.what,
            if failed { "fails" } else { "works" }
        );
        Ok::<bool, anyhow::Error>(failed)
    })?;

    let architecture = truant::detect_architecture(&image).ok();
    let code = |va: u64| -> String {
        let patch = plan.iter().find(|patch| patch.va == va);
        match (patch, architecture) {
            (Some(patch), Some(architecture)) => {
                truant::bisect::original_code(&image, architecture, patch)
            }
            _ => format!("  {va:#x}\n"),
        }
    };
    let (culprit, rest_works) = match finding {
        Finding::Found {
            culprit,
            rest_works,
        } => (culprit, rest_works),
        Finding::NothingFails => {
            eprintln!(
                "bisect: the rewritten program passes the test: there is nothing to look for"
            );
            std::process::exit(1);
        }
        Finding::AnyPatch(addresses) => {
            let addresses: Vec<String> = addresses.iter().map(|va| format!("{va:#x}")).collect();
            eprintln!(
                "bisect: the program fails with a single block patched, whichever of these it \
                 is: {}.\nIt is no particular patch that it does not survive. What every \
                 rewrite does is left: the code that runs at start-up (try --no-forkserver), \
                 the new segment and its program header entry, and that the file is not the \
                 one the program may expect to find.",
                addresses.join(", ")
            );
            std::process::exit(1);
        }
        Finding::Unsteady(culprit) => {
            let what = match culprit {
                Culprit::One(va) => format!("the block at {va:#x}"),
                Culprit::Two(one, other) => format!("the blocks at {one:#x} and {other:#x}"),
                Culprit::Run { first, last, count } => {
                    format!("the {count} blocks from {first:#x} to {last:#x}")
                }
            };
            eprintln!(
                "bisect: the test gave two answers for one file: with {what} patched and \
                 nothing else the program failed, and when the same was tried again it \
                 passed. A search needs a test that gives one answer."
            );
            std::process::exit(1);
        }
        Finding::NotAPair { culprit, alone } => {
            let pair = match culprit {
                Culprit::Two(one, other) => format!("the blocks at {one:#x} and {other:#x}"),
                Culprit::One(va) => format!("the block at {va:#x}"),
                Culprit::Run { first, last, .. } => {
                    format!("the blocks at {first:#x} and {last:#x}")
                }
            };
            eprintln!(
                "bisect: the answers of the test do not fit together: the search came to \
                 {pair} as two patches that the program fails with only together, and with \
                 the block at {alone:#x} patched and nothing else it fails after all. An \
                 answer on the way was not the one the test gives now: a search needs a \
                 test that gives one answer. (Try --only {alone:#x} to see that block alone.)"
            );
            std::process::exit(1);
        }
    };

    println!("bisect: found with {trials} rewrites");
    let (exclude, these) = match culprit {
        Culprit::One(va) => {
            println!("The program fails with one block patched and nothing else:");
            print!("{}", code(va));
            (format!("{va:#x}"), "this patch")
        }
        Culprit::Two(one, other) => {
            println!(
                "The program fails with two blocks patched and nothing else, and works with \
                 only the second of them:"
            );
            print!("{}{}", code(one), code(other));
            (format!("{one:#x} {other:#x}"), "these two patches")
        }
        Culprit::Run { first, last, count } => {
            println!(
                "The program fails with the {count} blocks from {first:#x} to {last:#x} patched \
                 and nothing else. It works when the first or the last of them is left out, \
                 and the two alone are not enough: something between them belongs to it. \
                 The first and the last:"
            );
            print!("{}{}", code(first), code(last));
            (
                format!("{first:#x}-{:#x}", last.saturating_add(1)),
                "these patches",
            )
        }
    };
    match rest_works {
        Some(true) => println!("With every other block patched it works: --exclude {exclude}"),
        Some(false) => println!(
            "With every other block patched it still fails: there is another patch that it \
             does not survive. Look for it with --exclude {exclude} added."
        ),
        None => {}
    }
    println!("{} is the program with {these} alone.", output.display());
    Ok(())
}

/// A path as one word of a POSIX shell command line, quoted only when it has to be.
fn shell_word(path: &Path) -> String {
    let text = path.display().to_string();
    let plain = !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_./+-=:@%,".contains(c));
    if plain {
        text
    } else {
        format!("'{}'", text.replace('\'', r"'\''"))
    }
}

/// What to tell the user about the companion library `lib` that was generated for `what`
/// ("heap sanitiser", ...): how the rewritten `program` gets to load it. The kind of
/// library says which loader is involved: a Windows DLL is imported by the rewritten file
/// itself, a macOS dylib is inserted by dyld, anything else by the ELF dynamic loader.
fn companion_hint(what: &str, lib: &Path, program: &Path) -> Vec<String> {
    let extension = lib.extension().and_then(|e| e.to_str()).unwrap_or("");
    if extension.eq_ignore_ascii_case("dll") {
        return vec![
            format!("  {what}: companion DLL generated: {}", lib.display()),
            "  The rewritten program imports it: keep the DLL in the same directory as the \
             program."
                .to_string(),
        ];
    }
    let variable = if extension == "dylib" {
        "DYLD_INSERT_LIBRARIES"
    } else {
        "LD_PRELOAD"
    };
    vec![
        format!("  {what}: {variable} library generated"),
        String::new(),
        "  Run with:".to_string(),
        format!("    {variable}={} {}", shell_word(lib), shell_word(program)),
    ]
}

/// What to tell the user about the companion library `lib` of the hooks of `program`. An
/// ELF file names its companion as a library it needs, so the dynamic loader brings it in
/// with the file and nothing has to be preloaded; a Mach-O file is run with the companion
/// inserted.
fn hook_companion_hint(lib: &Path, program: &Path) -> Vec<String> {
    let extension = lib.extension().and_then(|e| e.to_str()).unwrap_or("");
    if extension != "so" {
        return companion_hint("hook companion", lib, program);
    }
    vec![
        format!("  hook companion: {}", lib.display()),
        "  The rewritten file names it as a library it needs: the loader brings it in with \
         the file, and it connects the handlers. Keep it at this path."
            .to_string(),
    ]
}

#[cfg(test)]
mod tests {
    use super::{colour_allowed, companion_hint, hook_companion_hint, shell_word};
    use std::ffi::OsStr;
    use std::path::Path;

    #[test]
    fn the_run_hint_names_the_right_loader_variable() {
        let program = Path::new("/work/out");
        let elf = companion_hint(
            "heap sanitiser",
            Path::new("/work/out.heap_san.so"),
            program,
        );
        assert_eq!(
            elf.last().unwrap(),
            "    LD_PRELOAD=/work/out.heap_san.so /work/out"
        );
        assert!(elf[0].contains("heap sanitiser: LD_PRELOAD library"));

        let macho = hook_companion_hint(Path::new("/work/out.hook_preload.dylib"), program);
        assert_eq!(
            macho.last().unwrap(),
            "    DYLD_INSERT_LIBRARIES=/work/out.hook_preload.dylib /work/out"
        );

        // Nor is the companion of an ELF file's hooks: the file names it as needed.
        let elf_hooks = hook_companion_hint(Path::new("/work/out.hook_preload.so"), program);
        assert!(
            elf_hooks.iter().all(|l| !l.contains("LD_PRELOAD")),
            "{elf_hooks:?}"
        );
        assert!(
            elf_hooks[0].ends_with("/work/out.hook_preload.so"),
            "{elf_hooks:?}"
        );

        // A DLL is not preloaded: the rewritten file imports it. No LD_PRELOAD line.
        let pe = companion_hint(
            "heap sanitiser",
            Path::new("/work/out.exe.heap_san.dll"),
            Path::new("/work/out.exe"),
        );
        assert!(pe.iter().all(|l| !l.contains("LD_PRELOAD")), "{pe:?}");
        assert!(pe[0].contains("/work/out.exe.heap_san.dll"), "{pe:?}");
        assert!(pe[1].contains("same directory"), "{pe:?}");
    }

    #[test]
    fn paths_are_quoted_for_the_shell_only_when_needed() {
        assert_eq!(shell_word(Path::new("/a/b-c_d.e+f")), "/a/b-c_d.e+f");
        assert_eq!(shell_word(Path::new("/my dir/out")), "'/my dir/out'");
        assert_eq!(shell_word(Path::new("/it's/out")), r"'/it'\''s/out'");
        assert_eq!(shell_word(Path::new("/a/$HOME;rm")), "'/a/$HOME;rm'");
        assert_eq!(shell_word(Path::new("")), "''");
    }

    #[test]
    fn colour_only_on_a_terminal_and_never_with_no_color() {
        assert!(colour_allowed(true, None));
        assert!(
            colour_allowed(true, Some(OsStr::new(""))),
            "NO_COLOR= (empty) does not count as set"
        );
        assert!(!colour_allowed(true, Some(OsStr::new("1"))));
        assert!(!colour_allowed(true, Some(OsStr::new("anything"))));
        assert!(
            !colour_allowed(false, None),
            "a pipe or file gets plain text"
        );
        assert!(!colour_allowed(false, Some(OsStr::new("1"))));
    }
}
