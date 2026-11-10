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
                .help(
                    "With --validate: kill the rewritten binary if it is still running after this \
                     many seconds (the validation then fails)",
                ),
        )
        .arg(
            Arg::new("heap_san")
                .long("heap-san")
                .action(ArgAction::SetTrue)
                .help("Enable guard-page heap sanitiser (GOT/PLT patching)"),
        )
        .arg(
            Arg::new("sidecar_san")
                .long("sidecar-san")
                .action(ArgAction::SetTrue)
                .help("Generate sidecar LD_PRELOAD sanitiser library"),
        )
        .arg(
            Arg::new("persistent_addr")
                .long("persistent-addr")
                .value_parser(parse_hex_u64)
                .help("Hex address for persistent mode loop (e.g. 0x401000)"),
        )
        .arg(
            Arg::new("persistent_count")
                .long("persistent-count")
                .value_parser(clap::value_parser!(u32).range(1..))
                .default_value("1000")
                .help("Iterations per forkserver child in persistent mode (1 to 4294967295)"),
        )
        .arg(
            Arg::new("no_defer")
                .long("no-defer")
                .action(ArgAction::SetTrue)
                .help("Place forkserver at e_entry instead of persistent-addr"),
        )
        .arg(
            Arg::new("instrument_modules")
                .long("instrument-modules")
                .num_args(1..)
                .help("Only instrument named shared libraries (multi-module)"),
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
        hooks,
        no_coverage,
    };

    if validate && no_coverage {
        anyhow::bail!(
            "--validate and --no-coverage are incompatible: validation requires coverage edges"
        );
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
        if let Some(ref so_path) = result.preload_lib_path {
            println!("  heap sanitiser: LD_PRELOAD library generated");
            println!();
            println!("  Run with:");
            println!("    LD_PRELOAD={} {}", so_path.display(), output.display());
        }
        if let Some(ref so_path) = result.sidecar_san_lib_path {
            println!("  sidecar sanitiser: LD_PRELOAD library generated");
            println!();
            println!("  Auto-detected when present next to target binary.");
            println!("  Manual run:");
            println!("    LD_PRELOAD={} {}", so_path.display(), output.display());
        }
        if result.hooks_applied > 0 {
            println!("  hooks: {} applied", result.hooks_applied);
        }
        if let Some(ref so_path) = result.hook_preload_lib_path {
            println!("  hook companion: LD_PRELOAD library generated");
            println!();
            println!("  Run with:");
            println!("    LD_PRELOAD={} {}", so_path.display(), output.display());
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::colour_allowed;
    use std::ffi::OsStr;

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
