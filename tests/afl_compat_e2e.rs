//! A rewritten binary has to be recognised and driven by the real AFL++ tools, not only by
//! the stand-in in `common::afl`. The tests that need AFL++ skip when it is not installed.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use common::*;

const PERSISTENT: &str = include_str!("fixtures/persistent_target.c");
const CRASHER: &str = include_str!("fixtures/afl_crash_target.c");

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// True when `tool` can be started at all (AFL++ tools exit non-zero for `-h`).
fn afl_tool(tool: &str) -> bool {
    if Command::new(tool).arg("-h").output().is_ok() {
        return true;
    }
    eprintln!("SKIP: `{tool}` (AFL++) is not installed");
    false
}

/// Compile `src`, rewrite it with `fuzz_one` as the persistent function, return the output.
fn persistent_build(dir: &Path, src: &str, flags: &[&str], defer: bool) -> PathBuf {
    let original = compile_bin_flags(dir, "target", src, flags);
    let addr = find_symbol_va(&original, "fuzz_one").expect("symbol fuzz_one");
    let rewritten = dir.join("target.rewritten");
    let mut config = coverage_config(&original, &rewritten);
    config.forkserver = true;
    config.persistent_addr = Some(addr);
    config.defer = defer;
    truant::rewrite(&config).expect("rewrite failed");
    rewritten
}

#[test]
fn the_output_carries_the_strings_afl_fuzz_looks_for() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = compile_bin_flags(dir.path(), "target", PERSISTENT, &["-O1", "-no-pie"]);
    let addr = find_symbol_va(&original, "fuzz_one").unwrap();
    let before = std::fs::read(&original).unwrap();
    for needle in [
        &b"__AFL_SHM_ID\0"[..],
        b"##SIG_AFL_PERSISTENT##\0",
        b"##SIG_AFL_DEFER_FORKSRV##\0",
    ] {
        assert!(
            !contains(&before, needle),
            "the input must not have them already"
        );
    }

    // (persistent address, forkserver, defer) -> (instrumented, persistent, deferred)
    let cases = [
        (None, false, false, (true, false, false)),
        (None, true, false, (true, false, false)),
        (Some(addr), true, false, (true, true, false)),
        (Some(addr), true, true, (true, true, true)),
    ];
    for (persistent_addr, forkserver, defer, (instrumented, persistent, deferred)) in cases {
        let out = dir.path().join("out");
        let mut config = coverage_config(&original, &out);
        config.forkserver = forkserver;
        config.persistent_addr = persistent_addr;
        config.defer = defer;
        truant::rewrite(&config).unwrap();
        let after = std::fs::read(&out).unwrap();
        let label = format!("persistent={persistent_addr:?} forkserver={forkserver} defer={defer}");
        assert_eq!(contains(&after, b"__AFL_SHM_ID\0"), instrumented, "{label}");
        assert_eq!(
            contains(&after, b"##SIG_AFL_PERSISTENT##\0"),
            persistent,
            "{label}"
        );
        assert_eq!(
            contains(&after, b"##SIG_AFL_DEFER_FORKSRV##\0"),
            deferred,
            "{label}"
        );
    }
}

/// What a run of `afl-fuzz` left behind.
struct Fuzzed {
    /// stdout and stderr of the tool.
    log: String,
    /// `key : value` lines of `fuzzer_stats`.
    stats: HashMap<String, String>,
}

impl Fuzzed {
    fn number(&self, key: &str) -> f64 {
        self.stats
            .get(key)
            .unwrap_or_else(|| panic!("no `{key}` in fuzzer_stats; afl-fuzz said:\n{}", self.log))
            .trim_end_matches('%')
            .parse()
            .unwrap_or_else(|_| panic!("`{key}` is not a number"))
    }
}

/// Run `afl-fuzz` for `seconds` on `target` with a one-file corpus. Each `name` gets its own
/// output directory under `dir`.
fn fuzz(dir: &Path, name: &str, target: &Path, seed: &[u8], seconds: u32) -> Fuzzed {
    let input = dir.join("in");
    std::fs::create_dir_all(&input).unwrap();
    std::fs::write(input.join("seed"), seed).unwrap();
    let output = dir.join(name);
    let mut cmd = Command::new("afl-fuzz");
    cmd.arg("-i")
        .arg(&input)
        .arg("-o")
        .arg(&output)
        .args(["-V", &seconds.to_string(), "--"])
        .arg(target)
        // The binary check stays on: that is half of what is being tested.
        .env_remove("AFL_SKIP_BIN_CHECK")
        .env("AFL_NO_UI", "1")
        .env("AFL_SKIP_CPUFREQ", "1")
        .env("AFL_NO_AFFINITY", "1")
        .env("AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES", "1")
        .stdin(Stdio::null());
    let outcome = run_command_with_limit(cmd, Duration::from_secs(u64::from(seconds) + 60));
    let log = format!(
        "{}\n{}",
        String::from_utf8_lossy(&outcome.stdout),
        String::from_utf8_lossy(&outcome.stderr)
    );
    let stats = std::fs::read_to_string(output.join("default/fuzzer_stats"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| line.split_once(':'))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .collect();
    Fuzzed { log, stats }
}

#[test]
fn afl_fuzz_accepts_the_binary_and_sees_stable_coverage() {
    if !require_tools(&["gcc"]) || !afl_tool("afl-fuzz") {
        return;
    }
    // Without the strings afl-fuzz stops at once with "No instrumentation detected", and
    // with unstable iterations (the first execution differing from the rest) it reports
    // a stability well below 100%.
    for defer in [true, false] {
        let dir = test_dir();
        let target = persistent_build(dir.path(), PERSISTENT, &["-O1", "-no-pie"], defer);
        let run = fuzz(dir.path(), "out", &target, b"ax", 4);
        assert!(
            !run.log.contains("No instrumentation detected"),
            "defer={defer}:\n{}",
            run.log
        );
        // What afl-fuzz says when it has found the signature (4.33c and 5.03c say it in
        // these words; "persistent-mode", which was looked for here, is in a line about
        // something else that only the later one prints).
        assert!(
            run.log.contains("Persistent mode binary detected"),
            "defer={defer}: afl-fuzz did not recognise a persistent binary:\n{}",
            run.log
        );
        assert_eq!(
            run.log.contains("Deferred forkserver binary detected"),
            defer,
            "defer={defer}: what afl-fuzz says about a deferred forkserver:\n{}",
            run.log
        );
        let execs = run.number("execs_done");
        assert!(execs > 100.0, "defer={defer}: only {execs} executions");
        let stability = run.number("stability");
        assert!(
            stability >= 99.9,
            "defer={defer}: stability {stability}%\n{}",
            run.log
        );
        // The fuzzer works with a map of the size the forkserver announced. When it was told
        // nothing, AFL++ 4.2 and later took 8 MiB (8388608), and every execution paid for it.
        if run.stats.contains_key("total_edges") {
            let map = run.number("total_edges");
            assert_eq!(
                map, 65536.0,
                "defer={defer}: afl-fuzz uses a map of {map} bytes"
            );
        }
    }
}

#[test]
fn afl_showmap_runs_a_persistent_binary_to_completion() {
    if !require_tools(&["gcc"]) || !afl_tool("afl-showmap") {
        return;
    }
    // afl-showmap executes the target on its own, with no fuzzer behind it. The persistent
    // loop used to stop itself in the first iteration and showmap timed it out.
    for defer in [true, false] {
        let dir = test_dir();
        let target = persistent_build(dir.path(), PERSISTENT, &["-O1", "-no-pie"], defer);
        let map = dir.path().join("map");
        let input = dir.path().join("input");
        std::fs::write(&input, b"ax").unwrap();
        let mut cmd = Command::new("afl-showmap");
        cmd.args(["-t", "5000", "-o"])
            .arg(&map)
            .arg("--")
            .arg(&target)
            .env_remove("AFL_SKIP_BIN_CHECK")
            .stdin(std::fs::File::open(&input).unwrap());
        let out = run_command_with_limit(cmd, Duration::from_secs(60));
        let log = out.describe();
        assert_eq!(out.code, Some(0), "defer={defer}: {log}");
        assert!(!log.contains("timed off"), "defer={defer}: {log}");
        let traced = std::fs::read_to_string(&map).unwrap_or_default();
        assert!(traced.lines().count() >= 3, "defer={defer}: map {traced:?}");
    }
}

#[test]
#[ignore = "runs afl-fuzz for about a minute"]
fn afl_fuzz_finds_the_planted_crash() {
    if !require_tools(&["gcc"]) || !afl_tool("afl-fuzz") {
        return;
    }
    let dir = test_dir();
    let target = persistent_build(dir.path(), CRASHER, &["-O0", "-no-pie"], true);
    // The seed has to be led to the crash by coverage feedback: B, then O, O and M, each
    // reaching code the previous inputs did not. Alone, a campaign finds it within seconds;
    // havoc is random, though, so a few short campaigns are allowed.
    let mut last = None;
    for attempt in 0..3 {
        let run = fuzz(dir.path(), &format!("out{attempt}"), &target, b"BAAA", 25);
        assert!(
            !run.log.contains("No instrumentation detected"),
            "{}",
            run.log
        );
        if run.number("saved_crashes") >= 1.0 {
            return;
        }
        last = Some(run.stats);
    }
    panic!("no crash found in three campaigns of 25 s: {last:?}");
}
