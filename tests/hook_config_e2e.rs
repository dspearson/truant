//! B7: the hook configuration is checked up front.
//!
//! * A misspelt key (`shellcod = ...`, `condition = { reg = ... }`, `[hooks] libary`) was
//!   silently ignored: the hook then failed with an unrelated message, or ran without its
//!   condition. Every table of the format now rejects unknown keys.
//! * A file without any `[[hook]]` (empty, comments only, `[hooks]` only) is an error:
//!   nobody passes `--hooks` to ask for nothing.
//! * The number of hooks is capped (`MAX_HOOKS`): 3000 identical hooks used to be
//!   accepted and chained into one trampoline.
//! * Empty strings for `target`, `handler` and `library` are errors at parse time.
//! * Everything the auditors' `tomlfuzz.py` throws at the parser (wrong types, odd
//!   targets, huge values, binary garbage, deep nesting) gives an error and no panic.
//! * `describe_hook_plan` renders the resolved hooks for `--dry-run --hooks`.
//!
//! Each case runs the real `truant` binary on a small program and checks the exit status,
//! the message, that nothing panicked and that no output file was left behind.
//!
//! Run with: cargo test --test hook_config_e2e -- --test-threads=1

// The handlers are x86 machine code and the programs are built for the host: this runs
// where it was verified, on x86-64 Linux (the Windows cases run there too, under Wine).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;
mod hook_probe;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;
use hook_probe::toml_bytes;

const TARGET_SRC: &str = r#"
#include <stdio.h>
__attribute__((noinline)) int f(int x) { return x + 1; }
int main(void) { printf("%d\n", f(1)); return 0; }
"#;

struct Run {
    code: Option<i32>,
    stderr: String,
    output: PathBuf,
}

fn run_truant(dir: &Path, input: &Path, config: &[u8]) -> Run {
    let hooks = dir.join("hooks.toml");
    std::fs::write(&hooks, config).unwrap();
    let output = dir.join("out");
    let _ = std::fs::remove_file(&output);
    let result = Command::new(env!("CARGO_BIN_EXE_truant"))
        .arg(input)
        .arg("-o")
        .arg(&output)
        .arg("--hooks")
        .arg(&hooks)
        .arg("--no-coverage")
        .env("RUST_BACKTRACE", "0")
        .output()
        .expect("run truant");
    Run {
        code: result.status.code(),
        stderr: String::from_utf8_lossy(&result.stderr).into_owned(),
        output,
    }
}

/// One `[[hook]]` with the usual valid fields; `extra` lines are appended to the table.
fn hook(extra: &str) -> String {
    format!("[[hook]]\ntarget = \"f\"\nmode = \"pre\"\nshellcode = [0xC3]\n{extra}\n")
}

/// A `[[hook]]` where one field is replaced (or dropped with `None`).
fn hook_with(field: &str, value: Option<&str>) -> String {
    let mut text = String::from("[[hook]]\n");
    for (key, default) in [
        ("target", "\"f\""),
        ("mode", "\"pre\""),
        ("shellcode", "[0xC3]"),
    ] {
        if key == field {
            if let Some(v) = value {
                text.push_str(&format!("{key} = {v}\n"));
            }
        } else {
            text.push_str(&format!("{key} = {default}\n"));
        }
    }
    text
}

fn condition(register: &str, op: &str, value: &str) -> String {
    hook(&format!(
        "condition = {{ register = {register}, op = {op}, value = {value} }}"
    ))
}

#[test]
fn bad_configurations_are_errors_never_panics() {
    let td = test_dir();
    let input = compile_bin_flags(td.path(), "cfg_target", TARGET_SRC, &["-O0"]);

    // (name, config, a fragment the message must contain)
    let mut cases: Vec<(String, Vec<u8>, &str)> = Vec::new();
    let mut case = |name: &str, config: String, fragment: &'static str| {
        cases.push((name.to_string(), config.into_bytes(), fragment));
    };

    // Unknown keys, at every level.
    case(
        "unknown_key_in_hook",
        hook("shellcod = [0xC3]"),
        "unknown field",
    );
    case(
        "misspelt_enabled",
        hook("enable = false"),
        "unknown field `enable`",
    );
    case(
        "unknown_key_in_condition",
        hook("condition = { register = \"rdi\", op = \"eq\", value = 1, junk = 2 }"),
        "unknown field `junk`",
    );
    case(
        "condition_with_misspelt_key",
        hook("condition = { reg = \"rdi\", op = \"eq\", value = 1 }"),
        "unknown field `reg`",
    );
    case(
        "unknown_key_in_hooks_table",
        format!("[hooks]\nlibary = \"x.so\"\n{}", hook("")),
        "unknown field `libary`",
    );
    case(
        "unknown_top_level_table",
        format!("[defaults]\nmode = \"pre\"\n{}", hook("")),
        "unknown field `defaults`",
    );
    // Nothing to do.
    case("empty_file", String::new(), "no hooks");
    case("comment_only", "# nothing here\n".into(), "no hooks");
    case(
        "hooks_table_only",
        "[hooks]\nlibrary = \"x.so\"\n".into(),
        "no hooks",
    );

    // Too many.
    case(
        "far_too_many_hooks",
        (0..3000).map(|_| hook("")).collect(),
        "too many hooks",
    );

    // Empty strings.
    case("empty_target", hook_with("target", Some("\"\"")), "empty");
    case(
        "empty_handler",
        "[hooks]\nlibrary = \"x.so\"\n[[hook]]\ntarget = \"f\"\nmode = \"pre\"\nhandler = \"\"\n"
            .into(),
        "empty",
    );
    case(
        "empty_library",
        "[hooks]\nlibrary = \"\"\n[[hook]]\ntarget = \"f\"\nmode = \"pre\"\nhandler = \"h\"\n"
            .into(),
        "empty",
    );

    // Wrong types and values.
    for (name, config) in [
        ("target_int", hook_with("target", Some("5"))),
        ("target_array", hook_with("target", Some("[\"f\"]"))),
        ("target_bool", hook_with("target", Some("true"))),
        ("target_float", hook_with("target", Some("1.5"))),
        ("mode_int", hook_with("mode", Some("1"))),
        ("mode_array", hook_with("mode", Some("[\"pre\"]"))),
        ("mode_unknown", hook_with("mode", Some("\"around\""))),
        ("mode_upper", hook_with("mode", Some("\"PRE\""))),
        ("mode_missing", hook_with("mode", None)),
        ("shellcode_256", hook_with("shellcode", Some("[256]"))),
        ("shellcode_negative", hook_with("shellcode", Some("[-1]"))),
        ("shellcode_string", hook_with("shellcode", Some("\"c3\""))),
        ("shellcode_float", hook_with("shellcode", Some("[1.5]"))),
        ("shellcode_nested", hook_with("shellcode", Some("[[1]]"))),
        ("shellcode_missing", hook_with("shellcode", None)),
        ("enabled_string", hook("enabled = \"yes\"")),
        ("enabled_int", hook("enabled = 1")),
        (
            "condition_string_value",
            condition("\"rdi\"", "\"eq\"", "\"1\""),
        ),
        (
            "condition_float_value",
            condition("\"rdi\"", "\"eq\"", "1.5"),
        ),
        (
            "condition_negative_value",
            condition("\"rdi\"", "\"eq\"", "-1"),
        ),
        (
            "condition_value_2_64",
            condition("\"rdi\"", "\"eq\"", "18446744073709551616"),
        ),
        (
            "condition_unknown_op",
            condition("\"rdi\"", "\"bogus\"", "1"),
        ),
        (
            "hook_as_a_table",
            "[hook]\ntarget = \"f\"\nmode = \"pre\"\nshellcode = [0xC3]\n".into(),
        ),
        (
            "hooks_as_an_array",
            format!("[[hooks]]\nlibrary = \"x\"\n{}", hook("")),
        ),
        (
            "duplicate_key",
            "[[hook]]\ntarget = \"f\"\ntarget = \"main\"\nmode = \"pre\"\nshellcode = [0xC3]\n"
                .into(),
        ),
        (
            "deep_nesting",
            format!("a = {}{}\n{}", "[".repeat(500), "]".repeat(500), hook("")),
        ),
    ] {
        case(name, config, "failed to parse hook config");
    }

    // Odd targets and registers reach the resolver, which names what it could not find.
    for (name, config, fragment) in [
        (
            "target_nul",
            hook_with("target", Some("\"f\\u0000\"")),
            "not found",
        ),
        (
            "target_space",
            hook_with("target", Some("\" f\"")),
            "not found",
        ),
        (
            "target_negative",
            hook_with("target", Some("\"-1\"")),
            "not found",
        ),
        (
            "target_decimal",
            hook_with("target", Some("\"4198662\"")),
            "not found",
        ),
        (
            "target_hex_without_digits",
            hook_with("target", Some("\"0x\"")),
            "not found",
        ),
        (
            "target_hex_17_digits",
            hook_with("target", Some("\"0xfffffffffffffffff\"")),
            "not found",
        ),
        (
            "target_hex_zero",
            hook_with("target", Some("\"0x0\"")),
            "executable",
        ),
        (
            "target_hex_max",
            hook_with("target", Some("\"0xffffffffffffffff\"")),
            "executable",
        ),
        (
            "target_unicode",
            hook_with("target", Some("\"\u{192}\"")),
            "not found",
        ),
        (
            "target_100k_name",
            hook_with("target", Some(&format!("\"{}\"", "a".repeat(100_000)))),
            "not found",
        ),
        (
            "condition_register_rip",
            condition("\"rip\"", "\"eq\"", "1"),
            "condition register",
        ),
        (
            "condition_register_upper",
            condition("\"RDI\"", "\"eq\"", "1"),
            "condition register",
        ),
        (
            "condition_register_xmm0",
            condition("\"xmm0\"", "\"eq\"", "1"),
            "condition register",
        ),
        (
            "condition_register_empty",
            condition("\"\"", "\"eq\"", "1"),
            "condition register",
        ),
    ] {
        case(name, config, fragment);
    }

    // Binary garbage in place of text.
    cases.push((
        "binary_file".to_string(),
        (0..=255u8).collect(),
        "hook config",
    ));

    let mut failures = Vec::new();
    for (name, config, fragment) in &cases {
        let run = run_truant(td.path(), &input, config);
        if run.stderr.contains("panicked") {
            failures.push(format!("{name}: PANIC: {}", run.stderr));
        } else if run.code != Some(1) {
            failures.push(format!(
                "{name}: exit {:?}, expected a clean error (1)",
                run.code
            ));
        } else if !run.stderr.contains(fragment) {
            let first_lines: String = run.stderr.lines().take(4).collect::<Vec<_>>().join(" | ");
            failures.push(format!(
                "{name}: the message lacks {fragment:?}: {}",
                &first_lines[..first_lines.len().min(300)]
            ));
        } else if run.output.exists() {
            failures.push(format!("{name}: an output file was left behind"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{failures:#?}",
        failures.len()
    );
}

#[test]
fn valid_configurations_are_still_accepted() {
    let td = test_dir();
    let input = compile_bin_flags(td.path(), "cfg_target_ok", TARGET_SRC, &["-O0"]);
    let f_va = find_symbol_va(&input, "f").expect("f");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("plain", hook("").into_bytes()),
        ("disabled", hook("enabled = false").into_bytes()),
        (
            "two_on_one_target",
            format!("{}{}", hook(""), hook("")).into_bytes(),
        ),
        (
            "u64_max_condition",
            condition("\"rdi\"", "\"bit_set\"", "18446744073709551615").into_bytes(),
        ),
        (
            "hex_condition",
            condition("\"rdi\"", "\"gte\"", "0xFFFF_FFFF_8000_0000").into_bytes(),
        ),
        (
            "bom_and_crlf",
            format!("\u{feff}{}", hook(""))
                .replace('\n', "\r\n")
                .into_bytes(),
        ),
        (
            "address_target",
            hook_with("target", Some(&format!("\"0X{f_va:X}\""))).into_bytes(),
        ),
        (
            "all_keys",
            hook("enabled = true\ncondition = { register = \"rdi\", op = \"ne\", value = 0 }")
                .into_bytes(),
        ),
        (
            "comments",
            format!("# a comment\n{}# another\n", hook("")).into_bytes(),
        ),
        (
            "as_many_hooks_as_the_cap_allows",
            (0..hooks_cap())
                .map(|_| hook(""))
                .collect::<String>()
                .into_bytes(),
        ),
    ];
    for (name, config) in cases {
        let run = run_truant(td.path(), &input, &config);
        assert_eq!(run.code, Some(0), "{name}: {}", run.stderr);
        let out = Command::new(&run.output).output().expect("run output");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "2",
            "{name}: the hooked program must still work"
        );
    }
}

/// `MAX_HOOKS` of the library, read through its public parse check.
fn hooks_cap() -> usize {
    truant::hooks::MAX_HOOKS
}

/// `--dry-run --hooks` prints this: the hooks resolved against the real binary.
#[test]
fn the_plan_describes_the_resolved_hooks() {
    let td = test_dir();
    let input = compile_bin_flags(
        td.path(),
        "cfg_plan",
        r#"
        #include <stdio.h>
        #include <stdlib.h>
        __attribute__((noinline)) int f(int x) { return x + 1; }
        int main(void) { char *p = malloc(8); printf("%d\n", f(1)); free(p); return 0; }
        "#,
        &["-O0"],
    );
    let f_va = find_symbol_va(&input, "f").expect("f");
    let malloc_stub = find_plt_va(&input, "malloc").expect("malloc@plt");
    let hooks = write_hooks(
        td.path(),
        "plan",
        &format!(
            "[[hook]]\ntarget = \"malloc\"\nmode = \"pre\"\nshellcode = [0xC3]\n\
             [[hook]]\ntarget = \"f\"\nmode = \"pre\"\nshellcode = [0xC3]\n\
             condition = {{ register = \"rdi\", op = \"gte\", value = 65536 }}\n\
             [[hook]]\ntarget = \"0x{f_va:x}\"\nmode = \"post\"\nshellcode = [0x90, 0xC3]\n\
             enabled = false\n"
        ),
    );

    let config = truant::hooks::parse_hook_config(&hooks).expect("config");
    let data = std::fs::read(&input).unwrap();
    let ctx = truant::elf::ElfContext::parse(&data).expect("ELF");
    let resolved = truant::hooks::resolve_hooks(&config, &data, &ctx, 5).expect("resolve");
    let plan = truant::hooks::describe_hook_plan(&config, &resolved);

    for expected in [
        "hook plan: 3 hooks".to_string(),
        format!("hook[0] malloc -> 0x{malloc_stub:x}"),
        "mode: pre".to_string(),
        format!("hook[1] f -> 0x{f_va:x}"),
        "mode: post".to_string(),
        "condition: rdi gte 0x10000".to_string(),
        format!("hook[2] 0x{f_va:x} -> 0x{f_va:x}"),
        "starts disabled".to_string(),
        "displaces".to_string(),
        format!("hook[1], hook[2] share 0x{f_va:x}"),
    ] {
        assert!(plan.contains(&expected), "missing {expected:?} in:\n{plan}");
    }
}

#[test]
fn the_shellcode_array_may_be_long() {
    // Long handlers stay legal; only the number of hooks is capped.
    let td = test_dir();
    let input = compile_bin_flags(td.path(), "cfg_long", TARGET_SRC, &["-O0"]);
    let mut shellcode = vec![0x90u8; 4000];
    shellcode.push(0xC3);
    let config = format!(
        "[[hook]]\ntarget = \"f\"\nmode = \"pre\"\nshellcode = {}\n",
        toml_bytes(&shellcode)
    );
    let run = run_truant(td.path(), &input, config.as_bytes());
    assert_eq!(run.code, Some(0), "{}", run.stderr);
}
