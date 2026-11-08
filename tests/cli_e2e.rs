//! The command line: what it prints and which exit status it ends with.

mod common;

use std::process::Command;

use common::*;

fn truant() -> Command {
    Command::new(env!("CARGO_BIN_EXE_truant"))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn info_describes_a_binary() {
    let out = truant().args(["/usr/bin/true", "--info"]).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Format:       ELF"), "{text}");
    assert!(text.contains("Architecture: x86_64"), "{text}");
    assert!(text.contains("/usr/bin/true"), "{text}");
}

#[test]
fn info_on_something_that_is_not_a_binary_fails_with_a_message() {
    // It used to print the Debug form of an `Err` and exit 0.
    let dir = test_dir();
    let text = dir.path().join("hello.txt");
    std::fs::write(&text, "hello, this is not a program\n").unwrap();
    let truncated = dir.path().join("truncated");
    std::fs::write(&truncated, b"\x7fELF").unwrap();
    let missing = dir.path().join("missing");

    for (path, mentions) in [
        (&text, "not a binary"),
        (&truncated, "architecture"),
        (&missing, "failed to read"),
    ] {
        let out = truant().arg(path).arg("--info").output().unwrap();
        assert!(
            !out.status.success(),
            "{}: exit status {:?}",
            path.display(),
            out.status
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(mentions) && stderr.contains(&path.display().to_string()),
            "{}: {stderr}",
            path.display()
        );
        assert!(
            !String::from_utf8_lossy(&out.stdout).contains("Format:"),
            "nothing may be reported for {}",
            path.display()
        );
    }
}

/// Log lines go to stderr. They used to carry ANSI escape sequences even when stderr was a
/// pipe or a file, which is what scripts and CI logs see.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn log_lines_are_plain_text_when_stderr_is_not_a_terminal() {
    for no_color in [None, Some("1")] {
        let mut command = truant();
        command.args(["/usr/bin/true", "--dry-run"]);
        if let Some(value) = no_color {
            command.env("NO_COLOR", value);
        } else {
            command.env_remove("NO_COLOR");
        }
        let out = command.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("INFO"), "expected log lines: {stderr}");
        assert!(
            !stderr.contains('\x1b'),
            "NO_COLOR={no_color:?}: escape sequences in redirected stderr: {stderr:?}"
        );
    }
}
