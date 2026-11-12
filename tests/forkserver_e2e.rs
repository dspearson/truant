//! The forkserver that the rewrite puts at the entry point, driven the way afl-fuzz drives
//! it (see `common::afl`).

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use std::io::{Read, Seek, SeekFrom};
use std::process::Command;

use common::*;

const TARGET: &str = include_str!("fixtures/forkserver_target.c");

#[test]
fn the_forkserver_exits_when_the_fuzzer_hangs_up() {
    if !require_tools(&["gcc"]) {
        return;
    }
    // When afl-fuzz is done it closes the control pipe. The forkserver used to treat that
    // like "no forkserver" and ran the target itself, once more, in the forkserver process.
    for link in ["-pie", "-no-pie"] {
        let dir = test_dir();
        let original = compile_bin_flags(dir.path(), "target", TARGET, &["-O1", link]);
        let rewritten = dir.path().join("target.rewritten");
        let mut config = coverage_config(&original, &rewritten);
        config.forkserver = true;
        truant::rewrite(&config).expect("rewrite failed");

        let mut out = tempfile::tempfile().unwrap();
        let mut server =
            ForkServer::start(Command::new(&rewritten), Some(out.try_clone().unwrap()));
        for _ in 0..3 {
            assert_eq!(server.run(b"").exit_code(), Some(0), "{link}");
        }
        let status = server.hang_up();
        assert!(status.success(), "{link}: forkserver ended with {status:?}");

        out.seek(SeekFrom::Start(0)).unwrap();
        let mut text = String::new();
        out.read_to_string(&mut text).unwrap();
        assert_eq!(
            text,
            "run\n".repeat(3),
            "{link}: only the three children may have run the program"
        );
    }
}
