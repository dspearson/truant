#![no_main]
use libfuzzer_sys::fuzz_target;

use std::path::PathBuf;

// The whole ELF rewrite on arbitrary bytes: parse, find the code, disassemble, plan, patch and
// check the result. It may refuse the input; it must not panic, overflow or run away.
//
// The last byte of the input also selects options, so that the fuzzer reaches the forkserver,
// the persistent-mode entry and the inline heap sanitiser as well as plain coverage.
fuzz_target!(|data: &[u8]| {
    let Some(&flags) = data.last() else {
        return;
    };
    if !data.starts_with(b"\x7fELF") {
        return;
    }
    // The entry point (e_entry) is a function-like address that exists in a real program.
    let entry = data
        .get(0x18..0x20)
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes);
    let config = truant::RewriteConfig {
        input: PathBuf::new(),
        output: PathBuf::new(),
        forkserver: flags & 1 != 0,
        dry_run: false,
        heap_san: flags & 2 != 0, // only a static ELF; anything else is refused up front
        sidecar_san: false,
        persistent_addr: if flags & 4 != 0 { entry } else { None },
        persistent_count: 1 + u32::from(flags >> 4),
        defer: flags & 8 != 0 && flags & 1 != 0 && flags & 4 != 0,
        validate: false,
        instrument_modules: None,
        patch_filter: Default::default(),
        hooks: None,
        no_coverage: flags & 0x80 != 0 && flags & 4 == 0,
    };
    let _ = truant::rewrite_bytes(data.to_vec(), &config);
});
