#![no_main]
use libfuzzer_sys::fuzz_target;

use std::path::PathBuf;

// The whole Mach-O rewrite on arbitrary bytes (see fuzz_elf_patch). Universal (fat) binaries
// are rewritten slice by slice from files, so only thin images are fed in here.
fuzz_target!(|data: &[u8]| {
    let Some(&flags) = data.last() else {
        return;
    };
    let thin = [
        &b"\xfe\xed\xfa\xce"[..],
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xcf\xfa\xed\xfe",
    ];
    if !thin.iter().any(|magic| data.starts_with(magic)) {
        return;
    }
    let config = truant::RewriteConfig {
        input: PathBuf::new(),
        output: PathBuf::new(),
        forkserver: flags & 1 != 0,
        dry_run: false,
        heap_san: false,
        sidecar_san: false,
        persistent_addr: None,
        persistent_count: 1000,
        defer: false,
        validate: false,
        instrument_modules: None,
        patch_filter: Default::default(),
        hooks: None,
        no_coverage: flags & 0x80 != 0,
    };
    let _ = truant::rewrite_bytes(data.to_vec(), &config);
});
