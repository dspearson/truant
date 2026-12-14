#![no_main]
use libfuzzer_sys::fuzz_target;

use std::path::PathBuf;

// The whole PE rewrite on arbitrary bytes (see fuzz_elf_patch). The last byte of the input
// also selects options. PE has no forkserver-less persistent mode worth fuzzing separately,
// and the sanitiser DLLs are files, which rewrite_bytes refuses.
fuzz_target!(|data: &[u8]| {
    let Some(&flags) = data.last() else {
        return;
    };
    if !data.starts_with(b"MZ") {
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
