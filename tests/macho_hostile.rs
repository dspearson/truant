//! Hostile Mach-O headers: input-controlled data must never panic or exhaust memory.
//!
//! Every length, offset and count in a Mach-O header comes from the file. These tests damage
//! synthetic files the way a fuzzer would (the auditor's `fuzz1.py` and `fuzz2.py`, ported to
//! run in-process and deterministically) and require that `truant::rewrite` returns, with
//! `Ok` or `Err`, and never panics. Overflow checks are on in test builds, so an unchecked
//! `a + b` on a header field is caught here even though it would merely wrap in release.
//!
//! A rewrite that succeeds on a file that was valid to begin with must still produce a valid
//! file.

mod common;

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Once;

use common::*;
use truant::{RewriteConfig, rewrite};

/// Small deterministic generator (xorshift64*), so a failure can be replayed from its seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

const INTERESTING32: [u32; 18] = [
    0,
    1,
    2,
    3,
    7,
    8,
    0x10,
    0x48,
    0xFFFF,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFF8,
    0xFFFF_FFFF,
    0x1000,
    0x4000,
    0xFFFF_FF00,
    0x20,
    0x4C,
];

const INTERESTING64: [u64; 21] = [
    0,
    1,
    0x7FFF_FFFF_FFFF_FFFF,
    0x8000_0000_0000_0000,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FF00,
    0xFFFF_FFFF_FFFF_F000,
    0x1_0000_0000,
    0xFFFF_FFFF,
    0x1000,
    0xFFFF_FFFF_F000_0000,
    0x1_0000_0FFF,
    0x2_0000_0000,
    0x10,
    // Around the top of the user address space, and around 2 GiB and 4 GiB, where a
    // 32-bit displacement stops reaching.
    0x7FFF_FFFF_F000,
    0x7FFF_FFFF_FFFF,
    0x8000_0000_0000,
    0x8000_0000,
    0x7FFF_F000,
    0xFFFF_F000,
    0x1_0000_1000,
];

/// The files to damage.
fn bases() -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut add = |name: &str, b: MachoBuilder| {
        let va = b.text_va();
        let built = b.symbol("_main", va).symbol("_helper", va + 0x40).build();
        out.push((name.to_string(), built.bytes));
    };
    add("x86_64 exe", MachoBuilder::exe_x86_64());
    add("x86_64 dylib", MachoBuilder::dylib_x86_64());
    add(
        "x86_64 chained",
        MachoBuilder::exe_x86_64().with_data().chained(),
    );
    add("x86_64 unixthread", MachoBuilder::exe_x86_64().unixthread());
    if cfg!(feature = "aarch64") {
        add("arm64 exe", MachoBuilder::exe_arm64());
        add("arm64 dylib", MachoBuilder::dylib_arm64());
        add(
            "arm64 chained",
            MachoBuilder::exe_arm64().with_data().chained(),
        );
        add("arm64 unixthread", MachoBuilder::exe_arm64().unixthread());
    }
    let mut b = MachoBuilder::dylib_x86_64().with_data().chained();
    b.data_sections = vec![DataSection {
        name: "__mod_init_func".into(),
        segname: "__DATA".into(),
        flags: 0x9,
        content: (b.base + 0x4c0).to_le_bytes().to_vec(),
    }];
    b.fixups.data_segment = Some((1, 0));
    add("x86_64 dylib with init and chained fixups", b);
    out
}

thread_local! {
    /// True while this thread is inside `guarded`.
    static RECORDING: Cell<bool> = const { Cell::new(false) };
    /// Where the last panic on this thread happened, as "file:line: message".
    static LAST_PANIC: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Install, once for the process, a panic hook that records the location of panics raised
/// inside `guarded` and leaves every other panic to the hook that was there before. The
/// hook is never replaced again, so tests running in parallel do not disturb each other.
fn install_recording_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !RECORDING.with(Cell::get) {
                previous(info);
                return;
            }
            let loc = info
                .location()
                .map(|l| format!("{}:{}", l.file(), l.line()))
                .unwrap_or_default();
            let msg = info
                .payload()
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| info.payload().downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            LAST_PANIC.with(|last| *last.borrow_mut() = Some(format!("{loc}: {msg}")));
        }));
    });
}

/// Run `f`; a panic comes back as "file:line: message".
fn guarded<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    install_recording_hook();
    RECORDING.with(|r| r.set(true));
    let result = catch_unwind(AssertUnwindSafe(f));
    RECORDING.with(|r| r.set(false));
    result.map_err(|_| {
        LAST_PANIC
            .with(|last| last.borrow_mut().take())
            .unwrap_or_else(|| "panic".into())
    })
}

struct Harness {
    /// Names the files in which inputs that fail are kept, so that they can be replayed.
    tag: &'static str,
    dir: tempfile::TempDir,
    seen: BTreeMap<String, (String, PathBuf)>,
    runs: usize,
    /// Rewrites that returned an error, and rewrites that produced a file.
    rejected: usize,
    accepted: usize,
    /// Outputs of valid inputs that were inspected.
    inspected: usize,
}

impl Harness {
    fn new(tag: &'static str) -> Self {
        Harness {
            tag,
            dir: test_dir(),
            seen: BTreeMap::new(),
            runs: 0,
            rejected: 0,
            accepted: 0,
            inspected: 0,
        }
    }

    /// Keep `bytes` where a failing run can be replayed from; returns the path.
    fn keep(&self, bytes: &[u8]) -> PathBuf {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "macho_hostile_{}_{}.bin",
            self.tag,
            self.seen.len()
        ));
        let _ = std::fs::write(&path, bytes);
        path
    }

    /// Rewrite `bytes` under several settings. A panic is recorded under its location; a
    /// valid input that is rewritten successfully must yield a valid output.
    fn rewrite_all(&mut self, what: &str, bytes: &[u8]) {
        let input = self.dir.path().join("in");
        let output = self.dir.path().join("out");
        std::fs::write(&input, bytes).unwrap();
        // The inspector is best effort on hostile files: if it cannot judge, the file is not valid.
        let input_was_valid = guarded(|| check_structure(bytes)).is_ok_and(|bad| bad.is_empty());
        let hooks = write_hooks(
            self.dir.path(),
            "hooks",
            "[[hook]]\ntarget = \"_main\"\nmode = \"pre\"\nshellcode = [0x90, 0xC3]\n",
        );

        for mode in 0..6 {
            let _ = std::fs::remove_file(&output);
            let mut cfg: RewriteConfig = coverage_config(&input, &output);
            match mode {
                0 => {}
                1 => cfg.no_coverage = true,
                2 => cfg.dry_run = true,
                3 => {
                    // The forkserver is deferred to the persistent function.
                    cfg.forkserver = true;
                    cfg.persistent_addr = Some(MachoBuilder::exe_x86_64().text_va());
                    cfg.persistent_count = 100;
                    cfg.defer = true;
                }
                4 => cfg.hooks = Some(hooks.clone()),
                _ => cfg.instrument_modules = Some(vec!["_main".to_string()]),
            }
            self.runs += 1;
            match guarded(|| rewrite(&cfg)) {
                Err(location) => {
                    let key = location.split(": ").next().unwrap_or(&location).to_string();
                    if !self.seen.contains_key(&key) {
                        // Keep the first input that reaches each panic, for replay.
                        let keep = self.keep(bytes);
                        self.seen
                            .insert(key, (format!("{location} [{what}, mode {mode}]"), keep));
                    }
                }
                // The output of a rewrite that writes one (all but the dry run).
                Ok(Ok(_)) if input_was_valid && mode != 2 => {
                    self.accepted += 1;
                    self.inspected += 1;
                    let out = std::fs::read(&output).unwrap();
                    let problems = guarded(|| check_structure(&out))
                        .unwrap_or_else(|at| vec![format!("the inspector panicked: {at}")]);
                    if !problems.is_empty() {
                        // One entry per kind of problem, not per input.
                        let shape: String = problems[0]
                            .chars()
                            .map(|c| if c.is_ascii_digit() { '#' } else { c })
                            .collect();
                        let key = format!("invalid output of a valid input: {shape}");
                        if !self.seen.contains_key(&key) {
                            let keep = self.keep(bytes);
                            self.seen.insert(
                                key,
                                (format!("invalid output [{what}]: {problems:?}"), keep),
                            );
                        }
                    }
                }
                Ok(Ok(_)) => self.accepted += 1,
                Ok(Err(_)) => self.rejected += 1,
            }
        }
    }

    fn finish(self) {
        eprintln!(
            "{}: {} rewrites, {} accepted, {} rejected, {} valid inputs inspected",
            self.tag, self.runs, self.accepted, self.rejected, self.inspected
        );
        if self.seen.is_empty() {
            return;
        }
        let mut report = format!("{} rewrites; distinct failures:\n", self.runs);
        for (what, keep) in self.seen.values() {
            report.push_str(&format!("  {what}  (input kept at {})\n", keep.display()));
        }
        panic!("{report}");
    }
}

/// Offsets of the fixed-position fields in the header and load commands of a built file,
/// as (name, offset, width in bytes).
fn header_fields(bytes: &[u8]) -> Vec<(String, usize, usize)> {
    let mut fields = vec![
        ("ncmds".to_string(), 16, 4),
        ("sizeofcmds".to_string(), 20, 4),
        ("filetype".to_string(), 12, 4),
        ("cputype".to_string(), 4, 4),
        ("flags".to_string(), 24, 4),
    ];
    let parsed = Parsed::parse(bytes).unwrap();
    for (i, l) in parsed.lcs.iter().enumerate() {
        fields.push((format!("lc{i}.cmd"), l.off, 4));
        fields.push((format!("lc{i}.cmdsize"), l.off + 4, 4));
        match l.cmd {
            lc::SEGMENT_64 => {
                for (n, o, w) in [
                    ("vmaddr", 24, 8),
                    ("vmsize", 32, 8),
                    ("fileoff", 40, 8),
                    ("filesize", 48, 8),
                    ("nsects", 64, 4),
                ] {
                    fields.push((format!("lc{i}.{n}"), l.off + o, w));
                }
                let nsects = rd_u32(bytes, l.off + 64).min(4) as usize;
                for s in 0..nsects {
                    let so = l.off + 72 + s * 80;
                    for (n, o, w) in [("addr", 32, 8), ("size", 40, 8), ("offset", 48, 4)] {
                        fields.push((format!("lc{i}.sect{s}.{n}"), so + o, w));
                    }
                }
            }
            lc::MAIN => fields.push((format!("lc{i}.entryoff"), l.off + 8, 8)),
            lc::SYMTAB => {
                for (n, o) in [
                    ("symoff", 8),
                    ("nsyms", 12),
                    ("stroff", 16),
                    ("strsize", 20),
                ] {
                    fields.push((format!("lc{i}.{n}"), l.off + o, 4));
                }
            }
            lc::LOAD_DYLIB | lc::ID_DYLIB => fields.push((format!("lc{i}.nameoff"), l.off + 8, 4)),
            lc::UNIXTHREAD => {
                fields.push((format!("lc{i}.flavor"), l.off + 8, 4));
                fields.push((
                    format!("lc{i}.pc"),
                    l.off + if l.size > 200 { 272 } else { 144 },
                    8,
                ));
            }
            c if lc::LINKEDIT_DATA.contains(&c) => {
                fields.push((format!("lc{i}.dataoff"), l.off + 8, 4));
                fields.push((format!("lc{i}.datasize"), l.off + 12, 4));
            }
            _ => {}
        }
    }
    // The chained fixups header and the first start-in-segment record.
    if let Some(&(off, _)) = chained_blob_of(bytes).get("chained_fixups") {
        for (n, o) in [
            ("version", 0),
            ("starts_offset", 4),
            ("imports_offset", 8),
            ("symbols_offset", 12),
            ("imports_count", 16),
            ("imports_format", 20),
            ("symbols_format", 24),
            ("seg_count", 32),
            ("seg0_offset", 36),
            ("seg1_offset", 40),
            ("seg2_offset", 44),
        ] {
            fields.push((format!("fixups.{n}"), off + o, 4));
        }
    }
    fields
}

#[test]
fn every_header_field_set_to_every_interesting_value() {
    let mut h = Harness::new("fields");
    for (name, bytes) in bases() {
        for (field, off, width) in header_fields(&bytes) {
            let values: Vec<u64> = if width == 8 {
                INTERESTING64.to_vec()
            } else {
                INTERESTING32.iter().map(|&v| u64::from(v)).collect()
            };
            for v in values {
                let mut b = bytes.clone();
                if off + width > b.len() {
                    continue;
                }
                b[off..off + width].copy_from_slice(&v.to_le_bytes()[..width]);
                h.rewrite_all(&format!("{name}: {field} = 0x{v:x}"), &b);
            }
        }
    }
    h.finish();
}

/// The chained fixups blob of a file, found through its load command.
fn chained_blob_of(bytes: &[u8]) -> BTreeMap<&'static str, (usize, usize)> {
    let mut m = BTreeMap::new();
    if let Ok(p) = Parsed::parse(bytes)
        && let Some((off, size)) = p.linkedit_data(bytes, lc::DYLD_CHAINED_FIXUPS)
    {
        m.insert("chained_fixups", (off, size));
    }
    m
}

#[test]
fn random_damage_to_the_header_and_the_linkedit_data() {
    let mut h = Harness::new("random");
    let bases = bases();
    let mut rng = Rng(0x7472_7561_6E74);
    for _ in 0..4000 {
        let (name, base) = rng.pick(&bases).clone();
        let mut b = base;
        let lc_end = Parsed::parse(&b).map_or(b.len(), |p| p.walk_end);
        let mut what = vec![name];
        for _ in 0..1 + rng.below(3) {
            // Most of the damage goes to the load commands, some to the data behind them.
            let limit = if rng.below(100) < 80 { lc_end } else { b.len() };
            let width = *rng.pick(&[1usize, 2, 4, 4, 8]);
            let mut off = rng.below(limit.max(1));
            off -= off % width.min(4);
            if off + width > b.len() {
                continue;
            }
            let v: u64 = match width {
                8 => *rng.pick(&INTERESTING64),
                4 => u64::from(*rng.pick(&INTERESTING32)),
                _ => rng.next() & ((1u64 << (8 * width)) - 1),
            };
            b[off..off + width].copy_from_slice(&v.to_le_bytes()[..width]);
            what.push(format!("{off:#x}:{width}={v:#x}"));
        }
        if rng.below(100) < 5 {
            let cut = 32 + rng.below(b.len() - 32);
            b.truncate(cut);
            what.push(format!("truncate {cut}"));
        }
        h.rewrite_all(&what.join(" "), &b);
    }
    h.finish();
}

#[test]
fn files_cut_short_anywhere() {
    let mut h = Harness::new("cut");
    for (name, bytes) in bases() {
        let lc_end = Parsed::parse(&bytes).map_or(bytes.len(), |p| p.walk_end);
        // Every word of the header, then steps through the rest of the file.
        let cuts = (0..lc_end + 16)
            .step_by(4)
            .chain((lc_end + 16..bytes.len()).step_by(61));
        for cut in cuts {
            h.rewrite_all(&format!("{name}: cut at {cut}"), &bytes[..cut]);
        }
    }
    h.finish();
}

/// Rewrite `bytes` with coverage instrumentation; the output, or the error text.
fn rewrite_bytes(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, bytes).unwrap();
    match rewrite(&coverage_config(&input, &output)) {
        Ok(_) => Ok(std::fs::read(&output).unwrap()),
        Err(e) => Err(format!("{e:#}")),
    }
}

#[test]
fn the_undamaged_files_are_rewritten_into_valid_files() {
    // Without this the damage tests could pass by rejecting everything.
    for (name, bytes) in bases() {
        assert!(check_structure(&bytes).is_empty(), "{name}: bad base file");
        let out = rewrite_bytes(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{name}: {problems:?}");
    }
}

/// A command the rewrite does not know is passed over, however its `cmd` field reads. The
/// walks of the command list used to stop at a zero `cmd`, which dropped every command
/// behind it when the new segment was inserted.
/// Mach-O is also the format of object files, core dumps, debug symbol files and kernel
/// extensions. An object file used to be refused for a segment it lacks, and a kernel
/// extension, which lacks nothing a library has, was rewritten like one.
#[test]
fn a_file_that_does_not_run_in_a_process_is_refused_with_what_it_is() {
    /// Offset of the file type in the header.
    const FILETYPE: usize = 12;
    for (name, base) in bases() {
        for (filetype, kind) in [
            (1u32, "an object file"),
            (4, "a core dump"),
            (5, "a firmware image"),
            (7, "a dynamic linker"),
            (9, "a library stub"),
            (10, "a file of debug symbols"),
            (11, "a kernel extension"),
            (12, "a kernel collection"),
            (77, "neither a program nor a library"),
        ] {
            let mut bytes = base.clone();
            bytes[FILETYPE..FILETYPE + 4].copy_from_slice(&filetype.to_le_bytes());
            let message = rewrite_bytes(&bytes).expect_err("not a program or a library");
            assert!(
                message.contains(kind) && message.contains("runs in a process"),
                "{name}, file type {filetype}: {message}"
            );
        }
    }
}

/// The runtime of .NET copies parts of its code to other places when it starts, and a
/// rewritten one does not start (`dotnet_runtime_e2e` tells the story). The parts are
/// recognised in an ELF file for x86-64 only; here the file is refused, by the entry
/// point that tells what it is.
#[test]
fn the_runtime_of_dotnet_is_refused_with_the_reason() {
    // The library by the function a host starts it with, and a program with the runtime
    // linked into it (a single-file application) by the data a debugger finds it by.
    for (name, b, symbol) in [
        (
            "x86_64 dylib",
            MachoBuilder::dylib_x86_64(),
            "_coreclr_initialize",
        ),
        (
            "arm64 dylib",
            MachoBuilder::dylib_arm64(),
            "_coreclr_initialize",
        ),
        ("x86_64 exe", MachoBuilder::exe_x86_64(), "_g_dacTable"),
        (
            "arm64 exe",
            MachoBuilder::exe_arm64(),
            "_DotNetRuntimeContractDescriptor",
        ),
        (
            "x86_64 exe",
            MachoBuilder::exe_x86_64(),
            "_DotNetRuntimeInfo",
        ),
    ] {
        let va = b.text_va();
        let built = b.symbol("_main", va).symbol(symbol, va + 0x40).build();
        let message = rewrite_bytes(&built.bytes).expect_err("the runtime of .NET");
        assert!(
            message.contains("runtime of .NET") && message.contains("would not start"),
            "{name}, {symbol}: {message}"
        );
    }
    // A library that only has a name like it is rewritten.
    let b = MachoBuilder::dylib_x86_64();
    let va = b.text_va();
    let built = b.symbol("_coreclr_initialize_later", va).build();
    rewrite_bytes(&built.bytes).expect("a library with another name");
}

#[test]
fn an_unknown_load_command_does_not_cut_the_command_list_short() {
    // The commands the rewrite may drop: the signature always, the others to make room.
    const DROPPABLE: [u32; 5] = [
        lc::CODE_SIGNATURE,
        lc::UUID,
        lc::SOURCE_VERSION,
        lc::DATA_IN_CODE,
        lc::FUNCTION_STARTS,
    ];
    let mut compared = 0;
    for (name, bytes) in bases() {
        let parsed = Parsed::parse(&bytes).unwrap();
        for (index, victim) in parsed.lcs.iter().enumerate() {
            // The segments and the entry point are looked up by what they are.
            if matches!(victim.cmd, lc::SEGMENT_64 | lc::MAIN | lc::UNIXTHREAD) {
                continue;
            }
            for unknown in [0u32, 0x7FFF_FFF0] {
                let mut damaged = bytes.clone();
                damaged[victim.off..victim.off + 4].copy_from_slice(&unknown.to_le_bytes());
                let out = rewrite_bytes(&damaged).unwrap_or_else(|e| {
                    panic!("{name}: command {index} set to 0x{unknown:x}: {e}")
                });
                let before: Vec<(u32, usize)> = Parsed::parse(&damaged)
                    .unwrap()
                    .lcs
                    .iter()
                    .map(|l| (l.cmd, l.size))
                    .filter(|(cmd, _)| !DROPPABLE.contains(cmd))
                    .collect();
                let after: Vec<(u32, usize)> = Parsed::parse(&out)
                    .unwrap()
                    .lcs
                    .iter()
                    .map(|l| (l.cmd, l.size))
                    .collect();
                // Every command that stays is still there, in order, among the new ones.
                let mut rest = after.iter();
                for kept in &before {
                    assert!(
                        rest.any(|c| c == kept),
                        "{name}: command {index} set to 0x{unknown:x}: {kept:?} is missing or out of order in {after:?}"
                    );
                }
                compared += 1;
            }
        }
    }
    assert!(compared > 20, "only {compared} files were compared");
}
