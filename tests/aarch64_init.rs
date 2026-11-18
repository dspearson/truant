//! The AArch64 init code (executable and shared object): finding `__AFL_SHM_ID` in
//! `/proc/self/environ`, attaching the segment, chaining to the original code.
//!
//! * `/proc/self/environ` was read once into a 4096-byte buffer, so a variable behind the
//!   first 4 KiB of environment was never seen;
//! * a variable that straddles two reads, or the end of the data, was matched against stale
//!   bytes of the buffer or missed;
//! * the shared-object init code skipped the library's original DT_INIT on the paths that
//!   find nothing to attach.
//!
//! The generated code runs in the AArch64 interpreter of `aarch64_common::emu`; the
//! environment the fake kernel serves for `/proc/self/environ` is the test's input.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::*;
use aarch64_common::*;
use truant::AArch64TrampolineGenerator;
use truant::traits::TrampolineGenerator;

const CALLER_VA: u64 = 0x40_1000;
const DT_INIT_VA: u64 = 0x40_1010;
const ENTRY_VA: u64 = 0x40_1020;
const INIT_VA: u64 = 0x50_0000;
/// The init code's data area: shm_ptr at +0, prev_loc at +8. The stubs below record what
/// they saw at +0x20 (DT_INIT ran), +0x28 (entry point ran), +0x30 (x0 at the entry
/// point) and +0x38 (sp at the entry point).
const DATA_VA: u64 = 0x4f_0000;
const MARK: u64 = 0xabcd;
/// The part of a shared object's image that is kept free for the coverage map.
const HOLE_VA: u64 = 0x52_0000;
/// The value of x0 when the executable starts (the rtld_fini pointer).
const RTLD_FINI: u64 = 0x1234_5678_9abc;

/// Three stubs, assembled with llvm-mc:
///   caller:  bl INIT_VA; exit_group(0)
///   dt_init: [DATA_VA + 0x20] = 0xabcd; ret
///   entry:   [DATA_VA + 0x28] = 0xabcd; [+0x30] = x0; [+0x38] = sp; exit_group(7)
const STUBS: &[u32] = &[
    0x9403_FC00, // bl 0x500000
    0xD280_0000, // mov x0, #0
    0xD280_0BC8, // mov x8, #94
    0xD400_0001, // svc #0
    0xD2A0_09E9, // dt_init: mov x9, #0x4f0000
    0xD295_79AA, //          mov x10, #0xabcd
    0xF900_112A, //          str x10, [x9, #0x20]
    0xD65F_03C0, //          ret
    0xD2A0_09E9, // entry:   mov x9, #0x4f0000
    0xF900_1920, //          str x0, [x9, #0x30]
    0x9100_03EB, //          mov x11, sp
    0xF900_1D2B, //          str x11, [x9, #0x38]
    0xD295_79AA, //          mov x10, #0xabcd
    0xF900_152A, //          str x10, [x9, #0x28]
    0xD280_00E0, //          mov x0, #7
    0xD280_0BC8, //          mov x8, #94
    0xD400_0001, //          svc #0
];

#[derive(Clone, Copy, Debug)]
enum Kind {
    /// The init code of an executable: it is the entry point and jumps to the original one.
    Executable,
    /// The init code of a shared object: ld.so calls it, it chains to the original DT_INIT.
    SharedObject,
}

const KINDS: [Kind; 2] = [Kind::Executable, Kind::SharedObject];

fn memory(init_code: Vec<u8>) -> Mem {
    let mut mem = Mem::default();
    mem.map(CALLER_VA, words(STUBS));
    mem.map(INIT_VA, init_code);
    mem.map_zeroed(DATA_VA, 0x1000);
    // The hole lies in the middle of what the loader mapped for the segment.
    mem.map_zeroed(HOLE_VA - 0x1000, 0x1000 + SHM_SIZE + 0x1000);
    mem
}

/// A world that runs the init code of `kind`. `environ` is what /proc/self/environ serves
/// and a read returns at most `chunk` bytes of it.
fn world(kind: Kind, environ: &[u8], chunk: usize) -> World {
    let g = AArch64TrampolineGenerator::new();
    let mut w = match kind {
        Kind::Executable => {
            let init = g
                .generate_init_code(INIT_VA, DATA_VA, ENTRY_VA, false, None)
                .unwrap();
            World::new(memory(init.code), INIT_VA, RTLD_FINI)
        }
        Kind::SharedObject => {
            let init = g
                .generate_so_init_code(INIT_VA, DATA_VA, Some(DT_INIT_VA), HOLE_VA)
                .unwrap();
            World::new(memory(init.code), CALLER_VA, 0)
        }
    };
    w.environ = environ.to_vec();
    w.environ_chunk = chunk;
    w
}

fn word(w: &World, va: u64) -> u64 {
    w.procs[0].m.mem.read_u64(va).unwrap()
}

/// Run the init code to the end and check what is the same for every environment: the
/// original code runs, the registers it depends on are intact. Returns the identifiers
/// `shmat` was called with.
fn run(kind: Kind, mut w: World) -> Vec<u64> {
    let before = w.procs[0].m.cpu.clone();
    match kind {
        Kind::Executable => {
            assert_eq!(w.run(), Outcome::Exited(7));
            assert_eq!(
                word(&w, DATA_VA + 0x28),
                MARK,
                "the original entry point ran"
            );
            assert_eq!(word(&w, DATA_VA + 0x30), RTLD_FINI, "x0 is passed on");
            assert_eq!(word(&w, DATA_VA + 0x38), before.sp, "sp is passed on");
        }
        Kind::SharedObject => {
            assert_eq!(w.run(), Outcome::Exited(0));
            assert_eq!(word(&w, DATA_VA + 0x20), MARK, "the original DT_INIT ran");
        }
    }
    let after = &w.procs[0].m.cpu;
    for r in 19..=29 {
        if matches!(kind, Kind::SharedObject) {
            assert_eq!(after.x[r], before.x[r], "{kind:?}: x{r} changed");
        }
    }
    // An executable keeps the map where the kernel attached it. A shared object maps it
    // once more inside its own image and detaches the first mapping, unless the kernel
    // refuses.
    let moved = matches!(kind, Kind::SharedObject) && !w.shmat_ids.is_empty() && !w.fail_mremap;
    let expected = if w.shmat_ids.is_empty() {
        0
    } else if moved {
        HOLE_VA
    } else {
        SHM_VA
    };
    assert_eq!(
        word(&w, DATA_VA),
        expected,
        "{kind:?}: the pointer is stored exactly when a segment was attached"
    );
    let mem = &mut w.procs[0].m.mem;
    if moved {
        assert_eq!(w.mremaps, [[SHM_VA, 0, SHM_SIZE as u64, 3, HOLE_VA]]);
        assert_eq!(w.shmdts, [SHM_VA]);
        assert!(mem.read_u8(SHM_VA).is_err(), "the first mapping is gone");
        // What the image holds around the hole is still there.
        mem.write(HOLE_VA - 1, &[1]).unwrap();
        mem.write(HOLE_VA + SHM_SIZE as u64, &[1]).unwrap();
    } else {
        assert!(w.shmdts.is_empty(), "{kind:?}: nothing is detached");
        assert_eq!(
            w.mremaps.len(),
            usize::from(expected == SHM_VA && w.fail_mremap)
        );
    }
    if expected != 0 {
        // The pointer leads to the bitmap.
        mem.write(expected + 5, &[7]).unwrap();
        mem.write(expected + SHM_SIZE as u64 - 1, &[9]).unwrap();
        let bitmap = w.shm.borrow();
        assert_eq!((bitmap[5], bitmap[SHM_SIZE - 1]), (7, 9));
    }
    w.shmat_ids
}

/// Filler: `n` bytes of environment made of whole `KEYi=value` entries.
fn filler(n: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while out.len() < n {
        out.extend_from_slice(format!("FILLER{i}=xxxxxxxxxxxxxxxxxxxx\0").as_bytes());
        i += 1;
    }
    out.truncate(n);
    out
}

fn var(id: u64) -> Vec<u8> {
    format!("__AFL_SHM_ID={id}\0").into_bytes()
}

// ---------------------------------------------------------------------------
// Shared object: DT_INIT
// ---------------------------------------------------------------------------

#[test]
fn so_init_chains_to_the_original_dt_init_without_shared_memory() {
    // Not run by a fuzzer: no __AFL_SHM_ID. The library must still initialise itself.
    let w = world(Kind::SharedObject, b"HOME=/root\0PATH=/bin\0", usize::MAX);
    assert_eq!(run(Kind::SharedObject, w), Vec::<u64>::new());
}

#[test]
fn so_init_chains_to_the_original_dt_init_with_shared_memory() {
    let w = world(
        Kind::SharedObject,
        b"HOME=/root\0__AFL_SHM_ID=77\0",
        usize::MAX,
    );
    assert_eq!(run(Kind::SharedObject, w), vec![77]);
}

#[test]
fn a_shared_object_keeps_the_first_mapping_when_the_kernel_refuses_the_second() {
    // `run` checks where the pointer leads on both paths; here the path that was refused.
    let mut w = world(
        Kind::SharedObject,
        b"HOME=/root\0__AFL_SHM_ID=77\0",
        usize::MAX,
    );
    w.fail_mremap = true;
    assert_eq!(run(Kind::SharedObject, w), vec![77]);
}

// ---------------------------------------------------------------------------
// Finding the variable
// ---------------------------------------------------------------------------

#[test]
fn variable_is_found_wherever_it_is() {
    for kind in KINDS {
        let mut cases: Vec<Vec<u8>> = Vec::new();
        for (before, after) in [(0, 0), (0, 300), (300, 0), (300, 300), (50, 5000)] {
            let mut e = filler(before);
            e.extend(var(31337));
            e.extend(filler(after));
            cases.push(e);
        }
        for environ in cases {
            let w = world(kind, &environ, usize::MAX);
            assert_eq!(
                run(kind, w),
                vec![31337],
                "{kind:?}, {} bytes",
                environ.len()
            );
        }
    }
}

#[test]
fn variable_behind_more_than_4096_bytes_is_found() {
    for kind in KINDS {
        for before in [4096, 5000, 8192, 20_000, 100_000] {
            let mut e = filler(before);
            e.extend(var(2024));
            let w = world(kind, &e, usize::MAX);
            assert_eq!(run(kind, w), vec![2024], "{kind:?}, {before} bytes before");
        }
    }
}

#[test]
fn variable_that_straddles_two_reads_is_found() {
    // Wherever the first 4096-byte read (and the next ones) end, it must not matter that
    // the variable's name or number is cut in two.
    for kind in KINDS {
        for before in (4096 - 30)..(4096 + 4) {
            let mut e = filler(before);
            e.extend(var(1234567890));
            let w = world(kind, &e, usize::MAX);
            assert_eq!(
                run(kind, w),
                vec![1234567890],
                "{kind:?}, variable starts at {before}"
            );
        }
    }
}

#[test]
fn short_reads_never_hide_the_variable() {
    // The kernel may return less than was asked for. One byte at a time is the extreme.
    for kind in KINDS {
        for chunk in [1, 2, 3, 5, 8, 12, 13, 14, 23, 24, 25, 100] {
            for (before, id) in [(0, 7), (17, 4242), (40, 1234567890)] {
                let mut e = filler(before);
                e.extend(var(id));
                e.extend(filler(30));
                let w = world(kind, &e, chunk);
                assert_eq!(
                    run(kind, w),
                    vec![id],
                    "{kind:?}, reads of {chunk} bytes, {before} bytes before"
                );
            }
        }
    }
}

#[test]
fn a_number_that_ends_the_data_is_complete() {
    // The kernel ends every entry with a NUL, but the code does not rely on it.
    for kind in KINDS {
        for chunk in [usize::MAX, 4, 1] {
            let w = world(kind, b"A=1\0__AFL_SHM_ID=4242", chunk);
            assert_eq!(run(kind, w), vec![4242], "{kind:?}, reads of {chunk} bytes");
        }
    }
}

#[test]
fn no_variable_attaches_nothing() {
    for kind in KINDS {
        for environ in [
            Vec::new(),
            b"HOME=/root\0".to_vec(),
            filler(10_000),
            b"__AFL_SHM_I=5\0_AFL_SHM_ID=5\0".to_vec(),
        ] {
            let w = world(kind, &environ, usize::MAX);
            assert_eq!(run(kind, w), Vec::<u64>::new(), "{kind:?}");
        }
    }
}

#[test]
fn the_end_of_the_data_is_not_continued_with_stale_buffer_contents() {
    // The environment ends in the middle of the name, `__AFL_SH`. The memory behind it
    // (the init code's buffer lives on the stack, which held other data before) spells the
    // rest of the name and a number. That is not part of the environment.
    for kind in KINDS {
        let mut w = world(kind, b"A=12345\0__AFL_SH", usize::MAX);
        let mut pattern = Vec::new();
        for _ in 0..1200 {
            pattern.extend_from_slice(b"M_ID=42\0");
        }
        // 8-byte aligned, below the initial stack pointer.
        let start = (STACK_TOP - 0x100 - pattern.len() as u64 - 64) & !7;
        w.procs[0].m.mem.write(start, &pattern).unwrap();
        assert_eq!(run(kind, w), Vec::<u64>::new(), "{kind:?}");
    }
}
