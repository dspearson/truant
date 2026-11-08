//! The AArch64 init code (executable and shared object): finding `__AFL_SHM_ID` in
//! `/proc/self/environ`, attaching the segment, chaining to the original code.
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
const INIT_VA: u64 = 0x50_0000;
/// The init code's data area: shm_ptr at +0, prev_loc at +8. The stubs below record that
/// they ran at +0x20 (DT_INIT) and +0x28 (entry point).
const DATA_VA: u64 = 0x4f_0000;
const MARK: u64 = 0xabcd;

/// Three stubs, assembled with llvm-mc:
///   caller:  bl INIT_VA; exit_group(0)
///   dt_init: [DATA_VA + 0x20] = 0xabcd; ret
///   entry:   [DATA_VA + 0x28] = 0xabcd; exit_group(7)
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
    0xD295_79AA, //          mov x10, #0xabcd
    0xF900_152A, //          str x10, [x9, #0x28]
    0xD280_00E0, //          mov x0, #7
    0xD280_0BC8, //          mov x8, #94
    0xD400_0001, //          svc #0
];

fn memory(init_code: Vec<u8>) -> Mem {
    let mut mem = Mem::default();
    mem.map(CALLER_VA, words(STUBS));
    mem.map(INIT_VA, init_code);
    mem.map_zeroed(DATA_VA, 0x1000);
    mem
}

/// A world that calls the shared-object init code the way ld.so does.
fn so_world(environ: &[u8], dt_init: bool) -> World {
    let g = AArch64TrampolineGenerator::new();
    let init = g
        .generate_so_init_code(INIT_VA, DATA_VA, dt_init.then_some(DT_INIT_VA))
        .unwrap();
    let mut w = World::new(memory(init.code), CALLER_VA, 0);
    w.environ = environ.to_vec();
    w
}

fn word(w: &World, va: u64) -> u64 {
    w.procs[0].m.mem.read_u64(va).unwrap()
}

#[test]
fn so_init_chains_to_the_original_dt_init_without_shared_memory() {
    // Not run by a fuzzer: no __AFL_SHM_ID. The library must still initialise itself.
    let mut w = so_world(b"HOME=/root\0PATH=/bin\0", true);
    assert_eq!(w.run(), Outcome::Exited(0));
    assert_eq!(
        word(&w, DATA_VA + 0x20),
        MARK,
        "the original DT_INIT did not run"
    );
    assert_eq!(word(&w, DATA_VA), 0, "no segment was attached");
}

#[test]
fn so_init_chains_to_the_original_dt_init_with_shared_memory() {
    let mut w = so_world(b"HOME=/root\0__AFL_SHM_ID=77\0", true);
    assert_eq!(w.run(), Outcome::Exited(0));
    assert_eq!(
        word(&w, DATA_VA + 0x20),
        MARK,
        "the original DT_INIT did not run"
    );
    assert_eq!(word(&w, DATA_VA), SHM_VA, "the segment is attached");
    assert_eq!(w.shmat_ids, vec![77]);
}

#[test]
fn so_init_returns_with_the_callee_saved_registers_intact() {
    let mut w = so_world(b"A=1\0__AFL_SHM_ID=5\0", false);
    let before = w.procs[0].m.cpu.clone();
    // Stop at the exit_group that follows the call.
    assert_eq!(w.run(), Outcome::Exited(0));
    let after = &w.procs[0].m.cpu;
    for r in 19..=29 {
        assert_eq!(after.x[r], before.x[r], "x{r} changed");
    }
    assert_eq!(after.sp, before.sp);
}
