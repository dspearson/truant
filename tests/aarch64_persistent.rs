//! Persistent mode on AArch64: the wrapper and the forkserver code around it.
//!
//! * the wrapper reached its data area with `ADR` (+-1 MiB), so a binary with more than that
//!   much instrumentation could not be wrapped at all;
//! * with `--no-defer` the forkserver in the init code waited for the child with
//!   `wait4(.., 0)`, which never returns for a child that stopped itself between iterations;
//! * the stack pointer was "saved" with `mov x10, sp`, which on AArch64 copies the zero
//!   register, and "restored" with `mov sp, x10`, which writes the zero register;
//! * a displaced instruction that could not be relocated was copied unchanged;
//! * the results of `read` (control pipe closed) and `clone` (fork failed) were not looked at.
//!
//! Static-only as far as real hardware goes: the generated code runs in the AArch64
//! interpreter of `aarch64_common::emu`, around a fake kernel that implements the system
//! calls the forkserver uses.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::*;
use aarch64_common::target::*;
use aarch64_common::*;
use truant::arch::aarch64::generate_persistent_wrapper_aarch64;
use truant::trampoline::PersistentWrapperParams;

/// The target with `f` wrapped for persistent mode, rewritten.
fn persistent(elf: &[u8], defer: bool, count: u32) -> Vec<u8> {
    rewrite_bytes(elf, |c| {
        c.forkserver = true;
        c.persistent_addr = Some(FUNC);
        c.persistent_count = count;
        c.defer = defer;
    })
    .expect("rewrite")
    .1
}

fn state_of(f: &Fuzzer, pid: u64) -> PState {
    f.world.proc(pid).state
}

const STOPPED: PState = PState::Stopped { reported: true };

// ---------------------------------------------------------------------------
// ADR -> ADRP + ADD
// ---------------------------------------------------------------------------

#[test]
fn wrapper_reaches_its_data_when_the_segment_is_larger_than_1_mib() {
    // 12,000 one-block functions make about 1.5 MiB of trampolines; the wrapper comes after
    // them and the persistent data before them.
    let out = persistent(&target_elf(12_000), true, 2);
    // The added segment is the one at the highest address.
    let (va, _, size, _) = load_segments(&out).into_iter().max_by_key(|s| s.0).unwrap();
    assert!(va > DATA_VA);
    assert!(
        size > 0x10_0000 + 0x1000,
        "the added segment is only {size:#x} bytes"
    );

    let mut fz = Fuzzer::new(&out);
    fz.handshake();
    let e = fz.exec();
    assert_eq!(e.outcome, Outcome::WantsInput, "{e:?}");
    assert_eq!((e.pid(), e.status()), (101, 0));
    assert_eq!(
        state_of(&fz, 101),
        STOPPED,
        "the child stops after its first iteration"
    );
    assert_eq!(records(&fz.world, 101).len(), 1);
    let e = fz.exec();
    assert_eq!((e.pid(), e.status()), (101, 0));
    assert_eq!(records(&fz.world, 101).len(), 2, "the second iteration ran");
}

// ---------------------------------------------------------------------------
// --no-defer: the forkserver in the init code
// ---------------------------------------------------------------------------

#[test]
fn init_code_forkserver_drives_a_persistent_child() {
    let out = persistent(&target_elf(0), false, 3);
    let mut fz = Fuzzer::new(&out);
    fz.handshake();
    // The first two iterations end with the child stopping itself. The forkserver has to
    // notice that (wait4 with WUNTRACED) and report the iteration as finished.
    for i in 1..=2 {
        let e = fz.exec();
        assert_eq!(e.outcome, Outcome::WantsInput, "iteration {i}: {e:?}");
        assert_eq!((e.pid(), e.status()), (101, 0), "iteration {i}");
        assert_eq!(state_of(&fz, 101), STOPPED, "iteration {i}");
    }
    // The third is the last one of this process: it exits, and that is what is reported.
    let e = fz.exec();
    assert_eq!(e.outcome, Outcome::WantsInput, "{e:?}");
    assert_eq!((e.pid(), e.status()), (101, 0));
    assert_eq!(state_of(&fz, 101), PState::Reaped);
    // The next test case is a new process.
    let e = fz.exec();
    assert_eq!(e.outcome, Outcome::WantsInput, "{e:?}");
    assert_eq!((e.pid(), e.status()), (102, 0));
    assert_eq!(state_of(&fz, 102), STOPPED);
    // All three runs of the first process saw the same call.
    assert_eq!(records(&fz.world, 101).len(), 3);
}

// ---------------------------------------------------------------------------
// The stack pointer
// ---------------------------------------------------------------------------

#[test]
fn stack_pointer_is_the_same_at_every_iteration() {
    // `f` leaves 32 bytes on the stack when it returns. The wrapper has to put the stack
    // pointer back for the next iteration.
    let out = persistent(&target_elf(0), true, 4);
    let mut fz = Fuzzer::new(&out);
    fz.handshake();
    for _ in 0..3 {
        let e = fz.exec();
        assert_eq!((e.pid(), e.status()), (101, 0), "{e:?}");
    }
    let log = records(&fz.world, 101);
    assert_eq!(log.len(), 3);
    assert_eq!(log[1].sp, log[0].sp, "second iteration: {log:#x?}");
    assert_eq!(log[2].sp, log[0].sp, "third iteration: {log:#x?}");
}

// ---------------------------------------------------------------------------
// A displaced instruction that cannot be relocated
// ---------------------------------------------------------------------------

#[test]
fn wrapper_refuses_an_entry_it_cannot_relocate() {
    // `adr x0, +0x20` at 0x401000 cannot be moved 4 MiB away: ADR reaches +-1 MiB. Copying
    // it unchanged would make the function compute a different address.
    let adr_x0: u32 = 0x1000_0100;
    let params = PersistentWrapperParams {
        wrapper_va: 0x80_0000,
        persistent_data_va: 0x7f_0000,
        data_va: 0x7e_0000,
        persistent_addr: 0x40_1000,
        displaced_bytes: &adr_x0.to_le_bytes(),
        displaced_len: 4,
        persistent_count: 3,
        include_forkserver: false,
    };
    let err = generate_persistent_wrapper_aarch64(&params).expect_err("must not copy the ADR");
    let message = format!("{err:#}");
    assert!(
        message.contains("relocat") && message.contains("0x401000"),
        "unhelpful error: {message}"
    );
}

// ---------------------------------------------------------------------------
// read and clone results
// ---------------------------------------------------------------------------

#[test]
fn deferred_forkserver_exits_when_the_control_pipe_closes() {
    let out = persistent(&target_elf(0), true, 3);
    let mut fz = Fuzzer::new(&out);
    fz.handshake();
    fz.world.ctrl_closed = true;
    assert_eq!(fz.world.run(), Outcome::Exited(0));
    assert!(
        fz.world.take_status_words().is_empty(),
        "nothing is reported"
    );
}

#[test]
fn init_code_forkserver_exits_when_the_control_pipe_closes() {
    let out = persistent(&target_elf(0), false, 3);
    let mut fz = Fuzzer::new(&out);
    fz.handshake();
    fz.world.ctrl_closed = true;
    assert_eq!(fz.world.run(), Outcome::Exited(0));
}

#[test]
fn deferred_forkserver_exits_when_fork_fails() {
    let out = persistent(&target_elf(0), true, 3);
    let mut fz = Fuzzer::new(&out);
    fz.handshake();
    fz.world.fail_clone = true;
    let e = fz.exec();
    assert_eq!(e.outcome, Outcome::Exited(1), "{e:?}");
    assert!(
        e.words.is_empty(),
        "a failed fork is not a child pid: {e:?}"
    );
}

#[test]
fn init_code_forkserver_exits_when_fork_fails() {
    let out = persistent(&target_elf(0), false, 3);
    let mut fz = Fuzzer::new(&out);
    fz.handshake();
    fz.world.fail_clone = true;
    let e = fz.exec();
    assert_eq!(e.outcome, Outcome::Exited(1), "{e:?}");
    assert!(
        e.words.is_empty(),
        "a failed fork is not a child pid: {e:?}"
    );
}
