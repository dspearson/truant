//! Persistent mode on AArch64 does what the x86-64 ELF wrapper does (item F9):
//!
//! * the function gets x8, the register a caller passes the address of a large result in,
//!   the way its caller set it, in every iteration (the x86-64 wrapper puts back every
//!   general-purpose register).
//!
//! Static-only as far as real hardware goes: the generated code runs in the AArch64
//! interpreter of `aarch64_common::emu`, around a fake kernel that implements the system
//! calls the forkserver uses, and is decoded with capstone.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::*;
use aarch64_common::target::*;
use aarch64_common::*;
use truant::arch::aarch64::generate_persistent_wrapper_aarch64;
use truant::trampoline::PersistentWrapperParams;

/// The target with `f` wrapped for persistent mode, rewritten.
fn persistent(elf: &[u8], forkserver: bool, defer: bool, count: u32) -> Vec<u8> {
    rewrite_bytes(elf, |c| {
        c.forkserver = forkserver;
        c.persistent_addr = Some(FUNC);
        c.persistent_count = count;
        c.defer = defer;
    })
    .expect("rewrite")
    .1
}

const STOPPED: PState = PState::Stopped { reported: true };

/// The two places the forkserver can be: in the wrapper (deferred) and in the init code.
const DEFER: [bool; 2] = [true, false];

/// A fuzzer on `out` whose processes record their registers every time `f` is called and
/// every time its body is entered (see [`calls`]).
fn watching_fuzzer(out: &[u8]) -> Fuzzer {
    let mut fz = Fuzzer::new(out);
    fz.world.procs[0].m.watch = vec![FUNC, FUNC_BODY];
    fz
}

/// What process `pid` recorded: the registers at the call of `f`, as its caller made it
/// (the rewrite put the branch to the wrapper there), and at every entry into the body of
/// `f` behind the displaced instruction, one per iteration.
fn calls(world: &World, pid: u64) -> (Cpu, Vec<Cpu>) {
    let seen = &world.proc(pid).m.seen;
    let mut at_call = seen.iter().filter(|c| c.pc == FUNC);
    let call = at_call.next().expect("f was never called").clone();
    assert!(at_call.next().is_none(), "f was called more than once");
    let bodies = seen.iter().filter(|c| c.pc == FUNC_BODY).cloned().collect();
    (call, bodies)
}

/// Leave process `pid` the way a function may leave it when it returns: everything that is
/// not preserved across a call holds something else. That is x0-x18 and the flags, v0-v7
/// and v16-v31, and FPSR; FPCR as well, which a function that sets a rounding mode changes.
fn scribble(world: &mut World, pid: u64) {
    let p = world.procs.iter_mut().find(|p| p.pid == pid).unwrap();
    let cpu = &mut p.m.cpu;
    for (i, r) in cpu.x.iter_mut().enumerate().take(19) {
        *r = 0xBAD0_0000_0000 + i as u64;
    }
    (cpu.n, cpu.z, cpu.c, cpu.v) = (true, false, true, false);
    for (i, q) in cpu.q.iter_mut().enumerate() {
        if !(8..16).contains(&i) {
            *q = 0xBAD1_0000_0000_0000_BAD2_0000_0000_0000 + i as u128;
        }
    }
    cpu.fpcr = 0x00C0_0000; // round towards zero
    cpu.fpsr = 0x0800_001F; // QC and the five cumulative exception flags
}

/// The wrapper around `f` as the generator makes it, decoded: with the deferred forkserver
/// in front of it or without.
fn wrapper(include_forkserver: bool) -> Vec<Insn> {
    const WRAPPER_VA: u64 = 0x62_1000;
    let displaced = 0xD2A0_0C09u32.to_le_bytes(); // mov x9, #0x600000
    let w = generate_persistent_wrapper_aarch64(&PersistentWrapperParams {
        wrapper_va: WRAPPER_VA,
        persistent_data_va: 0x62_0010,
        data_va: 0x62_0000,
        persistent_addr: FUNC,
        displaced_bytes: &displaced,
        displaced_len: 4,
        persistent_count: 1000,
        include_forkserver,
    })
    .expect("wrapper");
    decode(&w.code, WRAPPER_VA)
}

// ---------------------------------------------------------------------------
// x8
// ---------------------------------------------------------------------------

#[test]
fn every_iteration_gets_x8_as_the_caller_set_it() {
    // A function that returns a large structure writes it to the address in x8. The
    // wrapper's own system calls put their numbers into x8: with a deferred forkserver
    // before the first iteration (close, in the child), and before every later one (kill).
    for defer in DEFER {
        let out = persistent(&target_elf(0), true, defer, 4);
        let mut fz = watching_fuzzer(&out);
        fz.handshake();
        for run in 1..=3 {
            let e = fz.exec();
            assert_eq!(
                (e.pid(), e.status()),
                (101, 0),
                "defer {defer}, run {run}: {e:?}"
            );
            assert_eq!(
                fz.world.proc(101).state,
                STOPPED,
                "defer {defer}, run {run}"
            );
            scribble(&mut fz.world, 101);
        }
        let (call, bodies) = calls(&fz.world, 101);
        assert_eq!(bodies.len(), 3, "defer {defer}");
        for (i, body) in bodies.iter().enumerate() {
            assert_eq!(
                body.x[..9],
                call.x[..9],
                "defer {defer}, iteration {}: x0-x8 are not the caller's",
                i + 1
            );
            assert_eq!(body.sp, call.sp, "defer {defer}, iteration {}", i + 1);
        }
    }
}

#[test]
fn x8_has_a_slot_behind_the_argument_registers() {
    for include_forkserver in [false, true] {
        let insns = wrapper(include_forkserver);
        let count = |text: String| insns.iter().filter(|i| i.text() == text).count();
        // The registers are saved on the first pass and loaded for every iteration; a
        // deferred forkserver saves them before it starts and loads them in the child.
        let sets = if include_forkserver { 2 } else { 1 };
        for n in 0..=8 {
            let slot = 0x18 + 8 * n;
            assert_eq!(
                count(format!("str x{n}, [x9, #{slot:#x}]")),
                sets,
                "forkserver {include_forkserver}: stores of x{n}"
            );
            assert_eq!(
                count(format!("ldr x{n}, [x9, #{slot:#x}]")),
                sets,
                "forkserver {include_forkserver}: loads of x{n}"
            );
        }
    }
}
