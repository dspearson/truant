//! Persistent mode on AArch64 does what the x86-64 ELF wrapper does (item F9):
//!
//! * the function gets x8, the register a caller passes the address of a large result in,
//!   the way its caller set it, in every iteration (the x86-64 wrapper puts back every
//!   general-purpose register);
//! * the wrapper loops, and stops itself with SIGSTOP, only when a fuzzer answered the
//!   forkserver hello (the `active` flag); run by hand, or with a bitmap but no forkserver,
//!   the function runs once, with every register as its caller set it, and the program
//!   carries on;
//! * `prev_loc` is reset at the start of every iteration, the first one of a process
//!   included;
//! * the bitmap is cleared on the first pass, as `__AFL_LOOP` does;
//! * v0-v7, FPCR and FPSR are put back for every iteration;
//! * the forkserver exits when the control pipe closes and takes a child that is parked in
//!   SIGSTOP with it;
//! * a process serves exactly `--persistent-count` test cases, for a count of 1, of 2 and
//!   of u32::MAX as for any other;
//! * a test case that kills its process is reported with its wait status, and the next one
//!   gets a new process.
//!
//! Static-only as far as real hardware goes: the generated code runs in the AArch64
//! interpreter of `aarch64_common::emu`, around a fake kernel that implements the system
//! calls the forkserver uses, and is decoded with capstone.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::*;
use aarch64_common::target::*;
use aarch64_common::*;
use truant::AArch64TrampolineGenerator;
use truant::arch::aarch64::generate_persistent_wrapper_aarch64;
use truant::traits::TrampolineGenerator;
use truant::trampoline::{DATA_SIZE, PD_COUNTER, PersistentWrapperParams};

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

/// The registers in which `a` and `b` differ, as `name: a / b`.
fn differences(a: &Cpu, b: &Cpu) -> Vec<String> {
    let mut out = Vec::new();
    let mut check = |name: String, a: u128, b: u128| {
        if a != b {
            out.push(format!("{name}: {a:#x} / {b:#x}"));
        }
    };
    for n in 0..31 {
        check(format!("x{n}"), a.x[n].into(), b.x[n].into());
    }
    check("sp".into(), a.sp.into(), b.sp.into());
    check("pc".into(), a.pc.into(), b.pc.into());
    let flags = |c: &Cpu| {
        u128::from(c.n) << 3 | u128::from(c.z) << 2 | u128::from(c.c) << 1 | u128::from(c.v)
    };
    check("nzcv".into(), flags(a), flags(b));
    for n in 0..32 {
        check(format!("v{n}"), a.q[n], b.q[n]);
    }
    check("fpcr".into(), a.fpcr.into(), b.fpcr.into());
    check("fpsr".into(), a.fpsr.into(), b.fpsr.into());
    out
}

/// Where the tests that decode put the generated code and its data: the coverage data, the
/// persistent data behind it, then code, as the patcher lays a segment out.
const COVERAGE_DATA_VA: u64 = 0x62_0000;
const PERSISTENT_DATA_VA: u64 = 0x62_0010;
const INIT_VA: u64 = 0x62_0200;
const WRAPPER_VA: u64 = 0x62_1000;

/// The wrapper around `f` as the generator makes it, decoded: with the deferred forkserver
/// in front of it or without.
fn wrapper(include_forkserver: bool) -> Vec<Insn> {
    wrapper_for(include_forkserver, 1000)
}

/// [`wrapper`] for `persistent_count` iterations per process.
fn wrapper_for(include_forkserver: bool, persistent_count: u32) -> Vec<Insn> {
    let displaced = 0xD2A0_0C09u32.to_le_bytes(); // mov x9, #0x600000
    let w = generate_persistent_wrapper_aarch64(&PersistentWrapperParams {
        wrapper_va: WRAPPER_VA,
        persistent_data_va: PERSISTENT_DATA_VA,
        data_va: COVERAGE_DATA_VA,
        persistent_addr: FUNC,
        displaced_bytes: &displaced,
        displaced_len: 4,
        persistent_count,
        include_forkserver,
    })
    .expect("wrapper");
    decode(&w.code, WRAPPER_VA)
}

/// The init code with its forkserver, decoded: of a persistent-mode binary or of a plain one.
fn init_code(persistent: bool) -> Vec<Insn> {
    let init = AArch64TrampolineGenerator::new()
        .generate_init_code(
            INIT_VA,
            COVERAGE_DATA_VA,
            START,
            true,
            persistent.then_some(PERSISTENT_DATA_VA),
        )
        .expect("init code");
    decode(&init.code, init.va)
}

/// Where in `insns` the instructions with this text are.
fn positions(insns: &[Insn], text: &str) -> Vec<usize> {
    let hits = insns.iter().enumerate().filter(|(_, i)| i.text() == text);
    hits.map(|(at, _)| at).collect()
}

/// The instruction at address `va`.
fn insn_at(insns: &[Insn], va: u64) -> &Insn {
    let found = insns.iter().find(|i| i.addr == va);
    found.unwrap_or_else(|| panic!("no instruction at {va:#x}"))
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

// ---------------------------------------------------------------------------
// The `active` flag
// ---------------------------------------------------------------------------

/// The ways the forkserver and the persistent entry can be combined, as (forkserver,
/// defer): a deferred forkserver, one in the init code, and none.
const SETUPS: [(bool, bool); 3] = [(true, true), (true, false), (false, false)];

/// What a finished run of the target leaves behind: x0 and x1 (the program sets them last)
/// and the registers a callee has to preserve, the stack pointer and the log of `f`.
#[derive(Debug, PartialEq, Eq)]
struct End {
    regs: Vec<u64>,
    sp: u64,
    log: Vec<Record>,
}

fn end_of(world: &World, pid: u64) -> End {
    let cpu = &world.proc(pid).m.cpu;
    let mut regs = vec![cpu.x[0], cpu.x[1]];
    regs.extend_from_slice(&cpu.x[19..31]);
    End {
        regs,
        sp: cpu.sp,
        log: records(world, pid),
    }
}

#[test]
fn a_program_run_by_hand_behaves_like_the_original() {
    let original = target_elf(0);
    let mut reference = World::from_elf(&original);
    assert_eq!(reference.run(), Outcome::Exited(0));
    let expected = end_of(&reference, 100);
    assert_eq!(expected.log.len(), 1, "the original calls f once");

    for (forkserver, defer) in SETUPS {
        let out = persistent(&original, forkserver, defer, 1000);
        // Run by hand there is neither a bitmap nor a forkserver pipe; `afl-showmap` and
        // `truant --validate` provide the bitmap but no pipes. Either way nobody would
        // ever resume a process that stops itself.
        for bitmap in [false, true] {
            let label = format!("forkserver {forkserver}, defer {defer}, bitmap {bitmap}");
            let mut hand = Fuzzer::by_hand(&out);
            if !bitmap {
                hand.world.environ = b"HOME=/root\0TERM=dumb\0".to_vec();
            }
            assert_eq!(
                hand.world.run(),
                Outcome::Exited(0),
                "{label}: the process stopped itself"
            );
            assert_eq!(
                end_of(&hand.world, 100),
                expected,
                "{label}: not the original's behaviour"
            );
            assert_eq!(hand.world.procs.len(), 1, "{label}: a process was forked");
            // The wrapper made no system call of its own, apart from the hello of a
            // deferred forkserver (a write that fails).
            for (_, nr) in &hand.world.syscalls {
                assert!(
                    ![SYS_KILL, SYS_GETPID, SYS_CLONE, SYS_WAIT4].contains(nr),
                    "{label}: system call {nr}"
                );
            }
            assert_eq!(!hand.map_hits().is_empty(), bitmap, "{label}: coverage");
        }
    }
}

#[test]
fn a_binary_without_a_forkserver_runs_once_even_under_a_fuzzer() {
    // `--no-forkserver` with a persistent address: the fuzzer's pipes are there, but nothing
    // in the binary talks to them, so nothing would resume a stopped process either.
    let original = target_elf(0);
    let mut reference = World::from_elf(&original);
    assert_eq!(reference.run(), Outcome::Exited(0));

    let out = persistent(&original, false, false, 1000);
    let mut fz = Fuzzer::new(&out);
    assert_eq!(fz.world.run(), Outcome::Exited(0));
    assert_eq!(end_of(&fz.world, 100), end_of(&reference, 100));
    assert!(fz.world.take_status_words().is_empty(), "no hello");
}

/// `_start: x8 = 0x8888; x9 = 0x9999; x10 = 0xaaaa; bl g; exit_group(0)` and `g: nop; ret`,
/// assembled with llvm-mc. With the wrapper on `g` the displaced instruction is a NOP, so
/// whatever differs between the call of `g` and its body is the wrapper's doing. x9 and x10
/// are the registers the wrapper works with, and its system calls put their numbers in x8.
fn nop_function_elf() -> (Vec<u8>, u64) {
    let g = TEXT_VA + 28;
    let text = words(&[
        0xD291_1108, // _start: mov x8, #0x8888
        0xD293_3329, //         mov x9, #0x9999
        0xD295_554A, //         mov x10, #0xaaaa
        0x9400_0004, //         bl g
        0xD280_0000, //         mov x0, #0
        0xD280_0BC8, //         mov x8, #94
        0xD400_0001, //         svc #0
        NOP,         // g:      nop
        RET,         //         ret
    ]);
    let symbols = [Sym::func("_start", TEXT_VA, 28), Sym::func("g", g, 8)];
    (build_elf(&text, TEXT_VA, &symbols), g)
}

#[test]
fn run_by_hand_the_wrapper_changes_no_register() {
    let (elf, g) = nop_function_elf();
    for (forkserver, defer) in SETUPS {
        let out = rewrite_bytes(&elf, |c| {
            c.forkserver = forkserver;
            c.persistent_addr = Some(g);
            c.defer = defer;
        })
        .expect("rewrite")
        .1;
        for bitmap in [false, true] {
            let label = format!("forkserver {forkserver}, defer {defer}, bitmap {bitmap}");
            let mut hand = Fuzzer::by_hand(&out);
            if !bitmap {
                hand.world.environ.clear();
            }
            // Something to lose in the registers that are zero when a process starts.
            let cpu = &mut hand.world.procs[0].m.cpu;
            for (i, q) in cpu.q.iter_mut().enumerate() {
                *q = 0x5151_0000_0000_0000_7171_0000_0000_0000 + i as u128;
            }
            (cpu.fpcr, cpu.fpsr) = (0x0040_0000, 0x0800_0010);
            hand.world.procs[0].m.watch = vec![g, g + 4];

            assert_eq!(hand.world.run(), Outcome::Exited(0), "{label}");
            let seen = &hand.world.proc(100).m.seen;
            assert_eq!(seen.len(), 2, "{label}: g is called once and runs once");
            let (call, body) = (&seen[0], &seen[1]);
            assert_eq!((call.pc, body.pc), (g, g + 4), "{label}");
            assert_eq!(call.x[8..11], [0x8888, 0x9999, 0xaaaa], "{label}");
            let mut expected = call.clone();
            expected.pc = body.pc;
            assert_eq!(
                differences(body, &expected),
                Vec::<String>::new(),
                "{label}: the wrapper changed registers (in the body of g / at its call)"
            );
        }
    }
}

#[test]
fn the_flag_is_set_behind_the_hello_and_tested_by_the_wrapper() {
    // The flag is byte 3 of the persistent data.
    const SET: &str = "strb w10, [x9, #3]";
    const TEST: &str = "ldrb w10, [x9, #3]";

    // A forkserver sets it right behind the check of its hello (the result of the write to
    // descriptor 199), in the init code and in the deferred section of the wrapper.
    for (what, insns) in [
        ("init code", init_code(true)),
        ("deferred forkserver", wrapper(true)),
    ] {
        let set = positions(&insns, SET);
        assert_eq!(set.len(), 1, "{what}: the flag is set once");
        let before: Vec<String> = insns[set[0] - 9..set[0]].iter().map(Insn::text).collect();
        assert_eq!(
            before[..5],
            [
                "mov x0, #0xc7",
                "mov x1, sp",
                "mov x2, #4",
                "mov x8, #0x40",
                "svc #0"
            ],
            "{what}: the hello"
        );
        assert!(
            before[5].starts_with("tbnz x0, #0x3f, "),
            "{what}: {before:?}"
        );
        assert_eq!(
            before[6..],
            ["adrp x9, #0x620000", "add x9, x9, #0x10", "mov x10, #1"],
            "{what}"
        );
    }
    // Without a wrapper there is no flag, and the wrapper itself never sets it.
    assert!(positions(&init_code(false), SET).is_empty());
    assert!(positions(&wrapper(false), SET).is_empty());

    // The wrapper tests the flag before it does anything persistent. When it is clear, x9
    // and x10 come back from the stack and the displaced instruction is next.
    for include_forkserver in [false, true] {
        let insns = wrapper(include_forkserver);
        assert_eq!(insns[0].text(), "stp x9, x10, [sp, #-0x10]!");
        let tests = positions(&insns, TEST);
        assert_eq!(tests.len(), 1, "forkserver {include_forkserver}");
        let i = tests[0];
        assert_eq!(insns[i + 1].mnemonic, "cbnz", "{}", insns[i + 1].text());
        assert_eq!(insns[i + 2].text(), "ldp x9, x10, [sp], #0x10");
        assert_eq!(insns[i + 3].mnemonic, "b", "{}", insns[i + 3].text());
        let displaced = insn_at(&insns, branch_target(&insns[i + 3]).unwrap());
        assert_eq!(displaced.text(), "mov x9, #0x600000");
        let back = insn_at(&insns, displaced.addr + 4);
        assert_eq!(
            (back.mnemonic.as_str(), branch_target(back)),
            ("b", Some(FUNC_BODY))
        );
        // When it is set, the two saved registers are dropped: the function will not
        // return to its caller.
        let driven = insn_at(&insns, branch_target(&insns[i + 1]).unwrap());
        assert_eq!(driven.text(), "add sp, sp, #0x10");
    }
}

// ---------------------------------------------------------------------------
// prev_loc
// ---------------------------------------------------------------------------

/// Run one test case the way afl-fuzz does, with the map cleared first, and return the map
/// bytes it set as (index, count).
fn hits_of_one_run(fz: &mut Fuzzer) -> Vec<(usize, u8)> {
    fz.clear_map();
    let e = fz.exec();
    assert_eq!(e.outcome, Outcome::WantsInput, "{e:?}");
    assert_eq!(e.status(), 0, "{e:?}");
    fz.map_hits()
}

#[test]
fn the_edge_into_the_function_is_the_same_in_a_new_process_and_a_resumed_one() {
    // `f` has one instrumented block, and the edge into it is (block id ^ prev_loc).
    // prev_loc is whatever block ran last: in a new process the code that called `f`, in
    // a resumed one the end of the iteration before. Unless every iteration starts with
    // prev_loc cleared, the first execution in each process records a different edge than
    // all the others, for the same input: afl-fuzz calls that an unstable target.
    for defer in DEFER {
        let out = persistent(&target_elf(0), true, defer, 3);
        let mut fz = Fuzzer::new(&out);
        fz.handshake();
        let fresh = hits_of_one_run(&mut fz);
        let resumed = hits_of_one_run(&mut fz);
        let last = hits_of_one_run(&mut fz);
        assert_eq!(
            resumed.len(),
            1,
            "defer {defer}: a resumed iteration is one block of f: {resumed:?}"
        );
        assert_eq!(last, resumed, "defer {defer}");
        let edge = resumed[0];
        assert!(
            fresh.contains(&edge),
            "defer {defer}: the first iteration recorded {fresh:?}, a resumed one {resumed:?}"
        );
        // Three iterations were this process's share; the next one starts the same way.
        let next = hits_of_one_run(&mut fz);
        assert_eq!(fz.world.proc(102).state, STOPPED, "defer {defer}");
        assert!(next.contains(&edge), "defer {defer}: {next:?}");
    }
}

#[test]
fn prev_loc_is_cleared_on_the_way_into_every_iteration() {
    for include_forkserver in [false, true] {
        let insns = wrapper(include_forkserver);
        // One store of a zero halfword, to prev_loc: the coverage data + 8.
        let clears = positions(&insns, "strh wzr, [x9]");
        assert_eq!(clears.len(), 1, "forkserver {include_forkserver}");
        let i = clears[0];
        assert_eq!(
            [insns[i - 2].text(), insns[i - 1].text()],
            ["adrp x9, #0x620000", "add x9, x9, #8"]
        );
        // Both ways into an iteration begin there. The first pass falls into it, or skips
        // to it when the function is entered again.
        let start = insns[i - 2].addr;
        let first_pass = positions(&insns, "ldrb w10, [x9]");
        assert_eq!(first_pass.len(), 1);
        let skip = &insns[first_pass[0] + 1];
        assert_eq!(
            (skip.mnemonic.as_str(), branch_target(skip)),
            ("cbz", Some(start))
        );
        // And a resumed process branches back to it, behind the SIGSTOP.
        let stop = positions(&insns, "mov x1, #0x13");
        assert_eq!(stop.len(), 1);
        let back = insns[stop[0]..].iter().find(|x| x.mnemonic == "b").unwrap();
        assert_eq!(branch_target(back), Some(start));
        // It comes before the displaced instruction, so before any block of the function.
        let displaced = positions(&insns, "mov x9, #0x600000");
        assert!(displaced.len() == 1 && displaced[0] > i);
    }
}

// ---------------------------------------------------------------------------
// The bitmap on the first pass
// ---------------------------------------------------------------------------

#[test]
fn coverage_is_the_same_for_every_iteration_of_the_same_input() {
    // With the forkserver in the init code a new process runs the program's start-up code
    // before it reaches the function. Those blocks are in the map of the first iteration
    // of every process and of no later one, unless the first pass starts with an empty
    // map. (Behind a deferred forkserver nothing instrumented runs before the first pass.)
    for defer in DEFER {
        let out = persistent(&target_elf(0), true, defer, 3);
        let mut fz = Fuzzer::new(&out);
        fz.handshake();
        let first = hits_of_one_run(&mut fz);
        assert!(!first.is_empty(), "defer {defer}: no coverage");
        // Three iterations per process: seven executions take three processes.
        for run in 2..=7 {
            assert_eq!(
                hits_of_one_run(&mut fz),
                first,
                "defer {defer}, execution {run}"
            );
        }
        assert_eq!(fz.world.procs.len(), 4, "defer {defer}");
    }
}

#[test]
fn the_first_pass_empties_the_bitmap_and_later_ones_leave_it_alone() {
    for defer in DEFER {
        let out = persistent(&target_elf(0), true, defer, 3);
        let mut fz = Fuzzer::new(&out);
        fz.handshake();
        // What an iteration records by itself, from the second one of a process.
        fz.exec();
        let iteration = hits_of_one_run(&mut fz);
        assert_eq!(iteration.len(), 1, "defer {defer}: {iteration:?}");
        fz.exec();

        // A new process finds a map that is full, from the first byte to the last.
        fz.world.shm.borrow_mut().fill(0x55);
        let e = fz.exec();
        assert_eq!((e.pid(), e.status()), (102, 0), "defer {defer}: {e:?}");
        let hits = fz.map_hits();
        assert!(
            hits == iteration,
            "defer {defer}: the first pass did not start with an empty map, {} bytes are set",
            hits.len()
        );

        // A resumed one adds to what is there: emptying the map between test cases is the
        // fuzzer's business.
        let marker = (iteration[0].0 + 1) % SHM_SIZE;
        fz.world.shm.borrow_mut()[marker] = 0x77;
        let e = fz.exec();
        assert_eq!((e.pid(), e.status()), (102, 0), "defer {defer}: {e:?}");
        let map = fz.world.bitmap();
        assert_eq!(
            (map[marker], map[iteration[0].0]),
            (0x77, 2),
            "defer {defer}"
        );
    }
}

#[test]
fn the_first_pass_clears_exactly_the_64_kib_map() {
    for include_forkserver in [false, true] {
        let insns = wrapper(include_forkserver);
        let stores = positions(&insns, "str xzr, [x10]");
        assert_eq!(stores.len(), 1, "forkserver {include_forkserver}");
        let i = stores[0];
        // x10 = the map, from the pointer the init code stored in the coverage data; no map,
        // no loop. x9 = its end, 0x10000 bytes on.
        let texts = |range: std::ops::Range<usize>| -> Vec<String> {
            insns[range].iter().map(Insn::text).collect()
        };
        assert_eq!(
            texts(i - 7..i - 4),
            ["adrp x9, #0x620000", "add x9, x9, #0", "ldr x10, [x9]"]
        );
        let skip = &insns[i - 4];
        assert_eq!(skip.mnemonic, "cbz", "{}", skip.text());
        assert!(skip.ops.starts_with("x10, "), "{}", skip.text());
        assert_eq!(
            texts(i - 3..i),
            ["mov x9, #0", "movk x9, #1, lsl #16", "add x9, x10, x9"]
        );
        // The loop: eight bytes at a time while x10 is below the end.
        assert_eq!(texts(i + 1..i + 3), ["add x10, x10, #8", "cmp x10, x9"]);
        let again = &insns[i + 3];
        assert_eq!(
            (again.mnemonic.as_str(), branch_target(again)),
            ("b.lo", Some(insns[i].addr))
        );
        assert_eq!(branch_target(skip), Some(insns[i + 4].addr));
        // It belongs to the first pass: behind the flag that marks it, before the code
        // every iteration runs (which starts with the reset of prev_loc).
        let first_pass = positions(&insns, "strb wzr, [x9]");
        let every_iteration = positions(&insns, "strh wzr, [x9]");
        assert!(first_pass.len() == 1 && first_pass[0] < i);
        assert!(every_iteration.len() == 1 && every_iteration[0] > i);
    }
}

// ---------------------------------------------------------------------------
// v0-v7, FPCR and FPSR
// ---------------------------------------------------------------------------

#[test]
fn every_iteration_starts_with_the_floating_point_state_of_the_call() {
    for defer in DEFER {
        let out = persistent(&target_elf(0), true, defer, 4);
        let mut fz = watching_fuzzer(&out);
        // The program sets FPCR and q0 before it calls `f`. The other vector registers
        // that carry arguments and FPSR get values of their own here; nothing before the
        // call touches them.
        let cpu = &mut fz.world.procs[0].m.cpu;
        for (i, q) in cpu.q.iter_mut().enumerate().take(8).skip(1) {
            *q = 0xC0DE_0000_0000_0000_F00D_0000_0000_0000 + i as u128;
        }
        cpu.fpsr = 0x0000_0011; // inexact and invalid-operation, left from earlier arithmetic
        fz.handshake();
        for run in 1..=3 {
            let e = fz.exec();
            assert_eq!(
                (e.pid(), e.status()),
                (101, 0),
                "defer {defer}, run {run}: {e:?}"
            );
            // `f` itself leaves another q0 and another FPCR behind. Change the rest as
            // well, as a function that computes something would.
            scribble(&mut fz.world, 101);
        }

        // What the function saw each time, in its own log: fpcr and q0 next to x0, x1, sp.
        let (call, bodies) = calls(&fz.world, 101);
        let log = records(&fz.world, 101);
        assert_eq!(log.len(), 3, "defer {defer}");
        for (i, record) in log.iter().enumerate() {
            assert_eq!(
                record,
                &expected_record(call.sp),
                "defer {defer}, iteration {}",
                i + 1
            );
        }
        // And register by register, where its body begins.
        assert_eq!(bodies.len(), 3, "defer {defer}");
        assert_eq!(
            (call.fpcr, call.fpsr, call.q[0]),
            (FPCR_CALL, 0x11, u128::from_le_bytes(PATTERN_A))
        );
        for (i, body) in bodies.iter().enumerate() {
            let label = format!("defer {defer}, iteration {}", i + 1);
            assert_eq!(body.q[..8], call.q[..8], "{label}: v0-v7");
            assert_eq!(body.fpcr, call.fpcr, "{label}: FPCR");
            assert_eq!(body.fpsr, call.fpsr, "{label}: FPSR");
        }
    }
}

#[test]
fn the_wrapper_saves_and_reloads_v0_to_v7_fpcr_and_fpsr() {
    for include_forkserver in [false, true] {
        let insns = wrapper(include_forkserver);
        let label = format!("forkserver {include_forkserver}");
        let one = |text: String| -> usize {
            let at = positions(&insns, &text);
            assert_eq!(at.len(), 1, "{label}: `{text}`");
            at[0]
        };
        // Saved on the first pass: behind the flag that marks it, before the code of every
        // iteration, which starts with the reset of prev_loc.
        let first_pass = one("strb wzr, [x9]".into());
        let every_iteration = one("strh wzr, [x9]".into());
        // Loaded again behind the SIGSTOP, before the branch back into the loop.
        let stop = one("mov x1, #0x13".into());

        let mut saves = Vec::new();
        let mut loads = Vec::new();
        // The control and the status register go through x10 into two 8-byte slots.
        for (register, slot) in [("fpcr", 0x60), ("fpsr", 0x68)] {
            let read = one(format!("mrs x10, {register}"));
            assert_eq!(insns[read + 1].text(), format!("str x10, [x9, #{slot:#x}]"));
            saves.push(read);
            let write = one(format!("msr {register}, x10"));
            assert_eq!(
                insns[write - 1].text(),
                format!("ldr x10, [x9, #{slot:#x}]")
            );
            loads.push(write);
        }
        // v0-v7 as four pairs of 128-bit registers, 16 bytes each from 0x70 on.
        for pair in 0..4 {
            let (a, b, slot) = (2 * pair, 2 * pair + 1, 0x70 + 0x20 * pair);
            saves.push(one(format!("stp q{a}, q{b}, [x9, #{slot:#x}]")));
            loads.push(one(format!("ldp q{a}, q{b}, [x9, #{slot:#x}]")));
        }
        for at in saves {
            assert!(
                first_pass < at && at < every_iteration,
                "{label}: a save at {at}"
            );
        }
        for at in loads {
            assert!(stop < at, "{label}: a load at {at}");
        }
    }
}

// ---------------------------------------------------------------------------
// The fuzzer hangs up
// ---------------------------------------------------------------------------

/// The `kill` calls the forkserver process (pid 100) made.
fn kills_by_the_forkserver(world: &World) -> usize {
    let kill = |call: &&(u64, u64)| **call == (100, SYS_KILL);
    world.syscalls.iter().filter(kill).count()
}

#[test]
fn hanging_up_ends_the_forkserver_and_the_child_parked_between_iterations() {
    for defer in DEFER {
        let out = persistent(&target_elf(0), true, defer, 1000);
        let mut fz = Fuzzer::new(&out);
        fz.handshake();
        let e = fz.exec();
        assert_eq!((e.pid(), e.status()), (101, 0), "defer {defer}: {e:?}");
        // After one execution the child is parked, waiting for the next one.
        assert_eq!(fz.world.proc(101).state, STOPPED, "defer {defer}");
        assert_eq!(kills_by_the_forkserver(&fz.world), 0, "defer {defer}");

        // afl-fuzz is done: it closes the control pipe.
        fz.world.ctrl_closed = true;
        assert_eq!(fz.world.run(), Outcome::Exited(0), "defer {defer}");
        // Nobody is left to resume the child, so it has to go: killed, not stopped.
        assert_eq!(
            fz.world.proc(101).state,
            PState::Zombie(SIGKILL as u32),
            "defer {defer}: the parked child"
        );
        assert_eq!(kills_by_the_forkserver(&fz.world), 1, "defer {defer}");
        // And the forkserver neither reported anything more nor ran the target itself on
        // its way out.
        assert!(fz.world.take_status_words().is_empty(), "defer {defer}");
        assert_eq!(fz.world.procs.len(), 2, "defer {defer}");
        assert_eq!(records(&fz.world, 100).len(), 0, "defer {defer}");
        assert_eq!(records(&fz.world, 101).len(), 1, "defer {defer}");
    }
}

#[test]
fn hanging_up_kills_nothing_when_no_child_is_parked() {
    // The pid the forkserver remembers is zero before the first fork, and the pid of a
    // process that is gone after a child has exited: neither may be sent a signal.
    for defer in DEFER {
        // Right after the handshake.
        let out = persistent(&target_elf(0), true, defer, 1000);
        let mut fz = Fuzzer::new(&out);
        fz.handshake();
        fz.world.ctrl_closed = true;
        assert_eq!(fz.world.run(), Outcome::Exited(0), "defer {defer}");
        assert_eq!(kills_by_the_forkserver(&fz.world), 0, "defer {defer}");

        // After a child that used up its iterations: one resume (SIGCONT), no more.
        let out = persistent(&target_elf(0), true, defer, 2);
        let mut fz = Fuzzer::new(&out);
        fz.handshake();
        fz.exec();
        assert_eq!(fz.world.proc(101).state, STOPPED, "defer {defer}");
        let e = fz.exec();
        assert_eq!((e.pid(), e.status()), (101, 0), "defer {defer}: {e:?}");
        assert_eq!(fz.world.proc(101).state, PState::Reaped, "defer {defer}");
        assert_eq!(kills_by_the_forkserver(&fz.world), 1, "defer {defer}");
        fz.world.ctrl_closed = true;
        assert_eq!(fz.world.run(), Outcome::Exited(0), "defer {defer}");
        assert_eq!(kills_by_the_forkserver(&fz.world), 1, "defer {defer}");
    }
}

#[test]
fn a_plain_forkserver_exits_when_the_fuzzer_hangs_up() {
    // No persistent mode: every test case is a process that runs the program to its end.
    let out = rewrite_bytes(&target_elf(0), |c| c.forkserver = true)
        .expect("rewrite")
        .1;
    let mut fz = Fuzzer::new(&out);
    fz.handshake();
    for pid in 101..=103 {
        let e = fz.exec();
        assert_eq!(e.outcome, Outcome::WantsInput, "{e:?}");
        assert_eq!((e.pid(), e.status()), (pid, 0), "{e:?}");
        assert_eq!(fz.world.proc(pid).state, PState::Reaped);
        assert_eq!(records(&fz.world, pid).len(), 1);
    }
    fz.world.ctrl_closed = true;
    assert_eq!(fz.world.run(), Outcome::Exited(0));
    // Only the three children ran the program: the forkserver did not, on its way out.
    assert_eq!(fz.world.procs.len(), 4);
    assert_eq!(records(&fz.world, 100).len(), 0);
    assert_eq!(kills_by_the_forkserver(&fz.world), 0);
    assert!(fz.world.take_status_words().is_empty());
}

#[test]
fn the_forkserver_kills_a_parked_child_before_it_exits_at_end_of_file() {
    for (what, insns) in [
        ("init code", init_code(true)),
        ("deferred forkserver", wrapper(true)),
    ] {
        // The read from the control pipe (descriptor 198, system call 63) and the check
        // of its result: anything but four bytes is the end.
        let read = (0..insns.len() - 6)
            .find(|&i| insns[i].text() == "mov x0, #0xc6" && insns[i + 3].text() == "mov x8, #0x3f")
            .unwrap_or_else(|| panic!("{what}: no read from the control pipe"));
        let check: Vec<String> = insns[read + 4..read + 7].iter().map(Insn::text).collect();
        assert_eq!(check[..2], ["svc #0", "cmp x0, #4"], "{what}");
        assert!(check[2].starts_with("b.ne "), "{what}: {}", check[2]);
        let at_eof = branch_target(&insns[read + 6]).unwrap();
        let start = insns.iter().position(|i| i.addr == at_eof).unwrap();
        // child_stopped is byte 1 of the persistent data; x27 holds the child's pid.
        let texts: Vec<String> = insns[start..start + 11].iter().map(Insn::text).collect();
        assert_eq!(
            texts[..3],
            [
                "adrp x9, #0x620000",
                "add x9, x9, #0x10",
                "ldrb w10, [x9, #1]"
            ],
            "{what}"
        );
        assert!(texts[3].starts_with("cbz w10, "), "{what}: {}", texts[3]);
        assert_eq!(
            texts[4..],
            [
                "mov x0, x27",
                "mov x1, #9",
                "mov x8, #0x81",
                "svc #0",
                "mov x0, #0",
                "mov x8, #0x5e",
                "svc #0"
            ],
            "{what}"
        );
        // Without a parked child the kill is skipped.
        assert_eq!(
            branch_target(&insns[start + 3]),
            Some(insns[start + 8].addr),
            "{what}"
        );
        assert_eq!(positions(&insns, "mov x1, #9").len(), 1, "{what}");
    }
    // A forkserver without persistent mode has no child to kill, and no kill at all.
    let plain = init_code(false);
    assert!(positions(&plain, "mov x1, #9").is_empty());
    assert!(positions(&plain, "mov x8, #0x81").is_empty());
}

// ---------------------------------------------------------------------------
// --persistent-count
// ---------------------------------------------------------------------------

/// Where a process of the rewritten file `out` keeps its iteration counter: in the
/// persistent data, which the patcher puts behind the coverage data at the start of the
/// segment it adds (the one at the highest address).
fn counter_va(out: &[u8]) -> u64 {
    let (segment_va, ..) = load_segments(out).into_iter().max_by_key(|s| s.0).unwrap();
    segment_va + DATA_SIZE + PD_COUNTER
}

/// The `kill` calls process `pid` made.
fn kills_by(world: &World, pid: u64) -> usize {
    let kill = |call: &&(u64, u64)| **call == (pid, SYS_KILL);
    world.syscalls.iter().filter(kill).count()
}

#[test]
fn a_process_serves_exactly_as_many_test_cases_as_the_count_says() {
    // One: every test case is a process of its own, which never stops itself. Two: a
    // process stops once and ends with its second test case. Five stands for the rest.
    for defer in DEFER {
        for count in [1u32, 2, 5] {
            let label = format!("defer {defer}, count {count}");
            let out = persistent(&target_elf(0), true, defer, count);
            let mut fz = Fuzzer::new(&out);
            fz.handshake();
            let mut maps = Vec::new();
            // Two processes use up their iterations and a third one starts.
            for run in 0..2 * count + 1 {
                let pid = u64::from(101 + run / count);
                let iteration = run % count + 1;
                fz.clear_map();
                let e = fz.exec();
                assert_eq!(e.outcome, Outcome::WantsInput, "{label}, run {run}: {e:?}");
                assert_eq!((e.pid(), e.status()), (pid, 0), "{label}, run {run}");
                // Its last iteration ends the process; after any other it waits, stopped.
                let state = if iteration == count {
                    PState::Reaped
                } else {
                    STOPPED
                };
                assert_eq!(fz.world.proc(pid).state, state, "{label}, run {run}");
                let ran = records(&fz.world, pid).len();
                assert_eq!(ran, iteration as usize, "{label}, run {run}");
                maps.push(fz.map_hits());
            }
            assert_eq!(fz.world.procs.len(), 4, "{label}: three children");

            // Whether a test case was the first, a later or the last one of its process, it
            // left the same map, and the function was called the same way.
            assert!(!maps[0].is_empty(), "{label}: no coverage");
            for (run, map) in maps.iter().enumerate() {
                assert_eq!(map, &maps[0], "{label}, run {run}");
            }
            for pid in 101..=103 {
                let log = records(&fz.world, pid);
                for (i, record) in log.iter().enumerate() {
                    assert_eq!(
                        record,
                        &expected_record(log[0].sp),
                        "{label}, process {pid}, iteration {}",
                        i + 1
                    );
                }
            }

            // A process stops itself after every iteration but its last, and the forkserver
            // resumes it as often: count - 1 times for each of the two that are through.
            let stops = count as usize - 1;
            assert_eq!(kills_by(&fz.world, 101), stops, "{label}");
            assert_eq!(kills_by(&fz.world, 102), stops, "{label}");
            assert_eq!(kills_by(&fz.world, 103), stops.min(1), "{label}");
            assert_eq!(kills_by(&fz.world, 100), 2 * stops, "{label}");
        }
    }
}

#[test]
fn the_largest_count_is_counted_down_in_all_its_32_bits() {
    for defer in DEFER {
        let label = format!("defer {defer}");
        let out = persistent(&target_elf(0), true, defer, u32::MAX);
        let counter = counter_va(&out);
        let left = |fz: &Fuzzer, pid: u64| fz.world.proc(pid).m.mem.read_u32(counter).unwrap();
        let set_left = |fz: &mut Fuzzer, pid: u64, n: u32| {
            let p = fz.world.procs.iter_mut().find(|p| p.pid == pid).unwrap();
            p.m.mem.write_u32(counter, n).unwrap();
        };
        // One more test case for process 101, and what became of it.
        let one_more = |fz: &mut Fuzzer| {
            let e = fz.exec();
            assert_eq!(e.outcome, Outcome::WantsInput, "{label}: {e:?}");
            assert_eq!((e.pid(), e.status()), (101, 0), "{label}: {e:?}");
            fz.world.proc(101).state
        };

        let mut fz = Fuzzer::new(&out);
        fz.handshake();
        // The count arrives whole, and every test case takes one off.
        for run in 1..=4 {
            assert_eq!(one_more(&mut fz), STOPPED, "{label}, run {run}");
            assert_eq!(left(&fz, 101), u32::MAX - run, "{label}, run {run}");
        }
        // Nobody waits for four thousand million test cases: skip ahead. The upper half of
        // the counter counts too: 0x1_0000 left is not none left.
        set_left(&mut fz, 101, 0x1_0000);
        assert_eq!(one_more(&mut fz), STOPPED, "{label}");
        assert_eq!(left(&fz, 101), 0xFFFF, "{label}");
        // The process ends with the test case that takes the counter to zero, not sooner.
        set_left(&mut fz, 101, 2);
        assert_eq!(one_more(&mut fz), STOPPED, "{label}");
        assert_eq!(left(&fz, 101), 1, "{label}");
        assert_eq!(one_more(&mut fz), PState::Reaped, "{label}");

        // Its successor starts with the whole count again.
        let e = fz.exec();
        assert_eq!((e.pid(), e.status()), (102, 0), "{label}: {e:?}");
        assert_eq!(fz.world.proc(102).state, STOPPED, "{label}");
        assert_eq!(left(&fz, 102), u32::MAX - 1, "{label}");
        // The counter kept to its four bytes: what is saved next to it (the stack pointer
        // comes right behind) was there for all seven iterations of the first process.
        let log = records(&fz.world, 101);
        assert_eq!(log.len(), 7, "{label}");
        for (i, record) in log.iter().enumerate() {
            assert_eq!(
                record,
                &expected_record(log[0].sp),
                "{label}, iteration {}",
                i + 1
            );
        }
    }
}

#[test]
fn the_count_is_loaded_whole_and_counted_down_as_a_32_bit_word() {
    let loads: [(u32, &[&str]); 4] = [
        (1, &["mov x10, #1"]),
        (2, &["mov x10, #2"]),
        (0x1_0000, &["mov x10, #0", "movk x10, #1, lsl #16"]),
        (
            u32::MAX,
            &["mov x10, #0xffff", "movk x10, #0xffff, lsl #16"],
        ),
    ];
    for include_forkserver in [false, true] {
        for (count, load) in loads {
            let label = format!("forkserver {include_forkserver}, count {count:#x}");
            let insns = wrapper_for(include_forkserver, count);
            let texts = |range: std::ops::Range<usize>| -> Vec<String> {
                insns[range].iter().map(Insn::text).collect()
            };
            // The counter is the 32-bit word at offset 4 of the persistent data. It is
            // written in two places. The first pass sets it, behind the last of its saves:
            let stores = positions(&insns, "str w10, [x9, #4]");
            assert_eq!(stores.len(), 2, "{label}");
            let set = stores[0];
            assert_eq!(texts(set - load.len()..set), load, "{label}");
            assert_eq!(
                insns[set - load.len() - 1].text(),
                "stp q6, q7, [x9, #0xd0]",
                "{label}"
            );
            // and the end of an iteration takes one off and looks at what is left.
            let down = stores[1];
            assert_eq!(
                texts(down - 4..down),
                [
                    "adrp x9, #0x620000",
                    "add x9, x9, #0x10",
                    "ldr w10, [x9, #4]",
                    "subs w10, w10, #1"
                ],
                "{label}"
            );
            let done = &insns[down + 1];
            assert_eq!(done.mnemonic, "b.eq", "{label}: {}", done.text());
            // Nothing left: the process exits. Otherwise it stops itself, with the kill
            // that follows (getpid comes first).
            let target = branch_target(done).unwrap();
            let exit = insns.iter().position(|i| i.addr == target).unwrap();
            assert_eq!(
                texts(exit..exit + 3),
                ["mov x0, #0", "mov x8, #0x5e", "svc #0"],
                "{label}"
            );
            assert_eq!(
                texts(down + 2..down + 4),
                ["mov x8, #0xac", "svc #0"],
                "{label}"
            );
        }
    }
}

#[test]
fn a_count_of_zero_is_refused_for_an_aarch64_binary_too() {
    // The check is the one every format and architecture shares. It matters here as it
    // does on x86-64: the wrapper takes one off before it looks, so a counter that starts
    // at zero would be good for 2^32 iterations.
    for defer in DEFER {
        let message = rewrite_error(&target_elf(0), |c| {
            c.forkserver = true;
            c.persistent_addr = Some(FUNC);
            c.persistent_count = 0;
            c.defer = defer;
        });
        assert!(
            message.contains("persistent_count"),
            "defer {defer}: {message}"
        );
    }
}

// ---------------------------------------------------------------------------
// A test case that kills its process
// ---------------------------------------------------------------------------

/// `_start: x9 = DATA_VA; bl g; exit_group(0)` and a `g` that kills its own process with
/// SIGKILL when the word at [`DATA_VA`] is not zero, assembled with llvm-mc. To a
/// forkserver that is a test case that crashed: a child that died from a signal. (A fault
/// in the interpreter ends the whole test, so the target cannot simply crash.)
fn self_killing_elf() -> (Vec<u8>, u64) {
    let g = TEXT_VA + 20;
    let text = words(&[
        0xD2A0_0C09, // _start: mov x9, #0x600000
        0x9400_0004, //         bl g
        0xD280_0000, //         mov x0, #0
        0xD280_0BC8, //         mov x8, #94
        0xD400_0001, //         svc #0
        0xD2A0_0C09, // g:      mov x9, #0x600000
        0xF940_012A, //         ldr x10, [x9]
        0xB400_00CA, //         cbz x10, 1f
        0xD280_1588, //         mov x8, #172      (getpid)
        0xD400_0001, //         svc #0
        0xD280_0121, //         mov x1, #9        (SIGKILL)
        0xD280_1028, //         mov x8, #129      (kill)
        0xD400_0001, //         svc #0
        RET,         // 1:      ret
    ]);
    let symbols = [Sym::func("_start", TEXT_VA, 20), Sym::func("g", g, 36)];
    (build_elf_with_data(&text, TEXT_VA, &symbols, &[0u8; 8]), g)
}

/// Whether the next run of `g` in process `pid`, and in every process forked from it from
/// now on, is the one that kills it.
fn set_deadly(world: &mut World, pid: u64, deadly: bool) {
    let p = world.procs.iter_mut().find(|p| p.pid == pid).unwrap();
    p.m.mem.write_u64(DATA_VA, u64::from(deadly)).unwrap();
}

/// One test case: the pid and the wait status the forkserver reports, and the state the
/// child is left in.
fn one_test_case(fz: &mut Fuzzer) -> (u64, u32, PState) {
    let e = fz.exec();
    assert_eq!(e.outcome, Outcome::WantsInput, "{e:?}");
    (e.pid(), e.status(), fz.world.proc(e.pid()).state)
}

#[test]
fn a_test_case_that_kills_its_process_is_reported_and_the_next_one_gets_a_new_process() {
    const KILLED: u32 = SIGKILL as u32; // the wait status of a process that signal 9 ended
    let (elf, g) = self_killing_elf();
    for defer in DEFER {
        let label = format!("defer {defer}");
        let out = rewrite_bytes(&elf, |c| {
            c.forkserver = true;
            c.persistent_addr = Some(g);
            c.defer = defer;
        })
        .expect("rewrite")
        .1;
        let mut fz = Fuzzer::new(&out);
        fz.handshake();
        // An ordinary test case, then one that kills the process in a resumed iteration.
        // The fuzzer gets the wait status as it is.
        assert_eq!(one_test_case(&mut fz), (101, 0, STOPPED), "{label}");
        set_deadly(&mut fz.world, 101, true);
        assert_eq!(
            one_test_case(&mut fz),
            (101, KILLED, PState::Reaped),
            "{label}"
        );
        // The next test case is a new process, as persistent as the first.
        assert_eq!(one_test_case(&mut fz), (102, 0, STOPPED), "{label}");
        assert_eq!(one_test_case(&mut fz), (102, 0, STOPPED), "{label}");
        // The same in the first iteration of a process (102 has to go first).
        set_deadly(&mut fz.world, 102, true);
        assert_eq!(
            one_test_case(&mut fz),
            (102, KILLED, PState::Reaped),
            "{label}"
        );
        set_deadly(&mut fz.world, 100, true);
        assert_eq!(
            one_test_case(&mut fz),
            (103, KILLED, PState::Reaped),
            "{label}"
        );
        set_deadly(&mut fz.world, 100, false);
        assert_eq!(one_test_case(&mut fz), (104, 0, STOPPED), "{label}");

        // The forkserver resumed a parked child three times and sent no other signal: the
        // pid of a process that is gone is not one to resume.
        assert_eq!(kills_by(&fz.world, 100), 3, "{label}");
        // And when the fuzzer hangs up, the one child that is parked goes with it.
        fz.world.ctrl_closed = true;
        assert_eq!(fz.world.run(), Outcome::Exited(0), "{label}");
        assert_eq!(fz.world.proc(104).state, PState::Zombie(KILLED), "{label}");
        assert_eq!(kills_by(&fz.world, 100), 4, "{label}");
        assert_eq!(fz.world.procs.len(), 5, "{label}");
    }
}

#[test]
fn a_plain_forkserver_reports_a_test_case_that_kills_its_process() {
    // Without persistent mode: every test case is a process, and what it died from is
    // what the fuzzer is told.
    let (elf, _) = self_killing_elf();
    let out = rewrite_bytes(&elf, |c| c.forkserver = true)
        .expect("rewrite")
        .1;
    let mut fz = Fuzzer::new(&out);
    fz.handshake();
    assert_eq!(one_test_case(&mut fz), (101, 0, PState::Reaped));
    set_deadly(&mut fz.world, 100, true);
    assert_eq!(
        one_test_case(&mut fz),
        (102, SIGKILL as u32, PState::Reaped)
    );
    set_deadly(&mut fz.world, 100, false);
    assert_eq!(one_test_case(&mut fz), (103, 0, PState::Reaped));
    assert_eq!(kills_by(&fz.world, 100), 0);
}
