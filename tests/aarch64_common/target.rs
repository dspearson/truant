//! A small persistent-mode target program, and a stand-in for afl-fuzz to drive it.
//!
//! The program is a static AArch64 executable:
//!
//! ```text
//! _start:  x9 = DATA_VA; fpcr = 0x400000; q0 = pattern A; x0 = 0x1234; x1 = 0x5678
//!          bl f
//!          exit_group(0)
//! f:       record (x0, x1, sp, fpcr, q0) in a log in the data segment, indexed by how
//!          often f has run; then clobber x0, x1, q0 and fpcr, leave 32 bytes on the
//!          stack, count the call and return
//! ```
//!
//! `f` is the function to wrap with `--persistent-addr`. Whatever the wrapper does between
//! iterations shows in the log: arguments, stack pointer and floating-point state that are
//! not put back make a later record differ from the first. A branch behind the first
//! instruction of `f` ends its first basic block, so the rest of `f` is a block of its own
//! with a coverage trampoline: every run of `f` leaves an edge in the bitmap. The processes
//! run in the interpreter of [`super::emu`].

#![allow(dead_code)]

use super::emu::*;
use super::*;

/// The entry point.
pub const START: u64 = TEXT_VA;
/// The function the tests wrap.
pub const FUNC: u64 = TEXT_VA + 0x28;
/// Where `f` goes on behind its first instruction, the one a wrapper displaces.
pub const FUNC_BODY: u64 = FUNC + 4;
/// Where `f` keeps its call counter.
pub const COUNTER_VA: u64 = DATA_VA;
/// Where the log starts; each record is [`RECORD_SIZE`] bytes.
pub const LOG_VA: u64 = DATA_VA + 0x100;
pub const RECORD_SIZE: u64 = 64;
/// The 128-bit value in q0 when `f` is called, and the one `f` loads into q0 before returning.
pub const PATTERN_A: [u8; 16] = [
    0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF,
];
pub const PATTERN_B: [u8; 16] = [
    0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF,
];
/// FPCR value `_start` sets before the call, and the one `f` leaves behind.
pub const FPCR_CALL: u64 = 0x40_0000;
pub const FPCR_CLOBBER: u64 = 0x80_0000;
pub const ARG0: u64 = 0x1234;
pub const ARG1: u64 = 0x5678;
/// `__AFL_SHM_ID` in the environment of the processes.
pub const SHM_ID: u64 = 4242;

const WORDS: &[u32] = &[
    0xD2A00C09, // _start: mov x9, #0x600000
    0xD2A0080A, //         mov x10, #0x400000
    0xD51B440A, //         msr fpcr, x10
    0x3DC01D20, //         ldr q0, [x9, #0x70]
    0xD2824680, //         mov x0, #0x1234
    0xD28ACF01, //         mov x1, #0x5678
    0x94000004, //         bl f
    0xD2800000, //         mov x0, #0
    0xD2800BC8, //         mov x8, #94
    0xD4000001, //         svc #0
    0xD2A00C09, // f:      mov x9, #0x600000
    0x14000001, //         b .+4 (what follows is a basic block of its own)
    0xF940012A, //         ldr x10, [x9]
    0xD37AE54B, //         lsl x11, x10, #6
    0x8B09016B, //         add x11, x11, x9
    0x9104016B, //         add x11, x11, #0x100
    0xF9000160, //         str x0, [x11]
    0xF9000561, //         str x1, [x11, #8]
    0x910003EC, //         mov x12, sp
    0xF900096C, //         str x12, [x11, #16]
    0xD53B440C, //         mrs x12, fpcr
    0xF9000D6C, //         str x12, [x11, #24]
    0x3D800960, //         str q0, [x11, #32]
    0xD29BD5A0, //         mov x0, #0xdead
    0xD297DDE1, //         mov x1, #0xbeef
    0x3DC02120, //         ldr q0, [x9, #0x80]
    0xD2A0100C, //         mov x12, #0x800000
    0xD51B440C, //         msr fpcr, x12
    0xD10083FF, //         sub sp, sp, #0x20
    0x9100054A, //         add x10, x10, #1
    0xF900012A, //         str x10, [x9]
    0xD65F03C0, //         ret
];

/// The initial contents of the data segment.
pub fn data_image() -> Vec<u8> {
    let mut d = vec![0u8; 0x100];
    d[0x70..0x80].copy_from_slice(&PATTERN_A);
    d[0x80..0x90].copy_from_slice(&PATTERN_B);
    d
}

/// The target as an ELF file. `extra` more functions (`nop; ret`) follow `f`, each its own
/// basic block, to make the added segment large.
pub fn target_elf(extra: usize) -> Vec<u8> {
    let mut text = words(WORDS);
    let mut symbols = vec![
        Sym::func("_start", START, 0x28),
        Sym::func("f", FUNC, (WORDS.len() as u64 * 4) - 0x28),
    ];
    for i in 0..extra {
        let at = TEXT_VA + text.len() as u64;
        text.extend_from_slice(&words(&[NOP, RET]));
        symbols.push(Sym::func(&format!("pad{i}"), at, 8));
    }
    build_elf_with_data(&text, START, &symbols, &data_image())
}

/// The log of `f`: what it found at each call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub x0: u64,
    pub x1: u64,
    pub sp: u64,
    pub fpcr: u64,
    pub q0: [u8; 16],
}

/// What the target logged so far in process `pid`.
pub fn records(world: &World, pid: u64) -> Vec<Record> {
    let mem = &world.proc(pid).m.mem;
    let calls = mem.read_u64(COUNTER_VA).unwrap();
    (0..calls)
        .map(|i| {
            let at = LOG_VA + i * RECORD_SIZE;
            Record {
                x0: mem.read_u64(at).unwrap(),
                x1: mem.read_u64(at + 8).unwrap(),
                sp: mem.read_u64(at + 16).unwrap(),
                fpcr: mem.read_u64(at + 24).unwrap(),
                q0: mem.read(at + 32, 16).unwrap().try_into().unwrap(),
            }
        })
        .collect()
}

/// What `f` should find at every call: the arguments `_start` passed, with the stack
/// pointer it had at the first call (`sp`).
pub fn expected_record(sp: u64) -> Record {
    Record {
        x0: ARG0,
        x1: ARG1,
        sp,
        fpcr: FPCR_CALL,
        q0: PATTERN_A,
    }
}

/// The forkserver's answer to one "go" from the fuzzer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exec {
    /// How the forkserver process stopped after the test case: it should be waiting for
    /// the next command.
    pub outcome: Outcome,
    /// The words it wrote: the pid of the child, then its wait status.
    pub words: Vec<u32>,
}

impl Exec {
    pub fn pid(&self) -> u64 {
        u64::from(self.words[0])
    }
    pub fn status(&self) -> u32 {
        self.words[1]
    }
}

/// A stand-in for afl-fuzz: owns the processes, speaks the forkserver protocol.
pub struct Fuzzer {
    pub world: World,
}

impl Fuzzer {
    /// Load the rewritten file `out`; its environment names the shared map and descriptors
    /// 198/199 are the forkserver pipes.
    pub fn new(out: &[u8]) -> Self {
        let mut world = World::from_elf(out);
        world.environ = format!("HOME=/root\0__AFL_SHM_ID={SHM_ID}\0TERM=dumb\0").into_bytes();
        world.pipes = true;
        Fuzzer { world }
    }

    /// Like [`Fuzzer::new`], but with no fuzzer behind the process: the program is run by
    /// hand, so neither pipe exists.
    pub fn by_hand(out: &[u8]) -> Self {
        let mut f = Fuzzer::new(out);
        f.world.pipes = false;
        f
    }

    /// Run until the forkserver has said hello and waits for a command.
    pub fn handshake(&mut self) {
        let outcome = self.world.run();
        assert_eq!(
            outcome,
            Outcome::WantsInput,
            "the forkserver should wait for a command"
        );
        // AFL++'s option word: FS_OPT_ENABLED | FS_OPT_MAPSIZE | (65536 - 1) << 1. Four zero
        // bytes, as before, made AFL++ assume a map of 8 MiB.
        assert_eq!(
            self.world.take_status_words(),
            vec![0xC001_FFFF],
            "the hello is one word that announces the 64 KiB coverage map"
        );
    }

    /// Give the forkserver one test case and run until it has reported on it.
    pub fn exec(&mut self) -> Exec {
        self.world.send_go();
        let outcome = self.world.run();
        let words = self.world.take_status_words();
        Exec { outcome, words }
    }

    /// Clear the coverage map, as afl-fuzz does before every test case.
    pub fn clear_map(&mut self) {
        self.world.shm.borrow_mut().fill(0);
    }

    /// The set map bytes, as (index, count).
    pub fn map_hits(&self) -> Vec<(usize, u8)> {
        self.world
            .bitmap()
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != 0)
            .map(|(i, c)| (i, *c))
            .collect()
    }
}
