//! The interpreter and fake kernel the AArch64 dynamic tests run generated code on.
//!
//! The programs below were assembled with llvm-mc (the disassembly is in the comments), so
//! the interpreter is checked against an independent assembler, not against the encoders
//! of the code it is used to test.
#![cfg(feature = "aarch64")]

mod aarch64_common;

use aarch64_common::emu::*;

const CODE: u64 = 0x40_1000;

/// Arithmetic, flags, logical and shifted-register forms, the stack, loads and stores of
/// every width used by the generators, `adr`, the compare-and-branch family, `bl`/`ret`
/// and `mrs`/`msr` of NZCV.
const ALU: &[u32] = &[
    0xD2800000, // mov	x0, #0x0
    0xD2800141, // mov	x1, #0xa
    0x8B010000, // add	x0, x0, x1
    0xF1000421, // subs	x1, x1, #0x1
    0x54FFFFC1, // b.ne	-8
    0xD2824682, // mov	x2, #0x1234
    0xD28ACF03, // mov	x3, #0x5678
    0xA9BF0FE2, // stp	x2, x3, [sp, #-0x10]!
    0xA8C117E4, // ldp	x4, x5, [sp], #0x10
    0x910003E6, // mov	x6, sp
    0xD10103FF, // sub	sp, sp, #0x40
    0x910003E7, // mov	x7, sp
    0x910000DF, // mov	sp, x6
    0xD2A40008, // mov	x8, #0x20000000
    0xD51B4208, // msr	NZCV, x8
    0xD53B4209, // mrs	x9, NZCV
    0xD280000A, // mov	x10, #0x0
    0x54000042, // b.hs	+8
    0xD280002A, // mov	x10, #0x1
    0xD29FE00B, // mov	x11, #0xff00
    0xF2B579AB, // movk	x11, #0xabcd, lsl #16
    0x9204CD6C, // and	x12, x11, #0xf0f0f0f0f0f0f0f0
    0xB240016D, // orr	x13, x11, #0x1
    0xCA0B016E, // eor	x14, x11, x11
    0xD37CED6F, // lsl	x15, x11, #4
    0xD348FD70, // lsr	x16, x11, #8
    0x92800011, // mov	x17, #-0x1
    0x528000B1, // mov	w17, #0x5
    0x8B314232, // add	x18, x17, w17, uxtw
    0x10000273, // adr	x19, +0x4c (the .quad below)
    0x90000014, // adrp	x20, 0 (unrelocated: the page of this instruction)
    0xF9400275, // ldr	x21, [x19]
    0xB9400676, // ldr	w22, [x19, #0x4]
    0x39400677, // ldrb	w23, [x19, #0x1]
    0xB400005F, // cbz	xzr, +8
    0xD2800C78, // mov	x24, #0x63
    0xB5000055, // cbnz	x21, +8
    0xD2800C58, // mov	x24, #0x62
    0x37000055, // tbnz	w21, #0x0, +8
    0xD2800039, // mov	x25, #0x1
    0x36080055, // tbz	w21, #0x1, +8
    0xD2800059, // mov	x25, #0x2
    0x94000002, // bl	+8
    0x14000003, // b	+0xc
    0xAA1E03FA, // mov	x26, x30
    0xD65F03C0, // ret
    0xD28009BB, // mov	x27, #0x4d
    0xD4000001, // svc	#0
    0x55667788, // .quad 0x1122334455667788
    0x11223344,
];

#[test]
fn interpreter_runs_integer_code() {
    let mut w = World::from_words(CODE, ALU);
    let initial = w.proc(100).m.cpu.clone();
    let ev = w.procs[0].m.run(10_000);
    assert!(matches!(ev, Event::Svc { .. }), "{ev:?}");
    let c = &w.procs[0].m.cpu;
    assert_eq!(c.x[0], 55);
    assert_eq!((c.x[4], c.x[5]), (0x1234, 0x5678));
    assert_eq!(c.x[6], initial.sp);
    assert_eq!(c.x[7], initial.sp - 0x40);
    assert_eq!(c.sp, initial.sp, "mov sp, x6");
    assert_eq!(c.x[9], 0x2000_0000, "mrs x9, nzcv");
    assert_eq!(c.x[10], 0, "b.hs is taken when C is set");
    assert_eq!(c.x[11], 0xabcd_ff00);
    assert_eq!(c.x[12], 0xabcd_ff00 & 0xf0f0_f0f0_f0f0_f0f0);
    assert_eq!(c.x[13], 0xabcd_ff01);
    assert_eq!(c.x[14], 0);
    assert_eq!(c.x[15], 0xabcd_ff00 << 4);
    assert_eq!(c.x[16], 0xabcd_ff00 >> 8);
    assert_eq!(c.x[17], 5, "a W write clears the upper half");
    assert_eq!(c.x[18], 10);
    assert_eq!(c.x[19], CODE + 0xc0);
    assert_eq!(c.x[20], CODE, "adrp");
    assert_eq!(c.x[21], 0x1122_3344_5566_7788);
    assert_eq!(c.x[22], 0x1122_3344);
    assert_eq!(c.x[23], 0x77);
    assert_eq!(
        c.x[24],
        0x1111_0000_0000 + 24,
        "cbz xzr and cbnz skip their movs"
    );
    assert_eq!(c.x[25], 1, "tbnz not taken, tbz taken");
    assert_eq!(c.x[26], CODE + 0xac, "bl links to the next instruction");
    assert_eq!(c.x[27], 77);
}

#[test]
fn interpreter_flags_and_conditions() {
    // cmp x1, x2 for a few operand pairs against every condition, via the NZCV helper.
    for (a, b) in [
        (1u64, 2u64),
        (2, 1),
        (5, 5),
        (u64::MAX, 1),
        (0x8000_0000_0000_0000, 1),
    ] {
        // subs xzr, x1, x2
        let mut w = World::from_words(CODE, &[0xEB02003F, 0xD4000001]);
        w.procs[0].m.cpu.x[1] = a;
        w.procs[0].m.cpu.x[2] = b;
        w.procs[0].m.run(10);
        let c = &w.procs[0].m.cpu;
        let (sa, sb) = (a as i64, b as i64);
        let table = [
            (0, a == b),                  // eq
            (1, a != b),                  // ne
            (2, a >= b),                  // hs
            (3, a < b),                   // lo
            (4, sa.wrapping_sub(sb) < 0), // mi
            (8, a > b),                   // hi
            (9, a <= b),                  // ls
            (10, sa >= sb),               // ge
            (11, sa < sb),                // lt
            (12, sa > sb),                // gt
            (13, sa <= sb),               // le
            (14, true),                   // al
        ];
        for (cond, expected) in table {
            assert_eq!(
                c.cond_holds(cond),
                expected,
                "cond {cond} after cmp {a:#x}, {b:#x}"
            );
        }
    }
}

/// shmat, fork, a child writing into the shared map, wait4, exit_group.
const FORK: &[u32] = &[
    0xD2801888, // mov	x8, #196
    0xD4000001, // svc	#0
    0xAA0003F3, // mov	x19, x0
    0xD2800220, // mov	x0, #17
    0xD2800001, // mov	x1, #0
    0xD2800002, // mov	x2, #0
    0xD2800003, // mov	x3, #0
    0xD2800004, // mov	x4, #0
    0xD2801B88, // mov	x8, #220
    0xD4000001, // svc	#0
    0xB40001C0, // cbz	x0, child
    0xAA0003F4, // mov	x20, x0
    0xD10043FF, // sub	sp, sp, #0x10
    0x910003E1, // mov	x1, sp
    0xAA1403E0, // mov	x0, x20
    0xD2800002, // mov	x2, #0
    0xD2800003, // mov	x3, #0
    0xD2802088, // mov	x8, #260
    0xD4000001, // svc	#0
    0xB94003F5, // ldr	w21, [sp]
    0x39401676, // ldrb	w22, [x19, #5]
    0xAA1603E0, // mov	x0, x22
    0xD2800BC8, // mov	x8, #94
    0xD4000001, // svc	#0
    0x52800841, // child: mov w1, #0x42
    0x39001661, // strb	w1, [x19, #5]
    0xD2800060, // mov	x0, #3
    0xD2800BA8, // mov	x8, #93
    0xD4000001, // svc	#0
];

#[test]
fn fake_kernel_forks_waits_and_shares_the_bitmap() {
    let mut w = World::from_words(CODE, FORK);
    // The parent exits with the byte the child stored in the shared map.
    assert_eq!(w.run(), Outcome::Exited(0x42));
    assert_eq!(w.bitmap()[5], 0x42);
    // The wait status of the child, which exited with code 3.
    assert_eq!(w.procs[0].m.cpu.x[21], 3 << 8);
    assert_eq!(w.procs.len(), 2);
    assert_eq!(w.procs[1].pid, 101);
    assert_eq!(w.procs[1].ppid, 100);
}

/// read(198, buf, 4); write(199, buf, 4); exit_group(0)
const PIPES: &[u32] = &[
    0xD10043FF, // sub	sp, sp, #0x10
    0xD28018C0, // mov	x0, #198
    0x910003E1, // mov	x1, sp
    0xD2800082, // mov	x2, #4
    0xD28007E8, // mov	x8, #63
    0xD4000001, // svc	#0
    0xAA0003F4, // mov	x20, x0
    0xD28018E0, // mov	x0, #199
    0x910003E1, // mov	x1, sp
    0xD2800082, // mov	x2, #4
    0xD2800808, // mov	x8, #64
    0xD4000001, // svc	#0
    0xD2800000, // mov	x0, #0
    0xD2800BC8, // mov	x8, #94
    0xD4000001, // svc	#0
];

#[test]
fn fake_kernel_pipes_block_until_the_fuzzer_writes() {
    let mut w = World::from_words(CODE, PIPES);
    w.pipes = true;
    assert_eq!(w.run(), Outcome::WantsInput);
    w.ctrl.extend([1, 2, 3, 4]);
    assert_eq!(w.run(), Outcome::Exited(0));
    assert_eq!(w.take_status_words(), vec![0x0403_0201]);
    assert_eq!(w.procs[0].m.cpu.x[20], 4);
}

#[test]
fn fake_kernel_reports_a_closed_control_pipe_as_end_of_file() {
    let mut w = World::from_words(CODE, PIPES);
    w.pipes = true;
    w.ctrl_closed = true;
    assert_eq!(w.run(), Outcome::Exited(0));
    assert_eq!(w.procs[0].m.cpu.x[20], 0, "read returns 0 at end of file");
}

#[test]
fn fake_kernel_pipes_are_absent_without_a_fuzzer() {
    let mut w = World::from_words(CODE, PIPES);
    assert_eq!(w.run(), Outcome::Exited(0));
    assert_eq!(
        w.procs[0].m.cpu.x[20] as i64, -9,
        "read of descriptor 198 fails with EBADF"
    );
    assert!(w.take_status_words().is_empty());
}

#[test]
fn interpreter_faults_loudly_on_what_it_does_not_know() {
    // `fadd d0, d0, d0` is not something truant's generators emit.
    let mut w = World::from_words(CODE, &[0x1E602800]);
    match w.procs[0].m.run(10) {
        Event::Fault(m) => assert!(m.contains("not supported"), "{m}"),
        other => panic!("{other:?}"),
    }
    // A wild load.
    let mut w = World::from_words(CODE, &[0xF9400000 /* ldr x0, [x0] */]);
    match w.procs[0].m.run(10) {
        Event::Fault(m) => assert!(m.contains("unmapped"), "{m}"),
        other => panic!("{other:?}"),
    }
}
