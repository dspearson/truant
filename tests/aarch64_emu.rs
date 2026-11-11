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

// ---------------------------------------------------------------------------------------
// The forms a C compiler uses (for the programs in tests/fixtures/aarch64)
// ---------------------------------------------------------------------------------------

/// Multiplies, divisions, variable shifts and the bit-counting and byte-swapping forms, on
/// x1, x2 and x3.
const ARITH: &[u32] = &[
    0x9BC27C25, // umulh x5, x1, x2
    0x9B427C26, // smulh x6, x1, x2
    0x9BA27C27, // umull x7, w1, w2
    0x9B227C28, // smull x8, w1, w2
    0x9BA20C29, // umaddl x9, w1, w2, x3
    0x9B228C2A, // smsubl x10, w1, w2, x3
    0x9AC2082B, // udiv x11, x1, x2
    0x9AC20C2C, // sdiv x12, x1, x2
    0x1AC2082D, // udiv w13, w1, w2
    0x1AC20C2E, // sdiv w14, w1, w2
    0x9AC2202F, // lsl x15, x1, x2
    0x9AC22430, // lsr x16, x1, x2
    0x9AC22831, // asr x17, x1, x2
    0x9AC22C32, // ror x18, x1, x2
    0x1AC22033, // lsl w19, w1, w2
    0x1AC22834, // asr w20, w1, w2
    0x1AC22C35, // ror w21, w1, w2
    0xDAC01036, // clz x22, x1
    0x5AC01037, // clz w23, w1
    0xDAC00038, // rbit x24, x1
    0xDAC00C39, // rev x25, x1
    0x5AC0083A, // rev w26, w1
    0xDAC0043B, // rev16 x27, x1
    0xDAC0083C, // rev32 x28, x1
    0xDAC0143D, // cls x29, x1
    0x5AC0143E, // cls w30, w1
    0x5AC00024, // rbit w4, w1
    0x5AC00420, // rev16 w0, w1
    0xD4000001, // svc #0
];

#[test]
fn interpreter_multiplies_divides_shifts_and_counts() {
    for (a, b, acc) in [
        (0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210u64, 7u64),
        (u64::MAX, 3, 100),
        // The most negative number divided by -1, at 64 bits and then at 32.
        (0x8000_0000_0000_0000, u64::MAX, 5),
        (0x8000_0000, 0xFFFF_FFFF, 0),
        // Division by zero.
        (12345, 0, 9),
        (0, 0x41, 1),
        (0xFFFF_FFFF_FFFF_FF00, 0x8000_0000_0000_0007, u64::MAX),
    ] {
        let mut w = World::from_words(CODE, ARITH);
        w.procs[0].m.cpu.x[1] = a;
        w.procs[0].m.cpu.x[2] = b;
        w.procs[0].m.cpu.x[3] = acc;
        let ev = w.procs[0].m.run(100);
        assert!(matches!(ev, Event::Svc { .. }), "{ev:?}");
        let x = w.procs[0].m.cpu.x;
        let what = format!("with x1 = {a:#x}, x2 = {b:#x}");
        let (a32, b32) = (a as u32, b as u32);
        let (sa, sb) = (a as i64, b as i64);
        let (sa32, sb32) = (a as i32, b as i32);

        assert_eq!(
            x[5],
            ((u128::from(a) * u128::from(b)) >> 64) as u64,
            "umulh {what}"
        );
        assert_eq!(
            x[6],
            ((i128::from(sa) * i128::from(sb)) >> 64) as u64,
            "smulh {what}"
        );
        assert_eq!(x[7], u64::from(a32) * u64::from(b32), "umull {what}");
        assert_eq!(
            x[8],
            (i64::from(sa32) * i64::from(sb32)) as u64,
            "smull {what}"
        );
        assert_eq!(
            x[9],
            acc.wrapping_add(u64::from(a32) * u64::from(b32)),
            "umaddl {what}"
        );
        assert_eq!(
            x[10],
            acc.wrapping_sub((i64::from(sa32) * i64::from(sb32)) as u64),
            "smsubl {what}"
        );
        assert_eq!(x[11], a.checked_div(b).unwrap_or(0), "udiv {what}");
        let sdiv = if sb == 0 { 0 } else { sa.wrapping_div(sb) };
        assert_eq!(x[12], sdiv as u64, "sdiv {what}");
        assert_eq!(
            x[13],
            u64::from(a32.checked_div(b32).unwrap_or(0)),
            "udiv w {what}"
        );
        let sdiv32 = if sb32 == 0 {
            0
        } else {
            sa32.wrapping_div(sb32)
        };
        assert_eq!(x[14], u64::from(sdiv32 as u32), "sdiv w {what}");

        let (by, by32) = ((b % 64) as u32, (b % 32) as u32);
        assert_eq!(x[15], a << by, "lsl {what}");
        assert_eq!(x[16], a >> by, "lsr {what}");
        assert_eq!(x[17], (sa >> by) as u64, "asr {what}");
        assert_eq!(x[18], a.rotate_right(by), "ror {what}");
        assert_eq!(x[19], u64::from(a32 << by32), "lsl w {what}");
        assert_eq!(x[20], u64::from((sa32 >> by32) as u32), "asr w {what}");
        assert_eq!(x[21], u64::from(a32.rotate_right(by32)), "ror w {what}");

        assert_eq!(x[22], u64::from(a.leading_zeros()), "clz {what}");
        assert_eq!(x[23], u64::from(a32.leading_zeros()), "clz w {what}");
        assert_eq!(x[24], a.reverse_bits(), "rbit {what}");
        assert_eq!(x[25], a.swap_bytes(), "rev {what}");
        assert_eq!(x[26], u64::from(a32.swap_bytes()), "rev w {what}");
        let rev16 = |v: u64, pieces: u32| {
            (0..pieces).fold(0u64, |out, i| {
                out | u64::from(((v >> (16 * i)) as u16).swap_bytes()) << (16 * i)
            })
        };
        assert_eq!(x[27], rev16(a, 4), "rev16 {what}");
        assert_eq!(
            x[28],
            u64::from(a32.swap_bytes()) | u64::from(((a >> 32) as u32).swap_bytes()) << 32,
            "rev32 {what}"
        );
        let cls = if sa < 0 {
            sa.leading_ones()
        } else {
            sa.leading_zeros()
        } - 1;
        assert_eq!(x[29], u64::from(cls), "cls {what}");
        let cls32 = if sa32 < 0 {
            sa32.leading_ones()
        } else {
            sa32.leading_zeros()
        } - 1;
        assert_eq!(x[30], u64::from(cls32), "cls w {what}");
        assert_eq!(x[4], u64::from(a32.reverse_bits()), "rbit w {what}");
        assert_eq!(x[0], rev16(u64::from(a32), 2), "rev16 w {what}");
    }
}

/// Conditional select and compare, add and subtract with carry, EXTR and bitfield insert.
const COND: &[u32] = &[
    0xEB02003F, // cmp x1, x2
    0x9A823025, // csel x5, x1, x2, lo
    0x9A823426, // csinc x6, x1, x2, lo
    0xDA823027, // csinv x7, x1, x2, lo
    0xDA823428, // csneg x8, x1, x2, lo
    0x1A9FB7E9, // cset w9, ge
    0xDA9F13EA, // csetm x10, eq
    0x1A81D42B, // cinc w11, w1, gt
    0xFA451822, // ccmp x1, #0x5, #0x2, ne
    0xD53B420C, // mrs x12, NZCV
    0xEB02003F, // cmp x1, x2
    0xBA42B024, // ccmn x1, x2, #0x4, lt
    0xD53B420D, // mrs x13, NZCV
    0x6B02003F, // cmp w1, w2
    0x7A428029, // ccmp w1, w2, #0x9, hi
    0xD53B420E, // mrs x14, NZCV
    0xEB02003F, // cmp x1, x2
    0x9A02002F, // adc x15, x1, x2
    0xDA020030, // sbc x16, x1, x2
    0x3A020031, // adcs w17, w1, w2
    0xD53B4212, // mrs x18, NZCV
    0xEB02003F, // cmp x1, x2
    0xFA020033, // sbcs x19, x1, x2
    0xD53B4214, // mrs x20, NZCV
    0x93C23035, // extr x21, x1, x2, #0xc
    0x13811C36, // ror w22, w1, #0x7
    0xB3782C37, // bfi x23, x1, #8, #12
    0xB3445C38, // bfxil x24, x1, #4, #20
    0x33040C39, // bfi w25, w1, #28, #4
    0x13827C3A, // extr w26, w1, w2, #0x1f
    0xD4000001, // svc #0
];

fn low(v: u64, bits: u32) -> u64 {
    if bits == 32 { v & 0xFFFF_FFFF } else { v }
}

fn signed(v: u64, bits: u32) -> i128 {
    if bits == 32 {
        i128::from(v as u32 as i32)
    } else {
        i128::from(v as i64)
    }
}

fn pack_nzcv(r: u64, bits: u32, c: bool, v: bool) -> u64 {
    ((r >> (bits - 1) & 1) << 31)
        | (u64::from(r == 0) << 30)
        | (u64::from(c) << 29)
        | (u64::from(v) << 28)
}

/// NZCV after `a + b + carry` at this width, worked out with wide arithmetic.
fn add_flags(a: u64, b: u64, carry: bool, bits: u32) -> u64 {
    let (a, b) = (low(a, bits), low(b, bits));
    let exact = u128::from(a) + u128::from(b) + u128::from(carry);
    let r = low(exact as u64, bits);
    let s = signed(a, bits) + signed(b, bits) + i128::from(carry);
    pack_nzcv(r, bits, exact >> bits != 0, s != signed(r, bits))
}

/// NZCV after `a - b - borrow` at this width; C means that nothing was borrowed.
fn sub_flags(a: u64, b: u64, borrow: bool, bits: u32) -> u64 {
    let (a, b) = (low(a, bits), low(b, bits));
    let exact = i128::from(a) - i128::from(b) - i128::from(borrow);
    let r = low(exact as u64, bits);
    let s = signed(a, bits) - signed(b, bits) - i128::from(borrow);
    pack_nzcv(r, bits, exact >= 0, s != signed(r, bits))
}

#[test]
fn interpreter_selects_compares_and_carries() {
    const OLD: u64 = 0xA5A5_A5A5_A5A5_A5A5;
    for (a, b) in [
        (1u64, 2u64),
        (2, 1),
        (5, 5),
        (u64::MAX, 1),
        (0x8000_0000_0000_0000, 1),
        (0x7FFF_FFFF_FFFF_FFFF, u64::MAX),
        (0x1_0000_0003, 0x2_0000_0001),
        (0xFFFF_FFFF, 0xFFFF_FFFF_0000_0001),
        (0xDEAD_BEEF_0BAD_F00D, 0x0123_4567_89AB_CDEF),
    ] {
        let mut w = World::from_words(CODE, COND);
        let cpu = &mut w.procs[0].m.cpu;
        cpu.x[1] = a;
        cpu.x[2] = b;
        for r in 23..=25 {
            cpu.x[r] = OLD;
        }
        let ev = w.procs[0].m.run(100);
        assert!(matches!(ev, Event::Svc { .. }), "{ev:?}");
        let x = w.procs[0].m.cpu.x;
        let what = format!("with x1 = {a:#x}, x2 = {b:#x}");
        let (a32, b32) = (a as u32, b as u32);
        let (sa, sb) = (a as i64, b as i64);
        let lo = a < b;

        assert_eq!(x[5], if lo { a } else { b }, "csel {what}");
        assert_eq!(x[6], if lo { a } else { b.wrapping_add(1) }, "csinc {what}");
        assert_eq!(x[7], if lo { a } else { !b }, "csinv {what}");
        assert_eq!(x[8], if lo { a } else { b.wrapping_neg() }, "csneg {what}");
        assert_eq!(x[9], u64::from(sa >= sb), "cset ge {what}");
        assert_eq!(x[10], if a == b { u64::MAX } else { 0 }, "csetm eq {what}");
        assert_eq!(
            x[11],
            u64::from(if sa > sb { a32.wrapping_add(1) } else { a32 }),
            "cinc gt {what}"
        );

        let ccmp = if a != b {
            sub_flags(a, 5, false, 64)
        } else {
            0x2 << 28
        };
        assert_eq!(x[12], ccmp, "ccmp with an immediate {what}");
        let ccmn = if sa < sb {
            add_flags(a, b, false, 64)
        } else {
            0x4 << 28
        };
        assert_eq!(x[13], ccmn, "ccmn {what}");
        let ccmp32 = if a32 > b32 {
            sub_flags(a, b, false, 32)
        } else {
            0x9 << 28
        };
        assert_eq!(x[14], ccmp32, "ccmp w {what}");

        // `cmp x1, x2` leaves C set when nothing was borrowed.
        let carry = a >= b;
        assert_eq!(
            x[15],
            a.wrapping_add(b).wrapping_add(u64::from(carry)),
            "adc {what}"
        );
        assert_eq!(
            x[16],
            a.wrapping_sub(b).wrapping_sub(u64::from(!carry)),
            "sbc {what}"
        );
        assert_eq!(
            x[17],
            u64::from(a32.wrapping_add(b32).wrapping_add(u32::from(carry))),
            "adcs w {what}"
        );
        assert_eq!(x[18], add_flags(a, b, carry, 32), "flags of adcs w {what}");
        assert_eq!(
            x[19],
            a.wrapping_sub(b).wrapping_sub(u64::from(!carry)),
            "sbcs {what}"
        );
        assert_eq!(x[20], sub_flags(a, b, !carry, 64), "flags of sbcs {what}");

        assert_eq!(x[21], (b >> 12) | (a << 52), "extr {what}");
        assert_eq!(x[22], u64::from(a32.rotate_right(7)), "ror w, #7 {what}");
        assert_eq!(
            x[23],
            (OLD & !(0xFFF << 8)) | ((a & 0xFFF) << 8),
            "bfi {what}"
        );
        assert_eq!(
            x[24],
            (OLD & !0xF_FFFF) | ((a >> 4) & 0xF_FFFF),
            "bfxil {what}"
        );
        assert_eq!(
            x[25],
            u64::from((OLD as u32 & 0x0FFF_FFFF) | (a32 & 0xF) << 28),
            "bfi w {what}"
        );
        assert_eq!(x[26], u64::from((b32 >> 31) | (a32 << 1)), "extr w {what}");
    }
}

/// Loads and stores with a register offset (plain, scaled, and with a zero- or sign-extended
/// 32-bit index) and the loads that sign-extend.
const MEM: &[u32] = &[
    0x10000403, // adr x3, data
    0xD2800024, // mov x4, #0x1
    0x38646865, // ldrb w5, [x3, x4]
    0x78647866, // ldrh w6, [x3, x4, lsl #1]
    0xB8647867, // ldr w7, [x3, x4, lsl #2]
    0xF8647868, // ldr x8, [x3, x4, lsl #3]
    0xF8645869, // ldr x9, [x3, w4, uxtw #3]
    0x128000EA, // mov w10, #-0x8
    0x9100406B, // add x11, x3, #0x10
    0xF86AC96C, // ldr x12, [x11, w10, sxtw]
    0x38A4686D, // ldrsb x13, [x3, x4]
    0x78E4786E, // ldrsh w14, [x3, x4, lsl #1]
    0xB8A4786F, // ldrsw x15, [x3, x4, lsl #2]
    0x39C01C70, // ldrsb w16, [x3, #0x7]
    0x79800C71, // ldrsh x17, [x3, #0x6]
    0xB9800472, // ldrsw x18, [x3, #0x4]
    0xAA0303F3, // mov x19, x3
    0xB8804674, // ldrsw x20, [x19], #0x4
    0xB89FC275, // ldursw x21, [x19, #-0x4]
    0x69405C76, // ldpsw x22, x23, [x3]
    0x38C07C78, // ldrsb w24, [x3, #0x7]!
    0xD1001C63, // sub x3, x3, #0x7
    0xD2800059, // mov x25, #0x2
    0xB8397865, // str w5, [x3, x25, lsl #2]
    0x38396867, // strb w7, [x3, x25]
    0x78397865, // strh w5, [x3, x25, lsl #1]
    0xF8397868, // str x8, [x3, x25, lsl #3]
    0xF940007A, // ldr x26, [x3]
    0xF940047B, // ldr x27, [x3, #0x8]
    0xF940087C, // ldr x28, [x3, #0x10]
    0xF864F87D, // ldr x29, [x3, x4, sxtx #3]
    0xD4000001, // svc #0
    0x44332211, // data: .quad 0x8877665544332211
    0x88776655, 0xBBAA9980, //       .quad 0xFFEEDDCCBBAA9980
    0xFFEEDDCC, 0x00000000, //       .quad 0
    0x00000000,
];

#[test]
fn interpreter_loads_and_stores_with_register_offsets_and_sign_extension() {
    let mut w = World::from_words(CODE, MEM);
    let ev = w.procs[0].m.run(100);
    assert!(matches!(ev, Event::Svc { .. }), "{ev:?}");
    let x = w.procs[0].m.cpu.x;
    const SECOND: u64 = 0xFFEE_DDCC_BBAA_9980;
    assert_eq!(
        x[3],
        CODE + 0x80,
        "the write-back of ldrsb is undone by the sub"
    );
    assert_eq!(x[5], 0x22, "ldrb with a register offset");
    assert_eq!(x[6], 0x4433, "ldrh, index scaled by 2");
    assert_eq!(x[7], 0x8877_6655, "ldr w, index scaled by 4");
    assert_eq!(x[8], SECOND, "ldr x, index scaled by 8");
    assert_eq!(x[9], SECOND, "a zero-extended 32-bit index");
    assert_eq!(x[12], SECOND, "a sign-extended 32-bit index of -8");
    assert_eq!(x[13], 0x22, "ldrsb of a positive byte");
    assert_eq!(x[14], 0x4433, "ldrsh of a positive half");
    assert_eq!(x[15], 0xFFFF_FFFF_8877_6655, "ldrsw with a register offset");
    assert_eq!(x[16], 0xFFFF_FF88, "ldrsb into a W register clears the top");
    assert_eq!(x[17], 0xFFFF_FFFF_FFFF_8877, "ldrsh into an X register");
    assert_eq!(
        x[18], 0xFFFF_FFFF_8877_6655,
        "ldrsw with an immediate offset"
    );
    assert_eq!(x[19], CODE + 0x84, "post-index write-back");
    assert_eq!(x[20], 0x4433_2211, "ldrsw, post-indexed");
    assert_eq!(x[21], 0x4433_2211, "ldursw");
    assert_eq!(
        (x[22], x[23]),
        (0x4433_2211, 0xFFFF_FFFF_8877_6655),
        "ldpsw"
    );
    assert_eq!(x[24], 0xFFFF_FF88, "ldrsb, pre-indexed");
    assert_eq!(x[26], 0x8877_0022_4455_2211, "strb at +2, strh at +4");
    assert_eq!(x[27], 0xFFEE_DDCC_0000_0022, "str w at +8");
    assert_eq!(x[28], SECOND, "str x at +16");
    assert_eq!(x[29], x[27], "ldr with an X index scaled by 8");
}
