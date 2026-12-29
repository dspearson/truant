//! B2: hook conditions. `bit_set` means ALL bits of the mask are set
//! (`(reg & mask) == mask`) and `bit_clear` means all of them are clear
//! (`(reg & mask) == 0`), for every mask, including the ones that do not fit a
//! sign-extended 32-bit immediate.
//!
//! The trampoline used to test `rax` against the mask with `test rax, imm32`, which
//! (a) only checks that ANY mask bit is set for `bit_set`, and (b) sign-extends masks
//! from 0x8000_0000 up, so they also tested bits 32..63.
//!
//! Each case rewrites one hook with one condition and runs the program once with many
//! argument values; the program reports which calls the hook fired for, and the test
//! compares that with the expected predicate evaluated in Rust. A hook that fires sets the
//! argument to a marker value the function recognises.
//!
//! Run with: cargo test --test hook_condition_e2e -- --test-threads=1

// The handlers are x86 machine code and the programs are built for the host: this runs
// where it was verified, on x86-64 Linux (the Windows cases run there too, under Wine).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;
mod hook_probe;

use common::*;
use hook_probe::*;

/// What a firing hook stores in the argument register; no tested value equals it.
const MARK: u64 = 0xA5A5_A5A5_DEAD_BEEF;

#[derive(Clone, Copy, Debug)]
enum Op {
    Eq,
    Ne,
    Gt,
    Gte,
    Lt,
    Lte,
    BitSet,
    BitClear,
}

impl Op {
    fn name(self) -> &'static str {
        match self {
            Op::Eq => "eq",
            Op::Ne => "ne",
            Op::Gt => "gt",
            Op::Gte => "gte",
            Op::Lt => "lt",
            Op::Lte => "lte",
            Op::BitSet => "bit_set",
            Op::BitClear => "bit_clear",
        }
    }

    /// The predicate the README documents, on unsigned 64-bit values.
    fn holds(self, reg: u64, value: u64) -> bool {
        match self {
            Op::Eq => reg == value,
            Op::Ne => reg != value,
            Op::Gt => reg > value,
            Op::Gte => reg >= value,
            Op::Lt => reg < value,
            Op::Lte => reg <= value,
            Op::BitSet => reg & value == value,
            Op::BitClear => reg & value == 0,
        }
    }
}

/// Argument values worth trying against `value`: the value itself and its neighbours,
/// single bits at the interesting positions, and the all-zero / all-one patterns.
fn interesting_values(value: u64, bits: u32) -> Vec<u64> {
    let full = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut v = vec![
        0,
        1,
        full,
        value,
        !value & full,
        value.wrapping_add(1) & full,
        value.wrapping_sub(1) & full,
        value & (value.wrapping_sub(1)), // value without its lowest set bit
        value | 1,
        value & 0xAAAA_AAAA_AAAA_AAAA,
        value & 0x5555_5555_5555_5555,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFF,
        1 << 31,
    ];
    if bits == 64 {
        v.extend([
            0x1_0000_0000,
            1 << 63,
            (1 << 63) | value,
            u64::MAX ^ (1 << 63),
            1 << 32,
        ]);
    }
    v.iter_mut().for_each(|x| *x &= full);
    v.sort_unstable();
    v.dedup();
    v.retain(|&x| x != MARK && x != MARK & 0xFFFF_FFFF);
    v
}

// ---------------------------------------------------------------------------
// Native x86-64 (ELF)
// ---------------------------------------------------------------------------

const PROGRAM: &str = r#"
#include <stdio.h>
#include <stdlib.h>
__attribute__((noinline)) unsigned long probe(unsigned long x) {
    return x == 0xA5A5A5A5DEADBEEFul ? 1ul : 0ul;
}
int main(int argc, char **argv) {
    unsigned long fired = 0;
    for (int i = 1; i < argc && i <= 64; i++)
        if (probe(strtoull(argv[i], 0, 16)) == 1) fired |= 1ul << (i - 1);
    printf("%lx\n", fired);
    return 0;
}
"#;

/// mov rax, MARK ; mov [rdi+0x28], rax ; ret   (rdi = RegContext*, +0x28 = rdi)
fn mark_shellcode_sysv() -> Vec<u8> {
    let mut v = vec![0x48, 0xB8];
    v.extend(MARK.to_le_bytes());
    v.extend([0x48, 0x89, 0x47, 0x28, 0xC3]);
    v
}

fn fired_set(stdout: &str) -> u64 {
    u64::from_str_radix(stdout.trim(), 16).unwrap_or_else(|_| panic!("bad output {stdout:?}"))
}

/// Rewrite `input` with a pre hook on `probe` guarded by `register op value`, run it with
/// `args` and return which of them fired the hook.
fn fired_with(
    input: &std::path::Path,
    td: &std::path::Path,
    op: Op,
    value: u64,
    args: &[u64],
) -> u64 {
    let va = find_symbol_va(input, "probe").expect("probe not found");
    let toml = format!(
        "[[hook]]\ntarget = \"0x{va:x}\"\nmode = \"pre\"\nshellcode = {}\n\
         condition = {{ register = \"rdi\", op = \"{}\", value = {value} }}\n",
        toml_bytes(&mark_shellcode_sysv()),
        op.name(),
    );
    let hooks = write_hooks(td, "cond", &toml);
    let output = bin_path(td, "cond_out");
    rewrite_no_cov(input, &output, &hooks);
    let out = output_retrying(
        std::process::Command::new(&output).args(args.iter().map(|a| format!("{a:x}"))),
    );
    assert_eq!(out.status.code(), Some(0), "hooked program failed");
    fired_set(&String::from_utf8_lossy(&out.stdout))
}

fn check_op(op: Op, values: &[u64]) {
    let td = test_dir();
    let input = compile_bin_flags(td.path(), "cond_prog", PROGRAM, &["-O1"]);
    let mut failures = Vec::new();
    for &value in values {
        // The TOML parser delivers integers up to u64::MAX as written (`value = 1844...`).
        let args = interesting_values(value, 64);
        assert!(args.len() <= 64);
        let fired = fired_with(&input, td.path(), op, value, &args);
        for (i, &arg) in args.iter().enumerate() {
            let got = fired >> i & 1 == 1;
            let want = op.holds(arg, value);
            if got != want {
                failures.push(format!(
                    "{} {value:#x}: reg {arg:#x} fired={got}, expected {want}",
                    op.name()
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{:#?}", failures);
}

/// Masks: none, single bits (low, byte, the 31st, the 32nd, the 62nd, the 63rd), several
/// bits, masks that a sign-extended imm32 would corrupt, and all 64 bits.
const MASKS: &[u64] = &[
    0,
    1,
    0x80,
    0xFF00,
    0x7FFF_FFFF,
    0x8000_0000,
    0x8000_0001,
    0xC000_0000,
    0xFFFF_FFFF,
    0x1_0000_0000,
    0x1_8000_0000,
    0x1234_5678_9ABC_DEF0,
    0x4000_0000_0000_0000,
    0x7FFF_FFFF_FFFF_FFFF,
    // The top bit and everything above the sign-extension boundary of an imm32.
    0x8000_0000_0000_0000,
    0x8000_0000_0000_0001,
    0xFFFF_FFFF_8000_0000,
    0xFFFF_FFFF_FFFF_FFFF,
];

#[test]
fn bit_set_needs_every_bit_of_the_mask() {
    check_op(Op::BitSet, MASKS);
}

#[test]
fn bit_clear_needs_every_bit_of_the_mask_clear() {
    check_op(Op::BitClear, MASKS);
}

#[test]
fn comparisons_are_unsigned_and_64_bit() {
    let values = [
        0,
        0x7FFF_FFFF,
        0x8000_0000,
        0x1_0000_0000,
        0x8000_0000_0000_0000,
        u64::MAX,
    ];
    for op in [Op::Eq, Op::Ne, Op::Gt, Op::Gte, Op::Lt, Op::Lte] {
        check_op(op, &values);
    }
}

// ---------------------------------------------------------------------------
// Windows x64 and x86 under wine (32-bit masks only on x86)
// ---------------------------------------------------------------------------

fn win_program(bits32: bool) -> String {
    if bits32 {
        // fastcall: the first argument is in ecx, which a condition can name.
        r#"
#include <stdio.h>
#include <stdlib.h>
__attribute__((noinline, fastcall)) unsigned probe(unsigned x) {
    return x == 0xDEADBEEFu ? 1u : 0u;
}
int main(int argc, char **argv) {
    unsigned long long fired = 0;
    for (int i = 1; i < argc && i <= 64; i++)
        if (probe((unsigned)strtoul(argv[i], 0, 16)) == 1) fired |= 1ull << (i - 1);
    printf("%llx\n", fired);
    return 0;
}
"#
        .to_string()
    } else {
        r#"
#include <stdio.h>
#include <stdlib.h>
__attribute__((noinline)) unsigned long long probe(unsigned long long x) {
    return x == 0xA5A5A5A5DEADBEEFull ? 1ull : 0ull;
}
int main(int argc, char **argv) {
    unsigned long long fired = 0;
    for (int i = 1; i < argc && i <= 64; i++)
        if (probe(strtoull(argv[i], 0, 16)) == 1) fired |= 1ull << (i - 1);
    printf("%llx\n", fired);
    return 0;
}
"#
        .to_string()
    }
}

fn run_windows(bits32: bool) {
    let (gcc, have_compiler) = if bits32 {
        ("i686-w64-mingw32-gcc", mingw32_available())
    } else {
        ("x86_64-w64-mingw32-gcc", mingw_available())
    };
    if !have_compiler || !wine_available() {
        eprintln!("SKIP: needs {gcc} and wine");
        return;
    }
    let td = test_dir();
    let input = mingw_compile(gcc, td.path(), "cond_win", &win_program(bits32)).expect("compile");
    let probe_symbol = if bits32 { "@probe@4" } else { "probe" };
    let va = find_symbol_va(&input, probe_symbol).expect("probe not found");
    let (reg, mark_shellcode): (&str, Vec<u8>) = if bits32 {
        // RegContext.ecx is at +24; the handler gets the context at [esp+4].
        // mov eax,[esp+4]; mov dword [eax+24], 0xDEADBEEF; ret
        (
            "ecx",
            vec![
                0x8B, 0x44, 0x24, 0x04, 0xC7, 0x40, 24, 0xEF, 0xBE, 0xAD, 0xDE, 0xC3,
            ],
        )
    } else {
        // mov rax, MARK; mov [rcx+0x10], rax; ret   (RegContext.rcx is at +16)
        let mut v = vec![0x48, 0xB8];
        v.extend(MARK.to_le_bytes());
        v.extend([0x48, 0x89, 0x41, 0x10, 0xC3]);
        ("rcx", v)
    };
    // Each mask costs two wine starts; keep the list to the shapes that matter: several
    // bits, the bit that a sign-extended imm32 would smear, all 32 bits, and (x64) bits
    // above 32, up to all 64.
    let masks: &[u64] = if bits32 {
        &[0xF0, 0x8000_0000, 0xFFFF_FFFF]
    } else {
        &[
            0xF0,
            0x8000_0000,
            0xFFFF_FFFF,
            0x1_0000_0000,
            0x8000_0000_0000_0001,
            u64::MAX,
        ]
    };
    let mut failures = Vec::new();
    for op in [Op::BitSet, Op::BitClear] {
        for &mask in masks {
            let args: Vec<u64> = interesting_values(mask, if bits32 { 32 } else { 64 })
                .into_iter()
                .filter(|&x| !bits32 || x != 0xDEAD_BEEF)
                .collect();
            let toml = format!(
                "[[hook]]\ntarget = \"0x{va:x}\"\nmode = \"pre\"\nshellcode = {}\n\
                 condition = {{ register = \"{reg}\", op = \"{}\", value = {mask} }}\n",
                toml_bytes(&mark_shellcode),
                op.name(),
            );
            let hooks = write_hooks(td.path(), "cond_win", &toml);
            let output = td.path().join("cond_win_out.exe");
            let result = rewrite_pe_no_cov(&input, &output, &hooks);
            assert!(result.hooks_applied >= 1, "no hook applied");
            // `wine64` is what the test asked for above, and it starts the 32-bit images
            // as well (the other PE tests rely on it).
            let run = std::process::Command::new("wine64")
                .arg(&output)
                .args(args.iter().map(|a| format!("{a:x}")))
                .env("WINEDEBUG", "-all")
                .env("WINEDLLOVERRIDES", "winedbg.exe=d")
                .output()
                .expect("wine");
            let fired = fired_set(&String::from_utf8_lossy(&run.stdout));
            for (i, &arg) in args.iter().enumerate() {
                let (got, want) = (fired >> i & 1 == 1, op.holds(arg, mask));
                if got != want {
                    failures.push(format!(
                        "{} {mask:#x}: reg {arg:#x} fired={got}, expected {want}",
                        op.name()
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{:#?}", failures);
}

#[test]
fn windows_x64_bit_conditions() {
    run_windows(false);
}

#[test]
fn windows_x86_bit_conditions() {
    run_windows(true);
}
