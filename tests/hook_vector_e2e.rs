//! B5: a hook handler may use AVX, and the hooked code must get its vector registers back.
//!
//! The x86-64 trampolines saved xmm0..xmm15 (128 bits each) around a handler call, the
//! 32-bit ones nothing. Whatever a handler did to the upper halves of the ymm registers
//! was therefore visible in the hooked code: a handler written with AVX, and every handler
//! that calls the string and memory functions of the C library (the AVX2 variants in glibc
//! end with `vzeroupper`, which zeroes the upper half of all sixteen registers).
//!
//! The fixture is assembly, so that the registers are live exactly where the hooks are.
//! It has `SLOTS` copies of three functions, one copy for each case of a test, so that one
//! rewritten program serves all of them (starting wine is the expensive part):
//!
//! * `carry<n>(src, dst)` loads five ymm registers from `src`, runs over a five-byte hook
//!   window (`window<n>`) in the middle of the function and stores the registers to `dst`;
//! * `through<n>(src, dst)` does the same around a call of `victim<n>`, the way a vector
//!   return value (or a register that the caller simply still needs) is live across a call.
//!
//! For each of them it prints `dst` and what was in `rax` afterwards. With a hook that is
//! invisible to the hooked code `dst` equals `src`. The handlers are shellcode that
//! overwrites whole ymm registers, or ends in `vzeroupper`, for every kind of hook that
//! calls a handler. Linux x86-64 runs natively, Windows x64 and Windows x86 under wine.
//!
//! Run with: cargo test --test hook_vector_e2e -- --test-threads=1

#![cfg(target_arch = "x86_64")]

mod common;
mod hook_probe;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;
use hook_probe::*;

/// The fixture carries this many ymm registers, 32 bytes each.
const LANES: usize = 5;
const LANE: usize = 32;

/// The fixture has this many copies of each of its functions.
const SLOTS: usize = 6;

/// `vzeroupper; ret`: how the AVX2 string functions of glibc end.
const VZEROUPPER: &[u8] = &[0xC5, 0xF8, 0x77, 0xC3];

/// Overwrites whole registers, both halves, with AVX instructions (no AVX2 needed):
/// `vxorps` zeroes ymm0, ymm2, ymm5 and ymm8; `vcmptrueps` sets every bit of ymm1, ymm4,
/// ymm7 and ymm15.
const CLOBBER_YMM: &[u8] = &[
    0xC5, 0xFC, 0x57, 0xC0, // vxorps     ymm0, ymm0, ymm0
    0xC5, 0xF4, 0xC2, 0xC9, 0x0F, // vcmptrueps ymm1, ymm1, ymm1
    0xC5, 0xEC, 0x57, 0xD2, // vxorps     ymm2, ymm2, ymm2
    0xC5, 0xDC, 0xC2, 0xE4, 0x0F, // vcmptrueps ymm4, ymm4, ymm4
    0xC5, 0xD4, 0x57, 0xED, // vxorps     ymm5, ymm5, ymm5
    0xC5, 0xC4, 0xC2, 0xFF, 0x0F, // vcmptrueps ymm7, ymm7, ymm7
    0xC4, 0x41, 0x3C, 0x57, 0xC0, // vxorps     ymm8, ymm8, ymm8
    0xC4, 0x41, 0x04, 0xC2, 0xFF, 0x0F, // vcmptrueps ymm15, ymm15, ymm15
    0xC3, // ret
];

/// The 32-bit counterpart (there is no ymm8 in 32-bit code, and no three-byte VEX prefix
/// that could name it): zeroes ymm0, ymm2 and ymm7, sets every bit of ymm1 and ymm5.
const CLOBBER_YMM_X86: &[u8] = &[
    0xC5, 0xFC, 0x57, 0xC0, // vxorps     ymm0, ymm0, ymm0
    0xC5, 0xF4, 0xC2, 0xC9, 0x0F, // vcmptrueps ymm1, ymm1, ymm1
    0xC5, 0xEC, 0x57, 0xD2, // vxorps     ymm2, ymm2, ymm2
    0xC5, 0xD4, 0xC2, 0xED, 0x0F, // vcmptrueps ymm5, ymm5, ymm5
    0xC5, 0xC4, 0x57, 0xFF, // vxorps     ymm7, ymm7, ymm7
    0xC3, // ret
];

/// Values that the context-editing handler stores in two xmm registers.
const PATTERN_A: u64 = 0x1122_3344_5566_7788;
const PATTERN_B: u64 = 0x99AA_BBCC_DDEE_FF00;

/// What `victim<n>` returns.
const VICTIM_RESULT: i32 = 7;

/// One way of building and running the fixture.
struct Platform {
    name: &'static str,
    /// The ymm registers of the fixture, in the order of their lanes in `src` and `dst`.
    registers: [u8; LANES],
    /// The registers that hold `src` and `dst` (32-bit code loads them from the stack),
    /// and the callee-saved register that keeps `dst` across the call in `through<n>`.
    src: &'static str,
    dst: &'static str,
    saved: &'static str,
    bits32: bool,
    /// What C symbols are called in assembly.
    symbol_prefix: &'static str,
    /// The cross compiler, or `None` for the native one.
    mingw: Option<&'static str>,
}

#[cfg(target_os = "linux")]
const SYSV: Platform = Platform {
    name: "System V x86-64",
    registers: [0, 1, 7, 8, 15],
    src: "rdi",
    dst: "rsi",
    saved: "rbx",
    bits32: false,
    symbol_prefix: "",
    mingw: None,
};

/// Windows x64. xmm6-15 are callee-saved there, so the fixture keeps to the others.
const WIN64: Platform = Platform {
    name: "Windows x64",
    registers: [0, 1, 2, 4, 5],
    src: "rcx",
    dst: "rdx",
    saved: "rbx",
    bits32: false,
    symbol_prefix: "",
    mingw: Some("x86_64-w64-mingw32-gcc"),
};

const WIN32: Platform = Platform {
    name: "Windows x86",
    registers: [0, 1, 2, 5, 7],
    src: "ecx",
    dst: "edx",
    saved: "ebx",
    bits32: true,
    symbol_prefix: "_",
    mingw: Some("i686-w64-mingw32-gcc"),
};

impl Platform {
    /// The C source of the fixture.
    fn source(&self) -> String {
        let p = self.symbol_prefix;
        let load = |from: &str| -> Vec<String> {
            (self.registers.iter().enumerate())
                .map(|(lane, r)| format!("vmovdqu {}(%{from}), %ymm{r}", lane * LANE))
                .collect()
        };
        let store = |to: &str| -> Vec<String> {
            (self.registers.iter().enumerate())
                .map(|(lane, r)| format!("vmovdqu %ymm{r}, {}(%{to})", lane * LANE))
                .collect()
        };
        let asm = |lines: &[String]| -> String {
            lines
                .iter()
                .map(|line| format!("        \"{line}\\n\\t\"\n"))
                .collect()
        };

        let mut functions = String::new();
        let mut table = Vec::new();
        for n in 0..SLOTS {
            let mut carry = Vec::new();
            if self.bits32 {
                carry.push(format!("mov 4(%esp), %{}", self.src));
                carry.push(format!("mov 8(%esp), %{}", self.dst));
            }
            carry.extend(load(self.src));
            carry.push("xor %eax, %eax".to_string());
            carry.push(format!(".globl {p}window{n}"));
            if self.mingw.is_none() {
                carry.push(format!(".type window{n}, @function")); // ELF only
            }
            carry.push(format!("{p}window{n}:"));
            carry.push(".byte 0x0f,0x1f,0x44,0x00,0x00".to_string()); // the hook window
            carry.extend(store(self.dst));
            carry.push("vzeroupper".to_string());
            carry.push("ret".to_string());

            let mut through = vec![format!("push %{}", self.saved)];
            if self.bits32 {
                through.push(format!("mov 8(%esp), %{}", self.src));
                through.push(format!("mov 12(%esp), %{}", self.saved));
            } else {
                through.push(format!("mov %{}, %{}", self.dst, self.saved));
            }
            through.extend(load(self.src));
            through.push("xor %eax, %eax".to_string());
            through.push(format!("call {p}victim{n}"));
            through.extend(store(self.saved));
            through.push("vzeroupper".to_string());
            through.push(format!("pop %{}", self.saved));
            through.push("ret".to_string());

            functions.push_str(&format!(
                r#"
__attribute__((naked, noinline)) int carry{n}(const unsigned char *src, unsigned char *dst) {{
    __asm__ volatile(
{carry}    );
}}
__attribute__((naked, noinline)) int victim{n}(void) {{
    __asm__ volatile(
        ".byte 0x0f,0x1f,0x44,0x00,0x00\n\t"   /* the hook window */
        "mov ${VICTIM_RESULT}, %eax\n\t"
        "ret");
}}
__attribute__((naked, noinline)) int through{n}(const unsigned char *src, unsigned char *dst) {{
    __asm__ volatile(
{through}    );
}}
"#,
                carry = asm(&carry),
                through = asm(&through),
            ));
            table.push(format!("carry{n}, through{n}"));
        }
        format!(
            r#"
#include <stdio.h>
#include <string.h>
{functions}
int main(void) {{
    static int (*const function[])(const unsigned char *, unsigned char *) = {{
        {table}
    }};
    unsigned char src[{size}], dst[{size}];
    int i, k, rax;
    for (i = 0; i < {size}; i++) src[i] = (unsigned char)(i + 1);
    for (k = 0; k < {count}; k++) {{
        memset(dst, 0, sizeof dst);
        rax = function[k](src, dst);
        printf("%c%d ", k % 2 ? 'v' : 'w', k / 2);
        for (i = 0; i < {size}; i++) printf("%02x", dst[i]);
        printf(" %d\n", rax);
        fflush(stdout);
    }}
    return 0;
}}
"#,
            table = table.join(",\n        "),
            size = LANES * LANE,
            count = 2 * SLOTS,
        )
    }

    /// Whether the tools for this platform are there; prints why not.
    fn available(&self) -> bool {
        if !std::is_x86_feature_detected!("avx") {
            eprintln!("SKIP {}: this CPU has no AVX", self.name);
            return false;
        }
        match self.mingw {
            None => require_tools(&["gcc", "nm"]),
            Some(gcc) => {
                let ok = require_tools(&[gcc, "nm"]) && wine_available();
                if !ok {
                    eprintln!("SKIP {}: needs {gcc} and wine", self.name);
                }
                ok
            }
        }
    }

    /// The handler that overwrites every register of the fixture, both halves.
    fn clobber(&self) -> &'static [u8] {
        if self.bits32 {
            CLOBBER_YMM_X86
        } else {
            CLOBBER_YMM
        }
    }

    /// What `clobber()` leaves in every byte of a register of the fixture.
    fn clobbered_byte(&self, register: u8) -> u8 {
        let (zeroed, set): (&[u8], &[u8]) = if self.bits32 {
            (&[0, 2, 7], &[1, 5])
        } else {
            (&[0, 2, 5, 8], &[1, 4, 7, 15])
        };
        if zeroed.contains(&register) {
            0x00
        } else if set.contains(&register) {
            0xFF
        } else {
            panic!("the handler does not touch ymm{register}")
        }
    }

    /// What the registers hold after the handlers of `hooks` when the trampolines put
    /// back the lower halves only (64-bit) or nothing (32-bit): what the old trampolines
    /// did, and what the new ones do on a CPU without XSAVE.
    fn damage(&self, hooks: &[(&str, &[u8])]) -> Vec<u8> {
        let src = src_bytes();
        let mut dst = src.clone();
        for &(_, handler) in hooks {
            for &register in &self.registers {
                let lane = self.lane(register);
                if handler == VZEROUPPER {
                    dst[lane.start + LANE / 2..lane.end].fill(0);
                } else if handler == self.clobber() {
                    dst[lane].fill(self.clobbered_byte(register));
                } else {
                    panic!("a handler that this test does not know");
                }
            }
        }
        if !self.bits32 {
            for &register in &self.registers {
                let lower = self.lane(register).start..self.lane(register).start + LANE / 2;
                dst[lower.clone()].copy_from_slice(&src[lower]);
            }
        }
        dst
    }

    /// A handler that adds `OK_VALUE` to the saved `rax` when it was entered with an
    /// aligned stack, and `BAD_VALUE` otherwise. It leaves the vector registers alone.
    fn alignment_probe(&self) -> Vec<u8> {
        match (self.bits32, self.mingw) {
            (true, _) => probe_win32(28, Style::Add),
            (false, Some(_)) => probe_win64(0, Style::Add),
            (false, None) => probe_sysv(0, Style::Add),
        }
    }

    /// A handler for a 64-bit trampoline that edits the copies of the xmm registers that
    /// sit below the RegContext (`xmm<n>` is at `RegContext - 256 + 16 * n`), and then
    /// zeroes the upper halves of all ymm registers as `vzeroupper` does:
    ///
    /// * the copy of `xmm<to>` becomes the copy of `xmm<from>`,
    /// * the copy of `xmm<a>` becomes `PATTERN_A` twice, that of `xmm<b>` `PATTERN_B` twice.
    fn slot_edit(&self, from: u8, to: u8, a: u8, b: u8) -> Vec<u8> {
        assert!(!self.bits32, "the 32-bit trampolines keep no copies");
        // The register that holds the RegContext pointer: rcx (1) or rdi (7).
        let base = if self.mingw.is_some() { 1u8 } else { 7u8 };
        let slot = |n: u8, half: i32| (-256 + 16 * i32::from(n) + 8 * half).to_le_bytes();
        let mut code = Vec::new();
        for half in 0..2 {
            code.extend([0x48, 0x8B, 0x80 | base]); // mov rax, [base + slot(from)]
            code.extend(slot(from, half));
            code.extend([0x48, 0x89, 0x80 | base]); // mov [base + slot(to)], rax
            code.extend(slot(to, half));
        }
        for (register, pattern) in [(a, PATTERN_A), (b, PATTERN_B)] {
            code.extend([0x48, 0xB8]); // mov rax, pattern
            code.extend(pattern.to_le_bytes());
            for half in 0..2 {
                code.extend([0x48, 0x89, 0x80 | base]); // mov [base + slot(register)], rax
                code.extend(slot(register, half));
            }
        }
        code.extend(VZEROUPPER);
        code
    }

    /// Where `register` is in `src` and `dst`.
    fn lane(&self, register: u8) -> std::ops::Range<usize> {
        let lane = (self.registers.iter())
            .position(|&r| r == register)
            .unwrap_or_else(|| panic!("ymm{register} is not in the {} fixture", self.name));
        lane * LANE..(lane + 1) * LANE
    }
}

/// What the fixture loads into the registers.
fn src_bytes() -> Vec<u8> {
    (1..=(LANES * LANE) as u8).collect()
}

/// A hook site of the fixture.
#[derive(Clone, Copy, PartialEq)]
enum Site {
    /// `window<n>`, in the middle of `carry<n>`.
    Window = 0,
    /// The entry of `victim<n>`, which `through<n>` calls.
    Victim = 1,
}

/// The hooks on one site, in the order of the hook file: a mode and the shellcode of its
/// handler.
type Hooks<'a> = Vec<(&'a str, &'a [u8])>;

/// One case of a test: hooks on a hook site that no other case uses.
struct Case<'a> {
    name: &'static str,
    site: Site,
    /// Which copy of the functions the case has.
    slot: usize,
    hooks: Hooks<'a>,
}

impl Case<'_> {
    /// Which line of the output of the fixture belongs to the case.
    fn line(&self) -> usize {
        2 * self.slot + self.site as usize
    }
}

/// Give every case a copy of the functions of its own: the cases at a window get
/// `window0`, `window1` and so on in their order, and likewise those at a victim.
fn cases<'a>(list: Vec<(&'static str, Site, Hooks<'a>)>) -> Vec<Case<'a>> {
    let mut next = [0; 2];
    list.into_iter()
        .map(|(name, site, hooks)| {
            let slot = next[site as usize];
            next[site as usize] += 1;
            assert!(slot < SLOTS, "{name}: the fixture has {SLOTS} copies only");
            Case {
                name,
                site,
                slot,
                hooks,
            }
        })
        .collect()
}

/// How many handlers the cases have between them.
fn handlers(cases: &[Case]) -> usize {
    cases.iter().map(|case| case.hooks.len()).sum()
}

/// The compiled fixture and the addresses of its hook sites.
struct Fixture {
    platform: &'static Platform,
    dir: tempfile::TempDir,
    input: PathBuf,
    /// The addresses of `window<n>` and of `victim<n>`.
    sites: [Vec<u64>; 2],
}

impl Fixture {
    fn build(platform: &'static Platform) -> Fixture {
        let dir = test_dir();
        let source = platform.source();
        let input = match platform.mingw {
            None => compile_bin_flags(dir.path(), "vec", &source, &["-O0"]),
            Some(gcc) => mingw_compile(gcc, dir.path(), "vec", &source)
                .unwrap_or_else(|| panic!("{gcc} cannot compile the fixture")),
        };
        let sites = ["window", "victim"].map(|name| {
            (0..SLOTS)
                .map(|n| {
                    let symbol = format!("{name}{n}");
                    find_symbol_va(&input, &symbol).unwrap_or_else(|| panic!("{symbol} not found"))
                })
                .collect()
        });
        let fixture = Fixture {
            platform,
            dir,
            input,
            sites,
        };
        // Without a hook the registers come through, on both paths.
        let results = fixture
            .run(&fixture.input)
            .unwrap_or_else(|error| panic!("{}: the fixture itself: {error}", platform.name));
        for (line, result) in results.iter().enumerate() {
            let rax = if line % 2 == 0 { 0 } else { VICTIM_RESULT };
            assert_eq!(
                *result,
                (src_bytes(), rax),
                "{}: the fixture itself, line {line}",
                platform.name
            );
        }
        fixture
    }

    /// Run `binary`: `dst` and `rax` as printed for `carry0`, `through0`, `carry1` and so
    /// on, a line each.
    fn run(&self, binary: &Path) -> Result<Vec<(Vec<u8>, i32)>, String> {
        let output = match self.platform.mingw {
            None => run_native(binary),
            Some(_) => Command::new("wine64")
                .arg(binary)
                .env("WINEDEBUG", "-all")
                .output()
                .expect("wine did not start"),
        };
        let stdout = String::from_utf8_lossy(&output.stdout);
        let results: Vec<(Vec<u8>, i32)> = (stdout.lines().enumerate())
            .map_while(|(line, text)| {
                let mut fields = text.split_whitespace();
                let label = format!("{}{}", if line % 2 == 0 { 'w' } else { 'v' }, line / 2);
                if fields.next()? != label {
                    return None;
                }
                let hex = fields.next()?;
                let rax = fields.next()?.parse().ok()?;
                let dst = (0..hex.len() / 2)
                    .map(|i| u8::from_str_radix(hex.get(2 * i..2 * i + 2)?, 16).ok())
                    .collect::<Option<Vec<u8>>>()?;
                (dst.len() == LANES * LANE).then_some((dst, rax))
            })
            .collect();
        if output.status.success() && results.len() == 2 * SLOTS {
            Ok(results)
        } else {
            Err(format!(
                "{}, with the output of {} of {} functions",
                output.status,
                results.len(),
                2 * SLOTS
            ))
        }
    }

    /// Rewrite the fixture with the hooks of all `cases` and return the new program.
    /// `no_xsave` makes it behave as on a CPU without XSAVE.
    fn hook(&self, name: &str, cases: &[Case], no_xsave: bool) -> PathBuf {
        let mut toml = String::new();
        for case in cases {
            let va = self.sites[case.site as usize][case.slot];
            for (mode, shellcode) in &case.hooks {
                toml.push_str(&format!(
                    "[[hook]]\ntarget = \"0x{va:x}\"\nmode = \"{mode}\"\nshellcode = {}\n\n",
                    toml_bytes(shellcode)
                ));
            }
        }
        let config = write_hooks(self.dir.path(), name, &toml);
        let extension = if self.platform.mingw.is_some() {
            ".exe"
        } else {
            ""
        };
        let output = self.dir.path().join(format!("{name}_out{extension}"));
        let result = match self.platform.mingw {
            None => rewrite_no_cov(&self.input, &output, &config),
            Some(_) => rewrite_pe_no_cov(&self.input, &output, &config),
        };
        assert!(result.hooks_applied >= 1, "{name}: no hook was applied");
        if no_xsave {
            assert_eq!(
                force_no_xsave(&output),
                handlers(cases),
                "{name}: one size cache per handler call"
            );
        }
        output
    }

    /// Say where `dst` differs from `expected`: the halves of the registers that are
    /// wrong, and the bytes of the first of them.
    fn difference(&self, expected: &[u8], dst: &[u8]) -> Option<String> {
        let mut wrong = Vec::new();
        let mut first = None;
        for &register in &self.platform.registers {
            let lane = self.platform.lane(register);
            for (half, name) in [(0, "lower"), (1, "upper")] {
                let bytes = lane.start + half * 16..lane.start + half * 16 + 16;
                if dst[bytes.clone()] != expected[bytes.clone()] {
                    wrong.push(format!("ymm{register} {name}"));
                    first.get_or_insert_with(|| {
                        format!(
                            "{:02x?} instead of {:02x?}",
                            &dst[bytes.clone()],
                            &expected[bytes]
                        )
                    });
                }
            }
        }
        first.map(|first| format!("wrong halves: {} (the first is {first})", wrong.join(", ")))
    }
}

/// Run a native binary and capture its output. A file that was written a moment ago can
/// still be "busy" (ETXTBSY) for a short while.
fn run_native(binary: &Path) -> std::process::Output {
    let mut attempts = 0;
    loop {
        match Command::new(binary).output() {
            Err(e) if e.raw_os_error() == Some(26) && attempts < 4 => {
                attempts += 1;
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            result => return result.expect("failed to run the hooked fixture"),
        }
    }
}

/// How the size probe of every handler call ends: `mov eax, edi; ret; mov eax, 1; ret`.
/// The size cache follows it.
const PROBE_TAIL: &[u8] = &[0x89, 0xF8, 0xC3, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3];

/// Where the size caches of the handler calls are in a rewritten program. A cache is a
/// zeroed dword, aligned in memory, somewhere in the seven bytes after the probe that are
/// `int3` otherwise.
fn size_caches(bytes: &[u8]) -> Vec<usize> {
    let mut caches = Vec::new();
    let mut from = 0;
    while let Some(found) = (bytes[from..].windows(PROBE_TAIL.len())).position(|w| w == PROBE_TAIL)
    {
        let window = from + found + PROBE_TAIL.len();
        let pad = (0..4)
            .find(|pad| {
                bytes.get(window..window + 7).is_some_and(|w| {
                    (w.iter().enumerate()).all(|(i, &b)| {
                        b == if (*pad..pad + 4).contains(&i) {
                            0
                        } else {
                            0xCC
                        }
                    })
                })
            })
            .expect("a size cache follows the probe");
        caches.push(window + pad);
        from = window + 7;
    }
    caches
}

/// How many handler calls a rewritten program has (as rewritten: its size caches zero).
fn handler_calls(binary: &Path) -> usize {
    size_caches(&std::fs::read(binary).expect("read the rewritten program")).len()
}

/// Make a rewritten program behave as on a CPU (or under an OS) without XSAVE: store
/// "no XSAVE" (1) in the size cache of every handler call, as the probe would there.
/// Returns the number of handler calls.
fn force_no_xsave(binary: &Path) -> usize {
    let mut bytes = std::fs::read(binary).expect("read the rewritten program");
    let caches = size_caches(&bytes);
    for &cache in &caches {
        bytes[cache] = 1;
    }
    std::fs::write(binary, bytes).expect("write the rewritten program");
    caches.len()
}

/// Every kind of hook that calls a handler, with handlers that destroy vector registers.
fn check_that_handlers_cannot_destroy_vector_registers(platform: &'static Platform) {
    if !platform.available() {
        return;
    }
    let fixture = Fixture::build(platform);
    let clobber = platform.clobber();
    let mut list: Vec<(&str, Site, Hooks)> = vec![
        // In the middle of a function.
        ("pre_vzeroupper", Site::Window, vec![("pre", VZEROUPPER)]),
        ("pre_clobber", Site::Window, vec![("pre", clobber)]),
        ("post_vzeroupper", Site::Window, vec![("post", VZEROUPPER)]),
        ("post_clobber", Site::Window, vec![("post", clobber)]),
        (
            "pre_chain",
            Site::Window,
            vec![("pre", VZEROUPPER), ("pre", clobber)],
        ),
        // At a function that is called with the registers live.
        ("entry_pre", Site::Victim, vec![("pre", clobber)]),
        ("entry_post", Site::Victim, vec![("post", clobber)]),
        ("replace_clobber", Site::Victim, vec![("replace", clobber)]),
        (
            "replace_vzeroupper",
            Site::Victim,
            vec![("replace", VZEROUPPER)],
        ),
        ("return_clobber", Site::Victim, vec![("return", clobber)]),
        (
            "return_vzeroupper",
            Site::Victim,
            vec![("return", VZEROUPPER)],
        ),
    ];
    // The 32-bit chain generator has no mixed pre + post form.
    if !platform.bits32 {
        list.push((
            "pre_post_chain",
            Site::Window,
            vec![("pre", clobber), ("post", VZEROUPPER)],
        ));
    }
    let cases = cases(list);
    let src = src_bytes();

    // What the handlers do is invisible to the hooked code.
    let output = fixture.hook("destroy", &cases, false);
    let results = fixture
        .run(&output)
        .unwrap_or_else(|error| panic!("{}: {error}", platform.name));
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|case| {
            let difference = fixture.difference(&src, &results[case.line()].0)?;
            Some(format!("{}: {difference}", case.name))
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{}: handlers changed the vector registers of the hooked code: {failures:#?}",
        platform.name
    );
    assert_eq!(
        handler_calls(&output),
        handlers(&cases),
        "{}: every hook has its handler call",
        platform.name
    );

    // The same program as on a CPU without XSAVE, which this machine cannot be: the size
    // caches are set by hand to what the probe stores there. Every handler leaves its
    // mark, exactly as it did before the trampolines used XSAVE. (So every handler above
    // did run and did overwrite the registers.)
    let output = fixture.hook("destroy_plain", &cases, true);
    let results = fixture
        .run(&output)
        .unwrap_or_else(|error| panic!("{} without XSAVE: {error}", platform.name));
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|case| {
            let expected = platform.damage(&case.hooks);
            assert_ne!(expected, src, "{}: the handlers do nothing", case.name);
            let difference = fixture.difference(&expected, &results[case.line()].0)?;
            Some(format!("{}: {difference}", case.name))
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{} without XSAVE: the registers are not what the handlers and the plain frame \
         leave: {failures:#?}",
        platform.name
    );
}

#[cfg(target_os = "linux")]
#[test]
fn handlers_cannot_destroy_vector_registers() {
    check_that_handlers_cannot_destroy_vector_registers(&SYSV);
}

#[test]
fn windows_x64_handlers_cannot_destroy_vector_registers() {
    check_that_handlers_cannot_destroy_vector_registers(&WIN64);
}

#[test]
fn windows_x86_handlers_cannot_destroy_vector_registers() {
    check_that_handlers_cannot_destroy_vector_registers(&WIN32);
}

/// The copies of xmm0-15 below the RegContext are still what a handler sees and what the
/// hooked code gets back: an edit takes effect in the lower half of the register, while
/// the upper half stays what the hooked code had (the handler ends with `vzeroupper`).
fn check_that_a_handler_can_edit_xmm_registers(platform: &'static Platform) {
    if !platform.available() {
        return;
    }
    let fixture = Fixture::build(platform);
    let [from, a, _, b, to] = platform.registers;
    let handler = platform.slot_edit(from, to, a, b);

    let src = src_bytes();
    let mut expected = src.clone();
    let lower = |register: u8| {
        let lane = platform.lane(register);
        lane.start..lane.start + 16
    };
    expected.copy_within(lower(from), lower(to).start);
    for (register, pattern) in [(a, PATTERN_A), (b, PATTERN_B)] {
        let twice = [pattern.to_le_bytes(), pattern.to_le_bytes()].concat();
        expected[lower(register)].copy_from_slice(&twice);
    }

    let cases = cases(vec![
        ("edit_pre", Site::Window, vec![("pre", &handler[..])]),
        ("edit_post", Site::Window, vec![("post", &handler[..])]),
        ("edit_return", Site::Victim, vec![("return", &handler[..])]),
    ]);
    let output = fixture.hook("edit", &cases, false);
    let results = fixture
        .run(&output)
        .unwrap_or_else(|error| panic!("{}: {error}", platform.name));
    for case in &cases {
        assert_eq!(
            fixture.difference(&expected, &results[case.line()].0),
            None,
            "{} {}: the edited xmm registers, upper halves untouched",
            platform.name,
            case.name
        );
    }
    assert_eq!(
        handler_calls(&output),
        handlers(&cases),
        "{}",
        platform.name
    );
}

#[cfg(target_os = "linux")]
#[test]
fn a_handler_can_still_edit_xmm_registers_through_the_context() {
    check_that_a_handler_can_edit_xmm_registers(&SYSV);
}

#[test]
fn a_windows_x64_handler_can_still_edit_xmm_registers_through_the_context() {
    check_that_a_handler_can_edit_xmm_registers(&WIN64);
}

/// Both frames of a handler call enter the handler with an aligned stack and return into
/// intact code: the frame with the XSAVE area, and the plain one of a CPU without XSAVE
/// (forced by hand, see `force_no_xsave`). Every handler adds its verdict to `rax`.
fn check_both_frames(platform: &'static Platform) {
    if !platform.available() {
        return;
    }
    let fixture = Fixture::build(platform);
    let probe = platform.alignment_probe();
    let probe = &probe[..];
    let ok = i32::from(OK_VALUE);
    // What `rax` is afterwards: nothing but the verdicts at a window and for a replaced
    // victim, the verdict on top of the result for a victim that returned.
    let mut list: Vec<(&str, Site, Hooks, i32)> = vec![
        ("frame_pre", Site::Window, vec![("pre", probe)], ok),
        ("frame_post", Site::Window, vec![("post", probe)], ok),
        (
            "frame_chain",
            Site::Window,
            vec![("pre", probe), ("pre", probe)],
            2 * ok,
        ),
        ("frame_replace", Site::Victim, vec![("replace", probe)], ok),
        (
            "frame_return",
            Site::Victim,
            vec![("return", probe)],
            VICTIM_RESULT + ok,
        ),
    ];
    // The 32-bit chain generator has no mixed pre + post form.
    if !platform.bits32 {
        list.push((
            "frame_mixed_chain",
            Site::Window,
            vec![("pre", probe), ("post", probe)],
            2 * ok,
        ));
    }
    let verdicts: Vec<i32> = list.iter().map(|case| case.3).collect();
    let cases = cases(
        list.into_iter()
            .map(|(name, site, hooks, _)| (name, site, hooks))
            .collect(),
    );
    let src = src_bytes();

    for no_xsave in [false, true] {
        let name = if no_xsave { "frame_plain" } else { "frame" };
        let output = fixture.hook(name, &cases, no_xsave);
        let results = fixture
            .run(&output)
            .unwrap_or_else(|error| panic!("{} no_xsave={no_xsave}: {error}", platform.name));
        for (case, verdict) in cases.iter().zip(&verdicts) {
            let what = format!("{} {} no_xsave={no_xsave}", platform.name, case.name);
            let (dst, rax) = &results[case.line()];
            assert_eq!(fixture.difference(&src, dst), None, "{what}");
            assert_eq!(
                rax, verdict,
                "{what}: a handler was entered with a misaligned stack, or not at all"
            );
        }
        // (Without XSAVE, `hook` has counted the handler calls while it set their caches.)
        if !no_xsave {
            assert_eq!(
                handler_calls(&output),
                handlers(&cases),
                "{}",
                platform.name
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn handler_frames_with_and_without_xsave() {
    check_both_frames(&SYSV);
}

#[test]
fn windows_x64_handler_frames_with_and_without_xsave() {
    check_both_frames(&WIN64);
}

#[test]
fn windows_x86_handler_frames_with_and_without_xsave() {
    check_both_frames(&WIN32);
}

/// The realistic case: a compiled function with live `__m256i` arguments (in ymm0 and
/// ymm1) and a `__m256i` result, hooked with handlers from a library that use AVX
/// themselves and call the memory functions of the C library.
#[cfg(target_os = "linux")]
#[test]
fn a_library_handler_that_uses_avx_keeps_m256_arguments_and_results() {
    if !std::is_x86_feature_detected!("avx2") || !require_tools(&["gcc"]) {
        eprintln!("SKIP: needs AVX2 and gcc");
        return;
    }
    let td = test_dir();
    let handler_source = td.path().join("vec_handlers.c");
    std::fs::write(
        &handler_source,
        r#"
        #include <string.h>
        static char from[4096], to[4096];
        static void work(void) {
            memset(from, 'x', sizeof from);
            memcpy(to, from, sizeof to);
            __asm__ volatile("vpcmpeqd %%ymm0, %%ymm0, %%ymm0\n\t"
                             "vpxor %%ymm1, %%ymm1, %%ymm1" : : : "xmm0", "xmm1");
        }
        void on_entry(void *regs) { (void)regs; work(); }
        void on_return(void *regs) { (void)regs; work(); }
    "#,
    )
    .unwrap();
    let handlers = td.path().join("vec_handlers.so");
    let status = Command::new("gcc")
        .args(["-shared", "-fPIC", "-O2", "-mavx2", "-fno-builtin", "-o"])
        .arg(&handlers)
        .arg(&handler_source)
        .status()
        .expect("gcc");
    assert!(status.success(), "compile the handler library");

    let input = compile_bin_flags(
        td.path(),
        "vec_m256",
        r#"
        #include <immintrin.h>
        #include <stdio.h>
        volatile int calls;
        __attribute__((noinline)) __m256i add8(__m256i a, __m256i b) {
            calls++;
            return _mm256_add_epi32(a, b);
        }
        int main(void) {
            volatile int base = 1;
            __m256i a = _mm256_setr_epi32(base, base + 1, base + 2, base + 3,
                                          base + 4, base + 5, base + 6, base + 7);
            __m256i b = _mm256_set1_epi32(base * 100);
            int out[8];
            _mm256_storeu_si256((__m256i *)out, add8(a, b));
            for (int i = 0; i < 8; i++) printf("%d ", out[i]);
            printf("\n");
            return 0;
        }
    "#,
        &["-O2", "-mavx2"],
    );
    assert_eq!(
        run_stdout(&input).trim(),
        "101 102 103 104 105 106 107 108",
        "the program itself"
    );

    for (mode, handler) in [("pre", "on_entry"), ("return", "on_return")] {
        let output = bin_path(td.path(), &format!("vec_m256_{mode}"));
        let hooks = write_hooks(
            td.path(),
            &format!("vec_m256_{mode}"),
            &format!(
                "[hooks]\nlibrary = \"{}\"\n\n[[hook]]\ntarget = \"add8\"\nmode = \"{mode}\"\nhandler = \"{handler}\"\n",
                handlers.display()
            ),
        );
        let result = rewrite_no_cov(&input, &output, &hooks);
        assert_eq!(result.hooks_applied, 1, "{mode}");
        let preload = result
            .hook_preload_lib_path
            .expect("a library handler needs the companion library");
        let out = Command::new(&output)
            .env("LD_PRELOAD", &preload)
            .output()
            .expect("run the hooked program");
        assert!(out.status.success(), "{mode}: {:?}", out.status);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "101 102 103 104 105 106 107 108",
            "{mode} hook: the handler changed the __m256i values of the hooked code"
        );
    }
}
