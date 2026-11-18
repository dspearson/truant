//! A small AArch64 interpreter, and a toy operating system around it.
//!
//! Nothing AArch64 can run on the machines this was written on, and the code truant
//! generates for AArch64 (the init code, the forkserver, the persistent-mode wrapper, the
//! coverage trampolines) is hand-assembled machine code with loops, syscalls and several
//! processes. Looking at a disassembly is not enough to trust it, so the tests run it.
//!
//! The interpreter knows the instruction forms truant emits and the integer forms a C
//! compiler uses for the freestanding programs in `tests/fixtures/aarch64` (no floating
//! point, no vector code). Anything else is a fault that names the word and its address, so
//! an instruction it does not know is noticed rather than silently skipped. [`World`] supplies the system calls the generated code
//! makes: `openat`/`read`/`close` of `/proc/self/environ`, `shmat`, `clone` (as fork),
//! `wait4`, `kill`, `getpid`, `exit`/`exit_group`, and the two forkserver pipes (file
//! descriptors 198 and 199), driven by the test as if it were afl-fuzz.
//!
//! The decoder is hand-written from the architecture manual. It is cross-checked in two
//! ways: the encoders in `src/arch/aarch64/asm.rs` are checked against capstone and
//! llvm-mc output, and the emulator's own tests run programs assembled with llvm-mc.

#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

// ---------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------

#[derive(Clone)]
enum Backing {
    Own(Vec<u8>),
    /// Memory that stays shared between a process and the children it forks (SysV shm).
    Shared(Rc<RefCell<Vec<u8>>>),
}

#[derive(Clone)]
struct Region {
    base: u64,
    backing: Backing,
}

impl Region {
    fn len(&self) -> u64 {
        match &self.backing {
            Backing::Own(v) => v.len() as u64,
            Backing::Shared(v) => v.borrow().len() as u64,
        }
    }
}

/// Sparse address space: a few mapped regions.
#[derive(Clone, Default)]
pub struct Mem {
    regions: Vec<Region>,
}

impl Mem {
    pub fn map(&mut self, base: u64, data: Vec<u8>) {
        self.regions.push(Region {
            base,
            backing: Backing::Own(data),
        });
    }

    pub fn map_zeroed(&mut self, base: u64, len: usize) {
        self.map(base, vec![0; len]);
    }

    pub fn map_shared(&mut self, base: u64, data: Rc<RefCell<Vec<u8>>>) {
        self.regions.push(Region {
            base,
            backing: Backing::Shared(data),
        });
    }

    /// Map `data` at `base` over `len` bytes that are mapped already, the way a mapping
    /// at a fixed address replaces what was there. The bytes must lie in one region of
    /// the process's own memory; what that region holds before and behind them stays.
    pub fn map_shared_over(
        &mut self,
        base: u64,
        len: usize,
        data: Rc<RefCell<Vec<u8>>>,
    ) -> Result<(), String> {
        let (i, off) = self.locate(base, len)?;
        let region = self.regions.remove(i);
        let Backing::Own(mut bytes) = region.backing else {
            return Err(format!("mapping over shared memory at {base:#x}"));
        };
        let behind = bytes.split_off(off + len);
        bytes.truncate(off);
        if !bytes.is_empty() {
            self.map(region.base, bytes);
        }
        if !behind.is_empty() {
            self.map(base + len as u64, behind);
        }
        self.map_shared(base, data);
        Ok(())
    }

    /// Remove the shared mapping that starts at `base`; false when there is none.
    pub fn unmap_shared(&mut self, base: u64) -> bool {
        let found = self
            .regions
            .iter()
            .position(|r| r.base == base && matches!(r.backing, Backing::Shared(_)));
        match found {
            Some(i) => {
                self.regions.remove(i);
                true
            }
            None => false,
        }
    }

    fn locate(&self, addr: u64, len: usize) -> Result<(usize, usize), String> {
        for (i, r) in self.regions.iter().enumerate() {
            if addr >= r.base && addr - r.base + len as u64 <= r.len() {
                return Ok((i, (addr - r.base) as usize));
            }
        }
        Err(format!(
            "access to unmapped memory at {addr:#x} ({len} bytes)"
        ))
    }

    pub fn read(&self, addr: u64, len: usize) -> Result<Vec<u8>, String> {
        let (i, off) = self.locate(addr, len)?;
        Ok(match &self.regions[i].backing {
            Backing::Own(v) => v[off..off + len].to_vec(),
            Backing::Shared(v) => v.borrow()[off..off + len].to_vec(),
        })
    }

    pub fn write(&mut self, addr: u64, bytes: &[u8]) -> Result<(), String> {
        let (i, off) = self.locate(addr, bytes.len())?;
        match &mut self.regions[i].backing {
            Backing::Own(v) => v[off..off + bytes.len()].copy_from_slice(bytes),
            Backing::Shared(v) => v.borrow_mut()[off..off + bytes.len()].copy_from_slice(bytes),
        }
        Ok(())
    }

    pub fn read_u8(&self, addr: u64) -> Result<u8, String> {
        Ok(self.read(addr, 1)?[0])
    }

    pub fn read_u32(&self, addr: u64) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read(addr, 4)?.try_into().unwrap()))
    }

    pub fn read_u64(&self, addr: u64) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read(addr, 8)?.try_into().unwrap()))
    }

    pub fn write_u32(&mut self, addr: u64, v: u32) -> Result<(), String> {
        self.write(addr, &v.to_le_bytes())
    }

    pub fn write_u64(&mut self, addr: u64, v: u64) -> Result<(), String> {
        self.write(addr, &v.to_le_bytes())
    }
}

// ---------------------------------------------------------------------------------------
// The processor
// ---------------------------------------------------------------------------------------

/// Registers of one thread of execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cpu {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub n: bool,
    pub z: bool,
    pub c: bool,
    pub v: bool,
    pub q: [u128; 32],
    pub fpcr: u64,
    pub fpsr: u64,
}

impl Cpu {
    pub fn new(pc: u64, sp: u64) -> Self {
        Cpu {
            x: [0; 31],
            sp,
            pc,
            n: false,
            z: false,
            c: false,
            v: false,
            q: [0; 32],
            fpcr: 0,
            fpsr: 0,
        }
    }

    fn nzcv(&self) -> u64 {
        (u64::from(self.n) << 31)
            | (u64::from(self.z) << 30)
            | (u64::from(self.c) << 29)
            | (u64::from(self.v) << 28)
    }

    fn set_nzcv(&mut self, v: u64) {
        self.n = v >> 31 & 1 == 1;
        self.z = v >> 30 & 1 == 1;
        self.c = v >> 29 & 1 == 1;
        self.v = v >> 28 & 1 == 1;
    }

    pub fn cond_holds(&self, cond: u32) -> bool {
        let r = match cond >> 1 {
            0 => self.z,
            1 => self.c,
            2 => self.n,
            3 => self.v,
            4 => self.c && !self.z,
            5 => self.n == self.v,
            6 => self.n == self.v && !self.z,
            _ => true,
        };
        if cond & 1 == 1 && cond != 0xF { !r } else { r }
    }
}

/// What stopped the interpreter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// `svc #0`; `pc` has moved past it.
    Svc { nr: u64, args: [u64; 6] },
    /// An instruction the interpreter does not know, an unmapped access, ...
    Fault(String),
    /// The step budget ran out.
    Limit,
}

/// One process: registers and memory.
#[derive(Clone)]
pub struct Machine {
    pub cpu: Cpu,
    pub mem: Mem,
    /// Instructions executed so far.
    pub steps: u64,
    /// Every instruction address executed, for tests that care about the path.
    pub trace: Option<Vec<u64>>,
    /// Addresses to watch: whenever the instruction at one of them is about to be executed,
    /// a copy of the registers goes to `seen` (its `pc` says which address it was). A forked
    /// process inherits both, so a child's `seen` starts with what its parent saw.
    pub watch: Vec<u64>,
    pub seen: Vec<Cpu>,
}

fn sign_extend(v: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((v << shift) as i64) >> shift
}

fn mask(sf: bool) -> u64 {
    if sf { u64::MAX } else { 0xFFFF_FFFF }
}

/// The low `n` bits set (`n` up to 64).
fn ones_below(n: u32) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

/// What a load does with the bits above the value it read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Extend {
    Zero,
    /// Sign-extend into a W register (the upper half of the X register is cleared).
    Sign32,
    /// Sign-extend into an X register.
    Sign64,
}

fn add_with_carry(a: u64, b: u64, carry: bool, sf: bool) -> (u64, bool, bool, bool, bool) {
    let m = mask(sf);
    let (a, b) = (a & m, b & m);
    let sum = u128::from(a) + u128::from(b) + u128::from(carry);
    let r = (sum as u64) & m;
    let bits = if sf { 64 } else { 32 };
    let n = (r >> (bits - 1)) & 1 == 1;
    let z = r == 0;
    let c = sum > u128::from(m);
    let sa = sign_extend(a, bits);
    let sb = sign_extend(b, bits);
    let ssum = i128::from(sa) + i128::from(sb) + i128::from(carry);
    let v = ssum != i128::from(sign_extend(r, bits));
    (r, n, z, c, v)
}

fn decode_bit_masks(n: u32, imms: u32, immr: u32, datasize: u32) -> Option<u64> {
    let combined = (n << 6) | (!imms & 0x3F);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 || (1 << len) > datasize {
        return None;
    }
    let levels = (1u32 << len) - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let esize = 1u32 << len;
    let welem: u64 = if s + 1 >= 64 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    let emask: u64 = if esize >= 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    let rotated = if r == 0 {
        welem
    } else {
        ((welem >> r) | (welem << (esize - r))) & emask
    };
    let mut out = 0u64;
    let mut i = 0;
    while i < datasize {
        out |= rotated << i;
        i += esize;
    }
    Some(
        out & if datasize == 64 {
            u64::MAX
        } else {
            (1u64 << datasize) - 1
        },
    )
}

impl Machine {
    pub fn new(cpu: Cpu, mem: Mem) -> Self {
        Machine {
            cpu,
            mem,
            steps: 0,
            trace: None,
            watch: Vec::new(),
            seen: Vec::new(),
        }
    }

    fn reg(&self, n: u32, sf: bool) -> u64 {
        if n == 31 {
            0
        } else {
            self.cpu.x[n as usize] & mask(sf)
        }
    }

    fn reg_sp(&self, n: u32, sf: bool) -> u64 {
        if n == 31 {
            self.cpu.sp & mask(sf)
        } else {
            self.cpu.x[n as usize] & mask(sf)
        }
    }

    fn set_reg(&mut self, n: u32, v: u64, sf: bool) {
        if n != 31 {
            self.cpu.x[n as usize] = v & mask(sf);
        }
    }

    fn set_reg_sp(&mut self, n: u32, v: u64, sf: bool) {
        if n == 31 {
            self.cpu.sp = v & mask(sf);
        } else {
            self.cpu.x[n as usize] = v & mask(sf);
        }
    }

    /// Run until a system call, a fault, or `max_steps` more instructions.
    pub fn run(&mut self, max_steps: u64) -> Event {
        for _ in 0..max_steps {
            let pc = self.cpu.pc;
            let word = match self.mem.read_u32(pc) {
                Ok(w) => w,
                Err(e) => return Event::Fault(format!("fetch at {pc:#x}: {e}")),
            };
            if let Some(t) = &mut self.trace {
                t.push(pc);
            }
            if self.watch.contains(&pc) {
                self.seen.push(self.cpu.clone());
            }
            self.steps += 1;
            match self.exec(word, pc) {
                Ok(None) => {}
                Ok(Some(ev)) => return ev,
                Err(e) => return Event::Fault(format!("{e} (word {word:#010x} at {pc:#x})")),
            }
        }
        Event::Limit
    }

    fn load(&self, addr: u64, size: usize) -> Result<u64, String> {
        let b = self.mem.read(addr, size)?;
        let mut buf = [0u8; 8];
        buf[..size].copy_from_slice(&b);
        Ok(u64::from_le_bytes(buf))
    }

    fn store(&mut self, addr: u64, size: usize, v: u64) -> Result<(), String> {
        self.mem.write(addr, &v.to_le_bytes()[..size])
    }

    /// Linux runs user space with SP alignment checking on: using SP as the base register
    /// of a load or store faults unless SP itself (not the effective address) is 16-byte
    /// aligned.
    fn check_sp_alignment(&self, base: u32) -> Result<(), String> {
        if base == 31 && !self.cpu.sp.is_multiple_of(16) {
            return Err(format!("SP alignment fault: sp = {:#x}", self.cpu.sp));
        }
        Ok(())
    }

    fn exec(&mut self, w: u32, pc: u64) -> Result<Option<Event>, String> {
        let rd = w & 31;
        let rn = (w >> 5) & 31;
        let rm = (w >> 16) & 31;
        let sf = w >> 31 & 1 == 1;
        let mut next = pc.wrapping_add(4);

        // ---- Move wide: MOVN / MOVZ / MOVK
        if w & 0x1F80_0000 == 0x1280_0000 {
            let opc = w >> 29 & 3;
            let hw = w >> 21 & 3;
            let imm = u64::from(w >> 5 & 0xFFFF) << (hw * 16);
            if !sf && hw > 1 {
                return Err("MOV wide with hw > 1 on a W register".into());
            }
            match opc {
                0 => self.set_reg(rd, !imm, sf),
                2 => self.set_reg(rd, imm, sf),
                3 => {
                    let old = self.reg(rd, sf);
                    let cleared = old & !(0xFFFFu64 << (hw * 16));
                    self.set_reg(rd, cleared | imm, sf);
                }
                _ => return Err("unallocated move wide".into()),
            }
        }
        // ---- Bitfield move: SBFM / BFM / UBFM (LSL, LSR, ASR, UBFX, SXTW, UXTB, BFI, ...)
        else if w & 0x1F80_0000 == 0x1300_0000 && (w >> 29 & 3) != 3 {
            let signed = w >> 29 & 3 == 0;
            let insert = w >> 29 & 3 == 1;
            let bits = if sf { 64 } else { 32 };
            let immr = w >> 16 & 0x3F;
            let imms = w >> 10 & 0x3F;
            if (w >> 22 & 1 == 1) != sf || immr >= bits || imms >= bits {
                return Err("reserved bitfield encoding".into());
            }
            let src = self.reg(rn, sf);
            let ones = |n: u32| if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
            let (field, width, shift) = if imms >= immr {
                // Extract bits imms:immr to the bottom.
                ((src >> immr) & ones(imms - immr + 1), imms - immr + 1, 0)
            } else {
                // Insert the low imms+1 bits at position datasize - immr.
                (src & ones(imms + 1), imms + 1, bits - immr)
            };
            let mut r = field << shift;
            if insert {
                // BFM: the destination keeps every bit outside the field.
                r |= self.reg(rd, sf) & !(ones(width) << shift);
            } else if signed && (field >> (width - 1)) & 1 == 1 {
                // The bits above the field are copies of its sign bit; the bits below
                // `shift` stay zero.
                r |= !ones(width + shift);
            }
            self.set_reg(rd, r, sf);
        }
        // ---- Add/subtract (immediate)
        else if w & 0x1F00_0000 == 0x1100_0000 {
            let sub = w >> 30 & 1 == 1;
            let setf = w >> 29 & 1 == 1;
            let sh = w >> 22 & 1;
            let imm = u64::from(w >> 10 & 0xFFF) << (sh * 12);
            let a = self.reg_sp(rn, sf);
            let (b, cin) = if sub {
                (!imm & mask(sf), true)
            } else {
                (imm, false)
            };
            let (r, n, z, c, v) = add_with_carry(a, b, cin, sf);
            if setf {
                self.cpu.n = n;
                self.cpu.z = z;
                self.cpu.c = c;
                self.cpu.v = v;
                self.set_reg(rd, r, sf);
            } else {
                self.set_reg_sp(rd, r, sf);
            }
        }
        // ---- Logical (immediate)
        else if w & 0x1F80_0000 == 0x1200_0000 {
            let opc = w >> 29 & 3;
            let nbit = w >> 22 & 1;
            let immr = w >> 16 & 0x3F;
            let imms = w >> 10 & 0x3F;
            if !sf && nbit == 1 {
                return Err("logical immediate: N=1 on a W register".into());
            }
            let imm = decode_bit_masks(nbit, imms, immr, if sf { 64 } else { 32 })
                .ok_or("reserved logical immediate")?;
            let a = self.reg(rn, sf);
            let r = match opc {
                0 | 3 => a & imm,
                1 => a | imm,
                _ => a ^ imm,
            };
            if opc == 3 {
                let bits = if sf { 64 } else { 32 };
                self.cpu.n = r >> (bits - 1) & 1 == 1;
                self.cpu.z = r == 0;
                self.cpu.c = false;
                self.cpu.v = false;
                self.set_reg(rd, r, sf);
            } else {
                self.set_reg_sp(rd, r, sf);
            }
        }
        // ---- ADR / ADRP
        else if w & 0x1F00_0000 == 0x1000_0000 {
            let immlo = u64::from(w >> 29 & 3);
            let immhi = u64::from(w >> 5 & 0x7_FFFF);
            let imm = sign_extend((immhi << 2) | immlo, 21);
            if w >> 31 & 1 == 1 {
                let base = pc & !0xFFF;
                self.set_reg(rd, base.wrapping_add((imm << 12) as u64), true);
            } else {
                self.set_reg(rd, pc.wrapping_add(imm as u64), true);
            }
        }
        // ---- Add/subtract (extended register)
        else if w & 0x1F20_0000 == 0x0B20_0000 {
            let sub = w >> 30 & 1 == 1;
            let setf = w >> 29 & 1 == 1;
            let option = w >> 13 & 7;
            let shift = w >> 10 & 7;
            let m = self.reg(rm, option & 3 == 3);
            let ext = match option {
                0 => m & 0xFF,
                1 => m & 0xFFFF,
                2 => m & 0xFFFF_FFFF,
                3 => m,
                4 => sign_extend(m & 0xFF, 8) as u64,
                5 => sign_extend(m & 0xFFFF, 16) as u64,
                6 => sign_extend(m & 0xFFFF_FFFF, 32) as u64,
                _ => m,
            } << shift;
            let a = self.reg_sp(rn, sf);
            let (b, cin) = if sub {
                (!ext & mask(sf), true)
            } else {
                (ext & mask(sf), false)
            };
            let (r, n, z, c, v) = add_with_carry(a, b, cin, sf);
            if setf {
                self.cpu.n = n;
                self.cpu.z = z;
                self.cpu.c = c;
                self.cpu.v = v;
                self.set_reg(rd, r, sf);
            } else {
                self.set_reg_sp(rd, r, sf);
            }
        }
        // ---- Add/subtract (shifted register)
        else if w & 0x1F20_0000 == 0x0B00_0000 {
            let sub = w >> 30 & 1 == 1;
            let setf = w >> 29 & 1 == 1;
            let shift = w >> 22 & 3;
            let amount = w >> 10 & 0x3F;
            let bits = if sf { 64 } else { 32 };
            let m = self.reg(rm, sf);
            let sh = match shift {
                0 => m << amount,
                1 => m >> amount,
                2 => (sign_extend(m, bits) >> amount) as u64,
                _ => return Err("reserved shift".into()),
            } & mask(sf);
            let a = self.reg(rn, sf);
            let (b, cin) = if sub {
                (!sh & mask(sf), true)
            } else {
                (sh, false)
            };
            let (r, n, z, c, v) = add_with_carry(a, b, cin, sf);
            if setf {
                self.cpu.n = n;
                self.cpu.z = z;
                self.cpu.c = c;
                self.cpu.v = v;
            }
            self.set_reg(rd, r, sf);
        }
        // ---- Logical (shifted register)
        else if w & 0x1F00_0000 == 0x0A00_0000 {
            let opc = w >> 29 & 3;
            let shift = w >> 22 & 3;
            let inv = w >> 21 & 1 == 1;
            let amount = w >> 10 & 0x3F;
            let bits = if sf { 64 } else { 32 };
            let m = self.reg(rm, sf);
            let mut sh = match shift {
                0 => m << amount,
                1 => m >> amount,
                2 => (sign_extend(m, bits) >> amount) as u64,
                _ => m.rotate_right(amount) & mask(sf),
            } & mask(sf);
            if inv {
                sh = !sh & mask(sf);
            }
            let a = self.reg(rn, sf);
            let r = match opc {
                0 | 3 => a & sh,
                1 => a | sh,
                _ => a ^ sh,
            };
            if opc == 3 {
                self.cpu.n = r >> (bits - 1) & 1 == 1;
                self.cpu.z = r == 0;
                self.cpu.c = false;
                self.cpu.v = false;
            }
            self.set_reg(rd, r, sf);
        }
        // ---- MADD / MSUB
        else if w & 0x7FE0_0000 == 0x1B00_0000 {
            let ra = w >> 10 & 31;
            let sub = w >> 15 & 1 == 1;
            let prod = self.reg(rn, sf).wrapping_mul(self.reg(rm, sf));
            let acc = self.reg(ra, sf);
            let r = if sub {
                acc.wrapping_sub(prod)
            } else {
                acc.wrapping_add(prod)
            };
            self.set_reg(rd, r, sf);
        }
        // ---- Widening multiplies: SMADDL / SMSUBL / UMADDL / UMSUBL, SMULH / UMULH
        else if w & 0xFF00_0000 == 0x9B00_0000 {
            let op31 = w >> 21 & 7;
            let sub = w >> 15 & 1 == 1;
            let ra = w >> 10 & 31;
            let (n, m) = (self.reg(rn, true), self.reg(rm, true));
            let r = match (op31, sub) {
                (1 | 5, _) => {
                    let (a, b) = if op31 == 1 {
                        (sign_extend(n, 32) as u64, sign_extend(m, 32) as u64)
                    } else {
                        (n & 0xFFFF_FFFF, m & 0xFFFF_FFFF)
                    };
                    let prod = a.wrapping_mul(b);
                    let acc = self.reg(ra, true);
                    if sub {
                        acc.wrapping_sub(prod)
                    } else {
                        acc.wrapping_add(prod)
                    }
                }
                (2, false) => ((i128::from(n as i64) * i128::from(m as i64)) >> 64) as u64,
                (6, false) => ((u128::from(n) * u128::from(m)) >> 64) as u64,
                _ => return Err("unallocated multiply".into()),
            };
            self.set_reg(rd, r, true);
        }
        // ---- Add/subtract with carry: ADC / ADCS / SBC / SBCS
        else if w & 0x1FE0_FC00 == 0x1A00_0000 {
            let sub = w >> 30 & 1 == 1;
            let setf = w >> 29 & 1 == 1;
            let m = self.reg(rm, sf);
            let b = if sub { !m & mask(sf) } else { m };
            let (r, n, z, c, v) = add_with_carry(self.reg(rn, sf), b, self.cpu.c, sf);
            if setf {
                self.cpu.n = n;
                self.cpu.z = z;
                self.cpu.c = c;
                self.cpu.v = v;
            }
            self.set_reg(rd, r, sf);
        }
        // ---- Conditional compare: CCMN / CCMP, with a register or a 5-bit immediate
        else if w & 0x3FE0_0410 == 0x3A40_0000 {
            let is_cmp = w >> 30 & 1 == 1;
            let operand = if w >> 11 & 1 == 1 {
                u64::from(rm)
            } else {
                self.reg(rm, sf)
            };
            if self.cpu.cond_holds(w >> 12 & 0xF) {
                let (b, cin) = if is_cmp {
                    (!operand & mask(sf), true)
                } else {
                    (operand, false)
                };
                let (_, n, z, c, v) = add_with_carry(self.reg(rn, sf), b, cin, sf);
                self.cpu.n = n;
                self.cpu.z = z;
                self.cpu.c = c;
                self.cpu.v = v;
            } else {
                self.cpu.n = w >> 3 & 1 == 1;
                self.cpu.z = w >> 2 & 1 == 1;
                self.cpu.c = w >> 1 & 1 == 1;
                self.cpu.v = w & 1 == 1;
            }
        }
        // ---- Conditional select: CSEL / CSINC / CSINV / CSNEG (CSET, CINC, CNEG, ...)
        else if w & 0x3FE0_0800 == 0x1A80_0000 {
            let invert = w >> 30 & 1 == 1;
            let increment = w >> 10 & 1 == 1;
            let r = if self.cpu.cond_holds(w >> 12 & 0xF) {
                self.reg(rn, sf)
            } else {
                let m = self.reg(rm, sf);
                match (invert, increment) {
                    (false, false) => m,
                    (false, true) => m.wrapping_add(1),
                    (true, false) => !m,
                    (true, true) => m.wrapping_neg(),
                }
            };
            self.set_reg(rd, r, sf);
        }
        // ---- Data processing (2 source): UDIV / SDIV, LSLV / LSRV / ASRV / RORV
        else if w & 0x7FE0_0000 == 0x1AC0_0000 {
            let bits: u32 = if sf { 64 } else { 32 };
            let (n, m) = (self.reg(rn, sf), self.reg(rm, sf));
            let amount = (m % u64::from(bits)) as u32;
            let r = match w >> 10 & 0x3F {
                // Division by zero gives zero, and the most negative number divided by -1
                // gives itself: neither traps.
                2 => n.checked_div(m).unwrap_or(0),
                3 => {
                    let (a, b) = (sign_extend(n, bits), sign_extend(m, bits));
                    if b == 0 { 0 } else { a.wrapping_div(b) as u64 }
                }
                8 => n << amount,
                9 => n >> amount,
                10 => (sign_extend(n, bits) >> amount) as u64,
                11 => {
                    if sf {
                        n.rotate_right(amount)
                    } else {
                        u64::from((n as u32).rotate_right(amount))
                    }
                }
                _ => return Err("unsupported two-source operation".into()),
            };
            self.set_reg(rd, r, sf);
        }
        // ---- Data processing (1 source): RBIT / REV16 / REV32 / REV, CLZ / CLS
        else if w & 0x7FFF_0000 == 0x5AC0_0000 {
            let n = self.reg(rn, sf);
            let bits: u32 = if sf { 64 } else { 32 };
            let swap_in = |v: u64, unit: u32| {
                // Reverse the bytes inside every `unit`-bit piece of the value.
                let mut out = 0u64;
                let mut at = 0;
                while at < bits {
                    let piece = (v >> at) & ones_below(unit);
                    let swapped = piece.swap_bytes() >> (64 - unit);
                    out |= swapped << at;
                    at += unit;
                }
                out
            };
            let r = match (w >> 10 & 0x3F, sf) {
                (0, _) => n.reverse_bits() >> (64 - bits),
                (1, _) => swap_in(n, 16),
                (2, _) => swap_in(n, 32),
                (3, true) => swap_in(n, 64),
                (4, _) => u64::from((n << (64 - bits)).leading_zeros().min(bits)),
                (5, _) => {
                    // Count the bits below the sign bit that equal it.
                    let s = sign_extend(n, bits);
                    u64::from((s ^ (s >> 1)).leading_zeros() - (64 - bits) - 1)
                }
                _ => return Err("unsupported one-source operation".into()),
            };
            self.set_reg(rd, r, sf);
        }
        // ---- EXTR (and ROR by an immediate)
        else if w & 0x7FA0_0000 == 0x1380_0000 {
            let lsb = w >> 10 & 0x3F;
            let bits: u32 = if sf { 64 } else { 32 };
            if (w >> 22 & 1 == 1) != sf || lsb >= bits {
                return Err("reserved EXTR encoding".into());
            }
            let (hi, lo) = (self.reg(rn, sf), self.reg(rm, sf));
            let r = if lsb == 0 {
                lo
            } else {
                (lo >> lsb) | (hi << (bits - lsb))
            };
            self.set_reg(rd, r, sf);
        }
        // ---- B / BL
        else if w & 0x7C00_0000 == 0x1400_0000 {
            let off = sign_extend(u64::from(w & 0x03FF_FFFF), 26) * 4;
            if w >> 31 & 1 == 1 {
                self.cpu.x[30] = next;
            }
            next = pc.wrapping_add(off as u64);
        }
        // ---- B.cond / BC.cond
        else if w & 0xFF00_0000 == 0x5400_0000 {
            let off = sign_extend(u64::from(w >> 5 & 0x7_FFFF), 19) * 4;
            if self.cpu.cond_holds(w & 0xF) {
                next = pc.wrapping_add(off as u64);
            }
        }
        // ---- CBZ / CBNZ
        else if w & 0x7E00_0000 == 0x3400_0000 {
            let off = sign_extend(u64::from(w >> 5 & 0x7_FFFF), 19) * 4;
            let nz = w >> 24 & 1 == 1;
            if (self.reg(rd, sf) == 0) != nz {
                next = pc.wrapping_add(off as u64);
            }
        }
        // ---- TBZ / TBNZ
        else if w & 0x7E00_0000 == 0x3600_0000 {
            let bit = (w >> 31 & 1) << 5 | (w >> 19 & 31);
            let off = sign_extend(u64::from(w >> 5 & 0x3FFF), 14) * 4;
            let nz = w >> 24 & 1 == 1;
            let set = (self.reg(rd, true) >> bit) & 1 == 1;
            if set == nz {
                next = pc.wrapping_add(off as u64);
            }
        }
        // ---- BR / BLR / RET
        else if w & 0xFFFF_FC1F == 0xD61F_0000
            || w & 0xFFFF_FC1F == 0xD63F_0000
            || w & 0xFFFF_FC1F == 0xD65F_0000
        {
            let target = self.reg(rn, true);
            if w & 0xFFFF_FC1F == 0xD63F_0000 {
                self.cpu.x[30] = next;
            }
            next = target;
        }
        // ---- SVC
        else if w & 0xFFE0_001F == 0xD400_0001 {
            let x = &self.cpu.x;
            let ev = Event::Svc {
                nr: x[8],
                args: [x[0], x[1], x[2], x[3], x[4], x[5]],
            };
            self.cpu.pc = next;
            return Ok(Some(ev));
        }
        // ---- HINT (NOP, BTI, PAC hints, ...)
        else if w & 0xFFFF_F01F == 0xD503_201F {
        }
        // ---- MRS / MSR (register)
        else if w & 0xFFF0_0000 == 0xD530_0000 || w & 0xFFF0_0000 == 0xD510_0000 {
            let reg = w >> 5 & 0x7FFF;
            let is_read = w & 0xFFF0_0000 == 0xD530_0000;
            const NZCV: u32 = 0x5A10;
            const FPCR: u32 = 0x5A20;
            const FPSR: u32 = 0x5A21;
            // Bits 19:5 of the instruction are o0:op1:CRn:CRm:op2 with o0 = 1 for these.
            let enc = reg & 0x7FFF;
            let (nzcv, fpcr, fpsr) = (
                (1 << 14) | (3 << 11) | (4 << 7) | (2 << 3),
                (1 << 14) | (3 << 11) | (4 << 7) | (4 << 3),
                (1 << 14) | (3 << 11) | (4 << 7) | (4 << 3) | 1,
            );
            let _ = (NZCV, FPCR, FPSR);
            if is_read {
                let v = match enc {
                    e if e == nzcv => self.cpu.nzcv(),
                    e if e == fpcr => self.cpu.fpcr,
                    e if e == fpsr => self.cpu.fpsr,
                    e => return Err(format!("MRS of unknown system register {e:#x}")),
                };
                self.set_reg(rd, v, true);
            } else {
                let v = self.reg(rd, true);
                match enc {
                    e if e == nzcv => self.cpu.set_nzcv(v),
                    e if e == fpcr => self.cpu.fpcr = v,
                    e if e == fpsr => self.cpu.fpsr = v,
                    e => return Err(format!("MSR to unknown system register {e:#x}")),
                }
            }
        }
        // ---- Load register (literal)
        else if w & 0x3B00_0000 == 0x1800_0000 {
            let off = sign_extend(u64::from(w >> 5 & 0x7_FFFF), 19) * 4;
            let addr = pc.wrapping_add(off as u64);
            let simd = w >> 26 & 1 == 1;
            let opc = w >> 30 & 3;
            if simd {
                let size = 4usize << opc;
                let bytes = self.mem.read(addr, size)?;
                let mut buf = [0u8; 16];
                buf[..size].copy_from_slice(&bytes);
                self.cpu.q[rd as usize] = u128::from_le_bytes(buf);
            } else {
                match opc {
                    0 => {
                        let v = self.load(addr, 4)?;
                        self.set_reg(rd, v, true);
                    }
                    1 => {
                        let v = self.load(addr, 8)?;
                        self.set_reg(rd, v, true);
                    }
                    2 => {
                        let v = sign_extend(self.load(addr, 4)?, 32) as u64;
                        self.set_reg(rd, v, true);
                    }
                    _ => return Err("prefetch literal".into()),
                }
            }
        }
        // ---- Load/store pair
        else if w & 0x3A00_0000 == 0x2800_0000 {
            let opc = w >> 30 & 3;
            let simd = w >> 26 & 1 == 1;
            let idx = w >> 23 & 3;
            let load = w >> 22 & 1 == 1;
            let imm7 = sign_extend(u64::from(w >> 15 & 0x7F), 7);
            let rt2 = w >> 10 & 31;
            // LDPSW reads two words and sign-extends each.
            let signed_words = !simd && opc == 1 && load;
            let size: u64 = if simd {
                4u64 << opc
            } else if opc == 2 {
                8
            } else if opc == 0 || signed_words {
                4
            } else {
                return Err("unallocated load/store pair".into());
            };
            let offset = imm7 * size as i64;
            let base = self.reg_sp(rn, true);
            let (addr, wb) = match idx {
                1 => (base, Some(base.wrapping_add(offset as u64))),
                2 | 0 => (base.wrapping_add(offset as u64), None),
                _ => {
                    let a = base.wrapping_add(offset as u64);
                    (a, Some(a))
                }
            };
            self.check_sp_alignment(rn)?;
            for (k, rt) in [rd, rt2].into_iter().enumerate() {
                let a = addr + k as u64 * size;
                if simd {
                    if load {
                        let bytes = self.mem.read(a, size as usize)?;
                        let mut buf = [0u8; 16];
                        buf[..size as usize].copy_from_slice(&bytes);
                        self.cpu.q[rt as usize] = u128::from_le_bytes(buf);
                    } else {
                        let bytes = self.cpu.q[rt as usize].to_le_bytes();
                        self.mem.write(a, &bytes[..size as usize])?;
                    }
                } else if load {
                    let mut v = self.load(a, size as usize)?;
                    if signed_words {
                        v = sign_extend(v, 32) as u64;
                    }
                    self.set_reg(rt, v, true);
                } else {
                    let v = self.reg(rt, true);
                    self.store(a, size as usize, v)?;
                }
            }
            if let Some(b) = wb {
                self.set_reg_sp(rn, b, true);
            }
        }
        // ---- Load/store register (unsigned immediate)
        else if w & 0x3B00_0000 == 0x3900_0000 {
            let size = w >> 30 & 3;
            let simd = w >> 26 & 1 == 1;
            let opc = w >> 22 & 3;
            let imm = u64::from(w >> 10 & 0xFFF);
            let (bytes, load, extend) = self.ldst_kind(size, simd, opc)?;
            let addr = self.reg_sp(rn, true).wrapping_add(imm * bytes as u64);
            self.check_sp_alignment(rn)?;
            self.ldst_one(rd, addr, bytes, load, simd, extend)?;
        }
        // ---- Load/store register (immediate, pre/post-indexed or unscaled)
        else if w & 0x3B20_0000 == 0x3800_0000 {
            let size = w >> 30 & 3;
            let simd = w >> 26 & 1 == 1;
            let opc = w >> 22 & 3;
            let imm9 = sign_extend(u64::from(w >> 12 & 0x1FF), 9);
            let idx = w >> 10 & 3;
            let (bytes, load, extend) = self.ldst_kind(size, simd, opc)?;
            let base = self.reg_sp(rn, true);
            let (addr, wb) = match idx {
                1 => (base, Some(base.wrapping_add(imm9 as u64))),
                3 => {
                    let a = base.wrapping_add(imm9 as u64);
                    (a, Some(a))
                }
                _ => (base.wrapping_add(imm9 as u64), None),
            };
            self.check_sp_alignment(rn)?;
            self.ldst_one(rd, addr, bytes, load, simd, extend)?;
            if let Some(b) = wb {
                self.set_reg_sp(rn, b, true);
            }
        }
        // ---- Load/store register (register offset)
        else if w & 0x3B20_0C00 == 0x3820_0800 {
            let size = w >> 30 & 3;
            let simd = w >> 26 & 1 == 1;
            let opc = w >> 22 & 3;
            let option = w >> 13 & 7;
            let (bytes, load, extend) = self.ldst_kind(size, simd, opc)?;
            // The index is scaled by the access size when S is set.
            let shift = if w >> 12 & 1 == 1 {
                bytes.trailing_zeros()
            } else {
                0
            };
            let index = match option {
                2 => self.reg(rm, false),
                3 | 7 => self.reg(rm, true),
                6 => sign_extend(self.reg(rm, false), 32) as u64,
                _ => return Err("reserved extend in a register-offset load/store".into()),
            };
            let addr = self.reg_sp(rn, true).wrapping_add(index << shift);
            self.check_sp_alignment(rn)?;
            self.ldst_one(rd, addr, bytes, load, simd, extend)?;
        } else {
            return Err("instruction not supported by the interpreter".into());
        }

        self.cpu.pc = next;
        Ok(None)
    }

    /// (access size in bytes, is a load, what a load does with the upper bits) for a
    /// load/store register form.
    fn ldst_kind(&self, size: u32, simd: bool, opc: u32) -> Result<(usize, bool, Extend), String> {
        if simd {
            match (size, opc) {
                (0, 2) => Ok((16, false, Extend::Zero)),
                (0, 3) => Ok((16, true, Extend::Zero)),
                (s, 0) => Ok((1 << s, false, Extend::Zero)),
                (s, 1) => Ok((1 << s, true, Extend::Zero)),
                _ => Err("unsupported SIMD load/store".into()),
            }
        } else {
            match (opc, size) {
                (0, _) => Ok((1 << size, false, Extend::Zero)),
                (1, _) => Ok((1 << size, true, Extend::Zero)),
                // LDRSB, LDRSH and LDRSW into an X register.
                (2, 0..=2) => Ok((1 << size, true, Extend::Sign64)),
                // LDRSB and LDRSH into a W register.
                (3, 0 | 1) => Ok((1 << size, true, Extend::Sign32)),
                _ => Err("a prefetch, or an unallocated load/store".into()),
            }
        }
    }

    fn ldst_one(
        &mut self,
        rt: u32,
        addr: u64,
        bytes: usize,
        load: bool,
        simd: bool,
        extend: Extend,
    ) -> Result<(), String> {
        if simd {
            if load {
                let data = self.mem.read(addr, bytes)?;
                let mut buf = [0u8; 16];
                buf[..bytes].copy_from_slice(&data);
                self.cpu.q[rt as usize] = u128::from_le_bytes(buf);
            } else {
                let data = self.cpu.q[rt as usize].to_le_bytes();
                self.mem.write(addr, &data[..bytes])?;
            }
        } else if load {
            let v = self.load(addr, bytes)?;
            let width = bytes as u32 * 8;
            let v = match extend {
                Extend::Zero => v,
                Extend::Sign64 => sign_extend(v, width) as u64,
                Extend::Sign32 => sign_extend(v, width) as u64 & 0xFFFF_FFFF,
            };
            self.set_reg(rt, v, true);
        } else {
            let v = self.reg(rt, true);
            self.store(addr, bytes, v)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// The toy operating system
// ---------------------------------------------------------------------------------------

pub const SYS_OPENAT: u64 = 56;
pub const SYS_CLOSE: u64 = 57;
pub const SYS_READ: u64 = 63;
pub const SYS_WRITE: u64 = 64;
pub const SYS_EXIT: u64 = 93;
pub const SYS_EXIT_GROUP: u64 = 94;
pub const SYS_KILL: u64 = 129;
pub const SYS_GETPID: u64 = 172;
pub const SYS_SHMAT: u64 = 196;
pub const SYS_SHMDT: u64 = 197;
pub const SYS_MREMAP: u64 = 216;
pub const SYS_CLONE: u64 = 220;
pub const SYS_WAIT4: u64 = 260;

const EBADF: u64 = (-9i64) as u64;
const EINVAL: u64 = (-22i64) as u64;
const ENOSYS: u64 = (-38i64) as u64;
const ECHILD: u64 = (-10i64) as u64;
const ESRCH: u64 = (-3i64) as u64;

pub const FORKSRV_FD: u64 = 198;
pub const STATUS_FD: u64 = 199;
pub const SIGSTOP: u64 = 19;
pub const SIGCONT: u64 = 18;
pub const SIGKILL: u64 = 9;
/// Where `shmat` maps the coverage bitmap.
pub const SHM_VA: u64 = 0x2000_0000;
pub const SHM_SIZE: usize = 65536;
/// The stack of every process.
pub const STACK_TOP: u64 = 0x7ff0_0000;
pub const STACK_SIZE: usize = 0x10_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PState {
    Runnable,
    /// Stopped by SIGSTOP; `reported` once a `wait4(WUNTRACED)` has seen it.
    Stopped {
        reported: bool,
    },
    /// Exited with this wait status (`exit code << 8`, or the signal number).
    Zombie(u32),
    Reaped,
}

#[derive(Clone)]
pub struct Proc {
    pub pid: u64,
    pub ppid: u64,
    pub m: Machine,
    pub state: PState,
    /// The open `/proc/self/environ`: (descriptor, read position).
    pub environ_fd: Option<(u64, usize)>,
    /// Descriptors this process closed.
    pub closed: Vec<u64>,
    /// Bytes written to descriptors other than the forkserver's.
    pub output: Vec<u8>,
}

/// What `World::run` ended with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The first process exited with this code.
    Exited(i32),
    /// Some process is blocked reading the forkserver control pipe.
    WantsInput,
    /// The first process was stopped (SIGSTOP) with nobody to continue it.
    Stopped,
    Fault(String),
}

/// A process table, the shared bitmap, and the forkserver pipes. The test plays afl-fuzz.
pub struct World {
    pub procs: Vec<Proc>,
    pub shm: Rc<RefCell<Vec<u8>>>,
    /// `/proc/self/environ`.
    pub environ: Vec<u8>,
    /// A `read` of the environment returns at most this many bytes.
    pub environ_chunk: usize,
    /// Control pipe (afl-fuzz to forkserver) and status pipe (forkserver to afl-fuzz).
    pub ctrl: VecDeque<u8>,
    pub ctrl_closed: bool,
    pub status: VecDeque<u8>,
    /// False when the fuzzer did not provide descriptors 198/199 (a run by hand).
    pub pipes: bool,
    /// Every system call made: (pid, number).
    pub syscalls: Vec<(u64, u64)>,
    pub next_pid: u64,
    pub step_budget: u64,
    /// `clone` fails with EAGAIN (the process limit was reached).
    pub fail_clone: bool,
    /// The identifiers `shmat` was called with.
    pub shmat_ids: Vec<u64>,
    /// The arguments of every `mremap`.
    pub mremaps: Vec<[u64; 5]>,
    /// `mremap` fails with EINVAL.
    pub fail_mremap: bool,
    /// The addresses `shmdt` was called with.
    pub shmdts: Vec<u64>,
}

/// Map the `PT_LOAD` segments of an ELF file; returns the memory and `e_entry`.
pub fn load_elf(file: &[u8]) -> (Mem, u64) {
    let u16_at = |o: usize| u16::from_le_bytes(file[o..o + 2].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(file[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(file[o..o + 8].try_into().unwrap());
    let entry = u64_at(0x18);
    let phoff = u64_at(0x20) as usize;
    let phentsize = u16_at(0x36) as usize;
    let phnum = u16_at(0x38) as usize;
    let mut mem = Mem::default();
    for i in 0..phnum {
        let ph = phoff + i * phentsize;
        if u32_at(ph) != 1 {
            continue;
        }
        let (off, vaddr) = (u64_at(ph + 8) as usize, u64_at(ph + 16));
        let (filesz, memsz) = (u64_at(ph + 32) as usize, u64_at(ph + 40) as usize);
        let mut bytes = file[off..off + filesz].to_vec();
        bytes.resize(memsz.max(filesz), 0);
        mem.map(vaddr, bytes);
    }
    (mem, entry)
}

impl World {
    /// A world with one process, `pid` 100, entering at `entry` with `x0 = x0`.
    pub fn new(mem: Mem, entry: u64, x0: u64) -> Self {
        let mut mem = mem;
        mem.map_zeroed(STACK_TOP - STACK_SIZE as u64, STACK_SIZE);
        let shm = Rc::new(RefCell::new(vec![0u8; SHM_SIZE]));
        let sp = STACK_TOP - 0x100;
        // argc = 1, argv = { "prog", NULL }, envp = { NULL }.
        mem.write_u64(sp, 1).unwrap();
        mem.write_u64(sp + 8, STACK_TOP - 0x80).unwrap();
        mem.write(STACK_TOP - 0x80, b"prog\0").unwrap();
        let mut cpu = Cpu::new(entry, sp);
        cpu.x[0] = x0;
        // Distinctive values in the registers a callee must preserve.
        for (i, r) in cpu.x.iter_mut().enumerate().skip(1) {
            *r = 0x1111_0000_0000 + i as u64;
        }
        let m = Machine::new(cpu, mem);
        World {
            procs: vec![Proc {
                pid: 100,
                ppid: 1,
                m,
                state: PState::Runnable,
                environ_fd: None,
                closed: Vec::new(),
                output: Vec::new(),
            }],
            shm,
            environ: Vec::new(),
            environ_chunk: usize::MAX,
            ctrl: VecDeque::new(),
            ctrl_closed: false,
            status: VecDeque::new(),
            pipes: false,
            syscalls: Vec::new(),
            next_pid: 101,
            step_budget: 5_000_000,
            fail_clone: false,
            shmat_ids: Vec::new(),
            mremaps: Vec::new(),
            fail_mremap: false,
            shmdts: Vec::new(),
        }
    }

    /// A world around an ELF file: its `PT_LOAD` segments mapped, entered at `e_entry`.
    pub fn from_elf(file: &[u8]) -> Self {
        let (mem, entry) = load_elf(file);
        World::new(mem, entry, 0)
    }

    /// A world around a few instruction words loaded at `base` (and entered there).
    pub fn from_words(base: u64, code: &[u32]) -> Self {
        let mut mem = Mem::default();
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        mem.map(base, bytes);
        World::new(mem, base, 0)
    }

    pub fn proc(&self, pid: u64) -> &Proc {
        self.procs
            .iter()
            .find(|p| p.pid == pid)
            .expect("no such process")
    }

    /// The bitmap.
    pub fn bitmap(&self) -> Vec<u8> {
        self.shm.borrow().clone()
    }

    /// Queue a "go" command for the forkserver.
    pub fn send_go(&mut self) {
        self.ctrl.extend([0u8; 4]);
    }

    /// Take the 4-byte words the forkserver has written so far.
    pub fn take_status_words(&mut self) -> Vec<u32> {
        let mut out = Vec::new();
        while self.status.len() >= 4 {
            let b: Vec<u8> = self.status.drain(..4).collect();
            out.push(u32::from_le_bytes(b.try_into().unwrap()));
        }
        out
    }

    /// Run the first process (and whatever it forks) until it exits, stops, or needs input.
    pub fn run(&mut self) -> Outcome {
        self.run_proc(0, true)
    }

    fn index_of(&self, pid: u64) -> Option<usize> {
        self.procs.iter().position(|p| p.pid == pid)
    }

    fn run_proc(&mut self, idx: usize, top: bool) -> Outcome {
        loop {
            if self.procs[idx].state != PState::Runnable {
                return match self.procs[idx].state {
                    PState::Zombie(s) => Outcome::Exited((s >> 8) as i32),
                    _ => Outcome::Stopped,
                };
            }
            let budget = self.step_budget;
            let ev = self.procs[idx].m.run(budget);
            match ev {
                Event::Fault(e) => {
                    return Outcome::Fault(format!("pid {}: {e}", self.procs[idx].pid));
                }
                Event::Limit => {
                    return Outcome::Fault(format!(
                        "pid {}: step budget exhausted at pc {:#x}",
                        self.procs[idx].pid, self.procs[idx].m.cpu.pc
                    ));
                }
                Event::Svc { nr, args } => {
                    self.syscalls.push((self.procs[idx].pid, nr));
                    match self.syscall(idx, nr, args) {
                        Sys::Ret(v) => self.procs[idx].m.cpu.x[0] = v,
                        Sys::Done => {}
                        Sys::Block => {
                            // Re-execute the `svc` when the test has fed the pipe.
                            self.procs[idx].m.cpu.pc -= 4;
                            return Outcome::WantsInput;
                        }
                        Sys::Fault(e) => return Outcome::Fault(e),
                    }
                    if !top && self.procs[idx].state != PState::Runnable {
                        return Outcome::Stopped;
                    }
                }
            }
        }
    }

    fn syscall(&mut self, idx: usize, nr: u64, a: [u64; 6]) -> Sys {
        let pid = self.procs[idx].pid;
        match nr {
            SYS_GETPID => Sys::Ret(pid),
            SYS_OPENAT => {
                let path = self.read_cstr(idx, a[1]);
                if path == "/proc/self/environ" {
                    self.procs[idx].environ_fd = Some((3, 0));
                    Sys::Ret(3)
                } else {
                    Sys::Ret((-2i64) as u64)
                }
            }
            SYS_READ => self.sys_read(idx, a),
            SYS_WRITE => {
                let data = match self.procs[idx].m.mem.read(a[1], a[2] as usize) {
                    Ok(d) => d,
                    Err(e) => return Sys::Fault(format!("write: {e}")),
                };
                if a[0] == STATUS_FD {
                    if !self.pipes || self.procs[idx].closed.contains(&STATUS_FD) {
                        return Sys::Ret(EBADF);
                    }
                    self.status.extend(data.iter().copied());
                } else {
                    self.procs[idx].output.extend_from_slice(&data);
                }
                Sys::Ret(a[2])
            }
            SYS_CLOSE => {
                if let Some((fd, _)) = self.procs[idx].environ_fd
                    && fd == a[0]
                {
                    self.procs[idx].environ_fd = None;
                }
                self.procs[idx].closed.push(a[0]);
                Sys::Ret(0)
            }
            SYS_SHMAT => {
                self.shmat_ids.push(a[0]);
                let shm = self.shm.clone();
                self.procs[idx].m.mem.map_shared(SHM_VA, shm);
                Sys::Ret(SHM_VA)
            }
            SYS_MREMAP => {
                self.mremaps.push([a[0], a[1], a[2], a[3], a[4]]);
                if self.fail_mremap {
                    return Sys::Ret(EINVAL);
                }
                // The one use the init code of a shared object makes of it: a second
                // mapping of the bitmap (old size 0) at an address of its choice
                // (MREMAP_MAYMOVE | MREMAP_FIXED).
                if a[0] != SHM_VA || a[1] != 0 || a[2] != SHM_SIZE as u64 || a[3] != 3 {
                    return Sys::Fault(format!("pid {pid}: unsupported mremap {a:x?}"));
                }
                let shm = self.shm.clone();
                match self.procs[idx].m.mem.map_shared_over(a[4], SHM_SIZE, shm) {
                    Ok(()) => Sys::Ret(a[4]),
                    Err(e) => Sys::Fault(format!("pid {pid}: mremap: {e}")),
                }
            }
            SYS_SHMDT => {
                self.shmdts.push(a[0]);
                if self.procs[idx].m.mem.unmap_shared(a[0]) {
                    Sys::Ret(0)
                } else {
                    Sys::Ret(EINVAL)
                }
            }
            SYS_CLONE => {
                if self.fail_clone {
                    return Sys::Ret((-11i64) as u64); // EAGAIN
                }
                if self.procs.len() >= 64 {
                    return Sys::Fault(
                        "more than 64 processes: a fork loop that never ends".to_string(),
                    );
                }
                let child_pid = self.next_pid;
                self.next_pid += 1;
                let mut child = self.procs[idx].clone();
                child.pid = child_pid;
                child.ppid = pid;
                child.state = PState::Runnable;
                child.m.cpu.x[0] = 0;
                child.closed = self.procs[idx].closed.clone();
                self.procs.push(child);
                Sys::Ret(child_pid)
            }
            SYS_WAIT4 => self.sys_wait4(idx, a),
            SYS_KILL => {
                let Some(target) = self.index_of(a[0]) else {
                    return Sys::Ret(ESRCH);
                };
                match a[1] {
                    SIGSTOP => {
                        self.procs[target].state = PState::Stopped { reported: false };
                    }
                    SIGCONT => {
                        if matches!(self.procs[target].state, PState::Stopped { .. }) {
                            self.procs[target].state = PState::Runnable;
                        }
                    }
                    SIGKILL => {
                        if !matches!(self.procs[target].state, PState::Zombie(_) | PState::Reaped) {
                            self.procs[target].state = PState::Zombie(SIGKILL as u32);
                        }
                    }
                    other => return Sys::Fault(format!("kill with unsupported signal {other}")),
                }
                Sys::Ret(0)
            }
            SYS_EXIT | SYS_EXIT_GROUP => {
                self.procs[idx].state = PState::Zombie(((a[0] & 0xFF) << 8) as u32);
                Sys::Done
            }
            other => {
                let _ = ENOSYS;
                Sys::Fault(format!("pid {pid}: unsupported system call {other}"))
            }
        }
    }

    fn sys_read(&mut self, idx: usize, a: [u64; 6]) -> Sys {
        let (fd, buf, len) = (a[0], a[1], a[2] as usize);
        if fd == FORKSRV_FD {
            if !self.pipes || self.procs[idx].closed.contains(&FORKSRV_FD) {
                return Sys::Ret(EBADF);
            }
            if self.ctrl.len() < len {
                if self.ctrl_closed {
                    return Sys::Ret(0);
                }
                return Sys::Block;
            }
            let data: Vec<u8> = self.ctrl.drain(..len).collect();
            return match self.procs[idx].m.mem.write(buf, &data) {
                Ok(()) => Sys::Ret(len as u64),
                Err(e) => Sys::Fault(format!("read: {e}")),
            };
        }
        if let Some((efd, pos)) = self.procs[idx].environ_fd
            && efd == fd
        {
            let n = len.min(self.environ_chunk).min(self.environ.len() - pos);
            let data = self.environ[pos..pos + n].to_vec();
            if let Err(e) = self.procs[idx].m.mem.write(buf, &data) {
                return Sys::Fault(format!("read: {e}"));
            }
            self.procs[idx].environ_fd = Some((efd, pos + n));
            return Sys::Ret(n as u64);
        }
        Sys::Ret(EBADF)
    }

    fn sys_wait4(&mut self, idx: usize, a: [u64; 6]) -> Sys {
        let me = self.procs[idx].pid;
        let (pid, status_ptr, options) = (a[0] as i64, a[1], a[2]);
        let Some(child) = self.procs.iter().position(|p| {
            p.ppid == me && (pid <= 0 || p.pid == pid as u64) && p.state != PState::Reaped
        }) else {
            return Sys::Ret(ECHILD);
        };
        // The child runs until it exits or stops.
        if self.procs[child].state == PState::Runnable {
            match self.run_proc(child, false) {
                Outcome::Fault(e) => return Sys::Fault(e),
                Outcome::WantsInput => return Sys::Fault("a forked child waited for input".into()),
                _ => {}
            }
        }
        let want_stops = options & 2 != 0;
        let status = match self.procs[child].state {
            PState::Zombie(s) => {
                self.procs[child].state = PState::Reaped;
                s
            }
            PState::Stopped { reported } if want_stops && !reported => {
                self.procs[child].state = PState::Stopped { reported: true };
                ((SIGSTOP as u32) << 8) | 0x7F
            }
            PState::Stopped { .. } => {
                return Sys::Fault(
                    "wait4 without WUNTRACED on a stopped child would block forever (this is the \
                     hang)"
                        .into(),
                );
            }
            other => return Sys::Fault(format!("wait4: child in state {other:?}")),
        };
        if status_ptr != 0
            && let Err(e) = self.procs[idx]
                .m
                .mem
                .write(status_ptr, &status.to_le_bytes())
        {
            return Sys::Fault(format!("wait4: {e}"));
        }
        Sys::Ret(self.procs[child].pid)
    }

    fn read_cstr(&self, idx: usize, addr: u64) -> String {
        let mut out = Vec::new();
        let mut a = addr;
        while let Ok(b) = self.procs[idx].m.mem.read_u8(a) {
            if b == 0 || out.len() > 256 {
                break;
            }
            out.push(b);
            a += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

enum Sys {
    Ret(u64),
    /// The call took care of the process state (exit); nothing to return.
    Done,
    /// Wait for input on the control pipe.
    Block,
    Fault(String),
}
