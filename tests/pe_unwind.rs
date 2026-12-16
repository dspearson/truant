//! Unwind information of a coverage-instrumented 64-bit Windows image.
//!
//! The rewrite moves the first instructions of every basic block into a trampoline in a new
//! section. Windows finds its way from an address to the caller through the function table
//! (`.pdata`), so the trampolines need entries there, and the entries must say exactly what
//! the original function's entry says at the instruction that was moved. Three kinds of test:
//!
//! * **Static**: the new table is well formed (sorted, the original entries kept, every
//!   chained record pointing at a real original entry) and `llvm-readobj` reads it.
//! * **A model of the system unwinder** ([`model`]), written after Microsoft's published
//!   `RtlVirtualUnwind`, is run over the original and the rewritten image: at every
//!   instruction that has a new entry it must compute what it computes for the original
//!   instruction, and at every instruction of the original code the rewritten image must
//!   not unwind differently from the original. This is the only check of what Windows
//!   itself does with the tables; it does not need Wine.
//! * **Under Wine**: `tests/fixtures/pe_unwind_probe.c` faults at moved instructions and
//!   single-steps through instrumented functions, asking the real `RtlLookupFunctionEntry`
//!   and `RtlVirtualUnwind` each time; a C++ program throws through instrumented frames.
//!   These tests skip when Wine or MinGW is not installed.

mod common;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::OnceLock;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic};

// ---------------------------------------------------------------------------------------
// A PE image, as far as unwinding needs it
// ---------------------------------------------------------------------------------------

/// A `RUNTIME_FUNCTION`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Entry {
    begin: u32,
    end: u32,
    unwind: u32,
}

#[derive(Debug, Clone)]
struct Section {
    name: String,
    rva: u32,
    size: u32,
    raw: usize,
    raw_size: usize,
    executable: bool,
}

/// One unwind operation with the prologue offset from which it applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Code {
    Push(u8),
    Alloc(u32),
    SetFp,
    SaveInt(u8, u32),
    SaveXmm(u8, u32),
    MachFrame(bool),
}

/// An `UNWIND_INFO`, version 1.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Info {
    flags: u8,
    prolog: u8,
    frame_register: u8,
    frame_offset: u8,
    codes: Vec<(u8, Code)>,
    chained: Option<Entry>,
    handler: Option<u32>,
}

const UNW_FLAG_HANDLER: u8 = 3;
const UNW_FLAG_CHAININFO: u8 = 4;

struct Pe {
    data: Vec<u8>,
    sections: Vec<Section>,
    /// RVA and size of the function table.
    directory: (u32, u32),
    table: Vec<Entry>,
    /// Unwind information already read, by RVA.
    infos: RefCell<HashMap<u32, Result<Rc<Info>, String>>>,
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

impl Pe {
    fn parse(data: Vec<u8>) -> Pe {
        let layout = common::pe_layout(&data);
        assert!(layout.is_64bit, "these tests are about 64-bit images");
        let mut sections = Vec::new();
        for i in 0..layout.number_of_sections {
            let h = layout.sections + i * 40;
            let name = &data[h..h + 8];
            let end = name.iter().position(|&b| b == 0).unwrap_or(8);
            sections.push(Section {
                name: String::from_utf8_lossy(&name[..end]).into_owned(),
                size: u32_at(&data, h + 8),
                rva: u32_at(&data, h + 12),
                raw_size: u32_at(&data, h + 16) as usize,
                raw: u32_at(&data, h + 20) as usize,
                executable: u32_at(&data, h + 36) & 0x2000_0000 != 0,
            });
        }
        let field = layout.opt + 112 + 3 * 8;
        let directory = (u32_at(&data, field), u32_at(&data, field + 4));
        let mut pe = Pe {
            data,
            sections,
            directory,
            table: Vec::new(),
            infos: RefCell::default(),
        };
        if directory.0 != 0 {
            let bytes = pe
                .read(directory.0, directory.1 as usize)
                .expect("the function table is in the file");
            pe.table = bytes
                .as_chunks::<12>()
                .0
                .iter()
                .map(|b| Entry {
                    begin: u32_at(b, 0),
                    end: u32_at(b, 4),
                    unwind: u32_at(b, 8),
                })
                .collect();
        }
        pe
    }

    fn load(path: &Path) -> Pe {
        Pe::parse(std::fs::read(path).unwrap())
    }

    fn section(&self, name: &str) -> Option<&Section> {
        self.sections.iter().find(|s| s.name == name)
    }

    fn section_at(&self, rva: u32) -> Option<&Section> {
        self.sections
            .iter()
            .find(|s| rva >= s.rva && rva - s.rva < s.size)
    }

    /// The stored bytes from `rva` to the end of its section.
    fn from(&self, rva: u32) -> Option<&[u8]> {
        let s = self.section_at(rva)?;
        let delta = (rva - s.rva) as usize;
        let stored = s.raw_size.min(s.size as usize);
        (delta < stored).then(|| &self.data[s.raw + delta..s.raw + stored])
    }

    fn read(&self, rva: u32, len: usize) -> Option<&[u8]> {
        if len == 0 {
            return Some(&[]);
        }
        self.from(rva)?.get(..len)
    }

    /// The entry the system finds for `rva`: a bisection of the table.
    fn lookup(&self, rva: u32) -> Option<Entry> {
        let i = self.table.partition_point(|e| e.end <= rva);
        self.table.get(i).filter(|e| e.begin <= rva).copied()
    }

    /// The unwind information at `rva`.
    fn info(&self, rva: u32) -> Result<Rc<Info>, String> {
        if let Some(known) = self.infos.borrow().get(&rva) {
            return known.clone();
        }
        let read = self.read_info(rva).map(Rc::new);
        self.infos.borrow_mut().insert(rva, read.clone());
        read
    }

    fn read_info(&self, rva: u32) -> Result<Info, String> {
        let bad = |what: &str| format!("unwind information at {rva:#x}: {what}");
        let header = self.read(rva, 4).ok_or_else(|| bad("not in the file"))?;
        if header[0] & 7 != 1 {
            return Err(bad("not version 1"));
        }
        let flags = header[0] >> 3;
        let count = header[2] as usize;
        let slots: Vec<u16> = self
            .read(rva + 4, count * 2)
            .ok_or_else(|| bad("codes not in the file"))?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        let mut codes = Vec::new();
        let mut i = 0;
        while i < count {
            let offset = (slots[i] & 0xFF) as u8;
            let op = (slots[i] >> 8) & 0xF;
            let info = (slots[i] >> 12) as u8;
            let next = |n: usize| slots.get(i + n).copied().ok_or_else(|| bad("code cut off"));
            let (code, len) = match op {
                0 => (Code::Push(info), 1),
                1 if info == 0 => (Code::Alloc(u32::from(next(1)?) * 8), 2),
                1 => (
                    Code::Alloc(u32::from(next(1)?) | u32::from(next(2)?) << 16),
                    3,
                ),
                2 => (Code::Alloc(u32::from(info) * 8 + 8), 1),
                3 => (Code::SetFp, 1),
                4 => (Code::SaveInt(info, u32::from(next(1)?) * 8), 2),
                5 => (
                    Code::SaveInt(info, u32::from(next(1)?) | u32::from(next(2)?) << 16),
                    3,
                ),
                8 => (Code::SaveXmm(info, u32::from(next(1)?) * 16), 2),
                9 => (
                    Code::SaveXmm(info, u32::from(next(1)?) | u32::from(next(2)?) << 16),
                    3,
                ),
                10 => (Code::MachFrame(info != 0), 1),
                _ => return Err(bad("unknown unwind code")),
            };
            codes.push((offset, code));
            i += len;
        }
        let trailer = rva + 4 + (((count + 1) & !1) * 2) as u32;
        let mut chained = None;
        let mut handler = None;
        if flags & UNW_FLAG_CHAININFO != 0 {
            let b = self
                .read(trailer, 12)
                .ok_or_else(|| bad("chained record not in the file"))?;
            chained = Some(Entry {
                begin: u32_at(b, 0),
                end: u32_at(b, 4),
                unwind: u32_at(b, 8),
            });
        } else if flags & UNW_FLAG_HANDLER != 0 {
            let b = self
                .read(trailer, 4)
                .ok_or_else(|| bad("handler not in the file"))?;
            handler = Some(u32_at(b, 0));
        }
        Ok(Info {
            flags,
            prolog: header[1],
            frame_register: header[3] & 0xF,
            frame_offset: header[3] >> 4,
            codes,
            chained,
            handler,
        })
    }

    /// `BeginAddress` of the record at the end of the chain `entry` starts.
    fn primary(&self, entry: Entry) -> Result<u32, String> {
        let mut entry = entry;
        for _ in 0..=32 {
            match self.info(entry.unwind)?.chained {
                Some(parent) => entry = parent,
                None => return Ok(entry.begin),
            }
        }
        Err("an endless chain".into())
    }
}

// ---------------------------------------------------------------------------------------
// The system unwinder, as published
// ---------------------------------------------------------------------------------------

/// `RtlLookupFunctionEntry` and `RtlVirtualUnwind` for x64, version 1 unwind information.
///
/// Written from the algorithm in the Windows Research Kernel sources
/// (`base/ntos/rtl/amd64/exdsptch.c`) and its later form in the .NET runtime
/// (`src/coreclr/unwinder/amd64/unwinder.cpp`), independently of the rewriter's own reading
/// of it in `src/pe_impl/unwind.rs`. It works on a file image and an invented machine state:
/// registers are numbers, and the stack is a fixed pseudo-random function of the address, so
/// that two unwinds that read the same stack slots get the same values.
mod model {
    use super::{Code, Entry, Pe, UNW_FLAG_CHAININFO, UNW_FLAG_HANDLER};

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Cpu {
        pub rsp: u64,
        /// rax, rcx, rdx, rbx, rsp (unused), rbp, rsi, rdi, r8..r15
        pub gpr: [u64; 16],
        pub xmm: [[u64; 2]; 16],
    }

    /// What is on the stack at `address`.
    pub fn stack(address: u64) -> u64 {
        mix(address ^ 0x5eed_0fa5_7ac4)
    }

    pub fn mix(x: u64) -> u64 {
        let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Which way the unwinder took.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Way {
        /// No function table entry: a leaf function.
        Leaf,
        /// The unwind codes.
        Codes,
        /// The epilogue was simulated.
        Epilogue,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Unwound {
        /// The caller's registers.
        pub cpu: Cpu,
        /// The caller's instruction pointer (a value read from the stack).
        pub rip: u64,
        pub establisher: u64,
        /// RVA of the language handler the dispatcher would call for this frame.
        pub handler: Option<u32>,
        pub way: Way,
        /// The unconditional jump the epilogue test ended at, if it did: its target.
        pub jump: Option<i64>,
    }

    struct Scan {
        in_epilogue: bool,
        add: Option<i64>,
        lea: Option<(usize, i64)>,
        pops: Vec<usize>,
        jump: Option<i64>,
    }

    /// The epilogue test: `add rsp`/`lea rsp`, pops, then a return or a jump out.
    fn scan(pe: &Pe, pc: u32, entry: Entry, repne: bool) -> Result<Scan, String> {
        let info = pe.info(entry.unwind)?;
        let code = pe.from(pc).ok_or("no code at the address")?;
        let at = |i: usize| {
            code.get(i)
                .copied()
                .ok_or("the code runs out of its section")
        };
        let imm32 = |i: usize| -> Result<i64, &str> {
            let b = code
                .get(i..i + 4)
                .ok_or("the code runs out of its section")?;
            Ok(i64::from(i32::from_le_bytes(b.try_into().unwrap())))
        };
        let mut scan = Scan {
            in_epilogue: false,
            add: None,
            lea: None,
            pops: Vec::new(),
            jump: None,
        };
        let mut i = 0;
        if at(0)? == 0x48 && at(1)? == 0x83 && at(2)? == 0xC4 {
            scan.add = Some(i64::from(at(3)? as i8));
            i = 4;
        } else if at(0)? == 0x48 && at(1)? == 0x81 && at(2)? == 0xC4 {
            scan.add = Some(imm32(3)?);
            i = 7;
        } else if at(0)? & 0xFE == 0x48 && at(1)? == 0x8D {
            let register = usize::from(((at(0)? & 1) << 3) | (at(2)? & 7));
            if register != 0 && register == usize::from(info.frame_register) {
                if at(2)? & 0xF8 == 0x60 {
                    scan.lea = Some((register, i64::from(at(3)? as i8)));
                    i = 4;
                } else if at(2)? & 0xF8 == 0xA0 {
                    scan.lea = Some((register, imm32(3)?));
                    i = 7;
                }
            }
        }
        loop {
            if at(i)? & 0xF8 == 0x58 {
                scan.pops.push(usize::from(at(i)? & 7));
                i += 1;
            } else if at(i)? & 0xF0 == 0x40 && at(i + 1)? & 0xF8 == 0x58 {
                scan.pops
                    .push(usize::from(((at(i)? & 1) << 3) | (at(i + 1)? & 7)));
                i += 2;
            } else {
                break;
            }
        }
        if repne && at(i)? == 0xF2 {
            i += 1;
        }
        let b = at(i)?;
        if b == 0xC3 || b == 0xC2 || (b == 0xF3 && at(i + 1)? == 0xC3) {
            scan.in_epilogue = true;
        } else if b == 0xEB || b == 0xE9 {
            let mut target = i64::from(pc) + i as i64;
            if b == 0xEB {
                target += 2 + i64::from(at(i + 1)? as i8);
            } else {
                target += 5 + imm32(i + 1)?;
            }
            scan.jump = Some(target);
            if target < i64::from(entry.begin) || target >= i64::from(entry.end) {
                // Is the target in another part of the same function?
                let same = match u32::try_from(target).ok().and_then(|t| pe.lookup(t)) {
                    Some(other) => {
                        let primary = pe.primary(entry)?;
                        (pe.primary(other)? == primary).then_some(primary)
                    }
                    None => None,
                };
                scan.in_epilogue = match same {
                    None => true,
                    Some(primary) => target == i64::from(primary),
                };
            } else if target == i64::from(entry.begin) && info.flags & UNW_FLAG_CHAININFO == 0 {
                scan.in_epilogue = true;
            }
        } else if (b == 0xFF && at(i + 1)? == 0x25)
            || (b & 0xF8 == 0x48 && at(i + 1)? == 0xFF && at(i + 2)? & 0x38 == 0x20)
        {
            scan.in_epilogue = true;
        }
        Ok(scan)
    }

    /// One step of the unwinder from `pc` (an RVA) with the registers `cpu`. `repne` selects
    /// the later variant, which skips a `repne` prefix in front of the final `ret` or `jmp`.
    pub fn unwind(pe: &Pe, pc: u32, cpu: &Cpu, repne: bool) -> Result<Unwound, String> {
        let mut cpu = cpu.clone();
        let Some(entry) = pe.lookup(pc) else {
            let rip = stack(cpu.rsp);
            cpu.rsp = cpu.rsp.wrapping_add(8);
            return Ok(Unwound {
                cpu,
                rip,
                establisher: 0,
                handler: None,
                way: Way::Leaf,
                jump: None,
            });
        };
        let info = pe.info(entry.unwind)?;
        let prolog_offset = pc - entry.begin;
        let frame_base = |cpu: &Cpu| {
            cpu.gpr[usize::from(info.frame_register)]
                .wrapping_sub(16 * u64::from(info.frame_offset))
        };
        let establisher = if info.frame_register == 0 {
            cpu.rsp
        } else if prolog_offset >= u32::from(info.prolog) || info.chained.is_some() {
            frame_base(&cpu)
        } else {
            let set = info.codes.iter().find(|c| c.1 == Code::SetFp);
            match set {
                Some(&(offset, _)) if prolog_offset >= u32::from(offset) => frame_base(&cpu),
                _ => cpu.rsp,
            }
        };

        let scan = scan(pe, pc, entry, repne)?;
        if scan.in_epilogue {
            if let Some(n) = scan.add {
                cpu.rsp = cpu.rsp.wrapping_add(n as u64);
            } else if let Some((register, n)) = scan.lea {
                cpu.rsp = cpu.gpr[register].wrapping_add(n as u64);
            }
            for &register in &scan.pops {
                cpu.gpr[register] = stack(cpu.rsp);
                cpu.rsp = cpu.rsp.wrapping_add(8);
            }
            let rip = stack(cpu.rsp);
            cpu.rsp = cpu.rsp.wrapping_add(8);
            return Ok(Unwound {
                cpu,
                rip,
                establisher,
                handler: None,
                way: Way::Epilogue,
                jump: scan.jump,
            });
        }

        // The unwind codes of the entry and of every record it is chained to.
        let mut function = entry;
        let mut rip = None;
        let mut depth = 0;
        loop {
            let info = pe.info(function.unwind)?;
            let offset = pc.wrapping_sub(function.begin);
            for &(code_offset, code) in &info.codes {
                if offset < u32::from(code_offset) {
                    continue;
                }
                match code {
                    Code::Push(register) => {
                        cpu.gpr[usize::from(register)] = stack(cpu.rsp);
                        cpu.rsp = cpu.rsp.wrapping_add(8);
                    }
                    Code::Alloc(n) => cpu.rsp = cpu.rsp.wrapping_add(u64::from(n)),
                    Code::SetFp => {
                        cpu.rsp = cpu.gpr[usize::from(info.frame_register)]
                            .wrapping_sub(16 * u64::from(info.frame_offset));
                    }
                    Code::SaveInt(register, at) => {
                        cpu.gpr[usize::from(register)] =
                            stack(establisher.wrapping_add(u64::from(at)));
                    }
                    Code::SaveXmm(register, at) => {
                        let at = establisher.wrapping_add(u64::from(at));
                        cpu.xmm[usize::from(register)] = [stack(at), stack(at.wrapping_add(8))];
                    }
                    Code::MachFrame(error_code) => {
                        let base = cpu.rsp.wrapping_add(if error_code { 8 } else { 0 });
                        rip = Some(stack(base));
                        cpu.rsp = stack(base.wrapping_add(24));
                    }
                }
            }
            match info.chained {
                Some(parent) => {
                    function = parent;
                    depth += 1;
                    if depth > 32 {
                        return Err("an endless chain".into());
                    }
                }
                None => break,
            }
        }
        let rip = rip.unwrap_or_else(|| {
            let rip = stack(cpu.rsp);
            cpu.rsp = cpu.rsp.wrapping_add(8);
            rip
        });
        let last = pe.info(function.unwind)?;
        let offset = pc.wrapping_sub(function.begin);
        let handler = (offset >= u32::from(last.prolog) && last.flags & UNW_FLAG_HANDLER != 0)
            .then_some(last.handler)
            .flatten();
        Ok(Unwound {
            cpu,
            rip,
            establisher,
            handler,
            way: Way::Codes,
            jump: scan.jump,
        })
    }
}

use model::{Cpu, Unwound, Way};

// ---------------------------------------------------------------------------------------
// The trampolines of a rewritten image
// ---------------------------------------------------------------------------------------

/// The first bytes of a coverage trampoline: `lea rsp, [rsp-128]; pushfq; push rax;
/// push rcx; mov rax, [rip+...]`.
const TRAMPOLINE_START: [u8; 14] = [
    0x48, 0x8D, 0xA4, 0x24, 0x80, 0xFF, 0xFF, 0xFF, 0x9C, 0x50, 0x51, 0x48, 0x8B, 0x05,
];
/// Where the trampoline's own instructions start, and how far below the stack pointer the
/// block was entered with each of them runs.
const OWN_CODE: [(u32, u64); 16] = [
    (0, 0),
    (8, 128),
    (9, 136),
    (10, 144),
    (11, 152),
    (18, 152),
    (21, 152),
    (23, 152),
    (30, 152),
    (36, 152),
    (42, 152),
    (45, 152),
    (54, 152),
    (55, 144),
    (56, 136),
    (57, 128),
];
/// Offset of the first displaced instruction.
const DISPLACED_AT: u32 = 65;
/// The save code: from the first instruction that runs with a lowered stack pointer to the
/// first one that gives stack back.
const SAVE_CODE: (u32, u32) = (8, 55);

/// A coverage trampoline, found again in the rewritten image.
#[derive(Debug, Clone)]
struct Tramp {
    /// RVA of the patched block start, and the length of the displaced window.
    site: u32,
    window: u32,
    /// RVA and length of the trampoline.
    start: u32,
    len: u32,
    /// Offsets of the displaced instructions in the window, and of their copies in the
    /// trampoline.
    originals: Vec<u32>,
    copies: Vec<u32>,
    /// If the last displaced instruction is a call, it was relocated as `call .L; add
    /// [rsp], n; jmp target`: the offsets of the second and the third of these.
    call_tail: Option<(u32, u32)>,
    /// The jump back can be reached.
    falls_through: bool,
    jump_back_at: u32,
}

fn decode(bytes: &[u8], ip: u64) -> Vec<Instruction> {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let mut out = Vec::new();
    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            break;
        }
        out.push(instr);
    }
    out
}

/// Find every coverage trampoline of `rewritten` and the block it belongs to, from the
/// images alone: a trampoline starts with a fixed sequence, ends with a jump back into the
/// original code, and the block it belongs to is the one whose first bytes are now a jump
/// to it.
fn find_trampolines(original: &Pe, rewritten: &Pe) -> Vec<Tramp> {
    let added = rewritten.section(".trcov").expect("a .trcov section");
    let stored = &rewritten.data[added.raw..added.raw + added.raw_size.min(added.size as usize)];
    let in_original_code = |rva: i64| {
        u32::try_from(rva)
            .ok()
            .and_then(|rva| original.section_at(rva))
            .is_some_and(|s| s.executable)
    };
    let mut tramps = Vec::new();
    let mut at = 0;
    while at + TRAMPOLINE_START.len() < stored.len() {
        if stored[at..at + TRAMPOLINE_START.len()] != TRAMPOLINE_START {
            at += 8;
            continue;
        }
        let start = added.rva + at as u32;
        let body = &stored[at + DISPLACED_AT as usize..];
        let copies = decode(&body[..body.len().min(64)], u64::from(start + DISPLACED_AT));
        // The jump back is the last `jmp rel32` behind which the original code has a
        // window of whole instructions that is now a jump to this trampoline. (The jump
        // of a relocated call can be another one, when the callee follows the call.)
        let mut found = None;
        for (n, jump) in copies.iter().enumerate() {
            if n == 0 || jump.mnemonic() != Mnemonic::Jmp || jump.len() != 5 {
                continue;
            }
            let back_to = jump.near_branch_target() as i64;
            if !in_original_code(back_to) {
                continue;
            }
            for window in 5..=24u32 {
                let site = (back_to - i64::from(window)) as u32;
                let Some(patch) = rewritten.read(site, 5) else {
                    continue;
                };
                let target = i64::from(site) + 5 + i64::from(u32_at(patch, 1) as i32);
                if patch[0] != 0xE9 || target != i64::from(start) {
                    continue;
                }
                let bytes = original.read(site, window as usize).unwrap();
                let originals = decode(bytes, u64::from(site));
                let whole = originals.iter().map(Instruction::len).sum::<usize>();
                let trailing_call = originals
                    .last()
                    .is_some_and(|i| i.mnemonic() == Mnemonic::Call);
                if whole != window as usize
                    || originals.len() + if trailing_call { 2 } else { 0 } != n
                {
                    continue;
                }
                let last = originals.last().unwrap();
                let offset = |i: &Instruction| (i.ip() - u64::from(start)) as u32;
                found = Some(Tramp {
                    site,
                    window,
                    start,
                    len: (jump.next_ip() - u64::from(start)) as u32,
                    originals: originals
                        .iter()
                        .map(|i| (i.ip() - u64::from(site)) as u32)
                        .collect(),
                    copies: copies[..originals.len()].iter().map(offset).collect(),
                    call_tail: trailing_call.then(|| {
                        let tail = &copies[originals.len()..];
                        (offset(&tail[0]), offset(&tail[1]))
                    }),
                    falls_through: !matches!(
                        last.flow_control(),
                        FlowControl::UnconditionalBranch
                            | FlowControl::IndirectBranch
                            | FlowControl::Return
                            | FlowControl::Call
                            | FlowControl::IndirectCall
                    ),
                    jump_back_at: (jump.ip() - u64::from(start)) as u32,
                });
                break;
            }
        }
        let tramp =
            found.unwrap_or_else(|| panic!("the trampoline at {start:#x} is not understood"));
        at += (tramp.len as usize).next_multiple_of(8);
        tramps.push(tramp);
    }
    tramps
}

/// What one instruction boundary of a trampoline is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Spot {
    /// The first instruction: nothing saved yet.
    First,
    /// The save code: the stack pointer is lowered and only goes down.
    Save,
    /// The three instructions that give the stack back.
    Restore,
    /// A displaced instruction (the index), or the `call .L` a displaced call starts with.
    Displaced(usize),
    /// The instruction that turns the pushed address into the return address of a call.
    CallFixup,
    /// The jump to the callee of a relocated call.
    CallJump,
    /// The jump back to the original code.
    JumpBack,
}

impl Tramp {
    /// The instruction boundaries of the trampoline: offset and kind.
    fn spots(&self) -> Vec<(u32, Spot)> {
        let mut spots = Vec::new();
        for &(offset, _) in &OWN_CODE {
            let spot = if offset == 0 {
                Spot::First
            } else if offset < SAVE_CODE.1 {
                Spot::Save
            } else {
                Spot::Restore
            };
            spots.push((offset, spot));
        }
        for (i, &copy) in self.copies.iter().enumerate() {
            spots.push((copy, Spot::Displaced(i)));
        }
        if let Some((fixup, jump)) = self.call_tail {
            spots.push((fixup, Spot::CallFixup));
            spots.push((jump, Spot::CallJump));
        }
        spots.push((self.jump_back_at, Spot::JumpBack));
        spots
    }

    /// What the instruction at `offset` of the trampoline is.
    fn spot(&self, offset: u32) -> Option<Spot> {
        self.spots()
            .into_iter()
            .find(|s| s.0 == offset)
            .map(|s| s.1)
    }

    /// The instruction of the original image whose state the trampoline is in at `spot`,
    /// and how far the stack pointer is below what it is there.
    fn original_of(&self, offset: u32, spot: Spot) -> Option<(u32, u64)> {
        match spot {
            Spot::First | Spot::Save | Spot::Restore => {
                let depth = OWN_CODE.iter().find(|o| o.0 == offset)?.1;
                Some((self.site, depth))
            }
            Spot::Displaced(i) => Some((self.site + self.originals[i], 0)),
            Spot::JumpBack => Some((self.site + self.window, 0)),
            Spot::CallFixup | Spot::CallJump => None,
        }
    }
}

// ---------------------------------------------------------------------------------------
// Checks on a rewritten image
// ---------------------------------------------------------------------------------------

/// Entries of `rewritten` that the rewrite added, after checking the table as a whole: it
/// lies in the added section, starts with the original entries in their order, is sorted
/// without overlap, and every added entry is inside the added section.
fn added_entries<'a>(original: &Pe, rewritten: &'a Pe) -> &'a [Entry] {
    let added = rewritten.section(".trcov").expect("a .trcov section");
    let inside = |rva: u32| rva >= added.rva && rva - added.rva <= added.size;
    let (table_rva, table_size) = rewritten.directory;
    assert!(
        inside(table_rva) && inside(table_rva + table_size),
        "the exception directory must point into the added section"
    );
    assert_eq!(table_rva % 4, 0);
    assert_eq!(table_size % 12, 0);

    let kept = original.table.len();
    assert!(rewritten.table.len() > kept, "no entry was added");
    assert_eq!(
        &rewritten.table[..kept],
        &original.table[..],
        "the original entries must come first, unchanged"
    );
    for pair in rewritten.table.windows(2) {
        assert!(
            pair[0].begin < pair[0].end && pair[0].end <= pair[1].begin,
            "the table is not sorted: {pair:x?}"
        );
    }
    let new = &rewritten.table[kept..];
    for entry in new {
        assert!(
            inside(entry.begin) && inside(entry.end) && inside(entry.unwind),
            "an added entry outside the added section: {entry:x?}"
        );
        assert_eq!(entry.unwind % 4, 0);
    }
    // The old table and the old unwind information are where they were.
    for name in [".pdata", ".xdata"] {
        let (Some(old), Some(new)) = (original.section(name), rewritten.section(name)) else {
            continue;
        };
        assert_eq!((old.rva, old.size), (new.rva, new.size));
        assert_eq!(
            original.data[old.raw..old.raw + old.raw_size],
            rewritten.data[new.raw..new.raw + new.raw_size],
            "{name} was changed"
        );
    }
    new
}

/// The trampoline `rva` lies in.
fn tramp_at(tramps: &[Tramp], rva: u32) -> Option<&Tramp> {
    let i = tramps.partition_point(|t| t.start <= rva);
    let tramp = tramps.get(i.checked_sub(1)?)?;
    (rva - tramp.start < tramp.len).then_some(tramp)
}

/// A machine state for the model, determined by `seed`: arbitrary registers and an
/// arbitrary stack pointer.
///
/// With `settled` it is a state the function at `pc` can be in at the first instruction of
/// its epilogue, when its frame is whole and it has put its registers back: the frame
/// register (if it has one) holds what the prologue leaves there for this stack pointer,
/// and every register the prologue saved with a move holds what is in its save slot. That
/// is the only state in which the unwinder may read such an instruction either way, as an
/// epilogue or with the unwind codes.
fn state(original: &Pe, pc: u32, seed: u64, settled: bool) -> Cpu {
    let mut gpr = [0u64; 16];
    for (i, register) in gpr.iter_mut().enumerate() {
        *register = model::mix(seed.wrapping_mul(31).wrapping_add(i as u64));
    }
    let mut xmm = [[0u64; 2]; 16];
    for (i, register) in xmm.iter_mut().enumerate() {
        *register = [
            model::mix(seed ^ (0x100 + i as u64)),
            model::mix(seed ^ (0x200 + i as u64)),
        ];
    }
    let rsp = 0x0000_7FF0_0000_0000 + (model::mix(seed) & 0xFFFF_FFF0);
    let Some(entry) = original.lookup(pc).filter(|_| settled) else {
        return Cpu { rsp, gpr, xmm };
    };
    // The unwind information of the function, through its chain.
    let mut infos = Vec::new();
    let mut next = Some(entry);
    while let Some(entry) = next.take()
        && infos.len() <= 32
        && let Ok(info) = original.info(entry.unwind)
    {
        next = info.chained;
        infos.push(info);
    }
    let Some(first) = infos.first() else {
        return Cpu { rsp, gpr, xmm };
    };
    let frame_register = usize::from(first.frame_register);
    let mut base = rsp;
    if frame_register != 0 {
        // Allocations listed in front of SET_FPREG were made after the register was set.
        let later: u64 = infos
            .iter()
            .flat_map(|info| &info.codes)
            .take_while(|c| c.1 != Code::SetFp)
            .map(|c| match c.1 {
                Code::Alloc(n) => u64::from(n),
                _ => 0,
            })
            .sum();
        gpr[frame_register] = rsp + 16 * u64::from(first.frame_offset) + later;
        base = rsp + later;
    }
    for &(_, code) in infos.iter().flat_map(|info| &info.codes) {
        match code {
            Code::SaveInt(register, at) if usize::from(register) != frame_register => {
                gpr[usize::from(register)] = model::stack(base + u64::from(at));
            }
            Code::SaveXmm(register, at) => {
                let at = base + u64::from(at);
                xmm[usize::from(register)] = [model::stack(at), model::stack(at + 8)];
            }
            _ => {}
        }
    }
    Cpu { rsp, gpr, xmm }
}

fn spot_name(spot: Spot) -> &'static str {
    match spot {
        Spot::First => "first instruction",
        Spot::Save => "save code",
        Spot::Restore => "restore code",
        Spot::Displaced(_) => "displaced instruction",
        Spot::CallFixup => "call fix-up",
        Spot::CallJump => "jump of a relocated call",
        Spot::JumpBack => "jump back",
    }
}

/// True if the unwinder says the same about the caller in the original (`old`) and in the
/// rewritten image (`new`). With `frame`, the establisher frame and the handler have to
/// agree as well.
///
/// One difference in the handler is accepted: the first instruction of an epilogue, where
/// the original names no handler because it simulates the epilogue. Its copy in a
/// trampoline (and the trampoline code that runs just before it) is followed by other
/// bytes, is unwound with the unwind codes like the function's body, the frame still being
/// whole, and so has the function's handler.
fn same(old: &Unwound, new: &Unwound, frame: bool) -> bool {
    let epilogue_start = old.way == Way::Epilogue && new.way == Way::Codes && old.handler.is_none();
    old.cpu == new.cpu
        && old.rip == new.rip
        && (!frame
            || (old.establisher == new.establisher
                && (old.handler == new.handler || epilogue_start)))
}

/// Unwind from `pc_new` in the rewritten image and from `pc_old` in the original, with the
/// stack pointer `depth` lower in the rewritten image, and say how the results differ if
/// they do. Both variants of the algorithm are run, each from a settled and from an
/// arbitrary state (see [`state`]).
fn agree(
    original: &Pe,
    rewritten: &Pe,
    (pc_new, pc_old): (u32, u32),
    depth: u64,
    frame: bool,
) -> Result<(), String> {
    for repne in [false, true] {
        for (round, settled) in [(0u64, true), (1, false)] {
            let seed = (u64::from(pc_new) << 8) | (round << 1) | u64::from(repne);
            let old_state = state(original, pc_old, seed, settled);
            let mut new_state = old_state.clone();
            new_state.rsp -= depth;
            let old = model::unwind(original, pc_old, &old_state, repne)
                .map_err(|e| format!("the original at {pc_old:#x}: {e}"))?;
            let new = model::unwind(rewritten, pc_new, &new_state, repne)
                .map_err(|e| format!("the rewritten image at {pc_new:#x}: {e}"))?;
            if same(&old, &new, frame) {
                continue;
            }
            // The first instruction of an epilogue, simulated in the original and unwound
            // with the codes in the rewritten image: the two agree in the state the
            // function is in there (the settled one, which has passed), not in any other.
            if !settled && old.way == Way::Epilogue && new.way == Way::Codes {
                continue;
            }
            return Err(format!(
                "the rewritten image at {pc_new:#x} unwinds differently from the original at \
                 {pc_old:#x} (variant {repne}, settled {settled}):\n  original {old:x?}\n  \
                 rewritten {new:x?}"
            ));
        }
    }
    Ok(())
}

/// What the model run over a rewritten image found.
#[derive(Debug, Default)]
struct ModelReport {
    /// Instructions of trampolines that have an entry, each compared with its original.
    described: usize,
    /// The same, by kind of instruction.
    by_spot: BTreeMap<&'static str, usize>,
    /// Patched block starts, and how many of them jump to a trampoline that is part of the
    /// same function for the unwinder.
    sites: usize,
    linked_sites: usize,
    /// Instructions of the original code compared between the two images.
    original_instructions: usize,
    /// Of those, the ones the rewritten image unwinds differently, all of them through a
    /// patched block start that is not linked to its function.
    misread: usize,
}

/// Run the model of the system unwinder over `rewritten` and compare it with `original`:
///
/// 1. At every instruction of a trampoline that has a function table entry, the unwinder
///    must arrive at the caller state it arrives at for the corresponding instruction of
///    the original image (for the trampoline's own code: for the block start, with the
///    stack pointer where it was). An entry that covers anything else fails the check.
/// 2. At every instruction of the original code, the rewritten image must unwind as the
///    original does. The one exception that is tolerated, and counted, is an instruction
///    from which the unwinder's epilogue test runs into a patched block start whose
///    trampoline has no entry chained to the function (a block without an exact
///    description: the test then takes the jump for a tail call, as it did for every
///    patched block before the rewrite wrote unwind information).
fn check_with_model(original: &Pe, rewritten: &Pe, tramps: &[Tramp]) -> ModelReport {
    let mut report = ModelReport::default();
    let new = added_entries(original, rewritten);

    // 1. Every instruction that an added entry covers.
    for entry in new {
        let tramp = tramp_at(tramps, entry.begin)
            .unwrap_or_else(|| panic!("the entry {entry:x?} is not in a trampoline"));
        assert!(
            entry.end <= tramp.start + tramp.len,
            "the entry {entry:x?} runs out of its trampoline"
        );
        let info = rewritten
            .info(entry.unwind)
            .expect("readable unwind information");
        let spots = tramp.spots();
        let begin = entry.begin - tramp.start;
        let end = entry.end - tramp.start;
        assert!(
            spots.iter().any(|s| s.0 == begin),
            "the entry {entry:x?} does not start at an instruction"
        );
        for &(offset, spot) in spots.iter().filter(|s| s.0 >= begin && s.0 < end) {
            let what = spot_name(spot);
            let (pc_old, depth) = tramp
                .original_of(offset, spot)
                .unwrap_or_else(|| panic!("the entry {entry:x?} covers the {what}"));
            assert!(
                spot != Spot::JumpBack || tramp.falls_through,
                "the entry {entry:x?} covers a jump back that cannot run"
            );
            // The frame and the handler have to be the function's wherever the function's
            // own entry is used (a chained record) and in a displaced prologue. The save
            // code is described without a handler: it is in no guarded region.
            let chained = info.chained.is_some();
            let frame = matches!(spot, Spot::Displaced(_) | Spot::JumpBack) || chained;
            let pcs = (tramp.start + offset, pc_old);
            agree(original, rewritten, pcs, depth, frame).unwrap_or_else(|e| panic!("{what}: {e}"));
            report.described += 1;
            *report.by_spot.entry(what).or_default() += 1;
        }
        if let Some(parent) = info.chained {
            assert!(
                original.lookup(parent.begin) == Some(parent),
                "the entry {entry:x?} is chained to {parent:x?}, which is not an original entry"
            );
        }
    }

    // 2. Every instruction of the original code, in both images.
    let linked = |tramp: &Tramp| {
        let Some(function) = original.lookup(tramp.site) else {
            return false;
        };
        rewritten
            .lookup(tramp.start)
            .is_some_and(|e| rewritten.primary(e).ok() == original.primary(function).ok())
    };
    let by_site: BTreeMap<u32, &Tramp> = tramps.iter().map(|t| (t.site, t)).collect();
    let by_start: BTreeMap<u32, &Tramp> = tramps.iter().map(|t| (t.start, t)).collect();
    report.sites = tramps.len();
    report.linked_sites = tramps.iter().filter(|t| linked(t)).count();
    for function in &original.table {
        let Some(code) = original.read(function.begin, (function.end - function.begin) as usize)
        else {
            continue;
        };
        for instr in decode(code, u64::from(function.begin)) {
            let pc = instr.ip() as u32;
            // The bytes behind a patched block start are padding that never runs.
            let inside_a_patch = by_site
                .range(..pc)
                .next_back()
                .is_some_and(|(&site, t)| pc < site + t.window);
            if inside_a_patch {
                continue;
            }
            report.original_instructions += 1;
            let Err(difference) = agree(original, rewritten, (pc, pc), 0, true) else {
                continue;
            };
            // Tolerated only if the epilogue test ended at a jump to a trampoline that is
            // not linked to this function.
            let seed_state = state(original, pc, 1, true);
            let through_unlinked_patch = [false, true].iter().any(|&repne| {
                model::unwind(rewritten, pc, &seed_state, repne)
                    .ok()
                    .and_then(|u| u.jump)
                    .and_then(|target| u32::try_from(target).ok())
                    .and_then(|target| by_start.get(&target))
                    .is_some_and(|t| !linked(t))
            });
            assert!(through_unlinked_patch, "original code: {difference}");
            report.misread += 1;
        }
    }
    report
}

/// Where a block starts, as far as unwinding goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Start {
    /// Behind the prologue of its function.
    Body,
    /// At the first instruction of a function that has a prologue.
    Function,
    /// Inside a prologue.
    InPrologue,
    /// Outside every function table entry: leaf code.
    Leaf,
}

/// What the unwinder gets at an instruction of a trampoline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Unwinds {
    /// It has a function table entry (which [`check_with_model`] holds to be right).
    WithEntry,
    /// It has none and needs none: "the return address is at the stack pointer" is what
    /// the original says there too.
    RightWithout,
    /// It has none, and the unwinder is wrong there.
    WrongWithout,
}

/// The instructions of all trampolines of an image that can run, counted by where their
/// block starts, what they are and what the unwinder gets there.
#[derive(Debug, Default)]
struct Coverage {
    counts: BTreeMap<(Start, &'static str, Unwinds), usize>,
    /// Blocks by where they start, and those among them with an instruction at which the
    /// unwinder is wrong, the restore code and the call fix-up apart.
    blocks: BTreeMap<Start, usize>,
    blocks_with_a_gap: BTreeMap<Start, usize>,
    /// The instructions at which the unwinder is wrong, by the documented reason...
    gaps: BTreeMap<Gap, usize>,
    /// ...and those for which there is none: where and what they are.
    undocumented: Vec<String>,
}

impl Coverage {
    fn count(&self, start: Start, spot: &str, unwinds: Unwinds) -> usize {
        self.counts
            .get(&(start, spot, unwinds))
            .copied()
            .unwrap_or(0)
    }

    /// Instructions of one kind in blocks that start at `start`: all, and those with a
    /// function table entry.
    fn described(&self, start: Start, spot: &str) -> (usize, usize) {
        let with_entry = self.count(start, spot, Unwinds::WithEntry);
        let without = self.count(start, spot, Unwinds::RightWithout)
            + self.count(start, spot, Unwinds::WrongWithout);
        (with_entry + without, with_entry)
    }
}

fn block_start(original: &Pe, tramp: &Tramp) -> Start {
    let Some(function) = original.lookup(tramp.site) else {
        return Start::Leaf;
    };
    let prolog = original.info(function.unwind).map_or(0, |i| i.prolog);
    match tramp.site - function.begin {
        offset if offset >= u32::from(prolog) => Start::Body,
        0 => Start::Function,
        _ => Start::InPrologue,
    }
}

fn coverage(original: &Pe, rewritten: &Pe, tramps: &[Tramp]) -> Coverage {
    let mut coverage = Coverage::default();
    for tramp in tramps {
        let start = block_start(original, tramp);
        *coverage.blocks.entry(start).or_default() += 1;
        let mut gap = false;
        for (offset, spot) in tramp.spots() {
            if spot == Spot::JumpBack && !tramp.falls_through {
                continue;
            }
            let pc = tramp.start + offset;
            let unwinds = if rewritten.lookup(pc).is_some() {
                Unwinds::WithEntry
            } else {
                let right = match tramp.original_of(offset, spot) {
                    Some((pc_old, depth)) => {
                        agree(original, rewritten, (pc, pc_old), depth, false).is_ok()
                    }
                    // Not from the model, which has no stack contents to speak of: the
                    // return address a relocated call pushed is at the stack pointer, and
                    // is right once the fix-up has run.
                    None => spot == Spot::CallJump,
                };
                if right {
                    Unwinds::RightWithout
                } else {
                    gap |= !matches!(spot, Spot::Restore | Spot::CallFixup);
                    match documented_gap(original, rewritten, tramp, offset) {
                        Some(reason) => *coverage.gaps.entry(reason).or_default() += 1,
                        None => coverage.undocumented.push(format!(
                            "{pc:#x}: {spot:?} of the block at {:#x}, which starts {start:?} \
                             ({:02x?})",
                            tramp.site,
                            original.read(tramp.site, tramp.window as usize + 8)
                        )),
                    }
                    Unwinds::WrongWithout
                }
            };
            *coverage
                .counts
                .entry((start, spot_name(spot), unwinds))
                .or_default() += 1;
        }
        if gap {
            *coverage.blocks_with_a_gap.entry(start).or_default() += 1;
        }
    }
    coverage
}

/// Why the unwinder may be wrong at an instruction of a trampoline: the cases that
/// `src/pe_impl/unwind.rs` lists as not described.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Gap {
    /// The three instructions that give the trampoline's stack back.
    RestoreCode,
    /// The instruction that corrects the return address a relocated call pushed.
    CallFixup,
    /// An instruction of an epilogue that the window cuts in two, or the jump back into
    /// an epilogue: described only where the instruction itself shows the unwinder that
    /// the frame is still whole.
    CutEpilogue,
    /// The jump back into a prologue.
    BackIntoPrologue,
    /// A prologue that allocates with `add rsp, -n`: with the jump back behind it, the
    /// unwinder takes the copy of that instruction for the start of an epilogue.
    AllocationReadAsEpilogue,
    /// Anything in a block that has no entry at all: one that starts inside a prologue or
    /// inside an epilogue, or in a function whose unwind information cannot be used.
    BlockWithoutDescription,
}

/// The documented reason for which the instruction at `offset` of `tramp` may be without a
/// right description, if there is one.
fn documented_gap(original: &Pe, rewritten: &Pe, tramp: &Tramp, offset: u32) -> Option<Gap> {
    let function = original.lookup(tramp.site);
    let in_epilogue = |pc: u32| {
        let cpu = state(original, pc, 0, true);
        model::unwind(original, pc, &cpu, false).is_ok_and(|u| u.way == Way::Epilogue)
    };
    let back_to = tramp.site + tramp.window;
    let gap = match tramp.spot(offset)? {
        Spot::Restore => Some(Gap::RestoreCode),
        Spot::CallFixup => Some(Gap::CallFixup),
        Spot::Displaced(i) => {
            let pc = tramp.site + tramp.originals[i];
            let add_rsp = original
                .read(pc, 3)
                .is_some_and(|b| b[0] == 0x48 && (b[1] == 0x83 || b[1] == 0x81) && b[2] == 0xC4);
            if tramp.falls_through && in_epilogue(pc) {
                Some(Gap::CutEpilogue)
            } else {
                (add_rsp && block_start(original, tramp) == Start::Function)
                    .then_some(Gap::AllocationReadAsEpilogue)
            }
        }
        Spot::JumpBack if in_epilogue(back_to) => Some(Gap::CutEpilogue),
        Spot::JumpBack => function
            .and_then(|f| Some(back_to - f.begin < u32::from(original.info(f.unwind).ok()?.prolog)))
            .unwrap_or(false)
            .then_some(Gap::BackIntoPrologue),
        Spot::First | Spot::Save | Spot::CallJump => None,
    };
    gap.or_else(|| {
        // A block that may be left without any entry, and was.
        let function = function?;
        let may_be = block_start(original, tramp) == Start::InPrologue
            || in_epilogue(tramp.site)
            || original.info(function.unwind).is_err();
        let described = tramp
            .spots()
            .iter()
            .any(|s| rewritten.lookup(tramp.start + s.0).is_some());
        (may_be && !described).then_some(Gap::BlockWithoutDescription)
    })
}

// ---------------------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------------------

/// A program and its coverage-instrumented copy.
struct Rewritten {
    original: PathBuf,
    rewritten: PathBuf,
    blocks: usize,
    _dir: tempfile::TempDir,
}

fn rewrite_into(dir: tempfile::TempDir, original: PathBuf) -> Rewritten {
    let extension = original.extension().unwrap().to_str().unwrap();
    let rewritten = dir.path().join(format!("rewritten.{extension}"));
    let result = common::rewrite_pe(&original, &rewritten);
    Rewritten {
        original,
        rewritten,
        blocks: result.blocks_instrumented,
        _dir: dir,
    }
}

/// Compile a C fixture with MinGW and rewrite it.
fn build_c(fixture: &str, flags: &[&str]) -> Rewritten {
    let dir = common::test_dir();
    let source = std::fs::read_to_string(common::fixture(fixture)).unwrap();
    let original = common::compile_pe_with(dir.path(), "program", &source, 64, flags)
        .expect("MinGW compile failed");
    rewrite_into(dir, original)
}

/// The probe (`tests/fixtures/pe_unwind_probe.c`) and its rewritten copy, built once.
fn probe() -> Option<&'static Rewritten> {
    static PROBE: OnceLock<Option<Rewritten>> = OnceLock::new();
    PROBE
        .get_or_init(|| {
            if !common::mingw_available() {
                eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
                return None;
            }
            Some(build_c("pe_unwind_probe.c", &["-O2"]))
        })
        .as_ref()
}

// ---------------------------------------------------------------------------------------
// The table and the chained entries
// ---------------------------------------------------------------------------------------

#[test]
fn the_new_function_table_keeps_the_original_entries_and_is_sorted() {
    let Some(probe) = probe() else {
        return;
    };
    let original = Pe::load(&probe.original);
    let rewritten = Pe::load(&probe.rewritten);
    assert!(!original.table.is_empty(), "MinGW writes a function table");
    let new = added_entries(&original, &rewritten);

    // Every chained record names a real entry of the original table, in full.
    let mut chained = 0;
    for entry in new {
        let info = rewritten
            .info(entry.unwind)
            .expect("readable unwind information");
        if let Some(parent) = info.chained {
            assert!(
                original.lookup(parent.begin) == Some(parent),
                "{entry:x?} is chained to {parent:x?}, which is not an original entry"
            );
            assert!(info.codes.is_empty() && info.prolog == 0);
            chained += 1;
        }
    }
    assert!(chained > 0, "no chained entry among {} new ones", new.len());

    // Each trampoline is found again, and every added entry lies in one of them.
    let tramps = find_trampolines(&original, &rewritten);
    assert_eq!(
        tramps.len(),
        probe.blocks,
        "one trampoline per instrumented block"
    );
    for entry in new {
        let tramp = tramp_at(&tramps, entry.begin).expect("an entry outside every trampoline");
        assert!(entry.end <= tramp.start + tramp.len);
    }
}

/// One function table entry as `llvm-readobj --unwind` lists it.
#[derive(Debug, Default, PartialEq, Eq)]
struct Listed {
    entry: Option<Entry>,
    flags: u8,
    prolog: u8,
    codes: Vec<(u8, Code)>,
    chained: Option<Entry>,
}

/// What `llvm-readobj --unwind` says about `exe`. It must have no complaint.
fn readobj_unwind(exe: &Path) -> Vec<Listed> {
    let out = Command::new("llvm-readobj")
        .arg("--unwind")
        .arg(exe)
        .output()
        .unwrap();
    let errors = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success() && errors.trim().is_empty(),
        "llvm-readobj --unwind {}: {errors}",
        exe.display()
    );
    let data = std::fs::read(exe).unwrap();
    let opt = common::pe_layout(&data).opt;
    let image_base = u64::from_le_bytes(data[opt + 24..opt + 32].try_into().unwrap());

    const REGISTERS: [&str; 16] = [
        "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", "R8", "R9", "R10", "R11", "R12",
        "R13", "R14", "R15",
    ];
    let hex = |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16).unwrap();
    // `Key: name (0x140001000)`: the address as an RVA.
    let address = |line: &str| {
        let (_, value) = line.rsplit_once("(0x").unwrap();
        (hex(value.trim_end_matches(')')) - image_base) as u32
    };
    let mut listed: Vec<Listed> = Vec::new();
    // The three address lines of a chained record come inside `Chained {`.
    let mut record: Option<[u32; 3]> = None;
    let mut filled = 0;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    for line in text.lines().map(str::trim) {
        if line == "RuntimeFunction {" {
            listed.push(Listed::default());
            record = Some([0; 3]);
            filled = 0;
            continue;
        }
        let Some(current) = listed.last_mut() else {
            continue;
        };
        let (key, value) = line.split_once(": ").unwrap_or((line, ""));
        match key {
            "Chained {" => {
                record = Some([0; 3]);
                filled = 0;
            }
            "StartAddress" | "EndAddress" | "UnwindInfoAddress" => {
                let fields = record.as_mut().expect("an address outside a record");
                fields[filled] = address(line);
                filled += 1;
                if filled == 3 {
                    let [begin, end, unwind] = record.take().unwrap();
                    let entry = Some(Entry { begin, end, unwind });
                    if current.entry.is_none() {
                        current.entry = entry;
                    } else {
                        current.chained = entry;
                    }
                }
            }
            "PrologSize" => current.prolog = value.parse().unwrap(),
            _ if key.starts_with("Flags [") => {
                let (_, flags) = line.rsplit_once("(0x").unwrap();
                current.flags = hex(flags.trim_end_matches(')')) as u8;
            }
            // An unwind code: `0x0C: PUSH_NONVOL reg=RBX`.
            _ if key.starts_with("0x") && !value.is_empty() => {
                let mut words = value.split([' ', ',']).filter(|w| !w.is_empty());
                let name = words.next().unwrap();
                let arguments: BTreeMap<&str, &str> =
                    words.filter_map(|w| w.split_once('=')).collect();
                let register = |prefix: &str| {
                    let name = arguments["reg"];
                    match name.strip_prefix(prefix) {
                        Some(number) if prefix == "XMM" => number.parse::<u8>().unwrap(),
                        _ => REGISTERS.iter().position(|r| *r == name).unwrap() as u8,
                    }
                };
                let code = match name {
                    "PUSH_NONVOL" => Code::Push(register("")),
                    "ALLOC_SMALL" | "ALLOC_LARGE" => {
                        Code::Alloc(arguments["size"].parse().unwrap())
                    }
                    "SET_FPREG" => Code::SetFp,
                    "SAVE_NONVOL" | "SAVE_NONVOL_FAR" => {
                        Code::SaveInt(register(""), hex(arguments["offset"]) as u32)
                    }
                    "SAVE_XMM128" | "SAVE_XMM128_FAR" => {
                        Code::SaveXmm(register("XMM"), hex(arguments["offset"]) as u32)
                    }
                    "PUSH_MACHFRAME" => Code::MachFrame(arguments["errcode"] == "yes"),
                    other => panic!("llvm-readobj lists an unwind code {other}: {line}"),
                };
                current.codes.push((hex(key) as u8, code));
            }
            _ => {}
        }
    }
    listed
}

#[test]
fn llvm_readobj_reads_the_new_table() {
    let Some(probe) = probe() else {
        return;
    };
    if !common::require_tools(&["llvm-readobj"]) {
        return;
    }
    let original = Pe::load(&probe.original);
    let rewritten = Pe::load(&probe.rewritten);
    // What the tool reads must be what this file's own reader reads: the two were written
    // independently of each other, and of the rewriter.
    let agree = |listed: &[Listed], pe: &Pe, what: &str| {
        assert_eq!(listed.len(), pe.table.len(), "{what}: entries listed");
        for (listed, entry) in listed.iter().zip(&pe.table) {
            let info = pe.info(entry.unwind).unwrap();
            let expected = Listed {
                entry: Some(*entry),
                flags: info.flags,
                prolog: info.prolog,
                codes: info.codes.clone(),
                chained: info.chained,
            };
            assert_eq!(
                listed, &expected,
                "{what}: llvm-readobj reads {entry:x?} differently"
            );
        }
    };

    // The rewritten image as it is. The tool goes by the name of the section, `.pdata`,
    // not by the exception directory, so what it accepts here is the original table, which
    // is still where it was.
    agree(&readobj_unwind(&probe.original), &original, "original");
    agree(
        &readobj_unwind(&probe.rewritten),
        &original,
        "rewritten, section .pdata",
    );

    // The table the directory names (the one the system uses): the tool is given a copy of
    // the image in which the header of `.pdata` describes that table.
    let mut view = rewritten.data.clone();
    let index = rewritten
        .sections
        .iter()
        .position(|s| s.name == ".pdata")
        .unwrap();
    let header = common::pe_layout(&view).sections + index * 40;
    let (rva, size) = rewritten.directory;
    let holder = rewritten.section_at(rva).unwrap();
    assert_eq!(holder.name, ".trcov");
    let raw = holder.raw + (rva - holder.rva) as usize;
    common::put_u32(&mut view, header + 8, size);
    common::put_u32(&mut view, header + 12, rva);
    common::put_u32(&mut view, header + 16, size);
    common::put_u32(&mut view, header + 20, raw as u32);
    let path = probe.rewritten.with_file_name("table_as_pdata.exe");
    std::fs::write(&path, &view).unwrap();
    let listed = readobj_unwind(&path);
    agree(&listed, &rewritten, "rewritten, exception directory");
    // It follows the chained records, too.
    let chained = listed.iter().filter(|l| l.chained.is_some()).count();
    assert!(
        chained > 1000 && listed.len() >= original.table.len() + chained,
        "{chained} chained entries among {} listed",
        listed.len()
    );
}

/// A library of the MinGW runtime that is not a small C program: the GCC runtime, with
/// hand-written assembly, the unwinder itself and functions split into hot and cold parts.
fn gcc_runtime() -> Option<PathBuf> {
    Command::new("x86_64-w64-mingw32-gcc")
        .arg("-print-file-name=libgcc_s_seh-1.dll")
        .output()
        .ok()
        .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()))
        .filter(|p| p.is_file())
}

/// Print what [`coverage`] counted, one line per kind of block and of instruction.
fn print_coverage(name: &str, coverage: &Coverage) {
    for (start, blocks) in &coverage.blocks {
        let gaps = coverage.blocks_with_a_gap.get(start).copied().unwrap_or(0);
        eprintln!("{name}: {blocks} blocks start {start:?}, {gaps} of them with a gap");
        let mut spots: Vec<&str> = coverage
            .counts
            .keys()
            .filter(|k| k.0 == *start)
            .map(|k| k.1)
            .collect();
        spots.dedup();
        for spot in spots {
            eprintln!(
                "{name}:   {spot}: {} with an entry, {} right without one, {} wrong",
                coverage.count(*start, spot, Unwinds::WithEntry),
                coverage.count(*start, spot, Unwinds::RightWithout),
                coverage.count(*start, spot, Unwinds::WrongWithout),
            );
        }
    }
    eprintln!(
        "{name}: instructions at which the unwinder is wrong, by reason: {:?}, and {} for no \
         documented reason",
        coverage.gaps,
        coverage.undocumented.len()
    );
    for what in coverage.undocumented.iter().take(20) {
        eprintln!("{name}:   {what}");
    }
}

#[test]
fn the_system_unwinder_as_published_agrees_with_the_original_everywhere() {
    let Some(probe) = probe() else {
        return;
    };
    // The probe as the other tests use it, the probe with a frame pointer in every function
    // of its own, and a real library. More images can be named in TRUANT_UNWIND_IMAGES
    // (separated by ':').
    let unoptimised = build_c("pe_unwind_probe.c", &["-O0"]);
    let extra = std::env::var("TRUANT_UNWIND_IMAGES").unwrap_or_default();
    let images: Vec<(String, Rewritten)> = gcc_runtime()
        .into_iter()
        .chain(
            extra
                .split(':')
                .filter(|p| !p.is_empty())
                .map(PathBuf::from),
        )
        .map(|image| {
            let name = image.file_name().unwrap().to_string_lossy().into_owned();
            (name, rewrite_into(common::test_dir(), image))
        })
        .collect();
    let mut programs = vec![("probe -O2", probe), ("probe -O0", &unoptimised)];
    programs.extend(images.iter().map(|(name, image)| (name.as_str(), image)));

    for (name, program) in programs {
        let original = Pe::load(&program.original);
        let rewritten = Pe::load(&program.rewritten);
        let tramps = find_trampolines(&original, &rewritten);
        assert_eq!(tramps.len(), program.blocks, "{name}: trampolines found");
        let report = check_with_model(&original, &rewritten, &tramps);
        eprintln!(
            "{name}: {} blocks; {} trampoline instructions with an entry agree with their \
             originals {:?}; {} of {} patched block starts are linked to their function; {} \
             original instructions compared, {} read differently (through an unlinked patch)",
            program.blocks,
            report.described,
            report.by_spot,
            report.linked_sites,
            report.sites,
            report.original_instructions,
            report.misread,
        );
        let coverage = coverage(&original, &rewritten, &tramps);
        print_coverage(name, &coverage);

        // Behind the prologue, nearly every block is linked to its function (the first
        // instruction of its trampoline has an entry), and nearly every displaced
        // instruction is described. What is not is an epilogue cut in two, or a block that
        // starts inside one.
        let body = coverage.blocks.get(&Start::Body).copied().unwrap_or(0);
        let (firsts, linked) = coverage.described(Start::Body, "first instruction");
        assert_eq!(firsts, body);
        assert!(
            body > 100 && linked * 100 >= body * 99,
            "{name}: {linked} of {body} blocks behind a prologue are linked"
        );
        let (displaced, with_entry) = coverage.described(Start::Body, "displaced instruction");
        assert!(
            with_entry * 100 >= displaced * 97,
            "{name}: {with_entry} of {displaced} displaced instructions behind a prologue \
             have an entry"
        );
        // (A block that starts inside a prologue or an epilogue is not linked either, and
        // the instruction in front of it is read through its patch as well.)
        let unlinked = report.sites - report.linked_sites;
        assert!(
            report.misread <= 2 * unlinked,
            "{name}: {} instructions read differently for {} unlinked blocks",
            report.misread,
            unlinked
        );
        // Wherever the unwinder is still wrong in a trampoline, that is a documented gap.
        assert!(
            coverage.undocumented.is_empty(),
            "{name}: the unwinder is wrong where no documented gap is: {:#?}",
            coverage.undocumented
        );
    }
}

// ---------------------------------------------------------------------------------------
// Under Wine
// ---------------------------------------------------------------------------------------

/// What one run of the probe printed: the lines both programs must agree on, and the
/// details (`# kind name key=value ...`) by `"kind name"`.
struct ProbeRun {
    lines: Vec<String>,
    details: BTreeMap<String, BTreeMap<String, String>>,
}

impl ProbeRun {
    fn detail(&self, what: &str, key: &str) -> &str {
        self.details
            .get(what)
            .and_then(|d| d.get(key))
            .unwrap_or_else(|| panic!("the probe printed no {key} for {what}"))
    }

    /// A detail the probe prints in hexadecimal: an RVA.
    fn rva(&self, what: &str, key: &str) -> u64 {
        u64::from_str_radix(self.detail(what, key), 16).unwrap()
    }

    /// A detail the probe prints in decimal: a count.
    fn count(&self, what: &str, key: &str) -> u64 {
        self.detail(what, key).parse().unwrap()
    }
}

fn run_probe(exe: &Path, group: &str) -> ProbeRun {
    let outcome = common::run_wine_capture(exe, &[group]);
    let stdout = String::from_utf8_lossy(&outcome.stdout).into_owned();
    assert!(
        outcome.code == Some(0) && stdout.trim_end().ends_with("done"),
        "{} ({group}) did not run to its end: {}",
        exe.file_name().unwrap_or_default().to_string_lossy(),
        outcome.describe()
    );
    let mut run = ProbeRun {
        lines: Vec::new(),
        details: BTreeMap::new(),
    };
    for line in stdout.lines() {
        match line.strip_prefix("# ") {
            Some(detail) => {
                let mut words = detail.split_whitespace();
                let what = format!("{} {}", words.next().unwrap(), words.next().unwrap());
                let pairs = words
                    .filter_map(|w| w.split_once('='))
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect();
                run.details.insert(what, pairs);
            }
            None => run.lines.push(line.trim_end().to_string()),
        }
    }
    run
}

/// Run a group of faults in the original and in the rewritten probe. Every fault must be
/// unwound to the caller, in both, with the same report; returns the rewritten run and the
/// RVA at which the added section starts.
fn faults_unwind_to_the_caller(group: &str) -> Option<(ProbeRun, u32)> {
    let probe = probe()?;
    if !common::require_wine_pe(false) {
        return None;
    }
    let original = run_probe(&probe.original, group);
    let rewritten = run_probe(&probe.rewritten, group);
    assert!(original.lines.len() > 1);
    for line in original.lines.iter().filter(|l| l.starts_with("fault")) {
        assert!(
            line.ends_with("caught=1 reached=1 rsp=1 regs=1 resumed_rax=7e57 clobbered=0"),
            "the original program does not unwind its own fault: {line}"
        );
    }
    assert_eq!(
        original.lines, rewritten.lines,
        "the rewritten program unwinds its faults differently"
    );
    let added = Pe::load(&probe.rewritten).section(".trcov").unwrap().rva;
    Some((rewritten, added))
}

#[test]
fn a_fault_at_a_displaced_instruction_unwinds_to_the_caller() {
    let Some((run, added)) = faults_unwind_to_the_caller("behind") else {
        return;
    };
    // The functions written in assembly fault at an instruction that is known to be moved:
    // behind the prologue, with and without a frame pointer, with registers saved by moves.
    // The address has an entry now, and one step of the unwinder gets to the caller.
    for name in ["body", "fp", "save"] {
        let what = format!("fault {name}");
        assert!(
            run.rva(&what, "fault_rva") >= u64::from(added),
            "{what} was not moved"
        );
        assert_eq!(run.detail(&what, "entry"), "1", "{what}");
        assert_eq!(run.detail(&what, "frames"), "1", "{what}");
    }
    // Compiled code: the fault is unwound whether the compiler put it in a window or not.
    for (name, frames) in [("c_leaf", "1"), ("c_o2", "2"), ("c_o0", "2")] {
        let what = format!("fault {name}");
        assert_eq!(run.detail(&what, "entry"), "1", "{what}");
        assert_eq!(run.detail(&what, "frames"), frames, "{what}");
    }
    // Leaf code has no entry, in the original and in the trampoline: the return address is
    // at the stack pointer.
    assert!(run.rva("fault leaf", "fault_rva") >= u64::from(added));
    assert_eq!(run.detail("fault leaf", "entry"), "0");
    // The jump a displaced call was turned into has no entry either: the return address
    // it pushed is at the stack pointer, and leads into the function, whose own entry
    // then leads to the caller.
    assert!(run.rva("fault calltail", "fault_rva") >= u64::from(added));
    assert_eq!(run.detail("fault calltail", "entry"), "0");
    assert_eq!(run.detail("fault calltail", "frames"), "2");
}

#[test]
fn single_stepping_finds_the_unwinder_wrong_only_in_the_documented_gaps() {
    let Some(probe) = probe() else {
        return;
    };
    if !common::require_wine_pe(false) {
        return;
    }
    // Every instruction of every probe function, in the trampolines and outside them: the
    // unwinder is asked at each one. Where it finds an entry, the entry must be right.
    let original = run_probe(&probe.original, "step");
    let rewritten = run_probe(&probe.rewritten, "step");
    for line in original.lines.iter().filter(|l| l.starts_with("step")) {
        assert!(
            line.ends_with("clobbered=0 wrong_with_entry=0"),
            "the original program is not unwound correctly at every instruction: {line}"
        );
    }
    assert_eq!(original.lines, rewritten.lines);
    for (what, detail) in &original.details {
        assert_eq!(
            detail["no_entry_bad"], "0",
            "{what}: the original has no unwinding gaps"
        );
    }
    // The rewritten program really ran through trampolines: a block costs at least thirteen
    // more instructions (the jump there, eleven of the trampoline's own, the jump back).
    for what in rewritten.details.keys() {
        assert!(
            rewritten.count(what, "steps") >= original.count(what, "steps") + 13,
            "{what}: no trampoline was stepped through"
        );
    }

    // Where it finds no entry and is wrong, the instruction is one of those the rewrite
    // says it does not describe.
    let (before, after) = (Pe::load(&probe.original), Pe::load(&probe.rewritten));
    let tramps = find_trampolines(&before, &after);
    let mut gaps: BTreeMap<Gap, usize> = BTreeMap::new();
    for (what, detail) in &rewritten.details {
        for rva in detail["bad"].split(',').filter(|rva| !rva.is_empty()) {
            let rva = u32::from_str_radix(rva, 16).unwrap();
            let gap = tramp_at(&tramps, rva)
                .and_then(|tramp| documented_gap(&before, &after, tramp, rva - tramp.start))
                .unwrap_or_else(|| {
                    panic!("{what}: the unwinder is wrong at {rva:#x}, which is no documented gap")
                });
            *gaps.entry(gap).or_default() += 1;
        }
    }
    // A wrong walk goes on from whatever stands on the stack, and what the unwinder of the
    // system makes of that is its own affair: it may fault (the probe says when), and
    // that is then a wrong walk like the others, at one of the same instructions.
    let faulted: u64 = rewritten
        .details
        .keys()
        .map(|what| rewritten.count(what, "faulted"))
        .sum();
    eprintln!(
        "instructions stepped through at which the unwinder is wrong: {gaps:?}; in {faulted} of \
         the walks from them the unwinder of the system faulted"
    );
    assert!(gaps[&Gap::RestoreCode] >= 3 * rewritten.details.len());
}

/// A walk that has gone wrong hands the unwinder of the system registers that hold no
/// addresses, and it can fault on them: Wine 10 did, in a single-step run of the rewritten
/// probe, where Wine 11 does not. Such a walk is a wrong one and not the end of the run.
/// Here every walk is made to fault the same way, in the original and in the rewritten
/// program, and both run to their end with every walk counted.
#[test]
fn a_walk_in_which_the_unwinder_faults_is_counted_and_the_run_goes_on() {
    let Some(probe) = probe() else {
        return;
    };
    if !common::require_wine_pe(false) {
        return;
    }
    for exe in [&probe.original, &probe.rewritten] {
        let run = run_probe(exe, "trip");
        let steps = run.count("step body", "steps");
        assert!(steps > 0, "nothing was stepped through");
        assert_eq!(run.count("step body", "faulted"), steps);
        assert_eq!(run.count("step body", "ok"), 0);
        // Whether the address a walk started at has an entry is known all the same.
        assert!(run.count("step body", "no_entry") < steps);
    }
}

// ---------------------------------------------------------------------------------------
// C++ exceptions
// ---------------------------------------------------------------------------------------

/// A C++ program for 64-bit Windows built from `tests/fixtures/pe_unwind_cxx.cpp`, and the
/// directory of the runtime DLLs it needs at run time (none when linked statically).
struct CxxProgram {
    exe: PathBuf,
    runtime: Option<PathBuf>,
}

/// Build the C++ fixture with `x86_64-w64-mingw32-g++` if there is one, else with
/// `clang++ --target=x86_64-w64-mingw32` and MinGW's linker against the GCC runtime DLLs
/// (the same personality routine and the same tables either way). `None` if neither works.
fn build_cxx(dir: &Path, optimisation: &str) -> Option<CxxProgram> {
    let source = common::fixture("pe_unwind_cxx.cpp");
    let exe = dir.join(format!("cxx{optimisation}.exe"));
    if common::tool_available("x86_64-w64-mingw32-g++") {
        let out = Command::new("x86_64-w64-mingw32-g++")
            .args([optimisation, "-static", "-o"])
            .arg(&exe)
            .arg(&source)
            .output()
            .ok()?;
        return out
            .status
            .success()
            .then_some(CxxProgram { exe, runtime: None });
    }
    if !common::tool_available("clang++") {
        return None;
    }
    let libstdcxx = Command::new("x86_64-w64-mingw32-gcc")
        .arg("-print-file-name=libstdc++-6.dll")
        .output()
        .ok()
        .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()))
        .filter(|p| p.is_file())?;
    let object = dir.join(format!("cxx{optimisation}.o"));
    let compiled = Command::new("clang++")
        .args(["--target=x86_64-w64-mingw32", optimisation, "-c", "-o"])
        .arg(&object)
        .arg(&source)
        .output()
        .ok()?;
    if !compiled.status.success() {
        eprintln!("clang++: {}", String::from_utf8_lossy(&compiled.stderr));
        return None;
    }
    let linked = Command::new("x86_64-w64-mingw32-gcc")
        .arg("-o")
        .arg(&exe)
        .arg(&object)
        .arg(&libstdcxx)
        .output()
        .ok()?;
    if !linked.status.success() {
        eprintln!("link: {}", String::from_utf8_lossy(&linked.stderr));
        return None;
    }
    Some(CxxProgram {
        exe,
        runtime: Some(libstdcxx.parent()?.to_path_buf()),
    })
}

/// Throw C++ exceptions through the frames of a program built at `optimisation` and catch
/// them, in the original and in the rewritten program: the two must print the same.
fn cxx_exceptions_cross_instrumented_frames(optimisation: &str) {
    if !common::require_wine_pe(false) {
        return;
    }
    let dir = common::test_dir();
    let Some(program) = build_cxx(dir.path(), optimisation) else {
        eprintln!("SKIP: no C++ compiler that targets x86_64-w64-mingw32");
        return;
    };
    // The rewritten program goes into a directory of its own, and, where the program is
    // not linked statically, a rewritten copy of the GCC runtime with it: Windows looks
    // for a DLL next to the program first. The unwinder that carries the exceptions
    // (`_Unwind_RaiseException`, the wrapper of the personality routine) is instrumented
    // code then, like the frames it walks.
    let instrumented = dir.path().join("instrumented");
    std::fs::create_dir(&instrumented).unwrap();
    let rewritten = instrumented.join("program.exe");
    let result = common::rewrite_pe(&program.exe, &rewritten);
    assert!(result.blocks_instrumented > 100);
    assert!(Pe::load(&rewritten).table.len() > Pe::load(&program.exe).table.len());
    let runtime = program.runtime.as_ref().and(gcc_runtime());
    if let Some(runtime) = &runtime {
        let copy = instrumented.join(runtime.file_name().unwrap());
        assert!(common::rewrite_pe(runtime, &copy).blocks_instrumented > 1000);
        assert!(Pe::load(&copy).table.len() > Pe::load(runtime).table.len());
    }

    let libraries = program.runtime.as_deref().map(common::wine_path);
    let run = |exe: &Path, debug: &str| {
        let mut envs = vec![("WINEDEBUG", debug)];
        envs.extend(libraries.iter().map(|p| ("WINEPATH", p.as_str())));
        common::run_wine_with_limit(exe, &[], &envs, common::WINE_LIMIT)
    };
    let before = run(&program.exe, "-all");
    let after = run(&rewritten, "+loaddll");
    let text = String::from_utf8_lossy(&before.stdout).into_owned();
    assert!(
        text.contains("3: caught int 21")
            && text.contains("4: caught note 4")
            && text.contains("deep: caught deep 9")
            && text.contains("destroyed 28 total 548"),
        "{optimisation}: the original does not run as expected: {}",
        before.describe()
    );
    assert_eq!(
        (before.code, &before.stdout),
        (after.code, &after.stdout),
        "{optimisation}: the rewritten program behaves differently: {}",
        after.describe()
    );
    if runtime.is_some() {
        let log = String::from_utf8_lossy(&after.stderr);
        let loaded = log.lines().any(|line| {
            line.contains("Loaded")
                && line.contains("instrumented")
                && line.contains("libgcc_s_seh-1.dll")
        });
        assert!(
            loaded,
            "the rewritten GCC runtime was not the one loaded:\n{log}"
        );
    }
}

#[test]
fn cxx_exceptions_cross_instrumented_frames_of_unoptimised_code() {
    cxx_exceptions_cross_instrumented_frames("-O0");
}

#[test]
fn cxx_exceptions_cross_instrumented_frames_of_optimised_code() {
    cxx_exceptions_cross_instrumented_frames("-O2");
}

// ---------------------------------------------------------------------------------------
// No table, or a damaged one
// ---------------------------------------------------------------------------------------

/// File offset of the exception directory entry.
fn directory_field(data: &[u8]) -> usize {
    common::pe_layout(data).opt + 112 + 3 * 8
}

#[test]
fn an_image_without_an_exception_directory_gets_none() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let dir = common::test_dir();
    let source = std::fs::read_to_string(common::fixture("pe_switch.c")).unwrap();
    let exe = common::compile_pe_with(dir.path(), "plain", &source, 64, &["-O2"]).unwrap();
    // The same program without a function table: the directory entry is empty.
    let mut data = std::fs::read(&exe).unwrap();
    let field = directory_field(&data);
    data[field..field + 8].fill(0);
    let bare = dir.path().join("bare.exe");
    std::fs::write(&bare, &data).unwrap();

    let rewritten = dir.path().join("bare_rewritten.exe");
    let result = common::rewrite_pe(&bare, &rewritten);
    assert!(result.blocks_instrumented > 100);
    let after = Pe::load(&rewritten);
    assert_eq!(after.directory, (0, 0), "no directory must be invented");
    assert!(after.table.is_empty());

    // With the table, the same program gets a bigger section: that is the table.
    let with_table = dir.path().join("plain_rewritten.exe");
    common::rewrite_pe(&exe, &with_table);
    let size = |pe: &Pe| pe.section(".trcov").unwrap().size;
    assert!(size(&Pe::load(&with_table)) > size(&after));

    if !common::require_wine_pe(false) {
        return;
    }
    let before = common::run_wine_capture(&bare, &["3"]);
    let after = common::run_wine_capture(&rewritten, &["3"]);
    assert!(
        before.code.is_some() && !before.stdout.is_empty(),
        "{}",
        before.describe()
    );
    assert_eq!(
        (before.code, &before.stdout),
        (after.code, &after.stdout),
        "{}",
        after.describe()
    );
}

#[test]
fn a_damaged_function_table_is_ignored_or_refused_never_a_panic() {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return;
    }
    let dir = common::test_dir();
    let source = std::fs::read_to_string(common::fixture("pe_switch.c")).unwrap();
    let exe = common::compile_pe_with(dir.path(), "plain", &source, 64, &["-O2"]).unwrap();
    let good = std::fs::read(&exe).unwrap();
    let pe = Pe::parse(good.clone());
    let field = directory_field(&good);
    let pdata = pe.section(".pdata").unwrap().clone();
    let xdata = pe.section(".xdata").unwrap().clone();
    let entries = pe.table.len();
    assert!(entries > 8);
    let table_at = pdata.raw;
    let record = move |i: usize| table_at + i * 12;

    type Edit = Box<dyn Fn(&mut Vec<u8>)>;
    let put = |at: usize, value: u32| -> Edit {
        Box::new(move |d: &mut Vec<u8>| common::put_u32(d, at, value))
    };
    let mut damage: Vec<(String, Edit)> = vec![
        ("two entries swapped".into(), {
            let (a, b) = (record(2), record(5));
            Box::new(move |d: &mut Vec<u8>| {
                for i in 0..12 {
                    d.swap(a + i, b + i);
                }
            })
        }),
        (
            "an entry that overlaps the next".into(),
            put(record(3) + 4, pe.table[4].begin + 2),
        ),
        (
            "an entry that ends before it begins".into(),
            put(record(3) + 4, pe.table[3].begin),
        ),
        (
            "an entry far outside the image".into(),
            put(record(entries - 1) + 4, 0x7FFF_FFF0),
        ),
        (
            "an entry at the top of the address space".into(),
            put(record(entries - 1), 0xFFFF_FFF0),
        ),
        (
            "a directory that is not whole records".into(),
            put(field + 4, pe.directory.1 - 5),
        ),
        (
            "a directory longer than its section".into(),
            put(field + 4, 0x0100_0008),
        ),
        (
            "a directory of four gigabytes".into(),
            put(field + 4, 0xFFFF_FFFC),
        ),
        ("a directory in no section".into(), put(field, 0x7FFF_0000)),
        ("a directory in the headers".into(), put(field, 0x10)),
        ("a table cut off by the end of the file".into(), {
            let end = pdata.raw + 30;
            Box::new(move |d: &mut Vec<u8>| d.truncate(end))
        }),
    ];
    // Unwind information that is somewhere else, or nowhere, or nonsense: every entry in
    // turn points at it.
    for (what, value) in [
        ("outside the file", 0x7FFF_FF00u32),
        ("at the top of the address space", 0xFFFF_FFFC),
        ("in the code", pe.section(".text").unwrap().rva + 0x40),
        (
            "at the last byte of its section",
            xdata.rva + xdata.size - 1,
        ),
        ("odd", pe.table[0].unwind + 1),
        ("at address zero", 0),
    ] {
        damage.push((
            format!("unwind information {what}"),
            Box::new(move |d: &mut Vec<u8>| {
                for i in 0..entries {
                    common::put_u32(d, record(i) + 8, value);
                }
            }),
        ));
    }
    // The unwind information itself overwritten: all ones (version 7, 255 codes, chained
    // and with a handler), and every record chained to the first entry.
    damage.push((
        "unwind information of all ones".into(),
        Box::new(move |d: &mut Vec<u8>| d[xdata.raw..xdata.raw + xdata.raw_size].fill(0xFF)),
    ));
    let first = pe.table[0];
    damage.push((
        "unwind information chained in a circle".into(),
        Box::new(move |d: &mut Vec<u8>| {
            let at = xdata.raw + (first.unwind - xdata.rva) as usize;
            d[at..at + 4].copy_from_slice(&[0x21, 0, 0, 0]);
            common::put_u32(d, at + 4, first.begin);
            common::put_u32(d, at + 8, first.end);
            common::put_u32(d, at + 12, first.unwind);
            for i in 0..entries {
                common::put_u32(d, record(i) + 8, first.unwind);
            }
        }),
    ));

    let input = dir.path().join("damaged.exe");
    let output = dir.path().join("out.exe");
    for (what, edit) in &damage {
        let mut data = good.clone();
        edit(&mut data);
        std::fs::write(&input, &data).unwrap();
        let _ = std::fs::remove_file(&output);
        let config = common::coverage_config(&input, &output);
        let result = std::panic::catch_unwind(|| truant::rewrite(&config));
        let result = result.unwrap_or_else(|_| panic!("the rewrite panicked on {what}"));
        let Ok(result) = result else {
            assert!(
                !output.exists(),
                "{what}: a refused rewrite left an output file"
            );
            continue;
        };
        // Accepted: the blocks are instrumented as ever, and the function table is either
        // the damaged one, untouched, or a well-formed new one.
        assert!(result.blocks_instrumented > 100, "{what}");
        let out = std::fs::read(&output).unwrap();
        let out_field = directory_field(&out);
        let (rva, size) = (u32_at(&out, out_field), u32_at(&out, out_field + 4));
        if (rva, size) == (u32_at(&data, field), u32_at(&data, field + 4)) {
            continue;
        }
        let after = Pe::parse(out);
        let added = after.section(".trcov").unwrap();
        assert!(
            rva >= added.rva && rva + size <= added.rva + added.size,
            "{what}"
        );
        for pair in after.table.windows(2) {
            assert!(
                pair[0].end <= pair[1].begin,
                "{what}: the new table is not sorted"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------
// The first block of a function
// ---------------------------------------------------------------------------------------

#[test]
fn a_fault_in_the_first_block_of_a_function_unwinds_to_the_caller() {
    let Some((run, added)) = faults_unwind_to_the_caller("first") else {
        return;
    };
    // The load faults with the prologue half done, not begun, and complete: each time in
    // the trampoline of the function's first block, which now has an entry.
    for name in ["first", "first0", "firstb"] {
        let what = format!("fault {name}");
        assert!(
            run.rva(&what, "fault_rva") >= u64::from(added),
            "{what} was not moved"
        );
        assert_eq!(run.detail(&what, "entry"), "1", "{what}");
        assert_eq!(run.detail(&what, "frames"), "1", "{what}");
    }
}

/// The address of `symbol` in a MinGW program, as an RVA, from its symbol table.
fn symbol_rva(exe: &Path, symbol: &str) -> u32 {
    let out = Command::new("x86_64-w64-mingw32-nm")
        .arg(exe)
        .output()
        .expect("x86_64-w64-mingw32-nm");
    let text = String::from_utf8_lossy(&out.stdout);
    let va = text
        .lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            let (address, _, name) = (parts.next()?, parts.next()?, parts.next()?);
            (name == symbol).then(|| u64::from_str_radix(address, 16).ok())?
        })
        .unwrap_or_else(|| panic!("no symbol {symbol}"));
    let data = std::fs::read(exe).unwrap();
    let layout = common::pe_layout(&data);
    let image_base = u64::from_le_bytes(data[layout.opt + 24..layout.opt + 32].try_into().unwrap());
    (va - image_base) as u32
}

/// The probe, its trampolines, and the function table entry and the trampolines of one of
/// its functions.
struct Probed {
    original: Pe,
    rewritten: Pe,
    tramps: Vec<Tramp>,
}

impl Probed {
    fn load(probe: &Rewritten) -> Probed {
        let original = Pe::load(&probe.original);
        let rewritten = Pe::load(&probe.rewritten);
        let tramps = find_trampolines(&original, &rewritten);
        Probed {
            original,
            rewritten,
            tramps,
        }
    }

    /// The entry of the function `symbol`, and the trampoline of its first block.
    fn first_block(&self, exe: &Path, symbol: &str) -> (Entry, &Tramp) {
        let begin = symbol_rva(exe, symbol);
        let function = self.original.lookup(begin).unwrap();
        assert_eq!(function.begin, begin, "{symbol} has an entry of its own");
        let tramp = self.tramps.iter().find(|t| t.site == begin);
        (
            function,
            tramp.unwrap_or_else(|| panic!("the first block of {symbol} was not moved")),
        )
    }

    /// The entry that covers offset `at` of `tramp`, relative to the trampoline, with its
    /// unwind information.
    fn entry_at(&self, tramp: &Tramp, at: u32) -> Option<((u32, u32), Info)> {
        let entry = self.rewritten.lookup(tramp.start + at)?;
        let info = Info::clone(&self.rewritten.info(entry.unwind).unwrap());
        Some(((entry.begin - tramp.start, entry.end - tramp.start), info))
    }
}

#[test]
fn the_first_block_of_a_function_has_the_unwind_codes_of_its_prologue() {
    let Some(probe) = probe() else {
        return;
    };
    if !common::require_tools(&["x86_64-w64-mingw32-nm"]) {
        return;
    }
    let probed = Probed::load(probe);
    const RBX: u8 = 3;
    const RBP: u8 = 5;
    // What the displaced part of the prologue is described with: the bytes it takes in the
    // window, and the unwind codes of the function that lie in them (the last one first,
    // as the function lists them). Then: whether the jump back has an entry.
    //
    // f_first:  push rbx | xor ebx, ebx | mov rax, [rcx] || sub rsp, 0x20
    // f_first0: mov rax, [rcx] | push rbx | sub rsp, 0x20 ||
    // f_fp:     push rbp | push rbx | sub rsp, 0x28 || lea rbp, [rsp+0x20]
    let cases = [
        ("f_first", 6u32, vec![(1u8, Code::Push(RBX))], false),
        (
            "f_first0",
            8,
            vec![(8, Code::Alloc(0x20)), (4, Code::Push(RBX))],
            true,
        ),
        (
            "f_fp",
            6,
            vec![
                (6, Code::Alloc(0x28)),
                (2, Code::Push(RBX)),
                (1, Code::Push(RBP)),
            ],
            false,
        ),
    ];
    for (symbol, window, codes, back) in cases {
        let (function, tramp) = probed.first_block(&probe.original, symbol);
        assert_eq!(tramp.window, window, "{symbol}");
        let (range, info) = probed
            .entry_at(tramp, DISPLACED_AT)
            .unwrap_or_else(|| panic!("{symbol}: the displaced prologue has no entry"));
        assert_eq!(range, (DISPLACED_AT, DISPLACED_AT + window), "{symbol}");
        // A description of its own, not a reference to the function's: that one says what
        // the whole prologue does. No frame register: none of these windows sets it.
        let expected = Info {
            flags: 0,
            prolog: window as u8,
            frame_register: 0,
            frame_offset: 0,
            codes,
            chained: None,
            handler: None,
        };
        assert_eq!(info, expected, "{symbol}");
        // The jump back has an entry where it runs with the whole frame, and that entry
        // is the function's. Into the rest of a prologue it has none.
        let jump_back = probed.entry_at(tramp, tramp.jump_back_at);
        assert_eq!(jump_back.is_some(), back, "{symbol}: the jump back");
        if let Some((_, info)) = jump_back {
            assert_eq!(info.chained, Some(function), "{symbol}");
        }
    }

    // f_firstb: sub rsp, 0x28 || mov rax, [rcx]. The window holds the whole prologue and
    // an instruction of the body, which is unwound like the body: by the function's entry.
    let (function, tramp) = probed.first_block(&probe.original, "f_firstb");
    assert_eq!(tramp.copies, [DISPLACED_AT, DISPLACED_AT + 4]);
    let (range, info) = probed.entry_at(tramp, DISPLACED_AT).unwrap();
    assert_eq!(range, (DISPLACED_AT, DISPLACED_AT + 4));
    assert_eq!(
        (info.prolog, &info.codes[..]),
        (4, &[(4, Code::Alloc(0x28))][..])
    );
    assert_eq!(info.chained, None);
    let (range, info) = probed.entry_at(tramp, DISPLACED_AT + 4).unwrap();
    assert_eq!(range, (DISPLACED_AT + 4, tramp.jump_back_at + 5));
    assert_eq!(info.chained, Some(function));

    // And in the program as a whole: the displaced instructions of nearly every first
    // block have an entry (which the model of the unwinder holds to be right).
    let coverage = coverage(&probed.original, &probed.rewritten, &probed.tramps);
    let (all, with_entry) = coverage.described(Start::Function, "displaced instruction");
    assert!(
        all > 100 && with_entry * 100 >= all * 95,
        "{with_entry} of {all} displaced instructions of first blocks have an entry"
    );
}

// ---------------------------------------------------------------------------------------
// The trampoline's own code
// ---------------------------------------------------------------------------------------

#[test]
fn the_save_code_of_a_trampoline_is_described() {
    let Some(probe) = probe() else {
        return;
    };
    if !common::require_tools(&["x86_64-w64-mingw32-nm"]) {
        return;
    }
    let probed = Probed::load(probe);
    const RBX: u8 = 3;
    const RSI: u8 = 6;
    // What the trampoline takes off the stack pointer itself: 128 bytes, then three pushes.
    // Each instruction counts from the one that ends at the offset.
    let own = |from: u8| {
        vec![
            (11 - from, Code::Alloc(8)),
            (10 - from, Code::Alloc(8)),
            (9 - from, Code::Alloc(8)),
            (8 - from, Code::Alloc(128)),
        ]
    };
    // The block of `symbol` behind its prologue that the probe jumps to.
    let body_block = |symbol: &str| {
        let (function, _) = probed.first_block(&probe.original, symbol);
        let mut blocks = probed.tramps.iter().filter(|t| {
            t.site > function.begin
                && t.site < function.end
                && block_start(&probed.original, t) == Start::Body
        });
        let block = blocks
            .next()
            .unwrap_or_else(|| panic!("{symbol} has no second block"));
        (function, block)
    };

    // f_body: push rbx | push rsi | sub rsp, 0x28. In a block behind the prologue the save
    // code runs on top of all of that: the function's unwind codes, all of them in force,
    // behind the trampoline's own. The instruction in front of the save code runs with the
    // function's frame as it is, and has the function's entry.
    let (function, tramp) = body_block("f_body");
    let (range, info) = probed.entry_at(tramp, 0).unwrap();
    assert_eq!(range, (0, SAVE_CODE.0));
    assert_eq!(info.chained, Some(function));
    let (range, info) = probed
        .entry_at(tramp, SAVE_CODE.0)
        .expect("the save code has no entry");
    assert_eq!(range, SAVE_CODE);
    let mut codes = own(SAVE_CODE.0 as u8);
    codes.extend([
        (0, Code::Alloc(0x28)),
        (0, Code::Push(RSI)),
        (0, Code::Push(RBX)),
    ]);
    let expected = Info {
        flags: 0,
        prolog: 3,
        frame_register: 0,
        frame_offset: 0,
        codes,
        chained: None,
        handler: None,
    };
    assert_eq!(info, expected);

    // f_fp: the same with a frame register, which the description names too: the saved
    // registers and the frame are found from it, wherever the stack pointer is.
    let (function, tramp) = body_block("f_fp");
    let (range, info) = probed.entry_at(tramp, SAVE_CODE.0).unwrap();
    assert_eq!(range, SAVE_CODE);
    let of_function = probed.original.info(function.unwind).unwrap();
    assert_eq!(
        (info.frame_register, info.frame_offset),
        (of_function.frame_register, of_function.frame_offset)
    );
    assert_eq!(info.codes.len(), 4 + of_function.codes.len());
    assert!(info.codes[4..].iter().all(|c| c.0 == 0) && info.chained.is_none());

    // The first block of a function, and leaf code: nothing is on the stack but the return
    // address, and the description starts with the trampoline.
    let (_, tramp) = probed.first_block(&probe.original, "f_first");
    let leaf = symbol_rva(&probe.original, "f_leaf");
    assert!(
        probed.original.lookup(leaf).is_none(),
        "f_leaf has no entry"
    );
    let of_leaf = probed.tramps.iter().find(|t| t.site == leaf).unwrap();
    for tramp in [tramp, of_leaf] {
        let (range, info) = probed.entry_at(tramp, 0).unwrap();
        assert_eq!(range, (0, SAVE_CODE.1));
        let expected = Info {
            flags: 0,
            prolog: 11,
            frame_register: 0,
            frame_offset: 0,
            codes: own(0),
            chained: None,
            handler: None,
        };
        assert_eq!(info, expected);
    }
    // The displaced instructions of leaf code have no entry, as in the original.
    assert!(probed.entry_at(of_leaf, DISPLACED_AT).is_none());

    // f_save: sub rsp, 0x48 | mov [rsp+0x20], rbx | movaps [rsp+0x30], xmm6, and no frame
    // register. The unwinder looks for the two saved registers at their offsets from the
    // stack pointer it starts with, which the save code has moved: each depth the save
    // code runs at has a description of its own, with the offsets that much larger.
    let (_, tramp) = body_block("f_save");
    const XMM6: u8 = 6;
    let pieces = [
        (8, 9, 128),
        (9, 10, 136),
        (10, 11, 144),
        (11, SAVE_CODE.1, 152),
    ];
    for (from, to, depth) in pieces {
        let (range, info) = probed
            .entry_at(tramp, from)
            .expect("the save code has no entry");
        assert_eq!(range, (from, to));
        let expected = Info {
            flags: 0,
            prolog: 0,
            frame_register: 0,
            frame_offset: 0,
            codes: vec![
                (0, Code::Alloc(depth)),
                (0, Code::SaveXmm(XMM6, 0x30 + depth)),
                (0, Code::SaveInt(RBX, 0x20 + depth)),
                (0, Code::Alloc(0x48)),
            ],
            chained: None,
            handler: None,
        };
        assert_eq!(info, expected, "the save code at a depth of {depth}");
    }

    // In the program as a whole: the save code of nearly every trampoline is described,
    // and every instruction at which the unwinder is still wrong is a documented gap.
    let coverage = coverage(&probed.original, &probed.rewritten, &probed.tramps);
    print_coverage("probe", &coverage);
    for start in [Start::Body, Start::Function, Start::Leaf] {
        let (all, with_entry) = coverage.described(start, "save code");
        assert!(
            all > 100 && with_entry * 100 >= all * 98,
            "{with_entry} of {all} save instructions have an entry in blocks that start \
             {start:?}"
        );
    }
    assert!(
        coverage.undocumented.is_empty(),
        "the unwinder is wrong where no documented gap is: {:#?}",
        coverage.undocumented
    );
}
