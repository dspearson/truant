//! Support for the AArch64 tests.
//!
//! Nothing AArch64 can run on the machines these tests are written on, so they check what
//! truant generates by looking at it: a tiny AArch64 ELF is assembled from instruction
//! words, rewritten with the real pipeline, and the result is decoded with capstone.

#![allow(dead_code)]

use std::path::Path;

use capstone::prelude::*;
use truant::{RewriteConfig, RewriteResult, rewrite};

/// A small AArch64 interpreter and fake kernel, for tests that have to run generated code.
pub mod emu;
/// A persistent-mode target program and a stand-in for afl-fuzz.
pub mod target;

/// Where the synthetic executable's first `PT_LOAD` segment starts.
pub const BASE_VA: u64 = 0x40_0000;
/// File offset (and offset from `BASE_VA`) of `.text` in the synthetic executable.
pub const TEXT_OFF: usize = 0x1000;
/// Virtual address of `.text` in the synthetic executable.
pub const TEXT_VA: u64 = BASE_VA + TEXT_OFF as u64;

/// A NOP, the AArch64 filler instruction.
pub const NOP: u32 = 0xD503_201F;
/// RET (via x30).
pub const RET: u32 = 0xD65F_03C0;

/// What a symbol in the synthetic file stands for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SymKind {
    /// A global function (`STT_FUNC`).
    Func,
    /// A local mapping symbol (`$x` starts code, `$d` starts data), `STT_NOTYPE`.
    Mapping,
    /// A function the file only refers to: a global `STT_FUNC` in no section, with value 0,
    /// as an import appears in a symbol table.
    Import,
}

/// One entry of the synthetic `.symtab`.
pub struct Sym {
    pub name: String,
    pub addr: u64,
    pub size: u64,
    pub kind: SymKind,
}

impl Sym {
    pub fn func(name: &str, addr: u64, size: u64) -> Self {
        Sym {
            name: name.to_string(),
            addr,
            size,
            kind: SymKind::Func,
        }
    }

    pub fn import(name: &str) -> Self {
        Sym {
            name: name.to_string(),
            addr: 0,
            size: 0,
            kind: SymKind::Import,
        }
    }

    pub fn mapping(name: &str, addr: u64) -> Self {
        Sym {
            name: name.to_string(),
            addr,
            size: 0,
            kind: SymKind::Mapping,
        }
    }
}

/// Little-endian bytes of instruction words.
pub fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn put16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// Build a statically linked AArch64 `ET_EXEC` file around `text` (raw bytes, loaded at
/// [`TEXT_VA`]). `entry` is the entry point; `symbols` go into `.symtab`.
///
/// The file has the sections `.text`, `.symtab`, `.strtab`, `.shstrtab`, one `PT_LOAD`
/// (read + execute) and a `PT_NOTE`, which the rewrite turns into the segment it adds.
pub fn build_elf(text: &[u8], entry: u64, symbols: &[Sym]) -> Vec<u8> {
    build_elf_with_data(text, entry, symbols, &[])
}

/// Where [`build_elf_with_data`] loads its data segment (read + write, 4 KiB long).
pub const DATA_VA: u64 = 0x60_0000;

/// [`build_elf`] plus, when `data` is not empty, a second `PT_LOAD` (read + write) at
/// [`DATA_VA`] holding `data` and zeroes up to 4 KiB.
pub fn build_elf_with_data(text: &[u8], entry: u64, symbols: &[Sym], data: &[u8]) -> Vec<u8> {
    build_elf_with_named_data(text, entry, symbols, None, data)
}

/// [`build_elf_with_data`] with a section header for the data: a section `name` (read +
/// write) at [`DATA_VA`] that holds exactly `data`. A name that begins with `.note` makes
/// it a note section.
pub fn build_elf_with_section(
    text: &[u8],
    entry: u64,
    symbols: &[Sym],
    name: &str,
    data: &[u8],
) -> Vec<u8> {
    assert!(!data.is_empty(), "a section needs contents");
    build_elf_with_named_data(text, entry, symbols, Some(name), data)
}

fn build_elf_with_named_data(
    text: &[u8],
    entry: u64,
    symbols: &[Sym],
    data_section: Option<&str>,
    data: &[u8],
) -> Vec<u8> {
    assert!(data.len() <= 0x1000, "the data segment is one page");
    // String tables.
    let mut strtab = vec![0u8];
    let mut name_offsets = Vec::new();
    for s in symbols {
        name_offsets.push(strtab.len() as u32);
        strtab.extend_from_slice(s.name.as_bytes());
        strtab.push(0);
    }
    let mut shstr_names = vec!["", ".text", ".symtab", ".strtab", ".shstrtab"];
    shstr_names.extend(data_section);
    let shnum = shstr_names.len();
    let mut shstrtab = vec![0u8];
    let mut shname = vec![0u32];
    for n in &shstr_names[1..] {
        shname.push(shstrtab.len() as u32);
        shstrtab.extend_from_slice(n.as_bytes());
        shstrtab.push(0);
    }

    // Symbol table: the null symbol, the locals (mapping symbols), then the globals.
    let mut ordered: Vec<usize> = (0..symbols.len())
        .filter(|&i| symbols[i].kind == SymKind::Mapping)
        .collect();
    let first_global = ordered.len() + 1;
    ordered.extend((0..symbols.len()).filter(|&i| symbols[i].kind != SymKind::Mapping));
    let mut symtab = vec![0u8; 24];
    for &i in &ordered {
        let s = &symbols[i];
        put32(&mut symtab, name_offsets[i]);
        // st_info: (bind << 4) | type. Local NOTYPE = 0x00; global FUNC = 0x12.
        symtab.push(if s.kind == SymKind::Mapping {
            0x00
        } else {
            0x12
        });
        symtab.push(0); // st_other
        // st_shndx: .text, or SHN_UNDEF for an import.
        put16(&mut symtab, if s.kind == SymKind::Import { 0 } else { 1 });
        put64(&mut symtab, s.addr);
        put64(&mut symtab, s.size);
    }

    // Layout.
    let text_end = TEXT_OFF + text.len();
    let symtab_off = text_end.next_multiple_of(8);
    let strtab_off = symtab_off + symtab.len();
    let shstrtab_off = strtab_off + strtab.len();
    let shdr_off = (shstrtab_off + shstrtab.len()).next_multiple_of(8);
    let note_off = 0x100usize; // inside the first page, after the program headers
    let load_filesz = text_end as u64;
    // The data segment follows the section headers, at a page boundary of the file.
    let data_off = (shdr_off + shnum * 64).next_multiple_of(0x1000);
    let phnum: u16 = if data.is_empty() { 2 } else { 3 };

    let mut f: Vec<u8> = Vec::new();
    // ELF header.
    f.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]);
    f.extend_from_slice(&[0; 8]);
    put16(&mut f, 2); // ET_EXEC
    put16(&mut f, 183); // EM_AARCH64
    put32(&mut f, 1);
    put64(&mut f, entry);
    put64(&mut f, 64); // e_phoff
    put64(&mut f, shdr_off as u64); // e_shoff
    put32(&mut f, 0); // e_flags
    put16(&mut f, 64); // e_ehsize
    put16(&mut f, 56); // e_phentsize
    put16(&mut f, phnum); // e_phnum
    put16(&mut f, 64); // e_shentsize
    put16(&mut f, shnum as u16); // e_shnum
    put16(&mut f, 4); // e_shstrndx

    // PT_LOAD: the headers and the text.
    put32(&mut f, 1);
    put32(&mut f, 5); // R + X
    put64(&mut f, 0);
    put64(&mut f, BASE_VA);
    put64(&mut f, BASE_VA);
    put64(&mut f, load_filesz);
    put64(&mut f, load_filesz);
    put64(&mut f, 0x1_0000);
    // PT_NOTE
    put32(&mut f, 4);
    put32(&mut f, 4);
    put64(&mut f, note_off as u64);
    put64(&mut f, BASE_VA + note_off as u64);
    put64(&mut f, BASE_VA + note_off as u64);
    put64(&mut f, 16);
    put64(&mut f, 16);
    put64(&mut f, 4);
    if !data.is_empty() {
        // PT_LOAD: the data, read + write.
        put32(&mut f, 1);
        put32(&mut f, 6);
        put64(&mut f, data_off as u64);
        put64(&mut f, DATA_VA);
        put64(&mut f, DATA_VA);
        put64(&mut f, data.len() as u64);
        put64(&mut f, 0x1000);
        put64(&mut f, 0x1000);
    }

    f.resize(note_off, 0);
    f.extend_from_slice(&[0u8; 16]);
    f.resize(TEXT_OFF, 0);
    f.extend_from_slice(text);
    f.resize(symtab_off, 0);
    f.extend_from_slice(&symtab);
    f.extend_from_slice(&strtab);
    f.extend_from_slice(&shstrtab);
    f.resize(shdr_off, 0);

    // Section headers.
    struct Shdr {
        name: u32,
        ty: u32,
        flags: u64,
        addr: u64,
        off: u64,
        size: u64,
        link: u32,
        info: u32,
        align: u64,
        entsize: u64,
    }
    let put_shdr = |f: &mut Vec<u8>, h: Shdr| {
        put32(f, h.name);
        put32(f, h.ty);
        put64(f, h.flags);
        put64(f, h.addr);
        put64(f, h.off);
        put64(f, h.size);
        put32(f, h.link);
        put32(f, h.info);
        put64(f, h.align);
        put64(f, h.entsize);
    };
    let null = Shdr {
        name: 0,
        ty: 0,
        flags: 0,
        addr: 0,
        off: 0,
        size: 0,
        link: 0,
        info: 0,
        align: 0,
        entsize: 0,
    };
    put_shdr(&mut f, null);
    put_shdr(
        &mut f,
        Shdr {
            name: shname[1],
            ty: 1,
            flags: 6, // SHF_ALLOC | SHF_EXECINSTR
            addr: TEXT_VA,
            off: TEXT_OFF as u64,
            size: text.len() as u64,
            link: 0,
            info: 0,
            align: 4,
            entsize: 0,
        },
    );
    put_shdr(
        &mut f,
        Shdr {
            name: shname[2],
            ty: 2, // SHT_SYMTAB
            flags: 0,
            addr: 0,
            off: symtab_off as u64,
            size: symtab.len() as u64,
            link: 3,
            info: first_global as u32,
            align: 8,
            entsize: 24,
        },
    );
    put_shdr(
        &mut f,
        Shdr {
            name: shname[3],
            ty: 3,
            flags: 0,
            addr: 0,
            off: strtab_off as u64,
            size: strtab.len() as u64,
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
        },
    );
    put_shdr(
        &mut f,
        Shdr {
            name: shname[4],
            ty: 3,
            flags: 0,
            addr: 0,
            off: shstrtab_off as u64,
            size: shstrtab.len() as u64,
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
        },
    );
    if let Some(name) = data_section {
        put_shdr(
            &mut f,
            Shdr {
                name: shname[5],
                ty: if name.starts_with(".note") { 7 } else { 1 }, // SHT_NOTE, SHT_PROGBITS
                flags: 3,                                          // SHF_WRITE | SHF_ALLOC
                addr: DATA_VA,
                off: data_off as u64,
                size: data.len() as u64,
                link: 0,
                info: 0,
                align: 8,
                entsize: 0,
            },
        );
    }
    if !data.is_empty() {
        f.resize(data_off, 0);
        f.extend_from_slice(data);
    }
    f
}

/// The settings every test starts from: coverage only, no forkserver.
pub fn config(input: &Path, output: &Path) -> RewriteConfig {
    RewriteConfig {
        input: input.to_path_buf(),
        output: output.to_path_buf(),
        forkserver: false,
        dry_run: false,
        heap_san: false,
        sidecar_san: false,
        persistent_addr: None,
        persistent_count: 1000,
        defer: false,
        #[cfg(feature = "coverage")]
        validate: false,
        instrument_modules: None,
        patch_filter: Default::default(),
        hooks: None,
        no_coverage: false,
    }
}

/// Write `elf` to a temporary directory and rewrite it with `tweak` applied to the default
/// configuration. Returns the result and the bytes of the rewritten file.
pub fn rewrite_bytes(
    elf: &[u8],
    tweak: impl FnOnce(&mut RewriteConfig),
) -> Result<(RewriteResult, Vec<u8>), String> {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("in");
    let output = dir.path().join("out");
    std::fs::write(&input, elf).expect("write input");
    let mut cfg = config(&input, &output);
    tweak(&mut cfg);
    match rewrite(&cfg) {
        Ok(r) => {
            let out = std::fs::read(&output).expect("read output");
            dump_for_inspection(elf, &out);
            Ok((r, out))
        }
        Err(e) => Err(format!("{e:#}")),
    }
}

/// Rewrite `elf` expecting the rewrite to fail; returns the error message.
pub fn rewrite_error(elf: &[u8], tweak: impl FnOnce(&mut RewriteConfig)) -> String {
    match rewrite_bytes(elf, tweak) {
        Ok((result, out)) => panic!(
            "the rewrite was expected to fail but wrote {} bytes ({} blocks instrumented)",
            out.len(),
            result.blocks_instrumented
        ),
        Err(message) => message,
    }
}

/// With `TRUANT_A64_DUMP=<dir>` set, keep a copy of every input and output so they can be
/// looked at with `llvm-objdump -d --triple=aarch64`.
fn dump_for_inspection(input: &[u8], output: &[u8]) {
    let Some(dir) = std::env::var_os("TRUANT_A64_DUMP") else {
        return;
    };
    let dir = Path::new(&dir);
    let _ = std::fs::create_dir_all(dir);
    let n = std::fs::read_dir(dir).map(|d| d.count()).unwrap_or(0) / 2;
    let _ = std::fs::write(dir.join(format!("{n:03}-in.elf")), input);
    let _ = std::fs::write(dir.join(format!("{n:03}-out.elf")), output);
}

/// A decoded instruction: address, mnemonic and operand text, as capstone prints them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Insn {
    pub addr: u64,
    pub word: u32,
    pub mnemonic: String,
    pub ops: String,
}

impl Insn {
    /// `mnemonic ops` on one line.
    pub fn text(&self) -> String {
        if self.ops.is_empty() {
            self.mnemonic.clone()
        } else {
            format!("{} {}", self.mnemonic, self.ops)
        }
    }
}

/// Decode `bytes` (a multiple of four long) as AArch64, one word at a time. A word capstone
/// cannot decode comes back with the mnemonic `<undecodable>`.
pub fn decode(bytes: &[u8], base: u64) -> Vec<Insn> {
    let cs = Capstone::new()
        .arm64()
        .mode(arch::arm64::ArchMode::Arm)
        .build()
        .expect("capstone");
    let mut out = Vec::new();
    for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let addr = base + (i as u64) * 4;
        let word = u32::from_le_bytes(*chunk);
        let one = cs.disasm_count(chunk, addr, 1).expect("disassembly");
        match one.iter().next() {
            Some(insn) => out.push(Insn {
                addr,
                word,
                mnemonic: insn.mnemonic().unwrap_or("").to_string(),
                ops: insn.op_str().unwrap_or("").to_string(),
            }),
            None => out.push(Insn {
                addr,
                word,
                mnemonic: "<undecodable>".to_string(),
                ops: String::new(),
            }),
        }
    }
    out
}

/// Target of a direct `b`/`bl`/`b.cond`/`cbz`/... instruction, taken from its text.
pub fn branch_target(i: &Insn) -> Option<u64> {
    let last = i.ops.rsplit(", ").next()?;
    let hex = last.strip_prefix("#0x")?;
    u64::from_str_radix(hex, 16).ok()
}

/// File offset of a virtual address in a rewritten file: inside the original image the
/// offset equals `va - BASE_VA`; the added segment is found through its program header.
pub fn file_offset(file: &[u8], va: u64) -> Option<usize> {
    let phoff = u64::from_le_bytes(file[0x20..0x28].try_into().unwrap()) as usize;
    let phnum = u16::from_le_bytes(file[0x38..0x3a].try_into().unwrap()) as usize;
    for i in 0..phnum {
        let ph = &file[phoff + i * 56..phoff + (i + 1) * 56];
        let ty = u32::from_le_bytes(ph[0..4].try_into().unwrap());
        if ty != 1 {
            continue;
        }
        let off = u64::from_le_bytes(ph[8..16].try_into().unwrap());
        let vaddr = u64::from_le_bytes(ph[16..24].try_into().unwrap());
        let filesz = u64::from_le_bytes(ph[32..40].try_into().unwrap());
        if va >= vaddr && va < vaddr + filesz {
            return Some((off + (va - vaddr)) as usize);
        }
    }
    None
}

/// The bytes of the loaded image at `va..va + len`.
pub fn read_va(file: &[u8], va: u64, len: usize) -> Vec<u8> {
    let off = file_offset(file, va).unwrap_or_else(|| panic!("0x{va:x} is not in the image"));
    file[off..off + len].to_vec()
}

/// Program header `PT_LOAD` entries as (vaddr, offset, filesz, align).
pub fn load_segments(file: &[u8]) -> Vec<(u64, u64, u64, u64)> {
    let phoff = u64::from_le_bytes(file[0x20..0x28].try_into().unwrap()) as usize;
    let phnum = u16::from_le_bytes(file[0x38..0x3a].try_into().unwrap()) as usize;
    let mut out = Vec::new();
    for i in 0..phnum {
        let ph = &file[phoff + i * 56..phoff + (i + 1) * 56];
        if u32::from_le_bytes(ph[0..4].try_into().unwrap()) != 1 {
            continue;
        }
        out.push((
            u64::from_le_bytes(ph[16..24].try_into().unwrap()),
            u64::from_le_bytes(ph[8..16].try_into().unwrap()),
            u64::from_le_bytes(ph[32..40].try_into().unwrap()),
            u64::from_le_bytes(ph[48..56].try_into().unwrap()),
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// A tiny symbolic evaluator for the instructions around a relocated call
// ---------------------------------------------------------------------------

/// A value in [`trace`]: either a known constant or "whatever register `n` held when the
/// traced sequence began".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Val {
    Const(u64),
    Reg(u32),
}

/// How a traced sequence ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// `b <address>`
    Direct(u64),
    /// `br xN`, with the value of the register.
    Indirect(Val),
    /// The sequence ran out without a branch.
    FallsThrough,
}

/// What a straight-line sequence did to x30 and where it jumped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trace {
    /// The value of x30 when the sequence branched away (`Reg(30)` if never written).
    pub x30: Val,
    pub end: End,
    /// Number of `bl` / `blr` instructions seen.
    pub links: usize,
}

fn reg_num(name: &str) -> Option<u32> {
    let n = name.trim().strip_prefix('x')?;
    n.parse().ok().filter(|&n| n <= 30)
}

fn imm(text: &str) -> Option<u64> {
    let t = text.trim().strip_prefix('#')?;
    if let Some(hex) = t.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<i64>().ok().map(|v| v as u64)
    }
}

/// Follow `insns` (all of them straight-line up to the first unconditional branch) and
/// report the final x30 and the branch. Understands `mov xd, xs`, `adr`, `adrp`,
/// `add xd, xn, #imm`, `b`, `br`, `bl` and `blr`; anything else panics, so a change in
/// what the generator emits is noticed instead of silently ignored.
pub fn trace(insns: &[Insn]) -> Trace {
    let mut regs: [Val; 31] = std::array::from_fn(|n| Val::Reg(n as u32));
    let mut links = 0;
    for i in insns {
        let ops: Vec<&str> = i.ops.split(", ").collect();
        match i.mnemonic.as_str() {
            "mov" => {
                let (d, s) = (reg_num(ops[0]).unwrap(), reg_num(ops[1]).unwrap());
                regs[d as usize] = regs[s as usize];
            }
            "adr" | "adrp" => {
                regs[reg_num(ops[0]).unwrap() as usize] = Val::Const(imm(ops[1]).unwrap());
            }
            "add" => {
                let (d, n) = (reg_num(ops[0]).unwrap(), reg_num(ops[1]).unwrap());
                let Val::Const(c) = regs[n as usize] else {
                    panic!("add on an unknown value: {}", i.text())
                };
                regs[d as usize] = Val::Const(c.wrapping_add(imm(ops[2]).unwrap()));
            }
            "b" => {
                return Trace {
                    x30: regs[30],
                    end: End::Direct(branch_target(i).unwrap()),
                    links,
                };
            }
            "br" => {
                return Trace {
                    x30: regs[30],
                    end: End::Indirect(regs[reg_num(ops[0]).unwrap() as usize]),
                    links,
                };
            }
            "bl" | "blr" => {
                links += 1;
                return Trace {
                    x30: Val::Reg(30),
                    end: End::FallsThrough,
                    links,
                };
            }
            other => panic!("trace: unexpected instruction `{}`", other),
        }
    }
    Trace {
        x30: regs[30],
        end: End::FallsThrough,
        links,
    }
}
