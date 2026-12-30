//! Synthetic Mach-O files and a structural inspector, for tests that cannot run the result.
//!
//! There is no macOS and no Darwin loader where these tests run, so everything about the
//! Mach-O side is checked *statically*: build a file with [`MachoBuilder`], rewrite it, parse
//! the output back with [`Parsed`] and [`check_structure`] (the invariants a loader enforces),
//! and decode generated code with `llvm-mc` or `iced-x86`.
//!
//! The builder is a port of the auditor's `mk.py`. It lays a file out like ld64 does:
//! `__PAGEZERO`, `__TEXT` (header, load commands, free space, `__text`), optional `__DATA`,
//! `__LINKEDIT`, with every `LC_*` blob that points into `__LINKEDIT` at a known place so a
//! test can check that it moved with the segment and kept its content.

use std::collections::BTreeMap;

pub const CPU_X86_64: u32 = 0x0100_0007;
pub const CPU_ARM64: u32 = 0x0100_000C;

pub const MH_EXECUTE: u32 = 2;
pub const MH_DYLIB: u32 = 6;

/// Load command numbers.
pub mod lc {
    pub const SYMTAB: u32 = 0x02;
    pub const UNIXTHREAD: u32 = 0x05;
    pub const DYSYMTAB: u32 = 0x0B;
    pub const LOAD_DYLIB: u32 = 0x0C;
    pub const ID_DYLIB: u32 = 0x0D;
    pub const LOAD_DYLINKER: u32 = 0x0E;
    pub const SEGMENT_64: u32 = 0x19;
    pub const ROUTINES_64: u32 = 0x1A;
    pub const UUID: u32 = 0x1B;
    pub const CODE_SIGNATURE: u32 = 0x1D;
    pub const SEGMENT_SPLIT_INFO: u32 = 0x1E;
    pub const FUNCTION_STARTS: u32 = 0x26;
    pub const DATA_IN_CODE: u32 = 0x29;
    pub const SOURCE_VERSION: u32 = 0x2A;
    pub const DYLIB_CODE_SIGN_DRS: u32 = 0x2B;
    pub const LINKER_OPTIMIZATION_HINT: u32 = 0x2E;
    pub const BUILD_VERSION: u32 = 0x32;
    pub const ATOM_INFO: u32 = 0x36;
    pub const FUNCTION_VARIANTS: u32 = 0x37;
    pub const FUNCTION_VARIANT_FIXUPS: u32 = 0x38;
    pub const LOAD_WEAK_DYLIB: u32 = 0x8000_0018;
    pub const REEXPORT_DYLIB: u32 = 0x8000_001F;
    pub const DYLD_INFO_ONLY: u32 = 0x8000_0022;
    pub const LOAD_UPWARD_DYLIB: u32 = 0x8000_0023;
    pub const MAIN: u32 = 0x8000_0028;
    pub const DYLD_EXPORTS_TRIE: u32 = 0x8000_0033;
    pub const DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;

    /// The load commands whose payload is `linkedit_data_command { dataoff, datasize }`.
    pub const LINKEDIT_DATA: [u32; 11] = [
        CODE_SIGNATURE,
        SEGMENT_SPLIT_INFO,
        FUNCTION_STARTS,
        DATA_IN_CODE,
        DYLIB_CODE_SIGN_DRS,
        LINKER_OPTIMIZATION_HINT,
        ATOM_INFO,
        FUNCTION_VARIANTS,
        FUNCTION_VARIANT_FIXUPS,
        DYLD_EXPORTS_TRIE,
        DYLD_CHAINED_FIXUPS,
    ];
}

/// One load command of the file to build, in the order given to [`MachoBuilder::order`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lc {
    PageZero,
    Text,
    Data,
    LinkEdit,
    Symtab,
    Dysymtab,
    DyldInfoOnly,
    ChainedFixups,
    ExportsTrie,
    LoadDylinker,
    Uuid,
    BuildVersion,
    /// `LC_BUILD_VERSION` with so many entries behind it that name the tools the file was
    /// built with, as the linker writes one for itself.
    BuildVersionTools(u32),
    SourceVersion,
    Main,
    UnixThread,
    IdDylib(String),
    LoadDylib(String),
    LoadWeakDylib(String),
    ReexportDylib(String),
    LoadUpwardDylib(String),
    FunctionStarts,
    DataInCode,
    SplitInfo,
    CodeSignature,
    LinkerOptHint,
    DylibCodeSignDrs,
    AtomInfo,
    FunctionVariants,
    FunctionVariantFixups,
}

/// One entry of the imports table of a chained-fixups blob.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixupImport {
    pub lib_ordinal: u32,
    pub weak: bool,
    pub name: String,
    pub addend: i64,
}

/// The contents of the `LC_DYLD_CHAINED_FIXUPS` blob.
#[derive(Clone, Debug)]
pub struct FixupsSpec {
    /// `DYLD_CHAINED_IMPORT` (1), `_ADDEND` (2) or `_ADDEND64` (3).
    pub imports_format: u32,
    pub imports: Vec<FixupImport>,
    /// The `DYLD_CHAINED_PTR_*` format of the pointers; see [`ptr_format`].
    pub pointer_format: u16,
    /// Index (among the `LC_SEGMENT_64` commands) of the one segment that has fixups, and
    /// the in-page offset of the first element of the chain of its first page.
    pub data_segment: Option<(usize, u16)>,
    /// The chain start of every page of that segment (`0xFFFF`: a page without fixups), for
    /// a segment with more than one page; replaces the single start in `data_segment`.
    pub page_starts: Vec<u16>,
}

impl Default for FixupsSpec {
    fn default() -> Self {
        FixupsSpec {
            imports_format: 1,
            imports: vec![FixupImport {
                lib_ordinal: 1,
                weak: false,
                name: "_dummy".into(),
                addend: 0,
            }],
            pointer_format: 2,
            data_segment: None,
            page_starts: Vec::new(),
        }
    }
}

/// The pointer formats of chained fixups (`DYLD_CHAINED_PTR_*` in `<mach-o/fixup-chains.h>`)
/// that hold 64-bit user-space pointers.
pub mod ptr_format {
    /// arm64e: the target of a plain rebase is an address. Fixups are 8 bytes apart.
    pub const ARM64E: u16 = 1;
    /// The target of a rebase is an address. Fixups are a multiple of 4 bytes apart.
    pub const PTR_64: u16 = 2;
    /// Like `PTR_64`, but the target is an offset from the start of the image.
    pub const PTR_64_OFFSET: u16 = 6;
    /// arm64e: the target of a plain rebase is an offset from the start of the image.
    pub const ARM64E_USERLAND: u16 = 9;
    /// Like `ARM64E_USERLAND`, with 24-bit import ordinals in binds.
    pub const ARM64E_USERLAND24: u16 = 12;

    /// True for the arm64e formats, whose pointers can be authenticated (signed).
    pub fn is_arm64e(format: u16) -> bool {
        matches!(format, ARM64E | ARM64E_USERLAND | ARM64E_USERLAND24)
    }

    /// Bytes between two fixups per unit of the `next` field, and the width of that field.
    pub fn stride_and_next_bits(format: u16) -> Option<(u64, u32)> {
        match format {
            PTR_64 | PTR_64_OFFSET => Some((4, 12)),
            ARM64E | ARM64E_USERLAND | ARM64E_USERLAND24 => Some((8, 11)),
            _ => None,
        }
    }
}

/// One 8-byte slot of a data segment in a file with chained fixups, for [`encode_chain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// Not a fixup: these bytes, which dyld leaves alone.
    Raw(u64),
    /// A rebase: a pointer to `target`, an address in the image as linked.
    Rebase(u64),
    /// A rebase whose pointer gets this value in its top byte (`high8`).
    TaggedRebase(u64, u8),
    /// An authenticated rebase (arm64e formats only): a signed pointer to `target`.
    AuthRebase {
        target: u64,
        diversity: u16,
        addr_div: bool,
        key: u8,
    },
    /// A bind: a pointer to the import with this ordinal, plus `addend`.
    Bind { ordinal: u32, addend: u32 },
    /// An authenticated bind (arm64e formats only).
    AuthBind {
        ordinal: u32,
        diversity: u16,
        addr_div: bool,
        key: u8,
    },
}

/// The in-page offset of the first fixup among `slots` (consecutive 8-byte slots from the
/// start of a page), as it goes into `page_start`: `0xFFFF` if none of them is a fixup.
pub fn chain_start(slots: &[Slot]) -> u16 {
    slots
        .iter()
        .position(|s| !matches!(s, Slot::Raw(_)))
        .map_or(0xFFFF, |i| (i * 8) as u16)
}

/// The bytes of `slots`, consecutive 8-byte slots of one page, as one fixup chain in the
/// pointer format `format`: every fixup carries the distance to the next one, the last a
/// zero. `base` is the address of the start of the image (its `__TEXT` segment).
pub fn encode_chain(format: u16, base: u64, slots: &[Slot]) -> Vec<u8> {
    let (stride, next_bits) = ptr_format::stride_and_next_bits(format)
        .unwrap_or_else(|| panic!("the builder cannot encode pointer format {format}"));
    let arm64e = ptr_format::is_arm64e(format);
    let relative = matches!(
        format,
        ptr_format::PTR_64_OFFSET | ptr_format::ARM64E_USERLAND | ptr_format::ARM64E_USERLAND24
    );
    let field = |value: u64, bits: u32, what: &str| -> u64 {
        assert!(
            value >> bits == 0,
            "{what} 0x{value:x} needs more than {bits} bits"
        );
        value
    };
    let auth_bits = |diversity: u16, addr_div: bool, key: u8| -> u64 {
        (u64::from(diversity) << 32)
            | (u64::from(addr_div) << 48)
            | (field(u64::from(key), 2, "key") << 49)
    };

    let mut out = Vec::with_capacity(slots.len() * 8);
    for (i, slot) in slots.iter().enumerate() {
        // Distance to the next fixup, in strides.
        let next = slots[i + 1..]
            .iter()
            .position(|s| !matches!(s, Slot::Raw(_)))
            .map_or(0, |d| (d as u64 + 1) * 8 / stride);
        let link = field(next, next_bits, "next") << 51;
        let rebase = |target: u64, high8: u8| -> u64 {
            let (bits, shift) = if arm64e { (43, 43) } else { (36, 36) };
            let target = if relative {
                target.checked_sub(base).expect("target below the image")
            } else {
                target
            };
            field(target, bits, "rebase target") | (u64::from(high8) << shift) | link
        };
        let word = match *slot {
            Slot::Raw(value) => value,
            Slot::Rebase(target) => rebase(target, 0),
            Slot::TaggedRebase(target, high8) => rebase(target, high8),
            Slot::AuthRebase {
                target,
                diversity,
                addr_div,
                key,
            } => {
                assert!(arm64e, "only arm64e formats have authenticated rebases");
                // Always an offset from the start of the image, 32 bits wide.
                let offset = target.checked_sub(base).expect("target below the image");
                field(offset, 32, "authenticated rebase target")
                    | auth_bits(diversity, addr_div, key)
                    | link
                    | (1 << 63)
            }
            Slot::Bind { ordinal, addend } => {
                if arm64e {
                    let bits = if format == ptr_format::ARM64E_USERLAND24 {
                        24
                    } else {
                        16
                    };
                    field(u64::from(ordinal), bits, "bind ordinal")
                        | (field(u64::from(addend), 19, "bind addend") << 32)
                        | link
                        | (1 << 62)
                } else {
                    field(u64::from(ordinal), 24, "bind ordinal")
                        | (field(u64::from(addend), 8, "bind addend") << 24)
                        | link
                        | (1 << 63)
                }
            }
            Slot::AuthBind {
                ordinal,
                diversity,
                addr_div,
                key,
            } => {
                assert!(arm64e, "only arm64e formats have authenticated binds");
                let bits = if format == ptr_format::ARM64E_USERLAND24 {
                    24
                } else {
                    16
                };
                field(u64::from(ordinal), bits, "bind ordinal")
                    | auth_bits(diversity, addr_div, key)
                    | link
                    | (1 << 62)
                    | (1 << 63)
            }
        };
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

/// A section placed in the `__DATA` segment.
#[derive(Clone, Debug)]
pub struct DataSection {
    pub name: String,
    pub segname: String,
    pub flags: u32,
    pub content: Vec<u8>,
}

/// Everything about a file to build. The defaults give a small x86-64 executable laid out
/// like ld64 output: 512 bytes of header slack, a 256-byte `__text`.
#[derive(Clone, Debug)]
pub struct MachoBuilder {
    pub cputype: u32,
    pub filetype: u32,
    pub flags: u32,
    pub page: u64,
    pub base: u64,
    /// Free bytes between the end of the load commands and the first section.
    pub slack: usize,
    pub text_size: usize,
    /// Contents of `__text`; nops ending in a return when `None`.
    pub text: Option<Vec<u8>>,
    pub order: Vec<Lc>,
    /// Extra bytes in `__LINKEDIT` after the last blob.
    pub linkedit_pad: usize,
    /// Defined symbols in `__text`: (name, virtual address).
    pub symbols: Vec<(String, u64)>,
    /// Function start addresses for `LC_FUNCTION_STARTS`; the `symbols` if `None`.
    pub function_starts: Option<Vec<u64>>,
    pub fixups: FixupsSpec,
    /// Sections of the `__DATA` segment, in order; a plain `__data` when empty.
    pub data_sections: Vec<DataSection>,
    /// `LC_CODE_SIGNATURE` blob size.
    pub codesig_size: usize,
}

/// Where things ended up in a built file.
#[derive(Clone, Debug)]
pub struct Built {
    pub bytes: Vec<u8>,
    pub text_off: usize,
    pub text_size: usize,
    /// End of the load commands (`32 + sizeofcmds`).
    pub lc_end: usize,
    pub linkedit_off: usize,
    pub linkedit_size: usize,
    pub page: usize,
    pub base: u64,
    /// File offset of each load command, by position in `order`.
    pub lc_offsets: Vec<usize>,
    pub order: Vec<Lc>,
    /// File offset and size of every blob inside `__LINKEDIT`, by name.
    pub blobs: BTreeMap<&'static str, (usize, usize)>,
    pub data_off: usize,
    /// File offset of each `DataSection`, in order.
    pub data_section_offsets: Vec<usize>,
}

fn pad16(name: &str) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..name.len()].copy_from_slice(name.as_bytes());
    out
}

fn align(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn uleb(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// A `load_command` with `payload` after the 8-byte header, padded to a multiple of 8.
fn lc_bytes(cmd: u32, payload: &[u8]) -> Vec<u8> {
    let mut size = 8 + payload.len();
    size = align(size, 8);
    let mut out = Vec::with_capacity(size);
    put_u32(&mut out, cmd);
    put_u32(&mut out, size as u32);
    out.extend_from_slice(payload);
    out.resize(size, 0);
    out
}

struct SectionSpec<'a> {
    name: &'a str,
    segname: &'a str,
    addr: u64,
    size: u64,
    offset: u32,
    flags: u32,
}

#[allow(clippy::too_many_arguments)]
fn segment_lc(
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    sections: &[SectionSpec],
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&pad16(name));
    put_u64(&mut body, vmaddr);
    put_u64(&mut body, vmsize);
    put_u64(&mut body, fileoff);
    put_u64(&mut body, filesize);
    put_u32(&mut body, maxprot);
    put_u32(&mut body, initprot);
    put_u32(&mut body, sections.len() as u32);
    put_u32(&mut body, 0);
    for s in sections {
        body.extend_from_slice(&pad16(s.name));
        body.extend_from_slice(&pad16(s.segname));
        put_u64(&mut body, s.addr);
        put_u64(&mut body, s.size);
        put_u32(&mut body, s.offset);
        put_u32(&mut body, 4); // align 2^4
        put_u32(&mut body, 0); // reloff
        put_u32(&mut body, 0); // nreloc
        put_u32(&mut body, s.flags);
        put_u32(&mut body, 0);
        put_u32(&mut body, 0);
        put_u32(&mut body, 0);
    }
    lc_bytes(lc::SEGMENT_64, &body)
}

fn linkedit_data_lc(cmd: u32, off: usize, size: usize) -> Vec<u8> {
    let mut p = Vec::new();
    put_u32(&mut p, off as u32);
    put_u32(&mut p, size as u32);
    lc_bytes(cmd, &p)
}

fn dylib_lc(cmd: u32, name: &str) -> Vec<u8> {
    let mut p = Vec::new();
    put_u32(&mut p, 24); // name offset from the start of the command
    put_u32(&mut p, 2); // timestamp
    put_u32(&mut p, 0x0001_0000); // current version
    put_u32(&mut p, 0x0001_0000); // compatibility version
    p.extend_from_slice(name.as_bytes());
    p.push(0);
    lc_bytes(cmd, &p)
}

impl MachoBuilder {
    /// A small x86-64 executable with `LC_MAIN`.
    pub fn exe_x86_64() -> Self {
        MachoBuilder {
            cputype: CPU_X86_64,
            filetype: MH_EXECUTE,
            flags: 0x0020_0085,
            page: 0x1000,
            base: 0x1_0000_0000,
            slack: 0x200,
            text_size: 0x100,
            text: None,
            order: Self::default_order(false),
            linkedit_pad: 0x40,
            symbols: Vec::new(),
            function_starts: None,
            fixups: FixupsSpec::default(),
            data_sections: Vec::new(),
            codesig_size: 0x100,
        }
    }

    /// A small arm64 executable with `LC_MAIN` (16 KiB pages).
    pub fn exe_arm64() -> Self {
        MachoBuilder {
            cputype: CPU_ARM64,
            page: 0x4000,
            ..Self::exe_x86_64()
        }
    }

    /// An x86-64 dylib (no entry command, no init section).
    pub fn dylib_x86_64() -> Self {
        let mut b = Self::exe_x86_64();
        b.filetype = MH_DYLIB;
        b.flags = 0x0010_0085;
        b.order = Self::default_order(true);
        b
    }

    /// An arm64 dylib.
    pub fn dylib_arm64() -> Self {
        let mut b = Self::dylib_x86_64();
        b.cputype = CPU_ARM64;
        b.page = 0x4000;
        b
    }

    /// The load command list of a typical linker output; `dylib` omits the entry command.
    pub fn default_order(dylib: bool) -> Vec<Lc> {
        // A dylib has no __PAGEZERO.
        let mut order = if dylib {
            vec![Lc::Text, Lc::LinkEdit]
        } else {
            vec![Lc::PageZero, Lc::Text, Lc::LinkEdit]
        };
        order.extend([
            Lc::ExportsTrie,
            Lc::Symtab,
            Lc::Dysymtab,
            Lc::LoadDylinker,
            Lc::Uuid,
            Lc::BuildVersion,
            Lc::SourceVersion,
        ]);
        if dylib {
            order.push(Lc::IdDylib("@rpath/libtest.dylib".into()));
        } else {
            order.push(Lc::Main);
        }
        order.extend([
            Lc::LoadDylib("/usr/lib/libSystem.B.dylib".into()),
            Lc::FunctionStarts,
            Lc::DataInCode,
            Lc::CodeSignature,
        ]);
        order
    }

    pub fn slack(mut self, slack: usize) -> Self {
        self.slack = slack;
        self
    }

    pub fn order(mut self, order: Vec<Lc>) -> Self {
        self.order = order;
        self
    }

    /// Add `__DATA` (with a `__data` section) before `__LINKEDIT` if the order lacks it.
    pub fn with_data(mut self) -> Self {
        if !self.order.contains(&Lc::Data) {
            let at = self
                .order
                .iter()
                .position(|l| *l == Lc::LinkEdit)
                .unwrap_or(self.order.len());
            self.order.insert(at, Lc::Data);
        }
        self
    }

    /// Replace the `LC_MAIN` of the order with `LC_UNIXTHREAD`.
    pub fn unixthread(mut self) -> Self {
        for l in &mut self.order {
            if *l == Lc::Main {
                *l = Lc::UnixThread;
            }
        }
        self
    }

    /// Add `LC_DYLD_CHAINED_FIXUPS` right after `__LINKEDIT`.
    pub fn chained(mut self) -> Self {
        if !self.order.contains(&Lc::ChainedFixups) {
            let at = self
                .order
                .iter()
                .position(|l| *l == Lc::LinkEdit)
                .map_or(self.order.len(), |p| p + 1);
            self.order.insert(at, Lc::ChainedFixups);
        }
        self
    }

    pub fn symbol(mut self, name: &str, va: u64) -> Self {
        self.symbols.push((name.into(), va));
        self
    }

    pub fn text_bytes(mut self, code: &[u8]) -> Self {
        self.text_size = code.len();
        self.text = Some(code.to_vec());
        self
    }

    /// VA of the first byte of `__text`, which depends on the header size.
    pub fn text_va(&self) -> u64 {
        self.base + self.layout().text_off as u64
    }

    fn segments(&self) -> usize {
        self.order
            .iter()
            .filter(|l| matches!(l, Lc::PageZero | Lc::Text | Lc::Data | Lc::LinkEdit))
            .count()
    }

    fn page_usize(&self) -> usize {
        self.page as usize
    }

    /// The segment commands of the order, in order.
    fn segment_lcs(&self) -> impl Iterator<Item = &Lc> {
        self.order
            .iter()
            .filter(|l| matches!(l, Lc::PageZero | Lc::Text | Lc::Data | Lc::LinkEdit))
    }

    /// The contents of the `__data` section a file gets when none is given: 16 bytes of
    /// filler. When the fixups are said to start in it (`fixups.data_segment`), the slots
    /// from that start on are rebases to the start of `__text`, so that the chain is one
    /// dyld can walk.
    fn default_data(&self, text_off: usize) -> Vec<u8> {
        const FILLER: u64 = 0x5A5A_5A5A_5A5A_5A5A;
        let format = self.fixups.pointer_format;
        let chain_from = match self.fixups.data_segment {
            Some((seg, start))
                if self.segment_lcs().nth(seg) == Some(&Lc::Data)
                    && self.fixups.page_starts.is_empty()
                    && ptr_format::stride_and_next_bits(format).is_some() =>
            {
                Some(usize::from(start))
            }
            _ => None,
        };
        let target = Slot::Rebase(self.base + text_off as u64);
        let slots = match chain_from {
            Some(0) => [target, target],
            Some(8) => [Slot::Raw(FILLER), target],
            _ => [Slot::Raw(FILLER), Slot::Raw(FILLER)],
        };
        match chain_from {
            Some(_) => encode_chain(format, self.base, &slots),
            None => vec![0x5A; 0x10],
        }
    }

    /// Sizes that do not depend on the contents of the load commands.
    fn layout(&self) -> Layout {
        let lc_total: usize = self
            .order
            .iter()
            .map(|l| self.lc(l, &Placement::dummy(self)).len())
            .sum();
        let lc_end = 32 + lc_total;
        let text_off = lc_end + self.slack;
        let text_seg = align(text_off + self.text_size, self.page_usize());
        let data_sections: Vec<DataSection> = if self.order.contains(&Lc::Data) {
            if self.data_sections.is_empty() {
                vec![DataSection {
                    name: "__data".into(),
                    segname: "__DATA".into(),
                    flags: 0,
                    content: self.default_data(text_off),
                }]
            } else {
                self.data_sections.clone()
            }
        } else {
            Vec::new()
        };
        let data_len: usize = data_sections
            .iter()
            .map(|s| align(s.content.len(), 8))
            .sum();
        let data_seg = if self.order.contains(&Lc::Data) {
            align(data_len.max(1), self.page_usize())
        } else {
            0
        };
        Layout {
            lc_end,
            text_off,
            text_seg,
            data_off: text_seg,
            data_seg,
            data_sections,
            linkedit_off: text_seg + data_seg,
        }
    }

    /// The `__LINKEDIT` blobs in file order: (name, bytes).
    fn linkedit_blobs(&self, layout: &Layout) -> Vec<(&'static str, Vec<u8>)> {
        let mut blobs: Vec<(&'static str, Vec<u8>)> = Vec::new();
        let has = |l: &Lc| self.order.contains(l);

        if has(&Lc::Symtab) {
            let mut nlist = Vec::new();
            let mut strtab = vec![0u8];
            for (name, va) in &self.symbols {
                put_u32(&mut nlist, strtab.len() as u32);
                nlist.push(0x0F); // N_SECT | N_EXT
                nlist.push(1); // section 1
                nlist.extend_from_slice(&0u16.to_le_bytes());
                put_u64(&mut nlist, *va);
                strtab.extend_from_slice(name.as_bytes());
                strtab.push(0);
            }
            if nlist.is_empty() {
                // At least one symbol so the table is never empty.
                put_u32(&mut nlist, 0);
                nlist.extend_from_slice(&[0x0F, 1, 0, 0]);
                put_u64(&mut nlist, self.base + layout.text_off as u64);
            }
            strtab.resize(align(strtab.len(), 8), 0);
            blobs.push(("symtab", nlist));
            blobs.push(("strtab", strtab));
        }
        if has(&Lc::Dysymtab) {
            blobs.push(("indirectsyms", vec![0u8; 16]));
        }
        if has(&Lc::DyldInfoOnly) {
            blobs.push(("rebase", vec![0x11; 8]));
            blobs.push(("bind", vec![0x12; 8]));
            blobs.push(("weak_bind", vec![0x13; 8]));
            blobs.push(("lazy_bind", vec![0x14; 8]));
            blobs.push(("export", vec![0x15; 16]));
        }
        if has(&Lc::FunctionStarts) {
            let mut starts: Vec<u64> = self
                .function_starts
                .clone()
                .unwrap_or_else(|| self.symbols.iter().map(|(_, va)| *va).collect());
            if starts.is_empty() {
                starts.push(self.base + layout.text_off as u64);
            }
            starts.sort_unstable();
            let mut enc = Vec::new();
            let mut prev = self.base;
            for s in starts {
                uleb(s - prev, &mut enc);
                prev = s;
            }
            enc.push(0);
            enc.resize(align(enc.len(), 8), 0);
            blobs.push(("function_starts", enc));
        }
        if has(&Lc::DataInCode) {
            blobs.push(("data_in_code", vec![0x21; 16]));
        }
        if has(&Lc::ExportsTrie) {
            blobs.push(("exports_trie", vec![0x22; 16]));
        }
        if has(&Lc::SplitInfo) {
            blobs.push(("split_info", vec![0x23; 16]));
        }
        if has(&Lc::LinkerOptHint) {
            blobs.push(("linker_opt_hint", vec![0x24; 16]));
        }
        if has(&Lc::DylibCodeSignDrs) {
            blobs.push(("dylib_code_sign_drs", vec![0x25; 16]));
        }
        if has(&Lc::AtomInfo) {
            blobs.push(("atom_info", vec![0x26; 16]));
        }
        if has(&Lc::FunctionVariants) {
            blobs.push(("function_variants", vec![0x27; 16]));
        }
        if has(&Lc::FunctionVariantFixups) {
            blobs.push(("function_variant_fixups", vec![0x28; 16]));
        }
        if has(&Lc::ChainedFixups) {
            blobs.push(("chained_fixups", self.chained_fixups_blob_in(layout)));
        }
        if has(&Lc::CodeSignature) {
            blobs.push(("code_signature", vec![0xCC; self.codesig_size]));
        }
        blobs
    }

    /// A chained-fixups blob for the segment list of this builder.
    pub fn chained_fixups_blob(&self) -> Vec<u8> {
        self.chained_fixups_blob_in(&self.layout())
    }

    fn chained_fixups_blob_in(&self, layout: &Layout) -> Vec<u8> {
        let spec = &self.fixups;
        let nseg = self.segments();
        let starts_offset = 32usize;

        // starts_in_image: seg_count, then one offset per segment, then the pool.
        let mut seg_offsets = vec![0u32; nseg];
        let header_len = align(4 + 4 * nseg, 8);
        let mut pool = Vec::new();
        if let Some((seg, page_start)) = spec.data_segment {
            let page_starts = if spec.page_starts.is_empty() {
                vec![page_start]
            } else {
                spec.page_starts.clone()
            };
            // dyld finds the pages of the segment through this: its distance from the start
            // of the image (the header, at the start of __TEXT).
            let segment_offset = match self.segment_lcs().nth(seg) {
                Some(Lc::Data) => layout.data_off,
                Some(Lc::LinkEdit) => layout.linkedit_off,
                _ => 0,
            };
            seg_offsets[seg] = (header_len + pool.len()) as u32;
            put_u32(&mut pool, (22 + 2 * page_starts.len()) as u32); // size
            pool.extend_from_slice(&(self.page as u16).to_le_bytes());
            pool.extend_from_slice(&spec.pointer_format.to_le_bytes());
            put_u64(&mut pool, segment_offset as u64);
            put_u32(&mut pool, 0); // max_valid_pointer
            pool.extend_from_slice(&(page_starts.len() as u16).to_le_bytes()); // page_count
            for start in &page_starts {
                pool.extend_from_slice(&start.to_le_bytes());
            }
        }
        let mut starts = Vec::new();
        put_u32(&mut starts, nseg as u32);
        for o in &seg_offsets {
            put_u32(&mut starts, *o);
        }
        starts.resize(header_len, 0);
        starts.extend_from_slice(&pool);
        starts.resize(align(starts.len(), 8), 0);

        // Symbol strings, then the import table that refers to them.
        let mut symbols = vec![0u8];
        let mut name_offsets = Vec::new();
        for imp in &spec.imports {
            name_offsets.push(symbols.len() as u32);
            symbols.extend_from_slice(imp.name.as_bytes());
            symbols.push(0);
        }
        let mut imports = Vec::new();
        for (imp, name_off) in spec.imports.iter().zip(&name_offsets) {
            match spec.imports_format {
                1 | 2 => {
                    let word =
                        (imp.lib_ordinal & 0xFF) | (u32::from(imp.weak) << 8) | (name_off << 9);
                    put_u32(&mut imports, word);
                    if spec.imports_format == 2 {
                        put_u32(&mut imports, imp.addend as i32 as u32);
                    }
                }
                3 => {
                    let word = u64::from(imp.lib_ordinal & 0xFFFF)
                        | (u64::from(imp.weak) << 16)
                        | (u64::from(*name_off) << 32);
                    put_u64(&mut imports, word);
                    put_u64(&mut imports, imp.addend as u64);
                }
                other => panic!("unsupported imports_format {other} in the builder"),
            }
        }

        let imports_offset = starts_offset + starts.len();
        let symbols_offset = imports_offset + imports.len();
        let mut blob = Vec::new();
        put_u32(&mut blob, 0); // fixups_version
        put_u32(&mut blob, starts_offset as u32);
        put_u32(&mut blob, imports_offset as u32);
        put_u32(&mut blob, symbols_offset as u32);
        put_u32(&mut blob, spec.imports.len() as u32);
        put_u32(&mut blob, spec.imports_format);
        put_u32(&mut blob, 0); // symbols_format
        blob.resize(starts_offset, 0);
        blob.extend_from_slice(&starts);
        blob.extend_from_slice(&imports);
        blob.extend_from_slice(&symbols);
        blob.resize(align(blob.len(), 8), 0);
        blob
    }

    fn entry_lc(&self, entryoff: u64, unixthread: bool) -> Vec<u8> {
        if !unixthread {
            let mut p = Vec::new();
            put_u64(&mut p, entryoff);
            put_u64(&mut p, 0);
            return lc_bytes(lc::MAIN, &p);
        }
        let pc = self.base + entryoff;
        let mut p = Vec::new();
        if self.cputype == CPU_X86_64 {
            put_u32(&mut p, 4); // x86_THREAD_STATE64
            put_u32(&mut p, 42);
            let mut state = vec![0u8; 168];
            state[128..136].copy_from_slice(&pc.to_le_bytes());
            p.extend_from_slice(&state);
        } else {
            put_u32(&mut p, 6); // ARM_THREAD_STATE64
            put_u32(&mut p, 68);
            let mut state = vec![0u8; 272];
            state[256..264].copy_from_slice(&pc.to_le_bytes());
            p.extend_from_slice(&state);
        }
        lc_bytes(lc::UNIXTHREAD, &p)
    }

    /// The bytes of one load command at the given placement.
    fn lc(&self, which: &Lc, at: &Placement) -> Vec<u8> {
        let blob = |name: &str| at.blobs.get(name).copied().unwrap_or((0, 0));
        match which {
            Lc::PageZero => segment_lc("__PAGEZERO", 0, self.base, 0, 0, 0, 0, &[]),
            Lc::Text => segment_lc(
                "__TEXT",
                self.base,
                at.text_seg as u64,
                0,
                at.text_seg as u64,
                5,
                5,
                &[SectionSpec {
                    name: "__text",
                    segname: "__TEXT",
                    addr: self.base + at.text_off as u64,
                    size: self.text_size as u64,
                    offset: at.text_off as u32,
                    flags: 0x8000_0400,
                }],
            ),
            Lc::Data => {
                let mut sections = Vec::new();
                let mut off = at.data_off;
                for s in &at.data_sections {
                    sections.push(SectionSpec {
                        name: &s.name,
                        segname: &s.segname,
                        addr: self.base + off as u64,
                        size: s.content.len() as u64,
                        offset: off as u32,
                        flags: s.flags,
                    });
                    off += align(s.content.len(), 8);
                }
                segment_lc(
                    "__DATA",
                    self.base + at.data_off as u64,
                    at.data_seg as u64,
                    at.data_off as u64,
                    at.data_seg as u64,
                    3,
                    3,
                    &sections,
                )
            }
            Lc::LinkEdit => segment_lc(
                "__LINKEDIT",
                self.base + at.linkedit_off as u64,
                align(at.linkedit_size, self.page_usize()) as u64,
                at.linkedit_off as u64,
                at.linkedit_size as u64,
                1,
                1,
                &[],
            ),
            Lc::Symtab => {
                let (symoff, symsize) = blob("symtab");
                let (stroff, strsize) = blob("strtab");
                let mut p = Vec::new();
                put_u32(&mut p, symoff as u32);
                put_u32(&mut p, (symsize / 16) as u32);
                put_u32(&mut p, stroff as u32);
                put_u32(&mut p, strsize as u32);
                lc_bytes(lc::SYMTAB, &p)
            }
            Lc::Dysymtab => {
                let (ind, indsz) = blob("indirectsyms");
                let mut p = vec![0u8; 80 - 8];
                // iextdefsym/nextdefsym cover the symbols; the indirect table sits at +56.
                p[56 - 8..60 - 8].copy_from_slice(&(ind as u32).to_le_bytes());
                p[60 - 8..64 - 8].copy_from_slice(&((indsz / 4) as u32).to_le_bytes());
                lc_bytes(lc::DYSYMTAB, &p)
            }
            Lc::DyldInfoOnly => {
                let mut p = Vec::new();
                for name in ["rebase", "bind", "weak_bind", "lazy_bind", "export"] {
                    let (off, size) = blob(name);
                    put_u32(&mut p, off as u32);
                    put_u32(&mut p, size as u32);
                }
                lc_bytes(lc::DYLD_INFO_ONLY, &p)
            }
            Lc::ChainedFixups => {
                let (off, size) = blob("chained_fixups");
                linkedit_data_lc(lc::DYLD_CHAINED_FIXUPS, off, size)
            }
            Lc::ExportsTrie => {
                let (off, size) = blob("exports_trie");
                linkedit_data_lc(lc::DYLD_EXPORTS_TRIE, off, size)
            }
            Lc::LoadDylinker => {
                let mut p = Vec::new();
                put_u32(&mut p, 12);
                p.extend_from_slice(b"/usr/lib/dyld\0");
                lc_bytes(lc::LOAD_DYLINKER, &p)
            }
            Lc::Uuid => lc_bytes(lc::UUID, &(0u8..16).collect::<Vec<_>>()),
            Lc::BuildVersion => {
                let mut p = Vec::new();
                put_u32(&mut p, 1); // PLATFORM_MACOS
                put_u32(&mut p, 0x000B_0000);
                put_u32(&mut p, 0x000B_0000);
                put_u32(&mut p, 0); // ntools
                lc_bytes(lc::BUILD_VERSION, &p)
            }
            Lc::BuildVersionTools(count) => {
                let mut p = Vec::new();
                put_u32(&mut p, 1); // PLATFORM_MACOS
                put_u32(&mut p, 0x000B_0000);
                put_u32(&mut p, 0x000B_0000);
                put_u32(&mut p, *count);
                for _ in 0..*count {
                    put_u32(&mut p, 3); // TOOL_LD
                    put_u32(&mut p, 0x0407_0000);
                }
                lc_bytes(lc::BUILD_VERSION, &p)
            }
            Lc::SourceVersion => lc_bytes(lc::SOURCE_VERSION, &0u64.to_le_bytes()),
            Lc::Main => self.entry_lc(at.text_off as u64, false),
            Lc::UnixThread => self.entry_lc(at.text_off as u64, true),
            Lc::IdDylib(n) => dylib_lc(lc::ID_DYLIB, n),
            Lc::LoadDylib(n) => dylib_lc(lc::LOAD_DYLIB, n),
            Lc::LoadWeakDylib(n) => dylib_lc(lc::LOAD_WEAK_DYLIB, n),
            Lc::ReexportDylib(n) => dylib_lc(lc::REEXPORT_DYLIB, n),
            Lc::LoadUpwardDylib(n) => dylib_lc(lc::LOAD_UPWARD_DYLIB, n),
            Lc::FunctionStarts => {
                let (off, size) = blob("function_starts");
                linkedit_data_lc(lc::FUNCTION_STARTS, off, size)
            }
            Lc::DataInCode => {
                let (off, size) = blob("data_in_code");
                linkedit_data_lc(lc::DATA_IN_CODE, off, size)
            }
            Lc::SplitInfo => {
                let (off, size) = blob("split_info");
                linkedit_data_lc(lc::SEGMENT_SPLIT_INFO, off, size)
            }
            Lc::CodeSignature => {
                let (off, size) = blob("code_signature");
                linkedit_data_lc(lc::CODE_SIGNATURE, off, size)
            }
            Lc::LinkerOptHint => {
                let (off, size) = blob("linker_opt_hint");
                linkedit_data_lc(lc::LINKER_OPTIMIZATION_HINT, off, size)
            }
            Lc::DylibCodeSignDrs => {
                let (off, size) = blob("dylib_code_sign_drs");
                linkedit_data_lc(lc::DYLIB_CODE_SIGN_DRS, off, size)
            }
            Lc::AtomInfo => {
                let (off, size) = blob("atom_info");
                linkedit_data_lc(lc::ATOM_INFO, off, size)
            }
            Lc::FunctionVariants => {
                let (off, size) = blob("function_variants");
                linkedit_data_lc(lc::FUNCTION_VARIANTS, off, size)
            }
            Lc::FunctionVariantFixups => {
                let (off, size) = blob("function_variant_fixups");
                linkedit_data_lc(lc::FUNCTION_VARIANT_FIXUPS, off, size)
            }
        }
    }

    /// Lay the file out and return its bytes and the offsets of everything in it.
    pub fn build(&self) -> Built {
        let layout = self.layout();
        assert!(
            layout.text_off + self.text_size <= layout.text_seg,
            "__text does not fit in __TEXT"
        );

        // Place the blobs in __LINKEDIT, 8-byte aligned, in the order of linkedit_blobs.
        let blobs = self.linkedit_blobs(&layout);
        let mut blob_pos: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
        let mut content = Vec::new();
        for (name, bytes) in &blobs {
            content.resize(align(content.len(), 8), 0);
            blob_pos.insert(name, (layout.linkedit_off + content.len(), bytes.len()));
            content.extend_from_slice(bytes);
        }
        content.resize(align(content.len(), 8) + self.linkedit_pad, 0);

        let placement = Placement {
            text_off: layout.text_off,
            text_seg: layout.text_seg,
            data_off: layout.data_off,
            data_seg: layout.data_seg,
            data_sections: layout.data_sections.clone(),
            linkedit_off: layout.linkedit_off,
            linkedit_size: content.len(),
            blobs: blob_pos.clone(),
        };

        let mut lcs: Vec<Vec<u8>> = Vec::new();
        let mut lc_offsets = Vec::new();
        let mut pos = 32usize;
        for l in &self.order {
            let bytes = self.lc(l, &placement);
            lc_offsets.push(pos);
            pos += bytes.len();
            lcs.push(bytes);
        }
        assert_eq!(pos, layout.lc_end, "load command sizes depend on offsets");

        let total = layout.linkedit_off + content.len();
        let mut data = vec![0u8; total];
        data[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
        data[4..8].copy_from_slice(&self.cputype.to_le_bytes());
        let cpusub: u32 = if self.cputype == CPU_X86_64 { 3 } else { 0 };
        data[8..12].copy_from_slice(&cpusub.to_le_bytes());
        data[12..16].copy_from_slice(&self.filetype.to_le_bytes());
        data[16..20].copy_from_slice(&(lcs.len() as u32).to_le_bytes());
        data[20..24].copy_from_slice(&((layout.lc_end - 32) as u32).to_le_bytes());
        data[24..28].copy_from_slice(&self.flags.to_le_bytes());
        for (bytes, at) in lcs.iter().zip(&lc_offsets) {
            data[*at..*at + bytes.len()].copy_from_slice(bytes);
        }

        // __text
        let text = self.text.clone().unwrap_or_else(|| {
            if self.cputype == CPU_X86_64 {
                let mut t = vec![0x90u8; self.text_size];
                if let Some(last) = t.last_mut() {
                    *last = 0xC3;
                }
                t
            } else {
                let mut t = Vec::new();
                for _ in 0..self.text_size / 4 {
                    t.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
                }
                let n = t.len();
                if n >= 4 {
                    t[n - 4..].copy_from_slice(&0xD65F_03C0u32.to_le_bytes());
                }
                t
            }
        });
        data[layout.text_off..layout.text_off + text.len().min(self.text_size)]
            .copy_from_slice(&text[..text.len().min(self.text_size)]);

        // __DATA sections
        let mut data_section_offsets = Vec::new();
        let mut off = layout.data_off;
        for s in &layout.data_sections {
            data_section_offsets.push(off);
            data[off..off + s.content.len()].copy_from_slice(&s.content);
            off += align(s.content.len(), 8);
        }

        // __LINKEDIT
        data[layout.linkedit_off..].copy_from_slice(&content);
        for (name, bytes) in &blobs {
            let (o, _) = blob_pos[name];
            data[o..o + bytes.len()].copy_from_slice(bytes);
        }
        // Everything after the last blob is a recognisable filler, so a test can tell
        // whether padding was kept.
        let blobs_end = blobs
            .last()
            .map_or(0, |(n, b)| blob_pos[n].0 - layout.linkedit_off + b.len());
        for b in &mut data[layout.linkedit_off + align(blobs_end, 8)..] {
            *b = 0xEE;
        }

        Built {
            bytes: data,
            text_off: layout.text_off,
            text_size: self.text_size,
            lc_end: layout.lc_end,
            linkedit_off: layout.linkedit_off,
            linkedit_size: content.len(),
            page: self.page_usize(),
            base: self.base,
            lc_offsets,
            order: self.order.clone(),
            blobs: blob_pos,
            data_off: layout.data_off,
            data_section_offsets,
        }
    }
}

struct Layout {
    lc_end: usize,
    text_off: usize,
    text_seg: usize,
    data_off: usize,
    data_seg: usize,
    data_sections: Vec<DataSection>,
    linkedit_off: usize,
}

struct Placement {
    text_off: usize,
    text_seg: usize,
    data_off: usize,
    data_seg: usize,
    data_sections: Vec<DataSection>,
    linkedit_off: usize,
    linkedit_size: usize,
    blobs: BTreeMap<&'static str, (usize, usize)>,
}

impl Placement {
    /// Placeholder offsets, to measure the size of the load commands.
    fn dummy(b: &MachoBuilder) -> Self {
        Placement {
            text_off: 0x1000,
            text_seg: b.page_usize(),
            data_off: b.page_usize(),
            data_seg: b.page_usize(),
            data_sections: if b.data_sections.is_empty() {
                vec![DataSection {
                    name: "__data".into(),
                    segname: "__DATA".into(),
                    flags: 0,
                    content: vec![0; 16],
                }]
            } else {
                b.data_sections.clone()
            },
            linkedit_off: b.page_usize(),
            linkedit_size: 0x100,
            blobs: BTreeMap::new(),
        }
    }
}

impl Built {
    pub fn text_va(&self) -> u64 {
        self.base + self.text_off as u64
    }

    /// File offset of the first load command with this command number.
    pub fn lc_at(&self, which: &Lc) -> Option<usize> {
        self.order
            .iter()
            .position(|l| l == which)
            .map(|i| self.lc_offsets[i])
    }

    /// The bytes of a `__LINKEDIT` blob as built.
    pub fn blob_bytes(&self, name: &str) -> Vec<u8> {
        let (off, size) = self.blobs[name];
        self.bytes[off..off + size].to_vec()
    }
}

// ---------------------------------------------------------------------------------------
// Inspector
// ---------------------------------------------------------------------------------------

/// A load command found in a file.
#[derive(Clone, Debug)]
pub struct ParsedLc {
    pub cmd: u32,
    pub off: usize,
    pub size: usize,
}

/// A section of a segment.
#[derive(Clone, Debug)]
pub struct ParsedSection {
    pub name: String,
    pub segname: String,
    pub addr: u64,
    pub size: u64,
    pub offset: u32,
    pub flags: u32,
}

/// A segment load command.
#[derive(Clone, Debug)]
pub struct ParsedSegment {
    pub name: String,
    pub lc_off: usize,
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
    pub maxprot: u32,
    pub initprot: u32,
    pub sections: Vec<ParsedSection>,
}

/// The header and load commands of a Mach-O file, read back tolerantly.
#[derive(Clone, Debug)]
pub struct Parsed {
    pub cputype: u32,
    pub filetype: u32,
    pub ncmds: u32,
    pub sizeofcmds: u32,
    pub lcs: Vec<ParsedLc>,
    pub segments: Vec<ParsedSegment>,
    /// Where the walk of `ncmds` commands ended.
    pub walk_end: usize,
}

pub fn rd_u32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(d[off..off + 4].try_into().unwrap())
}

pub fn rd_u64(d: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(d[off..off + 8].try_into().unwrap())
}

fn rd_name(d: &[u8], off: usize) -> String {
    let raw = &d[off..off + 16];
    let end = raw.iter().position(|&b| b == 0).unwrap_or(16);
    String::from_utf8_lossy(&raw[..end]).into_owned()
}

impl Parsed {
    /// Read the load commands. Fails if the walk leaves the file or a command is too small.
    pub fn parse(d: &[u8]) -> Result<Parsed, String> {
        if d.len() < 32 {
            return Err("shorter than a mach_header_64".into());
        }
        if rd_u32(d, 0) != 0xFEED_FACF {
            return Err(format!("bad magic 0x{:08x}", rd_u32(d, 0)));
        }
        let ncmds = rd_u32(d, 16);
        let sizeofcmds = rd_u32(d, 20);
        let mut lcs = Vec::new();
        let mut segments = Vec::new();
        let mut pos = 32usize;
        for i in 0..ncmds {
            if pos + 8 > d.len() {
                return Err(format!("load command {i} starts past the end of the file"));
            }
            let cmd = rd_u32(d, pos);
            let size = rd_u32(d, pos + 4) as usize;
            if size < 8 || pos + size > d.len() {
                return Err(format!("load command {i} (0x{cmd:x}) has bad size {size}"));
            }
            if cmd == lc::SEGMENT_64 {
                if size < 72 {
                    return Err(format!("segment command {i} is only {size} bytes"));
                }
                let nsects = rd_u32(d, pos + 64) as usize;
                if 72 + nsects * 80 > size {
                    return Err(format!(
                        "segment command {i} has {nsects} sections in {size} bytes"
                    ));
                }
                let mut sections = Vec::new();
                for s in 0..nsects {
                    let so = pos + 72 + s * 80;
                    sections.push(ParsedSection {
                        name: rd_name(d, so),
                        segname: rd_name(d, so + 16),
                        addr: rd_u64(d, so + 32),
                        size: rd_u64(d, so + 40),
                        offset: rd_u32(d, so + 48),
                        flags: rd_u32(d, so + 64),
                    });
                }
                segments.push(ParsedSegment {
                    name: rd_name(d, pos + 8),
                    lc_off: pos,
                    vmaddr: rd_u64(d, pos + 24),
                    vmsize: rd_u64(d, pos + 32),
                    fileoff: rd_u64(d, pos + 40),
                    filesize: rd_u64(d, pos + 48),
                    maxprot: rd_u32(d, pos + 56),
                    initprot: rd_u32(d, pos + 60),
                    sections,
                });
            }
            lcs.push(ParsedLc {
                cmd,
                off: pos,
                size,
            });
            pos += size;
        }
        Ok(Parsed {
            cputype: rd_u32(d, 4),
            filetype: rd_u32(d, 12),
            ncmds,
            sizeofcmds,
            lcs,
            segments,
            walk_end: pos,
        })
    }

    pub fn find(&self, cmd: u32) -> Vec<&ParsedLc> {
        self.lcs.iter().filter(|l| l.cmd == cmd).collect()
    }

    pub fn has(&self, cmd: u32) -> bool {
        self.lcs.iter().any(|l| l.cmd == cmd)
    }

    pub fn segment(&self, name: &str) -> Option<&ParsedSegment> {
        self.segments.iter().find(|s| s.name == name)
    }

    /// `(dataoff, datasize)` of a `linkedit_data_command`.
    pub fn linkedit_data(&self, d: &[u8], cmd: u32) -> Option<(usize, usize)> {
        let l = self.find(cmd).into_iter().next()?;
        Some((
            rd_u32(d, l.off + 8) as usize,
            rd_u32(d, l.off + 12) as usize,
        ))
    }

    /// Command numbers in file order.
    pub fn cmds(&self) -> Vec<u32> {
        self.lcs.iter().map(|l| l.cmd).collect()
    }

    /// The bytes and address of the first section file offset that is not zero.
    pub fn first_section_offset(&self) -> Option<u64> {
        self.segments
            .iter()
            .flat_map(|s| s.sections.iter())
            .filter(|s| s.offset != 0)
            .map(|s| u64::from(s.offset))
            .min()
    }
}

/// The offsets of `(symoff, stroff)` in `LC_SYMTAB`.
pub fn symtab_offsets(d: &[u8], p: &Parsed) -> Option<(usize, usize)> {
    let l = p.find(lc::SYMTAB).into_iter().next()?;
    Some((
        rd_u32(d, l.off + 8) as usize,
        rd_u32(d, l.off + 16) as usize,
    ))
}

/// The file offsets in `LC_DYLD_INFO_ONLY` that are not zero, as (field name, offset, size).
pub fn dyld_info_blobs(d: &[u8], p: &Parsed) -> Vec<(&'static str, usize, usize)> {
    let Some(l) = p.find(lc::DYLD_INFO_ONLY).into_iter().next() else {
        return Vec::new();
    };
    ["rebase", "bind", "weak_bind", "lazy_bind", "export"]
        .iter()
        .enumerate()
        .map(|(i, n)| {
            (
                *n,
                rd_u32(d, l.off + 8 + i * 8) as usize,
                rd_u32(d, l.off + 12 + i * 8) as usize,
            )
        })
        .collect()
}

/// A chained-fixups blob read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedFixups {
    pub seg_count: u32,
    pub imports_format: u32,
    pub imports: Vec<FixupImport>,
    pub pointer_formats: Vec<Option<u16>>,
}

/// Parse the blob at `off..off+size`.
pub fn parse_chained_fixups(d: &[u8], off: usize, size: usize) -> Result<ParsedFixups, String> {
    let blob = d
        .get(off..off.checked_add(size).ok_or("fixups range overflows")?)
        .ok_or("fixups blob is outside the file")?;
    if blob.len() < 28 {
        return Err("fixups blob is shorter than its header".into());
    }
    let starts = rd_u32(blob, 4) as usize;
    let imports_off = rd_u32(blob, 8) as usize;
    let symbols_off = rd_u32(blob, 12) as usize;
    let count = rd_u32(blob, 16) as usize;
    let format = rd_u32(blob, 20);
    let seg_count = rd_u32(blob, starts);
    let mut pointer_formats = Vec::new();
    for i in 0..seg_count as usize {
        let o = rd_u32(blob, starts + 4 + i * 4) as usize;
        pointer_formats.push(if o == 0 {
            None
        } else {
            Some(u16::from_le_bytes(
                blob[starts + o + 6..starts + o + 8].try_into().unwrap(),
            ))
        });
    }
    let stride = match format {
        1 => 4,
        2 => 8,
        3 => 16,
        other => return Err(format!("imports_format {other}")),
    };
    let name_at = |name_off: usize| -> String {
        let s = &blob[symbols_off + name_off..];
        String::from_utf8_lossy(&s[..s.iter().position(|&b| b == 0).unwrap_or(s.len())])
            .into_owned()
    };
    let mut imports = Vec::new();
    for i in 0..count {
        let o = imports_off + i * stride;
        if o + stride > blob.len() {
            return Err(format!("import {i} is outside the blob"));
        }
        let imp = match format {
            1 | 2 => {
                let w = rd_u32(blob, o);
                FixupImport {
                    lib_ordinal: w & 0xFF,
                    weak: (w >> 8) & 1 == 1,
                    name: name_at((w >> 9) as usize),
                    addend: if format == 2 {
                        i64::from(rd_u32(blob, o + 4) as i32)
                    } else {
                        0
                    },
                }
            }
            _ => {
                let w = rd_u64(blob, o);
                FixupImport {
                    lib_ordinal: (w & 0xFFFF) as u32,
                    weak: (w >> 16) & 1 == 1,
                    name: name_at((w >> 32) as usize),
                    addend: rd_u64(blob, o + 8) as i64,
                }
            }
        };
        imports.push(imp);
    }
    Ok(ParsedFixups {
        seg_count,
        imports_format: format,
        imports,
        pointer_formats,
    })
}

/// What a fixup of a chain makes of its slot when dyld applies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixupTarget {
    /// A rebase: a pointer to this address of the image as linked (dyld adds the slide).
    /// A `high8` of the fixup is in its top byte.
    Rebase(u64),
    /// An authenticated rebase (arm64e): a pointer to `va`, signed as the other fields say.
    AuthRebase {
        va: u64,
        diversity: u16,
        addr_div: bool,
        key: u8,
    },
    /// A bind: the address of the import with this ordinal, plus `addend`.
    Bind { ordinal: u32, addend: u32 },
    /// An authenticated bind (arm64e).
    AuthBind {
        ordinal: u32,
        diversity: u16,
        addr_div: bool,
        key: u8,
    },
}

/// One fixup found by walking the chains of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainedFixup {
    /// Address of the 8-byte slot in the image as linked, and where it is in the file.
    pub va: u64,
    pub file_off: usize,
    /// The slot as stored.
    pub raw: u64,
    pub target: FixupTarget,
}

/// The per-segment record (`dyld_chained_starts_in_segment`) of segment `index` in the
/// chained-fixups blob `blob`, or `None` if the segment has no fixups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentStarts {
    pub size: u32,
    pub page_size: u16,
    pub pointer_format: u16,
    pub segment_offset: u64,
    pub max_valid_pointer: u32,
    pub page_starts: Vec<u16>,
}

fn get_u16(d: &[u8], off: usize) -> Result<u16, String> {
    off.checked_add(2)
        .and_then(|end| d.get(off..end))
        .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| format!("offset {off} is outside the {}-byte fixups blob", d.len()))
}

fn get_u32(d: &[u8], off: usize) -> Result<u32, String> {
    off.checked_add(4)
        .and_then(|end| d.get(off..end))
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| format!("offset {off} is outside the {}-byte fixups blob", d.len()))
}

fn get_u64(d: &[u8], off: usize) -> Result<u64, String> {
    off.checked_add(8)
        .and_then(|end| d.get(off..end))
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| format!("offset {off} is outside the {} bytes", d.len()))
}

/// The per-segment records of a chained-fixups blob, one entry per segment the blob
/// describes (`None`: no fixups in that segment).
pub fn chained_segment_starts(blob: &[u8]) -> Result<Vec<Option<SegmentStarts>>, String> {
    let starts = get_u32(blob, 4)? as usize;
    let seg_count = get_u32(blob, starts)? as usize;
    let mut out = Vec::new();
    for i in 0..seg_count {
        let rel = get_u32(blob, starts + 4 + i * 4)? as usize;
        if rel == 0 {
            out.push(None);
            continue;
        }
        let at = starts + rel;
        let page_count = usize::from(get_u16(blob, at + 20)?);
        let mut page_starts = Vec::with_capacity(page_count);
        for page in 0..page_count {
            page_starts.push(get_u16(blob, at + 22 + page * 2)?);
        }
        out.push(Some(SegmentStarts {
            size: get_u32(blob, at)?,
            page_size: get_u16(blob, at + 4)?,
            pointer_format: get_u16(blob, at + 6)?,
            segment_offset: get_u64(blob, at + 8)?,
            max_valid_pointer: get_u32(blob, at + 16)?,
            page_starts,
        }));
    }
    Ok(out)
}

/// What the fixup `raw` of pointer format `format` resolves to, and the distance in bytes
/// to the next fixup of its chain (0: it is the last).
fn decode_fixup(raw: u64, format: u16, image_base: u64) -> Result<(FixupTarget, u64), String> {
    let (stride, next_bits) = ptr_format::stride_and_next_bits(format)
        .ok_or_else(|| format!("pointer format {format} is not one the inspector reads"))?;
    let next = ((raw >> 51) & ((1 << next_bits) - 1)) * stride;
    let bits = |shift: u32, width: u32| (raw >> shift) & ((1u64 << width) - 1);
    let relative = matches!(
        format,
        ptr_format::PTR_64_OFFSET | ptr_format::ARM64E_USERLAND | ptr_format::ARM64E_USERLAND24
    );
    // dyld: the unpacked target (high8 in the top byte) plus the slide, or plus the address
    // of the header for the formats that store an offset.
    let rebase = |target: u64, high8: u64| -> u64 {
        let unpacked = target | (high8 << 56);
        if relative {
            image_base.wrapping_add(unpacked)
        } else {
            unpacked
        }
    };
    let target = if ptr_format::is_arm64e(format) {
        let (auth, bind) = (bits(63, 1) == 1, bits(62, 1) == 1);
        let ordinal_bits = if format == ptr_format::ARM64E_USERLAND24 {
            24
        } else {
            16
        };
        let (diversity, addr_div, key) = (bits(32, 16) as u16, bits(48, 1) == 1, bits(49, 2) as u8);
        match (auth, bind) {
            (false, false) => FixupTarget::Rebase(rebase(bits(0, 43), bits(43, 8))),
            (false, true) => FixupTarget::Bind {
                ordinal: bits(0, ordinal_bits) as u32,
                addend: bits(32, 19) as u32,
            },
            // An authenticated rebase is an offset from the header in every arm64e format.
            (true, false) => FixupTarget::AuthRebase {
                va: image_base.wrapping_add(bits(0, 32)),
                diversity,
                addr_div,
                key,
            },
            (true, true) => FixupTarget::AuthBind {
                ordinal: bits(0, ordinal_bits) as u32,
                diversity,
                addr_div,
                key,
            },
        }
    } else if bits(63, 1) == 1 {
        FixupTarget::Bind {
            ordinal: bits(0, 24) as u32,
            addend: bits(24, 8) as u32,
        }
    } else {
        FixupTarget::Rebase(rebase(bits(0, 36), bits(36, 8)))
    };
    Ok((target, next))
}

/// Walk every fixup chain of a file the way dyld does: for each segment the blob has a
/// record for, for each of its pages, from the page's start along the `next` fields. The
/// pages are found through the record's `segment_offset`, as dyld finds them. Fails on
/// anything dyld could not follow (a chain that leaves its page or the file, a pointer
/// format it does not know).
pub fn walk_chained_fixups(d: &[u8]) -> Result<Vec<ChainedFixup>, String> {
    let p = Parsed::parse(d)?;
    let Some((off, size)) = p.linkedit_data(d, lc::DYLD_CHAINED_FIXUPS) else {
        return Ok(Vec::new());
    };
    let blob = off
        .checked_add(size)
        .and_then(|end| d.get(off..end))
        .ok_or("the fixups blob is outside the file")?;
    let image_base = p.segment("__TEXT").ok_or("no __TEXT segment")?.vmaddr;

    let mut out = Vec::new();
    for (index, starts) in chained_segment_starts(blob)?.into_iter().enumerate() {
        let Some(starts) = starts else { continue };
        let page_size = u64::from(starts.page_size);
        for (page, &start) in starts.page_starts.iter().enumerate() {
            if start == 0xFFFF {
                continue;
            }
            if u64::from(start) >= page_size {
                return Err(format!(
                    "segment #{index}: page {page} starts its chain at 0x{start:x}, outside the page"
                ));
            }
            let page_va = image_base
                .wrapping_add(starts.segment_offset)
                .wrapping_add(page as u64 * page_size);
            let mut at = u64::from(start);
            loop {
                if at + 8 > page_size {
                    return Err(format!(
                        "segment #{index}: the chain of page {page} leaves the page at 0x{at:x}"
                    ));
                }
                let va = page_va.wrapping_add(at);
                // The slot has to be in the file: in a segment, within its file contents.
                let file_off = p
                    .segments
                    .iter()
                    .find(|s| {
                        va >= s.vmaddr
                            && (va - s.vmaddr)
                                .checked_add(8)
                                .is_some_and(|end| end <= s.filesize)
                    })
                    .map(|s| s.fileoff.saturating_add(va - s.vmaddr) as usize)
                    .ok_or_else(|| {
                        format!(
                            "segment #{index}: the fixup at 0x{va:x} is not in the file contents of any segment"
                        )
                    })?;
                let raw = get_u64(d, file_off)?;
                let (target, next) = decode_fixup(raw, starts.pointer_format, image_base)
                    .map_err(|e| format!("segment #{index}: {e}"))?;
                out.push(ChainedFixup {
                    va,
                    file_off,
                    raw,
                    target,
                });
                if next == 0 {
                    break;
                }
                // A pointer is 8 bytes; dyld overwrites all of them when it applies a
                // fixup, so a second fixup inside them is lost.
                if next < 8 {
                    return Err(format!(
                        "segment #{index}: the fixup at 0x{va:x} overlaps the next one, {next} bytes on"
                    ));
                }
                at += next;
            }
        }
    }
    Ok(out)
}

/// The invariants a loader relies on, checked on a (rewritten) file. Returns every
/// violation found, or an empty list.
pub fn check_structure(d: &[u8]) -> Vec<String> {
    let mut bad = Vec::new();
    let p = match Parsed::parse(d) {
        Ok(p) => p,
        Err(e) => return vec![e],
    };

    if p.walk_end != 32 + p.sizeofcmds as usize {
        bad.push(format!(
            "ncmds={} walk ends at {} but 32 + sizeofcmds = {}",
            p.ncmds,
            p.walk_end,
            32 + u64::from(p.sizeofcmds)
        ));
    }
    for l in &p.lcs {
        if l.size % 8 != 0 {
            bad.push(format!(
                "load command 0x{:x} at {} has size {}",
                l.cmd, l.off, l.size
            ));
        }
    }

    // The load commands must stay clear of the first section's contents.
    if let Some(first) = p.first_section_offset()
        && (p.walk_end as u64) > first
    {
        bad.push(format!(
            "load commands end at {} but the first section starts at {}",
            p.walk_end, first
        ));
    }
    // A file without a signature gets one before it is run (Apple's processors run nothing
    // that is not signed), and the command of a signature goes behind the others: there
    // has to be room for it too.
    if let Some(first) = p.first_section_offset()
        && !p.has(lc::CODE_SIGNATURE)
        && (p.walk_end as u64) <= first
        && first - (p.walk_end as u64) < 16
    {
        bad.push(format!(
            "no room for the command of a signature: {} bytes between the load commands \
             and the first section",
            first - p.walk_end as u64
        ));
    }

    // Segments: inside the file, in the file in order, not overlapping in memory.
    for s in &p.segments {
        if s.filesize > 0 && s.fileoff.saturating_add(s.filesize) > d.len() as u64 {
            bad.push(format!(
                "segment {} file range 0x{:x}+0x{:x} is outside the file ({} bytes)",
                s.name,
                s.fileoff,
                s.filesize,
                d.len()
            ));
        }
        if s.filesize > s.vmsize {
            bad.push(format!(
                "segment {} filesize 0x{:x} > vmsize 0x{:x}",
                s.name, s.filesize, s.vmsize
            ));
        }
        for sec in &s.sections {
            if sec.offset != 0
                && (u64::from(sec.offset) < s.fileoff
                    || u64::from(sec.offset).saturating_add(sec.size)
                        > s.fileoff.saturating_add(s.filesize))
            {
                bad.push(format!(
                    "section {},{} (offset 0x{:x} size 0x{:x}) is outside segment {}",
                    sec.segname, sec.name, sec.offset, sec.size, s.name
                ));
            }
        }
    }
    let mut by_va: Vec<&ParsedSegment> = p.segments.iter().collect();
    by_va.sort_by_key(|s| s.vmaddr);
    for w in by_va.windows(2) {
        if w[0].vmaddr.saturating_add(w[0].vmsize) > w[1].vmaddr {
            bad.push(format!(
                "segments {} and {} overlap in memory",
                w[0].name, w[1].name
            ));
        }
    }
    let mut by_off: Vec<&ParsedSegment> = p.segments.iter().filter(|s| s.filesize > 0).collect();
    by_off.sort_by_key(|s| s.fileoff);
    for w in by_off.windows(2) {
        if w[0].fileoff.saturating_add(w[0].filesize) > w[1].fileoff {
            bad.push(format!(
                "segments {} and {} overlap in the file",
                w[0].name, w[1].name
            ));
        }
    }

    // __LINKEDIT is last in memory and in the file, and holds every blob that points into it.
    if let Some(le) = p.segment("__LINKEDIT") {
        if p.segments.iter().any(|s| s.vmaddr > le.vmaddr) {
            bad.push("__LINKEDIT is not the last segment in memory".into());
        }
        if p.segments
            .iter()
            .any(|s| s.filesize > 0 && s.fileoff > le.fileoff)
        {
            bad.push("__LINKEDIT is not the last segment in the file".into());
        }
        if le.fileoff.saturating_add(le.filesize) != d.len() as u64 {
            bad.push(format!(
                "__LINKEDIT ends at {} but the file is {} bytes",
                le.fileoff.saturating_add(le.filesize),
                d.len()
            ));
        }
        let inside = |what: &str, off: usize, size: usize, bad: &mut Vec<String>| {
            if size == 0 {
                return;
            }
            if (off as u64) < le.fileoff
                || (off as u64).saturating_add(size as u64) > le.fileoff.saturating_add(le.filesize)
            {
                bad.push(format!(
                    "{what}: 0x{off:x}+0x{size:x} is outside __LINKEDIT (0x{:x}+0x{:x})",
                    le.fileoff, le.filesize
                ));
            }
        };
        for cmd in lc::LINKEDIT_DATA {
            if let Some((off, size)) = p.linkedit_data(d, cmd) {
                inside(&format!("load command 0x{cmd:x}"), off, size, &mut bad);
            }
        }
        for (name, off, size) in dyld_info_blobs(d, &p) {
            if off != 0 {
                inside(&format!("dyld info {name}"), off, size, &mut bad);
            }
        }
        if let Some(l) = p.find(lc::SYMTAB).into_iter().next() {
            let (symoff, nsyms, stroff, strsize) = (
                rd_u32(d, l.off + 8) as usize,
                rd_u32(d, l.off + 12) as usize,
                rd_u32(d, l.off + 16) as usize,
                rd_u32(d, l.off + 20) as usize,
            );
            inside("symbol table", symoff, nsyms * 16, &mut bad);
            inside("string table", stroff, strsize, &mut bad);
        }
        if let Some(l) = p.find(lc::DYSYMTAB).into_iter().next() {
            let (ind, n) = (
                rd_u32(d, l.off + 56) as usize,
                rd_u32(d, l.off + 60) as usize,
            );
            if n > 0 {
                inside("indirect symbol table", ind, n * 4, &mut bad);
            }
        }
    }

    // Chained fixups describe every segment.
    if let Some((off, size)) = p.linkedit_data(d, lc::DYLD_CHAINED_FIXUPS) {
        match parse_chained_fixups(d, off, size) {
            Ok(f) => {
                if f.seg_count as usize != p.segments.len() {
                    bad.push(format!(
                        "chained fixups describe {} segments but the file has {}",
                        f.seg_count,
                        p.segments.len()
                    ));
                }
            }
            Err(e) => bad.push(format!("chained fixups: {e}")),
        }
    }

    // The entry point lies in an executable segment.
    let in_exec = |va: u64| {
        p.segments.iter().any(|s| {
            s.initprot & 4 != 0 && va >= s.vmaddr && va < s.vmaddr.saturating_add(s.vmsize)
        })
    };
    if let Some(m) = p.find(lc::MAIN).into_iter().next()
        && let Some(text) = p.segment("__TEXT")
    {
        let entry = text.vmaddr + rd_u64(d, m.off + 8);
        if !in_exec(entry) {
            bad.push(format!(
                "LC_MAIN entry 0x{entry:x} is not in an executable segment"
            ));
        }
    }
    if let Some(t) = p.find(lc::UNIXTHREAD).into_iter().next() {
        let pc_off = if p.cputype == CPU_X86_64 { 144 } else { 272 };
        let pc = rd_u64(d, t.off + pc_off);
        if !in_exec(pc) {
            bad.push(format!(
                "LC_UNIXTHREAD pc 0x{pc:x} is not in an executable segment"
            ));
        }
    }

    bad
}

/// The bytes of the segment `name` in file order, and its virtual address.
pub fn segment_bytes<'a>(d: &'a [u8], p: &Parsed, name: &str) -> Option<(u64, &'a [u8])> {
    let s = p.segment(name)?;
    let start = s.fileoff as usize;
    Some((s.vmaddr, d.get(start..start + s.filesize as usize)?))
}

/// Run `llvm-mc --disassemble` over `code` and return its output, or `None` when the tool
/// is not installed. `triple` is `x86_64-apple-macos` or `arm64-apple-macos`.
pub fn llvm_disassemble(triple: &str, code: &[u8]) -> Option<String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("llvm-mc")
        .args(["--disassemble", "-triple", triple])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let hex: String = code.iter().map(|b| format!("0x{b:02x} ")).collect();
    child.stdin.take()?.write_all(hex.as_bytes()).ok()?;
    let out = child.wait_with_output().ok()?;
    Some(format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    ))
}

// ---------------------------------------------------------------------------------------
// Fat (universal) containers
// ---------------------------------------------------------------------------------------

/// One slice to put in a fat file.
#[derive(Clone, Debug)]
pub struct FatSliceSpec {
    pub cputype: u32,
    pub cpusubtype: u32,
    /// log2 of the alignment of the slice's offset.
    pub align: u32,
    pub data: Vec<u8>,
}

impl FatSliceSpec {
    pub fn new(cputype: u32, cpusubtype: u32, align: u32, data: Vec<u8>) -> Self {
        FatSliceSpec {
            cputype,
            cpusubtype,
            align,
            data,
        }
    }
}

/// Lay slices out in a fat container (`CAFEBABE`, or `CAFEBABF` when `fat64`).
pub fn build_fat(slices: &[FatSliceSpec], fat64: bool) -> Vec<u8> {
    let entry = if fat64 { 32 } else { 20 };
    let mut out = Vec::new();
    let magic: u32 = if fat64 { 0xCAFE_BABF } else { 0xCAFE_BABE };
    out.extend_from_slice(&magic.to_be_bytes());
    out.extend_from_slice(&(slices.len() as u32).to_be_bytes());
    let mut offsets = Vec::new();
    let mut cur = 8 + slices.len() * entry;
    for s in slices {
        cur = align(cur, 1usize << s.align);
        offsets.push(cur);
        cur += s.data.len();
    }
    for (s, off) in slices.iter().zip(&offsets) {
        out.extend_from_slice(&s.cputype.to_be_bytes());
        out.extend_from_slice(&s.cpusubtype.to_be_bytes());
        if fat64 {
            out.extend_from_slice(&(*off as u64).to_be_bytes());
            out.extend_from_slice(&(s.data.len() as u64).to_be_bytes());
            out.extend_from_slice(&s.align.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
        } else {
            out.extend_from_slice(&(*off as u32).to_be_bytes());
            out.extend_from_slice(&(s.data.len() as u32).to_be_bytes());
            out.extend_from_slice(&s.align.to_be_bytes());
        }
    }
    for (s, off) in slices.iter().zip(&offsets) {
        out.resize(*off, 0);
        out.extend_from_slice(&s.data);
    }
    out
}

/// A fat header entry as read back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FatEntry {
    pub cputype: u32,
    pub cpusubtype: u32,
    pub offset: usize,
    pub size: usize,
    pub align: u32,
}

/// Read the entries of a fat container (32-bit or 64-bit), or `None` if it is not one.
pub fn parse_fat(d: &[u8]) -> Option<Vec<FatEntry>> {
    let be32 =
        |o: usize| -> Option<u32> { Some(u32::from_be_bytes(d.get(o..o + 4)?.try_into().ok()?)) };
    let be64 =
        |o: usize| -> Option<u64> { Some(u64::from_be_bytes(d.get(o..o + 8)?.try_into().ok()?)) };
    let fat64 = match be32(0)? {
        0xCAFE_BABE => false,
        0xCAFE_BABF => true,
        _ => return None,
    };
    let n = be32(4)? as usize;
    let mut out = Vec::new();
    for i in 0..n {
        let o = 8 + i * if fat64 { 32 } else { 20 };
        out.push(if fat64 {
            FatEntry {
                cputype: be32(o)?,
                cpusubtype: be32(o + 4)?,
                offset: be64(o + 8)? as usize,
                size: be64(o + 16)? as usize,
                align: be32(o + 24)?,
            }
        } else {
            FatEntry {
                cputype: be32(o)?,
                cpusubtype: be32(o + 4)?,
                offset: be32(o + 8)? as usize,
                size: be32(o + 12)? as usize,
                align: be32(o + 16)?,
            }
        });
    }
    Some(out)
}
