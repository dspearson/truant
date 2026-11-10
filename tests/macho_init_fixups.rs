//! `__mod_init_func` of a dylib whose pointers are chained fixups (`LC_DYLD_CHAINED_FIXUPS`).
//!
//! A rewrite runs its init code in a dylib by pointing the first entry of `__mod_init_func`
//! at it; the init code then hands over to the initialiser that entry named. With chained
//! fixups an entry is not an address but a fixup: a rebase in the pointer format of its
//! segment, which also holds the distance to the next fixup of its page (and, for arm64e,
//! how the pointer is signed). Reading it as an address hands the init code a wrong
//! initialiser; writing an address over it ends the chain of the page there, so that dyld
//! never relocates the fixups behind it.
//!
//! Static-only (no Darwin loader here): synthetic dylibs go through `truant::rewrite`, and
//! the chains of the result are walked the way dyld walks them (`walk_chained_fixups` in
//! `tests/common/macho_builder.rs`).

mod common;

use common::*;
use truant::macho::MachOContext;
use truant::rewrite;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arch {
    X86_64,
    Arm64,
}

/// How the pointers of a fixture's data segment are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pointers {
    /// Addresses; the file has no chained fixups.
    Plain,
    /// Chained fixups in this pointer format.
    Chained(u16),
    /// The same, with the initialisers as authenticated rebases (arm64e formats).
    ChainedAuth(u16),
}

impl Pointers {
    fn format(self) -> Option<u16> {
        match self {
            Pointers::Plain => None,
            Pointers::Chained(f) | Pointers::ChainedAuth(f) => Some(f),
        }
    }
}

/// How each of the three initialisers is signed in the `ChainedAuth` fixtures: all
/// different, so that a mix-up shows.
const SIGNING: [(u16, bool, u8); 3] = [(0xBEEF, true, 2), (0x1234, false, 1), (0, false, 0)];

/// A value that is not a fixup, in a slot between fixups.
const NOT_A_POINTER: u64 = 0x1122_3344_5566_7788;

/// Index of the first `__mod_init_func` slot among the slots of the data segment.
const FIRST_INIT_SLOT: usize = 2;

/// A dylib with three initialisers. Its data segment is eight pointer-sized slots on one
/// page: two in `__const` in front of `__mod_init_func`, three behind it in `__data`.
struct Fixture {
    built: Built,
    /// The initialisers that `__mod_init_func` names, in order.
    inits: [u64; 3],
    /// The slots of the data segment as built (chained fixtures).
    slots: Vec<Slot>,
    /// Address of the first entry of `__mod_init_func`.
    init_section_va: u64,
}

impl Fixture {
    /// File offset of slot `index` of the data segment.
    fn slot_off(&self, index: usize) -> usize {
        self.built.data_off + index * 8
    }
}

/// The three sections of the data segment, holding `bytes`.
fn data_sections(bytes: &[u8]) -> Vec<DataSection> {
    let section = |name: &str, flags: u32, range: std::ops::Range<usize>| DataSection {
        name: name.into(),
        segname: "__DATA".into(),
        flags,
        content: bytes[range.start * 8..range.end * 8].to_vec(),
    };
    vec![
        section("__const", 0, 0..2),
        // S_MOD_INIT_FUNC_POINTERS
        section("__mod_init_func", 0x9, 2..5),
        section("__data", 0, 5..8),
    ]
}

fn dylib(arch: Arch) -> MachoBuilder {
    match arch {
        Arch::X86_64 => MachoBuilder::dylib_x86_64(),
        Arch::Arm64 => MachoBuilder::dylib_arm64(),
    }
}

/// Build the fixture on `b` (a dylib or an executable). `edit` may change the slots before
/// they are encoded (the first `__mod_init_func` entry is slot [`FIRST_INIT_SLOT`]).
fn fixture_on(
    mut b: MachoBuilder,
    pointers: Pointers,
    edit: impl FnOnce(&mut Vec<Slot>),
) -> Fixture {
    b = b.with_data();
    if pointers.format().is_some() {
        b = b.chained();
        // The fixups command takes 16 bytes of the header: give them back, so that __text
        // (and with it every address) is where it is in the file without chained fixups.
        b.slack -= 16;
    }
    // The section headers have to be there before the addresses can be known.
    b.data_sections = data_sections(&[0; 64]);
    let text = b.text_va();
    let inits = [text + 0x10, text + 0x20, text + 0x30];

    let init_slot = |i: usize| match pointers {
        Pointers::ChainedAuth(_) => Slot::AuthRebase {
            target: inits[i],
            diversity: SIGNING[i].0,
            addr_div: SIGNING[i].1,
            key: SIGNING[i].2,
        },
        _ => Slot::Rebase(inits[i]),
    };
    let mut slots = vec![
        Slot::Bind {
            ordinal: 0,
            addend: 0,
        },
        Slot::Rebase(text + 0x40),
        init_slot(0),
        init_slot(1),
        init_slot(2),
        Slot::Raw(NOT_A_POINTER),
        Slot::Rebase(text + 0x50),
        Slot::Bind {
            ordinal: 1,
            addend: 4,
        },
    ];
    edit(&mut slots);

    let bytes = match pointers.format() {
        Some(format) => {
            b.fixups.pointer_format = format;
            b.fixups.imports = ["_malloc", "_free"]
                .iter()
                .map(|name| FixupImport {
                    lib_ordinal: 1,
                    weak: false,
                    name: (*name).into(),
                    addend: 0,
                })
                .collect();
            let data_index = b
                .order
                .iter()
                .filter(|l| matches!(l, Lc::PageZero | Lc::Text | Lc::Data | Lc::LinkEdit))
                .position(|l| *l == Lc::Data)
                .expect("a data segment");
            b.fixups.data_segment = Some((data_index, chain_start(&slots)));
            encode_chain(format, b.base, &slots)
        }
        // The same pointers as plain addresses; an import is zero until it is bound.
        None => slots
            .iter()
            .flat_map(|slot| {
                let value = match *slot {
                    Slot::Raw(v) | Slot::Rebase(v) => v,
                    _ => 0,
                };
                value.to_le_bytes()
            })
            .collect(),
    };
    b.data_sections = data_sections(&bytes);

    let built = b
        .symbol("_f", text)
        .symbol("_init0", inits[0])
        .symbol("_init1", inits[1])
        .symbol("_init2", inits[2])
        .build();
    assert_eq!(built.text_va(), text, "the addresses moved");
    let init_section_va = built.base + built.data_off as u64 + FIRST_INIT_SLOT as u64 * 8;
    Fixture {
        built,
        inits,
        slots,
        init_section_va,
    }
}

fn fixture(arch: Arch, pointers: Pointers) -> Fixture {
    fixture_on(dylib(arch), pointers, |_| {})
}

/// Every combination of architecture and pointer format that a rewrite handles.
fn cases() -> Vec<(Arch, Pointers)> {
    use ptr_format::*;
    let mut v = vec![
        (Arch::X86_64, Pointers::Chained(PTR_64)),
        (Arch::X86_64, Pointers::Chained(PTR_64_OFFSET)),
    ];
    if cfg!(feature = "aarch64") {
        for format in [
            PTR_64,
            PTR_64_OFFSET,
            ARM64E,
            ARM64E_USERLAND,
            ARM64E_USERLAND24,
        ] {
            v.push((Arch::Arm64, Pointers::Chained(format)));
        }
        for format in [ARM64E, ARM64E_USERLAND, ARM64E_USERLAND24] {
            v.push((Arch::Arm64, Pointers::ChainedAuth(format)));
        }
    }
    v
}

/// Rewrite `bytes` (coverage, unless `edit` says otherwise); the output, or the error text.
fn run(
    bytes: &[u8],
    edit: impl FnOnce(&mut truant::RewriteConfig, &std::path::Path),
) -> Result<Vec<u8>, String> {
    let dir = test_dir();
    let (input, output) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&input, bytes).unwrap();
    let mut config = coverage_config(&input, &output);
    edit(&mut config, dir.path());
    match rewrite(&config) {
        Ok(_) => Ok(std::fs::read(&output).unwrap()),
        Err(e) => {
            assert!(
                !output.exists(),
                "a failed rewrite must not leave an output"
            );
            Err(format!("{e:#}"))
        }
    }
}

/// The segments a rewrite added, as (name, address, bytes).
fn added_segments(out: &[u8]) -> Vec<(String, u64, Vec<u8>)> {
    let parsed = Parsed::parse(out).expect("the output parses");
    parsed
        .segments
        .iter()
        .filter(|s| s.name.starts_with("__TR_"))
        .map(|s| {
            let (va, bytes) = segment_bytes(out, &parsed, &s.name).expect("segment in the file");
            (s.name.clone(), va, bytes.to_vec())
        })
        .collect()
}

#[test]
fn the_parser_decodes_the_initialisers() {
    // Without chained fixups the entries are the addresses.
    for arch in [Arch::X86_64, Arch::Arm64] {
        let plain = fixture(arch, Pointers::Plain);
        let ctx = MachOContext::parse(&plain.built.bytes).unwrap();
        assert_eq!(ctx.mod_init_func_pointers, plain.inits, "{arch:?}, plain");
    }
    // With them, the addresses are what the fixups resolve to (they used to be the raw
    // contents of the slots, chain link and all).
    for (arch, pointers) in cases() {
        let f = fixture(arch, pointers);
        let ctx = MachOContext::parse(&f.built.bytes).unwrap();
        assert_eq!(
            ctx.mod_init_func_pointers, f.inits,
            "{arch:?}, {pointers:?}: the initialisers of the dylib"
        );
    }
}

#[test]
fn the_rewrite_redirects_the_first_initialiser_and_keeps_the_chain() {
    for (arch, pointers) in cases() {
        let what = format!("{arch:?}, {pointers:?}");

        // The same dylib with plain pointers is the reference for what the rewrite adds.
        let plain = fixture(arch, Pointers::Plain);
        let plain_out =
            run(&plain.built.bytes, |_, _| {}).unwrap_or_else(|e| panic!("{what}: {e}"));
        let init_code = rd_u64(&plain_out, plain.slot_off(FIRST_INIT_SLOT));
        let parsed = Parsed::parse(&plain_out).unwrap();
        let code_segment = parsed.segment("__TR_COV").expect("the new code segment");
        assert!(
            code_segment.initprot & 4 != 0
                && init_code >= code_segment.vmaddr
                && init_code < code_segment.vmaddr + code_segment.vmsize,
            "{what}: the init code (0x{init_code:x}) is in the new executable segment"
        );

        let f = fixture(arch, pointers);
        assert_eq!(f.built.text_va(), plain.built.text_va(), "{what}");
        assert_eq!(f.built.data_off, plain.built.data_off, "{what}");
        let before = walk_chained_fixups(&f.built.bytes).unwrap_or_else(|e| panic!("{what}: {e}"));
        // Every slot but the one that is not a fixup.
        assert_eq!(before.len(), f.slots.len() - 1, "{what}: the fixture");

        let out = run(&f.built.bytes, |_, _| {}).unwrap_or_else(|e| panic!("{what}: {e}"));
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{what}: {problems:?}");

        // dyld still reaches every fixup of the page, and each resolves to what it did;
        // only the first initialiser now resolves to the init code.
        let after = walk_chained_fixups(&out).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(
            after.iter().map(|x| x.va).collect::<Vec<_>>(),
            before.iter().map(|x| x.va).collect::<Vec<_>>(),
            "{what}: the fixups dyld reaches"
        );
        for (old, new) in before.iter().zip(&after) {
            if old.va != f.init_section_va {
                assert_eq!(new, old, "{what}: the fixup at 0x{:x}", old.va);
                continue;
            }
            let expected = match old.target {
                FixupTarget::Rebase(original) => {
                    assert_eq!(original, f.inits[0], "{what}: the fixture");
                    FixupTarget::Rebase(init_code)
                }
                // Signed exactly as the original was.
                FixupTarget::AuthRebase {
                    va,
                    diversity,
                    addr_div,
                    key,
                } => {
                    assert_eq!(va, f.inits[0], "{what}: the fixture");
                    assert_eq!(
                        (diversity, addr_div, key),
                        SIGNING[0],
                        "{what}: the fixture"
                    );
                    FixupTarget::AuthRebase {
                        va: init_code,
                        diversity,
                        addr_div,
                        key,
                    }
                }
                other => panic!("{what}: the fixture's first initialiser is {other:?}"),
            };
            assert_eq!(new.target, expected, "{what}: the first initialiser");
        }
        // Nothing else in the data segment changed.
        for index in (0..f.slots.len()).filter(|i| *i != FIRST_INIT_SLOT) {
            let off = f.slot_off(index);
            assert_eq!(
                rd_u64(&out, off),
                rd_u64(&f.built.bytes, off),
                "{what}: slot {index} of the data segment"
            );
        }

        // What the rewrite added is what it adds to the dylib with plain pointers: the same
        // init code at the same address, which hands over to the same initialiser.
        assert_eq!(
            added_segments(&out),
            added_segments(&plain_out),
            "{what}: the added code differs from that of the same dylib with plain pointers"
        );

        // And the output reads back as a dylib whose first initialiser is the init code.
        let ctx = MachOContext::parse(&out).unwrap();
        assert_eq!(
            ctx.mod_init_func_pointers,
            [init_code, f.inits[1], f.inits[2]],
            "{what}: the initialisers of the output"
        );
    }
}

#[test]
fn an_init_section_on_a_later_page_is_found_through_that_pages_chain() {
    // The first page of the data segment is all `__const`, with a chain of its own; the
    // initialisers are on the second page, behind two more slots of `__const`.
    for (arch, pointers) in cases() {
        let what = format!("{arch:?}, {pointers:?}");
        let format = pointers.format().unwrap();
        let mut b = dylib(arch).with_data().chained();
        let slots_per_page = (b.page / 8) as usize;
        let section = |name: &str, flags: u32, content: Vec<u8>| DataSection {
            name: name.into(),
            segname: "__DATA".into(),
            flags,
            content,
        };
        b.data_sections = vec![
            section("__const", 0, vec![0; (slots_per_page + 2) * 8]),
            section("__mod_init_func", 0x9, vec![0; 16]),
            section("__data", 0, vec![0; 8]),
        ];
        let text = b.text_va();
        let inits = [text + 0x10, text + 0x20];

        // Page 0: a fixup in its last slot, and one in the middle.
        let mut page0 = vec![Slot::Raw(NOT_A_POINTER); slots_per_page];
        page0[slots_per_page / 2] = Slot::Rebase(text + 0x40);
        page0[slots_per_page - 1] = Slot::Rebase(text + 0x44);
        // Page 1: a slot that is not a fixup, a bind, the two initialisers, a rebase.
        let init_slot = |i: usize| match pointers {
            Pointers::ChainedAuth(_) => Slot::AuthRebase {
                target: inits[i],
                diversity: SIGNING[i].0,
                addr_div: SIGNING[i].1,
                key: SIGNING[i].2,
            },
            _ => Slot::Rebase(inits[i]),
        };
        let page1 = vec![
            Slot::Raw(NOT_A_POINTER),
            Slot::Bind {
                ordinal: 0,
                addend: 0,
            },
            init_slot(0),
            init_slot(1),
            Slot::Rebase(text + 0x48),
        ];
        let mut bytes = encode_chain(format, b.base, &page0);
        bytes.extend(encode_chain(format, b.base, &page1));
        let const_len = (slots_per_page + 2) * 8;
        b.data_sections = vec![
            section("__const", 0, bytes[..const_len].to_vec()),
            section(
                "__mod_init_func",
                0x9,
                bytes[const_len..const_len + 16].to_vec(),
            ),
            section("__data", 0, bytes[const_len + 16..].to_vec()),
        ];
        b.fixups.pointer_format = format;
        b.fixups.data_segment = Some((1, 0));
        b.fixups.page_starts = vec![chain_start(&page0), chain_start(&page1)];
        let built = b.symbol("_f", text).build();
        assert_eq!(built.text_va(), text, "the addresses moved");

        let ctx = MachOContext::parse(&built.bytes).unwrap();
        assert_eq!(ctx.mod_init_func_pointers, inits, "{what}");

        let before = walk_chained_fixups(&built.bytes).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(before.len(), 2 + 4, "{what}: the fixture");
        let out = run(&built.bytes, |_, _| {}).unwrap_or_else(|e| panic!("{what}: {e}"));
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{what}: {problems:?}");
        let after = walk_chained_fixups(&out).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(after.len(), before.len(), "{what}: the fixups dyld reaches");

        let init_section_va = built.base + (built.data_off + const_len) as u64;
        let parsed = Parsed::parse(&out).unwrap();
        let code_segment = parsed.segment("__TR_COV").expect("the new code segment");
        for (old, new) in before.iter().zip(&after) {
            assert_eq!(new.va, old.va, "{what}");
            if old.va != init_section_va {
                assert_eq!(new, old, "{what}: the fixup at 0x{:x}", old.va);
                continue;
            }
            let (FixupTarget::Rebase(va) | FixupTarget::AuthRebase { va, .. }) = new.target else {
                panic!("{what}: the first initialiser became {:?}", new.target);
            };
            assert!(
                va >= code_segment.vmaddr && va < code_segment.vmaddr + code_segment.vmsize,
                "{what}: the first initialiser resolves to 0x{va:x}, outside the new code"
            );
        }
    }
}

/// A shellcode hook on `_f`, for a rewrite without coverage.
fn hooks_only(config: &mut truant::RewriteConfig, dir: &std::path::Path, arch: Arch) {
    let shellcode = match arch {
        Arch::X86_64 => "0x90, 0xC3",
        Arch::Arm64 => "0x1F, 0x20, 0x03, 0xD5, 0xC0, 0x03, 0x5F, 0xD6",
    };
    config.no_coverage = true;
    config.hooks = Some(write_hooks(
        dir,
        "hooks",
        &format!("[[hook]]\ntarget = \"_f\"\nmode = \"pre\"\nshellcode = [{shellcode}]\n"),
    ));
}

/// A dylib whose first initialiser cannot be redirected is refused with a message that says
/// why; nothing is guessed. A rewrite that does not need the init section (hooks without
/// coverage) still works, and leaves the data segment as it was.
fn refused(what: &str, f: &Fixture, arch: Arch, reason: &str) {
    let error = run(&f.built.bytes, |_, _| {}).expect_err(what);
    assert!(
        error.contains("__mod_init_func") && error.contains(reason),
        "{what}: the error does not say what is wrong: {error}"
    );

    let out = run(&f.built.bytes, |config, dir| hooks_only(config, dir, arch))
        .unwrap_or_else(|e| panic!("{what}, hooks only: {e}"));
    let data = f.built.data_off..f.built.data_off + f.slots.len() * 8;
    assert_eq!(
        out[data.clone()],
        f.built.bytes[data],
        "{what}: hooks alone changed the data segment"
    );
}

#[test]
fn a_first_initialiser_that_is_a_bind_is_refused() {
    for (arch, pointers) in cases() {
        let f = fixture_on(dylib(arch), pointers, |slots| {
            slots[FIRST_INIT_SLOT] = Slot::Bind {
                ordinal: 1,
                addend: 0,
            };
        });
        refused(&format!("{arch:?}, {pointers:?}"), &f, arch, "bind");
        // The other two are still decoded.
        let ctx = MachOContext::parse(&f.built.bytes).unwrap();
        assert_eq!(
            ctx.mod_init_func_pointers,
            f.inits[1..],
            "{arch:?}, {pointers:?}"
        );
    }
    if cfg!(feature = "aarch64") {
        for format in [ptr_format::ARM64E, ptr_format::ARM64E_USERLAND24] {
            let f = fixture_on(dylib(Arch::Arm64), Pointers::Chained(format), |slots| {
                slots[FIRST_INIT_SLOT] = Slot::AuthBind {
                    ordinal: 1,
                    diversity: 7,
                    addr_div: false,
                    key: 0,
                };
            });
            refused(
                &format!("authenticated bind, format {format}"),
                &f,
                Arch::Arm64,
                "bind",
            );
        }
    }
}

#[test]
fn a_first_initialiser_that_is_not_on_the_chain_is_refused() {
    // The slot holds a value, but no fixup: dyld would not relocate it, so it cannot be made
    // to point at the init code (and the address in it is not one to hand over to).
    for (arch, pointers) in cases() {
        let f = fixture_on(dylib(arch), pointers, |slots| {
            slots[FIRST_INIT_SLOT] = Slot::Raw(0x1000);
        });
        refused(&format!("{arch:?}, {pointers:?}"), &f, arch, "not a fixup");
    }
}

#[test]
fn a_first_initialiser_that_shares_bytes_with_another_fixup_is_refused() {
    // In the formats that count `next` in units of 4 bytes a chain can step into the middle
    // of a pointer. Such a fixup shares bytes with its neighbour: the entry cannot be
    // changed without changing the other (and dyld cannot apply both either).
    let mut cases = vec![Arch::X86_64];
    if cfg!(feature = "aarch64") {
        cases.push(Arch::Arm64);
    }
    for arch in cases {
        for format in [ptr_format::PTR_64, ptr_format::PTR_64_OFFSET] {
            // (the slot whose `next` is changed, its new value, what that does)
            for (slot, next, what) in [
                (
                    FIRST_INIT_SLOT,
                    1u64,
                    "the next fixup starts in the middle of the entry",
                ),
                (
                    FIRST_INIT_SLOT - 1,
                    1,
                    "the fixup in front is followed by one that overlaps it",
                ),
                (
                    FIRST_INIT_SLOT - 1,
                    3,
                    "the chain skips the entry and lands in its middle",
                ),
            ] {
                let mut f = fixture(arch, Pointers::Chained(format));
                let off = f.slot_off(slot);
                let raw = rd_u64(&f.built.bytes, off) & !(0xFFF << 51) | (next << 51);
                f.built.bytes[off..off + 8].copy_from_slice(&raw.to_le_bytes());
                refused(
                    &format!("{arch:?}, format {format}: {what}"),
                    &f,
                    arch,
                    "not a fixup",
                );
            }
        }
    }
}

#[test]
fn a_pointer_format_the_rewrite_does_not_know_is_refused() {
    // The slots are written as DYLD_CHAINED_PTR_64, but the segment claims another format:
    // 32-bit pointers (3), the arm64e kernel format (7), the kernel cache (8), a number
    // from the future (40). Decoding them as something else would be a guess.
    for format in [3u16, 7, 8, 40] {
        let mut f = fixture(Arch::X86_64, Pointers::Chained(ptr_format::PTR_64));
        let (blob, _) = f.built.blobs["chained_fixups"];
        let starts = blob + rd_u32(&f.built.bytes, blob + 4) as usize;
        let record = starts + rd_u32(&f.built.bytes, starts + 4 + 4) as usize;
        assert_eq!(rd_u32(&f.built.bytes, record), 24, "the record of __DATA");
        f.built.bytes[record + 6..record + 8].copy_from_slice(&format.to_le_bytes());
        refused(
            &format!("pointer format {format}"),
            &f,
            Arch::X86_64,
            "pointer format",
        );
    }
    // The arm64e formats belong to arm64 files.
    let mut f = fixture(Arch::X86_64, Pointers::Chained(ptr_format::PTR_64));
    let (blob, _) = f.built.blobs["chained_fixups"];
    let starts = blob + rd_u32(&f.built.bytes, blob + 4) as usize;
    let record = starts + rd_u32(&f.built.bytes, starts + 4 + 4) as usize;
    f.built.bytes[record + 6..record + 8].copy_from_slice(&ptr_format::ARM64E.to_le_bytes());
    refused(
        "an arm64e format in an x86-64 file",
        &f,
        Arch::X86_64,
        "arm64e",
    );
}

#[test]
fn a_tagged_first_initialiser_is_refused() {
    // dyld puts `high8` into the top byte of the pointer. That is not an address the init
    // code can hand over to.
    for (arch, pointers) in cases() {
        if matches!(pointers, Pointers::ChainedAuth(_)) {
            continue; // an authenticated rebase has no high8
        }
        let f = fixture_on(dylib(arch), pointers, |slots| {
            let Slot::Rebase(target) = slots[FIRST_INIT_SLOT] else {
                panic!("the fixture");
            };
            slots[FIRST_INIT_SLOT] = Slot::TaggedRebase(target, 0x80);
        });
        refused(&format!("{arch:?}, {pointers:?}"), &f, arch, "top byte");
    }
}

#[test]
fn init_code_out_of_reach_of_the_pointer_format_is_refused() {
    // DYLD_CHAINED_PTR_64 holds a 36-bit address. This image ends just below 64 GiB: its own
    // pointers fit, but the init code goes where __LINKEDIT starts, at 64 GiB exactly, and
    // that address cannot be written into the entry.
    let limit = 1u64 << 36;
    let linkedit = fixture(Arch::X86_64, Pointers::Chained(ptr_format::PTR_64))
        .built
        .linkedit_off as u64;
    let mut b = MachoBuilder::dylib_x86_64();
    b.base = limit - linkedit;
    let f = fixture_on(b, Pointers::Chained(ptr_format::PTR_64), |_| {});
    assert_eq!(f.built.base + f.built.linkedit_off as u64, limit);
    let error = run(&f.built.bytes, |_, _| {}).expect_err("the init code does not fit");
    assert!(
        error.contains("__mod_init_func") && error.contains("36-bit"),
        "{error}"
    );

    // One page lower, everything fits.
    let mut b = MachoBuilder::dylib_x86_64();
    b.base = limit - linkedit - 0x1000;
    let f = fixture_on(b, Pointers::Chained(ptr_format::PTR_64), |_| {});
    let out = run(&f.built.bytes, |_, _| {}).expect("the init code fits below 64 GiB");
    let after = walk_chained_fixups(&out).unwrap();
    assert_eq!(after.len(), f.slots.len() - 1);
}

#[test]
fn an_executable_does_not_need_its_init_section_decoded() {
    // An executable is entered through LC_MAIN; its initialisers stay as they are, whatever
    // they are.
    let mut kinds = vec![(Arch::X86_64, MachoBuilder::exe_x86_64())];
    if cfg!(feature = "aarch64") {
        kinds.push((Arch::Arm64, MachoBuilder::exe_arm64()));
    }
    for (arch, builder) in kinds {
        for bind_first in [false, true] {
            let f = fixture_on(
                builder.clone(),
                Pointers::Chained(ptr_format::PTR_64),
                |slots| {
                    if bind_first {
                        slots[FIRST_INIT_SLOT] = Slot::Bind {
                            ordinal: 1,
                            addend: 0,
                        };
                    }
                },
            );
            let what = format!("{arch:?} executable, bind first: {bind_first}");
            let before = walk_chained_fixups(&f.built.bytes).unwrap();
            let out = run(&f.built.bytes, |_, _| {}).unwrap_or_else(|e| panic!("{what}: {e}"));
            let problems = check_structure(&out);
            assert!(problems.is_empty(), "{what}: {problems:?}");
            let after = walk_chained_fixups(&out).unwrap_or_else(|e| panic!("{what}: {e}"));
            // Every fixup of the data segment is as it was (an x86-64 executable gets one
            // more, in the new segment: the GOT slot of _shmat).
            assert_eq!(after[..before.len()], before[..], "{what}");
        }
    }
}

/// Values on the edges of the fields of a fixup and of the per-segment record.
const EDGES: [u64; 26] = [
    0,
    1,
    2,
    8,
    0x10,
    0x18,
    0xFF8,
    0x1000,
    0x3FF8,
    0x4000,
    0x7FFF,
    0x8000,
    0xFFFF,
    0xFFFF_FFFF,
    1 << 32,
    1 << 36,
    1 << 43,
    1 << 51,
    0x7FF << 51,
    0xFFF << 51,
    1 << 62,
    1 << 63,
    3 << 62,
    u64::MAX,
    0x0010_0000_0000_0000 | 0x1000,
    0x8010_0000_0000_0001,
];

#[test]
fn damaged_fixups_never_panic_and_never_cost_a_fixup() {
    // Every field of the data segment's record in the fixups, and every slot of the segment,
    // set to every edge value. The fixups are data from the file: whatever they say, the
    // parser and the rewrite return (with a result or an error), and a rewrite that
    // succeeds leaves every fixup that dyld reached in the input reachable and unchanged,
    // but for the first initialiser.
    let dir = test_dir();
    let (mut rewrites, mut accepted, mut compared) = (0, 0, 0);
    for (arch, pointers) in cases() {
        let f = fixture(arch, pointers);
        let (blob, _) = f.built.blobs["chained_fixups"];
        let starts = blob + rd_u32(&f.built.bytes, blob + 4) as usize;
        let record = starts + rd_u32(&f.built.bytes, starts + 4 + 4) as usize;
        // (what, file offset, width): the record's size, page_size, pointer_format,
        // segment_offset, max_valid_pointer, page_count and page_start[0], then the slots.
        let mut fields: Vec<(String, usize, usize)> = [
            ("size", 0, 4),
            ("page_size", 4, 2),
            ("pointer_format", 6, 2),
            ("segment_offset", 8, 8),
            ("max_valid_pointer", 16, 4),
            ("page_count", 20, 2),
            ("page_start", 22, 2),
        ]
        .iter()
        .map(|(name, at, width)| (name.to_string(), record + at, *width))
        .collect();
        for index in 0..f.slots.len() {
            fields.push((format!("slot {index}"), f.slot_off(index), 8));
        }
        let data = f.built.data_off..f.built.data_off + f.slots.len() * 8;
        let data_va = f.built.base + f.built.data_off as u64;
        let in_data = |x: &ChainedFixup| x.va >= data_va && x.va < data_va + data.len() as u64;

        for (name, at, width) in fields {
            for value in EDGES {
                let what = format!("{arch:?}, {pointers:?}: {name} = 0x{value:x}");
                let mut bytes = f.built.bytes.clone();
                bytes[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);

                MachOContext::parse(&bytes).unwrap_or_else(|e| panic!("{what}: {e:#}"));
                // A walk that fails, or leaves the data segment, is not one to compare with.
                let before = walk_chained_fixups(&bytes)
                    .ok()
                    .filter(|fixups| fixups.iter().all(in_data));

                for hooks in [false, true] {
                    let mut config =
                        coverage_config(&dir.path().join("in"), &dir.path().join("out"));
                    if hooks {
                        hooks_only(&mut config, dir.path(), arch);
                    }
                    rewrites += 1;
                    let result =
                        std::panic::catch_unwind(|| truant::rewrite_bytes(bytes.clone(), &config))
                            .unwrap_or_else(|_| {
                                panic!("{what}, hooks only: {hooks}: the rewrite panicked")
                            });
                    let Ok(image) = result else { continue };
                    accepted += 1;
                    let Some(before) = &before else { continue };
                    let after = walk_chained_fixups(&image.data).unwrap_or_else(|e| {
                        panic!("{what}, hooks only: {hooks}: the output's chains are broken: {e}")
                    });
                    assert_eq!(
                        after.len(),
                        before.len(),
                        "{what}, hooks only: {hooks}: the fixups dyld reaches"
                    );
                    for (old, new) in before.iter().zip(&after) {
                        if hooks || old.va != f.init_section_va {
                            assert_eq!(new, old, "{what}, hooks only: {hooks}");
                        } else {
                            assert_eq!(new.va, old.va, "{what}");
                        }
                    }
                    compared += 1;
                }
            }
        }
    }
    eprintln!("{rewrites} rewrites, {accepted} accepted, {compared} outputs compared");
    // The damage must not simply make everything fail.
    assert!(
        compared * 4 > rewrites,
        "only {compared} of {rewrites} were compared"
    );
}
