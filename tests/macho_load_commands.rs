//! Mach-O load command handling: header space, `LC_CODE_SIGNATURE`, and what may be stripped.
//!
//! Static-only (no Darwin loader here): synthetic files go through `truant::rewrite` and the
//! result is read back with the inspector in `tests/common/macho_builder.rs`, which checks
//! the invariants a loader relies on.

mod common;

use common::*;
use truant::rewrite;

const LIBSYSTEM: &str = "/usr/lib/libSystem.B.dylib";

/// Rewrite `input` with coverage instrumentation; the output bytes, or the error text.
fn run(input: &[u8]) -> Result<Vec<u8>, String> {
    let dir = test_dir();
    let (inp, out) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&inp, input).unwrap();
    match rewrite(&coverage_config(&inp, &out)) {
        Ok(_) => Ok(std::fs::read(&out).unwrap()),
        Err(e) => {
            assert!(!out.exists(), "a failed rewrite must not leave an output");
            Err(format!("{e:#}"))
        }
    }
}

/// Load commands the rewrite must keep, so the free space in the header is what `slack` says.
fn bare_order(dylib: bool) -> Vec<Lc> {
    if dylib {
        vec![
            Lc::Text,
            Lc::LinkEdit,
            Lc::Symtab,
            Lc::Dysymtab,
            Lc::IdDylib("@rpath/libtest.dylib".into()),
            Lc::LoadDylib(LIBSYSTEM.into()),
        ]
    } else {
        vec![
            Lc::PageZero,
            Lc::Text,
            Lc::LinkEdit,
            Lc::Symtab,
            Lc::Dysymtab,
            Lc::Main,
            Lc::LoadDylib(LIBSYSTEM.into()),
        ]
    }
}

/// What the command of the code signature takes in the header. The rewrite removes the
/// one of the input with its signature, and signing the output puts one back: its room is
/// part of what a rewrite needs.
const SIGNATURE: usize = 16;

/// Files of every kind with the room in the header that a rewrite of them needs: the load
/// commands it adds, and the one of the signature.
fn kinds() -> Vec<(&'static str, MachoBuilder, usize)> {
    let mut v = vec![
        // One LC_SEGMENT_64.
        ("x86_64 exe", MachoBuilder::exe_x86_64(), 72 + SIGNATURE),
        // A segment and the LC_ROUTINES_64 that calls the init code of a dylib without one.
        (
            "x86_64 dylib",
            MachoBuilder::dylib_x86_64(),
            144 + SIGNATURE,
        ),
    ];
    if cfg!(feature = "aarch64") {
        v.extend([
            // Separate data and code segments.
            ("arm64 exe", MachoBuilder::exe_arm64(), 144 + SIGNATURE),
            // Both, plus LC_ROUTINES_64.
            ("arm64 dylib", MachoBuilder::dylib_arm64(), 216 + SIGNATURE),
        ]);
    }
    v
}

#[test]
fn less_room_than_the_new_load_commands_need_is_refused() {
    for (name, builder, need) in kinds() {
        let dylib = builder.filetype == MH_DYLIB;
        for slack in [need - 8, need / 2 + 8] {
            let built = builder
                .clone()
                .order(bare_order(dylib))
                .slack(slack)
                .build();
            match run(&built.bytes) {
                Err(msg) => assert!(
                    msg.contains("load command space"),
                    "{name}, slack {slack}: unexpected error: {msg}"
                ),
                Ok(out) => panic!(
                    "{name}, {slack} free bytes for {need} needed: the rewrite succeeded and \
                     left {:?} (the new commands, or the one of the signature that is put \
                     back, overwrite __text)",
                    check_structure(&out)
                ),
            }
        }
    }
}

#[test]
fn exactly_enough_room_is_enough() {
    for (name, builder, need) in kinds() {
        let dylib = builder.filetype == MH_DYLIB;
        let built = builder.order(bare_order(dylib)).slack(need).build();
        let out = run(&built.bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{name}: {problems:?}");
        // What is left in front of __text is the room of the signature command, and no
        // more.
        let parsed = Parsed::parse(&out).unwrap();
        assert_eq!(parsed.walk_end + SIGNATURE, built.text_off, "{name}");
    }
}

#[test]
fn a_dylib_that_already_has_an_init_section_needs_no_routines_command() {
    // __mod_init_func is chained to, so LC_ROUTINES_64 is not added: one segment is enough.
    let mut b = MachoBuilder::dylib_x86_64().with_data();
    let init_target = b.text_va() + 0x10;
    b.data_sections = vec![DataSection {
        name: "__mod_init_func".into(),
        segname: "__DATA".into(),
        flags: 0x9, // S_MOD_INIT_FUNC_POINTERS
        content: init_target.to_le_bytes().to_vec(),
    }];
    let order = {
        let mut o = bare_order(true);
        o.insert(1, Lc::Data);
        o
    };
    let built = b.order(order).slack(72 + SIGNATURE).build();
    let out = run(&built.bytes)
        .expect("a segment and the signature are all that a dylib with an init section needs");
    let problems = check_structure(&out);
    assert!(problems.is_empty(), "{problems:?}");
    assert!(
        !Parsed::parse(&out).unwrap().has(lc::ROUTINES_64),
        "no LC_ROUTINES_64 is needed"
    );
}

// ---------------------------------------------------------------------------------------
// E2: LC_CODE_SIGNATURE can be anywhere in the list
// ---------------------------------------------------------------------------------------

/// The load commands of a typical executable with `LC_CODE_SIGNATURE` at position `at` of
/// the commands that follow `__LINKEDIT`.
fn order_with_signature_at(at: usize) -> Vec<Lc> {
    let mut tail = vec![
        Lc::ExportsTrie,
        Lc::Symtab,
        Lc::Dysymtab,
        Lc::LoadDylinker,
        Lc::Uuid,
        Lc::BuildVersion,
        Lc::SourceVersion,
        Lc::Main,
        Lc::LoadDylib(LIBSYSTEM.into()),
        Lc::FunctionStarts,
        Lc::DataInCode,
    ];
    tail.insert(at, Lc::CodeSignature);
    let mut order = vec![Lc::PageZero, Lc::Text, Lc::LinkEdit];
    order.extend(tail);
    order
}

/// The commands that are not segments, in file order, with their bytes.
fn other_commands(d: &[u8]) -> Vec<(u32, Vec<u8>)> {
    let p = Parsed::parse(d).unwrap();
    p.lcs
        .iter()
        .filter(|l| l.cmd != lc::SEGMENT_64)
        .map(|l| (l.cmd, d[l.off..l.off + l.size].to_vec()))
        .collect()
}

#[test]
fn a_code_signature_anywhere_in_the_list_is_removed_and_nothing_else_is_lost() {
    for (arch, builder) in [
        ("x86_64", MachoBuilder::exe_x86_64()),
        #[cfg(feature = "aarch64")]
        ("arm64", MachoBuilder::exe_arm64()),
    ] {
        let tail_len = order_with_signature_at(0).len() - 3 - 1;
        // First, in the middle, just before the last command, and last (the usual place).
        for at in [0, 3, 8, tail_len - 1, tail_len] {
            let built = builder
                .clone()
                .order(order_with_signature_at(at))
                .slack(0x200)
                .build();
            let before = other_commands(&built.bytes);
            let out = run(&built.bytes).unwrap_or_else(|e| panic!("{arch}, at {at}: {e}"));

            let problems = check_structure(&out);
            assert!(problems.is_empty(), "{arch}, at {at}: {problems:?}");
            let after = other_commands(&out);
            assert!(
                !after.iter().any(|(c, _)| *c == lc::CODE_SIGNATURE),
                "{arch}, at {at}: the signature command is still there"
            );

            // Every other command is still there, in order. The linkedit data commands
            // point at moved data and LC_MAIN at the new entry, so compare them by number
            // and size only; the rest byte for byte.
            let expect: Vec<_> = before
                .iter()
                .filter(|(c, _)| *c != lc::CODE_SIGNATURE)
                .collect();
            assert_eq!(after.len(), expect.len(), "{arch}, at {at}: commands lost");
            for ((c_after, b_after), (c_before, b_before)) in after.iter().zip(expect) {
                assert_eq!(c_after, c_before, "{arch}, at {at}: order changed");
                let moves = matches!(
                    *c_before,
                    lc::MAIN
                        | lc::SYMTAB
                        | lc::DYSYMTAB
                        | lc::FUNCTION_STARTS
                        | lc::DATA_IN_CODE
                        | lc::DYLD_EXPORTS_TRIE
                );
                if moves {
                    assert_eq!(b_after.len(), b_before.len());
                } else {
                    assert_eq!(b_after, b_before, "{arch}, at {at}: command 0x{c_before:x}");
                }
            }

            // The entry point was redirected by the command that now sits at a different
            // offset: it must lead into the new code.
            let p = Parsed::parse(&out).unwrap();
            let main = p.find(lc::MAIN)[0];
            let entry = p.segment("__TEXT").unwrap().vmaddr + rd_u64(&out, main.off + 8);
            let added = p.segment("__TR_COV").expect("the new code segment");
            assert!(
                entry >= added.vmaddr && entry < added.vmaddr + added.vmsize,
                "{arch}, at {at}: LC_MAIN entry 0x{entry:x} is not in __TR_COV"
            );

            // The commands after the signature point at data that is still intact.
            for (cmd, blob) in [
                (lc::FUNCTION_STARTS, "function_starts"),
                (lc::DATA_IN_CODE, "data_in_code"),
            ] {
                let (off, size) = p.linkedit_data(&out, cmd).unwrap();
                assert_eq!(
                    out[off..off + size],
                    built.blob_bytes(blob)[..],
                    "{arch}, at {at}: 0x{cmd:x}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// E3: only informational commands may be stripped to make room
// ---------------------------------------------------------------------------------------

/// Every command a loader needs is kept when the header is short of room. The UUID is one
/// of them: the dyld of macOS 15 and later does not start a program that was built for it
/// and has none ("missing LC_UUID load command").
const REQUIRED: [u32; 4] = [lc::LOAD_DYLINKER, lc::BUILD_VERSION, lc::MAIN, lc::UUID];

/// An executable of each architecture whose header is just short enough that informational
/// commands have to go: (name, builder, free bytes, the commands that are stripped). Sizes:
/// signature 16, UUID 24, source version 16, data-in-code 16, function starts 16, build
/// version 24, dylinker 32.
fn tight_headers() -> Vec<(&'static str, MachoBuilder, usize, Vec<u32>)> {
    let mut v = vec![
        // 88 needed (the segment 72, the signature that is put back 16): 40 free +
        // signature 16 + source version 16 + data-in-code 16.
        (
            "x86_64",
            MachoBuilder::exe_x86_64(),
            40,
            vec![lc::SOURCE_VERSION, lc::DATA_IN_CODE],
        ),
    ];
    if cfg!(feature = "aarch64") {
        // 160 needed: 96 free + signature 16 + the three informational commands (48). The
        // UUID (24), the build version (24) and the dylinker (32) would also have fitted.
        v.push((
            "arm64",
            MachoBuilder::exe_arm64(),
            96,
            vec![lc::SOURCE_VERSION, lc::DATA_IN_CODE, lc::FUNCTION_STARTS],
        ));
    }
    v
}

#[test]
fn stripping_stops_at_the_informational_commands() {
    for (arch, builder, slack, stripped) in tight_headers() {
        let built = builder.slack(slack).build();
        let out = run(&built.bytes).unwrap_or_else(|e| panic!("{arch}: {e}"));
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{arch}: {problems:?}");

        let p = Parsed::parse(&out).unwrap();
        for cmd in REQUIRED {
            assert!(p.has(cmd), "{arch}: command 0x{cmd:x} was stripped");
        }
        // Exactly the commands that were needed went, and no more.
        for cmd in [lc::SOURCE_VERSION, lc::DATA_IN_CODE, lc::FUNCTION_STARTS] {
            assert_eq!(p.has(cmd), !stripped.contains(&cmd), "{arch}: 0x{cmd:x}");
        }
        assert!(!p.has(lc::CODE_SIGNATURE));
        // ... and its room is there for the one that signing the output adds.
        assert_eq!(p.walk_end + SIGNATURE, built.text_off, "{arch}");
    }
}

#[test]
fn not_enough_strippable_commands_is_an_error_not_a_broken_binary() {
    // 8 bytes less than the arm64 case above, and nothing is left that may go: the rewrite
    // fails instead of removing the UUID, the build version or the dylinker, and writes
    // nothing.
    #[cfg(feature = "aarch64")]
    {
        let built = MachoBuilder::exe_arm64().slack(88).build();
        let err = run(&built.bytes).expect_err("the arm64 rewrite must not succeed");
        assert!(err.contains("load command space"), "{err}");
    }
}

#[test]
fn the_uuid_is_never_traded_for_room() {
    // 88 needed: 16 free, the signature (16) and the three informational commands (48)
    // make 80. The UUID (24) would make it up, and the program would not start: "dyld:
    // missing LC_UUID load command".
    let built = MachoBuilder::exe_x86_64().slack(16).build();
    assert!(Parsed::parse(&built.bytes).unwrap().has(lc::UUID));
    let err = run(&built.bytes).expect_err("the rewrite must not succeed by dropping the UUID");
    assert!(err.contains("load command space"), "{err}");

    // With the eight bytes that were missing, the rewrite is made and the UUID is the one
    // of the input.
    let built = MachoBuilder::exe_x86_64().slack(24).build();
    let out = run(&built.bytes).expect("88 bytes can be made free");
    let uuid = |d: &[u8]| {
        let p = Parsed::parse(d).unwrap();
        let command = p.find(lc::UUID)[0];
        d[command.off..command.off + command.size].to_vec()
    };
    assert_eq!(uuid(&out), uuid(&built.bytes));
}

#[test]
fn the_build_version_and_dylinker_are_never_traded_for_room() {
    // Nothing strippable at all: the signature (16) and the free space (24) fall short of
    // the 88 an x86-64 executable needs. The dylinker (32) and build version (24) would
    // make it up, which is exactly what must not happen.
    let order = vec![
        Lc::PageZero,
        Lc::Text,
        Lc::LinkEdit,
        Lc::Symtab,
        Lc::Dysymtab,
        Lc::LoadDylinker,
        Lc::BuildVersion,
        Lc::Main,
        Lc::LoadDylib(LIBSYSTEM.into()),
        Lc::CodeSignature,
    ];
    let built = MachoBuilder::exe_x86_64().order(order).slack(24).build();
    let err =
        run(&built.bytes).expect_err("the rewrite must not succeed by dropping required commands");
    assert!(err.contains("load command space"), "{err}");
}
