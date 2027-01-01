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

// ── the entries of the build version that name the tools ────────────────────────────────
//
// `LC_BUILD_VERSION` says which system the file is for, and behind that the linker lists
// the tools that built it, 8 bytes each (itself, as a rule). The loader reads the first
// part and not the list. When the commands that can go are gone and room is still short,
// the list goes: that is the 8 bytes between a header that the linker left 80 free bytes
// in and the 88 that one new command and the one of the signature need.

/// What the `LC_BUILD_VERSION` of `d` holds: its size, the platform, the oldest system, the
/// SDK, and how many tools it lists.
fn build_version(d: &[u8]) -> (u32, u32, u32, u32, u32) {
    let parsed = Parsed::parse(d).unwrap();
    let found = parsed.find(lc::BUILD_VERSION);
    assert_eq!(found.len(), 1, "one LC_BUILD_VERSION");
    let at = found[0].off;
    (
        rd_u32(d, at + 4),
        rd_u32(d, at + 8),
        rd_u32(d, at + 12),
        rd_u32(d, at + 16),
        rd_u32(d, at + 20),
    )
}

/// The commands that a rewrite must keep, with a build version that lists `tools` tools.
fn order_with_tools(tools: u32) -> Vec<Lc> {
    let mut order = bare_order(false);
    order.push(Lc::BuildVersionTools(tools));
    order
}

#[test]
fn the_list_of_the_tools_makes_the_room_that_is_short() {
    // An x86-64 program needs 88 bytes: one command, and the one of the signature.
    for (tools, slack) in [(1, 88 - 8), (2, 88 - 16), (3, 88 - 8)] {
        let built = MachoBuilder::exe_x86_64()
            .order(order_with_tools(tools))
            .slack(slack)
            .build();
        assert_eq!(
            build_version(&built.bytes),
            (24 + 8 * tools, 1, 0x000B_0000, 0x000B_0000, tools)
        );
        let out =
            run(&built.bytes).unwrap_or_else(|e| panic!("{tools} tools, {slack} free bytes: {e}"));
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{tools} tools: {problems:?}");
        // The command is there, as long as its first part, and lists nothing.
        assert_eq!(
            build_version(&out),
            (24, 1, 0x000B_0000, 0x000B_0000, 0),
            "{tools} tools, {slack} free bytes"
        );
        // The room of the command of the signature is left.
        let after = Parsed::parse(&out).unwrap();
        assert!(
            after.walk_end + SIGNATURE <= built.text_off,
            "{tools} tools"
        );
    }
}

#[test]
fn the_list_of_the_tools_stays_where_there_is_room_without_it() {
    let built = MachoBuilder::exe_x86_64()
        .order(order_with_tools(1))
        .slack(88)
        .build();
    let out = run(&built.bytes).unwrap();
    assert_eq!(build_version(&out), build_version(&built.bytes));
    assert_eq!(build_version(&out).4, 1);
}

#[test]
fn the_list_of_the_tools_goes_last() {
    // The command of the source version (16 bytes) makes the room that is short: the
    // list of the tools stays, and so does what else could go.
    let mut order = order_with_tools(1);
    order.extend([Lc::SourceVersion, Lc::FunctionStarts]);
    let built = MachoBuilder::exe_x86_64()
        .order(order.clone())
        .slack(88 - 16)
        .build();
    let out = run(&built.bytes).unwrap();
    let parsed = Parsed::parse(&out).unwrap();
    assert!(!parsed.has(lc::SOURCE_VERSION) && parsed.has(lc::FUNCTION_STARTS));
    assert_eq!(build_version(&out).4, 1);

    // With 8 bytes less, everything that can go is gone, and the list with it.
    let built = MachoBuilder::exe_x86_64()
        .order(order)
        .slack(88 - 16 - 16 - 8)
        .build();
    let out = run(&built.bytes).unwrap();
    let problems = check_structure(&out);
    assert!(problems.is_empty(), "{problems:?}");
    let parsed = Parsed::parse(&out).unwrap();
    assert!(!parsed.has(lc::SOURCE_VERSION) && !parsed.has(lc::FUNCTION_STARTS));
    assert_eq!(build_version(&out), (24, 1, 0x000B_0000, 0x000B_0000, 0));
}

#[test]
fn a_list_of_tools_that_is_too_short_is_no_room() {
    // One tool listed, and 16 bytes short: the 8 bytes of the list are not enough, the
    // rewrite is refused, and the message counts them with the room there is.
    let built = MachoBuilder::exe_x86_64()
        .order(order_with_tools(1))
        .slack(88 - 16)
        .build();
    let err = run(&built.bytes).expect_err("8 bytes short");
    assert!(
        err.contains("load command space: 80 bytes available in the header, 88 needed"),
        "{err}"
    );
}

#[test]
fn a_build_version_that_is_not_made_as_one_is_left_alone() {
    // The count of the tools does not fit the size of the command: nothing is known of
    // what lies behind its first part, and it is not cut.
    let built = MachoBuilder::exe_x86_64()
        .order(order_with_tools(1))
        .slack(88 - 8)
        .build();
    let at = built.lc_at(&Lc::BuildVersionTools(1)).unwrap();
    for count in [0_u32, 2, 0x2000_0000] {
        let mut odd = built.bytes.clone();
        odd[at + 20..at + 24].copy_from_slice(&count.to_le_bytes());
        let err = run(&odd).expect_err("a count that does not fit");
        assert!(
            err.contains("load command space: 80 bytes available in the header, 88 needed"),
            "a count of {count}: {err}"
        );
    }
}

#[cfg(feature = "aarch64")]
#[test]
fn a_program_for_arm64_with_80_free_bytes_gets_one_command() {
    // What the linker leaves in seven of twenty-four programs built without asking for
    // room: 80 bytes when all that can go is gone, and a build version that lists it.
    let mut order = bare_order(false);
    order.push(Lc::BuildVersionTools(1));
    let built = MachoBuilder::exe_arm64()
        .order(order)
        .with_data()
        .slack(ONE - 8)
        .build();
    let before = Parsed::parse(&built.bytes).unwrap();
    let out = run(&built.bytes).unwrap();
    let problems = check_structure(&out);
    assert!(problems.is_empty(), "{problems:?}");
    let after = Parsed::parse(&out).unwrap();
    assert_eq!(after.segments.len(), before.segments.len() + 1);
    assert!(after.segment("__TR_DAT").is_none() && after.segment("__TR_COV").is_some());
    assert_eq!(build_version(&out), (24, 1, 0x000B_0000, 0x000B_0000, 0));
    assert!(after.walk_end + SIGNATURE <= built.text_off);
}

// ── arm64 without room for two commands ─────────────────────────────────────────────────
//
// A rewrite for arm64 keeps its data and its code apart: a page of data, and the code
// behind it. Each has a load command of its own where the header has room for two (and
// for the one of the signature): 160 bytes. A program that was linked without asking for
// room has less. The page of data lies where `__LINKEDIT` began, which is where the
// segment in front of it ends; when that is a segment the program may write to, the page
// becomes more of its end (memory that the loader fills with zeros), and one command is
// enough: 88 bytes. The addresses are the same either way, and so is the code.

/// What one new load command needs, and what two need, each with the one of the signature.
#[cfg(feature = "aarch64")]
const ONE: usize = 72 + SIGNATURE;
#[cfg(feature = "aarch64")]
const TWO: usize = 144 + SIGNATURE;
/// A page of a program for arm64.
#[cfg(feature = "aarch64")]
const PAGE: u64 = 0x4000;

/// A program for arm64 with a segment of data in front of `__LINKEDIT` and `slack` free
/// bytes in its header, none of which a rewrite can add to.
#[cfg(feature = "aarch64")]
fn arm64_with_data(slack: usize) -> MachoBuilder {
    MachoBuilder::exe_arm64()
        .order(bare_order(false))
        .with_data()
        .slack(slack)
}

#[cfg(feature = "aarch64")]
#[test]
fn a_program_for_arm64_without_room_for_two_commands_gets_one() {
    for slack in [ONE, ONE + 8, TWO - 8] {
        let built = arm64_with_data(slack).build();
        let before = Parsed::parse(&built.bytes).unwrap();
        let out = run(&built.bytes).unwrap_or_else(|e| panic!("{slack} free bytes: {e}"));
        let problems = check_structure(&out);
        assert!(problems.is_empty(), "{slack} free bytes: {problems:?}");
        let after = Parsed::parse(&out).unwrap();

        // One new segment, the one of the code: the page of data has no command.
        assert_eq!(after.segments.len(), before.segments.len() + 1, "{slack}");
        assert!(after.segment("__TR_DAT").is_none(), "{slack}");
        let was = before.segment("__DATA").unwrap();
        let data = after.segment("__DATA").unwrap();
        let code = after.segment("__TR_COV").unwrap();
        let linkedit = after.segment("__LINKEDIT").unwrap();
        // The segment of data has the page as memory behind what it has in the file...
        assert_eq!(data.vmsize, was.vmsize + PAGE, "{slack}");
        assert_eq!(
            (data.vmaddr, data.fileoff, data.filesize),
            (was.vmaddr, was.fileoff, was.filesize),
            "{slack}"
        );
        // ...the code lies behind the page, and __LINKEDIT behind the code.
        assert_eq!(code.vmaddr, was.vmaddr + was.vmsize + PAGE, "{slack}");
        assert_eq!(linkedit.vmaddr, code.vmaddr + code.vmsize, "{slack}");
        // The room of the command of the signature is left.
        assert!(after.walk_end + SIGNATURE <= built.text_off, "{slack}");
    }
}

#[cfg(feature = "aarch64")]
#[test]
fn the_code_is_the_same_with_one_command_as_with_two() {
    // Two programs that differ in one load command that the loader needs, of 72 bytes, and
    // have their code at the same place: the first has room for two new commands, and the
    // second for one.
    let filler = format!("/usr/lib/lib{}.dylib", "x".repeat(26));
    let mut order = bare_order(false);
    order.push(Lc::LoadDylib(filler));
    let roomy = arm64_with_data(TWO).build();
    let tight = MachoBuilder::exe_arm64()
        .order(order)
        .with_data()
        .slack(ONE)
        .build();
    assert_eq!(tight.text_off, roomy.text_off);

    let two = run(&roomy.bytes).unwrap();
    let one = run(&tight.bytes).unwrap();
    for out in [&one, &two] {
        let problems = check_structure(out);
        assert!(problems.is_empty(), "{problems:?}");
    }
    let (with_two, with_one) = (Parsed::parse(&two).unwrap(), Parsed::parse(&one).unwrap());
    assert!(with_two.segment("__TR_DAT").is_some());
    assert!(with_one.segment("__TR_DAT").is_none());

    // The code that was added is the same, at the same addresses, and so is the code of
    // the program with its patches.
    assert_eq!(
        segment_bytes(&one, &with_one, "__TR_COV"),
        segment_bytes(&two, &with_two, "__TR_COV")
    );
    let text = roomy.text_off..roomy.text_off + roomy.text_size;
    assert_eq!(one[text.clone()], two[text]);
    assert_eq!(
        with_one.segment("__LINKEDIT").unwrap().vmaddr,
        with_two.segment("__LINKEDIT").unwrap().vmaddr
    );
    // The page of data is in the file where it has a command, and memory only where it
    // has none.
    assert_eq!(one.len() as u64 + PAGE, two.len() as u64);
    assert_eq!(
        with_one.segment("__TR_COV").unwrap().fileoff + PAGE,
        with_two.segment("__TR_COV").unwrap().fileoff
    );
}

#[cfg(feature = "aarch64")]
#[test]
fn no_more_goes_for_one_command_than_one_command_needs() {
    // The command of the signature and the one of the source version make the room that
    // one command needs. The lists of the functions and of the data in the code could go
    // as well, and would not make room for two: they stay.
    let mut order = bare_order(false);
    order.extend([
        Lc::SourceVersion,
        Lc::FunctionStarts,
        Lc::DataInCode,
        Lc::CodeSignature,
    ]);
    let built = MachoBuilder::exe_arm64()
        .order(order)
        .with_data()
        .slack(ONE - 32)
        .build();
    let out = run(&built.bytes).unwrap();
    let problems = check_structure(&out);
    assert!(problems.is_empty(), "{problems:?}");
    let parsed = Parsed::parse(&out).unwrap();
    assert!(parsed.segment("__TR_DAT").is_none());
    assert!(!parsed.has(lc::SOURCE_VERSION));
    assert!(parsed.has(lc::FUNCTION_STARTS) && parsed.has(lc::DATA_IN_CODE));
}

/// The rewrite of `input` is refused for lack of room in the header: what it says.
#[cfg(feature = "aarch64")]
fn refused_for_lack_of_room(what: &str, input: &[u8]) -> String {
    match run(input) {
        Err(msg) => {
            assert!(msg.contains("load command space"), "{what}: {msg}");
            msg
        }
        Ok(out) => panic!("{what}: rewritten, {:?}", check_structure(&out)),
    }
}

/// What a refusal says of a file that has the room for one command: the room it has and
/// the room two commands need, as every refusal for room says them, and `why` one command
/// is not enough for this file.
#[cfg(feature = "aarch64")]
fn says_why_one_command_will_not_do(what: &str, said: &str, why: &str) {
    let first = said.lines().next().unwrap_or_default();
    assert!(
        first.ends_with(&format!(
            "insufficient load command space: 88 bytes available in the header, 160 needed \
             for the new segment load commands and the one of the code signature. 88 bytes \
             would do, with the page of data of the new code as the end of a segment of the \
             file, but {why}."
        )),
        "{what}: {said}"
    );
    assert!(
        said.contains("-headerpad_max_install_names"),
        "{what}: {said}"
    );
}

#[cfg(feature = "aarch64")]
#[test]
fn one_command_needs_its_room_and_a_segment_that_stays_writable() {
    // Less room than one command and the signature need: the numbers say it all.
    let said = refused_for_lack_of_room("80 bytes", &arm64_with_data(ONE - 8).build().bytes);
    assert!(
        said.lines().next().is_some_and(|first| first.ends_with(
            "insufficient load command space: 80 bytes available in the header, 160 needed \
             for the new segment load commands and the one of the code signature."
        )),
        "{said}"
    );

    let built = arm64_with_data(ONE).build();
    let data = built.lc_at(&Lc::Data).unwrap();
    let linkedit = built.lc_at(&Lc::LinkEdit).unwrap();
    // (The file as it is built can be rewritten: each case below takes one thing away.)
    run(&built.bytes).expect("room for one command, and a segment of data");

    // A segment that the loader makes read-only once it has put the addresses in.
    let mut constant = built.bytes.clone();
    constant[data + 68..data + 72].copy_from_slice(&0x10_u32.to_le_bytes());
    let said = refused_for_lack_of_room("a segment that becomes read-only", &constant);
    says_why_one_command_will_not_do(
        "a segment that becomes read-only",
        &said,
        "the segment in front of __LINKEDIT (__DATA) is read-only once the loader has put the \
         addresses in",
    );

    // A segment that the program may not write to.
    let mut read_only = built.bytes.clone();
    read_only[data + 60..data + 64].copy_from_slice(&1_u32.to_le_bytes());
    let said = refused_for_lack_of_room("a read-only segment", &read_only);
    says_why_one_command_will_not_do(
        "a read-only segment",
        &said,
        "the segment in front of __LINKEDIT (__DATA) is not one the program may write to",
    );

    // A segment that does not end where __LINKEDIT begins: the page of data would not
    // lie behind it.
    let mut apart = built.bytes.clone();
    let moved = rd_u64(&apart, linkedit + 24) + PAGE;
    apart[linkedit + 24..linkedit + 32].copy_from_slice(&moved.to_le_bytes());
    let said = refused_for_lack_of_room("a gap in front of __LINKEDIT", &apart);
    says_why_one_command_will_not_do(
        "a gap in front of __LINKEDIT",
        &said,
        "no segment of the file ends where __LINKEDIT begins",
    );

    // A name that cannot be printed is not put on the terminal as it is.
    let mut odd = constant.clone();
    odd[data + 8..data + 24].copy_from_slice(b"__D\x1b[31mA\x07\0\0\0\0\0\0");
    let said = refused_for_lack_of_room("a name with an escape sequence", &odd);
    says_why_one_command_will_not_do(
        "a name with an escape sequence",
        &said,
        "the segment in front of __LINKEDIT (__D?[31mA?) is read-only once the loader has put \
         the addresses in",
    );
}

#[test]
fn a_program_for_x86_64_has_one_segment_and_nothing_to_share() {
    // Its one new segment is data and code at once: there is no page of data that another
    // segment could take, with or without a segment of data in the file.
    let built = MachoBuilder::exe_x86_64()
        .order(bare_order(false))
        .with_data()
        .slack(72 + SIGNATURE - 8)
        .build();
    match run(&built.bytes) {
        Err(msg) => assert!(msg.contains("load command space"), "{msg}"),
        Ok(out) => panic!("rewritten: {:?}", check_structure(&out)),
    }
}

#[cfg(feature = "aarch64")]
#[test]
fn a_rewrite_without_coverage_has_one_segment_and_nothing_to_share() {
    // Without coverage a rewrite for arm64 adds one segment too, and its command needs
    // its room like any other.
    let built = arm64_with_data(ONE - 8).build();
    let dir = test_dir();
    let (inp, out) = (dir.path().join("in"), dir.path().join("out"));
    std::fs::write(&inp, &built.bytes).unwrap();
    let mut config = coverage_config(&inp, &out);
    config.no_coverage = true;
    match rewrite(&config) {
        Err(e) => {
            let msg = format!("{e:#}");
            assert!(msg.contains("load command space"), "{msg}");
        }
        Ok(_) => panic!(
            "rewritten: {:?}",
            check_structure(&std::fs::read(&out).unwrap())
        ),
    }
}

#[cfg(feature = "aarch64")]
#[test]
fn a_hook_that_is_on_from_the_start_needs_the_command_of_the_data() {
    // The switch of a hook is a byte of the page of data, and it is 1 when the hook is on
    // from the start: that page cannot be memory that the loader fills with zeros.
    let hooked = |slack: usize| {
        let built = arm64_with_data(slack).build();
        let dir = test_dir();
        let (inp, out) = (dir.path().join("in"), dir.path().join("out"));
        std::fs::write(&inp, &built.bytes).unwrap();
        let spec = write_hooks(
            dir.path(),
            "hook",
            &format!(
                "[[hook]]\ntarget = \"{:#x}\"\nmode = \"pre\"\nshellcode = [0xC0, 0x03, 0x5F, 0xD6]\n",
                built.text_va()
            ),
        );
        let mut config = coverage_config(&inp, &out);
        config.hooks = Some(spec);
        rewrite(&config).map_err(|e| format!("{e:#}"))
    };
    let refused = hooked(ONE).expect_err("a page of data that is not all zeros");
    assert!(
        refused.lines().next().is_some_and(|first| first.ends_with(
            "insufficient load command space: 88 bytes available in the header, 160 needed \
             for the new segment load commands and the one of the code signature. 88 bytes \
             would do for a rewrite whose page of data begins as zeros, and the one of this \
             rewrite does not: a hook that is on from the start has its switch there."
        )),
        "{refused}"
    );
    // With room for both commands the same hook goes in.
    let result = hooked(TWO).expect("room for two commands");
    assert_eq!(result.hooks_applied, 1);
}

#[cfg(feature = "aarch64")]
#[test]
fn the_chained_fixups_describe_one_new_segment_when_one_command_is_added() {
    let built = arm64_with_data(ONE + 16).chained().build();
    let out = run(&built.bytes).unwrap();
    let problems = check_structure(&out);
    assert!(problems.is_empty(), "{problems:?}");
    let parsed = Parsed::parse(&out).unwrap();
    assert!(parsed.segment("__TR_DAT").is_none());
    // The loader wants one entry for every segment of the file.
    let (at, size) = parsed
        .linkedit_data(&out, lc::DYLD_CHAINED_FIXUPS)
        .expect("chained fixups");
    let starts = chained_segment_starts(&out[at..at + size]).unwrap();
    assert_eq!(starts.len(), parsed.segments.len());
}
