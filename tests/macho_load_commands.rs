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

/// Files of every kind with the bytes of load commands the rewrite adds to them.
fn kinds() -> Vec<(&'static str, MachoBuilder, usize)> {
    let mut v = vec![
        // One LC_SEGMENT_64.
        ("x86_64 exe", MachoBuilder::exe_x86_64(), 72),
        // A segment and the LC_ROUTINES_64 that calls the init code of a dylib without one.
        ("x86_64 dylib", MachoBuilder::dylib_x86_64(), 144),
    ];
    if cfg!(feature = "aarch64") {
        v.extend([
            // Separate data and code segments.
            ("arm64 exe", MachoBuilder::exe_arm64(), 144),
            // Both, plus LC_ROUTINES_64.
            ("arm64 dylib", MachoBuilder::dylib_arm64(), 216),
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
                     left {:?} (the new commands overwrite __text)",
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
        // The new commands ended exactly where __text begins.
        let parsed = Parsed::parse(&out).unwrap();
        assert_eq!(parsed.walk_end, built.text_off, "{name}");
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
    let built = b.order(order).slack(72).build();
    let out = run(&built.bytes).expect("72 bytes are enough for a dylib with an init section");
    let problems = check_structure(&out);
    assert!(problems.is_empty(), "{problems:?}");
    assert!(
        !Parsed::parse(&out).unwrap().has(lc::ROUTINES_64),
        "no LC_ROUTINES_64 is needed"
    );
}
