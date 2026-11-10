//! Library ordinals in Mach-O files: dyld numbers every dylib load command in file order,
//! including the ones that are not plain `LC_LOAD_DYLIB`.
//!
//! Static-only: synthetic files, parsed back.

mod common;

use common::*;

/// The default order with one more load command in front of libSystem.
fn order_with(extra: Lc) -> Vec<Lc> {
    let mut order = MachoBuilder::default_order(false);
    let at = order
        .iter()
        .position(|l| matches!(l, Lc::LoadDylib(_)))
        .expect("the default order loads libSystem");
    order.insert(at, extra);
    order
}

fn libsystem_ordinal(order: Vec<Lc>) -> u32 {
    let built = MachoBuilder::exe_x86_64().order(order).build();
    truant::macho::MachOContext::parse(&built.bytes)
        .expect("the synthetic file parses")
        .libsystem_ordinal
}

#[test]
fn every_kind_of_dylib_command_counts_in_the_ordinal() {
    // Plain case: libSystem is the first library.
    assert_eq!(libsystem_ordinal(MachoBuilder::default_order(false)), 1);

    for (what, extra) in [
        ("weak", Lc::LoadWeakDylib("/usr/lib/libweak.dylib".into())),
        (
            "re-export",
            Lc::ReexportDylib("/usr/lib/libre.dylib".into()),
        ),
        // dyld counts an upward dependency like any other; it used to be skipped, so the
        // ordinal of libSystem came out one too low and imports were bound to the wrong library.
        ("upward", Lc::LoadUpwardDylib("/usr/lib/libup.dylib".into())),
        ("plain", Lc::LoadDylib("/usr/lib/libother.dylib".into())),
    ] {
        assert_eq!(
            libsystem_ordinal(order_with(extra)),
            2,
            "a {what} library before libSystem"
        );
    }
}
