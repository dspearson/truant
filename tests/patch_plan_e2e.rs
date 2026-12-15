//! Patch windows must be consistent with each other and with the code.
//!
//! Coverage blocks, hooks and the persistent entry each overwrite the first bytes of some
//! code. They used to be computed independently, so a coverage patch could land inside a
//! hook's window, a hook could cut through a loop head, and the rewrite still reported
//! success. These tests rewrite small assembly programs where that happens.
//!
//! The programs are x86-64 assembly, so all but the configuration test run on x86-64 only.

mod common;

use common::*;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const HOOK_VS_COVERAGE: &str = include_str!("fixtures/hook_vs_coverage.s");
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const HOOK_LOOP_HEAD: &str = include_str!("fixtures/hook_loop_head.s");

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const NOOP_HOOK: &str = "mode = \"pre\"\nshellcode = [0xC3]\n";

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn hook_toml(targets: &[&str]) -> String {
    targets
        .iter()
        .map(|t| format!("[[hook]]\ntarget = \"{t}\"\n{NOOP_HOOK}\n"))
        .collect()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn asm(dir: &std::path::Path, name: &str, src: &str) -> std::path::PathBuf {
    compile_bin_flags(dir, name, src, &["-x", "assembler"])
}

/// A hook plus coverage on the same function. The function's second basic block starts
/// four bytes in, inside the hook's five-byte window; patching both used to corrupt it.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn coverage_inside_a_hook_window_is_dropped() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = asm(dir.path(), "hvc", HOOK_VS_COVERAGE);
    let hooks = write_hooks(dir.path(), "hvc", &hook_toml(&["f"]));
    let rewritten = dir.path().join("hvc.out");
    rewrite_hooked(&original, &rewritten, &hooks);
    assert_same_behaviour(&original, &rewritten, &[]);
}

/// A choice of blocks that leaves none to be patched is an error. It was only when the
/// choice itself left none: here it leaves one, the block four bytes into `f`, and that
/// one lies in the window of the hook on `f`, which takes it. The rewrite went through
/// and patched no block, as if nothing had been asked for.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_choice_of_blocks_of_which_a_hook_leaves_none_is_an_error() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = asm(dir.path(), "hvc", HOOK_VS_COVERAGE);
    let f = find_symbol_va(&original, "f").expect("symbol f");
    let hooks = write_hooks(dir.path(), "hvc", &hook_toml(&["f"]));
    let output = dir.path().join("hvc.out");
    let rewrite = |only: (u64, u64), hooked: bool| {
        let mut config = coverage_config(&original, &output);
        config.hooks = hooked.then(|| hooks.clone());
        config.patch_filter.only = vec![only];
        truant::rewrite(&config)
    };

    // Without the hook the choice is one block, and it is patched.
    let alone = rewrite((f, f + 8), false).expect("one block is chosen");
    assert_eq!(alone.blocks_instrumented, 1);
    std::fs::remove_file(&output).unwrap();

    let err = rewrite((f, f + 8), true).expect_err("the hook takes the only block chosen");
    let msg = format!("{err:#}");
    assert!(msg.contains("leave no block to be patched"), "{msg}");
    assert!(!output.exists(), "a refused rewrite left an output");

    // Without coverage no block is patched whatever is chosen: there is nothing for the
    // choice to leave, and the hook is applied.
    let mut hooks_only = coverage_config(&original, &output);
    hooks_only.hooks = Some(hooks.clone());
    hooks_only.no_coverage = true;
    hooks_only.patch_filter.only = vec![(1, 2)];
    let applied = truant::rewrite(&hooks_only).expect("hooks alone, with a choice of no block");
    assert_eq!((applied.blocks_instrumented, applied.hooks_applied), (0, 1));
    std::fs::remove_file(&output).unwrap();

    // A choice of which something is left goes through, with the hook.
    let main = find_symbol_va(&original, "main").expect("symbol main");
    let both = rewrite((f.min(main), f.max(main) + 8), true).expect("blocks of main are left");
    assert!(both.blocks_instrumented >= 1);
    assert_same_behaviour(&original, &output, &[]);
}

/// The persistent-mode entry also displaces code; coverage must not patch inside it.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn coverage_inside_the_persistent_window_is_dropped() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = asm(dir.path(), "pers", HOOK_VS_COVERAGE);
    let f_va = find_symbol_va(&original, "f").expect("symbol f");
    let rewritten = dir.path().join("pers.out");

    let mut config = coverage_config(&original, &rewritten);
    config.persistent_addr = Some(f_va);
    truant::rewrite(&config).expect("persistent rewrite failed");

    // f is 14 bytes: test(2) jz(2) add(3) | imul(3) ret(1) xor(2) ret(1). The persistent
    // entry displaces the first seven; everything after must be untouched.
    let data = std::fs::read(&original).unwrap();
    let ctx = truant::elf::ElfContext::parse(&data).unwrap();
    let off = (f_va - ctx.text.va + ctx.text.offset) as usize;
    let after = std::fs::read(&rewritten).unwrap();
    assert_eq!(
        &data[off + 7..off + 14],
        &after[off + 7..off + 14],
        "code after the persistent window was overwritten"
    );
}

/// A hook whose window contains a loop head used to produce a binary that silently
/// computed the wrong answer. It is now refused, with the address to avoid.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn hook_window_containing_a_loop_head_is_refused() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = asm(dir.path(), "loop", HOOK_LOOP_HEAD);
    let hooks = write_hooks(dir.path(), "loop", &hook_toml(&["g"]));
    let mut config = coverage_config(&original, &dir.path().join("loop.out"));
    config.hooks = Some(hooks);
    config.no_coverage = true;
    let err = truant::rewrite(&config).expect_err("hooking a loop head must fail");
    let msg = format!("{err:#}");
    assert!(msg.contains("branches to"), "{msg}");
    assert!(
        !dir.path().join("loop.out").exists(),
        "no output may be left behind"
    );

    // A hook on an ordinary function entry in the same program still works.
    let hooks = write_hooks(dir.path(), "main", &hook_toml(&["main"]));
    let rewritten = dir.path().join("main.out");
    rewrite_no_cov(&original, &rewritten, &hooks);
    assert_same_behaviour(&original, &rewritten, &[]);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn overlapping_and_mid_instruction_hooks_are_refused() {
    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let original = asm(dir.path(), "olap", HOOK_LOOP_HEAD);
    let main_va = find_symbol_va(&original, "main").expect("symbol main");

    let refused = |name: &str, targets: &[String]| -> String {
        let refs: Vec<&str> = targets.iter().map(String::as_str).collect();
        let hooks = write_hooks(dir.path(), name, &hook_toml(&refs));
        let mut config = coverage_config(&original, &dir.path().join(format!("{name}.out")));
        config.hooks = Some(hooks);
        config.no_coverage = true;
        let err = truant::rewrite(&config).expect_err("must be refused");
        format!("{err:#}")
    };

    // main starts `sub rsp, 24` (4 bytes), so main+4 is an instruction boundary but its
    // window overlaps the one at main.
    let msg = refused(
        "overlap",
        &[format!("0x{main_va:x}"), format!("0x{:x}", main_va + 4)],
    );
    assert!(msg.contains("overlapping"), "{msg}");

    // main+1 is inside the first instruction.
    let msg = refused("middle", &[format!("0x{:x}", main_va + 1)]);
    assert!(msg.contains("start of an instruction"), "{msg}");
}

#[test]
fn empty_shellcode_is_rejected_when_the_config_is_read() {
    let dir = test_dir();
    let path = write_hooks(
        dir.path(),
        "empty",
        "[[hook]]\ntarget = \"f\"\nmode = \"pre\"\nshellcode = []\n",
    );
    let err = truant::hooks::parse_hook_config(&path).expect_err("empty shellcode must fail");
    assert!(format!("{err:#}").contains("shellcode"), "{err:#}");
}

/// With persistent mode on, the persistent data area sits before the hook data. The
/// companion library is told where the hook data is through `PatchResult`; it used to be
/// told an address that ignored the persistent area.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn hook_data_follows_the_persistent_data_area() {
    use truant::patcher::InstrumentationOptions;
    use truant::trampoline::{DATA_SIZE, PERSISTENT_DATA_SIZE};

    if !require_tools(&["gcc"]) {
        return;
    }
    let dir = test_dir();
    let binary = asm(dir.path(), "layout", HOOK_VS_COVERAGE);
    let f_va = find_symbol_va(&binary, "f").expect("symbol f");
    let toml = write_hooks(
        dir.path(),
        "layout",
        "[hooks]\nlibrary = \"/nonexistent/handlers.so\"\n\
         [[hook]]\ntarget = \"main\"\nmode = \"pre\"\nhandler = \"on_main\"\n",
    );

    let data = std::fs::read(&binary).unwrap();
    let ctx = truant::elf::ElfContext::parse(&data).unwrap();
    let config = truant::hooks::parse_hook_config(&toml).unwrap();
    let hooks = truant::hooks::resolve_hooks(&config, &data, &ctx, 5).unwrap();
    let options = |persistent: Option<u64>| InstrumentationOptions {
        enable_forkserver: false,
        enable_heap_san: false,
        persistent_addr: persistent,
        persistent_count: 10,
        defer: false,
        no_coverage: true,
        needed_library: None,
    };
    let tramp = truant::X86_64TrampolineGenerator::new();

    let plain =
        truant::elf_impl::patcher::patch(&ctx, &[], data.clone(), &options(None), &tramp, &hooks)
            .expect("patch without persistent mode");
    assert_eq!(plain.hook_data_va, plain.segment_va + DATA_SIZE);

    let persistent = truant::elf_impl::patcher::patch(
        &ctx,
        &[],
        data.clone(),
        &options(Some(f_va)),
        &tramp,
        &hooks,
    )
    .expect("patch with persistent mode");
    assert_eq!(
        persistent.hook_data_va,
        persistent.segment_va + DATA_SIZE + PERSISTENT_DATA_SIZE
    );
    // The hook data is the slot of the one handler and, behind it, the word by which the
    // companion library knows the object. The toggles follow.
    assert_eq!(
        persistent.hook_identity.map(|(va, _)| va),
        Some(persistent.hook_data_va + 8)
    );
    assert_eq!(persistent.toggle_data_va, persistent.hook_data_va + 16);
}
