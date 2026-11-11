//! Where a rewritten 64-bit PE file keeps the addresses of its library hook handlers.
//!
//! A hook whose handler lives in a library needs one pointer-sized slot in the added
//! section. The init code looks the handler up when the program starts and stores its
//! address in the slot; the hook's trampoline loads the address from the slot and calls it.
//! Both have to mean the same slot, and the slot has to be storage of its own: not part of
//! the coverage data or the persistent-mode data, and not on top of code.
//!
//! The tests read all of those addresses back out of the rewritten file by decoding it.
//! Nothing is run, so they need MinGW to build the input but no Wine.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use truant::pe::PeContext;
use truant::{RewriteConfig, rewrite};

/// `fuzz_one` is the function persistent mode loops over; the two other functions get a
/// library handler each. Built without optimisation, so every function starts with a
/// frame set-up that a patch can displace.
const SRC: &str = r#"
#include <stdio.h>
__declspec(dllexport) int fuzz_one(int n) {
    int total = 0;
    for (int i = 0; i < n; i++) total += (i % 3 == 0) ? i : 1;
    return total;
}
__declspec(dllexport) int hooked_a(int n) {
    int total = 1;
    for (int i = 0; i < n; i++) total += i ^ 5;
    return total;
}
__declspec(dllexport) int hooked_b(int n) {
    int total = 2;
    for (int i = 0; i < n; i++) total += i * 7;
    return total;
}
int main(int argc, char **argv) {
    (void)argv;
    printf("%d\n", fuzz_one(argc + 20) + hooked_a(argc) + hooked_b(argc));
    return 0;
}
"#;

const HOOKS: &str = r#"
[hooks]
library = "handlers.dll"

[[hook]]
target = "hooked_a"
mode = "pre"
handler = "on_a"

[[hook]]
target = "hooked_b"
mode = "pre"
handler = "on_b"
"#;

/// The address of the function that the PE file `data` exports as `name`.
fn export_of(data: &[u8], name: &str) -> u64 {
    let pe = goblin::pe::PE::parse(data).expect("goblin parses the file");
    let export = pe
        .exports
        .iter()
        .find(|e| e.name == Some(name))
        .unwrap_or_else(|| panic!("no export {name}"));
    pe.image_base + export.rva as u64
}

/// A rewritten image and the section the rewrite added to it.
struct Image {
    data: Vec<u8>,
    ctx: PeContext,
    /// The added section: where it starts and where it ends (virtual addresses).
    added: (u64, u64),
}

impl Image {
    fn load(path: &Path) -> Self {
        let data = std::fs::read(path).unwrap();
        let ctx = PeContext::parse(&data).expect("the rewritten file parses");
        let section = ctx
            .sections
            .iter()
            .find(|s| s.name == ".trcov")
            .expect("the rewrite adds a .trcov section");
        let added = (
            section.virtual_address,
            section.virtual_address + section.virtual_size,
        );
        Image { data, ctx, added }
    }

    /// The bytes of the file from `va` to the end of the file.
    fn bytes_at(&self, va: u64) -> &[u8] {
        let offset = truant::pe::va_to_file_offset_pe(va, &self.ctx)
            .unwrap_or_else(|| panic!("{va:#x} is not in the file"));
        &self.data[offset..]
    }

    fn decode_at(&self, va: u64) -> Instruction {
        let mut decoder = Decoder::with_ip(64, self.bytes_at(va), va, DecoderOptions::NONE);
        let instr = decoder.decode();
        assert!(!instr.is_invalid(), "undecodable instruction at {va:#x}");
        instr
    }

    /// The address of an exported function.
    fn export(&self, name: &str) -> u64 {
        export_of(&self.data, name)
    }

    /// Where the `jmp` that the rewrite put at `va` goes: the trampoline of a hook, or the
    /// persistent-mode wrapper.
    fn patched_jump_target(&self, va: u64) -> u64 {
        let instr = self.decode_at(va);
        assert_eq!(
            instr.mnemonic(),
            Mnemonic::Jmp,
            "{va:#x} was not patched with a jump"
        );
        let target = instr.near_branch_target();
        assert!(
            self.in_added_section(target),
            "the jump at {va:#x} does not go into the added section"
        );
        target
    }

    fn in_added_section(&self, va: u64) -> bool {
        va >= self.added.0 && va < self.added.1
    }

    /// Every instruction of the added section that can run once control is at `start`:
    /// both sides of a conditional jump, the target of a direct jump, and what follows a
    /// call. A path ends where it leaves the section, at an indirect jump or at a return.
    fn reachable_from(&self, start: u64) -> BTreeMap<u64, Instruction> {
        let mut seen = BTreeMap::new();
        let mut work = vec![start];
        while let Some(va) = work.pop() {
            if seen.contains_key(&va) || !self.in_added_section(va) {
                continue;
            }
            let instr = self.decode_at(va);
            match instr.flow_control() {
                FlowControl::Next | FlowControl::Call | FlowControl::IndirectCall => {
                    work.push(instr.next_ip());
                }
                FlowControl::ConditionalBranch => {
                    work.push(instr.next_ip());
                    work.push(instr.near_branch_target());
                }
                FlowControl::UnconditionalBranch => work.push(instr.near_branch_target()),
                _ => {}
            }
            seen.insert(va, instr);
        }
        seen
    }

    fn c_string_at(&self, va: u64) -> String {
        let bytes = self.bytes_at(va);
        let len = bytes.iter().position(|&b| b == 0).expect("unterminated");
        String::from_utf8_lossy(&bytes[..len]).into_owned()
    }

    /// The slots the init code fills, by handler name.
    ///
    /// The init code asks for each handler with `GetProcAddress(library, name)`: it loads
    /// the address of the name into rdx (`lea rdx, [rip + name]`) before the call, and
    /// stores the answer with `lea reg, [rip + slot]; mov [reg], rax`. A handler is looked
    /// up in more than one place (the usual path, and the one taken when there is no
    /// shared memory), so a name can have several stores; they are all reported.
    fn slots_the_init_code_fills(&self) -> BTreeMap<String, BTreeSet<u64>> {
        let code = self.reachable_from(self.ctx.entry_point);
        let mut slots: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
        let mut name = None;
        let mut previous: Option<&Instruction> = None;
        for instr in code.values() {
            let rip_relative_lea =
                instr.mnemonic() == Mnemonic::Lea && instr.is_ip_rel_memory_operand();
            if rip_relative_lea && instr.op0_register() == Register::RDX {
                name = Some(self.c_string_at(instr.ip_rel_memory_address()));
            }
            // mov [reg], rax, right behind the `lea reg, [rip + slot]`.
            if let Some(lea) = previous
                && lea.mnemonic() == Mnemonic::Lea
                && lea.is_ip_rel_memory_operand()
                && lea.next_ip() == instr.ip()
                && instr.mnemonic() == Mnemonic::Mov
                && instr.op0_kind() == OpKind::Memory
                && instr.memory_base() == lea.op0_register()
                && instr.memory_index() == Register::None
                && instr.memory_displacement64() == 0
                && instr.op1_register() == Register::RAX
            {
                let handler = name
                    .clone()
                    .expect("a handler address is stored before any name was looked up");
                slots
                    .entry(handler)
                    .or_default()
                    .insert(lea.ip_rel_memory_address());
            }
            previous = Some(instr);
        }
        slots
    }

    /// The slot the trampoline of the hook at `target` loads its handler from:
    /// `mov rax, [rip + slot]; call rax`.
    fn slot_the_trampoline_loads(&self, target: u64) -> u64 {
        let code = self.reachable_from(self.patched_jump_target(target));
        let mut loads = BTreeSet::new();
        let mut previous: Option<&Instruction> = None;
        for instr in code.values() {
            if let Some(load) = previous
                && load.mnemonic() == Mnemonic::Mov
                && load.op0_register() == Register::RAX
                && load.is_ip_rel_memory_operand()
                && load.next_ip() == instr.ip()
                && instr.mnemonic() == Mnemonic::Call
                && instr.op0_register() == Register::RAX
            {
                loads.insert(load.ip_rel_memory_address());
            }
            previous = Some(instr);
        }
        assert_eq!(
            loads.len(),
            1,
            "the trampoline of the hook at {target:#x} should call one handler: {loads:x?}"
        );
        loads.into_iter().next().unwrap()
    }
}

/// Rewrite the test program with both library hooks and, if asked, persistent mode on
/// `fuzz_one`. `None` when MinGW is missing.
fn rewrite_with_hooks(dir: &Path, persistent: bool) -> Option<Image> {
    if !common::mingw_available() {
        eprintln!("SKIP: x86_64-w64-mingw32-gcc is not installed");
        return None;
    }
    let exe = common::compile_pe_with(dir, "layout", SRC, 64, &["-O0"]).expect("MinGW compile");
    let hooks = common::write_hooks(dir, "layout", HOOKS);
    let output = dir.join("layout_out.exe");
    let persistent_addr = persistent.then(|| export_of(&std::fs::read(&exe).unwrap(), "fuzz_one"));
    let config = RewriteConfig {
        hooks: Some(hooks),
        persistent_addr,
        persistent_count: 100,
        ..common::coverage_config(&exe, &output)
    };
    let result = rewrite(&config).expect("the rewrite succeeds");
    assert_eq!(result.hooks_applied, 2);
    assert_eq!(result.persistent_mode, persistent);
    Some(Image::load(&output))
}

/// The checks that hold with and without persistent mode.
fn check_handler_slots(image: &Image) -> BTreeSet<u64> {
    let filled = image.slots_the_init_code_fills();
    assert_eq!(
        filled.keys().map(String::as_str).collect::<Vec<_>>(),
        ["on_a", "on_b"],
        "the init code looks up exactly the two handlers"
    );

    let mut slots = BTreeSet::new();
    for (target, handler) in [("hooked_a", "on_a"), ("hooked_b", "on_b")] {
        let loaded = image.slot_the_trampoline_loads(image.export(target));
        let stored = &filled[handler];
        assert_eq!(
            stored.iter().copied().collect::<Vec<_>>(),
            [loaded],
            "the init code stores the address of {handler} at {stored:x?}, but the trampoline \
             of the hook on {target} calls what is at {loaded:#x}"
        );
        slots.insert(loaded);
    }
    assert_eq!(slots.len(), 2, "each handler has a slot of its own");

    // The section starts with the coverage data (and the persistent-mode data, if any);
    // the init code, which is the image's entry point, follows them.
    let (section_start, section_end) = image.added;
    let init_code = image.ctx.entry_point;
    assert!(init_code > section_start && init_code < section_end);
    for &slot in &slots {
        assert!(
            slot >= init_code && slot + 8 <= section_end,
            "the slot at {slot:#x} is in the data in front of the init code \
             ({section_start:#x}..{init_code:#x}) or outside the section"
        );
        // A slot starts out empty. Bytes that are not zero belong to something else.
        assert_eq!(
            &image.bytes_at(slot)[..8],
            &[0u8; 8],
            "the slot at {slot:#x} is not empty in the file: it lies on top of something"
        );
    }

    // No instruction of the init code or of the two trampolines lies in a slot.
    let mut code = image.reachable_from(init_code);
    for target in ["hooked_a", "hooked_b"] {
        code.extend(image.reachable_from(image.patched_jump_target(image.export(target))));
    }
    for instr in code.values() {
        for &slot in &slots {
            assert!(
                instr.next_ip() <= slot || instr.ip() >= slot + 8,
                "the instruction at {:#x} overlaps the slot at {slot:#x}",
                instr.ip()
            );
        }
    }
    slots
}

#[test]
fn the_init_code_fills_the_slots_the_trampolines_call_through() {
    let td = common::test_dir();
    let Some(image) = rewrite_with_hooks(td.path(), false) else {
        return;
    };
    check_handler_slots(&image);
}

/// With persistent mode the section also holds the persistent-mode data (in front of the
/// init code) and the wrapper that the persistent function is redirected to. The handler
/// slots must still be the ones the init code fills, and must not share their bytes with
/// either of them.
#[test]
fn persistent_mode_does_not_move_the_handler_slots_away_from_the_init_code() {
    let td = common::test_dir();
    let Some(image) = rewrite_with_hooks(td.path(), true) else {
        return;
    };
    let slots = check_handler_slots(&image);

    // The wrapper starts where the patched persistent function jumps to.
    let wrapper = image.patched_jump_target(image.export("fuzz_one"));
    for &slot in &slots {
        assert!(
            wrapper < slot || wrapper >= slot + 8,
            "the persistent wrapper starts at {wrapper:#x}, inside the slot at {slot:#x}"
        );
    }
}
