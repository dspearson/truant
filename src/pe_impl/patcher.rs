use anyhow::{Context, Result, bail};

use crate::disasm::BasicBlock;
use crate::hook_trampoline::TargetAbi;
use crate::hooks::{self, HookSource, ResolvedHook};
use crate::patcher::{InstrumentationOptions, PatchResult};
use crate::pe::{PeContext, align_up};
use crate::traits::{BinaryContext, Patcher, TrampolineGenerator};
use crate::trampoline::{DATA_SIZE, PREV_LOC_OFFSET};

use super::code_builder::{CodeBuilder, Label, PeArch};
use super::reloc::{self, RelocTable, TrampolineNotes};

/// Information about a hook library to resolve directly in PE init code.
///
/// Instead of generating a companion DLL (which cannot be compiled on Linux
/// for Windows), we embed LoadLibraryA + GetProcAddress calls in the init
/// code to resolve handler symbols at runtime.
pub struct PeHookLibraryInfo {
    /// Library path (embedded as null-terminated ASCII string in the section).
    pub library_path: String,
    /// Handler symbol names and their data slot VAs.
    pub handlers: Vec<(String, u64)>,
}

/// PE-specific patcher implementing the Patcher trait.
///
/// Appends a `.trcov` section to the PE file containing coverage trampolines,
/// init code, and hook data. Updates PE headers accordingly.
pub struct PePatcher {
    tramp_gen: Box<dyn TrampolineGenerator>,
    /// Optional library path for hook handler resolution (embedded in PE init code).
    hook_library_path: Option<String>,
}

impl std::fmt::Debug for PePatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PePatcher")
            .field("tramp_gen", &self.tramp_gen)
            .field("hook_library_path", &self.hook_library_path)
            .finish()
    }
}

impl PePatcher {
    pub fn new(tramp_gen: Box<dyn TrampolineGenerator>) -> Self {
        Self {
            tramp_gen,
            hook_library_path: None,
        }
    }

    /// Set the hook library path for PE init code handler resolution.
    pub fn set_hook_library_path(&mut self, path: String) {
        self.hook_library_path = Some(path);
    }
}

/// PE section header characteristics.
const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

/// Size of a PE section header entry (40 bytes).
const SECTION_HEADER_SIZE: usize = 40;

/// PE persistent mode data area (200 bytes).
///
/// Layout:
///   +0:   first_pass (u8, init=1)
///   +4:   counter (u32)
///   +8:   save_regs[16 x 8] (128 bytes: rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8-r15)
///   +136: save_ret_addr (u64)
///   +144: save_rsp (u64)
///   +152: ReadFile_ptr (u64, resolved by init code)
///   +160: WriteFile_ptr (u64, resolved by init code)
///   +168: ExitProcess_ptr (u64, resolved by init code)
///   +176: padding (24 bytes)
const PE_PERSISTENT_DATA_SIZE: u64 = 200;

/// PE32 persistent mode data area (64 bytes).
///
/// Layout:
///   +0:   first_pass (u8, init=1)
///   +4:   counter (u32)
///   +8:   save_regs[8 x 4] (32 bytes: eax, ecx, edx, ebx, esp, ebp, esi, edi)
///   +40:  save_ret_addr (u32)
///   +44:  save_esp (u32)
///   +48:  ReadFile_ptr (u32, resolved by init code)
///   +52:  WriteFile_ptr (u32, resolved by init code)
///   +56:  ExitProcess_ptr (u32, resolved by init code)
///   +60:  padding (4 bytes)
const PE32_PERSISTENT_DATA_SIZE: u64 = 64;

// The frame of the init code, the code that runs in front of the original entry point.
//
// x64: `push rbp; mov rbp, rsp`, seven more callee-saved pushes (rbx, rsi, rdi, r12-r15),
// then `sub rsp, X64_LOCALS`, so rsp is `rbp - X64_SAVED_REGS_BYTES - X64_LOCALS` once the
// prologue has run. The shared-memory name "afl_shm_<id>" is built at `[rsp + X64_NAME_RSP]`
// in that state, and the OpenFileMappingA call addresses it from rbp. Both numbers come from
// the same constants: they once disagreed by 8 (the call counted `push rbp` twice), so the
// call looked for a name that began 8 bytes before the real one, and PE64 coverage never
// attached to the shared memory.
const X64_SAVED_REGS_BYTES: i32 = 7 * 8;
const X64_LOCALS: u32 = 568;
const X64_NAME_RSP: i32 = 32;
const X64_NAME_RBP: i32 = X64_NAME_RSP - X64_SAVED_REGS_BYTES - X64_LOCALS as i32;
// x86: `push ebp; push ebx; push esi; push edi; mov ebp, esp; sub esp, X86_LOCALS`. The saved
// registers are at and above ebp, and everything the code keeps in the frame is addressed below
// it: the pointers and counters in `[ebp - 4]` .. `[ebp - X86_LOWEST_SLOT]`, the name buffer at
// `[ebp + X86_NAME_EBP]`. (`mov ebp, esp` once came before the three pushes, which put those
// first slots on top of the saved ebx, esi and edi. The entry point's caller then got other
// values back in its callee-saved registers, which a DLL's caller does not survive.)
const X86_LOCALS: u32 = 128;
const X86_NAME_EBP: i32 = -128;
const X86_LOWEST_SLOT: i32 = 0x20;
// The name is "afl_shm_" and a decimal u64 id, and a terminator: 8 + 20 + 1 bytes.
const SHM_NAME_MAX: i32 = 8 + 20 + 1;
// The name buffer has to fit in the locals, and the displacement in a `disp8`.
const _: () = {
    assert!(X64_NAME_RSP >= 0 && X64_NAME_RSP <= 127);
    assert!(X64_NAME_RSP + SHM_NAME_MAX <= X64_LOCALS as i32);
    assert!(X64_NAME_RBP >= -(X64_SAVED_REGS_BYTES + X64_LOCALS as i32));
    assert!(X86_NAME_EBP >= -(X86_LOCALS as i32));
    assert!(X86_NAME_EBP + SHM_NAME_MAX <= -X86_LOWEST_SLOT);
    assert!(X86_LOWEST_SLOT < X86_LOCALS as i32);
};

/// The x86 page size: the smallest SectionAlignment of an image the loader maps section by section.
const PAGE_SIZE: u64 = 0x1000;

/// Largest `.trcov` section the generated code can address: it refers to its own data with
/// 32-bit displacements, and a section this size is already far beyond any real target.
const MAX_SECTION_SIZE: u64 = 0x4000_0000;

/// A header field value as `u32`, or an error that names the field.
fn u32_field(value: u64, what: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| anyhow::anyhow!("{what} (0x{value:x}) does not fit in a 32-bit PE field"))
}

/// Check that the new section fits and can be reached from every site that gets patched.
///
/// Each patched block, hook and persistent entry is overwritten with a `JMP rel32` into the
/// new section, and the trampolines jump back the same way. An image whose sections are
/// spread over more than 2 GiB (or a huge hostile section size) would otherwise get jumps
/// whose displacement silently wraps.
fn check_layout(
    ctx: &PeContext,
    new_section_va: u64,
    section_size: u64,
    hooks: &[ResolvedHook],
    persistent_addr: Option<u64>,
) -> Result<()> {
    if section_size > MAX_SECTION_SIZE {
        bail!(
            "the rewritten code would take {section_size} bytes, more than the {MAX_SECTION_SIZE} \
             bytes a PE section of generated code can address"
        );
    }
    let section_end = new_section_va
        .checked_add(section_size)
        .ok_or_else(|| anyhow::anyhow!("the new section would wrap around the address space"))?;
    if !ctx.is_64bit && section_end > u64::from(u32::MAX) {
        bail!(
            "the new section would end at 0x{section_end:x}, beyond the 4 GiB a 32-bit image \
             can address"
        );
    }

    let mut lo = ctx.text.va;
    let mut hi = ctx.text.va.saturating_add(ctx.text.size);
    let mut include = |va: u64, len: u64| {
        lo = lo.min(va);
        hi = hi.max(va.saturating_add(len));
    };
    if ctx.entry_point > ctx.image_base {
        include(ctx.entry_point, 1);
    }
    for hook in hooks {
        include(hook.target_va, hook.displaced_len as u64);
    }
    if let Some(p) = persistent_addr {
        include(p, 16);
    }
    crate::addr::check_reach(lo, hi, new_section_va, section_end)
        .context("cannot place the rewritten code in reach of the original")
}

// Auto-stripping of expendable section headers is provided by
// crate::pe::strip_expendable_section_headers.

impl Patcher for PePatcher {
    fn patch(
        &self,
        ctx: &dyn BinaryContext,
        blocks: &[BasicBlock],
        data: Vec<u8>,
        opts: &InstrumentationOptions,
        hooks: &[ResolvedHook],
    ) -> Result<PatchResult> {
        let pe_ctx = ctx
            .as_any()
            .downcast_ref::<crate::pe_impl::context::PeBinaryContext>()
            .ok_or_else(|| anyhow::anyhow!("PePatcher requires PeBinaryContext"))?;

        patch_pe(
            pe_ctx.inner(),
            blocks,
            data,
            opts,
            &*self.tramp_gen,
            hooks,
            self.hook_library_path.as_ref(),
        )
    }
}

/// Filter and sort basic blocks, removing overlapping ones.
fn filter_and_sort_blocks(blocks: &[BasicBlock]) -> Vec<&BasicBlock> {
    let mut sorted: Vec<&BasicBlock> = blocks.iter().collect();
    sorted.sort_by_key(|b| b.va);
    let mut filtered: Vec<&BasicBlock> = Vec::with_capacity(sorted.len());
    for block in &sorted {
        if let Some(prev) = filtered.last()
            && block.va < prev.va + prev.displaced_len as u64
        {
            continue;
        }
        filtered.push(block);
    }
    if filtered.len() < sorted.len() {
        tracing::info!(
            "removed {} overlapping blocks ({} -> {})",
            sorted.len() - filtered.len(),
            sorted.len(),
            filtered.len(),
        );
    }
    filtered
}

/// Build the section data buffer containing init code, trampolines, persistent data,
/// hook data, shellcode blobs, and hook trampolines.
#[allow(clippy::too_many_arguments)]
fn build_section_data(
    section_raw_size: u64,
    new_section_va: u64,
    init_va: u64,
    init_code: &crate::trampoline::InitCode,
    trampolines: &[(&BasicBlock, crate::trampoline::Trampoline)],
    persistent_data_va: Option<u64>,
    persistent_wrapper: Option<crate::trampoline::PersistentWrapper>,
    persistent_wrapper_va: Option<u64>,
    toggle_data_va: u64,
    resolved_hooks: &[ResolvedHook],
    shellcode_blobs: &[(u64, Vec<u8>)],
    hook_trampolines: &[(usize, crate::trampoline::Trampoline)],
    return_trampolines: &[crate::trampoline::Trampoline],
) -> Vec<u8> {
    let mut section_data = vec![0u8; section_raw_size as usize];
    if !init_code.code.is_empty() {
        let init_offset = (init_va - new_section_va) as usize;
        section_data[init_offset..init_offset + init_code.code.len()]
            .copy_from_slice(&init_code.code);
    }
    for (_, tramp) in trampolines {
        let offset = (tramp.va - new_section_va) as usize;
        section_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
    }
    if let Some(p_data_va) = persistent_data_va {
        let p_offset = (p_data_va - new_section_va) as usize;
        section_data[p_offset] = 1;
    }
    if let Some(wrapper) = persistent_wrapper {
        let w_va = persistent_wrapper_va.expect("persistent_wrapper_va must be set");
        let w_offset = (w_va - new_section_va) as usize;
        section_data[w_offset..w_offset + wrapper.code.len()].copy_from_slice(&wrapper.code);
    }
    for hook in resolved_hooks {
        let offset = (toggle_data_va - new_section_va) as usize + hook.toggle_index;
        if offset < section_data.len() {
            section_data[offset] = if hook.initial_enabled { 1 } else { 0 };
        }
    }
    for (sc_va, sc_bytes) in shellcode_blobs {
        let offset = (*sc_va - new_section_va) as usize;
        section_data[offset..offset + sc_bytes.len()].copy_from_slice(sc_bytes);
    }
    for (_, tramp) in hook_trampolines {
        let offset = (tramp.va - new_section_va) as usize;
        section_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
    }
    for tramp in return_trampolines {
        let offset = (tramp.va - new_section_va) as usize;
        section_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
    }
    section_data
}

/// Overwrite `len` bytes at file offset `fo` with `branch`, padded with NOPs. Fails if the
/// window is not inside the file.
fn write_branch(data: &mut [u8], fo: u64, len: usize, branch: &[u8]) -> Result<()> {
    let window = usize::try_from(fo)
        .ok()
        .and_then(|start| Some(start..start.checked_add(len.max(branch.len()))?))
        .filter(|w| w.end <= data.len())
        .ok_or_else(|| anyhow::anyhow!("file offset 0x{fo:x} is outside the file"))?;
    data[window.start..window.start + branch.len()].copy_from_slice(branch);
    data[window.start + branch.len()..window.end].fill(0x90);
    Ok(())
}

/// Patch basic blocks with JMP rel32 to their trampolines. Returns how many blocks were
/// patched and how many had to be skipped.
fn patch_coverage_blocks(
    data: &mut [u8],
    trampolines: &[(&BasicBlock, crate::trampoline::Trampoline)],
    tramp_gen: &dyn TrampolineGenerator,
) -> Result<(usize, usize)> {
    let mut patched = 0;
    let mut skipped = 0;
    for (block, tramp) in trampolines {
        let branch = tramp_gen
            .encode_branch(block.va, tramp.va)
            .with_context(|| format!("failed to encode branch at 0x{:x}", block.va))?;
        match write_branch(data, block.file_offset, block.displaced_len, &branch) {
            Ok(()) => patched += 1,
            Err(e) => {
                tracing::warn!("block at 0x{:x}: {e}, skipping", block.va);
                skipped += 1;
            }
        }
    }
    Ok((patched, skipped))
}

/// Patch hook targets with JMP rel32 to hook trampolines.
///
/// Hooks that share a target are chained into one trampoline and patched once; the result is
/// the number of hooks that are now active, so a chain of three counts three. A hook that
/// cannot be patched is an error: the user asked for it.
fn patch_hook_targets(
    data: &mut [u8],
    resolved_hooks: &[ResolvedHook],
    hook_trampolines: &[(usize, crate::trampoline::Trampoline)],
    tramp_gen: &dyn TrampolineGenerator,
) -> Result<usize> {
    let mut hooks_applied = 0;
    for (i, tramp) in hook_trampolines {
        let hook = &resolved_hooks[*i];
        let branch = tramp_gen
            .encode_branch(hook.target_va, tramp.va)
            .with_context(|| {
                format!(
                    "hook at 0x{:x}: cannot branch to its trampoline",
                    hook.target_va
                )
            })?;
        write_branch(data, hook.file_offset, hook.displaced_len, &branch)
            .with_context(|| format!("hook at 0x{:x} cannot be patched", hook.target_va))?;
        hooks_applied += resolved_hooks
            .iter()
            .filter(|h| h.target_va == hook.target_va)
            .count();
        tracing::info!(
            "hook: patched 0x{:x} -> trampoline 0x{:x} (mode={:?})",
            hook.target_va,
            tramp.va,
            hook.mode,
        );
    }
    Ok(hooks_applied)
}

/// Patch the persistent address with JMP rel32 to persistent wrapper.
fn patch_persistent_addr(
    data: &mut [u8],
    ctx: &PeContext,
    persistent_addr: Option<u64>,
    persistent_wrapper_va: Option<u64>,
    persistent_displaced_len: usize,
    tramp_gen: &dyn TrampolineGenerator,
) -> Result<()> {
    if let (Some(p_addr), Some(wrapper_va)) = (persistent_addr, persistent_wrapper_va) {
        let branch = tramp_gen
            .encode_branch(p_addr, wrapper_va)
            .with_context(|| format!("failed to encode persistent branch at 0x{:x}", p_addr))?;
        let fo = crate::pe::va_to_file_offset_pe(p_addr, ctx)
            .ok_or_else(|| anyhow::anyhow!("persistent_addr 0x{:x} has no file mapping", p_addr))?;
        write_branch(data, fo as u64, persistent_displaced_len, &branch)
            .with_context(|| format!("persistent_addr 0x{p_addr:x} cannot be patched"))?;
    }
    Ok(())
}

/// Why a rewritten image has to stay at its preferred base: what
/// [`relocations_survive_the_rewrite`] found, in the words the user is told it in.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Pinned {
    /// Hooks are applied.
    Hooks,
    /// The inline heap sanitiser is written into the image.
    HeapSanitiser,
    /// A 32-bit image gets the wrapper of persistent mode.
    PersistentWrapper,
    /// The base relocations of the image cannot be carried over.
    Relocations(reloc::Refused),
    /// The header of the added section only fits in the place of the header of `.reloc`.
    NoHeaderRoom,
}

impl std::fmt::Display for Pinned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Pinned::Hooks => f.write_str(
                "hooks are applied, and a hook trampoline or a shellcode blob may hold an \
                 absolute address",
            ),
            Pinned::HeapSanitiser => f.write_str(
                "--heap-san writes allocator wrappers into the image, which may hold absolute \
                 addresses",
            ),
            Pinned::PersistentWrapper => f.write_str(
                "the wrapper that persistent mode adds to a 32-bit image holds absolute \
                 addresses",
            ),
            Pinned::Relocations(refused) => write!(f, "{refused}"),
            Pinned::NoHeaderRoom => f.write_str(
                "the header area has room for the header of .trcov only in the place of the \
                 header of .reloc",
            ),
        }
    }
}

/// What the rewrite needs to know to say what becomes of the base relocations.
struct RelocationInputs<'a> {
    opts: &'a InstrumentationOptions,
    resolved_hooks: &'a [ResolvedHook],
    /// The image before anything is patched.
    data: &'a [u8],
    trampolines: &'a [(&'a BasicBlock, crate::trampoline::Trampoline)],
    trampoline_notes: &'a [TrampolineNotes],
    init_code: &'a PeInitCode,
    /// The window persistent mode patches: `(address, length)`.
    persistent_window: Option<(u64, usize)>,
    /// Where the added section starts, and the first free address in it.
    section_va: u64,
    free_va: u64,
}

/// Can the rewritten image keep base relocations, so the loader can still put it anywhere?
/// `Ok(None)`: yes, the ones it has. `Ok(Some(table))`: yes, with this new table, which
/// has to be put at the address it was laid out for. `Err` says why not.
///
/// A rewrite disturbs the relocations of an image in two ways (see [`reloc`]): it moves
/// instructions that hold relocated words into trampolines, and in a 32-bit image the code
/// it adds has absolute addresses of its own. Both are accounted for by [`reloc::plan`]:
/// the entries of the moved words move along, the generators of the added code report
/// their absolute words, and the image gets a new table if anything changed. Nothing a
/// 64-bit rewrite adds needs a fixup (the init code, the coverage trampolines and the
/// persistent wrapper address the data area, their own strings and each other RIP-relative,
/// the patched branches are rel32, and the only `imm64` in the init code spells
/// "afl_shm_"), so a 64-bit image usually keeps the table it has.
///
/// What is not accounted for still turns the dynamic base off:
///
/// * hooks or the inline heap sanitiser, whose trampolines and shellcode blobs may hold an
///   absolute address the patcher never sees;
/// * persistent mode in a 32-bit image, whose wrapper holds absolute addresses that nothing
///   reports (the library refuses such a rewrite before the patcher runs; this is for a
///   caller that gets here all the same), and a relocation in the window that persistent
///   mode patches in a 64-bit one;
/// * a relocation table that cannot be read exactly, or an entry in a patched window whose
///   place in the trampoline cannot be told exactly ([`reloc::Refusal`]).
///
/// A third way to lose them is decided by the caller: no room for the header of the added
/// section except in the place of the header of `.reloc`.
fn relocations_survive_the_rewrite(
    ctx: &PeContext,
    inputs: &RelocationInputs<'_>,
) -> std::result::Result<Option<RelocTable>, Pinned> {
    if !inputs.resolved_hooks.is_empty() {
        return Err(Pinned::Hooks);
    }
    if inputs.opts.enable_heap_san {
        return Err(Pinned::HeapSanitiser);
    }
    if !ctx.is_64bit && inputs.persistent_window.is_some() {
        return Err(Pinned::PersistentWrapper);
    }
    let plan = reloc::plan(&reloc::Rewrite {
        ctx,
        data: inputs.data,
        trampolines: inputs.trampolines,
        notes: inputs.trampoline_notes,
        init_va: inputs.init_code.va,
        init_absolute_words: &inputs.init_code.absolute_words,
        opaque_window: inputs.persistent_window,
        section_va: inputs.section_va,
    })
    .map_err(Pinned::Relocations)?;
    Ok(match plan {
        reloc::Plan::Unchanged => None,
        reloc::Plan::Rebuilt(fixups) => Some(RelocTable::new(&fixups, inputs.free_va)),
    })
}

/// `IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE`: the loader may put the image anywhere.
const DYNAMIC_BASE: u16 = 0x0040;
/// `IMAGE_FILE_RELOCS_STRIPPED` in the file header: the image has no base relocations and
/// has to be loaded at its preferred base.
const RELOCS_STRIPPED: u16 = 0x0001;

/// File offset of the `DllCharacteristics` field of the optional header.
fn dll_characteristics_offset(ctx: &PeContext) -> usize {
    if ctx.is_64bit {
        ctx.optional_header_offset as usize + 24 + 46
    } else {
        ctx.optional_header_offset as usize + 28 + 42
    }
}

/// Does the image, as `data` holds it, say that it can be loaded somewhere else than at its
/// preferred base: by the dynamic base flag, or by having base relocations?
fn is_relocatable(data: &[u8], ctx: &PeContext) -> bool {
    let flags = dll_characteristics_offset(ctx);
    let dynamic_base = data
        .get(flags..flags + 2)
        .is_some_and(|b| u16::from_le_bytes([b[0], b[1]]) & DYNAMIC_BASE != 0);
    dynamic_base || crate::pe::base_relocation_directory(data, ctx) != (0, 0)
}

/// Tell the user that the image they get is tied to one address, and why. Nothing else
/// does: the output looks like the input, and the difference only shows when the loader
/// wants to put the image somewhere else.
fn warn_pinned(ctx: &PeContext, reason: &Pinned) {
    let base = ctx.image_base;
    if ctx.is_dll {
        tracing::warn!(
            "the rewritten DLL only works at its preferred base 0x{base:x}: {reason}. Its base \
             relocations are removed and the dynamic base (ASLR) is turned off. A process in \
             which that address is already taken can no longer use the DLL: the loader \
             refuses it, or moves it without relocating it"
        );
    } else {
        tracing::warn!(
            "the rewritten program is fixed to its preferred base 0x{base:x}: {reason}. Its \
             base relocations are removed and the dynamic base (ASLR) is turned off"
        );
    }
}

/// Update PE headers: NumberOfSections, SizeOfImage, CheckSum, and optionally EntryPoint.
/// Update PE headers after adding the .trcov section.
///
/// Uses `PatchSet` for overlap-checked, typed field writes — the same class
/// of bug that produced the PE32 SizeOfImage/CheckSum offset error is now
/// caught at patch-build time rather than producing a silently corrupt binary.
#[allow(clippy::too_many_arguments)]
fn update_pe_headers(
    data: &mut [u8],
    ctx: &PeContext,
    new_section_rva: u64,
    section_virtual_size: u64,
    section_alignment: u64,
    need_init_code: bool,
    init_code: &crate::trampoline::InitCode,
    current_section_count: usize,
    keep_relocations: bool,
) -> Result<()> {
    use crate::binary_patch::PatchSet;

    let mut ps = PatchSet::new();

    let new_num_sections =
        u16::try_from(current_section_count + 1).context("too many sections to add another one")?;
    ps.write_u16(
        ctx.number_of_sections_field_offset as usize,
        new_num_sections,
        "NumberOfSections",
    );

    let new_size_of_image = new_section_rva
        .checked_add(align_up(section_virtual_size, section_alignment))
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| anyhow::anyhow!("the rewritten image would be larger than 4 GiB"))?;
    ps.write_u32(
        ctx.size_of_image_field_offset as usize,
        new_size_of_image,
        "SizeOfImage",
    );

    ps.zero(ctx.checksum_field_offset as usize, 4, "CheckSum");

    if need_init_code {
        let new_entry_rva = init_code
            .entry_va
            .checked_sub(ctx.image_base)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| anyhow::anyhow!("the init code entry is not a valid RVA"))?;
        ps.write_u32(
            ctx.entry_point_field_offset as usize,
            new_entry_rva,
            "AddressOfEntryPoint",
        );
    }

    // An image whose base relocations the rewrite could not keep right cannot be moved any
    // more: take the dynamic base away and leave the loader no relocations to apply, so
    // that it maps the image where the rewritten code expects it.
    // See `relocations_survive_the_rewrite` for when that happens.
    if !keep_relocations {
        // Clear IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE.
        let dll_chars_off = dll_characteristics_offset(ctx);
        if dll_chars_off + 2 <= data.len() {
            let old = u16::from_le_bytes([data[dll_chars_off], data[dll_chars_off + 1]]);
            ps.write_u16(dll_chars_off, old & !DYNAMIC_BASE, "DllCharacteristics");
        }

        // Zero the base relocation directory entry, if the image has one: an optional
        // header with fewer than six data directories ends in front of it, and the bytes
        // at that offset belong to the section table.
        if let Ok(reloc_dd_off) = crate::pe::data_directory_offset(data, ctx, 5) {
            ps.zero(reloc_dd_off, 8, "BaseRelocationDirectory");
        }

        // Say in the file header that the relocations are gone. A loader that cannot give
        // the image its preferred base then refuses it. With only the directory emptied,
        // Wine maps a DLL somewhere else as it is, and the first absolute address it uses
        // crashes the process.
        let characteristics_off = ctx.coff_header_offset as usize + 18;
        if characteristics_off + 2 <= data.len() {
            let old =
                u16::from_le_bytes([data[characteristics_off], data[characteristics_off + 1]]);
            ps.write_u16(
                characteristics_off,
                old | RELOCS_STRIPPED,
                "Characteristics",
            );
        }
    }

    // Apply all patches with overlap and bounds detection.
    ps.apply(data).context("cannot update the PE headers")
}

/// Orchestrate PE patching:
/// 1. Compute new section layout
/// 2. Generate PE init code + trampolines
/// 3. Insert `.trcov` section header
/// 4. Redirect entry point
/// 5. Patch basic blocks with JMP rel32
/// 6. Append section data
/// 7. Update PE headers
fn patch_pe(
    ctx: &PeContext,
    blocks: &[BasicBlock],
    mut data: Vec<u8>,
    opts: &InstrumentationOptions,
    tramp_gen: &dyn TrampolineGenerator,
    resolved_hooks: &[ResolvedHook],
    hook_library_path: Option<&String>,
) -> Result<PatchResult> {
    let no_coverage = opts.no_coverage;
    let persistent_addr = opts.persistent_addr;
    let persistent_count = opts.persistent_count;
    if let Some(addr) = persistent_addr
        && ctx.is_dll
    {
        bail!(
            "persistent mode is not supported for a DLL (--persistent-addr 0x{addr:x}): the \
             loop runs in the process that owns the image, so rewrite the executable instead"
        );
    }
    if blocks.is_empty() && !no_coverage && resolved_hooks.is_empty() {
        bail!("no basic blocks to instrument");
    }

    // Sort blocks by VA and remove overlapping ones.
    let blocks = filter_and_sort_blocks(blocks);

    let section_alignment = ctx.section_alignment as u64;
    let file_alignment = ctx.file_alignment as u64;

    // Compute new section VA: aligned after highest existing VA.
    // Use RVA (relative to image base) for PE internal calculations.
    let highest_rva_end = ctx.highest_va_end - ctx.image_base;
    let new_section_rva = align_up(highest_rva_end, section_alignment);
    let new_section_va = ctx.image_base + new_section_rva;

    // Layout within the new section:
    // [data area: 16 bytes] [persistent_data: 200 bytes if persistent]
    // [init code] [trampoline_0] ... [trampoline_N] [hook data slots]
    // [persistent_wrapper] [toggle bytes] [return slots] [shellcode blobs] [hook trampolines]
    let data_va = new_section_va;
    let use_persistent = persistent_addr.is_some();

    // If even the start of the new section is out of reach, nothing generated for it can be
    // jumped to: say so now, before any code is built.
    check_layout(ctx, new_section_va, 0, resolved_hooks, persistent_addr)?;
    // An image with a SectionAlignment below the page size is mapped the way it is laid out in
    // the file: every section's RVA is its file offset. A section appended to it is only valid
    // where the two coincide.
    if section_alignment < PAGE_SIZE {
        let raw_offset = align_up(data.len() as u64, file_alignment);
        if raw_offset != new_section_rva {
            bail!(
                "SectionAlignment 0x{section_alignment:x} is below the page size, so the image \
                 is mapped as it is in the file, and a new section would sit at file offset \
                 0x{raw_offset:x} but RVA 0x{new_section_rva:x}"
            );
        }
    }
    let persistent_data_va = if use_persistent {
        Some(data_va + DATA_SIZE)
    } else {
        None
    };
    let persistent_area_size = if use_persistent {
        if ctx.is_64bit {
            PE_PERSISTENT_DATA_SIZE
        } else {
            PE32_PERSISTENT_DATA_SIZE
        }
    } else {
        0
    };
    let init_va = data_va + DATA_SIZE + persistent_area_size;

    // Generate init code (PE-specific: GetEnvironmentVariableA + OpenFileMappingA + MapViewOfFile).
    let init_code;
    let mut trampolines: Vec<(&BasicBlock, crate::trampoline::Trampoline)> = Vec::new();
    // What the generator said about each trampoline, in the same order.
    let mut trampoline_notes: Vec<TrampolineNotes> = Vec::new();
    let mut blocks_skipped = 0;
    let mut current_va;

    let num_hook_slots = hooks::count_library_hooks(resolved_hooks);

    let has_lib_hooks = num_hook_slots > 0;
    // Library hooks need init code to run even in no-coverage mode,
    // because LoadLibraryA + GetProcAddress must be called to resolve handlers.
    let need_init_code = !no_coverage || has_lib_hooks;
    // The address of the hook data slots that the init code was generated with, if it
    // fills any (see `hook_data_va` below).
    let mut init_hook_data_va: Option<u64> = None;

    if !need_init_code {
        init_code = PeInitCode {
            init: crate::trampoline::InitCode {
                va: init_va,
                code: Vec::new(),
                entry_va: init_va,
            },
            absolute_words: Vec::new(),
        };
        current_va = init_va;
    } else {
        // Two-pass init code generation when library hooks are present:
        // 1. Generate without hooks to measure trampoline layout
        // 2. Re-generate with hooks using the now-known hook_data_va
        //
        // Collect library hook handler info for building PeHookLibraryInfo.
        let handler_protos: Vec<(String, usize)> = resolved_hooks
            .iter()
            .filter_map(|h| {
                if let HookSource::LibrarySymbol {
                    ref name,
                    data_slot_index,
                } = h.source
                {
                    Some((name.clone(), data_slot_index))
                } else {
                    None
                }
            })
            .collect();
        let has_lib_hooks = !handler_protos.is_empty();

        // Dispatch 32-bit vs 64-bit init code generation.
        let arch = if ctx.is_64bit {
            PeArch::X64
        } else {
            PeArch::X86
        };
        let entry = PeEntry::of(ctx)?;
        let gen_init = |va, dv, hl: Option<&PeHookLibraryInfo>, pdv| {
            generate_pe_init_code_impl(va, dv, entry, hl, pdv, arch)
        };

        // Pass 1: generate init code without hook resolution to get base size.
        let init_pass1 = gen_init(init_va, data_va, None, persistent_data_va)
            .context("failed to generate PE init code")?;

        // Compute trampoline layout using pass-1 init code size.
        let mut trampolines_start_va = init_va + init_pass1.code.len() as u64;
        trampolines_start_va = align_up(trampolines_start_va, 16);

        // Helper: generate a trampoline, dispatching 32-bit vs 64-bit. The 64-bit generator
        // is shared with the other formats and has nothing to say about its code: it holds
        // no absolute address, and where it put the displaced instructions is found by
        // looking for them.
        let gen_tramp = |va: u64,
                         dv: u64,
                         block: &crate::disasm::BasicBlock|
         -> Result<(crate::trampoline::Trampoline, TrampolineNotes)> {
            if ctx.is_64bit {
                let tramp = tramp_gen.generate_trampoline(va, dv, block)?;
                Ok((tramp, TrampolineNotes::default()))
            } else {
                generate_trampoline_pe32(va, dv, block)
            }
        };

        trampolines.reserve(blocks.len());
        current_va = trampolines_start_va;

        for &block in &blocks {
            match gen_tramp(current_va, data_va, block) {
                Ok((tramp, notes)) => {
                    current_va += tramp.code.len() as u64;
                    current_va = align_up(current_va, 8);
                    trampolines.push((block, tramp));
                    trampoline_notes.push(notes);
                }
                Err(e) => {
                    crate::patcher::report_skipped_block(blocks_skipped, block.va, &e);
                    blocks_skipped += 1;
                }
            }
        }

        if trampolines.is_empty() && !blocks.is_empty() {
            bail!("all basic blocks failed trampoline generation");
        }

        // Now we know where hook data starts. If there are library hooks,
        // re-generate init code with hook resolution embedded.
        if has_lib_hooks {
            // hook_data_va is right after the last trampoline.
            let hook_data_va_est = current_va;
            let hook_lib_info = PeHookLibraryInfo {
                library_path: hook_library_path.cloned().unwrap_or_default(),
                handlers: handler_protos
                    .iter()
                    .map(|(name, slot_idx)| {
                        (name.clone(), hook_data_va_est + (*slot_idx as u64) * 8)
                    })
                    .collect(),
            };

            let init_pass2 = gen_init(init_va, data_va, Some(&hook_lib_info), persistent_data_va)
                .context("failed to generate PE init code with hook resolution")?;

            // If pass-2 init code is a different size, we need to re-layout trampolines.
            if init_pass2.code.len() != init_pass1.code.len() {
                trampolines.clear();
                trampoline_notes.clear();
                blocks_skipped = 0;
                let mut tramp_start = init_va + init_pass2.code.len() as u64;
                tramp_start = align_up(tramp_start, 16);
                current_va = tramp_start;

                for &block in &blocks {
                    match gen_tramp(current_va, data_va, block) {
                        Ok((tramp, notes)) => {
                            current_va += tramp.code.len() as u64;
                            current_va = align_up(current_va, 8);
                            trampolines.push((block, tramp));
                            trampoline_notes.push(notes);
                        }
                        Err(e) => {
                            crate::patcher::report_skipped_block(blocks_skipped, block.va, &e);
                            blocks_skipped += 1;
                        }
                    }
                }

                if trampolines.is_empty() && !blocks.is_empty() {
                    bail!("all basic blocks failed trampoline generation");
                }

                // hook_data_va may have shifted — do a third pass if needed.
                let hook_data_va_final = current_va;
                if hook_data_va_final != hook_data_va_est {
                    let hook_lib_final = PeHookLibraryInfo {
                        library_path: hook_lib_info.library_path.clone(),
                        handlers: handler_protos
                            .iter()
                            .map(|(name, slot_idx)| {
                                (name.clone(), hook_data_va_final + (*slot_idx as u64) * 8)
                            })
                            .collect(),
                    };
                    let init_pass3 =
                        gen_init(init_va, data_va, Some(&hook_lib_final), persistent_data_va)
                            .context("failed to generate PE init code (pass 3)")?;

                    // Size must match pass2 since hook info hasn't changed (only VAs in
                    // embedded data, which are fixed-size). If not, bail.
                    if init_pass3.code.len() != init_pass2.code.len() {
                        bail!(
                            "PE init code size changed between passes ({} -> {} bytes)",
                            init_pass2.code.len(),
                            init_pass3.code.len(),
                        );
                    }
                    init_code = init_pass3;
                } else {
                    init_code = init_pass2;
                }
                init_hook_data_va = Some(hook_data_va_final);
            } else {
                init_code = init_pass2;
                init_hook_data_va = Some(hook_data_va_est);
            }
        } else {
            init_code = init_pass1;
        }
    }

    // The slots that hold the addresses of the library handlers: one pointer per handler,
    // directly behind the coverage trampolines. That is where the init code above stores
    // what it looks up, and the hook trampolines below load from the same address. (The
    // slots were once reserved further down, behind the persistent wrapper, while the init
    // code went on storing here. With persistent mode it then wrote the handler addresses
    // over the first instructions of the wrapper, and every hook called through a slot that
    // nothing had filled.)
    let ptr_size: u64 = if ctx.is_64bit { 8 } else { 4 };
    let hook_data_size = (num_hook_slots as u64) * ptr_size;
    let hook_data_va = current_va;
    current_va += hook_data_size;
    if let Some(filled) = init_hook_data_va
        && filled != hook_data_va
    {
        bail!(
            "internal error: the init code fills the hook data slots at 0x{filled:x}, but they \
             are laid out at 0x{hook_data_va:x}"
        );
    }

    // Persistent wrapper (pipe-based, no fork).
    let mut persistent_wrapper: Option<crate::trampoline::PersistentWrapper> = None;
    let mut persistent_wrapper_va: Option<u64> = None;
    let mut persistent_displaced_len: usize = 0;
    if use_persistent {
        let p_addr = persistent_addr.expect("persistent_addr required when use_persistent is true");
        let p_data_va =
            persistent_data_va.expect("persistent_data_va required when use_persistent is true");
        current_va = align_up(current_va, 16);
        let wrapper_va = current_va;
        persistent_wrapper_va = Some(wrapper_va);

        let (displaced, displaced_len) = crate::pe_disasm::extract_displaced_bytes_pe(
            &data, ctx, p_addr, 5,
        )
        .with_context(|| {
            format!(
                "failed to extract displaced bytes at persistent_addr 0x{:x}",
                p_addr,
            )
        })?;
        persistent_displaced_len = displaced_len;

        let pw_params = crate::trampoline::PersistentWrapperParams {
            wrapper_va,
            persistent_data_va: p_data_va,
            data_va,
            persistent_addr: p_addr,
            displaced_bytes: &displaced,
            displaced_len,
            persistent_count,
            include_forkserver: false,
        };
        let wrapper = if ctx.is_64bit {
            generate_pe_persistent_wrapper(&pw_params)
                .context("failed to generate PE persistent wrapper")?
        } else {
            generate_pe32_persistent_wrapper(&pw_params)
                .context("failed to generate PE32 persistent wrapper")?
        };

        current_va += wrapper.code.len() as u64;
        current_va = align_up(current_va, 16);
        persistent_wrapper = Some(wrapper);
    }

    // The other hook data: toggle bytes and return slots.
    let hook_abi = if ctx.is_64bit {
        TargetAbi::Win64
    } else {
        TargetAbi::Win32
    };
    let toggle_area_size = if resolved_hooks.is_empty() {
        0u64
    } else {
        ((resolved_hooks.len() as u64) + 7) & !7
    };
    let return_slot_count = hooks::count_return_hooks(resolved_hooks);
    let return_slot_area_size = (return_slot_count as u64) * ptr_size;

    let toggle_data_va = current_va;
    current_va += toggle_area_size;
    let return_slot_va = current_va;
    current_va += return_slot_area_size;
    current_va = align_up(current_va, 16);

    // Generate hook trampolines.
    let mut hook_trampolines: Vec<(usize, crate::trampoline::Trampoline)> = Vec::new();
    let mut shellcode_blobs: Vec<(u64, Vec<u8>)> = Vec::new();

    // Place shellcode blobs first.
    let mut shellcode_va_map: Vec<Option<u64>> = Vec::with_capacity(resolved_hooks.len());
    for hook in resolved_hooks {
        if let crate::hooks::HookSource::Shellcode(ref sc) = hook.source {
            let sc_va = current_va;
            shellcode_blobs.push((sc_va, sc.clone()));
            current_va += sc.len() as u64;
            current_va = align_up(current_va, 16);
            shellcode_va_map.push(Some(sc_va));
        } else {
            shellcode_va_map.push(None);
        }
    }

    // Group hooks by target_va for chaining.
    current_va = align_up(current_va, 16);
    let mut va_groups: std::collections::BTreeMap<u64, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, hook) in resolved_hooks.iter().enumerate() {
        va_groups.entry(hook.target_va).or_default().push(i);
    }

    let mut return_trampolines: Vec<crate::trampoline::Trampoline> = Vec::new();

    // Where the functions of a 32-bit image start: needed to read how a function returns
    // that a replace hook returns for (see below), and only then.
    let win32_function_starts = (hook_abi == TargetAbi::Win32
        && resolved_hooks
            .iter()
            .any(|hook| hook.mode == crate::hooks::HookMode::Replace))
    .then(|| crate::pe_disasm::known_function_starts(&data, ctx));

    for indices in va_groups.values() {
        if indices.len() == 1 {
            let i = indices[0];
            let hook = &resolved_hooks[i];
            let sc_va = shellcode_va_map[i];
            let toggle_va = Some(toggle_data_va + hook.toggle_index as u64);

            if hook.mode == crate::hooks::HookMode::Return {
                let entry_va = current_va;
                let estimated_entry_size = 256u64;
                let ret_tramp_va = align_up(entry_va + estimated_entry_size, 8);
                let slot_va = return_slot_va
                    + hook
                        .return_slot_index
                        .expect("Return mode hook must have return_slot_index")
                        as u64
                        * ptr_size;

                match crate::hook_trampoline::generate_return_hook_trampolines(
                    &crate::hook_trampoline::ReturnHookContext {
                        entry_va,
                        ret_tramp_va,
                        hook_data_va,
                        shellcode_va: sc_va,
                        toggle_va,
                        return_slot_va: slot_va,
                    },
                    hook,
                    hook_abi,
                ) {
                    Ok((entry_tramp, ret_tramp)) => {
                        if entry_tramp.code.len() as u64 > estimated_entry_size {
                            bail!(
                                "return hook at 0x{:x}: entry trampoline ({} bytes) exceeds the \
                                 reserved {} bytes",
                                hook.target_va,
                                entry_tramp.code.len(),
                                estimated_entry_size,
                            );
                        }
                        hook_trampolines.push((i, entry_tramp));
                        current_va = ret_tramp.va + ret_tramp.code.len() as u64;
                        current_va = align_up(current_va, 8);
                        return_trampolines.push(ret_tramp);
                    }
                    Err(e) => {
                        return Err(e).with_context(|| {
                            format!(
                                "return hook at 0x{:x}: trampoline generation failed",
                                hook.target_va
                            )
                        });
                    }
                }
            } else {
                // A replace hook returns to the caller in the function's place. In a 32-bit
                // image that means removing the arguments the function would have removed
                // (`ret N`), which is read from the function here; the resolver has
                // already refused a function for which it cannot be read.
                let generated = match &win32_function_starts {
                    Some(function_starts) if hook.mode == crate::hooks::HookMode::Replace => {
                        crate::pe_disasm::callee_pop_bytes(
                            &data,
                            ctx,
                            function_starts,
                            hook.target_va,
                        )
                        .and_then(|callee_pop| {
                            crate::hook_trampoline::generate_pe32_replace_hook_trampoline(
                                current_va,
                                hook,
                                hook_data_va,
                                sc_va,
                                toggle_va,
                                callee_pop,
                            )
                        })
                    }
                    _ => crate::hook_trampoline::generate_hook_trampoline(
                        current_va,
                        hook,
                        hook_data_va,
                        sc_va,
                        hook_abi,
                        toggle_va,
                    ),
                };
                match generated {
                    Ok(tramp) => {
                        current_va += tramp.code.len() as u64;
                        current_va = align_up(current_va, 8);
                        hook_trampolines.push((i, tramp));
                    }
                    Err(e) => {
                        return Err(e).with_context(|| {
                            format!(
                                "hook at 0x{:x}: trampoline generation failed",
                                hook.target_va
                            )
                        });
                    }
                }
            }
        } else {
            // Chained hooks on same VA.
            let chain_hooks: Vec<&ResolvedHook> =
                indices.iter().map(|&i| &resolved_hooks[i]).collect();
            let chain_sc_vas: Vec<Option<u64>> =
                indices.iter().map(|&i| shellcode_va_map[i]).collect();
            let chain_toggle_vas: Vec<Option<u64>> = indices
                .iter()
                .map(|&i| Some(toggle_data_va + resolved_hooks[i].toggle_index as u64))
                .collect();

            match crate::hook_trampoline::generate_chained_hook_trampoline(
                current_va,
                &chain_hooks,
                hook_data_va,
                &chain_sc_vas,
                hook_abi,
                &chain_toggle_vas,
            ) {
                Ok(tramp) => {
                    current_va += tramp.code.len() as u64;
                    current_va = align_up(current_va, 8);
                    // Use first index for the chained trampoline.
                    hook_trampolines.push((indices[0], tramp));
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "chained hooks at 0x{:x}: trampoline generation failed",
                            chain_hooks[0].target_va
                        )
                    });
                }
            }
        }
    }

    // Function table entries and unwind information for the coverage trampolines, behind
    // everything else in the section. `data` is still the unpatched image here, which is
    // what the trampolines are compared with.
    let unwind = super::unwind::build(ctx, &data, &trampolines, new_section_va, current_va);
    if let Some(unwind) = &unwind {
        current_va = unwind.end_va();
    }

    // Can the image keep its base relocations? If not, `pinned` is the reason. If it can
    // and they are no longer the ones it came with, `relocations` is the new table, which
    // goes behind everything else in the section. `data` is still the unpatched image.
    let (relocations, mut pinned) = match relocations_survive_the_rewrite(
        ctx,
        &RelocationInputs {
            opts,
            resolved_hooks,
            data: &data,
            trampolines: &trampolines,
            trampoline_notes: &trampoline_notes,
            init_code: &init_code,
            persistent_window: persistent_addr.map(|va| (va, persistent_displaced_len)),
            section_va: new_section_va,
            free_va: current_va,
        },
    ) {
        Ok(table) => (table, None),
        Err(reason) => (None, Some(reason)),
    };
    if let Some(table) = &relocations {
        current_va = table.end_va();
    }

    // Compute total section size.
    let section_virtual_size = current_va - new_section_va;
    let section_raw_size = align_up(section_virtual_size, file_alignment);

    check_layout(
        ctx,
        new_section_va,
        section_virtual_size,
        resolved_hooks,
        persistent_addr,
    )?;

    // Check we have room for a new section header.
    // The section header table follows the optional header. We need 40 bytes.
    let mut current_section_count = ctx.number_of_sections as usize;
    let headers_end = ctx.header_area_end();

    let mut section_table_end =
        ctx.section_table_offset as usize + current_section_count * SECTION_HEADER_SIZE;

    if section_table_end + SECTION_HEADER_SIZE > headers_end {
        // Keeping `.reloc` may be what leaves the table full. Relocations the loader
        // cannot reach are worse than none, so in that case the image gives up its
        // dynamic base instead of its header.
        if pinned.is_none() {
            let kept = crate::pe::strippable_header_count(ctx, &data, true);
            let end_after = ctx.section_table_offset as usize
                + current_section_count.saturating_sub(kept) * SECTION_HEADER_SIZE;
            if end_after + SECTION_HEADER_SIZE > headers_end {
                pinned = Some(Pinned::NoHeaderRoom);
            }
        }
        // Auto-strip expendable section headers to make room.
        let stripped =
            crate::pe::strip_expendable_section_headers(ctx, &mut data, pinned.is_none());
        if stripped > 0 {
            tracing::info!(
                "stripped {stripped} expendable section headers to make room for .trcov"
            );
            current_section_count -= stripped;
            section_table_end =
                ctx.section_table_offset as usize + current_section_count * SECTION_HEADER_SIZE;
            if section_table_end + SECTION_HEADER_SIZE > headers_end {
                bail!(
                    "no room for new section header even after stripping {stripped} sections: \
                     table ends at {section_table_end} + 40 > headers end at {headers_end}."
                );
            }
        } else {
            bail!(
                "no room for new section header: table ends at {} + 40 > headers end at {}.\n\
                 The PE header area is full and no expendable sections found to strip.",
                section_table_end,
                headers_end,
            );
        }
    }

    // Build section data.
    let section_data = build_section_data(
        section_raw_size,
        new_section_va,
        init_va,
        &init_code,
        &trampolines,
        persistent_data_va,
        persistent_wrapper,
        persistent_wrapper_va,
        toggle_data_va,
        resolved_hooks,
        &shellcode_blobs,
        &hook_trampolines,
        &return_trampolines,
    );

    // Patch basic blocks with JMP rel32 to trampolines.
    let (blocks_instrumented, unpatched_blocks) =
        patch_coverage_blocks(&mut data, &trampolines, tramp_gen)?;
    blocks_skipped += unpatched_blocks;

    // Patch hook targets with JMP rel32 to hook trampolines.
    let hooks_applied =
        patch_hook_targets(&mut data, resolved_hooks, &hook_trampolines, tramp_gen)?;

    // Patch persistent_addr with JMP rel32 to persistent wrapper.
    patch_persistent_addr(
        &mut data,
        ctx,
        persistent_addr,
        persistent_wrapper_va,
        persistent_displaced_len,
        tramp_gen,
    )?;

    // Compute file offset for new section data.
    // Must be after all existing raw data, aligned to FileAlignment.
    let existing_file_end = data.len() as u64;
    let new_section_raw_offset = align_up(existing_file_end, file_alignment);

    // Pad data to new section raw offset.
    data.resize(new_section_raw_offset as usize, 0);
    // Append section data.
    data.extend_from_slice(&section_data);

    // Write new section header.
    let header_offset = section_table_end;
    let mut hdr = [0u8; SECTION_HEADER_SIZE];
    // Name: ".trcov\0\0" (8 bytes)
    hdr[0..6].copy_from_slice(b".trcov");
    // VirtualSize
    hdr[8..12].copy_from_slice(&u32_field(section_virtual_size, "section size")?.to_le_bytes());
    // VirtualAddress (RVA)
    hdr[12..16].copy_from_slice(&u32_field(new_section_rva, "section address")?.to_le_bytes());
    // SizeOfRawData
    hdr[16..20].copy_from_slice(&u32_field(section_raw_size, "section raw size")?.to_le_bytes());
    // PointerToRawData
    hdr[20..24]
        .copy_from_slice(&u32_field(new_section_raw_offset, "section file offset")?.to_le_bytes());
    // Characteristics: CODE | INITIALIZED_DATA | EXECUTE | READ | WRITE
    let chars = IMAGE_SCN_CNT_CODE
        | IMAGE_SCN_CNT_INITIALIZED_DATA
        | IMAGE_SCN_MEM_EXECUTE
        | IMAGE_SCN_MEM_READ
        | IMAGE_SCN_MEM_WRITE;
    hdr[36..40].copy_from_slice(&chars.to_le_bytes());

    data[header_offset..header_offset + SECTION_HEADER_SIZE].copy_from_slice(&hdr);

    // Update PE headers. An image that could be loaded anywhere and no longer can is worth
    // a warning; one that was tied to its base before loses nothing.
    let was_relocatable = is_relocatable(&data, ctx);
    update_pe_headers(
        &mut data,
        ctx,
        new_section_rva,
        section_virtual_size,
        section_alignment,
        need_init_code,
        &init_code,
        current_section_count,
        pinned.is_none(),
    )?;

    // Put the new function table in place and point the exception directory at it.
    if let Some(unwind) = &unwind {
        unwind.install(&mut data, ctx, new_section_va, new_section_raw_offset)?;
    }

    // The same for the new base relocation table, unless the image lost its relocations
    // after the table was laid out (no room for the section header: the space stays unused).
    match (&pinned, &relocations) {
        (Some(reason), _) if was_relocatable => warn_pinned(ctx, reason),
        (None, Some(table)) => {
            table.install(&mut data, ctx, new_section_va, new_section_raw_offset)?;
        }
        _ => {}
    }

    let segment_size = section_raw_size;

    Ok(PatchResult {
        data,
        blocks_instrumented,
        blocks_skipped,
        segment_va: new_section_va,
        segment_size,
        heap_san_intercepted: 0,
        hooks_applied,
        hook_data_va,
        toggle_data_va,
        hook_identity: None,
    })
}

/// How the image is entered, which decides how the init code may run and how it hands over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PeEntry {
    /// A program: the loader calls the entry point once. The init code runs, then continues at
    /// the original entry point.
    Exe { original: u64 },
    /// A DLL: the entry point is `DllMain(hInstance, reason, reserved)`, which the loader calls
    /// for every process and thread attach and detach. The init code runs for the process
    /// attach only and passes every call on unchanged. A DLL need not have an entry point
    /// (`original` is then `None`); the init code then answers `TRUE` itself.
    Dll { original: Option<u64> },
}

impl PeEntry {
    fn of(ctx: &PeContext) -> Result<Self> {
        // `entry_point` is the image base plus AddressOfEntryPoint, and an RVA of 0 means that
        // there is none.
        let original = (ctx.entry_point > ctx.image_base).then_some(ctx.entry_point);
        match (ctx.is_dll, original) {
            (true, original) => Ok(PeEntry::Dll { original }),
            (false, Some(original)) => Ok(PeEntry::Exe { original }),
            (false, None) => bail!(
                "the executable has no entry point (AddressOfEntryPoint is 0), so there is \
                 nothing for the init code to continue at"
            ),
        }
    }
}

/// `DLL_PROCESS_ATTACH`: the reason a DLL's entry point is called when the process loads it.
const DLL_PROCESS_ATTACH: u8 = 1;

/// Home space for the first four arguments, above the return address (Win64): `rbp + 16` once
/// the prologue has run.
const X64_HOME_SPACE_RBP: u8 = 16;

/// The init code of a PE image, and what its generator knows about it beyond the bytes.
/// Used like the [`crate::trampoline::InitCode`] it wraps.
#[derive(Debug)]
pub struct PeInitCode {
    pub init: crate::trampoline::InitCode,
    /// Offsets into the code, in ascending order, of the 32-bit words that hold an absolute
    /// address of the image: the loader has to change them when the image is not loaded at
    /// its preferred base, so each needs a base relocation. 64-bit code has none (it reaches
    /// everything RIP-relative). The list covers the code that sets coverage up; what is
    /// added to it for a hook library or for persistent mode holds further addresses that
    /// are not listed.
    pub absolute_words: Vec<usize>,
}

impl std::ops::Deref for PeInitCode {
    type Target = crate::trampoline::InitCode;

    fn deref(&self) -> &Self::Target {
        &self.init
    }
}

/// Unified PE init code generator for both x86 and x64 architectures.
///
/// On Windows, there is no shmat(). Instead we:
/// 1. Read `__AFL_SHM_ID` from the environment (PEB-based wide-string scan)
/// 2. Construct the SHM name "afl_shm_<id>"
/// 3. Walk PEB_LDR_DATA to find kernel32.dll
/// 4. Parse its export directory (DJB2 hash) to resolve OpenFileMappingA, MapViewOfFile
/// 5. Call them to set up SHM
/// 6. Optionally resolve persistent-mode functions (x64 only)
/// 7. Optionally resolve hook library handlers via LoadLibraryA + GetProcAddress
///
/// The code takes the place of the image's entry point and must leave the machine as the
/// loader left it, because the original entry point (or the loader itself, for a DLL without
/// one) is called through it. On Win64 the four argument registers are saved in the caller's
/// home space and loaded again; the stack arguments of a 32-bit entry point are not touched.
/// For a DLL everything is skipped unless the reason is `DLL_PROCESS_ATTACH`.
///
/// Uses `CodeBuilder` for all jump/branch operations — no manual fixups. The 32-bit code
/// takes two absolute addresses (the data area and the name it scans the environment for);
/// both are written through the builder's `abs32` helpers and reported with the code.
fn generate_pe_init_code_impl(
    init_va: u64,
    data_va: u64,
    entry: PeEntry,
    hook_library: Option<&PeHookLibraryInfo>,
    persistent_data_va: Option<u64>,
    arch: PeArch,
) -> Result<PeInitCode> {
    let is64 = arch.is_64bit();
    let mut cb = CodeBuilder::new(init_va);
    let entry_va = init_va;

    // Pre-declare all labels used across sections.
    let epilogue_target = cb.label(); // early-exit target (hook_resolve or real_epilogue)
    let real_epilogue = cb.label();
    let next_env_var = cb.label();
    let env_scan_loop = cb.label();
    let hand_over = cb.label(); // the end: continue at the original entry point

    // ================================================================
    // DLL: only the process attach starts the instrumentation
    // ================================================================
    // The loader calls a DLL's entry point again for every thread that starts or ends, and
    // once more when the DLL goes away. Those calls must reach the original code untouched, so
    // the test comes before anything is saved or changed.
    if matches!(entry, PeEntry::Dll { .. }) {
        if is64 {
            // cmp edx, DLL_PROCESS_ATTACH (the reason is the second argument)
            cb.raw(&[0x83, 0xFA, DLL_PROCESS_ATTACH]);
        } else {
            // cmp dword [esp + 8], DLL_PROCESS_ATTACH (stdcall: return address, hInstance, reason)
            cb.raw(&[0x83, 0x7C, 0x24, 0x08, DLL_PROCESS_ATTACH]);
        }
        cb.jcc_near(0x85, hand_over); // jne hand_over
    }

    // ================================================================
    // Prologue: save callee-saved registers, allocate locals
    // ================================================================
    if is64 {
        cb.byte(0x55); // push rbp
        cb.raw(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
        // Keep the arguments of the entry point in the home space the caller reserved for them
        // (the DllMain arguments are rcx, rdx and r8; the calls below overwrite all of them).
        cb.raw(&[0x48, 0x89, 0x4D, X64_HOME_SPACE_RBP]); // mov [rbp + 16], rcx
        cb.raw(&[0x48, 0x89, 0x55, X64_HOME_SPACE_RBP + 8]); // mov [rbp + 24], rdx
        cb.raw(&[0x4C, 0x89, 0x45, X64_HOME_SPACE_RBP + 16]); // mov [rbp + 32], r8
        cb.raw(&[0x4C, 0x89, 0x4D, X64_HOME_SPACE_RBP + 24]); // mov [rbp + 40], r9
        cb.byte(0x53); // push rbx
        cb.byte(0x56); // push rsi
        cb.byte(0x57); // push rdi
        cb.raw(&[0x41, 0x54]); // push r12
        cb.raw(&[0x41, 0x55]); // push r13
        cb.raw(&[0x41, 0x56]); // push r14
        cb.raw(&[0x41, 0x57]); // push r15
        // sub rsp, X64_LOCALS
        cb.raw(&[0x48, 0x81, 0xEC]);
        cb.dword(X64_LOCALS);
    } else {
        cb.byte(0x55); // push ebp
        cb.byte(0x53); // push ebx
        cb.byte(0x56); // push esi
        cb.byte(0x57); // push edi
        // The frame pointer comes after the pushes, so that the slots below it are free.
        cb.raw(&[0x89, 0xE5]); // mov ebp, esp
        // sub esp, X86_LOCALS
        cb.raw(&[0x81, 0xEC]);
        cb.dword(X86_LOCALS);
    }

    // ================================================================
    // Load data area pointer
    // ================================================================
    let needle_fixup = if is64 {
        // lea r12, [rip + delta_to_data_va]
        let r12_fixup = cb.rip_rel_placeholder(&[0x4C, 0x8D, 0x25]);
        cb.patch_rip_rel(r12_fixup, data_va);

        // ================================================================
        // Step 1: PEB -> ProcessParameters -> Environment (x64)
        // ================================================================
        // mov rax, gs:[0x60]
        cb.raw(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00]);
        // mov rax, [rax + 0x20]
        cb.raw(&[0x48, 0x8B, 0x40, 0x20]);
        // mov rsi, [rax + 0x80]
        cb.raw(&[0x48, 0x8B, 0xB0, 0x80, 0x00, 0x00, 0x00]);
        // test rsi, rsi
        cb.raw(&[0x48, 0x85, 0xF6]);
        // jz epilogue_target
        cb.jcc_near(0x84, epilogue_target);

        // lea r13, [rip + needle] (placeholder)
        cb.rip_rel_placeholder(&[0x4C, 0x8D, 0x2D])
    } else {
        // mov esi, imm32 (data_va)
        cb.byte(0xBE);
        cb.abs32(data_va as u32);

        // ================================================================
        // Step 1: PEB -> ProcessParameters -> Environment (x86)
        // ================================================================
        // mov eax, fs:[0x30]
        cb.raw(&[0x64, 0xA1, 0x30, 0x00, 0x00, 0x00]);
        // mov eax, [eax + 0x10]
        cb.raw(&[0x8B, 0x40, 0x10]);
        // mov edi, [eax + 0x48]
        cb.raw(&[0x8B, 0x78, 0x48]);
        // test edi, edi
        cb.raw(&[0x85, 0xFF]);
        // jz epilogue_target
        cb.jcc_near(0x84, epilogue_target);

        // mov ebx, imm32 (needle VA placeholder)
        cb.mov_imm32_placeholder(0xBB)
    };

    // ================================================================
    // Step 2: Scan environment for L"__AFL_SHM_ID="
    // ================================================================
    cb.bind(env_scan_loop);

    // Check end of environment block
    if is64 {
        // movzx eax, word [rsi]
        cb.raw(&[0x0F, 0xB7, 0x06]);
    } else {
        // movzx eax, word [edi]
        cb.raw(&[0x0F, 0xB7, 0x07]);
    }
    // test ax, ax
    cb.raw(&[0x66, 0x85, 0xC0]);
    // jz epilogue_target
    cb.jcc_near(0x84, epilogue_target);

    if is64 {
        // Needle compare: 3 qwords + 1 word
        // mov rdi, rsi
        cb.raw(&[0x48, 0x89, 0xF7]);

        // Compare first 8 bytes
        cb.raw(&[0x48, 0x8B, 0x06]); // mov rax, [rsi]
        cb.raw(&[0x49, 0x8B, 0x5D, 0x00]); // mov rbx, [r13]
        cb.raw(&[0x48, 0x39, 0xD8]); // cmp rax, rbx
        cb.jcc_near(0x85, next_env_var); // jne next_env_var

        // Compare bytes 8..16
        cb.raw(&[0x48, 0x8B, 0x46, 0x08]); // mov rax, [rsi + 8]
        cb.raw(&[0x49, 0x8B, 0x5D, 0x08]); // mov rbx, [r13 + 8]
        cb.raw(&[0x48, 0x39, 0xD8]); // cmp rax, rbx
        cb.jcc_near(0x85, next_env_var);

        // Compare bytes 16..24
        cb.raw(&[0x48, 0x8B, 0x46, 0x10]); // mov rax, [rsi + 16]
        cb.raw(&[0x49, 0x8B, 0x5D, 0x10]); // mov rbx, [r13 + 16]
        cb.raw(&[0x48, 0x39, 0xD8]); // cmp rax, rbx
        cb.jcc_near(0x85, next_env_var);

        // Compare bytes 24..26: "=" as wide
        cb.raw(&[0x0F, 0xB7, 0x46, 0x18]); // movzx eax, word [rsi + 24]
        cb.raw(&[0x66, 0x3D, 0x3D, 0x00]); // cmp ax, 0x003D
        cb.jcc_near(0x85, next_env_var);
    } else {
        // Needle compare: 6 dwords + 1 word
        // Compare first 4 bytes
        cb.raw(&[0x8B, 0x07]); // mov eax, [edi]
        cb.raw(&[0x3B, 0x03]); // cmp eax, [ebx]
        cb.jcc_near(0x85, next_env_var);

        // Compare bytes 4..8
        cb.raw(&[0x8B, 0x47, 0x04]); // mov eax, [edi + 4]
        cb.raw(&[0x3B, 0x43, 0x04]); // cmp eax, [ebx + 4]
        cb.jcc_near(0x85, next_env_var);

        // Compare bytes 8..12
        cb.raw(&[0x8B, 0x47, 0x08]); // mov eax, [edi + 8]
        cb.raw(&[0x3B, 0x43, 0x08]); // cmp eax, [ebx + 8]
        cb.jcc_near(0x85, next_env_var);

        // Compare bytes 12..16
        cb.raw(&[0x8B, 0x47, 0x0C]); // mov eax, [edi + 12]
        cb.raw(&[0x3B, 0x43, 0x0C]); // cmp eax, [ebx + 12]
        cb.jcc_near(0x85, next_env_var);

        // Compare bytes 16..20
        cb.raw(&[0x8B, 0x47, 0x10]); // mov eax, [edi + 16]
        cb.raw(&[0x3B, 0x43, 0x10]); // cmp eax, [ebx + 16]
        cb.jcc_near(0x85, next_env_var);

        // Compare bytes 20..24
        cb.raw(&[0x8B, 0x47, 0x14]); // mov eax, [edi + 20]
        cb.raw(&[0x3B, 0x43, 0x14]); // cmp eax, [ebx + 20]
        cb.jcc_near(0x85, next_env_var);

        // Compare bytes 24..26: "=" as wide
        cb.raw(&[0x0F, 0xB7, 0x47, 0x18]); // movzx eax, word [edi + 24]
        cb.raw(&[0x66, 0x3D, 0x3D, 0x00]); // cmp ax, 0x003D
        cb.jcc_near(0x85, next_env_var);
    }

    // ================================================================
    // SHM name build: parse decimal ID, construct "afl_shm_<id>"
    // ================================================================
    emit_shm_name_build(&mut cb, arch);

    // ================================================================
    // Step 4: Walk PEB_LDR_DATA to find kernel32.dll
    // ================================================================
    emit_kernel32_walk(&mut cb, arch, epilogue_target);

    // ================================================================
    // Step 5: Parse kernel32.dll export directory
    // ================================================================
    let need_hook_funcs = hook_library.is_some();
    emit_export_resolution(&mut cb, arch, need_hook_funcs, epilogue_target);

    // Save kernel32 base for persistent resolution (x64 only, before popping).
    if is64 && persistent_data_va.is_some() {
        // mov [rbp - 0x68], r15
        cb.raw(&[0x4C, 0x89, 0x7D, 0x98]);
    }

    // Pop saved values after export resolution.
    if is64 {
        cb.raw(&[0x41, 0x5F]); // pop r15
        cb.byte(0x58); // pop rax
        cb.raw(&[0x41, 0x5E]); // pop r14
    } else {
        cb.byte(0x5E); // pop esi (restore data_va)
    }

    // Check resolved SHM functions.
    if is64 {
        // test r8, r8; jz epilogue_target
        cb.raw(&[0x4D, 0x85, 0xC0]);
        cb.jcc_near(0x84, epilogue_target);
        // test r9, r9; jz epilogue_target
        cb.raw(&[0x4D, 0x85, 0xC9]);
        cb.jcc_near(0x84, epilogue_target);
    } else {
        // cmp dword [ebp - 0x14], 0; jz epilogue_target
        cb.raw(&[0x83, 0x7D, 0xEC, 0x00]);
        cb.jcc_near(0x84, epilogue_target);
        // cmp dword [ebp - 0x18], 0; jz epilogue_target
        cb.raw(&[0x83, 0x7D, 0xE8, 0x00]);
        cb.jcc_near(0x84, epilogue_target);
    }

    // ================================================================
    // Step 6: Call OpenFileMappingA(FILE_MAP_WRITE, FALSE, name)
    // ================================================================
    if is64 {
        // The name buffer, as an offset from rbp (see X64_NAME_RBP).
        let name_rbp_offset = X64_NAME_RBP;

        // Save r8, r9
        cb.raw(&[0x41, 0x50]); // push r8
        cb.raw(&[0x41, 0x51]); // push r9
        // sub rsp, 32
        cb.raw(&[0x48, 0x83, 0xEC, 0x20]);
        // mov ecx, 2
        cb.raw(&[0xB9, 0x02, 0x00, 0x00, 0x00]);
        // xor edx, edx
        cb.raw(&[0x31, 0xD2]);
        // lea r8, [rbp + name_rbp_offset]
        cb.raw(&[0x4C, 0x8D, 0x85]);
        cb.dword(name_rbp_offset as u32);
        // add rsp, 32 / pop r9 / pop r8
        cb.raw(&[0x48, 0x83, 0xC4, 0x20]);
        cb.raw(&[0x41, 0x59]); // pop r9
        cb.raw(&[0x41, 0x58]); // pop r8

        // Store function pointers in locals
        cb.raw(&[0x4C, 0x89, 0x45, 0xB8]); // mov [rbp - 0x48], r8
        cb.raw(&[0x4C, 0x89, 0x4D, 0xB0]); // mov [rbp - 0x50], r9

        // Actual call: sub rsp,32; setup args; call; add rsp,32
        cb.raw(&[0x48, 0x83, 0xEC, 0x20]);
        cb.raw(&[0xB9, 0x02, 0x00, 0x00, 0x00]); // mov ecx, 2
        cb.raw(&[0x31, 0xD2]); // xor edx, edx
        cb.raw(&[0x4C, 0x8D, 0x85]); // lea r8, [rbp + offset]
        cb.dword(name_rbp_offset as u32);
        cb.raw(&[0xFF, 0x55, 0xB8]); // call [rbp - 0x48]
        cb.raw(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 32

        // Check result
        cb.raw(&[0x48, 0x85, 0xC0]); // test rax, rax
        cb.jcc_near(0x84, epilogue_target);

        // ================================================================
        // Step 7: Call MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, 65536)
        // ================================================================
        cb.raw(&[0x48, 0x89, 0xC3]); // mov rbx, rax
        cb.raw(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 48
        cb.raw(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
        cb.raw(&[0xBA, 0x02, 0x00, 0x00, 0x00]); // mov edx, 2
        cb.raw(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
        cb.raw(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
        cb.raw(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x01, 0x00]); // mov qword [rsp+32], 65536
        cb.raw(&[0xFF, 0x55, 0xB0]); // call [rbp - 0x50]
        cb.raw(&[0x48, 0x83, 0xC4, 0x30]); // add rsp, 48

        cb.raw(&[0x48, 0x85, 0xC0]); // test rax, rax
        cb.jcc_near(0x84, epilogue_target);

        // Store SHM pointer: mov [r12], rax
        cb.raw(&[0x49, 0x89, 0x04, 0x24]);
    } else {
        // x86: stdcall, so the callee pops its arguments (`ret 12`, `ret 20`): popping them here
        // as well would leave esp higher than it was, and the registers restored from the wrong
        // place, which a DLL's `ret 12` to the loader turns into a crash.
        // lea eax, [ebp + X86_NAME_EBP]
        cb.raw(&[0x8D, 0x85]);
        cb.dword(X86_NAME_EBP as u32);
        cb.byte(0x50); // push eax (lpName)
        cb.raw(&[0x6A, 0x00]); // push 0 (bInheritHandle)
        cb.raw(&[0x6A, 0x02]); // push 2 (FILE_MAP_WRITE)
        cb.raw(&[0xFF, 0x55, 0xEC]); // call [ebp - 0x14] (OpenFileMappingA)

        cb.raw(&[0x85, 0xC0]); // test eax, eax
        cb.jcc_near(0x84, epilogue_target);

        // MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, 65536)
        cb.raw(&[0x89, 0xC3]); // mov ebx, eax
        cb.byte(0x68);
        cb.dword(65536); // push 65536
        cb.raw(&[0x6A, 0x00]); // push 0
        cb.raw(&[0x6A, 0x00]); // push 0
        cb.raw(&[0x6A, 0x02]); // push 2
        cb.byte(0x53); // push ebx
        cb.raw(&[0xFF, 0x55, 0xE8]); // call [ebp - 0x18] (MapViewOfFile)

        cb.raw(&[0x85, 0xC0]); // test eax, eax
        cb.jcc_near(0x84, epilogue_target);

        // Store SHM pointer
        cb.raw(&[0x89, 0x06]); // mov [esi], eax
        cb.raw(&[0xC7, 0x46, 0x04, 0x00, 0x00, 0x00, 0x00]); // mov dword [esi+4], 0
    }

    // ================================================================
    // Step 7b (optional): Persistent resolve (x64 only)
    // ================================================================
    if let Some(p_data_va) = persistent_data_va.filter(|_| is64) {
        emit_persistent_resolve(&mut cb, p_data_va);
    }

    // ================================================================
    // Step 8 (optional): Hook library resolution via LoadLibraryA + GetProcAddress
    // ================================================================
    let mut hook_string_fixups: Vec<(usize, usize)> = Vec::new();
    if let Some(hook_lib) = hook_library {
        emit_hook_library_resolution(
            &mut cb,
            arch,
            hook_lib,
            real_epilogue,
            &mut hook_string_fixups,
        );
    }

    // The set-up is complete: leave. (This jump was missing. The code ran on into the loop
    // below, which went on looking for the variable from wherever the set-up had left its
    // pointer: that register is reused to read the exports of kernel32, so it was no longer
    // in the environment. When the scan met an empty string it took the path for a process
    // without shared memory, which loaded the hook library and looked every handler up a
    // second time.)
    cb.jmp_near(real_epilogue);

    // ================================================================
    // next_env_var: skip current env var, loop back to env_scan_loop
    // ================================================================
    cb.bind(next_env_var);

    if is64 {
        let skip_wchar = cb.label();
        cb.bind(skip_wchar);
        cb.raw(&[0x0F, 0xB7, 0x06]); // movzx eax, word [rsi]
        cb.raw(&[0x48, 0x83, 0xC6, 0x02]); // add rsi, 2
        cb.raw(&[0x66, 0x85, 0xC0]); // test ax, ax
        cb.jcc_short(0x75, skip_wchar); // jnz skip_wchar
    } else {
        let skip_wchar = cb.label();
        cb.bind(skip_wchar);
        cb.raw(&[0x0F, 0xB7, 0x07]); // movzx eax, word [edi]
        cb.raw(&[0x83, 0xC7, 0x02]); // add edi, 2
        cb.raw(&[0x66, 0x85, 0xC0]); // test ax, ax
        cb.jcc_short(0x75, skip_wchar); // jnz skip_wchar
    }
    cb.jmp_near(env_scan_loop);

    // ================================================================
    // Hook-only resolve block (when SHM setup was skipped but hooks needed)
    // ================================================================
    if let Some(hook_lib) = hook_library {
        cb.bind(epilogue_target);
        emit_hook_only_resolve(&mut cb, arch, hook_lib, real_epilogue);
    } else {
        // No hooks: epilogue_target == real_epilogue
        cb.bind(epilogue_target);
    }

    // ================================================================
    // Real epilogue: restore registers, hand over to the original entry point
    // ================================================================
    cb.bind(real_epilogue);

    if is64 {
        cb.raw(&[0x48, 0x81, 0xC4]); // add rsp, X64_LOCALS
        cb.dword(X64_LOCALS);
        cb.raw(&[0x41, 0x5F]); // pop r15
        cb.raw(&[0x41, 0x5E]); // pop r14
        cb.raw(&[0x41, 0x5D]); // pop r13
        cb.raw(&[0x41, 0x5C]); // pop r12
        cb.byte(0x5F); // pop rdi
        cb.byte(0x5E); // pop rsi
        cb.byte(0x5B); // pop rbx
        cb.byte(0x5D); // pop rbp
        // The stack is now as the caller left it: [rsp] is the return address and the home
        // space follows. Load the arguments again.
        cb.raw(&[0x48, 0x8B, 0x4C, 0x24, 8]); // mov rcx, [rsp + 8]
        cb.raw(&[0x48, 0x8B, 0x54, 0x24, 16]); // mov rdx, [rsp + 16]
        cb.raw(&[0x4C, 0x8B, 0x44, 0x24, 24]); // mov r8, [rsp + 24]
        cb.raw(&[0x4C, 0x8B, 0x4C, 0x24, 32]); // mov r9, [rsp + 32]
    } else {
        // esp comes from ebp, not from adding the locals back: no path that leaves the body
        // with something still pushed can then restore the registers from the wrong place.
        cb.raw(&[0x89, 0xEC]); // mov esp, ebp
        cb.byte(0x5F); // pop edi
        cb.byte(0x5E); // pop esi
        cb.byte(0x5B); // pop ebx
        cb.byte(0x5D); // pop ebp
    }

    // A DLL that skipped the instrumentation comes here with nothing saved and nothing to load.
    cb.bind(hand_over);
    match entry {
        PeEntry::Exe { original: target }
        | PeEntry::Dll {
            original: Some(target),
        } => {
            // JMP to the original entry point (E9 rel32): its return, and for a 32-bit DLL the
            // `ret 12` that pops the arguments, are the only ones.
            cb.byte(0xE9);
            let jmp_rip = cb.va() + 4;
            let jmp_rel = crate::addr::rel32(jmp_rip, target)
                .context("the original entry point is out of reach of the init code")?;
            cb.dword(jmp_rel as u32);
        }
        PeEntry::Dll { original: None } => {
            // The DLL has no entry point, so there is no DllMain to call: answer for it.
            cb.raw(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, TRUE
            if is64 {
                cb.byte(0xC3); // ret
            } else {
                // ret 12: a stdcall DllMain pops its three arguments.
                cb.raw(&[0xC2, 0x0C, 0x00]);
            }
        }
    }

    // ================================================================
    // Embedded data: needle string, hook strings
    // ================================================================

    // Needle: "__AFL_SHM_ID=" as UTF-16LE (13 wchars = 26 bytes)
    let needle_va = cb.va();
    if is64 {
        cb.patch_rip_rel(needle_fixup, needle_va);
    } else {
        cb.patch_abs32(needle_fixup, needle_va as u32);
    }
    for ch in b"__AFL_SHM_ID=" {
        cb.byte(*ch);
        cb.byte(0x00);
    }

    // Hook library strings
    if let Some(hook_lib) = hook_library {
        cb.align_to(4);

        let mut hook_string_offsets: Vec<u64> = Vec::new();
        // String 0: library path
        hook_string_offsets.push(cb.va());
        cb.raw(hook_lib.library_path.as_bytes());
        cb.byte(0x00);

        // Strings 1..N: handler symbol names
        for (name, _) in &hook_lib.handlers {
            hook_string_offsets.push(cb.va());
            cb.raw(name.as_bytes());
            cb.byte(0x00);
        }

        // Fix up string references
        for &(fixup_pos, string_idx) in &hook_string_fixups {
            let string_va = hook_string_offsets[string_idx];
            if is64 {
                cb.patch_rip_rel(fixup_pos, string_va);
            } else {
                cb.patch_imm32(fixup_pos, string_va as u32);
            }
        }
    }

    cb.align_to(8);

    let absolute_words = cb.absolute_words();
    let code = cb.finish();
    Ok(PeInitCode {
        init: crate::trampoline::InitCode {
            va: init_va,
            code,
            entry_va,
        },
        absolute_words,
    })
}

/// Emit code to parse decimal SHM ID from wide-string env value and build "afl_shm_<id>" on stack.
fn emit_shm_name_build(cb: &mut CodeBuilder, arch: PeArch) {
    let is64 = arch.is_64bit();

    let parse_done = cb.label();
    let parse_loop = cb.label();
    let conv_loop = cb.label();
    let conv_done = cb.label();
    let reverse_loop = cb.label();

    if is64 {
        // lea rsi, [rsi + 26] ; skip "__AFL_SHM_ID=" (13 wchars)
        cb.raw(&[0x48, 0x8D, 0x76, 0x1A]);
        // xor r14, r14 ; shmid = 0
        cb.raw(&[0x4D, 0x31, 0xF6]);
    } else {
        // lea edi, [edi + 26]
        cb.raw(&[0x8D, 0x7F, 0x1A]);
        // xor ebx, ebx
        cb.raw(&[0x31, 0xDB]);
    }

    // .parse_loop:
    cb.bind(parse_loop);
    if is64 {
        cb.raw(&[0x0F, 0xB7, 0x06]); // movzx eax, word [rsi]
    } else {
        cb.raw(&[0x0F, 0xB7, 0x07]); // movzx eax, word [edi]
    }
    cb.raw(&[0x66, 0x2D, 0x30, 0x00]); // sub ax, '0'
    cb.raw(&[0x66, 0x3D, 0x09, 0x00]); // cmp ax, 9
    cb.jcc_short(0x77, parse_done); // ja parse_done

    if is64 {
        cb.raw(&[0x4D, 0x6B, 0xF6, 0x0A]); // imul r14, r14, 10
        cb.raw(&[0x0F, 0xB7, 0xC0]); // movzx eax, ax
        cb.raw(&[0x49, 0x01, 0xC6]); // add r14, rax
        cb.raw(&[0x48, 0x83, 0xC6, 0x02]); // add rsi, 2
    } else {
        cb.raw(&[0x6B, 0xDB, 0x0A]); // imul ebx, ebx, 10
        cb.raw(&[0x0F, 0xB7, 0xC0]); // movzx eax, ax
        cb.raw(&[0x01, 0xC3]); // add ebx, eax
        cb.raw(&[0x83, 0xC7, 0x02]); // add edi, 2
    }
    cb.jmp_short(parse_loop);

    // .parse_done:
    cb.bind(parse_done);

    if !is64 {
        // mov [ebp - 0x04], ebx ; save SHM ID
        cb.raw(&[0x89, 0x5D, 0xFC]);
    }

    // Build name buffer
    if is64 {
        // lea rdi, [rsp + X64_NAME_RSP]
        cb.raw(&[0x48, 0x8D, 0x7C, 0x24, X64_NAME_RSP as u8]);
        // Write "afl_shm_" prefix as imm64
        let prefix = u64::from_le_bytes(*b"afl_shm_");
        cb.raw(&[0x48, 0xB8]); // mov rax, imm64
        cb.qword(prefix);
        cb.raw(&[0x48, 0x89, 0x07]); // mov [rdi], rax
        cb.raw(&[0x48, 0x8D, 0x7F, 0x08]); // lea rdi, [rdi + 8]
        // mov rax, r14
        cb.raw(&[0x4C, 0x89, 0xF0]);
        // mov rbx, rdi
        cb.raw(&[0x48, 0x89, 0xFB]);
        // test rax, rax
        cb.raw(&[0x48, 0x85, 0xC0]);
    } else {
        // lea edi, [ebp + X86_NAME_EBP]
        cb.raw(&[0x8D, 0xBD]);
        cb.dword(X86_NAME_EBP as u32);
        // Write "afl_shm_" as two dwords
        let prefix_lo = u32::from_le_bytes(*b"afl_");
        let prefix_hi = u32::from_le_bytes(*b"shm_");
        cb.raw(&[0xC7, 0x07]); // mov dword [edi], prefix_lo
        cb.dword(prefix_lo);
        cb.raw(&[0xC7, 0x47, 0x04]); // mov dword [edi+4], prefix_hi
        cb.dword(prefix_hi);
        cb.raw(&[0x83, 0xC7, 0x08]); // add edi, 8
        // mov eax, ebx
        cb.raw(&[0x89, 0xD8]);
        // mov ebx, edi
        cb.raw(&[0x89, 0xFB]);
        // test eax, eax
        cb.raw(&[0x85, 0xC0]);
    }

    // jnz conv_loop
    cb.jcc_short(0x75, conv_loop);

    // Zero case: write '0'
    if is64 {
        cb.raw(&[0xC6, 0x07, 0x30]); // mov byte [rdi], '0'
        cb.raw(&[0x48, 0xFF, 0xC7]); // inc rdi
    } else {
        cb.raw(&[0xC6, 0x07, 0x30]); // mov byte [edi], '0'
        cb.byte(0x47); // inc edi
    }
    cb.jmp_short(conv_done);

    // .conv_loop: div-10 loop
    cb.bind(conv_loop);
    cb.raw(&[0x31, 0xD2]); // xor edx, edx
    if is64 {
        cb.raw(&[0x48, 0xC7, 0xC1, 0x0A, 0x00, 0x00, 0x00]); // mov rcx, 10
        cb.raw(&[0x48, 0xF7, 0xF1]); // div rcx
    } else {
        cb.raw(&[0xB9, 0x0A, 0x00, 0x00, 0x00]); // mov ecx, 10
        cb.raw(&[0xF7, 0xF1]); // div ecx
    }
    cb.raw(&[0x80, 0xC2, 0x30]); // add dl, '0'
    cb.raw(&[0x88, 0x17]); // mov [rdi/edi], dl
    if is64 {
        cb.raw(&[0x48, 0xFF, 0xC7]); // inc rdi
        cb.raw(&[0x48, 0x85, 0xC0]); // test rax, rax
    } else {
        cb.byte(0x47); // inc edi
        cb.raw(&[0x85, 0xC0]); // test eax, eax
    }
    cb.jcc_short(0x75, conv_loop); // jnz conv_loop

    // Null-terminate and reverse
    cb.raw(&[0xC6, 0x07, 0x00]); // mov byte [rdi/edi], 0
    if is64 {
        cb.raw(&[0x48, 0xFF, 0xCF]); // dec rdi
    } else {
        cb.byte(0x4F); // dec edi
    }

    // .reverse_loop:
    cb.bind(reverse_loop);
    if is64 {
        cb.raw(&[0x48, 0x39, 0xFB]); // cmp rbx, rdi
    } else {
        cb.raw(&[0x39, 0xFB]); // cmp ebx, edi
    }
    cb.jcc_short(0x7D, conv_done); // jge conv_done
    cb.raw(&[0x8A, 0x03]); // mov al, [rbx/ebx]
    cb.raw(&[0x8A, 0x0F]); // mov cl, [rdi/edi]
    cb.raw(&[0x88, 0x0B]); // mov [rbx/ebx], cl
    cb.raw(&[0x88, 0x07]); // mov [rdi/edi], al
    if is64 {
        cb.raw(&[0x48, 0xFF, 0xC3]); // inc rbx
        cb.raw(&[0x48, 0xFF, 0xCF]); // dec rdi
    } else {
        cb.byte(0x43); // inc ebx
        cb.byte(0x4F); // dec edi
    }
    cb.jmp_short(reverse_loop);

    // .conv_done:
    cb.bind(conv_done);
}

/// Walk PEB_LDR_DATA InLoadOrderModuleList to find kernel32.dll.
/// On success: x64 r15 = kernel32 base, x86 esi = kernel32 base (esi pushed first).
fn emit_kernel32_walk(cb: &mut CodeBuilder, arch: PeArch, epilogue: Label) {
    let is64 = arch.is_64bit();
    let ldr_loop = cb.label();
    let ldr_next = cb.label();
    let resolve_exports = cb.label();

    if is64 {
        // mov rax, gs:[0x60]
        cb.raw(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00]);
        // mov rax, [rax + 0x18]
        cb.raw(&[0x48, 0x8B, 0x40, 0x18]);
        // lea rbx, [rax + 0x10]
        cb.raw(&[0x48, 0x8D, 0x58, 0x10]);
        // mov rdi, [rbx]
        cb.raw(&[0x48, 0x8B, 0x3B]);
    } else {
        // mov eax, fs:[0x30]
        cb.raw(&[0x64, 0xA1, 0x30, 0x00, 0x00, 0x00]);
        // mov eax, [eax + 0x0C]
        cb.raw(&[0x8B, 0x40, 0x0C]);
        // lea ebx, [eax + 0x0C]
        cb.raw(&[0x8D, 0x58, 0x0C]);
        // mov edi, [ebx]
        cb.raw(&[0x8B, 0x3B]);
    }

    // .ldr_loop:
    cb.bind(ldr_loop);
    if is64 {
        cb.raw(&[0x48, 0x39, 0xDF]); // cmp rdi, rbx
    } else {
        cb.raw(&[0x39, 0xDF]); // cmp edi, ebx
    }
    cb.jcc_near(0x84, epilogue); // je epilogue (kernel32 not found)

    if is64 {
        // movzx ecx, word [rdi + 0x58]
        cb.raw(&[0x0F, 0xB7, 0x4F, 0x58]);
    } else {
        // movzx ecx, word [edi + 0x2C]
        cb.raw(&[0x0F, 0xB7, 0x4F, 0x2C]);
    }
    // cmp ecx, 24
    cb.raw(&[0x83, 0xF9, 0x18]);
    cb.jcc_short(0x75, ldr_next); // jne ldr_next

    if is64 {
        // mov rsi, [rdi + 0x60]
        cb.raw(&[0x48, 0x8B, 0x77, 0x60]);
        // movzx eax, word [rsi]
        cb.raw(&[0x0F, 0xB7, 0x06]);
    } else {
        // mov ecx, [edi + 0x30]
        cb.raw(&[0x8B, 0x4F, 0x30]);
        // movzx eax, word [ecx]
        cb.raw(&[0x0F, 0xB7, 0x01]);
    }
    cb.raw(&[0x0C, 0x20]); // or al, 0x20
    cb.raw(&[0x3C, 0x6B]); // cmp al, 'k'
    cb.jcc_short(0x75, ldr_next);

    if is64 {
        cb.raw(&[0x0F, 0xB7, 0x46, 0x0C]); // movzx eax, word [rsi + 12]
    } else {
        cb.raw(&[0x0F, 0xB7, 0x41, 0x0C]); // movzx eax, word [ecx + 12]
    }
    cb.raw(&[0x3C, 0x33]); // cmp al, '3'
    cb.jcc_short(0x75, ldr_next);

    if is64 {
        cb.raw(&[0x0F, 0xB7, 0x46, 0x0E]); // movzx eax, word [rsi + 14]
    } else {
        cb.raw(&[0x0F, 0xB7, 0x41, 0x0E]); // movzx eax, word [ecx + 14]
    }
    cb.raw(&[0x3C, 0x32]); // cmp al, '2'
    cb.jcc_short(0x75, ldr_next);

    // Found kernel32!
    if is64 {
        cb.raw(&[0x4C, 0x8B, 0x7F, 0x30]); // mov r15, [rdi + 0x30]
    } else {
        cb.byte(0x56); // push esi (save data_va)
        cb.raw(&[0x8B, 0x77, 0x18]); // mov esi, [edi + 0x18]
    }
    cb.jmp_short(resolve_exports);

    // .ldr_next:
    cb.bind(ldr_next);
    if is64 {
        cb.raw(&[0x48, 0x8B, 0x3F]); // mov rdi, [rdi]
    } else {
        cb.raw(&[0x8B, 0x3F]); // mov edi, [edi]
    }
    cb.jmp_short(ldr_loop);

    // .resolve_exports:
    cb.bind(resolve_exports);
}

/// Parse kernel32 export directory, resolve OpenFileMappingA, MapViewOfFile,
/// and optionally LoadLibraryA, GetProcAddress via DJB2 hash matching.
fn emit_export_resolution(
    cb: &mut CodeBuilder,
    arch: PeArch,
    need_hook_funcs: bool,
    epilogue: Label,
) {
    let is64 = arch.is_64bit();
    let exports_done = cb.label();
    let export_loop = cb.label();
    let export_next = cb.label();
    let export_continue = cb.label();

    // Parse PE export directory header.
    if is64 {
        cb.raw(&[0x41, 0x8B, 0x47, 0x3C]); // mov eax, [r15 + 0x3C]
        cb.raw(&[0x49, 0x8D, 0x1C, 0x07]); // lea rbx, [r15 + rax]
        cb.raw(&[0x8B, 0x83, 0x88, 0x00, 0x00, 0x00]); // mov eax, [rbx + 0x88]
    } else {
        cb.raw(&[0x8B, 0x46, 0x3C]); // mov eax, [esi + 0x3C]
        cb.raw(&[0x8D, 0x1C, 0x06]); // lea ebx, [esi + eax]
        cb.raw(&[0x8B, 0x43, 0x78]); // mov eax, [ebx + 0x78]
    }
    cb.raw(&[0x85, 0xC0]); // test eax, eax
    cb.jcc_near(0x84, epilogue); // jz epilogue (no exports)

    if is64 {
        // lea rsi, [r15 + rax]
        cb.raw(&[0x49, 0x8D, 0x34, 0x07]);
        // mov ecx, [rsi + 0x18]
        cb.raw(&[0x8B, 0x4E, 0x18]);
        // AddressOfNames
        cb.raw(&[0x8B, 0x46, 0x20]); // mov eax, [rsi + 0x20]
        // push r14 (save SHM ID)
        cb.raw(&[0x41, 0x56]);
        cb.raw(&[0x4D, 0x8D, 0x2C, 0x07]); // lea r13, [r15 + rax]
        // AddressOfNameOrdinals
        cb.raw(&[0x8B, 0x46, 0x24]); // mov eax, [rsi + 0x24]
        cb.raw(&[0x4D, 0x8D, 0x34, 0x07]); // lea r14, [r15 + rax]
        // AddressOfFunctions
        cb.raw(&[0x8B, 0x46, 0x1C]); // mov eax, [rsi + 0x1C]
        cb.byte(0x50); // push rax
        cb.raw(&[0x41, 0x57]); // push r15

        // Init OpenFileMappingA(r8), MapViewOfFile(r9)
        cb.raw(&[0x4D, 0x31, 0xC0]); // xor r8, r8
        cb.raw(&[0x4D, 0x31, 0xC9]); // xor r9, r9
        // Init LoadLibraryA/GetProcAddress slots
        cb.raw(&[0x48, 0xC7, 0x45, 0xA8, 0x00, 0x00, 0x00, 0x00]); // [rbp-0x58]=0
        cb.raw(&[0x48, 0xC7, 0x45, 0xA0, 0x00, 0x00, 0x00, 0x00]); // [rbp-0x60]=0
    } else {
        // lea ebx, [esi + eax]
        cb.raw(&[0x8D, 0x1C, 0x06]);
        cb.raw(&[0x8B, 0x4B, 0x18]); // mov ecx, [ebx + 0x18]
        // AddressOfNames
        cb.raw(&[0x8B, 0x43, 0x20]); // mov eax, [ebx + 0x20]
        cb.raw(&[0x8D, 0x04, 0x06]); // lea eax, [esi + eax]
        cb.raw(&[0x89, 0x45, 0xF8]); // mov [ebp - 0x08], eax
        // AddressOfNameOrdinals
        cb.raw(&[0x8B, 0x43, 0x24]); // mov eax, [ebx + 0x24]
        cb.raw(&[0x8D, 0x04, 0x06]); // lea eax, [esi + eax]
        cb.raw(&[0x89, 0x45, 0xF4]); // mov [ebp - 0x0C], eax
        // AddressOfFunctions
        cb.raw(&[0x8B, 0x43, 0x1C]); // mov eax, [ebx + 0x1C]
        cb.raw(&[0x8D, 0x04, 0x06]); // lea eax, [esi + eax]
        cb.raw(&[0x89, 0x45, 0xF0]); // mov [ebp - 0x10], eax

        // Init function slots
        cb.raw(&[0xC7, 0x45, 0xEC, 0x00, 0x00, 0x00, 0x00]); // [ebp-0x14]=0
        cb.raw(&[0xC7, 0x45, 0xE8, 0x00, 0x00, 0x00, 0x00]); // [ebp-0x18]=0
        if need_hook_funcs {
            cb.raw(&[0xC7, 0x45, 0xE4, 0x00, 0x00, 0x00, 0x00]); // [ebp-0x1C]=0
            cb.raw(&[0xC7, 0x45, 0xE0, 0x00, 0x00, 0x00, 0x00]); // [ebp-0x20]=0
        }
    }

    let hash_ofm = djb2_hash(b"OpenFileMappingA");
    let hash_mvf = djb2_hash(b"MapViewOfFile");
    let hash_lla = djb2_hash(b"LoadLibraryA");
    let hash_gpa = djb2_hash(b"GetProcAddress");

    cb.raw(&[0x31, 0xD2]); // xor edx, edx

    // .export_loop:
    cb.bind(export_loop);
    cb.raw(&[0x39, 0xCA]); // cmp edx, ecx
    cb.jcc_near(0x8D, exports_done); // jge exports_done

    // Load name pointer
    if is64 {
        cb.raw(&[0x41, 0x8B, 0x44, 0x95, 0x00]); // mov eax, [r13 + rdx*4]
        cb.raw(&[0x49, 0x8D, 0x3C, 0x07]); // lea rdi, [r15 + rax]
    } else {
        cb.raw(&[0x8B, 0x45, 0xF8]); // mov eax, [ebp - 0x08]
        cb.raw(&[0x8B, 0x04, 0x90]); // mov eax, [eax + edx*4]
        cb.raw(&[0x8D, 0x3C, 0x06]); // lea edi, [esi + eax]
    }

    // DJB2 hash of name
    emit_djb2_hash_loop(cb, arch);

    // Hash matching chain
    let check_mvf = cb.label();
    let check_ll = cb.label();

    // cmp eax, hash_open_file_mapping
    cb.byte(0x3D);
    cb.dword(hash_ofm);
    cb.jcc_short(0x75, check_mvf);

    // Resolve OpenFileMappingA
    emit_resolve_export(cb, arch, ExportDest::OpenFileMapping);
    cb.jmp_short(export_next);

    cb.bind(check_mvf);
    cb.byte(0x3D);
    cb.dword(hash_mvf);
    cb.jcc_short(0x75, check_ll);

    // Resolve MapViewOfFile
    emit_resolve_export(cb, arch, ExportDest::MapViewOfFile);
    cb.jmp_short(export_next);

    cb.bind(check_ll);

    if need_hook_funcs {
        let check_gpa = cb.label();
        // cmp eax, hash_load_library_a
        cb.byte(0x3D);
        cb.dword(hash_lla);
        cb.jcc_short(0x75, check_gpa);
        emit_resolve_export(cb, arch, ExportDest::LoadLibraryA);
        cb.jmp_short(export_next);

        cb.bind(check_gpa);
        cb.byte(0x3D);
        cb.dword(hash_gpa);
        cb.jcc_short(0x75, export_next);
        emit_resolve_export(cb, arch, ExportDest::GetProcAddress);
    }

    // .export_next: check if all found
    cb.bind(export_next);

    if need_hook_funcs {
        // Check all 4 functions found
        if is64 {
            cb.raw(&[0x4D, 0x85, 0xC0]); // test r8, r8
            cb.jcc_short(0x74, export_continue);
            cb.raw(&[0x4D, 0x85, 0xC9]); // test r9, r9
            cb.jcc_short(0x74, export_continue);
            cb.raw(&[0x48, 0x83, 0x7D, 0xA8, 0x00]); // cmp qword [rbp-0x58], 0
            cb.jcc_short(0x74, export_continue);
            cb.raw(&[0x48, 0x83, 0x7D, 0xA0, 0x00]); // cmp qword [rbp-0x60], 0
        } else {
            cb.raw(&[0x83, 0x7D, 0xEC, 0x00]); // cmp dword [ebp-0x14], 0
            cb.jcc_short(0x74, export_continue);
            cb.raw(&[0x83, 0x7D, 0xE8, 0x00]); // cmp dword [ebp-0x18], 0
            cb.jcc_short(0x74, export_continue);
            cb.raw(&[0x83, 0x7D, 0xE4, 0x00]); // cmp dword [ebp-0x1C], 0
            cb.jcc_short(0x74, export_continue);
            cb.raw(&[0x83, 0x7D, 0xE0, 0x00]); // cmp dword [ebp-0x20], 0
        }
        cb.jcc_near(0x85, exports_done); // jnz exports_done (all found)
    } else {
        // Check 2 functions found
        if is64 {
            cb.raw(&[0x4D, 0x85, 0xC0]); // test r8, r8
            cb.jcc_short(0x74, export_continue);
            cb.raw(&[0x4D, 0x85, 0xC9]); // test r9, r9
        } else {
            cb.raw(&[0x83, 0x7D, 0xEC, 0x00]); // cmp dword [ebp-0x14], 0
            cb.jcc_short(0x74, export_continue);
            cb.raw(&[0x83, 0x7D, 0xE8, 0x00]); // cmp dword [ebp-0x18], 0
        }
        cb.jcc_near(0x85, exports_done); // jnz exports_done
    }

    // .export_continue:
    cb.bind(export_continue);
    cb.raw(&[0xFF, 0xC2]); // inc edx
    cb.jmp_near(export_loop);

    // .exports_done:
    cb.bind(exports_done);
}

/// Which export function to resolve.
enum ExportDest {
    OpenFileMapping,
    MapViewOfFile,
    LoadLibraryA,
    GetProcAddress,
}

/// Emit the instruction sequence to resolve an export from the current index.
fn emit_resolve_export(cb: &mut CodeBuilder, arch: PeArch, dest: ExportDest) {
    if arch.is_64bit() {
        // movzx eax, word [r14 + rdx*2] ; ordinal
        cb.raw(&[0x41, 0x0F, 0xB7, 0x04, 0x56]);
        // mov ebx, [rsp + 8] ; AddressOfFunctions RVA
        cb.raw(&[0x8B, 0x5C, 0x24, 0x08]);
        // lea rbx, [r15 + rbx]
        cb.raw(&[0x49, 0x8D, 0x1C, 0x1F]);
        // mov eax, [rbx + rax*4]
        cb.raw(&[0x8B, 0x04, 0x83]);
        match dest {
            ExportDest::OpenFileMapping => {
                // lea r8, [r15 + rax]
                cb.raw(&[0x4D, 0x8D, 0x04, 0x07]);
            }
            ExportDest::MapViewOfFile => {
                // lea r9, [r15 + rax]
                cb.raw(&[0x4D, 0x8D, 0x0C, 0x07]);
            }
            ExportDest::LoadLibraryA => {
                // lea rax, [r15 + rax]; mov [rbp-0x58], rax
                cb.raw(&[0x49, 0x8D, 0x04, 0x07]);
                cb.raw(&[0x48, 0x89, 0x45, 0xA8]);
            }
            ExportDest::GetProcAddress => {
                // lea rax, [r15 + rax]; mov [rbp-0x60], rax
                cb.raw(&[0x49, 0x8D, 0x04, 0x07]);
                cb.raw(&[0x48, 0x89, 0x45, 0xA0]);
            }
        }
    } else {
        // mov ebx, [ebp - 0x0C] ; AddressOfNameOrdinals
        cb.raw(&[0x8B, 0x5D, 0xF4]);
        // movzx eax, word [ebx + edx*2]
        cb.raw(&[0x0F, 0xB7, 0x04, 0x53]);
        // mov ebx, [ebp - 0x10] ; AddressOfFunctions
        cb.raw(&[0x8B, 0x5D, 0xF0]);
        // mov eax, [ebx + eax*4]
        cb.raw(&[0x8B, 0x04, 0x83]);
        // lea eax, [esi + eax]
        cb.raw(&[0x8D, 0x04, 0x06]);
        match dest {
            ExportDest::OpenFileMapping => cb.raw(&[0x89, 0x45, 0xEC]), // mov [ebp-0x14], eax
            ExportDest::MapViewOfFile => cb.raw(&[0x89, 0x45, 0xE8]),   // mov [ebp-0x18], eax
            ExportDest::LoadLibraryA => cb.raw(&[0x89, 0x45, 0xE4]),    // mov [ebp-0x1C], eax
            ExportDest::GetProcAddress => cb.raw(&[0x89, 0x45, 0xE0]),  // mov [ebp-0x20], eax
        }
    }
}

/// Emit DJB2 hash computation loop over null-terminated string at rdi/edi.
/// Saves and restores rdx/rcx (edx/ecx). Result in eax.
fn emit_djb2_hash_loop(cb: &mut CodeBuilder, arch: PeArch) {
    let is64 = arch.is_64bit();
    let hash_loop = cb.label();
    let hash_done = cb.label();

    cb.byte(0x52); // push rdx/edx
    cb.byte(0x51); // push rcx/ecx
    cb.byte(0xB8); // mov eax, 5381
    cb.dword(5381);

    cb.bind(hash_loop);
    cb.raw(&[0x0F, 0xB6, 0x1F]); // movzx ebx, byte [rdi/edi]
    cb.raw(&[0x84, 0xDB]); // test bl, bl
    cb.jcc_short(0x74, hash_done); // jz hash_done
    cb.raw(&[0x6B, 0xC0, 0x21]); // imul eax, eax, 33
    cb.raw(&[0x01, 0xD8]); // add eax, ebx
    if is64 {
        cb.raw(&[0x48, 0xFF, 0xC7]); // inc rdi
    } else {
        cb.byte(0x47); // inc edi
    }
    cb.jmp_short(hash_loop);

    cb.bind(hash_done);
    cb.byte(0x59); // pop rcx/ecx
    cb.byte(0x5A); // pop rdx/edx
}

/// Emit x64-only persistent function resolution (ReadFile, WriteFile, ExitProcess).
fn emit_persistent_resolve(cb: &mut CodeBuilder, p_data_va: u64) {
    let hash_read_file = djb2_hash(b"ReadFile");
    let hash_write_file = djb2_hash(b"WriteFile");
    let hash_exit_process = djb2_hash(b"ExitProcess");

    let skip_persistent = cb.label();
    let persist_exports_done = cb.label();
    let persist_loop = cb.label();
    let persist_next = cb.label();
    let persist_continue = cb.label();

    // Load kernel32 base from [rbp - 0x68]
    cb.raw(&[0x4C, 0x8B, 0x7D, 0x98]); // mov r15, [rbp - 0x68]

    // Parse export directory
    cb.raw(&[0x41, 0x8B, 0x47, 0x3C]); // mov eax, [r15 + 0x3C]
    cb.raw(&[0x49, 0x8D, 0x1C, 0x07]); // lea rbx, [r15 + rax]
    cb.raw(&[0x8B, 0x83, 0x88, 0x00, 0x00, 0x00]); // mov eax, [rbx + 0x88]
    cb.raw(&[0x85, 0xC0]); // test eax, eax
    cb.jcc_near(0x84, skip_persistent);

    cb.raw(&[0x49, 0x8D, 0x34, 0x07]); // lea rsi, [r15 + rax]
    cb.raw(&[0x8B, 0x4E, 0x18]); // mov ecx, [rsi + 0x18]
    cb.raw(&[0x8B, 0x46, 0x20]); // mov eax, [rsi + 0x20]
    cb.raw(&[0x4D, 0x8D, 0x2C, 0x07]); // lea r13, [r15 + rax]
    cb.raw(&[0x8B, 0x46, 0x24]); // mov eax, [rsi + 0x24]
    cb.raw(&[0x4D, 0x8D, 0x34, 0x07]); // lea r14, [r15 + rax]
    cb.raw(&[0x8B, 0x46, 0x1C]); // mov eax, [rsi + 0x1C]
    cb.byte(0x50); // push rax
    cb.raw(&[0x41, 0x57]); // push r15

    // Init slots to 0
    cb.raw(&[0x48, 0xC7, 0x45, 0x90, 0x00, 0x00, 0x00, 0x00]); // [rbp-0x70]=0
    cb.raw(&[0x48, 0xC7, 0x45, 0x88, 0x00, 0x00, 0x00, 0x00]); // [rbp-0x78]=0
    cb.raw(&[0x48, 0xC7, 0x45, 0x80, 0x00, 0x00, 0x00, 0x00]); // [rbp-0x80]=0

    cb.raw(&[0x31, 0xD2]); // xor edx, edx

    cb.bind(persist_loop);
    cb.raw(&[0x39, 0xCA]); // cmp edx, ecx
    cb.jcc_near(0x8D, persist_exports_done); // jge done

    cb.raw(&[0x41, 0x8B, 0x44, 0x95, 0x00]); // mov eax, [r13+rdx*4]
    cb.raw(&[0x49, 0x8D, 0x3C, 0x07]); // lea rdi, [r15+rax]

    // DJB2 hash
    cb.byte(0x52); // push rdx
    cb.byte(0x51); // push rcx
    cb.byte(0xB8);
    cb.dword(5381); // mov eax, 5381

    let p_hash_loop = cb.label();
    let p_hash_done = cb.label();
    cb.bind(p_hash_loop);
    cb.raw(&[0x0F, 0xB6, 0x1F]); // movzx ebx, byte [rdi]
    cb.raw(&[0x84, 0xDB]); // test bl, bl
    cb.jcc_short(0x74, p_hash_done);
    cb.raw(&[0x6B, 0xC0, 0x21]); // imul eax, eax, 33
    cb.raw(&[0x01, 0xD8]); // add eax, ebx
    cb.raw(&[0x48, 0xFF, 0xC7]); // inc rdi
    cb.jmp_short(p_hash_loop);

    cb.bind(p_hash_done);
    cb.byte(0x59); // pop rcx
    cb.byte(0x5A); // pop rdx

    // Match ReadFile
    let check_wf = cb.label();
    cb.byte(0x3D);
    cb.dword(hash_read_file);
    cb.jcc_short(0x75, check_wf);
    // Resolve ReadFile -> [rbp-0x70]
    cb.raw(&[0x41, 0x0F, 0xB7, 0x04, 0x56]); // movzx eax, word [r14+rdx*2]
    cb.raw(&[0x8B, 0x5C, 0x24, 0x08]); // mov ebx, [rsp+8]
    cb.raw(&[0x49, 0x8D, 0x1C, 0x1F]); // lea rbx, [r15+rbx]
    cb.raw(&[0x8B, 0x04, 0x83]); // mov eax, [rbx+rax*4]
    cb.raw(&[0x49, 0x8D, 0x04, 0x07]); // lea rax, [r15+rax]
    cb.raw(&[0x48, 0x89, 0x45, 0x90]); // mov [rbp-0x70], rax
    cb.jmp_short(persist_next);

    // Match WriteFile
    cb.bind(check_wf);
    let check_ep = cb.label();
    cb.byte(0x3D);
    cb.dword(hash_write_file);
    cb.jcc_short(0x75, check_ep);
    cb.raw(&[0x41, 0x0F, 0xB7, 0x04, 0x56]);
    cb.raw(&[0x8B, 0x5C, 0x24, 0x08]);
    cb.raw(&[0x49, 0x8D, 0x1C, 0x1F]);
    cb.raw(&[0x8B, 0x04, 0x83]);
    cb.raw(&[0x49, 0x8D, 0x04, 0x07]);
    cb.raw(&[0x48, 0x89, 0x45, 0x88]); // mov [rbp-0x78], rax
    cb.jmp_short(persist_next);

    // Match ExitProcess
    cb.bind(check_ep);
    cb.byte(0x3D);
    cb.dword(hash_exit_process);
    cb.jcc_short(0x75, persist_next);
    cb.raw(&[0x41, 0x0F, 0xB7, 0x04, 0x56]);
    cb.raw(&[0x8B, 0x5C, 0x24, 0x08]);
    cb.raw(&[0x49, 0x8D, 0x1C, 0x1F]);
    cb.raw(&[0x8B, 0x04, 0x83]);
    cb.raw(&[0x49, 0x8D, 0x04, 0x07]);
    cb.raw(&[0x48, 0x89, 0x45, 0x80]); // mov [rbp-0x80], rax

    // .persist_next:
    cb.bind(persist_next);

    // Early exit: all 3 found?
    cb.raw(&[0x48, 0x83, 0x7D, 0x90, 0x00]); // cmp qword [rbp-0x70], 0
    cb.jcc_short(0x74, persist_continue);
    cb.raw(&[0x48, 0x83, 0x7D, 0x88, 0x00]); // cmp qword [rbp-0x78], 0
    cb.jcc_short(0x74, persist_continue);
    cb.raw(&[0x48, 0x83, 0x7D, 0x80, 0x00]); // cmp qword [rbp-0x80], 0
    cb.jcc_near(0x85, persist_exports_done); // jnz done

    cb.bind(persist_continue);
    cb.raw(&[0xFF, 0xC2]); // inc edx
    cb.jmp_near(persist_loop);

    // .persist_exports_done:
    cb.bind(persist_exports_done);

    cb.raw(&[0x41, 0x5F]); // pop r15
    cb.byte(0x58); // pop rax

    // Store resolved pointers via RIP-relative mov
    // ReadFile -> p_data_va + 152
    cb.raw(&[0x48, 0x8B, 0x45, 0x90]); // mov rax, [rbp-0x70]
    cb.rip_rel(&[0x48, 0x89, 0x05], p_data_va + 152);

    // WriteFile -> p_data_va + 160
    cb.raw(&[0x48, 0x8B, 0x45, 0x88]); // mov rax, [rbp-0x78]
    cb.rip_rel(&[0x48, 0x89, 0x05], p_data_va + 160);

    // ExitProcess -> p_data_va + 168
    cb.raw(&[0x48, 0x8B, 0x45, 0x80]); // mov rax, [rbp-0x80]
    cb.rip_rel(&[0x48, 0x89, 0x05], p_data_va + 168);

    cb.bind(skip_persistent);
}

/// Emit hook library resolution (LoadLibraryA + GetProcAddress) in the main SHM path.
fn emit_hook_library_resolution(
    cb: &mut CodeBuilder,
    arch: PeArch,
    hook_lib: &PeHookLibraryInfo,
    real_epilogue: Label,
    hook_string_fixups: &mut Vec<(usize, usize)>,
) {
    let is64 = arch.is_64bit();

    // Check LoadLibraryA and GetProcAddress were resolved.
    if is64 {
        cb.raw(&[0x48, 0x83, 0x7D, 0xA8, 0x00]); // cmp qword [rbp-0x58], 0
        cb.jcc_near(0x84, real_epilogue);
        cb.raw(&[0x48, 0x83, 0x7D, 0xA0, 0x00]); // cmp qword [rbp-0x60], 0
        cb.jcc_near(0x84, real_epilogue);
    } else {
        cb.raw(&[0x83, 0x7D, 0xE4, 0x00]); // cmp dword [ebp-0x1C], 0
        cb.jcc_near(0x84, real_epilogue);
        cb.raw(&[0x83, 0x7D, 0xE0, 0x00]); // cmp dword [ebp-0x20], 0
        cb.jcc_near(0x84, real_epilogue);
    }

    // LoadLibraryA(library_path)
    if is64 {
        let libpath_fixup = cb.rip_rel_placeholder(&[0x48, 0x8D, 0x0D]); // lea rcx, [rip+disp]
        hook_string_fixups.push((libpath_fixup, 0));
        cb.raw(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 32
        cb.raw(&[0xFF, 0x55, 0xA8]); // call [rbp-0x58]
        cb.raw(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 32
        cb.raw(&[0x48, 0x85, 0xC0]); // test rax, rax
        cb.jcc_near(0x84, real_epilogue);
        cb.raw(&[0x48, 0x89, 0xC3]); // mov rbx, rax
    } else {
        let libpath_fixup = cb.mov_imm32_placeholder(0xB8); // mov eax, imm32
        hook_string_fixups.push((libpath_fixup, 0));
        cb.byte(0x50); // push eax
        cb.raw(&[0xFF, 0x55, 0xE4]); // call [ebp-0x1C] (LoadLibraryA: stdcall, pops its argument)
        cb.raw(&[0x85, 0xC0]); // test eax, eax
        cb.jcc_near(0x84, real_epilogue);
        cb.raw(&[0x89, 0xC3]); // mov ebx, eax
    }

    // For each handler: GetProcAddress(HMODULE, name) -> store at slot VA
    for (i, (_name, slot_va)) in hook_lib.handlers.iter().enumerate() {
        if is64 {
            let sym_fixup = cb.rip_rel_placeholder(&[0x48, 0x8D, 0x15]); // lea rdx, [rip+disp]
            hook_string_fixups.push((sym_fixup, i + 1));
            cb.raw(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
            cb.raw(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 32
            cb.raw(&[0xFF, 0x55, 0xA0]); // call [rbp-0x60]
            cb.raw(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 32
            cb.raw(&[0x48, 0x85, 0xC0]); // test rax, rax
            let skip_store = cb.label();
            cb.jcc_short(0x74, skip_store);
            // lea r13, [rip + slot_va]
            cb.rip_rel(&[0x4C, 0x8D, 0x2D], *slot_va);
            cb.raw(&[0x49, 0x89, 0x45, 0x00]); // mov [r13], rax
            cb.bind(skip_store);
        } else {
            let sym_fixup = cb.mov_imm32_placeholder(0xB8); // mov eax, imm32
            hook_string_fixups.push((sym_fixup, i + 1));
            cb.byte(0x50); // push eax
            cb.byte(0x53); // push ebx
            cb.raw(&[0xFF, 0x55, 0xE0]); // call [ebp-0x20] (GetProcAddress: stdcall)
            cb.raw(&[0x85, 0xC0]); // test eax, eax
            let skip_store = cb.label();
            cb.jcc_short(0x74, skip_store);
            cb.byte(0xA3); // mov [imm32], eax
            cb.dword(*slot_va as u32);
            cb.bind(skip_store);
        }
    }
}

/// Emit hook-only resolve block: fresh kernel32 walk + LoadLibraryA/GetProcAddress resolution.
/// Used when SHM setup failed but hooks still need resolving.
fn emit_hook_only_resolve(
    cb: &mut CodeBuilder,
    arch: PeArch,
    hook_lib: &PeHookLibraryInfo,
    real_epilogue: Label,
) {
    let is64 = arch.is_64bit();

    // Reuse the kernel32 walk logic
    let hr_found = cb.label();
    let hr_ldr_loop = cb.label();
    let hr_ldr_next = cb.label();

    if is64 {
        cb.raw(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00]); // mov rax, gs:[0x60]
        cb.raw(&[0x48, 0x8B, 0x40, 0x18]); // mov rax, [rax+0x18]
        cb.raw(&[0x48, 0x8D, 0x58, 0x10]); // lea rbx, [rax+0x10]
        cb.raw(&[0x48, 0x8B, 0x3B]); // mov rdi, [rbx]
    } else {
        cb.raw(&[0x64, 0xA1, 0x30, 0x00, 0x00, 0x00]); // mov eax, fs:[0x30]
        cb.raw(&[0x8B, 0x40, 0x0C]); // mov eax, [eax+0x0C]
        cb.raw(&[0x8D, 0x58, 0x0C]); // lea ebx, [eax+0x0C]
        cb.raw(&[0x8B, 0x3B]); // mov edi, [ebx]
    }

    cb.bind(hr_ldr_loop);
    if is64 {
        cb.raw(&[0x48, 0x39, 0xDF]); // cmp rdi, rbx
    } else {
        cb.raw(&[0x39, 0xDF]); // cmp edi, ebx
    }
    cb.jcc_near(0x84, real_epilogue); // je real_epilogue (k32 not found)

    if is64 {
        cb.raw(&[0x0F, 0xB7, 0x4F, 0x58]); // movzx ecx, word [rdi+0x58]
    } else {
        cb.raw(&[0x0F, 0xB7, 0x4F, 0x2C]); // movzx ecx, word [edi+0x2C]
    }
    cb.raw(&[0x83, 0xF9, 0x18]); // cmp ecx, 24
    cb.jcc_short(0x75, hr_ldr_next);

    if is64 {
        cb.raw(&[0x48, 0x8B, 0x77, 0x60]); // mov rsi, [rdi+0x60]
        cb.raw(&[0x0F, 0xB7, 0x06]); // movzx eax, word [rsi]
    } else {
        cb.raw(&[0x8B, 0x4F, 0x30]); // mov ecx, [edi+0x30]
        cb.raw(&[0x0F, 0xB7, 0x01]); // movzx eax, word [ecx]
    }
    cb.raw(&[0x0C, 0x20]); // or al, 0x20
    cb.raw(&[0x3C, 0x6B]); // cmp al, 'k'
    cb.jcc_short(0x75, hr_ldr_next);
    if is64 {
        cb.raw(&[0x0F, 0xB7, 0x46, 0x0C]); // movzx eax, word [rsi+12]
    } else {
        cb.raw(&[0x0F, 0xB7, 0x41, 0x0C]); // movzx eax, word [ecx+12]
    }
    cb.raw(&[0x3C, 0x33]); // cmp al, '3'
    cb.jcc_short(0x75, hr_ldr_next);
    if is64 {
        cb.raw(&[0x0F, 0xB7, 0x46, 0x0E]); // movzx eax, word [rsi+14]
    } else {
        cb.raw(&[0x0F, 0xB7, 0x41, 0x0E]); // movzx eax, word [ecx+14]
    }
    cb.raw(&[0x3C, 0x32]); // cmp al, '2'
    cb.jcc_short(0x75, hr_ldr_next);

    // Found kernel32
    if is64 {
        cb.raw(&[0x4C, 0x8B, 0x7F, 0x30]); // mov r15, [rdi+0x30]
    } else {
        cb.raw(&[0x8B, 0x77, 0x18]); // mov esi, [edi+0x18]
    }
    cb.jmp_short(hr_found);

    cb.bind(hr_ldr_next);
    if is64 {
        cb.raw(&[0x48, 0x8B, 0x3F]); // mov rdi, [rdi]
    } else {
        cb.raw(&[0x8B, 0x3F]); // mov edi, [edi]
    }
    cb.jmp_short(hr_ldr_loop);

    cb.bind(hr_found);

    // Parse exports for LoadLibraryA + GetProcAddress
    if is64 {
        cb.raw(&[0x41, 0x8B, 0x47, 0x3C]); // mov eax, [r15+0x3C]
        cb.raw(&[0x49, 0x8D, 0x1C, 0x07]); // lea rbx, [r15+rax]
        cb.raw(&[0x8B, 0x83, 0x88, 0x00, 0x00, 0x00]); // mov eax, [rbx+0x88]
    } else {
        cb.raw(&[0x8B, 0x46, 0x3C]); // mov eax, [esi+0x3C]
        cb.raw(&[0x8D, 0x1C, 0x06]); // lea ebx, [esi+eax]
        cb.raw(&[0x8B, 0x43, 0x78]); // mov eax, [ebx+0x78]
    }
    cb.raw(&[0x85, 0xC0]); // test eax, eax
    cb.jcc_near(0x84, real_epilogue); // jz real_epilogue

    if is64 {
        cb.raw(&[0x49, 0x8D, 0x34, 0x07]); // lea rsi, [r15+rax]
        cb.raw(&[0x8B, 0x4E, 0x18]); // mov ecx, [rsi+0x18]
        cb.raw(&[0x8B, 0x46, 0x20]); // mov eax, [rsi+0x20]
        cb.raw(&[0x4D, 0x8D, 0x2C, 0x07]); // lea r13, [r15+rax]
        cb.raw(&[0x8B, 0x46, 0x24]); // mov eax, [rsi+0x24]
        cb.raw(&[0x4D, 0x8D, 0x34, 0x07]); // lea r14, [r15+rax]
        cb.raw(&[0x8B, 0x46, 0x1C]); // mov eax, [rsi+0x1C]
        // lea rsi, [r15+rax] (reuse rsi for AddressOfFunctions base)
        cb.raw(&[0x49, 0x8D, 0x34, 0x07]);
        // Clear slots
        cb.raw(&[0x48, 0xC7, 0x45, 0xA8, 0x00, 0x00, 0x00, 0x00]); // [rbp-0x58]=0
        cb.raw(&[0x48, 0xC7, 0x45, 0xA0, 0x00, 0x00, 0x00, 0x00]); // [rbp-0x60]=0
    } else {
        cb.raw(&[0x8D, 0x1C, 0x06]); // lea ebx, [esi+eax]
        cb.raw(&[0x8B, 0x4B, 0x18]); // mov ecx, [ebx+0x18]
        cb.raw(&[0x8B, 0x43, 0x20]); // mov eax, [ebx+0x20]
        cb.raw(&[0x8D, 0x04, 0x06]); // lea eax, [esi+eax]
        cb.raw(&[0x89, 0x45, 0xF8]); // [ebp-0x08]
        cb.raw(&[0x8B, 0x43, 0x24]); // mov eax, [ebx+0x24]
        cb.raw(&[0x8D, 0x04, 0x06]); // lea eax, [esi+eax]
        cb.raw(&[0x89, 0x45, 0xF4]); // [ebp-0x0C]
        cb.raw(&[0x8B, 0x43, 0x1C]); // mov eax, [ebx+0x1C]
        cb.raw(&[0x8D, 0x04, 0x06]); // lea eax, [esi+eax]
        cb.raw(&[0x89, 0x45, 0xF0]); // [ebp-0x10]
        // Clear slots
        cb.raw(&[0xC7, 0x45, 0xE4, 0x00, 0x00, 0x00, 0x00]); // [ebp-0x1C]=0
        cb.raw(&[0xC7, 0x45, 0xE0, 0x00, 0x00, 0x00, 0x00]); // [ebp-0x20]=0
    }

    let hash_lla = djb2_hash(b"LoadLibraryA");
    let hash_gpa = djb2_hash(b"GetProcAddress");

    cb.raw(&[0x31, 0xD2]); // xor edx, edx

    let hr_exp_loop = cb.label();
    let hr_exp_done = cb.label();
    let hr_exp_next = cb.label();
    let hr_exp_inc = cb.label();

    cb.bind(hr_exp_loop);
    cb.raw(&[0x39, 0xCA]); // cmp edx, ecx
    cb.jcc_near(0x8D, hr_exp_done);

    // Load name, hash it
    if is64 {
        cb.raw(&[0x41, 0x8B, 0x44, 0x95, 0x00]); // mov eax, [r13+rdx*4]
        cb.raw(&[0x49, 0x8D, 0x3C, 0x07]); // lea rdi, [r15+rax]
    } else {
        cb.raw(&[0x8B, 0x45, 0xF8]); // mov eax, [ebp-0x08]
        cb.raw(&[0x8B, 0x04, 0x90]); // mov eax, [eax+edx*4]
        cb.raw(&[0x8D, 0x3C, 0x06]); // lea edi, [esi+eax]
    }

    // DJB2 hash
    cb.byte(0x52);
    cb.byte(0x51); // push edx, ecx
    if is64 {
        cb.byte(0x56);
    } // push rsi (save AddressOfFunctions base for x64)
    cb.byte(0xB8);
    cb.dword(5381);
    let hr_hl = cb.label();
    let hr_hd = cb.label();
    cb.bind(hr_hl);
    cb.raw(&[0x0F, 0xB6, 0x1F]); // movzx ebx, byte [rdi]
    cb.raw(&[0x84, 0xDB]); // test bl, bl
    cb.jcc_short(0x74, hr_hd);
    cb.raw(&[0x6B, 0xC0, 0x21]); // imul eax, eax, 33
    cb.raw(&[0x01, 0xD8]); // add eax, ebx
    if is64 {
        cb.raw(&[0x48, 0xFF, 0xC7]); // inc rdi
    } else {
        cb.byte(0x47); // inc edi
    }
    cb.jmp_short(hr_hl);
    cb.bind(hr_hd);
    if is64 {
        cb.byte(0x5E);
    } // pop rsi
    cb.byte(0x59);
    cb.byte(0x5A); // pop ecx, edx

    // Check LoadLibraryA
    let hr_check_gpa = cb.label();
    cb.byte(0x3D);
    cb.dword(hash_lla);
    cb.jcc_short(0x75, hr_check_gpa);

    // Resolve LoadLibraryA
    if is64 {
        cb.raw(&[0x41, 0x0F, 0xB7, 0x04, 0x56]); // movzx eax, word [r14+rdx*2]
        cb.raw(&[0x8B, 0x04, 0x86]); // mov eax, [rsi+rax*4]
        cb.raw(&[0x49, 0x8D, 0x3C, 0x07]); // lea rdi, [r15+rax]
        cb.raw(&[0x48, 0x89, 0x7D, 0xA8]); // mov [rbp-0x58], rdi
    } else {
        cb.raw(&[0x8B, 0x5D, 0xF4]); // mov ebx, [ebp-0x0C]
        cb.raw(&[0x0F, 0xB7, 0x04, 0x53]); // movzx eax, word [ebx+edx*2]
        cb.raw(&[0x8B, 0x5D, 0xF0]); // mov ebx, [ebp-0x10]
        cb.raw(&[0x8B, 0x04, 0x83]); // mov eax, [ebx+eax*4]
        cb.raw(&[0x8D, 0x04, 0x06]); // lea eax, [esi+eax]
        cb.raw(&[0x89, 0x45, 0xE4]); // mov [ebp-0x1C], eax
    }
    cb.jmp_short(hr_exp_next);

    // Check GetProcAddress
    cb.bind(hr_check_gpa);
    cb.byte(0x3D);
    cb.dword(hash_gpa);
    cb.jcc_short(0x75, hr_exp_next);

    // Resolve GetProcAddress
    if is64 {
        cb.raw(&[0x41, 0x0F, 0xB7, 0x04, 0x56]);
        cb.raw(&[0x8B, 0x04, 0x86]);
        cb.raw(&[0x49, 0x8D, 0x3C, 0x07]);
        cb.raw(&[0x48, 0x89, 0x7D, 0xA0]); // mov [rbp-0x60], rdi
    } else {
        cb.raw(&[0x8B, 0x5D, 0xF4]);
        cb.raw(&[0x0F, 0xB7, 0x04, 0x53]);
        cb.raw(&[0x8B, 0x5D, 0xF0]);
        cb.raw(&[0x8B, 0x04, 0x83]);
        cb.raw(&[0x8D, 0x04, 0x06]);
        cb.raw(&[0x89, 0x45, 0xE0]); // mov [ebp-0x20], eax
    }

    // .hr_exp_next:
    cb.bind(hr_exp_next);

    // Check if both found
    if is64 {
        cb.raw(&[0x48, 0x83, 0x7D, 0xA8, 0x00]); // cmp [rbp-0x58], 0
        cb.jcc_short(0x74, hr_exp_inc);
        cb.raw(&[0x48, 0x83, 0x7D, 0xA0, 0x00]); // cmp [rbp-0x60], 0
    } else {
        cb.raw(&[0x83, 0x7D, 0xE4, 0x00]); // cmp [ebp-0x1C], 0
        cb.jcc_short(0x74, hr_exp_inc);
        cb.raw(&[0x83, 0x7D, 0xE0, 0x00]); // cmp [ebp-0x20], 0
    }
    cb.jcc_near(0x85, hr_exp_done); // jnz both found

    cb.bind(hr_exp_inc);
    cb.raw(&[0xFF, 0xC2]); // inc edx
    cb.jmp_near(hr_exp_loop);

    cb.bind(hr_exp_done);

    // Check both were found, call LoadLibraryA + GetProcAddress
    if is64 {
        cb.raw(&[0x48, 0x83, 0x7D, 0xA8, 0x00]);
        cb.jcc_near(0x84, real_epilogue);
        cb.raw(&[0x48, 0x83, 0x7D, 0xA0, 0x00]);
        cb.jcc_near(0x84, real_epilogue);
    } else {
        cb.raw(&[0x83, 0x7D, 0xE4, 0x00]);
        cb.jcc_near(0x84, real_epilogue);
        cb.raw(&[0x83, 0x7D, 0xE0, 0x00]);
        cb.jcc_near(0x84, real_epilogue);
    }

    // Call LoadLibraryA
    if is64 {
        let hr_lea_lib = cb.rip_rel_placeholder(&[0x48, 0x8D, 0x0D]); // lea rcx, [rip+disp]
        cb.raw(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 32
        cb.raw(&[0xFF, 0x55, 0xA8]); // call [rbp-0x58]
        cb.raw(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 32
        cb.raw(&[0x48, 0x85, 0xC0]); // test rax, rax
        cb.jcc_near(0x84, real_epilogue);
        cb.raw(&[0x48, 0x89, 0xC3]); // mov rbx, rax

        // For each handler
        let mut hr_sym_fixups: Vec<(usize, usize)> = Vec::new();
        for (i, (_name, slot_va)) in hook_lib.handlers.iter().enumerate() {
            let sym_fixup = cb.rip_rel_placeholder(&[0x48, 0x8D, 0x15]); // lea rdx, [rip+disp]
            hr_sym_fixups.push((sym_fixup, i));
            cb.raw(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
            cb.raw(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 32
            cb.raw(&[0xFF, 0x55, 0xA0]); // call [rbp-0x60]
            cb.raw(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 32
            cb.raw(&[0x48, 0x85, 0xC0]); // test rax, rax
            let skip = cb.label();
            cb.jcc_short(0x74, skip);
            cb.rip_rel(&[0x4C, 0x8D, 0x2D], *slot_va); // lea r13, [rip+slot_va]
            cb.raw(&[0x49, 0x89, 0x45, 0x00]); // mov [r13], rax
            cb.bind(skip);
        }

        // JMP over embedded strings
        let hr_after_strings = cb.label();
        cb.jmp_near(hr_after_strings);

        // Embed strings
        let hr_lib_str_va = cb.va();
        cb.patch_rip_rel(hr_lea_lib, hr_lib_str_va);
        cb.raw(hook_lib.library_path.as_bytes());
        cb.byte(0x00);

        for (sym_fixup, handler_idx) in &hr_sym_fixups {
            let str_va = cb.va();
            cb.patch_rip_rel(*sym_fixup, str_va);
            let (name, _) = &hook_lib.handlers[*handler_idx];
            cb.raw(name.as_bytes());
            cb.byte(0x00);
        }

        cb.bind(hr_after_strings);
    } else {
        let hr_mov_lib = cb.mov_imm32_placeholder(0xB8); // mov eax, imm32
        cb.byte(0x50); // push eax
        cb.raw(&[0xFF, 0x55, 0xE4]); // call [ebp-0x1C] (LoadLibraryA: stdcall, pops its argument)
        cb.raw(&[0x85, 0xC0]); // test eax, eax
        cb.jcc_near(0x84, real_epilogue);
        cb.raw(&[0x89, 0xC3]); // mov ebx, eax

        let mut hr_sym_fixups: Vec<(usize, usize)> = Vec::new();
        for (i, (_name, slot_va)) in hook_lib.handlers.iter().enumerate() {
            let sym_fixup = cb.mov_imm32_placeholder(0xB8); // mov eax, imm32
            hr_sym_fixups.push((sym_fixup, i));
            cb.byte(0x50); // push eax
            cb.byte(0x53); // push ebx
            cb.raw(&[0xFF, 0x55, 0xE0]); // call [ebp-0x20] (GetProcAddress: stdcall)
            cb.raw(&[0x85, 0xC0]); // test eax, eax
            let skip = cb.label();
            cb.jcc_short(0x74, skip);
            cb.byte(0xA3); // mov [imm32], eax
            cb.dword(*slot_va as u32);
            cb.bind(skip);
        }

        // JMP over strings
        let hr_after_strings = cb.label();
        cb.jmp_near(hr_after_strings);

        // Embed strings
        let hr_lib_str_va = cb.va();
        cb.patch_imm32(hr_mov_lib, hr_lib_str_va as u32);
        cb.raw(hook_lib.library_path.as_bytes());
        cb.byte(0x00);

        for (sym_fixup, handler_idx) in &hr_sym_fixups {
            let str_va = cb.va();
            cb.patch_imm32(*sym_fixup, str_va as u32);
            let (name, _) = &hook_lib.handlers[*handler_idx];
            cb.raw(name.as_bytes());
            cb.byte(0x00);
        }

        cb.bind(hr_after_strings);
    }

    // Fall through to real_epilogue
}
/// Relocate displaced 64-bit instructions from `orig_ip` to `new_ip`. A trailing `call`
/// is rewritten so the callee returns into the original code (see [`crate::x86_reloc`]).
fn relocate_instructions_pe(bytes: &[u8], orig_ip: u64, new_ip: u64) -> Result<Vec<u8>> {
    crate::x86_reloc::relocate_displaced(
        bytes,
        orig_ip,
        new_ip,
        64,
        crate::x86_reloc::CallPolicy::Transform,
    )
}

/// 32-bit counterpart of [`relocate_instructions_pe`].
fn relocate_instructions_pe32(bytes: &[u8], orig_ip: u64, new_ip: u64) -> Result<Vec<u8>> {
    crate::x86_reloc::relocate_displaced(
        bytes,
        orig_ip,
        new_ip,
        32,
        crate::x86_reloc::CallPolicy::Transform,
    )
}

/// Generate a 32-bit x86 coverage trampoline for PE32 binaries.
///
/// Same logic as the 64-bit `generate_trampoline` but uses:
/// - 32-bit registers (eax, ecx)
/// - Absolute addressing instead of RIP-relative
/// - No red zone skip (x86 doesn't have a red zone)
/// - No REX prefixes
///
/// The absolute addresses are what ties the code to the base the image was rewritten for.
/// The notes that come back with the trampoline say where each of those words is, so that
/// the image can get a base relocation for it, and where the copy of the displaced
/// instructions is (see [`TrampolineNotes`]).
fn generate_trampoline_pe32(
    trampoline_va: u64,
    data_va: u64,
    block: &crate::disasm::BasicBlock,
) -> Result<(crate::trampoline::Trampoline, TrampolineNotes)> {
    let block_id = block.block_id as u32;
    let return_va = block.va + block.displaced_len as u64;

    let mut stub = Vec::with_capacity(128);
    // Every absolute address goes through here, so that none is written without a note.
    let mut absolute_words = Vec::with_capacity(3);
    let mut absolute = |stub: &mut Vec<u8>, va: u64| {
        absolute_words.push(stub.len());
        stub.extend_from_slice(&(va as u32).to_le_bytes());
    };

    // No red zone on x86-32. Just push flags and registers.
    // pushfd
    stub.push(0x9C);
    // push eax
    stub.push(0x50);
    // push ecx
    stub.push(0x51);

    // mov eax, dword [data_va]  ; load SHM pointer (absolute addressing)
    // A1 <imm32> = mov eax, [moffs32]
    stub.push(0xA1);
    absolute(&mut stub, data_va);

    // test eax, eax
    stub.extend_from_slice(&[0x85, 0xC0]);

    // jz .skip
    let jz_offset_pos = stub.len() + 1;
    stub.extend_from_slice(&[0x74, 0x00]); // placeholder

    // movzx ecx, word [prev_loc_va]  (absolute addressing)
    // 0F B7 0D <imm32>
    let prev_loc_va = data_va + PREV_LOC_OFFSET;
    stub.extend_from_slice(&[0x0F, 0xB7, 0x0D]);
    absolute(&mut stub, prev_loc_va);

    // xor ecx, BLOCK_ID
    stub.extend_from_slice(&[0x81, 0xF1]);
    stub.extend_from_slice(&block_id.to_le_bytes());

    // and ecx, 0xFFFF
    stub.extend_from_slice(&[0x81, 0xE1]);
    stub.extend_from_slice(&0x0000FFFFu32.to_le_bytes());

    // inc byte [eax + ecx]
    stub.extend_from_slice(&[0xFE, 0x04, 0x08]);

    // mov word [prev_loc_va], BLOCK_ID >> 1  (absolute addressing)
    // 66 C7 05 <imm32> <imm16>
    let half_id = (block_id >> 1) as u16;
    stub.extend_from_slice(&[0x66, 0xC7, 0x05]);
    absolute(&mut stub, prev_loc_va);
    stub.extend_from_slice(&half_id.to_le_bytes());

    // .skip: (fix up the jz offset)
    let skip_target = stub.len();
    let jz_rel = (skip_target as isize - (jz_offset_pos as isize + 1)) as u8;
    stub[jz_offset_pos] = jz_rel;

    // pop ecx
    stub.push(0x59);
    // pop eax
    stub.push(0x58);
    // popfd
    stub.push(0x9D);

    // Emit relocated displaced instructions.
    let displaced_at = stub.len();
    let displaced_va = trampoline_va + displaced_at as u64;
    let relocated = relocate_instructions_pe32(&block.displaced_bytes, block.va, displaced_va)
        .with_context(|| {
            format!(
                "failed to relocate 32-bit instructions for block at 0x{:x}",
                block.va,
            )
        })?;

    stub.extend_from_slice(&relocated);

    // jmp return_va
    let jmp_ip = trampoline_va + stub.len() as u64 + 5;
    let jmp_rel = crate::addr::rel32(jmp_ip, return_va).with_context(|| {
        format!(
            "block at 0x{:x} is out of reach of its trampoline at 0x{:x}",
            block.va, trampoline_va
        )
    })?;
    stub.push(0xE9);
    stub.extend_from_slice(&jmp_rel.to_le_bytes());

    Ok((
        crate::trampoline::Trampoline {
            va: trampoline_va,
            code: stub,
        },
        TrampolineNotes {
            absolute_words,
            displaced: Some((displaced_at, relocated.len())),
        },
    ))
}

/// Generate x86_64 machine code for a PE persistent mode wrapper.
///
/// This implements a pipe-based persistent loop (no fork — Windows has no fork).
/// The fuzzer communicates via pipe handles 198 (read) and 199 (write).
///
/// See `PE_PERSISTENT_DATA_SIZE` for the data layout.
fn generate_pe_persistent_wrapper(
    params: &crate::trampoline::PersistentWrapperParams,
) -> Result<crate::trampoline::PersistentWrapper> {
    let wrapper_va = params.wrapper_va;
    let persistent_data_va = params.persistent_data_va;
    let data_va = params.data_va;
    let persistent_addr = params.persistent_addr;
    let displaced_bytes = params.displaced_bytes;
    let displaced_len = params.displaced_len;
    let persistent_count = params.persistent_count;
    let mut code = Vec::with_capacity(512);
    let return_va = persistent_addr + displaced_len as u64;

    // Persistent data field offsets.
    const OFF_FIRST_PASS: u64 = 0;
    const OFF_COUNTER: u64 = 4;
    const OFF_SAVE_REGS: u64 = 8;
    const OFF_SAVE_RET: u64 = 136;
    const OFF_SAVE_RSP: u64 = 144;
    const OFF_READ_FILE: u64 = 152;
    const OFF_WRITE_FILE: u64 = 160;
    const OFF_EXIT_PROCESS: u64 = 168;

    // Helper: RIP-relative displacement to a persistent data field.
    // code_pos is the RIP value AFTER the instruction (i.e., wrapper_va + current code.len() + instruction_size).
    let data_disp = |code_pos: u64, field_offset: u64| -> i32 {
        (persistent_data_va as i64 + field_offset as i64 - code_pos as i64) as i32
    };

    // GPR save opcodes: mov [rip+disp32], reg
    let gpr_save_opcodes: &[(u8, u8, u8)] = &[
        (0x48, 0x89, 0x05), // rax
        (0x48, 0x89, 0x0D), // rcx
        (0x48, 0x89, 0x15), // rdx
        (0x48, 0x89, 0x1D), // rbx
        (0x48, 0x89, 0x25), // rsp
        (0x48, 0x89, 0x2D), // rbp
        (0x48, 0x89, 0x35), // rsi
        (0x48, 0x89, 0x3D), // rdi
        (0x4C, 0x89, 0x05), // r8
        (0x4C, 0x89, 0x0D), // r9
        (0x4C, 0x89, 0x15), // r10
        (0x4C, 0x89, 0x1D), // r11
        (0x4C, 0x89, 0x25), // r12
        (0x4C, 0x89, 0x2D), // r13
        (0x4C, 0x89, 0x35), // r14
        (0x4C, 0x89, 0x3D), // r15
    ];

    // GPR load opcodes: mov reg, [rip+disp32]
    let gpr_load_opcodes: &[(u8, u8, u8)] = &[
        (0x48, 0x8B, 0x05), // rax
        (0x48, 0x8B, 0x0D), // rcx
        (0x48, 0x8B, 0x15), // rdx
        (0x48, 0x8B, 0x1D), // rbx
        (0x48, 0x8B, 0x25), // rsp (not used for RSP restore)
        (0x48, 0x8B, 0x2D), // rbp
        (0x48, 0x8B, 0x35), // rsi
        (0x48, 0x8B, 0x3D), // rdi
        (0x4C, 0x8B, 0x05), // r8
        (0x4C, 0x8B, 0x0D), // r9
        (0x4C, 0x8B, 0x15), // r10
        (0x4C, 0x8B, 0x1D), // r11
        (0x4C, 0x8B, 0x25), // r12
        (0x4C, 0x8B, 0x2D), // r13
        (0x4C, 0x8B, 0x35), // r14
        (0x4C, 0x8B, 0x3D), // r15
    ];

    // ================================================================
    // Check first_pass flag
    // ================================================================

    // cmp byte [rip+first_pass], 0   ; 7 bytes
    let cmp_ip = wrapper_va + code.len() as u64 + 7;
    code.extend_from_slice(&[0x80, 0x3D]);
    code.extend_from_slice(&data_disp(cmp_ip, OFF_FIRST_PASS).to_le_bytes());
    code.push(0x00);

    // je .setup_and_run  (first_pass==0 → subsequent call)
    let je_setup_pos = code.len();
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // je rel32 placeholder

    // ================================================================
    // First call: save state, set counter, do pipe handshake
    // ================================================================

    // Clear first_pass: mov byte [rip+first_pass], 0  ; 7 bytes
    let mov_fp_ip = wrapper_va + code.len() as u64 + 7;
    code.extend_from_slice(&[0xC6, 0x05]);
    code.extend_from_slice(&data_disp(mov_fp_ip, OFF_FIRST_PASS).to_le_bytes());
    code.push(0x00);

    // Save all 16 GPRs to persistent data area.
    for (i, &(b0, b1, b2)) in gpr_save_opcodes.iter().enumerate() {
        let instr_len = 7u64; // 3-byte opcode + 4-byte disp32
        let ip_after = wrapper_va + code.len() as u64 + instr_len;
        code.extend_from_slice(&[b0, b1, b2]);
        code.extend_from_slice(&data_disp(ip_after, OFF_SAVE_REGS + (i as u64) * 8).to_le_bytes());
    }

    // Save return address: mov rax, [rsp] ; mov [rip+save_ret], rax
    // mov rax, [rsp]  ; 4 bytes
    code.extend_from_slice(&[0x48, 0x8B, 0x04, 0x24]);
    // mov [rip+save_ret], rax  ; 7 bytes
    let ip_after = wrapper_va + code.len() as u64 + 7;
    code.extend_from_slice(&[0x48, 0x89, 0x05]);
    code.extend_from_slice(&data_disp(ip_after, OFF_SAVE_RET).to_le_bytes());

    // Save RSP: mov [rip+save_rsp], rsp  ; 7 bytes
    let ip_after = wrapper_va + code.len() as u64 + 7;
    code.extend_from_slice(&[0x48, 0x89, 0x25]);
    code.extend_from_slice(&data_disp(ip_after, OFF_SAVE_RSP).to_le_bytes());

    // Set counter: mov dword [rip+counter], persistent_count  ; 10 bytes
    let ip_after = wrapper_va + code.len() as u64 + 10;
    code.extend_from_slice(&[0xC7, 0x05]);
    code.extend_from_slice(&data_disp(ip_after, OFF_COUNTER).to_le_bytes());
    code.extend_from_slice(&persistent_count.to_le_bytes());

    // ================================================================
    // Pipe handshake: write 4 zero bytes to fd 199, read 4 from fd 198
    // Uses WriteFile/ReadFile pointers resolved by init code.
    //
    // sub rsp, 48   ; shadow(32) + 5th param(8) + alignment(8)
    // ================================================================
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 48

    // Write 4 zero bytes: mov dword [rsp+40], 0  (buffer at rsp+40)
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00]);

    // WriteFile(199, &buf, 4, &bytes_written, NULL)
    // mov rcx, 199  ; hFile
    code.extend_from_slice(&[0x48, 0xC7, 0xC1, 0xC7, 0x00, 0x00, 0x00]);
    // lea rdx, [rsp+40]  ; lpBuffer
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x28]);
    // mov r8d, 4  ; nNumberOfBytesToWrite
    code.extend_from_slice(&[0x41, 0xB8, 0x04, 0x00, 0x00, 0x00]);
    // lea r9, [rsp+44]  ; lpNumberOfBytesWritten
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x2C]);
    // mov qword [rsp+32], 0  ; lpOverlapped = NULL
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]);
    // call [rip+WriteFile_ptr]
    let call_ip = wrapper_va + code.len() as u64 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&data_disp(call_ip, OFF_WRITE_FILE).to_le_bytes());

    // Check WriteFile result. If failed (rax==0), skip to standalone mode.
    // test eax, eax
    code.extend_from_slice(&[0x85, 0xC0]);
    // jz .standalone  (no parent fuzzer)
    let jz_standalone_pos = code.len();
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // jz rel32 placeholder

    // ReadFile(198, &buf, 4, &bytes_read, NULL) — wait for GO signal
    // mov rcx, 198  ; hFile
    code.extend_from_slice(&[0x48, 0xC7, 0xC1, 0xC6, 0x00, 0x00, 0x00]);
    // lea rdx, [rsp+40]  ; lpBuffer
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x28]);
    // mov r8d, 4  ; nNumberOfBytesToRead
    code.extend_from_slice(&[0x41, 0xB8, 0x04, 0x00, 0x00, 0x00]);
    // lea r9, [rsp+44]  ; lpNumberOfBytesRead
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x2C]);
    // mov qword [rsp+32], 0  ; lpOverlapped = NULL
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]);
    // call [rip+ReadFile_ptr]
    let call_ip = wrapper_va + code.len() as u64 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&data_disp(call_ip, OFF_READ_FILE).to_le_bytes());

    // .standalone:
    let standalone = code.len();
    let standalone_rel = (standalone as i32) - (jz_standalone_pos as i32 + 6);
    code[jz_standalone_pos + 2..jz_standalone_pos + 6]
        .copy_from_slice(&standalone_rel.to_le_bytes());

    // Deallocate scratch: add rsp, 48
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x30]);

    // ================================================================
    // .setup_and_run:
    // Patch return address on stack to point to iteration_boundary.
    // Restore rax, execute displaced instructions, JMP to function body.
    // ================================================================
    let setup_and_run = code.len();
    // Fix up the je from the first_pass check.
    let setup_rel = (setup_and_run as i32) - (je_setup_pos as i32 + 6);
    code[je_setup_pos + 2..je_setup_pos + 6].copy_from_slice(&setup_rel.to_le_bytes());

    // Load the iteration_boundary VA into rax and write it over the return address on stack.
    // We'll fix up this imm64 once we know iteration_boundary's position.
    // mov rax, imm64  ; 10 bytes
    let mov_iter_bound_pos = code.len();
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&0u64.to_le_bytes()); // placeholder, fixed later

    // mov [rsp], rax  ; overwrite return address
    code.extend_from_slice(&[0x48, 0x89, 0x04, 0x24]);

    // Restore rax from save area so displaced instructions see original rax.
    // mov rax, [rip+save_regs+0]  ; 7 bytes
    let ip_after = wrapper_va + code.len() as u64 + 7;
    code.extend_from_slice(&[0x48, 0x8B, 0x05]);
    code.extend_from_slice(&data_disp(ip_after, OFF_SAVE_REGS).to_le_bytes());

    // Execute displaced instructions (relocated to current position).
    let displaced_new_ip = wrapper_va + code.len() as u64;
    let relocated = relocate_instructions_pe(displaced_bytes, persistent_addr, displaced_new_ip)
        .context("failed to relocate displaced instructions for PE persistent wrapper")?;
    code.extend_from_slice(&relocated);

    // JMP to persistent_addr + displaced_len (rest of original function).
    // jmp rel32
    code.push(0xE9);
    let jmp_rip = wrapper_va + code.len() as u64 + 4;
    let jmp_rel = crate::addr::rel32(jmp_rip, return_va)
        .context("the persistent function is out of reach of its wrapper")?;
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    // ================================================================
    // .iteration_boundary:
    // Hit when the persistent function returns.
    // ================================================================
    let iteration_boundary = code.len();
    let iteration_boundary_va = wrapper_va + iteration_boundary as u64;

    // Fix up the mov rax, iteration_boundary_va.
    code[mov_iter_bound_pos + 2..mov_iter_bound_pos + 10]
        .copy_from_slice(&iteration_boundary_va.to_le_bytes());

    // Decrement counter: sub dword [rip+disp32], 1  ; 7 bytes: 83 2D <disp32> 01
    let ip_after = wrapper_va + code.len() as u64 + 7;
    code.extend_from_slice(&[0x83, 0x2D]);
    code.extend_from_slice(&data_disp(ip_after, OFF_COUNTER).to_le_bytes());
    code.push(0x01);

    // jnz .next_iteration  (counter > 0)
    let jnz_next_iter_pos = code.len();
    code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz rel32 placeholder

    // Counter == 0: call ExitProcess(0).
    // sub rsp, 40  ; shadow(32) + alignment(8)
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    // xor ecx, ecx  ; uExitCode = 0
    code.extend_from_slice(&[0x31, 0xC9]);
    // call [rip+ExitProcess_ptr]
    let call_ip = wrapper_va + code.len() as u64 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&data_disp(call_ip, OFF_EXIT_PROCESS).to_le_bytes());
    // If ExitProcess returns (it shouldn't), just spin.
    // jmp $  ; EB FE
    code.extend_from_slice(&[0xEB, 0xFE]);

    // ================================================================
    // .next_iteration:
    // Write status to pipe, read GO, clear prev_loc, restore GPRs, loop.
    // ================================================================
    let next_iteration = code.len();
    let next_iter_rel = (next_iteration as i32) - (jnz_next_iter_pos as i32 + 6);
    code[jnz_next_iter_pos + 2..jnz_next_iter_pos + 6]
        .copy_from_slice(&next_iter_rel.to_le_bytes());

    // Allocate scratch: sub rsp, 48
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]);

    // Write 4-byte status (0) to fd 199.
    // mov dword [rsp+40], 0
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00]);
    // WriteFile(199, &buf, 4, &bytes_written, NULL)
    code.extend_from_slice(&[0x48, 0xC7, 0xC1, 0xC7, 0x00, 0x00, 0x00]); // mov rcx, 199
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x28]); // lea rdx, [rsp+40]
    code.extend_from_slice(&[0x41, 0xB8, 0x04, 0x00, 0x00, 0x00]); // mov r8d, 4
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x2C]); // lea r9, [rsp+44]
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // mov qword [rsp+32], 0
    let call_ip = wrapper_va + code.len() as u64 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&data_disp(call_ip, OFF_WRITE_FILE).to_le_bytes());

    // ReadFile(198, &buf, 4, &bytes_read, NULL) — wait for GO.
    code.extend_from_slice(&[0x48, 0xC7, 0xC1, 0xC6, 0x00, 0x00, 0x00]); // mov rcx, 198
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x28]); // lea rdx, [rsp+40]
    code.extend_from_slice(&[0x41, 0xB8, 0x04, 0x00, 0x00, 0x00]); // mov r8d, 4
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x2C]); // lea r9, [rsp+44]
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // mov qword [rsp+32], 0
    let call_ip = wrapper_va + code.len() as u64 + 6;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&data_disp(call_ip, OFF_READ_FILE).to_le_bytes());

    // Deallocate scratch: add rsp, 48
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x30]);

    // Clear prev_loc: mov qword [rip+prev_loc], 0  ; 11 bytes (48 C7 05 <disp32> 00000000)
    let ip_after = wrapper_va + code.len() as u64 + 11;
    let prev_loc_disp = (data_va as i64 + PREV_LOC_OFFSET as i64 - ip_after as i64) as i32;
    code.extend_from_slice(&[0x48, 0xC7, 0x05]);
    code.extend_from_slice(&prev_loc_disp.to_le_bytes());
    code.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);

    // Restore all GPRs from save area (skip RSP — index 4).
    for (i, &(b0, b1, b2)) in gpr_load_opcodes.iter().enumerate() {
        if i == 4 {
            continue;
        } // skip RSP — restored separately
        let instr_len = 7u64;
        let ip_after = wrapper_va + code.len() as u64 + instr_len;
        code.extend_from_slice(&[b0, b1, b2]);
        code.extend_from_slice(&data_disp(ip_after, OFF_SAVE_REGS + (i as u64) * 8).to_le_bytes());
    }

    // Restore RSP from save area.
    // mov rsp, [rip+save_rsp]  ; 7 bytes
    let ip_after = wrapper_va + code.len() as u64 + 7;
    code.extend_from_slice(&[0x48, 0x8B, 0x25]);
    code.extend_from_slice(&data_disp(ip_after, OFF_SAVE_RSP).to_le_bytes());

    // Push saved return address onto restored stack.
    // First load it into rax (clobbers rax, but we'll re-load rax after the push).
    // mov rax, [rip+save_ret]  ; 7 bytes
    let ip_after = wrapper_va + code.len() as u64 + 7;
    code.extend_from_slice(&[0x48, 0x8B, 0x05]);
    code.extend_from_slice(&data_disp(ip_after, OFF_SAVE_RET).to_le_bytes());
    // push rax  ; puts saved return address on stack
    code.push(0x50);

    // JMP to setup_and_run.
    code.push(0xE9);
    let jmp_rip = wrapper_va + code.len() as u64 + 4;
    let jmp_rel = (wrapper_va as i64 + setup_and_run as i64 - jmp_rip as i64) as i32;
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    Ok(crate::trampoline::PersistentWrapper { code })
}

/// Generate 32-bit x86 machine code for a PE32 persistent mode wrapper.
///
/// Same logic as `generate_pe_persistent_wrapper` but uses 32-bit registers,
/// absolute addressing (no RIP-relative), cdecl calling convention, and
/// 4-byte pointers.
///
/// See `PE32_PERSISTENT_DATA_SIZE` for the data layout.
fn generate_pe32_persistent_wrapper(
    params: &crate::trampoline::PersistentWrapperParams,
) -> Result<crate::trampoline::PersistentWrapper> {
    let wrapper_va = params.wrapper_va;
    let persistent_data_va = params.persistent_data_va;
    let data_va = params.data_va;
    let persistent_addr = params.persistent_addr;
    let displaced_bytes = params.displaced_bytes;
    let displaced_len = params.displaced_len;
    let persistent_count = params.persistent_count;
    let mut code = Vec::with_capacity(512);
    let return_va = persistent_addr + displaced_len as u64;

    // Persistent data field offsets (PE32 layout).
    const OFF_FIRST_PASS: u64 = 0;
    const OFF_COUNTER: u64 = 4;
    const OFF_SAVE_REGS: u64 = 8; // 8 x 4 = 32 bytes
    const OFF_SAVE_RET: u64 = 40;
    const OFF_SAVE_ESP: u64 = 44;
    const OFF_READ_FILE: u64 = 48;
    const OFF_WRITE_FILE: u64 = 52;
    const OFF_EXIT_PROCESS: u64 = 56;

    // Helper: absolute VA of a persistent data field.
    let data_addr = |field_offset: u64| -> u32 { (persistent_data_va + field_offset) as u32 };

    // GPR register indices: eax=0, ecx=1, edx=2, ebx=3, esp=4, ebp=5, esi=6, edi=7
    // mov [abs], reg  =>  89 <modrm> <disp32>  where modrm = 0x05 | (reg<<3), mod=00, r/m=101 (disp32)
    // mov reg, [abs]  =>  8B <modrm> <disp32>  where modrm = 0x05 | (reg<<3)
    let gpr_modrm: &[u8] = &[
        0x05, // eax (reg=0)
        0x0D, // ecx (reg=1)
        0x15, // edx (reg=2)
        0x1D, // ebx (reg=3)
        0x25, // esp (reg=4)
        0x2D, // ebp (reg=5)
        0x35, // esi (reg=6)
        0x3D, // edi (reg=7)
    ];

    // ================================================================
    // Check first_pass flag
    // ================================================================

    // cmp byte [first_pass], 0   ; 7 bytes: 80 3D <addr32> 00
    code.extend_from_slice(&[0x80, 0x3D]);
    code.extend_from_slice(&data_addr(OFF_FIRST_PASS).to_le_bytes());
    code.push(0x00);

    // je .setup_and_run  (first_pass==0 -> subsequent call)
    let je_setup_pos = code.len();
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // je rel32 placeholder

    // ================================================================
    // First call: save state, set counter, do pipe handshake
    // ================================================================

    // Clear first_pass: mov byte [first_pass], 0  ; 7 bytes: C6 05 <addr32> 00
    code.extend_from_slice(&[0xC6, 0x05]);
    code.extend_from_slice(&data_addr(OFF_FIRST_PASS).to_le_bytes());
    code.push(0x00);

    // Save all 8 GPRs to persistent data area.
    // mov [addr32], reg  =>  89 <modrm> <addr32>  ; 6 bytes each
    for (i, &modrm) in gpr_modrm.iter().enumerate() {
        code.extend_from_slice(&[0x89, modrm]);
        code.extend_from_slice(&data_addr(OFF_SAVE_REGS + (i as u64) * 4).to_le_bytes());
    }

    // Save return address: mov eax, [esp] ; mov [save_ret], eax
    // mov eax, [esp]  ; 3 bytes: 8B 04 24
    code.extend_from_slice(&[0x8B, 0x04, 0x24]);
    // mov [save_ret], eax  ; A3 <addr32>  ; 5 bytes
    code.push(0xA3);
    code.extend_from_slice(&data_addr(OFF_SAVE_RET).to_le_bytes());

    // Save ESP: mov [save_esp], esp  ; 89 25 <addr32>  ; 6 bytes
    code.extend_from_slice(&[0x89, 0x25]);
    code.extend_from_slice(&data_addr(OFF_SAVE_ESP).to_le_bytes());

    // Set counter: mov dword [counter], persistent_count  ; C7 05 <addr32> <imm32>  ; 10 bytes
    code.extend_from_slice(&[0xC7, 0x05]);
    code.extend_from_slice(&data_addr(OFF_COUNTER).to_le_bytes());
    code.extend_from_slice(&persistent_count.to_le_bytes());

    // ================================================================
    // Pipe handshake: write 4 zero bytes to fd 199, read 4 from fd 198
    // Uses WriteFile/ReadFile pointers resolved by init code.
    // stdcall: push args right-to-left; callee cleans stack.
    //
    // Set up a stack frame for scratch space.
    // sub esp, 16  ; 8 bytes scratch (buf at esp+0, written at esp+4, ...padding)
    // ================================================================
    code.extend_from_slice(&[0x83, 0xEC, 0x10]); // sub esp, 16

    // Zero the buffer: mov dword [esp], 0
    code.extend_from_slice(&[0xC7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x00]);

    // WriteFile(199, &buf, 4, &bytes_written, NULL)
    // stdcall: push right-to-left; callee cleans stack
    code.push(0x6A);
    code.push(0x00); // push 0  (lpOverlapped)
    // lea eax, [esp+8]  ; &bytes_written (adjusted for pushes: esp+4 original + 4 bytes pushed)
    code.extend_from_slice(&[0x8D, 0x44, 0x24, 0x08]);
    code.push(0x50); // push eax
    code.push(0x6A);
    code.push(0x04); // push 4  (nNumberOfBytesToWrite)
    // lea eax, [esp+12]  ; &buf (esp+0 original, but 3 pushes = 12 bytes on stack)
    code.extend_from_slice(&[0x8D, 0x44, 0x24, 0x0C]);
    code.push(0x50); // push eax
    code.push(0x68); // push 199
    code.extend_from_slice(&199u32.to_le_bytes());
    // call [WriteFile_ptr]  ; FF 15 <addr32>
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&data_addr(OFF_WRITE_FILE).to_le_bytes());
    code.extend_from_slice(&[0x83, 0xC4, 0x14]); // add esp, 20 (5 args x 4)

    // Check WriteFile result. If failed (eax==0), skip to standalone mode.
    code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    let jz_standalone_pos = code.len();
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // jz rel32 placeholder

    // ReadFile(198, &buf, 4, &bytes_read, NULL) -- wait for GO signal
    code.push(0x6A);
    code.push(0x00); // push 0  (lpOverlapped)
    // lea eax, [esp+8]  ; &bytes_read
    code.extend_from_slice(&[0x8D, 0x44, 0x24, 0x08]);
    code.push(0x50); // push eax
    code.push(0x6A);
    code.push(0x04); // push 4
    // lea eax, [esp+12]  ; &buf
    code.extend_from_slice(&[0x8D, 0x44, 0x24, 0x0C]);
    code.push(0x50); // push eax
    code.push(0x68); // push 198
    code.extend_from_slice(&198u32.to_le_bytes());
    // call [ReadFile_ptr]
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&data_addr(OFF_READ_FILE).to_le_bytes());
    code.extend_from_slice(&[0x83, 0xC4, 0x14]); // add esp, 20

    // .standalone:
    let standalone = code.len();
    let standalone_rel = (standalone as i32) - (jz_standalone_pos as i32 + 6);
    code[jz_standalone_pos + 2..jz_standalone_pos + 6]
        .copy_from_slice(&standalone_rel.to_le_bytes());

    // Deallocate scratch: add esp, 16
    code.extend_from_slice(&[0x83, 0xC4, 0x10]);

    // ================================================================
    // .setup_and_run:
    // Patch return address on stack to point to iteration_boundary.
    // Restore eax, execute displaced instructions, JMP to function body.
    // ================================================================
    let setup_and_run = code.len();
    let setup_rel = (setup_and_run as i32) - (je_setup_pos as i32 + 6);
    code[je_setup_pos + 2..je_setup_pos + 6].copy_from_slice(&setup_rel.to_le_bytes());

    // Load the iteration_boundary VA into eax and write it over the return address on stack.
    // mov eax, imm32  ; 5 bytes: B8 <imm32>
    let mov_iter_bound_pos = code.len();
    code.push(0xB8);
    code.extend_from_slice(&0u32.to_le_bytes()); // placeholder, fixed later

    // mov [esp], eax  ; overwrite return address  ; 3 bytes: 89 04 24
    code.extend_from_slice(&[0x89, 0x04, 0x24]);

    // Restore eax from save area so displaced instructions see original eax.
    // mov eax, [save_regs+0]  ; A1 <addr32>  ; 5 bytes
    code.push(0xA1);
    code.extend_from_slice(&data_addr(OFF_SAVE_REGS).to_le_bytes());

    // Execute displaced instructions (relocated to current position).
    let displaced_new_ip = wrapper_va + code.len() as u64;
    let relocated = relocate_instructions_pe32(displaced_bytes, persistent_addr, displaced_new_ip)
        .context("failed to relocate displaced instructions for PE32 persistent wrapper")?;
    code.extend_from_slice(&relocated);

    // JMP to persistent_addr + displaced_len (rest of original function).
    code.push(0xE9);
    let jmp_rip = wrapper_va + code.len() as u64 + 4;
    let jmp_rel = crate::addr::rel32(jmp_rip, return_va)
        .context("the persistent function is out of reach of its wrapper")?;
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    // ================================================================
    // .iteration_boundary:
    // Hit when the persistent function returns.
    // ================================================================
    let iteration_boundary = code.len();
    let iteration_boundary_va = wrapper_va + iteration_boundary as u64;

    // Fix up the mov eax, iteration_boundary_va.
    code[mov_iter_bound_pos + 1..mov_iter_bound_pos + 5]
        .copy_from_slice(&(iteration_boundary_va as u32).to_le_bytes());

    // Decrement counter: sub dword [counter], 1  ; 83 2D <addr32> 01  ; 7 bytes
    code.extend_from_slice(&[0x83, 0x2D]);
    code.extend_from_slice(&data_addr(OFF_COUNTER).to_le_bytes());
    code.push(0x01);

    // jnz .next_iteration  (counter > 0)
    let jnz_next_iter_pos = code.len();
    code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz rel32 placeholder

    // Counter == 0: call ExitProcess(0).
    // stdcall: push 0, call [ExitProcess_ptr] (callee cleans stack; ExitProcess does not return)
    code.push(0x6A);
    code.push(0x00); // push 0  (uExitCode)
    code.extend_from_slice(&[0xFF, 0x15]); // call [ExitProcess_ptr]
    code.extend_from_slice(&data_addr(OFF_EXIT_PROCESS).to_le_bytes());
    // If ExitProcess returns (it shouldn't), just spin.
    code.extend_from_slice(&[0xEB, 0xFE]); // jmp $

    // ================================================================
    // .next_iteration:
    // Write status to pipe, read GO, clear prev_loc, restore GPRs, loop.
    // ================================================================
    let next_iteration = code.len();
    let next_iter_rel = (next_iteration as i32) - (jnz_next_iter_pos as i32 + 6);
    code[jnz_next_iter_pos + 2..jnz_next_iter_pos + 6]
        .copy_from_slice(&next_iter_rel.to_le_bytes());

    // Allocate scratch: sub esp, 16
    code.extend_from_slice(&[0x83, 0xEC, 0x10]);

    // Zero the buffer: mov dword [esp], 0
    code.extend_from_slice(&[0xC7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x00]);

    // WriteFile(199, &buf, 4, &bytes_written, NULL)
    code.push(0x6A);
    code.push(0x00); // push 0
    code.extend_from_slice(&[0x8D, 0x44, 0x24, 0x08]); // lea eax, [esp+8]
    code.push(0x50); // push eax
    code.push(0x6A);
    code.push(0x04); // push 4
    code.extend_from_slice(&[0x8D, 0x44, 0x24, 0x0C]); // lea eax, [esp+12]
    code.push(0x50); // push eax
    code.push(0x68); // push 199
    code.extend_from_slice(&199u32.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0x15]); // call [WriteFile_ptr]
    code.extend_from_slice(&data_addr(OFF_WRITE_FILE).to_le_bytes());
    code.extend_from_slice(&[0x83, 0xC4, 0x14]); // add esp, 20

    // ReadFile(198, &buf, 4, &bytes_read, NULL)
    code.push(0x6A);
    code.push(0x00); // push 0
    code.extend_from_slice(&[0x8D, 0x44, 0x24, 0x08]); // lea eax, [esp+8]
    code.push(0x50); // push eax
    code.push(0x6A);
    code.push(0x04); // push 4
    code.extend_from_slice(&[0x8D, 0x44, 0x24, 0x0C]); // lea eax, [esp+12]
    code.push(0x50); // push eax
    code.push(0x68); // push 198
    code.extend_from_slice(&198u32.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0x15]); // call [ReadFile_ptr]
    code.extend_from_slice(&data_addr(OFF_READ_FILE).to_le_bytes());
    code.extend_from_slice(&[0x83, 0xC4, 0x14]); // add esp, 20

    // Deallocate scratch: add esp, 16
    code.extend_from_slice(&[0x83, 0xC4, 0x10]);

    // Clear prev_loc: mov dword [prev_loc], 0  ; C7 05 <addr32> <imm32>  ; 10 bytes
    let prev_loc_va = data_va + PREV_LOC_OFFSET;
    code.extend_from_slice(&[0xC7, 0x05]);
    code.extend_from_slice(&(prev_loc_va as u32).to_le_bytes());
    code.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);

    // Restore all GPRs from save area (skip ESP -- index 4).
    // mov reg, [addr32]  =>  8B <modrm> <addr32>  ; 6 bytes each
    for (i, &modrm) in gpr_modrm.iter().enumerate() {
        if i == 4 {
            continue;
        } // skip ESP -- restored separately
        code.extend_from_slice(&[0x8B, modrm]);
        code.extend_from_slice(&data_addr(OFF_SAVE_REGS + (i as u64) * 4).to_le_bytes());
    }

    // Restore ESP from save area.
    // mov esp, [save_esp]  ; 8B 25 <addr32>  ; 6 bytes
    code.extend_from_slice(&[0x8B, 0x25]);
    code.extend_from_slice(&data_addr(OFF_SAVE_ESP).to_le_bytes());

    // Push saved return address onto restored stack.
    // mov eax, [save_ret]  ; A1 <addr32>
    code.push(0xA1);
    code.extend_from_slice(&data_addr(OFF_SAVE_RET).to_le_bytes());
    // push eax  ; puts saved return address on stack
    code.push(0x50);

    // JMP to setup_and_run.
    code.push(0xE9);
    let jmp_rip = wrapper_va + code.len() as u64 + 4;
    let jmp_rel = (wrapper_va as i64 + setup_and_run as i64 - jmp_rip as i64) as i32;
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    Ok(crate::trampoline::PersistentWrapper { code })
}

/// Backward-compatible wrapper: generate PE64 init code.
#[cfg(test)]
fn generate_pe_init_code(
    init_va: u64,
    data_va: u64,
    original_entry: u64,
    hook_library: Option<&PeHookLibraryInfo>,
    persistent_data_va: Option<u64>,
) -> Result<crate::trampoline::InitCode> {
    generate_pe_init_code_impl(
        init_va,
        data_va,
        PeEntry::Exe {
            original: original_entry,
        },
        hook_library,
        persistent_data_va,
        PeArch::X64,
    )
    .map(|code| code.init)
}

/// Backward-compatible wrapper: generate PE32 init code.
#[cfg(test)]
fn generate_pe32_init_code(
    init_va: u64,
    data_va: u64,
    original_entry: u64,
    hook_library: Option<&PeHookLibraryInfo>,
    _persistent_data_va: Option<u64>,
) -> Result<crate::trampoline::InitCode> {
    generate_pe_init_code_impl(
        init_va,
        data_va,
        PeEntry::Exe {
            original: original_entry,
        },
        hook_library,
        _persistent_data_va,
        PeArch::X86,
    )
    .map(|code| code.init)
}

/// DJB2 hash function (for PE export name lookup).
fn djb2_hash(name: &[u8]) -> u32 {
    let mut hash: u32 = 5381;
    for &c in name {
        hash = hash.wrapping_mul(33).wrapping_add(c as u32);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_djb2_known_hashes() {
        // Verify our hash function produces correct values.
        let h1 = djb2_hash(b"OpenFileMappingA");
        let h2 = djb2_hash(b"MapViewOfFile");
        // These should be deterministic.
        assert_ne!(h1, 0);
        assert_ne!(h2, 0);
        assert_ne!(h1, h2);
    }

    #[test]
    fn test_pe_init_code_generation() {
        // Smoke test: generate init code and verify it's non-empty.
        let result = generate_pe_init_code(0x140010000, 0x140010000 - 16, 0x140001000, None, None);
        assert!(
            result.is_ok(),
            "PE init code generation failed: {:?}",
            result.err()
        );
        let init = result.expect("PE init code generation should succeed");
        assert!(!init.code.is_empty());
        assert!(
            init.code.len() > 100,
            "init code too short: {} bytes",
            init.code.len()
        );
    }

    #[test]
    fn test_pe_init_code_with_hooks() {
        let hook_lib = PeHookLibraryInfo {
            library_path: "my_hooks.dll".to_string(),
            handlers: vec![
                ("on_malloc".to_string(), 0x140020000),
                ("on_free".to_string(), 0x140020008),
            ],
        };
        let result = generate_pe_init_code(
            0x140010000,
            0x140010000 - 16,
            0x140001000,
            Some(&hook_lib),
            None,
        );
        assert!(
            result.is_ok(),
            "PE init code with hooks failed: {:?}",
            result.err()
        );
        let init = result.expect("PE init code with hooks should succeed");
        assert!(!init.code.is_empty());
        // With hooks, init code should be larger than without.
        let no_hooks =
            generate_pe_init_code(0x140010000, 0x140010000 - 16, 0x140001000, None, None)
                .expect("PE init code without hooks should succeed");
        assert!(
            init.code.len() > no_hooks.code.len(),
            "hook init code ({}) should be larger than no-hook ({})",
            init.code.len(),
            no_hooks.code.len(),
        );
        // Verify the library path is embedded in the code.
        let code = &init.code;
        let lib_bytes = b"my_hooks.dll\0";
        let found = code.windows(lib_bytes.len()).any(|w| w == lib_bytes);
        assert!(found, "library path not found in init code");
        // Verify handler names are embedded.
        assert!(code.windows(10).any(|w| w == b"on_malloc\0"));
        assert!(code.windows(8).any(|w| w == b"on_free\0"));
    }

    #[test]
    fn test_djb2_load_library_get_proc_address() {
        let h1 = djb2_hash(b"LoadLibraryA");
        let h2 = djb2_hash(b"GetProcAddress");
        assert_ne!(h1, 0);
        assert_ne!(h2, 0);
        assert_ne!(h1, h2);
        // Ensure no collision with the SHM functions.
        assert_ne!(h1, djb2_hash(b"OpenFileMappingA"));
        assert_ne!(h1, djb2_hash(b"MapViewOfFile"));
        assert_ne!(h2, djb2_hash(b"OpenFileMappingA"));
        assert_ne!(h2, djb2_hash(b"MapViewOfFile"));
    }

    #[test]
    fn test_djb2_persistent_no_collisions() {
        // Verify persistent function hashes don't collide with existing 4.
        let existing = [
            djb2_hash(b"OpenFileMappingA"),
            djb2_hash(b"MapViewOfFile"),
            djb2_hash(b"LoadLibraryA"),
            djb2_hash(b"GetProcAddress"),
        ];
        let persistent = [
            djb2_hash(b"ReadFile"),
            djb2_hash(b"WriteFile"),
            djb2_hash(b"ExitProcess"),
        ];
        // No collisions among persistent hashes.
        assert_ne!(persistent[0], persistent[1]);
        assert_ne!(persistent[0], persistent[2]);
        assert_ne!(persistent[1], persistent[2]);
        // No collisions with existing hashes.
        for &p in &persistent {
            for &e in &existing {
                assert_ne!(p, e, "persistent hash collision");
            }
        }
    }

    #[test]
    fn test_pe_init_code_with_persistent() {
        // Init code with persistent mode should be larger than without.
        let no_persistent =
            generate_pe_init_code(0x140010000, 0x140010000 - 16, 0x140001000, None, None)
                .expect("PE init code without persistent should succeed");
        let with_persistent = generate_pe_init_code(
            0x140010000,
            0x140010000 - 16,
            0x140001000,
            None,
            Some(0x14000F000),
        )
        .expect("PE init code with persistent should succeed");
        assert!(
            with_persistent.code.len() > no_persistent.code.len(),
            "persistent init ({}) should be larger than non-persistent ({})",
            with_persistent.code.len(),
            no_persistent.code.len(),
        );
    }

    #[test]
    fn test_pe_persistent_wrapper_generation() {
        // Generate a persistent wrapper and verify basic properties.
        let wrapper_va = 0x140020000u64;
        let persistent_data_va = 0x14001F000u64;
        let data_va = 0x14001E000u64;
        let persistent_addr = 0x140001000u64;
        // Simulated displaced bytes: 3x NOP + 2-byte NOP = 5 bytes, valid x86_64.
        let displaced = [0x90, 0x90, 0x90, 0x66, 0x90];
        let result = generate_pe_persistent_wrapper(&crate::trampoline::PersistentWrapperParams {
            wrapper_va,
            persistent_data_va,
            data_va,
            persistent_addr,
            displaced_bytes: &displaced,
            displaced_len: 5,
            persistent_count: 1000,
            include_forkserver: false,
        });
        assert!(
            result.is_ok(),
            "PE persistent wrapper generation failed: {:?}",
            result.err()
        );
        let wrapper = result.expect("PE persistent wrapper generation should succeed");
        assert!(!wrapper.code.is_empty(), "persistent wrapper code is empty");
        assert!(
            wrapper.code.len() > 100,
            "persistent wrapper too short: {} bytes",
            wrapper.code.len(),
        );
        // Verify displaced bytes appear in the wrapper (after relocation).
        // The relocated NOP instructions should still be NOPs.
        let has_nop_sequence = wrapper.code.windows(3).any(|w| w == [0x90, 0x90, 0x90]);
        assert!(
            has_nop_sequence,
            "displaced NOPs not found in persistent wrapper"
        );
    }

    #[test]
    fn test_pe32_init_code_generation() {
        // Basic PE32 init code generation should succeed.
        let result = generate_pe32_init_code(0x00410000, 0x00410000 - 16, 0x00401000, None, None);
        assert!(
            result.is_ok(),
            "PE32 init code generation failed: {:?}",
            result.err()
        );
        let init = result.expect("PE32 init code generation should succeed");
        assert!(!init.code.is_empty(), "PE32 init code is empty");
        // Should contain the wide-string needle for __AFL_SHM_ID=.
        let needle = b"_\x00_\x00A\x00F\x00L\x00";
        let found = init.code.windows(needle.len()).any(|w| w == needle);
        assert!(found, "wide-string needle not found in PE32 init code");
        // Should contain fs:[0x30] PEB access bytes.
        let fs_peb = &[0x64, 0xA1, 0x30, 0x00, 0x00, 0x00];
        let found_fs = init.code.windows(fs_peb.len()).any(|w| w == fs_peb);
        assert!(found_fs, "fs:[0x30] PEB access not found in PE32 init code");
        // Should NOT contain gs: segment prefix (0x65 0x48) used by 64-bit.
        let gs_peb = &[0x65, 0x48, 0x8B];
        let found_gs = init.code.windows(gs_peb.len()).any(|w| w == gs_peb);
        assert!(
            !found_gs,
            "64-bit gs:[0x60] PEB access found in PE32 init code"
        );
        // Should NOT contain REX.W prefix (0x48).
        // (Some 0x48 bytes may appear as data, but the init code should not have REX prefixes.)
        // Just check it's smaller than the 64-bit version.
        let init64 = generate_pe_init_code(0x00410000, 0x00410000 - 16, 0x00401000, None, None)
            .expect("PE64 init code should succeed for comparison");
        assert!(
            init.code.len() < init64.code.len(),
            "PE32 init ({}) should be smaller than PE64 init ({})",
            init.code.len(),
            init64.code.len(),
        );
    }

    #[test]
    fn test_pe32_init_code_with_hooks() {
        let hook_lib = PeHookLibraryInfo {
            library_path: "my_hooks.dll".to_string(),
            handlers: vec![
                ("on_malloc".to_string(), 0x00420000),
                ("on_free".to_string(), 0x00420008),
            ],
        };
        let init = generate_pe32_init_code(
            0x00410000,
            0x00410000 - 16,
            0x00401000,
            Some(&hook_lib),
            None,
        )
        .expect("PE32 init code with hooks should succeed");
        let no_hooks = generate_pe32_init_code(0x00410000, 0x00410000 - 16, 0x00401000, None, None)
            .expect("PE32 init code without hooks should succeed");
        assert!(
            init.code.len() > no_hooks.code.len(),
            "PE32 hook init code ({}) should be larger than no-hook ({})",
            init.code.len(),
            no_hooks.code.len(),
        );
        // Verify the library path is embedded.
        let lib_bytes = b"my_hooks.dll\0";
        let found = init.code.windows(lib_bytes.len()).any(|w| w == lib_bytes);
        assert!(found, "library path not found in PE32 init code");
        // Verify handler names are embedded.
        assert!(init.code.windows(10).any(|w| w == b"on_malloc\0"));
        assert!(init.code.windows(8).any(|w| w == b"on_free\0"));
    }

    #[test]
    fn test_pe32_init_code_contains_afl_shm_needle() {
        let init = generate_pe32_init_code(0x00410000, 0x0040FFF0, 0x00401000, None, None)
            .expect("PE32 init code should succeed for SHM needle test");
        // Full wide-string needle: "__AFL_SHM_ID=" as UTF-16LE.
        let full_needle: Vec<u8> = b"__AFL_SHM_ID="
            .iter()
            .flat_map(|&c| vec![c, 0x00])
            .collect();
        let found = init
            .code
            .windows(full_needle.len())
            .any(|w| w == full_needle.as_slice());
        assert!(
            found,
            "full __AFL_SHM_ID= wide needle not found in PE32 init code"
        );
    }

    #[test]
    fn test_pe32_init_code_ends_with_jmp_to_oep() {
        let oep = 0x00401000u64;
        let init = generate_pe32_init_code(0x00410000, 0x0040FFF0, oep, None, None)
            .expect("PE32 init code should succeed for JMP OEP test");
        // The last 5 bytes should be a JMP rel32 to the original entry point.
        // Find the JMP (0xE9) near the end of executable code (before embedded data).
        // The code ends with JMP rel32 followed by embedded data (needle + padding).
        // Just verify there's at least one E9 with correct target.
        let code = &init.code;
        let mut found_jmp = false;
        for i in 0..code.len().saturating_sub(4) {
            if code[i] == 0xE9 {
                let rel = i32::from_le_bytes([code[i + 1], code[i + 2], code[i + 3], code[i + 4]]);
                let target = (init.va + i as u64 + 5).wrapping_add(rel as u64);
                if target == oep {
                    found_jmp = true;
                    break;
                }
            }
        }
        assert!(
            found_jmp,
            "JMP to original entry point not found in PE32 init code"
        );
    }

    #[test]
    fn test_pe32_persistent_wrapper_generation() {
        // Generate a PE32 persistent wrapper and verify basic properties.
        let wrapper_va = 0x00420000u64;
        let persistent_data_va = 0x0041F000u64;
        let data_va = 0x0041E000u64;
        let persistent_addr = 0x00401000u64;
        // Simulated displaced bytes: 3x NOP + 2-byte NOP = 5 bytes, valid x86-32.
        let displaced = [0x90, 0x90, 0x90, 0x66, 0x90];
        let result =
            generate_pe32_persistent_wrapper(&crate::trampoline::PersistentWrapperParams {
                wrapper_va,
                persistent_data_va,
                data_va,
                persistent_addr,
                displaced_bytes: &displaced,
                displaced_len: 5,
                persistent_count: 1000,
                include_forkserver: false,
            });
        assert!(
            result.is_ok(),
            "PE32 persistent wrapper generation failed: {:?}",
            result.err()
        );
        let wrapper = result.expect("PE32 persistent wrapper generation should succeed");
        assert!(
            !wrapper.code.is_empty(),
            "PE32 persistent wrapper code is empty"
        );
        assert!(
            wrapper.code.len() > 100,
            "PE32 persistent wrapper too short: {} bytes",
            wrapper.code.len(),
        );
        // Verify displaced bytes appear in the wrapper (after relocation).
        let has_nop_sequence = wrapper.code.windows(3).any(|w| w == [0x90, 0x90, 0x90]);
        assert!(
            has_nop_sequence,
            "displaced NOPs not found in PE32 persistent wrapper"
        );
    }

    #[test]
    fn test_pe32_persistent_wrapper_contains_counter() {
        let wrapper_va = 0x00420000u64;
        let persistent_data_va = 0x0041F000u64;
        let data_va = 0x0041E000u64;
        let persistent_addr = 0x00401000u64;
        let displaced = [0x90, 0x90, 0x90, 0x66, 0x90];
        let persistent_count: u32 = 5000;
        let result =
            generate_pe32_persistent_wrapper(&crate::trampoline::PersistentWrapperParams {
                wrapper_va,
                persistent_data_va,
                data_va,
                persistent_addr,
                displaced_bytes: &displaced,
                displaced_len: 5,
                persistent_count,
                include_forkserver: false,
            });
        assert!(
            result.is_ok(),
            "PE32 persistent wrapper generation failed: {:?}",
            result.err()
        );
        let wrapper =
            result.expect("PE32 persistent wrapper generation should succeed for counter test");
        // The persistent_count value (5000 = 0x1388) should appear as a little-endian imm32.
        let count_bytes = persistent_count.to_le_bytes();
        let found = wrapper.code.windows(4).any(|w| w == count_bytes);
        assert!(
            found,
            "persistent_count {} not found in PE32 wrapper code",
            persistent_count
        );
    }

    // ================================================================
    // Additional coverage tests for the unified init code generator
    // ================================================================

    #[test]
    fn test_pe64_init_code_ends_with_jmp_to_oep() {
        let oep = 0x140001000u64;
        let init = generate_pe_init_code(0x140010000, 0x140010000 - 16, oep, None, None)
            .expect("PE64 init code should succeed for JMP OEP test");
        let code = &init.code;
        let mut found_jmp = false;
        for i in 0..code.len().saturating_sub(4) {
            if code[i] == 0xE9 {
                let rel = i32::from_le_bytes([code[i + 1], code[i + 2], code[i + 3], code[i + 4]]);
                let target = (init.va + i as u64 + 5).wrapping_add(rel as u64);
                if target == oep {
                    found_jmp = true;
                    break;
                }
            }
        }
        assert!(
            found_jmp,
            "JMP to original entry point not found in PE64 init code"
        );
    }

    #[test]
    fn test_pe64_init_code_contains_afl_shm_needle() {
        let init = generate_pe_init_code(0x140010000, 0x140010000 - 16, 0x140001000, None, None)
            .expect("PE64 init code should succeed for SHM needle test");
        let full_needle: Vec<u8> = b"__AFL_SHM_ID="
            .iter()
            .flat_map(|&c| vec![c, 0x00])
            .collect();
        let found = init
            .code
            .windows(full_needle.len())
            .any(|w| w == full_needle.as_slice());
        assert!(
            found,
            "full __AFL_SHM_ID= wide needle not found in PE64 init code"
        );
    }

    #[test]
    fn test_pe64_init_code_contains_peb_access() {
        let init = generate_pe_init_code(0x140010000, 0x140010000 - 16, 0x140001000, None, None)
            .expect("PE64 init code should succeed for PEB access test");
        // gs:[0x60] access: 65 48 8B 04 25 60 00 00 00
        let gs_peb = [0x65u8, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00];
        let found = init.code.windows(gs_peb.len()).any(|w| w == gs_peb);
        assert!(found, "gs:[0x60] PEB access not found in PE64 init code");
    }

    #[test]
    fn test_pe32_init_code_contains_peb_access() {
        let init = generate_pe32_init_code(0x00410000, 0x0040FFF0, 0x00401000, None, None)
            .expect("PE32 init code should succeed for PEB access test");
        // fs:[0x30] access: 64 A1 30 00 00 00
        let fs_peb = [0x64u8, 0xA1, 0x30, 0x00, 0x00, 0x00];
        let found = init.code.windows(fs_peb.len()).any(|w| w == fs_peb);
        assert!(found, "fs:[0x30] PEB access not found in PE32 init code");
    }

    #[test]
    fn test_pe64_init_code_with_hooks_and_persistent() {
        let hook_lib = PeHookLibraryInfo {
            library_path: "hook.dll".to_string(),
            handlers: vec![
                ("on_entry".to_string(), 0x140020000),
                ("on_exit".to_string(), 0x140020008),
            ],
        };
        let init = generate_pe_init_code(
            0x140010000,
            0x140010000 - 16,
            0x140001000,
            Some(&hook_lib),
            Some(0x140030000),
        )
        .expect("PE64 init code with hooks + persistent should succeed");

        // Should be larger than hooks-only or persistent-only
        let hooks_only = generate_pe_init_code(
            0x140010000,
            0x140010000 - 16,
            0x140001000,
            Some(&hook_lib),
            None,
        )
        .unwrap();
        let persistent_only = generate_pe_init_code(
            0x140010000,
            0x140010000 - 16,
            0x140001000,
            None,
            Some(0x140030000),
        )
        .unwrap();

        assert!(
            init.code.len() > hooks_only.code.len(),
            "hooks+persistent ({}) should be larger than hooks-only ({})",
            init.code.len(),
            hooks_only.code.len()
        );
        assert!(
            init.code.len() > persistent_only.code.len(),
            "hooks+persistent ({}) should be larger than persistent-only ({})",
            init.code.len(),
            persistent_only.code.len()
        );

        // Verify hook strings are embedded
        assert!(init.code.windows(8).any(|w| w == b"hook.dll"));
        assert!(init.code.windows(8).any(|w| w == b"on_entry"));
        assert!(init.code.windows(7).any(|w| w == b"on_exit"));
    }

    #[test]
    fn test_pe64_hook_only_resolve_path_exists() {
        // When hooks are present, a hook-only resolve fallback block should be emitted.
        // This block re-walks kernel32 for LoadLibraryA + GetProcAddress even if SHM
        // setup fails. Verify its presence by checking the code is significantly larger
        // with hooks (the hook-only block adds ~300 bytes of kernel32 re-walk code).
        let hook_lib = PeHookLibraryInfo {
            library_path: "test.dll".to_string(),
            handlers: vec![("handler".to_string(), 0x140020000)],
        };
        let with_hooks = generate_pe_init_code(
            0x140010000,
            0x140010000 - 16,
            0x140001000,
            Some(&hook_lib),
            None,
        )
        .unwrap();
        let without_hooks =
            generate_pe_init_code(0x140010000, 0x140010000 - 16, 0x140001000, None, None).unwrap();

        // The hook-only resolve block adds kernel32 walk + export resolution + LoadLibraryA +
        // GetProcAddress calls + embedded strings. This should add at least 200 bytes.
        let delta = with_hooks.code.len() - without_hooks.code.len();
        assert!(
            delta >= 200,
            "hook-only resolve block too small: delta={delta} bytes (expected >= 200)"
        );

        // Verify the hook library string appears at least twice in the code:
        // once in the main path, once in the hook-only resolve block
        let dll_count = with_hooks
            .code
            .windows(8)
            .filter(|w| *w == b"test.dll")
            .count();
        assert!(
            dll_count >= 2,
            "expected hook library path to appear >= 2 times (main + hook-only), found {dll_count}"
        );
    }

    #[test]
    fn test_pe32_hook_only_resolve_path_exists() {
        let hook_lib = PeHookLibraryInfo {
            library_path: "test.dll".to_string(),
            handlers: vec![("handler".to_string(), 0x00420000)],
        };
        let with_hooks =
            generate_pe32_init_code(0x00410000, 0x0040FFF0, 0x00401000, Some(&hook_lib), None)
                .unwrap();
        let without_hooks =
            generate_pe32_init_code(0x00410000, 0x0040FFF0, 0x00401000, None, None).unwrap();

        let delta = with_hooks.code.len() - without_hooks.code.len();
        assert!(
            delta >= 200,
            "PE32 hook-only resolve block too small: delta={delta} bytes (expected >= 200)"
        );

        let dll_count = with_hooks
            .code
            .windows(8)
            .filter(|w| *w == b"test.dll")
            .count();
        assert!(
            dll_count >= 2,
            "PE32: expected hook library path >= 2 times, found {dll_count}"
        );
    }

    #[test]
    fn test_pe64_prologue_saves_callee_saved_regs() {
        let init =
            generate_pe_init_code(0x140010000, 0x140010000 - 16, 0x140001000, None, None).unwrap();
        let code = &init.code;

        // push rbp (0x55), push rbx (0x53), push rsi (0x56), push rdi (0x57)
        // push r12 (41 54), push r13 (41 55), push r14 (41 56), push r15 (41 57)
        assert_eq!(code[0], 0x55, "first byte should be push rbp");
        // mov rbp, rsp (48 89 E5)
        assert_eq!(&code[1..4], &[0x48, 0x89, 0xE5], "expected mov rbp, rsp");

        // Epilogue: verify pop sequence exists (in reverse order)
        // pop r15 (41 5F), pop r14 (41 5E), pop r13 (41 5D), pop r12 (41 5C),
        // pop rdi (5F), pop rsi (5E), pop rbx (5B), pop rbp (5D)
        let epilogue = [
            0x41u8, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0x5D,
        ];
        let found = code.windows(epilogue.len()).any(|w| w == epilogue);
        assert!(
            found,
            "callee-saved register restore sequence not found in PE64 code"
        );
    }

    /// Where the PE64 init code builds the shared-memory name, and where the OpenFileMappingA
    /// call reads it from, worked out from the emitted bytes alone.
    #[test]
    fn test_pe64_shm_name_is_read_from_where_it_is_built() {
        let init =
            generate_pe_init_code(0x140010000, 0x140010000 - 16, 0x140001000, None, None).unwrap();
        let code = &init.code;

        // sub rsp, imm32 (48 81 EC): the locals reserved by the prologue.
        let sub = code
            .windows(7)
            .find(|w| w[..3] == [0x48, 0x81, 0xEC])
            .expect("no `sub rsp, imm32` in the prologue");
        let locals = i32::from_le_bytes(sub[3..7].try_into().unwrap());
        // The prologue pushes rbp, then (after `mov rbp, rsp`) seven more registers.
        let frame = 7 * 8 + locals;

        // lea rdi, [rsp + disp8] (48 8D 7C 24 xx): where the name is built.
        let built = code
            .windows(5)
            .find(|w| w[..4] == [0x48, 0x8D, 0x7C, 0x24])
            .map(|w| i32::from(w[4]))
            .expect("the name is not built at an rsp offset");

        // lea r8, [rbp + disp32] (4C 8D 85 ..): where OpenFileMappingA is told to look.
        let reads: Vec<i32> = code
            .windows(7)
            .filter(|w| w[..3] == [0x4C, 0x8D, 0x85])
            .map(|w| i32::from_le_bytes(w[3..7].try_into().unwrap()))
            .collect();
        assert!(
            !reads.is_empty(),
            "OpenFileMappingA is never given the name"
        );
        for read in reads {
            assert_eq!(
                read,
                built - frame,
                "the name is built at rbp{:+} but read from rbp{read:+}",
                built - frame
            );
        }
    }

    #[test]
    fn test_pe32_prologue_saves_callee_saved_regs() {
        let init = generate_pe32_init_code(0x00410000, 0x0040FFF0, 0x00401000, None, None).unwrap();
        let code = &init.code;

        // push ebp (0x55), push ebx (53), push esi (56), push edi (57), then mov ebp,esp (89 E5):
        // the frame pointer is set after the pushes, so the slots below it are free.
        assert_eq!(code[0], 0x55, "first byte should be push ebp");
        assert_eq!(code[1], 0x53, "expected push ebx");
        assert_eq!(code[2], 0x56, "expected push esi");
        assert_eq!(code[3], 0x57, "expected push edi");
        assert_eq!(&code[4..6], &[0x89, 0xE5], "expected mov ebp, esp");

        // Epilogue: mov esp, ebp (89 EC), pop edi (5F), pop esi (5E), pop ebx (5B), pop ebp (5D)
        let epilogue = [0x5Fu8, 0x5E, 0x5B, 0x5D];
        let found = code.windows(epilogue.len()).any(|w| w == epilogue);
        assert!(
            found,
            "callee-saved register restore sequence not found in PE32 code"
        );
    }

    // ================================================================
    // The entry point: programs, DLLs and the arguments the loader passes
    // ================================================================

    /// Where the init code and the original entry point sit in the tests below.
    fn entry_test_addresses(arch: PeArch) -> (u64, u64) {
        if arch.is_64bit() {
            (0x1_8001_0000, 0x1_8000_1000)
        } else {
            (0x1001_0000, 0x1000_1000)
        }
    }

    /// The instructions of the init code up to and including its last one: the jump to the
    /// original entry point, or the return of a DLL that has none. The needle and the strings
    /// after it are data.
    fn init_instructions(kind: &str, original: bool, arch: PeArch) -> Vec<iced_x86::Instruction> {
        use iced_x86::{Decoder, DecoderOptions, Mnemonic};
        let (init_va, entry_va) = entry_test_addresses(arch);
        let entry = match (kind, original) {
            ("exe", _) => PeEntry::Exe { original: entry_va },
            ("dll", true) => PeEntry::Dll {
                original: Some(entry_va),
            },
            ("dll", false) => PeEntry::Dll { original: None },
            _ => unreachable!(),
        };
        let init = generate_pe_init_code_impl(init_va, init_va - 16, entry, None, None, arch)
            .expect("init code");
        let bitness = if arch.is_64bit() { 64 } else { 32 };
        let mut decoder = Decoder::with_ip(bitness, &init.code, init_va, DecoderOptions::NONE);
        let mut out = Vec::new();
        while decoder.can_decode() {
            let i = decoder.decode();
            assert!(!i.is_invalid(), "undecodable byte at 0x{:x}", i.ip());
            let last = if original {
                i.mnemonic() == Mnemonic::Jmp && i.near_branch_target() == entry_va
            } else {
                i.mnemonic() == Mnemonic::Ret
            };
            out.push(i);
            if last {
                return out;
            }
        }
        panic!("the init code never hands over");
    }

    #[test]
    fn test_pe64_dll_init_code_runs_for_the_process_attach_only() {
        use iced_x86::{Mnemonic, Register};
        let code = init_instructions("dll", true, PeArch::X64);
        // cmp edx, 1 (the reason is the second argument); jne <hand over>.
        assert_eq!(code[0].mnemonic(), Mnemonic::Cmp);
        assert_eq!(code[0].op0_register(), Register::EDX);
        assert_eq!(code[0].immediate(1), 1, "DLL_PROCESS_ATTACH");
        assert_eq!(code[1].mnemonic(), Mnemonic::Jne);
        // Any other reason lands on the jump to DllMain with nothing saved and nothing changed:
        // not on the instructions that load the saved arguments again.
        let hand_over = code.last().unwrap();
        assert_eq!(hand_over.mnemonic(), Mnemonic::Jmp);
        assert_eq!(code[1].near_branch_target(), hand_over.ip());
    }

    #[test]
    fn test_pe32_dll_init_code_runs_for_the_process_attach_only() {
        use iced_x86::{Mnemonic, Register};
        let code = init_instructions("dll", true, PeArch::X86);
        // cmp dword [esp + 8], 1: below the return address are hInstance, then the reason.
        assert_eq!(code[0].mnemonic(), Mnemonic::Cmp);
        assert_eq!(code[0].memory_base(), Register::ESP);
        assert_eq!(code[0].memory_displacement32(), 8);
        assert_eq!(code[0].immediate(1), 1, "DLL_PROCESS_ATTACH");
        assert_eq!(code[1].mnemonic(), Mnemonic::Jne);
        let hand_over = code.last().unwrap();
        assert_eq!(hand_over.mnemonic(), Mnemonic::Jmp);
        assert_eq!(code[1].near_branch_target(), hand_over.ip());
    }

    /// A program's entry point is not gated: it is called once, and always has to be
    /// instrumented.
    #[test]
    fn test_an_executable_has_no_attach_test() {
        use iced_x86::Mnemonic;
        for arch in [PeArch::X64, PeArch::X86] {
            let code = init_instructions("exe", true, arch);
            // The prologue comes first: an executable's init code looks at no reason.
            assert_eq!(code[0].mnemonic(), Mnemonic::Push);
        }
    }

    /// The Win64 init code overwrites rcx, rdx, r8 and r9 (they carry the arguments of its own
    /// calls). The arguments of the entry point are kept in the home space the caller reserved
    /// and loaded again just before the jump. For a DLL they are hInstance, the reason and the
    /// reserved pointer of `DllMain`.
    #[test]
    fn test_pe64_init_code_gives_the_entry_point_its_arguments_back() {
        use iced_x86::{Mnemonic, OpKind, Register};
        let args = [Register::RCX, Register::RDX, Register::R8, Register::R9];
        for kind in ["exe", "dll"] {
            let code = init_instructions(kind, true, PeArch::X64);

            // After `push rbp; mov rbp, rsp` the home space is at [rbp + 16 ..].
            let stores: Vec<(usize, Register, u64)> = code
                .iter()
                .enumerate()
                .filter(|(_, i)| {
                    i.mnemonic() == Mnemonic::Mov
                        && i.op0_kind() == OpKind::Memory
                        && i.memory_base() == Register::RBP
                        && (16..=40).contains(&i.memory_displacement64())
                })
                .map(|(n, i)| (n, i.op1_register(), i.memory_displacement64()))
                .collect();
            let expected_stores: Vec<(Register, u64)> =
                args.iter().copied().zip([16, 24, 32, 40]).collect();
            assert_eq!(
                stores.iter().map(|&(_, r, d)| (r, d)).collect::<Vec<_>>(),
                expected_stores,
                "{kind}: the argument registers are not saved in the home space"
            );

            // With rbp popped, the same slots are at [rsp + 8 ..], loaded right before the jump.
            let n = code.len();
            let loads: Vec<(Register, u64)> = code[n - 5..n - 1]
                .iter()
                .map(|i| {
                    assert_eq!(i.mnemonic(), Mnemonic::Mov);
                    assert_eq!(i.op1_kind(), OpKind::Memory);
                    assert_eq!(i.memory_base(), Register::RSP);
                    (i.op0_register(), i.memory_displacement64())
                })
                .collect();
            let expected_loads: Vec<(Register, u64)> =
                args.iter().copied().zip([8, 16, 24, 32]).collect();
            assert_eq!(
                loads, expected_loads,
                "{kind}: the arguments are not loaded again"
            );
            assert_eq!(code[n - 6].mnemonic(), Mnemonic::Pop, "{kind}: pop rbp");
            assert_eq!(code[n - 6].op0_register(), Register::RBP);

            // Saved before the first call can clobber them; loaded after the last one.
            let first_call = code
                .iter()
                .position(|i| i.mnemonic() == Mnemonic::Call)
                .expect("the init code calls the loader's functions");
            let last_call = code
                .iter()
                .rposition(|i| i.mnemonic() == Mnemonic::Call)
                .unwrap();
            assert!(stores.iter().all(|&(at, _, _)| at < first_call), "{kind}");
            assert!(last_call < n - 6, "{kind}");
        }
    }

    /// The callee-saved registers the prologue pushes are what the entry point's caller gets
    /// back, so nothing the init code keeps in its frame may be stored on top of them. The frame
    /// is worked out from the prologue alone (every `push` up to the `sub` that makes room for
    /// the locals, and where `mov ebp/rbp, esp/rsp` puts the frame pointer among them), and
    /// every operand addressed through the frame pointer after that is checked against it. The
    /// slots are offsets from the stack pointer at entry, where 0 is the return address.
    #[test]
    fn test_init_code_frame_does_not_overlap_saved_registers() {
        use iced_x86::{Mnemonic, OpKind, Register};
        for (arch, bp, sp, word) in [
            (PeArch::X64, Register::RBP, Register::RSP, 8i64),
            (PeArch::X86, Register::EBP, Register::ESP, 4i64),
        ] {
            for kind in ["exe", "dll"] {
                let code = init_instructions(kind, true, arch);
                // The DLL's attach test comes before the prologue.
                let mut n = code
                    .iter()
                    .position(|i| i.mnemonic() == Mnemonic::Push)
                    .expect("no prologue");
                let mut at = 0i64; // the stack pointer, relative to its value at entry
                let mut saved: Vec<std::ops::Range<i64>> = Vec::new();
                let mut frame_pointer = None;
                while n < code.len() {
                    let i = &code[n];
                    n += 1;
                    match i.mnemonic() {
                        Mnemonic::Push => {
                            at -= word;
                            saved.push(at..at + word);
                        }
                        Mnemonic::Mov
                            if i.op0_kind() == OpKind::Register
                                && i.op0_register() == bp
                                && i.op1_register() == sp =>
                        {
                            frame_pointer = Some(at);
                        }
                        Mnemonic::Sub if i.op0_register() == sp => break,
                        _ => {}
                    }
                }
                let frame_pointer = frame_pointer.expect("the frame pointer is never set");
                // rbp/ebp, rbx, rsi, rdi and (x64) r12-r15.
                assert_eq!(saved.len(), if arch.is_64bit() { 8 } else { 4 });

                for i in &code[n..] {
                    if i.memory_base() != bp {
                        continue;
                    }
                    let disp = if arch.is_64bit() {
                        i.memory_displacement64() as i64
                    } else {
                        i.memory_displacement32() as i32 as i64
                    };
                    let slot = frame_pointer + disp;
                    assert!(
                        slot < 0,
                        "{kind}/{arch:?}: {:?} at 0x{:x} addresses {slot:+}, in the caller's frame",
                        i.mnemonic(),
                        i.ip()
                    );
                    assert!(
                        !saved.iter().any(|s| s.contains(&slot)),
                        "{kind}/{arch:?}: {:?} at 0x{:x} addresses {slot:+}, where a saved \
                         register is",
                        i.mnemonic(),
                        i.ip()
                    );
                }
            }
        }
    }

    /// The kernel32 functions the 32-bit init code calls are stdcall: each pops its own
    /// arguments. An `add esp, N` after the call pops them a second time and lets the stack
    /// pointer climb through the frame, into the slots that hold the function pointers.
    #[test]
    fn test_pe32_init_code_leaves_stdcall_arguments_to_the_callee() {
        let hook_lib = PeHookLibraryInfo {
            library_path: "hooks.dll".to_string(),
            handlers: vec![
                ("on_a".to_string(), 0x1002_0000),
                ("on_b".to_string(), 0x1002_0004),
            ],
        };
        for hooks in [None, Some(&hook_lib)] {
            let (init_va, entry_va) = entry_test_addresses(PeArch::X86);
            let entry = PeEntry::Exe { original: entry_va };
            let init =
                generate_pe_init_code_impl(init_va, init_va - 16, entry, hooks, None, PeArch::X86)
                    .expect("init code");
            // call [ebp + disp8] is FF 55 xx; add esp, imm8 is 83 C4 xx.
            let calls = init
                .code
                .windows(2)
                .filter(|w| w[0] == 0xFF && w[1] == 0x55)
                .count();
            // OpenFileMappingA and MapViewOfFile, and with a hook library LoadLibraryA and
            // one GetProcAddress per handler, on each of the two paths that resolve them.
            assert!(
                calls >= if hooks.is_some() { 8 } else { 2 },
                "{calls} calls"
            );
            let popped_twice = init
                .code
                .windows(5)
                .filter(|w| w[0] == 0xFF && w[1] == 0x55 && w[3] == 0x83 && w[4] == 0xC4)
                .count();
            assert_eq!(
                popped_twice, 0,
                "a stdcall call is followed by `add esp, N`"
            );
        }
    }

    #[test]
    fn test_a_dll_without_an_entry_point_answers_true_itself() {
        use iced_x86::{Mnemonic, Register};
        for arch in [PeArch::X64, PeArch::X86] {
            let code = init_instructions("dll", false, arch);
            let n = code.len();
            let (mov, ret) = (&code[n - 2], &code[n - 1]);
            assert_eq!(mov.mnemonic(), Mnemonic::Mov);
            assert_eq!(mov.op0_register(), Register::EAX);
            assert_eq!(mov.immediate(1), 1, "TRUE");
            assert_eq!(ret.mnemonic(), Mnemonic::Ret);
            if arch.is_64bit() {
                assert_eq!(ret.op_count(), 0, "plain ret");
            } else {
                // A stdcall DllMain pops its three arguments, once.
                assert_eq!(ret.immediate(0), 12, "ret 12");
                assert_eq!(
                    code.iter()
                        .filter(|i| i.mnemonic() == Mnemonic::Ret)
                        .count(),
                    1,
                    "the arguments must be popped exactly once"
                );
            }
            // The other reasons get the same answer; nothing else is executed for them.
            assert_eq!(code[1].mnemonic(), Mnemonic::Jne);
            assert_eq!(code[1].near_branch_target(), mov.ip());
            // And no jump leaves the code (there is nothing to jump to).
            assert!(
                !code.iter().any(|i| i.mnemonic() == Mnemonic::Jmp
                    && i.near_branch_target() == entry_test_addresses(arch).1),
                "a jump to the original entry point, which does not exist"
            );
        }
    }

    #[test]
    fn test_pe_entry_comes_from_the_header() {
        let mut ctx = layout_ctx(true, 0x1_4000_0000);
        assert_eq!(
            PeEntry::of(&ctx).unwrap(),
            PeEntry::Exe {
                original: 0x1_4000_1000
            }
        );
        ctx.is_dll = true;
        assert_eq!(
            PeEntry::of(&ctx).unwrap(),
            PeEntry::Dll {
                original: Some(0x1_4000_1000)
            }
        );
        // AddressOfEntryPoint == 0: a DLL can do without, a program cannot.
        ctx.entry_point = ctx.image_base;
        assert_eq!(PeEntry::of(&ctx).unwrap(), PeEntry::Dll { original: None });
        ctx.is_dll = false;
        let err = PeEntry::of(&ctx).unwrap_err();
        assert!(format!("{err:#}").contains("no entry point"), "{err:#}");
    }

    // ================================================================
    // After the set-up: straight to the hand-over, every look-up done once
    // ================================================================

    /// The init code of a program for `arch` whose hook library has `handlers` handlers
    /// (none: no hook library), with the address it is placed at and the address of the
    /// original entry point.
    fn set_up_test_code(arch: PeArch, handlers: usize) -> (Vec<u8>, u64, u64) {
        let (init_va, entry_va) = entry_test_addresses(arch);
        let library = (handlers > 0).then(|| PeHookLibraryInfo {
            library_path: "handlers.dll".to_string(),
            handlers: (0..handlers)
                .map(|i| (format!("handler_{i}"), init_va + 0x8000 + i as u64 * 8))
                .collect(),
        });
        let entry = PeEntry::Exe { original: entry_va };
        let init =
            generate_pe_init_code_impl(init_va, init_va - 16, entry, library.as_ref(), None, arch)
                .expect("init code");
        (init.init.code, init_va, entry_va)
    }

    /// Every instruction of the init code that can run once control is at `start`: both
    /// sides of a conditional jump, the target of a direct jump, and what follows a call.
    /// A path ends where it leaves the code. (The strings that are embedded in the code are
    /// never decoded, because nothing jumps into them.)
    fn runs_from(
        code: &[u8],
        init_va: u64,
        start: u64,
        arch: PeArch,
    ) -> std::collections::BTreeMap<u64, iced_x86::Instruction> {
        use iced_x86::{Decoder, DecoderOptions, FlowControl};
        let bitness = if arch.is_64bit() { 64 } else { 32 };
        let end = init_va + code.len() as u64;
        let mut seen = std::collections::BTreeMap::new();
        let mut work = vec![start];
        while let Some(va) = work.pop() {
            if va < init_va || va >= end || seen.contains_key(&va) {
                continue;
            }
            let rest = &code[(va - init_va) as usize..];
            let i = Decoder::with_ip(bitness, rest, va, DecoderOptions::NONE).decode();
            assert!(!i.is_invalid(), "undecodable instruction at 0x{va:x}");
            match i.flow_control() {
                FlowControl::Next | FlowControl::Call | FlowControl::IndirectCall => {
                    work.push(i.next_ip());
                }
                FlowControl::ConditionalBranch => {
                    work.push(i.next_ip());
                    work.push(i.near_branch_target());
                }
                FlowControl::UnconditionalBranch => work.push(i.near_branch_target()),
                _ => {}
            }
            seen.insert(va, i);
        }
        seen
    }

    /// The last step of the set-up: the instruction that stores the address of the mapped
    /// shared memory in the data area (`mov [r12], rax`, or `mov [esi], eax` in 32-bit
    /// code). Everything in front of it is code, so it is found by decoding from the start.
    fn shm_pointer_store(code: &[u8], init_va: u64, arch: PeArch) -> iced_x86::Instruction {
        use iced_x86::{Decoder, DecoderOptions, Mnemonic, OpKind, Register};
        let (bitness, base, value) = if arch.is_64bit() {
            (64, Register::R12, Register::RAX)
        } else {
            (32, Register::ESI, Register::EAX)
        };
        let mut decoder = Decoder::with_ip(bitness, code, init_va, DecoderOptions::NONE);
        while decoder.can_decode() {
            let i = decoder.decode();
            if i.mnemonic() == Mnemonic::Mov
                && i.op0_kind() == OpKind::Memory
                && i.memory_base() == base
                && i.memory_index() == Register::None
                && i.memory_displacement32() == 0
                && i.op1_register() == value
            {
                return i;
            }
        }
        panic!("the init code never stores the shared-memory pointer");
    }

    /// How many of `instructions` call through the frame slot `[rbp + slot]` / `[ebp + slot]`.
    /// The init code keeps the kernel32 functions it has found in such slots.
    fn calls_through_frame_slot(
        instructions: &std::collections::BTreeMap<u64, iced_x86::Instruction>,
        arch: PeArch,
        slot: i32,
    ) -> usize {
        use iced_x86::{Mnemonic, OpKind, Register};
        let frame = if arch.is_64bit() {
            Register::RBP
        } else {
            Register::EBP
        };
        instructions
            .values()
            .filter(|i| {
                i.mnemonic() == Mnemonic::Call
                    && i.op0_kind() == OpKind::Memory
                    && i.memory_base() == frame
                    && i.memory_displacement32() as i32 == slot
            })
            .count()
    }

    /// The frame slots of LoadLibraryA and GetProcAddress.
    fn hook_function_slots(arch: PeArch) -> (i32, i32) {
        if arch.is_64bit() {
            (-0x58, -0x60)
        } else {
            (-0x1C, -0x20)
        }
    }

    /// Is the jump to the original entry point among `instructions`?
    fn hands_over(
        instructions: &std::collections::BTreeMap<u64, iced_x86::Instruction>,
        entry_va: u64,
    ) -> bool {
        instructions
            .values()
            .any(|i| i.mnemonic() == iced_x86::Mnemonic::Jmp && i.near_branch_target() == entry_va)
    }

    /// Once the shared memory is mapped (and the handlers of a hook library are looked up)
    /// the init code is done. It used to run on into the loop that steps to the next
    /// environment variable, with a pointer the set-up had long since reused, and from the
    /// end of that scan into the code for a process without shared memory, which loaded the
    /// hook library and looked every handler up a second time.
    #[test]
    fn test_after_the_set_up_the_init_code_goes_straight_to_the_hand_over() {
        for arch in [PeArch::X64, PeArch::X86] {
            for handlers in [0usize, 2] {
                let what = format!("{arch:?}, {handlers} handlers");
                let (code, init_va, entry_va) = set_up_test_code(arch, handlers);
                let store = shm_pointer_store(&code, init_va, arch);
                let rest = runs_from(&code, init_va, store.next_ip(), arch);

                // Nothing that runs after the set-up lies in front of it: the scan of the
                // environment is not entered again.
                let first = *rest.keys().next().expect("code follows the set-up");
                assert!(
                    first > store.ip(),
                    "{what}: after the set-up at 0x{:x} control goes back to 0x{first:x}",
                    store.ip()
                );
                assert!(
                    hands_over(&rest, entry_va),
                    "{what}: no hand-over after the set-up"
                );

                // The library is loaded once, and each handler is looked up once.
                let (load_library, get_proc_address) = hook_function_slots(arch);
                assert_eq!(
                    calls_through_frame_slot(&rest, arch, load_library),
                    usize::from(handlers > 0),
                    "{what}: calls of LoadLibraryA after the set-up"
                );
                assert_eq!(
                    calls_through_frame_slot(&rest, arch, get_proc_address),
                    handlers,
                    "{what}: calls of GetProcAddress after the set-up"
                );
            }
        }
    }

    /// The other way out of the set-up: there is no shared memory (the variable is not in
    /// the environment, say). The first conditional jump of the code takes that path. The
    /// handlers of a hook library still have to be looked up there, once.
    #[test]
    fn test_without_shared_memory_the_handlers_are_still_looked_up_once() {
        use iced_x86::{Decoder, DecoderOptions, FlowControl};
        for arch in [PeArch::X64, PeArch::X86] {
            for handlers in [0usize, 2] {
                let what = format!("{arch:?}, {handlers} handlers");
                let (code, init_va, entry_va) = set_up_test_code(arch, handlers);
                let bitness = if arch.is_64bit() { 64 } else { 32 };
                let mut decoder = Decoder::with_ip(bitness, &code, init_va, DecoderOptions::NONE);
                let no_shared_memory = loop {
                    let i = decoder.decode();
                    assert!(!i.is_invalid());
                    if i.flow_control() == FlowControl::ConditionalBranch {
                        break i.near_branch_target();
                    }
                };
                let rest = runs_from(&code, init_va, no_shared_memory, arch);
                assert!(hands_over(&rest, entry_va), "{what}: no hand-over");
                let (load_library, get_proc_address) = hook_function_slots(arch);
                assert_eq!(
                    calls_through_frame_slot(&rest, arch, load_library),
                    usize::from(handlers > 0),
                    "{what}: calls of LoadLibraryA without shared memory"
                );
                assert_eq!(
                    calls_through_frame_slot(&rest, arch, get_proc_address),
                    handlers,
                    "{what}: calls of GetProcAddress without shared memory"
                );
            }
        }
    }

    #[test]
    fn test_pe_init_code_multiple_handlers() {
        // Test with many handlers to verify scaling
        let handlers: Vec<(String, u64)> = (0..8)
            .map(|i| (format!("handler_{i}"), 0x140020000 + i as u64 * 8))
            .collect();
        let hook_lib = PeHookLibraryInfo {
            library_path: "multi.dll".to_string(),
            handlers,
        };

        let init64 = generate_pe_init_code(
            0x140010000,
            0x140010000 - 16,
            0x140001000,
            Some(&hook_lib),
            None,
        )
        .expect("PE64 with 8 handlers should succeed");

        let init32 =
            generate_pe32_init_code(0x00410000, 0x0040FFF0, 0x00401000, Some(&hook_lib), None)
                .expect("PE32 with 8 handlers should succeed");

        // Verify all handler names are embedded
        for i in 0..8 {
            let name = format!("handler_{i}");
            assert!(
                init64
                    .code
                    .windows(name.len())
                    .any(|w| w == name.as_bytes()),
                "PE64: handler name '{name}' not found in code"
            );
            assert!(
                init32
                    .code
                    .windows(name.len())
                    .any(|w| w == name.as_bytes()),
                "PE32: handler name '{name}' not found in code"
            );
        }
    }

    #[test]
    fn test_djb2_hash_known_values() {
        // Verify DJB2 produces expected values for known inputs
        assert_eq!(djb2_hash(b""), 5381);
        assert_eq!(
            djb2_hash(b"a"),
            5381u32.wrapping_mul(33).wrapping_add(b'a' as u32)
        );
        // Verify determinism
        assert_eq!(
            djb2_hash(b"OpenFileMappingA"),
            djb2_hash(b"OpenFileMappingA")
        );
        // Verify the 6 critical function hashes are all distinct
        let hashes: Vec<u32> = [
            "OpenFileMappingA",
            "MapViewOfFile",
            "LoadLibraryA",
            "GetProcAddress",
            "ReadFile",
            "WriteFile",
        ]
        .iter()
        .map(|s| djb2_hash(s.as_bytes()))
        .collect();
        for i in 0..hashes.len() {
            for j in (i + 1)..hashes.len() {
                assert_ne!(
                    hashes[i], hashes[j],
                    "hash collision between functions {i} and {j}"
                );
            }
        }
    }

    // ================================================================
    // Layout checks
    // ================================================================

    /// A context with a 4 KiB `.text` at `image_base + 0x1000`; only what `check_layout`
    /// reads is meaningful.
    fn layout_ctx(is_64bit: bool, image_base: u64) -> PeContext {
        let text_va = image_base + 0x1000;
        PeContext {
            text: crate::pe::TextSection {
                va: text_va,
                offset: 0x400,
                size: 0x1000,
            },
            entry_point: text_va,
            func_symbols: vec![],
            pdata_functions: vec![],
            highest_va_end: text_va + 0x1000,
            is_dll: false,
            is_64bit,
            image_base,
            section_alignment: 0x1000,
            file_alignment: 0x200,
            size_of_image: 0x3000,
            size_of_headers: 0x400,
            number_of_sections: 1,
            sections: vec![],
            pe_sig_offset: 0,
            coff_header_offset: 0,
            optional_header_offset: 0,
            section_table_offset: 0,
            entry_point_field_offset: 0,
            size_of_image_field_offset: 0,
            number_of_sections_field_offset: 0,
            checksum_field_offset: 0,
            size_of_code_field_offset: 0,
            size_of_initialized_data_field_offset: 0,
            has_reloc: false,
            imports: vec![],
            text_data_ranges: vec![],
            appended: None,
        }
    }

    #[test]
    fn layout_accepts_a_section_next_to_the_code() {
        let ctx = layout_ctx(true, 0x1_4000_0000);
        check_layout(&ctx, 0x1_4000_3000, 0x10_000, &[], None).unwrap();
        let ctx32 = layout_ctx(false, 0x40_0000);
        check_layout(&ctx32, 0x40_3000, 0x10_000, &[], None).unwrap();
    }

    #[test]
    fn layout_rejects_a_section_more_than_2gib_from_the_code() {
        let ctx = layout_ctx(true, 0x1_4000_0000);
        let err = check_layout(&ctx, 0x1_4000_0000 + 0xC000_0000, 0x1000, &[], None).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("in reach of the original") && msg.contains("GiB"),
            "{msg}"
        );
    }

    #[test]
    fn layout_rejects_a_hook_far_from_the_new_section() {
        // The text is fine, but a hook target in another section far below it is not.
        let ctx = layout_ctx(true, 0x1_4000_0000);
        let hook = crate::hooks::ResolvedHook {
            target_va: 0x1000,
            file_offset: 0,
            displaced_bytes: vec![0x90; 5],
            displaced_len: 5,
            mode: crate::hooks::HookMode::Pre,
            source: HookSource::Shellcode(vec![0xC3]),
            condition: None,
            toggle_index: 0,
            initial_enabled: true,
            return_slot_index: None,
        };
        assert!(check_layout(&ctx, 0x1_4000_3000, 0x1000, &[hook], None).is_err());
    }

    #[test]
    fn layout_rejects_absurd_sizes_and_wraparound() {
        let ctx = layout_ctx(true, 0x1_4000_0000);
        assert!(check_layout(&ctx, 0x1_4000_3000, MAX_SECTION_SIZE + 1, &[], None).is_err());
        assert!(check_layout(&ctx, u64::MAX - 0x10, 0x1000, &[], None).is_err());
    }

    #[test]
    fn layout_keeps_a_32_bit_image_below_4gib() {
        let ctx = layout_ctx(false, 0x40_0000);
        let err = check_layout(&ctx, 0xFFFF_F000, 0x2000, &[], None).unwrap_err();
        assert!(format!("{err:#}").contains("4 GiB"), "{err:#}");
    }

    #[test]
    fn header_fields_that_do_not_fit_in_32_bits_are_errors() {
        assert_eq!(u32_field(0x1234, "x").unwrap(), 0x1234);
        let err = u32_field(0x1_0000_0000, "section size").unwrap_err();
        assert!(err.to_string().contains("section size"), "{err}");
    }

    // ================================================================
    // The absolute addresses in the added code, as the generators report them
    // ================================================================

    /// How much higher the second of two builds of the same code is placed. The low byte is
    /// not zero, so that a word which follows the base differs from its first byte on.
    const MOVED_BY: u32 = 0x0123_4567;

    /// Compare `low` with `high`, the same code generated for addresses [`MOVED_BY`]
    /// higher, and return the offsets of the 32-bit words that are higher by exactly that
    /// much: the words that hold an absolute address. That is found out here without asking
    /// the generator. Code that differs in any other way fails the test.
    fn words_that_follow_the_base(low: &[u8], high: &[u8]) -> Vec<usize> {
        assert_eq!(
            low.len(),
            high.len(),
            "the code has another size at another base"
        );
        let mut words = Vec::new();
        let mut at = 0;
        while at < low.len() {
            if low[at] == high[at] {
                at += 1;
                continue;
            }
            let word = |code: &[u8]| {
                let bytes = code.get(at..at + 4).expect("a whole word");
                u32::from_le_bytes(bytes.try_into().unwrap())
            };
            assert_eq!(
                word(high),
                word(low).wrapping_add(MOVED_BY),
                "offset {at}: the two builds differ, and not by the distance between them"
            );
            words.push(at);
            at += 4;
        }
        words
    }

    fn word_at(code: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(code[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn the_32_bit_trampoline_reports_its_absolute_words_and_its_displaced_code() {
        const BLOCK: u64 = 0x0040_1000;
        const DATA: u64 = 0x0041_0000;
        const TRAMPOLINE: u64 = 0x0041_0040;
        let windows: [&[u8]; 3] = [
            // push ebp ; mov ebp, esp ; sub esp, 0x18
            &[0x55, 0x89, 0xE5, 0x83, 0xEC, 0x18],
            // mov eax, 1 ; call +0x40 (relocated as call .L ; add [esp], delta ; jmp)
            &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xE8, 0x40, 0x00, 0x00, 0x00],
            // xor eax, eax ; test eax, eax ; jz +0x10 (a short branch that becomes a near one)
            &[0x31, 0xC0, 0x85, 0xC0, 0x74, 0x10],
        ];
        for displaced in windows {
            let build = |moved: u64| {
                let block = BasicBlock {
                    va: BLOCK + moved,
                    file_offset: 0x400,
                    displaced_len: displaced.len(),
                    displaced_bytes: displaced.to_vec(),
                    block_id: 0xBEEF,
                };
                generate_trampoline_pe32(TRAMPOLINE + moved, DATA + moved, &block)
                    .expect("trampoline")
            };
            let (low, notes) = build(0);
            let (high, high_notes) = build(u64::from(MOVED_BY));
            assert_eq!(notes, high_notes, "the notes do not depend on the base");

            // Every word that follows the base is reported, and nothing else is.
            assert_eq!(
                notes.absolute_words,
                words_that_follow_the_base(&low.code, &high.code),
                "window {displaced:02x?}"
            );
            let addresses: Vec<u32> = notes
                .absolute_words
                .iter()
                .map(|&at| word_at(&low.code, at))
                .collect();
            let prev_loc = (DATA + PREV_LOC_OFFSET) as u32;
            assert_eq!(addresses, [DATA as u32, prev_loc, prev_loc]);

            // The copy of the displaced instructions is where the notes say, and the jump
            // back follows it.
            let (at, len) = notes
                .displaced
                .expect("the generator knows where the copy is");
            let copy = relocate_instructions_pe32(displaced, BLOCK, TRAMPOLINE + at as u64)
                .expect("relocation");
            assert_eq!(low.code[at..at + len], copy[..]);
            assert_eq!(low.code.len(), at + len + 5);
            assert_eq!(low.code[at + len], 0xE9);
        }
    }

    #[test]
    fn the_32_bit_init_code_reports_its_absolute_words() {
        const DATA: u64 = 0x0041_0000;
        const INIT: u64 = 0x0041_0010;
        let entries: [fn(u64) -> PeEntry; 3] = [
            |moved| PeEntry::Exe {
                original: 0x0040_1230 + moved,
            },
            |moved| PeEntry::Dll {
                original: Some(0x0040_1230 + moved),
            },
            |_| PeEntry::Dll { original: None },
        ];
        for entry in entries {
            let build = |moved: u64| {
                let entry = entry(moved);
                generate_pe_init_code_impl(
                    INIT + moved,
                    DATA + moved,
                    entry,
                    None,
                    None,
                    PeArch::X86,
                )
                .expect("init code")
            };
            let low = build(0);
            let high = build(u64::from(MOVED_BY));
            assert_eq!(low.absolute_words, high.absolute_words);
            assert_eq!(
                low.absolute_words,
                words_that_follow_the_base(&low.code, &high.code),
                "entry {:?}",
                entry(0)
            );

            // Two addresses: the data area, and the name the environment is searched for,
            // which is stored behind the code.
            let [data, needle] = low.absolute_words[..] else {
                panic!("expected two absolute words: {:?}", low.absolute_words);
            };
            assert_eq!(u64::from(word_at(&low.code, data)), DATA);
            let needle = (u64::from(word_at(&low.code, needle)) - INIT) as usize;
            let name: Vec<u8> = b"__AFL_SHM_ID=".iter().flat_map(|&c| [c, 0]).collect();
            assert_eq!(low.code[needle..needle + name.len()], name[..]);
        }
    }

    /// 64-bit code reaches its data, its strings and the original code relative to the
    /// instruction pointer: the same bytes work wherever the image is.
    #[test]
    fn the_64_bit_code_holds_no_absolute_address() {
        const DATA: u64 = 0x1_4001_0000;
        const INIT: u64 = 0x1_4001_0010;
        let moved_by = u64::from(MOVED_BY);
        for dll in [false, true] {
            let build = |moved: u64| {
                let original = 0x1_4000_1230 + moved;
                let entry = if dll {
                    PeEntry::Dll {
                        original: Some(original),
                    }
                } else {
                    PeEntry::Exe { original }
                };
                generate_pe_init_code_impl(
                    INIT + moved,
                    DATA + moved,
                    entry,
                    None,
                    None,
                    PeArch::X64,
                )
                .expect("init code")
            };
            let (low, high) = (build(0), build(moved_by));
            assert!(low.absolute_words.is_empty());
            assert_eq!(low.code, high.code, "dll: {dll}");
        }

        // The coverage trampoline, with a displaced lea that is RIP-relative and a call.
        let displaced: [u8; 12] = [
            0x48, 0x8D, 0x05, 0x00, 0x01, 0x00, 0x00, 0xE8, 0x40, 0x00, 0x00, 0x00,
        ];
        let build = |moved: u64| {
            let block = BasicBlock {
                va: 0x1_4000_1000 + moved,
                file_offset: 0x400,
                displaced_len: displaced.len(),
                displaced_bytes: displaced.to_vec(),
                block_id: 0xBEEF,
            };
            crate::trampoline::generate_trampoline(INIT + 0x1000 + moved, DATA + moved, &block)
                .expect("trampoline")
        };
        assert_eq!(build(0).code, build(moved_by).code);
    }
}
