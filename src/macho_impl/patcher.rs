use anyhow::{Context, Result, bail};

use crate::disasm::BasicBlock;
use crate::hook_trampoline::TargetAbi;
use crate::hooks::ResolvedHook;
use crate::macho::{InitEntryEncoding, MachOContext, ModInitFuncInfo};
use crate::macho_trampoline;
use crate::patcher::{InstrumentationOptions, PatchResult};
use crate::traits::{BinaryContext, Patcher, TrampolineGenerator};
use crate::trampoline::{DATA_SIZE, PERSISTENT_DATA_SIZE};

/// Return type for `generate_init_and_trampolines`.
type InitAndTrampolines<'a> = (
    crate::trampoline::InitCode,
    Vec<(&'a BasicBlock, crate::trampoline::Trampoline)>,
    usize,
    u64,
);

/// Return type for `setup_hook_infrastructure`.
type HookInfra = (
    u64,
    u64,
    u64,
    u64,
    Vec<(usize, crate::trampoline::Trampoline)>,
    Vec<(u64, Vec<u8>)>,
    Vec<crate::trampoline::Trampoline>,
);

/// Return type for `generate_persistent_wrapper_helper`.
type PersistentResult = (
    u64,
    Option<(u64, crate::trampoline::PersistentWrapper, usize)>,
    u64,
);

/// Mach-O-specific patcher implementing the Patcher trait.
///
/// Handles LC_SEGMENT_64 insertion, entry point redirection (LC_MAIN or
/// LC_UNIXTHREAD), code signature removal, and segment data appending.
pub struct MachOPatcher {
    tramp_gen: Box<dyn TrampolineGenerator>,
}

impl std::fmt::Debug for MachOPatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MachOPatcher")
            .field("tramp_gen", &self.tramp_gen)
            .finish()
    }
}

impl MachOPatcher {
    pub fn new(tramp_gen: Box<dyn TrampolineGenerator>) -> Self {
        Self { tramp_gen }
    }
}

/// Mach-O LC_SEGMENT_64 command constants.
const LC_SEGMENT_64: u32 = 0x19;
const LC_SEGMENT_64_SIZE: u32 = 72; // sizeof(segment_command_64)
/// `sizeof(routines_command_64)`.
const LC_ROUTINES_64_SIZE: u32 = 72;
/// `sizeof(linkedit_data_command)`: what `LC_CODE_SIGNATURE` takes in the header.
const LC_CODE_SIGNATURE_SIZE: u32 = 16;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;

/// True if the new code is split into a writable data segment and an executable code segment
/// (arm64, where a page cannot be both), rather than one segment.
fn uses_split_segments(ctx: &MachOContext, hooks: &[ResolvedHook], no_coverage: bool) -> bool {
    let has_library_hooks =
        crate::hooks::count_library_hooks(hooks) > 0 || crate::hooks::count_return_hooks(hooks) > 0;
    ctx.cputype == CPU_TYPE_ARM64 && (!no_coverage || has_library_hooks)
}

/// True if a dylib has to get an `LC_ROUTINES_64` command to run the init code, because it has
/// no init section whose first entry can be redirected.
fn needs_lc_routines_64(ctx: &MachOContext, no_coverage: bool) -> bool {
    ctx.is_dylib
        && ctx.mod_init_func_section.is_none()
        && ctx.init_offsets_section.is_none()
        && !no_coverage
}

/// Total size in bytes of the load commands the patch adds to the header.
fn added_lc_size(ctx: &MachOContext, hooks: &[ResolvedHook], no_coverage: bool) -> u32 {
    let segments = if uses_split_segments(ctx, hooks, no_coverage) {
        2
    } else {
        1
    };
    LC_SEGMENT_64_SIZE * segments
        + if needs_lc_routines_64(ctx, no_coverage) {
            LC_ROUTINES_64_SIZE
        } else {
            0
        }
}

/// `SG_READ_ONLY`: the loader makes the segment read-only once it has put the addresses in
/// (`__DATA_CONST`).
const SG_READ_ONLY: u32 = 0x10;
const VM_PROT_WRITE: u32 = 0x2;

/// A segment of the file that takes the page of data of the arm64 layout as more of its
/// own end: where its load command lies, and how much memory it has now.
#[derive(Debug, Clone, Copy)]
struct DataHost {
    lc_offset: usize,
    vmsize: u64,
}

/// The segment that ends where `__LINKEDIT` begins, when the program may write to it as long
/// as it runs. The page of data lies exactly behind it, so the segment can have that page
/// as zero-filled memory of its own, and the page needs no load command.
fn data_host(data: &[u8], ctx: &MachOContext, ncmds: u32) -> Option<DataHost> {
    list_load_commands(data, ctx.header_size, ncmds, ctx.lc_end_offset as usize)
        .into_iter()
        .filter(|lc| lc.cmd == LC_SEGMENT_64 && lc.size >= LC_SEGMENT_64_SIZE as usize)
        .find_map(|lc| {
            let field = data.get(lc.offset..lc.offset + LC_SEGMENT_64_SIZE as usize)?;
            let u64_at = |at: usize| u64::from_le_bytes(field[at..at + 8].try_into().expect("8"));
            let u32_at = |at: usize| u32::from_le_bytes(field[at..at + 4].try_into().expect("4"));
            let (vmaddr, vmsize) = (u64_at(24), u64_at(32));
            let (initprot, flags) = (u32_at(60), u32_at(68));
            let stays_writable = initprot & VM_PROT_WRITE != 0 && flags & SG_READ_ONLY == 0;
            (stays_writable && vmaddr.checked_add(vmsize) == Some(ctx.linkedit_vmaddr)).then_some(
                DataHost {
                    lc_offset: lc.offset,
                    vmsize,
                },
            )
        })
}

/// Why [`data_host`] has no segment for the page of data, for the message of a refusal:
/// what is wrong with the segment that ends where `__LINKEDIT` begins, or that there is
/// none.
fn no_data_host(data: &[u8], ctx: &MachOContext, ncmds: u32) -> String {
    let in_front = list_load_commands(data, ctx.header_size, ncmds, ctx.lc_end_offset as usize)
        .into_iter()
        .filter(|lc| lc.cmd == LC_SEGMENT_64 && lc.size >= LC_SEGMENT_64_SIZE as usize)
        .find_map(|lc| {
            let field = data.get(lc.offset..lc.offset + LC_SEGMENT_64_SIZE as usize)?;
            let u64_at = |at: usize| u64::from_le_bytes(field[at..at + 8].try_into().expect("8"));
            let u32_at = |at: usize| u32::from_le_bytes(field[at..at + 4].try_into().expect("4"));
            let (vmaddr, vmsize) = (u64_at(24), u64_at(32));
            (vmaddr.checked_add(vmsize) == Some(ctx.linkedit_vmaddr)).then(|| {
                // The name is 16 bytes of the file: only what can be printed is said.
                let name: String = field[8..24]
                    .iter()
                    .take_while(|&&b| b != 0)
                    .map(|&b| if b.is_ascii_graphic() { b as char } else { '?' })
                    .collect();
                (name, u32_at(60) & VM_PROT_WRITE != 0)
            })
        });
    match in_front {
        None => "no segment of the file ends where __LINKEDIT begins".to_string(),
        Some((name, false)) => {
            format!(
                "the segment in front of __LINKEDIT ({name}) is not one the program may write to"
            )
        }
        Some((name, true)) => format!(
            "the segment in front of __LINKEDIT ({name}) is read-only once the loader has put \
             the addresses in"
        ),
    }
}

/// Align a value up to the given alignment.
fn align_up(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

/// Page size for the architecture (derived from Mach-O cputype).
fn page_size_for_arch(ctx: &MachOContext) -> u64 {
    // ARM64 macOS uses 16KB pages; x86_64 uses 4KB
    if ctx.cputype == 0x0100_000C {
        0x4000 // 16KB (ARM64 macOS)
    } else {
        0x1000 // 4KB (x86_64)
    }
}

impl Patcher for MachOPatcher {
    fn patch(
        &self,
        ctx: &dyn BinaryContext,
        blocks: &[BasicBlock],
        data: Vec<u8>,
        opts: &InstrumentationOptions,
        hooks: &[ResolvedHook],
    ) -> Result<PatchResult> {
        let macho_ctx = ctx
            .as_any()
            .downcast_ref::<crate::macho_impl::context::MachOBinaryContext>()
            .ok_or_else(|| anyhow::anyhow!("MachOPatcher requires MachOBinaryContext"))?;

        patch_macho(
            macho_ctx.inner(),
            blocks,
            data,
            opts,
            &*self.tramp_gen,
            hooks,
        )
    }
}

/// Layout parameters computed for the new Mach-O segments.
struct MachoLayout {
    is_arm64: bool,
    use_got_shmat: bool,
    arm64_split: bool,
    /// The segment that has the page of data as its end, where the header has room for
    /// one new load command and not for two ([`data_host`]).
    data_host: Option<DataHost>,
    segment_va: u64,
    data_va: u64,
    init_va: u64,
    hook_abi: TargetAbi,
    shmat_ordinal: u32,
    page_sz: u64,
    data_area_size: u64,
}

/// Computed segment sizes for the data and code segments.
struct SegmentSizes {
    segment_size: u64,
    segment_vmsize: u64,
    code_segment_size: u64,
    code_segment_vmsize: u64,
    needs_lc_routines_64: bool,
}

/// File layout offsets after restructuring.
struct FileLayout {
    file_offset_of_segment: u64,
    file_offset_of_code_seg: u64,
    new_linkedit_fileoff: u64,
    new_fixups_fileoff: u32,
    new_fixups_size: u32,
    new_linkedit_vmaddr: u64,
    new_linkedit_vmsize: u64,
    new_linkedit_filesize: u64,
}

const LC_CODE_SIGNATURE: u32 = 0x1D;
const LC_SOURCE_VERSION: u32 = 0x2A;
const LC_BUILD_VERSION: u32 = 0x32;
/// The part of `LC_BUILD_VERSION` that the loader reads: the platform, the oldest system
/// and the SDK, and the count of the entries behind them.
const BUILD_VERSION_HEAD: usize = 24;
/// One entry behind that part: a tool that built the file, and its version.
const BUILD_TOOL_SIZE: usize = 8;
const LC_MAIN: u32 = 0x80000028;
const LC_UNIXTHREAD: u32 = 0x05;

/// The only load commands ever removed to make room in the header, besides the code
/// signature: purely informational ones that dyld does not need to load the file. Ordered
/// from least to most useful, so the most expendable go first.
///
/// This is an allowlist on purpose. Commands the loader needs must never be on it:
/// `LC_LOAD_DYLINKER` (without it the kernel does not know which dyld to start),
/// `LC_BUILD_VERSION` (the platform and minimum OS; arm64 binaries without it are rejected),
/// `LC_MAIN`/`LC_UNIXTHREAD`, the dylib list, the symbol and fixup tables. Nor `LC_UUID`:
/// it only names the file, but the dyld of macOS 15 and later does not start a program
/// that was built for it and has none ("missing LC_UUID load command"). If stripping these
/// is still not enough, the entries of `LC_BUILD_VERSION` that name the tools go
/// ([`tool_entries`]: the command stays, with the part that the loader reads), and if
/// that is not enough either the rewrite fails and says how much header space is missing.
const STRIPPABLE_LCS: &[u32] = &[
    LC_SOURCE_VERSION,  // 16 bytes — source version info
    LC_DATA_IN_CODE,    // 16 bytes — marks non-code regions, rarely populated
    LC_FUNCTION_STARTS, // 16 bytes — function boundary hints for stack traces
];

/// A load command in the header: where it starts, how long it is, and which one it is.
#[derive(Debug, Clone, Copy)]
struct LoadCommand {
    offset: usize,
    size: usize,
    cmd: u32,
}

/// The first `ncmds` load commands, starting at `header_size` and not running past
/// `area_end`. Stops at the first command that is too small or does not fit.
fn list_load_commands(
    data: &[u8],
    header_size: usize,
    ncmds: u32,
    area_end: usize,
) -> Vec<LoadCommand> {
    let area_end = area_end.min(data.len());
    let mut out = Vec::new();
    let mut pos = header_size;
    for _ in 0..ncmds {
        let Some(head) = pos.checked_add(8).and_then(|end| data.get(pos..end)) else {
            break;
        };
        let cmd = u32::from_le_bytes(head[0..4].try_into().expect("slice is 4 bytes"));
        let size = u32::from_le_bytes(head[4..8].try_into().expect("slice is 4 bytes")) as usize;
        match pos.checked_add(size) {
            Some(end) if size >= 8 && end <= area_end => {
                out.push(LoadCommand {
                    offset: pos,
                    size,
                    cmd,
                });
                pos = end;
            }
            _ => break,
        }
    }
    out
}

/// Recompute the offsets of the load commands that `ctx` remembers, from the header as it
/// is now. Needed after the commands have been moved.
fn rescan_cached_offsets(data: &[u8], ctx: &mut MachOContext) {
    ctx.linkedit_segment_offset = None;
    ctx.lc_main_entryoff_offset = None;
    ctx.lc_unixthread_pc_offset = None;
    ctx.chained_fixups_lc_offset = None;
    ctx.code_signature_lc_offset = None;
    ctx.code_signature_lc_size = 0;

    let area_end = ctx.lc_end_offset as usize;
    for lc in list_load_commands(data, ctx.header_size, ctx.ncmds, area_end) {
        let at = lc.offset as u64;
        match lc.cmd {
            LC_SEGMENT_64 => {
                if data
                    .get(lc.offset + 8..lc.offset + 24)
                    .is_some_and(|name| name.starts_with(b"__LINKEDIT\0"))
                {
                    ctx.linkedit_segment_offset = Some(at);
                }
            }
            LC_MAIN if lc.size >= 24 => ctx.lc_main_entryoff_offset = Some(at + 8),
            LC_UNIXTHREAD => {
                if ctx.cputype == 0x0100_0007 && lc.size >= 152 {
                    ctx.lc_unixthread_pc_offset = Some(at + 144);
                } else if ctx.cputype == CPU_TYPE_ARM64 && lc.size >= 280 {
                    ctx.lc_unixthread_pc_offset = Some(at + 272);
                }
            }
            LC_DYLD_CHAINED_FIXUPS if lc.size >= 16 => ctx.chained_fixups_lc_offset = Some(at),
            LC_CODE_SIGNATURE => {
                ctx.code_signature_lc_offset = Some(at);
                ctx.code_signature_lc_size = lc.size as u32;
            }
            _ => {}
        }
    }
}

/// The bytes of the entries that name the tools in `lc`, if it is an `LC_BUILD_VERSION`
/// that is made as one is: its first part, and as many entries as that part counts. The
/// linker lists itself there, and nothing that loads the file reads the list.
fn tool_entries(data: &[u8], lc: &LoadCommand) -> usize {
    if lc.cmd != LC_BUILD_VERSION || lc.size <= BUILD_VERSION_HEAD {
        return 0;
    }
    let count = data
        .get(lc.offset + BUILD_VERSION_HEAD - 4..lc.offset + BUILD_VERSION_HEAD)
        .map(|count| u32::from_le_bytes(count.try_into().expect("slice is 4 bytes")) as usize);
    let entries = lc.size - BUILD_VERSION_HEAD;
    match count.and_then(|count| count.checked_mul(BUILD_TOOL_SIZE)) {
        Some(listed) if listed == entries => entries,
        _ => 0,
    }
}

/// Keep of each load command what `keep` says (parallel to `lcs`): all of it, nothing, or
/// of an `LC_BUILD_VERSION` its first part without the entries for the tools. Close the
/// gaps so the rest stay contiguous, zero the freed tail, and bring the Mach-O header and
/// `ctx` up to date (`ncmds`, `sizeofcmds`, free space, and the cached command offsets).
fn compact_load_commands(
    data: &mut [u8],
    ctx: &mut MachOContext,
    lcs: &[LoadCommand],
    keep: &[usize],
) {
    let area_end = ctx.lc_end_offset as usize;
    let mut write_pos = ctx.header_size;
    let mut removed_count = 0u32;
    let mut removed_bytes = 0u32;
    for (lc, &kept) in lcs.iter().zip(keep) {
        removed_bytes += (lc.size - kept) as u32;
        if kept == 0 {
            removed_count += 1;
            continue;
        }
        if write_pos != lc.offset {
            data.copy_within(lc.offset..lc.offset + kept, write_pos);
        }
        if kept != lc.size {
            // The first part of a build version: it is as long as that, and lists nothing.
            data[write_pos + 4..write_pos + 8].copy_from_slice(&(kept as u32).to_le_bytes());
            data[write_pos + BUILD_VERSION_HEAD - 4..write_pos + BUILD_VERSION_HEAD].fill(0);
        }
        write_pos += kept;
    }
    data[write_pos..area_end].fill(0);

    ctx.ncmds -= removed_count;
    ctx.sizeofcmds -= removed_bytes;
    ctx.lc_end_offset = write_pos as u64;
    ctx.available_lc_space = ctx.first_section_offset.saturating_sub(ctx.lc_end_offset);
    data[ctx.ncmds_offset as usize..ctx.ncmds_offset as usize + 4]
        .copy_from_slice(&ctx.ncmds.to_le_bytes());
    data[ctx.sizeofcmds_offset as usize..ctx.sizeofcmds_offset as usize + 4]
        .copy_from_slice(&ctx.sizeofcmds.to_le_bytes());
    rescan_cached_offsets(data, ctx);
}

/// Check that every site the patch overwrites can reach the new segment
/// `segment_va..segment_end` with a 32-bit displacement. The segment goes behind the last
/// segment of the image, so a large __DATA can put it out of reach of __text; the jumps
/// would then be silently truncated.
fn check_patch_reach(
    ctx: &MachOContext,
    hooks: &[ResolvedHook],
    persistent_addr: Option<u64>,
    segment_va: u64,
    segment_end: u64,
) -> Result<()> {
    let (mut lo, mut hi) = (ctx.text.va, ctx.text.va.saturating_add(ctx.text.size));
    let mut include = |va: u64, len: u64| {
        lo = lo.min(va);
        hi = hi.max(va.saturating_add(len));
    };
    if ctx.entry_point != 0 {
        include(ctx.entry_point, 1);
    }
    for hook in hooks {
        include(hook.target_va, hook.displaced_len as u64);
    }
    if let Some(p) = persistent_addr {
        include(p, 16);
    }
    crate::addr::check_reach(lo, hi, segment_va, segment_end)
        .context("cannot place the rewritten code in reach of the original")
}

/// The room that the header has when everything that [`reclaim_lc_space`] can take out is
/// out: the command of the signature, the informational ones, and the entries of the
/// build version that name the tools.
fn reclaimable_lc_space(data: &[u8], ctx: &MachOContext) -> u64 {
    let spared: usize =
        list_load_commands(data, ctx.header_size, ctx.ncmds, ctx.lc_end_offset as usize)
            .iter()
            .map(|lc| {
                if lc.cmd == LC_CODE_SIGNATURE || STRIPPABLE_LCS.contains(&lc.cmd) {
                    lc.size
                } else {
                    tool_entries(data, lc)
                }
            })
            .sum();
    ctx.available_lc_space + spared as u64
}

/// Reclaim load command space.
///
/// Always removes `LC_CODE_SIGNATURE`, wherever it sits (the signature is invalid after
/// patching and the file is re-signed). If that is not enough for `min_space`, removes
/// informational commands from the `STRIPPABLE_LCS` allowlist, in that order, until there is,
/// and last the entries of `LC_BUILD_VERSION` that name the tools. The remaining commands
/// are compacted, and the header and the offsets cached in `ctx` updated.
///
/// Returns (ncmds, sizeofcmds, available_lc_space) after stripping.
fn reclaim_lc_space(data: &mut [u8], ctx: &mut MachOContext, min_space: u64) -> (u32, u32, u64) {
    let lcs = list_load_commands(data, ctx.header_size, ctx.ncmds, ctx.lc_end_offset as usize);
    let mut remove = vec![false; lcs.len()];
    let mut available = ctx.available_lc_space;

    for (i, lc) in lcs.iter().enumerate() {
        if lc.cmd == LC_CODE_SIGNATURE {
            remove[i] = true;
            available += lc.size as u64;
            tracing::info!(
                "stripped LC_CODE_SIGNATURE ({} bytes) — re-sign with: codesign -f -s - <output>",
                lc.size,
            );
        }
    }

    for &target_cmd in STRIPPABLE_LCS {
        if available >= min_space {
            break;
        }
        for (i, lc) in lcs.iter().enumerate() {
            if lc.cmd == target_cmd && !remove[i] {
                remove[i] = true;
                available += lc.size as u64;
                tracing::info!(
                    "stripped LC 0x{:x} ({} bytes) to reclaim header space",
                    target_cmd,
                    lc.size,
                );
            }
        }
    }

    let mut keep: Vec<usize> = lcs
        .iter()
        .zip(&remove)
        .map(|(lc, &gone)| if gone { 0 } else { lc.size })
        .collect();
    for (lc, kept) in lcs.iter().zip(&mut keep) {
        let entries = tool_entries(data, lc);
        if available >= min_space || entries == 0 || *kept == 0 {
            continue;
        }
        *kept = BUILD_VERSION_HEAD;
        available += entries as u64;
        tracing::info!(
            "dropped the entries of LC_BUILD_VERSION that name the tools ({} bytes) to reclaim \
             header space",
            entries,
        );
    }

    if keep.iter().zip(&lcs).any(|(&kept, lc)| kept != lc.size) {
        compact_load_commands(data, ctx, &lcs, &keep);
    }
    (ctx.ncmds, ctx.sizeofcmds, ctx.available_lc_space)
}

/// Compute the layout for new segments: architecture, VAs, GOT strategy, page size.
fn compute_layout(
    ctx: &MachOContext,
    data: &[u8],
    hooks: &[ResolvedHook],
    no_coverage: bool,
    page_sz: u64,
    data_host: Option<DataHost>,
) -> Result<MachoLayout> {
    let use_got_shmat =
        ctx.chained_fixups_lc_offset.is_some() && ctx.cputype != CPU_TYPE_ARM64 && !ctx.is_dylib;
    let shmat_ordinal: u32 = if use_got_shmat {
        // The new import goes after the existing ones: imports_count, at +16 in the header.
        let fo = ctx.chained_fixups_dataoff as usize;
        let count = fo
            .checked_add(20)
            .and_then(|end| data.get(fo + 16..end))
            .context("chained fixups header lies outside the file")?;
        u32::from_le_bytes(count.try_into().expect("slice is 4 bytes"))
    } else {
        0
    };
    let data_area_size: u64 = if use_got_shmat { 24 } else { DATA_SIZE };

    let is_arm64 = ctx.cputype == CPU_TYPE_ARM64;
    let hook_abi = if is_arm64 {
        TargetAbi::Aarch64
    } else {
        TargetAbi::SysV64
    };

    let segment_va = if ctx.linkedit_vmaddr > 0 {
        ctx.linkedit_vmaddr
    } else {
        align_up(ctx.highest_va_end, page_sz) + page_sz
    };

    let arm64_split = uses_split_segments(ctx, hooks, no_coverage);
    let data_va = segment_va;
    let init_va = if arm64_split {
        segment_va + page_sz
    } else {
        segment_va + data_area_size
    };

    Ok(MachoLayout {
        is_arm64,
        use_got_shmat,
        arm64_split,
        data_host,
        segment_va,
        data_va,
        init_va,
        hook_abi,
        shmat_ordinal,
        page_sz,
        data_area_size,
    })
}

/// The `__mod_init_func` section of a dylib whose first entry `redirect_dylib_entry` points
/// at the init code: the section, when it has an entry.
fn redirected_init_section(ctx: &MachOContext) -> Option<&ModInitFuncInfo> {
    ctx.mod_init_func_section
        .as_ref()
        .filter(|section| section.section_size >= 8)
}

/// The error for a first entry of `__mod_init_func` that cannot be pointed at the init code.
fn unredirectable_init_entry(section: &ModInitFuncInfo, why: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "cannot hook the init code into __mod_init_func: its first entry (at 0x{:x}) cannot be \
         redirected: {why}",
        section.section_va
    )
}

/// The initialiser that the init code of a dylib hands over to when it is done: the address
/// of the one whose entry in the init section is redirected to the init code.
///
/// In a file with chained fixups that entry is a fixup, which the parser has decoded. If it
/// is not a rebase the parser can read (it binds an imported function, no fixup chain
/// reaches it, the pointer format is unknown), there is no address to hand over to and no
/// correct way to point the entry at the init code: the rewrite is refused.
fn original_initialiser(ctx: &MachOContext) -> Result<Option<u64>> {
    if let Some(section) = redirected_init_section(ctx)
        && let InitEntryEncoding::Unsupported(why) = &section.first_entry
    {
        return Err(unredirectable_init_entry(section, why));
    }
    Ok(ctx.mod_init_func_pointers.first().copied())
}

/// Generate init code and coverage trampolines.
/// Returns (init_code, trampolines, blocks_skipped, current_va).
fn generate_init_and_trampolines<'a>(
    ctx: &MachOContext,
    blocks: &'a [BasicBlock],
    layout: &MachoLayout,
    enable_forkserver: bool,
    tramp_gen: &dyn TrampolineGenerator,
    no_coverage: bool,
) -> Result<InitAndTrampolines<'a>> {
    if no_coverage {
        let init_code = crate::trampoline::InitCode {
            va: layout.init_va,
            code: Vec::new(),
            entry_va: layout.init_va,
        };
        return Ok((init_code, Vec::new(), 0, layout.init_va));
    }

    let init_code = if ctx.is_dylib {
        let chain_to = original_initialiser(ctx)?;
        if layout.is_arm64 {
            macho_trampoline::generate_macho_dylib_init_aarch64(
                layout.init_va,
                layout.data_va,
                chain_to,
                layout.use_got_shmat,
            )
            .context("failed to generate macOS ARM64 dylib init code")?
        } else {
            macho_trampoline::generate_macho_dylib_init_x86_64(
                layout.init_va,
                layout.data_va,
                chain_to,
                layout.use_got_shmat,
            )
            .context("failed to generate macOS dylib init code")?
        }
    } else if ctx.lc_main_entryoff_offset.is_some() {
        if layout.is_arm64 {
            macho_trampoline::generate_macho_exec_init_aarch64(
                layout.init_va,
                layout.data_va,
                ctx.entry_point,
                enable_forkserver,
                layout.use_got_shmat,
            )
            .context("failed to generate macOS ARM64 exec init code")?
        } else {
            macho_trampoline::generate_macho_exec_init_x86_64(
                layout.init_va,
                layout.data_va,
                ctx.entry_point,
                enable_forkserver,
                layout.use_got_shmat,
            )
            .context("failed to generate macOS exec init code")?
        }
    } else if ctx.lc_unixthread_pc_offset.is_some() {
        if layout.is_arm64 {
            macho_trampoline::generate_macho_unixthread_init_aarch64(
                layout.init_va,
                layout.data_va,
                ctx.entry_point,
                enable_forkserver,
                layout.use_got_shmat,
            )
            .context("failed to generate macOS ARM64 LC_UNIXTHREAD init code")?
        } else {
            macho_trampoline::generate_macho_unixthread_init_x86_64(
                layout.init_va,
                layout.data_va,
                ctx.entry_point,
                enable_forkserver,
                layout.use_got_shmat,
            )
            .context("failed to generate macOS LC_UNIXTHREAD init code")?
        }
    } else {
        bail!("no LC_MAIN or LC_UNIXTHREAD found — cannot determine entry point");
    };

    let mut trampolines_start_va = layout.init_va + init_code.code.len() as u64;
    trampolines_start_va = align_up(trampolines_start_va, 16);

    let mut trampolines = Vec::with_capacity(blocks.len());
    let mut current_va = trampolines_start_va;
    let mut blocks_skipped = 0;

    for block in blocks {
        match tramp_gen.generate_trampoline(current_va, layout.data_va, block) {
            Ok(tramp) => {
                current_va += tramp.code.len() as u64;
                current_va = align_up(current_va, 8);
                trampolines.push((block, tramp));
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

    Ok((init_code, trampolines, blocks_skipped, current_va))
}

/// Set up hook infrastructure: hook data slots, toggle bytes, return slots,
/// shellcode blobs, and hook trampolines.
/// Returns (hook_data_va, toggle_data_va, current_va, hook_trampolines,
///          shellcode_blobs, return_trampolines).
fn setup_hook_infrastructure(
    hooks: &[ResolvedHook],
    layout: &MachoLayout,
    mut current_va: u64,
) -> Result<HookInfra> {
    let num_hook_slots = crate::hooks::count_library_hooks(hooks);
    let hook_data_size = (num_hook_slots * 8) as u64;
    let toggle_area_size = if hooks.is_empty() {
        0u64
    } else {
        ((hooks.len() as u64) + 7) & !7
    };
    let return_slot_count = crate::hooks::count_return_hooks(hooks);
    let return_slot_area_size = (return_slot_count as u64) * 8;

    let (hook_data_va, toggle_data_va, return_slot_va);
    if layout.arm64_split {
        let mut data_cursor = layout.data_va + layout.data_area_size;
        data_cursor = align_up(data_cursor, 8);
        hook_data_va = data_cursor;
        data_cursor += hook_data_size;
        toggle_data_va = data_cursor;
        data_cursor += toggle_area_size;
        return_slot_va = data_cursor;
        data_cursor += return_slot_area_size;
        if data_cursor > layout.data_va + layout.page_sz {
            bail!(
                "hook metadata ({} bytes) exceeds data page size ({}); use fewer hooks",
                data_cursor - layout.data_va,
                layout.page_sz,
            );
        }
    } else {
        hook_data_va = current_va;
        current_va += hook_data_size;
        toggle_data_va = current_va;
        current_va += toggle_area_size;
        return_slot_va = current_va;
        current_va += return_slot_area_size;
    }
    current_va = align_up(current_va, 16);

    let mut hook_trampolines: Vec<(usize, crate::trampoline::Trampoline)> = Vec::new();
    let mut shellcode_blobs: Vec<(u64, Vec<u8>)> = Vec::new();

    // Place shellcode blobs first so we know their VAs for trampoline generation.
    let mut shellcode_va_map: Vec<Option<u64>> = Vec::with_capacity(hooks.len());
    for hook in hooks {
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
    for (i, hook) in hooks.iter().enumerate() {
        va_groups.entry(hook.target_va).or_default().push(i);
    }

    let mut return_trampolines: Vec<crate::trampoline::Trampoline> = Vec::new();

    for indices in va_groups.values() {
        if indices.len() == 1 {
            let i = indices[0];
            let hook = &hooks[i];
            let sc_va = shellcode_va_map[i];
            let toggle_va = Some(toggle_data_va + hook.toggle_index as u64);

            if hook.mode == crate::hooks::HookMode::Return {
                let entry_va = current_va;
                let estimated_entry_size = 256u64;
                let ret_tramp_va = align_up(entry_va + estimated_entry_size, 8);
                let slot_index = hook
                    .return_slot_index
                    .context("return hook has no return slot")?;
                let slot_va = return_slot_va + slot_index as u64 * 8;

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
                    layout.hook_abi,
                ) {
                    Ok((entry_tramp, ret_tramp)) => {
                        if entry_tramp.code.len() as u64 > estimated_entry_size {
                            bail!(
                                "return hook at 0x{:x}: entry trampoline ({} bytes) exceeded its estimate ({})",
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
                match crate::hook_trampoline::generate_hook_trampoline(
                    current_va,
                    hook,
                    hook_data_va,
                    sc_va,
                    layout.hook_abi,
                    toggle_va,
                ) {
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
            let chain_hooks: Vec<&ResolvedHook> = indices.iter().map(|&i| &hooks[i]).collect();
            let chain_sc_vas: Vec<Option<u64>> =
                indices.iter().map(|&i| shellcode_va_map[i]).collect();
            let chain_toggle_vas: Vec<Option<u64>> = indices
                .iter()
                .map(|&i| Some(toggle_data_va + hooks[i].toggle_index as u64))
                .collect();
            match crate::hook_trampoline::generate_chained_hook_trampoline(
                current_va,
                &chain_hooks,
                hook_data_va,
                &chain_sc_vas,
                layout.hook_abi,
                &chain_toggle_vas,
            ) {
                Ok(tramp) => {
                    current_va += tramp.code.len() as u64;
                    current_va = align_up(current_va, 8);
                    hook_trampolines.push((indices[0], tramp));
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "chained hook at 0x{:x}: trampoline generation failed",
                            hooks[indices[0]].target_va
                        )
                    });
                }
            }
        }
    }

    Ok((
        hook_data_va,
        toggle_data_va,
        current_va,
        return_slot_va,
        hook_trampolines,
        shellcode_blobs,
        return_trampolines,
    ))
}

/// Generate persistent mode wrapper and data area.
/// Returns (persistent_data_va, persistent_wrapper, current_va).
fn generate_persistent_wrapper(
    ctx: &MachOContext,
    data: &[u8],
    layout: &MachoLayout,
    mut current_va: u64,
    opts: &InstrumentationOptions,
    tramp_gen: &dyn TrampolineGenerator,
) -> Result<PersistentResult> {
    let persistent_addr = opts.persistent_addr;
    let persistent_count = opts.persistent_count;
    let enable_forkserver = opts.enable_forkserver;
    let defer = opts.defer;
    let persistent_data_va;
    let persistent_wrapper = if let Some(p_addr) = persistent_addr {
        if ctx.is_dylib {
            bail!("persistent mode is not supported for dylibs");
        }
        current_va = align_up(current_va, 16);
        persistent_data_va = current_va;
        current_va += PERSISTENT_DATA_SIZE;
        current_va = align_up(current_va, 16);

        let branch_sz = tramp_gen.branch_instruction_size();
        let (displaced_bytes, displaced_len) = if layout.is_arm64 {
            let foff = crate::macho::va_to_file_offset_macho(p_addr, ctx).ok_or_else(|| {
                anyhow::anyhow!("persistent addr 0x{:x} has no file mapping", p_addr,)
            })?;
            let n = branch_sz.div_ceil(4) * 4;
            if foff + n > data.len() {
                bail!("persistent addr 0x{:x} too close to end of file", p_addr);
            }
            (data[foff..foff + n].to_vec(), n)
        } else {
            crate::macho_disasm::extract_displaced_bytes_macho(data, ctx, p_addr, branch_sz)
                .with_context(|| {
                    format!(
                        "failed to extract displaced bytes at persistent addr 0x{:x}",
                        p_addr,
                    )
                })?
        };

        let include_forkserver = enable_forkserver && defer;
        let wrapper_va = current_va;
        let pw_params = crate::trampoline::PersistentWrapperParams {
            wrapper_va,
            persistent_data_va,
            data_va: layout.data_va,
            persistent_addr: p_addr,
            displaced_bytes: &displaced_bytes,
            displaced_len,
            persistent_count,
            include_forkserver,
        };
        let wrapper = if layout.is_arm64 {
            macho_trampoline::generate_macho_persistent_wrapper_aarch64(&pw_params)
                .context("failed to generate macOS ARM64 persistent wrapper")?
        } else {
            macho_trampoline::generate_macho_persistent_wrapper_x86_64(&pw_params)
                .context("failed to generate macOS x86_64 persistent wrapper")?
        };

        current_va += wrapper.code.len() as u64;
        current_va = align_up(current_va, 16);

        tracing::info!(
            "persistent mode: wrapper at VA 0x{:x} ({} bytes), data at VA 0x{:x}, target 0x{:x}",
            wrapper_va,
            wrapper.code.len(),
            persistent_data_va,
            p_addr,
        );

        Some((wrapper_va, wrapper, displaced_len))
    } else {
        persistent_data_va = 0;
        None
    };

    Ok((persistent_data_va, persistent_wrapper, current_va))
}

/// Generate heap sanitiser wrappers (x86_64 only).
/// Returns (heap_san_code, current_va).
fn generate_heap_san(
    ctx: &MachOContext,
    data: &[u8],
    layout: &MachoLayout,
    mut current_va: u64,
    enable_heap_san: bool,
) -> (
    Option<(crate::elf::AllocatorSymbols, crate::trampoline::HeapSanCode)>,
    u64,
) {
    let heap_san_code = if enable_heap_san && !layout.is_arm64 {
        let alloc_syms = crate::macho::find_allocator_symbols_macho(ctx, data);
        if alloc_syms.get("malloc").is_some() && alloc_syms.get("free").is_some() {
            current_va = align_up(current_va, 16);
            let hsw = crate::trampoline::generate_heap_san_wrappers(current_va);
            current_va += hsw.total_size;
            tracing::info!(
                "heap san (Mach-O): {} allocator functions found, wrappers at 0x{:x}",
                alloc_syms.count(),
                *hsw.wrappers
                    .values()
                    .min()
                    .expect("heap san wrappers are non-empty"),
            );
            Some((alloc_syms, hsw))
        } else {
            tracing::warn!(
                "heap san (Mach-O): malloc/free not found (found {} allocator symbols), skipping",
                alloc_syms.count(),
            );
            None
        }
    } else if enable_heap_san && layout.is_arm64 {
        tracing::warn!(
            "heap san: ARM64 macOS not yet supported (Linux x86_64 syscalls only), skipping"
        );
        None
    } else {
        None
    };

    (heap_san_code, current_va)
}

/// Compute segment sizes and determine if LC_ROUTINES_64 is needed.
fn compute_segment_sizes(
    ctx: &MachOContext,
    layout: &MachoLayout,
    segment_end_va: u64,
    no_coverage: bool,
) -> SegmentSizes {
    let needs_lc_routines_64 = needs_lc_routines_64(ctx, no_coverage);
    let final_end_va = segment_end_va;

    let (segment_size, segment_vmsize, code_segment_size, code_segment_vmsize);
    if layout.arm64_split {
        segment_size = layout.page_sz;
        segment_vmsize = layout.page_sz;
        code_segment_size = final_end_va - layout.init_va;
        code_segment_vmsize = align_up(code_segment_size, layout.page_sz);
    } else {
        segment_size = final_end_va - layout.segment_va;
        segment_vmsize = align_up(segment_size, layout.page_sz);
        code_segment_size = 0;
        code_segment_vmsize = 0;
    }

    SegmentSizes {
        segment_size,
        segment_vmsize,
        code_segment_size,
        code_segment_vmsize,
        needs_lc_routines_64,
    }
}

/// Assemble all binary artifacts into segment data buffers.
#[allow(clippy::too_many_arguments)]
fn assemble_segment_data(
    layout: &MachoLayout,
    sizes: &SegmentSizes,
    init_code: &crate::trampoline::InitCode,
    trampolines: &[(&BasicBlock, crate::trampoline::Trampoline)],
    hooks: &[ResolvedHook],
    toggle_data_va: u64,
    hook_trampolines: &[(usize, crate::trampoline::Trampoline)],
    shellcode_blobs: &[(u64, Vec<u8>)],
    return_trampolines: &[crate::trampoline::Trampoline],
    persistent_data_va: u64,
    persistent_wrapper: &Option<(u64, crate::trampoline::PersistentWrapper, usize)>,
    heap_san_code: &Option<(crate::elf::AllocatorSymbols, crate::trampoline::HeapSanCode)>,
) -> (Vec<u8>, Vec<u8>) {
    if layout.arm64_split {
        let mut segment_data = vec![0u8; sizes.segment_size as usize];
        let mut code_segment_data = vec![0u8; sizes.code_segment_size as usize];

        code_segment_data[..init_code.code.len()].copy_from_slice(&init_code.code);

        for (_, tramp) in trampolines {
            let offset = (tramp.va - layout.init_va) as usize;
            code_segment_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
        }

        for hook in hooks {
            let byte_offset = (toggle_data_va - layout.data_va) as usize + hook.toggle_index;
            if byte_offset < segment_data.len() {
                segment_data[byte_offset] = if hook.initial_enabled { 1 } else { 0 };
            }
        }

        for (sc_va, sc_bytes) in shellcode_blobs {
            let offset = (*sc_va - layout.init_va) as usize;
            code_segment_data[offset..offset + sc_bytes.len()].copy_from_slice(sc_bytes);
        }

        for (_, tramp) in hook_trampolines {
            let offset = (tramp.va - layout.init_va) as usize;
            code_segment_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
        }

        for tramp in return_trampolines {
            let offset = (tramp.va - layout.init_va) as usize;
            code_segment_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
        }

        if let Some((wrapper_va, ref wrapper, _)) = *persistent_wrapper {
            let pd_offset = (persistent_data_va - layout.init_va) as usize;
            if pd_offset < code_segment_data.len() {
                code_segment_data[pd_offset] = 1;
            }
            let w_offset = (wrapper_va - layout.init_va) as usize;
            code_segment_data[w_offset..w_offset + wrapper.code.len()]
                .copy_from_slice(&wrapper.code);
        }

        if let Some((_, ref hsw)) = *heap_san_code {
            let base = *hsw
                .wrappers
                .values()
                .min()
                .expect("heap san wrappers are non-empty");
            let offset = (base - layout.init_va) as usize;
            code_segment_data[offset..offset + hsw.code.len()].copy_from_slice(&hsw.code);
        }

        (segment_data, code_segment_data)
    } else {
        let mut segment_data = vec![0u8; sizes.segment_size as usize];

        if layout.use_got_shmat {
            let bind_entry: u64 = (layout.shmat_ordinal as u64 & 0xFFFFFF) | (1u64 << 63);
            segment_data[16..24].copy_from_slice(&bind_entry.to_le_bytes());
        }

        let init_offset = (layout.init_va - layout.segment_va) as usize;
        segment_data[init_offset..init_offset + init_code.code.len()]
            .copy_from_slice(&init_code.code);

        for (_, tramp) in trampolines {
            let offset = (tramp.va - layout.segment_va) as usize;
            segment_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
        }

        for hook in hooks {
            let byte_offset = (toggle_data_va - layout.segment_va) as usize + hook.toggle_index;
            if byte_offset < segment_data.len() {
                segment_data[byte_offset] = if hook.initial_enabled { 1 } else { 0 };
            }
        }

        for (sc_va, sc_bytes) in shellcode_blobs {
            let offset = (*sc_va - layout.segment_va) as usize;
            segment_data[offset..offset + sc_bytes.len()].copy_from_slice(sc_bytes);
        }

        for (_, tramp) in hook_trampolines {
            let offset = (tramp.va - layout.segment_va) as usize;
            segment_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
        }

        for tramp in return_trampolines {
            let offset = (tramp.va - layout.segment_va) as usize;
            segment_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
        }

        if let Some((wrapper_va, ref wrapper, _)) = *persistent_wrapper {
            let pd_offset = (persistent_data_va - layout.segment_va) as usize;
            segment_data[pd_offset] = 1;
            let w_offset = (wrapper_va - layout.segment_va) as usize;
            segment_data[w_offset..w_offset + wrapper.code.len()].copy_from_slice(&wrapper.code);
        }

        if let Some((_, ref hsw)) = *heap_san_code {
            let base = *hsw
                .wrappers
                .values()
                .min()
                .expect("heap san wrappers are non-empty");
            let offset = (base - layout.segment_va) as usize;
            segment_data[offset..offset + hsw.code.len()].copy_from_slice(&hsw.code);
        }

        (segment_data, Vec::new())
    }
}

/// Patch basic blocks, hooks, persistent entry, and heap san sites in the binary data.
#[allow(clippy::too_many_arguments)]
fn patch_code_sites(
    data: &mut [u8],
    ctx: &MachOContext,
    layout: &MachoLayout,
    trampolines: &[(&BasicBlock, crate::trampoline::Trampoline)],
    hook_trampolines: &[(usize, crate::trampoline::Trampoline)],
    hooks: &[ResolvedHook],
    persistent_wrapper: &Option<(u64, crate::trampoline::PersistentWrapper, usize)>,
    persistent_addr: Option<u64>,
    heap_san_code: &Option<(crate::elf::AllocatorSymbols, crate::trampoline::HeapSanCode)>,
    tramp_gen: &dyn TrampolineGenerator,
) -> Result<(usize, usize, usize)> {
    // Patch basic blocks with branch to trampoline. A block whose trampoline cannot be
    // reached is left as it was (coverage is best effort) and not counted as patched.
    let mut blocks_patched = 0;
    for (block, tramp) in trampolines {
        let file_offset = block.file_offset as usize;
        match tramp_gen.encode_branch(block.va, tramp.va) {
            Ok(branch_bytes) => {
                blocks_patched += 1;
                data[file_offset..file_offset + branch_bytes.len()].copy_from_slice(&branch_bytes);
                tramp_gen
                    .pad_after_branch(&mut data[file_offset..file_offset + block.displaced_len]);
            }
            Err(e) => {
                tracing::warn!(
                    "block at 0x{:x}: branch encoding failed: {}, skipping",
                    block.va,
                    e
                );
            }
        }
    }

    // Patch hook target sites. A hook that cannot be applied is an error: the user asked
    // for it, so reporting success without it would be a lie. Hooks that share a target
    // are served by one trampoline and all count.
    let mut hooks_applied = 0;
    for (hook_idx, tramp) in hook_trampolines {
        let hook = &hooks[*hook_idx];
        let file_offset = hook.file_offset as usize;
        match tramp_gen.encode_branch(hook.target_va, tramp.va) {
            Ok(branch_bytes) => {
                data[file_offset..file_offset + branch_bytes.len()].copy_from_slice(&branch_bytes);
                tramp_gen
                    .pad_after_branch(&mut data[file_offset..file_offset + hook.displaced_len]);
                hooks_applied += hooks
                    .iter()
                    .filter(|h| h.target_va == hook.target_va)
                    .count();
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "hook at 0x{:x}: cannot branch to its trampoline",
                        hook.target_va
                    )
                });
            }
        }
    }

    // Patch persistent function entry with branch to wrapper.
    if let Some((wrapper_va, _, displaced_len)) = persistent_wrapper {
        let p_addr =
            persistent_addr.expect("persistent_addr is Some when persistent_wrapper is set");
        let file_offset = crate::macho::va_to_file_offset_macho(p_addr, ctx).ok_or_else(|| {
            anyhow::anyhow!("persistent addr 0x{:x}: VA to file offset failed", p_addr)
        })?;
        match tramp_gen.encode_branch(p_addr, *wrapper_va) {
            Ok(branch_bytes) => {
                data[file_offset..file_offset + branch_bytes.len()].copy_from_slice(&branch_bytes);
                let branch_size = tramp_gen.branch_instruction_size();
                let nop = if layout.is_arm64 {
                    &[0x1F, 0x20, 0x03, 0xD5][..]
                } else {
                    &[0x90][..]
                };
                let mut i = branch_size;
                while i < *displaced_len {
                    let n = nop.len().min(*displaced_len - i);
                    data[file_offset + i..file_offset + i + n].copy_from_slice(&nop[..n]);
                    i += n;
                }
                tracing::info!(
                    "patched persistent function at 0x{:x} → wrapper at 0x{:x}",
                    p_addr,
                    wrapper_va
                );
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("persistent entry at 0x{p_addr:x}: cannot branch to its wrapper")
                });
            }
        }
    }

    // Patch allocator function entries for heap san.
    let mut heap_san_intercepted = 0;
    if let Some((ref alloc_syms, ref hsw)) = *heap_san_code {
        for (name, alloc) in &alloc_syms.entries {
            let wrapper_va = match hsw.wrappers.get(name) {
                Some(&va) => va,
                None => continue,
            };
            let off = alloc.patch_offset as usize;
            if off + 5 <= data.len() {
                let rel32 = (wrapper_va as i64 - (alloc.patch_va as i64 + 5)) as i32;
                data[off] = 0xE9;
                data[off + 1..off + 5].copy_from_slice(&rel32.to_le_bytes());
                heap_san_intercepted += 1;
                tracing::info!(
                    "heap san (Mach-O): patched {} entry at 0x{:x} → 0x{:x}",
                    name,
                    alloc.patch_va,
                    wrapper_va,
                );
            }
        }
    }

    Ok((blocks_patched, hooks_applied, heap_san_intercepted))
}

/// How many `LC_SEGMENT_64` commands the layout adds: one for the code, and on arm64 one
/// for the page of data, unless a segment of the file has that page as its end.
fn new_segment_commands(layout: &MachoLayout) -> u32 {
    if layout.arm64_split && layout.data_host.is_none() {
        2
    } else {
        1
    }
}

/// Build chained fixups blob if needed (must happen before file layout restructuring).
///
/// The new segments have to be described by the blob whether or not coverage is on: dyld
/// requires one entry per segment, and hooks add a segment of their own.
fn build_fixups_blob(
    data: &[u8],
    ctx: &MachOContext,
    layout: &MachoLayout,
) -> Result<Option<Vec<u8>>> {
    if layout.use_got_shmat {
        let (blob, _ordinal) = build_chained_fixups_with_shmat(
            data,
            ctx,
            layout.segment_va,
            layout.page_sz,
            ctx.libsystem_ordinal,
        )
        .context("failed to rebuild chained fixups with _shmat")?;
        tracing::info!(
            "rebuilt chained fixups: {} → {} bytes (shmat ordinal={}, libsystem_ordinal={})",
            ctx.chained_fixups_datasize,
            blob.len(),
            layout.shmat_ordinal,
            ctx.libsystem_ordinal,
        );
        Ok(Some(blob))
    } else if ctx.chained_fixups_lc_offset.is_some() {
        let extra_segs = new_segment_commands(layout);
        let blob = rebuild_chained_fixups_add_n_empty_segments(data, ctx, extra_segs)
            .context("failed to rebuild chained fixups (empty segment entries)")?;
        tracing::info!(
            "rebuilt chained fixups ({} empty seg entries): {} → {} bytes",
            extra_segs,
            ctx.chained_fixups_datasize,
            blob.len(),
        );
        Ok(Some(blob))
    } else {
        Ok(None)
    }
}

/// Restructure the file layout: insert segment data before __LINKEDIT.
fn restructure_file_layout(
    data: &mut Vec<u8>,
    ctx: &MachOContext,
    layout: &MachoLayout,
    segment_data: &[u8],
    code_segment_data: &[u8],
    new_fixups_blob: &Option<Vec<u8>>,
) -> FileLayout {
    let file_offset_of_segment;
    let file_offset_of_code_seg;
    let new_linkedit_fileoff: u64;
    let new_fixups_fileoff: u32;
    let new_fixups_size: u32;

    if ctx.linkedit_segment_offset.is_some() {
        let linkedit_data = data[ctx.linkedit_fileoff as usize..].to_vec();
        data.truncate(ctx.linkedit_fileoff as usize);

        let pad1 = align_up(data.len() as u64, layout.page_sz) - data.len() as u64;
        data.extend(std::iter::repeat_n(0u8, pad1 as usize));
        file_offset_of_segment = data.len() as u64;
        // (A page of data that is the zero-filled end of a segment is memory only.)
        if layout.data_host.is_none() {
            data.extend_from_slice(segment_data);
        }

        if layout.arm64_split {
            let pad_code = align_up(data.len() as u64, layout.page_sz) - data.len() as u64;
            data.extend(std::iter::repeat_n(0u8, pad_code as usize));
            file_offset_of_code_seg = data.len() as u64;
            data.extend_from_slice(code_segment_data);
        } else {
            file_offset_of_code_seg = 0;
        }

        let pad2 = align_up(data.len() as u64, layout.page_sz) - data.len() as u64;
        data.extend(std::iter::repeat_n(0u8, pad2 as usize));
        new_linkedit_fileoff = data.len() as u64;
        data.extend_from_slice(&linkedit_data);

        if let Some(ref blob) = *new_fixups_blob {
            // dyld wants the blob of a linkedit-data command aligned to 8 bytes.
            data.resize(align_up(data.len() as u64, 8) as usize, 0);
            new_fixups_fileoff = data.len() as u32;
            new_fixups_size = blob.len() as u32;
            data.extend_from_slice(blob);
        } else {
            new_fixups_fileoff = 0;
            new_fixups_size = 0;
        }
    } else {
        new_linkedit_fileoff = 0;
        if let Some(ref blob) = *new_fixups_blob {
            new_fixups_fileoff = data.len() as u32;
            new_fixups_size = blob.len() as u32;
            data.extend_from_slice(blob);
        } else {
            new_fixups_fileoff = 0;
            new_fixups_size = 0;
        }
        let pad = align_up(data.len() as u64, layout.page_sz) - data.len() as u64;
        data.extend(std::iter::repeat_n(0u8, pad as usize));
        file_offset_of_segment = data.len() as u64;
        data.extend_from_slice(segment_data);
        if layout.arm64_split {
            let pad_code = align_up(data.len() as u64, layout.page_sz) - data.len() as u64;
            data.extend(std::iter::repeat_n(0u8, pad_code as usize));
            file_offset_of_code_seg = data.len() as u64;
            data.extend_from_slice(code_segment_data);
        } else {
            file_offset_of_code_seg = 0;
        }
    }

    FileLayout {
        file_offset_of_segment,
        file_offset_of_code_seg,
        new_linkedit_fileoff,
        new_fixups_fileoff,
        new_fixups_size,
        // These are set by the caller after computing segment sizes.
        new_linkedit_vmaddr: 0,
        new_linkedit_vmsize: 0,
        new_linkedit_filesize: 0,
    }
}

/// Insert LC_SEGMENT_64 load commands, LC_ROUTINES_64 if needed,
/// update headers, LINKEDIT offsets, and redirect the entry point.
#[allow(clippy::too_many_arguments)]
fn insert_load_commands_and_update_entry(
    data: &mut [u8],
    ctx: &MachOContext,
    layout: &MachoLayout,
    sizes: &SegmentSizes,
    file_layout: &FileLayout,
    init_code: &crate::trampoline::InitCode,
    mut ncmds: u32,
    mut sizeofcmds: u32,
    no_coverage: bool,
) -> Result<()> {
    let lc_seg_count = new_segment_commands(layout);
    let lc_total_size = LC_SEGMENT_64_SIZE * lc_seg_count
        + if sizes.needs_lc_routines_64 {
            LC_ROUTINES_64_SIZE
        } else {
            0
        };
    // The segment that has the page of data as its end grows by that page: memory that the
    // loader fills with zeros, behind what the segment has in the file. (Before the
    // commands move: its own may lie behind the place where the new ones go in.)
    if let Some(host) = layout.data_host {
        let grown = host
            .vmsize
            .checked_add(sizes.segment_vmsize)
            .context("the segment in front of __LINKEDIT is too large")?;
        data.get_mut(host.lc_offset + 32..host.lc_offset + 40)
            .context("the load command of the segment in front of __LINKEDIT moved")?
            .copy_from_slice(&grown.to_le_bytes());
    }
    let (lc_insert_offset, _lc_end_post_shift) = find_lc_insert_offset(data, ctx, lc_total_size)?;

    if layout.arm64_split {
        let code_at = if layout.data_host.is_some() {
            lc_insert_offset
        } else {
            write_lc_segment_64_named(
                data,
                lc_insert_offset,
                b"__TR_DAT\0\0\0\0\0\0\0\0",
                layout.segment_va,
                sizes.segment_vmsize,
                file_layout.file_offset_of_segment,
                sizes.segment_size,
                0x3,
            )?;
            lc_insert_offset + LC_SEGMENT_64_SIZE as usize
        };
        write_lc_segment_64_named(
            data,
            code_at,
            b"__TR_COV\0\0\0\0\0\0\0\0",
            layout.segment_va + layout.page_sz,
            sizes.code_segment_vmsize,
            file_layout.file_offset_of_code_seg,
            sizes.code_segment_vmsize,
            0x7,
        )?;
    } else {
        write_lc_segment_64(
            data,
            lc_insert_offset,
            layout.segment_va,
            sizes.segment_vmsize,
            file_layout.file_offset_of_segment,
            sizes.segment_vmsize,
            0x7,
        )?;
    }

    if sizes.needs_lc_routines_64 {
        const LC_ROUTINES_64_CMD: u32 = 0x1A;
        let r = lc_insert_offset + (LC_SEGMENT_64_SIZE * lc_seg_count) as usize;
        let routines = data
            .get_mut(r..r + LC_ROUTINES_64_SIZE as usize)
            .context("LC_ROUTINES_64 does not fit in the load command area")?;
        routines.fill(0);
        routines[0..4].copy_from_slice(&LC_ROUTINES_64_CMD.to_le_bytes());
        routines[4..8].copy_from_slice(&LC_ROUTINES_64_SIZE.to_le_bytes());
        routines[8..16].copy_from_slice(&init_code.entry_va.to_le_bytes());
        tracing::info!(
            "inserted LC_ROUTINES_64 init_address=0x{:x} (dylib has no existing init section)",
            init_code.entry_va,
        );
    }

    // Update ncmds and sizeofcmds in the header.
    let added_ncmds: u32 = lc_seg_count + if sizes.needs_lc_routines_64 { 1 } else { 0 };
    ncmds = ncmds
        .checked_add(added_ncmds)
        .context("too many load commands")?;
    sizeofcmds = sizeofcmds
        .checked_add(lc_total_size)
        .context("the load commands are too large")?;
    data[ctx.ncmds_offset as usize..ctx.ncmds_offset as usize + 4]
        .copy_from_slice(&ncmds.to_le_bytes());
    data[ctx.sizeofcmds_offset as usize..ctx.sizeofcmds_offset as usize + 4]
        .copy_from_slice(&sizeofcmds.to_le_bytes());

    // Update __LINKEDIT and all LCs that reference LINKEDIT file offsets.
    if ctx.linkedit_segment_offset.is_some() && file_layout.new_linkedit_fileoff > 0 {
        let linkedit_shift = file_layout
            .new_linkedit_fileoff
            .checked_sub(ctx.linkedit_fileoff)
            .context("__LINKEDIT would move to a lower file offset")?;
        update_linkedit_lc_offsets(data, ctx, ncmds, linkedit_shift, file_layout);

        tracing::info!(
            "relocated __LINKEDIT: VA 0x{:x} → 0x{:x}, fileoff 0x{:x} → 0x{:x} (shift +0x{:x})",
            ctx.linkedit_vmaddr,
            file_layout.new_linkedit_vmaddr,
            ctx.linkedit_fileoff,
            file_layout.new_linkedit_fileoff,
            linkedit_shift,
        );
    }

    // Redirect entry point (skip in no-coverage mode).
    let lc_shift = lc_total_size as u64;
    if no_coverage {
        // No entry point redirect — hooks only.
    } else if ctx.is_dylib {
        redirect_dylib_entry(data, ctx, init_code.entry_va)?;
    } else if let Some(lc_main_off) = ctx.lc_main_entryoff_offset {
        let adjusted_off = if lc_main_off >= lc_insert_offset as u64 {
            lc_main_off + lc_shift
        } else {
            lc_main_off
        };
        // LC_MAIN's offset is relative to __TEXT, so the init code must lie above it.
        let new_entryoff = init_code
            .entry_va
            .checked_sub(ctx.text_segment_vmaddr)
            .with_context(|| {
                format!(
                    "the init code at 0x{:x} lies below __TEXT (0x{:x}), so LC_MAIN cannot reach it",
                    init_code.entry_va, ctx.text_segment_vmaddr
                )
            })?;
        let off = adjusted_off as usize;
        if off + 8 <= data.len() {
            data[off..off + 8].copy_from_slice(&new_entryoff.to_le_bytes());
            tracing::info!(
                "patched LC_MAIN entryoff to 0x{:x} (init_va=0x{:x}, offset adjusted {}→{})",
                new_entryoff,
                init_code.entry_va,
                lc_main_off,
                adjusted_off,
            );
        }
    } else if let Some(pc_off) = ctx.lc_unixthread_pc_offset {
        let adjusted_off = if pc_off >= lc_insert_offset as u64 {
            pc_off + lc_shift
        } else {
            pc_off
        };
        let off = adjusted_off as usize;
        if off + 8 <= data.len() {
            data[off..off + 8].copy_from_slice(&init_code.entry_va.to_le_bytes());
            tracing::info!(
                "patched LC_UNIXTHREAD PC to 0x{:x} (offset adjusted {}→{})",
                init_code.entry_va,
                pc_off,
                adjusted_off,
            );
        }
    }

    Ok(())
}

/// Orchestrate Mach-O patching:
/// 1. Strip code signature (reclaim LC space)
/// 2. Compute new segment layout
/// 3. Generate init code + trampolines
/// 4. Set up hook infrastructure
/// 5. Generate persistent wrapper
/// 6. Generate heap san wrappers
/// 7. Assemble segment data
/// 8. Patch code sites
/// 9. Restructure file layout
/// 10. Insert load commands + update entry point
fn patch_macho(
    ctx: &MachOContext,
    blocks: &[BasicBlock],
    mut data: Vec<u8>,
    opts: &InstrumentationOptions,
    tramp_gen: &dyn TrampolineGenerator,
    hooks: &[ResolvedHook],
) -> Result<PatchResult> {
    let enable_forkserver = opts.enable_forkserver;
    let enable_heap_san = opts.enable_heap_san;
    let persistent_addr = opts.persistent_addr;
    let no_coverage = opts.no_coverage;
    if blocks.is_empty() && !no_coverage && hooks.is_empty() {
        bail!("no basic blocks to instrument");
    }

    // The new segment goes in front of __LINKEDIT, which moves to the end of the file. A file
    // without one is not a program the loader can map.
    if ctx.linkedit_segment_offset.is_none() {
        bail!("no __LINKEDIT segment: cannot place the coverage segment in front of it");
    }

    // Clone ctx so we can update cached LC offsets after stripping/compaction.
    let mut ctx = ctx.clone();
    let ctx = &mut ctx;

    let page_sz = page_size_for_arch(ctx);

    // Step 1: Reclaim LC space by stripping non-essential load commands, until the header has
    // room for everything this patch adds: one segment (two for the arm64 split layout) and,
    // for a dylib without an init section, LC_ROUTINES_64. And for the command of the code
    // signature: the one of the input goes with its signature, and whoever signs the output
    // (truant, where `codesign` is installed) puts one back. It has to fit in front of the
    // first section like every other command: `codesign` was seen to write it over the
    // first 16 bytes of `__text` when the header had no room left.
    let lc_needed =
        u64::from(added_lc_size(ctx, hooks, no_coverage)) + u64::from(LC_CODE_SIGNATURE_SIZE);

    // A program for arm64 that was linked without asking for room has less than the two
    // commands of data and code need (and the one of the signature), whatever is taken out
    // of its header. Its page of data can then be the end of the writable segment that it
    // lies behind, without a command of its own: the addresses are the same, so the code
    // is, and what is in the header differs. Then room for one command is all that is
    // made, so that no more informational commands go than have to.
    let reachable = reclaimable_lc_space(&data, ctx);
    let one_command = uses_split_segments(ctx, hooks, no_coverage) && reachable < lc_needed;
    let wanted = if one_command {
        lc_needed - u64::from(LC_SEGMENT_64_SIZE)
    } else {
        lc_needed
    };
    let (ncmds, sizeofcmds, available_lc_space) = reclaim_lc_space(&mut data, ctx, wanted);

    // Step 2: Verify the new load commands fit before the first section. They are written
    // over the free space after the existing commands; if it is too small they would
    // overwrite the start of __text.
    // (`why` is a sentence more: what keeps a file that has the room for one command from
    // getting by with one.)
    let no_room = |why: &str| {
        anyhow::anyhow!(
            "insufficient load command space: {} bytes available in the header, {} needed for \
             the new segment load commands and the one of the code signature.{}\n\
             Rebuild the binary with -headerpad_max_install_names (or -headerpad <bytes>)",
            reachable,
            lc_needed,
            why,
        )
    };
    if available_lc_space < wanted {
        return Err(no_room(""));
    }
    // (Where its command lies is known only now: the commands have moved together.)
    let host = if one_command {
        Some(data_host(&data, ctx, ncmds).ok_or_else(|| {
            no_room(&format!(
                " {wanted} bytes would do, with the page of data of the new code as the end \
                 of a segment of the file, but {}.",
                no_data_host(&data, ctx, ncmds)
            ))
        })?)
    } else {
        None
    };

    // Step 3: Compute layout parameters.
    let layout = compute_layout(ctx, &data, hooks, no_coverage, page_sz, host)?;
    // The new segment starts where __LINKEDIT starts; if that is already out of reach of the
    // code it patches there is no point in generating anything.
    if !no_coverage || !hooks.is_empty() {
        check_patch_reach(
            ctx,
            hooks,
            persistent_addr,
            layout.segment_va,
            layout.segment_va,
        )?;
    }

    // Step 4: Generate init code + coverage trampolines. With a deferred forkserver the
    // persistent wrapper starts it, at the persistent address; the init code must not start
    // one as well (the program would then run under two forkservers, one inside the other).
    let init_forkserver = if opts.defer { false } else { enable_forkserver };
    let (init_code, trampolines, blocks_skipped, mut current_va) = generate_init_and_trampolines(
        ctx,
        blocks,
        &layout,
        init_forkserver,
        tramp_gen,
        no_coverage,
    )?;

    // Step 5: Set up hook infrastructure.
    let (
        hook_data_va,
        toggle_data_va,
        new_current_va,
        _return_slot_va,
        hook_trampolines,
        shellcode_blobs,
        return_trampolines,
    ) = setup_hook_infrastructure(hooks, &layout, current_va)?;
    current_va = new_current_va;

    // Step 6: Generate persistent wrapper.
    let (persistent_data_va, persistent_wrapper, new_current_va) =
        generate_persistent_wrapper(ctx, &data, &layout, current_va, opts, tramp_gen)?;
    current_va = new_current_va;

    // Step 7: Generate heap san wrappers.
    let (heap_san_code, new_current_va) =
        generate_heap_san(ctx, &data, &layout, current_va, enable_heap_san);
    current_va = new_current_va;

    let segment_end_va = current_va;

    // Every patched site must reach the new segment with a 32-bit displacement (on arm64 a
    // branch reaches less, which the encoder checks site by site). The segment goes behind
    // the last segment of the image, so a large __DATA can put it out of reach of __text.
    // Check before assembling anything, so that the error is clear and not a truncated jump.
    if !no_coverage || !hooks.is_empty() {
        check_patch_reach(
            ctx,
            hooks,
            persistent_addr,
            layout.segment_va,
            segment_end_va,
        )?;
    }

    // Step 8: Compute segment sizes.
    let sizes = compute_segment_sizes(ctx, &layout, segment_end_va, no_coverage);

    // Step 9: Assemble segment data buffers.
    let (segment_data, code_segment_data) = assemble_segment_data(
        &layout,
        &sizes,
        &init_code,
        &trampolines,
        hooks,
        toggle_data_va,
        &hook_trampolines,
        &shellcode_blobs,
        &return_trampolines,
        persistent_data_va,
        &persistent_wrapper,
        &heap_san_code,
    );

    // The page of data that a segment of the file zero-fills has to begin as zeros. (The
    // switches of hooks that are on from the start are not: such a rewrite needs the
    // command that the header has no room for.)
    if layout.data_host.is_some() && segment_data.iter().any(|&byte| byte != 0) {
        return Err(no_room(&format!(
            " {wanted} bytes would do for a rewrite whose page of data begins as zeros, and \
             the one of this rewrite does not: a hook that is on from the start has its \
             switch there."
        )));
    }

    // Step 10: Patch code sites (basic blocks, hooks, persistent, heap san).
    let (blocks_patched, hooks_applied, heap_san_intercepted) = patch_code_sites(
        &mut data,
        ctx,
        &layout,
        &trampolines,
        &hook_trampolines,
        hooks,
        &persistent_wrapper,
        persistent_addr,
        &heap_san_code,
        tramp_gen,
    )?;

    // Step 11: Build chained fixups blob (needs original LINKEDIT data intact).
    let new_fixups_blob = build_fixups_blob(&data, ctx, &layout)?;

    // Step 12: Restructure file layout — insert segments before __LINKEDIT.
    let mut file_layout = restructure_file_layout(
        &mut data,
        ctx,
        &layout,
        &segment_data,
        &code_segment_data,
        &new_fixups_blob,
    );
    // The file offsets in the load commands are 32 bits wide.
    if u32::try_from(data.len()).is_err() {
        bail!(
            "the rewritten file ({} bytes) is larger than 4 GiB, which the 32-bit offsets of the load commands cannot address",
            data.len()
        );
    }

    // Compute LINKEDIT layout fields now that data is restructured.
    if ctx.linkedit_segment_offset.is_some() && file_layout.new_linkedit_fileoff > 0 {
        let total_tr_vmsize = sizes.segment_vmsize
            + if layout.arm64_split {
                sizes.code_segment_vmsize
            } else {
                0
            };
        file_layout.new_linkedit_vmaddr = layout.segment_va + total_tr_vmsize;
        file_layout.new_linkedit_filesize = data.len() as u64 - file_layout.new_linkedit_fileoff;
        file_layout.new_linkedit_vmsize =
            align_up(file_layout.new_linkedit_filesize, layout.page_sz);
    }

    // Step 13: Insert load commands, update LINKEDIT offsets, redirect entry point.
    insert_load_commands_and_update_entry(
        &mut data,
        ctx,
        &layout,
        &sizes,
        &file_layout,
        &init_code,
        ncmds,
        sizeofcmds,
        no_coverage,
    )?;

    // Only the blocks whose branch was written count. The others (a trampoline out of the
    // branch's reach) are skipped, as are those that never got a trampoline.
    let blocks_instrumented = blocks_patched;
    let blocks_skipped = blocks_skipped + (trampolines.len() - blocks_patched);

    tracing::info!(
        "Mach-O: patched {} blocks, new segment __TR_COV at VA 0x{:x} ({} bytes)",
        blocks_instrumented,
        layout.segment_va,
        sizes.segment_size,
    );
    if layout.data_host.is_some() {
        tracing::info!(
            "the header has room for one new load command and not for two: the page of data \
             is the zero-filled end of the segment in front of __LINKEDIT"
        );
    }

    Ok(PatchResult {
        data,
        blocks_instrumented,
        blocks_skipped,
        segment_va: layout.segment_va,
        segment_size: sizes.segment_size,
        heap_san_intercepted,
        hooks_applied,
        hook_data_va,
        toggle_data_va,
        hook_identity: None,
    })
}

/// Find the offset to insert a new load command.
///
/// Find the insertion offset for our LC_SEGMENT_64 and shift __LINKEDIT forward.
///
/// __LINKEDIT must be the last segment load command in the Mach-O header.
/// We insert __TR_COV immediately before __LINKEDIT by shifting __LINKEDIT
/// (and any LCs after it) forward by 72 bytes.
///
/// Returns (insert_at, lc_end_post_shift) where:
/// - insert_at: offset where the new LC should be written
/// - lc_end_post_shift: end of all valid LCs after the shift (suitable for
///   appending additional LCs)
fn find_lc_insert_offset(
    data: &mut [u8],
    ctx: &MachOContext,
    lc_size: u32,
) -> Result<(usize, usize)> {
    // The commands end where `ctx` says they do. (It is kept up to date when commands are
    // removed. Walking them here and stopping at a zero command would lose the commands
    // after an unknown one.)
    let lc_end = ctx.lc_end_offset as usize;
    if let Some(linkedit_off) = ctx.linkedit_segment_offset {
        let insert_at = linkedit_off as usize;
        let shifted_end = lc_end
            .checked_add(lc_size as usize)
            .filter(|&end| insert_at <= lc_end && end <= data.len())
            .context("the new load commands do not fit in the header")?;

        // Shift everything from linkedit_off..lc_end forward by lc_size
        data.copy_within(insert_at..lc_end, insert_at + lc_size as usize);

        // After the shift, lc_end is lc_size higher
        Ok((insert_at, shifted_end))
    } else {
        // No __LINKEDIT found — append at end of existing LCs
        Ok((lc_end, lc_end))
    }
}

/// Write an LC_SEGMENT_64 load command at the given offset (segment named "__TR_COV").
///
/// `initprot` controls the initial page protection:
/// - 0x7 (RWX) for executables using GOT-based shmat (dyld resolves symbol into segment)
/// - 0x5 (RX)  for dylibs using raw syscall (no write needed; avoids W^X enforcement)
fn write_lc_segment_64(
    data: &mut [u8],
    offset: usize,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    initprot: u32,
) -> Result<()> {
    write_lc_segment_64_named(
        data,
        offset,
        b"__TR_COV\0\0\0\0\0\0\0\0",
        vmaddr,
        vmsize,
        fileoff,
        filesize,
        initprot,
    )
}

/// Write an LC_SEGMENT_64 load command with an explicit segment name.
///
/// `segname` must be exactly 16 bytes (null-padded).
/// `maxprot` is always set to 0x7 (RWX) to give the kernel maximum flexibility;
/// `initprot` controls the actual initial mapping protection.
#[allow(clippy::too_many_arguments)]
fn write_lc_segment_64_named(
    data: &mut [u8],
    offset: usize,
    segname: &[u8; 16],
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    initprot: u32,
) -> Result<()> {
    use crate::binary_patch::PatchSet;
    let mut ps = PatchSet::new();
    ps.write_u32(offset, LC_SEGMENT_64, "LC_SEGMENT_64 cmd");
    ps.write_u32(offset + 4, LC_SEGMENT_64_SIZE, "LC_SEGMENT_64 cmdsize");
    ps.write(offset + 8, segname, "LC_SEGMENT_64 segname");
    ps.write_u64(offset + 24, vmaddr, "LC_SEGMENT_64 vmaddr");
    ps.write_u64(offset + 32, vmsize, "LC_SEGMENT_64 vmsize");
    ps.write_u64(offset + 40, fileoff, "LC_SEGMENT_64 fileoff");
    ps.write_u64(offset + 48, filesize, "LC_SEGMENT_64 filesize");
    ps.write_u32(offset + 56, 7, "LC_SEGMENT_64 maxprot");
    ps.write_u32(offset + 60, initprot, "LC_SEGMENT_64 initprot");
    ps.write_u32(offset + 64, 0, "LC_SEGMENT_64 nsects");
    ps.write_u32(offset + 68, 0, "LC_SEGMENT_64 flags");
    ps.apply(data)
        .context("the new segment command does not fit in the load command area")
}

/// LC_DYLD_CHAINED_FIXUPS cmd value.
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x80000034;

/// Additional LC constants for LINKEDIT-referencing load commands.
const LC_SYMTAB: u32 = 0x02;
const LC_DYSYMTAB: u32 = 0x0B;
const LC_DYLD_INFO: u32 = 0x22;
const LC_DYLD_INFO_ONLY: u32 = 0x80000022;
const LC_SEGMENT_SPLIT_INFO: u32 = 0x1E;
const LC_FUNCTION_STARTS: u32 = 0x26;
const LC_DATA_IN_CODE: u32 = 0x29;
const LC_DYLD_EXPORTS_TRIE: u32 = 0x80000033;
const LC_TWOLEVEL_HINTS: u32 = 0x16;

/// The load commands whose payload is a `linkedit_data_command { dataoff, datasize }`, other
/// than the chained fixups (rebuilt) and the code signature (removed). The data of each lives
/// in __LINKEDIT, so each `dataoff` moves with it.
const LINKEDIT_DATA_LCS: &[u32] = &[
    LC_SEGMENT_SPLIT_INFO,
    LC_FUNCTION_STARTS,
    LC_DATA_IN_CODE,
    0x2B, // LC_DYLIB_CODE_SIGN_DRS
    0x2E, // LC_LINKER_OPTIMIZATION_HINT
    LC_DYLD_EXPORTS_TRIE,
    0x36, // LC_ATOM_INFO
    0x37, // LC_FUNCTION_VARIANTS
    0x38, // LC_FUNCTION_VARIANT_FIXUPS
];

/// Shift a u32 field at `offset` in `data` by `shift` bytes.
/// Skips fields that are zero (unused in LC_DYSYMTAB, etc.).
fn shift_lc_u32_field(data: &mut [u8], offset: usize, shift: u64) {
    if offset + 4 > data.len() {
        return;
    }
    let val = u32::from_le_bytes(
        data[offset..offset + 4]
            .try_into()
            .expect("slice is 4 bytes"),
    );
    if val == 0 {
        return; // Skip unused fields
    }
    let new_val = val as u64 + shift;
    data[offset..offset + 4].copy_from_slice(&(new_val as u32).to_le_bytes());
}

/// Walk all load commands and shift file offset fields for LINKEDIT-referencing LCs.
///
/// When __TR_COV is inserted before __LINKEDIT in the file layout, all LINKEDIT
/// data moves to a higher file offset. This function adjusts every LC that
/// references data within LINKEDIT.
fn update_linkedit_lc_offsets(
    data: &mut [u8],
    ctx: &MachOContext,
    ncmds: u32,
    linkedit_shift: u64,
    fl: &FileLayout,
) {
    let new_linkedit_vmaddr = fl.new_linkedit_vmaddr;
    let new_linkedit_vmsize = fl.new_linkedit_vmsize;
    let new_linkedit_fileoff = fl.new_linkedit_fileoff;
    let new_linkedit_filesize = fl.new_linkedit_filesize;
    let new_fixups_fileoff = fl.new_fixups_fileoff;
    let new_fixups_size = fl.new_fixups_size;

    // A command too small to hold the fields below is not a command the loader accepts;
    // it is left alone rather than reading into the command after it. (An unknown command
    // is passed over like any other: no command value ends the walk.)
    for lc in list_load_commands(data, ctx.header_size, ncmds, data.len()) {
        let lc_off = lc.offset;

        match lc.cmd {
            LC_DYLD_INFO | LC_DYLD_INFO_ONLY if lc.size >= 48 => {
                // dyld_info_command: rebase_off(+8), bind_off(+16), weak_bind_off(+24),
                // lazy_bind_off(+32), export_off(+40) — skip zeros (unused sections)
                for field_off in [8, 16, 24, 32, 40] {
                    shift_lc_u32_field(data, lc_off + field_off, linkedit_shift);
                }
            }
            LC_SYMTAB if lc.size >= 24 => {
                // symtab_command: symoff(+8), stroff(+16)
                shift_lc_u32_field(data, lc_off + 8, linkedit_shift);
                shift_lc_u32_field(data, lc_off + 16, linkedit_shift);
            }
            LC_DYSYMTAB if lc.size >= 80 => {
                // dysymtab_command: tocoff(+32), modtaboff(+40), extrefsymoff(+48),
                // indirectsymoff(+56), extreloff(+64), locreloff(+72) — skip zeros
                for field_off in [32, 40, 48, 56, 64, 72] {
                    shift_lc_u32_field(data, lc_off + field_off, linkedit_shift);
                }
            }
            cmd if LINKEDIT_DATA_LCS.contains(&cmd) && lc.size >= 16 => {
                // linkedit_data_command: dataoff(+8)
                shift_lc_u32_field(data, lc_off + 8, linkedit_shift);
            }
            LC_TWOLEVEL_HINTS if lc.size >= 16 => {
                // twolevel_hints_command: offset(+8)
                shift_lc_u32_field(data, lc_off + 8, linkedit_shift);
            }
            LC_DYLD_CHAINED_FIXUPS if lc.size >= 16 => {
                if new_fixups_fileoff > 0 {
                    // Point to rebuilt blob at EOF (not just shifted).
                    data[lc_off + 8..lc_off + 12]
                        .copy_from_slice(&new_fixups_fileoff.to_le_bytes());
                    data[lc_off + 12..lc_off + 16].copy_from_slice(&new_fixups_size.to_le_bytes());
                } else {
                    // No rebuilt blob — just shift the existing offset.
                    shift_lc_u32_field(data, lc_off + 8, linkedit_shift);
                }
            }
            LC_SEGMENT_64 if lc.size >= 72 => {
                let segname = &data[lc_off + 8..lc_off + 24];
                if segname.starts_with(b"__LINKEDIT") {
                    // LC_SEGMENT_64: vmaddr(+24), vmsize(+32), fileoff(+40), filesize(+48)
                    data[lc_off + 24..lc_off + 32]
                        .copy_from_slice(&new_linkedit_vmaddr.to_le_bytes());
                    data[lc_off + 32..lc_off + 40]
                        .copy_from_slice(&new_linkedit_vmsize.to_le_bytes());
                    data[lc_off + 40..lc_off + 48]
                        .copy_from_slice(&new_linkedit_fileoff.to_le_bytes());
                    data[lc_off + 48..lc_off + 56]
                        .copy_from_slice(&new_linkedit_filesize.to_le_bytes());
                }
            }
            _ => {}
        }
    }
}

/// The chained fixups blob of a binary, read with every offset in it checked against its size
/// (all of them come from the file).
struct FixupsBlob<'a> {
    bytes: &'a [u8],
    version: u32,
    starts_offset: usize,
    imports_offset: usize,
    symbols_offset: usize,
    imports_count: u32,
    imports_format: u32,
    symbols_format: u32,
    /// The `seg_info_offset` of every segment, as stored (relative to `starts_offset`).
    seg_offsets: Vec<u32>,
}

impl<'a> FixupsBlob<'a> {
    /// Size of the fixed header: seven 32-bit fields.
    const HEADER_SIZE: usize = 28;

    fn read(data: &'a [u8], ctx: &MachOContext) -> Result<Self> {
        let off = ctx.chained_fixups_dataoff as usize;
        let size = ctx.chained_fixups_datasize as usize;
        let bytes = off
            .checked_add(size)
            .and_then(|end| data.get(off..end))
            .context("chained fixups data out of bounds")?;
        let u32_at = |at: usize| -> Result<u32> {
            at.checked_add(4)
                .and_then(|end| bytes.get(at..end))
                .map(|b| u32::from_le_bytes(b.try_into().expect("slice is 4 bytes")))
                .with_context(|| {
                    format!(
                        "chained fixups: offset {at} is outside the {}-byte blob",
                        bytes.len()
                    )
                })
        };
        if bytes.len() < Self::HEADER_SIZE {
            bail!(
                "chained fixups: blob of {} bytes is shorter than its header",
                bytes.len()
            );
        }
        let version = u32_at(0)?;
        let starts_offset = u32_at(4)? as usize;
        let imports_offset = u32_at(8)? as usize;
        let symbols_offset = u32_at(12)? as usize;
        let imports_count = u32_at(16)?;
        let imports_format = u32_at(20)?;
        let symbols_format = u32_at(24)?;

        // starts_in_image: seg_count, then one offset per segment.
        let seg_count = u32_at(starts_offset)? as usize;
        let table_end = seg_count
            .checked_mul(4)
            .and_then(|n| n.checked_add(starts_offset + 4))
            .filter(|&end| end <= bytes.len())
            .with_context(|| {
                format!("chained fixups: {seg_count} segment entries do not fit in the blob")
            })?;
        let seg_offsets = (starts_offset + 4..table_end)
            .step_by(4)
            .map(u32_at)
            .collect::<Result<Vec<_>>>()?;

        if imports_offset > bytes.len() || symbols_offset > bytes.len() {
            bail!("chained fixups: imports or symbols lie outside the blob");
        }
        Ok(FixupsBlob {
            bytes,
            version,
            starts_offset,
            imports_offset,
            symbols_offset,
            imports_count,
            imports_format,
            symbols_format,
            seg_offsets,
        })
    }

    /// The imports table, `import_size` bytes per import.
    fn imports(&self, import_size: usize) -> Result<&'a [u8]> {
        (self.imports_count as usize)
            .checked_mul(import_size)
            .and_then(|n| self.imports_offset.checked_add(n))
            .and_then(|end| self.bytes.get(self.imports_offset..end))
            .context("chained fixups: the imports table lies outside the blob")
    }

    /// Everything from the symbol strings to the end of the blob.
    fn symbols(&self) -> &'a [u8] {
        &self.bytes[self.symbols_offset..]
    }

    /// The per-segment records between the table of offsets and the imports.
    fn segment_records(&self) -> &'a [u8] {
        let table_end = self.starts_offset + 4 + self.seg_offsets.len() * 4;
        if table_end < self.imports_offset {
            &self.bytes[table_end..self.imports_offset]
        } else {
            &self.bytes[0..0]
        }
    }
}

/// Size in bytes of one import of a chained fixups blob: `DYLD_CHAINED_IMPORT` (1, 4 bytes),
/// `DYLD_CHAINED_IMPORT_ADDEND` (2, 8 bytes) or `DYLD_CHAINED_IMPORT_ADDEND64` (3, 16 bytes).
fn chained_import_size(format: u32) -> Result<usize> {
    match format {
        1 => Ok(4),
        2 => Ok(8),
        3 => Ok(16),
        other => bail!("unsupported chained fixups imports_format: {other}"),
    }
}

/// An import of the given format: the library with the 1-based `ordinal`, the symbol whose
/// name is `name_offset` bytes into the symbol strings, not weak, with no addend.
fn chained_import_record(format: u32, ordinal: u32, name_offset: u32) -> Result<Vec<u8>> {
    match format {
        // lib_ordinal:8, weak_import:1, name_offset:23 (and for 2 an i32 addend). The
        // ordinals from 254 on mean "self", "main executable" and the like.
        1 | 2 => {
            if ordinal > 0xFD || name_offset >= 1 << 23 {
                bail!(
                    "an import of format {format} cannot name dylib ordinal {ordinal} and a symbol at {name_offset}"
                );
            }
            let mut record = (ordinal | (name_offset << 9)).to_le_bytes().to_vec();
            if format == 2 {
                record.extend_from_slice(&0i32.to_le_bytes());
            }
            Ok(record)
        }
        // lib_ordinal:16, weak_import:1, reserved:15, name_offset:32, then an u64 addend.
        // The ordinals from 0xFFF0 on are the special ones.
        3 => {
            if ordinal >= 0xFFF0 {
                bail!("an import of format 3 cannot name dylib ordinal {ordinal}");
            }
            let mut record = (u64::from(ordinal) | (u64::from(name_offset) << 32))
                .to_le_bytes()
                .to_vec();
            record.extend_from_slice(&0u64.to_le_bytes());
            Ok(record)
        }
        other => bail!("unsupported chained fixups imports_format: {other}"),
    }
}

/// Rebuild the chained fixups blob adding `extra_count` empty entries for new segments.
///
/// dyld validates that seg_count in the chained fixups header matches the number of
/// LC_SEGMENT_64 commands.  When we add segments we must increment seg_count and
/// insert seg_info_offset = 0 (no fixups) entries at the correct position (before
/// __LINKEDIT).
///
/// `extra_count` is 1 for x86_64 (__TR_COV only) or 2 for ARM64 (__TR_DAT + __TR_COV).
fn rebuild_chained_fixups_add_n_empty_segments(
    data: &[u8],
    ctx: &MachOContext,
    extra_count: u32,
) -> Result<Vec<u8>> {
    let fixups = FixupsBlob::read(data, ctx)?;
    // The imports are copied as they are, whatever their format.
    let import_size = if fixups.imports_count > 0 {
        chained_import_size(fixups.imports_format)?
    } else {
        4
    };
    let orig_size = fixups.bytes.len();
    let starts_offset = fixups.starts_offset;
    let imports_count = fixups.imports_count;
    let orig_seg_count = fixups.seg_offsets.len() as u32;
    let new_seg_count = orig_seg_count
        .checked_add(extra_count)
        .context("chained fixups: too many segments")?;

    // New segments are inserted before __LINKEDIT.
    let insert_idx = ctx
        .segments
        .iter()
        .position(|s| s.name == "__LINKEDIT")
        .unwrap_or(orig_seg_count as usize);

    // Existing starts_in_segment data
    let orig_sis_data = fixups.segment_records();

    // Build new seg_info_offsets: insert `extra_count` zeros at insert_idx,
    // shift all non-zero offsets by `extra_count * 4` (header grew by that many bytes).
    let shift = extra_count
        .checked_mul(4)
        .context("chained fixups: too many segments")?;
    let mut new_seg_offsets = Vec::with_capacity(new_seg_count as usize);
    for (i, &off) in fixups.seg_offsets.iter().enumerate() {
        if i == insert_idx {
            new_seg_offsets.extend(std::iter::repeat_n(0u32, extra_count as usize));
        }
        // Non-zero offsets shift because the header grew.
        new_seg_offsets.push(if off == 0 {
            0
        } else {
            off.checked_add(shift)
                .context("chained fixups: segment offset overflows")?
        });
    }
    if insert_idx >= orig_seg_count as usize {
        new_seg_offsets.extend(std::iter::repeat_n(0u32, extra_count as usize));
    }

    // Assemble new starts section (header + sis data unchanged except header shift)
    let mut starts_data = Vec::new();
    starts_data.extend_from_slice(&new_seg_count.to_le_bytes());
    for &off in &new_seg_offsets {
        starts_data.extend_from_slice(&off.to_le_bytes());
    }
    starts_data.extend_from_slice(orig_sis_data);

    // Copy original imports and symbols verbatim
    let orig_imports_data = fixups.imports(import_size)?;
    let orig_symbols = fixups.symbols();

    // Recompute offsets (starts_offset unchanged; imports/symbols shift by extra_count*4)
    let new_starts_offset = starts_offset as u32;
    let padding_before_starts = starts_offset.saturating_sub(FixupsBlob::HEADER_SIZE);
    let new_imports_offset = u32::try_from(starts_offset + starts_data.len())
        .context("chained fixups: blob is too large")?;
    let new_symbols_offset = u32::try_from(new_imports_offset as usize + orig_imports_data.len())
        .context("chained fixups: blob is too large")?;

    // Assemble final blob
    let mut blob = Vec::with_capacity(orig_size + extra_count as usize * 4);
    // Header
    blob.extend_from_slice(&fixups.version.to_le_bytes());
    blob.extend_from_slice(&new_starts_offset.to_le_bytes());
    blob.extend_from_slice(&new_imports_offset.to_le_bytes());
    blob.extend_from_slice(&new_symbols_offset.to_le_bytes());
    blob.extend_from_slice(&imports_count.to_le_bytes());
    blob.extend_from_slice(&fixups.imports_format.to_le_bytes());
    blob.extend_from_slice(&fixups.symbols_format.to_le_bytes());
    // Padding
    blob.resize(blob.len() + padding_before_starts, 0);
    // Starts
    blob.extend_from_slice(&starts_data);
    // Imports + symbols
    blob.extend_from_slice(orig_imports_data);
    blob.extend_from_slice(orig_symbols);

    tracing::debug!(
        "chained fixups (empty segs): {} → {} bytes, seg_count {} → {}",
        orig_size,
        blob.len(),
        orig_seg_count,
        new_seg_count,
    );

    Ok(blob)
}

/// Build a new chained fixups blob that includes a `_shmat` import.
///
/// The new blob has:
/// - One extra segment entry in starts_in_image for __TR_COV
/// - A starts_in_segment for __TR_COV with one fixup at offset 16 (the GOT slot)
/// - A new DYLD_CHAINED_IMPORT entry for `_shmat` (lib_ordinal=1, libSystem)
/// - `_shmat\0` appended to the symbol strings
///
/// Returns `(new_blob, shmat_import_ordinal)`.
fn build_chained_fixups_with_shmat(
    data: &[u8],
    ctx: &MachOContext,
    segment_va: u64,
    page_sz: u64,
    libsystem_ordinal: u32,
) -> Result<(Vec<u8>, u32)> {
    let fixups = FixupsBlob::read(data, ctx)?;
    let orig_size = fixups.bytes.len();
    let starts_offset = fixups.starts_offset;
    let imports_count = fixups.imports_count;
    let imports_format = fixups.imports_format;
    let import_size = chained_import_size(imports_format)?;

    // Parse starts_in_image
    let orig_seg_count = fixups.seg_offsets.len() as u32;
    let new_seg_count = orig_seg_count
        .checked_add(1)
        .context("chained fixups: too many segments")?;

    // Original seg_info_offsets (relative to starts_in_image)
    let orig_seg_offsets = &fixups.seg_offsets;

    // Find pointer_format from first segment with fixups.
    // starts_in_segment layout: size(4) page_size(2) pointer_format(2) ...
    let mut pointer_format: u16 = 2; // DYLD_CHAINED_PTR_64
    for &off in orig_seg_offsets {
        if off != 0 {
            let sis_base = starts_offset + off as usize;
            if let Some(format) = fixups.bytes.get(sis_base + 6..sis_base + 8) {
                pointer_format = u16::from_le_bytes(format.try_into().expect("slice is 2 bytes"));
            }
            break;
        }
    }

    // Find __LINKEDIT segment index — __TR_COV inserts before it
    let tr_cov_idx = ctx
        .segments
        .iter()
        .position(|s| s.name == "__LINKEDIT")
        .unwrap_or(orig_seg_count as usize);

    // Copy existing starts_in_segment data (between offset array and imports)
    let orig_sis_data = fixups.segment_records();

    // Build __TR_COV starts_in_segment (24 bytes: 22-byte header + 2-byte page_start)
    let tr_cov_segment_offset = segment_va
        .checked_sub(ctx.text_segment_vmaddr)
        .with_context(|| {
            format!(
                "the coverage segment (0x{segment_va:x}) lies below __TEXT (0x{:x})",
                ctx.text_segment_vmaddr
            )
        })?;
    let mut tr_cov_sis = Vec::with_capacity(24);
    tr_cov_sis.extend_from_slice(&24u32.to_le_bytes()); // size
    tr_cov_sis.extend_from_slice(&(page_sz as u16).to_le_bytes()); // page_size
    tr_cov_sis.extend_from_slice(&pointer_format.to_le_bytes()); // pointer_format
    tr_cov_sis.extend_from_slice(&tr_cov_segment_offset.to_le_bytes()); // segment_offset
    tr_cov_sis.extend_from_slice(&0u32.to_le_bytes()); // max_valid_pointer
    tr_cov_sis.extend_from_slice(&1u16.to_le_bytes()); // page_count = 1
    tr_cov_sis.extend_from_slice(&16u16.to_le_bytes()); // page_start[0] = 16 (GOT slot)

    // Build new seg_info_offsets
    // Adding one entry (+4 bytes) shifts all existing sis data by 4
    let new_starts_hdr_size = 4 + new_seg_count as usize * 4; // relative to starts_in_image
    let tr_cov_sis_offset = u32::try_from(new_starts_hdr_size + orig_sis_data.len())
        .context("chained fixups: blob is too large")?;

    let mut new_seg_offsets = Vec::with_capacity(new_seg_count as usize);
    for (i, &off) in orig_seg_offsets.iter().enumerate() {
        if i == tr_cov_idx {
            new_seg_offsets.push(tr_cov_sis_offset);
        }
        new_seg_offsets.push(if off == 0 {
            0
        } else {
            off.checked_add(4)
                .context("chained fixups: segment offset overflows")?
        });
    }
    if tr_cov_idx >= orig_seg_count as usize {
        new_seg_offsets.push(tr_cov_sis_offset);
    }

    // Assemble starts section
    let mut starts_data = Vec::new();
    starts_data.extend_from_slice(&new_seg_count.to_le_bytes());
    for &off in &new_seg_offsets {
        starts_data.extend_from_slice(&off.to_le_bytes());
    }
    starts_data.extend_from_slice(orig_sis_data);
    starts_data.extend_from_slice(&tr_cov_sis);

    // Copy original imports (in whatever format they are)
    let orig_imports_data = fixups.imports(import_size)?;

    // Copy original symbols
    let orig_symbols = fixups.symbols();

    // Build the new _shmat import, in the format of the others. The library ordinal is the
    // 1-based index of libSystem among the dylib load commands; shmat is in
    // /usr/lib/libSystem.B.dylib (re-exported from libsystem_kernel.dylib).
    let shmat_name_offset = u32::try_from(orig_symbols.len())
        .context("chained fixups: the symbol strings are too long to name another import")?;
    let shmat_import = chained_import_record(imports_format, libsystem_ordinal, shmat_name_offset)?;

    // Compute final offsets (all relative to blob start)
    let new_starts_offset = starts_offset as u32; // keep same padding as original
    let padding_before_starts = starts_offset.saturating_sub(FixupsBlob::HEADER_SIZE);
    let new_imports_offset = u32::try_from(starts_offset + starts_data.len())
        .context("chained fixups: blob is too large")?;
    let new_imports_count = imports_count
        .checked_add(1)
        .context("chained fixups: too many imports")?;
    let new_symbols_offset =
        u32::try_from(new_imports_offset as usize + orig_imports_data.len() + shmat_import.len())
            .context("chained fixups: blob is too large")?;

    // Assemble final blob
    let mut blob = Vec::with_capacity(orig_size + 64);

    // Header (28 bytes)
    blob.extend_from_slice(&fixups.version.to_le_bytes());
    blob.extend_from_slice(&new_starts_offset.to_le_bytes());
    blob.extend_from_slice(&new_imports_offset.to_le_bytes());
    blob.extend_from_slice(&new_symbols_offset.to_le_bytes());
    blob.extend_from_slice(&new_imports_count.to_le_bytes());
    blob.extend_from_slice(&imports_format.to_le_bytes());
    blob.extend_from_slice(&fixups.symbols_format.to_le_bytes());

    // Padding to starts_offset
    blob.resize(blob.len() + padding_before_starts, 0);

    // Starts data
    blob.extend_from_slice(&starts_data);

    // Imports (original + new)
    blob.extend_from_slice(orig_imports_data);
    blob.extend_from_slice(&shmat_import);

    // Symbols (original + "_shmat\0")
    blob.extend_from_slice(orig_symbols);
    blob.extend_from_slice(b"_shmat\0");

    tracing::debug!(
        "chained fixups blob: {} → {} bytes, seg_count {} → {}, imports {} → {}",
        orig_size,
        blob.len(),
        orig_seg_count,
        new_seg_count,
        imports_count,
        new_imports_count,
    );

    Ok((blob, imports_count)) // shmat ordinal = old imports_count (0-based)
}

/// Redirect dylib entry to our init code.
///
/// Strategy: If __mod_init_func exists and has pointers, make its first entry point at the
/// init code. If __init_offsets exists, overwrite the first 4-byte offset.
/// Our init chains to the original via JMP/BR.
/// If neither exists, do nothing here — the caller will add LC_ROUTINES_64.
///
/// An entry of __mod_init_func is an address, unless the file has chained fixups: then it is
/// a rebase, which is rewritten as one (`retarget_chained_rebase`). Writing an address over
/// it would end the fixup chain of its page there, and in the pointer formats that store an
/// offset dyld would make something else of it.
fn redirect_dylib_entry(data: &mut [u8], ctx: &MachOContext, init_va: u64) -> Result<()> {
    // Prefer __mod_init_func (64-bit pointers)
    if let Some(mod_init) = redirected_init_section(ctx) {
        let off = mod_init.section_offset as usize;
        if off + 8 <= data.len() {
            let entry = match &mod_init.first_entry {
                InitEntryEncoding::Plain => init_va,
                InitEntryEncoding::ChainedRebase { pointer_format } => {
                    let raw = u64::from_le_bytes(
                        data[off..off + 8].try_into().expect("slice is 8 bytes"),
                    );
                    crate::macho::retarget_chained_rebase(
                        raw,
                        *pointer_format,
                        init_va,
                        ctx.text_segment_vmaddr,
                    )
                    .with_context(|| {
                        format!(
                            "cannot point the first entry of __mod_init_func (at 0x{:x}) at the \
                             init code (0x{init_va:x})",
                            mod_init.section_va
                        )
                    })?
                }
                InitEntryEncoding::Unsupported(why) => {
                    return Err(unredirectable_init_entry(mod_init, why));
                }
            };
            data[off..off + 8].copy_from_slice(&entry.to_le_bytes());
            tracing::info!(
                "patched __mod_init_func[0] to 0x{:x} (chains to original)",
                init_va,
            );
            return Ok(());
        }
    }

    // Fall back to __init_offsets (32-bit offsets from __TEXT base)
    if let Some(ref init_off) = ctx.init_offsets_section
        && init_off.section_size >= 4
    {
        let off = init_off.section_offset as usize;
        if off + 4 <= data.len() {
            let offset32 = init_va
                .checked_sub(init_off.text_segment_vmaddr)
                .and_then(|offset| u32::try_from(offset).ok())
                .with_context(|| {
                    format!(
                        "the init code at 0x{init_va:x} cannot be reached by a 32-bit offset from __TEXT (0x{:x})",
                        init_off.text_segment_vmaddr
                    )
                })?;
            data[off..off + 4].copy_from_slice(&offset32.to_le_bytes());
            tracing::info!(
                "patched __init_offsets[0] to offset 0x{:x} (VA 0x{:x}, chains to original)",
                offset32,
                init_va,
            );
            return Ok(());
        }
    }

    // Neither exists — LC_ROUTINES_64 will be added by the caller.
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disasm::BasicBlock;
    use crate::macho::MachOSegment;
    use crate::traits::TrampolineGenerator;
    use crate::trampoline::{InitCode, Trampoline};

    fn default_opts() -> InstrumentationOptions {
        InstrumentationOptions {
            enable_forkserver: false,
            enable_heap_san: false,
            persistent_addr: None,
            persistent_count: 0,
            defer: false,
            no_coverage: false,
            needed_library: None,
        }
    }

    fn no_coverage_opts() -> InstrumentationOptions {
        InstrumentationOptions {
            no_coverage: true,
            ..default_opts()
        }
    }

    fn make_file_layout(
        new_linkedit_vmaddr: u64,
        new_linkedit_vmsize: u64,
        new_linkedit_fileoff: u64,
        new_linkedit_filesize: u64,
        new_fixups_fileoff: u32,
        new_fixups_size: u32,
    ) -> FileLayout {
        FileLayout {
            file_offset_of_segment: 0,
            file_offset_of_code_seg: 0,
            new_linkedit_fileoff,
            new_fixups_fileoff,
            new_fixups_size,
            new_linkedit_vmaddr,
            new_linkedit_vmsize,
            new_linkedit_filesize,
        }
    }

    #[test]
    fn test_strippable_commands_exclude_what_the_loader_needs() {
        const LC_LOAD_DYLIB: u32 = 0x0C;
        const LC_LOAD_DYLINKER: u32 = 0x0E;
        const LC_BUILD_VERSION: u32 = 0x32;
        for required in [
            LC_LOAD_DYLINKER,
            LC_BUILD_VERSION,
            LC_MAIN,
            LC_UNIXTHREAD,
            LC_LOAD_DYLIB,
            LC_SEGMENT_64,
            LC_SYMTAB,
            LC_DYSYMTAB,
            LC_DYLD_INFO,
            LC_DYLD_INFO_ONLY,
            LC_DYLD_CHAINED_FIXUPS,
            LC_DYLD_EXPORTS_TRIE,
        ] {
            assert!(
                !STRIPPABLE_LCS.contains(&required),
                "0x{required:x} must never be stripped"
            );
        }
    }

    #[test]
    fn test_align_up() {
        assert_eq!(align_up(0x1000, 0x1000), 0x1000);
        assert_eq!(align_up(0x1001, 0x1000), 0x2000);
        assert_eq!(align_up(0, 0x4000), 0);
        assert_eq!(align_up(0x4001, 0x4000), 0x8000);
    }

    #[test]
    fn test_write_lc_segment_64() {
        let mut data = vec![0u8; 128];
        write_lc_segment_64(&mut data, 0, 0x200000, 0x4000, 0x8000, 0x1234, 0x7)
            .expect("the command fits");

        // cmd = LC_SEGMENT_64
        assert_eq!(
            u32::from_le_bytes(data[0..4].try_into().expect("slice is 4 bytes")),
            0x19
        );
        // cmdsize = 72
        assert_eq!(
            u32::from_le_bytes(data[4..8].try_into().expect("slice is 4 bytes")),
            72
        );
        // segname starts with "__TR_COV"
        assert_eq!(&data[8..16], b"__TR_COV");
        // vmaddr
        assert_eq!(
            u64::from_le_bytes(data[24..32].try_into().expect("slice is 8 bytes")),
            0x200000
        );
        // vmsize
        assert_eq!(
            u64::from_le_bytes(data[32..40].try_into().expect("slice is 8 bytes")),
            0x4000
        );
        // fileoff
        assert_eq!(
            u64::from_le_bytes(data[40..48].try_into().expect("slice is 8 bytes")),
            0x8000
        );
        // filesize
        assert_eq!(
            u64::from_le_bytes(data[48..56].try_into().expect("slice is 8 bytes")),
            0x1234
        );
        // maxprot = 7
        assert_eq!(
            u32::from_le_bytes(data[56..60].try_into().expect("slice is 4 bytes")),
            7
        );
    }

    // --- shift_lc_u32_field tests ---

    #[test]
    fn test_shift_lc_u32_field_nonzero() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(&1000u32.to_le_bytes());
        shift_lc_u32_field(&mut data, 0, 0x2000);
        assert_eq!(
            u32::from_le_bytes(data[0..4].try_into().expect("slice is 4 bytes")),
            1000 + 0x2000,
        );
    }

    #[test]
    fn test_shift_lc_u32_field_zero_skipped() {
        let mut data = vec![0u8; 8];
        // Zero field should remain zero (unused LC_DYSYMTAB fields).
        shift_lc_u32_field(&mut data, 0, 0x5000);
        assert_eq!(
            u32::from_le_bytes(data[0..4].try_into().expect("slice is 4 bytes")),
            0
        );
    }

    #[test]
    fn test_shift_lc_u32_field_out_of_bounds() {
        let mut data = vec![0u8; 2]; // too small for u32
        data[0] = 0xFF;
        shift_lc_u32_field(&mut data, 0, 0x1000);
        // Should not panic; data unchanged.
        assert_eq!(data[0], 0xFF);
    }

    #[test]
    fn test_shift_lc_u32_field_large_shift() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(&0x8000u32.to_le_bytes());
        // Shift by a large amount (simulating TR_COV + padding between LINKEDIT)
        shift_lc_u32_field(&mut data, 0, 0x10_0000);
        assert_eq!(
            u32::from_le_bytes(data[0..4].try_into().expect("slice is 4 bytes")),
            0x8000 + 0x10_0000,
        );
    }

    // --- update_linkedit_lc_offsets tests ---

    /// Helper: write a u32 at offset in data.
    fn put_u32(data: &mut [u8], off: usize, val: u32) {
        data[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    /// Helper: write a u64 at offset in data.
    fn put_u64(data: &mut [u8], off: usize, val: u64) {
        data[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    /// Helper: read a u32 from offset.
    fn get_u32(data: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(data[off..off + 4].try_into().expect("slice is 4 bytes"))
    }

    /// Helper: read a u64 from offset.
    fn get_u64(data: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(data[off..off + 8].try_into().expect("slice is 8 bytes"))
    }

    /// Build a synthetic Mach-O header with __TEXT, __LINKEDIT, LC_MAIN,
    /// LC_SYMTAB, and LC_FUNCTION_STARTS. Returns (data, ctx).
    ///
    /// Layout:
    ///   0x0000: mach_header_64 (32 bytes)
    ///   0x0020: LC_SEGMENT_64 __TEXT (72+80 = 152 bytes, with __text section)
    ///   0x00B8: LC_MAIN (24 bytes)
    ///   0x00D0: LC_SYMTAB (24 bytes)
    ///   0x00E8: LC_FUNCTION_STARTS (16 bytes)
    ///   0x00F8: LC_DYSYMTAB (80 bytes)
    ///   0x0148: LC_SEGMENT_64 __LINKEDIT (72 bytes)
    ///   ...padding to 0x1000...
    ///   0x1000: __text code (256 bytes: NOP sled + RET)
    ///   0x1100: padding to 0x2000
    ///   0x2000: LINKEDIT data (256 bytes of 0xAA pattern)
    fn build_macho_with_linkedit(cputype: u32) -> (Vec<u8>, MachOContext) {
        let page_sz: usize = if cputype == 0x0100_000C {
            0x4000
        } else {
            0x1000
        };
        let text_seg_vmaddr: u64 = 0x1_0000_0000;
        let text_seg_fileoff: u64 = 0;
        let text_seg_size: u64 = page_sz as u64;

        let text_section_va = text_seg_vmaddr + 0x800;
        let text_section_fileoff: u64 = 0x800;
        let text_section_size: u64 = 0x100;

        let linkedit_fileoff = page_sz as u64 * 2;
        let linkedit_data_len: u64 = 256;
        let linkedit_vmaddr = text_seg_vmaddr + linkedit_fileoff;
        let linkedit_vmsize: u64 = align_up(linkedit_data_len, page_sz as u64);

        let total_size = linkedit_fileoff as usize + linkedit_data_len as usize;
        let mut data = vec![0u8; total_size];

        let header_size = 32usize;
        let mut lc_off = header_size;

        // --- LC_SEGMENT_64 __TEXT (72 bytes + 80-byte section = 152) ---
        let text_lc_size = 152u32;
        put_u32(&mut data, lc_off, LC_SEGMENT_64);
        put_u32(&mut data, lc_off + 4, text_lc_size);
        data[lc_off + 8..lc_off + 14].copy_from_slice(b"__TEXT");
        put_u64(&mut data, lc_off + 24, text_seg_vmaddr);
        put_u64(&mut data, lc_off + 32, text_seg_size);
        put_u64(&mut data, lc_off + 40, text_seg_fileoff);
        put_u64(&mut data, lc_off + 48, text_seg_size);
        put_u32(&mut data, lc_off + 56, 7); // maxprot
        put_u32(&mut data, lc_off + 60, 5); // initprot
        put_u32(&mut data, lc_off + 64, 1); // nsects
        // Section __text
        let sect_off = lc_off + 72;
        data[sect_off..sect_off + 6].copy_from_slice(b"__text");
        data[sect_off + 16..sect_off + 22].copy_from_slice(b"__TEXT");
        put_u64(&mut data, sect_off + 32, text_section_va);
        put_u64(&mut data, sect_off + 40, text_section_size);
        put_u32(&mut data, sect_off + 48, text_section_fileoff as u32);
        lc_off += text_lc_size as usize;

        // --- LC_MAIN (24 bytes) ---
        let lc_main_off = lc_off;
        put_u32(&mut data, lc_off, 0x80000028); // LC_MAIN
        put_u32(&mut data, lc_off + 4, 24);
        put_u64(&mut data, lc_off + 8, 0x800); // entryoff
        lc_off += 24;

        // --- LC_SYMTAB (24 bytes) ---
        let symtab_symoff = linkedit_fileoff as u32; // symbols at start of LINKEDIT
        let symtab_stroff = linkedit_fileoff as u32 + 64; // strings 64 bytes in
        put_u32(&mut data, lc_off, LC_SYMTAB);
        put_u32(&mut data, lc_off + 4, 24);
        put_u32(&mut data, lc_off + 8, symtab_symoff); // symoff
        put_u32(&mut data, lc_off + 12, 2); // nsyms
        put_u32(&mut data, lc_off + 16, symtab_stroff); // stroff
        put_u32(&mut data, lc_off + 20, 32); // strsize
        lc_off += 24;

        // --- LC_FUNCTION_STARTS (16 bytes) ---
        let func_starts_off = linkedit_fileoff as u32 + 128;
        put_u32(&mut data, lc_off, LC_FUNCTION_STARTS);
        put_u32(&mut data, lc_off + 4, 16);
        put_u32(&mut data, lc_off + 8, func_starts_off); // dataoff
        put_u32(&mut data, lc_off + 12, 16); // datasize
        lc_off += 16;

        // --- LC_DYSYMTAB (80 bytes) ---
        let dysymtab_indirectsymoff = linkedit_fileoff as u32 + 192;
        put_u32(&mut data, lc_off, LC_DYSYMTAB);
        put_u32(&mut data, lc_off + 4, 80);
        // tocoff(+32)=0, modtaboff(+40)=0, extrefsymoff(+48)=0 (unused)
        put_u32(&mut data, lc_off + 56, dysymtab_indirectsymoff); // indirectsymoff
        put_u32(&mut data, lc_off + 60, 4); // nindirectsyms
        // extreloff(+64)=0, locreloff(+72)=0 (unused)
        lc_off += 80;

        // --- LC_SEGMENT_64 __LINKEDIT (72 bytes) ---
        let linkedit_seg_lc_off = lc_off;
        put_u32(&mut data, lc_off, LC_SEGMENT_64);
        put_u32(&mut data, lc_off + 4, 72);
        data[lc_off + 8..lc_off + 18].copy_from_slice(b"__LINKEDIT");
        put_u64(&mut data, lc_off + 24, linkedit_vmaddr);
        put_u64(&mut data, lc_off + 32, linkedit_vmsize);
        put_u64(&mut data, lc_off + 40, linkedit_fileoff);
        put_u64(&mut data, lc_off + 48, linkedit_data_len);
        put_u32(&mut data, lc_off + 56, 1); // maxprot = VM_PROT_READ
        put_u32(&mut data, lc_off + 60, 1); // initprot = VM_PROT_READ
        lc_off += 72;

        let ncmds = 6u32;
        let sizeofcmds = (lc_off - header_size) as u32;

        // --- Mach-O header ---
        put_u32(&mut data, 0, 0xFEEDFACF); // MH_MAGIC_64
        put_u32(&mut data, 4, cputype);
        put_u32(&mut data, 8, 3); // cpusubtype
        put_u32(&mut data, 12, 2); // MH_EXECUTE
        put_u32(&mut data, 16, ncmds);
        put_u32(&mut data, 20, sizeofcmds);

        // Fill __text with NOP+RET
        for i in 0..0xFF {
            data[text_section_fileoff as usize + i] = 0x90;
        }
        data[text_section_fileoff as usize + 0xFF] = 0xC3;

        // Fill LINKEDIT data with recognisable pattern
        for i in 0..linkedit_data_len as usize {
            data[linkedit_fileoff as usize + i] = 0xAA;
        }

        let ctx = MachOContext {
            text: crate::macho::TextSection {
                va: text_section_va,
                offset: text_section_fileoff,
                size: text_section_size,
            },
            entry_point: text_section_va,
            func_symbols: vec![text_section_va],
            highest_va_end: linkedit_vmaddr + linkedit_vmsize,
            is_dylib: false,
            is_64bit: true,
            segments: vec![
                MachOSegment {
                    name: "__TEXT".into(),
                    vmaddr: text_seg_vmaddr,
                    vmsize: text_seg_size,
                    fileoff: text_seg_fileoff,
                    filesize: text_seg_size,
                },
                MachOSegment {
                    name: "__LINKEDIT".into(),
                    vmaddr: linkedit_vmaddr,
                    vmsize: linkedit_vmsize,
                    fileoff: linkedit_fileoff,
                    filesize: linkedit_data_len,
                },
            ],
            stubs_ranges: vec![],
            header_size,
            lc_end_offset: lc_off as u64,
            first_section_offset: text_section_fileoff,
            available_lc_space: text_section_fileoff - lc_off as u64,
            lc_main_entryoff_offset: Some(lc_main_off as u64 + 8),
            lc_unixthread_pc_offset: None,
            text_segment_vmaddr: text_seg_vmaddr,
            mod_init_func_section: None,
            init_offsets_section: None,
            mod_init_func_pointers: vec![],
            code_signature_lc_offset: None,
            code_signature_lc_size: 0,
            linkedit_segment_offset: Some(linkedit_seg_lc_off as u64),
            linkedit_vmaddr,
            linkedit_fileoff,
            linkedit_filesize: linkedit_data_len,
            ncmds,
            sizeofcmds,
            ncmds_offset: 16,
            sizeofcmds_offset: 20,
            chained_fixups_lc_offset: None,
            chained_fixups_dataoff: 0,
            chained_fixups_datasize: 0,
            cputype,
            libsystem_ordinal: 1,
        };

        (data, ctx)
    }

    // --- update_linkedit_lc_offsets tests ---

    #[test]
    fn test_update_linkedit_lc_offsets_symtab() {
        let (mut data, ctx) = build_macho_with_linkedit(0x0100_0007); // x86_64
        let orig_symoff = get_u32(&data, ctx.header_size + 152 + 24 + 8);
        let orig_stroff = get_u32(&data, ctx.header_size + 152 + 24 + 16);
        let shift = 0x4000u64;

        update_linkedit_lc_offsets(
            &mut data,
            &ctx,
            ctx.ncmds,
            shift,
            &make_file_layout(
                ctx.linkedit_vmaddr + shift,
                align_up(ctx.linkedit_filesize + shift, 0x1000),
                ctx.linkedit_fileoff + shift,
                ctx.linkedit_filesize,
                0,
                0,
            ),
        );

        assert_eq!(
            get_u32(&data, ctx.header_size + 152 + 24 + 8),
            orig_symoff + shift as u32,
            "LC_SYMTAB symoff should be shifted"
        );
        assert_eq!(
            get_u32(&data, ctx.header_size + 152 + 24 + 16),
            orig_stroff + shift as u32,
            "LC_SYMTAB stroff should be shifted"
        );
    }

    #[test]
    fn test_update_linkedit_lc_offsets_function_starts() {
        let (mut data, ctx) = build_macho_with_linkedit(0x0100_0007);
        // LC_FUNCTION_STARTS is at offset: header + __TEXT(152) + LC_MAIN(24) + LC_SYMTAB(24)
        let func_starts_lc = ctx.header_size + 152 + 24 + 24;
        let orig_dataoff = get_u32(&data, func_starts_lc + 8);
        let shift = 0x8000u64;

        update_linkedit_lc_offsets(
            &mut data,
            &ctx,
            ctx.ncmds,
            shift,
            &make_file_layout(
                ctx.linkedit_vmaddr + shift,
                align_up(ctx.linkedit_filesize + shift, 0x1000),
                ctx.linkedit_fileoff + shift,
                ctx.linkedit_filesize,
                0,
                0,
            ),
        );

        assert_eq!(
            get_u32(&data, func_starts_lc + 8),
            orig_dataoff + shift as u32,
            "LC_FUNCTION_STARTS dataoff should be shifted"
        );
    }

    #[test]
    fn test_update_linkedit_lc_offsets_dysymtab_skip_zeros() {
        let (mut data, ctx) = build_macho_with_linkedit(0x0100_0007);
        // LC_DYSYMTAB is at: header + __TEXT(152) + LC_MAIN(24) + LC_SYMTAB(24) + LC_FUNC_STARTS(16)
        let dysymtab_lc = ctx.header_size + 152 + 24 + 24 + 16;
        let orig_indirectsymoff = get_u32(&data, dysymtab_lc + 56);
        let shift = 0x3000u64;

        // Verify unused fields are zero before shift
        assert_eq!(get_u32(&data, dysymtab_lc + 32), 0, "tocoff should be zero");
        assert_eq!(
            get_u32(&data, dysymtab_lc + 40),
            0,
            "modtaboff should be zero"
        );

        update_linkedit_lc_offsets(
            &mut data,
            &ctx,
            ctx.ncmds,
            shift,
            &make_file_layout(
                ctx.linkedit_vmaddr + shift,
                align_up(ctx.linkedit_filesize, 0x1000),
                ctx.linkedit_fileoff + shift,
                ctx.linkedit_filesize,
                0,
                0,
            ),
        );

        // Zero fields must remain zero (skip rule).
        assert_eq!(
            get_u32(&data, dysymtab_lc + 32),
            0,
            "tocoff should stay zero"
        );
        assert_eq!(
            get_u32(&data, dysymtab_lc + 40),
            0,
            "modtaboff should stay zero"
        );
        assert_eq!(
            get_u32(&data, dysymtab_lc + 48),
            0,
            "extrefsymoff should stay zero"
        );
        assert_eq!(
            get_u32(&data, dysymtab_lc + 64),
            0,
            "extreloff should stay zero"
        );
        assert_eq!(
            get_u32(&data, dysymtab_lc + 72),
            0,
            "locreloff should stay zero"
        );
        // Non-zero field should be shifted.
        assert_eq!(
            get_u32(&data, dysymtab_lc + 56),
            orig_indirectsymoff + shift as u32,
            "indirectsymoff should be shifted"
        );
    }

    #[test]
    fn test_update_linkedit_lc_offsets_linkedit_segment() {
        let (mut data, ctx) = build_macho_with_linkedit(0x0100_000C); // ARM64
        let linkedit_lc = ctx
            .linkedit_segment_offset
            .expect("linkedit_segment_offset must be set") as usize;
        let shift = 0x10000u64;
        let new_vmaddr = ctx.linkedit_vmaddr + shift;
        let new_fileoff = ctx.linkedit_fileoff + shift;
        let new_filesize = ctx.linkedit_filesize + 64;
        let new_vmsize = align_up(new_filesize, 0x4000);

        update_linkedit_lc_offsets(
            &mut data,
            &ctx,
            ctx.ncmds,
            shift,
            &make_file_layout(new_vmaddr, new_vmsize, new_fileoff, new_filesize, 0, 0),
        );

        assert_eq!(
            get_u64(&data, linkedit_lc + 24),
            new_vmaddr,
            "LINKEDIT vmaddr should be updated"
        );
        assert_eq!(
            get_u64(&data, linkedit_lc + 32),
            new_vmsize,
            "LINKEDIT vmsize should be updated"
        );
        assert_eq!(
            get_u64(&data, linkedit_lc + 40),
            new_fileoff,
            "LINKEDIT fileoff should be updated"
        );
        assert_eq!(
            get_u64(&data, linkedit_lc + 48),
            new_filesize,
            "LINKEDIT filesize should be updated"
        );
    }

    // --- Mock trampoline generator for patch_macho integration tests ---

    #[derive(Debug)]
    struct MockTrampolineGen;

    impl TrampolineGenerator for MockTrampolineGen {
        fn generate_trampoline(
            &self,
            trampoline_va: u64,
            _data_va: u64,
            block: &BasicBlock,
        ) -> anyhow::Result<Trampoline> {
            // Minimal trampoline: displaced bytes + JMP back
            let mut code = block.displaced_bytes.to_vec();
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // JMP rel32 placeholder
            Ok(Trampoline {
                va: trampoline_va,
                code,
            })
        }

        fn generate_init_code(
            &self,
            init_va: u64,
            _data_va: u64,
            _entry_point: u64,
            _forkserver: bool,
            _persistent_data_va: Option<u64>,
        ) -> anyhow::Result<InitCode> {
            Ok(InitCode {
                va: init_va,
                code: vec![0xC3],
                entry_va: init_va,
            })
        }

        fn generate_so_init_code(
            &self,
            init_va: u64,
            _data_va: u64,
            _dt_init: Option<u64>,
            _map_hole_va: u64,
        ) -> anyhow::Result<InitCode> {
            Ok(InitCode {
                va: init_va,
                code: vec![0xC3],
                entry_va: init_va,
            })
        }

        fn encode_branch(&self, _src: u64, _tgt: u64) -> anyhow::Result<Vec<u8>> {
            Ok(vec![0xE9, 0x00, 0x00, 0x00, 0x00]) // JMP rel32
        }

        fn branch_instruction_size(&self) -> usize {
            5
        }
    }

    // --- Full patch_macho integration: segment ordering ---

    /// Walk load commands in a patched binary and extract segment info.
    fn read_segments(data: &[u8], header_size: usize) -> Vec<(String, u64, u64, u64, u64)> {
        let ncmds = get_u32(data, 16) as usize;
        let mut off = header_size;
        let mut segs = Vec::new();
        for _ in 0..ncmds {
            if off + 8 > data.len() {
                break;
            }
            let cmd = get_u32(data, off);
            let cmdsize = get_u32(data, off + 4);
            if cmd == 0 || cmdsize < 8 {
                break;
            }
            if cmd == LC_SEGMENT_64 && off + 72 <= data.len() {
                let name_bytes = &data[off + 8..off + 24];
                let name_end = name_bytes.iter().position(|&b| b == 0).unwrap_or(16);
                let name = String::from_utf8_lossy(&name_bytes[..name_end]).to_string();
                let vmaddr = get_u64(data, off + 24);
                let vmsize = get_u64(data, off + 32);
                let fileoff = get_u64(data, off + 40);
                let filesize = get_u64(data, off + 48);
                segs.push((name, vmaddr, vmsize, fileoff, filesize));
            }
            off += cmdsize as usize;
        }
        segs
    }

    /// Read LC_SYMTAB offsets from patched binary.
    fn read_symtab(data: &[u8], header_size: usize) -> Option<(u32, u32)> {
        let ncmds = get_u32(data, 16) as usize;
        let mut off = header_size;
        for _ in 0..ncmds {
            if off + 8 > data.len() {
                break;
            }
            let cmd = get_u32(data, off);
            let cmdsize = get_u32(data, off + 4);
            if cmd == 0 || cmdsize < 8 {
                break;
            }
            if cmd == LC_SYMTAB {
                return Some((get_u32(data, off + 8), get_u32(data, off + 16)));
            }
            off += cmdsize as usize;
        }
        None
    }

    /// Read LC_FUNCTION_STARTS dataoff from patched binary.
    fn read_function_starts_offset(data: &[u8], header_size: usize) -> Option<u32> {
        let ncmds = get_u32(data, 16) as usize;
        let mut off = header_size;
        for _ in 0..ncmds {
            if off + 8 > data.len() {
                break;
            }
            let cmd = get_u32(data, off);
            let cmdsize = get_u32(data, off + 4);
            if cmd == 0 || cmdsize < 8 {
                break;
            }
            if cmd == LC_FUNCTION_STARTS {
                return Some(get_u32(data, off + 8));
            }
            off += cmdsize as usize;
        }
        None
    }

    /// Read LC_DYSYMTAB indirectsymoff from patched binary.
    fn read_dysymtab_indirectsymoff(data: &[u8], header_size: usize) -> Option<u32> {
        let ncmds = get_u32(data, 16) as usize;
        let mut off = header_size;
        for _ in 0..ncmds {
            if off + 8 > data.len() {
                break;
            }
            let cmd = get_u32(data, off);
            let cmdsize = get_u32(data, off + 4);
            if cmd == 0 || cmdsize < 8 {
                break;
            }
            if cmd == LC_DYSYMTAB {
                return Some(get_u32(data, off + 56));
            }
            off += cmdsize as usize;
        }
        None
    }

    #[test]
    fn test_patch_macho_x86_64_trcov_before_linkedit_vm() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);
        let orig_linkedit_vmaddr = ctx.linkedit_vmaddr;

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let tr_cov = segs
            .iter()
            .find(|s| s.0 == "__TR_COV")
            .expect("__TR_COV missing");
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT missing");

        // TR_COV takes LINKEDIT's old vmaddr.
        assert_eq!(
            tr_cov.1, orig_linkedit_vmaddr,
            "TR_COV vmaddr should equal original LINKEDIT vmaddr"
        );
        // LINKEDIT must have higher vmaddr than TR_COV.
        assert!(
            linkedit.1 > tr_cov.1,
            "LINKEDIT vmaddr (0x{:x}) must be > TR_COV vmaddr (0x{:x})",
            linkedit.1,
            tr_cov.1
        );
        // LINKEDIT vmaddr = TR_COV vmaddr + TR_COV vmsize.
        assert_eq!(
            linkedit.1,
            tr_cov.1 + tr_cov.2,
            "LINKEDIT vmaddr should be TR_COV vmaddr + vmsize"
        );
    }

    #[test]
    fn test_patch_macho_x86_64_trcov_before_linkedit_file() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let tr_cov = segs
            .iter()
            .find(|s| s.0 == "__TR_COV")
            .expect("__TR_COV segment must exist");
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        // In file layout, TR_COV data must come before LINKEDIT data.
        assert!(
            tr_cov.3 < linkedit.3,
            "TR_COV fileoff (0x{:x}) must be < LINKEDIT fileoff (0x{:x})",
            tr_cov.3,
            linkedit.3
        );
        // TR_COV data + page-aligned padding must not overlap LINKEDIT.
        assert!(
            tr_cov.3 + align_up(tr_cov.4, 0x1000) <= linkedit.3,
            "TR_COV data region must not overlap LINKEDIT"
        );
    }

    #[test]
    fn test_patch_macho_x86_64_linkedit_extends_to_eof() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        // LINKEDIT fileoff + filesize must equal total file size (extends to EOF).
        assert_eq!(
            linkedit.3 + linkedit.4,
            result.data.len() as u64,
            "LINKEDIT must extend to EOF: fileoff(0x{:x}) + filesize(0x{:x}) = 0x{:x}, but file is 0x{:x}",
            linkedit.3,
            linkedit.4,
            linkedit.3 + linkedit.4,
            result.data.len()
        );
    }

    #[test]
    fn test_patch_macho_x86_64_linkedit_data_intact() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);
        let orig_linkedit = data[ctx.linkedit_fileoff as usize..].to_vec();

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");
        let new_off = linkedit.3 as usize;

        // Original LINKEDIT data should appear at the new offset, byte-for-byte.
        let relocated = &result.data[new_off..new_off + orig_linkedit.len()];
        assert_eq!(
            relocated,
            orig_linkedit.as_slice(),
            "LINKEDIT data must be preserved after relocation"
        );
    }

    #[test]
    fn test_patch_macho_x86_64_lc_symtab_shifted() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);
        let orig_symtab = read_symtab(&data, ctx.header_size).expect("read_symtab should succeed");

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");
        let shift = linkedit.3 - ctx.linkedit_fileoff;

        let new_symtab =
            read_symtab(&result.data, ctx.header_size).expect("read_symtab should succeed");
        assert_eq!(
            new_symtab.0,
            orig_symtab.0 + shift as u32,
            "symoff should be shifted by 0x{:x}",
            shift
        );
        assert_eq!(
            new_symtab.1,
            orig_symtab.1 + shift as u32,
            "stroff should be shifted by 0x{:x}",
            shift
        );
    }

    #[test]
    fn test_patch_macho_x86_64_lc_function_starts_shifted() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);
        let orig_fs = read_function_starts_offset(&data, ctx.header_size)
            .expect("read_function_starts_offset should succeed");

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");
        let shift = linkedit.3 - ctx.linkedit_fileoff;

        let new_fs = read_function_starts_offset(&result.data, ctx.header_size)
            .expect("read_function_starts_offset should succeed");
        assert_eq!(
            new_fs,
            orig_fs + shift as u32,
            "LC_FUNCTION_STARTS dataoff should be shifted by 0x{:x}",
            shift
        );
    }

    #[test]
    fn test_patch_macho_x86_64_lc_dysymtab_shifted() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);
        let orig_indirect = read_dysymtab_indirectsymoff(&data, ctx.header_size)
            .expect("read_dysymtab_indirectsymoff should succeed");

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");
        let shift = linkedit.3 - ctx.linkedit_fileoff;

        let new_indirect = read_dysymtab_indirectsymoff(&result.data, ctx.header_size)
            .expect("read_dysymtab_indirectsymoff should succeed");
        assert_eq!(
            new_indirect,
            orig_indirect + shift as u32,
            "indirectsymoff should be shifted by 0x{:x}",
            shift
        );
    }

    #[test]
    fn test_patch_macho_x86_64_lc_offsets_within_file() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let file_len = result.data.len() as u32;

        // Every shifted offset must be < file length.
        let symtab =
            read_symtab(&result.data, ctx.header_size).expect("read_symtab should succeed");
        assert!(symtab.0 < file_len, "symoff out of file bounds");
        assert!(symtab.1 < file_len, "stroff out of file bounds");

        let fs = read_function_starts_offset(&result.data, ctx.header_size)
            .expect("read_function_starts_offset should succeed");
        assert!(fs < file_len, "function_starts dataoff out of file bounds");

        let indirect = read_dysymtab_indirectsymoff(&result.data, ctx.header_size)
            .expect("read_dysymtab_indirectsymoff should succeed");
        assert!(indirect < file_len, "indirectsymoff out of file bounds");
    }

    // --- ARM64 architecture tests (16KB pages) ---

    #[test]
    fn test_patch_macho_arm64_trcov_before_linkedit_vm() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_000C);
        let orig_linkedit_vmaddr = ctx.linkedit_vmaddr;

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(), // ARM64 MockTrampolineGen emits x86
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let tr_cov = segs
            .iter()
            .find(|s| s.0 == "__TR_COV")
            .expect("__TR_COV missing");
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT missing");

        assert_eq!(
            tr_cov.1, orig_linkedit_vmaddr,
            "ARM64: TR_COV vmaddr should equal original LINKEDIT vmaddr"
        );
        assert!(
            linkedit.1 > tr_cov.1,
            "ARM64: LINKEDIT vmaddr must be > TR_COV vmaddr"
        );
        assert_eq!(
            linkedit.1,
            tr_cov.1 + tr_cov.2,
            "ARM64: LINKEDIT vmaddr should be TR_COV vmaddr + vmsize"
        );
    }

    #[test]
    fn test_patch_macho_arm64_trcov_before_linkedit_file() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_000C);

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let tr_cov = segs
            .iter()
            .find(|s| s.0 == "__TR_COV")
            .expect("__TR_COV segment must exist");
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        assert!(
            tr_cov.3 < linkedit.3,
            "ARM64: TR_COV fileoff (0x{:x}) must be < LINKEDIT fileoff (0x{:x})",
            tr_cov.3,
            linkedit.3
        );
    }

    #[test]
    fn test_patch_macho_arm64_linkedit_extends_to_eof() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_000C);

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        assert_eq!(
            linkedit.3 + linkedit.4,
            result.data.len() as u64,
            "ARM64: LINKEDIT must extend to EOF"
        );
    }

    #[test]
    fn test_patch_macho_arm64_page_alignment() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_000C);

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let tr_cov = segs
            .iter()
            .find(|s| s.0 == "__TR_COV")
            .expect("__TR_COV segment must exist");
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        // ARM64 uses 16KB pages — all segment offsets must be 16KB-aligned.
        assert_eq!(tr_cov.1 % 0x4000, 0, "TR_COV vmaddr must be 16KB-aligned");
        assert_eq!(tr_cov.3 % 0x4000, 0, "TR_COV fileoff must be 16KB-aligned");
        assert_eq!(
            linkedit.1 % 0x4000,
            0,
            "LINKEDIT vmaddr must be 16KB-aligned"
        );
        assert_eq!(
            linkedit.3 % 0x4000,
            0,
            "LINKEDIT fileoff must be 16KB-aligned"
        );
        assert_eq!(tr_cov.2 % 0x4000, 0, "TR_COV vmsize must be 16KB-aligned");
        assert_eq!(
            linkedit.2 % 0x4000,
            0,
            "LINKEDIT vmsize must be 16KB-aligned"
        );
    }

    #[test]
    fn test_patch_macho_arm64_linkedit_data_intact() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_000C);
        let orig_linkedit = data[ctx.linkedit_fileoff as usize..].to_vec();

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");
        let new_off = linkedit.3 as usize;

        let relocated = &result.data[new_off..new_off + orig_linkedit.len()];
        assert_eq!(
            relocated,
            orig_linkedit.as_slice(),
            "ARM64: LINKEDIT data must be preserved after relocation"
        );
    }

    #[test]
    fn test_patch_macho_arm64_lc_offsets_shifted() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_000C);
        let orig_symtab = read_symtab(&data, ctx.header_size).expect("read_symtab should succeed");
        let orig_fs = read_function_starts_offset(&data, ctx.header_size)
            .expect("read_function_starts_offset should succeed");
        let orig_indirect = read_dysymtab_indirectsymoff(&data, ctx.header_size)
            .expect("read_dysymtab_indirectsymoff should succeed");

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");
        let shift = (linkedit.3 - ctx.linkedit_fileoff) as u32;

        let new_symtab =
            read_symtab(&result.data, ctx.header_size).expect("read_symtab should succeed");
        let new_fs = read_function_starts_offset(&result.data, ctx.header_size)
            .expect("read_function_starts_offset should succeed");
        let new_indirect = read_dysymtab_indirectsymoff(&result.data, ctx.header_size)
            .expect("read_dysymtab_indirectsymoff should succeed");

        assert_eq!(new_symtab.0, orig_symtab.0 + shift, "ARM64: symoff shift");
        assert_eq!(new_symtab.1, orig_symtab.1 + shift, "ARM64: stroff shift");
        assert_eq!(new_fs, orig_fs + shift, "ARM64: function_starts shift");
        assert_eq!(
            new_indirect,
            orig_indirect + shift,
            "ARM64: indirectsymoff shift"
        );
    }

    // --- No-coverage mode (hooks-only) ---

    #[test]
    fn test_patch_macho_no_coverage_linkedit_layout() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("no-coverage patch should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let tr_cov = segs
            .iter()
            .find(|s| s.0 == "__TR_COV")
            .expect("__TR_COV missing");
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT missing");

        assert!(
            tr_cov.3 < linkedit.3,
            "no-coverage: TR_COV fileoff < LINKEDIT fileoff"
        );
        assert!(
            tr_cov.1 < linkedit.1,
            "no-coverage: TR_COV vmaddr < LINKEDIT vmaddr"
        );
        assert_eq!(
            linkedit.3 + linkedit.4,
            result.data.len() as u64,
            "no-coverage: LINKEDIT extends to EOF"
        );
    }

    // ====================================================================
    // Full LC coverage: DATA_IN_CODE, EXPORTS_TRIE, SEGMENT_SPLIT_INFO,
    // DYLD_CHAINED_FIXUPS, page alignment, codesign structural checks.
    // ====================================================================

    /// Generic LC reader: find a linkedit_data_command by cmd type, return (dataoff, datasize).
    fn read_linkedit_data_lc(
        data: &[u8],
        header_size: usize,
        target_cmd: u32,
    ) -> Option<(u32, u32)> {
        let ncmds = get_u32(data, 16) as usize;
        let mut off = header_size;
        for _ in 0..ncmds {
            if off + 8 > data.len() {
                break;
            }
            let cmd = get_u32(data, off);
            let cmdsize = get_u32(data, off + 4);
            if cmd == 0 || cmdsize < 8 {
                break;
            }
            if cmd == target_cmd && off + 16 <= data.len() {
                return Some((get_u32(data, off + 8), get_u32(data, off + 12)));
            }
            off += cmdsize as usize;
        }
        None
    }

    /// Build a synthetic Mach-O with ALL linkedit_data_command LC types
    /// plus an optional chained fixups blob. Returns (data, ctx).
    ///
    /// Includes: LC_SYMTAB, LC_DYSYMTAB, LC_FUNCTION_STARTS, LC_DATA_IN_CODE,
    /// LC_DYLD_EXPORTS_TRIE, LC_SEGMENT_SPLIT_INFO, and optionally
    /// LC_DYLD_CHAINED_FIXUPS with a minimal valid fixups blob.
    fn build_macho_all_lcs(cputype: u32, with_chained_fixups: bool) -> (Vec<u8>, MachOContext) {
        let page_sz: usize = if cputype == 0x0100_000C {
            0x4000
        } else {
            0x1000
        };
        let text_seg_vmaddr: u64 = 0x1_0000_0000;
        let text_seg_fileoff: u64 = 0;
        let text_seg_size: u64 = page_sz as u64;
        let text_section_va = text_seg_vmaddr + 0x800;
        let text_section_fileoff: u64 = 0x800;
        let text_section_size: u64 = 0x100;

        let linkedit_fileoff = page_sz as u64 * 2;
        let linkedit_data_len: u64 = 512; // larger to hold fixups blob
        let linkedit_vmaddr = text_seg_vmaddr + linkedit_fileoff;
        let linkedit_vmsize: u64 = align_up(linkedit_data_len, page_sz as u64);

        let total_size = linkedit_fileoff as usize + linkedit_data_len as usize;
        let mut data = vec![0u8; total_size];

        let header_size = 32usize;
        let mut lc_off = header_size;
        let mut ncmds = 0u32;

        // LC_SEGMENT_64 __TEXT (152 bytes)
        let text_lc_size = 152u32;
        put_u32(&mut data, lc_off, LC_SEGMENT_64);
        put_u32(&mut data, lc_off + 4, text_lc_size);
        data[lc_off + 8..lc_off + 14].copy_from_slice(b"__TEXT");
        put_u64(&mut data, lc_off + 24, text_seg_vmaddr);
        put_u64(&mut data, lc_off + 32, text_seg_size);
        put_u64(&mut data, lc_off + 40, text_seg_fileoff);
        put_u64(&mut data, lc_off + 48, text_seg_size);
        put_u32(&mut data, lc_off + 56, 7);
        put_u32(&mut data, lc_off + 60, 5);
        put_u32(&mut data, lc_off + 64, 1);
        let sect_off = lc_off + 72;
        data[sect_off..sect_off + 6].copy_from_slice(b"__text");
        data[sect_off + 16..sect_off + 22].copy_from_slice(b"__TEXT");
        put_u64(&mut data, sect_off + 32, text_section_va);
        put_u64(&mut data, sect_off + 40, text_section_size);
        put_u32(&mut data, sect_off + 48, text_section_fileoff as u32);
        lc_off += text_lc_size as usize;
        ncmds += 1;

        // LC_MAIN (24 bytes)
        let lc_main_off = lc_off;
        put_u32(&mut data, lc_off, 0x80000028);
        put_u32(&mut data, lc_off + 4, 24);
        put_u64(&mut data, lc_off + 8, 0x800);
        lc_off += 24;
        ncmds += 1;

        // LC_SYMTAB (24 bytes) — offsets into LINKEDIT
        let symoff = linkedit_fileoff as u32;
        let stroff = linkedit_fileoff as u32 + 64;
        put_u32(&mut data, lc_off, LC_SYMTAB);
        put_u32(&mut data, lc_off + 4, 24);
        put_u32(&mut data, lc_off + 8, symoff);
        put_u32(&mut data, lc_off + 12, 2);
        put_u32(&mut data, lc_off + 16, stroff);
        put_u32(&mut data, lc_off + 20, 32);
        lc_off += 24;
        ncmds += 1;

        // LC_DYSYMTAB (80 bytes)
        let indirectsymoff = linkedit_fileoff as u32 + 96;
        put_u32(&mut data, lc_off, LC_DYSYMTAB);
        put_u32(&mut data, lc_off + 4, 80);
        put_u32(&mut data, lc_off + 56, indirectsymoff);
        put_u32(&mut data, lc_off + 60, 4);
        lc_off += 80;
        ncmds += 1;

        // LC_FUNCTION_STARTS (16 bytes)
        let func_starts_dataoff = linkedit_fileoff as u32 + 128;
        put_u32(&mut data, lc_off, LC_FUNCTION_STARTS);
        put_u32(&mut data, lc_off + 4, 16);
        put_u32(&mut data, lc_off + 8, func_starts_dataoff);
        put_u32(&mut data, lc_off + 12, 8);
        lc_off += 16;
        ncmds += 1;

        // LC_DATA_IN_CODE (16 bytes)
        let data_in_code_dataoff = linkedit_fileoff as u32 + 160;
        put_u32(&mut data, lc_off, LC_DATA_IN_CODE);
        put_u32(&mut data, lc_off + 4, 16);
        put_u32(&mut data, lc_off + 8, data_in_code_dataoff);
        put_u32(&mut data, lc_off + 12, 8);
        lc_off += 16;
        ncmds += 1;

        // LC_DYLD_EXPORTS_TRIE (16 bytes)
        let exports_trie_dataoff = linkedit_fileoff as u32 + 192;
        put_u32(&mut data, lc_off, LC_DYLD_EXPORTS_TRIE);
        put_u32(&mut data, lc_off + 4, 16);
        put_u32(&mut data, lc_off + 8, exports_trie_dataoff);
        put_u32(&mut data, lc_off + 12, 16);
        lc_off += 16;
        ncmds += 1;

        // LC_SEGMENT_SPLIT_INFO (16 bytes)
        let split_info_dataoff = linkedit_fileoff as u32 + 224;
        put_u32(&mut data, lc_off, LC_SEGMENT_SPLIT_INFO);
        put_u32(&mut data, lc_off + 4, 16);
        put_u32(&mut data, lc_off + 8, split_info_dataoff);
        put_u32(&mut data, lc_off + 12, 8);
        lc_off += 16;
        ncmds += 1;

        // Optionally: LC_DYLD_CHAINED_FIXUPS (16 bytes) + fixups blob in LINKEDIT
        let chained_fixups_lc_offset;
        let chained_fixups_dataoff;
        let chained_fixups_datasize;
        if with_chained_fixups {
            chained_fixups_lc_offset = Some(lc_off as u64);
            chained_fixups_dataoff = linkedit_fileoff as u32 + 256;
            // Build minimal valid fixups blob at that offset.
            // Header (28) + padding (4) + starts_in_image (12) + import (4) + symbol (6) = 54
            let blob_off = chained_fixups_dataoff as usize;
            let starts_offset = 32u32;
            let imports_offset = 44u32;
            let symbols_offset = 48u32;
            let imports_count = 1u32;
            put_u32(&mut data, blob_off, 0); // fixups_version
            put_u32(&mut data, blob_off + 4, starts_offset);
            put_u32(&mut data, blob_off + 8, imports_offset);
            put_u32(&mut data, blob_off + 12, symbols_offset);
            put_u32(&mut data, blob_off + 16, imports_count);
            put_u32(&mut data, blob_off + 20, 1); // imports_format = DYLD_CHAINED_IMPORT
            put_u32(&mut data, blob_off + 24, 0); // symbols_format
            // starts_in_image at blob_off+32
            put_u32(&mut data, blob_off + 32, 2); // seg_count = 2
            put_u32(&mut data, blob_off + 36, 0); // seg_info_offset[0] = 0 (no fixups)
            put_u32(&mut data, blob_off + 40, 0); // seg_info_offset[1] = 0
            // import at blob_off+44
            put_u32(&mut data, blob_off + 44, 1); // lib_ordinal=1
            // symbol at blob_off+48
            data[blob_off + 48..blob_off + 53].copy_from_slice(b"test\0");
            chained_fixups_datasize = 54;

            put_u32(&mut data, lc_off, LC_DYLD_CHAINED_FIXUPS);
            put_u32(&mut data, lc_off + 4, 16);
            put_u32(&mut data, lc_off + 8, chained_fixups_dataoff);
            put_u32(&mut data, lc_off + 12, chained_fixups_datasize);
            lc_off += 16;
            ncmds += 1;
        } else {
            chained_fixups_lc_offset = None;
            chained_fixups_dataoff = 0;
            chained_fixups_datasize = 0;
        }

        // LC_SEGMENT_64 __LINKEDIT (72 bytes) — MUST be last
        let linkedit_seg_lc_off = lc_off;
        put_u32(&mut data, lc_off, LC_SEGMENT_64);
        put_u32(&mut data, lc_off + 4, 72);
        data[lc_off + 8..lc_off + 18].copy_from_slice(b"__LINKEDIT");
        put_u64(&mut data, lc_off + 24, linkedit_vmaddr);
        put_u64(&mut data, lc_off + 32, linkedit_vmsize);
        put_u64(&mut data, lc_off + 40, linkedit_fileoff);
        put_u64(&mut data, lc_off + 48, linkedit_data_len);
        put_u32(&mut data, lc_off + 56, 1);
        put_u32(&mut data, lc_off + 60, 1);
        lc_off += 72;
        ncmds += 1;

        let sizeofcmds = (lc_off - header_size) as u32;

        // Mach-O header
        put_u32(&mut data, 0, 0xFEEDFACF);
        put_u32(&mut data, 4, cputype);
        put_u32(&mut data, 8, 3);
        put_u32(&mut data, 12, 2);
        put_u32(&mut data, 16, ncmds);
        put_u32(&mut data, 20, sizeofcmds);

        // Fill __text
        for i in 0..0xFF {
            data[text_section_fileoff as usize + i] = 0x90;
        }
        data[text_section_fileoff as usize + 0xFF] = 0xC3;
        // Fill LINKEDIT with pattern, skipping the fixups blob region.
        let fixups_rel_start = if with_chained_fixups {
            256usize
        } else {
            usize::MAX
        };
        let fixups_rel_end = if with_chained_fixups { 256 + 54 } else { 0 };
        for i in 0..linkedit_data_len as usize {
            if i >= fixups_rel_start && i < fixups_rel_end {
                continue;
            }
            data[linkedit_fileoff as usize + i] = 0xBB;
        }

        let ctx = MachOContext {
            text: crate::macho::TextSection {
                va: text_section_va,
                offset: text_section_fileoff,
                size: text_section_size,
            },
            entry_point: text_section_va,
            func_symbols: vec![text_section_va],
            highest_va_end: linkedit_vmaddr + linkedit_vmsize,
            is_dylib: false,
            is_64bit: true,
            segments: vec![
                MachOSegment {
                    name: "__TEXT".into(),
                    vmaddr: text_seg_vmaddr,
                    vmsize: text_seg_size,
                    fileoff: text_seg_fileoff,
                    filesize: text_seg_size,
                },
                MachOSegment {
                    name: "__LINKEDIT".into(),
                    vmaddr: linkedit_vmaddr,
                    vmsize: linkedit_vmsize,
                    fileoff: linkedit_fileoff,
                    filesize: linkedit_data_len,
                },
            ],
            stubs_ranges: vec![],
            header_size,
            lc_end_offset: lc_off as u64,
            first_section_offset: text_section_fileoff,
            available_lc_space: text_section_fileoff - lc_off as u64,
            lc_main_entryoff_offset: Some(lc_main_off as u64 + 8),
            lc_unixthread_pc_offset: None,
            text_segment_vmaddr: text_seg_vmaddr,
            mod_init_func_section: None,
            init_offsets_section: None,
            mod_init_func_pointers: vec![],
            code_signature_lc_offset: None,
            code_signature_lc_size: 0,
            linkedit_segment_offset: Some(linkedit_seg_lc_off as u64),
            linkedit_vmaddr,
            linkedit_fileoff,
            linkedit_filesize: linkedit_data_len,
            ncmds,
            sizeofcmds,
            ncmds_offset: 16,
            sizeofcmds_offset: 20,
            chained_fixups_lc_offset,
            chained_fixups_dataoff,
            chained_fixups_datasize,
            cputype,
            libsystem_ordinal: 1,
        };

        (data, ctx)
    }

    // --- LC_DATA_IN_CODE ---

    #[test]
    fn test_update_linkedit_lc_offsets_data_in_code() {
        let (mut data, ctx) = build_macho_all_lcs(0x0100_0007, false);
        let orig = read_linkedit_data_lc(&data, ctx.header_size, LC_DATA_IN_CODE)
            .expect("read_linkedit_data_lc should succeed");
        let shift = 0x6000u64;

        update_linkedit_lc_offsets(
            &mut data,
            &ctx,
            ctx.ncmds,
            shift,
            &make_file_layout(
                ctx.linkedit_vmaddr + shift,
                align_up(ctx.linkedit_filesize, 0x1000),
                ctx.linkedit_fileoff + shift,
                ctx.linkedit_filesize,
                0,
                0,
            ),
        );

        let new = read_linkedit_data_lc(&data, ctx.header_size, LC_DATA_IN_CODE)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(
            new.0,
            orig.0 + shift as u32,
            "LC_DATA_IN_CODE dataoff shifted"
        );
        assert_eq!(new.1, orig.1, "LC_DATA_IN_CODE datasize unchanged");
    }

    // --- LC_DYLD_EXPORTS_TRIE ---

    #[test]
    fn test_update_linkedit_lc_offsets_exports_trie() {
        let (mut data, ctx) = build_macho_all_lcs(0x0100_0007, false);
        let orig = read_linkedit_data_lc(&data, ctx.header_size, LC_DYLD_EXPORTS_TRIE)
            .expect("read_linkedit_data_lc should succeed");
        let shift = 0x5000u64;

        update_linkedit_lc_offsets(
            &mut data,
            &ctx,
            ctx.ncmds,
            shift,
            &make_file_layout(
                ctx.linkedit_vmaddr + shift,
                align_up(ctx.linkedit_filesize, 0x1000),
                ctx.linkedit_fileoff + shift,
                ctx.linkedit_filesize,
                0,
                0,
            ),
        );

        let new = read_linkedit_data_lc(&data, ctx.header_size, LC_DYLD_EXPORTS_TRIE)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(
            new.0,
            orig.0 + shift as u32,
            "LC_DYLD_EXPORTS_TRIE dataoff shifted"
        );
        assert_eq!(new.1, orig.1, "LC_DYLD_EXPORTS_TRIE datasize unchanged");
    }

    // --- LC_SEGMENT_SPLIT_INFO ---

    #[test]
    fn test_update_linkedit_lc_offsets_segment_split_info() {
        let (mut data, ctx) = build_macho_all_lcs(0x0100_0007, false);
        let orig = read_linkedit_data_lc(&data, ctx.header_size, LC_SEGMENT_SPLIT_INFO)
            .expect("read_linkedit_data_lc should succeed");
        let shift = 0x7000u64;

        update_linkedit_lc_offsets(
            &mut data,
            &ctx,
            ctx.ncmds,
            shift,
            &make_file_layout(
                ctx.linkedit_vmaddr + shift,
                align_up(ctx.linkedit_filesize, 0x1000),
                ctx.linkedit_fileoff + shift,
                ctx.linkedit_filesize,
                0,
                0,
            ),
        );

        let new = read_linkedit_data_lc(&data, ctx.header_size, LC_SEGMENT_SPLIT_INFO)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(
            new.0,
            orig.0 + shift as u32,
            "LC_SEGMENT_SPLIT_INFO dataoff shifted"
        );
        assert_eq!(new.1, orig.1, "LC_SEGMENT_SPLIT_INFO datasize unchanged");
    }

    // --- LC_DYLD_CHAINED_FIXUPS: new blob path ---

    #[test]
    fn test_update_linkedit_lc_offsets_chained_fixups_new_blob() {
        let (mut data, ctx) = build_macho_all_lcs(0x0100_0007, true);
        let shift = 0x4000u64;
        let new_blob_off = 0xDEADu32;
        let new_blob_size = 128u32;

        update_linkedit_lc_offsets(
            &mut data,
            &ctx,
            ctx.ncmds,
            shift,
            &make_file_layout(
                ctx.linkedit_vmaddr + shift,
                align_up(ctx.linkedit_filesize, 0x1000),
                ctx.linkedit_fileoff + shift,
                ctx.linkedit_filesize,
                new_blob_off,
                new_blob_size,
            ),
        );

        let fixups = read_linkedit_data_lc(&data, ctx.header_size, LC_DYLD_CHAINED_FIXUPS)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(
            fixups.0, new_blob_off,
            "LC_DYLD_CHAINED_FIXUPS should point to new blob offset"
        );
        assert_eq!(
            fixups.1, new_blob_size,
            "LC_DYLD_CHAINED_FIXUPS should have new blob size"
        );
    }

    // --- LC_DYLD_CHAINED_FIXUPS: shift-only path (new_fixups_fileoff == 0) ---

    #[test]
    fn test_update_linkedit_lc_offsets_chained_fixups_shift_fallback() {
        let (mut data, ctx) = build_macho_all_lcs(0x0100_0007, true);
        let orig = read_linkedit_data_lc(&data, ctx.header_size, LC_DYLD_CHAINED_FIXUPS)
            .expect("read_linkedit_data_lc should succeed");
        let shift = 0x3000u64;

        // new_fixups_fileoff=0 triggers the shift-only fallback path.
        update_linkedit_lc_offsets(
            &mut data,
            &ctx,
            ctx.ncmds,
            shift,
            &make_file_layout(
                ctx.linkedit_vmaddr + shift,
                align_up(ctx.linkedit_filesize, 0x1000),
                ctx.linkedit_fileoff + shift,
                ctx.linkedit_filesize,
                0,
                0,
            ),
        );

        let fixups = read_linkedit_data_lc(&data, ctx.header_size, LC_DYLD_CHAINED_FIXUPS)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(
            fixups.0,
            orig.0 + shift as u32,
            "chained fixups dataoff should be shifted when no new blob"
        );
        assert_eq!(
            fixups.1, orig.1,
            "chained fixups datasize unchanged in shift fallback"
        );
    }

    // --- Integration: all LC types through patch_macho ---

    #[test]
    fn test_patch_macho_all_lc_types_shifted_x86_64() {
        let (data, ctx) = build_macho_all_lcs(0x0100_0007, false);
        let orig_symtab = read_symtab(&data, ctx.header_size).expect("read_symtab should succeed");
        let orig_fs = read_linkedit_data_lc(&data, ctx.header_size, LC_FUNCTION_STARTS)
            .expect("read_linkedit_data_lc should succeed");
        let orig_dic = read_linkedit_data_lc(&data, ctx.header_size, LC_DATA_IN_CODE)
            .expect("read_linkedit_data_lc should succeed");
        let orig_et = read_linkedit_data_lc(&data, ctx.header_size, LC_DYLD_EXPORTS_TRIE)
            .expect("read_linkedit_data_lc should succeed");
        let orig_ssi = read_linkedit_data_lc(&data, ctx.header_size, LC_SEGMENT_SPLIT_INFO)
            .expect("read_linkedit_data_lc should succeed");

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");
        let shift = (linkedit.3 - ctx.linkedit_fileoff) as u32;
        let file_len = result.data.len() as u32;

        // All offsets shifted by the same amount.
        let new_symtab =
            read_symtab(&result.data, ctx.header_size).expect("read_symtab should succeed");
        assert_eq!(new_symtab.0, orig_symtab.0 + shift, "symoff");
        assert_eq!(new_symtab.1, orig_symtab.1 + shift, "stroff");

        let new_fs = read_linkedit_data_lc(&result.data, ctx.header_size, LC_FUNCTION_STARTS)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(new_fs.0, orig_fs.0 + shift, "function_starts");

        let new_dic = read_linkedit_data_lc(&result.data, ctx.header_size, LC_DATA_IN_CODE)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(new_dic.0, orig_dic.0 + shift, "data_in_code");

        let new_et = read_linkedit_data_lc(&result.data, ctx.header_size, LC_DYLD_EXPORTS_TRIE)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(new_et.0, orig_et.0 + shift, "exports_trie");

        let new_ssi = read_linkedit_data_lc(&result.data, ctx.header_size, LC_SEGMENT_SPLIT_INFO)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(new_ssi.0, orig_ssi.0 + shift, "segment_split_info");

        // All offsets within bounds.
        for (name, off) in [
            ("symoff", new_symtab.0),
            ("stroff", new_symtab.1),
            ("func_starts", new_fs.0),
            ("data_in_code", new_dic.0),
            ("exports_trie", new_et.0),
            ("segment_split_info", new_ssi.0),
        ] {
            assert!(
                off < file_len,
                "{name} offset 0x{off:x} >= file len 0x{file_len:x}"
            );
        }
    }

    #[test]
    fn test_patch_macho_all_lc_types_shifted_arm64() {
        let (data, ctx) = build_macho_all_lcs(0x0100_000C, false);
        let orig_dic = read_linkedit_data_lc(&data, ctx.header_size, LC_DATA_IN_CODE)
            .expect("read_linkedit_data_lc should succeed");
        let orig_et = read_linkedit_data_lc(&data, ctx.header_size, LC_DYLD_EXPORTS_TRIE)
            .expect("read_linkedit_data_lc should succeed");
        let orig_ssi = read_linkedit_data_lc(&data, ctx.header_size, LC_SEGMENT_SPLIT_INFO)
            .expect("read_linkedit_data_lc should succeed");

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");
        let shift = (linkedit.3 - ctx.linkedit_fileoff) as u32;

        let new_dic = read_linkedit_data_lc(&result.data, ctx.header_size, LC_DATA_IN_CODE)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(new_dic.0, orig_dic.0 + shift, "ARM64: data_in_code");

        let new_et = read_linkedit_data_lc(&result.data, ctx.header_size, LC_DYLD_EXPORTS_TRIE)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(new_et.0, orig_et.0 + shift, "ARM64: exports_trie");

        let new_ssi = read_linkedit_data_lc(&result.data, ctx.header_size, LC_SEGMENT_SPLIT_INFO)
            .expect("read_linkedit_data_lc should succeed");
        assert_eq!(new_ssi.0, orig_ssi.0 + shift, "ARM64: segment_split_info");
    }

    // --- Chained fixups integration through patch_macho ---

    #[test]
    fn test_patch_macho_chained_fixups_new_blob_at_eof() {
        let (data, ctx) = build_macho_all_lcs(0x0100_0007, true);

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho with chained fixups should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");
        let fixups = read_linkedit_data_lc(&result.data, ctx.header_size, LC_DYLD_CHAINED_FIXUPS)
            .expect("read_linkedit_data_lc should succeed");

        // New fixups blob must be within LINKEDIT range.
        let linkedit_end = linkedit.3 + linkedit.4;
        assert!(
            fixups.0 as u64 >= linkedit.3,
            "fixups blob (0x{:x}) must start within LINKEDIT (0x{:x})",
            fixups.0,
            linkedit.3
        );
        assert!(
            (fixups.0 + fixups.1) as u64 <= linkedit_end,
            "fixups blob end (0x{:x}) must be within LINKEDIT end (0x{:x})",
            fixups.0 + fixups.1,
            linkedit_end
        );

        // Fixups blob must be different from original offset (it was rebuilt and appended).
        assert_ne!(
            fixups.0, ctx.chained_fixups_dataoff,
            "fixups dataoff should differ from original (data was relocated)"
        );
    }

    // --- x86_64 page alignment ---

    #[test]
    fn test_fixups_blob_reads_are_checked() {
        let (data, ctx) = build_macho_all_lcs(0x0100_0007, true);
        let blob = FixupsBlob::read(&data, &ctx).expect("the fixture's blob is valid");
        assert!(!blob.seg_offsets.is_empty());
        let at = ctx.chained_fixups_dataoff as usize;

        // Each offset in the header, set to something the blob cannot hold.
        for (field, value) in [(4, 0x1000u32), (4, 0xFFFF_FFFF), (8, 0xFFFF), (12, 0xFFFF)] {
            let mut d = data.clone();
            put_u32(&mut d, at + field, value);
            assert!(
                FixupsBlob::read(&d, &ctx).is_err(),
                "header field at +{field} = {value:#x}"
            );
            assert!(rebuild_chained_fixups_add_n_empty_segments(&d, &ctx, 1).is_err());
        }

        // A segment count it cannot hold, and a blob shorter than its header.
        let mut d = data.clone();
        put_u32(&mut d, at + blob.starts_offset, 0xFFFF_FFFF);
        assert!(FixupsBlob::read(&d, &ctx).is_err());
        let mut short = ctx.clone();
        short.chained_fixups_datasize = 12;
        assert!(FixupsBlob::read(&data, &short).is_err());
        assert!(build_chained_fixups_with_shmat(&data, &short, 0x2000, 0x1000, 1).is_err());

        // An import count that does not fit.
        let mut d = data.clone();
        put_u32(&mut d, at + 16, 0x7FFF_FFFF);
        assert!(build_chained_fixups_with_shmat(&d, &ctx, 0x2000, 0x1000, 1).is_err());

        // A library ordinal that the 8 bits of an import cannot hold.
        assert!(build_chained_fixups_with_shmat(&data, &ctx, 0x2000, 0x1000, 300).is_err());
        // The coverage segment below __TEXT cannot be described.
        assert!(build_chained_fixups_with_shmat(&data, &ctx, 0x10, 0x1000, 1).is_err());
        // And the intact blob still rebuilds.
        let (rebuilt, ordinal) =
            build_chained_fixups_with_shmat(&data, &ctx, 0x2_0000_0000, 0x1000, 1)
                .expect("the intact blob");
        assert_eq!(ordinal, blob.imports_count);
        assert!(rebuilt.len() > blob.bytes.len());
    }

    #[test]
    fn test_chained_import_records_follow_their_formats() {
        assert_eq!(chained_import_size(1).unwrap(), 4);
        assert_eq!(chained_import_size(2).unwrap(), 8);
        assert_eq!(chained_import_size(3).unwrap(), 16);
        assert!(chained_import_size(0).is_err());
        assert!(chained_import_size(4).is_err());

        // lib_ordinal:8, weak_import:1, name_offset:23
        let one = chained_import_record(1, 2, 0x10).unwrap();
        assert_eq!(one, ((0x10u32 << 9) | 2).to_le_bytes());
        // The same, then an i32 addend.
        let two = chained_import_record(2, 2, 0x10).unwrap();
        assert_eq!(&two[..4], &one[..]);
        assert_eq!(&two[4..], &0i32.to_le_bytes());
        // lib_ordinal:16, weak_import:1, reserved:15, name_offset:32, then an u64 addend.
        let three = chained_import_record(3, 300, 0x1_0000).unwrap();
        assert_eq!(
            u64::from_le_bytes(three[..8].try_into().unwrap()),
            300 | (0x1_0000u64 << 32)
        );
        assert_eq!(&three[8..], &0u64.to_le_bytes());

        // What a format cannot hold is refused, not truncated.
        assert!(chained_import_record(1, 254, 0).is_err());
        assert!(chained_import_record(2, 1, 1 << 23).is_err());
        assert!(chained_import_record(3, 0xFFF0, 0).is_err());
        assert!(chained_import_record(3, 300, u32::MAX).is_ok());
    }

    #[test]
    fn test_find_lc_insert_offset_keeps_commands_behind_an_unknown_one() {
        let (mut data, ctx) = build_macho_with_linkedit(0x0100_0007);
        // Make the command in front of __LINKEDIT's one unknown: the old walk stopped there.
        let commands = list_load_commands(&data, ctx.header_size, ctx.ncmds, data.len());
        let linkedit = commands
            .iter()
            .position(|c| Some(c.offset as u64) == ctx.linkedit_segment_offset)
            .expect("the fixture has a __LINKEDIT command");
        let victim = commands
            .get(linkedit + 1)
            .or_else(|| commands.get(linkedit.saturating_sub(1)))
            .expect("a neighbouring command");
        put_u32(&mut data, victim.offset, 0);
        let end = ctx.lc_end_offset as usize;

        let (insert_at, shifted_end) = find_lc_insert_offset(&mut data, &ctx, 72).expect("it fits");
        assert_eq!(insert_at as u64, ctx.linkedit_segment_offset.unwrap());
        assert_eq!(shifted_end, end + 72);
        // The command that moved is the __LINKEDIT command, whole.
        assert_eq!(
            &data[insert_at + 72 + 8..insert_at + 72 + 18],
            b"__LINKEDIT"
        );
    }

    #[test]
    fn test_patch_macho_x86_64_page_alignment() {
        let (data, ctx) = build_macho_with_linkedit(0x0100_0007);

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let tr_cov = segs
            .iter()
            .find(|s| s.0 == "__TR_COV")
            .expect("__TR_COV segment must exist");
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        // x86_64 uses 4KB pages.
        assert_eq!(
            tr_cov.1 % 0x1000,
            0,
            "x86_64: TR_COV vmaddr must be 4KB-aligned"
        );
        assert_eq!(
            tr_cov.3 % 0x1000,
            0,
            "x86_64: TR_COV fileoff must be 4KB-aligned"
        );
        assert_eq!(
            linkedit.1 % 0x1000,
            0,
            "x86_64: LINKEDIT vmaddr must be 4KB-aligned"
        );
        assert_eq!(
            linkedit.3 % 0x1000,
            0,
            "x86_64: LINKEDIT fileoff must be 4KB-aligned"
        );
        assert_eq!(
            tr_cov.2 % 0x1000,
            0,
            "x86_64: TR_COV vmsize must be 4KB-aligned"
        );
        assert_eq!(
            linkedit.2 % 0x1000,
            0,
            "x86_64: LINKEDIT vmsize must be 4KB-aligned"
        );
    }

    // --- Structural codesign prerequisites ---

    #[test]
    fn test_patch_macho_linkedit_is_last_segment_x86_64() {
        let (data, ctx) = build_macho_all_lcs(0x0100_0007, false);

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        // LINKEDIT must have the highest vmaddr of all segments.
        for seg in &segs {
            if seg.0 != "__LINKEDIT" {
                assert!(
                    linkedit.1 >= seg.1 + seg.2,
                    "LINKEDIT vmaddr (0x{:x}) must be >= {} vmend (0x{:x})",
                    linkedit.1,
                    seg.0,
                    seg.1 + seg.2
                );
            }
        }

        // LINKEDIT must have the highest file offset.
        for seg in &segs {
            if seg.0 != "__LINKEDIT" {
                assert!(
                    linkedit.3 >= seg.3 + seg.4,
                    "LINKEDIT fileoff (0x{:x}) must be >= {} file end (0x{:x})",
                    linkedit.3,
                    seg.0,
                    seg.3 + seg.4
                );
            }
        }

        // LINKEDIT extends to EOF.
        assert_eq!(
            linkedit.3 + linkedit.4,
            result.data.len() as u64,
            "codesign: LINKEDIT must extend to EOF"
        );
    }

    #[test]
    fn test_patch_macho_linkedit_is_last_segment_arm64() {
        let (data, ctx) = build_macho_all_lcs(0x0100_000C, false);

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        for seg in &segs {
            if seg.0 != "__LINKEDIT" {
                assert!(
                    linkedit.1 >= seg.1 + seg.2,
                    "ARM64: LINKEDIT vmaddr (0x{:x}) must be >= {} vmend (0x{:x})",
                    linkedit.1,
                    seg.0,
                    seg.1 + seg.2
                );
                assert!(
                    linkedit.3 >= seg.3 + seg.4,
                    "ARM64: LINKEDIT fileoff (0x{:x}) must be >= {} file end (0x{:x})",
                    linkedit.3,
                    seg.0,
                    seg.3 + seg.4
                );
            }
        }

        assert_eq!(
            linkedit.3 + linkedit.4,
            result.data.len() as u64,
            "ARM64 codesign: LINKEDIT must extend to EOF"
        );
    }

    // --- Segment contiguity in VM space ---

    #[test]
    fn test_patch_macho_no_vm_gaps_x86_64() {
        let (data, ctx) = build_macho_all_lcs(0x0100_0007, false);

        let block = BasicBlock {
            va: ctx.text.va,
            file_offset: ctx.text.offset,
            displaced_bytes: vec![0x90; 16],
            displaced_len: 5,
            block_id: 0x1234,
        };

        let result = patch_macho(
            &ctx,
            &[block],
            data,
            &default_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let tr_cov = segs
            .iter()
            .find(|s| s.0 == "__TR_COV")
            .expect("__TR_COV segment must exist");
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        // TR_COV vmaddr + vmsize == LINKEDIT vmaddr (contiguous, no gap).
        assert_eq!(
            tr_cov.1 + tr_cov.2,
            linkedit.1,
            "TR_COV and LINKEDIT must be contiguous in VM space"
        );
    }

    #[test]
    fn test_patch_macho_no_vm_gaps_arm64() {
        let (data, ctx) = build_macho_all_lcs(0x0100_000C, false);

        let result = patch_macho(
            &ctx,
            &[],
            data,
            &no_coverage_opts(),
            &MockTrampolineGen,
            &[],
        )
        .expect("patch_macho should succeed");

        let segs = read_segments(&result.data, ctx.header_size);
        let tr_cov = segs
            .iter()
            .find(|s| s.0 == "__TR_COV")
            .expect("__TR_COV segment must exist");
        let linkedit = segs
            .iter()
            .find(|s| s.0 == "__LINKEDIT")
            .expect("__LINKEDIT segment must exist");

        assert_eq!(
            tr_cov.1 + tr_cov.2,
            linkedit.1,
            "ARM64: TR_COV and LINKEDIT must be contiguous in VM space"
        );
    }
}
