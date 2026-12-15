use anyhow::{Context, Result, bail};

use crate::disasm::BasicBlock;
use crate::elf::{AllocEntryKind, ElfContext};
use crate::hook_trampoline::{self, TargetAbi};
use crate::hooks::{self, HookSource, ResolvedHook};
use crate::patcher::{InstrumentationOptions, PatchResult};
use crate::traits::{BinaryContext, Patcher, TrampolineGenerator};
use crate::trampoline::{self, DATA_SIZE};

/// ELF-specific patcher implementing the Patcher trait.
///
/// Contains the full ELF patching implementation: segment layout, trampoline
/// generation, PT_NOTE conversion, entry point redirection, and hook application.
pub struct ElfPatcher {
    tramp_gen: Box<dyn TrampolineGenerator>,
}

impl std::fmt::Debug for ElfPatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElfPatcher")
            .field("tramp_gen", &self.tramp_gen)
            .finish()
    }
}

impl ElfPatcher {
    pub fn new(tramp_gen: Box<dyn TrampolineGenerator>) -> Self {
        Self { tramp_gen }
    }
}

impl Patcher for ElfPatcher {
    fn patch(
        &self,
        ctx: &dyn BinaryContext,
        blocks: &[BasicBlock],
        data: Vec<u8>,
        opts: &InstrumentationOptions,
        hooks: &[ResolvedHook],
    ) -> Result<PatchResult> {
        let elf_ctx = ctx
            .as_any()
            .downcast_ref::<crate::elf_impl::context::ElfBinaryContext>()
            .ok_or_else(|| anyhow::anyhow!("ElfPatcher requires ElfBinaryContext"))?;
        patch(elf_ctx.inner(), blocks, data, opts, &*self.tramp_gen, hooks)
    }
}

/// Align a value up to the given alignment.
fn align_up(val: u64, align: u64) -> u64 {
    // Saturating: a hostile header must lead to an "out of reach" error, not an overflow.
    val.saturating_add(align - 1) & !(align - 1)
}

/// Orchestrate the entire patching process:
/// 1. Compute new segment layout
/// 2. Generate init code + trampolines
/// 3. Patch basic blocks with JMP rel32
/// 4. Convert PT_NOTE → PT_LOAD
/// 5. Redirect entry point
pub fn patch(
    ctx: &ElfContext,
    blocks: &[BasicBlock],
    mut data: Vec<u8>,
    opts: &InstrumentationOptions,
    tramp_gen: &dyn TrampolineGenerator,
    resolved_hooks: &[ResolvedHook],
) -> Result<PatchResult> {
    let enable_forkserver = opts.enable_forkserver;
    let enable_heap_san = opts.enable_heap_san;
    let persistent_addr = opts.persistent_addr;
    let persistent_count = opts.persistent_count;
    let defer = opts.defer;
    let no_coverage = opts.no_coverage;
    if blocks.is_empty() && !no_coverage && resolved_hooks.is_empty() {
        bail!("no basic blocks to instrument");
    }
    // The inline allocator wrappers (--heap-san on a static binary) are x86-64 machine code.
    if enable_heap_san && ctx.e_machine == goblin::elf::header::EM_AARCH64 {
        bail!(
            "--heap-san is not supported for statically linked AArch64 binaries: the inline \
             allocator wrappers it would insert are x86-64 machine code. Link the program \
             dynamically (the sanitiser is then loaded with LD_PRELOAD) or drop --heap-san"
        );
    }

    // AArch64 kernels are built with 4, 16 or 64 KiB pages. The kernel maps a segment at
    // page granularity, so the new segment's address and file offset must agree modulo the
    // largest of them; elsewhere the usual 4 KiB is enough.
    let segment_align: u64 = if ctx.e_machine == goblin::elf::header::EM_AARCH64 {
        0x1_0000
    } else {
        0x1000
    };

    // Compute new segment VA, page-aligned and with a gap.
    let segment_va = align_up(ctx.highest_va_end, segment_align).saturating_add(segment_align);
    crate::addr::check_segment_base(segment_va, ctx.highest_va_end)?;

    // On AArch64 every patched block reaches its trampoline with a `b`, which spans 128 MiB.
    // When all of .text is further than that from the new segment, say so here instead of
    // failing block by block.
    if ctx.e_machine == goblin::elf::header::EM_AARCH64 && !no_coverage && !blocks.is_empty() {
        crate::addr::check_aarch64_branch_reach(
            ctx.text.va.saturating_add(ctx.text.size),
            segment_va,
        )
        .context("cannot place the rewritten code in reach of the original")?;
    }

    // Layout within the new segment:
    // [data area: 16 bytes] [persistent_data: 160 (if enabled)] [init code]
    // [trampoline_0] ... [trampoline_N] [persistent_wrapper (if enabled)] [heap_san]
    let data_va = segment_va;

    // For shared objects, skip persistent/forkserver — those are handled by the harness.
    let persistent_data_va = if !ctx.is_shared_object && persistent_addr.is_some() {
        Some(segment_va + DATA_SIZE)
    } else {
        None
    };

    // Hook data area: N * 8 bytes for handler address slots (library symbol hooks), and
    // behind them the word that tells this object from other rewritten ones (see
    // `PatchResult::hook_identity`).
    let num_hook_data_slots = hooks::count_library_hooks(resolved_hooks);

    let hook_data_va = if persistent_data_va.is_some() {
        segment_va + DATA_SIZE + trampoline::PERSISTENT_DATA_SIZE
    } else {
        segment_va + DATA_SIZE
    };
    let hook_identity_va =
        (num_hook_data_slots > 0).then(|| hook_data_va + (num_hook_data_slots as u64) * 8);
    let hook_data_size = (num_hook_data_slots as u64 + u64::from(hook_identity_va.is_some())) * 8;

    // Toggle area: one byte per hook (aligned up to 8).
    let toggle_area_size = if resolved_hooks.is_empty() {
        0u64
    } else {
        ((resolved_hooks.len() as u64) + 7) & !7
    };
    let toggle_data_va = hook_data_va + hook_data_size;

    // Return-address slot area: 8 bytes per Return mode hook (for saving/restoring RA).
    let return_slot_count = hooks::count_return_hooks(resolved_hooks);
    let return_slot_area_size = (return_slot_count as u64) * 8;
    let return_slot_va = toggle_data_va + toggle_area_size;

    let init_va = return_slot_va + return_slot_area_size;

    // --- Init code + coverage trampolines (skip in no-coverage mode) ---
    let init_code;
    let mut trampolines: Vec<(&BasicBlock, trampoline::Trampoline)> = Vec::new();
    let mut blocks_skipped = 0;
    let mut current_va;

    if no_coverage {
        // No-coverage mode: no SHM init, no coverage trampolines.
        // Segment starts right after the hook data area.
        init_code = trampoline::InitCode {
            va: init_va,
            code: Vec::new(),
            entry_va: init_va,
        };
        current_va = init_va;
    } else {
        // Generate init code first to know its size.
        // Shared objects use a different init code that reads /proc/self/environ
        // instead of walking the ELF entry stack (which is not available in
        // DT_INIT context).
        init_code = if ctx.is_shared_object {
            // Where the map goes is only known when everything else has its place, and the
            // code has the same size wherever that is: this copy is replaced further down.
            tramp_gen
                .generate_so_init_code(init_va, data_va, ctx.dt_init, init_va)
                .context("failed to generate .so init code")?
        } else {
            tramp_gen
                .generate_init_code(
                    init_va,
                    data_va,
                    ctx.entry_point,
                    if defer { false } else { enable_forkserver },
                    persistent_data_va,
                )
                .context("failed to generate init code")?
        };

        let mut trampolines_start_va = init_va + init_code.code.len() as u64;
        // Align trampoline start to 16 bytes for cleanliness.
        trampolines_start_va = align_up(trampolines_start_va, 16);

        // Generate trampolines for each block.
        trampolines.reserve(blocks.len());
        current_va = trampolines_start_va;

        for block in blocks {
            match tramp_gen.generate_trampoline(current_va, data_va, block) {
                Ok(tramp) => {
                    current_va += tramp.code.len() as u64;
                    // Align next trampoline to 8 bytes.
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
    }

    // --- Persistent wrapper (optional, not for .so files) ---
    let is_aarch64 = tramp_gen.branch_instruction_size() == 4;
    let effective_persistent_addr = if ctx.is_shared_object {
        None
    } else {
        persistent_addr
    };
    let persistent_wrapper = if let Some(p_addr) = effective_persistent_addr {
        current_va = align_up(current_va, 16);
        let pd_va =
            persistent_data_va.expect("persistent_data_va required when persistent_addr is set");
        let min_displaced = if is_aarch64 { 4 } else { 5 };
        let (displaced_bytes, displaced_len) =
            crate::disasm::extract_displaced_bytes(&data, ctx, p_addr, min_displaced)
                .context("failed to extract displaced bytes at persistent_addr")?;

        let wrapper = if is_aarch64 {
            #[cfg(feature = "aarch64")]
            {
                crate::arch::aarch64::generate_persistent_wrapper_aarch64(
                    &trampoline::PersistentWrapperParams {
                        wrapper_va: current_va,
                        persistent_data_va: pd_va,
                        data_va,
                        persistent_addr: p_addr,
                        displaced_bytes: &displaced_bytes,
                        displaced_len,
                        persistent_count,
                        include_forkserver: defer,
                    },
                )
                .context("failed to generate AArch64 persistent wrapper")?
            }
            #[cfg(not(feature = "aarch64"))]
            {
                bail!("AArch64 persistent mode requires --features aarch64")
            }
        } else {
            trampoline::generate_persistent_wrapper(&trampoline::PersistentWrapperParams {
                wrapper_va: current_va,
                persistent_data_va: pd_va,
                data_va,
                persistent_addr: p_addr,
                displaced_bytes: &displaced_bytes,
                displaced_len,
                persistent_count,
                include_forkserver: defer,
            })
            .context("failed to generate persistent wrapper")?
        };

        let wrapper_va = current_va;
        current_va += wrapper.code.len() as u64;

        tracing::info!(
            "persistent wrapper: {} bytes at 0x{:x}, target=0x{:x}, displaced={} bytes",
            wrapper.code.len(),
            wrapper_va,
            p_addr,
            displaced_len,
        );

        Some((wrapper, wrapper_va, p_addr, displaced_len))
    } else {
        None
    };

    // --- Heap sanitiser wrappers (optional) ---
    let mut heap_san_intercepted = 0;
    let heap_san_code = if enable_heap_san {
        // Without malloc and free there is nothing to wrap, and a program that was asked to
        // be sanitised is not written without its sanitiser.
        let alloc_syms = crate::elf::allocator_for_heap_san(ctx, &data)?;
        // Align current_va to 16 for wrapper placement.
        current_va = align_up(current_va, 16);
        let hsw = trampoline::generate_heap_san_wrappers(current_va);
        current_va += hsw.total_size;
        tracing::info!(
            "heap san: {} allocator functions found, wrappers at 0x{:x}",
            alloc_syms.count(),
            *hsw.wrappers
                .values()
                .min()
                .expect("wrappers map should not be empty"),
        );
        Some((alloc_syms, hsw))
    } else {
        None
    };

    // --- What changes in the dynamic section ---
    // A shared object's init code runs as its DT_INIT: the entry gets the address of the
    // init code, and a shared object that has no such entry gets one.
    //
    // A file with handlers from a library gets a DT_NEEDED that names the companion
    // library which connects them. The loader then brings the companion in whenever it
    // loads the file: at program start, when a program loads a rewritten plug-in later,
    // and again after the plug-in was unloaded. A DT_NEEDED names its library by an
    // offset into the dynamic string table, which has no room for another name where it
    // is: the table is copied into the new segment with the name at its end, and
    // DT_STRTAB and DT_STRSZ say where it is now.
    let mut dynamic_changes: Vec<(i64, u64)> = Vec::new();
    let mut dynamic_additions: Vec<(i64, u64)> = Vec::new();
    if ctx.is_shared_object && !no_coverage {
        let init = (goblin::elf::dynamic::DT_INIT as i64, init_code.entry_va);
        if ctx.dt_init_offset.is_some() {
            dynamic_changes.push(init);
        } else {
            dynamic_additions.push(init);
        }
    }
    // (address, contents, where the table was)
    let moved_strings: Option<(u64, Vec<u8>, u64)> = match &opts.needed_library {
        Some(name) if num_hook_data_slots > 0 => {
            let old = ctx.dynamic_strings.context(
                "the file has no dynamic string table in which the companion library of \
                 its hooks could be named",
            )?;
            let mut table = usize::try_from(old.file_offset)
                .ok()
                .zip(usize::try_from(old.size).ok())
                .and_then(|(at, size)| data.get(at..at.checked_add(size)?))
                .context("the dynamic string table lies outside the file")?
                .to_vec();
            // A name starts behind the terminator of the one before it.
            if table.last() != Some(&0) {
                table.push(0);
            }
            let name_at = table.len() as u64;
            table.extend_from_slice(name);
            table.push(0);
            // Zeros up to where a moved dynamic section can follow without a gap: a gap
            // would be a stretch of the segment that needs a section of its own.
            let va = current_va;
            while !(va + table.len() as u64).is_multiple_of(8) {
                table.push(0);
            }
            current_va += table.len() as u64;
            dynamic_changes.push((goblin::elf::dynamic::DT_STRTAB as i64, va));
            dynamic_changes.push((goblin::elf::dynamic::DT_STRSZ as i64, table.len() as u64));
            dynamic_additions.push((goblin::elf::dynamic::DT_NEEDED as i64, name_at));
            Some((va, table, old.va))
        }
        _ => None,
    };
    let dynamic_edit = plan_dynamic_edit(
        ctx.dynamic_file_offset.zip(ctx.dynamic_size),
        ctx.pt_dynamic_phdr_offset.is_some(),
        &data,
        &dynamic_changes,
        &dynamic_additions,
        &mut current_va,
    )?;
    if matches!(dynamic_edit, DynamicEdit::Impossible) && moved_strings.is_some() {
        bail!(
            "the file has no dynamic section that could be changed: the companion library \
             that connects the hook handlers cannot be named in it. Use `shellcode` handlers"
        );
    }

    // --- Hook trampolines + shellcode blobs ---
    // (index of a representative hook, number of hooks sharing the trampoline, trampoline)
    let mut hook_trampolines: Vec<(usize, usize, trampoline::Trampoline)> = Vec::new();
    let mut shellcode_blobs: Vec<(u64, Vec<u8>)> = Vec::new(); // (va, bytes)
    let mut return_trampolines: Vec<trampoline::Trampoline> = Vec::new(); // return-hook-only
    let mut hooks_applied = 0usize;

    if !resolved_hooks.is_empty() {
        // First pass: embed shellcode blobs and record their VAs.
        // We need to know shellcode VAs before generating trampolines.
        current_va = align_up(current_va, 16);
        let mut shellcode_va_map: Vec<Option<u64>> = Vec::with_capacity(resolved_hooks.len());
        for hook in resolved_hooks {
            if let HookSource::Shellcode(ref sc) = hook.source {
                let sc_va = current_va;
                shellcode_blobs.push((sc_va, sc.clone()));
                current_va += sc.len() as u64;
                current_va = align_up(current_va, 8);
                shellcode_va_map.push(Some(sc_va));
            } else {
                shellcode_va_map.push(None);
            }
        }

        // Second pass: group hooks by target_va, generate trampolines.
        // Hooks sharing the same VA are chained into a single trampoline.
        current_va = align_up(current_va, 16);
        let is_aarch64 = tramp_gen.branch_instruction_size() == 4;
        let hook_abi = if is_aarch64 {
            TargetAbi::Aarch64
        } else {
            TargetAbi::SysV64
        };

        // Build VA -> [indices] map (preserving declaration order).
        let mut va_groups: std::collections::BTreeMap<u64, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (i, hook) in resolved_hooks.iter().enumerate() {
            va_groups.entry(hook.target_va).or_default().push(i);
        }

        for indices in va_groups.values() {
            if indices.len() == 1 {
                // Single hook — use standard generator.
                let i = indices[0];
                let hook = &resolved_hooks[i];
                let sc_va = shellcode_va_map[i];
                let toggle_va = Some(toggle_data_va + hook.toggle_index as u64);

                if hook.mode == hooks::HookMode::Return {
                    // Return mode: generate entry + return trampoline pair.
                    let entry_va = current_va;
                    // Conservative estimate for entry trampoline size (aligned to 8).
                    let estimated_entry_size = 256u64;
                    let ret_tramp_va = align_up(entry_va + estimated_entry_size, 8);
                    let slot_va = return_slot_va
                        + hook
                            .return_slot_index
                            .expect("Return mode hook must have return_slot_index")
                            as u64
                            * 8;

                    match hook_trampoline::generate_return_hook_trampolines(
                        &hook_trampoline::ReturnHookContext {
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
                            // Verify entry trampoline fits within estimate.
                            if entry_tramp.code.len() as u64 > estimated_entry_size {
                                bail!(
                                    "return hook at 0x{:x}: entry trampoline ({} bytes) exceeds the \
                                     reserved {} bytes",
                                    hook.target_va,
                                    entry_tramp.code.len(),
                                    estimated_entry_size,
                                );
                            }
                            // Entry trampoline used for site patching.
                            hook_trampolines.push((i, 1, entry_tramp));
                            // Return trampoline only written to segment data (not site-patched).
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
                    match hook_trampoline::generate_hook_trampoline(
                        current_va,
                        hook,
                        hook_data_va,
                        sc_va,
                        hook_abi,
                        toggle_va,
                    ) {
                        Ok(tramp) => {
                            current_va += tramp.code.len() as u64;
                            current_va = align_up(current_va, 8);
                            hook_trampolines.push((i, 1, tramp));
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
                // Chained hooks — generate a single trampoline calling all handlers.
                let chain_hooks: Vec<&crate::hooks::ResolvedHook> =
                    indices.iter().map(|&i| &resolved_hooks[i]).collect();
                let chain_sc_vas: Vec<Option<u64>> =
                    indices.iter().map(|&i| shellcode_va_map[i]).collect();
                let chain_toggle_vas: Vec<Option<u64>> = indices
                    .iter()
                    .map(|&i| Some(toggle_data_va + resolved_hooks[i].toggle_index as u64))
                    .collect();
                match hook_trampoline::generate_chained_hook_trampoline(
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
                        // Use first index as representative for site patching.
                        hook_trampolines.push((indices[0], indices.len(), tramp));
                    }
                    Err(e) => {
                        return Err(e).with_context(|| {
                            format!(
                                "chained hooks at 0x{:x}: trampoline generation failed",
                                resolved_hooks[indices[0]].target_va
                            )
                        });
                    }
                }
            }
        }
    }

    // --- Strings that tell afl-fuzz what this binary is ---
    let afl_markers = trampoline::afl_markers(
        !no_coverage,
        effective_persistent_addr.is_some(),
        defer && effective_persistent_addr.is_some(),
    );
    let afl_markers_va = if afl_markers.is_empty() {
        None
    } else {
        let va = current_va;
        current_va += afl_markers.len() as u64;
        Some(va)
    };

    // --- Where the PT_LOAD entry for the new segment goes ---
    let phdr_strategy = choose_phdr_strategy(ctx, data.len() as u64);
    // If the table has to move, its new home is the end of the new segment.
    let relocated_phdr_va = if phdr_strategy == PhdrStrategy::Relocate {
        current_va = align_up(current_va, 8);
        let va = current_va;
        current_va += (u64::from(ctx.e_phnum) + 1) * ctx.phdr_entry_size;
        Some(va)
    } else {
        None
    };

    // --- Where a shared object keeps its coverage map ---
    // Bytes of the segment that hold nothing, as long as the map and aligned like a page.
    // The init code maps the map over them, so that the loader takes the map away with
    // the object when it is unloaded (see `trampoline::generate_so_init_code`). They are
    // part of the file, not zero-filled memory behind it, so that every tool that copies
    // the segment keeps them: code that maps over memory the object does not own would
    // destroy what another mapping holds.
    let init_code = if ctx.is_shared_object && !no_coverage {
        current_va = align_up(current_va, segment_align);
        let map_hole_va = current_va;
        current_va += u64::from(trampoline::COVERAGE_MAP_SIZE);
        let placed = tramp_gen
            .generate_so_init_code(init_va, data_va, ctx.dt_init, map_hole_va)
            .context("failed to generate .so init code")?;
        if placed.code.len() != init_code.code.len() {
            bail!(
                "the init code of a shared object changed its size with the place of the \
                 coverage map ({} bytes, then {})",
                init_code.code.len(),
                placed.code.len()
            );
        }
        placed
    } else {
        init_code
    };

    let segment_end_va = current_va;
    let segment_size = segment_end_va - segment_va;

    // Every patched site must reach the new segment with a 32-bit displacement. Check
    // before generating anything, so a binary with a huge .bss gets a clear error instead
    // of silently truncated jumps.
    {
        let mut lo = ctx.text.va;
        let mut hi = ctx.text.va.saturating_add(ctx.text.size);
        let mut include = |va: u64, len: u64| {
            lo = lo.min(va);
            hi = hi.max(va.saturating_add(len));
        };
        if ctx.entry_point != 0 {
            include(ctx.entry_point, 1);
        }
        for hook in resolved_hooks {
            include(hook.target_va, hook.displaced_len as u64);
        }
        if let Some(p) = effective_persistent_addr {
            include(p, 16);
        }
        crate::addr::check_reach(lo, hi, segment_va, segment_end_va)
            .context("cannot place the rewritten code in reach of the original")?;
    }

    // Build the new segment data.
    let mut segment_data = vec![0u8; segment_size as usize];

    // Data area: 16 bytes (shm_ptr=0, prev_loc=0) — already zeroed.

    // Toggle area: write initial enabled values (1 = enabled, 0 = disabled).
    for hook in resolved_hooks {
        let byte_offset = (toggle_data_va - segment_va) as usize + hook.toggle_index;
        if byte_offset < segment_data.len() {
            segment_data[byte_offset] = if hook.initial_enabled { 1 } else { 0 };
        }
    }

    // Persistent data area (if enabled): initialise first_pass=1
    if let Some(pd_va) = persistent_data_va {
        let pd_offset = (pd_va - segment_va) as usize;
        segment_data[pd_offset + trampoline::PD_FIRST_PASS as usize] = 1;
        // Everything else (child_stopped, active, ...) starts at zero.
    }

    // Init code
    let init_offset = (init_va - segment_va) as usize;
    segment_data[init_offset..init_offset + init_code.code.len()].copy_from_slice(&init_code.code);

    // Trampolines
    for (_, tramp) in &trampolines {
        let offset = (tramp.va - segment_va) as usize;
        segment_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
    }

    // Persistent wrapper
    if let Some((ref wrapper, wrapper_va, _, _)) = persistent_wrapper {
        let offset = (wrapper_va - segment_va) as usize;
        segment_data[offset..offset + wrapper.code.len()].copy_from_slice(&wrapper.code);
    }

    // Relocated .dynamic
    if let DynamicEdit::Moved { va, ref bytes } = dynamic_edit {
        let offset = (va - segment_va) as usize;
        segment_data[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    // The dynamic string table with the name of the companion library
    if let Some((va, ref table, _)) = moved_strings {
        let offset = (va - segment_va) as usize;
        segment_data[offset..offset + table.len()].copy_from_slice(table);
    }

    // Heap san wrappers
    if let Some((_, ref hsw)) = heap_san_code {
        let base = *hsw
            .wrappers
            .values()
            .min()
            .expect("wrappers map should not be empty");
        let offset = (base - segment_va) as usize;
        segment_data[offset..offset + hsw.code.len()].copy_from_slice(&hsw.code);
    }

    // Strings for afl-fuzz
    if let Some(va) = afl_markers_va {
        let offset = (va - segment_va) as usize;
        segment_data[offset..offset + afl_markers.len()].copy_from_slice(&afl_markers);
    }

    // Shellcode blobs
    for (sc_va, sc_bytes) in &shellcode_blobs {
        let offset = (*sc_va - segment_va) as usize;
        segment_data[offset..offset + sc_bytes.len()].copy_from_slice(sc_bytes);
    }

    // Hook trampolines
    for (_, _, tramp) in &hook_trampolines {
        let offset = (tramp.va - segment_va) as usize;
        segment_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
    }

    // Return trampolines (return-hook-specific, not site-patched)
    for tramp in &return_trampolines {
        let offset = (tramp.va - segment_va) as usize;
        segment_data[offset..offset + tramp.code.len()].copy_from_slice(&tramp.code);
    }

    // Patch basic blocks in the original binary with a branch to the trampoline.
    let mut blocks_patched = 0usize;
    for (block, tramp) in &trampolines {
        let file_offset = block.file_offset as usize;

        match tramp_gen.encode_branch(block.va, tramp.va) {
            Ok(branch_bytes) => {
                data[file_offset..file_offset + branch_bytes.len()].copy_from_slice(&branch_bytes);

                // NOP-pad the rest of the displaced window with the architecture's NOP
                // (x86_64: 0x90 per byte; AArch64: an 8-byte ADRP pair leaves one word).
                tramp_gen
                    .pad_after_branch(&mut data[file_offset..file_offset + block.displaced_len]);
                blocks_patched += 1;
            }
            Err(e) => {
                tracing::warn!(
                    "block at 0x{:x}: branch encoding failed: {}, skipping",
                    block.va,
                    e
                );
                blocks_skipped += 1;
            }
        }
    }

    // Patch hook target sites with branch to hook trampolines.
    for (hook_idx, group_size, tramp) in &hook_trampolines {
        let hook = &resolved_hooks[*hook_idx];
        let file_offset = hook.file_offset as usize;

        match tramp_gen.encode_branch(hook.target_va, tramp.va) {
            Ok(branch_bytes) => {
                data[file_offset..file_offset + branch_bytes.len()].copy_from_slice(&branch_bytes);
                // NOP-pad the rest of the displaced window with the architecture's NOP.
                tramp_gen
                    .pad_after_branch(&mut data[file_offset..file_offset + hook.displaced_len]);
                hooks_applied += group_size;
                tracing::info!(
                    "hook: patched 0x{:x} → branch 0x{:x} (mode={:?})",
                    hook.target_va,
                    tramp.va,
                    hook.mode,
                );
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

    // Patch persistent_addr with branch to wrapper.
    if let Some((_, wrapper_va, p_addr, displaced_len)) = persistent_wrapper {
        let text = &ctx.text;
        // The entry must be in .text (the checks in `rewrite` say so with a message; this keeps
        // a direct caller of `patch` from underflowing on a PLT or other address).
        let file_offset = p_addr
            .checked_sub(text.va)
            .and_then(|o| o.checked_add(text.offset))
            .and_then(|o| usize::try_from(o).ok())
            .ok_or_else(|| {
                anyhow::anyhow!("persistent entry at 0x{p_addr:x} is not in the .text section")
            })?;

        if is_aarch64 {
            // ARM64: encode B imm26 (4 bytes)
            match tramp_gen.encode_branch(p_addr, wrapper_va) {
                Ok(branch_bytes) => {
                    data[file_offset..file_offset + branch_bytes.len()]
                        .copy_from_slice(&branch_bytes);
                    // NOP-fill remaining displaced bytes (ARM64 NOP = 0x1F2003D5)
                    for i in (4..displaced_len).step_by(4) {
                        data[file_offset + i..file_offset + i + 4]
                            .copy_from_slice(&[0x1F, 0x20, 0x03, 0xD5]);
                    }
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("persistent entry at 0x{p_addr:x}: cannot branch to its wrapper")
                    });
                }
            }
        } else {
            // x86_64: JMP rel32 (5 bytes)
            let jmp_source = p_addr + 5;
            let rel32 = crate::addr::rel32(jmp_source, wrapper_va)
                .context("persistent entry cannot reach its wrapper")?;
            data[file_offset] = 0xE9;
            data[file_offset + 1..file_offset + 5].copy_from_slice(&rel32.to_le_bytes());
            for i in 5..displaced_len {
                data[file_offset + i] = 0x90; // NOP
            }
        }

        tracing::info!(
            "patched persistent entry at 0x{:x} → branch to 0x{:x}",
            p_addr,
            wrapper_va,
        );
    }

    // Patch allocator entries for heap san.
    if let Some((ref alloc_syms, ref hsw)) = heap_san_code {
        for (name, alloc) in &alloc_syms.entries {
            let wrapper_va = match hsw.wrappers.get(name) {
                Some(&va) => va,
                None => continue,
            };
            let off = alloc.patch_offset as usize;
            match alloc.kind {
                AllocEntryKind::GotPlt => {
                    // Overwrite 8-byte GOT pointer with wrapper VA.
                    if off + 8 <= data.len() {
                        data[off..off + 8].copy_from_slice(&wrapper_va.to_le_bytes());
                        heap_san_intercepted += 1;
                        tracing::info!(
                            "heap san: patched {} GOT at 0x{:x} → 0x{:x}",
                            name,
                            alloc.patch_va,
                            wrapper_va
                        );
                    }
                }
                AllocEntryKind::FuncEntry => {
                    // Overwrite first 5 bytes with JMP rel32 to wrapper.
                    if off + 5 <= data.len() {
                        let rel32 = crate::addr::rel32(alloc.patch_va + 5, wrapper_va)
                            .with_context(|| {
                                format!("heap san: {name} cannot reach its wrapper")
                            })?;
                        data[off] = 0xE9;
                        data[off + 1..off + 5].copy_from_slice(&rel32.to_le_bytes());
                        heap_san_intercepted += 1;
                        tracing::info!(
                            "heap san: patched {} entry at 0x{:x} → 0x{:x}",
                            name,
                            alloc.patch_va,
                            wrapper_va
                        );
                    }
                }
            }
        }
    }

    // Pad file to page boundary before appending new segment.
    // The ELF spec requires p_offset % p_align == p_vaddr % p_align.
    // Since segment_va is page-aligned, p_offset must also be page-aligned.
    let page_aligned_end = align_up(data.len() as u64, segment_align);
    let padding = (page_aligned_end - data.len() as u64) as usize;
    data.extend(std::iter::repeat_n(0u8, padding));
    let file_end = data.len() as u64;

    // The sections that now lie in the new segment: the dynamic section the loader uses,
    // if it was moved, and the dynamic string table with the companion's name.
    let mut moved_sections: Vec<super::sections::Moved> = Vec::new();
    if let Some((va, ref table, old_va)) = moved_strings {
        moved_sections.push(super::sections::Moved::Strings {
            old_va,
            now: super::sections::Span {
                va,
                file_offset: file_end + (va - segment_va),
                size: table.len() as u64,
            },
        });
    }

    // Redirect entry point to our init code (skip in no-coverage mode). A shared object's
    // init code runs as its DT_INIT, which is one of the changes to the dynamic section.
    if !no_coverage && !ctx.is_shared_object {
        let offset = ctx.e_entry_offset as usize;
        data[offset..offset + 8].copy_from_slice(&init_code.entry_va.to_le_bytes());
        tracing::info!("patched e_entry to 0x{:x}", init_code.entry_va);
    }

    match dynamic_edit {
        DynamicEdit::Nothing => {}
        DynamicEdit::InPlace { offset, ref bytes } => {
            data[offset..offset + bytes.len()].copy_from_slice(bytes);
            tracing::info!(
                "dynamic section: {} entries changed, {} added in spare entries",
                dynamic_changes.len(),
                dynamic_additions.len(),
            );
        }
        DynamicEdit::Moved { va, ref bytes } => {
            // The section was copied into the new segment, where it could grow: point
            // PT_DYNAMIC at the copy. (Before the program header table is dealt with
            // below: a table that has to move takes the entry along as it is then.)
            //   +8:  p_offset   +16: p_vaddr   +24: p_paddr   +32: p_filesz   +40: p_memsz
            let off = ctx
                .pt_dynamic_phdr_offset
                .expect("a section is only moved when PT_DYNAMIC was found")
                as usize;
            use crate::binary_patch::PatchSet;
            let new_filesz = bytes.len() as u64;
            let new_file_offset = file_end + (va - segment_va);
            let mut ps = PatchSet::new();
            ps.write_u64(off + 8, new_file_offset, "PT_DYNAMIC p_offset");
            ps.write_u64(off + 16, va, "PT_DYNAMIC p_vaddr");
            ps.write_u64(off + 24, va, "PT_DYNAMIC p_paddr");
            ps.write_u64(off + 32, new_filesz, "PT_DYNAMIC p_filesz");
            ps.write_u64(off + 40, new_filesz, "PT_DYNAMIC p_memsz");
            ps.apply(&mut data)
                .context("the PT_DYNAMIC program header cannot be updated")?;
            moved_sections.push(super::sections::Moved::Dynamic(super::sections::Span {
                va,
                file_offset: new_file_offset,
                size: new_filesz,
            }));
            tracing::info!(
                "no spare entry in the dynamic section: moved it to VA=0x{va:x}, \
                 offset=0x{new_file_offset:x} ({new_filesz} bytes), {} entries changed, {} added",
                dynamic_changes.len(),
                dynamic_additions.len(),
            );
        }
        DynamicEdit::Impossible => {
            tracing::warn!(
                "the dynamic section cannot be changed ({} spare entries, and no section \
                 that could be moved): the coverage init code of this shared object will \
                 not run",
                ctx.dt_null_count.saturating_sub(1),
            );
        }
    }

    // Add a PT_LOAD program header for our new segment. See `choose_phdr_strategy`.
    match phdr_strategy {
        PhdrStrategy::Convert(ref entry) => {
            patch_phdr_note_to_load(
                &mut data,
                entry.phdr_offset,
                segment_va,
                file_end,
                segment_size,
            )?;
            if keep_loads_in_order(&mut data, ctx, entry.phdr_index)? {
                tracing::info!(
                    "the program header entry that was reused stood in front of other \
                     loadable segments: moved the entry of the new segment behind them"
                );
            }
        }
        PhdrStrategy::MergeLoads(ref pair) => {
            describe_two_loads_with_one_entry(&mut data, pair)?;
            // The entry of the second segment is free now. The new segment is written
            // over it and put behind the loadable segments that follow: they move up by
            // one, and the table is as long as it was.
            let (first, freed) = (pair.phdr_index, pair.phdr_index + 1);
            patch_phdr_note_to_load(
                &mut data,
                pair.phdr_offset.saturating_add(ctx.phdr_entry_size),
                segment_va,
                file_end,
                segment_size,
            )?;
            keep_loads_in_order(&mut data, ctx, freed)?;
            tracing::info!(
                "no program header entry is spare, and no note entry without a build ID: \
                 entry {first} describes the segments of entries {first} and {freed} now \
                 (flags 0x{:x}, 0x{:x} bytes), and the new segment has the entry this frees",
                pair.flags,
                pair.size,
            );
        }
        PhdrStrategy::AppendInPlace => {
            let new_phdr_offset = ctx.e_phoff + (ctx.e_phnum as u64) * ctx.phdr_entry_size;
            patch_phdr_note_to_load(
                &mut data,
                new_phdr_offset,
                segment_va,
                file_end,
                segment_size,
            )?;
            let new_phnum = one_more_entry(ctx.e_phnum, ctx.phdr_entry_size)?;
            // e_phnum is at offset 56 of the ELF64 header.
            data[56..58].copy_from_slice(&new_phnum.to_le_bytes());
            // The table has to lie in the contents of the segment that holds it, and not
            // only in the page that is mapped with them, where the room reaches (see
            // `room_for_the_table`). The kernel and glibc go by the page. The loader of
            // musl takes a library whose table reaches behind the contents of its segment
            // for one without a table, and a tool that copies a file segment by segment
            // leaves the entry behind. The segment has no zero-filled memory behind its
            // contents, or the room would have ended with them: both sizes grow alike.
            let new_end = new_phdr_offset + ctx.phdr_entry_size;
            if let Some((holder, size)) = ctx
                .phdr_holder
                .and_then(|holder| Some((holder, holder.grown_to(new_end)?)))
            {
                use crate::binary_patch::PatchSet;
                let at = holder.entry_offset as usize;
                let mut ps = PatchSet::new();
                ps.write_u64(at + 32, size, "p_filesz of the segment of the table");
                ps.write_u64(at + 40, size, "p_memsz of the segment of the table");
                ps.apply(&mut data)
                    .context("the segment that holds the program header table cannot grow")?;
                tracing::info!(
                    "the segment that holds the program header table grew from 0x{:x} to \
                     0x{size:x} bytes, over the appended entry",
                    holder.file_size,
                );
            }
            // PT_PHDR describes the table, which just grew by one entry.
            if let Some(off) = ctx.pt_phdr_offset {
                let off = off as usize;
                let size = u64::from(new_phnum) * ctx.phdr_entry_size;
                data[off + 32..off + 40].copy_from_slice(&size.to_le_bytes());
                data[off + 40..off + 48].copy_from_slice(&size.to_le_bytes());
            }
            tracing::info!(
                "appended a PT_LOAD program header in unused space (e_phnum {} → {})",
                ctx.e_phnum,
                new_phnum
            );
        }
        PhdrStrategy::Relocate => {
            let table_va = relocated_phdr_va.expect("reserved when relocating");
            relocate_phdr_table(
                &mut data,
                &mut segment_data,
                ctx,
                table_va,
                segment_va,
                file_end,
                segment_size,
            )?;
        }
    }

    // Append the new segment data to the file.
    data.extend_from_slice(&segment_data);

    // Declare the alignment the segment's address and file offset were chosen for.
    if segment_align != 0x1000 {
        set_added_segment_align(&mut data, segment_align);
    }

    // A file marked as compatible with branch tracking or shadow stacks is run with them
    // switched on. The rewritten file is not compatible: see `FeatureMarks`.
    let marks = match ctx.e_machine {
        goblin::elf::header::EM_AARCH64 => Some((AARCH64_BTI_GCS, "BTI/GCS")),
        goblin::elf::header::EM_X86_64 => Some((X86_CET, "IBT/SHSTK")),
        _ => None,
    };
    if let Some((marks, names)) = marks {
        let cleared = strip_feature_marks(&mut data, marks);
        if cleared > 0 {
            tracing::info!(
                "cleared {names} from {cleared} GNU property note(s): the rewritten code does \
                 not run under them"
            );
        }
    }

    // Tools that copy a file section by section (strip, objcopy of GNU binutils) only keep
    // what a section describes: give the new segment a section header.
    let described = super::sections::describe_new_segment(
        &mut data,
        super::sections::Span {
            va: segment_va,
            file_offset: file_end,
            size: segment_size,
        },
        &moved_sections,
    );
    if described == 0 {
        tracing::info!(
            "the file has no section header table that can be extended: its new segment has \
             no section, and strip or objcopy would not copy it"
        );
    }

    // Only blocks whose site was actually patched count as instrumented.
    let blocks_instrumented = blocks_patched;

    tracing::info!(
        "patched {} blocks, new segment at 0x{:x} ({} bytes){}",
        blocks_instrumented,
        segment_va,
        segment_size,
        if heap_san_intercepted > 0 {
            format!(", heap san: {} functions intercepted", heap_san_intercepted)
        } else {
            String::new()
        },
    );

    // The identity of this object for the companion of its hooks: a value that depends on
    // every byte of the output, stored in the output. Two rewrites give the same value only
    // when they give the same file, and then the same handlers belong in both.
    let hook_identity = match hook_identity_va {
        Some(va) => {
            let value = image_fingerprint(&data);
            let at = usize::try_from(file_end + (va - segment_va))
                .ok()
                .filter(|at| at.checked_add(8).is_some_and(|end| end <= data.len()))
                .context("the identity word of the hooked object lies outside the file")?;
            data[at..at + 8].copy_from_slice(&value.to_le_bytes());
            Some((va, value))
        }
        None => None,
    };

    // `hook_data_va` and `toggle_data_va` are the layout values computed at the top; with
    // persistent mode on they sit after the persistent data area.
    Ok(PatchResult {
        data,
        blocks_instrumented,
        blocks_skipped,
        segment_va,
        segment_size,
        heap_san_intercepted,
        hooks_applied,
        hook_data_va,
        toggle_data_va,
        hook_identity,
    })
}

/// A 64-bit value that depends on every byte of `image` (FNV-1a), and is never 0: the word
/// it is stored in is 0 in a file that has none.
fn image_fingerprint(image: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in image {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash.max(1)
}

/// How the dynamic section gets its new contents.
#[derive(Debug, PartialEq, Eq)]
enum DynamicEdit {
    /// Nothing changes.
    Nothing,
    /// Where it is: `bytes` (the entries, and behind added ones a terminator) at this file
    /// offset. What lies behind them in the section were spare entries, and still is.
    InPlace { offset: usize, bytes: Vec<u8> },
    /// In a copy of the section in the new segment, at this address.
    Moved { va: u64, bytes: Vec<u8> },
    /// The file has no dynamic section that could be changed or moved.
    Impossible,
}

/// Work out the new contents of the dynamic section of `data` (`section`: its file offset
/// and size): the entries it has, those named in `changes` (tag, new value) with their new
/// values, then `additions`. Room for a moved copy is reserved at `current_va`.
///
/// Linkers leave spare entries behind the terminator (GNU ld four by default, lld none).
/// When the additions fit into them, the section stays where it is. Otherwise it is copied
/// into the new segment, where it can grow; `PT_DYNAMIC` is what the loader finds it by,
/// and a file without one (`movable` false) keeps its section where it is.
fn plan_dynamic_edit(
    section: Option<(u64, u64)>,
    movable: bool,
    data: &[u8],
    changes: &[(i64, u64)],
    additions: &[(i64, u64)],
    current_va: &mut u64,
) -> Result<DynamicEdit> {
    if changes.is_empty() && additions.is_empty() {
        return Ok(DynamicEdit::Nothing);
    }
    let Some((offset, size)) = section else {
        return Ok(DynamicEdit::Impossible);
    };
    let offset = usize::try_from(offset).unwrap_or(usize::MAX);
    let size = usize::try_from(size).unwrap_or(usize::MAX);
    let Some(section) = offset
        .checked_add(size)
        .map(|end| end.min(data.len()))
        .and_then(|end| data.get(offset..end))
    else {
        bail!(
            ".dynamic section (offset 0x{offset:x}, size {size}) lies outside the file ({} bytes)",
            data.len()
        );
    };
    let (entries, _) = section.as_chunks::<16>();
    // The entries in front of the terminator. A section that has none inside it (GNU ld
    // with --spare-dynamic-tags=0 writes such a one, and the loader reads on into what
    // follows) is taken as full.
    let used = entries
        .iter()
        .position(|entry| entry[..8] == [0u8; 8])
        .unwrap_or(entries.len());

    let mut bytes = Vec::with_capacity((used + additions.len() + 1) * 16);
    let mut changed = vec![false; changes.len()];
    for entry in &entries[..used] {
        let tag = i64::from_le_bytes(entry[..8].try_into().expect("8 bytes"));
        bytes.extend_from_slice(&entry[..8]);
        match changes.iter().position(|(t, _)| *t == tag) {
            Some(which) => {
                changed[which] = true;
                bytes.extend_from_slice(&changes[which].1.to_le_bytes());
            }
            None => bytes.extend_from_slice(&entry[8..]),
        }
    }
    if let Some(missing) = changed.iter().position(|done| !done) {
        bail!(
            "the dynamic section has no entry with tag {} to change",
            changes[missing].0
        );
    }
    tracing::debug!(
        "dynamic section: {used} of {} entries used, {} to change, {} to add",
        entries.len(),
        changes.len(),
        additions.len(),
    );
    // Values change where they are, and the end of the section stays what it is.
    if additions.is_empty() {
        return Ok(DynamicEdit::InPlace { offset, bytes });
    }
    for (tag, value) in additions {
        bytes.extend_from_slice(&tag.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(&[0u8; 16]);

    // In place when every entry that an addition or the new terminator goes over is a
    // DT_NULL: the old terminator and spare entries. Something else behind the terminator
    // is not ours to overwrite, and would become part of the section if only the
    // terminator in front of it were replaced.
    let spare = entries
        .get(used..used + additions.len() + 1)
        .is_some_and(|over| over.iter().all(|entry| entry[..8] == [0u8; 8]));
    if spare {
        return Ok(DynamicEdit::InPlace { offset, bytes });
    }
    // The loader finds a moved section through PT_DYNAMIC.
    if !movable {
        return Ok(DynamicEdit::Impossible);
    }
    *current_va = align_up(*current_va, 8);
    let va = *current_va;
    *current_va += bytes.len() as u64;
    Ok(DynamicEdit::Moved { va, bytes })
}

/// How the program header entry for the new segment is obtained.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PhdrStrategy {
    /// Repurpose an entry: a `PT_NOTE`, a `PT_GNU_PROPERTY` or a `PT_NULL` entry.
    Convert(crate::elf::NoteSegment),
    /// Describe two loadable segments with one entry, and use the entry that this frees.
    MergeLoads(crate::elf::MergeableLoads),
    /// Add an entry after the table, in bytes that nothing else uses.
    AppendInPlace,
    /// Copy the table to the end of the new segment, with the new entry, and point the
    /// ELF header (and `PT_PHDR`) at it.
    Relocate,
}

/// Pick the least intrusive way to get a program header entry.
///
/// 1. A `PT_NOTE` entry that costs nothing: one whose notes another entry describes as
///    well, or one without a build ID (see `find_note_segment` in `elf.rs`).
/// 2. A spare entry, `PT_GNU_PROPERTY` or `PT_NULL`, which costs nothing either.
/// 3. An entry behind the table, where the bytes there are provably unused. That costs
///    nothing as well, and few files have the room: in a typical dynamic executable
///    `.interp` starts right after the table, and growing the table would overwrite it.
/// 4. The entry that is left over when one entry describes two loadable segments that lie
///    next to each other. Every note is still found through the program headers, and
///    every byte is loaded where it was. The two segments are allowed the same from then
///    on: the headers of the file, say, may be run like the code behind them.
/// 5. The first `PT_NOTE` entry, when each one holds a build ID. A program that looks its
///    own build ID up does not find it then.
/// 6. Without a note entry, the table moves into the new segment (an output that needs
///    Linux 5.18, and that GNU strip breaks).
fn choose_phdr_strategy(ctx: &ElfContext, file_len: u64) -> PhdrStrategy {
    if let Some(note) = &ctx.note_segment
        && !ctx.note_holds_build_id
    {
        return PhdrStrategy::Convert(note.clone());
    }
    if let Some(spare) = &ctx.spare_phdr {
        return PhdrStrategy::Convert(spare.clone());
    }
    if room_behind_the_table(ctx, file_len) {
        return PhdrStrategy::AppendInPlace;
    }
    if let Some(pair) = &ctx.mergeable_loads {
        return PhdrStrategy::MergeLoads(pair.clone());
    }
    match &ctx.note_segment {
        Some(note) => PhdrStrategy::Convert(note.clone()),
        None => PhdrStrategy::Relocate,
    }
}

/// Whether the table can grow by one entry where it is: the bytes behind it are provably
/// unused (without section headers nothing is known about them), and a loader has them
/// in memory next to the table (see `room_for_the_table` in `elf.rs`).
fn room_behind_the_table(ctx: &ElfContext, file_len: u64) -> bool {
    let table_end = ctx
        .e_phoff
        .saturating_add(u64::from(ctx.e_phnum) * ctx.phdr_entry_size);
    let new_end = table_end.saturating_add(ctx.phdr_entry_size);
    one_more_entry(ctx.e_phnum, ctx.phdr_entry_size).is_ok()
        && !ctx.occupied_file_ranges.is_empty()
        && new_end <= file_len
        && ctx
            .phdr_room_end
            .is_some_and(|room_end| new_end <= room_end)
        && !ctx
            .occupied_file_ranges
            .iter()
            .any(|&(start, end)| start < new_end && table_end < end)
}

/// The number of entries of a table that has one more than `count`, each of `entry_size`
/// bytes. The header of the file has sixteen bits for it, and 0xffff is no number of
/// entries there (`PN_XNUM`: the number is to be read elsewhere, which Linux does not do
/// for a program). A table of 0xfffe entries cannot grow.
///
/// Nor can one grow out of what Linux starts (`load_elf_phdrs` in `fs/binfmt_elf.c`; the
/// file "cannot be executed", `ENOEXEC`). No version starts a program, or goes by the
/// interpreter of one, whose table is longer than 64 KiB: 1170 entries of 56 bytes. And
/// up to Linux 6.16 the table has to fit into one page: 73 entries where pages have
/// 4 KiB, the smallest there are. A table that is longer than that already is the table
/// of no program that such a kernel starts (a library can have one: the dynamic loaders
/// set no such limit), and grows as before.
fn one_more_entry(count: u16, entry_size: u64) -> Result<u16> {
    // (the longest table in bytes, and who does not start a program with a longer one)
    const LIMITS: [(u64, &str); 2] = [
        (4096, "a page of 4096 bytes, and Linux up to 6.16"),
        (65536, "65536 bytes, and Linux"),
    ];
    let more = match count.checked_add(1) {
        Some(more) if more != u16::MAX => more,
        _ => bail!(
            "the program header table has {count} entries, none of which is spare, and \
             cannot take one more"
        ),
    };
    let length = |entries: u16| u64::from(entries).saturating_mul(entry_size);
    if let Some((_, who)) = LIMITS
        .iter()
        .find(|&&(limit, _)| length(count) <= limit && length(more) > limit)
    {
        bail!(
            "the program header table has {count} entries, none of which is spare, and \
             cannot take one more: with {more} it would be longer than {who} does not \
             start a program whose table is"
        );
    }
    Ok(more)
}

/// Where the program header entry of the new segment of this file comes from, in words
/// for the log, and whether the file loses something by it that a user should hear of.
pub(crate) fn phdr_entry_source(ctx: &ElfContext, file_len: u64) -> (&'static str, bool) {
    match choose_phdr_strategy(ctx, file_len) {
        PhdrStrategy::Convert(entry) if ctx.spare_phdr.as_ref() == Some(&entry) => {
            ("a spare entry of the table", false)
        }
        PhdrStrategy::Convert(_) if ctx.note_holds_build_id => (
            "the note entry of the build ID. The table has no other entry to give, no room \
             behind it and no two segments that can share an entry: a program that looks \
             its own build ID up will not find it (`file`, `readelf` and a debugger still do)",
            true,
        ),
        PhdrStrategy::Convert(_) => ("a note entry that nothing misses", false),
        PhdrStrategy::AppendInPlace => ("an entry appended to the table, in unused bytes", false),
        PhdrStrategy::MergeLoads(_) => (
            "the entry of a loadable segment, which shares the entry of the one in front",
            false,
        ),
        // The patcher warns when it moves the table.
        PhdrStrategy::Relocate => (
            "an entry of a table that is moved into the new segment",
            false,
        ),
    }
}

/// Put the entry of the new segment, which was written over entry `index` of the program
/// header table, behind the last other `PT_LOAD` entry. Returns whether it had to move.
///
/// The new segment lies above every other one, and the loadable segments of a file have
/// to stand in the table in the order of their addresses. The loader of glibc sizes the
/// mapping of a library from the first and the last of them (a library whose highest
/// segment stands first is refused: "failed to map segment from shared object"), and so
/// did Linux before 5.18 for a position-independent program. Most linkers write the
/// `PT_NOTE` entries behind the loadable segments, where turning one into the new segment
/// keeps the order. Go's linker writes its note entry in front of them, and so may others.
fn keep_loads_in_order(data: &mut [u8], ctx: &ElfContext, index: usize) -> Result<bool> {
    let entry = ctx.phdr_entry_size as usize;
    let count = usize::from(ctx.e_phnum);
    let table = usize::try_from(ctx.e_phoff).ok().and_then(|start| {
        let len = count.checked_mul(entry)?;
        data.get_mut(start..start.checked_add(len)?)
    });
    match table {
        Some(table) if entry >= 4 && index < count => {
            Ok(move_behind_last_load(table, entry, index))
        }
        _ => bail!("program header entry {index} is not in the table of the file"),
    }
}

/// [`keep_loads_in_order`] on the `table` itself, whose entries are `entry` bytes each.
///
/// The entries between the two places move up by one: their order among themselves, which
/// is all that matters for them, stays as it was. Nothing refers to an entry by its place.
fn move_behind_last_load(table: &mut [u8], entry: usize, index: usize) -> bool {
    const PT_LOAD: u32 = 1;
    let is_load = |i: usize| table[i * entry..i * entry + 4] == PT_LOAD.to_le_bytes();
    let last_load = (0..table.len() / entry)
        .rev()
        .find(|&i| i != index && is_load(i));
    match last_load {
        Some(last) if last > index => {
            table[index * entry..(last + 1) * entry].rotate_left(entry);
            true
        }
        _ => false,
    }
}

/// Make the entry of the first of two loadable segments describe both (see
/// [`crate::elf::MergeableLoads`]): it keeps its file offset and its address, reaches to
/// the end of the second segment and allows what either was allowed. Nothing needs the
/// entry of the second segment afterwards.
///
///   +4: p_flags   +32: p_filesz   +40: p_memsz   +48: p_align
fn describe_two_loads_with_one_entry(
    data: &mut [u8],
    pair: &crate::elf::MergeableLoads,
) -> Result<()> {
    use crate::binary_patch::PatchSet;
    let off = usize::try_from(pair.phdr_offset)
        .ok()
        .filter(|off| off.checked_add(56).is_some_and(|end| end <= data.len()))
        .with_context(|| {
            format!(
                "program header entry {} is not in the file",
                pair.phdr_index
            )
        })?;
    let mut ps = PatchSet::new();
    ps.write_u32(off + 4, pair.flags, "p_flags of two segments");
    ps.write_u64(off + 32, pair.size, "p_filesz of two segments");
    ps.write_u64(off + 40, pair.size, "p_memsz of two segments");
    ps.write_u64(off + 48, pair.align, "p_align of two segments");
    ps.apply(data)
        .context("one program header entry cannot be made to describe two segments")
}

/// Move the program header table into the new segment (at `table_va`, near its end), add
/// the `PT_LOAD` entry for the segment itself, and update `e_phoff`, `e_phnum` and
/// `PT_PHDR`. The kernel finds the table through the segment that contains `e_phoff`.
fn relocate_phdr_table(
    data: &mut [u8],
    segment_data: &mut [u8],
    ctx: &ElfContext,
    table_va: u64,
    segment_va: u64,
    segment_file_offset: u64,
    segment_size: u64,
) -> Result<()> {
    let new_count = one_more_entry(ctx.e_phnum, ctx.phdr_entry_size)?;
    let count = ctx.e_phnum as usize;
    let entry = ctx.phdr_entry_size as usize;
    let old_start = ctx.e_phoff as usize;
    let Some(old_table) = old_start
        .checked_add(count * entry)
        .and_then(|end| data.get(old_start..end))
    else {
        bail!("the program header table lies outside the file");
    };

    let in_segment = (table_va - segment_va) as usize;
    let new_len = (count + 1) * entry;
    let Some(dest) = segment_data.get_mut(in_segment..in_segment + new_len) else {
        bail!("no room reserved for the relocated program header table");
    };
    dest[..count * entry].copy_from_slice(old_table);

    // The new PT_LOAD entry goes last.
    patch_phdr_note_to_load(
        dest,
        (count * entry) as u64,
        segment_va,
        segment_file_offset,
        segment_size,
    )?;

    // PT_PHDR must describe the table where it now lives.
    let table_file_offset = segment_file_offset + in_segment as u64;
    if let Some(old_off) = ctx.pt_phdr_offset {
        let off = (old_off - ctx.e_phoff) as usize;
        let table_size = new_len as u64;
        dest[off + 8..off + 16].copy_from_slice(&table_file_offset.to_le_bytes());
        dest[off + 16..off + 24].copy_from_slice(&table_va.to_le_bytes());
        dest[off + 24..off + 32].copy_from_slice(&table_va.to_le_bytes());
        dest[off + 32..off + 40].copy_from_slice(&table_size.to_le_bytes());
        dest[off + 40..off + 48].copy_from_slice(&table_size.to_le_bytes());
    }

    // ELF header: e_phoff at 0x20, e_phnum at 0x38.
    data[0x20..0x28].copy_from_slice(&table_file_offset.to_le_bytes());
    data[0x38..0x3a].copy_from_slice(&new_count.to_le_bytes());
    tracing::warn!(
        "no spare program header entry and no free space after the table: moved it to \
         0x{table_va:x} (e_phnum {count} → {new_count}). The output needs Linux 5.18 or \
         later to run."
    );
    Ok(())
}

/// Set `p_align` of the program header entry truant added (the `PT_LOAD` whose `p_paddr`
/// holds [`crate::elf::TRUANT_SEGMENT_PADDR`]) to `align`. The table is found through the
/// ELF header of `data`, so this works wherever the entry ended up, including a table that
/// was moved into the new segment.
fn set_added_segment_align(data: &mut [u8], align: u64) {
    const PT_LOAD: u32 = 1;
    let read_u64 = |d: &[u8], at: usize| -> Option<u64> {
        Some(u64::from_le_bytes(
            d.get(at..at.checked_add(8)?)?.try_into().ok()?,
        ))
    };
    let read_u16 = |d: &[u8], at: usize| -> Option<u16> {
        Some(u16::from_le_bytes(
            d.get(at..at.checked_add(2)?)?.try_into().ok()?,
        ))
    };
    let (Some(phoff), Some(entsize), Some(count)) = (
        read_u64(data, 0x20).and_then(|v| usize::try_from(v).ok()),
        read_u16(data, 0x36),
        read_u16(data, 0x38),
    ) else {
        return;
    };
    for i in 0..usize::from(count) {
        let Some(at) = i
            .checked_mul(usize::from(entsize))
            .and_then(|o| o.checked_add(phoff))
        else {
            return;
        };
        let is_ours = data
            .get(at..at.saturating_add(4))
            .is_some_and(|t| t == PT_LOAD.to_le_bytes())
            && read_u64(data, at + 24) == Some(crate::elf::TRUANT_SEGMENT_PADDR);
        if is_ours && let Some(field) = data.get_mut(at + 48..at + 56) {
            field.copy_from_slice(&align.to_le_bytes());
            return;
        }
    }
}

/// A feature word in a GNU property note, and the bits in it that the rewritten file must
/// not carry: each asks the loader for a control-flow protection the rewritten code cannot
/// run under. Unmarking the file makes the loader leave the protection off.
#[derive(Clone, Copy)]
struct FeatureMarks {
    /// The property type (`pr_type`).
    property: u32,
    /// The bits to clear in the property's first word.
    bits: u32,
}

/// x86-64: IBT (bit 0) and SHSTK (bit 1) of `GNU_PROPERTY_X86_FEATURE_1_AND`.
///
/// Trampolines return into original code by hand-built control flow (a displaced `call`
/// becomes `call .L; add [rsp], delta; jmp target`, see `x86_reloc`), which a shadow stack
/// rejects, and patched entry points begin with a `jmp` rather than `endbr64`, which branch
/// tracking rejects.
const X86_CET: FeatureMarks = FeatureMarks {
    property: 0xc000_0002,
    bits: 0b11,
};

/// AArch64: BTI (bit 0) and GCS (bit 2) of `GNU_PROPERTY_AARCH64_FEATURE_1_AND`.
///
/// * BTI: a patched instruction is a `b` to the trampoline. Where it replaces the `bti`
///   landing pad of a function or of a jump-table target, an indirect branch arrives on an
///   instruction that is no landing pad, which is fatal in a guarded page.
/// * GCS (the guarded control stack, a shadow stack): a displaced `bl` or `blr` becomes
///   "load the original return address into x30, then branch", and a return hook swaps the
///   return address. Neither pushes the address the callee's `ret` is checked against.
///
/// PAC (bit 1) stays: it only records how the code was compiled, nothing is switched on for it.
const AARCH64_BTI_GCS: FeatureMarks = FeatureMarks {
    property: 0xc000_0000,
    bits: 0b101,
};

/// Clear `marks` in every matching property found in `notes` (the bytes of a note segment
/// or section). Returns how many properties were changed.
fn clear_feature_bits(notes: &mut [u8], marks: FeatureMarks) -> usize {
    const NT_GNU_PROPERTY_TYPE_0: u32 = 5;
    let read_u32 =
        |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"));
    let mut changed = 0;
    let mut pos = 0;
    // Notes are 4-byte aligned; scan every candidate header position.
    while pos + 16 <= notes.len() {
        let namesz = read_u32(notes, pos);
        let descsz = read_u32(notes, pos + 4) as usize;
        let ntype = read_u32(notes, pos + 8);
        if namesz == 4 && ntype == NT_GNU_PROPERTY_TYPE_0 && notes[pos + 12..pos + 16] == *b"GNU\0"
        {
            let desc_start = pos + 16;
            let desc_end = desc_start.saturating_add(descsz).min(notes.len());
            let mut pp = desc_start;
            while pp + 8 <= desc_end {
                let pr_type = read_u32(notes, pp);
                let pr_datasz = read_u32(notes, pp + 4) as usize;
                if pr_type == marks.property && pr_datasz >= 4 && pp + 12 <= desc_end {
                    let flags = read_u32(notes, pp + 8);
                    let cleared = flags & !marks.bits;
                    if cleared != flags {
                        notes[pp + 8..pp + 12].copy_from_slice(&cleared.to_le_bytes());
                        changed += 1;
                    }
                }
                // Properties are padded to 8 bytes in ELF64 notes.
                pp = pp.saturating_add(8 + (pr_datasz.saturating_add(7) & !7));
            }
            pos = desc_end.max(pos + 4);
        } else {
            pos += 4;
        }
    }
    changed
}

/// Clear `marks` from every GNU property note of an ELF image: the note segments, which is
/// where the loader reads them, and the `.note.gnu.property` section. Returns how many
/// properties were changed.
fn strip_feature_marks(data: &mut [u8], marks: FeatureMarks) -> usize {
    const PT_GNU_PROPERTY: u32 = 0x6474_e553;
    let ranges: Vec<(usize, usize)> = match goblin::elf::Elf::parse(data) {
        Ok(elf) => {
            let mut ranges = Vec::new();
            for ph in &elf.program_headers {
                if ph.p_type == PT_GNU_PROPERTY || ph.p_type == goblin::elf::program_header::PT_NOTE
                {
                    ranges.push((ph.p_offset as usize, ph.p_filesz as usize));
                }
            }
            for sh in &elf.section_headers {
                if elf.shdr_strtab.get_at(sh.sh_name) == Some(".note.gnu.property") {
                    ranges.push((sh.sh_offset as usize, sh.sh_size as usize));
                }
            }
            ranges
        }
        Err(e) => {
            tracing::warn!("could not re-parse ELF to clear its GNU property marks: {e}");
            return 0;
        }
    };

    let mut cleared = 0;
    for (start, len) in ranges {
        let Some(end) = start.checked_add(len) else {
            continue;
        };
        if end <= data.len() {
            cleared += clear_feature_bits(&mut data[start..end], marks);
        }
    }
    cleared
}

/// Overwrite a PT_NOTE program header entry to become PT_LOAD (for the tests in `lib.rs` that
/// assemble an x86-64 output file by hand).
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn patch_phdr_note_to_load_test(
    data: &mut [u8],
    phdr_offset: u64,
    segment_va: u64,
    file_offset: u64,
    segment_size: u64,
) -> Result<()> {
    patch_phdr_note_to_load(data, phdr_offset, segment_va, file_offset, segment_size)
}

/// Overwrite a PT_NOTE program header entry to become PT_LOAD.
///
/// ELF64 Phdr layout (56 bytes):
///   p_type   (4 bytes, offset 0)
///   p_flags  (4 bytes, offset 4)
///   p_offset (8 bytes, offset 8)
///   p_vaddr  (8 bytes, offset 16)
///   p_paddr  (8 bytes, offset 24)
///   p_filesz (8 bytes, offset 32)
///   p_memsz  (8 bytes, offset 40)
///   p_align  (8 bytes, offset 48)
fn patch_phdr_note_to_load(
    data: &mut [u8],
    phdr_offset: u64,
    segment_va: u64,
    file_offset: u64,
    segment_size: u64,
) -> Result<()> {
    let off = phdr_offset as usize;

    if off + 56 > data.len() {
        bail!(
            "PT_NOTE phdr offset 0x{:x} extends beyond file",
            phdr_offset
        );
    }

    use crate::binary_patch::PatchSet;
    let mut ps = PatchSet::new();
    ps.write_u32(off, 1, "p_type (PT_LOAD)");
    ps.write_u32(off + 4, 7, "p_flags (RWX)");
    ps.write_u64(off + 8, file_offset, "p_offset");
    ps.write_u64(off + 16, segment_va, "p_vaddr");
    // p_paddr is unused on Linux; it carries the mark that stops a second rewrite.
    ps.write_u64(
        off + 24,
        crate::elf::TRUANT_SEGMENT_PADDR,
        "p_paddr (truant mark)",
    );
    ps.write_u64(off + 32, segment_size, "p_filesz");
    ps.write_u64(off + 40, segment_size, "p_memsz");
    ps.write_u64(off + 48, 0x1000, "p_align");
    ps.apply(data)
        .context("PT_NOTE→PT_LOAD conversion failed")?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align_up() {
        assert_eq!(align_up(0x1000, 0x1000), 0x1000);
        assert_eq!(align_up(0x1001, 0x1000), 0x2000);
        assert_eq!(align_up(0, 0x1000), 0);
        assert_eq!(align_up(7, 8), 8);
        assert_eq!(align_up(8, 8), 8);
        assert_eq!(align_up(9, 8), 16);
    }

    #[test]
    fn test_patch_phdr_note_to_load() {
        let mut phdr = vec![0u8; 56];
        // Set p_type = PT_NOTE (4)
        phdr[0..4].copy_from_slice(&4u32.to_le_bytes());

        patch_phdr_note_to_load(&mut phdr, 0, 0x800000, 0x10000, 0x2000)
            .expect("patch_phdr_note_to_load should succeed");

        // Verify p_type = PT_LOAD (1)
        assert_eq!(
            u32::from_le_bytes(phdr[0..4].try_into().expect("slice is 4 bytes")),
            1
        );
        // Verify p_flags = RWX (7)
        assert_eq!(
            u32::from_le_bytes(phdr[4..8].try_into().expect("slice is 4 bytes")),
            7
        );
        // Verify p_vaddr
        assert_eq!(
            u64::from_le_bytes(phdr[16..24].try_into().expect("slice is 8 bytes")),
            0x800000
        );
        // Verify p_filesz
        assert_eq!(
            u64::from_le_bytes(phdr[32..40].try_into().expect("slice is 8 bytes")),
            0x2000
        );
    }

    /// A `.note.gnu.property` note holding the given (type, flags) 4-byte properties.
    fn gnu_property_note(props: &[(u32, u32)]) -> Vec<u8> {
        let mut desc = Vec::new();
        for &(ty, flags) in props {
            desc.extend_from_slice(&ty.to_le_bytes());
            desc.extend_from_slice(&4u32.to_le_bytes());
            desc.extend_from_slice(&flags.to_le_bytes());
            desc.extend_from_slice(&[0; 4]); // pad to 8
        }
        let mut note = Vec::new();
        note.extend_from_slice(&4u32.to_le_bytes()); // namesz
        note.extend_from_slice(&(desc.len() as u32).to_le_bytes()); // descsz
        note.extend_from_slice(&5u32.to_le_bytes()); // NT_GNU_PROPERTY_TYPE_0
        note.extend_from_slice(b"GNU\0");
        note.extend_from_slice(&desc);
        note
    }

    fn flags_at(note: &[u8], prop_index: usize) -> u32 {
        let at = 16 + prop_index * 16 + 8;
        u32::from_le_bytes(note[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn clear_cet_bits_clears_ibt_and_shstk_only() {
        // IBT | SHSTK | another feature bit (0x10)
        let mut note = gnu_property_note(&[(X86_CET.property, 0x13)]);
        assert_eq!(clear_feature_bits(&mut note, X86_CET), 1);
        assert_eq!(flags_at(&note, 0), 0x10);
    }

    #[test]
    fn clear_cet_bits_skips_other_properties_and_unmarked_notes() {
        // An unrelated property first (AArch64 feature word), then the x86 one.
        let mut note = gnu_property_note(&[(0xc000_0000, 0x1), (X86_CET.property, 0x3)]);
        assert_eq!(clear_feature_bits(&mut note, X86_CET), 1);
        assert_eq!(
            flags_at(&note, 0),
            0x1,
            "unrelated property must be untouched"
        );
        assert_eq!(flags_at(&note, 1), 0);

        // Already unmarked: nothing to do.
        assert_eq!(clear_feature_bits(&mut note, X86_CET), 0);
    }

    #[test]
    fn clear_cet_bits_tolerates_truncated_and_garbage_input() {
        assert_eq!(clear_feature_bits(&mut [], X86_CET), 0);
        assert_eq!(clear_feature_bits(&mut [0xff; 7], X86_CET), 0);
        // A note whose descsz claims far more than the buffer holds.
        let mut note = gnu_property_note(&[(X86_CET.property, 0x3)]);
        note[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(clear_feature_bits(&mut note, X86_CET), 1);
    }

    #[test]
    fn aarch64_marks_lose_bti_and_gcs_and_keep_pac() {
        // BTI | PAC | GCS: what `-mbranch-protection=standard` marks a file with.
        let mut note = gnu_property_note(&[(AARCH64_BTI_GCS.property, 0b111)]);
        assert_eq!(clear_feature_bits(&mut note, AARCH64_BTI_GCS), 1);
        assert_eq!(flags_at(&note, 0), 0b010, "PAC stays, BTI and GCS go");

        // GCS alone (a file built with `-mbranch-protection=gcs`).
        let mut note = gnu_property_note(&[(AARCH64_BTI_GCS.property, 0b100)]);
        assert_eq!(clear_feature_bits(&mut note, AARCH64_BTI_GCS), 1);
        assert_eq!(flags_at(&note, 0), 0);

        // The x86 word has the same bit positions for other things: it is not touched.
        let mut note = gnu_property_note(&[(X86_CET.property, 0b111)]);
        assert_eq!(clear_feature_bits(&mut note, AARCH64_BTI_GCS), 0);
        assert_eq!(flags_at(&note, 0), 0b111);
    }

    /// A minimal ELF64 file whose only content is a GNU property note, described by a
    /// `PT_NOTE` and a `PT_GNU_PROPERTY` entry as a linker does. Returns the file and the
    /// offset of the note.
    fn elf_with_property_note(machine: u16, props: &[(u32, u32)]) -> (Vec<u8>, usize) {
        let note = gnu_property_note(props);
        let note_off = 64 + 2 * 56;
        let mut elf = vec![0u8; note_off];
        elf[..8].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]);
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&machine.to_le_bytes());
        elf[20..24].copy_from_slice(&1u32.to_le_bytes());
        elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum
        elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        for (i, p_type) in [goblin::elf::program_header::PT_NOTE, 0x6474_e553]
            .into_iter()
            .enumerate()
        {
            let ph = 64 + i * 56;
            elf[ph..ph + 4].copy_from_slice(&p_type.to_le_bytes());
            elf[ph + 4..ph + 8].copy_from_slice(&4u32.to_le_bytes()); // PF_R
            for field in [8, 16, 24] {
                elf[ph + field..ph + field + 8].copy_from_slice(&(note_off as u64).to_le_bytes());
            }
            for field in [32, 40] {
                elf[ph + field..ph + field + 8].copy_from_slice(&(note.len() as u64).to_le_bytes());
            }
            elf[ph + 48..ph + 56].copy_from_slice(&8u64.to_le_bytes());
        }
        elf.extend_from_slice(&note);
        (elf, note_off)
    }

    #[test]
    fn the_marks_are_found_through_the_program_headers() {
        let (mut elf, note_off) = elf_with_property_note(
            goblin::elf::header::EM_AARCH64,
            &[(AARCH64_BTI_GCS.property, 0b111)],
        );
        // Both entries describe the same bytes: the property is changed once.
        assert_eq!(strip_feature_marks(&mut elf, AARCH64_BTI_GCS), 1);
        assert_eq!(flags_at(&elf[note_off..], 0), 0b010);
        assert_eq!(strip_feature_marks(&mut elf, AARCH64_BTI_GCS), 0);
    }

    #[test]
    fn bytes_that_look_like_a_note_outside_the_note_segments_are_left_alone() {
        // The old AArch64 code searched the whole file for something shaped like a property
        // note, code and data included.
        let (mut elf, _) = elf_with_property_note(goblin::elf::header::EM_AARCH64, &[]);
        let lookalike = gnu_property_note(&[(AARCH64_BTI_GCS.property, 0b001)]);
        let at = elf.len();
        elf.extend_from_slice(&lookalike);
        assert_eq!(strip_feature_marks(&mut elf, AARCH64_BTI_GCS), 0);
        assert_eq!(&elf[at..], &lookalike[..]);
    }

    /// A program header table: one entry for each (type, address).
    fn phdr_table(entries: &[(u32, u64)]) -> Vec<u8> {
        let mut table = Vec::new();
        for &(p_type, vaddr) in entries {
            let mut ph = [0u8; 56];
            ph[..4].copy_from_slice(&p_type.to_le_bytes());
            ph[16..24].copy_from_slice(&vaddr.to_le_bytes());
            table.extend_from_slice(&ph);
        }
        table
    }

    /// The entries of `table` as (type, address).
    fn phdr_entries(table: &[u8]) -> Vec<(u32, u64)> {
        table
            .as_chunks::<56>()
            .0
            .iter()
            .map(|ph| {
                (
                    u32::from_le_bytes(ph[..4].try_into().unwrap()),
                    u64::from_le_bytes(ph[16..24].try_into().unwrap()),
                )
            })
            .collect()
    }

    /// The new segment is the highest one. When the entry it was written over stood in
    /// front of other loadable segments (Go's linker writes its note entry first), the
    /// table named the highest segment first, and glibc refused to load such a library.
    #[test]
    fn the_entry_of_the_new_segment_goes_behind_the_other_loadable_segments() {
        const PHDR: u32 = 6;
        const INTERP: u32 = 3;
        const LOAD: u32 = 1;
        const DYNAMIC: u32 = 2;
        const STACK: u32 = 0x6474_e551;
        let new = (LOAD, 0x9000);

        // PHDR INTERP NOTE LOAD LOAD DYNAMIC STACK, the note already turned into the entry
        // of the new segment.
        let mut table = phdr_table(&[
            (PHDR, 0x40),
            (INTERP, 0x200),
            new,
            (LOAD, 0),
            (LOAD, 0x2000),
            (DYNAMIC, 0x2e00),
            (STACK, 0),
        ]);
        assert!(move_behind_last_load(&mut table, 56, 2));
        assert_eq!(
            phdr_entries(&table),
            [
                (PHDR, 0x40),
                (INTERP, 0x200),
                (LOAD, 0),
                (LOAD, 0x2000),
                new,
                (DYNAMIC, 0x2e00),
                (STACK, 0),
            ]
        );

        // Between two loadable segments, and with nothing behind the last one.
        let mut table = phdr_table(&[(LOAD, 0), new, (STACK, 0), (LOAD, 0x2000)]);
        assert!(move_behind_last_load(&mut table, 56, 1));
        assert_eq!(
            phdr_entries(&table),
            [(LOAD, 0), (STACK, 0), (LOAD, 0x2000), new]
        );

        // Where linkers usually have their notes, behind the loadable segments, nothing
        // moves; and neither does the only loadable segment of a table.
        let usual = phdr_table(&[
            (LOAD, 0),
            (LOAD, 0x2000),
            (DYNAMIC, 0x2e00),
            new,
            (STACK, 0),
        ]);
        let mut table = usual.clone();
        assert!(!move_behind_last_load(&mut table, 56, 3));
        assert_eq!(table, usual);
        let alone = phdr_table(&[(PHDR, 0x40), new, (STACK, 0)]);
        let mut table = alone.clone();
        assert!(!move_behind_last_load(&mut table, 56, 1));
        assert_eq!(table, alone);
    }

    /// One entry for two loadable segments keeps where the first begins and gets the
    /// length, the flags and the alignment of both. No other entry changes.
    #[test]
    fn one_entry_is_made_to_describe_two_loadable_segments() {
        const LOAD: u32 = 1;
        const NOTE: u32 = 4;
        let untouched = phdr_table(&[(LOAD, 0), (LOAD, 0x1000), (LOAD, 0x2000), (NOTE, 0x1238)]);
        let pair = crate::elf::MergeableLoads {
            phdr_index: 1,
            phdr_offset: 56,
            flags: 5,
            size: 0x1fff,
            align: 0x1_0000,
        };
        let mut table = untouched.clone();
        describe_two_loads_with_one_entry(&mut table, &pair).unwrap();
        let entry = &table[56..112];
        assert_eq!(entry[..4], LOAD.to_le_bytes());
        assert_eq!(entry[4..8], 5u32.to_le_bytes(), "p_flags");
        assert_eq!(
            entry[8..32],
            untouched[64..88],
            "p_offset, p_vaddr, p_paddr"
        );
        assert_eq!(entry[32..40], 0x1fffu64.to_le_bytes(), "p_filesz");
        assert_eq!(entry[40..48], 0x1fffu64.to_le_bytes(), "p_memsz");
        assert_eq!(entry[48..56], 0x1_0000u64.to_le_bytes(), "p_align");
        assert_eq!(table[..56], untouched[..56]);
        assert_eq!(table[112..], untouched[112..]);

        // An entry that does not lie in the file is an error, wherever it is said to be.
        for phdr_offset in [3 * 56 + 1, u64::MAX - 8, u64::MAX] {
            let nowhere = crate::elf::MergeableLoads {
                phdr_offset,
                ..pair.clone()
            };
            let mut table = untouched.clone();
            assert!(describe_two_loads_with_one_entry(&mut table, &nowhere).is_err());
            assert_eq!(table, untouched);
        }
    }

    /// The entry of the second of the two segments is free then. The new segment gets it
    /// and goes behind the loadable segments that follow, which move up by one: the table
    /// is as long as it was, and what stood in front of the segments and behind them
    /// stands where it did.
    #[test]
    fn the_entry_that_two_segments_free_is_the_one_of_the_new_segment() {
        const PHDR: u32 = 6;
        const INTERP: u32 = 3;
        const LOAD: u32 = 1;
        const DYNAMIC: u32 = 2;
        const NOTE: u32 = 4;
        const STACK: u32 = 0x6474_e551;
        let merged = |index: usize| crate::elf::MergeableLoads {
            phdr_index: index,
            phdr_offset: index as u64 * 56,
            flags: 5,
            size: 0x1175,
            align: 0x1000,
        };

        // A program as GNU ld writes it: headers, code, constants, data. The headers and
        // the code share entry 2, and entry 3 is free.
        let mut table = phdr_table(&[
            (PHDR, 0x40),
            (INTERP, 0x318),
            (LOAD, 0),
            (LOAD, 0x1000),
            (LOAD, 0x2000),
            (LOAD, 0x3df8),
            (DYNAMIC, 0x3e08),
            (NOTE, 0x338),
            (STACK, 0),
        ]);
        describe_two_loads_with_one_entry(&mut table, &merged(2)).unwrap();
        patch_phdr_note_to_load(&mut table, 3 * 56, 0x6000, 0x5000, 0x2000).unwrap();
        assert!(move_behind_last_load(&mut table, 56, 3));
        assert_eq!(
            phdr_entries(&table),
            [
                (PHDR, 0x40),
                (INTERP, 0x318),
                (LOAD, 0),
                (LOAD, 0x2000),
                (LOAD, 0x3df8),
                (LOAD, 0x6000),
                (DYNAMIC, 0x3e08),
                (NOTE, 0x338),
                (STACK, 0),
            ]
        );

        // The two last loadable segments of a table: the new one stands where the second
        // stood.
        let mut table = phdr_table(&[(LOAD, 0), (LOAD, 0x1000), (NOTE, 0x338)]);
        describe_two_loads_with_one_entry(&mut table, &merged(0)).unwrap();
        patch_phdr_note_to_load(&mut table, 56, 0x6000, 0x5000, 0x2000).unwrap();
        assert!(!move_behind_last_load(&mut table, 56, 1));
        assert_eq!(
            phdr_entries(&table),
            [(LOAD, 0), (LOAD, 0x6000), (NOTE, 0x338)]
        );
    }

    /// Where the entry of the new segment comes from, in the order of what it costs: an
    /// entry that nothing misses, unused bytes behind the table, two segments in one
    /// entry, then the build ID, and a moved table only for a file without notes.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_entry_is_taken_from_where_it_costs_the_least() {
        use crate::elf::{MergeableLoads, NoteSegment};
        let data = std::fs::read("/usr/bin/true").expect("cannot read /usr/bin/true");
        let mut ctx = ElfContext::parse(&data).expect("failed to parse ELF");
        let entry = |index: usize| NoteSegment {
            phdr_index: index,
            phdr_offset: 64 + index as u64 * 56,
        };
        let (note, spare) = (entry(6), entry(8));
        let pair = MergeableLoads {
            phdr_index: 2,
            phdr_offset: 64 + 2 * 56,
            flags: 5,
            size: 0x2000,
            align: 0x1000,
        };
        let table_end = ctx.e_phoff + u64::from(ctx.e_phnum) * ctx.phdr_entry_size;
        /// What a file has to give.
        #[derive(Clone, Copy, Default)]
        struct Has {
            /// A note entry, and whether it holds a build ID (every one does then).
            note: Option<bool>,
            /// A spare entry.
            spare: bool,
            /// Unused bytes behind the table.
            room: bool,
            /// Two segments for one entry.
            pair: bool,
        }
        let mut chosen = |has: Has| {
            ctx.note_segment = has.note.map(|_| note.clone());
            ctx.note_holds_build_id = has.note == Some(true);
            ctx.spare_phdr = has.spare.then(|| spare.clone());
            ctx.mergeable_loads = has.pair.then(|| pair.clone());
            // Something behind the table (the name of the loader, in most programs), or
            // nothing that a header describes up to the first section far behind it.
            let behind = if has.room {
                table_end + 0x1000
            } else {
                table_end
            };
            ctx.occupied_file_ranges = vec![(0, 64), (behind, behind + 0x1c)];
            ctx.phdr_room_end = Some(table_end + 0x1000);
            let strategy = choose_phdr_strategy(&ctx, data.len() as u64);
            // What the log says about it: only the loss of the build ID is a warning.
            let (words, costs) = phdr_entry_source(&ctx, data.len() as u64);
            assert_eq!(costs, words.contains("build ID"), "{words}");
            (strategy, costs)
        };
        let converted = PhdrStrategy::Convert;
        let merged = PhdrStrategy::MergeLoads(pair.clone());
        let everything = Has {
            note: Some(true),
            spare: true,
            room: true,
            pair: true,
        };

        // A note entry that costs nothing, whatever else there is: as it always was.
        for (spare, room, pair) in [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (true, true, true),
        ] {
            let has = Has {
                note: Some(false),
                spare,
                room,
                pair,
            };
            assert_eq!(chosen(has), (converted(note.clone()), false));
        }
        // Every note entry holds a build ID, or there is none: a spare entry, then unused
        // bytes behind the table, then two segments in one entry.
        for note_entry in [Some(true), None] {
            let has = Has {
                note: note_entry,
                ..everything
            };
            assert_eq!(chosen(has), (converted(spare.clone()), false));
            let has = Has {
                spare: false,
                ..has
            };
            assert_eq!(chosen(has), (PhdrStrategy::AppendInPlace, false));
            let has = Has { room: false, ..has };
            assert_eq!(chosen(has), (merged.clone(), false));
        }
        // No two segments can share an entry either (a file with code and data only):
        // the note entry of the build ID is given up, as it was before segments were
        // merged, and that is said as a warning.
        let has = Has {
            note: Some(true),
            ..Has::default()
        };
        assert_eq!(chosen(has), (converted(note.clone()), true));
        // And a file without notes has its table moved.
        assert_eq!(chosen(Has::default()), (PhdrStrategy::Relocate, false));

        // Unused bytes behind the table are room for an entry only as far as a loader
        // has them in memory with the table: for the whole entry, not for a part of it.
        let room = Has {
            room: true,
            ..Has::default()
        };
        assert_eq!(chosen(room).0, PhdrStrategy::AppendInPlace);
        ctx.occupied_file_ranges = vec![(0, 64)];
        for (room_end, appended) in [
            (Some(table_end + 56), true),
            (Some(table_end + 55), false),
            (Some(table_end), false),
            (None, false),
        ] {
            ctx.phdr_room_end = room_end;
            let strategy = choose_phdr_strategy(&ctx, data.len() as u64);
            assert_eq!(
                strategy == PhdrStrategy::AppendInPlace,
                appended,
                "{room_end:x?}"
            );
        }
    }

    const DT_NULL: i64 = goblin::elf::dynamic::DT_NULL as i64;
    const DT_NEEDED: i64 = goblin::elf::dynamic::DT_NEEDED as i64;
    const DT_STRTAB: i64 = goblin::elf::dynamic::DT_STRTAB as i64;
    const DT_STRSZ: i64 = goblin::elf::dynamic::DT_STRSZ as i64;
    const DT_INIT: i64 = goblin::elf::dynamic::DT_INIT as i64;
    const DT_SONAME: i64 = goblin::elf::dynamic::DT_SONAME as i64;

    /// A dynamic section with these (tag, value) entries.
    fn dynamic_entries(entries: &[(i64, u64)]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for (tag, value) in entries {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    /// The edit of a file that holds 32 other bytes and then a section with `entries`.
    fn planned(
        entries: &[(i64, u64)],
        changes: &[(i64, u64)],
        additions: &[(i64, u64)],
        current_va: &mut u64,
    ) -> DynamicEdit {
        let mut file = vec![0xEEu8; 32];
        file.extend(dynamic_entries(entries));
        let section = Some((32, entries.len() as u64 * 16));
        plan_dynamic_edit(section, true, &file, changes, additions, current_va).unwrap()
    }

    #[test]
    fn an_added_entry_goes_into_a_spare_one_behind_the_end() {
        let had = [
            (DT_NEEDED, 1),
            (DT_STRTAB, 0x300),
            (DT_NULL, 0),
            (DT_NULL, 0),
            (DT_NULL, 0),
        ];
        let mut va = 0x7003;
        let edit = planned(&had, &[], &[(DT_INIT, 0x5000)], &mut va);
        let now = [
            (DT_NEEDED, 1),
            (DT_STRTAB, 0x300),
            (DT_INIT, 0x5000),
            (DT_NULL, 0),
        ];
        assert_eq!(
            edit,
            DynamicEdit::InPlace {
                offset: 32,
                bytes: dynamic_entries(&now)
            }
        );
        assert_eq!(va, 0x7003, "nothing is reserved in the new segment");
    }

    /// One spare entry takes one added entry: the end moves into it. A second added entry
    /// has nowhere to go, and the section is copied to where it can grow.
    #[test]
    fn a_section_that_cannot_take_the_added_entries_moves() {
        let had = [(DT_NEEDED, 1), (DT_STRSZ, 0x40), (DT_NULL, 0), (DT_NULL, 0)];
        let mut va = 0x7003;
        let edit = planned(&had, &[], &[(DT_INIT, 0x5000)], &mut va);
        assert!(matches!(edit, DynamicEdit::InPlace { .. }), "{edit:?}");

        let edit = planned(
            &had,
            &[(DT_STRSZ, 0x80)],
            &[(DT_INIT, 0x5000), (DT_NEEDED, 0x41)],
            &mut va,
        );
        let now = [
            (DT_NEEDED, 1),
            (DT_STRSZ, 0x80),
            (DT_INIT, 0x5000),
            (DT_NEEDED, 0x41),
            (DT_NULL, 0),
        ];
        assert_eq!(
            edit,
            DynamicEdit::Moved {
                va: 0x7008,
                bytes: dynamic_entries(&now)
            }
        );
        assert_eq!(va, 0x7008 + 5 * 16, "the copy has its room");
    }

    /// The terminator only: the linker left no spare entry (lld; GNU ld when asked).
    #[test]
    fn a_section_with_no_spare_entry_moves() {
        let had = [(DT_NEEDED, 1), (DT_NULL, 0)];
        let mut va = 0x7000;
        let edit = planned(&had, &[], &[(DT_INIT, 0x5000)], &mut va);
        let now = [(DT_NEEDED, 1), (DT_INIT, 0x5000), (DT_NULL, 0)];
        assert_eq!(
            edit,
            DynamicEdit::Moved {
                va: 0x7000,
                bytes: dynamic_entries(&now)
            }
        );
    }

    /// Entries behind the end are not part of the section, and not spare either: they are
    /// neither written over nor taken along.
    #[test]
    fn what_lies_behind_the_end_is_neither_overwritten_nor_kept() {
        let had = [(DT_NEEDED, 1), (DT_NULL, 0), (DT_SONAME, 5), (DT_NULL, 0)];
        let mut va = 0x7000;
        let edit = planned(&had, &[], &[(DT_INIT, 0x5000)], &mut va);
        let now = [(DT_NEEDED, 1), (DT_INIT, 0x5000), (DT_NULL, 0)];
        assert_eq!(
            edit,
            DynamicEdit::Moved {
                va: 0x7000,
                bytes: dynamic_entries(&now)
            }
        );
    }

    /// GNU ld with --spare-dynamic-tags=0 writes a section that has no end inside it.
    #[test]
    fn a_section_without_an_end_is_taken_whole() {
        let had = [(DT_NEEDED, 1), (DT_STRTAB, 0x300)];
        let mut va = 0x7000;
        let edit = planned(&had, &[], &[(DT_INIT, 0x5000)], &mut va);
        let now = [
            (DT_NEEDED, 1),
            (DT_STRTAB, 0x300),
            (DT_INIT, 0x5000),
            (DT_NULL, 0),
        ];
        assert_eq!(
            edit,
            DynamicEdit::Moved {
                va: 0x7000,
                bytes: dynamic_entries(&now)
            }
        );
    }

    /// A value changes where it is: nothing is added, so nothing has to have room, and no
    /// end is written (the section may have none of its own).
    #[test]
    fn a_changed_value_never_moves_the_section() {
        for end in [&[(DT_NULL, 0u64)][..], &[]] {
            let mut had = vec![(DT_NEEDED, 1), (DT_INIT, 0x1000), (DT_STRSZ, 0x40)];
            had.extend_from_slice(end);
            let mut va = 0x7000;
            let edit = planned(&had, &[(DT_INIT, 0x5000)], &[], &mut va);
            let now = [(DT_NEEDED, 1), (DT_INIT, 0x5000), (DT_STRSZ, 0x40)];
            assert_eq!(
                edit,
                DynamicEdit::InPlace {
                    offset: 32,
                    bytes: dynamic_entries(&now)
                }
            );
            assert_eq!(va, 0x7000);
        }
    }

    #[test]
    fn an_entry_that_is_not_there_cannot_be_changed() {
        let file = dynamic_entries(&[(DT_NEEDED, 1), (DT_NULL, 0), (DT_INIT, 0x1000)]);
        let mut va = 0x7000;
        let err = plan_dynamic_edit(
            Some((0, file.len() as u64)),
            true,
            &file,
            &[(DT_INIT, 0x5000)],
            &[],
            &mut va,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("no entry with tag 12"),
            "{err:#}"
        );
    }

    #[test]
    fn a_dynamic_section_that_is_not_there_or_cannot_move() {
        let file = dynamic_entries(&[(DT_NEEDED, 1), (DT_NULL, 0)]);
        let whole = Some((0, file.len() as u64));
        let add = [(DT_INIT, 0x5000)];
        let mut va = 0x7000;
        let plan = |section, movable, additions: &[(i64, u64)], va: &mut u64| {
            plan_dynamic_edit(section, movable, &file, &[], additions, va).unwrap()
        };
        assert_eq!(plan(whole, true, &[], &mut va), DynamicEdit::Nothing);
        assert_eq!(plan(None, true, &add, &mut va), DynamicEdit::Impossible);
        // No PT_DYNAMIC by which a loader would find a copy.
        assert_eq!(plan(whole, false, &add, &mut va), DynamicEdit::Impossible);
        assert_eq!(va, 0x7000, "nothing was reserved");
        // A section that begins behind the end of the file.
        assert!(plan_dynamic_edit(Some((64, 16)), true, &file, &[], &add, &mut va).is_err());
    }
}
