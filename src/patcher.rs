//! Shared types for the patching subsystem.

/// Options controlling instrumentation behaviour during patching.
#[derive(Debug, Clone)]
pub struct InstrumentationOptions {
    pub enable_forkserver: bool,
    pub enable_heap_san: bool,
    pub persistent_addr: Option<u64>,
    pub persistent_count: u32,
    pub defer: bool,
    pub no_coverage: bool,
    /// ELF: the path of a library that the rewritten file is to name as one it needs
    /// (`DT_NEEDED`), so that the dynamic loader brings it in whenever it loads the file.
    /// It is the companion library that connects the handlers of library hooks; without
    /// such hooks nothing is added.
    pub needed_library: Option<Vec<u8>>,
}

/// Result of the patching operation.
///
/// Shared across ELF, Mach-O, and PE patchers.
#[derive(Debug)]
pub struct PatchResult {
    /// The rewritten binary data.
    pub data: Vec<u8>,
    /// Number of basic blocks instrumented.
    pub blocks_instrumented: usize,
    /// Number of blocks skipped (relocation failure, etc.).
    pub blocks_skipped: usize,
    /// Virtual address of the new segment.
    pub segment_va: u64,
    /// Total size of the appended segment.
    pub segment_size: u64,
    /// Number of allocator functions intercepted by heap san (0-10).
    pub heap_san_intercepted: usize,
    /// Number of hooks applied.
    pub hooks_applied: usize,
    /// Virtual address where hook data slots start (for preload companion).
    pub hook_data_va: u64,
    /// Virtual address where toggle bytes start (for preload companion).
    pub toggle_data_va: u64,
    /// The address and the value of a word in the new segment that tells this rewritten
    /// object from every other one: the companion library of its hooks connects the
    /// handlers of the object that has this value at this address. Set for an ELF object
    /// with handlers from a library.
    pub hook_identity: Option<(u64, u64)>,
}

/// How many of the blocks that get no trampoline are named, each in a warning of its own.
/// The rest are counted, and named only with `--verbose`.
///
/// A block is skipped when its instructions cannot be moved, or when the added code is out
/// of its reach. In a big program for AArch64, where a branch reaches 128 MiB, that is most
/// blocks: the rewrite of a Node wrote a warning for each of a million and a half of them,
/// a third of a gigabyte.
pub(crate) const SKIPPED_BLOCKS_NAMED: usize = 20;

/// Say that the block at `va` gets no trampoline and why, when `already` blocks before it
/// got none either.
pub(crate) fn report_skipped_block(already: usize, va: u64, reason: &dyn std::fmt::Display) {
    if already < SKIPPED_BLOCKS_NAMED {
        tracing::warn!("skipping block at 0x{va:x}: {reason}");
        return;
    }
    if already == SKIPPED_BLOCKS_NAMED {
        tracing::warn!("more blocks are skipped: they are counted, and named only with --verbose");
    }
    tracing::debug!("skipping block at 0x{va:x}: {reason}");
}
