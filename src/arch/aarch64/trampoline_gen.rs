use anyhow::Result;

use crate::disasm::BasicBlock;
use crate::traits::TrampolineGenerator;
use crate::trampoline::{
    InitCode, PD_ACTIVE, PD_CHILD_STOPPED, PD_COUNTER, PD_FIRST_PASS, PD_FS_STARTED,
    PREV_LOC_OFFSET, PersistentWrapper, Trampoline,
};

/// AArch64 trampoline generator implementing the TrampolineGenerator trait.
///
/// Produces hand-assembled ARM64 machine code for:
/// - Coverage trampolines (NZCV-preserving, edge hash increment)
/// - Init code (SHM attachment via /proc/self/environ, optional forkserver)
/// - .so init code (SHM attachment, optional DT_INIT chaining)
///
/// All syscall numbers are ARM64-specific (from linux/arch/arm64/include/asm/unistd.h).
#[derive(Debug)]
pub struct AArch64TrampolineGenerator {
    /// Bytes below the stack pointer that the coverage code must leave as they are.
    below_sp: u32,
}

/// What a Go program keeps below its stack pointer, with room to spare. Its compiler
/// saves the frame pointer of every function eight bytes below the stack pointer, and the
/// runtime's start of a thread reads four words from there.
pub const GO_BELOW_SP: u32 = 64;

impl AArch64TrampolineGenerator {
    pub fn new() -> Self {
        Self { below_sp: 0 }
    }

    /// A generator for a program that keeps live data in the `bytes` below its stack
    /// pointer. Code that follows the calling convention of the platform has nothing there
    /// (AArch64 Linux has no red zone), and the coverage code saves its registers right
    /// below the stack pointer; the code of a Go program does keep data there (see
    /// [`GO_BELOW_SP`]), so its coverage code first steps over it. `bytes` is a multiple
    /// of 16, as the stack pointer has to stay aligned.
    pub fn keeping_below_sp(bytes: u32) -> Self {
        assert!(
            bytes.is_multiple_of(16) && bytes <= 0xFFF,
            "the stack pointer moves in steps of 16 bytes, by one instruction"
        );
        Self { below_sp: bytes }
    }
}

impl Default for AArch64TrampolineGenerator {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================
// ARM64 syscall numbers (from linux/arch/arm64/include/asm/unistd.h)
// ============================================================
const SYS_OPENAT: u32 = 56;
const SYS_READ: u32 = 63;
const SYS_WRITE: u32 = 64;
const SYS_CLOSE: u32 = 57;
const SYS_EXIT_GROUP: u32 = 94;
const SYS_SHMAT: u32 = 196; // CRITICAL: ARM64=196, NOT x86_64=30
const SYS_SHMDT: u32 = 197;
const SYS_MREMAP: u32 = 216;
const SYS_CLONE: u32 = 220; // ARM64 has no fork(); use clone(SIGCHLD,0,0,0,0) instead
const SYS_WAIT4: u32 = 260;
const SYS_GETPID: u32 = 172;
const SYS_KILL: u32 = 129;

/// Condition codes.
const COND_EQ: u32 = 0x0;
const COND_NE: u32 = 0x1;
/// HS (unsigned higher or same, a.k.a. CS): the loops compare addresses.
const COND_HS: u32 = 0x2;
/// LO (unsigned lower, a.k.a. CC)
const COND_LO: u32 = 0x3;
/// HI (unsigned higher)
const COND_HI: u32 = 0x8;

/// Size of the coverage map in bytes. The trampolines index it with a 16-bit edge (see the
/// mask in `generate_trampoline`).
const MAP_SIZE: u32 = 1 << 16;

/// SIGKILL signal number: ends a child parked in SIGSTOP when its forkserver exits
const SIGKILL: u32 = 9;

/// SIGCHLD signal number (for clone-as-fork: clone(SIGCHLD, 0, 0, 0, 0))
const SIGCHLD: u32 = 17;

/// SIGCONT signal number: resumes a child that stopped itself
const SIGCONT: u32 = 18;

/// SIGSTOP signal number (Linux=19, macOS=17)
const SIGSTOP: u32 = 19;

/// AFL forkserver file descriptor (ARM64 same as x86_64)
const FORKSRV_FD: u32 = 198;

/// AT_FDCWD encoded as u32 = 0xFFFFFF9C (-100 two's complement)
const AT_FDCWD_U32: u32 = 0xFFFF_FF9C;

use super::asm::{self, Asm, Label};
use super::relocation::{
    decode_call, emit_call_as_jump, emit_far_pc_relative, is_mul_accumulate_64, is_pc_relative,
    relocate_pc_relative, sign_extend,
};

/// Extract the original branch target VA from a conditional branch instruction that can
/// benefit from branch island synthesis.
///
/// Returns `Some(target_va)` for: TBZ/TBNZ (±32 KiB), CBZ/CBNZ (±1 MiB), B.cond (±1 MiB).
/// Returns `None` for: B/BL (±128 MiB — same range as the island's B, so islands can't help),
/// non-branch PC-relative instructions (ADRP, ADR, LDR literal), and everything else.
fn compute_branch_target(raw: u32, insn_va: u64) -> Option<u64> {
    let is_bcond = (raw & 0xFF00_0000) == 0x5400_0000; // B.cond and BC.cond
    let is_cbz_cbnz = (raw & 0x7E00_0000) == 0x3400_0000;
    let is_tbz_tbnz = (raw & 0x7E00_0000) == 0x3600_0000;

    if is_tbz_tbnz {
        let imm14 = (raw >> 5) & 0x3FFF;
        let offset = sign_extend(imm14, 14) * 4;
        Some((insn_va as i64 + offset) as u64)
    } else if is_cbz_cbnz || is_bcond {
        let imm19 = (raw >> 5) & 0x7_FFFF;
        let offset = sign_extend(imm19, 19) * 4;
        Some((insn_va as i64 + offset) as u64)
    } else {
        None
    }
}

/// Rewrite a conditional branch instruction's immediate to point to `island_offset_bytes`
/// from the instruction's own location.
///
/// Used to redirect TBZ/TBNZ/CBZ/CBNZ/B.cond to a nearby branch island.
/// Preserves opcode bits, register, bit number (TBZ/TBNZ), and condition code (B.cond).
///
/// Unreachable if `raw` is not a recognised conditional branch (caller must verify).
fn rewrite_branch_to_island(raw: u32, island_offset_bytes: i64) -> u32 {
    let is_bcond = (raw & 0xFF00_0000) == 0x5400_0000; // B.cond and BC.cond
    let is_cbz_cbnz = (raw & 0x7E00_0000) == 0x3400_0000;
    let is_tbz_tbnz = (raw & 0x7E00_0000) == 0x3600_0000;

    let offset_insns = island_offset_bytes / 4;

    if is_tbz_tbnz {
        let b5_op = raw & 0xFF00_0000;
        let b40 = (raw >> 19) & 0x1F;
        let rt = raw & 0x1F;
        let new_imm14 = (offset_insns as u32) & 0x3FFF;
        b5_op | (b40 << 19) | (new_imm14 << 5) | rt
    } else if is_cbz_cbnz {
        let sf_op = raw & 0xFF00_0000;
        let rt = raw & 0x1F;
        let new_imm19 = (offset_insns as u32) & 0x7_FFFF;
        sf_op | (new_imm19 << 5) | rt
    } else if is_bcond {
        // Bit 4 distinguishes BC.cond (1) from B.cond (0); keep it with the condition.
        let cond = raw & 0x1F;
        let new_imm19 = (offset_insns as u32) & 0x7_FFFF;
        0x5400_0000 | (new_imm19 << 5) | cond
    } else {
        unreachable!(
            "rewrite_branch_to_island called with non-conditional-branch: 0x{:08x}",
            raw
        );
    }
}

/// Check that a branch from `from_va` to `to_va` is within ARM64 B range
/// (-128 MiB ..= +128 MiB - 4, 4-byte aligned). Returns the instruction offset (delta / 4),
/// or an error.
fn check_branch_range(from_va: u64, to_va: u64) -> Result<i32> {
    asm::branch_offset(from_va, to_va)
}

impl TrampolineGenerator for AArch64TrampolineGenerator {
    /// Generate a NZCV-preserving coverage trampoline for a single basic block.
    ///
    /// The trampoline is called via `B trampoline_va` patched at the block start.
    /// Register usage: x9 (NZCV save + scratch), x10 (shm_ptr + scratch), x11 (byte count).
    /// All used registers are saved/restored via the stack.
    ///
    /// Layout:
    ///   SUB sp, sp, #below_sp        ; only for a program that keeps data there
    ///   STP x9, x10, [sp, #-16]!     ; save scratch registers
    ///   STP x11, xzr, [sp, #-16]!    ; save x11 (xzr as padding)
    ///   MRS x9, NZCV                 ; save condition flags
    ///   <instrumentation>            ; edge hash + map increment
    ///   MSR NZCV, x9                 ; restore condition flags
    ///   LDP x11, xzr, [sp], #16      ; restore x11
    ///   LDP x9, x10, [sp], #16       ; restore scratch registers
    ///   ADD sp, sp, #below_sp        ; only with the SUB above
    ///   NOP                          ; only in front of a 64-bit multiply-accumulate
    ///   <displaced original instruction>
    ///   B return_va                  ; back to original code
    fn generate_trampoline(
        &self,
        trampoline_va: u64,
        data_va: u64,
        block: &BasicBlock,
    ) -> Result<Trampoline> {
        let block_id = block.block_id as u32;
        // return_va = address of instruction after the displaced one in the original binary.
        let return_va = block.va + block.displaced_len as u64;

        let mut code: Vec<u8> = Vec::with_capacity(128);

        // ── Save registers ──────────────────────────────────────────────
        // What the program keeps below its stack pointer stays out of the way of the saves.
        if self.below_sp > 0 {
            code.extend_from_slice(&asm::encode_sub_sp_imm(self.below_sp));
        }
        // STP x9, x10, [sp, #-16]!
        code.extend_from_slice(&asm::encode_stp_push(9, 10));
        // STP x11, x12, [sp, #-16]!
        code.extend_from_slice(&asm::encode_stp_push(11, 12));

        // MRS x9, NZCV  (save condition flags)
        // NZCV = S3_3_C4_C2_0: o0=1, op1=011, CRn=0100, CRm=0010, op2=000, Rt=x9
        // Encoding: 0xD53B4209 → LE bytes [0x09, 0x42, 0x3B, 0xD5]
        // (op2=0 for NZCV; op2=1 would be DAIF which requires EL1 → SIGILL)
        code.extend_from_slice(&[0x09, 0x42, 0x3B, 0xD5]);

        // ── Load shm_ptr from data_va into x10 ──────────────────────────
        // We use ADR (PC-relative address computation) to get data_va's runtime
        // address. This is PIE-safe: the offset between trampoline and data_va is
        // fixed regardless of load base / ASLR.
        //   ADR x11, data_va                          ; x11 = runtime &data_va
        //   LDR x10, [x11]                            ; x10 = shm_ptr

        // Compute data_va address (PC-relative, PIE-safe).
        // Use ADR (4 bytes) if within ±1 MiB, otherwise ADRP+ADD (8 bytes).
        let adr1_pc = trampoline_va + code.len() as u64;
        asm::emit_adr_auto(&mut code, 11, adr1_pc, data_va);

        // LDR x10, [x11]  (x10 = shm_ptr)
        code.extend_from_slice(&asm::encode_ldr_reg(10, 11));

        // ── Guard: skip coverage if shm_ptr is NULL ──────────────────────
        // CBZ x10, .skip — when __AFL_SHM_ID is not set, shm_ptr stays 0.
        let cbz_skip_pos = code.len();
        code.extend_from_slice(&[0x00, 0x00, 0x00, 0xB4]); // CBZ x10, placeholder

        // ── Load prev_loc (u16) from [data_va + PREV_LOC_OFFSET] into x12 ──
        // LDRH w12, [x11, #PREV_LOC_OFFSET]
        code.extend_from_slice(&asm::encode_ldrh_imm(12, 11, PREV_LOC_OFFSET as u32));

        // ── Compute edge = (block_id XOR prev_loc) & 0xFFFF ──────────────
        // MOVZ x11, #block_id  (block_id is u16, fits in 16-bit immediate)
        code.extend_from_slice(&asm::encode_movz(11, block_id as u16));

        // EOR x11, x11, x12  (edge = block_id XOR prev_loc)
        code.extend_from_slice(&asm::encode_eor_reg(11, 11, 12));

        // AND x11, x11, #0xFFFF (mask to 16 bits)
        code.extend_from_slice(&asm::encode_and_0xffff(11, 11));

        // ── Increment shm_map[edge] ─────────────────────────────────────
        // x10 = shm_ptr (base of coverage map), x11 = edge index
        // ADD x10, x10, x11  ; x10 = &shm_map[edge]
        code.extend_from_slice(&asm::encode_add_reg(10, 10, 11));

        // LDRB w11, [x10]   ; w11 = current count
        code.extend_from_slice(&asm::encode_ldrb_reg(11, 10));

        // ADD w11, w11, #1  (no flags — ADD without S suffix)
        code.extend_from_slice(&asm::encode_add_w_imm1(11, 11));

        // STRB w11, [x10]   ; store back
        code.extend_from_slice(&asm::encode_strb_reg(11, 10));

        // ── Update prev_loc = block_id >> 1 ─────────────────────────────
        // Need data_ptr again — recompute address.
        let adr2_pc = trampoline_va + code.len() as u64;
        asm::emit_adr_auto(&mut code, 11, adr2_pc, data_va);

        // MOVZ x10, #(block_id >> 1)
        code.extend_from_slice(&asm::encode_movz(10, (block_id >> 1) as u16));

        // STRH w10, [x11, #PREV_LOC_OFFSET]
        code.extend_from_slice(&asm::encode_strh_imm(10, 11, PREV_LOC_OFFSET as u32));

        // .skip: (patch CBZ target)
        let skip_target = code.len();
        let cbz_imm19 = ((skip_target as i64 - cbz_skip_pos as i64) / 4) as u32;
        let cbz_word = 0xB400_000Au32 | ((cbz_imm19 & 0x7FFFF) << 5); // CBZ x10, #imm19
        code[cbz_skip_pos..cbz_skip_pos + 4].copy_from_slice(&cbz_word.to_le_bytes());

        // ── Restore condition flags ───────────────────────────────────────
        // MSR NZCV, x9  (restore condition flags from x9)
        // MSR uses L=0 (bit 21), same system register encoding as MRS above.
        // Encoding: 0xD51B4209 → LE bytes [0x09, 0x42, 0x1B, 0xD5]
        code.extend_from_slice(&[0x09, 0x42, 0x1B, 0xD5]);

        // ── Restore registers ─────────────────────────────────────────────
        // LDP x11, x12, [sp], #16
        code.extend_from_slice(&asm::encode_ldp_pop(11, 12));
        // LDP x9, x10, [sp], #16
        code.extend_from_slice(&asm::encode_ldp_pop(9, 10));
        if self.below_sp > 0 {
            code.extend_from_slice(&asm::encode_add_sp_imm(self.below_sp));
        }

        // ── Displaced original instruction ────────────────────────────────
        // AArch64 instructions are always 4 bytes.
        // If the instruction is PC-relative (ADRP, ADR, LDR literal, B, BL, B.cond,
        // CBZ/CBNZ, TBZ/TBNZ), we must relocate it: recompute the immediate so it
        // reaches the same target from the trampoline VA.
        //
        // When relocation fails (offset exceeds the instruction's range), we try to
        // synthesise a branch island: rewrite the conditional branch to jump +8 bytes
        // (past the return B), where we place an unconditional B to the original target.
        // This covers TBZ/TBNZ (±32 KiB), CBZ/CBNZ (±256 KiB), and B.cond (±256 KiB).
        let mut island_target: Option<u64> = None;

        // The displaced instruction would stand directly behind the load that restores x9
        // and x10. A 64-bit multiply-accumulate must not (erratum 835769 of the Cortex-A53,
        // see `is_mul_accumulate_64`): where it came from the compiler saw to that.
        if block
            .displaced_bytes
            .first_chunk::<4>()
            .is_some_and(|first| is_mul_accumulate_64(u32::from_le_bytes(*first)))
        {
            code.extend_from_slice(&asm::encode_nop());
        }

        if let (4, Some(bytes)) = (
            block.displaced_len,
            block.displaced_bytes.first_chunk::<4>(),
        ) {
            let raw = u32::from_le_bytes(*bytes);
            let displaced_insn_va = trampoline_va + code.len() as u64;

            if let Some(call) = decode_call(raw, block.va) {
                // A call must return into the original code (see `emit_call_as_jump`).
                emit_call_as_jump(&mut code, call, block.va, displaced_insn_va)?;
            } else if is_pc_relative(raw) {
                match relocate_pc_relative(raw, block.va, displaced_insn_va) {
                    Ok(relocated) => {
                        code.extend_from_slice(&relocated.to_le_bytes());
                        tracing::debug!(
                            "AArch64: relocated PC-relative insn at 0x{:x} (0x{:08x} → 0x{:08x}) for trampoline at 0x{:x}",
                            block.va,
                            raw,
                            relocated,
                            displaced_insn_va
                        );
                    }
                    Err(_) => {
                        // Relocation out of range — try branch island for conditional branches
                        if let Some(target_va) = compute_branch_target(raw, block.va) {
                            // Rewrite the conditional branch to jump +8 bytes (2 instructions):
                            // past the return B to the island B instruction.
                            let rewritten = rewrite_branch_to_island(raw, 8);
                            code.extend_from_slice(&rewritten.to_le_bytes());
                            island_target = Some(target_va);
                            tracing::debug!(
                                "AArch64: branch island for insn at 0x{:x} (0x{:08x}), island target 0x{:x}",
                                block.va,
                                raw,
                                target_va
                            );
                        } else if emit_far_pc_relative(&mut code, raw, block.va, displaced_insn_va)?
                        {
                            // An `adr`, or a load of a general register from a literal,
                            // that does not reach from here: written out with an `adrp`.
                            tracing::debug!(
                                "AArch64: insn at 0x{:x} (0x{:08x}) names a place out of its \
                                 reach from 0x{:x}: written with an adrp",
                                block.va,
                                raw,
                                displaced_insn_va
                            );
                        } else {
                            // What is left: a `b` whose target is out of reach of a branch
                            // from here, a load of a vector register from a literal, a
                            // prefetch.
                            return Err(anyhow::anyhow!(
                                "PC-relative relocation out of range at 0x{:x} (0x{:08x}, which \
                                 cannot be written another way)",
                                block.va,
                                raw
                            ));
                        }
                    }
                }
            } else {
                code.extend_from_slice(bytes);
            }
        } else {
            // One instruction is what a patch takes the place of (see the block finder):
            // anything else is not put into a trampoline as it stands.
            anyhow::bail!(
                "a patch takes the place of one instruction on AArch64, not of {} bytes \
                 (block at 0x{:x})",
                block.displaced_len,
                block.va
            );
        }

        // ── Branch back to original code ─────────────────────────────────
        let b_instr_va = trampoline_va + code.len() as u64;
        let imm26 = check_branch_range(b_instr_va, return_va)?;
        code.extend_from_slice(&asm::encode_b(imm26));

        // ── Branch island (conditional) ──────────────────────────────────
        // When the displaced instruction was a conditional branch that couldn't be
        // relocated directly, we emit an unconditional B to the original target here.
        // The conditional branch was rewritten to jump +8 bytes from its position,
        // landing exactly on this island instruction.
        if let Some(target_va) = island_target {
            let island_va = trampoline_va + code.len() as u64;
            let imm26 = check_branch_range(island_va, target_va)?;
            code.extend_from_slice(&asm::encode_b(imm26));
        }

        // No literal pool needed — data_va is loaded via ADR (PC-relative).

        Ok(Trampoline {
            va: trampoline_va,
            code,
        })
    }

    /// Generate init code for AArch64 executables.
    ///
    /// Reads __AFL_SHM_ID from /proc/self/environ, attaches shared memory via SYS_shmat (196),
    /// stores the SHM pointer at data_va, optionally runs the AFL forkserver loop, then
    /// jumps to the original entry point.
    ///
    /// Returns InitCode { va: init_va, entry_va: init_va } — the original entry point is
    /// redirected to init_va which IS the new entry point.
    fn generate_init_code(
        &self,
        init_va: u64,
        data_va: u64,
        entry_point: u64,
        enable_forkserver: bool,
        persistent_data_va: Option<u64>,
    ) -> Result<InitCode> {
        let mut a = Asm::new(init_va);
        let epilogue = a.label();
        let path = a.label();

        // ── Prologue: save x0 + callee-saved registers and allocate stack ─
        //
        // CRITICAL: At _start, x0 = rtld_fini (ld.so cleanup callback).
        // _start passes x0 to __libc_start_main which registers it via
        // __cxa_atexit.  Our init code clobbers x0 with syscall results,
        // so we must preserve it.  Push x0 first (as STP x0,xzr for
        // 16-byte alignment), then allocate the main frame.
        a.emit(asm::encode_stp_push(0, 31 /* xzr */));
        emit_frame_enter(&mut a);

        // ── Find __AFL_SHM_ID, attach the segment, store the pointer ──────
        // An executable is never unloaded: its map stays where the kernel attaches it.
        emit_shm_init(&mut a, data_va, None, epilogue, path)?;

        // ── Forkserver (optional) ─────────────────────────────────────────
        if enable_forkserver {
            // The forkserver needs 16 bytes of scratch space at [sp]. A persistent-mode
            // child parks itself between iterations, which it has to know about.
            a.emit(asm::encode_sub_sp_imm(16));
            let done = a.label();
            emit_forkserver(&mut a, persistent_data_va, done)?;
            a.bind(done);
            a.emit(asm::encode_add_sp_imm(16));
        }

        // ── Epilogue: restore registers and jump to original entry point ──
        a.bind(epilogue);
        emit_frame_leave(&mut a);
        // LDP x0, xzr, [sp], #16  — restore x0 (post-index, sp += 16)
        a.emit(asm::encode_ldp_pop(0, 31 /* xzr */));

        // Jump to original entry point — PC-relative branch (PIE-safe).
        // The offset between init code and original entry is fixed regardless of ASLR.
        if a.b_to(entry_point).is_err() {
            // Out of B range — use ADRP+ADD+BR for ±4 GiB.
            a.adr_va(16, entry_point)?;
            a.emit(asm::encode_br(16));
        }

        a.bind(path);
        a.bytes(ENVIRON_PATH);
        a.align4();

        Ok(InitCode {
            va: init_va,
            code: a.finish()?,
            entry_va: init_va,
        })
    }

    /// Generate init code for AArch64 shared objects (.so files).
    ///
    /// Reads __AFL_SHM_ID from /proc/self/environ, attaches shared memory via SYS_shmat (196),
    /// moves the map to `map_hole_va` inside the object's own image (so that unloading the
    /// object unmaps it; see `generate_so_init_code` in `trampoline.rs`), stores the SHM
    /// pointer at data_va, chains to the original DT_INIT, then returns.
    ///
    /// This code runs as the DT_INIT function when the .so is loaded by dlopen or ld.so.
    fn generate_so_init_code(
        &self,
        init_va: u64,
        data_va: u64,
        dt_init: Option<u64>,
        map_hole_va: u64,
    ) -> Result<InitCode> {
        let mut a = Asm::new(init_va);
        let epilogue = a.label();
        let path = a.label();

        // DT_INIT is called as a function (with BL): the frame saves x30 too.
        emit_frame_enter(&mut a);
        emit_shm_init(&mut a, data_va, Some(map_hole_va), epilogue, path)?;

        // ── Epilogue: chain to the original DT_INIT, restore registers, return ──
        // Every path comes here, with or without shared memory: the library has to
        // initialise itself whether or not a fuzzer is running it.
        a.bind(epilogue);
        if let Some(dt_init_va) = dt_init {
            a.adr_va(16, dt_init_va)?;
            a.emit(asm::encode_blr(16));
        }
        emit_frame_leave(&mut a);
        a.emit(asm::encode_ret());

        a.bind(path);
        a.bytes(ENVIRON_PATH);
        a.align4();

        Ok(InitCode {
            va: init_va,
            code: a.finish()?,
            entry_va: init_va,
        })
    }

    fn encode_branch(&self, source_va: u64, target_va: u64) -> Result<Vec<u8>> {
        // B imm26: unconditional branch, ±128 MiB range
        let imm26 = check_branch_range(source_va, target_va)?;
        let word = 0x1400_0000u32 | (imm26 as u32 & 0x03FF_FFFF);
        Ok(word.to_le_bytes().to_vec())
    }

    fn branch_instruction_size(&self) -> usize {
        4
    }

    fn padding_unit(&self) -> &'static [u8] {
        // NOP = D503201F
        &[0x1F, 0x20, 0x03, 0xD5]
    }
}

// ============================================================
// Init code: the shared part of the executable and shared-object variants
// ============================================================

/// The file the shared-memory identifier is read from.
const ENVIRON_PATH: &[u8] = b"/proc/self/environ\0";

/// "__AFL_SH" and "M_ID": with "=" they make up the 13-byte prefix of the variable.
const NEEDLE_A: u64 = u64::from_le_bytes(*b"__AFL_SH");
const NEEDLE_B: u32 = u32::from_le_bytes(*b"M_ID");

/// The init code's stack frame: the callee-saved registers, then the buffer the environment
/// is read into, then a few spare bytes for the sentinel behind the data.
const FRAME_REGS: u32 = 96;
const BUF_SIZE: u32 = 4096;
const BUF_SPARE: u32 = 16;

/// Allocate the frame and save x19-x30 (x19-x28 are used by [`emit_shm_init`]).
fn emit_frame_enter(a: &mut Asm) {
    // SUB's immediate holds 12 bits (optionally shifted by 12).
    a.emit(asm::encode_sub_sp_imm(BUF_SIZE));
    a.emit(asm::encode_sub_sp_imm(FRAME_REGS + BUF_SPARE));
    a.emit(asm::encode_stp_offset(29, 30, 0));
    a.emit(asm::encode_stp_offset(27, 28, 16));
    a.emit(asm::encode_stp_offset(25, 26, 32));
    a.emit(asm::encode_stp_offset(23, 24, 48));
    a.emit(asm::encode_stp_offset(21, 22, 64));
    a.emit(asm::encode_stp_offset(19, 20, 80));
}

/// Restore x19-x30 and free the frame.
fn emit_frame_leave(a: &mut Asm) {
    a.emit(asm::encode_ldp_offset(19, 20, 80));
    a.emit(asm::encode_ldp_offset(21, 22, 64));
    a.emit(asm::encode_ldp_offset(23, 24, 48));
    a.emit(asm::encode_ldp_offset(25, 26, 32));
    a.emit(asm::encode_ldp_offset(27, 28, 16));
    a.emit(asm::encode_ldp_offset(29, 30, 0));
    a.emit(asm::encode_add_sp_imm(FRAME_REGS + BUF_SPARE));
    a.emit(asm::encode_add_sp_imm(BUF_SIZE));
}

/// Find `__AFL_SHM_ID=<decimal>` in `/proc/self/environ`, attach the segment it names and
/// store the pointer (and a cleared prev_loc) at `data_va`. On any failure, or when there is
/// no such variable, branch to `epilogue` with nothing attached. Otherwise fall through
/// with x19 = the pointer and x20 = `data_va`.
///
/// With `map_hole` (a shared object), the map is then mapped a second time at that address,
/// which lies in the object's own image, and the first mapping is detached. When the kernel
/// refuses the second mapping, the first one is used.
///
/// The environment is read in chunks into the buffer above the saved registers (see
/// [`emit_frame_enter`]), however large it is and however the kernel splits it:
///
/// * A position is only judged when the bytes it needs are there: the 13-byte prefix, up to
///   ten digits and the byte that ends them (24 bytes). Closer to the end of the data, the
///   undecided tail is moved to the start of the buffer and the next read continues behind
///   it. At the end of the file the prefix alone is what a match needs.
/// * A zero byte behind the data ends the digits where the data ends, and keeps what an
///   earlier use of the stack left in the buffer out of the comparison.
///
/// Registers: x19 fd, x20 bytes needed per position, x21 buffer, x22 scan pointer, x23 end
/// of the data, x24 the identifier, x25/x26 the needle, x27 temporary, x28 bytes carried over
/// to the front of the buffer; x0-x3, x8-x10 for system calls and copying. The string at
/// `path` is the file name.
fn emit_shm_init(
    a: &mut Asm,
    data_va: u64,
    map_hole: Option<u64>,
    epilogue: Label,
    path: Label,
) -> Result<()> {
    let read_loop = a.label();
    let have_data = a.label();
    let scan_loop = a.label();
    let advance = a.label();
    let parse = a.label();
    let parse_done = a.label();
    let tail = a.label();
    let copy = a.label();
    let close_fd = a.label();
    let found = a.label();

    // ── Open /proc/self/environ ──────────────────────────────────────────
    // openat(AT_FDCWD, path, O_RDONLY, 0). Without it (no /proc) there is nothing to do.
    a.adr(1, path);
    a.mov32(0, AT_FDCWD_U32);
    a.emit(asm::encode_movz(2, 0));
    a.emit(asm::encode_movz(3, 0));
    a.syscall(SYS_OPENAT);
    a.tbnz(0, 63, epilogue);
    a.emit(asm::encode_mov_reg(19, 0));

    a.mov64(25, NEEDLE_A);
    a.mov32(26, NEEDLE_B);
    a.emit(asm::encode_add_imm(21, 31 /*sp*/, FRAME_REGS));
    a.emit(asm::encode_movz(28, 0));

    // ── Read a chunk behind the carried bytes ─────────────────────────────
    // read(fd, buf + carry, BUF_SIZE - carry)
    a.bind(read_loop);
    a.emit(asm::encode_mov_reg(0, 19));
    a.emit(asm::encode_add_reg(1, 21, 28));
    a.mov32(2, BUF_SIZE);
    a.emit(asm::encode_sub_reg(2, 2, 28));
    a.syscall(SYS_READ);
    a.tbnz(0, 63, close_fd);

    // x20 = what a position needs to be judged; at the end of the file (read returned 0)
    // nothing can follow, so the prefix is enough.
    a.emit(asm::encode_movz(20, 24));
    a.cbnz_w(0, have_data);
    a.emit(asm::encode_movz(20, 13));
    a.bind(have_data);
    // x23 = end of the data = buf + carry + n; a zero byte behind it
    a.emit(asm::encode_add_reg(23, 21, 28));
    a.emit(asm::encode_add_reg(23, 23, 0));
    a.emit(asm::encode_strb_imm(31, 23, 0));
    a.emit(asm::encode_mov_reg(22, 21));

    // ── Scan ─────────────────────────────────────────────────────────────
    a.bind(scan_loop);
    // Not enough data left behind this position to decide: the tail.
    a.emit(asm::encode_add_reg(9, 22, 20));
    a.emit(asm::encode_cmp_reg(9, 23));
    a.b_cond(COND_HI, tail);
    a.emit(asm::encode_ldr_reg(27, 22)); // "__AFL_SH"?
    a.emit(asm::encode_cmp_reg(27, 25));
    a.b_cond(COND_NE, advance);
    a.emit(asm::encode_ldr_w_imm(27, 22, 8)); // "M_ID"?
    a.emit(asm::encode_cmp_w_reg(27, 26));
    a.b_cond(COND_NE, advance);
    a.emit(asm::encode_ldrb_imm(27, 22, 12)); // '='?
    a.emit(asm::encode_cmp_w_imm(27, u32::from(b'=')));
    a.b_cond(COND_NE, advance);

    // Found the prefix: parse the decimal behind it into x24 (x25 = 10, the needle is done).
    a.emit(asm::encode_add_imm(22, 22, 13));
    a.emit(asm::encode_movz(24, 0));
    a.emit(asm::encode_movz(25, 10));
    a.bind(parse);
    a.emit(asm::encode_ldrb_post_inc(27, 22));
    a.emit(asm::encode_sub_w_imm(27, 27, u32::from(b'0')));
    a.emit(asm::encode_cmp_w_imm(27, 10));
    a.b_cond(COND_HS, parse_done); // not a digit (unsigned >= 10)
    a.emit(asm::encode_mul(24, 24, 25));
    a.emit(asm::encode_add_uxtw(24, 24, 27));
    a.b(parse);
    a.bind(parse_done);
    a.b(found);

    a.bind(advance);
    a.emit(asm::encode_add_imm(22, 22, 1));
    a.b(scan_loop);

    // ── The undecided tail [x22, x23) ─────────────────────────────────────
    a.bind(tail);
    // At the end of the file there is nothing more to come.
    a.emit(asm::encode_cmp_imm(20, 13));
    a.b_cond(COND_EQ, close_fd);
    // Move it to the start of the buffer (forwards: the source is the higher one) and read
    // on behind it. It is shorter than 24 bytes, so every round makes progress.
    a.emit(asm::encode_sub_reg(28, 23, 22));
    a.emit(asm::encode_mov_reg(9, 21));
    a.emit(asm::encode_mov_reg(10, 28));
    a.bind(copy);
    a.cbz(10, read_loop);
    a.emit(asm::encode_ldrb_post_inc(27, 22));
    a.emit(asm::encode_strb_post_inc(27, 9));
    a.emit(asm::encode_sub_imm(10, 10, 1));
    a.b(copy);

    // ── End of the file, a read error, or no variable ─────────────────────
    a.bind(close_fd);
    a.emit(asm::encode_mov_reg(0, 19));
    a.syscall(SYS_CLOSE);
    a.b(epilogue);

    // ── Found: close the file, attach the segment ─────────────────────────
    a.bind(found);
    a.emit(asm::encode_mov_reg(0, 19));
    a.syscall(SYS_CLOSE);
    // shmat(shmid, NULL, 0); SYS_shmat = 196 on ARM64. An error is a negative result
    // (-errno), which must not be stored as the pointer: the trampolines only test for 0.
    a.emit(asm::encode_mov_reg(0, 24));
    a.emit(asm::encode_movz(1, 0));
    a.emit(asm::encode_movz(2, 0));
    a.syscall(SYS_SHMAT);
    a.tbnz(0, 63, epilogue);
    a.emit(asm::encode_mov_reg(19, 0));

    // ── A shared object: move the map into the object's own image ─────────
    if let Some(hole) = map_hole {
        let keep = a.label();
        // mremap(attached, 0, MAP_SIZE, MREMAP_MAYMOVE | MREMAP_FIXED, hole): with an old
        // size of 0, a second mapping of the same shared memory. x0 is the first one still.
        a.emit(asm::encode_movz(1, 0));
        a.mov32(2, MAP_SIZE);
        a.emit(asm::encode_movz(3, 3));
        a.adr_va(4, hole)?;
        a.syscall(SYS_MREMAP);
        // Refused (-errno): the map stays where it was attached.
        a.tbnz(0, 63, keep);
        // Detach the first mapping, all of it; the buffer register x21 is free by now.
        a.emit(asm::encode_mov_reg(21, 0));
        a.emit(asm::encode_mov_reg(0, 19));
        a.syscall(SYS_SHMDT);
        a.emit(asm::encode_mov_reg(19, 21));
        a.bind(keep);
    }

    // ── Store shm_ptr at data_va and clear prev_loc ───────────────────────
    // (PC-relative, so it is PIE-safe)
    a.adr_va(20, data_va)?;
    a.emit(asm::encode_str_reg(19, 20));
    a.emit(asm::encode_strh_zero(20, PREV_LOC_OFFSET as u32));
    Ok(())
}

// ============================================================
// Forkserver assembly for ARM64
// ============================================================

/// Emit the AFL forkserver loop in ARM64 assembly.
///
/// Protocol:
/// 1. Write the 4-byte "hello" (`FORKSERVER_HELLO`) to FORKSRV_FD+1 (fd=199). If that fails nobody is
///    listening: continue at `done` without a forkserver. [persistent] Otherwise set the
///    `active` flag: a fuzzer drives this process and every child forked from it.
/// 2. Loop:
///    a. Read 4-byte control from FORKSRV_FD (fd=198); anything but 4 bytes (the fuzzer
///    closed the pipe) ends the forkserver, [persistent] and with it a child that is
///    parked between iterations.
///    b. [persistent] if the child stopped itself at the end of its iteration, resume it
///    with SIGCONT instead of forking
///    c. Fork (clone(SIGCHLD)); a failure ends the forkserver with status 1
///    d. Child: close the pipes and continue at `done`
///    e. Parent: write child_pid (4 bytes) to fd=199
///    f. Parent: wait4(child_pid, &status, WUNTRACED when persistent, NULL)
///    g. [persistent] a stopped child is reported as a normal end (status 0)
///    h. Parent: write the status (4 bytes) to fd=199, loop back to a.
///
/// `persistent_data_va` is the persistent-mode data area, when the process is run in
/// persistent mode (the child parks itself between iterations).
///
/// Registers: x0-x4 and x8 for system calls, x9/x10 as scratch, x27 holds the child pid
/// (the caller has saved the callee-saved registers). The caller has allocated 16 bytes at
/// `[sp]`: `[sp]` holds the 4-byte hello, command and pid, `[sp+8]` the wait status.
fn emit_forkserver(a: &mut Asm, persistent_data_va: Option<u64>, done: Label) -> Result<()> {
    let fork_loop = a.label();
    let do_fork = a.label();
    let do_wait = a.label();
    let not_stopped = a.label();
    let report = a.label();
    let child = a.label();
    let exit_eof = a.label();
    let exit_fork_failed = a.label();

    // write(FORKSRV_FD + 1, sp + offset, 4)
    let write_word = |a: &mut Asm, offset: u32| {
        a.mov32(0, FORKSRV_FD + 1);
        a.emit(asm::encode_add_imm(1, 31, offset));
        a.emit(asm::encode_movz(2, 4));
        a.syscall(SYS_WRITE);
    };

    // Hello. A negative result means the pipes do not exist: the program was started by
    // hand, run it without a forkserver.
    // The greeting tells AFL++ how large the coverage map is (see `FORKSERVER_HELLO`).
    a.emit(asm::encode_movz(27, 0));
    a.mov32(9, crate::trampoline::FORKSERVER_HELLO);
    a.emit(asm::encode_str_sp_imm(9, 0));
    write_word(a, 0);
    a.tbnz(0, 63, done);

    // A fuzzer answered, so this process and every child forked from it is driven by a
    // forkserver. Only then may the persistent wrapper stop itself between iterations: run
    // by hand, nobody would ever resume it.
    if let Some(pd_va) = persistent_data_va {
        a.adr_va(9, pd_va)?;
        a.emit(asm::encode_movz(10, 1));
        a.emit(asm::encode_strb_imm(10, 9, PD_ACTIVE as u32));
    }

    a.bind(fork_loop);

    // read(FORKSRV_FD, sp, 4): the go from the fuzzer. Anything but four bytes means the
    // fuzzer is gone.
    a.mov32(0, FORKSRV_FD);
    a.emit(asm::encode_add_imm(1, 31, 0));
    a.emit(asm::encode_movz(2, 4));
    a.syscall(SYS_READ);
    a.emit(asm::encode_cmp_imm(0, 4));
    a.b_cond(COND_NE, exit_eof);

    if let Some(pd_va) = persistent_data_va {
        // A child parked between iterations is resumed, not replaced.
        a.adr_va(9, pd_va)?;
        a.emit(asm::encode_ldrb_imm(10, 9, PD_CHILD_STOPPED as u32));
        a.cbz_w(10, do_fork);
        a.emit(asm::encode_mov_reg(0, 27));
        a.emit(asm::encode_movz(1, SIGCONT as u16));
        a.syscall(SYS_KILL);
        a.emit(asm::encode_str_sp_imm(27, 0));
        write_word(a, 0);
        a.b(do_wait);
    }

    // Fork via clone(SIGCHLD, 0, 0, 0, 0): AArch64 has no fork().
    a.bind(do_fork);
    a.emit(asm::encode_movz(0, SIGCHLD as u16));
    a.emit(asm::encode_movz(1, 0));
    a.emit(asm::encode_movz(2, 0));
    a.emit(asm::encode_movz(3, 0));
    a.emit(asm::encode_movz(4, 0));
    a.syscall(SYS_CLONE);
    // A negative result is an error (-errno): there is no child.
    a.tbnz(0, 63, exit_fork_failed);
    a.emit(asm::encode_mov_reg(27, 0));
    a.cbz(27, child);

    // Parent: tell the fuzzer the pid, wait for the child.
    a.emit(asm::encode_str_sp_imm(27, 0));
    write_word(a, 0);

    a.bind(do_wait);
    a.emit(asm::encode_mov_reg(0, 27));
    a.emit(asm::encode_add_imm(1, 31, 8)); // &status
    // WUNTRACED (2): a persistent child stops itself between iterations.
    a.emit(asm::encode_movz(
        2,
        if persistent_data_va.is_some() { 2 } else { 0 },
    ));
    a.emit(asm::encode_movz(3, 0));
    a.syscall(SYS_WAIT4);

    if let Some(pd_va) = persistent_data_va {
        // WIFSTOPPED: (status & 0xFF) == 0x7F
        a.emit(asm::encode_ldr_w_imm(10, 31, 8));
        a.emit(asm::encode_and_w_0xff(10, 10));
        a.emit(asm::encode_cmp_w_imm(10, 0x7F));
        a.b_cond(COND_NE, not_stopped);
        // The child is parked: the iteration is over, report it as a normal end.
        a.adr_va(9, pd_va)?;
        a.emit(asm::encode_movz(10, 1));
        a.emit(asm::encode_strb_imm(10, 9, PD_CHILD_STOPPED as u32));
        a.emit(asm::encode_str_sp_imm(31, 8)); // status = 0
        a.b(report);
        a.bind(not_stopped);
        a.adr_va(9, pd_va)?;
        a.emit(asm::encode_strb_imm(31, 9, PD_CHILD_STOPPED as u32));
    }

    a.bind(report);
    write_word(a, 8);
    a.b(fork_loop);

    // Child: the pipes belong to the forkserver.
    a.bind(child);
    a.mov32(0, FORKSRV_FD);
    a.syscall(SYS_CLOSE);
    a.mov32(0, FORKSRV_FD + 1);
    a.syscall(SYS_CLOSE);
    a.b(done);

    // The fuzzer closed the control pipe: this process has nothing left to do. Running the
    // target here would execute it outside the fuzzer's control.
    a.bind(exit_eof);
    if let Some(pd_va) = persistent_data_va {
        // A persistent child may be parked in SIGSTOP, and nobody else will ever resume or
        // collect it: kill it (x27 still holds its pid). Only then: before the first fork
        // x27 is zero, and after a child has exited its pid may be another process's.
        let no_parked_child = a.label();
        a.adr_va(9, pd_va)?;
        a.emit(asm::encode_ldrb_imm(10, 9, PD_CHILD_STOPPED as u32));
        a.cbz_w(10, no_parked_child);
        a.emit(asm::encode_mov_reg(0, 27));
        a.emit(asm::encode_movz(1, SIGKILL as u16));
        a.syscall(SYS_KILL);
        a.bind(no_parked_child);
    }
    a.emit(asm::encode_movz(0, 0));
    a.syscall(SYS_EXIT_GROUP);

    // No child can be created. Exit non-zero: the fuzzer sees the status pipe close.
    a.bind(exit_fork_failed);
    a.emit(asm::encode_movz(0, 1));
    a.syscall(SYS_EXIT_GROUP);

    Ok(())
}

// ============================================================
// Persistent wrapper for ELF AArch64
// ============================================================

/// Persistent data layout. The first eight bytes are the fields every architecture shares
/// (`PD_*` in `crate::trampoline`, which the patcher uses too); the rest is AArch64's. The
/// wrapper and the forkserver take every offset from these constants, and the size is
/// checked against what the patcher reserves, so they cannot drift apart.
///
/// | offset | field                                                              |
/// |-------:|--------------------------------------------------------------------|
/// |      0 | `first_pass` (u8, starts at 1)                                     |
/// |      1 | `child_stopped` (u8): the forkserver's child is parked in SIGSTOP  |
/// |      2 | `forkserver_started` (u8): the deferred forkserver has run         |
/// |      3 | `active` (u8): a fuzzer answered the forkserver handshake          |
/// |      4 | `counter` (u32): iterations left in this process                   |
/// |      8 | saved sp                                                           |
/// |     16 | saved x30                                                          |
/// |     24 | saved x0..x8 (9 x u64)                                             |
/// |     96 | saved FPCR (u64)                                                   |
/// |    104 | saved FPSR (u64)                                                   |
/// |    112 | saved v0..v7 (8 x 16 bytes)                                        |
const PD_SAVE_SP: u32 = 8;
const PD_SAVE_LR: u32 = PD_SAVE_SP + 8;
const PD_SAVE_ARGS: u32 = PD_SAVE_LR + 8;
/// The general-purpose registers a function receives from its caller: x0-x7 hold arguments,
/// x8 the address a function that returns a large structure writes its result to.
const SAVED_ARGS: u32 = 9;
const PD_SAVE_FPCR: u32 = PD_SAVE_ARGS + SAVED_ARGS * 8;
const PD_SAVE_FPSR: u32 = PD_SAVE_FPCR + 8;
const PD_SAVE_VECTORS: u32 = PD_SAVE_FPSR + 8;
/// v0-v7 hold the floating-point and vector arguments.
const SAVED_VECTORS: u32 = 8;
/// Size of the area: where the wrapper's use of it ends.
const PD_END: u32 = PD_SAVE_VECTORS + SAVED_VECTORS * 16;

// The AArch64 fields start behind the shared ones.
const _: () = assert!(PD_SAVE_SP as u64 >= PD_COUNTER + 4);
// The vector registers are stored in pairs, at offsets that are multiples of 16.
const _: () = assert!(PD_SAVE_VECTORS.is_multiple_of(16) && SAVED_VECTORS.is_multiple_of(2));
// The ELF patcher reserves `PERSISTENT_DATA_SIZE` bytes for the area, whatever the
// architecture, and puts the hook data right behind it: the layout has to fit.
const _: () = assert!(PD_END as u64 <= crate::trampoline::PERSISTENT_DATA_SIZE);

/// Generate a persistent mode wrapper for ELF AArch64 binaries.
///
/// Ported from the macOS AArch64 version in `macho_trampoline.rs`, adapted for Linux:
/// - Linux syscall convention: x8 = syscall number, SVC #0
/// - Linux has no fork() on ARM64: use clone(SIGCHLD, 0, 0, 0, 0) via SYS_CLONE=220
/// - Linux SIGSTOP = 19 (macOS = 17)
/// - x0 = return value after clone: 0 in child, pid in parent (no x1 trick like macOS)
///
/// Every reference to the data areas is an `ADRP` + `ADD`, so the areas may be anywhere in
/// +-4 GiB; the segment holding them can be much larger than the 1 MiB `ADR` reaches.
///
/// The persistent behaviour (the loop, stopping between iterations) only applies when a
/// fuzzer drives the process: the forkserver sets the `active` flag once its hello was
/// taken. Otherwise the wrapper runs the displaced instructions and carries on, with every
/// register as it found it, so a binary run by hand behaves like the original.
pub fn generate_persistent_wrapper_aarch64(
    params: &crate::trampoline::PersistentWrapperParams,
) -> Result<PersistentWrapper> {
    let wrapper_va = params.wrapper_va;
    let persistent_data_va = params.persistent_data_va;
    let data_va = params.data_va;
    let persistent_addr = params.persistent_addr;
    let displaced_len = params.displaced_len;
    let persistent_count = params.persistent_count;
    if displaced_len == 0
        || !displaced_len.is_multiple_of(4)
        || params.displaced_bytes.len() < displaced_len
    {
        anyhow::bail!(
            "persistent wrapper: the {displaced_len}-byte window at 0x{persistent_addr:x} \
             does not hold whole instructions ({} bytes available)",
            params.displaced_bytes.len()
        );
    }
    let return_va = persistent_addr + displaced_len as u64;

    let mut a = Asm::new(wrapper_va);
    let persistent_section = a.label();
    let driven = a.label();
    let setup_and_run = a.label();
    let displaced = a.label();
    let iteration_boundary = a.label();
    let exit_child = a.label();

    // x0-x8 <-> the save area; x9 must hold the address of the persistent data.
    let save_args = |a: &mut Asm| {
        for reg in 0..SAVED_ARGS {
            a.emit(asm::encode_str_imm_base(reg, 9, PD_SAVE_ARGS + reg * 8));
        }
    };
    let load_args = |a: &mut Asm| {
        for reg in 0..SAVED_ARGS {
            a.emit(asm::encode_ldr_imm(reg, 9, PD_SAVE_ARGS + reg * 8));
        }
    };

    // The wrapper works with x9 and x10. They are temporaries, but a caller may still keep
    // something in them across the call (a compiler that sees the whole function knows it
    // leaves them alone), and a program that is only being run has to find them unchanged:
    // they wait on the stack until it is known whether a fuzzer drives the process.
    a.emit(asm::encode_stp_push(9, 10));

    // === Section 0: Deferred forkserver (optional) ===
    // Runs once, the first time the wrapper is entered, in the process that every test
    // case is forked from.
    if params.include_forkserver {
        let done = a.label();
        a.adr_va(9, persistent_data_va)?;
        a.emit(asm::encode_ldrb_imm(10, 9, PD_FS_STARTED as u32));
        a.cbnz_w(10, persistent_section);
        a.emit(asm::encode_movz(10, 1));
        a.emit(asm::encode_strb_imm(10, 9, PD_FS_STARTED as u32));

        // The forkserver clobbers the argument registers (system calls, clone's result)
        // and x8 (the system call number): keep them where the child finds them again.
        save_args(&mut a);

        // Save callee-saved regs to stack
        a.emit(asm::encode_sub_sp_imm(160));
        for i in 0..5i32 {
            a.emit(asm::encode_stp_offset(
                (19 + i * 2) as u32,
                (20 + i * 2) as u32,
                i * 16,
            ));
        }
        a.emit(asm::encode_stp_offset(29, 30, 80)); // fp, lr
        a.emit(asm::encode_sub_sp_imm(16)); // scratch space of the forkserver

        emit_forkserver(&mut a, Some(persistent_data_va), done)?;

        // The child (or a process without a fuzzer) continues here.
        a.bind(done);
        a.emit(asm::encode_add_sp_imm(16));
        for i in 0..5i32 {
            a.emit(asm::encode_ldp_offset(
                (19 + i * 2) as u32,
                (20 + i * 2) as u32,
                i * 16,
            ));
        }
        a.emit(asm::encode_ldp_offset(29, 30, 80));
        a.emit(asm::encode_add_sp_imm(160));
        a.adr_va(9, persistent_data_va)?;
        load_args(&mut a);
    }

    // === Section A0: not driven by a fuzzer -> behave like the original function ===
    // Run by hand, or with a bitmap but no forkserver (afl-showmap, --validate), there is
    // nobody to resume a stopped process. Put x9 and x10 back, execute the displaced
    // instructions and carry on: the function returns to its caller.
    a.bind(persistent_section);
    a.adr_va(9, persistent_data_va)?;
    a.emit(asm::encode_ldrb_imm(10, 9, PD_ACTIVE as u32));
    a.cbnz_w(10, driven);
    a.emit(asm::encode_ldp_pop(9, 10));
    a.b(displaced);

    // === Section A: Entry, check first_pass ===
    // From here on the function does not return to its caller, which was the only one
    // that could have had a use for the two saved registers.
    a.bind(driven);
    a.emit(asm::encode_add_sp_imm(16));
    a.emit(asm::encode_ldrb_imm(10, 9, PD_FIRST_PASS as u32));
    a.cbz_w(10, setup_and_run); // not the first pass

    // First pass: first_pass = 0; save SP, LR, the argument registers and x8 so that every
    // iteration calls the function the way it was called the first time.
    a.emit(asm::encode_strb_imm(31, 9, PD_FIRST_PASS as u32));
    a.emit(asm::encode_add_from_sp(10, 0)); // x10 = sp ("mov x10, sp" would copy xzr)
    a.emit(asm::encode_str_imm_base(10, 9, PD_SAVE_SP));
    a.emit(asm::encode_str_imm_base(30, 9, PD_SAVE_LR));
    save_args(&mut a);
    // The same for v0-v7, FPCR and FPSR. The vector registers carry floating-point and
    // vector arguments, and the function leaves them different (a result in v0, say); it
    // may set a rounding mode in FPCR, and its arithmetic raises exception flags in FPSR.
    a.emit(asm::encode_mrs(10, asm::SYSREG_FPCR));
    a.emit(asm::encode_str_imm_base(10, 9, PD_SAVE_FPCR));
    a.emit(asm::encode_mrs(10, asm::SYSREG_FPSR));
    a.emit(asm::encode_str_imm_base(10, 9, PD_SAVE_FPSR));
    for n in (0..SAVED_VECTORS).step_by(2) {
        let offset = (PD_SAVE_VECTORS + n * 16) as i32;
        a.emit(asm::encode_stp_q_offset(n, n + 1, 9, offset));
    }
    a.mov32(10, persistent_count);
    a.emit(asm::encode_str_w_imm_base(10, 9, PD_COUNTER as u32));

    // Start the first iteration with an empty bitmap, as afl-fuzz's own __AFL_LOOP does.
    // What ran before this point (the program's start-up code, when the forkserver sits at
    // the entry point) is not part of the loop, and later iterations do not repeat it:
    // keeping it would make the first execution in a process differ from the rest. The
    // registers are saved; x9 and x10 are free until setup_and_run sets them again.
    let clear_map = a.label();
    let map_done = a.label();
    a.adr_va(9, data_va)?;
    a.emit(asm::encode_ldr_reg(10, 9)); // x10 = the map, 0 when no bitmap is attached
    a.cbz(10, map_done);
    a.mov32(9, MAP_SIZE);
    a.emit(asm::encode_add_reg(9, 10, 9)); // x9 = its end
    a.bind(clear_map);
    a.emit(asm::encode_str_reg(31, 10)); // str xzr, [x10]
    a.emit(asm::encode_add_imm(10, 10, 8));
    a.emit(asm::encode_cmp_reg(10, 9));
    a.b_cond(COND_LO, clear_map);
    a.bind(map_done);

    // === Section B: .setup_and_run ===
    a.bind(setup_and_run);
    // Every iteration, the first as well as a resumed one, starts with no previous
    // location. Resetting only on resume made the first edge of the first execution in a
    // process differ from all later ones, which the fuzzer reads as unstable coverage.
    a.adr_va(9, data_va + PREV_LOC_OFFSET)?;
    a.emit(asm::encode_strh_zero(9, 0));
    // The function returns to the iteration boundary.
    a.adr(30, iteration_boundary);
    a.adr_va(9, persistent_data_va)?;
    load_args(&mut a);

    // The displaced instructions, relocated: a PC-relative one that cannot reach its target
    // from here would compute a different address, so that is an error.
    a.bind(displaced);
    for i in 0..displaced_len / 4 {
        let at = i * 4;
        let raw = u32::from_le_bytes([
            params.displaced_bytes[at],
            params.displaced_bytes[at + 1],
            params.displaced_bytes[at + 2],
            params.displaced_bytes[at + 3],
        ]);
        let original_va = persistent_addr + at as u64;
        let new_va = a.va();
        let word = if is_pc_relative(raw) {
            relocate_pc_relative(raw, original_va, new_va).map_err(|e| {
                anyhow::anyhow!(
                    "persistent wrapper: cannot relocate the instruction 0x{raw:08x} at \
                     0x{original_va:x} to 0x{new_va:x}: {e}"
                )
            })?
        } else {
            raw
        };
        a.emit(word.to_le_bytes());
    }
    // Back into the function, after the displaced instructions.
    a.b_to(return_va)
        .map_err(|e| anyhow::anyhow!("persistent wrapper cannot reach the function: {e}"))?;

    // === Section C: iteration_boundary (the function returned) ===
    a.bind(iteration_boundary);
    a.adr_va(9, persistent_data_va)?;
    a.emit(asm::encode_ldr_w_imm(10, 9, PD_COUNTER as u32));
    a.emit(asm::encode_subs_w_imm(10, 10, 1));
    a.emit(asm::encode_str_w_imm_base(10, 9, PD_COUNTER as u32));
    a.b_cond(COND_EQ, exit_child);

    // kill(getpid(), SIGSTOP): wait here until the forkserver resumes the process.
    a.syscall(SYS_GETPID);
    a.emit(asm::encode_movz(1, SIGSTOP as u16));
    a.syscall(SYS_KILL);

    // After SIGCONT: put v0-v7, FPCR and FPSR back, so that the next iteration starts with
    // the floating-point state the function was first called with.
    a.adr_va(9, persistent_data_va)?;
    a.emit(asm::encode_ldr_imm(10, 9, PD_SAVE_FPCR));
    a.emit(asm::encode_msr(asm::SYSREG_FPCR, 10));
    a.emit(asm::encode_ldr_imm(10, 9, PD_SAVE_FPSR));
    a.emit(asm::encode_msr(asm::SYSREG_FPSR, 10));
    for n in (0..SAVED_VECTORS).step_by(2) {
        let offset = (PD_SAVE_VECTORS + n * 16) as i32;
        a.emit(asm::encode_ldp_q_offset(n, n + 1, 9, offset));
    }

    // Restore SP and LR (x0-x8 are restored and prev_loc is reset in setup_and_run)
    a.emit(asm::encode_ldr_imm(10, 9, PD_SAVE_SP));
    a.emit(asm::encode_add_imm(31, 10, 0)); // sp = x10 ("mov sp, x10" would write xzr)
    a.emit(asm::encode_ldr_imm(30, 9, PD_SAVE_LR));
    a.b(setup_and_run);

    // === Section D: .exit_child ===
    a.bind(exit_child);
    a.emit(asm::encode_movz(0, 0));
    a.syscall(SYS_EXIT_GROUP);

    Ok(PersistentWrapper { code: a.finish()? })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relocate_adrp_forward() {
        // ADRP x0, target_page where target_page = (0x1000 & ~0xFFF) + (1 << 12) = 0x2000
        // immhi=0, immlo=01 → imm21=1 → target_page = PC_page + 0x1000
        let rd = 0u32;
        let imm21 = 1u32; // 1 page forward
        let immhi = (imm21 >> 2) & 0x7_FFFF;
        let immlo = imm21 & 0x3;
        let raw = (1u32 << 31) | (immlo << 29) | (0b10000u32 << 24) | (immhi << 5) | rd;

        let original_va = 0x1000u64;
        let new_va = 0x20000u64; // trampoline is further away

        let relocated =
            relocate_pc_relative(raw, original_va, new_va).expect("relocation should succeed");

        // Original target page: (0x1000 & ~0xFFF) + (1 << 12) = 0x1000 + 0x1000 = 0x2000
        // New imm = (0x2000 - (0x20000 & ~0xFFF)) >> 12 = (0x2000 - 0x20000) >> 12 = -0x1E000 >> 12 = -30
        let new_rd = relocated & 0x1F;
        let new_immlo = (relocated >> 29) & 0x3;
        let new_immhi = (relocated >> 5) & 0x7_FFFF;
        let new_imm21 = (new_immhi << 2) | new_immlo;
        let new_imm_signed = sign_extend(new_imm21, 21);

        assert_eq!(new_rd, rd);
        let result_page = ((new_va & !0xFFF) as i64 + (new_imm_signed << 12)) as u64;
        assert_eq!(
            result_page, 0x2000,
            "relocated ADRP must reach original target page"
        );
    }

    #[test]
    fn test_relocate_adrp_backward() {
        // ADRP x1, #-1 (one page backward)
        let rd = 1u32;
        let imm21 = (-1i32 as u32) & 0x1F_FFFF;
        let immhi = (imm21 >> 2) & 0x7_FFFF;
        let immlo = imm21 & 0x3;
        let raw = (1u32 << 31) | (immlo << 29) | (0b10000u32 << 24) | (immhi << 5) | rd;

        let original_va = 0x5000u64;
        let new_va = 0x30000u64;

        let relocated =
            relocate_pc_relative(raw, original_va, new_va).expect("relocation should succeed");

        // Original target page: (0x5000 & ~0xFFF) + (-1 << 12) = 0x5000 - 0x1000 = 0x4000
        let new_immlo = (relocated >> 29) & 0x3;
        let new_immhi = (relocated >> 5) & 0x7_FFFF;
        let new_imm21 = (new_immhi << 2) | new_immlo;
        let new_imm_signed = sign_extend(new_imm21, 21);
        let result_page = ((new_va & !0xFFF) as i64 + (new_imm_signed << 12)) as u64;
        assert_eq!(
            result_page, 0x4000,
            "relocated ADRP must reach original target page"
        );
    }

    #[test]
    fn test_relocate_b() {
        // B +0x100 (64 instructions forward)
        let imm26 = (0x100i32 / 4) as u32 & 0x03FF_FFFF;
        let raw = 0x1400_0000u32 | imm26;

        let original_va = 0x1000u64;
        let new_va = 0x20000u64;

        let relocated =
            relocate_pc_relative(raw, original_va, new_va).expect("relocation should succeed");

        // Original target: 0x1000 + 0x100 = 0x1100
        // New offset: 0x1100 - 0x20000 = -0x1EF00
        let new_imm26 = relocated & 0x03FF_FFFF;
        let new_offset = sign_extend(new_imm26, 26) * 4;
        let result_target = (new_va as i64 + new_offset) as u64;
        assert_eq!(
            result_target, 0x1100,
            "relocated B must reach original target"
        );
    }

    #[test]
    fn test_relocate_bl() {
        // BL -0x200 (backward)
        let imm26 = ((-0x200i32) / 4) as u32 & 0x03FF_FFFF;
        let raw = 0x9400_0000u32 | imm26;

        let original_va = 0x2000u64;
        let new_va = 0x30000u64;

        let relocated =
            relocate_pc_relative(raw, original_va, new_va).expect("relocation should succeed");

        // Original target: 0x2000 - 0x200 = 0x1E00
        let new_imm26 = relocated & 0x03FF_FFFF;
        let new_offset = sign_extend(new_imm26, 26) * 4;
        let result_target = (new_va as i64 + new_offset) as u64;
        assert_eq!(
            result_target, 0x1E00,
            "relocated BL must reach original target"
        );
        assert_eq!(relocated & 0xFC00_0000, 0x9400_0000, "must remain BL");
    }

    #[test]
    fn test_relocate_adr() {
        // ADR x2, +0x80
        let rd = 2u32;
        let imm21 = 0x80u32;
        let immhi = (imm21 >> 2) & 0x7_FFFF;
        let immlo = imm21 & 0x3;
        let raw = (immlo << 29) | (0b10000u32 << 24) | (immhi << 5) | rd;

        let original_va = 0x1000u64;
        let new_va = 0x20000u64;

        let relocated =
            relocate_pc_relative(raw, original_va, new_va).expect("relocation should succeed");

        // Original target: 0x1000 + 0x80 = 0x1080
        let new_immlo = (relocated >> 29) & 0x3;
        let new_immhi = (relocated >> 5) & 0x7_FFFF;
        let new_imm21 = (new_immhi << 2) | new_immlo;
        let new_offset = sign_extend(new_imm21, 21);
        let result_target = (new_va as i64 + new_offset) as u64;
        assert_eq!(
            result_target, 0x1080,
            "relocated ADR must reach original target"
        );
    }

    #[test]
    fn test_relocate_ldr_literal() {
        // LDR x3, +0x40 (PC-relative literal load)
        let rt = 3u32;
        let imm19 = (0x40i32 / 4) as u32 & 0x7_FFFF;
        // opc=01 (64-bit), V=0 → 0x58000000
        let raw = 0x5800_0000u32 | (imm19 << 5) | rt;

        let original_va = 0x1000u64;
        let new_va = 0x20000u64;

        let relocated =
            relocate_pc_relative(raw, original_va, new_va).expect("relocation should succeed");

        // Original target: 0x1000 + 0x40 = 0x1040
        let new_imm19 = (relocated >> 5) & 0x7_FFFF;
        let new_offset = sign_extend(new_imm19, 19) * 4;
        let result_target = (new_va as i64 + new_offset) as u64;
        assert_eq!(
            result_target, 0x1040,
            "relocated LDR literal must reach original target"
        );
    }

    #[test]
    fn test_relocate_bcond() {
        // B.EQ +0x20
        let imm19 = (0x20i32 / 4) as u32 & 0x7_FFFF;
        let raw = 0x5400_0000u32 | (imm19 << 5); // cond=EQ (0)

        let original_va = 0x1000u64;
        let new_va = 0x20000u64;

        let relocated =
            relocate_pc_relative(raw, original_va, new_va).expect("relocation should succeed");

        let new_imm19 = (relocated >> 5) & 0x7_FFFF;
        let new_offset = sign_extend(new_imm19, 19) * 4;
        let result_target = (new_va as i64 + new_offset) as u64;
        assert_eq!(
            result_target, 0x1020,
            "relocated B.EQ must reach original target"
        );
        assert_eq!(relocated & 0xF, 0x0, "condition code must be preserved");
    }

    #[test]
    fn test_relocate_cbz() {
        // CBZ x5, +0x30
        let rt = 5u32;
        let imm19 = (0x30i32 / 4) as u32 & 0x7_FFFF;
        let raw = 0xB400_0000u32 | (imm19 << 5) | rt;

        let original_va = 0x1000u64;
        let new_va = 0x20000u64;

        let relocated =
            relocate_pc_relative(raw, original_va, new_va).expect("relocation should succeed");

        let new_imm19 = (relocated >> 5) & 0x7_FFFF;
        let new_offset = sign_extend(new_imm19, 19) * 4;
        let result_target = (new_va as i64 + new_offset) as u64;
        assert_eq!(
            result_target, 0x1030,
            "relocated CBZ must reach original target"
        );
        assert_eq!(relocated & 0x1F, rt, "register must be preserved");
    }

    #[test]
    fn test_relocate_tbz() {
        // TBZ x7, #3, +0x10
        // TBZ range is ±32 KiB, so keep VAs close together
        let rt = 7u32;
        let b40 = 3u32; // bit number
        let imm14 = (0x10i32 / 4) as u32 & 0x3FFF;
        // TBZ: b5=0, op=0 → 0x36000000
        let raw = 0x3600_0000u32 | (b40 << 19) | (imm14 << 5) | rt;

        let original_va = 0x1000u64;
        let new_va = 0x2000u64; // close enough for ±32 KiB range

        let relocated =
            relocate_pc_relative(raw, original_va, new_va).expect("relocation should succeed");

        let new_imm14 = (relocated >> 5) & 0x3FFF;
        let new_offset = sign_extend(new_imm14, 14) * 4;
        let result_target = (new_va as i64 + new_offset) as u64;
        assert_eq!(
            result_target, 0x1010,
            "relocated TBZ must reach original target"
        );
        assert_eq!(
            (relocated >> 19) & 0x1F,
            b40,
            "bit number must be preserved"
        );
        assert_eq!(relocated & 0x1F, rt, "register must be preserved");
    }

    #[test]
    fn test_is_pc_relative_detection() {
        // ADRP x0, #0
        assert!(is_pc_relative(0x9000_0000));
        // ADR x0, #0
        assert!(is_pc_relative(0x1000_0000));
        // B #0
        assert!(is_pc_relative(0x1400_0000));
        // BL #0
        assert!(is_pc_relative(0x9400_0000));
        // B.EQ #0
        assert!(is_pc_relative(0x5400_0000));
        // CBZ x0, #0
        assert!(is_pc_relative(0xB400_0000));
        // TBZ x0, #0, #0
        assert!(is_pc_relative(0x3600_0000));

        // Non-PC-relative: MOV x0, x1 (ORR x0, xzr, x1)
        assert!(!is_pc_relative(0xAA01_03E0));
        // NOP
        assert!(!is_pc_relative(0xD503_201F));
        // STP x29, x30, [sp, #-16]!
        assert!(!is_pc_relative(0xA9BF_7BFD));
    }

    #[test]
    fn test_encode_sub_sp_imm_small() {
        // SUB sp, sp, #96 (fits in 12 bits, no shift)
        let bytes = asm::encode_sub_sp_imm(96);
        let word = u32::from_le_bytes(bytes);
        let sh = (word >> 22) & 1;
        let imm12 = (word >> 10) & 0xFFF;
        assert_eq!(sh, 0, "sh should be 0 for small immediate");
        assert_eq!(imm12, 96, "imm12 should be 96");
    }

    #[test]
    fn test_encode_sub_sp_imm_4096() {
        // SUB sp, sp, #4096 = SUB sp, sp, #1, LSL #12
        let bytes = asm::encode_sub_sp_imm(4096);
        let word = u32::from_le_bytes(bytes);
        let sh = (word >> 22) & 1;
        let imm12 = (word >> 10) & 0xFFF;
        assert_eq!(sh, 1, "sh should be 1 for 4096");
        assert_eq!(imm12, 1, "imm12 should be 1 (4096 >> 12)");
    }

    #[test]
    fn test_encode_add_sp_imm_4096() {
        // ADD sp, sp, #4096 = ADD sp, sp, #1, LSL #12
        let bytes = asm::encode_add_sp_imm(4096);
        let word = u32::from_le_bytes(bytes);
        let sh = (word >> 22) & 1;
        let imm12 = (word >> 10) & 0xFFF;
        assert_eq!(sh, 1, "sh should be 1 for 4096");
        assert_eq!(imm12, 1, "imm12 should be 1");
    }

    #[test]
    fn test_relocate_identity() {
        // If original_va == new_va, instruction should be unchanged
        let imm26 = 0x40u32;
        let raw = 0x1400_0000u32 | imm26;
        let relocated =
            relocate_pc_relative(raw, 0x1000, 0x1000).expect("identity relocation should succeed");
        assert_eq!(
            relocated, raw,
            "identity relocation should produce same instruction"
        );
    }

    // ── Branch island helper tests ────────────────────────────────────

    #[test]
    fn test_compute_branch_target() {
        // TBZ x7, #3, +0x10
        let rt = 7u32;
        let b40 = 3u32;
        let imm14 = (0x10i32 / 4) as u32 & 0x3FFF;
        let tbz = 0x3600_0000u32 | (b40 << 19) | (imm14 << 5) | rt;
        assert_eq!(compute_branch_target(tbz, 0x1000), Some(0x1010));

        // TBNZ x0, #0, -0x20
        let imm14_neg = ((-0x20i32 / 4) as u32) & 0x3FFF;
        let tbnz = 0x3700_0000u32 | (imm14_neg << 5);
        assert_eq!(compute_branch_target(tbnz, 0x1000), Some(0x0FE0));

        // CBZ x5, +0x30
        let imm19 = (0x30i32 / 4) as u32 & 0x7_FFFF;
        let cbz = 0xB400_0000u32 | (imm19 << 5) | 5;
        assert_eq!(compute_branch_target(cbz, 0x1000), Some(0x1030));

        // CBNZ w2, -0x10
        let imm19_neg = ((-0x10i32 / 4) as u32) & 0x7_FFFF;
        let cbnz = 0x3500_0000u32 | (imm19_neg << 5) | 2;
        assert_eq!(compute_branch_target(cbnz, 0x2000), Some(0x1FF0));

        // B.EQ +0x20
        let imm19_beq = (0x20i32 / 4) as u32 & 0x7_FFFF;
        let beq = 0x5400_0000u32 | (imm19_beq << 5); // cond=EQ (0)
        assert_eq!(compute_branch_target(beq, 0x1000), Some(0x1020));

        // B/BL return None — islands can't extend their ±128 MiB range
        let imm26 = (0x100i32 / 4) as u32 & 0x03FF_FFFF;
        let b = 0x1400_0000u32 | imm26;
        assert_eq!(
            compute_branch_target(b, 0x1000),
            None,
            "B should return None (islands can't help)"
        );

        let imm26_bl = ((-0x200i32) / 4) as u32 & 0x03FF_FFFF;
        let bl = 0x9400_0000u32 | imm26_bl;
        assert_eq!(
            compute_branch_target(bl, 0x2000),
            None,
            "BL should return None (islands can't help)"
        );

        // Non-branch PC-relative: islands can't help these either
        assert_eq!(compute_branch_target(0x9000_0000, 0x1000), None, "ADRP");
        assert_eq!(compute_branch_target(0x1000_0000, 0x1000), None, "ADR");
        assert_eq!(
            compute_branch_target(0x5800_0000, 0x1000),
            None,
            "LDR literal"
        );

        // Non-PC-relative: definitely None
        assert_eq!(compute_branch_target(0xD503_201F, 0x1000), None, "NOP");
        assert_eq!(
            compute_branch_target(0xAA01_03E0, 0x1000),
            None,
            "MOV x0, x1"
        );
    }

    #[test]
    fn test_rewrite_branch_to_island() {
        // TBZ x7, #3, original_offset → rewrite to +8
        let rt = 7u32;
        let b40 = 3u32;
        let imm14 = (0x100i32 / 4) as u32 & 0x3FFF;
        let tbz = 0x3600_0000u32 | (b40 << 19) | (imm14 << 5) | rt;

        let rewritten = rewrite_branch_to_island(tbz, 8);
        // Check register preserved
        assert_eq!(rewritten & 0x1F, rt, "TBZ register must be preserved");
        // Check bit number preserved
        assert_eq!(
            (rewritten >> 19) & 0x1F,
            b40,
            "TBZ bit number must be preserved"
        );
        // Check opcode preserved (b5=0, op=0 → TBZ)
        assert_eq!(
            rewritten & 0xFF00_0000,
            0x3600_0000,
            "TBZ opcode must be preserved"
        );
        // Check new offset = +8 bytes = +2 instructions
        let new_imm14 = (rewritten >> 5) & 0x3FFF;
        assert_eq!(new_imm14, 2, "TBZ should branch +2 instructions (+8 bytes)");

        // TBNZ x0, #5, original → rewrite to +8
        let tbnz = 0x3700_0000u32 | (5u32 << 19) | (0x40u32 << 5); // Rt = x0
        let rewritten_tbnz = rewrite_branch_to_island(tbnz, 8);
        assert_eq!(
            rewritten_tbnz & 0xFF00_0000,
            0x3700_0000,
            "TBNZ opcode preserved"
        );
        assert_eq!(
            (rewritten_tbnz >> 19) & 0x1F,
            5,
            "TBNZ bit number preserved"
        );
        assert_eq!((rewritten_tbnz >> 5) & 0x3FFF, 2, "TBNZ offset = +2 insns");

        // CBZ x5 → rewrite to +8
        let cbz = 0xB400_0000u32 | (0x100u32 << 5) | 5;
        let rewritten_cbz = rewrite_branch_to_island(cbz, 8);
        assert_eq!(
            rewritten_cbz & 0xFF00_0000,
            0xB400_0000,
            "CBZ opcode preserved"
        );
        assert_eq!(rewritten_cbz & 0x1F, 5, "CBZ register preserved");
        assert_eq!((rewritten_cbz >> 5) & 0x7_FFFF, 2, "CBZ offset = +2 insns");

        // CBNZ w2 → rewrite to +8
        let cbnz = 0x3500_0000u32 | (0x80u32 << 5) | 2;
        let rewritten_cbnz = rewrite_branch_to_island(cbnz, 8);
        assert_eq!(
            rewritten_cbnz & 0xFF00_0000,
            0x3500_0000,
            "CBNZ opcode preserved"
        );
        assert_eq!(rewritten_cbnz & 0x1F, 2, "CBNZ register preserved");
        assert_eq!(
            (rewritten_cbnz >> 5) & 0x7_FFFF,
            2,
            "CBNZ offset = +2 insns"
        );

        // B.NE → rewrite to +8
        let bne = 0x5400_0000u32 | (0x200u32 << 5) | 0x1; // cond=NE
        let rewritten_bne = rewrite_branch_to_island(bne, 8);
        assert_eq!(rewritten_bne & 0xF, 0x1, "B.NE condition code preserved");
        assert_eq!((rewritten_bne >> 5) & 0x7_FFFF, 2, "B.NE offset = +2 insns");
    }

    /// A patch takes the place of one instruction. Two words were once moved as one where
    /// the first was an `adrp`; whatever came into the code at the second found padding.
    #[test]
    fn a_window_of_more_than_one_instruction_is_refused() {
        let adrp_x0 = 0x9000_0000u32;
        let add_x0_x0_16 = 0x9100_4000u32;
        let generator = AArch64TrampolineGenerator::new();
        let block = |words: &[u32], displaced_len: usize| BasicBlock {
            va: 0x1000,
            file_offset: 0x1000,
            displaced_len,
            displaced_bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            block_id: 42,
        };
        let said = generator
            .generate_trampoline(0x80000, 0x82000, &block(&[adrp_x0, add_x0_x0_16], 8))
            .expect_err("two instructions in one window")
            .to_string();
        assert!(said.contains("one instruction"), "{said}");
        assert!(said.contains("8 bytes"), "{said}");
        assert!(said.contains("0x1000"), "{said}");
        // A window that says four bytes and has fewer is none either.
        let mut short = block(&[adrp_x0], 4);
        short.displaced_bytes.truncate(3);
        assert!(
            generator
                .generate_trampoline(0x80000, 0x82000, &short)
                .is_err()
        );
        // The `adrp` alone is what a patch displaces: it is computed again for the place
        // it runs at, and the page is the same.
        let alone = generator
            .generate_trampoline(0x80000, 0x82000, &block(&[adrp_x0], 4))
            .expect("one instruction");
        let words: Vec<u32> = alone
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let back = words.len() - 1;
        let moved = words[back - 1];
        assert_eq!(moved & 0x9F00_001F, 0x9000_0000, "adrp x0: {moved:#010x}");
        let pages = (((moved >> 5) & 0x7_FFFF) << 2 | (moved >> 29) & 3) as i64;
        let pages = (pages << 43) >> 43;
        let at = 0x80000 + 4 * (back as i64 - 1);
        assert_eq!(
            (at & !0xFFF) + (pages << 12),
            0x1000,
            "the page of the block"
        );
        // And the trampoline comes back to the word behind the `adrp`.
        let b = words[back];
        assert_eq!(b & 0xFC00_0000, 0x1400_0000, "{b:#010x}");
        let distance = ((b & 0x03FF_FFFF) as i64) << 38 >> 36;
        assert_eq!(0x80000 + 4 * back as i64 + distance, 0x1004);
    }

    #[test]
    fn test_tbz_branch_island() {
        // Simulate a block with TBZ x7, #3, +0x100 at VA 0x1000.
        // Trampoline is at VA 0x80000 — far enough that TBZ (±32 KiB) can't reach
        // the original target (0x1100) directly, but B (±128 MiB) can.
        let rt = 7u32;
        let b40 = 3u32;
        let imm14 = (0x100i32 / 4) as u32 & 0x3FFF;
        let tbz_raw = 0x3600_0000u32 | (b40 << 19) | (imm14 << 5) | rt;

        let block = BasicBlock {
            va: 0x1000,
            file_offset: 0x1000,
            displaced_len: 4,
            displaced_bytes: tbz_raw.to_le_bytes().to_vec(),
            block_id: 42,
        };

        let tramp_gen = AArch64TrampolineGenerator::new();
        let trampoline_va = 0x80000u64;
        let data_va = trampoline_va + 0x2000; // data area nearby

        let result = tramp_gen.generate_trampoline(trampoline_va, data_va, &block);
        assert!(
            result.is_ok(),
            "trampoline with TBZ island should succeed: {:?}",
            result.err()
        );

        let tramp = result.expect("trampoline with TBZ island should succeed");
        let code = &tramp.code;

        // The trampoline should be 4 bytes larger than a normal one (the island B instruction).
        // Verify the last 4 bytes are a B instruction (island).
        let island_bytes = &code[code.len() - 4..];
        let island_word = u32::from_le_bytes([
            island_bytes[0],
            island_bytes[1],
            island_bytes[2],
            island_bytes[3],
        ]);
        // Should be a B instruction (opcode 0x14xxxxxx or 0x17xxxxxx for negative)
        assert_eq!(
            island_word & 0xFC00_0000,
            0x1400_0000,
            "island must be a B instruction"
        );

        // Verify the island B reaches the original target (0x1100)
        let island_va = trampoline_va + (code.len() - 4) as u64;
        let island_imm26 = island_word & 0x03FF_FFFF;
        let island_offset = sign_extend(island_imm26, 26) * 4;
        let island_target = (island_va as i64 + island_offset) as u64;
        assert_eq!(
            island_target, 0x1100,
            "island B must reach original TBZ target (0x1100)"
        );

        // The second-to-last instruction should be B return_va (0x1004)
        let return_b_bytes = &code[code.len() - 8..code.len() - 4];
        let return_b_word = u32::from_le_bytes([
            return_b_bytes[0],
            return_b_bytes[1],
            return_b_bytes[2],
            return_b_bytes[3],
        ]);
        assert_eq!(
            return_b_word & 0xFC00_0000,
            0x1400_0000,
            "return must be a B instruction"
        );
        let return_b_va = trampoline_va + (code.len() - 8) as u64;
        let return_imm26 = return_b_word & 0x03FF_FFFF;
        let return_offset = sign_extend(return_imm26, 26) * 4;
        let return_target = (return_b_va as i64 + return_offset) as u64;
        assert_eq!(
            return_target, 0x1004,
            "return B must reach block.va + 4 (0x1004)"
        );
    }

    #[test]
    fn test_bcond_branch_island() {
        // B.NE +0x200 at VA 0x2000, trampoline at 0x200000 (2 MiB away — out of ±1 MiB
        // range for B.cond's imm19 field, which covers ±2^18 instructions = ±1 MiB).
        let imm19 = (0x200i32 / 4) as u32 & 0x7_FFFF;
        let bne_raw = 0x5400_0000u32 | (imm19 << 5) | 0x1; // cond=NE

        let block = BasicBlock {
            va: 0x2000,
            file_offset: 0x2000,
            displaced_len: 4,
            displaced_bytes: bne_raw.to_le_bytes().to_vec(),
            block_id: 99,
        };

        let tramp_gen = AArch64TrampolineGenerator::new();
        let trampoline_va = 0x200000u64; // 2 MiB away — exceeds B.cond ±1 MiB range
        let data_va = trampoline_va + 0x2000;

        let result = tramp_gen.generate_trampoline(trampoline_va, data_va, &block);
        assert!(
            result.is_ok(),
            "trampoline with B.NE island should succeed: {:?}",
            result.err()
        );

        let tramp = result.expect("trampoline with B.NE island should succeed");
        let code = &tramp.code;

        // Island is the last instruction
        let island_bytes = &code[code.len() - 4..];
        let island_word = u32::from_le_bytes([
            island_bytes[0],
            island_bytes[1],
            island_bytes[2],
            island_bytes[3],
        ]);
        assert_eq!(island_word & 0xFC00_0000, 0x1400_0000, "island must be B");

        // Verify island reaches original target (0x2200)
        let island_va = trampoline_va + (code.len() - 4) as u64;
        let island_imm26 = island_word & 0x03FF_FFFF;
        let island_offset = sign_extend(island_imm26, 26) * 4;
        let island_target = (island_va as i64 + island_offset) as u64;
        assert_eq!(
            island_target, 0x2200,
            "island B must reach original B.NE target (0x2200)"
        );
    }

    #[test]
    fn test_no_island_for_in_range_branch() {
        // TBZ at VA 0x1000, trampoline at 0x1100 — within ±32 KiB, no island needed
        let rt = 3u32;
        let b40 = 1u32;
        let imm14 = (0x20i32 / 4) as u32 & 0x3FFF;
        let tbz_raw = 0x3600_0000u32 | (b40 << 19) | (imm14 << 5) | rt;

        let block = BasicBlock {
            va: 0x1000,
            file_offset: 0x1000,
            displaced_len: 4,
            displaced_bytes: tbz_raw.to_le_bytes().to_vec(),
            block_id: 10,
        };

        let tramp_gen = AArch64TrampolineGenerator::new();
        let trampoline_va = 0x1100u64; // close — within TBZ range
        let data_va = trampoline_va + 0x100;

        let result = tramp_gen.generate_trampoline(trampoline_va, data_va, &block);
        assert!(
            result.is_ok(),
            "in-range TBZ should not need island: {:?}",
            result.err()
        );

        let tramp = result.expect("trampoline with CBZ island should succeed");
        // Last instruction should be B return_va (no island appended)
        let last_bytes = &tramp.code[tramp.code.len() - 4..];
        let last_word =
            u32::from_le_bytes([last_bytes[0], last_bytes[1], last_bytes[2], last_bytes[3]]);
        assert_eq!(
            last_word & 0xFC00_0000,
            0x1400_0000,
            "last insn should be B (return)"
        );

        // Verify it's the return B targeting 0x1004
        let b_va = trampoline_va + (tramp.code.len() - 4) as u64;
        let b_imm26 = last_word & 0x03FF_FFFF;
        let b_offset = sign_extend(b_imm26, 26) * 4;
        let b_target = (b_va as i64 + b_offset) as u64;
        assert_eq!(b_target, 0x1004, "last B should target return_va (0x1004)");
    }

    // ── Extensive branch island tests ─────────────────────────────────

    /// Helper: build a BasicBlock with a single 4-byte displaced instruction.
    fn make_block(va: u64, raw: u32, block_id: u16) -> BasicBlock {
        BasicBlock {
            va,
            file_offset: va, // file_offset == va for testing
            displaced_len: 4,
            displaced_bytes: raw.to_le_bytes().to_vec(),
            block_id,
        }
    }

    /// Helper: generate a trampoline and return it (panics on error).
    fn gen_trampoline(block_va: u64, raw: u32, trampoline_va: u64) -> Trampoline {
        let tramp_gen = AArch64TrampolineGenerator::new();
        let data_va = trampoline_va + 0x2000;
        let block = make_block(block_va, raw, 42);
        tramp_gen
            .generate_trampoline(trampoline_va, data_va, &block)
            .unwrap_or_else(|e| panic!("generate_trampoline failed: {}", e))
    }

    fn words_of(code: &[u8]) -> Vec<u32> {
        code.as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    /// A load or a store, as far as the trampoline has them: any instruction of the
    /// load/store encoding group.
    fn is_load_or_store(word: u32) -> bool {
        word & 0x0A00_0000 == 0x0800_0000
    }

    /// Erratum 835769 of the Cortex-A53: a 64-bit multiply-accumulate directly behind a
    /// load or a store can give a wrong result, and the compiler of a program never puts
    /// one there. The trampoline put the displaced instruction directly behind the load
    /// that restores its registers: of the 21 such instructions that were displaced in a
    /// busybox built for Debian, 20 stood behind it.
    #[test]
    fn a_multiply_accumulate_does_not_follow_a_load_directly() {
        const NOP: u32 = 0xD503_201F;
        const MADD: u32 = 0x9B02_0C20; // madd x0, x1, x2, x3
        const MSUB: u32 = 0x9B02_8C20; // msub x0, x1, x2, x3
        const UMADDL: u32 = 0x9BA2_0C20; // umaddl x0, w1, w2, x3
        const SMSUBL: u32 = 0x9B22_8C20; // smsubl x0, w1, w2, x3
        for raw in [MADD, MSUB, UMADDL, SMSUBL] {
            assert!(is_mul_accumulate_64(raw), "{raw:#010x}");
            for generator in [
                AArch64TrampolineGenerator::new(),
                AArch64TrampolineGenerator::keeping_below_sp(64),
            ] {
                let block = make_block(0x40_1000, raw, 7);
                let code = generator
                    .generate_trampoline(0x50_0000, 0x50_2000, &block)
                    .unwrap()
                    .code;
                let words = words_of(&code);
                let at = words
                    .iter()
                    .position(|&w| w == raw)
                    .expect("the instruction");
                assert!(
                    !is_load_or_store(words[at - 1]),
                    "{raw:#010x} stands behind {:#010x}",
                    words[at - 1]
                );
                assert_eq!(words[at - 1], NOP);
            }
        }

        // A plain multiply (it adds to the zero register), a 32-bit multiply-accumulate
        // and a multiply for the high half are not affected, and get no NOP.
        const MUL: u32 = 0x9B02_7C20; // mul x0, x1, x2
        const MADD_32: u32 = 0x1B02_0C20; // madd w0, w1, w2, w3
        const UMULH: u32 = 0x9BC2_7C20; // umulh x0, x1, x2
        for raw in [MUL, MADD_32, UMULH] {
            assert!(!is_mul_accumulate_64(raw), "{raw:#010x}");
            let words = words_of(&gen_trampoline(0x40_1000, raw, 0x50_0000).code);
            let at = words
                .iter()
                .position(|&w| w == raw)
                .expect("the instruction");
            assert!(is_load_or_store(words[at - 1]), "{raw:#010x}");
        }
    }

    #[test]
    fn the_coverage_code_steps_over_what_a_program_keeps_below_its_stack_pointer() {
        const NOP: u32 = 0xD503_201F;
        const SUB_SP_64: u32 = 0xD101_03FF; // sub sp, sp, #0x40
        const ADD_SP_64: u32 = 0x9101_03FF; // add sp, sp, #0x40
        const STP_X9_X10: u32 = 0xA9BF_2BE9; // stp x9, x10, [sp, #-0x10]!
        const LDP_X9_X10: u32 = 0xA8C1_2BE9; // ldp x9, x10, [sp], #0x10
        let block = make_block(0x40_1000, NOP, 42);
        let plain = AArch64TrampolineGenerator::new()
            .generate_trampoline(0x50_0000, 0x50_2000, &block)
            .unwrap();
        let go = AArch64TrampolineGenerator::keeping_below_sp(GO_BELOW_SP)
            .generate_trampoline(0x50_0000, 0x50_2000, &block)
            .unwrap();
        let (plain, go) = (words_of(&plain.code), words_of(&go.code));

        // As a rule the registers are saved right below the stack pointer ...
        assert_eq!(plain[0], STP_X9_X10);
        assert!(!plain.contains(&SUB_SP_64) && !plain.contains(&ADD_SP_64));

        // ... and for a Go program 64 bytes further down. The stack pointer is back where
        // it was before the displaced instruction runs.
        assert_eq!(go.len(), plain.len() + 2);
        assert_eq!(go[..2], [SUB_SP_64, STP_X9_X10]);
        let n = go.len();
        assert_eq!(go[n - 4..n - 1], [LDP_X9_X10, ADD_SP_64, NOP]);
        // Everything between is the same code, at the same distance from its data.
        assert_eq!(go[1], plain[0]);
        assert_eq!(go[n - 4], plain[plain.len() - 3]);
    }

    #[test]
    #[should_panic(expected = "steps of 16 bytes")]
    fn the_stack_pointer_stays_aligned() {
        AArch64TrampolineGenerator::keeping_below_sp(8);
    }

    /// Helper: try to generate a trampoline, return the Result.
    fn try_gen_trampoline(block_va: u64, raw: u32, trampoline_va: u64) -> Result<Trampoline> {
        let tramp_gen = AArch64TrampolineGenerator::new();
        let data_va = trampoline_va + 0x2000;
        let block = make_block(block_va, raw, 42);
        tramp_gen.generate_trampoline(trampoline_va, data_va, &block)
    }

    /// Helper: decode the last N instructions from trampoline code as u32 words.
    fn last_n_insns(code: &[u8], n: usize) -> Vec<u32> {
        let start = code.len() - n * 4;
        (0..n)
            .map(|i| {
                let off = start + i * 4;
                u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]])
            })
            .collect()
    }

    /// Helper: compute the target VA of a B instruction at `b_va`.
    fn decode_b_target(word: u32, b_va: u64) -> u64 {
        assert_eq!(
            word & 0xFC00_0000,
            0x1400_0000,
            "expected B instruction, got 0x{:08x}",
            word
        );
        let imm26 = word & 0x03FF_FFFF;
        let offset = sign_extend(imm26, 26) * 4;
        (b_va as i64 + offset) as u64
    }

    /// Encode a TBZ instruction: TBZ Xt, #bit, +offset_bytes
    fn encode_tbz(rt: u32, bit: u32, offset_bytes: i32) -> u32 {
        let b5 = (bit >> 5) & 1;
        let b40 = bit & 0x1F;
        let imm14 = ((offset_bytes / 4) as u32) & 0x3FFF;
        // TBZ: b5=0 if bit<32; op=0
        (b5 << 31) | 0x3600_0000 | (b40 << 19) | (imm14 << 5) | (rt & 0x1F)
    }

    /// Encode a TBNZ instruction: TBNZ Xt, #bit, +offset_bytes
    fn encode_tbnz(rt: u32, bit: u32, offset_bytes: i32) -> u32 {
        let b5 = (bit >> 5) & 1;
        let b40 = bit & 0x1F;
        let imm14 = ((offset_bytes / 4) as u32) & 0x3FFF;
        // TBNZ: op=1 (bit 24)
        (b5 << 31) | 0x3700_0000 | (b40 << 19) | (imm14 << 5) | (rt & 0x1F)
    }

    /// Encode CBZ: CBZ Xt, +offset_bytes (64-bit if sf=true)
    fn encode_cbz_insn(rt: u32, offset_bytes: i32, sf64: bool) -> u32 {
        let sf = if sf64 { 0xB400_0000u32 } else { 0x3400_0000u32 };
        let imm19 = ((offset_bytes / 4) as u32) & 0x7_FFFF;
        sf | (imm19 << 5) | (rt & 0x1F)
    }

    /// Encode CBNZ: CBNZ Xt, +offset_bytes (64-bit if sf=true)
    fn encode_cbnz_insn(rt: u32, offset_bytes: i32, sf64: bool) -> u32 {
        let sf = if sf64 { 0xB500_0000u32 } else { 0x3500_0000u32 };
        let imm19 = ((offset_bytes / 4) as u32) & 0x7_FFFF;
        sf | (imm19 << 5) | (rt & 0x1F)
    }

    /// Encode B.cond: B.<cond> +offset_bytes
    fn encode_bcond_insn(cond: u32, offset_bytes: i32) -> u32 {
        let imm19 = ((offset_bytes / 4) as u32) & 0x7_FFFF;
        0x5400_0000 | (imm19 << 5) | (cond & 0xF)
    }

    /// Verify trampoline has an island: last 2 instructions are [B return_va, B island_target].
    /// Returns (return_target, island_target).
    fn verify_island_trampoline(
        tramp: &Trampoline,
        trampoline_va: u64,
        expected_return: u64,
        expected_island: u64,
    ) {
        let insns = last_n_insns(&tramp.code, 2);
        let return_b = insns[0];
        let island_b = insns[1];

        let return_va = trampoline_va + (tramp.code.len() - 8) as u64;
        let island_va = trampoline_va + (tramp.code.len() - 4) as u64;

        let return_target = decode_b_target(return_b, return_va);
        let island_target = decode_b_target(island_b, island_va);

        assert_eq!(
            return_target, expected_return,
            "return B should target 0x{:x}, got 0x{:x}",
            expected_return, return_target
        );
        assert_eq!(
            island_target, expected_island,
            "island B should target 0x{:x}, got 0x{:x}",
            expected_island, island_target
        );
    }

    /// Verify trampoline has NO island: last instruction is B return_va.
    fn verify_no_island_trampoline(tramp: &Trampoline, trampoline_va: u64, expected_return: u64) {
        let insns = last_n_insns(&tramp.code, 1);
        let return_b = insns[0];
        let return_va = trampoline_va + (tramp.code.len() - 4) as u64;
        let return_target = decode_b_target(return_b, return_va);
        assert_eq!(
            return_target, expected_return,
            "return B should target 0x{:x}, got 0x{:x}",
            expected_return, return_target
        );
    }

    // ── TBNZ island ──

    #[test]
    fn test_tbnz_branch_island() {
        // TBNZ x2, #7, +0x80 at VA 0x4000, trampoline at 0x80000 (>32 KiB away)
        let raw = encode_tbnz(2, 7, 0x80);
        let trampoline_va = 0x80000u64;
        let tramp = gen_trampoline(0x4000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x4004, 0x4080);
    }

    // ── CBZ island (64-bit) ──

    #[test]
    fn test_cbz_x64_branch_island() {
        // CBZ x8, +0x400 at VA 0x10000, trampoline at 0x300000 (>1 MiB away)
        let raw = encode_cbz_insn(8, 0x400, true);
        let trampoline_va = 0x300000u64;
        let tramp = gen_trampoline(0x10000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x10004, 0x10400);
    }

    // ── CBZ island (32-bit, sf=0) ──

    #[test]
    fn test_cbz_w32_branch_island() {
        // CBZ w3, +0x100 at VA 0x5000, trampoline at 0x300000 (>1 MiB)
        let raw = encode_cbz_insn(3, 0x100, false);
        let trampoline_va = 0x300000u64;
        let tramp = gen_trampoline(0x5000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x5004, 0x5100);
    }

    // ── CBNZ island (64-bit) ──

    #[test]
    fn test_cbnz_x64_branch_island() {
        // CBNZ x15, +0x200 at VA 0x8000, trampoline at 0x400000
        let raw = encode_cbnz_insn(15, 0x200, true);
        let trampoline_va = 0x400000u64;
        let tramp = gen_trampoline(0x8000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x8004, 0x8200);
    }

    // ── CBNZ island (32-bit, sf=0) ──

    #[test]
    fn test_cbnz_w32_branch_island() {
        // CBNZ w0, +0x80 at VA 0x3000, trampoline at 0x400000
        let raw = encode_cbnz_insn(0, 0x80, false);
        let trampoline_va = 0x400000u64;
        let tramp = gen_trampoline(0x3000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x3004, 0x3080);
    }

    // ── B.cond island with every condition code ──

    #[test]
    fn test_bcond_all_condition_codes_island() {
        // ARM64 condition codes: 0=EQ, 1=NE, 2=CS, 3=CC, 4=MI, 5=PL,
        // 6=VS, 7=VC, 8=HI, 9=LS, A=GE, B=LT, C=GT, D=LE, E=AL
        let cond_names = [
            "EQ", "NE", "CS", "CC", "MI", "PL", "VS", "VC", "HI", "LS", "GE", "LT", "GT", "LE",
            "AL",
        ];

        for cond in 0u32..15 {
            let raw = encode_bcond_insn(cond, 0x100);
            let trampoline_va = 0x200000u64; // >1 MiB from block
            let tramp = gen_trampoline(0x1000, raw, trampoline_va);

            // Verify island targets the original branch destination
            verify_island_trampoline(&tramp, trampoline_va, 0x1004, 0x1100);

            // Verify the displaced B.cond in the trampoline preserved the condition code.
            // The displaced instruction is 3 words before the end (rewritten B.cond, B return, B island).
            let displaced_insns = last_n_insns(&tramp.code, 3);
            let rewritten_bcond = displaced_insns[0];
            // B.cond encoding: [31:24]=01010100 [23:5]=imm19 [4]=0 [3:0]=cond
            assert_eq!(
                rewritten_bcond & 0xF,
                cond,
                "B.{} condition code must be preserved in island rewrite, got cond={}",
                cond_names[cond as usize],
                rewritten_bcond & 0xF
            );
        }
    }

    // ── Backward branch target with island ──

    #[test]
    fn test_tbz_backward_branch_island() {
        // TBZ x1, #0, -0x40 at VA 0x5000 → target = 0x4FC0
        // Trampoline at 0x80000 (far away — needs island)
        let raw = encode_tbz(1, 0, -0x40);
        let trampoline_va = 0x80000u64;
        let tramp = gen_trampoline(0x5000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x5004, 0x4FC0);
    }

    #[test]
    fn test_cbz_backward_branch_island() {
        // CBZ x20, -0x200 at VA 0x10000 → target = 0xFE00
        // Trampoline at 0x300000 (>1 MiB)
        let raw = encode_cbz_insn(20, -0x200, true);
        let trampoline_va = 0x300000u64;
        let tramp = gen_trampoline(0x10000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x10004, 0xFE00);
    }

    #[test]
    fn test_bcond_backward_branch_island() {
        // B.LT -0x80 at VA 0x20000 → target = 0x1FF80
        // Trampoline at 0x200000
        let raw = encode_bcond_insn(0xB, -0x80); // LT = cond 0xB
        let trampoline_va = 0x200000u64;
        let tramp = gen_trampoline(0x20000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x20004, 0x1FF80);
    }

    // ── TBZ with high bit number (b5 set, bit >= 32) ──

    #[test]
    fn test_tbz_high_bit_number_island() {
        // TBZ x10, #35, +0x20 at VA 0x6000 — bit 35 means b5=1 (bit 31 of encoding)
        let raw = encode_tbz(10, 35, 0x20);
        // Verify b5 is set in the encoding
        assert_ne!(raw & 0x8000_0000, 0, "b5 should be set for bit >= 32");

        let trampoline_va = 0x80000u64;
        let tramp = gen_trampoline(0x6000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x6004, 0x6020);

        // Verify b5 and b40 preserved in the rewritten instruction
        let displaced = last_n_insns(&tramp.code, 3)[0];
        assert_ne!(
            displaced & 0x8000_0000,
            0,
            "b5 must be preserved in island rewrite"
        );
        assert_eq!((displaced >> 19) & 0x1F, 35 & 0x1F, "b40 must be preserved");
        assert_eq!(displaced & 0x1F, 10, "register must be preserved");
    }

    // ── TBZ at exact boundary of ±32 KiB ──

    #[test]
    fn test_tbz_just_beyond_range() {
        // TBZ imm14 range: -(1<<13) to (1<<13)-1 instructions = ±32 KiB.
        // Place trampoline so the displaced instruction is just barely out of range.
        // TBZ x0, #0, +0x10 at VA 0x1000, target = 0x1010
        // Trampoline at VA such that displaced_insn_va - target > 32 KiB.
        // Displaced instruction is at trampoline_va + preamble_size.
        // The preamble is typically ~80 bytes = 20 instructions.
        // For the relocation to fail: |target - displaced_va| > 32768
        // displaced_va ≈ trampoline_va + 80
        // target = 0x1010
        // Need: displaced_va - 0x1010 > 32768 → trampoline_va + 80 > 0x1010 + 32768
        // → trampoline_va > 0x9010 - 80 ≈ 0x8FC0
        // Use 0x9100 to be safely over the boundary.
        let raw = encode_tbz(0, 0, 0x10);
        let trampoline_va = 0x9100u64;
        let tramp = gen_trampoline(0x1000, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, 0x1004, 0x1010);
    }

    #[test]
    fn test_tbz_just_within_range() {
        // Same as above but trampoline close enough that TBZ relocation succeeds.
        // Need: |displaced_va - target| < 32768
        // displaced_va ≈ trampoline_va + 80
        // target = 0x1010
        // Need: trampoline_va + 80 - 0x1010 < 32768
        // → trampoline_va < 0x1010 + 32768 - 80 = 0x8FC0
        // Use 0x8000 to be safely within range.
        let raw = encode_tbz(0, 0, 0x10);
        let trampoline_va = 0x8000u64;
        let tramp = gen_trampoline(0x1000, raw, trampoline_va);
        // Should succeed without island
        verify_no_island_trampoline(&tramp, trampoline_va, 0x1004);
    }

    // ── Island trampoline is exactly 4 bytes larger than non-island ──

    #[test]
    fn test_island_trampoline_size_delta() {
        // Generate two trampolines with the same block_id but different distances:
        // one within TBZ range (no island), one beyond (island needed).
        let raw = encode_tbz(5, 2, 0x20);

        // Within range: trampoline at 0x1100 (close to block at 0x1000)
        let near_tramp = gen_trampoline(0x1000, raw, 0x1100);

        // Out of range: trampoline at 0x80000 (far from block at 0x1000)
        let far_tramp = gen_trampoline(0x1000, raw, 0x80000);

        // Island trampoline should be exactly 4 bytes (1 instruction) larger
        assert_eq!(
            far_tramp.code.len(),
            near_tramp.code.len() + 4,
            "island trampoline should be exactly 4 bytes larger: near={}, far={}",
            near_tramp.code.len(),
            far_tramp.code.len()
        );
    }

    // ── Displaced instruction encoding in island path ──

    #[test]
    fn test_displaced_tbz_encoding_in_island() {
        // The rewritten TBZ in the trampoline should branch +8 bytes (2 instructions forward)
        // to skip past the return B and land on the island B.
        let raw = encode_tbz(7, 3, 0x100);
        let trampoline_va = 0x80000u64;
        let tramp = gen_trampoline(0x1000, raw, trampoline_va);

        // Get the displaced instruction (3rd from last: displaced, B return, B island)
        let displaced = last_n_insns(&tramp.code, 3)[0];

        // Should still be a TBZ (opcode preserved)
        assert_eq!(displaced & 0x7E00_0000, 0x3600_0000, "should still be TBZ");
        // Register preserved
        assert_eq!(displaced & 0x1F, 7, "Rt=x7 preserved");
        // Bit number preserved
        assert_eq!((displaced >> 19) & 0x1F, 3, "bit=3 preserved");
        // imm14 should be +2 (offset_bytes=8, /4=2)
        let imm14 = (displaced >> 5) & 0x3FFF;
        assert_eq!(imm14, 2, "TBZ imm14 should be +2 (island at +8 bytes)");
    }

    #[test]
    fn test_displaced_cbz_encoding_in_island() {
        let raw = encode_cbz_insn(12, 0x400, true);
        let trampoline_va = 0x300000u64;
        let tramp = gen_trampoline(0x10000, raw, trampoline_va);

        let displaced = last_n_insns(&tramp.code, 3)[0];
        // Should still be CBZ x12 (64-bit)
        assert_eq!(
            displaced & 0xFF00_0000,
            0xB400_0000,
            "should be CBZ (sf=1, op=0)"
        );
        assert_eq!(displaced & 0x1F, 12, "Rt=x12 preserved");
        let imm19 = (displaced >> 5) & 0x7_FFFF;
        assert_eq!(imm19, 2, "CBZ imm19 should be +2 (island at +8 bytes)");
    }

    #[test]
    fn test_displaced_cbnz_encoding_in_island() {
        let raw = encode_cbnz_insn(0, 0x80, false); // CBNZ w0
        let trampoline_va = 0x400000u64;
        let tramp = gen_trampoline(0x3000, raw, trampoline_va);

        let displaced = last_n_insns(&tramp.code, 3)[0];
        // Should be CBNZ w0 (sf=0, op=1)
        assert_eq!(
            displaced & 0xFF00_0000,
            0x3500_0000,
            "should be CBNZ (sf=0, op=1)"
        );
        assert_eq!(displaced & 0x1F, 0, "Rt=w0 preserved");
        let imm19 = (displaced >> 5) & 0x7_FFFF;
        assert_eq!(imm19, 2, "CBNZ imm19 should be +2");
    }

    #[test]
    fn test_displaced_bcond_encoding_in_island() {
        let raw = encode_bcond_insn(0xC, 0x100); // B.GT
        let trampoline_va = 0x200000u64;
        let tramp = gen_trampoline(0x2000, raw, trampoline_va);

        let displaced = last_n_insns(&tramp.code, 3)[0];
        assert_eq!(displaced & 0xFF00_0010, 0x5400_0000, "should be B.cond");
        assert_eq!(displaced & 0xF, 0xC, "cond=GT preserved");
        let imm19 = (displaced >> 5) & 0x7_FFFF;
        assert_eq!(imm19, 2, "B.GT imm19 should be +2");
    }

    // ── Non-branch PC-relative out-of-range should error, not island ──

    #[test]
    fn test_adrp_out_of_range_errors() {
        // ADRP x0, #1 (one page forward) — place trampoline extremely far away
        // ADRP range is ±4 GiB so we can't easily exceed it in a u64 VA space,
        // but we can test that it works (no island attempted) when it's in range.
        // Instead, test with ADR which has smaller range (±1 MiB).
        // This test ensures ADRP relocation doesn't accidentally try the island path.
        let rd = 0u32;
        let imm21 = 1u32; // 1 page forward
        let immhi = (imm21 >> 2) & 0x7_FFFF;
        let immlo = imm21 & 0x3;
        let raw_adrp = (1u32 << 31) | (immlo << 29) | (0b10000u32 << 24) | (immhi << 5) | rd;

        // Within ADRP range — should succeed without island
        let tramp = gen_trampoline(0x1000, raw_adrp, 0x20000);
        verify_no_island_trampoline(&tramp, 0x20000, 0x1004);
    }

    /// The address that the `adrp` at `at` and the `add` behind it make.
    fn address_made(adrp: u32, add: u32, at: u64, register: u32) -> u64 {
        assert_eq!(
            adrp & 0x9F00_001F,
            0x9000_0000 | register,
            "adrp: {adrp:#010x}"
        );
        assert_eq!(
            add & 0xFFC0_03FF,
            0x9100_0000 | register << 5 | register,
            "add: {add:#010x}"
        );
        let pages = ((((adrp >> 5) & 0x7_FFFF) << 2 | (adrp >> 29) & 3) as i64) << 43 >> 43;
        (at & !0xFFF)
            .wrapping_add_signed(pages << 12)
            .wrapping_add(u64::from((add >> 10) & 0xFFF))
    }

    /// An `adr` reaches 1 MiB. From a trampoline that is further from its place it is
    /// written with an `adrp` and an `add`, and the register gets the same address.
    #[test]
    fn an_adr_out_of_reach_is_written_with_an_adrp() {
        // ADR x2, +0x80 at VA 0x1000 → target = 0x1080; the trampoline is 2 MiB away.
        let rd = 2u32;
        let imm21 = 0x80u32;
        let raw_adr = ((imm21 & 3) << 29) | (0b10000u32 << 24) | ((imm21 >> 2) << 5) | rd;

        let tramp = try_gen_trampoline(0x1000, raw_adr, 0x200000).expect("an adr, far away");
        let words = last_n_insns(&tramp.code, 3);
        let at = 0x200000 + tramp.code.len() as u64 - 12;
        assert_eq!(address_made(words[0], words[1], at, rd), 0x1080);
        assert_eq!(decode_b_target(words[2], at + 8), 0x1004);

        // Within its reach it stays one instruction.
        let near = try_gen_trampoline(0x1000, raw_adr, 0x80000).expect("an adr, near");
        assert_eq!(near.code.len() + 4, tramp.code.len());
    }

    /// A load of a general register from a literal reaches 1 MiB as well. Further away the
    /// address of the literal is made in the register that is loaded, and the load goes
    /// through it: 32 bits, 64 bits, and 32 bits with their sign.
    #[test]
    fn a_literal_load_out_of_reach_goes_through_the_register_it_loads() {
        let rt = 3u32;
        let imm19 = (0x40u32 / 4) & 0x7_FFFF;
        for (what, opcode, through) in [
            ("ldr w3", 0x1800_0000u32, 0xB940_0063u32),
            ("ldr x3", 0x5800_0000, 0xF940_0063),
            ("ldrsw x3", 0x9800_0000, 0xB980_0063),
        ] {
            // At VA 0x1000, the literal at 0x1040; the trampoline is 2 MiB away.
            let raw = opcode | (imm19 << 5) | rt;
            let tramp = try_gen_trampoline(0x1000, raw, 0x200000).expect(what);
            let words = last_n_insns(&tramp.code, 4);
            let at = 0x200000 + tramp.code.len() as u64 - 16;
            assert_eq!(address_made(words[0], words[1], at, rt), 0x1040, "{what}");
            assert_eq!(words[2], through, "{what}: the load through x3");
            assert_eq!(decode_b_target(words[3], at + 12), 0x1004, "{what}");
        }
    }

    /// What has no register to make the address in stays out of reach: a load of a vector
    /// register, a prefetch, and an instruction that names register 31 (the zero register
    /// there, the stack pointer in an `add`).
    #[test]
    fn what_has_no_register_for_the_address_is_still_refused_out_of_reach() {
        let imm19 = (0x40u32 / 4) & 0x7_FFFF;
        for (what, raw) in [
            ("ldr s3, literal", 0x1C00_0000u32 | (imm19 << 5) | 3),
            ("ldr d3, literal", 0x5C00_0000 | (imm19 << 5) | 3),
            ("prfm literal", 0xD800_0000 | (imm19 << 5)),
            ("ldr xzr, literal", 0x5800_0000 | (imm19 << 5) | 31),
            ("adr xzr", (0b10000u32 << 24) | (0x20 << 5) | 31),
        ] {
            let said = try_gen_trampoline(0x1000, raw, 0x200000)
                .expect_err(what)
                .to_string();
            assert!(said.contains("out of range"), "{what}: {said}");
            // Within reach each of them is moved as it is.
            try_gen_trampoline(0x1000, raw, 0x80000).expect(what);
        }
    }

    // ── B/BL out of range: should error, NOT panic ──

    #[test]
    fn test_b_out_of_range_errors_not_panics() {
        // B +0x100 at VA 0x1000 → target = 0x1100
        // B range is ±128 MiB. Place trampoline >128 MiB away.
        // Since islands can't help B (same ±128 MiB range), this should error.
        let imm26 = (0x100i32 / 4) as u32 & 0x03FF_FFFF;
        let raw_b = 0x1400_0000u32 | imm26;

        // Trampoline 256 MiB away — both B relocation and island B would fail
        let result = try_gen_trampoline(0x1000, raw_b, 0x1000_0000);
        assert!(
            result.is_err(),
            "B out of range should error gracefully (not panic)"
        );
    }

    #[test]
    fn test_bl_out_of_range_errors_not_panics() {
        // BL +0x100 at VA 0x1000
        let imm26 = (0x100i32 / 4) as u32 & 0x03FF_FFFF;
        let raw_bl = 0x9400_0000u32 | imm26;

        let result = try_gen_trampoline(0x1000, raw_bl, 0x1000_0000);
        assert!(
            result.is_err(),
            "BL out of range should error gracefully (not panic)"
        );
    }

    // ── Non-PC-relative instructions: no relocation or island needed ──

    #[test]
    fn test_non_pc_relative_displaced_preserved() {
        // MOV x0, x1 (ORR x0, xzr, x1) at VA 0x1000
        let raw = 0xAA01_03E0u32;
        let trampoline_va = 0x80000u64;
        let tramp = gen_trampoline(0x1000, raw, trampoline_va);

        // Non-PC-relative: should be copied verbatim (no island)
        verify_no_island_trampoline(&tramp, trampoline_va, 0x1004);

        // The displaced instruction (2nd from last) should be the original bytes
        let displaced = last_n_insns(&tramp.code, 2)[0];
        assert_eq!(
            displaced, raw,
            "non-PC-relative instruction should be copied verbatim"
        );
    }

    // ── Round-trip consistency: compute_branch_target matches island target ──

    #[test]
    fn test_island_target_matches_compute_branch_target() {
        // For each conditional branch type, verify that the island B target
        // equals what compute_branch_target says the original target was.
        let test_cases: Vec<(u32, u64, &str)> = vec![
            (encode_tbz(5, 10, 0x80), 0x3000, "TBZ"),
            (encode_tbnz(0, 0, -0x40), 0x5000, "TBNZ"),
            (encode_cbz_insn(8, 0x400, true), 0x10000, "CBZ"),
            (encode_cbnz_insn(3, -0x100, false), 0x8000, "CBNZ"),
            (encode_bcond_insn(0, 0x200), 0x2000, "B.EQ"),
            (encode_bcond_insn(1, -0x80), 0x4000, "B.NE"),
        ];

        for (raw, block_va, name) in test_cases {
            let expected_target = compute_branch_target(raw, block_va)
                .unwrap_or_else(|| panic!("{}: compute_branch_target should return Some", name));

            // Generate trampoline far enough to trigger island for all types
            let trampoline_va = 0x400000u64;
            let tramp = gen_trampoline(block_va, raw, trampoline_va);

            // Verify island target
            let island_b = *last_n_insns(&tramp.code, 1)
                .last()
                .expect("should have at least one instruction");
            let island_va = trampoline_va + (tramp.code.len() - 4) as u64;
            let island_target = decode_b_target(island_b, island_va);

            assert_eq!(
                island_target, expected_target,
                "{}: island target 0x{:x} should match compute_branch_target 0x{:x}",
                name, island_target, expected_target
            );
        }
    }

    // ── Register x0 through x30 preserved through TBZ island ──

    #[test]
    fn test_tbz_island_all_registers() {
        for rt in 0u32..31 {
            let raw = encode_tbz(rt, 0, 0x10);
            let trampoline_va = 0x80000u64;
            let tramp = gen_trampoline(0x1000, raw, trampoline_va);

            let displaced = last_n_insns(&tramp.code, 3)[0];
            assert_eq!(
                displaced & 0x1F,
                rt,
                "TBZ register x{} should be preserved in island rewrite",
                rt
            );
        }
    }

    // ── Multiple islands from same block_va but different bit numbers ──

    #[test]
    fn test_tbz_varying_bit_numbers() {
        for bit in 0u32..64 {
            let raw = encode_tbz(0, bit, 0x10);
            let trampoline_va = 0x80000u64;
            let tramp = gen_trampoline(0x1000, raw, trampoline_va);

            let displaced = last_n_insns(&tramp.code, 3)[0];
            // Verify bit number preserved
            let b5 = (displaced >> 31) & 1;
            let b40 = (displaced >> 19) & 0x1F;
            let decoded_bit = (b5 << 5) | b40;
            assert_eq!(
                decoded_bit, bit,
                "TBZ bit #{} should be preserved, got #{}",
                bit, decoded_bit
            );
        }
    }

    // ── Trampoline with NOP displaced instruction (non-PC-relative) ──

    #[test]
    fn test_nop_displaced_no_island() {
        let raw = 0xD503_201Fu32; // NOP
        let trampoline_va = 0x80000u64;
        let tramp = gen_trampoline(0x1000, raw, trampoline_va);
        verify_no_island_trampoline(&tramp, trampoline_va, 0x1004);
    }

    // ── Large forward branch target ──

    #[test]
    fn test_tbz_large_forward_target() {
        // TBZ with maximum positive offset: imm14 = 0x1FFF = 8191 instructions = +32764 bytes
        let max_imm14 = 0x1FFFi32 * 4; // +32764
        let raw = encode_tbz(0, 0, max_imm14);
        let block_va = 0x10000u64;
        let expected_target = block_va + max_imm14 as u64;

        let trampoline_va = 0x80000u64;
        let tramp = gen_trampoline(block_va, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, block_va + 4, expected_target);
    }

    // ── Large backward branch target ──

    #[test]
    fn test_tbz_large_backward_target() {
        // TBZ with maximum negative offset: imm14 = -8192 instructions = -32768 bytes
        let min_offset = -0x2000i32 * 4; // -32768
        let raw = encode_tbz(0, 0, min_offset);
        let block_va = 0x50000u64;
        let expected_target = (block_va as i64 + min_offset as i64) as u64;

        let trampoline_va = 0x80000u64;
        let tramp = gen_trampoline(block_va, raw, trampoline_va);
        verify_island_trampoline(&tramp, trampoline_va, block_va + 4, expected_target);
    }

    // ── ELF AArch64 persistent wrapper tests ──

    #[test]
    fn test_elf_persistent_wrapper_aarch64_basic() {
        let displaced = [0x1F, 0x20, 0x03, 0xD5]; // NOP
        let wrapper =
            generate_persistent_wrapper_aarch64(&crate::trampoline::PersistentWrapperParams {
                wrapper_va: 0x201000,
                persistent_data_va: 0x200000,
                data_va: 0x200000,
                persistent_addr: 0x100800,
                displaced_bytes: &displaced,
                displaced_len: 4,
                persistent_count: 1000,
                include_forkserver: false,
            })
            .expect("ELF persistent wrapper aarch64 basic should succeed");
        assert!(!wrapper.code.is_empty());
        assert_eq!(
            wrapper.code.len() % 4,
            0,
            "ARM64 code must be 4-byte aligned"
        );
    }

    #[test]
    fn test_elf_persistent_wrapper_aarch64_with_forkserver() {
        let displaced = [0x1F, 0x20, 0x03, 0xD5]; // NOP
        let wrapper =
            generate_persistent_wrapper_aarch64(&crate::trampoline::PersistentWrapperParams {
                wrapper_va: 0x201000,
                persistent_data_va: 0x200000,
                data_va: 0x200000,
                persistent_addr: 0x100800,
                displaced_bytes: &displaced,
                displaced_len: 4,
                persistent_count: 1000,
                include_forkserver: true,
            })
            .expect("ELF persistent wrapper aarch64 with forkserver should succeed");
        assert!(!wrapper.code.is_empty());
        assert_eq!(wrapper.code.len() % 4, 0);
        // Forkserver variant should be larger
        let basic =
            generate_persistent_wrapper_aarch64(&crate::trampoline::PersistentWrapperParams {
                wrapper_va: 0x201000,
                persistent_data_va: 0x200000,
                data_va: 0x200000,
                persistent_addr: 0x100800,
                displaced_bytes: &displaced,
                displaced_len: 4,
                persistent_count: 1000,
                include_forkserver: false,
            })
            .expect("ELF persistent wrapper aarch64 basic for comparison should succeed");
        assert!(
            wrapper.code.len() > basic.code.len(),
            "forkserver wrapper ({}) should be larger than basic ({})",
            wrapper.code.len(),
            basic.code.len()
        );
    }

    #[test]
    fn test_elf_persistent_wrapper_aarch64_linux_sigstop() {
        let displaced = [0x1F, 0x20, 0x03, 0xD5]; // NOP
        let wrapper =
            generate_persistent_wrapper_aarch64(&crate::trampoline::PersistentWrapperParams {
                wrapper_va: 0x201000,
                persistent_data_va: 0x200000,
                data_va: 0x200000,
                persistent_addr: 0x100800,
                displaced_bytes: &displaced,
                displaced_len: 4,
                persistent_count: 1000,
                include_forkserver: false,
            })
            .expect("ELF persistent wrapper aarch64 for sigstop test should succeed");
        // Check SIGSTOP=19 (0x13) is in the code, not macOS SIGSTOP=17
        // MOVZ x1, #19 = 0xD2800261
        let sigstop_movz = 0xD280_0261u32.to_le_bytes();
        let has_sigstop_19 = wrapper.code.windows(4).any(|w| w == sigstop_movz);
        assert!(
            has_sigstop_19,
            "should contain MOVZ x1, #19 (Linux SIGSTOP)"
        );
    }

    // ── The persistent data layout ──

    /// What is known about x0-x30 at one point of the code: the address a register holds,
    /// when the code computed one with `adrp` (+ `add`), or nothing.
    type Known = [Option<u64>; 31];

    /// What two paths that meet agree on.
    fn meet(a: &Known, b: &Known) -> Known {
        std::array::from_fn(|n| if a[n] == b[n] { a[n] } else { None })
    }

    /// The number of a general-purpose register operand (`x9`, `w9`); `None` for `sp`, the
    /// zero register, vector and system registers.
    fn reg_number(operand: &str) -> Option<usize> {
        let digits = operand
            .strip_prefix('x')
            .or_else(|| operand.strip_prefix('w'))?;
        digits.parse().ok().filter(|&n| n <= 30)
    }

    /// The value of an immediate operand (`#0x18`, `#-0x10`, `#8`).
    fn immediate(operand: &str) -> Option<i64> {
        let text = operand.strip_prefix('#')?;
        let (negative, text) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        let value = match text.strip_prefix("0x") {
            Some(hex) => i64::from_str_radix(hex, 16).ok()?,
            None => text.parse().ok()?,
        };
        Some(if negative { -value } else { value })
    }

    /// Base register and displacement of the memory operand in an operand string.
    fn memory_operand(operands: &str) -> Option<(&str, i64)> {
        let inner = &operands[operands.find('[')? + 1..operands.find(']')?];
        let mut parts = inner.split(", ");
        let base = parts.next()?;
        let displacement = match parts.next() {
            Some(text) => immediate(text).expect("a register index is not expected here"),
            None => 0,
        };
        Some((base, displacement))
    }

    /// Every load and store of the persistent wrapper that goes through an address the
    /// wrapper computed must land in one of its two data areas, at an offset the layout
    /// defines, and together they must use the persistent area up to `PD_END`. A drifted
    /// offset would read or write another field, or the hook data behind the area.
    ///
    /// AArch64 has no instruction that names a data address by itself, so the check follows
    /// the registers through the code: straight on, along every forward branch, and back
    /// along the loops (where what was assumed at the loop head must still hold).
    #[test]
    fn persistent_wrapper_touches_only_its_own_data() {
        use crate::trampoline::DATA_SIZE;
        use capstone::prelude::*;
        use std::collections::{BTreeMap, BTreeSet};

        let cs = Capstone::new()
            .arm64()
            .mode(arch::arm64::ArchMode::Arm)
            .build()
            .expect("capstone");

        for include_forkserver in [false, true] {
            let wrapper_va = 0x70_1000u64;
            let data_va = 0x6F_E000u64;
            let persistent_data_va = data_va + DATA_SIZE;
            let wrapper =
                generate_persistent_wrapper_aarch64(&crate::trampoline::PersistentWrapperParams {
                    wrapper_va,
                    persistent_data_va,
                    data_va,
                    persistent_addr: 0x40_1000,
                    displaced_bytes: &asm::encode_nop(),
                    displaced_len: 4,
                    persistent_count: 1000,
                    include_forkserver,
                })
                .unwrap();
            let code_range = wrapper_va..wrapper_va + wrapper.code.len() as u64;
            let insns = cs.disasm_all(&wrapper.code, wrapper_va).expect("decode");
            assert_eq!(insns.len() * 4, wrapper.code.len(), "undecodable word");

            let mut known: Known = [None; 31];
            // Whether the instruction before falls into this one.
            let mut falls_in = true;
            // What forward branches (and `adr`, for code entered through a register)
            // bring to their targets, and what every instruction was checked with.
            let mut arriving: BTreeMap<u64, Known> = BTreeMap::new();
            let mut checked_with: BTreeMap<u64, Known> = BTreeMap::new();
            let mut persistent_touched = BTreeSet::new();
            let mut coverage_touched = BTreeSet::new();
            let mut highest_end = 0u64;

            for insn in insns.iter() {
                let at = insn.address();
                let mnemonic = insn.mnemonic().unwrap_or("");
                let operands = insn.op_str().unwrap_or("");
                let text = format!("{mnemonic} {operands}");
                let ops: Vec<&str> = match memory_operand(operands) {
                    // Only what stands before the memory operand: the registers moved.
                    Some(_) => operands[..operands.find('[').unwrap()]
                        .split(", ")
                        .filter(|o| !o.is_empty())
                        .collect(),
                    None => operands.split(", ").filter(|o| !o.is_empty()).collect(),
                };

                if let Some(state) = arriving.remove(&at) {
                    known = if falls_in {
                        meet(&known, &state)
                    } else {
                        state
                    };
                } else {
                    assert!(falls_in, "nothing leads to `{text}` at {at:#x}");
                }
                falls_in = true;
                checked_with.insert(at, known);

                // The access.
                if let Some((base, displacement)) = memory_operand(operands)
                    && base != "sp"
                {
                    let size = match (mnemonic, ops[0].as_bytes()[0]) {
                        ("strb" | "ldrb", _) => 1,
                        ("strh" | "ldrh", _) => 2,
                        (_, b'w') => 4,
                        (_, b'x') => 8,
                        (_, b'q') => 16,
                        _ => panic!("`{text}`: what size is this access?"),
                    };
                    let count = if matches!(mnemonic, "stp" | "ldp") {
                        2
                    } else {
                        1
                    };
                    let register = reg_number(base).expect("a general-purpose base register");
                    match known[register] {
                        Some(address) => {
                            let start = address.wrapping_add(displacement as u64);
                            let end = start + size * count;
                            let pd_end = persistent_data_va + u64::from(PD_END);
                            if start >= persistent_data_va && end <= pd_end {
                                for n in 0..count {
                                    persistent_touched
                                        .insert(start + n * size - persistent_data_va);
                                }
                                highest_end = highest_end.max(end);
                            } else if start >= data_va && end <= data_va + DATA_SIZE {
                                coverage_touched.insert((start - data_va, size));
                            } else {
                                panic!(
                                    "forkserver={include_forkserver}: `{text}` at {at:#x} \
                                     accesses {start:#x}..{end:#x}, outside the data areas"
                                );
                            }
                        }
                        // The one pointer the wrapper does not compute is the bitmap's,
                        // which it reads from the coverage data to clear the map.
                        None => assert_eq!(text, "str xzr, [x10]", "at {at:#x}"),
                    }
                }

                // What the instruction does to the registers.
                let destination = ops.first().and_then(|o| reg_number(o));
                match mnemonic {
                    "adrp" => known[destination.unwrap()] = immediate(ops[1]).map(|v| v as u64),
                    "adr" => {
                        known[destination.unwrap()] = None;
                        // Code whose address is taken is entered with anything in the
                        // registers (the function returns to the iteration boundary).
                        let target = immediate(ops[1]).unwrap() as u64;
                        assert!(code_range.contains(&target) && target > at, "`{text}`");
                        arriving.insert(target, [None; 31]);
                    }
                    "add" => {
                        if let Some(d) = destination {
                            let source = reg_number(ops[1]).and_then(|s| known[s]);
                            known[d] = match (source, ops.get(2).and_then(|o| immediate(o))) {
                                (Some(address), Some(offset)) => {
                                    Some(address.wrapping_add(offset as u64))
                                }
                                _ => None,
                            };
                        }
                    }
                    "ldp" => {
                        for operand in &ops[..2] {
                            if let Some(d) = reg_number(operand) {
                                known[d] = None;
                            }
                        }
                    }
                    "svc" => known[0] = None,
                    "str" | "strb" | "strh" | "stp" | "cmp" | "msr" | "nop" => {}
                    // Branches: what is known travels to the target.
                    "b" | "cbz" | "cbnz" | "tbz" | "tbnz" | "b.eq" | "b.ne" | "b.lo" => {
                        let target = immediate(ops.last().unwrap()).unwrap() as u64;
                        if target > at && code_range.contains(&target) {
                            let merged = match arriving.get(&target) {
                                Some(other) => meet(other, &known),
                                None => known,
                            };
                            arriving.insert(target, merged);
                        } else if code_range.contains(&target) {
                            // Back to a loop head: what it was checked with must hold.
                            let assumed = checked_with[&target];
                            for n in 0..31 {
                                assert!(
                                    assumed[n].is_none() || assumed[n] == known[n],
                                    "`{text}` at {at:#x}: x{n} is not what {target:#x} assumed"
                                );
                            }
                        }
                        falls_in = mnemonic != "b";
                    }
                    // Everything else the generator emits writes its first operand.
                    "mov" | "movk" | "ldr" | "ldrb" | "mrs" | "sub" | "subs" | "and" => {
                        if let Some(d) = destination {
                            known[d] = None;
                        }
                    }
                    other => panic!("`{text}`: the check does not know `{other}`"),
                }
            }
            assert!(
                arriving.is_empty(),
                "a branch leaves the wrapper: {arriving:?}"
            );

            // The whole area is used, and nothing beyond it.
            assert_eq!(
                highest_end,
                persistent_data_va + u64::from(PD_END),
                "forkserver={include_forkserver}: the last slot is unused"
            );
            let mut expected: BTreeSet<u64> = [
                PD_FIRST_PASS,
                PD_ACTIVE,
                PD_COUNTER,
                u64::from(PD_SAVE_SP),
                u64::from(PD_SAVE_LR),
                u64::from(PD_SAVE_FPCR),
                u64::from(PD_SAVE_FPSR),
            ]
            .into();
            expected.extend((0..SAVED_ARGS).map(|n| u64::from(PD_SAVE_ARGS + n * 8)));
            expected.extend((0..SAVED_VECTORS).map(|n| u64::from(PD_SAVE_VECTORS + n * 16)));
            if include_forkserver {
                expected.extend([PD_CHILD_STOPPED, PD_FS_STARTED]);
            }
            assert_eq!(
                persistent_touched, expected,
                "forkserver={include_forkserver}: the fields the wrapper uses"
            );
            // In the coverage data: the map pointer (8 bytes) and prev_loc (2 bytes).
            assert_eq!(
                coverage_touched,
                BTreeSet::from([(0, 8), (PREV_LOC_OFFSET, 2)]),
                "forkserver={include_forkserver}"
            );
        }
    }
}
