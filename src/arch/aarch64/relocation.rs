//! Shared AArch64 PC-relative instruction relocation.
//!
//! Provides detection and relocation of ARM64 instructions that encode
//! PC-relative offsets: ADRP, ADR, LDR literal, B, BL, B.cond,
//! CBZ/CBNZ, TBZ/TBNZ.
//!
//! Used by both the hook trampoline generator and the coverage trampoline
//! generator to correctly relocate displaced instructions.

use anyhow::Result;

use super::asm;

/// Whether `raw` is a 64-bit multiply-accumulate: MADD, MSUB, SMADDL, SMSUBL, UMADDL or
/// UMSUBL with a register that is added to or subtracted from (a plain multiply names the
/// zero register there).
///
/// Erratum 835769 of the Cortex-A53: such an instruction directly behind a load or a
/// store can give a wrong result. Compilers keep the two apart with a NOP
/// (`-mfix-cortex-a53-835769`, which the GCC of Debian and the Android toolchain have
/// switched on), so in the code of a program the one never follows the other. Code that
/// moves such an instruction has to keep it that way.
pub(crate) fn is_mul_accumulate_64(raw: u32) -> bool {
    const ZERO_REGISTER: u32 = 31;
    raw & 0xFF00_0000 == 0x9B00_0000
        && matches!((raw >> 21) & 7, 0 | 1 | 5)
        && (raw >> 10) & 31 != ZERO_REGISTER
}

/// Sign-extend a value from `bits` width to i64.
pub(crate) fn sign_extend(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as i64) << shift) >> shift
}

/// Return true if the instruction word is PC-relative.
pub(crate) fn is_pc_relative(raw: u32) -> bool {
    let is_adrp = (raw & 0x9F00_0000) == 0x9000_0000;
    let is_adr = (raw & 0x9F00_0000) == 0x1000_0000;
    let is_ldr_lit = (raw & 0x3B00_0000) == 0x1800_0000;
    let is_b = (raw & 0xFC00_0000) == 0x1400_0000;
    let is_bl = (raw & 0xFC00_0000) == 0x9400_0000;
    let is_bcond = (raw & 0xFF00_0000) == 0x5400_0000; // B.cond and BC.cond
    let is_cbz_cbnz = (raw & 0x7E00_0000) == 0x3400_0000;
    let is_tbz_tbnz = (raw & 0x7E00_0000) == 0x3600_0000;
    is_adrp || is_adr || is_ldr_lit || is_b || is_bl || is_bcond || is_cbz_cbnz || is_tbz_tbnz
}

/// Relocate a PC-relative AArch64 instruction from `original_va` to `new_va`.
///
/// Decodes the instruction, computes its original target, then re-encodes with an
/// adjusted immediate so it reaches the same target from the new location.
/// Returns the relocated instruction word, or an error if the new offset is out of range.
pub(crate) fn relocate_pc_relative(raw: u32, original_va: u64, new_va: u64) -> Result<u32> {
    let is_adrp = (raw & 0x9F00_0000) == 0x9000_0000;
    let is_adr = (raw & 0x9F00_0000) == 0x1000_0000;
    let is_ldr_lit = (raw & 0x3B00_0000) == 0x1800_0000;
    let is_b = (raw & 0xFC00_0000) == 0x1400_0000;
    let is_bl = (raw & 0xFC00_0000) == 0x9400_0000;
    let is_bcond = (raw & 0xFF00_0000) == 0x5400_0000; // B.cond and BC.cond
    let is_cbz_cbnz = (raw & 0x7E00_0000) == 0x3400_0000;
    let is_tbz_tbnz = (raw & 0x7E00_0000) == 0x3600_0000;

    if is_adrp {
        let rd = raw & 0x1F;
        let immlo = (raw >> 29) & 0x3;
        let immhi = (raw >> 5) & 0x7_FFFF;
        let imm21 = (immhi << 2) | immlo;
        let imm_signed = sign_extend(imm21, 21);
        let target_page = ((original_va & !0xFFF) as i64 + (imm_signed << 12)) as u64;

        let new_imm = ((target_page as i64) - (new_va as i64 & !0xFFF_i64)) >> 12;
        if !(-(1 << 20)..(1 << 20)).contains(&new_imm) {
            anyhow::bail!(
                "ADRP relocation out of range: target page 0x{:x}, new VA 0x{:x}, delta {} pages (max +/-1M pages)",
                target_page,
                new_va,
                new_imm
            );
        }
        let new_imm21 = (new_imm as u32) & 0x1F_FFFF;
        let new_immhi = (new_imm21 >> 2) & 0x7_FFFF;
        let new_immlo = new_imm21 & 0x3;
        Ok((1u32 << 31) | (new_immlo << 29) | (0b10000u32 << 24) | (new_immhi << 5) | rd)
    } else if is_adr {
        let rd = raw & 0x1F;
        let immlo = (raw >> 29) & 0x3;
        let immhi = (raw >> 5) & 0x7_FFFF;
        let imm21 = (immhi << 2) | immlo;
        let imm_signed = sign_extend(imm21, 21);
        let target = (original_va as i64 + imm_signed) as u64;

        let new_offset = target as i64 - new_va as i64;
        if !(-(1 << 20)..(1 << 20)).contains(&new_offset) {
            anyhow::bail!(
                "ADR relocation out of range: target 0x{:x}, new VA 0x{:x}, delta {} (max +/-1M)",
                target,
                new_va,
                new_offset
            );
        }
        let new_imm21 = (new_offset as u32) & 0x1F_FFFF;
        let new_immhi = (new_imm21 >> 2) & 0x7_FFFF;
        let new_immlo = new_imm21 & 0x3;
        Ok((new_immlo << 29) | (0b10000u32 << 24) | (new_immhi << 5) | rd)
    } else if is_ldr_lit {
        let rt = raw & 0x1F;
        let opc_v = raw & 0xFF00_0000;
        let imm19 = (raw >> 5) & 0x7_FFFF;
        let offset_signed = sign_extend(imm19, 19) * 4;
        let target = (original_va as i64 + offset_signed) as u64;

        let new_offset = target as i64 - new_va as i64;
        if new_offset % 4 != 0 || new_offset / 4 < -(1 << 18) || new_offset / 4 >= (1 << 18) {
            anyhow::bail!(
                "LDR literal relocation out of range: target 0x{:x}, new VA 0x{:x}, delta {}",
                target,
                new_va,
                new_offset
            );
        }
        let new_imm19 = ((new_offset / 4) as u32) & 0x7_FFFF;
        Ok(opc_v | (new_imm19 << 5) | rt)
    } else if is_b || is_bl {
        let opcode_bits = raw & 0xFC00_0000;
        let imm26 = raw & 0x03FF_FFFF;
        let offset_signed = sign_extend(imm26, 26) * 4;
        let target = (original_va as i64 + offset_signed) as u64;

        let new_offset = target as i64 - new_va as i64;
        if new_offset % 4 != 0 || new_offset / 4 < -(1 << 25) || new_offset / 4 >= (1 << 25) {
            anyhow::bail!(
                "B/BL relocation out of range: target 0x{:x}, new VA 0x{:x}, delta {}",
                target,
                new_va,
                new_offset
            );
        }
        let new_imm26 = ((new_offset / 4) as u32) & 0x03FF_FFFF;
        Ok(opcode_bits | new_imm26)
    } else if is_bcond {
        // Bit 4 is 0 for B.cond and 1 for BC.cond (the "consistent" hint, ARMv8.8); it
        // travels with the condition.
        let cond = raw & 0x1F;
        let imm19 = (raw >> 5) & 0x7_FFFF;
        let offset_signed = sign_extend(imm19, 19) * 4;
        let target = (original_va as i64 + offset_signed) as u64;

        let new_offset = target as i64 - new_va as i64;
        if new_offset % 4 != 0 || new_offset / 4 < -(1 << 18) || new_offset / 4 >= (1 << 18) {
            anyhow::bail!(
                "B.cond relocation out of range: target 0x{:x}, new VA 0x{:x}, delta {}",
                target,
                new_va,
                new_offset
            );
        }
        let new_imm19 = ((new_offset / 4) as u32) & 0x7_FFFF;
        Ok(0x5400_0000 | (new_imm19 << 5) | cond)
    } else if is_cbz_cbnz {
        let sf_op = raw & 0xFF00_0000;
        let rt = raw & 0x1F;
        let imm19 = (raw >> 5) & 0x7_FFFF;
        let offset_signed = sign_extend(imm19, 19) * 4;
        let target = (original_va as i64 + offset_signed) as u64;

        let new_offset = target as i64 - new_va as i64;
        if new_offset % 4 != 0 || new_offset / 4 < -(1 << 18) || new_offset / 4 >= (1 << 18) {
            anyhow::bail!(
                "CBZ/CBNZ relocation out of range: target 0x{:x}, new VA 0x{:x}, delta {}",
                target,
                new_va,
                new_offset
            );
        }
        let new_imm19 = ((new_offset / 4) as u32) & 0x7_FFFF;
        Ok(sf_op | (new_imm19 << 5) | rt)
    } else if is_tbz_tbnz {
        let b5_op = raw & 0xFF00_0000;
        let b40 = (raw >> 19) & 0x1F;
        let rt = raw & 0x1F;
        let imm14 = (raw >> 5) & 0x3FFF;
        let offset_signed = sign_extend(imm14, 14) * 4;
        let target = (original_va as i64 + offset_signed) as u64;

        let new_offset = target as i64 - new_va as i64;
        if new_offset % 4 != 0 || new_offset / 4 < -(1 << 13) || new_offset / 4 >= (1 << 13) {
            anyhow::bail!(
                "TBZ/TBNZ relocation out of range: target 0x{:x}, new VA 0x{:x}, delta {}",
                target,
                new_va,
                new_offset
            );
        }
        let new_imm14 = ((new_offset / 4) as u32) & 0x3FFF;
        Ok(b5_op | (b40 << 19) | (new_imm14 << 5) | rt)
    } else {
        anyhow::bail!(
            "instruction 0x{:08x} is not a recognised PC-relative encoding",
            raw
        );
    }
}

/// Write an instruction that names a place within 1 MiB of itself for a place from which
/// that is further away, where this can be done without another register: an `ADR`, and
/// a load of a general register from a literal (`LDR` of 32 and of 64 bits, `LDRSW`). The
/// address is made with `ADRP` and `ADD` in the register that the instruction writes
/// anyway, and the load goes through it. Neither changes the flags.
///
/// `Ok(false)` for every other instruction, and for one that writes register 31 (which is
/// the stack pointer in the `ADD`): nothing is emitted then.
pub(crate) fn emit_far_pc_relative(
    code: &mut Vec<u8>,
    raw: u32,
    original_va: u64,
    new_va: u64,
) -> Result<bool> {
    let register = raw & 0x1F;
    if register == 31 {
        return Ok(false);
    }
    let start = code.len();
    if raw & 0x9F00_0000 == 0x1000_0000 {
        // ADR
        let imm21 = ((raw >> 5) & 0x7_FFFF) << 2 | (raw >> 29) & 0x3;
        let target = original_va.wrapping_add_signed(sign_extend(imm21, 21));
        asm::emit_adr_checked(code, register, new_va, target)?;
        return Ok(true);
    }
    // A load from a literal into a general register: bit 26 is clear (set, the register is
    // a vector register, and there is none to make the address in).
    if raw & 0x3F00_0000 == 0x1800_0000 {
        // The load through the register, at offset zero: LDR Wt, LDR Xt, LDRSW Xt.
        let through = match raw >> 30 {
            0 => 0xB940_0000u32,
            1 => 0xF940_0000,
            2 => 0xB980_0000,
            // (A prefetch: it names no register to make the address in.)
            _ => return Ok(false),
        };
        let offset = sign_extend((raw >> 5) & 0x7_FFFF, 19) * 4;
        let target = original_va.wrapping_add_signed(offset);
        asm::emit_adr_checked(code, register, new_va, target)?;
        // (`emit_adr_checked` has made the whole address, whichever form it took.)
        debug_assert!(code.len() > start);
        code.extend_from_slice(&(through | register << 5 | register).to_le_bytes());
        return Ok(true);
    }
    Ok(false)
}

/// A call instruction among the displaced instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Call {
    /// `BL`, with the absolute address of the callee.
    Direct(u64),
    /// `BLR xN`.
    Indirect(u32),
    /// `BLRAA`, `BLRAB`, `BLRAAZ` or `BLRABZ`: a call that authenticates its target.
    Authenticated,
}

/// What to do with a call in a displaced window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallMode {
    /// Keep the call as it is. The callee returns into the instruction after the relocated
    /// call, which is what code that runs after the call (a post hook) needs.
    Link,
    /// Make x30 point at the original code after the call and jump to the callee, so that
    /// the callee returns into the original code and an unwinder finds a frame described by
    /// the original unwind tables. Nothing after the call in the window runs.
    ReturnToOriginal,
}

/// Recognise a call instruction located at `va`.
pub(crate) fn decode_call(raw: u32, va: u64) -> Option<Call> {
    if raw & 0xFC00_0000 == 0x9400_0000 {
        let offset = sign_extend(raw & 0x03FF_FFFF, 26) * 4;
        return Some(Call::Direct(va.wrapping_add(offset as u64)));
    }
    if raw & 0xFFFF_FC1F == 0xD63F_0000 {
        return Some(Call::Indirect((raw >> 5) & 0x1F));
    }
    // BLRAAZ/BLRABZ are D63F08xx/D63F0Cxx, BLRAA/BLRAB D73F08xx/D73F0Cxx.
    if raw & 0xFEFF_F800 == 0xD63F_0800 {
        return Some(Call::Authenticated);
    }
    None
}

/// Append `call` (found at `orig_va`, now placed at `new_va`) to `code` as `x30 = <the
/// original code after the call>; jump to the callee`.
///
/// * `BL target` becomes `adr x30, <return>` (or `adrp` + `add` when it is more than 1 MiB
///   away) followed by `b target`.
/// * `BLR xN` becomes `mov x16, xN; adr x30, <return>; br x16`. The copy comes first because
///   N may be 30 itself, and x16 (or x17, which needs no copy) rather than N makes the jump
///   one that a BTI-guarded callee starting with `bti c` accepts. x16 and x17 are the
///   intra-procedure-call scratch registers, which a call may clobber anyway.
///
/// A pointer-authenticating call is refused: reproducing it needs the modifier register
/// preserved across the rewrite.
pub(crate) fn emit_call_as_jump(
    code: &mut Vec<u8>,
    call: Call,
    orig_va: u64,
    new_va: u64,
) -> Result<()> {
    let start = code.len();
    let here = |code: &Vec<u8>| new_va + (code.len() - start) as u64;
    let return_va = orig_va.wrapping_add(4);
    match call {
        Call::Authenticated => anyhow::bail!(
            "the pointer-authenticating call at 0x{orig_va:x} (BLRAA/BLRAB/BLRAAZ/BLRABZ) cannot \
             be relocated"
        ),
        Call::Indirect(n) => {
            let via = if n == 16 || n == 17 {
                n
            } else {
                code.extend_from_slice(&asm::encode_mov_reg(16, n));
                16
            };
            asm::emit_adr_checked(code, 30, here(code), return_va)?;
            code.extend_from_slice(&asm::encode_br(via));
        }
        Call::Direct(target) => {
            asm::emit_adr_checked(code, 30, here(code), return_va)?;
            let offset = asm::branch_offset(here(code), target)?;
            code.extend_from_slice(&asm::encode_b(offset));
        }
    }
    Ok(())
}
