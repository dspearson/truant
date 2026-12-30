//! x86_64 and x86 (PE32) hook trampoline generation.
//!
//! Generates trampolines for pre-hook, post-hook, replace-hook and return-hook modes.
//! x86_64 trampolines save/restore a RegContext (144 bytes) and manage the
//! red zone, stack alignment, and displaced instruction relocation.
//! PE32 (32-bit x86) trampolines use a smaller RegContext (40 bytes), cdecl
//! calling convention, and absolute addresses instead of RIP-relative.
//!
//! Every call into a handler also keeps the hooked code's vector registers safe: the
//! call is wrapped in `xsave`/`xrstor` where the CPU and the OS have them, see
//! `XSAVE_COMPONENTS` and `emit_aligned_hook_call`.

use anyhow::{Context, Result};

use crate::hooks::{CondOp, HookCondition, HookMode, HookSource, ResolvedHook};
use crate::trampoline::Trampoline;

/// Context for return-hook trampoline generation.
pub struct ReturnHookContext {
    pub entry_va: u64,
    pub ret_tramp_va: u64,
    pub hook_data_va: u64,
    pub shellcode_va: Option<u64>,
    pub toggle_va: Option<u64>,
    pub return_slot_va: u64,
}

/// Target architecture and calling convention for hook trampolines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetAbi {
    /// x86_64 System V ABI (ELF Linux/macOS). 128-byte red zone, rdi/rsi args.
    SysV64,
    /// AArch64 (ELF/Mach-O). Fixed 4-byte instructions, STP/LDP register save.
    Aarch64,
    /// Microsoft x64 ABI (PE64 Windows). No red zone, rcx/rdx args, 32-byte shadow space.
    Win64,
    /// x86 cdecl ABI (PE32 Windows). 32-bit registers, stack-based args, no red zone.
    Win32,
}

/// Size of the x86_64 RegContext struct in bytes.
/// 16 GPRs (rax..r15) + rip + rflags = 18 * 8 = 144.
///
/// `include/truant_regctx.h` (`TRUANT_X64_SIZE`) describes the same struct for handler
/// authors; `tests/hook_regctx_header.rs` compiles the header and checks every size and
/// offset against the constants in this module.
pub const REG_CONTEXT_SIZE: u64 = 144;

/// Byte offset of the `rip` field of the x86_64 RegContext: the hooked address.
pub const REG_CONTEXT_RIP: i32 = 128;

/// Byte offset of the `rflags` field of the x86_64 RegContext.
pub const REG_CONTEXT_RFLAGS: i32 = 136;

/// Size of the PE32 (x86) RegContext struct in bytes: the `pushad` frame (8 registers)
/// plus eip and eflags.
pub const REG_CONTEXT_SIZE_PE32: u64 = 40;

/// Size of the XMM save area: 16 registers × 16 bytes = 256 bytes.
const XMM_SAVE_SIZE: u32 = 256;

/// Red zone size (x86-64 SysV ABI).
const RED_ZONE: i32 = 128;

/// Windows x64 ABI has no red zone.
const RED_ZONE_NONE: i32 = 0;

/// Windows x64 shadow space: 32 bytes above return address for any CALL.
const SHADOW_SPACE: u8 = 32;

/// The XSAVE state components that come back from a handler call as the hooked code had
/// them: SSE (bit 1: xmm0-15 and MXCSR), AVX (2: the upper halves of ymm0-15) and AVX-512
/// (5: k0-k7, 6: the upper halves of zmm0-15, 7: zmm16-31). `xsave` saves those of them
/// that the OS has enabled (it ANDs the mask with XCR0).
///
/// Not in the mask:
/// * the x87 stack (bit 0). It is not vector state, the trampolines have never saved it,
///   and what a handler leaves in `st0` still reaches the hooked code (in 32-bit code that
///   is where floating-point results travel);
/// * state that an ordinary function does not use as scratch (PKRU, CET, the dead MPX);
/// * the AMX tiles: 8 KiB that no handler touches without asking the kernel first, and
///   more than the frame of a handler call may grow by (see [`emit_aligned_hook_call`]).
const XSAVE_COMPONENTS: u32 = 0xE6;

/// The smallest XSAVE area: the 512-byte legacy region and the 64-byte header.
const XSAVE_MIN_SIZE: u32 = 576;

/// Where the XSAVE header starts in the area, and its size. `xsave` only updates the
/// first eight bytes of the header, and `xrstor` faults unless the rest is zero.
const XSAVE_HEADER_OFFSET: u32 = 512;
const XSAVE_HEADER_SIZE: u32 = 64;

/// What the size cache of a handler call holds on a CPU, or under an OS, without XSAVE.
/// (Zero means "not probed yet"; every real size is at least [`XSAVE_MIN_SIZE`].)
const XSAVE_UNAVAILABLE: u32 = 1;

/// CPUID leaf 1, ecx: the CPU has XSAVE (bit 26) and the OS has enabled it (bit 27).
const CPUID_XSAVE_AND_OSXSAVE: u32 = (1 << 26) | (1 << 27);

/// The bytes that hold the size cache of a handler call: a dword aligned to four bytes,
/// wherever the trampoline is placed, and `int3` around it.
const XSAVE_SIZE_CACHE_WINDOW: usize = 7;

// x86-64 register numbers, as they appear in an instruction encoding.
const REG_RCX: u8 = 1;
const REG_RDX: u8 = 2;
const REG_RSP: u8 = 4;
const REG_RSI: u8 = 6;
const REG_RDI: u8 = 7;
const REG_R13: u8 = 13;
const REG_R14: u8 = 14;
const REG_R15: u8 = 15;

// ---------------------------------------------------------------------------
// ABI-abstraction helpers
// ---------------------------------------------------------------------------

/// Emit `lea rsp, [rsp - N]` — flags-safe stack allocation.
fn emit_lea_rsp_sub(code: &mut Vec<u8>, offset: u32) {
    // LEA RSP, [RSP - disp32]: 48 8D A4 24 <neg-disp32-le>
    let neg = (-(offset as i32)) as u32;
    code.extend_from_slice(&[0x48, 0x8D, 0xA4, 0x24]);
    code.extend_from_slice(&neg.to_le_bytes());
}

/// Emit `lea rsp, [rsp + N]` — flags-safe stack deallocation.
///
/// Unlike `add rsp, N`, `lea` does not modify EFLAGS/RFLAGS. This is critical
/// when deallocating the RegContext frame after a `popf` that restored flags from
/// the displaced instructions (post-hook flow).
fn emit_lea_rsp_add(code: &mut Vec<u8>, offset: u32) {
    // LEA RSP, [RSP + disp32]: 48 8D A4 24 <disp32-le>
    code.extend_from_slice(&[0x48, 0x8D, 0xA4, 0x24]);
    code.extend_from_slice(&offset.to_le_bytes());
}

/// Emit red zone skip (lea rsp, [rsp - 128] on SysV, NOP on Windows).
fn emit_red_zone_skip(code: &mut Vec<u8>, windows_abi: bool) {
    if !windows_abi {
        // lea rsp, [rsp - 128]
        code.extend_from_slice(&[0x48, 0x8D, 0xA4, 0x24, 0x80, 0xFF, 0xFF, 0xFF]);
    }
}

/// Emit red zone restore (lea rsp, [rsp + 128] on SysV, NOP on Windows).
fn emit_red_zone_restore(code: &mut Vec<u8>, windows_abi: bool) {
    if !windows_abi {
        // lea rsp, [rsp + 128]
        code.extend_from_slice(&[0x48, 0x8D, 0xA4, 0x24, 0x80, 0x00, 0x00, 0x00]);
    }
}

/// Emit `mov <arg1_reg>, rsp` for handler first argument.
/// Set arg1 = pointer to RegContext (which sits above the XMM save area on the stack).
/// SysV: lea rdi, [rsp + XMM_SAVE_SIZE]. Windows: lea rcx, [rsp + XMM_SAVE_SIZE].
fn emit_arg1_from_rsp(code: &mut Vec<u8>, windows_abi: bool) {
    if windows_abi {
        // lea rcx, [rsp + XMM_SAVE_SIZE]  ; 48 8D 8C 24 <disp32>
        code.extend_from_slice(&[0x48, 0x8D, 0x8C, 0x24]);
    } else {
        // lea rdi, [rsp + XMM_SAVE_SIZE]  ; 48 8D BC 24 <disp32>
        code.extend_from_slice(&[0x48, 0x8D, 0xBC, 0x24]);
    }
    code.extend_from_slice(&(XMM_SAVE_SIZE as i32).to_le_bytes());
}

/// Emit `lea <arg2_reg>, [rip + disp32]` for replace mode (original function ptr).
/// SysV: lea rsi, [rip + disp32]. Windows: lea rdx, [rip + disp32].
/// Returns the byte offset of the LEA instruction start (for disp32 fixup at +3..+7).
fn emit_replace_arg2_lea(code: &mut Vec<u8>, windows_abi: bool) -> usize {
    let pos = code.len();
    if windows_abi {
        // lea rdx, [rip + disp32]  ; 48 8D 15 <disp32>
        code.extend_from_slice(&[0x48, 0x8D, 0x15, 0x00, 0x00, 0x00, 0x00]);
    } else {
        // lea rsi, [rip + disp32]  ; 48 8D 35 <disp32>
        code.extend_from_slice(&[0x48, 0x8D, 0x35, 0x00, 0x00, 0x00, 0x00]);
    }
    pos
}

/// Emit pre-call shadow space allocation for Windows (sub rsp, 32). NOP on SysV.
fn emit_pre_call_shadow(code: &mut Vec<u8>, windows_abi: bool) {
    if windows_abi {
        // sub rsp, 32  ; 48 83 EC 20
        code.extend_from_slice(&[0x48, 0x83, 0xEC, SHADOW_SPACE]);
    }
}

/// Emit post-call shadow space cleanup for Windows (add rsp, 32). NOP on SysV.
fn emit_post_call_shadow(code: &mut Vec<u8>, windows_abi: bool) {
    if windows_abi {
        // add rsp, 32  ; 48 83 C4 20
        code.extend_from_slice(&[0x48, 0x83, 0xC4, SHADOW_SPACE]);
    }
}

/// `mov dst, src` between two 64-bit registers.
fn emit_mov_reg_reg(code: &mut Vec<u8>, dst: u8, src: u8) {
    code.push(0x48 | ((src >> 3) << 2) | (dst >> 3));
    code.push(0x89);
    code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
}

/// Emit the four bytes of a 32-bit operand that is not known yet (a displacement for
/// [`patch_rel32`], or an absolute address) and return their offset.
fn emit_placeholder32(code: &mut Vec<u8>) -> usize {
    code.extend_from_slice(&[0; 4]);
    code.len() - 4
}

/// Point the rel32 operand at `operand`, the last four bytes of its instruction, to the
/// code offset `target`.
fn patch_rel32(code: &mut [u8], operand: usize, target: usize) -> Result<()> {
    let rel = crate::addr::rel32(operand as u64 + 4, target as u64)?;
    code[operand..operand + 4].copy_from_slice(&rel.to_le_bytes());
    Ok(())
}

/// Emit the subroutine that works out how large an XSAVE area a handler call needs. It is
/// entered with `call` and returns the size in `eax`, or [`XSAVE_UNAVAILABLE`] when the CPU
/// or the OS has no XSAVE. It clobbers `eax`, `ebx`, `ecx`, `edx`, `esi` and `edi`, and
/// pushes one word.
///
/// The size is the largest `offset + size` of the components of [`XSAVE_COMPONENTS`] that
/// the CPU has (CPUID leaf 0xD), and at least [`XSAVE_MIN_SIZE`]. It goes by what the CPU
/// has and not by what XCR0 enables at this moment, because an OS may enable more later
/// (macOS turns AVX-512 on for a thread when it first uses it); `xsave` never writes more
/// than the enabled components.
///
/// No instruction here needs a REX prefix or encodes an address, so the same bytes serve
/// the 64-bit and the 32-bit trampolines, wherever they are placed.
///
/// ```text
///   xor  eax, eax ; cpuid ; cmp eax, 0xD ; jb .none      ; is there a leaf 0xD?
///   mov  eax, 1 ; cpuid                                  ; ecx = feature flags
///   and  ecx, 0x0C000000 ; cmp ecx, 0x0C000000 ; jne .none   ; XSAVE and OSXSAVE
///   mov  eax, 0xD ; xor ecx, ecx ; cpuid                 ; eax = the components the CPU has
///   and  eax, XSAVE_COMPONENTS
///   mov  esi, eax ; shr esi, 2                           ; bit 0 of esi: component 2
///   mov  edi, 576                                        ; the size so far
///   mov  ecx, 2                                          ; the component
/// .next:
///   shr  esi, 1 ; jnc .skip                              ; wanted, and the CPU has it?
///   push rcx
///   mov  eax, 0xD ; cpuid                                ; eax = its size, ebx = its offset
///   add  eax, ebx
///   pop  rcx
///   cmp  eax, edi ; jbe .skip
///   mov  edi, eax
/// .skip:
///   inc  ecx
///   test esi, esi ; jnz .next                            ; more components?
///   mov  eax, edi
///   ret
/// .none:
///   mov  eax, 1
///   ret
/// ```
fn emit_xsave_size_probe(code: &mut Vec<u8>) -> Result<()> {
    let mut to_none = Vec::with_capacity(2);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0x0F, 0xA2]); // cpuid
    code.extend_from_slice(&[0x83, 0xF8, 0x0D]); // cmp eax, 0xD
    to_none.push(emit_jcc_rel8(code, 0x72)); // jb .none

    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
    code.extend_from_slice(&[0x0F, 0xA2]); // cpuid
    code.extend_from_slice(&[0x81, 0xE1]); // and ecx, XSAVE | OSXSAVE
    code.extend_from_slice(&CPUID_XSAVE_AND_OSXSAVE.to_le_bytes());
    code.extend_from_slice(&[0x81, 0xF9]); // cmp ecx, XSAVE | OSXSAVE
    code.extend_from_slice(&CPUID_XSAVE_AND_OSXSAVE.to_le_bytes());
    to_none.push(emit_jcc_rel8(code, 0x75)); // jne .none

    code.extend_from_slice(&[0xB8, 0x0D, 0x00, 0x00, 0x00]); // mov eax, 0xD
    code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
    code.extend_from_slice(&[0x0F, 0xA2]); // cpuid
    code.push(0x25); // and eax, XSAVE_COMPONENTS
    code.extend_from_slice(&XSAVE_COMPONENTS.to_le_bytes());
    code.extend_from_slice(&[0x89, 0xC6]); // mov esi, eax
    code.extend_from_slice(&[0xC1, 0xEE, 0x02]); // shr esi, 2
    code.push(0xBF); // mov edi, XSAVE_MIN_SIZE
    code.extend_from_slice(&XSAVE_MIN_SIZE.to_le_bytes());
    code.extend_from_slice(&[0xB9, 0x02, 0x00, 0x00, 0x00]); // mov ecx, 2

    let next = code.len();
    code.extend_from_slice(&[0xD1, 0xEE]); // shr esi, 1
    let jnc_skip = emit_jcc_rel8(code, 0x73); // jnc .skip
    code.push(0x51); // push rcx
    code.extend_from_slice(&[0xB8, 0x0D, 0x00, 0x00, 0x00]); // mov eax, 0xD
    code.extend_from_slice(&[0x0F, 0xA2]); // cpuid
    code.extend_from_slice(&[0x01, 0xD8]); // add eax, ebx
    code.push(0x59); // pop rcx
    code.extend_from_slice(&[0x39, 0xF8]); // cmp eax, edi
    let jbe_skip = emit_jcc_rel8(code, 0x76); // jbe .skip
    code.extend_from_slice(&[0x89, 0xC7]); // mov edi, eax
    let skip = code.len();
    patch_rel8(code, jnc_skip, skip)?;
    patch_rel8(code, jbe_skip, skip)?;
    code.extend_from_slice(&[0xFF, 0xC1]); // inc ecx
    code.extend_from_slice(&[0x85, 0xF6]); // test esi, esi
    let jnz_next = emit_jcc_rel8(code, 0x75); // jnz .next
    patch_rel8(code, jnz_next, next)?;
    code.extend_from_slice(&[0x89, 0xF8]); // mov eax, edi
    code.push(0xC3); // ret

    let none = code.len();
    for operand in to_none {
        patch_rel8(code, operand, none)?;
    }
    code.push(0xB8); // mov eax, XSAVE_UNAVAILABLE
    code.extend_from_slice(&XSAVE_UNAVAILABLE.to_le_bytes());
    code.push(0xC3); // ret
    Ok(())
}

/// Emit the size cache of a handler call, [`XSAVE_SIZE_CACHE_WINDOW`] bytes that are never
/// executed, and return the offset of its dword. The dword starts as zero: not probed yet.
///
/// Two threads may store the size at the same time while a third reads it, so the store
/// must not be torn: the dword is aligned to four bytes in memory. `current_va` is the
/// address of `code[0]`.
fn emit_xsave_size_cache(code: &mut Vec<u8>, current_va: u64) -> usize {
    let pad = ((4 - (current_va.wrapping_add(code.len() as u64)) % 4) % 4) as usize;
    code.resize(code.len() + pad, 0xCC);
    let cache = code.len();
    code.extend_from_slice(&0u32.to_le_bytes());
    code.resize(code.len() + XSAVE_SIZE_CACHE_WINDOW - 4 - pad, 0xCC);
    cache
}

/// Emit the call into a hook handler: on a stack that is aligned for the ABI, whatever
/// `rsp` was at the hook site, and with the hooked code's vector state put back afterwards.
///
/// **Alignment.** The handler must be entered with `rsp % 16 == 8` (so `rsp % 16 == 0` at
/// the `call`). A fixed `sub rsp, 8` is only right at a function entry; behind a `push` (a
/// post hook after the displaced `push rbp`) or in the middle of a function the stack is
/// off by 8. So align dynamically, and keep the unaligned `rsp` in the aligned frame itself
/// rather than in a register: a handler is free to clobber callee-saved registers (the
/// trampoline restores them from the RegContext), but it never writes to the caller's
/// frame above its own return address.
///
/// **Vector state.** The callers save xmm0-15 with `movdqu` in the 256 bytes below the
/// RegContext, and restore them from there after the handler (so a handler can still read
/// and edit them at `RegContext - 256 + 16 * n`). That is all of a register only on a CPU
/// without AVX. A handler that uses AVX or AVX-512, or calls something that does (the
/// string functions of glibc end with `vzeroupper`, which zeroes the upper half of every
/// ymm register), would destroy the rest. So the frame also holds an XSAVE area for
/// [`XSAVE_COMPONENTS`]: saved before the call, restored after it and before the callers
/// reload xmm0-15, which leaves the upper halves alone.
///
/// The size of the area depends on the CPU. The first time a call site runs it asks CPUID
/// ([`emit_xsave_size_probe`]) and keeps the answer in a dword of its own inside the block
/// ([`emit_xsave_size_cache`]); the segment that holds the trampolines is writable in every
/// format. On a CPU or under an OS without XSAVE the frame is the plain aligned one, as it
/// was before the area existed.
///
/// ```text
///   mov  r13, <arg1> ; mov r14, <arg2>    ; park the arguments: the probe clobbers them
///   mov  eax, [size]                      ; 0: not probed, 1: no XSAVE, else the size
///   test eax, eax ; jnz .sized
///   call .probe
///   mov  [size], eax
/// .sized:
///   mov  r15, rsp                         ; the unaligned rsp
///   cmp  eax, 1 ; je .plain
///   sub  rsp, rax ; and rsp, -64          ; the area: `xsave` wants it 64-byte aligned
///   push r15 ; push r15                   ; [rsp] = the old rsp, [rsp+8] != 0: an area
///   lea  rcx, [rsp+16+512] ; xor edx, edx
///   mov  [rcx], rdx ... mov [rcx+56], rdx ; zero the header of the area
///   mov  eax, XSAVE_COMPONENTS            ; edx:eax = the components
///   xsave64 [rsp+16]
///   jmp  .call
/// .probe: ... ret
/// [size]: .long 0
/// .plain:
///   and  rsp, -16
///   push 0 ; push r15                     ; [rsp] = the old rsp, [rsp+8] = 0: no area
/// .call:
///   mov  <arg1>, r13 ; mov <arg2>, r14
///   sub  rsp, 32                          ; Windows x64 shadow space, after aligning
///   <load handler into rax>
///   call rax
///   add  rsp, 32
///   cmp  qword [rsp+8], 0 ; je .done
///   mov  eax, XSAVE_COMPONENTS ; xor edx, edx
///   xrstor64 [rsp+16]
/// .done:
///   pop  rsp                              ; rsp = [rsp] = the old rsp
/// ```
///
/// Both frames leave `rsp` 16-byte aligned at the `call`: 64-byte aligned less two pushes,
/// or 16-byte aligned less two pushes. Nothing is stored below `rsp`, so a signal that
/// arrives in the middle finds everything in place.
///
/// Every general register and the flags are in the RegContext and are restored from it,
/// so the block may use them freely; it leaves `rbp` alone, so that a handler that walks
/// frame pointers still finds the frames of the hooked code. The caller has set up the
/// handler's arguments (`rdi`/`rcx`, `rsi`/`rdx`); the block hands them over unchanged.
///
/// The area is 832 bytes with AVX, and with AVX-512 2432 (the layout of AMD) or 2688 (that
/// of Intel): together with the padding less than a page below memory that the callers
/// have just written, so `rsp` can be lowered in one step without probing for a guard page
/// (Windows grows a stack one page at a time).
///
/// `current_va` is the address of `code[0]`. The block has the same length at every
/// address.
fn emit_aligned_hook_call(
    code: &mut Vec<u8>,
    current_va: u64,
    source: &HookSource,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    windows_abi: bool,
) -> Result<()> {
    // Where the XSAVE area is in the frame: above the two words pushed below it.
    const AREA: u8 = 16;
    let (arg1, arg2) = if windows_abi {
        (REG_RCX, REG_RDX)
    } else {
        (REG_RDI, REG_RSI)
    };

    emit_mov_reg_reg(code, REG_R13, arg1);
    emit_mov_reg_reg(code, REG_R14, arg2);

    // eax = the size of the XSAVE area: cached, or probed and then cached.
    code.extend_from_slice(&[0x8B, 0x05]); // mov eax, [rip+size]
    let load_size = emit_placeholder32(code);
    code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    let jnz_sized = emit_jcc_rel8(code, 0x75); // jnz .sized
    code.push(0xE8); // call .probe
    let call_probe = emit_placeholder32(code);
    code.extend_from_slice(&[0x89, 0x05]); // mov [rip+size], eax
    let store_size = emit_placeholder32(code);
    let sized = code.len();
    patch_rel8(code, jnz_sized, sized)?;

    emit_mov_reg_reg(code, REG_R15, REG_RSP);
    code.extend_from_slice(&[0x83, 0xF8, XSAVE_UNAVAILABLE as u8]); // cmp eax, 1
    code.extend_from_slice(&[0x0F, 0x84]); // je .plain
    let je_plain = emit_placeholder32(code);

    // The frame with an XSAVE area.
    code.extend_from_slice(&[0x48, 0x29, 0xC4]); // sub rsp, rax
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xC0]); // and rsp, -64
    code.extend_from_slice(&[0x41, 0x57, 0x41, 0x57]); // push r15; push r15
    code.extend_from_slice(&[0x48, 0x8D, 0x8C, 0x24]); // lea rcx, [rsp + AREA + header]
    code.extend_from_slice(&(u32::from(AREA) + XSAVE_HEADER_OFFSET).to_le_bytes());
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    code.extend_from_slice(&[0x48, 0x89, 0x11]); // mov [rcx], rdx
    for offset in (8..XSAVE_HEADER_SIZE as u8).step_by(8) {
        code.extend_from_slice(&[0x48, 0x89, 0x51, offset]); // mov [rcx+offset], rdx
    }
    code.push(0xB8); // mov eax, XSAVE_COMPONENTS (edx is zero)
    code.extend_from_slice(&XSAVE_COMPONENTS.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x0F, 0xAE, 0x64, 0x24, AREA]); // xsave64 [rsp+AREA]
    code.push(0xE9); // jmp .call
    let jmp_call = emit_placeholder32(code);

    // Off the usual path: the probe and the size cache.
    let probe = code.len();
    patch_rel32(code, call_probe, probe)?;
    emit_xsave_size_probe(code)?;
    let size = emit_xsave_size_cache(code, current_va);
    patch_rel32(code, load_size, size)?;
    patch_rel32(code, store_size, size)?;

    // The plain frame.
    let plain = code.len();
    patch_rel32(code, je_plain, plain)?;
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    code.extend_from_slice(&[0x6A, 0x00]); // push 0
    code.extend_from_slice(&[0x41, 0x57]); // push r15

    let call = code.len();
    patch_rel32(code, jmp_call, call)?;
    emit_mov_reg_reg(code, arg1, REG_R13);
    emit_mov_reg_reg(code, arg2, REG_R14);
    emit_pre_call_shadow(code, windows_abi);
    emit_hook_call(code, current_va, source, hook_data_va, shellcode_va);
    emit_post_call_shadow(code, windows_abi);

    code.extend_from_slice(&[0x48, 0x83, 0x7C, 0x24, 0x08, 0x00]); // cmp qword [rsp+8], 0
    let je_done = emit_jcc_rel8(code, 0x74); // je .done
    code.push(0xB8); // mov eax, XSAVE_COMPONENTS
    code.extend_from_slice(&XSAVE_COMPONENTS.to_le_bytes());
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    code.extend_from_slice(&[0x48, 0x0F, 0xAE, 0x6C, 0x24, AREA]); // xrstor64 [rsp+AREA]
    let done = code.len();
    patch_rel8(code, je_done, done)?;
    code.push(0x5C); // pop rsp
    Ok(())
}

/// Return the red zone size for the given ABI.
fn red_zone_size(windows_abi: bool) -> i32 {
    if windows_abi { RED_ZONE_NONE } else { RED_ZONE }
}

/// Relocate displaced instructions from `orig_ip` to `new_ip`, for trampolines where
/// only a jump back to the original code follows them.
///
/// A trailing `call` is rewritten so the callee returns into the original code rather
/// than into the trampoline (see [`crate::x86_reloc`]).
fn relocate_instructions(bytes: &[u8], orig_ip: u64, new_ip: u64) -> Result<Vec<u8>> {
    crate::x86_reloc::relocate_displaced(
        bytes,
        orig_ip,
        new_ip,
        64,
        crate::x86_reloc::CallPolicy::Transform,
    )
}

/// As [`relocate_instructions`], for trampolines that run more code (a post-hook
/// handler) after the displaced instructions. A `call` there is an error, because a
/// rewritten call never returns to the trampoline.
fn relocate_instructions_then_continue(bytes: &[u8], orig_ip: u64, new_ip: u64) -> Result<Vec<u8>> {
    crate::x86_reloc::relocate_displaced(
        bytes,
        orig_ip,
        new_ip,
        64,
        crate::x86_reloc::CallPolicy::Reject,
    )
}

/// Generate a hook trampoline for the given resolved hook.
///
/// Dispatches to the appropriate generator based on hook mode and target ABI.
///
/// - `trampoline_va`: VA where this trampoline will be placed.
/// - `hook`: the resolved hook definition.
/// - `hook_data_va`: base VA of the hook data area (for library symbol slots).
/// - `shellcode_va`: VA where shellcode blob is placed (for shellcode hooks).
/// - `abi`: target architecture and calling convention.
/// - `toggle_va`: optional VA of the 1-byte toggle flag for this hook.
pub fn generate_hook_trampoline(
    trampoline_va: u64,
    hook: &ResolvedHook,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    abi: TargetAbi,
    toggle_va: Option<u64>,
) -> Result<Trampoline> {
    if hook.mode == HookMode::Return {
        anyhow::bail!(
            "Return mode hooks must use generate_return_hook_trampolines() (hook at 0x{:x})",
            hook.target_va,
        );
    }
    match abi {
        TargetAbi::Win32 => generate_pe32_hook_trampoline(
            trampoline_va,
            hook,
            hook_data_va,
            shellcode_va,
            toggle_va,
        ),
        TargetAbi::Aarch64 => {
            #[cfg(feature = "aarch64")]
            {
                crate::arch::aarch64::hook_trampoline::generate_hook_trampoline(
                    trampoline_va,
                    hook,
                    hook_data_va,
                    shellcode_va,
                    toggle_va,
                )
            }
            #[cfg(not(feature = "aarch64"))]
            {
                anyhow::bail!("AArch64 hook trampolines require --features aarch64")
            }
        }
        TargetAbi::SysV64 => generate_x86_64_hook_trampoline(
            trampoline_va,
            hook,
            hook_data_va,
            shellcode_va,
            toggle_va,
            false,
        ),
        TargetAbi::Win64 => generate_x86_64_hook_trampoline(
            trampoline_va,
            hook,
            hook_data_va,
            shellcode_va,
            toggle_va,
            true,
        ),
    }
}

/// Generate a pair of trampolines for a Return mode hook.
///
/// Return hooks require two trampolines:
/// 1. **Entry trampoline** (placed at `entry_va`, at most [`RETURN_ENTRY_MAX_SIZE`] bytes):
///    evaluates the hook's toggle and condition (the condition sees the function's
///    arguments, not its result), claims a free slot of the hook's pool for the original
///    return address, replaces the return address with the stub of that slot, then runs
///    the displaced instructions and jumps into the function body. When the pool of
///    [`RETURN_POOL_SLOTS`] slots is full the activation runs without the hook.
/// 2. **Return blob** (placed at `ret_tramp_va`, 8-byte aligned): the stubs, the common
///    return code and the slot pool. When the function hits RET, its stub enters the
///    common code, which saves the registers, calls the handler, restores them, frees the
///    slot and returns to the original caller.
///
/// The x86 generators ignore `return_slot_va` (the pool lives in the return blob); only the
/// AArch64 generator uses that 8-byte data slot.
pub fn generate_return_hook_trampolines(
    rctx: &ReturnHookContext,
    hook: &ResolvedHook,
    abi: TargetAbi,
) -> Result<(Trampoline, Trampoline)> {
    assert_eq!(
        hook.mode,
        HookMode::Return,
        "generate_return_hook_trampolines requires Return mode"
    );
    match abi {
        TargetAbi::Win32 => generate_return_hook_trampolines_pe32(rctx, hook),
        TargetAbi::Aarch64 => {
            #[cfg(feature = "aarch64")]
            {
                crate::arch::aarch64::hook_trampoline::generate_return_hook_trampolines(rctx, hook)
            }
            #[cfg(not(feature = "aarch64"))]
            {
                anyhow::bail!("AArch64 hook trampolines require --features aarch64")
            }
        }
        TargetAbi::SysV64 => generate_return_hook_trampolines_x86_64(rctx, hook, false),
        TargetAbi::Win64 => generate_return_hook_trampolines_x86_64(rctx, hook, true),
    }
}

/// Generate a chained hook trampoline for multiple hooks on the same target VA.
///
/// All hooks must target the same VA and have the same mode (or pre+post mix).
/// Handlers are called in order within a single save/restore frame.
///
/// - `trampoline_va`: VA where this trampoline will be placed.
/// - `hooks`: the hooks in the chain (same target VA).
/// - `hook_data_va`: base VA of the hook data area (for library symbol slots).
/// - `shellcode_vas`: shellcode VA for each hook (Some for shellcode, None for library).
/// - `abi`: target architecture and calling convention.
/// - `toggle_vas`: per-hook toggle VAs (Some for hooks with toggles, None otherwise).
pub fn generate_chained_hook_trampoline(
    trampoline_va: u64,
    hooks: &[&ResolvedHook],
    hook_data_va: u64,
    shellcode_vas: &[Option<u64>],
    abi: TargetAbi,
    toggle_vas: &[Option<u64>],
) -> Result<Trampoline> {
    assert!(!hooks.is_empty());
    assert_eq!(hooks.len(), shellcode_vas.len());
    assert_eq!(hooks.len(), toggle_vas.len());

    // Return mode cannot participate in chains.
    let has_return = hooks.iter().any(|h| h.mode == HookMode::Return);
    if has_return {
        anyhow::bail!(
            "chained hooks at 0x{:x}: return mode cannot be mixed with other hooks",
            hooks[0].target_va,
        );
    }

    // A function can be replaced only once: a second handler would overwrite the result of
    // the first, and the original code would never run. (The hooks are checked when they
    // are resolved; this guards the generators themselves, PE32 included.)
    let replace_count = hooks.iter().filter(|h| h.mode == HookMode::Replace).count();
    if replace_count > 1 {
        anyhow::bail!(
            "chained hooks at 0x{:x}: {} replace hooks on one target, but a function can be \
             replaced only once",
            hooks[0].target_va,
            replace_count,
        );
    }

    // Check for replace mixed with pre/post.
    let has_replace = hooks.iter().any(|h| h.mode == HookMode::Replace);
    let has_pre_or_post = hooks
        .iter()
        .any(|h| h.mode == HookMode::Pre || h.mode == HookMode::Post);

    if has_replace && has_pre_or_post {
        anyhow::bail!(
            "chained hooks at 0x{:x}: replace mode cannot be mixed with pre/post",
            hooks[0].target_va,
        );
    }

    // PE32 (32-bit x86) dispatch -- handles all same-mode chains.
    if abi == TargetAbi::Win32 {
        let mode = hooks[0].mode;
        for (i, hook) in hooks.iter().enumerate().skip(1) {
            if hook.mode != mode {
                anyhow::bail!(
                    "chained hooks at 0x{:x}: mixed modes ({:?} vs {:?}) at index {} (PE32 does not support mixed chains)",
                    hooks[0].target_va,
                    mode,
                    hook.mode,
                    i,
                );
            }
        }
        return generate_pe32_chained_hook_trampoline(
            trampoline_va,
            hooks,
            mode,
            hook_data_va,
            shellcode_vas,
            toggle_vas,
        );
    }

    let is_aarch64 = abi == TargetAbi::Aarch64;
    let windows_abi = abi == TargetAbi::Win64;

    // Check for mixed pre+post (new mixed-mode path).
    let has_pre = hooks.iter().any(|h| h.mode == HookMode::Pre);
    let has_post = hooks.iter().any(|h| h.mode == HookMode::Post);
    let is_mixed = has_pre && has_post;

    if is_mixed {
        // Mixed pre+post chaining.
        if is_aarch64 {
            #[cfg(feature = "aarch64")]
            {
                return crate::arch::aarch64::hook_trampoline::generate_mixed_chain_trampoline_aarch64(
                    trampoline_va, hooks, hook_data_va, shellcode_vas, toggle_vas,
                );
            }
            #[cfg(not(feature = "aarch64"))]
            {
                anyhow::bail!("AArch64 hook trampolines require --features aarch64")
            }
        } else {
            return generate_x86_64_mixed_chain_trampoline(
                trampoline_va,
                hooks,
                hook_data_va,
                shellcode_vas,
                toggle_vas,
                windows_abi,
            );
        }
    }

    // All same mode -- existing codegen.
    let mode = hooks[0].mode;
    for (i, hook) in hooks.iter().enumerate().skip(1) {
        if hook.mode != mode {
            anyhow::bail!(
                "chained hooks at 0x{:x}: mixed modes ({:?} vs {:?}) at index {}",
                hooks[0].target_va,
                mode,
                hook.mode,
                i,
            );
        }
    }

    if is_aarch64 {
        #[cfg(feature = "aarch64")]
        {
            crate::arch::aarch64::hook_trampoline::generate_chained_hook_trampoline(
                trampoline_va,
                hooks,
                hook_data_va,
                shellcode_vas,
                toggle_vas,
            )
        }
        #[cfg(not(feature = "aarch64"))]
        {
            anyhow::bail!("AArch64 hook trampolines require --features aarch64")
        }
    } else {
        generate_x86_64_chained_hook_trampoline(
            trampoline_va,
            hooks,
            mode,
            hook_data_va,
            shellcode_vas,
            toggle_vas,
            windows_abi,
        )
    }
}

/// x86_64 chained hook trampoline generation.
fn generate_x86_64_chained_hook_trampoline(
    trampoline_va: u64,
    hooks: &[&ResolvedHook],
    mode: HookMode,
    hook_data_va: u64,
    shellcode_vas: &[Option<u64>],
    toggle_vas: &[Option<u64>],
    windows_abi: bool,
) -> Result<Trampoline> {
    // All hooks share the same target_va, displaced_bytes, displaced_len.
    let hook0 = hooks[0];
    let return_va = hook0.target_va + hook0.displaced_len as u64;
    let mut code = Vec::with_capacity(512);

    // For post mode, displaced instructions come first.
    if mode == HookMode::Post {
        let displaced_va = trampoline_va + code.len() as u64;
        let relocated = relocate_instructions_then_continue(
            &hook0.displaced_bytes,
            hook0.target_va,
            displaced_va,
        )
        .context("failed to relocate displaced instructions for chained hook")?;
        code.extend_from_slice(&relocated);
    }

    // 1. Skip red zone
    emit_red_zone_skip(&mut code, windows_abi);

    // 2. Allocate RegContext
    emit_lea_rsp_sub(&mut code, REG_CONTEXT_SIZE as u32);

    // 3. Save all registers
    emit_save_regs(&mut code, hook0.target_va, windows_abi);
    emit_save_xmm(&mut code);

    // For replace mode, set arg2 = ptr to original stub (fixup later).
    let lea_arg2_fixup_pos = if mode == HookMode::Replace {
        Some(emit_replace_arg2_lea(&mut code, windows_abi))
    } else {
        None
    };

    // 4. Call each hook handler in sequence.
    for (i, hook) in hooks.iter().enumerate() {
        // Per-hook toggle check (if present).
        let toggle_fixup =
            toggle_vas[i].map(|tva| emit_toggle_check_x86_64(&mut code, trampoline_va, tva));

        // Per-hook condition check (if present).
        let per_hook_fixup = if let Some(ref cond) = hook.condition {
            Some(emit_condition_check_x86_64(&mut code, cond)?)
        } else {
            None
        };

        // Refresh arg1 = rsp (&RegContext) before each call.
        emit_arg1_from_rsp(&mut code, windows_abi);

        // Align the stack and call this hook's handler.
        emit_aligned_hook_call(
            &mut code,
            trampoline_va,
            &hook.source,
            hook_data_va,
            shellcode_vas[i],
            windows_abi,
        )?;

        // Fixup per-hook condition skip.
        if let Some(fixup_pos) = per_hook_fixup {
            let target = code.len();
            fixup_condition_skip(&mut code, fixup_pos, target);
        }

        // Fixup toggle skip.
        if let Some(fixup_pos) = toggle_fixup {
            let target = code.len();
            fixup_toggle_skip(&mut code, fixup_pos, target);
        }
    }

    // 5. Restore all registers
    emit_restore_xmm(&mut code);
    emit_restore_regs(&mut code);

    // 6. Deallocate RegContext
    emit_lea_rsp_add(&mut code, REG_CONTEXT_SIZE as u32);

    // 7. Restore red zone
    emit_red_zone_restore(&mut code, windows_abi);

    match mode {
        HookMode::Pre => {
            // 8. Displaced instructions + JMP return_va
            let displaced_va = trampoline_va + code.len() as u64;
            let relocated =
                relocate_instructions(&hook0.displaced_bytes, hook0.target_va, displaced_va)
                    .context("failed to relocate displaced instructions for chained pre-hook")?;
            code.extend_from_slice(&relocated);

            let jmp_ip = trampoline_va + code.len() as u64 + 5;
            let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
            code.push(0xE9); // JMP rel32
            code.extend_from_slice(&jmp_rel.to_le_bytes());
        }
        HookMode::Post => {
            // Displaced instructions already emitted at start. Just JMP.
            let jmp_ip = trampoline_va + code.len() as u64 + 5;
            let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
            code.push(0xE9); // JMP rel32
            code.extend_from_slice(&jmp_rel.to_le_bytes());
        }
        HookMode::Replace => {
            // RET to caller.
            code.push(0xC3); // RET

            // Append original function stub.
            let stub_offset = code.len();
            let stub_va = trampoline_va + stub_offset as u64;

            // Fix up lea arg2 displacement.
            if let Some(fixup_pos) = lea_arg2_fixup_pos {
                let lea_rip_after = trampoline_va + fixup_pos as u64 + 7;
                let lea_disp = (stub_va as i64 - lea_rip_after as i64) as i32;
                code[fixup_pos + 3..fixup_pos + 7].copy_from_slice(&lea_disp.to_le_bytes());
            }

            let displaced_va = trampoline_va + code.len() as u64;
            let relocated =
                relocate_instructions(&hook0.displaced_bytes, hook0.target_va, displaced_va)
                    .context(
                        "failed to relocate displaced instructions for chained replace hook",
                    )?;
            code.extend_from_slice(&relocated);

            let jmp2_ip = trampoline_va + code.len() as u64 + 5;
            let jmp2_rel = (return_va as i64 - jmp2_ip as i64) as i32;
            code.push(0xE9); // JMP rel32
            code.extend_from_slice(&jmp2_rel.to_le_bytes());
        }
        // Return mode is rejected before this match is reached.
        _ => unreachable!(),
    }

    Ok(Trampoline {
        va: trampoline_va,
        code,
    })
}

/// x86_64 mixed pre+post chained hook trampoline.
///
/// Sequence:
/// 1. Save regs -> run pre hooks (with toggle/condition each) -> restore regs
/// 2. Displaced instructions
/// 3. Save regs -> run post hooks (with toggle/condition each) -> restore regs
/// 4. JMP return_va
fn generate_x86_64_mixed_chain_trampoline(
    trampoline_va: u64,
    hooks: &[&ResolvedHook],
    hook_data_va: u64,
    shellcode_vas: &[Option<u64>],
    toggle_vas: &[Option<u64>],
    windows_abi: bool,
) -> Result<Trampoline> {
    let hook0 = hooks[0];
    let return_va = hook0.target_va + hook0.displaced_len as u64;
    let mut code = Vec::with_capacity(1024);

    // Partition hooks into pre and post.
    let pre_indices: Vec<usize> = hooks
        .iter()
        .enumerate()
        .filter(|(_, h)| h.mode == HookMode::Pre)
        .map(|(i, _)| i)
        .collect();
    let post_indices: Vec<usize> = hooks
        .iter()
        .enumerate()
        .filter(|(_, h)| h.mode == HookMode::Post)
        .map(|(i, _)| i)
        .collect();

    // === Pre hooks ===
    // 1. Skip red zone
    emit_red_zone_skip(&mut code, windows_abi);

    // 2. Allocate RegContext
    emit_lea_rsp_sub(&mut code, REG_CONTEXT_SIZE as u32);

    // 3. Save all registers
    emit_save_regs(&mut code, hook0.target_va, windows_abi);
    emit_save_xmm(&mut code);

    // 4. Call pre hooks
    for &i in &pre_indices {
        let hook = hooks[i];

        let toggle_fixup =
            toggle_vas[i].map(|tva| emit_toggle_check_x86_64(&mut code, trampoline_va, tva));

        let cond_fixup = if let Some(ref cond) = hook.condition {
            Some(emit_condition_check_x86_64(&mut code, cond)?)
        } else {
            None
        };

        emit_arg1_from_rsp(&mut code, windows_abi);
        emit_aligned_hook_call(
            &mut code,
            trampoline_va,
            &hook.source,
            hook_data_va,
            shellcode_vas[i],
            windows_abi,
        )?;

        if let Some(fixup_pos) = cond_fixup {
            let target = code.len();
            fixup_condition_skip(&mut code, fixup_pos, target);
        }
        if let Some(fixup_pos) = toggle_fixup {
            let target = code.len();
            fixup_toggle_skip(&mut code, fixup_pos, target);
        }
    }

    // 5. Restore all registers
    emit_restore_xmm(&mut code);
    emit_restore_regs(&mut code);

    // 6. Deallocate RegContext
    emit_lea_rsp_add(&mut code, REG_CONTEXT_SIZE as u32);

    // 7. Restore red zone
    emit_red_zone_restore(&mut code, windows_abi);

    // === Displaced instructions ===
    let displaced_va = trampoline_va + code.len() as u64;
    let relocated =
        relocate_instructions_then_continue(&hook0.displaced_bytes, hook0.target_va, displaced_va)
            .context("failed to relocate displaced instructions for mixed chain hook")?;
    code.extend_from_slice(&relocated);

    // === Post hooks ===
    // 8. Skip red zone
    emit_red_zone_skip(&mut code, windows_abi);

    // 9. Allocate RegContext
    emit_lea_rsp_sub(&mut code, REG_CONTEXT_SIZE as u32);

    // 10. Save all registers
    emit_save_regs(&mut code, hook0.target_va, windows_abi);
    emit_save_xmm(&mut code);

    // 11. Call post hooks
    for &i in &post_indices {
        let hook = hooks[i];

        let toggle_fixup =
            toggle_vas[i].map(|tva| emit_toggle_check_x86_64(&mut code, trampoline_va, tva));

        let cond_fixup = if let Some(ref cond) = hook.condition {
            Some(emit_condition_check_x86_64(&mut code, cond)?)
        } else {
            None
        };

        emit_arg1_from_rsp(&mut code, windows_abi);
        emit_aligned_hook_call(
            &mut code,
            trampoline_va,
            &hook.source,
            hook_data_va,
            shellcode_vas[i],
            windows_abi,
        )?;

        if let Some(fixup_pos) = cond_fixup {
            let target = code.len();
            fixup_condition_skip(&mut code, fixup_pos, target);
        }
        if let Some(fixup_pos) = toggle_fixup {
            let target = code.len();
            fixup_toggle_skip(&mut code, fixup_pos, target);
        }
    }

    // 12. Restore all registers
    emit_restore_xmm(&mut code);
    emit_restore_regs(&mut code);

    // 13. Deallocate RegContext
    emit_lea_rsp_add(&mut code, REG_CONTEXT_SIZE as u32);

    // 14. Restore red zone
    emit_red_zone_restore(&mut code, windows_abi);

    // 15. JMP return_va
    let jmp_ip = trampoline_va + code.len() as u64 + 5;
    let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
    code.push(0xE9);
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    Ok(Trampoline {
        va: trampoline_va,
        code,
    })
}

/// x86_64 hook trampoline dispatch.
fn generate_x86_64_hook_trampoline(
    trampoline_va: u64,
    hook: &ResolvedHook,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    toggle_va: Option<u64>,
    windows_abi: bool,
) -> Result<Trampoline> {
    match hook.mode {
        HookMode::Pre => generate_pre_hook_trampoline(
            trampoline_va,
            hook,
            hook_data_va,
            shellcode_va,
            toggle_va,
            windows_abi,
        ),
        HookMode::Post => generate_post_hook_trampoline(
            trampoline_va,
            hook,
            hook_data_va,
            shellcode_va,
            toggle_va,
            windows_abi,
        ),
        HookMode::Replace => generate_replace_hook_trampoline(
            trampoline_va,
            hook,
            hook_data_va,
            shellcode_va,
            toggle_va,
            windows_abi,
        ),
        HookMode::Return => anyhow::bail!(
            "Return mode hooks must use generate_return_hook_trampolines() (hook at 0x{:x})",
            hook.target_va,
        ),
    }
}

/// Emit a toggle check for x86_64: load toggle byte, test, jz to skip.
///
/// Returns the byte offset of the jz rel32 displacement (for fixup),
/// or None if no toggle_va was provided.
fn emit_toggle_check_x86_64(code: &mut Vec<u8>, trampoline_va: u64, toggle_va: u64) -> usize {
    // movzx eax, byte [rip + disp32]   ; 0F B6 05 <disp32>  (7 bytes)
    let rip_after = trampoline_va + code.len() as u64 + 7;
    let disp = (toggle_va as i64 - rip_after as i64) as i32;
    code.extend_from_slice(&[0x0F, 0xB6, 0x05]);
    code.extend_from_slice(&disp.to_le_bytes());

    // test al, al                      ; 84 C0  (2 bytes)
    code.extend_from_slice(&[0x84, 0xC0]);

    // jz rel32                         ; 0F 84 <disp32>  (6 bytes)
    code.extend_from_slice(&[0x0F, 0x84]);
    let fixup_pos = code.len();
    code.extend_from_slice(&0i32.to_le_bytes()); // placeholder

    fixup_pos
}

/// Fix up a jz rel32 placeholder emitted by emit_toggle_check_x86_64.
fn fixup_toggle_skip(code: &mut [u8], fixup_pos: usize, skip_target_offset: usize) {
    let rel32 = (skip_target_offset as i32) - (fixup_pos as i32 + 4);
    code[fixup_pos..fixup_pos + 4].copy_from_slice(&rel32.to_le_bytes());
}

/// Emit the save-all-registers block into `code`.
///
/// Saves all 16 GPRs + rflags into a RegContext at [rsp].
/// Caller must have already allocated REG_CONTEXT_SIZE bytes on the stack.
/// Also stores the target VA (immutable) at [rsp+128] (rip field).
///
/// Returns the number of bytes emitted.
fn emit_save_regs(code: &mut Vec<u8>, target_va: u64, windows_abi: bool) {
    emit_save_regs_biased(code, target_va, windows_abi, 0);
}

/// As [`emit_save_regs`], for a trampoline that pushed `rsp_bias` bytes of its own
/// before skipping the red zone: the saved `rsp` is what the hooked code had, so the
/// bias is added back.
fn emit_save_regs_biased(code: &mut Vec<u8>, target_va: u64, windows_abi: bool, rsp_bias: i32) {
    // Store GPRs into RegContext at [rsp].
    // Layout: rax=+0, rbx=+8, rcx=+16, rdx=+24, rsi=+32, rdi=+40,
    //         rbp=+48, rsp=+56, r8=+64, r9=+72, r10=+80, r11=+88,
    //         r12=+96, r13=+104, r14=+112, r15=+120, rip=+128, rflags=+136

    // mov [rsp+0], rax    ; 48 89 04 24
    emit_mov_to_rsp_off(code, 0x48, 0x89, 0x04, 0); // rax -> +0
    emit_mov_to_rsp_off(code, 0x48, 0x89, 0x1C, 8); // rbx -> +8
    emit_mov_to_rsp_off(code, 0x48, 0x89, 0x0C, 16); // rcx -> +16
    emit_mov_to_rsp_off(code, 0x48, 0x89, 0x14, 24); // rdx -> +24
    emit_mov_to_rsp_off(code, 0x48, 0x89, 0x34, 32); // rsi -> +32
    emit_mov_to_rsp_off(code, 0x48, 0x89, 0x3C, 40); // rdi -> +40
    emit_mov_to_rsp_off(code, 0x48, 0x89, 0x2C, 48); // rbp -> +48

    // For RSP, we need to compute the original RSP value:
    // original_rsp = current_rsp + REG_CONTEXT_SIZE + red_zone (+ the caller's own pushes)
    // lea rax, [rsp + delta]
    // mov [rsp+56], rax
    let orig_rsp_delta = (REG_CONTEXT_SIZE as i32) + red_zone_size(windows_abi) + rsp_bias;
    // lea rax, [rsp + delta]   ; 48 8D 84 24 <disp32>
    code.extend_from_slice(&[0x48, 0x8D, 0x84, 0x24]);
    code.extend_from_slice(&orig_rsp_delta.to_le_bytes());
    // mov [rsp+56], rax        ; 48 89 44 24 38
    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 56]);

    // r8..r15
    emit_mov_to_rsp_off(code, 0x4C, 0x89, 0x04, 64); // r8 -> +64  (offset fits in i8)
    emit_mov_to_rsp_off(code, 0x4C, 0x89, 0x0C, 72); // r9 -> +72
    emit_mov_to_rsp_off(code, 0x4C, 0x89, 0x14, 80); // r10 -> +80
    emit_mov_to_rsp_off(code, 0x4C, 0x89, 0x1C, 88); // r11 -> +88
    emit_mov_to_rsp_off(code, 0x4C, 0x89, 0x24, 96); // r12 -> +96
    emit_mov_to_rsp_off(code, 0x4C, 0x89, 0x2C, 104); // r13 -> +104
    emit_mov_to_rsp_off(code, 0x4C, 0x89, 0x34, 112); // r14 -> +112
    emit_mov_to_rsp_off(code, 0x4C, 0x89, 0x3C, 120); // r15 -> +120

    // Store target_va in the rip field (information for the hook; never loaded back).
    // mov rax, imm64    ; 48 B8 <imm64>
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&target_va.to_le_bytes());
    // mov [rsp+REG_CONTEXT_RIP], rax ; 48 89 84 24 <disp32>
    code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    code.extend_from_slice(&REG_CONTEXT_RIP.to_le_bytes());

    // Save rflags via pushfq/pop rax/mov [rsp+REG_CONTEXT_RFLAGS], rax.
    // pushfq    ; 9C
    code.push(0x9C);
    // pop rax   ; 58
    code.push(0x58);
    // mov [rsp+REG_CONTEXT_RFLAGS], rax  ; 48 89 84 24 <disp32>
    code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    code.extend_from_slice(&REG_CONTEXT_RFLAGS.to_le_bytes());
}

/// Emit `mov [rsp+offset], reg` using SIB byte addressing.
///
/// For offsets that fit in i8, use disp8 form. Otherwise disp32.
/// `rex`: REX prefix byte (0x48 for rax-rdi/rbp/rsp, 0x4C for r8-r15)
/// `opcode`: 0x89 (mov r/m64, r64)
/// `modrm_reg_nibble`: the reg-field bits of ModR/M (e.g. 0x04=rax, 0x0C=rcx, 0x1C=rbx).
///   Combined with mod and r/m=100 (SIB follows) to form the full ModR/M byte.
fn emit_mov_to_rsp_off(code: &mut Vec<u8>, rex: u8, opcode: u8, modrm_reg_nibble: u8, offset: i32) {
    // Encoding: REX opcode ModR/M SIB [disp]
    // ModR/M = mod | reg | r/m=100 (SIB follows)
    // SIB = 0x24 = 00|100|100 (base=RSP, no index)
    // disp8 form: mod=01, disp32 form: mod=10

    if (-128..=127).contains(&offset) {
        // mod=01 (disp8), r/m=100 (SIB follows)
        // modrm = 01|reg|100
        // The modrm_reg_nibble is actually (reg<<3)|0x04 for the rsp case
        // So modrm = 0x44 + (reg<<3) - 0x04 + 0x04 = 0x44 | (modrm_reg_nibble & 0x38)
        let modrm = 0x44 | (modrm_reg_nibble & 0x38);
        code.extend_from_slice(&[rex, opcode, modrm, 0x24, offset as u8]);
    } else {
        // mod=10 (disp32), r/m=100 (SIB follows)
        let modrm = 0x84 | (modrm_reg_nibble & 0x38);
        code.extend_from_slice(&[rex, opcode, modrm, 0x24]);
        code.extend_from_slice(&offset.to_le_bytes());
    }
}

/// Emit the restore-all-registers block from RegContext at [rsp].
fn emit_restore_regs(code: &mut Vec<u8>) {
    // Restore rflags first (before clobbering rax).
    // mov rax, [rsp+REG_CONTEXT_RFLAGS]  ; 48 8B 84 24 <disp32>
    code.extend_from_slice(&[0x48, 0x8B, 0x84, 0x24]);
    code.extend_from_slice(&REG_CONTEXT_RFLAGS.to_le_bytes());
    // push rax ; 50
    code.push(0x50);
    // popfq   ; 9D
    code.push(0x9D);

    // r15..r8 (reverse order doesn't matter, just restore all)
    emit_mov_from_rsp_off(code, 0x4C, 0x8B, 0x3C, 120); // r15 <- +120
    emit_mov_from_rsp_off(code, 0x4C, 0x8B, 0x34, 112); // r14 <- +112
    emit_mov_from_rsp_off(code, 0x4C, 0x8B, 0x2C, 104); // r13 <- +104
    emit_mov_from_rsp_off(code, 0x4C, 0x8B, 0x24, 96); // r12 <- +96
    emit_mov_from_rsp_off(code, 0x4C, 0x8B, 0x1C, 88); // r11 <- +88
    emit_mov_from_rsp_off(code, 0x4C, 0x8B, 0x14, 80); // r10 <- +80
    emit_mov_from_rsp_off(code, 0x4C, 0x8B, 0x0C, 72); // r9 <- +72
    emit_mov_from_rsp_off(code, 0x4C, 0x8B, 0x04, 64); // r8 <- +64

    // rbp, rdi, rsi, rdx, rcx, rbx (skip rsp — we'll fix that with add)
    emit_mov_from_rsp_off(code, 0x48, 0x8B, 0x2C, 48); // rbp <- +48
    emit_mov_from_rsp_off(code, 0x48, 0x8B, 0x3C, 40); // rdi <- +40
    emit_mov_from_rsp_off(code, 0x48, 0x8B, 0x34, 32); // rsi <- +32
    emit_mov_from_rsp_off(code, 0x48, 0x8B, 0x14, 24); // rdx <- +24
    emit_mov_from_rsp_off(code, 0x48, 0x8B, 0x0C, 16); // rcx <- +16
    emit_mov_from_rsp_off(code, 0x48, 0x8B, 0x1C, 8); // rbx <- +8
    // rax last (used as scratch above)
    emit_mov_from_rsp_off(code, 0x48, 0x8B, 0x04, 0); // rax <- +0
}

/// Save XMM0-XMM15 to the stack (256 bytes).
///
/// Hook handlers are arbitrary compiled code that freely uses SSE/AVX registers.
/// On Windows x64, XMM6-XMM15 are callee-saved — failing to preserve them is
/// an ABI violation. On SysV x86-64, all XMM registers are caller-saved, but
/// the hook trampoline inserts a call where none existed in the original code,
/// so any live XMM values at the hook point would be clobbered.
///
/// Uses movdqu (unaligned 128-bit move) since stack alignment is not guaranteed
/// to be 16-byte at this point.
///
/// These are the low 128 bits only, and the copies that a handler can read and edit
/// (they sit right below the RegContext). The rest of the vector state is saved around
/// each handler call, see [`emit_aligned_hook_call`].
fn emit_save_xmm(code: &mut Vec<u8>) {
    // sub rsp, 256
    code.extend_from_slice(&[0x48, 0x81, 0xEC]);
    code.extend_from_slice(&XMM_SAVE_SIZE.to_le_bytes());

    for i in 0u8..16 {
        let offset = (i as i32) * 16;
        // movdqu [rsp+offset], xmm<i>
        // Encoding: F3 (0F|44) 0F 7F /r
        // For xmm0-xmm7: F3 0F 7F ModRM
        // For xmm8-xmm15: F3 44 0F 7F ModRM (REX.R prefix)
        if i < 8 {
            code.extend_from_slice(&[0xF3, 0x0F, 0x7F]);
        } else {
            code.extend_from_slice(&[0xF3, 0x44, 0x0F, 0x7F]);
        }
        let reg = i & 7;
        if offset == 0 {
            // ModRM: mod=00, reg=reg, rm=100 (SIB follows), SIB: base=rsp, index=none
            code.extend_from_slice(&[(reg << 3) | 0x04, 0x24]);
        } else if offset <= 127 {
            // ModRM: mod=01, reg=reg, rm=100, SIB, disp8
            code.extend_from_slice(&[0x44 | (reg << 3), 0x24, offset as u8]);
        } else {
            // ModRM: mod=10, reg=reg, rm=100, SIB, disp32
            code.extend_from_slice(&[0x84 | (reg << 3), 0x24]);
            code.extend_from_slice(&offset.to_le_bytes());
        }
    }
}

/// Restore XMM0-XMM15 from the stack and deallocate (256 bytes).
///
/// The loads must stay legacy SSE `movdqu`: unlike its VEX form, it leaves bits 128 and
/// up of the register alone, which `xrstor` has just put back after the handler call.
fn emit_restore_xmm(code: &mut Vec<u8>) {
    for i in 0u8..16 {
        let offset = (i as i32) * 16;
        // movdqu xmm<i>, [rsp+offset]
        // Encoding: F3 (0F|44) 0F 6F /r
        if i < 8 {
            code.extend_from_slice(&[0xF3, 0x0F, 0x6F]);
        } else {
            code.extend_from_slice(&[0xF3, 0x44, 0x0F, 0x6F]);
        }
        let reg = i & 7;
        if offset == 0 {
            code.extend_from_slice(&[(reg << 3) | 0x04, 0x24]);
        } else if offset <= 127 {
            code.extend_from_slice(&[0x44 | (reg << 3), 0x24, offset as u8]);
        } else {
            code.extend_from_slice(&[0x84 | (reg << 3), 0x24]);
            code.extend_from_slice(&offset.to_le_bytes());
        }
    }

    // add rsp, 256
    code.extend_from_slice(&[0x48, 0x81, 0xC4]);
    code.extend_from_slice(&XMM_SAVE_SIZE.to_le_bytes());
}

/// Emit `mov reg, [rsp+offset]`.
fn emit_mov_from_rsp_off(
    code: &mut Vec<u8>,
    rex: u8,
    opcode: u8,
    modrm_reg_nibble: u8,
    offset: i32,
) {
    emit_mov_to_rsp_off(code, rex, opcode, modrm_reg_nibble, offset);
}

/// Emit the hook call sequence: load address + call rax.
///
/// For library symbols: `mov rax, [rip + disp_to_data_slot]` (indirect via data slot).
/// For shellcode: `lea rax, [rip + disp_to_shellcode]` (direct to embedded code).
fn emit_hook_call(
    code: &mut Vec<u8>,
    current_va: u64,
    source: &HookSource,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
) {
    match source {
        HookSource::LibrarySymbol {
            data_slot_index, ..
        } => {
            // mov rax, [rip + disp]  ; 48 8B 05 <disp32>  (7 bytes)
            let slot_va = hook_data_va + (*data_slot_index as u64) * 8;
            let rip_after = current_va + code.len() as u64 + 7;
            let disp = (slot_va as i64 - rip_after as i64) as i32;
            code.extend_from_slice(&[0x48, 0x8B, 0x05]);
            code.extend_from_slice(&disp.to_le_bytes());
        }
        HookSource::Shellcode(_) => {
            // lea rax, [rip + disp]  ; 48 8D 05 <disp32>  (7 bytes)
            let sc_va = shellcode_va.expect("shellcode_va must be set for shellcode hooks");
            let rip_after = current_va + code.len() as u64 + 7;
            let disp = (sc_va as i64 - rip_after as i64) as i32;
            code.extend_from_slice(&[0x48, 0x8D, 0x05]);
            code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    // call rax  ; FF D0  (2 bytes)
    code.extend_from_slice(&[0xFF, 0xD0]);
}

/// Map an x86_64 register name to its byte offset in the RegContext struct.
///
/// Public so that the test that compiles `include/truant_regctx.h` can compare the C
/// struct with what the trampolines really use.
pub fn reg_context_offset_x86_64(reg: &str) -> Result<i32> {
    match reg {
        "rax" => Ok(0),
        "rbx" => Ok(8),
        "rcx" => Ok(16),
        "rdx" => Ok(24),
        "rsi" => Ok(32),
        "rdi" => Ok(40),
        "rbp" => Ok(48),
        "rsp" => Ok(56),
        "r8" => Ok(64),
        "r9" => Ok(72),
        "r10" => Ok(80),
        "r11" => Ok(88),
        "r12" => Ok(96),
        "r13" => Ok(104),
        "r14" => Ok(112),
        "r15" => Ok(120),
        _ => anyhow::bail!("unknown x86_64 register '{}'", reg),
    }
}

/// Emit an x86_64 condition check that reads a register from the RegContext
/// on the stack, compares it, and emits a Jcc rel32 to skip the hook call
/// when the condition is FALSE.
///
/// Returns the byte offset in `code` where the Jcc rel32 displacement starts
/// (for later fixup once the skip target address is known).
fn emit_condition_check_x86_64(code: &mut Vec<u8>, condition: &HookCondition) -> Result<usize> {
    let reg_offset = reg_context_offset_x86_64(&condition.register)?;

    // Load the register value from RegContext: mov rax, [rsp + XMM_SAVE_SIZE + reg_offset]
    emit_mov_from_rsp_off(code, 0x48, 0x8B, 0x04, XMM_SAVE_SIZE as i32 + reg_offset);

    if condition.op == CondOp::BitSet || condition.op == CondOp::BitClear {
        // The mask goes through r11 as a full 64-bit immediate: `test`/`and`/`cmp` take a
        // sign-extended imm32, which turns every mask from 0x8000_0000 up into a mask that
        // also covers bits 32..63. r11 is saved in the RegContext, so it is free here.
        // mov r11, imm64
        code.extend_from_slice(&[0x49, 0xBB]);
        code.extend_from_slice(&condition.value.to_le_bytes());
        if condition.op == CondOp::BitSet {
            // All mask bits set: (reg & mask) == mask.
            // and rax, r11; cmp rax, r11
            code.extend_from_slice(&[0x4C, 0x21, 0xD8]);
            code.extend_from_slice(&[0x4C, 0x39, 0xD8]);
        } else {
            // All mask bits clear: (reg & mask) == 0.
            // test rax, r11
            code.extend_from_slice(&[0x4C, 0x85, 0xD8]);
        }
    } else {
        // CMP rax, value
        if condition.value <= i32::MAX as u64 {
            // cmp rax, imm32 (sign-extended): 48 3D <imm32>
            code.extend_from_slice(&[0x48, 0x3D]);
            code.extend_from_slice(&(condition.value as u32).to_le_bytes());
        } else {
            // mov rcx, imm64; cmp rax, rcx
            code.extend_from_slice(&[0x48, 0xB9]);
            code.extend_from_slice(&condition.value.to_le_bytes());
            // cmp rax, rcx: 48 39 C8
            code.extend_from_slice(&[0x48, 0x39, 0xC8]);
        }
    }

    // Jcc rel32 — skip hook when condition is FALSE.
    // The Jcc is the INVERSE of the condition: if cond says "eq", we skip
    // when NOT equal (JNE).
    let jcc_opcode = jcc_skip_opcode(condition.op);

    // 0F 8x <rel32> — 6-byte near conditional jump
    code.extend_from_slice(&[0x0F, jcc_opcode]);
    let fixup_pos = code.len();
    code.extend_from_slice(&0i32.to_le_bytes()); // placeholder displacement

    Ok(fixup_pos)
}

/// The `0F 8x` opcode of the conditional jump that SKIPS the hook, given the flags the
/// comparison for `op` leaves behind (shared by the x86-64 and PE32 checks).
fn jcc_skip_opcode(op: CondOp) -> u8 {
    match op {
        CondOp::Eq => 0x85,  // JNE — skip if not equal
        CondOp::Ne => 0x84,  // JE  — skip if equal
        CondOp::Gt => 0x86,  // JBE — skip if below or equal (unsigned)
        CondOp::Gte => 0x82, // JB  — skip if below (unsigned)
        CondOp::Lt => 0x83,  // JAE — skip if above or equal (unsigned)
        CondOp::Lte => 0x87, // JA  — skip if above (unsigned)
        // `cmp (reg & mask), mask` leaves ZF=1 when every mask bit is set.
        CondOp::BitSet => 0x85, // JNE — skip if some mask bit is clear
        // `test reg, mask` leaves ZF=1 when every mask bit is clear.
        CondOp::BitClear => 0x85, // JNE — skip if some mask bit is set
    }
}

/// Fix up a Jcc rel32 placeholder to jump to the current code position.
///
/// `fixup_pos` is the byte offset in `code` where the rel32 displacement
/// starts (returned by `emit_condition_check_x86_64`).
fn fixup_condition_skip(code: &mut [u8], fixup_pos: usize, skip_target_offset: usize) {
    // Jcc instruction ends at fixup_pos + 4. rel32 is relative to that.
    let rel32 = (skip_target_offset as i32) - (fixup_pos as i32 + 4);
    code[fixup_pos..fixup_pos + 4].copy_from_slice(&rel32.to_le_bytes());
}

/// Generate a pre-hook trampoline.
///
/// Sequence:
/// 1. Skip red zone
/// 2. Allocate RegContext
/// 3. Save all registers + rflags
/// 4. mov rdi, rsp (arg1 = &RegContext)
/// 5. Align stack to 16 bytes
/// 6. Call hook
/// 7. Remove alignment
/// 8. Restore all registers
/// 9. Deallocate RegContext
/// 10. Restore red zone
/// 11. Execute relocated displaced instructions
/// 12. JMP to return_va
fn generate_pre_hook_trampoline(
    trampoline_va: u64,
    hook: &ResolvedHook,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    toggle_va: Option<u64>,
    windows_abi: bool,
) -> Result<Trampoline> {
    let return_va = hook.target_va + hook.displaced_len as u64;
    let mut code = Vec::with_capacity(512);

    // 1. Skip red zone
    emit_red_zone_skip(&mut code, windows_abi);

    // 2. Allocate RegContext: sub rsp, 144
    emit_lea_rsp_sub(&mut code, REG_CONTEXT_SIZE as u32);

    // 3. Save all registers
    emit_save_regs(&mut code, hook.target_va, windows_abi);
    emit_save_xmm(&mut code);

    // 3a. Toggle check (if present) — skip hook call if toggle is 0.
    let toggle_fixup = toggle_va.map(|tva| emit_toggle_check_x86_64(&mut code, trampoline_va, tva));

    // 3b. Condition check (if present) — skip hook call if predicate is false.
    let cond_fixup = if let Some(ref cond) = hook.condition {
        Some(emit_condition_check_x86_64(&mut code, cond)?)
    } else {
        None
    };

    // 4. arg1 = &RegContext (rdi on SysV, rcx on Windows)
    emit_arg1_from_rsp(&mut code, windows_abi);

    // 5. Align the stack (the site's rsp can be anything), call the handler, undo.
    emit_aligned_hook_call(
        &mut code,
        trampoline_va,
        &hook.source,
        hook_data_va,
        shellcode_va,
        windows_abi,
    )?;

    // 7b. Fixup condition skip target (jumps here to skip the hook call).
    if let Some(fixup_pos) = cond_fixup {
        let target = code.len();
        fixup_condition_skip(&mut code, fixup_pos, target);
    }

    // 7c. Fixup toggle skip target.
    if let Some(fixup_pos) = toggle_fixup {
        let target = code.len();
        fixup_toggle_skip(&mut code, fixup_pos, target);
    }

    // 8. Restore all registers
    emit_restore_xmm(&mut code);
    emit_restore_regs(&mut code);

    // 9. Deallocate RegContext: add rsp, 144
    emit_lea_rsp_add(&mut code, REG_CONTEXT_SIZE as u32);

    // 10. Restore red zone
    emit_red_zone_restore(&mut code, windows_abi);

    // 11. Relocated displaced instructions
    let displaced_va = trampoline_va + code.len() as u64;
    let relocated = relocate_instructions(&hook.displaced_bytes, hook.target_va, displaced_va)
        .with_context(|| {
            format!(
                "failed to relocate displaced instructions for hook at 0x{:x}",
                hook.target_va,
            )
        })?;
    code.extend_from_slice(&relocated);

    // 12. JMP return_va
    let jmp_ip = trampoline_va + code.len() as u64 + 5;
    let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
    code.push(0xE9);
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    Ok(Trampoline {
        va: trampoline_va,
        code,
    })
}

/// Generate a post-hook trampoline.
///
/// Same as pre-hook but displaced instructions execute BEFORE the hook call.
fn generate_post_hook_trampoline(
    trampoline_va: u64,
    hook: &ResolvedHook,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    toggle_va: Option<u64>,
    windows_abi: bool,
) -> Result<Trampoline> {
    let return_va = hook.target_va + hook.displaced_len as u64;
    let mut code = Vec::with_capacity(512);

    // 1. Execute relocated displaced instructions FIRST
    let displaced_va = trampoline_va + code.len() as u64;
    let relocated =
        relocate_instructions_then_continue(&hook.displaced_bytes, hook.target_va, displaced_va)
            .with_context(|| {
                format!(
                    "failed to relocate displaced instructions for hook at 0x{:x}",
                    hook.target_va,
                )
            })?;
    code.extend_from_slice(&relocated);

    // 2. Skip red zone
    emit_red_zone_skip(&mut code, windows_abi);

    // 3. Allocate RegContext
    emit_lea_rsp_sub(&mut code, REG_CONTEXT_SIZE as u32);

    // 4. Save all registers
    emit_save_regs(&mut code, hook.target_va, windows_abi);
    emit_save_xmm(&mut code);

    // 4a. Toggle check (if present).
    let toggle_fixup = toggle_va.map(|tva| emit_toggle_check_x86_64(&mut code, trampoline_va, tva));

    // 4b. Condition check (if present).
    let cond_fixup = if let Some(ref cond) = hook.condition {
        Some(emit_condition_check_x86_64(&mut code, cond)?)
    } else {
        None
    };

    // 5. arg1 = &RegContext
    emit_arg1_from_rsp(&mut code, windows_abi);

    // 6. Align the stack (the displaced instructions may have moved rsp), call, undo.
    emit_aligned_hook_call(
        &mut code,
        trampoline_va,
        &hook.source,
        hook_data_va,
        shellcode_va,
        windows_abi,
    )?;

    // 8b. Fixup condition skip target.
    if let Some(fixup_pos) = cond_fixup {
        let target = code.len();
        fixup_condition_skip(&mut code, fixup_pos, target);
    }

    // 8c. Fixup toggle skip target.
    if let Some(fixup_pos) = toggle_fixup {
        let target = code.len();
        fixup_toggle_skip(&mut code, fixup_pos, target);
    }

    // 9. Restore all registers
    emit_restore_xmm(&mut code);
    emit_restore_regs(&mut code);

    // 10. Deallocate RegContext
    emit_lea_rsp_add(&mut code, REG_CONTEXT_SIZE as u32);

    // 11. Restore red zone
    emit_red_zone_restore(&mut code, windows_abi);

    // 12. JMP return_va
    let jmp_ip = trampoline_va + code.len() as u64 + 5;
    let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
    code.push(0xE9);
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    Ok(Trampoline {
        va: trampoline_va,
        code,
    })
}

/// Generate a replace-hook trampoline.
///
/// The hook handler receives:
/// - rdi (arg1) = &RegContext
/// - rsi (arg2) = pointer to original function stub
///
/// After the hook returns, we restore registers and jump to return_va
/// (skipping the displaced instructions in the main flow).
///
/// An "original function stub" is appended after the main trampoline:
///   - relocated displaced instructions
///   - JMP (target_va + displaced_len) to continue the original function
fn generate_replace_hook_trampoline(
    trampoline_va: u64,
    hook: &ResolvedHook,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    toggle_va: Option<u64>,
    windows_abi: bool,
) -> Result<Trampoline> {
    let return_va = hook.target_va + hook.displaced_len as u64;
    let mut code = Vec::with_capacity(512);

    // === Main trampoline ===

    // 1. Skip red zone
    emit_red_zone_skip(&mut code, windows_abi);

    // 2. Allocate RegContext
    emit_lea_rsp_sub(&mut code, REG_CONTEXT_SIZE as u32);

    // 3. Save all registers
    emit_save_regs(&mut code, hook.target_va, windows_abi);
    emit_save_xmm(&mut code);

    // 3a. Toggle check (if present) — skip to fallback path when toggle is 0.
    let toggle_fixup = toggle_va.map(|tva| emit_toggle_check_x86_64(&mut code, trampoline_va, tva));

    // 3b. Condition check (if present) — skip to fallback path when false.
    let cond_fixup = if let Some(ref cond) = hook.condition {
        Some(emit_condition_check_x86_64(&mut code, cond)?)
    } else {
        None
    };

    // 4. arg1 = &RegContext (rdi on SysV, rcx on Windows)
    emit_arg1_from_rsp(&mut code, windows_abi);

    // 5. arg2 = original function stub pointer (rsi on SysV, rdx on Windows)
    // We don't know the stub offset yet — emit placeholder, fix up after.
    let lea_arg2_fixup_pos = emit_replace_arg2_lea(&mut code, windows_abi);

    // 6. Align the stack, call the handler, undo.
    emit_aligned_hook_call(
        &mut code,
        trampoline_va,
        &hook.source,
        hook_data_va,
        shellcode_va,
        windows_abi,
    )?;

    // 9. Restore all registers (hook may have modified RegContext)
    emit_restore_xmm(&mut code);
    emit_restore_regs(&mut code);

    // 10. Deallocate RegContext
    emit_lea_rsp_add(&mut code, REG_CONTEXT_SIZE as u32);

    // 11. Restore red zone
    emit_red_zone_restore(&mut code, windows_abi);

    // 12. RET to caller — the hook has fully replaced the function.
    code.push(0xC3);

    // === Fallback path (toggle/condition was false) ===
    // When a toggle or condition is present and evaluates to false, we skip the
    // hook call and execute the original code instead: restore → displaced → JMP.
    let has_fallback = toggle_fixup.is_some() || cond_fixup.is_some();
    if has_fallback {
        let fallback_target = code.len();
        if let Some(fixup_pos) = toggle_fixup {
            fixup_toggle_skip(&mut code, fixup_pos, fallback_target);
        }
        if let Some(fixup_pos) = cond_fixup {
            fixup_condition_skip(&mut code, fixup_pos, fallback_target);
        }

        // Restore all registers
        emit_restore_xmm(&mut code);
        emit_restore_regs(&mut code);

        // Deallocate RegContext (lea to avoid clobbering flags)
        emit_lea_rsp_add(&mut code, REG_CONTEXT_SIZE as u32);

        // Restore red zone
        emit_red_zone_restore(&mut code, windows_abi);

        // Execute displaced instructions
        let displaced_va = trampoline_va + code.len() as u64;
        let relocated = relocate_instructions(
            &hook.displaced_bytes,
            hook.target_va,
            displaced_va,
        ).with_context(|| format!(
            "failed to relocate displaced instructions for conditional replace hook at 0x{:x}",
            hook.target_va,
        ))?;
        code.extend_from_slice(&relocated);

        // JMP to continue original function
        let jmp_ip = trampoline_va + code.len() as u64 + 5;
        let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
        code.push(0xE9);
        code.extend_from_slice(&jmp_rel.to_le_bytes());
    }

    // === Original function stub (for when hook fires and wants to call original) ===
    let stub_offset = code.len();
    let stub_va = trampoline_va + stub_offset as u64;

    // Fix up the lea arg2 displacement.
    let lea_rip_after = trampoline_va + lea_arg2_fixup_pos as u64 + 7;
    let lea_disp = (stub_va as i64 - lea_rip_after as i64) as i32;
    code[lea_arg2_fixup_pos + 3..lea_arg2_fixup_pos + 7].copy_from_slice(&lea_disp.to_le_bytes());

    // Relocated displaced instructions
    let displaced_va = trampoline_va + code.len() as u64;
    let relocated = relocate_instructions(&hook.displaced_bytes, hook.target_va, displaced_va)
        .with_context(|| {
            format!(
                "failed to relocate displaced instructions for replace hook at 0x{:x}",
                hook.target_va,
            )
        })?;
    code.extend_from_slice(&relocated);

    // JMP to continue original function (target_va + displaced_len)
    let jmp2_ip = trampoline_va + code.len() as u64 + 5;
    let jmp2_rel = (return_va as i64 - jmp2_ip as i64) as i32;
    code.push(0xE9);
    code.extend_from_slice(&jmp2_rel.to_le_bytes());

    Ok(Trampoline {
        va: trampoline_va,
        code,
    })
}

// ===========================================================================
// Return hooks (x86-64 and PE32)
// ===========================================================================
//
// A return hook calls its handler when the hooked function returns. The entry trampoline
// therefore replaces the function's return address with the address of a stub of its own
// and has to remember the real one until then.
//
// One memory slot per hook is not enough: a recursive call, or a second thread inside the
// function, overwrites the slot and the first `ret` goes to the wrong place. So every hook
// owns a pool of `RETURN_POOL_SLOTS` slots. An activation claims a free slot with
// `lock cmpxchg` (slot 0 -> return address) and gets the stub that belongs to that slot as
// its return address; when the pool is full the activation runs without the hook. The stub
// pushes its slot number and enters the common return code, which calls the handler, frees
// the slot and returns to the real caller.
//
// The blob at `ret_tramp_va` is laid out as
//
//   stubs   RETURN_POOL_SLOTS * 8 bytes   push imm8 (slot); jmp common; nop
//   common  the register save, handler call, restore and release
//   pool    RETURN_POOL_SLOTS * 8 bytes   zero = free, else the saved return address
//
// The pool is writable because the new segment is RWX in every format the x86 generators
// serve (ELF, PE, Mach-O x86-64). The data slot that the patchers still reserve per return
// hook (`ReturnHookContext::return_slot_va`) is only used by the AArch64 generator.

/// How many activations of one return hook can be in flight at the same time (recursion
/// depth plus concurrent threads). One more activation runs without the hook.
pub const RETURN_POOL_SLOTS: usize = 32;

/// Space in bytes that the patchers reserve for the entry trampoline of a return hook,
/// in front of the return blob.
pub const RETURN_ENTRY_MAX_SIZE: usize = 256;

/// Bytes per pool slot; naturally aligned, which the atomic claim needs.
const RETURN_SLOT_SIZE: u64 = 8;

/// Bytes per return stub: `push imm8` (2) + `jmp rel32` (5) + `nop` (1).
const RETURN_STUB_SIZE: u64 = 8;

/// Size of the stub table at the start of the return blob.
const RETURN_STUB_TABLE: u64 = RETURN_POOL_SLOTS as u64 * RETURN_STUB_SIZE;

/// Size of the slot pool at the end of the return blob.
const RETURN_POOL_BYTES: usize = RETURN_POOL_SLOTS * RETURN_SLOT_SIZE as usize;

/// Emit a short conditional jump with a placeholder displacement and return the offset of
/// its rel8 operand, for [`patch_rel8`].
fn emit_jcc_rel8(code: &mut Vec<u8>, opcode: u8) -> usize {
    code.extend_from_slice(&[opcode, 0]);
    code.len() - 1
}

/// Point the short jump whose rel8 operand is at `operand` to the code offset `target`.
fn patch_rel8(code: &mut [u8], operand: usize, target: usize) -> Result<()> {
    let rel = i8::try_from(target as i64 - (operand as i64 + 1))
        .context("a short jump in a return trampoline is out of range")?;
    code[operand] = rel as u8;
    Ok(())
}

/// The address of the slot pool: right after the common code, 8-byte aligned.
fn return_pool_va(common_va: u64, common_len: usize) -> u64 {
    (common_va + common_len as u64 + RETURN_SLOT_SIZE - 1) & !(RETURN_SLOT_SIZE - 1)
}

/// Put the return blob together: the stub table, the common code, padding and the zeroed
/// slot pool at `pool_va`.
fn assemble_return_blob(
    stubs_va: u64,
    common_va: u64,
    common: &[u8],
    pool_va: u64,
) -> Result<Vec<u8>> {
    let pool_offset = (pool_va - stubs_va) as usize;
    let mut blob = Vec::with_capacity(pool_offset + RETURN_POOL_BYTES);
    for slot in 0..RETURN_POOL_SLOTS {
        let stub_va = stubs_va + slot as u64 * RETURN_STUB_SIZE;
        // push slot (imm8, sign-extended; the slot number is below 128); jmp common; nop
        blob.extend_from_slice(&[0x6A, slot as u8, 0xE9]);
        blob.extend_from_slice(&crate::addr::rel32(stub_va + 7, common_va)?.to_le_bytes());
        blob.push(0x90);
    }
    blob.extend_from_slice(common);
    blob.resize(pool_offset, 0xCC);
    blob.resize(pool_offset + RETURN_POOL_BYTES, 0);
    Ok(blob)
}

/// Refuse an entry trampoline that does not fit the space reserved in front of the
/// return blob (the patchers place the blob `RETURN_ENTRY_MAX_SIZE` bytes after it).
fn check_return_entry_size(
    entry: &[u8],
    entry_va: u64,
    stubs_va: u64,
    target_va: u64,
) -> Result<()> {
    let room = stubs_va
        .saturating_sub(entry_va)
        .min(RETURN_ENTRY_MAX_SIZE as u64);
    anyhow::ensure!(
        entry.len() as u64 <= room,
        "return hook at 0x{target_va:x}: the entry trampoline is {} bytes but only {room} are \
         reserved for it",
        entry.len(),
    );
    Ok(())
}

/// Map an x86-64 register name to its number in an instruction encoding.
fn x86_64_register_number(reg: &str) -> Result<u8> {
    Ok(match reg {
        "rax" => 0,
        "rcx" => 1,
        "rdx" => 2,
        "rbx" => 3,
        "rsp" => 4,
        "rbp" => 5,
        "rsi" => 6,
        "rdi" => 7,
        "r8" => 8,
        "r9" => 9,
        "r10" => 10,
        "r11" => 11,
        "r12" => 12,
        "r13" => 13,
        "r14" => 14,
        "r15" => 15,
        _ => anyhow::bail!("unknown x86_64 register '{}'", reg),
    })
}

/// The condition check of a return hook's entry trampoline: compare a register as the
/// function sees it on entry, and emit a Jcc rel32 that skips the hook when the condition
/// is FALSE. Returns the offset of the Jcc's displacement, for [`fixup_condition_skip`].
///
/// A return hook's condition is evaluated here and not at the `ret`: that is where the
/// arguments are still in their registers. The entry trampoline has pushed `r11`, `rdx`,
/// `rcx` and `rax` (in that order, so `[rsp]` is r11) after `rflags`, with the return
/// address above them; every other register is untouched. The subject goes into r11 and
/// the mask or the wide constant through rax, which are free to use.
fn emit_entry_condition_check_x86_64(
    code: &mut Vec<u8>,
    condition: &HookCondition,
    return_address_offset: u8,
) -> Result<usize> {
    match x86_64_register_number(&condition.register)? {
        // mov r11, [rsp + saved offset]
        0 => code.extend_from_slice(&[0x4C, 0x8B, 0x5C, 0x24, 24]), // rax
        1 => code.extend_from_slice(&[0x4C, 0x8B, 0x5C, 0x24, 16]), // rcx
        2 => code.extend_from_slice(&[0x4C, 0x8B, 0x5C, 0x24, 8]),  // rdx
        11 => code.extend_from_slice(&[0x4C, 0x8B, 0x1C, 0x24]),    // r11
        // rsp at the hook site is the address of the return address.
        // lea r11, [rsp + return_address_offset]
        4 => code.extend_from_slice(&[0x4C, 0x8D, 0x5C, 0x24, return_address_offset]),
        // mov r11, reg
        n => code.extend_from_slice(&[0x49 | ((n >> 3) << 2), 0x89, 0xC3 | ((n & 7) << 3)]),
    }

    match condition.op {
        CondOp::BitSet | CondOp::BitClear => {
            // mov rax, imm64
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&condition.value.to_le_bytes());
            if condition.op == CondOp::BitSet {
                // All mask bits set: (reg & mask) == mask.
                code.extend_from_slice(&[0x49, 0x21, 0xC3]); // and r11, rax
                code.extend_from_slice(&[0x49, 0x39, 0xC3]); // cmp r11, rax
            } else {
                // All mask bits clear: (reg & mask) == 0.
                code.extend_from_slice(&[0x49, 0x85, 0xC3]); // test r11, rax
            }
        }
        _ => {
            if condition.value <= i32::MAX as u64 {
                // cmp r11, imm32 (sign-extended)
                code.extend_from_slice(&[0x49, 0x81, 0xFB]);
                code.extend_from_slice(&(condition.value as u32).to_le_bytes());
            } else {
                // mov rax, imm64; cmp r11, rax
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&condition.value.to_le_bytes());
                code.extend_from_slice(&[0x49, 0x39, 0xC3]);
            }
        }
    }

    code.extend_from_slice(&[0x0F, jcc_skip_opcode(condition.op)]);
    let fixup_pos = code.len();
    code.extend_from_slice(&0i32.to_le_bytes()); // placeholder displacement
    Ok(fixup_pos)
}

/// Build the entry trampoline of an x86-64 return hook (see [`generate_return_hook_trampolines`]).
///
/// ```text
///   pushfq; push rax; push rcx; push rdx; push r11   ; scratch, below the return address
///   [toggle off          -> .skip]
///   [condition is false  -> .skip]                   ; the arguments are still live here
///   mov  rdx, [rsp+40]                               ; the real return address
///   lea  r11, [rip+pool]
///   mov  ecx, 32
/// .try:
///   cmp  qword [r11], 0
///   jne  .next
///   xor  eax, eax
///   lock cmpxchg [r11], rdx                          ; claim: slot = 0 -> return address
///   je   .claimed
/// .next:
///   add  r11, 8
///   dec  ecx
///   jnz  .try
///   jmp  .skip                                       ; pool full: this activation is not hooked
/// .claimed:
///   lea  rax, [r11 + (stubs - pool)]                 ; the stub of the claimed slot
///   mov  [rsp+40], rax                               ; becomes the return address
/// .skip:
///   pop r11; pop rdx; pop rcx; pop rax; popfq
///   <displaced instructions>
///   jmp  function body
/// ```
fn build_return_entry_x86_64(
    rctx: &ReturnHookContext,
    hook: &ResolvedHook,
    pool_va: u64,
    stubs_va: u64,
) -> Result<Vec<u8>> {
    // After the five pushes: [rsp] r11, [rsp+8] rdx, [rsp+16] rcx, [rsp+24] rax,
    // [rsp+32] rflags, [rsp+40] the return address.
    const RETURN_ADDRESS: u8 = 40;
    let entry_va = rctx.entry_va;
    let return_va = hook.target_va + hook.displaced_len as u64;
    let mut code = Vec::with_capacity(192);

    code.push(0x9C); // pushfq
    code.push(0x50); // push rax
    code.push(0x51); // push rcx
    code.push(0x52); // push rdx
    code.extend_from_slice(&[0x41, 0x53]); // push r11

    // A disabled hook or a false condition leaves the return address alone.
    let mut skips = Vec::new();
    if let Some(toggle_va) = rctx.toggle_va {
        skips.push(emit_toggle_check_x86_64(&mut code, entry_va, toggle_va));
    }
    if let Some(ref condition) = hook.condition {
        skips.push(emit_entry_condition_check_x86_64(
            &mut code,
            condition,
            RETURN_ADDRESS,
        )?);
    }

    // mov rdx, [rsp+40]
    code.extend_from_slice(&[0x48, 0x8B, 0x54, 0x24, RETURN_ADDRESS]);
    // lea r11, [rip+pool]
    code.extend_from_slice(&[0x4C, 0x8D, 0x1D]);
    let next_ip = entry_va + code.len() as u64 + 4;
    code.extend_from_slice(&crate::addr::rel32(next_ip, pool_va)?.to_le_bytes());
    // mov ecx, RETURN_POOL_SLOTS
    code.push(0xB9);
    code.extend_from_slice(&(RETURN_POOL_SLOTS as u32).to_le_bytes());

    let try_slot = code.len();
    code.extend_from_slice(&[0x49, 0x83, 0x3B, 0x00]); // cmp qword [r11], 0
    let jne_next = emit_jcc_rel8(&mut code, 0x75); // jne .next: do not lock a taken slot
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0xF0, 0x49, 0x0F, 0xB1, 0x13]); // lock cmpxchg [r11], rdx
    let je_claimed = emit_jcc_rel8(&mut code, 0x74); // je .claimed
    let next_slot = code.len(); // .next:
    patch_rel8(&mut code, jne_next, next_slot)?;
    code.extend_from_slice(&[0x49, 0x83, 0xC3, RETURN_SLOT_SIZE as u8]); // add r11, 8
    code.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
    let jnz_try = emit_jcc_rel8(&mut code, 0x75); // jnz .try
    patch_rel8(&mut code, jnz_try, try_slot)?;
    code.push(0xE9); // jmp .skip: every slot is taken
    skips.push(code.len());
    code.extend_from_slice(&0i32.to_le_bytes());
    let claimed = code.len(); // .claimed:
    patch_rel8(&mut code, je_claimed, claimed)?;

    // lea rax, [r11 + (stubs - pool)]
    code.extend_from_slice(&[0x49, 0x8D, 0x83]);
    code.extend_from_slice(&crate::addr::rel32(pool_va, stubs_va)?.to_le_bytes());
    // mov [rsp+40], rax
    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, RETURN_ADDRESS]);

    // .skip:
    let skip_target = code.len();
    for fixup in skips {
        fixup_condition_skip(&mut code, fixup, skip_target);
    }
    code.extend_from_slice(&[0x41, 0x5B]); // pop r11
    code.push(0x5A); // pop rdx
    code.push(0x59); // pop rcx
    code.push(0x58); // pop rax
    code.push(0x9D); // popfq

    // The displaced instructions, then back into the function body.
    let displaced_va = entry_va + code.len() as u64;
    let relocated = relocate_instructions(&hook.displaced_bytes, hook.target_va, displaced_va)
        .with_context(|| {
            format!(
                "failed to relocate displaced instructions for return hook entry at 0x{:x}",
                hook.target_va,
            )
        })?;
    code.extend_from_slice(&relocated);
    code.push(0xE9); // jmp return_va
    let next_ip = entry_va + code.len() as u64 + 4;
    code.extend_from_slice(&crate::addr::rel32(next_ip, return_va)?.to_le_bytes());
    Ok(code)
}

/// Build the common return code of an x86-64 return hook: what every stub jumps to,
/// entered with the stub's slot number on top of the stack.
///
/// ```text
///   slot number -> slot address (without disturbing r10/r11)
///   <red zone skip> <RegContext + XMM save, rsp biased by the slot address on the stack>
///   [toggle off -> skip the call]
///   call handler (aligned)
///   <restore>
///   push r11                      ; kept: the caller may have a value in it
///   mov  r11, [rsp+8]             ; the slot address
///   push qword [r11]              ; the real return address ...
///   pop  qword [rsp+8]            ; ... takes the place of the slot address
///   mov  qword [r11], 0           ; then the slot is free
///   pop  r11
///   ret
/// ```
///
/// No register is changed. A call may change r10 and r11 by the System V and the Windows
/// x64 conventions, but a caller that knows the function it calls relies on more than the
/// convention: GCC keeps values across the call of a local function in the registers that
/// the function leaves alone (`-fipa-ra`, on at `-O2`).
fn build_return_common_x86_64(
    common_va: u64,
    pool_va: u64,
    hook: &ResolvedHook,
    rctx: &ReturnHookContext,
    windows_abi: bool,
) -> Result<Vec<u8>> {
    let mut code = Vec::with_capacity(768);

    // [rsp] = the slot number pushed by the stub. Replace it with the slot's address.
    code.extend_from_slice(&[0x41, 0x52]); // push r10
    code.extend_from_slice(&[0x41, 0x53]); // push r11
    code.extend_from_slice(&[0x4C, 0x8B, 0x5C, 0x24, 0x10]); // mov r11, [rsp+16]
    code.extend_from_slice(&[0x4C, 0x8D, 0x15]); // lea r10, [rip+pool]
    let next_ip = common_va + code.len() as u64 + 4;
    code.extend_from_slice(&crate::addr::rel32(next_ip, pool_va)?.to_le_bytes());
    code.extend_from_slice(&[0x4F, 0x8D, 0x1C, 0xDA]); // lea r11, [r10 + r11*8]
    code.extend_from_slice(&[0x4C, 0x89, 0x5C, 0x24, 0x10]); // mov [rsp+16], r11
    code.extend_from_slice(&[0x41, 0x5B]); // pop r11
    code.extend_from_slice(&[0x41, 0x5A]); // pop r10

    // The register context. The slot address pushed above is 8 bytes the hooked code did
    // not have on its stack.
    emit_red_zone_skip(&mut code, windows_abi);
    emit_lea_rsp_sub(&mut code, REG_CONTEXT_SIZE as u32);
    emit_save_regs_biased(&mut code, hook.target_va, windows_abi, 8);
    emit_save_xmm(&mut code);

    // The hook may have been switched off since the function was entered.
    let toggle_fixup = rctx
        .toggle_va
        .map(|toggle_va| emit_toggle_check_x86_64(&mut code, common_va, toggle_va));

    emit_arg1_from_rsp(&mut code, windows_abi);
    emit_aligned_hook_call(
        &mut code,
        common_va,
        &hook.source,
        rctx.hook_data_va,
        rctx.shellcode_va,
        windows_abi,
    )?;

    if let Some(fixup_pos) = toggle_fixup {
        let target = code.len();
        fixup_toggle_skip(&mut code, fixup_pos, target);
    }

    emit_restore_xmm(&mut code);
    emit_restore_regs(&mut code);
    emit_lea_rsp_add(&mut code, REG_CONTEXT_SIZE as u32);
    emit_red_zone_restore(&mut code, windows_abi);

    // [rsp] = the slot address. The real return address takes its place, the slot is
    // freed after that, and r11 is as the function left it.
    code.extend_from_slice(&[0x41, 0x53]); // push r11
    code.extend_from_slice(&[0x4C, 0x8B, 0x5C, 0x24, 0x08]); // mov r11, [rsp+8]
    code.extend_from_slice(&[0x41, 0xFF, 0x33]); // push qword [r11]
    // pop qword [rsp+8]: the address is taken with the rsp that the pop leaves
    code.extend_from_slice(&[0x8F, 0x44, 0x24, 0x08]);
    code.extend_from_slice(&[0x49, 0xC7, 0x03, 0x00, 0x00, 0x00, 0x00]); // mov qword [r11], 0
    code.extend_from_slice(&[0x41, 0x5B]); // pop r11
    code.push(0xC3); // ret
    Ok(code)
}

/// Generate an x86_64 return hook: the entry trampoline (placed at the hook site) and the
/// return blob. See the comment above for the design; the entry trampoline is described at
/// [`build_return_entry_x86_64`] and the common return code at [`build_return_common_x86_64`].
fn generate_return_hook_trampolines_x86_64(
    rctx: &ReturnHookContext,
    hook: &ResolvedHook,
    windows_abi: bool,
) -> Result<(Trampoline, Trampoline)> {
    let stubs_va = rctx.ret_tramp_va;
    anyhow::ensure!(
        stubs_va.is_multiple_of(RETURN_SLOT_SIZE),
        "return hook at 0x{:x}: the return trampoline address 0x{stubs_va:x} is not 8-byte aligned",
        hook.target_va,
    );
    let common_va = stubs_va + RETURN_STUB_TABLE;

    // The common code has the same length whatever the pool address is, so generate it once
    // to find where the pool goes and once more with that address.
    let probe = build_return_common_x86_64(common_va, common_va, hook, rctx, windows_abi)?;
    let pool_va = return_pool_va(common_va, probe.len());
    let common = build_return_common_x86_64(common_va, pool_va, hook, rctx, windows_abi)?;
    anyhow::ensure!(
        common.len() == probe.len(),
        "return hook at 0x{:x}: the length of the return code depends on the pool address",
        hook.target_va,
    );

    let entry = build_return_entry_x86_64(rctx, hook, pool_va, stubs_va)?;
    check_return_entry_size(&entry, rctx.entry_va, stubs_va, hook.target_va)?;

    let blob = assemble_return_blob(stubs_va, common_va, &common, pool_va)?;
    Ok((
        Trampoline {
            va: rctx.entry_va,
            code: entry,
        },
        Trampoline {
            va: stubs_va,
            code: blob,
        },
    ))
}

// ===========================================================================
// PE32 (32-bit x86) hook trampoline generation
// ===========================================================================

/// 32-bit counterpart of [`relocate_instructions`].
fn relocate_instructions_pe32(bytes: &[u8], orig_ip: u64, new_ip: u64) -> Result<Vec<u8>> {
    crate::x86_reloc::relocate_displaced(
        bytes,
        orig_ip,
        new_ip,
        32,
        crate::x86_reloc::CallPolicy::Transform,
    )
}

/// 32-bit counterpart of [`relocate_instructions_then_continue`].
fn relocate_instructions_pe32_then_continue(
    bytes: &[u8],
    orig_ip: u64,
    new_ip: u64,
) -> Result<Vec<u8>> {
    crate::x86_reloc::relocate_displaced(
        bytes,
        orig_ip,
        new_ip,
        32,
        crate::x86_reloc::CallPolicy::Reject,
    )
}

/// Map an x86 (32-bit) register name to its byte offset in the PE32 RegContext struct.
///
/// PE32 RegContext layout (40 bytes):
///   edi=+0, esi=+4, ebp=+8, esp=+12 (the hooked code's), ebx=+16,
///   edx=+20, ecx=+24, eax=+28, eip=+32, eflags=+36
///
/// This mirrors the pushad order (eax first pushed = highest offset).
pub fn reg_context_offset_pe32(reg: &str) -> Result<i32> {
    match reg {
        "edi" => Ok(0),
        "esi" => Ok(4),
        "ebp" => Ok(8),
        "esp" => Ok(i32::from(REG_CONTEXT_ESP_PE32)),
        "ebx" => Ok(16),
        "edx" => Ok(20),
        "ecx" => Ok(24),
        "eax" => Ok(28),
        "eip" => Ok(32),
        "eflags" => Ok(36),
        _ => anyhow::bail!("unknown x86 (PE32) register '{}' — use eax-edi", reg),
    }
}

/// Byte offset of the `esp` field of the PE32 RegContext.
const REG_CONTEXT_ESP_PE32: u8 = 12;

/// The bytes a PE32 trampoline pushes above the `pushad` frame: eflags and the eip field.
const PE32_CONTEXT_HEAD: u8 = 8;

/// Emit PE32 save-all-registers: pushfd + pushad + store EIP field.
///
/// After this sequence, ESP points to a 40-byte RegContext with the layout:
///   [esp+0]=edi, [esp+4]=esi, [esp+8]=ebp, [esp+12]=esp of the hooked code,
///   [esp+16]=ebx, [esp+20]=edx, [esp+24]=ecx, [esp+28]=eax,
///   [esp+32]=eip_field, [esp+36]=eflags
///
/// We push eflags and eip first (at highest addresses), then pushad fills the rest.
fn emit_save_regs_pe32(code: &mut Vec<u8>, target_va: u64) {
    emit_save_regs_pe32_biased(code, target_va, 0);
}

/// As [`emit_save_regs_pe32`], for a trampoline that pushed `esp_bias` bytes of its own
/// before the context: the saved `esp` is what the hooked code had, so the bias is added
/// back.
///
/// `pushad` stores `esp` as it is when the instruction starts, and by then the trampoline
/// has pushed eflags and the eip field. The context used to keep that value, 8 below the
/// hooked code's `esp`, although a handler is promised "the value the hooked code had at
/// the hook site" (`include/truant_regctx.h`): one that read a stack argument or the
/// return address through it was two words off. The 64-bit contexts have always held the
/// hooked code's own `rsp`.
fn emit_save_regs_pe32_biased(code: &mut Vec<u8>, target_va: u64, esp_bias: u8) {
    // pushfd — push EFLAGS (4 bytes on stack)
    code.push(0x9C);

    // push imm32 (target_va as EIP field) — 5 bytes
    code.push(0x68);
    code.extend_from_slice(&(target_va as u32).to_le_bytes());

    // pushad — pushes eax, ecx, edx, ebx, esp, ebp, esi, edi (32 bytes)
    // This gives us the correct layout: edi at lowest address.
    code.push(0x60);

    // add dword [esp+12], 8 + bias — make the saved esp the hooked code's. (The flags are
    // already saved, so the `add` may change them.)
    code.extend_from_slice(&[
        0x83,
        0x44,
        0x24,
        REG_CONTEXT_ESP_PE32,
        PE32_CONTEXT_HEAD + esp_bias,
    ]);
}

/// Emit PE32 restore-all-registers: popad + skip EIP + popfd.
fn emit_restore_regs_pe32(code: &mut Vec<u8>) {
    // popad — restores edi, esi, ebp, (skips esp), ebx, edx, ecx, eax (32 bytes)
    code.push(0x61);

    // add esp, 4 — skip stored EIP field
    code.extend_from_slice(&[0x83, 0xC4, 0x04]);

    // popfd — restore EFLAGS
    code.push(0x9D);
}

/// Emit the PE32 handler call: build the cdecl argument frame on a 16-byte aligned
/// stack, load the handler address into eax, call it and restore `esp`, with the hooked
/// code's vector state put back afterwards.
///
/// The handler gets `RegContext*` and then `extra_args`. GCC for 32-bit Windows assumes
/// `esp % 16 == 0` at every `call` (the i386 convention), but `esp` at a hook site can be
/// anything that is 4-aligned, so align dynamically; the old `esp` is kept in the aligned
/// frame itself, above the arguments, because a handler may clobber callee-saved
/// registers and cdecl lets it overwrite its own argument slots.
///
/// The PE32 trampolines save no vector register themselves (there is nothing like the
/// `movdqu` area of the 64-bit ones), so without more a handler that touches xmm0-7, or
/// calls a C runtime function that does, changes them under the hooked code. As in
/// [`emit_aligned_hook_call`], the frame therefore holds an XSAVE area for
/// [`XSAVE_COMPONENTS`] when the CPU and the OS have XSAVE, sized by the same probe and
/// cached in a dword of the block; without XSAVE the frame is the plain one and nothing
/// is saved, as before.
///
/// ```text
///   mov  eax, [size]                      ; 0: not probed, 1: no XSAVE, else the size
///   test eax, eax ; jnz .sized
///   call .probe
///   mov  [size], eax
/// .sized:
///   mov  esi, esp                         ; esi = &RegContext, the unaligned esp
///   cmp  eax, 1 ; je .plain
///   sub  esp, eax ; and esp, -64          ; the area, 64-byte aligned
///   sub  esp, 32                          ; the frame below it
///   mov  [esp+16], esi                    ; [esp+16] != 0: there is an area
///   lea  ecx, [esp+32+512] ; xor edx, edx
///   mov  [ecx], edx ... mov [ecx+60], edx ; zero the header of the area
///   mov  eax, XSAVE_COMPONENTS            ; edx:eax = the components
///   xsave [esp+32]
///   jmp  .call
/// .probe: ... ret
/// [size]: .long 0
/// .plain:
///   and  esp, -16
///   sub  esp, 32
///   and  dword [esp+16], 0                ; no area
/// .call:
///   mov  [esp+12], esi                    ; the old esp, above the three argument slots
///   mov  [esp], esi                       ; arg1 = &RegContext
///   mov  dword [esp+4*n], x               ; the extra arguments
///   <load handler into eax>
///   call eax
///   cmp  dword [esp+16], 0 ; je .done
///   mov  eax, XSAVE_COMPONENTS ; xor edx, edx
///   xrstor [esp+32]
/// .done:
///   mov  esp, [esp+12]
/// ```
///
/// `esp` is 16-byte aligned at the `call` in both frames (64-byte aligned less 32, or
/// 16-byte aligned less 32). The flags and every general register are in the RegContext
/// and restored from it; `ebp` is left alone for handlers that walk frame pointers.
///
/// `current_va` is the address of `code[0]`. Returns the code offset of each extra
/// argument's immediate, for later fix-ups.
fn emit_hook_call_pe32(
    code: &mut Vec<u8>,
    current_va: u64,
    source: &HookSource,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    extra_args: &[u32],
) -> Result<Vec<usize>> {
    // The frame: three argument slots, the old esp, the "there is an area" word and
    // padding up to the XSAVE area.
    const OLD_ESP: u8 = 12;
    const HAS_AREA: u8 = 16;
    const AREA: u8 = 32;
    assert!(
        extra_args.len() <= 2,
        "PE32 hook call frame holds 3 arguments"
    );

    // eax = the size of the XSAVE area: cached, or probed and then cached.
    code.push(0xA1); // mov eax, [size]
    let load_size = emit_placeholder32(code);
    code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    let jnz_sized = emit_jcc_rel8(code, 0x75); // jnz .sized
    code.push(0xE8); // call .probe
    let call_probe = emit_placeholder32(code);
    code.push(0xA3); // mov [size], eax
    let store_size = emit_placeholder32(code);
    let sized = code.len();
    patch_rel8(code, jnz_sized, sized)?;

    code.extend_from_slice(&[0x89, 0xE6]); // mov esi, esp
    code.extend_from_slice(&[0x83, 0xF8, XSAVE_UNAVAILABLE as u8]); // cmp eax, 1
    code.extend_from_slice(&[0x0F, 0x84]); // je .plain
    let je_plain = emit_placeholder32(code);

    // The frame with an XSAVE area.
    code.extend_from_slice(&[0x29, 0xC4]); // sub esp, eax
    code.extend_from_slice(&[0x83, 0xE4, 0xC0]); // and esp, -64
    code.extend_from_slice(&[0x83, 0xEC, AREA]); // sub esp, 32
    code.extend_from_slice(&[0x89, 0x74, 0x24, HAS_AREA]); // mov [esp+16], esi
    code.extend_from_slice(&[0x8D, 0x8C, 0x24]); // lea ecx, [esp + AREA + header]
    code.extend_from_slice(&(u32::from(AREA) + XSAVE_HEADER_OFFSET).to_le_bytes());
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    code.extend_from_slice(&[0x89, 0x11]); // mov [ecx], edx
    for offset in (4..XSAVE_HEADER_SIZE as u8).step_by(4) {
        code.extend_from_slice(&[0x89, 0x51, offset]); // mov [ecx+offset], edx
    }
    code.push(0xB8); // mov eax, XSAVE_COMPONENTS (edx is zero)
    code.extend_from_slice(&XSAVE_COMPONENTS.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0xAE, 0x64, 0x24, AREA]); // xsave [esp+AREA]
    code.push(0xE9); // jmp .call
    let jmp_call = emit_placeholder32(code);

    // Off the usual path: the probe and the size cache, which 32-bit code addresses
    // absolutely.
    let probe = code.len();
    patch_rel32(code, call_probe, probe)?;
    emit_xsave_size_probe(code)?;
    let size = emit_xsave_size_cache(code, current_va);
    let size_va = va32(current_va + size as u64)?.to_le_bytes();
    code[load_size..load_size + 4].copy_from_slice(&size_va);
    code[store_size..store_size + 4].copy_from_slice(&size_va);

    // The plain frame.
    let plain = code.len();
    patch_rel32(code, je_plain, plain)?;
    code.extend_from_slice(&[0x83, 0xE4, 0xF0]); // and esp, -16
    code.extend_from_slice(&[0x83, 0xEC, AREA]); // sub esp, 32
    code.extend_from_slice(&[0x83, 0x64, 0x24, HAS_AREA, 0x00]); // and dword [esp+16], 0

    let call = code.len();
    patch_rel32(code, jmp_call, call)?;
    code.extend_from_slice(&[0x89, 0x74, 0x24, OLD_ESP]); // mov [esp+12], esi
    code.extend_from_slice(&[0x89, 0x34, 0x24]); // mov [esp], esi   (arg1)
    let mut fixups = Vec::with_capacity(extra_args.len());
    for (i, &arg) in extra_args.iter().enumerate() {
        // mov dword [esp + 4*(i+1)], imm32
        code.extend_from_slice(&[0xC7, 0x44, 0x24, 4 * (i as u8 + 1)]);
        fixups.push(code.len());
        code.extend_from_slice(&arg.to_le_bytes());
    }

    // Load handler address into eax.
    match source {
        HookSource::LibrarySymbol {
            data_slot_index, ..
        } => {
            // mov eax, [abs_addr] — load handler pointer from data slot (32-bit absolute)
            let slot_va = hook_data_va + (*data_slot_index as u64) * 4;
            code.push(0xA1); // mov eax, [moffs32]
            code.extend_from_slice(&(slot_va as u32).to_le_bytes());
        }
        HookSource::Shellcode(_) => {
            // mov eax, imm32 — shellcode address
            let sc_va = shellcode_va.expect("shellcode_va must be set for shellcode hooks");
            code.push(0xB8); // mov eax, imm32
            code.extend_from_slice(&(sc_va as u32).to_le_bytes());
        }
    }

    code.extend_from_slice(&[0xFF, 0xD0]); // call eax

    code.extend_from_slice(&[0x83, 0x7C, 0x24, HAS_AREA, 0x00]); // cmp dword [esp+16], 0
    let je_done = emit_jcc_rel8(code, 0x74); // je .done
    code.push(0xB8); // mov eax, XSAVE_COMPONENTS
    code.extend_from_slice(&XSAVE_COMPONENTS.to_le_bytes());
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    code.extend_from_slice(&[0x0F, 0xAE, 0x6C, 0x24, AREA]); // xrstor [esp+AREA]
    let done = code.len();
    patch_rel8(code, je_done, done)?;
    code.extend_from_slice(&[0x8B, 0x64, 0x24, OLD_ESP]); // mov esp, [esp+12]
    Ok(fixups)
}

/// Emit PE32 toggle check: load byte from absolute address, test, jz to skip.
///
/// Returns the byte offset of the jz rel32 displacement for fixup.
fn emit_toggle_check_pe32(code: &mut Vec<u8>, toggle_va: u64) -> usize {
    // mov al, [abs_addr]  ; A0 <addr32>  (5 bytes)
    code.push(0xA0);
    code.extend_from_slice(&(toggle_va as u32).to_le_bytes());

    // test al, al  ; 84 C0  (2 bytes)
    code.extend_from_slice(&[0x84, 0xC0]);

    // jz rel32  ; 0F 84 <disp32>  (6 bytes)
    code.extend_from_slice(&[0x0F, 0x84]);
    let fixup_pos = code.len();
    code.extend_from_slice(&0i32.to_le_bytes()); // placeholder
    fixup_pos
}

/// Emit PE32 condition check: load register from RegContext, compare, emit Jcc to skip.
///
/// Returns the byte offset for fixup.
fn emit_condition_check_pe32(code: &mut Vec<u8>, condition: &HookCondition) -> Result<usize> {
    let reg_offset = reg_context_offset_pe32(&condition.register)?;

    // mov eax, [esp + reg_offset]  — load from RegContext on stack
    if (-128..=127).contains(&reg_offset) {
        // mov eax, [esp + disp8]  ; 8B 44 24 <disp8>
        code.extend_from_slice(&[0x8B, 0x44, 0x24, reg_offset as u8]);
    } else {
        // mov eax, [esp + disp32]  ; 8B 84 24 <disp32>
        code.extend_from_slice(&[0x8B, 0x84, 0x24]);
        code.extend_from_slice(&reg_offset.to_le_bytes());
    }

    // A 32-bit register cannot be compared against a wider value; truncating it would
    // quietly change what the condition means.
    let value = u32::try_from(condition.value).map_err(|_| {
        anyhow::anyhow!(
            "condition value {:#x} does not fit the 32-bit register '{}'",
            condition.value,
            condition.register
        )
    })?;

    match condition.op {
        CondOp::BitSet => {
            // All mask bits set: (reg & mask) == mask.
            // and eax, imm32 ; 25 <imm32>
            code.push(0x25);
            code.extend_from_slice(&value.to_le_bytes());
            // cmp eax, imm32 ; 3D <imm32>
            code.push(0x3D);
            code.extend_from_slice(&value.to_le_bytes());
        }
        CondOp::BitClear => {
            // All mask bits clear: (reg & mask) == 0.
            // test eax, imm32  ; A9 <imm32>
            code.push(0xA9);
            code.extend_from_slice(&value.to_le_bytes());
        }
        _ => {
            // cmp eax, imm32  ; 3D <imm32>
            code.push(0x3D);
            code.extend_from_slice(&value.to_le_bytes());
        }
    }

    // Jcc rel32 — skip hook when condition is FALSE (inverse logic).
    code.extend_from_slice(&[0x0F, jcc_skip_opcode(condition.op)]);
    let fixup_pos = code.len();
    code.extend_from_slice(&0i32.to_le_bytes()); // placeholder
    Ok(fixup_pos)
}

/// PE32 hook trampoline dispatch.
fn generate_pe32_hook_trampoline(
    trampoline_va: u64,
    hook: &ResolvedHook,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    toggle_va: Option<u64>,
) -> Result<Trampoline> {
    match hook.mode {
        HookMode::Pre => generate_pe32_pre_hook_trampoline(
            trampoline_va,
            hook,
            hook_data_va,
            shellcode_va,
            toggle_va,
        ),
        HookMode::Post => generate_pe32_post_hook_trampoline(
            trampoline_va,
            hook,
            hook_data_va,
            shellcode_va,
            toggle_va,
        ),
        // Through this dispatch the replaced function is taken to be cdecl. The PE patcher
        // calls the generator itself, with what the function really removes.
        HookMode::Replace => generate_pe32_replace_hook_trampoline(
            trampoline_va,
            hook,
            hook_data_va,
            shellcode_va,
            toggle_va,
            0,
        ),
        HookMode::Return => anyhow::bail!(
            "Return mode hooks must use generate_return_hook_trampolines() (hook at 0x{:x})",
            hook.target_va,
        ),
    }
}

/// Generate a PE32 pre-hook trampoline.
///
/// Sequence:
/// 1. pushfd + push eip_field + pushad (40 bytes = RegContext)
/// 2. [toggle check]
/// 3. [condition check]
/// 4. push esp (arg1=&RegContext), load handler, call, cleanup
/// 5. popad + skip eip + popfd
/// 6. Relocated displaced instructions
/// 7. JMP return_va
fn generate_pe32_pre_hook_trampoline(
    trampoline_va: u64,
    hook: &ResolvedHook,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    toggle_va: Option<u64>,
) -> Result<Trampoline> {
    let return_va = hook.target_va + hook.displaced_len as u64;
    let mut code = Vec::with_capacity(256);

    // 1. Save registers
    emit_save_regs_pe32(&mut code, hook.target_va);

    // 2. Toggle check
    let toggle_fixup = toggle_va.map(|tva| emit_toggle_check_pe32(&mut code, tva));

    // 3. Condition check
    let cond_fixup = if let Some(ref cond) = hook.condition {
        Some(emit_condition_check_pe32(&mut code, cond)?)
    } else {
        None
    };

    // 4. Call handler
    emit_hook_call_pe32(
        &mut code,
        trampoline_va,
        &hook.source,
        hook_data_va,
        shellcode_va,
        &[],
    )?;

    // 5. Fixup skips
    if let Some(fixup_pos) = cond_fixup {
        let target = code.len();
        fixup_condition_skip(&mut code, fixup_pos, target);
    }
    if let Some(fixup_pos) = toggle_fixup {
        let target = code.len();
        fixup_toggle_skip(&mut code, fixup_pos, target);
    }

    // 6. Restore registers
    emit_restore_regs_pe32(&mut code);

    // 7. Displaced instructions
    let displaced_va = trampoline_va + code.len() as u64;
    let relocated = relocate_instructions_pe32(&hook.displaced_bytes, hook.target_va, displaced_va)
        .with_context(|| {
            format!(
                "failed to relocate 32-bit displaced instructions for hook at 0x{:x}",
                hook.target_va,
            )
        })?;
    code.extend_from_slice(&relocated);

    // 8. JMP return_va
    let jmp_ip = trampoline_va + code.len() as u64 + 5;
    let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
    code.push(0xE9);
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    Ok(Trampoline {
        va: trampoline_va,
        code,
    })
}

/// Generate a PE32 post-hook trampoline.
///
/// Same as pre-hook but displaced instructions execute BEFORE the hook call.
fn generate_pe32_post_hook_trampoline(
    trampoline_va: u64,
    hook: &ResolvedHook,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    toggle_va: Option<u64>,
) -> Result<Trampoline> {
    let return_va = hook.target_va + hook.displaced_len as u64;
    let mut code = Vec::with_capacity(256);

    // 1. Displaced instructions first
    let displaced_va = trampoline_va + code.len() as u64;
    let relocated = relocate_instructions_pe32_then_continue(
        &hook.displaced_bytes,
        hook.target_va,
        displaced_va,
    )
    .with_context(|| {
        format!(
            "failed to relocate 32-bit displaced instructions for post-hook at 0x{:x}",
            hook.target_va,
        )
    })?;
    code.extend_from_slice(&relocated);

    // 2. Save registers
    emit_save_regs_pe32(&mut code, hook.target_va);

    // 3. Toggle check
    let toggle_fixup = toggle_va.map(|tva| emit_toggle_check_pe32(&mut code, tva));

    // 4. Condition check
    let cond_fixup = if let Some(ref cond) = hook.condition {
        Some(emit_condition_check_pe32(&mut code, cond)?)
    } else {
        None
    };

    // 5. Call handler
    emit_hook_call_pe32(
        &mut code,
        trampoline_va,
        &hook.source,
        hook_data_va,
        shellcode_va,
        &[],
    )?;

    // 6. Fixup skips
    if let Some(fixup_pos) = cond_fixup {
        let target = code.len();
        fixup_condition_skip(&mut code, fixup_pos, target);
    }
    if let Some(fixup_pos) = toggle_fixup {
        let target = code.len();
        fixup_toggle_skip(&mut code, fixup_pos, target);
    }

    // 7. Restore registers
    emit_restore_regs_pe32(&mut code);

    // 8. JMP return_va
    let jmp_ip = trampoline_va + code.len() as u64 + 5;
    let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
    code.push(0xE9);
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    Ok(Trampoline {
        va: trampoline_va,
        code,
    })
}

/// Generate a PE32 replace-hook trampoline.
///
/// The handler receives (RegContext*, original_func_ptr) via cdecl.
/// After the handler returns, we restore registers and return to the caller.
/// An original-function stub is appended for the handler to call.
///
/// The trampoline returns in the place of the replaced function, so it has to leave the
/// stack as that function would have. `callee_pop` is the number of bytes of arguments
/// the function removes when it returns: 0 for a cdecl function (`ret`), the operand of
/// its `ret N` for a stdcall or fastcall one. With a plain `ret` in place of a `ret 12`
/// every call left 12 bytes on the caller's stack. The PE patcher reads the number from
/// the function (`crate::pe_disasm::callee_pop_bytes`); [`generate_hook_trampoline`] has
/// no image to read and passes 0.
pub fn generate_pe32_replace_hook_trampoline(
    trampoline_va: u64,
    hook: &ResolvedHook,
    hook_data_va: u64,
    shellcode_va: Option<u64>,
    toggle_va: Option<u64>,
    callee_pop: u16,
) -> Result<Trampoline> {
    let return_va = hook.target_va + hook.displaced_len as u64;
    let mut code = Vec::with_capacity(256);

    // 1. Save registers
    emit_save_regs_pe32(&mut code, hook.target_va);

    // 2. Toggle check
    let toggle_fixup = toggle_va.map(|tva| emit_toggle_check_pe32(&mut code, tva));

    // 3. Condition check
    let cond_fixup = if let Some(ref cond) = hook.condition {
        Some(emit_condition_check_pe32(&mut code, cond)?)
    } else {
        None
    };

    // 4. Call the handler with (RegContext*, stub_va). The stub address is not known
    // yet: emit a placeholder for arg2 and fix it up once the stub is placed.
    let stub_fixup_pos = emit_hook_call_pe32(
        &mut code,
        trampoline_va,
        &hook.source,
        hook_data_va,
        shellcode_va,
        &[0],
    )?[0];

    // 5. Restore registers
    emit_restore_regs_pe32(&mut code);

    // 6. Return to the caller the way the replaced function does.
    if callee_pop == 0 {
        code.push(0xC3); // ret
    } else {
        code.push(0xC2); // ret imm16
        code.extend_from_slice(&callee_pop.to_le_bytes());
    }

    // === Fallback path (toggle/condition was false) ===
    let has_fallback = toggle_fixup.is_some() || cond_fixup.is_some();
    if has_fallback {
        let fallback_target = code.len();
        if let Some(fixup_pos) = toggle_fixup {
            fixup_toggle_skip(&mut code, fixup_pos, fallback_target);
        }
        if let Some(fixup_pos) = cond_fixup {
            fixup_condition_skip(&mut code, fixup_pos, fallback_target);
        }

        // Restore registers
        emit_restore_regs_pe32(&mut code);

        // Displaced instructions
        let displaced_va = trampoline_va + code.len() as u64;
        let relocated = relocate_instructions_pe32(
            &hook.displaced_bytes, hook.target_va, displaced_va,
        ).with_context(|| format!(
            "failed to relocate 32-bit displaced instructions for conditional replace hook at 0x{:x}",
            hook.target_va,
        ))?;
        code.extend_from_slice(&relocated);

        // JMP to continue original function
        let jmp_ip = trampoline_va + code.len() as u64 + 5;
        let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
        code.push(0xE9);
        code.extend_from_slice(&jmp_rel.to_le_bytes());
    }

    // === Original function stub ===
    let stub_va = trampoline_va + code.len() as u64;

    // Fix up the stub_va placeholder.
    code[stub_fixup_pos..stub_fixup_pos + 4].copy_from_slice(&(stub_va as u32).to_le_bytes());

    // Relocated displaced instructions
    let displaced_va = trampoline_va + code.len() as u64;
    let relocated = relocate_instructions_pe32(&hook.displaced_bytes, hook.target_va, displaced_va)
        .with_context(|| {
            format!(
                "failed to relocate 32-bit displaced instructions for replace hook stub at 0x{:x}",
                hook.target_va,
            )
        })?;
    code.extend_from_slice(&relocated);

    // JMP to continue original function
    let jmp_ip = trampoline_va + code.len() as u64 + 5;
    let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
    code.push(0xE9);
    code.extend_from_slice(&jmp_rel.to_le_bytes());

    Ok(Trampoline {
        va: trampoline_va,
        code,
    })
}

/// PE32 chained hook trampoline: multiple hooks on the same VA (same mode).
fn generate_pe32_chained_hook_trampoline(
    trampoline_va: u64,
    hooks: &[&ResolvedHook],
    mode: HookMode,
    hook_data_va: u64,
    shellcode_vas: &[Option<u64>],
    toggle_vas: &[Option<u64>],
) -> Result<Trampoline> {
    let hook0 = hooks[0];
    let return_va = hook0.target_va + hook0.displaced_len as u64;
    let mut code = Vec::with_capacity(512);

    // For post mode, displaced instructions come first.
    if mode == HookMode::Post {
        let displaced_va = trampoline_va + code.len() as u64;
        let relocated = relocate_instructions_pe32_then_continue(
            &hook0.displaced_bytes,
            hook0.target_va,
            displaced_va,
        )
        .context("failed to relocate 32-bit displaced instructions for chained hook")?;
        code.extend_from_slice(&relocated);
    }

    // Save registers
    emit_save_regs_pe32(&mut code, hook0.target_va);

    // Call each hook handler
    for (i, hook) in hooks.iter().enumerate() {
        let toggle_fixup = toggle_vas[i].map(|tva| emit_toggle_check_pe32(&mut code, tva));

        let cond_fixup = if let Some(ref cond) = hook.condition {
            Some(emit_condition_check_pe32(&mut code, cond)?)
        } else {
            None
        };

        emit_hook_call_pe32(
            &mut code,
            trampoline_va,
            &hook.source,
            hook_data_va,
            shellcode_vas[i],
            &[],
        )?;

        if let Some(fixup_pos) = cond_fixup {
            let target = code.len();
            fixup_condition_skip(&mut code, fixup_pos, target);
        }
        if let Some(fixup_pos) = toggle_fixup {
            let target = code.len();
            fixup_toggle_skip(&mut code, fixup_pos, target);
        }
    }

    // Restore registers
    emit_restore_regs_pe32(&mut code);

    match mode {
        HookMode::Pre => {
            let displaced_va = trampoline_va + code.len() as u64;
            let relocated = relocate_instructions_pe32(
                &hook0.displaced_bytes,
                hook0.target_va,
                displaced_va,
            )
            .context("failed to relocate 32-bit displaced instructions for chained pre-hook")?;
            code.extend_from_slice(&relocated);

            let jmp_ip = trampoline_va + code.len() as u64 + 5;
            let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
            code.push(0xE9);
            code.extend_from_slice(&jmp_rel.to_le_bytes());
        }
        HookMode::Post => {
            let jmp_ip = trampoline_va + code.len() as u64 + 5;
            let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
            code.push(0xE9);
            code.extend_from_slice(&jmp_rel.to_le_bytes());
        }
        HookMode::Replace => {
            code.push(0xC3); // RET

            // Original function stub
            let displaced_va = trampoline_va + code.len() as u64;
            let relocated =
                relocate_instructions_pe32(&hook0.displaced_bytes, hook0.target_va, displaced_va)
                    .context(
                    "failed to relocate 32-bit displaced instructions for chained replace hook",
                )?;
            code.extend_from_slice(&relocated);

            let jmp_ip = trampoline_va + code.len() as u64 + 5;
            let jmp_rel = (return_va as i64 - jmp_ip as i64) as i32;
            code.push(0xE9);
            code.extend_from_slice(&jmp_rel.to_le_bytes());
        }
        _ => unreachable!(),
    }

    Ok(Trampoline {
        va: trampoline_va,
        code,
    })
}

/// A virtual address as the 32-bit operand of a PE32 instruction.
fn va32(va: u64) -> Result<u32> {
    u32::try_from(va)
        .map_err(|_| anyhow::anyhow!("address 0x{va:x} does not fit a 32-bit PE image"))
}

/// The PE32 counterpart of [`emit_entry_condition_check_x86_64`]: the subject goes into
/// edx, the mask or constant through eax. The entry trampoline has pushed `eax`, `ecx` and
/// `edx` (in that order, so `[esp]` is edx) after `eflags`, with the return address above.
fn emit_entry_condition_check_pe32(
    code: &mut Vec<u8>,
    condition: &HookCondition,
    target_va: u64,
    return_address_offset: u8,
) -> Result<usize> {
    match condition.register.as_str() {
        // mov edx, [esp + saved offset]
        "eax" => code.extend_from_slice(&[0x8B, 0x54, 0x24, 8]),
        "ecx" => code.extend_from_slice(&[0x8B, 0x54, 0x24, 4]),
        "edx" => code.extend_from_slice(&[0x8B, 0x14, 0x24]),
        "eflags" => code.extend_from_slice(&[0x8B, 0x54, 0x24, 12]),
        // esp at the hook site is the address of the return address.
        // lea edx, [esp + return_address_offset]
        "esp" => code.extend_from_slice(&[0x8D, 0x54, 0x24, return_address_offset]),
        "eip" => {
            code.push(0xBA); // mov edx, imm32
            code.extend_from_slice(&va32(target_va)?.to_le_bytes());
        }
        // mov edx, reg
        "ebx" => code.extend_from_slice(&[0x89, 0xDA]),
        "ebp" => code.extend_from_slice(&[0x89, 0xEA]),
        "esi" => code.extend_from_slice(&[0x89, 0xF2]),
        "edi" => code.extend_from_slice(&[0x89, 0xFA]),
        other => anyhow::bail!("unknown x86 (PE32) register '{}' — use eax-edi", other),
    }

    // A 32-bit register cannot be compared against a wider value.
    let value = u32::try_from(condition.value).map_err(|_| {
        anyhow::anyhow!(
            "condition value {:#x} does not fit the 32-bit register '{}'",
            condition.value,
            condition.register
        )
    })?;
    match condition.op {
        CondOp::BitSet => {
            code.push(0xB8); // mov eax, imm32
            code.extend_from_slice(&value.to_le_bytes());
            code.extend_from_slice(&[0x21, 0xC2]); // and edx, eax
            code.extend_from_slice(&[0x39, 0xC2]); // cmp edx, eax
        }
        CondOp::BitClear => {
            code.extend_from_slice(&[0xF7, 0xC2]); // test edx, imm32
            code.extend_from_slice(&value.to_le_bytes());
        }
        _ => {
            code.extend_from_slice(&[0x81, 0xFA]); // cmp edx, imm32
            code.extend_from_slice(&value.to_le_bytes());
        }
    }

    code.extend_from_slice(&[0x0F, jcc_skip_opcode(condition.op)]);
    let fixup_pos = code.len();
    code.extend_from_slice(&0i32.to_le_bytes()); // placeholder displacement
    Ok(fixup_pos)
}

/// Build the entry trampoline of a PE32 return hook: the 32-bit counterpart of
/// [`build_return_entry_x86_64`], with absolute addresses and an 8-byte slot stride
/// (the same as the stubs', so a slot maps to its stub by a constant offset).
///
/// ```text
///   pushfd; push eax; push ecx; push edx
///   [toggle off -> .skip] [condition is false -> .skip]
///   mov  edx, [esp+16]                               ; the real return address
///   mov  ecx, pool
/// .try:
///   cmp  dword [ecx], 0 ; jne .next
///   xor  eax, eax ; lock cmpxchg [ecx], edx ; je .claimed
/// .next:
///   add  ecx, 8 ; cmp ecx, pool_end ; jne .try
///   jmp  .skip
/// .claimed:
///   lea  eax, [ecx + (stubs - pool)] ; mov [esp+16], eax
/// .skip:
///   pop edx; pop ecx; pop eax; popfd
///   <displaced instructions>
///   jmp  function body
/// ```
fn build_return_entry_pe32(
    rctx: &ReturnHookContext,
    hook: &ResolvedHook,
    pool_va: u64,
    stubs_va: u64,
) -> Result<Vec<u8>> {
    // After the four pushes: [esp] edx, [esp+4] ecx, [esp+8] eax, [esp+12] eflags,
    // [esp+16] the return address.
    const RETURN_ADDRESS: u8 = 16;
    let entry_va = rctx.entry_va;
    let return_va = hook.target_va + hook.displaced_len as u64;
    let pool_end = va32(pool_va + RETURN_POOL_BYTES as u64)?;
    let mut code = Vec::with_capacity(160);

    code.push(0x9C); // pushfd
    code.push(0x50); // push eax
    code.push(0x51); // push ecx
    code.push(0x52); // push edx

    let mut skips = Vec::new();
    if let Some(toggle_va) = rctx.toggle_va {
        skips.push(emit_toggle_check_pe32(&mut code, toggle_va));
    }
    if let Some(ref condition) = hook.condition {
        skips.push(emit_entry_condition_check_pe32(
            &mut code,
            condition,
            hook.target_va,
            RETURN_ADDRESS,
        )?);
    }

    code.extend_from_slice(&[0x8B, 0x54, 0x24, RETURN_ADDRESS]); // mov edx, [esp+16]
    code.push(0xB9); // mov ecx, pool
    code.extend_from_slice(&va32(pool_va)?.to_le_bytes());

    let try_slot = code.len();
    code.extend_from_slice(&[0x83, 0x39, 0x00]); // cmp dword [ecx], 0
    let jne_next = emit_jcc_rel8(&mut code, 0x75); // jne .next: do not lock a taken slot
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x11]); // lock cmpxchg [ecx], edx
    let je_claimed = emit_jcc_rel8(&mut code, 0x74); // je .claimed
    let next_slot = code.len(); // .next:
    patch_rel8(&mut code, jne_next, next_slot)?;
    code.extend_from_slice(&[0x83, 0xC1, RETURN_SLOT_SIZE as u8]); // add ecx, 8
    code.extend_from_slice(&[0x81, 0xF9]); // cmp ecx, pool_end
    code.extend_from_slice(&pool_end.to_le_bytes());
    let jne_try = emit_jcc_rel8(&mut code, 0x75); // jne .try
    patch_rel8(&mut code, jne_try, try_slot)?;
    code.push(0xE9); // jmp .skip: every slot is taken
    skips.push(code.len());
    code.extend_from_slice(&0i32.to_le_bytes());
    let claimed = code.len(); // .claimed:
    patch_rel8(&mut code, je_claimed, claimed)?;

    // lea eax, [ecx + (stubs - pool)]
    code.extend_from_slice(&[0x8D, 0x81]);
    code.extend_from_slice(&crate::addr::rel32(pool_va, stubs_va)?.to_le_bytes());
    code.extend_from_slice(&[0x89, 0x44, 0x24, RETURN_ADDRESS]); // mov [esp+16], eax

    // .skip:
    let skip_target = code.len();
    for fixup in skips {
        fixup_condition_skip(&mut code, fixup, skip_target);
    }
    code.push(0x5A); // pop edx
    code.push(0x59); // pop ecx
    code.push(0x58); // pop eax
    code.push(0x9D); // popfd

    let displaced_va = entry_va + code.len() as u64;
    let relocated = relocate_instructions_pe32(&hook.displaced_bytes, hook.target_va, displaced_va)
        .with_context(|| {
            format!(
                "failed to relocate 32-bit displaced instructions for return hook entry at 0x{:x}",
                hook.target_va,
            )
        })?;
    code.extend_from_slice(&relocated);
    code.push(0xE9); // jmp return_va
    let next_ip = entry_va + code.len() as u64 + 4;
    code.extend_from_slice(&crate::addr::rel32(next_ip, return_va)?.to_le_bytes());
    Ok(code)
}

/// Build the common return code of a PE32 return hook, entered with the stub's slot number
/// on top of the stack: slot address, register save, [toggle], handler call, restore, then
/// `push ecx; mov ecx, [esp+4]; push dword [ecx]; pop dword [esp+4]; mov dword [ecx], 0;
/// pop ecx; ret`: the real return address takes the place of the slot address, the slot is
/// freed, and no register is changed (see [`build_return_common_x86_64`] for why ecx is
/// not free to use although a call may change it by every i386 calling convention).
/// `common_va` is where the code will be placed (the handler call addresses its size
/// cache absolutely).
fn build_return_common_pe32(
    common_va: u64,
    pool_va: u64,
    hook: &ResolvedHook,
    rctx: &ReturnHookContext,
) -> Result<Vec<u8>> {
    let mut code = Vec::with_capacity(160);

    // [esp] = the slot number pushed by the stub. Replace it with the slot's address.
    code.push(0x51); // push ecx
    code.extend_from_slice(&[0x8B, 0x4C, 0x24, 0x04]); // mov ecx, [esp+4]
    code.extend_from_slice(&[0x8D, 0x0C, 0xCD]); // lea ecx, [ecx*8 + pool]
    code.extend_from_slice(&va32(pool_va)?.to_le_bytes());
    code.extend_from_slice(&[0x89, 0x4C, 0x24, 0x04]); // mov [esp+4], ecx
    code.push(0x59); // pop ecx

    // The slot address on the stack is 4 bytes the hooked code did not have there.
    emit_save_regs_pe32_biased(&mut code, hook.target_va, 4);

    // The hook may have been switched off since the function was entered.
    let toggle_fixup = rctx
        .toggle_va
        .map(|toggle_va| emit_toggle_check_pe32(&mut code, toggle_va));

    emit_hook_call_pe32(
        &mut code,
        common_va,
        &hook.source,
        rctx.hook_data_va,
        rctx.shellcode_va,
        &[],
    )?;

    if let Some(fixup_pos) = toggle_fixup {
        let target = code.len();
        fixup_toggle_skip(&mut code, fixup_pos, target);
    }

    emit_restore_regs_pe32(&mut code);

    code.push(0x51); // push ecx
    code.extend_from_slice(&[0x8B, 0x4C, 0x24, 0x04]); // mov ecx, [esp+4]
    code.extend_from_slice(&[0xFF, 0x31]); // push dword [ecx]
    // pop dword [esp+4]: the address is taken with the esp that the pop leaves
    code.extend_from_slice(&[0x8F, 0x44, 0x24, 0x04]);
    code.extend_from_slice(&[0xC7, 0x01, 0x00, 0x00, 0x00, 0x00]); // mov dword [ecx], 0
    code.push(0x59); // pop ecx
    code.push(0xC3); // ret
    Ok(code)
}

/// Generate PE32 return hook trampolines (entry + return blob): the 32-bit counterpart of
/// [`generate_return_hook_trampolines_x86_64`], see the comment above the return hook
/// helpers for the design.
fn generate_return_hook_trampolines_pe32(
    rctx: &ReturnHookContext,
    hook: &ResolvedHook,
) -> Result<(Trampoline, Trampoline)> {
    let stubs_va = rctx.ret_tramp_va;
    anyhow::ensure!(
        stubs_va.is_multiple_of(RETURN_SLOT_SIZE),
        "return hook at 0x{:x}: the return trampoline address 0x{stubs_va:x} is not 8-byte aligned",
        hook.target_va,
    );
    let common_va = stubs_va + RETURN_STUB_TABLE;

    let probe = build_return_common_pe32(common_va, common_va, hook, rctx)?;
    let pool_va = return_pool_va(common_va, probe.len());
    let common = build_return_common_pe32(common_va, pool_va, hook, rctx)?;
    anyhow::ensure!(
        common.len() == probe.len(),
        "return hook at 0x{:x}: the length of the return code depends on the pool address",
        hook.target_va,
    );

    let entry = build_return_entry_pe32(rctx, hook, pool_va, stubs_va)?;
    check_return_entry_size(&entry, rctx.entry_va, stubs_va, hook.target_va)?;

    let blob = assemble_return_blob(stubs_va, common_va, &common, pool_va)?;
    Ok((
        Trampoline {
            va: rctx.entry_va,
            code: entry,
        },
        Trampoline {
            va: stubs_va,
            code: blob,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::{HookMode, HookSource, ResolvedHook};

    fn make_test_hook(mode: HookMode) -> ResolvedHook {
        ResolvedHook {
            target_va: 0x401000,
            file_offset: 0x1000,
            // NOP; NOP; NOP; NOP; NOP — 5 bytes of NOPs
            displaced_bytes: vec![0x90, 0x90, 0x90, 0x90, 0x90],
            displaced_len: 5,
            mode,
            source: HookSource::Shellcode(vec![0xC3]), // ret
            condition: None,
            toggle_index: 0,
            initial_enabled: true,
            return_slot_index: if mode == HookMode::Return {
                Some(0)
            } else {
                None
            },
        }
    }

    #[test]
    fn test_pre_hook_trampoline_generates() {
        let hook = make_test_hook(HookMode::Pre);
        let shellcode_va = 0x500000u64;
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(shellcode_va),
            TargetAbi::SysV64,
            None,
        );
        assert!(result.is_ok());
        let tramp = result.expect("pre-hook trampoline generation should succeed");
        assert_eq!(tramp.va, 0x600000);
        // Should contain the red zone skip pattern
        assert!(tramp.code.windows(4).any(|w| w == [0x80, 0xFF, 0xFF, 0xFF]));
        // Should end with JMP rel32 (E9)
        assert_eq!(tramp.code[tramp.code.len() - 5], 0xE9);
    }

    #[test]
    fn test_post_hook_trampoline_generates() {
        let hook = make_test_hook(HookMode::Post);
        let shellcode_va = 0x500000u64;
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(shellcode_va),
            TargetAbi::SysV64,
            None,
        );
        assert!(result.is_ok());
        let tramp = result.expect("post-hook trampoline generation should succeed");
        // Post-hook: displaced instructions come first (NOPs), then red zone skip
        // First bytes should be the relocated NOPs
        assert_eq!(&tramp.code[0..5], &[0x90, 0x90, 0x90, 0x90, 0x90]);
    }

    #[test]
    fn test_replace_hook_trampoline_generates() {
        let hook = make_test_hook(HookMode::Replace);
        let shellcode_va = 0x500000u64;
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(shellcode_va),
            TargetAbi::SysV64,
            None,
        );
        assert!(result.is_ok());
        let tramp = result.expect("replace-hook trampoline generation should succeed");
        // Replace trampoline should be larger (has original function stub appended)
        assert!(tramp.code.len() > 100);
        // Main flow ends with RET (0xC3), stub ends with JMP rel32 (0xE9).
        let jmp_count = tramp
            .code
            .windows(1)
            .enumerate()
            .filter(|(i, w)| w[0] == 0xE9 && *i + 5 <= tramp.code.len())
            .count();
        assert!(
            jmp_count >= 1,
            "expected at least 1 JMP rel32 (stub), got {}",
            jmp_count
        );
        // Should contain a RET in the main flow (before the stub).
        assert!(
            tramp.code.contains(&0xC3),
            "expected RET in replace trampoline"
        );
    }

    #[test]
    fn test_library_symbol_hook() {
        let hook = ResolvedHook {
            target_va: 0x401000,
            file_offset: 0x1000,
            displaced_bytes: vec![0x90, 0x90, 0x90, 0x90, 0x90],
            displaced_len: 5,
            mode: HookMode::Pre,
            source: HookSource::LibrarySymbol {
                name: "my_hook".to_string(),
                data_slot_index: 0,
            },
            condition: None,
            toggle_index: 0,
            initial_enabled: true,
            return_slot_index: None,
        };
        let result =
            generate_hook_trampoline(0x600000, &hook, 0x500000, None, TargetAbi::SysV64, None);
        assert!(result.is_ok());
        let tramp = result.expect("library symbol hook generation should succeed");
        // Should contain mov rax, [rip+disp] (48 8B 05) for indirect call
        assert!(tramp.code.windows(3).any(|w| w == [0x48, 0x8B, 0x05]));
    }

    /// Every `call` into a handler must sit between `and rsp, -16` and `pop rsp`, in every
    /// kind of x86-64 trampoline, and no fixed `sub rsp, 8` alignment may remain.
    #[test]
    fn test_x86_64_handler_calls_align_the_stack_dynamically() {
        use iced_x86::{Code, Decoder, DecoderOptions, Register};

        fn check(name: &str, code: &[u8], va: u64) {
            let mut decoder = Decoder::with_ip(64, code, va, DecoderOptions::NONE);
            let mut aligned = false;
            let mut calls = 0;
            while decoder.can_decode() {
                let insn = decoder.decode();
                if insn.is_invalid() {
                    break; // data after the code (none expected), or the shellcode stub
                }
                match insn.code() {
                    Code::And_rm64_imm8
                        if insn.op0_register() == Register::RSP && insn.immediate8to64() == -16 =>
                    {
                        aligned = true;
                    }
                    Code::Sub_rm64_imm8
                        if insn.op0_register() == Register::RSP && insn.immediate8() == 8 =>
                    {
                        panic!("{name}: fixed `sub rsp, 8` alignment at {:#x}", insn.ip());
                    }
                    Code::Call_rm64 => {
                        assert!(aligned, "{name}: call at {:#x} before aligning", insn.ip());
                        calls += 1;
                        aligned = false;
                    }
                    _ => {}
                }
            }
            assert!(calls > 0, "{name}: no handler call found");
        }

        for windows_abi in [false, true] {
            let abi = if windows_abi {
                TargetAbi::Win64
            } else {
                TargetAbi::SysV64
            };
            for mode in [HookMode::Pre, HookMode::Post, HookMode::Replace] {
                let hook = make_test_hook(mode);
                let tramp =
                    generate_hook_trampoline(0x600000, &hook, 0x500000, Some(0x500000), abi, None)
                        .expect("trampoline");
                check(
                    &format!("{mode:?}/win={windows_abi}"),
                    &tramp.code,
                    tramp.va,
                );
            }
            let (pre, post) = (
                make_test_hook(HookMode::Pre),
                make_test_hook(HookMode::Post),
            );
            for (name, hooks) in [
                ("chain", vec![&pre, &pre]),
                ("mixed chain", vec![&pre, &post]),
            ] {
                let n = hooks.len();
                let tramp = generate_chained_hook_trampoline(
                    0x600000,
                    &hooks,
                    0x500000,
                    &vec![Some(0x500000); n],
                    abi,
                    &vec![None; n],
                )
                .expect("chain");
                check(&format!("{name}/win={windows_abi}"), &tramp.code, tramp.va);
            }
            let ret = make_test_hook(HookMode::Return);
            let (_, ret_tramp) = generate_return_hook_trampolines(
                &ReturnHookContext {
                    entry_va: 0x600000,
                    ret_tramp_va: 0x600100,
                    hook_data_va: 0x500000,
                    shellcode_va: Some(0x500000),
                    toggle_va: None,
                    return_slot_va: 0x580000,
                },
                &ret,
                abi,
            )
            .expect("return hook");
            check(
                &format!("return/win={windows_abi}"),
                common_code(&ret_tramp),
                ret_tramp.va + RETURN_STUB_TABLE,
            );
        }
    }

    /// PE32: the handler's argument frame is built on an `esp` that was aligned to 16, with
    /// or without an XSAVE area above it.
    #[test]
    fn test_pe32_handler_calls_align_the_stack_dynamically() {
        // sub esp, eax; and esp, -64; sub esp, 32
        let frame_with_area = [0x29, 0xC4, 0x83, 0xE4, 0xC0, 0x83, 0xEC, 0x20];
        // and esp, -16; sub esp, 32
        let plain_frame = [0x83, 0xE4, 0xF0, 0x83, 0xEC, 0x20];
        // mov esp, [esp+12]
        let restore_esp = [0x8B, 0x64, 0x24, 0x0C];
        let check = |name: &str, code: &[u8]| {
            assert!(
                code.windows(8).any(|w| w == frame_with_area),
                "PE32 {name} hook must align esp before the call (XSAVE frame)"
            );
            assert!(
                code.windows(6).any(|w| w == plain_frame),
                "PE32 {name} hook must align esp before the call (plain frame)"
            );
            assert!(
                code.windows(4).any(|w| w == restore_esp),
                "PE32 {name} hook must restore esp after the call"
            );
        };
        for mode in [HookMode::Pre, HookMode::Post, HookMode::Replace] {
            let hook = make_test_hook_pe32(mode);
            let tramp = generate_hook_trampoline(
                0x600000,
                &hook,
                0x500000,
                Some(0x500000),
                TargetAbi::Win32,
                None,
            )
            .expect("PE32 trampoline");
            check(&format!("{mode:?}"), &tramp.code);
        }
        // The return hook's common code builds the same frame.
        let hook = make_test_hook_pe32(HookMode::Return);
        let (_, blob) =
            generate_return_hook_trampolines(&return_ctx(None), &hook, TargetAbi::Win32)
                .expect("PE32 return hook");
        check("return", &blob.code);
    }

    // -----------------------------------------------------------------------
    // Vector state around handler calls (B5)
    // -----------------------------------------------------------------------

    /// Names for addresses inside a handler call block.
    struct Labels(std::collections::BTreeMap<u64, &'static str>);

    impl iced_x86::SymbolResolver for Labels {
        fn symbol(
            &mut self,
            _instruction: &iced_x86::Instruction,
            _operand: u32,
            _instruction_operand: Option<u32>,
            address: u64,
            _address_size: u32,
        ) -> Option<iced_x86::SymbolResult<'_>> {
            self.0
                .get(&address)
                .map(|name| iced_x86::SymbolResult::with_str(address, name))
        }
    }

    /// The labels of a handler call block, in the order in which its branches refer to
    /// them: the head, the probe ([`emit_xsave_size_probe`]) and the tail.
    const HOOK_CALL_BRANCHES: [&str; 10] = [
        ".sized", ".probe", ".plain", ".call", ".none", ".none", ".skip", ".skip", ".next", ".done",
    ];

    /// Disassemble a handler call block (`code`, generated for the address `va`) the way
    /// its documentation shows it: with its labels by name and the size cache as one line.
    /// `handler_va` is what the block calls.
    fn list_hook_call(bits: u32, code: &[u8], va: u64, handler_va: u64) -> Vec<String> {
        use iced_x86::{FlowControl, Formatter, IntelFormatter, Mnemonic};
        let insns = decode(bits, code, va);

        // The size cache: the dword that the first load reads, inside the seven bytes
        // that follow the second `ret` of the probe.
        let load = insns
            .iter()
            .find(|i| i.mnemonic() == Mnemonic::Mov && i.op0_register() == iced_x86::Register::EAX)
            .expect("the block starts by loading the cached size");
        let size_va = if bits == 64 {
            load.ip_rel_memory_address()
        } else {
            load.memory_displacement64()
        };
        let probe_va = insns
            .iter()
            .find(|i| i.mnemonic() == Mnemonic::Call && i.flow_control() == FlowControl::Call)
            .expect("the block calls the probe")
            .near_branch_target();
        let window_va = insns
            .iter()
            .filter(|i| i.ip() >= probe_va && i.mnemonic() == Mnemonic::Ret)
            .nth(1)
            .expect("the probe has two exits")
            .next_ip();
        let window_end = window_va + XSAVE_SIZE_CACHE_WINDOW as u64;
        assert!(
            window_va <= size_va && size_va + 4 <= window_end,
            "the size cache {size_va:#x} is not in its window at {window_va:#x}"
        );
        assert_eq!(size_va % 4, 0, "the size cache must be aligned");
        let window = &code[(window_va - va) as usize..(window_end - va) as usize];
        for (i, &byte) in window.iter().enumerate() {
            let in_dword = (size_va..size_va + 4).contains(&(window_va + i as u64));
            assert_eq!(
                byte,
                if in_dword { 0x00 } else { 0xCC },
                "window {window:02x?}"
            );
        }

        let mut labels = std::collections::BTreeMap::new();
        labels.insert(size_va, "size");
        labels.insert(handler_va, "handler");
        let branches = insns
            .iter()
            .filter(|i| !(window_va..window_end).contains(&i.ip()))
            .filter(|i| i.near_branch_target() != 0);
        for (branch, name) in branches.zip(HOOK_CALL_BRANCHES) {
            let previous = labels.insert(branch.near_branch_target(), name);
            assert!(
                previous.is_none() || previous == Some(name),
                "{name} and {previous:?} are the same address"
            );
        }
        assert_eq!(
            labels.len(),
            8 + 2,
            "eight code labels, the size cache and the handler: {labels:x?}"
        );
        assert_eq!(
            labels.get(&window_end),
            Some(&".plain"),
            "the plain frame follows the size cache"
        );

        let mut formatter =
            IntelFormatter::with_options(Some(Box::new(Labels(labels.clone()))), None);
        formatter.options_mut().set_hex_prefix("0x");
        formatter.options_mut().set_hex_suffix("");
        formatter.options_mut().set_uppercase_hex(false);
        formatter
            .options_mut()
            .set_space_after_operand_separator(false);
        formatter.options_mut().set_show_branch_size(false);
        formatter.options_mut().set_rip_relative_addresses(false);
        let mut lines = Vec::new();
        for insn in &insns {
            if (window_va..window_end).contains(&insn.ip()) {
                if insn.ip() == window_va {
                    lines.push("[size]".to_string());
                }
                continue;
            }
            if let Some(name) = labels.get(&insn.ip()) {
                lines.push(format!("{name}:"));
            }
            let mut text = String::new();
            formatter.format(insn, &mut text);
            lines.push(text);
        }
        lines
    }

    /// The probe as it must read in both modes; only the name of the pushed register
    /// differs (`rcx` or `ecx`).
    fn probe_listing(counter: &str) -> Vec<String> {
        [
            ".probe:",
            "xor eax,eax",
            "cpuid",
            "cmp eax,0xd",
            "jb .none",
            "mov eax,1",
            "cpuid",
            "and ecx,0xc000000",
            "cmp ecx,0xc000000",
            "jne .none",
            "mov eax,0xd",
            "xor ecx,ecx",
            "cpuid",
            "and eax,0xe6",
            "mov esi,eax",
            "shr esi,2",
            "mov edi,0x240",
            "mov ecx,2",
            ".next:",
            "shr esi,1",
            "jae .skip",
            "push COUNTER",
            "mov eax,0xd",
            "cpuid",
            "add eax,ebx",
            "pop COUNTER",
            "cmp eax,edi",
            "jbe .skip",
            "mov edi,eax",
            ".skip:",
            "inc ecx",
            "test esi,esi",
            "jne .next",
            "mov eax,edi",
            "ret",
            ".none:",
            "mov eax,1",
            "ret",
            "[size]",
        ]
        .iter()
        .map(|line| line.replace("COUNTER", counter))
        .collect()
    }

    fn lines(text: &[&str]) -> Vec<String> {
        text.iter().map(|line| line.to_string()).collect()
    }

    /// The whole x86-64 block, both frames: what `emit_aligned_hook_call` documents. The
    /// plain frame (a CPU without XSAVE) cannot run on a machine that has XSAVE, so this
    /// listing is its proof: `.plain` aligns, pushes a zero where the other frame has a
    /// non-zero word, and `je .done` then skips `xrstor`.
    #[test]
    fn test_x86_64_handler_call_block_listing() {
        const VA: u64 = 0x60_0000;
        const HANDLER: u64 = 0x50_0000;
        let source = HookSource::Shellcode(vec![0xC3]);
        for windows_abi in [false, true] {
            let mut code = Vec::new();
            emit_aligned_hook_call(
                &mut code,
                VA,
                &source,
                0x58_0000,
                Some(HANDLER),
                windows_abi,
            )
            .expect("block");
            let (arg1, arg2) = if windows_abi {
                ("rcx", "rdx")
            } else {
                ("rdi", "rsi")
            };

            let mut expected = vec![format!("mov r13,{arg1}"), format!("mov r14,{arg2}")];
            expected.extend(lines(&[
                "mov eax,[size]",
                "test eax,eax",
                "jne .sized",
                "call .probe",
                "mov [size],eax",
                ".sized:",
                "mov r15,rsp",
                "cmp eax,1",
                "je .plain",
                "sub rsp,rax",
                "and rsp,0xffffffffffffffc0",
                "push r15",
                "push r15",
                "lea rcx,[rsp+0x210]",
                "xor edx,edx",
                "mov [rcx],rdx",
                "mov [rcx+8],rdx",
                "mov [rcx+0x10],rdx",
                "mov [rcx+0x18],rdx",
                "mov [rcx+0x20],rdx",
                "mov [rcx+0x28],rdx",
                "mov [rcx+0x30],rdx",
                "mov [rcx+0x38],rdx",
                "mov eax,0xe6",
                "xsave64 [rsp+0x10]",
                "jmp .call",
            ]));
            expected.extend(probe_listing("rcx"));
            expected.extend(lines(&[
                ".plain:",
                "and rsp,0xfffffffffffffff0",
                "push 0",
                "push r15",
                ".call:",
            ]));
            expected.push(format!("mov {arg1},r13"));
            expected.push(format!("mov {arg2},r14"));
            if windows_abi {
                expected.push("sub rsp,0x20".to_string());
            }
            expected.extend(lines(&["lea rax,[handler]", "call rax"]));
            if windows_abi {
                expected.push("add rsp,0x20".to_string());
            }
            expected.extend(lines(&[
                "cmp qword ptr [rsp+8],0",
                "je .done",
                "mov eax,0xe6",
                "xor edx,edx",
                "xrstor64 [rsp+0x10]",
                ".done:",
                "pop rsp",
            ]));
            assert_eq!(
                list_hook_call(64, &code, VA, HANDLER),
                expected,
                "win={windows_abi}"
            );
        }
    }

    /// The whole PE32 block, both frames: what `emit_hook_call_pe32` documents.
    #[test]
    fn test_pe32_handler_call_block_listing() {
        const VA: u64 = 0x60_0000;
        const HANDLER: u64 = 0x50_0000;
        let source = HookSource::Shellcode(vec![0xC3]);
        let mut code = Vec::new();
        let fixups =
            emit_hook_call_pe32(&mut code, VA, &source, 0x58_0000, Some(HANDLER), &[0x1234])
                .expect("block");
        assert_eq!(fixups.len(), 1);
        assert_eq!(code[fixups[0]..fixups[0] + 4], 0x1234u32.to_le_bytes());

        let mut expected = lines(&[
            "mov eax,[size]",
            "test eax,eax",
            "jne .sized",
            "call .probe",
            "mov [size],eax",
            ".sized:",
            "mov esi,esp",
            "cmp eax,1",
            "je .plain",
            "sub esp,eax",
            "and esp,0xffffffc0",
            "sub esp,0x20",
            "mov [esp+0x10],esi",
            "lea ecx,[esp+0x220]",
            "xor edx,edx",
            "mov [ecx],edx",
        ]);
        expected.extend(
            (4..64)
                .step_by(4)
                .map(|offset| format!("mov [ecx+{offset:#x}],edx")),
        );
        expected.extend(lines(&["mov eax,0xe6", "xsave [esp+0x20]", "jmp .call"]));
        expected.extend(probe_listing("ecx"));
        expected.extend(lines(&[
            ".plain:",
            "and esp,0xfffffff0",
            "sub esp,0x20",
            "and dword ptr [esp+0x10],0",
            ".call:",
            "mov [esp+0xc],esi",
            "mov [esp],esi",
            "mov dword ptr [esp+4],0x1234",
            "mov eax,handler",
            "call eax",
            "cmp dword ptr [esp+0x10],0",
            "je .done",
            "mov eax,0xe6",
            "xor edx,edx",
            "xrstor [esp+0x20]",
            ".done:",
            "mov esp,[esp+0xc]",
        ]));
        // Offsets below 10 print without the hex prefix.
        let expected: Vec<String> = expected
            .into_iter()
            .map(|line| line.replace("+0x4]", "+4]").replace("+0x8]", "+8]"))
            .collect();
        assert_eq!(list_hook_call(32, &code, VA, HANDLER), expected);
    }

    /// The size cache is a dword that several threads store to: it has to be aligned
    /// wherever the block lands, and the block must not change its length with the
    /// address (the generators measure a trampoline before they place the next).
    #[test]
    fn test_size_cache_is_aligned_at_every_address() {
        let source = HookSource::Shellcode(vec![0xC3]);
        for (bits, windows_abi) in [(64, false), (64, true), (32, false)] {
            let mut lengths = std::collections::BTreeSet::new();
            for va in 0x60_0000u64..0x60_0008 {
                let mut code = Vec::new();
                if bits == 64 {
                    emit_aligned_hook_call(
                        &mut code,
                        va,
                        &source,
                        0x58_0000,
                        Some(0x50_0000),
                        windows_abi,
                    )
                    .expect("block");
                } else {
                    emit_hook_call_pe32(&mut code, va, &source, 0x58_0000, Some(0x50_0000), &[])
                        .expect("block");
                }
                // The listing checks the window and the alignment of the dword.
                let listing = list_hook_call(bits, &code, va, 0x50_0000);
                assert_eq!(
                    listing
                        .iter()
                        .filter(|line| line.contains("[size]"))
                        .count(),
                    3,
                    "the load, the store and the cache itself"
                );
                lengths.insert(code.len());
            }
            assert_eq!(
                lengths.len(),
                1,
                "bits={bits} win={windows_abi}: {lengths:?}"
            );
        }
        // A PE32 trampoline above 4 GiB cannot address its cache.
        let mut code = Vec::new();
        assert!(
            emit_hook_call_pe32(&mut code, u64::from(u32::MAX), &source, 0, Some(0), &[]).is_err()
        );
    }

    /// Every x86-64 trampoline that calls a handler does it through the block, once per
    /// handler: one `xsave64`/`xrstor64` pair per `call rax`, and no handler call without.
    #[test]
    fn test_every_x86_64_handler_call_saves_the_vector_state() {
        use iced_x86::{Code, Mnemonic};
        fn check(name: &str, code: &[u8], va: u64, handlers: usize) {
            let insns = decode(64, code, va);
            let count =
                |mnemonic: Mnemonic| insns.iter().filter(|i| i.mnemonic() == mnemonic).count();
            let calls = insns.iter().filter(|i| i.code() == Code::Call_rm64).count();
            assert_eq!(calls, handlers, "{name}: handler calls");
            assert_eq!(count(Mnemonic::Xsave64), handlers, "{name}: xsave64");
            assert_eq!(count(Mnemonic::Xrstor64), handlers, "{name}: xrstor64");
        }
        // Displaced code that decodes linearly, unlike a relocated `call`.
        for abi in [TargetAbi::SysV64, TargetAbi::Win64] {
            for mode in [HookMode::Pre, HookMode::Post, HookMode::Replace] {
                let mut hook = make_test_hook(mode);
                hook.condition = Some(condition("rax", CondOp::Ne, 0));
                let tramp = generate_hook_trampoline(
                    0x600000,
                    &hook,
                    0x500000,
                    Some(0x500000),
                    abi,
                    Some(0x580000),
                )
                .expect("trampoline");
                check(&format!("{mode:?}/{abi:?}"), &tramp.code, tramp.va, 1);
            }
            let (pre, post) = (
                make_test_hook(HookMode::Pre),
                make_test_hook(HookMode::Post),
            );
            for (name, hooks) in [
                ("chain", vec![&pre, &pre, &pre]),
                ("mixed chain", vec![&pre, &post, &post]),
            ] {
                let n = hooks.len();
                let tramp = generate_chained_hook_trampoline(
                    0x600000,
                    &hooks,
                    0x500000,
                    &vec![Some(0x500000); n],
                    abi,
                    &vec![None; n],
                )
                .expect("chain");
                check(&format!("{name}/{abi:?}"), &tramp.code, tramp.va, n);
            }
            let ret = make_test_hook(HookMode::Return);
            let (entry, blob) =
                generate_return_hook_trampolines(&return_ctx(Some(0x580100)), &ret, abi)
                    .expect("return hook");
            check(
                &format!("return/{abi:?}"),
                common_code(&blob),
                blob.va + RETURN_STUB_TABLE,
                1,
            );
            // The entry trampoline of a return hook calls no handler and saves nothing.
            let entry_insns = decode(64, &entry.code, entry.va);
            assert!(
                !entry_insns
                    .iter()
                    .any(|i| i.mnemonic() == Mnemonic::Xsave64 || i.code() == Code::Call_rm64)
            );
        }
    }

    /// The PE32 counterpart: one `xsave`/`xrstor` pair per `call eax`.
    #[test]
    fn test_every_pe32_handler_call_saves_the_vector_state() {
        use iced_x86::{Code, Mnemonic};
        fn check(name: &str, code: &[u8], va: u64, handlers: usize) {
            let insns = decode(32, code, va);
            let count =
                |mnemonic: Mnemonic| insns.iter().filter(|i| i.mnemonic() == mnemonic).count();
            let calls = insns.iter().filter(|i| i.code() == Code::Call_rm32).count();
            assert_eq!(calls, handlers, "{name}: handler calls");
            assert_eq!(count(Mnemonic::Xsave), handlers, "{name}: xsave");
            assert_eq!(count(Mnemonic::Xrstor), handlers, "{name}: xrstor");
        }
        for mode in [HookMode::Pre, HookMode::Post, HookMode::Replace] {
            let mut hook = make_test_hook_pe32(mode);
            hook.condition = Some(condition("eax", CondOp::Ne, 0));
            let tramp = generate_hook_trampoline(
                0x600000,
                &hook,
                0x500000,
                Some(0x500000),
                TargetAbi::Win32,
                Some(0x580000),
            )
            .expect("trampoline");
            check(&format!("{mode:?}"), &tramp.code, tramp.va, 1);
        }
        let pre = make_test_hook_pe32(HookMode::Pre);
        let tramp = generate_chained_hook_trampoline(
            0x600000,
            &[&pre, &pre, &pre],
            0x500000,
            &[Some(0x500000); 3],
            TargetAbi::Win32,
            &[None; 3],
        )
        .expect("chain");
        check("chain", &tramp.code, tramp.va, 3);
        let ret = make_test_hook_pe32(HookMode::Return);
        let (_, blob) =
            generate_return_hook_trampolines(&return_ctx(Some(0x580100)), &ret, TargetAbi::Win32)
                .expect("return hook");
        check("return", common_code(&blob), blob.va + RETURN_STUB_TABLE, 1);
    }

    /// The size that CPUID leaf 0xD gives for [`XSAVE_COMPONENTS`], worked out in Rust.
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[allow(unused_unsafe)] // the intrinsics are `unsafe fn` in older toolchains
    fn xsave_area_size_from_cpuid() -> u32 {
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        // SAFETY: every x86-64 CPU has CPUID.
        unsafe {
            if __cpuid(0).eax < 0xD {
                return XSAVE_UNAVAILABLE;
            }
            if __cpuid(1).ecx & CPUID_XSAVE_AND_OSXSAVE != CPUID_XSAVE_AND_OSXSAVE {
                return XSAVE_UNAVAILABLE;
            }
            let present = __cpuid_count(0xD, 0).eax & XSAVE_COMPONENTS;
            let mut size = XSAVE_MIN_SIZE;
            for component in 2..32 {
                if present & (1 << component) != 0 {
                    let leaf = __cpuid_count(0xD, component);
                    size = size.max(leaf.eax + leaf.ebx);
                }
            }
            size
        }
    }

    /// Machine code in executable memory: a function that takes nothing and returns `eax`.
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    struct Jit {
        memory: *mut libc::c_void,
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    impl Jit {
        const SIZE: usize = 4096;

        /// `None` on a system that hands out no memory that is writable and executable.
        fn new(code: &[u8]) -> Option<Jit> {
            assert!(code.len() <= Self::SIZE);
            // SAFETY: a fresh anonymous mapping, unmapped when the value is dropped.
            let memory = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    Self::SIZE,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if memory == libc::MAP_FAILED {
                eprintln!("SKIP: no writable and executable memory on this system");
                return None;
            }
            // SAFETY: the mapping is writable and at least as long as the code.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), memory.cast::<u8>(), code.len());
            }
            Some(Jit { memory })
        }

        /// Where the code is.
        fn address(&self) -> usize {
            self.memory as usize
        }

        fn call(&self) -> u32 {
            // SAFETY: the code is a function that takes nothing, returns eax and keeps the
            // callee-saved registers (what `probe_function` builds).
            unsafe {
                let function =
                    std::mem::transmute::<*mut libc::c_void, extern "C" fn() -> u32>(self.memory);
                function()
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    impl Drop for Jit {
        fn drop(&mut self) {
            // SAFETY: the mapping of `new`, which nothing uses any more.
            unsafe {
                libc::munmap(self.memory, Self::SIZE);
            }
        }
    }

    /// The probe as a C function: `push rbx; call probe; pop rbx; ret; probe: ...` (the
    /// probe clobbers `rbx`, which a C function has to keep).
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    fn probe_function() -> Vec<u8> {
        let mut code = vec![0x53, 0xE8, 0x02, 0x00, 0x00, 0x00, 0x5B, 0xC3];
        emit_xsave_size_probe(&mut code).expect("probe");
        code
    }

    /// Run the probe on this CPU: it must return what CPUID says, and `xsave` with the
    /// mask of the trampolines must stay inside an area of that size.
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn test_xsave_size_probe_on_this_cpu() {
        let Some(probe) = Jit::new(&probe_function()) else {
            return;
        };
        let size = probe.call();
        assert_eq!(size, xsave_area_size_from_cpuid());

        if size == XSAVE_UNAVAILABLE {
            assert!(!std::is_x86_feature_detected!("avx"), "AVX needs XSAVE");
            return;
        }
        assert!(size >= XSAVE_MIN_SIZE && size % 8 == 0, "{size}");
        if std::is_x86_feature_detected!("avx") {
            assert!(
                size >= 832,
                "the upper halves of ymm0-15 end at 832, got {size}"
            );
        }
        if std::is_x86_feature_detected!("avx512f") {
            // 64 + 512 + 1024 bytes more: right behind AVX on AMD, from 1088 on Intel.
            assert!(
                size >= 2432,
                "the AVX-512 state ends at 2432 or later, got {size}"
            );
        }

        #[repr(C, align(64))]
        struct Area([u8; 8192]);
        let mut area = Area([0xA5; 8192]);
        area.0[XSAVE_HEADER_OFFSET as usize..][..XSAVE_HEADER_SIZE as usize].fill(0);
        // SAFETY: the probe found XSAVE enabled; the area is 64-byte aligned, its header
        // is zero, and it is larger than any XSAVE area.
        unsafe {
            std::arch::asm!(
                "xsave64 [{area}]",
                area = in(reg) area.0.as_mut_ptr(),
                in("eax") XSAVE_COMPONENTS,
                in("edx") 0u32,
                options(nostack),
            );
        }
        assert!(
            area.0[size as usize..].iter().all(|&byte| byte == 0xA5),
            "xsave wrote past the {size} bytes that the probe allows for"
        );
        let saved = u64::from_le_bytes(area.0[512..520].try_into().unwrap());
        assert_eq!(
            saved & !u64::from(XSAVE_COMPONENTS),
            0,
            "xsave saved components outside the mask: {saved:#x}"
        );
    }

    /// A CPU as CPUID describes it to the probe.
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    struct FakeCpu {
        name: &'static str,
        /// CPUID.0: eax, the highest leaf.
        max_leaf: u32,
        /// CPUID.1: ecx, the feature flags.
        features: u32,
        /// CPUID.(0xD, 0): eax, the state components that the CPU has.
        components: u32,
        /// CPUID.(0xD, n) for those of them from 2 up: `(n, size, offset)`.
        layout: &'static [(u32, u32, u32)],
        /// What the probe has to make of it.
        size: u32,
    }

    /// What [`answer_cpuid`] works with: the code in which `ud2` stands for `cpuid`, and
    /// the CPU to answer for.
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    struct Emulation {
        code: std::ops::Range<usize>,
        cpu: &'static FakeCpu,
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    static EMULATION: std::sync::atomic::AtomicPtr<Emulation> =
        std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

    /// The SIGILL handler of [`test_xsave_size_probe_on_other_cpus`]: do what `cpuid` does
    /// on the CPU of [`EMULATION`] and step over the `ud2` that took its place. Where
    /// `cpuid` sets a register that the probe has no business reading, it gets junk.
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    extern "C" fn answer_cpuid(
        _signal: libc::c_int,
        _info: *mut libc::siginfo_t,
        context: *mut libc::c_void,
    ) {
        const JUNK: u32 = 0xDEAD_BEEF;
        // SAFETY: the kernel gives a SA_SIGINFO handler the context of the interrupted code,
        // and the test keeps what `EMULATION` points to alive while it points there.
        unsafe {
            let registers = &mut (*context.cast::<libc::ucontext_t>()).uc_mcontext.gregs;
            let emulation = EMULATION.load(std::sync::atomic::Ordering::SeqCst);
            let rip = registers[libc::REG_RIP as usize] as usize;
            if emulation.is_null() || !(*emulation).code.contains(&rip) {
                // Somebody else's illegal instruction: let it happen again, unhandled.
                libc::signal(libc::SIGILL, libc::SIG_DFL);
                return;
            }
            let cpu = (*emulation).cpu;
            let leaf = registers[libc::REG_RAX as usize] as u32;
            let sub_leaf = registers[libc::REG_RCX as usize] as u32;
            let [eax, ebx, ecx, edx] = match (leaf, sub_leaf) {
                (0, _) => [cpu.max_leaf, JUNK, JUNK, JUNK],
                (1, _) => [JUNK, JUNK, cpu.features, JUNK],
                (0xD, 0) if cpu.max_leaf >= 0xD => [cpu.components, JUNK, JUNK, JUNK],
                (0xD, n) if cpu.max_leaf >= 0xD => {
                    match cpu.layout.iter().find(|component| component.0 == n) {
                        Some(&(_, size, offset)) => [size, offset, JUNK, JUNK],
                        None => [JUNK; 4],
                    }
                }
                _ => [JUNK; 4],
            };
            registers[libc::REG_RAX as usize] = i64::from(eax);
            registers[libc::REG_RBX as usize] = i64::from(ebx);
            registers[libc::REG_RCX as usize] = i64::from(ecx);
            registers[libc::REG_RDX as usize] = i64::from(edx);
            registers[libc::REG_RIP as usize] += 2;
        }
    }

    /// Run the probe on CPUs that are not here: `ud2` takes the place of every `cpuid` in
    /// it, and a signal handler answers from a table. This is where the probe meets
    /// AVX-512 in both layouts, components that it has to skip, and no XSAVE at all.
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    #[test]
    fn test_xsave_size_probe_on_other_cpus() {
        const ALL: u32 = u32::MAX;
        const XSAVE: u32 = 1 << 26;
        const OSXSAVE: u32 = 1 << 27;
        const BOTH: u32 = XSAVE | OSXSAVE;
        // x87, SSE, AVX, MPX (3, 4), AVX-512 (5, 6, 7) and PKRU (9), as Intel lays them out.
        const INTEL: &[(u32, u32, u32)] = &[
            (2, 256, 576),
            (3, 64, 960),
            (4, 64, 1024),
            (5, 64, 1088),
            (6, 512, 1152),
            (7, 1024, 1664),
            (9, 8, 2688),
        ];
        // The same without MPX, and the AMX tiles (17, 18) on top.
        const INTEL_AMX: &[(u32, u32, u32)] = &[
            (2, 256, 576),
            (5, 64, 1088),
            (6, 512, 1152),
            (7, 1024, 1664),
            (9, 8, 2688),
            (17, 64, 2752),
            (18, 8192, 2816),
        ];
        // AMD puts AVX-512 right behind AVX.
        const AMD: &[(u32, u32, u32)] = &[
            (2, 256, 576),
            (5, 64, 832),
            (6, 512, 896),
            (7, 1024, 1408),
            (9, 8, 2432),
        ];
        // No real CPU: the component that ends highest is not the last one.
        const ANY_ORDER: &[(u32, u32, u32)] = &[(2, 256, 2000), (5, 64, 576)];
        const NONE: u32 = XSAVE_UNAVAILABLE;
        const fn fake(
            name: &'static str,
            max_leaf: u32,
            features: u32,
            components: u32,
            layout: &'static [(u32, u32, u32)],
            size: u32,
        ) -> FakeCpu {
            FakeCpu {
                name,
                max_leaf,
                features,
                components,
                layout,
                size,
            }
        }
        // Name, highest leaf, feature flags, components, their layout, the expected size.
        static CPUS: [FakeCpu; 11] = [
            fake("Intel, AVX-512 and MPX", 0x16, ALL, 0x2FF, INTEL, 2688),
            fake("Intel, AMX", 0x20, BOTH, 0x0006_02E7, INTEL_AMX, 2688),
            fake("AMD, AVX-512", 0x10, ALL, 0x2E7, AMD, 2432),
            fake("AMD, AVX and PKRU", 0x10, ALL, 0x207, AMD, 832),
            fake("AVX, no leaf above 0xD", 0xD, ALL, 0x7, INTEL, 832),
            fake("SSE only", 0xD, ALL, 0x3, &[], XSAVE_MIN_SIZE),
            fake("any order", 0xD, ALL, 0x27, ANY_ORDER, 2256),
            fake("no XSAVE", 0x16, !BOTH, 0x2FF, INTEL, NONE),
            fake("XSAVE without the OS", 0x16, !OSXSAVE, 0x2FF, INTEL, NONE),
            fake("OSXSAVE alone", 0x16, !XSAVE, 0x2FF, INTEL, NONE),
            fake("no leaf 0xD", 0xC, ALL, 0x2FF, INTEL, NONE),
        ];

        let mut code = probe_function();
        let cpuids: Vec<usize> = decode(64, &code, 0)
            .iter()
            .filter(|insn| insn.mnemonic() == iced_x86::Mnemonic::Cpuid)
            .map(|insn| insn.ip() as usize)
            .collect();
        assert_eq!(cpuids.len(), 4, "the probe asks CPUID in four places");
        for at in cpuids {
            code[at..at + 2].copy_from_slice(&[0x0F, 0x0B]); // ud2
        }
        let Some(probe) = Jit::new(&code) else {
            return;
        };

        let handler: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) =
            answer_cpuid;
        // SAFETY: all-zero is a valid `sigaction`; the handler only reads the tables above
        // and writes the context it is given, and the old action is put back below.
        let previous = unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handler as libc::sighandler_t;
            action.sa_flags = libc::SA_SIGINFO;
            libc::sigemptyset(&mut action.sa_mask);
            let mut previous: libc::sigaction = std::mem::zeroed();
            assert_eq!(libc::sigaction(libc::SIGILL, &action, &mut previous), 0);
            previous
        };

        let mut sizes = Vec::new();
        for cpu in &CPUS {
            let mut emulation = Emulation {
                code: probe.address()..probe.address() + code.len(),
                cpu,
            };
            EMULATION.store(&mut emulation, std::sync::atomic::Ordering::SeqCst);
            sizes.push((cpu.name, probe.call()));
            EMULATION.store(std::ptr::null_mut(), std::sync::atomic::Ordering::SeqCst);
        }
        // SAFETY: `previous` is what `sigaction` returned above.
        unsafe {
            libc::sigaction(libc::SIGILL, &previous, std::ptr::null_mut());
        }

        let expected: Vec<(&str, u32)> = CPUS.iter().map(|cpu| (cpu.name, cpu.size)).collect();
        assert_eq!(sizes, expected);
    }

    #[test]
    fn test_emit_mov_to_rsp_small_offset() {
        let mut code = Vec::new();
        emit_mov_to_rsp_off(&mut code, 0x48, 0x89, 0x04, 0);
        // Should be 4 bytes: REX MOV ModR/M SIB disp8
        // 48 89 44 24 00
        assert_eq!(code.len(), 5);
        assert_eq!(code[0], 0x48);
        assert_eq!(code[1], 0x89);
    }

    #[test]
    fn test_emit_mov_to_rsp_large_offset() {
        let mut code = Vec::new();
        emit_mov_to_rsp_off(&mut code, 0x48, 0x89, 0x84, 136);
        // Should be 8 bytes: REX MOV ModR/M SIB disp32
        assert_eq!(code.len(), 8);
    }

    /// The number in `#define NAME <number>` in include/truant_regctx.h.
    fn header_define(name: &str) -> i64 {
        const HEADER: &str = include_str!("../include/truant_regctx.h");
        HEADER
            .lines()
            .find_map(|line| {
                let mut words = line.split_whitespace();
                if words.next() == Some("#define") && words.next() == Some(name) {
                    words.next()?.parse().ok()
                } else {
                    None
                }
            })
            .unwrap_or_else(|| panic!("{name} is not defined as a number in truant_regctx.h"))
    }

    /// Exhaustive verification that Rust reg_context_offset_x86_64 matches
    /// the C header (include/truant_regctx.h) TRUANT_X64_* constants.
    /// If either side changes without the other, this test fails.
    #[test]
    fn test_reg_context_abi_x86_64() {
        const EXPECTED: &[(&str, i32)] = &[
            ("rax", 0),
            ("rbx", 8),
            ("rcx", 16),
            ("rdx", 24),
            ("rsi", 32),
            ("rdi", 40),
            ("rbp", 48),
            ("rsp", 56),
            ("r8", 64),
            ("r9", 72),
            ("r10", 80),
            ("r11", 88),
            ("r12", 96),
            ("r13", 104),
            ("r14", 112),
            ("r15", 120),
        ];
        for &(name, offset) in EXPECTED {
            let rust = reg_context_offset_x86_64(name).unwrap();
            let header = header_define(&format!("TRUANT_X64_{}", name.to_uppercase()));
            assert_eq!(rust, offset, "x86_64 offset of {name}");
            assert_eq!(
                header, rust as i64,
                "x86_64 RegContext offset mismatch for {name}: Rust says {rust}, header says {header}"
            );
        }
        // rip and rflags follow the sixteen registers; the struct is 18 * 8 = 144 bytes
        // (the header used to describe a 128-byte struct without them).
        assert_eq!(REG_CONTEXT_RIP, EXPECTED.last().unwrap().1 + 8);
        assert_eq!(REG_CONTEXT_RFLAGS, REG_CONTEXT_RIP + 8);
        assert_eq!(REG_CONTEXT_SIZE, REG_CONTEXT_RFLAGS as u64 + 8);
        assert_eq!(REG_CONTEXT_SIZE, 144);
        assert_eq!(header_define("TRUANT_X64_RIP"), REG_CONTEXT_RIP as i64);
        assert_eq!(
            header_define("TRUANT_X64_RFLAGS"),
            REG_CONTEXT_RFLAGS as i64
        );
        assert_eq!(header_define("TRUANT_X64_SIZE"), REG_CONTEXT_SIZE as i64);
        // Reject unknown registers
        assert!(reg_context_offset_x86_64("x0").is_err());
        assert!(reg_context_offset_x86_64("eax").is_err());
    }

    #[test]
    fn test_condition_check_emits_jcc() {
        let cond = HookCondition {
            register: "rdi".to_string(),
            op: CondOp::Eq,
            value: 42,
        };
        let mut code = Vec::new();
        let fixup_pos = emit_condition_check_x86_64(&mut code, &cond)
            .expect("condition check emission should succeed");
        // Should contain a Jcc (0F 85 = JNE for Eq condition)
        assert!(
            code.windows(2).any(|w| w == [0x0F, 0x85]),
            "expected JNE (0F 85) for Eq condition"
        );
        // Fixup pos should be within the code
        assert!(fixup_pos + 4 <= code.len());
    }

    #[test]
    fn test_condition_check_large_value() {
        let cond = HookCondition {
            register: "rax".to_string(),
            op: CondOp::Gte,
            value: 0x1_0000_0000, // > i32::MAX
        };
        let mut code = Vec::new();
        let _fixup = emit_condition_check_x86_64(&mut code, &cond)
            .expect("condition check with large value should succeed");
        // Should contain mov rcx, imm64 (48 B9)
        assert!(
            code.windows(2).any(|w| w == [0x48, 0xB9]),
            "expected MOV RCX, imm64 for large value"
        );
    }

    /// Disassemble `code` (x86-64 or x86) into Intel-syntax lines.
    fn disassemble(bits: u32, code: &[u8]) -> Vec<String> {
        use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};
        let mut decoder = Decoder::with_ip(bits, code, 0x1000, DecoderOptions::NONE);
        let mut formatter = IntelFormatter::new();
        formatter.options_mut().set_hex_prefix("0x");
        formatter.options_mut().set_hex_suffix("");
        formatter.options_mut().set_uppercase_hex(false);
        formatter
            .options_mut()
            .set_space_after_operand_separator(false);
        let mut lines = Vec::new();
        while decoder.can_decode() {
            let insn = decoder.decode();
            let mut text = String::new();
            formatter.format(&insn, &mut text);
            lines.push(text);
        }
        lines
    }

    fn condition(register: &str, op: CondOp, value: u64) -> HookCondition {
        HookCondition {
            register: register.to_string(),
            op,
            value,
        }
    }

    #[test]
    fn test_condition_check_bit_set_tests_every_mask_bit() {
        // (reg & mask) == mask: and, then compare with the mask itself.
        for mask in [0x80u64, 0x8000_0000, 0xFFFF_FFFF, 0x1_0000_0000, u64::MAX] {
            let mut code = Vec::new();
            let fixup =
                emit_condition_check_x86_64(&mut code, &condition("rsi", CondOp::BitSet, mask))
                    .expect("bit_set check");
            let asm = disassemble(64, &code[..fixup - 2]);
            // The mask is a full 64-bit immediate in r11, never a sign-extended imm32.
            assert_eq!(
                asm[1..],
                [
                    format!("mov r11,{mask:#x}"),
                    "and rax,r11".to_string(),
                    "cmp rax,r11".to_string(),
                ],
                "mask {mask:#x}"
            );
            // Skip the hook (JNE) unless every mask bit is set.
            assert_eq!(&code[fixup - 2..fixup], [0x0F, 0x85], "mask {mask:#x}");
        }
    }

    #[test]
    fn test_condition_check_bit_clear_tests_every_mask_bit() {
        for mask in [0x80u64, 0x8000_0000, 0xFFFF_FFFF, 0x1_0000_0000, u64::MAX] {
            let mut code = Vec::new();
            let fixup =
                emit_condition_check_x86_64(&mut code, &condition("rsi", CondOp::BitClear, mask))
                    .expect("bit_clear check");
            let asm = disassemble(64, &code[..fixup - 2]);
            assert_eq!(
                asm[1..],
                [format!("mov r11,{mask:#x}"), "test rax,r11".to_string()],
                "mask {mask:#x}"
            );
            // Skip the hook (JNE) when some mask bit is set.
            assert_eq!(&code[fixup - 2..fixup], [0x0F, 0x85], "mask {mask:#x}");
        }
    }

    #[test]
    fn test_pe32_bit_conditions() {
        for (op, expected) in [
            (
                CondOp::BitSet,
                vec!["and eax,0x80000000", "cmp eax,0x80000000"],
            ),
            (CondOp::BitClear, vec!["test eax,0x80000000"]),
        ] {
            let mut code = Vec::new();
            let fixup = emit_condition_check_pe32(&mut code, &condition("ecx", op, 0x8000_0000))
                .expect("PE32 bit check");
            let asm = disassemble(32, &code[..fixup - 2]);
            assert_eq!(asm[1..], expected, "{op:?}");
            assert_eq!(&code[fixup - 2..fixup], [0x0F, 0x85], "{op:?}");
        }
    }

    #[test]
    fn test_pe32_condition_value_wider_than_the_register_is_an_error() {
        for op in [CondOp::Eq, CondOp::Gt, CondOp::BitSet, CondOp::BitClear] {
            let mut code = Vec::new();
            let err = emit_condition_check_pe32(&mut code, &condition("eax", op, 0x1_0000_0000))
                .expect_err("a 33-bit value cannot be compared with eax");
            assert!(
                err.to_string().contains("32-bit"),
                "unexpected error for {op:?}: {err}"
            );
        }
        // The largest 32-bit value is fine.
        let mut code = Vec::new();
        emit_condition_check_pe32(&mut code, &condition("eax", CondOp::Eq, 0xFFFF_FFFF))
            .expect("u32::MAX fits");
    }

    #[test]
    fn test_conditional_pre_hook_generates() {
        let mut hook = make_test_hook(HookMode::Pre);
        hook.condition = Some(HookCondition {
            register: "rdi".to_string(),
            op: CondOp::Eq,
            value: 42,
        });
        let shellcode_va = 0x500000u64;
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(shellcode_va),
            TargetAbi::SysV64,
            None,
        );
        assert!(
            result.is_ok(),
            "conditional pre-hook failed: {:?}",
            result.err()
        );
        let tramp = result.expect("conditional pre-hook generation should succeed");
        // Should be larger than unconditional (condition check adds bytes)
        let uncond_hook = make_test_hook(HookMode::Pre);
        let uncond = generate_hook_trampoline(
            0x600000,
            &uncond_hook,
            0x500000,
            Some(shellcode_va),
            TargetAbi::SysV64,
            None,
        )
        .expect("unconditional pre-hook generation should succeed");
        assert!(
            tramp.code.len() > uncond.code.len(),
            "conditional trampoline should be larger: {} vs {}",
            tramp.code.len(),
            uncond.code.len()
        );
    }

    #[test]
    fn test_conditional_replace_hook_has_fallback() {
        let mut hook = make_test_hook(HookMode::Replace);
        hook.condition = Some(HookCondition {
            register: "rdi".to_string(),
            op: CondOp::Ne,
            value: 0,
        });
        let shellcode_va = 0x500000u64;
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(shellcode_va),
            TargetAbi::SysV64,
            None,
        );
        assert!(
            result.is_ok(),
            "conditional replace hook failed: {:?}",
            result.err()
        );
        let tramp = result.expect("conditional replace hook generation should succeed");
        // Conditional replace trampoline should be substantially larger
        // (has a fallback path with restore + displaced + JMP)
        let uncond_hook = make_test_hook(HookMode::Replace);
        let uncond = generate_hook_trampoline(
            0x600000,
            &uncond_hook,
            0x500000,
            Some(shellcode_va),
            TargetAbi::SysV64,
            None,
        )
        .expect("unconditional replace hook generation should succeed");
        assert!(
            tramp.code.len() > uncond.code.len() + 50,
            "conditional replace trampoline should be much larger: {} vs {}",
            tramp.code.len(),
            uncond.code.len()
        );
    }

    #[test]
    fn test_fixup_condition_skip() {
        let mut code = vec![0u8; 20];
        // Simulate Jcc at position 6: [0F 8x] at 4-5, rel32 at 6-9
        // Want to skip to position 16
        fixup_condition_skip(&mut code, 6, 16);
        let rel32 = i32::from_le_bytes(code[6..10].try_into().expect("slice is 4 bytes"));
        // rel32 should be 16 - (6 + 4) = 6
        assert_eq!(rel32, 6);
    }

    #[test]
    fn test_toggle_check_emitted() {
        // A trampoline with a toggle_va should be larger than one without.
        let hook = make_test_hook(HookMode::Pre);
        let no_toggle = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::SysV64,
            None,
        )
        .expect("no-toggle trampoline generation should succeed");
        let with_toggle = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::SysV64,
            Some(0x580000),
        )
        .expect("toggle trampoline generation should succeed");
        assert!(
            with_toggle.code.len() > no_toggle.code.len(),
            "toggle trampoline ({}) should be larger than no-toggle ({})",
            with_toggle.code.len(),
            no_toggle.code.len(),
        );
    }

    #[test]
    fn test_toggle_disabled_initial_value() {
        // Verify that a hook with enabled=false has initial_enabled=false
        // in the ResolvedHook, producing a 0 byte (not testing trampoline
        // code directly, but the data flow that produces the toggle byte).
        let hook = ResolvedHook {
            target_va: 0x401000,
            file_offset: 0x1000,
            displaced_bytes: vec![0x90; 5],
            displaced_len: 5,
            mode: HookMode::Pre,
            source: HookSource::Shellcode(vec![0xC3]),
            condition: None,
            toggle_index: 0,
            initial_enabled: false,
            return_slot_index: None,
        };
        assert!(!hook.initial_enabled);
        assert_eq!(hook.toggle_index, 0);
    }

    #[test]
    fn test_toggle_check_with_condition() {
        // Trampoline with both toggle and condition should be larger than
        // either alone.
        let mut hook = make_test_hook(HookMode::Pre);
        hook.condition = Some(HookCondition {
            register: "rdi".to_string(),
            op: CondOp::Eq,
            value: 42,
        });
        let cond_only = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::SysV64,
            None,
        )
        .expect("condition-only trampoline generation should succeed");

        hook.condition = None;
        let toggle_only = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::SysV64,
            Some(0x580000),
        )
        .expect("toggle-only trampoline generation should succeed");

        hook.condition = Some(HookCondition {
            register: "rdi".to_string(),
            op: CondOp::Eq,
            value: 42,
        });
        let both = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::SysV64,
            Some(0x580000),
        )
        .expect("toggle+condition trampoline generation should succeed");

        assert!(
            both.code.len() > cond_only.code.len(),
            "toggle+condition ({}) should be larger than condition-only ({})",
            both.code.len(),
            cond_only.code.len(),
        );
        assert!(
            both.code.len() > toggle_only.code.len(),
            "toggle+condition ({}) should be larger than toggle-only ({})",
            both.code.len(),
            toggle_only.code.len(),
        );
    }

    #[test]
    fn test_return_hook_generates_two_trampolines() {
        let hook = make_test_hook(HookMode::Return);
        let entry_va = 0x600000u64;
        let ret_tramp_va = 0x600100u64;
        let return_slot_va = 0x580000u64;
        let result = generate_return_hook_trampolines(
            &ReturnHookContext {
                entry_va,
                ret_tramp_va,
                hook_data_va: 0x500000,
                shellcode_va: Some(0x500000),
                toggle_va: None,
                return_slot_va,
            },
            &hook,
            TargetAbi::SysV64,
        );
        assert!(result.is_ok(), "return hook failed: {:?}", result.err());
        let (entry, ret_tramp) = result.expect("return hook trampoline generation should succeed");
        assert_eq!(entry.va, entry_va);
        assert_eq!(ret_tramp.va, ret_tramp_va);
        // Both should have non-empty code
        assert!(
            !entry.code.is_empty(),
            "entry trampoline should not be empty"
        );
        assert!(
            !ret_tramp.code.is_empty(),
            "return trampoline should not be empty"
        );
    }

    // -----------------------------------------------------------------------
    // Return hooks: slot pool (B3)
    // -----------------------------------------------------------------------

    const RET_ENTRY_VA: u64 = 0x600000;
    const RET_BLOB_VA: u64 = 0x600100;

    fn return_ctx(toggle_va: Option<u64>) -> ReturnHookContext {
        ReturnHookContext {
            entry_va: RET_ENTRY_VA,
            ret_tramp_va: RET_BLOB_VA,
            hook_data_va: 0x500000,
            shellcode_va: Some(0x500000),
            toggle_va,
            return_slot_va: 0x580000,
        }
    }

    /// Decode `code`, placed at `va`, into instructions; an undecodable byte is a failure.
    fn decode(bits: u32, code: &[u8], va: u64) -> Vec<iced_x86::Instruction> {
        use iced_x86::{Decoder, DecoderOptions};
        let mut decoder = Decoder::with_ip(bits, code, va, DecoderOptions::NONE);
        let mut out = Vec::new();
        while decoder.can_decode() {
            let insn = decoder.decode();
            assert!(!insn.is_invalid(), "undecodable byte at {:#x}", insn.ip());
            out.push(insn);
        }
        out
    }

    /// Where the pool starts in a return blob (it is the last RETURN_POOL_BYTES bytes).
    fn pool_va_of(blob: &Trampoline) -> u64 {
        blob.va + (blob.code.len() - RETURN_POOL_BYTES) as u64
    }

    /// The code of a return blob without the pool.
    fn blob_code(blob: &Trampoline) -> &[u8] {
        &blob.code[..blob.code.len() - RETURN_POOL_BYTES]
    }

    /// The common return code of a blob: after the stubs, up to the final `ret` (before the
    /// int3 padding that aligns the pool).
    fn common_code(blob: &Trampoline) -> &[u8] {
        let code = blob_code(blob);
        let end = code
            .iter()
            .rposition(|&b| b != 0xCC)
            .expect("the blob has code")
            + 1;
        &code[RETURN_STUB_TABLE as usize..end]
    }

    #[test]
    fn test_return_hook_blob_layout() {
        for abi in [TargetAbi::SysV64, TargetAbi::Win64, TargetAbi::Win32] {
            let hook = if abi == TargetAbi::Win32 {
                make_test_hook_pe32(HookMode::Return)
            } else {
                make_test_hook(HookMode::Return)
            };
            let (entry, blob) = generate_return_hook_trampolines(&return_ctx(None), &hook, abi)
                .expect("return hook");
            assert_eq!(entry.va, RET_ENTRY_VA);
            assert_eq!(blob.va, RET_BLOB_VA);
            assert!(entry.code.len() <= RETURN_ENTRY_MAX_SIZE, "{abi:?}");

            // The pool is the zeroed, 8-byte aligned tail of the blob.
            let pool_va = pool_va_of(&blob);
            assert_eq!(pool_va % 8, 0, "{abi:?}: slots must be naturally aligned");
            assert!(
                blob.code[blob.code.len() - RETURN_POOL_BYTES..]
                    .iter()
                    .all(|&b| b == 0)
            );
            assert_eq!(RETURN_POOL_BYTES, RETURN_POOL_SLOTS * 8);

            // Stub i is `push i; jmp common; nop`, 8 bytes each, all to the same code.
            let common_va = RET_BLOB_VA + RETURN_STUB_TABLE;
            for slot in 0..RETURN_POOL_SLOTS {
                let at = slot * 8;
                let insns = decode(64, &blob.code[at..at + 8], RET_BLOB_VA + at as u64);
                assert_eq!(insns.len(), 3, "{abi:?} stub {slot}");
                assert_eq!(insns[0].mnemonic(), iced_x86::Mnemonic::Push);
                assert_eq!(insns[0].immediate8to64(), slot as i64);
                assert_eq!(insns[1].mnemonic(), iced_x86::Mnemonic::Jmp);
                assert_eq!(
                    insns[1].near_branch_target(),
                    common_va,
                    "{abi:?} stub {slot}"
                );
                assert_eq!(insns[2].mnemonic(), iced_x86::Mnemonic::Nop);
            }

            // The common code ends with `ret`, then padding up to the pool.
            let code = blob_code(&blob);
            let padding = code.iter().rev().take_while(|&&b| b == 0xCC).count();
            assert!(padding < 8, "{abi:?}: more than alignment padding");
            assert_eq!(
                code[code.len() - padding - 1],
                0xC3,
                "{abi:?}: ends with ret"
            );
        }
    }

    #[test]
    fn test_return_hook_entry_claims_a_slot_with_cmpxchg() {
        use iced_x86::{Code, Mnemonic, Register};
        let hook = make_test_hook(HookMode::Return);
        let (entry, blob) =
            generate_return_hook_trampolines(&return_ctx(None), &hook, TargetAbi::SysV64)
                .expect("return hook");
        let pool_va = pool_va_of(&blob);
        let insns = decode(64, &entry.code, entry.va);
        let find = |pred: &dyn Fn(&iced_x86::Instruction) -> bool, what: &str| {
            insns
                .iter()
                .position(pred)
                .unwrap_or_else(|| panic!("no {what} in the entry trampoline"))
        };

        // The scratch registers and the flags are saved and restored around the claim.
        let pushes: Vec<_> = insns[..5].iter().map(|i| i.mnemonic()).collect();
        assert_eq!(
            pushes,
            [
                Mnemonic::Pushfq,
                Mnemonic::Push,
                Mnemonic::Push,
                Mnemonic::Push,
                Mnemonic::Push
            ]
        );
        let regs: Vec<_> = insns[1..5].iter().map(|i| i.op0_register()).collect();
        assert_eq!(
            regs,
            [Register::RAX, Register::RCX, Register::RDX, Register::R11]
        );

        // lea r11, [pool]; mov ecx, 32
        let lea_pool = find(
            &|i| i.mnemonic() == Mnemonic::Lea && i.op0_register() == Register::R11,
            "lea r11, [pool]",
        );
        assert_eq!(insns[lea_pool].ip_rel_memory_address(), pool_va);
        assert_eq!(insns[lea_pool + 1].mnemonic(), Mnemonic::Mov);
        assert_eq!(insns[lea_pool + 1].op0_register(), Register::ECX);
        assert_eq!(insns[lea_pool + 1].immediate32(), RETURN_POOL_SLOTS as u32);

        // The loop: cmp [r11], 0; jne .next; xor eax, eax; lock cmpxchg [r11], rdx;
        // je .claimed; .next: add r11, 8; dec ecx; jnz .try; jmp .skip; .claimed: ...
        let cmp = lea_pool + 2;
        assert_eq!(insns[cmp].code(), Code::Cmp_rm64_imm8);
        assert_eq!(insns[cmp].memory_base(), Register::R11);
        assert_eq!(insns[cmp].immediate8to64(), 0);
        let lock = find(
            &|i| i.mnemonic() == Mnemonic::Cmpxchg && i.has_lock_prefix(),
            "lock cmpxchg",
        );
        assert_eq!(insns[lock].memory_base(), Register::R11);
        assert_eq!(insns[lock].op1_register(), Register::RDX);
        assert_eq!(insns[lock - 1].code(), Code::Xor_rm32_r32);
        assert_eq!(insns[lock - 1].op0_register(), Register::EAX);

        let add = lock + 2;
        assert_eq!(insns[add].mnemonic(), Mnemonic::Add);
        assert_eq!(insns[add].op0_register(), Register::R11);
        assert_eq!(insns[add].immediate8to64(), 8);
        assert_eq!(insns[add + 1].mnemonic(), Mnemonic::Dec);
        assert_eq!(insns[add + 1].op0_register(), Register::ECX);
        let claimed = add + 4;
        assert_eq!(insns[claimed].mnemonic(), Mnemonic::Lea);
        let skip = claimed + 2;
        assert_eq!(insns[skip].mnemonic(), Mnemonic::Pop);

        assert_eq!(insns[cmp + 1].mnemonic(), Mnemonic::Jne);
        assert_eq!(
            insns[cmp + 1].near_branch_target(),
            insns[add].ip(),
            "jne .next"
        );
        assert_eq!(insns[lock + 1].mnemonic(), Mnemonic::Je);
        assert_eq!(
            insns[lock + 1].near_branch_target(),
            insns[claimed].ip(),
            "je .claimed"
        );
        assert_eq!(insns[add + 2].mnemonic(), Mnemonic::Jne);
        assert_eq!(
            insns[add + 2].near_branch_target(),
            insns[cmp].ip(),
            "jnz .try"
        );
        assert_eq!(insns[add + 3].mnemonic(), Mnemonic::Jmp);
        assert_eq!(
            insns[add + 3].near_branch_target(),
            insns[skip].ip(),
            "pool full -> .skip"
        );

        // .claimed: the stub of slot i sits at the same offset from the stubs as slot i
        // from the pool, so one constant maps the claimed slot to its stub.
        assert_eq!(insns[claimed].op0_register(), Register::RAX);
        assert_eq!(insns[claimed].memory_base(), Register::R11);
        assert_eq!(
            insns[claimed].memory_displacement64() as i64,
            RET_BLOB_VA as i64 - pool_va as i64
        );
        // mov [rsp+40], rax: the stub becomes the return address (rsp+40 = after 5 pushes)
        assert_eq!(insns[claimed + 1].mnemonic(), Mnemonic::Mov);
        assert_eq!(insns[claimed + 1].memory_base(), Register::RSP);
        assert_eq!(insns[claimed + 1].memory_displacement64(), 40);
        // ... and the original return address was read from the same place.
        let load = find(
            &|i| {
                i.mnemonic() == Mnemonic::Mov
                    && i.op0_register() == Register::RDX
                    && i.memory_base() == Register::RSP
            },
            "mov rdx, [rsp+40]",
        );
        assert_eq!(insns[load].memory_displacement64(), 40);

        // Everything the claim clobbered is back before the displaced instructions.
        let tail: Vec<_> = insns[skip..skip + 5].iter().map(|i| i.mnemonic()).collect();
        assert_eq!(
            tail,
            [
                Mnemonic::Pop,
                Mnemonic::Pop,
                Mnemonic::Pop,
                Mnemonic::Pop,
                Mnemonic::Popfq
            ]
        );
        // The displaced NOPs, then the jump back into the function body.
        let last = insns.last().expect("entry has instructions");
        assert_eq!(last.mnemonic(), Mnemonic::Jmp);
        assert_eq!(
            last.near_branch_target(),
            hook.target_va + hook.displaced_len as u64
        );
        assert!(
            insns[skip + 5..insns.len() - 1]
                .iter()
                .all(|i| i.mnemonic() == Mnemonic::Nop)
        );
    }

    #[test]
    fn test_return_hook_common_code_frees_the_slot_after_reading_it() {
        use iced_x86::{Mnemonic, Register};
        for windows_abi in [false, true] {
            let hook = make_test_hook(HookMode::Return);
            let abi = if windows_abi {
                TargetAbi::Win64
            } else {
                TargetAbi::SysV64
            };
            let (_, blob) = generate_return_hook_trampolines(&return_ctx(None), &hook, abi)
                .expect("return hook");
            let pool_va = pool_va_of(&blob);
            let common_va = RET_BLOB_VA + RETURN_STUB_TABLE;
            let insns = decode(64, common_code(&blob), common_va);

            // slot number -> slot address, keeping r10 and r11 as the function left them
            let head: Vec<_> = insns[..9].iter().map(|i| i.mnemonic()).collect();
            assert_eq!(
                head,
                [
                    Mnemonic::Push,
                    Mnemonic::Push,
                    Mnemonic::Mov,
                    Mnemonic::Lea,
                    Mnemonic::Lea,
                    Mnemonic::Mov,
                    Mnemonic::Pop,
                    Mnemonic::Pop,
                    // the red zone skip (System V) or the RegContext allocation
                    Mnemonic::Lea
                ]
            );
            assert_eq!(insns[3].op0_register(), Register::R10);
            assert_eq!(insns[3].ip_rel_memory_address(), pool_va, "lea r10, [pool]");
            assert_eq!(insns[4].memory_base(), Register::R10);
            assert_eq!(insns[4].memory_index(), Register::R11);
            assert_eq!(insns[4].memory_index_scale(), 8);

            // The saved rsp is the one the hooked code had: the 144-byte RegContext, the
            // red zone (System V only) and the slot address pushed by this code.
            let bias = if windows_abi { 144 + 8 } else { 144 + 128 + 8 };
            assert!(
                insns.iter().any(|i| i.mnemonic() == Mnemonic::Lea
                    && i.op0_register() == Register::RAX
                    && i.memory_base() == Register::RSP
                    && i.memory_displacement64() == bias),
                "win={windows_abi}: saved rsp must be rsp + {bias}"
            );

            // The end: the return address is read and put where the slot address was,
            // THEN the slot is freed; r11 is saved around that, and no other register is
            // written.
            let n = insns.len();
            let at = (insns[n - 7].ip() - common_va) as usize;
            assert_eq!(
                disassemble(64, &common_code(&blob)[at..]),
                [
                    "push r11",
                    "mov r11,[rsp+8]",
                    "push qword ptr [r11]",
                    "pop qword ptr [rsp+8]",
                    "mov qword ptr [r11],0",
                    "pop r11",
                    "ret"
                ],
                "win={windows_abi}"
            );
        }
    }

    #[test]
    fn test_return_hook_toggle_and_condition_skip_to_the_same_place() {
        use iced_x86::{Mnemonic, Register};
        let mut hook = make_test_hook(HookMode::Return);
        hook.condition = Some(condition("rdi", CondOp::Eq, 7));
        let ctx = return_ctx(Some(0x580100));
        let (entry, blob) =
            generate_return_hook_trampolines(&ctx, &hook, TargetAbi::SysV64).expect("return hook");
        let insns = decode(64, &entry.code, entry.va);
        let skip = insns
            .iter()
            .position(|i| i.mnemonic() == Mnemonic::Pop && i.op0_register() == Register::R11)
            .expect("the .skip label pops r11");

        // movzx eax, byte [toggle]; test al, al; jz .skip; <condition>; jne .skip
        assert_eq!(insns[5].mnemonic(), Mnemonic::Movzx);
        assert_eq!(insns[5].ip_rel_memory_address(), 0x580100);
        assert_eq!(insns[7].mnemonic(), Mnemonic::Je);
        assert_eq!(
            insns[7].near_branch_target(),
            insns[skip].ip(),
            "toggle off"
        );
        // The subject is rdi as the function was entered with it, compared with 7.
        assert_eq!(insns[8].mnemonic(), Mnemonic::Mov);
        assert_eq!(insns[8].op0_register(), Register::R11);
        assert_eq!(insns[8].op1_register(), Register::RDI);
        assert_eq!(insns[9].mnemonic(), Mnemonic::Cmp);
        assert_eq!(insns[9].immediate32to64(), 7);
        assert_eq!(insns[10].mnemonic(), Mnemonic::Jne);
        assert_eq!(
            insns[10].near_branch_target(),
            insns[skip].ip(),
            "condition false"
        );

        // The common code checks the toggle again (it may have been cleared meanwhile),
        // but not the condition: the arguments are long gone.
        let common = decode(64, common_code(&blob), RET_BLOB_VA + RETURN_STUB_TABLE);
        assert!(
            common
                .iter()
                .any(|i| i.mnemonic() == Mnemonic::Movzx && i.ip_rel_memory_address() == 0x580100)
        );
        assert!(
            !common
                .iter()
                .any(|i| i.mnemonic() == Mnemonic::Cmp && i.op0_register() == Register::R11)
        );
    }

    #[test]
    fn test_return_hook_entry_condition_reads_the_registers_as_entered() {
        // The entry trampoline has pushed r11, rdx, rcx, rax (so they are read from the
        // stack) and left every other register alone.
        let cases = [
            ("rax", "mov r11,[rsp+0x18]"),
            ("rcx", "mov r11,[rsp+0x10]"),
            ("rdx", "mov r11,[rsp+8]"),
            ("r11", "mov r11,[rsp]"),
            ("rsp", "lea r11,[rsp+0x28]"),
            ("rdi", "mov r11,rdi"),
            ("rbx", "mov r11,rbx"),
            ("r8", "mov r11,r8"),
            ("r15", "mov r11,r15"),
        ];
        for (register, load) in cases {
            let mut hook = make_test_hook(HookMode::Return);
            hook.condition = Some(condition(register, CondOp::Gt, 5));
            let (entry, _) =
                generate_return_hook_trampolines(&return_ctx(None), &hook, TargetAbi::SysV64)
                    .expect("return hook");
            let asm = disassemble(64, &entry.code);
            assert_eq!(asm[5], load, "subject {register}");
            assert_eq!(asm[6], "cmp r11,5", "subject {register}");
        }

        // The compare forms: wide constants and the bit tests go through rax.
        for (op, value, expected) in [
            (
                CondOp::Eq,
                0x1_0000_0000u64,
                ["mov rax,0x100000000", "cmp r11,rax"],
            ),
            (
                CondOp::BitSet,
                0x8000_0000,
                ["mov rax,0x80000000", "and r11,rax"],
            ),
            (CondOp::BitClear, 0xF0, ["mov rax,0xf0", "test r11,rax"]),
        ] {
            let mut hook = make_test_hook(HookMode::Return);
            hook.condition = Some(condition("rsi", op, value));
            let (entry, _) =
                generate_return_hook_trampolines(&return_ctx(None), &hook, TargetAbi::SysV64)
                    .expect("return hook");
            let asm = disassemble(64, &entry.code);
            assert_eq!(asm[5], "mov r11,rsi");
            assert_eq!(asm[6..8], expected, "{op:?} {value:#x}");
            if op == CondOp::BitSet {
                assert_eq!(asm[8], "cmp r11,rax");
            }
        }

        // An unknown register is an error, not a silently different register.
        let mut hook = make_test_hook(HookMode::Return);
        hook.condition = Some(condition("xmm0", CondOp::Eq, 1));
        assert!(
            generate_return_hook_trampolines(&return_ctx(None), &hook, TargetAbi::SysV64).is_err()
        );
    }

    #[test]
    fn test_return_hook_entry_that_does_not_fit_is_an_error() {
        let hook = make_test_hook(HookMode::Return);
        let mut ctx = return_ctx(None);
        ctx.ret_tramp_va = ctx.entry_va + 0x40; // far less than the entry trampoline needs
        for abi in [TargetAbi::SysV64, TargetAbi::Win32] {
            let err = generate_return_hook_trampolines(&ctx, &hook, abi)
                .err()
                .unwrap_or_else(|| panic!("{abi:?}: entry larger than its room must fail"));
            assert!(err.to_string().contains("reserved"), "{err}");
        }
        // The return blob has to be 8-byte aligned for the atomic claim.
        ctx.ret_tramp_va = ctx.entry_va + 0x104;
        assert!(generate_return_hook_trampolines(&ctx, &hook, TargetAbi::SysV64).is_err());
    }

    #[test]
    fn test_return_mode_rejected_in_chain() {
        let hook_pre = make_test_hook(HookMode::Pre);
        let hook_ret = make_test_hook(HookMode::Return);
        let hooks: Vec<&ResolvedHook> = vec![&hook_pre, &hook_ret];
        let sc_vas = vec![Some(0x500000u64); 2];
        let toggle_vas = vec![None; 2];
        let result = generate_chained_hook_trampoline(
            0x600000,
            &hooks,
            0x500000,
            &sc_vas,
            TargetAbi::SysV64,
            &toggle_vas,
        );
        assert!(result.is_err(), "return mode should be rejected in chain");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("return mode"),
            "error should mention return mode: {}",
            err
        );
    }

    #[test]
    fn test_chain_rejects_several_replace_hooks_for_every_abi() {
        for abi in [
            TargetAbi::SysV64,
            TargetAbi::Win64,
            TargetAbi::Win32,
            TargetAbi::Aarch64,
        ] {
            let hook = if abi == TargetAbi::Win32 {
                make_test_hook_pe32(HookMode::Replace)
            } else {
                make_test_hook(HookMode::Replace)
            };
            let err = generate_chained_hook_trampoline(
                0x600000,
                &[&hook, &hook],
                0x500000,
                &[Some(0x500000); 2],
                abi,
                &[None; 2],
            )
            .err()
            .unwrap_or_else(|| panic!("{abi:?}: two replace hooks must be refused"));
            let message = err.to_string();
            assert!(
                message.contains("replace") && message.contains("only once"),
                "{abi:?}: {message}"
            );
        }
        // A single replace hook and a chain of pre hooks are unaffected.
        let replace = make_test_hook(HookMode::Replace);
        assert!(
            generate_chained_hook_trampoline(
                0x600000,
                &[&replace],
                0x500000,
                &[Some(0x500000)],
                TargetAbi::SysV64,
                &[None],
            )
            .is_ok()
        );
        let pre = make_test_hook(HookMode::Pre);
        for abi in [TargetAbi::SysV64, TargetAbi::Win64] {
            assert!(
                generate_chained_hook_trampoline(
                    0x600000,
                    &[&pre, &pre],
                    0x500000,
                    &[Some(0x500000); 2],
                    abi,
                    &[None; 2],
                )
                .is_ok(),
                "{abi:?}"
            );
        }
        let pre32 = make_test_hook_pe32(HookMode::Pre);
        assert!(
            generate_chained_hook_trampoline(
                0x600000,
                &[&pre32, &pre32],
                0x500000,
                &[Some(0x500000); 2],
                TargetAbi::Win32,
                &[None; 2],
            )
            .is_ok()
        );
    }

    #[test]
    fn test_return_mode_rejected_in_single_via_generate_hook_trampoline() {
        let hook = make_test_hook(HookMode::Return);
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::SysV64,
            None,
        );
        assert!(
            result.is_err(),
            "Return mode should be rejected by generate_hook_trampoline"
        );
    }

    // -----------------------------------------------------------------------
    // PE32 (32-bit x86) hook trampoline tests
    // -----------------------------------------------------------------------

    fn make_test_hook_pe32(mode: HookMode) -> ResolvedHook {
        ResolvedHook {
            target_va: 0x401000,
            file_offset: 0x1000,
            // NOP; NOP; NOP; NOP; NOP — 5 bytes of NOPs (same encoding in 32-bit)
            displaced_bytes: vec![0x90, 0x90, 0x90, 0x90, 0x90],
            displaced_len: 5,
            mode,
            source: HookSource::Shellcode(vec![0xC3]), // ret
            condition: None,
            toggle_index: 0,
            initial_enabled: true,
            return_slot_index: if mode == HookMode::Return {
                Some(0)
            } else {
                None
            },
        }
    }

    #[test]
    fn test_pe32_pre_hook_generates() {
        let hook = make_test_hook_pe32(HookMode::Pre);
        let shellcode_va = 0x500000u64;
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(shellcode_va),
            TargetAbi::Win32,
            None,
        );
        assert!(result.is_ok(), "PE32 pre-hook failed: {:?}", result.err());
        let tramp = result.expect("PE32 pre-hook trampoline generation should succeed");
        assert_eq!(tramp.va, 0x600000);
        assert!(!tramp.code.is_empty());
        // Should end with JMP rel32 (E9)
        assert_eq!(
            tramp.code[tramp.code.len() - 5],
            0xE9,
            "PE32 pre-hook should end with JMP rel32"
        );
    }

    #[test]
    fn test_pe32_hook_uses_32bit_register_saves() {
        let hook = make_test_hook_pe32(HookMode::Pre);
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::Win32,
            None,
        );
        let tramp = result.expect("PE32 register save hook generation should succeed");
        // Should contain pushfd (0x9C) — 32-bit flags save
        assert!(
            tramp.code.contains(&0x9C),
            "PE32 hook should contain pushfd (0x9C)"
        );
        // Should contain pushad (0x60) — 32-bit register save
        assert!(
            tramp.code.contains(&0x60),
            "PE32 hook should contain pushad (0x60)"
        );
        // Should contain popad (0x61) — 32-bit register restore
        assert!(
            tramp.code.contains(&0x61),
            "PE32 hook should contain popad (0x61)"
        );
        // Should contain popfd (0x9D) — 32-bit flags restore
        assert!(
            tramp.code.contains(&0x9D),
            "PE32 hook should contain popfd (0x9D)"
        );
        // Should NOT contain any REX prefixes (0x48, 0x4C) used by x86_64
        assert!(
            !tramp.code.windows(2).any(|w| w == [0x48, 0x81]),
            "PE32 hook should not contain x86_64 REX-prefixed instructions"
        );
    }

    /// `pushad` stores esp as it is when the instruction starts: below the hooked code's by
    /// the eflags and eip words that the trampoline has pushed (and, in the return code, by
    /// the slot address). Every 32-bit trampoline adds those bytes back right behind the
    /// `pushad`, so that the context holds the hooked code's own esp.
    #[test]
    fn test_pe32_context_holds_the_esp_of_the_hooked_code() {
        use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};
        // What was generated, where it is placed, and how many bytes the trampoline has on
        // the stack above the `pushad` frame.
        let mut cases: Vec<(String, Vec<u8>, u64, u32)> = Vec::new();
        for mode in [HookMode::Pre, HookMode::Post, HookMode::Replace] {
            let hook = make_test_hook_pe32(mode);
            let tramp = generate_hook_trampoline(
                0x600000,
                &hook,
                0x500000,
                Some(0x500000),
                TargetAbi::Win32,
                None,
            )
            .expect("PE32 trampoline");
            cases.push((format!("{mode:?}"), tramp.code, tramp.va, 8));
        }
        let hook = make_test_hook_pe32(HookMode::Pre);
        let chain = generate_chained_hook_trampoline(
            0x600000,
            &[&hook, &hook],
            0x500000,
            &[Some(0x500000), Some(0x500000)],
            TargetAbi::Win32,
            &[None, None],
        )
        .expect("PE32 chain");
        cases.push(("chain".to_string(), chain.code, chain.va, 8));
        let hook = make_test_hook_pe32(HookMode::Return);
        let (_, blob) =
            generate_return_hook_trampolines(&return_ctx(None), &hook, TargetAbi::Win32)
                .expect("PE32 return hook");
        cases.push((
            "return".to_string(),
            common_code(&blob).to_vec(),
            RET_BLOB_VA + RETURN_STUB_TABLE,
            12,
        ));

        for (name, code, va, above) in cases {
            // The save comes before any data embedded in the trampoline, so decoding from
            // the start reaches it.
            let mut decoder = Decoder::with_ip(32, &code, va, DecoderOptions::NONE);
            let mut pushad_seen = false;
            let fix = loop {
                assert!(decoder.can_decode(), "{name}: no pushad");
                let insn = decoder.decode();
                if pushad_seen {
                    break insn;
                }
                pushad_seen = insn.mnemonic() == Mnemonic::Pushad;
            };
            assert_eq!(fix.mnemonic(), Mnemonic::Add, "{name}");
            assert_eq!(fix.memory_base(), Register::ESP, "{name}");
            assert_eq!(
                fix.memory_displacement64(),
                reg_context_offset_pe32("esp").unwrap() as u64,
                "{name}: the esp field"
            );
            assert_eq!(fix.immediate8to32() as u32, above, "{name}");
        }
    }

    #[test]
    fn test_pe32_hook_uses_absolute_address() {
        let hook = ResolvedHook {
            target_va: 0x401000,
            file_offset: 0x1000,
            displaced_bytes: vec![0x90; 5],
            displaced_len: 5,
            mode: HookMode::Pre,
            source: HookSource::LibrarySymbol {
                name: "my_hook".to_string(),
                data_slot_index: 0,
            },
            condition: None,
            toggle_index: 0,
            initial_enabled: true,
            return_slot_index: None,
        };
        let result =
            generate_hook_trampoline(0x600000, &hook, 0x500000, None, TargetAbi::Win32, None);
        let tramp = result.expect("PE32 absolute address hook generation should succeed");
        // Should contain mov eax, [moffs32] (0xA1) — absolute address load
        assert!(
            tramp.code.contains(&0xA1),
            "PE32 hook should contain absolute address load (0xA1 = mov eax, [addr])"
        );
        // Should NOT contain RIP-relative load (48 8B 05)
        assert!(
            !tramp.code.windows(3).any(|w| w == [0x48, 0x8B, 0x05]),
            "PE32 hook should NOT contain RIP-relative addressing"
        );
    }

    #[test]
    fn test_pe32_post_hook_generates() {
        let hook = make_test_hook_pe32(HookMode::Post);
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::Win32,
            None,
        );
        assert!(result.is_ok(), "PE32 post-hook failed: {:?}", result.err());
        let tramp = result.expect("PE32 post-hook trampoline generation should succeed");
        // Post-hook: displaced instructions (NOPs) come first
        assert_eq!(
            &tramp.code[0..5],
            &[0x90, 0x90, 0x90, 0x90, 0x90],
            "PE32 post-hook should start with displaced NOPs"
        );
    }

    #[test]
    fn test_pe32_replace_hook_generates() {
        let hook = make_test_hook_pe32(HookMode::Replace);
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::Win32,
            None,
        );
        assert!(
            result.is_ok(),
            "PE32 replace-hook failed: {:?}",
            result.err()
        );
        let tramp = result.expect("PE32 replace-hook trampoline generation should succeed");
        // Replace trampoline should contain RET (0xC3)
        assert!(
            tramp.code.contains(&0xC3),
            "PE32 replace-hook should contain RET"
        );
        // Should have at least one JMP rel32 (for the original function stub)
        let has_jmp = tramp
            .code
            .windows(1)
            .enumerate()
            .any(|(i, w)| w[0] == 0xE9 && i + 5 <= tramp.code.len());
        assert!(has_jmp, "PE32 replace-hook should have JMP rel32 in stub");
    }

    /// A replace trampoline returns in the place of the replaced function: with `ret` for
    /// a cdecl function, with `ret N` for one that removes N bytes of arguments itself.
    #[test]
    fn test_pe32_replace_hook_returns_the_way_the_function_does() {
        use iced_x86::{Decoder, DecoderOptions, Mnemonic};
        const VA: u64 = 0x600000;
        let hook = make_test_hook_pe32(HookMode::Replace);
        for (callee_pop, toggle) in [(0u16, None), (12, None), (8, Some(0x580000u64))] {
            let tramp = generate_pe32_replace_hook_trampoline(
                VA,
                &hook,
                0x500000,
                Some(0x500000),
                toggle,
                callee_pop,
            )
            .expect("replace trampoline");
            // The handler's path ends with the restore (popad; add esp, 4; popfd) and the
            // return. It comes before the path that a toggle can send the call down.
            let restore = [0x61, 0x83, 0xC4, 0x04, 0x9D];
            let at = tramp
                .code
                .windows(restore.len())
                .position(|w| w == restore)
                .expect("the registers are restored")
                + restore.len();
            let ret = Decoder::with_ip(32, &tramp.code[at..], VA + at as u64, DecoderOptions::NONE)
                .decode();
            assert_eq!(ret.mnemonic(), Mnemonic::Ret, "callee_pop {callee_pop}");
            if callee_pop == 0 {
                assert_eq!(ret.op_count(), 0, "a plain ret");
            } else {
                assert_eq!(ret.immediate16(), callee_pop);
            }
        }

        // The dispatch that has no image to read builds the cdecl form.
        let generic =
            generate_hook_trampoline(VA, &hook, 0x500000, Some(0x500000), TargetAbi::Win32, None)
                .expect("generic");
        let cdecl =
            generate_pe32_replace_hook_trampoline(VA, &hook, 0x500000, Some(0x500000), None, 0)
                .expect("cdecl");
        assert_eq!(generic.code, cdecl.code);
    }

    #[test]
    fn test_pe32_return_hook_generates() {
        let hook = make_test_hook_pe32(HookMode::Return);
        let result = generate_return_hook_trampolines(
            &ReturnHookContext {
                entry_va: 0x600000,
                ret_tramp_va: 0x600100,
                hook_data_va: 0x500000,
                shellcode_va: Some(0x500000),
                toggle_va: None,
                return_slot_va: 0x580000,
            },
            &hook,
            TargetAbi::Win32,
        );
        assert!(
            result.is_ok(),
            "PE32 return hook failed: {:?}",
            result.err()
        );
        let (entry, ret_tramp) =
            result.expect("PE32 return hook trampoline generation should succeed");
        assert!(!entry.code.is_empty());
        assert!(!ret_tramp.code.is_empty());
        // Entry starts with pushfd (0x9C): flags and scratch registers are saved first
        assert_eq!(entry.code[0], 0x9C, "PE32 entry should start with pushfd");
        // The common return code ends with RET (0xC3); the pool follows it
        assert_eq!(
            common_code(&ret_tramp).last().copied(),
            Some(0xC3),
            "PE32 return trampoline should end with RET"
        );
    }

    #[test]
    fn test_pe32_return_hook_claims_a_slot_and_frees_it() {
        use iced_x86::{Code, Mnemonic, Register};
        let mut hook = make_test_hook_pe32(HookMode::Return);
        hook.condition = Some(condition("ecx", CondOp::Eq, 7));
        let ctx = return_ctx(Some(0x580100));
        let (entry, blob) =
            generate_return_hook_trampolines(&ctx, &hook, TargetAbi::Win32).expect("return hook");
        let pool_va = pool_va_of(&blob);
        let insns = decode(32, &entry.code, entry.va);

        let head: Vec<_> = insns[..4].iter().map(|i| i.mnemonic()).collect();
        assert_eq!(
            head,
            [
                Mnemonic::Pushfd,
                Mnemonic::Push,
                Mnemonic::Push,
                Mnemonic::Push
            ]
        );
        let skip = insns
            .iter()
            .position(|i| i.mnemonic() == Mnemonic::Pop && i.op0_register() == Register::EDX)
            .expect("the .skip label pops edx");

        // mov al, [toggle]; test al, al; jz .skip
        assert_eq!(insns[4].mnemonic(), Mnemonic::Mov);
        assert_eq!(insns[4].memory_displacement64(), 0x580100);
        assert_eq!(
            insns[6].near_branch_target(),
            insns[skip].ip(),
            "toggle off"
        );
        // ecx as the function was entered with it (saved at [esp+4]), compared with 7
        assert_eq!(insns[7].mnemonic(), Mnemonic::Mov);
        assert_eq!(insns[7].op0_register(), Register::EDX);
        assert_eq!(insns[7].memory_displacement64(), 4);
        assert_eq!(insns[8].mnemonic(), Mnemonic::Cmp);
        assert_eq!(insns[8].immediate32(), 7);
        assert_eq!(
            insns[9].near_branch_target(),
            insns[skip].ip(),
            "condition false"
        );

        // mov edx, [esp+16]; mov ecx, pool; the loop over the pool in 8-byte steps
        assert_eq!(insns[10].memory_displacement64(), 16);
        assert_eq!(insns[11].mnemonic(), Mnemonic::Mov);
        assert_eq!(insns[11].immediate32(), pool_va as u32);
        let cmp = 12;
        assert_eq!(insns[cmp].code(), Code::Cmp_rm32_imm8);
        assert_eq!(insns[cmp].memory_base(), Register::ECX);
        let lock = cmp + 3;
        assert_eq!(insns[lock].mnemonic(), Mnemonic::Cmpxchg);
        assert!(insns[lock].has_lock_prefix());
        assert_eq!(insns[lock].memory_base(), Register::ECX);
        assert_eq!(insns[lock].op1_register(), Register::EDX);
        let add = lock + 2;
        assert_eq!(insns[add].mnemonic(), Mnemonic::Add);
        assert_eq!(insns[add].immediate8to32(), 8);
        assert_eq!(insns[add + 1].mnemonic(), Mnemonic::Cmp);
        assert_eq!(
            insns[add + 1].immediate32(),
            (pool_va + RETURN_POOL_BYTES as u64) as u32
        );
        let claimed = add + 4;
        assert_eq!(
            insns[cmp + 1].near_branch_target(),
            insns[add].ip(),
            "jne .next"
        );
        assert_eq!(
            insns[lock + 1].near_branch_target(),
            insns[claimed].ip(),
            "je .claimed"
        );
        assert_eq!(
            insns[add + 2].near_branch_target(),
            insns[cmp].ip(),
            "jne .try"
        );
        assert_eq!(
            insns[add + 3].near_branch_target(),
            insns[skip].ip(),
            "pool full"
        );
        assert_eq!(insns[claimed].mnemonic(), Mnemonic::Lea);
        assert_eq!(
            insns[claimed].memory_displacement64() as u32,
            (RET_BLOB_VA as u32).wrapping_sub(pool_va as u32)
        );
        assert_eq!(insns[claimed + 1].memory_displacement64(), 16);
        assert_eq!(insns[skip + 3].mnemonic(), Mnemonic::Popfd);

        // The common code: slot number -> slot address, the frame, and the release.
        let common = decode(32, common_code(&blob), RET_BLOB_VA + RETURN_STUB_TABLE);
        let lea = common
            .iter()
            .find(|i| i.mnemonic() == Mnemonic::Lea)
            .expect("lea ecx, [ecx*8 + pool]");
        assert_eq!(lea.memory_index(), Register::ECX);
        assert_eq!(lea.memory_index_scale(), 8);
        assert_eq!(lea.memory_displacement64(), pool_va);
        // add dword [esp+12], 12: neither the slot address on the stack nor the eflags and
        // eip words of the context are the hooked code's
        assert!(common.iter().any(|i| i.mnemonic() == Mnemonic::Add
            && i.memory_base() == Register::ESP
            && i.memory_displacement64() == 12
            && i.immediate8to32() == 12));
        // The end: the return address takes the place of the slot address, then the slot
        // is freed; ecx is saved around that, and no other register is written.
        let n = common.len();
        let at = (common[n - 7].ip() - (RET_BLOB_VA + RETURN_STUB_TABLE)) as usize;
        assert_eq!(
            disassemble(32, &common_code(&blob)[at..]),
            [
                "push ecx",
                "mov ecx,[esp+4]",
                "push dword ptr [ecx]",
                "pop dword ptr [esp+4]",
                "mov dword ptr [ecx],0",
                "pop ecx",
                "ret"
            ]
        );
        // The toggle is checked again before the handler runs.
        assert!(
            common
                .iter()
                .any(|i| i.mnemonic() == Mnemonic::Mov && i.memory_displacement64() == 0x580100)
        );
    }

    #[test]
    fn test_pe32_return_hook_entry_condition_reads_the_registers_as_entered() {
        let cases = [
            ("eax", "mov edx,[esp+8]"),
            ("ecx", "mov edx,[esp+4]"),
            ("edx", "mov edx,[esp]"),
            ("eflags", "mov edx,[esp+0xc]"),
            ("esp", "lea edx,[esp+0x10]"),
            ("ebx", "mov edx,ebx"),
            ("ebp", "mov edx,ebp"),
            ("esi", "mov edx,esi"),
            ("edi", "mov edx,edi"),
        ];
        for (register, load) in cases {
            let mut hook = make_test_hook_pe32(HookMode::Return);
            hook.condition = Some(condition(register, CondOp::Gt, 0x20));
            let (entry, _) =
                generate_return_hook_trampolines(&return_ctx(None), &hook, TargetAbi::Win32)
                    .expect("return hook");
            let asm = disassemble(32, &entry.code);
            assert_eq!(asm[4], load, "subject {register}");
            assert_eq!(asm[5], "cmp edx,0x20", "subject {register}");
        }
        // A value wider than the register is an error, as for the other PE32 hooks.
        let mut hook = make_test_hook_pe32(HookMode::Return);
        hook.condition = Some(condition("eax", CondOp::Eq, 0x1_0000_0000));
        assert!(
            generate_return_hook_trampolines(&return_ctx(None), &hook, TargetAbi::Win32).is_err()
        );
    }

    /// Exhaustive verification that Rust reg_context_offset_pe32 matches
    /// the C header (include/truant_regctx.h) TRUANT_X86_* constants.
    #[test]
    fn test_reg_context_abi_pe32() {
        const EXPECTED: &[(&str, i32)] = &[
            ("edi", 0),
            ("esi", 4),
            ("ebp", 8),
            ("esp", 12),
            ("ebx", 16),
            ("edx", 20),
            ("ecx", 24),
            ("eax", 28),
            ("eip", 32),
            ("eflags", 36),
        ];
        for &(name, offset) in EXPECTED {
            let rust = reg_context_offset_pe32(name).unwrap();
            let header = header_define(&format!("TRUANT_X86_{}", name.to_uppercase()));
            assert_eq!(rust, offset, "PE32 offset of {name}");
            assert_eq!(
                header, rust as i64,
                "PE32 RegContext offset mismatch for {name}: Rust says {rust}, header says {header}"
            );
        }
        // Total size = last offset + 4 = 40 (TRUANT_X86_SIZE)
        assert_eq!(EXPECTED.last().unwrap().1 as u64 + 4, REG_CONTEXT_SIZE_PE32);
        assert_eq!(
            header_define("TRUANT_X86_SIZE"),
            REG_CONTEXT_SIZE_PE32 as i64
        );
        assert!(reg_context_offset_pe32("rax").is_err());
    }

    #[test]
    fn test_pe32_toggle_check() {
        let hook = make_test_hook_pe32(HookMode::Pre);
        let no_toggle = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::Win32,
            None,
        )
        .expect("PE32 no-toggle trampoline generation should succeed");
        let with_toggle = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::Win32,
            Some(0x580000),
        )
        .expect("PE32 toggle trampoline generation should succeed");
        assert!(
            with_toggle.code.len() > no_toggle.code.len(),
            "PE32 toggle trampoline ({}) should be larger than no-toggle ({})",
            with_toggle.code.len(),
            no_toggle.code.len()
        );
        // Toggle check should use absolute load: mov al, [addr] (0xA0)
        assert!(
            with_toggle.code.contains(&0xA0),
            "PE32 toggle check should use absolute byte load (0xA0)"
        );
    }

    #[test]
    fn test_pe32_condition_check() {
        let mut hook = make_test_hook_pe32(HookMode::Pre);
        hook.condition = Some(HookCondition {
            register: "eax".to_string(),
            op: CondOp::Eq,
            value: 42,
        });
        let result = generate_hook_trampoline(
            0x600000,
            &hook,
            0x500000,
            Some(0x500000),
            TargetAbi::Win32,
            None,
        );
        assert!(
            result.is_ok(),
            "PE32 conditional hook failed: {:?}",
            result.err()
        );
        let tramp = result.expect("PE32 conditional hook generation should succeed");
        // Should contain JNE (0F 85) for Eq condition
        assert!(
            tramp.code.windows(2).any(|w| w == [0x0F, 0x85]),
            "PE32 conditional hook should contain JNE (0F 85)"
        );
    }

    #[test]
    fn test_pe32_chained_pre_hooks() {
        let hook1 = make_test_hook_pe32(HookMode::Pre);
        let hook2 = make_test_hook_pe32(HookMode::Pre);
        let hooks: Vec<&ResolvedHook> = vec![&hook1, &hook2];
        let sc_vas = vec![Some(0x500000u64); 2];
        let toggle_vas = vec![None; 2];
        let result = generate_chained_hook_trampoline(
            0x600000,
            &hooks,
            0x500000,
            &sc_vas,
            TargetAbi::Win32,
            &toggle_vas,
        );
        assert!(
            result.is_ok(),
            "PE32 chained hooks failed: {:?}",
            result.err()
        );
        let tramp = result.expect("PE32 chained hooks generation should succeed");
        assert!(!tramp.code.is_empty());
        // Should contain two call eax sequences (FF D0)
        let call_count = tramp.code.windows(2).filter(|w| *w == [0xFF, 0xD0]).count();
        assert_eq!(
            call_count, 2,
            "PE32 chained hooks should have 2 call eax sequences"
        );
    }
}
