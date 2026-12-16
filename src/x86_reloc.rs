//! Relocation of displaced x86 / x86-64 instructions into a trampoline.
//!
//! To hook or instrument an address, the first few instructions there are overwritten
//! with a `JMP rel32`. Those *displaced* instructions are re-encoded at the end of a
//! trampoline, which then jumps back to the first untouched instruction.
//!
//! Re-encoding a `call` as a `call` is wrong. The callee returns into the trampoline,
//! and the trampoline has no unwind information, so the unwinder cannot get from the
//! callee back to the caller: C++ exceptions end in `terminate`, Rust panics abort with
//! "failed to initiate panic", and `_Unwind_Backtrace` stops. Instead, a `call` that is
//! the last displaced instruction becomes
//!
//! ```text
//!         call  .L                 ; pushes the address of .L
//! .L:     add   [sp], orig_ret-.L  ; turns it into the original return address
//!         jmp   target             ; the callee returns into the original code
//! ```
//!
//! The callee then returns straight into the original, unmodified code that follows the
//! displaced window, which has unwind information. Flags are clobbered by the `add`, which
//! is harmless because the calling convention does not preserve them across a call.
//!
//! A `call` anywhere else in the window cannot be handled this way (the instructions
//! after it would run only in the trampoline), so it is an error, and the block builders
//! skip such windows. The x86 CET property bits are cleared from the output image by the
//! ELF patcher, because the hand-built return would otherwise trip a shadow stack.

use anyhow::{Context, Result, bail};
use iced_x86::{
    BlockEncoder, BlockEncoderOptions, Code, Decoder, DecoderOptions, Instruction,
    InstructionBlock, MemoryOperand, Mnemonic, OpKind, Register,
};

/// What to do when the displaced window contains a `call`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallPolicy {
    /// A trailing near `call` is rewritten as described in the module documentation.
    /// Use this when nothing but a jump back to the original code follows the displaced
    /// instructions.
    Transform,
    /// Any `call` is an error. Use this when more trampoline code must run *after* the
    /// displaced instructions (post-hooks), because a rewritten call never returns to
    /// the trampoline.
    Reject,
}

/// How a window of displaced instructions uses `call`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallShape {
    /// No call: the window can be re-encoded as it is.
    NoCall,
    /// The last instruction is a near call and nothing before it is a call.
    TrailingCall,
    /// A call that cannot be relocated: it is followed by more instructions, or it is a
    /// far call.
    Unsupported,
}

/// Near calls that [`relocate_displaced`] knows how to turn into a jump.
fn is_supported_call(call: &Instruction) -> bool {
    matches!(
        call.code(),
        Code::Call_rel32_64 | Code::Call_rm64 | Code::Call_rel32_32 | Code::Call_rm32
    ) && !goes_by_the_word_it_pushes(call)
}

/// Whether a call finds its target through the stack pointer in a way that the rewrite of
/// a trailing call cannot keep. The rewrite pushes a word and jumps, where the call read
/// its target first and pushed then.
///
/// * `call rsp`: the target is the stack pointer itself, which the push has moved.
/// * `call [rsp - 8]`: the target stands in the word that the push writes, or in part of
///   it. The jump would read what was pushed, the return address, and go there.
///
/// A target in a word at or above the stack pointer is read where it is (the operand is
/// moved by the word that was pushed), and one whose place depends on an index register
/// is taken to be such a word, as it has to be in code that is not wrong already.
fn goes_by_the_word_it_pushes(call: &Instruction) -> bool {
    let word: i64 = match call.code() {
        Code::Call_rm64 | Code::Call_rel32_64 => 8,
        _ => 4,
    };
    match call.op0_kind() {
        OpKind::Register => matches!(
            call.op0_register(),
            Register::RSP | Register::ESP | Register::SP
        ),
        OpKind::Memory if call.memory_index() == Register::None => {
            let displacement = match call.memory_base() {
                Register::RSP => call.memory_displacement64() as i64,
                // With 32-bit addressing the displacement is kept as 32 bits.
                Register::ESP => i64::from(call.memory_displacement64() as u32 as i32),
                _ => return false,
            };
            // The word that is pushed lies in the `word` bytes below the stack pointer,
            // and the target is `word` bytes long.
            (-2 * word < displacement) && (displacement < 0)
        }
        _ => false,
    }
}

/// Classify how the instructions in `bytes` use `call`, without relocating them.
///
/// Used by the block builders to skip windows that could not be relocated, instead of
/// failing later during trampoline generation. Undecodable bytes end the scan; the
/// caller decides what to do with them.
pub fn classify_window(bytes: &[u8], bitness: u32) -> CallShape {
    let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
    let mut shape = CallShape::NoCall;
    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            break;
        }
        if shape == CallShape::TrailingCall {
            // Something follows the call.
            return CallShape::Unsupported;
        }
        if instr.mnemonic() == Mnemonic::Call {
            if !is_supported_call(&instr) {
                return CallShape::Unsupported;
            }
            shape = CallShape::TrailingCall;
        }
    }
    shape
}

fn decode_window(bytes: &[u8], ip: u64, bitness: u32) -> Result<Vec<Instruction>> {
    let mut decoder = Decoder::with_ip(bitness, bytes, ip, DecoderOptions::NONE);
    let mut out = Vec::new();
    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            bail!(
                "undecodable {bitness}-bit instruction at 0x{:x} in a displaced window",
                instr.ip()
            );
        }
        out.push(instr);
    }
    if out.is_empty() {
        bail!("no instructions to relocate");
    }
    Ok(out)
}

/// The instruction of a window at `[start, end)` that addresses a place in the window
/// itself through the instruction pointer (`lea rax, [rip - 7]`: the address of the
/// `lea`), if there is one.
///
/// Such a window cannot be moved. The block encoder takes an address that is the start of
/// an instruction of the block for a label in it, and the operand comes out pointing at
/// the copy: the program gets an address in the added code where it meant its own (a
/// function that takes its own address at its start, the anchor from which code of the
/// large position-independent model computes where its GOT is). And an operand that
/// addresses the bytes of the window otherwise would read the patch that stands there.
pub(crate) fn names_its_own_window(
    instructions: &[Instruction],
    start: u64,
    end: u64,
) -> Option<u64> {
    instructions
        .iter()
        .find(|i| i.is_ip_rel_memory_operand() && (start..end).contains(&i.ip_rel_memory_address()))
        .map(Instruction::ip)
}

fn encode(instructions: &[Instruction], ip: u64, bitness: u32) -> Result<Vec<u8>> {
    if instructions.is_empty() {
        return Ok(Vec::new());
    }
    let block = InstructionBlock::new(instructions, ip);
    let result = BlockEncoder::encode(bitness, block, BlockEncoderOptions::NONE)
        .with_context(|| format!("iced-x86 BlockEncoder failed ({bitness}-bit)"))?;
    Ok(result.code_buffer)
}

/// Re-encode the instructions in `bytes` (originally at `orig_ip`) so that they can run
/// at `new_ip`. `bitness` is 64 or 32.
///
/// Relative branches and RIP-relative operands are rebased by iced-x86's block encoder.
/// `policy` decides what happens to a `call`; see [`CallPolicy`]. The returned code does
/// **not** end with a jump back to the original code. The caller appends that. (After a
/// rewritten trailing call that jump is unreachable but harmless.)
pub fn relocate_displaced(
    bytes: &[u8],
    orig_ip: u64,
    new_ip: u64,
    bitness: u32,
    policy: CallPolicy,
) -> Result<Vec<u8>> {
    let instructions = decode_window(bytes, orig_ip, bitness)?;
    if let Some(at) = names_its_own_window(&instructions, orig_ip, orig_ip + bytes.len() as u64) {
        bail!(
            "the instruction at 0x{at:x} takes the address of a place in the displaced window \
             at 0x{orig_ip:x} itself: moved, it would mean the copy and not the program's code"
        );
    }

    let Some(call_index) = instructions
        .iter()
        .position(|i| i.mnemonic() == Mnemonic::Call)
    else {
        return encode(&instructions, new_ip, bitness);
    };

    let call = &instructions[call_index];
    if policy == CallPolicy::Reject {
        bail!(
            "the displaced window at 0x{orig_ip:x} contains a call at 0x{:x}, which cannot be \
             relocated here because code must run after it; choose a different target address",
            call.ip()
        );
    }
    if call_index + 1 != instructions.len() {
        bail!(
            "the displaced window at 0x{orig_ip:x} contains a call at 0x{:x} that is not its last \
             instruction, so it cannot be relocated; choose a different target address",
            call.ip()
        );
    }
    relocate_with_trailing_call(&instructions[..call_index], call, new_ip, bitness)
}

fn relocate_with_trailing_call(
    before_call: &[Instruction],
    call: &Instruction,
    new_ip: u64,
    bitness: u32,
) -> Result<Vec<u8>> {
    if goes_by_the_word_it_pushes(call) {
        bail!(
            "cannot relocate the call at 0x{:x}: its target is the stack pointer or stands in \
             the word below it, which the moved call would have written over before it \
             reads it",
            call.ip()
        );
    }
    let jump_code = match call.code() {
        Code::Call_rel32_64 => Code::Jmp_rel32_64,
        Code::Call_rm64 => Code::Jmp_rm64,
        Code::Call_rel32_32 => Code::Jmp_rel32_32,
        Code::Call_rm32 => Code::Jmp_rm32,
        other => bail!(
            "cannot relocate the call at 0x{:x} ({other:?}): only near calls are supported",
            call.ip()
        ),
    };

    let mut code = encode(before_call, new_ip, bitness)?;

    // call .L   (E8 00 00 00 00): pushes the address of the next instruction.
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
    let label = new_ip + code.len() as u64;

    // add [sp], orig_ret - .L: the pushed word becomes the original return address.
    let original_return = call.next_ip();
    let delta = crate::addr::rel32(label, original_return)
        .context("the original return address is more than 2 GiB from the trampoline")?;
    let (sp, add_code, word) = if bitness == 64 {
        (Register::RSP, Code::Add_rm64_imm32, 8u64)
    } else {
        (Register::ESP, Code::Add_rm32_imm32, 4u64)
    };
    let fixup = Instruction::with2(add_code, MemoryOperand::with_base(sp), delta)
        .context("cannot build the return-address fix-up instruction")?;

    // jmp <the call's target>
    let mut jump = *call;
    jump.set_code(jump_code);
    // The `call .L` above moved the stack pointer down one word, so an operand addressed
    // relative to the stack pointer must be moved up by the same amount.
    if jump.op0_kind() == OpKind::Memory
        && matches!(jump.memory_base(), Register::RSP | Register::ESP)
    {
        jump.set_memory_displacement64(jump.memory_displacement64().wrapping_add(word));
        // iced's displacement-size code for a 32-bit displacement is 8 with 64-bit
        // addressing (it is sign-extended to 64 bits) and 4 with 32-bit addressing.
        jump.set_memory_displ_size(if jump.memory_base() == Register::RSP {
            8
        } else {
            4
        });
    }

    code.extend(encode(&[fixup, jump], label, bitness)?);
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIG: u64 = 0x40_1000;
    const NEW: u64 = 0x60_0000;

    fn decode(code: &[u8], ip: u64, bitness: u32) -> Vec<Instruction> {
        let mut decoder = Decoder::with_ip(bitness, code, ip, DecoderOptions::NONE);
        let mut out = Vec::new();
        while decoder.can_decode() {
            let i = decoder.decode();
            assert!(!i.is_invalid(), "relocated code does not decode");
            out.push(i);
        }
        out
    }

    /// The `call` (E8 rel32) at `at` in a hand-assembled window targeting `target`.
    fn call_rel32(at: u64, target: u64) -> [u8; 5] {
        let rel = (target as i64 - (at as i64 + 5)) as i32;
        let mut b = [0xE8, 0, 0, 0, 0];
        b[1..].copy_from_slice(&rel.to_le_bytes());
        b
    }

    /// Returns true if `instr` is the `call .L` that merely pushes the next address.
    fn is_push_next_ip(instr: &Instruction) -> bool {
        instr.mnemonic() == Mnemonic::Call && instr.near_branch_target() == instr.next_ip()
    }

    #[test]
    fn call_free_windows_are_encoded_exactly_as_before() {
        // push rbp; mov rbp, rsp; sub rsp, 16; lea rax, [rip+0x100]
        let bytes = [
            0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x10, 0x48, 0x8D, 0x05, 0x00, 0x01, 0x00,
            0x00,
        ];
        let got = relocate_displaced(&bytes, ORIG, NEW, 64, CallPolicy::Transform).unwrap();

        let instrs = decode(&bytes, ORIG, 64);
        let block = InstructionBlock::new(&instrs, NEW);
        let reference = BlockEncoder::encode(64, block, BlockEncoderOptions::NONE)
            .unwrap()
            .code_buffer;
        assert_eq!(got, reference);

        // The RIP-relative operand still points at the same absolute address.
        let relocated = decode(&got, NEW, 64);
        let lea = relocated.last().unwrap();
        assert_eq!(lea.ip_rel_memory_address(), ORIG + 8 + 7 + 0x100);
    }

    #[test]
    fn trailing_direct_call_returns_into_the_original_code() {
        // mov edi, 1 ; call 0x401200
        let mut bytes = vec![0xBF, 0x01, 0x00, 0x00, 0x00];
        bytes.extend_from_slice(&call_rel32(ORIG + 5, 0x40_1200));
        let original_return = ORIG + bytes.len() as u64;

        let code = relocate_displaced(&bytes, ORIG, NEW, 64, CallPolicy::Transform).unwrap();
        let instrs = decode(&code, NEW, 64);

        assert_eq!(instrs[0].mnemonic(), Mnemonic::Mov);
        assert!(
            is_push_next_ip(&instrs[1]),
            "expected `call .L`: {instrs:?}"
        );
        let add = &instrs[2];
        assert_eq!(add.mnemonic(), Mnemonic::Add);
        assert_eq!(add.memory_base(), Register::RSP);
        let jmp = &instrs[3];
        assert_eq!(jmp.mnemonic(), Mnemonic::Jmp);
        assert_eq!(jmp.near_branch_target(), 0x40_1200);
        assert_eq!(instrs.len(), 4);

        // The word the `call .L` pushes is the address of the `add`; after the add it
        // must be the original return address.
        let pushed = add.ip();
        assert_eq!(
            pushed as i64 + add.immediate32to64() as i64,
            original_return as i64
        );
        // And no real call remains.
        assert_eq!(
            instrs
                .iter()
                .filter(|i| i.mnemonic() == Mnemonic::Call && !is_push_next_ip(i))
                .count(),
            0
        );
    }

    #[test]
    fn trailing_register_call_becomes_register_jump() {
        // call rax
        let code = relocate_displaced(&[0xFF, 0xD0], ORIG, NEW, 64, CallPolicy::Transform).unwrap();
        let instrs = decode(&code, NEW, 64);
        assert!(is_push_next_ip(&instrs[0]));
        assert_eq!(instrs[1].mnemonic(), Mnemonic::Add);
        assert_eq!(instrs[2].mnemonic(), Mnemonic::Jmp);
        assert_eq!(instrs[2].op0_register(), Register::RAX);
    }

    #[test]
    fn stack_relative_call_operand_is_adjusted_for_the_pushed_word() {
        // call qword ptr [rsp+8]
        let code = relocate_displaced(
            &[0xFF, 0x54, 0x24, 0x08],
            ORIG,
            NEW,
            64,
            CallPolicy::Transform,
        )
        .unwrap();
        let instrs = decode(&code, NEW, 64);
        let jmp = instrs.last().unwrap();
        assert_eq!(jmp.mnemonic(), Mnemonic::Jmp);
        assert_eq!(jmp.memory_base(), Register::RSP);
        assert_eq!(jmp.memory_displacement64(), 0x10);
    }

    #[test]
    fn rip_relative_call_target_is_preserved_when_moved() {
        // call qword ptr [rip+0x200]  (6 bytes)
        let bytes = [0xFF, 0x15, 0x00, 0x02, 0x00, 0x00];
        let slot = ORIG + 6 + 0x200;
        let code = relocate_displaced(&bytes, ORIG, NEW, 64, CallPolicy::Transform).unwrap();
        let instrs = decode(&code, NEW, 64);
        let jmp = instrs.last().unwrap();
        assert_eq!(jmp.mnemonic(), Mnemonic::Jmp);
        assert_eq!(jmp.memory_base(), Register::RIP);
        assert_eq!(jmp.ip_rel_memory_address(), slot);
    }

    #[test]
    fn instructions_before_the_call_are_kept() {
        // xor eax, eax ; call rbx
        let code = relocate_displaced(
            &[0x31, 0xC0, 0xFF, 0xD3],
            ORIG,
            NEW,
            64,
            CallPolicy::Transform,
        )
        .unwrap();
        let instrs = decode(&code, NEW, 64);
        assert_eq!(instrs[0].mnemonic(), Mnemonic::Xor);
        assert!(is_push_next_ip(&instrs[1]));
        assert_eq!(instrs[3].op0_register(), Register::RBX);
    }

    /// The addresses come from the headers of the input. Code that claims to be in the
    /// upper half of the address space is more than an `i64` away from a trampoline in
    /// the lower half: the distance used to be subtracted without a check.
    #[test]
    fn a_call_at_the_other_end_of_the_address_space_is_an_error() {
        const FAR: u64 = 0x8000_0000_0000_1000;
        let mut bytes = vec![0xBF, 0x01, 0x00, 0x00, 0x00];
        bytes.extend_from_slice(&call_rel32(FAR + 5, FAR + 0x200));
        for (from, to) in [(FAR, NEW), (ORIG, FAR), (FAR, 0), (0, u64::MAX - 0x100)] {
            let err = relocate_displaced(&bytes, from, to, 64, CallPolicy::Transform)
                .expect_err("no displacement spans that");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("2 GiB") || msg.contains("cannot span"),
                "{from:#x} -> {to:#x}: {msg}"
            );
        }
    }

    /// An instruction that takes the address of a place in its own window cannot be moved
    /// with it: what the block encoder makes of it means the copy.
    #[test]
    fn a_window_that_takes_its_own_address_is_not_moved() {
        // lea rax, [rip - 7]: the address of the lea itself.
        let itself = [0x48, 0x8D, 0x05, 0xF9, 0xFF, 0xFF, 0xFF];
        // push rbp ; lea rax, [rip - 8]: the address of the push.
        let its_start = [0x55, 0x48, 0x8D, 0x05, 0xF8, 0xFF, 0xFF, 0xFF];
        for bytes in [&itself[..], &its_start[..]] {
            // This is what would happen: the operand follows the instruction to the copy.
            let moved = encode(&decode_window(bytes, ORIG, 64).unwrap(), NEW, 64).unwrap();
            let lea = decode_window(&moved, NEW, 64).unwrap().pop().unwrap();
            assert_eq!(lea.ip_rel_memory_address(), NEW, "the copy, not {ORIG:#x}");

            let err = relocate_displaced(bytes, ORIG, NEW, 64, CallPolicy::Transform)
                .expect_err("the program means its own code");
            assert!(
                format!("{err:#}").contains("takes the address of a place in the displaced window"),
                "{err:#}"
            );
        }
        // The address of something else, however near, is the same wherever it is taken:
        // one byte in front of the window, and the byte behind it.
        for bytes in [
            [0x48, 0x8D, 0x05, 0xF8, 0xFF, 0xFF, 0xFF], // lea rax, [rip - 8]
            [0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00], // lea rax, [rip + 0]
        ] {
            let target = decode_window(&bytes, ORIG, 64).unwrap()[0].ip_rel_memory_address();
            let moved = relocate_displaced(&bytes, ORIG, NEW, 64, CallPolicy::Transform).unwrap();
            let lea = decode_window(&moved, NEW, 64).unwrap().pop().unwrap();
            assert_eq!(lea.ip_rel_memory_address(), target);
        }
    }

    #[test]
    fn a_call_that_is_not_last_is_rejected() {
        // call rax ; nop ; nop ; nop
        let bytes = [0xFF, 0xD0, 0x90, 0x90, 0x90];
        assert_eq!(classify_window(&bytes, 64), CallShape::Unsupported);
        let err = relocate_displaced(&bytes, ORIG, NEW, 64, CallPolicy::Transform).unwrap_err();
        assert!(
            err.to_string().contains("not its last instruction"),
            "{err}"
        );
    }

    #[test]
    fn post_policy_rejects_any_call() {
        let bytes = call_rel32(ORIG, 0x40_1200);
        assert_eq!(classify_window(&bytes, 64), CallShape::TrailingCall);
        let err = relocate_displaced(&bytes, ORIG, NEW, 64, CallPolicy::Reject).unwrap_err();
        assert!(err.to_string().contains("contains a call"), "{err}");
    }

    /// A call whose target is the stack pointer, or stands in the word that the call
    /// itself pushes, cannot be turned into a push and a jump: the push comes first then,
    /// and `call rsp` jumped eight bytes below where the program meant, `call [rsp - 8]`
    /// to its own return address.
    #[test]
    fn a_call_through_the_word_it_pushes_is_not_moved() {
        let refused: [(&[u8], u32); 9] = [
            (&[0xFF, 0xD4], 64),                               // call rsp
            (&[0xFF, 0x54, 0x24, 0xF8], 64),                   // call [rsp-8]
            (&[0xFF, 0x54, 0x24, 0xFF], 64),                   // call [rsp-1]
            (&[0xFF, 0x54, 0x24, 0xF1], 64),                   // call [rsp-15]
            (&[0xFF, 0x94, 0x24, 0xF8, 0xFF, 0xFF, 0xFF], 64), // call [rsp-8], long form
            (&[0xFF, 0xD4], 32),                               // call esp
            (&[0xFF, 0x54, 0x24, 0xFC], 32),                   // call [esp-4]
            (&[0xFF, 0x54, 0x24, 0xF9], 32),                   // call [esp-7]
            (&[0x67, 0xFF, 0x54, 0x24, 0xF8], 64),             // call [esp-8]
        ];
        for (bytes, bitness) in refused {
            assert_eq!(
                classify_window(bytes, bitness),
                CallShape::Unsupported,
                "{bytes:02x?} ({bitness}-bit)"
            );
            let err = relocate_displaced(bytes, ORIG, NEW, bitness, CallPolicy::Transform)
                .expect_err("the target would be read after the push");
            assert!(
                format!("{err:#}").contains("stack pointer"),
                "{bytes:02x?}: {err:#}"
            );
        }
        // A word at the stack pointer or above it, one that is wholly below the word that
        // is pushed, and another register are moved as before.
        let moved: [(&[u8], u32); 7] = [
            (&[0xFF, 0x14, 0x24], 64),       // call [rsp]
            (&[0xFF, 0x54, 0x24, 0x08], 64), // call [rsp+8]
            (&[0xFF, 0x54, 0x24, 0xF0], 64), // call [rsp-16]
            (&[0xFF, 0x14, 0x24], 32),       // call [esp]
            (&[0xFF, 0x54, 0x24, 0xF8], 32), // call [esp-8]
            (&[0xFF, 0xD5], 64),             // call rbp
            (&[0xFF, 0x54, 0xC4, 0xF8], 64), // call [rsp+rax*8-8]
        ];
        for (bytes, bitness) in moved {
            assert_eq!(
                classify_window(bytes, bitness),
                CallShape::TrailingCall,
                "{bytes:02x?} ({bitness}-bit)"
            );
            relocate_displaced(bytes, ORIG, NEW, bitness, CallPolicy::Transform)
                .unwrap_or_else(|e| panic!("{bytes:02x?} ({bitness}-bit): {e:#}"));
        }
    }

    #[test]
    fn far_calls_are_unsupported() {
        // call far [rax]
        let bytes = [0xFF, 0x18];
        assert_eq!(classify_window(&bytes, 64), CallShape::Unsupported);
        assert!(relocate_displaced(&bytes, ORIG, NEW, 64, CallPolicy::Transform).is_err());
    }

    #[test]
    fn classification_of_ordinary_windows() {
        assert_eq!(classify_window(&[0x90; 5], 64), CallShape::NoCall);
        assert_eq!(
            classify_window(&call_rel32(ORIG, ORIG + 0x40), 64),
            CallShape::TrailingCall
        );
        // syscall is not a call for our purposes
        assert_eq!(classify_window(&[0x0F, 0x05], 64), CallShape::NoCall);
    }

    #[test]
    fn undecodable_bytes_are_an_error_not_a_silent_truncation() {
        // A valid instruction followed by a lone REX prefix at the end of the window.
        let err = relocate_displaced(&[0x90, 0x48], ORIG, NEW, 64, CallPolicy::Transform);
        assert!(err.is_err());
        assert!(relocate_displaced(&[], ORIG, NEW, 64, CallPolicy::Transform).is_err());
    }

    #[test]
    fn thirty_two_bit_trailing_call_uses_esp_and_a_word_of_four() {
        // call dword ptr [esp+4]  (FF 54 24 04)
        let code = relocate_displaced(
            &[0xFF, 0x54, 0x24, 0x04],
            ORIG,
            NEW,
            32,
            CallPolicy::Transform,
        )
        .unwrap();
        let instrs = decode(&code, NEW, 32);
        assert!(is_push_next_ip(&instrs[0]));
        let add = &instrs[1];
        assert_eq!(add.mnemonic(), Mnemonic::Add);
        assert_eq!(add.memory_base(), Register::ESP);
        let jmp = &instrs[2];
        assert_eq!(jmp.mnemonic(), Mnemonic::Jmp);
        assert_eq!(jmp.memory_base(), Register::ESP);
        assert_eq!(jmp.memory_displacement64(), 8);
        assert_eq!(
            add.ip() as i64 + add.immediate32to64() as i64,
            (ORIG + 4) as i64
        );
    }
}
