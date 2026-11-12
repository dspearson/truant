//! Checked arithmetic for the 32-bit displacements in generated code.
//!
//! A `JMP rel32` or RIP-relative operand reaches +-2 GiB from the end of the instruction.
//! The rewriter puts its code in a new segment after the last existing one, so a binary
//! with a very large `.bss` or data segment can leave that segment further away than a
//! 32-bit displacement can span. Computing `(a as i64 - b as i64) as i32` then silently
//! truncates, and the rewritten program jumps to a wrong address while the rewrite itself
//! reports success. Everything here fails loudly instead.

use anyhow::{Result, bail};

/// How far the new segment may be from the code it patches. A rel32 reaches 2 GiB; the
/// margin leaves room for instruction lengths and data references inside the segment.
pub const MAX_REACH: u64 = 0x7fff_0000;

/// The highest address the rewrite will place a new segment at. Real programs live far below
/// this (user space is under 2^57 even with five-level paging); a header that claims more is
/// damaged, and sizes added to such a base could overflow.
pub const MAX_SEGMENT_VA: u64 = 1 << 62;

/// Refuse a new-segment base so high that the layout built on it cannot be computed.
pub fn check_segment_base(segment_va: u64, highest_va_end: u64) -> Result<()> {
    if segment_va > MAX_SEGMENT_VA {
        bail!(
            "the binary uses addresses up to 0x{highest_va_end:x}, which leaves no room to add \
             a segment after them"
        );
    }
    Ok(())
}

/// The displacement for an instruction that ends at `next_ip` and transfers to (or
/// addresses) `target`, as a signed 32-bit value.
pub fn rel32(next_ip: u64, target: u64) -> Result<i32> {
    let delta = i128::from(target) - i128::from(next_ip);
    match i32::try_from(delta) {
        Ok(d) => Ok(d),
        Err(_) => bail!(
            "a 32-bit displacement cannot span 0x{next_ip:x} to 0x{target:x} ({} GiB apart)",
            gib(delta.unsigned_abs() as u64)
        ),
    }
}

/// Check that every patched site in `code_lo..code_hi` can reach every address of the new
/// segment `segment_va..segment_end` (and back) with a 32-bit displacement.
pub fn check_reach(code_lo: u64, code_hi: u64, segment_va: u64, segment_end: u64) -> Result<()> {
    let farthest = segment_end
        .abs_diff(code_lo)
        .max(code_hi.abs_diff(segment_va));
    if farthest > MAX_REACH {
        bail!(
            "the code added by the rewrite (0x{segment_va:x}..0x{segment_end:x}) would be {} GiB \
             from the code it patches (0x{code_lo:x}..0x{code_hi:x}), but a 32-bit jump spans at \
             most 2 GiB. This usually means the binary has a very large .bss or data segment",
            gib(farthest)
        );
    }
    Ok(())
}

/// How far an AArch64 `b` or `bl` reaches in either direction: a signed 26-bit count of
/// 4-byte words.
pub const AARCH64_BRANCH_REACH: u64 = 128 << 20;

/// On AArch64 a patched instruction reaches its trampoline with a `b`. Refuse when the new
/// segment at `segment_va` starts further from the end of the code (`code_end`) than a `b`
/// reaches: not one block could be patched, and each would fail on its own without saying
/// what the matter is. Code that is only partly out of reach is left to the per-block check,
/// which skips the blocks that are too far.
pub fn check_aarch64_branch_reach(code_end: u64, segment_va: u64) -> Result<()> {
    let gap = segment_va.saturating_sub(code_end);
    if gap >= AARCH64_BRANCH_REACH {
        bail!(
            "the code added by the rewrite would start at 0x{segment_va:x}, {} MiB after the end \
             of the program's code (0x{code_end:x}), but an AArch64 branch spans at most \
             128 MiB. This usually means the binary has a very large .bss or data segment",
            gap >> 20
        );
    }
    Ok(())
}

fn gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1u64 << 30) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_segment_base_near_the_top_of_memory_is_refused() {
        assert!(check_segment_base(0x40_0000, 0x3f_f000).is_ok());
        assert!(check_segment_base(MAX_SEGMENT_VA, 0).is_ok());
        for highest in [MAX_SEGMENT_VA, u64::MAX - 0xfff, u64::MAX] {
            let err = check_segment_base(highest.saturating_add(0x1000), highest).unwrap_err();
            assert!(format!("{err:#}").contains("no room"), "{err:#}");
        }
    }

    #[test]
    fn rel32_is_signed_and_exact_at_the_limits() {
        assert_eq!(rel32(0x1000, 0x1010).unwrap(), 0x10);
        assert_eq!(rel32(0x1010, 0x1000).unwrap(), -0x10);
        assert_eq!(rel32(0, i32::MAX as u64).unwrap(), i32::MAX);
        assert_eq!(rel32(0x8000_0000, 0).unwrap(), i32::MIN);
        assert!(rel32(0, i32::MAX as u64 + 1).is_err());
        assert!(rel32(0x8000_0001, 0).is_err());
    }

    #[test]
    fn rel32_does_not_overflow_on_extreme_addresses() {
        assert!(rel32(u64::MAX, 0).is_err());
        assert!(rel32(0, u64::MAX).is_err());
        assert_eq!(rel32(u64::MAX, u64::MAX).unwrap(), 0);
    }

    #[test]
    fn aarch64_branch_reach_is_128_mib_from_the_end_of_the_code() {
        // 64 KiB short of the limit: left to the per-block check.
        check_aarch64_branch_reach(0x41_0000, 0x41_0000 + AARCH64_BRANCH_REACH - 0x1_0000).unwrap();
        // At the limit and beyond: no branch from the code can arrive.
        for gap in [AARCH64_BRANCH_REACH, 200 << 20, 3 << 30] {
            let err = check_aarch64_branch_reach(0x41_0000, 0x41_0000 + gap).unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("128 MiB") && msg.contains(".bss"), "{msg}");
            assert!(msg.contains(&format!("{} MiB after", gap >> 20)), "{msg}");
        }
        // A segment below the code end (never produced, but not an underflow).
        check_aarch64_branch_reach(0x4000_0000, 0x1000).unwrap();
    }

    #[test]
    fn reach_accepts_a_neighbouring_segment() {
        check_reach(0x40_1000, 0x50_0000, 0x60_0000, 0x70_0000).unwrap();
    }

    #[test]
    fn reach_rejects_a_segment_beyond_two_gib() {
        let err = check_reach(0x40_1000, 0x50_0000, 0xc040_0000, 0xc050_0000).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("GiB") && msg.contains("0xc0400000"), "{msg}");
    }

    #[test]
    fn reach_considers_code_far_below_the_segment() {
        // A hook in .init far below .text: the far end of the segment is what matters.
        assert!(check_reach(0x1000, 0x7000_0000, 0x7000_1000, 0x8000_2000).is_err());
        assert!(check_reach(0x1000, 0x7000_0000, 0x7000_1000, 0x7000_2000).is_ok());
    }
}
