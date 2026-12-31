//! Bounded SIMD128 decoding for short literal runs.
use super::Word;
use crate::codec::wasm::{load, store};
use core::arch::wasm32::*;

// One vector of literals with at most one two-byte value. Any other
// shape or suspect byte goes through the regular parser for exact errors.
pub(super) fn sparse<'a, T: Word>(
    input: &'a [u8],
    count: usize,
    k: usize,
    high: &mut [T; 128],
) -> Option<(&'a [u8], usize)> {
    if !(8..=15).contains(&k) || input.len() < 18 {
        return None;
    }
    assert_eq!(T::BITS, 16);
    let bytes = load(&input[2..18]);
    // Wrapping subtraction maps both zero and 177..=255 outside 0..176.
    let bad = u8x16_bitmask(u8x16_ge(u8x16_sub(bytes, u8x16_splat(1)), u8x16_splat(176))) as u32;
    let mask = (1u32 << k) - 1;
    let first = (bad & mask).trailing_zeros() as usize;
    let mut compact = bytes;
    let mut extra = 0;
    let mut value = 0;
    if first < k {
        let lead = input[2 + first];
        // The k+1 encoded bytes must all be nonzero literals except
        // this lead and its unrestricted payload (even 0 or 255).
        if !(177..=240).contains(&lead) || bad & ((mask << 1) | 1) & !(3 << first) != 0 {
            return None;
        }
        extra = 1;
        value = 177 + ((u16::from(lead) - 177) << 8) + u16::from(input[3 + first]);
        let lanes = u8x16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        // Subtracting a true (0xff) mask skips the payload after
        // the lead. Patch the widened lead below.
        compact = i8x16_swizzle(
            bytes,
            u8x16_sub(lanes, u8x16_gt(lanes, u8x16_splat(first as u8))),
        );
    }
    let offset = 2 + k + extra;
    let end = offset + k;
    let positions = input.get(offset..end)?;
    let pos = load(&input[end - 16..end]);
    let prior = i8x16_shuffle::<0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>(pos, pos);
    // Only the last k-1 comparisons are between positions. Strict
    // order makes the last position an upper bound for every lane.
    if (u8x16_bitmask(u8x16_le(pos, prior)) >> (17 - k)) != 0
        || usize::from(input[end - 1]) >= count
    {
        return None;
    }
    store(&mut high[..8], u16x8_extend_low_u8x16(compact));
    store(&mut high[8..16], u16x8_extend_high_u8x16(compact));
    if extra != 0 {
        high[first] = T::from_u64(value.into());
    }
    Some((positions, end))
}
