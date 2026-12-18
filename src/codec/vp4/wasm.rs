//! SIMD128 reconstruction of eight wrapping u16 values per vector.
use super::{bitmap::EXPAND, Word};
use crate::codec::wasm::{load, store};
use core::arch::wasm32::*;

#[inline]
fn prefix(x: v128, carry: v128) -> v128 {
    let zero = u16x8_splat(0);
    let sign = i16x8_sub(zero, v128_and(x, u16x8_splat(1)));
    let d = v128_xor(u16x8_shr(x, 1), sign);
    let pairs = i16x8_add(d, i16x8_shuffle::<7, 8, 9, 10, 11, 12, 13, 14>(zero, d));
    let fours = i16x8_add(
        pairs,
        i16x8_shuffle::<6, 7, 8, 9, 10, 11, 12, 13>(zero, pairs),
    );
    let sums = i16x8_add(
        fours,
        i16x8_shuffle::<4, 5, 6, 7, 8, 9, 10, 11>(zero, fours),
    );
    i16x8_add(sums, carry)
}

pub(super) fn zigzag<T: Word>(values: &mut [T], previous: u64) -> u64 {
    assert_eq!(T::BITS, 16);
    let mut carry = u16x8_splat(previous as u16);
    let (groups, tail) = values.as_chunks_mut::<8>();
    for group in groups {
        let sums = prefix(load(group), carry);
        store(group, sums);
        carry = i16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(sums, sums);
    }
    super::zigzag_scalar(tail, u16x8_extract_lane::<7>(carry).into())
}

// Duplicate the byte pair covering each field, multiply by a power of
// two to align its top bit at bit 15, then discard the bits below it.
#[inline]
fn fields<const E: usize>(word: u32, scale: v128) -> v128 {
    let x = u32x4_splat(word);
    let pairs = match E {
        2 => u16x8_splat(word as u16),
        3 => i8x16_shuffle::<0, 1, 0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 1, 2>(x, x),
        4 => i16x8_shuffle::<0, 0, 0, 0, 1, 1, 1, 1>(x, x),
        _ => unreachable!(),
    };
    u16x8_shr(i16x8_mul(pairs, scale), 16 - E as u32)
}

fn expand<T: Word, const E: usize, const B: u32, const SCAN: bool>(
    bitmap: &[u8],
    upper: &[u8],
    output: &mut [T],
    previous: u64,
) -> Option<u64> {
    let mut carry = u16x8_splat(previous as u16);
    assert_eq!(T::BITS, 16);
    assert_eq!(output.len(), bitmap.len() * 8);
    assert!(bitmap.len().is_multiple_of(2));
    // Hide the powers of two once per block. Otherwise LLVM turns
    // i16x8.mul into eight scalar shifts with lane extracts and inserts.
    // For field i the exponent is 16 - (i + 1) * E plus the bit
    // offset of the selected byte pair within the packed word.
    let scale = core::hint::black_box(match E {
        2 => u16x8(16384, 4096, 1024, 256, 64, 16, 4, 1),
        3 => u16x8(8192, 1024, 128, 16, 512, 64, 8, 1),
        4 => u16x8(4096, 256, 16, 1, 4096, 256, 16, 1),
        _ => unreachable!(),
    });
    let last = upper.len() - if E == 4 { 8 } else { 4 };
    let mut bit = 0usize;
    let mut invalid = u16x8_splat(0);
    // Group two masks so LLVM unrolls the inner loop without duplicating
    // all sixteen scans.
    for (masks, groups) in bitmap
        .as_chunks::<2>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<16>().0)
    {
        for (&mask, group) in masks.iter().zip(groups.as_chunks_mut::<8>().0) {
            // Clamp the final window to the exact end. Eight fields span at
            // most 32 bits. A trailing empty group can shift by 64 and uses
            // none of the resulting fields.
            let start = (bit / 8).min(last);
            let shift = (bit - start * 8) as u32;
            let word = if E == 4 {
                u64::from_le_bytes(upper[start..start + 8].try_into().unwrap()).wrapping_shr(shift)
                    as u32
            } else {
                u32::from_le_bytes(upper[start..start + 4].try_into().unwrap()).wrapping_shr(shift)
            };
            bit += mask.count_ones() as usize * E;
            let indices = load(&EXPAND[mask as usize]);
            let values = i8x16_swizzle(fields::<E>(word, scale), indices);
            // Only absent lanes have all index bits set. Any zero in a
            // marked lane leaves at least one bit after AND-NOT.
            invalid = v128_or(
                invalid,
                v128_andnot(i16x8_eq(values, u16x8_splat(0)), indices),
            );
            let merged = if B == 0 {
                values
            } else {
                v128_or(load(group), i16x8_shl(values, B))
            };
            if SCAN {
                let sums = prefix(merged, carry);
                carry = i16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(sums, sums);
                store(group, sums);
            } else {
                store(group, merged);
            }
        }
    }
    (!v128_any_true(invalid)).then(|| u16x8_extract_lane::<7>(carry).into())
}

// A rejected upper requires replay through the regular decoder. Unpacking
// the low parts again resets every speculative store before merge_small
// restores the exact partial output up to the first zero upper.
#[inline]
pub(super) fn bitmap<T: Word, const SCAN: bool>(
    block: &super::bitmap::BitmapBlock<'_>,
    b: u8,
    layout: super::Layout,
    output: &mut [T],
    previous: u64,
) -> super::Result<Option<u64>> {
    if b == 0 {
        return Ok(expand_upper::<T, SCAN>(block, output, previous));
    }
    let map = block.bitmap;
    let high = block.upper;
    if high.len() < 4 || !matches!((b, block.e), (1, 2..=3) | (2, 2)) {
        return Ok(None);
    }
    super::packing::unpack_portable(block.low, b, layout, output)?;
    Ok(match (b, block.e) {
        (1, 2) => expand::<T, 2, 1, SCAN>(map, high, output, previous),
        (1, 3) => expand::<T, 3, 1, SCAN>(map, high, output, previous),
        (2, 2) => expand::<T, 2, 2, SCAN>(map, high, output, previous),
        _ => None,
    })
}

#[inline]
fn expand_upper<T: Word, const SCAN: bool>(
    block: &super::bitmap::BitmapBlock<'_>,
    output: &mut [T],
    previous: u64,
) -> Option<u64> {
    let map = block.bitmap;
    let high = block.upper;
    match block.e {
        2 if high.len() >= 4 => expand::<T, 2, 0, SCAN>(map, high, output, previous),
        3 if high.len() >= 4 => expand::<T, 3, 0, SCAN>(map, high, output, previous),
        4 if high.len() >= 8 => expand::<T, 4, 0, SCAN>(map, high, output, previous),
        _ => None,
    }
}

// A full LUT slot has one initial value and 63 deltas. Its eight bitmap
// bytes expand to 64 lanes, with unused bits checked by parse_bitmap.
pub(super) fn delta8<T: Word>(
    input: &[u8],
    output: &mut [T],
    mut previous: u64,
) -> super::FusedResult {
    let block = super::bitmap::parse_bitmap::<u64>(input, 8, output.len()).ok()?;
    if block.bitmap.len() != 8 {
        return None;
    }
    // Expand just the upper bits. On an invalid patch, leave the output
    // untouched for the ordinary decoder to report its exact partial result.
    let mut high = [0u16; 64];
    expand_upper::<_, false>(&block, &mut high, 0)?;
    for ((dst, &lo), &hi) in output.iter_mut().zip(block.low).zip(&high) {
        previous = previous.wrapping_add(u64::from(lo) | (u64::from(hi) << 8));
        *dst = T::from_u64(previous);
    }
    Some(Ok((block.consumed, previous)))
}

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
