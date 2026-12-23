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
fn fields<const E: usize>(word: u64, scale: v128) -> v128 {
    let x = u64x2_splat(word);
    let pairs = match E {
        2 => u16x8_splat(word as u16),
        3 => i8x16_shuffle::<0, 1, 0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 1, 2>(x, x),
        4 => i16x8_shuffle::<0, 0, 0, 0, 1, 1, 1, 1>(x, x),
        5 => i8x16_shuffle::<0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5>(x, x),
        6 => i8x16_shuffle::<0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6>(x, x),
        7 => i8x16_shuffle::<0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7>(x, x),
        8 => return u16x8_extend_low_u8x16(x),
        _ => unreachable!(),
    };
    u16x8_shr(i16x8_mul(pairs, scale), 16 - E as u32)
}

fn expand<T: Word, const E: usize, const SCAN: bool>(
    bitmap: &[u8],
    upper: &[u8],
    output: &mut [T],
    previous: u64,
    base: u32,
) -> Option<u64> {
    let mut carry = u16x8_splat(previous as u16);
    assert_eq!(T::BITS, 16);
    assert_eq!(output.len(), 128);
    assert_eq!(bitmap.len(), 16);
    // Hide the powers of two once per block. Otherwise LLVM turns
    // i16x8.mul into eight scalar shifts with lane extracts and inserts.
    // For field i the exponent is 16 - (i + 1) * E plus the bit
    // offset of the selected byte pair within the packed word.
    let scale = if E == 8 {
        u16x8_splat(0) // Byte-aligned fields need no scaling.
    } else {
        core::hint::black_box(match E {
            2 => u16x8(16384, 4096, 1024, 256, 64, 16, 4, 1),
            3 => u16x8(8192, 1024, 128, 16, 512, 64, 8, 1),
            4 => u16x8(4096, 256, 16, 1, 4096, 256, 16, 1),
            5 => u16x8(2048, 64, 512, 16, 128, 1024, 32, 256),
            6 => u16x8(1024, 16, 64, 256, 1024, 16, 64, 256),
            7 => u16x8(512, 4, 8, 16, 32, 64, 128, 256),
            _ => unreachable!(),
        })
    };
    let last = upper.len() - if E >= 4 { 8 } else { 4 };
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
            // Eight fields plus up to seven leading bits fit in 32 bits for
            // E <= 3 and 64 bits for E <= 7. E = 8 is always byte-aligned.
            // Clamp at the end. Only empty masks can shift by a full word.
            let start = (bit / 8).min(last);
            let shift = (bit - start * 8) as u32;
            let word = if E >= 4 {
                u64::from_le_bytes(upper[start..start + 8].try_into().unwrap()).wrapping_shr(shift)
            } else {
                u32::from_le_bytes(upper[start..start + 4].try_into().unwrap()).wrapping_shr(shift)
                    as u64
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
            let merged = if base == 0 {
                values
            } else {
                v128_or(load(group), i16x8_shl(values, base))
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
    if b > 6 || !(2..=8).contains(&block.e) {
        return Ok(None);
    }
    if b != 0 {
        super::packing::unpack_portable(block.low, b, layout, output)?;
    }
    Ok(expand_bitmap::<T, SCAN>(block, b, output, previous))
}

#[inline]
pub(super) fn expand_bitmap<T: Word, const SCAN: bool>(
    block: &super::BitmapBlock<'_>,
    b: u8,
    output: &mut [T],
    previous: u64,
) -> Option<u64> {
    let window = if block.e >= 4 { 8 } else { 4 };
    if block.upper.len() < window {
        return None;
    }
    // Specialize field extraction by exception width. The low plane only
    // needs a uniform shift, so share each kernel across base widths.
    macro_rules! widths {
        ($($e:literal),*) => {
            match block.e {
                $($e => expand::<T, $e, SCAN>(block.bitmap, block.upper, output, previous, b.into()),)*
                _ => return None,
            }
        };
    }
    widths!(2, 3, 4, 5, 6, 7, 8)
}

// One vector of literals with at most one two-byte value. Any other
// shape or suspect byte goes through the regular parser for exact errors.
pub(in crate::codec::vp4) fn sparse<'a, T: Word>(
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
