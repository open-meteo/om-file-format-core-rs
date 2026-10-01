//! Bounded dense bitmap expansion. Optional instructions are selected per stream.
use crate::codec::{Error, Result, Word};
use core::arch::x86_64::*;

// Each nibble describes four output positions. Compact upper words are expanded
// in ascending position order; unmarked lanes use pshufb's zero selector.
const fn expansion_tables() -> ([[u8; 16]; 16], [u8; 16]) {
    let mut shuffles = [[0x80; 16]; 16];
    let mut counts = [0; 16];
    let mut nibble = 0;
    while nibble < 16 {
        let mut lane = 0;
        while lane < 4 {
            if nibble & (1 << lane) != 0 {
                let mut byte = 0;
                while byte < 4 {
                    shuffles[nibble][lane * 4 + byte] = counts[nibble] * 4 + byte as u8;
                    byte += 1;
                }
                counts[nibble] += 1;
            }
            lane += 1;
        }
        nibble += 1;
    }
    (shuffles, counts)
}

const EXPANSION: ([[u8; 16]; 16], [u8; 16]) = expansion_tables();

// Only the AVX2-checked block-decoder selector exposes this entry. The decoder
// validates bitmap padding and the exact upper span before writing low parts.
pub(super) fn merge_u32<T: Word, const E: usize>(
    bitmap: &[u8],
    upper: &[u8],
    b: u8,
    output: &mut [T],
) -> Result<()> {
    assert_eq!(T::BITS, 32);
    assert!(matches!(E, 2 | 3));
    assert!(usize::from(b) + E <= 32);
    assert_eq!(output.len(), 128);
    let bitmap: &[u8; 16] = bitmap.try_into().expect("full-block bitmap");
    // SAFETY: Word is sealed; its sole 32-bit implementation is u32. Output is
    // initialized and exclusively borrowed for exactly 128 values. The checked
    // selector guarantees AVX2. Each input load checks its complete byte span;
    // each four-lane access is inside one of the 32 disjoint output rows.
    unsafe { merge::<E>(bitmap, upper, b, output.as_mut_ptr().cast::<u32>()) }
}

#[target_feature(enable = "avx2")]
unsafe fn merge<const E: usize>(
    bitmap: &[u8; 16],
    upper: &[u8],
    b: u8,
    output: *mut u32,
) -> Result<()> {
    let mut ordinal = 0;
    let shifts = _mm_setr_epi32(0, E as i32, (2 * E) as i32, (3 * E) as i32);
    let mask = _mm_set1_epi32((1 << E) - 1);
    let low_shift = _mm_cvtsi32_si128(i32::from(b));
    // Share the row arithmetic, but expose each byte's two fixed nibble
    // positions so extraction and loop control need not repeat per row.
    macro_rules! merge_row {
        ($nibble:expr, $row:expr) => {{
            let nibble = $nibble;
            let row = $row;
            if nibble != 0 {
                let bit = ordinal * E;
                let start = bit / 8;
                let bytes = &upper[start..];
                let packed = if bytes.len() >= 4 {
                    // SAFETY: the checked byte span has at least four initialized bytes;
                    // read_unaligned adds no alignment requirement to wire storage.
                    unsafe { bytes.as_ptr().cast::<u32>().read_unaligned() }.to_le()
                } else {
                    // Build the final <=3-byte word explicitly. Each arm reads only
                    // its exact span and leaves higher bits zero, without a memcpy call.
                    match bytes {
                        [a, b, c] => u32::from(*a) | (u32::from(*b) << 8) | (u32::from(*c) << 16),
                        [a, b] => u32::from(*a) | (u32::from(*b) << 8),
                        [a] => u32::from(*a),
                        [] => 0,
                        _ => unreachable!(),
                    }
                } >> (bit % 8);
                let compact =
                    _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(packed as i32), shifts), mask);
                // SAFETY: nibble is in 0..16 and every shuffle entry is exactly 16 bytes.
                let shuffle =
                    unsafe { _mm_loadu_si128(EXPANSION.0[usize::from(nibble)].as_ptr().cast()) };
                let expanded = _mm_shuffle_epi8(compact, shuffle);
                let zero_lanes = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                    expanded,
                    _mm_setzero_si128(),
                ))) as u8;
                if zero_lanes & nibble != 0 {
                    // Preserve scalar partial-error output: preceding rows are already
                    // patched; this row writes only the marked lanes before its first
                    // zero upper, in increasing position order.
                    let mut rank = 0;
                    for lane in 0..4 {
                        if nibble & (1 << lane) != 0 {
                            let value = (packed >> (rank * E)) & ((1 << E) - 1);
                            if value == 0 {
                                return Err(Error::InvalidEncoding);
                            }
                            // SAFETY: row < 32 and lane < 4 address one initialized,
                            // exclusively borrowed element in the 128-word output.
                            unsafe { *output.add(row * 4 + lane) |= value << b };
                            rank += 1;
                        }
                    }
                    unreachable!("a marked zero lane was detected");
                }
                // SAFETY: row < 32 covers exactly four initialized, exclusively borrowed
                // u32 outputs. Input and output slices cannot alias through safe callers.
                let low = unsafe { _mm_loadu_si128(output.add(row * 4).cast()) };
                let patched = _mm_or_si128(low, _mm_sll_epi32(expanded, low_shift));
                unsafe { _mm_storeu_si128(output.add(row * 4).cast(), patched) };
                ordinal += usize::from(EXPANSION.1[usize::from(nibble)]);
            }
        }};
    }
    for (byte_index, &byte) in bitmap.iter().enumerate() {
        merge_row!(byte & 15, byte_index * 2);
        merge_row!(byte >> 4, byte_index * 2 + 1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    fn compare<const E: usize>() {
        if crate::codec::backend::Avx2::detect().is_none() {
            return;
        }
        for bitmap_byte in 0..=255u8 {
            for prefix in 0..8usize {
                for b in [1u8, 16, (32 - E) as u8] {
                    let positions: Vec<usize> = (0..128)
                        .filter(|&position| {
                            if position < 8 {
                                position < prefix
                            } else if position < 16 {
                                bitmap_byte & (1 << (position - 8)) != 0
                            } else {
                                position % 2 == 0 || position == 127
                            }
                        })
                        .collect();
                    let mut bitmap = [0u8; 16];
                    for &position in &positions {
                        bitmap[position / 8] |= 1 << (position % 8);
                    }
                    // Zero each marked lane in the chosen bitmap byte, plus the
                    // final exception. None represents the valid control.
                    let bad_ordinals =
                        core::iter::once(None).chain(positions.iter().enumerate().filter_map(
                            |(ordinal, &position)| {
                                ((8..16).contains(&position) || position == 127)
                                    .then_some(Some(ordinal))
                            },
                        ));
                    for bad in bad_ordinals {
                        let mut encoded = vec![0xa5u8];
                        encoded.resize(1 + (positions.len() * E).div_ceil(8), 0);
                        for ordinal in 0..positions.len() {
                            let value = if bad == Some(ordinal) {
                                0
                            } else {
                                1 + ordinal % ((1 << E) - 1)
                            };
                            for bit in 0..E {
                                let wire_bit = ordinal * E + bit;
                                encoded[1 + wire_bit / 8] |=
                                    (((value >> bit) & 1) as u8) << (wire_bit % 8);
                            }
                        }
                        let mut scalar = [0xcafe_beefu32; 130];
                        for (i, value) in scalar[1..129].iter_mut().enumerate() {
                            *value = (i as u32).wrapping_mul(0x9e37_79b9) & (u32::MAX >> (32 - b));
                        }
                        let mut simd = scalar;
                        let expected = super::super::merge_small::<u32, E>(
                            &bitmap,
                            &encoded[1..],
                            b,
                            &mut scalar[1..129],
                        );
                        let actual = super::merge_u32::<u32, E>(
                            &bitmap,
                            &encoded[1..],
                            b,
                            &mut simd[1..129],
                        );
                        assert_eq!(
                            actual, expected,
                            "E={E}, bitmap={bitmap_byte}, prefix={prefix}, bad={bad:?}"
                        );
                        assert_eq!(
                            simd, scalar,
                            "E={E}, bitmap={bitmap_byte}, prefix={prefix}, bad={bad:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dense_expansion_matches_scalar_for_every_byte_alignment_and_bad_lane() {
        compare::<2>();
        compare::<3>();
    }
}
