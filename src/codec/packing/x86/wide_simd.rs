//! Shared AVX2 extraction for widths whose shifted values fit one u64.
use crate::codec::{
    x86::{load128, load256, store256},
    Word,
};
use core::arch::x86_64::*;

struct Plan {
    shuffle: [u8; 32],
    shifts: [u64; 4],
}

// Each 128-bit half contains a pair of values. Calculate their byte locations
// relative to the actual load bases, including clamped loads in the final group.
const fn plan(width: usize, first_bit: usize, low: usize, high: usize) -> Plan {
    let mut result = Plan {
        shuffle: [128; 32],
        shifts: [0; 4],
    };
    let mut lane = 0;
    while lane < 4 {
        let bit = first_bit + lane * width;
        let base = if lane < 2 { low } else { high };
        let offset = bit / 8 - base;
        let shift = bit % 8;
        assert!(shift + width <= 64);
        let bytes = (shift + width).div_ceil(8);
        assert!(offset + bytes <= 16);
        result.shifts[lane] = shift as u64;
        let mut byte = 0;
        while byte < bytes {
            result.shuffle[lane * 8 + byte] = (offset + byte) as u8;
            byte += 1;
        }
        lane += 1;
    }
    result
}

#[inline]
#[target_feature(enable = "avx2")]
fn group<T: Word>(input: &[u8], high: usize, output: &mut [T; 4], plan: &Plan, mask: __m256i) {
    let pairs = _mm256_set_m128i(load128(&input[high..]), load128(input));
    let shuffled = _mm256_shuffle_epi8(pairs, load256(&plan.shuffle));
    let values = _mm256_and_si256(_mm256_srlv_epi64(shuffled, load256(&plan.shifts)), mask);
    store256(output, values);
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn unpack<T: Word, const B: usize>(input: &[u8], output: &mut [T; 128]) {
    let input = &input[..16 * B];
    let rows = output.as_chunks_mut::<4>().0;
    let mask = _mm256_set1_epi64x((u64::MAX >> (64 - B)) as i64);
    let first = const { plan(B, 0, 0, B / 4) };
    if B.is_multiple_of(2) {
        for (i, row) in rows[..31].iter_mut().enumerate() {
            group(&input[i * B / 2..], B / 4, row, &first, mask);
        }
    } else {
        // Odd widths alternate between byte-aligned and half-byte starts.
        let high = (4 + 2 * B) / 8;
        let second = const { plan(B, 4, 0, (4 + 2 * B) / 8) };
        for (i, [a, b]) in rows[..30].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            group(&input[i * B..], B / 4, a, &first, mask);
            group(&input[i * B + B / 2..], high, b, &second, mask);
        }
        group(&input[15 * B..], B / 4, &mut rows[30], &first, mask);
    }
    // Clamp the last high load to the wire end and account for its leading bytes.
    let last = const { plan(B, 124 * B, 124 * B / 8, 16 * B - 16) };
    let tail = &input[124 * B / 8..];
    group(tail, tail.len() - 16, &mut rows[31], &last, mask);
}
