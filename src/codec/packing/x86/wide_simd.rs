//! Shared AVX2 extraction for widths whose shifted values fit one u64.
use crate::codec::Word;
use core::arch::x86_64::*;

struct Plan {
    shuffle: [i8; 32],
    shifts: [u64; 4],
}

// Each 128-bit half contains a pair of values. Calculate their byte locations
// relative to the actual load bases, including clamped loads in the final group.
const fn plan(width: usize, first_bit: usize, low: usize, high: usize) -> Plan {
    let mut result = Plan {
        shuffle: [-128; 32],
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
            result.shuffle[lane * 8 + byte] = (offset + byte) as i8;
            byte += 1;
        }
        lane += 1;
    }
    result
}

// Safety: AVX2, each input pointer covers 16 initialized bytes and output covers
// four exclusive u64 slots. Shuffle/shift/mask come from the matching bit plan.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn group(
    low: *const u8,
    high: *const u8,
    output: *mut u64,
    shuffle: __m256i,
    shifts: __m256i,
    mask: __m256i,
) {
    unsafe {
        let pairs = _mm256_set_m128i(_mm_loadu_si128(high.cast()), _mm_loadu_si128(low.cast()));
        let values = _mm256_and_si256(
            _mm256_srlv_epi64(_mm256_shuffle_epi8(pairs, shuffle), shifts),
            mask,
        );
        _mm256_storeu_si256(output.cast(), values);
    }
}

/// # Safety
/// AVX2, T is u64, input has exactly 16*B bytes. B is 33..58 or 60.
/// Output is initialized and exclusive. The enclosing dispatcher proves these.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack<T: Word, const B: usize>(input: &[u8], output: &mut [T; 128]) {
    let first = const { plan(B, 0, 0, 2 * B / 8) };
    let last_low = const { 124 * B / 8 };
    let last_high = const { 16 * B - 16 };
    let last = const { plan(B, 124 * B, 124 * B / 8, 16 * B - 16) };
    // SAFETY: every plan array holds 32 initialized bytes; T==u64 is established
    // by the enclosing sealed-Word dispatcher. Groups write disjoint four-value
    // spans. Full groups' last high load starts at 15*B + B/4, and
    // 15*B + B/4 + 16 <= 16*B for supported widths. The final low load
    // starts at 124*B/8; its high load starts at 16*B-16 and the shuffle
    // accounts for its preceding bytes. All loads therefore fit the exact span.
    unsafe {
        let source = input.as_ptr();
        let dest = output.as_mut_ptr().cast::<u64>();
        let shuffle = _mm256_loadu_si256(first.shuffle.as_ptr().cast());
        let shifts = _mm256_loadu_si256(first.shifts.as_ptr().cast());
        let mask = _mm256_set1_epi64x((u64::MAX >> (64 - B)) as i64);
        if B & 1 == 0 {
            for i in 0..31 {
                group(
                    source.add(i * B / 2),
                    source.add(i * B / 2 + B / 4),
                    dest.add(i * 4),
                    shuffle,
                    shifts,
                    mask,
                );
            }
        } else {
            let second = const { plan(B, 4, 0, (4 + 2 * B) / 8) };
            let shuffle2 = _mm256_loadu_si256(second.shuffle.as_ptr().cast());
            let shifts2 = _mm256_loadu_si256(second.shifts.as_ptr().cast());
            for i in 0..15 {
                group(
                    source.add(i * B),
                    source.add(i * B + B / 4),
                    dest.add(i * 8),
                    shuffle,
                    shifts,
                    mask,
                );
                group(
                    source.add(i * B + B / 2),
                    source.add(i * B + B / 2 + (4 + 2 * B) / 8),
                    dest.add(i * 8 + 4),
                    shuffle2,
                    shifts2,
                    mask,
                );
            }
            group(
                source.add(15 * B),
                source.add(15 * B + B / 4),
                dest.add(120),
                shuffle,
                shifts,
                mask,
            );
        }
        group(
            source.add(last_low),
            source.add(last_high),
            dest.add(124),
            _mm256_loadu_si256(last.shuffle.as_ptr().cast()),
            _mm256_loadu_si256(last.shifts.as_ptr().cast()),
            mask,
        );
    }
}
