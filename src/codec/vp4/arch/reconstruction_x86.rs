//! Bounded VP4 architecture kernels. SSE2 is the x86-64 deployment baseline.
use super::{DELTA, DELTA1, ZIGZAG};
use crate::codec::x86::{load128, store128};
use crate::codec::Word;
use core::arch::x86_64::*;

/// Reconstruct four residuals at a time with a two-stage inclusive scan.
pub(super) fn reconstruct_u32<T: Word, const TRANSFORM: u8>(
    values: &mut [T],
    previous: u64,
) -> u64 {
    assert_eq!(T::BITS, 32);
    assert!(matches!(TRANSFORM, DELTA | DELTA1 | ZIGZAG));
    // SAFETY: SSE2 is mandatory on x86-64.
    unsafe { scan_u32::<T, TRANSFORM>(values, previous) }
}

#[target_feature(enable = "sse2")]
fn scan_u32<T: Word, const TRANSFORM: u8>(values: &mut [T], previous: u64) -> u64 {
    let mut carry = _mm_set1_epi32(previous as i32);
    let (rows, tail) = values.as_chunks_mut::<4>();
    for row in rows {
        let residual = load128(row);
        let mut sum = match TRANSFORM {
            DELTA => residual,
            DELTA1 => _mm_add_epi32(residual, _mm_set1_epi32(1)),
            ZIGZAG => {
                let sign = _mm_sub_epi32(
                    _mm_setzero_si128(),
                    _mm_and_si128(residual, _mm_set1_epi32(1)),
                );
                _mm_xor_si128(_mm_srli_epi32::<1>(residual), sign)
            }
            _ => unreachable!(),
        };
        sum = _mm_add_epi32(sum, _mm_slli_si128::<4>(sum));
        sum = _mm_add_epi32(sum, _mm_slli_si128::<8>(sum));
        sum = _mm_add_epi32(sum, carry);
        store128(row, sum);
        carry = _mm_shuffle_epi32::<255>(sum);
    }
    super::reconstruct_scalar::<T, TRANSFORM>(tail, _mm_cvtsi128_si32(carry) as u32 as u64)
}

/// Fuse plain vertical unpacking with Zigzag reconstruction for a full u32 block.
pub(super) fn plain_u32<T: Word, const B: usize, const AVX2: bool>(
    input: &[u8],
    values: &mut [T],
    previous: u64,
) -> u64 {
    assert_eq!(T::BITS, 32);
    assert!(matches!(B, 2 | 5 | 32));
    assert_eq!(input.len(), B * 16);
    assert_eq!(values.len(), 128);
    let kernel = if AVX2 {
        fused_u32_avx2::<T, B, false>
    } else {
        fused_u32_sse2::<T, B, false>
    };
    // SAFETY: SSE2 is baseline and AVX2 is selected only after detection.
    unsafe { kernel(input, values, previous as u32, &[], &[]) as u64 }
}

/// Merge validated sparse exceptions before Zigzag reconstruction, without
/// storing and rereading the complete residual block.
pub(super) fn sparse_u32<T: Word, const AVX2: bool>(
    block: &super::vbyte::VbyteBlock<'_, '_, T>,
    values: &mut [T],
    previous: u64,
) -> u64 {
    assert_eq!(T::BITS, 32);
    assert_eq!(block.width, 2);
    assert_eq!(block.low.len(), 32);
    assert_eq!(values.len(), 128);
    let kernel = if AVX2 {
        fused_u32_avx2::<T, 2, true>
    } else {
        fused_u32_sse2::<T, 2, true>
    };
    // SAFETY: SSE2 is baseline and AVX2 is selected only after detection.
    unsafe {
        kernel(
            block.low,
            values,
            previous as u32,
            block.high,
            block.positions,
        ) as u64
    }
}

// Compile the same arithmetic in both feature contexts so LLVM can emit
// VEX instructions on the AVX2 path.
macro_rules! fused_u32_kernel {
    ($name:ident, $features:literal) => {
        #[target_feature(enable = $features)]
        fn $name<T: Word, const B: usize, const PATCH: bool>(
            input: &[u8],
            output: &mut [T],
            previous: u32,
            high: &[T],
            positions: &[u8],
        ) -> u32 {
            let input: &[[u8; 16]; B] = input.as_chunks().0.try_into().unwrap();
            let output: &mut [[T; 4]; 32] = output.as_chunks_mut().0.try_into().unwrap();
            let mut carry = _mm_set1_epi32(previous as i32);
            let mut patches = high.iter().zip(positions).peekable();
            rows!(32, |row| {
                let mut residual = crate::codec::x86::vertical_row32(input, row);
                if PATCH {
                    // Sorted positions allow each row to consume only its own patches.
                    while let Some((upper, &pos)) =
                        patches.next_if(|(_, pos)| usize::from(**pos) < (row + 1) * 4)
                    {
                        let base = (row * 4) as i32;
                        let lanes = _mm_setr_epi32(base, base + 1, base + 2, base + 3);
                        let marked = _mm_cmpeq_epi32(lanes, _mm_set1_epi32(i32::from(pos)));
                        let bits = _mm_set1_epi32((upper.to_u64() << B) as i32);
                        residual = _mm_or_si128(residual, _mm_and_si128(marked, bits));
                    }
                }
                let sign = _mm_srai_epi32::<31>(_mm_slli_epi32::<31>(residual));
                let mut sum = _mm_xor_si128(_mm_srli_epi32::<1>(residual), sign);
                sum = _mm_add_epi32(sum, _mm_slli_si128::<4>(sum));
                sum = _mm_add_epi32(sum, _mm_slli_si128::<8>(sum));
                sum = _mm_add_epi32(sum, carry);
                store128(&mut output[row], sum);
                carry = _mm_shuffle_epi32::<255>(sum);
            });
            _mm_cvtsi128_si32(carry) as u32
        }
    };
}

fused_u32_kernel!(fused_u32_sse2, "sse2");
fused_u32_kernel!(fused_u32_avx2, "avx2");

pub(super) fn zigzag_u16<T: Word>(values: &mut [T], previous: u64) -> u64 {
    assert_eq!(T::BITS, 16);
    // SAFETY: SSE2 is mandatory on x86-64.
    unsafe { reconstruct(values, previous) }
}

#[target_feature(enable = "sse2")]
fn reconstruct<T: Word>(values: &mut [T], previous: u64) -> u64 {
    let mut carry = _mm_set1_epi16(previous as i16);
    let (rows, tail) = values.as_chunks_mut::<8>();
    for row in rows {
        let residual = load128(row);
        let sign = _mm_srai_epi16::<15>(_mm_slli_epi16::<15>(residual));
        let mut sum = _mm_xor_si128(_mm_srli_epi16::<1>(residual), sign);
        // Inclusive scan in eight modulo-2^16 lanes. Byte shifts introduce zeros.
        sum = _mm_add_epi16(sum, _mm_slli_si128::<2>(sum));
        sum = _mm_add_epi16(sum, _mm_slli_si128::<4>(sum));
        sum = _mm_add_epi16(sum, _mm_slli_si128::<8>(sum));
        sum = _mm_add_epi16(sum, carry);
        store128(row, sum);
        carry = _mm_shuffle_epi32::<255>(_mm_shufflehi_epi16::<255>(sum));
    }
    super::reconstruct_scalar::<T, ZIGZAG>(tail, _mm_extract_epi16::<7>(carry) as u64)
}

pub(super) fn plain2<T: Word>(input: &[u8], values: &mut [T], previous: u64) -> u64 {
    assert_eq!(T::BITS, 16);
    // SAFETY: SSE2 is mandatory on x86-64.
    unsafe {
        plain2_sse2(
            input.try_into().unwrap(),
            values.try_into().unwrap(),
            previous,
        )
    }
}

#[target_feature(enable = "sse2")]
fn plain2_sse2<T: Word>(input: &[u8; 32], output: &mut [T; 128], previous: u64) -> u64 {
    let mut carry = _mm_set1_epi16(previous as i16);
    let mask = _mm_set1_epi16(3);
    for half in 0..2 {
        let packed = load128(&input[half * 16..]);
        macro_rules! local_prefix {
            ($shift:literal) => {{
                let residual = _mm_and_si128(_mm_srli_epi16::<$shift>(packed), mask);
                let sign = _mm_srai_epi16::<15>(_mm_slli_epi16::<15>(residual));
                let mut sum = _mm_xor_si128(_mm_srli_epi16::<1>(residual), sign);
                sum = _mm_add_epi16(sum, _mm_slli_si128::<2>(sum));
                sum = _mm_add_epi16(sum, _mm_slli_si128::<4>(sum));
                _mm_add_epi16(sum, _mm_slli_si128::<8>(sum))
            }};
        }
        macro_rules! pairs {
            ($(($first:literal, $second:literal)),*) => {$(
                let first = local_prefix!($first);
                let second = local_prefix!($second);
                let first_total = _mm_shuffle_epi32::<255>(_mm_shufflehi_epi16::<255>(first));
                // Form the pair's local prefixes before adding the stream
                // carry. Only the second row feeds the next pair's carry.
                let second = _mm_add_epi16(second, first_total);
                let first = _mm_add_epi16(first, carry);
                let second = _mm_add_epi16(second, carry);
                store128(&mut output[half*64+$first*4..],first);
                store128(&mut output[half*64+$second*4..],second);
                carry = _mm_shuffle_epi32::<255>(_mm_shufflehi_epi16::<255>(second));
            )*};
        }
        pairs!((0, 2), (4, 6), (8, 10), (12, 14));
    }
    _mm_extract_epi16::<7>(carry) as u64
}

#[cfg(test)]
mod tests;
