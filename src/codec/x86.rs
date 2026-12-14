//! Unaligned vector copies for sealed, padding-free unsigned words.
use super::Word;
use core::arch::x86_64::*;

#[inline(always)]
pub(super) fn load128<T: Word>(src: &[T]) -> __m128i {
    assert!(size_of_val(src) >= 16);
    // SAFETY: the checked prefix contains 16 initialized bytes. Every bit pattern is valid.
    unsafe { src.as_ptr().cast::<__m128i>().read_unaligned() }
}

#[inline(always)]
pub(super) fn store128<T: Word>(dst: &mut [T], value: __m128i) {
    assert!(size_of_val(dst) >= 16);
    // SAFETY: the exclusive prefix covers a vector and every Word accepts all bit patterns.
    unsafe { dst.as_mut_ptr().cast::<__m128i>().write_unaligned(value) }
}

#[inline(always)]
pub(super) fn load256<T: Word>(src: &[T]) -> __m256i {
    assert!(size_of_val(src) >= 32);
    // SAFETY: the checked prefix contains 32 initialized bytes. Every bit pattern is valid.
    unsafe { src.as_ptr().cast::<__m256i>().read_unaligned() }
}

#[inline(always)]
pub(super) fn store256<T: Word>(dst: &mut [T], value: __m256i) {
    assert!(size_of_val(dst) >= 32);
    // SAFETY: the exclusive prefix covers a vector and every Word accepts all bit patterns.
    unsafe { dst.as_mut_ptr().cast::<__m256i>().write_unaligned(value) }
}

/// Unpack one four-lane row, joining wire groups when the field straddles them.
#[inline]
#[target_feature(enable = "sse2")]
pub(super) fn vertical_row32<const B: usize>(input: &[[u8; 16]; B], row: usize) -> __m128i {
    let bit = row * B;
    let low = load128(&input[bit / 32]);
    let mut value = _mm_srl_epi32(low, _mm_cvtsi32_si128((bit % 32) as i32));
    if bit % 32 + B > 32 {
        let high = load128(&input[bit / 32 + 1]);
        value = _mm_or_si128(
            value,
            _mm_sll_epi32(high, _mm_cvtsi32_si128((32 - bit % 32) as i32)),
        );
    }
    _mm_and_si128(value, _mm_set1_epi32((u32::MAX >> (32 - B)) as i32))
}
