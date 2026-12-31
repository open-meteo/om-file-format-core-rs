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
