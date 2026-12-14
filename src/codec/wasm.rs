//! Exact SIMD128 spans for sealed unsigned words, including unaligned wire bytes.
use super::Word;
use core::arch::wasm32::{v128, v128_load, v128_store};

#[inline]
pub(super) fn load<T: Word>(src: &[T]) -> v128 {
    assert_eq!(size_of_val(src), 16);
    // SAFETY: Word contains no padding and v128_load permits unaligned input.
    unsafe { v128_load(src.as_ptr().cast()) }
}

#[inline]
pub(super) fn store<T: Word>(dst: &mut [T], value: v128) {
    assert_eq!(size_of_val(dst), 16);
    // SAFETY: the exclusive span holds one vector and every word bit pattern is valid.
    unsafe { v128_store(dst.as_mut_ptr().cast(), value) }
}
