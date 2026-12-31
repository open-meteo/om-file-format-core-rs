//! Select FPX kernels once per operation, outside the block loop.
use super::*;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod x86;

pub(super) fn reconstruct<T: Word>(
    words: &[T],
    shift: u8,
    start: T,
    output: &mut [T],
) -> Result<T> {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if let Some(avx2) = crate::codec::backend::Avx2::detect() {
            return avx2.reconstruct_fpx(words, shift, start, output);
        }
        if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
            return ssse3.reconstruct_fpx(words, shift, start, output);
        }
    }
    reconstruct_baseline(words, shift, start, output)
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
pub(super) mod wasm;
#[cfg(not(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
)))]
use reconstruct_bytes_scalar as reconstruct_bytes_baseline;

#[cfg(not(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
)))]
fn reconstruct_baseline<T: Word>(words: &[T], shift: u8, start: T, output: &mut [T]) -> Result<T> {
    if T::BITS == 32 {
        let output = validate_reconstruction(words, shift, output)?;
        return Ok(reconstruct_rows(
            crate::codec::rows::baseline::<T, 4>(),
            words,
            shift,
            start,
            output,
        ));
    }
    reconstruct_scalar(words, shift, start, output)
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
use wasm::{reconstruct as reconstruct_baseline, reconstruct_bytes as reconstruct_bytes_baseline};

#[cfg(all(
    not(feature = "force-scalar"),
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline]
#[allow(unsafe_code)]
fn reconstruction_spans<'a, 'b, T: Word>(
    words: &'a [T],
    shift: u8,
    output: &'b mut [T],
) -> Result<(&'a [u8], &'b mut [T])> {
    let output = validate_reconstruction(words, shift, output)?;
    // SAFETY: sealed words are initialized unsigned integers without padding.
    // Both targets are little-endian. The byte view borrows exactly the input.
    let bytes = unsafe {
        core::slice::from_raw_parts(words.as_ptr().cast(), core::mem::size_of_val(words))
    };
    Ok((bytes, output))
}

pub(super) fn encode<T: Word>(input: &[T], start: T, out: &mut [u8]) -> Result<usize> {
    if T::BITS == 32 {
        return crate::codec::rows::dispatch(Encode32(input, start, out));
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if let Some(avx2) = crate::codec::backend::Avx2::detect() {
        return encode_using(input, start, out, move |block, start, words| {
            avx2.transform_fpx64(block, start, words)
        });
    }
    encode_using(input, start, out, transform_scalar::<T>)
}

pub(super) fn decode<T: Word>(input: &[u8], start: T, output: &mut [T]) -> Result<usize> {
    if T::BITS == 32 {
        return crate::codec::rows::dispatch(Decode32(input, start, output));
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if let Some(avx2) = crate::codec::backend::Avx2::detect() {
            return avx2.decode_fpx(input, start, output);
        }
        if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
            return ssse3.decode_fpx(input, start, output);
        }
    }
    decode_baseline(input, start, output)
}

pub(super) fn decode_baseline<T: Word>(input: &[u8], start: T, output: &mut [T]) -> Result<usize> {
    let unpack = packing::unpack_portable::<T>;
    decode_using::<T>(
        input,
        start,
        output,
        unpack,
        reconstruct_baseline::<T>,
        reconstruct_bytes_baseline::<T>,
    )
}
