//! FPX coding of floating-point bit patterns, without floating-point arithmetic.
//!
//! The initial predictor and output element count are supplied by the caller.
//! Predictor state continues across 128-element blocks. Calls use initialized
//! stack scratch only. Output may be partially modified on any error.

use crate::codec::{packing, vp4, Error, Layout, Result, Word};

/// Conservative capacity for encoding `count` 32-bit patterns.
pub fn max_encoded_len32(count: usize) -> Result<usize> {
    max_encoded_len::<u32>(count)
}

/// Conservative capacity for encoding `count` 64-bit patterns.
pub fn max_encoded_len64(count: usize) -> Result<usize> {
    max_encoded_len::<u64>(count)
}

fn max_encoded_len<T: Word>(count: usize) -> Result<usize> {
    // FPX carries no serialized initial predictor. Each group of at most 128
    // words is one bounded VP4 block plus exactly one shift byte.
    vp4::max_encoded_len::<T>(count)?
        .checked_add(count.div_ceil(128))
        .ok_or(Error::Overflow)
}

/// Encode 32-bit patterns, returning the number of bytes written.
pub fn encode32(input: &[u32], start: u32, out: &mut [u8]) -> Result<usize> {
    encode(input, start, out)
}

/// Decode exactly `output.len()` 32-bit patterns; trailing input is unconsumed.
pub fn decode32(input: &[u8], start: u32, output: &mut [u32]) -> Result<usize> {
    decode(input, start, output)
}

/// Encode 64-bit patterns, returning the number of bytes written.
pub fn encode64(input: &[u64], start: u64, out: &mut [u8]) -> Result<usize> {
    encode(input, start, out)
}

/// Decode exactly `output.len()` 64-bit patterns; trailing input is unconsumed.
pub fn decode64(input: &[u8], start: u64, output: &mut [u64]) -> Result<usize> {
    decode(input, start, output)
}

/// Reconstruct one block of at most 128 already-decoded transformed words.
///
/// Writes `words.len()` bit patterns into the prefix of `output`, preserving its
/// remaining elements, and returns the final predictor (or `start` when empty).
/// No floating-point arithmetic or VP4 parsing is performed. A shift of 32
/// reconstructs zero differences regardless of the transformed words.
///
/// Returns `InvalidParameter` for more than 128 words, `InvalidEncoding` for a
/// shift greater than 32, or `InsufficientOutput` for a short output slice.
/// Validation completes before any output is written. Carry the returned
/// predictor into the next block to reconstruct a stream.
pub fn reconstruct32(words: &[u32], shift: u8, start: u32, output: &mut [u32]) -> Result<u32> {
    reconstruct(words, shift, start, output)
}

/// Reconstruct one block of at most 128 already-decoded transformed words.
///
/// This has the same capacity, predictor and error semantics as [`reconstruct32`],
/// with 64-bit patterns: shift 64 reconstructs zero differences and shifts above
/// 64 return `InvalidEncoding`.
pub fn reconstruct64(words: &[u64], shift: u8, start: u64, output: &mut [u64]) -> Result<u64> {
    reconstruct(words, shift, start, output)
}

fn reconstruct<T: Word>(words: &[T], shift: u8, start: T, output: &mut [T]) -> Result<T> {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if let Some(avx2) = crate::codec::backend::Avx2::detect() {
            return x86::reconstruct_avx2_checked(avx2, words, shift, start, output);
        }
        if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
            return x86::reconstruct(ssse3, words, shift, start, output);
        }
    }
    reconstruct_baseline(words, shift, start, output)
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
mod wasm;
#[cfg(all(
    not(all(target_arch = "x86_64", not(feature = "force-scalar"))),
    not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(feature = "force-scalar")
    ))
))]
use reconstruct_bytes_scalar as reconstruct_bytes_baseline;
#[cfg(not(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
)))]
fn reconstruct_baseline<T: Word>(words: &[T], shift: u8, start: T, output: &mut [T]) -> Result<T> {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(feature = "force-scalar")
    ))]
    if T::BITS == 32 {
        let output = validate_reconstruction(words, shift, output)?;
        return Ok(reconstruct_neon32(words, shift, start, output));
    }
    reconstruct_scalar(words, shift, start, output)
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
use wasm::{reconstruct as reconstruct_baseline, reconstruct_bytes as reconstruct_bytes_baseline};

// Callers establish exact whole-word input bytes, a legal shift and <=128 words.
fn reconstruct_bytes_scalar<T: Word>(input: &[u8], shift: u8, start: T, output: &mut [T]) -> T {
    let mut previous = start.to_u64();
    for (bytes, value) in input.chunks_exact(usize::from(T::BITS / 8)).zip(output) {
        let mut word = [0u8; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        previous ^= if shift == T::BITS {
            0
        } else {
            reverse::<T>(u64::from_le_bytes(word)) >> shift
        };
        *value = T::from_u64(previous);
    }
    T::from_u64(previous)
}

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

fn validate_reconstruction<'a, T: Word>(
    words: &[T],
    shift: u8,
    output: &'a mut [T],
) -> Result<&'a mut [T]> {
    if words.len() > 128 {
        return Err(Error::InvalidParameter);
    }
    if shift > T::BITS {
        return Err(Error::InvalidEncoding);
    }
    output
        .get_mut(..words.len())
        .ok_or(Error::InsufficientOutput)
}

fn reconstruct_scalar<T: Word>(words: &[T], shift: u8, start: T, output: &mut [T]) -> Result<T> {
    let output = validate_reconstruction(words, shift, output)?;
    Ok(reconstruct_tail(words, shift, start, output))
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    not(feature = "force-scalar")
))]
#[allow(unsafe_code)]
fn reconstruct_neon32<T: Word>(words: &[T], shift: u8, start: T, output: &mut [T]) -> T {
    use core::arch::aarch64::*;
    assert_eq!(T::BITS, 32);
    let (groups, tail) = words.as_chunks::<4>();
    let (dest, rest) = output.as_chunks_mut::<4>();
    // SAFETY: NEON is required by this build. Sealed T is u32 and each
    // source and destination group spans four initialized words.
    let previous = unsafe {
        let zero = vdupq_n_u32(0);
        let shifts = vdupq_n_s32(-i32::from(shift));
        let mut carry = vdupq_n_u32(start.to_u64() as u32);
        for (src, dst) in groups.iter().zip(dest) {
            let reversed = vrev32q_u8(vrbitq_u8(vld1q_u8(src.as_ptr().cast())));
            let delta = vshlq_u32(vreinterpretq_u32_u8(reversed), shifts);
            // Prefix XOR within the vector, then apply the prior predictor once.
            let pairs = veorq_u32(delta, vextq_u32::<3>(zero, delta));
            let prefix = veorq_u32(pairs, vextq_u32::<2>(zero, pairs));
            let values = veorq_u32(prefix, carry);
            vst1q_u32(dst.as_mut_ptr().cast(), values);
            carry = veorq_u32(carry, vdupq_laneq_u32::<3>(prefix));
        }
        T::from_u64(vgetq_lane_u32::<0>(carry).into())
    };
    reconstruct_tail(tail, shift, previous, rest)
}

fn reconstruct_tail<T: Word>(words: &[T], shift: u8, start: T, output: &mut [T]) -> T {
    let mut previous = start.to_u64();
    for (value, &word) in output.iter_mut().zip(words.iter()) {
        let difference = if shift == T::BITS {
            0
        } else {
            reverse::<T>(word.to_u64()) >> shift
        };
        previous ^= difference;
        *value = T::from_u64(previous);
    }
    T::from_u64(previous)
}

fn layout(count: usize) -> Layout {
    if count == 128 {
        Layout::Vertical128
    } else {
        Layout::Horizontal
    }
}

fn reverse<T: Word>(value: u64) -> u64 {
    value.reverse_bits() >> (64 - T::BITS)
}

fn transform_scalar<T: Word>(block: &[T], start: T, words: &mut [T]) -> u8 {
    let mut previous = start.to_u64();
    let mut differences = 0u64;
    for (&value, difference) in block.iter().zip(words.iter_mut()) {
        let value = value.to_u64();
        let xor = previous ^ value;
        *difference = T::from_u64(xor);
        differences |= xor;
        previous = value;
    }
    if differences == 0 {
        return T::BITS;
    }
    let shift = differences.leading_zeros() - (64 - u32::from(T::BITS));
    for word in words.iter_mut() {
        *word = T::from_u64(reverse::<T>(word.to_u64() << shift));
    }
    shift as u8
}

fn encode<T: Word>(input: &[T], start: T, out: &mut [u8]) -> Result<usize> {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if let Some(avx2) = crate::codec::backend::Avx2::detect() {
        return encode_using(input, start, out, move |block, start, words| {
            x86::transform(avx2, block, start, words)
        });
    }
    encode_using(input, start, out, transform_scalar::<T>)
}

fn encode_using<T: Word>(
    input: &[T],
    start: T,
    out: &mut [u8],
    transform: impl Fn(&[T], T, &mut [T]) -> u8,
) -> Result<usize> {
    let mut scratch = [T::default(); 128];
    let mut previous = start;
    let mut written = 0usize;
    let pack = packing::select_packer::<T>(Layout::Vertical128);
    for block in input.chunks(128) {
        let words = &mut scratch[..block.len()];
        let shift = transform(block, previous, words);
        previous = *block.last().expect("nonempty block");
        *out.get_mut(written).ok_or(Error::InsufficientOutput)? = shift;
        written = written.checked_add(1).ok_or(Error::Overflow)?;
        // A full-width shift means every XOR was zero. Emit the canonical
        // plain zero block without constructing a histogram of identical words.
        if shift == T::BITS {
            *out.get_mut(written).ok_or(Error::InsufficientOutput)? = 0;
            written += 1;
            continue;
        }
        let bytes = vp4::encode_block_using(words, layout(block.len()), &mut out[written..], pack)?;
        written = written.checked_add(bytes).ok_or(Error::Overflow)?;
    }
    Ok(written)
}

fn decode<T: Word>(input: &[u8], start: T, output: &mut [T]) -> Result<usize> {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        if let Some(avx2) = crate::codec::backend::Avx2::detect() {
            return decode_avx2(avx2, input, start, output);
        }
        if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
            return decode_ssse3(ssse3, input, start, output);
        }
        decode_using::<T, false>(
            input,
            start,
            output,
            packing::unpack_sse2::<T>,
            reconstruct_scalar::<T>,
            reconstruct_bytes_scalar::<T>,
            |_, _, _, _| None,
        )
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "force-scalar"))))]
    decode_using::<T, false>(
        input,
        start,
        output,
        packing::unpack_portable::<T>,
        reconstruct_baseline::<T>,
        reconstruct_bytes_baseline::<T>,
        |_, _, _, _| None,
    )
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
fn decode_avx2<T: Word>(
    avx2: crate::codec::backend::Avx2,
    input: &[u8],
    start: T,
    output: &mut [T],
) -> Result<usize> {
    // Keep the parser and reconstruction in the same feature context so LLVM
    // can inline the vector scan and specialize the bitmap fallback.
    #[target_feature(enable = "avx2")]
    fn stream<T: Word>(
        avx2: crate::codec::backend::Avx2,
        input: &[u8],
        start: T,
        output: &mut [T],
    ) -> Result<usize> {
        decode_using::<T, true>(
            input,
            start,
            output,
            move |input, width, layout, output| avx2.unpack(input, width, layout, output),
            move |words, shift, start, output| {
                x86::reconstruct_avx2_checked(avx2, words, shift, start, output)
            },
            move |bytes, shift, start, output| {
                x86::reconstruct_bytes(avx2, bytes, shift, start, output)
            },
            move |input, shift, start, output| {
                x86::reconstruct_plain(avx2, input, shift, start, output)
            },
        )
    }
    // SAFETY: the capability establishes AVX2 for the whole stream.
    #[allow(unsafe_code)]
    unsafe {
        stream(avx2, input, start, output)
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
fn decode_ssse3<T: Word>(
    ssse3: crate::codec::backend::Ssse3,
    input: &[u8],
    start: T,
    output: &mut [T],
) -> Result<usize> {
    decode_using::<T, false>(
        input,
        start,
        output,
        packing::unpack_sse2::<T>,
        move |words, shift, start, output| x86::reconstruct(ssse3, words, shift, start, output),
        move |bytes, shift, start, output| {
            x86::reconstruct_bytes_ssse3(ssse3, bytes, shift, start, output)
        },
        |_, _, _, _| None,
    )
}

// Operation-level specialization: one parser owns validation and predictor
// carry. Concrete callables keep kernel identities visible throughout the loop.
fn decode_using<T: Word, const AVX2: bool>(
    input: &[u8],
    start: T,
    output: &mut [T],
    unpack: impl Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize> + Copy,
    reconstruct: impl Fn(&[T], u8, T, &mut [T]) -> Result<T>,
    reconstruct_bytes: impl Fn(&[u8], u8, T, &mut [T]) -> T,
    reconstruct_plain: impl Fn(&[u8], u8, T, &mut [T]) -> Option<Result<(usize, T)>>,
) -> Result<usize> {
    let mut scratch = [T::default(); 128];
    let mut previous = start;
    let mut consumed = 0usize;
    for block in output.chunks_mut(128) {
        let shift = *input.get(consumed).ok_or(Error::Truncated)?;
        if shift > T::BITS {
            return Err(Error::InvalidEncoding);
        }
        consumed = consumed.checked_add(1).ok_or(Error::Overflow)?;
        // A plain zero-width block has no payload. Every XOR difference
        // is zero at any legal shift, including a short final block.
        if input.get(consumed) == Some(&0) {
            block.fill(previous);
            consumed += 1;
            continue;
        }
        // Full-width plain payloads are contiguous little-endian words in
        // both applicable layouts (u32 width32 and u64 width64). Reconstruct
        // directly from their exact byte span, avoiding a scratch-buffer copy.
        let full_width_header = if T::BITS == 64 { 63 } else { T::BITS };
        if input.get(consumed) == Some(&full_width_header) {
            let begin = consumed.checked_add(1).ok_or(Error::Overflow)?;
            let end = begin
                .checked_add(block.len() * usize::from(T::BITS / 8))
                .ok_or(Error::Overflow)?;
            let bytes = input.get(begin..end).ok_or(Error::Truncated)?;
            previous = reconstruct_bytes(bytes, shift, previous, block);
            consumed = end;
            continue;
        }
        if (AVX2
            || cfg!(all(
                target_feature = "simd128",
                not(feature = "force-scalar")
            )))
            && T::BITS == 32
            && block.len() == 128
            && input.get(consumed) == Some(&0x80)
        {
            let (bytes, carry) = vp4::bitmap_runs(
                &input[consumed..],
                block,
                previous.to_u64() as u32,
                |value, word| value ^ word.reverse_bits().checked_shr(shift.into()).unwrap_or(0),
                |bitmap, output| {
                    // Keep malformed residuals in scratch even when the run
                    // kernel declines a dense map after bounding its spans.
                    bitmap.decode::<T, AVX2>(0, layout(128), &mut scratch, unpack)?;
                    Ok(reconstruct(&scratch, shift, previous, output)?.to_u64() as u32)
                },
            )?;
            consumed += bytes;
            previous = T::from_u64(carry.into());
            continue;
        }
        if let Some(result) = reconstruct_plain(&input[consumed..], shift, previous, block) {
            let (bytes, predictor) = result?;
            consumed = consumed.checked_add(bytes).ok_or(Error::Overflow)?;
            previous = predictor;
            continue;
        }
        let words = &mut scratch[..block.len()];
        let bytes = vp4::decode_block_using::<T, AVX2>(
            &input[consumed..],
            layout(block.len()),
            words,
            unpack,
        )?;
        consumed = consumed.checked_add(bytes).ok_or(Error::Overflow)?;
        previous = reconstruct(words, shift, previous, block)?;
    }
    Ok(consumed)
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod x86;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod stream_backend_tests;
