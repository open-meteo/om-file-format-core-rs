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
    target_os = "emscripten",
    not(feature = "force-scalar")
))]
#[allow(unsafe_code)]
mod wasm;
#[cfg(all(
    not(all(target_arch = "x86_64", not(feature = "force-scalar"))),
    not(all(
        target_arch = "wasm32",
        target_os = "emscripten",
        not(feature = "force-scalar")
    ))
))]
use reconstruct_bytes_scalar as reconstruct_bytes_baseline;
#[cfg(not(all(
    target_arch = "wasm32",
    target_os = "emscripten",
    not(feature = "force-scalar")
)))]
use reconstruct_scalar as reconstruct_baseline;
#[cfg(all(
    target_arch = "wasm32",
    target_os = "emscripten",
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
    let shift = differences.leading_zeros() - (64 - u32::from(T::BITS));
    for word in words.iter_mut() {
        // s=W canonically represents an all-zero difference block.
        let shifted = if shift == u32::from(T::BITS) {
            0
        } else {
            T::from_u64(word.to_u64() << shift).to_u64()
        };
        *word = T::from_u64(reverse::<T>(shifted));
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
mod tests {
    use super::*;

    fn transform_matches_scalar<T: Word>(transform: impl Fn(&[T], T, &mut [T]) -> u8) {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let sentinel = T::from_u64(0xa5a5a5a5a5a5a5a5);
        for start in [0, 0x7ff812347fc01234, u64::MAX] {
            let start = T::from_u64(start);
            for shift in 0..=u32::from(T::BITS) {
                for count in 0..=128 {
                    let mut previous = start.to_u64();
                    let mut values = vec![sentinel];
                    values.extend((0..count).map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let difference = if shift == u32::from(T::BITS) {
                            0
                        } else {
                            (T::from_u64(seed).to_u64() | (1 << (T::BITS - 1))) >> shift
                        };
                        previous ^= difference;
                        T::from_u64(previous)
                    }));
                    // Offset both initialized spans to cover unaligned SIMD
                    // accesses, with no input padding beyond the exact tail.
                    let input = &values[1..];
                    let mut expected = vec![sentinel; count + 2];
                    let mut actual = expected.clone();
                    let expected_shift =
                        transform_scalar(input, start, &mut expected[1..count + 1]);
                    let actual_shift = transform(input, start, &mut actual[1..count + 1]);
                    assert_eq!(actual_shift, expected_shift, "count={count} shift={shift}");
                    if count != 0 {
                        assert_eq!(u32::from(actual_shift), shift);
                    }
                    assert!(actual == expected, "count={count} shift={shift}");
                }
            }
        }
    }

    #[test]
    fn dispatched_transform_matches_scalar_at_every_tail_and_shift32() {
        transform_matches_scalar::<u32>(transform_scalar::<u32>);
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if let Some(avx2) = crate::codec::backend::Avx2::detect() {
            transform_matches_scalar::<u32>(move |block, start, words| {
                x86::transform(avx2, block, start, words)
            });
        }
    }

    #[test]
    fn dispatched_transform_matches_scalar_at_every_tail_and_shift64() {
        transform_matches_scalar::<u64>(transform_scalar::<u64>);
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if let Some(avx2) = crate::codec::backend::Avx2::detect() {
            transform_matches_scalar::<u64>(move |block, start, words| {
                x86::transform(avx2, block, start, words)
            });
        }
    }

    fn matches_scalar<T: Word>(selected: impl Fn(&[T], u8, T, &mut [T]) -> Result<T>) {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let words: Vec<T> = (0..130)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                T::from_u64(seed)
            })
            .collect();
        for count in 0..=128 {
            for shift in 0..=T::BITS {
                let start = T::from_u64(0xfff123456789abcd);
                let sentinel = T::from_u64(0x5a5a5a5a5a5a5a5a);
                let mut scalar = vec![sentinel; count + 2];
                let mut actual = scalar.clone();
                // Offset both slices by one element to include unaligned loads
                // and stores; exact input lengths forbid hidden tail padding.
                let input = &words[1..count + 1];
                let expected_state =
                    reconstruct_scalar(input, shift, start, &mut scalar[1..count + 1]).unwrap();
                let state = selected(input, shift, start, &mut actual[1..count + 1]).unwrap();
                assert_eq!(state.to_u64(), expected_state.to_u64());
                assert!(actual == scalar, "count={count} shift={shift}");
            }
        }
    }

    #[test]
    fn dispatched_reconstruction_matches_scalar32() {
        matches_scalar::<u32>(reconstruct::<u32>);
    }

    #[test]
    fn dispatched_reconstruction_matches_scalar64() {
        matches_scalar::<u64>(reconstruct::<u64>);
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    #[test]
    fn ssse3_reconstruction_matches_scalar() {
        if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
            matches_scalar::<u32>(move |words, shift, start, output| {
                x86::reconstruct::<u32>(ssse3, words, shift, start, output)
            });
            matches_scalar::<u64>(move |words, shift, start, output| {
                x86::reconstruct::<u64>(ssse3, words, shift, start, output)
            });
        }
    }
    fn byte_backend_matches_scalar<T: Word>(selected: impl Fn(&[u8], u8, T, &mut [T]) -> T) {
        let words: Vec<T> = (0..128u64)
            .map(|i| T::from_u64(i.wrapping_mul(0x9e3779b97f4a7c15)))
            .collect();
        let mut bytes = vec![0xa5];
        for word in &words {
            bytes.extend_from_slice(&word.to_u64().to_le_bytes()[..usize::from(T::BITS / 8)]);
        }
        for count in 0..=128 {
            for shift in 0..=T::BITS {
                let start = T::from_u64(42);
                let sentinel = T::from_u64(99);
                let mut expected = vec![sentinel; count + 2];
                let mut actual = expected.clone();
                let last =
                    reconstruct_scalar(&words[..count], shift, start, &mut expected[1..count + 1])
                        .unwrap();
                assert_eq!(
                    selected(
                        &bytes[1..1 + count * usize::from(T::BITS / 8)],
                        shift,
                        start,
                        &mut actual[1..count + 1]
                    )
                    .to_u64(),
                    last.to_u64()
                );
                assert!(actual == expected);
            }
        }
    }

    #[test]
    fn portable_byte_reconstruction_matches_scalar() {
        byte_backend_matches_scalar::<u32>(reconstruct_bytes_scalar::<u32>);
        byte_backend_matches_scalar::<u64>(reconstruct_bytes_scalar::<u64>);
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    #[test]
    fn byte_backends_match_scalar_at_every_tail_and_shift() {
        if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
            byte_backend_matches_scalar::<u32>(move |words, shift, start, output| {
                x86::reconstruct_bytes_ssse3::<u32>(ssse3, words, shift, start, output)
            });
            byte_backend_matches_scalar::<u64>(move |words, shift, start, output| {
                x86::reconstruct_bytes_ssse3::<u64>(ssse3, words, shift, start, output)
            });
        }
        if let Some(avx2) = crate::codec::backend::Avx2::detect() {
            byte_backend_matches_scalar::<u32>(move |words, shift, start, output| {
                x86::reconstruct_bytes::<u32>(avx2, words, shift, start, output)
            });
            byte_backend_matches_scalar::<u64>(move |words, shift, start, output| {
                x86::reconstruct_bytes::<u64>(avx2, words, shift, start, output)
            });
        }
    }
}

#[cfg(test)]
mod stream_backend_tests {
    use super::*;

    fn scalar<T: Word>(input: &[u8], start: T, output: &mut [T]) -> Result<usize> {
        decode_using::<T, false>(
            input,
            start,
            output,
            packing::unpack_portable::<T>,
            reconstruct_scalar::<T>,
            reconstruct_bytes_scalar::<T>,
            |_, _, _, _| None,
        )
    }

    fn compare<T: Word>(
        selected: impl Fn(&[u8], T, &mut [T]) -> Result<usize>,
        input: &[u8],
        count: usize,
    ) {
        let sentinel = T::from_u64(0xa55aa55aa55aa55a);
        let start = T::from_u64(0xfff123456789abcd);
        let mut expected = vec![sentinel; count + 2];
        let mut actual = expected.clone();
        let result = scalar(input, start, &mut expected[1..count + 1]);
        assert_eq!(selected(input, start, &mut actual[1..count + 1]), result);
        assert!(
            actual == expected,
            "backend output differs for count={count}"
        );
        assert!(actual[0] == sentinel && actual[count + 1] == sentinel);
    }

    fn compare_all<T: Word>(input: &[u8], count: usize) {
        compare(decode::<T>, input, count);
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        {
            // Exercise the deployment fallback even on machines with AVX2.
            compare::<T>(
                |input, start, output| {
                    decode_using::<T, false>(
                        input,
                        start,
                        output,
                        packing::unpack_sse2::<T>,
                        reconstruct_scalar::<T>,
                        reconstruct_bytes_scalar::<T>,
                        |_, _, _, _| None,
                    )
                },
                input,
                count,
            );
            if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
                compare::<T>(
                    |input, start, output| decode_ssse3(ssse3, input, start, output),
                    input,
                    count,
                );
            }
            if let Some(avx2) = crate::codec::backend::Avx2::detect() {
                compare::<T>(
                    |input, start, output| decode_avx2(avx2, input, start, output),
                    input,
                    count,
                );
            }
        }
    }

    fn fixtures<T: Word>() {
        let mask = T::from_u64(u64::MAX).to_u64();
        for tail in 0..=128 {
            let count = 256 + tail;
            for pattern in 0..4 {
                let mut input = vec![0xa5];
                for (index, block_count) in [128, 128, tail].into_iter().enumerate() {
                    if block_count == 0 {
                        continue;
                    }
                    let tail_shift = [T::BITS, 0, T::BITS / 2, 1][pattern];
                    let shift = [0, T::BITS / 2, tail_shift][index];
                    input.push(shift);
                    let words: Vec<T> = (0..block_count)
                        .map(|i| {
                            T::from_u64(match pattern {
                                0 => 0,
                                1 => (i as u64).wrapping_mul(0x9e3779b97f4a7c15) & mask,
                                2 => {
                                    if i % 31 == 0 {
                                        mask
                                    } else {
                                        (i % 4) as u64
                                    }
                                }
                                _ => {
                                    if i % 2 == 0 {
                                        0x1ff
                                    } else {
                                        0x3ff
                                    }
                                }
                            })
                        })
                        .collect();
                    let mut wire = vec![0; vp4::max_encoded_len::<T>(block_count).unwrap()];
                    let len = vp4::encode_block(&words, layout(block_count), &mut wire).unwrap();
                    input.extend_from_slice(&wire[..len]);
                }
                // Exact unaligned spans, block-to-block predictor carry,
                // full-width byte decoding, and all tail lengths.
                compare_all::<T>(&input[1..], count);
                if matches!(tail, 0 | 1 | 7 | 127 | 128) {
                    for end in 1..input.len() {
                        compare_all::<T>(&input[1..end], count);
                    }
                    input.push(0xa5);
                    compare_all::<T>(&input[1..], count);
                    // Invalid first shift must leave every backend's output untouched.
                    input[1] = T::BITS + 1;
                    compare_all::<T>(&input[1..], count);
                }
            }
        }
        compare_all::<T>(&[], 0);
        compare_all::<T>(&[], 1);
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    #[test]
    fn fpx_plain_fused_exact_allocation() {
        let Some(avx2) = crate::codec::backend::Avx2::detect() else {
            return;
        };
        for width in [26, 31] {
            let mask = u32::MAX >> (32 - width);
            for shift in [0, 6, 32] {
                // The offset input ends exactly at its boxed allocation; no
                // spare Vec capacity can hide a SIMD overread from Miri.
                let mut input = vec![0xa5; 3 + usize::from(width) * 16].into_boxed_slice();
                input[1] = shift;
                input[2] = width;
                let words: Vec<u32> = (0..128u32)
                    .map(|i| i.wrapping_mul(0x9e3779b9) & mask)
                    .collect();
                packing::pack(&words, width, Layout::Vertical128, &mut input[3..]).unwrap();
                compare::<u32>(
                    |input, start, output| decode_avx2(avx2, input, start, output),
                    &input[1..],
                    128,
                );
            }
        }
    }

    #[test]
    fn fpx_plain_fused_widths_match_all_shifts() {
        for width in [26, 31] {
            let mask = u32::MAX >> (32 - width);
            for shift in 0..=32 {
                let mut input = vec![0xa5];
                for block in 0..2 {
                    input.extend_from_slice(&[shift, width]);
                    let words: Vec<u32> = (0..128u32)
                        .map(|i| i.wrapping_mul(0x9e3779b9).rotate_left(block * 7) & mask)
                        .collect();
                    let begin = input.len();
                    input.resize(begin + usize::from(width) * 16, 0);
                    packing::pack(&words, width, Layout::Vertical128, &mut input[begin..]).unwrap();
                }
                compare_all::<u32>(&input[1..], 256);
                // Every cut covers untouched failing-block output, preceding
                // predictor carry and exact unaligned, unpadded input spans.
                for end in 1..input.len() {
                    compare_all::<u32>(&input[1..end], 256);
                }
                // The same plain widths use horizontal layout in short tails.
                for tail in 1..128 {
                    let mut with_tail = input.clone();
                    with_tail.extend_from_slice(&[shift, width]);
                    let words: Vec<u32> = (0..tail)
                        .map(|i| (i as u32).wrapping_mul(0x85ebca6b) & mask)
                        .collect();
                    let begin = with_tail.len();
                    with_tail.resize(begin + (tail * usize::from(width)).div_ceil(8), 0);
                    packing::pack(&words, width, Layout::Horizontal, &mut with_tail[begin..])
                        .unwrap();
                    compare_all::<u32>(&with_tail[1..], 256 + tail);
                }
            }
        }
    }

    #[test]
    fn fpx_stream_backends_match32() {
        fixtures::<u32>();
    }

    #[test]
    fn fpx_stream_backends_match64() {
        fixtures::<u64>();
    }

    #[test]
    fn fpx_wide52_blocks_preserve_shift_carry_and_tail() {
        let mut input = vec![0xa5];
        let mut expected = Vec::new();
        let start = 0xfff123456789abcdu64;
        let mut previous = start;
        for (block, (count, shift)) in [(128usize, 0u8), (128, 7), (128, 12), (7, 64)]
            .into_iter()
            .enumerate()
        {
            let words: Vec<u64> = (0..count)
                .map(|i| {
                    (i as u64 + 1)
                        .wrapping_mul(0x9e3779b97f4a7c15)
                        .rotate_left(block as u32 * 7)
                        & (u64::MAX >> 12)
                })
                .collect();
            input.extend_from_slice(&[shift, 52]);
            let begin = input.len();
            input.resize(begin + (count * 52).div_ceil(8), 0);
            let layout = if count == 128 {
                Layout::Vertical128
            } else {
                Layout::Horizontal
            };
            packing::pack(&words, 52, layout, &mut input[begin..]).unwrap();
            for word in words {
                previous ^= if shift == 64 {
                    0
                } else {
                    word.reverse_bits() >> shift
                };
                expected.push(previous);
            }
        }
        let input = input.into_boxed_slice();
        let mut actual = vec![0u64; expected.len()];
        assert_eq!(decode(&input[1..], start, &mut actual), Ok(input.len() - 1));
        assert_eq!(actual, expected);
        compare_all::<u64>(&input[1..], actual.len());
    }
}
