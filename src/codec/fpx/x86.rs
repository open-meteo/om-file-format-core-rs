use super::*;
use crate::codec::backend::{Avx2, Ssse3};
use std::arch::x86_64::*;

pub(super) fn reconstruct_avx2_checked<T: Word>(
    avx2: Avx2,
    words: &[T],
    shift: u8,
    start: T,
    output: &mut [T],
) -> Result<T> {
    let output = validate_reconstruction(words, shift, output)?;
    // SAFETY: initialized sealed u32/u64 slices contain exactly this byte
    // span; x86_64 represents both word types in little-endian order.
    let bytes = unsafe {
        core::slice::from_raw_parts(words.as_ptr().cast(), core::mem::size_of_val(words))
    };
    Ok(reconstruct_bytes(avx2, bytes, shift, start, output))
}

pub(super) fn reconstruct_bytes<T: Word>(
    _avx2: Avx2,
    bytes: &[u8],
    shift: u8,
    start: T,
    output: &mut [T],
) -> T {
    assert!(matches!(T::BITS, 32 | 64));
    assert_eq!(bytes.len(), core::mem::size_of_val(output));
    // SAFETY: the capability establishes AVX2; checked callers
    // provide <=128 sealed u32/u64 words, legal shifts and exact byte spans.
    // All loads are unaligned; no typed reference is made into input bytes.
    unsafe {
        if T::BITS == 32 && output.len() == 128 {
            if shift == 0 {
                reconstruct_avx2::<T, true, true>(bytes, shift, start, output)
            } else {
                reconstruct_avx2::<T, true, false>(bytes, shift, start, output)
            }
        } else {
            reconstruct_avx2::<T, false, false>(bytes, shift, start, output)
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn reconstruct_avx2<T: Word, const FULL32: bool, const ZERO_SHIFT: bool>(
    bytes: &[u8],
    shift: u8,
    start: T,
    output: &mut [T],
) -> T {
    // The full f32 entry fixes both spans so the vector loop needs one bound
    // and no tail handling. Other word widths and partial blocks stay generic.
    let bytes = if FULL32 { &bytes[..512] } else { bytes };
    let output = if FULL32 { &mut output[..128] } else { output };
    let table = _mm_setr_epi8(0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15);
    let table = _mm256_broadcastsi128_si256(table);
    // A second f32 lookup table places reversed low nibbles directly in the
    // high nibble, saving a shift in each vector's reversal dependency chain.
    let low_table = if T::BITS == 32 {
        _mm256_slli_epi16::<4>(table)
    } else {
        table
    };
    let mask = _mm256_set1_epi8(15);
    let order = if T::BITS == 32 {
        _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)
    } else {
        _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8)
    };
    let order = _mm256_broadcastsi128_si256(order);
    let count = _mm_cvtsi32_si128(i32::from(shift));
    let lanes = 256 / usize::from(T::BITS);
    let mut predictor = if T::BITS == 32 {
        _mm256_set1_epi32(start.to_u64() as i32)
    } else {
        _mm256_set1_epi64x(start.to_u64() as i64)
    };
    let mut reconstruct_chunk = |input: *const u8, output: *mut T| {
        // SAFETY: both loops below supply exactly 32 initialized readable or
        // writable bytes. Unaligned operations need no extra padding.
        let word = unsafe { _mm256_loadu_si256(input.cast()) };
        let word = _mm256_shuffle_epi8(word, order);
        let low = _mm256_shuffle_epi8(low_table, _mm256_and_si256(word, mask));
        let high = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16::<4>(word), mask));
        let reversed = if T::BITS == 32 {
            _mm256_or_si256(low, high)
        } else {
            _mm256_or_si256(_mm256_slli_epi16::<4>(low), high)
        };
        let mut differences = if ZERO_SHIFT {
            // The checked entry selects this only for a literal zero shift.
            reversed
        } else if T::BITS == 32 {
            _mm256_srl_epi32(reversed, count)
        } else {
            _mm256_srl_epi64(reversed, count)
        };
        if T::BITS == 32 {
            differences = _mm256_xor_si256(differences, _mm256_slli_si256::<4>(differences));
        }
        differences = _mm256_xor_si256(differences, _mm256_slli_si256::<8>(differences));
        let ends = if T::BITS == 32 {
            _mm256_shuffle_epi32::<255>(differences)
        } else {
            _mm256_unpackhi_epi64(differences, differences)
        };
        // Prefix scans above act independently in 128-bit halves. Carry
        // the low half's final difference into every upper-half lane.
        let carry = _mm256_permute2x128_si256::<0x08>(ends, ends);
        differences = _mm256_xor_si256(differences, carry);
        let values = _mm256_xor_si256(differences, predictor);
        unsafe { _mm256_storeu_si256(output.cast(), values) };
        predictor = if T::BITS == 32 {
            _mm256_permutevar8x32_epi32(values, _mm256_set1_epi32(7))
        } else {
            _mm256_permute4x64_epi64::<255>(values)
        };
    };
    if FULL32 {
        for index in 0..16 {
            // SAFETY: the narrowed full spans are exactly 512 bytes and 128
            // u32 words. Each index selects one disjoint eight-word vector.
            unsafe {
                reconstruct_chunk(
                    bytes.as_ptr().add(index * 32),
                    output.as_mut_ptr().add(index * 8),
                );
            }
        }
        T::from_u64(_mm_cvtsi128_si64(_mm256_castsi256_si128(predictor)) as u64)
    } else {
        let mut inputs = bytes.chunks_exact(32);
        let mut outputs = output.chunks_exact_mut(lanes);
        for (input, output) in inputs.by_ref().zip(outputs.by_ref()) {
            reconstruct_chunk(input.as_ptr(), output.as_mut_ptr());
        }
        let last = T::from_u64(_mm_cvtsi128_si64(_mm256_castsi256_si128(predictor)) as u64);
        reconstruct_bytes_scalar(inputs.remainder(), shift, last, outputs.into_remainder())
    }
}

// The capability establishes SSSE3 before entering this checked wrapper.
// FPX callers instantiate only sealed u32/u64 words.
pub(super) fn reconstruct<T: Word>(
    ssse3: Ssse3,
    words: &[T],
    shift: u8,
    start: T,
    output: &mut [T],
) -> Result<T> {
    let output = validate_reconstruction(words, shift, output)?;
    // SAFETY: initialized sealed u32/u64 slices contain exactly this byte
    // span; x86_64 represents both word types in little-endian order.
    let bytes = unsafe {
        core::slice::from_raw_parts(words.as_ptr().cast(), core::mem::size_of_val(words))
    };
    Ok(reconstruct_bytes_ssse3(ssse3, bytes, shift, start, output))
}

pub(super) fn reconstruct_bytes_ssse3<T: Word>(
    _ssse3: Ssse3,
    bytes: &[u8],
    shift: u8,
    start: T,
    output: &mut [T],
) -> T {
    assert!(matches!(T::BITS, 32 | 64));
    assert_eq!(bytes.len(), core::mem::size_of_val(output));
    // SAFETY: the capability establishes SSSE3; checked callers
    // provide <=128 sealed u32/u64 words, legal shifts and exact byte spans.
    // Unaligned loads do not construct typed references into input bytes.
    unsafe { reconstruct_ssse3(bytes, shift, start, output) }
}

#[target_feature(enable = "ssse3")]
unsafe fn reconstruct_ssse3<T: Word>(bytes: &[u8], shift: u8, start: T, output: &mut [T]) -> T {
    let nibble_reverse = _mm_setr_epi8(0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15);
    let nibble_mask = _mm_set1_epi8(15);
    let byte_order = if T::BITS == 32 {
        _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)
    } else {
        _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8)
    };
    let shift_count = _mm_cvtsi32_si128(i32::from(shift));
    let lanes = 128 / usize::from(T::BITS);
    let mut input_chunks = bytes.chunks_exact(16);
    let mut output_chunks = output.chunks_exact_mut(lanes);
    let mut predictor = if T::BITS == 32 {
        _mm_set1_epi32(start.to_u64() as i32)
    } else {
        _mm_set1_epi64x(start.to_u64() as i64)
    };
    for (input, output) in input_chunks.by_ref().zip(output_chunks.by_ref()) {
        // SAFETY: exact chunks contain 16 initialized bytes for u32/u64;
        // unaligned accesses require no additional alignment or padding.
        let word = unsafe { _mm_loadu_si128(input.as_ptr().cast()) };
        // Reverse byte order before the two nibble lookups. Doing this
        // afterward lets LLVM distribute the byte shuffle over the OR,
        // adding a redundant shuffle to each vector iteration.
        let word = _mm_shuffle_epi8(word, byte_order);
        let low = _mm_shuffle_epi8(nibble_reverse, _mm_and_si128(word, nibble_mask));
        let high = _mm_shuffle_epi8(
            nibble_reverse,
            _mm_and_si128(_mm_srli_epi16::<4>(word), nibble_mask),
        );
        let reversed = _mm_or_si128(_mm_slli_epi16::<4>(low), high);
        // SIMD logical shifts produce zero for the legal word-width shift.
        let mut differences = if T::BITS == 32 {
            _mm_srl_epi32(reversed, shift_count)
        } else {
            _mm_srl_epi64(reversed, shift_count)
        };
        if T::BITS == 32 {
            differences = _mm_xor_si128(differences, _mm_slli_si128::<4>(differences));
        }
        differences = _mm_xor_si128(differences, _mm_slli_si128::<8>(differences));
        let values = _mm_xor_si128(differences, predictor);
        unsafe { _mm_storeu_si128(output.as_mut_ptr().cast(), values) };
        predictor = if T::BITS == 32 {
            _mm_shuffle_epi32::<255>(values)
        } else {
            _mm_unpackhi_epi64(values, values)
        };
    }
    let last = T::from_u64(_mm_cvtsi128_si64(predictor) as u64);
    reconstruct_bytes_scalar(
        input_chunks.remainder(),
        shift,
        last,
        output_chunks.into_remainder(),
    )
}

// Selected once per stream, only for sealed u32/u64 words on AVX2 machines.
pub(super) fn transform<T: Word>(_avx2: Avx2, block: &[T], start: T, words: &mut [T]) -> u8 {
    assert!(T::BITS == 32 || T::BITS == 64);
    assert_eq!(block.len(), words.len());
    // SAFETY: the capability establishes AVX2. Sealed Word restricts
    // elements to initialized u32/u64 values with their original alignment.
    unsafe { transform_avx2(block, start, words) }
}

#[target_feature(enable = "avx2")]
unsafe fn transform_avx2<T: Word>(block: &[T], start: T, words: &mut [T]) -> u8 {
    let Some((&first, tail)) = block.split_first() else {
        return T::BITS;
    };
    words[0] = T::from_u64(first.to_u64() ^ start.to_u64());
    let mut union = words[0];
    let lanes = 256 / usize::from(T::BITS);
    let mut vector_union = _mm256_setzero_si256();
    let mut current = tail.chunks_exact(lanes);
    let mut previous = block[..block.len() - 1].chunks_exact(lanes);
    let mut differences = words[1..].chunks_exact_mut(lanes);
    for ((current, previous), out) in current
        .by_ref()
        .zip(previous.by_ref())
        .zip(differences.by_ref())
    {
        // SAFETY: each exact chunk contains 32 initialized bytes;
        // shifted input loads stay inside the original block, including tails.
        let xor = unsafe {
            _mm256_xor_si256(
                _mm256_loadu_si256(current.as_ptr().cast()),
                _mm256_loadu_si256(previous.as_ptr().cast()),
            )
        };
        vector_union = _mm256_or_si256(vector_union, xor);
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), xor) };
    }
    for ((&current, &previous), out) in current
        .remainder()
        .iter()
        .zip(previous.remainder())
        .zip(differences.into_remainder())
    {
        *out = T::from_u64(current.to_u64() ^ previous.to_u64());
        union = T::from_u64(union.to_u64() | out.to_u64());
    }
    let folded = _mm_or_si128(
        _mm256_castsi256_si128(vector_union),
        _mm256_extracti128_si256::<1>(vector_union),
    );
    let folded = _mm_or_si128(folded, _mm_srli_si128::<8>(folded));
    if T::BITS == 32 {
        let folded = _mm_or_si128(folded, _mm_srli_si128::<4>(folded));
        union = T::from_u64(union.to_u64() | u64::from(_mm_cvtsi128_si32(folded) as u32));
    } else {
        union = T::from_u64(union.to_u64() | _mm_cvtsi128_si64(folded) as u64);
    }
    let shift = if T::BITS == 32 {
        (union.to_u64() as u32).leading_zeros()
    } else {
        union.to_u64().leading_zeros()
    };
    let count = _mm_cvtsi32_si128(shift as i32);
    let table = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15,
    ));
    let mask = _mm256_set1_epi8(15);
    let order = if T::BITS == 32 {
        _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)
    } else {
        _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8)
    };
    let order = _mm256_broadcastsi128_si256(order);
    let mut chunks = words.chunks_exact_mut(lanes);
    for chunk in chunks.by_ref() {
        // SAFETY: exact initialized 32-byte chunk supports unaligned access.
        let word = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
        let word = _mm256_shuffle_epi8(word, order);
        let low = _mm256_shuffle_epi8(table, _mm256_and_si256(word, mask));
        let high = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16::<4>(word), mask));
        let reversed = _mm256_or_si256(_mm256_slli_epi16::<4>(low), high);
        // reverse(x << shift) == reverse(x) >> shift; SIMD defines width shifts.
        let transformed = if T::BITS == 32 {
            _mm256_srl_epi32(reversed, count)
        } else {
            _mm256_srl_epi64(reversed, count)
        };
        unsafe { _mm256_storeu_si256(chunk.as_mut_ptr().cast(), transformed) };
    }
    for word in chunks.into_remainder() {
        let reversed = if T::BITS == 32 {
            u64::from(
                (word.to_u64() as u32)
                    .reverse_bits()
                    .checked_shr(shift)
                    .unwrap_or(0),
            )
        } else {
            word.to_u64().reverse_bits().checked_shr(shift).unwrap_or(0)
        };
        *word = T::from_u64(reversed);
    }
    shift as u8
}

// Only measured narrow plain representations use this path. Other widths,
// exception modes, word types and tails retain the shared VP4 decoder.
pub(super) fn reconstruct_plain<T: Word>(
    _avx2: Avx2,
    input: &[u8],
    shift: u8,
    start: T,
    output: &mut [T],
) -> Option<Result<(usize, T)>> {
    if T::BITS != 32 || output.len() != 128 {
        return None;
    }
    let width = *input.first()?;
    if !matches!(width, 26 | 31) {
        return None;
    }
    let consumed = 1 + usize::from(width) * 16;
    let Some(bytes) = input.get(1..consumed) else {
        return Some(Err(Error::Truncated));
    };
    assert!(shift <= 32);
    // SAFETY: the capability proves AVX2. Sealed T is u32, output contains
    // exactly 128 initialized words, and bytes contains exactly 16*width
    // readable bytes. Validate the whole span before modifying any output.
    let predictor = unsafe {
        match width {
            26 => reconstruct_plain32::<26>(
                bytes,
                shift,
                start.to_u64() as u32,
                output.as_mut_ptr().cast(),
            ),
            31 => reconstruct_plain32::<31>(
                bytes,
                shift,
                start.to_u64() as u32,
                output.as_mut_ptr().cast(),
            ),
            _ => unreachable!(),
        }
    };
    Some(Ok((consumed, T::from_u64(u64::from(predictor)))))
}

// Safety: AVX2 and exactly 16*B readable bytes; ROW is below 32 and B is
// 26 or 31. A crossing field necessarily has a complete following group.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn plain_row<const B: usize, const ROW: usize>(input: *const u8) -> __m128i {
    let bit = ROW * B;
    let low = unsafe { _mm_loadu_si128(input.add(bit / 32 * 16).cast()) };
    let mut value = _mm_srl_epi32(low, _mm_cvtsi32_si128((bit % 32) as i32));
    if bit % 32 + B > 32 {
        let high = unsafe { _mm_loadu_si128(input.add((bit / 32 + 1) * 16).cast()) };
        value = _mm_or_si128(
            value,
            _mm_sll_epi32(high, _mm_cvtsi32_si128((32 - bit % 32) as i32)),
        );
    }
    _mm_and_si128(value, _mm_set1_epi32((u32::MAX >> (32 - B)) as i32))
}

// Safety: AVX2, B is 26 or 31, input has exactly 16*B bytes and output
// points to 128 writable u32 words, disjoint from input; shift <=32.
#[target_feature(enable = "avx2")]
unsafe fn reconstruct_plain32<const B: usize>(
    input: &[u8],
    shift: u8,
    start: u32,
    output: *mut u32,
) -> u32 {
    let table = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15,
    ));
    let low_table = _mm256_slli_epi16::<4>(table);
    let mask = _mm256_set1_epi8(15);
    let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
    ));
    let count = _mm_cvtsi32_si128(i32::from(shift));
    let mut predictor = _mm256_set1_epi32(start as i32);
    // Constant row offsets expose immediate shifts and avoid a scratch array.
    macro_rules! pairs {
        ($($row:literal),*) => {$(
            // SAFETY: rows 0..32 consume complete groups within 16*B bytes;
            // each pair writes exactly eight of the 128 destination words.
            unsafe {
                let low = plain_row::<B, $row>(input.as_ptr());
                let high = plain_row::<B, { $row + 1 }>(input.as_ptr());
                let word = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high);
                let word = _mm256_shuffle_epi8(word, order);
                let low = _mm256_shuffle_epi8(low_table, _mm256_and_si256(word, mask));
                let high = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16::<4>(word), mask));
                let reversed = _mm256_or_si256(low, high);
                let mut differences = _mm256_srl_epi32(reversed, count);
                differences = _mm256_xor_si256(differences, _mm256_slli_si256::<4>(differences));
                differences = _mm256_xor_si256(differences, _mm256_slli_si256::<8>(differences));
                let ends = _mm256_shuffle_epi32::<255>(differences);
                let carry = _mm256_permute2x128_si256::<0x08>(ends, ends);
                let values = _mm256_xor_si256(_mm256_xor_si256(differences, carry), predictor);
                _mm256_storeu_si256(output.add($row * 4).cast(), values);
                predictor = _mm256_permutevar8x32_epi32(values, _mm256_set1_epi32(7));
            }
        )*};
    }
    pairs!(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    _mm_cvtsi128_si32(_mm256_castsi256_si128(predictor)) as u32
}
