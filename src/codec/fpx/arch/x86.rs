use super::*;
use crate::codec::backend::{Avx2, Ssse3};
use crate::codec::x86::{load128, load256, store128, store256, vertical_row32};
use core::arch::x86_64::*;

const NIBBLES: [u8; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];

#[inline]
fn order<T: Word>() -> __m128i {
    if T::BITS == 32 {
        load128(&[3u8, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12])
    } else {
        load128(&[7u8, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8])
    }
}

impl Avx2 {
    pub(in crate::codec::fpx) fn reconstruct_fpx<T: Word>(
        self,
        words: &[T],
        shift: u8,
        start: T,
        output: &mut [T],
    ) -> Result<T> {
        let (bytes, output) = reconstruction_spans(words, shift, output)?;
        Ok(self.reconstruct_fpx_bytes(bytes, shift, start, output))
    }

    pub(in crate::codec::fpx) fn reconstruct_fpx_bytes<T: Word>(
        self,
        bytes: &[u8],
        shift: u8,
        start: T,
        output: &mut [T],
    ) -> T {
        assert!(matches!(T::BITS, 32 | 64));
        assert_eq!(bytes.len(), core::mem::size_of_val(output));
        // SAFETY: the capability establishes AVX2.
        unsafe { reconstruct_avx2(bytes, shift, start, output) }
    }
}

// Reverse each word by reversing its byte order and swapping reversed nibbles.
// A second lookup table puts the low nibble directly in the upper four bits.
#[inline]
#[target_feature(enable = "avx2")]
fn reverse_shift<T: Word>(word: __m256i, count: __m128i) -> __m256i {
    let table = _mm256_broadcastsi128_si256(load128(&NIBBLES));
    let mask = _mm256_set1_epi8(15);
    let word = _mm256_shuffle_epi8(word, _mm256_broadcastsi128_si256(order::<T>()));
    let low = _mm256_shuffle_epi8(_mm256_slli_epi16::<4>(table), _mm256_and_si256(word, mask));
    let high = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16::<4>(word), mask));
    let reversed = _mm256_or_si256(low, high);
    if T::BITS == 32 {
        _mm256_srl_epi32(reversed, count)
    } else {
        _mm256_srl_epi64(reversed, count)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn reconstruct_vector<T: Word>(word: __m256i, count: __m128i, predictor: &mut __m256i) -> __m256i {
    let mut differences = reverse_shift::<T>(word, count);
    if T::BITS == 32 {
        differences = _mm256_xor_si256(differences, _mm256_slli_si256::<4>(differences));
    }
    differences = _mm256_xor_si256(differences, _mm256_slli_si256::<8>(differences));
    // Both halves scan independently. Propagate the last low lane to the upper half.
    let ends = if T::BITS == 32 {
        _mm256_shuffle_epi32::<255>(differences)
    } else {
        _mm256_unpackhi_epi64(differences, differences)
    };
    let carry = _mm256_permute2x128_si256::<0x08>(ends, ends);
    let values = _mm256_xor_si256(_mm256_xor_si256(differences, carry), *predictor);
    *predictor = if T::BITS == 32 {
        _mm256_permutevar8x32_epi32(values, _mm256_set1_epi32(7))
    } else {
        _mm256_permute4x64_epi64::<255>(values)
    };
    values
}

#[target_feature(enable = "avx2")]
fn reconstruct_avx2<T: Word>(bytes: &[u8], shift: u8, start: T, output: &mut [T]) -> T {
    let count = _mm_cvtsi32_si128(i32::from(shift));
    let mut predictor = if T::BITS == 32 {
        _mm256_set1_epi32(start.to_u64() as i32)
    } else {
        _mm256_set1_epi64x(start.to_u64() as i64)
    };
    let (inputs, tail) = bytes.as_chunks::<32>();
    let mut outputs = output.chunks_exact_mut(256 / usize::from(T::BITS));
    for (input, out) in inputs.iter().zip(outputs.by_ref()) {
        store256(
            out,
            reconstruct_vector::<T>(load256(input), count, &mut predictor),
        );
    }
    let last = T::from_u64(_mm_cvtsi128_si64(_mm256_castsi256_si128(predictor)) as u64);
    reconstruct_bytes_scalar(tail, shift, last, outputs.into_remainder())
}

// The capability establishes SSSE3 before entering this checked wrapper.
// FPX callers instantiate only sealed u32/u64 words.
impl Ssse3 {
    pub(in crate::codec::fpx) fn reconstruct_fpx<T: Word>(
        self,
        words: &[T],
        shift: u8,
        start: T,
        output: &mut [T],
    ) -> Result<T> {
        let (bytes, output) = reconstruction_spans(words, shift, output)?;
        Ok(self.reconstruct_fpx_bytes(bytes, shift, start, output))
    }

    pub(in crate::codec::fpx) fn reconstruct_fpx_bytes<T: Word>(
        self,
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
}

#[target_feature(enable = "ssse3")]
fn reconstruct_ssse3<T: Word>(bytes: &[u8], shift: u8, start: T, output: &mut [T]) -> T {
    let nibble_reverse = load128(&NIBBLES);
    let nibble_mask = _mm_set1_epi8(15);
    let byte_order = order::<T>();
    let shift_count = _mm_cvtsi32_si128(i32::from(shift));
    let lanes = 128 / usize::from(T::BITS);
    let (input_chunks, tail) = bytes.as_chunks::<16>();
    let mut output_chunks = output.chunks_exact_mut(lanes);
    let mut predictor = if T::BITS == 32 {
        _mm_set1_epi32(start.to_u64() as i32)
    } else {
        _mm_set1_epi64x(start.to_u64() as i64)
    };
    for (input, output) in input_chunks.iter().zip(output_chunks.by_ref()) {
        let word = load128(input);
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
        store128(output, values);
        predictor = if T::BITS == 32 {
            _mm_shuffle_epi32::<255>(values)
        } else {
            _mm_unpackhi_epi64(values, values)
        };
    }
    let last = T::from_u64(_mm_cvtsi128_si64(predictor) as u64);
    reconstruct_bytes_scalar(tail, shift, last, output_chunks.into_remainder())
}

// Selected once per stream, only for sealed u32/u64 words on AVX2 machines.
impl Avx2 {
    pub(in crate::codec::fpx) fn transform_fpx<T: Word>(
        self,
        block: &[T],
        start: T,
        words: &mut [T],
    ) -> u8 {
        assert!(T::BITS == 32 || T::BITS == 64);
        assert_eq!(block.len(), words.len());
        // SAFETY: the capability establishes AVX2. Sealed Word restricts
        // elements to initialized u32/u64 values with their original alignment.
        unsafe { transform_avx2(block, start, words) }
    }
}

#[target_feature(enable = "avx2")]
fn transform_avx2<T: Word>(block: &[T], start: T, words: &mut [T]) -> u8 {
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
        let xor = _mm256_xor_si256(load256(current), load256(previous));
        vector_union = _mm256_or_si256(vector_union, xor);
        store256(out, xor);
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
    if union == T::default() {
        return T::BITS;
    }
    let shift = if T::BITS == 32 {
        (union.to_u64() as u32).leading_zeros()
    } else {
        union.to_u64().leading_zeros()
    };
    let count = _mm_cvtsi32_si128(shift as i32);
    let mut chunks = words.chunks_exact_mut(lanes);
    for chunk in chunks.by_ref() {
        let transformed = reverse_shift::<T>(load256(chunk), count);
        store256(chunk, transformed);
    }
    for word in chunks.into_remainder() {
        *word = T::from_u64(reverse::<T>(word.to_u64()).checked_shr(shift).unwrap_or(0));
    }
    shift as u8
}

// Return None for blocks that need the shared VP4 decoder.
impl Avx2 {
    fn reconstruct_fpx_plain<T: Word>(
        self,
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
        let rows = bytes.as_chunks::<16>().0;
        let output = output.as_chunks_mut::<8>().0.try_into().unwrap();
        // SAFETY: the capability proves AVX2.
        let last = unsafe {
            match width {
                26 => reconstruct_plain32::<T, 26>(rows.try_into().unwrap(), shift, start, output),
                31 => reconstruct_plain32::<T, 31>(rows.try_into().unwrap(), shift, start, output),
                _ => unreachable!(),
            }
        };
        Some(Ok((consumed, last)))
    }
}

#[target_feature(enable = "avx2")]
fn reconstruct_plain32<T: Word, const B: usize>(
    input: &[[u8; 16]; B],
    shift: u8,
    start: T,
    output: &mut [[T; 8]; 16],
) -> T {
    let count = _mm_cvtsi32_si128(i32::from(shift));
    let mut predictor = _mm256_set1_epi32(start.to_u64() as i32);
    macro_rules! pairs {
        ($($row:literal),*) => {$(
            let low=vertical_row32(input,$row);
            let high=vertical_row32(input,$row+1);
            let values=reconstruct_vector::<T>(_mm256_set_m128i(high,low),count,&mut predictor);
            store256(&mut output[$row/2],values);
        )*};
    }
    pairs!(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    T::from_u64(_mm_cvtsi128_si32(_mm256_castsi256_si128(predictor)) as u32 as u64)
}

impl Avx2 {
    pub(in crate::codec::fpx) fn decode_fpx<T: Word>(
        self,
        input: &[u8],
        start: T,
        output: &mut [T],
    ) -> Result<usize> {
        // Keep the parser and reconstruction in the same feature context so LLVM
        // can inline the vector scan and specialize the bitmap fallback.
        #[target_feature(enable = "avx2")]
        fn stream<T: Word>(avx2: Avx2, input: &[u8], start: T, output: &mut [T]) -> Result<usize> {
            decode_using::<T, true>(
                input,
                start,
                output,
                move |input, width, layout, output| avx2.unpack(input, width, layout, output),
                move |words, shift, start, output| {
                    avx2.reconstruct_fpx(words, shift, start, output)
                },
                move |bytes, shift, start, output| {
                    avx2.reconstruct_fpx_bytes(bytes, shift, start, output)
                },
                move |input, shift, start, output| {
                    avx2.reconstruct_fpx_plain(input, shift, start, output)
                },
            )
        }
        // SAFETY: the capability establishes AVX2 for the whole stream.
        unsafe { stream(self, input, start, output) }
    }
}
impl Ssse3 {
    pub(in crate::codec::fpx) fn decode_fpx<T: Word>(
        self,
        input: &[u8],
        start: T,
        output: &mut [T],
    ) -> Result<usize> {
        decode_using::<T, false>(
            input,
            start,
            output,
            packing::unpack_sse2::<T>,
            move |words, shift, start, output| self.reconstruct_fpx(words, shift, start, output),
            move |bytes, shift, start, output| {
                self.reconstruct_fpx_bytes(bytes, shift, start, output)
            },
            |_, _, _, _| None,
        )
    }
}
