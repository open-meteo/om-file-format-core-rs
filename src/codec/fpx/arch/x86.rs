use super::*;
use crate::codec::backend::{Avx2, Ssse3};
use crate::codec::x86::{load128, load256, store128, store256};
use core::arch::x86_64::*;

use crate::codec::rows::x86::{prefix_xor, reverse128, reverse_shift, xor_local};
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
            prefix_xor::<T>(reverse_shift::<T>(load256(input), count), &mut predictor),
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
        let differences = if T::BITS == 32 {
            xor_local(word, shift_count)
        } else {
            let d = _mm_srl_epi64(reverse128::<u64>(word), shift_count);
            _mm_xor_si128(d, _mm_slli_si128::<8>(d))
        };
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
            decode_using::<T>(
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
        decode_using::<T>(
            input,
            start,
            output,
            packing::unpack_portable::<T>,
            move |words, shift, start, output| self.reconstruct_fpx(words, shift, start, output),
            move |bytes, shift, start, output| {
                self.reconstruct_fpx_bytes(bytes, shift, start, output)
            },
        )
    }
}
