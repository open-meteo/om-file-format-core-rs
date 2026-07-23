//! Narrow x86 kernels for horizontal widths LLVM does not vectorize well.

use core::arch::x86_64::*;

/// Pack width-one horizontal blocks with AVX2 sign-bit extraction.
///
/// # Safety
///
/// The slices must contain the same number of complete horizontal blocks and
/// the CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn pack_b1_stream(input: &[u32], output: &mut [u8]) {
    debug_assert_eq!(input.len() % 32, 0);
    debug_assert_eq!(output.len(), input.len() / 8);
    for block in 0..input.len() / 32 {
        let source = input.as_ptr().add(block * 32).cast::<__m256i>();
        let mut packed = 0u32;
        for lane in 0..4 {
            let values = _mm256_loadu_si256(source.add(lane));
            let bits = _mm256_slli_epi32::<31>(values);
            packed |= (_mm256_movemask_ps(_mm256_castsi256_ps(bits)) as u32) << (lane * 8);
        }
        output
            .as_mut_ptr()
            .add(block * 4)
            .cast::<u32>()
            .write_unaligned(packed.to_le());
    }
}

#[inline(always)]
unsafe fn select_u32_as_u64(source0: __m512i, indexes: __m512i, source1: __m512i) -> __m512i {
    _mm512_cvtepu32_epi64(_mm512_castsi512_si256(_mm512_permutex2var_epi32(
        source0, indexes, source1,
    )))
}

/// Pack the first eight 64-bit output words of a high-width horizontal block
/// from two register-resident input vectors.
#[inline(always)]
unsafe fn pack_high_first8<const B: u32>(source0: __m512i, source1: __m512i) -> __m512i {
    macro_rules! lane {
        ($word:literal, first) => {
            ($word * 64 / B as usize) as i32
        };
        ($word:literal, offset) => {
            ($word * 64 % B as usize) as i64
        };
        ($word:literal, $next:literal, shift) => {
            ($next * B as usize - ($word * 64 % B as usize)) as i64
        };
    }
    let indexes = _mm512_setr_epi32(
        lane!(0, first),
        lane!(1, first),
        lane!(2, first),
        lane!(3, first),
        lane!(4, first),
        lane!(5, first),
        lane!(6, first),
        lane!(7, first),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    );
    let offsets = _mm512_setr_epi64(
        lane!(0, offset),
        lane!(1, offset),
        lane!(2, offset),
        lane!(3, offset),
        lane!(4, offset),
        lane!(5, offset),
        lane!(6, offset),
        lane!(7, offset),
    );
    let mut packed = _mm512_srlv_epi64(select_u32_as_u64(source0, indexes, source1), offsets);
    macro_rules! append {
        ($next:literal) => {{
            let shifts = _mm512_setr_epi64(
                lane!(0, $next, shift),
                lane!(1, $next, shift),
                lane!(2, $next, shift),
                lane!(3, $next, shift),
                lane!(4, $next, shift),
                lane!(5, $next, shift),
                lane!(6, $next, shift),
                lane!(7, $next, shift),
            );
            let mut mask = 0u8;
            for word in 0..8 {
                let offset = word * 64 % B as usize;
                if $next * B as usize - offset < 64 {
                    mask |= 1 << word;
                }
            }
            let values = select_u32_as_u64(
                source0,
                _mm512_add_epi32(indexes, _mm512_set1_epi32($next)),
                source1,
            );
            packed = _mm512_or_si512(
                packed,
                _mm512_maskz_sllv_epi64(__mmask8::from(mask), values, shifts),
            );
        }};
    }
    append!(1);
    append!(2);
    append!(3);
    append!(4);
    packed
}

/// Pack complete horizontal blocks for high widths whose portable
/// auto-vectorized form otherwise contains gathers.
///
/// # Safety
///
/// `B` must be in 19..=22, the slices must contain the same number of complete
/// blocks, and the CPU must support AVX-512F.
#[target_feature(enable = "avx512f")]
pub unsafe fn pack_high_stream<const B: u32>(input: &[u32], output: &mut [u8]) {
    debug_assert!((19..=22).contains(&B));
    debug_assert_eq!(input.len() % 32, 0);
    debug_assert_eq!(output.len(), input.len() * B as usize / 8);
    for block in 0..input.len() / 32 {
        let source = input.as_ptr().add(block * 32);
        let destination = output.as_mut_ptr().add(block * B as usize * 4);
        let source0 = _mm512_loadu_si512(source.cast());
        let source1 = _mm512_loadu_si512(source.add(16).cast());
        _mm512_storeu_si512(destination.cast(), pack_high_first8::<B>(source0, source1));
        for word in 8..B as usize / 2 {
            let start = word * 64;
            let first = start / B as usize;
            let offset = start % B as usize;
            let mut packed = (source.add(first).read() as u64) >> offset;
            let mut shift = B as usize - offset;
            let mut next = 1;
            while shift < 64 {
                packed |= (source.add(first + next).read() as u64) << shift;
                shift += B as usize;
                next += 1;
            }
            destination
                .add(word * 8)
                .cast::<u64>()
                .write_unaligned(packed.to_le());
        }
        if B & 1 != 0 {
            let word = B as usize / 2;
            let start = word * 64;
            let first = start / B as usize;
            let offset = start % B as usize;
            let mut packed = (source.add(first).read() as u64) >> offset;
            let mut shift = B as usize - offset;
            let mut next = 1;
            while shift < 32 {
                packed |= (source.add(first + next).read() as u64) << shift;
                shift += B as usize;
                next += 1;
            }
            destination
                .add(word * 8)
                .cast::<u32>()
                .write_unaligned((packed as u32).to_le());
        }
    }
}

/// Pack width-23 blocks with one vectorized group and a short scalar tail.
///
/// # Safety
///
/// The slices must contain complete horizontal blocks and the CPU must support
/// AVX-512F.
#[target_feature(enable = "avx512f")]
pub unsafe fn pack_b23_stream(input: &[u32], output: &mut [u8]) {
    debug_assert_eq!(input.len() % 32, 0);
    debug_assert_eq!(output.len(), input.len() * 23 / 8);
    let first = _mm512_setr_epi32(0, 2, 5, 8, 11, 13, 16, 19, 0, 0, 0, 0, 0, 0, 0, 0);
    let offsets = _mm512_setr_epi64(0, 18, 13, 8, 3, 21, 16, 11);
    let shifts1 = _mm512_setr_epi64(23, 5, 10, 15, 20, 2, 7, 12);
    let shifts2 = _mm512_setr_epi64(46, 28, 33, 38, 43, 25, 30, 35);
    let shifts3 = _mm512_setr_epi64(69, 51, 56, 61, 66, 48, 53, 58);
    for block in 0..input.len() / 32 {
        let source = input.as_ptr().add(block * 32);
        let destination = output.as_mut_ptr().add(block * 92);
        let source0 = _mm512_loadu_si512(source.cast());
        let source1 = _mm512_loadu_si512(source.add(16).cast());
        let values0 = select_u32_as_u64(source0, first, source1);
        let values1 = select_u32_as_u64(
            source0,
            _mm512_add_epi32(first, _mm512_set1_epi32(1)),
            source1,
        );
        let values2 = select_u32_as_u64(
            source0,
            _mm512_add_epi32(first, _mm512_set1_epi32(2)),
            source1,
        );
        let values3 = select_u32_as_u64(
            source0,
            _mm512_add_epi32(first, _mm512_set1_epi32(3)),
            source1,
        );
        let packed = _mm512_or_si512(
            _mm512_or_si512(
                _mm512_srlv_epi64(values0, offsets),
                _mm512_sllv_epi64(values1, shifts1),
            ),
            _mm512_or_si512(
                _mm512_sllv_epi64(values2, shifts2),
                _mm512_sllv_epi64(values3, shifts3),
            ),
        );
        _mm512_storeu_si512(destination.cast(), packed);
        destination.add(64).cast::<u64>().write_unaligned(
            ((source.add(22).read() as u64) >> 6
                | (source.add(23).read() as u64) << 17
                | (source.add(24).read() as u64) << 40
                | (source.add(25).read() as u64) << 63)
                .to_le(),
        );
        destination.add(72).cast::<u64>().write_unaligned(
            ((source.add(25).read() as u64) >> 1
                | (source.add(26).read() as u64) << 22
                | (source.add(27).read() as u64) << 45)
                .to_le(),
        );
        destination.add(80).cast::<u64>().write_unaligned(
            ((source.add(27).read() as u64) >> 19
                | (source.add(28).read() as u64) << 4
                | (source.add(29).read() as u64) << 27
                | (source.add(30).read() as u64) << 50)
                .to_le(),
        );
        destination.add(88).cast::<u32>().write_unaligned(
            (((source.add(30).read() as u64) >> 14 | (source.add(31).read() as u64) << 9) as u32)
                .to_le(),
        );
    }
}

#[inline(always)]
unsafe fn load128(input: *const u8) -> __m128i {
    _mm_loadu_si128(input.cast())
}

#[inline(always)]
unsafe fn padded_12(input: *const u8) -> __m128i {
    let low = _mm_loadl_epi64(input.cast());
    let high = _mm_cvtsi32_si128(input.add(8).cast::<i32>().read_unaligned());
    _mm_or_si128(low, _mm_slli_si128::<8>(high))
}

#[inline(always)]
unsafe fn decode8(source: __m128i, shuffle: __m256i, shifts: __m256i, mask: i32) -> __m256i {
    let lanes = _mm256_broadcastsi128_si256(source);
    let gathered = _mm256_shuffle_epi8(lanes, shuffle);
    _mm256_and_si256(_mm256_srlv_epi32(gathered, shifts), _mm256_set1_epi32(mask))
}

#[inline(always)]
unsafe fn decode8_b3(source: __m128i) -> __m256i {
    let shuffle = _mm256_setr_epi8(
        0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 4, 5, 2, 3,
        4, 5,
    );
    let shifts = _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5);
    decode8(source, shuffle, shifts, 0x7)
}

#[inline(always)]
unsafe fn decode8_b5(source: __m128i) -> __m256i {
    let shuffle = _mm256_setr_epi8(
        0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6, 3, 4, 5, 6, 4, 5,
        6, 7,
    );
    let shifts = _mm256_setr_epi32(0, 5, 2, 7, 4, 1, 6, 3);
    decode8(source, shuffle, shifts, 0x1f)
}

#[inline(always)]
unsafe fn decode8_b12(source: __m128i) -> __m256i {
    let shuffle = _mm256_setr_epi8(
        0, 1, 2, 3, 1, 2, 3, 4, 3, 4, 5, 6, 4, 5, 6, 7, 6, 7, 8, 9, 7, 8, 9, 10, 9, 10, 11, 12, 10,
        11, 12, 13,
    );
    let shifts = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
    decode8(source, shuffle, shifts, 0xfff)
}

#[inline(always)]
unsafe fn decode8_b24(low: __m128i, high: __m128i) -> __m256i {
    let lanes = _mm256_set_m128i(high, low);
    let shuffle = _mm256_setr_epi8(
        0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11, 12, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9,
        10, 11, 12,
    );
    _mm256_and_si256(
        _mm256_shuffle_epi8(lanes, shuffle),
        _mm256_set1_epi32(0x00ff_ffff),
    )
}

#[inline(always)]
unsafe fn unpack_block_b3(input: *const u8, output: *mut u32) {
    let source = padded_12(input);
    _mm256_storeu_si256(output.cast(), decode8_b3(source));
    _mm256_storeu_si256(
        output.add(8).cast(),
        decode8_b3(_mm_srli_si128::<3>(source)),
    );
    _mm256_storeu_si256(
        output.add(16).cast(),
        decode8_b3(_mm_srli_si128::<6>(source)),
    );
    _mm256_storeu_si256(
        output.add(24).cast(),
        decode8_b3(_mm_srli_si128::<9>(source)),
    );
}

#[inline(always)]
unsafe fn unpack_block_b5(input: *const u8, output: *mut u32) {
    let source0 = load128(input);
    let source1 = load128(input.add(4));
    _mm256_storeu_si256(output.cast(), decode8_b5(source0));
    _mm256_storeu_si256(
        output.add(8).cast(),
        decode8_b5(_mm_srli_si128::<5>(source0)),
    );
    _mm256_storeu_si256(
        output.add(16).cast(),
        decode8_b5(_mm_srli_si128::<6>(source1)),
    );
    _mm256_storeu_si256(
        output.add(24).cast(),
        decode8_b5(_mm_srli_si128::<11>(source1)),
    );
}

#[inline(always)]
unsafe fn unpack_block_b12(input: *const u8, output: *mut u32) {
    _mm256_storeu_si256(output.cast(), decode8_b12(load128(input)));
    _mm256_storeu_si256(output.add(8).cast(), decode8_b12(load128(input.add(12))));
    _mm256_storeu_si256(output.add(16).cast(), decode8_b12(load128(input.add(24))));
    let tail = _mm_srli_si128::<4>(load128(input.add(32)));
    _mm256_storeu_si256(output.add(24).cast(), decode8_b12(tail));
}

#[inline(always)]
unsafe fn unpack_block_b24(input: *const u8, output: *mut u32) {
    _mm256_storeu_si256(
        output.cast(),
        decode8_b24(load128(input), load128(input.add(12))),
    );
    _mm256_storeu_si256(
        output.add(8).cast(),
        decode8_b24(load128(input.add(24)), load128(input.add(36))),
    );
    _mm256_storeu_si256(
        output.add(16).cast(),
        decode8_b24(load128(input.add(48)), load128(input.add(60))),
    );
    let tail = _mm_srli_si128::<4>(load128(input.add(80)));
    _mm256_storeu_si256(
        output.add(24).cast(),
        decode8_b24(load128(input.add(72)), tail),
    );
}

/// Decode a stream after one runtime AVX2 check in the caller.
///
/// # Safety
///
/// `B` must be 3, 5, 12, or 24; the slices must contain a whole number of
/// exact horizontal blocks; and the CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn unpack_stream<const B: u32>(input: &[u8], output: &mut [u32]) {
    debug_assert!(matches!(B, 3 | 5 | 12 | 24));
    debug_assert_eq!(output.len() % 32, 0);
    debug_assert_eq!(input.len(), output.len() * B as usize / 8);
    let block_bytes = B as usize * 4;
    for block in 0..output.len() / 32 {
        let block_input = input.as_ptr().add(block * block_bytes);
        let block_output = output.as_mut_ptr().add(block * 32);
        match B {
            3 => unpack_block_b3(block_input, block_output),
            5 => unpack_block_b5(block_input, block_output),
            12 => unpack_block_b12(block_input, block_output),
            24 => unpack_block_b24(block_input, block_output),
            _ => core::hint::unreachable_unchecked(),
        }
    }
}
