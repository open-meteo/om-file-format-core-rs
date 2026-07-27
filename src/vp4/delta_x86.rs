//! Stable x86 SIMD reconstruction for decoded VP4 blocks.
//!
//! Unlike the portable-SIMD implementation, these kernels are available on
//! stable Rust. SSE2 is part of the x86-64 baseline and is detected at runtime
//! on 32-bit x86.

const DELTA: u8 = 0;
const DELTA1: u8 = 1;
const ZIGZAG: u8 = 2;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn zigzag16(value: __m128i) -> __m128i {
    let low_bits = _mm_and_si128(value, _mm_set1_epi16(1));
    _mm_xor_si128(
        _mm_srli_epi16::<1>(value),
        _mm_sub_epi16(_mm_setzero_si128(), low_bits),
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn zigzag32(value: __m128i) -> __m128i {
    let low_bits = _mm_and_si128(value, _mm_set1_epi32(1));
    _mm_xor_si128(
        _mm_srli_epi32::<1>(value),
        _mm_sub_epi32(_mm_setzero_si128(), low_bits),
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn decode16_sse2<const MODE: u8>(out: *mut u16, n: usize, mut previous: u16) {
    let full = n / 8 * 8;
    let increments = _mm_set_epi16(8, 7, 6, 5, 4, 3, 2, 1);
    for index in (0..full).step_by(8) {
        let mut value = _mm_loadu_si128(out.add(index).cast());
        if MODE == ZIGZAG {
            value = zigzag16(value);
        }
        value = _mm_add_epi16(value, _mm_slli_si128::<2>(value));
        value = _mm_add_epi16(value, _mm_slli_si128::<4>(value));
        value = _mm_add_epi16(value, _mm_slli_si128::<8>(value));
        value = _mm_add_epi16(value, _mm_set1_epi16(previous as i16));
        if MODE == DELTA1 {
            value = _mm_add_epi16(value, increments);
        }
        _mm_storeu_si128(out.add(index).cast(), value);
        previous = _mm_extract_epi16::<7>(value) as u16;
    }
    for index in full..n {
        let encoded = *out.add(index);
        let delta = if MODE == ZIGZAG {
            ((encoded >> 1) ^ (0u16.wrapping_sub(encoded & 1))) as u16
        } else {
            encoded.wrapping_add((MODE == DELTA1) as u16)
        };
        previous = previous.wrapping_add(delta);
        *out.add(index) = previous;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn decode32_sse2<const MODE: u8>(out: *mut u32, n: usize, previous: u32) {
    decode32_from_sse2::<MODE>(out, out, n, previous);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn decode32_from_sse2<const MODE: u8>(
    input: *const u32,
    out: *mut u32,
    n: usize,
    previous: u32,
) {
    let full = n / 4 * 4;
    let increments = _mm_set_epi32(4, 3, 2, 1);
    let mut state = _mm_set1_epi32(previous as i32);
    for index in (0..full).step_by(4) {
        let mut value = _mm_loadu_si128(input.add(index).cast());
        if MODE == ZIGZAG {
            value = zigzag32(value);
        }
        value = _mm_add_epi32(value, _mm_slli_si128::<4>(value));
        value = _mm_add_epi32(value, _mm_slli_si128::<8>(value));
        state = _mm_add_epi32(value, _mm_shuffle_epi32::<0xff>(state));
        if MODE == DELTA1 {
            state = _mm_add_epi32(state, increments);
        }
        _mm_storeu_si128(out.add(index).cast(), state);
    }
    let mut previous = if full == 0 {
        previous
    } else {
        _mm_extract_epi32::<3>(state) as u32
    };
    for index in full..n {
        let encoded = *input.add(index);
        let delta = if MODE == ZIGZAG {
            (encoded >> 1) ^ 0u32.wrapping_sub(encoded & 1)
        } else {
            encoded.wrapping_add((MODE == DELTA1) as u32)
        };
        previous = previous.wrapping_add(delta);
        *out.add(index) = previous;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn decode32_avx2<const MODE: u8>(out: *mut u32, n: usize, previous: u32) {
    decode32_from_avx2::<MODE>(out, out, n, previous);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn decode32_from_avx2<const MODE: u8>(
    input: *const u32,
    out: *mut u32,
    n: usize,
    previous: u32,
) {
    let full = n / 8 * 8;
    let zero = _mm256_setzero_si256();
    let increments = _mm256_set_epi32(8, 7, 6, 5, 4, 3, 2, 1);
    let mut state = _mm256_set1_epi32(previous as i32);
    for index in (0..full).step_by(8) {
        let mut value = _mm256_loadu_si256(input.add(index).cast());
        if MODE == ZIGZAG {
            let low_bits = _mm256_and_si256(value, _mm256_set1_epi32(1));
            value = _mm256_xor_si256(
                _mm256_srli_epi32::<1>(value),
                _mm256_sub_epi32(zero, low_bits),
            );
        }
        value = _mm256_add_epi32(value, _mm256_slli_si256::<4>(value));
        value = _mm256_add_epi32(value, _mm256_slli_si256::<8>(value));
        let previous_lanes =
            _mm256_permute2x128_si256::<0x11>(_mm256_shuffle_epi32::<0xff>(state), state);
        let lower_half_sum =
            _mm256_permute2x128_si256::<0x20>(zero, _mm256_shuffle_epi32::<0xff>(value));
        state = _mm256_add_epi32(previous_lanes, _mm256_add_epi32(value, lower_half_sum));
        if MODE == DELTA1 {
            state = _mm256_add_epi32(state, increments);
        }
        _mm256_storeu_si256(out.add(index).cast(), state);
    }
    let mut previous = if full == 0 {
        previous
    } else {
        _mm256_extract_epi32::<7>(state) as u32
    };
    for index in full..n {
        let encoded = *input.add(index);
        let delta = if MODE == ZIGZAG {
            (encoded >> 1) ^ 0u32.wrapping_sub(encoded & 1)
        } else {
            encoded.wrapping_add((MODE == DELTA1) as u32)
        };
        previous = previous.wrapping_add(delta);
        *out.add(index) = previous;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn decode32_from_avx512<const MODE: u8>(
    input: *const u32,
    out: *mut u32,
    n: usize,
    mut previous: u32,
) {
    let full = n / 16 * 16;
    let shift1 = _mm512_setr_epi32(0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
    let shift2 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7);
    let shift3 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3);
    let increments = _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    for index in (0..full).step_by(16) {
        let mut value = _mm512_loadu_si512(input.add(index).cast());
        if MODE == ZIGZAG {
            let low_bits = _mm512_and_si512(value, _mm512_set1_epi32(1));
            value = _mm512_xor_si512(
                _mm512_srli_epi32::<1>(value),
                _mm512_sub_epi32(_mm512_setzero_si512(), low_bits),
            );
        }
        value = _mm512_add_epi32(value, _mm512_bslli_epi128::<4>(value));
        value = _mm512_add_epi32(value, _mm512_bslli_epi128::<8>(value));
        let quarter_sums = _mm512_shuffle_epi32::<0xff>(value);
        let carry1 = _mm512_maskz_permutexvar_epi32(0xfff0, shift1, quarter_sums);
        let carry2 = _mm512_maskz_permutexvar_epi32(0xff00, shift2, quarter_sums);
        let carry3 = _mm512_maskz_permutexvar_epi32(0xf000, shift3, quarter_sums);
        let mut state = _mm512_add_epi32(
            value,
            _mm512_add_epi32(
                _mm512_set1_epi32(previous as i32),
                _mm512_add_epi32(carry1, _mm512_add_epi32(carry2, carry3)),
            ),
        );
        if MODE == DELTA1 {
            state = _mm512_add_epi32(state, increments);
        }
        _mm512_storeu_si512(out.add(index).cast(), state);
        previous = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(state)) as u32;
    }
    for index in full..n {
        let encoded = *input.add(index);
        let delta = if MODE == ZIGZAG {
            (encoded >> 1) ^ 0u32.wrapping_sub(encoded & 1)
        } else {
            encoded.wrapping_add((MODE == DELTA1) as u32)
        };
        previous = previous.wrapping_add(delta);
        *out.add(index) = previous;
    }
}

#[inline(always)]
unsafe fn dispatch16<const MODE: u8>(out: *mut u16, n: usize, previous: u16) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        decode16_sse2::<MODE>(out, n, previous);
        true
    }
    #[cfg(target_arch = "x86")]
    {
        if std::arch::is_x86_feature_detected!("sse2") {
            decode16_sse2::<MODE>(out, n, previous);
            true
        } else {
            false
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (out, n, previous);
        false
    }
}

#[inline(always)]
unsafe fn dispatch32<const MODE: u8>(out: *mut u32, n: usize, previous: u32) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            decode32_from_avx512::<MODE>(out, out, n, previous);
            return true;
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            decode32_avx2::<MODE>(out, n, previous);
            return true;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        decode32_sse2::<MODE>(out, n, previous);
        true
    }
    #[cfg(target_arch = "x86")]
    {
        if std::arch::is_x86_feature_detected!("sse2") {
            decode32_sse2::<MODE>(out, n, previous);
            true
        } else {
            false
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (out, n, previous);
        false
    }
}

#[inline(always)]
pub unsafe fn delta_decode16(out: *mut u16, n: usize, previous: u16) -> bool {
    dispatch16::<DELTA>(out, n, previous)
}

#[inline(always)]
pub unsafe fn delta1_decode16(out: *mut u16, n: usize, previous: u16) -> bool {
    dispatch16::<DELTA1>(out, n, previous)
}

#[inline(always)]
pub unsafe fn zigzag_decode16(out: *mut u16, n: usize, previous: u16) -> bool {
    dispatch16::<ZIGZAG>(out, n, previous)
}

#[inline(always)]
pub unsafe fn delta_decode32(out: *mut u32, n: usize, previous: u32) -> bool {
    dispatch32::<DELTA>(out, n, previous)
}

#[inline(always)]
pub unsafe fn delta1_decode32(out: *mut u32, n: usize, previous: u32) -> bool {
    dispatch32::<DELTA1>(out, n, previous)
}

#[inline(always)]
pub unsafe fn zigzag_decode32(out: *mut u32, n: usize, previous: u32) -> bool {
    dispatch32::<ZIGZAG>(out, n, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
pub unsafe fn delta_unpack32_sse2(input: *const u8, out: *mut u32, n: usize, previous: u32) {
    decode32_from_sse2::<DELTA>(input.cast(), out, n, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
pub unsafe fn delta1_unpack32_sse2(input: *const u8, out: *mut u32, n: usize, previous: u32) {
    decode32_from_sse2::<DELTA1>(input.cast(), out, n, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
pub unsafe fn zigzag_unpack32_sse2(input: *const u8, out: *mut u32, n: usize, previous: u32) {
    decode32_from_sse2::<ZIGZAG>(input.cast(), out, n, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn delta_unpack32_avx2(input: *const u8, out: *mut u32, n: usize, previous: u32) {
    decode32_from_avx2::<DELTA>(input.cast(), out, n, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn delta1_unpack32_avx2(input: *const u8, out: *mut u32, n: usize, previous: u32) {
    decode32_from_avx2::<DELTA1>(input.cast(), out, n, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn zigzag_unpack32_avx2(input: *const u8, out: *mut u32, n: usize, previous: u32) {
    decode32_from_avx2::<ZIGZAG>(input.cast(), out, n, previous)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn delta_unpack32_avx512(input: *const u8, out: *mut u32, n: usize, previous: u32) {
    decode32_from_avx512::<DELTA>(input.cast(), out, n, previous)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn delta1_unpack32_avx512(input: *const u8, out: *mut u32, n: usize, previous: u32) {
    decode32_from_avx512::<DELTA1>(input.cast(), out, n, previous)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn zigzag_unpack32_avx512(input: *const u8, out: *mut u32, n: usize, previous: u32) {
    decode32_from_avx512::<ZIGZAG>(input.cast(), out, n, previous)
}
