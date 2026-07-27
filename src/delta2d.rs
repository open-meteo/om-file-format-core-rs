//! Two-dimensional delta and XOR transforms.
//!
//! The slice-taking functions are the supported native surface. Private raw
//! architecture kernels require a buffer covering the complete declared shape,
//! initialized input, writable output, and the CPU features named by their
//! `target_feature`; their runtime-dispatched callers establish those conditions.
#[cfg(target_arch = "x86_64")]
mod x86_64;

#[inline]
fn is_i8_avx512_width(length1: usize) -> bool {
    matches!(length1, 128 | 512)
}

macro_rules! define_delta2d_wrapping {
    (
        $decode:ident,
        $encode:ident,
        $decode_scalar:ident,
        $encode_scalar:ident,
        $type:ty
        $(, $feature:ident, $condition:ident, $decode_simd:path, $encode_simd:path)?
    ) => {
        #[inline(always)]
        unsafe fn $decode_scalar(length0: usize, length1: usize, data: *mut $type) {
            let mut previous = data;
            let mut current = data.add(length1);
            for _ in 1..length0 {
                for column in 0..length1 {
                    let value = current.add(column);
                    *value = (*value).wrapping_add(*previous.add(column));
                }
                previous = current;
                current = current.add(length1);
            }
        }

        #[inline(always)]
        unsafe fn $encode_scalar(length0: usize, length1: usize, data: *mut $type) {
            let mut current = data.add((length0 - 1) * length1);
            for _ in (1..length0).rev() {
                let previous = current.sub(length1);
                for column in 0..length1 {
                    let value = current.add(column);
                    *value = (*value).wrapping_sub(*previous.add(column));
                }
                current = previous;
            }
        }

        /// Applies the inverse row-wise delta transform in place.
        ///
        #[inline(never)]
        pub fn $decode(length0: usize, length1: usize, chunk_buffer: &mut [$type]) {
            if length0 <= 1 || length1 == 0 {
                return;
            }
            let length = length0
                .checked_mul(length1)
                .expect("delta2d dimensions overflow");
            let data = &mut chunk_buffer[..length];
            $(
                #[cfg(target_arch = "x86_64")]
                if $condition(length1) && crate::cpu::$feature() {
                    // SAFETY: `data` has exactly `length0 * length1` initialized,
                    // writable elements and runtime dispatch established the
                    // target feature required by this width-specialized kernel.
                    unsafe { $decode_simd(length0, length1, data.as_mut_ptr()) };
                    return;
                }
            )?
            // SAFETY: `data` was narrowed to the exact validated shape.
            unsafe { $decode_scalar(length0, length1, data.as_mut_ptr()) };
        }

        /// Applies the row-wise delta transform in place.
        #[inline(never)]
        pub fn $encode(length0: usize, length1: usize, chunk_buffer: &mut [$type]) {
            if length0 <= 1 || length1 == 0 {
                return;
            }
            let length = length0
                .checked_mul(length1)
                .expect("delta2d dimensions overflow");
            let data = &mut chunk_buffer[..length];
            $(
                #[cfg(target_arch = "x86_64")]
                if $condition(length1) && crate::cpu::$feature() {
                    // SAFETY: see the decode dispatch above.
                    unsafe { $encode_simd(length0, length1, data.as_mut_ptr()) };
                    return;
                }
            )?
            // SAFETY: `data` was narrowed to the exact validated shape.
            unsafe { $encode_scalar(length0, length1, data.as_mut_ptr()) };
        }
    };
}

define_delta2d_wrapping!(
    delta2d_decode8,
    delta2d_encode8,
    delta2d_decode8_scalar,
    delta2d_encode8_scalar,
    i8,
    avx512bw,
    is_i8_avx512_width,
    x86_64::delta2d_decode8_avx512,
    x86_64::delta2d_encode8_avx512
);
define_delta2d_wrapping!(
    delta2d_decode32,
    delta2d_encode32,
    delta2d_decode32_scalar,
    delta2d_encode32_scalar,
    i32
);
define_delta2d_wrapping!(
    delta2d_decode64,
    delta2d_encode64,
    delta2d_decode64_scalar,
    delta2d_encode64_scalar,
    i64
);

/// AVX2 avoids the substantial frequency/code-generation penalty observed for
/// LLVM's otherwise equivalent AVX-512 row loop on Zen 4.

#[inline(always)]
unsafe fn delta2d_decode16_scalar(length0: usize, length1: usize, data: *mut i16) {
    for row in 1..length0 {
        let previous = data.add((row - 1) * length1);
        let current = data.add(row * length1);
        for column in 0..length1 {
            *current.add(column) = (*current.add(column)).wrapping_add(*previous.add(column));
        }
    }
}

#[inline(always)]
unsafe fn delta2d_encode16_scalar(length0: usize, length1: usize, data: *mut i16) {
    let mut current = data.add((length0 - 1) * length1);
    for _ in (1..length0).rev() {
        let previous = current.sub(length1);
        for column in 0..length1 {
            let value = current.add(column);
            *value = (*value).wrapping_sub(*previous.add(column));
        }
        current = previous;
    }
}

/// Applies the inverse row-wise `i16` delta transform in place.
///
#[inline(never)]
pub fn delta2d_decode16(length0: usize, length1: usize, chunk_buffer: &mut [i16]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let data = &mut chunk_buffer[..length];
    #[cfg(target_arch = "x86_64")]
    if length1 == 128 && crate::cpu::avx2() {
        // SAFETY: `data` is the exact validated shape and AVX2 was detected.
        unsafe { x86_64::delta2d_decode16_avx2(length0, length1, data.as_mut_ptr()) };
        return;
    }
    // SAFETY: `data` was narrowed to the exact validated shape.
    unsafe { delta2d_decode16_scalar(length0, length1, data.as_mut_ptr()) };
}

/// Applies the row-wise `i16` delta transform in place.
#[inline(never)]
pub fn delta2d_encode16(length0: usize, length1: usize, chunk_buffer: &mut [i16]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let data = &mut chunk_buffer[..length];
    // SAFETY: `data` was narrowed to the exact validated shape.
    unsafe { delta2d_encode16_scalar(length0, length1, data.as_mut_ptr()) };
}

#[inline]
fn is_xor_avx512_width(length1: usize) -> bool {
    matches!(length1, 32 | 128 | 512)
}

#[inline(always)]
unsafe fn delta2d_decode_xor_scalar(length0: usize, length1: usize, data: *mut f32) {
    let mut previous = data;
    let mut current = data.add(length1);
    for _ in 1..length0 {
        for column in 0..length1 {
            let value = current.add(column);
            *value = f32::from_bits((*value).to_bits() ^ (*previous.add(column)).to_bits());
        }
        previous = current;
        current = current.add(length1);
    }
}

#[inline(always)]
unsafe fn delta2d_encode_xor_scalar(length0: usize, length1: usize, data: *mut f32) {
    let mut current = data.add((length0 - 1) * length1);
    for _ in (1..length0).rev() {
        let previous = current.sub(length1);
        for column in 0..length1 {
            let value = current.add(column);
            *value = f32::from_bits((*value).to_bits() ^ (*previous.add(column)).to_bits());
        }
        current = previous;
    }
}

/// Applies the inverse row-wise f32 XOR transform in place.
///
#[inline(never)]
pub fn delta2d_decode_xor(length0: usize, length1: usize, chunk_buffer: &mut [f32]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let data = &mut chunk_buffer[..length];
    // SAFETY: `data` was narrowed to the exact validated shape.
    unsafe { delta2d_decode_xor_scalar(length0, length1, data.as_mut_ptr()) };
}

/// Applies the row-wise f32 XOR transform in place.
#[inline(never)]
pub fn delta2d_encode_xor(length0: usize, length1: usize, chunk_buffer: &mut [f32]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let data = &mut chunk_buffer[..length];
    // SAFETY: `data` was narrowed to the exact validated shape.
    unsafe { delta2d_encode_xor_scalar(length0, length1, data.as_mut_ptr()) };
}

/// Reproduces the legacy C f64 XOR decode, including its 32-bit word stride.
///
pub fn delta2d_decode_xor_double(length0: usize, length1: usize, chunk_buffer: &mut [f64]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let exact_buffer = &mut chunk_buffer[..length];
    let words_len = length.checked_mul(2).expect("delta2d word count overflow");
    // The legacy wire algorithm treats f64 storage as i32 words while retaining
    // the element stride. It touches the first `length1` words per row and leaves
    // the second half of each f64 untouched. Preserve this for byte-identical files.
    // SAFETY: `i32` has weaker alignment than `f64`, and `words_len` covers
    // exactly the bytes of `exact_buffer`.
    let buf_i32 =
        unsafe { std::slice::from_raw_parts_mut(exact_buffer.as_mut_ptr().cast(), words_len) };
    #[cfg(target_arch = "x86_64")]
    if is_xor_avx512_width(length1) && crate::cpu::avx512f() {
        // SAFETY: exact word shape and AVX-512F support were established above.
        unsafe { x86_64::delta2d_decode_xor_words_avx512(length0, length1, buf_i32.as_mut_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2() {
        if length1 == 128 {
            // SAFETY: exact word shape and AVX2 support were established above.
            unsafe { x86_64::delta2d_decode_xor_words_128_avx2(length0, buf_i32.as_mut_ptr()) };
        } else {
            // SAFETY: exact word shape and AVX2 support were established above.
            unsafe {
                x86_64::delta2d_decode_xor_words_avx2(length0, length1, buf_i32.as_mut_ptr())
            };
        }
        return;
    }
    for d0 in 1..length0 {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            buf_i32[idx] ^= buf_i32[prev];
        }
    }
}

/// Reproduces the legacy C f64 XOR encode, including its 32-bit word stride.
///
pub fn delta2d_encode_xor_double(length0: usize, length1: usize, chunk_buffer: &mut [f64]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let exact_buffer = &mut chunk_buffer[..length];
    let words_len = length.checked_mul(2).expect("delta2d word count overflow");
    // Same as decode: replicate C's int* cast with stride length1 (not length1*2).
    // SAFETY: `i32` has weaker alignment than `f64`, and `words_len` covers
    // exactly the bytes of `exact_buffer`.
    let buf_i32 =
        unsafe { std::slice::from_raw_parts_mut(exact_buffer.as_mut_ptr().cast(), words_len) };
    #[cfg(target_arch = "x86_64")]
    if is_xor_avx512_width(length1) && crate::cpu::avx512f() {
        // SAFETY: exact word shape and AVX-512F support were established above.
        unsafe { x86_64::delta2d_encode_xor_words_avx512(length0, length1, buf_i32.as_mut_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2() {
        if length1 == 128 {
            // SAFETY: exact word shape and AVX2 support were established above.
            unsafe { x86_64::delta2d_encode_xor_words_128_avx2(length0, buf_i32.as_mut_ptr()) };
        } else {
            // SAFETY: exact word shape and AVX2 support were established above.
            unsafe {
                x86_64::delta2d_encode_xor_words_avx2(length0, length1, buf_i32.as_mut_ptr())
            };
        }
        return;
    }
    for d0 in (1..length0).rev() {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            buf_i32[idx] ^= buf_i32[prev];
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta2d_i16_rt() {
        let mut buf: Vec<i16> = (0..64).map(|i| i as i16).collect();
        let orig = buf.clone();
        delta2d_encode16(4, 16, &mut buf);
        delta2d_decode16(4, 16, &mut buf);
        assert_eq!(buf, orig);
    }

    #[test]
    fn delta2d_i16_128_column_fast_path_rt() {
        let mut buf: Vec<i16> = (0..128 * 7)
            .map(|index| (index as i16).wrapping_mul(31).wrapping_add(7))
            .collect();
        let original = buf.clone();
        delta2d_encode16(7, 128, &mut buf);
        delta2d_decode16(7, 128, &mut buf);
        assert_eq!(buf, original);
    }

    #[test]
    fn delta2d_i32_rt() {
        let mut buf: Vec<i32> = (0..64).map(|i| i as i32).collect();
        let orig = buf.clone();
        delta2d_encode32(4, 16, &mut buf);
        delta2d_decode32(4, 16, &mut buf);
        assert_eq!(buf, orig);
    }

    #[test]
    fn delta2d_f32_xor_rt() {
        let mut buf: Vec<f32> = (0..64).map(|i| (i as f32) * 1.5).collect();
        let orig = buf.clone();
        delta2d_encode_xor(4, 16, &mut buf);
        delta2d_decode_xor(4, 16, &mut buf);
        assert_eq!(buf, orig);
    }

    #[test]
    fn delta2d_i8_agreed_shapes_round_trip() {
        for &(rows, columns) in &[(128, 128), (32, 512), (512, 32)] {
            let mut buffer: Vec<i8> = (0..rows * columns)
                .map(|index| (index as i8).wrapping_mul(37).wrapping_add(11))
                .collect();
            let original = buffer.clone();
            delta2d_encode8(rows, columns, &mut buffer);
            delta2d_decode8(rows, columns, &mut buffer);
            assert_eq!(buffer, original, "shape {rows}x{columns}");
        }
    }

    #[test]
    fn legacy_f64_xor_agreed_shapes_round_trip_without_touching_tail_words() {
        for &(rows, columns) in &[(128, 128), (32, 512), (512, 32)] {
            let mut buffer: Vec<f64> = (0..rows * columns)
                .map(|index| f64::from_bits((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
                .collect();
            let original = buffer.clone();
            let word_len = buffer.len();
            let original_tail = unsafe {
                std::slice::from_raw_parts(buffer.as_ptr().cast::<i32>().add(word_len), word_len)
            }
            .to_vec();

            delta2d_encode_xor_double(rows, columns, &mut buffer);
            let encoded_tail = unsafe {
                std::slice::from_raw_parts(buffer.as_ptr().cast::<i32>().add(word_len), word_len)
            };
            assert_eq!(encoded_tail, original_tail, "shape {rows}x{columns}");

            delta2d_decode_xor_double(rows, columns, &mut buffer);
            assert_eq!(
                buffer
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                original
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "shape {rows}x{columns}"
            );
        }
    }
}
