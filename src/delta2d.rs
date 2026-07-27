//! Two-dimensional delta and XOR transforms.
//!
//! The slice-taking functions are the supported native surface. Private raw
//! architecture kernels require a buffer covering the complete declared shape,
//! initialized input, writable output, and the CPU features named by their
//! `target_feature`; their runtime-dispatched callers establish those conditions.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
/// `data` must reference `length0 * WIDTH` writable bytes, `WIDTH` must be a
/// multiple of 64, and the caller must have established AVX-512F/BW support.
unsafe fn delta2d_decode8_width_avx512<const WIDTH: usize>(length0: usize, data: *mut i8) {
    let mut previous = data;
    let mut current = data.add(WIDTH);
    for _ in 1..length0 {
        let mut column = 0;
        macro_rules! add_vector {
            ($offset:expr) => {{
                let offset = column + $offset;
                let previous_values = _mm512_loadu_si512(previous.add(offset).cast());
                let current_values = _mm512_loadu_si512(current.add(offset).cast());
                _mm512_storeu_si512(
                    current.add(offset).cast(),
                    _mm512_add_epi8(current_values, previous_values),
                );
            }};
        }
        while column + 256 <= WIDTH {
            add_vector!(0);
            add_vector!(64);
            add_vector!(128);
            add_vector!(192);
            column += 256;
        }
        while column < WIDTH {
            add_vector!(0);
            column += 64;
        }
        previous = current;
        current = current.add(WIDTH);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
/// `data` must reference `length0 * WIDTH` writable bytes, `WIDTH` must be a
/// multiple of 64, and the caller must have established AVX-512F/BW support.
unsafe fn delta2d_encode8_width_avx512<const WIDTH: usize>(length0: usize, data: *mut i8) {
    let mut current = data.add((length0 - 1) * WIDTH);
    for _ in (1..length0).rev() {
        let previous = current.sub(WIDTH);
        let mut column = 0;
        macro_rules! subtract_vector {
            ($offset:expr) => {{
                let offset = column + $offset;
                let current_values = _mm512_loadu_si512(current.add(offset).cast());
                let previous_values = _mm512_loadu_si512(previous.add(offset).cast());
                _mm512_storeu_si512(
                    current.add(offset).cast(),
                    _mm512_sub_epi8(current_values, previous_values),
                );
            }};
        }
        while column + 256 <= WIDTH {
            subtract_vector!(0);
            subtract_vector!(64);
            subtract_vector!(128);
            subtract_vector!(192);
            column += 256;
        }
        while column < WIDTH {
            subtract_vector!(0);
            column += 64;
        }
        current = previous;
    }
}

#[inline]
fn is_i8_avx512_width(length1: usize) -> bool {
    matches!(length1, 128 | 512)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn delta2d_decode8_avx512(length0: usize, length1: usize, data: *mut i8) {
    match length1 {
        128 => delta2d_decode8_width_avx512::<128>(length0, data),
        512 => delta2d_decode8_width_avx512::<512>(length0, data),
        _ => unreachable!(),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn delta2d_encode8_avx512(length0: usize, length1: usize, data: *mut i8) {
    match length1 {
        128 => delta2d_encode8_width_avx512::<128>(length0, data),
        512 => delta2d_encode8_width_avx512::<512>(length0, data),
        _ => unreachable!(),
    }
}

macro_rules! define_delta2d_wrapping {
    (
        $decode:ident,
        $encode:ident,
        $type:ty
        $(, $feature:ident, $condition:ident, $decode_simd:ident, $encode_simd:ident)?
    ) => {
        /// Applies the inverse row-wise delta transform in place.
        ///
        /// # Safety
        ///
        /// Retained as an unsafe API for compatibility with the translated codec
        /// internals. A short slice is rejected before pointer traversal begins.
        #[inline(never)]
        pub unsafe fn $decode(length0: usize, length1: usize, chunk_buffer: &mut [$type]) {
            if length0 <= 1 || length1 == 0 {
                return;
            }
            let length = length0
                .checked_mul(length1)
                .expect("delta2d dimensions overflow");
            let data = chunk_buffer[..length].as_mut_ptr();
            $(
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if $condition(length1) && crate::cpu::$feature() {
                    $decode_simd(length0, length1, data);
                    return;
                }
            )?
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

        /// Applies the row-wise delta transform in place.
        ///
        /// # Safety
        ///
        /// Retained as an unsafe API for compatibility with the translated codec
        /// internals. A short slice is rejected before pointer traversal begins.
        #[inline(never)]
        pub unsafe fn $encode(length0: usize, length1: usize, chunk_buffer: &mut [$type]) {
            if length0 <= 1 || length1 == 0 {
                return;
            }
            let length = length0
                .checked_mul(length1)
                .expect("delta2d dimensions overflow");
            let data = chunk_buffer[..length].as_mut_ptr();
            $(
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if $condition(length1) && crate::cpu::$feature() {
                    $encode_simd(length0, length1, data);
                    return;
                }
            )?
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
    };
}

define_delta2d_wrapping!(
    delta2d_decode8,
    delta2d_encode8,
    i8,
    avx512bw,
    is_i8_avx512_width,
    delta2d_decode8_avx512,
    delta2d_encode8_avx512
);
define_delta2d_wrapping!(delta2d_decode32, delta2d_encode32, i32);
define_delta2d_wrapping!(delta2d_decode64, delta2d_encode64, i64);

/// AVX2 avoids the substantial frequency/code-generation penalty observed for
/// LLVM's otherwise equivalent AVX-512 row loop on Zen 4.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn delta2d_decode16_avx2(length0: usize, length1: usize, data: *mut i16) {
    debug_assert_eq!(length1, 128);
    let mut previous = data;
    let mut current = data.add(128);
    for _ in 1..length0 {
        macro_rules! add_vector {
            ($column:literal) => {{
                let previous_values = _mm256_loadu_si256(previous.add($column).cast());
                let current_values = _mm256_loadu_si256(current.add($column).cast());
                _mm256_storeu_si256(
                    current.add($column).cast(),
                    _mm256_add_epi16(current_values, previous_values),
                );
            }};
        }
        add_vector!(0);
        add_vector!(16);
        add_vector!(32);
        add_vector!(48);
        add_vector!(64);
        add_vector!(80);
        add_vector!(96);
        add_vector!(112);
        previous = current;
        current = current.add(128);
    }
}

/// Applies the inverse row-wise `i16` delta transform in place.
///
/// # Safety
///
/// Retained as an unsafe API for compatibility with the translated codec
/// internals. A short slice is rejected before pointer traversal begins.
#[inline(never)]
pub unsafe fn delta2d_decode16(length0: usize, length1: usize, chunk_buffer: &mut [i16]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let data = chunk_buffer[..length].as_mut_ptr();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if length1 == 128 && crate::cpu::avx2() {
        delta2d_decode16_avx2(length0, length1, data);
        return;
    }
    for row in 1..length0 {
        let previous = data.add((row - 1) * length1);
        let current = data.add(row * length1);
        for column in 0..length1 {
            *current.add(column) = (*current.add(column)).wrapping_add(*previous.add(column));
        }
    }
}

/// Applies the row-wise `i16` delta transform in place.
///
/// # Safety
///
/// Retained as an unsafe API for compatibility with the translated codec
/// internals. A short slice is rejected before pointer traversal begins.
#[inline(never)]
pub unsafe fn delta2d_encode16(length0: usize, length1: usize, chunk_buffer: &mut [i16]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let data = chunk_buffer[..length].as_mut_ptr();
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn xor_words_row_avx2(previous: *const i32, current: *mut i32, length: usize) {
    let mut column = 0;
    macro_rules! xor_vector {
        ($offset:expr) => {{
            let offset = column + $offset;
            let previous_values = _mm256_loadu_si256(previous.add(offset).cast());
            let current_values = _mm256_loadu_si256(current.add(offset).cast());
            _mm256_storeu_si256(
                current.add(offset).cast(),
                _mm256_xor_si256(current_values, previous_values),
            );
        }};
    }
    while column + 32 <= length {
        xor_vector!(0);
        xor_vector!(8);
        xor_vector!(16);
        xor_vector!(24);
        column += 32;
    }
    while column + 8 <= length {
        xor_vector!(0);
        column += 8;
    }
    while column < length {
        *current.add(column) ^= *previous.add(column);
        column += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
/// `data` must reference `length0 * WIDTH` writable `i32` words, `WIDTH` must
/// be a multiple of 16, and the caller must have established AVX-512F support.
unsafe fn delta2d_decode_xor_words_width_avx512<const WIDTH: usize>(
    length0: usize,
    data: *mut i32,
) {
    let mut previous = data;
    let mut current = data.add(WIDTH);
    for _ in 1..length0 {
        let mut column = 0;
        macro_rules! xor_vector {
            ($offset:expr) => {{
                let offset = column + $offset;
                let previous_values = _mm512_loadu_si512(previous.add(offset).cast());
                let current_values = _mm512_loadu_si512(current.add(offset).cast());
                _mm512_storeu_si512(
                    current.add(offset).cast(),
                    _mm512_xor_si512(current_values, previous_values),
                );
            }};
        }
        while column + 64 <= WIDTH {
            xor_vector!(0);
            xor_vector!(16);
            xor_vector!(32);
            xor_vector!(48);
            column += 64;
        }
        while column < WIDTH {
            xor_vector!(0);
            column += 16;
        }
        previous = current;
        current = current.add(WIDTH);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
/// `data` must reference `length0 * WIDTH` writable `i32` words, `WIDTH` must
/// be a multiple of 16, and the caller must have established AVX-512F support.
unsafe fn delta2d_encode_xor_words_width_avx512<const WIDTH: usize>(
    length0: usize,
    data: *mut i32,
) {
    let mut current = data.add((length0 - 1) * WIDTH);
    for _ in (1..length0).rev() {
        let previous = current.sub(WIDTH);
        let mut column = 0;
        macro_rules! xor_vector {
            ($offset:expr) => {{
                let offset = column + $offset;
                let current_values = _mm512_loadu_si512(current.add(offset).cast());
                let previous_values = _mm512_loadu_si512(previous.add(offset).cast());
                _mm512_storeu_si512(
                    current.add(offset).cast(),
                    _mm512_xor_si512(current_values, previous_values),
                );
            }};
        }
        while column + 64 <= WIDTH {
            xor_vector!(0);
            xor_vector!(16);
            xor_vector!(32);
            xor_vector!(48);
            column += 64;
        }
        while column < WIDTH {
            xor_vector!(0);
            column += 16;
        }
        current = previous;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn delta2d_decode_xor_words_avx512(length0: usize, length1: usize, data: *mut i32) {
    match length1 {
        32 => delta2d_decode_xor_words_width_avx512::<32>(length0, data),
        128 => delta2d_decode_xor_words_width_avx512::<128>(length0, data),
        512 => delta2d_decode_xor_words_width_avx512::<512>(length0, data),
        _ => unreachable!(),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe fn delta2d_encode_xor_words_avx512(length0: usize, length1: usize, data: *mut i32) {
    match length1 {
        32 => delta2d_encode_xor_words_width_avx512::<32>(length0, data),
        128 => delta2d_encode_xor_words_width_avx512::<128>(length0, data),
        512 => delta2d_encode_xor_words_width_avx512::<512>(length0, data),
        _ => unreachable!(),
    }
}

#[inline]
fn is_xor_avx512_width(length1: usize) -> bool {
    matches!(length1, 32 | 128 | 512)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn delta2d_decode_xor_words_128_avx2(length0: usize, data: *mut i32) {
    let mut previous = data;
    let mut current = data.add(128);
    for _ in 1..length0 {
        for column in 0..128 {
            *current.add(column) ^= *previous.add(column);
        }
        previous = current;
        current = current.add(128);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn delta2d_encode_xor_words_128_avx2(length0: usize, data: *mut i32) {
    let mut current = data.add((length0 - 1) * 128);
    for _ in (1..length0).rev() {
        let previous = current.sub(128);
        for column in 0..128 {
            *current.add(column) ^= *previous.add(column);
        }
        current = previous;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn delta2d_decode_xor_words_avx2(length0: usize, length1: usize, data: *mut i32) {
    let mut previous = data;
    let mut current = data.add(length1);
    for _ in 1..length0 {
        xor_words_row_avx2(previous, current, length1);
        previous = current;
        current = current.add(length1);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn delta2d_encode_xor_words_avx2(length0: usize, length1: usize, data: *mut i32) {
    let mut current = data.add((length0 - 1) * length1);
    for _ in (1..length0).rev() {
        let previous = current.sub(length1);
        xor_words_row_avx2(previous, current, length1);
        current = previous;
    }
}

/// Applies the inverse row-wise f32 XOR transform in place.
///
/// # Safety
///
/// A short slice is rejected before pointer traversal begins.
#[inline(never)]
pub unsafe fn delta2d_decode_xor(length0: usize, length1: usize, chunk_buffer: &mut [f32]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let data = chunk_buffer[..length].as_mut_ptr();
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

/// Applies the row-wise f32 XOR transform in place.
///
/// # Safety
///
/// A short slice is rejected before pointer traversal begins.
#[inline(never)]
pub unsafe fn delta2d_encode_xor(length0: usize, length1: usize, chunk_buffer: &mut [f32]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let data = chunk_buffer[..length].as_mut_ptr();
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

/// Reproduces the legacy C f64 XOR decode, including its 32-bit word stride.
///
/// # Safety
///
/// The dimensions must describe elements within `chunk_buffer`.
pub unsafe fn delta2d_decode_xor_double(length0: usize, length1: usize, chunk_buffer: &mut [f64]) {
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
    let buf_i32 = std::slice::from_raw_parts_mut(exact_buffer.as_mut_ptr() as *mut i32, words_len);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_xor_avx512_width(length1) && crate::cpu::avx512f() {
        delta2d_decode_xor_words_avx512(length0, length1, buf_i32.as_mut_ptr());
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if crate::cpu::avx2() {
        if length1 == 128 {
            delta2d_decode_xor_words_128_avx2(length0, buf_i32.as_mut_ptr());
        } else {
            delta2d_decode_xor_words_avx2(length0, length1, buf_i32.as_mut_ptr());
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
/// # Safety
///
/// The dimensions must describe elements within `chunk_buffer`.
pub unsafe fn delta2d_encode_xor_double(length0: usize, length1: usize, chunk_buffer: &mut [f64]) {
    if length0 <= 1 || length1 == 0 {
        return;
    }
    let length = length0
        .checked_mul(length1)
        .expect("delta2d dimensions overflow");
    let exact_buffer = &mut chunk_buffer[..length];
    let words_len = length.checked_mul(2).expect("delta2d word count overflow");
    // Same as decode: replicate C's int* cast with stride length1 (not length1*2).
    let buf_i32 = std::slice::from_raw_parts_mut(exact_buffer.as_mut_ptr() as *mut i32, words_len);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if is_xor_avx512_width(length1) && crate::cpu::avx512f() {
        delta2d_encode_xor_words_avx512(length0, length1, buf_i32.as_mut_ptr());
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if crate::cpu::avx2() {
        if length1 == 128 {
            delta2d_encode_xor_words_128_avx2(length0, buf_i32.as_mut_ptr());
        } else {
            delta2d_encode_xor_words_avx2(length0, length1, buf_i32.as_mut_ptr());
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
        unsafe { delta2d_encode16(4, 16, &mut buf) };
        unsafe { delta2d_decode16(4, 16, &mut buf) };
        assert_eq!(buf, orig);
    }

    #[test]
    fn delta2d_i16_128_column_fast_path_rt() {
        let mut buf: Vec<i16> = (0..128 * 7)
            .map(|index| (index as i16).wrapping_mul(31).wrapping_add(7))
            .collect();
        let original = buf.clone();
        unsafe { delta2d_encode16(7, 128, &mut buf) };
        unsafe { delta2d_decode16(7, 128, &mut buf) };
        assert_eq!(buf, original);
    }

    #[test]
    fn delta2d_i32_rt() {
        let mut buf: Vec<i32> = (0..64).map(|i| i as i32).collect();
        let orig = buf.clone();
        unsafe { delta2d_encode32(4, 16, &mut buf) };
        unsafe { delta2d_decode32(4, 16, &mut buf) };
        assert_eq!(buf, orig);
    }

    #[test]
    fn delta2d_f32_xor_rt() {
        let mut buf: Vec<f32> = (0..64).map(|i| (i as f32) * 1.5).collect();
        let orig = buf.clone();
        unsafe { delta2d_encode_xor(4, 16, &mut buf) };
        unsafe { delta2d_decode_xor(4, 16, &mut buf) };
        assert_eq!(buf, orig);
    }

    #[test]
    fn delta2d_i8_agreed_shapes_round_trip() {
        for &(rows, columns) in &[(128, 128), (32, 512), (512, 32)] {
            let mut buffer: Vec<i8> = (0..rows * columns)
                .map(|index| (index as i8).wrapping_mul(37).wrapping_add(11))
                .collect();
            let original = buffer.clone();
            unsafe { delta2d_encode8(rows, columns, &mut buffer) };
            unsafe { delta2d_decode8(rows, columns, &mut buffer) };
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

            unsafe { delta2d_encode_xor_double(rows, columns, &mut buffer) };
            let encoded_tail = unsafe {
                std::slice::from_raw_parts(buffer.as_ptr().cast::<i32>().add(word_len), word_len)
            };
            assert_eq!(encoded_tail, original_tail, "shape {rows}x{columns}");

            unsafe { delta2d_decode_xor_double(rows, columns, &mut buffer) };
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
