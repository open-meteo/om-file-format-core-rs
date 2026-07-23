macro_rules! define_delta2d_wrapping {
    ($decode:ident, $encode:ident, $type:ty) => {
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

define_delta2d_wrapping!(delta2d_decode8, delta2d_encode8, i8);
define_delta2d_wrapping!(delta2d_decode32, delta2d_encode32, i32);
define_delta2d_wrapping!(delta2d_decode64, delta2d_encode64, i64);

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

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
    if length1 == 128 && is_x86_feature_detected!("avx2") {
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
    if length0 <= 1 {
        return;
    }
    // The C implementation casts double* → int* and XORs with stride length1
    // (not length1*2). This means it only touches the first `length1` 32-bit
    // words per row — the second half of each f64 is left untouched.
    // We replicate this exactly to maintain bit-identical output with C.
    let buf_i32 = std::slice::from_raw_parts_mut(
        chunk_buffer.as_mut_ptr() as *mut i32,
        chunk_buffer.len() * 2,
    );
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
    if length0 <= 1 {
        return;
    }
    // Same as decode: replicate C's int* cast with stride length1 (not length1*2).
    let buf_i32 = std::slice::from_raw_parts_mut(
        chunk_buffer.as_mut_ptr() as *mut i32,
        chunk_buffer.len() * 2,
    );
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
}
