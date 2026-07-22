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
define_delta2d_wrapping!(delta2d_decode16, delta2d_encode16, i16);
define_delta2d_wrapping!(delta2d_decode32, delta2d_encode32, i32);
define_delta2d_wrapping!(delta2d_decode64, delta2d_encode64, i64);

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
