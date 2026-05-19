pub unsafe fn delta2d_decode8(length0: usize, length1: usize, chunk_buffer: &mut [i8]) {
    if length0 <= 1 {
        return;
    }
    for d0 in 1..length0 {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            chunk_buffer[idx] = chunk_buffer[idx].wrapping_add(chunk_buffer[prev]);
        }
    }
}

pub unsafe fn delta2d_encode8(length0: usize, length1: usize, chunk_buffer: &mut [i8]) {
    if length0 <= 1 {
        return;
    }
    for d0 in (1..length0).rev() {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            chunk_buffer[idx] = chunk_buffer[idx].wrapping_sub(chunk_buffer[prev]);
        }
    }
}

pub unsafe fn delta2d_decode16(length0: usize, length1: usize, chunk_buffer: &mut [i16]) {
    if length0 <= 1 {
        return;
    }
    for d0 in 1..length0 {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            chunk_buffer[idx] = chunk_buffer[idx].wrapping_add(chunk_buffer[prev]);
        }
    }
}

pub unsafe fn delta2d_encode16(length0: usize, length1: usize, chunk_buffer: &mut [i16]) {
    if length0 <= 1 {
        return;
    }
    for d0 in (1..length0).rev() {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            chunk_buffer[idx] = chunk_buffer[idx].wrapping_sub(chunk_buffer[prev]);
        }
    }
}

pub unsafe fn delta2d_decode32(length0: usize, length1: usize, chunk_buffer: &mut [i32]) {
    if length0 <= 1 {
        return;
    }
    for d0 in 1..length0 {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            chunk_buffer[idx] = chunk_buffer[idx].wrapping_add(chunk_buffer[prev]);
        }
    }
}

pub unsafe fn delta2d_encode32(length0: usize, length1: usize, chunk_buffer: &mut [i32]) {
    if length0 <= 1 {
        return;
    }
    for d0 in (1..length0).rev() {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            chunk_buffer[idx] = chunk_buffer[idx].wrapping_sub(chunk_buffer[prev]);
        }
    }
}

pub unsafe fn delta2d_decode64(length0: usize, length1: usize, chunk_buffer: &mut [i64]) {
    if length0 <= 1 {
        return;
    }
    for d0 in 1..length0 {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            chunk_buffer[idx] = chunk_buffer[idx].wrapping_add(chunk_buffer[prev]);
        }
    }
}

pub unsafe fn delta2d_encode64(length0: usize, length1: usize, chunk_buffer: &mut [i64]) {
    if length0 <= 1 {
        return;
    }
    for d0 in (1..length0).rev() {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            chunk_buffer[idx] = chunk_buffer[idx].wrapping_sub(chunk_buffer[prev]);
        }
    }
}

pub unsafe fn delta2d_decode_xor(length0: usize, length1: usize, chunk_buffer: &mut [f32]) {
    if length0 <= 1 {
        return;
    }
    for d0 in 1..length0 {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            let a = chunk_buffer[idx].to_bits();
            let b = chunk_buffer[prev].to_bits();
            chunk_buffer[idx] = f32::from_bits(a ^ b);
        }
    }
}

pub unsafe fn delta2d_encode_xor(length0: usize, length1: usize, chunk_buffer: &mut [f32]) {
    if length0 <= 1 {
        return;
    }
    for d0 in (1..length0).rev() {
        for d1 in 0..length1 {
            let idx = d0 * length1 + d1;
            let prev = (d0 - 1) * length1 + d1;
            let a = chunk_buffer[idx].to_bits();
            let b = chunk_buffer[prev].to_bits();
            chunk_buffer[idx] = f32::from_bits(a ^ b);
        }
    }
}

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
