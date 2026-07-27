//! x86_64 delta and legacy-XOR kernels.
//!
//! Callers validate the complete shape and runtime CPU feature before entry.

use core::arch::x86_64::*;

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

pub(super) unsafe fn delta2d_decode8_avx512(length0: usize, length1: usize, data: *mut i8) {
    match length1 {
        128 => delta2d_decode8_width_avx512::<128>(length0, data),
        512 => delta2d_decode8_width_avx512::<512>(length0, data),
        _ => unreachable!(),
    }
}

pub(super) unsafe fn delta2d_encode8_avx512(length0: usize, length1: usize, data: *mut i8) {
    match length1 {
        128 => delta2d_encode8_width_avx512::<128>(length0, data),
        512 => delta2d_encode8_width_avx512::<512>(length0, data),
        _ => unreachable!(),
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn delta2d_decode16_avx2(length0: usize, length1: usize, data: *mut i16) {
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

pub(super) unsafe fn delta2d_decode_xor_words_avx512(
    length0: usize,
    length1: usize,
    data: *mut i32,
) {
    match length1 {
        32 => delta2d_decode_xor_words_width_avx512::<32>(length0, data),
        128 => delta2d_decode_xor_words_width_avx512::<128>(length0, data),
        512 => delta2d_decode_xor_words_width_avx512::<512>(length0, data),
        _ => unreachable!(),
    }
}

pub(super) unsafe fn delta2d_encode_xor_words_avx512(
    length0: usize,
    length1: usize,
    data: *mut i32,
) {
    match length1 {
        32 => delta2d_encode_xor_words_width_avx512::<32>(length0, data),
        128 => delta2d_encode_xor_words_width_avx512::<128>(length0, data),
        512 => delta2d_encode_xor_words_width_avx512::<512>(length0, data),
        _ => unreachable!(),
    }
}

#[target_feature(enable = "avx2")]
#[inline(never)]
pub(super) unsafe fn delta2d_decode_xor_words_128_avx2(length0: usize, data: *mut i32) {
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

#[target_feature(enable = "avx2")]
#[inline(never)]
pub(super) unsafe fn delta2d_encode_xor_words_128_avx2(length0: usize, data: *mut i32) {
    let mut current = data.add((length0 - 1) * 128);
    for _ in (1..length0).rev() {
        let previous = current.sub(128);
        for column in 0..128 {
            *current.add(column) ^= *previous.add(column);
        }
        current = previous;
    }
}

#[target_feature(enable = "avx2")]
#[inline(never)]
pub(super) unsafe fn delta2d_decode_xor_words_avx2(length0: usize, length1: usize, data: *mut i32) {
    let mut previous = data;
    let mut current = data.add(length1);
    for _ in 1..length0 {
        xor_words_row_avx2(previous, current, length1);
        previous = current;
        current = current.add(length1);
    }
}

#[target_feature(enable = "avx2")]
#[inline(never)]
pub(super) unsafe fn delta2d_encode_xor_words_avx2(length0: usize, length1: usize, data: *mut i32) {
    let mut current = data.add((length0 - 1) * length1);
    for _ in (1..length0).rev() {
        let previous = current.sub(length1);
        xor_words_row_avx2(previous, current, length1);
        current = previous;
    }
}
