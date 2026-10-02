//! Row-wise delta/XOR filters. Safe loops provide auto-vectorized kernels;
//! optional x86 ISA selection occurs once per operation, outside the row loops.

// Both helpers receive an exact rectangle with at least two nonempty rows.
#[inline]
fn decode_rows<T: Copy>(data: &mut [T], width: usize, combine: impl Fn(T, T) -> T) {
    let mut rows = data.chunks_exact_mut(width);
    let mut previous = rows.next().unwrap();
    for current in rows {
        for (value, &prior) in current.iter_mut().zip(previous.iter()) {
            *value = combine(*value, prior);
        }
        previous = current;
    }
}

#[inline]
fn encode_rows<T: Copy>(data: &mut [T], width: usize, combine: impl Fn(T, T) -> T) {
    let mut rows = data.rchunks_exact_mut(width);
    let mut current = rows.next().unwrap();
    for previous in rows {
        for (value, &prior) in current.iter_mut().zip(previous.iter()) {
            *value = combine(*value, prior);
        }
        current = previous;
    }
}

// Fixed arrays expose common row widths to LLVM. Narrow decoding and wider
// element encoding keep dynamic rows to avoid strided gather/scatter code.
#[inline(always)]
fn fixed_rows<T: Copy, const DECODE: bool, const WIDTH: usize>(
    data: &mut [T],
    combine: impl Fn(T, T) -> T,
) {
    let (rows, tail) = data.as_chunks_mut::<WIDTH>();
    debug_assert!(tail.is_empty());
    if DECODE {
        let (mut previous, rest) = rows.split_first_mut().unwrap();
        for current in rest {
            for column in 0..WIDTH {
                current[column] = combine(current[column], previous[column]);
            }
            previous = current;
        }
    } else {
        let (mut current, rest) = rows.split_last_mut().unwrap();
        for previous in rest.iter_mut().rev() {
            for column in 0..WIDTH {
                current[column] = combine(current[column], previous[column]);
            }
            current = previous;
        }
    }
}

#[inline(always)]
fn rows<T: Copy, const DECODE: bool, const SPECIALIZE_ENCODE_32: bool>(
    data: &mut [T],
    width: usize,
    combine: impl Fn(T, T) -> T,
) {
    match width {
        128 => fixed_rows::<T, DECODE, 128>(data, combine),
        512 => fixed_rows::<T, DECODE, 512>(data, combine),
        32 if SPECIALIZE_ENCODE_32 && !DECODE => fixed_rows::<T, false, 32>(data, combine),
        _ if DECODE => decode_rows(data, width, combine),
        _ => encode_rows(data, width, combine),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn rows_avx2<T: Copy, const DECODE: bool, const SPECIALIZE_ENCODE_32: bool>(
    data: &mut [T],
    width: usize,
    combine: impl Fn(T, T) -> T,
) {
    rows::<T, DECODE, SPECIALIZE_ENCODE_32>(data, width, combine);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn rows_avx512<T: Copy, const DECODE: bool, const SPECIALIZE_ENCODE_32: bool>(
    data: &mut [T],
    width: usize,
    combine: impl Fn(T, T) -> T,
) {
    rows::<T, DECODE, SPECIALIZE_ENCODE_32>(data, width, combine);
}

#[inline]
fn transform<T: Copy, const DECODE: bool, const SPECIALIZE_ENCODE_32: bool>(
    data: &mut [T],
    width: usize,
    combine: impl Fn(T, T) -> T,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            // SAFETY: both required ISA features were detected. The kernel
            // itself only uses safe slices and wrapping/bitwise operations.
            unsafe { rows_avx512::<T, DECODE, SPECIALIZE_ENCODE_32>(data, width, combine) };
            return;
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was detected before entering this function.
            unsafe { rows_avx2::<T, DECODE, SPECIALIZE_ENCODE_32>(data, width, combine) };
            return;
        }
    }
    rows::<T, DECODE, SPECIALIZE_ENCODE_32>(data, width, combine);
}

macro_rules! integer_filter {
    ($decode:ident, $encode:ident, $ty:ty, $fixed:literal) => {
        /// Inverts the row-wise wrapping delta transform.
        ///
        /// # Panics
        /// For two or more nonempty rows, panics if the dimensions overflow
        /// or the slice is shorter than their product.
        #[inline(never)]
        pub fn $decode(length0: usize, length1: usize, data: &mut [$ty]) {
            if length0 <= 1 || length1 == 0 {
                return;
            }
            let length = length0
                .checked_mul(length1)
                .expect("delta2d dimensions overflow");
            transform::<_, true, false>(&mut data[..length], length1, <$ty>::wrapping_add);
        }
        /// Applies the row-wise wrapping delta transform.
        ///
        /// # Panics
        /// For two or more nonempty rows, panics if the dimensions overflow
        /// or the slice is shorter than their product.
        #[inline(never)]
        pub fn $encode(length0: usize, length1: usize, data: &mut [$ty]) {
            if length0 <= 1 || length1 == 0 {
                return;
            }
            let length = length0
                .checked_mul(length1)
                .expect("delta2d dimensions overflow");
            transform::<_, false, $fixed>(&mut data[..length], length1, <$ty>::wrapping_sub);
        }
    };
}
integer_filter!(delta2d_decode8, delta2d_encode8, i8, true);
integer_filter!(delta2d_decode16, delta2d_encode16, i16, true);
integer_filter!(delta2d_decode32, delta2d_encode32, i32, false);
integer_filter!(delta2d_decode64, delta2d_encode64, i64, false);

macro_rules! xor_filter {
    ($name:ident, $ty:ty, $decode:literal, $words:ident) => {
        /// Applies the bit-preserving row-wise XOR transform.
        ///
        /// # Panics
        /// For two or more nonempty rows, panics if the dimensions overflow
        /// or the slice is shorter than their product.
        #[inline(never)]
        pub fn $name(length0: usize, length1: usize, data: &mut [$ty]) {
            if length0 <= 1 || length1 == 0 {
                return;
            }
            let length = length0
                .checked_mul(length1)
                .expect("delta2d dimensions overflow");
            let data = &mut data[..length];
            $words::<$decode>(data, length1);
        }
    };
}
#[inline]
fn xor_f32<const DECODE: bool>(data: &mut [f32], width: usize) {
    transform::<_, DECODE, false>(data, width, |a, b| {
        f32::from_bits(a.to_bits() ^ b.to_bits())
    });
}
#[inline]
fn xor_f64_compat<const DECODE: bool>(data: &mut [f64], width: usize) {
    // The C double filter transforms only data.len() 32-bit words, not all
    // 64-bit elements. Preserve its native word order and untouched second half.
    // SAFETY: f64 storage is aligned for u32; every initialized f64 bit pattern
    // is valid u32 storage and vice versa. This exclusive borrow covers only
    // the first half of the validated allocation and does not outlive `data`.
    let words =
        unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u32>(), data.len()) };
    transform::<_, DECODE, false>(words, width, |a, b| a ^ b);
}
xor_filter!(delta2d_decode_xor, f32, true, xor_f32);
xor_filter!(delta2d_encode_xor, f32, false, xor_f32);
xor_filter!(delta2d_decode_xor_double, f64, true, xor_f64_compat);
xor_filter!(delta2d_encode_xor_double, f64, false, xor_f64_compat);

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
    fn compat_f64_xor_agreed_shapes_round_trip_without_touching_tail_words() {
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

    #[test]
    fn portable_row_traversal_matches_math() {
        macro_rules! check {
            ($ty:ty) => {
                for rows in [2, 3, 7] {
                    for width in [1, 2, 3, 7, 15, 16, 31, 32, 63, 64, 127, 128, 129, 511, 512] {
                        let len = rows * width;
                        let input: Vec<$ty> = (0..len)
                            .map(|i| (i as $ty).wrapping_mul(79).wrapping_add(<$ty>::MAX))
                            .collect();
                        let expected: Vec<$ty> = (0..len)
                            .map(|i| {
                                if i < width {
                                    input[i]
                                } else {
                                    input[i].wrapping_sub(input[i - width])
                                }
                            })
                            .collect();
                        let mut guarded = vec![<$ty>::MIN; len + 2];
                        guarded[1..len + 1].copy_from_slice(&input);
                        encode_rows(&mut guarded[1..len + 1], width, <$ty>::wrapping_sub);
                        assert_eq!(&guarded[1..len + 1], expected);
                        decode_rows(&mut guarded[1..len + 1], width, <$ty>::wrapping_add);
                        assert_eq!(&guarded[1..len + 1], input);
                        assert_eq!(guarded[0], <$ty>::MIN);
                        assert_eq!(guarded[len + 1], <$ty>::MIN);
                    }
                }
            };
        }
        check!(i8);
        check!(i16);
        check!(i32);
        check!(i64);
    }

    #[test]
    fn public_integer_filters_match_math_at_boundaries() {
        macro_rules! check {
            ($ty:ty, $encode:ident, $decode:ident) => {
                for rows in [0usize, 1, 2, 3, 7] {
                    for width in [
                        0usize, 1, 7, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513,
                    ] {
                        let length = rows * width;
                        let input: Vec<$ty> = (0..length)
                            .map(|i| (i as $ty).wrapping_mul(79).wrapping_add(<$ty>::MAX))
                            .collect();
                        let expected: Vec<$ty> = (0..length)
                            .map(|i| {
                                if i < width {
                                    input[i]
                                } else {
                                    input[i].wrapping_sub(input[i - width])
                                }
                            })
                            .collect();
                        let mut buffer = vec![<$ty>::MIN; length + 2];
                        buffer[1..length + 1].copy_from_slice(&input);
                        $encode(rows, width, &mut buffer[1..length + 1]);
                        assert_eq!(&buffer[1..length + 1], expected);
                        $decode(rows, width, &mut buffer[1..length + 1]);
                        assert_eq!(&buffer[1..length + 1], input);
                        assert_eq!(buffer[0], <$ty>::MIN);
                        assert_eq!(buffer[length + 1], <$ty>::MIN);
                    }
                }
            };
        }
        check!(i8, delta2d_encode8, delta2d_decode8);
        check!(i16, delta2d_encode16, delta2d_decode16);
        check!(i32, delta2d_encode32, delta2d_decode32);
        check!(i64, delta2d_encode64, delta2d_decode64);
    }

    #[test]
    fn compat_xor_odd_rows_preserve_word_layout_and_tail() {
        for (rows, width) in [(2, 1), (3, 3), (7, 17), (3, 129)] {
            let length = rows * width;
            let mut data: Vec<f64> = (0..length)
                .map(|i| f64::from_bits((i as u64).wrapping_mul(0x9e3779b97f4a7c15)))
                .collect();
            let original: Vec<u64> = data.iter().map(|x| x.to_bits()).collect();
            let input: Vec<u32> = original
                .iter()
                .flat_map(|x| {
                    let bytes = x.to_ne_bytes();
                    [
                        u32::from_ne_bytes(bytes[..4].try_into().unwrap()),
                        u32::from_ne_bytes(bytes[4..].try_into().unwrap()),
                    ]
                })
                .collect();
            let mut expected = input.clone();
            for i in width..length {
                expected[i] ^= input[i - width];
            }
            delta2d_encode_xor_double(rows, width, &mut data);
            let actual: Vec<u32> = data
                .iter()
                .flat_map(|x| {
                    let bytes = x.to_bits().to_ne_bytes();
                    [
                        u32::from_ne_bytes(bytes[..4].try_into().unwrap()),
                        u32::from_ne_bytes(bytes[4..].try_into().unwrap()),
                    ]
                })
                .collect();
            assert_eq!(actual, expected);
            delta2d_decode_xor_double(rows, width, &mut data);
            assert_eq!(
                data.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                original
            );
        }
    }

    #[test]
    fn f32_xor_preserves_special_bit_patterns() {
        let patterns = [
            0, 0x80000000, 1, 0x007fffff, 0x7f800000, 0xff800000, 0x7fc01234, 0x7f801234,
            0xffc05678,
        ];
        for width in [1, 17, 32, 128, 512] {
            let input: Vec<u32> = (0..3 * width)
                .map(|i| patterns[i % patterns.len()])
                .collect();
            let expected: Vec<u32> = (0..input.len())
                .map(|i| {
                    if i < width {
                        input[i]
                    } else {
                        input[i] ^ input[i - width]
                    }
                })
                .collect();
            let mut data: Vec<f32> = input.iter().copied().map(f32::from_bits).collect();
            delta2d_encode_xor(3, width, &mut data);
            assert_eq!(
                data.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected
            );
            delta2d_decode_xor(3, width, &mut data);
            assert_eq!(data.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), input);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn optional_isa_rows_match_portable() {
        for width in [17, 32, 128, 512] {
            let input: Vec<i16> = (0..3 * width)
                .map(|i| (i as i16).wrapping_mul(977))
                .collect();
            let mut expected = input.clone();
            encode_rows(&mut expected, width, i16::wrapping_sub);
            if is_x86_feature_detected!("avx2") {
                let mut data = input.clone();
                unsafe {
                    rows_avx2::<_, false, true>(&mut data, width, i16::wrapping_sub);
                    assert_eq!(data, expected);
                    rows_avx2::<_, true, false>(&mut data, width, i16::wrapping_add);
                }
                assert_eq!(data, input);
            }
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                let mut data = input.clone();
                unsafe {
                    rows_avx512::<_, false, true>(&mut data, width, i16::wrapping_sub);
                    assert_eq!(data, expected);
                    rows_avx512::<_, true, false>(&mut data, width, i16::wrapping_add);
                }
                assert_eq!(data, input);
            }
        }
    }
}
