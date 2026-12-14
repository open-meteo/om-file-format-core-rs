use om_file_format_core::codec::{fpx, Error};

macro_rules! roundtrip_test {
    ($name:ident, $ty:ty, $encode:ident, $decode:ident, $bound:ident, $special:expr) => {
        #[test]
        fn $name() {
            let special: &[$ty] = &$special;
            for count in [0, 1, 2, 7, 31, 32, 33, 127, 128, 129, 255, 256, 257, 385] {
                for start in [0, <$ty>::MAX, (1 as $ty) << (<$ty>::BITS - 1)] {
                    let values: Vec<$ty> = (0..count).map(|i| special[i % special.len()]).collect();
                    let mut encoded = vec![0xa5; fpx::$bound(count).unwrap() + 2];
                    let end = encoded.len() - 1;
                    let written = fpx::$encode(&values, start, &mut encoded[1..end]).unwrap();
                    assert_eq!(encoded[0], 0xa5);
                    assert!(encoded[written + 1..].iter().all(|&x| x == 0xa5));
                    let mut decoded = vec![42 as $ty; count + 2];
                    let consumed =
                        fpx::$decode(&encoded[1..1 + written], start, &mut decoded[1..count + 1])
                            .unwrap();
                    assert_eq!(consumed, written);
                    assert_eq!(&decoded[1..count + 1], values);
                    assert_eq!(decoded[0], 42);
                    assert_eq!(decoded[count + 1], 42);
                    // Extra caller bytes are neither required nor consumed.
                    assert_eq!(
                        fpx::$decode(&encoded[1..], start, &mut decoded[1..count + 1]),
                        Ok(written)
                    );
                }
            }
            assert_eq!(fpx::$bound(usize::MAX), Err(Error::Overflow));
        }
    };
}

roundtrip_test!(
    bit_patterns32,
    u32,
    encode32,
    decode32,
    max_encoded_len32,
    [
        0,
        0x80000000,
        1,
        0x007fffff,
        0x00800000,
        0x3f800000,
        0x7f800000,
        0xff800000,
        0x7fc00001,
        0xffa12345,
        u32::MAX
    ]
);

roundtrip_test!(
    bit_patterns64,
    u64,
    encode64,
    decode64,
    max_encoded_len64,
    [
        0,
        0x8000000000000000,
        1,
        0x000fffffffffffff,
        0x0010000000000000,
        0x3ff0000000000000,
        0x7ff0000000000000,
        0xfff0000000000000,
        0x7ff8000000000001,
        0xfff123456789abcd,
        u64::MAX
    ]
);

#[test]
fn zero_differences_and_predictor_continuity() {
    let mut bytes = [0; 64];
    assert_eq!(fpx::encode32(&[42; 385], 42, &mut bytes), Ok(8));
    assert_eq!(&bytes[..8], &[32, 0, 32, 0, 32, 0, 32, 0]);
    let mut output32 = [0; 385];
    assert_eq!(fpx::decode32(&bytes[..8], 42, &mut output32), Ok(8));
    assert_eq!(output32, [42; 385]);

    assert_eq!(fpx::encode64(&[42; 385], 42, &mut bytes), Ok(8));
    assert_eq!(&bytes[..8], &[64, 0, 64, 0, 64, 0, 64, 0]);
    let mut output64 = [0; 385];
    assert_eq!(fpx::decode64(&bytes[..8], 42, &mut output64), Ok(8));
    assert_eq!(output64, [42; 385]);

    // With only the shift byte available, preserve the prefix exactly.
    for cap in 0..8 {
        let mut out = [0xa5; 9];
        assert_eq!(
            fpx::encode64(&[42; 385], 42, &mut out[..cap]),
            Err(Error::InsufficientOutput)
        );
        assert_eq!(out[..cap], bytes[..cap]);
        assert!(out[cap..].iter().all(|&b| b == 0xa5));
    }

    // The first block changes the predictor; all subsequent differences are zero.
    let n = fpx::encode64(&[43; 385], 42, &mut bytes).unwrap();
    assert_eq!(&bytes[n - 6..n], &[64, 0, 64, 0, 64, 0]);
    assert_eq!(fpx::decode64(&bytes[..n], 42, &mut output64), Ok(n));
    assert_eq!(output64, [43; 385]);
}

#[test]
fn truncation_and_output_capacity_all_prefixes() {
    let values: Vec<u64> = (0..257u64)
        .map(|i| {
            i.wrapping_mul(0x123456789abcdef)
                .rotate_left((i % 64) as u32)
        })
        .collect();
    let mut encoded = vec![0; fpx::max_encoded_len64(values.len()).unwrap()];
    let n = fpx::encode64(&values, 123, &mut encoded).unwrap();
    for prefix in 0..n {
        let mut output = [0u64; 259];
        assert_eq!(
            fpx::decode64(&encoded[..prefix], 123, &mut output[1..258]),
            Err(Error::Truncated),
            "prefix {prefix}"
        );
        assert_eq!(output[0], 0);
        assert_eq!(output[258], 0);
        let mut limited = vec![0xa5; prefix + 2];
        assert_eq!(
            fpx::encode64(&values, 123, &mut limited[1..prefix + 1]),
            Err(Error::InsufficientOutput)
        );
        assert_eq!(limited[0], 0xa5);
        assert_eq!(limited[prefix + 1], 0xa5);
    }
}

#[test]
fn malformed_shifts_and_empty_streams() {
    for shift in 33..=255 {
        assert_eq!(
            fpx::decode32(&[shift, 0], 0, &mut [0]),
            Err(Error::InvalidEncoding)
        );
    }
    for shift in 65..=255 {
        assert_eq!(
            fpx::decode64(&[shift, 0], 0, &mut [0]),
            Err(Error::InvalidEncoding)
        );
    }
    assert_eq!(fpx::encode32(&[], 1, &mut []), Ok(0));
    assert_eq!(fpx::encode64(&[], 1, &mut []), Ok(0));
    assert_eq!(fpx::decode32(&[], 1, &mut []), Ok(0));
    assert_eq!(fpx::decode64(&[255], 1, &mut []), Ok(0));
    assert_eq!(fpx::max_encoded_len32(0), Ok(0));
    assert_eq!(fpx::max_encoded_len64(0), Ok(0));
}

#[test]
fn mathematical_short_block_bytes() {
    // Differences 1 and 2 become reversed shifted words 2 and 1.
    // Their horizontal 2-bit payload is 2 | (1 << 2) = 6.
    let mut encoded = [0; 3];
    assert_eq!(fpx::encode32(&[1, 3], 0, &mut encoded), Ok(3));
    assert_eq!(encoded, [30, 2, 6]);
    assert_eq!(fpx::encode64(&[1, 3], 0, &mut encoded), Ok(3));
    assert_eq!(encoded, [62, 2, 6]);
    for prefix in 0..3 {
        assert_eq!(
            fpx::decode32(&[30, 2, 6][..prefix], 0, &mut [0; 2]),
            Err(Error::Truncated)
        );
    }
}

macro_rules! reconstruction_test {
    ($name:ident, $ty:ty, $reconstruct:ident, $special:expr) => {
        #[test]
        fn $name() {
            let start: $ty = 42;
            let sentinel: $ty = 99;
            for count in [0, 1, 2, 7, 31, 32, 33, 127, 128] {
                for shift in 0..=<$ty>::BITS as u8 {
                    // A residual of 1 toggles exactly bit W-1-shift, except
                    // the word-width shift which leaves the predictor intact.
                    let toggle = if u32::from(shift) == <$ty>::BITS {
                        0
                    } else {
                        (1 as $ty) << (<$ty>::BITS - 1 - u32::from(shift))
                    };
                    let words = vec![1; count];
                    let mut output = vec![sentinel; count + 3];
                    let state = fpx::$reconstruct(&words, shift, start, &mut output[1..]).unwrap();
                    for i in 0..count {
                        assert_eq!(output[i + 1], start ^ if i % 2 == 0 { toggle } else { 0 });
                    }
                    assert_eq!(state, start ^ if count % 2 == 1 { toggle } else { 0 });
                    assert_eq!(output[0], sentinel);
                    assert_eq!(&output[count + 1..], &[sentinel; 2]);
                    for capacity in 0..count {
                        let mut short = vec![sentinel; capacity + 2];
                        assert_eq!(
                            fpx::$reconstruct(&words, shift, start, &mut short[1..capacity + 1]),
                            Err(Error::InsufficientOutput)
                        );
                        assert!(short.iter().all(|&word| word == sentinel));
                    }
                }
            }
            // Include arbitrary nonzero transformed words at the width shift.
            let mut output = [sentinel; 128];
            assert_eq!(
                fpx::$reconstruct(&[<$ty>::MAX; 128], <$ty>::BITS as u8, start, &mut output),
                Ok(start)
            );
            assert_eq!(output, [start; 128]);
            for shift in (<$ty>::BITS as u8 + 1)..=255 {
                assert_eq!(
                    fpx::$reconstruct(&[1], shift, start, &mut output),
                    Err(Error::InvalidEncoding)
                );
                assert_eq!(
                    fpx::$reconstruct(&[], shift, start, &mut []),
                    Err(Error::InvalidEncoding)
                );
                assert_eq!(output, [start; 128]);
            }
            let mut oversized = [sentinel; 129];
            assert_eq!(
                fpx::$reconstruct(&[0; 129], 0, start, &mut oversized),
                Err(Error::InvalidParameter)
            );
            assert_eq!(oversized, [sentinel; 129]);

            // Literal IEEE bit patterns, compared as integers, across a block
            // boundary. At shift zero bit reversal is its own inverse.
            let special: &[$ty] = &$special;
            let expected: Vec<$ty> = (0..257).map(|i| special[i % special.len()]).collect();
            let mut previous = start;
            let words: Vec<$ty> = expected
                .iter()
                .map(|&value| {
                    let word = (value ^ previous).reverse_bits();
                    previous = value;
                    word
                })
                .collect();
            let mut output = vec![sentinel; expected.len()];
            let mut predictor = start;
            for (words, out) in words.chunks(128).zip(output.chunks_mut(128)) {
                predictor = fpx::$reconstruct(words, 0, predictor, out).unwrap();
                assert_eq!(predictor, *out.last().unwrap());
            }
            assert_eq!(output, expected);
        }
    };
}

reconstruction_test!(
    reconstruct_block32,
    u32,
    reconstruct32,
    [0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x7f800000, 0xff800000, 0x7fc00001, 0xffa12345]
);

reconstruction_test!(
    reconstruct_block64,
    u64,
    reconstruct64,
    [
        0,
        0x8000000000000000,
        1,
        0x000fffffffffffff,
        0x0010000000000000,
        0x7ff0000000000000,
        0xfff0000000000000,
        0x7ff8000000000001,
        0xfff123456789abcd
    ]
);

#[test]
fn capacity_arithmetic_includes_checked_shift_headers() {
    for (size, bound) in [
        (
            5usize,
            fpx::max_encoded_len32 as fn(usize) -> om_file_format_core::codec::Result<usize>,
        ),
        (9, fpx::max_encoded_len64),
    ] {
        let group_bytes = 128 * size + 1;
        let last =
            (usize::MAX / group_bytes) * 128 + (usize::MAX % group_bytes).saturating_sub(1) / size;
        assert_eq!(bound(0), Ok(0));
        assert_eq!(bound(1), Ok(size + 1));
        assert!(bound(last).is_ok());
        assert_eq!(bound(last + 1), Err(Error::Overflow));
    }
}

macro_rules! full_width_capacity {
    ($name:ident, $ty:ty, $bound:ident, $encode:ident, $decode:ident) => {
        #[test]
        fn $name() {
            let count = 1_048_576usize;
            let high = (1 as $ty) << (<$ty>::BITS - 1);
            let mut previous: $ty = 0;
            let values: Vec<$ty> = (0..count)
                .map(|i| {
                    // Reversal gives alternating full-width VP4 words high/high|1.
                    previous ^= if i & 1 == 0 { 1 } else { high | 1 };
                    previous
                })
                .collect();
            let bound = fpx::$bound(count).unwrap();
            let mut storage = vec![0xa5; bound + 2];
            let written = fpx::$encode(&values, 0, &mut storage[1..bound + 1]).unwrap();
            assert_eq!(
                written,
                count * std::mem::size_of::<$ty>() + 2 * count.div_ceil(128)
            );
            assert!(written > count * std::mem::size_of::<$ty>() + 2 * count.div_ceil(256));
            assert_eq!(storage[0], 0xa5);
            assert!(storage[written + 1..].iter().all(|&byte| byte == 0xa5));
            let mut output = vec![0; count];
            assert_eq!(
                fpx::$decode(&storage[1..written + 1], 0, &mut output),
                Ok(written)
            );
            assert_eq!(output, values);
        }
    };
}
full_width_capacity!(
    full_width_capacity32,
    u32,
    max_encoded_len32,
    encode32,
    decode32
);
full_width_capacity!(
    full_width_capacity64,
    u64,
    max_encoded_len64,
    encode64,
    decode64
);

macro_rules! full_width_payload_test {
    ($name:ident, $ty:ty, $decode:ident, $header:expr) => {
        #[test]
        fn $name() {
            for count in 1..=128 {
                for shift in 0..=<$ty>::BITS as u8 {
                    // Offset the wire payload and output to exercise unaligned
                    // loads, exact tails and unchanged adjacent sentinels.
                    let mut bytes = vec![0xa5, shift, $header];
                    let mut expected = Vec::new();
                    let mut previous = 42 as $ty;
                    for i in 0..count {
                        let word = (i as $ty).wrapping_mul(0x9e3779b9 as $ty);
                        bytes.extend_from_slice(&word.to_le_bytes());
                        previous ^= if shift == <$ty>::BITS as u8 {
                            0
                        } else {
                            word.reverse_bits() >> shift
                        };
                        expected.push(previous);
                    }
                    let mut out = vec![99 as $ty; count + 2];
                    assert_eq!(
                        fpx::$decode(&bytes[1..], 42, &mut out[1..count + 1]),
                        Ok(bytes.len() - 1)
                    );
                    assert_eq!(&out[1..count + 1], expected);
                    assert_eq!(out[0], 99);
                    assert_eq!(out[count + 1], 99);
                    assert_eq!(
                        fpx::$decode(&bytes[1..bytes.len() - 1], 42, &mut out[1..count + 1]),
                        Err(Error::Truncated)
                    );
                }
            }
        }
    };
}
full_width_payload_test!(full_width_direct32, u32, decode32, 32);
full_width_payload_test!(full_width_direct64, u64, decode64, 63);
