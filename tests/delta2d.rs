//! Public delta and XOR filters, checked against row arithmetic.
#![forbid(unsafe_code)]
use om_file_format_core::delta2d::*;

#[test]
fn public_integer_filters_match_math_at_boundaries() {
    macro_rules! check {
        ($ty:ty, $encode:ident, $decode:ident) => {
            for rows in [0usize, 1, 2, 3, 4, 7] {
                for width in [
                    0usize, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 104, 127, 128, 129,
                    511, 512, 513,
                ] {
                    let length = rows * width;
                    let (step, start) = match (rows, width) {
                        (4, 16) => (1, 0),
                        _ => (79, <$ty>::MAX),
                    };
                    let input: Vec<$ty> = (0..length)
                        .map(|i| (i as $ty).wrapping_mul(step).wrapping_add(start))
                        .collect();
                    let mut expected = input.clone();
                    for (value, &above) in expected.iter_mut().skip(width).zip(&input) {
                        *value = value.wrapping_sub(above);
                    }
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
fn integer_roundtrips_on_fixed_shapes() {
    let mut block = [0i16; 7 * 128];
    for (i, x) in block.iter_mut().enumerate() {
        *x = i as i16 * 31 + 7;
    }
    let original = block;
    delta2d_encode16(7, 128, &mut block);
    delta2d_decode16(7, 128, &mut block);
    assert_eq!(block, original);

    for (rows, width) in [(128, 128), (32, 512), (512, 32)] {
        let input: Vec<_> = (0..rows * width)
            .map(|i| (i as i8).wrapping_mul(37).wrapping_add(11))
            .collect();
        let mut data = input.clone();
        delta2d_encode8(rows, width, &mut data);
        delta2d_decode8(rows, width, &mut data);
        assert_eq!(data, input);
    }
}

#[test]
fn xor_double_transforms_every_bit_of_each_sample() {
    let words = |data: &[f64]| data.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (rows, width) in [
        (2, 1),
        (3, 3),
        (7, 17),
        (3, 129),
        (128, 128),
        (32, 512),
        (512, 32),
    ] {
        let n = rows * width;
        let mut data: Vec<_> = (0..n)
            .map(|i| f64::from_bits((i as u64).wrapping_mul(0x9e3779b97f4a7c15)))
            .collect();
        let input = words(&data);
        let mut expected = input.clone();
        for i in width..n {
            expected[i] ^= input[i - width];
        }
        delta2d_encode_xor_double(rows, width, &mut data);
        assert_eq!(words(&data), expected);
        delta2d_decode_xor_double(rows, width, &mut data);
        assert_eq!(words(&data), input);
    }
}

#[test]
fn f32_xor_preserves_special_bit_patterns() {
    let patterns = [
        0, 0x80000000, 1, 0x007fffff, 0x7f800000, 0xff800000, 0x7fc01234, 0x7f801234, 0xffc05678,
    ];
    for (rows, width) in [(4, 16), (3, 1), (3, 17), (3, 32), (3, 128), (3, 512)] {
        let input: Vec<u32> = (0..rows * width)
            .map(|i| {
                if rows == 4 {
                    (i as f32 * 1.5).to_bits()
                } else {
                    patterns[i % patterns.len()]
                }
            })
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
        delta2d_encode_xor(rows, width, &mut data);
        assert_eq!(
            data.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected
        );
        delta2d_decode_xor(rows, width, &mut data);
        assert_eq!(data.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), input);
    }
}
