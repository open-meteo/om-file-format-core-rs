use om_file_format_core::delta2d;

#[test]
fn integer_filters_round_trip_all_types_and_representative_shapes() {
    macro_rules! check {
        ($ty:ty, $encode:path, $decode:path) => {
            for (rows, columns) in [(1, 1), (2, 17), (17, 2), (32, 512), (128, 128), (512, 32)] {
                let original: Vec<$ty> = (0..rows * columns)
                    .map(|index| {
                        ((index / columns) as i64 * 7 + (index % columns) as i64 * 3) as $ty
                    })
                    .collect();
                let mut values = original.clone();
                unsafe {
                    $encode(rows, columns, &mut values);
                    $decode(rows, columns, &mut values);
                }
                assert_eq!(values, original, "{}x{}", rows, columns);
            }
        };
    }
    check!(i8, delta2d::delta2d_encode8, delta2d::delta2d_decode8);
    check!(i16, delta2d::delta2d_encode16, delta2d::delta2d_decode16);
    check!(i32, delta2d::delta2d_encode32, delta2d::delta2d_decode32);
    check!(i64, delta2d::delta2d_encode64, delta2d::delta2d_decode64);
}

#[test]
fn xor_filters_preserve_every_float_bit() {
    for (rows, columns) in [(1, 1), (3, 43), (32, 512), (128, 128), (512, 32)] {
        let original32: Vec<f32> = (0..rows * columns)
            .map(|index| f32::from_bits((index as u32).wrapping_mul(0x9e37_79b9)))
            .collect();
        let mut values32 = original32.clone();
        unsafe {
            delta2d::delta2d_encode_xor(rows, columns, &mut values32);
            delta2d::delta2d_decode_xor(rows, columns, &mut values32);
        }
        assert_eq!(
            values32
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            original32
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        let original64: Vec<f64> = (0..rows * columns)
            .map(|index| f64::from_bits((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            .collect();
        let mut values64 = original64.clone();
        unsafe {
            delta2d::delta2d_encode_xor_double(rows, columns, &mut values64);
            delta2d::delta2d_decode_xor_double(rows, columns, &mut values64);
        }
        assert_eq!(
            values64
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            original64
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }
}
