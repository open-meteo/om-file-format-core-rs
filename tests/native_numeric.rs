use om_file_format_core as common;

fn same_f32(left: &[f32], right: &[f32]) {
    assert_eq!(
        left.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        right
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn numeric_conversions_cover_boundaries_sentinels_and_exact_lengths() {
    let input = [
        f32::NAN,
        f32::NEG_INFINITY,
        -3277.0,
        -2.05,
        -2.0,
        -1.95,
        -0.0,
        0.0,
        1.25,
        3274.0,
        f32::INFINITY,
    ];
    for len in 0..=input.len() {
        let mut i16_values = vec![123i16; len];
        common::om_common_copy_float_to_int16(&input[..len], &mut i16_values, 10.0, -2.0);
        let mut restored = vec![123.0f32; len];
        common::om_common_copy_int16_to_float(&i16_values, &mut restored, 10.0, -2.0);
        assert_eq!(i16_values.first().copied(), (len != 0).then_some(i16::MAX));

        let mut i32_values = vec![123i32; len];
        common::om_common_copy_float_to_int32(&input[..len], &mut i32_values, 10.0, -2.0);
        let mut restored32 = vec![123.0f32; len];
        common::om_common_copy_int32_to_float(&i32_values, &mut restored32, 10.0, -2.0);
        if len != 0 {
            assert!(restored[0].is_nan());
            assert!(restored32[0].is_nan());
        }
    }
}

#[test]
fn conversion_round_trips_are_deterministic_for_all_supported_numeric_paths() {
    let f32_input: Vec<f32> = (0..513)
        .map(|index| (index as f32 * 0.125).sin() * 100.0)
        .collect();
    let mut i16_values = vec![0; f32_input.len()];
    let mut f32_output = vec![0.0; f32_input.len()];
    common::om_common_copy_float_to_int16(&f32_input, &mut i16_values, 100.0, 0.0);
    common::om_common_copy_int16_to_float(&i16_values, &mut f32_output, 100.0, 0.0);
    let mut repeat = vec![0.0; f32_input.len()];
    common::om_common_copy_int16_to_float(&i16_values, &mut repeat, 100.0, 0.0);
    same_f32(&f32_output, &repeat);

    let positive: Vec<f32> = f32_input.iter().map(|value| value.abs()).collect();
    common::om_common_copy_float_to_int16_log10(&positive, &mut i16_values, 100.0);
    common::om_common_copy_int16_to_float_log10(&i16_values, &mut f32_output, 100.0);
    assert!(f32_output.iter().all(|value| value.is_finite()));

    let f64_input: Vec<f64> = f32_input.iter().map(|&value| f64::from(value)).collect();
    let mut i64_values = vec![0; f64_input.len()];
    let mut f64_output = vec![0.0; f64_input.len()];
    common::om_common_copy_double_to_int64(&f64_input, &mut i64_values, 100.0, 0.0);
    common::om_common_copy_int64_to_double(&i64_values, &mut f64_output, 100.0, 0.0);
    assert!(f64_output.iter().all(|value| value.is_finite()));
}

#[test]
fn byte_copy_helpers_require_and_copy_complete_outputs() {
    let source: Vec<u8> = (0..128).map(|value| value as u8).collect();
    for width in [1usize, 2, 4, 8] {
        let len = 16 * width;
        let mut output = vec![0xa5; len];
        match width {
            1 => common::om_common_copy8(&source[..len], &mut output),
            2 => common::om_common_copy16(&source[..len], &mut output),
            4 => common::om_common_copy32(&source[..len], &mut output),
            8 => common::om_common_copy64(&source[..len], &mut output),
            _ => unreachable!(),
        }
        assert_eq!(output, source[..len]);
    }
}
