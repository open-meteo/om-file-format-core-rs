//! Public conversion, arithmetic and compatibility helpers.
use om_file_format_core::*;

#[test]
fn checked_enum_conversions_reject_invalid_discriminants() {
    for raw in 0..=22 {
        assert_eq!(OmDataType_t::try_from(raw).unwrap() as u8, raw);
    }
    for raw in 23..=u8::MAX {
        assert!(
            OmDataType_t::try_from(raw).is_err(),
            "accepted data type {raw}"
        );
    }
    for raw in 0..=4 {
        assert_eq!(OmCompression_t::try_from(raw).unwrap() as u8, raw);
    }
    for raw in 5..=u8::MAX {
        assert!(
            OmCompression_t::try_from(raw).is_err(),
            "accepted compression {raw}"
        );
    }
}

#[test]
fn integer_helpers() {
    for (n, expected) in [(0, 0), (1, 1), (4, 1), (5, 2)] {
        assert_eq!(divide_round_up(n, 4), expected);
    }
    assert_eq!(divide_round_up(128, 32), 4);
    assert_eq!(divide_round_up(129, 32), 5);
    for (a, b) in [(3, 7), (7, 3), (5, 5)] {
        assert_eq!((om_min(a, b), om_max(a, b)), (a.min(b), a.max(b)));
    }
}

#[test]
fn identity_conversion_preserves_zero_and_missing_bits() {
    let input: Vec<_> = (i16::MIN..=i16::MAX).collect();
    for offset in [0.0, -0.0] {
        let mut out = vec![42.; input.len() + 1];
        om_common_copy_int16_to_float(&input, &mut out[1..], 1., offset);
        assert_eq!(out[0], 42.);
        for (&v, &actual) in input.iter().zip(&out[1..]) {
            let expected = if v == i16::MAX { f32::NAN } else { v as f32 };
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn quantized_roundtrips() {
    let mut short = [0; 5];
    let mut values = [0.; 5];
    om_common_copy_float_to_int16(&[0., 1., -1., 100.5, -100.5], &mut short, 1., 0.);
    om_common_copy_int16_to_float(&short, &mut values, 1., 0.);
    assert_eq!(values, [0., 1., -1., 101., -101.]);

    let input = [0., 500., -500., 12345.];
    let mut ints = [0; 4];
    let mut values = [0.; 4];
    om_common_copy_float_to_int32(&input, &mut ints, 10., 0.);
    om_common_copy_int32_to_float(&ints, &mut values, 10., 0.);
    assert_eq!(values, input);

    let input = [0., 1000., -1000., 99999.9];
    let mut longs = [0; 4];
    let mut doubles = [0.; 4];
    om_common_copy_double_to_int64(&input, &mut longs, 100., 0.);
    om_common_copy_int64_to_double(&longs, &mut doubles, 100., 0.);
    for (actual, expected) in doubles.into_iter().zip(input) {
        assert!((actual - expected).abs() < 0.01);
    }
}

#[test]
fn test_float_to_int_conversions_preserve_defined_edges() {
    let src = [
        f32::NAN,
        f32::NEG_INFINITY,
        -2.5,
        -0.5,
        0.5,
        2.5,
        f32::INFINITY,
    ];

    let mut clamped = [0; 2];
    om_common_copy_float_to_int16(&[1e9, -1e9], &mut clamped, 1., 0.);
    assert_eq!(clamped, [i16::MAX, i16::MIN]);

    let mut dst16 = [0; 7];
    om_common_copy_float_to_int16(&src, &mut dst16, 1.0, 0.0);
    assert_eq!(dst16, [i16::MAX, i16::MIN, -3, -1, 1, 3, i16::MAX]);

    let mut dst32 = [0; 7];
    om_common_copy_float_to_int32(&src, &mut dst32, 1.0, 0.0);
    assert_eq!(dst32, [i32::MAX, i32::MIN, -3, -1, 1, 3, i32::MAX]);

    let bounds = [i32::MIN as f32, 2_147_483_520.0, 2_147_483_648.0];
    let mut converted = [0; 3];
    om_common_copy_float_to_int32(&bounds, &mut converted, 1.0, 0.0);
    assert_eq!(converted, [i32::MIN, 2_147_483_520, i32::MAX]);

    let mut invalid_scale = [1; 1];
    om_common_copy_float_to_int32(&[1.0], &mut invalid_scale, f32::NAN, 0.0);
    assert_eq!(invalid_scale, [0]);
}

#[test]
fn test_copy_primitives() {
    let src = std::array::from_fn::<_, 64, _>(|i| i as u8);
    let copies = [
        om_common_copy8,
        om_common_copy16,
        om_common_copy32,
        om_common_copy64,
    ];
    for (copy, n) in copies.into_iter().zip([8, 16, 32, 64]) {
        let mut dst = [0xa5; 66];
        copy(&src[..n], &mut dst[1..=n]);
        assert_eq!(&dst[1..=n], &src[..n]);
        assert_eq!([dst[0], dst[n + 1]], [0xa5; 2]);
    }
}

#[test]
fn swift_logarithmic_helpers_initialize_raw_outputs() {
    let input = [100i16, 200, 300, 400, 500, i16::MAX];
    let mut storage = std::mem::MaybeUninit::<[f32; 7]>::uninit();
    let floats = storage.as_mut_ptr().cast::<u8>().wrapping_add(1);
    let mut roundtrip = std::mem::MaybeUninit::<[i16; 6]>::uninit();
    // SAFETY: the unaligned span has room for six floats. The first call initializes every
    // float before the second reads it, then every roundtrip element is set.
    unsafe {
        common::ffi::om_common_copy_int16_to_float_log10(
            6,
            1000.0,
            input.as_ptr().cast(),
            floats.cast(),
        );
        common::ffi::om_common_copy_float_to_int16_log10(
            6,
            1000.0,
            floats.cast(),
            roundtrip.as_mut_ptr().cast(),
        );
        assert_eq!(roundtrip.assume_init(), input);
        common::ffi::om_common_copy_int16_to_float_log10(
            0,
            1000.0,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        common::ffi::om_common_copy_float_to_int16_log10(
            0,
            1000.0,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
    }
}
