use super::*;

#[test]
fn float_to_int32_arbitrary_bits_scaling_and_backend_boundaries() {
    type Convert = fn(&[f32], &mut [i32], f32, f32);
    let mut values = vec![
        0.0,
        -0.0,
        0.5,
        -0.5,
        f32::MIN,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for center in [0.5f32, 8_388_608.0, 2_147_483_648.0] {
        for bits in center.to_bits() - 2..=center.to_bits() + 2 {
            values.push(f32::from_bits(bits));
            values.push(-f32::from_bits(bits));
        }
    }
    let mut seed = 42u32;
    while values.len() < 513 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        values.push(f32::from_bits(seed));
    }
    for count in [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 513] {
        let source = &values[..count];
        for scale in [0.0, 0.001, -2.0, f32::MAX, f32::INFINITY, f32::NAN] {
            for offset in [0.0, 1.5, f32::MIN, f32::NAN] {
                // f64 represents each scaled f32 exactly; round and saturate
                // through a wider integer to avoid mirroring the SIMD clamp.
                let expected: Vec<i32> = source
                    .iter()
                    .map(|&value| {
                        if value.is_nan() {
                            return i32::MAX;
                        }
                        let scaled = (value + offset) * scale;
                        let wide = (f64::from(scaled).round()) as i64;
                        wide.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
                    })
                    .collect();
                let mut actual = vec![0x12345678; count + 2];
                let mut check = |convert: Convert| {
                    actual.fill(0x12345678);
                    convert(source, &mut actual[1..count + 1], scale, offset);
                    assert_eq!(&actual[1..count + 1], expected);
                    assert_eq!(actual[0], 0x12345678);
                    assert_eq!(actual[count + 1], 0x12345678);
                };
                check(copy_float_to_int32_impl);
                check(om_common_copy_float_to_int32);
                #[cfg(target_arch = "x86_64")]
                if crate::codec::backend::Avx2::detect().is_some() {
                    // SAFETY: feature detected and both spans are exact.
                    check(|s, d, scale, offset| unsafe {
                        conversion_x86::avx2::om_common_copy_float_to_int32(s, d, scale, offset)
                    });
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::*;

    macro_rules! compare_backends {
        ($name:ident, $algorithm:ident, $src:ty, $dst:ty) => {
            #[test]
            fn $name() {
                let values = [
                    0.0,
                    -0.0,
                    0.5,
                    -0.5,
                    3.5,
                    -3.5,
                    32767.0,
                    -32768.0,
                    2147483648.0,
                    -2147483648.0,
                    f64::NAN,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    <$src>::MIN as f64,
                    <$src>::MAX as f64,
                ];
                for length in 0..=65 {
                    let input: Vec<$src> = (0..length)
                        .map(|i| values[i % values.len()] as $src)
                        .collect();
                    for (scale, offset) in [
                        (1.0, 0.0),
                        (-2.0, 1.5),
                        (0.0, 0.0),
                        (f32::NAN, 1.0),
                        (f32::INFINITY, -1.0),
                    ] {
                        let mut expected = vec![0 as $dst; length];
                        $algorithm(&input, &mut expected, scale, offset);
                        let mut actual = vec![0 as $dst; length];
                        let check = |actual: &[$dst]| {
                            for (&a, &b) in actual.iter().zip(&expected) {
                                assert!(
                                    a.to_ne_bytes() == b.to_ne_bytes()
                                        || ((a as f64).is_nan() && (b as f64).is_nan()),
                                    "{} len={length}: {a:?} != {b:?}",
                                    stringify!($name)
                                );
                            }
                        };
                        if crate::codec::backend::Avx2::detect().is_some() {
                            // SAFETY: feature detected; both buffers have length elements.
                            unsafe {
                                conversion_x86::avx2::$name(&input, &mut actual, scale, offset);
                            }
                            check(&actual);
                        }
                        if crate::codec::backend::Avx512Conversions::detect().is_some() {
                            // SAFETY: all kernel features detected, with exact buffers.
                            unsafe {
                                conversion_x86::avx512::$name(&input, &mut actual, scale, offset);
                            }
                            check(&actual);
                        }
                    }
                }
            }
        };
    }
    conversions!(compare_backends);
}
