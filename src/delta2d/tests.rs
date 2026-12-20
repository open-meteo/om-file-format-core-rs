use super::*;

#[test]
fn portable_rows_match_public_filters() {
    macro_rules! check {
        ($ty:ty, $encode:ident) => {
            for rows in [2, 3, 7] {
                for width in [1, 2, 3, 7, 15, 16, 31, 32, 63, 64, 127, 128, 129, 511, 512] {
                    let len = rows * width;
                    let input: Vec<$ty> = (0..len)
                        .map(|i| (i as $ty).wrapping_mul(79).wrapping_add(<$ty>::MAX))
                        .collect();
                    let mut expected = input.clone();
                    $encode(rows, width, &mut expected);
                    let mut guarded = vec![<$ty>::MIN; len + 2];
                    guarded[1..len + 1].copy_from_slice(&input);
                    encode_rows(&mut guarded[1..len + 1], width, <$ty>::wrapping_sub);
                    assert_eq!(&guarded[1..len + 1], expected);
                    decode_rows(
                        &mut guarded[1..len + 1],
                        width,
                        0..width,
                        <$ty>::wrapping_add,
                    );
                    assert_eq!(&guarded[1..len + 1], input);
                    assert_eq!(guarded[0], <$ty>::MIN);
                    assert_eq!(guarded[len + 1], <$ty>::MIN);
                }
            }
        };
    }
    check!(i8, delta2d_encode8);
    check!(i16, delta2d_encode16);
    check!(i32, delta2d_encode32);
    check!(i64, delta2d_encode64);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn optional_isa_rows_match_portable() {
    for width in [17, 32, 121, 128, 512] {
        let input: Vec<i16> = (0..35 * width)
            .map(|i| (i as i16).wrapping_mul(977))
            .collect();
        let mut expected = input.clone();
        encode_rows(&mut expected, width, i16::wrapping_sub);
        if let Some(cpu) = crate::codec::backend::Avx2::detect() {
            let mut data = input.clone();
            cpu.delta_rows::<_, false>(&mut data, width, 0..width, i16::wrapping_sub);
            assert_eq!(data, expected);
            cpu.delta_rows::<_, true>(&mut data, width, 0..width, i16::wrapping_add);
            assert_eq!(data, input);
        }
        if let Some(cpu) = crate::codec::backend::Avx512Bw::detect() {
            let mut data = input.clone();
            cpu.delta_rows::<_, false>(&mut data, width, 0..width, i16::wrapping_sub);
            assert_eq!(data, expected);
            cpu.delta_rows::<_, true>(&mut data, width, 0..width, i16::wrapping_add);
            assert_eq!(data, input);
        }
    }
}

#[test]
fn empty_columns_skip_encoding() {
    let mut data = [1i16; 64];
    transform::<_, false>(&mut data, 32, 4..4, i16::wrapping_sub);
    assert_eq!(data, [1; 64]);
}

#[test]
fn selected_columns_match_row_major_across_band_boundaries() {
    fn check<T: Copy + Eq + core::fmt::Debug>(
        value: impl Fn(usize) -> T,
        combine: impl Fn(T, T) -> T + Copy,
    ) {
        for (height, width) in [
            (3, 121),
            (25, 121),
            (25, 128),
            (33, 32),
            (34, 63),
            (67, 65),
            (19, 256),
            (55, 383),
            (66, 512),
            (5, 1024),
        ] {
            let input: Vec<_> = (0..height * width).map(&value).collect();
            let mut reference = input.clone();
            for i in width..reference.len() {
                reference[i] = combine(input[i], reference[i - width]);
            }
            for columns in [
                0..0,
                0..width,
                1..width,
                3..4,
                5..29,
                width / 4..width * 3 / 4,
            ] {
                let mut expected = input.clone();
                for (dst, src) in expected
                    .chunks_exact_mut(width)
                    .zip(reference.chunks_exact(width))
                {
                    dst[columns.clone()].copy_from_slice(&src[columns.clone()]);
                }
                let mut actual = input.clone();
                rows::<_, true>(&mut actual, width, columns.clone(), combine);
                assert_eq!(actual, expected);

                actual.copy_from_slice(&input);
                transform::<_, true>(&mut actual, width, columns.clone(), combine);
                assert_eq!(actual, expected);

                // Runtime dispatch prefers AVX-512BW when both are available.
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if let Some(cpu) = crate::codec::backend::Avx2::detect() {
                    actual.copy_from_slice(&input);
                    cpu.delta_rows::<_, true>(&mut actual, width, columns, combine);
                    assert_eq!(actual, expected);
                }
            }
        }
    }
    let bits = |i: usize| (i as u64).wrapping_mul(0x9e3779b97f4a7c15);
    check(|i| bits(i) as u8, u8::wrapping_add);
    check(|i| bits(i) as u16, u16::wrapping_add);
    check(|i| bits(i) as u32, u32::wrapping_add);
    check(bits, u64::wrapping_add);
    check(|i| bits(i) as u32, |a, b| a ^ b);
    check(bits, |a, b| a ^ b);
}
