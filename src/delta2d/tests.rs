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
                    decode_rows(&mut guarded[1..len + 1], width, <$ty>::wrapping_add);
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
    for width in [17, 32, 128, 512] {
        let input: Vec<i16> = (0..3 * width)
            .map(|i| (i as i16).wrapping_mul(977))
            .collect();
        let mut expected = input.clone();
        encode_rows(&mut expected, width, i16::wrapping_sub);
        if is_x86_feature_detected!("avx2") {
            let mut data = input.clone();
            unsafe {
                rows_avx2::<_, false>(&mut data, width, i16::wrapping_sub);
                assert_eq!(data, expected);
                rows_avx2::<_, true>(&mut data, width, i16::wrapping_add);
            }
            assert_eq!(data, input);
        }
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            let mut data = input.clone();
            unsafe {
                rows_avx512::<_, false>(&mut data, width, i16::wrapping_sub);
                assert_eq!(data, expected);
                rows_avx512::<_, true>(&mut data, width, i16::wrapping_add);
            }
            assert_eq!(data, input);
        }
    }
}
