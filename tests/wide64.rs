use om_file_format_core::codec::{packing, Error, Layout};

#[test]
fn wide_group_windows_preserve_boundary_bits_on_unaligned_input() {
    for width in 33..64 {
        for count in [8, 9, 15, 16, 17, 128] {
            let mask = u64::MAX >> (64 - width);
            let values: Vec<u64> = (0..count)
                .map(|i| match i % 4 {
                    0 => mask,
                    1 => 1,
                    2 => 1 << (width - 1),
                    _ => 0,
                })
                .collect();
            let length = packing::packed_len::<u64>(count, width, Layout::Horizontal).unwrap();
            for offset in 0..8 {
                let mut input = vec![0xa5; offset + length];
                // Construct wire bits independently of the packing kernels.
                input[offset..].fill(0);
                for (i, &value) in values.iter().enumerate() {
                    for bit in 0..usize::from(width) {
                        let position = i * usize::from(width) + bit;
                        input[offset + position / 8] |=
                            (((value >> bit) & 1) as u8) << (position % 8);
                    }
                }
                let mut output = vec![0xdeadbeef; count + 2];
                assert_eq!(
                    packing::unpack(
                        &input[offset..],
                        width,
                        Layout::Horizontal,
                        &mut output[1..count + 1],
                    ),
                    Ok(length)
                );
                assert_eq!(&output[1..count + 1], values);
                assert_eq!(output[0], 0xdeadbeef);
                assert_eq!(output[count + 1], 0xdeadbeef);
            }
        }
    }
}

#[test]
fn wide_exact_spans_match_bit_definition() {
    for width in 33..=64 {
        for count in (0..=17).chain([31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257]) {
            let values: Vec<u64> = (0..count)
                .map(|i| {
                    (i as u64).wrapping_mul(0x9e3779b97f4a7c15).rotate_left(19) >> (64 - width)
                })
                .collect();
            let length = packing::packed_len::<u64>(count, width, Layout::Horizontal).unwrap();
            let mut expected = vec![0u8; length];
            for (i, &value) in values.iter().enumerate() {
                for k in 0..usize::from(width) {
                    expected[(i * usize::from(width) + k) / 8] |=
                        (((value >> k) & 1) as u8) << ((i * usize::from(width) + k) % 8);
                }
            }
            let mut encoded = vec![0xa5; length + 2];
            assert_eq!(
                packing::pack(
                    &values,
                    width,
                    Layout::Horizontal,
                    &mut encoded[1..length + 1]
                ),
                Ok(length)
            );
            assert_eq!(&encoded[1..length + 1], expected);
            assert_eq!(encoded[0], 0xa5);
            assert_eq!(encoded[length + 1], 0xa5);
            let exact = expected.into_boxed_slice();
            let mut output = vec![0xdeadbeef; count + 2];
            assert_eq!(
                packing::unpack(&exact, width, Layout::Horizontal, &mut output[1..count + 1]),
                Ok(length)
            );
            assert_eq!(&output[1..count + 1], values);
            assert_eq!(output[0], 0xdeadbeef);
            assert_eq!(output[count + 1], 0xdeadbeef);
            if length > 0 {
                for truncated in 0..length {
                    assert_eq!(
                        packing::unpack(
                            &exact[..truncated],
                            width,
                            Layout::Horizontal,
                            &mut output[1..count + 1]
                        ),
                        Err(Error::Truncated)
                    );
                }
            }
            if count > 0 && width < 64 {
                let mut invalid = values.clone();
                invalid[count - 1] = 1u64 << width;
                assert_eq!(
                    packing::pack(
                        &invalid,
                        width,
                        Layout::Horizontal,
                        &mut encoded[1..length + 1]
                    ),
                    Err(Error::InvalidParameter)
                );
            }
            if count == 128 {
                assert_eq!(
                    packing::pack(
                        &values,
                        width,
                        Layout::Vertical128,
                        &mut encoded[1..length + 1]
                    ),
                    Ok(length)
                );
                assert_eq!(&encoded[1..length + 1], exact.as_ref());
                packing::unpack(
                    &exact,
                    width,
                    Layout::Vertical128,
                    &mut output[1..count + 1],
                )
                .unwrap();
                assert_eq!(&output[1..count + 1], values);
            }
        }
    }
}
