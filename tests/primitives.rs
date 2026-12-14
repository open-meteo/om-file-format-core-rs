use om_file_format_core::codec::{integer::*, packing::*, Error, Word};

fn packing_cases<T: Word>() {
    for width in 0..=T::BITS {
        for layout in [Layout::Horizontal, Layout::Vertical128] {
            if layout == Layout::Vertical128 && T::BITS == 8 {
                continue;
            }
            let counts: &[usize] = if layout == Layout::Horizontal {
                &[
                    0, 1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31, 32, 33, 127, 128, 129,
                ]
            } else {
                &[128]
            };
            for &count in counts {
                let mask = u64::MAX >> (64 - width).min(63);
                let input: Vec<T> = (0..count)
                    .map(|i| {
                        let x = (i as u64)
                            .wrapping_mul(0x9e3779b97f4a7c15)
                            .rotate_left(i as u32);
                        T::from_u64(if width == 0 { 0 } else { x & mask })
                    })
                    .collect();
                let len = packed_len::<T>(count, width, layout).unwrap();
                let mut bytes = vec![0xa5; len + 2];
                assert_eq!(pack(&input, width, layout, &mut bytes[1..len + 1]), Ok(len));
                assert_eq!(bytes[0], 0xa5);
                assert_eq!(bytes[len + 1], 0xa5);
                // Independent direct bit-position definition from the specification.
                let mut expected = vec![0; len];
                for (i, value) in input.iter().enumerate() {
                    for k in 0..usize::from(width) {
                        let bit = if layout == Layout::Horizontal || (T::BITS == 64 && width > 32) {
                            i * usize::from(width) + k
                        } else {
                            let s = if T::BITS == 16 { 16 } else { 32 };
                            let lanes = 128 / s;
                            let lane = i % lanes;
                            let t = (i / lanes) * usize::from(width) + k;
                            (t / s) * 128 + lane * s + t % s
                        };
                        expected[bit / 8] |= (((value.to_u64() >> k) & 1) as u8) << (bit % 8);
                    }
                }
                assert_eq!(&bytes[1..len + 1], expected);
                let mut decoded = vec![T::default(); count];
                assert_eq!(
                    unpack(&bytes[1..len + 1], width, layout, &mut decoded),
                    Ok(len)
                );
                assert!(input == decoded);
                for end in 0..len {
                    assert_eq!(
                        unpack(&expected[..end], width, layout, &mut decoded),
                        Err(Error::Truncated)
                    );
                }
            }
        }
    }
}

#[test]
fn packing_matches_bit_definition_and_bounded_reads() {
    packing_cases::<u8>();
    packing_cases::<u16>();
    packing_cases::<u32>();
    packing_cases::<u64>();
}

fn integer_case<T: Word>(value: T) {
    for initial in [false, true] {
        let mut bytes = [0xa5; 11];
        let len = if initial {
            encode_initial(value, &mut bytes[1..10])
        } else {
            encode_vbyte(value, &mut bytes[1..10])
        }
        .unwrap();
        assert_eq!(bytes[0], 0xa5);
        assert_eq!(bytes[len + 1], 0xa5);
        let decoded = if initial {
            decode_initial::<T>(&bytes[1..len + 1])
        } else {
            decode_vbyte::<T>(&bytes[1..len + 1])
        }
        .unwrap();
        assert_eq!(decoded.0.to_u64(), value.to_u64());
        assert_eq!(decoded.1, len);
        for end in 0..len {
            let result = if initial {
                decode_initial::<T>(&bytes[1..end + 1])
            } else {
                decode_vbyte::<T>(&bytes[1..end + 1])
            };
            assert!(matches!(result, Err(Error::Truncated)));
            let result = if initial {
                encode_initial(value, &mut bytes[..end])
            } else {
                encode_vbyte(value, &mut bytes[..end])
            };
            assert_eq!(result, Err(Error::InsufficientOutput));
        }
    }
}

#[test]
fn integer_boundaries_and_all_u16_values() {
    for value in 0..=u16::MAX {
        integer_case(value);
        if value <= u8::MAX as u16 {
            integer_case(value as u8);
        }
    }
    for bit in 1..64 {
        for value in [(1u64 << bit) - 1, 1u64 << bit, (1u64 << bit) + 1] {
            integer_case(value);
            if value <= u32::MAX as u64 {
                integer_case(value as u32);
            }
        }
    }
    for value in [16560u64, 16561, 540848, 540849, u64::MAX] {
        integer_case(value);
    }
}

#[test]
fn known_wire_values_and_errors() {
    let mut bytes = [0; 9];
    assert_eq!(pack(&[1u8, 2, 3], 2, Layout::Horizontal, &mut bytes), Ok(1));
    assert_eq!(bytes[0], 0x39);
    assert_eq!(encode_initial(0x123456u32, &mut bytes), Ok(3));
    assert_eq!(&bytes[..3], &[0xd2, 0x56, 0x34]);
    assert_eq!(encode_vbyte(16561u32, &mut bytes), Ok(3));
    assert_eq!(&bytes[..3], &[241, 0, 0]);
    assert_eq!(decode_vbyte::<u32>(&[255]), Err(Error::InvalidEncoding));
    assert_eq!(
        decode_initial::<u16>(&[0xc1, 0, 0]),
        Err(Error::InvalidEncoding)
    );
    assert_eq!(
        decode_vbyte::<u16>(&[249, 0, 0, 1]),
        Err(Error::InvalidEncoding)
    );
    assert_eq!(
        packed_len::<u8>(128, 1, Layout::Vertical128),
        Err(Error::InvalidParameter)
    );
    assert_eq!(
        packed_len::<u64>(usize::MAX, 64, Layout::Horizontal),
        Err(Error::Overflow)
    );
    assert_eq!(
        pack(&[1u16], 0, Layout::Horizontal, &mut []),
        Err(Error::InvalidParameter)
    );
}

#[test]
fn vertical_value_fit_validation_keeps_high_bits() {
    for width in [1, 2, 4, 8, 16, 32] {
        let mut input = [0u64; 128];
        let mut output = [0u8; 512];
        for index in [0, 1, 63, 126, 127] {
            input[index] = 1u64 << width;
            assert_eq!(
                pack(&input, width, Layout::Vertical128, &mut output),
                Err(Error::InvalidParameter)
            );
            input[index] = 0;
        }
    }
}

#[test]
fn u16_vbyte_all_prefixes_preserve_general_math_and_truncation() {
    for prefix in 0..=255u8 {
        for payload in [0u64, 1, 176, 255, 256, 48974, 48975, 65535, 65536, u64::MAX] {
            let mut wire = [0u8; 9];
            wire[0] = prefix;
            wire[1..].copy_from_slice(&payload.to_le_bytes());
            for len in 0..=wire.len() {
                // u64 accepts the same wire syntax; u16 additionally requires
                // the mathematical decoded value to fit its word width.
                let expected = decode_vbyte::<u64>(&wire[..len]).and_then(|(value, consumed)| {
                    u16::try_from(value)
                        .map(|value| (value, consumed))
                        .map_err(|_| Error::InvalidEncoding)
                });
                assert_eq!(
                    decode_vbyte::<u16>(&wire[..len]),
                    expected,
                    "prefix={prefix} payload={payload} len={len}"
                );
            }
        }
    }
}

fn basis_bits<T: Word>() {
    for layout in [Layout::Horizontal, Layout::Vertical128] {
        if T::BITS == 8 && layout == Layout::Vertical128 {
            continue;
        }
        for width in 1..=T::BITS {
            let count = 128;
            let len = packed_len::<T>(count, width, layout).unwrap();
            let mut input = vec![T::default(); count];
            let mut decoded = vec![T::default(); count];
            let mut wire = vec![0xa5; len + 2];
            for lane_index in 0..count {
                for value_bit in 0..usize::from(width) {
                    input[lane_index] = T::from_u64(1u64 << value_bit);
                    assert_eq!(pack(&input, width, layout, &mut wire[1..len + 1]), Ok(len));
                    // Direct wire-coordinate definition, not a second packer.
                    let position = if layout == Layout::Horizontal || (T::BITS == 64 && width > 32)
                    {
                        lane_index * usize::from(width) + value_bit
                    } else {
                        let word_bits = if T::BITS == 16 { 16 } else { 32 };
                        let lanes = 128 / word_bits;
                        let lane = lane_index % lanes;
                        let serial = (lane_index / lanes) * usize::from(width) + value_bit;
                        (serial / word_bits) * 128 + lane * word_bits + serial % word_bits
                    };
                    for (byte_index, &byte) in wire[1..len + 1].iter().enumerate() {
                        assert_eq!(
                            byte,
                            if byte_index == position / 8 {
                                1 << (position % 8)
                            } else {
                                0
                            }
                        );
                    }
                    assert_eq!((wire[0], wire[len + 1]), (0xa5, 0xa5));
                    assert_eq!(
                        unpack(&wire[1..len + 1], width, layout, &mut decoded),
                        Ok(len)
                    );
                    assert!(decoded == input);
                    input[lane_index] = T::default();
                }
            }
        }
    }
}

#[test]
fn every_value_bit_at_every_full_block_lane_matches_wire_coordinates() {
    basis_bits::<u8>();
    basis_bits::<u16>();
    basis_bits::<u32>();
    basis_bits::<u64>();
}

#[test]
fn vertical_zero_width_checks_every_lane_without_writing() {
    fn check<T: Word>() {
        let mut values = [T::default(); 128];
        let mut out = [0xa5];
        assert_eq!(pack(&values, 0, Layout::Vertical128, &mut out), Ok(0));
        for index in 0..128 {
            values[index] = T::from_u64(1 << (T::BITS - 1));
            assert_eq!(
                pack(&values, 0, Layout::Vertical128, &mut out),
                Err(Error::InvalidParameter)
            );
            values[index] = T::default();
        }
        assert_eq!(out, [0xa5]);
    }
    check::<u16>();
    check::<u32>();
    check::<u64>();
}
