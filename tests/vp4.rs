use om_file_format_core::codec::{
    vp4::{self, Transform},
    Error, Layout, Word,
};

#[test]
fn hand_computed_representations() {
    let cases: &[(&[u8], &[u16])] = &[
        (&[0], &[0, 0, 0]),
        (&[2, 0x39], &[1, 2, 3]),
        (&[0xc2, 3], &[3, 3, 3]),
        (&[0x81, 3, 0x0a, 0x19, 0x0d], &[1, 2, 1, 7]),
        (&[0x41, 2, 0x0d, 1, 3, 1, 3], &[1, 2, 1, 7]),
        (
            &[0x40, 2, 0xff, 0x20, 0x4e, 0x30, 0x75, 0, 1],
            &[20000, 30000],
        ),
    ];
    for &(wire, expected) in cases {
        let mut output = vec![0; expected.len()];
        assert_eq!(
            vp4::decode_block(wire, Layout::Horizontal, &mut output),
            Ok(wire.len())
        );
        assert_eq!(output, expected);
        for prefix in 0..wire.len() {
            assert!(vp4::decode_block(&wire[..prefix], Layout::Horizontal, &mut output).is_err());
        }
    }
    for &(expected_wire, input) in &cases[..3] {
        let mut out = [0xa5; 100];
        let n = vp4::encode_block(input, Layout::Horizontal, &mut out).unwrap();
        assert_eq!(&out[..n], expected_wire);
        assert!(out[n..].iter().all(|&v| v == 0xa5));
    }
}

fn check<T: Word + core::fmt::Debug>(layout: Layout) {
    for count in [0, 1, 2, 33, 127, 128, 129, 130, 255, 256, 257, 385] {
        for transform in [
            Transform::Plain,
            Transform::Delta,
            Transform::Delta1,
            Transform::Zigzag,
        ] {
            for pattern in 0..5 {
                let mut state = 0x419d_673a_0027_a6d9u64;
                let input: Vec<T> = (0..count)
                    .map(|i| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        T::from_u64(match pattern {
                            0 => 0,
                            1 => u64::MAX,
                            2 => i as u64,
                            3 => {
                                if i % 17 == 0 {
                                    state
                                } else {
                                    2
                                }
                            }
                            _ => state,
                        })
                    })
                    .collect();
                let mut storage = vec![0xa5; vp4::max_encoded_len::<T>(count).unwrap() + 2];
                let bound_end = storage.len() - 1;
                let written =
                    vp4::encode(&input, layout, transform, &mut storage[1..bound_end]).unwrap();
                assert_eq!(storage[0], 0xa5);
                assert!(storage[1 + written..].iter().all(|&b| b == 0xa5));
                let wire = &storage[1..1 + written];
                let sentinel = T::from_u64(0x5a);
                let mut output = vec![sentinel; count + 2];
                assert_eq!(
                    vp4::decode(wire, layout, transform, &mut output[1..1 + count]),
                    Ok(written)
                );
                assert_eq!(&output[1..1 + count], input);
                assert_eq!(output[0], sentinel);
                assert_eq!(output[count + 1], sentinel);
                for prefix in 0..written {
                    assert!(
                        vp4::decode(
                            &wire[..prefix],
                            layout,
                            transform,
                            &mut output[1..1 + count]
                        )
                        .is_err(),
                        "accepted {prefix}/{written}"
                    );
                }
                let mut too_short = vec![0xa5; written];
                if written != 0 {
                    assert_eq!(
                        vp4::encode(&input, layout, transform, &mut too_short[..written - 1]),
                        Err(Error::InsufficientOutput)
                    );
                    assert_eq!(too_short[written - 1], 0xa5);
                }
            }
        }
    }
}

#[test]
fn stream_roundtrips_exact_lengths_truncation_and_canaries() {
    check::<u8>(Layout::Horizontal);
    for layout in [Layout::Horizontal, Layout::Vertical128] {
        check::<u16>(layout);
        check::<u32>(layout);
        check::<u64>(layout);
    }
}

#[test]
fn malformed_exceptions_are_rejected() {
    let malformed: &[&[u8]] = &[
        &[0x91, 1, 1, 1, 0, 0, 0], // Base width exceeds u16.
        &[0x80, 0, 1],             // Zero exception width.
        &[0x8f, 2, 1, 1],          // Combined width exceeds u16.
        &[0x80, 1, 0],             // Empty bitmap exception set.
        &[0x80, 1, 4, 1],          // Bitmap position beyond output.
        &[0x80, 1, 1, 0],          // Zero upper part.
        &[0x40, 0],                // Empty vbyte exception set.
        &[0x40, 3],                // Count beyond output length.
        &[0x40, 2, 1, 1, 0, 0],    // Duplicate positions.
        &[0x40, 2, 1, 1, 1, 0],    // Reversed positions.
        &[0x40, 1, 1, 2],          // Position beyond output.
        &[0x40, 1, 0, 0],          // Zero upper part.
        &[0xc1, 2],                // Equal value exceeds stated width.
    ];
    for &wire in malformed {
        assert!(
            vp4::decode_block(wire, Layout::Horizontal, &mut [0u16; 2]).is_err(),
            "{wire:?}"
        );
    }
    assert_eq!(
        vp4::decode_block(&[0x40, 1, 1, 0], Layout::Horizontal, &mut [0u8; 2]),
        Err(Error::InvalidEncoding)
    );
    assert_eq!(
        vp4::max_encoded_len::<u64>(usize::MAX),
        Err(Error::Overflow)
    );
    assert_eq!(
        vp4::encode_block(&[0u16; 129], Layout::Horizontal, &mut []),
        Err(Error::InvalidParameter)
    );
    assert_eq!(
        vp4::decode_block(&[], Layout::Horizontal, &mut [0u16; 129]),
        Err(Error::InvalidParameter)
    );
}

#[test]
fn full_width_alias_and_transform_wrap() {
    for value in [1u64 << 62, 1u64 << 63, u64::MAX] {
        let mut wire = [0; 9];
        assert_eq!(
            vp4::encode_block(&[value; 2], Layout::Horizontal, &mut wire),
            Ok(9)
        );
        assert_eq!(wire[0], 0xff);
        let mut output = [0; 2];
        assert_eq!(
            vp4::decode_block(&wire, Layout::Horizontal, &mut output),
            Ok(9)
        );
        assert_eq!(output, [value; 2]);
    }
    for transform in [Transform::Delta, Transform::Delta1, Transform::Zigzag] {
        let input = [255u8, 0, 255, 1, 128, 127];
        let mut wire = [0; 100];
        let n = vp4::encode(&input, Layout::Horizontal, transform, &mut wire).unwrap();
        let mut output = [0; 6];
        assert_eq!(
            vp4::decode(&wire[..n], Layout::Horizontal, transform, &mut output),
            Ok(n)
        );
        assert_eq!(input, output);
    }
}

#[test]
fn bitmap_merge_covers_every_byte_and_partial_output_boundary() {
    for count in 1..=8 {
        for bitmap in 1u8..=255 {
            let k = bitmap.count_ones();
            let upper = ((1u16 << k) - 1) as u8;
            let wire = [0x80, 1, bitmap, upper];
            let mut output = [0xabcd; 10];
            let result = vp4::decode_block(&wire, Layout::Horizontal, &mut output[1..count + 1]);
            assert_eq!(output[0], 0xabcd);
            assert_eq!(output[count + 1], 0xabcd);
            if count < 8 && bitmap >> count != 0 {
                assert_eq!(result, Err(Error::InvalidEncoding));
            } else {
                assert_eq!(result, Ok(4));
                for i in 0..count {
                    assert_eq!(output[i + 1], u16::from((bitmap >> i) & 1));
                }
                for end in 0..wire.len() {
                    assert!(vp4::decode_block(
                        &wire[..end],
                        Layout::Horizontal,
                        &mut output[1..count + 1]
                    )
                    .is_err());
                }
            }
        }
    }
}

#[test]
fn fused_width2_stream_checks_all_prefixes_and_carries_across_tail() {
    let input: Vec<u16> = (0..300).map(|i| (65530u32 + i / 2) as u16).collect();
    let mut wire = vec![0; vp4::max_encoded_len::<u16>(input.len()).unwrap()];
    let len = vp4::encode(&input, Layout::Vertical128, Transform::Zigzag, &mut wire).unwrap();
    wire.truncate(len);
    for end in 0..=len {
        let mut output = vec![0xabcd; input.len() + 2];
        let result = vp4::decode(
            &wire[..end],
            Layout::Vertical128,
            Transform::Zigzag,
            &mut output[1..input.len() + 1],
        );
        assert_eq!(output[0], 0xabcd);
        assert_eq!(output[input.len() + 1], 0xabcd);
        if end == len {
            assert_eq!(result, Ok(len));
            assert_eq!(output[1..input.len() + 1], input);
        } else {
            assert!(result.is_err());
        }
    }
}

#[test]
fn zero_residual_blocks_preserve_all_transforms_and_wrapping() {
    fn check<T: om_file_format_core::codec::Word + std::fmt::Debug>() {
        for transform in [
            Transform::Plain,
            Transform::Delta,
            Transform::Delta1,
            Transform::Zigzag,
        ] {
            for layout in [Layout::Horizontal, Layout::Vertical128] {
                if T::BITS == 8 && layout == Layout::Vertical128 {
                    continue;
                }
                let mut previous = T::from_u64(u64::MAX - 3).to_u64();
                let mut values = Vec::new();
                if transform != Transform::Plain {
                    values.push(T::from_u64(previous));
                }
                for i in 0..299 {
                    let residual = if (128..256).contains(&i) { 2u64 } else { 0 };
                    let difference = match transform {
                        Transform::Plain => 0,
                        Transform::Delta => residual,
                        Transform::Delta1 => residual + 1,
                        Transform::Zigzag => residual / 2,
                    };
                    let value = if transform == Transform::Plain {
                        residual
                    } else {
                        previous.wrapping_add(difference)
                    };
                    previous = T::from_u64(value).to_u64();
                    values.push(T::from_u64(value));
                }
                let mut wire = vec![0; vp4::max_encoded_len::<T>(values.len()).unwrap()];
                let len = vp4::encode(&values, layout, transform, &mut wire).unwrap();
                wire.truncate(len);
                let guard = T::from_u64(0xab);
                for end in 0..=len {
                    let mut output = vec![guard; values.len() + 2];
                    let result = vp4::decode(
                        &wire[..end],
                        layout,
                        transform,
                        &mut output[1..values.len() + 1],
                    );
                    assert_eq!(output[0], guard);
                    assert_eq!(output[values.len() + 1], guard);
                    if end == len {
                        assert_eq!(result, Ok(len));
                        assert_eq!(output[1..values.len() + 1], values);
                    } else {
                        assert!(result.is_err());
                    }
                }
            }
        }
    }
    check::<u8>();
    check::<u16>();
    check::<u32>();
    check::<u64>();
}

#[test]
fn u64_bitmap_three_bit_highs_check_every_length_and_truncated_prefix() {
    for count in 1..=128usize {
        for b in [0u8, 10, 61] {
            let mut wire = vec![0x80 | b, 3];
            wire.resize(2 + count.div_ceil(8), 0xff);
            if count % 8 != 0 {
                *wire.last_mut().unwrap() = (1 << (count % 8)) - 1;
            }
            let upper_start = wire.len();
            wire.resize(upper_start + (count * 3).div_ceil(8), 0);
            for i in 0..count {
                let high = 1 + i % 7;
                for bit in 0..3 {
                    let position = i * 3 + bit;
                    wire[upper_start + position / 8] |=
                        (((high >> bit) & 1) as u8) << (position % 8);
                }
            }
            let low: Vec<u64> = (0..count)
                .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) & ((1u64 << b) - 1))
                .collect();
            let low_start = wire.len();
            wire.resize(low_start + (count * usize::from(b)).div_ceil(8), 0);
            om_file_format_core::codec::packing::pack(
                &low,
                b,
                Layout::Horizontal,
                &mut wire[low_start..],
            )
            .unwrap();
            let expected: Vec<u64> = low
                .iter()
                .enumerate()
                .map(|(i, &low)| low | (((1 + i % 7) as u64) << b))
                .collect();
            for end in 0..=wire.len() {
                let mut output = vec![0xcafe_beef_dead_beefu64; count + 2];
                let result =
                    vp4::decode_block(&wire[..end], Layout::Horizontal, &mut output[1..count + 1]);
                if end == wire.len() {
                    assert_eq!(result, Ok(end));
                    assert_eq!(&output[1..count + 1], &expected);
                } else {
                    assert_eq!(result, Err(Error::Truncated));
                    assert!(output[1..count + 1]
                        .iter()
                        .all(|&x| x == 0xcafe_beef_dead_beef));
                }
                assert_eq!(output[0], 0xcafe_beef_dead_beef);
                assert_eq!(output[count + 1], 0xcafe_beef_dead_beef);
            }
        }
    }
}

#[test]
fn small_bitmap_uppers_match_bit_equations_and_reject_zero() {
    fn append(wire: &mut Vec<u8>, values: &[u16], width: usize) {
        let start = wire.len();
        wire.resize(start + (values.len() * width).div_ceil(8), 0);
        for (i, value) in values.iter().enumerate() {
            for bit in 0..width {
                if value & (1 << bit) != 0 {
                    let position = i * width + bit;
                    wire[start + position / 8] |= 1 << (position % 8);
                }
            }
        }
    }
    for e in 1..=8usize {
        for count in 1..=128usize {
            for step in [1, 3, 9] {
                let mut wire = vec![0x82, e as u8];
                wire.resize(2 + count.div_ceil(8), 0);
                let upper_start = wire.len();
                let mut upper = Vec::new();
                let mut low = Vec::new();
                let mut expected = Vec::new();
                for i in 0..count {
                    let value = (i & 3) as u16;
                    low.push(value);
                    if i % step == 0 || i == count - 1 {
                        wire[2 + i / 8] |= 1 << (i % 8);
                        let high = ((i * 17 + 3) % ((1 << e) - 1) + 1) as u16;
                        upper.push(high);
                        expected.push(value | high << 2);
                    } else {
                        expected.push(value);
                    }
                }
                append(&mut wire, &upper, e);
                append(&mut wire, &low, 2);
                let mut output = vec![0xabcd; count + 2];
                assert_eq!(
                    vp4::decode_block(&wire, Layout::Horizontal, &mut output[1..count + 1]),
                    Ok(wire.len())
                );
                assert_eq!(output[1..count + 1], expected);
                assert_eq!(output[0], 0xabcd);
                assert_eq!(output[count + 1], 0xabcd);
                assert!(vp4::decode_block(
                    &wire[..wire.len() - 1],
                    Layout::Horizontal,
                    &mut output[1..count + 1]
                )
                .is_err());
                wire[upper_start] &= !((1u16 << e) - 1) as u8;
                assert_eq!(
                    vp4::decode_block(&wire, Layout::Horizontal, &mut output[1..count + 1]),
                    Err(Error::InvalidEncoding)
                );
                assert_eq!(output[0], 0xabcd);
                assert_eq!(output[count + 1], 0xabcd);
            }
        }
    }
}

#[test]
fn advertised_capacity_accounts_for_vbyte_score_underestimation() {
    // Bit-length 15 upper values may need three TurboVByte bytes although q=2.
    // For u16 the array escape has the same three bytes; it does not grow S.
    let mut values16: Vec<u16> = (0..128).map(|i| i & 1).collect();
    values16[17] = 40001;
    let mut wire = vec![0; vp4::max_encoded_len::<u16>(values16.len()).unwrap()];
    let written = vp4::encode_block(&values16, Layout::Vertical128, &mut wire).unwrap();
    assert_eq!(wire[0], 0x41);
    assert_eq!(wire[18], 0xff);
    assert_eq!(written, 22); // The selector's score is 21.

    let mut values32: Vec<u32> = (0..128).map(|i| i & 7).collect();
    values32[17] = 160001;
    let mut wire = vec![0; vp4::max_encoded_len::<u32>(values32.len()).unwrap()];
    let written = vp4::encode_block(&values32, Layout::Vertical128, &mut wire).unwrap();
    assert_eq!(wire[0], 0x43);
    assert_eq!(written, 54); // The selector's score is 53.
}

#[test]
fn capacity_arithmetic_is_checked_at_its_actual_limits() {
    fn check<T: Word>() {
        let last = if T::BITS == 8 {
            (usize::MAX / 129) * 128 + (usize::MAX % 129).saturating_sub(1)
        } else {
            usize::MAX / (usize::from(T::BITS / 8) + 1)
        };
        assert_eq!(vp4::max_encoded_len::<T>(0), Ok(0));
        assert!(vp4::max_encoded_len::<T>(last).is_ok());
        assert_eq!(vp4::max_encoded_len::<T>(last + 1), Err(Error::Overflow));
    }
    check::<u8>();
    check::<u16>();
    check::<u32>();
    check::<u64>();
}

#[test]
fn u32_sparse_width2_fusion_covers_positions_highs_and_all_prefixes() {
    let patterns = [
        vec![0],
        vec![127],
        vec![0, 1, 2, 3],
        vec![3, 4],
        vec![0, 63, 64, 127],
        (0..128).collect(),
    ];
    for positions in patterns {
        let upper: Vec<u32> = positions
            .iter()
            .enumerate()
            .map(|(i, _)| [1, 176, 177, 16_560, 16_561, 540_848, 540_849, (1 << 30) - 1][i % 8])
            .collect();
        let mut residuals: Vec<u32> = (0..128).map(|i| i % 4).collect();
        for (&position, &high) in positions.iter().zip(&upper) {
            residuals[usize::from(position)] |= high << 2;
        }
        for escape in [false, true] {
            let block = sparse_width2_wire(&positions, &upper, escape);
            for initial in [u32::MAX - 3, 1 << 31] {
                let mut wire = vec![0; 9];
                let len = om_file_format_core::codec::integer::encode_initial(initial, &mut wire)
                    .unwrap();
                wire.truncate(len);
                wire.extend_from_slice(&block);
                wire.extend_from_slice(&block);
                // A short plain horizontal tail checks the final fused carry.
                wire.extend_from_slice(&[2, 0b11_01_00]);
                let mut expected = vec![initial];
                for residual in residuals.iter().chain(&residuals).copied().chain([0, 1, 3]) {
                    let difference = i64::from(residual >> 1) ^ -i64::from(residual & 1);
                    let next = (i64::from(*expected.last().unwrap()) + difference) as u32;
                    expected.push(next);
                }
                for end in 0..=wire.len() {
                    let mut output = vec![0xcafe_beef; expected.len() + 2];
                    let result = vp4::decode(
                        &wire[..end],
                        Layout::Vertical128,
                        Transform::Zigzag,
                        &mut output[1..expected.len() + 1],
                    );
                    assert_eq!(output[0], 0xcafe_beef);
                    assert_eq!(output[expected.len() + 1], 0xcafe_beef);
                    if end == wire.len() {
                        assert_eq!(result, Ok(end));
                        assert_eq!(&output[1..expected.len() + 1], &expected);
                    } else {
                        assert_eq!(result, Err(Error::Truncated));
                    }
                }
            }
        }
    }
}

fn sparse_width2_wire(positions: &[u8], upper: &[u32], escape: bool) -> Vec<u8> {
    assert_eq!(positions.len(), upper.len());
    let low: Vec<u32> = (0..128).map(|i| i % 4).collect();
    let mut block = vec![0; 34];
    block[0] = 0x42;
    block[1] = positions.len() as u8;
    om_file_format_core::codec::packing::pack(&low, 2, Layout::Vertical128, &mut block[2..])
        .unwrap();
    if escape {
        block.push(0xff);
        for high in upper {
            block.extend_from_slice(&high.to_le_bytes());
        }
    } else {
        for &high in upper {
            let mut encoded = [0; 9];
            let len =
                om_file_format_core::codec::integer::encode_vbyte(high, &mut encoded).unwrap();
            block.extend_from_slice(&encoded[..len]);
        }
    }
    block.extend_from_slice(positions);
    block
}

#[test]
fn u32_sparse_width2_scratch_reuse_tracks_changing_exception_prefixes() {
    let mut wire = vec![0];
    let mut expected = vec![0u32];
    let cases = [
        ((0..128).collect::<Vec<u8>>(), vec![17u32; 128], true),
        (vec![127], vec![1], false),
        (vec![0, 3, 64], vec![16561, 2, (1 << 30) - 1], true),
        (vec![1, 2, 126, 127], vec![3, 177, 1, 4], false),
    ];
    for (positions, high, escape) in cases {
        wire.extend_from_slice(&sparse_width2_wire(&positions, &high, escape));
        let mut residuals: Vec<u32> = (0..128).map(|i| i % 4).collect();
        for (&position, &upper) in positions.iter().zip(&high) {
            residuals[usize::from(position)] |= upper << 2;
        }
        for residual in residuals {
            let difference = i64::from(residual >> 1) ^ -i64::from(residual & 1);
            expected.push((i64::from(*expected.last().unwrap()) + difference) as u32);
        }
    }
    wire.extend_from_slice(&[2, 0b11_01_00]);
    for difference in [0i64, -1, -2] {
        expected.push((i64::from(*expected.last().unwrap()) + difference) as u32);
    }
    let mut output = vec![0xcafe_beef; expected.len() + 2];
    assert_eq!(
        vp4::decode(
            &wire,
            Layout::Vertical128,
            Transform::Zigzag,
            &mut output[1..expected.len() + 1],
        ),
        Ok(wire.len())
    );
    assert_eq!(&output[1..expected.len() + 1], &expected);
    assert_eq!(output[0], 0xcafe_beef);
    assert_eq!(output[expected.len() + 1], 0xcafe_beef);
}

#[test]
fn u32_sparse_width2_rejects_invalid_metadata_before_output_mutation() {
    let mut invalid = vec![vec![0x42, 0], vec![0x42, 129]];
    for escape in [false, true] {
        invalid.extend([
            sparse_width2_wire(&[0], &[0], escape),
            sparse_width2_wire(&[0], &[1 << 30], escape),
            sparse_width2_wire(&[3, 3], &[1, 2], escape),
            sparse_width2_wire(&[4, 3], &[1, 2], escape),
            sparse_width2_wire(&[128], &[1], escape),
        ]);
    }
    for block in invalid {
        let mut raw = [0xcafe_beefu32; 128];
        assert_eq!(
            vp4::decode_block(&block, Layout::Vertical128, &mut raw),
            Err(Error::InvalidEncoding)
        );
        assert_eq!(raw, [0xcafe_beef; 128]);
        let mut wire = vec![0]; // Initial value zero.
        wire.extend_from_slice(&block);
        let mut output = [0xcafe_beefu32; 131];
        assert_eq!(
            vp4::decode(
                &wire,
                Layout::Vertical128,
                Transform::Zigzag,
                &mut output[1..130],
            ),
            Err(Error::InvalidEncoding)
        );
        assert_eq!(output[1], 0);
        assert_eq!(output[0], 0xcafe_beef);
        assert_eq!(output[2..], [0xcafe_beef; 129]);
    }
}

#[test]
fn u64_plain_delta_narrow_widths_cover_exact_tails_and_truncation() {
    for width in [9u8, 10] {
        let mask = (1u64 << width) - 1;
        for count in (0..=130).chain([255, 256, 257]) {
            let initial = u64::MAX - 1000;
            let residuals: Vec<u64> = (0..count)
                .map(|i| match i % 4 {
                    0 => 0,
                    1 => mask,
                    2 => 1,
                    _ => (i as u64 * 137) & mask,
                })
                .collect();
            let mut expected = vec![initial];
            for &residual in &residuals {
                expected.push(expected.last().unwrap().wrapping_add(residual));
            }
            let mut wire = vec![0; 9];
            let initial_len =
                om_file_format_core::codec::integer::encode_initial(initial, &mut wire).unwrap();
            wire.truncate(initial_len);
            for chunk in residuals.chunks(128) {
                wire.push(width);
                let offset = wire.len();
                wire.resize(offset + (chunk.len() * usize::from(width)).div_ceil(8), 0);
                om_file_format_core::codec::packing::pack(
                    chunk,
                    width,
                    Layout::Horizontal,
                    &mut wire[offset..],
                )
                .unwrap();
            }
            for end in 0..=wire.len() {
                let mut output = vec![0xcafe_beef; expected.len() + 2];
                let result = vp4::decode(
                    &wire[..end],
                    Layout::Horizontal,
                    Transform::Delta,
                    &mut output[1..expected.len() + 1],
                );
                assert_eq!(output[0], 0xcafe_beef);
                assert_eq!(output[expected.len() + 1], 0xcafe_beef);
                if end == wire.len() {
                    assert_eq!(result, Ok(end));
                    assert_eq!(&output[1..expected.len() + 1], &expected);
                } else {
                    assert_eq!(result, Err(Error::Truncated));
                }
            }
        }
    }
}

#[test]
fn u64_delta_wraps_across_tails_and_blocks() {
    for count in [1, 2, 4, 5, 6, 7, 8, 9, 63, 64, 65, 128, 129, 130, 257] {
        for bitmap in [false, true] {
            let mut values = vec![u64::MAX - 1000];
            for index in 1..count {
                let delta = if bitmap && index % 6 == 0 {
                    2048
                } else {
                    301 + index as u64 % 17
                };
                values.push(values[index - 1].wrapping_add(delta));
            }
            let mut wire = vec![0; vp4::max_encoded_len::<u64>(count).unwrap()];
            let written =
                vp4::encode(&values, Layout::Horizontal, Transform::Delta, &mut wire).unwrap();
            wire.truncate(written);
            let mut output = vec![0xfeed; count + 2];
            assert_eq!(
                vp4::decode(
                    &wire,
                    Layout::Horizontal,
                    Transform::Delta,
                    &mut output[1..count + 1],
                ),
                Ok(written)
            );
            assert_eq!(&output[1..count + 1], &values);
            assert_eq!(output[0], 0xfeed);
            assert_eq!(output[count + 1], 0xfeed);
        }
    }
}

#[test]
fn million_full_width_words_include_every_128_value_header() {
    fn check<T: Word + std::fmt::Debug>() {
        let count = 1_048_576;
        let high = 1u64 << (T::BITS - 1);
        let values: Vec<T> = (0..count)
            .map(|i| T::from_u64(high | (i & 1) as u64))
            .collect();
        let bound = vp4::max_encoded_len::<T>(count).unwrap();
        let mut storage = vec![0xa5; bound + 2];
        let written = vp4::encode(
            &values,
            Layout::Vertical128,
            Transform::Plain,
            &mut storage[1..bound + 1],
        )
        .unwrap();
        assert_eq!(
            written,
            count * usize::from(T::BITS / 8) + count.div_ceil(128)
        );
        assert!(written > count * usize::from(T::BITS / 8) + count.div_ceil(256));
        assert_eq!(storage[0], 0xa5);
        assert!(storage[written + 1..].iter().all(|&byte| byte == 0xa5));
        let mut output = vec![T::default(); count];
        assert_eq!(
            vp4::decode(
                &storage[1..written + 1],
                Layout::Vertical128,
                Transform::Plain,
                &mut output
            ),
            Ok(written)
        );
        assert_eq!(output, values);
    }
    check::<u32>();
    check::<u64>();
}
