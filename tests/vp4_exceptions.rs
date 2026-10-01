use om_file_format_core::codec::{integer, vp4, Error, Layout};

#[test]
fn vbyte_scratch_boundary_preserves_exact_input_and_pre_mutation_validation() {
    for count in [1usize, 4, 5, 128] {
        for escape in [false, true] {
            let mut wire = vec![0x42, count as u8];
            wire.resize(34, 0); // 128 width-2 vertical low parts, all zero.
            if escape {
                wire.push(0xff);
            }
            let mut expected = [0u32; 128];
            for i in 0..count {
                let upper = [1u32, 177, 16561, (1 << 30) - 1][i % 4];
                expected[i * 128 / count] = upper << 2;
                if escape {
                    wire.extend_from_slice(&upper.to_le_bytes());
                } else {
                    let mut encoded = [0u8; 9];
                    let len = integer::encode_vbyte(upper, &mut encoded).unwrap();
                    wire.extend_from_slice(&encoded[..len]);
                }
            }
            for i in 0..count {
                wire.push((i * 128 / count) as u8);
            }
            for end in 0..=wire.len() {
                let mut output = [0xcafe_beefu32; 130];
                let result =
                    vp4::decode_block(&wire[..end], Layout::Vertical128, &mut output[1..129]);
                if end == wire.len() {
                    assert_eq!(result, Ok(end));
                    assert_eq!(output[1..129], expected);
                } else {
                    assert_eq!(result, Err(Error::Truncated));
                    assert_eq!(output, [0xcafe_beef; 130]);
                }
                assert_eq!([output[0], output[129]], [0xcafe_beef; 2]);
            }
            // Invalid exception words or positions are detected before low parts
            // overwrite any caller output, on both scratch-buffer branches.
            for bad_position in [128u8, 255] {
                let last = wire.len() - 1;
                let original = wire[last];
                wire[last] = bad_position;
                let mut output = [0xcafe_beefu32; 128];
                assert_eq!(
                    vp4::decode_block(&wire, Layout::Vertical128, &mut output),
                    Err(Error::InvalidEncoding)
                );
                assert_eq!(output, [0xcafe_beef; 128]);
                wire[last] = original;
            }
        }
    }
}

#[test]
fn bitmap_word_boundaries_and_partial_maps_preserve_error_mutation_order() {
    for len in 1..=128usize {
        for width in 1..=8usize {
            let positions: Vec<usize> = (0..len)
                .filter(|&i| i % 13 == 0 || [63, 64, 65, len - 1].contains(&i))
                .collect();
            let bitmap_len = len.div_ceil(8);
            let upper_start = 2 + bitmap_len;
            let upper_len = (positions.len() * width).div_ceil(8);
            let mut wire = vec![0u8; upper_start + upper_len + len.div_ceil(8)];
            wire[0] = 0x81; // width-1 zero low parts with bitmap exceptions.
            wire[1] = width as u8;
            let mut expected = vec![0u32; len];
            for (ordinal, &position) in positions.iter().enumerate() {
                wire[2 + position / 8] |= 1 << (position % 8);
                let upper = 1 + ordinal % ((1 << width) - 1);
                expected[position] = (upper as u32) << 1;
                for bit in 0..width {
                    let wire_bit = ordinal * width + bit;
                    wire[upper_start + wire_bit / 8] |=
                        (((upper >> bit) & 1) as u8) << (wire_bit % 8);
                }
            }
            let mut output = vec![0xcafe_beefu32; len + 2];
            assert_eq!(
                vp4::decode_block(&wire, Layout::Vertical128, &mut output[1..len + 1]),
                Ok(wire.len())
            );
            assert_eq!(output[1..len + 1], expected);
            assert_eq!([output[0], output[len + 1]], [0xcafe_beef; 2]);
            for (bad_ordinal, &bad_position) in positions.iter().enumerate() {
                if ![0, 63, 64, 65, len - 1].contains(&bad_position) {
                    continue;
                }
                let mut invalid = wire.clone();
                for bit in 0..width {
                    let wire_bit = bad_ordinal * width + bit;
                    invalid[upper_start + wire_bit / 8] &= !(1 << (wire_bit % 8));
                }
                output.fill(0xcafe_beef);
                assert_eq!(
                    vp4::decode_block(&invalid, Layout::Vertical128, &mut output[1..len + 1]),
                    Err(Error::InvalidEncoding)
                );
                for i in 0..len {
                    assert_eq!(
                        output[i + 1],
                        if i < bad_position { expected[i] } else { 0 }
                    );
                }
                assert_eq!([output[0], output[len + 1]], [0xcafe_beef; 2]);
            }
        }
    }
}

#[test]
fn dense_bitmap_threshold_preserves_zero_error_order_and_exact_spans() {
    for count in [31usize, 32, 33, 63, 64, 65, 127, 128] {
        for width in 1..=8usize {
            let upper_len = (count * width).div_ceil(8);
            let mut wire = vec![0u8; 18 + upper_len + 16];
            wire[0] = 0x81;
            wire[1] = width as u8;
            let mut expected = [0u32; 128];
            for ordinal in 0..count {
                let position = ordinal * 128 / count;
                wire[2 + position / 8] |= 1 << (position % 8);
                let upper = 1 + ordinal % ((1 << width) - 1);
                expected[position] = (upper as u32) << 1;
                for bit in 0..width {
                    let wire_bit = ordinal * width + bit;
                    wire[18 + wire_bit / 8] |= (((upper >> bit) & 1) as u8) << (wire_bit % 8);
                }
            }
            for end in 0..=wire.len() {
                let mut output = [0xcafe_beefu32; 130];
                let result =
                    vp4::decode_block(&wire[..end], Layout::Vertical128, &mut output[1..129]);
                if end == wire.len() {
                    assert_eq!(result, Ok(end));
                    assert_eq!(output[1..129], expected);
                } else {
                    assert_eq!(result, Err(Error::Truncated));
                    assert_eq!(output, [0xcafe_beef; 130]);
                }
                assert_eq!([output[0], output[129]], [0xcafe_beef; 2]);
            }
            for bad_ordinal in [0, count / 2, count - 1] {
                let mut invalid = wire.clone();
                for bit in 0..width {
                    let wire_bit = bad_ordinal * width + bit;
                    invalid[18 + wire_bit / 8] &= !(1 << (wire_bit % 8));
                }
                let mut output = [0xcafe_beefu32; 130];
                assert_eq!(
                    vp4::decode_block(&invalid, Layout::Vertical128, &mut output[1..129]),
                    Err(Error::InvalidEncoding)
                );
                let bad_position = bad_ordinal * 128 / count;
                for i in 0..128 {
                    assert_eq!(
                        output[i + 1],
                        if i < bad_position { expected[i] } else { 0 }
                    );
                }
                assert_eq!([output[0], output[129]], [0xcafe_beef; 2]);
            }
        }
    }
}
