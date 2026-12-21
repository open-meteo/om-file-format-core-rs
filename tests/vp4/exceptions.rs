use om_file_format_core::codec::{integer, packing, vp4, Error, Layout};

fn check_block_prefixes(wire: &[u8], expected: &[u32]) {
    let len = expected.len();
    for end in 0..=wire.len() {
        let mut output = vec![0xcafe_beefu32; len + 2];
        let result = vp4::decode_block(&wire[..end], Layout::Vertical128, &mut output[1..=len]);
        if end == wire.len() {
            assert_eq!(result, Ok(end));
            assert_eq!(&output[1..=len], expected);
        } else {
            assert_eq!(result, Err(Error::Truncated));
            assert!(output.iter().all(|&v| v == 0xcafe_beef));
        }
        assert_eq!([output[0], output[len + 1]], [0xcafe_beef; 2]);
    }
}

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
            check_block_prefixes(&wire, &expected);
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

fn check_bitmap(len: usize, positions: &[usize], bad_positions: &[usize]) {
    for width in 1..=8usize {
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
                wire[upper_start + wire_bit / 8] |= (((upper >> bit) & 1) as u8) << (wire_bit % 8);
            }
        }
        check_block_prefixes(&wire, &expected);
        for (ordinal, &position) in positions.iter().enumerate() {
            if !bad_positions.contains(&position) {
                continue;
            }
            let mut invalid = wire.clone();
            for bit in ordinal * width..(ordinal + 1) * width {
                invalid[upper_start + bit / 8] &= !(1 << (bit % 8));
            }
            let mut output = vec![0xcafe_beefu32; len + 2];
            assert_eq!(
                vp4::decode_block(&invalid, Layout::Vertical128, &mut output[1..=len]),
                Err(Error::InvalidEncoding)
            );
            let values = &output[1..=len];
            assert_eq!(values[..position], expected[..position]);
            assert!(values[position..].iter().all(|&v| v == 0));
            assert_eq!([output[0], output[len + 1]], [0xcafe_beef; 2]);
        }
    }
}

#[test]
fn invalid_bitmap_delta_preserves_partial_output() {
    // Initial zero, 63 marked deltas with eight zero low bits each.
    for width in 1..=4 {
        let mut wire = vec![0, 0x88, width];
        wire.extend([0xff; 7]);
        wire.push(0x7f);
        let start = wire.len();
        wire.resize(start + (63 * usize::from(width)).div_ceil(8) + 63, 0);
        for bad in 0..63 {
            let mut upper = [1u64; 63];
            upper[bad] = 0;
            packing::pack(&upper, width, Layout::Horizontal, &mut wire[start..]).unwrap();
            let mut out = [u64::MAX; 64];
            assert_eq!(
                vp4::decode(&wire, Layout::Horizontal, vp4::Transform::Delta, &mut out),
                Err(Error::InvalidEncoding)
            );
            // Patching stops at the zero upper, before prefix accumulation.
            assert_eq!(out[0], 0);
            assert!(out[1..=bad].iter().all(|&x| x == 256));
            assert!(out[bad + 1..].iter().all(|&x| x == 0));
        }
    }
}

#[test]
fn bitmap_word_boundaries_and_partial_maps_preserve_error_mutation_order() {
    for len in 1..=128 {
        let boundaries = [0, 63, 64, 65, len - 1];
        let positions: Vec<_> = (0..len)
            .filter(|i| i % 13 == 0 || boundaries.contains(i))
            .collect();
        check_bitmap(len, &positions, &boundaries);
    }
}

#[test]
fn dense_bitmap_threshold_preserves_zero_error_order_and_exact_spans() {
    for count in [31, 32, 33, 63, 64, 65, 127, 128] {
        let positions: Vec<_> = (0..count).map(|i| i * 128 / count).collect();
        let boundaries = [0, positions[count / 2], positions[count - 1]];
        check_bitmap(128, &positions, &boundaries);
    }
}

#[test]
fn zero_base_u16_zigzag_ends_at_each_upper_bit_offset() {
    for count in 1..=128usize {
        // Initial zero, then one marked residual per value. All three-bit
        // fields are seven (-4), including those split across two bytes.
        let mut wire = vec![0, 0x80, 3];
        wire.resize(3 + count.div_ceil(8), 0xff);
        *wire.last_mut().unwrap() >>= count.next_multiple_of(8) - count;
        wire.resize(wire.len() + (3 * count).div_ceil(8), 0xff);
        let mut out = vec![0xabcdu16; count + 3];
        let decode = |input: &[u8], dest: &mut [u16]| {
            vp4::decode(input, Layout::Vertical128, vp4::Transform::Zigzag, dest)
        };
        assert_eq!(
            decode(&wire[..wire.len() - 1], &mut out[1..=count + 1]),
            Err(Error::Truncated)
        );
        assert_eq!(out[1], 0);
        assert!(out[2..].iter().all(|&v| v == 0xabcd));
        assert_eq!(decode(&wire, &mut out[1..=count + 1]), Ok(wire.len()));
        for (i, &v) in out[1..=count + 1].iter().enumerate() {
            assert_eq!(v, 0u16.wrapping_sub(4 * i as u16));
        }
        assert_eq!([out[0], out[count + 2]], [0xabcd; 2]);
    }
}

#[test]
fn sparse_encoder_preserves_position_order_and_raw_escape_threshold() {
    for count in [127, 128] {
        let mut input = vec![0u16; count];
        input[0] = 16561;
        input[64] = 177;
        input[count - 1] = 16560;
        for escape in [false, true] {
            // Four scalar lengths total eight bytes (a tie) or nine.
            // Only the latter may switch to the raw little-endian payload.
            input[63] = if escape { 177 } else { 176 };
            let mut expected = if escape {
                vec![0x40, 4, 0xff, 0xb1, 0x40, 177, 0, 177, 0, 0xb0, 0x40]
            } else {
                vec![0x40, 4, 241, 0, 0, 176, 177, 0, 240, 255]
            };
            expected.extend([0, 63, 64, (count - 1) as u8]);
            for capacity in 0..=expected.len() {
                let mut out = [0xa5; 17];
                let result =
                    vp4::encode_block(&input, Layout::Vertical128, &mut out[1..1 + capacity]);
                if capacity == expected.len() {
                    assert_eq!(result, Ok(capacity));
                    assert_eq!(&out[1..1 + capacity], expected);
                } else {
                    assert_eq!(result, Err(Error::InsufficientOutput));
                    assert_eq!(out, [0xa5; 17]);
                }
                assert_eq!([out[0], out[capacity + 1]], [0xa5; 2]);
            }
        }
    }
}

#[test]
fn bitmap_predictors_validate_before_writing_output() {
    use om_file_format_core::codec::fpx;
    for count in [1, 16, 32, 33, 63, 127, 128] {
        for width in 1..=32 {
            let mut wire = vec![0u8; 19];
            wire[1] = 0x80;
            wire[2] = width;
            let mut residuals = [0u32; 128];
            let mut highs = Vec::new();
            for i in 0..count {
                let pos = if count == 1 {
                    127
                } else {
                    127 * i / (count - 1)
                };
                wire[3 + pos / 8] |= 1 << (pos % 8);
                let value = (i as u32 * 18 + 1).rotate_right(1) & (u32::MAX >> (32 - width)) | 1;
                residuals[pos] = value;
                highs.push(value);
            }
            wire.resize(19 + (count * width as usize).div_ceil(8), 0);
            packing::pack(&highs, width, Layout::Horizontal, &mut wire[19..]).unwrap();
            if width == 32 {
                // Initial zero, one full block, then a zero-width tail.
                wire.push(0);
                let mut out = [0u32; 130];
                assert_eq!(
                    vp4::decode(&wire, Layout::Vertical128, vp4::Transform::Delta, &mut out),
                    Ok(wire.len())
                );
                let mut value = 0u32;
                for (i, &word) in residuals.iter().enumerate() {
                    value = value.wrapping_add(word);
                    assert_eq!(out[1 + i], value);
                }
                assert_eq!(out[129], value);
                wire.pop();
            }
            for shift in [0u8, 13, 32] {
                wire[0] = shift;
                wire.extend([0, 0]);
                let mut value = 0xdead_beefu32;
                let mut out = [0u32; 131];
                assert_eq!(
                    fpx::decode32(&wire, value, &mut out[1..130]),
                    Ok(wire.len())
                );
                for (i, &word) in residuals.iter().enumerate() {
                    value ^= word.reverse_bits().checked_shr(shift.into()).unwrap_or(0);
                    assert_eq!(out[i + 1], value);
                }
                assert_eq!([out[0], out[129], out[130]], [0, value, 0]);
                wire.truncate(wire.len() - 2);
            }
            let mut out = [42u32; 128];
            assert_eq!(
                fpx::decode32(&wire[..wire.len() - 1], 0, &mut out),
                Err(Error::Truncated)
            );
            highs[count - 1] = 0;
            packing::pack(&highs, width, Layout::Horizontal, &mut wire[19..]).unwrap();
            assert_eq!(
                fpx::decode32(&wire, 0, &mut out),
                Err(Error::InvalidEncoding)
            );
            assert_eq!(out, [42; 128]);
            if width == 32 {
                wire[0] = 0;
                let mut out = [42u32; 129];
                assert_eq!(
                    vp4::decode(&wire, Layout::Vertical128, vp4::Transform::Delta, &mut out),
                    Err(Error::InvalidEncoding)
                );
                assert_eq!(out[0], 0);
                assert_eq!(out[1..], [42; 128]);
            }
        }
    }
}

#[test]
fn u32_bitmap_all_lane_masks_and_error_order() {
    for width in 1..=32u8 {
        for mask in 0..=255u8 {
            // The last row starts at word 120 even for an empty mask.
            // With a full mask the final field ends exactly at word 128.
            let mut last = [0xff; 16];
            last[15] = mask;
            check_u32_bitmap(last, 15, width, 0);

            // Keep the block dense and vary how many exceptions precede
            // the chosen byte, including all starting bit alignments.
            for prefix in 0..8 {
                let mut bitmap = [0x55; 16];
                bitmap[0] = ((1u16 << prefix) - 1) as u8;
                bitmap[1] = mask;
                bitmap[15] |= 0x80;
                check_u32_bitmap(bitmap, 1, width, 0);
                // Also cover nonzero lows at every alignment for the dense
                // 2- and 3-bit mergers, and once for each other width.
                if prefix == 0 || matches!(width, 2 | 3) {
                    for base in [1, 16, 32 - width] {
                        if base != 0 && base + width <= 32 {
                            check_u32_bitmap(bitmap, 1, width, base);
                        }
                    }
                }
            }
        }
    }
}

fn check_u32_bitmap(bitmap: [u8; 16], row: usize, width: u8, base: u8) {
    let positions: Vec<_> = (0..128)
        .filter(|i| bitmap[i / 8] & (1 << (i % 8)) != 0)
        .collect();
    let lows: [u32; 128] =
        std::array::from_fn(|i| (i as u32).wrapping_mul(0x9e37_79b9) & ((1u32 << base) - 1));
    let bits = usize::from(width);
    let end = 19 + (positions.len() * bits).div_ceil(8);
    // Offset both spans by one and leave no input padding.
    let mut wire = vec![0xa5, 0x80 | base, width];
    wire.extend(bitmap);
    wire.resize(end + 16 * usize::from(base), 0);
    packing::pack(&lows, base, Layout::Vertical128, &mut wire[end..]).unwrap();

    let mut expected = lows;
    for (ordinal, &pos) in positions.iter().enumerate() {
        let high = if width <= 8 {
            1 + ordinal as u32 % ((1 << width) - 1)
        } else {
            // Distinct full-width fields reveal incorrect byte or lane order.
            let value = (ordinal as u32).wrapping_mul(0x9e37_79b9);
            (value & (u32::MAX >> (32 - width))) | (1 << (width - 1))
        };
        expected[pos] |= high << base;
        for bit in 0..bits {
            let index = ordinal * bits + bit;
            wire[19 + index / 8] |= (((high >> bit) & 1) as u8) << (index % 8);
        }
    }

    const GUARD: u32 = 0xcafe_beef;
    let check = |input: &[u8], result, values: &[u32; 128]| {
        let mut out = [GUARD; 130];
        let actual = vp4::decode_block(input, Layout::Vertical128, &mut out[1..129]);
        assert_eq!(
            actual, result,
            "base={base} width={width} bitmap={bitmap:x?}"
        );
        assert_eq!(
            &out[1..129],
            values,
            "base={base} width={width} bitmap={bitmap:x?}"
        );
        assert_eq!([out[0], out[129]], [GUARD; 2]);
    };
    check(&wire[1..], Ok(wire.len() - 1), &expected);
    check(
        &wire[1..wire.len() - 1],
        Err(Error::Truncated),
        &[GUARD; 128],
    );

    // Corrupt each marked lane of the chosen byte and the final exception.
    // Short fields patch in order. Wide fields validate before any store.
    for (ordinal, &pos) in positions.iter().enumerate() {
        if pos / 8 != row && ordinal + 1 != positions.len() {
            continue;
        }
        let mut invalid = wire.clone();
        for bit in ordinal * bits..(ordinal + 1) * bits {
            invalid[19 + bit / 8] &= !(1 << (bit % 8));
        }
        let mut partial = [GUARD; 128];
        if width <= 8 {
            partial = lows;
            partial[..pos].copy_from_slice(&expected[..pos]);
        }
        check(&invalid[1..], Err(Error::InvalidEncoding), &partial);
    }
}

#[test]
fn u16_bitmap_all_lane_masks_and_zero_upper_replay() {
    for (base, width) in [
        (0, 2u8),
        (0, 3),
        (0, 4),
        (1, 2),
        (1, 3),
        (2, 2),
        (2, 3),
        (3, 4),
        (0, 5),
        (4, 5),
        (0, 6),
        (5, 6),
        (0, 7),
        (6, 7),
        (0, 8),
        (6, 8),
        (14, 2),
        (13, 3),
        (12, 4),
    ] {
        for mask in 0..=255u8 {
            let mut wire = vec![0, 0x80 | base, width];
            // Vary density across the short-window thresholds. Empty
            // trailing groups can start exactly at the end of the input.
            wire.extend([
                255,
                255,
                mask,
                mask.rotate_left(1),
                mask,
                0,
                mask,
                mask,
                0,
                mask,
            ]);
            wire.resize(19, 0);
            let positions: Vec<_> = (0..128)
                .filter(|i| wire[3 + i / 8] & (1 << (i % 8)) != 0)
                .collect();
            let highs: Vec<u16> = (0..positions.len())
                .map(|i| 1 + (i as u16 * 43 + u16::from(mask)) % ((1 << width) - 1))
                .collect();
            let end = 19 + (positions.len() * width as usize).div_ceil(8);
            wire.resize(end + 16 * base as usize, 0);
            let lows: [u16; 128] =
                std::array::from_fn(|i| ((i + i / 8) as u16) & ((1 << base) - 1));
            packing::pack(&lows, base, Layout::Vertical128, &mut wire[end..]).unwrap();
            for bad in [
                None,
                Some(mask as usize % positions.len()),
                Some(positions.len() - 1),
            ] {
                let mut expected = lows;
                for (&pos, &value) in positions
                    .iter()
                    .zip(&highs)
                    .take(bad.unwrap_or(highs.len()))
                {
                    expected[pos] |= value << base;
                }
                let mut fields = highs.clone();
                if let Some(i) = bad {
                    fields[i] = 0;
                }
                packing::pack(&fields, width, Layout::Horizontal, &mut wire[19..end]).unwrap();
                let mut raw = [0xabcdu16; 128];
                let result = vp4::decode_block(&wire[1..], Layout::Vertical128, &mut raw);
                assert_eq!(
                    result,
                    if bad.is_some() {
                        Err(Error::InvalidEncoding)
                    } else {
                        Ok(wire.len() - 1)
                    }
                );
                assert_eq!(raw, expected);
                let mut out = [0xabcdu16; 131];
                let result = vp4::decode(
                    &wire,
                    Layout::Vertical128,
                    vp4::Transform::Zigzag,
                    &mut out[1..130],
                );
                if bad.is_some() {
                    assert_eq!(result, Err(Error::InvalidEncoding));
                } else {
                    assert_eq!(result, Ok(wire.len()));
                    let mut carry = 0u16;
                    for x in &mut expected {
                        carry = carry.wrapping_add((*x >> 1) ^ 0u16.wrapping_sub(*x & 1));
                        *x = carry;
                    }
                }
                assert_eq!(out[2..130], expected);
                assert_eq!([out[0], out[1], out[130]], [0xabcd, 0, 0xabcd]);
            }
        }
    }
}

#[test]
fn u16_bitmap_wide_upper_windows_at_exact_end() {
    for width in 5..=8u8 {
        for count in 1..=16usize {
            // Exercise both sides of the eight-byte window threshold,
            // including trailing empty groups after a full final byte.
            let mut wire = vec![1, 0x80, width];
            wire.extend_from_slice(&((1u128 << count) - 1).to_le_bytes());
            let high = (1u16 << width) - 1;
            wire.resize(19 + (count * usize::from(width)).div_ceil(8), 0);
            packing::pack(
                &[high; 16][..count],
                width,
                Layout::Horizontal,
                &mut wire[19..],
            )
            .unwrap();
            let mut out = [0u16; 129];
            let decode = |input: &[u8], out: &mut [u16]| {
                vp4::decode(input, Layout::Vertical128, vp4::Transform::Zigzag, out)
            };
            assert_eq!(
                decode(&wire[..wire.len() - 1], &mut out),
                Err(Error::Truncated)
            );
            assert_eq!(decode(&wire, &mut out), Ok(wire.len()));
            for (i, &value) in out.iter().enumerate() {
                let delta = (i.min(count) as u16) << (width - 1);
                assert_eq!(value, 1u16.wrapping_sub(delta));
            }
        }
    }
}

#[test]
fn sparse_u16_exact_literals_payloads_and_order() {
    for k in 7..=17 {
        for wide in 0..=k {
            for value in [176u16, 177, 432, 16_560, 16_561, 65_535] {
                let mut wire = vec![0x40, k as u8];
                let mut expected = [0u16; 127];
                for i in 0..k {
                    let word = if i == wide { value } else { 1 + i as u16 };
                    expected[i * 7] = word;
                    let mut buf = [0; 9];
                    let n = integer::encode_vbyte(word, &mut buf).unwrap();
                    wire.extend_from_slice(&buf[..n]);
                }
                let offset = wire.len();
                wire.extend((0..k).map(|i| (i * 7) as u8));
                let mut out = [0xcafe; 127];
                for end in 0..wire.len() {
                    assert_eq!(
                        vp4::decode_block(&wire[..end], Layout::Vertical128, &mut out),
                        Err(Error::Truncated)
                    );
                    assert_eq!(out, [0xcafe; 127]);
                }
                let n = wire.len();
                for i in 0..k {
                    let mut invalid = wire.clone();
                    invalid[offset + i] = if i == 0 { 127 } else { wire[offset + i - 1] };
                    assert_eq!(
                        vp4::decode_block(&invalid, Layout::Vertical128, &mut out),
                        Err(Error::InvalidEncoding)
                    );
                    assert_eq!(out, [0xcafe; 127]);
                    if i != wide {
                        let j = 2 + i + if i > wide { offset - 2 - k } else { 0 };
                        invalid.clone_from(&wire);
                        invalid[j] = 0;
                        assert_eq!(
                            vp4::decode_block(&invalid, Layout::Vertical128, &mut out),
                            Err(Error::InvalidEncoding)
                        );
                        assert_eq!(out, [0xcafe; 127]);
                    }
                }
                assert_eq!(
                    vp4::decode_block(&wire, Layout::Vertical128, &mut out),
                    Ok(n)
                );
                assert_eq!(out, expected);
                wire.extend_from_slice(&[255; 16]);
                assert_eq!(
                    vp4::decode_block(&wire, Layout::Vertical128, &mut out),
                    Ok(n)
                );
                assert_eq!(out, expected);
            }
        }
    }
}
