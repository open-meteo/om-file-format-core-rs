use super::vbyte::decode_literal_highs;
use super::*;

fn scalar_literals(input: &[u8], mut offset: usize, high: &mut [u16]) -> Result<(usize, bool)> {
    let mut invalid = false;
    for value in high {
        let (decoded, consumed) = integer::decode_vbyte::<u16>(&input[offset..])?;
        *value = decoded;
        invalid |= decoded == 0;
        offset += consumed;
    }
    Ok((offset, invalid))
}

fn compare(input: &[u8], count: usize) {
    for end in 0..=input.len() {
        let mut expected = vec![0xa55a; count];
        let mut actual = expected.clone();
        let reference = scalar_literals(&input[..end], 0, &mut expected);
        assert_eq!(
            decode_literal_highs(&input[..end], 0, &mut actual),
            reference
        );
        assert_eq!(actual, expected);
    }
}

#[test]
fn literal_prefix_exact_unaligned_spans_and_output_canaries() {
    for count in 0..=128 {
        for skew in 0..8 {
            let mut input = vec![0xff; skew];
            input.extend((0..count).map(|index| (index % 176 + 1) as u8));
            let mut output = vec![0xa55au16; count + 2];
            assert_eq!(
                decode_literal_highs(&input[skew..], 0, &mut output[1..count + 1]),
                Ok((count, false))
            );
            assert_eq!(output[0], 0xa55a);
            assert_eq!(output[count + 1], 0xa55a);
            for (actual, expected) in output[1..count + 1].iter().zip(&input[skew..]) {
                assert_eq!(*actual, u16::from(*expected));
            }
        }
    }
}

#[test]
fn literal_prefix_all_byte_values_at_each_window_position() {
    for index in 0..16 {
        for byte in 0..=255u8 {
            let mut input = vec![23u8; 24];
            input[index] = byte;
            compare(&input, 16);
        }
    }
}

#[test]
fn literal_prefix_mixed_encodings_all_counts_and_truncations() {
    let encodings: &[&[u8]] = &[
        &[1],
        &[176],
        &[177, 0],
        &[240, 255],
        &[241, 0, 0],
        &[241, 78, 191],
        &[249, 1, 0, 0],
        &[254, 2, 0, 0, 0, 0, 0, 0, 0],
        &[0],
        &[242, 0, 0],
        &[255],
    ];
    for count in 0..=128 {
        for rotation in 0..encodings.len() {
            let mut input = Vec::new();
            for index in 0..count {
                input.extend_from_slice(encodings[(index + rotation) % encodings.len()]);
            }
            compare(&input, count);
        }
        // Long literal runs exercise both all-zero detection and SIMD
        // widening, plus every exact tail count.
        compare(&vec![176; count], count);
        compare(&vec![0; count], count);
    }
}

#[test]
fn literal_prefix_zero_error_priority_and_no_output_mutation() {
    for count in 1..=128usize {
        let mut input = vec![0x40, count as u8];
        input.resize(2 + count, 1);
        input[2] = 0;
        // Zero highs are rejected before missing/invalid position bytes.
        let mut output = vec![0xa55au16; count];
        assert_eq!(
            decode_block(&input, Layout::Horizontal, &mut output),
            Err(Error::InvalidEncoding)
        );
        assert!(output.iter().all(|&value| value == 0xa55a));
        if count > 1 {
            input[1 + count] = 249;
            assert_eq!(
                decode_block(&input, Layout::Horizontal, &mut output),
                Err(Error::Truncated)
            );
            assert!(output.iter().all(|&value| value == 0xa55a));
        }
    }
    assert_eq!(
        decode_block(&[0x40, 0], Layout::Horizontal, &mut [0u16; 1]),
        Err(Error::InvalidEncoding)
    );
}

fn scalar_positions(positions: &[u8], count: usize) -> bool {
    positions.iter().all(|&p| usize::from(p) < count)
        && positions.windows(2).all(|pair| pair[0] < pair[1])
}

#[test]
fn grouped_positions_exhaustive_adjacent_bytes_and_predecessors() {
    for first in 0..=255u8 {
        for second in 0..=255u8 {
            for index in 0..7 {
                let mut positions = [0, 1, 2, 3, 4, 5, 6, 7];
                positions[index] = first;
                positions[index + 1] = second;
                for count in [1, 7, 8, 127, 128] {
                    assert_eq!(
                        super::vbyte::valid_positions(&positions, count),
                        scalar_positions(&positions, count)
                    );
                }
            }
            // Exercise the first lane's threshold independently, including
            // 128, which must reject every possible valid current byte.
            let mut positions = [0, 1, 2, 3, 4, 5, 6, 7];
            positions[0] = first;
            positions[1] = second;
            for minimum in [0u64, 1, 127, 128] {
                let expected = scalar_positions(&positions, 128) && u64::from(first) >= minimum;
                assert_eq!(
                    super::vbyte::valid_position_group(&positions, minimum, 128),
                    expected
                );
            }
        }
    }
}

#[test]
fn grouped_positions_every_length_count_tail_and_bad_byte() {
    for len in 1..=128 {
        let mut positions: Vec<u8> = (0..len as u8).collect();
        for count in 1..=128 {
            assert_eq!(
                super::vbyte::valid_positions(&positions, count),
                scalar_positions(&positions, count)
            );
        }
        for index in 0..len {
            let original = positions[index];
            for byte in 0..=255u8 {
                positions[index] = byte;
                assert_eq!(
                    super::vbyte::valid_positions(&positions, 128),
                    scalar_positions(&positions, 128)
                );
                assert_eq!(
                    super::vbyte::valid_positions(&positions, len),
                    scalar_positions(&positions, len)
                );
            }
            positions[index] = original;
        }
    }
}

#[test]
fn grouped_positions_valid_sparse_subsets_and_overlapping_tails() {
    let mut random = 0x1234_5678u32;
    for len in 1..=128 {
        for shape in 0..12 {
            let domain = len + (128 - len) * (shape % 4) / 3;
            let mut positions: Vec<u8> = (0..domain as u8).collect();
            for index in 0..len {
                random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                let other = index + random as usize % (domain - index);
                positions.swap(index, other);
            }
            positions.truncate(len);
            positions.sort_unstable();
            for count in 1..=128 {
                assert_eq!(
                    super::vbyte::valid_positions(&positions, count),
                    scalar_positions(&positions, count)
                );
            }
        }
    }
}

#[test]
fn short_literal_windows_ignore_positions_and_following_blocks() {
    fn check<T: Word>() {
        for b in 0..=T::BITS - 8 {
            for k in 1..=8usize {
                let mut wire = vec![0x40 | b, k as u8];
                let start = 2 + bytes(128, b);
                wire.resize(start, 0);
                wire.extend_from_slice(&[176, 128, 1, 2, 4, 8, 16, 32][..k]);
                wire.extend((0..k).map(|i| (i * 17) as u8));
                let end = wire.len();
                let mut high = [T::default(); 128];
                for next in [None, Some(0), Some(255)] {
                    wire.truncate(end);
                    if let Some(byte) = next {
                        wire.resize(end + 8, byte);
                    }
                    let block = vbyte::parse_vbyte(&wire, b, 128, &mut high).unwrap();
                    assert_eq!(block.consumed, end);
                    assert_eq!(block.positions, &wire[start + k..end]);
                    assert_eq!(block.high.len(), k);
                    for (word, &byte) in block.high.iter().zip(&wire[start..]) {
                        assert_eq!(word.to_u64(), u64::from(byte));
                    }
                }
                // Validate exception values before requesting positions.
                assert!(matches!(
                    vbyte::parse_vbyte(&wire[..end - 1], b, 128, &mut high),
                    Err(Error::Truncated)
                ));
                for i in start..start + k {
                    let old = wire[i];
                    wire[i] = 0;
                    for input in [&wire[..end - 1], &wire[..]] {
                        assert!(matches!(
                            vbyte::parse_vbyte(input, b, 128, &mut high),
                            Err(Error::InvalidEncoding)
                        ));
                    }
                    wire[i] = old;
                }
            }
        }
    }
    check::<u16>();
    check::<u32>();
}
