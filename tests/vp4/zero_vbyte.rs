use om_file_format_core::codec::{integer, vp4, Error, Layout, Word};

fn exercise<T: Word + std::fmt::Debug>() {
    for len in 1..=128 {
        for escape in [false, true] {
            for transform in [
                vp4::Transform::Delta,
                vp4::Transform::Delta1,
                vp4::Transform::Zigzag,
            ] {
                // Rotate every possible position through single-exception blocks;
                // also cover adjacent exceptions, boundaries, and dense blocks.
                for shape in 0..=len + 2 {
                    let positions: Vec<_> = (0..len)
                        .filter(|&i| {
                            if shape < len {
                                i == shape
                            } else if shape == len {
                                true
                            } else if shape == len + 1 {
                                [0, 1, 63, 64, 65, len - 1].contains(&i)
                            } else {
                                i % 7 == 0
                            }
                        })
                        .collect();
                    let mut block = vec![0x40, positions.len() as u8];
                    if escape {
                        block.push(0xff);
                    }
                    for (ordinal, _) in positions.iter().enumerate() {
                        let value = T::from_u64([1, 2, 177, u64::MAX][ordinal % 4]);
                        if escape {
                            block.extend_from_slice(
                                &value.to_u64().to_le_bytes()[..usize::from(T::BITS / 8)],
                            );
                        } else {
                            let mut bytes = [0; 9];
                            let n = integer::encode_vbyte(value, &mut bytes).unwrap();
                            block.extend_from_slice(&bytes[..n]);
                        }
                    }
                    block.extend(positions.iter().map(|&i| i as u8));
                    let initial = T::from_u64(u64::MAX - 1);
                    let mut initial_wire = [0; 9];
                    let n = integer::encode_initial(initial, &mut initial_wire).unwrap();
                    let mut wire = initial_wire[..n].to_vec();
                    wire.extend_from_slice(&block);
                    let mut residuals = vec![T::default(); len];
                    vp4::decode_block(&block, Layout::Horizontal, &mut residuals).unwrap();
                    let mut expected = vec![initial];
                    let mut previous = initial.to_u64();
                    for residual in residuals {
                        let r = residual.to_u64();
                        let delta = match transform {
                            vp4::Transform::Delta => r,
                            vp4::Transform::Delta1 => r.wrapping_add(1),
                            vp4::Transform::Zigzag => (r >> 1) ^ 0u64.wrapping_sub(r & 1),
                            _ => unreachable!(),
                        };
                        let value = T::from_u64(previous.wrapping_add(delta));
                        expected.push(value);
                        previous = value.to_u64();
                    }
                    let canary = T::from_u64(0x5a5a);
                    for layout in [Layout::Horizontal, Layout::Vertical128] {
                        let mut output = vec![canary; len + 3];
                        assert_eq!(
                            vp4::decode(&wire, layout, transform, &mut output[1..len + 2]),
                            Ok(wire.len())
                        );
                        assert_eq!(output[1..len + 2], expected);
                        assert_eq!([output[0], output[len + 2]], [canary; 2]);
                    }
                    // Full prefix/error checks on boundary/dense shapes keep
                    // exhaustive position coverage inexpensive.
                    if shape >= len {
                        for end in n..wire.len() {
                            let mut output = vec![canary; len + 1];
                            assert_eq!(
                                vp4::decode(
                                    &wire[..end],
                                    Layout::Vertical128,
                                    transform,
                                    &mut output
                                ),
                                Err(Error::Truncated)
                            );
                            assert_eq!(output[0], initial);
                            assert!(output[1..].iter().all(|&v| v == canary));
                        }
                        let last = wire.len() - 1;
                        wire[last] = 128;
                        let mut output = vec![canary; len + 1];
                        assert_eq!(
                            vp4::decode(&wire, Layout::Vertical128, transform, &mut output),
                            Err(Error::InvalidEncoding)
                        );
                        assert_eq!(output[0], initial);
                        assert!(output[1..].iter().all(|&v| v == canary));
                    }
                }
            }
        }
    }
}

#[test]
fn zero_vbyte_u16_all_positions_tails_and_validation() {
    exercise::<u16>();
}
#[test]
fn zero_vbyte_u32_all_positions_tails_and_validation() {
    exercise::<u32>();
}
#[test]
fn zero_vbyte_u64_all_positions_tails_and_validation() {
    exercise::<u64>();
}

#[test]
fn zero_vbyte_cross_block_carry_and_invalid_block_preserve_prefix() {
    let initial = u16::MAX;
    let mut bytes = [0; 9];
    let n = integer::encode_initial(initial, &mut bytes).unwrap();
    let mut wire = bytes[..n].to_vec();
    wire.extend_from_slice(&[0x40, 1, 2, 127, 0x40, 1, 1, 0]);
    let mut output = [0x5a5au16; 130];
    assert_eq!(
        vp4::decode(
            &wire,
            Layout::Vertical128,
            vp4::Transform::Zigzag,
            &mut output
        ),
        Ok(wire.len())
    );
    assert_eq!(&output[..128], &[initial; 128]);
    assert_eq!(&output[128..], &[0, initial]);
    let high = wire.len() - 2;
    wire[high] = 0;
    output.fill(0x5a5a);
    assert_eq!(
        vp4::decode(
            &wire,
            Layout::Vertical128,
            vp4::Transform::Zigzag,
            &mut output
        ),
        Err(Error::InvalidEncoding)
    );
    assert_eq!(&output[..128], &[initial; 128]);
    assert_eq!(&output[128..], &[0, 0x5a5a]);
}

// Compact exact-allocation coverage for Miri, separate from the exhaustive suite.
#[test]
fn zero_vbyte_miri_boundaries() {
    for len in [1, 2, 7, 8, 15, 16, 127, 128] {
        let mut positions = vec![0, len / 2, len - 1];
        positions.sort_unstable();
        positions.dedup();
        let mut wire = vec![0x40, positions.len() as u8];
        let highs = [1u16, 2, 177];
        for &high in &highs[..positions.len()] {
            let mut bytes = [0; 9];
            let n = integer::encode_vbyte(high, &mut bytes).unwrap();
            wire.extend_from_slice(&bytes[..n]);
        }
        wire.extend(positions.iter().map(|&position| position as u8));
        let initial = u16::MAX - 1;
        let mut bytes = [0; 9];
        let n = integer::encode_initial(initial, &mut bytes).unwrap();
        wire.splice(..0, bytes[..n].iter().copied());
        for transform in [
            vp4::Transform::Delta,
            vp4::Transform::Delta1,
            vp4::Transform::Zigzag,
        ] {
            let mut expected = vec![initial];
            let mut previous = initial;
            for index in 0..len {
                let residual = positions
                    .iter()
                    .position(|&p| p == index)
                    .map_or(0, |i| highs[i]);
                let delta = match transform {
                    vp4::Transform::Delta => residual,
                    vp4::Transform::Delta1 => residual.wrapping_add(1),
                    vp4::Transform::Zigzag => (residual >> 1) ^ 0u16.wrapping_sub(residual & 1),
                    _ => unreachable!(),
                };
                previous = previous.wrapping_add(delta);
                expected.push(previous);
            }
            let mut output = vec![0u16; len + 1];
            assert_eq!(
                vp4::decode(&wire, Layout::Vertical128, transform, &mut output),
                Ok(wire.len())
            );
            assert_eq!(output, expected);
            for end in n..wire.len() {
                output.fill(0xa55a);
                assert!(
                    vp4::decode(&wire[..end], Layout::Vertical128, transform, &mut output).is_err()
                );
                assert_eq!(output[0], initial);
                assert!(output[1..].iter().all(|&v| v == 0xa55a));
            }
        }
    }
}
