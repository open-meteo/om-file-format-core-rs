#[test]
fn selected_scan_matches_scalar_at_every_tail_and_wrapping_boundary() {
    let mut random = 0x1357_2468_7654_3210u64;
    for len in 0..=257 {
        for initial in [0u16, 1, 32767, 32768, 65534, 65535] {
            let mut actual = vec![0xabcd; len + 2];
            for (i, value) in actual[1..len + 1].iter_mut().enumerate() {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                *value = match i % 7 {
                    0 => 0,
                    1 => 1,
                    2 => u16::MAX,
                    3 => u16::MAX - 1,
                    _ => random as u16,
                };
            }
            let mut scalar = actual.clone();
            let scalar_last = super::zigzag_scalar(&mut scalar[1..len + 1], u64::from(initial));
            let mut expected = actual.clone();
            let mut previous = initial;
            for value in &mut expected[1..len + 1] {
                let delta = ((*value >> 1) as i32) ^ -((*value & 1) as i32);
                previous = (i32::from(previous) + delta) as u16;
                *value = previous;
            }
            assert_eq!(
                super::arch::select_zigzag::<u16>()(&mut actual[1..len + 1], u64::from(initial)),
                u64::from(previous)
            );
            assert_eq!(actual, expected);
            assert_eq!(scalar, expected);
            assert_eq!(scalar_last, u64::from(previous));
        }
    }
}

#[test]
fn wrapping_scan_matches_scalar_at_every_length() {
    for n in 0..=128 {
        let mut actual = std::array::from_fn::<_, 130, _>(|i| (i as u16).wrapping_mul(0x9e37));
        let mut expected = actual;
        let previous = 65534;
        let carry = super::zigzag_scalar(&mut expected[1..1 + n], previous);
        assert_eq!(
            super::arch::select_zigzag::<u16>()(&mut actual[1..1 + n], previous),
            carry
        );
        assert_eq!(actual, expected);
    }
}

#[test]
fn short_fill_exact_ranges_and_nonuniform_bytes() {
    for len in 0..=128 {
        for value in [0u16, 1, 0x1234, 0xff01, u16::MAX] {
            let mut output = [0xa55au16; 130];
            super::block_decode::fill_short_run(&mut output[1..len + 1], value);
            assert_eq!([output[0], output[len + 1]], [0xa55a; 2]);
            assert!(output[1..len + 1].iter().all(|&v| v == value));
            assert!(output[len + 1..].iter().all(|&v| v == 0xa55a));
        }
    }
}

#[test]
fn bitmap_scan_matches_scalar_with_exact_and_borrowed_windows() {
    use super::*;
    for width in 0..=6 {
        for e in 2..=8 {
            for marks in [0x01, 0x80, 0x37, 0xff] {
                let mut wire = vec![1u8, 0x80 | width, e];
                wire.extend([marks; 16]);
                let count = bitmap::bitmap_count(&wire[3..]);
                let end = 19 + bytes(count, e);
                wire.resize(end, 0);
                for i in 0..count {
                    let value = 1 + i * 43 % ((1 << e) - 1);
                    for j in 0..usize::from(e) {
                        let bit = i * usize::from(e) + j;
                        wire[19 + bit / 8] |= (((value >> j) & 1) as u8) << (bit % 8);
                    }
                }
                wire.extend((0..width * 16).map(|i| i.wrapping_mul(71)));
                let len = wire.len();
                wire.extend([0xcc; 8]);
                for invalid in [false, true] {
                    if invalid {
                        wire[end - 1] &= (0xffu16 >> e) as u8;
                    }
                    for extra in [0, 7, 8] {
                        let input = &wire[..len + extra];
                        let mut expected = [0xcafeu16; 129];
                        let mut actual = expected;
                        // Bypass all stream hooks, including those compiled in on ARM.
                        let block = bitmap::parse_bitmap::<u16>(&input[1..], width, 128).unwrap();
                        expected[0] = 1;
                        packing::unpack_portable(
                            block.low,
                            width,
                            Layout::Vertical128,
                            &mut expected[1..],
                        )
                        .unwrap();
                        let reference = block.merge(width, &mut expected[1..]).map(|()| {
                            zigzag_scalar(&mut expected[1..], 1);
                            len
                        });
                        assert_eq!(reference.is_err(), invalid);
                        let result =
                            decode(input, Layout::Vertical128, Transform::Zigzag, &mut actual);
                        assert_eq!(result, reference);
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }
}
