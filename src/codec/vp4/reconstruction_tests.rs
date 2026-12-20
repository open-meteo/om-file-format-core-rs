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
fn bitmap_tail_matches_unpadded_block_with_carry() {
    use super::*;
    for e in 2..=8 {
        let mut wire = vec![37, 0x80, e];
        wire.extend([0xff; 15]);
        wire.push(0x7f);
        wire.resize(19 + (127 * usize::from(e)).div_ceil(8), 0xff);
        for invalid in 0..4 {
            let mut input = wire.clone();
            match invalid {
                1 => input[18] |= 0x80,
                2 => input[19] = 0,
                3 => {
                    input.pop();
                }
                _ => {}
            }
            let mut expected = [0xcafeu16; 129];
            expected[0] = 37;
            let reference = decode_block_using::<u16, false>(
                &input[1..],
                Layout::Horizontal,
                &mut expected[1..128],
                packing::unpack_portable,
            )
            .map(|n| {
                reconstruct_scalar::<u16, ZIGZAG>(&mut expected[1..128], 37);
                1 + n
            });
            let mut out = [0xcafeu16; 129];
            let result = decode(
                &input,
                Layout::Vertical128,
                Transform::Zigzag,
                &mut out[..128],
            );
            assert_eq!(result, reference);
            assert_eq!(out, expected);
        }
    }
}
