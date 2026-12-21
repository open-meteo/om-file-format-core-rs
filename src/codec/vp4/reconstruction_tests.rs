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
#[cfg(not(miri))]
fn horizontal_bitmap_tails_match_scalar() {
    use super::*;
    for n in 1usize..128 {
        for b in 0..=6u8 {
            for e in 2..=8usize {
                let mut wire = vec![37, 0x80 | b, e as u8];
                let end = 3 + n.div_ceil(8);
                wire.resize(end, 0x95);
                wire[end - 1] &= 0xff >> ((8 - n % 8) % 8);
                let k = bitmap::bitmap_count(&wire[3..]);
                wire.resize(end + (k * e).div_ceil(8), 0xff);
                wire.resize(wire.len() + (n * usize::from(b)).div_ceil(8), 0x69);
                let check = |input: &[u8]| {
                    let mut expected = [0xcafeu16; 130];
                    let mut actual = expected;
                    expected[0] = 37;
                    let reference = decode_block_using::<u16, false>(
                        &input[1..],
                        Layout::Horizontal,
                        &mut expected[1..=n],
                        packing::unpack_portable,
                    )
                    .map(|used| {
                        reconstruct_scalar::<u16, ZIGZAG>(&mut expected[1..=n], 37);
                        used + 1
                    });
                    let result = decode(
                        input,
                        Layout::Vertical128,
                        Transform::Zigzag,
                        &mut actual[..=n],
                    );
                    assert_eq!(result, reference);
                    assert_eq!(actual, expected);
                };
                check(&wire);
                check(&wire[..wire.len() - 1]);
                if n % 8 != 0 {
                    wire[end - 1] |= 0x80;
                    check(&wire);
                    wire[end - 1] &= 0x7f;
                }
                wire[end] = 0;
                check(&wire);
            }
        }
    }
}
