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
                super::arch::reconstruct::<u16, { super::ZIGZAG }>(
                    &mut actual[1..len + 1],
                    u64::from(initial)
                ),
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
            super::arch::reconstruct::<u16, { super::ZIGZAG }>(&mut actual[1..1 + n], previous),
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

#[cfg(not(miri))]
fn check_bitmap_tail<T: crate::codec::Word + core::fmt::Debug>(input: &[u8], n: usize) {
    use super::*;
    let mut expected = [T::from_u64(0xcafe); 130];
    let mut actual = expected;
    expected[0] = T::from_u64(37);
    let reference = decode_block_using::<T>(
        &input[1..],
        Layout::Horizontal,
        &mut expected[1..=n],
        packing::unpack_portable,
    )
    .map(|used| {
        reconstruct_scalar::<T, ZIGZAG>(&mut expected[1..=n], 37);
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
}

#[test]
#[cfg(not(miri))]
fn horizontal_bitmap_tails_match_scalar() {
    use super::*;
    for n in 1usize..128 {
        for b in 0..=6u8 {
            for e in 1..=8usize {
                let mut wire = vec![37, 0x80 | b, e as u8];
                let end = 3 + n.div_ceil(8);
                wire.resize(end, 0x95);
                wire[end - 1] &= 0xff >> ((8 - n % 8) % 8);
                let k = bitmap::bitmap_count(&wire[3..]);
                wire.resize(end + (k * e).div_ceil(8), 0xff);
                wire.resize(wire.len() + (n * usize::from(b)).div_ceil(8), 0x69);
                let check = |input: &[u8]| {
                    check_bitmap_tail::<u16>(input, n);
                    check_bitmap_tail::<u32>(input, n);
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

#[test]
#[cfg(not(miri))]
fn bitmap_tail_windows_stop_at_the_last_exception() {
    // One initial mark misaligns the next group. Cross the 16-field
    // boundary, then consume an empty group at the end of the stream.
    for e in 1..=8usize {
        for marks in [15, 16, 17, 32] {
            for b in [0u8, 2] {
                let mut wire = vec![37, 0x80 | b, e as u8];
                wire.extend_from_slice(&1u32.to_le_bytes());
                wire.extend_from_slice(&(u32::MAX >> (32 - marks)).to_le_bytes());
                wire.push(0);
                let upper = wire.len();
                wire.resize(upper + ((1 + marks) * e).div_ceil(8), 0xff);
                wire.resize(wire.len() + (71 * usize::from(b)).div_ceil(8), 0x69);
                let check = |input: &[u8]| {
                    check_bitmap_tail::<u16>(input, 71);
                    check_bitmap_tail::<u32>(input, 71);
                };
                check(&wire);
                let len = wire.len();
                wire.extend_from_slice(&[0xa5; 32]);
                check(&wire);
                for bit in marks * e..(marks + 1) * e {
                    wire[upper + bit / 8] &= !(1 << (bit % 8));
                }
                check(&wire[..len]);
            }
        }
    }
}

// Compare exact consumption and the complete destination, including
// partial results on error and both canaries around the output.
pub(super) fn check_vertical<T: crate::codec::Word + core::fmt::Debug>(
    input: &[u8],
    n: usize,
    sentinel: T,
) {
    use super::*;
    let mut expected = [sentinel; 132];
    let reference = decode_stream_using::<T, ZIGZAG>(
        input,
        Layout::Vertical128,
        &mut expected[1..=n],
        packing::unpack_portable,
        reconstruct_scalar::<T, ZIGZAG>,
        None::<FusedDecoder<T>>,
    );
    let compare = |name: &str, run: &dyn Fn(&mut [T]) -> Result<usize>| {
        let mut actual = [sentinel; 132];
        assert_eq!(run(&mut actual[1..=n]), reference, "{name} on {n} words");
        assert_eq!(actual, expected, "{name} on {n} words");
    };
    compare("dispatch", &|out| {
        decode(input, Layout::Vertical128, Transform::Zigzag, out)
    });
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    for (name, cpu) in crate::codec::test_backends::available() {
        compare(name, &|out| {
            cpu.run(arch::Vertical::<T, ZIGZAG>(input, out))
        });
    }
}

#[test]
#[cfg(not(miri))]
fn u32_bitmap_all_widths_match_scalar_including_partial_errors() {
    use super::*;
    for e in 1..=32u8 {
        for b in 0..=32 - e {
            for mask in [1u8, 0x55, 0xe7, 0xff] {
                let mut wire = vec![37, 0x80 | b, e];
                wire.extend((0..16).map(|i| mask.rotate_left(i)));
                // Uneven groups exercise non-byte-aligned upper windows.
                wire[4] ^= 1;
                let k = bitmap::bitmap_count(&wire[3..]);
                let end = wire.len() + bytes(k, e);
                wire.resize(end, 0xff);
                if e > 1 {
                    for field in (1..k).step_by(3) {
                        let bit = field * usize::from(e);
                        wire[19 + bit / 8] &= !(1 << (bit % 8));
                    }
                }
                wire.resize(end + bytes(128, b), 0x35);
                let check = |input: &[u8]| check_vertical(input, 130, 0xdead_beefu32);
                // A following zero residual also checks the predictor.
                wire.push(0);
                check(&wire);
                check(&wire[..wire.len() - 2]);
                let last = (k - 1) * usize::from(e);
                for bit in last..last + usize::from(e) {
                    wire[19 + bit / 8] &= !(1 << (bit % 8));
                }
                check(&wire);
            }
        }
    }
}

#[test]
#[cfg(not(miri))]
fn bitmap_scan_matches_scalar_with_exact_and_borrowed_windows() {
    use super::*;
    for width in 0u8..=8 {
        for e in 1..=8 {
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
                wire.extend([0xcc; 32]);
                for invalid in [false, true] {
                    if invalid {
                        wire[end - 1] &= (0xffu16 >> e) as u8;
                    }
                    for extra in [0, 7, 8, 31, 32] {
                        let input = &wire[..len + extra];
                        let mut expected = [0xcafeu16; 129];
                        let mut actual = expected;
                        // The reference patches the low words before the scalar scan.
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

#[test]
fn invalid_full_block_width_precedes_missing_payload() {
    use super::*;
    fn check<T: Word>() {
        let sentinel = T::from_u64(0x5a5a);
        for b in T::BITS + 1..=63 {
            for mode in [0, 0x40, 0x80, 0xc0] {
                let mut output = [sentinel; 129];
                assert_eq!(
                    decode(
                        &[17, mode | b],
                        Layout::Vertical128,
                        Transform::Zigzag,
                        &mut output
                    ),
                    Err(Error::InvalidEncoding)
                );
                assert_eq!(output[0].to_u64(), 17);
                assert!(output[1..].iter().all(|&word| word == sentinel));
            }
        }
    }
    check::<u16>();
    check::<u32>();
}

#[test]
fn exact_bitmap_end_and_invalid_final_exception() {
    use super::*;
    fn check<T: Word>() {
        let sentinel = T::from_u64(0x5a5a);
        let positions = [0usize, 31, 34, 65, 123, 127];
        for e in [1u8, 3, 7, 8, 9, T::BITS] {
            for b in [0u8, 2] {
                if e + b > T::BITS {
                    continue;
                }
                // One leading byte makes the input unaligned. With b=0 the
                // final upper field ends in the last allocated byte.
                let end = 20 + bytes(positions.len(), e);
                let mut wire = vec![0u8; end + bytes(128, b)].into_boxed_slice();
                wire[1..4].copy_from_slice(&[1, 0x80 | b, e]);
                for i in positions {
                    wire[4 + i / 8] |= 1 << (i % 8);
                }
                wire[20..end].fill(0xff);
                for valid in [true, false] {
                    if !valid {
                        let bit = (positions.len() - 1) * usize::from(e);
                        wire[20 + bit / 8] &= (1 << (bit % 8)) - 1;
                        wire[21 + bit / 8..end].fill(0);
                    }
                    let mut expected = [sentinel; 131];
                    expected[1] = T::from_u64(1);
                    let mut actual = [sentinel; 131];
                    let reference = decode_block_using(
                        &wire[2..],
                        Layout::Vertical128,
                        &mut expected[2..130],
                        packing::unpack_portable,
                    )
                    .map(|n| {
                        zigzag_scalar(&mut expected[2..130], 1);
                        1 + n
                    });
                    assert_eq!(reference.is_ok(), valid);
                    assert_eq!(
                        decode(
                            &wire[1..],
                            Layout::Vertical128,
                            Transform::Zigzag,
                            &mut actual[1..130]
                        ),
                        reference
                    );
                    assert!(actual == expected, "b={b} e={e} valid={valid}");
                    if !valid {
                        let mut patterns = [0x5555_5555; 128];
                        assert_eq!(
                            crate::codec::fpx::decode32(&wire[1..], 0, &mut patterns),
                            Err(Error::InvalidEncoding)
                        );
                        assert_eq!(patterns, [0x5555_5555; 128]);
                    }
                }
            }
        }
    }
    check::<u16>();
    check::<u32>();
}
