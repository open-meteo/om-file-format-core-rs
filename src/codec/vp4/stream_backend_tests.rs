use super::reconstruction_tests::check_vertical;
use super::*;

fn delta(
    input: &[u8],
    layout: Layout,
    output: &mut [u64],
    unpack: packing::Unpacker<u64>,
) -> Result<usize> {
    decode_stream_using::<u64, DELTA>(
        input,
        layout,
        output,
        unpack,
        reconstruct_scalar::<u64, DELTA>,
        None::<FusedDecoder<u64>>,
    )
}

fn check(wire: &[u8], expected: &[u64], layout: Layout, truncate: bool) {
    let first = if truncate { 0 } else { wire.len() };
    for end in first..=wire.len() {
        let input = &wire[..end];
        let mut output = vec![0xface; expected.len() + 2];
        let mut run = |unpack| {
            output.fill(0xface);
            let dst = &mut output[1..=expected.len()];
            let result = match unpack {
                Some(kernel) => delta(input, layout, dst, kernel),
                None => decode(input, layout, Transform::Delta, dst),
            };
            assert_eq!([output[0], output[expected.len() + 1]], [0xface; 2]);
            if end == wire.len() {
                assert_eq!(result, Ok(end));
                assert_eq!(&output[1..=expected.len()], expected);
            } else {
                assert!(result.is_err());
            }
            result
        };
        let reference = run(Some(packing::unpack_portable));
        assert_eq!(run(Some(packing::select_unpacker())), reference);
        assert_eq!(run(None), reference);
    }
}

#[test]
fn sse2_stream_all_widths_tails_and_wrapping_match_selected_and_scalar() {
    for layout in [Layout::Horizontal, Layout::Vertical128] {
        for width in (0..=62).chain([64]) {
            for tail in 1..=128 {
                let mut wire = vec![0xa5; 10];
                let initial = u64::MAX - 17;
                let n = integer::encode_initial(initial, &mut wire).unwrap();
                wire.truncate(n);
                let mut expected = vec![initial];
                let mut previous = initial;
                for count in [128, tail] {
                    let values: Vec<_> = (0..count)
                        .map(|i| {
                            (i as u64).wrapping_mul(0x7139_902a_ff00_a137)
                                & if width == 0 { 0 } else { mask(width) }
                        })
                        .collect();
                    wire.push(if width == 64 { 63 } else { width });
                    let block_layout = layout_for::<u64>(layout, count).unwrap();
                    let mut payload = vec![0; bytes(count, width)];
                    packing::pack(&values, width, block_layout, &mut payload).unwrap();
                    wire.extend_from_slice(&payload);
                    for value in values {
                        previous = previous.wrapping_add(value);
                        expected.push(previous);
                    }
                }
                check(
                    &wire,
                    &expected,
                    layout,
                    matches!(width, 9 | 10 | 33 | 64) && matches!(tail, 1 | 7 | 128),
                );
            }
        }
    }
}

#[test]
fn mixed_fused_and_fallback_blocks_preserve_delta_carry() {
    let initial = u64::MAX - 23;
    let mut wire = vec![0; 10];
    let n = integer::encode_initial(initial, &mut wire).unwrap();
    wire.truncate(n);
    let mut expected = vec![initial];
    let mut previous = initial;
    // Plain fusion, generic unpack/reconstruct, zero fill, then fusion again.
    for width in [9, 17, 0, 10] {
        let residuals: Vec<u64> = (0..128)
            .map(|i| {
                if width == 0 {
                    0
                } else {
                    (i * 317) & mask(width)
                }
            })
            .collect();
        wire.push(width);
        let start = wire.len();
        wire.resize(start + bytes(128, width), 0);
        packing::pack(&residuals, width, Layout::Horizontal, &mut wire[start..]).unwrap();
        for value in residuals {
            previous = previous.wrapping_add(value);
            expected.push(previous);
        }
    }
    // A short final bitmap block uses fused low/exception/Delta decoding.
    // Construct its representation explicitly rather than relying on selection.
    let bitmap_start = wire.len();
    wire.extend_from_slice(&[0x8a, 3]);
    wire.extend_from_slice(&[0xff; 7]);
    wire.push(0x7f);
    for (width, values) in [(3, vec![1u64; 63]), (10, vec![511u64; 63])] {
        let start = wire.len();
        wire.resize(start + bytes(63, width), 0);
        packing::pack(&values, width, Layout::Horizontal, &mut wire[start..]).unwrap();
    }
    for _ in 0..63 {
        previous = previous.wrapping_add(1024 | 511);
        expected.push(previous);
    }
    check(&wire, &expected, Layout::Horizontal, true);

    // Compare the selected decoder with the portable path on damaged and padded tails.
    let end = wire.len();
    wire.extend([0xff; 8]);
    let mut actual = vec![0; expected.len()];
    let layout = Layout::Horizontal;
    for bit in bitmap_start * 8..end * 8 {
        wire[bit / 8] ^= 1 << (bit % 8);
        let result = delta(&wire, layout, &mut expected, packing::unpack_portable);
        assert_eq!(decode(&wire, layout, Transform::Delta, &mut actual), result);
        if result.is_ok() {
            assert_eq!(actual, expected);
        }
        wire[bit / 8] ^= 1 << (bit % 8);
    }
}

#[test]
fn sse2_stream_exception_modes_share_validation() {
    for mode in 0..4 {
        let residuals: Vec<u64> = (0..128)
            .map(|i| match mode {
                0 => (i * 7 % 511) as u64,
                1 => {
                    if i == 63 {
                        1 << 40
                    } else {
                        1
                    }
                }
                2 => {
                    if i % 2 == 0 {
                        1024
                    } else {
                        1
                    }
                }
                _ => 123,
            })
            .collect();
        let mut wire = vec![0; 2048];
        let initial = u64::MAX - 23;
        let n = integer::encode_initial(initial, &mut wire).unwrap();
        let len = encode_block(&residuals, Layout::Horizontal, &mut wire[n..]).unwrap();
        assert_eq!(wire[n] >> 6, mode);
        wire.truncate(n + len);
        let mut expected = vec![initial];
        let mut previous = initial;
        for value in residuals {
            previous = previous.wrapping_add(value);
            expected.push(previous);
        }
        check(&wire, &expected, Layout::Horizontal, true);
        // Header corruption must produce the same error through each backend.
        wire[n] = 0x80;
        wire[n + 1] = 0;
        let mut a = [0u64; 129];
        let mut b = a;
        assert_eq!(
            delta(&wire, Layout::Horizontal, &mut a, packing::unpack_portable),
            decode(&wire, Layout::Horizontal, Transform::Delta, &mut b)
        );
    }
}

#[test]
fn zigzag_encoders_match_at_every_tail_and_short_capacity() {
    check_zigzag_encoders::<u16>();
    check_zigzag_encoders::<u32>();
}

fn check_zigzag_encoders<T: Word>() {
    for layout in [Layout::Horizontal, Layout::Vertical128] {
        for tail in 0..128 {
            // Narrow, sparse and wrapping differences across block boundaries.
            let input: Vec<_> = (0..385 + tail)
                .map(|i| {
                    T::from_u64(match i {
                        0..=128 => i / 7,
                        129..=256 if i % 11 != 0 => 0,
                        _ => i * 0x9e37_9e37,
                    })
                })
                .collect();
            let mut expected = vec![0xa5; max_encoded_len::<T>(input.len()).unwrap()];
            let len = encode_stream(&input, layout, Transform::Zigzag, &mut expected).unwrap();
            for cap in [0, 1, len / 2, len - 1, len] {
                let mut reference = vec![0xa5; len + 1];
                let result =
                    encode_stream(&input, layout, Transform::Zigzag, &mut reference[..cap]);
                let mut actual = vec![0xa5; len + 1];
                for (name, cpu) in crate::codec::test_backends::available() {
                    let stream = EncodeRows::<T, ZIGZAG>(&input, layout, &mut actual[..cap]);
                    assert_eq!(cpu.run(stream), result, "{name} with capacity {cap}");
                    assert_eq!(actual, reference, "{name} with capacity {cap}");
                    actual.fill(0xa5);
                }
                assert_eq!(
                    encode(&input, layout, Transform::Zigzag, &mut actual[..cap]),
                    result
                );
                assert_eq!(actual, reference);
            }
        }
    }
}

// Compare the selected x86 stream path with fusion explicitly disabled.
// Public bitmap tests cannot select that reference path on the same CPU.
#[test]
fn u16_bitmap_matches_portable_including_partial_errors() {
    use crate::codec::{packing, vp4, Layout};
    for e in 2..=4usize {
        for mask in 0..=255u8 {
            if cfg!(miri) && mask != 0xa5 {
                continue;
            }
            for prefix in 0..8 {
                let mut wire = vec![0xff, 0x80, e as u8];
                wire.extend_from_slice(&[0xff; 16]);
                wire[3] = ((1u16 << prefix) - 1) as u8;
                wire[4] = mask;
                let count = 112 + prefix + mask.count_ones() as usize;
                wire.resize(19 + (count * e).div_ceil(8), 0);
                for i in 0..count {
                    let value = 1 + i % ((1 << e) - 1);
                    for bit in 0..e {
                        let j = i * e + bit;
                        wire[19 + j / 8] |= (((value >> bit) & 1) as u8) << (j % 8);
                    }
                }
                let check = |input: &[u8]| {
                    let mut expected = [0xcafeu16; 130];
                    let mut actual = expected;
                    let result = vp4::decode_block_using::<u16>(
                        input,
                        Layout::Vertical128,
                        &mut expected[1..129],
                        packing::unpack_portable,
                    );
                    assert_eq!(
                        vp4::decode_block(input, Layout::Vertical128, &mut actual[1..129]),
                        result
                    );
                    assert_eq!(actual, expected);

                    // Decode the same block in a stream with a following
                    // zero block to check the carry. Include sign planes
                    // and compare every output word even on failure.
                    for signs in [false, true] {
                        let mut stream = vec![0xa5, 1];
                        stream.extend_from_slice(input);
                        if signs {
                            stream[2] = 0x81;
                            stream.extend((0..16).map(|i| mask.wrapping_add(i * 13)));
                        }
                        // Avoid supplying the missing byte of a truncated block.
                        if result.is_ok() {
                            stream.push(0);
                        }
                        check_vertical(&stream[1..], 130, 0xcafeu16);
                    }
                };
                check(&wire[1..]);
                check(&wire[1..wire.len() - 1]);
                let bad = mask as usize % count;
                for j in bad * e..(bad + 1) * e {
                    wire[19 + j / 8] &= !(1 << (j % 8));
                }
                check(&wire[1..]);
            }
        }
    }
}

// Full vertical u16 blocks, including exact ends, following bytes,
// carry propagation, truncated inputs and partial output on invalid uppers.
#[test]
#[cfg(not(miri))]
fn vertical_bitmap_zigzag_planes_match_scalar() {
    for width in 0..=6u8 {
        for e in 2..=8usize {
            for seed in 0..64u8 {
                let mut wire = vec![1, 0x80 | width, e as u8];
                for i in 0..16u8 {
                    wire.push(match seed {
                        0 => 255,
                        1 => u8::from(i == 0),
                        2 => u8::from(i == 15) << 7,
                        _ => seed
                            .wrapping_mul(37)
                            .wrapping_add(i.wrapping_mul(59))
                            .rotate_left(i.into()),
                    });
                }
                let count = super::bitmap::bitmap_count(&wire[3..]);
                let end = 19 + (count * e).div_ceil(8);
                wire.resize(end, 0);
                for i in 0..count {
                    let value = 1 + (i * 43 + usize::from(seed)) % ((1 << e) - 1);
                    for bit in 0..e {
                        let j = i * e + bit;
                        wire[19 + j / 8] |= (((value >> bit) & 1) as u8) << (j % 8);
                    }
                }
                wire.extend(
                    (0..usize::from(width) * 16).map(|i| seed.wrapping_add((i * 73) as u8)),
                );
                let check = |input: &[u8], n| check_vertical(input, n, 0xcafeu16);
                let block_end = wire.len();
                check(&wire, 129);
                check(&wire[..block_end - 1], 129);
                wire.push(0);
                wire.extend([0xaa; 32]);
                // The low payload already contributes 16 bytes per base bit.
                // Exercise both sides of the borrowed-window boundary.
                if width == 0 {
                    check(&wire[..end + 15], 129);
                    check(&wire[..end + 16], 129);
                }
                if width <= 1 {
                    check(&wire[..end + 31], 129);
                    check(&wire[..end + 32], 129);
                }
                check(&wire, 130);
                let bad = usize::from(seed) * 41 % count;
                for j in bad * e..(bad + 1) * e {
                    wire[19 + j / 8] &= !(1 << (j % 8));
                }
                check(&wire[..block_end], 129);
                check(&wire, 130);
            }
        }
    }
}

#[test]
fn split_full_matches_scalar_with_scratch_canaries() {
    check_split::<u16>();
    check_split::<u32>();
}

fn check_split<T: Word + core::fmt::Debug>() {
    use crate::codec::{
        backend::{Avx2, Avx512Vbmi2},
        rows::{source, x86::Wide},
    };
    let (Some(wide), Some(avx2)) = (Avx512Vbmi2::detect(), Avx2::detect()) else {
        return;
    };
    let cpu = Wide(wide, avx2);
    for b in 0..T::BITS {
        for density in 0..=128 {
            let mask = (1u64 << b) - 1;
            let input: [T; 128] = core::array::from_fn(|i| {
                let x = (i as u64) * 0x9e37_9e37;
                T::from_u64(if i * 37 % 128 < density {
                    x | (1 << b)
                } else {
                    x & mask
                })
            });
            let mut expected = (
                [T::from_u64(0xabcd); 128],
                [T::from_u64(0xbabe); 128],
                [0xff; 16],
            );
            let mut actual = expected;
            let count =
                block_encode::split(&input, b, &mut expected.0, &mut expected.1, &mut expected.2);
            assert_eq!(count, density);
            assert_eq!(
                source::split(
                    cpu,
                    &input,
                    128,
                    b,
                    &mut actual.0,
                    &mut actual.1,
                    &mut actual.2
                ),
                count
            );
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn fused_u32_sse2_and_avx2_match_wire_math_and_exception_positions() {
    fn check<const B: usize, const PATCH: bool>() {
        let mut random = 0x1357_2468u32;
        for trial in 0..32 {
            let initial = [0u32, 1, 1 << 31, u32::MAX][trial % 4];
            let mut previous = initial;
            let mut wire = vec![0u8; 1 + B * 16];
            wire[0] = 0xa5;
            let mut high = Vec::new();
            let mut positions = Vec::new();
            let mut expected = [0xcafe_beefu32; 130];
            for i in 0..128 {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                let mut residual = random & (u32::MAX >> (32 - B));
                for bit in 0..B {
                    let lane_bit = (i / 4) * B + bit;
                    let byte = 1 + (lane_bit / 32) * 16 + (i % 4) * 4 + (lane_bit % 32) / 8;
                    wire[byte] |= (((residual >> bit) & 1) as u8) << (lane_bit % 8);
                }
                let patch = match (trial / 4) % 4 {
                    0 => true,
                    1 => i % 2 == 0,
                    2 => i % 11 == 0,
                    _ => [0, 63, 64, 127].contains(&i),
                };
                if PATCH && patch {
                    let upper = 1 + random % u32::MAX.checked_shr(B as u32).unwrap_or(0);
                    high.push(upper);
                    positions.push(i as u8);
                    residual |= upper << B;
                }
                let delta = i64::from(residual >> 1) ^ -i64::from(residual & 1);
                previous = (i64::from(previous) + delta) as u32;
                expected[i + 1] = previous;
            }
            // Give the shared parser an unaligned wire and raw upper words.
            let mut block = vec![B as u8 | if PATCH { 64 } else { 0 }];
            if PATCH {
                block.push(high.len() as u8);
            }
            block.extend_from_slice(&wire[1..]);
            if PATCH {
                block.push(255);
                block.extend(high.iter().flat_map(|x| x.to_le_bytes()));
                block.extend(positions);
            }
            fn check_backend<B: crate::codec::rows::Simd<u32>>(
                cpu: B,
                block: &[u8],
                initial: u32,
                previous: u32,
                expected: &[u32],
            ) {
                let mut out = [0xcafe_beefu32; 130];
                let result =
                    crate::codec::vp4::vertical::integer::<_, _, { crate::codec::vp4::ZIGZAG }>(
                        cpu,
                        block,
                        out[1..].first_chunk_mut().unwrap(),
                        initial as u64,
                        &mut [0; 128],
                    );
                assert_eq!(result, Some(Ok((block.len(), previous as u64))));
                assert_eq!(&out, expected);
            }
            use crate::codec::rows::x86::Sse2;
            check_backend(Sse2, &block, initial, previous, &expected);
            if let Some(cpu) = crate::codec::backend::Avx2::detect() {
                check_backend(cpu, &block, initial, previous, &expected);
            }
        }
    }
    check::<2, false>();
    check::<5, false>();
    check::<32, false>();
    check::<2, true>();
}

#[test]
fn u32_scans_match_math_for_all_tails_and_wrapping_boundaries() {
    use super::{DELTA, DELTA1, ZIGZAG};
    fn check<const TRANSFORM: u8>() {
        let mut random = 0x1357_2468u32;
        for len in 0..=257 {
            for initial in [0u32, 1, i32::MAX as u32, 1 << 31, u32::MAX - 1, u32::MAX] {
                let mut actual = vec![0xcafe_beef; len + 2];
                for (i, value) in actual[1..len + 1].iter_mut().enumerate() {
                    random ^= random << 13;
                    random ^= random >> 17;
                    random ^= random << 5;
                    *value = match i % 5 {
                        0 => 0,
                        1 => 1,
                        2 => u32::MAX,
                        _ => random,
                    };
                }
                let mut expected = actual.clone();
                let mut previous = initial;
                for value in &mut expected[1..len + 1] {
                    let delta = match TRANSFORM {
                        DELTA => i64::from(*value),
                        DELTA1 => i64::from(*value) + 1,
                        ZIGZAG => i64::from(*value >> 1) ^ -i64::from(*value & 1),
                        _ => unreachable!(),
                    };
                    previous = (i64::from(previous) + delta) as u32;
                    *value = previous;
                }
                assert_eq!(
                    super::arch::reconstruct::<u32, TRANSFORM>(
                        &mut actual[1..len + 1],
                        u64::from(initial),
                    ),
                    u64::from(previous)
                );
                assert_eq!(actual, expected);
            }
        }
    }
    check::<DELTA>();
    check::<DELTA1>();
    check::<ZIGZAG>();
}

#[test]
fn fused_plain2_matches_wire_bit_equations() {
    fn check_backend(
        cpu: impl crate::codec::rows::Simd<u16>,
        wire: &[u8],
        initial: u16,
        expected: &[u16; 128],
    ) {
        let mut output = [0xfaceu16; 130];
        let result = vertical::integer::<_, _, ZIGZAG>(
            cpu,
            wire,
            output[1..].first_chunk_mut().unwrap(),
            u64::from(initial),
            &mut [0; 128],
        );
        assert_eq!(result, Some(Ok((wire.len(), u64::from(expected[127])))));
        assert_eq!([output[0], output[129]], [0xface; 2]);
        assert_eq!(&output[1..129], expected);
    }
    let mut random = 0x7654_3210_1234_5678u64;
    for initial in [0u16, 1, 32767, 32768, 65534, 65535] {
        for _ in 0..32 {
            let mut wire = [0u8; 32];
            let mut expected = [0u16; 128];
            let mut previous = initial;
            for (i, value) in expected.iter_mut().enumerate() {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                let residual = (random & 3) as u8;
                let bit = (i / 8) * 2;
                let byte = (bit / 16) * 16 + (i % 8) * 2 + (bit % 16) / 8;
                wire[byte] |= residual << (bit % 8);
                let delta = ((residual >> 1) as i32) ^ -((residual & 1) as i32);
                previous = (i32::from(previous) + delta) as u16;
                *value = previous;
            }
            let mut unaligned = [2u8; 33];
            unaligned[1..].copy_from_slice(&wire);
            check_backend(
                crate::codec::rows::x86::Sse2,
                &unaligned,
                initial,
                &expected,
            );
            if let Some(cpu) = crate::codec::backend::Avx2::detect() {
                check_backend(cpu, &unaligned, initial, &expected);
            }
        }
    }
}
