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
            let mut sse2 = [0xcafe_beefu32; 130];
            // SAFETY: the wire contains exactly B*16 initialized bytes at
            // an unaligned offset. Both outputs own 128 initialized slots.
            // Generated exception positions are sorted and below128; every
            // upper is positive and fits32-B bits. SSE2 is the baseline.
            let last = unsafe {
                super::fused_u32_sse2::<u32, B, PATCH>(
                    &wire[1..],
                    &mut sse2[1..129],
                    initial,
                    &high,
                    &positions,
                )
            };
            assert_eq!(last, previous);
            assert_eq!(sse2, expected);
            if crate::codec::backend::Avx2::detect().is_some() {
                let mut avx2 = [0xcafe_beefu32; 130];
                // SAFETY: same exact spans and parsed metadata as above,
                // with AVX2 support established by the immediately prior check.
                let last = unsafe {
                    super::fused_u32_avx2::<u32, B, PATCH>(
                        &wire[1..],
                        &mut avx2[1..129],
                        initial,
                        &high,
                        &positions,
                    )
                };
                assert_eq!(last, previous);
                assert_eq!(avx2, expected);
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
                    super::reconstruct_u32::<u32, TRANSFORM>(
                        &mut actual[1..len + 1],
                        u64::from(initial)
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
            let mut unaligned = [0xa5u8; 33];
            unaligned[1..].copy_from_slice(&wire);
            let mut output = [0xfaceu16; 130];
            assert_eq!(
                super::plain2(&unaligned[1..], &mut output[1..129], u64::from(initial)),
                u64::from(previous)
            );
            assert_eq!(output[0], 0xface);
            assert_eq!(output[129], 0xface);
            assert_eq!(output[1..129], expected);
        }
    }
}
