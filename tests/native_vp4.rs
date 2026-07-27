mod support;

use om_file_format_core::vp4;
use support::{corpus_u32, fixture, GuardedBytes};

#[test]
fn vp4_u16_and_u32_round_trip_modes_partials_cursors_and_canaries() {
    for len in [1usize, 2, 15, 16, 127, 128, 129, 255, 256, 257, 513] {
        for width in [0, 1, 5, 15, 16] {
            let input: Vec<u16> = corpus_u32(len, width)
                .into_iter()
                .map(|value| value as u16)
                .collect();
            let mut encoded = GuardedBytes::unaligned(len * 3 + 1024);
            let bytes = unsafe { vp4::p4nzenc128v16(input.as_ptr(), len, encoded.as_mut_ptr()) };
            let mut decoded = vec![u16::MAX; len + 2];
            let consumed = unsafe {
                vp4::p4nzdec128v16(encoded.bytes().as_ptr(), len, decoded.as_mut_ptr().add(1))
            };
            assert_eq!(consumed, bytes);
            assert_eq!(&decoded[1..1 + len], input);
            assert_eq!((decoded[0], decoded[len + 1]), (u16::MAX, u16::MAX));
            encoded.assert_guards();
        }

        for width in [0, 1, 9, 31, 32] {
            let input = corpus_u32(len, width);
            let mut encoded = GuardedBytes::unaligned(len * 5 + 1024);
            let bytes = unsafe { vp4::p4nzenc128v32(input.as_ptr(), len, encoded.as_mut_ptr()) };
            let mut decoded = vec![u32::MAX; len + 2];
            let consumed = unsafe {
                vp4::p4nzdec128v32(encoded.bytes().as_ptr(), len, decoded.as_mut_ptr().add(1))
            };
            assert_eq!(consumed, bytes);
            assert_eq!(&decoded[1..1 + len], input);
            assert_eq!((decoded[0], decoded[len + 1]), (u32::MAX, u32::MAX));
            encoded.assert_guards();
        }
    }
}

#[test]
fn deterministic_property_round_trips_cover_varied_lengths_and_bit_patterns() {
    for case in 0..96u32 {
        let len = 1 + (case as usize * 73) % 769;
        let width = (case * 11) % 33;
        let mut state = 0x6a09_e667u32 ^ case.wrapping_mul(0x9e37_79b9);
        let mask = support::mask32(width);
        let input: Vec<u32> = (0..len)
            .map(|index| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match index % 11 {
                    0 => 0,
                    1 => mask,
                    _ => state & mask,
                }
            })
            .collect();

        let mut encoded = GuardedBytes::unaligned(len * 5 + 1024);
        let bytes = unsafe { vp4::p4nenc128v32(input.as_ptr(), len, encoded.as_mut_ptr()) };
        let mut decoded = vec![u32::MAX; len + 2];
        let consumed = unsafe {
            vp4::p4ndec128v32(encoded.bytes().as_ptr(), len, decoded.as_mut_ptr().add(1))
        };

        assert_eq!(consumed, bytes, "case={case} width={width} len={len}");
        assert_eq!(
            &decoded[1..1 + len],
            input,
            "case={case} width={width} len={len}"
        );
        assert_eq!((decoded[0], decoded[len + 1]), (u32::MAX, u32::MAX));
        encoded.assert_guards();
    }
}

#[test]
fn canonical_vp4_fixture_is_exact_and_decodes_natively() {
    let input = [
        0u16, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610,
    ];
    let (cursor, expected) = fixture("vp4_u16_n16");
    let mut encoded = vec![0u8; 128];
    let bytes = unsafe { vp4::p4nzenc128v16(input.as_ptr(), input.len(), encoded.as_mut_ptr()) };
    assert_eq!(bytes, cursor);
    assert_eq!(&encoded[..bytes], expected);
    let mut decoded = [0u16; 16];
    let consumed =
        unsafe { vp4::p4nzdec128v16(expected.as_ptr(), input.len(), decoded.as_mut_ptr()) };
    assert_eq!(consumed, cursor);
    assert_eq!(decoded, input);
}
