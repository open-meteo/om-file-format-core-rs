mod support;

use om_file_format_core::bitpack_;
use support::{corpus_u32, fixture, mask32, GuardedBytes};

#[test]
fn horizontal_all_widths_boundaries_cursors_canaries_and_round_trips() {
    for width in 0..=32 {
        for len in [0usize, 1, 7, 8, 31, 32, 33, 127, 128, 129, 255, 256, 257] {
            let input = corpus_u32(len, width);
            let bytes = (len * width as usize).div_ceil(8);
            let mut encoded = GuardedBytes::unaligned(bytes);
            let end =
                unsafe { bitpack_::bitpack32(input.as_ptr(), len, encoded.as_mut_ptr(), width) };
            assert_eq!(
                unsafe { end.offset_from(encoded.as_mut_ptr()) as usize },
                bytes,
                "pack width={width} len={len}"
            );
            encoded.assert_guards();

            let mut decoded = vec![u32::MAX; len + 2];
            let end = unsafe {
                bitpack_::bitunpack32(
                    encoded.bytes().as_ptr(),
                    len,
                    decoded.as_mut_ptr().add(1),
                    width,
                )
            };
            assert_eq!(
                unsafe { end.offset_from(encoded.bytes().as_ptr()) as usize },
                bytes,
                "unpack width={width} len={len}"
            );
            assert_eq!(&decoded[1..1 + len], input);
            assert_eq!((decoded[0], decoded[len + 1]), (u32::MAX, u32::MAX));
            assert!(decoded[1..1 + len]
                .iter()
                .all(|value| value & !mask32(width) == 0));
        }
    }
}

#[test]
fn vertical_layouts_cover_every_width_with_unaligned_exact_buffers() {
    for width in 0..=32 {
        let input = corpus_u32(128, width);
        let mut encoded = GuardedBytes::unaligned(width as usize * 16);
        let mut decoded = vec![u32::MAX; 130];
        unsafe {
            bitpack_::bitpack128v32(input.as_ptr(), encoded.as_mut_ptr(), width);
            bitpack_::bitunpack128v32(encoded.bytes().as_ptr(), decoded.as_mut_ptr().add(1), width);
        }
        encoded.assert_guards();
        assert_eq!(&decoded[1..129], input);
        assert_eq!((decoded[0], decoded[129]), (u32::MAX, u32::MAX));
    }

    for width in 0..=16 {
        let mask = mask32(width) as u16;
        let input: Vec<u16> = corpus_u32(128, width)
            .into_iter()
            .map(|value| value as u16 & mask)
            .collect();
        let mut encoded = GuardedBytes::unaligned(width as usize * 16);
        let mut decoded = vec![u16::MAX; 130];
        unsafe {
            bitpack_::bitpack128v16(input.as_ptr(), encoded.as_mut_ptr(), width);
            bitpack_::bitunpack128v16(encoded.bytes().as_ptr(), decoded.as_mut_ptr().add(1), width);
        }
        encoded.assert_guards();
        assert_eq!(&decoded[1..129], input);
        assert_eq!((decoded[0], decoded[129]), (u16::MAX, u16::MAX));
    }
}

#[test]
fn horizontal_u16_partial_blocks_read_exact_bytes_for_every_remainder() {
    for width in 0..=16 {
        for base in [0usize, 32, 128, 256] {
            for remainder in 1..32 {
                let len = base + remainder;
                let input = corpus_u32(len, width);
                let bytes = (len * width as usize).div_ceil(8);
                let mut encoded = GuardedBytes::unaligned(bytes);
                let packed_end = unsafe {
                    bitpack_::bitpack32(input.as_ptr(), len, encoded.as_mut_ptr(), width)
                };
                assert_eq!(
                    unsafe { packed_end.offset_from(encoded.as_mut_ptr()) as usize },
                    bytes,
                    "pack width={width} len={len}"
                );

                let mut decoded = vec![u16::MAX; len + 2];
                let unpacked_end = unsafe {
                    bitpack_::scalar::bitunpack16(
                        encoded.bytes().as_ptr(),
                        len,
                        decoded.as_mut_ptr().add(1),
                        width,
                    )
                };
                assert_eq!(
                    unsafe { unpacked_end.offset_from(encoded.bytes().as_ptr()) as usize },
                    bytes,
                    "unpack width={width} len={len}"
                );
                assert_eq!(
                    &decoded[1..len + 1],
                    input.iter().map(|&value| value as u16).collect::<Vec<_>>(),
                    "width={width} len={len}"
                );
                assert_eq!((decoded[0], decoded[len + 1]), (u16::MAX, u16::MAX));
                encoded.assert_guards();
            }
        }
    }
}

#[test]
fn canonical_bitpack_fixtures_are_exact() {
    let (cursor, expected) = fixture("horizontal_b5_n8");
    let input = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let mut actual = vec![0u8; expected.len()];
    let end = unsafe { bitpack_::bitpack32(input.as_ptr(), input.len(), actual.as_mut_ptr(), 5) };
    assert_eq!(unsafe { end.offset_from(actual.as_ptr()) as usize }, cursor);
    assert_eq!(actual, expected);

    for (name, sixteen) in [("vertical32_b1", false), ("vertical16_b1", true)] {
        let (cursor, expected) = fixture(name);
        let mut actual = vec![0u8; expected.len()];
        if sixteen {
            let input: Vec<u16> = (0..128).map(|index| (index & 1) as u16).collect();
            unsafe { bitpack_::bitpack128v16(input.as_ptr(), actual.as_mut_ptr(), 1) };
        } else {
            let input: Vec<u32> = (0..128).map(|index| index & 1).collect();
            unsafe { bitpack_::bitpack128v32(input.as_ptr(), actual.as_mut_ptr(), 1) };
        }
        assert_eq!(cursor, actual.len());
        assert_eq!(actual, expected, "{name}");
    }
}
