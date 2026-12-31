use super::*;

fn vertical_agree<T: Word>(step: u64) {
    for width in 1..=T::BITS.min(32) {
        let expected: Vec<T> = (0..128)
            .map(|i| T::from_u64((i as u64).wrapping_mul(step) & ((1u64 << width) - 1)))
            .collect();
        let mut portable = vec![0; 16 * width as usize];
        let word_bits = usize::from(T::BITS.min(32));
        let lanes = 128 / word_bits;
        for (i, value) in expected.iter().enumerate() {
            for bit in 0..usize::from(width) {
                let field = (i / lanes) * usize::from(width) + bit;
                let index = field / word_bits * 128 + (i % lanes) * word_bits + field % word_bits;
                portable[index / 8] |= (((value.to_u64() >> bit) & 1) as u8) << (index % 8);
            }
        }
        let mut selected = vec![0; portable.len()];
        pack(&expected, width, Layout::Vertical128, &mut selected).unwrap();
        assert_eq!(selected, portable);
        let mut decoded = [T::from_u64(0xabcd); 130];
        unpack(&portable, width, Layout::Vertical128, &mut decoded[1..129]).unwrap();
        assert!(decoded[1..129] == expected);
        assert_eq!(decoded[0].to_u64(), 0xabcd);
        assert_eq!(decoded[129].to_u64(), 0xabcd);
        if width < T::BITS {
            let mut invalid = expected.clone();
            for index in [0, 1, 63, 126, 127] {
                invalid[index] = T::from_u64(1u64 << width);
                assert_eq!(
                    pack(&invalid, width, Layout::Vertical128, &mut selected),
                    Err(Error::InvalidParameter)
                );
                invalid[index] = expected[index];
            }
        }
    }
}

#[test]
fn vertical_backends_agree_and_reject_high_bits() {
    vertical_agree::<u16>(0x9e37);
    vertical_agree::<u32>(0x9e3779b9);
    vertical_agree::<u64>(0x9e3779b9);
}

#[test]
fn horizontal_backends_agree_at_group_edges() {
    fn check<T: Word>(width: u8, step: u64) {
        let layout = Layout::Horizontal;
        for count in 0..=129 {
            let values: Vec<T> = (0..count)
                .map(|i| T::from_u64((i as u64).wrapping_mul(step) & ((1 << width) - 1)))
                .collect();
            let len = packed_len::<T>(count, width, layout).unwrap();
            let mut bytes = vec![0; len];
            assert_eq!(
                pack_portable::<T, true>(&values, width, layout, &mut bytes),
                Ok(len)
            );
            let mut guarded = vec![0xa5; len + 2];
            let selected = &mut guarded[1..=len];
            assert_eq!(pack(&values, width, layout, selected), Ok(len));
            assert_eq!(selected, bytes);
            assert_eq!([guarded[0], guarded[len + 1]], [0xa5; 2]);

            let mut portable = vec![T::default(); count];
            unpack_portable(&bytes, width, layout, &mut portable).unwrap();
            assert!(portable == values);
            let mut decoded = vec![T::default(); count];
            unpack(&bytes, width, layout, &mut decoded).unwrap();
            assert!(decoded == values);

            let mut invalid = values;
            if count != 0 {
                for bad in [1 << width, u64::MAX] {
                    invalid[count - 1] = T::from_u64(bad);
                    assert_eq!(
                        pack(&invalid, width, layout, &mut guarded[1..=len]),
                        Err(Error::InvalidParameter)
                    );
                }
            }
        }
    }
    for width in 1..u8::BITS as u8 {
        check::<u8>(width, 0x9b);
    }
    for width in 1..u16::BITS as u8 {
        check::<u16>(width, 0x9e37);
    }
    for width in 1..=31 {
        check::<u32>(width, 0x9e3779b9);
    }
    for width in [9, 10] {
        check::<u64>(width, 0x9e3779b97f4a7c15);
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
mod wide {
    use super::*;
    use crate::codec::backend::Avx2;

    fn avx2() -> Option<Avx2> {
        let detected = Avx2::detect();
        assert!(
            !cfg!(miri) || detected.is_some(),
            "run this Miri test with AVX2 enabled"
        );
        detected
    }
    #[test]
    fn avx2_generated_wide_exact_unaligned() {
        let Some(avx2) = avx2() else {
            return;
        };
        for width in 33..=63 {
            let len = 16 * usize::from(width);
            let storage = vec![0xffu8; len + 1].into_boxed_slice();
            let input = &storage[1..];
            let mask = u64::MAX >> (64 - width);
            for layout in [Layout::Horizontal, Layout::Vertical128] {
                let mut output = [0xdeadbeefu64; 130];
                assert_eq!(
                    avx2.unpack(input, width, layout, &mut output[1..129]),
                    Ok(len)
                );
                assert_eq!(output[1..129], [mask; 128]);
                assert_eq!([output[0], output[129]], [0xdeadbeef; 2]);
                assert_eq!(
                    avx2.unpack(&input[..len - 1], width, layout, &mut output[1..129]),
                    Err(Error::Truncated)
                );
            }
        }
    }

    #[test]
    fn avx2_wide52_exact_unaligned_and_truncated() {
        let Some(avx2) = avx2() else {
            return;
        };
        const SENTINEL: u64 = 0xa55aa55aa55aa55a;
        for offset in 0..8 {
            // The allocation ends at the last meaningful byte, including when
            // the start is unaligned. No unused capacity hides an overread.
            let input: Box<[u8]> = (0..offset + 832)
                .map(|i| (i as u8).wrapping_mul(37).wrapping_add(0xa5))
                .collect();
            let input = &input[offset..];
            for layout in [Layout::Horizontal, Layout::Vertical128] {
                let mut expected = [0u64; 128];
                unpack_portable(input, 52, layout, &mut expected).unwrap();
                let mut output = [SENTINEL; 130];
                assert_eq!(avx2.unpack(input, 52, layout, &mut output[1..129]), Ok(832));
                assert_eq!(&output[1..129], &expected);
                assert_eq!([output[0], output[129]], [SENTINEL; 2]);
                output.fill(SENTINEL);
                for end in 0..832 {
                    assert_eq!(
                        avx2.unpack(&input[..end], 52, layout, &mut output[1..129]),
                        Err(Error::Truncated)
                    );
                }
                assert_eq!(output, [SENTINEL; 130]);
            }
        }
    }
}

#[test]
fn rejected_overflow_keeps_the_targets_partial_packed_word() {
    fn check<T: Word>() {
        let lanes = if T::BITS == 16 { 8 } else { 4 };
        let mut values = [T::default(); 128];
        values[0] = T::from_u64(0b1101);
        values[lanes] = T::from_u64(0b10);
        let mut out = [0xa5; 34];
        assert_eq!(
            pack(&values, 2, Layout::Vertical128, &mut out[1..33]),
            Err(Error::InvalidParameter)
        );
        let inserts = T::BITS != 64
            && cfg!(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little",
                not(feature = "force-scalar")
            ));
        assert_eq!(out[1], if inserts { 0b1001 } else { 0b1101 });
        assert!(out[2..33].iter().all(|&b| b == 0));
        assert_eq!([out[0], out[33]], [0xa5, 0xa5]);
    }
    check::<u16>();
    check::<u32>();
    check::<u64>();
}
