use super::*;

fn compare_all<T: Word>(input: &[u8], count: usize) {
    let sentinel = T::from_u64(0xa55aa55aa55aa55a);
    let start = T::from_u64(0xfff123456789abcd);
    let mut expected = vec![sentinel; count + 2];
    let mut actual = expected.clone();
    let baseline = |unpack: packing::Unpacker<T>, dst: &mut [T]| {
        decode_using::<T, false>(
            input,
            start,
            dst,
            unpack,
            reconstruct_scalar,
            reconstruct_bytes_scalar,
            |_, _, _, _| None,
        )
    };
    let result = baseline(packing::unpack_portable, &mut expected[1..=count]);
    assert!(expected[0] == sentinel && expected[count + 1] == sentinel);
    let mut check = |backend: &dyn Fn(&mut [T]) -> Result<usize>| {
        actual.fill(sentinel);
        assert_eq!(backend(&mut actual[1..=count]), result);
        assert!(
            actual == expected,
            "backend output differs for count={count}"
        );
    };
    check(&|out| decode(input, start, out));
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        check(&|out| baseline(packing::unpack_sse2, out));
        if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
            check(&|out| decode_ssse3(ssse3, input, start, out));
        }
        if let Some(avx2) = crate::codec::backend::Avx2::detect() {
            check(&|out| decode_avx2(avx2, input, start, out));
        }
    }
}

fn fixtures<T: Word>() {
    let mask = T::from_u64(u64::MAX).to_u64();
    for tail in 0..=128 {
        let count = 256 + tail;
        for pattern in 0..4 {
            let mut input = vec![0xa5];
            for (index, block_count) in [128, 128, tail].into_iter().enumerate() {
                if block_count == 0 {
                    continue;
                }
                let tail_shift = [T::BITS, 0, T::BITS / 2, 1][pattern];
                let shift = [0, T::BITS / 2, tail_shift][index];
                input.push(shift);
                let words: Vec<T> = (0..block_count)
                    .map(|i| {
                        T::from_u64(match pattern {
                            0 => 0,
                            1 => (i as u64).wrapping_mul(0x9e3779b97f4a7c15) & mask,
                            2 => {
                                if i % 31 == 0 {
                                    mask
                                } else {
                                    (i % 4) as u64
                                }
                            }
                            _ => {
                                if i % 2 == 0 {
                                    0x1ff
                                } else {
                                    0x3ff
                                }
                            }
                        })
                    })
                    .collect();
                let mut wire = vec![0; vp4::max_encoded_len::<T>(block_count).unwrap()];
                let len = vp4::encode_block(&words, layout(block_count), &mut wire).unwrap();
                input.extend_from_slice(&wire[..len]);
            }
            // Exact unaligned spans, block-to-block predictor carry,
            // full-width byte decoding, and all tail lengths.
            compare_all::<T>(&input[1..], count);
            if matches!(tail, 0 | 1 | 7 | 127 | 128) {
                for end in 1..input.len() {
                    compare_all::<T>(&input[1..end], count);
                }
                input.push(0xa5);
                compare_all::<T>(&input[1..], count);
                // Invalid first shift must leave every backend's output untouched.
                input[1] = T::BITS + 1;
                compare_all::<T>(&input[1..], count);
            }
        }
    }
    compare_all::<T>(&[], 0);
    compare_all::<T>(&[], 1);
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[test]
fn fpx_plain_fused_exact_allocation() {
    for width in [26, 31] {
        let mask = u32::MAX >> (32 - width);
        for shift in [0, 6, 32] {
            // The offset input ends exactly at its boxed allocation; no
            // spare Vec capacity can hide a SIMD overread from Miri.
            let mut input = vec![0xa5; 3 + usize::from(width) * 16].into_boxed_slice();
            input[1] = shift;
            input[2] = width;
            let words: Vec<u32> = (0..128u32)
                .map(|i| i.wrapping_mul(0x9e3779b9) & mask)
                .collect();
            packing::pack(&words, width, Layout::Vertical128, &mut input[3..]).unwrap();
            compare_all::<u32>(&input[1..], 128);
        }
    }
}

#[test]
fn fpx_plain_fused_widths_match_all_shifts() {
    for width in [26, 31] {
        let mask = u32::MAX >> (32 - width);
        for shift in 0..=32 {
            let mut input = vec![0xa5];
            for block in 0..2 {
                input.extend_from_slice(&[shift, width]);
                let words: Vec<u32> = (0..128u32)
                    .map(|i| i.wrapping_mul(0x9e3779b9).rotate_left(block * 7) & mask)
                    .collect();
                let begin = input.len();
                input.resize(begin + usize::from(width) * 16, 0);
                packing::pack(&words, width, Layout::Vertical128, &mut input[begin..]).unwrap();
            }
            compare_all::<u32>(&input[1..], 256);
            // Every cut covers untouched failing-block output, preceding
            // predictor carry and exact unaligned, unpadded input spans.
            for end in 1..input.len() {
                compare_all::<u32>(&input[1..end], 256);
            }
            // The same plain widths use horizontal layout in short tails.
            for tail in 1..128 {
                let mut with_tail = input.clone();
                with_tail.extend_from_slice(&[shift, width]);
                let words: Vec<u32> = (0..tail)
                    .map(|i| (i as u32).wrapping_mul(0x85ebca6b) & mask)
                    .collect();
                let begin = with_tail.len();
                with_tail.resize(begin + (tail * usize::from(width)).div_ceil(8), 0);
                packing::pack(&words, width, Layout::Horizontal, &mut with_tail[begin..]).unwrap();
                compare_all::<u32>(&with_tail[1..], 256 + tail);
            }
        }
    }
}

#[test]
fn fpx_stream_backends_match32() {
    fixtures::<u32>();
}

#[test]
fn fpx_stream_backends_match64() {
    fixtures::<u64>();
}

#[test]
fn fpx_wide52_blocks_preserve_shift_carry_and_tail() {
    let mut input = vec![0xa5];
    let mut expected = Vec::new();
    let start = 0xfff123456789abcdu64;
    let mut previous = start;
    for (block, (count, shift)) in [(128usize, 0u8), (128, 7), (128, 12), (7, 64)]
        .into_iter()
        .enumerate()
    {
        let words: Vec<u64> = (0..count)
            .map(|i| {
                (i as u64 + 1)
                    .wrapping_mul(0x9e3779b97f4a7c15)
                    .rotate_left(block as u32 * 7)
                    & (u64::MAX >> 12)
            })
            .collect();
        input.extend_from_slice(&[shift, 52]);
        let begin = input.len();
        input.resize(begin + (count * 52).div_ceil(8), 0);
        let layout = if count == 128 {
            Layout::Vertical128
        } else {
            Layout::Horizontal
        };
        packing::pack(&words, 52, layout, &mut input[begin..]).unwrap();
        for word in words {
            previous ^= if shift == 64 {
                0
            } else {
                word.reverse_bits() >> shift
            };
            expected.push(previous);
        }
    }
    let input = input.into_boxed_slice();
    let mut actual = vec![0u64; expected.len()];
    assert_eq!(decode(&input[1..], start, &mut actual), Ok(input.len() - 1));
    assert_eq!(actual, expected);
    compare_all::<u64>(&input[1..], actual.len());
}

#[test]
fn bitmap_runs_match_residual_decode_at_sparse_cutoff() {
    for width in [1u8, 7, 13, 31, 32] {
        for count in [1usize, 32, 33, 128] {
            // A preceding constant block checks carry and partial output on error.
            let mut wire = vec![0, 0, 5, 0x80, width];
            wire.resize(21, 0);
            for i in 0..count {
                let pos = 127 - i * 128 / count;
                wire[5 + pos / 8] |= 1 << (pos % 8);
            }
            let mut highs = vec![u32::MAX >> (32 - width); count];
            wire.resize(21 + (count * width as usize).div_ceil(8), 0);
            for invalid in [false, true] {
                if invalid {
                    highs[count - 1] = 0;
                }
                packing::pack(&highs, width, Layout::Horizontal, &mut wire[21..]).unwrap();
                compare_all::<u32>(&wire, 256);
                compare_all::<u32>(&wire[..wire.len() - 1], 256);
            }
        }
    }
}
