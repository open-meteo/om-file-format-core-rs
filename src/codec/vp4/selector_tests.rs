#[test]
fn bitmap_word_count_matches_individual_bits_at_every_length() {
    for len in 0..=16 {
        for seed in 0..=255u8 {
            let bitmap: Vec<u8> = (0..len).map(|i| seed.rotate_left(i as u32)).collect();
            let expected = (0..len * 8)
                .filter(|&bit| bitmap[bit / 8] & (1 << (bit % 8)) != 0)
                .count();
            assert_eq!(super::bitmap::bitmap_count(&bitmap), expected);
        }
    }
}

use super::selector::{select, Mode};
use super::{bits, bytes};
use crate::codec::Word;

// Direct mathematical scoring over the values, independent of histogram
// aggregation. Strict comparisons encode the specified preference order.
fn mathematical<T: Word>(values: &[T]) -> (Mode, u8) {
    let largest = values.iter().map(|v| bits(v.to_u64())).max().unwrap();
    if largest != 0 && values.iter().all(|v| *v == values[0]) {
        return (Mode::Equal, if largest == 63 { 64 } else { largest });
    }
    let mut selected = (Mode::Plain, largest);
    let mut best = 1 + bytes(values.len(), largest);
    for width in (0..largest).rev() {
        let mut count = 0;
        let mut upper_score = 0;
        for value in values {
            let length = bits(value.to_u64());
            if length > width {
                count += 1;
                let d = length - width;
                upper_score += 1
                    + usize::from(d >= 8)
                    + 2 * usize::from(d >= 16)
                    + 3 * usize::from(d >= 20)
                    + 4 * usize::from(d >= 26);
            }
        }
        let bitmap = 2
            + values.len().div_ceil(8)
            + bytes(count, largest - width)
            + bytes(values.len(), width);
        if bitmap < best {
            best = bitmap;
            selected = (Mode::Bitmap(largest - width), width);
        }
        let variable = 2 + bytes(values.len(), width) + count + upper_score;
        if T::BITS != 8 && variable < best {
            best = variable;
            selected = (Mode::Vbyte, width);
        }
    }
    if selected.1 == 63 {
        (Mode::Plain, 64)
    } else {
        selected
    }
}

fn check<T: Word>() {
    let mut random = 0x1234_5678_9abc_def0u64;
    for count in 1..=128 {
        for maximum in [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 19, 20, 25, 26, 31, 32, 63, 64,
        ] {
            let mut values = vec![T::default(); count];
            for (i, value) in values.iter_mut().enumerate() {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                let width = maximum.min(T::BITS);
                let mask = if width == 0 {
                    0
                } else {
                    u64::MAX >> (64 - width)
                };
                *value = T::from_u64(if i % 5 == 0 {
                    random & mask
                } else {
                    random & mask & 15
                });
            }
            assert_eq!(select(&values), mathematical(&values));
        }
        for value in [0, 1, 127, 255, 1 << 62, u64::MAX] {
            let values = vec![T::from_u64(value); count];
            assert_eq!(select(&values), mathematical(&values));
        }
    }
}

#[test]
fn cumulative_scores_preserve_mathematical_selection_and_ties() {
    check::<u8>();
    check::<u16>();
    check::<u32>();
    check::<u64>();
}

#[test]
fn narrow_histogram_matches_general_costs_at_every_density() {
    for high in (1u16..=32).chain([33, 63, 64, 65, 127, 128, 129, 254, 255, 256]) {
        let mut values = [0u16; 128];
        for i in 0..128 {
            values[i] = high;
            let expected = mathematical(&values);
            assert_eq!(select(&values), expected);
            assert_eq!(select(&values.map(u32::from)), expected);
        }
    }
}

#[test]
fn full_split_preserves_exception_order_and_bounds() {
    check_split::<u16>();
    check_split::<u32>();
    check_split::<u64>();
}

fn check_split<T: Word + core::fmt::Debug>() {
    for width in 0..T::BITS {
        let mask = (1u64 << width) - 1;
        for density in 0..=128 {
            let values: [T; 128] = core::array::from_fn(|i| {
                let bits = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                if i * 37 % 128 < density {
                    T::from_u64(bits | (1 << width))
                } else {
                    T::from_u64(bits & mask)
                }
            });
            let mut low = [T::from_u64(0xaaaa); 128];
            let mut high = [T::from_u64(0xbbbb); 128];
            let mut bitmap = [0u8; 16];
            let k = super::block_encode::split(&values, width, &mut low, &mut high, &mut bitmap);
            assert_eq!(k, density);
            assert_eq!(low, values.map(|x| T::from_u64(x.to_u64() & mask)));
            let mut ordinal = 0;
            for (i, value) in values.into_iter().enumerate() {
                let upper = value.to_u64() >> width;
                assert_eq!((bitmap[i / 8] >> (i % 8)) & 1, u8::from(upper != 0));
                if upper != 0 {
                    assert_eq!(high[ordinal].to_u64(), upper);
                    ordinal += 1;
                }
            }
            assert_eq!(ordinal, k);
            assert!(high[k..].iter().all(|&word| word.to_u64() == 0xbbbb));
        }
    }
}

#[test]
fn sparse_selection_matches_costs_across_vbyte_thresholds() {
    for high in [31, 32, 127, 128, 32767, 32768, u16::MAX] {
        let mut values = [0u16; 128];
        for i in [127, 0, 64, 63] {
            values[i] = high;
            let expected = mathematical(&values);
            assert_eq!(select(&values), expected);
            assert_eq!(select(&values.map(u32::from)), expected);
        }
    }
}

#[test]
fn u16_split_compacts_every_lane_mask_in_order() {
    for mask in 0..=255u8 {
        let values: [u16; 128] = core::array::from_fn(|i| {
            if mask & (1 << (i % 8)) != 0 {
                (i as u16 + 1) << 4
            } else {
                0
            }
        });
        let mut high = [0xffff; 128];
        let mut map = [0; 16];
        let k = super::block_encode::split(&values, 4, &mut [0; 128], &mut high, &mut map);
        assert_eq!(map, [mask; 16]);
        let expected: Vec<_> = values
            .into_iter()
            .filter(|&x| x != 0)
            .map(|x| x >> 4)
            .collect();
        assert_eq!(&high[..k], expected);
        assert!(high[k..].iter().all(|&x| x == 0xffff));
    }
}

#[test]
fn split_u32_matches_math_with_unaligned_inputs_and_scratch_canaries() {
    let mut random = 0x7654_3210u32;
    for len in 0..=128 {
        for b in 0..32u8 {
            let mut input = vec![0u32; len + 1];
            let mut expected_low = [0xbeef_beef; 128];
            let mut expected_high = [0xcafe_cafe; 128];
            let mut expected_bitmap = [0u8; 16];
            let mask = if b == 0 { 0 } else { u32::MAX >> (32 - b) };
            let mut expected_count = 0;
            for i in 0..len {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                let value = if b == 0 {
                    random | 1
                } else {
                    match i % 5 {
                        0 => 0,
                        1 => u32::MAX,
                        _ => random,
                    }
                };
                input[i + 1] = value;
                expected_low[i] = value & mask;
                if value >> b != 0 {
                    expected_high[expected_count] = value >> b;
                    expected_count += 1;
                    expected_bitmap[i / 8] |= 1 << (i % 8);
                }
            }
            let mut low = [0xbeef_beef; 130];
            let mut high = [0xcafe_cafe; 130];
            let mut bitmap = [0xffu8; 16];
            let count = super::block_encode::split(
                &input[1..len + 1],
                b,
                (&mut low[1..129]).try_into().unwrap(),
                (&mut high[1..129]).try_into().unwrap(),
                &mut bitmap,
            );
            assert_eq!(count, expected_count);
            assert_eq!(low[1..129], expected_low);
            assert_eq!(high[1..129], expected_high);
            assert_eq!(bitmap, expected_bitmap);
            assert_eq!([low[0], low[129]], [0xbeef_beef; 2]);
            assert_eq!([high[0], high[129]], [0xcafe_cafe; 2]);
        }
    }
}

#[test]
fn row_summary_and_compaction_ignore_stale_tail_lanes() {
    use super::*;
    fn check<T: Word>() {
        let input: Vec<_> = (0..=256_u64)
            .map(|i| {
                T::from_u64(match i {
                    0..=128 => i * 0x9e37_79b9,
                    129..=149 => 0,
                    _ if i % 7 == 0 => i * 99,
                    _ => i % 5,
                })
            })
            .collect();
        let mut reference = vec![0xa5; max_encoded_len::<T>(input.len()).unwrap()];
        let mut actual = reference.clone();
        for end in 128..=257 {
            for mode in [
                Transform::Plain,
                Transform::Delta,
                Transform::Delta1,
                Transform::Zigzag,
            ] {
                let input = &input[..end];
                reference.fill(0xa5);
                actual.fill(0xa5);
                let layout = Layout::Vertical128;
                let len = encode_stream(input, layout, mode, &mut reference).unwrap();
                assert_eq!(encode(input, layout, mode, &mut actual[..len]), Ok(len));
                assert_eq!(actual, reference, "end={end}, mode={mode:?}");
            }
        }
    }
    check::<u16>();
    check::<u32>();
}

#[test]
fn plain_and_delta1_match_reference_at_every_vertical_width() {
    use super::*;
    fn check<T: Word + core::fmt::Debug>() {
        let layout = Layout::Vertical128;
        for width in 0..=T::BITS {
            let top = if width == 0 { 0 } else { mask(width) };
            for mode in [Transform::Plain, Transform::Delta1] {
                // Adjacent large values avoid both exceptions and equal runs.
                let mut input: Vec<_> = (0..128)
                    .map(|i| T::from_u64(top.saturating_sub(i % 2)))
                    .collect();
                if mode == Transform::Delta1 {
                    reconstruct_scalar::<T, DELTA1>(&mut input, top);
                    input.insert(0, T::from_u64(top));
                }
                let mut reference = vec![0xa5; max_encoded_len::<T>(input.len()).unwrap()];
                let len = encode_stream(&input, layout, mode, &mut reference).unwrap();
                reference.truncate(len);
                let header = len - 1 - 16 * usize::from(width);
                assert_eq!(reference[header], width);
                let mut wire = vec![0; len];
                assert_eq!(encode(&input, layout, mode, &mut wire), Ok(len));
                assert_eq!(wire, reference, "width={width}, mode={mode:?}");
                let mut output = vec![T::default(); input.len()];
                assert_eq!(decode(&wire, layout, mode, &mut output), Ok(len));
                assert_eq!(output, input);
                assert_eq!(
                    encode(&input, layout, mode, &mut wire[..len - 1]),
                    Err(Error::InsufficientOutput)
                );
            }
        }
    }
    check::<u16>();
    check::<u32>();
}
