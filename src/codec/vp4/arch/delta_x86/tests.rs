use super::*;
use crate::codec::{backend::Avx2, integer, vp4, Error, Layout, Result};

fn put_bits(bytes: &mut [u8], index: usize, width: usize, value: u64) {
    for bit in 0..width {
        bytes[(index * width + bit) / 8] |=
            (((value >> bit) & 1) as u8) << ((index * width + bit) % 8);
    }
}

// Assemble the expected carry independently of the fused decoder.
fn check_block(
    wire: &[u8],
    residuals: &[u64],
    initial: u64,
    first_prefix: usize,
    decode: impl Fn(&[u8], &mut [u64], u64) -> Result<(usize, u64)>,
) -> Vec<u64> {
    let count = residuals.len();
    let mut expected = vec![initial];
    for &residual in residuals {
        expected.push(expected.last().unwrap().wrapping_add(residual));
    }
    for offset in 0..4 {
        let mut input = vec![0; offset + wire.len()].into_boxed_slice();
        input[offset..].copy_from_slice(wire);
        let mut output = vec![0xface; count + 2];
        assert_eq!(
            decode(&input[offset..], &mut output[1..=count], initial),
            Ok((wire.len(), expected[count]))
        );
        assert_eq!(output[1..=count], expected[1..]);
        assert_eq!([output[0], output[count + 1]], [0xface; 2]);
    }
    for end in first_prefix..wire.len() {
        assert_eq!(
            decode(&wire[..end], &mut vec![0; count], 0),
            Err(Error::Truncated)
        );
    }
    expected
}

#[test]
fn all_plain_widths_exact_tails_and_truncations() {
    let Some(avx2) = Avx2::detect() else {
        return;
    };
    for width in 1..=32usize {
        for count in 1..=128usize {
            let mut wire = vec![0; 1 + (count * width).div_ceil(8)];
            wire[0] = width as u8;
            let residuals: Vec<_> = (0..count)
                .map(|i| {
                    let residual = (i as u64).wrapping_mul(0xa51b_397f) & ((1 << width) - 1);
                    put_bits(&mut wire[1..], i, width, residual);
                    residual
                })
                .collect();
            check_block(&wire, &residuals, u64::MAX - 17, 1, |input, out, prev| {
                decode_block(avx2, input, out, prev).unwrap()
            });
        }
    }
}

fn bitmap(
    width: usize,
    upper: usize,
    count: usize,
    stride: usize,
    step: u64,
) -> (Vec<u8>, Vec<u64>) {
    let positions: Vec<_> = (0..count)
        .filter(|i| i % stride == 0 || *i == count - 1)
        .collect();
    let bitmap_len = count.div_ceil(8);
    let high_len = (positions.len() * upper).div_ceil(8);
    let low_start = 2 + bitmap_len + high_len;
    let mut wire = vec![0u8; low_start + (count * width).div_ceil(8)];
    wire[0] = 0x80 | width as u8;
    wire[1] = upper as u8;
    let mut residuals: Vec<_> = (0..count)
        .map(|i| (i as u64 * step) & ((1 << width) - 1))
        .collect();
    for (rank, &position) in positions.iter().enumerate() {
        wire[2 + position / 8] |= 1 << (position % 8);
        let value = 1 + (rank as u64 % ((1 << upper) - 1));
        put_bits(&mut wire[2 + bitmap_len..low_start], rank, upper, value);
        residuals[position] |= value << width;
    }
    for (i, &r) in residuals.iter().enumerate() {
        put_bits(&mut wire[low_start..], i, width, r & ((1 << width) - 1));
    }
    (wire, residuals)
}

#[test]
fn bitmap_delta_exact_spans_tails_and_invalid_uppers() {
    let Some(avx2) = Avx2::detect() else {
        return;
    };
    let selected =
        |input: &[u8], out: &mut [u64], prev| decode_block(avx2, input, out, prev).unwrap();
    for count in 1usize..=64 {
        let (mut wire, residuals) = bitmap(10, 3, count, 7, 317);
        check_block(&wire, &residuals, u64::MAX - 19, 2, selected);
        let mut output = vec![0; count];
        let high = 2 + count.div_ceil(8);
        wire[high] &= !7;
        assert_eq!(selected(&wire, &mut output, 0), Err(Error::InvalidEncoding));
        if count & 7 != 0 {
            wire[high - 1] |= 0x80;
            assert_eq!(selected(&wire, &mut output, 0), Err(Error::InvalidEncoding));
        }
    }
}

fn check_bitmap_case(width: usize, upper: usize, count: usize, truncate: bool) {
    let Some(avx2) = Avx2::detect() else {
        return;
    };
    let (mut wire, residuals) = bitmap(width, upper, count, 5, 91771);
    let decode = |input: &[u8], output: &mut [u64], previous| {
        bitmap_delta::<u64, 128>(avx2, input, input[0] & 63, output, previous)
    };
    let expected = check_block(
        &wire,
        &residuals,
        u64::MAX - 19,
        if truncate { 2 } else { wire.len() },
        decode,
    );
    let mut fallback = vec![0u64; count];
    assert_eq!(
        vp4::decode_block(&wire, Layout::Horizontal, &mut fallback),
        Ok(wire.len())
    );
    assert_eq!(fallback, residuals);
    let mut stream = vec![0; 10];
    let n = integer::encode_initial(expected[0], &mut stream).unwrap();
    stream.truncate(n);
    stream.extend_from_slice(&wire);
    let mut output = vec![0; count + 1];
    assert_eq!(
        vp4::decode(
            &stream,
            Layout::Horizontal,
            vp4::Transform::Delta,
            &mut output
        ),
        Ok(stream.len())
    );
    assert_eq!(output, expected);

    let bitmap_len = count.div_ceil(8);
    let valid_high = wire[2 + bitmap_len];
    wire[2 + bitmap_len] &= !((1u16 << upper) - 1) as u8;
    assert_eq!(decode(&wire, &mut fallback, 0), Err(Error::InvalidEncoding));
    wire[2 + bitmap_len] = valid_high;
    if count & 7 != 0 {
        wire[2 + bitmap_len - 1] |= 0x80;
        assert_eq!(decode(&wire, &mut fallback, 0), Err(Error::InvalidEncoding));
    }
}

#[test]
fn bitmap_all_base_and_upper_widths() {
    for width in 1..=32 {
        for upper in 1..=8 {
            for count in 1..=128 {
                check_bitmap_case(
                    width,
                    upper,
                    count,
                    matches!(count, 1 | 7 | 8 | 63 | 64 | 127 | 128),
                );
            }
        }
    }
}

#[test]
fn fused_miri_boundaries() {
    for width in 1..=32 {
        for count in [1, 7, 8, 9, 63, 64, 127, 128] {
            check_bitmap_case(width, 3, count, false);
        }
    }
}
