use om_file_format_core::codec::{integer, packing, vp4, Error, Layout};

fn append(input: &mut Vec<u8>, values: &[u64], width: u8) {
    let start = input.len();
    input.resize(start + (values.len() * usize::from(width)).div_ceil(8), 0);
    packing::pack(values, width, Layout::Horizontal, &mut input[start..]).unwrap();
}

#[test]
fn bitmap_deltas_match_unfused_reconstruction_on_exact_tails() {
    for n in 1usize..=64 {
        for b in 8..=12 {
            for e in 1..=4 {
                let mut input = vec![0xff; 9]; // wrap from u64::MAX
                input.extend([0x80 | b, e]);
                let marks: Vec<_> = (0..n).map(|i| u64::from(i % 5 != 1)).collect();
                append(&mut input, &marks, 1);
                let k = marks.iter().sum::<u64>() as usize;
                let high: Vec<_> = (0..k).map(|i| 1 + i as u64 % ((1 << e) - 1)).collect();
                append(&mut input, &high, e);
                let low: Vec<_> = (0..n)
                    .map(|i| (i as u64 * 719 + 31) & ((1 << b) - 1))
                    .collect();
                append(&mut input, &low, b);
                assert_eq!(check(&input, n + 1), Ok(input.len()));
                assert_eq!(
                    check(&input[..input.len() - 1], n + 1),
                    Err(Error::Truncated)
                );
            }
        }
    }
}

// Decode one block without the fused delta kernels.
fn unfused(input: &[u8], expected: &mut [u64]) -> Result<usize, Error> {
    let (mut value, start) = integer::decode_initial::<u64>(input)?;
    expected[0] = value;
    if expected.len() == 1 {
        return Ok(start);
    }
    let deltas = &mut expected[1..];
    let used = vp4::decode_block(&input[start..], Layout::Horizontal, deltas)?;
    for delta in deltas {
        value = value.wrapping_add(*delta);
        *delta = value;
    }
    Ok(start + used)
}

fn check(input: &[u8], count: usize) -> Result<usize, Error> {
    let mut expected = [0u64; 65];
    let mut output = [0u64; 65];
    let result = vp4::decode(
        input,
        Layout::Horizontal,
        vp4::Transform::Delta,
        &mut output[..count],
    );
    assert_eq!(result, unfused(input, &mut expected[..count]));
    if result.is_ok() {
        assert_eq!(output, expected);
    }
    result
}

#[test]
fn invalid_bitmap_delta_preserves_partial_output() {
    for b in [8, 9] {
        for e in 1..=4 {
            for i in 0..63 {
                let mut input = vec![0, 0x80 | b, e];
                let mut high = [1; 63];
                high[i] = 0;
                append(&mut input, &[1; 63], 1);
                append(&mut input, &high, e);
                append(&mut input, &[0; 63], b);
                let mut output = [u64::MAX; 64];
                assert_eq!(
                    vp4::decode(
                        &input,
                        Layout::Horizontal,
                        vp4::Transform::Delta,
                        &mut output
                    ),
                    Err(Error::InvalidEncoding)
                );
                if b == 8 {
                    assert!(output[1..=i].iter().all(|&x| x == 256));
                    assert!(output[i + 1..].iter().all(|&x| x == 0));
                }
            }
        }
    }
}

#[test]
fn padded_slots_match_block_decode_on_mutations_and_truncations() {
    for width in [8, 10] {
        // Dense bitmap with a partial last byte, followed by slot padding.
        let mut wire = [0xff; 128];
        wire[..3].copy_from_slice(&[8, 0x80 | width, 3]);
        wire[10] = 0x7f;
        for count in [1, 64] {
            for end in 0..=wire.len() {
                let _ = check(&wire[..end], count);
            }
            for bit in 0..wire.len() * 8 {
                wire[bit / 8] ^= 1 << (bit % 8);
                let _ = check(&wire, count);
                wire[bit / 8] ^= 1 << (bit % 8);
            }
        }
    }
}
