use super::{decode_lut, LutSlot, LUT_SLOT_CAPACITY};
use crate::codec::{
    self, packing,
    vp4::{self, delta_cursor::Cursor},
    Error, Layout,
};
use crate::LUT_CHUNK_COUNT;

fn append(input: &mut Vec<u8>, values: &[u64], width: u8) {
    let start = input.len();
    input.resize(start + (values.len() * usize::from(width)).div_ceil(8), 0);
    packing::pack(values, width, Layout::Horizontal, &mut input[start..]).unwrap();
}

#[test]
fn every_start_and_exact_tail() {
    for n in 1usize..=64 {
        for b in 8..=12 {
            for e in 0..=4 {
                let mut input = vec![0xff; 9]; // wrap from u64::MAX
                input.push(if e == 0 { b } else { 0x80 | b });
                if e != 0 {
                    input.push(e);
                    let marks: Vec<_> = (0..n).map(|i| u64::from(i % 5 != 1)).collect();
                    append(&mut input, &marks, 1);
                    let k = marks.iter().sum::<u64>() as usize;
                    let high: Vec<_> = (0..k).map(|i| 1 + i as u64 % ((1 << e) - 1)).collect();
                    append(&mut input, &high, e);
                }
                let low: Vec<_> = (0..n)
                    .map(|i| (i as u64 * 719 + 31) & ((1 << b) - 1))
                    .collect();
                append(&mut input, &low, b);
                let mut expected = vec![0u64; n + 1];
                assert_eq!(
                    vp4::decode(
                        &input,
                        Layout::Horizontal,
                        vp4::Transform::Delta,
                        &mut expected
                    ),
                    Ok(input.len())
                );
                for start in 0..=n {
                    let mut cursor = Cursor::parse(&input, n + 1, start).unwrap().unwrap();
                    for (i, &v) in expected.iter().enumerate().skip(start) {
                        assert_eq!(cursor.advance(i), v);
                    }
                }
                assert!(matches!(
                    Cursor::parse(&input[..input.len() - 1], n + 1, 0),
                    Err(Error::Truncated)
                ));
            }
        }
    }
}

#[test]
fn reject_late_zero_before_first_offset() {
    for e in 1..=4 {
        for i in 0..63 {
            let mut input = vec![0, 0x88, e];
            let mut high = [1; 63];
            high[i] = 0;
            append(&mut input, &[1; 63], 1);
            append(&mut input, &high, e);
            append(&mut input, &[0; 63], 8);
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
            assert!(output[1..=i].iter().all(|&x| x == 256));
            assert!(output[i + 1..].iter().all(|&x| x == 0));
            input[1] = 0x89;
            input.resize(input.len() + 8, 0);
            assert!(matches!(
                Cursor::parse(&input, 64, 0),
                Err(Error::InvalidEncoding)
            ));
        }
    }
}

#[test]
fn lut_slot_matches_full_decode_on_mutations_and_truncations() {
    assert_eq!(
        codec::vp4::max_encoded_len::<u64>(LUT_CHUNK_COUNT as usize),
        Ok(LUT_SLOT_CAPACITY)
    );
    fn check(input: &[u8], count: usize) {
        let mut expected = [0; 64];
        let result = decode_lut(input, &mut expected[..count]);
        let mut slot = LutSlot::default();
        let start = count / 3;
        assert_eq!(
            slot.load(input, count, start),
            result.map(|_| expected[start])
        );
        if result.is_ok() {
            assert_eq!(slot.advance(count - 1), expected[count - 1]);
        }
    }
    // Dense bitmap with a partial last byte, followed by slot padding.
    let mut wire = [0xff; 128];
    wire[..3].copy_from_slice(&[8, 0x8a, 3]);
    wire[10] = 0x7f;
    for count in [1, 64] {
        for end in 0..=wire.len() {
            check(&wire[..end], count);
        }
        for bit in 0..wire.len() * 8 {
            wire[bit / 8] ^= 1 << (bit % 8);
            check(&wire, count);
            wire[bit / 8] ^= 1 << (bit % 8);
        }
    }
    // Switch between the cursor and ordinary decoding on the same walk.
    let mut slot = LutSlot::default();
    for input in [&[1, 9, 2, 0][..], &[4, 0], &[6, 8, 0]] {
        assert_eq!(slot.load(input, 2, 0), Ok(input[0].into()));
        assert_eq!(
            slot.advance(1),
            if input[0] == 1 { 3 } else { input[0].into() }
        );
    }
}
