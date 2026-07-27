mod support;

use om_file_format_core::fp;
use support::{fixture, GuardedBytes};

fn f32_corpus(len: usize) -> Vec<u32> {
    let special = [
        0.0f32.to_bits(),
        (-0.0f32).to_bits(),
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        f32::NAN.to_bits(),
        1u32,
        f32::MIN_POSITIVE.to_bits(),
        f32::MAX.to_bits(),
    ];
    (0..len)
        .map(|index| {
            special
                .get(index)
                .copied()
                .unwrap_or_else(|| ((index as f32 * 0.03125).sin() * 30.0).to_bits())
        })
        .collect()
}

fn f64_corpus(len: usize) -> Vec<u64> {
    let special = [
        0.0f64.to_bits(),
        (-0.0f64).to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        f64::NAN.to_bits(),
        1u64,
        f64::MIN_POSITIVE.to_bits(),
        f64::MAX.to_bits(),
    ];
    (0..len)
        .map(|index| {
            special
                .get(index)
                .copied()
                .unwrap_or_else(|| ((index as f64 * 0.03125).sin() * 30.0).to_bits())
        })
        .collect()
}

#[test]
fn fpx_preserves_bits_at_every_block_boundary_with_unaligned_streams() {
    for len in [1usize, 2, 7, 8, 127, 128, 129, 255, 256, 257, 513] {
        let input32 = f32_corpus(len);
        let mut encoded32 = GuardedBytes::unaligned(len * 5 + 1024);
        let bytes32 = unsafe { fp::fpxenc32(input32.as_ptr(), len, encoded32.as_mut_ptr(), 0) };
        let mut output32 = vec![u32::MAX; len + 2];
        let consumed32 = unsafe {
            fp::fpxdec32(
                encoded32.bytes().as_ptr(),
                len,
                output32.as_mut_ptr().add(1),
                0,
            )
        };
        assert_eq!(consumed32, bytes32);
        assert_eq!(&output32[1..1 + len], input32);
        assert_eq!((output32[0], output32[len + 1]), (u32::MAX, u32::MAX));
        encoded32.assert_guards();

        let input64 = f64_corpus(len);
        let mut encoded64 = GuardedBytes::unaligned(len * 9 + 1024);
        let bytes64 = unsafe { fp::fpxenc64(input64.as_ptr(), len, encoded64.as_mut_ptr(), 0) };
        let mut output64 = vec![u64::MAX; len + 2];
        let consumed64 = unsafe {
            fp::fpxdec64(
                encoded64.bytes().as_ptr(),
                len,
                output64.as_mut_ptr().add(1),
                0,
            )
        };
        assert_eq!(consumed64, bytes64);
        assert_eq!(&output64[1..1 + len], input64);
        assert_eq!((output64[0], output64[len + 1]), (u64::MAX, u64::MAX));
        encoded64.assert_guards();
    }
}

#[test]
fn canonical_fpx32_fixture_is_exact_and_decodes_natively() {
    let input: Vec<u32> = [0.0f32, -0.0, 1.0, 1.5, -2.0, 3.25, 3.25, 8.0]
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let (cursor, expected) = fixture("fpx32_n8");
    let mut encoded = vec![0u8; 128];
    let bytes = unsafe { fp::fpxenc32(input.as_ptr(), input.len(), encoded.as_mut_ptr(), 0) };
    assert_eq!(bytes, cursor);
    assert_eq!(&encoded[..bytes], expected);
    let mut decoded = vec![0u32; input.len()];
    let consumed = unsafe { fp::fpxdec32(expected.as_ptr(), input.len(), decoded.as_mut_ptr(), 0) };
    assert_eq!(consumed, cursor);
    assert_eq!(decoded, input);
}
