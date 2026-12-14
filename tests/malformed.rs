//! Stress bounded parsers with synthetic malformed inputs.
use om_file_format_core::codec::{fpx, integer, packing, vp4, Error, Layout, Word};

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    *state ^ (*state >> 29)
}

fn canaries<T: Word>(output: &[T], count: usize) {
    assert!(output[0] == T::from_u64(0xa5));
    assert!(output[count + 1] == T::from_u64(0xa5));
}

fn parse<T: Word>(bytes: &[u8], count: usize, width: u8, layout: Layout) {
    let mut storage = [T::from_u64(0xa5); 131];
    let result = packing::unpack(bytes, width, layout, &mut storage[1..count + 1]);
    if let Ok(consumed) = result {
        assert!(consumed <= bytes.len());
    }
    canaries(&storage, count);
    let result = vp4::decode_block(bytes, layout, &mut storage[1..count + 1]);
    if let Ok(consumed) = result {
        assert!(consumed <= bytes.len());
    }
    canaries(&storage, count);
    for transform in [
        vp4::Transform::Plain,
        vp4::Transform::Delta,
        vp4::Transform::Delta1,
        vp4::Transform::Zigzag,
    ] {
        let result = vp4::decode(bytes, layout, transform, &mut storage[1..count + 1]);
        if let Ok(consumed) = result {
            assert!(consumed <= bytes.len());
        }
        canaries(&storage, count);
    }
    for (_, consumed) in [
        integer::decode_initial::<T>(bytes),
        integer::decode_vbyte::<T>(bytes),
    ]
    .into_iter()
    .flatten()
    {
        assert!(consumed <= bytes.len());
    }
}

#[test]
fn arbitrary_headers_widths_counts_and_payloads() {
    let mut state = 42;
    let counts = [0, 1, 2, 7, 8, 31, 32, 127, 128, 129];
    let mut bytes = [0u8; 1100];
    for header in 0..=255u8 {
        for byte in &mut bytes {
            *byte = next(&mut state) as u8;
        }
        bytes[0] = header;
        bytes[1] = header;
        for &count in &counts {
            let len = (next(&mut state) as usize) % (bytes.len() + 1);
            let layout = if next(&mut state) & 1 == 0 {
                Layout::Horizontal
            } else {
                Layout::Vertical128
            };
            parse::<u8>(&bytes[..len], count, header, layout);
            parse::<u16>(&bytes[..len], count, header, layout);
            parse::<u32>(&bytes[..len], count, header, layout);
            parse::<u64>(&bytes[..len], count, header, layout);
            let mut out32 = [0xa5; 131];
            let mut out64 = [0xa5; 131];
            for consumed in [
                fpx::decode32(&bytes[..len], 123, &mut out32[1..count + 1]),
                fpx::decode64(&bytes[..len], 123, &mut out64[1..count + 1]),
            ]
            .into_iter()
            .flatten()
            {
                assert!(consumed <= len);
            }
            canaries(&out32, count);
            canaries(&out64, count);
        }
    }
}

#[test]
fn exception_position_and_width_boundaries() {
    // Two variable-byte exceptions, base width zero, upper parts 1 and 2.
    for first in 0..=255u8 {
        for second in [0, 1, 2, 126, 127, 128, 255] {
            let bytes = [0x40, 2, 1, 2, first, second];
            let mut output = [0xa5u64; 130];
            let result = vp4::decode_block(&bytes, Layout::Vertical128, &mut output[1..129]);
            if first < second && second < 128 {
                assert_eq!(result, Ok(6));
                assert_eq!(output[usize::from(first) + 1], 1);
                assert_eq!(output[usize::from(second) + 1], 2);
            } else {
                assert_eq!(result, Err(Error::InvalidEncoding));
            }
            canaries(&output, 128);
        }
    }
    for width in 0..=255u8 {
        for base in [0, 1, 7, 8, 15, 16, 31, 32, 63] {
            let mut bytes = [0xff; 32];
            bytes[0] = 0x80 | base;
            bytes[1] = width;
            bytes[2] = 1;
            parse::<u8>(&bytes, 1, width, Layout::Horizontal);
            parse::<u16>(&bytes, 1, width, Layout::Horizontal);
            parse::<u32>(&bytes, 1, width, Layout::Horizontal);
            parse::<u64>(&bytes, 1, width, Layout::Horizontal);
        }
    }
}

fn encode_short<T: Word>() {
    let mut state = 42;
    let input: Vec<T> = (0..257).map(|_| T::from_u64(next(&mut state))).collect();
    let bound = vp4::max_encoded_len::<T>(input.len()).unwrap();
    let mut encoded = vec![0; bound];
    for transform in [
        vp4::Transform::Plain,
        vp4::Transform::Delta,
        vp4::Transform::Delta1,
        vp4::Transform::Zigzag,
    ] {
        let n = vp4::encode(&input, Layout::Horizontal, transform, &mut encoded).unwrap();
        assert!(n <= bound);
        for capacity in [0, 1, 2, n / 2, n - 1, n] {
            let mut output = vec![0xa5; capacity + 2];
            let result = vp4::encode(
                &input,
                Layout::Horizontal,
                transform,
                &mut output[1..capacity + 1],
            );
            assert_eq!(
                result,
                if capacity < n {
                    Err(Error::InsufficientOutput)
                } else {
                    Ok(n)
                }
            );
            assert_eq!(output[0], 0xa5);
            assert_eq!(output[capacity + 1], 0xa5);
        }
    }
    for value in [T::from_u64(0), T::from_u64(u64::MAX)] {
        for len in 0..=9 {
            let mut output = [0xa5; 11];
            let _ = integer::encode_initial(value, &mut output[1..len + 1]);
            assert_eq!(output[0], 0xa5);
            assert_eq!(output[len + 1], 0xa5);
            let _ = integer::encode_vbyte(value, &mut output[1..len + 1]);
            assert_eq!(output[0], 0xa5);
            assert_eq!(output[len + 1], 0xa5);
        }
    }
    assert_eq!(vp4::max_encoded_len::<T>(usize::MAX), Err(Error::Overflow));
    assert_eq!(
        packing::packed_len::<T>(usize::MAX, T::BITS, Layout::Horizontal),
        Err(Error::Overflow)
    );
    assert_eq!(
        packing::packed_len::<T>(usize::MAX, 0, Layout::Horizontal),
        Ok(0)
    );
}

#[test]
fn encoder_capacity_and_size_arithmetic() {
    encode_short::<u8>();
    encode_short::<u16>();
    encode_short::<u32>();
    encode_short::<u64>();
    for n in [usize::MAX, usize::MAX / 2] {
        assert_eq!(fpx::max_encoded_len32(n), Err(Error::Overflow));
        assert_eq!(fpx::max_encoded_len64(n), Err(Error::Overflow));
    }
    let n = usize::MAX / 8;
    assert_eq!(fpx::max_encoded_len32(n), Ok(n * 5 + n.div_ceil(128)));
    assert_eq!(fpx::max_encoded_len64(n), Err(Error::Overflow));
}

#[test]
#[cfg_attr(
    all(target_family = "wasm", not(target_feature = "atomics")),
    ignore = "no thread support"
)]
fn independent_concurrent_state() {
    std::thread::scope(|scope| {
        for thread in 0..8u64 {
            scope.spawn(move || {
                let mut state = thread + 42;
                let values: Vec<u64> = (0..385).map(|_| next(&mut state)).collect();
                let mut encoded = vec![0; fpx::max_encoded_len64(values.len()).unwrap()];
                let mut output = vec![0; values.len()];
                for _ in 0..8 {
                    let n = fpx::encode64(&values, thread, &mut encoded).unwrap();
                    assert_eq!(fpx::decode64(&encoded[..n], thread, &mut output), Ok(n));
                    assert_eq!(output, values);
                    let n = vp4::encode(
                        &values,
                        Layout::Vertical128,
                        vp4::Transform::Zigzag,
                        &mut encoded,
                    )
                    .unwrap();
                    assert_eq!(
                        vp4::decode(
                            &encoded[..n],
                            Layout::Vertical128,
                            vp4::Transform::Zigzag,
                            &mut output
                        ),
                        Ok(n)
                    );
                    assert_eq!(output, values);
                }
            });
        }
    });
}

#[test]
fn miri_smoke() {
    for bytes in [
        &[][..],
        &[255][..],
        &[0x40, 2, 1, 2, 0, 127][..],
        &[0x80, 255, 1][..],
    ] {
        parse::<u8>(bytes, 1, 0, Layout::Horizontal);
        parse::<u16>(bytes, 128, 16, Layout::Vertical128);
        parse::<u32>(bytes, 129, 255, Layout::Horizontal);
        parse::<u64>(bytes, 128, 32, Layout::Vertical128);
    }
    let values: Vec<u64> = (0..129).map(|i| (i % 4) as u64).collect();
    let mut bytes = vec![0; fpx::max_encoded_len64(values.len()).unwrap()];
    let n = fpx::encode64(&values, 7, &mut bytes).unwrap();
    let mut output = vec![0; values.len()];
    assert_eq!(fpx::decode64(&bytes[..n], 7, &mut output), Ok(n));
    assert_eq!(output, values);
}

/// Small exact-allocation cases for running the dispatched kernels under Miri.
/// Native tests separately exhaust all widths, shifts and tail lengths.
#[test]
fn simd_exact_buffer_roundtrips_smoke() {
    use om_file_format_core::codec::packing;
    for count in [0, 1, 3, 4, 5, 7, 8, 9, 17, 127, 128, 129] {
        for width in 1..=31 {
            let values: Vec<u32> = (0..count)
                .map(|i| (i as u32).wrapping_mul(0x9e37_79b9) & ((1 << width) - 1))
                .collect();
            let bytes = packing::packed_len::<u32>(count, width, Layout::Horizontal).unwrap();
            let mut wire = vec![0; bytes + 1];
            assert_eq!(
                packing::pack(&values, width, Layout::Horizontal, &mut wire[1..]),
                Ok(bytes)
            );
            let mut output = vec![u32::MAX; count + 2];
            assert_eq!(
                packing::unpack(
                    &wire[1..],
                    width,
                    Layout::Horizontal,
                    &mut output[1..count + 1]
                ),
                Ok(bytes)
            );
            assert_eq!(&output[1..count + 1], values);
            assert_eq!((output[0], output[count + 1]), (u32::MAX, u32::MAX));
        }
        let lut: Vec<u64> = (0..count).map(|i| (i as u64 * 197) & 511).collect();
        let bytes = packing::packed_len::<u64>(count, 9, Layout::Horizontal).unwrap();
        let mut wire = vec![0; bytes + 1];
        assert_eq!(
            packing::pack(&lut, 9, Layout::Horizontal, &mut wire[1..]),
            Ok(bytes)
        );
        let mut output = vec![u64::MAX; count + 2];
        assert_eq!(
            packing::unpack(&wire[1..], 9, Layout::Horizontal, &mut output[1..count + 1]),
            Ok(bytes)
        );
        assert_eq!(&output[1..count + 1], lut);
        assert_eq!((output[0], output[count + 1]), (u64::MAX, u64::MAX));
        let values32: Vec<u32> = (0..count)
            .map(|i| (i as u32).wrapping_mul(0x9e37_79b9))
            .collect();
        let values64: Vec<u64> = (0..count)
            .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let mut wire = vec![
            0;
            fpx::max_encoded_len64(count)
                .unwrap()
                .max(fpx::max_encoded_len32(count).unwrap())
        ];
        let n = fpx::encode32(&values32, 17, &mut wire).unwrap();
        let exact = wire[..n].to_vec();
        let mut output32 = vec![0; count];
        assert_eq!(fpx::decode32(&exact, 17, &mut output32), Ok(n));
        assert_eq!(output32, values32);
        let n = fpx::encode64(&values64, 29, &mut wire).unwrap();
        let exact = wire[..n].to_vec();
        let mut output64 = vec![0; count];
        assert_eq!(fpx::decode64(&exact, 29, &mut output64), Ok(n));
        assert_eq!(output64, values64);
    }
}
