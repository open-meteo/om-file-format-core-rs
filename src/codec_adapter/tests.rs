use super::*;
use crate::array::Scratch;

#[test]
fn chunks_roundtrip_and_reject_every_truncation() {
    use OmDataType_t::*;
    for data in [
        DATA_TYPE_INT8_ARRAY,
        DATA_TYPE_UINT8_ARRAY,
        DATA_TYPE_INT16_ARRAY,
        DATA_TYPE_UINT16_ARRAY,
        DATA_TYPE_INT32_ARRAY,
        DATA_TYPE_UINT32_ARRAY,
        DATA_TYPE_INT64_ARRAY,
        DATA_TYPE_UINT64_ARRAY,
        DATA_TYPE_FLOAT_ARRAY,
        DATA_TYPE_DOUBLE_ARRAY,
    ] {
        let compression = OmCompression_t::COMPRESSION_PFOR_DELTA2D;
        let mut error = OmError_t::ERROR_OK;
        let width = crate::common::om_get_bytes_per_element(data, &mut error) as usize;
        assert_eq!(error, OmError_t::ERROR_OK);
        let mut input = Scratch::new(129 * width).unwrap();
        for (i, value) in input.as_mut_slice().chunks_exact_mut(width).enumerate() {
            value.copy_from_slice(&(i as u64).to_ne_bytes()[..width]);
        }
        check_chunk(data, compression, input.as_mut_slice(), 43);
    }
}

fn check_chunk(data: OmDataType_t, compression: OmCompression_t, input: &mut [u8], columns: usize) {
    let mut output = Scratch::new(input.len()).unwrap();
    let mut error = OmError_t::ERROR_OK;
    let width =
        crate::common::om_get_bytes_per_element_compressed(data, compression, &mut error) as usize;
    assert_eq!(error, OmError_t::ERROR_OK);
    let capacity = compressed_capacity((input.len() / width) as u64, width).unwrap();
    let mut encoded = vec![0xa5; capacity + 1];
    let original = input.to_vec();
    let encoding = Encoding::new(data, compression).unwrap();
    let mut source = encoding.chunk(input).unwrap();
    source.filter::<false>(columns, original.len() / width, 0..columns);
    let used = source.encode(&mut encoded[..capacity]).unwrap();
    assert_eq!(encoded[capacity], 0xa5);
    let dest = output.as_mut_slice();
    let mut chunk = encoding.chunk(dest).unwrap();
    assert_eq!(chunk.decode(&encoded[..used]), Ok(used));
    chunk.filter::<true>(columns, original.len() / width, 0..columns);
    assert_eq!(dest, original);
    for prefix in 0..used {
        assert!(encoding
            .chunk(dest)
            .unwrap()
            .decode(&encoded[..prefix])
            .is_err());
    }
}

#[test]
fn scratch_requires_aligned_whole_words() {
    let mut storage = Scratch::new(32).unwrap();
    let raw = storage.as_mut_slice();
    for (data, width) in [
        (OmDataType_t::DATA_TYPE_UINT16_ARRAY, 2),
        (OmDataType_t::DATA_TYPE_UINT32_ARRAY, 4),
        (OmDataType_t::DATA_TYPE_UINT64_ARRAY, 8),
    ] {
        let mode = OmCompression_t::COMPRESSION_PFOR_DELTA2D;
        let encoding = Encoding::new(data, mode).unwrap();
        assert!(encoding.chunk(&mut raw[..width]).is_ok());
        for range in [1..1 + width, 0..width - 1] {
            assert!(matches!(
                encoding.chunk(&mut raw[range]),
                Err(OmError_t::ERROR_INVALID_PARAMETER)
            ));
        }
    }
}

#[test]
fn fpx_bit_patterns_and_exact_prefixes() {
    for data in [
        OmDataType_t::DATA_TYPE_FLOAT_ARRAY,
        OmDataType_t::DATA_TYPE_DOUBLE_ARRAY,
    ] {
        let words = [0u64, u64::MAX, 0x8000000080000000, 0x7ff800017fc00001];
        let mut input = Scratch::new(32).unwrap();
        let bytes = input.as_mut_slice();
        bytes.copy_from_slice(words.map(u64::to_ne_bytes).as_flattened());
        check_chunk(data, OmCompression_t::COMPRESSION_FPX_XOR2D, bytes, 2);
    }
}

#[test]
fn large_full_width_stream_uses_independent_capacity() {
    let count = 1usize << 20;
    let mut seed = 0x12345678u32;
    let mut input: Vec<u8> = (0..count)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect();
    let capacity = compressed_capacity(count as u64, 1).unwrap();
    let mut encoded = vec![0u8; capacity];
    let data = OmDataType_t::DATA_TYPE_UINT8_ARRAY;
    let compression = OmCompression_t::COMPRESSION_PFOR_DELTA2D;
    let encoding = Encoding::new(data, compression).unwrap();
    let used = encoding
        .chunk(&mut input)
        .unwrap()
        .encode(&mut encoded)
        .unwrap();
    assert!(used > count + 32 + count.div_ceil(256));
    let mut output = vec![0; count];
    assert_eq!(
        encoding
            .chunk(&mut output)
            .unwrap()
            .decode(&encoded[..used]),
        Ok(used)
    );
    assert_eq!(input, output);
    assert!(compressed_capacity(isize::MAX as u64, 1).is_err());
}

#[test]
fn compressed_width_and_errors_for_every_om_pair() {
    use crate::common::om_get_bytes_per_element_compressed;
    use OmCompression_t::*;
    use OmDataType_t::*;
    use OmError_t::*;
    for raw in 0..=22 {
        let data = OmDataType_t::try_from(raw).unwrap();
        let source = match raw {
            12 | 13 => 1,
            14 | 15 => 2,
            16 | 17 | 20 => 4,
            18 | 19 | 21 => 8,
            _ => 0,
        };
        for mode in 0..=4 {
            let compression = OmCompression_t::try_from(mode).unwrap();
            let (width, expected) = match (compression, data) {
                (_, _) if source == 0 => (0, ERROR_INVALID_DATA_TYPE),
                (COMPRESSION_NONE, _) => (source, ERROR_INVALID_COMPRESSION_TYPE),
                (COMPRESSION_PFOR_DELTA2D, _)
                | (COMPRESSION_FPX_XOR2D, DATA_TYPE_FLOAT_ARRAY | DATA_TYPE_DOUBLE_ARRAY) => {
                    (source, ERROR_OK)
                }
                (
                    COMPRESSION_PFOR_DELTA2D_INT16 | COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC,
                    DATA_TYPE_FLOAT_ARRAY,
                ) => (2, ERROR_OK),
                _ => (source, ERROR_INVALID_DATA_TYPE),
            };
            let mut error = ERROR_OK;
            let actual = om_get_bytes_per_element_compressed(data, compression, &mut error);
            assert_eq!(
                (actual, error),
                (width, expected),
                "{data:?} {compression:?}"
            );
            if expected == ERROR_OK {
                // Successful queries leave a preexisting error untouched.
                error = ERROR_INVALID_PARAMETER;
                assert_eq!(
                    om_get_bytes_per_element_compressed(data, compression, &mut error),
                    width
                );
                assert_eq!(error, ERROR_INVALID_PARAMETER);
            }
        }
    }
}

#[test]
fn quantized_rows_use_matching_types_and_initialize_output() {
    use core::mem::MaybeUninit;
    use OmCompression_t::*;
    use OmDataType_t::*;
    let axis = |n| {
        [crate::array::Axis {
            dimension: n,
            chunk: n,
            count: n,
            cube_dimension: n,
            offset: 0,
            cube_offset: 0,
        }]
    };
    let axes = axis(4);
    let region = crate::array::Region::read(&axes[..], 0, false);
    let source = [0.0f32, 9.0, 99.0, f32::NAN];
    for compression in [
        COMPRESSION_PFOR_DELTA2D_INT16,
        COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC,
        COMPRESSION_PFOR_DELTA2D,
    ] {
        let encoding = Encoding::new(DATA_TYPE_FLOAT_ARRAY, compression).unwrap();
        let mut storage = Scratch::new(16).unwrap();
        let scratch = storage.as_mut_slice();
        let mut output = [MaybeUninit::<f32>::uninit(); 4];
        // SAFETY: four f32 elements, aligned scratch for four i16 or i32
        // words and a separate output initialized by decode_runs.
        let actual = unsafe {
            encoding.encode_runs(
                &region,
                2.,
                3.,
                source.as_ptr().cast(),
                scratch.as_mut_ptr().cast(),
            );
            encoding.decode_runs(
                &region,
                2.,
                3.,
                scratch.as_ptr().cast(),
                output.as_mut_ptr().cast(),
            );
            output.map(|v| v.assume_init())
        };
        if compression == COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC {
            assert_eq!(
                scratch[..8],
                [0i16, 2, 4, i16::MAX].map(i16::to_ne_bytes).as_flattened()[..]
            );
            // powf is platform-dependent. Miri also perturbs its last bits.
            for (&got, &input) in actual[..3].iter().zip(&source) {
                assert!((got - input).abs() <= 8. * f32::EPSILON * (input + 1.));
            }
        } else {
            if compression == COMPRESSION_PFOR_DELTA2D_INT16 {
                assert_eq!(
                    scratch[..8],
                    [6i16, 24, 204, i16::MAX]
                        .map(i16::to_ne_bytes)
                        .as_flattened()[..]
                );
            } else {
                assert_eq!(
                    scratch,
                    [6i32, 24, 204, i32::MAX]
                        .map(i32::to_ne_bytes)
                        .as_flattened()
                );
            }
            assert_eq!(actual[..3], source[..3]);
        }
        assert!(actual[3].is_nan());
    }
    let encoding = Encoding::new(DATA_TYPE_DOUBLE_ARRAY, COMPRESSION_PFOR_DELTA2D).unwrap();
    let axes = axis(3);
    let region = crate::array::Region::read(&axes[..], 0, false);
    let source = [0.5f64, -4294967296.0, f64::NAN];
    let mut scratch = [0i64; 3];
    let mut output = [MaybeUninit::<f64>::uninit(); 3];
    // SAFETY: all spans have three aligned, disjoint eight-byte elements.
    let actual = unsafe {
        encoding.encode_runs(
            &region,
            2.,
            3.,
            source.as_ptr().cast(),
            scratch.as_mut_ptr().cast(),
        );
        encoding.decode_runs(
            &region,
            2.,
            3.,
            scratch.as_ptr().cast(),
            output.as_mut_ptr().cast(),
        );
        output.map(|v| v.assume_init())
    };
    assert_eq!(scratch, [7, -8589934586, i64::MAX]);
    assert_eq!(actual[..2], source[..2]);
    assert!(actual[2].is_nan());
}

#[test]
fn fpx64_filter_matches_public_xor_for_odd_and_even_shapes() {
    for (rows, width) in [(2, 1), (3, 3), (7, 17), (3, 129)] {
        let original: Vec<_> = (0..rows * width)
            .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
            .collect();
        let mut data: Vec<_> = original.iter().copied().map(f64::from_bits).collect();
        crate::delta2d::delta2d_encode_xor_double(rows, width, &mut data);
        let mut bits = original.clone();
        Chunk::Fpx64(&mut bits).filter::<false>(width, rows * width, 0..width);
        assert!(bits.iter().zip(data).all(|(&b, x)| b == x.to_bits()));
        Chunk::Fpx64(&mut bits).filter::<true>(width, rows * width, 0..width);
        assert_eq!(bits, original);
    }
}

#[test]
fn lut_slot_capacity_covers_a_full_block() {
    assert_eq!(
        codec::vp4::max_encoded_len::<u64>(LUT_CHUNK_COUNT as usize),
        Ok(LUT_SLOT_CAPACITY)
    );
}
