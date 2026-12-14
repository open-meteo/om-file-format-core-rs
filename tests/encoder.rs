use core::mem::{offset_of, MaybeUninit};
use om_file_format_core::{
    codec::{vp4, Layout},
    *,
};

#[test]
fn encoder_field_offsets() {
    let pointers = 2 * size_of::<usize>();
    assert_eq!(offset_of!(OmEncoder_t, dimension_count), pointers);
    assert_eq!(offset_of!(OmEncoder_t, data_type), pointers + 16);
}

#[test]
fn rejects_unaddressable_layout() {
    let chunks = [1u64, 1];
    for dimensions in [[u64::MAX, 2], [isize::MAX as u64, 1]] {
        let mut encoder = MaybeUninit::uninit();
        // SAFETY: all pointer inputs reference the two initialized values.
        let error = unsafe {
            om_encoder_init(
                encoder.as_mut_ptr(),
                1.0,
                0.0,
                OmCompression_t::COMPRESSION_PFOR_DELTA2D,
                OmDataType_t::DATA_TYPE_INT32_ARRAY,
                dimensions.as_ptr(),
                chunks.as_ptr(),
                2,
            )
        };
        assert_eq!(error, OmError_t::ERROR_INVALID_DIMENSIONS);
    }
}

#[test]
fn encoder_init_and_chunk_count() {
    let dims = [100u64, 200u64];
    let chks = [10u64, 20u64];
    let mut enc = MaybeUninit::uninit();
    // SAFETY: both two-element arrays outlive every encoder call.
    let err = unsafe {
        om_encoder_init(
            enc.as_mut_ptr(),
            1.0,
            0.0,
            OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16,
            OmDataType_t::DATA_TYPE_FLOAT_ARRAY,
            dims.as_ptr(),
            chks.as_ptr(),
            2,
        )
    };
    assert_eq!(err, OmError_t::ERROR_OK);
    // SAFETY: successful initialization wrote the entire state.
    let enc = unsafe { enc.assume_init() };
    assert_eq!(enc.dimension_count, 2);
    assert_eq!(enc.bytes_per_element, 4); // f32
    assert_eq!(enc.bytes_per_element_compressed, 2); // i16
                                                     // SAFETY: enc borrows the initialized dimensions/chunks above.
    let n = unsafe { om_encoder_count_chunks(&enc) };
    assert_eq!(n, 10 * 10); // (100/10) * (200/20) = 10 * 10
}

fn decode_lut(input: &[u8], output: &mut [u64]) -> codec::Result<usize> {
    vp4::decode(input, Layout::Horizontal, vp4::Transform::Delta, output)
}

fn abi_lut(values: &[u64], guard: usize) -> Vec<u8> {
    let count = values.len() as u64;
    // SAFETY: both calls borrow the initialized LUT. Output covers the
    // advertised capacity and is disjoint from the input.
    let capacity = unsafe { om_encoder_lut_buffer_size(values.as_ptr(), count) };
    assert!(capacity > 256);
    let mut wire = vec![0xa5; capacity as usize + guard];
    let used =
        unsafe { om_encoder_compress_lut(values.as_ptr(), count, wire.as_mut_ptr(), capacity) }
            as usize;
    assert_eq!(used + 256, capacity as usize);
    assert!(wire[used..].iter().all(|&b| b == 0xa5));
    wire.truncate(used);
    wire
}

#[test]
fn full_width_lut_slot_respects_reserved_bytes() {
    let values: [u64; LUT_CHUNK_COUNT as usize] =
        std::array::from_fn(|i| u64::MAX.wrapping_sub((i as u64).reverse_bits()));
    let wire = abi_lut(&values, 0);
    let mut decoded = [0; LUT_CHUNK_COUNT as usize];
    assert_eq!(decode_lut(&wire, &mut decoded), Ok(wire.len()));
    assert_eq!(decoded, values);
}

#[test]
fn lut_slots_allow_padding_and_reject_short_streams() {
    let values: Vec<u64> = (0..129).map(|i| i * i + 7).collect();
    let encoded = abi_lut(&values, 1);
    let slot = encoded.len() / 3;
    for (i, expected) in values.chunks(64).enumerate() {
        let input = &encoded[i * slot..(i + 1) * slot];
        let mut output = vec![0; expected.len()];
        let consumed = decode_lut(input, &mut output).unwrap();
        assert_eq!(output, expected);
        for prefix in 0..consumed {
            assert!(decode_lut(&input[..prefix], &mut output).is_err());
        }
    }
    let mut short = [0xa5; 255];
    assert_eq!(
        unsafe {
            om_encoder_compress_lut(
                values.as_ptr(),
                values.len() as u64,
                short.as_mut_ptr(),
                short.len() as u64,
            )
        },
        0
    );
    assert_eq!(short, [0xa5; 255]);
    assert_eq!(
        unsafe { om_encoder_lut_buffer_size(values.as_ptr(), u64::MAX) },
        0
    );
}

#[test]
fn nan_regions_cover_consecutive_whole_chunks_only() {
    use OmError_t::*;
    let dims = [3u64, 5];
    let chunks = [1u64, 2];
    let compression = OmCompression_t::COMPRESSION_PFOR_DELTA2D;
    let plan =
        array::WritePlan::new::<f32>(dims.to_vec(), chunks.to_vec(), compression, 1., 0.).unwrap();
    let mut enc = MaybeUninit::uninit();
    // SAFETY: both axes remain live, and each call has a separate output word.
    unsafe {
        assert_eq!(
            om_encoder_init(
                enc.as_mut_ptr(),
                1.,
                0.,
                compression,
                OmDataType_t::DATA_TYPE_FLOAT_ARRAY,
                dims.as_ptr(),
                chunks.as_ptr(),
                2
            ),
            ERROR_OK
        );
        let mut enc = enc.assume_init();
        for (first, shape, want) in [
            (4, [1, 3], Ok(2)),
            (0, [2, 5], Ok(6)),
            (8, [1, 1], Ok(1)),
            (0, [2, 2], Err(ERROR_INVALID_CHUNK_DIMENSIONS)),
            (0, [1, 0], Err(ERROR_INVALID_CHUNK_DIMENSIONS)),
            (0, [1, 3], Err(ERROR_INVALID_CHUNK_DIMENSIONS)),
            (9, [1, 2], Err(ERROR_INVALID_CHUNK_DIMENSIONS)),
            (u64::MAX, [1, 2], Err(ERROR_INVALID_CHUNK_DIMENSIONS)),
        ] {
            let mut n = 99;
            assert_eq!(plan.count_nan_chunks(first, &shape), want);
            assert_eq!(
                om_encoder_count_nan_chunks(&enc, shape.as_ptr(), 2, first, &mut n),
                want.err().unwrap_or(ERROR_OK)
            );
            assert_eq!(n, want.unwrap_or(99));
        }
        let mut n = 99;
        assert_eq!(
            om_encoder_count_nan_chunks(&enc, dims.as_ptr(), 1, 0, &mut n),
            ERROR_INVALID_DIMENSIONS
        );
        enc.data_type = OmDataType_t::DATA_TYPE_INT32_ARRAY as u8;
        assert_eq!(
            om_encoder_count_nan_chunks(&enc, dims.as_ptr(), 2, 0, &mut n),
            ERROR_INVALID_DATA_TYPE
        );
        assert_eq!(n, 99);
    }
    assert!(plan.lut(&[3; 10]).is_ok());
    let ints =
        array::WritePlan::new::<i32>(dims.to_vec(), chunks.to_vec(), compression, 1., 0.).unwrap();
    assert!(ints.lut(&[3; 10]).is_err());
    assert_eq!(
        ints.count_nan_chunks(0, &dims),
        Err(ERROR_INVALID_DATA_TYPE)
    );
}
