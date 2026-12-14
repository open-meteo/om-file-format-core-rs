//! Public decoder ABI, including geometry beyond addressable allocations.
use core::{
    mem::{offset_of, zeroed, MaybeUninit},
    ptr::{from_ref, null, null_mut},
};
use om_file_format_core::{
    codec::{vp4, Layout},
    decoder::om_decoder_size,
    *,
};

fn encode_lut(values: &[u64], out: &mut [u8]) -> usize {
    vp4::encode(values, Layout::Horizontal, vp4::Transform::Delta, out).unwrap()
}

#[repr(C)]
struct Array<const N: usize> {
    header: OmVariableArrayV3_t,
    dimensions: [u64; N],
    chunks: [u64; N],
}

const FLOAT_HEADER: OmVariableArrayV3_t = OmVariableArrayV3_t {
    data_type: OmDataType_t::DATA_TYPE_FLOAT_ARRAY as u8,
    compression_type: OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16 as u8,
    name_size: 0,
    children_count: 0,
    lut_size: 497168,
    lut_offset: 1 << 32,
    dimension_count: 3,
    scale_factor: 20.,
    add_offset: 0.,
};

#[test]
fn large_array_limits() {
    let limit = isize::MAX as u64 / 4 + 1;
    let init = |dimensions: [u64; 2], chunks: [u64; 2], count: [u64; 2], cube: Option<[u64; 2]>| {
        let variable = Array {
            header: OmVariableArrayV3_t {
                dimension_count: 2,
                lut_offset: 0,
                lut_size: (dimensions[0].div_ceil(chunks[0]) / 64 + 1) * 32,
                ..FLOAT_HEADER
            },
            dimensions,
            chunks,
        };
        // SAFETY: only initialization uses these complete records and arrays.
        unsafe {
            let mut dec = MaybeUninit::uninit();
            om_decoder_init(
                dec.as_mut_ptr(),
                from_ref(&variable).cast(),
                2,
                [0, 0].as_ptr(),
                count.as_ptr(),
                null(),
                cube.as_ref().map_or(null(), |v| v.as_ptr()),
                512,
                65536,
            )
        }
    };
    let invalid = OmError_t::ERROR_INVALID_DIMENSIONS;
    let one = [1, 1];
    let big = [limit, 1];
    assert_eq!(init(big, one, one, None), OmError_t::ERROR_OK);
    assert_eq!(init(big, one, big, None), invalid); // implicit output
    assert_eq!(init(big, one, one, Some(big)), invalid);
    assert_eq!(
        init(one, one, one, Some([1 << 63, 2])),
        OmError_t::ERROR_INVALID_CUBE_OFFSET
    );
    assert_eq!(init(big, big, one, None), invalid); // advertised scratch
    assert_eq!(init([1 << 62, 1], one, one, None), invalid); // logical bytes
    assert_eq!(init([1 << 63, 2], one, one, None), invalid); // elements
    assert_eq!(init([u64::MAX, 1], one, one, None), invalid); // LUT sentinel
}

#[test]
fn large_array_last_chunk() {
    // The final two-element chunk rounds past u64::MAX. In the
    // second case advancing the outer axis would overflow the index.
    for (dimensions, chunks, n) in [
        ([1, u64::MAX], [1, 2], 1u64 << 63),
        ([2, u64::MAX / 2], [1, 1], u64::MAX - 1),
    ] {
        let variable = Array {
            header: OmVariableArrayV3_t {
                data_type: OmDataType_t::DATA_TYPE_UINT8_ARRAY as u8,
                compression_type: OmCompression_t::COMPRESSION_PFOR_DELTA2D as u8,
                name_size: 0,
                children_count: 0,
                lut_size: (n + 1).div_ceil(64) * 32,
                lut_offset: 0,
                dimension_count: 2,
                scale_factor: 1.,
                add_offset: 0.,
            },
            dimensions,
            chunks,
        };
        let offset = dimensions.map(|d| d - 1);
        // A single unsigned value is stored as the initial value alone.
        let wire = [42u8];
        let size = wire.len();
        // SAFETY: live metadata and selection, one output byte, aligned
        // scratch for up to two bytes. The large LUT is only planned.
        unsafe {
            let mut dec = zeroed();
            assert_eq!(
                om_decoder_init(
                    &mut dec,
                    from_ref(&variable).cast(),
                    2,
                    offset.as_ptr(),
                    [1, 1].as_ptr(),
                    null(),
                    null(),
                    512,
                    65536
                ),
                OmError_t::ERROR_OK
            );
            let mut index = zeroed();
            om_decoder_init_index_read(&dec, &mut index);
            assert!(om_decoder_next_index_read(&dec, &mut index));
            assert_eq!(
                (index.indexRange.lowerBound, index.indexRange.upperBound),
                (n - 1, n)
            );
            assert_eq!(index.offset + index.count, variable.header.lut_size);
            let mut output = 0u8;
            let mut scratch = 0u64;
            assert!(om_decoder_decode_chunks(
                &dec,
                index.indexRange,
                wire.as_ptr().cast(),
                size as u64,
                core::ptr::from_mut(&mut output).cast(),
                core::ptr::from_mut(&mut scratch).cast(),
                null_mut()
            ));
            assert_eq!(output, 42);
            assert!(!om_decoder_next_index_read(&dec, &mut index));
        }
    }
}

#[test]
fn large_array_point_read() {
    let variable = Array {
        header: FLOAT_HEADER,
        dimensions: [1441, 2879, 253],
        chunks: [1, 12, 253],
    };
    // Model one slot and one chunk of chunk_1972.om with synthetic values.
    let mut wire = [0u8; 8192];
    let size = vp4::encode(
        &[40u16; 12 * 253],
        Layout::Vertical128,
        vp4::Transform::Zigzag,
        &mut wire,
    )
    .unwrap() as u64;
    let mut slot = [0u8; 92];
    let offsets: [u64; 64] = core::array::from_fn(|i| 1000 + i as u64 * size);
    encode_lut(&offsets, &mut slot);
    let mut scratch = [0u64; 12 * 253 / 2];
    let mut output = [0f32; 253];
    // SAFETY: complete V3 record, static selection, disjoint buffers sized
    // for one full chunk of scratch and exactly one output row.
    unsafe {
        let mut dec = zeroed();
        assert_eq!(
            om_decoder_init(
                &mut dec,
                from_ref(&variable).cast(),
                3,
                [720, 1440, 0].as_ptr(),
                [1, 1, 253].as_ptr(),
                null(),
                null(),
                512,
                65536
            ),
            OmError_t::ERROR_OK
        );
        assert_eq!(om_decoder_read_buffer_size(&dec), 12 * 253 * 4);
        let plan = dec.to_read_plan().unwrap();
        // The ABI reserves f32 output width. The native plan stores i16 deltas.
        assert_eq!(plan.buffer_size(), 12 * 253 * 2);
        let request = plan.index_reads().next().unwrap();
        let native_batch = request.batches(&slot).unwrap().next().unwrap().unwrap();
        assert_eq!(native_batch.bytes(), offsets[56]..offsets[56] + size);
        let mut index = zeroed();
        om_decoder_init_index_read(&dec, &mut index);
        assert!(om_decoder_next_index_read(&dec, &mut index));
        assert_eq!((index.offset, index.count), ((1 << 32) + 2701 * 92, 92));
        let mut data = zeroed();
        om_decoder_init_data_read(&mut data, &index);
        let mut error = OmError_t::ERROR_OK;
        assert!(om_decoder_next_data_read(
            &dec,
            &mut data,
            slot.as_ptr().cast(),
            92,
            &mut error
        ));
        assert_eq!((data.offset, data.count), (offsets[56], size));
        assert_eq!(
            (data.chunkIndex.lowerBound, data.chunkIndex.upperBound),
            (172920, 172921)
        );
        assert!(om_decoder_decode_chunks(
            &dec,
            data.chunkIndex,
            wire.as_ptr().cast(),
            size,
            output.as_mut_ptr().cast(),
            scratch.as_mut_ptr().cast(),
            &mut error
        ));
        assert_eq!(output, [2.; 253]);
        assert!(!om_decoder_next_data_read(
            &dec,
            &mut data,
            slot.as_ptr().cast(),
            92,
            &mut error
        ));
        assert_eq!(error, OmError_t::ERROR_OK);
        assert!(!om_decoder_next_index_read(&dec, &mut index));
    }
}

#[test]
fn read_plans_bound_allocations_without_limiting_file_offsets() {
    let limit = isize::MAX as u64;
    let mut record = [0u8; 56];
    // SAFETY: one complete V3 record, distinct output state and live
    // shape arrays. Large ranges are planned only, never dereferenced.
    unsafe {
        let mut init = |size, dims: &'static [u64; 1]| {
            om_variable_write_numeric_array(
                record.as_mut_ptr().cast(),
                0,
                0,
                null(),
                null(),
                null(),
                OmDataType_t::DATA_TYPE_UINT8_ARRAY,
                OmCompression_t::COMPRESSION_PFOR_DELTA2D,
                1.,
                0.,
                1,
                dims.as_ptr(),
                [1].as_ptr(),
                size,
                0,
            );
            let mut decoder = MaybeUninit::uninit();
            let error = om_decoder_init(
                decoder.as_mut_ptr(),
                record.as_ptr().cast(),
                1,
                [0].as_ptr(),
                dims.as_ptr(),
                null(),
                null(),
                u64::MAX,
                u64::MAX,
            );
            if error != OmError_t::ERROR_OK {
                return Err(error);
            }
            Ok(decoder.assume_init())
        };
        // 129 entries in three padded slots. A boundary chunk needs two.
        assert_eq!(
            init(3 * (limit / 2 + 1), &[128]).err(),
            Some(OmError_t::ERROR_OUT_OF_BOUND_READ)
        );
        let slot = limit / 2;
        let decoder = init(3 * slot, &[128]).unwrap();
        let mut index = zeroed();
        om_decoder_init_index_read(&decoder, &mut index);
        let mut next = 0;
        while om_decoder_next_index_read(&decoder, &mut index) {
            assert_eq!(index.indexRange.lowerBound, next);
            next = index.indexRange.upperBound;
            assert!(next > index.indexRange.lowerBound);
            assert!(index.count <= limit);
            assert_eq!(index.offset, index.indexRange.lowerBound / 64 * slot);
            assert_eq!(index.offset + index.count, (next / 64 + 1) * slot);
        }
        assert_eq!(next, 128);

        // A small actual slot suffices to describe very large data extents.
        let mut wire = [0u8; 64];
        let mut data = zeroed::<OmDecoder_dataRead_t>();
        for (ends, expected) in [
            (
                [0, limit + 1, limit + 2],
                Err(OmError_t::ERROR_OUT_OF_BOUND_READ),
            ),
            ([limit + 1, limit + 3, limit + 8], Ok((limit + 1, 7))),
            ([0, limit, limit + 1], Ok((0, limit))),
        ] {
            let n = encode_lut(&ends, &mut wire);
            let decoder = init(n as u64, &[2]).unwrap();
            om_decoder_init_index_read(&decoder, &mut index);
            assert!(om_decoder_next_index_read(&decoder, &mut index));
            om_decoder_init_data_read(&mut data, &index);
            let mut error = OmError_t::ERROR_OK;
            let mut read = || {
                if om_decoder_next_data_read(
                    &decoder,
                    &mut data,
                    wire.as_ptr().cast(),
                    n as u64,
                    &mut error,
                ) {
                    Ok((data.offset, data.count))
                } else {
                    Err(error)
                }
            };
            assert_eq!(read(), expected);
            if ends[1] == limit {
                assert_eq!(read(), Ok((limit, 1)));
            }
        }
    }
}

#[test]
fn init_rejects_v3_lut_that_cannot_hold_its_slots() {
    // Aligned metadata with 129 LUT entries, requiring three equal slots.
    let offsets = [2u64];
    let counts = [1u64];
    for (size, offset) in [(0, u64::MAX), (1, 0), (2, 0), (4, 0)] {
        let variable = Array {
            header: OmVariableArrayV3_t {
                data_type: OmDataType_t::DATA_TYPE_INT32_ARRAY as u8,
                compression_type: OmCompression_t::COMPRESSION_PFOR_DELTA2D as u8,
                lut_size: size,
                lut_offset: offset,
                dimension_count: 1,
                ..FLOAT_HEADER
            },
            dimensions: [128],
            chunks: [1],
        };
        let mut decoder = MaybeUninit::uninit();
        // SAFETY: the record and both one-element axes are live through init.
        let error = unsafe {
            om_decoder_init(
                decoder.as_mut_ptr(),
                from_ref(&variable).cast(),
                1,
                offsets.as_ptr(),
                counts.as_ptr(),
                null(),
                null(),
                512,
                65536,
            )
        };
        assert_ne!(
            error,
            OmError_t::ERROR_OK,
            "LUT size={size}, offset={offset}"
        );
    }
}

#[test]
fn legacy_lut_bounds_and_relative_offsets() {
    let metadata = OmHeaderV1_t {
        magic_number1: b'O',
        magic_number2: b'M',
        version: 1,
        compression_type: 0,
        scale_factor: 1.0,
        dim0: 1,
        dim1: 3,
        chunk0: 1,
        chunk1: 1,
    };
    let offsets = [0, 1];
    let counts = [1, 1];
    // SAFETY: all metadata, request arrays and index buffers remain live;
    // only the values stored in the index are invalid, not its memory span.
    unsafe {
        let mut decoder = zeroed::<OmDecoder_t>();
        assert_eq!(
            om_decoder_init(
                &mut decoder,
                (&metadata as *const OmHeaderV1_t).cast(),
                2,
                offsets.as_ptr(),
                counts.as_ptr(),
                null(),
                null(),
                512,
                65536
            ),
            OmError_t::ERROR_OK
        );
        let mut index = zeroed::<OmDecoder_indexRead_t>();
        om_decoder_init_index_read(&decoder, &mut index);
        assert!(om_decoder_next_index_read(&decoder, &mut index));
        // Reading chunk one needs its predecessor's end and its own.
        // The data origin is the 40-byte header plus three u64 ends.
        let mut lut = [0u8; 17];
        lut[1..9].copy_from_slice(&7u64.to_le_bytes());
        lut[9..].copy_from_slice(&12u64.to_le_bytes());
        for len in 0..=16 {
            let mut data = zeroed();
            om_decoder_init_data_read(&mut data, &index);
            let mut error = OmError_t::ERROR_OK;
            let ok = om_decoder_next_data_read(
                &decoder,
                &mut data,
                lut[1..].as_ptr().cast(),
                len,
                &mut error,
            );
            if len == 16 {
                assert!(ok);
                assert_eq!((data.offset, data.count), (71, 5));
                assert_eq!(error, OmError_t::ERROR_OK);
            } else {
                assert!(!ok);
                assert_eq!(error, OmError_t::ERROR_OUT_OF_BOUND_READ);
            }
        }
        for entries in [[u64::MAX - 8, u64::MAX], [1, u64::MAX]] {
            let mut data = zeroed::<OmDecoder_dataRead_t>();
            om_decoder_init_data_read(&mut data, &index);
            let mut error = OmError_t::ERROR_OK;
            assert!(!om_decoder_next_data_read(
                &decoder,
                &mut data,
                entries.as_ptr().cast(),
                16,
                &mut error
            ));
            assert_eq!(error, OmError_t::ERROR_OUT_OF_BOUND_READ);
        }
    }
}

#[test]
fn decoder_layout() {
    assert_eq!(om_decoder_size(), size_of::<OmDecoder_t>());
    assert_eq!(offset_of!(OmDecoder_t, dimensions), 48);
    assert_eq!(
        offset_of!(OmDecoder_t, scale_factor),
        48 + 6 * size_of::<usize>()
    );
    assert_eq!(offset_of!(OmDecoder_indexRead_t, nextChunk), 48);
}

#[test]
fn init_and_traversal_accept_unaligned_metadata_and_check_dimensions() {
    let mut storage = vec![0xff];
    storage.extend(b"OM\x01\x00");
    storage.extend(1.0f32.to_le_bytes());
    for value in [100u64, 200, 10, 20] {
        storage.extend(value.to_le_bytes());
    }
    let mut decoder = unsafe { zeroed::<OmDecoder_t>() };
    let offsets = [0u64; 3];
    let counts = [100u64, 200, 1];
    // SAFETY: metadata has its full 40 bytes at a deliberately unaligned
    // address. Request arrays remain alive through traversal.
    unsafe {
        let metadata = storage.as_ptr().add(1).cast();
        assert_eq!(
            om_decoder_init(
                &mut decoder,
                metadata,
                3,
                offsets.as_ptr(),
                counts.as_ptr(),
                null(),
                null(),
                512,
                65536
            ),
            OmError_t::ERROR_INVALID_DIMENSIONS
        );
        assert_eq!(
            om_decoder_init(
                &mut decoder,
                metadata,
                2,
                offsets.as_ptr(),
                counts.as_ptr(),
                null(),
                null(),
                512,
                65536
            ),
            OmError_t::ERROR_OK
        );
        assert_eq!(decoder.number_of_chunks, 100);
        assert_eq!(om_decoder_read_buffer_size(&decoder), 10 * 20 * 4);
        let mut index = zeroed::<OmDecoder_indexRead_t>();
        om_decoder_init_index_read(&decoder, &mut index);
        assert!(om_decoder_next_index_read(&decoder, &mut index));
    }
}

#[test]
fn decode_rejects_invalid_stored_enum_values() {
    for (data_type, compression, expected) in [
        (
            u8::MAX,
            OmCompression_t::COMPRESSION_NONE as u8,
            OmError_t::ERROR_INVALID_DATA_TYPE,
        ),
        (
            OmDataType_t::DATA_TYPE_FLOAT_ARRAY as u8,
            u8::MAX,
            OmError_t::ERROR_INVALID_COMPRESSION_TYPE,
        ),
    ] {
        // SAFETY: zero is valid for the raw state. Invalid tags must be
        // rejected before the empty range can access any buffer.
        let mut error = OmError_t::ERROR_OK;
        let ok = unsafe {
            let mut decoder: OmDecoder_t = zeroed();
            decoder.data_type = data_type;
            decoder.compression = compression;
            om_decoder_decode_chunks(
                &decoder,
                OmRange_t {
                    lowerBound: 0,
                    upperBound: 0,
                },
                null(),
                0,
                null_mut(),
                null_mut(),
                &mut error,
            )
        };
        assert!(!ok);
        assert_eq!(error, expected);
    }
}

#[test]
fn truncated_stream_inside_a_complete_span_is_a_size_mismatch() {
    use OmError_t::*;
    let record = Array {
        header: OmVariableArrayV3_t {
            dimension_count: 1,
            lut_size: 1,
            ..FLOAT_HEADER
        },
        dimensions: [3],
        chunks: [3],
    };
    let var = from_ref(&record).cast();
    let origin = [0u64];
    let size = [3u64];
    // SAFETY: the complete record and selection outlive the decoder. The
    // one-byte stream is bounded, and scratch covers three stored shorts.
    unsafe {
        let mut dec = zeroed();
        assert_eq!(
            om_decoder_init(
                &mut dec,
                var,
                1,
                origin.as_ptr(),
                size.as_ptr(),
                null(),
                null(),
                512,
                65536
            ),
            ERROR_OK
        );
        let mut index = zeroed();
        om_decoder_init_index_read(&dec, &mut index);
        assert!(om_decoder_next_index_read(&dec, &mut index));
        let mut batch = zeroed();
        om_decoder_init_data_read(&mut batch, &index);
        let data = [0u8];
        let ptr = data.as_ptr().cast();
        let mut error = ERROR_OK;
        assert!(!om_decoder_next_data_read(
            &dec, &mut batch, ptr, 1, &mut error
        ));
        assert_eq!(error, ERROR_DEFLATED_SIZE_MISMATCH);
        assert_eq!(
            om_variable_decode_chunk_index(var, ptr, 1, [0u64; 2].as_mut_ptr(), 2),
            ERROR_DEFLATED_SIZE_MISMATCH
        );
        let mut out = [42f32; 3];
        error = ERROR_OK;
        assert!(!om_decoder_decode_chunks(
            &dec,
            OmRange_t {
                lowerBound: 0,
                upperBound: 1
            },
            ptr,
            1,
            out.as_mut_ptr().cast(),
            [0u64; 2].as_mut_ptr().cast(),
            &mut error
        ));
        assert_eq!(error, ERROR_DEFLATED_SIZE_MISMATCH);
        assert_eq!(out, [42.; 3]);
    }
}
