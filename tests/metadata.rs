use om_file_format_core::format::{FileRange, Value, VariableRecord};
use om_file_format_core::{format::VariableView, OmDataType_t::*, *};
use std::ptr::{null, null_mut};

#[test]
fn variable_writers_ignore_null_destinations() {
    // SAFETY: null destinations are ignored. Both axes have one valid entry.
    unsafe {
        om_variable_write_scalar(
            null_mut(),
            0,
            0,
            null(),
            null(),
            null(),
            DATA_TYPE_NONE,
            null(),
            0,
        );
        om_variable_write_numeric_array(
            null_mut(),
            0,
            0,
            null(),
            null(),
            null(),
            DATA_TYPE_FLOAT_ARRAY,
            OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16,
            1.0,
            0.0,
            1,
            &1,
            &1,
            0,
            0,
        );
    }
}

#[test]
fn unaligned_scalar_records_preserve_bytes_and_lengths() {
    let bytes = [0x55u8, 0x80, 0x7f, 0xc0, 0x7f, 0xff, 0xff, 0xf8, 0xff];
    for (kind, width) in [
        (DATA_TYPE_NONE, 0),
        (DATA_TYPE_INT8, 1),
        (DATA_TYPE_UINT8, 1),
        (DATA_TYPE_INT16, 2),
        (DATA_TYPE_UINT16, 2),
        (DATA_TYPE_INT32, 4),
        (DATA_TYPE_UINT32, 4),
        (DATA_TYPE_FLOAT, 4),
        (DATA_TYPE_INT64, 8),
        (DATA_TYPE_UINT64, 8),
        (DATA_TYPE_DOUBLE, 8),
        (DATA_TYPE_STRING, 0),
        (DATA_TYPE_STRING, 7),
    ] {
        // SAFETY: one child, disjoint byte buffers and a complete record
        // between two canaries. Returned pointers borrow the live record.
        unsafe {
            let n = om_variable_write_scalar_size(1, 1, kind, width as u64);
            assert_eq!(n, 25 + width + if kind == DATA_TYPE_STRING { 8 } else { 0 });
            let mut buf = vec![0xa5; n + 2];
            let ptr = buf[1..].as_mut_ptr().cast();
            let input = &bytes[1..1 + width];
            om_variable_write_scalar(
                ptr,
                1,
                1,
                &42,
                &8,
                b"x".as_ptr().cast(),
                kind,
                input.as_ptr().cast(),
                width,
            );
            let native = VariableRecord {
                name: b"x",
                children: &[FileRange::new(42, 8)],
                value: Value::Scalar {
                    data_type: kind,
                    bytes: input,
                },
            };
            let mut expected = vec![0xa5; n + 2];
            assert!(native.encode(&mut expected[..n - 1]).is_err());
            assert_eq!(native.encode(&mut expected[1..]).unwrap(), n);
            assert_eq!(expected, buf);
            let mut name_len = 0;
            let name = om_variable_get_name(ptr, &mut name_len);
            assert_eq!(name_len, 1);
            assert_eq!(name.cast::<u8>(), ptr.cast::<u8>().add(n - 1).cast_const());
            let view = VariableView::parse(&buf[1..=n]).unwrap();
            assert_eq!(view.name(), b"x");
            assert_eq!(view.child_offsets().get(0), Some(42));
            assert_eq!(view.scalar(), Some(input));
            let (mut offset, mut size) = (0, 0);
            assert!(om_variable_get_children(ptr, 0, 1, &mut offset, &mut size));
            assert_eq!((offset, size), (42, 8));
            assert!(om_variable_get_children(ptr, 1, 0, &mut offset, &mut size));
            assert!(!om_variable_get_children(
                ptr,
                u32::MAX,
                1,
                &mut offset,
                &mut size
            ));
            assert_eq!((offset, size), (42, 8));
            assert_eq!((buf[0], buf[n + 1]), (0xa5, 0xa5));
            if kind != DATA_TYPE_NONE {
                let mut value = null_mut();
                let mut len = 0;
                assert_eq!(
                    om_variable_get_scalar(ptr, &mut value, &mut len),
                    OmError_t::ERROR_OK
                );
                assert_eq!(len, width as u64);
                assert_eq!(std::slice::from_raw_parts(value.cast::<u8>(), width), input);
            }
        }
    }
}

#[test]
fn impossible_record_sizes_fail_before_writing() {
    // SAFETY: unaddressable sizes must return before dereferencing inputs.
    unsafe {
        for n in [u64::MAX, isize::MAX as u64, 1 << 60] {
            assert_eq!(om_variable_write_numeric_array_size(4, 2, n), 0);
        }
        assert_eq!(
            om_variable_write_scalar_size(1, 0, DATA_TYPE_STRING, u64::MAX),
            0
        );
        let mut dest = [0x55u8; 64];
        om_variable_write_scalar(
            dest.as_mut_ptr().cast(),
            0,
            0,
            null(),
            null(),
            null(),
            DATA_TYPE_STRING,
            null(),
            usize::MAX,
        );
        assert_eq!(dest, [0x55; 64]);
    }
}

#[test]
fn scalar_getter_rejects_null_arguments_before_access() {
    let record = [
        DATA_TYPE_UINT8 as u8,
        OmCompression_t::COMPRESSION_NONE as u8,
        0,
        0,
        0,
        0,
        0,
        0,
        42,
    ];
    let ptr = record.as_ptr().cast();
    let mut size = 7;
    let mut value = null_mut();
    // SAFETY: non-null arguments are valid and disjoint. Null arguments
    // must be rejected before reading the record or changing either output.
    unsafe {
        let invalid = OmError_t::ERROR_INVALID_PARAMETER;
        assert_eq!(
            om_variable_get_scalar(null(), &mut value, &mut size),
            invalid
        );
        assert_eq!(om_variable_get_scalar(ptr, null_mut(), &mut size), invalid);
        assert_eq!(om_variable_get_scalar(ptr, &mut value, null_mut()), invalid);
    }
    assert!(value.is_null());
    assert_eq!(size, 7);
}

#[test]
fn child_subrange_in_unaligned_array_record() {
    let offsets = [13, 111, 259];
    let sizes = [11, 25, 49];
    // SAFETY: the record has exactly the queried space after a leading
    // byte. All arrays stay live and the output spans have two elements.
    unsafe {
        let n = om_variable_write_numeric_array_size(0, 3, 2);
        let mut raw = vec![0; n + 1];
        let record = raw[1..].as_mut_ptr().cast();
        om_variable_write_numeric_array(
            record,
            0,
            3,
            offsets.as_ptr(),
            sizes.as_ptr(),
            null(),
            DATA_TYPE_UINT16_ARRAY,
            OmCompression_t::COMPRESSION_PFOR_DELTA2D,
            1.,
            0.,
            2,
            [9, 17].as_ptr(),
            [4, 8].as_ptr(),
            32,
            1000,
        );
        let children = std::array::from_fn::<_, 3, _>(|i| FileRange::new(offsets[i], sizes[i]));
        let native = VariableRecord {
            name: b"",
            children: &children,
            value: Value::Array {
                data_type: DATA_TYPE_UINT16_ARRAY,
                compression: OmCompression_t::COMPRESSION_PFOR_DELTA2D,
                scale_factor: 1.,
                add_offset: 0.,
                dimensions: &[9, 17],
                chunks: &[4, 8],
                lut: FileRange::new(1000, 32),
            },
        };
        let mut expected = vec![0; native.encoded_len().unwrap()];
        assert_eq!(native.encode(&mut expected).unwrap(), n);
        assert_eq!(expected, raw[1..]);
        let view = VariableView::parse(&raw[1..]).unwrap();
        assert!(view.dimensions().iter().eq([9, 17]));
        assert!(view.chunks().iter().eq([4, 8]));
        assert_eq!(om_variable_get_dimensions_count(record), 2);
        let dimensions = om_variable_get_dimensions(record);
        let chunks = om_variable_get_chunks(record);
        for (i, (dimension, chunk)) in view
            .dimensions()
            .iter()
            .zip(view.chunks().iter())
            .enumerate()
        {
            assert_eq!(dimensions.add(i).read_unaligned(), dimension);
            assert_eq!(chunks.add(i).read_unaligned(), chunk);
        }
        let mut name_len = u16::MAX;
        let name = om_variable_get_name(record, &mut name_len);
        assert_eq!(name_len, 0);
        assert_eq!(name.cast::<u8>(), record.cast::<u8>().add(n).cast_const());
        let mut actual_offsets = [0; 2];
        let mut actual_sizes = [0; 2];
        assert!(om_variable_get_children(
            record,
            1,
            2,
            actual_offsets.as_mut_ptr(),
            actual_sizes.as_mut_ptr()
        ));
        assert_eq!(actual_offsets, offsets[1..]);
        assert_eq!(actual_sizes, sizes[1..]);
    }
}

#[test]
fn invalid_native_records_leave_output_untouched() {
    let mut out = [0x5a; 100];
    for value in [
        Value::Scalar {
            data_type: DATA_TYPE_FLOAT,
            bytes: &[0; 3],
        },
        Value::Array {
            data_type: DATA_TYPE_UINT16_ARRAY,
            compression: OmCompression_t::COMPRESSION_PFOR_DELTA2D,
            scale_factor: 1.,
            add_offset: 0.,
            dimensions: &[3],
            chunks: &[4],
            lut: FileRange::new(100, 32),
        },
    ] {
        let record = VariableRecord {
            name: b"a",
            children: &[],
            value,
        };
        assert!(record.encode(&mut out).is_err());
    }
    let record = VariableRecord {
        name: b"group",
        children: &[FileRange::new(u64::MAX, 1)],
        value: Value::Scalar {
            data_type: DATA_TYPE_NONE,
            bytes: &[],
        },
    };
    assert!(record.encode(&mut out).is_err());
    assert_eq!(out, [0x5a; 100]);
    let range = FileRange::new(0x100000000, 888);
    let trailer = range.trailer();
    for len in 0..trailer.len() {
        assert!(FileRange::from_trailer(&trailer[..len]).is_err());
    }
    assert_eq!(FileRange::from_trailer(&trailer).unwrap(), range);
}

#[test]
fn header_sizes_magic_and_null() {
    use OmHeaderType_t::*;
    let mut header = [0u8; 3];
    assert_eq!(om_header_size(), 40);
    assert_eq!(om_header_write_size(), header.len());
    // SAFETY: the buffer covers the exact header. Null is rejected before access.
    unsafe {
        assert!(om_header_type(null()) == OM_HEADER_INVALID);
        assert!(om_header_type(header.as_ptr().cast()) == OM_HEADER_INVALID);
        om_header_write(header.as_mut_ptr().cast());
        assert_eq!(&header, b"OM\x03");
        assert!(om_header_type(header.as_ptr().cast()) == OM_HEADER_READ_TRAILER);
    }
}

#[test]
fn trailer_roundtrip_and_errors() {
    let mut bytes = [0u8; 24];
    let (offset, size) = (0x1234_5678_9abc_def0, 0x4096);
    let (mut pos, mut len) = (1, 1);
    assert_eq!(om_trailer_size(), bytes.len());
    // SAFETY: the trailer and outputs are complete and disjoint. Null is checked before access.
    unsafe {
        assert!(!om_trailer_read(null(), &mut pos, &mut len));
        assert!(!om_trailer_read(bytes.as_ptr().cast(), &mut pos, &mut len));
        assert_eq!((pos, len), (0, 0));
        om_trailer_write(bytes.as_mut_ptr().cast(), offset, size);
        assert!(om_trailer_read(bytes.as_ptr().cast(), &mut pos, &mut len));
    }
    assert_eq!((pos, len), (offset, size));
}

fn array_record_bytes() -> Vec<u8> {
    let mut bytes = vec![20, 0, 3, 0, 1, 0, 0, 0];
    for value in [16u64, 512, 2] {
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend(1.0f32.to_le_bytes());
    bytes.extend(0.0f32.to_le_bytes());
    for value in [8u64, 256, 100, 200, 10, 20] {
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend(b"abc");
    bytes
}

#[test]
fn metadata_all_truncations_and_unaligned_views() {
    let mut legacy = b"OM\x01\x00".to_vec();
    legacy.extend(2.0f32.to_le_bytes());
    for value in [100u64, 200, 10, 20] {
        legacy.extend(value.to_le_bytes());
    }
    let mut string = vec![11, 4, 1, 0, 0, 0, 0, 0];
    string.extend(3u64.to_le_bytes());
    string.extend(b"abcz");
    for bytes in [
        legacy,
        array_record_bytes(),
        string,
        vec![0, 4, 0, 0, 0, 0, 0, 0],
    ] {
        assert!(VariableView::parse(&bytes).is_ok());
        for end in 0..bytes.len() {
            let exact = bytes[..end].to_vec().into_boxed_slice();
            assert!(
                VariableView::parse(&exact).is_err(),
                "accepted prefix {end}"
            );
        }
        for offset in 0..8 {
            let mut unaligned = vec![0xff; offset];
            unaligned.extend(&bytes);
            assert!(VariableView::parse(&unaligned[offset..]).is_ok());
        }
    }
}

#[test]
fn metadata_accessors_and_overflow() {
    let bytes = array_record_bytes();
    let view = VariableView::parse(&bytes).unwrap();
    assert_eq!(view.name(), b"abc");
    assert_eq!(view.dimensions().iter().collect::<Vec<_>>(), [100, 200]);
    assert_eq!(view.chunks().get(1), Some(20));
    assert_eq!(view.chunks().get(usize::MAX), None);
    assert_eq!(view.child_sizes().get(0), Some(8));
    assert_eq!(view.child_offsets().get(0), Some(256));
    assert_eq!(view.lut(), Some((512, 16)));
    for position in [8, 16, 24, 40, 48] {
        let mut invalid = bytes.clone();
        invalid[position..position + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(VariableView::parse(&invalid).is_err());
    }
    for data_type in [22, 23, 255] {
        let mut invalid = bytes.clone();
        invalid[0] = data_type;
        assert!(VariableView::parse(&invalid).is_err());
    }
    let mut invalid = bytes.clone();
    invalid[1] = 255;
    assert_eq!(
        VariableView::parse(&invalid).unwrap_err(),
        OmError_t::ERROR_INVALID_COMPRESSION_TYPE
    );
}

#[test]
fn owned_record_outlives_input() {
    let mut bytes = array_record_bytes();
    bytes.extend_from_slice(&[0xff; 128]);
    let record = VariableView::parse(&bytes).unwrap().try_to_owned().unwrap();
    drop(bytes);
    let view = record.view();
    assert_eq!(view.child(0), Some(FileRange::new(256, 8)));
    assert_eq!(view.child(1), None);
    assert_eq!(view.name(), b"abc");
    assert_eq!(view.dimensions().get(1), Some(200));
    assert_eq!(view.chunks().get(1), Some(20));
}

#[test]
fn full_chunk_index_matches_native_and_abi_at_slot_boundaries() {
    use OmError_t::*;
    const SLOT_BYTES: usize = 128;
    let per_slot = LUT_CHUNK_COUNT;
    for n in [1, per_slot - 1, per_slot, per_slot + 1, 2 * per_slot + 1] {
        for legacy in [true, false] {
            let expected: Vec<_> = (0..=n)
                .map(|i| i / 3 + if legacy { 0 } else { 100 })
                .collect();
            let mut record = vec![0xa5];
            let mut input = Vec::new();
            if legacy {
                record.extend([79, 77, 2, 0]);
                record.extend(1f32.to_le_bytes());
                input.extend(expected[1..].iter().flat_map(|x| x.to_le_bytes()));
            } else {
                for group in expected.chunks(per_slot as usize) {
                    let mut slot = [0; SLOT_BYTES];
                    codec::vp4::encode(
                        group,
                        codec::Layout::Horizontal,
                        codec::vp4::Transform::Delta,
                        &mut slot,
                    )
                    .unwrap();
                    input.extend(slot);
                }
                record.extend([20, 0, 0, 0, 0, 0, 0, 0]);
                for word in [input.len() as u64, 1000, 2, 0] {
                    record.extend(word.to_le_bytes());
                }
            }
            for word in [1, n, 1, 1] {
                record.extend(word.to_le_bytes());
            }
            let record = &record[1..];
            let index = array::ChunkIndex::new(VariableView::parse(record).unwrap()).unwrap();
            let mut out = vec![u64::MAX; expected.len()];
            index.decode(&input, &mut out).unwrap();
            assert_eq!(out, expected);
            let (mut offset, mut size, mut base, mut count) = (0, 0, 0, 0);
            let var = record.as_ptr().cast();
            let mut abi = Vec::<u64>::with_capacity(expected.len());
            // SAFETY: complete unaligned record, disjoint output and bounded spans.
            unsafe {
                assert_eq!(
                    om_variable_chunk_index_read(
                        var,
                        &mut offset,
                        &mut size,
                        &mut base,
                        &mut count
                    ),
                    ERROR_OK
                );
                assert_eq!(
                    (offset, size, base, count),
                    (
                        if legacy { 40 } else { 1000 },
                        input.len() as u64,
                        if legacy { 40 + 8 * n } else { 0 },
                        n + 1
                    )
                );
                // Offset an aligned buffer by one byte while keeping the full span writable.
                let mut guard = vec![u64::MAX; expected.len() + 1];
                let misaligned = guard.as_mut_ptr().byte_add(1);
                assert_eq!(
                    om_variable_decode_chunk_index(
                        var,
                        input.as_ptr().cast(),
                        size,
                        misaligned,
                        count
                    ),
                    ERROR_INVALID_PARAMETER
                );
                assert!(guard.iter().all(|&word| word == u64::MAX));
                for (bytes, entries, status) in [
                    (size - 1, count, ERROR_OUT_OF_BOUND_READ),
                    (size, n, ERROR_OUT_OF_BOUND_READ),
                    (size, count, ERROR_OK),
                ] {
                    assert_eq!(
                        om_variable_decode_chunk_index(
                            var,
                            input.as_ptr().cast(),
                            bytes,
                            abi.as_mut_ptr(),
                            entries
                        ),
                        status
                    );
                }
                // The successful call initializes every entry, including the terminal offset.
                abi.set_len(expected.len());
            }
            assert_eq!(abi, expected);
            if legacy {
                // Still sorted, but the final relative offset overflows with the data base.
                input.last_chunk_mut::<8>().unwrap().fill(0xff);
            } else if n >= per_slot {
                // The second slot starts below the last offset of the first.
                input[SLOT_BYTES] = 0;
            } else {
                continue;
            }
            assert_eq!(
                index.decode(&input, &mut out),
                Err(ERROR_DEFLATED_SIZE_MISMATCH)
            );
        }
    }
}
