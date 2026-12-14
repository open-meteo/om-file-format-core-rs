//! End-to-end chunk tests with padded output and unaligned V3 metadata.
use om_file_format_core::*;
use std::{mem::zeroed, ptr::null};

const OK: OmError_t = OmError_t::ERROR_OK;

const TYPE: OmDataType_t = OmDataType_t::DATA_TYPE_FLOAT_ARRAY;
const MODE: OmCompression_t = OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16;

fn encode(
    input: &[f32],
    dims: &[u64],
    chunks: &[u64],
    source: &[u64],
    origin: &[u64],
    scratch: &mut [u64],
) -> (u64, Vec<u8>) {
    for axis in [chunks, source, origin] {
        assert_eq!(axis.len(), dims.len());
    }
    assert!(
        source
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d))
            .unwrap()
            <= input.len() as u64
    );
    // SAFETY: the checked axes stay live and zero is valid encoder storage.
    let (encoder, count, capacity) = unsafe {
        let mut encoder = zeroed();
        assert_eq!(
            om_encoder_init(
                &mut encoder,
                1.,
                0.,
                MODE,
                TYPE,
                dims.as_ptr(),
                chunks.as_ptr(),
                dims.len() as u64
            ),
            OK
        );
        assert!(om_encoder_chunk_buffer_size(&encoder) <= size_of_val(scratch) as u64);
        let count = om_encoder_count_chunks(&encoder);
        let capacity = om_encoder_compressed_chunk_buffer_size(&encoder) as usize;
        (encoder, count, capacity)
    };
    let mut buf = vec![0; capacity];
    let mut compress = |global, local, buf: &mut [u8]| {
        assert_eq!(buf.len(), capacity);
        // SAFETY: input spans the source. Output and aligned scratch are
        // disjoint and sized above. Out-of-range indices must return zero.
        let n = unsafe {
            om_encoder_compress_chunk(
                &encoder,
                input.as_ptr().cast(),
                source.as_ptr(),
                origin.as_ptr(),
                dims.as_ptr(),
                global,
                local,
                buf.as_mut_ptr(),
                scratch.as_mut_ptr().cast(),
            )
        };
        n as usize
    };
    assert_eq!(compress(count, 0, &mut buf), 0);
    assert_eq!(compress(0, count, &mut buf), 0);
    let mut data = Vec::new();
    for i in 0..count {
        let n = compress(i, i, &mut buf);
        assert!(n > 0);
        data.extend_from_slice(&buf[..n]);
    }
    (count, data)
}

fn metadata(dims: &[u64], chunks: &[u64], skew: usize, slot: u64) -> Vec<u8> {
    assert_eq!(dims.len(), chunks.len());
    let rank = dims.len() as u64;
    // SAFETY: both axes cover rank and the record has no name or children.
    let len = unsafe { om_variable_write_numeric_array_size(0, 0, rank) };
    let mut meta = vec![0; skew.checked_add(len).unwrap()];
    unsafe {
        om_variable_write_numeric_array(
            meta[skew..].as_mut_ptr().cast(),
            0,
            0,
            null(),
            null(),
            null(),
            TYPE,
            MODE,
            1.,
            0.,
            rank,
            dims.as_ptr(),
            chunks.as_ptr(),
            slot,
            0,
        );
    }
    meta
}

#[test]
fn clipped_rectangles_preserve_surrounding_cube() {
    let dims = [9, 11];
    let source: Vec<f32> = (0..99).map(|x| (x - 50) as f32).collect();
    for chunks in [[4, 5], [4, 11], [9, 11], [1, 1]] {
        let mut scratch = [0u64; 64];
        let (count, data) = encode(&source, &dims, &chunks, &dims, &[0, 0], &mut scratch);
        let meta = metadata(&dims, &chunks, 1, 128);
        let ptr = meta[1..].as_ptr().cast();
        // The empty outer dimension makes the destination empty even
        // when the inner stride exceeds the addressable byte range.
        let empty = [0, 3];
        let cube = [0, u64::MAX];
        let start = [0, 0];
        // SAFETY: unaligned metadata and all selection axes stay live.
        let decoder = unsafe {
            let mut decoder = zeroed();
            assert_eq!(
                om_decoder_init(
                    &mut decoder,
                    ptr,
                    2,
                    start.as_ptr(),
                    empty.as_ptr(),
                    null(),
                    cube.as_ptr(),
                    512,
                    65536
                ),
                OK
            );
            decoder
        };
        let mut guard = 42f32;
        let mut empty_read = |lower, upper| {
            let mut error = OK;
            // SAFETY: an empty selection writes no samples. The guard
            // still provides a live destination for invalid ranges.
            let ok = unsafe {
                om_decoder_decode_chunks(
                    &decoder,
                    OmRange_t {
                        lowerBound: lower,
                        upperBound: upper,
                    },
                    data.as_ptr().cast(),
                    data.len() as u64,
                    (&mut guard as *mut f32).cast(),
                    scratch.as_mut_ptr().cast(),
                    &mut error,
                )
            };
            assert_eq!(guard, 42.);
            (ok, error)
        };
        assert_eq!(empty_read(0, count), (true, OK));
        for (lower, upper) in [(count, count + 1), (count, 0)] {
            assert_eq!(
                empty_read(lower, upper),
                (false, OmError_t::ERROR_INVALID_PARAMETER)
            );
        }
        for (start, shape) in [
            ([0, 0], dims),
            ([2, 3], [6, 8]),
            ([8, 10], [1, 1]),
            ([1, 1], [0, 3]),
            ([2, 3], [4, 0]),
            ([0, 0], [4, 11]),
        ] {
            for padded in [false, true] {
                let offset = if padded { [1, 2] } else { [0, 0] };
                let cube = if padded { [12, 15] } else { shape };
                // SAFETY: metadata and all two-element axes outlive traversal.
                let decoder = unsafe {
                    let mut decoder = zeroed();
                    assert_eq!(
                        om_decoder_init(
                            &mut decoder,
                            ptr,
                            2,
                            start.as_ptr(),
                            shape.as_ptr(),
                            offset.as_ptr(),
                            cube.as_ptr(),
                            512,
                            65_536,
                        ),
                        OK
                    );
                    assert!(om_decoder_read_buffer_size(&decoder) <= 512);
                    let mut index = zeroed();
                    om_decoder_init_index_read(&decoder, &mut index);
                    assert_eq!(
                        om_decoder_next_index_read(&decoder, &mut index),
                        !shape.contains(&0)
                    );
                    decoder
                };
                let mut expected = vec![-999.; (cube[0] * cube[1]) as usize + 2];
                let mut output = expected.clone();
                for y in 0..shape[0] {
                    for x in 0..shape[1] {
                        let dst = (offset[0] + y) * cube[1] + offset[1] + x;
                        let src = (start[0] + y) * dims[1] + start[1] + x;
                        expected[1 + dst as usize] = source[src as usize];
                    }
                }
                let mut decode = |input: &[u8], output: &mut [f32]| {
                    assert_eq!(output.len(), (cube[0] * cube[1]) as usize + 2);
                    let mut error = OK;
                    // SAFETY: output covers the full cube and the scratch size
                    // was checked during decoder setup.
                    let ok = unsafe {
                        om_decoder_decode_chunks(
                            &decoder,
                            OmRange_t {
                                lowerBound: 0,
                                upperBound: count,
                            },
                            input.as_ptr().cast(),
                            input.len() as u64,
                            output[1..].as_mut_ptr().cast(),
                            scratch.as_mut_ptr().cast(),
                            &mut error,
                        )
                    };
                    (ok, error)
                };
                assert_eq!(decode(&data, &mut output), (true, OK));
                assert_eq!(output, expected);

                // Truncating the final chunk must keep earlier writes
                // and leave the incomplete chunk and guard values intact.
                if shape == dims && !padded {
                    output.fill(-999.);
                    let (ok, error) = decode(&data[..data.len() - 1], &mut output);
                    assert!(!ok);
                    assert_ne!(error, OK);
                    let final_row = (dims[0] - 1) / chunks[0] * chunks[0];
                    let final_col = (dims[1] - 1) / chunks[1] * chunks[1];
                    for y in final_row..dims[0] {
                        for x in final_col..dims[1] {
                            expected[1 + (y * dims[1] + x) as usize] = -999.;
                        }
                    }
                    assert_eq!(output, expected);
                }
            }
        }
    }
}

#[test]
fn unlimited_index_budget_covers_exact_lut_slots() {
    let dims = [128];
    let chunks = [1];
    let start = [0];
    // SAFETY: fixed rank and no name or children.
    let mut meta = vec![0; unsafe { om_variable_write_numeric_array_size(0, 0, 1) }];
    for slot in [1, 9, 63, 64, 128] {
        // SAFETY: complete metadata, initialized state and live dimension arrays.
        let (decoder, mut index) = unsafe {
            let mut decoder = zeroed();
            let mut index = zeroed();
            om_variable_write_numeric_array(
                meta.as_mut_ptr().cast(),
                0,
                0,
                null(),
                null(),
                b"".as_ptr().cast(),
                OmDataType_t::DATA_TYPE_UINT8_ARRAY,
                OmCompression_t::COMPRESSION_PFOR_DELTA2D,
                1.,
                0.,
                1,
                dims.as_ptr(),
                chunks.as_ptr(),
                3 * slot,
                1024,
            );
            assert_eq!(
                om_decoder_init(
                    &mut decoder,
                    meta.as_ptr().cast(),
                    1,
                    start.as_ptr(),
                    dims.as_ptr(),
                    null(),
                    null(),
                    512,
                    u64::MAX,
                ),
                OK
            );
            om_decoder_init_index_read(&decoder, &mut index);
            assert!(om_decoder_next_index_read(&decoder, &mut index));
            (decoder, index)
        };
        assert_eq!((index.offset, index.count), (1024, 3 * slot));
        if slot == 128 {
            // Deliberately unaligned. The third padded slot contains
            // just the end offset of the last selected chunk.
            let mut storage = [0xa5; 385];
            let lut = &mut storage[1..];
            let offsets: Vec<u64> = (0..=128).map(|i| i * 3 + 7).collect();
            for (values, dest) in offsets.chunks(64).zip(lut.chunks_mut(128)) {
                codec::vp4::encode(
                    values,
                    codec::Layout::Horizontal,
                    codec::vp4::Transform::Delta,
                    dest,
                )
                .unwrap();
            }
            let next = |bytes: &[u8]| {
                let mut error = OK;
                // SAFETY: bytes covers the supplied prefix, and both
                // decoder and index still refer to the live metadata.
                let mut data = unsafe { zeroed() };
                let ok = unsafe {
                    om_decoder_init_data_read(&mut data, &index);
                    om_decoder_next_data_read(
                        &decoder,
                        &mut data,
                        bytes.as_ptr().cast(),
                        bytes.len() as u64,
                        &mut error,
                    )
                };
                (ok, error, data)
            };
            for len in [0, 127, 128, 255, 256, 383, 384] {
                let (ok, error, data) = next(&lut[..len]);
                if len == 384 {
                    assert!(ok);
                    assert_eq!(error, OK);
                    assert_eq!((data.offset, data.count), (7, 384));
                    assert_eq!(
                        (data.chunkIndex.lowerBound, data.chunkIndex.upperBound),
                        (0, 128)
                    );
                } else {
                    assert!(!ok);
                    assert_eq!(error, OmError_t::ERROR_OUT_OF_BOUND_READ);
                }
            }
            lut[256] = 0;
            let (ok, error, _) = next(lut);
            assert!(!ok);
            assert_eq!(error, OmError_t::ERROR_DEFLATED_SIZE_MISMATCH);
        }
        // SAFETY: the traversal state and metadata are still live.
        assert!(!unsafe { om_decoder_next_index_read(&decoder, &mut index) });
    }
}

#[test]
fn padded_source_and_uninitialized_output() {
    use std::mem::MaybeUninit;
    let mut input = [-1000f32; 120];
    for (i, row) in input.chunks_mut(6).enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (i * 6 + j) as f32;
        }
    }
    for (dims, chunks, source, origin) in [
        (&[3, 4][..], &[2, 3][..], &[5, 6][..], &[1, 1][..]),
        (
            &[2, 3, 4][..],
            &[2, 2, 3][..],
            &[4, 5, 6][..],
            &[1, 1, 1][..],
        ),
        (
            &[2, 3, 4][..],
            &[2, 2, 3][..],
            &[3, 4, 5][..],
            &[1, 1, 1][..],
        ),
    ] {
        let rank = dims.len() as u64;
        let mut scratch = [0u64; 6];
        let (count, data) = encode(&input, dims, chunks, source, origin, &mut scratch);
        let meta = metadata(dims, chunks, 0, 64);
        if rank == 3 {
            // Select a clipped column in the second plane of a larger
            // chunk. Only three cells of the padded destination change.
            let start = [1, 0, 1];
            let shape = [1, 3, 1];
            let offset = [1, 1, 1];
            let cube = [2, 5, 3];
            // SAFETY: metadata and three-dimensional axes remain live.
            let dec = unsafe {
                let mut dec = zeroed();
                assert_eq!(
                    om_decoder_init(
                        &mut dec,
                        meta.as_ptr().cast(),
                        rank,
                        start.as_ptr(),
                        shape.as_ptr(),
                        offset.as_ptr(),
                        cube.as_ptr(),
                        512,
                        65536
                    ),
                    OK
                );
                dec
            };
            let mut dest = [-1f32; 30];
            let mut expected = dest;
            for row in 0..3 {
                expected[19 + row * 3] =
                    input[(2 * source[1] as usize + 1 + row) * source[2] as usize + 2];
            }
            let mut error = OK;
            // SAFETY: the destination covers all 30 cells of the cube.
            assert!(unsafe {
                om_decoder_decode_chunks(
                    &dec,
                    OmRange_t {
                        lowerBound: 0,
                        upperBound: count,
                    },
                    data.as_ptr().cast(),
                    data.len() as u64,
                    dest.as_mut_ptr().cast(),
                    scratch.as_mut_ptr().cast(),
                    &mut error,
                )
            });
            assert_eq!(error, OK);
            assert_eq!(dest, expected);
        }
        let start = [0; 3];
        // SAFETY: all axes cover rank. A successful full decode
        // initializes exactly the product of dims in out.
        let mut out = [MaybeUninit::<f32>::uninit(); 24];
        unsafe {
            let mut dec = zeroed();
            assert_eq!(
                om_decoder_init(
                    &mut dec,
                    meta.as_ptr().cast(),
                    rank,
                    start.as_ptr(),
                    dims.as_ptr(),
                    null(),
                    null(),
                    512,
                    65536
                ),
                OK
            );
            assert!(om_decoder_read_buffer_size(&dec) <= 48);
            let mut error = OK;
            assert!(om_decoder_decode_chunks(
                &dec,
                OmRange_t {
                    lowerBound: 0,
                    upperBound: count
                },
                data.as_ptr().cast(),
                data.len() as u64,
                out.as_mut_ptr().cast(),
                scratch.as_mut_ptr().cast(),
                &mut error
            ));
        }
        for (i, value) in out.iter().take(if rank == 2 { 12 } else { 24 }).enumerate() {
            let plane = if rank == 2 { 0 } else { 1 + i / 12 };
            let width = *source.last().unwrap() as usize;
            let height = source[source.len() - 2] as usize;
            let expected = input[(plane * height + 1 + i / 4 % 3) * width + 1 + i % 4];
            // SAFETY: only the successfully decoded prefix is read.
            assert_eq!(unsafe { value.assume_init() }, expected);
        }
    }
}
