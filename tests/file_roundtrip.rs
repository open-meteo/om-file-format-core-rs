//! In-memory V3 files with absolute offsets and a multi-slot compressed LUT.
use om_file_format_core::*;
use std::{mem::MaybeUninit, ptr::null};

const DIMS: [u64; 2] = [25, 35];
const CHUNKS: [u64; 2] = [3, 4];
const TYPE: OmDataType_t = OmDataType_t::DATA_TYPE_FLOAT_ARRAY;
const MODE: OmCompression_t = OmCompression_t::COMPRESSION_FPX_XOR2D;
const OK: OmError_t = OmError_t::ERROR_OK;

fn write_file(input: &[f32]) -> Vec<u8> {
    assert_eq!(input.len(), 25 * 35);
    // SAFETY: buffers are disjoint and fully initialized. Encoder borrows only
    // constant dimensions. Each append reserves the entire advertised capacity.
    let (enc, count, capacity, mut file) = unsafe {
        let mut enc = MaybeUninit::uninit();
        assert_eq!(
            om_encoder_init(
                enc.as_mut_ptr(),
                1.,
                0.,
                MODE,
                TYPE,
                DIMS.as_ptr(),
                CHUNKS.as_ptr(),
                2
            ),
            OK
        );
        let enc = enc.assume_init();
        let mut file = vec![0; om_header_write_size()];
        om_header_write(file.as_mut_ptr().cast());
        assert_eq!(om_encoder_chunk_buffer_size(&enc), 48);
        let capacity = om_encoder_compressed_chunk_buffer_size(&enc) as usize;
        let count = om_encoder_count_chunks(&enc);
        (enc, count, capacity, file)
    };
    let mut offsets = vec![file.len() as u64];
    let mut scratch = [0u64; 6];
    for i in 0..count {
        let pos = file.len();
        file.resize(pos + capacity, 0);
        // SAFETY: a full input array, aligned scratch and capacity bytes
        // after pos are available for this chunk.
        let written = unsafe {
            om_encoder_compress_chunk(
                &enc,
                input.as_ptr().cast(),
                DIMS.as_ptr(),
                [0, 0].as_ptr(),
                DIMS.as_ptr(),
                i,
                i,
                file[pos..].as_mut_ptr(),
                scratch.as_mut_ptr().cast(),
            )
        };
        assert!((1..=capacity).contains(&(written as usize)));
        file.truncate(pos + written as usize);
        offsets.push(file.len() as u64);
    }
    let lut = file.len();
    let n = offsets.len() as u64;
    // SAFETY: offsets are complete and disjoint from the file. Each
    // writer receives its advertised capacity.
    unsafe {
        let capacity = om_encoder_lut_buffer_size(offsets.as_ptr(), n);
        file.resize(lut + capacity as usize, 0);
        let size = om_encoder_compress_lut(offsets.as_ptr(), n, file[lut..].as_mut_ptr(), capacity);
        assert!(size > 0 && size <= capacity);
        let root = lut + size as usize;
        let len = om_variable_write_numeric_array_size(1, 0, 2);
        file.resize(root + len + om_trailer_size(), 0);
        om_variable_write_numeric_array(
            file[root..].as_mut_ptr().cast(),
            1,
            0,
            null(),
            null(),
            b"t".as_ptr().cast(),
            TYPE,
            MODE,
            1.,
            0.,
            2,
            DIMS.as_ptr(),
            CHUNKS.as_ptr(),
            size,
            lut as u64,
        );
        om_trailer_write(
            file[root + len..].as_mut_ptr().cast(),
            root as u64,
            len as u64,
        );
        file
    }
}

fn root(file: &[u8]) -> &[u8] {
    let trailer = &file[file.len() - format::TRAILER_SIZE..];
    let range = format::FileRange::from_trailer(trailer).unwrap();
    &file[range.offset as usize..range.end().unwrap() as usize]
}

fn read_file(file: &[u8], start: [u64; 2], shape: [u64; 2], limit: u64) -> Vec<f32> {
    let mut output = vec![0f32; (shape[0] * shape[1]) as usize];
    let root = root(file);
    // SAFETY: root is a bounded slice from the generated file.
    assert_eq!(
        unsafe { om_variable_validate(root.as_ptr().cast(), root.len() as u64) },
        OK
    );
    assert_eq!(format::VariableView::parse(root).unwrap().name(), b"t");
    let mut scratch = [0u64; 6];
    // SAFETY: the generated FPX record, selection arrays and aligned storage
    // outlive all ABI calls. Each request is sliced to its exact byte count.
    let (decoder, mut index) = unsafe {
        let mut decoder = MaybeUninit::uninit();
        assert_eq!(
            om_decoder_init(
                decoder.as_mut_ptr(),
                root.as_ptr().cast(),
                2,
                start.as_ptr(),
                shape.as_ptr(),
                null(),
                null(),
                512,
                limit
            ),
            OK
        );
        let decoder = decoder.assume_init();
        assert_eq!(om_decoder_read_buffer_size(&decoder), 48);
        let mut index = MaybeUninit::uninit();
        om_decoder_init_index_read(&decoder, index.as_mut_ptr());
        (decoder, index.assume_init())
    };
    let mut error = OK;
    while unsafe { om_decoder_next_index_read(&decoder, &mut index) } {
        let lut = &file[index.offset as usize..][..index.count as usize];
        // SAFETY: index is initialized and the LUT spans this request.
        let mut batch = unsafe {
            let mut batch = MaybeUninit::uninit();
            om_decoder_init_data_read(batch.as_mut_ptr(), &index);
            batch.assume_init()
        };
        while unsafe {
            om_decoder_next_data_read(
                &decoder,
                &mut batch,
                lut.as_ptr().cast(),
                index.count,
                &mut error,
            )
        } {
            let data = &file[batch.offset as usize..][..batch.count as usize];
            // SAFETY: output covers the selection and data spans the batch.
            assert!(unsafe {
                om_decoder_decode_chunks(
                    &decoder,
                    batch.chunkIndex,
                    if batch.count == 0 {
                        null()
                    } else {
                        data.as_ptr().cast()
                    },
                    batch.count,
                    output.as_mut_ptr().cast(),
                    scratch.as_mut_ptr().cast(),
                    &mut error,
                )
            });
        }
        assert_eq!(error, OK);
    }
    output
}

fn fpx_input(period: u32) -> Vec<f32> {
    (0..875u32)
        .map(|i| {
            f32::from_bits(match i % period {
                0 => 0x8000_0000,
                1 => 0x7fc0_0000 | i,
                _ => i.wrapping_mul(0x9e37_79b9),
            })
        })
        .collect()
}

#[test]
#[cfg_attr(
    all(target_family = "wasm", not(target_feature = "atomics")),
    ignore = "no thread support"
)]
fn concurrent_full_and_partial_fpx_reads() {
    let input = fpx_input(11);
    let file = write_file(&input);
    std::thread::scope(|scope| {
        for (start, shape, limit) in [
            ([0, 0], DIMS, 65536),
            ([2, 1], [22, 31], 128),
            ([20, 27], [5, 8], 1),
            ([1, 10], [24, 7], u64::MAX),
        ] {
            let (file, input) = (&file, &input);
            scope.spawn(move || {
                let output = read_file(file, start, shape, limit);
                for (i, v) in output.iter().enumerate() {
                    let y = start[0] + i as u64 / shape[1];
                    let x = start[1] + i as u64 % shape[1];
                    assert_eq!(v.to_bits(), input[(y * DIMS[1] + x) as usize].to_bits());
                }
            });
        }
    });
}

#[test]
#[cfg_attr(
    all(target_family = "wasm", not(target_feature = "atomics")),
    ignore = "no thread support"
)]
fn independent_traversals_share_a_plan_and_preserve_fpx_bits() {
    use array::{IoLimits, ReadPlan, Scratch};
    let input = fpx_input(7);
    let file = write_file(&input);
    let view = format::VariableView::parse(root(&file)).unwrap();
    let plan = ReadPlan::new(
        view,
        &[2..25, 1..35],
        &[1, 2],
        &[25, 37],
        IoLimits {
            max: 128,
            merge: 128,
        },
    )
    .unwrap();
    let read = || {
        let mut output = vec![42f32; plan.output_len()];
        let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
        for index in plan.index_reads() {
            let bytes = index.bytes();
            for batch in index
                .batches(&file[bytes.start as usize..bytes.end as usize])
                .unwrap()
            {
                let batch = batch.unwrap();
                let range = batch.bytes();
                batch
                    .decode(
                        &file[range.start as usize..range.end as usize],
                        &mut output,
                        &mut scratch,
                    )
                    .unwrap();
            }
        }
        for (i, sample) in output.into_iter().enumerate() {
            let (y, x) = (i / 37, i % 37);
            let expected = if (1..24).contains(&y) && (2..36).contains(&x) {
                input[(y + 1) * 35 + x - 1]
            } else {
                42.0
            };
            assert_eq!(sample.to_bits(), expected.to_bits());
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(read);
        }
    });
}

fn native_file(input: &[f32]) -> Vec<u8> {
    use array::{Scratch, WritePlan};
    use format::V3_HEADER;
    let plan = WritePlan::new::<f32>(DIMS.to_vec(), CHUNKS.to_vec(), MODE, 1., 0.).unwrap();
    let mut file = V3_HEADER.to_vec();
    let mut offsets = vec![file.len() as u64];
    let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
    let mut buffer = vec![0xa5; plan.compressed_capacity()];
    // Stream the array in two slabs. The last one contains clipped chunks.
    for (first, rows, start) in [(0, 12, 0), (36, 13, 420)] {
        let dims = [rows, 35];
        let batch = plan
            .batch(
                first,
                &input[start..start + rows as usize * 35],
                &dims,
                None,
                &dims,
            )
            .unwrap();
        for local in 0..batch.chunk_count() {
            let n = batch.encode(local, &mut scratch, &mut buffer).unwrap();
            file.extend(&buffer[..n]);
            offsets.push(file.len() as u64);
        }
    }
    finish(&plan, file, &offsets)
}

fn finish(plan: &array::WritePlan, mut file: Vec<u8>, offsets: &[u64]) -> Vec<u8> {
    use format::{FileRange, VariableRecord};
    let table = plan.lut(offsets).unwrap();
    let pos = file.len();
    let size = table.encoded_len();
    file.resize(pos + size, 0xa5);
    assert!(table.encode(&mut file[pos + 1..]).is_err());
    assert_eq!(table.encode(&mut file[pos..]).unwrap(), size);
    let record = VariableRecord {
        name: b"t",
        children: &[],
        value: plan.metadata(FileRange::new(pos as u64, size as u64)),
    };
    let root = file.len();
    file.resize(root + record.encoded_len().unwrap(), 0xa5);
    let size = record.encode(&mut file[root..]).unwrap();
    file.extend(FileRange::new(root as u64, size as u64).trailer());
    file
}

#[test]
fn native_streaming_matches_abi_bytes() {
    let input: Vec<_> = (0..875u32)
        .map(|x| f32::from_bits(x.wrapping_mul(0x1357_9bdf)))
        .collect();
    assert_eq!(native_file(&input), write_file(&input));
}

#[test]
fn checked_padded_four_dimensional_source_and_cube() {
    use array::{IoLimits, ReadPlan, Scratch, WritePlan};
    use format::{FileRange, VariableRecord, VariableView};
    let dims = [2, 3, 4, 5];
    let cube = [3, 4, 5, 6];
    let offset = [1; 4];
    let data: Vec<i32> = (0..360).map(|i| i - 100).collect();
    let plan = WritePlan::new::<i32>(
        dims.to_vec(),
        vec![2, 3, 3, 3],
        OmCompression_t::COMPRESSION_PFOR_DELTA2D,
        1.,
        0.,
    )
    .unwrap();
    assert!(plan
        .batch(0, &data, &cube, Some(&[1, 1, 2, 1]), &dims)
        .is_err());
    assert!(plan.batch(1, &data, &cube, Some(&offset), &dims).is_err());
    assert!(plan.batch(0, &data, &cube, None, &[2, 3, 4, 4]).is_err());
    assert!(plan.batch(0, &data[..359], &cube, None, &dims).is_err());
    assert!(plan.lut(&[0, 1, 1, 2, 3]).is_err());
    let batch = plan.batch(0, &data, &cube, Some(&offset), &dims).unwrap();
    let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
    let mut buffer = vec![0; plan.compressed_capacity()];
    assert!(batch.encode(0, &mut scratch, &mut []).is_err());
    assert!(batch.encode(4, &mut scratch, &mut buffer).is_err());
    let mut offsets = vec![0];
    let mut bytes = Vec::new();
    for i in 0..4 {
        let n = batch.encode(i, &mut scratch, &mut buffer).unwrap();
        bytes.extend_from_slice(&buffer[..n]);
        offsets.push(bytes.len() as u64);
    }
    let table = plan.lut(&offsets).unwrap();
    let mut index = vec![0; table.encoded_len()];
    table.encode(&mut index).unwrap();
    let meta = VariableRecord {
        name: b"",
        children: &[],
        value: plan.metadata(FileRange::new(bytes.len() as u64, index.len() as u64)),
    };
    let mut record = vec![0; meta.encoded_len().unwrap()];
    meta.encode(&mut record).unwrap();
    let view = VariableView::parse(&record).unwrap();
    let plan = ReadPlan::new(
        view,
        &[0..2, 1..3, 0..4, 1..5],
        &[1, 2, 1, 2],
        &cube,
        IoLimits::default(),
    )
    .unwrap();
    let mut output = vec![-999i32; 360];
    for read in plan.index_reads() {
        for batch in read.batches(&index).unwrap() {
            let batch = batch.unwrap();
            let r = batch.bytes();
            batch
                .decode(
                    &bytes[r.start as usize..r.end as usize],
                    &mut output,
                    &mut scratch,
                )
                .unwrap();
        }
    }
    for (i, &value) in output.iter().enumerate() {
        let selected = i / 120 >= 1 && i / 30 % 4 >= 2 && i / 6 % 5 >= 1 && i % 6 >= 2;
        assert_eq!(value, if selected { data[i] } else { -999 }, "at {i}");
    }
}

#[test]
fn slab_preflight_checks_the_last_row_before_encoding() {
    let plan = array::WritePlan::new::<u16>(
        vec![7, 5],
        vec![2, 3],
        OmCompression_t::COMPRESSION_PFOR_DELTA2D,
        1.,
        0.,
    )
    .unwrap();
    let data = [0u16; 15];
    // Three rows cover two chunk rows only at the clipped end of the file.
    assert!(plan.batch(0, &data, &[3, 5], None, &[3, 5]).is_err());
    assert!(plan.batch(4, &data, &[3, 5], None, &[3, 5]).is_ok());
    // Starting midway through a chunk row must still check interior chunks.
    assert!(plan.batch(3, &data, &[3, 5], None, &[3, 5]).is_err());

    // The clipped rightmost chunk has a different local and global column.
    let data = (0..35u16).collect::<Vec<_>>();
    let whole = plan.batch(0, &data, &[7, 5], None, &[7, 5]).unwrap();
    let edge = plan
        .batch(1, &data, &[7, 5], Some(&[0, 3]), &[2, 2])
        .unwrap();
    let mut scratch = array::Scratch::new(plan.buffer_size()).unwrap();
    let mut encode = |batch: &array::WriteBatch<'_, u16>, index| {
        let mut out = vec![0; plan.compressed_capacity()];
        let n = batch.encode(index, &mut scratch, &mut out).unwrap();
        out.truncate(n);
        out
    };
    assert_eq!(encode(&whole, 1), encode(&edge, 0));
}

#[test]
fn copy_compressed_chunks_and_replace_runs_with_nan() {
    use array::{ChunkIndex, IoLimits, ReadPlan, Scratch, WritePlan};
    let input: Vec<_> = (0..875).map(|i| i as f32).collect();
    let original = native_file(&input);
    let view = format::VariableView::parse(root(&original)).unwrap();
    let index = ChunkIndex::new(view).unwrap();
    let range = index.bytes();
    let mut source = vec![0; index.entry_count() as usize];
    index
        .decode(
            &original[range.start as usize..range.end as usize],
            &mut source,
        )
        .unwrap();
    let write = WritePlan::new::<f32>(DIMS.to_vec(), CHUNKS.to_vec(), MODE, 1., 0.).unwrap();
    let mut file = format::V3_HEADER.to_vec();
    let mut offsets = vec![file.len() as u64];
    let missing = |i: usize| matches!(i, 0 | 5 | 58..=69 | 80);
    for (i, pair) in source.windows(2).enumerate() {
        if !missing(i) {
            file.extend_from_slice(&original[pair[0] as usize..pair[1] as usize]);
        }
        offsets.push(file.len() as u64);
    }
    let file = finish(&write, file, &offsets);
    let view = format::VariableView::parse(root(&file)).unwrap();
    for (start, shape) in [
        ([0, 0], DIMS),
        ([1, 1], [23, 2]),
        ([24, 32], [1, 3]),
        ([21, 0], [3, 20]),
    ] {
        let [y, x] = start;
        let [h, w] = shape;
        let plan = ReadPlan::new(
            view,
            &[y..y + h, x..x + w],
            &[1, 1],
            &[h + 2, w + 2],
            IoLimits::default(),
        )
        .unwrap();
        let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
        let mut native = vec![-1f32; plan.output_len()];
        for read in plan.index_reads() {
            let b = read.bytes();
            for batch in read
                .batches(&file[b.start as usize..b.end as usize])
                .unwrap()
            {
                let batch = batch.unwrap();
                let r = batch.bytes();
                let data = if r.is_empty() {
                    &[][..]
                } else {
                    &file[r.start as usize..r.end as usize]
                };
                batch.decode(data, &mut native, &mut scratch).unwrap();
            }
        }
        for limit in [1, 65536] {
            let abi = read_file(&file, start, shape, limit);
            for (i, &v) in native.iter().enumerate() {
                let (row, col) = (i as u64 / (w + 2), i as u64 % (w + 2));
                if row == 0 || row > h || col == 0 || col > w {
                    assert_eq!(v, -1.);
                    continue;
                }
                let (a, b) = (y + row - 1, x + col - 1);
                let expected = if missing((a / 3 * 9 + b / 4) as usize) {
                    f32::NAN
                } else {
                    input[(a * 35 + b) as usize]
                };
                assert_eq!(v.to_bits(), expected.to_bits());
                assert_eq!(
                    abi[((row - 1) * w + col - 1) as usize].to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
}

#[test]
fn uninitialized_partial_fpx_output_preserves_padding() {
    use array::{IoLimits, ReadPlan, Scratch};
    let input = fpx_input(7);
    let file = write_file(&input);
    let plan = ReadPlan::new(
        format::VariableView::parse(root(&file)).unwrap(),
        &[2..4, 3..6],
        &[0, 1],
        &[2, 5],
        IoLimits { max: 1, merge: 0 },
    )
    .unwrap();
    let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
    let mut output = [MaybeUninit::<f32>::uninit(); 10];
    for i in [0, 4, 5, 9] {
        output[i].write(42.0);
    }
    let mut words = [MaybeUninit::new(u64::MAX); 5];
    for read in plan.index_reads() {
        let r = read.bytes();
        for batch in read
            .batches(&file[r.start as usize..r.end as usize])
            .unwrap()
        {
            let batch = batch.unwrap();
            let r = batch.bytes();
            let payload = &file[r.start as usize..r.end as usize];
            assert_eq!(
                batch.decode_untyped(payload, &mut words[..4], &mut scratch),
                Err(OmError_t::ERROR_INVALID_CUBE_OFFSET)
            );
            batch
                .decode_untyped(payload, &mut words, &mut scratch)
                .unwrap();
            batch
                .decode_uninit(payload, &mut output, &mut scratch)
                .unwrap();
        }
    }
    // SAFETY: all words started initialized and decoding writes only whole samples.
    let raw = words
        .map(|word| unsafe { word.assume_init() }.to_ne_bytes())
        .concat();
    for (i, sample) in output.into_iter().enumerate() {
        let expected = if i % 5 == 0 || i % 5 == 4 {
            42.0
        } else {
            input[(2 + i / 5) * 35 + 2 + i % 5]
        };
        let bits = if i % 5 == 0 || i % 5 == 4 {
            u32::MAX
        } else {
            expected.to_bits()
        };
        assert_eq!(&raw[i * 4..i * 4 + 4], &bits.to_ne_bytes());
        // SAFETY: padding was initialized above and every selected batch succeeded.
        assert_eq!(
            unsafe { sample.assume_init() }.to_bits(),
            expected.to_bits()
        );
    }
}
