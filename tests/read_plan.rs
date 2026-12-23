//! Independent LUT and payload fixtures for the safe array API.
#![forbid(unsafe_code)]
use om_file_format_core::{
    array::{IoLimits, ReadPlan, Scratch},
    codec::{vp4, Layout},
    format::VariableView,
    OmError_t::*,
};
use std::ops::Range;

fn plan(dims: [u64; 2], ranges: [Range<u64>; 2], size: u64, limits: IoLimits) -> ReadPlan {
    let mut record = vec![15, 2, 0, 0, 0, 0, 0, 0]; // u16, delta
    for word in [size, 1024, 2, 0, dims[0], dims[1], 1, 1] {
        record.extend(word.to_le_bytes());
    }
    ReadPlan::contiguous(VariableView::parse(&record).unwrap(), &ranges, limits).unwrap()
}

fn slots(entries: &[u64]) -> Vec<u8> {
    let mut index = Vec::new();
    for group in entries.chunks(64) {
        let mut slot = [0xa5; 128];
        vp4::encode(group, Layout::Horizontal, vp4::Transform::Delta, &mut slot).unwrap();
        index.extend(slot);
    }
    index
}

#[test]
fn slot_boundaries_and_partial_last_slot() {
    for chunks in [63, 64, 65, 127, 128, 129] {
        let entries: Vec<_> = (3..=3 + chunks).collect();
        let index = slots(&entries);
        let bytes: Vec<_> = (0..chunks).map(|i| (i % 120) as u8).collect();
        for start in [0, 62, 63, 64, chunks - 1]
            .into_iter()
            .filter(|i| *i < chunks)
        {
            for max in [0, 1, 128, 255, u64::MAX] {
                let plan = plan(
                    [1, chunks],
                    [0..1, start..chunks],
                    index.len() as u64,
                    IoLimits { max, merge: max },
                );
                let mut output = vec![u16::MAX; plan.output_len()];
                let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
                for read in plan.index_reads() {
                    let range = read.bytes();
                    let data = &index[range.start as usize - 1024..range.end as usize - 1024];
                    assert!(read.batches(&data[1..]).is_err());
                    for batch in read.batches(data).unwrap() {
                        let batch = batch.unwrap();
                        let r = batch.bytes();
                        batch
                            .decode(
                                &bytes[r.start as usize - 3..r.end as usize - 3],
                                &mut output,
                                &mut scratch,
                            )
                            .unwrap();
                    }
                }
                assert_eq!(
                    output,
                    bytes[start as usize..]
                        .iter()
                        .copied()
                        .map(u16::from)
                        .collect::<Vec<_>>()
                );
            }
        }
    }
}

#[test]
fn boundary_chunk_rejects_corrupt_end_offset_slot() {
    let mut index = slots(&(3..=68).collect::<Vec<_>>());
    let plan = plan(
        [1, 65],
        [0..1, 63..64],
        index.len() as u64,
        IoLimits::default(),
    );
    let read = plan.index_reads().next().unwrap();
    let batch = read.batches(&index).unwrap().next().unwrap().unwrap();
    assert_eq!(batch.bytes(), 66..67);

    // Chunk 63 starts in the first slot and ends in the second.
    index[128..131].copy_from_slice(&[0, 0x80, 65]);
    assert!(matches!(
        read.batches(&index).unwrap().next(),
        Some(Err(ERROR_DEFLATED_SIZE_MISMATCH))
    ));
}

#[test]
fn validates_exceptions_beyond_the_selected_chunk() {
    // Only the last delta has an upper bit. The first chunk uses neither
    // that delta nor its exception, but the whole slot must be valid.
    let mut index = [0, 0x88, 1, 0b100, 1, 1, 1, 1];
    let plan = plan(
        [1, 3],
        [0..1, 0..1],
        index.len() as u64,
        IoLimits::default(),
    );
    let read = plan.index_reads().next().unwrap();
    let batch = read.batches(&index).unwrap().next().unwrap().unwrap();
    assert_eq!(batch.bytes(), 0..1);
    index[4] = 0;
    assert!(matches!(
        read.batches(&index).unwrap().next(),
        Some(Err(ERROR_DEFLATED_SIZE_MISMATCH))
    ));
}

#[test]
fn exact_spans_and_partial_output() {
    let plan = plan([1, 2], [0..1, 0..2], 128, IoLimits::default());
    let read = plan.index_reads().next().unwrap();
    let mut scratch = Scratch::new(2).unwrap();
    for (middle, payload, expected) in [
        (5, [7, 0x81, 44], [99, 99]),
        (6, [7, 0x81, 44], [99, 99]),
        (4, [7, 8, 9], [7, 99]),
    ] {
        let index = slots(&[3, middle, 6]);
        let batch = read.batches(&index).unwrap().next().unwrap().unwrap();
        let mut output = [99u16; 2];
        assert_eq!(
            batch.decode(&payload, &mut output, &mut scratch),
            Err(ERROR_DEFLATED_SIZE_MISMATCH)
        );
        assert_eq!(output, expected);
    }
    let index = slots(&[3, 4, 6]);
    let batch = read.batches(&index).unwrap().next().unwrap().unwrap();
    let data = [7, 0x81, 44];
    let mut output = [99u16; 2];
    assert!(batch
        .decode(&data, &mut output, &mut Scratch::new(1).unwrap())
        .is_err());
    assert!(batch.decode(&data[..2], &mut output, &mut scratch).is_err());
    assert!(batch.decode(&data, &mut output[..1], &mut scratch).is_err());
    assert!(batch.decode(&data, &mut [0i16; 2], &mut scratch).is_err());
    assert_eq!(output, [99; 2]);
    batch.decode(&data, &mut output, &mut scratch).unwrap();
    assert_eq!(output, [7, 300]);
}

#[test]
fn gaps_are_consumed_without_writing_outside_the_selection() {
    let plan = plan([2, 3], [0..2, 1..2], 128, IoLimits::default());
    let read = plan.index_reads().next().unwrap();
    let mut scratch = Scratch::new(2).unwrap();
    let index = slots(&[3, 4, 5, 6, 7, 8, 9]);
    let batch = read.batches(&index).unwrap().next().unwrap().unwrap();
    assert_eq!(batch.bytes(), 4..8);
    let mut output = [0u16; 2];
    // Even a skipped nonempty chunk must decode within its own span.
    assert_eq!(
        batch.decode(&[1, 0x81, 3, 4], &mut output, &mut scratch),
        Err(ERROR_DEFLATED_SIZE_MISMATCH)
    );
    assert_eq!(output, [1, 0]);
    batch
        .decode(&[1, 2, 3, 4], &mut output, &mut scratch)
        .unwrap();
    assert_eq!(output, [1, 4]);
}

#[test]
fn skipped_empty_integer_chunks_split_reads_regardless_of_budget() {
    for (width, empty) in [(2, 1), (3, 1), (3, 2), (65, 63), (65, 64)] {
        let entries: Vec<_> = (0..=2 * width)
            .map(|i| 3 + i - u64::from(i > empty))
            .collect();
        let index = slots(&entries);
        for merge in [0, 512] {
            let plan = plan(
                [2, width],
                [0..2, 0..1],
                index.len() as u64,
                IoLimits {
                    merge,
                    ..IoLimits::default()
                },
            );
            let mut output = [99u16; 2];
            let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
            let mut ranges = Vec::new();
            for read in plan.index_reads() {
                let r = read.bytes();
                let bytes = &index[r.start as usize - 1024..r.end as usize - 1024];
                for batch in read.batches(bytes).unwrap() {
                    let batch = batch.unwrap();
                    ranges.push(batch.bytes());
                    batch
                        .decode(&[6 + ranges.len() as u8], &mut output, &mut scratch)
                        .unwrap();
                }
            }
            assert_eq!(ranges, [3..4, width + 2..width + 3]);
            assert_eq!(output, [7, 8]);
        }
    }
}

#[test]
fn selected_empty_integer_chunk_stops_after_valid_prefix() {
    let plan = plan([1, 2], [0..1, 0..2], 128, IoLimits::default());
    let read = plan.index_reads().next().unwrap();
    for (entries, expected) in [([3, 3, 6], [99, 99]), ([3, 4, 4], [7, 99])] {
        let index = slots(&entries);
        let mut batches = read.batches(&index).unwrap();
        let mut output = [99u16; 2];
        if entries[1] != entries[0] {
            let batch = batches.next().unwrap().unwrap();
            assert_eq!(batch.bytes(), 3..4);
            batch
                .decode(&[7], &mut output, &mut Scratch::new(2).unwrap())
                .unwrap();
        }
        assert!(matches!(
            batches.next(),
            Some(Err(ERROR_DEFLATED_SIZE_MISMATCH))
        ));
        assert!(batches.next().is_none());
        assert_eq!(output, expected);
    }
}

#[test]
fn empty_and_large_logical_selections() {
    let empty = plan([5, 4], [1..1, 0..3], 128, IoLimits::default());
    assert!(empty.is_empty());
    assert!(empty.output_shape().eq([0, 3]));
    assert_eq!(empty.index_reads().count(), 0);
    let dim = isize::MAX as u64 / 2 + 1;
    let size = (dim / 64 + 1) * 32;
    let point = plan([dim, 1], [dim - 1..dim, 0..1], size, IoLimits::default());
    assert_eq!(point.output_len(), 1);
    assert!(point.output_shape().eq([1, 1]));
    assert_eq!(point.buffer_size(), 2);
    assert_eq!(
        point.index_reads().next().unwrap().bytes(),
        1024 + size - 64..1024 + size
    );
}

#[test]
fn legacy_relative_ends_and_overflow() {
    for version in [1, 2] {
        let mut record = vec![b'O', b'M', version, 0];
        record.extend(1f32.to_le_bytes());
        for n in [1u64, 2, 1, 1] {
            record.extend(n.to_le_bytes());
        }
        let plan = ReadPlan::new(
            VariableView::parse(&record).unwrap(),
            &[0..1, 0..2],
            &[0, 0],
            &[1, 2],
            IoLimits::default(),
        )
        .unwrap();
        let read = plan.index_reads().next().unwrap();
        assert_eq!(read.bytes(), 40..56);
        assert_eq!(plan.buffer_size(), 2); // one stored i16 per chunk
        for ends in [[1u64, 2], [2, 1], [0, 0], [u64::MAX - 1, u64::MAX]] {
            let index = ends.map(u64::to_le_bytes).concat();
            let mut batches = read.batches(&index).unwrap();
            let batch = batches.next().unwrap();
            assert!(batches.next().is_none());
            if ends != [1, 2] {
                assert!(batch.is_err());
                continue;
            }
            let batch = batch.unwrap();
            assert_eq!(batch.bytes(), 56..58);
            let mut output = [0f32; 2];
            batch
                .decode(
                    &[2, 4],
                    &mut output,
                    &mut Scratch::new(plan.buffer_size()).unwrap(),
                )
                .unwrap();
            assert_eq!(output, [2., 4.]);
        }
    }
}

#[test]
fn scratch_is_initialized_and_aligned_even_for_partial_blocks() {
    for size in [0, 1, 63, 64, 65, 1025] {
        let mut scratch = Scratch::new(size).unwrap();
        let bytes = scratch.as_mut_slice();
        assert_eq!(bytes.len(), size);
        assert!(bytes.as_ptr().addr().is_multiple_of(64));
        assert!(bytes.iter().all(|&b| b == 0));
    }
    assert!(Scratch::new(usize::MAX).is_err());
}

#[test]
fn clipped_planes_use_chunk_and_output_strides_independently() {
    // The second chunk has shape [2, 3, 2, 2, 2]. Its samples count up
    // from zero, so all rows after the first have a vertical delta of two.
    let mut record = vec![15, 2, 0, 0, 0, 0, 0, 0];
    for word in [128u64, 1024, 5, 0, 2, 3, 5, 2, 2, 2, 3, 3, 2, 2] {
        record.extend(word.to_le_bytes());
    }
    let mut words = [2u16; 48];
    words[..2].copy_from_slice(&[0, 1]);
    let mut wire = [0; 128];
    let n = vp4::encode(
        &words,
        Layout::Vertical128,
        vp4::Transform::Delta,
        &mut wire,
    )
    .unwrap();
    let index = slots(&[3, 12, 12 + n as u64]);
    for (ranges, expected) in [
        (
            [0..2, 1..3, 3..5, 0..1, 1..2],
            &[9, 13, 17, 21, 33, 37, 41, 45][..],
        ),
        ([1..2, 2..3, 4..5, 0..2, 1..2], &[45, 47]),
        ([1..2, 2..3, 4..5, 1..2, 0..1], &[46]),
    ] {
        let plan = ReadPlan::contiguous(
            VariableView::parse(&record).unwrap(),
            &ranges,
            IoLimits::default(),
        )
        .unwrap();
        let read = plan.index_reads().next().unwrap();
        let batch = read.batches(&index).unwrap().next().unwrap().unwrap();
        let mut out = vec![0u16; plan.output_len()];
        batch
            .decode(
                &wire[..n],
                &mut out,
                &mut Scratch::new(plan.buffer_size()).unwrap(),
            )
            .unwrap();
        assert_eq!(out, expected);
    }
}

fn float_record(tag: u8, compression: om_file_format_core::OmCompression_t) -> Vec<u8> {
    let mut record = vec![tag, compression as u8, 0, 0, 0, 0, 0, 0];
    for word in [128u64, 1024, 2, 1f32.to_bits() as u64, 3, 5, 1, 2] {
        record.extend(word.to_le_bytes());
    }
    record
}

#[test]
fn empty_v3_batches_restore_nan_for_every_floating_encoding() {
    use om_file_format_core::OmCompression_t::*;
    for (tag, compression) in [
        (20, COMPRESSION_PFOR_DELTA2D_INT16),
        (20, COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC),
        (20, COMPRESSION_PFOR_DELTA2D),
        (20, COMPRESSION_FPX_XOR2D),
        (21, COMPRESSION_PFOR_DELTA2D),
        (21, COMPRESSION_FPX_XOR2D),
    ] {
        let record = float_record(tag, compression);
        let plan = ReadPlan::contiguous(
            VariableView::parse(&record).unwrap(),
            &[0..3, 0..5],
            IoLimits::default(),
        )
        .unwrap();
        let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
        scratch.as_mut_slice().fill(0xa5);
        let lut = slots(&[3; 10]);
        let read = plan.index_reads().next().unwrap();
        let mut batches = read.batches(&lut).unwrap();
        let batch = batches.next().unwrap().unwrap();
        assert!(batches.next().is_none());
        assert_eq!(batch.bytes(), 3..3);
        if tag == 20 {
            let mut out = [0f32; 15];
            batch.decode(&[], &mut out, &mut scratch).unwrap();
            assert!(out.into_iter().all(f32::is_nan));
        } else {
            let mut out = [0f64; 15];
            batch.decode(&[], &mut out, &mut scratch).unwrap();
            assert!(out.into_iter().all(f64::is_nan));
        }
        assert!(scratch.as_mut_slice().iter().all(|&x| x == 0xa5));
    }
}

#[test]
fn empty_chunks_fill_only_selected_columns_in_a_padded_cube() {
    use om_file_format_core::OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16;

    // Three rows of five values, chunked 1 by 2. Selecting one column skips
    // two chunks between each pair of selected chunks.
    let record = float_record(20, COMPRESSION_PFOR_DELTA2D_INT16);
    let plan = ReadPlan::new(
        VariableView::parse(&record).unwrap(),
        &[0..3, 1..2],
        &[1, 1],
        &[5, 3],
        IoLimits::default(),
    )
    .unwrap();
    let lut = slots(&[3; 10]);
    let read = plan.index_reads().next().unwrap();
    let batch = read.batches(&lut).unwrap().next().unwrap().unwrap();
    let mut out = [7f32; 15];
    let mut scratch = Scratch::new(plan.buffer_size() + 1).unwrap();
    assert_eq!(
        batch.decode_with_buffer(&[], &mut out, &mut scratch.as_mut_slice()[1..]),
        Err(ERROR_INVALID_PARAMETER)
    );
    assert_eq!(out, [7.; 15]);
    batch.decode(&[], &mut out, &mut scratch).unwrap();
    for (i, value) in out.into_iter().enumerate() {
        let expected = if matches!(i, 4 | 7 | 10) {
            f32::NAN
        } else {
            7.
        };
        assert_eq!(value.to_bits(), expected.to_bits());
    }
}

#[test]
fn selected_columns_accumulate_across_skipped_planes() {
    // One 4-D chunk with a constant vertical delta in each column.
    let mut record = vec![15, 2, 0, 0, 0, 0, 0, 0];
    for word in [128u64, 1024, 4, 0, 3, 5, 7, 32, 3, 5, 7, 32] {
        record.extend(word.to_le_bytes());
    }
    let deltas: Vec<u16> = (0..3 * 5 * 7 * 32).map(|i| i % 32 + 1).collect();
    let mut payload = vec![0; deltas.len() * 3];
    let len = vp4::encode(
        &deltas,
        Layout::Vertical128,
        vp4::Transform::Delta,
        &mut payload,
    )
    .unwrap();
    let index = slots(&[0, len as u64]);
    for columns in [3..27, 0..31, 1..32, 0..32] {
        let plan = ReadPlan::contiguous(
            VariableView::parse(&record).unwrap(),
            &[1..3, 1..4, 2..6, columns.clone()],
            IoLimits::default(),
        )
        .unwrap();
        let read = plan.index_reads().next().unwrap();
        let batch = read.batches(&index).unwrap().next().unwrap().unwrap();
        let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
        let mut output = vec![0u16; plan.output_len()];
        batch
            .decode(&payload[..len], &mut output, &mut scratch)
            .unwrap();
        let mut actual = output.into_iter();
        for a in 1..3 {
            for b in 1..4 {
                for y in 2..6 {
                    let row = (a * 5 + b) * 7 + y;
                    for x in columns.clone() {
                        assert_eq!(actual.next(), Some((row + 1) * (x as u16 + 1)));
                    }
                }
            }
        }
        assert_eq!(actual.next(), None);
    }
}
