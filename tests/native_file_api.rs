mod support;

use om_file_format_core::api::{
    array_variable_size, header_kind, read_trailer, write_array_variable, write_header,
    write_trailer, ArrayMetadata, Compression, DataType, Decoder, Encoder, Error, HeaderKind,
    Trailer, Variable, HEADER_WRITE_SIZE, TRAILER_SIZE,
};
use support::fixture;

fn array_variable(
    dimensions: &[usize],
    chunks: &[usize],
    compression: Compression,
    scale_factor: f32,
    add_offset: f32,
) -> Variable {
    let mut bytes = vec![0; array_variable_size(0, 0, dimensions.len()).unwrap()];
    write_array_variable(
        &mut bytes,
        ArrayMetadata {
            name: b"",
            children: &[],
            data_type: DataType::FloatArray,
            compression,
            scale_factor,
            add_offset,
            dimensions,
            chunks,
            lut_size: 64,
            lut_offset: 128,
        },
    )
    .unwrap();
    Variable::parse(bytes).unwrap()
}

fn typed_array_variable(
    dimensions: &[usize],
    chunks: &[usize],
    data_type: DataType,
    compression: Compression,
) -> Variable {
    let mut bytes = vec![0; array_variable_size(0, 0, dimensions.len()).unwrap()];
    write_array_variable(
        &mut bytes,
        ArrayMetadata {
            name: b"",
            children: &[],
            data_type,
            compression,
            scale_factor: 1.0,
            add_offset: 0.0,
            dimensions,
            chunks,
            lut_size: 64,
            lut_offset: 128,
        },
    )
    .unwrap();
    Variable::parse(bytes).unwrap()
}

#[test]
fn safe_header_trailer_and_metadata_match_canonical_wire_fixtures() {
    let (header_cursor, header) = fixture("header_v3");
    assert_eq!(header_cursor, HEADER_WRITE_SIZE);
    let mut actual_header = [0u8; HEADER_WRITE_SIZE];
    write_header(&mut actual_header).unwrap();
    assert_eq!(actual_header, header.as_slice());
    assert_eq!(header_kind(&actual_header).unwrap(), HeaderKind::Trailer);

    let (trailer_cursor, trailer) = fixture("trailer_100_200");
    assert_eq!(trailer_cursor, TRAILER_SIZE);
    let mut actual_trailer = [0u8; TRAILER_SIZE];
    write_trailer(
        &mut actual_trailer,
        Trailer {
            root_offset: 100,
            root_size: 200,
        },
    )
    .unwrap();
    assert_eq!(actual_trailer, trailer.as_slice());
    assert_eq!(
        read_trailer(&actual_trailer).unwrap(),
        Trailer {
            root_offset: 100,
            root_size: 200
        }
    );

    for truncated in 0..HEADER_WRITE_SIZE {
        assert!(header_kind(&actual_header[..truncated]).is_err());
    }
    for truncated in 0..TRAILER_SIZE {
        assert!(read_trailer(&actual_trailer[..truncated]).is_err());
    }
}

#[test]
fn safe_encoder_decoder_round_trip_handles_edges_partials_and_strides() {
    let dimensions = [259usize, 263usize];
    let chunks = [128usize, 128usize];
    let input: Vec<f32> = (0..dimensions[0] * dimensions[1])
        .map(|index| {
            let row = index / dimensions[1];
            let column = index % dimensions[1];
            row as f32 * 0.25 + column as f32 * 0.03125
        })
        .collect();
    let encoder = Encoder::new(
        &dimensions,
        &chunks,
        Compression::PforDelta2dInt16,
        DataType::FloatArray,
        10.0,
        -2.0,
    )
    .unwrap();
    let mut compressed = Vec::new();
    let mut offsets = vec![0usize];
    let mut scratch = encoder.make_chunk_buffer();
    for chunk in 0..encoder.chunk_count() {
        let mut slot = vec![0; encoder.compressed_chunk_buffer_size()];
        let len = encoder
            .compress_chunk(
                &input,
                &dimensions,
                &[0, 0],
                &dimensions,
                chunk,
                chunk,
                &mut slot,
                &mut scratch,
            )
            .unwrap();
        compressed.extend_from_slice(&slot[..len]);
        offsets.push(compressed.len());
    }

    let variable = array_variable(
        &dimensions,
        &chunks,
        Compression::PforDelta2dInt16,
        10.0,
        -2.0,
    );
    let read = [120..139, 121..143];
    let decoder = Decoder::new(
        &variable,
        &read,
        Some(&[3, 5]),
        Some(&[25, 32]),
        0,
        usize::MAX,
    )
    .unwrap();
    let mut output = vec![0.0f32; decoder.output_len()];
    let mut decode_scratch = decoder.make_chunk_buffer();
    decoder
        .decode_chunks(
            0..encoder.chunk_count(),
            &compressed[offsets[0]..*offsets.last().unwrap()],
            &mut output,
            &mut decode_scratch,
        )
        .unwrap();

    let mut quantized = vec![0i16; input.len()];
    let mut restored = vec![0.0f32; input.len()];
    om_file_format_core::om_common_copy_float_to_int16(&input, &mut quantized, 10.0, -2.0);
    om_file_format_core::om_common_copy_int16_to_float(&quantized, &mut restored, 10.0, -2.0);
    for row in 0..19 {
        let source = (120 + row) * dimensions[1] + 121;
        let destination = (3 + row) * 32 + 5;
        assert_eq!(
            &output[destination..destination + 22],
            &restored[source..source + 22]
        );
    }
}

#[test]
fn safe_api_rejects_wrong_types_shapes_buffers_and_malformed_metadata() {
    assert_eq!(
        Encoder::new(
            &[4, 4],
            &[5, 4],
            Compression::PforDelta2d,
            DataType::FloatArray,
            1.0,
            0.0
        )
        .unwrap_err(),
        Error::InvalidChunkDimensions
    );
    assert!(matches!(
        Variable::parse(vec![DataType::FloatArray as u8, 0, 0]),
        Err(Error::OutOfBounds)
    ));
    let variable = array_variable(&[4, 4], &[2, 2], Compression::PforDelta2d, 1.0, 0.0);
    assert_eq!(
        Decoder::new(&variable, &[0..5, 0..4], None, None, 0, 1024).unwrap_err(),
        Error::InvalidReadCount
    );
}

fn assert_compressed_truncations<T>(input: &[T], data_type: DataType, compression: Compression)
where
    T: om_file_format_core::api::ArrayElement + Copy + PartialEq + core::fmt::Debug,
{
    let dimensions = [input.len()];
    let chunks = dimensions;
    let encoder = Encoder::new(&dimensions, &chunks, compression, data_type, 1.0, 0.0).unwrap();
    let mut compressed = vec![0; encoder.compressed_chunk_buffer_size()];
    let mut encode_scratch = encoder.make_chunk_buffer();
    let compressed_len = encoder
        .compress_chunk(
            input,
            &dimensions,
            &[0],
            &dimensions,
            0,
            0,
            &mut compressed,
            &mut encode_scratch,
        )
        .unwrap();
    compressed.truncate(compressed_len);

    let variable = typed_array_variable(&dimensions, &chunks, data_type, compression);
    let decoder = Decoder::new(&variable, &[0..input.len()], None, None, 0, usize::MAX).unwrap();
    let mut scratch = decoder.make_chunk_buffer();
    let mut output = input.to_vec();
    decoder
        .decode_chunks(0..1, &compressed, &mut output, &mut scratch)
        .unwrap();
    assert_eq!(output, input);

    for end in 0..compressed.len() {
        let mut output = input.to_vec();
        let before = output.clone();
        assert!(
            decoder
                .decode_chunks(0..1, &compressed[..end], &mut output, &mut scratch)
                .is_err(),
            "accepted {data_type:?}/{compression:?} truncation {end}/{}",
            compressed.len()
        );
        assert_eq!(output, before);
    }
}

#[test]
fn safe_decoder_rejects_every_compressed_byte_truncation_before_writing() {
    let i16_values = (0..257)
        .map(|index| {
            if index % 41 == 0 {
                16_000
            } else {
                (index as i16).wrapping_mul(13)
            }
        })
        .collect::<Vec<_>>();
    assert_compressed_truncations(&i16_values, DataType::Int16Array, Compression::PforDelta2d);

    let f32_values = (0..257)
        .map(|index| f32::from_bits(0x3f80_0000u32.wrapping_add(index * 17)))
        .collect::<Vec<_>>();
    assert_compressed_truncations(&f32_values, DataType::FloatArray, Compression::FpxXor2d);

    let f64_values = (0..257)
        .map(|index| f64::from_bits(0x3ff0_0000_0000_0000u64.wrapping_add(index as u64 * 17)))
        .collect::<Vec<_>>();
    assert_compressed_truncations(&f64_values, DataType::DoubleArray, Compression::FpxXor2d);
}
