//! Stable, standalone native benchmark inventory.
//!
//! This executable deliberately uses no Criterion or C dependency.

use om_file_format_core as common;
use om_file_format_core::api::{
    array_variable_size, write_array_variable, ArrayMetadata, Compression, DataType, Decoder,
    Encoder, Variable,
};
use om_file_format_core::benchmark_support as support;
use om_file_format_core::{bitpack_, delta2d, fp, vp4};
use std::cell::Cell;
use std::hint::black_box;
use std::time::{Duration, Instant};

const DEFAULT_SAMPLES: usize = 7;
const DEFAULT_SAMPLE_MS: u64 = 20;
const MAX_ITERS: u64 = 1 << 20;

#[derive(Debug)]
struct Config {
    samples: usize,
    sample_time: Duration,
    filter: Option<String>,
}

#[derive(Debug)]
struct ResultRow {
    name: String,
    rust_ns: f64,
    checksum: u64,
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn config() -> Config {
    Config {
        samples: env_usize("OM_BENCH_SAMPLES", DEFAULT_SAMPLES).max(5),
        sample_time: Duration::from_millis(env_usize(
            "OM_BENCH_SAMPLE_MS",
            DEFAULT_SAMPLE_MS as usize,
        ) as u64),
        filter: std::env::var("OM_BENCH_FILTER")
            .ok()
            .filter(|value| !value.is_empty()),
    }
}

fn enabled(config: &Config, name: &str) -> bool {
    config
        .filter
        .as_ref()
        .is_none_or(|filter| name.contains(filter) || filter.contains(name))
}

fn time_iterations(operation: &mut impl FnMut() -> usize, iterations: u64) -> Duration {
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(operation());
    }
    start.elapsed()
}

fn calibrate(operation: &mut impl FnMut() -> usize, target: Duration) -> u64 {
    let mut iterations = 1;
    loop {
        let elapsed = time_iterations(operation, iterations);
        if elapsed >= target || iterations >= MAX_ITERS {
            return iterations;
        }
        let multiplier = (target.as_nanos() / elapsed.as_nanos().max(1)).clamp(2, 16) as u64;
        iterations = iterations.saturating_mul(multiplier).min(MAX_ITERS);
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn measure(
    config: &Config,
    rows: &mut Vec<ResultRow>,
    name: &str,
    mut operation: impl FnMut() -> usize,
    mut checksum: impl FnMut() -> u64,
) {
    if !enabled(config, name) {
        return;
    }
    for _ in 0..3 {
        black_box(operation());
    }
    let iterations = calibrate(&mut operation, config.sample_time);
    let mut samples = Vec::with_capacity(config.samples);
    let mut expected_checksum = None;
    for sample in 0..config.samples {
        let elapsed = time_iterations(&mut operation, iterations);
        let checksum = black_box(checksum());
        assert_eq!(
            *expected_checksum.get_or_insert(checksum),
            checksum,
            "{name}: unstable native output"
        );
        let rust_ns = elapsed.as_secs_f64() * 1.0e9 / iterations as f64;
        println!(
            "SAMPLE name={name} index={} iterations={iterations} rust_ns={rust_ns:.3} checksum={checksum:016x}",
            sample + 1
        );
        samples.push(rust_ns);
    }
    let rust_ns = median(&mut samples);
    let checksum = expected_checksum.unwrap();
    println!("RESULT name={name} rust_median_ns={rust_ns:.3} checksum={checksum:016x}");
    rows.push(ResultRow {
        name: name.to_owned(),
        rust_ns,
        checksum,
    });
}

fn measure_reset(
    config: &Config,
    rows: &mut Vec<ResultRow>,
    name: &str,
    mut reset: impl FnMut(),
    mut operation: impl FnMut() -> usize,
    mut checksum: impl FnMut() -> u64,
) {
    if !enabled(config, name) {
        return;
    }
    let mut timed = || {
        reset();
        operation()
    };
    for _ in 0..3 {
        black_box(timed());
    }
    let iterations = calibrate(&mut timed, config.sample_time);
    let mut samples = Vec::with_capacity(config.samples);
    let mut expected_checksum = None;
    for sample in 0..config.samples {
        reset();
        let elapsed = time_iterations(&mut operation, iterations);
        let checksum = black_box(checksum());
        assert_eq!(
            *expected_checksum.get_or_insert(checksum),
            checksum,
            "{name}: unstable native output"
        );
        let rust_ns = elapsed.as_secs_f64() * 1.0e9 / iterations as f64;
        println!(
            "SAMPLE name={name} index={} iterations={iterations} rust_ns={rust_ns:.3} checksum={checksum:016x}",
            sample + 1
        );
        samples.push(rust_ns);
    }
    let rust_ns = median(&mut samples);
    let checksum = expected_checksum.unwrap();
    println!("RESULT name={name} rust_median_ns={rust_ns:.3} checksum={checksum:016x}");
    rows.push(ResultRow {
        name: name.to_owned(),
        rust_ns,
        checksum,
    });
}

fn bench_horizontal(config: &Config, rows: &mut Vec<ResultRow>) {
    for width in 0..=32 {
        let input = support::bitpack_u32_corpus(support::BITPACK_BLOCKS * 32, width);
        let encoded_len = input.len() * width as usize / 8;
        let mut encoded = vec![0u8; encoded_len + 32];
        let mut decoded = vec![0u32; input.len()];
        let input_ptr = input.as_ptr();
        let encoded_ptr = encoded.as_mut_ptr();
        let decoded_ptr = decoded.as_mut_ptr();
        let count = input.len();

        let pack_name = format!("bitpack/horizontal/pack/b{width:02}");
        measure(
            config,
            rows,
            &pack_name,
            || unsafe {
                bitpack_::bitpack32(input_ptr, count, encoded_ptr, width).offset_from(encoded_ptr)
                    as usize
            },
            || unsafe {
                support::checksum_bytes(std::slice::from_raw_parts(encoded_ptr, encoded_len))
            },
        );

        unsafe {
            bitpack_::bitpack32(input_ptr, count, encoded_ptr, width);
        }
        let unpack_name = format!("bitpack/horizontal/unpack/b{width:02}");
        measure(
            config,
            rows,
            &unpack_name,
            || unsafe {
                bitpack_::bitunpack32(encoded_ptr, count, decoded_ptr, width)
                    .offset_from(encoded_ptr) as usize
            },
            || unsafe { support::checksum_u32(std::slice::from_raw_parts(decoded_ptr, count)) },
        );
        if enabled(config, &unpack_name) {
            assert_eq!(decoded, input, "{unpack_name}");
        }
    }
}

fn bench_vertical32(config: &Config, rows: &mut Vec<ResultRow>) {
    let blocks = support::BITPACK_BLOCKS / 4;
    for width in 0..=32 {
        let input = support::bitpack_u32_corpus(blocks * 128, width);
        let block_bytes = width as usize * 16;
        let encoded_len = blocks * block_bytes;
        let mut encoded = vec![0u8; encoded_len + 32];
        let mut decoded = vec![0u32; input.len()];
        let input_ptr = input.as_ptr();
        let encoded_ptr = encoded.as_mut_ptr();
        let decoded_ptr = decoded.as_mut_ptr();

        let pack_name = format!("bitpack/vertical32/pack/b{width:02}");
        measure(
            config,
            rows,
            &pack_name,
            || unsafe {
                for block in 0..blocks {
                    bitpack_::bitpack128v32(
                        input_ptr.add(block * 128),
                        encoded_ptr.add(block * block_bytes),
                        width,
                    );
                }
                encoded_len
            },
            || unsafe {
                support::checksum_bytes(std::slice::from_raw_parts(encoded_ptr, encoded_len))
            },
        );

        // Focused unpack runs skip the timed pack workload, so establish the
        // validated input stream independently of the filter.
        for block in 0..blocks {
            unsafe {
                bitpack_::bitpack128v32(
                    input_ptr.add(block * 128),
                    encoded_ptr.add(block * block_bytes),
                    width,
                );
            }
        }
        let unpack_name = format!("bitpack/vertical32/unpack/b{width:02}");
        measure(
            config,
            rows,
            &unpack_name,
            || unsafe {
                for block in 0..blocks {
                    bitpack_::bitunpack128v32(
                        encoded_ptr.add(block * block_bytes),
                        decoded_ptr.add(block * 128),
                        width,
                    );
                }
                encoded_len
            },
            || unsafe {
                support::checksum_u32(std::slice::from_raw_parts(decoded_ptr, input.len()))
            },
        );
        if enabled(config, &unpack_name) {
            assert_eq!(decoded, input, "{unpack_name}");
        }
    }
}

fn bench_vertical16(config: &Config, rows: &mut Vec<ResultRow>) {
    let blocks = support::BITPACK_BLOCKS / 4;
    for width in 0..=16 {
        let input = support::bitpack_u16_corpus(blocks * 128, width);
        let block_bytes = width as usize * 16;
        let encoded_len = blocks * block_bytes;
        let mut encoded = vec![0u8; encoded_len + 32];
        let mut decoded = vec![0u16; input.len()];
        let input_ptr = input.as_ptr();
        let encoded_ptr = encoded.as_mut_ptr();
        let decoded_ptr = decoded.as_mut_ptr();

        let pack_name = format!("bitpack/vertical16/pack/b{width:02}");
        measure(
            config,
            rows,
            &pack_name,
            || unsafe {
                for block in 0..blocks {
                    bitpack_::bitpack128v16(
                        input_ptr.add(block * 128),
                        encoded_ptr.add(block * block_bytes),
                        width,
                    );
                }
                encoded_len
            },
            || unsafe {
                support::checksum_bytes(std::slice::from_raw_parts(encoded_ptr, encoded_len))
            },
        );

        // Focused unpack runs skip the timed pack workload, so establish the
        // validated input stream independently of the filter.
        for block in 0..blocks {
            unsafe {
                bitpack_::bitpack128v16(
                    input_ptr.add(block * 128),
                    encoded_ptr.add(block * block_bytes),
                    width,
                );
            }
        }
        let unpack_name = format!("bitpack/vertical16/unpack/b{width:02}");
        measure(
            config,
            rows,
            &unpack_name,
            || unsafe {
                for block in 0..blocks {
                    bitpack_::bitunpack128v16(
                        encoded_ptr.add(block * block_bytes),
                        decoded_ptr.add(block * 128),
                        width,
                    );
                }
                encoded_len
            },
            || unsafe {
                support::checksum_u16(std::slice::from_raw_parts(decoded_ptr, input.len()))
            },
        );
        if enabled(config, &unpack_name) {
            assert_eq!(decoded, input, "{unpack_name}");
        }
    }
}

fn bench_vp4_u32(config: &Config, rows: &mut Vec<ResultRow>, kind: &str) {
    let input = support::vp4_u32_corpus(kind);
    let count = input.len();
    let mut encoded = vec![0u8; count * 5 + 1024];
    let mut decoded = vec![0u32; count + 128];
    let input_ptr = input.as_ptr();
    let encoded_ptr = encoded.as_mut_ptr();
    let decoded_ptr = decoded.as_mut_ptr();
    let encoded_len = unsafe { vp4::p4nzenc128v32(input_ptr, count, encoded_ptr) };

    let encode_name = format!("vp4/{kind}/encode");
    measure(
        config,
        rows,
        &encode_name,
        || unsafe { vp4::p4nzenc128v32(input_ptr, count, encoded_ptr) },
        || unsafe { support::checksum_bytes(std::slice::from_raw_parts(encoded_ptr, encoded_len)) },
    );
    let decode_name = format!("vp4/{kind}/decode");
    measure(
        config,
        rows,
        &decode_name,
        || unsafe { vp4::p4nzdec128v32(encoded_ptr, count, decoded_ptr) },
        || unsafe { support::checksum_u32(std::slice::from_raw_parts(decoded_ptr, count)) },
    );
    if enabled(config, &decode_name) {
        assert_eq!(&decoded[..count], input, "{decode_name}");
    }
}

fn bench_vp4_representative(config: &Config, rows: &mut Vec<ResultRow>) {
    let input16 = support::representative_u16_values();
    let count16 = input16.len();
    let mut encoded16 = vec![0u8; count16 * 3 + 1024];
    let mut decoded16 = vec![0u16; count16 + 128];
    let input16_ptr = input16.as_ptr();
    let encoded16_ptr = encoded16.as_mut_ptr();
    let decoded16_ptr = decoded16.as_mut_ptr();
    let encoded16_len = unsafe { vp4::p4nzenc128v16(input16_ptr, count16, encoded16_ptr) };
    measure(
        config,
        rows,
        "vp4/u16-representative/encode",
        || unsafe { vp4::p4nzenc128v16(input16_ptr, count16, encoded16_ptr) },
        || unsafe {
            support::checksum_bytes(std::slice::from_raw_parts(encoded16_ptr, encoded16_len))
        },
    );
    measure(
        config,
        rows,
        "vp4/u16-representative/decode",
        || unsafe { vp4::p4nzdec128v16(encoded16_ptr, count16, decoded16_ptr) },
        || unsafe { support::checksum_u16(std::slice::from_raw_parts(decoded16_ptr, count16)) },
    );
    if enabled(config, "vp4/u16-representative/decode") {
        assert_eq!(&decoded16[..count16], input16);
    }

    let input32 = support::representative_u32_values();
    let count32 = input32.len();
    let mut encoded32 = vec![0u8; count32 * 5 + 1024];
    let mut decoded32 = vec![0u32; count32 + 128];
    let input32_ptr = input32.as_ptr();
    let encoded32_ptr = encoded32.as_mut_ptr();
    let decoded32_ptr = decoded32.as_mut_ptr();
    let encoded32_len = unsafe { vp4::p4nzenc128v32(input32_ptr, count32, encoded32_ptr) };
    measure(
        config,
        rows,
        "vp4/u32-representative/encode",
        || unsafe { vp4::p4nzenc128v32(input32_ptr, count32, encoded32_ptr) },
        || unsafe {
            support::checksum_bytes(std::slice::from_raw_parts(encoded32_ptr, encoded32_len))
        },
    );
    measure(
        config,
        rows,
        "vp4/u32-representative/decode",
        || unsafe { vp4::p4nzdec128v32(encoded32_ptr, count32, decoded32_ptr) },
        || unsafe { support::checksum_u32(std::slice::from_raw_parts(decoded32_ptr, count32)) },
    );
    if enabled(config, "vp4/u32-representative/decode") {
        assert_eq!(&decoded32[..count32], input32);
    }
}

fn bench_fp(config: &Config, rows: &mut Vec<ResultRow>) {
    let input: Vec<u32> = support::fp32_corpus()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let count = input.len();
    let mut encoded = vec![0u8; count * 5 + 1024];
    let mut decoded = vec![0u32; count];
    let input_ptr = input.as_ptr();
    let encoded_ptr = encoded.as_mut_ptr();
    let decoded_ptr = decoded.as_mut_ptr();
    let encoded_len = unsafe { fp::fpxenc32(input_ptr, count, encoded_ptr, 0) };

    measure(
        config,
        rows,
        "fp/f32/encode",
        || unsafe { fp::fpxenc32(input_ptr, count, encoded_ptr, 0) },
        || unsafe { support::checksum_bytes(std::slice::from_raw_parts(encoded_ptr, encoded_len)) },
    );

    let blocks = count / 128;
    let mut packed = vec![0u32; count];
    let packed_ptr = packed.as_mut_ptr();
    measure(
        config,
        rows,
        "fp/f32/decode-vp4-only",
        || unsafe {
            let mut cursor = encoded_ptr.cast_const();
            for block in 0..blocks {
                cursor = vp4::p4dec128v32(cursor.add(1), 128, packed_ptr.add(block * 128));
            }
            cursor.offset_from(encoded_ptr) as usize
        },
        || unsafe { support::checksum_u32(std::slice::from_raw_parts(packed_ptr, count)) },
    );

    let mut no_exception_offsets = Vec::new();
    let mut bitmap_offsets = Vec::new();
    let mut cursor = encoded_ptr.cast_const();
    let mut scratch = [0u32; 128];
    for _ in 0..blocks {
        let header = unsafe { *cursor.add(1) };
        let offset = unsafe { cursor.add(1).offset_from(encoded_ptr) as usize };
        if header & 0xc0 == 0 {
            no_exception_offsets.push(offset);
        } else if header & 0xc0 == 0x80 {
            bitmap_offsets.push(offset);
        }
        cursor = unsafe { vp4::p4dec128v32(cursor.add(1), 128, scratch.as_mut_ptr()) };
    }
    for (mode, offsets) in [
        ("no-exception", no_exception_offsets),
        ("bitmap", bitmap_offsets),
    ] {
        let values = offsets.len() * 128;
        let mut mode_output = vec![0u32; values];
        let mode_ptr = mode_output.as_mut_ptr();
        measure(
            config,
            rows,
            &format!("fp/f32/decode-vp4-{mode}"),
            || unsafe {
                for (block, &offset) in offsets.iter().enumerate() {
                    vp4::p4dec128v32(encoded_ptr.add(offset), 128, mode_ptr.add(block * 128));
                }
                values
            },
            || unsafe { support::checksum_u32(std::slice::from_raw_parts(mode_ptr, values)) },
        );
    }

    measure(
        config,
        rows,
        "fp/f32/decode",
        || unsafe { fp::fpxdec32(encoded_ptr, count, decoded_ptr, 0) },
        || unsafe { support::checksum_u32(std::slice::from_raw_parts(decoded_ptr, count)) },
    );
    if enabled(config, "fp/f32/decode") {
        assert_eq!(decoded, input);
    }

    let input64: Vec<u64> = support::fp64_corpus()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    let count64 = input64.len();
    let mut encoded64 = vec![0u8; count64 * 9 + 1024];
    let mut decoded64 = vec![0u64; count64];
    let input64_ptr = input64.as_ptr();
    let encoded64_ptr = encoded64.as_mut_ptr();
    let decoded64_ptr = decoded64.as_mut_ptr();
    let encoded64_len = unsafe { fp::fpxenc64(input64_ptr, count64, encoded64_ptr, 0) };

    measure(
        config,
        rows,
        "fp/f64/encode",
        || unsafe { fp::fpxenc64(input64_ptr, count64, encoded64_ptr, 0) },
        || unsafe {
            support::checksum_bytes(std::slice::from_raw_parts(encoded64_ptr, encoded64_len))
        },
    );

    let blocks64 = count64 / 128;
    let mut packed64 = vec![0u64; count64];
    let packed64_ptr = packed64.as_mut_ptr();
    measure(
        config,
        rows,
        "fp/f64/decode-vp4-only",
        || unsafe {
            let mut cursor = encoded64_ptr.cast_const();
            for block in 0..blocks64 {
                cursor = vp4::p4dec128v64(cursor.add(1), 128, packed64_ptr.add(block * 128));
            }
            cursor.offset_from(encoded64_ptr) as usize
        },
        || unsafe { support::checksum_u64(std::slice::from_raw_parts(packed64_ptr, count64)) },
    );
    measure(
        config,
        rows,
        "fp/f64/decode",
        || unsafe { fp::fpxdec64(encoded64_ptr, count64, decoded64_ptr, 0) },
        || unsafe { support::checksum_u64(std::slice::from_raw_parts(decoded64_ptr, count64)) },
    );
    if enabled(config, "fp/f64/decode") {
        assert_eq!(decoded64, input64);
    }
}

fn bench_delta2d(config: &Config, rows: &mut Vec<ResultRow>) {
    for &(shape, rows_count, columns) in &[
        ("square", 128usize, 128usize),
        ("wide", 32, 512),
        ("narrow", 512, 32),
    ] {
        let len = rows_count * columns;
        macro_rules! integer {
            ($kind:literal, $ty:ty, $encode:path, $decode:path, $checksum:path) => {{
                let original: Vec<$ty> = (0..len)
                    .map(|index| {
                        ((index / columns) as i64 * 7 + (index % columns) as i64 * 3) as $ty
                    })
                    .collect();
                for &(direction, encoded_start) in &[("encode", false), ("decode", true)] {
                    let mut initial = original.clone();
                    if encoded_start {
                        unsafe { $encode(rows_count, columns, &mut initial) };
                    }
                    let mut buffer = initial.clone();
                    let initial_ptr = initial.as_ptr();
                    let buffer_ptr = buffer.as_mut_ptr();
                    let name = format!("delta2d/{}/{direction}/{shape}", $kind);
                    measure_reset(
                        config,
                        rows,
                        &name,
                        || unsafe { core::ptr::copy_nonoverlapping(initial_ptr, buffer_ptr, len) },
                        || unsafe {
                            let values = std::slice::from_raw_parts_mut(buffer_ptr, len);
                            if encoded_start {
                                $decode(rows_count, columns, values);
                            } else {
                                $encode(rows_count, columns, values);
                            }
                            len
                        },
                        || unsafe { $checksum(std::slice::from_raw_parts(buffer_ptr, len)) },
                    );
                }
            }};
        }
        integer!(
            "i16",
            i16,
            delta2d::delta2d_encode16,
            delta2d::delta2d_decode16,
            support::checksum_i16
        );
        integer!(
            "i32",
            i32,
            delta2d::delta2d_encode32,
            delta2d::delta2d_decode32,
            support::checksum_i32
        );
        integer!(
            "i8",
            i8,
            delta2d::delta2d_encode8,
            delta2d::delta2d_decode8,
            support::checksum_i8
        );
        integer!(
            "i64",
            i64,
            delta2d::delta2d_encode64,
            delta2d::delta2d_decode64,
            support::checksum_i64
        );

        let original = support::smooth_f32(rows_count, columns);
        for &(direction, encoded_start) in &[("encode", false), ("decode", true)] {
            let mut initial = original.clone();
            if encoded_start {
                unsafe { delta2d::delta2d_encode_xor(rows_count, columns, &mut initial) };
            }
            let mut buffer = initial.clone();
            let initial_ptr = initial.as_ptr();
            let buffer_ptr = buffer.as_mut_ptr();
            let name = format!("delta2d/f32-xor/{direction}/{shape}");
            measure_reset(
                config,
                rows,
                &name,
                || unsafe { core::ptr::copy_nonoverlapping(initial_ptr, buffer_ptr, len) },
                || unsafe {
                    let values = std::slice::from_raw_parts_mut(buffer_ptr, len);
                    if encoded_start {
                        delta2d::delta2d_decode_xor(rows_count, columns, values);
                    } else {
                        delta2d::delta2d_encode_xor(rows_count, columns, values);
                    }
                    len
                },
                || unsafe { support::checksum_f32(std::slice::from_raw_parts(buffer_ptr, len)) },
            );
        }

        let original64: Vec<f64> = original
            .into_iter()
            .enumerate()
            .map(|(index, value)| value as f64 + index as f64 * 1.0e-10)
            .collect();
        for &(direction, encoded_start) in &[("encode", false), ("decode", true)] {
            let mut initial = original64.clone();
            if encoded_start {
                unsafe { delta2d::delta2d_encode_xor_double(rows_count, columns, &mut initial) };
            }
            let mut buffer = initial.clone();
            let initial_ptr = initial.as_ptr();
            let buffer_ptr = buffer.as_mut_ptr();
            let name = format!("delta2d/f64-xor-legacy/{direction}/{shape}");
            measure_reset(
                config,
                rows,
                &name,
                || unsafe { core::ptr::copy_nonoverlapping(initial_ptr, buffer_ptr, len) },
                || unsafe {
                    let values = std::slice::from_raw_parts_mut(buffer_ptr, len);
                    if encoded_start {
                        delta2d::delta2d_decode_xor_double(rows_count, columns, values);
                    } else {
                        delta2d::delta2d_encode_xor_double(rows_count, columns, values);
                    }
                    len
                },
                || unsafe { support::checksum_f64(std::slice::from_raw_parts(buffer_ptr, len)) },
            );
        }
    }
}

fn bench_conversion_and_copy(config: &Config, rows: &mut Vec<ResultRow>) {
    let count = support::CODEC_VALUES;
    let input: Vec<f32> = (0..count)
        .map(|index| (index as f32 * 0.125).sin() * 1000.0)
        .collect();
    let input_ptr = input.as_ptr();

    let mut i16_values = vec![0i16; count];
    let i16_ptr = i16_values.as_mut_ptr();
    measure(
        config,
        rows,
        "conversion/f32-to-i16",
        || unsafe {
            common::om_common_copy_float_to_int16(
                std::slice::from_raw_parts(input_ptr, count),
                std::slice::from_raw_parts_mut(i16_ptr, count),
                10.0,
                -2.0,
            );
            count
        },
        || unsafe { support::checksum_i16(std::slice::from_raw_parts(i16_ptr, count)) },
    );
    common::om_common_copy_float_to_int16(&input, &mut i16_values, 10.0, -2.0);

    let mut f32_values = vec![0.0f32; count];
    let f32_ptr = f32_values.as_mut_ptr();
    measure(
        config,
        rows,
        "conversion/i16-to-f32",
        || unsafe {
            common::om_common_copy_int16_to_float(
                std::slice::from_raw_parts(i16_ptr, count),
                std::slice::from_raw_parts_mut(f32_ptr, count),
                10.0,
                -2.0,
            );
            count
        },
        || unsafe { support::checksum_f32(std::slice::from_raw_parts(f32_ptr, count)) },
    );

    let mut i32_values = vec![0i32; count];
    let i32_ptr = i32_values.as_mut_ptr();
    measure(
        config,
        rows,
        "conversion/f32-to-i32",
        || unsafe {
            common::om_common_copy_float_to_int32(
                std::slice::from_raw_parts(input_ptr, count),
                std::slice::from_raw_parts_mut(i32_ptr, count),
                10.0,
                -2.0,
            );
            count
        },
        || unsafe { support::checksum_i32(std::slice::from_raw_parts(i32_ptr, count)) },
    );
    common::om_common_copy_float_to_int32(&input, &mut i32_values, 10.0, -2.0);
    measure(
        config,
        rows,
        "conversion/i32-to-f32",
        || unsafe {
            common::om_common_copy_int32_to_float(
                std::slice::from_raw_parts(i32_ptr, count),
                std::slice::from_raw_parts_mut(f32_ptr, count),
                10.0,
                -2.0,
            );
            count
        },
        || unsafe { support::checksum_f32(std::slice::from_raw_parts(f32_ptr, count)) },
    );

    let input64: Vec<f64> = input.iter().map(|&value| f64::from(value)).collect();
    let input64_ptr = input64.as_ptr();
    let mut i64_values = vec![0i64; count];
    let i64_ptr = i64_values.as_mut_ptr();
    measure(
        config,
        rows,
        "conversion/f64-to-i64-uncommon",
        || unsafe {
            common::om_common_copy_double_to_int64(
                std::slice::from_raw_parts(input64_ptr, count),
                std::slice::from_raw_parts_mut(i64_ptr, count),
                10.0,
                -2.0,
            );
            count
        },
        || unsafe { support::checksum_i64(std::slice::from_raw_parts(i64_ptr, count)) },
    );
    common::om_common_copy_double_to_int64(&input64, &mut i64_values, 10.0, -2.0);
    let mut f64_values = vec![0.0f64; count];
    let f64_ptr = f64_values.as_mut_ptr();
    measure(
        config,
        rows,
        "conversion/i64-to-f64-uncommon",
        || unsafe {
            common::om_common_copy_int64_to_double(
                std::slice::from_raw_parts(i64_ptr, count),
                std::slice::from_raw_parts_mut(f64_ptr, count),
                10.0,
                -2.0,
            );
            count
        },
        || unsafe { support::checksum_f64(std::slice::from_raw_parts(f64_ptr, count)) },
    );

    let log_input: Vec<f32> = input.iter().map(|value| value.abs() * 0.01).collect();
    let log_input_ptr = log_input.as_ptr();
    let mut log_values = vec![0i16; count];
    let log_ptr = log_values.as_mut_ptr();
    measure(
        config,
        rows,
        "conversion/f32-to-i16-log10-uncommon",
        || unsafe {
            common::om_common_copy_float_to_int16_log10(
                std::slice::from_raw_parts(log_input_ptr, count),
                std::slice::from_raw_parts_mut(log_ptr, count),
                100.0,
            );
            count
        },
        || unsafe { support::checksum_i16(std::slice::from_raw_parts(log_ptr, count)) },
    );
    common::om_common_copy_float_to_int16_log10(&log_input, &mut log_values, 100.0);
    measure(
        config,
        rows,
        "conversion/i16-to-f32-log10-uncommon",
        || unsafe {
            common::om_common_copy_int16_to_float_log10(
                std::slice::from_raw_parts(log_ptr, count),
                std::slice::from_raw_parts_mut(f32_ptr, count),
                100.0,
            );
            count
        },
        || unsafe { support::checksum_f32(std::slice::from_raw_parts(f32_ptr, count)) },
    );

    let bytes_len = count * core::mem::size_of::<u32>();
    let input_bytes = input_ptr.cast::<u8>();
    let mut copied = vec![0u8; bytes_len];
    let copied_ptr = copied.as_mut_ptr();
    measure(
        config,
        rows,
        "copy/u32-buffer",
        || unsafe {
            common::om_common_copy32(
                std::slice::from_raw_parts(input_bytes, bytes_len),
                std::slice::from_raw_parts_mut(copied_ptr, bytes_len),
            );
            bytes_len
        },
        || unsafe { support::checksum_bytes(std::slice::from_raw_parts(copied_ptr, bytes_len)) },
    );
}

fn bench_chunk_compress_case(
    config: &Config,
    rows: &mut Vec<ResultRow>,
    name: &str,
    compression: Compression,
) {
    const SIDE: usize = 128;
    let input = support::smooth_f32(SIDE, SIDE);
    let dimensions = [SIDE, SIDE];
    let encoder = Encoder::new(
        &dimensions,
        &dimensions,
        compression,
        DataType::FloatArray,
        10.0,
        -2.0,
    )
    .expect("native encoder");
    let mut output = vec![0u8; encoder.compressed_chunk_buffer_size()];
    let mut scratch = encoder.make_chunk_buffer();
    let output_ptr = output.as_mut_ptr();
    let output_len = Cell::new(0usize);
    measure(
        config,
        rows,
        name,
        || {
            let len = encoder
                .compress_chunk(
                    &input,
                    &dimensions,
                    &[0, 0],
                    &dimensions,
                    0,
                    0,
                    &mut output,
                    &mut scratch,
                )
                .expect("native chunk compression");
            output_len.set(len);
            len
        },
        || unsafe {
            support::checksum_bytes(std::slice::from_raw_parts(output_ptr, output_len.get()))
        },
    );
}

fn checksum_chunk_slots(output: &[u8], lengths: &[usize], stride: usize) -> u64 {
    lengths
        .iter()
        .enumerate()
        .fold(0xcbf2_9ce4_8422_2325, |mut hash, (chunk, &length)| {
            assert!(length <= stride);
            for &byte in &output[chunk * stride..chunk * stride + length] {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
            hash
        })
}

fn bench_high_level_write(config: &Config, rows: &mut Vec<ResultRow>) {
    let input = support::high_level_write_data();
    let transformed = support::high_level_write_i32_chunks(&input);
    let dimensions = [
        support::HIGH_LEVEL_WRITE_ROWS,
        support::HIGH_LEVEL_WRITE_COLUMNS,
    ];
    let chunks = [
        support::HIGH_LEVEL_WRITE_CHUNK,
        support::HIGH_LEVEL_WRITE_CHUNK,
    ];
    let encoder = Encoder::new(
        &dimensions,
        &chunks,
        Compression::PforDelta2d,
        DataType::FloatArray,
        0.001,
        0.0,
    )
    .expect("native representative writer");
    let chunk_count = encoder.chunk_count();
    assert_eq!(chunk_count, transformed.len());
    let stride = encoder.compressed_chunk_buffer_size();
    let mut output = vec![0u8; stride * chunk_count];
    let mut lengths = vec![0usize; chunk_count];
    let mut scratch = encoder.make_chunk_buffer();
    let output_ptr = output.as_mut_ptr();
    let lengths_ptr = lengths.as_mut_ptr();
    measure(
        config,
        rows,
        "pipeline/high-level-write/pfor-i32/full",
        || {
            let mut total = 0;
            for chunk in 0..chunk_count {
                let slot = &mut output[chunk * stride..(chunk + 1) * stride];
                let length = encoder
                    .compress_chunk(
                        &input,
                        &dimensions,
                        &[0, 0],
                        &dimensions,
                        chunk,
                        chunk,
                        slot,
                        &mut scratch,
                    )
                    .expect("representative chunk compression");
                lengths[chunk] = length;
                total += length;
            }
            total
        },
        || unsafe {
            checksum_chunk_slots(
                std::slice::from_raw_parts(output_ptr, stride * chunk_count),
                std::slice::from_raw_parts(lengths_ptr, chunk_count),
                stride,
            )
        },
    );

    let vp4_stride = support::HIGH_LEVEL_WRITE_CHUNK * support::HIGH_LEVEL_WRITE_CHUNK * 5 + 1024;
    let mut vp4_output = vec![0u8; vp4_stride * chunk_count];
    let mut vp4_lengths = vec![0usize; chunk_count];
    let transformed_ptr = transformed.as_ptr();
    let vp4_output_ptr = vp4_output.as_mut_ptr();
    let vp4_lengths_ptr = vp4_lengths.as_mut_ptr();
    measure(
        config,
        rows,
        "pipeline/high-level-write/pfor-i32/vp4-only",
        || unsafe {
            let mut total = 0;
            for chunk in 0..chunk_count {
                let values = &*transformed_ptr.add(chunk);
                let length = vp4::p4nzenc128v32(
                    values.as_ptr(),
                    values.len(),
                    vp4_output_ptr.add(chunk * vp4_stride),
                );
                *vp4_lengths_ptr.add(chunk) = length;
                total += length;
            }
            total
        },
        || unsafe {
            checksum_chunk_slots(
                std::slice::from_raw_parts(vp4_output_ptr, vp4_stride * chunk_count),
                std::slice::from_raw_parts(vp4_lengths_ptr, chunk_count),
                vp4_stride,
            )
        },
    );
}

fn legacy_variable(
    dimensions: [usize; 2],
    chunks: [usize; 2],
    compression: Compression,
    scale_factor: f32,
) -> Variable {
    let mut bytes = vec![0u8; 40];
    bytes[0..3].copy_from_slice(b"OM\x02");
    bytes[3] = compression as u8;
    bytes[4..8].copy_from_slice(&scale_factor.to_bits().to_ne_bytes());
    for (offset, value) in [
        (8, dimensions[0]),
        (16, dimensions[1]),
        (24, chunks[0]),
        (32, chunks[1]),
    ] {
        bytes[offset..offset + 8].copy_from_slice(&(value as u64).to_ne_bytes());
    }
    Variable::parse(bytes).expect("native legacy metadata")
}

fn array_variable(
    dimensions: &[usize],
    chunks: &[usize],
    compression: Compression,
    scale_factor: f32,
    add_offset: f32,
) -> Variable {
    let mut bytes = vec![0u8; array_variable_size(0, 0, dimensions.len()).expect("metadata size")];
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
            lut_offset: 0,
        },
    )
    .expect("native array metadata");
    Variable::parse(bytes).expect("native array variable")
}

fn compressed_chunks_for_read() -> (Vec<u8>, Vec<usize>, Vec<f32>) {
    const SIDE: usize = 256;
    const CHUNK: usize = 128;
    let input = support::smooth_f32(SIDE, SIDE);
    let dimensions = [SIDE, SIDE];
    let chunks = [CHUNK, CHUNK];
    let encoder = Encoder::new(
        &dimensions,
        &chunks,
        Compression::PforDelta2dInt16,
        DataType::FloatArray,
        10.0,
        -2.0,
    )
    .expect("native read fixture encoder");
    let mut data = Vec::new();
    let mut offsets = vec![0usize];
    let mut scratch = encoder.make_chunk_buffer();
    for chunk in 0..encoder.chunk_count() {
        let mut output = vec![0u8; encoder.compressed_chunk_buffer_size()];
        let length = encoder
            .compress_chunk(
                &input,
                &dimensions,
                &[0, 0],
                &dimensions,
                chunk,
                chunk,
                &mut output,
                &mut scratch,
            )
            .expect("native read fixture chunk");
        data.extend_from_slice(&output[..length]);
        offsets.push(data.len());
    }
    (data, offsets, input)
}

struct ReadCase {
    name: &'static str,
    offset: [usize; 2],
    count: [usize; 2],
    cube_dimensions: Option<[usize; 2]>,
    cube_offset: Option<[usize; 2]>,
    chunk_lower: usize,
    chunk_upper: usize,
}

fn expected_read(input: &[f32], case: &ReadCase) -> Vec<f32> {
    let mut quantized = vec![0i16; input.len()];
    let mut restored = vec![0.0f32; input.len()];
    common::om_common_copy_float_to_int16(input, &mut quantized, 10.0, -2.0);
    common::om_common_copy_int16_to_float(&quantized, &mut restored, 10.0, -2.0);
    let output_dimensions = case.cube_dimensions.unwrap_or(case.count);
    let output_offset = case.cube_offset.unwrap_or([0, 0]);
    let mut expected = vec![0.0f32; output_dimensions[0] * output_dimensions[1]];
    for row in 0..case.count[0] {
        let source = (case.offset[0] + row) * 256 + case.offset[1];
        let destination = (output_offset[0] + row) * output_dimensions[1] + output_offset[1];
        expected[destination..destination + case.count[1]]
            .copy_from_slice(&restored[source..source + case.count[1]]);
    }
    expected
}

fn bench_decode_case(
    config: &Config,
    rows: &mut Vec<ResultRow>,
    compressed: &[u8],
    offsets: &[usize],
    input: &[f32],
    case: &ReadCase,
) {
    let variable = array_variable(
        &[256, 256],
        &[128, 128],
        Compression::PforDelta2dInt16,
        10.0,
        -2.0,
    );
    let read = [
        case.offset[0]..case.offset[0] + case.count[0],
        case.offset[1]..case.offset[1] + case.count[1],
    ];
    let decoder = Decoder::new(
        &variable,
        &read,
        case.cube_offset.as_ref().map(<[usize; 2]>::as_slice),
        case.cube_dimensions.as_ref().map(<[usize; 2]>::as_slice),
        0,
        usize::MAX,
    )
    .expect("native read fixture decoder");
    let data = &compressed[offsets[case.chunk_lower]..offsets[case.chunk_upper]];
    let mut output = vec![0.0f32; decoder.output_len()];
    let output_len = output.len();
    let mut scratch = decoder.make_chunk_buffer();
    let output_ptr = output.as_mut_ptr();
    measure(
        config,
        rows,
        case.name,
        || {
            decoder
                .decode_chunks(
                    case.chunk_lower..case.chunk_upper,
                    data,
                    &mut output,
                    &mut scratch,
                )
                .expect("native pipeline decode");
            output_len
        },
        || unsafe { support::checksum_f32(std::slice::from_raw_parts(output_ptr, output_len)) },
    );
    if enabled(config, case.name) {
        assert_eq!(output, expected_read(input, case), "{}", case.name);
    }
}

fn bench_read_traversal(config: &Config, rows: &mut Vec<ResultRow>) {
    const NAME: &str = "pipeline/traversal/partial-multi-chunk";
    let variable = legacy_variable([256, 256], [128, 128], Compression::PforDelta2dInt16, 10.0);
    let decoder = Decoder::new(
        &variable,
        &[80..176, 72..168],
        None,
        None,
        usize::MAX,
        usize::MAX,
    )
    .expect("native traversal decoder");
    let mut index_data = Vec::with_capacity(32);
    for offset in [100u64, 200, 300, 400] {
        index_data.extend_from_slice(&offset.to_ne_bytes());
    }
    let result = Cell::new(0u64);
    measure(
        config,
        rows,
        NAME,
        || {
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for index in decoder.index_reads() {
                for data in decoder.data_reads(&index, &index_data) {
                    let data = data.expect("native data read");
                    for value in [
                        data.offset,
                        data.count as u64,
                        data.chunks.start as u64,
                        data.chunks.end as u64,
                    ] {
                        hash = (hash ^ value).wrapping_mul(0x100_0000_01b3);
                    }
                }
            }
            result.set(hash);
            hash as usize
        },
        || result.get(),
    );
}

fn bench_decode_pipeline(config: &Config, rows: &mut Vec<ResultRow>) {
    let (compressed, offsets, input) = compressed_chunks_for_read();
    let cases = [
        ReadCase {
            name: "pipeline/decode/single-chunk",
            offset: [0, 0],
            count: [128, 128],
            cube_dimensions: None,
            cube_offset: None,
            chunk_lower: 0,
            chunk_upper: 1,
        },
        ReadCase {
            name: "pipeline/decode/sequential",
            offset: [0, 64],
            count: [256, 1],
            cube_dimensions: None,
            cube_offset: None,
            chunk_lower: 0,
            chunk_upper: 4,
        },
        ReadCase {
            name: "pipeline/decode/random",
            offset: [73, 91],
            count: [16, 16],
            cube_dimensions: None,
            cube_offset: None,
            chunk_lower: 0,
            chunk_upper: 1,
        },
        ReadCase {
            name: "pipeline/decode/partial-multi-chunk",
            offset: [80, 72],
            count: [96, 96],
            cube_dimensions: None,
            cube_offset: None,
            chunk_lower: 0,
            chunk_upper: 4,
        },
        ReadCase {
            name: "pipeline/decode/strided-destination",
            offset: [73, 91],
            count: [16, 16],
            cube_dimensions: Some([24, 32]),
            cube_offset: Some([3, 5]),
            chunk_lower: 0,
            chunk_upper: 1,
        },
        ReadCase {
            name: "pipeline/decode/boundary-crossing",
            offset: [120, 120],
            count: [16, 16],
            cube_dimensions: None,
            cube_offset: None,
            chunk_lower: 0,
            chunk_upper: 4,
        },
        ReadCase {
            name: "pipeline/decode/full-multi-chunk",
            offset: [0, 0],
            count: [256, 256],
            cube_dimensions: None,
            cube_offset: None,
            chunk_lower: 0,
            chunk_upper: 4,
        },
    ];
    for case in &cases {
        bench_decode_case(config, rows, &compressed, &offsets, &input, case);
    }
}

fn print_summary(rows: &[ResultRow]) {
    println!("\nSUMMARY workloads={}", rows.len());
    println!("| workload | Rust median ns | checksum |");
    println!("|---|---:|---:|");
    for row in rows {
        println!(
            "| {} | {:.3} | {:016x} |",
            row.name, row.rust_ns, row.checksum
        );
    }
}

fn main() {
    let config = config();
    println!(
        "CONFIG samples={} sample_ms={} filter={} arch={} rustflags={}",
        config.samples,
        config.sample_time.as_millis(),
        config.filter.as_deref().unwrap_or("all"),
        std::env::consts::ARCH,
        std::env::var("RUSTFLAGS").unwrap_or_default()
    );
    let mut rows = Vec::new();
    bench_horizontal(&config, &mut rows);
    bench_vertical32(&config, &mut rows);
    bench_vertical16(&config, &mut rows);
    for kind in ["monotonic", "sparse", "dense"] {
        bench_vp4_u32(&config, &mut rows, kind);
    }
    bench_vp4_representative(&config, &mut rows);
    bench_fp(&config, &mut rows);
    bench_delta2d(&config, &mut rows);
    bench_conversion_and_copy(&config, &mut rows);
    bench_chunk_compress_case(
        &config,
        &mut rows,
        "pipeline/compress/pfor-int16",
        Compression::PforDelta2dInt16,
    );
    bench_chunk_compress_case(
        &config,
        &mut rows,
        "pipeline/compress/pfor-i32",
        Compression::PforDelta2d,
    );
    bench_high_level_write(&config, &mut rows);
    bench_read_traversal(&config, &mut rows);
    bench_decode_pipeline(&config, &mut rows);
    if config.filter.is_none() {
        let expected = support::workload_names();
        let actual: Vec<_> = rows.iter().map(|row| row.name.as_str()).collect();
        assert_eq!(
            actual.len(),
            support::NATIVE_WORKLOADS,
            "standalone benchmark inventory changed"
        );
        assert_eq!(actual, expected, "native workload order changed");
    }
    print_summary(&rows);
}
