//! Deterministic workload identities, corpora, and output verification.
//!
//! This module is feature-gated because it supports the standalone native
//! benchmark executable. It is not part of the normal codec API.

/// Base block count used by the accepted bitpacking inventory.
///
/// Horizontal workloads use all 80 32-value blocks. Vertical workloads use
/// one quarter as many 128-value blocks, preserving the same value count.
pub const BITPACK_BLOCKS: usize = 80;
/// Number of values used by direct VP4 and floating-point workloads.
pub const CODEC_VALUES: usize = 128 * 256;
pub const HIGH_LEVEL_WRITE_ROWS: usize = 1_000;
pub const HIGH_LEVEL_WRITE_COLUMNS: usize = 1_000;
pub const HIGH_LEVEL_WRITE_CHUNK: usize = 128;
/// Workloads with standalone native timing entry points.
pub const NATIVE_WORKLOADS: usize = 241;

const VP4_CASES: [&str; 10] = [
    "vp4/monotonic/encode",
    "vp4/monotonic/decode",
    "vp4/sparse/encode",
    "vp4/sparse/decode",
    "vp4/dense/encode",
    "vp4/dense/decode",
    "vp4/u16-representative/encode",
    "vp4/u16-representative/decode",
    "vp4/u32-representative/encode",
    "vp4/u32-representative/decode",
];

const FP_CASES: [&str; 8] = [
    "fp/f32/encode",
    "fp/f32/decode-vp4-only",
    "fp/f32/decode-vp4-no-exception",
    "fp/f32/decode-vp4-bitmap",
    "fp/f32/decode",
    "fp/f64/encode",
    "fp/f64/decode-vp4-only",
    "fp/f64/decode",
];

const CONVERSION_CASES: [&str; 9] = [
    "conversion/f32-to-i16",
    "conversion/i16-to-f32",
    "conversion/f32-to-i32",
    "conversion/i32-to-f32",
    "conversion/f64-to-i64-uncommon",
    "conversion/i64-to-f64-uncommon",
    "conversion/f32-to-i16-log10-uncommon",
    "conversion/i16-to-f32-log10-uncommon",
    "copy/u32-buffer",
];

const PIPELINE_CASES: [&str; 12] = [
    "pipeline/compress/pfor-int16",
    "pipeline/compress/pfor-i32",
    "pipeline/high-level-write/pfor-i32/full",
    "pipeline/high-level-write/pfor-i32/vp4-only",
    "pipeline/traversal/partial-multi-chunk",
    "pipeline/decode/single-chunk",
    "pipeline/decode/sequential",
    "pipeline/decode/random",
    "pipeline/decode/partial-multi-chunk",
    "pipeline/decode/strided-destination",
    "pipeline/decode/boundary-crossing",
    "pipeline/decode/full-multi-chunk",
];

/// Returns all standalone native workload names in runner order.
pub fn workload_names() -> Vec<String> {
    let mut names = Vec::with_capacity(NATIVE_WORKLOADS);
    for family in ["horizontal", "vertical32"] {
        for width in 0..=32 {
            names.push(format!("bitpack/{family}/pack/b{width:02}"));
            names.push(format!("bitpack/{family}/unpack/b{width:02}"));
        }
    }
    for width in 0..=16 {
        names.push(format!("bitpack/vertical16/pack/b{width:02}"));
        names.push(format!("bitpack/vertical16/unpack/b{width:02}"));
    }
    names.extend(VP4_CASES.into_iter().map(str::to_owned));
    names.extend(FP_CASES.into_iter().map(str::to_owned));
    for shape in ["square", "wide", "narrow"] {
        for kind in ["i16", "i32", "i8", "i64", "f32-xor", "f64-xor-legacy"] {
            names.push(format!("delta2d/{kind}/encode/{shape}"));
            names.push(format!("delta2d/{kind}/decode/{shape}"));
        }
    }
    names.extend(CONVERSION_CASES.into_iter().map(str::to_owned));
    names.extend(PIPELINE_CASES.into_iter().map(str::to_owned));
    debug_assert_eq!(names.len(), NATIVE_WORKLOADS);
    names
}

pub fn mask32(width: u32) -> u32 {
    match width {
        0 => 0,
        32 => u32::MAX,
        _ => (1u32 << width) - 1,
    }
}

/// Mixed deterministic bitpacking corpus used by the native benchmark.
pub fn bitpack_u32_corpus(values: usize, width: u32) -> Vec<u32> {
    let mask = mask32(width);
    let mut state = 0x9e37_79b9u32;
    (0..values)
        .map(|index| {
            state = lcg_u32(&mut state);
            let block = index / 32;
            let lane = index % 32;
            let value = match block % 5 {
                0 => mask / 3,
                1 => index as u32,
                2 => state,
                3 if lane == 0 => mask,
                3 => 0,
                _ => mask.wrapping_sub(lane as u32),
            };
            value & mask
        })
        .collect()
}

pub fn bitpack_u16_corpus(values: usize, width: u32) -> Vec<u16> {
    let mask = if width == 16 {
        u16::MAX
    } else if width == 0 {
        0
    } else {
        (1u16 << width) - 1
    };
    bitpack_u32_corpus(values, width)
        .into_iter()
        .map(|value| value as u16 & mask)
        .collect()
}

pub fn representative_u16_values() -> Vec<u16> {
    let input = smooth_f32(128, 128);
    let mut filtered = vec![0i16; input.len()];
    crate::common::om_common_copy_float_to_int16(&input, &mut filtered, 10.0, -2.0);
    // SAFETY: the 128×128 shape exactly matches the initialized slice.
    unsafe { crate::delta2d::delta2d_encode16(128, 128, &mut filtered) };
    filtered.into_iter().map(|value| value as u16).collect()
}

pub fn representative_u32_values() -> Vec<u32> {
    let input = smooth_f32(128, 128);
    let mut filtered = vec![0i32; input.len()];
    crate::common::om_common_copy_float_to_int32(&input, &mut filtered, 10.0, -2.0);
    // SAFETY: the 128×128 shape exactly matches the initialized slice.
    unsafe { crate::delta2d::delta2d_encode32(128, 128, &mut filtered) };
    filtered.into_iter().map(|value| value as u32).collect()
}

pub fn vp4_u32_corpus(kind: &str) -> Vec<u32> {
    let mut state = 0x1234_5678u32;
    let mut current = 0u32;
    (0..CODEC_VALUES)
        .map(|index| {
            state = lcg_u32(&mut state);
            match kind {
                "monotonic" => {
                    current = current.wrapping_add((state >> 29) + 1);
                    current
                }
                "sparse" if index % 127 == 0 => state,
                "sparse" => index as u32 & 15,
                "dense" => state,
                _ => panic!("unknown VP4 corpus {kind}"),
            }
        })
        .collect()
}

pub fn fp32_corpus() -> Vec<f32> {
    (0..CODEC_VALUES)
        .map(|index| (index as f32 * 0.03125).sin() * 30.0 + index as f32 * 0.001)
        .collect()
}

pub fn fp64_corpus() -> Vec<f64> {
    (0..CODEC_VALUES)
        .map(|index| (index as f64 * 0.03125).sin() * 30.0 + index as f64 * 0.001)
        .collect()
}

pub fn smooth_f32(rows: usize, columns: usize) -> Vec<f32> {
    (0..rows * columns)
        .map(|index| {
            let row = index / columns;
            let column = index % columns;
            row as f32 * 0.25 + column as f32 * 0.03125 + (column as f32 * 0.1).sin()
        })
        .collect()
}

pub fn high_level_write_data() -> Vec<f32> {
    let mut state = 42u32;
    (0..1_000_000)
        .map(|_| {
            state = lcg_u32(&mut state);
            (state >> 8) as f32 * 1.0e-3
        })
        .collect()
}

/// Core-owned pre-VP4 representation for the representative full write.
pub fn high_level_write_i32_chunks(input: &[f32]) -> Vec<Vec<u32>> {
    assert_eq!(
        input.len(),
        HIGH_LEVEL_WRITE_ROWS * HIGH_LEVEL_WRITE_COLUMNS
    );
    let chunk_rows = HIGH_LEVEL_WRITE_ROWS.div_ceil(HIGH_LEVEL_WRITE_CHUNK);
    let chunk_columns = HIGH_LEVEL_WRITE_COLUMNS.div_ceil(HIGH_LEVEL_WRITE_CHUNK);
    let mut chunks = Vec::with_capacity(chunk_rows * chunk_columns);
    for chunk_row in 0..chunk_rows {
        let row_start = chunk_row * HIGH_LEVEL_WRITE_CHUNK;
        let rows = (HIGH_LEVEL_WRITE_ROWS - row_start).min(HIGH_LEVEL_WRITE_CHUNK);
        for chunk_column in 0..chunk_columns {
            let column_start = chunk_column * HIGH_LEVEL_WRITE_CHUNK;
            let columns = (HIGH_LEVEL_WRITE_COLUMNS - column_start).min(HIGH_LEVEL_WRITE_CHUNK);
            let mut chunk = vec![0i32; rows * columns];
            for row in 0..rows {
                let input_offset = (row_start + row) * HIGH_LEVEL_WRITE_COLUMNS + column_start;
                crate::common::om_common_copy_float_to_int32(
                    &input[input_offset..input_offset + columns],
                    &mut chunk[row * columns..(row + 1) * columns],
                    0.001,
                    0.0,
                );
            }
            // SAFETY: the shape product exactly equals the initialized buffer.
            unsafe { crate::delta2d::delta2d_encode32(rows, columns, &mut chunk) };
            chunks.push(chunk.into_iter().map(|value| value as u32).collect());
        }
    }
    chunks
}

pub fn smooth_2d_data(rows: usize, columns: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    let mut value = (seed as f32 * 0.1).sin() * 20.0;
    (0..rows * columns)
        .map(|index| {
            if index % columns == 0 {
                state = lcg_u32(&mut state);
                value += ((state >> 16) as i16) as f32 * 0.1;
            } else {
                value += 0.05;
            }
            value
        })
        .collect()
}

#[inline]
pub fn lcg_u32(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

#[inline(never)]
pub fn checksum_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

#[inline(never)]
pub fn checksum_u16(values: &[u16]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ u64::from(value)).wrapping_mul(0x100_0000_01b3)
    })
}

#[inline(never)]
pub fn checksum_u32(values: &[u32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ u64::from(value)).wrapping_mul(0x100_0000_01b3)
    })
}

#[inline(never)]
pub fn checksum_u64(values: &[u64]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ value).wrapping_mul(0x100_0000_01b3)
    })
}

#[inline(never)]
pub fn checksum_i8(values: &[i8]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ u64::from(value as u8)).wrapping_mul(0x100_0000_01b3)
    })
}

#[inline(never)]
pub fn checksum_i16(values: &[i16]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ u64::from(value as u16)).wrapping_mul(0x100_0000_01b3)
    })
}

#[inline(never)]
pub fn checksum_i32(values: &[i32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ u64::from(value as u32)).wrapping_mul(0x100_0000_01b3)
    })
}

#[inline(never)]
pub fn checksum_i64(values: &[i64]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ value as u64).wrapping_mul(0x100_0000_01b3)
    })
}

#[inline(never)]
pub fn checksum_f32(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ u64::from(value.to_bits())).wrapping_mul(0x100_0000_01b3)
    })
}

#[inline(never)]
pub fn checksum_f64(values: &[f64]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ value.to_bits()).wrapping_mul(0x100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_inventory_is_unique_and_complete() {
        let names = workload_names();
        assert_eq!(names.len(), NATIVE_WORKLOADS);
        let unique: std::collections::BTreeSet<_> = names.iter().collect();
        assert_eq!(unique.len(), names.len());
        assert_eq!(names.first().unwrap(), "bitpack/horizontal/pack/b00");
        assert_eq!(names.last().unwrap(), "pipeline/decode/full-multi-chunk");
    }

    #[test]
    fn corpora_are_deterministic_and_width_bounded() {
        for width in 0..=32 {
            let first = bitpack_u32_corpus(513, width);
            assert_eq!(first, bitpack_u32_corpus(513, width));
            assert!(first.iter().all(|&value| value & !mask32(width) == 0));
        }
        let input = high_level_write_data();
        let chunks = high_level_write_i32_chunks(&input);
        assert_eq!(chunks.len(), 64);
        assert_eq!(chunks.iter().map(Vec::len).sum::<usize>(), input.len());
    }
}
