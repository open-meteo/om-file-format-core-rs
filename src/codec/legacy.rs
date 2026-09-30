//! Adapter for the preserved translated codec. Raw decoders retain their unsafe
//! legacy contracts, including any required accessible input padding. Passing an
//! available length here does not make those lengthless decoders bounded.
use crate::common::{
    divide_round_up, om_min, OmCompression_t, OmDataType_t, OmError_t, LUT_CHUNK_COUNT,
};
use core::mem::size_of;
use om_codec_legacy::fp::{fpxdec32, fpxdec64, fpxenc32, fpxenc64};
use om_codec_legacy::vp4::*;

#[inline(always)]
unsafe fn om_encode_compress(
    data_type: OmDataType_t,
    compression_type: OmCompression_t,
    input: *const u8,
    count: u64,
    output: *mut u8,
) -> u64 {
    use OmCompression_t::*;
    use OmDataType_t::*;
    let n = count as usize;
    match compression_type {
        COMPRESSION_PFOR_DELTA2D_INT16 | COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => {
            p4nzenc128v16(input as *const u16, n, output) as u64
        }
        COMPRESSION_FPX_XOR2D => match data_type {
            DATA_TYPE_FLOAT_ARRAY => fpxenc32(input as *const u32, n, output, 0) as u64,
            DATA_TYPE_DOUBLE_ARRAY => fpxenc64(input as *const u64, n, output, 0) as u64,
            _ => 0,
        },
        COMPRESSION_PFOR_DELTA2D => match data_type {
            DATA_TYPE_INT8_ARRAY => p4nzenc8(input, n, output) as u64,
            DATA_TYPE_UINT8_ARRAY => p4ndenc8(input, n, output) as u64,
            DATA_TYPE_INT16_ARRAY => p4nzenc128v16(input as *const u16, n, output) as u64,
            DATA_TYPE_UINT16_ARRAY => p4ndenc128v16(input as *const u16, n, output) as u64,
            DATA_TYPE_INT32_ARRAY => p4nzenc128v32(input as *const u32, n, output) as u64,
            DATA_TYPE_UINT32_ARRAY => p4ndenc128v32(input as *const u32, n, output) as u64,
            DATA_TYPE_INT64_ARRAY => p4nzenc64(input as *const u64, n, output) as u64,
            DATA_TYPE_UINT64_ARRAY => p4ndenc64(input as *const u64, n, output) as u64,
            DATA_TYPE_FLOAT_ARRAY => p4nzenc128v32(input as *const u32, n, output) as u64,
            DATA_TYPE_DOUBLE_ARRAY => p4nzenc64(input as *const u64, n, output) as u64,
            _ => 0,
        },
        COMPRESSION_NONE => 0,
    }
}

#[inline(always)]
unsafe fn om_decode_decompress(
    data_type: OmDataType_t,
    compression_type: OmCompression_t,
    input: *const u8,
    count: u64,
    output: *mut u8,
) -> u64 {
    use OmCompression_t::*;
    use OmDataType_t::*;
    let n = count as usize;
    match compression_type {
        COMPRESSION_PFOR_DELTA2D_INT16 | COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => {
            p4nzdec128v16(input, n, output as *mut u16) as u64
        }
        COMPRESSION_FPX_XOR2D => match data_type {
            DATA_TYPE_FLOAT_ARRAY => fpxdec32(input, n, output as *mut u32, 0) as u64,
            DATA_TYPE_DOUBLE_ARRAY => fpxdec64(input, n, output as *mut u64, 0) as u64,
            _ => 0,
        },
        COMPRESSION_PFOR_DELTA2D => match data_type {
            DATA_TYPE_INT8_ARRAY => p4nzdec8(input, n, output as *mut u8) as u64,
            DATA_TYPE_UINT8_ARRAY => p4nddec8(input, n, output as *mut u8) as u64,
            DATA_TYPE_INT16_ARRAY => p4nzdec128v16(input, n, output as *mut u16) as u64,
            DATA_TYPE_UINT16_ARRAY => p4nddec128v16(input, n, output as *mut u16) as u64,
            DATA_TYPE_INT32_ARRAY => p4nzdec128v32(input, n, output as *mut u32) as u64,
            DATA_TYPE_UINT32_ARRAY => p4nddec128v32(input, n, output as *mut u32) as u64,
            DATA_TYPE_INT64_ARRAY => p4nzdec64(input, n, output as *mut u64) as u64,
            DATA_TYPE_UINT64_ARRAY => p4nddec64(input, n, output as *mut u64) as u64,
            DATA_TYPE_FLOAT_ARRAY => p4nzdec128v32(input, n, output as *mut u32) as u64,
            DATA_TYPE_DOUBLE_ARRAY => p4nzdec64(input, n, output as *mut u64) as u64,
            _ => 0,
        },
        COMPRESSION_NONE => 0,
    }
}

pub(crate) unsafe fn lut_buffer_size(look_up_table: *const u64, look_up_table_count: u64) -> u64 {
    if look_up_table.is_null() {
        return 0;
    }
    let mut tmp = [0u64; 64 + 32]; // LUT_CHUNK_COUNT + headroom
    let n_lut_chunks = divide_round_up(look_up_table_count, LUT_CHUNK_COUNT);
    let mut max_length: u64 = 0;
    for i in 0..n_lut_chunks as usize {
        let range_start = i as u64 * LUT_CHUNK_COUNT;
        let range_end = om_min(range_start + LUT_CHUNK_COUNT, look_up_table_count);
        let count = (range_end - range_start) as usize;
        let len = om_codec_legacy::vp4::p4ndenc64(
            look_up_table.add(range_start as usize),
            count,
            tmp.as_mut_ptr() as *mut u8,
        ) as u64;
        if len > max_length {
            max_length = len;
        }
    }
    max_length * n_lut_chunks + 32 * size_of::<u64>() as u64
}

pub(crate) unsafe fn compress_lut(
    look_up_table: *const u64,
    look_up_table_count: u64,
    out: *mut u8,
    compressed_lut_buffer_size: u64,
) -> u64 {
    if look_up_table.is_null() || out.is_null() {
        return 0;
    }
    let n_lut_chunks = divide_round_up(look_up_table_count, LUT_CHUNK_COUNT) as usize;
    let lut_size = compressed_lut_buffer_size - 32 * size_of::<u64>() as u64;
    let lut_chunk_length = (lut_size / n_lut_chunks as u64) as usize;

    for i in 0..n_lut_chunks {
        let range_start = i as u64 * LUT_CHUNK_COUNT;
        let range_end = (range_start + LUT_CHUNK_COUNT).min(look_up_table_count);
        let count = (range_end - range_start) as usize;
        let chunk_out = out.add(i * lut_chunk_length);
        let len = om_codec_legacy::vp4::p4ndenc64(
            look_up_table.add(range_start as usize),
            count,
            chunk_out,
        );
        // Zero-fill remaining bytes in this chunk slot
        let fill_end = (i + 1) * lut_chunk_length;
        for j in (i * lut_chunk_length + len)..fill_end {
            *out.add(j) = 0;
        }
    }
    lut_size
}

/// Caller provides the legacy encoder's readable input and writable capacity.
#[inline]
pub(crate) unsafe fn encode(
    data: OmDataType_t,
    compression: OmCompression_t,
    input: *const u8,
    count: u64,
    output: *mut u8,
) -> Result<u64, OmError_t> {
    Ok(om_encode_compress(data, compression, input, count, output))
}
/// Caller provides the legacy decoder's input/padding and initialized aligned output.
#[inline]
pub(crate) unsafe fn decode(
    data: OmDataType_t,
    compression: OmCompression_t,
    input: *const u8,
    _input_len: u64,
    count: u64,
    output: *mut u8,
) -> Result<u64, OmError_t> {
    Ok(om_decode_decompress(
        data,
        compression,
        input,
        count,
        output,
    ))
}
/// Caller provides the legacy LUT decoder's readable input/padding.
#[inline]
pub(crate) unsafe fn decode_lut(
    input: *const u8,
    _slot_len: u64,
    output: &mut [u64],
) -> Result<usize, OmError_t> {
    Ok(p4nddec64(input, output.len(), output.as_mut_ptr()))
}
pub(crate) fn compressed_capacity(count: u64, bytes: usize) -> Result<usize, OmError_t> {
    let count = super::span(count, bytes)?;
    count
        .checked_add(32)
        .and_then(|n| n.checked_mul(bytes))
        .and_then(|n| n.checked_add(count.div_ceil(256)))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(OmError_t::ERROR_INVALID_PARAMETER)
}
