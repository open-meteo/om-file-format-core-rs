use core::mem::size_of;
use core::slice;
use std::ffi::c_void;

use crate::common::{
    divide_round_up, om_common_copy16, om_common_copy32, om_common_copy64, om_common_copy8,
    om_common_copy_double_to_int64, om_common_copy_float_to_int16,
    om_common_copy_float_to_int16_log10, om_common_copy_float_to_int32, om_get_bytes_per_element,
    om_get_bytes_per_element_compressed, om_min, OmCompression_t, OmDataType_t, OmError_t,
};
use crate::delta2d::{
    delta2d_encode16, delta2d_encode32, delta2d_encode64, delta2d_encode8, delta2d_encode_xor,
    delta2d_encode_xor_double,
};

// ─── Struct layout ───────────────────────────────────────────────────────────
//
// C OmEncoder_t: 40 bytes on supported 64-bit targets, 32 on wasm32.
// Field offsets and alignment are checked against compiled C by compare_abi.

#[repr(C)]
pub struct OmEncoder_t {
    pub dimensions: *const u64,
    pub chunks: *const u64,
    pub dimension_count: u64,
    pub scale_factor: f32,
    pub add_offset: f32,
    pub data_type: u8,
    pub compression: u8,
    pub bytes_per_element: u8,
    pub bytes_per_element_compressed: u8,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<OmEncoder_t>() == 40);
#[cfg(target_arch = "wasm32")]
const _: () = assert!(size_of::<OmEncoder_t>() == 32);

// ─── Internal codec helpers ──────────────────────────────────────────────────

#[inline(always)]
unsafe fn om_encode_filter(
    data_type: OmDataType_t,
    compression_type: OmCompression_t,
    data: *mut u8,
    length_in_chunk: u64,
    length_last: u64,
) {
    use OmCompression_t::*;
    use OmDataType_t::*;
    let len0 = (length_in_chunk / length_last) as usize;
    let len1 = length_last as usize;
    let total = length_in_chunk as usize;
    match compression_type {
        COMPRESSION_PFOR_DELTA2D_INT16 | COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => {
            delta2d_encode16(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut i16, total),
            );
        }
        COMPRESSION_FPX_XOR2D => match data_type {
            DATA_TYPE_FLOAT_ARRAY => delta2d_encode_xor(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut f32, total),
            ),
            DATA_TYPE_DOUBLE_ARRAY => delta2d_encode_xor_double(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut f64, total),
            ),
            _ => {}
        },
        COMPRESSION_PFOR_DELTA2D => match data_type {
            DATA_TYPE_INT8_ARRAY | DATA_TYPE_UINT8_ARRAY => delta2d_encode8(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut i8, total),
            ),
            DATA_TYPE_INT16_ARRAY | DATA_TYPE_UINT16_ARRAY => delta2d_encode16(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut i16, total),
            ),
            DATA_TYPE_INT32_ARRAY | DATA_TYPE_UINT32_ARRAY | DATA_TYPE_FLOAT_ARRAY => {
                delta2d_encode32(
                    len0,
                    len1,
                    slice::from_raw_parts_mut(data as *mut i32, total),
                )
            }
            DATA_TYPE_INT64_ARRAY | DATA_TYPE_UINT64_ARRAY | DATA_TYPE_DOUBLE_ARRAY => {
                delta2d_encode64(
                    len0,
                    len1,
                    slice::from_raw_parts_mut(data as *mut i64, total),
                )
            }
            _ => {}
        },
        COMPRESSION_NONE => {}
    }
}

#[inline(always)]
unsafe fn om_encode_copy(
    data_type: OmDataType_t,
    compression_type: OmCompression_t,
    count: u64,
    scale_factor: f32,
    add_offset: f32,
    input: *const u8,
    output: *mut u8,
) {
    use OmCompression_t::*;
    use OmDataType_t::*;
    let n = count as usize;
    match compression_type {
        COMPRESSION_PFOR_DELTA2D_INT16 => {
            let in_slice = slice::from_raw_parts(input as *const f32, n);
            let out_slice = slice::from_raw_parts_mut(output as *mut i16, n);
            om_common_copy_float_to_int16(in_slice, out_slice, scale_factor, add_offset);
        }
        COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => {
            let in_slice = slice::from_raw_parts(input as *const f32, n);
            let out_slice = slice::from_raw_parts_mut(output as *mut i16, n);
            om_common_copy_float_to_int16_log10(in_slice, out_slice, scale_factor);
        }
        COMPRESSION_FPX_XOR2D => match data_type {
            DATA_TYPE_FLOAT_ARRAY => {
                let in_slice = slice::from_raw_parts(input, n * 4);
                let out_slice = slice::from_raw_parts_mut(output, n * 4);
                om_common_copy32(in_slice, out_slice);
            }
            DATA_TYPE_DOUBLE_ARRAY => {
                let in_slice = slice::from_raw_parts(input, n * 8);
                let out_slice = slice::from_raw_parts_mut(output, n * 8);
                om_common_copy64(in_slice, out_slice);
            }
            _ => {}
        },
        COMPRESSION_PFOR_DELTA2D => match data_type {
            DATA_TYPE_INT8_ARRAY | DATA_TYPE_UINT8_ARRAY => {
                let in_slice = slice::from_raw_parts(input, n);
                let out_slice = slice::from_raw_parts_mut(output, n);
                om_common_copy8(in_slice, out_slice);
            }
            DATA_TYPE_INT16_ARRAY | DATA_TYPE_UINT16_ARRAY => {
                let in_slice = slice::from_raw_parts(input, n * 2);
                let out_slice = slice::from_raw_parts_mut(output, n * 2);
                om_common_copy16(in_slice, out_slice);
            }
            DATA_TYPE_INT32_ARRAY | DATA_TYPE_UINT32_ARRAY => {
                let in_slice = slice::from_raw_parts(input, n * 4);
                let out_slice = slice::from_raw_parts_mut(output, n * 4);
                om_common_copy32(in_slice, out_slice);
            }
            DATA_TYPE_FLOAT_ARRAY => {
                let in_slice = slice::from_raw_parts(input as *const f32, n);
                let out_slice = slice::from_raw_parts_mut(output as *mut i32, n);
                om_common_copy_float_to_int32(in_slice, out_slice, scale_factor, add_offset);
            }
            DATA_TYPE_INT64_ARRAY | DATA_TYPE_UINT64_ARRAY => {
                let in_slice = slice::from_raw_parts(input, n * 8);
                let out_slice = slice::from_raw_parts_mut(output, n * 8);
                om_common_copy64(in_slice, out_slice);
            }
            DATA_TYPE_DOUBLE_ARRAY => {
                let in_slice = slice::from_raw_parts(input as *const f64, n);
                let out_slice = slice::from_raw_parts_mut(output as *mut i64, n);
                om_common_copy_double_to_int64(in_slice, out_slice, scale_factor, add_offset);
            }
            _ => {}
        },
        COMPRESSION_NONE => {}
    }
}

// ─── Public extern "C" functions ─────────────────────────────────────────────

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_init(
    encoder: *mut OmEncoder_t,
    scale_factor: f32,
    add_offset: f32,
    compression: OmCompression_t,
    data_type: OmDataType_t,
    dimensions: *const u64,
    chunks: *const u64,
    dimension_count: u64,
) -> OmError_t {
    if encoder.is_null() || dimensions.is_null() || chunks.is_null() {
        return OmError_t::ERROR_INVALID_PARAMETER;
    }
    if dimension_count == 0 || crate::codec_adapter::span(dimension_count, 8).is_err() {
        return OmError_t::ERROR_INVALID_DIMENSIONS;
    }
    let (mut total, mut chunk_total) = (1u64, 1u64);
    for i in 0..dimension_count as usize {
        let dim = *dimensions.add(i);
        let chk = *chunks.add(i);
        {
            let Some(next) = total.checked_mul(dim) else {
                return OmError_t::ERROR_INVALID_DIMENSIONS;
            };
            let Some(next_chunk) = chunk_total.checked_mul(chk) else {
                return OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS;
            };
            total = next;
            chunk_total = next_chunk;
        }
        if dim == 0 {
            return OmError_t::ERROR_INVALID_DIMENSIONS;
        }
        if chk == 0 || chk > dim {
            return OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS;
        }
    }

    let enc = &mut *encoder;
    enc.scale_factor = scale_factor;
    enc.add_offset = add_offset;
    enc.dimensions = dimensions;
    enc.chunks = chunks;
    enc.dimension_count = dimension_count;
    enc.data_type = data_type as u8;
    enc.compression = compression as u8;

    let mut error = OmError_t::ERROR_OK;
    enc.bytes_per_element = om_get_bytes_per_element(data_type, &mut error);
    enc.bytes_per_element_compressed =
        om_get_bytes_per_element_compressed(data_type, compression, &mut error);
    if error != OmError_t::ERROR_OK {
        return error;
    }
    if crate::codec_adapter::span(total, enc.bytes_per_element as usize).is_err()
        || crate::codec_adapter::span(chunk_total, enc.bytes_per_element_compressed as usize)
            .is_err()
        || crate::codec_adapter::compressed_capacity(
            chunk_total,
            enc.bytes_per_element_compressed as usize,
        )
        .is_err()
    {
        return OmError_t::ERROR_INVALID_DIMENSIONS;
    }
    error
}

// ─── Helpers over caller-owned raw state ─────────────────────────

#[cfg_attr(feature = "benchmark-no-export", inline(always))]
/// # Safety
/// The dimension and chunk pointers must reference dimension_count initialized,
/// aligned u64 values with nonzero chunk lengths for the duration of the call.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_count_chunks(encoder: *const OmEncoder_t) -> u64 {
    let Some(encoder) = encoder.as_ref() else {
        return 0;
    };
    let mut n: u64 = 1;
    for i in 0..encoder.dimension_count as usize {
        let d = unsafe { *encoder.dimensions.add(i) };
        let c = unsafe { *encoder.chunks.add(i) };
        n = n.wrapping_mul(divide_round_up(d, c));
    }
    n
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_count_chunks_in_array(
    encoder: *const OmEncoder_t,
    array_count: *const u64,
) -> u64 {
    if encoder.is_null() || array_count.is_null() {
        return 0;
    }
    let enc = &*encoder;
    let mut n: u64 = 1;
    for i in 0..enc.dimension_count as usize {
        n = n.wrapping_mul(divide_round_up(*array_count.add(i), *enc.chunks.add(i)));
    }
    n
}

#[cfg_attr(feature = "benchmark-no-export", inline(always))]
/// # Safety
/// The chunk pointer must reference dimension_count initialized, aligned u64s.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_chunk_buffer_size(encoder: *const OmEncoder_t) -> u64 {
    let Some(encoder) = encoder.as_ref() else {
        return 0;
    };
    if encoder.chunks.is_null() || crate::codec_adapter::span(encoder.dimension_count, 8).is_err() {
        return 0;
    }
    let mut count = 1u64;
    for i in 0..encoder.dimension_count as usize {
        let Some(next) = count.checked_mul(encoder.chunks.add(i).read_unaligned()) else {
            return 0;
        };
        count = next;
    }
    count
        .checked_mul(encoder.bytes_per_element_compressed as u64)
        .filter(|&n| n <= isize::MAX as u64)
        .unwrap_or(0)
}

#[cfg_attr(feature = "benchmark-no-export", inline(always))]
/// # Safety
/// The chunk pointer must reference dimension_count initialized, aligned u64s.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_compressed_chunk_buffer_size(
    encoder: *const OmEncoder_t,
) -> u64 {
    let Some(encoder) = encoder.as_ref() else {
        return 0;
    };
    if encoder.chunks.is_null() || crate::codec_adapter::span(encoder.dimension_count, 8).is_err() {
        return 0;
    }
    let mut count = 1u64;
    for i in 0..encoder.dimension_count as usize {
        let Some(next) = count.checked_mul(encoder.chunks.add(i).read_unaligned()) else {
            return 0;
        };
        count = next;
    }
    crate::codec_adapter::compressed_capacity(count, encoder.bytes_per_element_compressed as usize)
        .map(|n| n as u64)
        .unwrap_or(0)
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_compress_chunk(
    encoder: *const OmEncoder_t,
    array: *const c_void,
    array_dimensions: *const u64,
    array_offset: *const u64,
    array_count: *const u64,
    chunk_index: u64,
    chunk_index_offset_in_this_array: u64,
    out: *mut u8,
    chunk_buffer: *mut u8,
) -> u64 {
    if encoder.is_null() {
        return 0;
    }
    let enc = &*encoder;
    let dims = enc.dimension_count as usize;

    let mut array_total_count: u64 = 1;
    for i in 0..dims {
        array_total_count = array_total_count.wrapping_mul(*array_dimensions.add(i));
    }

    let mut rolling_multiply: u64 = 1;
    let mut rolling_multiply_chunk: u64 = 1;
    let mut rolling_multiply_cube: u64 = 1;
    let mut read_coord: u64 = 0;
    let mut write_coord: u64 = 0;
    let mut linear_read_count: u64 = 1;
    let mut linear_read = true;
    let mut length_last: u64 = 0;

    for i_fwd in 0..dims {
        let i = dims - i_fwd - 1;
        let dimension = *enc.dimensions.add(i);
        let chunk = *enc.chunks.add(i);
        let arr_dim = *array_dimensions.add(i);
        let arr_off = *array_offset.add(i);
        let arr_cnt = *array_count.add(i);

        let n_chunks = divide_round_up(dimension, chunk);
        let c0 = (chunk_index / rolling_multiply) % n_chunks;
        let c0_off = (chunk_index_offset_in_this_array / rolling_multiply) % n_chunks;
        let length0 = om_min((c0 + 1) * chunk, dimension) - c0 * chunk;

        if i == dims - 1 {
            length_last = length0;
        }

        // readCoordinate += rollingMultiplyTargetCube * (c0Offset * encoder->chunks[i] + arrayOffset[i])
        read_coord = read_coord.wrapping_add(
            rolling_multiply_cube.wrapping_mul(c0_off.wrapping_mul(chunk).wrapping_add(arr_off)),
        );

        if i == dims - 1 && !(arr_cnt == length0 && arr_dim == length0) {
            linear_read_count = length0;
            linear_read = false;
        }
        if linear_read && arr_cnt == length0 && arr_dim == length0 {
            linear_read_count = linear_read_count.wrapping_mul(length0);
        } else {
            linear_read = false;
        }

        rolling_multiply = rolling_multiply.wrapping_mul(n_chunks);
        rolling_multiply_cube = rolling_multiply_cube.wrapping_mul(arr_dim);
        rolling_multiply_chunk = rolling_multiply_chunk.wrapping_mul(length0);
    }

    let length_in_chunk = rolling_multiply_chunk;
    let bpe_c = enc.bytes_per_element_compressed as usize;
    let bpe = enc.bytes_per_element as usize;
    let dt = match OmDataType_t::try_from(enc.data_type) {
        Ok(value) => value,
        Err(()) => return 0,
    };
    let ct = match OmCompression_t::try_from(enc.compression) {
        Ok(value) => value,
        Err(()) => return 0,
    };

    // Copy loop
    loop {
        om_encode_copy(
            dt,
            ct,
            linear_read_count,
            enc.scale_factor,
            enc.add_offset,
            (array as *const u8).add(bpe * read_coord as usize),
            chunk_buffer.add(bpe_c * write_coord as usize),
        );

        read_coord = read_coord.wrapping_add(linear_read_count - 1);
        write_coord = write_coord.wrapping_add(linear_read_count);

        rolling_multiply_cube = 1;
        linear_read = true;
        linear_read_count = 1;

        let mut broke = false;
        for i_fwd in 0..dims {
            let i = dims - i_fwd - 1;
            let arr_dim = *array_dimensions.add(i);
            let arr_off = *array_offset.add(i);
            let arr_cnt = *array_count.add(i);
            let enc_chk = *enc.chunks.add(i);

            let q_pos = ((read_coord / rolling_multiply_cube) % arr_dim - arr_off) / enc_chk;
            let length0 = om_min((q_pos + 1) * enc_chk, arr_cnt) - q_pos * enc_chk;
            read_coord = read_coord.wrapping_add(rolling_multiply_cube);

            if i == dims - 1 && !(arr_cnt == length0 && arr_dim == length0) {
                linear_read_count = length0;
                linear_read = false;
            }
            if linear_read && arr_cnt == length0 && arr_dim == length0 {
                linear_read_count = linear_read_count.wrapping_mul(length0);
            } else {
                linear_read = false;
            }

            let q0 = ((read_coord / rolling_multiply_cube) % arr_dim - arr_off) % enc_chk;
            if q0 != 0 && q0 != length0 {
                broke = true;
                break;
            }
            read_coord = read_coord.wrapping_sub(length0.wrapping_mul(rolling_multiply_cube));
            rolling_multiply_cube = rolling_multiply_cube.wrapping_mul(arr_dim);

            if i == 0 {
                // All elements copied — apply filter then compress
                om_encode_filter(dt, ct, chunk_buffer, length_in_chunk, length_last);
                return crate::codec_adapter::encode(dt, ct, chunk_buffer, length_in_chunk, out)
                    .unwrap_or(0);
            }
        }
        if !broke {
            // Shouldn't happen in valid input, but avoid infinite loop
            break;
        }
    }
    0
}

// ─── Tests ───────────────────────────────────────────────────────────────────

/// # Safety
/// The LUT pointer references `look_up_table_count` initialized aligned u64s.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_lut_buffer_size(
    look_up_table: *const u64,
    look_up_table_count: u64,
) -> u64 {
    crate::codec_adapter::lut_buffer_size(look_up_table, look_up_table_count)
}
/// # Safety
/// Input is initialized/aligned and disjoint from the writable output allocation
/// of `compressed_lut_buffer_size` bytes advertised by the selected backend.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_compress_lut(
    look_up_table: *const u64,
    look_up_table_count: u64,
    out: *mut u8,
    compressed_lut_buffer_size: u64,
) -> u64 {
    crate::codec_adapter::compress_lut(
        look_up_table,
        look_up_table_count,
        out,
        compressed_lut_buffer_size,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn test_encoder_struct_size() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<OmEncoder_t>(), 40);
        #[cfg(target_arch = "wasm32")]
        assert_eq!(size_of::<OmEncoder_t>(), 32);
    }

    #[test]
    fn rejects_unaddressable_layout() {
        let chunks = [1u64, 1];
        for dimensions in [[u64::MAX, 2], [isize::MAX as u64, 1]] {
            // SAFETY: this ABI struct contains only integers, floats and raw
            // pointers, all of which admit zero/null values.
            let mut encoder: OmEncoder_t = unsafe { core::mem::zeroed() };
            // SAFETY: all pointer inputs reference the two initialized values.
            let error = unsafe {
                om_encoder_init(
                    &mut encoder,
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
    fn test_encoder_init_basic() {
        let dims = [100u64, 200u64];
        let chks = [10u64, 20u64];
        let mut enc = OmEncoder_t {
            dimensions: core::ptr::null(),
            chunks: core::ptr::null(),
            dimension_count: 0,
            scale_factor: 0.0,
            add_offset: 0.0,
            data_type: 0,
            compression: 0,
            bytes_per_element: 0,
            bytes_per_element_compressed: 0,
        };
        let err = unsafe {
            om_encoder_init(
                &mut enc,
                1.0,
                0.0,
                OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16,
                OmDataType_t::DATA_TYPE_FLOAT_ARRAY,
                dims.as_ptr(),
                chks.as_ptr(),
                2,
            )
        };
        assert_eq!(err as u32, OmError_t::ERROR_OK as u32);
        assert_eq!(enc.dimension_count, 2);
        assert_eq!(enc.bytes_per_element, 4); // f32
        assert_eq!(enc.bytes_per_element_compressed, 2); // i16
    }

    #[test]
    fn test_encoder_count_chunks() {
        let dims = [100u64, 200u64];
        let chks = [10u64, 20u64];
        let mut enc = OmEncoder_t {
            dimensions: core::ptr::null(),
            chunks: core::ptr::null(),
            dimension_count: 0,
            scale_factor: 0.0,
            add_offset: 0.0,
            data_type: 0,
            compression: 0,
            bytes_per_element: 0,
            bytes_per_element_compressed: 0,
        };
        unsafe {
            om_encoder_init(
                &mut enc,
                1.0,
                0.0,
                OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16,
                OmDataType_t::DATA_TYPE_FLOAT_ARRAY,
                dims.as_ptr(),
                chks.as_ptr(),
                2,
            );
        }
        // SAFETY: enc borrows the initialized dimensions/chunks above.
        let n = unsafe { om_encoder_count_chunks(&enc) };
        assert_eq!(n, 10 * 10); // (100/10) * (200/20) = 10 * 10
    }
}
