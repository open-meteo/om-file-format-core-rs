use core::mem::{align_of, size_of};
use core::slice;
use std::ffi::c_void;

use crate::common::{
    divide_round_up, om_common_copy16, om_common_copy32, om_common_copy64, om_common_copy8,
    om_common_copy_double_to_int64, om_common_copy_float_to_int16,
    om_common_copy_float_to_int16_log10, om_common_copy_float_to_int32, OmCompression_t,
    OmDataType_t, OmError_t, LUT_CHUNK_COUNT,
};
use crate::delta2d::{
    delta2d_encode16, delta2d_encode32, delta2d_encode64, delta2d_encode8, delta2d_encode_xor,
    delta2d_encode_xor_double,
};
use crate::fp::{fpxenc32, fpxenc64};
use crate::vp4::{
    p4ndenc128v16, p4ndenc128v32, p4ndenc64, p4ndenc8, p4nzenc128v16, p4nzenc128v32, p4nzenc64,
    p4nzenc8,
};

// ─── Struct layout ───────────────────────────────────────────────────────────
//
// C OmEncoder_t (40 bytes on x86-64 LP64):
//   *const u64 dimensions;  (8)
//   *const u64 chunks;      (8)
//   u64 dimension_count;    (8)
//   f32 scale_factor;       (4)
//   f32 add_offset;         (4)
//   u8  data_type;          (1)
//   u8  compression;        (1)
//   u8  bytes_per_element;  (1)
//   u8  bytes_per_element_compressed; (1)
//   [4 bytes implicit padding to align to 8] → NO, total = 8+8+8+4+4+1+1+1+1 = 36, rounds to 40.
//   Actually: pointers(16) + u64(8) + 2*f32(8) + 4*u8(4) = 36, padded to 40.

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

const _: () = assert!(size_of::<OmEncoder_t>() == 40);

// ─── Internal codec helpers ──────────────────────────────────────────────────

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

pub(crate) fn lut_buffer_size(look_up_table: &[u64]) -> Result<usize, crate::api::Error> {
    let mut tmp = [0u64; 64 + 32];
    let n_lut_chunks = look_up_table.len().div_ceil(LUT_CHUNK_COUNT as usize);
    let mut max_length = 0usize;
    for values in look_up_table.chunks(LUT_CHUNK_COUNT as usize) {
        // SAFETY: `tmp` includes the compressor's documented 32-value
        // headroom and `values` is a live exact input slice.
        let length = unsafe {
            crate::vp4::p4ndenc64(values.as_ptr(), values.len(), tmp.as_mut_ptr().cast::<u8>())
        };
        max_length = max_length.max(length);
    }
    max_length
        .checked_mul(n_lut_chunks)
        .and_then(|bytes| bytes.checked_add(32 * size_of::<u64>()))
        .ok_or(crate::api::Error::SizeOverflow)
}

pub(crate) fn compress_lut_slice(look_up_table: &[u64], output: &mut [u8]) -> usize {
    let n_lut_chunks = look_up_table.len().div_ceil(LUT_CHUNK_COUNT as usize);
    let lut_size = output.len() - 32 * size_of::<u64>();
    let lut_chunk_length = lut_size / n_lut_chunks;

    for (index, values) in look_up_table.chunks(LUT_CHUNK_COUNT as usize).enumerate() {
        let start = index * lut_chunk_length;
        let slot = &mut output[start..start + lut_chunk_length];
        // SAFETY: the exact slot size comes from `lut_buffer_size`, and each
        // source chunk has at most `LUT_CHUNK_COUNT` initialized elements.
        let written =
            unsafe { crate::vp4::p4ndenc64(values.as_ptr(), values.len(), slot.as_mut_ptr()) };
        slot[written..].fill(0);
    }
    lut_size
}

/// Native exact-slice chunk kernel shared by the safe API and the C adapter.
///
/// # Safety
///
/// `input` must contain elements of `data_type` with its declared element
/// width. The shapes must have equal lengths and describe `input`. `output`
/// and `chunk_buffer` must have the exact sizes computed by the validated
/// encoder configuration and must not alias either each other or `input`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn compress_chunk_slices(
    dimensions: &[usize],
    chunks: &[usize],
    scale_factor: f32,
    add_offset: f32,
    data_type: OmDataType_t,
    compression: OmCompression_t,
    bytes_per_element: usize,
    bytes_per_element_compressed: usize,
    input: &[u8],
    array_dimensions: &[usize],
    array_offset: &[usize],
    array_count: &[usize],
    chunk_index: usize,
    chunk_index_offset_in_this_array: usize,
    output: &mut [u8],
    chunk_buffer: &mut [u8],
) -> usize {
    compress_chunk_shapes(
        dimensions,
        chunks,
        scale_factor,
        add_offset,
        data_type,
        compression,
        bytes_per_element,
        bytes_per_element_compressed,
        input,
        array_dimensions,
        array_offset,
        array_count,
        chunk_index,
        chunk_index_offset_in_this_array,
        output,
        chunk_buffer,
    )
}

trait Shape {
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> usize;
}

impl Shape for [usize] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[usize]>::len(self)
    }

    #[inline(always)]
    fn get(&self, index: usize) -> usize {
        self[index]
    }
}

impl Shape for [u64] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[u64]>::len(self)
    }

    #[inline(always)]
    fn get(&self, index: usize) -> usize {
        self[index] as usize
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn compress_chunk_shapes<
    D: Shape + ?Sized,
    C: Shape + ?Sized,
    AD: Shape + ?Sized,
    AO: Shape + ?Sized,
    AC: Shape + ?Sized,
>(
    dimensions: &D,
    chunks: &C,
    scale_factor: f32,
    add_offset: f32,
    data_type: OmDataType_t,
    compression: OmCompression_t,
    bytes_per_element: usize,
    bytes_per_element_compressed: usize,
    input: &[u8],
    array_dimensions: &AD,
    array_offset: &AO,
    array_count: &AC,
    chunk_index: usize,
    chunk_index_offset_in_this_array: usize,
    output: &mut [u8],
    chunk_buffer: &mut [u8],
) -> usize {
    let dims = dimensions.len();
    debug_assert_eq!(chunks.len(), dims);
    debug_assert_eq!(array_dimensions.len(), dims);
    debug_assert_eq!(array_offset.len(), dims);
    debug_assert_eq!(array_count.len(), dims);

    let mut rolling_multiply = 1usize;
    let mut rolling_multiply_chunk = 1usize;
    let mut rolling_multiply_cube = 1usize;
    let mut read_coord = 0usize;
    let mut write_coord = 0usize;
    let mut linear_read_count = 1usize;
    let mut linear_read = true;
    let mut length_last = 0usize;

    for i in (0..dims).rev() {
        let dimension = dimensions.get(i);
        let chunk = chunks.get(i);
        let array_dimension = array_dimensions.get(i);
        let array_start = array_offset.get(i);
        let array_len = array_count.get(i);

        let n_chunks = dimension.div_ceil(chunk);
        let chunk_position = (chunk_index / rolling_multiply) % n_chunks;
        let source_chunk = (chunk_index_offset_in_this_array / rolling_multiply) % n_chunks;
        let length = ((chunk_position + 1) * chunk).min(dimension) - chunk_position * chunk;

        if i == dims - 1 {
            length_last = length;
        }
        read_coord += rolling_multiply_cube * (source_chunk * chunk + array_start);

        if i == dims - 1 && !(array_len == length && array_dimension == length) {
            linear_read_count = length;
            linear_read = false;
        }
        if linear_read && array_len == length && array_dimension == length {
            linear_read_count *= length;
        } else {
            linear_read = false;
        }

        rolling_multiply *= n_chunks;
        rolling_multiply_cube *= array_dimension;
        rolling_multiply_chunk *= length;
    }

    let length_in_chunk = rolling_multiply_chunk;
    loop {
        let input_start = bytes_per_element * read_coord;
        let input_length = bytes_per_element * linear_read_count;
        let output_start = bytes_per_element_compressed * write_coord;
        debug_assert!(input_start + input_length <= input.len());
        debug_assert!(
            output_start + bytes_per_element_compressed * linear_read_count <= chunk_buffer.len()
        );
        om_encode_copy(
            data_type,
            compression,
            linear_read_count as u64,
            scale_factor,
            add_offset,
            input.as_ptr().add(input_start),
            chunk_buffer.as_mut_ptr().add(output_start),
        );

        read_coord += linear_read_count - 1;
        write_coord += linear_read_count;

        rolling_multiply_cube = 1;
        linear_read = true;
        linear_read_count = 1;

        let mut advanced = false;
        for i in (0..dims).rev() {
            let array_dimension = array_dimensions.get(i);
            let array_start = array_offset.get(i);
            let array_len = array_count.get(i);
            let chunk = chunks.get(i);

            let position =
                ((read_coord / rolling_multiply_cube) % array_dimension - array_start) / chunk;
            let length = ((position + 1) * chunk).min(array_len) - position * chunk;
            read_coord += rolling_multiply_cube;

            if i == dims - 1 && !(array_len == length && array_dimension == length) {
                linear_read_count = length;
                linear_read = false;
            }
            if linear_read && array_len == length && array_dimension == length {
                linear_read_count *= length;
            } else {
                linear_read = false;
            }

            let position_in_chunk =
                ((read_coord / rolling_multiply_cube) % array_dimension - array_start) % chunk;
            if position_in_chunk != 0 && position_in_chunk != length {
                advanced = true;
                break;
            }
            read_coord -= length * rolling_multiply_cube;
            rolling_multiply_cube *= array_dimension;

            if i == 0 {
                om_encode_filter(
                    data_type,
                    compression,
                    chunk_buffer.as_mut_ptr(),
                    length_in_chunk as u64,
                    length_last as u64,
                );
                return om_encode_compress(
                    data_type,
                    compression,
                    chunk_buffer.as_ptr(),
                    length_in_chunk as u64,
                    output.as_mut_ptr(),
                ) as usize;
            }
        }
        if !advanced {
            return 0;
        }
    }
}

// ─── Public extern "C" functions ─────────────────────────────────────────────

pub unsafe fn om_encoder_init(
    encoder: *mut OmEncoder_t,
    scale_factor: f32,
    add_offset: f32,
    compression: OmCompression_t,
    data_type: OmDataType_t,
    dimensions: *const u64,
    chunks: *const u64,
    dimension_count: u64,
) -> OmError_t {
    om_encoder_init_ffi(
        encoder,
        scale_factor,
        add_offset,
        compression as u32,
        data_type as u32,
        dimensions,
        chunks,
        dimension_count,
    )
}

#[cfg_attr(not(feature = "benchmark-no-export"), export_name = "om_encoder_init")]
pub unsafe extern "C" fn om_encoder_init_ffi(
    encoder: *mut OmEncoder_t,
    scale_factor: f32,
    add_offset: f32,
    compression: u32,
    data_type: u32,
    dimensions: *const u64,
    chunks: *const u64,
    dimension_count: u64,
) -> OmError_t {
    if encoder.is_null() || dimensions.is_null() || chunks.is_null() {
        return OmError_t::ERROR_INVALID_PARAMETER;
    }
    if !crate::common::pointer_aligned(dimensions.cast(), align_of::<u64>())
        || !crate::common::pointer_aligned(chunks.cast(), align_of::<u64>())
    {
        return OmError_t::ERROR_INVALID_PARAMETER;
    }
    let count = match usize::try_from(dimension_count) {
        Ok(value) if value <= isize::MAX as usize / size_of::<u64>() => value,
        Err(_) => return OmError_t::ERROR_INVALID_DIMENSIONS,
        _ => return OmError_t::ERROR_INVALID_DIMENSIONS,
    };
    let dimensions_slice = slice::from_raw_parts(dimensions, count);
    let chunks_slice = slice::from_raw_parts(chunks, count);
    let mut native_dimensions = Vec::new();
    if native_dimensions.try_reserve_exact(count).is_err() {
        return OmError_t::ERROR_OUT_OF_BOUND_READ;
    }
    for &value in dimensions_slice {
        match usize::try_from(value) {
            Ok(value) => native_dimensions.push(value),
            Err(_) => return OmError_t::ERROR_INVALID_DIMENSIONS,
        }
    }
    let mut native_chunks = Vec::new();
    if native_chunks.try_reserve_exact(count).is_err() {
        return OmError_t::ERROR_OUT_OF_BOUND_READ;
    }
    for &value in chunks_slice {
        match usize::try_from(value) {
            Ok(value) => native_chunks.push(value),
            Err(_) => return OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS,
        }
    }
    let data_type = match u8::try_from(data_type)
        .ok()
        .and_then(|value| OmDataType_t::try_from(value).ok())
    {
        Some(value) => value,
        None => return OmError_t::ERROR_INVALID_DATA_TYPE,
    };
    let compression = match u8::try_from(compression)
        .ok()
        .and_then(|value| OmCompression_t::try_from(value).ok())
    {
        Some(value) => value,
        None => return OmError_t::ERROR_INVALID_COMPRESSION_TYPE,
    };

    // Match the C ABI exactly: after shape validation the public struct is
    // populated even when type/compression validation later returns an error.
    let enc = &mut *encoder;
    enc.scale_factor = scale_factor;
    enc.add_offset = add_offset;
    enc.dimensions = dimensions;
    enc.chunks = chunks;
    enc.dimension_count = dimension_count;
    enc.data_type = data_type as u8;
    enc.compression = compression as u8;

    let native = match crate::api::Encoder::new(
        &native_dimensions,
        &native_chunks,
        compression.into(),
        data_type.into(),
        scale_factor,
        add_offset,
    ) {
        Ok(value) => value,
        Err(crate::api::Error::SizeOverflow) => {
            return OmError_t::ERROR_OUT_OF_BOUND_READ;
        }
        Err(_) => {
            let mut error = OmError_t::ERROR_OK;
            enc.bytes_per_element = crate::common::om_get_bytes_per_element(data_type, &mut error);
            enc.bytes_per_element_compressed = crate::common::om_get_bytes_per_element_compressed(
                data_type,
                compression,
                &mut error,
            );
            return error;
        }
    };

    enc.bytes_per_element = native.bytes_per_element() as u8;
    enc.bytes_per_element_compressed = native.bytes_per_element_compressed() as u8;
    OmError_t::ERROR_OK
}

// ─── Public functions (safe wrappers around C-style struct access) ───────────

#[inline(always)]
pub fn om_encoder_count_chunks(encoder: &OmEncoder_t) -> u64 {
    let mut n: u64 = 1;
    for i in 0..encoder.dimension_count as usize {
        let d = unsafe { *encoder.dimensions.add(i) };
        let c = unsafe { *encoder.chunks.add(i) };
        if c == 0 {
            return 0;
        }
        n = match n.checked_mul(divide_round_up(d, c)) {
            Some(value) => value,
            None => return 0,
        };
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
        let chunk = *enc.chunks.add(i);
        if chunk == 0 {
            return 0;
        }
        n = match n.checked_mul(divide_round_up(*array_count.add(i), chunk)) {
            Some(value) => value,
            None => return 0,
        };
    }
    n
}

#[inline(always)]
pub fn om_encoder_chunk_buffer_size(encoder: &OmEncoder_t) -> u64 {
    let mut chunk_len: u64 = 1;
    for i in 0..encoder.dimension_count as usize {
        let c = unsafe { *encoder.chunks.add(i) };
        chunk_len = match chunk_len.checked_mul(c) {
            Some(value) => value,
            None => return 0,
        };
    }
    chunk_len
        .checked_mul(encoder.bytes_per_element_compressed as u64)
        .unwrap_or(0)
}

#[inline(always)]
pub fn om_encoder_compressed_chunk_buffer_size(encoder: &OmEncoder_t) -> u64 {
    let mut chunk_len: u64 = 1;
    for i in 0..encoder.dimension_count as usize {
        let c = unsafe { *encoder.chunks.add(i) };
        chunk_len = match chunk_len.checked_mul(c) {
            Some(value) => value,
            None => return 0,
        };
    }
    // P4NENC256_BOUND: compressor may write 32 integers more
    chunk_len
        .checked_add(32)
        .and_then(|elements| elements.checked_mul(encoder.bytes_per_element_compressed as u64))
        .and_then(|bytes| bytes.checked_add(chunk_len.div_ceil(256)))
        .unwrap_or(0)
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_lut_buffer_size(
    look_up_table: *const u64,
    look_up_table_count: u64,
) -> u64 {
    if look_up_table.is_null() {
        return 0;
    }
    let count = match usize::try_from(look_up_table_count) {
        Ok(value)
            if value <= isize::MAX as usize / size_of::<u64>()
                && crate::common::pointer_aligned(look_up_table.cast(), align_of::<u64>()) =>
        {
            value
        }
        Err(_) => return 0,
        _ => return 0,
    };
    lut_buffer_size(slice::from_raw_parts(look_up_table, count))
        .ok()
        .and_then(|size| u64::try_from(size).ok())
        .unwrap_or(0)
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_compress_lut(
    look_up_table: *const u64,
    look_up_table_count: u64,
    out: *mut u8,
    compressed_lut_buffer_size: u64,
) -> u64 {
    if look_up_table.is_null() || out.is_null() {
        return 0;
    }
    let count = match usize::try_from(look_up_table_count) {
        Ok(value)
            if value > 0
                && value <= isize::MAX as usize / size_of::<u64>()
                && crate::common::pointer_aligned(look_up_table.cast(), align_of::<u64>()) =>
        {
            value
        }
        _ => return 0,
    };
    let output_len = match usize::try_from(compressed_lut_buffer_size) {
        Ok(value) if value >= 32 * size_of::<u64>() && value <= isize::MAX as usize => value,
        _ => return 0,
    };
    let required = match lut_buffer_size(slice::from_raw_parts(look_up_table, count)) {
        Ok(value) => value,
        Err(_) => return 0,
    };
    if output_len < required {
        return 0;
    }
    let input_len = count * size_of::<u64>();
    if crate::common::byte_ranges_overlap(look_up_table.cast(), input_len, out, output_len) {
        return 0;
    }
    compress_lut_slice(
        slice::from_raw_parts(look_up_table, count),
        slice::from_raw_parts_mut(out, output_len),
    ) as u64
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
    if encoder.is_null()
        || array.is_null()
        || array_dimensions.is_null()
        || array_offset.is_null()
        || array_count.is_null()
        || out.is_null()
        || chunk_buffer.is_null()
    {
        return 0;
    }
    let enc = &*encoder;
    let dims = match usize::try_from(enc.dimension_count) {
        Ok(value) if value > 0 => value,
        _ => return 0,
    };
    if enc.dimensions.is_null() || enc.chunks.is_null() {
        return 0;
    }
    let dt = match OmDataType_t::try_from(enc.data_type) {
        Ok(value) => value,
        Err(()) => return 0,
    };
    let ct = match OmCompression_t::try_from(enc.compression) {
        Ok(value) => value,
        Err(()) => return 0,
    };
    let dimensions = slice::from_raw_parts(enc.dimensions, dims);
    let chunks = slice::from_raw_parts(enc.chunks, dims);
    let array_dimensions = slice::from_raw_parts(array_dimensions, dims);
    let array_offset = slice::from_raw_parts(array_offset, dims);
    let array_count = slice::from_raw_parts(array_count, dims);
    if dimensions
        .iter()
        .chain(chunks)
        .chain(array_dimensions)
        .chain(array_offset)
        .chain(array_count)
        .any(|&value| usize::try_from(value).is_err())
    {
        return 0;
    }
    let array_elements = match array_dimensions
        .iter()
        .try_fold(1usize, |total, &value| total.checked_mul(value as usize))
    {
        Some(value) => value,
        None => return 0,
    };
    let chunk_elements = match chunks
        .iter()
        .try_fold(1usize, |total, &value| total.checked_mul(value as usize))
    {
        Some(value) => value,
        None => return 0,
    };
    let bpe = enc.bytes_per_element as usize;
    let bpe_compressed = enc.bytes_per_element_compressed as usize;
    let input_len = match array_elements.checked_mul(bpe) {
        Some(value) => value,
        None => return 0,
    };
    let scratch_len = match chunk_elements.checked_mul(bpe_compressed) {
        Some(value) => value,
        None => return 0,
    };
    let output_len = match chunk_elements
        .checked_add(32)
        .and_then(|elements| elements.checked_mul(bpe_compressed))
        .and_then(|bytes| bytes.checked_add(chunk_elements.div_ceil(256)))
    {
        Some(value) => value,
        None => return 0,
    };
    if input_len > isize::MAX as usize
        || scratch_len > isize::MAX as usize
        || output_len > isize::MAX as usize
        || !crate::common::pointer_aligned(array.cast(), bpe)
        || !crate::common::pointer_aligned(chunk_buffer, bpe_compressed)
        || crate::common::byte_ranges_overlap(array.cast(), input_len, out, output_len)
        || crate::common::byte_ranges_overlap(array.cast(), input_len, chunk_buffer, scratch_len)
        || crate::common::byte_ranges_overlap(out, output_len, chunk_buffer, scratch_len)
    {
        return 0;
    }
    let chunk_index = match usize::try_from(chunk_index) {
        Ok(value) => value,
        Err(_) => return 0,
    };
    let chunk_index_offset_in_this_array = match usize::try_from(chunk_index_offset_in_this_array) {
        Ok(value) => value,
        Err(_) => return 0,
    };
    compress_chunk_shapes(
        dimensions,
        chunks,
        enc.scale_factor,
        enc.add_offset,
        dt,
        ct,
        bpe,
        bpe_compressed,
        slice::from_raw_parts(array.cast::<u8>(), input_len),
        array_dimensions,
        array_offset,
        array_count,
        chunk_index,
        chunk_index_offset_in_this_array,
        slice::from_raw_parts_mut(out, output_len),
        slice::from_raw_parts_mut(chunk_buffer, scratch_len),
    ) as u64
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn test_encoder_struct_size() {
        assert_eq!(size_of::<OmEncoder_t>(), 40);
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
        let n = om_encoder_count_chunks(&enc);
        assert_eq!(n, 10 * 10); // (100/10) * (200/20) = 10 * 10
    }

    #[test]
    fn ffi_size_accessors_return_zero_on_overflow() {
        let dimensions = [u64::MAX, 2];
        let chunks = [u64::MAX, 2];
        let encoder = OmEncoder_t {
            dimensions: dimensions.as_ptr(),
            chunks: chunks.as_ptr(),
            dimension_count: 2,
            scale_factor: 1.0,
            add_offset: 0.0,
            data_type: OmDataType_t::DATA_TYPE_UINT64_ARRAY as u8,
            compression: OmCompression_t::COMPRESSION_PFOR_DELTA2D as u8,
            bytes_per_element: 8,
            bytes_per_element_compressed: 8,
        };
        assert_eq!(om_encoder_chunk_buffer_size(&encoder), 0);
        assert_eq!(om_encoder_compressed_chunk_buffer_size(&encoder), 0);

        let unit_chunks = [1, 1];
        let encoder = OmEncoder_t {
            chunks: unit_chunks.as_ptr(),
            ..encoder
        };
        assert_eq!(om_encoder_count_chunks(&encoder), 0);
    }

    #[test]
    fn c_shim_rejects_invalid_discriminants_and_lut_overlap() {
        let dimensions = [8u64, 8];
        let chunks = [4u64, 4];
        let mut encoder = unsafe { core::mem::zeroed::<OmEncoder_t>() };
        assert_eq!(
            unsafe {
                om_encoder_init_ffi(
                    &mut encoder,
                    1.0,
                    0.0,
                    u32::MAX,
                    OmDataType_t::DATA_TYPE_FLOAT_ARRAY as u32,
                    dimensions.as_ptr(),
                    chunks.as_ptr(),
                    2,
                )
            },
            OmError_t::ERROR_INVALID_COMPRESSION_TYPE
        );
        assert_eq!(
            unsafe {
                om_encoder_init_ffi(
                    &mut encoder,
                    1.0,
                    0.0,
                    OmCompression_t::COMPRESSION_PFOR_DELTA2D as u32,
                    u32::MAX,
                    dimensions.as_ptr(),
                    chunks.as_ptr(),
                    2,
                )
            },
            OmError_t::ERROR_INVALID_DATA_TYPE
        );

        let mut lut = [0u64; 64];
        let lut_ptr = lut.as_mut_ptr();
        assert_eq!(
            unsafe {
                om_encoder_compress_lut(
                    lut_ptr.cast_const(),
                    lut.len() as u64,
                    lut_ptr.cast(),
                    (lut.len() * size_of::<u64>()) as u64,
                )
            },
            0
        );
    }
}
