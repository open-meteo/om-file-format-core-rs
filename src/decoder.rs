use core::ffi::c_void;
use core::mem::size_of;
use core::slice;

use crate::common::{
    divide_round_up, om_common_copy16, om_common_copy32, om_common_copy64, om_common_copy8,
    om_common_copy_int16_to_float, om_common_copy_int16_to_float_log10,
    om_common_copy_int32_to_float, om_common_copy_int64_to_double, om_get_bytes_per_element,
    om_get_bytes_per_element_compressed, om_max, om_min, OmCompression_t, OmDataType_t, OmError_t,
    LUT_CHUNK_COUNT,
};
use crate::delta2d::{
    delta2d_decode16, delta2d_decode32, delta2d_decode64, delta2d_decode8, delta2d_decode_xor,
    delta2d_decode_xor_double,
};
use crate::variable::{
    _om_variable_memory_layout, om_variable_get_chunks, om_variable_get_dimensions, OmHeaderV1_t,
    OmMemoryLayout_t, OmVariableArrayV3_t,
};

// Migration ABI. Pointer-bearing structures have target-dependent sizes.

/// Matches C's decoder state: 112 bytes on supported 64-bit targets, 88 on wasm32.
#[repr(C)]
pub struct OmDecoder_t {
    pub dimensions_count: u64,
    pub io_size_merge: u64,
    pub io_size_max: u64,
    pub lut_chunk_length: u64,
    pub lut_start: u64,
    pub number_of_chunks: u64,
    pub dimensions: *const u64,
    pub chunks: *const u64,
    pub read_offset: *const u64,
    pub read_count: *const u64,
    pub cube_dimensions: *const u64,
    pub cube_offset: *const u64, // Note: C has cube_dimensions before cube_offset
    pub scale_factor: f32,
    pub add_offset: f32,
    pub data_type: u8,
    pub compression: u8,
    pub bytes_per_element: u8,
    pub bytes_per_element_compressed: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OmRange_t {
    pub lowerBound: u64,
    pub upperBound: u64,
}

/// Index/data batching state, 64 bytes on supported targets.
#[repr(C)]
pub struct OmDecoder_indexRead_t {
    pub offset: u64,
    pub count: u64,
    pub indexRange: OmRange_t,
    pub chunkIndex: OmRange_t,
    pub nextChunk: OmRange_t,
}

pub type OmDecoder_dataRead_t = OmDecoder_indexRead_t;

/// Size of caller-owned decoder storage for this target's C ABI.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub extern "C" fn om_decoder_size() -> usize {
    size_of::<OmDecoder_t>()
}

// ─── Size assertions ────────────────────────────────────────────────────────

const _: () = assert!(size_of::<OmRange_t>() == 16);
const _: () = assert!(size_of::<OmDecoder_indexRead_t>() == 64);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<OmDecoder_t>() == 112);
#[cfg(target_arch = "wasm32")]
const _: () = assert!(size_of::<OmDecoder_t>() == 88);

// ─── Internal helpers ────────────────────────────────────────────────────────

#[inline(always)]
unsafe fn om_decode_filter(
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
    let total = len0 * len1;
    match compression_type {
        COMPRESSION_PFOR_DELTA2D_INT16 | COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => {
            delta2d_decode16(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut i16, total),
            );
        }
        COMPRESSION_FPX_XOR2D => match data_type {
            DATA_TYPE_FLOAT_ARRAY => delta2d_decode_xor(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut f32, total),
            ),
            DATA_TYPE_DOUBLE_ARRAY => delta2d_decode_xor_double(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut f64, total),
            ),
            _ => {}
        },
        COMPRESSION_PFOR_DELTA2D => match data_type {
            DATA_TYPE_INT8_ARRAY | DATA_TYPE_UINT8_ARRAY => delta2d_decode8(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut i8, total),
            ),
            DATA_TYPE_INT16_ARRAY | DATA_TYPE_UINT16_ARRAY => delta2d_decode16(
                len0,
                len1,
                slice::from_raw_parts_mut(data as *mut i16, total),
            ),
            DATA_TYPE_INT32_ARRAY | DATA_TYPE_UINT32_ARRAY | DATA_TYPE_FLOAT_ARRAY => {
                delta2d_decode32(
                    len0,
                    len1,
                    slice::from_raw_parts_mut(data as *mut i32, total),
                )
            }
            DATA_TYPE_INT64_ARRAY | DATA_TYPE_UINT64_ARRAY | DATA_TYPE_DOUBLE_ARRAY => {
                delta2d_decode64(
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
unsafe fn om_decode_copy(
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
            let in_slice = slice::from_raw_parts(input as *const i16, n);
            let out_slice = slice::from_raw_parts_mut(output as *mut f32, n);
            om_common_copy_int16_to_float(in_slice, out_slice, scale_factor, add_offset);
        }
        COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => {
            let in_slice = slice::from_raw_parts(input as *const i16, n);
            let out_slice = slice::from_raw_parts_mut(output as *mut f32, n);
            om_common_copy_int16_to_float_log10(in_slice, out_slice, scale_factor);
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
                let in_slice = slice::from_raw_parts(input as *const i32, n);
                let out_slice = slice::from_raw_parts_mut(output as *mut f32, n);
                om_common_copy_int32_to_float(in_slice, out_slice, scale_factor, add_offset);
            }
            DATA_TYPE_INT64_ARRAY | DATA_TYPE_UINT64_ARRAY => {
                let in_slice = slice::from_raw_parts(input, n * 8);
                let out_slice = slice::from_raw_parts_mut(output, n * 8);
                om_common_copy64(in_slice, out_slice);
            }
            DATA_TYPE_DOUBLE_ARRAY => {
                let in_slice = slice::from_raw_parts(input as *const i64, n);
                let out_slice = slice::from_raw_parts_mut(output as *mut f64, n);
                om_common_copy_int64_to_double(in_slice, out_slice, scale_factor, add_offset);
            }
            _ => {}
        },
        COMPRESSION_NONE => {}
    }
}

/// Advance chunk_index by one step through the multi-dimensional chunk space.
/// Returns false when all chunks have been exhausted.
#[inline(always)]
fn next_chunk_position(decoder: &OmDecoder_t, chunk_index: &mut OmRange_t) -> bool {
    let mut rolling_multiply: u64 = 1;
    let mut linear_read_count: u64 = 1;
    let mut linear_read = true;
    let dims = decoder.dimensions_count as usize;

    for i_fwd in 0..dims {
        let i = dims - i_fwd - 1;
        let dimension = unsafe { decoder.dimensions.add(i).read_unaligned() };
        let chunk = unsafe { decoder.chunks.add(i).read_unaligned() };
        let read_count = unsafe { *decoder.read_count.add(i) };

        let n_chunks = divide_round_up(dimension, chunk);
        let chunk_lower = unsafe { *decoder.read_offset.add(i) } / chunk;
        let chunk_upper =
            divide_round_up(unsafe { *decoder.read_offset.add(i) } + read_count, chunk);
        let chunk_count = chunk_upper - chunk_lower;

        chunk_index.lowerBound = chunk_index.lowerBound.wrapping_add(rolling_multiply);

        if i == dims - 1 && dimension != read_count {
            linear_read_count = chunk_count;
            linear_read = false;
        }
        if linear_read && dimension == read_count {
            linear_read_count = linear_read_count.wrapping_mul(n_chunks);
        } else {
            linear_read = false;
        }

        let c0 = (chunk_index.lowerBound / rolling_multiply) % n_chunks;
        if c0 != chunk_upper && c0 != 0 {
            break;
        }

        chunk_index.lowerBound = chunk_index
            .lowerBound
            .wrapping_sub(chunk_count.wrapping_mul(rolling_multiply));
        rolling_multiply = rolling_multiply.wrapping_mul(n_chunks);

        if i == 0 {
            chunk_index.upperBound = chunk_index.lowerBound;
            return false;
        }
    }

    chunk_index.upperBound = chunk_index.lowerBound.wrapping_add(linear_read_count);
    true
}

// ─── Public extern "C" functions ─────────────────────────────────────────────

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_init(
    decoder: *mut OmDecoder_t,
    variable: *const c_void,
    dimension_count: u64,
    read_offset: *const u64,
    read_count: *const u64,
    cube_offset: *const u64,
    cube_dimensions: *const u64,
    io_size_merge: u64,
    io_size_max: u64,
) -> OmError_t {
    if decoder.is_null() || variable.is_null() {
        return OmError_t::ERROR_INVALID_PARAMETER;
    }
    if dimension_count > 0 && (read_offset.is_null() || read_count.is_null()) {
        return OmError_t::ERROR_INVALID_PARAMETER;
    }
    if dimension_count == 0 || dimension_count > (isize::MAX as u64) / 8 {
        return OmError_t::ERROR_INVALID_DIMENSIONS;
    }

    let scale_factor: f32;
    let add_offset: f32;
    let dimensions: *const u64;
    let chunks: *const u64;
    let data_type_raw: u8;
    let compression_raw: u8;
    let lut_start: u64;
    let mut lut_chunk_length: u64;
    let lut_size: u64;

    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => {
            if dimension_count != 2 {
                return OmError_t::ERROR_INVALID_DIMENSIONS;
            }
            let meta_ptr = variable as *const OmHeaderV1_t;
            let meta = meta_ptr.read_unaligned();
            scale_factor = meta.scale_factor;
            add_offset = 0.0;
            data_type_raw = OmDataType_t::DATA_TYPE_FLOAT_ARRAY as u8;
            compression_raw = if meta.version == 1 {
                OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16 as u8
            } else {
                meta.compression_type
            };
            lut_chunk_length = 0;
            lut_start = 40; // sizeof(OmHeaderV1_t)
            lut_size = 0;
            dimensions = core::ptr::addr_of!((*meta_ptr).dim0);
            chunks = core::ptr::addr_of!((*meta_ptr).chunk0);
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => {
            let meta = (variable as *const OmVariableArrayV3_t).read_unaligned();
            if dimension_count != meta.dimension_count {
                return OmError_t::ERROR_INVALID_DIMENSIONS;
            }
            scale_factor = meta.scale_factor;
            add_offset = meta.add_offset;
            data_type_raw = meta.data_type;
            compression_raw = meta.compression_type;
            lut_size = meta.lut_size;
            lut_start = meta.lut_offset;
            dimensions = om_variable_get_dimensions(variable);
            chunks = om_variable_get_chunks(variable);
            lut_chunk_length = 1;
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => {
            return OmError_t::ERROR_INVALID_DATA_TYPE;
        }
    }

    // Validate dimensions and compute total chunk count
    let (mut total_elements, mut chunk_elements, mut cube_elements) = (1u64, 1u64, 1u64);
    let mut n_chunks: u64 = 1;
    for i in 0..dimension_count as usize {
        let dim = dimensions.add(i).read_unaligned();
        let chk = chunks.add(i).read_unaligned();
        let roff = *read_offset.add(i);
        let rcnt = *read_count.add(i);

        if dim == 0 {
            return OmError_t::ERROR_INVALID_DIMENSIONS;
        }
        if chk == 0 || chk > dim {
            return OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS;
        }
        if roff >= dim {
            return OmError_t::ERROR_INVALID_READ_OFFSET;
        }
        if rcnt > dim - roff {
            return OmError_t::ERROR_INVALID_READ_COUNT;
        }

        let coff = if cube_offset.is_null() {
            0
        } else {
            *cube_offset.add(i)
        };
        let cdim = if cube_dimensions.is_null() {
            rcnt
        } else {
            *cube_dimensions.add(i)
        };
        if coff > cdim || rcnt > cdim - coff {
            return OmError_t::ERROR_INVALID_CUBE_OFFSET;
        }

        {
            let Some(total) = total_elements.checked_mul(dim) else {
                return OmError_t::ERROR_INVALID_DIMENSIONS;
            };
            let Some(chunk_total) = chunk_elements.checked_mul(chk) else {
                return OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS;
            };
            let Some(cube_total) = cube_elements.checked_mul(cdim) else {
                return OmError_t::ERROR_INVALID_CUBE_OFFSET;
            };
            total_elements = total;
            chunk_elements = chunk_total;
            cube_elements = cube_total;
        }
        n_chunks = match n_chunks.checked_mul(divide_round_up(dim, chk)) {
            Some(value) => value,
            None => return OmError_t::ERROR_INVALID_DIMENSIONS,
        };
    }

    // Compute lut_chunk_length for V3
    let compressed_lut = lut_chunk_length > 0;
    if lut_chunk_length > 0 {
        let Some(lut_entries) = n_chunks.checked_add(1) else {
            return OmError_t::ERROR_INVALID_DIMENSIONS;
        };
        let n_lut_chunks = divide_round_up(lut_entries, LUT_CHUNK_COUNT);
        lut_chunk_length = lut_size / n_lut_chunks;
    }

    let dec = &mut *decoder;
    dec.number_of_chunks = n_chunks;
    dec.scale_factor = scale_factor;
    dec.add_offset = add_offset;
    dec.dimensions = dimensions;
    dec.dimensions_count = dimension_count;
    dec.chunks = chunks;
    dec.read_offset = read_offset;
    dec.read_count = read_count;
    dec.cube_offset = cube_offset;
    dec.cube_dimensions = cube_dimensions;
    dec.lut_chunk_length = lut_chunk_length;
    dec.lut_start = lut_start;
    dec.io_size_merge = io_size_merge;
    dec.io_size_max = io_size_max;
    dec.data_type = data_type_raw;
    dec.compression = compression_raw;

    let mut error = OmError_t::ERROR_OK;
    let data_type = match OmDataType_t::try_from(data_type_raw) {
        Ok(value) => value,
        Err(()) => {
            dec.bytes_per_element = 0;
            dec.bytes_per_element_compressed = 0;
            return OmError_t::ERROR_INVALID_DATA_TYPE;
        }
    };
    dec.bytes_per_element = om_get_bytes_per_element(data_type, &mut error);
    let compression = match OmCompression_t::try_from(compression_raw) {
        Ok(value) => value,
        Err(()) => {
            // C's default compression branch returns the uncompressed element
            // width after setting ERROR_INVALID_COMPRESSION_TYPE.
            dec.bytes_per_element_compressed = dec.bytes_per_element;
            return OmError_t::ERROR_INVALID_COMPRESSION_TYPE;
        }
    };
    dec.bytes_per_element_compressed =
        om_get_bytes_per_element_compressed(data_type, compression, &mut error);
    {
        for count in [total_elements, chunk_elements, cube_elements] {
            if crate::codec_adapter::span(count, dec.bytes_per_element as usize).is_err() {
                return OmError_t::ERROR_INVALID_DIMENSIONS;
            }
        }
        if lut_start.checked_add(lut_size).is_none() {
            return OmError_t::ERROR_INVALID_DIMENSIONS;
        }
        if compressed_lut {
            // A zero slot would incorrectly select the legacy flat-LUT path.
            // All V3 slots occupy the same padded span, including the final slot.
            let slots = divide_round_up(n_chunks + 1, LUT_CHUNK_COUNT);
            if lut_chunk_length == 0 || lut_size % slots != 0 {
                return OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
        } else if n_chunks
            .checked_mul(size_of::<u64>() as u64)
            .and_then(|size| lut_start.checked_add(size))
            .is_none()
        {
            return OmError_t::ERROR_OUT_OF_BOUND_READ;
        }
    }
    error
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_init_index_read(
    decoder: *const OmDecoder_t,
    index_read: *mut OmDecoder_indexRead_t,
) {
    if decoder.is_null() || index_read.is_null() {
        return;
    }
    let dec = &*decoder;
    let dims = dec.dimensions_count as usize;

    let mut chunk_start: u64 = 0;
    let mut chunk_end: u64 = 1;

    for i in 0..dims {
        let dimension = dec.dimensions.add(i).read_unaligned();
        let chunk = dec.chunks.add(i).read_unaligned();
        let read_off = *dec.read_offset.add(i);
        let read_cnt = *dec.read_count.add(i);

        let chunk_lower = read_off / chunk;
        let chunk_upper = divide_round_up(read_off + read_cnt, chunk);
        let chunk_count = chunk_upper - chunk_lower;
        let n_chunks = divide_round_up(dimension, chunk);

        chunk_start = chunk_start.wrapping_mul(n_chunks).wrapping_add(chunk_lower);
        if read_cnt == dimension {
            chunk_end = chunk_end.wrapping_mul(n_chunks);
        } else {
            chunk_end = chunk_start + chunk_count;
        }
    }

    let ir = &mut *index_read;
    ir.offset = 0;
    ir.count = 0;
    ir.indexRange.lowerBound = 0;
    ir.indexRange.upperBound = 0;
    ir.chunkIndex.lowerBound = 0;
    ir.chunkIndex.upperBound = 0;
    ir.nextChunk.lowerBound = chunk_start;
    ir.nextChunk.upperBound = chunk_end;
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_next_index_read(
    decoder: *const OmDecoder_t,
    index_read: *mut OmDecoder_indexRead_t,
) -> bool {
    if decoder.is_null() || index_read.is_null() {
        return false;
    }
    let dec = &*decoder;
    let ir = &mut *index_read;

    if ir.nextChunk.lowerBound >= ir.nextChunk.upperBound {
        return false;
    }

    ir.chunkIndex = OmRange_t {
        lowerBound: ir.nextChunk.lowerBound,
        upperBound: ir.nextChunk.upperBound,
    };
    ir.indexRange.lowerBound = ir.nextChunk.lowerBound;

    let mut chunk_idx = ir.nextChunk.lowerBound;

    let is_v3_lut = dec.lut_chunk_length > 1;
    let lut_chunk_elem_count = if is_v3_lut { LUT_CHUNK_COUNT } else { 1 };
    let lut_chunk_len = if is_v3_lut {
        dec.lut_chunk_length
    } else {
        size_of::<u64>() as u64
    };
    let io_size_max = dec.io_size_max;

    let align_offset = if is_v3_lut || ir.indexRange.lowerBound == 0 {
        0u64
    } else {
        1u64
    };
    let end_align_offset = if is_v3_lut { 1u64 } else { 0u64 };

    let read_start =
        (ir.nextChunk.lowerBound - align_offset) / lut_chunk_elem_count * lut_chunk_len;

    loop {
        let max_read = io_size_max / lut_chunk_len * lut_chunk_elem_count;
        let next_chunk_cnt = ir.nextChunk.upperBound - ir.nextChunk.lowerBound;
        let next_increment = om_max(
            1,
            om_min(max_read.saturating_sub(1), next_chunk_cnt.saturating_sub(1)),
        );

        if ir.nextChunk.lowerBound + next_increment >= ir.nextChunk.upperBound {
            if !next_chunk_position(dec, &mut ir.nextChunk) {
                break;
            }
            let read_end_next = divide_round_up(
                ir.nextChunk.lowerBound + end_align_offset,
                lut_chunk_elem_count,
            ) * lut_chunk_len;
            let read_start_next = read_end_next - lut_chunk_len;
            let read_end_prev = chunk_idx / lut_chunk_elem_count * lut_chunk_len;
            if read_end_next - read_start > io_size_max {
                break;
            }
            if read_start_next - read_end_prev > dec.io_size_merge {
                break;
            }
        } else {
            let read_end_next = (ir.nextChunk.lowerBound + next_increment + end_align_offset)
                / lut_chunk_elem_count
                * lut_chunk_len;
            if read_end_next - read_start > io_size_max {
                ir.nextChunk.lowerBound += 1;
                break;
            }
            ir.nextChunk.lowerBound += next_increment;
        }
        chunk_idx = ir.nextChunk.lowerBound;
    }

    let read_end = ((chunk_idx + end_align_offset) / lut_chunk_elem_count + 1) * lut_chunk_len;
    ir.offset = dec.lut_start + read_start;
    ir.count = read_end - read_start;
    ir.indexRange.upperBound = chunk_idx + 1;
    true
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_init_data_read(
    data_read: *mut OmDecoder_dataRead_t,
    index_read: *const OmDecoder_indexRead_t,
) {
    if data_read.is_null() || index_read.is_null() {
        return;
    }
    let dr = &mut *data_read;
    let ir = &*index_read;
    dr.offset = 0;
    dr.count = 0;
    dr.indexRange = OmRange_t {
        lowerBound: ir.indexRange.lowerBound,
        upperBound: ir.indexRange.upperBound,
    };
    dr.chunkIndex.lowerBound = 0;
    dr.chunkIndex.upperBound = 0;
    dr.nextChunk = OmRange_t {
        lowerBound: ir.chunkIndex.lowerBound,
        upperBound: ir.chunkIndex.upperBound,
    };
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_next_data_read(
    decoder: *const OmDecoder_t,
    data_read: *mut OmDecoder_dataRead_t,
    index_data: *const c_void,
    index_data_size: u64,
    error: *mut OmError_t,
) -> bool {
    if decoder.is_null() || data_read.is_null() {
        return false;
    }
    if index_data.is_null() || crate::codec_adapter::span(index_data_size, 1).is_err() {
        if !error.is_null() {
            *error = OmError_t::ERROR_INVALID_PARAMETER;
        }
        return false;
    }
    let dec = &*decoder;
    let dr = &mut *data_read;

    if dr.nextChunk.lowerBound >= dr.nextChunk.upperBound {
        return false;
    }

    let mut chunk_idx = dr.nextChunk.lowerBound;
    dr.chunkIndex.lowerBound = chunk_idx;
    let number_of_chunks = dec.number_of_chunks;

    // Version 1: flat u64 LUT
    if dec.lut_chunk_length == 0 {
        let data = index_data as *const u64;
        let is_offset0 = dr.indexRange.lowerBound == 0;
        let start_offset = if is_offset0 { 1u64 } else { 0u64 };

        let read_pos = chunk_idx
            .saturating_sub(dr.indexRange.lowerBound)
            .saturating_sub(start_offset);
        if !(is_offset0 && chunk_idx == 0)
            && (read_pos + 1) * size_of::<u64>() as u64 > index_data_size
        {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        }
        let start_pos = if is_offset0 && chunk_idx == 0 {
            0
        } else {
            data.add(read_pos as usize).read_unaligned()
        };
        let mut end_pos = start_pos;

        loop {
            let rp = dr.nextChunk.lowerBound - dr.indexRange.lowerBound + 1 - start_offset;
            if (rp + 1) * size_of::<u64>() as u64 > index_data_size {
                if !error.is_null() {
                    *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
                }
                return false;
            }
            let data_end_pos = data.add(rp as usize).read_unaligned();

            if data_end_pos < end_pos {
                if !error.is_null() {
                    *error = OmError_t::ERROR_DEFLATED_SIZE_MISMATCH;
                }
                return false;
            }
            if start_pos != end_pos
                && (data_end_pos - start_pos > dec.io_size_max
                    || data_end_pos - end_pos > dec.io_size_merge)
            {
                break;
            }
            end_pos = data_end_pos;
            chunk_idx = dr.nextChunk.lowerBound;

            if dr.nextChunk.lowerBound + 1 >= dr.nextChunk.upperBound {
                if !next_chunk_position(dec, &mut dr.nextChunk) {
                    break;
                }
            } else {
                dr.nextChunk.lowerBound += 1;
            }

            if dr.nextChunk.lowerBound >= dr.indexRange.upperBound {
                dr.nextChunk.lowerBound = 0;
                dr.nextChunk.upperBound = 0;
                break;
            }
        }

        let om_header_v1_length = size_of::<OmHeaderV1_t>() as u64;
        let data_start = number_of_chunks
            .checked_mul(size_of::<u64>() as u64)
            .and_then(|size| om_header_v1_length.checked_add(size));
        let offset = data_start.and_then(|base| base.checked_add(start_pos));
        let end = data_start.and_then(|base| base.checked_add(end_pos));
        let (Some(offset), Some(_)) = (offset, end) else {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        };
        dr.offset = offset;
        dr.count = end_pos - start_pos;
        dr.chunkIndex.upperBound = chunk_idx + 1;
        return true;
    }

    // V3: compressed LUT
    let index_data_ptr = index_data as *const u8;
    // Native VP4 decoders honor the exact output length, so the historical
    // translated-code headroom only increased the per-batch stack clear.
    let mut uncompressed_lut = [0u64; LUT_CHUNK_COUNT as usize];
    let lut_chunk_length = dec.lut_chunk_length;
    let mut lut_chunk = chunk_idx / LUT_CHUNK_COUNT;
    let first_lut_chunk = dr.indexRange.lowerBound / LUT_CHUNK_COUNT;

    // Decompress first LUT chunk
    {
        let this_elem_count = om_min((lut_chunk + 1) * LUT_CHUNK_COUNT, number_of_chunks + 1)
            - lut_chunk * LUT_CHUNK_COUNT;
        let Some(start) = lut_chunk
            .checked_sub(first_lut_chunk)
            .and_then(|n| n.checked_mul(lut_chunk_length))
        else {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        };
        if start
            .checked_add(lut_chunk_length)
            .is_none_or(|end| end > index_data_size)
            || this_elem_count > LUT_CHUNK_COUNT
        {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        }
        if let Err(value) = crate::codec_adapter::decode_lut(
            index_data_ptr.add(start as usize),
            lut_chunk_length,
            &mut uncompressed_lut[..this_elem_count as usize],
        ) {
            if !error.is_null() {
                *error = value;
            }
            return false;
        }
    }

    let start_pos = uncompressed_lut[(chunk_idx % LUT_CHUNK_COUNT) as usize];
    let mut end_pos = start_pos;

    loop {
        let next_lut_chunk = (dr.nextChunk.lowerBound + 1) / LUT_CHUNK_COUNT;
        if next_lut_chunk != lut_chunk {
            let next_elem_count =
                om_min((next_lut_chunk + 1) * LUT_CHUNK_COUNT, number_of_chunks + 1)
                    - next_lut_chunk * LUT_CHUNK_COUNT;
            let Some(start) = next_lut_chunk
                .checked_sub(first_lut_chunk)
                .and_then(|n| n.checked_mul(lut_chunk_length))
            else {
                if !error.is_null() {
                    *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
                }
                return false;
            };
            if start
                .checked_add(lut_chunk_length)
                .is_none_or(|end| end > index_data_size)
                || next_elem_count > LUT_CHUNK_COUNT
            {
                if !error.is_null() {
                    *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
                }
                return false;
            }
            if let Err(value) = crate::codec_adapter::decode_lut(
                index_data_ptr.add(start as usize),
                lut_chunk_length,
                &mut uncompressed_lut[..next_elem_count as usize],
            ) {
                if !error.is_null() {
                    *error = value;
                }
                return false;
            }
            lut_chunk = next_lut_chunk;
        }

        let data_end_pos =
            uncompressed_lut[((dr.nextChunk.lowerBound + 1) % LUT_CHUNK_COUNT) as usize];
        if data_end_pos < end_pos {
            if !error.is_null() {
                *error = OmError_t::ERROR_DEFLATED_SIZE_MISMATCH;
            }
            return false;
        }

        if start_pos != end_pos
            && (data_end_pos - start_pos > dec.io_size_max
                || data_end_pos - end_pos > dec.io_size_merge)
        {
            break;
        }
        end_pos = data_end_pos;
        chunk_idx = dr.nextChunk.lowerBound;

        if chunk_idx + 1 >= dr.nextChunk.upperBound {
            if !next_chunk_position(dec, &mut dr.nextChunk) {
                break;
            }
        } else {
            dr.nextChunk.lowerBound += 1;
        }

        if dr.nextChunk.lowerBound >= dr.indexRange.upperBound {
            dr.nextChunk.lowerBound = 0;
            dr.nextChunk.upperBound = 0;
            break;
        }
    }

    dr.offset = start_pos;
    dr.count = end_pos - start_pos;
    dr.chunkIndex.upperBound = chunk_idx + 1;
    true
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_read_buffer_size(decoder: *const OmDecoder_t) -> u64 {
    if decoder.is_null() {
        return 0;
    }
    let dec = &*decoder;
    if dec.chunks.is_null() || crate::codec_adapter::span(dec.dimensions_count, 8).is_err() {
        return 0;
    }
    let mut count = 1u64;
    for i in 0..dec.dimensions_count as usize {
        let Some(next) = count.checked_mul(dec.chunks.add(i).read_unaligned()) else {
            return 0;
        };
        count = next;
    }
    count
        .checked_mul(dec.bytes_per_element as u64)
        .filter(|&n| n <= isize::MAX as u64)
        .unwrap_or(0)
}

fn decode_chunk(
    decoder: &OmDecoder_t,
    data_type: OmDataType_t,
    compression: OmCompression_t,
    chunk_index: u64,
    data: *const u8,
    data_size: u64,
    into: *mut u8,
    chunk_buffer: *mut u8,
) -> Result<u64, OmError_t> {
    let dims = decoder.dimensions_count as usize;
    let mut rolling_multiply: u64 = 1;
    let mut rolling_multiply_chunk: u64 = 1;
    let mut rolling_multiply_cube: u64 = 1;

    let mut d: i64 = 0;
    let mut q: i64 = 0;
    let mut linear_read_count: i64 = 1;
    let mut linear_read = true;
    let mut length_last: u64 = 0;
    let mut no_data = false;

    for i_fwd in 0..dims {
        let i = dims - i_fwd - 1;
        let dimension = unsafe { decoder.dimensions.add(i).read_unaligned() };
        let chunk = unsafe { decoder.chunks.add(i).read_unaligned() };
        let read_offset = unsafe { *decoder.read_offset.add(i) };
        let read_count = unsafe { *decoder.read_count.add(i) };
        let cube_offset_v = if decoder.cube_offset.is_null() {
            0
        } else {
            unsafe { *decoder.cube_offset.add(i) }
        };
        let cube_dimension = if decoder.cube_dimensions.is_null() {
            read_count
        } else {
            unsafe { *decoder.cube_dimensions.add(i) }
        };

        let n_chunks = divide_round_up(dimension, chunk);
        let c0 = (chunk_index / rolling_multiply) % n_chunks;
        let chunk_global_start = c0 * chunk;
        let chunk_global_end = om_min((c0 + 1) * chunk, dimension);
        let length0 = chunk_global_end - chunk_global_start;
        let clamped_global_start = om_max(chunk_global_start, read_offset);
        let clamped_global_end = om_min(chunk_global_end, read_offset + read_count);
        let clamped_local_start = clamped_global_start - c0 * chunk;
        let length_read = clamped_global_end.saturating_sub(clamped_global_start);

        if read_offset + read_count <= chunk_global_start || read_offset >= chunk_global_end {
            no_data = true;
        }

        if i == dims - 1 {
            length_last = length0;
        }

        let d0 = clamped_local_start;
        let t0 = chunk_global_start
            .wrapping_sub(read_offset)
            .wrapping_add(d0);
        let q0 = t0 + cube_offset_v;

        d += (rolling_multiply_chunk * d0) as i64;
        q += (rolling_multiply_cube * q0) as i64;

        if i == dims - 1
            && !(length_read == length0 && read_count == length0 && cube_dimension == length0)
        {
            linear_read_count = length_read as i64;
            linear_read = false;
        }
        if linear_read
            && length_read == length0
            && read_count == length0
            && cube_dimension == length0
        {
            linear_read_count = linear_read_count.wrapping_mul(length0 as i64);
        } else {
            linear_read = false;
        }

        rolling_multiply = rolling_multiply.wrapping_mul(n_chunks);
        rolling_multiply_cube = rolling_multiply_cube.wrapping_mul(cube_dimension);
        rolling_multiply_chunk = rolling_multiply_chunk.wrapping_mul(length0);
    }

    let length_in_chunk = rolling_multiply_chunk;
    let bpe_c = decoder.bytes_per_element_compressed as usize;
    let bpe = decoder.bytes_per_element as usize;
    let uncompressed_bytes = unsafe {
        crate::codec_adapter::decode(
            data_type,
            compression,
            data,
            data_size,
            length_in_chunk,
            chunk_buffer,
        )?
    };

    if no_data {
        return Ok(uncompressed_bytes);
    }

    unsafe {
        om_decode_filter(
            data_type,
            compression,
            chunk_buffer,
            length_in_chunk,
            length_last,
        );
    }

    // Copy loop
    loop {
        unsafe {
            om_decode_copy(
                data_type,
                compression,
                linear_read_count as u64,
                decoder.scale_factor,
                decoder.add_offset,
                chunk_buffer.add(d as usize * bpe_c),
                into.add(q as usize * bpe),
            );
        }

        q += linear_read_count - 1;
        d += linear_read_count - 1;

        rolling_multiply = 1;
        rolling_multiply_cube = 1;
        rolling_multiply_chunk = 1;
        linear_read_count = 1;
        linear_read = true;

        for i_fwd in 0..dims {
            let i = dims - i_fwd - 1;
            let dimension = unsafe { decoder.dimensions.add(i).read_unaligned() };
            let chunk = unsafe { decoder.chunks.add(i).read_unaligned() };
            let read_offset = unsafe { *decoder.read_offset.add(i) };
            let read_count = unsafe { *decoder.read_count.add(i) };
            let cube_dimension = if decoder.cube_dimensions.is_null() {
                read_count
            } else {
                unsafe { *decoder.cube_dimensions.add(i) }
            };

            let n_chunks = divide_round_up(dimension, chunk);
            let c0 = (chunk_index / rolling_multiply) % n_chunks;
            let chunk_global_start = c0 * chunk;
            let chunk_global_end = om_min((c0 + 1) * chunk, dimension);
            let length0 = chunk_global_end - chunk_global_start;
            let clamped_global_start = om_max(chunk_global_start, read_offset);
            let clamped_global_end = om_min(chunk_global_end, read_offset + read_count);
            let clamped_local_end = clamped_global_end - chunk_global_start;
            let length_read = clamped_global_end.saturating_sub(clamped_global_start);

            d += rolling_multiply_chunk as i64;
            q += rolling_multiply_cube as i64;

            if i == dims - 1
                && !(length_read == length0 && read_count == length0 && cube_dimension == length0)
            {
                linear_read_count = length_read as i64;
                linear_read = false;
            }
            if linear_read
                && length_read == length0
                && read_count == length0
                && cube_dimension == length0
            {
                linear_read_count = linear_read_count.wrapping_mul(length0 as i64);
            } else {
                linear_read = false;
            }

            let d0 = (d as u64 / rolling_multiply_chunk) % length0;
            if d0 != clamped_local_end && d0 != 0 {
                break;
            }

            d -= (length_read * rolling_multiply_chunk) as i64;
            q -= (length_read * rolling_multiply_cube) as i64;

            rolling_multiply = rolling_multiply.wrapping_mul(n_chunks);
            rolling_multiply_cube = rolling_multiply_cube.wrapping_mul(cube_dimension);
            rolling_multiply_chunk = rolling_multiply_chunk.wrapping_mul(length0);

            if i == 0 {
                return Ok(uncompressed_bytes);
            }
        }
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_decode_chunks(
    decoder: *const OmDecoder_t,
    chunk: OmRange_t,
    data: *const c_void,
    data_size: u64,
    into: *mut c_void,
    chunk_buffer: *mut c_void,
    error: *mut OmError_t,
) -> bool {
    if decoder.is_null() {
        return false;
    }
    let dec = &*decoder;
    let data_type = match OmDataType_t::try_from(dec.data_type) {
        Ok(value) => value,
        Err(()) => {
            if !error.is_null() {
                *error = OmError_t::ERROR_INVALID_DATA_TYPE;
            }
            return false;
        }
    };
    let compression = match OmCompression_t::try_from(dec.compression) {
        Ok(value) => value,
        Err(()) => {
            if !error.is_null() {
                *error = OmError_t::ERROR_INVALID_COMPRESSION_TYPE;
            }
            return false;
        }
    };
    if data.is_null()
        || into.is_null()
        || chunk_buffer.is_null()
        || crate::codec_adapter::span(data_size, 1).is_err()
    {
        if !error.is_null() {
            *error = OmError_t::ERROR_INVALID_PARAMETER;
        }
        return false;
    }
    let data_ptr = data as *const u8;
    let into_ptr = into as *mut u8;
    let buf_ptr = chunk_buffer as *mut u8;

    let mut pos: u64 = 0;
    for chunk_num in chunk.lowerBound..chunk.upperBound {
        if pos >= data_size {
            if !error.is_null() {
                *error = OmError_t::ERROR_DEFLATED_SIZE_MISMATCH;
            }
            return false;
        }
        if !error.is_null() && *error != OmError_t::ERROR_OK {
            return false;
        }
        let uncompressed = decode_chunk(
            dec,
            data_type,
            compression,
            chunk_num,
            data_ptr.add(pos as usize),
            data_size - pos,
            into_ptr,
            buf_ptr,
        );
        let uncompressed = match uncompressed {
            Ok(value) => value,
            Err(value) => {
                if !error.is_null() {
                    *error = value;
                }
                return false;
            }
        };
        let Some(next) = pos.checked_add(uncompressed).filter(|&n| n <= data_size) else {
            if !error.is_null() {
                *error = OmError_t::ERROR_DEFLATED_SIZE_MISMATCH;
            }
            return false;
        };
        pos = next;
    }

    if pos != data_size {
        if !error.is_null() {
            *error = OmError_t::ERROR_DEFLATED_SIZE_MISMATCH;
        }
        return false;
    }
    true
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_rejects_v3_lut_that_cannot_hold_its_slots() {
        // Aligned metadata with 129 LUT entries, requiring three equal slots.
        let mut storage = [0u64; 7];
        let offsets = [2u64];
        let counts = [1u64];
        for (size, offset) in [(0, u64::MAX), (1, 0), (2, 0), (4, 0)] {
            let metadata = OmVariableArrayV3_t {
                data_type: OmDataType_t::DATA_TYPE_INT32_ARRAY as u8,
                compression_type: OmCompression_t::COMPRESSION_PFOR_DELTA2D as u8,
                name_size: 0,
                children_count: 0,
                lut_size: size,
                lut_offset: offset,
                dimension_count: 1,
                scale_factor: 1.0,
                add_offset: 0.0,
            };
            // SAFETY: storage includes the complete header and two u64 dimensions.
            unsafe {
                storage
                    .as_mut_ptr()
                    .cast::<OmVariableArrayV3_t>()
                    .write(metadata)
            };
            storage[5] = 128;
            storage[6] = 1;
            let mut decoder = unsafe { core::mem::zeroed::<OmDecoder_t>() };
            let error = unsafe {
                om_decoder_init(
                    &mut decoder,
                    storage.as_ptr().cast(),
                    1,
                    offsets.as_ptr(),
                    counts.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    512,
                    65536,
                )
            };
            assert_ne!(
                error,
                OmError_t::ERROR_OK,
                "LUT size={size}, offset={offset}"
            );
        }
    }

    #[test]
    fn legacy_lut_absolute_offsets_cannot_wrap() {
        let metadata = OmHeaderV1_t {
            magic_number1: b'O',
            magic_number2: b'M',
            version: 1,
            compression_type: 0,
            scale_factor: 1.0,
            dim0: 1,
            dim1: 3,
            chunk0: 1,
            chunk1: 1,
        };
        let offsets = [0, 1];
        let counts = [1, 1];
        // SAFETY: all metadata, request arrays and index buffers remain live;
        // only the values stored in the index are invalid, not its memory span.
        unsafe {
            let mut decoder = core::mem::zeroed::<OmDecoder_t>();
            assert_eq!(
                om_decoder_init(
                    &mut decoder,
                    (&metadata as *const OmHeaderV1_t).cast(),
                    2,
                    offsets.as_ptr(),
                    counts.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    512,
                    65536
                ),
                OmError_t::ERROR_OK
            );
            let mut index = core::mem::zeroed::<OmDecoder_indexRead_t>();
            om_decoder_init_index_read(&decoder, &mut index);
            assert!(om_decoder_next_index_read(&decoder, &mut index));
            for entries in [[u64::MAX - 8, u64::MAX], [1, u64::MAX]] {
                let mut data = core::mem::zeroed::<OmDecoder_dataRead_t>();
                om_decoder_init_data_read(&mut data, &index);
                let mut error = OmError_t::ERROR_OK;
                assert!(!om_decoder_next_data_read(
                    &decoder,
                    &mut data,
                    entries.as_ptr().cast(),
                    16,
                    &mut error
                ));
                assert_eq!(error, OmError_t::ERROR_OUT_OF_BOUND_READ);
            }
        }
    }

    #[test]
    fn test_struct_sizes() {
        assert_eq!(size_of::<OmRange_t>(), 16);
        assert_eq!(size_of::<OmDecoder_indexRead_t>(), 64);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<OmDecoder_t>(), 112);
        #[cfg(target_arch = "wasm32")]
        assert_eq!(size_of::<OmDecoder_t>(), 88);
    }

    #[test]
    fn init_and_traversal_accept_unaligned_metadata_and_check_dimensions() {
        let mut storage = vec![0xff];
        storage.extend(b"OM\x01\x00");
        storage.extend(1.0f32.to_le_bytes());
        for value in [100u64, 200, 10, 20] {
            storage.extend(value.to_le_bytes());
        }
        let mut decoder = unsafe { core::mem::zeroed::<OmDecoder_t>() };
        let offsets = [0u64; 3];
        let counts = [100u64, 200, 1];
        // SAFETY: metadata has its full 40 bytes at a deliberately unaligned
        // address. Request arrays remain alive through traversal.
        unsafe {
            let metadata = storage.as_ptr().add(1).cast();
            assert_eq!(
                om_decoder_init(
                    &mut decoder,
                    metadata,
                    3,
                    offsets.as_ptr(),
                    counts.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    512,
                    65536
                ),
                OmError_t::ERROR_INVALID_DIMENSIONS
            );
            assert_eq!(
                om_decoder_init(
                    &mut decoder,
                    metadata,
                    2,
                    offsets.as_ptr(),
                    counts.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    512,
                    65536
                ),
                OmError_t::ERROR_OK
            );
            assert_eq!(decoder.number_of_chunks, 100);
            assert_eq!(om_decoder_read_buffer_size(&decoder), 10 * 20 * 4);
            let mut index = core::mem::zeroed::<OmDecoder_indexRead_t>();
            om_decoder_init_index_read(&decoder, &mut index);
            assert!(om_decoder_next_index_read(&decoder, &mut index));
        }
    }

    #[test]
    fn decode_rejects_invalid_stored_enum_values() {
        let mut decoder = unsafe { core::mem::zeroed::<OmDecoder_t>() };
        decoder.data_type = u8::MAX;
        decoder.compression = OmCompression_t::COMPRESSION_NONE as u8;
        let mut error = OmError_t::ERROR_OK;
        let ok = unsafe {
            om_decoder_decode_chunks(
                &decoder,
                OmRange_t {
                    lowerBound: 0,
                    upperBound: 0,
                },
                core::ptr::null(),
                0,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                &mut error,
            )
        };
        assert!(!ok);
        assert_eq!(error, OmError_t::ERROR_INVALID_DATA_TYPE);

        decoder.data_type = OmDataType_t::DATA_TYPE_FLOAT_ARRAY as u8;
        decoder.compression = u8::MAX;
        error = OmError_t::ERROR_OK;
        let ok = unsafe {
            om_decoder_decode_chunks(
                &decoder,
                OmRange_t {
                    lowerBound: 0,
                    upperBound: 0,
                },
                core::ptr::null(),
                0,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                &mut error,
            )
        };
        assert!(!ok);
        assert_eq!(error, OmError_t::ERROR_INVALID_COMPRESSION_TYPE);
    }
}
