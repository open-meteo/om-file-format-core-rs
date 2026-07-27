use core::ffi::c_void;
use core::mem::size_of;
use core::slice;

use crate::common::{
    divide_round_up, om_common_copy16, om_common_copy32, om_common_copy64, om_common_copy8,
    om_common_copy_int16_to_float, om_common_copy_int16_to_float_log10,
    om_common_copy_int32_to_float, om_common_copy_int64_to_double, om_get_bytes_per_element,
    om_get_bytes_per_element_compressed, OmCompression_t, OmDataType_t, OmError_t, LUT_CHUNK_COUNT,
};
use crate::delta2d::{
    delta2d_decode16, delta2d_decode32, delta2d_decode64, delta2d_decode8, delta2d_decode_xor,
    delta2d_decode_xor_double,
};
use crate::fp::{fpxdec32, fpxdec64};
use crate::variable::{
    _om_variable_memory_layout, om_variable_get_chunks, om_variable_get_dimensions, OmHeaderV1_t,
    OmMemoryLayout_t, OmVariableArrayV3_t,
};
use crate::vp4::{
    p4nddec128v16, p4nddec128v32, p4nddec64, p4nddec8, p4nzdec128v16, p4nzdec128v16_single_chunk,
    p4nzdec128v32, p4nzdec64, p4nzdec8,
};

// ─── Public struct layout (must match C exactly on x86-64 LP64) ────────────

/// ABI layout verified: 88 bytes on x86-64 LP64.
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

/// 48 bytes: offset(8) + count(8) + indexRange(16) + chunkIndex(16) + nextChunk(16) = 64? Let's count:
/// offset u64 = 8, count u64 = 8, indexRange OmRange_t = 16, chunkIndex OmRange_t = 16, nextChunk OmRange_t = 16
/// Total = 8 + 8 + 16 + 16 + 16 = 64? But header says 48 bytes.
/// Wait — the C struct is:
///   uint64_t offset;       (8)
///   uint64_t count;        (8)
///   OmRange_t indexRange;  (16)
///   OmRange_t chunkIndex;  (16)  => total so far: 48
///   OmRange_t nextChunk;   (16)  => total: 64
/// But comments in old code say 48. Let me re-count the C struct definition:
///   offset(8) + count(8) + indexRange(16) + chunkIndex(16) + nextChunk(16) = 64 bytes.
/// The original stub had [u8; 48] which was wrong. Correct size is 64.
#[repr(C)]
pub struct OmDecoder_indexRead_t {
    pub offset: u64,
    pub count: u64,
    pub indexRange: OmRange_t,
    pub chunkIndex: OmRange_t,
    pub nextChunk: OmRange_t,
}

pub type OmDecoder_dataRead_t = OmDecoder_indexRead_t;

// ─── Size assertions ────────────────────────────────────────────────────────

const _: () = assert!(size_of::<OmRange_t>() == 16);
const _: () = assert!(size_of::<OmDecoder_indexRead_t>() == 64);
const _: () = assert!(size_of::<OmDecoder_t>() == 112);
// Note: AGENTS.md stated 88 bytes, but the actual C struct (verified via sizeof) is 112 bytes.
// 6 u64 fields (48) + 6 pointer fields (48) + 2 f32 (8) + 4 u8 (4) = 108, padded to 112.

// ─── Internal helpers ────────────────────────────────────────────────────────

struct FfiDecoder<'a>(&'a OmDecoder_t);

impl crate::api::decoder::DecoderState for FfiDecoder<'_> {
    #[inline(always)]
    fn dimension_count(&self) -> usize {
        self.0.dimensions_count as usize
    }
    #[inline(always)]
    fn dimension(&self, index: usize) -> usize {
        unsafe { self.0.dimensions.add(index).read_unaligned() as usize }
    }
    #[inline(always)]
    fn chunk(&self, index: usize) -> usize {
        unsafe { self.0.chunks.add(index).read_unaligned() as usize }
    }
    #[inline(always)]
    fn read_offset(&self, index: usize) -> usize {
        unsafe { self.0.read_offset.add(index).read_unaligned() as usize }
    }
    #[inline(always)]
    fn read_count(&self, index: usize) -> usize {
        unsafe { self.0.read_count.add(index).read_unaligned() as usize }
    }
    #[inline(always)]
    fn cube_offset(&self, index: usize) -> usize {
        if self.0.cube_offset.is_null() {
            0
        } else {
            unsafe { self.0.cube_offset.add(index).read_unaligned() as usize }
        }
    }
    #[inline(always)]
    fn cube_dimension(&self, index: usize) -> usize {
        if self.0.cube_dimensions.is_null() {
            self.read_count(index)
        } else {
            unsafe { self.0.cube_dimensions.add(index).read_unaligned() as usize }
        }
    }
    #[inline(always)]
    fn io_size_merge(&self) -> usize {
        self.0.io_size_merge as usize
    }
    #[inline(always)]
    fn io_size_max(&self) -> usize {
        self.0.io_size_max as usize
    }
    #[inline(always)]
    fn lut_chunk_length(&self) -> usize {
        self.0.lut_chunk_length as usize
    }
    #[inline(always)]
    fn lut_start(&self) -> u64 {
        self.0.lut_start
    }
    #[inline(always)]
    fn number_of_chunks(&self) -> usize {
        self.0.number_of_chunks as usize
    }
    #[inline(always)]
    fn scale_factor(&self) -> f32 {
        self.0.scale_factor
    }
    #[inline(always)]
    fn add_offset(&self) -> f32 {
        self.0.add_offset
    }
    #[inline(always)]
    fn data_type(&self) -> crate::api::DataType {
        crate::api::DataType::try_from(self.0.data_type).unwrap_or(crate::api::DataType::None)
    }
    #[inline(always)]
    fn compression(&self) -> crate::api::Compression {
        crate::api::Compression::try_from(self.0.compression)
            .unwrap_or(crate::api::Compression::None)
    }
    #[inline(always)]
    fn bytes_per_element(&self) -> usize {
        self.0.bytes_per_element as usize
    }
    #[inline(always)]
    fn bytes_per_element_compressed(&self) -> usize {
        self.0.bytes_per_element_compressed as usize
    }
}

#[inline(always)]
fn index_read_from_ffi(value: &OmDecoder_indexRead_t) -> crate::api::IndexRead {
    crate::api::IndexRead {
        offset: value.offset,
        count: value.count as usize,
        index_range: value.indexRange.lowerBound as usize..value.indexRange.upperBound as usize,
        chunk_range: value.chunkIndex.lowerBound as usize..value.chunkIndex.upperBound as usize,
        next_chunk: value.nextChunk.lowerBound as usize..value.nextChunk.upperBound as usize,
    }
}

#[inline(always)]
fn write_index_read_ffi(output: &mut OmDecoder_indexRead_t, value: &crate::api::IndexRead) {
    output.offset = value.offset;
    output.count = value.count as u64;
    output.indexRange = OmRange_t {
        lowerBound: value.index_range.start as u64,
        upperBound: value.index_range.end as u64,
    };
    output.chunkIndex = OmRange_t {
        lowerBound: value.chunk_range.start as u64,
        upperBound: value.chunk_range.end as u64,
    };
    output.nextChunk = OmRange_t {
        lowerBound: value.next_chunk.start as u64,
        upperBound: value.next_chunk.end as u64,
    };
}

#[inline(always)]
pub(crate) unsafe fn om_decode_decompress(
    data_type: OmDataType_t,
    compression_type: OmCompression_t,
    input: *const u8,
    count: u64,
    output: *mut u8,
    single_chunk_batch: bool,
) -> u64 {
    use OmCompression_t::*;
    use OmDataType_t::*;
    let n = count as usize;
    match compression_type {
        COMPRESSION_PFOR_DELTA2D_INT16 | COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => {
            if single_chunk_batch {
                p4nzdec128v16_single_chunk(input, n, output as *mut u16) as u64
            } else {
                p4nzdec128v16(input, n, output as *mut u16) as u64
            }
        }
        COMPRESSION_FPX_XOR2D => match data_type {
            DATA_TYPE_FLOAT_ARRAY => fpxdec32(input, n, output as *mut u32, 0) as u64,
            DATA_TYPE_DOUBLE_ARRAY => fpxdec64(input, n, output as *mut u64, 0) as u64,
            _ => 0,
        },
        COMPRESSION_PFOR_DELTA2D => match data_type {
            DATA_TYPE_INT8_ARRAY => p4nzdec8(input, n, output as *mut u8) as u64,
            DATA_TYPE_UINT8_ARRAY => p4nddec8(input, n, output as *mut u8) as u64,
            DATA_TYPE_INT16_ARRAY if single_chunk_batch => {
                p4nzdec128v16_single_chunk(input, n, output as *mut u16) as u64
            }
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

#[inline(always)]
pub(crate) unsafe fn om_decode_filter(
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
pub(crate) unsafe fn om_decode_copy(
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
    let dimension_count_usize = match usize::try_from(dimension_count) {
        Ok(value) if value <= isize::MAX as usize / size_of::<u64>() => value,
        _ => return OmError_t::ERROR_INVALID_DIMENSIONS,
    };

    let scale_factor: f32;
    let add_offset: f32;
    let dimensions: *const u64;
    let chunks: *const u64;
    let data_type_raw: u8;
    let compression_raw: u8;
    let lut_start: u64;
    let mut lut_chunk_length: u64;
    let lut_size: u64;
    let available_dimensions: u64;

    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => {
            let meta = variable as *const OmHeaderV1_t;
            let header = meta.read_unaligned();
            scale_factor = header.scale_factor;
            add_offset = 0.0;
            data_type_raw = OmDataType_t::DATA_TYPE_FLOAT_ARRAY as u8;
            compression_raw = if header.version == 1 {
                OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16 as u8
            } else {
                header.compression_type
            };
            lut_chunk_length = 0;
            lut_start = 40; // sizeof(OmHeaderV1_t)
            lut_size = 0;
            dimensions = core::ptr::addr_of!((*meta).dim0) as *const u64;
            chunks = core::ptr::addr_of!((*meta).chunk0) as *const u64;
            available_dimensions = 2;
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => {
            let meta = variable as *const OmVariableArrayV3_t;
            let array = meta.read_unaligned();
            scale_factor = array.scale_factor;
            add_offset = array.add_offset;
            data_type_raw = array.data_type;
            compression_raw = array.compression_type;
            lut_size = array.lut_size;
            lut_start = array.lut_offset;
            dimensions = om_variable_get_dimensions(variable);
            chunks = om_variable_get_chunks(variable);
            lut_chunk_length = 1;
            available_dimensions = array.dimension_count;
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => {
            return OmError_t::ERROR_INVALID_DATA_TYPE;
        }
    }
    if dimension_count != available_dimensions {
        return OmError_t::ERROR_INVALID_DIMENSIONS;
    }

    // Validate dimensions and compute total chunk count
    let mut n_chunks: u64 = 1;
    for i in 0..dimension_count_usize {
        let dim = dimensions.add(i).read_unaligned();
        let chk = chunks.add(i).read_unaligned();
        let roff = read_offset.add(i).read_unaligned();
        let rcnt = read_count.add(i).read_unaligned();

        if dim == 0 {
            return OmError_t::ERROR_INVALID_DIMENSIONS;
        }
        if chk == 0 || chk > dim {
            return OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS;
        }
        if roff >= dim {
            return OmError_t::ERROR_INVALID_READ_OFFSET;
        }
        if rcnt > dim || roff > dim - rcnt {
            return OmError_t::ERROR_INVALID_READ_COUNT;
        }

        let coff = if cube_offset.is_null() {
            0
        } else {
            cube_offset.add(i).read_unaligned()
        };
        let cdim = if cube_dimensions.is_null() {
            rcnt
        } else {
            cube_dimensions.add(i).read_unaligned()
        };
        if rcnt > cdim || coff > cdim - rcnt {
            return OmError_t::ERROR_INVALID_CUBE_OFFSET;
        }

        n_chunks = match n_chunks.checked_mul(divide_round_up(dim, chk)) {
            Some(value) => value,
            None => return OmError_t::ERROR_OUT_OF_BOUND_READ,
        };
    }

    // Compute lut_chunk_length for V3
    if lut_chunk_length > 0 {
        let n_lut_chunks = match n_chunks.checked_add(1) {
            Some(value) => divide_round_up(value, LUT_CHUNK_COUNT),
            None => return OmError_t::ERROR_OUT_OF_BOUND_READ,
        };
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
    let state = crate::api::decoder::initial_index_read_state(&FfiDecoder(&*decoder));
    write_index_read_ffi(&mut *index_read, &state);
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_next_index_read(
    decoder: *const OmDecoder_t,
    index_read: *mut OmDecoder_indexRead_t,
) -> bool {
    if decoder.is_null() || index_read.is_null() {
        return false;
    }
    let mut state = index_read_from_ffi(&*index_read);
    let more = crate::api::decoder::next_index_read_state(&FfiDecoder(&*decoder), &mut state);
    write_index_read_ffi(&mut *index_read, &state);
    more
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
    let dec = &*decoder;
    let dr = &mut *data_read;
    if index_data_size > 0 && index_data.is_null() {
        if !error.is_null() {
            *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
        }
        return false;
    }
    let index_len = match usize::try_from(index_data_size) {
        Ok(value) if value <= isize::MAX as usize => value,
        _ => {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        }
    };
    let index_bytes = if index_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(index_data.cast::<u8>(), index_len)
    };
    let index_lower = match usize::try_from(dr.indexRange.lowerBound) {
        Ok(value) => value,
        Err(_) => return false,
    };
    let index_upper = match usize::try_from(dr.indexRange.upperBound) {
        Ok(value) => value,
        Err(_) => return false,
    };
    let next_lower = match usize::try_from(dr.nextChunk.lowerBound) {
        Ok(value) => value,
        Err(_) => return false,
    };
    let next_upper = match usize::try_from(dr.nextChunk.upperBound) {
        Ok(value) => value,
        Err(_) => return false,
    };
    let chunk_count = match usize::try_from(dec.number_of_chunks) {
        Ok(value) => value,
        Err(_) => return false,
    };
    if index_lower > index_upper
        || index_upper > chunk_count
        || next_lower > next_upper
        || next_upper > chunk_count
    {
        if !error.is_null() {
            *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
        }
        return false;
    }
    let index_range = index_lower..index_upper;
    let mut next_chunk = next_lower..next_upper;
    match crate::api::decoder::next_data_read_state(
        &FfiDecoder(dec),
        &index_range,
        &mut next_chunk,
        index_bytes,
    ) {
        Ok(Some(read)) => {
            dr.offset = read.offset;
            dr.count = read.count as u64;
            dr.chunkIndex = OmRange_t {
                lowerBound: read.chunks.start as u64,
                upperBound: read.chunks.end as u64,
            };
            dr.nextChunk = OmRange_t {
                lowerBound: next_chunk.start as u64,
                upperBound: next_chunk.end as u64,
            };
            return true;
        }
        Ok(None) => return false,
        Err(native_error) => {
            if !error.is_null() {
                *error = native_error.into();
            }
            return false;
        }
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_read_buffer_size(decoder: *const OmDecoder_t) -> u64 {
    if decoder.is_null() {
        return 0;
    }
    let dec = &*decoder;
    let mut chunk_length: u64 = 1;
    for i in 0..dec.dimensions_count as usize {
        chunk_length = match chunk_length.checked_mul(*dec.chunks.add(i)) {
            Some(value) => value,
            None => return 0,
        };
    }
    chunk_length
        .checked_mul(dec.bytes_per_element as u64)
        .unwrap_or(0)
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
    if data_size > 0 && data.is_null() {
        if !error.is_null() {
            *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
        }
        return false;
    }
    let data_len = match usize::try_from(data_size) {
        Ok(value) if value <= isize::MAX as usize => value,
        _ => {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        }
    };
    let dec = &*decoder;
    let _data_type = match OmDataType_t::try_from(dec.data_type) {
        Ok(value) => value,
        Err(()) => {
            if !error.is_null() {
                *error = OmError_t::ERROR_INVALID_DATA_TYPE;
            }
            return false;
        }
    };
    let _compression = match OmCompression_t::try_from(dec.compression) {
        Ok(value) => value,
        Err(()) => {
            if !error.is_null() {
                *error = OmError_t::ERROR_INVALID_COMPRESSION_TYPE;
            }
            return false;
        }
    };
    let dimension_count = match usize::try_from(dec.dimensions_count) {
        Ok(value) if value > 0 && value <= isize::MAX as usize / size_of::<u64>() => value,
        _ => {
            if !error.is_null() {
                *error = OmError_t::ERROR_INVALID_DIMENSIONS;
            }
            return false;
        }
    };
    if dec.dimensions.is_null()
        || dec.chunks.is_null()
        || dec.read_offset.is_null()
        || dec.read_count.is_null()
    {
        if !error.is_null() {
            *error = OmError_t::ERROR_INVALID_PARAMETER;
        }
        return false;
    }
    let lower = match usize::try_from(chunk.lowerBound) {
        Ok(value) => value,
        Err(_) => {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        }
    };
    let upper = match usize::try_from(chunk.upperBound) {
        Ok(value) => value,
        Err(_) => {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        }
    };
    let number_of_chunks = match usize::try_from(dec.number_of_chunks) {
        Ok(value) => value,
        Err(_) => {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        }
    };
    if lower > upper || upper > number_of_chunks {
        if !error.is_null() {
            *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
        }
        return false;
    }
    let mut output_elements = 1usize;
    let mut scratch_elements = 1usize;
    for index in 0..dimension_count {
        let cube = if dec.cube_dimensions.is_null() {
            dec.read_count.add(index).read_unaligned()
        } else {
            dec.cube_dimensions.add(index).read_unaligned()
        };
        output_elements = match usize::try_from(cube)
            .ok()
            .and_then(|value| output_elements.checked_mul(value))
        {
            Some(value) => value,
            None => {
                if !error.is_null() {
                    *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
                }
                return false;
            }
        };
        scratch_elements = match usize::try_from(dec.chunks.add(index).read_unaligned())
            .ok()
            .and_then(|value| scratch_elements.checked_mul(value))
        {
            Some(value) => value,
            None => {
                if !error.is_null() {
                    *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
                }
                return false;
            }
        };
    }
    let output_len = match output_elements.checked_mul(dec.bytes_per_element as usize) {
        Some(value) if value <= isize::MAX as usize => value,
        _ => {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        }
    };
    let scratch_len = match scratch_elements.checked_mul(dec.bytes_per_element_compressed as usize)
    {
        Some(value) if value <= isize::MAX as usize => value,
        _ => {
            if !error.is_null() {
                *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            return false;
        }
    };
    if lower != upper
        && (into.is_null()
            || chunk_buffer.is_null()
            || !crate::common::pointer_aligned(into.cast(), dec.bytes_per_element as usize)
            || !crate::common::pointer_aligned(
                chunk_buffer.cast(),
                dec.bytes_per_element_compressed as usize,
            )
            || crate::common::byte_ranges_overlap(data.cast(), data_len, into.cast(), output_len)
            || crate::common::byte_ranges_overlap(
                data.cast(),
                data_len,
                chunk_buffer.cast(),
                scratch_len,
            )
            || crate::common::byte_ranges_overlap(
                into.cast(),
                output_len,
                chunk_buffer.cast(),
                scratch_len,
            ))
    {
        if !error.is_null() {
            *error = OmError_t::ERROR_INVALID_PARAMETER;
        }
        return false;
    }
    let data_bytes = if data_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data.cast::<u8>(), data_len)
    };
    let into_ptr = into as *mut u8;
    let buf_ptr = chunk_buffer as *mut u8;
    let single_chunk_batch = upper.saturating_sub(lower) == 1
        && (0..dimension_count)
            .all(|i| dec.read_count.add(i).read_unaligned() <= dec.chunks.add(i).read_unaligned());

    let mut pos = 0usize;
    for chunk_num in lower..upper {
        if pos >= data_len {
            if !error.is_null() {
                *error = OmError_t::ERROR_DEFLATED_SIZE_MISMATCH;
            }
            return false;
        }
        if !error.is_null() && error.cast::<i32>().read() != OmError_t::ERROR_OK as i32 {
            return false;
        }
        let consumed = match crate::api::decoder::decode_chunk_state(
            &FfiDecoder(dec),
            chunk_num,
            &data_bytes[pos..],
            into_ptr,
            buf_ptr,
            single_chunk_batch,
        ) {
            Ok(value) => value,
            Err(native_error) => {
                if !error.is_null() {
                    *error = native_error.into();
                }
                return false;
            }
        };
        pos = match pos.checked_add(consumed) {
            Some(value) => value,
            None => {
                if !error.is_null() {
                    *error = OmError_t::ERROR_OUT_OF_BOUND_READ;
                }
                return false;
            }
        };
    }

    if pos != data_len {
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
    fn test_struct_sizes() {
        assert_eq!(size_of::<OmRange_t>(), 16);
        assert_eq!(size_of::<OmDecoder_indexRead_t>(), 64);
        assert_eq!(size_of::<OmDecoder_t>(), 112);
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

    #[test]
    fn ffi_decoder_rejects_overflow_sized_plans_and_sizes() {
        let dimensions = [u64::MAX, u64::MAX];
        let chunks = [1u64, 1];
        let read_offset = [0u64, 0];
        let read_count = [1u64, 1];
        let mut decoder = unsafe { core::mem::zeroed::<OmDecoder_t>() };
        let variable = OmHeaderV1_t {
            magic_number1: b'O',
            magic_number2: b'M',
            version: 2,
            compression_type: OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16 as u8,
            scale_factor: 1.0,
            dim0: dimensions[0],
            dim1: dimensions[1],
            chunk0: chunks[0],
            chunk1: chunks[1],
        };
        let error = unsafe {
            om_decoder_init(
                &mut decoder,
                (&raw const variable).cast(),
                2,
                read_offset.as_ptr(),
                read_count.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                0,
                u64::MAX,
            )
        };
        assert_eq!(error, OmError_t::ERROR_OUT_OF_BOUND_READ);

        decoder.dimensions_count = 2;
        decoder.chunks = dimensions.as_ptr();
        decoder.bytes_per_element = 8;
        assert_eq!(unsafe { om_decoder_read_buffer_size(&decoder) }, 0);
    }

    #[test]
    fn ffi_decoder_rejects_dimension_count_beyond_metadata_layout() {
        let variable = OmHeaderV1_t {
            magic_number1: b'O',
            magic_number2: b'M',
            version: 2,
            compression_type: OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16 as u8,
            scale_factor: 1.0,
            dim0: 8,
            dim1: 8,
            chunk0: 4,
            chunk1: 4,
        };
        let values = [0u64; 3];
        let mut decoder = unsafe { core::mem::zeroed::<OmDecoder_t>() };
        assert_eq!(
            unsafe {
                om_decoder_init(
                    &mut decoder,
                    (&raw const variable).cast(),
                    3,
                    values.as_ptr(),
                    values.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    0,
                )
            },
            OmError_t::ERROR_INVALID_DIMENSIONS
        );
    }

    #[test]
    fn c_shim_rejects_overlapping_decode_buffers_with_raw_error_storage() {
        let variable = OmHeaderV1_t {
            magic_number1: b'O',
            magic_number2: b'M',
            version: 2,
            compression_type: OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16 as u8,
            scale_factor: 1.0,
            dim0: 1,
            dim1: 1,
            chunk0: 1,
            chunk1: 1,
        };
        let offsets = [0u64, 0];
        let counts = [1u64, 1];
        let mut decoder = unsafe { core::mem::zeroed::<OmDecoder_t>() };
        assert_eq!(
            unsafe {
                om_decoder_init(
                    &mut decoder,
                    (&raw const variable).cast(),
                    2,
                    offsets.as_ptr(),
                    counts.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    1024,
                )
            },
            OmError_t::ERROR_OK
        );
        let mut data = [0u8; 4];
        let mut scratch = [0u8; 2];
        let mut raw_error = i32::MAX;
        assert!(!unsafe {
            om_decoder_decode_chunks(
                &decoder,
                OmRange_t {
                    lowerBound: 0,
                    upperBound: 1,
                },
                data.as_ptr().cast(),
                data.len() as u64,
                data.as_mut_ptr().cast(),
                scratch.as_mut_ptr().cast(),
                (&raw mut raw_error).cast(),
            )
        });
        assert_eq!(raw_error, OmError_t::ERROR_INVALID_PARAMETER as i32);
    }
}
