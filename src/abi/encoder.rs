//! C encoder state and entry points. Shared geometry and row traversal live in [crate::array].
use core::mem::size_of;
use core::slice;
use std::ffi::c_void;

use crate::array::{Extents, Region, Source};
use crate::common::{
    om_get_bytes_per_element, om_get_bytes_per_element_compressed, OmCompression_t, OmDataType_t,
    OmError_t,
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

// ─── Public extern "C" functions ─────────────────────────────────────────────

/// # Safety
/// Provide aligned, writable encoder storage separate from two arrays of
/// dimension_count initialized u64s. The arrays must stay live and immutable until the
/// last encoder call.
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
    // SAFETY: both shape arrays cover the checked rank and stay live.
    let shape = unsafe {
        let dims = slice::from_raw_parts(dimensions, dimension_count as usize);
        Source {
            dimensions: dims,
            chunks: slice::from_raw_parts(chunks, dimension_count as usize),
            cube: dims,
        }
    };
    let extents = match Extents::check(&shape) {
        Ok(value) => value,
        Err(e) => return e,
    };

    // C callers may pass uninitialized storage to an initializer.
    let mut error = OmError_t::ERROR_OK;
    let bytes_per_element = om_get_bytes_per_element(data_type, &mut error);
    let bytes_per_element_compressed =
        om_get_bytes_per_element_compressed(data_type, compression, &mut error);
    let state = OmEncoder_t {
        dimensions,
        chunks,
        dimension_count,
        scale_factor,
        add_offset,
        data_type: data_type as u8,
        compression: compression as u8,
        bytes_per_element,
        bytes_per_element_compressed,
    };
    // SAFETY: the caller supplies separate, aligned, writable encoder storage.
    unsafe { encoder.write(state) };
    if error != OmError_t::ERROR_OK {
        return error;
    }
    if extents.check_bytes(bytes_per_element).is_err()
        || crate::codec_adapter::compressed_capacity(
            extents.scratch,
            bytes_per_element_compressed as usize,
        )
        .is_err()
    {
        return OmError_t::ERROR_INVALID_DIMENSIONS;
    }
    error
}

// ─── Helpers over caller-owned raw state ─────────────────────────

/// # Safety
/// The dimension and chunk pointers must reference dimension_count initialized,
/// aligned u64 values with nonzero chunk lengths for the duration of the call.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_count_chunks(encoder: *const OmEncoder_t) -> u64 {
    // SAFETY: a non-null encoder is initialized and live.
    let Some(encoder) = (unsafe { encoder.as_ref() }) else {
        return 0;
    };
    // SAFETY: the entire shape is readable for the initialized rank.
    unsafe { om_encoder_count_chunks_in_array(encoder, encoder.dimensions) }
}

/// # Safety
/// Use an initialized encoder with live shape arrays. Supply one aligned, readable u64
/// count per dimension.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_count_chunks_in_array(
    encoder: *const OmEncoder_t,
    array_count: *const u64,
) -> u64 {
    if encoder.is_null() || array_count.is_null() {
        return 0;
    }
    // SAFETY: the initialized encoder stays live throughout this call.
    let enc = unsafe { &*encoder };
    if enc.chunks.is_null() || crate::codec_adapter::span(enc.dimension_count, 8).is_err() {
        return 0;
    }
    // SAFETY: the supplied counts and retained chunk dimensions each
    // contain one initialized, aligned word per axis of the checked rank.
    let rank = enc.dimension_count as usize;
    let (counts, chunks) = unsafe {
        (
            slice::from_raw_parts(array_count, rank),
            slice::from_raw_parts(enc.chunks, rank),
        )
    };
    counts
        .iter()
        .zip(chunks)
        .try_fold(1u64, |n, (&count, &chunk)| {
            n.checked_mul(count.div_ceil(chunk))
        })
        .unwrap_or(0)
}

/// Validate a contiguous all-NaN chunk region. On failure the result is unchanged.
///
/// # Safety
/// Supply a live initialized encoder, a readable aligned shape of the
/// declared rank and a separate writable result word.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_count_nan_chunks(
    encoder: *const OmEncoder_t,
    array_dimensions: *const u64,
    array_dimension_count: u64,
    chunk_index: u64,
    number_of_chunks: *mut u64,
) -> OmError_t {
    use OmError_t::*;
    // SAFETY: the caller retains the initialized encoder.
    let Some(enc) = (unsafe { encoder.as_ref() }) else {
        return ERROR_INVALID_PARAMETER;
    };
    if array_dimensions.is_null()
        || number_of_chunks.is_null()
        || enc.dimensions.is_null()
        || enc.chunks.is_null()
    {
        return ERROR_INVALID_PARAMETER;
    }
    if !OmDataType_t::try_from(enc.data_type).is_ok_and(OmDataType_t::is_float_array) {
        return ERROR_INVALID_DATA_TYPE;
    }
    if array_dimension_count != enc.dimension_count {
        return ERROR_INVALID_DIMENSIONS;
    }
    let Ok(n) = crate::codec_adapter::span(array_dimension_count, 8) else {
        return ERROR_INVALID_DIMENSIONS;
    };
    // SAFETY: the checked rank covers all three live shape arrays.
    let count = unsafe {
        crate::array::nan_chunks(
            slice::from_raw_parts(enc.dimensions, n),
            slice::from_raw_parts(enc.chunks, n),
            chunk_index,
            slice::from_raw_parts(array_dimensions, n),
        )
    };
    match count {
        Ok(n) => {
            // SAFETY: only initialize the separate result on success.
            unsafe { number_of_chunks.write(n) };
            ERROR_OK
        }
        Err(e) => e,
    }
}

/// # Safety
/// The chunk pointer must reference dimension_count initialized, aligned u64s.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_chunk_buffer_size(encoder: *const OmEncoder_t) -> u64 {
    // SAFETY: a non-null encoder is initialized and live.
    let Some(encoder) = (unsafe { encoder.as_ref() }) else {
        return 0;
    };
    // SAFETY: the chunk column covers the retained rank.
    unsafe {
        super::scratch_size(
            encoder.chunks,
            encoder.dimension_count,
            encoder.bytes_per_element_compressed,
        )
    }
}

/// # Safety
/// The chunk pointer must reference dimension_count initialized, aligned u64s.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_compressed_chunk_buffer_size(
    encoder: *const OmEncoder_t,
) -> u64 {
    // SAFETY: a non-null encoder is initialized and live.
    let Some(encoder) = (unsafe { encoder.as_ref() }) else {
        return 0;
    };
    // SAFETY: the chunk column covers the retained rank.
    let Some(count) = (unsafe { super::chunk_elements(encoder.chunks, encoder.dimension_count) })
    else {
        return 0;
    };
    crate::codec_adapter::compressed_capacity(count, encoder.bytes_per_element_compressed as usize)
        .map(|n| n as u64)
        .unwrap_or(0)
}

/// # Safety
/// Use a successfully initialized encoder and valid global and source chunk indices.
/// Provide one aligned u64 per dimension for each shape and offset array. The typed input
/// must cover the declared source dimensions. Supply disjoint writable output and
/// initialized 8-byte-aligned scratch of the sizes reported by the compressed and
/// uncompressed buffer queries respectively. Neither may overlap any input.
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
        || !chunk_buffer.cast::<u64>().is_aligned()
    {
        return 0;
    }
    // SAFETY: the initialized encoder stays live throughout this call.
    let enc = unsafe { &*encoder };
    let dims = enc.dimension_count as usize;

    let width = usize::from(enc.bytes_per_element);
    // SAFETY: the ABI requires all arrays to be aligned, initialized and live
    // for the rank validated by om_encoder_init.
    let (source, offsets, counts) = unsafe {
        (
            Source {
                dimensions: slice::from_raw_parts(enc.dimensions, dims),
                chunks: slice::from_raw_parts(enc.chunks, dims),
                cube: slice::from_raw_parts(array_dimensions, dims),
            },
            slice::from_raw_parts(array_offset, dims),
            slice::from_raw_parts(array_count, dims),
        )
    };
    let Ok(region) = Region::write(
        &source,
        Some(offsets),
        chunk_index,
        chunk_index_offset_in_this_array,
        Some((counts, width)),
    ) else {
        return 0;
    };
    let Ok((dt, ct)) = crate::codec_adapter::array_tags(enc.data_type, enc.compression) else {
        return 0;
    };
    let Ok(encoding) = crate::codec_adapter::Encoding::new(dt, ct) else {
        return 0;
    };
    let word = usize::from(encoding.width());
    let Ok(capacity) = crate::codec_adapter::compressed_capacity(region.elements() as u64, word)
    else {
        return 0;
    };
    // SAFETY: the clipped chunk fits the advertised scratch and output
    // capacities. The output can be uninitialized on entry.
    let (scratch, output) = unsafe {
        core::ptr::write_bytes(out, 0, capacity);
        (
            slice::from_raw_parts_mut(chunk_buffer, region.elements() * word),
            slice::from_raw_parts_mut(out, capacity),
        )
    };
    region
        .encode(encoding, scratch, output, |runs, dst| {
            // SAFETY: the region checked the source extent and placement, and
            // the caller supplies separate initialized, aligned scratch.
            unsafe {
                encoding.encode_runs(
                    runs,
                    enc.scale_factor,
                    enc.add_offset,
                    array.cast(),
                    dst.as_mut_ptr(),
                )
            }
        })
        .unwrap_or(0) as u64
}

// The ABI reserves extra space after the padded LUT slots.
const LUT_RESERVE: usize = 32 * size_of::<u64>();

/// # Safety
/// A non-null, aligned LUT with addressable length must be initialized
/// and readable for the duration of the returned borrow.
unsafe fn lut_values<'a>(ptr: *const u64, count: u64) -> Option<&'a [u64]> {
    let count = crate::codec_adapter::span(count, 8).ok()?;
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: the caller supplies the live LUT and its extent fits isize.
    Some(unsafe { slice::from_raw_parts(ptr, count) })
}

/// # Safety
/// The LUT pointer references `look_up_table_count` initialized aligned u64s.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_lut_buffer_size(
    look_up_table: *const u64,
    look_up_table_count: u64,
) -> u64 {
    // SAFETY: the LUT covers the supplied number of initialized words.
    let Some(values) = (unsafe { lut_values(look_up_table, look_up_table_count) }) else {
        return 0;
    };
    crate::codec_adapter::lut_size(values)
        .ok()
        .and_then(|n| n.checked_add(LUT_RESERVE))
        .filter(|&n| n <= isize::MAX as usize)
        .unwrap_or(0) as u64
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
    let Ok(capacity) = crate::codec_adapter::span(compressed_lut_buffer_size, 1) else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let Some(size) = capacity.checked_sub(LUT_RESERVE) else {
        return 0;
    };
    // SAFETY: the initialized LUT remains live and disjoint from output.
    let Some(values) = (unsafe { lut_values(look_up_table, look_up_table_count) }) else {
        return 0;
    };
    let slots = values.len().div_ceil(crate::LUT_CHUNK_COUNT as usize);
    if slots == 0 || size == 0 || !size.is_multiple_of(slots) {
        return 0;
    }
    // SAFETY: both spans fit isize, the LUT is aligned and initialized,
    // and the caller provides disjoint storage. Initialize only the padded
    // slots before borrowing them, leaving the trailing reserve untouched.
    let output = unsafe {
        std::ptr::write_bytes(out, 0, size);
        std::slice::from_raw_parts_mut(out, size)
    };
    if crate::codec_adapter::write_lut(values, output).is_err() {
        return 0;
    }
    size as u64
}
