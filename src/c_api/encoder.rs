//! Thin encoder ABI adapters.

use crate::common::OmError_t;
use crate::encoder::OmEncoder_t;
use core::ffi::c_void;

#[cfg_attr(not(feature = "benchmark-no-export"), export_name = "om_encoder_init")]
pub unsafe extern "C" fn om_encoder_init(
    encoder: *mut OmEncoder_t,
    scale_factor: f32,
    add_offset: f32,
    compression: u32,
    data_type: u32,
    dimensions: *const u64,
    chunks: *const u64,
    dimension_count: u64,
) -> OmError_t {
    crate::encoder::om_encoder_init_impl(
        encoder,
        scale_factor,
        add_offset,
        compression,
        data_type,
        dimensions,
        chunks,
        dimension_count,
    )
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_count_chunks_in_array(
    encoder: *const OmEncoder_t,
    array_count: *const u64,
) -> u64 {
    crate::encoder::om_encoder_count_chunks_in_array_impl(encoder, array_count)
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_lut_buffer_size(
    look_up_table: *const u64,
    look_up_table_count: u64,
) -> u64 {
    crate::encoder::om_encoder_lut_buffer_size_impl(look_up_table, look_up_table_count)
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_encoder_compress_lut(
    look_up_table: *const u64,
    look_up_table_count: u64,
    out: *mut u8,
    compressed_lut_buffer_size: u64,
) -> u64 {
    crate::encoder::om_encoder_compress_lut_impl(
        look_up_table,
        look_up_table_count,
        out,
        compressed_lut_buffer_size,
    )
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
    crate::encoder::om_encoder_compress_chunk_impl(
        encoder,
        array,
        array_dimensions,
        array_offset,
        array_count,
        chunk_index,
        chunk_index_offset_in_this_array,
        out,
        chunk_buffer,
    )
}
