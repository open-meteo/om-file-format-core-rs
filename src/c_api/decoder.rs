//! Thin decoder ABI adapters.

use crate::common::OmError_t;
use crate::decoder::{OmDecoder_dataRead_t, OmDecoder_indexRead_t, OmDecoder_t, OmRange_t};
use core::ffi::c_void;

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
    crate::decoder::om_decoder_init_impl(
        decoder,
        variable,
        dimension_count,
        read_offset,
        read_count,
        cube_offset,
        cube_dimensions,
        io_size_merge,
        io_size_max,
    )
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_init_index_read(
    decoder: *const OmDecoder_t,
    index_read: *mut OmDecoder_indexRead_t,
) {
    crate::decoder::om_decoder_init_index_read_impl(decoder, index_read)
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_next_index_read(
    decoder: *const OmDecoder_t,
    index_read: *mut OmDecoder_indexRead_t,
) -> bool {
    crate::decoder::om_decoder_next_index_read_impl(decoder, index_read)
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_init_data_read(
    data_read: *mut OmDecoder_dataRead_t,
    index_read: *const OmDecoder_indexRead_t,
) {
    crate::decoder::om_decoder_init_data_read_impl(data_read, index_read)
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_next_data_read(
    decoder: *const OmDecoder_t,
    data_read: *mut OmDecoder_dataRead_t,
    index_data: *const c_void,
    index_data_size: u64,
    error: *mut OmError_t,
) -> bool {
    crate::decoder::om_decoder_next_data_read_impl(
        decoder,
        data_read,
        index_data,
        index_data_size,
        error,
    )
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_decoder_read_buffer_size(decoder: *const OmDecoder_t) -> u64 {
    crate::decoder::om_decoder_read_buffer_size_impl(decoder)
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
    crate::decoder::om_decoder_decode_chunks_impl(
        decoder,
        chunk,
        data,
        data_size,
        into,
        chunk_buffer,
        error,
    )
}
