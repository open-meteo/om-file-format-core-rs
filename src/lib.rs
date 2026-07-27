pub mod api;
#[cfg(feature = "benchmark-support")]
pub mod benchmark_support;
// Low-level raw codec surfaces are public only for core-owned wire conformance
// tests and benchmark controls. Application code uses `api`.
#[cfg(any(test, feature = "conformance"))]
#[doc(hidden)]
pub mod bitpack_;
#[cfg(not(any(test, feature = "conformance")))]
#[allow(
    dead_code,
    reason = "non-production codec variants are retained for feature-gated conformance"
)]
mod bitpack_;
mod bitutil;
mod bounded;
pub mod c_api;
#[path = "c_api/types.rs"]
mod common;
mod conf;
mod cpu;
#[path = "c_api/decoder_impl.rs"]
mod decoder;
#[cfg(any(test, feature = "conformance"))]
#[doc(hidden)]
pub mod delta2d;
#[cfg(not(any(test, feature = "conformance")))]
mod delta2d;
#[path = "c_api/encoder_impl.rs"]
mod encoder;
#[cfg(any(test, feature = "conformance"))]
#[doc(hidden)]
pub mod fp;
#[cfg(not(any(test, feature = "conformance")))]
mod fp;
mod vint;
#[cfg(any(test, feature = "conformance"))]
#[doc(hidden)]
pub mod vp4;
#[cfg(not(any(test, feature = "conformance")))]
#[allow(
    dead_code,
    reason = "non-production codec variants are retained for feature-gated conformance"
)]
mod vp4;

pub(crate) use c_api::variable;

pub use c_api::{
    om_decoder_decode_chunks, om_decoder_init, om_decoder_init_data_read,
    om_decoder_init_index_read, om_decoder_next_data_read, om_decoder_next_index_read,
    om_decoder_read_buffer_size, OmDecoder_dataRead_t, OmDecoder_indexRead_t, OmDecoder_t,
    OmRange_t,
};
pub use c_api::{
    om_encoder_compress_chunk, om_encoder_compress_lut, om_encoder_count_chunks_in_array,
    om_encoder_lut_buffer_size,
};
pub use c_api::{
    om_header_size, om_header_type, om_header_write, om_header_write_size, om_trailer_read,
    om_trailer_size, om_trailer_write, OmHeaderType_t, OmTrailer_t,
};
pub use common::{
    divide_round_up, om_common_copy16, om_common_copy32, om_common_copy64, om_common_copy8,
    om_common_copy_double_to_int64, om_common_copy_float_to_int16,
    om_common_copy_float_to_int16_log10, om_common_copy_float_to_int32,
    om_common_copy_int16_to_float, om_common_copy_int16_to_float_log10,
    om_common_copy_int32_to_float, om_common_copy_int64_to_double, om_error_string,
    om_get_bytes_per_element, om_get_bytes_per_element_compressed, om_max, om_min, OmCompression_t,
    OmDataType_t, OmError_t, LUT_CHUNK_COUNT,
};
pub use encoder::{
    om_encoder_chunk_buffer_size, om_encoder_compressed_chunk_buffer_size, om_encoder_count_chunks,
    om_encoder_init, OmEncoder_t,
};
pub use variable::{
    om_variable_get_add_offset, om_variable_get_children, om_variable_get_children_count,
    om_variable_get_chunks, om_variable_get_compression, om_variable_get_dimensions,
    om_variable_get_dimensions_count, om_variable_get_name, om_variable_get_scalar,
    om_variable_get_scale_factor, om_variable_get_type, om_variable_init, om_variable_validate,
    om_variable_write_numeric_array, om_variable_write_numeric_array_size,
    om_variable_write_scalar, om_variable_write_scalar_size, OmHeaderV1_t, OmHeaderV3_t,
    OmVariableArrayV3_t, OmVariableV3_t, OmVariable_t,
};
