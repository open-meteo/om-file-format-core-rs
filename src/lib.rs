#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
#![cfg_attr(feature = "portable-simd", feature(portable_simd))]

pub mod bitpack_;
pub mod conf;
pub mod common;
pub mod delta2d;
pub mod fp;
pub mod vp4;
pub mod vint;
pub mod bitutil;
pub mod file;
pub mod variable;
pub mod decoder;
pub mod encoder;

pub use common::{
    OmError_t, OmDataType_t, OmCompression_t,
    LUT_CHUNK_COUNT, divide_round_up, om_min, om_max,
    om_error_string, om_get_bytes_per_element, om_get_bytes_per_element_compressed,
    om_common_copy_float_to_int16, om_common_copy_float_to_int32,
    om_common_copy_double_to_int64, om_common_copy_float_to_int16_log10,
    om_common_copy_int16_to_float, om_common_copy_int32_to_float,
    om_common_copy_int64_to_double, om_common_copy_int16_to_float_log10,
    om_common_copy8, om_common_copy16, om_common_copy32, om_common_copy64,
};
pub use file::{
    OmHeaderType_t, OmTrailer_t,
    om_header_size, om_header_write_size, om_trailer_size,
    om_header_type, om_trailer_read, om_header_write, om_trailer_write,
};
pub use variable::{
    OmVariableV3_t, OmVariableArrayV3_t, OmVariable_t,
    OmHeaderV1_t, OmHeaderV3_t,
    om_variable_init, om_variable_get_name,
    om_variable_get_type, om_variable_get_compression,
    om_variable_get_scale_factor, om_variable_get_add_offset,
    om_variable_get_dimensions_count, om_variable_get_dimensions,
    om_variable_get_chunks, om_variable_get_children_count,
    om_variable_get_children, om_variable_get_scalar,
    om_variable_validate,
    om_variable_write_scalar_size, om_variable_write_scalar,
    om_variable_write_numeric_array_size, om_variable_write_numeric_array,
};
pub use decoder::{
    OmDecoder_t, OmDecoder_indexRead_t, OmDecoder_dataRead_t, OmRange_t,
    om_decoder_init, om_decoder_init_index_read, om_decoder_next_index_read,
    om_decoder_init_data_read, om_decoder_next_data_read,
    om_decoder_read_buffer_size, om_decoder_decode_chunks,
};
pub use encoder::{
    OmEncoder_t,
    om_encoder_init, om_encoder_count_chunks, om_encoder_count_chunks_in_array,
    om_encoder_chunk_buffer_size, om_encoder_compressed_chunk_buffer_size,
    om_encoder_lut_buffer_size, om_encoder_compress_lut, om_encoder_compress_chunk,
};
