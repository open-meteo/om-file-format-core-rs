//! Legacy C ABI compatibility boundary.
//!
//! The symbols and `#[repr(C)]` layouts in this module are retained for current
//! C and Swift consumers. New Rust code should use [`crate::api`]. Root-level
//! re-exports remain temporarily available for source compatibility.

pub(crate) mod common;
mod decoder;
mod encoder;
mod file;
pub(crate) mod variable;

pub use crate::decoder::{OmDecoder_dataRead_t, OmDecoder_indexRead_t, OmDecoder_t, OmRange_t};
pub use crate::encoder::{
    om_encoder_chunk_buffer_size, om_encoder_compressed_chunk_buffer_size, om_encoder_count_chunks,
    OmEncoder_t,
};
pub use common::{om_error_string, OmCompression_t, OmDataType_t, OmError_t, LUT_CHUNK_COUNT};
pub use decoder::{
    om_decoder_decode_chunks, om_decoder_init, om_decoder_init_data_read,
    om_decoder_init_index_read, om_decoder_next_data_read, om_decoder_next_index_read,
    om_decoder_read_buffer_size,
};
pub use encoder::{
    om_encoder_compress_chunk, om_encoder_compress_lut, om_encoder_count_chunks_in_array,
    om_encoder_init, om_encoder_lut_buffer_size,
};
pub use file::{
    om_header_size, om_header_type, om_header_write, om_header_write_size, om_trailer_read,
    om_trailer_size, om_trailer_write, OmHeaderType_t, OmTrailer_t,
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
