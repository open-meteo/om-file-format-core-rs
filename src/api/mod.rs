//! Safe, idiomatic access to the OM wire format.
//!
//! This module is the native Rust interface. The legacy C ABI is available from
//! [`crate::c_api`], but native callers do not need C-layout structs or raw
//! pointers.

pub(crate) mod decoder;
mod encoder;
mod metadata;
mod types;

pub use decoder::{DataRead, DataReads, Decoder, IndexRead, IndexReads};
pub use encoder::Encoder;
pub(crate) use metadata::validate_variable_bytes;
pub use metadata::{
    array_variable_size, header_kind, read_trailer, scalar_variable_size, write_array_variable,
    write_header, write_scalar_variable, write_trailer, ArrayMetadata, Child, HeaderKind, Trailer,
    Variable, HEADER_READ_SIZE, HEADER_WRITE_SIZE, TRAILER_SIZE,
};
pub use types::{ArrayElement, CodecBuffer, Compression, DataType, Error};
