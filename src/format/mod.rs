//! Bounded, alignment-independent access to the OM wire format.
#![forbid(unsafe_code)]

mod envelope;
pub(crate) mod record;
mod types;
mod variable;

pub use envelope::{header_type, FileRange, LEGACY_HEADER_SIZE, TRAILER_SIZE, V3_HEADER};
pub use record::{Value, VariableRecord};
pub use types::{Compression, DataType, Error, HeaderType, LUT_CHUNK_COUNT};
pub use variable::{OwnedVariable, U64Values, VariableView};

pub(crate) const LEGACY_RANK: u64 = 2;

pub(crate) fn legacy_compression(version: u8, tag: u8) -> u8 {
    if version == 1 {
        Compression::COMPRESSION_PFOR_DELTA2D_INT16 as u8
    } else {
        tag
    }
}

pub(crate) fn check_axis(dimension: u64, chunk: u64) -> Result<(), Error> {
    if dimension == 0 {
        return Err(Error::ERROR_INVALID_DIMENSIONS);
    }
    if chunk == 0 || chunk > dimension {
        return Err(Error::ERROR_INVALID_CHUNK_DIMENSIONS);
    }
    Ok(())
}
