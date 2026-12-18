//! Bounded, alignment-independent access to the OM wire format.
#![forbid(unsafe_code)]

mod envelope;
pub(crate) mod record;
pub(crate) mod types;
mod variable;

pub use envelope::{header_type, FileRange, LEGACY_HEADER_SIZE, TRAILER_SIZE, V3_HEADER};
pub use record::{Value, VariableRecord};
pub use variable::{OwnedVariable, U64Values, VariableView};

use types::{
    OmCompression_t as Compression, OmDataType_t as DataType, OmError_t as Error,
    OmHeaderType_t as Header,
};

pub(crate) fn check_axis(dimension: u64, chunk: u64) -> Result<(), Error> {
    if dimension == 0 {
        return Err(Error::ERROR_INVALID_DIMENSIONS);
    }
    if chunk == 0 || chunk > dimension {
        return Err(Error::ERROR_INVALID_CHUNK_DIMENSIONS);
    }
    Ok(())
}
