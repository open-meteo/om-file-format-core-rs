//! Bounded, alignment-independent access to the OM wire format.
#![forbid(unsafe_code)]

mod envelope;
pub(crate) mod record;
mod variable;

pub use envelope::{header_type, FileRange, LEGACY_HEADER_SIZE, TRAILER_SIZE, V3_HEADER};
pub use record::{Value, VariableRecord};
pub use variable::{OwnedVariable, U64Values, VariableView};

pub(crate) fn check_axis(dimension: u64, chunk: u64) -> Result<(), crate::OmError_t> {
    if dimension == 0 {
        return Err(crate::OmError_t::ERROR_INVALID_DIMENSIONS);
    }
    if chunk == 0 || chunk > dimension {
        return Err(crate::OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS);
    }
    Ok(())
}
