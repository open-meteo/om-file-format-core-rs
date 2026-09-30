//! Compile-time selection of the compression adapter used by OM orchestration.
//! Independent wins when both features are enabled, allowing reference comparisons.
//! Adapters preserve their backend's existing unsafe ABI buffer contracts.
use crate::common::OmError_t;

#[cfg(feature = "independent-codec")]
#[path = "independent.rs"]
mod selected;
#[cfg(not(feature = "independent-codec"))]
#[path = "legacy.rs"]
mod selected;

pub(crate) use selected::{
    compress_lut, compressed_capacity, decode, decode_lut, encode, lut_buffer_size,
};

/// Validate the byte extent of an element count, returning the converted count.
pub(crate) fn span(count: u64, bytes: usize) -> Result<usize, OmError_t> {
    let count = usize::try_from(count).map_err(|_| OmError_t::ERROR_INVALID_PARAMETER)?;
    count
        .checked_mul(bytes)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(OmError_t::ERROR_INVALID_PARAMETER)?;
    Ok(count)
}
