//! Foreign entry points and layouts. The crate root re-exports each module
//! to preserve the existing Rust API as well as the unmangled C symbols.
pub mod compression;
pub mod decoder;
pub mod encoder;
pub mod file;
pub mod variable;

/// # Safety
/// A non-null shape must contain rank readable u64s, possibly unaligned
/// when borrowed from a variable record.
unsafe fn chunk_elements(shape: *const u64, rank: u64) -> Option<u64> {
    if shape.is_null() {
        return None;
    }
    let rank = crate::codec_adapter::span(rank, 8).ok()?;
    // SAFETY: the caller supplies the live array and the checked rank
    // bounds each unaligned read within the same allocation.
    (0..rank).try_fold(1u64, |count, i| {
        count.checked_mul(unsafe { shape.add(i).read_unaligned() })
    })
}

/// # Safety
/// The shape must meet the same requirements as [chunk_elements].
unsafe fn scratch_size(shape: *const u64, rank: u64, width: u8) -> u64 {
    // SAFETY: both sizing queries retain the full shape through this call.
    unsafe { chunk_elements(shape, rank) }
        .and_then(|n| n.checked_mul(u64::from(width)))
        .filter(|&n| n <= isize::MAX as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::scratch_size;
    use crate::{
        codec_adapter::{compressed_capacity, span},
        OmError_t,
    };
    #[test]
    fn scratch_size_checks_shape_and_byte_limits_without_allocating() {
        assert!(span(u64::MAX, 8).is_err());
        assert!(compressed_capacity(u64::MAX, 8).is_err());
        let limit = isize::MAX as u64;
        for width in [1u8, 2, 4, 8] {
            let last = limit / u64::from(width);
            // SAFETY: only the two shape entries are read, never their payload.
            let size = |shape: [u64; 2]| unsafe { scratch_size(shape.as_ptr(), 2, width) };
            assert_eq!(size([1, last]), last * u64::from(width));
            assert_eq!(size([1, last + 1]), 0);
            assert_eq!(size([2, u64::MAX]), 0);
            // An addressable scratch buffer can still require a larger
            // compressed destination than a Rust byte slice can represent.
            assert_eq!(
                compressed_capacity(last, width.into()),
                Err(OmError_t::ERROR_INVALID_PARAMETER)
            );
        }
    }
}
