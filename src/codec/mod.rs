//! Bounded, independently authored OM wire primitives.
//!
//! Calls require only the meaningful input bytes. Output may be partially
//! modified when an operation returns an error.
//!
//! Enable `force-scalar` to exclude handwritten SIMD kernels throughout the
//! module, including packing, VP4 and FPX. LLVM may still auto-vectorize Rust code.
//!
//! # Streams
//!
//! Allocate an initialized destination using the checked capacity helper.
//! Encoders return bytes written. Decoders fill the requested number of
//! words and return bytes consumed. Use that count to advance through
//! concatenated streams, or check it against the exact input length.
//! The caller supplies the word type, layout, predictor and element count.
//! No external scratch buffer is required. Capacity helpers check arithmetic
//! in `usize`. They do not allocate or guarantee that the result fits an
//! allocation. For untrusted counts, enforce an application limit and use
//! fallible reservation before initializing the destination.
//!
//! ```
//! use om_file_format_core::codec::{vp4, Error, Layout, Result};
//! use vp4::Transform::Zigzag;
//!
//! # fn main() -> Result<()> {
//! let input = [100u16, 99, 101, 102];
//! let capacity = vp4::max_encoded_len::<u16>(input.len())?;
//! let mut wire = Vec::new();
//! wire.try_reserve_exact(capacity).map_err(|_| Error::AllocationFailed)?;
//! wire.resize(capacity, 0);
//! let n = vp4::encode(&input, Layout::Vertical128, Zigzag, &mut wire)?;
//! let mut output = [0u16; 4];
//! let used = vp4::decode(&wire[..n], Layout::Vertical128, Zigzag, &mut output)?;
//! assert_eq!(used, n);
//! assert_eq!(output, input);
//! # Ok(())
//! # }
//! ```
//!
//! VP4 transforms use wrapping word arithmetic. Transformed streams store
//! the initial value separately. Full residual blocks use the selected
//! layout, and tails use horizontal packing. Use horizontal layout for u8.
//! For a single block of residuals use [vp4::encode_block] and
//! [vp4::decode_block] without a transform or an initial value.
//!
//! FPX takes the initial predictor as a separate bit pattern on both calls.
//! Using integer bits preserves signed zero and NaN payloads.
//!
//! ```
//! use om_file_format_core::codec::{fpx, Result};
//!
//! # fn main() -> Result<()> {
//! let input = [(-0.0f32).to_bits(), 0x7fc0_1234, 1.5f32.to_bits()];
//! let mut wire = vec![0; fpx::max_encoded_len32(input.len())?];
//! let n = fpx::encode32(&input, 0, &mut wire)?;
//! let mut output = [0; 3];
//! assert_eq!(fpx::decode32(&wire[..n], 0, &mut output)?, n);
//! assert_eq!(output, input);
//! # Ok(())
//! # }
//! ```
#![deny(unsafe_code)]
#![cfg_attr(feature = "force-scalar", forbid(unsafe_code))]

// Delta filters and conversions also select auto-vectorized loops when
// handwritten codec SIMD is disabled.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod backend;
// Unoptimized builds keep separate stack slots for inlined temporaries.
// Iterate normally there so the frame stays bounded by one row group.
#[cfg(debug_assertions)]
macro_rules! rows {
    ($limit:expr, |$row:ident| $body:block) => {
        for $row in 0..$limit $body
    };
}

// Expand rows at compile time to expose constant wire offsets and shifts.
#[cfg(not(debug_assertions))]
macro_rules! rows {
    ($limit:expr, |$row:ident| $body:block; $($index:literal),*) => {
        $(if $index < $limit { let $row = $index; $body })*
    };
    ($limit:expr, |$row:ident| $body:block) => {
        rows!($limit, |$row| $body; 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
            16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);
    };
}

mod error;
pub mod fpx;
pub mod integer;
pub mod packing;
mod rows;
#[cfg(all(test, target_arch = "x86_64", not(feature = "force-scalar")))]
mod test_backends;
pub mod vp4;
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[allow(unsafe_code)]
mod wasm;
mod word;
#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod x86;

pub use error::{Error, Result};
pub use packing::Layout;
pub use word::Word;
