//! Bounded, independently authored OM wire primitives.
//!
//! Calls require only the meaningful input bytes. Output may be partially
//! modified when an operation returns an error.
//!
//! Enable `force-scalar` to exclude handwritten SIMD kernels throughout the
//! module, including packing, VP4 and FPX. LLVM may still auto-vectorize Rust code.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(feature = "force-scalar", forbid(unsafe_code))]

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
mod backend;
mod error;
pub mod fpx;
pub mod integer;
pub mod packing;
pub mod vp4;
mod word;

pub use error::{Error, Result};
pub use packing::Layout;
pub use word::Word;
