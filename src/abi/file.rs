#[repr(C)]
#[derive(Clone, Copy)]
pub struct OmTrailer_t {
    pub magic_number1: u8,
    pub magic_number2: u8,
    pub version: u8,
    pub reserved: u8,
    pub reserved2: u32,
    pub root_offset: u64,
    pub root_size: u64,
}

use crate::format::{self, FileRange};
use crate::variable::{OmHeaderV1_t, OmHeaderV3_t};
use core::ffi::c_void;
use core::mem::size_of;

const _: () = assert!(size_of::<OmHeaderV1_t>() == format::LEGACY_HEADER_SIZE);
const _: () = assert!(size_of::<OmHeaderV3_t>() == format::V3_HEADER.len());
const _: () = assert!(size_of::<OmTrailer_t>() == format::TRAILER_SIZE);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OmHeaderType_t {
    OM_HEADER_INVALID = 0,
    OM_HEADER_LEGACY = 1,
    OM_HEADER_READ_TRAILER = 2,
}

/// # Safety
/// No pointer inputs or additional caller requirements.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_header_size() -> usize {
    size_of::<OmHeaderV1_t>()
}

/// # Safety
/// No pointer inputs or additional caller requirements.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_header_write_size() -> usize {
    size_of::<OmHeaderV3_t>()
}

/// # Safety
/// No pointer inputs or additional caller requirements.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_trailer_size() -> usize {
    size_of::<OmTrailer_t>()
}

/// # Safety
/// A non-null source must contain at least three readable bytes.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_header_type(src: *const c_void) -> OmHeaderType_t {
    if src.is_null() {
        return OmHeaderType_t::OM_HEADER_INVALID;
    }
    // SAFETY: the ABI requires three initialized bytes.
    format::header_type(unsafe { core::slice::from_raw_parts(src.cast(), 3) })
}

/// # Safety
/// Supply a complete readable trailer and two disjoint, aligned, writable u64 outputs.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_trailer_read(
    src: *const c_void,
    offset: *mut u64,
    size: *mut u64,
) -> bool {
    if src.is_null() || offset.is_null() || size.is_null() {
        return false;
    }
    // SAFETY: the caller supplies a complete trailer and disjoint outputs.
    let bytes = unsafe { core::slice::from_raw_parts(src.cast(), format::TRAILER_SIZE) };
    let result = FileRange::from_trailer(bytes);
    let valid = result.is_ok();
    let range = result.unwrap_or_else(|_| FileRange::new(0, 0));
    unsafe {
        offset.write(range.offset);
        size.write(range.size);
    }
    valid
}

/// # Safety
/// A non-null destination must have space for om_header_write_size() bytes.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_header_write(dest: *mut c_void) {
    if dest.is_null() {
        return;
    }
    // SAFETY: the output covers the complete V3 prefix.
    unsafe {
        dest.cast::<[u8; 3]>().write(format::V3_HEADER);
    }
}

/// # Safety
/// A non-null destination must have space for om_trailer_size() bytes.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_trailer_write(
    dest: *mut c_void,
    trailer_offset: u64,
    trailer_size: u64,
) {
    if dest.is_null() {
        return;
    }
    // SAFETY: the output covers the complete trailer. Byte arrays have alignment one.
    unsafe {
        dest.cast::<[u8; format::TRAILER_SIZE]>()
            .write(FileRange::new(trailer_offset, trailer_size).trailer());
    }
}
