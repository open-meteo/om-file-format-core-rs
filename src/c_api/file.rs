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

use crate::variable::{OmHeaderV1_t, OmHeaderV3_t};
use core::ffi::c_void;
use core::mem::size_of;

const _: () = assert!(size_of::<OmHeaderV1_t>() == 40);
const _: () = assert!(size_of::<OmHeaderV3_t>() == 3);
const _: () = assert!(size_of::<OmTrailer_t>() == 24);

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types, reason = "C ABI spelling")]
pub enum OmHeaderType_t {
    OM_HEADER_INVALID = 0,
    OM_HEADER_LEGACY = 1,
    OM_HEADER_READ_TRAILER = 2,
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_header_size() -> usize {
    crate::api::HEADER_READ_SIZE
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_header_write_size() -> usize {
    crate::api::HEADER_WRITE_SIZE
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_trailer_size() -> usize {
    crate::api::TRAILER_SIZE
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_header_type(src: *const c_void) -> OmHeaderType_t {
    if src.is_null() {
        return OmHeaderType_t::OM_HEADER_INVALID;
    }
    let bytes = core::slice::from_raw_parts(src.cast::<u8>(), crate::api::HEADER_WRITE_SIZE);
    match crate::api::header_kind(bytes) {
        Ok(crate::api::HeaderKind::Legacy) => OmHeaderType_t::OM_HEADER_LEGACY,
        Ok(crate::api::HeaderKind::Trailer) => OmHeaderType_t::OM_HEADER_READ_TRAILER,
        Err(_) => OmHeaderType_t::OM_HEADER_INVALID,
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_trailer_read(
    src: *const c_void,
    offset: *mut u64,
    size: *mut u64,
) -> bool {
    if src.is_null() || offset.is_null() || size.is_null() {
        return false;
    }
    if crate::common::byte_ranges_overlap(
        offset.cast(),
        size_of::<u64>(),
        size.cast(),
        size_of::<u64>(),
    ) || crate::common::byte_ranges_overlap(
        src.cast(),
        crate::api::TRAILER_SIZE,
        offset.cast(),
        size_of::<u64>(),
    ) || crate::common::byte_ranges_overlap(
        src.cast(),
        crate::api::TRAILER_SIZE,
        size.cast(),
        size_of::<u64>(),
    ) {
        return false;
    }
    let bytes = core::slice::from_raw_parts(src.cast::<u8>(), crate::api::TRAILER_SIZE);
    match crate::api::read_trailer(bytes) {
        Ok(trailer) => {
            *offset = trailer.root_offset;
            *size = trailer.root_size;
            true
        }
        Err(_) => {
            *offset = 0;
            *size = 0;
            false
        }
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_header_write(dest: *mut c_void) {
    if dest.is_null() {
        return;
    }
    let output = core::slice::from_raw_parts_mut(dest.cast::<u8>(), crate::api::HEADER_WRITE_SIZE);
    let _ = crate::api::write_header(output);
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_trailer_write(
    dest: *mut c_void,
    trailer_offset: u64,
    trailer_size: u64,
) {
    if dest.is_null() {
        return;
    }
    let output = core::slice::from_raw_parts_mut(dest.cast::<u8>(), crate::api::TRAILER_SIZE);
    let _ = crate::api::write_trailer(
        output,
        crate::api::Trailer {
            root_offset: trailer_offset,
            root_size: trailer_size,
        },
    );
}
#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::c_void;
    use core::mem::size_of;

    // --- size functions ---

    #[test]
    fn test_header_sizes() {
        unsafe {
            assert_eq!(om_header_size(), 40); // OmHeaderV1_t
            assert_eq!(om_header_write_size(), 3); // OmHeaderV3_t
            assert_eq!(om_trailer_size(), 24); // OmTrailer_t
        }
    }

    // --- header write → header_type detection ---

    #[test]
    fn test_header_write_and_detect() {
        let mut buf = vec![0u8; 16];
        unsafe {
            om_header_write(buf.as_mut_ptr() as *mut c_void);
            let htype = om_header_type(buf.as_ptr() as *const c_void);
            assert!(matches!(htype, OmHeaderType_t::OM_HEADER_READ_TRAILER));
        }
    }

    #[test]
    fn test_header_type_invalid_magic() {
        let buf = vec![0u8; 16];
        unsafe {
            let htype = om_header_type(buf.as_ptr() as *const c_void);
            assert!(matches!(htype, OmHeaderType_t::OM_HEADER_INVALID));
        }
    }

    #[test]
    fn test_header_type_null() {
        unsafe {
            let htype = om_header_type(core::ptr::null());
            assert!(matches!(htype, OmHeaderType_t::OM_HEADER_INVALID));
        }
    }

    // --- trailer write → trailer read round-trip ---

    #[test]
    fn test_trailer_write_read_roundtrip() {
        let mut buf = vec![0u8; size_of::<OmTrailer_t>()];
        let offset_in = 0x1234_5678_9ABC_DEF0u64;
        let size_in = 0x0000_0000_0000_4096u64;
        unsafe {
            om_trailer_write(buf.as_mut_ptr() as *mut c_void, offset_in, size_in);
            let mut offset_out = 0u64;
            let mut size_out = 0u64;
            let ok = om_trailer_read(
                buf.as_ptr() as *const c_void,
                &mut offset_out,
                &mut size_out,
            );
            assert!(ok, "om_trailer_read should return true for valid trailer");
            assert_eq!(offset_out, offset_in);
            assert_eq!(size_out, size_in);
        }
    }

    #[test]
    fn test_trailer_read_null() {
        unsafe {
            let mut off = 0u64;
            let mut sz = 0u64;
            let ok = om_trailer_read(core::ptr::null(), &mut off, &mut sz);
            assert!(!ok);
        }
    }

    #[test]
    fn test_trailer_read_bad_magic() {
        let buf = vec![0u8; size_of::<OmTrailer_t>()];
        let mut off = 0u64;
        let mut sz = 0u64;
        unsafe {
            let ok = om_trailer_read(buf.as_ptr() as *const c_void, &mut off, &mut sz);
            assert!(!ok);
            assert_eq!(off, 0);
            assert_eq!(sz, 0);
        }
    }
}
