//! C representations and the error-string ABI adapter.

pub use crate::common::{
    om_error_string, OmCompression_t, OmDataType_t, OmError_t, LUT_CHUNK_COUNT,
};

#[cfg_attr(not(feature = "benchmark-no-export"), export_name = "om_error_string")]
#[cfg_attr(feature = "benchmark-no-export", allow(dead_code))]
pub unsafe extern "C" fn om_error_string_ffi(error: i32) -> *const i8 {
    OmError_t::try_from(error)
        .map(om_error_string)
        .unwrap_or_else(|()| c"Unknown error".as_ptr())
}
