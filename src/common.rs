#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OmError_t {
    ERROR_OK = 0,
    ERROR_INVALID_COMPRESSION_TYPE = 1,
    ERROR_INVALID_DATA_TYPE = 2,
    ERROR_OUT_OF_BOUND_READ = 3,
    ERROR_NOT_AN_OM_FILE = 4,
    ERROR_DEFLATED_SIZE_MISMATCH = 5,
    ERROR_INVALID_DIMENSIONS = 6,
    ERROR_INVALID_CHUNK_DIMENSIONS = 7,
    ERROR_INVALID_READ_OFFSET = 8,
    ERROR_INVALID_READ_COUNT = 9,
    ERROR_INVALID_CUBE_OFFSET = 10,
    ERROR_INVALID_PARAMETER = 11,
}

impl TryFrom<i32> for OmError_t {
    type Error = ();

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        use OmError_t::*;
        match value {
            0 => Ok(ERROR_OK),
            1 => Ok(ERROR_INVALID_COMPRESSION_TYPE),
            2 => Ok(ERROR_INVALID_DATA_TYPE),
            3 => Ok(ERROR_OUT_OF_BOUND_READ),
            4 => Ok(ERROR_NOT_AN_OM_FILE),
            5 => Ok(ERROR_DEFLATED_SIZE_MISMATCH),
            6 => Ok(ERROR_INVALID_DIMENSIONS),
            7 => Ok(ERROR_INVALID_CHUNK_DIMENSIONS),
            8 => Ok(ERROR_INVALID_READ_OFFSET),
            9 => Ok(ERROR_INVALID_READ_COUNT),
            10 => Ok(ERROR_INVALID_CUBE_OFFSET),
            11 => Ok(ERROR_INVALID_PARAMETER),
            _ => Err(()),
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OmDataType_t {
    DATA_TYPE_NONE = 0,
    DATA_TYPE_INT8 = 1,
    DATA_TYPE_UINT8 = 2,
    DATA_TYPE_INT16 = 3,
    DATA_TYPE_UINT16 = 4,
    DATA_TYPE_INT32 = 5,
    DATA_TYPE_UINT32 = 6,
    DATA_TYPE_INT64 = 7,
    DATA_TYPE_UINT64 = 8,
    DATA_TYPE_FLOAT = 9,
    DATA_TYPE_DOUBLE = 10,
    DATA_TYPE_STRING = 11,
    DATA_TYPE_INT8_ARRAY = 12,
    DATA_TYPE_UINT8_ARRAY = 13,
    DATA_TYPE_INT16_ARRAY = 14,
    DATA_TYPE_UINT16_ARRAY = 15,
    DATA_TYPE_INT32_ARRAY = 16,
    DATA_TYPE_UINT32_ARRAY = 17,
    DATA_TYPE_INT64_ARRAY = 18,
    DATA_TYPE_UINT64_ARRAY = 19,
    DATA_TYPE_FLOAT_ARRAY = 20,
    DATA_TYPE_DOUBLE_ARRAY = 21,
    DATA_TYPE_STRING_ARRAY = 22,
}

impl TryFrom<u8> for OmDataType_t {
    type Error = ();

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        use OmDataType_t::*;
        match value {
            0 => Ok(DATA_TYPE_NONE),
            1 => Ok(DATA_TYPE_INT8),
            2 => Ok(DATA_TYPE_UINT8),
            3 => Ok(DATA_TYPE_INT16),
            4 => Ok(DATA_TYPE_UINT16),
            5 => Ok(DATA_TYPE_INT32),
            6 => Ok(DATA_TYPE_UINT32),
            7 => Ok(DATA_TYPE_INT64),
            8 => Ok(DATA_TYPE_UINT64),
            9 => Ok(DATA_TYPE_FLOAT),
            10 => Ok(DATA_TYPE_DOUBLE),
            11 => Ok(DATA_TYPE_STRING),
            12 => Ok(DATA_TYPE_INT8_ARRAY),
            13 => Ok(DATA_TYPE_UINT8_ARRAY),
            14 => Ok(DATA_TYPE_INT16_ARRAY),
            15 => Ok(DATA_TYPE_UINT16_ARRAY),
            16 => Ok(DATA_TYPE_INT32_ARRAY),
            17 => Ok(DATA_TYPE_UINT32_ARRAY),
            18 => Ok(DATA_TYPE_INT64_ARRAY),
            19 => Ok(DATA_TYPE_UINT64_ARRAY),
            20 => Ok(DATA_TYPE_FLOAT_ARRAY),
            21 => Ok(DATA_TYPE_DOUBLE_ARRAY),
            22 => Ok(DATA_TYPE_STRING_ARRAY),
            _ => Err(()),
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OmCompression_t {
    COMPRESSION_PFOR_DELTA2D_INT16 = 0,
    COMPRESSION_FPX_XOR2D = 1,
    COMPRESSION_PFOR_DELTA2D = 2,
    COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC = 3,
    COMPRESSION_NONE = 4,
}

impl TryFrom<u8> for OmCompression_t {
    type Error = ();

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        use OmCompression_t::*;
        match value {
            0 => Ok(COMPRESSION_PFOR_DELTA2D_INT16),
            1 => Ok(COMPRESSION_FPX_XOR2D),
            2 => Ok(COMPRESSION_PFOR_DELTA2D),
            3 => Ok(COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC),
            4 => Ok(COMPRESSION_NONE),
            _ => Err(()),
        }
    }
}

pub const LUT_CHUNK_COUNT: u64 = 64;

#[inline]
pub(crate) fn pointer_aligned(pointer: *const u8, alignment: usize) -> bool {
    alignment <= 1 || (pointer as usize).is_multiple_of(alignment)
}

#[inline]
pub(crate) fn byte_ranges_overlap(
    left: *const u8,
    left_len: usize,
    right: *const u8,
    right_len: usize,
) -> bool {
    if left_len == 0 || right_len == 0 {
        return false;
    }
    let left_start = left as usize;
    let right_start = right as usize;
    let Some(left_end) = left_start.checked_add(left_len) else {
        return true;
    };
    let Some(right_end) = right_start.checked_add(right_len) else {
        return true;
    };
    left_start < right_end && right_start < left_end
}

pub fn om_error_string(error: OmError_t) -> *const i8 {
    match error {
        OmError_t::ERROR_OK => c"OK".as_ptr(),
        OmError_t::ERROR_INVALID_COMPRESSION_TYPE => c"Invalid compression type".as_ptr(),
        OmError_t::ERROR_INVALID_DATA_TYPE => c"Invalid data type".as_ptr(),
        OmError_t::ERROR_OUT_OF_BOUND_READ => {
            c"Corrupted data with potential out-of-bound read".as_ptr()
        }
        OmError_t::ERROR_NOT_AN_OM_FILE => c"Not a OM file".as_ptr(),
        OmError_t::ERROR_DEFLATED_SIZE_MISMATCH => c"Decompressed size mismatch".as_ptr(),
        OmError_t::ERROR_INVALID_DIMENSIONS => c"Invalid dimensions".as_ptr(),
        OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS => c"Invalid chunk dimensions".as_ptr(),
        OmError_t::ERROR_INVALID_READ_OFFSET => c"Invalid read offset".as_ptr(),
        OmError_t::ERROR_INVALID_READ_COUNT => c"Invalid read count".as_ptr(),
        OmError_t::ERROR_INVALID_CUBE_OFFSET => c"Invalid cube offset".as_ptr(),
        OmError_t::ERROR_INVALID_PARAMETER => c"Invalid parameter".as_ptr(),
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), export_name = "om_error_string")]
pub unsafe extern "C" fn om_error_string_ffi(error: i32) -> *const i8 {
    OmError_t::try_from(error)
        .map(om_error_string)
        .unwrap_or_else(|()| c"Unknown error".as_ptr())
}

#[inline]
fn data_type_to_bytes(dt: OmDataType_t) -> u8 {
    match dt {
        OmDataType_t::DATA_TYPE_INT8_ARRAY | OmDataType_t::DATA_TYPE_UINT8_ARRAY => 1,
        OmDataType_t::DATA_TYPE_INT16_ARRAY | OmDataType_t::DATA_TYPE_UINT16_ARRAY => 2,
        OmDataType_t::DATA_TYPE_INT32_ARRAY
        | OmDataType_t::DATA_TYPE_UINT32_ARRAY
        | OmDataType_t::DATA_TYPE_FLOAT_ARRAY => 4,
        OmDataType_t::DATA_TYPE_INT64_ARRAY
        | OmDataType_t::DATA_TYPE_UINT64_ARRAY
        | OmDataType_t::DATA_TYPE_DOUBLE_ARRAY => 8,
        OmDataType_t::DATA_TYPE_NONE
        | OmDataType_t::DATA_TYPE_INT8
        | OmDataType_t::DATA_TYPE_UINT8
        | OmDataType_t::DATA_TYPE_INT16
        | OmDataType_t::DATA_TYPE_UINT16
        | OmDataType_t::DATA_TYPE_INT32
        | OmDataType_t::DATA_TYPE_UINT32
        | OmDataType_t::DATA_TYPE_INT64
        | OmDataType_t::DATA_TYPE_UINT64
        | OmDataType_t::DATA_TYPE_FLOAT
        | OmDataType_t::DATA_TYPE_DOUBLE
        | OmDataType_t::DATA_TYPE_STRING
        | OmDataType_t::DATA_TYPE_STRING_ARRAY => 0,
    }
}

#[inline(always)]
pub fn om_get_bytes_per_element(data_type: OmDataType_t, error: &mut OmError_t) -> u8 {
    let b = data_type_to_bytes(data_type);
    if b == 0 {
        *error = OmError_t::ERROR_INVALID_DATA_TYPE;
    }
    b
}

#[inline(always)]
pub fn om_get_bytes_per_element_compressed(
    data_type: OmDataType_t,
    compression: OmCompression_t,
    error: &mut OmError_t,
) -> u8 {
    match compression {
        OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16
        | OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => match data_type {
            OmDataType_t::DATA_TYPE_FLOAT | OmDataType_t::DATA_TYPE_FLOAT_ARRAY => 2,
            _ => {
                *error = OmError_t::ERROR_INVALID_DATA_TYPE;
                0
            }
        },
        OmCompression_t::COMPRESSION_PFOR_DELTA2D => om_get_bytes_per_element(data_type, error),
        OmCompression_t::COMPRESSION_FPX_XOR2D => match data_type {
            OmDataType_t::DATA_TYPE_FLOAT_ARRAY | OmDataType_t::DATA_TYPE_DOUBLE_ARRAY => {
                om_get_bytes_per_element(data_type, error)
            }
            _ => {
                *error = OmError_t::ERROR_INVALID_DATA_TYPE;
                om_get_bytes_per_element(data_type, error)
            }
        },
        OmCompression_t::COMPRESSION_NONE => {
            *error = OmError_t::ERROR_INVALID_COMPRESSION_TYPE;
            om_get_bytes_per_element(data_type, error)
        }
    }
}

#[inline(always)]
fn copy_float_to_int16_impl(src: &[f32], dst: &mut [i16], scale_factor: f32, add_offset: f32) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        *d = if val.is_nan() {
            i16::MAX
        } else {
            let s = (val + add_offset) * scale_factor;
            if s.is_nan() {
                0
            } else {
                let clamped = s.clamp(i16::MIN as f32, i16::MAX as f32);
                // The explicit clamp proves the rounded value is representable.
                // Avoid Rust's saturating float-to-int cast, which LLVM currently
                // scalarizes instead of lowering to packed conversion instructions.
                unsafe { clamped.round().to_int_unchecked::<i32>() as i16 }
            }
        };
    }
}

#[inline(always)]
fn copy_float_to_int32_impl(src: &[f32], dst: &mut [i32], scale_factor: f32, add_offset: f32) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        *d = if val.is_nan() {
            i32::MAX
        } else {
            let s = (val + add_offset) * scale_factor;
            let rounded = s.round();
            if rounded.is_nan() {
                0
            } else {
                let positive_overflow = rounded >= 2_147_483_648.0;
                let clamped = rounded.clamp(i32::MIN as f32, 2_147_483_520.0);
                // The clamp proves the value is finite and within the range
                // representable by i32. Keeping the overflow selection separate
                // lets LLVM use a packed float-to-int conversion.
                let converted = unsafe { clamped.to_int_unchecked::<i32>() };
                if positive_overflow {
                    i32::MAX
                } else {
                    converted
                }
            }
        };
    }
}

#[inline(always)]
pub fn om_common_copy_float_to_int16(
    src: &[f32],
    dst: &mut [i16],
    scale_factor: f32,
    add_offset: f32,
) {
    copy_float_to_int16_impl(src, dst, scale_factor, add_offset);
}

#[inline(always)]
pub fn om_common_copy_float_to_int32(
    src: &[f32],
    dst: &mut [i32],
    scale_factor: f32,
    add_offset: f32,
) {
    copy_float_to_int32_impl(src, dst, scale_factor, add_offset);
}

#[inline(always)]
pub fn om_common_copy_double_to_int64(
    src: &[f64],
    dst: &mut [i64],
    scale_factor: f32,
    add_offset: f32,
) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        *d = if val.is_nan() {
            i64::MAX
        } else {
            let s = (val + add_offset as f64) * scale_factor as f64;
            let rounded = s.round();
            if rounded.is_nan() {
                0
            } else {
                let positive_overflow = rounded >= 9_223_372_036_854_775_808.0;
                let clamped =
                    rounded.clamp(-9_223_372_036_854_775_808.0, 9_223_372_036_854_774_784.0);
                // `i64::MAX as f64` rounds to 2^63, which is not representable
                // as i64. Clamp to the preceding f64 and select MAX separately
                // so LLVM can use packed float-to-i64 conversion instructions.
                let converted = unsafe { clamped.to_int_unchecked::<i64>() };
                if positive_overflow {
                    i64::MAX
                } else {
                    converted
                }
            }
        };
    }
}

#[inline(always)]
pub fn om_common_copy_float_to_int16_log10(src: &[f32], dst: &mut [i16], scale_factor: f32) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        *d = if val.is_nan() {
            i16::MAX
        } else {
            let s = (1.0f32 + val).log10() * scale_factor;
            let clamped = s.clamp(i16::MIN as f32, i16::MAX as f32);
            clamped.round() as i16
        };
    }
}

#[inline(always)]
pub fn om_common_copy_int16_to_float(
    src: &[i16],
    dst: &mut [f32],
    scale_factor: f32,
    add_offset: f32,
) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        *d = if val == i16::MAX {
            f32::NAN
        } else {
            val as f32 / scale_factor - add_offset
        };
    }
}

#[inline(always)]
pub fn om_common_copy_int32_to_float(
    src: &[i32],
    dst: &mut [f32],
    scale_factor: f32,
    add_offset: f32,
) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        *d = if val == i32::MAX {
            f32::NAN
        } else {
            val as f32 / scale_factor - add_offset
        };
    }
}

#[inline(always)]
pub fn om_common_copy_int64_to_double(
    src: &[i64],
    dst: &mut [f64],
    scale_factor: f32,
    add_offset: f32,
) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        *d = if val == i64::MAX {
            f64::NAN
        } else {
            val as f64 / scale_factor as f64 - add_offset as f64
        };
    }
}

#[inline(always)]
pub fn om_common_copy_int16_to_float_log10(src: &[i16], dst: &mut [f32], scale_factor: f32) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        *d = if val == i16::MAX {
            f32::NAN
        } else {
            10.0f32.powf(val as f32 / scale_factor) - 1.0
        };
    }
}

#[inline(always)]
pub fn om_common_copy8(src: &[u8], dst: &mut [u8]) {
    dst.copy_from_slice(src);
}

#[inline(always)]
pub fn om_common_copy16(src: &[u8], dst: &mut [u8]) {
    dst.copy_from_slice(src);
}

#[inline(always)]
pub fn om_common_copy32(src: &[u8], dst: &mut [u8]) {
    dst.copy_from_slice(src);
}

#[inline(always)]
pub fn om_common_copy64(src: &[u8], dst: &mut [u8]) {
    dst.copy_from_slice(src);
}

#[inline]
pub fn divide_round_up(dividend: u64, divisor: u64) -> u64 {
    dividend.div_ceil(divisor)
}

#[inline]
pub fn om_min(a: u64, b: u64) -> u64 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline]
pub fn om_max(a: u64, b: u64) -> u64 {
    if a > b {
        a
    } else {
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_enum_conversions_reject_invalid_discriminants() {
        for raw in 0..=22 {
            assert_eq!(OmDataType_t::try_from(raw).unwrap() as u8, raw);
        }
        for raw in 23..=u8::MAX {
            assert!(
                OmDataType_t::try_from(raw).is_err(),
                "accepted data type {raw}"
            );
        }
        for raw in 0..=4 {
            assert_eq!(OmCompression_t::try_from(raw).unwrap() as u8, raw);
        }
        for raw in 5..=u8::MAX {
            assert!(
                OmCompression_t::try_from(raw).is_err(),
                "accepted compression {raw}"
            );
        }
    }

    #[test]
    fn c_error_string_accepts_arbitrary_integer_representations() {
        let pointer = unsafe { om_error_string_ffi(i32::MAX) };
        let text = unsafe { core::ffi::CStr::from_ptr(pointer) };
        assert_eq!(text.to_bytes(), b"Unknown error");
    }
    use core::slice;

    // --- divide_round_up / om_min / om_max ---

    #[test]
    fn test_divide_round_up() {
        assert_eq!(divide_round_up(0, 4), 0);
        assert_eq!(divide_round_up(1, 4), 1);
        assert_eq!(divide_round_up(4, 4), 1);
        assert_eq!(divide_round_up(5, 4), 2);
        assert_eq!(divide_round_up(128, 32), 4);
        assert_eq!(divide_round_up(129, 32), 5);
    }

    #[test]
    fn test_om_min_max() {
        assert_eq!(om_min(3, 7), 3);
        assert_eq!(om_min(7, 3), 3);
        assert_eq!(om_max(3, 7), 7);
        assert_eq!(om_max(7, 3), 7);
        assert_eq!(om_min(5, 5), 5);
        assert_eq!(om_max(5, 5), 5);
    }

    // --- copy_float_to_int16 / copy_int16_to_float round-trip ---

    #[test]
    fn test_float_int16_roundtrip() {
        let src: Vec<f32> = vec![0.0, 1.0, -1.0, 100.5, -100.5];
        let mut int16_buf = vec![0i16; src.len()];
        let mut out = vec![0f32; src.len()];
        let scale = 1.0f32;
        let offset = 0.0f32;
        om_common_copy_float_to_int16(&src, &mut int16_buf, scale, offset);
        om_common_copy_int16_to_float(&int16_buf, &mut out, scale, offset);
        for (a, b) in src.iter().zip(out.iter()) {
            assert!((a - b).abs() < 0.6, "roundtrip mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_float_to_int16_nan() {
        let src: Vec<f32> = vec![f32::NAN];
        let mut dst = vec![0i16; 1];
        om_common_copy_float_to_int16(&src, &mut dst, 1.0, 0.0);
        assert_eq!(dst[0], i16::MAX);
    }

    #[test]
    fn test_float_to_int16_clamp() {
        let src: Vec<f32> = vec![1e9, -1e9];
        let mut dst = vec![0i16; 2];
        om_common_copy_float_to_int16(&src, &mut dst, 1.0, 0.0);
        assert_eq!(dst[0], i16::MAX);
        assert_eq!(dst[1], i16::MIN);
    }

    // --- copy_float_to_int32 / copy_int32_to_float round-trip ---

    #[test]
    fn test_float_int32_roundtrip() {
        let src: Vec<f32> = vec![0.0, 500.0, -500.0, 12345.0];
        let mut int32_buf = vec![0i32; src.len()];
        let mut out = vec![0f32; src.len()];
        let scale = 10.0f32;
        let offset = 0.0f32;
        om_common_copy_float_to_int32(&src, &mut int32_buf, scale, offset);
        om_common_copy_int32_to_float(&int32_buf, &mut out, scale, offset);
        for (a, b) in src.iter().zip(out.iter()) {
            assert!((a - b).abs() < 0.1, "roundtrip mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_float_to_int_conversions_preserve_defined_edges() {
        let src = [
            f32::NAN,
            f32::NEG_INFINITY,
            -2.5,
            -0.5,
            0.5,
            2.5,
            f32::INFINITY,
        ];

        let mut dst16 = [0; 7];
        om_common_copy_float_to_int16(&src, &mut dst16, 1.0, 0.0);
        assert_eq!(dst16, [i16::MAX, i16::MIN, -3, -1, 1, 3, i16::MAX]);

        let mut dst32 = [0; 7];
        om_common_copy_float_to_int32(&src, &mut dst32, 1.0, 0.0);
        assert_eq!(dst32, [i32::MAX, i32::MIN, -3, -1, 1, 3, i32::MAX]);

        let bounds = [i32::MIN as f32, 2_147_483_520.0, 2_147_483_648.0];
        let mut converted = [0; 3];
        om_common_copy_float_to_int32(&bounds, &mut converted, 1.0, 0.0);
        assert_eq!(converted, [i32::MIN, 2_147_483_520, i32::MAX]);

        let mut invalid_scale = [1; 1];
        om_common_copy_float_to_int32(&[1.0], &mut invalid_scale, f32::NAN, 0.0);
        assert_eq!(invalid_scale, [0]);
    }

    // --- copy_double_to_int64 / copy_int64_to_double round-trip ---

    #[test]
    fn test_double_int64_roundtrip() {
        let src: Vec<f64> = vec![0.0, 1000.0, -1000.0, 99999.9];
        let mut int64_buf = vec![0i64; src.len()];
        let mut out = vec![0f64; src.len()];
        let scale = 100.0f32;
        let offset = 0.0f32;
        om_common_copy_double_to_int64(&src, &mut int64_buf, scale, offset);
        om_common_copy_int64_to_double(&int64_buf, &mut out, scale, offset);
        for (a, b) in src.iter().zip(out.iter()) {
            assert!((a - b).abs() < 0.01, "roundtrip mismatch: {a} vs {b}");
        }
    }

    // --- om_common_copy8/16/32/64 ---

    #[test]
    fn test_copy_primitives() {
        let src8: Vec<u8> = (0..8).collect();
        let src16: Vec<u16> = (0..8).map(|i| i * 100).collect();
        let src32: Vec<u32> = (0..8).map(|i| i * 100_000).collect();
        let src64: Vec<u64> = (0..8).map(|i| i as u64 * 1_000_000_000).collect();

        let mut dst8 = vec![0u8; 8];
        let mut dst16 = vec![0u16; 8];
        let mut dst32 = vec![0u32; 8];
        let mut dst64 = vec![0u64; 8];

        om_common_copy8(&src8, &mut dst8);
        om_common_copy16(
            unsafe { slice::from_raw_parts(src16.as_ptr() as *const u8, src16.len() * 2) },
            unsafe { slice::from_raw_parts_mut(dst16.as_mut_ptr() as *mut u8, dst16.len() * 2) },
        );
        om_common_copy32(
            unsafe { slice::from_raw_parts(src32.as_ptr() as *const u8, src32.len() * 4) },
            unsafe { slice::from_raw_parts_mut(dst32.as_mut_ptr() as *mut u8, dst32.len() * 4) },
        );
        om_common_copy64(
            unsafe { slice::from_raw_parts(src64.as_ptr() as *const u8, src64.len() * 8) },
            unsafe { slice::from_raw_parts_mut(dst64.as_mut_ptr() as *mut u8, dst64.len() * 8) },
        );
        assert_eq!(src8, dst8);
        assert_eq!(src16, dst16);
        assert_eq!(src32, dst32);
        assert_eq!(src64, dst64);
    }
}
