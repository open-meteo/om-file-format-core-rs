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

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_error_string(error: OmError_t) -> *const core::ffi::c_char {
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

#[inline(always)]
pub fn om_get_bytes_per_element(data_type: OmDataType_t, error: &mut OmError_t) -> u8 {
    use OmDataType_t::*;
    match data_type {
        DATA_TYPE_INT8_ARRAY | DATA_TYPE_UINT8_ARRAY => 1,
        DATA_TYPE_INT16_ARRAY | DATA_TYPE_UINT16_ARRAY => 2,
        DATA_TYPE_INT32_ARRAY | DATA_TYPE_UINT32_ARRAY | DATA_TYPE_FLOAT_ARRAY => 4,
        DATA_TYPE_INT64_ARRAY | DATA_TYPE_UINT64_ARRAY | DATA_TYPE_DOUBLE_ARRAY => 8,
        _ => {
            *error = OmError_t::ERROR_INVALID_DATA_TYPE;
            0
        }
    }
}

#[inline(always)]
pub fn om_get_bytes_per_element_compressed(
    data_type: OmDataType_t,
    compression: OmCompression_t,
    error: &mut OmError_t,
) -> u8 {
    use OmCompression_t::*;
    use OmDataType_t::*;
    match compression {
        COMPRESSION_PFOR_DELTA2D_INT16 | COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => {
            if data_type == DATA_TYPE_FLOAT_ARRAY {
                return 2;
            }
            *error = OmError_t::ERROR_INVALID_DATA_TYPE;
        }
        COMPRESSION_FPX_XOR2D => {
            if !matches!(data_type, DATA_TYPE_FLOAT_ARRAY | DATA_TYPE_DOUBLE_ARRAY) {
                *error = OmError_t::ERROR_INVALID_DATA_TYPE;
            }
        }
        COMPRESSION_PFOR_DELTA2D => {}
        COMPRESSION_NONE => {
            *error = OmError_t::ERROR_INVALID_COMPRESSION_TYPE;
        }
    }
    om_get_bytes_per_element(data_type, error)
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
        let rounded = ((val + add_offset) * scale_factor).round();
        // Unlike clamp, max/min select the finite operand for a NaN. Thus
        // every lane is representable before the conversion, including lanes
        // whose result will be replaced by a sentinel or generated-NaN zero.
        #[allow(clippy::manual_clamp)]
        let clamped = rounded.max(i32::MIN as f32).min(2_147_483_520.0);
        // SAFETY: max/min above guarantee a finite value in the i32 range.
        let converted = unsafe { clamped.to_int_unchecked::<i32>() };
        *d = if val.is_nan() || rounded >= 2_147_483_648.0 {
            i32::MAX
        } else if rounded.is_nan() {
            0
        } else {
            converted
        };
    }
}

#[inline(always)]
fn copy_double_to_int64_impl(src: &[f64], dst: &mut [i64], scale_factor: f32, add_offset: f32) {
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
fn copy_int16_to_float_impl(src: &[i16], dst: &mut [f32], scale_factor: f32, add_offset: f32) {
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
fn copy_int32_to_float_impl(src: &[i32], dst: &mut [f32], scale_factor: f32, add_offset: f32) {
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
fn copy_int64_to_double_impl(src: &[i64], dst: &mut [f64], scale_factor: f32, add_offset: f32) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        *d = if val == i64::MAX {
            f64::NAN
        } else {
            val as f64 / scale_factor as f64 - add_offset as f64
        };
    }
}

// Compile the same readable loops for each supported CPU tier. A globally
// baseline build otherwise scalarizes rounding/conversion even on an AVX2 host.
// The algorithms contain no SIMD intrinsics and remain shared with ARM/WASM.
macro_rules! conversions {
    ($emit:ident $(, $feature:literal)?) => {
        $emit!(om_common_copy_float_to_int16, copy_float_to_int16_impl, f32, i16 $(, $feature)?);
        $emit!(om_common_copy_float_to_int32, copy_float_to_int32_impl, f32, i32 $(, $feature)?);
        $emit!(om_common_copy_double_to_int64, copy_double_to_int64_impl, f64, i64 $(, $feature)?);
        $emit!(om_common_copy_int16_to_float, copy_int16_to_float_impl, i16, f32 $(, $feature)?);
        $emit!(om_common_copy_int32_to_float, copy_int32_to_float_impl, i32, f32 $(, $feature)?);
        $emit!(om_common_copy_int64_to_double, copy_int64_to_double_impl, i64, f64 $(, $feature)?);
    };
}

#[cfg(target_arch = "x86_64")]
mod conversion_x86 {
    macro_rules! kernel {
        ($name:ident, $algorithm:ident, $src:ty, $dst:ty, $features:literal) => {
            #[target_feature(enable = $features)]
            pub(in crate::common) unsafe fn $name(
                src: &[$src],
                dst: &mut [$dst],
                scale: f32,
                offset: f32,
            ) {
                super::super::$algorithm(src, dst, scale, offset);
            }
        };
    }
    pub(super) mod avx2 {
        conversions!(kernel, "avx2");
    }
    pub(super) mod avx512 {
        conversions!(kernel, "avx512f,avx512dq");
    }
}

macro_rules! dispatch_conversion {
    ($name:ident, $algorithm:ident, $src:ty, $dst:ty) => {
        #[inline]
        pub fn $name(src: &[$src], dst: &mut [$dst], scale_factor: f32, add_offset: f32) {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512dq")
                {
                    // SAFETY: both features required by the shared-loop kernel
                    // are available; slice bounds are enforced by zip iteration.
                    return unsafe {
                        conversion_x86::avx512::$name(src, dst, scale_factor, add_offset)
                    };
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 detected, with the same exact slice contract.
                    return unsafe {
                        conversion_x86::avx2::$name(src, dst, scale_factor, add_offset)
                    };
                }
            }
            $algorithm(src, dst, scale_factor, add_offset);
        }
    };
}

conversions!(dispatch_conversion);

#[cfg(all(test, target_arch = "x86_64"))]
mod conversion_backend_tests {
    use super::*;

    macro_rules! compare_backends {
        ($name:ident, $algorithm:ident, $src:ty, $dst:ty) => {
            #[test]
            fn $name() {
                let values = [
                    0.0,
                    -0.0,
                    0.5,
                    -0.5,
                    3.5,
                    -3.5,
                    32767.0,
                    -32768.0,
                    2147483648.0,
                    -2147483648.0,
                    f64::NAN,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    <$src>::MIN as f64,
                    <$src>::MAX as f64,
                ];
                for length in 0..=65 {
                    let input: Vec<$src> = (0..length)
                        .map(|i| values[i % values.len()] as $src)
                        .collect();
                    for (scale, offset) in [
                        (1.0, 0.0),
                        (-2.0, 1.5),
                        (0.0, 0.0),
                        (f32::NAN, 1.0),
                        (f32::INFINITY, -1.0),
                    ] {
                        let mut expected = vec![0 as $dst; length];
                        $algorithm(&input, &mut expected, scale, offset);
                        let mut actual = vec![0 as $dst; length];
                        let check = |actual: &[$dst]| {
                            for (&a, &b) in actual.iter().zip(&expected) {
                                assert!(
                                    a.to_ne_bytes() == b.to_ne_bytes()
                                        || ((a as f64).is_nan() && (b as f64).is_nan()),
                                    "{} len={length}: {a:?} != {b:?}",
                                    stringify!($name)
                                );
                            }
                        };
                        if std::arch::is_x86_feature_detected!("avx2") {
                            // SAFETY: feature detected; both buffers have length elements.
                            unsafe {
                                conversion_x86::avx2::$name(&input, &mut actual, scale, offset);
                            }
                            check(&actual);
                        }
                        if std::arch::is_x86_feature_detected!("avx512f")
                            && std::arch::is_x86_feature_detected!("avx512dq")
                        {
                            // SAFETY: both kernel features detected, with exact buffers.
                            unsafe {
                                conversion_x86::avx512::$name(&input, &mut actual, scale, offset);
                            }
                            check(&actual);
                        }
                    }
                }
            }
        };
    }
    conversions!(compare_backends);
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

    #[test]
    fn float_to_int32_arbitrary_bits_scaling_and_backend_boundaries() {
        type Convert = fn(&[f32], &mut [i32], f32, f32);
        let mut values = vec![
            0.0,
            -0.0,
            0.5,
            -0.5,
            f32::MIN,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for center in [0.5f32, 8_388_608.0, 2_147_483_648.0] {
            for bits in center.to_bits() - 2..=center.to_bits() + 2 {
                values.push(f32::from_bits(bits));
                values.push(-f32::from_bits(bits));
            }
        }
        let mut seed = 42u32;
        while values.len() < 513 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            values.push(f32::from_bits(seed));
        }
        for count in [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 513] {
            let source = &values[..count];
            for scale in [0.0, 0.001, -2.0, f32::MAX, f32::INFINITY, f32::NAN] {
                for offset in [0.0, 1.5, f32::MIN, f32::NAN] {
                    // f64 represents each scaled f32 exactly; round and saturate
                    // through a wider integer to avoid mirroring the SIMD clamp.
                    let expected: Vec<i32> = source
                        .iter()
                        .map(|&value| {
                            if value.is_nan() {
                                return i32::MAX;
                            }
                            let scaled = (value + offset) * scale;
                            let wide = (f64::from(scaled).round()) as i64;
                            wide.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
                        })
                        .collect();
                    let mut actual = vec![0x12345678; count + 2];
                    let mut check = |convert: Convert| {
                        actual.fill(0x12345678);
                        convert(source, &mut actual[1..count + 1], scale, offset);
                        assert_eq!(&actual[1..count + 1], expected);
                        assert_eq!(actual[0], 0x12345678);
                        assert_eq!(actual[count + 1], 0x12345678);
                    };
                    check(copy_float_to_int32_impl);
                    check(om_common_copy_float_to_int32);
                    #[cfg(target_arch = "x86_64")]
                    if is_x86_feature_detected!("avx2") {
                        // SAFETY: feature detected and both spans are exact.
                        check(|s, d, scale, offset| unsafe {
                            conversion_x86::avx2::om_common_copy_float_to_int32(s, d, scale, offset)
                        });
                    }
                }
            }
        }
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

/// Raw-pointer compatibility exports; slice-based conversions remain in this module.
pub mod ffi;
