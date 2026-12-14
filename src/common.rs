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

// Keep wire values and checked byte decoding in the same list.
macro_rules! wire_tags {
    ($name:ident, $($variant:ident = $tag:literal),+ $(,)?) => {
        #[repr(u32)]
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub enum $name { $($variant = $tag),+ }

        impl TryFrom<u8> for $name {
            type Error = ();

            #[inline]
            fn try_from(value: u8) -> Result<Self, Self::Error> {
                match value {
                    $($tag => Ok(Self::$variant),)+
                    _ => Err(()),
                }
            }
        }
    };
}

wire_tags! { OmDataType_t,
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

impl OmDataType_t {
    pub(crate) fn is_float_array(self) -> bool {
        matches!(
            self,
            Self::DATA_TYPE_FLOAT_ARRAY | Self::DATA_TYPE_DOUBLE_ARRAY
        )
    }

    pub(crate) fn fixed_scalar_size(self) -> Option<usize> {
        use OmDataType_t::*;
        Some(match self {
            DATA_TYPE_NONE => 0,
            DATA_TYPE_INT8 | DATA_TYPE_UINT8 => 1,
            DATA_TYPE_INT16 | DATA_TYPE_UINT16 => 2,
            DATA_TYPE_INT32 | DATA_TYPE_UINT32 | DATA_TYPE_FLOAT => 4,
            DATA_TYPE_INT64 | DATA_TYPE_UINT64 | DATA_TYPE_DOUBLE => 8,
            _ => return None,
        })
    }
}

wire_tags! { OmCompression_t,
    COMPRESSION_PFOR_DELTA2D_INT16 = 0,
    COMPRESSION_FPX_XOR2D = 1,
    COMPRESSION_PFOR_DELTA2D = 2,
    COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC = 3,
    COMPRESSION_NONE = 4,
}

pub const LUT_CHUNK_COUNT: u64 = 64;

/// # Safety
/// Pass a valid error discriminant. The returned static string must never be modified or
/// freed.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_error_string(error: OmError_t) -> *const core::ffi::c_char {
    error.message().as_ptr()
}

impl OmError_t {
    fn message(self) -> &'static core::ffi::CStr {
        match self {
            OmError_t::ERROR_OK => c"OK",
            OmError_t::ERROR_INVALID_COMPRESSION_TYPE => c"Invalid compression type",
            OmError_t::ERROR_INVALID_DATA_TYPE => c"Invalid data type",
            OmError_t::ERROR_OUT_OF_BOUND_READ => {
                c"Corrupted data with potential out-of-bound read"
            }
            OmError_t::ERROR_NOT_AN_OM_FILE => c"Not a OM file",
            OmError_t::ERROR_DEFLATED_SIZE_MISMATCH => c"Decompressed size mismatch",
            OmError_t::ERROR_INVALID_DIMENSIONS => c"Invalid dimensions",
            OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS => c"Invalid chunk dimensions",
            OmError_t::ERROR_INVALID_READ_OFFSET => c"Invalid read offset",
            OmError_t::ERROR_INVALID_READ_COUNT => c"Invalid read count",
            OmError_t::ERROR_INVALID_CUBE_OFFSET => c"Invalid cube offset",
            OmError_t::ERROR_INVALID_PARAMETER => c"Invalid parameter",
        }
    }
}

impl core::fmt::Display for OmError_t {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message().to_str().expect("static ASCII error message"))
    }
}

impl core::error::Error for OmError_t {}

#[inline(always)]
pub fn om_get_bytes_per_element(data_type: OmDataType_t, error: &mut OmError_t) -> u8 {
    data_type.array_width().unwrap_or_else(|e| {
        *error = e;
        0
    })
}

#[inline(always)]
pub fn om_get_bytes_per_element_compressed(
    data_type: OmDataType_t,
    compression: OmCompression_t,
    error: &mut OmError_t,
) -> u8 {
    match crate::codec_adapter::Encoding::new(data_type, compression) {
        Ok(encoding) => encoding.width(),
        Err(reason) => {
            // On failure the ABI still reports the source width. Invalid
            // data takes precedence when both discriminants are unsupported.
            *error = reason;
            om_get_bytes_per_element(data_type, error)
        }
    }
}

// The same kernels serve initialized Rust slices and raw decoder output.
// A raw destination may be uninitialized until its first conversion.
pub(crate) trait Store<T> {
    fn store(&mut self, value: T);
}

impl<T> Store<T> for T {
    #[inline(always)]
    fn store(&mut self, value: T) {
        *self = value;
    }
}

impl<T> Store<T> for core::mem::MaybeUninit<T> {
    #[inline(always)]
    fn store(&mut self, value: T) {
        self.write(value);
    }
}

#[inline(always)]
fn copy_float_to_int16_impl(
    src: &[f32],
    dst: &mut [impl Store<i16>],
    scale_factor: f32,
    add_offset: f32,
) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        d.store(if val.is_nan() {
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
        });
    }
}

#[inline(always)]
fn copy_float_to_int32_impl(
    src: &[f32],
    dst: &mut [impl Store<i32>],
    scale_factor: f32,
    add_offset: f32,
) {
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
        d.store(if val.is_nan() || rounded >= 2_147_483_648.0 {
            i32::MAX
        } else if rounded.is_nan() {
            0
        } else {
            converted
        });
    }
}

#[inline(always)]
fn copy_double_to_int64_impl(
    src: &[f64],
    dst: &mut [impl Store<i64>],
    scale_factor: f32,
    add_offset: f32,
) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        d.store(if val.is_nan() {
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
        });
    }
}

fn quantize_log10(value: f32, scale: f32) -> i16 {
    if value.is_nan() {
        return i16::MAX;
    }
    let scaled = (1.0 + value).log10() * scale;
    scaled.clamp(i16::MIN as f32, i16::MAX as f32).round() as i16
}

fn expand_log10(value: i16, scale: f32) -> f32 {
    if value == i16::MAX {
        f32::NAN
    } else {
        10.0f32.powf(value as f32 / scale) - 1.0
    }
}

pub fn om_common_copy_float_to_int16_log10(src: &[f32], dst: &mut [i16], scale_factor: f32) {
    for (&value, out) in src.iter().zip(dst) {
        *out = quantize_log10(value, scale_factor);
    }
}

#[inline(always)]
fn copy_int16_to_float_impl(
    src: &[i16],
    dst: &mut [impl Store<f32>],
    scale_factor: f32,
    add_offset: f32,
) {
    // Unit-scale arrays need only a widening conversion and the missing
    // value sentinel. Keep the division out of this loop on every target.
    if scale_factor == 1.0 && add_offset == 0.0 {
        for (&value, out) in src.iter().zip(dst) {
            out.store(if value == i16::MAX {
                f32::NAN
            } else {
                value as f32
            });
        }
        return;
    }
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        d.store(if val == i16::MAX {
            f32::NAN
        } else {
            val as f32 / scale_factor - add_offset
        });
    }
}

#[inline(always)]
fn copy_int32_to_float_impl(
    src: &[i32],
    dst: &mut [impl Store<f32>],
    scale_factor: f32,
    add_offset: f32,
) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        d.store(if val == i32::MAX {
            f32::NAN
        } else {
            val as f32 / scale_factor - add_offset
        });
    }
}

#[inline(always)]
fn copy_int64_to_double_impl(
    src: &[i64],
    dst: &mut [impl Store<f64>],
    scale_factor: f32,
    add_offset: f32,
) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        let val = *s;
        d.store(if val == i64::MAX {
            f64::NAN
        } else {
            val as f64 / scale_factor as f64 - add_offset as f64
        });
    }
}

#[inline(always)]
pub(crate) fn restore_log10(src: &[i16], dst: &mut [impl Store<f32>], scale_factor: f32) {
    for (&value, out) in src.iter().zip(dst) {
        out.store(expand_log10(value, scale_factor));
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
            pub(in crate::common) fn $name(
                src: &[$src],
                dst: &mut [impl crate::common::Store<$dst>],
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
        // BW and VL let LLVM narrow to i16 and select NaN sentinels
        // directly with masked 256-bit instructions.
        conversions!(kernel, "avx512f,avx512dq,avx512bw,avx512vl");

        #[inline]
        pub(in crate::common) fn available() -> bool {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
        }
    }
}

macro_rules! dispatch_conversion {
    ($name:ident, $algorithm:ident, $src:ty, $dst:ty) => {
        #[inline]
        pub fn $name<D: Store<$dst>>(scale: f32, offset: f32) -> impl Fn(&[$src], &mut [D]) {
            #[cfg(target_arch = "x86_64")]
            let avx512 = conversion_x86::avx512::available();
            #[cfg(target_arch = "x86_64")]
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            move |src, dst| {
                #[cfg(target_arch = "x86_64")]
                if avx512 {
                    // SAFETY: all required features were detected above.
                    return unsafe { conversion_x86::avx512::$name(src, dst, scale, offset) };
                } else if avx2 {
                    // SAFETY: AVX2 was detected above.
                    return unsafe { conversion_x86::avx2::$name(src, dst, scale, offset) };
                }
                $algorithm(src, dst, scale, offset)
            }
        }
    };
}

pub(crate) mod conversion {
    use super::*;
    conversions!(dispatch_conversion);
}

macro_rules! public_conversion {
    ($name:ident, $algorithm:ident, $src:ty, $dst:ty) => {
        #[inline]
        pub fn $name(src: &[$src], dst: &mut [$dst], scale_factor: f32, add_offset: f32) {
            conversion::$name(scale_factor, add_offset)(src, dst);
        }
    };
}

conversions!(public_conversion);

#[inline(always)]
pub fn om_common_copy_int16_to_float_log10(src: &[i16], dst: &mut [f32], scale_factor: f32) {
    restore_log10(src, dst, scale_factor);
}

#[inline(always)]
pub fn om_common_copy8(src: &[u8], dst: &mut [u8]) {
    dst.copy_from_slice(src);
}

// These public compatibility names all receive byte slices.
pub use om_common_copy8 as om_common_copy16;
pub use om_common_copy8 as om_common_copy32;
pub use om_common_copy8 as om_common_copy64;

#[inline]
pub fn divide_round_up(dividend: u64, divisor: u64) -> u64 {
    dividend.div_ceil(divisor)
}

#[inline]
pub fn om_min(a: u64, b: u64) -> u64 {
    a.min(b)
}

#[inline]
pub fn om_max(a: u64, b: u64) -> u64 {
    a.max(b)
}

#[cfg(test)]
mod tests;

/// Raw-pointer compatibility exports; slice-based conversions remain in this module.
pub mod ffi;
