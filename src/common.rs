pub use crate::{OmCompression_t, OmDataType_t, OmError_t, LUT_CHUNK_COUNT};

/// # Safety
/// Pass a valid error discriminant. The returned static string must never be modified or
/// freed.
#[cfg_attr(feature = "c-abi", no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn om_error_string(error: OmError_t) -> *const core::ffi::c_char {
    error.message().as_ptr()
}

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
#[allow(unsafe_code)]
fn quantize_int16(scaled: f32) -> i16 {
    if scaled.is_nan() {
        return i16::MAX;
    }
    let clamped = scaled.clamp(i16::MIN as f32, i16::MAX as f32);
    // SAFETY: NaNs are excluded and both bounds are exactly representable.
    // Converting through i32 keeps the linear loop vectorized.
    unsafe { clamped.round().to_int_unchecked::<i32>() as i16 }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(crate) fn copy_float_to_int16_impl(
    src: &[f32],
    dst: &mut [impl Store<i16>],
    scale_factor: f32,
    add_offset: f32,
) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        d.store(quantize_int16((*s + add_offset) * scale_factor));
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[allow(unsafe_code)]
pub(crate) fn copy_float_to_int32_impl(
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
#[allow(unsafe_code)]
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
    quantize_int16((1.0 + value).log10() * scale)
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
pub(crate) fn copy_int16_to_float_impl(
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
    scaled_int16(src, dst, scale_factor, add_offset);
}

#[inline(always)]
pub(crate) fn scaled_int16(
    src: &[i16],
    dst: &mut [impl Store<f32>],
    scale_factor: f32,
    add_offset: f32,
) {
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
pub(crate) fn copy_int32_to_float_impl(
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

// Select once for the complete strip loop. The conversion and predictor
// must inline into the same target-feature context.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn with_conversion_features(f: impl FnOnce()) {
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! tier {
            ($cpu:ident, $features:literal) => {
                if crate::codec::backend::$cpu::detect().is_some() {
                    #[target_feature(enable = $features)]
                    fn run(f: impl FnOnce()) {
                        f()
                    }
                    // SAFETY: detection proves the features for this tier.
                    return unsafe { run(f) };
                }
            };
        }
        tier!(Avx512Conversions, "avx512f,avx512dq,avx512bw,avx512vl");
        tier!(Avx2, "avx2");
    }
    f();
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
#[allow(unsafe_code)]
mod conversion_x86 {
    use super::Store;
    use crate::codec::backend::{Avx2, Avx512Conversions};

    macro_rules! kernel {
        ($name:ident, $algorithm:ident, $src:ty, $dst:ty, $features:literal) => {
            #[inline]
            pub(super) fn $name(
                self,
                src: &[$src],
                dst: &mut [impl Store<$dst>],
                scale: f32,
                offset: f32,
            ) {
                #[target_feature(enable = $features)]
                fn convert(src: &[$src], dst: &mut [impl Store<$dst>], scale: f32, offset: f32) {
                    super::$algorithm(src, dst, scale, offset);
                }

                // SAFETY: the receiver proves the features for this conversion tier.
                unsafe { convert(src, dst, scale, offset) }
            }
        };
    }
    impl Avx2 {
        conversions!(kernel, "avx2");
    }
    impl Avx512Conversions {
        // BW and VL let LLVM narrow to i16 and select NaN sentinels
        // directly with masked 256-bit instructions.
        conversions!(kernel, "avx512f,avx512dq,avx512bw,avx512vl");
    }
}

macro_rules! dispatch_conversion {
    ($name:ident, $algorithm:ident, $src:ty, $dst:ty) => {
        #[inline]
        pub fn $name<D: Store<$dst>>(scale: f32, offset: f32) -> impl Fn(&[$src], &mut [D]) {
            #[cfg(target_arch = "x86_64")]
            let avx512 = crate::codec::backend::Avx512Conversions::detect();
            #[cfg(target_arch = "x86_64")]
            let avx2 = crate::codec::backend::Avx2::detect();
            move |src, dst| {
                #[cfg(target_arch = "x86_64")]
                if let Some(cpu) = avx512 {
                    return cpu.$name(src, dst, scale, offset);
                } else if let Some(cpu) = avx2 {
                    return cpu.$name(src, dst, scale, offset);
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

#[cfg(test)]
mod tests;

/// Raw-pointer compatibility exports; slice-based conversions remain in this module.
#[allow(unsafe_code)]
pub mod ffi;
