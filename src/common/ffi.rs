//! Raw logarithmic conversion entry points for the OM compatibility ABI.
use crate::codec_adapter::span;
use core::mem::size_of;

/// Copy initialized numeric inputs into potentially uninitialized destination memory.
///
/// Safety: the caller supplies disjoint readable/writable arrays of `length`
/// elements. Unaligned addresses are supported; neither pointer is used when empty.
unsafe fn convert_raw<S: Copy, D: Copy>(
    length: u64,
    src: *const std::ffi::c_void,
    dst: *mut std::ffi::c_void,
    scale: f32,
    convert: impl Fn(S, f32) -> D,
) {
    let Ok(count) = span(length, size_of::<S>().max(size_of::<D>())) else {
        return;
    };
    for index in 0..count {
        // SAFETY: the caller guarantees both spans; span() checks pointer-offset
        // representability. A raw write initializes each destination element,
        // without ever forming a reference to uninitialized output memory.
        unsafe {
            let value = src.cast::<S>().add(index).read_unaligned();
            dst.cast::<D>()
                .add(index)
                .write_unaligned(convert(value, scale));
        }
    }
}

/// Quantize logarithmically scaled values, including unaligned inputs.
///
/// # Safety
/// `src` contains `length` initialized f32 values and `dst` provides disjoint
/// writable storage for `length` i16 values, with representable byte lengths.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_common_copy_float_to_int16_log10(
    length: u64,
    scale_factor: f32,
    src: *const std::ffi::c_void,
    dst: *mut std::ffi::c_void,
) {
    // SAFETY: delegated caller contract; the conversion uses initialized locals.
    unsafe {
        convert_raw(length, src, dst, scale_factor, super::quantize_log10);
    }
}

/// Restore logarithmically scaled values, including unaligned inputs.
///
/// # Safety
/// `src` contains `length` initialized i16 values and `dst` provides disjoint
/// writable storage for `length` f32 values, with representable byte lengths.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_common_copy_int16_to_float_log10(
    length: u64,
    scale_factor: f32,
    src: *const std::ffi::c_void,
    dst: *mut std::ffi::c_void,
) {
    // SAFETY: delegated caller contract; the conversion uses initialized locals.
    unsafe {
        convert_raw(length, src, dst, scale_factor, super::expand_log10);
    }
}
