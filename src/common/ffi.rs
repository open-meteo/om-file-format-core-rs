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
    convert: impl Fn(S) -> D,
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
            dst.cast::<D>().add(index).write_unaligned(convert(value));
        }
    }
}

/// Project-owned logarithmic conversion used by the existing Swift consumer tests.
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
        convert_raw(length, src, dst, |value: f32| {
            let mut output = [0i16];
            crate::common::om_common_copy_float_to_int16_log10(&[value], &mut output, scale_factor);
            output[0]
        });
    }
}

/// Inverse project-owned logarithmic conversion for the active compatibility shim.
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
        convert_raw(length, src, dst, |value: i16| {
            let mut output = [0f32];
            crate::common::om_common_copy_int16_to_float_log10(&[value], &mut output, scale_factor);
            output[0]
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn swift_logarithmic_helpers_initialize_raw_outputs() {
        let input = [100i16, 200, 300, 400, 500, i16::MAX];
        let mut floats = std::mem::MaybeUninit::<[f32; 6]>::uninit();
        let mut roundtrip = std::mem::MaybeUninit::<[i16; 6]>::uninit();
        // SAFETY: exact disjoint allocations; the first call initializes every
        // float before the second reads it, then every roundtrip element is set.
        unsafe {
            om_common_copy_int16_to_float_log10(
                6,
                1000.0,
                input.as_ptr().cast(),
                floats.as_mut_ptr().cast(),
            );
            om_common_copy_float_to_int16_log10(
                6,
                1000.0,
                floats.as_ptr().cast(),
                roundtrip.as_mut_ptr().cast(),
            );
            assert_eq!(roundtrip.assume_init(), input);
            om_common_copy_int16_to_float_log10(0, 1000.0, std::ptr::null(), std::ptr::null_mut());
            om_common_copy_float_to_int16_log10(0, 1000.0, std::ptr::null(), std::ptr::null_mut());
        }
    }
}
