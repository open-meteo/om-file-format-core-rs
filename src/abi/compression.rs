//! Exact-span entry points for a single OM stream, before row reconstruction.
use crate::{array::Scratch, codec::vp4::Transform, codec_adapter::Encoding};
use core::{ffi::c_void, slice};

/// Decode a delta or Zigzag PFor stream. Returns bytes consumed or SIZE_MAX.
///
/// # Safety
/// Provide disjoint readable input_size bytes and writable count * bits / 8
/// output bytes. Neither buffer needs padding or alignment. Output is
/// unspecified on failure.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_pfor_decode(
    input: *const c_void,
    input_size: usize,
    count: usize,
    output: *mut c_void,
    bits: u32,
    zigzag: bool,
) -> usize {
    let transform = if zigzag {
        Transform::Zigzag
    } else {
        Transform::Delta
    };
    let encoding = match bits {
        8 => Encoding::Byte(transform),
        16 => Encoding::Short(transform),
        32 => Encoding::Int(transform),
        64 => Encoding::Long(transform),
        _ => return usize::MAX,
    };
    // SAFETY: the bit width above selects the caller's output span.
    unsafe { decode(input, input_size, count, output, encoding) }
}

/// Decode FPX with a zero initial predictor. Returns bytes consumed or SIZE_MAX.
///
/// # Safety
/// The buffer requirements are identical to [om_pfor_decode].
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_fpx_decode(
    input: *const c_void,
    input_size: usize,
    count: usize,
    output: *mut c_void,
    bits: u32,
) -> usize {
    let encoding = match bits {
        32 => Encoding::Fpx32,
        64 => Encoding::Fpx64,
        _ => return usize::MAX,
    };
    // SAFETY: the bit width above selects the caller's output span.
    unsafe { decode(input, input_size, count, output, encoding) }
}

unsafe fn decode(
    input: *const c_void,
    size: usize,
    count: usize,
    output: *mut c_void,
    encoding: Encoding,
) -> usize {
    if count == 0 {
        return 0;
    }
    let width = usize::from(encoding.width());
    if input.is_null()
        || output.is_null()
        || size == 0
        || size > isize::MAX as usize
        || count > isize::MAX as usize / width
    {
        return usize::MAX;
    }
    let bytes = count * width;
    let out = output.cast::<u8>();
    // SAFETY: the caller provides the disjoint live input span checked above.
    let input = unsafe { slice::from_raw_parts(input.cast(), size) };
    let decode = |dst: &mut [u8]| {
        encoding
            .chunk(dst)
            .and_then(|mut chunk| chunk.decode(input))
            .unwrap_or(usize::MAX)
    };
    if out.addr().is_multiple_of(width) {
        // SAFETY: the checked output is exclusive and may initially be
        // uninitialized. Initialize before lending it to the slice decoder.
        let dst = unsafe {
            out.write_bytes(0, bytes);
            slice::from_raw_parts_mut(out, bytes)
        };
        return decode(dst);
    }
    let Ok(mut scratch) = Scratch::new(bytes) else {
        return usize::MAX;
    };
    let dst = scratch.as_mut_slice();
    let used = decode(dst);
    if used != usize::MAX {
        // SAFETY: scratch is a separate allocation of exactly the output size.
        unsafe { out.copy_from_nonoverlapping(dst.as_ptr(), bytes) };
    }
    used
}
