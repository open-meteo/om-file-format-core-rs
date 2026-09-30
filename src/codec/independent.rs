//! Bounded independent codec adapter for the shared OM layer.
//!
//! This module reuses OM type selection, not legacy codec implementations. Raw
//! adapters remain unsafe: callers own allocation sizes, initialized aligned
//! scratch and nonaliasing. Checked spans are established before creating slices.
use super::span;
use crate::common::{OmCompression_t, OmDataType_t, OmError_t, LUT_CHUNK_COUNT};
use core::mem::{align_of, size_of};
use om_codec::{vp4::Transform, Layout};

pub(crate) fn error(error: om_codec::Error) -> OmError_t {
    match error {
        om_codec::Error::Truncated => OmError_t::ERROR_OUT_OF_BOUND_READ,
        om_codec::Error::InvalidEncoding => OmError_t::ERROR_DEFLATED_SIZE_MISMATCH,
        _ => OmError_t::ERROR_INVALID_PARAMETER,
    }
}

/// Codec-provided capacity shared by the sizing helper and raw encoder.
/// Four/eight-byte slots cover both integer and FPX streams.
pub(crate) fn compressed_capacity(count: u64, bytes: usize) -> Result<usize, OmError_t> {
    let n = span(count, bytes)?;
    let capacity = match bytes {
        1 => om_codec::vp4::max_encoded_len::<u8>(n),
        2 => om_codec::vp4::max_encoded_len::<u16>(n),
        4 => om_codec::fpx::max_encoded_len32(n),
        8 => om_codec::fpx::max_encoded_len64(n),
        _ => return Err(OmError_t::ERROR_INVALID_PARAMETER),
    }
    .map_err(error)?;
    if capacity > isize::MAX as usize {
        return Err(OmError_t::ERROR_INVALID_PARAMETER);
    }
    Ok(capacity)
}

fn selection(
    data: OmDataType_t,
    compression: OmCompression_t,
) -> Result<(usize, Transform, bool), OmError_t> {
    use OmCompression_t::*;
    use OmDataType_t::*;
    Ok(match compression {
        COMPRESSION_PFOR_DELTA2D_INT16 | COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC => {
            (2, Transform::Zigzag, false)
        }
        COMPRESSION_FPX_XOR2D => match data {
            DATA_TYPE_FLOAT_ARRAY => (4, Transform::Plain, true),
            DATA_TYPE_DOUBLE_ARRAY => (8, Transform::Plain, true),
            _ => return Err(OmError_t::ERROR_INVALID_DATA_TYPE),
        },
        COMPRESSION_PFOR_DELTA2D => match data {
            DATA_TYPE_INT8_ARRAY => (1, Transform::Zigzag, false),
            DATA_TYPE_UINT8_ARRAY => (1, Transform::Delta, false),
            DATA_TYPE_INT16_ARRAY => (2, Transform::Zigzag, false),
            DATA_TYPE_UINT16_ARRAY => (2, Transform::Delta, false),
            DATA_TYPE_INT32_ARRAY | DATA_TYPE_FLOAT_ARRAY => (4, Transform::Zigzag, false),
            DATA_TYPE_UINT32_ARRAY => (4, Transform::Delta, false),
            DATA_TYPE_INT64_ARRAY | DATA_TYPE_DOUBLE_ARRAY => (8, Transform::Zigzag, false),
            DATA_TYPE_UINT64_ARRAY => (8, Transform::Delta, false),
            _ => return Err(OmError_t::ERROR_INVALID_DATA_TYPE),
        },
        COMPRESSION_NONE => return Err(OmError_t::ERROR_INVALID_COMPRESSION_TYPE),
    })
}

/// Caller guarantees readable initialized `count` elements, correctly aligned,
/// and a disjoint writable output allocation meeting the shim capacity contract.
pub(crate) unsafe fn encode(
    data: OmDataType_t,
    compression: OmCompression_t,
    input: *const u8,
    count: u64,
    output: *mut u8,
) -> Result<u64, OmError_t> {
    let (bytes, transform, floating) = selection(data, compression)?;
    let n = span(count, bytes)?;
    if input.is_null() || output.is_null() || input as usize % bytes != 0 {
        return Err(OmError_t::ERROR_INVALID_PARAMETER);
    }
    let capacity = compressed_capacity(count, bytes)?;
    // SAFETY: raw shim caller supplies the allocation described above; span checks
    // establish representable lengths, and the branch selects its element type.
    unsafe { std::ptr::write_bytes(output, 0, capacity) };
    let out = unsafe { std::slice::from_raw_parts_mut(output, capacity) };
    macro_rules! integer {
        ($ty:ty, $layout:expr) => {{
            let values = unsafe { std::slice::from_raw_parts(input.cast::<$ty>(), n) };
            om_codec::vp4::encode(values, $layout, transform, out)
        }};
    }
    let result = match (bytes, floating) {
        (1, false) => integer!(u8, Layout::Horizontal),
        (2, false) => integer!(u16, Layout::Vertical128),
        (4, false) => integer!(u32, Layout::Vertical128),
        (8, false) => integer!(u64, Layout::Horizontal),
        (4, true) => om_codec::fpx::encode32(
            unsafe { std::slice::from_raw_parts(input.cast(), n) },
            0,
            out,
        ),
        (8, true) => om_codec::fpx::encode64(
            unsafe { std::slice::from_raw_parts(input.cast(), n) },
            0,
            out,
        ),
        _ => return Err(OmError_t::ERROR_INVALID_PARAMETER),
    };
    result.map(|n| n as u64).map_err(error)
}

/// Caller guarantees `input_len` readable bytes and disjoint initialized, aligned
/// output scratch for `count` selected elements. Input needs no hidden padding.
pub(crate) unsafe fn decode(
    data: OmDataType_t,
    compression: OmCompression_t,
    input: *const u8,
    input_len: u64,
    count: u64,
    output: *mut u8,
) -> Result<u64, OmError_t> {
    let (bytes, transform, floating) = selection(data, compression)?;
    let n = span(count, bytes)?;
    let len = span(input_len, 1)?;
    if input.is_null() || output.is_null() || output as usize % bytes != 0 {
        return Err(OmError_t::ERROR_INVALID_PARAMETER);
    }
    // SAFETY: caller supplies actual input span and initialized scratch; sizes and
    // alignment were checked. No reference extends into hidden padding.
    let input = unsafe { std::slice::from_raw_parts(input, len) };
    macro_rules! integer {
        ($ty:ty, $layout:expr) => {{
            let values = unsafe { std::slice::from_raw_parts_mut(output.cast::<$ty>(), n) };
            om_codec::vp4::decode(input, $layout, transform, values)
        }};
    }
    let result = match (bytes, floating) {
        (1, false) => integer!(u8, Layout::Horizontal),
        (2, false) => integer!(u16, Layout::Vertical128),
        (4, false) => integer!(u32, Layout::Vertical128),
        (8, false) => integer!(u64, Layout::Horizontal),
        (4, true) => om_codec::fpx::decode32(input, 0, unsafe {
            std::slice::from_raw_parts_mut(output.cast(), n)
        }),
        (8, true) => om_codec::fpx::decode64(input, 0, unsafe {
            std::slice::from_raw_parts_mut(output.cast(), n)
        }),
        _ => return Err(OmError_t::ERROR_INVALID_PARAMETER),
    };
    result.map(|n| n as u64).map_err(error)
}

/// Decode a LUT slot without consuming its permitted trailing padding.
/// Caller guarantees `slot_len` accessible bytes; output is an exact safe slice.
pub(crate) unsafe fn decode_lut(
    input: *const u8,
    slot_len: u64,
    output: &mut [u64],
) -> Result<usize, OmError_t> {
    let len = span(slot_len, 1)?;
    if input.is_null() {
        return Err(OmError_t::ERROR_INVALID_PARAMETER);
    }
    let input = unsafe { std::slice::from_raw_parts(input, len) };
    om_codec::vp4::decode(input, Layout::Horizontal, Transform::Delta, output).map_err(error)
}

pub(crate) fn encode_lut(input: &[u64], output: &mut [u8]) -> Result<usize, OmError_t> {
    om_codec::vp4::encode(input, Layout::Horizontal, Transform::Delta, output).map_err(error)
}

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

pub(crate) unsafe fn lut_buffer_size(look_up_table: *const u64, look_up_table_count: u64) -> u64 {
    let Ok(count) = span(look_up_table_count, 8) else {
        return 0;
    };
    if look_up_table.is_null() || look_up_table as usize % align_of::<u64>() != 0 {
        return 0;
    }
    // SAFETY: caller owns the checked-size initialized LUT; each slot has <=64 entries.
    let values = std::slice::from_raw_parts(look_up_table, count);
    let mut scratch = [0u8; 1289]; // independent u64 maximum bound for 64 entries
    let mut max = 0usize;
    for slot in values.chunks(LUT_CHUNK_COUNT as usize) {
        let Ok(len) = encode_lut(slot, &mut scratch) else {
            return 0;
        };
        max = max.max(len);
    }
    max.checked_mul(count.div_ceil(LUT_CHUNK_COUNT as usize))
        .and_then(|n| n.checked_add(32 * size_of::<u64>()))
        .filter(|&n| n <= isize::MAX as usize)
        .map(|n| n as u64)
        .unwrap_or(0)
}

pub(crate) unsafe fn compress_lut(
    look_up_table: *const u64,
    look_up_table_count: u64,
    out: *mut u8,
    compressed_lut_buffer_size: u64,
) -> u64 {
    let Ok(count) = span(look_up_table_count, 8) else {
        return 0;
    };
    let Ok(capacity) = span(compressed_lut_buffer_size, 1) else {
        return 0;
    };
    if look_up_table.is_null() || out.is_null() || look_up_table as usize % align_of::<u64>() != 0 {
        return 0;
    }
    let Some(size) = capacity.checked_sub(32 * size_of::<u64>()) else {
        return 0;
    };
    if count == 0 {
        return 0;
    }
    let slots = count.div_ceil(LUT_CHUNK_COUNT as usize);
    if size % slots != 0 || size / slots == 0 {
        return 0;
    }
    let values = std::slice::from_raw_parts(look_up_table, count);
    // Initialize the output before exposing a mutable byte slice; FFI callers may
    // provide writable allocation capacity whose previous bytes are uninitialized.
    std::ptr::write_bytes(out, 0, size);
    let output = std::slice::from_raw_parts_mut(out, size);
    for (slot, dest) in values
        .chunks(LUT_CHUNK_COUNT as usize)
        .zip(output.chunks_mut(size / slots))
    {
        if encode_lut(slot, dest).is_err() {
            return 0;
        }
    }
    size as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::{om_encoder_compress_lut, om_encoder_lut_buffer_size};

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

    #[test]
    fn checked_raw_adapters_roundtrip_and_reject_every_truncation() {
        use OmDataType_t::*;
        for data in [
            DATA_TYPE_INT8_ARRAY,
            DATA_TYPE_UINT8_ARRAY,
            DATA_TYPE_INT16_ARRAY,
            DATA_TYPE_UINT16_ARRAY,
            DATA_TYPE_INT32_ARRAY,
            DATA_TYPE_UINT32_ARRAY,
            DATA_TYPE_INT64_ARRAY,
            DATA_TYPE_UINT64_ARRAY,
            DATA_TYPE_FLOAT_ARRAY,
            DATA_TYPE_DOUBLE_ARRAY,
        ] {
            let compression = OmCompression_t::COMPRESSION_PFOR_DELTA2D;
            let (bytes, _, _) = selection(data, compression).unwrap();
            let n = 129;
            // u64 storage establishes alignment and initialization for every width.
            let mut input = vec![0u64; n];
            let input_bytes = unsafe {
                std::slice::from_raw_parts_mut(input.as_mut_ptr().cast::<u8>(), n * bytes)
            };
            for (i, value) in input_bytes.chunks_mut(bytes).enumerate() {
                value.copy_from_slice(&(i as u64).to_ne_bytes()[..bytes]);
            }
            let capacity = compressed_capacity(n as u64, bytes).unwrap();
            let mut encoded = vec![0xa5; capacity + 1];
            let used = unsafe {
                encode(
                    data,
                    compression,
                    input.as_ptr().cast(),
                    n as u64,
                    encoded.as_mut_ptr(),
                )
            }
            .unwrap();
            assert_eq!(encoded[capacity], 0xa5);
            let mut output = vec![0u64; n];
            assert_eq!(
                unsafe {
                    decode(
                        data,
                        compression,
                        encoded.as_ptr(),
                        used,
                        n as u64,
                        output.as_mut_ptr().cast(),
                    )
                },
                Ok(used)
            );
            let output_bytes =
                unsafe { std::slice::from_raw_parts(output.as_ptr().cast::<u8>(), n * bytes) };
            let expected_bytes =
                unsafe { std::slice::from_raw_parts(input.as_ptr().cast::<u8>(), n * bytes) };
            assert_eq!(expected_bytes, output_bytes);
            for prefix in 0..used {
                assert!(unsafe {
                    decode(
                        data,
                        compression,
                        encoded.as_ptr(),
                        prefix,
                        n as u64,
                        output.as_mut_ptr().cast(),
                    )
                }
                .is_err());
            }
        }
    }

    #[test]
    fn fpx_bit_patterns_and_exact_prefixes() {
        for (data, bytes) in [
            (OmDataType_t::DATA_TYPE_FLOAT_ARRAY, 4),
            (OmDataType_t::DATA_TYPE_DOUBLE_ARRAY, 8),
        ] {
            let compression = OmCompression_t::COMPRESSION_FPX_XOR2D;
            let input = [0u64, u64::MAX, 0x8000000080000000, 0x7ff800017fc00001];
            let count = 32 / bytes;
            let mut encoded = vec![0u8; compressed_capacity(count as u64, bytes).unwrap()];
            let used = unsafe {
                encode(
                    data,
                    compression,
                    input.as_ptr().cast(),
                    count as u64,
                    encoded.as_mut_ptr(),
                )
            }
            .unwrap();
            let mut output = [0u64; 4];
            assert_eq!(
                unsafe {
                    decode(
                        data,
                        compression,
                        encoded.as_ptr(),
                        used,
                        count as u64,
                        output.as_mut_ptr().cast(),
                    )
                },
                Ok(used)
            );
            assert_eq!(input, output);
            for prefix in 0..used {
                assert!(unsafe {
                    decode(
                        data,
                        compression,
                        encoded.as_ptr(),
                        prefix,
                        count as u64,
                        output.as_mut_ptr().cast(),
                    )
                }
                .is_err());
            }
        }
    }

    #[test]
    fn large_full_width_stream_uses_independent_capacity() {
        let count = 1usize << 20;
        let mut seed = 0x12345678u32;
        let input: Vec<u8> = (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect();
        let capacity = compressed_capacity(count as u64, 1).unwrap();
        let mut encoded = vec![0u8; capacity];
        let data = OmDataType_t::DATA_TYPE_UINT8_ARRAY;
        let compression = OmCompression_t::COMPRESSION_PFOR_DELTA2D;
        let used = unsafe {
            encode(
                data,
                compression,
                input.as_ptr(),
                count as u64,
                encoded.as_mut_ptr(),
            )
        }
        .unwrap();
        // Full-width headers occur every 128 elements; the historical bound
        // accounts for only one header per 256 and is too short at this length.
        assert!(used as usize > count + 32 + count.div_ceil(256));
        let mut output = vec![0u8; count];
        assert_eq!(
            unsafe {
                decode(
                    data,
                    compression,
                    encoded.as_ptr(),
                    used,
                    count as u64,
                    output.as_mut_ptr(),
                )
            },
            Ok(used)
        );
        assert_eq!(input, output);
        assert!(compressed_capacity(isize::MAX as u64, 1).is_err());
    }

    #[test]
    fn lut_slots_allow_padding_and_reject_short_streams() {
        let values: Vec<u64> = (0..129).map(|i| i * i + 7).collect();
        let capacity = unsafe { om_encoder_lut_buffer_size(values.as_ptr(), values.len() as u64) };
        let mut encoded = vec![0xa5; capacity as usize + 1];
        let used = unsafe {
            om_encoder_compress_lut(
                values.as_ptr(),
                values.len() as u64,
                encoded.as_mut_ptr(),
                capacity,
            )
        };
        assert_eq!(used + 256, capacity);
        assert_eq!(encoded[capacity as usize], 0xa5);
        let slot = used as usize / 3;
        for (i, expected) in values.chunks(64).enumerate() {
            let input = &encoded[i * slot..(i + 1) * slot];
            let mut output = vec![0; expected.len()];
            let consumed =
                unsafe { decode_lut(input.as_ptr(), input.len() as u64, &mut output) }.unwrap();
            assert_eq!(output, expected);
            for prefix in 0..consumed {
                assert!(unsafe { decode_lut(input.as_ptr(), prefix as u64, &mut output) }.is_err());
            }
        }
        assert_eq!(
            unsafe {
                om_encoder_compress_lut(
                    values.as_ptr(),
                    values.len() as u64,
                    encoded.as_mut_ptr(),
                    255,
                )
            },
            0
        );
        assert_eq!(
            unsafe { om_encoder_lut_buffer_size(values.as_ptr(), u64::MAX) },
            0
        );
        assert!(span(u64::MAX, 8).is_err());
        assert!(compressed_capacity(u64::MAX, 8).is_err());
    }
}
