//! Map an OM array to its scratch representation and row conversions.
//! Integer and FPX data cross the row boundary as uninterpreted bytes.
use super::geometry::Transfer;
use crate::array::{Axes, Region};
use crate::codec::{self, vp4::Transform};
use crate::codec_adapter::Chunk;
use crate::common::{self, conversion};
use crate::{OmCompression_t, OmDataType_t, OmError_t};
use core::mem::MaybeUninit;
use core::slice;

#[derive(Clone, Copy)]
pub(crate) enum Encoding {
    Byte(Transform),
    Short(Transform),
    Int(Transform),
    Long(Transform),
    Quantized16,
    Log16,
    Quantized32,
    Quantized64,
    Fpx32,
    Fpx64,
}

impl Encoding {
    #[inline]
    pub(crate) fn new(data: OmDataType_t, compression: OmCompression_t) -> Result<Self, OmError_t> {
        use OmCompression_t::*;
        use OmDataType_t::*;
        use Transform::{Delta, Zigzag};
        Ok(match (compression, data) {
            (COMPRESSION_PFOR_DELTA2D_INT16, DATA_TYPE_FLOAT_ARRAY) => Self::Quantized16,
            (COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC, DATA_TYPE_FLOAT_ARRAY) => Self::Log16,
            (COMPRESSION_FPX_XOR2D, DATA_TYPE_FLOAT_ARRAY) => Self::Fpx32,
            (COMPRESSION_FPX_XOR2D, DATA_TYPE_DOUBLE_ARRAY) => Self::Fpx64,
            (COMPRESSION_PFOR_DELTA2D, kind) => match kind {
                DATA_TYPE_INT8_ARRAY => Self::Byte(Zigzag),
                DATA_TYPE_UINT8_ARRAY => Self::Byte(Delta),
                DATA_TYPE_INT16_ARRAY => Self::Short(Zigzag),
                DATA_TYPE_UINT16_ARRAY => Self::Short(Delta),
                DATA_TYPE_INT32_ARRAY => Self::Int(Zigzag),
                DATA_TYPE_UINT32_ARRAY => Self::Int(Delta),
                DATA_TYPE_INT64_ARRAY => Self::Long(Zigzag),
                DATA_TYPE_UINT64_ARRAY => Self::Long(Delta),
                DATA_TYPE_FLOAT_ARRAY => Self::Quantized32,
                DATA_TYPE_DOUBLE_ARRAY => Self::Quantized64,
                _ => return Err(OmError_t::ERROR_INVALID_DATA_TYPE),
            },
            (COMPRESSION_NONE, _) => return Err(OmError_t::ERROR_INVALID_COMPRESSION_TYPE),
            _ => return Err(OmError_t::ERROR_INVALID_DATA_TYPE),
        })
    }

    #[inline]
    pub(crate) fn width(self) -> u8 {
        match self {
            Self::Byte(_) => 1,
            Self::Short(_) | Self::Quantized16 | Self::Log16 => 2,
            Self::Int(_) | Self::Quantized32 | Self::Fpx32 => 4,
            Self::Long(_) | Self::Quantized64 | Self::Fpx64 => 8,
        }
    }

    pub(crate) fn chunk(self, scratch: &mut [u8]) -> Result<Chunk<'_>, OmError_t> {
        use Transform::Zigzag;
        Ok(match self {
            Self::Byte(t) => Chunk::Byte(scratch, t),
            Self::Short(t) => Chunk::Short(words(scratch)?, t),
            Self::Int(t) => Chunk::Int(words(scratch)?, t),
            Self::Long(t) => Chunk::Long(words(scratch)?, t),
            Self::Quantized16 | Self::Log16 => Chunk::Short(words(scratch)?, Zigzag),
            Self::Quantized32 => Chunk::Int(words(scratch)?, Zigzag),
            Self::Quantized64 => Chunk::Long(words(scratch)?, Zigzag),
            Self::Fpx32 => Chunk::Fpx32(words(scratch)?),
            Self::Fpx64 => Chunk::Fpx64(words(scratch)?),
        })
    }

    /// # Safety
    /// Provide the complete initialized source cube and disjoint initialized
    /// scratch rectangle, aligned for the selected array and word types.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn encode_runs(
        self,
        transfer: Transfer<'_, impl Axes + ?Sized>,
        scale: f32,
        offset: f32,
        src: *const u8,
        dst: *mut u8,
    ) {
        // SAFETY: each pair uses the source and scratch types selected above.
        unsafe {
            let region = transfer.region;
            match (self, transfer.deltas) {
                (Self::Quantized16, true) => {
                    convert::<f32, i16, false>(transfer, src, dst, 1, |input, output| {
                        region.quantize(
                            input,
                            output,
                            |a, b| common::copy_float_to_int16_impl(a, b, scale, offset),
                            i16::wrapping_sub,
                        )
                    })
                }
                (Self::Quantized32, true) => {
                    convert::<f32, i32, false>(transfer, src, dst, 1, |input, output| {
                        region.quantize(
                            input,
                            output,
                            |a, b| common::copy_float_to_int32_impl(a, b, scale, offset),
                            i32::wrapping_sub,
                        )
                    })
                }
                (Self::Quantized16, _) => {
                    let kernel = conversion::om_common_copy_float_to_int16(scale, offset);
                    convert::<_, i16, false>(transfer, src, dst, 1, kernel)
                }
                (Self::Log16, _) => convert::<_, _, false>(transfer, src, dst, 1, |s, d| {
                    common::om_common_copy_float_to_int16_log10(s, d, scale)
                }),
                (Self::Quantized32, _) => {
                    let kernel = conversion::om_common_copy_float_to_int32(scale, offset);
                    convert::<_, i32, false>(transfer, src, dst, 1, kernel)
                }
                (Self::Quantized64, _) => {
                    let kernel = conversion::om_common_copy_double_to_int64(scale, offset);
                    convert::<_, i64, false>(transfer, src, dst, 1, kernel)
                }
                _ => convert::<MaybeUninit<u8>, _, false>(
                    transfer,
                    src,
                    dst,
                    usize::from(self.width()),
                    |s, d| d.copy_from_slice(s),
                ),
            }
        }
    }

    /// # Safety
    /// Supply an initialized scratch rectangle or None for a missing float
    /// chunk, and a disjoint writable cube. Both spans must be aligned.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub(crate) unsafe fn decode_runs(
        self,
        transfer: Transfer<'_, impl Axes + ?Sized>,
        scale: f32,
        offset: f32,
        src: Option<&[u8]>,
        dst: *mut u8,
    ) {
        // SAFETY: the encoding selects the destination type. Only selected
        // runs are written, and the rest of the cube may be uninitialized.
        unsafe {
            let region = transfer.region;
            let Some(src) = src else {
                let len = region.cube_len();
                return match self {
                    Self::Quantized16 | Self::Quantized32 | Self::Log16 | Self::Fpx32 => {
                        fill_runs(region, slice::from_raw_parts_mut(dst.cast(), len), f32::NAN)
                    }
                    Self::Quantized64 | Self::Fpx64 => {
                        fill_runs(region, slice::from_raw_parts_mut(dst.cast(), len), f64::NAN)
                    }
                    _ => unreachable!("missing values require a floating-point encoding"),
                };
            };
            let src = src.as_ptr();
            match (self, transfer.deltas) {
                (Self::Quantized16, true) => {
                    convert::<i16, _, true>(transfer, src, dst, 1, |input, output| {
                        if scale == 1. && offset == 0. {
                            region.reconstruct(input, output, i16::wrapping_add, |a, b| {
                                common::copy_int16_to_float_impl(a, b, 1., 0.)
                            })
                        } else {
                            region.reconstruct(input, output, i16::wrapping_add, |a, b| {
                                common::scaled_int16(a, b, scale, offset)
                            })
                        }
                    })
                }
                (Self::Quantized32, true) => {
                    convert::<i32, _, true>(transfer, src, dst, 1, |input, output| {
                        region.reconstruct(input, output, i32::wrapping_add, |a, b| {
                            common::copy_int32_to_float_impl(a, b, scale, offset)
                        })
                    })
                }
                (Self::Quantized16, _) => {
                    let kernel = conversion::om_common_copy_int16_to_float(scale, offset);
                    convert::<_, MaybeUninit<f32>, true>(transfer, src, dst, 1, kernel)
                }
                (Self::Log16, _) => {
                    convert::<_, MaybeUninit<f32>, true>(transfer, src, dst, 1, |s, d| {
                        common::restore_log10(s, d, scale)
                    })
                }
                (Self::Quantized32, _) => {
                    let kernel = conversion::om_common_copy_int32_to_float(scale, offset);
                    convert::<_, MaybeUninit<f32>, true>(transfer, src, dst, 1, kernel)
                }
                (Self::Quantized64, _) => {
                    let kernel = conversion::om_common_copy_int64_to_double(scale, offset);
                    convert::<_, MaybeUninit<f64>, true>(transfer, src, dst, 1, kernel)
                }
                _ => convert::<MaybeUninit<u8>, _, true>(
                    transfer,
                    src,
                    dst,
                    usize::from(self.width()),
                    |s, d| d.copy_from_slice(s),
                ),
            }
        }
    }
}

fn fill_runs<T: Copy>(region: &Region<impl Axes + ?Sized>, cube: &mut [MaybeUninit<T>], value: T) {
    region.for_each_run(|_, i, n| cube[i..i + n].fill(MaybeUninit::new(value)));
}

// SAFETY: the caller supplies disjoint aligned spans for the complete
// region. D must allow uninitialized elements on decode. Each element is
// one typed value for conversions or a whole word of bytes for raw copies.
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn convert<S, D, const DECODE: bool>(
    transfer: Transfer<'_, impl Axes + ?Sized>,
    src: *const u8,
    dst: *mut u8,
    units: usize,
    mut f: impl FnMut(&[S], &mut [D]),
) {
    let region = transfer.region;
    let (input, output) = if DECODE {
        (region.elements(), region.cube_len())
    } else {
        (region.cube_len(), region.elements())
    };
    // SAFETY: the encoding selects the primitive types and direction above.
    let (src, dst) = unsafe {
        (
            slice::from_raw_parts(src.cast(), input * units),
            slice::from_raw_parts_mut(dst.cast(), output * units),
        )
    };
    // A predictor spans the entire chunk. Its kernel walks the strided cube
    // itself so it can carry the previous row across run boundaries.
    if transfer.deltas {
        return f(src, dst);
    }
    // Keep slicing in the strided loop even when LLVM inlines the CPU kernel.
    region.for_each_run(
        #[inline(always)]
        |chunk, cube, n| {
            let (i, j) = if DECODE { (chunk, cube) } else { (cube, chunk) };
            f(
                &src[i * units..(i + n) * units],
                &mut dst[j * units..(j + n) * units],
            )
        },
    );
}

#[allow(unsafe_code)]
fn words<T: codec::Word>(buf: &mut [u8]) -> Result<&mut [T], OmError_t> {
    let ptr = buf.as_mut_ptr().cast::<T>();
    if !ptr.is_aligned() || !buf.len().is_multiple_of(size_of::<T>()) {
        return Err(OmError_t::ERROR_INVALID_PARAMETER);
    }
    // SAFETY: Word is sealed to padding-free unsigned primitives.
    // Every bit pattern is valid in both directions. The exclusive
    // reborrow covers the same aligned span of whole words.
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr, buf.len() / size_of::<T>()) })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests;
