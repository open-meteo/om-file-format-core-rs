//! Bounded chunk and LUT codecs shared by OM readers and writers.
//! Callers establish initialized scratch and exact input and output spans.

use crate::codec;
use crate::format::types::{OmCompression_t, OmDataType_t, OmError_t, LUT_CHUNK_COUNT};
use codec::{vp4::Transform, Layout};
use core::mem::size_of;

mod encoding;
pub(crate) use encoding::Encoding;

/// Validate raw tags separately from their combination. The decoder must
/// check its buffers before rejecting a known but unsupported pair.
pub(crate) fn array_tags(
    data: u8,
    compression: u8,
) -> Result<(OmDataType_t, OmCompression_t), OmError_t> {
    Ok((
        OmDataType_t::try_from(data).map_err(|_| OmError_t::ERROR_INVALID_DATA_TYPE)?,
        OmCompression_t::try_from(compression)
            .map_err(|_| OmError_t::ERROR_INVALID_COMPRESSION_TYPE)?,
    ))
}

/// Validate the byte extent of an element count, returning the converted count.
pub(crate) fn span(count: u64, bytes: usize) -> Result<usize, OmError_t> {
    let count = usize::try_from(count).map_err(|_| OmError_t::ERROR_INVALID_PARAMETER)?;
    count
        .checked_mul(bytes)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(OmError_t::ERROR_INVALID_PARAMETER)?;
    Ok(count)
}

fn error(error: codec::Error) -> OmError_t {
    match error {
        // The table or chunk span was already bounded by the caller.
        // An incomplete stream inside that span is corrupt compressed data.
        codec::Error::Truncated | codec::Error::InvalidEncoding => {
            OmError_t::ERROR_DEFLATED_SIZE_MISMATCH
        }
        _ => OmError_t::ERROR_INVALID_PARAMETER,
    }
}

/// Codec-provided capacity shared by the sizing helper and raw encoder.
/// Four/eight-byte slots cover both integer and FPX streams.
pub(crate) fn compressed_capacity(count: u64, bytes: usize) -> Result<usize, OmError_t> {
    let n = span(count, bytes)?;
    let capacity = match bytes {
        1 => codec::vp4::max_encoded_len::<u8>(n),
        2 => codec::vp4::max_encoded_len::<u16>(n),
        4 => codec::fpx::max_encoded_len32(n),
        8 => codec::fpx::max_encoded_len64(n),
        _ => return Err(OmError_t::ERROR_INVALID_PARAMETER),
    }
    .map_err(error)?;
    if capacity > isize::MAX as usize {
        return Err(OmError_t::ERROR_INVALID_PARAMETER);
    }
    Ok(capacity)
}

/// A single, exclusive view of initialized chunk scratch. Both directions
/// use the same word type, transform, layout and 2D filter.
pub(crate) enum Chunk<'a> {
    Byte(&'a mut [u8], Transform),
    Short(&'a mut [u16], Transform),
    Int(&'a mut [u32], Transform),
    Long(&'a mut [u64], Transform),
    Fpx32(&'a mut [u32]),
    Fpx64(&'a mut [u64]),
}

impl Chunk<'_> {
    pub(crate) fn encode(&self, out: &mut [u8]) -> Result<usize, OmError_t> {
        use Layout::*;
        match self {
            Self::Byte(v, t) => codec::vp4::encode(v, Horizontal, *t, out),
            Self::Short(v, t) => codec::vp4::encode(v, Vertical128, *t, out),
            Self::Int(v, t) => codec::vp4::encode(v, Vertical128, *t, out),
            Self::Long(v, t) => codec::vp4::encode(v, Horizontal, *t, out),
            Self::Fpx32(v) => codec::fpx::encode32(v, 0, out),
            Self::Fpx64(v) => codec::fpx::encode64(v, 0, out),
        }
        .map_err(error)
    }

    pub(crate) fn decode(&mut self, input: &[u8]) -> Result<usize, OmError_t> {
        use Layout::*;
        match self {
            Self::Byte(v, t) => codec::vp4::decode(input, Horizontal, *t, v),
            Self::Short(v, t) => codec::vp4::decode(input, Vertical128, *t, v),
            Self::Int(v, t) => codec::vp4::decode(input, Vertical128, *t, v),
            Self::Long(v, t) => codec::vp4::decode(input, Horizontal, *t, v),
            Self::Fpx32(v) => codec::fpx::decode32(input, 0, v),
            Self::Fpx64(v) => codec::fpx::decode64(input, 0, v),
        }
        .map_err(error)
    }

    // For a single selected column, only its vertical prefix through the
    // last selected element contributes, including all preceding planes.
    pub(crate) fn reconstruct(&mut self, width: usize, column_end: Option<usize>) {
        if let (Self::Short(words, _), Some(last)) = (&mut *self, column_end) {
            let mut sum = 0u16;
            for value in words[last % width..=last].iter_mut().step_by(width) {
                sum = sum.wrapping_add(*value);
                *value = sum;
            }
        } else {
            self.filter::<true>(width);
        }
    }

    // Wrapping deltas are identical on signed and unsigned words.
    pub(crate) fn filter<const DECODE: bool>(&mut self, width: usize) {
        use crate::delta2d::transform;
        macro_rules! delta {
            ($words:expr) => {
                transform::<_, DECODE>($words, width, |a, b| {
                    if DECODE {
                        a.wrapping_add(b)
                    } else {
                        a.wrapping_sub(b)
                    }
                })
            };
        }
        match self {
            Self::Byte(v, _) => delta!(v),
            Self::Short(v, _) => delta!(v),
            Self::Int(v, _) => delta!(v),
            Self::Long(v, _) => delta!(v),
            Self::Fpx32(v) => transform::<_, DECODE>(v, width, |a, b| a ^ b),
            Self::Fpx64(v) => transform::<_, DECODE>(v, width, |a, b| a ^ b),
        }
    }
}

#[cfg(any(test, target_arch = "wasm32"))]
/// Per-batch state. Only initialize the full scratch array on fallback.
#[derive(Default)]
pub(crate) struct LutSlot<'a> {
    values: Option<[u64; LUT_CHUNK_COUNT as usize]>,
    cursor: Option<codec::vp4::delta_cursor::Cursor<'a>>,
}

#[cfg(any(test, target_arch = "wasm32"))]
impl<'a> LutSlot<'a> {
    // Keep the parser out of the per-entry lookup loop.
    #[inline(never)]
    pub(crate) fn load(
        &mut self,
        input: &'a [u8],
        count: usize,
        position: usize,
    ) -> Result<u64, OmError_t> {
        self.cursor =
            codec::vp4::delta_cursor::Cursor::parse(input, count, position).map_err(error)?;
        if let Some(cursor) = &self.cursor {
            return Ok(cursor.value());
        }
        #[expect(
            clippy::unnecessary_lazy_evaluations,
            reason = "only zero 512 bytes once when multiple slots fall back in a batch"
        )]
        let values = self
            .values
            .get_or_insert_with(|| [0; LUT_CHUNK_COUNT as usize]);
        decode_lut(input, &mut values[..count])?;
        Ok(values[position])
    }

    #[inline]
    pub(crate) fn advance(&mut self, position: usize) -> u64 {
        if let Some(cursor) = &mut self.cursor {
            return cursor.advance(position);
        }
        self.values.as_ref().unwrap()[position]
    }
}

/// Decode a LUT slot without consuming its permitted trailing padding.
#[inline]
pub(crate) fn decode_lut(input: &[u8], output: &mut [u64]) -> Result<usize, OmError_t> {
    codec::vp4::decode(input, Layout::Horizontal, Transform::Delta, output).map_err(error)
}

pub(crate) fn encode_lut(input: &[u64], output: &mut [u8]) -> Result<usize, OmError_t> {
    codec::vp4::encode(input, Layout::Horizontal, Transform::Delta, output).map_err(error)
}

// VP4 bounds each u64 by its raw bytes plus one control byte. The
// ABI sizing function also reserves space outside the encoded slots.
const LUT_SLOT_CAPACITY: usize = LUT_CHUNK_COUNT as usize * (size_of::<u64>() + 1);

/// Native callers need only the padded slots, without the ABI reserve.
pub(crate) fn lut_size(values: &[u64]) -> Result<usize, OmError_t> {
    let mut scratch = [0u8; LUT_SLOT_CAPACITY];
    let mut max = 0;
    for slot in values.chunks(LUT_CHUNK_COUNT as usize) {
        max = max.max(encode_lut(slot, &mut scratch)?);
    }
    max.checked_mul(values.len().div_ceil(LUT_CHUNK_COUNT as usize))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(OmError_t::ERROR_INVALID_PARAMETER)
}

// LutWriter supplies its measured span. The ABI validates the supplied
// capacity before initializing any output, including the first slot.
#[inline]
pub(crate) fn write_lut(values: &[u64], output: &mut [u8]) -> Result<(), OmError_t> {
    let slots = values.len().div_ceil(LUT_CHUNK_COUNT as usize);
    debug_assert!(slots > 0 && !output.is_empty() && output.len().is_multiple_of(slots));
    let slot_len = output.len() / slots;
    for (slot, dest) in values
        .chunks(LUT_CHUNK_COUNT as usize)
        .zip(output.chunks_mut(slot_len))
    {
        let n = encode_lut(slot, dest)?;
        dest[n..].fill(0);
    }
    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod lut_tests;
