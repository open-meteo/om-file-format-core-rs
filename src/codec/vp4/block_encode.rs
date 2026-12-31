//! Emit a single block of residuals using the stream's selected packer.
use super::arch;
use super::selector::{select, Mode};
use super::{bytes, integer, layout_for, mask, packing, Error, Layout, Result, Word};

use crate::codec::rows::{source, Simd};

trait BlockWriter<T: Word> {
    fn pack(&self, values: &[T], b: u8, layout: Layout, out: &mut [u8]) -> Result<usize>;
    #[inline(always)]
    fn split(&self, values: &[T], b: u8, scratch: &mut Encoder<T>, bitmap: &mut [u8; 16]) -> usize {
        split(values, b, &mut scratch.low, &mut scratch.high, bitmap)
    }
}

struct Rows<'a, T, B>(B, &'a [T; 128]);

impl<T: Word, B: Simd<T>> BlockWriter<T> for Rows<'_, T, B> {
    #[inline(always)]
    fn pack(&self, v: &[T], b: u8, layout: Layout, out: &mut [u8]) -> Result<usize> {
        source::pack_block(self.0, v, b, layout, out)
    }

    #[inline(always)]
    fn split(&self, values: &[T], b: u8, scratch: &mut Encoder<T>, bitmap: &mut [u8; 16]) -> usize {
        let Encoder { low, high } = scratch;
        if B::DIRECT {
            source::split(self.0, self.1, values.len(), b, low, high, bitmap)
        } else {
            split(values, b, low, high, bitmap)
        }
    }
}

impl<T: Word> BlockWriter<T> for packing::Packer<T> {
    #[inline(always)]
    fn pack(&self, values: &[T], b: u8, layout: Layout, out: &mut [u8]) -> Result<usize> {
        self(values, b, layout, out)
    }
}

// Inlining through split and selection lets the stream target features
// apply to the portable loops without separate intrinsic implementations.
#[inline(always)]
pub(super) fn encode_selected<T: Word>(
    values: &[T],
    layout: Layout,
    out: &mut [u8],
    pack: packing::Packer<T>,
) -> Result<usize> {
    if values.len() > 128 {
        return Err(Error::InvalidParameter);
    }
    let layout = layout_for::<T>(layout, values.len())?;
    if values.is_empty() {
        return Ok(0);
    }
    Encoder::new().emit(values, layout, out, select(values), pack)
}

/// Only initialized prefixes participate in the wire representation. Reuse
/// both buffers across the stream, including when a short block follows a full one.
pub(in crate::codec) struct Encoder<T> {
    low: [T; 128],
    high: [T; 128],
}

impl<T: Word> Encoder<T> {
    pub(in crate::codec) fn new() -> Self {
        Self {
            low: [T::default(); 128],
            high: [T::default(); 128],
        }
    }

    // A single WASM block writer serves all predictors, including FPX32.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub(in crate::codec) fn encode_rows<B: Simd<T>>(
        &mut self,
        cpu: B,
        words: &[T; 128],
        len: usize,
        layout: Layout,
        summary: source::Summary,
        out: &mut [u8],
    ) -> Result<usize> {
        let values = &words[..len];
        let choice = super::selector::select_known(values, summary);
        let layout = if len == 128 {
            layout
        } else {
            Layout::Horizontal
        };
        self.emit(values, layout, out, choice, Rows(cpu, words))
    }

    #[inline(always)]
    fn emit(
        &mut self,
        values: &[T],
        layout: Layout,
        out: &mut [u8],
        (mode, b): (Mode, u8),
        writer: impl BlockWriter<T>,
    ) -> Result<usize> {
        let code = if b == 64 { 63 } else { b };
        let low_len = bytes(values.len(), b);
        let (low, offset, len) = match mode {
            Mode::Plain => {
                *out.first_mut().ok_or(Error::InsufficientOutput)? = code;
                (values, 1, 1 + low_len)
            }
            Mode::Equal => {
                let len = 1 + bytes(1, b);
                let out = out.get_mut(..len).ok_or(Error::InsufficientOutput)?;
                out[0] = 0xc0 | code;
                out[1..].copy_from_slice(&values[0].to_u64().to_le_bytes()[..len - 1]);
                return Ok(len);
            }
            Mode::Bitmap(e) => {
                let mut bitmap = [0; 16];
                let k = writer.split(values, b, self, &mut bitmap);
                let start = 2 + values.len().div_ceil(8);
                let offset = start + bytes(k, e);
                let len = offset + low_len;
                let out = out.get_mut(..len).ok_or(Error::InsufficientOutput)?;
                out[0] = 0x80 | b;
                out[1] = e;
                out[2..start].copy_from_slice(&bitmap[..start - 2]);
                writer.pack(
                    &self.high[..k],
                    e,
                    Layout::Horizontal,
                    &mut out[start..offset],
                )?;
                (&self.low[..values.len()], offset, len)
            }
            Mode::Vbyte => {
                let mut bitmap = [0; 16];
                let k = writer.split(values, b, self, &mut bitmap);
                let high = &self.high;
                let scalar_len: usize = high[..k].iter().copied().map(integer::vbyte_len).sum();
                let raw_len = k * usize::from(T::BITS / 8);
                let escape = scalar_len > raw_len;
                let upper_len = if escape { 1 + raw_len } else { scalar_len };
                let len = 2 + low_len + upper_len + k;
                let out = out.get_mut(..len).ok_or(Error::InsufficientOutput)?;
                out[0] = 0x40 | b;
                out[1] = k as u8;
                let mut offset = 2 + low_len;
                if escape {
                    out[offset] = 0xff;
                    offset += 1;
                    let word_len = usize::from(T::BITS / 8);
                    for &value in &high[..k] {
                        out[offset..offset + word_len]
                            .copy_from_slice(&value.to_u64().to_le_bytes()[..word_len]);
                        offset += word_len;
                    }
                } else {
                    for &value in &high[..k] {
                        offset += integer::encode_vbyte(value, &mut out[offset..])?;
                    }
                }
                // Emit the marked positions in wire order. Split sets exactly
                // k bits and leaves all positions beyond a short block clear.
                for_each_mark(&bitmap, |position| {
                    out[offset] = position as u8;
                    offset += 1;
                });
                (&self.low[..values.len()], 2, len)
            }
        };
        if b != 0 {
            writer.pack(low, b, layout, &mut out[offset..])?;
        }
        Ok(len)
    }
}

#[inline(always)]
pub(super) fn split<T: Word>(
    values: &[T],
    b: u8,
    low: &mut [T; 128],
    high: &mut [T; 128],
    bitmap: &mut [u8; 16],
) -> usize {
    bitmap.fill(0);
    let low_mask = if b == 0 { 0 } else { mask(b) };
    // Form complete map bytes independently so building the lows has no
    // data-dependent stores. Compact the marked words in wire order.
    if arch::grouped_bitmap::<T>(values.len() == 128) {
        for ((group, dest), byte) in values
            .as_chunks::<8>()
            .0
            .iter()
            .zip(low.as_chunks_mut::<8>().0)
            .zip(bitmap.iter_mut())
        {
            let mut marked = 0;
            for i in 0..8 {
                let value = group[i].to_u64();
                dest[i] = T::from_u64(value & low_mask);
                marked |= u8::from(group[i] != dest[i]) << i;
            }
            *byte = marked;
        }
        let start = values.len() / 8 * 8;
        for i in start..values.len() {
            low[i] = T::from_u64(values[i].to_u64() & low_mask);
            bitmap[i / 8] |= u8::from(values[i] != low[i]) << (i % 8);
        }
        return gather_highs(values, b, high, bitmap);
    }
    let mut k = 0;
    for (i, &value) in values.iter().enumerate() {
        let value = value.to_u64();
        low[i] = T::from_u64(value & low_mask);
        let upper = value >> b;
        if upper != 0 {
            high[k] = T::from_u64(upper);
            k += 1;
            bitmap[i / 8] |= 1 << (i % 8);
        }
    }
    k
}

// A short block leaves every bit past its last value clear. Both the high
// words and explicit variable-byte positions must follow this same order.
#[inline]
fn for_each_mark(bitmap: &[u8; 16], mut visit: impl FnMut(usize)) {
    for (group, &bytes) in bitmap.as_chunks::<8>().0.iter().enumerate() {
        let mut marked = u64::from_le_bytes(bytes);
        while marked != 0 {
            visit(group * 64 + marked.trailing_zeros() as usize);
            marked &= marked - 1;
        }
    }
}

#[inline]
pub(super) fn gather_highs<T: Word>(
    values: &[T],
    b: u8,
    high: &mut [T; 128],
    bitmap: &[u8; 16],
) -> usize {
    let mut k = 0;
    for_each_mark(bitmap, |i| {
        high[k] = T::from_u64(values[i].to_u64() >> b);
        k += 1;
    });
    k
}
