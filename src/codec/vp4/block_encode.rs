//! Emit a single block of residuals using the stream's selected packer.
use super::selector::{select, Mode};
use super::{bytes, integer, layout_for, mask, packing, Error, Layout, Result, Word};

// Inlining through split and selection lets the stream target features
// apply to the portable loops without separate intrinsic implementations.
#[inline(always)]
pub(in crate::codec) fn encode_block_using<T: Word>(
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
    let (mode, b) = select(values);
    let code = if b == 64 { 63 } else { b };
    let bitmap_width = match mode {
        Mode::Plain => {
            *out.first_mut().ok_or(Error::InsufficientOutput)? = code;
            if b == 0 {
                return Ok(1);
            }
            return Ok(1 + pack(values, b, layout, &mut out[1..])?);
        }
        Mode::Equal => {
            let len = 1 + bytes(1, b);
            let out = out.get_mut(..len).ok_or(Error::InsufficientOutput)?;
            out[0] = 0xc0 | code;
            out[1..].copy_from_slice(&values[0].to_u64().to_le_bytes()[..len - 1]);
            return Ok(len);
        }
        Mode::Bitmap(e) => Some(e),
        Mode::Vbyte => None,
    };
    let mut low = [T::default(); 128];
    let mut high = [T::default(); 128];
    let mut bitmap = [0u8; 16];
    // Make the zero base constant so LLVM can discard unused u16 low words.
    let k = if T::BITS == 16 && b == 0 {
        split(values, 0, &mut low, &mut high, &mut bitmap)
    } else {
        split(values, b, &mut low, &mut high, &mut bitmap)
    };
    let low_len = bytes(values.len(), b);
    if let Some(e) = bitmap_width {
        let bitmap_len = values.len().div_ceil(8);
        let high_len = bytes(k, e);
        let len = 2 + bitmap_len + high_len + low_len;
        let out = out.get_mut(..len).ok_or(Error::InsufficientOutput)?;
        out[0] = 0x80 | b;
        out[1] = e;
        out[2..2 + bitmap_len].copy_from_slice(&bitmap[..bitmap_len]);
        pack(
            &high[..k],
            e,
            Layout::Horizontal,
            &mut out[2 + bitmap_len..],
        )?;
        // Width zero has no low payload. The split already guarantees
        // zero low parts, so the packer's fit check would just rescan them.
        if b != 0 {
            pack(
                &low[..values.len()],
                b,
                layout,
                &mut out[2 + bitmap_len + high_len..],
            )?;
        }
        Ok(len)
    } else {
        let scalar_len: usize = high[..k].iter().copied().map(integer::vbyte_len).sum();
        let raw_len = k * usize::from(T::BITS / 8);
        let escape = scalar_len > raw_len;
        let upper_len = if escape { 1 + raw_len } else { scalar_len };

        let len = 2 + low_len + upper_len + k;
        let out = out.get_mut(..len).ok_or(Error::InsufficientOutput)?;
        out[0] = 0x40 | b;
        out[1] = k as u8;
        if b != 0 {
            pack(&low[..values.len()], b, layout, &mut out[2..])?;
        }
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
    let full = values.len() == 128;
    let grouped = match T::BITS {
        16 => full,
        32 => cfg!(target_arch = "x86_64") || (cfg!(target_arch = "aarch64") && full),
        64 => cfg!(target_arch = "aarch64") && full,
        _ => false,
    };
    if grouped {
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
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(feature = "force-scalar")
        ))]
        if T::BITS == 16 {
            // SAFETY: this build requires NEON.
            #[allow(unsafe_code)]
            return unsafe { super::neon::compact(values, b, high, bitmap) };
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
fn gather_highs<T: Word>(values: &[T], b: u8, high: &mut [T; 128], bitmap: &[u8; 16]) -> usize {
    let mut k = 0;
    for_each_mark(bitmap, |i| {
        high[k] = T::from_u64(values[i].to_u64() >> b);
        k += 1;
    });
    k
}
