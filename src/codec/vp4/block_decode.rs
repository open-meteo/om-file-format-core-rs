//! Integer block decoding, optionally fusing unpacking, exception application
//! and reconstruction. The arch module selects target kernels.
//!
//! Specializations depend on wire shape, type and transform. Other blocks
//! use the shared bounded parser and selected reconstruction kernel.
use super::bitmap::{parse_bitmap, BitmapBlock};
use super::vbyte::{parse_vbyte, VbyteBlock};
use super::*;

#[inline]
pub(in crate::codec) fn decode_block_using<T: Word>(
    input: &[u8],
    layout: Layout,
    output: &mut [T],
    unpack: impl Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize>,
) -> Result<usize> {
    if output.len() > 128 {
        return Err(Error::InvalidParameter);
    }
    let layout = layout_for::<T>(layout, output.len())?;
    if output.is_empty() {
        return Ok(0);
    }
    let header = *input.first().ok_or(Error::Truncated)?;
    let mode = header >> 6;
    let code = header & 63;
    let b = if T::BITS == 64 && code == 63 && (mode == 0 || mode == 3) {
        64
    } else {
        code
    };
    if b > T::BITS {
        return Err(Error::InvalidEncoding);
    }
    match mode {
        0 => Ok(1 + unpack(&input[1..], b, layout, output)?),
        3 => {
            let len = 1 + bytes(1, b);
            let data = input.get(1..len).ok_or(Error::Truncated)?;
            let mut word = [0u8; 8];
            word[..data.len()].copy_from_slice(data);
            let value = u64::from_le_bytes(word);
            if bits(value) > b {
                return Err(Error::InvalidEncoding);
            }
            output.fill(T::from_u64(value));
            Ok(len)
        }
        2 => {
            let block = parse_bitmap::<T>(input, b, output.len())?;
            block.decode::<T>(b, layout, output, unpack)
        }
        1 => {
            let mut high = [T::default(); 128];
            let block = parse_vbyte(input, b, output.len(), &mut high)?;
            unpack(block.low, block.width, layout, output)?;
            for (&position, &upper) in block.positions.iter().zip(block.high.iter()) {
                let value = &mut output[usize::from(position)];
                *value = T::from_u64(value.to_u64() | (upper.to_u64() << block.width));
            }
            Ok(block.consumed)
        }
        _ => unreachable!(),
    }
}

impl BitmapBlock<'_> {
    // Always restore the low words before applying short exceptions. A
    // declined fused scan may already have written speculative results.
    // Wider exceptions are validated in scratch before touching output.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(in crate::codec) fn decode<T: Word>(
        self,
        b: u8,
        layout: Layout,
        output: &mut [T],
        unpack: impl Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize>,
    ) -> Result<usize> {
        let BitmapBlock {
            e,
            bitmap,
            upper,
            low,
            k,
            consumed: len,
        } = self;
        if e <= 8 {
            unpack(low, b, layout, output)?;
            self.merge(b, output)?;
            return Ok(len);
        }
        // Nonzero padding lets validation cover complete groups even when
        // the final group has only one exception.
        let mut high = [T::from_u64(1); 128];
        unpack(upper, e, Layout::Horizontal, &mut high[..k])?;
        let invalid = if T::BITS == 32 {
            high[..k.next_multiple_of(16)]
                .iter()
                .map(|v| v.to_u64() as u32)
                .fold(u32::MAX, u32::min)
                == 0
        } else {
            high[..k]
                .iter()
                .fold(false, |bad, v| bad | (v.to_u64() == 0))
        };
        if invalid {
            return Err(Error::InvalidEncoding);
        }
        unpack(low, b, layout, output)?;
        let mut j = 0;
        for (byte_index, &byte) in bitmap.iter().enumerate() {
            let mut marked = byte;
            while marked != 0 {
                let i = byte_index * 8 + marked.trailing_zeros() as usize;
                let value = &mut output[i];
                *value = T::from_u64(value.to_u64() | (high[j].to_u64() << b));
                j += 1;
                marked &= marked - 1;
            }
        }
        Ok(len)
    }
}

/// Decode residuals before applying the predictor. Also used for replay:
/// an invalid bitmap may leave some residuals in the caller's destination.
#[inline]
pub(super) fn ordinary<T: Word, const MODE: u8>(
    input: &[u8],
    layout: Layout,
    output: &mut [T],
    previous: u64,
    unpack: impl Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize>,
    reconstruct: impl FnOnce(&mut [T], u64) -> u64,
) -> Result<(usize, u64)> {
    let used = decode_block_using(input, layout, output, unpack)?;
    let carry = if MODE == PLAIN {
        previous
    } else {
        reconstruct(output, previous)
    };
    Ok((used, carry))
}

// A validated width-zero block changes the running value only at exceptions
// (Delta1 also increments at every position). Fill those intervening runs
// directly instead of materializing and scanning a complete residual block.
#[inline(always)]
fn reconstruct_zero_vbyte<T: Word, const TRANSFORM: u8>(
    block: &VbyteBlock<'_, '_, T>,
    output: &mut [T],
    mut previous: u64,
) -> u64 {
    let mut start = 0;
    for (&position, &residual) in block.positions.iter().zip(block.high) {
        let position = usize::from(position);

        if TRANSFORM == DELTA1 {
            for value in &mut output[start..position] {
                previous = T::from_u64(previous.wrapping_add(1)).to_u64();
                *value = T::from_u64(previous);
            }
        } else {
            fill_run(output, start, position, T::from_u64(previous));
        }
        let value = T::from_u64(previous.wrapping_add(difference::<TRANSFORM>(residual.to_u64())));
        previous = value.to_u64();
        if TRANSFORM == DELTA1 {
            output[position] = value;
            start = position + 1;
        } else {
            // Delta and Zigzag remain constant from this exception through
            // the next run. Include the exception in that fill, avoiding a
            // separate store and output bounds check for each exception.
            start = position;
        }
    }
    if TRANSFORM == DELTA1 {
        for value in &mut output[start..] {
            previous = T::from_u64(previous.wrapping_add(1)).to_u64();
            *value = T::from_u64(previous);
        }
    } else {
        fill_short_run(&mut output[start..], T::from_u64(previous));
    }
    previous
}

// Equal-valued first/last groups may overlap safely. Fixed-size copies avoid
// a group loop plus scalar remainder for the common short u16 runs, while
// every written element remains inside the exact run slice.
#[inline(always)]
pub(super) fn fill_short_run<T: Word>(run: &mut [T], value: T) {
    let len = run.len();
    match len {
        0 => {}
        1 => run[0] = value,
        2..=3 => {
            run[..2].copy_from_slice(&[value; 2]);
            run[len - 2..].copy_from_slice(&[value; 2]);
        }
        4..=7 => {
            run[..4].copy_from_slice(&[value; 4]);
            run[len - 4..].copy_from_slice(&[value; 4]);
        }
        8..=16 => {
            run[..8].copy_from_slice(&[value; 8]);
            run[len - 8..].copy_from_slice(&[value; 8]);
        }
        _ => run.fill(value),
    }
}

// Runs are emitted in order after validating the entire block. A fixed
// store can cover later runs: their own stores replace those values before
// the caller sees the block. Never store beyond the exact output slice.
#[inline(always)]
fn fill_run<T: Word>(output: &mut [T], start: usize, end: usize, value: T) {
    if arch::FILL_RUN_16 && start + 16 <= output.len() {
        output[start..start + 16].copy_from_slice(&[value; 16]);
        if start + 16 < end {
            output[start + 16..end].fill(value);
        }
    } else {
        fill_short_run(&mut output[start..end], value);
    }
}

// Plain horizontal u64 deltas in the common LUT widths. Leave other block
// types and truncated streams to the ordinary decoder.
#[inline]
pub(super) fn delta<T: Word>(input: &[u8], output: &mut [T], mut previous: u64) -> FusedResult {
    let &width @ 8..=12 = input.first()? else {
        return None;
    };
    let end = 1 + bytes(output.len(), width);
    let wire = input.get(1..end)?;
    let emit = |delta: u64| {
        previous = previous.wrapping_add(delta);
        T::from_u64(previous)
    };
    match width {
        8 => packing::unpack_with::<T, 8>(wire, output, emit),
        9 => packing::unpack_with::<T, 9>(wire, output, emit),
        10 => packing::unpack_with::<T, 10>(wire, output, emit),
        11 => packing::unpack_with::<T, 11>(wire, output, emit),
        12 => packing::unpack_with::<T, 12>(wire, output, emit),
        _ => unreachable!(),
    }
    Some(Ok((end, previous)))
}

#[inline(always)]
pub(super) fn simple<T: Word, const TRANSFORM: u8>(
    input: &[u8],
    output: &mut [T],
    mut previous: u64,
    sparse_high: &mut [T; 128],
) -> FusedResult {
    if matches!(T::BITS, 16 | 32) && TRANSFORM != PLAIN && input.first() == Some(&0x40) {
        let high = sparse_high;
        let block = match parse_vbyte(input, 0, output.len(), high) {
            Ok(block) => block,
            Err(e) => return Some(Err(e)),
        };
        previous = reconstruct_zero_vbyte::<T, TRANSFORM>(&block, output, previous);
        return Some(Ok((block.consumed, previous)));
    }
    // A plain width-zero block represents only zero residuals. Reconstruct
    // directly, including short blocks, without writing and rereading zeros.
    if input.first() == Some(&0) {
        if TRANSFORM == DELTA1 {
            for value in output {
                previous = previous.wrapping_add(1);
                *value = T::from_u64(previous);
            }
        } else {
            output.fill(T::from_u64(previous));
        }
        return Some(Ok((1, previous)));
    }

    None
}
