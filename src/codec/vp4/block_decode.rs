//! Integer block decoding, optionally fusing unpacking, exception application
//! and reconstruction. Stream traversal and ISA selection live in the parent.
//!
//! Specializations depend on wire shape, type and transform. Other blocks
//! use the shared bounded parser and selected reconstruction kernel.
use super::bitmap::{parse_bitmap, BitmapBlock};
use super::vbyte::{parse_vbyte, VbyteBlock};
use super::*;

#[inline]
pub(in crate::codec) fn decode_block_using<T: Word, const AVX2: bool>(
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
            #[cfg(all(
                target_arch = "wasm32",
                target_feature = "simd128",
                not(feature = "force-scalar")
            ))]
            if T::BITS == 16
                && output.len() == 128
                && wasm::bitmap::<T, false>(&block, b, layout, output, 0)?.is_some()
            {
                return Ok(block.consumed);
            }
            block.decode::<T, AVX2>(b, layout, output, unpack)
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
    pub(in crate::codec) fn decode<T: Word, const AVX2: bool>(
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
            #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
            if AVX2
                && T::BITS == 16
                && b == 0
                && output.len() == 128
                && (2..=4).contains(&e)
                && bitmap_x86::expand_u16(bitmap, upper, e, output)
            {
                return Ok(len);
            }
            unpack(low, b, layout, output)?;
            #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
            if AVX2 && T::BITS == 32 && output.len() == 128 && k >= 32 {
                match e {
                    2 => {
                        bitmap_x86::merge_u32::<T, 2>(bitmap, upper, b, output)?;
                        return Ok(len);
                    }
                    3 => {
                        bitmap_x86::merge_u32::<T, 3>(bitmap, upper, b, output)?;
                        return Ok(len);
                    }
                    _ => {}
                }
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                not(feature = "force-scalar")
            ))]
            if T::BITS == 16 && output.len() == 128 && (2..=4).contains(&e) && upper.len() >= 8 {
                // SAFETY: this build requires NEON.
                #[allow(unsafe_code)]
                if unsafe { neon::expand(bitmap, upper, e, b, output) } {
                    return Ok(len);
                }
                // Replay a zero upper through the scalar merger for exact partial output.
                unpack(low, b, layout, output)?;
            }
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
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(feature = "force-scalar")
        ))]
        if T::BITS == 32 && b == 0 && output.len() == 128 {
            // SAFETY: this build requires NEON.
            #[allow(unsafe_code)]
            unsafe {
                neon::expand_u32(bitmap, &high, output)
            };
            return Ok(len);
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

/// Operation-selected helpers. Concrete function/closure types allow LLVM to
/// specialize fusion and fallback together without a virtual backend table.
pub(super) struct Kernels<U, R, F> {
    pub unpack: U,
    pub reconstruct: R,
    pub fused: Option<F>,
}

impl<U, R, F> Kernels<U, R, F> {
    /// Decode one nonempty block (at most 128 values), returning bytes and carry.
    /// Scratch is initialized lazily and reused by the stream. Output may be
    /// partially modified on error, like the public `decode` operation.
    // Inline into the stream loop to keep short run fills next to extraction.
    #[inline(always)]
    pub(super) fn decode<T: Word, const TRANSFORM: u8, const AVX2: bool>(
        &self,
        input: &[u8],
        layout: Layout,
        output: &mut [T],
        mut previous: u64,
        sparse_high: &mut Option<[T; 128]>,
    ) -> Result<(usize, u64)>
    where
        U: Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize>,
        R: Fn(&mut [T], u64) -> u64,
        F: Fn(&[u8], &mut [T], u64) -> FusedResult,
    {
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        let fused = TRANSFORM == ZIGZAG && T::BITS == 16 && layout == Layout::Vertical128;
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        ))]
        if T::BITS == 32
            && TRANSFORM == DELTA
            && output.len() == 128
            && input.starts_with(&[0x80, 32])
        {
            let (used, carry) = bitmap_runs(
                input,
                output,
                previous as u32,
                u32::wrapping_add,
                |block, output| {
                    block.decode::<T, AVX2>(0, layout, output, &self.unpack)?;
                    Ok((self.reconstruct)(output, previous) as u32)
                },
            )?;
            return Ok((used, carry.into()));
        }
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        ))]
        if T::BITS == 16 && TRANSFORM == ZIGZAG && output.len() == 128 {
            if let Some(&header @ 0x80..=0x82) = input.first() {
                let b = header & 63;
                let block = parse_bitmap::<T>(input, b, 128)?;
                if let Some(carry) = wasm::bitmap::<T, true>(&block, b, layout, output, previous)? {
                    return Ok((block.consumed, carry));
                }
                let used = block.decode::<T, AVX2>(b, layout, output, &self.unpack)?;
                return Ok((used, (self.reconstruct)(output, previous)));
            }
        }
        if T::BITS == 16 && TRANSFORM != PLAIN && input.first() == Some(&0x40) {
            let high = sparse_high.get_or_insert_with(|| [T::default(); 128]);
            let block = parse_vbyte(input, 0, output.len(), high)?;
            previous = reconstruct_zero_vbyte::<T, TRANSFORM>(&block, output, previous);
            return Ok((block.consumed, previous));
        }
        if let Some(decode) = &self.fused {
            if let Some(result) = decode(input, output, previous) {
                return result;
            }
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
            return Ok((1, previous));
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if fused && output.len() == 128 && input.first() == Some(&2) {
            let wire = input.get(1..33).ok_or(Error::Truncated)?;
            previous = reconstruction_x86::plain2(wire, output, previous);
            return Ok((33, previous));
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if TRANSFORM == ZIGZAG
            && T::BITS == 32
            && layout == Layout::Vertical128
            && output.len() == 128
        {
            if input.first() == Some(&0x42) {
                let high = sparse_high.get_or_insert_with(|| [T::default(); 128]);
                let block = parse_vbyte(input, 2, output.len(), high)?;
                previous = reconstruction_x86::sparse_u32::<T, AVX2>(&block, output, previous);
                return Ok((block.consumed, previous));
            }
            // Check the full wire span before the fused kernel can modify output.
            if let Some(&width @ (2 | 5 | 32)) = input.first() {
                let end = 1 + usize::from(width) * 16;
                let wire = input.get(1..end).ok_or(Error::Truncated)?;
                previous = match width {
                    2 => reconstruction_x86::plain_u32::<T, 2, AVX2>(wire, output, previous),
                    5 => reconstruction_x86::plain_u32::<T, 5, AVX2>(wire, output, previous),
                    32 => reconstruction_x86::plain_u32::<T, 32, AVX2>(wire, output, previous),
                    _ => unreachable!(),
                };
                return Ok((end, previous));
            }
        }
        let consumed = decode_block_using::<T, AVX2>(input, layout, output, &self.unpack)?;
        if TRANSFORM != PLAIN {
            previous = (self.reconstruct)(output, previous);
        }
        Ok((consumed, previous))
    }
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
    if cfg!(all(
        any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ),
        not(feature = "force-scalar")
    )) && start + 16 <= output.len()
    {
        output[start..start + 16].copy_from_slice(&[value; 16]);
        if start + 16 < end {
            output[start + 16..end].fill(value);
        }
    } else {
        fill_short_run(&mut output[start..end], value);
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(in crate::codec) fn bitmap_runs<T: Word>(
    input: &[u8],
    output: &mut [T],
    previous: u32,
    combine: impl Fn(u32, u32) -> u32,
    dense: impl FnOnce(BitmapBlock<'_>, &mut [T]) -> Result<u32>,
) -> Result<(usize, u32)> {
    // Only zero low bits make unmarked positions repeat the predictor.
    // Leave dense maps to the regular vector reconstruction path.
    debug_assert_eq!(input.first(), Some(&0x80));
    debug_assert_eq!(output.len(), 128);
    let block = parse_bitmap::<u32>(input, 0, 128)?;
    if block.k > 32 {
        return Ok((block.consumed, dense(block, output)?));
    }

    // Validate all highs before writing anything. Full-width exceptions
    // already have the required representation, even on unaligned input.
    let carry = if block.e == 32 {
        let words = block.upper.as_chunks::<4>().0;
        if words.contains(&[0; 4]) {
            return Err(Error::InvalidEncoding);
        }
        expand_runs(
            block.bitmap,
            output,
            previous,
            words.iter().map(|&v| u32::from_le_bytes(v)),
            combine,
        )
    } else {
        let mut scratch = [0u32; 32];
        let words = &mut scratch[..block.k];
        packing::unpack_portable(block.upper, block.e, Layout::Horizontal, words)?;
        if words.contains(&0) {
            return Err(Error::InvalidEncoding);
        }
        expand_runs(
            block.bitmap,
            output,
            previous,
            words.iter().copied(),
            combine,
        )
    };
    Ok((block.consumed, carry))
}

#[inline]
fn expand_runs<T: Word>(
    bitmap: &[u8],
    output: &mut [T],
    mut value: u32,
    mut values: impl Iterator<Item = u32>,
    combine: impl Fn(u32, u32) -> u32,
) -> u32 {
    let mut start = 0;
    for (i, &bits) in bitmap.as_chunks::<8>().0.iter().enumerate() {
        let mut mask = u64::from_le_bytes(bits);
        while mask != 0 {
            let position = i * 64 + mask.trailing_zeros() as usize;
            fill_run(output, start, position, T::from_u64(value.into()));
            // parse_bitmap counts the set bits to size the high stream.
            value = combine(value, values.next().expect("one high per set bit"));
            start = position;
            mask &= mask - 1;
        }
    }
    fill_short_run(&mut output[start..], T::from_u64(value.into()));
    value
}

// Horizontal u64 deltas in the common LUT widths. Leave other block
// types and truncated streams to the ordinary decoder.
#[inline]
pub(super) fn delta<T: Word>(input: &[u8], output: &mut [T], mut previous: u64) -> FusedResult {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(feature = "force-scalar")
    ))]
    if input.first() == Some(&0x88) {
        return wasm::delta8(input, output, previous);
    }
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
