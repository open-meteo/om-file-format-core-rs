//! Integer block decoding, optionally fusing unpacking, exception application
//! and reconstruction. Stream traversal and ISA selection live in the parent.
//!
//! Specializations depend only on wire shape, type and transform, never on the
//! OM caller. Unhandled shapes use the same bounded block parser and selected
//! reconstruction kernel. Keep measured run-fill and SIMD paths here rather
//! than adding consumer-specific decoders.
use super::*;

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
    // Flatten this boundary before optimizing the measured inner helpers.
    // A normal inline hint lets LLVM outline short run fills after extraction.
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
        F: Fn(&[u8], &mut [T], u64) -> Option<Result<(usize, u64)>>,
    {
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        let fused = TRANSFORM == 3 && T::BITS == 16 && layout == Layout::Vertical128;
        // Restrict this run-fill optimization to the measured u16 path.
        // The type/transform conditions disappear from specialized hot loops.
        if T::BITS == 16 && TRANSFORM != 0 && input.first() == Some(&0x40) {
            let high = sparse_high.get_or_insert_with(|| [T::default(); 128]);
            let block = parse_mode1(input, 0, output.len(), high)?;
            previous = reconstruct_zero_mode1::<T, TRANSFORM>(&block, output, previous);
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
            if TRANSFORM == 2 {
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
        if TRANSFORM == 3 && T::BITS == 32 && layout == Layout::Vertical128 && output.len() == 128 {
            if input.first() == Some(&0x42) {
                let high = sparse_high.get_or_insert_with(|| [T::default(); 128]);
                let block = parse_mode1(input, 2, output.len(), high)?;
                previous = reconstruction_x86::sparse_u32::<T, AVX2>(&block, output, previous);
                return Ok((block.consumed, previous));
            }
            // Measured stream families concentrate plain blocks at these widths.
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
        if TRANSFORM != 0 {
            previous = (self.reconstruct)(output, previous);
        }
        Ok((consumed, previous))
    }
}

// A validated width-zero block changes the running value only at exceptions
// (Delta1 also increments at every position). Fill those intervening runs
// directly instead of materializing and scanning a complete residual block.
#[inline(always)]
fn reconstruct_zero_mode1<T: Word, const TRANSFORM: u8>(
    block: &Mode1<'_, '_, T>,
    output: &mut [T],
    mut previous: u64,
) -> u64 {
    let mut start = 0;
    for (&position, &residual) in block.positions.iter().zip(block.high) {
        let position = usize::from(position);
        let run = &mut output[start..position];
        if TRANSFORM == 2 {
            for value in run {
                previous = T::from_u64(previous.wrapping_add(1)).to_u64();
                *value = T::from_u64(previous);
            }
        } else {
            fill_short_run(run, T::from_u64(previous));
        }
        let value = T::from_u64(previous.wrapping_add(difference::<TRANSFORM>(residual.to_u64())));
        previous = value.to_u64();
        if TRANSFORM == 2 {
            output[position] = value;
            start = position + 1;
        } else {
            // Delta and Zigzag remain constant from this exception through
            // the next run. Include the exception in that fill, avoiding a
            // separate store and output bounds check for each exception.
            start = position;
        }
    }
    if TRANSFORM == 2 {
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
// C1's slice.fill substitution slowed full/right-edge OM decompression by
// about 20%/28% on Zen4 in both measurement orders; retain the small cases.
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
