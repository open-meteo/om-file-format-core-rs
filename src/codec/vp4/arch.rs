//! VP4 target selection. Choose optional CPU features once per stream.
//! The block hooks below specialize on those choices and the wire shape.
//! Parsing, error replay and portable kernels stay in the shared codec.

use super::bitmap::BitmapBlock;
use super::*;

// A full scan costs more than scalar merging on small tails. Include the
// 63 residuals left by a 64-value Zigzag stream.
#[cfg(all(
    not(feature = "force-scalar"),
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
const MIN_BITMAP_TAIL: usize = 63;

// Adapt a horizontal tail to a full-width fused bitmap scan. Validate the
// actual bitmap first and commit only on success so errors can be replayed.
#[cfg(all(
    not(feature = "force-scalar"),
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline(never)]
fn bitmap_tail<T: Word>(
    input: &[u8],
    output: &mut [T],
    expand: impl FnOnce(&BitmapBlock<'_>, &[u8], &mut [T; 128], u8) -> Option<u64>,
) -> FusedResult {
    let width = input[0] & 63;
    let block = bitmap::parse_bitmap::<T>(input, width, output.len()).ok()?;
    let upper = &input[2 + block.bitmap.len()..];
    let mut mask = [0; 16];
    mask[..block.bitmap.len()].copy_from_slice(block.bitmap);
    let mut padded = [T::default(); 128];
    if width != 0 {
        packing::unpack_portable(
            block.low,
            width,
            Layout::Horizontal,
            &mut padded[..output.len()],
        )
        .ok()?;
    }
    let block = BitmapBlock {
        bitmap: &mask,
        ..block
    };
    // Padded lanes have zero residuals, so the final carry is unchanged.
    let carry = expand(&block, upper, &mut padded, width)?;
    output.copy_from_slice(&padded[..output.len()]);
    Some(Ok((block.consumed, carry)))
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod reconstruction_x86;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod delta_x86;

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
mod wasm;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    not(feature = "force-scalar")
))]
#[allow(unsafe_code)]
mod neon;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod bitmap_x86;

#[inline]
pub(super) fn encode<T: Word>(
    values: &[T],
    layout: Layout,
    transform: Transform,
    out: &mut [u8],
) -> Result<usize> {
    // Keep residuals, width selection and exception splitting in the same
    // target-feature context.
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if matches!(T::BITS, 16 | 32) && transform == Transform::Zigzag && values.len() > 128 {
        if let Some(cpu) = crate::codec::backend::Avx512Bw::detect() {
            return cpu.encode_zigzag(values, layout, out);
        }
        if let Some(cpu) = crate::codec::backend::Avx2::detect() {
            return cpu.encode_zigzag(values, layout, out);
        }
    }
    // A constant transform lets LLVM vectorize adjacent differences and
    // zigzag with NEON. Keep the same predictor and block encoder.
    #[cfg(target_arch = "aarch64")]
    if T::BITS == 16 && transform == Transform::Zigzag {
        return encode_stream(values, layout, Transform::Zigzag, out);
    }
    encode_stream(values, layout, transform, out)
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
impl crate::codec::backend::Avx512Bw {
    #[inline]
    pub(super) fn encode_zigzag<T: Word>(
        self,
        values: &[T],
        layout: Layout,
        out: &mut [u8],
    ) -> Result<usize> {
        #[target_feature(enable = "avx512f,avx512bw")]
        fn kernel<T: Word>(values: &[T], layout: Layout, out: &mut [u8]) -> Result<usize> {
            encode_stream(values, layout, Transform::Zigzag, out)
        }

        // SAFETY: Avx512Bw proves the kernel's target features.
        #[allow(unsafe_code)]
        unsafe {
            kernel(values, layout, out)
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
impl crate::codec::backend::Avx2 {
    #[inline]
    pub(super) fn encode_zigzag<T: Word>(
        self,
        values: &[T],
        layout: Layout,
        out: &mut [u8],
    ) -> Result<usize> {
        #[target_feature(enable = "avx2")]
        fn kernel<T: Word>(values: &[T], layout: Layout, out: &mut [u8]) -> Result<usize> {
            encode_stream(values, layout, Transform::Zigzag, out)
        }

        // SAFETY: Avx2 proves the kernel's target features.
        #[allow(unsafe_code)]
        unsafe {
            kernel(values, layout, out)
        }
    }
}

// Specialize once per stream so the dependent prefix-sum loop has no transform
// dispatch.
pub(super) fn decode_stream<T: Word, const TRANSFORM: u8>(
    input: &[u8],
    layout: Layout,
    output: &mut [T],
) -> Result<usize> {
    // Concrete callables keep the u64 delta kernels visible to LLVM
    // throughout the block loop.
    if T::BITS == 64 && TRANSFORM == DELTA {
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if let Some(avx2) = crate::codec::backend::Avx2::detect() {
            return decode_stream_using::<T, TRANSFORM, false>(
                input,
                layout,
                output,
                move |input, width, layout, output| avx2.unpack(input, width, layout, output),
                reconstruct_scalar::<T, TRANSFORM>,
                if layout == Layout::Horizontal {
                    Some(move |input: &[u8], output: &mut [T], previous| {
                        delta_x86::decode_block(avx2, input, output, previous)
                    })
                } else {
                    None
                },
            );
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        let unpack = packing::unpack_sse2::<T>;
        #[cfg(not(all(target_arch = "x86_64", not(feature = "force-scalar"))))]
        let unpack = packing::unpack_portable::<T>;
        return decode_stream_using::<T, TRANSFORM, false>(
            input,
            layout,
            output,
            unpack,
            reconstruct_scalar::<T, TRANSFORM>,
            (layout == Layout::Horizontal).then_some(block_decode::delta::<T>),
        );
    }
    let (unpack, avx2) = packing::select_unpacker::<T>();
    let reconstruct = select_reconstruct::<T, TRANSFORM>();
    if let Some(_avx2) = avx2 {
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if TRANSFORM == ZIGZAG && T::BITS == 16 && layout == Layout::Vertical128 {
            if let Some(popcnt) = crate::codec::backend::Popcnt::detect() {
                return _avx2.decode_zigzag(popcnt, input, output);
            }
        }
        decode_stream_using::<T, TRANSFORM, true>(
            input,
            layout,
            output,
            unpack,
            reconstruct,
            None::<FusedDecoder<T>>,
        )
    } else {
        decode_stream_using::<T, TRANSFORM, false>(
            input,
            layout,
            output,
            unpack,
            reconstruct,
            None::<FusedDecoder<T>>,
        )
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
impl crate::codec::backend::Avx2 {
    #[inline]
    fn decode_zigzag<T: Word>(
        self,
        popcnt: crate::codec::backend::Popcnt,
        input: &[u8],
        output: &mut [T],
    ) -> Result<usize> {
        // Keep the concrete unpacker, prefix scan and bitmap count visible
        // throughout the stream. The parser and bounded tail stay shared.
        #[inline(always)]
        fn stream<T: Word>(
            input: &[u8],
            output: &mut [T],
            fused: impl Fn(&[u8], &mut [T], u64) -> FusedResult,
        ) -> Result<usize> {
            decode_stream_using::<T, ZIGZAG, true>(
                input,
                Layout::Vertical128,
                output,
                packing::unpack_sse2::<T>,
                reconstruction_x86::zigzag_u16::<T>,
                Some(fused),
            )
        }

        #[target_feature(enable = "avx2,popcnt")]
        fn kernel<T: Word>(
            avx2: crate::codec::backend::Avx2,
            popcnt: crate::codec::backend::Popcnt,
            input: &[u8],
            output: &mut [T],
        ) -> Result<usize> {
            if let Some(fused) = bitmap_x86::select_zigzag::<T>() {
                stream(input, output, fused)
            } else {
                stream(input, output, |wire, dest, carry| {
                    avx2.bitmap_zigzag(popcnt, wire, dest, carry)
                })
            }
        }
        // SAFETY: the receiver proves AVX2 and the second token proves POPCNT.
        #[allow(unsafe_code)]
        unsafe {
            kernel(self, popcnt, input, output)
        }
    }
}

fn select_reconstruct<T: Word, const TRANSFORM: u8>() -> fn(&mut [T], u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if T::BITS == 32 && TRANSFORM != PLAIN {
        return reconstruction_x86::reconstruct_u32::<T, TRANSFORM>;
    }
    if TRANSFORM == ZIGZAG {
        return select_zigzag::<T>();
    }
    reconstruct_scalar::<T, TRANSFORM>
}

pub(super) fn select_zigzag<T: Word>() -> fn(&mut [T], u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if T::BITS == 16 {
        return reconstruction_x86::zigzag_u16::<T>;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(feature = "force-scalar")
    ))]
    if T::BITS == 16 {
        return wasm::zigzag::<T>;
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(feature = "force-scalar")
    ))]
    if T::BITS == 16 {
        // SAFETY: this build requires NEON.
        #[allow(unsafe_code)]
        return |values, previous| unsafe { neon::zigzag(values, previous) };
    }
    zigzag_scalar::<T>
}

pub(super) const FILL_RUN_16: bool = cfg!(all(
    any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    not(feature = "force-scalar")
));

#[inline]
pub(super) fn grouped_bitmap<T: Word>(full: bool) -> bool {
    match T::BITS {
        16 => full,
        32 => cfg!(target_arch = "x86_64") || (cfg!(target_arch = "aarch64") && full),
        64 => cfg!(target_arch = "aarch64") && full,
        _ => false,
    }
}

#[inline(always)]
pub(super) fn try_bitmap<T: Word>(
    block: &BitmapBlock<'_>,
    b: u8,
    layout: Layout,
    output: &mut [T],
) -> Result<bool> {
    let _ = (block, b, layout, &output);
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(feature = "force-scalar")
    ))]
    if T::BITS == 16
        && output.len() == 128
        && wasm::bitmap::<T, false>(block, b, layout, output, 0)?.is_some()
    {
        return Ok(true);
    }
    Ok(false)
}

#[inline(always)]
pub(super) fn try_expand<T: Word, const AVX2: bool>(
    block: &BitmapBlock<'_>,
    b: u8,
    output: &mut [T],
) -> bool {
    let _ = (block, b, &output);
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if AVX2 && T::BITS == 16 && b == 0 && output.len() == 128 && (2..=4).contains(&block.e) {
        return bitmap_x86::expand_u16(block.bitmap, block.upper, block.e, output);
    }

    false
}

#[inline(always)]
pub(super) fn try_merge<T: Word, const AVX2: bool>(
    block: &BitmapBlock<'_>,
    b: u8,
    output: &mut [T],
    layout: Layout,
    unpack: impl Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize>,
) -> Result<bool> {
    let _ = (block, b, &output, layout, &unpack);
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if AVX2 && T::BITS == 32 && output.len() == 128 && block.k >= 32 {
        match block.e {
            2 => {
                bitmap_x86::merge_u32::<T, 2>(block.bitmap, block.upper, b, output)?;
                return Ok(true);
            }
            3 => {
                bitmap_x86::merge_u32::<T, 3>(block.bitmap, block.upper, b, output)?;
                return Ok(true);
            }
            _ => {}
        }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(feature = "force-scalar")
    ))]
    if T::BITS == 16 && output.len() == 128 && (2..=4).contains(&block.e) && block.upper.len() >= 8
    {
        // SAFETY: this build requires NEON.
        #[allow(unsafe_code)]
        if unsafe { neon::expand(block.bitmap, block.upper, block.e, b, output) } {
            return Ok(true);
        }
        // Replay a zero upper through the scalar merger for exact partial output.
        unpack(block.low, b, layout, output)?;
    }

    Ok(false)
}

#[inline(always)]
pub(super) fn try_expand_wide<T: Word>(
    bitmap: &[u8],
    high: &[T; 128],
    b: u8,
    output: &mut [T],
) -> bool {
    let _ = (bitmap, high, b, &output);
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(feature = "force-scalar")
    ))]
    if T::BITS == 32 && b == 0 && output.len() == 128 {
        // SAFETY: this build requires NEON.
        #[allow(unsafe_code)]
        unsafe {
            neon::expand_u32(bitmap, high, output)
        };
        return true;
    }

    false
}

impl<U, R, F> block_decode::Kernels<U, R, F> {
    /// Attempt fused reconstruction. A miss leaves the ordinary parser
    /// in charge of the block, while errors propagate without retrying.
    #[inline(always)]
    pub(super) fn try_fused<T: Word, const TRANSFORM: u8, const AVX2: bool>(
        &self,
        input: &[u8],
        layout: Layout,
        output: &mut [T],
        previous: u64,
        sparse_high: &mut Option<[T; 128]>,
    ) -> Result<Option<(usize, u64)>>
    where
        U: Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize>,
        R: Fn(&mut [T], u64) -> u64,
    {
        let _ = (input, layout, &output, previous, &sparse_high);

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
            return Ok(Some((used, carry.into())));
        }
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        ))]
        if T::BITS == 16 && TRANSFORM == ZIGZAG && output.len() >= MIN_BITMAP_TAIL {
            if let Some(&header @ 0x80..=0x86) = input.first() {
                if output.len() != 128 {
                    return bitmap_tail(input, output, |block, _, dest, b| {
                        wasm::expand_bitmap::<T, true>(block, b, dest, previous)
                    })
                    .transpose();
                }
                let b = header & 63;
                let block = bitmap::parse_bitmap::<T>(input, b, 128)?;
                if let Some(carry) = wasm::bitmap::<T, true>(&block, b, layout, output, previous)? {
                    return Ok(Some((block.consumed, carry)));
                }
                let used = block.decode::<T, AVX2>(b, layout, output, &self.unpack)?;
                return Ok(Some((used, (self.reconstruct)(output, previous))));
            }
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if TRANSFORM == ZIGZAG
            && T::BITS == 16
            && layout == Layout::Vertical128
            && output.len() == 128
            && input.first() == Some(&2)
        {
            let wire = input.get(1..33).ok_or(Error::Truncated)?;
            let previous = reconstruction_x86::plain2(wire, output, previous);
            return Ok(Some((33, previous)));
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if TRANSFORM == ZIGZAG
            && T::BITS == 32
            && layout == Layout::Vertical128
            && output.len() == 128
        {
            if input.first() == Some(&0x42) {
                let high = sparse_high.get_or_insert_with(|| [T::default(); 128]);
                let block = vbyte::parse_vbyte(input, 2, output.len(), high)?;
                let previous = reconstruction_x86::sparse_u32::<T, AVX2>(&block, output, previous);
                return Ok(Some((block.consumed, previous)));
            }
            // Check the full wire span before the fused kernel can modify output.
            if let Some(&width @ (2 | 5 | 32)) = input.first() {
                let end = 1 + usize::from(width) * 16;
                let wire = input.get(1..end).ok_or(Error::Truncated)?;
                let previous = match width {
                    2 => reconstruction_x86::plain_u32::<T, 2, AVX2>(wire, output, previous),
                    5 => reconstruction_x86::plain_u32::<T, 5, AVX2>(wire, output, previous),
                    32 => reconstruction_x86::plain_u32::<T, 32, AVX2>(wire, output, previous),
                    _ => unreachable!(),
                };
                return Ok(Some((end, previous)));
            }
        }

        Ok(None)
    }
}

/// Selected once per stream. Only the VBMI2 kernel replaces the entire split.
#[derive(Clone, Copy)]
pub(super) enum Splitter {
    Standard,
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    Vbmi2(crate::codec::backend::Avx512Vbmi2),
}

impl Splitter {
    #[inline]
    pub(super) fn select<T: Word>() -> Self {
        if !matches!(T::BITS, 16 | 32) {
            return Self::Standard;
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if let Some(cpu) = crate::codec::backend::Avx512Vbmi2::detect() {
            return Self::Vbmi2(cpu);
        }
        Self::Standard
    }

    #[inline(always)]
    pub(super) fn split<T: Word>(
        self,
        values: &[T],
        b: u8,
        low: &mut [T; 128],
        high: &mut [T; 128],
        bitmap: &mut [u8; 16],
    ) -> usize {
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if let (Self::Vbmi2(cpu), Ok(full)) = (self, values.try_into()) {
            return cpu.split_full(full, b, low, high, bitmap);
        }
        // A constant zero base lets LLVM discard unused low words.
        if T::BITS == 16 && b == 0 {
            block_encode::split(values, 0, low, high, bitmap)
        } else {
            block_encode::split(values, b, low, high, bitmap)
        }
    }
}

/// Gather the highs after the standard split has built the lows and bitmap.
#[inline]
pub(super) fn compact_highs<T: Word>(
    values: &[T],
    b: u8,
    high: &mut [T; 128],
    bitmap: &[u8; 16],
) -> usize {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(feature = "force-scalar")
    ))]
    if T::BITS == 16 {
        // SAFETY: this build requires NEON.
        #[allow(unsafe_code)]
        return unsafe { neon::compact_highs(values, b, high, bitmap) };
    }
    block_encode::gather_highs(values, b, high, bitmap)
}

#[inline]
pub(super) fn sparse<'a, T: Word>(
    input: &'a [u8],
    count: usize,
    k: usize,
    high: &mut [T; 128],
) -> Option<(&'a [u8], usize)> {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(feature = "force-scalar")
    ))]
    {
        wasm::sparse(input, count, k, high)
    }
    #[cfg(not(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(feature = "force-scalar")
    )))]
    {
        let _ = (input, count, k, high);
        None
    }
}
