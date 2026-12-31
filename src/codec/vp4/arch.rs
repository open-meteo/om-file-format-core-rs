//! Select the word layout and predictor before entering the stream loop.
use super::*;
use crate::codec::rows::{self, Simd};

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
            return decode_stream_using::<T, TRANSFORM>(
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
        let unpack = packing::unpack_portable::<T>;
        return decode_stream_using::<T, TRANSFORM>(
            input,
            layout,
            output,
            unpack,
            reconstruct_scalar::<T, TRANSFORM>,
            (layout == Layout::Horizontal).then_some(block_decode::delta::<T>),
        );
    }
    // On wasm32, Plain and Delta1 share the general block decoder with
    // horizontal streams. Zigzag and Delta use the fused row sinks.
    if matches!(T::BITS, 16 | 32)
        && layout == Layout::Vertical128
        && (!cfg!(target_arch = "wasm32") || matches!(TRANSFORM, ZIGZAG | DELTA))
    {
        return crate::codec::rows::dispatch(Vertical::<T, TRANSFORM>(input, output));
    }
    decode_stream_using::<T, TRANSFORM>(
        input,
        layout,
        output,
        packing::select_unpacker::<T>(),
        reconstruct::<T, TRANSFORM>,
        None::<FusedDecoder<T>>,
    )
}

pub(super) struct Vertical<'a, T: Word, const MODE: u8>(
    pub(super) &'a [u8],
    pub(super) &'a mut [T],
);

impl<T: Word, const MODE: u8> crate::codec::rows::Stream<T> for Vertical<'_, T, MODE> {
    #[inline(always)]
    fn run<B: crate::codec::rows::Simd<T>>(self, cpu: B, high: &mut [T; 128]) -> Result<usize> {
        let Vertical(input, output) = self;
        let (mut offset, remaining, mut previous) = begin_decode::<T, MODE>(input, output)?;
        let (blocks, tail) = remaining.as_chunks_mut::<128>();
        for output in blocks {
            let wire = &input[offset..];
            let (used, carry) = if let Some(result) =
                vertical::integer::<T, B, MODE>(cpu, wire, output, previous, high)
            {
                result?
            } else {
                vertical::remaining::<T, B, MODE>(cpu, wire, output, previous)?
            };
            previous = carry;
            offset += used;
        }
        if !tail.is_empty() {
            let wire = &input[offset..];
            offset += if let Some(result) =
                block_decode::simple::<T, MODE>(wire, tail, previous, high)
                    .or_else(|| vertical::tail::<T, B, MODE>(cpu, wire, tail, previous, high))
            {
                result?
            } else {
                vertical::remaining::<T, B, MODE>(cpu, wire, tail, previous)?
            }
            .0;
        }
        Ok(offset)
    }
}

// Copies and general horizontal layouts use the same local scans as a sink.
// Only the final incomplete row requires a scalar predictor.
pub(super) fn reconstruct<T: Word, const MODE: u8>(values: &mut [T], previous: u64) -> u64 {
    if MODE != PLAIN {
        match T::BITS {
            16 => return scan::<T, _, MODE>(rows::baseline::<T, 8>(), values, previous),
            32 => return scan::<T, _, MODE>(rows::baseline::<T, 4>(), values, previous),
            _ => {}
        }
    }
    scalar::<T, MODE>(values, previous)
}

#[inline(always)]
fn scalar<T: Word, const MODE: u8>(values: &mut [T], previous: u64) -> u64 {
    if MODE == ZIGZAG {
        zigzag_scalar(values, previous)
    } else {
        reconstruct_scalar::<T, MODE>(values, previous)
    }
}

#[inline(always)]
fn scan<T: Word, B: Simd<T>, const MODE: u8>(cpu: B, values: &mut [T], previous: u64) -> u64 {
    if B::SCALAR {
        return scalar::<T, MODE>(values, previous);
    }
    let lanes = 128 / T::BITS as usize;
    let mut carry = cpu.init(T::from_u64(previous));
    let mut pairs = values.chunks_exact_mut(2 * lanes);
    for pair in &mut pairs {
        let (x, y) = cpu.scan_pair::<MODE>(cpu.words(pair), cpu.words(&pair[lanes..]), &mut carry);
        cpu.store(pair, x);
        cpu.store(&mut pair[lanes..], y);
    }
    let mut tail = pairs.into_remainder();
    if tail.len() >= lanes {
        cpu.store(tail, cpu.scan::<MODE>(cpu.words(tail), &mut carry));
        tail = &mut tail[lanes..];
    }
    reconstruct_scalar::<T, MODE>(tail, cpu.finish(carry).to_u64())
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
