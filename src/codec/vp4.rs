//! Bounded VP4 streams, authored from the mathematical wire specification.
//!
//! Use [encode] and [decode] with the same word type, layout and transform.
//! Both return byte counts. [encode_block] and [decode_block] omit the
//! initial value and predictor and operate on at most 128 residuals.
//! On error, output may be partially written. No input padding is required.

use crate::codec::{integer, packing, Error, Layout, Result, Word};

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

mod bitmap;
mod block_decode;
mod block_encode;
mod selector;
mod vbyte;

pub(super) use block_decode::{bitmap_runs, decode_block_using};
pub(super) use block_encode::encode_block_using;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod bitmap_x86;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Transform {
    /// Store the words directly, without a separate initial value.
    Plain,
    /// Store wrapping differences from the previous word.
    Delta,
    /// Subtract one from each wrapping difference.
    Delta1,
    /// Zigzag encode each wrapping difference as a signed word.
    Zigzag,
}

// Stable const generics require primitive values. Derive the stream
// specializations from the public transform instead of numbering them twice.
const PLAIN: u8 = Transform::Plain as u8;
const DELTA: u8 = Transform::Delta as u8;
const DELTA1: u8 = Transform::Delta1 as u8;
const ZIGZAG: u8 = Transform::Zigzag as u8;

fn mask(width: u8) -> u64 {
    u64::MAX >> (64 - width)
}

fn bits(value: u64) -> u8 {
    (64 - value.leading_zeros()) as u8
}

fn bytes(count: usize, width: u8) -> usize {
    // Only called for blocks and their subsets, whose counts are at most 128.
    (count * usize::from(width)).div_ceil(8)
}

fn layout_for<T: Word>(layout: Layout, count: usize) -> Result<Layout> {
    if layout == Layout::Vertical128 && T::BITS == 8 {
        return Err(Error::InvalidParameter);
    }
    Ok(if count == 128 {
        layout
    } else {
        Layout::Horizontal
    })
}

/// Checked capacity for any selected representation, layout, or transform.
///
/// Plain/equal/bitmap blocks fit raw word bytes plus one header. A selected
/// variable-byte score is strictly below plain's score; each scalar upper costs
/// at most its heuristic score plus one byte, and the array escape never exceeds
/// the scalar array length. Thus n words need at most n * (word_bytes + 1).
/// Initial values fit word_bytes + 1 too. u8 has no variable-byte mode, allowing
/// the tighter raw bytes plus one header per 128 values, including transformed
/// streams whose initial value replaces a residual without increasing this bound.
pub fn max_encoded_len<T: Word>(count: usize) -> Result<usize> {
    if T::BITS == 8 {
        count
            .checked_add(count.div_ceil(128))
            .ok_or(Error::Overflow)
    } else {
        count
            .checked_mul(usize::from(T::BITS / 8) + 1)
            .ok_or(Error::Overflow)
    }
}

/// Encode up to 128 untransformed residuals. Short blocks are horizontal.
pub fn encode_block<T: Word>(values: &[T], layout: Layout, out: &mut [u8]) -> Result<usize> {
    encode_block_using(values, layout, out, packing::select_packer::<T>(layout))
}

/// Decode one externally sized block without reading padding beyond its end.
pub fn decode_block<T: Word>(input: &[u8], layout: Layout, output: &mut [T]) -> Result<usize> {
    let (unpack, avx2) = packing::select_unpacker::<T>();
    if avx2.is_some() {
        decode_block_using::<T, true>(input, layout, output, unpack)
    } else {
        decode_block_using::<T, false>(input, layout, output, unpack)
    }
}

/// Encode values, carrying the previous original value across block boundaries.
pub fn encode<T: Word>(
    values: &[T],
    layout: Layout,
    transform: Transform,
    out: &mut [u8],
) -> Result<usize> {
    layout_for::<T>(layout, values.len().min(128))?;
    if values.is_empty() {
        return Ok(0);
    }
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
    fn encode_zigzag<T: Word>(self, values: &[T], layout: Layout, out: &mut [u8]) -> Result<usize> {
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
    fn encode_zigzag<T: Word>(self, values: &[T], layout: Layout, out: &mut [u8]) -> Result<usize> {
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

#[inline(always)]
fn encode_stream<T: Word>(
    values: &[T],
    layout: Layout,
    transform: Transform,
    out: &mut [u8],
) -> Result<usize> {
    let (mut offset, remaining) = if transform == Transform::Plain {
        (0, values)
    } else {
        (integer::encode_initial(values[0], out)?, &values[1..])
    };
    let mut previous = values[0];
    let word_mask = mask(T::BITS);
    let pack = packing::select_packer::<T>(layout);
    for chunk in remaining.chunks(128) {
        if transform == Transform::Plain {
            offset += encode_block_using(chunk, layout, &mut out[offset..], pack)?;
        } else {
            let mut residuals = [T::default(); 128];
            for (&value, residual) in chunk.iter().zip(&mut residuals) {
                let difference = value.to_u64().wrapping_sub(previous.to_u64()) & word_mask;
                let encoded = match transform {
                    Transform::Delta => difference,
                    Transform::Delta1 => difference.wrapping_sub(1),
                    Transform::Zigzag => {
                        (difference << 1) ^ 0u64.wrapping_sub(difference >> (T::BITS - 1))
                    }
                    Transform::Plain => unreachable!(),
                };
                *residual = T::from_u64(encoded);
                previous = value;
            }
            offset +=
                encode_block_using(&residuals[..chunk.len()], layout, &mut out[offset..], pack)?;
        }
    }
    Ok(offset)
}

/// Decode exactly `output.len()` values, returning only the represented bytes.
pub fn decode<T: Word>(
    input: &[u8],
    layout: Layout,
    transform: Transform,
    output: &mut [T],
) -> Result<usize> {
    layout_for::<T>(layout, output.len().min(128))?;
    if output.is_empty() {
        return Ok(0);
    }
    match transform {
        Transform::Plain => decode_stream::<T, PLAIN>(input, layout, output),
        Transform::Delta => decode_stream::<T, DELTA>(input, layout, output),
        Transform::Delta1 => decode_stream::<T, DELTA1>(input, layout, output),
        Transform::Zigzag => decode_stream::<T, ZIGZAG>(input, layout, output),
    }
}

// Specialize once per stream so the dependent prefix-sum loop has no transform
// dispatch.
fn decode_stream<T: Word, const TRANSFORM: u8>(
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

type FusedResult = Option<Result<(usize, u64)>>;
type FusedDecoder<T> = fn(&[u8], &mut [T], u64) -> FusedResult;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
impl crate::codec::backend::Avx2 {
    #[inline]
    fn decode_zigzag<T: Word>(
        self,
        _popcnt: crate::codec::backend::Popcnt,
        input: &[u8],
        output: &mut [T],
    ) -> Result<usize> {
        // Keep the concrete unpacker, prefix scan and bitmap count visible
        // throughout the stream. The parser and bounded tail stay shared.
        #[target_feature(enable = "avx2,popcnt")]
        fn kernel<T: Word>(input: &[u8], output: &mut [T]) -> Result<usize> {
            decode_stream_using::<T, ZIGZAG, true>(
                input,
                Layout::Vertical128,
                output,
                packing::unpack_sse2::<T>,
                reconstruction_x86::zigzag_u16::<T>,
                bitmap_x86::select_zigzag::<T>(),
            )
        }
        // SAFETY: the receiver proves AVX2 and the second token proves POPCNT.
        #[allow(unsafe_code)]
        unsafe {
            kernel(input, output)
        }
    }
}

#[inline(always)]
fn decode_stream_using<T: Word, const TRANSFORM: u8, const AVX2: bool>(
    input: &[u8],
    layout: Layout,
    output: &mut [T],
    unpack: impl Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize> + Copy,
    reconstruct: impl Fn(&mut [T], u64) -> u64,
    fused_decode: Option<impl Fn(&[u8], &mut [T], u64) -> FusedResult>,
) -> Result<usize> {
    let (mut offset, remaining, mut previous) = if TRANSFORM == PLAIN {
        (0, output, 0)
    } else {
        let (value, consumed) = integer::decode_initial::<T>(input)?;
        output[0] = value;
        if output.len() == 1 {
            return Ok(consumed);
        }
        (consumed, &mut output[1..], value.to_u64())
    };
    let kernels = block_decode::Kernels {
        unpack,
        reconstruct,
        fused: fused_decode,
    };
    // Scratch belongs to this operation; initialized only if a block needs it.
    let mut sparse_high = None;
    // Separate the u16 tail so the sparse parser sees a constant full-block size.
    if T::BITS != 16 {
        for chunk in remaining.chunks_mut(128) {
            let (consumed, carry) = kernels.decode::<T, TRANSFORM, AVX2>(
                &input[offset..],
                layout,
                chunk,
                previous,
                &mut sparse_high,
            )?;
            offset += consumed;
            previous = carry;
        }
        return Ok(offset);
    }
    #[allow(
        unknown_lints,
        reason = "older Clippy versions lack chunks_exact_to_as_chunks"
    )]
    #[expect(
        clippy::chunks_exact_to_as_chunks,
        reason = "keep the slice iterator for efficient u16 edge reads"
    )]
    let mut chunks = remaining.chunks_exact_mut(128);
    for chunk in &mut chunks {
        let (consumed, carry) = kernels.decode::<T, TRANSFORM, AVX2>(
            &input[offset..],
            layout,
            chunk,
            previous,
            &mut sparse_high,
        )?;
        offset += consumed;
        previous = carry;
    }
    let tail = chunks.into_remainder();
    if !tail.is_empty() {
        let (consumed, _) = kernels.decode::<T, TRANSFORM, AVX2>(
            &input[offset..],
            layout,
            tail,
            previous,
            &mut sparse_high,
        )?;
        offset += consumed;
    }
    Ok(offset)
}

#[inline]
fn difference<const TRANSFORM: u8>(residual: u64) -> u64 {
    match TRANSFORM {
        DELTA => residual,
        DELTA1 => residual.wrapping_add(1),
        ZIGZAG => (residual >> 1) ^ 0u64.wrapping_sub(residual & 1),
        _ => unreachable!(),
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

fn reconstruct_scalar<T: Word, const TRANSFORM: u8>(chunk: &mut [T], mut previous: u64) -> u64 {
    for value in chunk {
        *value = T::from_u64(previous.wrapping_add(difference::<TRANSFORM>(value.to_u64())));
        previous = value.to_u64();
    }
    previous
}

fn select_zigzag<T: Word>() -> fn(&mut [T], u64) -> u64 {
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

fn zigzag_scalar<T: Word>(chunk: &mut [T], mut previous: u64) -> u64 {
    // Four residuals share loop control; all intermediate sums wrap.
    // Narrowing only at output preserves arithmetic modulo the word size.
    let (groups, tail) = chunk.as_chunks_mut::<4>();
    for group in groups {
        let a = difference::<ZIGZAG>(group[0].to_u64());
        let b = difference::<ZIGZAG>(group[1].to_u64());
        let c = difference::<ZIGZAG>(group[2].to_u64());
        let d = difference::<ZIGZAG>(group[3].to_u64());
        let ab = a.wrapping_add(b);
        let abc = ab.wrapping_add(c);
        let abcd = ab.wrapping_add(c.wrapping_add(d));
        group[0] = T::from_u64(previous.wrapping_add(a));
        group[1] = T::from_u64(previous.wrapping_add(ab));
        group[2] = T::from_u64(previous.wrapping_add(abc));
        group[3] = T::from_u64(previous.wrapping_add(abcd));
        previous = group[3].to_u64();
    }
    for value in tail {
        *value = T::from_u64(previous.wrapping_add(difference::<ZIGZAG>(value.to_u64())));
        previous = value.to_u64();
    }
    previous
}

#[cfg(test)]
mod selector_tests;

#[cfg(test)]
mod vbyte_tests;

#[cfg(all(test, target_arch = "x86_64", not(feature = "force-scalar")))]
mod stream_backend_tests;

#[cfg(test)]
mod reconstruction_tests;
