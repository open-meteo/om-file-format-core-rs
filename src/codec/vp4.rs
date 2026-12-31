//! Bounded VP4 streams, authored from the mathematical wire specification.
//!
//! Use [encode] and [decode] with the same word type, layout and transform.
//! Both return byte counts. [encode_block] and [decode_block] omit the
//! initial value and predictor and operate on at most 128 residuals.
//! On error, output may be partially written. No input padding is required.

use crate::codec::{integer, packing, Error, Layout, Result, Word};

mod arch;
pub(super) mod bitmap;
mod block_decode;
mod block_encode;
pub(super) use block_encode::Encoder;
mod selector;
mod vbyte;
pub(super) mod vertical;

pub(super) use block_decode::decode_block_using;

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
pub(super) const PLAIN: u8 = Transform::Plain as u8;
pub(super) const DELTA: u8 = Transform::Delta as u8;
pub(super) const DELTA1: u8 = Transform::Delta1 as u8;
pub(super) const ZIGZAG: u8 = Transform::Zigzag as u8;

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
    if !values.is_empty() && values.len() <= 128 && matches!(T::BITS, 16 | 32) {
        return arch::encode(values, layout, Transform::Plain, out);
    }
    block_encode::encode_selected(values, layout, out, packing::select_packer::<T>(layout))
}

#[inline]
pub(super) fn block_encoder<T: Word>(layout: Layout) -> impl Fn(&[T], &mut [u8]) -> Result<usize> {
    let pack = packing::select_packer::<T>(layout);
    move |values, out| block_encode::encode_selected(values, layout, out, pack)
}

/// Decode one externally sized block without reading padding beyond its end.
pub fn decode_block<T: Word>(input: &[u8], layout: Layout, output: &mut [T]) -> Result<usize> {
    if output.len() == 128 && matches!(T::BITS, 16 | 32) && layout == Layout::Vertical128 {
        return arch::decode_stream::<T, PLAIN>(input, layout, output);
    }
    decode_block_using(input, layout, output, packing::select_unpacker::<T>())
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
    arch::encode(values, layout, transform, out)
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
    let encode_block = block_encoder::<T>(layout);
    for chunk in remaining.chunks(128) {
        if transform == Transform::Plain {
            offset += encode_block(chunk, &mut out[offset..])?;
        } else {
            let mut residuals = [T::default(); 128];
            for (&value, residual) in chunk.iter().zip(&mut residuals) {
                *residual = crate::codec::rows::source::residual(value, previous, transform as u8);
                previous = value;
            }
            offset += encode_block(&residuals[..chunk.len()], &mut out[offset..])?;
        }
    }
    Ok(offset)
}

struct EncodeRows<'a, T: Word, const MODE: u8>(&'a [T], Layout, &'a mut [u8]);

impl<T: Word, const MODE: u8> crate::codec::rows::Stream<T> for EncodeRows<'_, T, MODE> {
    #[inline(always)]
    fn run<B: crate::codec::rows::Simd<T>>(self, cpu: B, scratch: &mut [T; 128]) -> Result<usize> {
        use crate::codec::rows::source;
        let EncodeRows(input, layout, out) = self;
        let mut encoder = Encoder::new();
        let mut previous = input[0];
        let (mut offset, remaining) = if MODE == PLAIN {
            (0, input)
        } else {
            (integer::encode_initial(previous, out)?, &input[1..])
        };
        for chunk in remaining.chunks(128) {
            let summary = source::collect::<T, B, MODE>(cpu, chunk, previous, scratch);
            previous = chunk[chunk.len() - 1];
            offset += encoder.encode_rows(
                cpu,
                scratch,
                chunk.len(),
                layout,
                summary,
                &mut out[offset..],
            )?;
        }
        Ok(offset)
    }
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
        Transform::Plain => arch::decode_stream::<T, PLAIN>(input, layout, output),
        Transform::Delta => arch::decode_stream::<T, DELTA>(input, layout, output),
        Transform::Delta1 => arch::decode_stream::<T, DELTA1>(input, layout, output),
        Transform::Zigzag => arch::decode_stream::<T, ZIGZAG>(input, layout, output),
    }
}

type FusedResult = Option<Result<(usize, u64)>>;
type FusedDecoder<T> = fn(&[u8], &mut [T], u64) -> FusedResult;

/// Consume the predictor once. Plain streams start with a block header.
#[inline(always)]
fn begin_decode<'a, T: Word, const MODE: u8>(
    input: &[u8],
    output: &'a mut [T],
) -> Result<(usize, &'a mut [T], u64)> {
    if MODE == PLAIN {
        return Ok((0, output, 0));
    }
    let (value, used) = integer::decode_initial::<T>(input)?;
    output[0] = value;
    Ok((used, &mut output[1..], value.to_u64()))
}

#[inline(always)]
fn decode_stream_using<T: Word, const TRANSFORM: u8>(
    input: &[u8],
    layout: Layout,
    output: &mut [T],
    unpack: impl Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize> + Copy,
    reconstruct: impl Fn(&mut [T], u64) -> u64,
    fused_decode: Option<impl Fn(&[u8], &mut [T], u64) -> FusedResult>,
) -> Result<usize> {
    let (mut offset, remaining, mut previous) = begin_decode::<T, TRANSFORM>(input, output)?;
    let mut high = [T::default(); 128];
    for chunk in remaining.chunks_mut(128) {
        let wire = &input[offset..];
        let (consumed, carry) = if let Some(result) =
            block_decode::simple::<T, TRANSFORM>(wire, chunk, previous, &mut high).or_else(|| {
                fused_decode
                    .as_ref()
                    .and_then(|decode| decode(wire, chunk, previous))
            }) {
            result?
        } else {
            block_decode::ordinary::<T, TRANSFORM>(
                wire,
                layout,
                chunk,
                previous,
                unpack,
                &reconstruct,
            )?
        };
        offset += consumed;
        previous = carry;
    }
    Ok(offset)
}

#[inline]
pub(super) fn difference<const TRANSFORM: u8>(residual: u64) -> u64 {
    match TRANSFORM {
        DELTA => residual,
        DELTA1 => residual.wrapping_add(1),
        ZIGZAG => (residual >> 1) ^ 0u64.wrapping_sub(residual & 1),
        _ => unreachable!(),
    }
}

fn reconstruct_scalar<T: Word, const TRANSFORM: u8>(chunk: &mut [T], mut previous: u64) -> u64 {
    for value in chunk {
        *value = T::from_u64(previous.wrapping_add(difference::<TRANSFORM>(value.to_u64())));
        previous = value.to_u64();
    }
    previous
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
