//! FPX coding of floating-point bit patterns, without floating-point arithmetic.
//!
//! The initial predictor and output element count are supplied by the caller.
//! Predictor state continues across 128-element blocks. Calls use initialized
//! stack scratch only. Output may be partially modified on any error.

mod arch;
use crate::codec::rows::{source, RowSink, Simd, Stream, XOR};
use crate::codec::{packing, vp4, Error, Layout, Result, Word};
use arch::{decode, encode, reconstruct};

/// Conservative capacity for encoding `count` 32-bit patterns.
pub fn max_encoded_len32(count: usize) -> Result<usize> {
    max_encoded_len::<u32>(count)
}

/// Conservative capacity for encoding `count` 64-bit patterns.
pub fn max_encoded_len64(count: usize) -> Result<usize> {
    max_encoded_len::<u64>(count)
}

fn max_encoded_len<T: Word>(count: usize) -> Result<usize> {
    // FPX carries no serialized initial predictor. Each group of at most 128
    // words is one bounded VP4 block plus exactly one shift byte.
    vp4::max_encoded_len::<T>(count)?
        .checked_add(count.div_ceil(128))
        .ok_or(Error::Overflow)
}

/// Encode 32-bit patterns, returning the number of bytes written.
pub fn encode32(input: &[u32], start: u32, out: &mut [u8]) -> Result<usize> {
    encode(input, start, out)
}

/// Decode exactly `output.len()` 32-bit patterns; trailing input is unconsumed.
pub fn decode32(input: &[u8], start: u32, output: &mut [u32]) -> Result<usize> {
    decode(input, start, output)
}

/// Encode 64-bit patterns, returning the number of bytes written.
pub fn encode64(input: &[u64], start: u64, out: &mut [u8]) -> Result<usize> {
    encode(input, start, out)
}

/// Decode exactly `output.len()` 64-bit patterns; trailing input is unconsumed.
pub fn decode64(input: &[u8], start: u64, output: &mut [u64]) -> Result<usize> {
    decode(input, start, output)
}

/// Reconstruct one block of at most 128 already-decoded transformed words.
///
/// Writes `words.len()` bit patterns into the prefix of `output`, preserving its
/// remaining elements, and returns the final predictor (or `start` when empty).
/// No floating-point arithmetic or VP4 parsing is performed. A shift of 32
/// reconstructs zero differences regardless of the transformed words.
///
/// Returns `InvalidParameter` for more than 128 words, `InvalidEncoding` for a
/// shift greater than 32, or `InsufficientOutput` for a short output slice.
/// Validation completes before any output is written. Carry the returned
/// predictor into the next block to reconstruct a stream.
pub fn reconstruct32(words: &[u32], shift: u8, start: u32, output: &mut [u32]) -> Result<u32> {
    reconstruct(words, shift, start, output)
}

/// Reconstruct one block of at most 128 already-decoded transformed words.
///
/// This has the same capacity, predictor and error semantics as [`reconstruct32`],
/// with 64-bit patterns: shift 64 reconstructs zero differences and shifts above
/// 64 return `InvalidEncoding`.
pub fn reconstruct64(words: &[u64], shift: u8, start: u64, output: &mut [u64]) -> Result<u64> {
    reconstruct(words, shift, start, output)
}

// Callers establish exact whole-word input bytes, a legal shift and <=128 words.
fn reconstruct_bytes_scalar<T: Word>(input: &[u8], shift: u8, start: T, output: &mut [T]) -> T {
    let mut previous = start.to_u64();
    for (bytes, value) in input.chunks_exact(usize::from(T::BITS / 8)).zip(output) {
        let mut word = [0u8; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        previous ^= if shift == T::BITS {
            0
        } else {
            reverse::<T>(u64::from_le_bytes(word)) >> shift
        };
        *value = T::from_u64(previous);
    }
    T::from_u64(previous)
}

fn validate_reconstruction<'a, T: Word>(
    words: &[T],
    shift: u8,
    output: &'a mut [T],
) -> Result<&'a mut [T]> {
    if words.len() > 128 {
        return Err(Error::InvalidParameter);
    }
    if shift > T::BITS {
        return Err(Error::InvalidEncoding);
    }
    output
        .get_mut(..words.len())
        .ok_or(Error::InsufficientOutput)
}

fn reconstruct_scalar<T: Word>(words: &[T], shift: u8, start: T, output: &mut [T]) -> Result<T> {
    let output = validate_reconstruction(words, shift, output)?;
    Ok(reconstruct_tail(words, shift, start, output))
}

fn reconstruct_tail<T: Word>(words: &[T], shift: u8, start: T, output: &mut [T]) -> T {
    let mut previous = start.to_u64();
    for (value, &word) in output.iter_mut().zip(words.iter()) {
        let difference = if shift == T::BITS {
            0
        } else {
            reverse::<T>(word.to_u64()) >> shift
        };
        previous ^= difference;
        *value = T::from_u64(previous);
    }
    T::from_u64(previous)
}

fn layout(count: usize) -> Layout {
    if count == 128 {
        Layout::Vertical128
    } else {
        Layout::Horizontal
    }
}

fn reverse<T: Word>(value: u64) -> u64 {
    value.reverse_bits() >> (64 - T::BITS)
}

fn transform_scalar<T: Word>(block: &[T], start: T, words: &mut [T]) -> u8 {
    let mut previous = start.to_u64();
    let mut differences = 0u64;
    for (&value, difference) in block.iter().zip(words.iter_mut()) {
        let value = value.to_u64();
        let xor = previous ^ value;
        *difference = T::from_u64(xor);
        differences |= xor;
        previous = value;
    }
    if differences == 0 {
        return T::BITS;
    }
    let shift = differences.leading_zeros() - (64 - u32::from(T::BITS));
    for word in words.iter_mut() {
        *word = T::from_u64(reverse::<T>(word.to_u64() << shift));
    }
    shift as u8
}

fn encode_using<T: Word>(
    input: &[T],
    start: T,
    out: &mut [u8],
    transform: impl Fn(&[T], T, &mut [T]) -> u8,
) -> Result<usize> {
    let mut scratch = [T::default(); 128];
    let mut previous = start;
    let mut written = 0usize;
    let encode_block = vp4::block_encoder::<T>(Layout::Vertical128);
    for block in input.chunks(128) {
        let words = &mut scratch[..block.len()];
        let shift = transform(block, previous, words);
        previous = *block.last().expect("nonempty block");
        *out.get_mut(written).ok_or(Error::InsufficientOutput)? = shift;
        written = written.checked_add(1).ok_or(Error::Overflow)?;
        // A full-width shift means every XOR was zero. Emit the canonical
        // plain zero block without constructing a histogram of identical words.
        if shift == T::BITS {
            *out.get_mut(written).ok_or(Error::InsufficientOutput)? = 0;
            written += 1;
            continue;
        }
        let bytes = encode_block(words, &mut out[written..])?;
        written = written.checked_add(bytes).ok_or(Error::Overflow)?;
    }
    Ok(written)
}

// Operation-level specialization: one parser owns validation and predictor
// carry. Concrete callables keep kernel identities visible throughout the loop.
fn decode_using<T: Word>(
    input: &[u8],
    start: T,
    output: &mut [T],
    unpack: impl Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize> + Copy,
    reconstruct: impl Fn(&[T], u8, T, &mut [T]) -> Result<T>,
    reconstruct_bytes: impl Fn(&[u8], u8, T, &mut [T]) -> T,
) -> Result<usize> {
    let mut scratch = [T::default(); 128];
    let mut previous = start;
    let mut consumed = 0usize;
    for block in output.chunks_mut(128) {
        let shift = *input.get(consumed).ok_or(Error::Truncated)?;
        if shift > T::BITS {
            return Err(Error::InvalidEncoding);
        }
        consumed = consumed.checked_add(1).ok_or(Error::Overflow)?;
        // A plain zero-width block has no payload. Every XOR difference
        // is zero at any legal shift, including a short final block.
        if input.get(consumed) == Some(&0) {
            block.fill(previous);
            consumed += 1;
            continue;
        }
        // Full-width plain payloads are contiguous little-endian words in
        // both applicable layouts (u32 width32 and u64 width64). Reconstruct
        // directly from their exact byte span, avoiding a scratch-buffer copy.
        let full_width_header = if T::BITS == 64 { 63 } else { T::BITS };
        if input.get(consumed) == Some(&full_width_header) {
            let begin = consumed.checked_add(1).ok_or(Error::Overflow)?;
            let end = begin
                .checked_add(block.len() * usize::from(T::BITS / 8))
                .ok_or(Error::Overflow)?;
            let bytes = input.get(begin..end).ok_or(Error::Truncated)?;
            previous = reconstruct_bytes(bytes, shift, previous, block);
            consumed = end;
            continue;
        }
        let words = &mut scratch[..block.len()];
        let bytes =
            vp4::decode_block_using::<T>(&input[consumed..], layout(block.len()), words, unpack)?;
        consumed = consumed.checked_add(bytes).ok_or(Error::Overflow)?;
        previous = reconstruct(words, shift, previous, block)?;
    }
    Ok(consumed)
}

struct FpxSink<'a, T: Word, B: Simd<T>> {
    cpu: B,
    output: &'a mut [T; 128],
    shift: u8,
    carry: B::Carry,
}

impl<T: Word, B: Simd<T>> RowSink<T, B> for FpxSink<'_, T, B> {
    #[inline(always)]
    fn emit_pair(&mut self, pair: usize, x: B::Vector, y: B::Vector) {
        let (a, b) = self.cpu.xor_pair(x, y, self.shift, &mut self.carry);
        self.cpu.store(&mut self.output[8 * pair..], a);
        self.cpu.store(&mut self.output[8 * pair + 4..], b);
    }
}

// A partial block uses the horizontal wire layout. Only its final
// incomplete pair needs a scalar prefix, after the whole block validates.
#[inline(always)]
fn reconstruct_rows<T: Word, B: Simd<T>>(
    cpu: B,
    words: &[T],
    shift: u8,
    start: T,
    output: &mut [T],
) -> T {
    debug_assert_eq!(T::BITS, 32);
    let mut carry = cpu.init(start);
    let (pairs, tail) = words.as_chunks::<8>();
    let (dest, rest) = output.as_chunks_mut::<8>();
    for (input, out) in pairs.iter().zip(dest) {
        let (first, second) =
            cpu.xor_pair(cpu.words(input), cpu.words(&input[4..]), shift, &mut carry);
        cpu.store(out, first);
        cpu.store(&mut out[4..], second);
    }
    reconstruct_tail(tail, shift, cpu.finish(carry), rest)
}

#[inline(always)]
fn transform32<T: Word, B: Simd<T>>(
    cpu: B,
    chunk: &[T],
    previous: T,
    scratch: &mut [T; 128],
) -> (u8, source::Summary) {
    let mut summary = source::collect::<T, B, XOR>(cpu, chunk, previous, scratch);
    let shift = summary.combined.leading_zeros() as u8;
    if shift != 32 {
        source::reverse(cpu, &mut scratch[..chunk.len()], shift);
        summary.combined = summary.combined.reverse_bits() >> shift;
    }
    (shift, summary)
}

struct Encode32<'a, T: Word>(&'a [T], T, &'a mut [u8]);
impl<T: Word> Stream<T> for Encode32<'_, T> {
    #[inline(always)]
    fn run<B: Simd<T>>(self, cpu: B, scratch: &mut [T; 128]) -> Result<usize> {
        let Encode32(input, mut previous, out) = self;
        let mut encoder = vp4::Encoder::new();
        debug_assert_eq!(T::BITS, 32);
        let mut offset = 0;
        for chunk in input.chunks(128) {
            let (shift, summary) = transform32(cpu, chunk, previous, scratch);
            previous = chunk[chunk.len() - 1];
            *out.get_mut(offset).ok_or(Error::InsufficientOutput)? = shift;
            offset += 1;
            offset += encoder.encode_rows(
                cpu,
                scratch,
                chunk.len(),
                Layout::Vertical128,
                summary,
                &mut out[offset..],
            )?;
        }
        Ok(offset)
    }
}

struct Decode32<'a, T: Word>(&'a [u8], T, &'a mut [T]);
impl<T: Word> Stream<T> for Decode32<'_, T> {
    // Paired AVX2 scans use one bit reversal per word. With GFNI the
    // compiler can implement the reversal with one shuffle and one byte map.
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    const PREFER_GFNI: bool = true;
    #[inline(always)]
    fn run<B: Simd<T>>(self, cpu: B, high: &mut [T; 128]) -> Result<usize> {
        let Decode32(input, mut previous, output) = self;
        debug_assert_eq!(T::BITS, 32);
        // Without byte shuffles, unpack and validate all residuals before
        // applying the predictor.
        if !<B as Simd<T>>::DIRECT {
            return arch::decode_baseline(input, previous, output);
        }
        let mut offset = 0;
        for chunk in output.chunks_mut(128) {
            let shift = *input.get(offset).ok_or(Error::Truncated)?;
            if shift > 32 {
                return Err(Error::InvalidEncoding);
            }
            offset += 1;
            let wire = &input[offset..];
            let header = *wire.first().ok_or(Error::Truncated)?;
            if header == 0 {
                chunk.fill(previous);
                offset += 1;
            } else if chunk.len() == 128 && header < 0xc0 {
                let mut sink = FpxSink {
                    cpu,
                    output: chunk.try_into().unwrap(),
                    shift,
                    carry: cpu.init(previous),
                };
                offset += vp4::vertical::emit::<T, B, XOR>(cpu, wire, high, &mut sink)?;
                previous = cpu.finish(sink.carry);
            } else {
                let words = &mut high[..chunk.len()];
                offset += vp4::decode_block_using::<T>(
                    wire,
                    layout(chunk.len()),
                    words,
                    |wire, b, layout, out| cpu.unpack_block(wire, b, layout, out),
                )?;
                previous = reconstruct_rows(cpu, words, shift, previous, chunk);
            }
        }
        Ok(offset)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod stream_backend_tests;
