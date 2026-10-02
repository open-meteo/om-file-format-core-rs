//! Bounded VP4 streams, authored from the mathematical wire specification.
//!
//! The selector's variable-byte cost is deliberately a heuristic: replacing it
//! with actual byte lengths changes the wire representation.

use crate::codec::{integer, packing, Error, Layout, Result, Word};

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod reconstruction_x86;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod lut_x86;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod bitmap_x86;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Transform {
    Plain,
    Delta,
    Delta1,
    Zigzag,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Plain,
    Equal,
    Bitmap(u8),
    Vbyte,
}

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

fn select<T: Word>(values: &[T]) -> (Mode, u8) {
    // Extra zero bins allow fixed threshold lookups through b + 26.
    let mut histogram = [0usize; 90];
    let mut combined = 0;
    for &v in values {
        let value = v.to_u64();
        combined |= value;
        histogram[usize::from(bits(value))] += 1;
    }
    let largest = bits(combined);
    if largest != 0 && values.iter().all(|v| *v == values[0]) {
        return (Mode::Equal, if largest == 63 { 64 } else { largest });
    }
    // Convert counts to suffix counts: histogram[k] is the number of values
    // whose bit length is at least k. The heuristic has just four step changes.
    for b in (0..usize::from(largest)).rev() {
        histogram[b] += histogram[b + 1];
    }
    let n = values.len();
    let mut best = 1 + bytes(n, largest);
    let mut mode = Mode::Plain;
    let mut width = largest;
    for b in (0..largest).rev() {
        let count = histogram[usize::from(b + 1)];
        let bitmap = 2 + n.div_ceil(8) + bytes(count, largest - b) + bytes(n, b);
        if bitmap < best {
            best = bitmap;
            mode = Mode::Bitmap(largest - b);
            width = b;
        }
        if T::BITS != 8 {
            let base = usize::from(b);
            let score = 2
                + bytes(n, b)
                + 2 * count
                + histogram[base + 8]
                + 2 * histogram[base + 16]
                + 3 * histogram[base + 20]
                + 4 * histogram[base + 26];
            if score < best {
                best = score;
                mode = Mode::Vbyte;
                width = b;
            }
        }
    }
    if width == 63 {
        (Mode::Plain, 64)
    } else {
        (mode, width)
    }
}

/// Encode up to 128 untransformed residuals. Short blocks are horizontal.
pub fn encode_block<T: Word>(values: &[T], layout: Layout, out: &mut [u8]) -> Result<usize> {
    encode_block_using(values, layout, out, packing::select_packer::<T>(layout))
}

pub(crate) fn encode_block_using<T: Word>(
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
    match mode {
        Mode::Plain => {
            *out.first_mut().ok_or(Error::InsufficientOutput)? = code;
            Ok(1 + pack(values, b, layout, &mut out[1..])?)
        }
        Mode::Equal => {
            let len = 1 + bytes(1, b);
            let out = out.get_mut(..len).ok_or(Error::InsufficientOutput)?;
            out[0] = 0xc0 | code;
            out[1..].copy_from_slice(&values[0].to_u64().to_le_bytes()[..len - 1]);
            Ok(len)
        }
        Mode::Bitmap(e) => {
            let mut low = [T::default(); 128];
            let mut high = [T::default(); 128];
            let mut bitmap = [0u8; 16];
            let k = split(values, b, &mut low, &mut high, &mut bitmap);
            let bitmap_len = values.len().div_ceil(8);
            let high_len = bytes(k, e);
            let len = 2 + bitmap_len + high_len + bytes(values.len(), b);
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
            pack(
                &low[..values.len()],
                b,
                layout,
                &mut out[2 + bitmap_len + high_len..],
            )?;
            Ok(len)
        }
        Mode::Vbyte => {
            let mut low = [T::default(); 128];
            let mut high = [T::default(); 128];
            let mut bitmap = [0u8; 16];
            let k = split(values, b, &mut low, &mut high, &mut bitmap);
            let mut scalar_len = 0;
            let mut temporary = [0u8; 9];
            for &value in &high[..k] {
                scalar_len += integer::encode_vbyte(value, &mut temporary)?;
            }
            let raw_len = k * usize::from(T::BITS / 8);
            let escape = scalar_len > raw_len;
            let upper_len = if escape { 1 + raw_len } else { scalar_len };
            let low_len = bytes(values.len(), b);
            let len = 2 + low_len + upper_len + k;
            let out = out.get_mut(..len).ok_or(Error::InsufficientOutput)?;
            out[0] = 0x40 | b;
            out[1] = k as u8;
            pack(&low[..values.len()], b, layout, &mut out[2..])?;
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
            for i in 0..values.len() {
                if bitmap[i / 8] & (1 << (i % 8)) != 0 {
                    out[offset] = i as u8;
                    offset += 1;
                }
            }
            Ok(len)
        }
    }
}

fn split<T: Word>(
    values: &[T],
    b: u8,
    low: &mut [T; 128],
    high: &mut [T; 128],
    bitmap: &mut [u8; 16],
) -> usize {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if T::BITS == 32 {
        return reconstruction_x86::split_u32(values, b, low, high, bitmap);
    }
    let low_mask = if b == 0 { 0 } else { mask(b) };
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

/// Decode one externally sized block without reading padding beyond its end.
pub fn decode_block<T: Word>(input: &[u8], layout: Layout, output: &mut [T]) -> Result<usize> {
    let unpack = packing::select_unpacker::<T>();
    if use_avx2::<T>() {
        decode_block_using::<T, true>(input, layout, output, unpack)
    } else {
        decode_block_using::<T, false>(input, layout, output, unpack)
    }
}

/// Select optional AVX2 codec instructions once, outside each stream's block loop.
#[inline]
pub(crate) fn use_avx2<T: Word>() -> bool {
    if T::BITS != 32 {
        return false;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    return crate::codec::backend::Avx2::detect().is_some();
    #[cfg(not(all(target_arch = "x86_64", not(feature = "force-scalar"))))]
    false
}

pub(crate) fn decode_block_using<T: Word, const AVX2: bool>(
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
            let e = *input.get(1).ok_or(Error::Truncated)?;
            if e == 0 || b >= T::BITS || e > T::BITS - b {
                return Err(Error::InvalidEncoding);
            }
            let bitmap_len = output.len().div_ceil(8);
            let bitmap = input.get(2..2 + bitmap_len).ok_or(Error::Truncated)?;
            if output.len() & 7 != 0 && bitmap[bitmap_len - 1] >> (output.len() & 7) != 0 {
                return Err(Error::InvalidEncoding);
            }
            let k = bitmap_count(bitmap);
            if k == 0 {
                return Err(Error::InvalidEncoding);
            }
            let high_len = bytes(k, e);
            let low_start = 2 + bitmap_len + high_len;
            let len = low_start + bytes(output.len(), b);
            let input = input.get(..len).ok_or(Error::Truncated)?;
            if e <= 8 {
                unpack(&input[low_start..], b, layout, output)?;
                let upper = &input[2 + bitmap_len..low_start];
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
                macro_rules! merge {
                    ($($e:literal),*) => {match e {
                        $($e => merge_small::<T, $e>(bitmap, upper, b, output)?,)*
                        _ => unreachable!(),
                    }};
                }
                merge!(1, 2, 3, 4, 5, 6, 7, 8);
                return Ok(len);
            }
            let mut high = [T::default(); 128];
            unpack(
                &input[2 + bitmap_len..low_start],
                e,
                Layout::Horizontal,
                &mut high[..k],
            )?;
            if high[..k].iter().any(|v| v.to_u64() == 0) {
                return Err(Error::InvalidEncoding);
            }
            unpack(&input[low_start..], b, layout, output)?;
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
        1 => {
            let mut high = [T::default(); 128];
            let block = parse_mode1(input, b, output.len(), &mut high)?;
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

// The parser alone constructs this metadata, after validating every exception.
// It borrows initialized caller scratch so raw and fused decoding share exactly
// the same validation and leave output untouched until parsing succeeds.
struct Mode1<'wire, 'scratch, T> {
    width: u8,
    low: &'wire [u8],
    high: &'scratch [T],
    positions: &'wire [u8],
    consumed: usize,
}

#[inline(always)]
fn parse_mode1<'wire, 'scratch, T: Word>(
    input: &'wire [u8],
    b: u8,
    count: usize,
    high: &'scratch mut [T; 128],
) -> Result<Mode1<'wire, 'scratch, T>> {
    debug_assert!((1..=128).contains(&count));
    let k = usize::from(*input.get(1).ok_or(Error::Truncated)?);
    if T::BITS == 8 || b >= T::BITS || k == 0 || k > count {
        return Err(Error::InvalidEncoding);
    }
    let low_end = 2 + bytes(count, b);
    let low = input.get(2..low_end).ok_or(Error::Truncated)?;
    let mut offset = low_end;
    let high = &mut high[..k];
    let max_high = u64::MAX >> (64 - (T::BITS - b));
    let mut invalid_high = false;
    let escape = *input.get(offset).ok_or(Error::Truncated)? == 0xff;
    if escape {
        offset += 1;
        let word_len = usize::from(T::BITS / 8);
        let end = offset + k * word_len;
        let raw = input.get(offset..end).ok_or(Error::Truncated)?;
        for (value, data) in high.iter_mut().zip(raw.chunks_exact(word_len)) {
            let mut word = [0u8; 8];
            word[..word_len].copy_from_slice(data);
            let decoded = T::from_u64(u64::from_le_bytes(word));
            invalid_high |= decoded.to_u64().wrapping_sub(1) >= max_high;
            *value = decoded;
        }
        offset = end;
    } else if T::BITS == 16 && b == 0 {
        (offset, invalid_high) = decode_literal_highs(input, offset, high)?;
    } else {
        for value in high.iter_mut() {
            let (decoded, consumed) = integer::decode_vbyte::<T>(&input[offset..])?;
            invalid_high |= decoded.to_u64().wrapping_sub(1) >= max_high;
            *value = decoded;
            offset += consumed;
        }
    }
    if invalid_high {
        return Err(Error::InvalidEncoding);
    }
    let positions = input.get(offset..offset + k).ok_or(Error::Truncated)?;
    if !valid_positions(positions, count) {
        return Err(Error::InvalidEncoding);
    }
    Ok(Mode1 {
        width: b,
        low,
        high,
        positions,
        consumed: offset + k,
    })
}

// Width-zero u16 exceptions need only nonzero validation after the integer
// decoder's range check. Inspect a bounded literal window once; mixed windows
// consume their literal prefix before the existing decoder handles one value.
#[inline]
fn decode_literal_highs<T: Word>(
    input: &[u8],
    mut offset: usize,
    high: &mut [T],
) -> Result<(usize, bool)> {
    debug_assert_eq!(T::BITS, 16);
    const HIGH: u64 = 0x8080_8080_8080_8080;
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    const BIAS: u64 = 0x4f4f_4f4f_4f4f_4f4f;
    const ONES: u64 = 0x0101_0101_0101_0101;
    let mut ordinal = 0;
    let mut invalid = false;
    while ordinal < high.len() {
        if high.len() - ordinal >= 8 {
            if let Some(data) = input[offset..].get(..8) {
                let word = u64::from_le_bytes(data.try_into().expect("exact literal window"));
                // A byte is >=177 iff its high bit is set and its low seven
                // bits are >=49. Adding 79 tests that threshold without any
                // cross-byte carry (127+79 is below 256).
                let nonliteral = word & HIGH & ((word & LOW) + BIAS);
                let literals = nonliteral.trailing_zeros() as usize / 8;
                if literals == 8 {
                    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
                    reconstruction_x86::literal_highs(word, &mut high[ordinal..ordinal + 8]);
                    #[cfg(any(not(target_arch = "x86_64"), feature = "force-scalar"))]
                    for (value, &byte) in high[ordinal..ordinal + 8].iter_mut().zip(data) {
                        *value = T::from_u64(u64::from(byte));
                    }
                    // This detects whether any lane is zero. A borrow can mark
                    // a following lane too, but cannot create a false any-zero.
                    invalid |= word.wrapping_sub(ONES) & !word & HIGH != 0;
                    ordinal += 8;
                    offset += 8;
                    continue;
                }
                for &byte in &data[..literals] {
                    high[ordinal] = T::from_u64(u64::from(byte));
                    invalid |= byte == 0;
                    ordinal += 1;
                }
                offset += literals;
            }
        }
        // Short spans fall through rather than failing early: a malformed
        // prefix may take precedence over a later missing byte. Zero highs
        // remain accumulated until all values have been decoded successfully.
        let (value, consumed) = integer::decode_vbyte::<T>(&input[offset..])?;
        invalid |= value.to_u64() == 0;
        high[ordinal] = value;
        ordinal += 1;
        offset += consumed;
    }
    Ok((offset, invalid))
}

// Positions are bytes, but a block has at most 128 elements. Biasing every
// current lane by 128 lets subtraction compare eight lanes independently:
// each threshold is at most 128, so no lane can borrow from its neighbour.
#[inline]
fn valid_position_group(group: &[u8], minimum: u64, count: usize) -> bool {
    debug_assert!(minimum <= 128 && (1..=128).contains(&count));
    const HIGH: u64 = 0x8080_8080_8080_8080;
    const ONES: u64 = 0x0101_0101_0101_0101;
    let word = u64::from_le_bytes(group.try_into().expect("exact eight-position group"));
    if word & HIGH != 0 {
        return false;
    }
    // The high-bit rejection proves each predecessor is <=127. Adding one
    // therefore creates thresholds <=128, with no cross-lane carry. The low
    // threshold comes from the already validated preceding group (or zero).
    let minima = ((word << 8) + (ONES & !0xff)) | minimum;
    let biased = word | HIGH;
    let ascending = (biased - minima) & HIGH;
    let outside = (biased - ONES * count as u64) & HIGH;
    ascending == HIGH && outside == 0
}

// Keep the small-list loop at the parser call site; only grouped lists pay
// for the larger arithmetic helper.
#[inline(always)]
fn valid_positions(positions: &[u8], count: usize) -> bool {
    debug_assert!((1..=128).contains(&count));
    if positions.len() < 8 {
        let mut minimum = 0;
        for &position in positions {
            let index = usize::from(position);
            if index < minimum || index >= count {
                return false;
            }
            minimum = index + 1;
        }
        return true;
    }
    valid_position_groups(positions, count)
}

fn valid_position_groups(positions: &[u8], count: usize) -> bool {
    debug_assert!(positions.len() >= 8);
    let mut start = 0;
    let mut minimum = 0;
    while positions.len() - start >= 8 {
        if !valid_position_group(&positions[start..start + 8], minimum, count) {
            return false;
        }
        // This byte has passed both the high-bit and range checks above.
        minimum = u64::from(positions[start + 7]) + 1;
        start += 8;
    }
    if start != positions.len() {
        let last = positions.len() - 8;
        // last-1 lies in a successfully validated full group: the remaining
        // tail has 1..7 bytes, so last is in 1..start. No invalid predecessor
        // can reach this addition, which deliberately uses u64 arithmetic.
        let minimum = u64::from(positions[last - 1]) + 1;
        return valid_position_group(&positions[last..], minimum, count);
    }
    true
}

// Count whole bitmap words first. Native-width software popcount avoids
// widening each byte separately on targets without a popcount instruction.
#[inline]
fn bitmap_count(bitmap: &[u8]) -> usize {
    let mut words = bitmap.chunks_exact(8);
    let count: usize = words
        .by_ref()
        .map(|word| {
            u64::from_le_bytes(word.try_into().expect("exact eight-byte bitmap word")).count_ones()
                as usize
        })
        .sum();
    count
        + words
            .remainder()
            .iter()
            .map(|byte| byte.count_ones() as usize)
            .sum::<usize>()
}

// Small exception words can be consumed directly while patching bitmap positions,
// avoiding a temporary array and a separate upper-part unpack/validation pass.
fn merge_small<T: Word, const E: usize>(
    bitmap: &[u8],
    upper: &[u8],
    b: u8,
    output: &mut [T],
) -> Result<()> {
    let mut ordinal = 0;
    let mut output = output;
    let mut words = bitmap.chunks_exact(8);
    for word in words.by_ref() {
        let marked = u64::from_le_bytes(word.try_into().expect("exact eight-byte bitmap word"));
        let (chunk, rest) = output.split_at_mut(output.len().min(64));
        // Eight bitmap bytes may describe a final group shorter than 64 values.
        // Only the complete output groups enter the exact-length specialization.
        if chunk.len() == 64 {
            merge_small_word::<T, E, true>(marked, upper, b, &mut ordinal, chunk)?;
        } else {
            merge_small_word::<T, E, false>(marked, upper, b, &mut ordinal, chunk)?;
        }
        output = rest;
    }
    let remainder = words.remainder();
    if !remainder.is_empty() {
        let marked = remainder
            .iter()
            .enumerate()
            .fold(0u64, |word, (i, &byte)| word | (u64::from(byte) << (i * 8)));
        merge_small_word::<T, E, false>(marked, upper, b, &mut ordinal, output)?;
    }
    Ok(())
}

#[inline]
fn merge_small_word<T: Word, const E: usize, const FULL: bool>(
    mut marked: u64,
    upper: &[u8],
    b: u8,
    ordinal: &mut usize,
    output: &mut [T],
) -> Result<()> {
    if FULL {
        assert_eq!(output.len(), 64);
    }
    while marked != 0 {
        let bit = *ordinal * E;
        let shift = bit % 8;
        let mut value = u64::from(upper[bit / 8]) >> shift;
        if shift + E > 8 {
            value |= u64::from(upper[bit / 8 + 1]) << (8 - shift);
        }
        value &= (1 << E) - 1;
        if value == 0 {
            return Err(Error::InvalidEncoding);
        }
        let destination = &mut output[marked.trailing_zeros() as usize];
        *destination = T::from_u64(destination.to_u64() | (value << b));
        *ordinal += 1;
        marked &= marked - 1;
    }
    Ok(())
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
    let (mut offset, remaining) = if transform == Transform::Plain {
        (0, values)
    } else {
        (integer::encode_initial(values[0], out)?, &values[1..])
    };
    let mut previous = values[0].to_u64();
    let word_mask = mask(T::BITS);
    let pack = packing::select_packer::<T>(layout);
    for chunk in remaining.chunks(128) {
        if transform == Transform::Plain {
            offset += encode_block_using(chunk, layout, &mut out[offset..], pack)?;
        } else {
            let mut residuals = [T::default(); 128];
            for (&value, residual) in chunk.iter().zip(&mut residuals) {
                let value = value.to_u64();
                let difference = value.wrapping_sub(previous) & word_mask;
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
        Transform::Plain => decode_stream::<T, 0>(input, layout, output),
        Transform::Delta => decode_stream::<T, 1>(input, layout, output),
        Transform::Delta1 => decode_stream::<T, 2>(input, layout, output),
        Transform::Zigzag => decode_stream::<T, 3>(input, layout, output),
    }
}

// Specialize once per stream so the dependent prefix-sum loop has no transform
// dispatch. The numeric constants are internal, with all callers listed above.
fn decode_stream<T: Word, const TRANSFORM: u8>(
    input: &[u8],
    layout: Layout,
    output: &mut [T],
) -> Result<usize> {
    // Only this measured family needs a fully specialized backend. Concrete
    // function items/closures preserve helper identities across the block loop;
    // no cached helper-pointer table or second parser is introduced.
    if T::BITS == 64 && TRANSFORM == 1 {
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        {
            if let Some(avx2) = crate::codec::backend::Avx2::detect() {
                return decode_stream_using::<T, TRANSFORM, false>(
                    input,
                    layout,
                    output,
                    move |input, width, layout, output| avx2.unpack(input, width, layout, output),
                    reconstruct_scalar::<T, TRANSFORM>,
                    if layout == Layout::Horizontal {
                        Some(move |input: &[u8], width, output: &mut [T], previous| {
                            lut_x86::plain_delta(avx2, input, width, output, previous)
                        })
                    } else {
                        None
                    },
                );
            }
            return decode_stream_using::<T, TRANSFORM, false>(
                input,
                layout,
                output,
                packing::unpack_sse2::<T>,
                reconstruct_scalar::<T, TRANSFORM>,
                None::<LutDecoder<T>>,
            );
        }
        #[cfg(not(all(target_arch = "x86_64", not(feature = "force-scalar"))))]
        return decode_stream_using::<T, TRANSFORM, false>(
            input,
            layout,
            output,
            packing::unpack_portable::<T>,
            reconstruct_scalar::<T, TRANSFORM>,
            None::<LutDecoder<T>>,
        );
    }
    let unpack = packing::select_unpacker::<T>();
    let reconstruct = select_reconstruct::<T, TRANSFORM>();
    if use_avx2::<T>() {
        decode_stream_using::<T, TRANSFORM, true>(
            input,
            layout,
            output,
            unpack,
            reconstruct,
            None::<LutDecoder<T>>,
        )
    } else {
        decode_stream_using::<T, TRANSFORM, false>(
            input,
            layout,
            output,
            unpack,
            reconstruct,
            None::<LutDecoder<T>>,
        )
    }
}

type LutDecoder<T> = fn(&[u8], u8, &mut [T], u64) -> u64;

fn decode_stream_using<T: Word, const TRANSFORM: u8, const AVX2: bool>(
    input: &[u8],
    layout: Layout,
    output: &mut [T],
    unpack: impl Fn(&[u8], u8, Layout, &mut [T]) -> Result<usize> + Copy,
    reconstruct: impl Fn(&mut [T], u64) -> u64,
    fused_lut: Option<impl Fn(&[u8], u8, &mut [T], u64) -> u64>,
) -> Result<usize> {
    let (mut offset, remaining, mut previous) = if TRANSFORM == 0 {
        (0, output, 0)
    } else {
        let (value, consumed) = integer::decode_initial::<T>(input)?;
        output[0] = value;
        if output.len() == 1 {
            return Ok(consumed);
        }
        (consumed, &mut output[1..], value.to_u64())
    };
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    let fused = TRANSFORM == 3 && T::BITS == 16 && layout == Layout::Vertical128;
    // Initialize exception scratch only when a fused sparse block needs it,
    // then reuse its initialized storage for the rest of this stream.
    let mut sparse_high = None;
    for chunk in remaining.chunks_mut(128) {
        // Restrict this run-fill optimization to the measured u16 path.
        // The type/transform conditions disappear from specialized hot loops.
        if T::BITS == 16 && TRANSFORM != 0 && input[offset..].first() == Some(&0x40) {
            let high = sparse_high.get_or_insert_with(|| [T::default(); 128]);
            let block = parse_mode1(&input[offset..], 0, chunk.len(), high)?;
            previous = reconstruct_zero_mode1::<T, TRANSFORM>(&block, chunk, previous);
            offset += block.consumed;
            continue;
        }
        if let Some(decode) = &fused_lut {
            if let Some(&width @ (9 | 10)) = input[offset..].first() {
                let end = 1 + bytes(chunk.len(), width);
                let wire = input[offset..].get(1..end).ok_or(Error::Truncated)?;
                previous = decode(wire, width, chunk, previous);
                offset += end;
                continue;
            }
        }
        // A plain width-zero block represents only zero residuals. Reconstruct
        // directly, including short blocks, without writing and rereading zeros.
        if input[offset..].first() == Some(&0) {
            if TRANSFORM == 2 {
                for value in chunk {
                    previous = previous.wrapping_add(1);
                    *value = T::from_u64(previous);
                }
            } else {
                chunk.fill(T::from_u64(previous));
            }
            offset += 1;
            continue;
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if fused && chunk.len() == 128 && input[offset..].first() == Some(&2) {
            let wire = input[offset..].get(1..33).ok_or(Error::Truncated)?;
            previous = reconstruction_x86::plain2(wire, chunk, previous);
            offset += 33;
            continue;
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if TRANSFORM == 3 && T::BITS == 32 && layout == Layout::Vertical128 && chunk.len() == 128 {
            if input[offset..].first() == Some(&0x42) {
                let high = sparse_high.get_or_insert_with(|| [T::default(); 128]);
                let block = parse_mode1(&input[offset..], 2, chunk.len(), high)?;
                previous = reconstruction_x86::sparse_u32::<T, AVX2>(&block, chunk, previous);
                offset += block.consumed;
                continue;
            }
            // Measured stream families concentrate plain blocks at these widths.
            // Check the full wire span before the fused kernel can modify output.
            if let Some(&width @ (2 | 5 | 32)) = input[offset..].first() {
                let end = 1 + usize::from(width) * 16;
                let wire = input[offset..].get(1..end).ok_or(Error::Truncated)?;
                previous = match width {
                    2 => reconstruction_x86::plain_u32::<T, 2, AVX2>(wire, chunk, previous),
                    5 => reconstruction_x86::plain_u32::<T, 5, AVX2>(wire, chunk, previous),
                    32 => reconstruction_x86::plain_u32::<T, 32, AVX2>(wire, chunk, previous),
                    _ => unreachable!(),
                };
                offset += end;
                continue;
            }
        }
        offset += decode_block_using::<T, AVX2>(&input[offset..], layout, chunk, unpack)?;
        if TRANSFORM != 0 {
            previous = reconstruct(chunk, previous);
        }
    }
    Ok(offset)
}

// A validated width-zero block changes the running value only at exceptions
// (Delta1 also increments at every position). Fill those intervening runs
// directly instead of materializing and scanning a complete residual block.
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
#[inline]
fn fill_short_run<T: Word>(run: &mut [T], value: T) {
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

#[inline]
fn difference<const TRANSFORM: u8>(residual: u64) -> u64 {
    match TRANSFORM {
        1 => residual,
        2 => residual.wrapping_add(1),
        3 => (residual >> 1) ^ 0u64.wrapping_sub(residual & 1),
        _ => unreachable!(),
    }
}

fn select_reconstruct<T: Word, const TRANSFORM: u8>() -> fn(&mut [T], u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if T::BITS == 32 && TRANSFORM != 0 {
        return reconstruction_x86::reconstruct_u32::<T, TRANSFORM>;
    }
    if TRANSFORM == 3 {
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
    zigzag_scalar::<T>
}

fn zigzag_scalar<T: Word>(chunk: &mut [T], mut previous: u64) -> u64 {
    // Four residuals share loop control; all intermediate sums wrap.
    // Narrowing only at output preserves arithmetic modulo the word size.
    let mut groups = chunk.chunks_exact_mut(4);
    for group in &mut groups {
        let a = difference::<3>(group[0].to_u64());
        let b = difference::<3>(group[1].to_u64());
        let c = difference::<3>(group[2].to_u64());
        let d = difference::<3>(group[3].to_u64());
        let ab = a.wrapping_add(b);
        let abc = ab.wrapping_add(c);
        let abcd = ab.wrapping_add(c.wrapping_add(d));
        group[0] = T::from_u64(previous.wrapping_add(a));
        group[1] = T::from_u64(previous.wrapping_add(ab));
        group[2] = T::from_u64(previous.wrapping_add(abc));
        group[3] = T::from_u64(previous.wrapping_add(abcd));
        previous = group[3].to_u64();
    }
    for value in groups.into_remainder() {
        *value = T::from_u64(previous.wrapping_add(difference::<3>(value.to_u64())));
        previous = value.to_u64();
    }
    previous
}

#[cfg(test)]
mod selector_tests {
    #[test]
    fn bitmap_word_count_matches_individual_bits_at_every_length() {
        for len in 0..=16 {
            for seed in 0..=255u8 {
                let bitmap: Vec<u8> = (0..len).map(|i| seed.rotate_left(i as u32)).collect();
                let expected = (0..len * 8)
                    .filter(|&bit| bitmap[bit / 8] & (1 << (bit % 8)) != 0)
                    .count();
                assert_eq!(super::bitmap_count(&bitmap), expected);
            }
        }
    }

    use super::{bits, bytes, select, Mode};
    use crate::codec::Word;

    // Direct mathematical scoring over the values, independent of histogram
    // aggregation. Strict comparisons encode the specified preference order.
    fn mathematical<T: Word>(values: &[T]) -> (Mode, u8) {
        let largest = values.iter().map(|v| bits(v.to_u64())).max().unwrap();
        if largest != 0 && values.iter().all(|v| *v == values[0]) {
            return (Mode::Equal, if largest == 63 { 64 } else { largest });
        }
        let mut selected = (Mode::Plain, largest);
        let mut best = 1 + bytes(values.len(), largest);
        for width in (0..largest).rev() {
            let mut count = 0;
            let mut upper_score = 0;
            for value in values {
                let length = bits(value.to_u64());
                if length > width {
                    count += 1;
                    let d = length - width;
                    upper_score += 1
                        + usize::from(d >= 8)
                        + 2 * usize::from(d >= 16)
                        + 3 * usize::from(d >= 20)
                        + 4 * usize::from(d >= 26);
                }
            }
            let bitmap = 2
                + values.len().div_ceil(8)
                + bytes(count, largest - width)
                + bytes(values.len(), width);
            if bitmap < best {
                best = bitmap;
                selected = (Mode::Bitmap(largest - width), width);
            }
            let variable = 2 + bytes(values.len(), width) + count + upper_score;
            if T::BITS != 8 && variable < best {
                best = variable;
                selected = (Mode::Vbyte, width);
            }
        }
        if selected.1 == 63 {
            (Mode::Plain, 64)
        } else {
            selected
        }
    }

    fn check<T: Word>() {
        let mut random = 0x1234_5678_9abc_def0u64;
        for count in 1..=128 {
            for maximum in [0, 1, 7, 8, 15, 16, 19, 20, 25, 26, 31, 32, 63, 64] {
                let mut values = vec![T::default(); count];
                for (i, value) in values.iter_mut().enumerate() {
                    random ^= random << 13;
                    random ^= random >> 7;
                    random ^= random << 17;
                    let width = maximum.min(T::BITS);
                    let mask = if width == 0 {
                        0
                    } else {
                        u64::MAX >> (64 - width)
                    };
                    *value = T::from_u64(if i % 5 == 0 {
                        random & mask
                    } else {
                        random & mask & 15
                    });
                }
                assert_eq!(select(&values), mathematical(&values));
            }
            for value in [0, 1, 127, 255, 1 << 62, u64::MAX] {
                let values = vec![T::from_u64(value); count];
                assert_eq!(select(&values), mathematical(&values));
            }
        }
    }

    #[test]
    fn cumulative_scores_preserve_mathematical_selection_and_ties() {
        check::<u8>();
        check::<u16>();
        check::<u32>();
        check::<u64>();
    }
}

#[cfg(test)]
mod short_run_tests {
    #[test]
    fn short_fill_exact_ranges_and_nonuniform_bytes() {
        for len in 0..=128 {
            for value in [0u16, 1, 0x1234, 0xff01, u16::MAX] {
                let mut output = [0xa55au16; 130];
                super::fill_short_run(&mut output[1..len + 1], value);
                assert_eq!([output[0], output[len + 1]], [0xa55a; 2]);
                assert!(output[1..len + 1].iter().all(|&v| v == value));
                assert!(output[len + 1..].iter().all(|&v| v == 0xa55a));
            }
        }
    }
}

#[cfg(test)]
mod position_group_tests {
    fn scalar(positions: &[u8], count: usize) -> bool {
        positions.iter().all(|&p| usize::from(p) < count)
            && positions.windows(2).all(|pair| pair[0] < pair[1])
    }

    #[test]
    fn grouped_positions_exhaustive_adjacent_bytes_and_predecessors() {
        for first in 0..=255u8 {
            for second in 0..=255u8 {
                for index in 0..7 {
                    let mut positions = [0, 1, 2, 3, 4, 5, 6, 7];
                    positions[index] = first;
                    positions[index + 1] = second;
                    for count in [1, 7, 8, 127, 128] {
                        assert_eq!(
                            super::valid_positions(&positions, count),
                            scalar(&positions, count)
                        );
                    }
                }
                // Exercise the first lane's threshold independently, including
                // 128, which must reject every possible valid current byte.
                let mut positions = [0, 1, 2, 3, 4, 5, 6, 7];
                positions[0] = first;
                positions[1] = second;
                for minimum in [0u64, 1, 127, 128] {
                    let expected = scalar(&positions, 128) && u64::from(first) >= minimum;
                    assert_eq!(
                        super::valid_position_group(&positions, minimum, 128),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn grouped_positions_every_length_count_tail_and_bad_byte() {
        for len in 1..=128 {
            let mut positions: Vec<u8> = (0..len as u8).collect();
            for count in 1..=128 {
                assert_eq!(
                    super::valid_positions(&positions, count),
                    scalar(&positions, count)
                );
            }
            for index in 0..len {
                let original = positions[index];
                for byte in 0..=255u8 {
                    positions[index] = byte;
                    assert_eq!(
                        super::valid_positions(&positions, 128),
                        scalar(&positions, 128)
                    );
                    assert_eq!(
                        super::valid_positions(&positions, len),
                        scalar(&positions, len)
                    );
                }
                positions[index] = original;
            }
        }
    }

    #[test]
    fn grouped_positions_valid_sparse_subsets_and_overlapping_tails() {
        let mut random = 0x1234_5678u32;
        for len in 1..=128 {
            for shape in 0..12 {
                let domain = len + (128 - len) * (shape % 4) / 3;
                let mut positions: Vec<u8> = (0..domain as u8).collect();
                for index in 0..len {
                    random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                    let other = index + random as usize % (domain - index);
                    positions.swap(index, other);
                }
                positions.truncate(len);
                positions.sort_unstable();
                for count in 1..=128 {
                    assert_eq!(
                        super::valid_positions(&positions, count),
                        scalar(&positions, count)
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod literal_prefix_tests {
    use super::*;

    fn scalar(input: &[u8], mut offset: usize, high: &mut [u16]) -> Result<(usize, bool)> {
        let mut invalid = false;
        for value in high {
            let (decoded, consumed) = integer::decode_vbyte::<u16>(&input[offset..])?;
            *value = decoded;
            invalid |= decoded == 0;
            offset += consumed;
        }
        Ok((offset, invalid))
    }

    fn compare(input: &[u8], count: usize) {
        for end in 0..=input.len() {
            let mut expected = vec![0xa55a; count];
            let mut actual = expected.clone();
            let reference = scalar(&input[..end], 0, &mut expected);
            assert_eq!(
                decode_literal_highs(&input[..end], 0, &mut actual),
                reference
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn literal_prefix_exact_unaligned_spans_and_output_canaries() {
        for count in 0..=128 {
            for skew in 0..8 {
                let mut input = vec![0xff; skew];
                input.extend((0..count).map(|index| (index % 176 + 1) as u8));
                let mut output = vec![0xa55au16; count + 2];
                assert_eq!(
                    decode_literal_highs(&input[skew..], 0, &mut output[1..count + 1]),
                    Ok((count, false))
                );
                assert_eq!(output[0], 0xa55a);
                assert_eq!(output[count + 1], 0xa55a);
                for (actual, expected) in output[1..count + 1].iter().zip(&input[skew..]) {
                    assert_eq!(*actual, u16::from(*expected));
                }
            }
        }
    }

    #[test]
    fn literal_prefix_all_byte_values_at_each_window_position() {
        for index in 0..16 {
            for byte in 0..=255u8 {
                let mut input = vec![23u8; 24];
                input[index] = byte;
                compare(&input, 16);
            }
        }
    }

    #[test]
    fn literal_prefix_mixed_encodings_all_counts_and_truncations() {
        let encodings: &[&[u8]] = &[
            &[1],
            &[176],
            &[177, 0],
            &[240, 255],
            &[241, 0, 0],
            &[241, 78, 191],
            &[249, 1, 0, 0],
            &[254, 2, 0, 0, 0, 0, 0, 0, 0],
            &[0],
            &[242, 0, 0],
            &[255],
        ];
        for count in 0..=128 {
            for rotation in 0..encodings.len() {
                let mut input = Vec::new();
                for index in 0..count {
                    input.extend_from_slice(encodings[(index + rotation) % encodings.len()]);
                }
                compare(&input, count);
            }
            // Long literal runs exercise both all-zero detection and SIMD
            // widening, plus every exact tail count.
            compare(&vec![176; count], count);
            compare(&vec![0; count], count);
        }
    }

    #[test]
    fn literal_prefix_zero_error_priority_and_no_output_mutation() {
        for count in 1..=128usize {
            let mut input = vec![0x40, count as u8];
            input.resize(2 + count, 1);
            input[2] = 0;
            // Zero highs are rejected before missing/invalid position bytes.
            let mut output = vec![0xa55au16; count];
            assert_eq!(
                decode_block(&input, Layout::Horizontal, &mut output),
                Err(Error::InvalidEncoding)
            );
            assert!(output.iter().all(|&value| value == 0xa55a));
            if count > 1 {
                input[1 + count] = 249;
                assert_eq!(
                    decode_block(&input, Layout::Horizontal, &mut output),
                    Err(Error::Truncated)
                );
                assert!(output.iter().all(|&value| value == 0xa55a));
            }
        }
        assert_eq!(
            decode_block(&[0x40, 0], Layout::Horizontal, &mut [0u16; 1]),
            Err(Error::InvalidEncoding)
        );
    }
}

#[cfg(all(test, target_arch = "x86_64", not(feature = "force-scalar")))]
mod stream_backend_tests {
    use super::*;

    fn check(wire: &[u8], expected: &[u64], layout: Layout, truncate: bool) {
        let ends: Vec<_> = if truncate {
            (0..=wire.len()).collect()
        } else {
            vec![wire.len()]
        };
        for end in ends {
            let mut sse2 = vec![0xface; expected.len() + 2];
            let mut selected = sse2.clone();
            let mut scalar = sse2.clone();
            let result = decode_stream_using::<u64, 1, false>(
                &wire[..end],
                layout,
                &mut sse2[1..expected.len() + 1],
                packing::unpack_sse2::<u64>,
                reconstruct_scalar::<u64, 1>,
                None::<LutDecoder<u64>>,
            );
            let portable = decode_stream_using::<u64, 1, false>(
                &wire[..end],
                layout,
                &mut scalar[1..expected.len() + 1],
                packing::unpack_portable::<u64>,
                reconstruct_scalar::<u64, 1>,
                None::<LutDecoder<u64>>,
            );
            assert_eq!(result, portable);
            assert_eq!(
                result,
                decode(
                    &wire[..end],
                    layout,
                    Transform::Delta,
                    &mut selected[1..expected.len() + 1]
                )
            );
            for output in [&sse2, &selected, &scalar] {
                assert_eq!([output[0], output[expected.len() + 1]], [0xface; 2]);
                if end == wire.len() {
                    assert_eq!(result, Ok(end));
                    assert_eq!(&output[1..expected.len() + 1], expected);
                } else {
                    assert!(result.is_err());
                }
            }
        }
    }

    #[test]
    fn sse2_stream_all_widths_tails_and_wrapping_match_selected_and_scalar() {
        for layout in [Layout::Horizontal, Layout::Vertical128] {
            for width in (0..=62).chain([64]) {
                for tail in 1..=128 {
                    let mut wire = vec![0xa5; 10];
                    let initial = u64::MAX - 17;
                    let n = integer::encode_initial(initial, &mut wire).unwrap();
                    wire.truncate(n);
                    let mut expected = vec![initial];
                    let mut previous = initial;
                    for count in [128, tail] {
                        let values: Vec<_> = (0..count)
                            .map(|i| {
                                (i as u64).wrapping_mul(0x7139_902a_ff00_a137)
                                    & if width == 0 { 0 } else { mask(width) }
                            })
                            .collect();
                        wire.push(if width == 64 { 63 } else { width });
                        let block_layout = layout_for::<u64>(layout, count).unwrap();
                        let mut payload = vec![0; bytes(count, width)];
                        packing::pack(&values, width, block_layout, &mut payload).unwrap();
                        wire.extend_from_slice(&payload);
                        for value in values {
                            previous = previous.wrapping_add(value);
                            expected.push(previous);
                        }
                    }
                    check(
                        &wire,
                        &expected,
                        layout,
                        matches!(width, 9 | 10 | 33 | 64) && matches!(tail, 1 | 7 | 128),
                    );
                }
            }
        }
    }

    #[test]
    fn sse2_stream_exception_modes_share_validation() {
        for mode in 0..4 {
            let residuals: Vec<u64> = (0..128)
                .map(|i| match mode {
                    0 => (i * 7 % 511) as u64,
                    1 => {
                        if i == 63 {
                            1 << 40
                        } else {
                            1
                        }
                    }
                    2 => {
                        if i % 2 == 0 {
                            1024
                        } else {
                            1
                        }
                    }
                    _ => 123,
                })
                .collect();
            let mut wire = vec![0; 2048];
            let initial = u64::MAX - 23;
            let n = integer::encode_initial(initial, &mut wire).unwrap();
            let len = encode_block(&residuals, Layout::Horizontal, &mut wire[n..]).unwrap();
            assert_eq!(wire[n] >> 6, mode);
            wire.truncate(n + len);
            let mut expected = vec![initial];
            let mut previous = initial;
            for value in residuals {
                previous = previous.wrapping_add(value);
                expected.push(previous);
            }
            check(&wire, &expected, Layout::Horizontal, true);
            // Header corruption must produce the same error through each backend.
            wire[n] = 0x80;
            wire[n + 1] = 0;
            let mut a = [0u64; 129];
            let mut b = a;
            assert_eq!(
                decode_stream_using::<u64, 1, false>(
                    &wire,
                    Layout::Horizontal,
                    &mut a,
                    packing::unpack_sse2::<u64>,
                    reconstruct_scalar::<u64, 1>,
                    None::<LutDecoder<u64>>
                ),
                decode(&wire, Layout::Horizontal, Transform::Delta, &mut b)
            );
        }
    }
}
