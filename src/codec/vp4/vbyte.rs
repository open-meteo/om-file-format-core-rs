//! Variable-byte exceptions, including the raw escape and position list.
use super::{bytes, integer, Error, Result, Word};

// The parser alone constructs this metadata, after validating every exception.
// It borrows initialized caller scratch so raw and fused decoding share exactly
// the same validation and leave output untouched until parsing succeeds.
pub(super) struct VbyteBlock<'wire, 'scratch, T> {
    pub(super) width: u8,
    pub(super) low: &'wire [u8],
    pub(super) high: &'scratch [T],
    pub(super) positions: &'wire [u8],
    pub(super) consumed: usize,
}

#[inline(always)]
pub(super) fn parse_vbyte<'wire, 'scratch, T: Word>(
    input: &'wire [u8],
    b: u8,
    count: usize,
    high: &'scratch mut [T; 128],
) -> Result<VbyteBlock<'wire, 'scratch, T>> {
    debug_assert!((1..=128).contains(&count));
    let k = usize::from(*input.get(1).ok_or(Error::Truncated)?);
    if T::BITS == 8 || b >= T::BITS || k == 0 || k > count {
        return Err(Error::InvalidEncoding);
    }
    if T::BITS == 16 && b == 0 {
        if let Some((positions, consumed)) = super::arch::sparse(input, count, k, high) {
            return Ok(VbyteBlock {
                width: 0,
                low: &[],
                high: &high[..k],
                positions,
                consumed,
            });
        }
    }
    let low_end = 2 + bytes(count, b);
    let low = input.get(2..low_end).ok_or(Error::Truncated)?;
    let mut offset = low_end;
    // An eight-byte window can include following positions or payload.
    // Only the first k bytes belong to this literal list. All literal
    // values fit when the exception field has at least eight bits.
    if matches!(T::BITS, 16 | 32) && k <= 8 && T::BITS - b >= 8 {
        if let Some(data) = input[offset..].first_chunk::<8>() {
            let word = u64::from_le_bytes(*data);
            let active = u64::MAX >> (64 - 8 * k);
            if nonliteral(word) & active == 0 {
                if has_zero(word | (!active & ONES)) {
                    return Err(Error::InvalidEncoding);
                }
                for (value, &byte) in high[..8].iter_mut().zip(data) {
                    *value = T::from_u64(u64::from(byte));
                }
                return validated(input, count, b, low, &high[..k], offset + k);
            }
        }
    }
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
    } else if matches!(T::BITS, 16 | 32) && b == 0 {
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
    validated(input, count, b, low, high, offset)
}

#[inline(always)]
fn validated<'wire, 'scratch, T: Word>(
    input: &'wire [u8],
    count: usize,
    b: u8,
    low: &'wire [u8],
    high: &'scratch [T],
    offset: usize,
) -> Result<VbyteBlock<'wire, 'scratch, T>> {
    let k = high.len();
    let positions = input.get(offset..offset + k).ok_or(Error::Truncated)?;
    if !valid_positions(positions, count) {
        return Err(Error::InvalidEncoding);
    }
    Ok(VbyteBlock {
        width: b,
        low,
        high,
        positions,
        consumed: offset + k,
    })
}

const HIGH: u64 = 0x8080_8080_8080_8080;
const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
const BIAS: u64 = 0x4f4f_4f4f_4f4f_4f4f;
const ONES: u64 = 0x0101_0101_0101_0101;

#[inline(always)]
fn nonliteral(word: u64) -> u64 {
    word & HIGH & ((word & LOW) + BIAS)
}
#[inline(always)]
fn has_zero(word: u64) -> bool {
    word.wrapping_sub(ONES) & !word & HIGH != 0
}

// Width-zero u16 and u32 exceptions need only nonzero validation after the integer
// decoder's range check. Inspect a bounded literal window once; mixed windows
// consume their literal prefix before the existing decoder handles one value.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn decode_literal_highs<T: Word>(
    input: &[u8],
    mut offset: usize,
    high: &mut [T],
) -> Result<(usize, bool)> {
    debug_assert!(matches!(T::BITS, 16 | 32));
    let mut ordinal = 0;
    let mut invalid = false;
    while ordinal < high.len() {
        if high.len() - ordinal >= 8 {
            if let Some(data) = input[offset..].get(..8) {
                let word = u64::from_le_bytes(data.try_into().expect("exact literal window"));
                // A byte is >=177 iff its high bit is set and its low seven
                // bits are >=49. Adding 79 tests that threshold without any
                // cross-byte carry (127+79 is below 256).
                let nonliteral = nonliteral(word);
                let literals = nonliteral.trailing_zeros() as usize / 8;
                if literals == 8 {
                    for (value, &byte) in high[ordinal..ordinal + 8].iter_mut().zip(data) {
                        *value = T::from_u64(u64::from(byte));
                    }
                    // This detects whether any lane is zero. A borrow can mark
                    // a following lane too, but cannot create a false any-zero.
                    invalid |= has_zero(word);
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
pub(super) fn valid_position_group(group: &[u8], minimum: u64, count: usize) -> bool {
    debug_assert!(minimum <= 128 && (1..=128).contains(&count));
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
pub(super) fn valid_positions(positions: &[u8], count: usize) -> bool {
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

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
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
