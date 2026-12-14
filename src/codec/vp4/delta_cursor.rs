//! Forward access to a single short horizontal u64 Delta stream. Validate
//! the entire block before yielding even its initial value.
use super::{bitmap::parse_bitmap, bytes, integer, Error, Result};

pub(crate) struct Cursor<'a> {
    low: &'a [u8],
    width: usize,
    upper: &'a [u8],
    extra: usize,
    marked: u64,
    ordinal: usize,
    position: usize,
    value: u64,
}

impl<'a> Cursor<'a> {
    #[inline]
    pub(crate) fn parse(input: &'a [u8], count: usize, start: usize) -> Result<Option<Self>> {
        // At most 64 residuals so the bitmap fits one word.
        if !(1..=65).contains(&count) || start >= count {
            return Ok(None);
        }
        let (value, used) = integer::decode_initial::<u64>(input)?;
        let input = &input[used..];
        let header = if count == 1 {
            0
        } else {
            *input.first().ok_or(Error::Truncated)?
        };
        let width = header & 63;
        let n = count - 1;
        let mut ordinal = 0;
        let mut high = 0;
        let (low, upper, extra, marked) = match header {
            0 if count == 1 => (&[][..], &[][..], 0, 0),
            8..=12 => (
                input.get(1..1 + bytes(n, width)).ok_or(Error::Truncated)?,
                &[][..],
                0,
                0,
            ),
            0x88..=0x8c if matches!(input.get(1), Some(1..=4)) => {
                let block = parse_bitmap::<u64>(input, width, n)?;
                let marked = if let Ok(bits) = block.bitmap.try_into() {
                    u64::from_le_bytes(bits)
                } else {
                    block
                        .bitmap
                        .iter()
                        .rev()
                        .fold(0, |acc, &b| acc << 8 | u64::from(b))
                };
                if start != 0 {
                    ordinal = (marked << (64 - start)).count_ones() as usize;
                }
                // Use the following validated lows for bounded word loads
                // across the high/low boundary. No slot padding is needed.
                let wire = &input[2 + block.bitmap.len()..block.consumed];
                high = match block.e {
                    1 => checked_sum::<1>(wire, block.k, ordinal),
                    2 => checked_sum::<2>(wire, block.k, ordinal),
                    3 => checked_sum::<3>(wire, block.k, ordinal),
                    _ => checked_sum::<4>(wire, block.k, ordinal),
                }?;
                (block.low, wire, block.e as usize, marked)
            }
            _ => return Ok(None),
        };
        let width = width as usize;
        let sum = if start == 0 {
            0
        } else {
            match width {
                8 => prefix(low, 8, start),
                9 => prefix(low, 9, start),
                10 => prefix(low, 10, start),
                11 => prefix(low, 11, start),
                _ => prefix(low, 12, start),
            }
        };
        Ok(Some(Self {
            low,
            width,
            upper,
            extra,
            marked,
            ordinal,
            position: start,
            value: value.wrapping_add(sum + (high << width)),
        }))
    }

    pub(crate) fn value(&self) -> u64 {
        self.value
    }

    // The planner visits entries in increasing order within the parsed slot.
    #[inline]
    pub(crate) fn advance(&mut self, end: usize) -> u64 {
        while self.position < end {
            let mut delta = field(self.low, self.width, self.position);
            if self.marked >> self.position & 1 != 0 {
                delta |= field(self.upper, self.extra, self.ordinal) << self.width;
                self.ordinal += 1;
            }
            self.value = self.value.wrapping_add(delta);
            self.position += 1;
        }
        self.value
    }
}

#[inline]
fn field(input: &[u8], width: usize, i: usize) -> u64 {
    let bit = width * i;
    let byte = bit / 8;
    if byte + 4 <= input.len() {
        let word = u32::from_le_bytes(input[byte..byte + 4].try_into().unwrap());
        return u64::from((word >> (bit % 8)) & ((1 << width) - 1));
    }
    tail_field(input, width, bit)
}

#[inline(never)]
fn tail_field(input: &[u8], width: usize, bit: usize) -> u64 {
    let word = input[bit / 8..]
        .iter()
        .rev()
        .fold(0, |acc, &b| acc << 8 | u64::from(b));
    (word >> (bit % 8)) & ((1 << width) - 1)
}

// Validate up to sixteen fields per word, including those after the
// prefix. Sum the prefix by counting the set bits in each bit plane.
#[inline]
fn checked_sum<const E: usize>(wire: &[u8], count: usize, prefix: usize) -> Result<u64> {
    // One bit at the bottom of each E-bit field, starting at bit zero.
    let ones = (u64::MAX / ((1 << E) - 1)) >> (64 % E);
    let mut sum = 0;
    for i in (0..count).step_by(16) {
        let bytes = &wire[i / 8 * E..];
        let word = if let Some(group) = bytes.first_chunk::<8>() {
            u64::from_le_bytes(*group)
        } else {
            bytes
                .iter()
                .rev()
                .fold(0, |acc, &b| acc << 8 | u64::from(b))
        };
        let valid = ones & (u64::MAX >> (64 - E * (count - i).min(16)));
        let bits = (0..E).fold(0, |bits, j| bits | (word >> j));
        if bits & valid != valid {
            return Err(Error::InvalidEncoding);
        }
        if i < prefix {
            let used = ones & (u64::MAX >> (64 - E * (prefix - i).min(16)));
            for bit in 0..E {
                sum += u64::from(((word >> bit) & used).count_ones()) << bit;
            }
        }
    }
    Ok(sum)
}

// Each group of eight starts on a byte boundary. Split adjacent pairs
// into double-width lanes. Even 64 W-bit values fit in 2W bits for W>=8.
#[inline(always)]
fn prefix(input: &[u8], w: usize, start: usize) -> u64 {
    let mut sum = 0;
    let mask = ((1u64 << w) - 1) * (1 + (1 << (2 * w)));
    let mut i = 0;
    while i < start {
        let byte = i / 8 * w;
        let rest = &input[byte..];
        if rest.len() < 8 {
            break;
        }
        let group = &rest[..w.min(rest.len())];
        let mut first = u64::from_le_bytes(group[..8].try_into().unwrap());
        // Align field four in the overlapping final word, even for
        // a short final group. Ignore fields beyond the requested end.
        let mut last = u64::from_le_bytes(group[group.len() - 8..].try_into().unwrap())
            >> (64 + 4 * w - 8 * group.len());
        let len = start - i;
        if len < 8 {
            first &= (1 << (len.min(4) * w)) - 1;
            last &= (1 << (len.saturating_sub(4) * w)) - 1;
        }
        sum += (first & mask) + ((first >> w) & mask) + (last & mask) + ((last >> w) & mask);
        i += 8;
    }
    sum = (sum + (sum >> (2 * w))) & ((1 << (2 * w)) - 1);
    for j in i..start {
        sum += field(input, w, j);
    }
    sum
}
