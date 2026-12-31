//! Bounded bitmap exception spans and scalar patching.
use super::{bytes, Error, Result, Word};

// Bitmap spans are bounded here; upper-value validation belongs to the merger.
pub(in crate::codec) struct BitmapBlock<'a> {
    pub(super) e: u8,
    pub(super) bitmap: &'a [u8],
    pub(super) upper: &'a [u8],
    pub(super) low: &'a [u8],
    pub(super) k: usize,
    pub(super) consumed: usize,
}

impl BitmapBlock<'_> {
    /// Dispatch once for exception words of at most one byte.
    #[inline]
    pub(super) fn merge<T: Word>(&self, width: u8, output: &mut [T]) -> Result<()> {
        macro_rules! widths {
            ($($e:literal),*) => {
                match self.e {
                    $($e => merge_small::<T, $e>(self.bitmap, self.upper, width, output),)*
                    _ => unreachable!(),
                }
            };
        }
        widths!(1, 2, 3, 4, 5, 6, 7, 8)
    }
}

#[inline(always)]
pub(super) fn parse_bitmap<T: Word>(input: &[u8], b: u8, count: usize) -> Result<BitmapBlock<'_>> {
    let e = *input.get(1).ok_or(Error::Truncated)?;
    if e == 0 || b >= T::BITS || e > T::BITS - b {
        return Err(Error::InvalidEncoding);
    }
    let bitmap_len = count.div_ceil(8);
    let bitmap = input.get(2..2 + bitmap_len).ok_or(Error::Truncated)?;
    if count & 7 != 0 && bitmap[bitmap_len - 1] >> (count & 7) != 0 {
        return Err(Error::InvalidEncoding);
    }
    let k = bitmap_count(bitmap);
    if k == 0 {
        return Err(Error::InvalidEncoding);
    }
    let high_len = bytes(k, e);
    let low_start = 2 + bitmap_len + high_len;
    let len = low_start + bytes(count, b);
    let input = input.get(..len).ok_or(Error::Truncated)?;
    Ok(BitmapBlock {
        e,
        bitmap,
        upper: &input[2 + bitmap_len..low_start],
        low: &input[low_start..],
        k,
        consumed: len,
    })
}

// Every block has at most 128 marks. For 8..=16 bytes, align the
// last eight with the end of the bitmap. Overlapping bits agree.
#[inline(always)]
pub(super) fn bitmap_bits(bitmap: &[u8]) -> u128 {
    debug_assert!((8..=16).contains(&bitmap.len()));
    let first = u64::from_le_bytes(*bitmap.first_chunk().unwrap());
    let last = u64::from_le_bytes(*bitmap.last_chunk().unwrap());
    u128::from(first) | (u128::from(last) << (8 * (bitmap.len() - 8)))
}

#[inline(always)]
pub(super) fn bitmap_count(bitmap: &[u8]) -> usize {
    if bitmap.len() >= 8 {
        return bitmap_bits(bitmap).count_ones() as usize;
    }
    bitmap.iter().map(|b| b.count_ones() as usize).sum()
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
    let (words, remainder) = bitmap.as_chunks::<8>();
    for &word in words {
        let marked = u64::from_le_bytes(word);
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
        // Use a single halfword load for fields that may straddle bytes.
        let value = if cfg!(any(target_arch = "aarch64", target_arch = "wasm32")) {
            // Only widths that straddle bytes need a pair. At the exact
            // end, the parser guarantees the field fits in the last byte.
            let byte = bit / 8;
            let window = if 8 % E != 0 && byte + 2 <= upper.len() {
                u16::from_le_bytes(upper[byte..byte + 2].try_into().unwrap())
            } else {
                u16::from(upper[byte])
            };
            u64::from(window >> shift)
        } else {
            let mut value = u64::from(upper[bit / 8]) >> shift;
            if shift + E > 8 {
                value |= u64::from(upper[bit / 8 + 1]) << (8 - shift);
            }
            value
        } & ((1 << E) - 1);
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

#[cfg(all(
    not(feature = "force-scalar"),
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    )
))]
pub(in crate::codec) static EXPAND: [[u8; 16]; 256] = shuffle_table(false, 2).0;

#[cfg(all(
    not(feature = "force-scalar"),
    any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    )
))]
// Map marked lanes to their rank (expansion) or rank to lane (compaction).
// Out-of-range indices zero the unused lanes in either direction.
pub(in crate::codec) const fn shuffle_table<const SIZE: usize, const MASKS: usize>(
    compact: bool,
    bytes: usize,
) -> ([[u8; SIZE]; MASKS], [u8; MASKS]) {
    let mut table = [[255; SIZE]; MASKS];
    let mut counts = [0; MASKS];
    let mut mask = 0;
    while mask < MASKS {
        let mut lane = 0;
        let mut rank = 0;
        while lane < SIZE / bytes {
            if mask & (1 << lane) != 0 {
                let (dst, src) = if compact { (rank, lane) } else { (lane, rank) };
                let mut byte = 0;
                while byte < bytes {
                    table[mask][bytes * dst + byte] = (bytes * src + byte) as u8;
                    byte += 1;
                }
                rank += 1;
            }
            lane += 1;
        }
        counts[mask] = rank as u8;
        mask += 1;
    }
    (table, counts)
}
