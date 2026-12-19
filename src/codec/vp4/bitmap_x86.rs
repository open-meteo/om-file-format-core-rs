//! Bounded dense bitmap expansion. Optional instructions are selected per stream.
use crate::codec::x86::{load128, store128, store256};
use crate::codec::{Error, Result, Word};
use core::arch::x86_64::*;

// PSHUFB zeros any index with its sign bit set, including the shared
// table's 0xff marker. The counts advance the compact exception stream.
const EXPANSION: ([[u8; 16]; 16], [u8; 16]) = super::bitmap::shuffle_table(false, 4);

// Only the AVX2-checked block-decoder selector exposes this entry. The decoder
// validates bitmap padding and the exact upper span before writing low parts.
pub(super) fn merge_u32<T: Word, const E: usize>(
    bitmap: &[u8],
    upper: &[u8],
    b: u8,
    output: &mut [T],
) -> Result<()> {
    assert_eq!(T::BITS, 32);
    assert!(matches!(E, 2 | 3));
    assert!(usize::from(b) + E <= 32);
    assert_eq!(output.len(), 128);
    let bitmap: &[u8; 16] = bitmap.try_into().expect("full-block bitmap");
    // SAFETY: the block decoder selector checked AVX2.
    unsafe { merge::<T, E>(bitmap, upper, b, output.try_into().unwrap()) }
}

#[target_feature(enable = "avx2")]
fn merge<T: Word, const E: usize>(
    bitmap: &[u8; 16],
    upper: &[u8],
    b: u8,
    output: &mut [T; 128],
) -> Result<()> {
    let mut ordinal = 0;
    let shifts = _mm_setr_epi32(0, E as i32, (2 * E) as i32, (3 * E) as i32);
    let mask = _mm_set1_epi32((1 << E) - 1);
    let low_shift = _mm_cvtsi32_si128(i32::from(b));
    // Share the row arithmetic, but expose each byte's two fixed nibble
    // positions so extraction and loop control need not repeat per row.
    macro_rules! merge_row {
        ($nibble:expr, $row:expr) => {{
            let nibble = $nibble;
            let row = $row;
            if nibble != 0 {
                let bit = ordinal * E;
                let start = bit / 8;
                let bytes = &upper[start..];
                let packed = match bytes {
                    [a, b, c, d, ..] => u32::from_le_bytes([*a, *b, *c, *d]),
                    [a, b, c] => u32::from_le_bytes([*a, *b, *c, 0]),
                    [a, b] => u32::from_le_bytes([*a, *b, 0, 0]),
                    [a] => u32::from(*a),
                    [] => 0,
                } >> (bit % 8);
                let compact =
                    _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(packed as i32), shifts), mask);
                let shuffle = load128(&EXPANSION.0[usize::from(nibble)]);
                let expanded = _mm_shuffle_epi8(compact, shuffle);
                let zero_lanes = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                    expanded,
                    _mm_setzero_si128(),
                ))) as u8;
                if zero_lanes & nibble != 0 {
                    // Preserve scalar partial-error output: preceding rows are already
                    // patched; this row writes only the marked lanes before its first
                    // zero upper, in increasing position order.
                    let mut rank = 0;
                    for lane in 0..4 {
                        if nibble & (1 << lane) != 0 {
                            let value = (packed >> (rank * E)) & ((1 << E) - 1);
                            if value == 0 {
                                return Err(Error::InvalidEncoding);
                            }
                            let dst = &mut output[row * 4 + lane];
                            *dst = T::from_u64(dst.to_u64() | u64::from(value << b));
                            rank += 1;
                        }
                    }
                    unreachable!("a marked zero lane was detected");
                }
                let dst = &mut output[row * 4..];
                let patched = _mm_or_si128(load128(dst), _mm_sll_epi32(expanded, low_shift));
                store128(dst, patched);
                ordinal += usize::from(EXPANSION.1[usize::from(nibble)]);
            }
        }};
    }
    for (byte_index, &byte) in bitmap.iter().enumerate() {
        merge_row!(byte & 15, byte_index * 2);
        merge_row!(byte >> 4, byte_index * 2 + 1);
    }
    Ok(())
}

pub(super) fn expand_u16<T: Word>(bitmap: &[u8], upper: &[u8], e: u8, output: &mut [T]) -> bool {
    assert_eq!(T::BITS, 16);
    assert_eq!(output.len(), 128);
    let bitmap: &[u8; 16] = bitmap.try_into().unwrap();
    // SAFETY: the stream selector checked AVX2.
    unsafe { expand(bitmap, upper, e, output.try_into().unwrap()) }
}

#[target_feature(enable = "avx2")]
fn expand<T: Word>(bitmap: &[u8; 16], upper: &[u8], e: u8, output: &mut [T; 128]) -> bool {
    // Up to 128 four-bit exceptions. Pad locally for the last unaligned
    // word, which may start at the end of the stream for empty rows.
    let mut padded = [0u8; 72];
    padded[..upper.len()].copy_from_slice(upper);
    let shifts = _mm256_mullo_epi32(
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        _mm256_set1_epi32(e.into()),
    );
    let mask = _mm256_set1_epi32((1 << e) - 1);
    let mut bit = 0usize;
    let mut bad = _mm_setzero_si128();
    for (i, &byte) in bitmap.iter().enumerate() {
        let packed = u64::from_le_bytes(padded[bit / 8..][..8].try_into().unwrap()) >> (bit % 8);
        bit += byte.count_ones() as usize * usize::from(e);
        let lanes = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_set1_epi32(packed as i32), shifts),
            mask,
        );
        let compact = _mm_packus_epi32(
            _mm256_castsi256_si128(lanes),
            _mm256_extracti128_si256::<1>(lanes),
        );
        let shuffle = load128(&super::bitmap::EXPAND[byte as usize]);
        let row = _mm_shuffle_epi8(compact, shuffle);
        // A zero is invalid only in a marked lane (shuffle sign bit clear).
        bad = _mm_or_si128(
            bad,
            _mm_andnot_si128(shuffle, _mm_cmpeq_epi16(row, _mm_setzero_si128())),
        );
        store128(&mut output[i * 8..], row);
    }
    // Replay invalid blocks with the ordinary parser for exact partial output.
    _mm_movemask_epi8(bad) == 0
}

// Select once per vertical Zigzag stream. Returning None on an invalid
// upper value replays the ordinary block decoder, which rewrites the lows
// and preserves partial output through the first bad exception.
pub(super) fn select_zigzag<T: Word>() -> Option<impl Fn(&[u8], &mut [T], u64) -> super::FusedResult>
{
    if T::BITS != 16 {
        return None;
    }
    let cpu = crate::codec::backend::Avx512Vbmi2::detect()?;
    Some(move |input: &[u8], output: &mut [T], previous| cpu.decode_bitmap(input, output, previous))
}

impl crate::codec::backend::Avx512Vbmi2 {
    #[inline]
    fn decode_bitmap<T: Word>(
        self,
        input: &[u8],
        output: &mut [T],
        previous: u64,
    ) -> super::FusedResult {
        if output.len() != 128 || !matches!(input, [0x80 | 0x81, 2..=4, ..]) {
            return None;
        }
        let block = super::bitmap::parse_bitmap::<T>(input, input[0] & 1, 128).ok()?;
        let expand = if block.low.is_empty() {
            expand_zigzag::<T, false>
        } else {
            expand_zigzag::<T, true>
        };
        // SAFETY: Avx512Vbmi2 proves the expansion kernel's target features.
        let carry = unsafe { expand(self, &block, output.try_into().unwrap(), previous) }?;
        Some(Ok((block.consumed, carry)))
    }
}

#[target_feature(enable = "avx512vbmi2,avx512vl,avx512bw,popcnt")]
fn expand_zigzag<T: Word, const SIGNS: bool>(
    _cpu: crate::codec::backend::Avx512Vbmi2,
    block: &super::bitmap::BitmapBlock,
    output: &mut [T; 128],
    previous: u64,
) -> Option<u64> {
    // At most 64 exception bytes. A non-byte-aligned group of 16
    // four-bit fields can cross nine bytes, including at the exact end.
    let e = block.e;
    let mut padded = [0u8; 80];
    padded[..block.upper.len()].copy_from_slice(block.upper);
    // Each lane selects a little-endian pair [offset, offset+1] from
    // the replicated word, then shifts its field to the low bits.
    let positions = _mm256_mullo_epi16(
        _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm256_set1_epi16(e as i16),
    );
    let offsets = _mm256_srli_epi16::<3>(positions);
    let shuffle = _mm256_add_epi16(
        _mm256_mullo_epi16(offsets, _mm256_set1_epi16(257)),
        _mm256_set1_epi16(256),
    );
    let shifts = _mm256_and_si256(positions, _mm256_set1_epi16(7));
    let mask = _mm256_set1_epi16((1 << e) - 1);
    let mut bit = 0usize;
    let mut bad = 0;
    let mut carry = _mm256_set1_epi16(previous as i16);
    let mut signs = if SIGNS {
        // One vertical low bit per value holds the Zigzag sign. Two
        // successive eight-lane rows use adjacent bits of the same words.
        let data = _mm256_broadcastsi128_si256(load128(block.low));
        _mm256_blend_epi32::<0xf0>(data, _mm256_srli_epi16::<1>(data))
    } else {
        _mm256_setzero_si256()
    };
    for (dest, &pair) in output
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(block.bitmap.as_chunks::<2>().0)
    {
        let marked = u16::from_le_bytes(pair);
        let packed = u128::from_le_bytes(padded[bit / 8..][..16].try_into().unwrap()) >> (bit % 8);
        bit += marked.count_ones() as usize * usize::from(e);
        let bytes = _mm256_shuffle_epi8(_mm256_set1_epi64x(packed as i64), shuffle);
        let compact = _mm256_and_si256(_mm256_srlv_epi16(bytes, shifts), mask);
        let row = _mm256_maskz_expand_epi16(marked, compact);
        bad |= marked & _mm256_cmpeq_epi16_mask(row, _mm256_setzero_si256());
        let low_bits = if SIGNS { signs } else { row };
        signs = _mm256_srli_epi16::<2>(signs);
        let sign = _mm256_srai_epi16::<15>(_mm256_slli_epi16::<15>(low_bits));
        let mut sum = _mm256_xor_si256(
            if SIGNS {
                row
            } else {
                _mm256_srli_epi16::<1>(row)
            },
            sign,
        );
        // Scan each half, add lane 7 to the upper half, then carry
        // the final wrapping sum into the next group.
        sum = _mm256_add_epi16(sum, _mm256_slli_si256::<2>(sum));
        sum = _mm256_add_epi16(sum, _mm256_slli_si256::<4>(sum));
        sum = _mm256_add_epi16(sum, _mm256_slli_si256::<8>(sum));
        sum = _mm256_add_epi16(
            sum,
            _mm256_maskz_permutexvar_epi16(0xff00, _mm256_set1_epi16(7), sum),
        );
        sum = _mm256_add_epi16(sum, carry);
        carry = _mm256_permutexvar_epi16(_mm256_set1_epi16(15), sum);
        store256(dest, sum);
    }
    (bad == 0).then_some(_mm256_extract_epi16::<0>(carry) as u64)
}
