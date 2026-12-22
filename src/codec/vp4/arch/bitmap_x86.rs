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

// Returning None replays the ordinary block decoder, which rewrites the
// low bits and preserves partial output through the first bad exception.
#[inline(always)]
fn decode_zigzag_with<T: Word>(
    input: &[u8],
    output: &mut [T],
    expand: impl FnOnce(&super::BitmapBlock<'_>, &[u8], &mut [T; 128], u8) -> Option<u64>,
) -> super::FusedResult {
    if T::BITS != 16
        || output.len() < super::MIN_BITMAP_TAIL
        || !matches!(input, [0x80..=0x86, 2..=8, ..])
    {
        return None;
    }
    let Ok(output) = <&mut [T; 128]>::try_from(&mut *output) else {
        return super::bitmap_tail(input, output, expand);
    };
    let width = input[0] & 63;
    let block = super::bitmap::parse_bitmap::<T>(input, width, 128).ok()?;
    if width != 0 {
        crate::codec::packing::unpack_sse2(block.low, width, super::Layout::Vertical128, output)
            .ok()?;
    }
    // Include bytes beyond the upper span for kernels that can borrow a
    // full load window after the two header bytes and 16-byte bitmap.
    let carry = expand(&block, &input[18..], output, width)?;
    Some(Ok((block.consumed, carry)))
}

impl crate::codec::backend::Avx2 {
    #[inline]
    pub(in crate::codec::vp4) fn bitmap_zigzag<T: Word>(
        self,
        _popcnt: crate::codec::backend::Popcnt,
        input: &[u8],
        output: &mut [T],
        previous: u64,
    ) -> super::FusedResult {
        decode_zigzag_with(input, output, |block, wire, dest, width| {
            // SAFETY: the receiver proves AVX2 and the stream supplies POPCNT.
            unsafe { expand_avx2(block, wire, dest, previous, width) }
        })
    }
}

#[target_feature(enable = "avx2,popcnt")]
fn expand_avx2<T: Word>(
    block: &super::bitmap::BitmapBlock,
    wire: &[u8],
    output: &mut [T; 128],
    previous: u64,
    width: u8,
) -> Option<u64> {
    assert_eq!(T::BITS, 16);
    let e = usize::from(block.e);
    let mut copy;
    let padded = if let Some(bytes) = wire.get(..block.upper.len() + 8) {
        bytes
    } else {
        copy = [0u8; 136];
        copy[..block.upper.len()].copy_from_slice(block.upper);
        &copy
    };
    let shifts = _mm256_mullo_epi32(
        _mm256_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3),
        _mm256_set1_epi32(e as i32),
    );
    let mask = _mm256_set1_epi32((1 << e) - 1);
    let shift = _mm_cvtsi32_si128(i32::from(width));
    let mut bit = 0;
    let mut carry = _mm_set1_epi16(previous as i16);
    let mut bad = _mm_setzero_si128();
    for (dest, &byte) in output.as_chunks_mut::<8>().0.iter_mut().zip(block.bitmap) {
        // An unaligned group needs at most 7 + 8*7 bits. Eight-bit fields
        // are always aligned, so an eight-byte window covers every case.
        let word = u64::from_le_bytes(padded[bit / 8..][..8].try_into().unwrap()) >> (bit % 8);
        bit += byte.count_ones() as usize * e;
        let halves = _mm256_set_m128i(
            _mm_set1_epi32((word >> (4 * e)) as i32),
            _mm_set1_epi32(word as i32),
        );
        let fields = _mm256_and_si256(_mm256_srlv_epi32(halves, shifts), mask);
        let compact = _mm_packus_epi32(
            _mm256_castsi256_si128(fields),
            _mm256_extracti128_si256::<1>(fields),
        );
        let shuffle = load128(&super::bitmap::EXPAND[usize::from(byte)]);
        let row = _mm_shuffle_epi8(compact, shuffle);
        bad = _mm_or_si128(
            bad,
            _mm_andnot_si128(shuffle, _mm_cmpeq_epi16(row, _mm_setzero_si128())),
        );
        let x = if width == 0 {
            row
        } else {
            _mm_or_si128(load128(dest), _mm_sll_epi16(row, shift))
        };
        let sign = _mm_srai_epi16::<15>(_mm_slli_epi16::<15>(x));
        let mut sum = _mm_xor_si128(_mm_srli_epi16::<1>(x), sign);
        sum = _mm_add_epi16(sum, _mm_slli_si128::<2>(sum));
        sum = _mm_add_epi16(sum, _mm_slli_si128::<4>(sum));
        sum = _mm_add_epi16(sum, _mm_slli_si128::<8>(sum));
        sum = _mm_add_epi16(sum, carry);
        store128(dest, sum);
        carry = _mm_shuffle_epi8(sum, _mm_set1_epi16(0x0f0e));
    }
    (_mm_movemask_epi8(bad) == 0).then_some(_mm_extract_epi16::<0>(carry) as u64)
}

// Select the VBMI2 decoder once per vertical Zigzag stream.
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
        decode_zigzag_with(input, output, |block, wire, dest, width| {
            // SAFETY: the receiver proves VBMI2 and its required features.
            unsafe { expand_zigzag(block, wire, dest, previous, width) }
        })
    }
}

#[target_feature(enable = "avx512vbmi2,avx512vl,avx512bw,popcnt")]
fn expand_zigzag<T: Word>(
    block: &super::bitmap::BitmapBlock,
    wire: &[u8],
    output: &mut [T; 128],
    previous: u64,
    width: u8,
) -> Option<u64> {
    assert_eq!(T::BITS, 16);
    let e = block.e;
    // Only lanes selected by the bitmap are consumed. Borrow a full
    // window where available and pad exact-length tails locally. Even
    // an empty final group can read 2*e + 16 bytes past the upper span.
    let mut copy;
    let padded = if let Some(window) = wire.get(..block.upper.len() + 32) {
        window
    } else {
        copy = [0u8; 160];
        copy[..block.upper.len()].copy_from_slice(block.upper);
        &copy
    };
    // Each lane selects a little-endian byte pair from a replicated window.
    let positions = _mm512_mullo_epi16(
        _mm512_broadcast_i64x4(_mm256_setr_epi16(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        )),
        _mm512_set1_epi16(e as i16),
    );
    let mask = _mm512_set1_epi16((1 << e) - 1);
    let mut bit = 0usize;
    let mut bad = 0;
    let mut carry = _mm512_set1_epi16(previous as i16);
    let shift = _mm_cvtsi32_si128(i32::from(width));
    for (dest, &group) in output
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(block.bitmap.as_chunks::<4>().0)
    {
        let marked = u32::from_le_bytes(group);
        if width == 0 && marked == 0 {
            // No residuals in this group. The predictor stays constant.
            let value = _mm_extract_epi16::<0>(_mm512_castsi512_si128(carry));
            dest.fill(T::from_u64(value as u64));
            continue;
        }
        // Each half decodes 16 consecutive fields with identical shift
        // counts. The second starts exactly 2*e bytes after the first.
        let start = bit / 8;
        let first = load128(&padded[start..]);
        let second = load128(&padded[start + 2 * usize::from(e)..]);
        let packed = _mm512_mask_broadcast_i32x4(_mm512_broadcast_i32x4(first), 0xff00, second);
        let positions = _mm512_add_epi16(positions, _mm512_set1_epi16((bit % 8) as i16));
        let offsets = _mm512_srli_epi16::<3>(positions);
        let shuffle = _mm512_add_epi16(
            _mm512_mullo_epi16(offsets, _mm512_set1_epi16(257)),
            _mm512_set1_epi16(256),
        );
        let shifts = _mm512_and_si512(positions, _mm512_set1_epi16(7));
        bit += marked.count_ones() as usize * usize::from(e);
        // At e = 8 the last high byte wraps in each PSHUFB lane, but
        // the field is byte-aligned and the mask discards that byte.
        let bytes = _mm512_shuffle_epi8(packed, shuffle);
        let compact = _mm512_and_si512(_mm512_srlv_epi16(bytes, shifts), mask);
        let row = _mm512_maskz_expand_epi16(marked, compact);
        bad |= marked & _mm512_cmpeq_epi16_mask(row, _mm512_setzero_si512());
        let residual = if width == 0 {
            row
        } else {
            _mm512_or_si512(
                // SAFETY: the row holds 32 initialized u16 words.
                unsafe { _mm512_loadu_si512(dest.as_ptr().cast()) },
                _mm512_sll_epi16(row, shift),
            )
        };
        let sign = _mm512_srai_epi16::<15>(_mm512_slli_epi16::<15>(residual));
        let mut sum = _mm512_xor_si512(_mm512_srli_epi16::<1>(residual), sign);
        // Scan eight lanes, then propagate the two levels of cross-lane sums.
        sum = _mm512_add_epi16(sum, _mm512_bslli_epi128::<2>(sum));
        sum = _mm512_add_epi16(sum, _mm512_bslli_epi128::<4>(sum));
        sum = _mm512_add_epi16(sum, _mm512_bslli_epi128::<8>(sum));
        let halves = _mm512_mask_set1_epi16(_mm512_set1_epi16(7), 0xffff0000, 23);
        sum = _mm512_add_epi16(sum, _mm512_maskz_permutexvar_epi16(0xff00ff00, halves, sum));
        sum = _mm512_add_epi16(
            sum,
            _mm512_maskz_permutexvar_epi16(0xffff0000, _mm512_set1_epi16(15), sum),
        );
        sum = _mm512_add_epi16(sum, carry);
        carry = _mm512_permutexvar_epi16(_mm512_set1_epi16(31), sum);
        // SAFETY: dest covers 32 initialized u16 lanes with exclusive access.
        unsafe { _mm512_storeu_si512(dest.as_mut_ptr().cast(), sum) };
    }
    (bad == 0).then_some(_mm_extract_epi16::<0>(_mm512_castsi512_si128(carry)) as u64)
}

impl crate::codec::backend::Avx512Vbmi2 {
    #[inline]
    pub(super) fn split_full<T: Word>(
        self,
        values: &[T; 128],
        b: u8,
        low: &mut [T; 128],
        high: &mut [T; 128],
        bitmap: &mut [u8; 16],
    ) -> usize {
        #[target_feature(enable = "avx512vbmi2,avx512vl,avx512bw,popcnt")]
        fn kernel<T: Word>(
            values: &[T; 128],
            b: u8,
            low: &mut [T; 128],
            high: &mut [T; 128],
            bitmap: &mut [u8; 16],
        ) -> usize {
            let shift = _mm_cvtsi32_si128(i32::from(b));
            let mut k = 0;
            if T::BITS == 32 {
                let mask = _mm256_set1_epi32(((1u32 << b) - 1) as i32);
                for (i, byte) in bitmap.iter_mut().enumerate() {
                    let row = crate::codec::x86::load256(&values[i * 8..]);
                    let upper = _mm256_srl_epi32(row, shift);
                    let marked = _mm256_cmpneq_epi32_mask(upper, _mm256_setzero_si256());
                    *byte = marked;
                    store256(&mut low[i * 8..], _mm256_and_si256(row, mask));
                    let count = marked.count_ones();
                    let packed = _mm256_maskz_compress_epi32(marked, upper);
                    let active = ((1u32 << count) - 1) as u8;
                    // SAFETY: k <= 8*i leaves room for all eight 32-bit lanes.
                    // Write only the compact prefix, which may be unaligned.
                    unsafe {
                        _mm256_mask_storeu_epi32(high[k..].as_mut_ptr().cast(), active, packed)
                    };
                    k += count as usize;
                }
                return k;
            }
            let mask = _mm256_set1_epi16(((1u32 << b) - 1) as i16);
            for i in 0..8 {
                let row = crate::codec::x86::load256(&values[i * 16..]);
                let upper = _mm256_srl_epi16(row, shift);
                let marked = _mm256_cmpneq_epi16_mask(upper, _mm256_setzero_si256());
                bitmap[2 * i..2 * i + 2].copy_from_slice(&marked.to_le_bytes());
                store256(&mut low[16 * i..], _mm256_and_si256(row, mask));
                let count = marked.count_ones();
                // Avoid the slower memory-destination form of VPCOMPRESSW.
                let packed = _mm256_maskz_compress_epi16(marked, upper);
                let active = ((1u32 << count) - 1) as u16;
                // SAFETY: T is a 16-bit word. k <= 16*i leaves room for every
                // marked lane. Only the compact prefix is written, unaligned.
                unsafe { _mm256_mask_storeu_epi16(high[k..].as_mut_ptr().cast(), active, packed) };
                k += count as usize;
            }
            k
        }

        assert!(matches!(T::BITS, 16 | 32));
        // SAFETY: the receiver proves VBMI2 and its required features.
        // All three arrays hold exactly 128 words of the selected width.
        unsafe { kernel(values, b, low, high, bitmap) }
    }
}
