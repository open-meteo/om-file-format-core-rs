//! Bitmap expansion and wrapping prefix sums for residuals.
use super::Word;
use core::arch::aarch64::*;

#[target_feature(enable = "neon")]
pub(super) fn zigzag<T: Word>(values: &mut [T], previous: u64) -> u64 {
    assert_eq!(T::BITS, 16);
    let (groups, tail) = values.as_chunks_mut::<8>();
    let mut carry = vdupq_n_u16(previous as u16);
    for group in groups {
        // SAFETY: sealed T is u16. Each group covers exactly eight initialized
        // words and the vector load and store allow unaligned addresses.
        let ptr = group.as_mut_ptr().cast();
        let x = unsafe { vld1q_u16(ptr) };
        let result = scan(x, carry);
        unsafe { vst1q_u16(ptr, result) };
        carry = vdupq_laneq_u16::<7>(result);
    }
    super::zigzag_scalar(tail, vgetq_lane_u16::<7>(carry).into())
}

#[inline]
#[target_feature(enable = "neon")]
fn scan(x: uint16x8_t, carry: uint16x8_t) -> uint16x8_t {
    let zero = vdupq_n_u16(0);
    let sign = vsubq_u16(zero, vandq_u16(x, vdupq_n_u16(1)));
    let d = veorq_u16(vshrq_n_u16::<1>(x), sign);
    let pairs = vaddq_u16(d, vextq_u16::<7>(zero, d));
    let fours = vaddq_u16(pairs, vextq_u16::<6>(zero, pairs));
    let sums = vaddq_u16(fours, vextq_u16::<4>(zero, fours));
    vaddq_u16(sums, carry)
}

// Gather eight successive upper fields, expand them to their marked
// lanes, then reconstruct without writing intermediate residuals.
#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
pub(super) fn bitmap_zigzag<T: Word>(
    block: &super::BitmapBlock<'_>,
    wire: &[u8],
    width: u8,
    output: &mut [T],
    previous: u64,
) -> Option<u64> {
    assert_eq!(T::BITS, 16);
    let mut copy;
    let padded = if let Some(bytes) = wire.get(..block.upper.len() + 8) {
        bytes
    } else {
        copy = [0u8; 136];
        copy[..block.upper.len()].copy_from_slice(block.upper);
        &copy
    };
    let e = usize::from(block.e);
    // SAFETY: the array has exactly eight initialized lanes.
    let lanes = unsafe { vld1q_u16([0, 1, 2, 3, 4, 5, 6, 7].as_ptr()) };
    let pos = vmulq_n_u16(lanes, e as u16);
    let offsets = vshrq_n_u16::<3>(pos);
    let fields = vreinterpretq_u8_u16(vaddq_u16(vmulq_n_u16(offsets, 257), vdupq_n_u16(256)));
    let shifts = vnegq_s16(vreinterpretq_s16_u16(vandq_u16(pos, vdupq_n_u16(7))));
    let mask = vdupq_n_u16((1 << e) - 1);
    let base = vdupq_n_s16(width.into());
    let mut carry = vdupq_n_u16(previous as u16);
    let mut bad = vdupq_n_u16(0);
    let mut bit = 0;
    for (&byte, row) in block.bitmap.iter().zip(output.as_chunks_mut::<8>().0) {
        // Eight fields use at most 63 bits unless e == 8, which is aligned.
        let word = u64::from_le_bytes(padded[bit / 8..][..8].try_into().unwrap()) >> (bit % 8);
        bit += byte.count_ones() as usize * e;
        let pairs = vqtbl1q_u8(vreinterpretq_u8_u64(vdupq_n_u64(word)), fields);
        let compact = vandq_u16(vshlq_u16(vreinterpretq_u16_u8(pairs), shifts), mask);
        // SAFETY: all 256 shuffle rows hold 16 initialized bytes.
        let indices = unsafe { vld1q_u8(super::bitmap::EXPAND[usize::from(byte)].as_ptr()) };
        let high = vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(compact), indices));
        bad = vorrq_u16(
            bad,
            vbicq_u16(vceqzq_u16(high), vreinterpretq_u16_u8(indices)),
        );
        // SAFETY: each exclusive row contains eight initialized u16 words.
        let ptr = row.as_mut_ptr().cast();
        let x = if width == 0 {
            high
        } else {
            vorrq_u16(unsafe { vld1q_u16(ptr) }, vshlq_u16(high, base))
        };
        let result = scan(x, carry);
        unsafe { vst1q_u16(ptr, result) };
        carry = vdupq_laneq_u16::<7>(result);
    }
    (vmaxvq_u16(bad) == 0).then_some(vgetq_lane_u16::<7>(carry).into())
}

// Extract four compact fields per half, then scatter both halves in wire order.
#[target_feature(enable = "neon")]
pub(super) fn expand<T: Word>(bitmap: &[u8], upper: &[u8], e: u8, b: u8, output: &mut [T]) -> bool {
    assert_eq!(T::BITS, 16);
    let last = upper.len() - 8;
    let mut bit = 0usize;
    let mut bad = vdupq_n_u16(0);
    // SAFETY: the constant contains eight initialized i16 lanes.
    let lanes = unsafe { vld1q_s16([0, -1, -2, -3, 0, -1, -2, -3].as_ptr()) };
    let shifts = vmulq_n_s16(lanes, e.into());
    let mask = vdupq_n_u16((1 << e) - 1);
    let base = vdupq_n_s16(b.into());
    for (&byte, row) in bitmap.iter().zip(output.as_chunks_mut::<8>().0) {
        // Clamp to the last complete word. A shift of 64 is possible only
        // for an empty final row, which selects no lanes.
        let start = (bit / 8).min(last);
        let word = u64::from_le_bytes(upper[start..start + 8].try_into().unwrap())
            .wrapping_shr((bit - 8 * start) as u32);
        bit += byte.count_ones() as usize * usize::from(e);
        let pair = vcombine_u16(
            vdup_n_u16(word as u16),
            vdup_n_u16((word >> (4 * e)) as u16),
        );
        let fields = vandq_u16(vshlq_u16(pair, shifts), mask);
        // SAFETY: every shuffle row contains 16 initialized bytes.
        let indices = unsafe { vld1q_u8(super::bitmap::EXPAND[byte as usize].as_ptr()) };
        let highs = vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(fields), indices));
        // Unmarked lanes have both index bytes set to 0xff. Ignore
        // those zeros and flag any zero in a marked lane for replay.
        bad = vorrq_u16(
            bad,
            vbicq_u16(vceqzq_u16(highs), vreinterpretq_u16_u8(indices)),
        );
        // SAFETY: sealed T is u16. Each exclusive row contains exactly
        // eight initialized words and NEON permits unaligned access.
        unsafe {
            let ptr = row.as_mut_ptr().cast();
            vst1q_u16(ptr, vorrq_u16(vld1q_u16(ptr), vshlq_u16(highs, base)));
        }
    }
    vmaxvq_u16(bad) == 0
}

// The inverse of bitmap expansion packs marked lanes in wire order.
static COMPACT: [[u8; 16]; 256] = super::bitmap::shuffle_table(true, 2).0;

#[target_feature(enable = "neon")]
pub(super) fn compact_highs<T: Word>(
    values: &[T],
    b: u8,
    high: &mut [T; 128],
    bitmap: &[u8; 16],
) -> usize {
    assert_eq!(T::BITS, 16);
    // Overlap successive stores in scratch so that only the marked
    // prefix survives. Leave unused high slots untouched.
    let mut temp = [T::default(); 128];
    let mut k = 0;
    let shift = vdupq_n_s16(-i16::from(b));
    for (row, &byte) in values.as_chunks::<8>().0.iter().zip(bitmap) {
        // SAFETY: sealed T is u16, and both loads cover exactly 16 bytes.
        // At most eight words per preceding row means k <= 120 here.
        unsafe {
            let x = vshlq_u16(vld1q_u16(row.as_ptr().cast()), shift);
            let indices = vld1q_u8(COMPACT[byte as usize].as_ptr());
            let packed = vqtbl1q_u8(vreinterpretq_u8_u16(x), indices);
            vst1q_u8(temp[k..].as_mut_ptr().cast(), packed);
        }
        k += byte.count_ones() as usize;
    }
    high[..k].copy_from_slice(&temp[..k]);
    k
}

#[target_feature(enable = "neon")]
pub(super) fn expand_u32<T: Word>(bitmap: &[u8], high: &[T; 128], output: &mut [T]) {
    static ROWS: [[u8; 32]; 256] = super::bitmap::shuffle_table(false, 4).0;
    assert_eq!(T::BITS, 32);
    assert_eq!(output.len(), 128);
    let mut next = 0;
    for (&byte, row) in bitmap.iter().zip(output.as_chunks_mut::<8>().0) {
        // SAFETY: sealed T is u32. Each earlier row consumed at most eight
        // words, so even the last load fits the initialized 128-word scratch.
        // The shuffle and output row each cover exactly 32 bytes.
        unsafe {
            let values = vld1q_u8_x2(high.as_ptr().add(next).cast());
            let indices = vld1q_u8_x2(ROWS[byte as usize].as_ptr());
            let lo = vqtbl2q_u8(values, indices.0);
            let hi = vqtbl2q_u8(values, indices.1);
            vst1q_u8_x2(row.as_mut_ptr().cast(), uint8x16x2_t(lo, hi));
        }
        next += byte.count_ones() as usize;
    }
}
