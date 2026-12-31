use super::Word;
use core::arch::aarch64::*;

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
