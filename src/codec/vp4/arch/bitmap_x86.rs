use crate::codec::x86::store256;
use crate::codec::Word;
use core::arch::x86_64::*;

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
