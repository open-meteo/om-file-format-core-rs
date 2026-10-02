//! Explicit extraction expansion; bit positions remain ordinary const arithmetic.
use super::super::wide64::load;
use crate::codec::Word;

// Expand both loads and stores, so LLVM sees each packed word's complete use
// without having to unroll a second loop. Verified x86 builds eliminate the
// temporary array and match the former build.rs-generated instruction sequences.
// Keep the outer slices dynamic: whole-block arrays changed vectorization and
// regressed performance. N = 4 * B; only exact128 calls reach this module.
macro_rules! unpack_kernel {
    ($($i:literal),* $(,)?) => {
        #[inline(never)]
        #[target_feature(enable = "avx2")]
        unsafe fn unpack_width<T: Word, const B: usize, const N: usize>(
            input: &[u8], output: &mut [T],
        ) {
            for (bytes, values) in input.chunks_exact(N).zip(output.chunks_exact_mut(32)) {
                let bytes: &[u8; N] = bytes.try_into().unwrap();
                let values: &mut [T; 32] = values.try_into().unwrap();
                let words = [$({
                    let start = $i * 8;
                    if start < N { load(&bytes[start..N.min(start + 8)]) } else { 0 }
                }),*];
                $({
                    let bit = $i * B;
                    let word = bit / 64;
                    let shift = bit % 64;
                    let low = words[word] >> shift;
                    let high = if shift + B > 64 {
                        words[word + 1] << (64 - shift)
                    } else { 0 };
                    values[$i] = T::from_u64((low | high) & (u64::MAX >> (64 - B)));
                })*
            }
        }
    };
}

unpack_kernel!(
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
);

// Safety: caller establishes AVX2, T == u64, width33..63 and exact input/output spans.
// Dispatch itself needs no target feature, so it can inline into baseline callers.
#[inline]
pub(super) unsafe fn unpack<T: Word>(input: &[u8], width: u8, output: &mut [T; 128]) {
    // Keep the common FPX width out of the general width jump table.
    if width == 52 {
        // SAFETY: the caller establishes AVX2, u64 and exact spans.
        unsafe { super::wide_simd::unpack::<T, 52>(input, output) };
        return;
    }
    // SAFETY: the same caller contract covers the remaining widths.
    unsafe { unpack_other(input, width, output) };
}

// Keep the general AVX2 dispatch separate from baseline callers so LLVM does
// not fold their direct width52 selection into this jump table.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_other<T: Word>(input: &[u8], width: u8, output: &mut [T; 128]) {
    macro_rules! widths {
        (simd: [$($simd:literal),*]; scalar: [$($scalar:literal),*]) => {
            match width {
                // SAFETY: the enclosing dispatcher establishes AVX2, u64 and exact spans.
                $($simd => unsafe { super::wide_simd::unpack::<T, $simd>(input, output) },)*
                $($scalar => unsafe { unpack_width::<T, $scalar, {4 * $scalar}>(input, output) },)*
                _ => unreachable!(),
            }
        };
    }
    widths!(simd: [33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,53,54,55,56,57,58,60]; scalar: [59,61,62,63]);
}
