//! Explicit extraction expansion; bit positions remain ordinary const arithmetic.
use super::super::wide64::load;
use crate::codec::Word;

// Each 128-value block has four groups of 32 values, each N = 4 * B bytes.
// Expand loads and stores together so LLVM can eliminate the temporary array.
macro_rules! unpack_kernel {
    ($($i:literal),* $(,)?) => {
        #[inline(never)]
        #[target_feature(enable = "avx2")]
        fn unpack_width<T: Word, const B: usize, const N: usize>(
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

#[target_feature(enable = "avx2")]
pub(super) fn unpack<T: Word>(input: &[u8], width: u8, output: &mut [T; 128]) {
    macro_rules! widths {
        (simd: [$($simd:literal),*]; scalar: [$($scalar:literal),*]) => {
            match width {
                $($simd => super::wide_simd::unpack::<T, $simd>(input, output),)*
                $($scalar => unpack_width::<T, $scalar, {4 * $scalar}>(input, output),)*
                _ => unreachable!(),
            }
        };
    }
    widths!(simd: [33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,60]; scalar: [59,61,62,63]);
}
