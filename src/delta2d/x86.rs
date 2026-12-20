//! Specialized entry points for the shared row filters.

use super::Range;
macro_rules! row_kernel {
    ($cpu:ident, $features:literal) => {
        impl crate::codec::backend::$cpu {
            #[inline]
            pub(super) fn delta_rows<T: Copy, const DECODE: bool>(
                self,
                data: &mut [T],
                width: usize,
                columns: Range<usize>,
                combine: impl Fn(T, T) -> T,
            ) {
                #[target_feature(enable = $features)]
                fn kernel<T: Copy, const DECODE: bool>(
                    data: &mut [T],
                    width: usize,
                    columns: Range<usize>,
                    combine: impl Fn(T, T) -> T,
                ) {
                    super::rows::<T, DECODE>(data, width, columns, combine);
                }

                // SAFETY: the receiver proves the target features for this row kernel.
                unsafe { kernel::<T, DECODE>(data, width, columns, combine) }
            }
        }
    };
}
row_kernel!(Avx2, "avx2");
row_kernel!(Avx512Bw, "avx512f,avx512bw");
