//! Row-wise delta/XOR filters. Safe loops provide auto-vectorized kernels;
//! optional x86 ISA selection occurs once per operation, outside the row loops.

// Both helpers receive an exact rectangle with at least two nonempty rows.
#[inline]
fn decode_rows<T: Copy>(data: &mut [T], width: usize, combine: impl Fn(T, T) -> T) {
    let mut rows = data.chunks_exact_mut(width);
    let mut previous = rows.next().unwrap();
    // Combine multiple clipped rows per pass on x86. The first result feeds
    // the second directly, avoiding a reload on the dependent row.
    if cfg!(target_arch = "x86_64") && size_of::<T>() == 2 {
        // Keep four dependent rows together to amortize tail handling
        // and reuse each reconstructed value before the next store.
        while width >= 64 && rows.len() >= 4 {
            let first = rows.next().unwrap();
            let second = rows.next().unwrap();
            let third = rows.next().unwrap();
            let fourth = rows.next().unwrap();
            for ((((a, b), c), d), &prior) in first
                .iter_mut()
                .zip(second.iter_mut())
                .zip(third.iter_mut())
                .zip(fourth.iter_mut())
                .zip(previous.iter())
            {
                *a = combine(*a, prior);
                *b = combine(*b, *a);
                *c = combine(*c, *b);
                *d = combine(*d, *c);
            }
            previous = fourth;
        }
        while rows.len() >= 2 {
            let first = rows.next().unwrap();
            let second = rows.next().unwrap();
            for ((a, b), &prior) in first.iter_mut().zip(second.iter_mut()).zip(previous.iter()) {
                *a = combine(*a, prior);
                *b = combine(*b, *a);
            }
            previous = second;
        }
    }
    for current in rows {
        for (value, &prior) in current.iter_mut().zip(previous.iter()) {
            *value = combine(*value, prior);
        }
        previous = current;
    }
}

#[inline]
fn encode_rows<T: Copy>(data: &mut [T], width: usize, combine: impl Fn(T, T) -> T) {
    let mut rows = data.rchunks_exact_mut(width);
    let mut current = rows.next().unwrap();
    for previous in rows {
        for (value, &prior) in current.iter_mut().zip(previous.iter()) {
            *value = combine(*value, prior);
        }
        current = previous;
    }
}

// Fixed arrays expose common row widths to LLVM. Narrow decoding and wider
// element encoding keep dynamic rows to avoid strided gather/scatter code.
#[inline(always)]
fn fixed_rows<T: Copy, const DECODE: bool, const WIDTH: usize>(
    data: &mut [T],
    combine: impl Fn(T, T) -> T,
) {
    let (rows, tail) = data.as_chunks_mut::<WIDTH>();
    debug_assert!(tail.is_empty());
    if DECODE {
        let (mut previous, rest) = rows.split_first_mut().unwrap();
        for current in rest {
            for column in 0..WIDTH {
                current[column] = combine(current[column], previous[column]);
            }
            previous = current;
        }
    } else {
        let (mut current, rest) = rows.split_last_mut().unwrap();
        for previous in rest.iter_mut().rev() {
            for column in 0..WIDTH {
                current[column] = combine(current[column], previous[column]);
            }
            current = previous;
        }
    }
}

#[inline(always)]
fn rows<T: Copy, const DECODE: bool>(data: &mut [T], width: usize, combine: impl Fn(T, T) -> T) {
    match width {
        128 => fixed_rows::<T, DECODE, 128>(data, combine),
        512 => fixed_rows::<T, DECODE, 512>(data, combine),
        32 if !DECODE && size_of::<T>() <= 2 => fixed_rows::<T, false, 32>(data, combine),
        _ if DECODE => decode_rows(data, width, combine),
        _ => encode_rows(data, width, combine),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    macro_rules! row_kernel {
        ($cpu:ident, $features:literal) => {
            impl crate::codec::backend::$cpu {
                #[inline]
                pub(super) fn delta_rows<T: Copy, const DECODE: bool>(
                    self,
                    data: &mut [T],
                    width: usize,
                    combine: impl Fn(T, T) -> T,
                ) {
                    #[target_feature(enable = $features)]
                    fn kernel<T: Copy, const DECODE: bool>(
                        data: &mut [T],
                        width: usize,
                        combine: impl Fn(T, T) -> T,
                    ) {
                        super::rows::<T, DECODE>(data, width, combine);
                    }

                    // SAFETY: the receiver proves the target features for this row kernel.
                    unsafe { kernel::<T, DECODE>(data, width, combine) }
                }
            }
        };
    }
    row_kernel!(Avx2, "avx2");
    row_kernel!(Avx512Bw, "avx512f,avx512bw");
}

#[inline]
pub(crate) fn transform<T: Copy, const DECODE: bool>(
    data: &mut [T],
    width: usize,
    combine: impl Fn(T, T) -> T,
) {
    if data.len() <= width || width == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if let Some(cpu) = crate::codec::backend::Avx512Bw::detect() {
            return cpu.delta_rows::<T, DECODE>(data, width, combine);
        }
        if let Some(cpu) = crate::codec::backend::Avx2::detect() {
            return cpu.delta_rows::<T, DECODE>(data, width, combine);
        }
    }
    rows::<T, DECODE>(data, width, combine);
}

#[inline]
fn rectangle<T>(data: &mut [T], rows: usize, columns: usize) -> &mut [T] {
    if rows <= 1 || columns == 0 {
        return &mut [];
    }
    let length = rows
        .checked_mul(columns)
        .expect("delta2d dimensions overflow");
    &mut data[..length]
}

macro_rules! integer_filter {
    ($decode:ident, $encode:ident, $ty:ty) => {
        /// Inverts the row-wise wrapping delta transform.
        ///
        /// # Panics
        /// For two or more nonempty rows, panics if the dimensions overflow
        /// or the slice is shorter than their product.
        #[inline(never)]
        pub fn $decode(length0: usize, length1: usize, data: &mut [$ty]) {
            let data = rectangle(data, length0, length1);
            transform::<_, true>(data, length1, <$ty>::wrapping_add);
        }
        /// Applies the row-wise wrapping delta transform.
        ///
        /// # Panics
        /// For two or more nonempty rows, panics if the dimensions overflow
        /// or the slice is shorter than their product.
        #[inline(never)]
        pub fn $encode(length0: usize, length1: usize, data: &mut [$ty]) {
            let data = rectangle(data, length0, length1);
            transform::<_, false>(data, length1, <$ty>::wrapping_sub);
        }
    };
}
integer_filter!(delta2d_decode8, delta2d_encode8, i8);
integer_filter!(delta2d_decode16, delta2d_encode16, i16);
integer_filter!(delta2d_decode32, delta2d_encode32, i32);
integer_filter!(delta2d_decode64, delta2d_encode64, i64);

macro_rules! xor_filter {
    ($name:ident, $ty:ty, $decode:literal) => {
        /// Applies the bit-preserving row-wise XOR transform.
        ///
        /// # Panics
        /// For two or more nonempty rows, panics if the dimensions overflow
        /// or the slice is shorter than their product.
        #[inline(never)]
        pub fn $name(length0: usize, length1: usize, data: &mut [$ty]) {
            let data = rectangle(data, length0, length1);
            transform::<_, $decode>(data, length1, |a, b| {
                <$ty>::from_bits(a.to_bits() ^ b.to_bits())
            });
        }
    };
}
xor_filter!(delta2d_decode_xor, f32, true);
xor_filter!(delta2d_encode_xor, f32, false);
xor_filter!(delta2d_decode_xor_double, f64, true);
xor_filter!(delta2d_encode_xor_double, f64, false);

#[cfg(test)]
mod tests;
