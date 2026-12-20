//! Row-wise delta/XOR filters. Safe loops provide auto-vectorized kernels;
//! optional x86 ISA selection occurs once per operation, outside the row loops.

use core::ops::Range;

// Encoding runs backwards so the preceding row still holds original values.
#[inline(always)]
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

#[inline(always)]
fn decode_rows<T: Copy>(
    data: &mut [T],
    width: usize,
    columns: Range<usize>,
    combine: impl Fn(T, T) -> T,
) {
    let mut rows = data
        .chunks_exact_mut(width)
        .map(|row| &mut row[columns.clone()]);
    let mut previous = rows.next().unwrap();
    for row in rows {
        for (value, &prior) in row.iter_mut().zip(previous.iter()) {
            *value = combine(*value, prior);
        }
        previous = row;
    }
}

const STRIP_BYTES: usize = 64;

// Consume as many strips of N columns as fit. The fixed-size accumulator
// keeps the previous row in registers throughout the band.
#[inline(always)]
fn strips<T: Copy, const N: usize>(
    data: &mut [T],
    width: usize,
    columns: &mut Range<usize>,
    combine: &impl Fn(T, T) -> T,
) {
    if N * size_of::<T>() > STRIP_BYTES {
        return;
    }
    while columns.len() >= N {
        let start = columns.start;
        columns.start += N;
        let mut rows = data.chunks_exact_mut(width);
        let mut prior: [T; N] = rows.next().unwrap()[start..start + N].try_into().unwrap();
        for row in rows {
            let dst: &mut [T; N] = (&mut row[start..start + N]).try_into().unwrap();
            for j in 0..N {
                prior[j] = combine(dst[j], prior[j]);
                dst[j] = prior[j];
            }
        }
    }
}

#[inline(always)]
fn band<T: Copy>(
    data: &mut [T],
    width: usize,
    mut columns: Range<usize>,
    combine: &impl Fn(T, T) -> T,
) {
    strips::<T, 64>(data, width, &mut columns, combine);
    strips::<T, 32>(data, width, &mut columns, combine);
    strips::<T, 16>(data, width, &mut columns, combine);
    strips::<T, 8>(data, width, &mut columns, combine);
    strips::<T, 4>(data, width, &mut columns, combine);
    strips::<T, 2>(data, width, &mut columns, combine);
    strips::<T, 1>(data, width, &mut columns, combine);
}

#[inline(always)]
fn rows<T: Copy, const DECODE: bool>(
    mut data: &mut [T],
    width: usize,
    mut columns: Range<usize>,
    combine: impl Fn(T, T) -> T,
) {
    if !DECODE {
        return match width {
            32 if size_of::<T>() <= 2 => encode_rows(data, 32, combine),
            128 if size_of::<T>() == 1 => encode_rows(data, 128, combine),
            _ => encode_rows(data, width, combine),
        };
    }
    if columns.len() == 1 {
        return strips::<T, 1>(data, width, &mut columns, &combine);
    }

    // A 128-byte row fits in registers when the width is known to LLVM.
    if size_of::<T>() == 1 && width == 128 && columns.len() > 64 {
        return decode_rows(data, 128, 0..128, combine);
    }
    // Strided reads cost more than they save for very wide or shallow chunks.
    let bytes = width * size_of::<T>();
    let wide = bytes >= 512;
    if bytes >= 2048 || data.len() <= 3 * width || (wide && columns.len() * size_of::<T>() < 128) {
        if columns.len() > width / 2 {
            return decode_rows(data, width, 0..width, combine);
        }
        return decode_rows(data, width, columns, combine);
    }

    // One full strip can replace several short passes over a nearly full row.
    let lanes = STRIP_BYTES / size_of::<T>();
    if width.is_multiple_of(lanes) && width - columns.len() < lanes && columns.len() > width / 2 {
        columns = 0..width;
    }
    // Each band starts with the last reconstructed row of the previous band.
    let step = width * if wide { 8 } else { 32 };
    while data.len() > step + width {
        band(&mut data[..step + width], width, columns.clone(), &combine);
        data = &mut data[step..];
    }
    band(data, width, columns, &combine);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

#[inline]
pub(crate) fn transform<T: Copy, const DECODE: bool>(
    data: &mut [T],
    width: usize,
    columns: Range<usize>,
    combine: impl Fn(T, T) -> T,
) {
    if data.len() <= width || width == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if let Some(cpu) = crate::codec::backend::Avx512Bw::detect() {
            return cpu.delta_rows::<T, DECODE>(data, width, columns, combine);
        }
        if let Some(cpu) = crate::codec::backend::Avx2::detect() {
            return cpu.delta_rows::<T, DECODE>(data, width, columns, combine);
        }
    }
    rows::<T, DECODE>(data, width, columns, combine);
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
            transform::<_, true>(data, length1, 0..length1, <$ty>::wrapping_add);
        }
        /// Applies the row-wise wrapping delta transform.
        ///
        /// # Panics
        /// For two or more nonempty rows, panics if the dimensions overflow
        /// or the slice is shorter than their product.
        #[inline(never)]
        pub fn $encode(length0: usize, length1: usize, data: &mut [$ty]) {
            let data = rectangle(data, length0, length1);
            transform::<_, false>(data, length1, 0..length1, <$ty>::wrapping_sub);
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
            transform::<_, $decode>(data, length1, 0..length1, |a, b| {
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
