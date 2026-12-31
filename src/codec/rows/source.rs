//! Produce residuals in wire-row order, then supply the selected low fields
//! to the vertical packer. A predictor carries the last source row.
use super::{Simd, Word, XOR};
use crate::codec::vp4::{DELTA, DELTA1, PLAIN, ZIGZAG};

pub(in crate::codec) trait RowSource<T: Word, B: Simd<T>> {
    fn take(&mut self, cpu: B, row: usize) -> B::Vector;

    #[inline(always)]
    fn insert(&self, cpu: B, word: B::Vector, field: B::Vector, offset: usize) -> B::Vector {
        cpu.insert(word, field, offset)
    }
}

pub(in crate::codec) struct Words<'a, T>(pub(in crate::codec) &'a [T]);
impl<T: Word, B: Simd<T>> RowSource<T, B> for Words<'_, T> {
    #[inline(always)]
    fn take(&mut self, cpu: B, row: usize) -> B::Vector {
        cpu.words(&self.0[row * (128 / T::BITS as usize)..])
    }
}

/// Truncate the wrapping difference to the wire width before reading its sign.
#[inline(always)]
pub(in crate::codec) fn residual<T: Word>(x: T, previous: T, mode: u8) -> T {
    let v = x.to_u64();
    let d = T::from_u64(v.wrapping_sub(previous.to_u64())).to_u64();
    T::from_u64(match mode {
        PLAIN => v,
        DELTA => d,
        DELTA1 => d.wrapping_sub(1),
        ZIGZAG => (d << 1) ^ 0u64.wrapping_sub(d >> (T::BITS - 1)),
        XOR => v ^ previous.to_u64(),
        _ => unreachable!(),
    })
}

#[derive(Clone, Copy)]
pub(in crate::codec) struct Summary {
    pub(in crate::codec) combined: u32,
    pub(in crate::codec) equal: bool,
}

/// Fold OR and AND over a nonempty block. Equality of the two reductions
/// means every lane has the same bits. Padding does not participate.
#[inline(always)]
pub(in crate::codec) fn collect<T: Word, B: Simd<T>, const MODE: u8>(
    cpu: B,
    values: &[T],
    start: T,
    out: &mut [T; 128],
) -> Summary {
    let mut previous = cpu.splat(start);
    let lanes = 128 / T::BITS as usize;
    // A partial group may still be read by compact(). Clear its fixed
    // span before writing live values, excluding padding from the reductions.
    let group = if B::QUADS { 4 * lanes } else { lanes };
    if B::DIRECT && !values.len().is_multiple_of(group) {
        let start = values.len() / group * group;
        out[start..][..group].fill(T::default());
    }
    let mut any = cpu.splat(T::default());
    let mut all = cpu.splat(T::from_u64(u64::MAX));
    // A portable block uses the scalar tail for every value.
    let full = if B::SCALAR { 0 } else { values.len() / lanes };
    for row in 0..full {
        let current = cpu.words(&values[row * lanes..]);
        let v = cpu.predict::<MODE>(current, previous);
        previous = current;
        any = cpu.or(any, v);
        all = cpu.and(all, v);
        cpu.store(&mut out[row * lanes..], v);
    }
    let mut or = [T::default(); 8];
    let mut and = or;
    cpu.store(&mut or, any);
    cpu.store(&mut and, all);
    let mut combined = or[..lanes].iter().fold(0, |x, y| x | y.to_u64() as u32);
    let mut common = and[..lanes]
        .iter()
        .fold(u32::MAX, |x, y| x & y.to_u64() as u32);
    for i in full * lanes..values.len() {
        let prev = if i == 0 { start } else { values[i - 1] };
        let v = residual(values[i], prev, MODE);
        out[i] = v;
        combined |= v.to_u64() as u32;
        common &= v.to_u64() as u32;
    }
    Summary {
        combined,
        equal: combined == common,
    }
}

#[inline(always)]
pub(in crate::codec) fn reverse<T: Word, B: Simd<T>>(cpu: B, words: &mut [T], shift: u8) {
    debug_assert!(T::BITS == 32 && shift < 32);
    let (chunks, tail) = words.as_chunks_mut::<8>();
    for dst in chunks {
        let (x, y) = cpu.reverse_pair(cpu.words(dst), cpu.words(&dst[4..]), shift);
        cpu.store(dst, x);
        cpu.store(&mut dst[4..], y);
    }
    for value in tail {
        *value = T::from_u64(u64::from((value.to_u64() as u32).reverse_bits() >> shift));
    }
}

// One byte of marks covers one u16 or two u32 rows. An unaligned store
// of the entire compacted register is safe because k cannot exceed the
// number of lanes already consumed. The next row overwrites padding.
#[inline(always)]
pub(in crate::codec) fn split<T: Word, B: Simd<T>>(
    cpu: B,
    values: &[T; 128],
    len: usize,
    b: u8,
    low: &mut [T; 128],
    high: &mut [T; 128],
    bitmap: &mut [u8; 16],
) -> usize {
    let lanes = 128 / T::BITS as usize;
    // The final vector also contributes to the bitmap and exception count.
    // Only the lanes rounded up to the next load must be clear.
    let group = if B::QUADS { 4 * lanes } else { lanes };
    debug_assert!(values[len..len.next_multiple_of(group)]
        .iter()
        .all(|&x| x == T::default()));
    bitmap.fill(0);
    let mut k = 0;
    if B::QUADS {
        let group = 4 * lanes;
        for start in (0..len).step_by(group) {
            let marks = cpu.split_quad(&values[start..], b, &mut low[start..], &mut high[k..]);
            bitmap[start / 8..][..group / 8].copy_from_slice(&marks.to_le_bytes()[..group / 8]);
            k += marks.count_ones() as usize;
        }
        return k;
    }
    for start in (0..len).step_by(lanes) {
        let x = cpu.words(&values[start..]);
        let (mask, compact) = cpu.compact(cpu.shr(x, b.into()));
        if b != 0 {
            cpu.store(&mut low[start..], cpu.mask(x, b.into()));
        }
        bitmap[start / 8] |= mask << (start % 8);
        cpu.store(&mut high[k..], compact);
        k += mask.count_ones() as usize;
    }
    k
}

// A b-bit field per value occupies exactly b wire rows. Fixed-size
// callers expose this length to the unrolled shifts at compile time.
#[inline(always)]
fn write_row<T: Word, B: Simd<T>>(
    cpu: B,
    input: &mut impl RowSource<T, B>,
    row: usize,
    out: &mut [[u8; 16]],
    word: &mut B::Vector,
    seen: &mut B::Vector,
) {
    let width = out.len();
    let bits = T::BITS as usize;
    let x = input.take(cpu, row);
    *seen = cpu.or(*seen, x);
    let at = row * width;
    let offset = at % bits;
    *word = if offset == 0 {
        x
    } else {
        input.insert(cpu, *word, x, offset)
    };
    if offset + width >= bits {
        cpu.wire(&mut out[at / bits], *word);
        if offset + width > bits {
            *word = cpu.shr(x, bits - offset);
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn write_rows<T: Word, B: Simd<T>, const UNROLL: bool>(
    cpu: B,
    mut input: impl RowSource<T, B>,
    out: &mut [[u8; 16]],
) -> bool {
    let bits = T::BITS as usize;
    let mut seen = cpu.splat(T::default());
    let mut word = seen;
    if UNROLL {
        rows!(bits, |i| {
            write_row(cpu, &mut input, i, out, &mut word, &mut seen);
        });
    } else {
        for i in 0..bits {
            write_row(cpu, &mut input, i, out, &mut word, &mut seen);
        }
    }
    let mut validation = [T::default(); 8];
    cpu.store(&mut validation, seen);
    validation.iter().all(|v| v.to_u64() >> out.len() == 0)
}

#[inline(always)]
pub(super) fn compact<T: Word, B: Simd<T>>(cpu: B, high: B::Vector) -> (u8, B::Vector) {
    let mut row = [T::default(); 8];
    cpu.store(&mut row, high);
    let mut k = 0;
    let mut mask = 0;
    for i in 0..128 / T::BITS as usize {
        if row[i] != T::default() {
            row[k] = row[i];
            k += 1;
            mask |= 1 << i;
        }
    }
    (mask, cpu.words(&row))
}

use crate::codec::{
    packing::{self, with_width},
    Error, Layout, Result,
};

// Native release builds inline the width schedule into the selected CPU entry.
// WASM shares one runtime loop per source and word size across predictors.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::codec) fn pack_rows<T: Word, B: Simd<T>>(
    cpu: B,
    input: impl RowSource<T, B>,
    width: u8,
    bytes: &mut [u8],
) -> bool {
    let wire = bytes.as_chunks_mut::<16>().0;
    debug_assert_eq!(wire.len(), usize::from(width));
    if cfg!(target_arch = "wasm32") {
        return write_rows::<T, B, false>(cpu, input, wire);
    }
    with_width!(T, width, |N| {
        let wire: &mut [[u8; 16]; N] = wire.try_into().unwrap();
        write_rows::<T, B, true>(cpu, input, wire)
    })
}

#[inline(always)]
pub(in crate::codec) fn pack_block<T: Word, B: Simd<T>>(
    cpu: B,
    values: &[T],
    b: u8,
    layout: Layout,
    output: &mut [u8],
) -> Result<usize> {
    // Scalar fixed widths already share the public packer's dispatch.
    if layout == Layout::Horizontal || B::SCALAR {
        if B::DIRECT && (1..=8).contains(&b) {
            let n = (values.len() * usize::from(b)).div_ceil(8);
            let dst = output.get_mut(..n).ok_or(Error::InsufficientOutput)?;
            debug_assert!(values.iter().all(|v| v.to_u64() >> b == 0));
            packing::pack_narrow(values, b, dst);
            return Ok(n);
        }
        return packing::pack_portable::<T, { cfg!(debug_assertions) }>(values, b, layout, output);
    }
    let size = 16 * usize::from(b);
    let bytes = output.get_mut(..size).ok_or(Error::InsufficientOutput)?;
    let valid = pack_rows(cpu, Words(values), b, bytes);
    debug_assert!(valid);
    Ok(size)
}
