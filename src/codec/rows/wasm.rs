//! Rows for a build with SIMD128. Swizzles zero out-of-range byte indices.
use super::{tables, Simd, Word};
use crate::codec::wasm::{load, store};
use core::arch::wasm32::*;

#[derive(Clone, Copy)]
pub(super) struct Wasm;

#[inline(always)]
fn add<T: Word>(x: v128, y: v128) -> v128 {
    if T::BITS == 16 {
        i16x8_add(x, y)
    } else {
        i32x4_add(x, y)
    }
}
#[inline(always)]
fn last<T: Word>(x: v128) -> v128 {
    if T::BITS == 16 {
        i16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(x, x)
    } else {
        i32x4_shuffle::<3, 3, 3, 3>(x, x)
    }
}

#[inline(always)]
fn local<T: Word, const MODE: u8>(x: v128) -> v128 {
    let zero = u32x4_splat(0);
    if T::BITS == 16 {
        let sign = i16x8_sub(zero, v128_and(x, u16x8_splat(1)));
        let d = v128_xor(u16x8_shr(x, 1), sign);
        let d = match MODE {
            crate::codec::vp4::DELTA => x,
            crate::codec::vp4::DELTA1 => i16x8_add(x, i16x8_splat(1)),
            _ => d,
        };
        let x = i16x8_add(d, i16x8_shuffle::<7, 8, 9, 10, 11, 12, 13, 14>(zero, d));
        let x = i16x8_add(x, i16x8_shuffle::<6, 7, 8, 9, 10, 11, 12, 13>(zero, x));
        i16x8_add(x, i16x8_shuffle::<4, 5, 6, 7, 8, 9, 10, 11>(zero, x))
    } else {
        let sign = i32x4_sub(zero, v128_and(x, u32x4_splat(1)));
        let d = v128_xor(u32x4_shr(x, 1), sign);
        let d = match MODE {
            crate::codec::vp4::DELTA => x,
            crate::codec::vp4::DELTA1 => i32x4_add(x, i32x4_splat(1)),
            _ => d,
        };
        let x = i32x4_add(d, i32x4_shuffle::<0, 4, 5, 6>(zero, d));
        i32x4_add(x, i32x4_shuffle::<0, 1, 4, 5>(zero, x))
    }
}
#[inline(always)]
pub(in crate::codec) fn reverse<T: Word>(word: v128) -> v128 {
    let table = load(&tables::NIBBLES);
    let mask = u8x16_splat(15);
    let low = i8x16_swizzle(table, v128_and(word, mask));
    let high = i8x16_swizzle(table, v128_and(u16x8_shr(word, 4), mask));
    let bits = v128_or(u16x8_shl(low, 4), high);
    if T::BITS == 32 {
        i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(bits, bits)
    } else {
        i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(bits, bits)
    }
}
#[inline(always)]
pub(in crate::codec) fn xor_local(word: v128, shift: u8) -> v128 {
    let zero = u32x4_splat(0);
    // WASM masks shift counts. The wire's full-width shift instead yields zero.
    if shift == 32 {
        return zero;
    }
    let d = u32x4_shr(reverse::<u32>(word), shift.into());
    let x = v128_xor(d, i32x4_shuffle::<0, 4, 5, 6>(zero, d));
    v128_xor(x, i32x4_shuffle::<0, 1, 4, 5>(zero, x))
}
impl<T: Word> Simd<T> for Wasm {
    type Vector = v128;
    type Carry = v128;
    const DIRECT: bool = true;
    #[inline(always)]
    fn load(self, b: &[u8; 16]) -> v128 {
        load(b)
    }
    #[inline(always)]
    fn store(self, dst: &mut [T], v: v128) {
        store(&mut dst[..128 / T::BITS as usize], v)
    }
    #[inline(always)]
    fn words(self, values: &[T]) -> v128 {
        load(&values[..128 / T::BITS as usize])
    }
    #[inline(always)]
    fn splat(self, x: T) -> v128 {
        if T::BITS == 16 {
            u16x8_splat(x.to_u64() as u16)
        } else {
            u32x4_splat(x.to_u64() as u32)
        }
    }
    #[inline(always)]
    fn shr(self, x: v128, n: usize) -> v128 {
        if T::BITS == 16 {
            u16x8_shr(x, n as u32)
        } else {
            u32x4_shr(x, n as u32)
        }
    }
    #[inline(always)]
    fn shl(self, x: v128, n: usize) -> v128 {
        if T::BITS == 16 {
            u16x8_shl(x, n as u32)
        } else {
            u32x4_shl(x, n as u32)
        }
    }
    #[inline(always)]
    fn wire(self, output: &mut [u8; 16], x: v128) {
        store(output, x)
    }
    #[inline(always)]
    fn and(self, x: v128, y: v128) -> v128 {
        v128_and(x, y)
    }
    #[inline(always)]
    fn predict<const MODE: u8>(self, x: v128, previous: v128) -> v128 {
        use crate::codec::vp4::{DELTA1, PLAIN, ZIGZAG};
        if MODE == PLAIN {
            return x;
        }
        if T::BITS == 16 {
            let prev = i16x8_shuffle::<7, 8, 9, 10, 11, 12, 13, 14>(previous, x);
            let d = i16x8_sub(x, prev);
            match MODE {
                ZIGZAG => v128_xor(i16x8_shl(d, 1), i16x8_shr(d, 15)),
                DELTA1 => i16x8_sub(d, i16x8_splat(1)),
                _ => d,
            }
        } else {
            let prev = i32x4_shuffle::<3, 4, 5, 6>(previous, x);
            let d = i32x4_sub(x, prev);
            match MODE {
                super::XOR => v128_xor(x, prev),
                ZIGZAG => v128_xor(i32x4_shl(d, 1), i32x4_shr(d, 31)),
                DELTA1 => i32x4_sub(d, i32x4_splat(1)),
                _ => d,
            }
        }
    }
    #[inline(always)]
    fn compact(self, high: v128) -> (u8, v128) {
        let zero = u32x4_splat(0);
        let m = if T::BITS == 16 {
            u16x8_bitmask(u16x8_ne(high, zero))
        } else {
            u32x4_bitmask(u32x4_ne(high, zero))
        };
        (m, i8x16_swizzle(high, load(tables::compact::<T>(m))))
    }
    #[inline(always)]
    fn reverse_pair(self, x: v128, y: v128, shift: u8) -> (v128, v128) {
        debug_assert!(shift < 32);
        (
            u32x4_shr(reverse::<u32>(x), shift.into()),
            u32x4_shr(reverse::<u32>(y), shift.into()),
        )
    }
    #[inline(always)]
    fn or(self, x: v128, y: v128) -> v128 {
        v128_or(x, y)
    }
    #[inline(always)]
    fn init(self, x: T) -> v128 {
        self.splat(x)
    }
    #[inline(always)]
    fn finish(self, c: v128) -> T {
        T::from_u64(u32x4_extract_lane::<0>(c).into())
    }
    #[inline(always)]
    fn local<const MODE: u8>(self, x: v128) -> v128 {
        local::<T, MODE>(x)
    }
    #[inline(always)]
    fn add(self, x: v128, carry: v128) -> v128 {
        add::<T>(x, carry)
    }
    #[inline(always)]
    fn last(self, x: v128) -> v128 {
        last::<T>(x)
    }
    #[inline(always)]
    fn xor_pair(self, x: v128, y: v128, shift: u8, carry: &mut v128) -> (v128, v128) {
        let first = xor_local(x, shift);
        let second = v128_xor(xor_local(y, shift), last::<u32>(first));
        let out = (v128_xor(first, *carry), v128_xor(second, *carry));
        *carry = last::<u32>(out.1);
        out
    }
    #[inline(always)]
    fn expand(self, high: &[T], mask: u8) -> v128 {
        i8x16_swizzle(self.words(high), load(tables::expand::<T>(mask)))
    }
    #[inline(always)]
    fn window(
        self,
        bytes: &[u8; 16],
        offset: usize,
        bits: usize,
        mask: u8,
        bad: &mut v128,
    ) -> v128 {
        let (pairs, mul) = &tables::NARROW[(bits - 1) * 8 + offset];
        let aligned = i8x16_swizzle(load(bytes), load(pairs));
        let scaled = i16x8_mul(aligned, load(mul));
        let compact = v128_and(u16x8_shr(scaled, 8), u16x8_splat((1 << bits) - 1));
        let indices = load(tables::expand::<u16>(mask));
        let row = i8x16_swizzle(compact, indices);
        let zeros = i16x8_eq(row, u16x8_splat(0));
        *bad = v128_or(*bad, v128_andnot(zeros, indices));
        row
    }
    #[inline(always)]
    fn widen(self, v: v128) -> (v128, v128) {
        (u32x4_extend_low_u16x8(v), u32x4_extend_high_u16x8(v))
    }
    #[inline(always)]
    fn valid(self, bad: v128) -> bool {
        !v128_any_true(bad)
    }
}
