use super::{Simd, Word};
#[derive(Clone, Copy)]
pub(in crate::codec) struct Portable<const N: usize>;
impl<T: Word, const N: usize> Simd<T> for Portable<N> {
    type Vector = [T; N];
    type Carry = T;
    const SCALAR: bool = true;
    #[inline(always)]
    fn load(self, b: &[u8; 16]) -> [T; N] {
        core::array::from_fn(|i| {
            if N == 8 {
                T::from_u64(u16::from_le_bytes(b[i * 2..][..2].try_into().unwrap()).into())
            } else {
                T::from_u64(u32::from_le_bytes(b[i * 4..][..4].try_into().unwrap()).into())
            }
        })
    }
    #[inline(always)]
    fn store(self, dst: &mut [T], v: [T; N]) {
        dst[..N].copy_from_slice(&v)
    }
    #[inline(always)]
    fn shl(self, x: [T; N], n: usize) -> [T; N] {
        x.map(|v| T::from_u64(v.to_u64() << n))
    }
    #[inline(always)]
    fn shr(self, x: [T; N], n: usize) -> [T; N] {
        x.map(|v| T::from_u64(v.to_u64() >> n))
    }
    #[inline(always)]
    fn wire(self, output: &mut [u8; 16], x: [T; N]) {
        for (v, dst) in x.into_iter().zip(output.chunks_exact_mut(16 / N)) {
            dst.copy_from_slice(&v.to_u64().to_le_bytes()[..16 / N]);
        }
    }
    #[inline(always)]
    fn and(self, x: [T; N], y: [T; N]) -> [T; N] {
        core::array::from_fn(|i| T::from_u64(x[i].to_u64() & y[i].to_u64()))
    }
    #[inline(always)]
    fn predict<const MODE: u8>(self, x: [T; N], previous: [T; N]) -> [T; N] {
        core::array::from_fn(|i| {
            super::source::residual(x[i], if i == 0 { previous[N - 1] } else { x[i - 1] }, MODE)
        })
    }
    #[inline(always)]
    fn reverse_pair(self, x: [T; N], y: [T; N], shift: u8) -> ([T; N], [T; N]) {
        debug_assert!(shift < 32);
        let reverse = |v: T| T::from_u64(((v.to_u64() as u32).reverse_bits() >> shift).into());
        (x.map(reverse), y.map(reverse))
    }
    #[inline(always)]
    fn or(self, x: [T; N], y: [T; N]) -> [T; N] {
        core::array::from_fn(|i| T::from_u64(x[i].to_u64() | y[i].to_u64()))
    }
    fn init(self, x: T) -> T {
        x
    }
    fn finish(self, c: T) -> T {
        c
    }
    #[inline(always)]
    fn local<const MODE: u8>(self, x: [T; N]) -> [T; N] {
        let mut x = x;
        let mut sum = 0u64;
        for v in &mut x {
            sum = sum.wrapping_add(crate::codec::vp4::difference::<MODE>(v.to_u64()));
            *v = T::from_u64(sum);
        }
        x
    }
    #[inline(always)]
    fn add(self, x: [T; N], carry: T) -> [T; N] {
        x.map(|v| T::from_u64(v.to_u64().wrapping_add(carry.to_u64())))
    }
    #[inline(always)]
    fn last(self, x: [T; N]) -> T {
        x[N - 1]
    }
    #[inline(always)]
    fn xor_pair(self, x: [T; N], y: [T; N], shift: u8, carry: &mut T) -> ([T; N], [T; N]) {
        if shift == 32 {
            return ([*carry; N], [*carry; N]);
        }
        let (mut x, mut y) = self.reverse_pair(x, y, shift);
        let mut previous = carry.to_u64() as u32;
        for v in x.iter_mut().chain(&mut y) {
            previous ^= v.to_u64() as u32;
            *v = T::from_u64(u64::from(previous));
        }
        *carry = T::from_u64(u64::from(previous));
        (x, y)
    }
    #[inline(always)]
    fn splat(self, x: T) -> [T; N] {
        [x; N]
    }
    #[inline(always)]
    fn words(self, values: &[T]) -> [T; N] {
        *values.first_chunk::<N>().unwrap()
    }
    #[inline(always)]
    fn expand(self, high: &[T], mask: u8) -> [T; N] {
        let mut row = [T::default(); N];
        let mut marked = mask;
        let mut rank = 0;
        while marked != 0 {
            row[marked.trailing_zeros() as usize] = high[rank];
            marked &= marked - 1;
            rank += 1;
        }
        row
    }
}
