//! NEON rows for little-endian AArch64. Reinterpret register lanes only,
//! keeping input bytes and output words at their original alignment.
use super::{tables, Simd, Word};
use core::arch::aarch64::*;

#[derive(Clone, Copy)]
pub(super) struct Neon;
type V = uint8x16_t;

#[inline(always)]
fn load<T: Word>(bytes: &[T]) -> V {
    assert!(size_of_val(bytes) >= 16);
    // SAFETY: NEON is enabled. The initialized prefix has no padding,
    // and a byte load permits unaligned input.
    unsafe { vld1q_u8(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn add<T: Word>(x: V, y: V) -> V {
    if T::BITS == 16 {
        vreinterpretq_u8_u16(vaddq_u16(vreinterpretq_u16_u8(x), vreinterpretq_u16_u8(y)))
    } else {
        vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(x), vreinterpretq_u32_u8(y)))
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn last<T: Word>(x: V) -> V {
    if T::BITS == 16 {
        vreinterpretq_u8_u16(vdupq_laneq_u16::<7>(vreinterpretq_u16_u8(x)))
    } else {
        vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u8(x)))
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn local<T: Word, const MODE: u8>(x: V) -> V {
    if T::BITS == 16 {
        let zero = vdupq_n_u16(0);
        let x = vreinterpretq_u16_u8(x);
        let sign = vsubq_u16(zero, vandq_u16(x, vdupq_n_u16(1)));
        let d = veorq_u16(vshrq_n_u16::<1>(x), sign);
        let d = match MODE {
            crate::codec::vp4::DELTA => x,
            crate::codec::vp4::DELTA1 => vaddq_u16(x, vdupq_n_u16(1)),
            _ => d,
        };
        let pairs = vaddq_u16(d, vextq_u16::<7>(zero, d));
        let fours = vaddq_u16(pairs, vextq_u16::<6>(zero, pairs));
        vreinterpretq_u8_u16(vaddq_u16(fours, vextq_u16::<4>(zero, fours)))
    } else {
        let zero = vdupq_n_u32(0);
        let x = vreinterpretq_u32_u8(x);
        let sign = vsubq_u32(zero, vandq_u32(x, vdupq_n_u32(1)));
        let d = veorq_u32(vshrq_n_u32::<1>(x), sign);
        let d = match MODE {
            crate::codec::vp4::DELTA => x,
            crate::codec::vp4::DELTA1 => vaddq_u32(x, vdupq_n_u32(1)),
            _ => d,
        };
        let pairs = vaddq_u32(d, vextq_u32::<3>(zero, d));
        vreinterpretq_u8_u32(vaddq_u32(pairs, vextq_u32::<2>(zero, pairs)))
    }
}
#[inline]
#[target_feature(enable = "neon")]
fn xor_local(x: V, shift: u8) -> V {
    let zero = vdupq_n_u32(0);
    let reversed = vrev32q_u8(vrbitq_u8(x));
    let delta = vshlq_u32(
        vreinterpretq_u32_u8(reversed),
        vdupq_n_s32(-i32::from(shift)),
    );
    let pairs = veorq_u32(delta, vextq_u32::<3>(zero, delta));
    vreinterpretq_u8_u32(veorq_u32(pairs, vextq_u32::<2>(zero, pairs)))
}

#[inline]
#[target_feature(enable = "neon")]
fn shift<T: Word>(x: V, n: i32) -> V {
    if T::BITS == 16 {
        vreinterpretq_u8_u16(vshlq_u16(vreinterpretq_u16_u8(x), vdupq_n_s16(n as i16)))
    } else {
        vreinterpretq_u8_u32(vshlq_u32(vreinterpretq_u32_u8(x), vdupq_n_s32(n)))
    }
}

impl<T: Word> Simd<T> for Neon {
    type Vector = V;
    type Carry = V;
    const DIRECT: bool = true;
    #[inline(always)]
    fn load(self, b: &[u8; 16]) -> V {
        load(b)
    }
    #[inline(always)]
    fn store(self, dst: &mut [T], v: V) {
        assert!(size_of_val(dst) >= 16);
        // SAFETY: the exclusive slice covers at least one full vector.
        // Every bit pattern is a valid sealed unsigned word.
        unsafe { vst1q_u8(dst.as_mut_ptr().cast(), v) }
    }
    #[inline(always)]
    fn words(self, values: &[T]) -> V {
        load(values)
    }
    #[inline(always)]
    fn splat(self, x: T) -> V {
        // SAFETY: this backend is compiled only with NEON.
        unsafe {
            if T::BITS == 16 {
                vreinterpretq_u8_u16(vdupq_n_u16(x.to_u64() as u16))
            } else {
                vreinterpretq_u8_u32(vdupq_n_u32(x.to_u64() as u32))
            }
        }
    }
    #[inline(always)]
    fn shr(self, x: V, n: usize) -> V {
        // SAFETY: this backend is compiled only with NEON.
        unsafe { shift::<T>(x, -(n as i32)) }
    }
    #[inline(always)]
    fn shl(self, x: V, n: usize) -> V {
        // SAFETY: this backend is compiled only with NEON.
        unsafe { shift::<T>(x, n as i32) }
    }
    fn and(self, x: V, y: V) -> V {
        // SAFETY: this backend is compiled only with NEON.
        unsafe { vandq_u8(x, y) }
    }
    fn or(self, x: V, y: V) -> V {
        // SAFETY: this backend is compiled only with NEON.
        unsafe { vorrq_u8(x, y) }
    }
    #[inline(always)]
    fn init(self, x: T) -> V {
        self.splat(x)
    }
    #[inline(always)]
    fn finish(self, c: V) -> T {
        // SAFETY: this backend is compiled only with NEON.
        unsafe { T::from_u64(vgetq_lane_u32::<0>(vreinterpretq_u32_u8(c)).into()) }
    }
    #[inline(always)]
    fn local<const MODE: u8>(self, x: V) -> V {
        // SAFETY: this build requires NEON.
        unsafe { local::<T, MODE>(x) }
    }
    #[inline(always)]
    fn add(self, x: V, carry: V) -> V {
        // SAFETY: this build requires NEON.
        unsafe { add::<T>(x, carry) }
    }
    #[inline(always)]
    fn last(self, x: V) -> V {
        // SAFETY: this build requires NEON.
        unsafe { last::<T>(x) }
    }
    #[inline(always)]
    fn xor_pair(self, x: V, y: V, shift: u8, carry: &mut V) -> (V, V) {
        // SAFETY: this backend is compiled only with NEON.
        unsafe {
            let first = xor_local(x, shift);
            let second = veorq_u8(xor_local(y, shift), last::<u32>(first));
            let out = (veorq_u8(first, *carry), veorq_u8(second, *carry));
            *carry = last::<u32>(out.1);
            out
        }
    }
    #[inline(always)]
    fn expand(self, high: &[T], mask: u8) -> V {
        // SAFETY: this backend is compiled only with NEON.
        unsafe { vqtbl1q_u8(load(high), load(tables::expand::<T>(mask))) }
    }
    #[inline(always)]
    fn window(self, bytes: &[u8; 16], offset: usize, bits: usize, mask: u8, bad: &mut V) -> V {
        // SAFETY: this backend is compiled only with NEON.
        unsafe {
            let (pairs, mul) = &tables::NARROW[(bits - 1) * 8 + offset];
            let aligned = vqtbl1q_u8(load(bytes), load(pairs));
            let scaled = vmulq_u16(
                vreinterpretq_u16_u8(aligned),
                vreinterpretq_u16_u8(load(mul)),
            );
            let compact = vandq_u16(vshrq_n_u16::<8>(scaled), vdupq_n_u16((1 << bits) - 1));
            let indices = load(tables::expand::<u16>(mask));
            let row = vqtbl1q_u8(vreinterpretq_u8_u16(compact), indices);
            let zeros = vreinterpretq_u8_u16(vceqzq_u16(vreinterpretq_u16_u8(row)));
            *bad = vorrq_u8(*bad, vbicq_u8(zeros, indices));
            row
        }
    }
    #[inline(always)]
    fn widen(self, v: V) -> (V, V) {
        // SAFETY: this backend is compiled only with NEON.
        unsafe {
            let x = vreinterpretq_u16_u8(v);
            (
                vreinterpretq_u8_u32(vmovl_u16(vget_low_u16(x))),
                vreinterpretq_u8_u32(vmovl_high_u16(x)),
            )
        }
    }
    #[inline(always)]
    fn valid(self, bad: V) -> bool {
        // SAFETY: this backend is compiled only with NEON.
        unsafe { vmaxvq_u8(bad) == 0 }
    }
}
