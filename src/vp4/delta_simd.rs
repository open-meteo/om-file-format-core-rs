// Portable SIMD accelerated delta/zigzag transforms.
// Requires `#![feature(portable_simd)]` (nightly) activated via `--features portable-simd`.
//
// These operate on slice references (safe) rather than raw pointers.
// The vp4.rs macros call into these for the bulk of data, with scalar remainder.

#![cfg(feature = "portable-simd")]

use core::simd::num::SimdInt;
use core::simd::num::SimdUint;
use core::simd::*;

macro_rules! gen_data {
    ($T:ty, $len:expr) => {{
        (0..$len).map(|i| ((i * 7 + 3) as $T)).collect::<Vec<$T>>()
    }};
}

macro_rules! check_delta_enc_dec {
    ($T:ty, $len:expr, $enc:ident, $dec:ident) => {{
        let src = gen_data!($T, $len);
        let mut encoded = vec![<$T>::default(); $len];
        $enc(&src, &mut encoded, 0 as $T);
        let mut decoded = encoded.clone();
        $dec(&mut decoded, 0 as $T);
        assert_eq!(
            decoded,
            src,
            "delta roundtrip failed for {} len={}",
            stringify!($T),
            $len
        );
    }};
}

macro_rules! check_delta1_enc_dec {
    ($T:ty, $len:expr, $enc:ident, $dec:ident) => {{
        let src = gen_data!($T, $len);
        let mut encoded = vec![<$T>::default(); $len];
        $enc(&src, &mut encoded, 0 as $T);
        let mut decoded = encoded.clone();
        $dec(&mut decoded, 0 as $T);
        assert_eq!(
            decoded,
            src,
            "delta1 roundtrip failed for {} len={}",
            stringify!($T),
            $len
        );
    }};
}

// ─── Delta encode: out[i] = inp[i] - prev ────────────────────────────────
// inp and out may alias (in-place).

#[inline]
pub fn delta_encode32(inp: &[u32], out: &mut [u32], mut prev: u32) {
    let n = inp.len().min(out.len());
    let full = n / 4 * 4;

    for i in (0..full).step_by(4) {
        // SAFETY: i + 4 <= full <= n, so i..i+4 is in-bounds for both inp and out.
        let v = Simd::<u32, 4>::from_array(unsafe {
            *inp.get_unchecked(i..i + 4).as_ptr().cast::<[u32; 4]>()
        });
        // "shifted" = [prev, v[0], v[1], v[2]]: shift lanes right by 1, fill lane 0 with prev.
        let shifted = simd_swizzle!(v, Simd::splat(prev), [4, 0, 1, 2]);
        let d = v - shifted;
        unsafe {
            d.copy_to_slice(out.get_unchecked_mut(i..i + 4));
        }
        prev = unsafe { *inp.get_unchecked(i + 3) };
    }

    for i in full..n {
        let d = inp[i].wrapping_sub(prev);
        out[i] = d;
        prev = inp[i];
    }
}

#[inline]
pub fn delta_encode16(inp: &[u16], out: &mut [u16], mut prev: u16) {
    let n = inp.len().min(out.len());
    let full = n / 8 * 8;

    for i in (0..full).step_by(8) {
        let v = Simd::<u16, 8>::from_array(unsafe {
            *inp.get_unchecked(i..i + 8).as_ptr().cast::<[u16; 8]>()
        });
        let shifted = simd_swizzle!(v, Simd::splat(prev), [8, 0, 1, 2, 3, 4, 5, 6]);
        let d = v - shifted;
        unsafe {
            d.copy_to_slice(out.get_unchecked_mut(i..i + 8));
        }
        prev = unsafe { *inp.get_unchecked(i + 7) };
    }

    for i in full..n {
        let d = inp[i].wrapping_sub(prev);
        out[i] = d;
        prev = inp[i];
    }
}

// ─── Delta decode (prefix sum): out[i] += prev (in-place) ────────────────

#[inline]
pub fn delta_decode32(buf: &mut [u32], mut prev: u32) {
    let n = buf.len();
    let full = n / 4 * 4;

    for i in (0..full).step_by(4) {
        // SAFETY: i + 4 <= full <= n.
        let v = Simd::<u32, 4>::from_array(unsafe {
            *buf.get_unchecked(i..i + 4).as_ptr().cast::<[u32; 4]>()
        });

        // Kogge-Stone XOR prefix-sum (additive here):
        // Step 1: shift right 1 lane (lane 0 = 0, not prev — we add prev separately as splat)
        let r1 = v + simd_swizzle!(v, Simd::splat(0u32), [4, 0, 1, 2]);
        // Step 2: shift right 2 lanes
        let r2 = r1 + simd_swizzle!(r1, Simd::splat(0u32), [4, 4, 0, 1]);
        // Add prev to all lanes
        let result = r2 + Simd::splat(prev);

        unsafe {
            result.copy_to_slice(buf.get_unchecked_mut(i..i + 4));
        }
        prev = result[3];
    }

    for i in full..n {
        prev = prev.wrapping_add(buf[i]);
        buf[i] = prev;
    }
}

#[inline]
pub fn delta_decode16(buf: &mut [u16], mut prev: u16) {
    let n = buf.len();
    let full = n / 8 * 8;

    for i in (0..full).step_by(8) {
        let v = Simd::<u16, 8>::from_array(unsafe {
            *buf.get_unchecked(i..i + 8).as_ptr().cast::<[u16; 8]>()
        });

        // Kogge-Stone prefix-sum (3 stages for 8 lanes):
        let r1 = v + simd_swizzle!(v, Simd::splat(0u16), [8, 0, 1, 2, 3, 4, 5, 6]);
        let r2 = r1 + simd_swizzle!(r1, Simd::splat(0u16), [8, 8, 0, 1, 2, 3, 4, 5]);
        let r3 = r2 + simd_swizzle!(r2, Simd::splat(0u16), [8, 8, 8, 8, 0, 1, 2, 3]);
        let result = r3 + Simd::splat(prev);

        unsafe {
            result.copy_to_slice(buf.get_unchecked_mut(i..i + 8));
        }
        prev = result[7];
    }

    for i in full..n {
        prev = prev.wrapping_add(buf[i]);
        buf[i] = prev;
    }
}

// ─── Delta-1 encode: out[i] = inp[i] - prev - 1 ──────────────────────────

#[inline]
pub fn delta1_encode32(inp: &[u32], out: &mut [u32], mut prev: u32) {
    let n = inp.len().min(out.len());
    let full = n / 4 * 4;
    let one: Simd<u32, 4> = Simd::splat(1u32);

    for i in (0..full).step_by(4) {
        let v = Simd::<u32, 4>::from_array(unsafe {
            *inp.get_unchecked(i..i + 4).as_ptr().cast::<[u32; 4]>()
        });
        let shifted = simd_swizzle!(v, Simd::splat(prev), [4, 0, 1, 2]);
        let d = v - shifted - one;
        unsafe {
            d.copy_to_slice(out.get_unchecked_mut(i..i + 4));
        }
        prev = unsafe { *inp.get_unchecked(i + 3) };
    }

    for i in full..n {
        let d = inp[i].wrapping_sub(prev).wrapping_sub(1);
        out[i] = d;
        prev = inp[i];
    }
}

#[inline]
pub fn delta1_encode16(inp: &[u16], out: &mut [u16], mut prev: u16) {
    let n = inp.len().min(out.len());
    let full = n / 8 * 8;
    let one: Simd<u16, 8> = Simd::splat(1u16);

    for i in (0..full).step_by(8) {
        let v = Simd::<u16, 8>::from_array(unsafe {
            *inp.get_unchecked(i..i + 8).as_ptr().cast::<[u16; 8]>()
        });
        let shifted = simd_swizzle!(v, Simd::splat(prev), [8, 0, 1, 2, 3, 4, 5, 6]);
        let d = v - shifted - one;
        unsafe {
            d.copy_to_slice(out.get_unchecked_mut(i..i + 8));
        }
        prev = unsafe { *inp.get_unchecked(i + 7) };
    }

    for i in full..n {
        let d = inp[i].wrapping_sub(prev).wrapping_sub(1);
        out[i] = d;
        prev = inp[i];
    }
}

// ─── Delta-1 decode: out[i] += prev + 1 (in-place) ───────────────────────

#[inline]
pub fn delta1_decode32(buf: &mut [u32], mut prev: u32) {
    let n = buf.len();
    let full = n / 4 * 4;

    for i in (0..full).step_by(4) {
        let v = Simd::<u32, 4>::from_array(unsafe {
            *buf.get_unchecked(i..i + 4).as_ptr().cast::<[u32; 4]>()
        });

        let r1 = v + simd_swizzle!(v, Simd::splat(0u32), [4, 0, 1, 2]);
        let r2 = r1 + simd_swizzle!(r1, Simd::splat(0u32), [4, 4, 0, 1]);
        // delta-1: cumulative +1 per position: [1, 2, 3, 4]
        let result = r2 + Simd::splat(prev) + Simd::from_array([1, 2, 3, 4]);

        unsafe {
            result.copy_to_slice(buf.get_unchecked_mut(i..i + 4));
        }
        prev = result[3];
    }

    for i in full..n {
        prev = prev.wrapping_add(buf[i]).wrapping_add(1);
        buf[i] = prev;
    }
}

#[inline]
pub fn delta1_decode16(buf: &mut [u16], mut prev: u16) {
    let n = buf.len();
    let full = n / 8 * 8;

    for i in (0..full).step_by(8) {
        let v = Simd::<u16, 8>::from_array(unsafe {
            *buf.get_unchecked(i..i + 8).as_ptr().cast::<[u16; 8]>()
        });

        let r1 = v + simd_swizzle!(v, Simd::splat(0u16), [8, 0, 1, 2, 3, 4, 5, 6]);
        let r2 = r1 + simd_swizzle!(r1, Simd::splat(0u16), [8, 8, 0, 1, 2, 3, 4, 5]);
        let r3 = r2 + simd_swizzle!(r2, Simd::splat(0u16), [8, 8, 8, 8, 0, 1, 2, 3]);
        let result = r3 + Simd::splat(prev) + Simd::from_array([1, 2, 3, 4, 5, 6, 7, 8]);

        unsafe {
            result.copy_to_slice(buf.get_unchecked_mut(i..i + 8));
        }
        prev = result[7];
    }

    for i in full..n {
        prev = prev.wrapping_add(buf[i]).wrapping_add(1);
        buf[i] = prev;
    }
}

// ─── Zigzag encode: out[i] = zigzag(inp[i] - prev) ───────────────────────
// inp[i] and prev are u32; the delta is cast to i32 for zigzag encoding.

#[inline]
pub fn zigzag_encode32(inp: &[u32], out: &mut [u32], mut prev: u32) {
    let n = inp.len().min(out.len());
    let full = n / 4 * 4;

    for i in (0..full).step_by(4) {
        let v = Simd::<u32, 4>::from_array(unsafe {
            *inp.get_unchecked(i..i + 4).as_ptr().cast::<[u32; 4]>()
        });
        let shifted = simd_swizzle!(v, Simd::splat(prev), [4, 0, 1, 2]);
        let d: Simd<i32, 4> = (v - shifted).cast();
        let enc: Simd<u32, 4> = ((d << Simd::splat(1)) ^ (d >> Simd::splat(31))).cast();
        unsafe {
            enc.copy_to_slice(out.get_unchecked_mut(i..i + 4));
        }
        prev = unsafe { *inp.get_unchecked(i + 3) };
    }

    for i in full..n {
        let d = inp[i].wrapping_sub(prev) as i32;
        out[i] = crate::bitutil::zigzagenc32(d);
        prev = inp[i];
    }
}

#[inline]
pub fn zigzag_encode16(inp: &[u16], out: &mut [u16], mut prev: u16) {
    let n = inp.len().min(out.len());
    let full = n / 8 * 8;

    for i in (0..full).step_by(8) {
        let v = Simd::<u16, 8>::from_array(unsafe {
            *inp.get_unchecked(i..i + 8).as_ptr().cast::<[u16; 8]>()
        });
        let shifted = simd_swizzle!(v, Simd::splat(prev), [8, 0, 1, 2, 3, 4, 5, 6]);
        let d: Simd<i16, 8> = (v - shifted).cast();
        let enc: Simd<u16, 8> = ((d << Simd::splat(1)) ^ (d >> Simd::splat(15))).cast();
        unsafe {
            enc.copy_to_slice(out.get_unchecked_mut(i..i + 8));
        }
        prev = unsafe { *inp.get_unchecked(i + 7) };
    }

    for i in full..n {
        let d = inp[i].wrapping_sub(prev) as i16;
        out[i] = crate::bitutil::zigzagenc16(d);
        prev = inp[i];
    }
}

// ─── Zigzag decode: out[i] = prev + zigzag_decode(inp[i]) ────────────────
// in-place: buf holds the zigzag-encoded deltas, replaced with original values.

#[inline]
pub fn zigzag_decode32(buf: &mut [u32], mut prev: u32) {
    let n = buf.len();
    let full = n / 4 * 4;

    for i in (0..full).step_by(4) {
        let v = Simd::<u32, 4>::from_array(unsafe {
            *buf.get_unchecked(i..i + 4).as_ptr().cast::<[u32; 4]>()
        });
        let d: Simd<i32, 4> = (v >> Simd::splat(1)).cast();
        let sign = (v & Simd::splat(1u32)).cast::<i32>();
        let deltas: Simd<u32, 4> = (d ^ (-sign)).cast();

        // Prefix sum then add prev.
        let r1 = deltas + simd_swizzle!(deltas, Simd::splat(0u32), [4, 0, 1, 2]);
        let r2 = r1 + simd_swizzle!(r1, Simd::splat(0u32), [4, 4, 0, 1]);
        let result = r2 + Simd::splat(prev);

        unsafe {
            result.copy_to_slice(buf.get_unchecked_mut(i..i + 4));
        }
        prev = result[3];
    }

    for i in full..n {
        let delta = crate::bitutil::zigzagdec32(buf[i]);
        prev = prev.wrapping_add(delta as u32);
        buf[i] = prev;
    }
}

#[inline]
pub fn zigzag_decode16(buf: &mut [u16], mut prev: u16) {
    let n = buf.len();
    let full = n / 8 * 8;

    for i in (0..full).step_by(8) {
        let v = Simd::<u16, 8>::from_array(unsafe {
            *buf.get_unchecked(i..i + 8).as_ptr().cast::<[u16; 8]>()
        });
        let d: Simd<i16, 8> = (v >> Simd::splat(1)).cast();
        let sign = (v & Simd::splat(1u16)).cast::<i16>();
        let deltas: Simd<u16, 8> = (d ^ (-sign)).cast();

        // Prefix sum then add prev (3 stages for 8 lanes).
        let r1 = deltas + simd_swizzle!(deltas, Simd::splat(0u16), [8, 0, 1, 2, 3, 4, 5, 6]);
        let r2 = r1 + simd_swizzle!(r1, Simd::splat(0u16), [8, 8, 0, 1, 2, 3, 4, 5]);
        let r3 = r2 + simd_swizzle!(r2, Simd::splat(0u16), [8, 8, 8, 8, 0, 1, 2, 3]);
        let result = r3 + Simd::splat(prev);

        unsafe {
            result.copy_to_slice(buf.get_unchecked_mut(i..i + 8));
        }
        prev = result[7];
    }

    for i in full..n {
        let delta = crate::bitutil::zigzagdec16(buf[i]);
        prev = prev.wrapping_add(delta as u16);
        buf[i] = prev;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── delta encode/decode ──

    #[test]
    fn test_delta_encode_decode32_small() {
        check_delta_enc_dec!(u32, 3, delta_encode32, delta_decode32);
    }
    #[test]
    fn test_delta_encode_decode32_exact() {
        check_delta_enc_dec!(u32, 4, delta_encode32, delta_decode32);
    }
    #[test]
    fn test_delta_encode_decode32_large() {
        check_delta_enc_dec!(u32, 100, delta_encode32, delta_decode32);
    }
    #[test]
    fn test_delta_encode_decode32_odd() {
        check_delta_enc_dec!(u32, 17, delta_encode32, delta_decode32);
    }
    #[test]
    fn test_delta_encode_decode32_single() {
        check_delta_enc_dec!(u32, 1, delta_encode32, delta_decode32);
    }

    #[test]
    fn test_delta_encode_decode16_small() {
        check_delta_enc_dec!(u16, 7, delta_encode16, delta_decode16);
    }
    #[test]
    fn test_delta_encode_decode16_exact() {
        check_delta_enc_dec!(u16, 8, delta_encode16, delta_decode16);
    }
    #[test]
    fn test_delta_encode_decode16_large() {
        check_delta_enc_dec!(u16, 100, delta_encode16, delta_decode16);
    }
    #[test]
    fn test_delta_encode_decode16_odd() {
        check_delta_enc_dec!(u16, 15, delta_encode16, delta_decode16);
    }
    #[test]
    fn test_delta_encode_decode16_single() {
        check_delta_enc_dec!(u16, 1, delta_encode16, delta_decode16);
    }

    // ── zigzag encode/decode (via dedicated helpers since types differ) ──

    fn check_zigzag32(len: usize) {
        let src = gen_data!(u32, len);
        let mut encoded = vec![0u32; len];
        zigzag_encode32(&src, &mut encoded, 0);
        let mut decoded = encoded.clone();
        zigzag_decode32(&mut decoded, 0);
        assert_eq!(decoded, src, "zigzag32 roundtrip failed for len={len}");
    }

    #[test]
    fn test_zigzag32_small() {
        check_zigzag32(3);
    }
    #[test]
    fn test_zigzag32_exact() {
        check_zigzag32(4);
    }
    #[test]
    fn test_zigzag32_large() {
        check_zigzag32(100);
    }
    #[test]
    fn test_zigzag32_odd() {
        check_zigzag32(17);
    }
    #[test]
    fn test_zigzag32_single() {
        check_zigzag32(1);
    }

    fn check_zigzag16(len: usize) {
        let src = gen_data!(u16, len);
        let mut encoded = vec![0u16; len];
        zigzag_encode16(&src, &mut encoded, 0);
        let mut decoded = encoded.clone();
        zigzag_decode16(&mut decoded, 0);
        assert_eq!(decoded, src, "zigzag16 roundtrip failed for len={len}");
    }

    #[test]
    fn test_zigzag16_small() {
        check_zigzag16(7);
    }
    #[test]
    fn test_zigzag16_exact() {
        check_zigzag16(8);
    }
    #[test]
    fn test_zigzag16_large() {
        check_zigzag16(100);
    }
    #[test]
    fn test_zigzag16_odd() {
        check_zigzag16(15);
    }
    #[test]
    fn test_zigzag16_single() {
        check_zigzag16(1);
    }

    // ── delta-1 encode/decode ──

    #[test]
    fn test_delta1_32_small() {
        check_delta1_enc_dec!(u32, 3, delta1_encode32, delta1_decode32);
    }
    #[test]
    fn test_delta1_32_exact() {
        check_delta1_enc_dec!(u32, 4, delta1_encode32, delta1_decode32);
    }
    #[test]
    fn test_delta1_32_large() {
        check_delta1_enc_dec!(u32, 100, delta1_encode32, delta1_decode32);
    }
    #[test]
    fn test_delta1_32_single() {
        check_delta1_enc_dec!(u32, 1, delta1_encode32, delta1_decode32);
    }
    #[test]
    fn test_delta1_16_small() {
        check_delta1_enc_dec!(u16, 7, delta1_encode16, delta1_decode16);
    }
    #[test]
    fn test_delta1_16_exact() {
        check_delta1_enc_dec!(u16, 8, delta1_encode16, delta1_decode16);
    }
    #[test]
    fn test_delta1_16_large() {
        check_delta1_enc_dec!(u16, 100, delta1_encode16, delta1_decode16);
    }
    #[test]
    fn test_delta1_16_single() {
        check_delta1_enc_dec!(u16, 1, delta1_encode16, delta1_decode16);
    }
}
