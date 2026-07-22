use crate::conf::*;

#[inline(always)]
pub fn zigzagenc8(x: i8) -> u8 {
    ((x as u8) << 1) ^ ((x >> 7) as u8)
}

#[inline(always)]
pub fn zigzagdec8(x: u8) -> i8 {
    ((x >> 1) as i8) ^ -((x & 1) as i8)
}

#[inline(always)]
pub fn zigzagenc16(x: i16) -> u16 {
    ((x as u16) << 1) ^ ((x >> 15) as u16)
}

#[inline(always)]
pub fn zigzagdec16(x: u16) -> i16 {
    ((x >> 1) as i16) ^ -((x & 1) as i16)
}

#[inline(always)]
pub fn zigzagenc32(x: i32) -> u32 {
    ((x as u32) << 1) ^ ((x >> 31) as u32)
}

#[inline(always)]
pub fn zigzagdec32(x: u32) -> i32 {
    ((x >> 1) as i32) ^ -((x & 1) as i32)
}

#[inline(always)]
pub fn zigzagenc64(x: i64) -> u64 {
    ((x as u64) << 1) ^ ((x >> 63) as u64)
}

#[inline(always)]
pub fn zigzagdec64(x: u64) -> i64 {
    ((x >> 1) as i64) ^ -((x & 1) as i64)
}

pub fn bit8(inp: *const u8, n: u32, px: *mut u8) -> u8 {
    let mut m: u8 = 0;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        m |= v;
    }
    unsafe { *px = m };
    bsr32(m as u32) as u8
}

pub fn bit16(inp: *const u16, n: u32, px: *mut u16) -> u16 {
    let mut m: u16 = 0;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        m |= v;
    }
    unsafe { *px = m };
    bsr32(m as u32) as u16
}

pub fn bit32(inp: *const u32, n: u32, px: *mut u32) -> u32 {
    let mut m: u32 = 0;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        m |= v;
    }
    unsafe { *px = m };
    bsr32(m)
}

pub fn bit64(inp: *const u64, n: u32, px: *mut u64) -> u32 {
    let mut m: u64 = 0;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        m |= v;
    }
    unsafe {
        *px = m;
    }
    bsr64(m)
}

pub fn bitd32(inp: *const u32, n: u32, px: *mut u32, start: u32) -> u32 {
    let mut m: u32 = 0;
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        let d = v.wrapping_sub(prev);
        prev = v;
        m |= d;
        unsafe { *px = m };
    }
    bsr32(m)
}

pub fn bitd64(inp: *const u64, n: u32, px: *mut u64, start: u64) -> u32 {
    let mut m: u64 = 0;
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        let d = v.wrapping_sub(prev);
        prev = v;
        m |= d;
    }
    unsafe { *px = m };
    bsr64(m)
}

pub fn bitddec32(p: *mut u32, n: u32, start: u32) {
    if n == 0 {
        return;
    }
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *p.add(i) };
        let val = v.wrapping_add(prev);
        unsafe { *p.add(i) = val };
        prev = val;
    }
}

pub fn bitddec64(p: *mut u64, n: u32, start: u64) {
    if n == 0 {
        return;
    }
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *p.add(i) };
        let val = v.wrapping_add(prev);
        unsafe { *p.add(i) = val };
        prev = val;
    }
}

pub fn bitxenc32(inp: *const u32, n: u32, out: *mut u32, start: u32) -> u32 {
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        let x = v ^ prev;
        prev = v;
        unsafe { *out.add(i) = x };
    }
    bsr32(prev)
}

pub fn bitxenc64(inp: *const u64, n: u32, out: *mut u64, start: u64) -> u32 {
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        let x = v ^ prev;
        prev = v;
        unsafe { *out.add(i) = x };
    }
    bsr64(prev)
}

pub fn bitxdec32(p: *mut u32, n: u32, start: u32) {
    if n == 0 {
        return;
    }
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *p.add(i) };
        let val = v ^ prev;
        unsafe { *p.add(i) = val };
        prev = val;
    }
}

pub fn bitxdec64(p: *mut u64, n: u32, start: u64) {
    if n == 0 {
        return;
    }
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *p.add(i) };
        let val = v ^ prev;
        unsafe { *p.add(i) = val };
        prev = val;
    }
}

pub fn bitz32(inp: *const u32, n: u32, px: *mut u32, start: u32) -> u32 {
    let mut m: u32 = 0;
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        let d = v.wrapping_sub(prev);
        prev = v;
        let z = zigzagenc32(d as i32);
        m |= z;
    }
    unsafe { *px = m };
    bsr32(m)
}

pub fn bitzz32(inp: *const u32, n: u32, px: *mut u32, start: u32) -> u32 {
    let mut m: u32 = 0;
    let mut prev = start;
    for i in 0..n as usize {
        let v = unsafe { *inp.add(i) };
        let d = v.wrapping_sub(prev);
        prev = v;
        let zz = (d.wrapping_sub(1) << 1) ^ ((d.wrapping_sub(1) as i32 >> 31) as u32);
        m |= zz;
    }
    unsafe { *px = m };
    bsr32(m)
}

pub fn fppad32(inp: *const f32, n: usize, out: *mut f32, e: f32) {
    if e <= 0.0 {
        for i in 0..n {
            let v = unsafe { *inp.add(i) };
            unsafe { *out.add(i) = v };
        }
        return;
    }
    for i in 0..n {
        let v = unsafe { *inp.add(i) };
        let u = v.to_bits();
        let mantissa = u & ((1 << 23) - 1);
        let exponent = ((u >> 23) & 0xff) as i32;
        if exponent == 0 || exponent == 0xff {
            unsafe { *out.add(i) = v };
            continue;
        }
        let scale = 2.0f32.powi(exponent - 23 - 1);
        let bits_to_keep = ((-(e / scale).log2()).ceil() as i32).max(0).min(23);
        let mask = !((1 << bits_to_keep) - 1);
        let padded = (u & mask) | (mantissa & !mask);
        unsafe { *out.add(i) = f32::from_bits(padded) };
    }
}

pub fn fppad64(inp: *const f64, n: usize, out: *mut f64, e: f64) {
    if e <= 0.0 {
        for i in 0..n {
            let v = unsafe { *inp.add(i) };
            unsafe { *out.add(i) = v };
        }
        return;
    }
    for i in 0..n {
        let v = unsafe { *inp.add(i) };
        let u = v.to_bits();
        let mantissa = u & ((1 << 52) - 1);
        let exponent = ((u >> 52) & 0x7ff) as i32;
        if exponent == 0 || exponent == 0x7ff {
            unsafe { *out.add(i) = v };
            continue;
        }
        let scale = 2.0f64.powi(exponent - 52 - 1);
        let bits_to_keep = ((-(e / scale).log2()).ceil() as i32).max(0).min(52);
        let mask = !((1 << bits_to_keep) - 1);
        let padded = (u & mask) | (mantissa & !mask);
        unsafe { *out.add(i) = f64::from_bits(padded) };
    }
}

#[macro_export]
macro_rules! bitdef {
    ($bw:ident, $br:ident) => {
        let mut $bw: u64 = 0;
        let mut $br: u32 = 0;
    };
}

#[macro_export]
macro_rules! bitput {
    ($bw:ident, $br:ident, $nb:expr, $x:expr) => {
        $bw = $bw.wrapping_add(($x as u64) << $br);
        $br += $nb;
    };
}

#[macro_export]
macro_rules! bitenorm {
    ($bw:ident, $br:ident, $op:ident) => {
        $crate::conf::ctou64($op) = $bw;
        $op = $op.add(($br >> 3) as usize);
        $bw >>= $br & !7;
        $br &= 7;
    };
}

#[macro_export]
macro_rules! bitflush {
    ($bw:ident, $br:ident, $op:ident) => {
        $crate::conf::ctou64($op) = $bw;
        $op = $op.add((($br + 7) >> 3) as usize);
        $bw = 0;
        $br = 0;
    };
}

#[macro_export]
macro_rules! bitbw {
    ($bw:ident, $br:ident) => {
        $bw >> $br
    };
}

#[macro_export]
macro_rules! bitrmv {
    ($br:ident, $nb:expr) => {
        $br += $nb;
    };
}

#[macro_export]
macro_rules! bitdnorm {
    ($bw:ident, $br:ident, $ip:ident) => {
        $bw = $crate::conf::ctou64($ip);
        $ip = $ip.add(($br >> 3) as usize);
        $br &= 7;
    };
}

#[macro_export]
macro_rules! bitalign {
    ($bw:ident, $br:ident, $ip:ident) => {
        $ip = $ip.add((($br + 7) >> 3) as usize);
    };
}
#[cfg(test)]
mod tests {
    use super::*;

    // --- zigzag encode/decode round-trips ---

    #[test]
    fn test_zigzag8() {
        for v in [0i8, 1, -1, 63, -64, 127, -128] {
            assert_eq!(zigzagdec8(zigzagenc8(v)), v, "zigzag8 failed for {v}");
        }
    }

    #[test]
    fn test_zigzag16() {
        for v in [0i16, 1, -1, 1000, -1000, i16::MAX, i16::MIN] {
            assert_eq!(zigzagdec16(zigzagenc16(v)), v, "zigzag16 failed for {v}");
        }
    }

    #[test]
    fn test_zigzag32() {
        for v in [0i32, 1, -1, 100_000, -100_000, i32::MAX, i32::MIN] {
            assert_eq!(zigzagdec32(zigzagenc32(v)), v, "zigzag32 failed for {v}");
        }
    }

    #[test]
    fn test_zigzag64() {
        for v in [
            0i64,
            1,
            -1,
            1_000_000_000,
            -1_000_000_000,
            i64::MAX,
            i64::MIN,
        ] {
            assert_eq!(zigzagdec64(zigzagenc64(v)), v, "zigzag64 failed for {v}");
        }
    }

    // zigzag encoding: non-negative x -> 2x, negative x -> 2|x|-1
    #[test]
    fn test_zigzag32_encoding() {
        assert_eq!(zigzagenc32(0), 0);
        assert_eq!(zigzagenc32(-1), 1);
        assert_eq!(zigzagenc32(1), 2);
        assert_eq!(zigzagenc32(-2), 3);
        assert_eq!(zigzagenc32(2), 4);
    }

    // --- XOR delta encode/decode round-trips ---

    #[test]
    fn test_bitxenc_dec32() {
        let src: Vec<u32> = vec![100, 200, 150, 300, 250];
        let mut enc = vec![0u32; src.len()];
        let start = src[0];
        bitxenc32(src.as_ptr(), src.len() as u32, enc.as_mut_ptr(), start);
        bitxdec32(enc.as_mut_ptr(), src.len() as u32, start);
        assert_eq!(enc, src);
    }

    #[test]
    fn test_bitxenc_dec64() {
        let src: Vec<u64> = vec![1_000_000, 2_000_000, 1_500_000, 3_000_000];
        let mut enc = vec![0u64; src.len()];
        let start = src[0];
        bitxenc64(src.as_ptr(), src.len() as u32, enc.as_mut_ptr(), start);
        bitxdec64(enc.as_mut_ptr(), src.len() as u32, start);
        assert_eq!(enc, src);
    }

    // --- bitd32/64: scan-only functions that return required bit width ---
    // NOTE: bitd32/bitd64 are NOT delta encoders that write an array.
    // They scan the input, compute deltas, OR them into *px (max OR), and
    // return the number of bits needed to represent the largest delta.
    // bitddec32/64 are the in-place cumulative-sum decoders used by vp4.

    #[test]
    fn test_bitd32_returns_bit_width() {
        // src = [0, 7, 14, 21, ...], all deltas = 7 (3 bits)
        let src: Vec<u32> = (0..16).map(|i| i * 7).collect();
        let mut px = 0u32;
        let width = bitd32(src.as_ptr(), src.len() as u32, &mut px, src[0]);
        assert_eq!(width, 3, "delta of 7 needs 3 bits");
        // px holds the OR of all deltas = 7
        assert_eq!(px, 7);
    }

    #[test]
    fn test_bitd64_returns_bit_width() {
        let src: Vec<u64> = (0..16).map(|i| i * 13).collect();
        let mut px = 0u64;
        let width = bitd64(src.as_ptr(), src.len() as u32, &mut px, src[0]);
        assert_eq!(width, 4, "delta of 13 needs 4 bits");
        assert_eq!(px, 13);
    }

    #[test]
    fn test_bitddec32_cumulative_sum() {
        // Simulate what vp4 does: store raw deltas, then decode in-place.
        // deltas for [0, 7, 14, 21] with start=0 are [0, 7, 7, 7].
        let mut deltas: Vec<u32> = vec![0, 7, 7, 7];
        bitddec32(deltas.as_mut_ptr(), deltas.len() as u32, 0);
        assert_eq!(deltas, vec![0, 7, 14, 21]);
    }

    #[test]
    fn test_bitddec64_cumulative_sum() {
        let mut deltas: Vec<u64> = vec![0, 13, 13, 13];
        bitddec64(deltas.as_mut_ptr(), deltas.len() as u32, 0);
        assert_eq!(deltas, vec![0, 13, 26, 39]);
    }

    // --- bit width computation ---

    #[test]
    fn test_bit32_max_width() {
        let data: Vec<u32> = vec![0, 1, 2, 3, 255];
        let mut px = 0u32;
        let width = bit32(data.as_ptr(), data.len() as u32, &mut px);
        // max value 255 needs 8 bits
        assert_eq!(width, 8, "bit32 should return 8 for max=255");
    }

    #[test]
    fn test_bit32_zeros() {
        let data: Vec<u32> = vec![0u32; 16];
        let mut px = 0u32;
        let width = bit32(data.as_ptr(), data.len() as u32, &mut px);
        assert_eq!(width, 0, "bit32 of all zeros should return 0");
    }
}
