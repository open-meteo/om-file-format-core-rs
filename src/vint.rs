use crate::conf::*;

pub const VB_SIZE: u32 = 64;
pub const VB_MAX: u32 = 254;
pub const VB_B2: u32 = 6;
pub const VB_B3: u32 = 3;
pub const VB_BA3: u32 = VB_MAX - (VB_SIZE / 8 - 3);
pub const VB_BA2: u32 = VB_BA3 - (1 << VB_B3);
pub const VB_OFS1: u32 = VB_BA2 - (1 << VB_B2);
pub const VB_OFS2: u32 = VB_OFS1 + (1 << (8 + VB_B2));
pub const VB_OFS3: u32 = VB_OFS2 + (1 << (16 + VB_B3));

#[inline]
pub fn vblen32(x: u32) -> u32 {
    if x < VB_OFS1 {
        1
    } else if x < VB_OFS2 {
        2
    } else if x < VB_OFS3 {
        3
    } else {
        bsr32(x).div_ceil(8) + 1
    }
}

/// Encode `n` 16-bit values using TurboVByte's 16-bit wire format.
///
/// This is not equivalent to reinterpreting `inp` as `u32`: values are read at
/// two-byte strides and C replaces expansion beyond `2 * n` bytes with `0xff`
/// followed by the raw `u16` bytes.
///
/// # Safety
/// `inp` must contain `n` aligned, initialized values. `out` must have room for
/// the speculative encoding (up to `3 * n` bytes) and must not overlap `inp`.
#[inline]
pub unsafe fn vbenc16(inp: *const u16, n: u32, out: *mut u8) -> *mut u8 {
    let mut op = out;
    for i in 0..n as usize {
        let x = *inp.add(i) as u32;
        if x < VB_OFS1 {
            *op = x as u8;
            op = op.add(1);
        } else if x < VB_OFS2 {
            stou16(op, bswap16(((VB_OFS1 << 8) + (x - VB_OFS1)) as u16));
            op = op.add(2);
        } else {
            // VB_OFS3 is greater than u16::MAX.
            *op = (VB_BA2 + ((x - VB_OFS2) >> 16)) as u8;
            stou16(op.add(1), x.wrapping_sub(VB_OFS2) as u16);
            op = op.add(3);
        }
    }

    let raw_len = n as usize * core::mem::size_of::<u16>();
    if op.offset_from(out) as usize > raw_len {
        *out = (VB_MAX + 1) as u8;
        std::ptr::copy_nonoverlapping(inp.cast::<u8>(), out.add(1), raw_len);
        out.add(1 + raw_len)
    } else {
        op
    }
}

#[inline]
pub fn vblen64(x: u64) -> u32 {
    if x < (1 << 7) {
        1
    } else if x < (1 << 14) {
        2
    } else if x < (1 << 21) {
        3
    } else if x < (1 << 28) {
        4
    } else if x < (1u64 << 35) {
        5
    } else if x < (1u64 << 42) {
        6
    } else if x < (1u64 << 49) {
        7
    } else if x < (1u64 << 56) {
        8
    } else {
        9
    }
}

pub unsafe fn vbenc32(inp: *const u32, n: u32, out: *mut u8) -> *mut u8 {
    let mut op = out;
    for i in 0..n as usize {
        let x = *inp.add(i);
        if x < VB_OFS1 {
            *op = x as u8;
            op = op.add(1);
        } else if x < VB_OFS2 {
            stou16(op, bswap16((VB_OFS1 << 8 | (x - VB_OFS1)) as u16));
            op = op.add(2);
        } else if x < VB_OFS3 {
            *op = (VB_BA2 + ((x - VB_OFS2) >> 16)) as u8;
            stou16(op.add(1), x as u16);
            op = op.add(3);
        } else {
            let b = bsr32(x).div_ceil(8);
            *op = (VB_BA3 + b - 3) as u8;
            stou32(op.add(1), x);
            op = op.add(1 + b as usize);
        }
    }
    let raw_len = n as usize * core::mem::size_of::<u32>();
    if op.offset_from(out) as usize > raw_len {
        *out = (VB_MAX + 1) as u8;
        std::ptr::copy_nonoverlapping(inp.cast::<u8>(), out.add(1), raw_len);
        out.add(1 + raw_len)
    } else {
        op
    }
}

pub unsafe fn vbenc64(inp: *const u64, n: u32, out: *mut u8) -> *mut u8 {
    let mut op = out;
    for i in 0..n as usize {
        let x = *inp.add(i);
        if x < (1 << 7) as u64 {
            *op = x as u8;
            op = op.add(1);
        } else if x < (1 << 14) as u64 {
            stou16(op, bswap16((x | 0x8000) as u16));
            op = op.add(2);
        } else if x < (1 << 21) as u64 {
            *op = ((x >> 16) | 0xc0) as u8;
            stou16(op.add(1), x as u16);
            op = op.add(3);
        } else if x < (1 << 28) as u64 {
            stou32(op, bswap32((x | 0xe0000000) as u32));
            op = op.add(4);
        } else if x < (1u64 << 35) {
            *op = ((x >> 32) | 0xf0) as u8;
            stou32(op.add(1), x as u32);
            op = op.add(5);
        } else if x < (1u64 << 42) {
            stou16(op, bswap16((x >> 32 | 0xf800) as u16));
            stou32(op.add(2), x as u32);
            op = op.add(6);
        } else if x < (1u64 << 49) {
            *op = ((x >> 48) | 0xfc) as u8;
            stou16(op.add(1), (x >> 32) as u16);
            stou32(op.add(3), x as u32);
            op = op.add(7);
        } else if x < (1u64 << 56) {
            stou64(op, bswap64(x | 0xfe00000000000000u64));
            op = op.add(8);
        } else {
            *op = 0xff;
            stou64(op.add(1), x);
            op = op.add(9);
        }
    }
    let raw_len = n as usize * core::mem::size_of::<u64>();
    if op.offset_from(out) as usize > raw_len {
        *out = (VB_MAX + 1) as u8;
        std::ptr::copy_nonoverlapping(inp.cast::<u8>(), out.add(1), raw_len);
        out.add(1 + raw_len)
    } else {
        op
    }
}

#[inline]
pub unsafe fn vbdec32(inp: *const u8, n: u32, out: *mut u32) -> *mut u8 {
    vbdec32_simple(inp, n, out)
}

#[inline]
pub unsafe fn vbdec64(inp: *const u8, n: u32, out: *mut u64) -> *mut u8 {
    vbdec64_simple(inp, n, out)
}

/// Decode `n` values encoded by [`vbenc16`].
///
/// # Safety
/// `inp` must contain a complete encoding. `out` must hold `n` aligned values,
/// and the input and output regions must not overlap.
#[inline]
pub unsafe fn vbdec16_simple(inp: *const u8, n: u32, out: *mut u16) -> *mut u8 {
    if n == 0 {
        return inp.cast_mut();
    }

    if *inp == (VB_MAX + 1) as u8 {
        let raw_len = n as usize * core::mem::size_of::<u16>();
        std::ptr::copy_nonoverlapping(inp.add(1), out.cast::<u8>(), raw_len);
        return inp.add(1 + raw_len).cast_mut();
    }

    let mut ip = inp;
    macro_rules! decode_one {
        ($index:expr) => {{
            let b0 = *ip as u32;
            let x = if b0 < VB_OFS1 {
                ip = ip.add(1);
                b0
            } else if b0 < VB_BA2 {
                let value = ((b0 << 8) + *ip.add(1) as u32)
                    .wrapping_add(VB_OFS1.wrapping_sub(VB_OFS1 << 8));
                ip = ip.add(2);
                value
            } else {
                let value = ctou16(ip.add(1)) as u32 + ((b0 - VB_BA2) << 16) + VB_OFS2;
                ip = ip.add(3);
                value
            };
            *out.add($index) = x as u16;
        }};
    }

    // Match the reference decoder's eight-way straight-line group. Exception
    // payloads are short and branchy, so relying on a runtime-count loop here
    // leaves a measurable loop-carried branch cost in VByte-heavy OM chunks.
    let full = n as usize & !7;
    for i in (0..full).step_by(8) {
        decode_one!(i);
        decode_one!(i + 1);
        decode_one!(i + 2);
        decode_one!(i + 3);
        decode_one!(i + 4);
        decode_one!(i + 5);
        decode_one!(i + 6);
        decode_one!(i + 7);
    }
    for i in full..n as usize {
        decode_one!(i);
    }
    ip.cast_mut()
}

/// Decode `n` values encoded by `vbenc32` into `out`. Returns pointer past last consumed byte.
pub unsafe fn vbdec32_simple(inp: *const u8, n: u32, out: *mut u32) -> *mut u8 {
    if n > 0 && *inp == (VB_MAX + 1) as u8 {
        let raw_len = n as usize * core::mem::size_of::<u32>();
        std::ptr::copy_nonoverlapping(inp.add(1), out.cast::<u8>(), raw_len);
        return inp.add(1 + raw_len).cast_mut();
    }

    let mut ip = inp;
    for i in 0..n as usize {
        let b0 = *ip as u32;
        if b0 < VB_OFS1 {
            *out.add(i) = b0;
            ip = ip.add(1);
        } else if b0 < VB_BA2 {
            // 2-byte case: big-endian u16 stored; top byte has VB_OFS1 marker.
            let raw = bswap16(ctou16(ip)) as u32;
            *out.add(i) = VB_OFS1 + (raw & ((1 << (8 + VB_B2)) - 1));
            ip = ip.add(2);
        } else if b0 < VB_BA3 {
            // 3-byte case.
            let hi = (b0 - VB_BA2) << 16;
            let lo = ctou16(ip.add(1)) as u32;
            *out.add(i) = VB_OFS2 + hi + lo;
            ip = ip.add(3);
        } else {
            // Variable-length case: first byte encodes byte count.
            let nbytes = (b0 - VB_BA3 + 3) as usize;
            let mut x = 0u32;
            for j in 0..nbytes {
                x |= (*ip.add(1 + j) as u32) << (j * 8);
            }
            *out.add(i) = x;
            ip = ip.add(1 + nbytes);
        }
    }
    ip as *mut u8
}

/// Decode `n` values encoded by `vbenc64` into `out`. Returns pointer past last consumed byte.
pub unsafe fn vbdec64_simple(inp: *const u8, n: u32, out: *mut u64) -> *mut u8 {
    if n > 0 && *inp == (VB_MAX + 1) as u8 {
        let raw_len = n as usize * core::mem::size_of::<u64>();
        std::ptr::copy_nonoverlapping(inp.add(1), out.cast::<u8>(), raw_len);
        return inp.add(1 + raw_len).cast_mut();
    }

    let mut ip = inp;
    for i in 0..n as usize {
        let b0 = *ip as u64;
        let x: u64;
        if b0 < (1 << 7) {
            x = b0;
            ip = ip.add(1);
        } else if b0 < (1 << 6 | 1 << 7) {
            // 0x80..0xbf: 2-byte LEB-style
            let raw = bswap16(ctou16(ip)) as u64;
            x = raw & 0x3fff;
            ip = ip.add(2);
        } else if b0 & 0xe0 == 0xc0 {
            // 3 bytes
            let hi = (b0 & 0x1f) << 16;
            let lo = ctou16(ip.add(1)) as u64;
            x = hi + lo;
            ip = ip.add(3);
        } else if b0 & 0xf0 == 0xe0 {
            // 4 bytes
            let raw = bswap32(ctou32(ip)) as u64;
            x = raw & 0x0fff_ffff;
            ip = ip.add(4);
        } else if b0 & 0xf8 == 0xf0 {
            // 5 bytes
            let hi = (b0 & 0x07) << 32;
            let lo = ctou32(ip.add(1)) as u64;
            x = hi + lo;
            ip = ip.add(5);
        } else if b0 & 0xfc == 0xf8 {
            // 6 bytes
            let raw = bswap16(ctou16(ip)) as u64;
            let hi = (raw & 0x07ff) << 32;
            let lo = ctou32(ip.add(2)) as u64;
            x = hi + lo;
            ip = ip.add(6);
        } else if b0 & 0xfe == 0xfc {
            // 7 bytes
            let hi = (b0 & 0x03) << 48;
            let mid = ctou16(ip.add(1)) as u64;
            let lo = ctou32(ip.add(3)) as u64;
            x = hi + (mid << 32) + lo;
            ip = ip.add(7);
        } else if b0 == 0xfe {
            // 8 bytes
            let raw = bswap64(ctou64(ip));
            x = raw & 0x00ff_ffff_ffff_ffff;
            ip = ip.add(8);
        } else {
            // 0xff: 9 bytes, full u64
            x = ctou64(ip.add(1));
            ip = ip.add(9);
        }
        *out.add(i) = x;
    }
    ip as *mut u8
}
#[cfg(test)]
mod tests {
    use super::*;

    const CANARY: u8 = 0xa5;

    fn encode16_with_canaries(data: &[u16]) -> Vec<u8> {
        let mut guarded = vec![CANARY; 2 + data.len() * 3 + 2];
        let start = unsafe { guarded.as_mut_ptr().add(2) };
        let end = unsafe { vbenc16(data.as_ptr(), data.len() as u32, start) };
        let written = unsafe { end.offset_from(start) as usize };
        assert_eq!(&guarded[..2], &[CANARY; 2]);
        // C first writes a speculative stream before replacing expansion with raw data.
        assert_eq!(&guarded[2 + data.len() * 3..], &[CANARY; 2]);
        guarded[2..2 + written].to_vec()
    }

    #[test]
    fn test_vb16_wire_boundaries_and_cursor() {
        let data = [0, 176, 177, 16_560, 16_561, u16::MAX];
        let encoded = encode16_with_canaries(&data);
        assert_eq!(
            encoded,
            [0x00, 0xb0, 0xb1, 0x00, 0xf0, 0xff, 0xf1, 0x00, 0x00, 0xf1, 0x4e, 0xbf,]
        );

        let mut decoded = [0xdead_u16; 8];
        let end = unsafe {
            vbdec16_simple(
                encoded.as_ptr(),
                data.len() as u32,
                decoded.as_mut_ptr().add(1),
            )
        };
        assert_eq!(
            unsafe { end.offset_from(encoded.as_ptr()) as usize },
            encoded.len()
        );
        assert_eq!(&decoded[1..1 + data.len()], &data);
        assert_eq!((decoded[0], decoded[7]), (0xdead, 0xdead));
    }

    #[test]
    fn test_vb16_raw_fallback_and_canaries() {
        let data = [u16::MAX; 8];
        let encoded = encode16_with_canaries(&data);
        assert_eq!(encoded.len(), 1 + data.len() * 2);
        assert_eq!(encoded[0], 0xff);
        assert_eq!(&encoded[1..], unsafe {
            core::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 2)
        });

        let mut decoded = [0xbeef_u16; 10];
        let end = unsafe {
            vbdec16_simple(
                encoded.as_ptr(),
                data.len() as u32,
                decoded.as_mut_ptr().add(1),
            )
        };
        assert_eq!(
            unsafe { end.offset_from(encoded.as_ptr()) as usize },
            encoded.len()
        );
        assert_eq!(&decoded[1..9], &data);
        assert_eq!((decoded[0], decoded[9]), (0xbeef, 0xbeef));
    }

    #[test]
    fn test_vb32_raw_fallback_round_trip() {
        let data = [u32::MAX];
        let mut encoded = [0xa5_u8; 8];
        let end = unsafe { vbenc32(data.as_ptr(), 1, encoded.as_mut_ptr().add(1)) };
        assert_eq!(unsafe { end.offset_from(encoded.as_ptr().add(1)) }, 5);
        assert_eq!(encoded[1], 0xff);
        assert_eq!(&encoded[2..6], &u32::MAX.to_ne_bytes());
        assert_eq!((encoded[0], encoded[6]), (0xa5, 0xa5));

        let mut decoded = [0xbeef_u32; 3];
        let end = unsafe { vbdec32(encoded.as_ptr().add(1), 1, decoded.as_mut_ptr().add(1)) };
        assert_eq!(unsafe { end.offset_from(encoded.as_ptr().add(1)) }, 5);
        assert_eq!(decoded, [0xbeef, u32::MAX, 0xbeef]);
    }

    #[test]
    fn test_vb64_raw_fallback_round_trip() {
        let data = [u64::MAX];
        let mut encoded = [0xa5_u8; 12];
        let end = unsafe { vbenc64(data.as_ptr(), 1, encoded.as_mut_ptr().add(1)) };
        assert_eq!(unsafe { end.offset_from(encoded.as_ptr().add(1)) }, 9);
        assert_eq!(encoded[1], 0xff);
        assert_eq!(&encoded[2..10], &u64::MAX.to_ne_bytes());
        assert_eq!((encoded[0], encoded[10]), (0xa5, 0xa5));

        let mut decoded = [0xbeef_u64; 3];
        let end = unsafe { vbdec64(encoded.as_ptr().add(1), 1, decoded.as_mut_ptr().add(1)) };
        assert_eq!(unsafe { end.offset_from(encoded.as_ptr().add(1)) }, 9);
        assert_eq!(decoded, [0xbeef, u64::MAX, 0xbeef]);
    }

    // --- vblen: expected byte lengths per value ---

    #[test]
    fn test_vblen32_small() {
        // Values that fit in 1 byte (< VB_OFS1)
        assert_eq!(vblen32(0), 1);
        assert_eq!(vblen32(1), 1);
    }

    #[test]
    fn test_vblen32_large() {
        // Very large values must need more than 1 byte
        assert!(vblen32(u32::MAX) > 1);
    }

    #[test]
    fn test_vblen64_small() {
        assert_eq!(vblen64(0), 1);
        assert_eq!(vblen64(1), 1);
    }

    #[test]
    fn test_vblen64_large() {
        assert!(vblen64(u64::MAX) > 1);
    }

    // --- vbenc output length matches vblen sum ---

    #[test]
    fn test_vbenc32_length_matches_vblen() {
        let data: Vec<u32> = vec![0, 1, 100, 10_000, 1_000_000, u32::MAX];
        let expected_len: u32 = data.iter().map(|&x| vblen32(x)).sum();
        let mut buf = vec![0u8; 256];
        let end = unsafe { vbenc32(data.as_ptr(), data.len() as u32, buf.as_mut_ptr()) };
        let written = unsafe { end.offset_from(buf.as_ptr()) } as u32;
        assert_eq!(
            written, expected_len,
            "vbenc32 wrote {written} bytes but vblen sum was {expected_len}"
        );
    }

    #[test]
    fn test_vbenc64_length_matches_vblen() {
        let data: Vec<u64> = vec![0, 1, 100, 10_000, 1_000_000, u64::MAX, u64::MAX - 1];
        let expected_len: u32 = data.iter().map(|&x| vblen64(x)).sum();
        let mut buf = vec![0u8; 256];
        let end = unsafe { vbenc64(data.as_ptr(), data.len() as u32, buf.as_mut_ptr()) };
        let written = unsafe { end.offset_from(buf.as_ptr()) } as u32;
        assert_eq!(
            written, expected_len,
            "vbenc64 wrote {written} bytes but vblen sum was {expected_len}"
        );
    }

    #[test]
    fn test_vblen64_boundaries() {
        assert_eq!(vblen64(0), 1);
        assert_eq!(vblen64((1 << 7) - 1), 1);
        assert_eq!(vblen64(1 << 7), 2);
        assert_eq!(vblen64((1 << 14) - 1), 2);
        assert_eq!(vblen64(1 << 14), 3);
        assert_eq!(vblen64(u64::MAX), 9);
    }

    #[test]
    fn test_vbenc64_large_values_deterministic() {
        let data: Vec<u64> = vec![0, 1, 100, 10_000, 1_000_000_000, u64::MAX];
        let mut buf1 = vec![0u8; 256];
        let mut buf2 = vec![0u8; 256];
        let end1 = unsafe { vbenc64(data.as_ptr(), data.len() as u32, buf1.as_mut_ptr()) };
        let end2 = unsafe { vbenc64(data.as_ptr(), data.len() as u32, buf2.as_mut_ptr()) };
        let len1 = unsafe { end1.offset_from(buf1.as_ptr()) };
        let len2 = unsafe { end2.offset_from(buf2.as_ptr()) };
        assert!(len1 > 0);
        assert_eq!(len1, len2);
        assert_eq!(&buf1[..len1 as usize], &buf2[..len2 as usize]);
    }

    // --- vbenc32 output is deterministic (same input → same bytes) ---

    #[test]
    fn test_vbenc32_deterministic() {
        let data: Vec<u32> = vec![0, 42, 1000];
        let mut buf1 = vec![0u8; 64];
        let mut buf2 = vec![0u8; 64];
        unsafe {
            vbenc32(data.as_ptr(), data.len() as u32, buf1.as_mut_ptr());
            vbenc32(data.as_ptr(), data.len() as u32, buf2.as_mut_ptr());
        }
        assert_eq!(buf1, buf2);
    }
}
