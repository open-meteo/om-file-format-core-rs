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
    if x < VB_OFS1 { 1 }
    else if x < VB_OFS2 { 2 }
    else if x < VB_OFS3 { 3 }
    else { bsr32(x).div_ceil(8) + 1 }
}

#[inline]
pub fn vblen64(x: u64) -> u32 {
    if x < (1 << 7) { 1 }
    else if x < (1 << 14) { 2 }
    else if x < (1 << 21) { 3 }
    else if x < (1 << 28) { 4 }
    else if x < (1u64 << 35) { 5 }
    else if x < (1u64 << 42) { 6 }
    else if x < (1u64 << 49) { 7 }
    else if x < (1u64 << 56) { 8 }
    else { 9 }
}

pub unsafe fn vbenc32(inp: *const u32, n: u32, out: *mut u8) -> *mut u8 {
    let mut op = out;
    for i in 0..n as usize {
        let x = *inp.add(i);
        if x < VB_OFS1 {
            *op = x as u8; op = op.add(1);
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
    op
}

pub unsafe fn vbenc64(inp: *const u64, n: u32, out: *mut u8) -> *mut u8 {
    let mut op = out;
    for i in 0..n as usize {
        let x = *inp.add(i);
        if x < (1 << 7) as u64 {
            *op = x as u8; op = op.add(1);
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
    op
}

pub unsafe fn vbdec32(_inp: *const u8, _n: u32, _out: *mut u32) -> *mut u8 {
    unimplemented!("vbdec32")
}

pub unsafe fn vbdec64(_inp: *const u8, _n: u32, _out: *mut u64) -> *mut u8 {
    unimplemented!("vbdec64")
}

/// Decode `n` values encoded by `vbenc32` into `out`. Returns pointer past last consumed byte.
pub unsafe fn vbdec32_simple(inp: *const u8, n: u32, out: *mut u32) -> *mut u8 {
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
        assert_eq!(written, expected_len,
            "vbenc32 wrote {written} bytes but vblen sum was {expected_len}");
    }

    #[test]
    fn test_vbenc64_length_matches_vblen() {
        let data: Vec<u64> = vec![0, 1, 100, 10_000, 1_000_000, u64::MAX, u64::MAX - 1];
        let expected_len: u32 = data.iter().map(|&x| vblen64(x)).sum();
        let mut buf = vec![0u8; 256];
        let end = unsafe { vbenc64(data.as_ptr(), data.len() as u32, buf.as_mut_ptr()) };
        let written = unsafe { end.offset_from(buf.as_ptr()) } as u32;
        assert_eq!(written, expected_len,
            "vbenc64 wrote {written} bytes but vblen sum was {expected_len}");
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
