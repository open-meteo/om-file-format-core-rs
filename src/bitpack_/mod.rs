//! Bit-packing module: packs/unpacks `n` unsigned integers using exactly `b` bits each.
//!
//! Two layouts are provided:
//! - `bitpack32` / `bitunpack32` (horizontal): 32-element blocks, `b*4` bytes each.
//!   Uses `bitpacking::BitPacker1x` (scalar, sequential bitpacking).
//! - `bitpack128v32` / `bitunpack128v32` (vertical 4-lane): 128-element blocks, `b*16` bytes.
//!   Uses `bitpacking::BitPacker4x` (SIMD via SSE3/AVX2, runtime dispatch).
//!
//! Only the vertical 128v layout is SIMD-accelerated (via `BitPacker4x`).
//! The horizontal path uses scalar packing, matching the original C `bitpack_.h` layout.
//! For partial trailing blocks (<32 elements), compress zero-pads to 32 and uses `BitPacker1x`.

pub mod scalar;
pub mod unpack16;

use core::slice;
use bitpacking::{BitPacker, BitPacker1x, BitPacker4x};

/// Pack `n` u32 values from `inp` into `out` using `b` bits each.
/// Returns pointer past the last written byte.
///
/// # Safety
/// - `inp` must be valid for `n` u32 reads.
/// - `out` must have capacity for at least `ceil(n * b / 8)` bytes (rounded up to 4).
#[inline]
pub unsafe fn bitpack32(inp: *const u32, n: usize, out: *mut u8, b: u32) -> *mut u8 {
    if b == 0 || n == 0 {
        return out;
    }
    if b == 32 {
        core::ptr::copy_nonoverlapping(inp as *const u8, out, n * 4);
        return out.add(n * 4);
    }

    let bp = BitPacker1x::new();
    let full_blocks = n / 32;
    let remainder = n % 32;
    let mut op = out;

    for block in 0..full_blocks {
        let inp_slice = slice::from_raw_parts(inp.add(block * 32), 32);
        let out_slice = slice::from_raw_parts_mut(op, b as usize * 4);
        bp.compress(inp_slice, out_slice, b as u8);
        op = op.add(b as usize * 4);
    }

if remainder > 0 {
        let mut tmp = [0u32; 32];
        core::ptr::copy_nonoverlapping(inp.add(full_blocks * 32), tmp.as_mut_ptr(), remainder);
        let mut tmp_out = [0u8; 128];
        bp.compress(&tmp, &mut tmp_out, b as u8);
        let bits_used = remainder * b as usize;
        let bytes_needed = bits_used.div_ceil(8);
        core::ptr::copy_nonoverlapping(tmp_out.as_ptr(), op, bytes_needed);
        op = op.add(bytes_needed);
    }

    op
}

/// Unpack `n` u32 values from `inp` into `out` using `b` bits each.
/// Returns pointer past the last consumed input byte.
///
/// # Safety
/// - `inp` must be valid for `ceil(n * b / 8)` byte reads.
/// - `out` must have capacity for `n` u32 writes.
#[inline]
pub unsafe fn bitunpack32(inp: *const u8, n: usize, out: *mut u32, b: u32) -> *const u8 {
    if b == 0 {
        for j in 0..n {
            out.add(j).write_unaligned(0);
        }
        return inp;
    }
    if b == 32 {
        core::ptr::copy_nonoverlapping(inp, out as *mut u8, n * 4);
        return inp.add(n * 4);
    }

    let bp = BitPacker1x::new();
    let full_blocks = n / 32;
    let remainder = n % 32;
    let mut ip = inp;

    for block in 0..full_blocks {
        let inp_slice = slice::from_raw_parts(ip, b as usize * 4);
        let out_slice = slice::from_raw_parts_mut(out.add(block * 32), 32);
        bp.decompress(inp_slice, out_slice, b as u8);
        ip = ip.add(b as usize * 4);
    }

    if remainder > 0 {
        ip = scalar::bitunpack32(ip, remainder, out.add(full_blocks * 32), b);
    }

    ip
}

/// Pack exactly 128 u32 values from `inp` into `out` using `b` bits each,
/// using the vertical 4-lane layout (matches C `BITPACK128V32`).
/// Returns pointer past the last written byte (`out + b*16`).
///
/// # Safety
/// `inp` must be valid for 128 u32 reads; `out` must have capacity for `b*16` bytes.
#[inline]
pub unsafe fn bitpack128v32(inp: *const u32, out: *mut u8, b: u32) -> *mut u8 {
    if b == 0 {
        return out;
    }
    if b == 32 {
        core::ptr::copy_nonoverlapping(inp as *const u8, out, 128 * 4);
        return out.add(128 * 4);
    }

    let bp = BitPacker4x::new();
    let inp_slice = slice::from_raw_parts(inp, 128);
    let out_slice = slice::from_raw_parts_mut(out, b as usize * 16);
    bp.compress(inp_slice, out_slice, b as u8);
    out.add(b as usize * 16)
}

/// Unpack exactly 128 u32 values from `inp` into `out` using `b` bits each,
/// vertical 4-lane layout (matches C `BITUNPACK128V32`).
/// Returns pointer past the last consumed input byte (`inp + b*16`).
///
/// # Safety
/// `inp` must be valid for `b*16` byte reads; `out` must have capacity for 128 u32 writes.
#[inline]
pub unsafe fn bitunpack128v32(inp: *const u8, out: *mut u32, b: u32) -> *const u8 {
    if b == 0 {
        for j in 0..128 {
            out.add(j).write_unaligned(0);
        }
        return inp;
    }
    if b == 32 {
        core::ptr::copy_nonoverlapping(inp, out as *mut u8, 128 * 4);
        return inp.add(128 * 4);
    }

    let bp = BitPacker4x::new();
    let inp_slice = slice::from_raw_parts(inp, b as usize * 16);
    let out_slice = slice::from_raw_parts_mut(out, 128);
    bp.decompress(inp_slice, out_slice, b as u8);
    inp.add(b as usize * 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(b: u32, n: usize) {
        let mask = if b == 32 { u32::MAX } else { (1u32 << b) - 1 };
        let input: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(0x9e3779b9) & mask).collect();
        let buf_bytes = (n * b as usize + 7) / 8 + 64;
        let mut compressed = vec![0u8; buf_bytes + 64];
        let mut recovered = vec![0u32; n + 32];

        unsafe {
            let end = bitpack32(input.as_ptr(), n, compressed.as_mut_ptr(), b);
            let written = (end as usize) - (compressed.as_ptr() as usize);
            assert!(written <= buf_bytes, "b={b} n={n}: wrote {written} > {buf_bytes}");

            bitunpack32(compressed.as_ptr(), n, recovered.as_mut_ptr(), b);
        }

        assert_eq!(&recovered[..n], &input[..], "b={b} n={n}: round-trip mismatch");
    }

    #[test]
    fn test_roundtrip_all_widths_n32() {
        for b in 0..=32u32 {
            roundtrip(b, 32);
        }
    }

    #[test]
    fn test_roundtrip_all_widths_partial() {
        for b in 1..=32u32 {
            for n in [1, 7, 15, 17, 31] {
                roundtrip(b, n);
            }
        }
    }

    #[test]
    fn test_roundtrip_large() {
        for b in [1u32, 4, 8, 12, 16, 20, 24, 28, 32] {
            roundtrip(b, 256);
            roundtrip(b, 255);
        }
    }

    #[test]
    fn test_output_size_full_blocks() {
        for b in 1..=32u32 {
            let n = 32usize;
            let mut out = vec![0u8; b as usize * 4 + 16];
            let end = unsafe { bitpack32(vec![0u32; n].as_ptr(), n, out.as_mut_ptr(), b) };
            let written = (end as usize) - (out.as_ptr() as usize);
            assert_eq!(written, b as usize * 4, "b={b}: expected {} bytes, got {written}", b * 4);
        }
    }

    #[test]
    fn test_b1_layout() {
        let input: Vec<u32> = (0..32u32).map(|i| i & 1).collect();
        let mut out = vec![0u8; 16];
        unsafe { bitpack32(input.as_ptr(), 32, out.as_mut_ptr(), 1); }
        let word0 = u32::from_le_bytes(out[0..4].try_into().unwrap());
        assert_eq!(word0, 0xAAAAAAAA, "b=1 layout wrong: got {:#010x}", word0);
    }

    #[test]
    fn test_b2_layout() {
        let input: Vec<u32> = (0..32u32).map(|i| i % 4).collect();
        let mut out = vec![0u8; 32];
        unsafe { bitpack32(input.as_ptr(), 32, out.as_mut_ptr(), 2); }
        let word0 = u32::from_le_bytes(out[0..4].try_into().unwrap());
        let expected: u32 = 0b11_10_01_00_11_10_01_00_11_10_01_00_11_10_01_00u32;
        assert_eq!(word0, expected, "b=2 layout[0] wrong: {:#034b}", word0);
        let word1 = u32::from_le_bytes(out[4..8].try_into().unwrap());
        assert_eq!(word1, expected, "b=2 layout[1] wrong: {:#034b}", word1);
    }

    #[test]
    fn test_128v_roundtrip() {
        for b in 1..=32u32 {
            let mask = if b == 32 { u32::MAX } else { (1u32 << b) - 1 };
            let input: Vec<u32> = (0..128).map(|i| (i as u32).wrapping_mul(0x9e3779b9) & mask).collect();
            let mut compressed = vec![0u8; b as usize * 16 + 16];
            let mut recovered = vec![0u32; 128];

            unsafe {
                let end = bitpack128v32(input.as_ptr(), compressed.as_mut_ptr(), b);
                let written = (end as usize) - (compressed.as_ptr() as usize);
                assert_eq!(written, b as usize * 16, "b={b}: 128v expected {} bytes, got {written}", b * 16);

                bitunpack128v32(compressed.as_ptr(), recovered.as_mut_ptr(), b);
            }

            assert_eq!(&recovered[..], &input[..], "b={b}: 128v round-trip mismatch");
        }
    }

    #[test]
    fn test_exact_size_horizontal_buffers() {
        for b in 1..32u32 {
            let mask = (1u32 << b) - 1;
            let input: Vec<u32> = (0..32)
                .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & mask)
                .collect();
            let mut compressed = vec![0u8; b as usize * 4];
            let mut recovered = vec![0u32; 32];

            unsafe {
                let end = bitpack32(input.as_ptr(), 32, compressed.as_mut_ptr(), b);
                assert_eq!(end, compressed.as_mut_ptr().add(compressed.len()));
                let end = bitunpack32(compressed.as_ptr(), 32, recovered.as_mut_ptr(), b);
                assert_eq!(end, compressed.as_ptr().add(compressed.len()));
            }
            assert_eq!(recovered, input, "b={b}");
        }
    }

    #[test]
    fn test_exact_size_vertical_buffers() {
        for b in 1..32u32 {
            let mask = (1u32 << b) - 1;
            let input: Vec<u32> = (0..128)
                .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & mask)
                .collect();
            let mut compressed = vec![0u8; b as usize * 16];
            let mut recovered = vec![0u32; 128];

            unsafe {
                let end = bitpack128v32(input.as_ptr(), compressed.as_mut_ptr(), b);
                assert_eq!(end, compressed.as_mut_ptr().add(compressed.len()));
                let end = bitunpack128v32(compressed.as_ptr(), recovered.as_mut_ptr(), b);
                assert_eq!(end, compressed.as_ptr().add(compressed.len()));
            }
            assert_eq!(recovered, input, "b={b}");
        }
    }

    #[test]
    fn test_scalar_compat() {
        for b in 1..=32u32 {
            let mask = if b == 32 { u32::MAX } else { (1u32 << b) - 1 };
            let n = 256;
            let input: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(0x9e3779b9) & mask).collect();
            let buf_bytes = (n * b as usize + 7) / 8 + 64;

            let mut bp_out = vec![0u8; buf_bytes];
            let mut scalar_out = vec![0u8; buf_bytes];

            unsafe {
                let bp_end = bitpack32(input.as_ptr(), n, bp_out.as_mut_ptr(), b);
                let bp_len = (bp_end as usize) - (bp_out.as_ptr() as usize);
                let scalar_end = scalar::bitpack32(input.as_ptr(), n, scalar_out.as_mut_ptr(), b);
                let scalar_len = (scalar_end as usize) - (scalar_out.as_ptr() as usize);

                assert_eq!(bp_len, scalar_len, "b={b}: bitpacking vs scalar length mismatch");
                assert_eq!(&bp_out[..bp_len], &scalar_out[..scalar_len], "b={b}: bitpacking vs scalar byte mismatch");
            }
        }
    }
}
