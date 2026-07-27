//! Bit-packing module: packs/unpacks `n` unsigned integers using exactly `b` bits each.
//!
//! Two layouts are provided:
//! - `bitpack32` / `bitunpack32` (horizontal): 32-element blocks, `b*4` bytes each.
//!   Uses native const-generic scalar kernels.
//! - `bitpack128v32` / `bitunpack128v32` (vertical 4-lane): 128-element blocks, `b*16` bytes.
//!   Uses native four-lane SIMD kernels with a portable scalar fallback.
//!
//! The horizontal and vertical layouts are deliberately separate and both
//! match the original C `bitpack_.h` wire format.
//!
//! # Unsafe kernel contract
//!
//! Raw entry points in this module are conformance and benchmark kernels, not
//! application API. Unless a function states a narrower contract, input and
//! output must be non-null, naturally aligned for their element types, valid for
//! the exact count and bit width, initialized where read, and non-overlapping.
//! Bit widths must be in the range supported by the named layout. Returned
//! cursors advance by the meaningful packed byte count. Runtime-dispatched
//! wrappers establish every CPU feature required by an architecture kernel.

mod horizontal;
#[cfg(target_arch = "x86_64")]
mod horizontal_x86;
pub mod scalar;
pub mod unpack16;
pub mod vertical16;
pub mod vertical32;

pub use vertical16::{bitpack128v16, bitunpack128v16};
pub use vertical32::{bitpack128v32, bitunpack128v32};

/// Pack `n` u32 values from `inp` into `out` using `b` bits each.
/// Returns pointer past the last written byte.
///
/// # Safety
/// - `inp` must be valid for `n` u32 reads.
/// - `out` must have capacity for at least `ceil(n * b / 8)` bytes (rounded up to 4).
#[inline]
pub unsafe fn bitpack32(inp: *const u32, n: usize, out: *mut u8, b: u32) -> *mut u8 {
    if b == 0 {
        return out;
    }
    if b == 32 {
        #[cfg(target_arch = "x86_64")]
        if crate::cpu::avx512f() {
            let input = core::slice::from_raw_parts(inp, n);
            let output = core::slice::from_raw_parts_mut(out, n * 4);
            horizontal_x86::copy_u32_stream_avx512(input, output);
            return out.add(n * 4);
        }
        core::ptr::copy_nonoverlapping(inp.cast(), out, n * 4);
        return out.add(n * 4);
    }
    scalar::bitpack32(inp, n, out, b)
}

/// Unpack `n` u32 values from `inp` into `out` using `b` bits each.
/// Returns pointer past the last consumed input byte.
///
/// # Safety
/// - `inp` must be valid for `ceil(n * b / 8)` byte reads.
/// - `out` must have capacity for `n` u32 writes.
#[inline]
pub unsafe fn bitunpack32(inp: *const u8, n: usize, out: *mut u32, b: u32) -> *const u8 {
    scalar::bitunpack32(inp, n, out, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(b: u32, n: usize) {
        let mask = if b == 32 { u32::MAX } else { (1u32 << b) - 1 };
        let input: Vec<u32> = (0..n)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & mask)
            .collect();
        let buf_bytes = (n * b as usize + 7) / 8 + 64;
        let mut compressed = vec![0u8; buf_bytes + 64];
        let mut recovered = vec![0u32; n + 32];

        unsafe {
            let end = bitpack32(input.as_ptr(), n, compressed.as_mut_ptr(), b);
            let written = (end as usize) - (compressed.as_ptr() as usize);
            assert!(
                written <= buf_bytes,
                "b={b} n={n}: wrote {written} > {buf_bytes}"
            );

            bitunpack32(compressed.as_ptr(), n, recovered.as_mut_ptr(), b);
        }

        assert_eq!(
            &recovered[..n],
            &input[..],
            "b={b} n={n}: round-trip mismatch"
        );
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
            assert_eq!(
                written,
                b as usize * 4,
                "b={b}: expected {} bytes, got {written}",
                b * 4
            );
        }
    }

    #[test]
    fn test_b1_layout() {
        let input: Vec<u32> = (0..32u32).map(|i| i & 1).collect();
        let mut out = vec![0u8; 16];
        unsafe {
            bitpack32(input.as_ptr(), 32, out.as_mut_ptr(), 1);
        }
        let word0 = u32::from_le_bytes(out[0..4].try_into().unwrap());
        assert_eq!(word0, 0xAAAAAAAA, "b=1 layout wrong: got {:#010x}", word0);
    }

    #[test]
    fn test_b2_layout() {
        let input: Vec<u32> = (0..32u32).map(|i| i % 4).collect();
        let mut out = vec![0u8; 32];
        unsafe {
            bitpack32(input.as_ptr(), 32, out.as_mut_ptr(), 2);
        }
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
            let input: Vec<u32> = (0..128)
                .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & mask)
                .collect();
            let mut compressed = vec![0u8; b as usize * 16 + 16];
            let mut recovered = vec![0u32; 128];

            unsafe {
                let end = bitpack128v32(input.as_ptr(), compressed.as_mut_ptr(), b);
                let written = (end as usize) - (compressed.as_ptr() as usize);
                assert_eq!(
                    written,
                    b as usize * 16,
                    "b={b}: 128v expected {} bytes, got {written}",
                    b * 16
                );

                bitunpack128v32(compressed.as_ptr(), recovered.as_mut_ptr(), b);
            }

            assert_eq!(
                &recovered[..],
                &input[..],
                "b={b}: 128v round-trip mismatch"
            );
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
            let input: Vec<u32> = (0..n)
                .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & mask)
                .collect();
            let buf_bytes = (n * b as usize + 7) / 8 + 64;

            let mut bp_out = vec![0u8; buf_bytes];
            let mut scalar_out = vec![0u8; buf_bytes];

            unsafe {
                let bp_end = bitpack32(input.as_ptr(), n, bp_out.as_mut_ptr(), b);
                let bp_len = (bp_end as usize) - (bp_out.as_ptr() as usize);
                let scalar_end = scalar::bitpack32(input.as_ptr(), n, scalar_out.as_mut_ptr(), b);
                let scalar_len = (scalar_end as usize) - (scalar_out.as_ptr() as usize);

                assert_eq!(
                    bp_len, scalar_len,
                    "b={b}: public vs scalar length mismatch"
                );
                assert_eq!(
                    &bp_out[..bp_len],
                    &scalar_out[..scalar_len],
                    "b={b}: public vs scalar byte mismatch"
                );
            }
        }
    }
}
