//! Scalar (portable) horizontal bit-packing for TurboPFor.

/// Pack 32 elements from `inp` into `NBITS*4` bytes at `out`.
///
/// # Safety
/// `out` must be writable for at least `NBITS * 4` bytes and `inp` must be
/// readable for 32 values.
#[inline(always)]
pub unsafe fn pack32<const NBITS: u32>(inp: *const u32, out: *mut u32) {
    super::horizontal::pack::<NBITS>(inp, out)
}

/// Unpack 32 elements from NBITS*4 bytes at inp into out.
///
/// # Safety
/// out must be writable for 32 values and inp must be readable for at
/// least NBITS * 4 bytes.
#[inline(always)]
pub unsafe fn unpack32<const NBITS: u32>(inp: *const u32, out: *mut u32) {
    super::horizontal::unpack::<NBITS>(inp, out)
}

/// High-level: pack `n` values from `inp` into `out` using `b` bits each.
/// Processes 32 elements at a time (C-format blocks). Handles partial trailing block.
/// Returns pointer past the last written output byte.
///
/// # Safety
/// `inp` must be valid for `n` u32 reads; `out` must have capacity for `ceil(n*b/8)` bytes.
pub unsafe fn bitpack32(inp: *const u32, n: usize, out: *mut u8, b: u32) -> *mut u8 {
    debug_assert!(b <= 32);
    if b == 32 {
        core::ptr::copy_nonoverlapping(inp.cast::<u8>(), out, n * 4);
        return out.add(n * 4);
    }
    if b == 16 {
        let input = core::slice::from_raw_parts(inp, n);
        let output = core::slice::from_raw_parts_mut(out.cast::<[u8; 2]>(), n);
        for (value, packed) in input.iter().zip(output) {
            *packed = (*value as u16).to_le_bytes();
        }
        return out.add(n * 2);
    }
    if b == 8 {
        let input = core::slice::from_raw_parts(inp, n);
        let output = core::slice::from_raw_parts_mut(out, n);
        for (value, packed) in input.iter().zip(output) {
            *packed = *value as u8;
        }
        return out.add(n);
    }
    let inp_words = inp;
    let mut out_words = out as *mut u32;
    let full_blocks = n / 32;
    let remainder = n % 32;

    // Dispatch to the monomorphized const-generic version for each b
    macro_rules! dispatch {
        ($b:expr) => {{
            let block_bytes = $b as usize * 4;
            let full_input = core::slice::from_raw_parts(inp_words, full_blocks * 32);
            let full_output =
                core::slice::from_raw_parts_mut(out_words.cast::<u8>(), full_blocks * block_bytes);
            super::horizontal::pack_stream::<$b>(full_input, full_output);
            out_words = out_words.cast::<u8>().add(full_blocks * block_bytes).cast();
            if remainder > 0 {
                // Pack remaining into a temporary, then write only the needed bytes.
                let mut tmp_in = [0u32; 32];
                let mut tmp_out = [0u32; 33]; // 33 to avoid bounds issues at NBITS=32
                core::ptr::copy_nonoverlapping(
                    inp_words.add(full_blocks * 32),
                    tmp_in.as_mut_ptr(),
                    remainder,
                );
                pack32::<$b>(tmp_in.as_ptr(), tmp_out.as_mut_ptr());
                // C uses PAD8(n*b) = ceil(n*b/8) bytes — round to byte boundary, not word.
                let bits_used = remainder * $b as usize;
                let bytes_needed = bits_used.div_ceil(8);
                core::ptr::copy_nonoverlapping(
                    tmp_out.as_ptr().cast::<u8>(),
                    out_words.cast::<u8>(),
                    bytes_needed,
                );
                // Advance by exact byte count (not rounded to word).
                out_words = (out_words as *mut u8).add(bytes_needed) as *mut u32;
            }
        }};
    }

    match b {
        0 => { /* nothing written */ }
        1 => dispatch!(1),
        2 => dispatch!(2),
        3 => dispatch!(3),
        4 => dispatch!(4),
        5 => dispatch!(5),
        6 => dispatch!(6),
        7 => dispatch!(7),
        8 => dispatch!(8),
        9 => dispatch!(9),
        10 => dispatch!(10),
        11 => dispatch!(11),
        12 => dispatch!(12),
        13 => dispatch!(13),
        14 => dispatch!(14),
        15 => dispatch!(15),
        16 => dispatch!(16),
        17 => dispatch!(17),
        18 => dispatch!(18),
        19 => dispatch!(19),
        20 => dispatch!(20),
        21 => dispatch!(21),
        22 => dispatch!(22),
        23 => dispatch!(23),
        24 => dispatch!(24),
        25 => dispatch!(25),
        26 => dispatch!(26),
        27 => dispatch!(27),
        28 => dispatch!(28),
        29 => dispatch!(29),
        30 => dispatch!(30),
        31 => dispatch!(31),
        32 => dispatch!(32),
        _ => unreachable!("bitpack32: b must be <= 32"),
    }

    out_words as *mut u8
}

/// High-level: unpack `n` values from `inp` into `out` using `b` bits each.
/// Processes 32 elements at a time (C-format blocks). Handles partial trailing block.
/// Returns pointer past the last consumed input byte.
///
/// # Safety
/// `inp` must be valid for `ceil(n*b/8)` byte reads; `out` must have capacity for `n` u32s.
pub unsafe fn bitunpack32(inp: *const u8, n: usize, out: *mut u32, b: u32) -> *const u8 {
    debug_assert!(b <= 32);
    if b == 32 {
        core::ptr::copy_nonoverlapping(inp, out.cast::<u8>(), n * 4);
        return inp.add(n * 4);
    }
    if b == 16 {
        let input = core::slice::from_raw_parts(inp.cast::<[u8; 2]>(), n);
        let output = core::slice::from_raw_parts_mut(out, n);
        for (packed, value) in input.iter().zip(output) {
            *value = u16::from_le_bytes(*packed) as u32;
        }
        return inp.add(n * 2);
    }
    if b == 8 {
        let input = core::slice::from_raw_parts(inp, n);
        let output = core::slice::from_raw_parts_mut(out, n);
        for (packed, value) in input.iter().zip(output) {
            *value = *packed as u32;
        }
        return inp.add(n);
    }
    let mut inp_words = inp as *const u32;
    let out_words = out;
    let full_blocks = n / 32;
    let remainder = n % 32;

    macro_rules! dispatch {
        ($b:expr) => {{
            let block_bytes = $b as usize * 4;
            let full_input =
                core::slice::from_raw_parts(inp_words.cast::<u8>(), full_blocks * block_bytes);
            let full_output = core::slice::from_raw_parts_mut(out_words, full_blocks * 32);
            super::horizontal::unpack_stream::<$b>(full_input, full_output);
            inp_words = inp_words.cast::<u8>().add(full_blocks * block_bytes).cast();
            if remainder > 0 {
                let bits_consumed = remainder * $b as usize;
                // C advances by PAD8(n*b) = ceil(n*b/8) bytes — byte boundary, not word.
                let bytes_needed = bits_consumed.div_ceil(8);
                let mut tmp_in = [0u32; 33];
                core::ptr::copy_nonoverlapping(
                    inp_words.cast::<u8>(),
                    tmp_in.as_mut_ptr().cast::<u8>(),
                    bytes_needed,
                );
                let mut tmp_out = [0u32; 32];
                unpack32::<$b>(tmp_in.as_ptr(), tmp_out.as_mut_ptr());
                core::ptr::copy_nonoverlapping(
                    tmp_out.as_ptr(),
                    out_words.add(full_blocks * 32),
                    remainder,
                );
                inp_words = (inp_words as *const u8).add(bytes_needed) as *const u32;
            }
        }};
    }

    match b {
        0 => {
            for j in 0..n {
                out_words.add(j).write_unaligned(0);
            }
        }
        1 => dispatch!(1),
        2 => dispatch!(2),
        3 => dispatch!(3),
        4 => dispatch!(4),
        5 => dispatch!(5),
        6 => dispatch!(6),
        7 => dispatch!(7),
        8 => dispatch!(8),
        9 => dispatch!(9),
        10 => dispatch!(10),
        11 => dispatch!(11),
        12 => dispatch!(12),
        13 => dispatch!(13),
        14 => dispatch!(14),
        15 => dispatch!(15),
        16 => dispatch!(16),
        17 => dispatch!(17),
        18 => dispatch!(18),
        19 => dispatch!(19),
        20 => dispatch!(20),
        21 => dispatch!(21),
        22 => dispatch!(22),
        23 => dispatch!(23),
        24 => dispatch!(24),
        25 => dispatch!(25),
        26 => dispatch!(26),
        27 => dispatch!(27),
        28 => dispatch!(28),
        29 => dispatch!(29),
        30 => dispatch!(30),
        31 => dispatch!(31),
        32 => dispatch!(32),
        _ => unreachable!("bitunpack32: b must be <= 32"),
    }

    inp_words as *const u8
}

/// High-level: unpack `n` u16 values from `inp` into `out` using `b` bits each.
/// Delegates to the fully-unrolled per-bitwidth functions in `unpack16`.
/// Returns pointer past the last consumed input byte.
///
/// # Safety
/// `inp` must be valid for `ceil(n*b/8)` byte reads; `out` must have capacity for `n` u16s.
pub unsafe fn bitunpack16(inp: *const u8, n: usize, out: *mut u16, b: u32) -> *const u8 {
    super::unpack16::bitunpack16(inp, n, out, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-trip: pack then unpack gives back original values.
    fn roundtrip(b: u32, n: usize) {
        let mask = if b == 32 { u32::MAX } else { (1u32 << b) - 1 };
        let input: Vec<u32> = (0..n)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & mask)
            .collect();
        let buf_bytes = (n * b as usize + 7) / 8 + 64; // generous
        let mut compressed = vec![0u32; (buf_bytes + 3) / 4 + 4];
        let mut recovered = vec![0u32; n + 32];

        unsafe {
            let end = bitpack32(input.as_ptr(), n, compressed.as_mut_ptr() as *mut u8, b);
            let written = (end as usize) - (compressed.as_ptr() as usize);
            assert!(
                written <= buf_bytes,
                "b={b} n={n}: wrote {written} > {buf_bytes}"
            );

            bitunpack32(
                compressed.as_ptr() as *const u8,
                n,
                recovered.as_mut_ptr(),
                b,
            );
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

    /// Output size: n elements at b bits should produce ceil(n*b/8) bytes, rounded to word.
    #[test]
    fn test_output_size_full_blocks() {
        for b in 1..=32u32 {
            let n = 32usize;
            let mut out = vec![0u32; b as usize + 4];
            let end =
                unsafe { bitpack32(vec![0u32; n].as_ptr(), n, out.as_mut_ptr() as *mut u8, b) };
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
        let mut out = [0u32; 4];
        unsafe {
            bitpack32(input.as_ptr(), 32, out.as_mut_ptr().cast(), 1);
        }
        assert_eq!(out[0], 0xaaaa_aaaa);
        assert_eq!(out[1..], [0; 3]);
    }

    #[test]
    fn test_b2_layout() {
        let input: Vec<u32> = (0..32u32).map(|i| i % 4).collect();
        let mut out = [0u32; 8];
        unsafe {
            bitpack32(input.as_ptr(), 32, out.as_mut_ptr().cast(), 2);
        }
        let expected = 0b11_10_01_00_11_10_01_00_11_10_01_00_11_10_01_00u32;
        assert_eq!(out[0], expected);
        assert_eq!(out[1], expected);
    }
}
