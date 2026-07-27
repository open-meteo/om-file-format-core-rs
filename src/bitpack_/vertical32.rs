//! Native four-lane vertical bitpacking for 128 `u32` values.
//!
//! C's `BITPACK128V32` treats 32 consecutive vectors of four values as four
//! independent bit streams. Packed 32-bit words are interleaved by lane.

#[cfg(target_arch = "x86_64")]
#[path = "vertical32_x86.rs"]
mod x86_64;

#[cfg(target_arch = "x86_64")]
pub(crate) use x86_64::{
    bitd1unpack128v32_b2_sse2, bitd1unpack128v32_b5_sse2, bitdunpack128v32_b2_sse2,
    bitdunpack128v32_b5_sse2, bitzunpack128v32_b2_sse2, bitzunpack128v32_b5_sse2,
};

#[inline(always)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
unsafe fn pack_scalar<const B: usize>(input: *const u32, output: *mut u8) {
    let mut words = [0u32; 128];
    for item in 0..32 {
        let bit = item * B;
        let word = bit / 32;
        let shift = bit & 31;
        for lane in 0..4 {
            let value = *input.add(item * 4 + lane);
            words[word * 4 + lane] |= value << shift;
            if shift + B > 32 {
                words[(word + 1) * 4 + lane] |= value >> (32 - shift);
            }
        }
    }
    for (index, &word) in words.iter().enumerate().take(B * 4) {
        (output.add(index * 4) as *mut u32).write_unaligned(word.to_le());
    }
}

#[inline(always)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
unsafe fn unpack_scalar<const B: usize>(input: *const u8, output: *mut u32) {
    let mut words = [0u32; 128];
    for (index, word) in words.iter_mut().enumerate().take(B * 4) {
        *word = u32::from_le((input.add(index * 4) as *const u32).read_unaligned());
    }
    let mask = if B == 32 { u32::MAX } else { (1u32 << B) - 1 };
    for item in 0..32 {
        let bit = item * B;
        let word = bit / 32;
        let shift = bit & 31;
        for lane in 0..4 {
            let mut value = words[word * 4 + lane] >> shift;
            if shift + B > 32 {
                value |= words[(word + 1) * 4 + lane] << (32 - shift);
            }
            output.add(item * 4 + lane).write_unaligned(value & mask);
        }
    }
}

#[inline(always)]
unsafe fn pack_width<const B: usize>(input: &[u32; 128], output: &mut [u8]) {
    let input = input.as_ptr();
    let output = output.as_mut_ptr();
    #[cfg(target_arch = "x86_64")]
    {
        if B == 2 {
            x86_64::pack_b2_sse2(input, output)
        } else if B == 16 {
            x86_64::pack_b16_sse2(input, output)
        } else if B == 32 {
            core::ptr::copy_nonoverlapping(input.cast(), output, 512)
        } else {
            x86_64::pack_sse2(input, output, B as u32)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        pack_scalar::<B>(input, output)
    }
}

#[inline(never)]
unsafe fn unpack_width<const B: usize>(input: &[u8], output: &mut [u32; 128]) {
    let input = input.as_ptr();
    let output = output.as_mut_ptr();
    #[cfg(target_arch = "x86_64")]
    {
        if B == 32 {
            core::ptr::copy_nonoverlapping(input, output.cast(), 512)
        } else {
            x86_64::unpack_sse2(input, output, B as u32)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if B == 32 {
            core::ptr::copy_nonoverlapping(input, output.cast(), 512)
        } else {
            unpack_scalar::<B>(input, output)
        }
    }
}

/// Pack exactly 128 values using C's vertical `128v32` layout.
///
/// # Safety
/// `input` must reference 128 readable values and `output` must reference
/// `bit_width * 16` writable bytes. The buffers must not overlap and
/// `bit_width` must be at most 32.
#[inline(always)]
pub unsafe fn bitpack128v32(input: *const u32, output: *mut u8, bit_width: u32) -> *mut u8 {
    macro_rules! dispatch {
        ($($width:literal),+ $(,)?) => {
            match bit_width {
                0 => return output,
                $($width => {
                    let input = &*input.cast::<[u32; 128]>();
                    let output = core::slice::from_raw_parts_mut(output, $width * 16);
                    pack_width::<$width>(input, output)
                },)+
                _ => unreachable!("bitpack128v32: bit width must be <= 32"),
            }
        };
    }
    dispatch!(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32
    );
    output.add(bit_width as usize * 16)
}

/// Unpack exactly 128 values from C's vertical `128v32` layout.
///
/// # Safety
/// `input` must reference `bit_width * 16` readable bytes and `output` must
/// reference 128 writable values. The buffers must not overlap and
/// `bit_width` must be at most 32.
#[inline(always)]
pub unsafe fn bitunpack128v32(input: *const u8, output: *mut u32, bit_width: u32) -> *const u8 {
    macro_rules! dispatch {
        ($($width:literal),+ $(,)?) => {
            match bit_width {
                0 => {
                    core::ptr::write_bytes(output, 0, 128);
                    return input;
                }
                $($width => {
                    let input = core::slice::from_raw_parts(input, $width * 16);
                    let output = &mut *output.cast::<[u32; 128]>();
                    unpack_width::<$width>(input, output)
                },)+
                _ => unreachable!("bitunpack128v32: bit width must be <= 32"),
            }
        };
    }
    dispatch!(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32
    );
    input.add(bit_width as usize * 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_widths_round_trip_with_unaligned_streams() {
        for width in 0..=32 {
            let mask = if width == 32 {
                u32::MAX
            } else {
                (1u32 << width) - 1
            };
            let input: Vec<u32> = (0..128)
                .map(|index| (index as u32).wrapping_mul(0x9e37_79b9) & mask)
                .collect();
            let mut encoded = vec![0xa5; width as usize * 16 + 2];
            let mut decoded = vec![u32::MAX; 128];
            unsafe {
                let start = encoded.as_mut_ptr().add(1);
                assert_eq!(
                    bitpack128v32(input.as_ptr(), start, width),
                    start.add(width as usize * 16)
                );
                assert_eq!(
                    bitunpack128v32(start, decoded.as_mut_ptr(), width),
                    start.add(width as usize * 16)
                );
            }
            assert_eq!(decoded, input, "width={width}");
            assert_eq!(encoded[0], 0xa5);
            assert_eq!(*encoded.last().unwrap(), 0xa5);
        }
    }
}
