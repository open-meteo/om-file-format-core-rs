//! Native eight-lane vertical bitpacking for 128 `u16` values.
//!
//! C's `BITPACK128V16` treats sixteen consecutive vectors of eight values as
//! eight independent bit streams. Packed 16-bit words are interleaved by lane.

#[cfg(target_arch = "x86_64")]
#[path = "vertical16_x86.rs"]
mod x86_64;

#[cfg(target_arch = "x86_64")]
pub(crate) use x86_64::{
    bitd1unpack128v16_b2_sse2, bitdunpack128v16_b2_sse2, bitzunpack128v16_b2_sse2,
};

#[inline(always)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
unsafe fn pack_scalar<const B: usize>(input: *const u16, output: *mut u8) {
    let mut words = [0u16; 128];
    for item in 0..16 {
        let bit = item * B;
        let word = bit / 16;
        let shift = bit & 15;
        for lane in 0..8 {
            let value = *input.add(item * 8 + lane);
            words[word * 8 + lane] |= value << shift;
            if shift + B > 16 {
                words[(word + 1) * 8 + lane] |= value >> (16 - shift);
            }
        }
    }
    for (index, &word) in words.iter().enumerate().take(B * 8) {
        (output.add(index * 2) as *mut u16).write_unaligned(word.to_le());
    }
}

#[inline(always)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
unsafe fn unpack_scalar<const B: usize>(input: *const u8, output: *mut u16) {
    let mut words = [0u16; 128];
    for (index, word) in words.iter_mut().enumerate().take(B * 8) {
        *word = u16::from_le((input.add(index * 2) as *const u16).read_unaligned());
    }
    let mask = if B == 16 { u16::MAX } else { (1u16 << B) - 1 };
    for item in 0..16 {
        let bit = item * B;
        let word = bit / 16;
        let shift = bit & 15;
        for lane in 0..8 {
            let mut value = words[word * 8 + lane] >> shift;
            if shift + B > 16 {
                value |= words[(word + 1) * 8 + lane] << (16 - shift);
            }
            output.add(item * 8 + lane).write_unaligned(value & mask);
        }
    }
}

#[inline(always)]
unsafe fn pack_width<const B: usize>(input: &[u16; 128], output: &mut [u8]) {
    let input = input.as_ptr();
    let output = output.as_mut_ptr();
    #[cfg(target_arch = "x86_64")]
    {
        if B == 2 {
            x86_64::pack_b2_sse2(input, output)
        } else if B == 16 {
            core::ptr::copy_nonoverlapping(input.cast(), output, 256)
        } else {
            x86_64::pack_sse2(input, output, B as u32)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        pack_scalar::<B>(input, output)
    }
}

#[inline(always)]
unsafe fn unpack_width<const B: usize>(input: *const u8, output: *mut u16) {
    #[cfg(target_arch = "x86_64")]
    {
        if B == 2 {
            x86_64::unpack_b2_sse2(input, output)
        } else if B == 8 {
            if crate::cpu::avx2() {
                x86_64::unpack_b8_avx2(input, output)
            } else {
                x86_64::unpack_b8_sse2(input, output)
            }
        } else if B == 16 {
            core::ptr::copy_nonoverlapping(input, output.cast(), 256)
        } else {
            x86_64::unpack_sse2(input, output, B as u32)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        unpack_scalar::<B>(input, output)
    }
}

/// Pack exactly 128 values using C's vertical `128v16` layout.
///
/// # Safety
/// `input` must reference 128 readable values and `output` must reference
/// `bit_width * 16` writable bytes. The buffers must not overlap and
/// `bit_width` must be at most 16.
#[inline(always)]
pub unsafe fn bitpack128v16(input: *const u16, output: *mut u8, bit_width: u32) -> *mut u8 {
    macro_rules! dispatch {
        ($($width:literal),+ $(,)?) => {
            match bit_width {
                0 => return output,
                $($width => {
                    let input = &*input.cast::<[u16; 128]>();
                    let output = core::slice::from_raw_parts_mut(output, $width * 16);
                    pack_width::<$width>(input, output)
                },)+
                _ => unreachable!("bitpack128v16: bit width must be <= 16"),
            }
        };
    }
    dispatch!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    output.add(bit_width as usize * 16)
}

/// Unpack exactly 128 values from C's vertical `128v16` layout.
///
/// # Safety
/// `input` must reference `bit_width * 16` readable bytes and `output` must
/// reference 128 writable values. The buffers must not overlap and
/// `bit_width` must be at most 16.
#[inline(always)]
pub unsafe fn bitunpack128v16(input: *const u8, output: *mut u16, bit_width: u32) -> *const u8 {
    macro_rules! dispatch {
        ($($width:literal),+ $(,)?) => {
            match bit_width {
                0 => {
                    core::ptr::write_bytes(output, 0, 128);
                    return input;
                }
                $($width => unpack_width::<$width>(input, output),)+
                _ => unreachable!("bitunpack128v16: bit width must be <= 16"),
            }
        };
    }
    dispatch!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
    input.add(bit_width as usize * 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_widths_round_trip_with_unaligned_streams() {
        for width in 0..=16 {
            let mask = if width == 16 {
                u16::MAX
            } else {
                (1u16 << width) - 1
            };
            let input: Vec<u16> = (0..128)
                .map(|index| (index as u16).wrapping_mul(40503) & mask)
                .collect();
            let mut encoded = vec![0xa5; width as usize * 16 + 2];
            let mut decoded = vec![0xffff; 128];
            unsafe {
                let start = encoded.as_mut_ptr().add(1);
                assert_eq!(
                    bitpack128v16(input.as_ptr(), start, width),
                    start.add(width as usize * 16)
                );
                assert_eq!(
                    bitunpack128v16(start, decoded.as_mut_ptr(), width),
                    start.add(width as usize * 16)
                );
            }
            assert_eq!(decoded, input, "width={width}");
            assert_eq!(encoded[0], 0xa5);
            assert_eq!(*encoded.last().unwrap(), 0xa5);
        }
    }
}
