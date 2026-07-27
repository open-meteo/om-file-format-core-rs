//! Native eight-lane vertical bitpacking for 128 `u16` values.
//!
//! C's `BITPACK128V16` treats sixteen consecutive vectors of eight values as
//! eight independent bit streams. Packed 16-bit words are interleaved by lane.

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

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! pack_sse2_stream_item {
    ($width:literal, $item:literal, $input:ident, $output:ident, $current:ident) => {{
        const BIT: usize = $item * $width;
        const WORD: usize = BIT / 16;
        const SHIFT: i32 = (BIT & 15) as i32;
        let value = _mm_loadu_si128($input.add($item * 8).cast());
        $current = if SHIFT == 0 {
            value
        } else {
            _mm_or_si128($current, _mm_slli_epi16::<SHIFT>(value))
        };
        if SHIFT as usize + $width >= 16 {
            _mm_storeu_si128($output.add(WORD * 16).cast(), $current);
            if SHIFT as usize + $width > 16 {
                $current = _mm_srli_epi16::<{ 16 - SHIFT }>(value);
            }
        }
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! pack_sse2_width {
    ($width:literal, $input:ident, $output:ident) => {{
        let mut current = _mm_setzero_si128();
        pack_sse2_stream_item!($width, 0, $input, $output, current);
        pack_sse2_stream_item!($width, 1, $input, $output, current);
        pack_sse2_stream_item!($width, 2, $input, $output, current);
        pack_sse2_stream_item!($width, 3, $input, $output, current);
        pack_sse2_stream_item!($width, 4, $input, $output, current);
        pack_sse2_stream_item!($width, 5, $input, $output, current);
        pack_sse2_stream_item!($width, 6, $input, $output, current);
        pack_sse2_stream_item!($width, 7, $input, $output, current);
        pack_sse2_stream_item!($width, 8, $input, $output, current);
        pack_sse2_stream_item!($width, 9, $input, $output, current);
        pack_sse2_stream_item!($width, 10, $input, $output, current);
        pack_sse2_stream_item!($width, 11, $input, $output, current);
        pack_sse2_stream_item!($width, 12, $input, $output, current);
        pack_sse2_stream_item!($width, 13, $input, $output, current);
        pack_sse2_stream_item!($width, 14, $input, $output, current);
        pack_sse2_stream_item!($width, 15, $input, $output, current);
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! unpack_sse2_stream_item {
    ($width:literal, $item:literal, $input:ident, $output:ident, $current:ident, $mask:ident) => {{
        const BIT: usize = $item * $width;
        const WORD: usize = BIT / 16;
        const SHIFT: i32 = (BIT & 15) as i32;
        let mut value = if SHIFT == 0 {
            $current
        } else {
            _mm_srli_epi16::<SHIFT>($current)
        };
        if SHIFT as usize + $width > 16 {
            $current = _mm_loadu_si128($input.add((WORD + 1) * 16).cast());
            value = _mm_or_si128(value, _mm_slli_epi16::<{ 16 - SHIFT }>($current));
        }
        _mm_storeu_si128($output.add($item * 8).cast(), _mm_and_si128(value, $mask));
        if $item < 15 && SHIFT as usize + $width == 16 {
            $current = _mm_loadu_si128($input.add((WORD + 1) * 16).cast());
        }
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! unpack_sse2_stream_width {
    ($width:literal, $input:ident, $output:ident) => {{
        let mask = _mm_set1_epi16(((1u16 << $width) - 1) as i16);
        let mut current = _mm_loadu_si128($input.cast());
        unpack_sse2_stream_item!($width, 0, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 1, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 2, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 3, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 4, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 5, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 6, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 7, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 8, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 9, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 10, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 11, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 12, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 13, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 14, $input, $output, current, mask);
        unpack_sse2_stream_item!($width, 15, $input, $output, current, mask);
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
#[allow(unused_assignments)]
unsafe fn pack_sse2(input: *const u16, output: *mut u8, width: u32) {
    macro_rules! dispatch {
        ($($width:literal),+ $(,)?) => {
            match width {
                $($width => pack_sse2_width!($width, input, output),)+
                _ => unreachable!("pack_sse2: bit width must be in 1..16"),
            }
        };
    }
    dispatch!(1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
#[allow(unused_assignments)]
unsafe fn unpack_sse2(input: *const u8, output: *mut u16, width: u32) {
    macro_rules! dispatch {
        ($($width:literal),+ $(,)?) => {
            match width {
                $($width => unpack_sse2_stream_width!($width, input, output),)+
                _ => unreachable!("unpack_sse2: bit width must be in 1..16"),
            }
        };
    }
    dispatch!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn reconstruct_sse2<const MODE: u8>(mut value: __m128i, state: __m128i) -> __m128i {
    if MODE == 2 {
        let low_bits = _mm_and_si128(value, _mm_set1_epi16(1));
        value = _mm_xor_si128(
            _mm_srli_epi16::<1>(value),
            _mm_sub_epi16(_mm_setzero_si128(), low_bits),
        );
    }
    value = _mm_add_epi16(value, _mm_slli_si128::<2>(value));
    value = _mm_add_epi16(value, _mm_slli_si128::<4>(value));
    value = _mm_add_epi16(value, _mm_slli_si128::<8>(value));
    let previous = _mm_shuffle_epi32::<0xff>(_mm_shufflehi_epi16::<0xff>(state));
    value = _mm_add_epi16(value, previous);
    if MODE == 1 {
        value = _mm_add_epi16(value, _mm_set_epi16(8, 7, 6, 5, 4, 3, 2, 1));
    }
    value
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn unpack_b2_reconstruct_sse2<const MODE: u8>(
    input: *const u8,
    output: *mut u16,
    previous: u16,
) {
    let packed = [
        _mm_loadu_si128(input.cast()),
        _mm_loadu_si128(input.add(16).cast()),
    ];
    let mask = _mm_set1_epi16(3);
    let mut state = _mm_set1_epi16(previous as i16);
    macro_rules! emit {
        ($item:literal, $word:literal, $shift:literal) => {{
            let value = _mm_and_si128(_mm_srli_epi16::<$shift>(packed[$word]), mask);
            state = reconstruct_sse2::<MODE>(value, state);
            _mm_storeu_si128(output.add($item * 8).cast(), state);
        }};
    }
    emit!(0, 0, 0);
    emit!(1, 0, 2);
    emit!(2, 0, 4);
    emit!(3, 0, 6);
    emit!(4, 0, 8);
    emit!(5, 0, 10);
    emit!(6, 0, 12);
    emit!(7, 0, 14);
    emit!(8, 1, 0);
    emit!(9, 1, 2);
    emit!(10, 1, 4);
    emit!(11, 1, 6);
    emit!(12, 1, 8);
    emit!(13, 1, 10);
    emit!(14, 1, 12);
    emit!(15, 1, 14);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn unpack_b2_sse2(input: *const u8, output: *mut u16) {
    let packed = [
        _mm_loadu_si128(input.cast()),
        _mm_loadu_si128(input.add(16).cast()),
    ];
    let mask = _mm_set1_epi16(3);
    macro_rules! emit {
        ($item:literal, $word:literal, $shift:literal) => {
            _mm_storeu_si128(
                output.add($item * 8).cast(),
                _mm_and_si128(_mm_srli_epi16::<$shift>(packed[$word]), mask),
            )
        };
    }
    emit!(0, 0, 0);
    emit!(1, 0, 2);
    emit!(2, 0, 4);
    emit!(3, 0, 6);
    emit!(4, 0, 8);
    emit!(5, 0, 10);
    emit!(6, 0, 12);
    emit!(7, 0, 14);
    emit!(8, 1, 0);
    emit!(9, 1, 2);
    emit!(10, 1, 4);
    emit!(11, 1, 6);
    emit!(12, 1, 8);
    emit!(13, 1, 10);
    emit!(14, 1, 12);
    emit!(15, 1, 14);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn unpack_b8_sse2(input: *const u8, output: *mut u16) {
    let mask = _mm_set1_epi16(0x00ff);
    macro_rules! emit_pair {
        ($word:literal) => {{
            let packed = _mm_loadu_si128(input.add($word * 16).cast());
            _mm_storeu_si128(output.add($word * 16).cast(), _mm_and_si128(packed, mask));
            _mm_storeu_si128(
                output.add($word * 16 + 8).cast(),
                _mm_srli_epi16::<8>(packed),
            );
        }};
    }
    emit_pair!(0);
    emit_pair!(1);
    emit_pair!(2);
    emit_pair!(3);
    emit_pair!(4);
    emit_pair!(5);
    emit_pair!(6);
    emit_pair!(7);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_b8_avx2(input: *const u8, output: *mut u16) {
    let shuffle = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7,
        10, 11, 14, 15,
    );
    macro_rules! emit_pair {
        ($pair:literal) => {{
            let bytes = _mm_loadu_si128(input.add($pair * 16).cast());
            let expanded = _mm256_cvtepu8_epi16(bytes);
            let grouped = _mm256_shuffle_epi8(expanded, shuffle);
            _mm256_storeu_si256(
                output.add($pair * 16).cast(),
                _mm256_permute4x64_epi64::<0xd8>(grouped),
            );
        }};
    }
    emit_pair!(0);
    emit_pair!(1);
    emit_pair!(2);
    emit_pair!(3);
    emit_pair!(4);
    emit_pair!(5);
    emit_pair!(6);
    emit_pair!(7);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitzunpack128v16_b2_sse2(input: *const u8, output: *mut u16, previous: u16) {
    unpack_b2_reconstruct_sse2::<2>(input, output, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitdunpack128v16_b2_sse2(input: *const u8, output: *mut u16, previous: u16) {
    unpack_b2_reconstruct_sse2::<0>(input, output, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitd1unpack128v16_b2_sse2(input: *const u8, output: *mut u16, previous: u16) {
    unpack_b2_reconstruct_sse2::<1>(input, output, previous)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn pack_b2_sse2(input: *const u16, output: *mut u8) {
    let mut first = _mm_loadu_si128(input.cast());
    let mut second = _mm_loadu_si128(input.add(8 * 8).cast());
    macro_rules! add_pair {
        ($first_item:literal, $second_item:literal, $shift:literal) => {
            first = _mm_or_si128(
                first,
                _mm_slli_epi16::<$shift>(_mm_loadu_si128(input.add($first_item * 8).cast())),
            );
            second = _mm_or_si128(
                second,
                _mm_slli_epi16::<$shift>(_mm_loadu_si128(input.add($second_item * 8).cast())),
            );
        };
    }
    add_pair!(1, 9, 2);
    add_pair!(2, 10, 4);
    add_pair!(3, 11, 6);
    add_pair!(4, 12, 8);
    add_pair!(5, 13, 10);
    add_pair!(6, 14, 12);
    add_pair!(7, 15, 14);
    _mm_storeu_si128(output.cast(), first);
    _mm_storeu_si128(output.add(16).cast(), second);
}

#[inline(always)]
unsafe fn pack_width<const B: usize>(input: &[u16; 128], output: &mut [u8]) {
    let input = input.as_ptr();
    let output = output.as_mut_ptr();
    #[cfg(target_arch = "x86_64")]
    {
        if B == 2 {
            pack_b2_sse2(input, output)
        } else if B == 16 {
            core::ptr::copy_nonoverlapping(input.cast(), output, 256)
        } else {
            pack_sse2(input, output, B as u32)
        }
    }
    #[cfg(target_arch = "x86")]
    {
        if std::arch::is_x86_feature_detected!("sse2") {
            if B == 2 {
                pack_b2_sse2(input, output)
            } else if B == 16 {
                core::ptr::copy_nonoverlapping(input.cast(), output, 256)
            } else {
                pack_sse2(input, output, B as u32)
            }
        } else {
            pack_scalar::<B>(input, output)
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        pack_scalar::<B>(input, output)
    }
}

#[inline(always)]
unsafe fn unpack_width<const B: usize>(input: *const u8, output: *mut u16) {
    #[cfg(target_arch = "x86_64")]
    {
        if B == 2 {
            unpack_b2_sse2(input, output)
        } else if B == 8 {
            if std::arch::is_x86_feature_detected!("avx2") {
                unpack_b8_avx2(input, output)
            } else {
                unpack_b8_sse2(input, output)
            }
        } else if B == 16 {
            core::ptr::copy_nonoverlapping(input, output.cast(), 256)
        } else {
            unpack_sse2(input, output, B as u32)
        }
    }
    #[cfg(target_arch = "x86")]
    {
        if std::arch::is_x86_feature_detected!("sse2") {
            if B == 2 {
                unpack_b2_sse2(input, output)
            } else if B == 8 {
                if std::arch::is_x86_feature_detected!("avx2") {
                    unpack_b8_avx2(input, output)
                } else {
                    unpack_b8_sse2(input, output)
                }
            } else if B == 16 {
                core::ptr::copy_nonoverlapping(input, output.cast(), 256)
            } else {
                unpack_sse2(input, output, B as u32)
            }
        } else {
            unpack_scalar::<B>(input, output)
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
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
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    {
                        let zero = _mm_setzero_si128();
                        for index in 0..16 {
                            _mm_storeu_si128(output.add(index * 8).cast(), zero);
                        }
                    }
                    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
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
