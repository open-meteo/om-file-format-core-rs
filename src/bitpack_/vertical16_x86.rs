//! x86_64 vertical-u16 packing kernels.

use core::arch::x86_64::*;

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

#[inline(always)]
#[allow(unused_assignments)]
pub(super) unsafe fn pack_sse2(input: *const u16, output: *mut u8, width: u32) {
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

#[inline(always)]
#[allow(unused_assignments)]
pub(super) unsafe fn unpack_sse2(input: *const u8, output: *mut u16, width: u32) {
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

#[inline(always)]
pub(super) unsafe fn unpack_b2_sse2(input: *const u8, output: *mut u16) {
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

#[inline(always)]
pub(super) unsafe fn unpack_b8_sse2(input: *const u8, output: *mut u16) {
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

#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn unpack_b8_avx2(input: *const u8, output: *mut u16) {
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

#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitzunpack128v16_b2_sse2(input: *const u8, output: *mut u16, previous: u16) {
    unpack_b2_reconstruct_sse2::<2>(input, output, previous)
}

#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitdunpack128v16_b2_sse2(input: *const u8, output: *mut u16, previous: u16) {
    unpack_b2_reconstruct_sse2::<0>(input, output, previous)
}

#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitd1unpack128v16_b2_sse2(input: *const u8, output: *mut u16, previous: u16) {
    unpack_b2_reconstruct_sse2::<1>(input, output, previous)
}

#[inline(always)]
pub(super) unsafe fn pack_b2_sse2(input: *const u16, output: *mut u8) {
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
