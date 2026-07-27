//! x86_64 vertical-u32 packing kernels.

use core::arch::x86_64::*;

macro_rules! pack_sse2_item {
    ($width:literal, $item:literal, $input:ident, $words:ident) => {{
        const BIT: usize = $item * $width;
        const WORD: usize = BIT / 32;
        const SHIFT: i32 = (BIT & 31) as i32;
        let value = _mm_loadu_si128($input.add($item * 4).cast());
        let low = if SHIFT == 0 {
            value
        } else {
            _mm_slli_epi32::<SHIFT>(value)
        };
        $words[WORD] = _mm_or_si128($words[WORD], low);
        if SHIFT as usize + $width > 32 {
            let high = _mm_srli_epi32::<{ 32 - SHIFT }>(value);
            $words[WORD + 1] = _mm_or_si128($words[WORD + 1], high);
        }
    }};
}

macro_rules! pack_sse2_width {
    ($width:literal, $input:ident, $output:ident) => {{
        let mut words = [_mm_setzero_si128(); 32];
        pack_sse2_item!($width, 0, $input, words);
        pack_sse2_item!($width, 1, $input, words);
        pack_sse2_item!($width, 2, $input, words);
        pack_sse2_item!($width, 3, $input, words);
        pack_sse2_item!($width, 4, $input, words);
        pack_sse2_item!($width, 5, $input, words);
        pack_sse2_item!($width, 6, $input, words);
        pack_sse2_item!($width, 7, $input, words);
        pack_sse2_item!($width, 8, $input, words);
        pack_sse2_item!($width, 9, $input, words);
        pack_sse2_item!($width, 10, $input, words);
        pack_sse2_item!($width, 11, $input, words);
        pack_sse2_item!($width, 12, $input, words);
        pack_sse2_item!($width, 13, $input, words);
        pack_sse2_item!($width, 14, $input, words);
        pack_sse2_item!($width, 15, $input, words);
        pack_sse2_item!($width, 16, $input, words);
        pack_sse2_item!($width, 17, $input, words);
        pack_sse2_item!($width, 18, $input, words);
        pack_sse2_item!($width, 19, $input, words);
        pack_sse2_item!($width, 20, $input, words);
        pack_sse2_item!($width, 21, $input, words);
        pack_sse2_item!($width, 22, $input, words);
        pack_sse2_item!($width, 23, $input, words);
        pack_sse2_item!($width, 24, $input, words);
        pack_sse2_item!($width, 25, $input, words);
        pack_sse2_item!($width, 26, $input, words);
        pack_sse2_item!($width, 27, $input, words);
        pack_sse2_item!($width, 28, $input, words);
        pack_sse2_item!($width, 29, $input, words);
        pack_sse2_item!($width, 30, $input, words);
        pack_sse2_item!($width, 31, $input, words);
        for index in 0..$width {
            _mm_storeu_si128($output.add(index * 16).cast(), words[index]);
        }
    }};
}

// The C kernels stream completed words immediately. That schedule is better for
// widths with few live accumulators, while the parallel accumulator form above
// gives LLVM more freedom at the wider widths. Keep the choice at width dispatch.
macro_rules! pack_sse2_stream_item {
    ($width:literal, $item:literal, $input:ident, $output:ident, $current:ident) => {{
        const BIT: usize = $item * $width;
        const WORD: usize = BIT / 32;
        const SHIFT: i32 = (BIT & 31) as i32;
        let value = _mm_loadu_si128($input.add($item * 4).cast());
        $current = if SHIFT == 0 {
            value
        } else {
            _mm_or_si128($current, _mm_slli_epi32::<SHIFT>(value))
        };
        if SHIFT as usize + $width >= 32 {
            _mm_storeu_si128($output.add(WORD * 16).cast(), $current);
            if SHIFT as usize + $width > 32 {
                $current = _mm_srli_epi32::<{ 32 - SHIFT }>(value);
            }
        }
    }};
}

macro_rules! pack_sse2_stream_width {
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
        pack_sse2_stream_item!($width, 16, $input, $output, current);
        pack_sse2_stream_item!($width, 17, $input, $output, current);
        pack_sse2_stream_item!($width, 18, $input, $output, current);
        pack_sse2_stream_item!($width, 19, $input, $output, current);
        pack_sse2_stream_item!($width, 20, $input, $output, current);
        pack_sse2_stream_item!($width, 21, $input, $output, current);
        pack_sse2_stream_item!($width, 22, $input, $output, current);
        pack_sse2_stream_item!($width, 23, $input, $output, current);
        pack_sse2_stream_item!($width, 24, $input, $output, current);
        pack_sse2_stream_item!($width, 25, $input, $output, current);
        pack_sse2_stream_item!($width, 26, $input, $output, current);
        pack_sse2_stream_item!($width, 27, $input, $output, current);
        pack_sse2_stream_item!($width, 28, $input, $output, current);
        pack_sse2_stream_item!($width, 29, $input, $output, current);
        pack_sse2_stream_item!($width, 30, $input, $output, current);
        pack_sse2_stream_item!($width, 31, $input, $output, current);
    }};
}

#[inline(always)]
#[allow(unused_assignments)]
pub(super) unsafe fn pack_sse2(input: *const u32, output: *mut u8, width: u32) {
    macro_rules! dispatch {
        ($($width:literal),+ $(,)?) => {
            match width {
                $($width => pack_sse2_width!($width, input, output),)+
                _ => unreachable!("pack_sse2: bit width must be in 1..32"),
            }
        };
    }
    match width {
        5 => pack_sse2_stream_width!(5, input, output),
        6 => pack_sse2_stream_width!(6, input, output),
        7 => pack_sse2_stream_width!(7, input, output),
        12 => pack_sse2_stream_width!(12, input, output),
        17 => pack_sse2_stream_width!(17, input, output),
        18 => pack_sse2_stream_width!(18, input, output),
        19 => pack_sse2_stream_width!(19, input, output),
        20 => pack_sse2_stream_width!(20, input, output),
        21 => pack_sse2_stream_width!(21, input, output),
        23 => pack_sse2_stream_width!(23, input, output),
        24 => pack_sse2_stream_width!(24, input, output),
        25 => pack_sse2_stream_width!(25, input, output),
        28 => pack_sse2_stream_width!(28, input, output),
        30 => pack_sse2_stream_width!(30, input, output),
        31 => pack_sse2_stream_width!(31, input, output),
        _ => dispatch!(1, 3, 4, 8, 9, 10, 11, 13, 14, 15, 16, 22, 26, 27, 29),
    }
}

macro_rules! unpack_sse2_item {
    ($width:literal, $item:literal, $input:ident, $output:ident, $mask:ident) => {{
        const BIT: usize = $item * $width;
        const WORD: usize = BIT / 32;
        const SHIFT: i32 = (BIT & 31) as i32;
        let word = _mm_loadu_si128($input.add(WORD * 16).cast());
        let mut value = if SHIFT == 0 {
            word
        } else {
            _mm_srli_epi32::<SHIFT>(word)
        };
        if SHIFT as usize + $width > 32 {
            let high = _mm_loadu_si128($input.add((WORD + 1) * 16).cast());
            value = _mm_or_si128(value, _mm_slli_epi32::<{ 32 - SHIFT }>(high));
        }
        _mm_storeu_si128($output.add($item * 4).cast(), _mm_and_si128(value, $mask));
    }};
}

macro_rules! unpack_sse2_width {
    ($width:literal, $input:ident, $output:ident) => {{
        let mask = _mm_set1_epi32(if $width == 32 {
            -1
        } else {
            ((1u32 << $width) - 1) as i32
        });
        unpack_sse2_item!($width, 0, $input, $output, mask);
        unpack_sse2_item!($width, 1, $input, $output, mask);
        unpack_sse2_item!($width, 2, $input, $output, mask);
        unpack_sse2_item!($width, 3, $input, $output, mask);
        unpack_sse2_item!($width, 4, $input, $output, mask);
        unpack_sse2_item!($width, 5, $input, $output, mask);
        unpack_sse2_item!($width, 6, $input, $output, mask);
        unpack_sse2_item!($width, 7, $input, $output, mask);
        unpack_sse2_item!($width, 8, $input, $output, mask);
        unpack_sse2_item!($width, 9, $input, $output, mask);
        unpack_sse2_item!($width, 10, $input, $output, mask);
        unpack_sse2_item!($width, 11, $input, $output, mask);
        unpack_sse2_item!($width, 12, $input, $output, mask);
        unpack_sse2_item!($width, 13, $input, $output, mask);
        unpack_sse2_item!($width, 14, $input, $output, mask);
        unpack_sse2_item!($width, 15, $input, $output, mask);
        unpack_sse2_item!($width, 16, $input, $output, mask);
        unpack_sse2_item!($width, 17, $input, $output, mask);
        unpack_sse2_item!($width, 18, $input, $output, mask);
        unpack_sse2_item!($width, 19, $input, $output, mask);
        unpack_sse2_item!($width, 20, $input, $output, mask);
        unpack_sse2_item!($width, 21, $input, $output, mask);
        unpack_sse2_item!($width, 22, $input, $output, mask);
        unpack_sse2_item!($width, 23, $input, $output, mask);
        unpack_sse2_item!($width, 24, $input, $output, mask);
        unpack_sse2_item!($width, 25, $input, $output, mask);
        unpack_sse2_item!($width, 26, $input, $output, mask);
        unpack_sse2_item!($width, 27, $input, $output, mask);
        unpack_sse2_item!($width, 28, $input, $output, mask);
        unpack_sse2_item!($width, 29, $input, $output, mask);
        unpack_sse2_item!($width, 30, $input, $output, mask);
        unpack_sse2_item!($width, 31, $input, $output, mask);
    }};
}

#[inline(always)]
pub(super) unsafe fn unpack_sse2(input: *const u8, output: *mut u32, width: u32) {
    macro_rules! dispatch {
        ($($width:literal),+ $(,)?) => {
            match width {
                $($width => unpack_sse2_width!($width, input, output),)+
                _ => unreachable!("unpack_sse2: bit width must be in 1..=32"),
            }
        };
    }
    dispatch!(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32
    );
}

#[inline(always)]
unsafe fn reconstruct_sse2<const MODE: u8>(mut value: __m128i, state: &mut __m128i) -> __m128i {
    if MODE == 2 {
        let low_bits = _mm_and_si128(value, _mm_set1_epi32(1));
        value = _mm_xor_si128(
            _mm_srli_epi32::<1>(value),
            _mm_sub_epi32(_mm_setzero_si128(), low_bits),
        );
    }
    value = _mm_add_epi32(value, _mm_slli_si128::<4>(value));
    value = _mm_add_epi32(value, _mm_slli_si128::<8>(value));
    *state = _mm_add_epi32(value, _mm_shuffle_epi32::<0xff>(*state));
    if MODE == 1 {
        *state = _mm_add_epi32(*state, _mm_set_epi32(4, 3, 2, 1));
    }
    *state
}

#[target_feature(enable = "sse2")]
unsafe fn unpack_b5_reconstruct_sse2<const MODE: u8>(
    input: *const u8,
    output: *mut u32,
    previous: u32,
) {
    let words = [
        _mm_loadu_si128(input.cast()),
        _mm_loadu_si128(input.add(16).cast()),
        _mm_loadu_si128(input.add(32).cast()),
        _mm_loadu_si128(input.add(48).cast()),
        _mm_loadu_si128(input.add(64).cast()),
    ];
    let mask = _mm_set1_epi32(31);
    let mut state = _mm_set1_epi32(previous as i32);
    macro_rules! emit {
        ($item:literal) => {{
            const BIT: usize = $item * 5;
            const WORD: usize = BIT / 32;
            const SHIFT: i32 = (BIT & 31) as i32;
            let value = if SHIFT == 0 {
                words[WORD]
            } else {
                _mm_srli_epi32::<SHIFT>(words[WORD])
            };
            let value = reconstruct_sse2::<MODE>(_mm_and_si128(value, mask), &mut state);
            _mm_storeu_si128(output.add($item * 4).cast(), value);
        }};
        ($item:literal, cross) => {{
            const BIT: usize = $item * 5;
            const WORD: usize = BIT / 32;
            const SHIFT: i32 = (BIT & 31) as i32;
            let value = _mm_or_si128(
                _mm_srli_epi32::<SHIFT>(words[WORD]),
                _mm_slli_epi32::<{ 32 - SHIFT }>(words[WORD + 1]),
            );
            let value = reconstruct_sse2::<MODE>(_mm_and_si128(value, mask), &mut state);
            _mm_storeu_si128(output.add($item * 4).cast(), value);
        }};
    }
    emit!(0);
    emit!(1);
    emit!(2);
    emit!(3);
    emit!(4);
    emit!(5);
    emit!(6, cross);
    emit!(7);
    emit!(8);
    emit!(9);
    emit!(10);
    emit!(11);
    emit!(12, cross);
    emit!(13);
    emit!(14);
    emit!(15);
    emit!(16);
    emit!(17);
    emit!(18);
    emit!(19, cross);
    emit!(20);
    emit!(21);
    emit!(22);
    emit!(23);
    emit!(24);
    emit!(25, cross);
    emit!(26);
    emit!(27);
    emit!(28);
    emit!(29);
    emit!(30);
    emit!(31);
}

#[target_feature(enable = "sse2")]
unsafe fn unpack_b2_reconstruct_sse2<const MODE: u8>(
    input: *const u8,
    output: *mut u32,
    previous: u32,
) {
    let words = [
        _mm_loadu_si128(input.cast()),
        _mm_loadu_si128(input.add(16).cast()),
    ];
    let mask = _mm_set1_epi32(3);
    let mut state = _mm_set1_epi32(previous as i32);
    macro_rules! emit {
        ($item:literal, $word:literal, $shift:literal) => {{
            let value = _mm_and_si128(_mm_srli_epi32::<$shift>(words[$word]), mask);
            let value = reconstruct_sse2::<MODE>(value, &mut state);
            _mm_storeu_si128(output.add($item * 4).cast(), value);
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
    emit!(8, 0, 16);
    emit!(9, 0, 18);
    emit!(10, 0, 20);
    emit!(11, 0, 22);
    emit!(12, 0, 24);
    emit!(13, 0, 26);
    emit!(14, 0, 28);
    emit!(15, 0, 30);
    emit!(16, 1, 0);
    emit!(17, 1, 2);
    emit!(18, 1, 4);
    emit!(19, 1, 6);
    emit!(20, 1, 8);
    emit!(21, 1, 10);
    emit!(22, 1, 12);
    emit!(23, 1, 14);
    emit!(24, 1, 16);
    emit!(25, 1, 18);
    emit!(26, 1, 20);
    emit!(27, 1, 22);
    emit!(28, 1, 24);
    emit!(29, 1, 26);
    emit!(30, 1, 28);
    emit!(31, 1, 30);
}

#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitzunpack128v32_b2_sse2(input: *const u8, output: *mut u32, previous: u32) {
    unpack_b2_reconstruct_sse2::<2>(input, output, previous)
}

#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitdunpack128v32_b2_sse2(input: *const u8, output: *mut u32, previous: u32) {
    unpack_b2_reconstruct_sse2::<0>(input, output, previous)
}

#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitd1unpack128v32_b2_sse2(input: *const u8, output: *mut u32, previous: u32) {
    unpack_b2_reconstruct_sse2::<1>(input, output, previous)
}

#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitzunpack128v32_b5_sse2(input: *const u8, output: *mut u32, previous: u32) {
    unpack_b5_reconstruct_sse2::<2>(input, output, previous)
}

#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitdunpack128v32_b5_sse2(input: *const u8, output: *mut u32, previous: u32) {
    unpack_b5_reconstruct_sse2::<0>(input, output, previous)
}

#[target_feature(enable = "sse2")]
#[inline]
pub(crate) unsafe fn bitd1unpack128v32_b5_sse2(input: *const u8, output: *mut u32, previous: u32) {
    unpack_b5_reconstruct_sse2::<1>(input, output, previous)
}

#[inline(always)]
pub(super) unsafe fn pack_b2_sse2(input: *const u32, output: *mut u8) {
    let mut first = _mm_loadu_si128(input.cast());
    let mut second = _mm_loadu_si128(input.add(16 * 4).cast());
    macro_rules! add_pair {
        ($first_item:literal, $second_item:literal, $shift:literal) => {
            first = _mm_or_si128(
                first,
                _mm_slli_epi32::<$shift>(_mm_loadu_si128(input.add($first_item * 4).cast())),
            );
            second = _mm_or_si128(
                second,
                _mm_slli_epi32::<$shift>(_mm_loadu_si128(input.add($second_item * 4).cast())),
            );
        };
    }
    add_pair!(1, 17, 2);
    add_pair!(2, 18, 4);
    add_pair!(3, 19, 6);
    add_pair!(4, 20, 8);
    add_pair!(5, 21, 10);
    add_pair!(6, 22, 12);
    add_pair!(7, 23, 14);
    add_pair!(8, 24, 16);
    add_pair!(9, 25, 18);
    add_pair!(10, 26, 20);
    add_pair!(11, 27, 22);
    add_pair!(12, 28, 24);
    add_pair!(13, 29, 26);
    add_pair!(14, 30, 28);
    add_pair!(15, 31, 30);
    _mm_storeu_si128(output.cast(), first);
    _mm_storeu_si128(output.add(16).cast(), second);
}

pub(super) unsafe fn pack_b16_sse2(input: *const u32, output: *mut u8) {
    macro_rules! pair {
        ($word:literal) => {{
            let low = _mm_loadu_si128(input.add($word * 8).cast());
            let high = _mm_loadu_si128(input.add($word * 8 + 4).cast());
            _mm_storeu_si128(
                output.add($word * 16).cast(),
                _mm_or_si128(low, _mm_slli_epi32::<16>(high)),
            );
        }};
    }
    pair!(0);
    pair!(1);
    pair!(2);
    pair!(3);
    pair!(4);
    pair!(5);
    pair!(6);
    pair!(7);
    pair!(8);
    pair!(9);
    pair!(10);
    pair!(11);
    pair!(12);
    pair!(13);
    pair!(14);
    pair!(15);
}
