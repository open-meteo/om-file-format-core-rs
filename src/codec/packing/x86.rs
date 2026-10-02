use crate::codec::{backend::Avx2, Word};
use core::arch::x86_64::*;

mod wide_full_block;
mod wide_simd;

pub(super) fn select_packer<T: Word>() -> Option<super::Packer<T>> {
    if T::BITS == 32 && Avx2::detect().is_some() {
        Some(pack_selected::<T>)
    } else {
        None
    }
}

fn pack_selected<T: Word>(
    input: &[T],
    width: u8,
    layout: super::Layout,
    output: &mut [u8],
) -> crate::codec::Result<usize> {
    if layout != super::Layout::Horizontal || !(1..=31).contains(&width) {
        return super::pack_portable(input, width, layout, output);
    }
    let len = super::packed_len::<T>(input.len(), width, layout)?;
    let output = output
        .get_mut(..len)
        .ok_or(crate::codec::Error::InsufficientOutput)?;
    // SAFETY: only the selector exposes this private function, after
    // proving AVX2 and T==u32 via the sealed Word width. Exact output
    // capacity was checked, and input is a valid initialized typed slice.
    let valid = unsafe {
        let input = core::slice::from_raw_parts(input.as_ptr().cast::<u32>(), input.len());
        match width {
            1 => pack_horizontal32::<1>(input, output),
            2 => pack_horizontal32::<2>(input, output),
            4 => pack_horizontal32::<4>(input, output),
            8 => pack_horizontal32::<8>(input, output),
            16 => pack_horizontal32::<16>(input, output),
            _ => {
                macro_rules! remaining_widths {
                    ($($b:literal),*) => {match width {$($b=>pack_horizontal_general32::<$b>(input,output),)* _=>unreachable!()}};
                }
                remaining_widths!(
                    3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                    27, 28, 29, 30, 31
                )
            }
        }
    };
    if valid {
        Ok(len)
    } else {
        Err(crate::codec::Error::InvalidParameter)
    }
}

// Each output byte receives bits from at most two adjacent >=8-bit
// values. The third mask handles a shifted value's carry above 32 bits.
const fn pack32_shuffles<const B: usize>() -> [[u8; 32]; 3] {
    let mut masks = [[0x80; 32]; 3];
    let mut half = 0;
    while half < 2 {
        let phase = half * (4 * B % 8);
        let mut byte = 0;
        while byte < 16 {
            let mut lane = 0;
            while lane < 4 {
                let start = phase + lane * B;
                if byte >= start / 8 && byte * 8 < start + B {
                    let part = byte - start / 8;
                    let slot = half * 16 + byte;
                    if part == 4 {
                        masks[2][slot] = (lane * 4) as u8;
                    } else if masks[0][slot] == 0x80 {
                        masks[0][slot] = (lane * 4 + part) as u8;
                    } else {
                        masks[1][slot] = (lane * 4 + part) as u8;
                    }
                }
                lane += 1;
            }
            byte += 1;
        }
        half += 1;
    }
    masks
}

/// Safety: AVX2 and 16+B/2 writable bytes; B is 9..31. Input lanes are
/// ordinary values, masked here; original values are validated by caller.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_words32<const B: usize>(values: __m256i, output: *mut u8) {
    let masks = const { pack32_shuffles::<B>() };
    let values = _mm256_and_si256(values, _mm256_set1_epi32((u32::MAX >> (32 - B)) as i32));
    let shifts = _mm256_setr_epi32(
        0,
        (B % 8) as i32,
        (2 * B % 8) as i32,
        (3 * B % 8) as i32,
        (4 * B % 8) as i32,
        (5 * B % 8) as i32,
        (6 * B % 8) as i32,
        (7 * B % 8) as i32,
    );
    let shifted = _mm256_sllv_epi32(values, shifts);
    // SAFETY: each mask array contains 32 initialized bytes.
    let mut packed = unsafe {
        _mm256_shuffle_epi8(
            shifted,
            _mm256_loadu_si256(masks[0].as_ptr().cast::<__m256i>()),
        )
    };
    if !B.is_multiple_of(8) {
        let second = unsafe {
            _mm256_shuffle_epi8(
                shifted,
                _mm256_loadu_si256(masks[1].as_ptr().cast::<__m256i>()),
            )
        };
        packed = _mm256_or_si256(packed, second);
    }
    if B > 25 {
        let carry = _mm256_srlv_epi32(values, _mm256_sub_epi32(_mm256_set1_epi32(32), shifts));
        let carry = unsafe {
            _mm256_shuffle_epi8(
                carry,
                _mm256_loadu_si256(masks[2].as_ptr().cast::<__m256i>()),
            )
        };
        packed = _mm256_or_si256(packed, carry);
    }
    let low = _mm256_castsi256_si128(packed);
    let mut high = _mm256_extracti128_si256::<1>(packed);
    if !B.is_multiple_of(2) {
        let mut boundary = [0x80u8; 32];
        boundary[0] = (B / 2) as u8;
        let shared = unsafe {
            _mm256_shuffle_epi8(
                packed,
                _mm256_loadu_si256(boundary.as_ptr().cast::<__m256i>()),
            )
        };
        high = _mm_or_si128(high, _mm256_castsi256_si128(shared));
    }
    // SAFETY: the two stores fit the caller's writable window. Their
    // shared byte was combined above; later groups replace any lookahead.
    unsafe {
        _mm_storeu_si128(output.cast::<__m128i>(), low);
        _mm_storeu_si128(output.add(B / 2).cast::<__m128i>(), high);
    }
}

/// Safety: AVX2; for B=3/5/6/7, 32 readable values and 16+2*B
/// writable bytes; otherwise B=9..31, eight values and 16+B/2 bytes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_general32_group<const B: usize>(input: *const u32, output: *mut u8) -> __m256i {
    // SAFETY: the caller supplies at least eight initialized values.
    let a = unsafe { _mm256_loadu_si256(input.cast::<__m256i>()) };
    if B < 8 {
        // SAFETY: subbyte groups contain exactly 32 initialized values.
        let (b, c, d) = unsafe {
            (
                _mm256_loadu_si256(input.add(8).cast::<__m256i>()),
                _mm256_loadu_si256(input.add(16).cast::<__m256i>()),
                _mm256_loadu_si256(input.add(24).cast::<__m256i>()),
            )
        };
        let validation = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
        let mask = _mm256_set1_epi32((1 << B) - 1);
        let first = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(
            _mm256_and_si256(a, mask),
            _mm256_and_si256(b, mask),
        ));
        let second = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(
            _mm256_and_si256(c, mask),
            _mm256_and_si256(d, mask),
        ));
        let bytes = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(first, second));
        // maddubs has signed byte coefficients. Split 128 into 64+64
        // for width seven; all pair sums remain below signed i16::MAX.
        let mut pairs = _mm256_maddubs_epi16(
            bytes,
            _mm256_set1_epi16((1 | ((1 << B.min(6)) << 8)) as i16),
        );
        if B == 7 {
            pairs = _mm256_add_epi16(pairs, _mm256_slli_epi16::<6>(_mm256_srli_epi16::<8>(bytes)));
        }
        let fields = _mm256_madd_epi16(pairs, _mm256_set1_epi32(1 | ((1 << (2 * B)) << 16)));
        // SAFETY: four adjacent fields compose one 4*B-bit value;
        // the caller provides the complete helper write window.
        unsafe {
            match B {
                3 => pack_words32::<12>(fields, output),
                5 => pack_words32::<20>(fields, output),
                6 => pack_words32::<24>(fields, output),
                7 => pack_words32::<28>(fields, output),
                _ => unreachable!(),
            }
        }
        validation
    } else {
        // SAFETY: eight values and the complete helper window exist.
        unsafe {
            pack_words32::<B>(a, output);
        }
        a
    }
}

/// Safety: AVX2 and exactly ceil(input.len()*B/8) writable bytes;
/// B is 3/5/6/7 or 9..31.
#[target_feature(enable = "avx2")]
unsafe fn pack_horizontal_general32<const B: usize>(input: &[u32], output: &mut [u8]) -> bool {
    let count = if B < 8 { 32 } else { 8 };
    let bytes_per_group = count * B / 8;
    let window = 16 + bytes_per_group / 2;
    let groups = if output.len() >= window {
        ((output.len() - window) / bytes_per_group + 1).min(input.len() / count)
    } else {
        0
    };
    let mut validation = _mm256_setzero_si256();
    for group in 0..groups {
        // SAFETY: groups bounds both the input and complete write window.
        unsafe {
            let values = pack_general32_group::<B>(
                input.as_ptr().add(group * count),
                output.as_mut_ptr().add(group * bytes_per_group),
            );
            validation = _mm256_or_si256(validation, values);
        }
    }
    let mut offset = groups * bytes_per_group;
    for tail in input[groups * count..].chunks(count) {
        let mut values = [0u32; 32];
        values[..tail.len()].copy_from_slice(tail);
        let mut bytes = [0u8; 32];
        // SAFETY: initialized scratch arrays cover the maximum kernel
        // spans; only meaningful bytes reach the exact destination.
        unsafe {
            validation = _mm256_or_si256(
                validation,
                pack_general32_group::<B>(values.as_ptr(), bytes.as_mut_ptr()),
            );
        }
        let len = (tail.len() * B).div_ceil(8);
        output[offset..offset + len].copy_from_slice(&bytes[..len]);
        offset += len;
    }
    let too_wide = _mm256_srl_epi32(validation, _mm_cvtsi32_si128(B as i32));
    _mm256_testz_si256(too_wide, too_wide) != 0
}

/// Safety: AVX2, exactly32 initialized input u32 slots and4*B writable
/// bytes, with B in1/2/4/8/16. Returns OR-reduced input for fit validation.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_horizontal32_group<const B: usize>(input: *const u32, output: *mut u8) -> __m256i {
    // SAFETY: four unaligned32-byte loads cover exactly32 input values.
    let (a, b, c, d) = unsafe {
        (
            _mm256_loadu_si256(input.cast::<__m256i>()),
            _mm256_loadu_si256(input.add(8).cast::<__m256i>()),
            _mm256_loadu_si256(input.add(16).cast::<__m256i>()),
            _mm256_loadu_si256(input.add(24).cast::<__m256i>()),
        )
    };
    let validation = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
    let first = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(a, b));
    let second = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(c, d));
    // SAFETY: each branch writes exactly4*B bytes, established by the
    // caller. Saturating narrowing is exact for valid inputs; oversized
    // values are rejected using the original vectors, even if bytes changed.
    unsafe {
        if B == 16 {
            _mm256_storeu_si256(output.cast::<__m256i>(), first);
            _mm256_storeu_si256(output.add(32).cast::<__m256i>(), second);
        } else {
            let bytes = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(first, second));
            if B == 8 {
                _mm256_storeu_si256(output.cast::<__m256i>(), bytes);
            } else {
                let pairs =
                    _mm256_maddubs_epi16(bytes, _mm256_set1_epi16((1 | ((1 << B) << 8)) as i16));
                if B == 4 {
                    let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(
                        pairs,
                        _mm256_setzero_si256(),
                    ));
                    _mm_storeu_si128(output.cast::<__m128i>(), _mm256_castsi256_si128(packed));
                } else {
                    let fours =
                        _mm256_madd_epi16(pairs, _mm256_set1_epi32(1 | ((1 << (2 * B)) << 16)));
                    let shuffle = _mm256_setr_epi8(
                        0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
                        -128, -128, 0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128,
                        -128, -128, -128, -128,
                    );
                    let shuffled = _mm256_shuffle_epi8(fours, shuffle);
                    let packed = _mm_unpacklo_epi32(
                        _mm256_castsi256_si128(shuffled),
                        _mm256_extracti128_si256::<1>(shuffled),
                    );
                    if B == 2 {
                        _mm_storel_epi64(output.cast::<__m128i>(), packed);
                    } else {
                        let pairs = _mm_and_si128(
                            _mm_or_si128(packed, _mm_srli_epi16::<4>(packed)),
                            _mm_set1_epi16(255),
                        );
                        let packed = _mm_packus_epi16(pairs, _mm_setzero_si128());
                        core::ptr::write_unaligned(
                            output.cast::<u32>(),
                            _mm_cvtsi128_si32(packed) as u32,
                        );
                    }
                }
            }
        }
    }
    validation
}

/// Safety: AVX2 and exactly ceil(input.len()*B/8) initialized output bytes.
#[target_feature(enable = "avx2")]
unsafe fn pack_horizontal32<const B: usize>(input: &[u32], output: &mut [u8]) -> bool {
    let groups = input.len() / 32;
    let mut validation = _mm256_setzero_si256();
    for (values, bytes) in input.chunks_exact(32).zip(output.chunks_exact_mut(4 * B)) {
        // SAFETY: exact chunks establish32 values and4*B writable bytes.
        let all = unsafe { pack_horizontal32_group::<B>(values.as_ptr(), bytes.as_mut_ptr()) };
        validation = _mm256_or_si256(validation, all);
    }
    let tail = &input[groups * 32..];
    if !tail.is_empty() {
        let mut values = [0u32; 32];
        values[..tail.len()].copy_from_slice(tail);
        let mut bytes = [0u8; 64];
        // SAFETY: initialized local arrays satisfy the complete kernel
        // spans. Zero values canonicalize unused bits after the actual tail.
        let all = unsafe { pack_horizontal32_group::<B>(values.as_ptr(), bytes.as_mut_ptr()) };
        validation = _mm256_or_si256(validation, all);
        let target = &mut output[groups * 4 * B..];
        target.copy_from_slice(&bytes[..target.len()]);
    }
    let too_wide = _mm256_srl_epi32(validation, _mm_cvtsi32_si128(B as i32));
    _mm256_testz_si256(too_wide, too_wide) != 0
}

macro_rules! width16 {
    ($kernel:ident, $input:expr, $output:expr, $width:expr; $($b:literal),*) => {
        match $width { $($b => $kernel::<$b>($input,$output),)* _ => unreachable!() }
    };
    ($kernel:ident, $input:expr, $output:expr, $width:expr) => {
        width16!($kernel,$input,$output,$width;1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16)
    };
}

pub(super) fn pack16<T: Word>(input: &[T], width: u8, output: &mut [u8]) -> bool {
    assert_eq!(T::BITS, 16);
    // SAFETY: x86_64 guarantees SSE2. Sealed Word and the assertion prove
    // T is u16. The public pack wrapper established exactly128 input values
    // and 16*width output bytes; the exclusive destination is initialized.
    unsafe {
        let input = core::slice::from_raw_parts(input.as_ptr().cast::<u16>(), input.len());
        width16!(pack_vertical16, input, output, width)
    }
}

/// Safety: SSE2, exactly128 u16 input values and 16*B writable bytes.
#[target_feature(enable = "sse2")]
unsafe fn pack_vertical16<const B: usize>(input: &[u16], output: &mut [u8]) -> bool {
    let zero = _mm_setzero_si128();
    let mut words = [zero; 16];
    let mut validation = zero;
    rows!(16, |row| {
        // SAFETY: each row holds eight input u16 values; all16 rows are
        // within the caller's exact128-value block. Unaligned load is valid.
        let value = unsafe { _mm_loadu_si128(input.as_ptr().add(row * 8).cast::<__m128i>()) };
        validation = _mm_or_si128(validation, value);
        let bit = row * B;
        words[bit / 16] = _mm_or_si128(
            words[bit / 16],
            _mm_sll_epi16(value, _mm_cvtsi32_si128((bit % 16) as i32)),
        );
        if bit % 16 + B > 16 {
            words[bit / 16 + 1] = _mm_or_si128(
                words[bit / 16 + 1],
                _mm_srl_epi16(value, _mm_cvtsi32_si128((16 - bit % 16) as i32)),
            );
        }
    });
    for (group, word) in words[..B].iter().enumerate() {
        // SAFETY: each of B stores covers one16-byte word group, exactly
        // filling the validated output span; no overlap or alignment need.
        unsafe {
            _mm_storeu_si128(output.as_mut_ptr().add(group * 16).cast::<__m128i>(), *word);
        }
    }
    B == 16
        || _mm_movemask_epi8(_mm_cmpeq_epi16(
            _mm_srl_epi16(validation, _mm_cvtsi32_si128(B as i32)),
            zero,
        )) == 0xffff
}

/// Safety: SSE2, exactly16*B readable bytes and128 writable u16 values.
#[target_feature(enable = "sse2")]
unsafe fn unpack_vertical16<const B: usize>(input: &[u8], output: &mut [u16]) {
    let mask = _mm_set1_epi16((u16::MAX >> (16 - B)) as i16);
    rows!(16, |row| {
        let bit = row * B;
        // SAFETY: bit/16 < B; the complete16-byte lane group is present.
        let low = unsafe { _mm_loadu_si128(input.as_ptr().add(bit / 16 * 16).cast::<__m128i>()) };
        let mut value = _mm_srl_epi16(low, _mm_cvtsi32_si128((bit % 16) as i32));
        if bit % 16 + B > 16 {
            // SAFETY: a crossing row ends no later than the last bit in
            // this block, proving the next complete lane group exists.
            let high = unsafe {
                _mm_loadu_si128(input.as_ptr().add((bit / 16 + 1) * 16).cast::<__m128i>())
            };
            value = _mm_or_si128(
                value,
                _mm_sll_epi16(high, _mm_cvtsi32_si128((16 - bit % 16) as i32)),
            );
        }
        // SAFETY: sixteen disjoint stores of eight u16 values fill the
        // caller's initialized128-value destination exactly.
        unsafe {
            _mm_storeu_si128(
                output.as_mut_ptr().add(row * 8).cast::<__m128i>(),
                _mm_and_si128(value, mask),
            );
        }
    });
}

macro_rules! width32 {
    ($kernel:ident,$input:expr,$output:expr,$width:expr;$($b:literal),*) => {
        match $width { $($b => $kernel::<T,$b>($input,$output),)* _=>unreachable!() }
    };
    ($kernel:ident,$input:expr,$output:expr,$width:expr) => {
        width32!($kernel,$input,$output,$width;1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,
            17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32)
    };
}

pub(super) fn pack32<T: Word>(input: &[T], width: u8, output: &mut [u8]) -> bool {
    assert!(matches!(T::BITS, 32 | 64));
    // SAFETY: SSE2 is mandatory on x86_64. The sealed word width proves
    // u32/u64 storage, and the public wrapper checked the exact block sizes.
    unsafe { width32!(pack_vertical32, input, output, width) }
}

/// Safety: SSE2, T is u32/u64, exactly128 values and16*B output bytes.
#[target_feature(enable = "sse2")]
unsafe fn pack_vertical32<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
    let zero = _mm_setzero_si128();
    let mut words = [zero; 32];
    let mut validation = zero;
    let mut overflow = zero;
    rows!(32, |row| {
        // SAFETY: each row owns four T values. For u32 one load reads
        // exactly that row; for u64 two loads cover its four64-bit values.
        let low = unsafe { _mm_loadu_si128(input.as_ptr().add(row * 4).cast::<__m128i>()) };
        let value = if T::BITS == 64 {
            let high =
                unsafe { _mm_loadu_si128(input.as_ptr().add(row * 4 + 2).cast::<__m128i>()) };
            overflow = _mm_or_si128(overflow, _mm_srli_epi64::<32>(_mm_or_si128(low, high)));
            _mm_unpacklo_epi64(
                _mm_shuffle_epi32::<0x88>(low),
                _mm_shuffle_epi32::<0x88>(high),
            )
        } else {
            low
        };
        validation = _mm_or_si128(validation, value);
        let bit = row * B;
        words[bit / 32] = _mm_or_si128(
            words[bit / 32],
            _mm_sll_epi32(value, _mm_cvtsi32_si128((bit % 32) as i32)),
        );
        if bit % 32 + B > 32 {
            words[bit / 32 + 1] = _mm_or_si128(
                words[bit / 32 + 1],
                _mm_srl_epi32(value, _mm_cvtsi32_si128((32 - bit % 32) as i32)),
            );
        }
    });
    for (group, word) in words[..B].iter().enumerate() {
        let word = if T::BITS == 64 {
            _mm_shuffle_epi32::<0x4e>(*word)
        } else {
            *word
        };
        // SAFETY: B consecutive16-byte groups exactly fill the validated
        // output. The u64 lane swap changes values, never addresses.
        unsafe {
            _mm_storeu_si128(output.as_mut_ptr().add(group * 16).cast::<__m128i>(), word);
        }
    }
    let too_wide = _mm_or_si128(
        overflow,
        _mm_srl_epi32(validation, _mm_cvtsi32_si128(B as i32)),
    );
    _mm_movemask_epi8(_mm_cmpeq_epi32(too_wide, zero)) == 0xffff
}

/// Safety: SSE2, T is u32/u64, exactly16*B bytes and128 writable values.
#[target_feature(enable = "sse2")]
unsafe fn unpack_vertical32<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    let zero = _mm_setzero_si128();
    let mask = _mm_set1_epi32((u32::MAX >> (32 - B)) as i32);
    rows!(32, |row| {
        let bit = row * B;
        // SAFETY: each required wire group is complete and inside16*B
        // bytes; a carry group exists precisely when the value crosses.
        let low = unsafe { _mm_loadu_si128(input.as_ptr().add(bit / 32 * 16).cast::<__m128i>()) };
        let mut value = _mm_srl_epi32(low, _mm_cvtsi32_si128((bit % 32) as i32));
        if bit % 32 + B > 32 {
            let high = unsafe {
                _mm_loadu_si128(input.as_ptr().add((bit / 32 + 1) * 16).cast::<__m128i>())
            };
            value = _mm_or_si128(
                value,
                _mm_sll_epi32(high, _mm_cvtsi32_si128((32 - bit % 32) as i32)),
            );
        }
        value = _mm_and_si128(value, mask);
        // SAFETY: row indexes four initialized T slots. One u32 store or
        // two widened-u64 stores fill these slots with no overrun/aliasing.
        unsafe {
            if T::BITS == 64 {
                value = _mm_shuffle_epi32::<0x4e>(value);
                _mm_storeu_si128(
                    output.as_mut_ptr().add(row * 4).cast::<__m128i>(),
                    _mm_unpacklo_epi32(value, zero),
                );
                _mm_storeu_si128(
                    output.as_mut_ptr().add(row * 4 + 2).cast::<__m128i>(),
                    _mm_unpackhi_epi32(value, zero),
                );
            } else {
                _mm_storeu_si128(output.as_mut_ptr().add(row * 4).cast::<__m128i>(), value);
            }
        }
    });
}

#[inline]
pub(crate) fn unpack_sse2<T: Word>(
    input: &[u8],
    width: u8,
    layout: super::Layout,
    output: &mut [T],
) -> crate::codec::Result<usize> {
    let supported = layout == super::Layout::Vertical128
        && width != 0
        && match T::BITS {
            16 => width <= 16,
            32 | 64 => width <= 32,
            _ => false,
        };
    if !supported {
        return super::unpack_portable(input, width, layout, output);
    }
    let len = super::packed_len::<T>(output.len(), width, layout)?;
    let input = input.get(..len).ok_or(crate::codec::Error::Truncated)?;
    // SAFETY: SSE2 is guaranteed by x86_64; sealed word widths select
    // compatible representations and the exact required spans were checked.
    unsafe {
        if T::BITS == 16 {
            let output =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<u16>(), output.len());
            width16!(unpack_vertical16, input, output, width);
        } else {
            width32!(unpack_vertical32, input, output, width);
        }
    }
    Ok(len)
}

impl Avx2 {
    #[inline]
    pub(crate) fn unpack<T: Word>(
        self,
        input: &[u8],
        width: u8,
        layout: super::Layout,
        output: &mut [T],
    ) -> crate::codec::Result<usize> {
        unpack_selected(input, width, layout, output)
    }
}

pub(super) fn select_unpacker<T: Word>() -> Option<super::Unpacker<T>> {
    if matches!(T::BITS, 32 | 64) && Avx2::detect().is_some() {
        Some(unpack_selected::<T>)
    } else if matches!(T::BITS, 16 | 32 | 64) {
        Some(unpack_sse2::<T>)
    } else {
        None
    }
}

// This private function is reachable through the checked selector or an Avx2
// capability. Both establish AVX2 support once; vertical layouts use mandatory
// SSE2. Streams need no repeated detection.
#[inline]
fn unpack_selected<T: Word>(
    input: &[u8],
    width: u8,
    layout: super::Layout,
    output: &mut [T],
) -> crate::codec::Result<usize> {
    // Wide u64 values use horizontal wire bits for both layout labels.
    if T::BITS == 64 && (33..=63).contains(&width) && output.len() == 128 {
        let len = 16 * usize::from(width);
        let input = input.get(..len).ok_or(crate::codec::Error::Truncated)?;
        let output: &mut [T; 128] = output.try_into().unwrap();
        // SAFETY: the selector proves AVX2, sealed Word identifies u64, and
        // both input and output spans are exact.
        unsafe { wide_full_block::unpack(input, width, output) };
        return Ok(len);
    }
    if layout == super::Layout::Vertical128 {
        return unpack_sse2(input, width, layout, output);
    }
    let supported = match (T::BITS, layout) {
        (32, super::Layout::Horizontal) => (1..=31).contains(&width),
        (64, super::Layout::Horizontal) => matches!(width, 9 | 10),
        _ => false,
    };
    if !supported {
        return super::unpack_portable(input, width, layout, output);
    }
    let len = super::packed_len::<T>(output.len(), width, layout)?;
    let input = input.get(..len).ok_or(crate::codec::Error::Truncated)?;
    // SAFETY: the checked selector or Avx2 capability establishes AVX2
    // support. SSE2 is mandatory for the x86_64 vertical kernels.
    // Word is sealed: BITS identifies the concrete u32/u64 representation.
    // The exclusive borrow supplies initialized, aligned output storage;
    // the exact required input span was checked immediately above.
    unsafe {
        if T::BITS == 64 {
            let output =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<u64>(), output.len());
            match width {
                9 => unpack_short64::<9>(input, output),
                10 => unpack_short64::<10>(input, output),
                _ => unreachable!(),
            }
        } else {
            let output =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<u32>(), output.len());
            match width {
                1 => unpack_narrow32::<1>(input, output),
                2 => unpack_narrow32::<2>(input, output),
                3 => unpack_narrow32::<3>(input, output),
                4 => unpack_narrow32::<4>(input, output),
                5 => unpack_narrow32::<5>(input, output),
                6 => unpack_narrow32::<6>(input, output),
                7 => unpack_narrow32::<7>(input, output),
                _ => {
                    macro_rules! remaining_widths {
                        ($($b:literal),*) => {match width { $($b => unpack_horizontal32::<$b>(input,output),)* _=>unreachable!() }};
                    }
                    remaining_widths!(
                        8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                        27, 28, 29, 30, 31
                    );
                }
            }
        }
    }
    Ok(len)
}

fn shuffle32<const B: usize>(carry: bool) -> [u8; 32] {
    let mut indices = [0x80; 32];
    for lane in 0..8 {
        let local_bit = (lane % 4) * B + (lane / 4) * (4 * B % 8);
        if carry {
            if local_bit % 8 + B > 32 {
                indices[lane * 4] = (local_bit / 8 + 4) as u8;
            }
        } else {
            for byte in 0..4 {
                indices[lane * 4 + byte] = (local_bit / 8 + byte) as u8;
            }
        }
    }
    indices
}

/// Safety: AVX2 and at least16+B/2 initialized bytes at source. B is8..31.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn horizontal32_group<const B: usize>(source: *const u8) -> __m256i {
    let low_indices = shuffle32::<B>(false);
    let high_indices = shuffle32::<B>(true);
    // SAFETY: the caller supplies the complete overlapping16-byte windows;
    // index arrays each contain32 initialized bytes and permit unaligned loads.
    let (raw, low_indices, high_indices) = unsafe {
        (
            _mm256_set_m128i(
                _mm_loadu_si128(source.add(B / 2).cast::<__m128i>()),
                _mm_loadu_si128(source.cast::<__m128i>()),
            ),
            _mm256_loadu_si256(low_indices.as_ptr().cast::<__m256i>()),
            _mm256_loadu_si256(high_indices.as_ptr().cast::<__m256i>()),
        )
    };
    let shifts = _mm256_setr_epi32(
        0,
        (B % 8) as i32,
        (2 * B % 8) as i32,
        (3 * B % 8) as i32,
        (4 * B % 8) as i32,
        (5 * B % 8) as i32,
        (6 * B % 8) as i32,
        (7 * B % 8) as i32,
    );
    let mut decoded = _mm256_srlv_epi32(_mm256_shuffle_epi8(raw, low_indices), shifts);
    if B > 25 {
        let high = _mm256_shuffle_epi8(raw, high_indices);
        let carry = _mm256_sllv_epi32(high, _mm256_sub_epi32(_mm256_set1_epi32(32), shifts));
        decoded = _mm256_or_si256(decoded, carry);
    }
    _mm256_and_si256(decoded, _mm256_set1_epi32((u32::MAX >> (32 - B)) as i32))
}

/// Safety: AVX2 and the exact meaningful input span for the output count.
#[target_feature(enable = "avx2")]
unsafe fn unpack_horizontal32<const B: usize>(input: &[u8], output: &mut [u32]) {
    let window = 16 + B / 2;
    let groups = if input.len() >= window {
        ((input.len() - window) / B + 1).min(output.len() / 8)
    } else {
        0
    };
    for group in 0..groups {
        // SAFETY: groups was bounded by both the complete readable window
        // and eight initialized writable output slots. Loads may overlap
        // the next meaningful group, never the caller's input boundary.
        unsafe {
            let value = horizontal32_group::<B>(input.as_ptr().add(group * B));
            _mm256_storeu_si256(output.as_mut_ptr().add(group * 8).cast::<__m256i>(), value);
        }
    }
    let mut offset = groups * B;
    for values in output[groups * 8..].chunks_mut(8) {
        let len = (values.len() * B).div_ceil(8);
        let mut bytes = [0u8; 32];
        bytes[..len].copy_from_slice(&input[offset..offset + len]);
        // SAFETY: the initialized local array covers every load in the
        // helper. Full output chunks have eight slots; a partial chunk is
        // decoded into initialized scratch before copying only valid values.
        unsafe {
            let value = horizontal32_group::<B>(bytes.as_ptr());
            if values.len() == 8 {
                _mm256_storeu_si256(values.as_mut_ptr().cast::<__m256i>(), value);
            } else {
                let mut scratch = [0u32; 8];
                _mm256_storeu_si256(scratch.as_mut_ptr().cast::<__m256i>(), value);
                values.copy_from_slice(&scratch[..values.len()]);
            }
        }
        offset += len;
    }
}

/// Decode eight horizontal values from exactly B bytes, for B in 1..=7.
///
/// Safety: AVX2 support must be established by the selector. Exact input
/// length and output capacity must be validated by its bounded wrapper.
#[target_feature(enable = "avx2")]
unsafe fn unpack_narrow32<const B: usize>(input: &[u8], output: &mut [u32]) {
    let count = output.len() / 8 * 8;
    let (values, tail) = output.split_at_mut(count);
    let (bytes, last) = input.split_at(count / 8 * B);
    let positions = _mm256_setr_epi32(
        0,
        B as i32,
        (2 * B) as i32,
        (3 * B) as i32,
        (4 * B) as i32,
        (5 * B) as i32,
        (6 * B) as i32,
        (7 * B) as i32,
    );
    let shifts = _mm256_and_si256(positions, _mm256_set1_epi32(31));
    let high_lanes = _mm256_cmpgt_epi32(positions, _mm256_set1_epi32(31));
    let carry_shifts = _mm256_sub_epi32(_mm256_set1_epi32(32), shifts);
    let mask = _mm256_set1_epi32((1 << B) - 1);
    for (bytes, values) in bytes.chunks_exact(B).zip(values.chunks_exact_mut(8)) {
        let mut low = [0u8; 4];
        low[..B.min(4)].copy_from_slice(&bytes[..B.min(4)]);
        let low = _mm256_set1_epi32(u32::from_le_bytes(low) as i32);
        let decoded = if B <= 4 {
            _mm256_srlv_epi32(low, shifts)
        } else {
            let mut high = [0u8; 4];
            high[..B - 4].copy_from_slice(&bytes[4..]);
            let high = _mm256_set1_epi32(u32::from_le_bytes(high) as i32);
            let words = _mm256_blendv_epi8(low, high, high_lanes);
            let main = _mm256_srlv_epi32(words, shifts);
            // Shifts >=32 produce zero. The final mask removes all carry
            // bits except the value straddling the low/high word boundary.
            _mm256_or_si256(main, _mm256_sllv_epi32(high, carry_shifts))
        };
        // SAFETY: the exact output chunk owns eight initialized u32 slots,
        // enough for one unaligned 32-byte write, with no aliasing input.
        unsafe {
            _mm256_storeu_si256(
                values.as_mut_ptr().cast::<__m256i>(),
                _mm256_and_si256(decoded, mask),
            );
        }
    }
    super::scalar_unpack(last, B as u8, super::Layout::Horizontal, tail);
}

/// Decode groups of eight narrow values using two four-lane shifts.
///
/// Safety: the caller must establish AVX2 support. Input length must be
/// ceil(output.len()*B/8), already checked by the bounded public wrapper.
/// B is 9 or 10.
#[target_feature(enable = "avx2")]
unsafe fn unpack_short64<const B: usize>(input: &[u8], output: &mut [u64]) {
    let full = output.len() / 8 * 8;
    let (values, tail) = output.split_at_mut(full);
    let (bytes, last) = input.split_at(full / 8 * B);
    let shifts = _mm256_setr_epi64x(0, B as i64, (2 * B) as i64, (3 * B) as i64);
    let mask = _mm256_set1_epi64x((1 << B) - 1);
    for (bytes, values) in bytes.chunks_exact(B).zip(values.chunks_exact_mut(8)) {
        let low = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let extra = if B == 9 {
            u64::from(bytes[8])
        } else {
            u64::from(u16::from_le_bytes([bytes[8], bytes[9]]))
        };
        let high = (low >> (4 * B)) | (extra << (64 - 4 * B));
        let a = _mm256_and_si256(
            _mm256_srlv_epi64(_mm256_set1_epi64x(low as i64), shifts),
            mask,
        );
        let b = _mm256_and_si256(
            _mm256_srlv_epi64(_mm256_set1_epi64x(high as i64), shifts),
            mask,
        );
        // SAFETY: chunks_exact_mut(8) proves eight initialized u64 slots,
        // exclusively borrowed. Each unaligned store writes four slots.
        unsafe {
            _mm256_storeu_si256(values.as_mut_ptr().cast::<__m256i>(), a);
            _mm256_storeu_si256(values.as_mut_ptr().add(4).cast::<__m256i>(), b);
        }
    }
    for (i, value) in tail.iter_mut().enumerate() {
        let offset = i * B / 8;
        *value = u64::from(u16::from_le_bytes([last[offset], last[offset + 1]]) >> (i * B % 8))
            & ((1 << B) - 1);
    }
}

#[cfg(test)]
mod wide_tests {
    use super::*;
    use crate::codec::{Error, Layout};

    #[test]
    fn avx2_generated_wide_exact_unaligned() {
        let Some(avx2) = Avx2::detect() else {
            assert!(!cfg!(miri), "run this Miri test with AVX2 enabled");
            return;
        };
        for width in 33..=63 {
            let len = 16 * usize::from(width);
            let storage = vec![0xffu8; len + 1].into_boxed_slice();
            let input = &storage[1..];
            let mask = u64::MAX >> (64 - width);
            for layout in [Layout::Horizontal, Layout::Vertical128] {
                let mut output = [0xdeadbeefu64; 130];
                assert_eq!(
                    avx2.unpack(input, width, layout, &mut output[1..129]),
                    Ok(len)
                );
                assert_eq!(output[1..129], [mask; 128]);
                assert_eq!([output[0], output[129]], [0xdeadbeef; 2]);
                assert_eq!(
                    avx2.unpack(&input[..len - 1], width, layout, &mut output[1..129]),
                    Err(Error::Truncated)
                );
            }
        }
    }

    #[test]
    fn avx2_wide52_exact_unaligned_and_truncated() {
        let Some(avx2) = Avx2::detect() else {
            if cfg!(miri) {
                panic!("run this Miri test with AVX2 enabled");
            }
            return;
        };
        const SENTINEL: u64 = 0xa55aa55aa55aa55a;
        for offset in 0..8 {
            // The allocation ends at the last meaningful byte, including when
            // the start is unaligned. No unused capacity hides an overread.
            let input: Box<[u8]> = (0..offset + 832)
                .map(|i| (i as u8).wrapping_mul(37).wrapping_add(0xa5))
                .collect();
            let input = &input[offset..];
            for layout in [Layout::Horizontal, Layout::Vertical128] {
                let mut expected = [0u64; 128];
                super::super::unpack_portable(input, 52, layout, &mut expected).unwrap();
                let mut output = [SENTINEL; 130];
                assert_eq!(avx2.unpack(input, 52, layout, &mut output[1..129]), Ok(832));
                assert_eq!(&output[1..129], &expected);
                assert_eq!([output[0], output[129]], [SENTINEL; 2]);
                output.fill(SENTINEL);
                for end in 0..832 {
                    assert_eq!(
                        avx2.unpack(&input[..end], 52, layout, &mut output[1..129]),
                        Err(Error::Truncated)
                    );
                }
                assert_eq!(output, [SENTINEL; 130]);
            }
        }
    }
}
