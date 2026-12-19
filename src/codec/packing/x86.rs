use crate::codec::x86::{load128, load256, store128, store256};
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
        return super::pack_portable::<T, true>(input, width, layout, output);
    }
    let len = super::packed_len::<T>(input.len(), width, layout)?;
    let output = output
        .get_mut(..len)
        .ok_or(crate::codec::Error::InsufficientOutput)?;
    // SAFETY: the selector established AVX2.
    let valid = unsafe {
        match width {
            1 => pack_horizontal32::<T, 1>(input, output),
            2 => pack_horizontal32::<T, 2>(input, output),
            4 => pack_horizontal32::<T, 4>(input, output),
            8 => pack_horizontal32::<T, 8>(input, output),
            16 => pack_horizontal32::<T, 16>(input, output),
            _ => {
                macro_rules! remaining_widths {
                    ($($b:literal),*) => {match width {$($b=>pack_horizontal_general32::<T,$b>(input,output),)* _=>unreachable!()}};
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

#[inline]
#[target_feature(enable = "avx2")]
fn horizontal_shifts<const B: usize>() -> __m256i {
    _mm256_setr_epi32(
        0,
        (B % 8) as i32,
        (2 * B % 8) as i32,
        (3 * B % 8) as i32,
        (4 * B % 8) as i32,
        (5 * B % 8) as i32,
        (6 * B % 8) as i32,
        (7 * B % 8) as i32,
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack_words32<const B: usize>(values: __m256i, output: &mut [u8]) {
    let masks = const { pack32_shuffles::<B>() };
    let values = _mm256_and_si256(values, _mm256_set1_epi32((u32::MAX >> (32 - B)) as i32));
    let shifts = horizontal_shifts::<B>();
    let shifted = _mm256_sllv_epi32(values, shifts);
    let mut packed = _mm256_shuffle_epi8(shifted, load256(&masks[0]));
    if !B.is_multiple_of(8) {
        packed = _mm256_or_si256(packed, _mm256_shuffle_epi8(shifted, load256(&masks[1])));
    }
    if B > 25 {
        let carry = _mm256_srlv_epi32(values, _mm256_sub_epi32(_mm256_set1_epi32(32), shifts));
        packed = _mm256_or_si256(packed, _mm256_shuffle_epi8(carry, load256(&masks[2])));
    }
    let low = _mm256_castsi256_si128(packed);
    let mut high = _mm256_extracti128_si256::<1>(packed);
    if !B.is_multiple_of(2) {
        let mut boundary = [0x80u8; 32];
        boundary[0] = (B / 2) as u8;
        let shared = _mm256_shuffle_epi8(packed, load256(&boundary));
        high = _mm_or_si128(high, _mm256_castsi256_si128(shared));
    }
    // The stores overlap. Merge their shared byte above before replacing lookahead.
    store128(output, low);
    store128(&mut output[B / 2..], high);
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack_general32_group<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> __m256i {
    let a = load256(input);
    if B < 8 {
        let b = load256(&input[8..]);
        let c = load256(&input[16..]);
        let d = load256(&input[24..]);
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
        // Four adjacent fields compose one 4*B-bit value.
        match B {
            3 => pack_words32::<12>(fields, output),
            5 => pack_words32::<20>(fields, output),
            6 => pack_words32::<24>(fields, output),
            7 => pack_words32::<28>(fields, output),
            _ => unreachable!(),
        }
        validation
    } else {
        pack_words32::<B>(a, output);
        a
    }
}

#[target_feature(enable = "avx2")]
fn pack_horizontal_general32<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
    let count = if B < 8 { 32 } else { 8 };
    let bytes_per_group = count * B / 8;
    let window = 16 + bytes_per_group / 2;
    let mut validation = _mm256_setzero_si256();
    let mut remaining = output;
    let mut input = input;
    while remaining.len() >= window && input.len() >= count {
        let all = pack_general32_group::<T, B>(&input[..count], &mut remaining[..window]);
        validation = _mm256_or_si256(validation, all);
        remaining = &mut remaining[bytes_per_group..];
        input = &input[count..];
    }
    for (tail, out) in input
        .chunks(count)
        .zip(remaining.chunks_mut(bytes_per_group))
    {
        let mut padded = [T::default(); 32];
        padded[..tail.len()].copy_from_slice(tail);
        let mut bytes = [0u8; 32];
        let all = pack_general32_group::<T, B>(&padded, &mut bytes);
        validation = _mm256_or_si256(validation, all);
        out.copy_from_slice(&bytes[..out.len()]);
    }
    let too_wide = _mm256_srl_epi32(validation, _mm_cvtsi32_si128(B as i32));
    _mm256_testz_si256(too_wide, too_wide) != 0
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack_horizontal32_group<T: Word, const B: usize>(input: &[T; 32], output: &mut [u8]) -> __m256i {
    let [a, b, c, d] = [
        load256(input),
        load256(&input[8..]),
        load256(&input[16..]),
        load256(&input[24..]),
    ];
    let validation = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
    let first = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(a, b));
    let second = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(c, d));
    // Saturating narrowing is exact for valid inputs. Validate the original vectors.
    if B == 16 {
        store256(output, first);
        store256(&mut output[32..], second);
    } else {
        let bytes = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(first, second));
        if B == 8 {
            store256(output, bytes);
        } else {
            let pairs =
                _mm256_maddubs_epi16(bytes, _mm256_set1_epi16((1 | ((1 << B) << 8)) as i16));
            if B == 4 {
                let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(
                    pairs,
                    _mm256_setzero_si256(),
                ));
                store128(output, _mm256_castsi256_si128(packed));
            } else {
                let fours = _mm256_madd_epi16(pairs, _mm256_set1_epi32(1 | ((1 << (2 * B)) << 16)));
                let shuffle = _mm256_setr_epi8(
                    0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
                    -128, 0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
                    -128, -128,
                );
                let shuffled = _mm256_shuffle_epi8(fours, shuffle);
                let packed = _mm_unpacklo_epi32(
                    _mm256_castsi256_si128(shuffled),
                    _mm256_extracti128_si256::<1>(shuffled),
                );
                if B == 2 {
                    output[..8].copy_from_slice(&_mm_cvtsi128_si64(packed).to_le_bytes());
                } else {
                    let pairs = _mm_and_si128(
                        _mm_or_si128(packed, _mm_srli_epi16::<4>(packed)),
                        _mm_set1_epi16(255),
                    );
                    let packed = _mm_packus_epi16(pairs, _mm_setzero_si128());
                    output[..4].copy_from_slice(&_mm_cvtsi128_si32(packed).to_le_bytes());
                }
            }
        }
    }
    validation
}

#[target_feature(enable = "avx2")]
fn pack_horizontal32<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
    let groups = input.len() / 32;
    let mut validation = _mm256_setzero_si256();
    for (values, bytes) in input
        .as_chunks::<32>()
        .0
        .iter()
        .zip(output.chunks_exact_mut(4 * B))
    {
        let all = pack_horizontal32_group::<T, B>(values, bytes);
        validation = _mm256_or_si256(validation, all);
    }
    let tail = &input[groups * 32..];
    if !tail.is_empty() {
        let mut values = [T::default(); 32];
        values[..tail.len()].copy_from_slice(tail);
        let mut bytes = [0u8; 64];
        let all = pack_horizontal32_group::<T, B>(&values, &mut bytes);
        validation = _mm256_or_si256(validation, all);
        let target = &mut output[groups * 4 * B..];
        target.copy_from_slice(&bytes[..target.len()]);
    }
    let too_wide = _mm256_srl_epi32(validation, _mm_cvtsi32_si128(B as i32));
    _mm256_testz_si256(too_wide, too_wide) != 0
}

pub(super) fn pack_vertical<T: Word>(input: &[T], width: u8, output: &mut [u8]) -> bool {
    // SAFETY: SSE2 is mandatory on x86-64.
    unsafe { vertical_widths!(pack_vertical16, pack_vertical32, input, output, width).unwrap() }
}

#[target_feature(enable = "sse2")]
fn pack_vertical16<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
    let input: &[T; 128] = input.try_into().unwrap();
    let output: &mut [[u8; 16]; B] = output.as_chunks_mut().0.try_into().unwrap();
    let zero = _mm_setzero_si128();
    let mut words = [zero; 16];
    let mut validation = zero;
    rows!(16, |row| {
        let value = load128(&input[row * 8..]);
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
    for (row, word) in output.iter_mut().zip(words) {
        store128(row, word);
    }
    B == 16
        || _mm_movemask_epi8(_mm_cmpeq_epi16(
            _mm_srl_epi16(validation, _mm_cvtsi32_si128(B as i32)),
            zero,
        )) == 0xffff
}

#[target_feature(enable = "sse2")]
fn unpack_vertical16<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    let output: &mut [T; 128] = output.try_into().unwrap();
    let input: &[[u8; 16]; B] = input.as_chunks().0.try_into().unwrap();
    let mask = _mm_set1_epi16((u16::MAX >> (16 - B)) as i16);
    rows!(16, |row| {
        let bit = row * B;
        let low = load128(&input[bit / 16]);
        let mut value = _mm_srl_epi16(low, _mm_cvtsi32_si128((bit % 16) as i32));
        if bit % 16 + B > 16 {
            let high = load128(&input[bit / 16 + 1]);
            value = _mm_or_si128(
                value,
                _mm_sll_epi16(high, _mm_cvtsi32_si128((16 - bit % 16) as i32)),
            );
        }
        store128(&mut output[row * 8..], _mm_and_si128(value, mask));
    });
}

#[target_feature(enable = "sse2")]
fn pack_vertical32<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
    let input: &[T; 128] = input.try_into().unwrap();
    let output: &mut [[u8; 16]; B] = output.as_chunks_mut().0.try_into().unwrap();
    let zero = _mm_setzero_si128();
    let mut words = [zero; 32];
    let mut validation = zero;
    let mut overflow = zero;
    rows!(32, |row| {
        let low = load128(&input[row * 4..]);
        let value = if T::BITS == 64 {
            let high = load128(&input[row * 4 + 2..]);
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
    for (row, word) in output.iter_mut().zip(&words) {
        store128(row, *word);
    }
    let too_wide = _mm_or_si128(
        overflow,
        _mm_srl_epi32(validation, _mm_cvtsi32_si128(B as i32)),
    );
    _mm_movemask_epi8(_mm_cmpeq_epi32(too_wide, zero)) == 0xffff
}

#[target_feature(enable = "sse2")]
fn unpack_vertical32<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    let output: &mut [T; 128] = output.try_into().unwrap();
    let input: &[[u8; 16]; B] = input.as_chunks().0.try_into().unwrap();
    let zero = _mm_setzero_si128();
    rows!(32, |row| {
        let value = crate::codec::x86::vertical_row32(input, row);
        let dst = &mut output[row * 4..];
        if T::BITS == 64 {
            store128(dst, _mm_unpacklo_epi32(value, zero));
            store128(&mut dst[2..], _mm_unpackhi_epi32(value, zero));
        } else {
            store128(dst, value);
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
    // SAFETY: SSE2 is mandatory on x86-64.
    unsafe {
        vertical_widths!(unpack_vertical16, unpack_vertical32, input, output, width).unwrap()
    };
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

#[inline]
pub(super) fn select_unpacker<T: Word>() -> (super::Unpacker<T>, Option<Avx2>) {
    let avx2 = Avx2::detect();
    // u16 uses SSE2 unpacking even when AVX2 handles its exceptions.
    // u64 uses AVX2 unpacking but has no AVX2 exception merger.
    let unpack: super::Unpacker<T> = if avx2.is_some() && matches!(T::BITS, 32 | 64) {
        unpack_selected::<T>
    } else {
        unpack_sse2::<T>
    };
    (unpack, avx2.filter(|_| matches!(T::BITS, 16 | 32)))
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
    // SAFETY: the selector or capability established AVX2.
    unsafe {
        if T::BITS == 64 {
            match width {
                9 => unpack_short64::<T, 9>(input, output),
                10 => unpack_short64::<T, 10>(input, output),
                _ => unreachable!(),
            }
        } else {
            match width {
                1 => unpack_narrow32::<T, 1>(input, output),
                2 => unpack_narrow32::<T, 2>(input, output),
                3 => unpack_narrow32::<T, 3>(input, output),
                4 => unpack_narrow32::<T, 4>(input, output),
                5 => unpack_narrow32::<T, 5>(input, output),
                6 => unpack_narrow32::<T, 6>(input, output),
                7 => unpack_narrow32::<T, 7>(input, output),
                _ => {
                    macro_rules! remaining_widths {
                        ($($b:literal),*) => {match width { $($b => unpack_horizontal32::<T,$b>(input,output),)* _=>unreachable!() }};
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

#[inline]
#[target_feature(enable = "avx2")]
fn horizontal32_group<const B: usize>(source: &[u8]) -> __m256i {
    let low_indices = shuffle32::<B>(false);
    let high_indices = shuffle32::<B>(true);
    let raw = _mm256_set_m128i(load128(&source[B / 2..]), load128(source));
    let low_indices = load256(&low_indices);
    let high_indices = load256(&high_indices);
    let shifts = horizontal_shifts::<B>();
    let mut decoded = _mm256_srlv_epi32(_mm256_shuffle_epi8(raw, low_indices), shifts);
    if B > 25 {
        let high = _mm256_shuffle_epi8(raw, high_indices);
        let carry = _mm256_sllv_epi32(high, _mm256_sub_epi32(_mm256_set1_epi32(32), shifts));
        decoded = _mm256_or_si256(decoded, carry);
    }
    _mm256_and_si256(decoded, _mm256_set1_epi32((u32::MAX >> (32 - B)) as i32))
}

#[target_feature(enable = "avx2")]
fn unpack_horizontal32<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    let window = 16 + B / 2;
    let mut input = input;
    let mut output = output;
    while input.len() >= window && output.len() >= 8 {
        store256(&mut output[..8], horizontal32_group::<B>(&input[..window]));
        input = &input[B..];
        output = &mut output[8..];
    }
    // Pad only the groups whose overlapping loads would extend past the input.
    let (full, tail) = output.as_chunks_mut::<8>();
    for (bytes, out) in input.as_chunks::<B>().0.iter().zip(full.iter_mut()) {
        let mut padded = [0u8; 32];
        padded[..B].copy_from_slice(bytes);
        store256(out, horizontal32_group::<B>(&padded));
    }
    if !tail.is_empty() {
        let bytes = &input[full.len() * B..];
        let mut padded = [0u8; 32];
        padded[..bytes.len()].copy_from_slice(bytes);
        let mut scratch = [T::default(); 8];
        store256(&mut scratch, horizontal32_group::<B>(&padded));
        tail.copy_from_slice(&scratch[..tail.len()]);
    }
}

/// Decode eight horizontal values from exactly B bytes, for B in 1..=7.
#[target_feature(enable = "avx2")]
fn unpack_narrow32<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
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
    for (bytes, values) in bytes
        .as_chunks::<B>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<8>().0)
    {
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
        store256(values, _mm256_and_si256(decoded, mask));
    }
    super::unpack_short_tail::<T, B>(last, tail, T::from_u64);
}

/// Decode groups of eight narrow values using two four-lane shifts.
/// B is 9 or 10.
#[target_feature(enable = "avx2")]
fn unpack_short64<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    let full = output.len() / 8 * 8;
    let (values, tail) = output.split_at_mut(full);
    let (bytes, last) = input.split_at(full / 8 * B);
    let shifts = _mm256_setr_epi64x(0, B as i64, (2 * B) as i64, (3 * B) as i64);
    let mask = _mm256_set1_epi64x((1 << B) - 1);
    for (bytes, values) in bytes
        .as_chunks::<B>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<8>().0)
    {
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
        store256(values, a);
        store256(&mut values[4..], b);
    }
    for (i, value) in tail.iter_mut().enumerate() {
        let offset = i * B / 8;
        *value = T::from_u64(
            u64::from(u16::from_le_bytes([last[offset], last[offset + 1]]) >> (i * B % 8))
                & ((1 << B) - 1),
        );
    }
}
