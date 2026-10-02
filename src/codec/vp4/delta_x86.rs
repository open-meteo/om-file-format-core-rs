//! Bounded horizontal unpacking fused with u64 Delta reconstruction.
use crate::codec::Word;
use core::arch::x86_64::*;

// This callback is selected once for horizontal u64 Delta streams.
#[inline]
pub(super) fn decode_block<T: Word>(
    avx2: crate::codec::backend::Avx2,
    input: &[u8],
    output: &mut [T],
    previous: u64,
) -> Option<crate::codec::Result<(usize, u64)>> {
    match input.first().copied()? {
        width @ (9 | 10) => Some(plain_block(avx2, input, width, output, previous)),
        0x8a if input.get(1) == Some(&3) && output.len() <= 64 => {
            Some(bitmap_delta::<T, 64>(avx2, input, 10, output, previous))
        }
        width @ 1..=32 => Some(decode_other(avx2, input, width, false, output, previous)),
        header @ 0x81..=0xa0
            if matches!(input.get(1), Some(1..=8)) && bitmap_fusion(header & 63, output.len()) =>
        {
            Some(decode_other(
                avx2,
                input,
                header & 63,
                true,
                output,
                previous,
            ))
        }
        _ => None,
    }
}

// Keep broad width/representation dispatch from enlarging the established
// short-stream fast path. The caller has classified an eligible block;
// parsing and span validation still happen here. ISA was selected upstream.
#[inline(never)]
fn decode_other<T: Word>(
    avx2: crate::codec::backend::Avx2,
    input: &[u8],
    width: u8,
    bitmap: bool,
    output: &mut [T],
    previous: u64,
) -> crate::codec::Result<(usize, u64)> {
    if !bitmap {
        plain_block(avx2, input, width, output, previous)
    } else if output.len() <= 64 {
        bitmap_delta::<T, 64>(avx2, input, width, output, previous)
    } else {
        bitmap_delta::<T, 128>(avx2, input, width, output, previous)
    }
}

#[inline]
fn plain_block<T: Word>(
    avx2: crate::codec::backend::Avx2,
    input: &[u8],
    width: u8,
    output: &mut [T],
    previous: u64,
) -> crate::codec::Result<(usize, u64)> {
    let end = 1 + super::bytes(output.len(), width);
    let wire = input.get(1..end).ok_or(crate::codec::Error::Truncated)?;
    Ok((end, plain_delta(avx2, wire, width, output, previous)))
}

// Several power-of-two unpackers beat patch scratch; keep that family on the
// existing path. The 9/10 unpackers also win for full bitmap blocks.
#[inline]
fn bitmap_fusion(width: u8, count: usize) -> bool {
    !width.is_power_of_two() && (!matches!(width, 9 | 10) || count <= 64)
}

// Exception expansion is independent of base width. Avoid multiplying each
// unpack kernel by every upper width; materialize validated patches once.
#[inline(always)]
fn bitmap_delta<T: Word, const N: usize>(
    _avx2: crate::codec::backend::Avx2,
    input: &[u8],
    width: u8,
    output: &mut [T],
    previous: u64,
) -> crate::codec::Result<(usize, u64)> {
    let block = super::parse_bitmap::<T>(input, width, output.len())?;
    let mut patches = [0u64; N];
    let patches = &mut patches[..output.len()];
    macro_rules! upper_widths { ($($e:literal),*) => { match block.e {
        $($e => super::merge_small::<u64, $e>(block.bitmap, block.upper, width, patches)?,)*
        _ => unreachable!(),
    }}; }
    if width == 10 && block.e == 3 {
        super::merge_small::<u64, 3>(block.bitmap, block.upper, 10, patches)?;
    } else {
        upper_widths!(1, 2, 3, 4, 5, 6, 7, 8);
    }
    assert_eq!(T::BITS, 64);
    // SAFETY: capability proves AVX2; sealed Word proves u64 storage. The parser
    // bounds the entire block, and patches and output have identical lengths.
    let carry = unsafe {
        let output = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast(), output.len());
        dispatch::<true>(block.low, width, output, previous, patches)
    };
    Ok((block.consumed, carry))
}

#[inline]
fn plain_delta<T: Word>(
    _avx2: crate::codec::backend::Avx2,
    input: &[u8],
    width: u8,
    output: &mut [T],
    previous: u64,
) -> u64 {
    assert_eq!(T::BITS, 64);
    assert!((1..=32).contains(&width));
    assert_eq!(input.len(), (output.len() * usize::from(width)).div_ceil(8));
    // SAFETY: the private capability proves detected AVX2 support. The
    // sealed Word width proves u64 storage. Exact spans are checked above;
    // the input borrow and exclusively borrowed output cannot alias.
    unsafe {
        let output = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast(), output.len());
        dispatch::<false>(input, width, output, previous, &[])
    }
}

// Width selection happens once per block; both representations share kernels.
/// Safety: AVX2 is available, width is 1..=32, input has exactly
/// ceil(output.len()*width/8) bytes, and PATCH implies equally sized patches.
#[inline]
unsafe fn dispatch<const PATCH: bool>(
    input: &[u8],
    width: u8,
    output: &mut [u64],
    previous: u64,
    patches: &[u64],
) -> u64 {
    // Keep the existing common widths ahead of the broad dispatch table.
    if width == 9 {
        return unsafe { decode::<9, PATCH>(input, output, previous, patches) };
    }
    if width == 10 {
        return unsafe { decode::<10, PATCH>(input, output, previous, patches) };
    }
    // SAFETY: the caller establishes AVX2 and exact input/output spans.
    unsafe { dispatch_other::<PATCH>(input, width, output, previous, patches) }
}

/// Safety: same width, span and patch invariants as `dispatch`; AVX2 is available.
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn dispatch_other<const PATCH: bool>(
    input: &[u8],
    width: u8,
    output: &mut [u64],
    previous: u64,
    patches: &[u64],
) -> u64 {
    macro_rules! widths { ($($b:literal),*) => { match width {
        $($b => unsafe { decode::<$b, PATCH>(input, output, previous, patches) },)*
        _ => unreachable!(),
    }}; }
    widths!(
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32
    )
}

// The callers supply constant-sized portions of an exact packed group.
#[inline(always)]
fn read_word(input: &[u8]) -> u64 {
    let mut bytes = [0u8; 8];
    bytes[..input.len()].copy_from_slice(input);
    u64::from_le_bytes(bytes)
}

/// Safety: AVX2 is enabled, B is 1..=32, and input contains exactly the
/// packed bytes for output.len() initialized, exclusively borrowed u64 slots.
#[target_feature(enable = "avx2")]
unsafe fn decode<const B: usize, const PATCH: bool>(
    input: &[u8],
    output: &mut [u64],
    mut previous: u64,
    patches: &[u64],
) -> u64 {
    if PATCH {
        assert_eq!(patches.len(), output.len());
    }
    let full = output.len() / 8 * 8;
    let (values, tail) = output.split_at_mut(full);
    let (bytes, last) = input.split_at(full / 8 * B);
    let mut carry = _mm256_set1_epi64x(previous as i64);
    for (group, (bytes, values)) in bytes
        .chunks_exact(B)
        .zip(values.chunks_exact_mut(8))
        .enumerate()
    {
        // SAFETY: a complete group contains exactly B bytes; B is 1..=32.
        let residuals = unsafe { extract_group::<B>(bytes) };
        for (half, (residual, slots)) in residuals
            .into_iter()
            .zip(values.chunks_exact_mut(4))
            .enumerate()
        {
            let residual = if PATCH {
                // SAFETY: each half covers four elements in a complete output
                // group. The entry assertion gives patches the same exact length.
                _mm256_or_si256(residual, unsafe {
                    _mm256_loadu_si256(patches.as_ptr().add(group * 8 + half * 4).cast())
                })
            } else {
                residual
            };
            // Scan each pair, then add the first pair's total to the second.
            let pairs = _mm256_add_epi64(residual, _mm256_slli_si256::<8>(residual));
            let cross = _mm256_blend_epi32::<0xf0>(
                _mm256_setzero_si256(),
                _mm256_permute4x64_epi64::<0x55>(pairs),
            );
            let sum = _mm256_add_epi64(_mm256_add_epi64(pairs, cross), carry);
            // SAFETY: this exact chunk owns four initialized u64 slots;
            // the unaligned store writes only those slots.
            unsafe { _mm256_storeu_si256(slots.as_mut_ptr().cast(), sum) };
            carry = _mm256_permute4x64_epi64::<0xff>(sum);
        }
    }
    previous = _mm256_extract_epi64::<0>(carry) as u64;
    // At most seven values remain. Each expansion has a constant byte span;
    // guarded indices prove the span exists, including sub-byte final values.
    macro_rules! tail_values {
        ($($i:literal),*) => {$(
            if tail.len() > $i {
                let offset = $i * B / 8;
                // SAFETY: this guarded value occupies exactly ceil((bit offset
                // + B)/8) bytes in the validated tail; no following padding is read.
                let packed = unsafe { tail_word::<B, $i>(last.as_ptr().add(offset)) };
                let residual = (packed >> ($i * B % 8)) & ((1 << B) - 1);
                let residual = if PATCH { residual | patches[full + $i] } else { residual };
                previous = previous.wrapping_add(residual);
                tail[$i] = previous;
            }
        )*};
    }
    tail_values!(0, 1, 2, 3, 4, 5, 6);
    previous
}

/// Safety: AVX2 is available, B is 1..=32, and input has exactly B bytes.
#[target_feature(enable = "avx2")]
unsafe fn extract_group<const B: usize>(input: &[u8]) -> [__m256i; 2] {
    if B > 16 {
        // SAFETY: B is 17..=32 and both windows fit the exact group.
        return unsafe {
            [
                extract_wide::<B, false>(input),
                extract_wide::<B, true>(input),
            ]
        };
    }
    let low = read_word(&input[..B.min(8)]);
    let high = if B == 16 {
        read_word(&input[8..])
    } else if B > 8 {
        (low >> (4 * B)) | (read_word(&input[8..]) << (64 - 4 * B))
    } else {
        low >> (4 * B)
    };
    let shifts = _mm256_setr_epi64x(0, B as i64, (2 * B) as i64, (3 * B) as i64);
    let mask = _mm256_set1_epi64x((1 << B) - 1);
    [low, high].map(|word| {
        _mm256_and_si256(
            _mm256_srlv_epi64(_mm256_set1_epi64x(word as i64), shifts),
            mask,
        )
    })
}

// Four values occupy at most 16 bytes. For the second half, use the final
// 16 bytes of the exact eight-value group; const shuffle indices compensate
// for preceding bits. Each lane assembles at most five bytes before shifting.
#[target_feature(enable = "avx2")]
unsafe fn extract_wide<const B: usize, const SECOND: bool>(input: &[u8]) -> __m256i {
    let offset = if SECOND { B - 16 } else { 0 };
    let start = if SECOND { 4 * B - offset * 8 } else { 0 };
    let mut shuffle = [-128i8; 32];
    let mut shifts = [0i64; 4];
    for lane in 0..4 {
        let bit = start + lane * B;
        shifts[lane] = (bit % 8) as i64;
        for byte in 0..(bit % 8 + B).div_ceil(8) {
            shuffle[lane * 8 + byte] = (bit / 8 + byte) as i8;
        }
    }
    // SAFETY: B is 17..=32; both windows stay within the exact B-byte group.
    // The local shuffle/shift arrays hold exactly 32 initialized bytes each.
    unsafe {
        let packed =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(input.as_ptr().add(offset).cast()));
        let gathered = _mm256_shuffle_epi8(packed, _mm256_loadu_si256(shuffle.as_ptr().cast()));
        _mm256_and_si256(
            _mm256_srlv_epi64(gathered, _mm256_loadu_si256(shifts.as_ptr().cast())),
            _mm256_set1_epi64x(((1u64 << B) - 1) as i64),
        )
    }
}

/// Read only the bytes occupied by a tail value. B <= 32 implies at most five.
/// Safety: input points to ceil((I*B%8+B)/8) accessible initialized bytes.
#[inline(always)]
unsafe fn tail_word<const B: usize, const I: usize>(input: *const u8) -> u64 {
    // SAFETY: each arm reads exactly the span established by the caller.
    unsafe {
        match (I * B % 8 + B).div_ceil(8) {
            1 => u64::from(*input),
            2 => u64::from(u16::from_le(input.cast::<u16>().read_unaligned())),
            3 => {
                u64::from(u16::from_le(input.cast::<u16>().read_unaligned()))
                    | (u64::from(*input.add(2)) << 16)
            }
            4 => u64::from(u32::from_le(input.cast::<u32>().read_unaligned())),
            5 => {
                u64::from(u32::from_le(input.cast::<u32>().read_unaligned()))
                    | (u64::from(*input.add(4)) << 32)
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::Error;

    fn put_bits(bytes: &mut [u8], index: usize, width: usize, value: u64) {
        for bit in 0..width {
            bytes[(index * width + bit) / 8] |=
                (((value >> bit) & 1) as u8) << ((index * width + bit) % 8);
        }
    }

    #[test]
    fn all_plain_widths_exact_tails_and_truncations() {
        let Some(avx2) = crate::codec::backend::Avx2::detect() else {
            return;
        };
        for width in 1..=32usize {
            for count in 1..=128usize {
                let mut wire = vec![0; 1 + (count * width).div_ceil(8)];
                wire[0] = width as u8;
                let mut carry = u64::MAX - 17;
                let expected: Vec<_> = (0..count)
                    .map(|i| {
                        let residual = (i as u64).wrapping_mul(0xa51b_397f) & ((1 << width) - 1);
                        put_bits(&mut wire[1..], i, width, residual);
                        carry = carry.wrapping_add(residual);
                        carry
                    })
                    .collect();
                for offset in 0..4 {
                    let mut input = vec![0; offset];
                    input.extend_from_slice(&wire);
                    let mut output = vec![0xface; count + 2];
                    assert_eq!(
                        decode_block(
                            avx2,
                            &input[offset..],
                            &mut output[1..count + 1],
                            u64::MAX - 17
                        )
                        .unwrap()
                        .unwrap(),
                        (wire.len(), carry)
                    );
                    assert_eq!(&output[1..count + 1], expected);
                    assert_eq!([output[0], output[count + 1]], [0xface; 2]);
                }
                for end in 1..wire.len() {
                    assert_eq!(
                        decode_block(avx2, &wire[..end], &mut vec![0u64; count], 0).unwrap(),
                        Err(Error::Truncated)
                    );
                }
            }
        }
    }

    #[test]
    fn bitmap_delta_exact_spans_tails_and_invalid_uppers() {
        let Some(avx2) = crate::codec::backend::Avx2::detect() else {
            return;
        };
        for count in 1usize..=64 {
            let positions: Vec<_> = (0..count)
                .filter(|i| i % 7 == 0 || *i == count - 1)
                .collect();
            let bitmap_len = count.div_ceil(8);
            let high_len = (positions.len() * 3).div_ceil(8);
            let low_start = 2 + bitmap_len + high_len;
            let mut wire = vec![0u8; low_start + (count * 10).div_ceil(8)];
            wire[..2].copy_from_slice(&[0x8a, 3]);
            let mut residuals: Vec<_> = (0..count).map(|i| (i as u64 * 317) & 1023).collect();
            for (rank, &position) in positions.iter().enumerate() {
                wire[2 + position / 8] |= 1 << (position % 8);
                let high = (rank % 7 + 1) as u64;
                put_bits(&mut wire[2 + bitmap_len..low_start], rank, 3, high);
                residuals[position] |= high << 10;
            }
            for (i, &value) in residuals.iter().enumerate() {
                put_bits(&mut wire[low_start..], i, 10, value & 1023);
            }
            let mut previous = u64::MAX - 19;
            let expected: Vec<_> = residuals
                .iter()
                .map(|v| {
                    previous = previous.wrapping_add(*v);
                    previous
                })
                .collect();
            for offset in 0..4 {
                let mut input = vec![0u8; offset + wire.len()];
                input[offset..].copy_from_slice(&wire);
                let mut output = vec![0xdeadbeefu64; count + 2];
                let result = decode_block(
                    avx2,
                    &input[offset..],
                    &mut output[1..count + 1],
                    u64::MAX - 19,
                )
                .unwrap()
                .unwrap();
                assert_eq!(result, (wire.len(), previous));
                assert_eq!(&output[1..count + 1], expected);
                assert_eq!((output[0], output[count + 1]), (0xdeadbeef, 0xdeadbeef));
            }
            for prefix in 2..wire.len() {
                let mut output = vec![0u64; count];
                assert_eq!(
                    decode_block(avx2, &wire[..prefix], &mut output, 0).unwrap(),
                    Err(Error::Truncated)
                );
            }
            let mut output = vec![0u64; count];
            wire[2 + bitmap_len] &= !7;
            assert_eq!(
                decode_block(avx2, &wire, &mut output, 0).unwrap(),
                Err(Error::InvalidEncoding)
            );
            if count & 7 != 0 {
                wire[2 + bitmap_len - 1] |= 0x80;
                assert_eq!(
                    decode_block(avx2, &wire, &mut output, 0).unwrap(),
                    Err(Error::InvalidEncoding)
                );
            }
        }
    }
    fn test_bitmap(
        avx2: crate::codec::backend::Avx2,
        input: &[u8],
        output: &mut [u64],
        previous: u64,
    ) -> crate::codec::Result<(usize, u64)> {
        bitmap_delta::<u64, 128>(avx2, input, input[0] & 63, output, previous)
    }

    fn check_stream(blocks: &[u8], residuals: &[u64]) {
        use crate::codec::{integer, vp4, Layout};
        let initial = u64::MAX - 19;
        let mut wire = vec![0; 10];
        let n = integer::encode_initial(initial, &mut wire).unwrap();
        wire.truncate(n);
        wire.extend_from_slice(blocks);
        let mut expected = vec![initial];
        let mut carry = initial;
        for &residual in residuals {
            carry = carry.wrapping_add(residual);
            expected.push(carry);
        }
        let mut output = vec![0; expected.len()];
        assert_eq!(
            vp4::decode(
                &wire,
                Layout::Horizontal,
                vp4::Transform::Delta,
                &mut output
            )
            .unwrap(),
            wire.len()
        );
        assert_eq!(output, expected);
    }

    #[test]
    fn mixed_stream_selection() {
        let mut wire = Vec::new();
        let mut residuals = Vec::new();
        // Alternate plain, fused bitmap and fallback bitmap blocks, carrying
        // wrapping sums through each transition and a final short block.
        for (width, upper, count) in [
            (9usize, 0usize, 128usize),
            (13, 3, 128),
            (8, 3, 128),
            (17, 0, 128),
            (10, 3, 128),
            (31, 8, 128),
            (3, 9, 128),
            (10, 3, 63),
        ] {
            wire.push(width as u8 | if upper != 0 { 0x80 } else { 0 });
            if upper != 0 {
                wire.push(upper as u8);
                let mut bitmap = vec![0; count.div_ceil(8)];
                bitmap[0] = 1;
                wire.extend(bitmap);
                let mut high = vec![0; upper.div_ceil(8)];
                put_bits(&mut high, 0, upper, 1);
                wire.extend(high);
            }
            let mut low = vec![0; (count * width).div_ceil(8)];
            for i in 0..count {
                let value = (i as u64 * 91771) & ((1 << width) - 1);
                put_bits(&mut low, i, width, value);
                residuals.push(value | if i == 0 && upper != 0 { 1 << width } else { 0 });
            }
            wire.extend(low);
        }
        check_stream(&wire, &residuals);
    }

    fn check_bitmap_case(width: usize, upper: usize, count: usize, truncate: bool) {
        let Some(avx2) = crate::codec::backend::Avx2::detect() else {
            return;
        };
        let positions: Vec<_> = (0..count)
            .filter(|i| i % 5 == 0 || *i == count - 1)
            .collect();
        let bitmap_len = count.div_ceil(8);
        let high_len = (positions.len() * upper).div_ceil(8);
        let low_start = 2 + bitmap_len + high_len;
        let mut wire = vec![0u8; low_start + (count * width).div_ceil(8)];
        wire[0] = 0x80 | width as u8;
        wire[1] = upper as u8;
        let mut residuals: Vec<_> = (0..count)
            .map(|i| (i as u64 * 91771) & ((1 << width) - 1))
            .collect();
        for (rank, &position) in positions.iter().enumerate() {
            wire[2 + position / 8] |= 1 << (position % 8);
            let value = 1 + (rank as u64 % ((1 << upper) - 1));
            put_bits(&mut wire[2 + bitmap_len..low_start], rank, upper, value);
            residuals[position] |= value << width;
        }
        for (i, &r) in residuals.iter().enumerate() {
            put_bits(&mut wire[low_start..], i, width, r & ((1 << width) - 1));
        }
        let mut previous = u64::MAX - 19;
        let expected: Vec<_> = residuals
            .iter()
            .map(|r| {
                previous = previous.wrapping_add(*r);
                previous
            })
            .collect();
        for offset in [0, 1, 3] {
            let mut input = vec![0u8; offset];
            input.extend_from_slice(&wire);
            let mut output = vec![0xfaceu64; count + 2];
            assert_eq!(
                test_bitmap(
                    avx2,
                    &input[offset..],
                    &mut output[1..count + 1],
                    u64::MAX - 19
                )
                .unwrap(),
                (wire.len(), previous)
            );
            assert_eq!(&output[1..count + 1], expected);
            assert_eq!([output[0], output[count + 1]], [0xface; 2]);
        }
        let mut fallback = vec![0u64; count];
        assert_eq!(
            super::super::decode_block(&wire, crate::codec::Layout::Horizontal, &mut fallback)
                .unwrap(),
            wire.len()
        );
        assert_eq!(fallback, residuals);
        check_stream(&wire, &residuals);
        if truncate {
            for end in 2..wire.len() {
                assert_eq!(
                    test_bitmap(avx2, &wire[..end], &mut vec![0u64; count], 0),
                    Err(Error::Truncated)
                );
            }
        }
        // Zero exception highs are forbidden in both the fused and fallback paths.
        let valid_high = wire[2 + bitmap_len];
        wire[2 + bitmap_len] &= !((1u16 << upper) - 1) as u8;
        assert_eq!(
            test_bitmap(avx2, &wire, &mut fallback, 0),
            Err(Error::InvalidEncoding)
        );
        wire[2 + bitmap_len] = valid_high;
        if count & 7 != 0 {
            wire[2 + bitmap_len - 1] |= 0x80;
            assert_eq!(
                test_bitmap(avx2, &wire, &mut fallback, 0),
                Err(Error::InvalidEncoding)
            );
        }
    }

    #[test]
    fn bitmap_all_base_and_upper_widths() {
        for width in 1..=32 {
            for upper in 1..=8 {
                for count in 1..=128 {
                    check_bitmap_case(
                        width,
                        upper,
                        count,
                        matches!(count, 1 | 7 | 8 | 63 | 64 | 127 | 128),
                    );
                }
            }
        }
    }

    #[test]
    fn fused_miri_boundaries() {
        for width in 1..=32 {
            for count in [1, 7, 8, 9, 63, 64, 127, 128] {
                check_bitmap_case(width, 3, count, false);
            }
        }
    }
}
