//! Bounded VP4 architecture kernels. SSE2 is the x86-64 deployment baseline.
use crate::codec::Word;
use core::arch::x86_64::*;

/// Widen the already loaded eight literal bytes into initialized u16 scratch.
#[inline]
pub(super) fn literal_highs<T: Word>(word: u64, high: &mut [T]) {
    assert_eq!(T::BITS, 16);
    let high: &mut [T; 8] = high.try_into().expect("exact eight-literal output");
    // SAFETY: Word is sealed, so its only 16-bit implementation is u16. The
    // exact slice contains eight initialized, exclusively borrowed elements.
    // SSE2 is mandatory on x86-64; the unaligned store needs no extra alignment.
    unsafe { widen_literals(word, high.as_mut_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "sse2")]
unsafe fn widen_literals(word: u64, high: *mut u16) {
    let bytes = _mm_cvtsi64_si128(word as i64);
    let widened = _mm_unpacklo_epi8(bytes, _mm_setzero_si128());
    // SAFETY: the caller provides exactly eight writable u16 elements.
    unsafe { _mm_storeu_si128(high.cast(), widened) }
}

/// Reconstruct four residuals at a time with a two-stage inclusive scan.
pub(super) fn reconstruct_u32<T: Word, const TRANSFORM: u8>(
    values: &mut [T],
    previous: u64,
) -> u64 {
    assert_eq!(T::BITS, 32);
    assert!((1..=3).contains(&TRANSFORM));
    // SAFETY: Word is sealed and its sole 32-bit implementation is u32. This
    // exclusively borrowed slice contains len initialized u32 elements. SSE2 is
    // mandatory on x86-64; the kernel accesses only complete groups and its tail.
    unsafe {
        scan_u32::<TRANSFORM>(values.as_mut_ptr().cast(), values.len(), previous as u32) as u64
    }
}

#[target_feature(enable = "sse2")]
unsafe fn scan_u32<const TRANSFORM: u8>(values: *mut u32, len: usize, mut previous: u32) -> u32 {
    let mut carry = _mm_set1_epi32(previous as i32);
    let mut i = 0;
    while len - i >= 4 {
        // SAFETY: this complete four-element group is in the initialized slice;
        // unaligned intrinsics impose no extra alignment requirement.
        let residual = unsafe { _mm_loadu_si128(values.add(i).cast()) };
        let mut sum = match TRANSFORM {
            1 => residual,
            2 => _mm_add_epi32(residual, _mm_set1_epi32(1)),
            3 => {
                let sign = _mm_sub_epi32(
                    _mm_setzero_si128(),
                    _mm_and_si128(residual, _mm_set1_epi32(1)),
                );
                _mm_xor_si128(_mm_srli_epi32::<1>(residual), sign)
            }
            _ => unreachable!(),
        };
        sum = _mm_add_epi32(sum, _mm_slli_si128::<4>(sum));
        sum = _mm_add_epi32(sum, _mm_slli_si128::<8>(sum));
        sum = _mm_add_epi32(sum, carry);
        // SAFETY: the same complete four-element range checked above.
        unsafe { _mm_storeu_si128(values.add(i).cast(), sum) };
        carry = _mm_shuffle_epi32::<255>(sum);
        i += 4;
    }
    previous = _mm_cvtsi128_si32(carry) as u32;
    while i < len {
        // SAFETY: i is in the initialized, exclusively borrowed slice.
        let value = unsafe { &mut *values.add(i) };
        previous = previous.wrapping_add(super::difference::<TRANSFORM>(u64::from(*value)) as u32);
        *value = previous;
        i += 1;
    }
    previous
}

/// Fuse plain vertical unpacking with Zigzag reconstruction for a full u32 block.
pub(super) fn plain_u32<T: Word, const B: usize, const AVX2: bool>(
    input: &[u8],
    values: &mut [T],
    previous: u64,
) -> u64 {
    assert_eq!(T::BITS, 32);
    assert!(matches!(B, 2 | 5 | 32));
    assert_eq!(input.len(), B * 16);
    assert_eq!(values.len(), 128);
    // SAFETY: the sealed Word width identifies u32 storage. The exact spans
    // contain B wire groups and 128 initialized, exclusively borrowed outputs.
    // SSE2 is mandatory on x86-64; AVX2=true is instantiated only by the
    // checked operation selector. The safe slice borrows cannot alias.
    unsafe {
        let kernel = if AVX2 {
            fused_u32_avx2::<B, false>
        } else {
            fused_u32_sse2::<B, false>
        };
        let values =
            core::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u32>(), values.len());
        kernel(input, values, previous as u32, &[], &[]) as u64
    }
}

/// Merge validated sparse exceptions before Zigzag reconstruction, without
/// storing and rereading the complete residual block.
pub(super) fn sparse_u32<T: Word, const AVX2: bool>(
    block: &super::Mode1<'_, '_, T>,
    values: &mut [T],
    previous: u64,
) -> u64 {
    assert_eq!(T::BITS, 32);
    assert_eq!(block.width, 2);
    assert_eq!(block.low.len(), 32);
    assert_eq!(values.len(), 128);
    // SAFETY: sealed Word identifies u32 storage, with exact low/output spans
    // above. The shared parser validated initialized high words and strictly
    // increasing positions below 128 before constructing Mode1. SSE2 is the
    // x86-64 baseline; AVX2=true comes only from the checked operation selector.
    // The exclusive output borrow cannot alias its inputs.
    unsafe {
        let high = core::slice::from_raw_parts(block.high.as_ptr().cast(), block.high.len());
        let kernel = if AVX2 {
            fused_u32_avx2::<2, true>
        } else {
            fused_u32_sse2::<2, true>
        };
        let values =
            core::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u32>(), values.len());
        kernel(block.low, values, previous as u32, high, block.positions) as u64
    }
}

// One arithmetic body is instantiated under both target features. A wrapper
// around the SSE2 function was not inlined by LLVM, so defining both contexts
// here is necessary to obtain VEX instructions on the selected AVX2 path.
macro_rules! fused_u32_rows {
    ($b:ident, $patch:ident, $input:ident, $output:ident, $previous:ident,
     $high:ident, $positions:ident; $($row:literal),*) => {{
    let mut carry = _mm_set1_epi32($previous as i32);
    let mask = _mm_set1_epi32((u32::MAX >> (32 - $b)) as i32);
    let mut exceptions = $high.iter().copied().zip($positions.iter().copied());
    let (mut next_high, mut next) = exceptions.next().unwrap_or((0, 128));
    // Literal rows expose fixed wire offsets and shifts to LLVM. This small
    // declarative expansion shares all arithmetic across the supported widths.
        $(
            let bit = $row * $b;
            // SAFETY: row < 32 ensures the complete low wire group is in B*16.
            let low = unsafe { _mm_loadu_si128($input.add(bit / 32 * 16).cast()) };
            let mut residual = _mm_srl_epi32(low, _mm_cvtsi32_si128((bit % 32) as i32));
            if bit % 32 + $b > 32 {
                // SAFETY: a crossing row ends inside the block's final wire bit,
                // so its next complete 16-byte group is also in the input span.
                let $high = unsafe { _mm_loadu_si128($input.add((bit / 32 + 1) * 16).cast()) };
                residual = _mm_or_si128(residual, _mm_sll_epi32($high, _mm_cvtsi32_si128((32 - bit % 32) as i32)));
            }
            residual = _mm_and_si128(residual, mask);
            if $patch {
                // Sorted positions make all other rows skip exception work.
                // The sentinel 128 is beyond the final row's last index.
                while usize::from(next) < ($row + 1) * 4 {
                    let lanes = _mm_setr_epi32($row * 4, $row * 4 + 1, $row * 4 + 2, $row * 4 + 3);
                    let marked = _mm_cmpeq_epi32(lanes, _mm_set1_epi32(i32::from(next)));
                    let upper = _mm_set1_epi32((next_high << $b) as i32);
                    residual = _mm_or_si128(residual, _mm_and_si128(marked, upper));
                    (next_high, next) = exceptions.next().unwrap_or((0, 128));
                }
            }
            let sign = _mm_srai_epi32::<31>(_mm_slli_epi32::<31>(residual));
            let mut sum = _mm_xor_si128(_mm_srli_epi32::<1>(residual), sign);
            sum = _mm_add_epi32(sum, _mm_slli_si128::<4>(sum));
            sum = _mm_add_epi32(sum, _mm_slli_si128::<8>(sum));
            sum = _mm_add_epi32(sum, carry);
            // SAFETY: 32 disjoint four-element rows exactly fill 128 outputs.
            unsafe { _mm_storeu_si128($output.add($row * 4).cast(), sum) };
            carry = _mm_shuffle_epi32::<255>(sum);
        )*
        _mm_cvtsi128_si32(carry) as u32
    }};
}

macro_rules! fused_u32_kernel {
    ($name:ident, $features:literal) => {
        #[target_feature(enable = $features)]
        unsafe fn $name<const B: usize, const PATCH: bool>(
            input: &[u8],
            output: &mut [u32],
            previous: u32,
            high: &[u32],
            positions: &[u8],
        ) -> u32 {
            // Keep slice borrows at the target-feature boundary so LLVM knows
            // output writes cannot change the packed input or exception words.
            let input = input.as_ptr();
            let output = output.as_mut_ptr();
            fused_u32_rows!(B, PATCH, input, output, previous, high, positions;
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)
        }
    };
}

fused_u32_kernel!(fused_u32_sse2, "sse2");
fused_u32_kernel!(fused_u32_avx2, "avx2");

pub(super) fn zigzag_u16<T: Word>(values: &mut [T], previous: u64) -> u64 {
    // Word is sealed: its sole 16-bit implementation is u16, including alignment.
    assert_eq!(T::BITS, 16);
    // SAFETY: the sealed-word check proves that the pointer addresses values.len()
    // initialized u16 elements exclusively borrowed by this slice. SSE2 is part
    // of the x86-64 baseline. The kernel performs only exact in-bounds accesses.
    unsafe {
        reconstruct(
            values.as_mut_ptr().cast::<u16>(),
            values.len(),
            previous as u16,
        ) as u64
    }
}

#[target_feature(enable = "sse2")]
unsafe fn reconstruct(values: *mut u16, len: usize, mut previous: u16) -> u16 {
    let mut i = 0;
    let mut carry = _mm_set1_epi16(previous as i16);
    while len - i >= 8 {
        // SAFETY: i..i+8 is inside the initialized, exclusively borrowed buffer;
        // the unaligned intrinsics do not impose SIMD alignment on that buffer.
        let residual = unsafe { _mm_loadu_si128(values.add(i).cast()) };
        let sign = _mm_srai_epi16::<15>(_mm_slli_epi16::<15>(residual));
        let mut sum = _mm_xor_si128(_mm_srli_epi16::<1>(residual), sign);
        // Inclusive scan in eight modulo-2^16 lanes. Byte shifts introduce zeros.
        sum = _mm_add_epi16(sum, _mm_slli_si128::<2>(sum));
        sum = _mm_add_epi16(sum, _mm_slli_si128::<4>(sum));
        sum = _mm_add_epi16(sum, _mm_slli_si128::<8>(sum));
        sum = _mm_add_epi16(sum, carry);
        // SAFETY: the same complete eight-element range validated above.
        unsafe { _mm_storeu_si128(values.add(i).cast(), sum) };
        carry = _mm_shuffle_epi32::<255>(_mm_shufflehi_epi16::<255>(sum));
        i += 8;
    }
    previous = _mm_extract_epi16::<7>(carry) as u16;
    while i < len {
        // SAFETY: i < len and the buffer is initialized and exclusively borrowed.
        let value = unsafe { &mut *values.add(i) };
        let difference = (*value >> 1) ^ 0u16.wrapping_sub(*value & 1);
        previous = previous.wrapping_add(difference);
        *value = previous;
        i += 1;
    }
    previous
}

pub(super) fn plain2<T: Word>(input: &[u8], values: &mut [T], previous: u64) -> u64 {
    assert_eq!(T::BITS, 16);
    assert_eq!(input.len(), 32);
    assert_eq!(values.len(), 128);
    // SAFETY: exact lengths above cover two 16-byte wire groups and 128 initialized
    // u16 outputs; the sealed Word check proves the output representation. SSE2 is
    // guaranteed by x86-64, and the two slice borrows cannot alias in safe callers.
    unsafe { plain2_sse2(input.as_ptr(), values.as_mut_ptr().cast(), previous as u16) as u64 }
}

#[target_feature(enable = "sse2")]
unsafe fn plain2_sse2(input: *const u8, output: *mut u16, previous: u16) -> u16 {
    let mut carry = _mm_set1_epi16(previous as i16);
    let mask = _mm_set1_epi16(3);
    for half in 0..2 {
        // SAFETY: each complete wire group is within the checked 32-byte input.
        let packed = unsafe { _mm_loadu_si128(input.add(half * 16).cast()) };
        macro_rules! local_prefix {
            ($shift:literal) => {{
                let residual = _mm_and_si128(_mm_srli_epi16::<$shift>(packed), mask);
                let sign = _mm_srai_epi16::<15>(_mm_slli_epi16::<15>(residual));
                let mut sum = _mm_xor_si128(_mm_srli_epi16::<1>(residual), sign);
                sum = _mm_add_epi16(sum, _mm_slli_si128::<2>(sum));
                sum = _mm_add_epi16(sum, _mm_slli_si128::<4>(sum));
                _mm_add_epi16(sum, _mm_slli_si128::<8>(sum))
            }};
        }
        macro_rules! pairs {
            ($(($first:literal, $second:literal)),*) => {$(
                let first = local_prefix!($first);
                let second = local_prefix!($second);
                let first_total = _mm_shuffle_epi32::<255>(_mm_shufflehi_epi16::<255>(first));
                // Form the pair's local prefixes before adding the stream
                // carry. Only the second row feeds the next pair's carry.
                let second = _mm_add_epi16(second, first_total);
                let first = _mm_add_epi16(first, carry);
                let second = _mm_add_epi16(second, carry);
                // SAFETY: each pair writes two disjoint eight-element rows
                // within the exact 128-element output.
                unsafe {
                    _mm_storeu_si128(output.add(half * 64 + $first * 4).cast(), first);
                    _mm_storeu_si128(output.add(half * 64 + $second * 4).cast(), second);
                }
                carry = _mm_shuffle_epi32::<255>(_mm_shufflehi_epi16::<255>(second));
            )*};
        }
        pairs!((0, 2), (4, 6), (8, 10), (12, 14));
    }
    _mm_extract_epi16::<7>(carry) as u16
}

/// Build low parts and an exception bitmap using the mandatory x86-64 baseline.
/// Compaction then visits only marked input positions, preserving their order.
pub(super) fn split_u32<T: Word>(
    values: &[T],
    b: u8,
    low: &mut [T; 128],
    high: &mut [T; 128],
    bitmap: &mut [u8; 16],
) -> usize {
    assert_eq!(T::BITS, 32);
    assert!(values.len() <= 128 && b < 32);
    bitmap.fill(0);
    // SAFETY: Word is sealed and its sole 32-bit member is u32. The input is
    // initialized for its stated length, and low has 128 exclusively borrowed
    // initialized elements. SSE2 is guaranteed by the x86-64 deployment baseline.
    unsafe {
        split_masks(
            values.as_ptr().cast(),
            values.len(),
            b,
            low.as_mut_ptr().cast(),
            bitmap,
        )
    };
    let mut k = 0;
    for (byte_index, &byte) in bitmap[..values.len().div_ceil(8)].iter().enumerate() {
        let mut marked = byte;
        while marked != 0 {
            let index = byte_index * 8 + marked.trailing_zeros() as usize;
            high[k] = T::from_u64(values[index].to_u64() >> b);
            k += 1;
            marked &= marked - 1;
        }
    }
    k
}

// The caller guarantees b < 32, len <= 128, initialized input for len values,
// disjoint writable low storage for 128 values, and a cleared bitmap.
#[target_feature(enable = "sse2")]
unsafe fn split_masks(input: *const u32, len: usize, b: u8, low: *mut u32, bitmap: &mut [u8; 16]) {
    let mask = if b == 0 { 0 } else { u32::MAX >> (32 - b) };
    let low_mask = _mm_set1_epi32(mask as i32);
    let zero = _mm_setzero_si128();
    let mut i = 0;
    while len - i >= 4 {
        // SAFETY: this complete group is within the checked input/output lengths;
        // unaligned intrinsics impose no SIMD alignment requirement on the slices.
        let value = unsafe { _mm_loadu_si128(input.add(i).cast()) };
        let lows = _mm_and_si128(value, low_mask);
        unsafe { _mm_storeu_si128(low.add(i).cast(), lows) };
        let uppers = _mm_andnot_si128(low_mask, value);
        let empty = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(uppers, zero))) as u8;
        bitmap[i / 8] |= ((!empty) & 15) << (i % 8);
        i += 4;
    }
    while i < len {
        // SAFETY: i is within both slices; each output is initialized before use.
        let value = unsafe { *input.add(i) };
        unsafe { *low.add(i) = value & mask };
        bitmap[i / 8] |= u8::from(value >> b != 0) << (i % 8);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::zigzag_u16;

    #[test]
    fn fused_u32_sse2_and_avx2_match_wire_math_and_exception_positions() {
        fn check<const B: usize, const PATCH: bool>() {
            let mut random = 0x1357_2468u32;
            for trial in 0..32 {
                let initial = [0u32, 1, 1 << 31, u32::MAX][trial % 4];
                let mut previous = initial;
                let mut wire = vec![0u8; 1 + B * 16];
                wire[0] = 0xa5;
                let mut high = Vec::new();
                let mut positions = Vec::new();
                let mut expected = [0xcafe_beefu32; 130];
                for i in 0..128 {
                    random ^= random << 13;
                    random ^= random >> 17;
                    random ^= random << 5;
                    let mut residual = random & (u32::MAX >> (32 - B));
                    for bit in 0..B {
                        let lane_bit = (i / 4) * B + bit;
                        let byte = 1 + (lane_bit / 32) * 16 + (i % 4) * 4 + (lane_bit % 32) / 8;
                        wire[byte] |= (((residual >> bit) & 1) as u8) << (lane_bit % 8);
                    }
                    let patch = match (trial / 4) % 4 {
                        0 => true,
                        1 => i % 2 == 0,
                        2 => i % 11 == 0,
                        _ => [0, 63, 64, 127].contains(&i),
                    };
                    if PATCH && patch {
                        let upper = 1 + random % u32::MAX.checked_shr(B as u32).unwrap_or(0);
                        high.push(upper);
                        positions.push(i as u8);
                        residual |= upper << B;
                    }
                    let delta = i64::from(residual >> 1) ^ -i64::from(residual & 1);
                    previous = (i64::from(previous) + delta) as u32;
                    expected[i + 1] = previous;
                }
                let mut sse2 = [0xcafe_beefu32; 130];
                // SAFETY: the wire contains exactly B*16 initialized bytes at
                // an unaligned offset. Both outputs own 128 initialized slots.
                // Generated exception positions are sorted and below128; every
                // upper is positive and fits32-B bits. SSE2 is the baseline.
                let last = unsafe {
                    super::fused_u32_sse2::<B, PATCH>(
                        &wire[1..],
                        &mut sse2[1..129],
                        initial,
                        &high,
                        &positions,
                    )
                };
                assert_eq!(last, previous);
                assert_eq!(sse2, expected);
                if crate::codec::backend::Avx2::detect().is_some() {
                    let mut avx2 = [0xcafe_beefu32; 130];
                    // SAFETY: same exact spans and parsed metadata as above,
                    // with AVX2 support established by the immediately prior check.
                    let last = unsafe {
                        super::fused_u32_avx2::<B, PATCH>(
                            &wire[1..],
                            &mut avx2[1..129],
                            initial,
                            &high,
                            &positions,
                        )
                    };
                    assert_eq!(last, previous);
                    assert_eq!(avx2, expected);
                }
            }
        }
        check::<2, false>();
        check::<5, false>();
        check::<32, false>();
        check::<2, true>();
    }

    #[test]
    fn fused_u32_wire_equations_and_stream_truncation() {
        use crate::codec::{integer, vp4, Error, Layout};
        for width in [2usize, 5, 32] {
            for initial in [0u32, 1, 1 << 31, u32::MAX] {
                let mut wire = vec![0u8; 5];
                let initial_len = integer::encode_initial(initial, &mut wire).unwrap();
                wire.truncate(initial_len);
                let mut expected = vec![initial];
                let mut previous = initial;
                let mut random = 0x1357_2468u32;
                for _ in 0..2 {
                    wire.push(width as u8);
                    let start = wire.len();
                    wire.resize(start + width * 16, 0);
                    for i in 0..128 {
                        random ^= random << 13;
                        random ^= random >> 17;
                        random ^= random << 5;
                        let residual = random & (u32::MAX >> (32 - width));
                        for bit in 0..width {
                            let lane_bit = (i / 4) * width + bit;
                            let byte =
                                start + (lane_bit / 32) * 16 + (i % 4) * 4 + (lane_bit % 32) / 8;
                            wire[byte] |= (((residual >> bit) & 1) as u8) << (lane_bit % 8);
                        }
                        let delta = i64::from(residual >> 1) ^ -i64::from(residual & 1);
                        previous = (i64::from(previous) + delta) as u32;
                        expected.push(previous);
                    }
                }
                // A short plain width-1 horizontal tail verifies the carry from
                // the fused block into the normal decoder and scalar scan tail.
                wire.extend_from_slice(&[1, 0b101]);
                for residual in [1u32, 0, 1] {
                    previous = previous.wrapping_sub(residual);
                    expected.push(previous);
                }
                for end in 0..=wire.len() {
                    let mut output = vec![0xcafe_beef; expected.len() + 2];
                    let result = vp4::decode(
                        &wire[..end],
                        Layout::Vertical128,
                        vp4::Transform::Zigzag,
                        &mut output[1..expected.len() + 1],
                    );
                    assert_eq!(output[0], 0xcafe_beef);
                    assert_eq!(output[expected.len() + 1], 0xcafe_beef);
                    if end == wire.len() {
                        assert_eq!(result, Ok(end));
                        assert_eq!(output[1..expected.len() + 1], expected);
                    } else {
                        assert_eq!(result, Err(Error::Truncated));
                    }
                }
            }
        }
    }

    #[test]
    fn u32_scans_match_math_for_all_tails_and_wrapping_boundaries() {
        fn check<const TRANSFORM: u8>() {
            let mut random = 0x1357_2468u32;
            for len in 0..=257 {
                for initial in [0u32, 1, i32::MAX as u32, 1 << 31, u32::MAX - 1, u32::MAX] {
                    let mut actual = vec![0xcafe_beef; len + 2];
                    for (i, value) in actual[1..len + 1].iter_mut().enumerate() {
                        random ^= random << 13;
                        random ^= random >> 17;
                        random ^= random << 5;
                        *value = match i % 5 {
                            0 => 0,
                            1 => 1,
                            2 => u32::MAX,
                            _ => random,
                        };
                    }
                    let mut expected = actual.clone();
                    let mut previous = initial;
                    for value in &mut expected[1..len + 1] {
                        let delta = match TRANSFORM {
                            1 => i64::from(*value),
                            2 => i64::from(*value) + 1,
                            3 => i64::from(*value >> 1) ^ -i64::from(*value & 1),
                            _ => unreachable!(),
                        };
                        previous = (i64::from(previous) + delta) as u32;
                        *value = previous;
                    }
                    assert_eq!(
                        super::reconstruct_u32::<u32, TRANSFORM>(
                            &mut actual[1..len + 1],
                            u64::from(initial)
                        ),
                        u64::from(previous)
                    );
                    assert_eq!(actual, expected);
                }
            }
        }
        check::<1>();
        check::<2>();
        check::<3>();
    }

    #[test]
    fn split_u32_matches_math_with_unaligned_inputs_and_scratch_canaries() {
        let mut random = 0x7654_3210u32;
        for len in 0..=128 {
            for b in 0..32u8 {
                let mut input = vec![0u32; len + 1];
                let mut expected_low = [0xbeef_beef; 128];
                let mut expected_high = [0xcafe_cafe; 128];
                let mut expected_bitmap = [0u8; 16];
                let mask = if b == 0 { 0 } else { u32::MAX >> (32 - b) };
                let mut expected_count = 0;
                for i in 0..len {
                    random ^= random << 13;
                    random ^= random >> 17;
                    random ^= random << 5;
                    let value = if b == 0 {
                        random | 1
                    } else {
                        match i % 5 {
                            0 => 0,
                            1 => u32::MAX,
                            _ => random,
                        }
                    };
                    input[i + 1] = value;
                    expected_low[i] = value & mask;
                    if value >> b != 0 {
                        expected_high[expected_count] = value >> b;
                        expected_count += 1;
                        expected_bitmap[i / 8] |= 1 << (i % 8);
                    }
                }
                let mut low = [0xbeef_beef; 130];
                let mut high = [0xcafe_cafe; 130];
                let mut bitmap = [0xffu8; 16];
                let count = super::split_u32(
                    &input[1..len + 1],
                    b,
                    (&mut low[1..129]).try_into().unwrap(),
                    (&mut high[1..129]).try_into().unwrap(),
                    &mut bitmap,
                );
                assert_eq!(count, expected_count);
                assert_eq!(low[1..129], expected_low);
                assert_eq!(high[1..129], expected_high);
                assert_eq!(bitmap, expected_bitmap);
                assert_eq!([low[0], low[129]], [0xbeef_beef; 2]);
                assert_eq!([high[0], high[129]], [0xcafe_cafe; 2]);
            }
        }
    }

    #[test]
    fn fused_plain2_matches_wire_bit_equations() {
        let mut random = 0x7654_3210_1234_5678u64;
        for initial in [0u16, 1, 32767, 32768, 65534, 65535] {
            for _ in 0..32 {
                let mut wire = [0u8; 32];
                let mut expected = [0u16; 128];
                let mut previous = initial;
                for (i, value) in expected.iter_mut().enumerate() {
                    random ^= random << 13;
                    random ^= random >> 7;
                    random ^= random << 17;
                    let residual = (random & 3) as u8;
                    let bit = (i / 8) * 2;
                    let byte = (bit / 16) * 16 + (i % 8) * 2 + (bit % 16) / 8;
                    wire[byte] |= residual << (bit % 8);
                    let delta = ((residual >> 1) as i32) ^ -((residual & 1) as i32);
                    previous = (i32::from(previous) + delta) as u16;
                    *value = previous;
                }
                let mut unaligned = [0xa5u8; 33];
                unaligned[1..].copy_from_slice(&wire);
                let mut output = [0xfaceu16; 130];
                assert_eq!(
                    super::plain2(&unaligned[1..], &mut output[1..129], u64::from(initial)),
                    u64::from(previous)
                );
                assert_eq!(output[0], 0xface);
                assert_eq!(output[129], 0xface);
                assert_eq!(output[1..129], expected);
            }
        }
    }

    #[test]
    fn sse2_scan_matches_scalar_at_every_tail_and_wrapping_boundary() {
        let mut random = 0x1357_2468_7654_3210u64;
        for len in 0..=257 {
            for initial in [0u16, 1, 32767, 32768, 65534, 65535] {
                let mut actual = vec![0xabcd; len + 2];
                for (i, value) in actual[1..len + 1].iter_mut().enumerate() {
                    random ^= random << 13;
                    random ^= random >> 7;
                    random ^= random << 17;
                    *value = match i % 7 {
                        0 => 0,
                        1 => 1,
                        2 => u16::MAX,
                        3 => u16::MAX - 1,
                        _ => random as u16,
                    };
                }
                let mut scalar = actual.clone();
                let scalar_last =
                    super::super::zigzag_scalar(&mut scalar[1..len + 1], u64::from(initial));
                let mut expected = actual.clone();
                let mut previous = initial;
                for value in &mut expected[1..len + 1] {
                    let delta = ((*value >> 1) as i32) ^ -((*value & 1) as i32);
                    previous = (i32::from(previous) + delta) as u16;
                    *value = previous;
                }
                assert_eq!(
                    zigzag_u16(&mut actual[1..len + 1], u64::from(initial)),
                    u64::from(previous)
                );
                assert_eq!(actual, expected);
                assert_eq!(scalar, expected);
                assert_eq!(scalar_last, u64::from(previous));
            }
        }
    }
}
