//! Bounded horizontal unpacking fused with u64 Delta reconstruction.
use crate::codec::Word;
use core::arch::x86_64::*;

#[inline]
pub(super) fn plain_delta<T: Word>(
    _avx2: crate::codec::backend::Avx2,
    input: &[u8],
    width: u8,
    output: &mut [T],
    previous: u64,
) -> u64 {
    assert_eq!(T::BITS, 64);
    assert!(matches!(width, 9 | 10));
    assert_eq!(input.len(), (output.len() * usize::from(width)).div_ceil(8));
    // SAFETY: the private capability proves detected AVX2 support. The
    // sealed Word width proves u64 storage. Exact spans are checked above;
    // the input borrow and exclusively borrowed output cannot alias.
    unsafe {
        let output = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast(), output.len());
        match width {
            9 => decode::<9>(input, output, previous),
            10 => decode::<10>(input, output, previous),
            _ => unreachable!(),
        }
    }
}

/// Safety: AVX2 is enabled, B is 9 or 10, and input contains exactly the
/// packed bytes for output.len() initialized, exclusively borrowed u64 slots.
#[target_feature(enable = "avx2")]
unsafe fn decode<const B: usize>(input: &[u8], output: &mut [u64], mut previous: u64) -> u64 {
    let full = output.len() / 8 * 8;
    let (values, tail) = output.split_at_mut(full);
    let (bytes, last) = input.split_at(full / 8 * B);
    let shifts = _mm256_setr_epi64x(0, B as i64, (2 * B) as i64, (3 * B) as i64);
    let mask = _mm256_set1_epi64x((1 << B) - 1);
    let mut carry = _mm256_set1_epi64x(previous as i64);
    for (bytes, values) in bytes.chunks_exact(B).zip(values.chunks_exact_mut(8)) {
        let low = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let extra = if B == 9 {
            u64::from(bytes[8])
        } else {
            u64::from(u16::from_le_bytes([bytes[8], bytes[9]]))
        };
        let high = (low >> (4 * B)) | (extra << (64 - 4 * B));
        for (word, slots) in [low, high].into_iter().zip(values.chunks_exact_mut(4)) {
            let residual = _mm256_and_si256(
                _mm256_srlv_epi64(_mm256_set1_epi64x(word as i64), shifts),
                mask,
            );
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
    // At most seven residuals remain. Fixed indices expose constant byte
    // offsets and shifts instead of calculating them on every tail iteration.
    // For widths 9 and 10 each residual occupies exactly two bytes, which are
    // present whenever its guarded output index is present in the exact span.
    macro_rules! tail_values {
        ($($i:literal),*) => {$(
            if tail.len() > $i {
                let offset = $i * B / 8;
                // SAFETY: the exact input span has ceil(tail.len()*B/8)
                // bytes. B is 9 or 10, so this guarded residual occupies
                // two bytes starting at floor(i*B/8), both inside that span.
                // read_unaligned imposes no u16 alignment requirement.
                let packed = unsafe { last.as_ptr().add(offset).cast::<u16>().read_unaligned() };
                let residual = u64::from(u16::from_le(packed) >> ($i * B % 8))
                    & ((1 << B) - 1);
                previous = previous.wrapping_add(residual);
                tail[$i] = previous;
            }
        )*};
    }
    tail_values!(0, 1, 2, 3, 4, 5, 6);
    previous
}
