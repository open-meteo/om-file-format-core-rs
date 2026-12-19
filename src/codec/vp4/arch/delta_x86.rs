//! Bounded horizontal unpacking fused with u64 Delta reconstruction.
use crate::codec::x86::{load128, load256, store256};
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
    avx2: crate::codec::backend::Avx2,
    input: &[u8],
    width: u8,
    output: &mut [T],
    previous: u64,
) -> crate::codec::Result<(usize, u64)> {
    let block = super::bitmap::parse_bitmap::<T>(input, width, output.len())?;
    let mut patches = [0u64; N];
    let patches = &mut patches[..output.len()];
    block.merge(width, patches)?;
    assert_eq!(T::BITS, 64);
    let carry = avx2.decode_delta::<T, true>(block.low, width, output, previous, patches);
    Ok((block.consumed, carry))
}

#[inline]
fn plain_delta<T: Word>(
    avx2: crate::codec::backend::Avx2,
    input: &[u8],
    width: u8,
    output: &mut [T],
    previous: u64,
) -> u64 {
    assert_eq!(T::BITS, 64);
    assert!((1..=32).contains(&width));
    assert_eq!(input.len(), (output.len() * usize::from(width)).div_ceil(8));
    avx2.decode_delta::<T, false>(input, width, output, previous, &[])
}

impl crate::codec::backend::Avx2 {
    #[inline]
    fn decode_delta<T: Word, const PATCH: bool>(
        self,
        input: &[u8],
        width: u8,
        output: &mut [T],
        previous: u64,
        patches: &[u64],
    ) -> u64 {
        // SAFETY: the receiver proves AVX2 for both plain and patched blocks.
        unsafe { dispatch::<T, PATCH>(input, width, output, previous, patches) }
    }
}

#[target_feature(enable = "avx2")]
fn dispatch<T: Word, const PATCH: bool>(
    input: &[u8],
    width: u8,
    output: &mut [T],
    previous: u64,
    patches: &[u64],
) -> u64 {
    macro_rules! widths { ($($b:literal),*) => { match width {
        $($b => decode::<T,$b, PATCH>(input, output, previous, patches),)*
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

#[target_feature(enable = "avx2")]
fn decode<T: Word, const B: usize, const PATCH: bool>(
    input: &[u8],
    output: &mut [T],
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
        .as_chunks::<B>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<8>().0)
        .enumerate()
    {
        let mut residuals = extract_group::<B>(bytes);
        if PATCH {
            for (half, residual) in residuals.iter_mut().enumerate() {
                *residual = _mm256_or_si256(*residual, load256(&patches[group * 8 + half * 4..]));
            }
        }
        let scan = |residual| {
            let pairs = _mm256_add_epi64(residual, _mm256_slli_si256::<8>(residual));
            let cross = _mm256_blend_epi32::<0xf0>(
                _mm256_setzero_si256(),
                _mm256_permute4x64_epi64::<0x55>(pairs),
            );
            _mm256_add_epi64(pairs, cross)
        };
        let low = scan(residuals[0]);
        let high = _mm256_add_epi64(scan(residuals[1]), _mm256_permute4x64_epi64::<0xff>(low));
        // Finish this group's local scan before adding the previous group's
        // carry, shortening the dependency chain across groups of eight.
        let low = _mm256_add_epi64(low, carry);
        let high = _mm256_add_epi64(high, carry);
        store256(values, low);
        store256(&mut values[4..], high);
        carry = _mm256_permute4x64_epi64::<0xff>(high);
    }
    previous = _mm256_extract_epi64::<0>(carry) as u64;
    // At most seven values remain. Each expansion has a constant byte span;
    // guarded indices prove the span exists, including sub-byte final values.
    macro_rules! tail_values {
        ($($i:literal),*) => {$(
            if tail.len() > $i {
                let offset = $i * B / 8;
                let packed = read_word(&last[offset..(($i + 1) * B).div_ceil(8)]);
                let residual = (packed >> ($i * B % 8)) & ((1 << B) - 1);
                let residual = if PATCH { residual | patches[full + $i] } else { residual };
                previous = previous.wrapping_add(residual);
                tail[$i] = T::from_u64(previous);
            }
        )*};
    }
    tail_values!(0, 1, 2, 3, 4, 5, 6);
    previous
}

#[target_feature(enable = "avx2")]
fn extract_group<const B: usize>(input: &[u8; B]) -> [__m256i; 2] {
    if B > 16 {
        return [
            extract_wide::<B, false>(input),
            extract_wide::<B, true>(input),
        ];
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
fn extract_wide<const B: usize, const SECOND: bool>(input: &[u8]) -> __m256i {
    let offset = if SECOND { B - 16 } else { 0 };
    let start = if SECOND { 4 * B - offset * 8 } else { 0 };
    let mut shuffle = [128u8; 32];
    let mut shifts = [0u64; 4];
    for lane in 0..4 {
        let bit = start + lane * B;
        shifts[lane] = (bit % 8) as u64;
        for byte in 0..(bit % 8 + B).div_ceil(8) {
            shuffle[lane * 8 + byte] = (bit / 8 + byte) as u8;
        }
    }
    let packed = _mm256_broadcastsi128_si256(load128(&input[offset..]));
    let gathered = _mm256_shuffle_epi8(packed, load256(&shuffle));
    _mm256_and_si256(
        _mm256_srlv_epi64(gathered, load256(&shifts)),
        _mm256_set1_epi64x(((1u64 << B) - 1) as i64),
    )
}

#[cfg(test)]
mod tests;
