//! FPX u32 reconstruction for the required Emscripten SIMD128 baseline.
use crate::codec::{Result, Word};
use core::arch::wasm32::*;

const REVERSED_NIBBLES: [u8; 16] = {
    let mut table = [0u8; 16];
    let mut nibble = 0;
    while nibble < table.len() {
        table[nibble] = (nibble as u8).reverse_bits() >> 4;
        nibble += 1;
    }
    table
};

pub(super) fn reconstruct<T: Word>(
    words: &[T],
    shift: u8,
    start: T,
    output: &mut [T],
) -> Result<T> {
    if T::BITS != 32 {
        return super::reconstruct_scalar(words, shift, start, output);
    }
    let output = super::validate_reconstruction(words, shift, output)?;
    // SAFETY: sealed T is u32, validation established exact output length,
    // <=128 initialized source words and shift <=32. Emscripten requires SIMD128.
    let previous = unsafe {
        kernel(
            words.as_ptr().cast(),
            words.len(),
            shift,
            start.to_u64() as u32,
            output.as_mut_ptr().cast(),
        )
    };
    Ok(T::from_u64(u64::from(previous)))
}

// The shared parser establishes <=128 complete words and a legal shift.
pub(super) fn reconstruct_bytes<T: Word>(input: &[u8], shift: u8, start: T, output: &mut [T]) -> T {
    if T::BITS != 32 {
        return super::reconstruct_bytes_scalar(input, shift, start, output);
    }
    assert_eq!(input.len(), output.len() * 4);
    assert!(output.len() <= 128 && shift <= 32);
    // SAFETY: sealed T is u32 and the parser/above assertions establish exact
    // byte and output spans. The kernel permits arbitrary source alignment.
    let previous = unsafe {
        kernel(
            input.as_ptr(),
            output.len(),
            shift,
            start.to_u64() as u32,
            output.as_mut_ptr().cast(),
        )
    };
    T::from_u64(u64::from(previous))
}

// SAFETY: input spans count*4 initialized bytes, output spans count initialized
// u32s, the spans do not overlap, count <=128 and shift <=32. SIMD128 is required.
#[target_feature(enable = "simd128")]
unsafe fn kernel(
    input: *const u8,
    count: usize,
    shift: u8,
    mut previous: u32,
    output: *mut u32,
) -> u32 {
    // SAFETY: the constant table contains exactly one initialized vector.
    let table = unsafe { v128_load(REVERSED_NIBBLES.as_ptr().cast()) };
    let mask = u8x16_splat(15);
    let zero = u32x4_splat(0);
    let full = count / 4 * 4;
    for index in (0..full).step_by(4) {
        // SAFETY: index+4 <= count, so both vector accesses stay in their spans.
        unsafe {
            let word = v128_load(input.add(index * 4).cast());
            let low = i8x16_swizzle(table, v128_and(word, mask));
            let high = i8x16_swizzle(table, v128_and(u16x8_shr(word, 4), mask));
            let reversed = v128_or(u16x8_shl(low, 4), high);
            let reversed = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(
                reversed, reversed,
            );
            let mut value = if shift == 32 {
                zero
            } else {
                u32x4_shr(reversed, u32::from(shift))
            };
            let prior = i8x16_shuffle::<0, 1, 2, 3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(
                zero, value,
            );
            value = v128_xor(value, prior);
            let prior = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23>(
                zero, value,
            );
            value = v128_xor(v128_xor(value, prior), u32x4_splat(previous));
            v128_store(output.add(index).cast(), value);
            previous = u32x4_extract_lane::<3>(value);
        }
    }
    for index in full..count {
        // SAFETY: index<count bounds the unaligned four-byte read and one store.
        unsafe {
            let word = input.add(index * 4).cast::<u32>().read_unaligned();
            previous ^= if shift == 32 {
                0
            } else {
                word.reverse_bits() >> shift
            };
            output.add(index).write(previous);
        }
    }
    previous
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_and_bytes_match_scalar_at_every_shift_tail_and_alignment() {
        for count in 0..=128 {
            for shift in 0..=32 {
                for skew in 0..16 {
                    let words: Vec<u32> = (0..count)
                        .map(|i| (i as u32).wrapping_mul(0x9e3779b9).rotate_left(i as u32))
                        .collect();
                    let mut bytes = vec![0xa5; skew];
                    for word in &words {
                        bytes.extend_from_slice(&word.to_le_bytes());
                    }
                    let mut expected = vec![0xcafe; count + 2];
                    let mut actual = expected.clone();
                    let mut from_bytes = expected.clone();
                    let start = 0x87654321;
                    let predictor = super::super::reconstruct_scalar(
                        &words,
                        shift,
                        start,
                        &mut expected[1..count + 1],
                    )
                    .unwrap();
                    assert_eq!(
                        reconstruct(&words, shift, start, &mut actual[1..count + 1]),
                        Ok(predictor)
                    );
                    assert_eq!(
                        reconstruct_bytes(
                            &bytes[skew..],
                            shift,
                            start,
                            &mut from_bytes[1..count + 1]
                        ),
                        predictor
                    );
                    assert_eq!(actual, expected);
                    assert_eq!(from_bytes, expected);
                }
            }
        }
    }
}
