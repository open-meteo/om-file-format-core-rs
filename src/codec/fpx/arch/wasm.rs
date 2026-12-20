//! FPX u32 and u64 reconstruction with WebAssembly SIMD128.
use crate::codec::wasm::{load, store};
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

pub(in crate::codec::fpx) fn reconstruct<T: Word>(
    words: &[T],
    shift: u8,
    start: T,
    output: &mut [T],
) -> Result<T> {
    if T::BITS < 32 {
        return super::reconstruct_scalar(words, shift, start, output);
    }
    let (bytes, output) = super::reconstruction_spans(words, shift, output)?;
    Ok(reconstruct_bytes(bytes, shift, start, output))
}

// Keep a single loop for packed words and full-width wire bytes.
#[inline(never)]
pub(in crate::codec::fpx) fn reconstruct_bytes<T: Word>(
    input: &[u8],
    shift: u8,
    start: T,
    output: &mut [T],
) -> T {
    if T::BITS < 32 {
        return super::reconstruct_bytes_scalar(input, shift, start, output);
    }
    assert_eq!(input.len(), size_of_val(output));
    if shift == T::BITS {
        output.fill(start);
        return start;
    }
    let table = load(&REVERSED_NIBBLES);
    let mask = u8x16_splat(15);
    let zero = u32x4_splat(0);
    let mut carry = if T::BITS == 32 {
        u32x4_splat(start.to_u64() as u32)
    } else {
        u64x2_splat(start.to_u64())
    };
    let (vectors, tail) = input.as_chunks::<16>();
    let mut groups = output.chunks_exact_mut(128 / usize::from(T::BITS));
    for (bytes, out) in vectors.iter().zip(groups.by_ref()) {
        let word = load(bytes);
        let low = i8x16_swizzle(table, v128_and(word, mask));
        let high = i8x16_swizzle(table, v128_and(u16x8_shr(word, 4), mask));
        let bits = v128_or(u16x8_shl(low, 4), high);
        let prefix = if T::BITS == 32 {
            let reversed =
                i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(bits, bits);
            let d = u32x4_shr(reversed, shift.into());
            let pairs = v128_xor(d, i32x4_shuffle::<0, 4, 5, 6>(zero, d));
            v128_xor(pairs, i32x4_shuffle::<0, 1, 4, 5>(zero, pairs))
        } else {
            let reversed =
                i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(bits, bits);
            let d = u64x2_shr(reversed, shift.into());
            v128_xor(d, i64x2_shuffle::<0, 2>(zero, d))
        };
        let values = v128_xor(prefix, carry);
        store(out, values);
        carry = if T::BITS == 32 {
            i32x4_shuffle::<3, 3, 3, 3>(values, values)
        } else {
            i64x2_shuffle::<1, 1>(values, values)
        };
    }
    let previous = T::from_u64(u64x2_extract_lane::<0>(carry));
    super::reconstruct_bytes_scalar(tail, shift, previous, groups.into_remainder())
}
