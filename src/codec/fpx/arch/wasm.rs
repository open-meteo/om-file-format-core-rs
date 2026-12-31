//! FPX u32 and u64 reconstruction with WebAssembly SIMD128.
use crate::codec::wasm::{load, store};
use crate::codec::{Result, Word};
use core::arch::wasm32::*;

use crate::codec::rows::wasm::{reverse, xor_local};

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
        let prefix = if T::BITS == 32 {
            xor_local(word, shift)
        } else {
            let d = u64x2_shr(reverse::<u64>(word), shift.into());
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
