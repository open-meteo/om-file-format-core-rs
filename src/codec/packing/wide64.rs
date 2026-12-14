//! Horizontal wide words, derived from wire bit position `i * B + k`.
use crate::codec::Word;

// A short final word is assembled without reading beyond the meaningful span.
#[inline]
pub(super) fn load(bytes: &[u8]) -> u64 {
    let mut word = [0; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

fn pack_width<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
    let count = input.len() / 8 * 8;
    let (full, tail) = input.split_at(count);
    let (bytes, last) = output.split_at_mut(count / 8 * B);
    let mut validation = super::pack_groups::<T, B>(full, bytes);
    // At most seven values remain. Byte insertion keeps their final padding zero.
    last.fill(0);
    for (i, value) in tail.iter().enumerate() {
        let value = value.to_u64();
        validation |= value;
        let offset = i * B / 8;
        let shift = i * B % 8;
        let low = value << shift;
        let length = (shift + B).div_ceil(8);
        for j in 0..length.min(8) {
            last[offset + j] |= (low >> (8 * j)) as u8;
        }
        if length > 8 {
            last[offset + 8] |= (value >> (64 - shift)) as u8;
        }
    }
    validation >> B == 0
}

fn unpack_width<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    let count = output.len() / 8 * 8;
    let (full, tail) = output.split_at_mut(count);
    let (bytes, last) = input.split_at(count / 8 * B);
    let unpack = |bytes: &[u8], values: &mut [T]| {
        let mask = u64::MAX >> (64 - B);
        for (i, decoded) in values.iter_mut().enumerate() {
            let offset = i * B / 8;
            let shift = i * B % 8;
            let length = (shift + B).div_ceil(8);
            let mut value = load(&bytes[offset..offset + length.min(8)]) >> shift;
            if length > 8 {
                value |= u64::from(bytes[offset + 8]) << (64 - shift);
            }
            *decoded = T::from_u64(value & mask);
        }
    };
    for (bytes, values) in bytes
        .as_chunks::<B>()
        .0
        .iter()
        .zip(full.as_chunks_mut::<8>().0)
    {
        unpack(bytes, values);
    }
    unpack(last, tail);
}

macro_rules! dispatch {
    ($kernel:ident, $input:ident, $width:ident, $output:ident; $($b:literal),*) => {
        match $width { $($b => $kernel::<T, $b>($input, $output),)* _ => unreachable!() }
    };
    ($kernel:ident, $input:ident, $width:ident, $output:ident) => {
        dispatch!($kernel, $input, $width, $output;
            33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,
            49,50,51,52,53,54,55,56,57,58,59,60,61,62,63)
    };
}

// Parent wrappers establish the width and exact slice lengths. These private
// safe kernels retain bounds checks, with fixed group lengths exposed to LLVM.
pub(super) fn pack<T: Word>(input: &[T], width: u8, output: &mut [u8]) -> bool {
    dispatch!(pack_width, input, width, output)
}

pub(super) fn unpack<T: Word>(input: &[u8], width: u8, output: &mut [T]) {
    dispatch!(unpack_width, input, width, output)
}
