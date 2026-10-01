//! Horizontal wide words, derived from wire bit position `i * B + k`.
use crate::codec::Word;

macro_rules! eight {
    (|$i:ident| $body:block) => { eight!(|$i| $body; 0,1,2,3,4,5,6,7); };
    (|$i:ident| $body:block; $($n:literal),*) => { $( { let $i = $n; $body } )* };
}

// A short final word is assembled without reading beyond the meaningful span.
#[inline]
fn load(bytes: &[u8]) -> u64 {
    let mut word = [0; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

fn pack_width<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
    let count = input.len() / 8 * 8;
    let (full, tail) = input.split_at(count);
    let (bytes, last) = output.split_at_mut(count / 8 * B);
    let mut validation = 0u64;
    for (values, bytes) in full.chunks_exact(8).zip(bytes.chunks_exact_mut(B)) {
        let values: &[T; 8] = values.try_into().unwrap();
        let mut words = [0u64; 8];
        eight!(|i| {
            let value = values[i].to_u64();
            validation |= value;
            let bit = i * B;
            words[bit / 64] |= value << (bit % 64);
            if bit % 64 + B > 64 {
                words[bit / 64 + 1] |= value >> (64 - bit % 64);
            }
        });
        eight!(|i| {
            if i * 8 < B {
                let end = (i * 8 + 8).min(B);
                bytes[i * 8..end].copy_from_slice(&words[i].to_le_bytes()[..end - i * 8]);
            }
        });
    }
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
    let mask = u64::MAX >> (64 - B);
    for (bytes, values) in bytes.chunks_exact(B).zip(full.chunks_exact_mut(8)) {
        let values: &mut [T; 8] = values.try_into().unwrap();
        eight!(|i| {
            let offset = i * B / 8;
            let shift = i * B % 8;
            let length = (shift + B).div_ceil(8);
            let mut value = load(&bytes[offset..offset + length.min(8)]) >> shift;
            if length > 8 {
                value |= u64::from(bytes[offset + 8]) << (64 - shift);
            }
            values[i] = T::from_u64(value & mask);
        });
    }
    for (i, value) in tail.iter_mut().enumerate() {
        let offset = i * B / 8;
        let shift = i * B % 8;
        let length = (shift + B).div_ceil(8);
        let mut word = load(&last[offset..offset + length.min(8)]) >> shift;
        if length > 8 {
            word |= u64::from(last[offset + 8]) << (64 - shift);
        }
        *value = T::from_u64(word & mask);
    }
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
