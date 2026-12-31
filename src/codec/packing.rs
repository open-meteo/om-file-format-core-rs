//! Explicit horizontal and 128-value vertical wire layouts.
use crate::codec::{Error, Result, Word};

mod wide64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Layout {
    Horizontal,
    Vertical128,
}

/// Meaningful byte count, with layout and arithmetic validation.
pub fn packed_len<T: Word>(count: usize, width: u8, layout: Layout) -> Result<usize> {
    if width > T::BITS || (layout == Layout::Vertical128 && (count != 128 || T::BITS == 8)) {
        return Err(Error::InvalidParameter);
    }
    let bits = count
        .checked_mul(usize::from(width))
        .ok_or(Error::Overflow)?;
    Ok(bits / 8 + usize::from(bits % 8 != 0))
}

// Divisors of eight form independent byte groups; whole-byte widths form
// independent little-endian words. Const widths expose both loops to LLVM.
fn horizontal_pack<T: Word, const B: usize>(input: &[T], output: &mut [u8]) {
    if B < 8 {
        let groups = input.len() / (8 / B);
        let (full, tail) = input.split_at(groups * (8 / B));
        for (values, byte) in full.chunks_exact(8 / B).zip(output.iter_mut()) {
            let mut packed = 0u8;
            for (j, value) in values.iter().enumerate() {
                packed |= (value.to_u64() as u8) << (j * B);
            }
            *byte = packed;
        }
        if !tail.is_empty() {
            let mut packed = 0u8;
            for (j, value) in tail.iter().enumerate() {
                packed |= (value.to_u64() as u8) << (j * B);
            }
            output[groups] = packed;
        }
    } else {
        for (value, bytes) in input.iter().zip(output.chunks_exact_mut(B / 8)) {
            bytes.copy_from_slice(&value.to_u64().to_le_bytes()[..B / 8]);
        }
    }
}

fn horizontal_unpack<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    if B < 8 {
        let groups = output.len() / (8 / B);
        let (full, tail) = output.split_at_mut(groups * (8 / B));
        for (byte, values) in input.iter().zip(full.chunks_exact_mut(8 / B)) {
            for (j, value) in values.iter_mut().enumerate() {
                *value = T::from_u64(u64::from((byte >> (j * B)) & ((1 << B) - 1)));
            }
        }
        if !tail.is_empty() {
            let byte = input[groups];
            for (j, value) in tail.iter_mut().enumerate() {
                *value = T::from_u64(u64::from((byte >> (j * B)) & ((1 << B) - 1)));
            }
        }
    } else {
        for (bytes, value) in input.chunks_exact(B / 8).zip(output) {
            let mut word = [0u8; 8];
            word[..B / 8].copy_from_slice(bytes);
            *value = T::from_u64(u64::from_le_bytes(word));
        }
    }
}

// Eight fields occupy exactly B bytes. The wide packer uses their bitwise OR
// to check value fit. Narrow inputs have already been validated.
#[inline(always)]
fn pack_groups<T: Word, const B: usize>(full: &[T], bytes: &mut [u8]) -> u64 {
    let mut validation = 0u64;
    for (values, bytes) in full
        .as_chunks::<8>()
        .0
        .iter()
        .zip(bytes.as_chunks_mut::<B>().0)
    {
        let mut words = [0u64; 8];
        for (i, value) in values.iter().enumerate() {
            let value = value.to_u64();
            validation |= value;
            let bit = i * B;
            words[bit / 64] |= value << (bit % 64);
            if bit % 64 + B > 64 {
                words[bit / 64 + 1] |= value >> (64 - bit % 64);
            }
        }
        for (i, word) in words.iter().enumerate() {
            if i * 8 < B {
                let end = (i * 8 + 8).min(B);
                bytes[i * 8..end].copy_from_slice(&word.to_le_bytes()[..end - i * 8]);
            }
        }
    }
    validation
}

fn horizontal_general_pack<T: Word, const B: usize>(input: &[T], output: &mut [u8]) {
    let count = input.len() / 8 * 8;
    let (full, tail) = input.split_at(count);
    let (bytes, last) = output.split_at_mut(count / 8 * B);
    pack_groups::<T, B>(full, bytes);
    // At most seven pending bits precede the next field (B <= 31).
    let mut pending = 0u64;
    let mut bits = 0;
    let mut bytes = last.iter_mut();
    for &value in tail {
        pending |= value.to_u64() << bits;
        bits += B;
        while bits >= 8 {
            *bytes.next().unwrap() = pending as u8;
            pending >>= 8;
            bits -= 8;
        }
    }
    if bits != 0 {
        *bytes.next().unwrap() = pending as u8;
    }
}

fn horizontal_general_unpack<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    unpack_with::<T, B>(input, output, T::from_u64)
}

// The caller supplies exactly the meaningful bytes. A predictor can consume
// each field as it is unpacked without staging a block of residuals.
#[inline]
pub(super) fn unpack_with<T: Word, const B: usize>(
    input: &[u8],
    output: &mut [T],
    mut emit: impl FnMut(u64) -> T,
) {
    let count = output.len() / 8 * 8;
    let (full, tail) = output.split_at_mut(count);
    let (bytes, last) = input.split_at(count / 8 * B);
    for (bytes, values) in bytes
        .as_chunks::<B>()
        .0
        .iter()
        .zip(full.as_chunks_mut::<8>().0)
    {
        let mut words = [0u64; 8];
        for (word, bytes) in words.iter_mut().zip(bytes.chunks(8)) {
            let mut raw = [0u8; 8];
            raw[..bytes.len()].copy_from_slice(bytes);
            *word = u64::from_le_bytes(raw);
        }
        for (i, value) in values.iter_mut().enumerate() {
            let bit = i * B;
            let mut decoded = words[bit / 64] >> (bit % 64);
            if bit % 64 + B > 64 {
                decoded |= words[bit / 64 + 1] << (64 - bit % 64);
            }
            *value = emit(decoded & (u64::MAX >> (64 - B)));
        }
    }
    // Read each remaining field from a full word inside the original
    // span. Clamp near the end so a short tail needs no input padding.
    if input.len() < 8 {
        unpack_short_tail::<T, B>(last, tail, emit);
        return;
    }
    for (i, value) in tail.iter_mut().enumerate() {
        let bit = (count + i) * B;
        let offset = (bit / 8).min(input.len() - 8);
        let word = u64::from_le_bytes(input[offset..offset + 8].try_into().unwrap());
        *value = emit((word >> (bit - offset * 8)) & (u64::MAX >> (64 - B)));
    }
}

// Keep the exact B packed rows visible in both directions. A maximum-size
// array and a runtime slice stop LLVM from vectorizing the lane operations.
macro_rules! vertical {
    ($pack:ident, $unpack:ident, $word:ty, $lanes:expr) => {
        fn $pack<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
            const S: usize = <$word>::BITS as usize;
            const L: usize = $lanes;
            let input: &[T; 128] = input.try_into().unwrap();
            let rows: &mut [[u8; 16]; B] = output.as_chunks_mut::<16>().0.try_into().unwrap();
            let mut words = [[0 as $word; L]; B];
            let mut validation = [T::default(); L];
            rows!(S, |row| {
                let bit = row * B;
                for lane in 0..L {
                    let value = input[row * L + lane].to_u64();
                    validation[lane] = T::from_u64(validation[lane].to_u64() | value);
                    words[bit / S][lane] |= (value as $word) << (bit % S);
                    if bit % S + B > S {
                        words[bit / S + 1][lane] |= (value as $word) >> (S - bit % S);
                    }
                }
            });
            for (words, bytes) in words.iter().zip(rows) {
                for (lane, target) in bytes.chunks_exact_mut(S / 8).enumerate() {
                    target.copy_from_slice(&words[lane].to_le_bytes());
                }
            }
            validation.iter().fold(0, |all, value| all | value.to_u64()) >> B == 0
        }
        fn $unpack<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
            const S: usize = <$word>::BITS as usize;
            const L: usize = $lanes;
            let output: &mut [T; 128] = output.try_into().unwrap();
            let rows: &[[u8; 16]; B] = input.as_chunks::<16>().0.try_into().unwrap();
            let mut words = [[0 as $word; L]; B];
            for (words, bytes) in words.iter_mut().zip(rows) {
                for (lane, source) in bytes.chunks_exact(S / 8).enumerate() {
                    words[lane] = <$word>::from_le_bytes(source.try_into().unwrap());
                }
            }
            rows!(S, |row| {
                let bit = row * B;
                for lane in 0..L {
                    let mut value = words[bit / S][lane] >> (bit % S);
                    if bit % S + B > S {
                        value |= words[bit / S + 1][lane] << (S - bit % S);
                    }
                    output[row * L + lane] =
                        T::from_u64((value & (<$word>::MAX >> (S - B))) as u64);
                }
            });
        }
    };
}
vertical!(vertical16_pack, vertical16_unpack, u16, 8);
vertical!(vertical32_pack, vertical32_unpack, u32, 4);

macro_rules! choose {
    ($kernel:ident, $input:ident, $output:ident, $width:ident; $($b:literal),*) => {
        // Prune widths outside this word before instantiating the kernels.
        match $width {
            $($b if const { $b <= T::BITS } => { $kernel::<T, $b>($input, $output); },)*
            _ => unreachable!(),
        }
    }
}
macro_rules! horizontal_dispatch {
    ($name:ident, $input:ty, $output:ty, $kernel:ident, $general:ident) => {
        #[inline]
        fn $name<T: Word>(input: $input, width: u8, output: $output) {
            if matches!(width,1|2|4|8|16|32|64) {
                choose!($kernel, input, output, width; 1, 2, 4, 8, 16, 32, 64);
            } else {
                choose!($general, input, output, width; 3,5,6,7,9,10,11,12,13,14,15,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);
            }
        }
    };
}
horizontal_dispatch!(
    fast_pack,
    &[T],
    &mut [u8],
    horizontal_pack,
    horizontal_general_pack
);
horizontal_dispatch!(
    fast_unpack,
    &[u8],
    &mut [T],
    horizontal_unpack,
    horizontal_general_unpack
);

macro_rules! vertical_widths {
    ($kernel:ident, $input:ident, $output:ident, $width:ident; $($b:literal),*) => {
        match $width {
            $($b => Some($kernel::<T, $b>($input, $output)),)*
            _ => None,
        }
    };
    ($short:ident, $long:ident, $input:ident, $output:ident, $width:ident) => {
        if T::BITS == 16 {
            vertical_widths!($short, $input, $output, $width; 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16)
        } else {
            vertical_widths!($long, $input, $output, $width;
                1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,
                17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32)
        }
    };
}

fn checked_vertical_pack<T: Word>(input: &[T], width: u8, output: &mut [u8]) -> Option<bool> {
    vertical_widths!(vertical16_pack, vertical32_pack, input, output, width)
}

// On u64, widening all 128 values in one unrolled kernel increases register
// pressure. When fields divide a lane exactly, widen one packed row at a time.
fn unpack_narrow64<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    let mask = u32::MAX >> (32 - B);
    for (bytes, values) in input
        .as_chunks::<16>()
        .0
        .iter()
        .zip(output.chunks_exact_mut(128 / B))
    {
        let mut words = [0u32; 4];
        for (lane, &source) in bytes.as_chunks::<4>().0.iter().enumerate() {
            words[lane] = u32::from_le_bytes(source);
        }
        for row in 0..32 / B {
            for lane in 0..4 {
                values[row * 4 + lane] = T::from_u64(((words[lane] >> (row * B)) & mask).into());
            }
        }
    }
}

#[inline]
fn vertical_unpack<T: Word>(input: &[u8], width: u8, output: &mut [T]) -> bool {
    if T::BITS == 64 && width <= 32 && width.is_power_of_two() {
        choose!(unpack_narrow64, input, output, width; 1,2,4,8,16,32);
        return true;
    }
    vertical_widths!(vertical16_unpack, vertical32_unpack, input, output, width).is_some()
}

/// Pack values; out-of-range values are invalid parameters.
#[inline]
pub fn pack<T: Word>(input: &[T], width: u8, layout: Layout, output: &mut [u8]) -> Result<usize> {
    select::<T, true>(layout)(input, width, layout, output)
}

/// Unpack exactly `output.len()` values and return consumed bytes.
#[inline]
pub fn unpack<T: Word>(input: &[u8], width: u8, layout: Layout, output: &mut [T]) -> Result<usize> {
    let (unpack, _) = select_unpacker::<T>();
    unpack(input, width, layout, output)
}

/// A bounded encoder selected before a stream's block loop.
pub(crate) type Packer<T> = fn(&[T], u8, Layout, &mut [u8]) -> Result<usize>;

#[inline]
pub(crate) fn select_packer<T: Word>(layout: Layout) -> Packer<T> {
    select::<T, { cfg!(debug_assertions) }>(layout)
}

#[inline]
fn select<T: Word, const CHECK_FIT: bool>(preferred_layout: Layout) -> Packer<T> {
    // Optional AVX2 benefits horizontal packing only. Vertical streams use
    // baseline kernels directly; their horizontal tails/exception payloads
    // remain supported by this bounded portable entry point.
    if preferred_layout == Layout::Vertical128 {
        return pack_portable::<T, CHECK_FIT>;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if let Some(packer) = x86::select_packer::<T>() {
        return packer;
    }
    pack_portable::<T, CHECK_FIT>
}

#[cfg_attr(target_arch = "aarch64", inline(always))]
#[cfg_attr(not(target_arch = "aarch64"), inline)]
fn pack_portable<T: Word, const CHECK_FIT: bool>(
    input: &[T],
    width: u8,
    layout: Layout,
    output: &mut [u8],
) -> Result<usize> {
    let len = packed_len::<T>(input.len(), width, layout)?;
    let output = output.get_mut(..len).ok_or(Error::InsufficientOutput)?;
    let checked_len = |valid: bool| valid.then_some(len).ok_or(Error::InvalidParameter);
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(feature = "force-scalar")
    ))]
    if matches!(T::BITS, 16 | 32) && layout == Layout::Vertical128 {
        return checked_len(neon::pack(input, width, output));
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if layout == Layout::Vertical128 && (1..=32).contains(&width) {
        return checked_len(x86::pack_vertical(input, width, output));
    }
    if T::BITS == 64 && (33..=63).contains(&width) {
        return checked_len(wide64::pack(input, width, output));
    }
    // Validation can share each lane load with packing. Partial output on a
    // rejected value is permitted by the bounded API contract.
    if layout == Layout::Vertical128 && width != 0 {
        if let Some(valid) = checked_vertical_pack(input, width, output) {
            return checked_len(valid);
        }
    }
    // VP4 selects the plain width and explicitly splits exception fields.
    // Only arbitrary input to the public packer needs a separate fit scan.
    if CHECK_FIT && width < T::BITS {
        let combined = if T::BITS <= 32 {
            u64::from(
                input
                    .iter()
                    .fold(0u32, |bits, value| bits | value.to_u64() as u32),
            )
        } else {
            input.iter().fold(0u64, |bits, value| bits | value.to_u64())
        };
        if combined >> width != 0 {
            return Err(Error::InvalidParameter);
        }
    }
    if width == 0 {
        return Ok(0);
    }
    // The only remaining vertical case is full-width u64, whose
    // representation is the same contiguous little-endian word stream.
    fast_pack(input, width, output);
    Ok(len)
}

/// A bounded decoder selected once before a stream's block loop.
pub(crate) type Unpacker<T> = fn(&[u8], u8, Layout, &mut [T]) -> Result<usize>;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
use super::backend::Avx2;
#[cfg(not(all(target_arch = "x86_64", not(feature = "force-scalar"))))]
type Avx2 = core::convert::Infallible;

/// Select unpacking and AVX2 exception handling together before the block loop.
#[inline]
pub(crate) fn select_unpacker<T: Word>() -> (Unpacker<T>, Option<Avx2>) {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if T::BITS != 8 {
        return x86::select_unpacker::<T>();
    }
    (unpack_portable::<T>, None)
}

#[inline]
pub(crate) fn unpack_portable<T: Word>(
    input: &[u8],
    width: u8,
    layout: Layout,
    output: &mut [T],
) -> Result<usize> {
    let len = packed_len::<T>(output.len(), width, layout)?;
    let input = input.get(..len).ok_or(Error::Truncated)?;
    if width == 0 {
        output.fill(T::default());
        return Ok(0);
    }
    if T::BITS == 64 && (33..=63).contains(&width) {
        wide64::unpack(input, width, output);
        return Ok(len);
    }
    if layout == Layout::Vertical128 && vertical_unpack(input, width, output) {
        return Ok(len);
    }
    fast_unpack(input, width, output);
    Ok(len)
}

// Both the portable short-input path and AVX2 narrow tails fit in one word.
#[inline]
fn unpack_short_tail<T: Word, const B: usize>(
    input: &[u8],
    output: &mut [T],
    mut emit: impl FnMut(u64) -> T,
) {
    let word = wide64::load(input);
    for (i, value) in output.iter_mut().enumerate() {
        *value = emit((word >> (i * B)) & (u64::MAX >> (64 - B)));
    }
}

// Architecture kernels follow the public wrapper's exact-length validation.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    not(feature = "force-scalar")
))]
#[allow(unsafe_code)]
mod neon;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod x86;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
pub(crate) use x86::unpack_sse2;

#[cfg(test)]
mod backend_tests;
