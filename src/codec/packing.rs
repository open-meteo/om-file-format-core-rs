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

// A lane is a logical bit stream. Wire bytes interleave lane-sized words.
fn lane<T: Word>(index: usize, width: u8, layout: Layout) -> (usize, usize, usize) {
    if layout == Layout::Horizontal || (T::BITS == 64 && width > 32) {
        (index * usize::from(width), 0, 0)
    } else {
        let word_bits = if T::BITS == 16 { 16 } else { 32 };
        let lanes = 128 / word_bits;
        let lane = (index % lanes) ^ if T::BITS == 64 { 2 } else { 0 };
        (index / lanes * usize::from(width), lane, word_bits)
    }
}

fn byte_offset(bit: usize, lane: usize, word_bits: usize) -> usize {
    match word_bits {
        0 => bit / 8,
        16 => bit / 16 * 16 + lane * 2 + (bit % 16) / 8,
        32 => bit / 32 * 16 + lane * 4 + (bit % 32) / 8,
        _ => unreachable!(),
    }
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

// Eight input values always end on a byte boundary, even at an odd width.
// The scratch words represent that short contiguous bit stream; each value
// touches at most two words and the final byte span is copied exactly.
fn horizontal_general_pack<T: Word, const B: usize>(input: &[T], output: &mut [u8]) {
    let count = input.len() / 8 * 8;
    let (full, tail) = input.split_at(count);
    let (bytes, last) = output.split_at_mut(count / 8 * B);
    for (values, bytes) in full.chunks_exact(8).zip(bytes.chunks_exact_mut(B)) {
        let mut words = [0u64; 8];
        for (i, value) in values.iter().enumerate() {
            let bit = i * B;
            words[bit / 64] |= value.to_u64() << (bit % 64);
            if bit % 64 + B > 64 {
                words[bit / 64 + 1] |= value.to_u64() >> (64 - bit % 64);
            }
        }
        for (word, bytes) in words.iter().zip(bytes.chunks_mut(8)) {
            bytes.copy_from_slice(&word.to_le_bytes()[..bytes.len()]);
        }
    }
    scalar_pack(tail, B as u8, Layout::Horizontal, last);
}

fn horizontal_general_unpack<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
    let count = output.len() / 8 * 8;
    let (full, tail) = output.split_at_mut(count);
    let (bytes, last) = input.split_at(count / 8 * B);
    for (bytes, values) in bytes.chunks_exact(B).zip(full.chunks_exact_mut(8)) {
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
            *value = T::from_u64(decoded & (u64::MAX >> (64 - B)));
        }
    }
    scalar_unpack(last, B as u8, Layout::Horizontal, tail);
}

// LLVM retained variable shifts and stack-indexed row loops for the general
// lane layout. This small straight-line expansion exposes constant bit offsets.
macro_rules! rows {
    ($limit:expr, |$row:ident| $body:block; $($index:literal),*) => {
        $(if $index < $limit { let $row = $index; $body })*
    };
    ($limit:expr, |$row:ident| $body:block) => {
        rows!($limit, |$row| $body; 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
            16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);
    };
}

macro_rules! vertical_general {
    ($pack:ident, $unpack:ident, $word:ty, $lanes:expr) => {
        fn $pack<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
            const S: usize = <$word>::BITS as usize;
            const L: usize = $lanes;
            let input: &[T; 128] = input.try_into().unwrap();
            let mut words = [[0 as $word; L]; S];
            let mut validation = [0 as $word; L];
            let mut overflow = 0u64;
            rows!(S, |row| {
                let bit = row * B;
                for lane in 0..L {
                    let value = input[row * L + lane].to_u64();
                    validation[lane] |= value as $word;
                    overflow |= value >> S;
                    words[bit / S][lane] |= (value as $word) << (bit % S);
                    if bit % S + B > S {
                        words[bit / S + 1][lane] |= (value as $word) >> (S - bit % S);
                    }
                }
            });
            for (words, bytes) in words[..B].iter().zip(output.chunks_exact_mut(16)) {
                for (lane, target) in bytes.chunks_exact_mut(S / 8).enumerate() {
                    target.copy_from_slice(
                        &words[lane ^ if T::BITS == 64 { 2 } else { 0 }].to_le_bytes(),
                    );
                }
            }
            overflow == 0 && (validation.iter().fold(0, |all, value| all | value) as u64) >> B == 0
        }
        fn $unpack<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
            const S: usize = <$word>::BITS as usize;
            const L: usize = $lanes;
            let output: &mut [T; 128] = output.try_into().unwrap();
            let mut words = [[0 as $word; L]; S];
            for (words, bytes) in words[..B].iter_mut().zip(input.chunks_exact(16)) {
                for (lane, source) in bytes.chunks_exact(S / 8).enumerate() {
                    words[lane ^ if T::BITS == 64 { 2 } else { 0 }] =
                        <$word>::from_le_bytes(source.try_into().unwrap());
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
vertical_general!(vertical16_general_pack, vertical16_general_unpack, u16, 8);
vertical_general!(vertical32_general_pack, vertical32_general_unpack, u32, 4);

// Each group contains exactly one complete word per lane. All source indices
// are relative to this fixed-size group, preserving independent lane streams.
macro_rules! vertical {
    ($pack:ident, $unpack:ident, $word:ty, $lanes:expr) => {
        fn $pack<T: Word, const B: usize>(input: &[T], output: &mut [u8]) -> bool {
            const S: usize = <$word>::BITS as usize;
            const L: usize = $lanes;
            let mut validation = [0 as $word; L];
            let mut overflow = 0u64;
            for (values, bytes) in input
                .chunks_exact(S / B * L)
                .zip(output.chunks_exact_mut(16))
            {
                let mut words = [0 as $word; L];
                for row in 0..S / B {
                    for lane in 0..L {
                        let value = values[row * L + lane].to_u64();
                        validation[lane] |= value as $word;
                        overflow |= value >> S;
                        words[lane] |= (value as $word) << (row * B);
                    }
                }
                for (lane, target) in bytes.chunks_exact_mut(S / 8).enumerate() {
                    let source_lane = lane ^ if T::BITS == 64 { 2 } else { 0 };
                    target.copy_from_slice(&words[source_lane].to_le_bytes());
                }
            }
            overflow == 0
                && (B == S
                    || (validation.iter().fold(0, |all, value| all | value) as u64) >> B == 0)
        }

        fn $unpack<T: Word, const B: usize>(input: &[u8], output: &mut [T]) {
            const S: usize = <$word>::BITS as usize;
            const L: usize = $lanes;
            for (bytes, values) in input
                .chunks_exact(16)
                .zip(output.chunks_exact_mut(S / B * L))
            {
                let mut words = [0 as $word; L];
                for (lane, source) in bytes.chunks_exact(S / 8).enumerate() {
                    let target_lane = lane ^ if T::BITS == 64 { 2 } else { 0 };
                    words[target_lane] = <$word>::from_le_bytes(source.try_into().unwrap());
                }
                for row in 0..S / B {
                    for lane in 0..L {
                        let mask = <$word>::MAX >> (S - B);
                        values[row * L + lane] =
                            T::from_u64(((words[lane] >> (row * B)) & mask) as u64);
                    }
                }
            }
        }
    };
}
vertical!(vertical16_pack, vertical16_unpack, u16, 8);
vertical!(vertical32_pack, vertical32_unpack, u32, 4);

macro_rules! choose {
    ($kernel:ident, $input:ident, $output:ident, $width:ident; $($b:literal),*) => {
        match $width {
            $($b => { $kernel::<T, $b>($input, $output); },)*
            _ => return false,
        }
    }
}
macro_rules! horizontal_dispatch {
    ($name:ident, $input:ty, $output:ty, $kernel:ident, $general:ident) => {
        #[inline]
        fn $name<T: Word>(input: $input, width: u8, layout: Layout, output: $output) -> bool {
            if layout == Layout::Vertical128 && !(T::BITS == 64 && width > 32) {
                return false;
            }
            if matches!(width,1|2|4|8|16|32|64) {
                choose!($kernel, input, output, width; 1, 2, 4, 8, 16, 32, 64);
            } else {
                choose!($general, input, output, width; 3,5,6,7,9,10,11,12,13,14,15,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);
            }
            true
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

fn checked_vertical_pack<T: Word>(input: &[T], width: u8, output: &mut [u8]) -> Option<bool> {
    macro_rules! checked {
        ($kernel:ident; $($b:literal),*) => {
            match width { $($b => Some($kernel::<T, $b>(input, output)),)* _ => None }
        }
    }
    if T::BITS == 16 {
        if matches!(width, 1 | 2 | 4 | 8 | 16) {
            checked!(vertical16_pack; 1,2,4,8,16)
        } else {
            checked!(vertical16_general_pack; 3,5,6,7,9,10,11,12,13,14,15)
        }
    } else {
        if matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
            checked!(vertical32_pack; 1,2,4,8,16,32)
        } else {
            checked!(vertical32_general_pack; 3,5,6,7,9,10,11,12,13,14,15,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31)
        }
    }
}

#[inline]
fn vertical_unpack<T: Word>(input: &[u8], width: u8, output: &mut [T]) -> bool {
    if T::BITS == 16 {
        if matches!(width, 1 | 2 | 4 | 8 | 16) {
            choose!(vertical16_unpack, input, output, width; 1,2,4,8,16);
        } else {
            choose!(vertical16_general_unpack, input, output, width; 3,5,6,7,9,10,11,12,13,14,15);
        }
    } else {
        if matches!(width, 1 | 2 | 4 | 8 | 16 | 32) {
            choose!(vertical32_unpack, input, output, width; 1,2,4,8,16,32);
        } else {
            choose!(vertical32_general_unpack, input, output, width; 3,5,6,7,9,10,11,12,13,14,15,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);
        }
    }
    true
}

/// Pack values; out-of-range values are invalid parameters.
#[inline]
pub fn pack<T: Word>(input: &[T], width: u8, layout: Layout, output: &mut [u8]) -> Result<usize> {
    if layout == Layout::Vertical128 {
        return pack_portable(input, width, layout, output);
    }
    select_packer::<T>(layout)(input, width, layout, output)
}

/// A bounded encoder selected before a stream's block loop.
pub(crate) type Packer<T> = fn(&[T], u8, Layout, &mut [u8]) -> Result<usize>;

#[inline]
pub(crate) fn select_packer<T: Word>(preferred_layout: Layout) -> Packer<T> {
    // Optional AVX2 benefits horizontal packing only. Vertical streams use
    // baseline kernels directly; their horizontal tails/exception payloads
    // remain supported by this bounded portable entry point.
    if preferred_layout == Layout::Vertical128 {
        return pack_portable::<T>;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if let Some(packer) = x86::select_packer::<T>() {
        return packer;
    }
    pack_portable::<T>
}

#[inline]
fn pack_portable<T: Word>(
    input: &[T],
    width: u8,
    layout: Layout,
    output: &mut [u8],
) -> Result<usize> {
    let len = packed_len::<T>(input.len(), width, layout)?;
    let output = output.get_mut(..len).ok_or(Error::InsufficientOutput)?;
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if T::BITS == 16 && layout == Layout::Vertical128 && width != 0 {
        return if x86::pack16(input, width, output) {
            Ok(len)
        } else {
            Err(Error::InvalidParameter)
        };
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if matches!(T::BITS, 32 | 64) && layout == Layout::Vertical128 && (1..=32).contains(&width) {
        return if x86::pack32(input, width, output) {
            Ok(len)
        } else {
            Err(Error::InvalidParameter)
        };
    }
    if T::BITS == 64 && (33..=63).contains(&width) {
        return if wide64::pack(input, width, output) {
            Ok(len)
        } else {
            Err(Error::InvalidParameter)
        };
    }
    // Validation can share each lane load with packing. Partial output on a
    // rejected value is permitted by the bounded API contract.
    if layout == Layout::Vertical128 && width != 0 {
        let valid = checked_vertical_pack(input, width, output);
        if let Some(valid) = valid {
            return if valid {
                Ok(len)
            } else {
                Err(Error::InvalidParameter)
            };
        }
    }
    if width < T::BITS {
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
    if fast_pack(input, width, layout, output) {
        return Ok(len);
    }
    scalar_pack(input, width, layout, output);
    Ok(len)
}

#[inline(never)]
fn scalar_pack<T: Word>(input: &[T], width: u8, layout: Layout, output: &mut [u8]) {
    output.fill(0);
    for (i, value) in input.iter().enumerate() {
        let mut value = value.to_u64();
        let (mut bit, lane, word_bits) = lane::<T>(i, width, layout);
        let mut remaining = usize::from(width);
        while remaining != 0 {
            let shift = bit % 8;
            let take = remaining.min(8 - shift);
            let mask = (1u64 << take) - 1;
            output[byte_offset(bit, lane, word_bits)] |= ((value & mask) as u8) << shift;
            value >>= take;
            bit += take;
            remaining -= take;
        }
    }
}

/// Unpack exactly `output.len()` values and return consumed bytes.
/// The u64 narrow vertical layout inverts the specified encoder lane mapping.
#[inline]
pub fn unpack<T: Word>(input: &[u8], width: u8, layout: Layout, output: &mut [T]) -> Result<usize> {
    select_unpacker::<T>()(input, width, layout, output)
}

/// A bounded decoder selected once before a stream's block loop.
pub(crate) type Unpacker<T> = fn(&[u8], u8, Layout, &mut [T]) -> Result<usize>;

#[inline]
pub(crate) fn select_unpacker<T: Word>() -> Unpacker<T> {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    if let Some(unpacker) = x86::select_unpacker::<T>() {
        return unpacker;
    }
    unpack_portable::<T>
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
    if fast_unpack(input, width, layout, output) {
        return Ok(len);
    }
    scalar_unpack(input, width, layout, output);
    Ok(len)
}

#[inline(never)]
fn scalar_unpack<T: Word>(input: &[u8], width: u8, layout: Layout, output: &mut [T]) {
    for (i, value) in output.iter_mut().enumerate() {
        let (mut bit, lane, word_bits) = lane::<T>(i, width, layout);
        let mut written = 0usize;
        let mut decoded = 0u64;
        while written < usize::from(width) {
            let shift = bit % 8;
            let take = (usize::from(width) - written).min(8 - shift);
            let mask = (1u64 << take) - 1;
            decoded |=
                ((u64::from(input[byte_offset(bit, lane, word_bits)]) >> shift) & mask) << written;
            written += take;
            bit += take;
        }
        *value = T::from_u64(decoded);
    }
}

// Only this architecture module permits unsafe operations. All pointer accesses
// occur after the public wrapper's exact-length validation and CPU dispatch.
#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[allow(unsafe_code)]
mod x86;

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
pub(crate) use x86::unpack_sse2;

#[cfg(test)]
mod backend_tests {
    use super::*;

    fn vertical32_agree<T: Word>() {
        for width in 1..=32 {
            let expected: Vec<T> = (0..128)
                .map(|i| {
                    T::from_u64(
                        (i as u64).wrapping_mul(0x9e3779b9) & (u32::MAX >> (32 - width)) as u64,
                    )
                })
                .collect();
            let mut portable = vec![0; 16 * width as usize];
            assert_eq!(
                checked_vertical_pack(&expected, width, &mut portable),
                Some(true)
            );
            let mut selected = vec![0; portable.len()];
            pack(&expected, width, Layout::Vertical128, &mut selected).unwrap();
            assert_eq!(selected, portable);
            let mut decoded = [T::from_u64(0xabcd); 130];
            select_unpacker::<T>()(&portable, width, Layout::Vertical128, &mut decoded[1..129])
                .unwrap();
            assert!(decoded[1..129] == expected);
            assert_eq!(decoded[0].to_u64(), 0xabcd);
            assert_eq!(decoded[129].to_u64(), 0xabcd);
            if width < T::BITS {
                let mut invalid = expected.clone();
                for index in [0, 1, 63, 126, 127] {
                    invalid[index] = T::from_u64(1u64 << width);
                    assert_eq!(
                        pack(&invalid, width, Layout::Vertical128, &mut selected),
                        Err(Error::InvalidParameter)
                    );
                    invalid[index] = expected[index];
                }
            }
        }
    }

    #[test]
    fn horizontal32_encoders_agree_and_validate_original_values() {
        for width in 1..=31 {
            for count in 0..=129 {
                let values: Vec<u32> = (0..count)
                    .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & ((1 << width) - 1))
                    .collect();
                let len = packed_len::<u32>(count, width, Layout::Horizontal).unwrap();
                let mut portable = vec![0; len];
                pack_portable(&values, width, Layout::Horizontal, &mut portable).unwrap();
                let mut selected = vec![0xa5; len + 2];
                select_packer::<u32>(Layout::Horizontal)(
                    &values,
                    width,
                    Layout::Horizontal,
                    &mut selected[1..len + 1],
                )
                .unwrap();
                assert_eq!(&selected[1..len + 1], portable);
                assert_eq!(selected[0], 0xa5);
                assert_eq!(selected[len + 1], 0xa5);
                if count != 0 {
                    let mut invalid = values;
                    for bad in [1 << width, u32::MAX] {
                        invalid[count - 1] = bad;
                        assert_eq!(
                            select_packer::<u32>(Layout::Horizontal)(
                                &invalid,
                                width,
                                Layout::Horizontal,
                                &mut selected[1..len + 1]
                            ),
                            Err(Error::InvalidParameter)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn vertical32_and_narrow64_backends_agree() {
        vertical32_agree::<u32>();
        vertical32_agree::<u64>();
    }

    #[test]
    fn vertical16_backends_agree_and_reject_high_bits() {
        for width in 1..=16 {
            let expected: Vec<u16> = (0..128)
                .map(|i| (i as u16).wrapping_mul(0x9e37) & (u16::MAX >> (16 - width)))
                .collect();
            let mut portable = vec![0; 16 * width as usize];
            assert_eq!(
                checked_vertical_pack(&expected, width, &mut portable),
                Some(true)
            );
            let mut selected = vec![0; portable.len()];
            pack(&expected, width, Layout::Vertical128, &mut selected).unwrap();
            assert_eq!(selected, portable);
            let mut decoded = [0xabcd; 130];
            select_unpacker::<u16>()(&portable, width, Layout::Vertical128, &mut decoded[1..129])
                .unwrap();
            assert_eq!(&decoded[1..129], expected);
            assert_eq!(decoded[0], 0xabcd);
            assert_eq!(decoded[129], 0xabcd);
            if width < 16 {
                let mut invalid = expected.clone();
                for index in [0, 1, 63, 126, 127] {
                    invalid[index] = 1 << width;
                    assert_eq!(
                        pack(&invalid, width, Layout::Vertical128, &mut selected),
                        Err(Error::InvalidParameter)
                    );
                    invalid[index] = expected[index];
                }
            }
        }
    }

    #[test]
    fn horizontal32_backends_agree_at_group_edges() {
        for width in 1..=31 {
            for count in 0..=129 {
                let expected: Vec<u32> = (0..count)
                    .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & ((1 << width) - 1))
                    .collect();
                let mut bytes =
                    vec![0; packed_len::<u32>(count, width, Layout::Horizontal).unwrap()];
                pack(&expected, width, Layout::Horizontal, &mut bytes).unwrap();
                let mut portable = vec![0; count];
                unpack_portable(&bytes, width, Layout::Horizontal, &mut portable).unwrap();
                assert_eq!(portable, expected);
                let mut selected = vec![0; count];
                select_unpacker::<u32>()(&bytes, width, Layout::Horizontal, &mut selected).unwrap();
                assert_eq!(selected, expected);
            }
        }
    }

    #[test]
    fn short64_scalar_and_dispatched_agree_at_group_edges() {
        for width in [9, 10] {
            for count in 0..=129 {
                let expected: Vec<u64> = (0..count)
                    .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15) & ((1 << width) - 1))
                    .collect();
                let mut bytes =
                    vec![0; packed_len::<u64>(count, width, Layout::Horizontal).unwrap()];
                pack(&expected, width, Layout::Horizontal, &mut bytes).unwrap();
                let mut scalar = vec![0; count];
                unpack_portable(&bytes, width, Layout::Horizontal, &mut scalar).unwrap();
                assert_eq!(scalar, expected);
                let mut dispatched = vec![0; count];
                unpack(&bytes, width, Layout::Horizontal, &mut dispatched).unwrap();
                assert_eq!(dispatched, expected);
            }
        }
    }
}
