//! Length-only validation for compressed chunk streams.
//!
//! The optimized decoders intentionally operate on exact, prevalidated buffers.
//! This parser walks the same wire structure without producing values, so a
//! truncated or structurally invalid stream is rejected before an unchecked
//! kernel receives its pointer.

use crate::api::{Compression, DataType, Error};

const BLOCK: usize = 128;
const VB_MAX: u8 = 254;
const VB_BA3: u8 = 249;
const VB_BA2: u8 = 241;
const VB_OFS1: u8 = 177;

struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Cursor<'a> {
    #[inline(always)]
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    #[inline(always)]
    fn byte(&mut self) -> Result<u8, Error> {
        let value = *self.bytes.get(self.position).ok_or(Error::OutOfBounds)?;
        self.position += 1;
        Ok(value)
    }

    #[inline(always)]
    fn take(&mut self, count: usize) -> Result<&'a [u8], Error> {
        let end = self
            .position
            .checked_add(count)
            .ok_or(Error::SizeOverflow)?;
        let value = self
            .bytes
            .get(self.position..end)
            .ok_or(Error::OutOfBounds)?;
        self.position = end;
        Ok(value)
    }
}

#[inline(always)]
fn packed_bytes(count: usize, width: usize) -> Result<usize, Error> {
    count
        .checked_mul(width)
        .and_then(|bits| bits.checked_add(7))
        .map(|bits| bits / 8)
        .ok_or(Error::SizeOverflow)
}

#[inline(always)]
fn prefix_len(first: u8, bits: usize) -> Result<usize, Error> {
    match bits {
        8 => Ok(1),
        16 | 32 => Ok(match first {
            0x00..=0x7f => 1,
            0x80..=0xbf => 2,
            0xc0..=0xdf => 3,
            0xe0..=0xef => 4,
            _ => 5,
        }),
        64 => Ok(match first {
            0x00..=0x7f => 1,
            0x80..=0xbf => 2,
            0xc0..=0xdf => 3,
            0xe0..=0xef => 4,
            0xf0..=0xf7 => 5,
            0xf8..=0xfb => 6,
            0xfc..=0xfd => 7,
            0xfe => 8,
            0xff => 9,
        }),
        _ => Err(Error::InvalidDataType),
    }
}

#[inline(always)]
fn take_vbyte_values(cursor: &mut Cursor<'_>, count: usize, bits: usize) -> Result<(), Error> {
    if count == 0 {
        return Ok(());
    }
    let first = *cursor
        .bytes
        .get(cursor.position)
        .ok_or(Error::OutOfBounds)?;
    if first == VB_MAX + 1 {
        cursor.take(
            1usize
                .checked_add(count.checked_mul(bits / 8).ok_or(Error::SizeOverflow)?)
                .ok_or(Error::SizeOverflow)?,
        )?;
        return Ok(());
    }

    for _ in 0..count {
        let first = cursor.byte()?;
        let encoded = match bits {
            16 => {
                if first < VB_OFS1 {
                    1
                } else if first < VB_BA2 {
                    2
                } else {
                    3
                }
            }
            32 => {
                if first < VB_OFS1 {
                    1
                } else if first < VB_BA2 {
                    2
                } else if first < VB_BA3 {
                    3
                } else {
                    let payload = usize::from(first - VB_BA3) + 3;
                    if payload > 4 {
                        return Err(Error::OutOfBounds);
                    }
                    1 + payload
                }
            }
            64 => prefix_len(first, 64)?,
            _ => return Err(Error::OutOfBounds),
        };
        cursor.take(encoded - 1)?;
    }
    Ok(())
}

/// Fast structural check for the dominant smooth-u16 block: width zero with
/// one VByte exception. This avoids rebuilding the generic P4 mode state for
/// every row-boundary exception while retaining one exact slice check.
#[inline(always)]
fn take_single_exception_vbyte16_block(cursor: &mut Cursor<'_>) -> Result<bool, Error> {
    let remaining = &cursor.bytes[cursor.position..];
    if remaining.first() != Some(&0x40) || remaining.get(1) != Some(&1) {
        return Ok(false);
    }
    let first = *remaining.get(2).ok_or(Error::OutOfBounds)?;
    let encoded = if first < VB_OFS1 {
        1
    } else if first < VB_BA2 {
        2
    } else {
        3
    };
    let block_len = 3 + encoded;
    let block = remaining.get(..block_len).ok_or(Error::OutOfBounds)?;
    if usize::from(block[2 + encoded]) >= BLOCK {
        return Err(Error::OutOfBounds);
    }
    cursor.position += block_len;
    Ok(true)
}

#[inline(always)]
fn take_block(cursor: &mut Cursor<'_>, count: usize, bits: usize) -> Result<(), Error> {
    if count == 0 {
        return Ok(());
    }
    let header = *cursor
        .bytes
        .get(cursor.position)
        .ok_or(Error::OutOfBounds)?;
    if count == BLOCK && header == 2 {
        const WIDTH_TWO_BLOCK_BYTES: usize = 1 + BLOCK * 2 / 8;
        cursor.take(WIDTH_TWO_BLOCK_BYTES)?;
        return Ok(());
    }
    if usize::from(header) <= bits {
        cursor.byte()?;
        cursor.take(packed_bytes(count, usize::from(header))?)?;
        return Ok(());
    }
    let header = cursor.byte()?;
    let mut base_width = usize::from(if header & 0xc0 == 0xc0 {
        header & 0x3f
    } else if header & 0x40 == 0 {
        header & 0x7f
    } else {
        header & 0x3f
    });
    if bits == 64 && base_width == 63 {
        base_width = 64;
    }
    if base_width > bits {
        return Err(Error::OutOfBounds);
    }

    if header & 0xc0 == 0xc0 {
        cursor.take(base_width.div_ceil(8))?;
        return Ok(());
    }

    if header & 0x40 == 0 {
        if header & 0x80 == 0 {
            cursor.take(packed_bytes(count, base_width)?)?;
            return Ok(());
        }

        let exception_width = usize::from(cursor.byte()?);
        if exception_width == 0 || exception_width > bits {
            return Err(Error::OutOfBounds);
        }
        let bitmap = cursor.take(count.div_ceil(8))?;
        let exceptions = bitmap
            .iter()
            .enumerate()
            .map(|(index, &byte)| {
                if index + 1 == bitmap.len() && count % 8 != 0 {
                    (byte & ((1u8 << (count % 8)) - 1)).count_ones() as usize
                } else {
                    byte.count_ones() as usize
                }
            })
            .sum();
        cursor.take(packed_bytes(exceptions, exception_width)?)?;
        cursor.take(packed_bytes(count, base_width)?)?;
        return Ok(());
    }

    if bits == 8 {
        return Err(Error::OutOfBounds);
    }
    let exceptions = usize::from(cursor.byte()?);
    if exceptions > count {
        return Err(Error::OutOfBounds);
    }
    cursor.take(packed_bytes(count, base_width)?)?;
    take_vbyte_values(cursor, exceptions, bits)?;
    let positions = cursor.take(exceptions)?;
    if positions
        .iter()
        .any(|&position| usize::from(position) >= count)
    {
        return Err(Error::OutOfBounds);
    }
    Ok(())
}

#[inline(always)]
fn p4_stream_len(input: &[u8], count: usize, bits: usize) -> Result<usize, Error> {
    if count == 0 {
        return Ok(0);
    }
    let mut cursor = Cursor::new(input);
    let first = *input.first().ok_or(Error::OutOfBounds)?;
    if first < 0x80 {
        cursor.position = 1;
    } else {
        cursor.take(prefix_len(first, bits)?)?;
    }
    let remaining = count - 1;
    let mut full_blocks = remaining / BLOCK;
    const WIDTH_TWO_BLOCK_BYTES: usize = 1 + BLOCK * 2 / 8;
    const WIDTH_TWO_BATCH: usize = WIDTH_TWO_BLOCK_BYTES * 8;
    while full_blocks >= 8 {
        if bits == 16 && take_single_exception_vbyte16_block(&mut cursor)? {
            full_blocks -= 1;
            continue;
        }
        let start = cursor.position;
        let last_header = start
            .checked_add(WIDTH_TWO_BLOCK_BYTES * 7)
            .ok_or(Error::SizeOverflow)?;
        if cursor.bytes.get(last_header).is_some()
            && cursor.bytes[start] == 2
            && cursor.bytes[start + WIDTH_TWO_BLOCK_BYTES] == 2
            && cursor.bytes[start + WIDTH_TWO_BLOCK_BYTES * 2] == 2
            && cursor.bytes[start + WIDTH_TWO_BLOCK_BYTES * 3] == 2
            && cursor.bytes[start + WIDTH_TWO_BLOCK_BYTES * 4] == 2
            && cursor.bytes[start + WIDTH_TWO_BLOCK_BYTES * 5] == 2
            && cursor.bytes[start + WIDTH_TWO_BLOCK_BYTES * 6] == 2
            && cursor.bytes[last_header] == 2
        {
            cursor.take(WIDTH_TWO_BATCH)?;
            full_blocks -= 8;
        } else {
            take_block(&mut cursor, BLOCK, bits)?;
            full_blocks -= 1;
        }
    }
    for _ in 0..full_blocks {
        if bits != 16 || !take_single_exception_vbyte16_block(&mut cursor)? {
            take_block(&mut cursor, BLOCK, bits)?;
        }
    }
    take_block(&mut cursor, remaining % BLOCK, bits)?;
    Ok(cursor.position)
}

#[inline(always)]
fn fpx_stream_len(input: &[u8], count: usize, bits: usize) -> Result<usize, Error> {
    let mut cursor = Cursor::new(input);
    for _ in 0..count / BLOCK {
        cursor.byte()?;
        take_block(&mut cursor, BLOCK, bits)?;
    }
    if count % BLOCK != 0 {
        cursor.byte()?;
        take_block(&mut cursor, count % BLOCK, bits)?;
    }
    Ok(cursor.position)
}

#[inline(never)]
pub(crate) fn compressed_chunk_len(
    input: &[u8],
    count: usize,
    data_type: DataType,
    compression: Compression,
) -> Result<usize, Error> {
    let bits = match compression {
        Compression::PforDelta2dInt16 | Compression::PforDelta2dInt16Logarithmic => 16,
        Compression::FpxXor2d => match data_type {
            DataType::FloatArray => 32,
            DataType::DoubleArray => 64,
            _ => return Err(Error::InvalidDataType),
        },
        Compression::PforDelta2d => match data_type {
            DataType::Int8Array | DataType::Uint8Array => 8,
            DataType::Int16Array | DataType::Uint16Array => 16,
            DataType::Int32Array | DataType::Uint32Array | DataType::FloatArray => 32,
            DataType::Int64Array | DataType::Uint64Array | DataType::DoubleArray => 64,
            _ => return Err(Error::InvalidDataType),
        },
        Compression::None => return Ok(0),
    };
    if compression == Compression::FpxXor2d {
        fpx_stream_len(input, count, bits)
    } else {
        p4_stream_len(input, count, bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_every_truncation_rejected(
        stream: &[u8],
        count: usize,
        data_type: DataType,
        compression: Compression,
    ) {
        assert_eq!(
            compressed_chunk_len(stream, count, data_type, compression),
            Ok(stream.len())
        );
        for end in 0..stream.len() {
            assert!(
                compressed_chunk_len(&stream[..end], count, data_type, compression).is_err(),
                "accepted truncation at {end}/{}: {stream:02x?}",
                stream.len()
            );
        }
    }

    fn block_stream(bits: usize, block: Vec<u8>) -> Vec<u8> {
        let mut stream = vec![0]; // initial delta value
        stream.extend(block);
        assert!(matches!(bits, 16 | 32 | 64));
        stream
    }

    #[test]
    fn every_p4_mode_is_bounded_for_u16_u32_and_u64() {
        for (bits, data_type) in [
            (16, DataType::Int16Array),
            (32, DataType::Int32Array),
            (64, DataType::Int64Array),
        ] {
            let count = 9; // one initial value and one eight-value block
            let base_bytes = packed_bytes(count - 1, 2).unwrap();

            let mut no_exceptions = vec![2];
            no_exceptions.resize(1 + base_bytes, 0);
            assert_every_truncation_rejected(
                &block_stream(bits, no_exceptions),
                count,
                data_type,
                Compression::PforDelta2d,
            );

            assert_every_truncation_rejected(
                &block_stream(bits, vec![0xc8, 0x5a]),
                count,
                data_type,
                Compression::PforDelta2d,
            );

            let mut bitmap = vec![0x82, 5, 1, 0];
            bitmap.resize(2 + 1 + 1 + base_bytes, 0);
            assert_every_truncation_rejected(
                &block_stream(bits, bitmap),
                count,
                data_type,
                Compression::PforDelta2d,
            );

            let mut vbyte = vec![0x42, 1];
            vbyte.resize(2 + base_bytes, 0);
            vbyte.extend([1, 0]);
            assert_every_truncation_rejected(
                &block_stream(bits, vbyte),
                count,
                data_type,
                Compression::PforDelta2d,
            );
        }
    }

    #[test]
    fn fpx_blocks_are_bounded_at_every_byte() {
        for (bits, data_type) in [(32, DataType::FloatArray), (64, DataType::DoubleArray)] {
            let count = 17;
            let mut stream = vec![bits as u8, 2];
            stream.resize(2 + packed_bytes(count, 2).unwrap(), 0);
            assert_every_truncation_rejected(&stream, count, data_type, Compression::FpxXor2d);
        }
    }

    #[test]
    fn malformed_headers_counts_positions_and_vbyte_lengths_are_rejected() {
        for case in [
            vec![0, 0x7f],
            vec![0, 0x82, 0],
            vec![0, 0x42, 9],
            vec![0, 0x42, 1, 0, 0xff],
            vec![0, 0x42, 1, 0, 1, 9],
        ] {
            assert!(
                compressed_chunk_len(&case, 9, DataType::Int16Array, Compression::PforDelta2d)
                    .is_err()
            );
        }
    }

    #[test]
    fn deterministic_malformed_stream_property_never_advances_past_input() {
        let mut state = 0x6a09_e667_f3bc_c909u64;
        for case in 0..2_048usize {
            let len = case % 97;
            let mut bytes = vec![0u8; len];
            for byte in &mut bytes {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *byte = state as u8;
            }
            let count = 1 + (state as usize % 385);
            for (data_type, compression) in [
                (DataType::Int16Array, Compression::PforDelta2d),
                (DataType::Int32Array, Compression::PforDelta2d),
                (DataType::Int64Array, Compression::PforDelta2d),
                (DataType::FloatArray, Compression::FpxXor2d),
                (DataType::DoubleArray, Compression::FpxXor2d),
            ] {
                if let Ok(consumed) = compressed_chunk_len(&bytes, count, data_type, compression) {
                    assert!(consumed <= bytes.len());
                }
            }
        }
    }
}
