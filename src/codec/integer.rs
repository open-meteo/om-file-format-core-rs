//! Initial-value and single-value TurboVByte representations.
use crate::codec::{Error, Result, Word};

fn narrow<T: Word>(value: u64, consumed: usize) -> Result<(T, usize)> {
    if T::BITS < 64 && value >> T::BITS != 0 {
        return Err(Error::InvalidEncoding);
    }
    Ok((T::from_u64(value), consumed))
}

pub fn initial_len<T: Word>(value: T) -> usize {
    if T::BITS == 8 {
        return 1;
    }
    let bits = 64 - value.to_u64().leading_zeros();
    (bits.max(1) as usize).div_ceil(7).min(9)
}

pub fn encode_initial<T: Word>(value: T, output: &mut [u8]) -> Result<usize> {
    let len = initial_len(value);
    let out = output.get_mut(..len).ok_or(Error::InsufficientOutput)?;
    let x = value.to_u64();
    match len {
        1 => out[0] = x as u8,
        2 => out.copy_from_slice(&(0x8000 | x as u16).to_be_bytes()),
        3 => {
            out[0] = 0xc0 | (x >> 16) as u8;
            out[1..].copy_from_slice(&(x as u16).to_le_bytes());
        }
        4 => out.copy_from_slice(&(0xe0000000 | x as u32).to_be_bytes()),
        5 => {
            out[0] = 0xf0 | (x >> 32) as u8;
            out[1..].copy_from_slice(&(x as u32).to_le_bytes());
        }
        6 => {
            out[..2].copy_from_slice(&(0xf800 | (x >> 32) as u16).to_be_bytes());
            out[2..].copy_from_slice(&(x as u32).to_le_bytes());
        }
        7 => {
            out[0] = 0xfc | (x >> 48) as u8;
            out[1..3].copy_from_slice(&((x >> 32) as u16).to_le_bytes());
            out[3..].copy_from_slice(&(x as u32).to_le_bytes());
        }
        8 => out.copy_from_slice(&(0xfe00000000000000 | x).to_be_bytes()),
        9 => {
            out[0] = 0xff;
            out[1..].copy_from_slice(&x.to_le_bytes());
        }
        _ => unreachable!(),
    }
    Ok(len)
}

#[inline]
fn le(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |x, &byte| (x << 8) | u64::from(byte))
}

#[inline]
fn be(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0, |x, &byte| (x << 8) | u64::from(byte))
}

#[inline(always)]
pub fn decode_initial<T: Word>(input: &[u8]) -> Result<(T, usize)> {
    let first = *input.first().ok_or(Error::Truncated)?;
    if T::BITS == 8 {
        return Ok((T::from_u64(u64::from(first)), 1));
    }
    let len = first.leading_ones() as usize + 1;
    let data = input.get(..len).ok_or(Error::Truncated)?;
    let x = match len {
        1 => u64::from(first),
        2 => be(data) & 0x3fff,
        3 => (u64::from(first & 0x1f) << 16) | le(&data[1..3]),
        4 => be(data) & 0x0fffffff,
        5 => (u64::from(first & 7) << 32) | le(&data[1..]),
        6 => ((be(&data[..2]) & 0x3ff) << 32) | le(&data[2..]),
        7 => (u64::from(first & 1) << 48) | (le(&data[1..3]) << 32) | le(&data[3..]),
        8 => be(data) & 0x00ffffffffffffff,
        9 => le(&data[1..]),
        _ => unreachable!(),
    };
    narrow(x, len)
}

pub fn vbyte_len<T: Word>(value: T) -> usize {
    let x = value.to_u64();
    if T::BITS == 8 || x < 177 {
        1
    } else if x < 16561 {
        2
    } else if x < 540849 {
        3
    } else {
        1 + (64 - x.leading_zeros() as usize).div_ceil(8)
    }
}

pub fn encode_vbyte<T: Word>(value: T, output: &mut [u8]) -> Result<usize> {
    let len = vbyte_len(value);
    let out = output.get_mut(..len).ok_or(Error::InsufficientOutput)?;
    let x = value.to_u64();
    match len {
        1 => out[0] = x as u8,
        2 => {
            let delta = x - 177;
            out[0] = 177 + (delta >> 8) as u8;
            out[1] = delta as u8;
        }
        3 => {
            let delta = x - 16561;
            out[0] = 241 + (delta >> 16) as u8;
            out[1..].copy_from_slice(&(delta as u16).to_le_bytes());
        }
        _ => {
            out[0] = 249 + (len - 4) as u8;
            out[1..].copy_from_slice(&x.to_le_bytes()[..len - 1]);
        }
    }
    Ok(len)
}

#[inline(always)]
pub fn decode_vbyte<T: Word>(input: &[u8]) -> Result<(T, usize)> {
    let first = *input.first().ok_or(Error::Truncated)?;
    if T::BITS == 8 || first < 177 {
        return narrow(u64::from(first), 1);
    }
    // Canonical u16 values use at most three bytes. Keep these exact payload
    // lengths visible instead of joining the general byte-fold loop.
    // Wider/noncanonical encodings still use the general checked path below.
    if T::BITS == 16 {
        if first <= 240 {
            let low = u64::from(*input.get(1).ok_or(Error::Truncated)?);
            return narrow(177 + (u64::from(first - 177) << 8) + low, 2);
        }
        if first <= 248 {
            let data = input.get(..3).ok_or(Error::Truncated)?;
            let low = u64::from(u16::from_le_bytes([data[1], data[2]]));
            return narrow(16561 + (u64::from(first - 241) << 16) + low, 3);
        }
    }
    let (len, base, high) = match first {
        177..=240 => (2, 177, u64::from(first - 177) << 8),
        241..=248 => (3, 16561, u64::from(first - 241) << 16),
        249..=254 => (usize::from(first - 249) + 4, 0, 0),
        _ => return Err(Error::InvalidEncoding),
    };
    let data = input.get(..len).ok_or(Error::Truncated)?;
    narrow(base + high + le(&data[1..]), len)
}
