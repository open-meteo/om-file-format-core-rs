//! Byte indices for expanding compact fields into wire rows.
use super::Word;

// Consecutive compact fields start at any bit offset in a byte.
// Each lane selects its two input bytes, then uses a variable right
// shift or a multiply and an 8-bit right shift to align the field.
pub(super) const fn windows<const N: usize>(multiply: bool) -> [([u16; N], [u16; N]); 64] {
    let mut table = [([0; N], [0; N]); 64];
    let mut i = 0;
    while i < 64 {
        let mut lane = 0;
        while lane < N {
            let bit = lane * (i / 8 + 1) + i % 8;
            table[i].0[lane] = (bit / 8) as u16 * 257 + 256;
            let shift = (bit % 8) as u16;
            table[i].1[lane] = if multiply { 1 << (8 - shift) } else { shift };
            lane += 1;
        }
        i += 1;
    }
    table
}
pub(super) static NARROW: [([u16; 8], [u16; 8]); 64] = windows(true);

// Map marked lanes to their rank (expansion) or rank to lane (compaction).
// Out-of-range indices zero the unused lanes in either direction.
const fn shuffle_table<const MASKS: usize>(compact: bool, bytes: usize) -> [[u8; 16]; MASKS] {
    let mut table = [[255; 16]; MASKS];
    let mut mask = 0;
    while mask < MASKS {
        let mut lane = 0;
        let mut rank = 0;
        while lane < 16 / bytes {
            if mask & (1 << lane) != 0 {
                let (dst, src) = if compact { (rank, lane) } else { (lane, rank) };
                let mut byte = 0;
                while byte < bytes {
                    table[mask][bytes * dst + byte] = (bytes * src + byte) as u8;
                    byte += 1;
                }
                rank += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
}

static EXPAND16: [[u8; 16]; 256] = shuffle_table(false, 2);
static EXPAND32: [[u8; 16]; 16] = shuffle_table(false, 4);

static COMPACT16: [[u8; 16]; 256] = shuffle_table(true, 2);
static COMPACT32: [[u8; 16]; 16] = shuffle_table(true, 4);

#[inline(always)]
pub(super) fn expand<T: Word>(mask: u8) -> &'static [u8; 16] {
    if T::BITS == 16 {
        &EXPAND16[usize::from(mask)]
    } else {
        &EXPAND32[usize::from(mask)]
    }
}

#[inline(always)]
pub(super) fn compact<T: Word>(mask: u8) -> &'static [u8; 16] {
    if T::BITS == 16 {
        &COMPACT16[usize::from(mask)]
    } else {
        &COMPACT32[usize::from(mask)]
    }
}

#[cfg(target_arch = "wasm32")]
pub(super) const NIBBLES: [u8; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
