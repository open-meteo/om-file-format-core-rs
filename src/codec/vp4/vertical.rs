//! Shared full-block decoder. The parsers bound each span before a sink
//! can write. Short blocks use the horizontal wire layout.
use super::bitmap::{bitmap_bits, parse_bitmap, BitmapBlock};
use super::vbyte::{parse_vbyte, VbyteBlock};
use super::*;
use crate::codec::rows::{self, Reconstruct, RowSink, Simd, XOR};

struct UnpackedSlice<'a, T> {
    high: &'a [T; 128],
    cursor: usize,
}

impl<T: Word> UnpackedSlice<'_, T> {
    #[inline(always)]
    fn next<B: Simd<T>>(&mut self, cpu: B, mask: u8) -> B::Vector {
        // At most one exception per preceding lane, so a whole register
        // still fits here, including when the final mask is empty.
        let row = cpu.expand(&self.high[self.cursor..], mask);
        self.cursor += mask.count_ones() as usize;
        row
    }
}

struct DirectWindow<'a, V> {
    bytes: &'a [u8],
    bit: usize,
    width: usize,
    bad: V,
}

impl<V: Copy> DirectWindow<'_, V> {
    #[inline(always)]
    fn eight<T: Word>(&mut self, cpu: impl Simd<T, Vector = V>, mask: u8) -> V {
        let window = self.bytes[self.bit / 8..].first_chunk::<16>().unwrap();
        let offset = self.bit % 8;
        self.bit += mask.count_ones() as usize * self.width;
        cpu.window(window, offset, self.width, mask, &mut self.bad)
    }
}

struct BitmapSink<'a, B, U, S> {
    cpu: B,
    dst: &'a mut S,
    bitmap: &'a [u8; 16],
    b: u8,
    upper: U,
}

impl<B, U, S> BitmapSink<'_, B, U, S> {
    #[inline(always)]
    fn merge<T: Word>(&self, low: B::Vector, high: B::Vector) -> B::Vector
    where
        B: Simd<T>,
    {
        if self.b == 0 {
            high
        } else {
            self.cpu.or(low, self.cpu.shl(high, usize::from(self.b)))
        }
    }
}

impl<T: Word, B: Simd<T>, S: RowSink<T, B>> RowSink<T, B>
    for BitmapSink<'_, B, UnpackedSlice<'_, T>, S>
{
    #[inline(always)]
    fn emit_pair(&mut self, pair: usize, x: B::Vector, y: B::Vector) {
        let masks = if T::BITS == 16 {
            self.bitmap.as_chunks::<2>().0[pair]
        } else {
            let byte = self.bitmap[pair];
            [byte & 15, byte >> 4]
        };
        let first = self.upper.next(self.cpu, masks[0]);
        let second = self.upper.next(self.cpu, masks[1]);
        self.dst
            .emit_pair(pair, self.merge(x, first), self.merge(y, second));
    }
}

// Only a direct window consumes four wire rows at a time. Unpacked
// exceptions advance a pair at a time even on wider backends.
impl<T: Word, B: Simd<T>, S: RowSink<T, B>> RowSink<T, B>
    for BitmapSink<'_, B, DirectWindow<'_, B::Vector>, S>
{
    #[inline(always)]
    fn emit_pair(&mut self, pair: usize, x: B::Vector, y: B::Vector) {
        let (first, second) = if T::BITS == 32 {
            self.cpu
                .widen(self.upper.eight(self.cpu, self.bitmap[pair]))
        } else {
            let [a, b] = self.bitmap.as_chunks::<2>().0[pair];
            (self.upper.eight(self.cpu, a), self.upper.eight(self.cpu, b))
        };
        self.dst
            .emit_pair(pair, self.merge(x, first), self.merge(y, second));
    }
    #[inline(always)]
    fn emit_quad(&mut self, group: usize, low: [B::Vector; 4]) {
        let marked = if T::BITS == 16 {
            u32::from_le_bytes(self.bitmap.as_chunks::<4>().0[group])
        } else {
            u32::from(u16::from_le_bytes(self.bitmap.as_chunks::<2>().0[group]))
        };
        let upper = &mut self.upper;
        let window = &upper.bytes[upper.bit / 8..];
        let offset = upper.bit % 8;
        upper.bit += marked.count_ones() as usize * upper.width;
        let high = self
            .cpu
            .window_quad(window, offset, upper.width, marked, &mut upper.bad);
        let residuals = if self.b == 0 {
            high
        } else {
            self.cpu.merge_quad(low, high, self.b)
        };
        self.dst.emit_quad(group, residuals);
    }
}

struct PatchSink<'a, T, B, S> {
    cpu: B,
    dst: &'a mut S,
    patches: &'a [T; 128],
}
impl<T: Word, B: Simd<T>, S> PatchSink<'_, T, B, S> {
    #[inline(always)]
    fn merge(&self, row: usize, v: B::Vector) -> B::Vector {
        let start = row * (128 / T::BITS as usize);
        self.cpu.or(v, self.cpu.words(&self.patches[start..]))
    }
}
impl<T: Word, B: Simd<T>, S: RowSink<T, B>> RowSink<T, B> for PatchSink<'_, T, B, S> {
    #[inline(always)]
    fn emit_pair(&mut self, pair: usize, x: B::Vector, y: B::Vector) {
        self.dst
            .emit_pair(pair, self.merge(2 * pair, x), self.merge(2 * pair + 1, y));
    }
}

// Marked lanes only select fields inside the parsed compact span.
// Exact ends need room for one final load even after all bits were used.
#[inline(always)]
fn window<'a, T: Word, B: Simd<T>>(
    cpu: B,
    block: &BitmapBlock<'_>,
    wire: &'a [u8],
    copy: &'a mut Option<[u8; 144]>,
) -> DirectWindow<'a, B::Vector> {
    // Even an empty final mask can load at the end of the compact span.
    let bytes = wire
        .get(..block.upper.len() + 16)
        .unwrap_or_else(|| copy.insert(rows::padded(block.upper)));
    DirectWindow {
        bytes,
        bit: 0,
        width: usize::from(block.e),
        bad: cpu.splat(T::default()),
    }
}

#[inline(always)]
pub(super) fn tail<T: Word, B: Simd<T>, const MODE: u8>(
    cpu: B,
    input: &[u8],
    output: &mut [T],
    previous: u64,
    words: &mut [T; 128],
) -> FusedResult {
    // At 63 residuals even a 64-sample stream can use the padded scan.
    if MODE != ZIGZAG
        || !B::DIRECT
        || output.len() < 63
        || !matches!(input, [0x80..=0x86, 1..=8, ..])
    {
        return None;
    }
    let b = input[0] & 63;
    let block = parse_bitmap::<T>(input, b, output.len()).ok()?;
    let wire = &input[2 + block.bitmap.len()..];
    // At least 63 residuals imply 8..=16 bitmap bytes.
    let bitmap = bitmap_bits(block.bitmap).to_le_bytes();
    if !B::QUADS && b != 0 {
        cpu.unpack_horizontal(block.low, b, &mut words[..output.len()])
            .ok()?;
    }
    let mut dst = Reconstruct::<T, B, MODE>::new(cpu, words, previous);
    let mut copy = None;
    let upper = window(cpu, &block, wire, &mut copy);
    let mut sink = BitmapSink {
        cpu,
        dst: &mut dst,
        bitmap: &bitmap,
        b,
        upper,
    };
    let lanes = 128 / T::BITS as usize;
    if B::QUADS {
        // Four rows start on a byte boundary. The same window extracts
        // dense lows with every lane marked. Zeros are valid lows.
        // At most 128 six-bit fields occupy 96 bytes, plus a 32-byte load.
        let low = (b != 0).then(|| rows::padded::<128>(block.low));
        let width = usize::from(b);
        let stride = 4 * lanes * width / 8;
        let zero = cpu.splat(T::default());
        for group in 0..output.len().div_ceil(4 * lanes) {
            let values = if let Some(bytes) = &low {
                let start = group * stride;
                let mut ignored = zero;
                cpu.window_quad(&bytes[start..start + 32], 0, width, u32::MAX, &mut ignored)
            } else {
                [zero; 4]
            };
            sink.emit_quad(group, values);
        }
    } else {
        for pair in 0..output.len().div_ceil(2 * lanes) {
            let (x, y) = sink.dst.pair(pair, b);
            sink.emit_pair(pair, x, y);
        }
    }
    debug_assert_eq!(sink.upper.bit, block.k * usize::from(block.e));
    if !cpu.valid(sink.upper.bad) {
        return None;
    }
    output.copy_from_slice(&words[..output.len()]);
    Some(Ok((block.consumed, output.last().unwrap().to_u64())))
}

#[inline(always)]
fn bitmap<T: Word, B: Simd<T>, const MODE: u8>(
    block: &BitmapBlock<'_>,
    wire: &[u8],
    b: u8,
    cpu: B,
    dst: &mut impl RowSink<T, B>,
    high: &mut [T; 128],
) -> bool {
    if !B::DIRECT && block.e <= 8 {
        // Without byte shuffle, scatter a block at a time instead of
        // clearing and patching a temporary array on every SIMD row.
        high.fill(T::default());
        if block.merge(b, high).is_err() {
            return false;
        }
        let mut sink = PatchSink {
            cpu,
            dst,
            patches: high,
        };
        rows::grouped::<T, B, true>(cpu, block.low, b, &mut sink);
        return true;
    }
    let bitmap = block.bitmap.try_into().unwrap();
    if MODE != XOR && B::DIRECT && block.e <= 8 {
        let mut copy = None;
        let upper = window(cpu, block, wire, &mut copy);
        let mut sink = BitmapSink {
            cpu,
            dst,
            bitmap,
            b,
            upper,
        };
        if B::QUADS {
            rows::grouped::<T, B, true>(cpu, block.low, b, &mut sink);
        } else {
            rows::unpack(cpu, block.low, b, &mut sink);
        }
        debug_assert_eq!(sink.upper.bit, block.k * usize::from(block.e));
        return cpu.valid(sink.upper.bad);
    }
    if !cpu.unpack_high(wire, block.e, block.k, high) {
        return false;
    }
    let upper = UnpackedSlice { high, cursor: 0 };
    let mut sink = BitmapSink {
        cpu,
        dst,
        bitmap,
        b,
        upper,
    };
    if MODE == XOR {
        rows::unpack_fields(cpu, block.low, b, &mut sink);
    } else {
        rows::unpack(cpu, block.low, b, &mut sink);
    }
    debug_assert_eq!(sink.upper.cursor, block.k);
    true
}

#[inline(always)]
fn vbyte<T: Word, B: Simd<T>>(block: &VbyteBlock<'_, '_, T>, cpu: B, dst: &mut impl RowSink<T, B>) {
    // A dense patch row avoids a position branch per SIMD lane group.
    let mut patches = [T::default(); 128];
    for (&position, &upper) in block.positions.iter().zip(block.high) {
        patches[usize::from(position)] = T::from_u64(upper.to_u64() << block.width);
    }
    let mut sink = PatchSink {
        cpu,
        dst,
        patches: &patches,
    };
    rows::grouped::<T, B, true>(cpu, block.low, block.width, &mut sink);
}

// Keep horizontal tails and replay separate from the full-block loop.
#[inline(never)]
pub(super) fn remaining<T: Word, B: Simd<T>, const MODE: u8>(
    cpu: B,
    wire: &[u8],
    output: &mut [T],
    previous: u64,
) -> Result<(usize, u64)> {
    block_decode::ordinary::<T, MODE>(
        wire,
        Layout::Vertical128,
        output,
        previous,
        |input, b, layout, out| cpu.unpack_block(input, b, layout, out),
        arch::reconstruct::<T, MODE>,
    )
}

#[inline(always)]
pub(super) fn integer<T: Word, B: Simd<T>, const MODE: u8>(
    cpu: B,
    input: &[u8],
    output: &mut [T; 128],
    previous: u64,
    high: &mut [T; 128],
) -> FusedResult {
    let &header = input.first()?;
    if header == 0 || (MODE != PLAIN && header == 0x40) {
        return block_decode::simple::<T, MODE>(input, output, previous, high);
    }
    // The portable set-bit loop patches the final words directly.
    if (B::SCALAR && header >= 0x40) || header >= 0xc0 {
        return None;
    }
    let mut dst = Reconstruct::<T, B, MODE>::new(cpu, output, previous);
    match emit::<T, B, MODE>(cpu, input, high, &mut dst) {
        Ok(used) => Some(Ok((used, dst.finish()))),
        // A short zero upper needs the scalar decoder's exact partial
        // result. It restores all low words before patching in wire order.
        Err(_) if header >= 0x80 => None,
        Err(e) => Some(Err(e)),
    }
}

/// Emit a full plain, VByte or bitmap block. FPX validates every high
/// before the first store, so a failed block leaves the caller untouched.
#[inline(always)]
pub(in crate::codec) fn emit<T: Word, B: Simd<T>, const MODE: u8>(
    cpu: B,
    input: &[u8],
    high: &mut [T; 128],
    dst: &mut impl RowSink<T, B>,
) -> Result<usize> {
    let header = *input.first().ok_or(Error::Truncated)?;
    let b = header & 63;
    if b > T::BITS {
        return Err(Error::InvalidEncoding);
    }
    match header >> 6 {
        0 => {
            let end = 1 + usize::from(b) * 16;
            let low = input.get(1..end).ok_or(Error::Truncated)?;
            if MODE == ZIGZAG || MODE == XOR {
                rows::unpack_fields(cpu, low, b, dst);
            } else {
                rows::grouped::<T, B, false>(cpu, low, b, dst);
            }
            Ok(end)
        }
        1 => {
            let block = parse_vbyte(input, b, 128, high)?;
            vbyte(&block, cpu, dst);
            Ok(block.consumed)
        }
        2 => {
            let block = parse_bitmap::<T>(input, b, 128)?;
            if !bitmap::<T, B, MODE>(&block, &input[18..], b, cpu, dst, high) {
                return Err(Error::InvalidEncoding);
            }
            Ok(block.consumed)
        }
        _ => unreachable!(),
    }
}
