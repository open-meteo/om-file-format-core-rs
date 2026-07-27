// TurboPFor (PForDelta) encode/decode — scalar implementation
// Faithfully translates vp4c.c / vp4d.c (HYBRID=1 path, scalar CSIZE=128)
// using macro_rules! to generate 8/16/32/64-bit variants.
//
// Copyright (C) powturbo 2013-2019 (original C)
// Translated to Rust under GPL-2.0-only

use crate::conf::*;
use std::ptr;

#[cfg(feature = "portable-simd")]
pub mod delta_simd;
mod delta_x86;

/// A 32-byte-aligned, uninitialised stack buffer. No zero-fill cost.
/// Caller must write all elements before reading them.
#[repr(align(32))]
struct AlignedBufUninit<T: Copy, const N: usize>(core::mem::MaybeUninit<[T; N]>);

impl<T: Copy, const N: usize> AlignedBufUninit<T, N> {
    #[inline(always)]
    fn new() -> Self {
        Self(core::mem::MaybeUninit::uninit())
    }

    /// Returns a raw pointer to the first element.
    #[inline(always)]
    fn as_mut_ptr(&mut self) -> *mut T {
        self.0.as_mut_ptr() as *mut T
    }

    /// Index write helper — writes element `i` without reading uninitialised data.
    #[inline(always)]
    unsafe fn write(&mut self, i: usize, val: T) {
        (self.0.as_mut_ptr() as *mut T).add(i).write(val);
    }

    /// Read element `i`. Caller guarantees it has been written.
    #[inline(always)]
    unsafe fn read(&self, i: usize) -> T {
        *(self.0.as_ptr() as *const T).add(i)
    }

    /// Const pointer to the first element (for passing to bitpack/bitunpack).
    #[inline(always)]
    fn as_ptr(&self) -> *const T {
        self.0.as_ptr() as *const T
    }
}

// ─── Exception-merge helpers ────────────────────────────────────────────────
//
// After base values are unpacked from bit-packed storage and exception values
// are unpacked separately, we must scatter the exceptions back into the output
// array at the positions indicated by the bitmap.
//
// C TurboPFor (SSSE3 path) does this 4 bits (one nibble) at a time:
//   - Each nibble selects which of the 4 output u32 lanes receives an exception.
//   - _shuffle_32[nibble] is a precomputed __m128i byte-shuffle mask that
//     scatters 0–4 exception values into a 16-byte (4×u32) lane.
//   - _mm_shuffle_epi8 + _mm_add_epi32 merges them in 2 SSE instructions.
//
// _shuffle_32[16][16]: nibble index → 16-byte SSSE3 shuffle mask.
// 0x80 means "output byte gets zero" (SSSE3 behaviour when high bit is set).
// Each group of 4 bytes is one u32 lane; the bytes select from the *pex* input.
// Transcribed verbatim from bitunpack.c:730.

const ZZ: u8 = 0x80u8; // zero-fill sentinel: _mm_shuffle_epi8 zeroes when high bit set

#[rustfmt::skip]
static SHUFFLE_32: [[u8; 16]; 16] = [
    // nibble 0: no exceptions
    [ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ],
    // nibble 1: exception at lane 0 only
    [ 0, 1, 2, 3, ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ],
    // nibble 2: exception at lane 1 only
    [ZZ,ZZ,ZZ,ZZ,  0, 1, 2, 3, ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ],
    // nibble 3: exceptions at lanes 0,1
    [ 0, 1, 2, 3,  4, 5, 6, 7, ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ],
    // nibble 4: exception at lane 2 only
    [ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ,  0, 1, 2, 3, ZZ,ZZ,ZZ,ZZ],
    // nibble 5: exceptions at lanes 0,2
    [ 0, 1, 2, 3, ZZ,ZZ,ZZ,ZZ,  4, 5, 6, 7, ZZ,ZZ,ZZ,ZZ],
    // nibble 6: exceptions at lanes 1,2
    [ZZ,ZZ,ZZ,ZZ,  0, 1, 2, 3,  4, 5, 6, 7, ZZ,ZZ,ZZ,ZZ],
    // nibble 7: exceptions at lanes 0,1,2
    [ 0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, ZZ,ZZ,ZZ,ZZ],
    // nibble 8: exception at lane 3 only
    [ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ,  0, 1, 2, 3],
    // nibble 9: exceptions at lanes 0,3
    [ 0, 1, 2, 3, ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ,  4, 5, 6, 7],
    // nibble 10: exceptions at lanes 1,3
    [ZZ,ZZ,ZZ,ZZ,  0, 1, 2, 3, ZZ,ZZ,ZZ,ZZ,  4, 5, 6, 7],
    // nibble 11: exceptions at lanes 0,1,3
    [ 0, 1, 2, 3,  4, 5, 6, 7, ZZ,ZZ,ZZ,ZZ,  8, 9,10,11],
    // nibble 12: exceptions at lanes 2,3
    [ZZ,ZZ,ZZ,ZZ, ZZ,ZZ,ZZ,ZZ,  0, 1, 2, 3,  4, 5, 6, 7],
    // nibble 13: exceptions at lanes 0,2,3
    [ 0, 1, 2, 3, ZZ,ZZ,ZZ,ZZ,  4, 5, 6, 7,  8, 9,10,11],
    // nibble 14: exceptions at lanes 1,2,3
    [ZZ,ZZ,ZZ,ZZ,  0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11],
    // nibble 15: all 4 lanes have exceptions
    [ 0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15],
];

/// Scalar fallback: scatter exception values into `out` at positions given by bitmap `bb`.
/// `ex[k]` is already the raw exception delta; we left-shift by `b` before adding.
#[inline]
unsafe fn merge_exceptions_scalar_u32(
    out: *mut u32,
    bb: &[u64; 4],
    ex: *const u32,
    b: u32,
    n: usize,
) {
    let mut k = 0usize;
    for (word_idx, &word) in bb.iter().enumerate() {
        let mut u = word;
        while u != 0 {
            let bit = u.trailing_zeros() as usize;
            let idx = word_idx * 64 + bit;
            if idx < n {
                *out.add(idx) = (*out.add(idx)).wrapping_add((*ex.add(k)).wrapping_shl(b));
            }
            k += 1;
            u &= u - 1;
        }
    }
}

/// SSSE3-accelerated exception scatter for u32.
///
/// Processes the bitmap 4 bits (one nibble) at a time, matching C's VO32 macro:
///   _mm_shuffle_epi8(slli(pex, b), SHUFFLE_32[nibble]) + base_lane
///
/// Each nibble covers 4 consecutive output elements; the shuffle mask scatters
/// 0–4 consecutive exception values (already loaded from `ex`) into the correct
/// byte positions among those 4 u32 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn merge_exceptions_ssse3_u32(
    out: *mut u32,
    bb: &[u64; 4],
    ex: *const u32,
    b: u32,
    n: usize,
) {
    use core::arch::x86_64::*;

    let mut pex = ex;
    // Process each 64-bit bitmap word (covers 64 output elements = 16 nibbles).
    for (word_idx, &word) in bb.iter().enumerate() {
        if word == 0 {
            continue; // no exceptions in this 64-element band — skip entirely
        }
        let base_out = out.add(word_idx * 64);
        // 16 nibbles per 64-bit word; each nibble covers 4 output u32 elements.
        for nibble_idx in 0..16usize {
            let nibble = ((word >> (nibble_idx * 4)) & 0xf) as usize;
            let out_lane = base_out.add(nibble_idx * 4);

            // Bounds check: skip nibbles entirely beyond n.
            let lane_start = word_idx * 64 + nibble_idx * 4;
            if lane_start >= n {
                break;
            }

            if nibble == 0 {
                continue; // no exceptions in this 4-element lane
            }

            // Load up to 4 consecutive exception values and shift left by b.
            // _mm_sll_epi32 takes the shift count from a separate xmm register
            // (lower 64 bits used as a u64 count) — accepts runtime values unlike slli.
            let ex_vec = _mm_loadu_si128(pex as *const __m128i);
            let shift_vec = _mm_cvtsi64_si128(b as i64);
            let ex_shifted = _mm_sll_epi32(ex_vec, shift_vec);

            // Shuffle exceptions into their correct lane positions.
            let mask = _mm_loadu_si128(SHUFFLE_32[nibble].as_ptr() as *const __m128i);
            let scattered = _mm_shuffle_epi8(ex_shifted, mask);

            // How many elements of this lane are actually within bounds?
            let lane_end = (lane_start + 4).min(n);
            let valid = lane_end - lane_start;

            if valid == 4 {
                // Full lane: load, add, store.
                let base_vec = _mm_loadu_si128(out_lane as *const __m128i);
                let result = _mm_add_epi32(base_vec, scattered);
                _mm_storeu_si128(out_lane as *mut __m128i, result);
            } else {
                // Partial lane at the tail: fall back to scalar for safety.
                let mut tmp = [0u32; 4];
                _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, scattered);
                for j in 0..valid {
                    *out_lane.add(j) = (*out_lane.add(j)).wrapping_add(tmp[j]);
                }
            }

            // Advance exception pointer by popcount(nibble).
            pex = pex.add((nibble as u32).count_ones() as usize);
        }
    }
}

/// Unpack a full high-width vertical u32 block and merge bitmap exceptions.
///
/// This mirrors TurboPFor's `_bitunpack128v32`: each unpacked four-value lane is
/// combined with its exception nibble before being stored. The accepted corpus
/// reaches this path at widths 26..31; narrower bitmap blocks use the compact
/// two-pass fallback below rather than expanding another large set of width kernels.
///
/// Safety: `input` contains `b * 16` readable bytes, `output` has room for 128
/// values, `exceptions` contains every bitmap-selected value plus three initialized
/// padding values, and `bitmap` contains 16 readable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
#[inline(never)]
#[allow(unused_assignments)] // Each width's final unrolled lane advances a now-dead cursor.
unsafe fn bitunpack128v32_exceptions_ssse3(
    input: &[u8],
    output: &mut [u32; CSIZE],
    b: u32,
    exceptions: &[u32],
    bitmap: &[u8; CSIZE / 8],
) -> *mut u8 {
    use core::arch::x86_64::*;

    // Keep the exact, non-overlapping borrows at this call boundary so LLVM can
    // retain C's `restrict` assumptions. The unrolled kernel itself uses raw
    // pointers to avoid bounds checks.
    let input = input.as_ptr();
    let output = output.as_mut_ptr();
    let mut exceptions = exceptions.as_ptr();
    let bitmap = bitmap.as_ptr();

    macro_rules! unpack_lane {
        (
            $packed_word:ident,
            $width:literal,
            $lane:literal,
            $next_lane:literal,
            $nibble:expr
        ) => {{
            const BIT: usize = $lane * $width;
            const WORD: usize = BIT / 32;
            const SHIFT: i32 = (BIT & 31) as i32;
            const CROSSES: bool = SHIFT as usize + $width > 32;
            let mut high = _mm_setzero_si128();
            if CROSSES {
                high = _mm_loadu_si128(input.add((WORD + 1) * 16).cast());
            }
            let mut base = if SHIFT == 0 {
                $packed_word
            } else {
                _mm_srli_epi32::<SHIFT>($packed_word)
            };
            if CROSSES {
                base = _mm_or_si128(base, _mm_slli_epi32::<{ 32 - SHIFT }>(high));
            }
            let mask = _mm_set1_epi32(if $width == 32 {
                -1
            } else {
                ((1u32 << $width) - 1) as i32
            });
            base = _mm_and_si128(base, mask);

            let nibble = $nibble;
            let exception_values = _mm_loadu_si128(exceptions.cast());
            let shift_count = _mm_cvtsi32_si128(b as i32);
            let exception_values = _mm_sll_epi32(exception_values, shift_count);
            let shuffle = _mm_loadu_si128(SHUFFLE_32[nibble as usize].as_ptr().cast::<__m128i>());
            let merged = _mm_add_epi32(base, _mm_shuffle_epi8(exception_values, shuffle));
            _mm_storeu_si128(output.add($lane * 4).cast(), merged);
            exceptions = exceptions.add(nibble.count_ones() as usize);

            const NEXT_WORD: usize = $next_lane * $width / 32;
            if NEXT_WORD != WORD {
                $packed_word = if CROSSES {
                    high
                } else {
                    _mm_loadu_si128(input.add(NEXT_WORD * 16).cast())
                };
            }
        }};
    }

    macro_rules! unpack_pair {
        (
            $packed_word:ident,
            $width:literal,
            $even_lane:literal,
            $odd_lane:literal,
            $next_lane:literal
        ) => {{
            let bitmap_byte = *bitmap.add($even_lane / 2);
            unpack_lane!(
                $packed_word,
                $width,
                $even_lane,
                $odd_lane,
                bitmap_byte & 0x0f
            );
            unpack_lane!(
                $packed_word,
                $width,
                $odd_lane,
                $next_lane,
                bitmap_byte >> 4
            );
        }};
    }

    macro_rules! unpack_width {
        ($width:literal) => {{
            let mut packed_word = _mm_loadu_si128(input.cast());
            unpack_pair!(packed_word, $width, 0, 1, 2);
            unpack_pair!(packed_word, $width, 2, 3, 4);
            unpack_pair!(packed_word, $width, 4, 5, 6);
            unpack_pair!(packed_word, $width, 6, 7, 8);
            unpack_pair!(packed_word, $width, 8, 9, 10);
            unpack_pair!(packed_word, $width, 10, 11, 12);
            unpack_pair!(packed_word, $width, 12, 13, 14);
            unpack_pair!(packed_word, $width, 14, 15, 16);
            unpack_pair!(packed_word, $width, 16, 17, 18);
            unpack_pair!(packed_word, $width, 18, 19, 20);
            unpack_pair!(packed_word, $width, 20, 21, 22);
            unpack_pair!(packed_word, $width, 22, 23, 24);
            unpack_pair!(packed_word, $width, 24, 25, 26);
            unpack_pair!(packed_word, $width, 26, 27, 28);
            unpack_pair!(packed_word, $width, 28, 29, 30);
            unpack_pair!(packed_word, $width, 30, 31, 31);
        }};
    }

    macro_rules! dispatch_width {
        ($($width:literal),+ $(,)?) => {
            match b {
                $($width => unpack_width!($width),)+
                _ => unreachable!("fused bitmap base width must be in 26..=31"),
            }
        };
    }
    dispatch_width!(26, 27, 28, 29, 30, 31);
    let _ = exceptions;
    input.add(b as usize * 16) as *mut u8
}

#[inline(always)]
unsafe fn prefetch_input<T>(ip: *const T) {
    #[cfg(target_arch = "x86_64")]
    core::arch::x86_64::_mm_prefetch(
        ip.wrapping_add(crate::conf::PREFETCH_DISTANCE) as *const i8,
        core::arch::x86_64::_MM_HINT_T0,
    );
}

// ─── Constants ─────────────────────────────────────────────────────────────

pub const P4D_MAX: usize = 256;
const CSIZE: usize = 128;

// ─── Low-level helpers ─────────────────────────────────────────────────────

#[inline(always)]
fn pad8(x: u32) -> u32 {
    (x + 7) / 8
}

/// Load 8 bytes little-endian (unaligned).
#[inline(always)]
unsafe fn load64(p: *const u8) -> u64 {
    ptr::read_unaligned(p as *const u64)
}

/// Store 8 bytes little-endian (unaligned).
#[inline(always)]
unsafe fn store64(p: *mut u8, v: u64) {
    ptr::write_unaligned(p as *mut u64, v);
}

/// Extract the low `b` bits of `x`.  Returns `x` unchanged when `b == 64`.
#[inline(always)]
fn bzhi64(x: u64, b: u32) -> u64 {
    if b == 0 {
        return 0;
    }
    if b >= 64 {
        return x;
    }
    x & ((1u64 << b) - 1)
}

#[inline(always)]
fn popcnt(x: u64) -> u32 {
    x.count_ones()
}

#[inline(always)]
fn ctz64(x: u64) -> u32 {
    x.trailing_zeros()
}

// ─── Scalar bit-pack / bit-unpack ─────────────────────────────────────────
//
// Pack `n` values of `b` bits each from `inp` into the byte stream at `out`.
// Returns a pointer past the last written byte.
// The algorithm streams bits through a u64 accumulator.

macro_rules! def_bitpack {
    ($name:ident, $T:ty, $bits:expr) => {
        #[inline]
        unsafe fn $name(inp: *const $T, n: u32, out: *mut u8, b: u32) -> *mut u8 {
            if b == 0 || n == 0 {
                return out;
            }
            // br = bits accumulated in bw (0..=63)
            let mut bw: u64 = 0;
            let mut br: u32 = 0;
            let mut op = out;
            for i in 0..n as usize {
                let v = (*inp.add(i)) as u64;
                bw |= v << br;
                br += b;
                if br >= 64 {
                    // Accumulator full: flush 8 bytes, carry overflow into new bw.
                    store64(op, bw);
                    op = op.add(8);
                    br -= 64;
                    bw = if br > 0 { v >> (b - br) } else { 0 };
                }
            }
            // Flush remaining bits (at most 7 bytes).
            if br > 0 {
                store64(op, bw);
                op = op.add(((br + 7) >> 3) as usize);
            }
            op
        }
    };
}

def_bitpack!(bitpack8, u8, 8);

/// Pack 16-bit values through the native horizontal bitpacking module.
/// Zero-extends u16→u32 and delegates to `bitpack32`.
/// Output bytes are identical to the original scalar bitpack16 since only the low b bits (≤16) matter.
#[inline]
unsafe fn bitpack16(inp: *const u16, n: u32, out: *mut u8, b: u32) -> *mut u8 {
    if b == 0 || n == 0 {
        return out;
    }
    let full_blocks = (n as usize) / 32;
    let remainder = (n as usize) % 32;
    let mut op = out;
    let mut tmp = [0u32; 32];

    for block in 0..full_blocks {
        for i in 0..32 {
            tmp[i] = *inp.add(block * 32 + i) as u32;
        }
        op = crate::bitpack_::bitpack32(tmp.as_ptr(), 32, op, b);
    }

    if remainder > 0 {
        let base = full_blocks * 32;
        for i in 0..remainder {
            tmp[i] = *inp.add(base + i) as u32;
        }
        op = crate::bitpack_::bitpack32(tmp.as_ptr(), remainder, op, b);
    }
    op
}

/// Pack 32-bit values using the C-format TurboPFor bitpack layout.
/// Delegates to the native scalar `crate::bitpack_::bitpack32` kernel.
#[inline]
unsafe fn bitpack32(inp: *const u32, n: u32, out: *mut u8, b: u32) -> *mut u8 {
    crate::bitpack_::bitpack32(inp, n as usize, out, b)
}

/// Pack exactly 128 u32 values using the vertical SSE-compatible layout.
/// Used by `_p4enc128v32` for full CSIZE=128 blocks (matches C `_p4enc128v32`).
#[inline]
unsafe fn bitpack128v32_block(inp: *const u32, _n: u32, out: *mut u8, b: u32) -> *mut u8 {
    crate::bitpack_::bitpack128v32(inp, out, b)
}

/// Unpack exactly 128 u32 values using the vertical SSE-compatible layout.
/// Used by `_p4dec128v32` for full CSIZE=128 blocks.
///
/// Keep the width dispatcher out of callers: expanding all 32 straight-line
/// kernels into every VP4/TurboFloat wrapper causes severe instruction-cache
/// growth, while C likewise retains one out-of-line dispatcher.
#[inline(never)]
unsafe fn bitunpack128v32_block(inp: *const u8, _n: u32, out: *mut u32, b: u32) -> *mut u8 {
    crate::bitpack_::bitunpack128v32(inp, out, b) as *mut u8
}

/// Pack 128 u16 values in C's eight-lane vertical layout. Each SIMD lane is
/// an independent 16-value bit stream; output words are interleaved by lane.
#[inline(always)]
unsafe fn bitpack128v16_block(inp: *const u16, _n: u32, out: *mut u8, b: u32) -> *mut u8 {
    crate::bitpack_::bitpack128v16(inp, out, b)
}

/// Inverse of `bitpack128v16_block`.
#[inline(always)]
unsafe fn bitunpack128v16_block(inp: *const u8, _n: u32, out: *mut u16, b: u32) -> *mut u8 {
    crate::bitpack_::bitunpack128v16(inp, out, b) as *mut u8
}

// 64-bit needs special-case for `b == 64` (shift by 64 is UB in C, wrapping in Rust).
unsafe fn bitpack64(inp: *const u64, n: u32, out: *mut u8, b: u32) -> *mut u8 {
    if b == 0 || n == 0 {
        return out;
    }
    if b == 64 {
        // Each value takes exactly 8 bytes.
        let mut op = out;
        for i in 0..n as usize {
            store64(op, *inp.add(i));
            op = op.add(8);
        }
        return op;
    }
    let mut bw: u64 = 0;
    let mut br: u32 = 0;
    let mut op = out;
    for i in 0..n as usize {
        let v = *inp.add(i);
        bw |= v << br;
        br += b;
        if br >= 64 {
            store64(op, bw);
            op = op.add(8);
            br -= 64;
            bw = if br > 0 { v >> (b - br) } else { 0 };
        }
    }
    if br > 0 {
        store64(op, bw);
        op = op.add(((br + 7) >> 3) as usize);
    }
    op
}

/// Match C's `bitpack128v64`: widths through 32 use the vertical four-lane
/// layout, while wider values retain the horizontal 64-bit layout.
#[inline(always)]
unsafe fn bitpack128v64_block(inp: *const u64, n: u32, out: *mut u8, b: u32) -> *mut u8 {
    if b > 32 {
        return bitpack64(inp, n, out, b);
    }

    debug_assert_eq!(n, CSIZE as u32);
    let mut narrowed = AlignedBufUninit::<u32, { CSIZE + 32 }>::new();
    // C's SSE2 `IP32` macro combines two adjacent 128-bit u64 loads into
    // `[v2, v3, v0, v1]`. Preserve that lane order before using the shared
    // u32 vertical backend.
    for i in (0..CSIZE).step_by(4) {
        narrowed.write(i, *inp.add(i + 2) as u32);
        narrowed.write(i + 1, *inp.add(i + 3) as u32);
        narrowed.write(i + 2, *inp.add(i) as u32);
        narrowed.write(i + 3, *inp.add(i + 1) as u32);
    }
    bitpack128v32_block(narrowed.as_ptr(), n, out, b)
}

// Unpack `n` values of `b` bits each from `inp` into `out`.
// Returns a pointer past the last consumed byte.

macro_rules! def_bitunpack {
    ($name:ident, $T:ty) => {
        #[inline]
        unsafe fn $name(inp: *const u8, n: u32, out: *mut $T, b: u32) -> *mut u8 {
            if b == 0 || n == 0 {
                // Zero-fill output when b==0 (all values are zero).
                for i in 0..n as usize {
                    *out.add(i) = 0 as $T;
                }
                return inp as *mut u8;
            }
            let mask = bzhi64(u64::MAX, b);
            // bw = current 64-bit window of packed bits.
            // br = number of bits already consumed from bw (0..63).
            let mut bw = load64(inp);
            let mut br: u32 = 0;
            let mut ip = inp.add(8);
            for i in 0..n as usize {
                let val: u64 = if br + b <= 64 {
                    // Value fits entirely within current word.
                    (bw >> br) & mask
                } else {
                    // Value spans word boundary: take low bits from current word,
                    // load next word, take high bits from new word.
                    let low_bits = 64 - br;
                    let lo = (bw >> br) & bzhi64(u64::MAX, low_bits);
                    bw = load64(ip);
                    ip = ip.add(8);
                    let hi = bw & bzhi64(u64::MAX, b - low_bits);
                    lo | (hi << low_bits)
                };
                *out.add(i) = val as $T;
                br += b;
                if br >= 64 {
                    if br > 64 {
                        // Already loaded next word above; adjust br.
                        br -= 64;
                    } else {
                        // br == 64: load next word for next iteration.
                        bw = load64(ip);
                        ip = ip.add(8);
                        br = 0;
                    }
                }
            }
            // Return exact bytes consumed.
            inp.add(((n * b + 7) / 8) as usize) as *mut u8
        }
    };
}

def_bitunpack!(bitunpack8, u8);

/// Unpack 16-bit values using SIMD-accelerated bitunpacking via the bitpack_ module.
/// Unpack u16 values directly — no u32 scratch buffer.
#[inline]
unsafe fn bitunpack16(inp: *const u8, n: u32, out: *mut u16, b: u32) -> *mut u8 {
    crate::bitpack_::scalar::bitunpack16(inp, n as usize, out, b) as *mut u8
}

/// Unpack 32-bit values using the C-format TurboPFor bitpack layout.
/// Delegates to the native scalar `crate::bitpack_::bitunpack32` kernel.
#[inline]
unsafe fn bitunpack32(inp: *const u8, n: u32, out: *mut u32, b: u32) -> *mut u8 {
    crate::bitpack_::bitunpack32(inp, n as usize, out, b) as *mut u8
}

/// The V3 LUT codec stores 64 offsets per segment: one starting value followed
/// by exactly 63 horizontal deltas. Keeping that fixed trip count visible lets
/// LLVM emit the same straight-line load/shift shape as C's width templates.
#[inline(always)]
unsafe fn bitunpack64_lut_width<const B: usize>(inp: *const u8, out: *mut u64) -> *mut u8 {
    const VALUES: usize = 63;
    let mask = (1u64 << B) - 1;
    for index in 0..VALUES - 7 {
        let bit = index * B;
        let byte = bit / 8;
        let shift = bit & 7;
        let window = core::ptr::read_unaligned(inp.add(byte).cast::<u64>());
        *out.add(index) = (window >> shift) & mask;
    }
    for index in VALUES - 7..VALUES {
        let bit = index * B;
        let byte = bit / 8;
        let shift = bit & 7;
        let value_bytes = (shift + B).div_ceil(8);
        let mut window = 0u64;
        for offset in 0..value_bytes {
            window |= (*inp.add(byte + offset) as u64) << (offset * 8);
        }
        *out.add(index) = (window >> shift) & mask;
    }
    inp.add((VALUES * B).div_ceil(8)) as *mut u8
}

unsafe fn bitunpack64(inp: *const u8, n: u32, out: *mut u64, b: u32) -> *mut u8 {
    if b == 0 || n == 0 {
        for i in 0..n as usize {
            *out.add(i) = 0;
        }
        return inp as *mut u8;
    }
    if b == 64 {
        core::ptr::copy_nonoverlapping(inp, out.cast::<u8>(), n as usize * 8);
        return inp.add(n as usize * 8) as *mut u8;
    }
    if n == 63 {
        if b == 9 {
            return bitunpack64_lut_width::<9>(inp, out);
        }
        if b == 10 {
            return bitunpack64_lut_width::<10>(inp, out);
        }
    }
    let mask = bzhi64(u64::MAX, b);
    let mut bw = load64(inp);
    let mut br: u32 = 0;
    let mut ip = inp.add(8);
    for i in 0..n as usize {
        let val: u64 = if br + b <= 64 {
            (bw >> br) & mask
        } else {
            let low_bits = 64 - br;
            let lo = (bw >> br) & bzhi64(u64::MAX, low_bits);
            bw = load64(ip);
            ip = ip.add(8);
            let hi = bw & bzhi64(u64::MAX, b - low_bits);
            lo | (hi << low_bits)
        };
        *out.add(i) = val;
        br += b;
        if br >= 64 {
            if br > 64 {
                br -= 64;
            } else {
                bw = load64(ip);
                ip = ip.add(8);
                br = 0;
            }
        }
    }
    inp.add(((n * b + 7) / 8) as usize) as *mut u8
}

/// Direct indexed full-block unpack for C's horizontal u64 layout.
///
/// Const widths remove the loop-carried bit-window dependency in `bitunpack64`.
/// The final three values use exact byte loads so the kernel never reads beyond
/// the block's declared payload.
#[inline(always)]
unsafe fn bitunpack128v64_horizontal_width<const B: usize>(
    inp: *const u8,
    out: *mut u64,
) -> *mut u8 {
    const VALUES: usize = 128;
    let mask = if B == 64 { u64::MAX } else { (1u64 << B) - 1 };
    for index in 0..VALUES - 3 {
        let bit = index * B;
        let byte = bit / 8;
        let shift = bit & 7;
        let window = core::ptr::read_unaligned(inp.add(byte).cast::<u128>());
        *out.add(index) = ((window >> shift) as u64) & mask;
    }
    for index in VALUES - 3..VALUES {
        let bit = index * B;
        let byte = bit / 8;
        let shift = bit & 7;
        let bytes = (shift + B).div_ceil(8);
        let mut window = 0u128;
        for offset in 0..bytes {
            window |= (*inp.add(byte + offset) as u128) << (offset * 8);
        }
        *out.add(index) = ((window >> shift) as u64) & mask;
    }
    inp.add(B * 16) as *mut u8
}

#[cfg(target_arch = "x86_64")]
const fn u64_unpack_byte_indices<const B: usize, const EXTRA: usize>() -> [u8; 64] {
    let mut indices = [0u8; 64];
    let mut lane = 0;
    while lane < 8 {
        let byte = lane * B / 8;
        let mut offset = 0;
        while offset < 8 {
            indices[lane * 8 + offset] = (byte + EXTRA + offset) as u8;
            offset += 1;
        }
        lane += 1;
    }
    indices
}

/// Decode eight high-width u64 values from each compact byte group.
///
/// For widths 33..63, eight values occupy exactly `B` bytes. VBMI gathers the
/// eight overlapping little-endian windows with one byte permute, after which
/// AVX-512 variable shifts align and mask the values. The final masked load
/// keeps all input reads within the declared 128-value payload.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
unsafe fn bitunpack128v64_horizontal_avx512<const B: usize>(
    inp: *const u8,
    out: *mut u64,
) -> *mut u8 {
    use core::arch::x86_64::*;

    debug_assert!(B > 32 && B < 64);
    const VALUES_PER_GROUP: usize = 8;
    let byte_indices = u64_unpack_byte_indices::<B, 0>();
    let upper_byte_indices = u64_unpack_byte_indices::<B, 8>();
    let indices = _mm512_loadu_si512(byte_indices.as_ptr().cast());
    let upper_indices = _mm512_loadu_si512(upper_byte_indices.as_ptr().cast());
    let shifts = _mm512_setr_epi64(
        0,
        (B & 7) as i64,
        ((2 * B) & 7) as i64,
        ((3 * B) & 7) as i64,
        ((4 * B) & 7) as i64,
        ((5 * B) & 7) as i64,
        ((6 * B) & 7) as i64,
        ((7 * B) & 7) as i64,
    );
    let upper_shifts = _mm512_setr_epi64(
        64,
        (64 - (B & 7)) as i64,
        (64 - ((2 * B) & 7)) as i64,
        (64 - ((3 * B) & 7)) as i64,
        (64 - ((4 * B) & 7)) as i64,
        (64 - ((5 * B) & 7)) as i64,
        (64 - ((6 * B) & 7)) as i64,
        (64 - ((7 * B) & 7)) as i64,
    );
    let mask = _mm512_set1_epi64(((1u64 << B) - 1) as i64);
    let load_mask = (1u64 << B) - 1;

    for group in 0..CSIZE / VALUES_PER_GROUP {
        let packed = _mm512_maskz_loadu_epi8(load_mask, inp.add(group * B).cast());
        let windows = _mm512_permutexvar_epi8(indices, packed);
        let upper_windows = _mm512_permutexvar_epi8(upper_indices, packed);
        let values = _mm512_or_si512(
            _mm512_srlv_epi64(windows, shifts),
            _mm512_sllv_epi64(upper_windows, upper_shifts),
        );
        let values = _mm512_and_si512(values, mask);
        _mm512_storeu_si512(out.add(group * VALUES_PER_GROUP).cast(), values);
    }
    inp.add(B * 16) as *mut u8
}

/// Match C's `bitunpack128v64`, widening the vertical 32-bit lanes for base
/// widths through 32 and retaining horizontal unpacking for wider bases.
#[inline(never)]
unsafe fn bitunpack128v64_block(inp: *const u8, n: u32, out: *mut u64, b: u32) -> *mut u8 {
    if b > 32 {
        debug_assert_eq!(n, CSIZE as u32);
        if b == 64 {
            return bitunpack64(inp, n, out, b);
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512vbmi") {
            macro_rules! dispatch_avx512 {
                ($($width:literal),+ $(,)?) => {
                    match b {
                        $($width => return bitunpack128v64_horizontal_avx512::<$width>(inp, out),)+
                        _ => {}
                    }
                };
            }
            dispatch_avx512!(55, 60, 61, 62);
        }
        macro_rules! dispatch {
            ($($width:literal),+ $(,)?) => {
                return match b {
                    $($width => bitunpack128v64_horizontal_width::<$width>(inp, out),)+
                    _ => unreachable!("u64 horizontal width must be in 33..64"),
                };
            };
        }
        dispatch!(
            33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54,
            55, 56, 57, 58, 59, 60, 61, 62, 63
        );
    }

    debug_assert_eq!(n, CSIZE as u32);
    let mut narrowed = AlignedBufUninit::<u32, { CSIZE + 32 }>::new();
    let ip = bitunpack128v32_block(inp, n, narrowed.as_mut_ptr(), b);
    for i in (0..CSIZE).step_by(4) {
        *out.add(i) = narrowed.read(i + 2) as u64;
        *out.add(i + 1) = narrowed.read(i + 3) as u64;
        *out.add(i + 2) = narrowed.read(i) as u64;
        *out.add(i + 3) = narrowed.read(i + 1) as u64;
    }
    ip
}

// ─── Variable-byte helpers (vbxput / vbxget) ──────────────────────────────
// These encode the block start value before each p4nd* block.

unsafe fn vbxput8(op: &mut *mut u8, x: u8) {
    **op = x;
    *op = op.add(1);
}
unsafe fn vbxget8(ip: &mut *const u8, x: &mut u8) {
    *x = **ip;
    *ip = ip.add(1);
}

unsafe fn vbxput16(op: &mut *mut u8, x: u16) {
    vbxput32(op, x as u32);
}
unsafe fn vbxget16(ip: &mut *const u8, x: &mut u16) {
    let mut tmp = 0u32;
    vbxget32(ip, &mut tmp);
    *x = tmp as u16;
}

unsafe fn vbxput32(op: &mut *mut u8, x: u32) {
    if x < (1 << 7) {
        **op = x as u8;
        *op = op.add(1);
    } else if x < (1 << 14) {
        stou16(*op, bswap16((x | 0x8000) as u16));
        *op = op.add(2);
    } else if x < (1 << 21) {
        **op = ((x >> 16) | 0xc0) as u8;
        stou16(op.add(1), x as u16);
        *op = op.add(3);
    } else if x < (1 << 28) {
        stou32(*op, bswap32(x | 0xe0000000));
        *op = op.add(4);
    } else {
        **op = 0xf0;
        stou32(op.add(1), x);
        *op = op.add(5);
    }
}
unsafe fn vbxget32(ip: &mut *const u8, x: &mut u32) {
    let b0 = **ip;
    *ip = ip.add(1);
    if b0 < 0x80 {
        *x = b0 as u32;
    } else if b0 < 0xc0 {
        let b1 = **ip;
        *ip = ip.add(1);
        *x = ((b0 as u32 & 0x3f) << 8) | b1 as u32;
    } else if b0 < 0xe0 {
        let lo = ctou16(*ip);
        *ip = ip.add(2);
        *x = ((b0 as u32 & 0x1f) << 16) | lo as u32;
    } else if b0 < 0xf0 {
        // 4-byte big-endian with top nibble 0xe
        let v = bswap32(ctou32(ip.sub(1))) & 0x0fff_ffff;
        *ip = ip.add(3);
        *x = v;
    } else {
        *x = ctou32(*ip);
        *ip = ip.add(4);
    }
}

unsafe fn vbxput64(op: &mut *mut u8, x: u64) {
    if x < (1 << 7) {
        **op = x as u8;
        *op = op.add(1);
    } else if x < (1u64 << 14) {
        stou16(*op, bswap16((x | 0x8000) as u16));
        *op = op.add(2);
    } else if x < (1u64 << 21) {
        **op = ((x >> 16) | 0xc0) as u8;
        stou16(op.add(1), x as u16);
        *op = op.add(3);
    } else if x < (1u64 << 28) {
        stou32(*op, bswap32((x | 0xe000_0000) as u32));
        *op = op.add(4);
    } else if x < (1u64 << 35) {
        **op = ((x >> 32) | 0xf0) as u8;
        stou32(op.add(1), x as u32);
        *op = op.add(5);
    } else if x < (1u64 << 42) {
        stou16(*op, bswap16(((x >> 32) | 0xf800) as u16));
        stou32(op.add(2), x as u32);
        *op = op.add(6);
    } else if x < (1u64 << 49) {
        **op = ((x >> 48) | 0xfc) as u8;
        stou16(op.add(1), (x >> 32) as u16);
        stou32(op.add(3), x as u32);
        *op = op.add(7);
    } else if x < (1u64 << 56) {
        stou64(*op, bswap64(x | 0xfe00_0000_0000_0000u64));
        *op = op.add(8);
    } else {
        **op = 0xff;
        stou64(op.add(1), x);
        *op = op.add(9);
    }
}
unsafe fn vbxget64(ip: &mut *const u8, x: &mut u64) {
    let b0 = **ip;
    *ip = ip.add(1);
    if b0 < 0x80 {
        *x = b0 as u64;
    } else if b0 < 0xc0 {
        let b1 = **ip;
        *ip = ip.add(1);
        *x = ((b0 as u64 & 0x3f) << 8) | b1 as u64;
    } else if b0 < 0xe0 {
        let lo = ctou16(*ip);
        *ip = ip.add(2);
        *x = ((b0 as u64 & 0x1f) << 16) | lo as u64;
    } else if b0 < 0xf0 {
        let v = bswap32(ctou32(ip.sub(1))) & 0x0fff_ffff;
        *ip = ip.add(3);
        *x = v as u64;
    } else if b0 < 0xf8 {
        let v = ctou32(*ip);
        *ip = ip.add(4);
        *x = ((b0 as u64 & 0x07) << 32) | v as u64;
    } else if b0 < 0xfc {
        let hi = ctou16(*ip);
        *ip = ip.add(2);
        let lo = ctou32(*ip);
        *ip = ip.add(4);
        *x = ((b0 as u64 & 0x03) << 40) | ((hi as u64) << 24) | lo as u64;
    } else if b0 < 0xfe {
        let hi = **ip as u64;
        *ip = ip.add(1);
        let mid = ctou16(*ip) as u64;
        *ip = ip.add(2);
        let lo = ctou32(*ip) as u64;
        *ip = ip.add(4);
        *x = ((b0 as u64 & 0x01) << 48) | (hi << 40) | (mid << 24) | lo;
    } else if b0 < 0xff {
        *x = bswap64(load64(ip.sub(1))) & 0x00ff_ffff_ffff_ffff;
        *ip = ip.add(7);
    } else {
        *x = load64(*ip);
        *ip = ip.add(8);
    }
}

// ─── Delta / zigzag pre-processors ────────────────────────────────────────

macro_rules! def_bitdienc {
    ($name:ident, $T:ty, $delta:expr) => {
        unsafe fn $name(inp: *const $T, n: u32, out: *mut $T, start: $T) {
            #[cfg(feature = "portable-simd")]
            {
                let nu = n as usize;
                if nu >= 4 && core::mem::size_of::<$T>() == 4 {
                    let s = core::slice::from_raw_parts(inp as *const u32, nu);
                    let d = core::slice::from_raw_parts_mut(out as *mut u32, nu);
                    if $delta == 0 {
                        crate::vp4::delta_simd::delta_encode32(s, d, start as u32);
                        return;
                    } else if $delta == 1 {
                        crate::vp4::delta_simd::delta1_encode32(s, d, start as u32);
                        return;
                    }
                }
                if nu >= 8 && core::mem::size_of::<$T>() == 2 {
                    let s = core::slice::from_raw_parts(inp as *const u16, nu);
                    let d = core::slice::from_raw_parts_mut(out as *mut u16, nu);
                    if $delta == 0 {
                        crate::vp4::delta_simd::delta_encode16(s, d, start as u16);
                        return;
                    } else if $delta == 1 {
                        crate::vp4::delta_simd::delta1_encode16(s, d, start as u16);
                        return;
                    }
                }
            }
            let mut prev = start;
            for i in 0..n as usize {
                let v = *inp.add(i);
                *out.add(i) = v.wrapping_sub(prev).wrapping_sub($delta);
                prev = v;
            }
        }
    };
}

def_bitdienc!(bitdienc8, u8, 0u8);
def_bitdienc!(bitdienc16, u16, 0u16);
def_bitdienc!(bitdienc32, u32, 0u32);
def_bitdienc!(bitdienc64, u64, 0u64);
def_bitdienc!(bitd1enc8, u8, 1u8);
def_bitdienc!(bitd1enc16, u16, 1u16);
def_bitdienc!(bitd1enc32, u32, 1u32);
def_bitdienc!(bitd1enc64, u64, 1u64);

macro_rules! def_bitzenc {
    ($name:ident, $T:ty, $S:ty, $zigzag:path) => {
        unsafe fn $name(inp: *const $T, n: u32, out: *mut $T, start: $T) {
            #[cfg(feature = "portable-simd")]
            {
                let nu = n as usize;
                if nu >= 4 && core::mem::size_of::<$T>() == 4 {
                    let s = core::slice::from_raw_parts(inp as *const u32, nu);
                    let d = core::slice::from_raw_parts_mut(out as *mut u32, nu);
                    crate::vp4::delta_simd::zigzag_encode32(s, d, start as u32);
                    return;
                }
                if nu >= 8 && core::mem::size_of::<$T>() == 2 {
                    let s = core::slice::from_raw_parts(inp as *const u16, nu);
                    let d = core::slice::from_raw_parts_mut(out as *mut u16, nu);
                    crate::vp4::delta_simd::zigzag_encode16(s, d, start as u16);
                    return;
                }
            }
            let mut prev = start;
            for i in 0..n as usize {
                let v = *inp.add(i);
                let d = v.wrapping_sub(prev);
                prev = v;
                *out.add(i) = $zigzag(d as $S) as $T;
            }
        }
    };
}

def_bitzenc!(bitzenc8, u8, i8, crate::bitutil::zigzagenc8);
def_bitzenc!(bitzenc16, u16, i16, crate::bitutil::zigzagenc16);
def_bitzenc!(bitzenc32, u32, i32, crate::bitutil::zigzagenc32);
def_bitzenc!(bitzenc64, u64, i64, crate::bitutil::zigzagenc64);

macro_rules! def_bitdec {
    ($name:ident, $T:ty, $delta:expr) => {
        unsafe fn $name(out: *mut $T, n: u32, start: $T) {
            #[cfg(feature = "portable-simd")]
            {
                let nu = n as usize;
                if nu >= 4 && core::mem::size_of::<$T>() == 4 {
                    let d = core::slice::from_raw_parts_mut(out as *mut u32, nu);
                    if $delta == 0 {
                        crate::vp4::delta_simd::delta_decode32(d, start as u32);
                        return;
                    } else if $delta == 1 {
                        crate::vp4::delta_simd::delta1_decode32(d, start as u32);
                        return;
                    }
                }
                if nu >= 8 && core::mem::size_of::<$T>() == 2 {
                    let d = core::slice::from_raw_parts_mut(out as *mut u16, nu);
                    if $delta == 0 {
                        crate::vp4::delta_simd::delta_decode16(d, start as u16);
                        return;
                    } else if $delta == 1 {
                        crate::vp4::delta_simd::delta1_decode16(d, start as u16);
                        return;
                    }
                }
            }
            let mut prev = start;
            for i in 0..n as usize {
                let v = (*out.add(i)).wrapping_add(prev).wrapping_add($delta);
                *out.add(i) = v;
                prev = v;
            }
        }
    };
}

def_bitdec!(bitddec8, u8, 0u8);
def_bitdec!(bitd1dec8, u8, 1u8);

#[inline(always)]
unsafe fn bitddec64(out: *mut u64, n: u32, start: u64) {
    bitddec64_const::<0>(out, n, start);
}

#[inline(always)]
unsafe fn bitd1dec64(out: *mut u64, n: u32, start: u64) {
    bitddec64_const::<1>(out, n, start);
}

#[inline(always)]
unsafe fn bitddec64_const<const DELTA: u64>(out: *mut u64, n: u32, mut previous: u64) {
    let n = n as usize;
    let full = n / 4 * 4;
    for index in (0..full).step_by(4) {
        previous = previous.wrapping_add(*out.add(index)).wrapping_add(DELTA);
        *out.add(index) = previous;
        previous = previous
            .wrapping_add(*out.add(index + 1))
            .wrapping_add(DELTA);
        *out.add(index + 1) = previous;
        previous = previous
            .wrapping_add(*out.add(index + 2))
            .wrapping_add(DELTA);
        *out.add(index + 2) = previous;
        previous = previous
            .wrapping_add(*out.add(index + 3))
            .wrapping_add(DELTA);
        *out.add(index + 3) = previous;
    }
    for index in full..n {
        previous = previous.wrapping_add(*out.add(index)).wrapping_add(DELTA);
        *out.add(index) = previous;
    }
}

macro_rules! def_bitdec_native {
    ($name:ident, $T:ty, $delta:expr, $native:path, $portable:path) => {
        #[inline(always)]
        unsafe fn $name(out: *mut $T, n: u32, start: $T) {
            if $native(out, n as usize, start) {
                return;
            }
            #[cfg(feature = "portable-simd")]
            {
                let data = core::slice::from_raw_parts_mut(out, n as usize);
                $portable(data, start);
                return;
            }
            #[cfg(not(feature = "portable-simd"))]
            {
                let mut previous = start;
                for index in 0..n as usize {
                    previous = previous.wrapping_add(*out.add(index)).wrapping_add($delta);
                    *out.add(index) = previous;
                }
            }
        }
    };
}

def_bitdec_native!(
    bitddec16,
    u16,
    0u16,
    crate::vp4::delta_x86::delta_decode16,
    crate::vp4::delta_simd::delta_decode16
);
def_bitdec_native!(
    bitddec32,
    u32,
    0u32,
    crate::vp4::delta_x86::delta_decode32,
    crate::vp4::delta_simd::delta_decode32
);
def_bitdec_native!(
    bitd1dec16,
    u16,
    1u16,
    crate::vp4::delta_x86::delta1_decode16,
    crate::vp4::delta_simd::delta1_decode16
);
def_bitdec_native!(
    bitd1dec32,
    u32,
    1u32,
    crate::vp4::delta_x86::delta1_decode32,
    crate::vp4::delta_simd::delta1_decode32
);

macro_rules! def_bitzdec {
    ($name:ident, $T:ty, $S:ty, $zigzagdec:path) => {
        unsafe fn $name(out: *mut $T, n: u32, start: $T) {
            #[cfg(feature = "portable-simd")]
            {
                let nu = n as usize;
                if nu >= 4 && core::mem::size_of::<$T>() == 4 {
                    let d = core::slice::from_raw_parts_mut(out as *mut u32, nu);
                    crate::vp4::delta_simd::zigzag_decode32(d, start as u32);
                    return;
                }
                if nu >= 8 && core::mem::size_of::<$T>() == 2 {
                    let d = core::slice::from_raw_parts_mut(out as *mut u16, nu);
                    crate::vp4::delta_simd::zigzag_decode16(d, start as u16);
                    return;
                }
            }
            let mut prev = start;
            for i in 0..n as usize {
                let encoded = *out.add(i);
                let delta = $zigzagdec(encoded) as $T;
                let v = prev.wrapping_add(delta);
                *out.add(i) = v;
                prev = v;
            }
        }
    };
}

def_bitzdec!(bitzdec8, u8, i8, crate::bitutil::zigzagdec8);
def_bitzdec!(bitzdec64, u64, i64, crate::bitutil::zigzagdec64);

macro_rules! def_bitzdec_native {
    ($name:ident, $T:ty, $S:ty, $native:path, $portable:path, $zigzagdec:path) => {
        #[inline(always)]
        unsafe fn $name(out: *mut $T, n: u32, start: $T) {
            if $native(out, n as usize, start) {
                return;
            }
            #[cfg(feature = "portable-simd")]
            {
                let data = core::slice::from_raw_parts_mut(out, n as usize);
                $portable(data, start);
                return;
            }
            #[cfg(not(feature = "portable-simd"))]
            {
                let mut previous = start;
                for index in 0..n as usize {
                    let delta = $zigzagdec(*out.add(index)) as $T;
                    previous = previous.wrapping_add(delta);
                    *out.add(index) = previous;
                }
            }
        }
    };
}

def_bitzdec_native!(
    bitzdec16,
    u16,
    i16,
    crate::vp4::delta_x86::zigzag_decode16,
    crate::vp4::delta_simd::zigzag_decode16,
    crate::bitutil::zigzagdec16
);
def_bitzdec_native!(
    bitzdec32,
    u32,
    i32,
    crate::vp4::delta_x86::zigzag_decode32,
    crate::vp4::delta_simd::zigzag_decode32,
    crate::bitutil::zigzagdec32
);

// ─── P4HVE header write ───────────────────────────────────────────────────
//
// The header byte(s) encode b and bx:
//   bx == 0              →  [b]
//   0 < bx <= USIZE      →  [0x80|b, bx]
//   bx == USIZE+1 (VB)   →  [0x40|b]
//   bx == USIZE+2 (EQ)   →  [0xc0|b]
//
// Decoding:
//   header & 0xc0 == 0xc0  → all-equal  (b_field = header & 0x3f)
//   header & 0xc0 == 0x40  → VB path    (b_field = header & 0x3f)
//   header & 0x80 == 0x80  → bx follows (b_field = header & 0x7f)
//   else                   → no exceptions (b = header)

macro_rules! def_p4hve {
    ($name:ident, $USIZE:expr) => {
        #[inline(always)]
        unsafe fn $name(op: &mut *mut u8, b: u32, bx: u32) {
            // For 64-bit, b==64 is stored as b==63.
            let b_stored = if $USIZE == 64 && b == 64 { 63 } else { b };
            if bx == 0 {
                **op = b_stored as u8;
                *op = op.add(1);
            } else if bx <= $USIZE {
                **op = (0x80 | b_stored) as u8;
                *op = op.add(1);
                **op = bx as u8;
                *op = op.add(1);
            } else if bx == $USIZE + 1 {
                **op = (0x40 | b_stored) as u8;
                *op = op.add(1);
            } else {
                // bx == USIZE+2: all-equal
                **op = (0xc0 | b_stored) as u8;
                *op = op.add(1);
            }
        }
    };
}

def_p4hve!(p4hve8, 8u32);
def_p4hve!(p4hve16, 16u32);
def_p4hve!(p4hve32, 32u32);
def_p4hve!(p4hve64, 64u32);

// ─── _p4bits: find optimal bit-widths b and bx ────────────────────────────
//
// Returns b (base bits).  Sets *pbx to exception bits.
// Special values of *pbx:
//   0          → no exceptions
//   1..USIZE   → regular exceptions at bx bits
//   USIZE+1    → VB exceptions (variable-byte encoded exception values)
//   USIZE+2    → all values equal (store single value)
//
// The HYBRID=1 algorithm for USIZE>=16:
//   Builds a histogram of bsr(v) for each value, then sweeps b from bsr(OR(all))
//   down to 0, tracking the minimum encoded size across three strategies:
//     1. Fixed bitpack at b bits + exception bitmap + exceptions at bx bits
//     2. VB exceptions (variable-length for large bx)
//     3. All-equal shortcut
//
// For USIZE==8 (no HYBRID), only strategy 1 is used.

/// Scalar _p4bits for USIZE=8 (no HYBRID path).
unsafe fn _p4bits8(inp: *const u8, n: u32, pbx: *mut u32) -> u32 {
    let mut cnt = [0u32; 9];
    let mut u = 0u8;
    let bmp8 = pad8(n);

    for i in 0..n as usize {
        let v = *inp.add(i);
        cnt[crate::conf::bsr32(v as u32) as usize] += 1;
        u |= v;
    }
    let bsr_u = crate::conf::bsr32(u as u32);
    let mut b = bsr_u;
    let bx = b;
    let mut x = cnt[b as usize];
    // ml = size of pure pack at b bits minus overhead
    let mut ml = pad8(n * b)
        .wrapping_add(1)
        .wrapping_sub(2)
        .wrapping_sub(bmp8);

    let mut i = b as i32 - 1;
    while i >= 0 {
        // l = size of base pack at i bits + size of exception pack at (bx-i) bits
        let l = pad8(n * i as u32).wrapping_add(pad8(x.wrapping_mul(bx.wrapping_sub(i as u32))));
        x = x.wrapping_add(cnt[i as usize]);
        if l < ml {
            ml = l;
            b = i as u32;
        }
        i -= 1;
    }
    *pbx = bx.wrapping_sub(b);
    b
}

// HYBRID _p4bits for USIZE >= 16.
// `usize_bits` is the element bit-width (16, 32, or 64).
// `bsr_fn` returns the position of the highest set bit (0 for 0, 1 for 1, ...).
macro_rules! def_p4bits_hybrid {
    ($name:ident, $T:ty, $USIZE:expr, $bsr:path) => {
        unsafe fn $name(inp: *const $T, n: u32, pbx: *mut u32) -> u32 {
            let mut cnt = [0u32; $USIZE + 1];
            let mut u: $T = 0;
            let mut all_eq = true;
            let first = *inp;

            for i in 0..n as usize {
                let v = *inp.add(i);
                cnt[$bsr(v as _) as usize] += 1;
                u |= v;
                if v != first {
                    all_eq = false;
                }
            }

            // All-equal shortcut (bx = USIZE+2).
            if all_eq && first != 0 {
                let b = $bsr(first as _) as u32;
                *pbx = $USIZE + 2;
                // For 64-bit: b==USIZE-1 is encoded as USIZE.
                #[allow(unused_comparisons)]
                let b = if $USIZE == 64 && b == $USIZE as u32 - 1 {
                    $USIZE as u32
                } else {
                    b
                };
                return b;
            }

            let b_max = $bsr(u as _) as u32;
            let bx_max = b_max;
            let bmp8 = pad8(n); // bitmap size in bytes

            // VB accumulator: vb[b-7], vb[b-15], vb[b-19], vb[b-25]
            // Tracks the cumulative overhead of VB-encoding exceptions at various
            // bit widths. We use an i64 array indexed by (b - offset).
            // For simplicity, we pre-compute the VB path overhead for each b.
            // VB overhead at exceptions = variable-byte length of each exception.
            // For the VB path the exception cost is roughly n_exc * 2 bytes avg.
            // We approximate using the same VBB formula as the C code.

            // Initialize VB accumulators.
            // vb[k] for k = b_max-7, b_max-15, b_max-19, b_max-25 (clamped to ≥0).
            let mut vb = [0i64; $USIZE + 2]; // indexed by bit position
                                             // vb[i] = cumulative cost of VB-encoding n_exc exceptions.
                                             // VBB(x, b) adds x to vb[b-7], x*2 to vb[b-15], x*3 to vb[b-19], x*4 to vb[b-25].
            #[inline(always)]
            fn vbb(vb: &mut [i64], x: u32, b: usize) {
                if b >= 7 {
                    vb[b.wrapping_sub(7)] += x as i64;
                }
                if b >= 15 {
                    vb[b.wrapping_sub(15)] += x as i64 * 2;
                }
                if b >= 19 {
                    vb[b.wrapping_sub(19)] += x as i64 * 3;
                }
                if b >= 25 {
                    vb[b.wrapping_sub(25)] += x as i64 * 4;
                }
            }

            let b_usize = b_max as usize;
            let x0 = cnt[b_usize];
            vbb(&mut vb, x0, b_usize);
            let mut vv = x0 as i64;

            // ml = best encoded size found so far (starts at pure b_max pack).
            // let mut ml = pad8(n * b_max) as i64 + 2 + bmp8 as i64 + pad8(0) as i64;
            // Actually: best starts at full pack size (no exceptions).
            // l for no exceptions: pad8(n * b_max) bytes + 1 header byte.
            let mut ml = pad8(n * b_max) as i64 + 1;

            let mut b = b_max;
            let mut fx = 0u32; // 0 = bitmap exceptions, 1 = VB exceptions
            let mut x = x0;

            let mut i = b_max as i32 - 1;
            while i >= 0 {
                let iu = i as u32;

                // Strategy 1: bitmap exceptions at (bx_max - iu) bits.
                // l = ceil(n*iu/8) + 2 + ceil(n/8) + ceil(x*(bx_max-iu)/8)
                let l = pad8(n * iu) as i64
                    + 2
                    + bmp8 as i64
                    + pad8(x.wrapping_mul(bx_max.wrapping_sub(iu))) as i64;

                // Strategy 2: VB exceptions.
                // v = ceil(n*iu/8) + 2 + x + vv
                let v = pad8(n * iu) as i64 + 2 + x as i64 + vv;

                x = x.wrapping_add(cnt[i as usize]);
                vv += cnt[i as usize] as i64 + vb[i as usize];
                vbb(&mut vb, cnt[i as usize], i as usize);

                if l < ml {
                    ml = l;
                    b = iu;
                    fx = 0;
                }
                if v < ml {
                    ml = v;
                    b = iu;
                    fx = 1;
                }

                i -= 1;
            }

            // Set bx.
            let bx = if fx == 1 {
                $USIZE as u32 + 1 // VB exceptions path
            } else {
                bx_max.wrapping_sub(b) // Regular bitmap exceptions
            };

            // 64-bit special: b == USIZE-1 encoded as USIZE.
            #[allow(unused_comparisons)]
            let b = if $USIZE == 64 && b == $USIZE as u32 - 1 {
                $USIZE as u32
            } else {
                b
            };

            *pbx = bx;
            b
        }
    };
}

def_p4bits_hybrid!(_p4bits16, u16, 16, crate::conf::bsr32);
def_p4bits_hybrid!(_p4bits32, u32, 32, crate::conf::bsr32);
def_p4bits_hybrid!(_p4bits64, u64, 64, crate::conf::bsr64);

// ─── _p4enc: encode one block with known b and bx ─────────────────────────

// Handles:
//   bx == 0         → pure bitpack
//   bx <= USIZE     → bitmap exceptions
//   bx == USIZE+1   → VB exceptions
//   bx == USIZE+2   → all-equal (store value directly)

macro_rules! def_p4enc {
    (
        $name:ident,
        $T:ty,
        $USIZE:expr,
        $base_bitpack:ident,
        $exception_bitpack:ident,
        $vbenc:ident
    ) => {
        #[inline(always)]
        unsafe fn $name(inp: *const $T, n: u32, out: *mut u8, b: u32, bx: u32) -> *mut u8 {
            // All-equal shortcut.
            if bx == $USIZE + 2 {
                let v = *inp;
                // Write the raw value (low bytes).
                let bytes = ((b + 7) / 8) as usize;
                for byte_i in 0..bytes {
                    *out.add(byte_i) = ((v >> (byte_i * 8)) & 0xff) as u8;
                }
                return out.add(bytes);
            }

            // Pure bitpack (no exceptions).
            if bx == 0 {
                return $base_bitpack(inp, n, out, b);
            }

            let msk: $T = if b >= $USIZE as u32 {
                <$T>::MAX
            } else {
                ((1 as $T) << b).wrapping_sub(1)
            };

            // Match C's branchless MISS pass. On exception-heavy blocks the
            // conditional append otherwise becomes an unpredictable branch for
            // every value. Keeping one shared collection pass also avoids
            // duplicating the large bitmap and VByte paths in generated code.
            let mut _in = AlignedBufUninit::<$T, { P4D_MAX + 32 }>::new();
            let mut xin = AlignedBufUninit::<$T, { P4D_MAX + 32 }>::new();
            let mut xmap = [0u64; 4];
            let mut miss = [0u32; P4D_MAX];
            let mut xn = 0usize;
            for i in 0..n as usize {
                let v = *inp.add(i);
                miss[xn] = i as u32;
                xn += usize::from(v > msk);
                _in.write(i, v & msk);
            }
            for i in 0..xn {
                let c = miss[i] as usize;
                xmap[c >> 6] |= 1u64 << (c & 0x3f);
                xin.write(i, *inp.add(c) >> b);
            }

            if bx <= $USIZE {
                // Bitmap exceptions path.
                // Write bitmap (ceil(n/8) bytes).
                let bm_len = pad8(n) as usize;
                let bm_words = (n + 63) / 64;
                for i in 0..bm_words as usize {
                    store64(out.add(i * 8), xmap[i]);
                }
                let out = out.add(bm_len);
                // Write exceptions at bx bits.
                let out = $exception_bitpack(xin.as_ptr(), xn as u32, out, bx);
                // Write base values at b bits.
                $base_bitpack(_in.as_ptr(), n, out, b)
            } else {
                // VB exceptions path (bx == USIZE+1).
                // Write count of exceptions.
                *out = xn as u8;
                let out = out.add(1);
                // Write base values at b bits.
                let out = $base_bitpack(_in.as_ptr(), n, out, b);
                // Write exception values using vbenc.
                let out = $vbenc(xin.as_ptr(), xn as u32, out);
                // Write exception positions.
                for i in 0..xn {
                    *out.add(i) = miss[i] as u8;
                }
                out.add(xn)
            }
        }
    };
}

// vbenc wrappers that match the signature used in def_p4enc.
// For 8-bit: no VB path (HYBRID disabled for USIZE=8), so we never call vbenc8.
unsafe fn vbenc8_stub(_inp: *const u8, _n: u32, out: *mut u8) -> *mut u8 {
    out
}

// vbenc16/32/64: encode n values of type T using variable-byte encoding.
// These come from vint.rs.
unsafe fn vbenc16(inp: *const u16, n: u32, out: *mut u8) -> *mut u8 {
    crate::vint::vbenc16(inp, n, out)
}
unsafe fn vbenc32(inp: *const u32, n: u32, out: *mut u8) -> *mut u8 {
    crate::vint::vbenc32(inp, n, out)
}
unsafe fn vbenc64(inp: *const u64, n: u32, out: *mut u8) -> *mut u8 {
    crate::vint::vbenc64(inp, n, out)
}

def_p4enc!(_p4enc8, u8, 8, bitpack8, bitpack8, vbenc8_stub);
def_p4enc!(_p4enc16, u16, 16, bitpack16, bitpack16, vbenc16);
def_p4enc!(_p4enc32, u32, 32, bitpack32, bitpack32, vbenc32);
def_p4enc!(_p4enc64, u64, 64, bitpack64, bitpack64, vbenc64);

// C keeps exception payloads horizontal and changes only the base-value layout.
def_p4enc!(
    _p4enc128v16,
    u16,
    16,
    bitpack128v16_block,
    bitpack16,
    vbenc16
);
def_p4enc!(
    _p4enc128v32,
    u32,
    32,
    bitpack128v32_block,
    bitpack32,
    vbenc32
);
def_p4enc!(
    _p4enc128v64,
    u64,
    64,
    bitpack128v64_block,
    bitpack64,
    vbenc64
);
// ─── p4enc: single-block encode (public low-level API) ────────────────────

macro_rules! def_p4enc_pub {
    ($name:ident, $T:ty, $bits_fn:ident, $hve:ident, $enc_fn:ident, $USIZE:expr) => {
        #[inline(always)]
        pub unsafe fn $name(inp: *const $T, n: u32, out: *mut u8) -> *mut u8 {
            if n == 0 {
                return out;
            }
            let mut bx = 0u32;
            let b = $bits_fn(inp, n, &mut bx);
            let mut op = out;
            $hve(&mut op, b, bx);
            $enc_fn(inp, n, op, b, bx)
        }
    };
}

def_p4enc_pub!(p4enc8, u8, _p4bits8, p4hve8, _p4enc8, 8);
def_p4enc_pub!(p4enc16, u16, _p4bits16, p4hve16, _p4enc16, 16);
def_p4enc_pub!(p4enc32, u32, _p4bits32, p4hve32, _p4enc32, 32);
def_p4enc_pub!(p4enc64, u64, _p4bits64, p4hve64, _p4enc64, 64);
def_p4enc_pub!(p4enc128v16_inner, u16, _p4bits16, p4hve16, _p4enc128v16, 16);
def_p4enc_pub!(p4enc128v32_inner, u32, _p4bits32, p4hve32, _p4enc128v32, 32);
def_p4enc_pub!(p4enc128v64_inner, u64, _p4bits64, p4hve64, _p4enc128v64, 64);

// ─── _p4dec: single-block decode with known b and bx ─────────────────────
//
// `b` here has already had the 0x80 bit stripped; it's the raw base bit-width.
// `bx` is the exception bit-width (0 = no exceptions).
// Called from p4dec after header parsing.

macro_rules! def_p4dec {
    (
        $name:ident,
        $T:ty,
        $USIZE:expr,
        $base_bitunpack:ident,
        $exception_bitunpack:ident,
        $vbdec:ident
    ) => {
        #[inline(always)]
        unsafe fn $name(inp: *const u8, n: u32, out: *mut $T, b: u32, bx: u32) -> *mut u8 {
            if bx == 0 {
                // No exceptions: pure unpack.
                return $base_bitunpack(inp, n, out, b);
            }
            if bx <= $USIZE {
                // Bitmap exceptions.
                let p4dn = (n + 63) / 64;
                let bm_words = p4dn as usize;
                let mut bb = [0u64; 4];
                let mut num = 0u32;
                for i in 0..p4dn as usize {
                    if i < bm_words {
                        let bits_this = if i * 64 + 64 <= n as usize {
                            64
                        } else {
                            n as usize - i * 64
                        };
                        let raw = load64(inp.add(i * 8));
                        bb[i] = if bits_this < 64 {
                            raw & ((1u64 << bits_this) - 1)
                        } else {
                            raw
                        };
                        num += popcnt(bb[i]);
                    }
                }
                let bm_len = pad8(n) as usize;
                let mut ex = AlignedBufUninit::<$T, { P4D_MAX + 64 }>::new();
                let ip = $exception_bitunpack(inp.add(bm_len), num, ex.as_mut_ptr(), bx);
                let ip = $base_bitunpack(ip, n, out, b);
                // Merge exceptions (scalar — generic macro covers u8/u16/u32/u64).
                let mut k = 0usize;
                for i in 0..p4dn as usize {
                    let mut u = bb[i];
                    while u != 0 {
                        let bit = ctz64(u) as usize;
                        let idx = i * 64 + bit;
                        if idx < n as usize {
                            *out.add(idx) =
                                (*out.add(idx)).wrapping_add(ex.read(k).wrapping_shl(b));
                        }
                        k += 1;
                        u &= u - 1;
                    }
                }
                ip
            } else {
                // VB exceptions path (bx == USIZE+1).
                let xn = *inp as u32;
                let ip = inp.add(1);
                let mut ex = AlignedBufUninit::<$T, { P4D_MAX + 64 }>::new();
                let ip = $base_bitunpack(ip, n, out, b);
                // Decode VB exception values.
                let ip = $vbdec(ip, xn, ex.as_mut_ptr());
                // Merge exception values using positions stored after.
                macro_rules! merge_one {
                    ($index:expr) => {{
                        let idx = *ip.add($index) as usize;
                        if idx < n as usize {
                            *out.add(idx) =
                                (*out.add(idx)).wrapping_add(ex.read($index).wrapping_shl(b));
                        }
                    }};
                }
                let full = xn as usize & !7;
                for i in (0..full).step_by(8) {
                    merge_one!(i);
                    merge_one!(i + 1);
                    merge_one!(i + 2);
                    merge_one!(i + 3);
                    merge_one!(i + 4);
                    merge_one!(i + 5);
                    merge_one!(i + 6);
                    merge_one!(i + 7);
                }
                for i in full..xn as usize {
                    merge_one!(i);
                }
                ip.add(xn as usize) as *mut u8
            }
        }
    };
}

// vbdec wrappers.
unsafe fn vbdec8_stub(_inp: *const u8, _n: u32, _out: *mut u8) -> *const u8 {
    _inp
}
unsafe fn vbdec16(inp: *const u8, n: u32, out: *mut u16) -> *const u8 {
    crate::vint::vbdec16_simple(inp, n, out) as *const u8
}
unsafe fn vbdec32(inp: *const u8, n: u32, out: *mut u32) -> *const u8 {
    crate::vint::vbdec32_simple(inp, n, out) as *const u8
}
unsafe fn vbdec64(inp: *const u8, n: u32, out: *mut u64) -> *const u8 {
    crate::vint::vbdec64_simple(inp, n, out) as *const u8
}

def_p4dec!(_p4dec8, u8, 8, bitunpack8, bitunpack8, vbdec8_stub);
def_p4dec!(_p4dec16, u16, 16, bitunpack16, bitunpack16, vbdec16);
def_p4dec!(_p4dec32, u32, 32, bitunpack32, bitunpack32, vbdec32);
def_p4dec!(_p4dec64, u64, 64, bitunpack64, bitunpack64, vbdec64);
def_p4dec!(
    _p4dec128v16,
    u16,
    16,
    bitunpack128v16_block,
    bitunpack16,
    vbdec16
);
def_p4dec!(
    _p4dec128v64,
    u64,
    64,
    bitunpack128v64_block,
    bitunpack64,
    vbdec64
);

// 128-element SIMD-compatible variant decoder.
// Mirrors _p4enc128v32: exceptions use horizontal bitunpack32, base uses vertical bitunpack128v32_block.
unsafe fn _p4dec128v32(inp: *const u8, n: u32, out: *mut u32, b: u32, bx: u32) -> *mut u8 {
    if bx == 0 {
        // No exceptions: pure vertical unpack.
        return bitunpack128v32_block(inp, n, out, b);
    }
    if bx <= 32 {
        // Bitmap exceptions path.
        let bitmap = inp;
        let p4dn = (n + 63) / 64;
        let bm_words = p4dn as usize;
        let mut bb = [0u64; 4];
        let mut num = 0u32;
        for i in 0..bm_words {
            let bits_this = if i * 64 + 64 <= n as usize {
                64
            } else {
                n as usize - i * 64
            };
            let raw = load64(inp.add(i * 8));
            bb[i] = if bits_this < 64 {
                raw & ((1u64 << bits_this) - 1)
            } else {
                raw
            };
            num += popcnt(bb[i]);
        }
        let bm_len = pad8(n) as usize;
        let mut ex = AlignedBufUninit::<u32, { P4D_MAX + 64 }>::new();
        // Exceptions: horizontal unpack (matches encoder's bitpack32 for exceptions)
        let ip = bitunpack32(inp.add(bm_len), num, ex.as_mut_ptr(), bx);
        // SIMD loads four exception values at a time, including the final partial
        // group. Initialize its small padding tail without zeroing the whole scratch.
        for index in num as usize..num as usize + 4 {
            ex.write(index, 0);
        }

        // Full vertical blocks fuse base unpacking and exception insertion, as the C
        // implementation does. Partial/non-SSSE3 paths retain the portable two-pass
        // implementation.
        #[cfg(target_arch = "x86_64")]
        if n == CSIZE as u32
            && (26..32).contains(&b)
            && std::arch::is_x86_feature_detected!("ssse3")
        {
            let packed = core::slice::from_raw_parts(ip, b as usize * 16);
            let output = &mut *out.cast::<[u32; CSIZE]>();
            let exceptions = core::slice::from_raw_parts(ex.as_ptr(), num as usize + 4);
            let bitmap = &*bitmap.cast::<[u8; CSIZE / 8]>();
            return bitunpack128v32_exceptions_ssse3(packed, output, b, exceptions, bitmap);
        }

        let ip = bitunpack128v32_block(ip, n, out, b);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("ssse3") {
            merge_exceptions_ssse3_u32(out, &bb, ex.as_ptr(), b, n as usize);
        } else {
            merge_exceptions_scalar_u32(out, &bb, ex.as_ptr(), b, n as usize);
        }
        #[cfg(not(target_arch = "x86_64"))]
        merge_exceptions_scalar_u32(out, &bb, ex.as_ptr(), b, n as usize);
        ip
    } else {
        // VB exceptions path (bx == 33).
        let xn = *inp as u32;
        let ip = inp.add(1);
        let mut ex = AlignedBufUninit::<u32, { P4D_MAX + 64 }>::new();
        let ip = bitunpack128v32_block(ip, n, out, b);
        let ip = vbdec32(ip, xn, ex.as_mut_ptr());
        for i in 0..xn as usize {
            let idx = *ip.add(i) as usize;
            if idx < n as usize {
                *out.add(idx) |= ex.read(i).wrapping_shl(b);
            }
        }
        ip.add(xn as usize) as *mut u8
    }
}

// ─── p4dec: single-block decode with header parsing ───────────────────────

macro_rules! def_p4dec_pub {
    ($name:ident, $T:ty, $USIZE:expr, $bitunpack:ident, $dec_fn:ident) => {
        #[inline(always)]
        pub unsafe fn $name(inp: *const u8, n: u32, out: *mut $T) -> *mut u8 {
            if n == 0 {
                return inp as *mut u8;
            }
            let mut ip = inp;
            let hdr = *ip as u32;
            ip = ip.add(1);

            if hdr & 0xc0 == 0xc0 {
                // All-equal.
                let b = hdr & 0x3f;
                let b = if $USIZE == 64 && b == 63 { 64 } else { b };
                let bytes = ((b + 7) / 8) as usize;
                // Read the stored value from raw bytes.
                let mut raw = 0u64;
                for byte_i in 0..bytes {
                    raw |= (*ip.add(byte_i) as u64) << (byte_i * 8);
                }
                let v = if b < $USIZE as u32 {
                    (raw & ((1u64 << b) - 1)) as $T
                } else {
                    raw as $T
                };
                for i in 0..n as usize {
                    *out.add(i) = v;
                }
                ip.add(bytes) as *mut u8
            } else if hdr & 0x40 == 0 {
                // Normal (no exceptions or bitmap exceptions).
                let b = hdr & 0x7f;
                let b = if $USIZE == 64 && b == 63 { 64 } else { b };
                let bx = if hdr & 0x80 != 0 {
                    let v = *ip as u32;
                    ip = ip.add(1);
                    v
                } else {
                    0u32
                };
                if bx == 0 {
                    $bitunpack(ip, n, out, b) as *mut u8
                } else {
                    $dec_fn(ip, n, out, b, bx) as *mut u8
                }
            } else {
                // VB exceptions path.
                let b = hdr & 0x3f;
                let b = if $USIZE == 64 && b == 63 { 64 } else { b };
                // bx is stored in next byte (the count of exceptions is in the payload).
                // According to the header format: 0x40|b means VB exceptions.
                // The _p4dec macro handles bx == USIZE+1.
                $dec_fn(ip, n, out, b, $USIZE as u32 + 1) as *mut u8
            }
        }
    };
}

def_p4dec_pub!(p4dec8, u8, 8, bitunpack8, _p4dec8);
def_p4dec_pub!(p4dec16, u16, 16, bitunpack16, _p4dec16);
def_p4dec_pub!(p4dec32, u32, 32, bitunpack32, _p4dec32);
def_p4dec_pub!(p4dec64, u64, 64, bitunpack64, _p4dec64);

// 128-element SIMD-compatible decoder variant (reads vertical SSE-packed full blocks).
def_p4dec_pub!(
    p4dec128v16_inner,
    u16,
    16,
    bitunpack128v16_block,
    _p4dec128v16
);
def_p4dec_pub!(
    p4dec128v32_inner,
    u32,
    32,
    bitunpack128v32_block,
    _p4dec128v32
);
def_p4dec_pub!(
    p4dec128v64_inner,
    u64,
    64,
    bitunpack128v64_block,
    _p4dec128v64
);

#[inline(always)]
unsafe fn p4zdec128v16_b0(out: *mut u16, previous: u16) {
    core::slice::from_raw_parts_mut(out, CSIZE).fill(previous);
}

/// Compact hot path for smooth blocks whose zero-bit base stream has VByte
/// exceptions. Keeping this out of the all-width vertical dispatcher avoids
/// pulling that large dispatch body into the VByte-heavy decoder loop.
#[inline(never)]
unsafe fn p4zdec128v16_vbyte_b0(
    inp: *const u8,
    out: *mut u16,
    previous: u16,
    reconstruct_runs: bool,
) -> *mut u8 {
    debug_assert_eq!(*inp, 0x40);
    let exception_count = *inp.add(1) as usize;
    let mut exceptions = AlignedBufUninit::<u16, { P4D_MAX + 64 }>::new();
    let positions = vbdec16(inp.add(2), exception_count as u32, exceptions.as_mut_ptr());

    let output = core::slice::from_raw_parts_mut(out, CSIZE);
    if reconstruct_runs {
        let mut cursor = 0usize;
        let mut value = previous;
        for index in 0..exception_count {
            let position = *positions.add(index) as usize;
            debug_assert!(position >= cursor && position < CSIZE);
            output[cursor..position].fill(value);
            value = value.wrapping_add(crate::bitutil::zigzagdec16(exceptions.read(index)) as u16);
            output[position] = value;
            cursor = position + 1;
        }
        output[cursor..].fill(value);
    } else {
        output.fill(0);
        for index in 0..exception_count {
            let position = *positions.add(index) as usize;
            if position < CSIZE {
                output[position] = exceptions.read(index);
            }
        }
        bitzdec16(out, CSIZE as u32, previous);
    }
    positions.add(exception_count) as *mut u8
}

macro_rules! def_p4dec128v_reconstructed {
    ($name:ident, $T:ty, $inner:ident, $unpack:ident, $zero:path, $fused_b2:path, $post:ident) => {
        #[inline(always)]
        unsafe fn $name(inp: *const u8, out: *mut $T, previous: $T, simd: u8) -> *mut u8 {
            let header = *inp as u32;
            if header == 0 {
                $zero(out, previous);
                return inp.add(1) as *mut u8;
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if header == 2 && simd != 0 {
                $fused_b2(inp.add(1), out, previous);
                return inp.add(1 + 2 * 16) as *mut u8;
            }
            let ip = if header & 0xc0 == 0 {
                $unpack(inp.add(1), CSIZE as u32, out, header)
            } else {
                $inner(inp, CSIZE as u32, out)
            };
            $post(out, CSIZE as u32, previous);
            ip
        }
    };
}

#[inline(always)]
unsafe fn p4zdec128v16_full(inp: *const u8, out: *mut u16, previous: u16, simd: u8) -> *mut u8 {
    let header = *inp as u32;
    if header == 0 {
        p4zdec128v16_b0(out, previous);
        return inp.add(1) as *mut u8;
    }
    if header == 0x40 {
        return p4zdec128v16_vbyte_b0(inp, out, previous, simd & 0x80 != 0);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if header == 2 && simd != 0 {
        crate::bitpack_::vertical16::bitzunpack128v16_b2_sse2(inp.add(1), out, previous);
        return inp.add(1 + 2 * 16) as *mut u8;
    }
    let ip = if header & 0xc0 == 0 {
        bitunpack128v16_block(inp.add(1), CSIZE as u32, out, header)
    } else {
        p4dec128v16_inner(inp, CSIZE as u32, out)
    };
    bitzdec16(out, CSIZE as u32, previous);
    ip
}

#[inline(always)]
unsafe fn p4ddec128v16_b0(out: *mut u16, previous: u16) {
    core::slice::from_raw_parts_mut(out, CSIZE).fill(previous);
}

def_p4dec128v_reconstructed!(
    p4ddec128v16_full,
    u16,
    p4dec128v16_inner,
    bitunpack128v16_block,
    p4ddec128v16_b0,
    crate::bitpack_::vertical16::bitdunpack128v16_b2_sse2,
    bitddec16
);

#[inline(always)]
unsafe fn p4d1dec128v16_b0(out: *mut u16, previous: u16) {
    for index in 0..CSIZE {
        *out.add(index) = previous.wrapping_add(index as u16 + 1);
    }
}

def_p4dec128v_reconstructed!(
    p4d1dec128v16_full,
    u16,
    p4dec128v16_inner,
    bitunpack128v16_block,
    p4d1dec128v16_b0,
    crate::bitpack_::vertical16::bitd1unpack128v16_b2_sse2,
    bitd1dec16
);

macro_rules! def_p4dec128v32_reconstructed {
    ($name:ident, $inner:ident, $unpack:ident, $fused_b2:path, $fused_b5:path, $fused_b32_sse2:path, $fused_b32_avx2:path, $fused_b32_avx512:path, $post:ident) => {
        #[inline(always)]
        unsafe fn $name(inp: *const u8, out: *mut u32, previous: u32, simd: u8) -> *mut u8 {
            let header = *inp as u32;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if header == 2 && simd != 0 {
                    $fused_b2(inp.add(1), out, previous);
                    return inp.add(1 + 2 * 16) as *mut u8;
                }
                if header == 5 && simd != 0 {
                    $fused_b5(inp.add(1), out, previous);
                    return inp.add(1 + 5 * 16) as *mut u8;
                }
                if header == 32 && simd == 3 {
                    $fused_b32_avx512(inp.add(1), out, CSIZE, previous);
                    return inp.add(1 + CSIZE * 4) as *mut u8;
                }
                if header == 32 && simd == 2 {
                    $fused_b32_avx2(inp.add(1), out, CSIZE, previous);
                    return inp.add(1 + CSIZE * 4) as *mut u8;
                }
                if header == 32 && simd != 0 {
                    $fused_b32_sse2(inp.add(1), out, CSIZE, previous);
                    return inp.add(1 + CSIZE * 4) as *mut u8;
                }
            }
            let ip = if header & 0xc0 == 0 {
                $unpack(inp.add(1), CSIZE as u32, out, header)
            } else {
                $inner(inp, CSIZE as u32, out)
            };
            $post(out, CSIZE as u32, previous);
            ip
        }
    };
}

def_p4dec128v32_reconstructed!(
    p4zdec128v32_full,
    p4dec128v32_inner,
    bitunpack128v32_block,
    crate::bitpack_::vertical32::bitzunpack128v32_b2_sse2,
    crate::bitpack_::vertical32::bitzunpack128v32_b5_sse2,
    crate::vp4::delta_x86::zigzag_unpack32_sse2,
    crate::vp4::delta_x86::zigzag_unpack32_avx2,
    crate::vp4::delta_x86::zigzag_unpack32_avx512,
    bitzdec32
);
def_p4dec128v32_reconstructed!(
    p4ddec128v32_full,
    p4dec128v32_inner,
    bitunpack128v32_block,
    crate::bitpack_::vertical32::bitdunpack128v32_b2_sse2,
    crate::bitpack_::vertical32::bitdunpack128v32_b5_sse2,
    crate::vp4::delta_x86::delta_unpack32_sse2,
    crate::vp4::delta_x86::delta_unpack32_avx2,
    crate::vp4::delta_x86::delta_unpack32_avx512,
    bitddec32
);
def_p4dec128v32_reconstructed!(
    p4d1dec128v32_full,
    p4dec128v32_inner,
    bitunpack128v32_block,
    crate::bitpack_::vertical32::bitd1unpack128v32_b2_sse2,
    crate::bitpack_::vertical32::bitd1unpack128v32_b5_sse2,
    crate::vp4::delta_x86::delta1_unpack32_sse2,
    crate::vp4::delta_x86::delta1_unpack32_avx2,
    crate::vp4::delta_x86::delta1_unpack32_avx512,
    bitd1dec32
);

// ─── p4nenc / p4ndec: high-level unlimited-n API ─────────────────────────
//
// Splits input into blocks of CSIZE=128. Last block uses p4enc directly.

macro_rules! def_p4nenc {
    ($name:ident, $T:ty, $bits_fn:ident, $hve:ident, $enc_fn:ident, $enc_pub:ident) => {
        #[inline]
        pub unsafe fn $name(inp: *const $T, n: usize, out: *mut u8) -> usize {
            if n == 0 {
                return 0;
            }
            let mut op = out;
            let mut ip = inp;
            let full_blocks = n / CSIZE;
            for _ in 0..full_blocks {
                prefetch_input(ip);
                let mut bx = 0u32;
                let b = $bits_fn(ip, CSIZE as u32, &mut bx);
                $hve(&mut op, b, bx);
                op = $enc_fn(ip, CSIZE as u32, op, b, bx);
                ip = ip.add(CSIZE);
            }
            let rem = n & (CSIZE - 1);
            if rem > 0 {
                op = $enc_pub(ip, rem as u32, op);
            }
            op.offset_from(out) as usize
        }
    };
}

def_p4nenc!(p4nenc8, u8, _p4bits8, p4hve8, _p4enc8, p4enc8);
def_p4nenc!(p4nenc16, u16, _p4bits16, p4hve16, _p4enc16, p4enc16);
def_p4nenc!(p4nenc32, u32, _p4bits32, p4hve32, _p4enc32, p4enc32);
def_p4nenc!(p4nenc64, u64, _p4bits64, p4hve64, _p4enc64, p4enc64);
def_p4nenc!(
    p4nenc128v16_hl,
    u16,
    _p4bits16,
    p4hve16,
    _p4enc128v16,
    p4enc16
);

macro_rules! def_p4ndec {
    ($name:ident, $T:ty, $USIZE:expr, $dec_pub:ident) => {
        #[inline]
        pub unsafe fn $name(inp: *const u8, n: usize, out: *mut $T) -> usize {
            if n == 0 {
                return 0;
            }
            let mut ip = inp;
            let mut op = out;
            let full_blocks = n / CSIZE;
            for _ in 0..full_blocks {
                prefetch_input(ip);
                ip = $dec_pub(ip, CSIZE as u32, op);
                op = op.add(CSIZE);
            }
            let rem = n & (CSIZE - 1);
            if rem > 0 {
                ip = $dec_pub(ip, rem as u32, op);
            }
            ip.offset_from(inp) as usize
        }
    };
}

def_p4ndec!(p4ndec8, u8, 8, p4dec8);
def_p4ndec!(p4ndec16, u16, 16, p4dec16);
def_p4ndec!(p4ndec32, u32, 32, p4dec32);
def_p4ndec!(p4ndec64, u64, 64, p4dec64);

#[inline]
unsafe fn p4ndec128v16_hl(inp: *const u8, n: usize, out: *mut u16) -> usize {
    if n == 0 {
        return 0;
    }
    let mut ip = inp;
    let mut op = out;
    for _ in 0..n / CSIZE {
        ip = p4dec128v16_inner(ip, CSIZE as u32, op);
        op = op.add(CSIZE);
    }
    let rem = n & (CSIZE - 1);
    if rem > 0 {
        ip = p4dec16(ip, rem as u32, op);
    }
    ip.offset_from(inp) as usize
}

// ─── Delta-0 variants (p4nd*) ─────────────────────────────────────────────
//
// Encode: delta-encode block, then p4enc.
// The high-level p4ndenc stores the first element via vbxput, then delta-encodes.

macro_rules! def_p4denc_block {
    ($name:ident, $T:ty, $delta_enc:ident, $enc_pub:ident, $DELTA:expr) => {
        #[inline]
        pub unsafe fn $name(inp: *const $T, n: u32, out: *mut u8, start: $T) -> *mut u8 {
            if n == 0 {
                return out;
            }
            let mut tmp = AlignedBufUninit::<$T, { P4D_MAX + 8 }>::new();
            $delta_enc(inp, n, tmp.as_mut_ptr(), start);
            $enc_pub(tmp.as_ptr(), n, out)
        }
    };
}

macro_rules! def_p4ddec_block {
    ($name:ident, $T:ty, $delta_dec:ident, $dec_pub:ident) => {
        #[inline]
        pub unsafe fn $name(inp: *const u8, n: u32, out: *mut $T, start: $T) -> *mut u8 {
            let ip = $dec_pub(inp, n, out);
            $delta_dec(out, n, start);
            ip
        }
    };
}

def_p4denc_block!(p4denc8, u8, bitdienc8, p4enc8, 0);
def_p4denc_block!(p4denc16, u16, bitdienc16, p4enc16, 0);
def_p4denc_block!(p4denc32, u32, bitdienc32, p4enc32, 0);
def_p4denc_block!(p4denc64, u64, bitdienc64, p4enc64, 0);
def_p4denc_block!(p4d1enc8, u8, bitd1enc8, p4enc8, 1);
def_p4denc_block!(p4d1enc16, u16, bitd1enc16, p4enc16, 1);
def_p4denc_block!(p4d1enc32, u32, bitd1enc32, p4enc32, 1);
def_p4denc_block!(p4d1enc64, u64, bitd1enc64, p4enc64, 1);
def_p4denc_block!(p4zenc8, u8, bitzenc8, p4enc8, 0);
def_p4denc_block!(p4zenc16, u16, bitzenc16, p4enc16, 0);
def_p4denc_block!(p4zenc32, u32, bitzenc32, p4enc32, 0);
def_p4denc_block!(p4zenc64, u64, bitzenc64, p4enc64, 0);
def_p4denc_block!(p4denc128v32, u32, bitdienc32, p4enc128v32_inner, 0);

def_p4ddec_block!(p4ddec8, u8, bitddec8, p4dec8);
def_p4ddec_block!(p4ddec16, u16, bitddec16, p4dec16);
def_p4ddec_block!(p4ddec32, u32, bitddec32, p4dec32);
def_p4ddec_block!(p4d1dec8, u8, bitd1dec8, p4dec8);
def_p4ddec_block!(p4d1dec16, u16, bitd1dec16, p4dec16);
def_p4ddec_block!(p4d1dec32, u32, bitd1dec32, p4dec32);
def_p4ddec_block!(p4d1dec64, u64, bitd1dec64, p4dec64);
def_p4ddec_block!(p4zdec8, u8, bitzdec8, p4dec8);
def_p4ddec_block!(p4zdec16, u16, bitzdec16, p4dec16);
def_p4ddec_block!(p4zdec32, u32, bitzdec32, p4dec32);
def_p4ddec_block!(p4zdec64, u64, bitzdec64, p4dec64);
def_p4ddec_block!(p4ddec128v32, u32, bitddec32, p4dec128v32_inner);

#[inline(always)]
unsafe fn p4ddec64_lut_width<const B: usize>(
    inp: *const u8,
    out: *mut u64,
    mut previous: u64,
) -> *mut u8 {
    const VALUES: usize = 63;
    let mask = (1u64 << B) - 1;
    for index in 0..VALUES - 7 {
        let bit = index * B;
        let byte = bit / 8;
        let shift = bit & 7;
        let window = core::ptr::read_unaligned(inp.add(byte).cast::<u64>());
        previous = previous.wrapping_add((window >> shift) & mask);
        *out.add(index) = previous;
    }
    for index in VALUES - 7..VALUES {
        let bit = index * B;
        let byte = bit / 8;
        let shift = bit & 7;
        let value_bytes = (shift + B).div_ceil(8);
        let mut window = 0u64;
        for offset in 0..value_bytes {
            window |= (*inp.add(byte + offset) as u64) << (offset * 8);
        }
        previous = previous.wrapping_add((window >> shift) & mask);
        *out.add(index) = previous;
    }
    inp.add((VALUES * B).div_ceil(8)) as *mut u8
}

#[inline(always)]
unsafe fn p4ddec64(inp: *const u8, n: u32, out: *mut u64, start: u64) -> *mut u8 {
    if n == 63 {
        let header = *inp;
        if header == 9 {
            return p4ddec64_lut_width::<9>(inp.add(1), out, start);
        }
        if header == 10 {
            return p4ddec64_lut_width::<10>(inp.add(1), out, start);
        }
    }
    let ip = p4dec64(inp, n, out);
    bitddec64(out, n, start);
    ip
}

// High-level p4ndenc / p4nddec: stores start via vbxput, then processes blocks.

macro_rules! def_p4ndenc_hl {
    (
        $name:ident, $T:ty,
        $delta_enc:ident, $enc_pub:ident,
        $bits_fn:ident, $hve:ident, $enc_fn:ident,
        $vbxput:ident
    ) => {
        #[inline]
        pub unsafe fn $name(inp: *const $T, n: usize, out: *mut u8) -> usize {
            if n == 0 {
                return 0;
            }
            let mut op = out;
            let mut start = *inp;
            $vbxput(&mut op, start);
            let mut ip = inp.add(1);
            let remaining = n - 1;
            let full_blocks = remaining / CSIZE;
            for _ in 0..full_blocks {
                prefetch_input(ip);
                let mut tmp = AlignedBufUninit::<$T, { P4D_MAX + 8 }>::new();
                $delta_enc(ip, CSIZE as u32, tmp.as_mut_ptr(), start);
                let mut bx = 0u32;
                let b = $bits_fn(tmp.as_ptr(), CSIZE as u32, &mut bx);
                $hve(&mut op, b, bx);
                op = $enc_fn(tmp.as_ptr(), CSIZE as u32, op, b, bx);
                start = *ip.add(CSIZE - 1);
                ip = ip.add(CSIZE);
            }
            // Last partial block: use single-block delta-encode.
            let rem = remaining & (CSIZE - 1);
            if rem > 0 {
                op = $enc_pub(ip, rem as u32, op, start);
            }
            op.offset_from(out) as usize
        }
    };
}

macro_rules! def_p4nddec_hl {
    ($name:ident, $T:ty, $delta_dec:ident, $dec_pub:ident, $vbxget:ident) => {
        #[inline]
        pub unsafe fn $name(inp: *const u8, n: usize, out: *mut $T) -> usize {
            if n == 0 {
                return 0;
            }
            let mut ip = inp;
            let mut start: $T = 0 as $T;
            $vbxget(&mut ip, &mut start);
            *out = start;
            let mut op = out.add(1);
            let remaining = n - 1;
            let full_blocks = remaining / CSIZE;
            for _ in 0..full_blocks {
                prefetch_input(ip);
                ip = $dec_pub(ip, CSIZE as u32, op);
                $delta_dec(op, CSIZE as u32, start);
                start = *op.add(CSIZE - 1);
                op = op.add(CSIZE);
            }
            let rem = remaining & (CSIZE - 1);
            if rem > 0 {
                ip = $dec_pub(ip, rem as u32, op);
                $delta_dec(op, rem as u32, start);
            }
            ip.offset_from(inp) as usize
        }
    };
}

macro_rules! def_p4nddec128v_hl {
    ($name:ident, $T:ty, $dec_full:ident, $delta_dec:ident, $dec_partial:ident, $vbxget:ident) => {
        #[inline]
        pub unsafe fn $name(inp: *const u8, n: usize, out: *mut $T) -> usize {
            if n == 0 {
                return 0;
            }
            let mut ip = inp;
            let mut start: $T = 0 as $T;
            $vbxget(&mut ip, &mut start);
            *out = start;
            let mut op = out.add(1);
            let remaining = n - 1;
            #[cfg(target_arch = "x86_64")]
            let simd = if std::arch::is_x86_feature_detected!("avx512f") {
                3
            } else if std::arch::is_x86_feature_detected!("avx2") {
                2
            } else {
                1
            };
            #[cfg(target_arch = "x86")]
            let simd = if std::arch::is_x86_feature_detected!("avx2") {
                2
            } else if std::arch::is_x86_feature_detected!("sse2") {
                1
            } else {
                0
            };
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            let simd = 0;
            for _ in 0..remaining / CSIZE {
                let header = *ip;
                ip = $dec_full(ip, op, start, simd);
                // A width-zero reconstructed block repeats `start`. Keep it in a
                // register instead of loading the final value back from a store
                // that has just filled the block. Smooth OM chunks contain long
                // runs of these blocks, where that dependency otherwise limits
                // store throughput.
                if header != 0 {
                    start = *op.add(CSIZE - 1);
                }
                op = op.add(CSIZE);
            }
            let rem = remaining & (CSIZE - 1);
            if rem > 0 {
                ip = $dec_partial(ip, rem as u32, op);
                $delta_dec(op, rem as u32, start);
            }
            ip.offset_from(inp) as usize
        }
    };
}

def_p4ndenc_hl!(p4ndenc8, u8, bitdienc8, p4denc8, _p4bits8, p4hve8, _p4enc8, vbxput8);
def_p4ndenc_hl!(p4ndenc16, u16, bitdienc16, p4denc16, _p4bits16, p4hve16, _p4enc16, vbxput16);
def_p4ndenc_hl!(p4ndenc32, u32, bitdienc32, p4denc32, _p4bits32, p4hve32, _p4enc32, vbxput32);
def_p4ndenc_hl!(p4ndenc64, u64, bitdienc64, p4denc64, _p4bits64, p4hve64, _p4enc64, vbxput64);

def_p4nddec_hl!(p4nddec8, u8, bitddec8, p4dec8, vbxget8);
def_p4nddec_hl!(p4nddec16, u16, bitddec16, p4dec16, vbxget16);
def_p4nddec_hl!(p4nddec32, u32, bitddec32, p4dec32, vbxget32);

#[inline]
pub unsafe fn p4nddec64(inp: *const u8, n: usize, out: *mut u64) -> usize {
    if n == 0 {
        return 0;
    }
    let mut ip = inp;
    let mut start = 0u64;
    vbxget64(&mut ip, &mut start);
    *out = start;
    let mut op = out.add(1);
    let remaining = n - 1;
    for _ in 0..remaining / CSIZE {
        ip = p4dec64(ip, CSIZE as u32, op);
        bitddec64(op, CSIZE as u32, start);
        start = *op.add(CSIZE - 1);
        op = op.add(CSIZE);
    }
    let rem = remaining & (CSIZE - 1);
    if rem > 0 {
        ip = p4ddec64(ip, rem as u32, op, start);
    }
    ip.offset_from(inp) as usize
}

def_p4ndenc_hl!(p4nd1enc8, u8, bitd1enc8, p4d1enc8, _p4bits8, p4hve8, _p4enc8, vbxput8);
def_p4ndenc_hl!(p4nd1enc16, u16, bitd1enc16, p4d1enc16, _p4bits16, p4hve16, _p4enc16, vbxput16);
def_p4ndenc_hl!(p4nd1enc32, u32, bitd1enc32, p4d1enc32, _p4bits32, p4hve32, _p4enc32, vbxput32);
def_p4ndenc_hl!(p4nd1enc64, u64, bitd1enc64, p4d1enc64, _p4bits64, p4hve64, _p4enc64, vbxput64);

def_p4nddec_hl!(p4nd1dec8, u8, bitd1dec8, p4dec8, vbxget8);
def_p4nddec_hl!(p4nd1dec16, u16, bitd1dec16, p4dec16, vbxget16);
def_p4nddec_hl!(p4nd1dec32, u32, bitd1dec32, p4dec32, vbxget32);
def_p4nddec_hl!(p4nd1dec64, u64, bitd1dec64, p4dec64, vbxget64);

def_p4ndenc_hl!(p4nzenc8, u8, bitzenc8, p4zenc8, _p4bits8, p4hve8, _p4enc8, vbxput8);
def_p4ndenc_hl!(p4nzenc16, u16, bitzenc16, p4zenc16, _p4bits16, p4hve16, _p4enc16, vbxput16);
def_p4ndenc_hl!(p4nzenc32, u32, bitzenc32, p4zenc32, _p4bits32, p4hve32, _p4enc32, vbxput32);
def_p4ndenc_hl!(p4nzenc64, u64, bitzenc64, p4zenc64, _p4bits64, p4hve64, _p4enc64, vbxput64);

// 128v32 variants: use vertical SIMD layout for full CSIZE=128 blocks.
def_p4ndenc_hl!(
    p4nzenc128v16_hl,
    u16,
    bitzenc16,
    p4zenc16,
    _p4bits16,
    p4hve16,
    _p4enc128v16,
    vbxput16
);
def_p4ndenc_hl!(
    p4ndenc128v16_hl,
    u16,
    bitdienc16,
    p4denc16,
    _p4bits16,
    p4hve16,
    _p4enc128v16,
    vbxput16
);
def_p4ndenc_hl!(
    p4nd1enc128v16_hl,
    u16,
    bitd1enc16,
    p4d1enc16,
    _p4bits16,
    p4hve16,
    _p4enc128v16,
    vbxput16
);
def_p4ndenc_hl!(
    p4nzenc128v32_hl,
    u32,
    bitzenc32,
    p4zenc32,
    _p4bits32,
    p4hve32,
    _p4enc128v32,
    vbxput32
);
def_p4ndenc_hl!(
    p4ndenc128v32_hl,
    u32,
    bitdienc32,
    p4denc32,
    _p4bits32,
    p4hve32,
    _p4enc128v32,
    vbxput32
);
def_p4ndenc_hl!(
    p4nd1enc128v32_hl,
    u32,
    bitd1enc32,
    p4d1enc32,
    _p4bits32,
    p4hve32,
    _p4enc128v32,
    vbxput32
);

def_p4nddec_hl!(p4nzdec8, u8, bitzdec8, p4dec8, vbxget8);
def_p4nddec_hl!(p4nzdec16, u16, bitzdec16, p4dec16, vbxget16);
def_p4nddec_hl!(p4nzdec32, u32, bitzdec32, p4dec32, vbxget32);
def_p4nddec_hl!(p4nzdec64, u64, bitzdec64, p4dec64, vbxget64);

// 128v32 decoders: use vertical SIMD layout for full CSIZE=128 blocks.
#[inline]
unsafe fn p4nzdec128v16_hl_with_strategy(
    inp: *const u8,
    n: usize,
    out: *mut u16,
    prefer_vbyte_runs: bool,
) -> usize {
    if n == 0 {
        return 0;
    }
    let mut ip = inp;
    let mut start = 0u16;
    vbxget16(&mut ip, &mut start);
    *out = start;
    let mut op = out.add(1);
    let remaining = n - 1;

    #[cfg(target_arch = "x86_64")]
    let simd = if std::arch::is_x86_feature_detected!("avx512f") {
        3
    } else if std::arch::is_x86_feature_detected!("avx2") {
        2
    } else {
        1
    };
    #[cfg(target_arch = "x86")]
    let simd = if std::arch::is_x86_feature_detected!("avx2") {
        2
    } else if std::arch::is_x86_feature_detected!("sse2") {
        1
    } else {
        0
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let simd = 0;

    // Partial OM chunks with a zero-base VByte stream benefit from reconstructing
    // constant output spans directly. Full 256-block chunks are streaming
    // workloads and retain the SIMD scatter-and-scan path.
    let reconstruct_vbyte_runs =
        (prefer_vbyte_runs || n < 256 * CSIZE) && remaining >= CSIZE && *ip == 0x40;
    let simd = simd | u8::from(reconstruct_vbyte_runs) << 7;
    for _ in 0..remaining / CSIZE {
        let header = *ip;
        ip = p4zdec128v16_full(ip, op, start, simd);
        if header != 0 {
            start = *op.add(CSIZE - 1);
        }
        op = op.add(CSIZE);
    }
    let rem = remaining & (CSIZE - 1);
    if rem > 0 {
        ip = p4dec16(ip, rem as u32, op);
        bitzdec16(op, rem as u32, start);
    }
    ip.offset_from(inp) as usize
}

#[inline]
unsafe fn p4nzdec128v16_hl(inp: *const u8, n: usize, out: *mut u16) -> usize {
    p4nzdec128v16_hl_with_strategy(inp, n, out, false)
}

def_p4nddec128v_hl!(
    p4nddec128v16_delta_hl,
    u16,
    p4ddec128v16_full,
    bitddec16,
    p4dec16,
    vbxget16
);
def_p4nddec128v_hl!(
    p4nd1dec128v16_hl,
    u16,
    p4d1dec128v16_full,
    bitd1dec16,
    p4dec16,
    vbxget16
);
def_p4nddec128v_hl!(
    p4nzdec128v32_hl,
    u32,
    p4zdec128v32_full,
    bitzdec32,
    p4dec32,
    vbxget32
);
def_p4nddec128v_hl!(
    p4nddec128v32_hl,
    u32,
    p4ddec128v32_full,
    bitddec32,
    p4dec32,
    vbxget32
);
def_p4nddec128v_hl!(
    p4nd1dec128v32_hl,
    u32,
    p4d1dec128v32_full,
    bitd1dec32,
    p4dec32,
    vbxget32
);

// ─── 128v / 256v entry points ────────────────────────────────────────────
// The 32-bit single-block functions use the vertical four-lane wire layout.
// The 64-bit functions match C's hybrid vertical-at-<=32/horizontal-above-32
// layout. Remaining aliases retain scalar implementations where wire layout
// is unchanged; SIMD kernel optimization is tracked separately.

pub unsafe fn p4enc128v16(inp: *const u16, n: u32, out: *mut u8) -> *mut u8 {
    p4enc128v16_inner(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4enc128v32(inp: *const u32, n: u32, out: *mut u8) -> *mut u8 {
    p4enc128v32_inner(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4enc128v64(inp: *const u64, n: u32, out: *mut u8) -> *mut u8 {
    p4enc128v64_inner(inp, n, out)
}

#[inline(always)]
pub unsafe fn p4dec128v16(inp: *const u8, n: u32, out: *mut u16) -> *mut u8 {
    p4dec128v16_inner(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4dec128v32(inp: *const u8, n: u32, out: *mut u32) -> *mut u8 {
    p4dec128v32_inner(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4dec128v64(inp: *const u8, n: u32, out: *mut u64) -> *mut u8 {
    p4dec128v64_inner(inp, n, out)
}

#[inline(always)]
pub unsafe fn p4nenc128v16(inp: *const u16, n: usize, out: *mut u8) -> usize {
    p4nenc128v16_hl(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4nenc128v32(inp: *const u32, n: usize, out: *mut u8) -> usize {
    p4nenc32(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4nenc128v64(inp: *const u64, n: usize, out: *mut u8) -> usize {
    p4nenc64(inp, n, out)
}

#[inline(always)]
pub unsafe fn p4ndec128v16(inp: *const u8, n: usize, out: *mut u16) -> usize {
    p4ndec128v16_hl(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4ndec128v32(inp: *const u8, n: usize, out: *mut u32) -> usize {
    p4ndec32(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4ndec128v64(inp: *const u8, n: usize, out: *mut u64) -> usize {
    p4ndec64(inp, n, out)
}

#[inline(always)]
pub unsafe fn p4ndenc128v16(inp: *const u16, n: usize, out: *mut u8) -> usize {
    p4ndenc128v16_hl(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4ndenc128v32(inp: *const u32, n: usize, out: *mut u8) -> usize {
    p4ndenc128v32_hl(inp, n, out)
}

#[inline(always)]
pub unsafe fn p4nddec128v16(inp: *const u8, n: usize, out: *mut u16) -> usize {
    p4nddec128v16_delta_hl(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4nddec128v32(inp: *const u8, n: usize, out: *mut u32) -> usize {
    p4nddec128v32_hl(inp, n, out)
}

#[inline(always)]
pub unsafe fn p4nd1enc128v16(inp: *const u16, n: usize, out: *mut u8) -> usize {
    p4nd1enc128v16_hl(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4nd1enc128v32(inp: *const u32, n: usize, out: *mut u8) -> usize {
    p4nd1enc128v32_hl(inp, n, out)
}

#[inline(always)]
pub unsafe fn p4nd1dec128v16(inp: *const u8, n: usize, out: *mut u16) -> usize {
    p4nd1dec128v16_hl(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4nd1dec128v32(inp: *const u8, n: usize, out: *mut u32) -> usize {
    p4nd1dec128v32_hl(inp, n, out)
}

#[inline(always)]
pub unsafe fn p4nzenc128v16(inp: *const u16, n: usize, out: *mut u8) -> usize {
    p4nzenc128v16_hl(inp, n, out)
}
#[inline(always)]
pub unsafe fn p4nzenc128v32(inp: *const u32, n: usize, out: *mut u8) -> usize {
    p4nzenc128v32_hl(inp, n, out)
}

#[inline(always)]
pub unsafe fn p4nzdec128v16(inp: *const u8, n: usize, out: *mut u16) -> usize {
    p4nzdec128v16_hl(inp, n, out)
}

#[inline(always)]
pub(crate) unsafe fn p4nzdec128v16_single_chunk(inp: *const u8, n: usize, out: *mut u16) -> usize {
    p4nzdec128v16_hl_with_strategy(inp, n, out, true)
}

#[inline(always)]
pub unsafe fn p4nzdec128v32(inp: *const u8, n: usize, out: *mut u32) -> usize {
    p4nzdec128v32_hl(inp, n, out)
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Helpers ──────────────────────────────────────────────────────────

    fn gen32(n: usize) -> Vec<u32> {
        (0..n)
            .map(|i| ((i as u32).wrapping_mul(2654435761)).wrapping_add(i as u32))
            .collect()
    }
    fn gen64(n: usize) -> Vec<u64> {
        (0..n)
            .map(|i| ((i as u64).wrapping_mul(6364136223846793005)).wrapping_add(i as u64))
            .collect()
    }
    fn zero32(n: usize) -> Vec<u32> {
        vec![0u32; n]
    }
    fn zero64(n: usize) -> Vec<u64> {
        vec![0u64; n]
    }
    fn max32(n: usize) -> Vec<u32> {
        vec![u32::MAX; n]
    }
    fn max64(n: usize) -> Vec<u64> {
        vec![u64::MAX; n]
    }
    fn incr32(n: usize) -> Vec<u32> {
        (0..n as u32).collect()
    }
    fn incr64(n: usize) -> Vec<u64> {
        (0..n as u64).collect()
    }

    /// Round-trip test for high-level usize-returning API.
    unsafe fn rt<T: Copy + PartialEq + std::fmt::Debug + Default>(
        src: &[T],
        enc: unsafe fn(*const T, usize, *mut u8) -> usize,
        dec: unsafe fn(*const u8, usize, *mut T) -> usize,
        buf_size: usize,
    ) {
        let mut compressed = vec![0u8; buf_size];
        let written = enc(src.as_ptr(), src.len(), compressed.as_mut_ptr());
        assert!(
            written <= buf_size,
            "encoder overflowed buffer: wrote {written}"
        );

        let mut recovered = vec![T::default(); src.len()];
        let read = dec(compressed.as_ptr(), src.len(), recovered.as_mut_ptr());
        assert!(
            read <= written + 1,
            "decoder consumed more than encoder wrote: {read} > {written}"
        );
        assert_eq!(recovered, src, "round-trip mismatch");
    }

    // ── p4nenc / p4ndec (no delta) ────────────────────────────────────────

    #[test]
    fn p4nenc32_normal() {
        unsafe {
            rt(&gen32(256), p4nenc32, p4ndec32, 4096);
        }
    }
    #[test]
    fn p4nenc32_empty() {
        unsafe {
            rt(&[] as &[u32], p4nenc32, p4ndec32, 16);
        }
    }
    #[test]
    fn p4nenc32_single() {
        unsafe {
            rt(&[42u32], p4nenc32, p4ndec32, 1024);
        }
    }
    #[test]
    fn p4nenc32_zeros() {
        unsafe {
            rt(&zero32(256), p4nenc32, p4ndec32, 4096);
        }
    }
    #[test]
    fn p4nenc32_maxval() {
        unsafe {
            rt(&max32(256), p4nenc32, p4ndec32, 4096);
        }
    }
    #[test]
    fn p4nenc32_odd_len() {
        unsafe {
            rt(&gen32(130), p4nenc32, p4ndec32, 4096);
        }
    }

    #[test]
    fn p4nenc64_normal() {
        unsafe {
            rt(&gen64(256), p4nenc64, p4ndec64, 8192);
        }
    }
    #[test]
    fn p4nenc64_empty() {
        unsafe {
            rt(&[] as &[u64], p4nenc64, p4ndec64, 16);
        }
    }
    #[test]
    fn p4nenc64_single() {
        unsafe {
            rt(&[42u64], p4nenc64, p4ndec64, 1024);
        }
    }
    #[test]
    fn p4nenc64_zeros() {
        unsafe {
            rt(&zero64(256), p4nenc64, p4ndec64, 8192);
        }
    }
    #[test]
    fn p4nenc64_maxval() {
        unsafe {
            rt(&max64(256), p4nenc64, p4ndec64, 8192);
        }
    }
    #[test]
    fn p4nenc64_odd_len() {
        unsafe {
            rt(&gen64(130), p4nenc64, p4ndec64, 8192);
        }
    }

    // ── p4nzenc / p4nzdec (zigzag) ────────────────────────────────────────

    #[test]
    fn p4nzenc32_normal() {
        unsafe {
            rt(&gen32(256), p4nzenc32, p4nzdec32, 4096);
        }
    }
    #[test]
    fn p4nzenc32_empty() {
        unsafe {
            rt(&[] as &[u32], p4nzenc32, p4nzdec32, 16);
        }
    }
    #[test]
    fn p4nzenc32_single() {
        unsafe {
            rt(&[42u32], p4nzenc32, p4nzdec32, 1024);
        }
    }
    #[test]
    fn p4nzenc32_zeros() {
        unsafe {
            rt(&zero32(256), p4nzenc32, p4nzdec32, 4096);
        }
    }
    #[test]
    fn p4nzenc32_maxval() {
        unsafe {
            rt(&max32(256), p4nzenc32, p4nzdec32, 4096);
        }
    }

    #[test]
    fn p4nzenc64_normal() {
        unsafe {
            rt(&gen64(256), p4nzenc64, p4nzdec64, 8192);
        }
    }
    #[test]
    fn p4nzenc64_empty() {
        unsafe {
            rt(&[] as &[u64], p4nzenc64, p4nzdec64, 16);
        }
    }
    #[test]
    fn p4nzenc64_single() {
        unsafe {
            rt(&[42u64], p4nzenc64, p4nzdec64, 1024);
        }
    }
    #[test]
    fn p4nzenc64_zeros() {
        unsafe {
            rt(&zero64(256), p4nzenc64, p4nzdec64, 8192);
        }
    }
    #[test]
    fn p4nzenc64_maxval() {
        unsafe {
            rt(&max64(256), p4nzenc64, p4nzdec64, 8192);
        }
    }

    // ── p4ndenc / p4nddec (delta-0) ──────────────────────────────────────

    #[test]
    fn p4ndenc32_normal() {
        unsafe {
            rt(&incr32(256), p4ndenc32, p4nddec32, 4096);
        }
    }
    #[test]
    fn p4ndenc32_empty() {
        unsafe {
            rt(&[] as &[u32], p4ndenc32, p4nddec32, 16);
        }
    }
    #[test]
    fn p4ndenc32_single() {
        unsafe {
            rt(&[1u32], p4ndenc32, p4nddec32, 1024);
        }
    }

    #[test]
    fn p4ndenc64_normal() {
        unsafe {
            rt(&incr64(256), p4ndenc64, p4nddec64, 8192);
        }
    }
    #[test]
    fn p4ndenc64_empty() {
        unsafe {
            rt(&[] as &[u64], p4ndenc64, p4nddec64, 16);
        }
    }
    #[test]
    fn p4ndenc64_single() {
        unsafe {
            rt(&[1u64], p4ndenc64, p4nddec64, 1024);
        }
    }

    // ── p4nd1enc / p4nd1dec (delta-1) ────────────────────────────────────

    #[test]
    fn p4nd1enc32_normal() {
        unsafe {
            rt(&incr32(256), p4nd1enc32, p4nd1dec32, 4096);
        }
    }
    #[test]
    fn p4nd1enc32_empty() {
        unsafe {
            rt(&[] as &[u32], p4nd1enc32, p4nd1dec32, 16);
        }
    }
    #[test]
    fn p4nd1enc32_single() {
        unsafe {
            rt(&[1u32], p4nd1enc32, p4nd1dec32, 1024);
        }
    }

    #[test]
    fn p4nd1enc64_normal() {
        unsafe {
            rt(&incr64(256), p4nd1enc64, p4nd1dec64, 8192);
        }
    }
    #[test]
    fn p4nd1enc64_empty() {
        unsafe {
            rt(&[] as &[u64], p4nd1enc64, p4nd1dec64, 16);
        }
    }
    #[test]
    fn p4nd1enc64_single() {
        unsafe {
            rt(&[1u64], p4nd1enc64, p4nd1dec64, 1024);
        }
    }

    // ── 128v single-block round-trip ─────────────────────────────────────

    #[test]
    fn p4enc128v32_rt() {
        let input = gen32(128);
        let mut c = vec![0u8; 4096];
        let op = unsafe { p4enc128v32(input.as_ptr(), input.len() as u32, c.as_mut_ptr()) };
        let written = unsafe { op.offset_from(c.as_ptr()) as usize };
        assert!(written <= 4096);

        let mut out = vec![0u32; 128];
        let ip = unsafe { p4dec128v32(c.as_ptr(), input.len() as u32, out.as_mut_ptr()) };
        let consumed = unsafe { ip.offset_from(c.as_ptr()) as usize };
        assert!(consumed <= written + 1);
        assert_eq!(&out[..input.len()], &input[..]);
    }

    #[test]
    fn p4enc128v64_hybrid_layout_round_trip() {
        for input in [
            (0..128).map(|i| (i * 17) as u64).collect::<Vec<_>>(),
            gen64(128),
        ] {
            let mut compressed = vec![0u8; 8192];
            let end =
                unsafe { p4enc128v64(input.as_ptr(), input.len() as u32, compressed.as_mut_ptr()) };
            let written = unsafe { end.offset_from(compressed.as_ptr()) as usize };

            let mut output = vec![0u64; input.len()];
            let end = unsafe {
                p4dec128v64(compressed.as_ptr(), input.len() as u32, output.as_mut_ptr())
            };
            assert_eq!(
                unsafe { end.offset_from(compressed.as_ptr()) as usize },
                written
            );
            assert_eq!(output, input);
        }
    }

    #[test]
    fn bitpack128v64_high_widths_round_trip() {
        for width in 33..64 {
            let mask = (1u64 << width) - 1;
            let input = (0..128)
                .map(|index| {
                    (index as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .rotate_left(index as u32)
                        & mask
                })
                .collect::<Vec<_>>();
            let mut compressed = vec![0u8; 1024];
            let end = unsafe {
                bitpack128v64_block(
                    input.as_ptr(),
                    input.len() as u32,
                    compressed.as_mut_ptr(),
                    width,
                )
            };
            assert_eq!(
                unsafe { end.offset_from(compressed.as_ptr()) as usize },
                width as usize * 16
            );

            let mut output = vec![0u64; input.len()];
            let end = unsafe {
                bitunpack128v64_block(
                    compressed.as_ptr(),
                    input.len() as u32,
                    output.as_mut_ptr(),
                    width,
                )
            };
            assert_eq!(
                unsafe { end.offset_from(compressed.as_ptr()) as usize },
                width as usize * 16
            );
            assert_eq!(output, input, "width {width}");
        }
    }

    // ── Additional correctness checks ────────────────────────────────────

    #[test]
    fn p4nenc32_large_values() {
        // Values that need many bits, testing the bitmap exception path.
        let src: Vec<u32> = (0..256)
            .map(|i| if i % 3 == 0 { u32::MAX } else { i as u32 })
            .collect();
        unsafe {
            rt(&src, p4nenc32, p4ndec32, 8192);
        }
    }

    #[test]
    fn p4nzenc32_alternating() {
        // Mix of small and large deltas.
        let src: Vec<u32> = (0..256)
            .map(|i| if i % 2 == 0 { 0u32 } else { 100 })
            .collect();
        unsafe {
            rt(&src, p4nzenc32, p4nzdec32, 4096);
        }
    }

    #[test]
    fn p4ndenc64_monotonic() {
        // Monotonically increasing, as used by LUT encoder.
        let src: Vec<u64> = (1000..1256).map(|i| i as u64 * 512).collect();
        unsafe {
            rt(&src, p4ndenc64, p4nddec64, 8192);
        }
    }
}
