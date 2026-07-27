//! TurboFloat XOR codec kernels.
//!
//! # Unsafe kernel contract
//!
//! Raw functions in this doc-hidden conformance module require initialized,
//! non-overlapping input and output allocations covering the declared element
//! count and the codec's documented worst-case encoded size. Integer pointers
//! must be naturally aligned; byte-stream pointers may be unaligned. Decode input
//! must first pass the bounded structural parser used by the safe API. Returned
//! lengths are meaningful consumed or written bytes. Runtime dispatch establishes
//! any CPU feature required by a selected architecture kernel.

pub const VSIZE: usize = 128;

/// Initialized stack scratch space with the alignment required by SIMD kernels.
#[repr(C, align(32))]
struct AlignedBuf<T, const N: usize>([T; N]);

/// Uninitialized aligned scratch used only through raw pointers.
///
/// Decoders must initialize an element before any kernel loads it. No reference to
/// the complete backing array is constructed while any element is uninitialized.
#[repr(C, align(32))]
struct AlignedBufUninit<T, const N: usize>(core::mem::MaybeUninit<[T; N]>);

impl<T: Copy, const N: usize> AlignedBuf<T, N> {
    #[inline(always)]
    fn filled(value: T) -> Self {
        Self([value; N])
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [T; N] {
        &mut self.0
    }
}

impl<T, const N: usize> AlignedBufUninit<T, N> {
    #[inline(always)]
    fn new() -> Self {
        Self(core::mem::MaybeUninit::uninit())
    }

    #[inline(always)]
    fn as_mut_ptr(&mut self) -> *mut T {
        self.0.as_mut_ptr().cast()
    }
}

fn clz32(x: u32) -> u32 {
    if x == 0 {
        return 32;
    }
    x.leading_zeros()
}

fn clz64(x: u64) -> u32 {
    if x == 0 {
        return 64;
    }
    x.leading_zeros()
}

#[inline(always)]
fn rbit32(x: u32) -> u32 {
    x.reverse_bits()
}

#[inline(always)]
fn rbit64(x: u64) -> u64 {
    x.reverse_bits()
}

// ─── AVX2 XOR-delta encode (fpxenc32) ────────────────────────────────────────
//
// Process 8 u32 per SIMD iteration. The XOR-delta "previous value" chain means
// element i depends on element i-1 as XOR predecessor. We break this into:
//   prev_vec = [prev, v[0], v[1], ..., v[6]]   (shift-in previous value)
//   xor_vec  = v ^ prev_vec
// Prefix-difference transform used by the floating-point codec.
//
// The OR-accumulation of all XOR values (to find the leading-zeros count) is
// done with a vector OR across all 8 lanes.

/// XOR-encode a full VSIZE=128 block: writes XOR deltas into `p`, ORs them into `b`.
/// Returns updated (b, start_val).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn xor_encode_block32_avx2(
    ip: *const u32,
    p: *mut u32,
    mut b_vec: core::arch::x86_64::__m256i,
    mut prev_scalar: u32,
) -> (core::arch::x86_64::__m256i, u32) {
    use core::arch::x86_64::*;
    let mut i = 0usize;
    while i < VSIZE {
        let v = _mm256_loadu_si256(ip.add(i) as *const __m256i);

        // Build prev_vec = [prev_scalar, v[0], v[1], v[2], v[3], v[4], v[5], v[6]]
        // Strategy: use _mm_alignr_epi8 within each 128-bit lane, stitching with the lane boundary.
        //   lo_128 = [v[0], v[1], v[2], v[3]]
        //   hi_128 = [v[4], v[5], v[6], v[7]]
        //   prev_lo = alignr([v[0..3]], [prev_scalar, 0, 0, 0], 12) = [prev_scalar, v[0], v[1], v[2]]
        //   prev_hi = alignr([v[4..7]], [v[0..3]], 12) = [v[3], v[4], v[5], v[6]]
        let v_lo = _mm256_castsi256_si128(v);
        let v_hi = _mm256_extracti128_si256(v, 1);
        let prev_128 = _mm_cvtsi32_si128(prev_scalar as i32);
        // _mm_alignr_epi8(a, b, imm8): result = concat(a, b)[imm8..imm8+16] bytes, b in low position.
        // Move prev_scalar into the top 4 bytes of a 128-bit register so that
        // _mm_alignr_epi8(v_lo, prev_high, 12) = bytes[12..28] of concat(v_lo, prev_high)
        //   = [prev_high[12..15], v_lo[0..11]] = [prev, v0, v1, v2]  ✓
        let prev_high = _mm_bslli_si128(prev_128, 12); // [0, 0, 0, prev] in 32-bit elements
        let prev_lo = _mm_alignr_epi8(v_lo, prev_high, 12); // [prev, v0, v1, v2]
        let prev_hi = _mm_alignr_epi8(v_hi, v_lo, 12); // [v3, v4, v5, v6]
        let prev_vec = _mm256_set_m128i(prev_hi, prev_lo);

        let xor_val = _mm256_xor_si256(v, prev_vec);
        b_vec = _mm256_or_si256(b_vec, xor_val);
        _mm256_storeu_si256(p.add(i) as *mut __m256i, xor_val);

        // prev_scalar for next group = last element of current group (v[7] = v_hi[3])
        prev_scalar = _mm_extract_epi32(v_hi, 3) as u32;
        i += 8;
    }
    (b_vec, prev_scalar)
}

/// Horizontal OR reduction of an __m256i to a single u32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hor256(v: core::arch::x86_64::__m256i) -> u32 {
    use core::arch::x86_64::*;
    let v128 = _mm_or_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let v64 = _mm_or_si128(v128, _mm_shuffle_epi32(v128, 0b_10_11_00_01));
    let v32 = _mm_or_si128(v64, _mm_shuffle_epi32(v64, 0b_00_00_10_10));
    _mm_cvtsi128_si32(v32) as u32
}

/// XOR-encode one VSIZE block: fills `p[0..VSIZE]` with XOR deltas, updates `*start`,
/// and returns the OR of all XOR values (for leading-zero count).
/// Uses AVX2 at runtime if available, scalar otherwise.
#[inline]
unsafe fn xor_encode_block32(ip: *const u32, p: *mut u32, start: &mut u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2() {
        use core::arch::x86_64::*;
        let b_vec = _mm256_setzero_si256();
        let (b_vec, new_start) = xor_encode_block32_avx2(ip, p, b_vec, *start);
        *start = new_start;
        return hor256(b_vec);
    }
    let mut b: u32 = 0;
    for i in 0..VSIZE {
        let u = *ip.add(i);
        let xor_val = u ^ *start;
        b |= xor_val;
        *start = u;
        *p.add(i) = xor_val;
    }
    b
}

#[inline(always)]
pub unsafe fn fpxenc32(inp: *const u32, n: usize, out: *mut u8, start: u32) -> usize {
    let mut op = out;
    let mut ip = inp;
    let mut start_val = start;
    let end = inp.add(n & !(VSIZE - 1));

    while ip != end {
        let mut p = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();

        let b = xor_encode_block32(ip, p.as_mut_ptr(), &mut start_val);

        let shift = clz32(b);
        *op = shift as u8;
        op = op.add(1);
        if shift >= 32 {
            for i in 0..VSIZE {
                p[i] = 0;
            }
        } else {
            for i in 0..VSIZE {
                p[i] = rbit32(p[i] << shift);
            }
        }
        let compressed = crate::vp4::p4enc128v32(p.as_ptr(), VSIZE as u32, op);
        op = compressed;
        ip = ip.add(VSIZE);
    }

    let remaining = (inp.add(n) as usize - ip as usize) / 4;
    if remaining > 0 {
        let mut b: u32 = 0;
        let mut p = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        for i in 0..remaining {
            let u = *ip.add(i);
            let xor_val = u ^ start_val;
            b |= xor_val;
            start_val = u;
            p[i] = xor_val;
        }
        let shift = clz32(b);
        *op = shift as u8;
        op = op.add(1);
        if shift >= 32 {
            for i in 0..remaining {
                p[i] = 0;
            }
        } else {
            for i in 0..remaining {
                p[i] = rbit32(p[i] << shift);
            }
        }
        let compressed = crate::vp4::p4enc32(p.as_ptr(), remaining as u32, op);
        op = compressed;
    }

    (op as usize) - (out as usize)
}

/// Reverse the bits within each u32 lane, matching C's `mm256_rbit_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reverse_bits32_avx2(value: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    let reverse_bytes = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8,
        15, 14, 13, 12,
    );
    let reverse_nibbles = _mm256_setr_epi8(
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15, 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5,
        13, 3, 11, 7, 15,
    );
    let nibble_mask = _mm256_set1_epi8(0x0f);
    let bytes = _mm256_shuffle_epi8(value, reverse_bytes);
    let low = _mm256_shuffle_epi8(reverse_nibbles, _mm256_and_si256(bytes, nibble_mask));
    let high = _mm256_shuffle_epi8(
        reverse_nibbles,
        _mm256_and_si256(_mm256_srli_epi64::<4>(bytes), nibble_mask),
    );
    _mm256_or_si256(_mm256_slli_epi64::<4>(low), high)
}

/// Reconstruct one full TurboFloat block after VP4 unpacking.
///
/// Safety: `packed` points to 128 initialized u32 values and `output` points to
/// writable storage for 128 u32 values. The regions may not overlap.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn xor_decode_block32_avx2(
    packed: *const u32,
    output: *mut u32,
    shift: u32,
    mut previous: u32,
) -> u32 {
    use core::arch::x86_64::*;

    if shift >= 32 {
        let repeated = _mm256_set1_epi32(previous as i32);
        for offset in (0..VSIZE).step_by(8) {
            _mm256_storeu_si256(output.add(offset).cast(), repeated);
        }
        return previous;
    }

    let shift_count = _mm_cvtsi32_si128(shift as i32);
    let mut previous_vec = _mm_set1_epi32(previous as i32);
    for offset in (0..VSIZE).step_by(8) {
        let packed_values = _mm256_loadu_si256(packed.add(offset).cast());
        let reversed = reverse_bits32_avx2(packed_values);
        let mut scan = _mm256_srl_epi32(reversed, shift_count);
        // Byte shifts operate independently in both 128-bit halves, so one pair
        // computes both four-lane prefix scans.
        scan = _mm256_xor_si256(scan, _mm256_slli_si256::<4>(scan));
        scan = _mm256_xor_si256(scan, _mm256_slli_si256::<8>(scan));

        let low = _mm_xor_si128(_mm256_castsi256_si128(scan), previous_vec);
        previous_vec = _mm_shuffle_epi32::<0xff>(low);
        let high = _mm_xor_si128(_mm256_extracti128_si256::<1>(scan), previous_vec);
        previous_vec = _mm_shuffle_epi32::<0xff>(high);

        _mm256_storeu_si256(output.add(offset).cast(), _mm256_set_m128i(high, low));
    }
    previous = _mm_cvtsi128_si32(previous_vec) as u32;
    previous
}

/// Keep the large variable-mode VP4 decoder outside the compact TurboFloat loop.
///
/// C also calls this block decoder out of line. Inlining it duplicates every VP4
/// mode inside `fpxdec32` and materially increases stack use and instruction-cache
/// pressure without eliminating the indirect rare-mode calls.
#[inline(never)]
unsafe fn fpxdec32_unpack_block(inp: *const u8, out: *mut u32) -> *mut u8 {
    crate::vp4::p4dec128v32(inp, VSIZE as u32, out)
}

/// AVX2 full-block decoder. Runtime feature detection occurs in `fpxdec32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fpxdec32_avx2(inp: *const u8, n: usize, out: *mut u32, start: u32) -> usize {
    let mut ip = inp;
    let mut op = out;
    let mut start_val = start;
    let end = out.add(n & !(VSIZE - 1));

    while op != end {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut packed = AlignedBufUninit::<u32, { VSIZE + 32 }>::new();
        ip = fpxdec32_unpack_block(ip, packed.as_mut_ptr());
        start_val = xor_decode_block32_avx2(packed.as_mut_ptr(), op, shift, start_val);
        op = op.add(VSIZE);
    }

    let remaining = out.add(n).offset_from(op) as usize;
    if remaining > 0 {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut packed = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let packed = packed.as_mut_slice();
        ip = crate::vp4::p4dec32(ip, remaining as u32, packed.as_mut_ptr());
        if shift >= 32 {
            for value in &mut *core::slice::from_raw_parts_mut(op, remaining) {
                *value = start_val;
            }
        } else {
            for index in 0..remaining {
                let delta = rbit32(packed[index]) >> shift;
                start_val ^= delta;
                *op.add(index) = start_val;
            }
        }
    }

    ip.offset_from(inp) as usize
}

#[inline(always)]
pub unsafe fn fpxdec32(inp: *const u8, n: usize, out: *mut u32, start: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2() {
        return fpxdec32_avx2(inp, n, out, start);
    }

    let mut ip = inp;
    let mut op = out;
    let mut start_val = start;
    let end = out.add(n & !(VSIZE - 1));

    while op != end {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut p = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec128v32(ip, VSIZE as u32, p.as_mut_ptr());
        if shift >= 32 {
            for i in 0..VSIZE {
                *op.add(i) = start_val;
            }
        } else {
            for i in 0..VSIZE {
                let u = rbit32(p[i]) >> shift;
                let v = u ^ start_val;
                *op.add(i) = v;
                start_val = v;
            }
        }
        op = op.add(VSIZE);
    }

    let remaining = ((out.add(n) as usize) - (op as usize)) / 4;
    if remaining > 0 {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut p = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec32(ip, remaining as u32, p.as_mut_ptr());
        if shift >= 32 {
            for i in 0..remaining {
                *op.add(i) = start_val;
            }
        } else {
            for i in 0..remaining {
                let u = rbit32(p[i]) >> shift;
                let v = u ^ start_val;
                *op.add(i) = v;
                start_val = v;
            }
        }
    }

    (ip as usize) - (inp as usize)
}

#[inline(always)]
pub unsafe fn fpxenc64(inp: *const u64, n: usize, out: *mut u8, start: u64) -> usize {
    let mut op = out;
    let mut ip = inp;
    let mut start_val = start;
    let end = inp.add(n & !(VSIZE - 1));

    while ip != end {
        let mut b: u64 = 0;
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        for i in 0..VSIZE {
            let u = *ip.add(i);
            let xor_val = u ^ start_val;
            b |= xor_val;
            start_val = u;
            p[i] = xor_val;
        }
        let shift = clz64(b);
        *op = shift as u8;
        op = op.add(1);
        if shift >= 64 {
            for i in 0..VSIZE {
                p[i] = 0;
            }
        } else {
            for i in 0..VSIZE {
                p[i] = rbit64(p[i] << shift);
            }
        }
        let compressed = crate::vp4::p4enc128v64(p.as_ptr(), VSIZE as u32, op);
        op = compressed;
        ip = ip.add(VSIZE);
    }

    let remaining = (inp.add(n) as usize - ip as usize) / 8;
    if remaining > 0 {
        let mut b: u64 = 0;
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        for i in 0..remaining {
            let u = *ip.add(i);
            let xor_val = u ^ start_val;
            b |= xor_val;
            start_val = u;
            p[i] = xor_val;
        }
        let shift = clz64(b);
        *op = shift as u8;
        op = op.add(1);
        if shift >= 64 {
            for i in 0..remaining {
                p[i] = 0;
            }
        } else {
            for i in 0..remaining {
                p[i] = rbit64(p[i] << shift);
            }
        }
        let compressed = crate::vp4::p4enc64(p.as_ptr(), remaining as u32, op);
        op = compressed;
    }

    (op as usize) - (out as usize)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reverse_bits64_avx2(value: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    let reverse_bytes = _mm256_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13,
        12, 11, 10, 9, 8,
    );
    let reverse_nibbles = _mm256_setr_epi8(
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15, 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5,
        13, 3, 11, 7, 15,
    );
    let nibble_mask = _mm256_set1_epi8(0x0f);
    let bytes = _mm256_shuffle_epi8(value, reverse_bytes);
    let low = _mm256_shuffle_epi8(reverse_nibbles, _mm256_and_si256(bytes, nibble_mask));
    let high = _mm256_shuffle_epi8(
        reverse_nibbles,
        _mm256_and_si256(_mm256_srli_epi64::<4>(bytes), nibble_mask),
    );
    _mm256_or_si256(_mm256_slli_epi64::<4>(low), high)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_decode_block64_avx2(
    packed: *const u64,
    output: *mut u64,
    shift: u32,
    previous: u64,
) -> u64 {
    use core::arch::x86_64::*;

    if shift >= 64 {
        let repeated = _mm256_set1_epi64x(previous as i64);
        for offset in (0..VSIZE).step_by(4) {
            _mm256_storeu_si256(output.add(offset).cast(), repeated);
        }
        return previous;
    }

    let shift_count = _mm_cvtsi32_si128(shift as i32);
    let mut previous_vec = _mm_set1_epi64x(previous as i64);
    for offset in (0..VSIZE).step_by(4) {
        let packed_values = _mm256_loadu_si256(packed.add(offset).cast());
        let reversed = reverse_bits64_avx2(packed_values);
        let mut scan = _mm256_srl_epi64(reversed, shift_count);
        scan = _mm256_xor_si256(scan, _mm256_slli_si256::<8>(scan));

        let low = _mm_xor_si128(_mm256_castsi256_si128(scan), previous_vec);
        previous_vec = _mm_unpackhi_epi64(low, low);
        let high = _mm_xor_si128(_mm256_extracti128_si256::<1>(scan), previous_vec);
        previous_vec = _mm_unpackhi_epi64(high, high);
        _mm256_storeu_si256(output.add(offset).cast(), _mm256_set_m128i(high, low));
    }
    _mm_cvtsi128_si64(previous_vec) as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn reverse_bits64_avx512(value: core::arch::x86_64::__m512i) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;

    let reverse_bytes: [i8; 64] = [
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13,
        12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2,
        1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
    ];
    let reverse_nibbles: [i8; 64] = [
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15, 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5,
        13, 3, 11, 7, 15, 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15, 0, 8, 4, 12, 2, 10,
        6, 14, 1, 9, 5, 13, 3, 11, 7, 15,
    ];
    let reverse_bytes = _mm512_loadu_si512(reverse_bytes.as_ptr().cast());
    let reverse_nibbles = _mm512_loadu_si512(reverse_nibbles.as_ptr().cast());
    let nibble_mask = _mm512_set1_epi8(0x0f);
    let bytes = _mm512_shuffle_epi8(value, reverse_bytes);
    let low = _mm512_shuffle_epi8(reverse_nibbles, _mm512_and_si512(bytes, nibble_mask));
    let high = _mm512_shuffle_epi8(
        reverse_nibbles,
        _mm512_and_si512(_mm512_srli_epi64::<4>(bytes), nibble_mask),
    );
    _mm512_or_si512(_mm512_slli_epi64::<4>(low), high)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn xor_decode_block64_avx512(
    packed: *const u64,
    output: *mut u64,
    shift: u32,
    mut previous: u64,
) -> u64 {
    use core::arch::x86_64::*;

    if shift >= 64 {
        let repeated = _mm512_set1_epi64(previous as i64);
        for offset in (0..VSIZE).step_by(8) {
            _mm512_storeu_si512(output.add(offset).cast(), repeated);
        }
        return previous;
    }

    let shift_count = _mm512_set1_epi64(shift as i64);
    let first_quarter = _mm512_setr_epi64(0, 0, 1, 1, 1, 1, 1, 1);
    let second_quarter = _mm512_setr_epi64(0, 0, 0, 0, 3, 3, 3, 3);
    let third_quarter = _mm512_setr_epi64(0, 0, 0, 0, 0, 0, 5, 5);
    for offset in (0..VSIZE).step_by(8) {
        let packed_values = _mm512_loadu_si512(packed.add(offset).cast());
        let reversed = reverse_bits64_avx512(packed_values);
        let mut scan = _mm512_srlv_epi64(reversed, shift_count);
        scan = _mm512_xor_si512(scan, _mm512_bslli_epi128::<8>(scan));
        let local_scan = scan;
        scan = _mm512_xor_si512(
            scan,
            _mm512_maskz_permutexvar_epi64(0xfc, first_quarter, local_scan),
        );
        scan = _mm512_xor_si512(
            scan,
            _mm512_maskz_permutexvar_epi64(0xf0, second_quarter, local_scan),
        );
        scan = _mm512_xor_si512(
            scan,
            _mm512_maskz_permutexvar_epi64(0xc0, third_quarter, local_scan),
        );
        scan = _mm512_xor_si512(scan, _mm512_set1_epi64(previous as i64));
        _mm512_storeu_si512(output.add(offset).cast(), scan);
        previous = _mm_extract_epi64::<1>(_mm512_extracti32x4_epi32::<3>(scan)) as u64;
    }
    previous
}

#[inline(never)]
unsafe fn fpxdec64_unpack_block(inp: *const u8, out: *mut u64) -> *mut u8 {
    crate::vp4::p4dec128v64(inp, VSIZE as u32, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn fpxdec64_avx512(inp: *const u8, n: usize, out: *mut u64, start: u64) -> usize {
    let mut ip = inp;
    let mut op = out;
    let mut start_val = start;
    let end = out.add(n & !(VSIZE - 1));

    while op != end {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut packed = AlignedBufUninit::<u64, { VSIZE + 32 }>::new();
        ip = fpxdec64_unpack_block(ip, packed.as_mut_ptr());
        start_val = xor_decode_block64_avx512(packed.as_mut_ptr(), op, shift, start_val);
        op = op.add(VSIZE);
    }

    let remaining = ((out.add(n) as usize) - (op as usize)) / 8;
    if remaining > 0 {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec64(ip, remaining as u32, p.as_mut_ptr());
        if shift >= 64 {
            for i in 0..remaining {
                *op.add(i) = start_val;
            }
        } else {
            for i in 0..remaining {
                let u = rbit64(p[i]) >> shift;
                let v = u ^ start_val;
                *op.add(i) = v;
                start_val = v;
            }
        }
    }

    (ip as usize) - (inp as usize)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fpxdec64_avx2(inp: *const u8, n: usize, out: *mut u64, start: u64) -> usize {
    let mut ip = inp;
    let mut op = out;
    let mut start_val = start;
    let end = out.add(n & !(VSIZE - 1));

    while op != end {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut packed = AlignedBufUninit::<u64, { VSIZE + 32 }>::new();
        ip = fpxdec64_unpack_block(ip, packed.as_mut_ptr());
        start_val = xor_decode_block64_avx2(packed.as_mut_ptr(), op, shift, start_val);
        op = op.add(VSIZE);
    }

    let remaining = ((out.add(n) as usize) - (op as usize)) / 8;
    if remaining > 0 {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec64(ip, remaining as u32, p.as_mut_ptr());
        if shift >= 64 {
            for i in 0..remaining {
                *op.add(i) = start_val;
            }
        } else {
            for i in 0..remaining {
                let u = rbit64(p[i]) >> shift;
                let v = u ^ start_val;
                *op.add(i) = v;
                start_val = v;
            }
        }
    }

    (ip as usize) - (inp as usize)
}

#[inline(always)]
pub unsafe fn fpxdec64(inp: *const u8, n: usize, out: *mut u64, start: u64) -> usize {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx512bw() {
        return fpxdec64_avx512(inp, n, out, start);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2() {
        return fpxdec64_avx2(inp, n, out, start);
    }

    let mut ip = inp;
    let mut op = out;
    let mut start_val = start;
    let end = out.add(n & !(VSIZE - 1));

    while op != end {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec128v64(ip, VSIZE as u32, p.as_mut_ptr());
        if shift >= 64 {
            for i in 0..VSIZE {
                *op.add(i) = start_val;
            }
        } else {
            for i in 0..VSIZE {
                let u = rbit64(p[i]) >> shift;
                let v = u ^ start_val;
                *op.add(i) = v;
                start_val = v;
            }
        }
        op = op.add(VSIZE);
    }

    let remaining = ((out.add(n) as usize) - (op as usize)) / 8;
    if remaining > 0 {
        let shift = *ip as u32;
        ip = ip.add(1);
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec64(ip, remaining as u32, p.as_mut_ptr());
        if shift >= 64 {
            for i in 0..remaining {
                *op.add(i) = start_val;
            }
        } else {
            for i in 0..remaining {
                let u = rbit64(p[i]) >> shift;
                let v = u ^ start_val;
                *op.add(i) = v;
                start_val = v;
            }
        }
    }

    (ip as usize) - (inp as usize)
}

// Stub implementations for other fp functions (not called by OM decoder/encoder)

#[inline(always)]
pub unsafe fn p4nzzenc128v32(inp: *const u32, n: usize, out: *mut u8, start: u32) -> usize {
    let mut op = out;
    let mut ip = inp;
    let mut prev = start;
    let mut pd: u32 = 0;
    let end = inp.add(n & !(VSIZE - 1));

    while ip != end {
        let mut p = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        for i in 0..VSIZE {
            let u = *ip.add(i);
            let d = u.wrapping_sub(prev);
            let zz =
                ((d.wrapping_sub(pd) as i32) << 1 ^ ((d.wrapping_sub(pd) as i32) >> 31)) as u32;
            p[i] = zz;
            pd = d;
            prev = u;
        }
        op = crate::vp4::p4enc32(p.as_ptr(), VSIZE as u32, op);
        ip = ip.add(VSIZE);
    }
    let remaining = (inp.add(n) as usize - ip as usize) / 4;
    if remaining > 0 {
        let mut p = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        for i in 0..remaining {
            let u = *ip.add(i);
            let d = u.wrapping_sub(prev);
            let zz =
                ((d.wrapping_sub(pd) as i32) << 1 ^ ((d.wrapping_sub(pd) as i32) >> 31)) as u32;
            p[i] = zz;
            pd = d;
            prev = u;
        }
        op = crate::vp4::p4enc32(p.as_ptr(), remaining as u32, op);
    }
    (op as usize) - (out as usize)
}

#[inline(always)]
pub unsafe fn p4nzzdec128v32(inp: *const u8, n: usize, out: *mut u32, start: u32) -> usize {
    let mut ip = inp;
    let mut op = out;
    let mut prev = start;
    let mut pd: u32 = 0;
    let end = out.add(n & !(VSIZE - 1));

    while op != end {
        let mut p = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec32(ip, VSIZE as u32, p.as_mut_ptr());
        for i in 0..VSIZE {
            let zz = p[i];
            let d = ((zz >> 1) ^ (!(zz & 1).wrapping_sub(1))) as i32 as u32;
            let v = prev.wrapping_add(d.wrapping_add(pd));
            *op.add(i) = v;
            pd = d;
            prev = v;
        }
        op = op.add(VSIZE);
    }
    let remaining = ((out.add(n) as usize) - (op as usize)) / 4;
    if remaining > 0 {
        let mut p = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec32(ip, remaining as u32, p.as_mut_ptr());
        for i in 0..remaining {
            let zz = p[i];
            let d = ((zz >> 1) ^ (!(zz & 1).wrapping_sub(1))) as i32 as u32;
            let v = prev.wrapping_add(d.wrapping_add(pd));
            *op.add(i) = v;
            pd = d;
            prev = v;
        }
    }
    (ip as usize) - (inp as usize)
}

#[inline(always)]
pub unsafe fn p4nzzenc128v64(inp: *const u64, n: usize, out: *mut u8, start: u64) -> usize {
    let mut op = out;
    let mut ip = inp;
    let mut prev = start;
    let mut pd: u64 = 0;
    let end = inp.add(n & !(VSIZE - 1));

    while ip != end {
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        for i in 0..VSIZE {
            let u = *ip.add(i);
            let d = u.wrapping_sub(prev);
            let zz =
                ((d.wrapping_sub(pd) as i64) << 1 ^ ((d.wrapping_sub(pd) as i64) >> 63)) as u64;
            p[i] = zz;
            pd = d;
            prev = u;
        }
        op = crate::vp4::p4enc64(p.as_ptr(), VSIZE as u32, op);
        ip = ip.add(VSIZE);
    }
    let remaining = (inp.add(n) as usize - ip as usize) / 8;
    if remaining > 0 {
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        for i in 0..remaining {
            let u = *ip.add(i);
            let d = u.wrapping_sub(prev);
            let zz =
                ((d.wrapping_sub(pd) as i64) << 1 ^ ((d.wrapping_sub(pd) as i64) >> 63)) as u64;
            p[i] = zz;
            pd = d;
            prev = u;
        }
        op = crate::vp4::p4enc64(p.as_ptr(), remaining as u32, op);
    }
    (op as usize) - (out as usize)
}

#[inline(always)]
pub unsafe fn p4nzzdec128v64(inp: *const u8, n: usize, out: *mut u64, start: u64) -> usize {
    let mut ip = inp;
    let mut op = out;
    let mut prev = start;
    let mut pd: u64 = 0;
    let end = out.add(n & !(VSIZE - 1));

    while op != end {
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec64(ip, VSIZE as u32, p.as_mut_ptr());
        for i in 0..VSIZE {
            let zz = p[i];
            let d = ((zz >> 1) ^ (!(zz & 1).wrapping_sub(1))) as i64 as u64;
            let v = prev.wrapping_add(d.wrapping_add(pd));
            *op.add(i) = v;
            pd = d;
            prev = v;
        }
        op = op.add(VSIZE);
    }
    let remaining = ((out.add(n) as usize) - (op as usize)) / 8;
    if remaining > 0 {
        let mut p = AlignedBuf::<u64, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();
        ip = crate::vp4::p4dec64(ip, remaining as u32, p.as_mut_ptr());
        for i in 0..remaining {
            let zz = p[i];
            let d = ((zz >> 1) ^ (!(zz & 1).wrapping_sub(1))) as i64 as u64;
            let v = prev.wrapping_add(d.wrapping_add(pd));
            *op.add(i) = v;
            pd = d;
            prev = v;
        }
    }
    (ip as usize) - (inp as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_buffers_are_32_byte_aligned() {
        assert_eq!(core::mem::align_of::<AlignedBuf<u32, { VSIZE + 32 }>>(), 32);
        assert_eq!(core::mem::align_of::<AlignedBuf<u64, { VSIZE + 32 }>>(), 32);
    }

    #[test]
    fn fpx32_block_boundaries_round_trip_with_guards() {
        for n in [0, 17, 127, 128, 129, 256] {
            let input: Vec<u32> = (0..n)
                .map(|i| {
                    (i as u32)
                        .wrapping_mul(0x9e37_79b9)
                        .rotate_left((i % 31) as u32)
                })
                .collect();
            let mut compressed = vec![0xa5; 2 + 4096 + 2];
            let len = unsafe { fpxenc32(input.as_ptr(), n, compressed.as_mut_ptr().add(2), 0) };
            assert_eq!(&compressed[..2], &[0xa5; 2]);
            assert_eq!(&compressed[2 + 4096..], &[0xa5; 2]);

            let mut output = vec![0xdead_beef; n + 2];
            let consumed =
                unsafe { fpxdec32(compressed.as_ptr().add(2), n, output.as_mut_ptr().add(1), 0) };
            assert_eq!(consumed, len, "cursor mismatch at n={n}");
            assert_eq!(&output[1..1 + n], &input, "round trip failed at n={n}");
            assert_eq!((output[0], output[n + 1]), (0xdead_beef, 0xdead_beef));
        }
    }

    #[test]
    fn fpx64_block_boundaries_round_trip_with_guards() {
        for n in [0, 17, 127, 128, 129, 256] {
            let input: Vec<u64> = (0..n)
                .map(|i| {
                    (i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .rotate_left((i % 63) as u32)
                })
                .collect();
            let mut compressed = vec![0xa5; 2 + 8192 + 2];
            let len = unsafe { fpxenc64(input.as_ptr(), n, compressed.as_mut_ptr().add(2), 0) };
            assert_eq!(&compressed[..2], &[0xa5; 2]);
            assert_eq!(&compressed[2 + 8192..], &[0xa5; 2]);

            let mut output = vec![0xdead_beef_dead_beef; n + 2];
            let consumed =
                unsafe { fpxdec64(compressed.as_ptr().add(2), n, output.as_mut_ptr().add(1), 0) };
            assert_eq!(consumed, len, "cursor mismatch at n={n}");
            assert_eq!(&output[1..1 + n], &input, "round trip failed at n={n}");
            assert_eq!(
                (output[0], output[n + 1]),
                (0xdead_beef_dead_beef, 0xdead_beef_dead_beef)
            );
        }
    }

    #[test]
    fn floating_point_special_values_cross_block_boundaries() {
        let f32_patterns = [
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            1.0f32.to_bits(),
            (-1.0f32).to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            f32::NAN.to_bits(),
            0x7fc0_1234,
            f32::MIN_POSITIVE.to_bits(),
            1u32,
            f32::MAX.to_bits(),
        ];
        let f64_patterns = [
            0.0f64.to_bits(),
            (-0.0f64).to_bits(),
            1.0f64.to_bits(),
            (-1.0f64).to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            f64::NAN.to_bits(),
            0x7ff8_0000_0000_1234,
            f64::MIN_POSITIVE.to_bits(),
            1u64,
            f64::MAX.to_bits(),
        ];

        for n in [0, 1, 127, 128, 129, 257] {
            let input32: Vec<u32> = (0..n)
                .map(|index| f32_patterns[index % f32_patterns.len()])
                .collect();
            let mut encoded32 = vec![0u8; 8192];
            let encoded_len32 = unsafe { fpxenc32(input32.as_ptr(), n, encoded32.as_mut_ptr(), 0) };
            let mut output32 = vec![0u32; n];
            let consumed32 = unsafe { fpxdec32(encoded32.as_ptr(), n, output32.as_mut_ptr(), 0) };
            assert_eq!(consumed32, encoded_len32);
            assert_eq!(output32, input32);

            let input64: Vec<u64> = (0..n)
                .map(|index| f64_patterns[index % f64_patterns.len()])
                .collect();
            let mut encoded64 = vec![0u8; 16384];
            let encoded_len64 = unsafe { fpxenc64(input64.as_ptr(), n, encoded64.as_mut_ptr(), 0) };
            let mut output64 = vec![0u64; n];
            let consumed64 = unsafe { fpxdec64(encoded64.as_ptr(), n, output64.as_mut_ptr(), 0) };
            assert_eq!(consumed64, encoded_len64);
            assert_eq!(output64, input64);
        }
    }

    #[test]
    fn fpxenc32_dec32_rt() {
        let floats: Vec<f32> = (0..256).map(|i| (i as f32) * 1.7 + 0.3).collect();
        let input: Vec<u32> = floats.iter().map(|f| f.to_bits()).collect();
        let start = input[0];

        let mut c = vec![0u8; 4096];
        let len = unsafe { fpxenc32(input.as_ptr(), input.len(), c.as_mut_ptr(), start) };
        assert!(len > 0);
        assert!(len <= 4096);

        let mut out = vec![0u32; input.len()];
        let consumed = unsafe { fpxdec32(c.as_ptr(), input.len(), out.as_mut_ptr(), start) };
        assert!(consumed <= len);

        assert_eq!(&out[..], &input[..], "fpxenc32→fpxdec32 round-trip failed");
    }

    #[test]
    fn fpxenc64_dec64_rt() {
        let floats: Vec<f64> = (0..256).map(|i| (i as f64) * 1.7 + 0.3).collect();
        let input: Vec<u64> = floats.iter().map(|f| f.to_bits()).collect();
        let start = input[0];

        let mut c = vec![0u8; 8192];
        let len = unsafe { fpxenc64(input.as_ptr(), input.len(), c.as_mut_ptr(), start) };
        assert!(len > 0);
        assert!(len <= 8192);

        let mut out = vec![0u64; input.len()];
        let consumed = unsafe { fpxdec64(c.as_ptr(), input.len(), out.as_mut_ptr(), start) };
        assert!(consumed <= len);

        assert_eq!(&out[..], &input[..], "fpxenc64→fpxdec64 round-trip failed");
    }
}
