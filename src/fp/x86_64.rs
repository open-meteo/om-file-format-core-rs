//! x86_64 TurboFloat kernels.
//!
//! Parent dispatch validates buffers and runtime CPU features before entry.

use super::*;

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
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hor256(v: core::arch::x86_64::__m256i) -> u32 {
    use core::arch::x86_64::*;
    let v128 = _mm_or_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let v64 = _mm_or_si128(v128, _mm_shuffle_epi32(v128, 0b_10_11_00_01));
    let v32 = _mm_or_si128(v64, _mm_shuffle_epi32(v64, 0b_00_00_10_10));
    _mm_cvtsi128_si32(v32) as u32
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn xor_encode_block32_avx2_entry(ip: *const u32, p: *mut u32, start: &mut u32) -> u32 {
    use core::arch::x86_64::*;
    let b_vec = _mm256_setzero_si256();
    let (b_vec, new_start) = xor_encode_block32_avx2(ip, p, b_vec, *start);
    *start = new_start;
    hor256(b_vec)
}

#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn fpxenc32_avx2(inp: *const u32, n: usize, out: *mut u8, start: u32) -> usize {
    fpxenc32_impl(inp, n, out, start, xor_encode_block32_avx2_entry)
}

/// Reverse the bits within each u32 lane, matching C's `mm256_rbit_epi32`.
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

/// AVX2 full-block decoder. Runtime feature detection occurs in `fpxdec32`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn fpxdec32_avx2(inp: *const u8, n: usize, out: *mut u32, start: u32) -> usize {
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

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn fpxdec64_avx512(inp: *const u8, n: usize, out: *mut u64, start: u64) -> usize {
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

#[target_feature(enable = "avx2")]
pub(super) unsafe fn fpxdec64_avx2(inp: *const u8, n: usize, out: *mut u64, start: u64) -> usize {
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
