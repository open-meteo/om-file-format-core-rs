//! x86_64 VP4 exception and high-width unpack kernels.

use super::*;

/// SSSE3-accelerated exception scatter for u32.
///
/// Processes the bitmap 4 bits (one nibble) at a time, matching C's VO32 macro:
///   _mm_shuffle_epi8(slli(pex, b), SHUFFLE_32[nibble]) + base_lane
///
/// Each nibble covers 4 consecutive output elements; the shuffle mask scatters
/// 0–4 consecutive exception values (already loaded from `ex`) into the correct
/// byte positions among those 4 u32 lanes.
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) unsafe fn merge_exceptions_ssse3_u32(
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
#[target_feature(enable = "ssse3")]
#[inline(never)]
#[allow(unused_assignments)] // Each width's final unrolled lane advances a now-dead cursor.
pub(super) unsafe fn bitunpack128v32_exceptions_ssse3(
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
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) unsafe fn bitunpack128v64_horizontal_avx512<const B: usize>(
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

#[inline(always)]
pub(super) unsafe fn prefetch_input<T>(input: *const T) {
    core::arch::x86_64::_mm_prefetch(
        input.wrapping_add(crate::conf::PREFETCH_DISTANCE).cast(),
        core::arch::x86_64::_MM_HINT_T0,
    );
}
