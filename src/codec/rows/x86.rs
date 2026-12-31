use super::{Simd, Word};
use crate::codec::x86::{load128, store128};
use core::arch::x86_64::*;

use crate::codec::backend::{Avx2, Ssse3};

#[derive(Clone, Copy)]
pub(in crate::codec) struct Sse2;

// Only these capability-bearing types can enable optional instructions.
trait X86: Copy {
    const AVX: bool = false;
    const WIDE: bool = false;
    const SHUFFLE: bool = false;
    fn unpack<T: Word>(self, input: &[u8], b: u8, output: &mut [T]) -> crate::codec::Result<usize> {
        crate::codec::packing::unpack_portable(input, b, crate::codec::Layout::Horizontal, output)
    }
}
impl X86 for Sse2 {}
impl X86 for Ssse3 {
    const SHUFFLE: bool = true;
}
impl X86 for Avx2 {
    const AVX: bool = true;
    const SHUFFLE: bool = true;
    #[inline]
    fn unpack<T: Word>(self, input: &[u8], b: u8, output: &mut [T]) -> crate::codec::Result<usize> {
        self.unpack(input, b, crate::codec::Layout::Horizontal, output)
    }
}

#[derive(Clone, Copy)]
pub(in crate::codec) struct Wide(pub crate::codec::backend::Avx512Vbmi2, pub Avx2);
impl X86 for Wide {
    const AVX: bool = true;
    const WIDE: bool = true;
    const SHUFFLE: bool = true;
    fn unpack<T: Word>(self, input: &[u8], b: u8, output: &mut [T]) -> crate::codec::Result<usize> {
        let _ = self.0;
        self.1
            .unpack(input, b, crate::codec::Layout::Horizontal, output)
    }
}

use super::tables::{expand, NARROW};
static WINDOWS: [([u16; 16], [u16; 16]); 64] = super::tables::windows(false);
#[inline(always)]
fn shuffle<T: Word>(mask: u8) -> __m128i {
    load128(expand::<T>(mask))
}

#[inline(always)]
fn local<T: Word, const MODE: u8>(x: __m128i) -> __m128i {
    // SAFETY: SSE2 is a baseline feature on x86-64.
    unsafe {
        if T::BITS == 16 {
            let sign = _mm_srai_epi16::<15>(_mm_slli_epi16::<15>(x));
            let x = match MODE {
                crate::codec::vp4::DELTA => x,
                crate::codec::vp4::DELTA1 => _mm_add_epi16(x, _mm_set1_epi16(1)),
                _ => _mm_xor_si128(_mm_srli_epi16::<1>(x), sign),
            };
            let x = _mm_add_epi16(x, _mm_slli_si128::<2>(x));
            let x = _mm_add_epi16(x, _mm_slli_si128::<4>(x));
            _mm_add_epi16(x, _mm_slli_si128::<8>(x))
        } else {
            let sign = _mm_srai_epi32::<31>(_mm_slli_epi32::<31>(x));
            let x = match MODE {
                crate::codec::vp4::DELTA => x,
                crate::codec::vp4::DELTA1 => _mm_add_epi32(x, _mm_set1_epi32(1)),
                _ => _mm_xor_si128(_mm_srli_epi32::<1>(x), sign),
            };
            let x = _mm_add_epi32(x, _mm_slli_si128::<4>(x));
            _mm_add_epi32(x, _mm_slli_si128::<8>(x))
        }
    }
}
#[inline(always)]
fn add<T: Word>(x: __m128i, y: __m128i) -> __m128i {
    // SAFETY: SSE2 is a baseline feature on x86-64.
    unsafe {
        if T::BITS == 16 {
            _mm_add_epi16(x, y)
        } else {
            _mm_add_epi32(x, y)
        }
    }
}
#[inline(always)]
fn last<T: Word>(x: __m128i) -> __m128i {
    // SAFETY: SSE2 is a baseline feature on x86-64.
    unsafe {
        let x = if T::BITS == 16 {
            _mm_shufflehi_epi16::<255>(x)
        } else {
            x
        };
        _mm_shuffle_epi32::<255>(x)
    }
}
impl<T: Word, B: X86> Simd<T> for B {
    const DIRECT: bool = B::SHUFFLE;
    type Vector = __m128i;
    type Carry = __m128i;
    #[inline(always)]
    fn load(self, bytes: &[u8; 16]) -> __m128i {
        load128(bytes)
    }
    #[inline(always)]
    fn store(self, dst: &mut [T], v: __m128i) {
        store128(dst, v)
    }
    #[inline(always)]
    fn shl(self, x: __m128i, n: usize) -> __m128i {
        // SAFETY: SSE2 is a baseline feature on x86-64.
        unsafe {
            let s = _mm_cvtsi32_si128(n as i32);
            if T::BITS == 16 {
                _mm_sll_epi16(x, s)
            } else {
                _mm_sll_epi32(x, s)
            }
        }
    }
    #[inline(always)]
    fn shr(self, x: __m128i, n: usize) -> __m128i {
        // SAFETY: SSE2 is a baseline feature on x86-64.
        unsafe {
            let s = _mm_cvtsi32_si128(n as i32);
            if T::BITS == 16 {
                _mm_srl_epi16(x, s)
            } else {
                _mm_srl_epi32(x, s)
            }
        }
    }
    #[inline(always)]
    fn wire(self, output: &mut [u8; 16], x: __m128i) {
        store128(output, x)
    }
    #[inline(always)]
    fn and(self, x: __m128i, y: __m128i) -> __m128i {
        // SAFETY: SSE2 is a baseline feature on x86-64.
        unsafe { _mm_and_si128(x, y) }
    }
    #[inline(always)]
    fn predict<const MODE: u8>(self, x: __m128i, previous: __m128i) -> __m128i {
        use crate::codec::vp4::{DELTA1, PLAIN, ZIGZAG};
        if MODE == PLAIN {
            return x;
        }
        // SAFETY: SSE2 is baseline. SHUFFLE additionally proves SSSE3.
        unsafe {
            let prev = if T::BITS == 16 {
                if B::SHUFFLE {
                    _mm_alignr_epi8::<14>(x, previous)
                } else {
                    _mm_or_si128(_mm_slli_si128::<2>(x), _mm_srli_si128::<14>(previous))
                }
            } else if B::SHUFFLE {
                _mm_alignr_epi8::<12>(x, previous)
            } else {
                _mm_or_si128(_mm_slli_si128::<4>(x), _mm_srli_si128::<12>(previous))
            };
            if MODE == super::XOR {
                return _mm_xor_si128(x, prev);
            }
            if T::BITS == 16 {
                let d = _mm_sub_epi16(x, prev);
                match MODE {
                    ZIGZAG => _mm_xor_si128(_mm_slli_epi16::<1>(d), _mm_srai_epi16::<15>(d)),
                    DELTA1 => _mm_sub_epi16(d, _mm_set1_epi16(1)),
                    _ => d,
                }
            } else {
                let d = _mm_sub_epi32(x, prev);
                match MODE {
                    ZIGZAG => _mm_xor_si128(_mm_slli_epi32::<1>(d), _mm_srai_epi32::<31>(d)),
                    DELTA1 => _mm_sub_epi32(d, _mm_set1_epi32(1)),
                    _ => d,
                }
            }
        }
    }
    #[inline(always)]
    fn compact(self, high: __m128i) -> (u8, __m128i) {
        if !B::SHUFFLE {
            return super::source::compact::<T, Self>(self, high);
        }
        // SAFETY: SHUFFLE proves SSSE3.
        unsafe {
            let zero = _mm_setzero_si128();
            let m = if T::BITS == 16 {
                let eq = _mm_cmpeq_epi16(high, zero);
                !_mm_movemask_epi8(_mm_packs_epi16(eq, eq)) as u8
            } else {
                let eq = _mm_cmpeq_epi32(high, zero);
                (!_mm_movemask_ps(_mm_castsi128_ps(eq)) as u8) & 15
            };
            let indices = load128(super::tables::compact::<T>(m));
            (m, _mm_shuffle_epi8(high, indices))
        }
    }
    #[inline(always)]
    fn split_quad(self, words: &[T], b: u8, low: &mut [T], high: &mut [T]) -> u32 {
        assert!(B::WIDE && matches!(T::BITS, 16 | 32));
        debug_assert!(b < T::BITS);
        assert!(size_of_val(words) >= 64 && size_of_val(low) >= 64 && size_of_val(high) >= 64);
        // SAFETY: Wide proves AVX512F, BW and VBMI2. All three spans
        // cover 64 initialized bytes. The compact prefix never exceeds
        // this span, and both output slices are exclusive.
        unsafe {
            let x = _mm512_loadu_si512(words.as_ptr().cast());
            let shift = _mm_cvtsi32_si128(i32::from(b));
            let (marks, packed) = if T::BITS == 16 {
                let upper = _mm512_srl_epi16(x, shift);
                let m = _mm512_cmpneq_epi16_mask(upper, _mm512_setzero_si512());
                (m, _mm512_maskz_compress_epi16(m, upper))
            } else {
                let upper = _mm512_srl_epi32(x, shift);
                let m = _mm512_cmpneq_epi32_mask(upper, _mm512_setzero_si512());
                (u32::from(m), _mm512_maskz_compress_epi32(m, upper))
            };
            {
                let mask = (1u32 << b) - 1;
                let mask = if T::BITS == 16 {
                    _mm512_set1_epi16(mask as i16)
                } else {
                    _mm512_set1_epi32(mask as i32)
                };
                _mm512_storeu_si512(low.as_mut_ptr().cast(), _mm512_and_si512(x, mask));
            }
            let active = (1u64 << marks.count_ones()) - 1;
            if T::BITS == 16 {
                _mm512_mask_storeu_epi16(high.as_mut_ptr().cast(), active as u32, packed);
            } else {
                _mm512_mask_storeu_epi32(high.as_mut_ptr().cast(), active as u16, packed);
            }
            marks
        }
    }
    #[inline(always)]
    fn reverse_pair(self, x: __m128i, y: __m128i, shift: u8) -> (__m128i, __m128i) {
        debug_assert!(shift < 32);
        // SAFETY: AVX proves AVX2. The remaining operations use SSE2.
        unsafe {
            let count = _mm_cvtsi32_si128(i32::from(shift));
            if B::AVX {
                let v = reverse_shift::<u32>(_mm256_set_m128i(y, x), count);
                return (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            }
            (
                _mm_srl_epi32(reverse128::<u32>(x), count),
                _mm_srl_epi32(reverse128::<u32>(y), count),
            )
        }
    }
    #[inline(always)]
    fn or(self, x: __m128i, y: __m128i) -> __m128i {
        // SAFETY: SSE2 is a baseline feature on x86-64.
        unsafe { _mm_or_si128(x, y) }
    }
    #[inline(always)]
    fn init(self, previous: T) -> __m128i {
        self.splat(previous)
    }
    #[inline(always)]
    fn splat(self, previous: T) -> __m128i {
        // SAFETY: SSE2 is a baseline feature on x86-64.
        unsafe {
            if T::BITS == 16 {
                _mm_set1_epi16(previous.to_u64() as i16)
            } else {
                _mm_set1_epi32(previous.to_u64() as i32)
            }
        }
    }
    #[inline(always)]
    fn finish(self, c: __m128i) -> T {
        // SAFETY: SSE2 is a baseline feature on x86-64.
        T::from_u64(unsafe { _mm_cvtsi128_si32(c) } as u64)
    }
    #[inline(always)]
    fn local<const MODE: u8>(self, x: __m128i) -> __m128i {
        local::<T, MODE>(x)
    }
    #[inline(always)]
    fn local_pair<const MODE: u8>(self, x: __m128i, y: __m128i) -> (__m128i, __m128i) {
        if !(B::AVX && MODE == crate::codec::vp4::ZIGZAG) {
            return (local::<T, MODE>(x), local::<T, MODE>(y));
        }
        // SAFETY: B::AVX requires the AVX2 capability. Byte shifts stay
        // inside each of the two independent 128-bit lanes.
        unsafe {
            let r = _mm256_set_m128i(y, x);
            let x = if T::BITS == 16 {
                let sign = _mm256_srai_epi16::<15>(_mm256_slli_epi16::<15>(r));
                let x = _mm256_xor_si256(_mm256_srli_epi16::<1>(r), sign);
                let x = _mm256_add_epi16(x, _mm256_slli_si256::<2>(x));
                let x = _mm256_add_epi16(x, _mm256_slli_si256::<4>(x));
                _mm256_add_epi16(x, _mm256_slli_si256::<8>(x))
            } else {
                let sign = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<31>(r));
                let x = _mm256_xor_si256(_mm256_srli_epi32::<1>(r), sign);
                let x = _mm256_add_epi32(x, _mm256_slli_si256::<4>(x));
                _mm256_add_epi32(x, _mm256_slli_si256::<8>(x))
            };
            (_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x))
        }
    }
    #[inline(always)]
    fn add(self, x: __m128i, carry: __m128i) -> __m128i {
        add::<T>(x, carry)
    }
    #[inline(always)]
    fn last(self, x: __m128i) -> __m128i {
        last::<T>(x)
    }
    #[inline(always)]
    fn xor_pair(
        self,
        x: __m128i,
        y: __m128i,
        shift: u8,
        carry: &mut __m128i,
    ) -> (__m128i, __m128i) {
        // SAFETY: AVX proves AVX2. The remaining operations use SSE2.
        unsafe {
            let count = _mm_cvtsi32_si128(i32::from(shift));
            if B::AVX {
                let mut prev = _mm256_broadcastsi128_si256(*carry);
                let delta = reverse_shift::<u32>(_mm256_set_m128i(y, x), count);
                let pair = prefix_xor::<u32>(delta, &mut prev);
                *carry = _mm256_castsi256_si128(prev);
                return (
                    _mm256_castsi256_si128(pair),
                    _mm256_extracti128_si256::<1>(pair),
                );
            }
            let a = xor_local(x, count);
            let b = xor_local(y, count);
            let first = _mm_xor_si128(a, *carry);
            let second = _mm_xor_si128(b, _mm_shuffle_epi32::<255>(first));
            *carry = _mm_shuffle_epi32::<255>(second);
            (first, second)
        }
    }
    #[inline(always)]
    fn words(self, values: &[T]) -> __m128i {
        load128(values)
    }
    #[inline(always)]
    fn unpack_horizontal(
        self,
        input: &[u8],
        b: u8,
        output: &mut [T],
    ) -> crate::codec::Result<usize> {
        X86::unpack(self, input, b, output)
    }
    #[inline(always)]
    fn unpack_high(self, wire: &[u8], bits: u8, count: usize, out: &mut [T; 128]) -> bool {
        if T::BITS != 32 || !B::AVX {
            return super::unpack_high(self, wire, bits, count, out);
        }
        debug_assert!((1..=32).contains(&bits));
        debug_assert!((1..=128).contains(&count));
        let fields = &FIELDS[usize::from(bits) - 1];
        let mask = (u32::MAX >> (32 - bits)) as i32;
        let mut bad = 0;
        // SAFETY: B::AVX proves AVX2. B::WIDE also proves AVX512F and
        // VBMI2. A group can read past its last used bit only inside wire
        // or a padded local copy. Count is at most 128, and each aligned
        // group start has a full vector of initialized scratch available.
        unsafe {
            if B::WIDE {
                let indices = _mm512_loadu_si512(fields.index.as_ptr().cast());
                let ends = _mm512_add_epi32(indices, _mm512_set1_epi32(1));
                let shift = _mm512_loadu_si512(fields.shift.as_ptr().cast());
                for i in (0..count).step_by(16) {
                    let source = &wire[i / 8 * usize::from(bits)..];
                    let raw = if let Some(buf) = source.first_chunk::<64>() {
                        _mm512_loadu_si512(buf.as_ptr().cast())
                    } else {
                        // Only the bytes that exist participate in the load.
                        let valid = (1u64 << source.len()) - 1;
                        _mm512_maskz_loadu_epi8(valid, source.as_ptr().cast())
                    };
                    let lo = _mm512_permutexvar_epi32(indices, raw);
                    let hi = _mm512_permutexvar_epi32(ends, raw);
                    let values = _mm512_and_si512(
                        _mm512_shrdv_epi32(lo, hi, shift),
                        _mm512_set1_epi32(mask),
                    );
                    let valid = (1u32 << (count - i).min(16)) - 1;
                    bad |=
                        u32::from(_mm512_cmpeq_epi32_mask(values, _mm512_setzero_si512())) & valid;
                    let dst = out[i..].first_chunk_mut::<16>().unwrap();
                    _mm512_storeu_si512(dst.as_mut_ptr().cast(), values);
                }
            } else {
                use crate::codec::x86::{load256, store256};
                let indices = load256(&fields.index);
                let ends = _mm256_add_epi32(indices, _mm256_set1_epi32(1));
                let shift = load256(&fields.shift);
                let left = _mm256_sub_epi32(_mm256_set1_epi32(32), shift);
                for i in (0..count).step_by(8) {
                    let source = &wire[i / 8 * usize::from(bits)..];
                    let raw = if let Some(v) = source.first_chunk::<32>() {
                        load256(v)
                    } else {
                        load256(&super::padded::<32>(source))
                    };
                    let lo = _mm256_permutevar8x32_epi32(raw, indices);
                    let hi = _mm256_permutevar8x32_epi32(raw, ends);
                    let values =
                        _mm256_or_si256(_mm256_srlv_epi32(lo, shift), _mm256_sllv_epi32(hi, left));
                    let values = _mm256_and_si256(values, _mm256_set1_epi32(mask));
                    let valid = (1u32 << (count - i).min(8)) - 1;
                    let zeros = _mm256_cmpeq_epi32(values, _mm256_setzero_si256());
                    bad |= (_mm256_movemask_ps(_mm256_castsi256_ps(zeros)) as u32) & valid;
                    store256(&mut out[i..], values);
                }
            }
        }
        bad == 0
    }

    #[inline(always)]
    fn expand(self, high: &[T], mask: u8) -> __m128i {
        if B::SHUFFLE {
            // SAFETY: SHUFFLE requires an SSSE3 or AVX2 capability.
            return unsafe { _mm_shuffle_epi8(load128(high), shuffle::<T>(mask)) };
        }
        let mut row = [T::default(); 8];
        let mut marked = mask;
        let mut rank = 0;
        while marked != 0 {
            row[marked.trailing_zeros() as usize] = high[rank];
            marked &= marked - 1;
            rank += 1;
        }
        load128(&row)
    }

    #[inline(always)]
    fn window(
        self,
        bytes: &[u8; 16],
        offset: usize,
        bits: usize,
        mask: u8,
        bad: &mut __m128i,
    ) -> __m128i {
        assert!(B::SHUFFLE);
        // SAFETY: every shuffle backend has SSSE3.
        unsafe {
            let (pairs, mul) = &NARROW[(bits - 1) * 8 + offset];
            let field = _mm_set1_epi16((1 << bits) - 1);
            let aligned = _mm_shuffle_epi8(load128(bytes), load128(pairs));
            let scaled = _mm_mullo_epi16(aligned, load128(mul));
            let compact = _mm_and_si128(_mm_srli_epi16::<8>(scaled), field);
            let indices = shuffle::<u16>(mask);
            let row = _mm_shuffle_epi8(compact, indices);
            let zeros = _mm_cmpeq_epi16(row, _mm_setzero_si128());
            *bad = _mm_or_si128(*bad, _mm_andnot_si128(indices, zeros));
            row
        }
    }

    #[inline(always)]
    fn widen(self, words: __m128i) -> (__m128i, __m128i) {
        // SAFETY: SSE2 is a baseline feature on x86-64.
        unsafe {
            let zero = _mm_setzero_si128();
            (
                _mm_unpacklo_epi16(words, zero),
                _mm_unpackhi_epi16(words, zero),
            )
        }
    }

    #[inline(always)]
    fn window_quad(
        self,
        bytes: &[u8],
        offset: usize,
        bits: usize,
        marked: u32,
        bad: &mut __m128i,
    ) -> [__m128i; 4] {
        assert!(B::WIDE);
        // SAFETY: only Wide carries both feature tokens.
        unsafe {
            // Each half selects 16 fields from a replicated 16-byte window. At
            // width eight the last pair can wrap, but only its low byte is used.
            let first = load128(bytes);
            let mut packed = _mm512_broadcast_i32x4(first);
            if T::BITS == 16 {
                // The second half contributes only beyond 16 marked lanes.
                // In that case 2 * bits bytes precede the second window
                // and a full 16-byte load fits. Otherwise its value is unused.
                let start = (2 * bits).min(bytes.len() - 16);
                let second = load128(&bytes[start..]);
                packed = _mm512_mask_broadcast_i32x4(packed, 0xff00, second);
            }
            let (indices, shift) = &WINDOWS[(bits - 1) * 8 + offset];
            let indices = _mm512_broadcast_i64x4(crate::codec::x86::load256(indices));
            let shift = _mm512_broadcast_i64x4(crate::codec::x86::load256(shift));
            let packed = _mm512_shuffle_epi8(packed, indices);
            let compact = _mm512_and_si512(
                _mm512_srlv_epi16(packed, shift),
                _mm512_set1_epi16((1 << bits) - 1),
            );
            let (row, invalid) = if T::BITS == 16 {
                let v = _mm512_maskz_expand_epi16(marked, compact);
                (
                    v,
                    marked & _mm512_cmpeq_epi16_mask(v, _mm512_setzero_si512()),
                )
            } else {
                let full = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(compact));
                let v = _mm512_maskz_expand_epi32(marked as u16, full);
                (
                    v,
                    marked & u32::from(_mm512_cmpeq_epi32_mask(v, _mm512_setzero_si512())),
                )
            };
            *bad = _mm_or_si128(*bad, _mm_cvtsi32_si128(invalid as i32));
            // SAFETY: both representations are 64 bytes of integer lanes.
            core::mem::transmute::<__m512i, [__m128i; 4]>(row)
        }
    }
    #[inline(always)]
    fn merge_quad(self, low: [__m128i; 4], high: [__m128i; 4], b: u8) -> [__m128i; 4] {
        assert!(B::WIDE);
        // SAFETY: only Wide carries both feature tokens.
        unsafe {
            let count = _mm_cvtsi32_si128(i32::from(b));
            // SAFETY: the two representations are equal-sized integer vectors.

            let low = core::mem::transmute::<[__m128i; 4], __m512i>(low);
            let high = core::mem::transmute::<[__m128i; 4], __m512i>(high);
            let shifted = if T::BITS == 16 {
                _mm512_sll_epi16(high, count)
            } else {
                _mm512_sll_epi32(high, count)
            };
            core::mem::transmute::<__m512i, [__m128i; 4]>(_mm512_or_si512(low, shifted))
        }
    }
    #[inline(always)]
    fn scan_quad(self, values: [__m128i; 4], carry: &mut __m128i, dst: &mut [T]) {
        assert!(B::WIDE);
        // SAFETY: only Wide carries both feature tokens.
        unsafe {
            assert!(size_of_val(dst) >= 64);
            // SAFETY: four 128-bit rows cover the register in wire order.
            let r = core::mem::transmute::<[__m128i; 4], __m512i>(values);
            let prev = _mm512_broadcast_i32x4(*carry);
            let v = if T::BITS == 16 {
                let sign = _mm512_srai_epi16::<15>(_mm512_slli_epi16::<15>(r));
                let mut sum = _mm512_xor_si512(sign, _mm512_srli_epi16::<1>(r));
                sum = _mm512_add_epi16(sum, _mm512_bslli_epi128::<2>(sum));
                sum = _mm512_add_epi16(sum, _mm512_bslli_epi128::<4>(sum));
                sum = _mm512_add_epi16(sum, _mm512_bslli_epi128::<8>(sum));
                let halves = _mm512_mask_set1_epi16(_mm512_set1_epi16(7), 0xffff0000, 23);
                sum =
                    _mm512_add_epi16(sum, _mm512_maskz_permutexvar_epi16(0xff00ff00, halves, sum));
                sum = _mm512_add_epi16(
                    sum,
                    _mm512_maskz_permutexvar_epi16(0xffff0000, _mm512_set1_epi16(15), sum),
                );
                _mm512_add_epi16(prev, sum)
            } else {
                let sign = _mm512_srai_epi32::<31>(_mm512_slli_epi32::<31>(r));
                let mut sum = _mm512_xor_si512(sign, _mm512_srli_epi32::<1>(r));
                sum = _mm512_add_epi32(sum, _mm512_maskz_alignr_epi32::<15>(0xfffe, sum, sum));
                sum = _mm512_add_epi32(sum, _mm512_maskz_alignr_epi32::<14>(0xfffc, sum, sum));
                sum = _mm512_add_epi32(sum, _mm512_maskz_alignr_epi32::<12>(0xfff0, sum, sum));
                sum = _mm512_add_epi32(sum, _mm512_maskz_alignr_epi32::<8>(0xff00, sum, sum));
                _mm512_add_epi32(prev, sum)
            };
            *carry = _mm512_castsi512_si128(if T::BITS == 16 {
                _mm512_permutexvar_epi16(_mm512_set1_epi16(31), v)
            } else {
                _mm512_permutexvar_epi32(_mm512_set1_epi32(15), v)
            });
            // SAFETY: the exclusive slice covers at least 64 bytes of Word.
            _mm512_storeu_si512(dst.as_mut_ptr().cast(), v);
        }
    }
    const QUADS: bool = B::WIDE;
    #[inline(always)]
    fn valid(self, bad: __m128i) -> bool {
        // SAFETY: WIDE proves SSE4.1 via AVX2. Otherwise SSE2 suffices.
        unsafe {
            if B::WIDE {
                _mm_testz_si128(bad, bad) != 0
            } else {
                _mm_movemask_epi8(bad) == 0
            }
        }
    }
}

use super::Stream;
use crate::codec::{
    backend::{Gfni, Popcnt},
    Result,
};

impl Ssse3 {
    pub(in crate::codec) fn run_rows<T: Word>(
        self,
        stream: impl Stream<T>,
        scratch: &mut [T; 128],
    ) -> Result<usize> {
        #[target_feature(enable = "ssse3")]
        fn kernel<T: Word>(
            cpu: Ssse3,
            stream: impl Stream<T>,
            scratch: &mut [T; 128],
        ) -> Result<usize> {
            stream.run(cpu, scratch)
        }
        // SAFETY: the receiver proves SSSE3.
        unsafe { kernel(self, stream, scratch) }
    }
}

impl Avx2 {
    pub(in crate::codec) fn run_rows<T: Word>(
        self,
        _: Popcnt,
        stream: impl Stream<T>,
        scratch: &mut [T; 128],
    ) -> Result<usize> {
        #[target_feature(enable = "avx2,popcnt")]
        fn kernel<T: Word>(
            cpu: Avx2,
            stream: impl Stream<T>,
            scratch: &mut [T; 128],
        ) -> Result<usize> {
            stream.run(cpu, scratch)
        }
        // SAFETY: the receiver and the POPCNT token establish both features.
        unsafe { kernel(self, stream, scratch) }
    }
}

impl Gfni {
    pub(in crate::codec) fn run_rows<T: Word>(
        self,
        cpu: Avx2,
        _: Popcnt,
        stream: impl Stream<T>,
        scratch: &mut [T; 128],
    ) -> Result<usize> {
        #[target_feature(enable = "avx2,popcnt,gfni")]
        fn kernel<T: Word>(
            cpu: Avx2,
            stream: impl Stream<T>,
            scratch: &mut [T; 128],
        ) -> Result<usize> {
            stream.run(cpu, scratch)
        }
        // SAFETY: the receiver proves GFNI and the arguments prove AVX2 and POPCNT.
        unsafe { kernel(cpu, stream, scratch) }
    }
}

impl Wide {
    pub(super) fn run_rows<T: Word>(
        self,
        stream: impl Stream<T>,
        scratch: &mut [T; 128],
    ) -> Result<usize> {
        #[target_feature(enable = "avx2,avx512vbmi2,avx512vl,avx512bw,popcnt")]
        fn kernel<T: Word>(
            cpu: Wide,
            stream: impl Stream<T>,
            scratch: &mut [T; 128],
        ) -> Result<usize> {
            stream.run(cpu, scratch)
        }
        // SAFETY: Wide carries the AVX2 and VBMI2 proofs, including POPCNT.
        unsafe { kernel(self, stream, scratch) }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(in crate::codec) fn reverse_shift<T: Word>(word: __m256i, count: __m128i) -> __m256i {
    use crate::codec::x86::{load256, store256};
    // Keep word reversal visible to the stream's target features.
    if T::BITS == 32 {
        let mut lanes = [0u32; 8];
        store256(&mut lanes, word);
        _mm256_srl_epi32(load256(&lanes.map(u32::reverse_bits)), count)
    } else {
        let mut lanes = [0u64; 4];
        store256(&mut lanes, word);
        _mm256_srl_epi64(load256(&lanes.map(u64::reverse_bits)), count)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(in crate::codec) fn prefix_xor<T: Word>(
    mut differences: __m256i,
    predictor: &mut __m256i,
) -> __m256i {
    if T::BITS == 32 {
        differences = _mm256_xor_si256(differences, _mm256_slli_si256::<4>(differences));
    }
    differences = _mm256_xor_si256(differences, _mm256_slli_si256::<8>(differences));
    // Both halves scan independently. Propagate the last low lane to the upper half.
    let ends = if T::BITS == 32 {
        _mm256_shuffle_epi32::<255>(differences)
    } else {
        _mm256_unpackhi_epi64(differences, differences)
    };
    let carry = _mm256_permute2x128_si256::<0x08>(ends, ends);
    let values = _mm256_xor_si256(_mm256_xor_si256(differences, carry), *predictor);
    *predictor = if T::BITS == 32 {
        _mm256_permutevar8x32_epi32(values, _mm256_set1_epi32(7))
    } else {
        _mm256_permute4x64_epi64::<255>(values)
    };
    values
}

#[inline(always)]
pub(in crate::codec) fn reverse128<T: Word>(v: __m128i) -> __m128i {
    if T::BITS == 32 {
        let mut lanes = [0u32; 4];
        store128(&mut lanes, v);
        load128(&lanes.map(u32::reverse_bits))
    } else {
        let mut lanes = [0u64; 2];
        store128(&mut lanes, v);
        load128(&lanes.map(u64::reverse_bits))
    }
}

#[inline(always)]
pub(in crate::codec) fn xor_local(v: __m128i, count: __m128i) -> __m128i {
    // SAFETY: all x86-64 targets have SSE2.
    unsafe {
        let reversed = reverse128::<u32>(v);
        let x = _mm_srl_epi32(reversed, count);
        let x = _mm_xor_si128(x, _mm_slli_si128::<4>(x));
        _mm_xor_si128(x, _mm_slli_si128::<8>(x))
    }
}

// For a horizontal group of 8 or 16 packed u32s each field starts in
// one dword and can spill into the next. Group boundaries are byte aligned.
struct Fields {
    index: [u32; 16],
    shift: [u32; 16],
}
static FIELDS: [Fields; 32] = {
    let mut table = [const {
        Fields {
            index: [0; 16],
            shift: [0; 16],
        }
    }; 32];
    let mut b = 1;
    while b <= 32 {
        let mut i = 0;
        while i < 16 {
            let at = i * b;
            table[b - 1].index[i] = (at / 32) as u32;
            table[b - 1].shift[i] = (at % 32) as u32;
            i += 1;
        }
        b += 1;
    }
    table
};
