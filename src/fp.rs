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
#[cfg(target_arch = "x86_64")]
mod x86_64;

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

/// XOR-encode one VSIZE block: fills `p[0..VSIZE]` with XOR deltas, updates `*start`,
/// and returns the OR of all XOR values (for leading-zero count).
#[inline]
unsafe fn xor_encode_block32_scalar(ip: *const u32, p: *mut u32, start: &mut u32) -> u32 {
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
unsafe fn fpxenc32_impl(
    inp: *const u32,
    n: usize,
    out: *mut u8,
    start: u32,
    encode_block: unsafe fn(*const u32, *mut u32, &mut u32) -> u32,
) -> usize {
    let mut op = out;
    let mut ip = inp;
    let mut start_val = start;
    let end = inp.add(n & !(VSIZE - 1));

    while ip != end {
        let mut p = AlignedBuf::<u32, { VSIZE + 32 }>::filled(0);
        let p = p.as_mut_slice();

        let b = encode_block(ip, p.as_mut_ptr(), &mut start_val);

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

#[inline(always)]
pub unsafe fn fpxenc32(inp: *const u32, n: usize, out: *mut u8, start: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2() {
        return x86_64::fpxenc32_avx2(inp, n, out, start);
    }
    fpxenc32_impl(inp, n, out, start, xor_encode_block32_scalar)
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

#[inline(always)]
pub unsafe fn fpxdec32(inp: *const u8, n: usize, out: *mut u32, start: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2() {
        return x86_64::fpxdec32_avx2(inp, n, out, start);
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

#[inline(never)]
unsafe fn fpxdec64_unpack_block(inp: *const u8, out: *mut u64) -> *mut u8 {
    crate::vp4::p4dec128v64(inp, VSIZE as u32, out)
}

#[inline(always)]
pub unsafe fn fpxdec64(inp: *const u8, n: usize, out: *mut u64, start: u64) -> usize {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx512bw() {
        return x86_64::fpxdec64_avx512(inp, n, out, start);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx2() {
        return x86_64::fpxdec64_avx2(inp, n, out, start);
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
