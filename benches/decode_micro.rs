//! Microbenchmarks isolating key decode paths.
//!
//! Run:
//!   RUSTFLAGS="-C target-cpu=native" cargo +nightly bench --bench decode_micro

#![feature(test)]
extern crate test;
use test::Bencher;

use om_file_format_core::vp4::{p4nzenc128v16, p4nzdec128v16, p4nzenc128v32, p4nzdec128v32};

const N: usize = 10_000 * 128; // ~1.28M elements — matches file read benchmark scale

fn make_compressed_u16(n: usize) -> (Vec<u8>, Vec<u16>) {
    let input: Vec<u16> = (0..n)
        .map(|i| (i as u16).wrapping_mul(7).wrapping_add(3))
        .collect();
    // Generous upper bound
    let mut buf = vec![0u8; n * 4 + 1024];
    let bytes = unsafe {
        p4nzenc128v16(input.as_ptr() as *mut u16, n, buf.as_mut_ptr())
    };
    buf.truncate(bytes);
    (buf, input)
}

fn make_compressed_u32(n: usize) -> (Vec<u8>, Vec<u32>) {
    let input: Vec<u32> = (0..n)
        .map(|i| (i as u32).wrapping_mul(7).wrapping_add(3))
        .collect();
    let mut buf = vec![0u8; n * 8 + 1024];
    let bytes = unsafe {
        p4nzenc128v32(input.as_ptr() as *mut u32, n, buf.as_mut_ptr())
    };
    buf.truncate(bytes);
    (buf, input)
}

#[bench]
fn bench_p4nzdec128v16(bh: &mut Bencher) {
    let (compressed, _) = make_compressed_u16(N);
    let mut out = vec![0u16; N + 128];
    bh.iter(|| {
        let consumed = unsafe {
            p4nzdec128v16(compressed.as_ptr(), N, out.as_mut_ptr())
        };
        test::black_box(consumed);
        test::black_box(out[0]);
    });
    bh.bytes = (N * 2) as u64;
}

#[bench]
fn bench_p4nzdec128v32(bh: &mut Bencher) {
    let (compressed, _) = make_compressed_u32(N);
    let mut out = vec![0u32; N + 128];
    bh.iter(|| {
        let consumed = unsafe {
            p4nzdec128v32(compressed.as_ptr(), N, out.as_mut_ptr())
        };
        test::black_box(consumed);
        test::black_box(out[0]);
    });
    bh.bytes = (N * 4) as u64;
}

// One-block decode (like per-chunk inner loop):
#[bench]
fn bench_p4nzdec128v16_small(bh: &mut Bencher) {
    let chunk_size = 256 * 128; // typical chunk size from benchmark
    let (compressed, _) = make_compressed_u16(chunk_size);
    let mut out = vec![0u16; chunk_size + 128];
    bh.iter(|| {
        let consumed = unsafe {
            p4nzdec128v16(compressed.as_ptr(), chunk_size, out.as_mut_ptr())
        };
        test::black_box(consumed);
        test::black_box(out[0]);
    });
    bh.bytes = (chunk_size * 2) as u64;
}

use om_file_format_core::bitpack_::scalar::bitunpack16 as scalar_bitunpack16;

#[bench]
fn bench_scalar_bitunpack16_b4(bh: &mut Bencher) {
    let n = 10_000 * 128usize;
    let n_blocks = n / 32;
    // Packed at b=4: each block is 4*4=16 bytes
    let inp: Vec<u8> = vec![0x55u8; n_blocks * 16 + 4];
    let mut out = vec![0u16; n + 32];
    bh.iter(|| {
        let consumed = unsafe {
            scalar_bitunpack16(inp.as_ptr(), n, out.as_mut_ptr(), 4)
        };
        test::black_box(consumed);
        test::black_box(out[0]);
    });
    bh.bytes = (n * 2) as u64;
}

use bitpacking::{BitPacker, BitPacker1x};

#[bench]
fn bench_bitpacker1x_then_narrow_b4(bh: &mut Bencher) {
    let n = 10_000 * 128usize;
    let n_blocks = n / 32;
    let inp: Vec<u8> = vec![0x55u8; n_blocks * 16 + 4];
    let mut out = vec![0u16; n + 32];
    let bp = BitPacker1x::new();
    bh.iter(|| {
        let mut ip = inp.as_ptr();
        for block in 0..n_blocks {
            let mut tmp = [0u32; 32];
            let in_slice = unsafe { core::slice::from_raw_parts(ip, 16) };
            bp.decompress(in_slice, &mut tmp, 4);
            let out_slice = &mut out[block*32..block*32+32];
            for i in 0..32 { out_slice[i] = tmp[i] as u16; }
            ip = unsafe { ip.add(16) };
        }
        test::black_box(out[0]);
    });
    bh.bytes = (n * 2) as u64;
}

#[bench]
fn bench_scalar_bitunpack16_b3(bh: &mut Bencher) {
    let n = 10_000 * 128usize;
    let n_blocks = n / 32;
    // b=3: each block is 3*4=12 bytes
    let inp: Vec<u8> = vec![0x55u8; n_blocks * 12 + 4];
    let mut out = vec![0u16; n + 32];
    bh.iter(|| {
        let consumed = unsafe {
            scalar_bitunpack16(inp.as_ptr(), n, out.as_mut_ptr(), 3)
        };
        test::black_box(consumed);
        test::black_box(out[0]);
    });
    bh.bytes = (n * 2) as u64;
}

// Fully hand-unrolled b=3 unpack writing directly to u16
unsafe fn unpack16_b3_block(inp: *const u32, out: *mut u16) {
    let out = core::slice::from_raw_parts_mut(out, 32);
    let inp = core::slice::from_raw_parts(inp, 3);
    let (w0, w1, w2) = (inp[0], inp[1], inp[2]);
    out[0]  = ((w0      ) & 7) as u16;
    out[1]  = ((w0 >>  3) & 7) as u16;
    out[2]  = ((w0 >>  6) & 7) as u16;
    out[3]  = ((w0 >>  9) & 7) as u16;
    out[4]  = ((w0 >> 12) & 7) as u16;
    out[5]  = ((w0 >> 15) & 7) as u16;
    out[6]  = ((w0 >> 18) & 7) as u16;
    out[7]  = ((w0 >> 21) & 7) as u16;
    out[8]  = ((w0 >> 24) & 7) as u16;
    out[9]  = ((w0 >> 27) & 7) as u16;
    out[10] = (((w0 >> 30) | (w1 << 2)) & 7) as u16;
    out[11] = ((w1 >>  1) & 7) as u16;
    out[12] = ((w1 >>  4) & 7) as u16;
    out[13] = ((w1 >>  7) & 7) as u16;
    out[14] = ((w1 >> 10) & 7) as u16;
    out[15] = ((w1 >> 13) & 7) as u16;
    out[16] = ((w1 >> 16) & 7) as u16;
    out[17] = ((w1 >> 19) & 7) as u16;
    out[18] = ((w1 >> 22) & 7) as u16;
    out[19] = ((w1 >> 25) & 7) as u16;
    out[20] = ((w1 >> 28) & 7) as u16;
    out[21] = (((w1 >> 31) | (w2 << 1)) & 7) as u16;
    out[22] = ((w2 >>  2) & 7) as u16;
    out[23] = ((w2 >>  5) & 7) as u16;
    out[24] = ((w2 >>  8) & 7) as u16;
    out[25] = ((w2 >> 11) & 7) as u16;
    out[26] = ((w2 >> 14) & 7) as u16;
    out[27] = ((w2 >> 17) & 7) as u16;
    out[28] = ((w2 >> 20) & 7) as u16;
    out[29] = ((w2 >> 23) & 7) as u16;
    out[30] = ((w2 >> 26) & 7) as u16;
    out[31] = ((w2 >> 29) & 7) as u16;
}

#[bench]
fn bench_hand_unrolled_b3(bh: &mut Bencher) {
    let n = 10_000 * 128usize;
    let n_blocks = n / 32;
    let inp: Vec<u8> = vec![0x55u8; n_blocks * 12 + 4];
    let mut out = vec![0u16; n + 32];
    bh.iter(|| {
        let mut ip = inp.as_ptr() as *const u32;
        for block in 0..n_blocks {
            unsafe { unpack16_b3_block(ip, out.as_mut_ptr().add(block * 32)); }
            ip = unsafe { ip.add(3) };
        }
        test::black_box(out[0]);
    });
    bh.bytes = (n * 2) as u64;
}

#[bench]
fn bench_normal_b3(bh: &mut Bencher) {
    let n = 10_000 * 128usize;
    let n_blocks = n / 32;
    let inp: Vec<u8> = vec![0x55u8; n_blocks * 12 + 4];
    let mut out = vec![0u16; n + 32];
    bh.iter(|| {
        let mut ip = inp.as_ptr() as *const u32;
        for block in 0..n_blocks {
            unsafe { unpack_b3(ip, out.as_mut_ptr().add(block * 32)); }
            ip = unsafe { ip.add(3) };
        }
        test::black_box(out[0]);
    });
    bh.bytes = (n * 2) as u64;
}

use om_file_format_core::bitpack_::unpack16::{bitunpack_zigzag16, unpack_b3};

#[bench]
fn bench_fused_bitunpack_zigzag_b4(bh: &mut Bencher) {
    let n = 10_000 * 128usize;
    let n_blocks = n / 32;
    let inp: Vec<u8> = vec![0x55u8; n_blocks * 16 + 4];
    let mut out = vec![0u16; n + 32];
    bh.iter(|| {
        let (consumed, _) = unsafe {
            bitunpack_zigzag16(inp.as_ptr(), n, out.as_mut_ptr(), 4, 0)
        };
        test::black_box(consumed);
        test::black_box(out[0]);
    });
    bh.bytes = (n * 2) as u64;
}

#[bench]
fn bench_fused_bitunpack_zigzag_b3(bh: &mut Bencher) {
    let n = 10_000 * 128usize;
    let n_blocks = n / 32;
    let inp: Vec<u8> = vec![0x55u8; n_blocks * 12 + 4];
    let mut out = vec![0u16; n + 32];
    bh.iter(|| {
        let (consumed, _) = unsafe {
            bitunpack_zigzag16(inp.as_ptr(), n, out.as_mut_ptr(), 3, 0)
        };
        test::black_box(consumed);
        test::black_box(out[0]);
    });
    bh.bytes = (n * 2) as u64;
}
