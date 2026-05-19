//! Microbenchmark: isolate the cost of bitunpack128v32 (the main decode inner loop).
//!
//! Run:
//!   RUSTFLAGS="-C target-cpu=native" cargo +nightly bench --bench bitunpack_micro

#![feature(test)]
extern crate test;
use test::Bencher;

use om_file_format_core::bitpack_::{bitpack128v32, bitunpack128v32};

const BLOCKS: usize = 1024; // 1024 × 128 = 131 072 u32 per iteration

fn make_compressed(b: u32) -> Vec<u8> {
    let input: Vec<u32> = (0..128 * BLOCKS)
        .map(|i| {
            let mask = if b == 32 { u32::MAX } else { (1u32 << b) - 1 };
            (i as u32).wrapping_mul(0x9e3779b9) & mask
        })
        .collect();
    let mut buf = vec![0u8; b as usize * 16 * BLOCKS + 32];
    let mut ip = input.as_ptr();
    let mut op = buf.as_mut_ptr();
    for _ in 0..BLOCKS {
        unsafe {
            op = bitpack128v32(ip, op, b);
            ip = ip.add(128);
        }
    }
    buf
}

macro_rules! bench_bitwidth {
    ($name:ident, $b:expr) => {
        #[bench]
        fn $name(bh: &mut Bencher) {
            let compressed = make_compressed($b);
            let mut out = vec![0u32; 128 * BLOCKS + 32];
            bh.iter(|| {
                let mut ip = compressed.as_ptr();
                let mut op = out.as_mut_ptr();
                for _ in 0..BLOCKS {
                    unsafe {
                        ip = bitunpack128v32(ip, op, $b);
                        op = op.add(128);
                    }
                }
                test::black_box(out[0]);
            });
            bh.bytes = (128 * BLOCKS * 4) as u64;
        }
    };
}

bench_bitwidth!(bench_b1,  1);
bench_bitwidth!(bench_b4,  4);
bench_bitwidth!(bench_b8,  8);
bench_bitwidth!(bench_b16, 16);
bench_bitwidth!(bench_b24, 24);
