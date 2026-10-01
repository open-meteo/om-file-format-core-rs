//! Synthetic reconstruction diagnostic; no reference codec dependencies.
use om_file_format_core::codec::fpx;
use std::{hint::black_box, time::Instant};

fn main() {
    let words32: Vec<u32> = (0..128u32).map(|x| x.wrapping_mul(0x9e3779b9)).collect();
    let words64: Vec<u64> = (0..128u64)
        .map(|x| x.wrapping_mul(0x9e3779b97f4a7c15))
        .collect();
    let mut out32 = [0u32; 128];
    let mut out64 = [0u64; 128];
    for shift in [0, 7, 19] {
        let mut expected32 = 42;
        let mut expected64 = 42;
        for (&word, out) in words32.iter().zip(out32.iter_mut()) {
            expected32 ^= word.reverse_bits() >> shift;
            *out = expected32;
        }
        let check32 = out32;
        for (&word, out) in words64.iter().zip(out64.iter_mut()) {
            expected64 ^= word.reverse_bits() >> shift;
            *out = expected64;
        }
        let check64 = out64;
        assert_eq!(
            fpx::reconstruct32(&words32, shift, 42, &mut out32).unwrap(),
            expected32
        );
        assert_eq!(out32, check32);
        assert_eq!(
            fpx::reconstruct64(&words64, shift, 42, &mut out64).unwrap(),
            expected64
        );
        assert_eq!(out64, check64);
        let rounds = 500_000;
        let time = Instant::now();
        for _ in 0..rounds {
            black_box(
                fpx::reconstruct32(
                    black_box(&words32),
                    black_box(shift),
                    black_box(42),
                    black_box(&mut out32),
                )
                .unwrap(),
            );
        }
        println!(
            "f32 shift {shift}: {:.2} ns/block",
            time.elapsed().as_nanos() as f64 / rounds as f64
        );
        let time = Instant::now();
        for _ in 0..rounds {
            black_box(
                fpx::reconstruct64(
                    black_box(&words64),
                    black_box(shift),
                    black_box(42),
                    black_box(&mut out64),
                )
                .unwrap(),
            );
        }
        println!(
            "f64 shift {shift}: {:.2} ns/block",
            time.elapsed().as_nanos() as f64 / rounds as f64
        );
    }
}
