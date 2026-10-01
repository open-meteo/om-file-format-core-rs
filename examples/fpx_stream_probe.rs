//! Independent synthetic FPX stream timing, with defined bit-pattern inputs.
use om_file_format_core::codec::fpx;
use std::{hint::black_box, time::Instant};

macro_rules! probe {
    ($ty:ty,$encode:ident,$decode:ident,$bound:ident,$widths:expr) => {{
        for mixed in [false, true] {
            let mut seed = 0x9e3779b97f4a7c15u64;
            let mut previous = 42 as $ty;
            let mut values = Vec::new();
            for (width, blocks) in $widths {
                let width = if mixed { width } else { <$ty>::BITS };
                let mask = <$ty>::MAX >> (<$ty>::BITS - width);
                for _ in 0..blocks {
                    for _ in 0..128 {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let word = (seed as $ty) & mask;
                        previous ^= word.reverse_bits();
                        values.push(previous);
                    }
                }
            }
            let mut bytes = vec![0; fpx::$bound(values.len()).unwrap()];
            let n = fpx::$encode(&values, 42, &mut bytes).unwrap();
            bytes.truncate(n);
            let mut out = vec![0; values.len()];
            assert_eq!(fpx::$decode(&bytes, 42, &mut out), Ok(n));
            assert_eq!(out, values);
            let rounds = 2000;
            let t = Instant::now();
            for _ in 0..rounds {
                black_box(
                    fpx::$decode(black_box(&bytes), black_box(42), black_box(&mut out)).unwrap(),
                );
            }
            println!(
                "{} mixed={mixed} bytes={n}: {:.2} ns/stream",
                stringify!($ty),
                t.elapsed().as_nanos() as f64 / rounds as f64
            );
        }
    }};
}
fn main() {
    probe!(
        u32,
        encode32,
        decode32,
        max_encoded_len32,
        [
            (26, 24),
            (27, 1),
            (28, 11),
            (29, 19),
            (30, 21),
            (31, 9),
            (32, 171)
        ]
    );
    probe!(
        u64,
        encode64,
        decode64,
        max_encoded_len64,
        [(55, 24), (60, 9), (61, 23), (62, 14), (64, 186)]
    );
}
