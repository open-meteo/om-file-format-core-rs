//! Independent-package diagnostic, without a reference codec.
use om_file_format_core::codec::{packing, Layout};
use std::{hint::black_box, time::Instant};

fn main() {
    for count in [128, 129, 2560] {
        for width in [33, 40, 48, 55, 60, 61, 62, 63, 64] {
            let values: Vec<u64> = (0..count)
                .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15) >> (64 - width))
                .collect();
            let mut bytes =
                vec![0; packing::packed_len::<u64>(count, width, Layout::Horizontal).unwrap()];
            let mut output = vec![0u64; count];
            let runs = 20_000;
            let start = Instant::now();
            for _ in 0..runs {
                black_box(
                    packing::pack(
                        black_box(&values),
                        black_box(width),
                        Layout::Horizontal,
                        black_box(&mut bytes),
                    )
                    .unwrap(),
                );
            }
            let pack = start.elapsed().as_nanos() / runs;
            let start = Instant::now();
            for _ in 0..runs {
                black_box(
                    packing::unpack(
                        black_box(&bytes),
                        black_box(width),
                        Layout::Horizontal,
                        black_box(&mut output),
                    )
                    .unwrap(),
                );
            }
            let unpack = start.elapsed().as_nanos() / runs;
            assert_eq!(output, values);
            println!("count {count} b{width}: pack {pack} unpack {unpack} ns");
        }
    }
}
