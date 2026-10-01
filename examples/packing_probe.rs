//! New-package-only diagnostic; no reference codec is linked.
use om_file_format_core::codec::{packing, Layout, Word};
use std::{hint::black_box, time::Instant};
#[inline(never)]
fn run<T: Word>(input: &[T], output: &mut [u8], width: u8, layout: Layout) {
    if layout == Layout::Horizontal {
        black_box(packing::pack(input, width, layout, output).unwrap());
        return;
    }
    for (block, target) in input
        .chunks_exact(128)
        .zip(output.chunks_exact_mut(16 * usize::from(width)))
    {
        black_box(packing::pack(block, width, layout, target).unwrap());
    }
}
#[inline(never)]
fn decode<T: Word>(input: &[u8], output: &mut [T], width: u8, layout: Layout) {
    if layout == Layout::Horizontal {
        black_box(packing::unpack(input, width, layout, output).unwrap());
        return;
    }
    for (source, block) in input
        .chunks_exact(16 * usize::from(width))
        .zip(output.chunks_exact_mut(128))
    {
        black_box(packing::unpack(source, width, layout, block).unwrap());
    }
}
fn profile<T: Word>() {
    for layout in [Layout::Horizontal, Layout::Vertical128] {
        for width in [2, 3, 4, 5, 6, 8, 16, 32] {
            if width > T::BITS {
                continue;
            }
            let input = vec![T::from_u64(1); 2560];
            let mut output = vec![0u8; 320 * usize::from(width)];
            let mut decoded = vec![T::default(); 2560];
            let start = Instant::now();
            for _ in 0..100000 {
                run(
                    black_box(&input),
                    black_box(&mut output),
                    black_box(width),
                    black_box(layout),
                );
            }
            let pack = start.elapsed().as_nanos() / 100000;
            let start = Instant::now();
            for _ in 0..100000 {
                decode(
                    black_box(&output),
                    black_box(&mut decoded),
                    black_box(width),
                    black_box(layout),
                );
            }
            println!(
                "u{} {layout:?} b{width} pack {pack} unpack {} ns",
                T::BITS,
                start.elapsed().as_nanos() / 100000
            );
        }
    }
}

fn main() {
    if std::env::args().any(|arg| arg == "encode32") {
        encode32_probe();
        return;
    }
    if std::env::args().any(|arg| arg == "horizontal32") {
        horizontal32_probe();
        return;
    }
    if std::env::args().any(|arg| arg == "vertical32") {
        vertical32_probe::<u32>();
        vertical32_probe::<u64>();
        return;
    }
    if std::env::args().any(|arg| arg == "vertical16") {
        vertical16_probe();
        return;
    }
    narrow32_probe();
    lut_probe();
    profile::<u16>();
    profile::<u32>();
}

fn lut_probe() {
    let values: Vec<u64> = (0..63).map(|i| i * 7).collect();
    let mut bytes = [0u8; 71];
    packing::pack(&values, 9, Layout::Horizontal, &mut bytes).unwrap();
    let mut output = [0u64; 63];
    let start = Instant::now();
    for _ in 0..1_000_000 {
        black_box(
            packing::unpack(
                black_box(&bytes),
                black_box(9),
                black_box(Layout::Horizontal),
                black_box(&mut output),
            )
            .unwrap(),
        );
    }
    println!(
        "u64 horizontal9 count63 decode {} ns",
        start.elapsed().as_nanos() / 1_000_000
    );
}

fn narrow32_probe() {
    for width in 1..=7 {
        let values: Vec<u32> = (0..2560).map(|i| i & ((1 << width) - 1)).collect();
        let mut bytes = vec![0; 320 * width as usize];
        packing::pack(&values, width, Layout::Horizontal, &mut bytes).unwrap();
        let mut output = vec![0u32; 2560];
        let start = Instant::now();
        for _ in 0..100000 {
            black_box(
                packing::unpack(
                    black_box(&bytes),
                    black_box(width),
                    black_box(Layout::Horizontal),
                    black_box(&mut output),
                )
                .unwrap(),
            );
        }
        println!(
            "narrow32 b{width} decode {} ns",
            start.elapsed().as_nanos() / 100000
        );
    }
}

fn vertical16_probe() {
    for width in 1..=16 {
        let values: Vec<u16> = (0..2560)
            .map(|i| (i as u16) & (u16::MAX >> (16 - width)))
            .collect();
        let mut bytes = vec![0; 320 * width as usize];
        let mut output = vec![0u16; 2560];
        let start = Instant::now();
        for _ in 0..100000 {
            run(
                black_box(&values),
                black_box(&mut bytes),
                black_box(width),
                black_box(Layout::Vertical128),
            );
        }
        let pack = start.elapsed().as_nanos() / 100000;
        let start = Instant::now();
        for _ in 0..100000 {
            decode(
                black_box(&bytes),
                black_box(&mut output),
                black_box(width),
                black_box(Layout::Vertical128),
            );
        }
        println!(
            "vertical16 b{width} pack {pack} unpack {} ns",
            start.elapsed().as_nanos() / 100000
        );
    }
}

fn vertical32_probe<T: Word>() {
    for width in 1..=32 {
        let values: Vec<T> = (0..2560)
            .map(|i| {
                T::from_u64((i as u64).wrapping_mul(0x9e3779b9) & (u32::MAX >> (32 - width)) as u64)
            })
            .collect();
        let mut bytes = vec![0; 320 * width as usize];
        let mut output = vec![T::default(); 2560];
        let start = Instant::now();
        for _ in 0..20000 {
            run(
                black_box(&values),
                black_box(&mut bytes),
                black_box(width),
                black_box(Layout::Vertical128),
            );
        }
        let pack = start.elapsed().as_nanos() / 20000;
        let start = Instant::now();
        for _ in 0..20000 {
            decode(
                black_box(&bytes),
                black_box(&mut output),
                black_box(width),
                black_box(Layout::Vertical128),
            );
        }
        println!(
            "vertical{} b{width} pack {pack} unpack {} ns",
            T::BITS,
            start.elapsed().as_nanos() / 20000
        );
    }
}

fn horizontal32_probe() {
    for width in 3..=32 {
        let values: Vec<u32> = (0..2560)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & (u32::MAX >> (32 - width)))
            .collect();
        let mut bytes = vec![0; 320 * width as usize];
        let mut output = vec![0u32; 2560];
        let start = Instant::now();
        for _ in 0..20000 {
            run(
                black_box(&values),
                black_box(&mut bytes),
                black_box(width),
                black_box(Layout::Horizontal),
            );
        }
        let pack = start.elapsed().as_nanos() / 20000;
        let start = Instant::now();
        for _ in 0..20000 {
            decode(
                black_box(&bytes),
                black_box(&mut output),
                black_box(width),
                black_box(Layout::Horizontal),
            );
        }
        println!(
            "horizontal32 b{width} pack {pack} unpack {} ns",
            start.elapsed().as_nanos() / 20000
        );
    }
}

fn encode32_probe() {
    for width in [1, 2, 4, 8, 16, 31, 32] {
        let values: Vec<u32> = (0..2560)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9) & (u32::MAX >> (32 - width)))
            .collect();
        let mut bytes = vec![0; 320 * width as usize];
        let start = Instant::now();
        for _ in 0..100000 {
            run(
                black_box(&values),
                black_box(&mut bytes),
                black_box(width),
                black_box(Layout::Horizontal),
            );
        }
        println!(
            "encode32 b{width} {} ns",
            start.elapsed().as_nanos() / 100000
        );
    }
}
