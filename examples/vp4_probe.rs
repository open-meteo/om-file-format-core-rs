use om_file_format_core::codec::{
    vp4::{self, Transform},
    Layout, Word,
};
use std::{hint::black_box, time::Instant};
fn probe<T: Word>(name: &str, values: &[T], layout: Layout, transform: Transform) {
    let mut wire = vec![0; vp4::max_encoded_len::<T>(values.len()).unwrap()];
    let size = vp4::encode(values, layout, transform, &mut wire).unwrap();
    if name == "delta-u64-bitmap" {
        assert_eq!(wire[3], 0x80 | 10);
    }
    wire.truncate(size);
    let mut output = vec![T::default(); values.len()];
    let rounds = if values.len() > 10_000 {
        1_000
    } else {
        100_000
    };
    let start = Instant::now();
    for _ in 0..rounds {
        black_box(
            vp4::decode(
                black_box(&wire),
                black_box(layout),
                black_box(transform),
                black_box(&mut output),
            )
            .unwrap(),
        );
    }
    println!(
        "{name}: {:.1} ns",
        start.elapsed().as_nanos() as f64 / f64::from(rounds)
    );
    assert!(values == output);
}
fn main() {
    let repeated = vec![1234u16; 32768];
    probe(
        "zigzag-u16-zero-32768",
        &repeated,
        Layout::Vertical128,
        Transform::Zigzag,
    );
    let large: Vec<u16> = (0..32768).map(|i| (100 + i / 2) as u16).collect();
    probe(
        "zigzag-u16-32768",
        &large,
        Layout::Vertical128,
        Transform::Zigzag,
    );
    bitmap_decode::<u32>();
    bitmap_decode::<u64>();
    encode_layers();
    lut_layers();
    let smooth: Vec<u16> = (0..2561).map(|i| (100 + i / 2) as u16).collect();
    let mut bitmap = vec![100_000u64];
    for i in 0..63 {
        bitmap.push(bitmap.last().unwrap() + if i % 6 == 0 { 2048 } else { 700 + i % 11 });
    }
    probe(
        "delta-u64-bitmap",
        &bitmap,
        Layout::Horizontal,
        Transform::Delta,
    );
    probe(
        "delta-u64-initial-only",
        &[100_000u64],
        Layout::Horizontal,
        Transform::Delta,
    );
    let lut: Vec<u64> = (0..64).map(|i| 500 + i * 301 + i % 17).collect();
    probe(
        "zigzag-u16-vertical",
        &smooth,
        Layout::Vertical128,
        Transform::Zigzag,
    );
    probe(
        "delta-u64-horizontal",
        &lut,
        Layout::Horizontal,
        Transform::Delta,
    );
}

fn lut_layers() {
    let values: Vec<u64> = (0..64).map(|i| 100_000 + i * 301 + i % 17).collect();
    let mut wire = vec![0; 102];
    let len = vp4::encode(&values, Layout::Horizontal, Transform::Delta, &mut wire).unwrap();
    assert_eq!(len, 75);
    let mut output = [0u64; 64];
    for stage in 0..3 {
        let start = Instant::now();
        for _ in 0..1_000_000 {
            let result = match stage {
                0 => om_file_format_core::codec::packing::unpack(
                    black_box(&wire[4..75]),
                    black_box(9),
                    Layout::Horizontal,
                    black_box(&mut output[1..]),
                ),
                1 => vp4::decode_block(
                    black_box(&wire[3..75]),
                    Layout::Horizontal,
                    black_box(&mut output[1..]),
                ),
                _ => vp4::decode(
                    black_box(&wire),
                    Layout::Horizontal,
                    Transform::Delta,
                    black_box(&mut output),
                ),
            };
            black_box(result.unwrap());
        }
        println!(
            "lut-layer-{stage}: {:.1} ns",
            start.elapsed().as_nanos() as f64 / 1_000_000.0
        );
    }
    assert_eq!(output.as_slice(), values);
}

fn encode_layers() {
    let mut state = 42u64;
    for width in [2, 10, 16, 32, 64] {
        let values: Vec<u64> = (0..128)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state & (u64::MAX >> (64 - width))
            })
            .collect();
        let mut output = vec![0; vp4::max_encoded_len::<u64>(128).unwrap()];
        let start = Instant::now();
        for _ in 0..100_000 {
            black_box(
                vp4::encode_block(
                    black_box(&values),
                    Layout::Horizontal,
                    black_box(&mut output),
                )
                .unwrap(),
            );
        }
        println!(
            "encode-u64-b{width}: {:.1} ns",
            start.elapsed().as_nanos() as f64 / 100_000.0
        );
    }
}

fn bitmap_decode<T: Word>() {
    let values: Vec<T> = (0..128)
        .map(|i| T::from_u64(700 + i % 71 + if i % 8 == 0 { 8192 } else { 0 }))
        .collect();
    let mut wire = vec![0; vp4::max_encoded_len::<T>(128).unwrap()];
    let len = vp4::encode_block(&values, Layout::Vertical128, &mut wire).unwrap();
    wire.truncate(len);
    assert_eq!(wire[0], 0x80 | 10);
    let mut decoded = vec![T::default(); 128];
    let start = Instant::now();
    for _ in 0..1_000_000 {
        black_box(
            vp4::decode_block(
                black_box(&wire),
                Layout::Vertical128,
                black_box(&mut decoded),
            )
            .unwrap(),
        );
    }
    println!(
        "bitmap-u{}: {:.1} ns",
        T::BITS,
        start.elapsed().as_nanos() as f64 / 1_000_000.0
    );
    assert!(decoded == values);
}
