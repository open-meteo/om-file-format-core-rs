use om_file_format_core::codec::{
    vp4::{self, Transform},
    Layout,
};
use std::{hint::black_box, time::Instant};
fn main() {
    let mut plain = vec![100_000u64];
    let mut bitmap = plain.clone();
    for i in 0..63 {
        plain.push(plain[i] + 301 + i as u64 % 17);
        bitmap.push(
            bitmap[i]
                + if i % 6 == 0 {
                    2048
                } else {
                    700 + i as u64 % 11
                },
        );
    }
    let cases = [plain, bitmap, vec![100_000u64]];
    for (name, values) in ["plain9", "bitmap10", "initial"].into_iter().zip(cases) {
        let mut wire = vec![0; vp4::max_encoded_len::<u64>(values.len()).unwrap()];
        let n = vp4::encode(&values, Layout::Horizontal, Transform::Delta, &mut wire).unwrap();
        wire.truncate(n);
        let mut out = vec![0; values.len()];
        let mut samples = Vec::new();
        for _ in 0..7 {
            let start = Instant::now();
            for _ in 0..500_000 {
                black_box(
                    vp4::decode(
                        black_box(&wire),
                        black_box(Layout::Horizontal),
                        black_box(Transform::Delta),
                        black_box(&mut out),
                    )
                    .unwrap(),
                );
            }
            samples.push(start.elapsed().as_nanos() as f64 / 500_000.0);
        }
        samples.sort_by(f64::total_cmp);
        assert_eq!(out, values);
        println!("{name} {:.2} ns", samples[3]);
    }
}
