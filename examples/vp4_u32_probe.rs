//! Isolate stream reconstruction from block decoding for synthetic u32 data.
use om_file_format_core::codec::{vp4, Layout};
use std::{hint::black_box, time::Instant};

fn main() {
    for transform in [
        vp4::Transform::Delta,
        vp4::Transform::Delta1,
        vp4::Transform::Zigzag,
    ] {
        for shape in 0..3 {
            let mut previous = 0xffff_ffffu32;
            let values: Vec<u32> = (0..32769)
                .map(|i| {
                    let delta = match shape {
                        0 => 1 + (i % 3),
                        1 => {
                            if i % 17 == 0 {
                                8192
                            } else {
                                1 + i % 3
                            }
                        }
                        _ => (i * 7919) % 65536,
                    };
                    previous = previous.wrapping_add(delta);
                    previous
                })
                .collect();
            let mut wire = vec![0; vp4::max_encoded_len::<u32>(values.len()).unwrap()];
            let size = vp4::encode(&values, Layout::Vertical128, transform, &mut wire).unwrap();
            wire.truncate(size);
            let mut decoded = vec![0; values.len()];
            assert_eq!(
                vp4::decode(&wire, Layout::Vertical128, transform, &mut decoded).unwrap(),
                size
            );
            assert_eq!(decoded, values);
            let start = Instant::now();
            for _ in 0..3000 {
                black_box(
                    vp4::decode(
                        black_box(&wire),
                        Layout::Vertical128,
                        black_box(transform),
                        black_box(&mut decoded),
                    )
                    .unwrap(),
                );
            }
            println!(
                "{transform:?}/shape-{shape}: {:.1} ns, {size} bytes",
                start.elapsed().as_nanos() as f64 / 3000.0
            );
        }
    }
}
