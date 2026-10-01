use om_file_format_core::codec::{vp4, Layout};
use std::{hint::black_box, time::Instant};
fn main() {
    for width in [4u32, 5, 6] {
        for exceptions in [false, true] {
            let mut state = 0x1234_5678u32;
            let mut values = vec![0; 128 * 64];
            for value in &mut values {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let low = state & ((1 << width) - 1);
                let high = if exceptions && state >> 30 == 0 {
                    1 + ((state >> 20) % 3)
                } else {
                    0
                };
                *value = low | high << width;
            }
            let mut output = vec![0; vp4::max_encoded_len::<u32>(128).unwrap()];
            let mut modes = [0usize; 4];
            for block in values.chunks_exact(128) {
                vp4::encode_block(block, Layout::Vertical128, &mut output).unwrap();
                modes[(output[0] >> 6) as usize] += 1;
            }
            let mut original = Vec::new();
            for block in values.chunks_exact(128) {
                let mut previous = 1000u32;
                original.push(previous);
                for &residual in block {
                    previous =
                        previous.wrapping_add((residual >> 1) ^ 0u32.wrapping_sub(residual & 1));
                    original.push(previous);
                }
            }
            for stream in [false, true] {
                let start = Instant::now();
                for _ in 0..10_000 {
                    if stream {
                        for block in original.chunks_exact(129) {
                            black_box(
                                vp4::encode(
                                    black_box(block),
                                    Layout::Vertical128,
                                    black_box(vp4::Transform::Zigzag),
                                    black_box(&mut output),
                                )
                                .unwrap(),
                            );
                        }
                    } else {
                        for block in values.chunks_exact(128) {
                            black_box(
                                vp4::encode_block(
                                    black_box(block),
                                    Layout::Vertical128,
                                    black_box(&mut output),
                                )
                                .unwrap(),
                            );
                        }
                    }
                }
                println!("u32-b{width} exceptions{exceptions} stream{stream}: {:.1}ns/block modes{modes:?}", start.elapsed().as_nanos() as f64 / 640_000.0);
            }
        }
    }
}
