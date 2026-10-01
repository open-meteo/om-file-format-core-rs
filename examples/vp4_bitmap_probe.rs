use om_file_format_core::codec::{packing, vp4, Layout};
use std::{hint::black_box, time::Instant};
fn main() {
    for e in 2..=6u8 {
        let b = 32 - e;
        let mask = u32::MAX >> e;
        let values: Vec<u32> = (0..128u32)
            .map(|i| {
                let low = i.wrapping_mul(0x9e37_79b9).rotate_left(13) & mask;
                low | if i % 8 == 0 { u32::MAX << b } else { 0 }
            })
            .collect();
        let mut wire = vec![0; vp4::max_encoded_len::<u32>(128).unwrap()];
        let len = vp4::encode_block(&values, Layout::Vertical128, &mut wire).unwrap();
        wire.truncate(len);
        assert_eq!(wire[0], 0x80 | b);
        assert_eq!(wire[1], e);
        let low_start = 18 + (16 * usize::from(e)).div_ceil(8);
        let mut output = [0; 128];
        for layer in 0..2 {
            let start = Instant::now();
            for _ in 0..500_000 {
                let result = if layer == 0 {
                    packing::unpack(
                        black_box(&wire[low_start..]),
                        black_box(b),
                        Layout::Vertical128,
                        black_box(&mut output),
                    )
                } else {
                    vp4::decode_block(
                        black_box(&wire),
                        Layout::Vertical128,
                        black_box(&mut output),
                    )
                };
                black_box(result.unwrap());
            }
            println!(
                "bitmap-b{b}-e{e} layer{layer}: {:.1}ns",
                start.elapsed().as_nanos() as f64 / 500_000.0
            );
        }
        assert_eq!(output.as_slice(), values);
    }
}
