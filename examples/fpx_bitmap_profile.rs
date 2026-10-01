//! Inspect the synthetic f32 stream's bitmap widths/counts; no timing loop.
use om_file_format_core::codec::{fpx, vp4, Layout};
use std::collections::BTreeMap;

fn main() {
    let values: Vec<u32> = (0..32768)
        .map(|index| ((index as f32 * 0.03125).sin() * 30.0 + index as f32 * 0.001).to_bits())
        .collect();
    let mut wire = vec![0; fpx::max_encoded_len32(values.len()).unwrap()];
    let size = fpx::encode32(&values, 0, &mut wire).unwrap();
    wire.truncate(size);
    let mut counts = BTreeMap::<(u8, u8, usize), usize>::new();
    let mut widths = BTreeMap::<u8, usize>::new();
    let mut forms = BTreeMap::<u8, usize>::new();
    let mut shifts = BTreeMap::<u8, usize>::new();
    let mut offset = 0;
    let mut decoded = [0u32; 128];
    for _ in 0..values.len() / 128 {
        *shifts.entry(wire[offset]).or_default() += 1;
        offset += 1;
        let block = &wire[offset..];
        let form = block[0] >> 6;
        let width = block[0] & 63;
        *widths.entry(width).or_default() += 1;
        *forms.entry(form).or_default() += 1;
        if form == 2 {
            let e = block[1];
            let k = block[2..18].iter().map(|b| b.count_ones() as usize).sum();
            *counts.entry((width, e, k)).or_default() += 1;
        }
        offset += vp4::decode_block(block, Layout::Vertical128, &mut decoded).unwrap();
    }
    assert_eq!(offset, size);
    println!("widths={widths:?}\nforms={forms:?}\nshifts={shifts:?}\nbitmap(b,e,k)={counts:?}");
}
