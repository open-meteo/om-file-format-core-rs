#![no_main]

use libfuzzer_sys::fuzz_target;
use om_file_format_core::{
    array::{IoLimits, ReadPlan, Scratch, WritePlan},
    codec::{fpx, packing, vp4, Layout, Word},
    format::{FileRange, VariableRecord, VariableView},
    OmCompression_t::COMPRESSION_PFOR_DELTA2D,
};

fn check<T: Word>(bytes: &[u8], n: usize, flags: u8, width: u8) {
    use vp4::Transform::*;
    let layout = if flags & 4 == 0 {
        Layout::Horizontal
    } else {
        Layout::Vertical128
    };
    let transform = [Plain, Delta, Delta1, Zigzag][flags as usize & 3];
    let mut out = vec![T::default(); n];
    for used in [
        packing::unpack(bytes, width, layout, &mut out),
        vp4::decode_block(bytes, layout, &mut out),
        vp4::decode(bytes, layout, transform, &mut out),
    ]
    .into_iter()
    .flatten()
    {
        assert!(used <= bytes.len());
    }
}

// Reach the index and payload parsers even when arbitrary bytes do not
// describe a valid header. Bound every allocation independently of file data.
fn check_read(flags: u8, count: u8, width: u8, bytes: &[u8]) {
    let columns = 1 + u64::from(count % 129);
    let writer = WritePlan::new::<u16>(
        vec![1, columns],
        vec![1, 1],
        COMPRESSION_PFOR_DELTA2D,
        1.,
        0.,
    )
    .unwrap();
    let entries: Vec<_> = (0..=columns).collect();
    let lut = writer.lut(&entries).unwrap();
    let mut index = vec![0; lut.encoded_len()];
    lut.encode(&mut index).unwrap();
    if let Some((&at, rest)) = bytes.split_first() {
        let offset = at as usize % index.len();
        let n = rest.len().min(index.len() - offset);
        index[offset..offset + n].copy_from_slice(&rest[..n]);
    }
    let metadata = VariableRecord {
        name: b"x",
        children: &[],
        value: writer.metadata(FileRange::new(0, index.len() as u64)),
    };
    let mut record = [0; 80];
    let len = metadata.encode(&mut record).unwrap();
    let start = u64::from(width) % columns;
    let limits = IoLimits {
        max: u64::from(flags),
        merge: u64::from(width),
    };
    let plan = ReadPlan::new(
        VariableView::parse(&record[..len]).unwrap(),
        &[0..1, start..columns],
        &[0, 1],
        &[1, columns - start + 2],
        limits,
    )
    .unwrap();
    let mut scratch = Scratch::new(plan.buffer_size()).unwrap();
    let mut output = vec![u16::MAX; plan.output_len()];
    for read in plan.index_reads() {
        let r = read.bytes();
        for batch in read
            .batches(&index[r.start as usize..r.end as usize])
            .unwrap()
        {
            let Ok(batch) = batch else { return };
            let r = batch.bytes();
            if r.end > bytes.len() as u64 {
                return;
            }
            let result = batch.decode(
                &bytes[r.start as usize..r.end as usize],
                &mut output,
                &mut scratch,
            );
            assert_eq!(output[0], u16::MAX);
            assert_eq!(output[output.len() - 1], u16::MAX);
            if result.is_err() {
                return;
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let _ = VariableView::parse(data);
    let &[flags, count, width, ref bytes @ ..] = data else {
        return;
    };
    if flags & 8 == 0 {
        check_read(flags, count, width, bytes);
    }
    let n = count as usize;
    match flags >> 5 {
        0 => check::<u8>(bytes, n, flags, width),
        1 => check::<u16>(bytes, n, flags, width),
        2 => check::<u32>(bytes, n, flags, width),
        3 => check::<u64>(bytes, n, flags, width),
        4 | 5 => {
            if let Ok(used) = fpx::decode32(bytes, 42, &mut vec![0; n]) {
                assert!(used <= bytes.len());
            }
        }
        _ => {
            if let Ok(used) = fpx::decode64(bytes, 42, &mut vec![0; n]) {
                assert!(used <= bytes.len());
            }
        }
    }
});
