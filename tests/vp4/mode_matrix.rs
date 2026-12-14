//! Legal decoder representations constructed explicitly, independently of the
//! encoder's size/representation selection. Packing is separately checked against
//! mathematical wire coordinates in primitives.rs.
use om_file_format_core::codec::{fpx, packing, vp4, Layout, Word};

fn check<T: Word + std::fmt::Debug>(wire: &[u8], layout: Layout, expected: &[T]) {
    let mut guarded = vec![T::from_u64(0xa5); expected.len() + 2];
    assert_eq!(
        vp4::decode_block(wire, layout, &mut guarded[1..expected.len() + 1]),
        Ok(wire.len())
    );
    assert_eq!(&guarded[1..expected.len() + 1], expected);
    assert_eq!(guarded[0], T::from_u64(0xa5));
    assert_eq!(guarded[expected.len() + 1], T::from_u64(0xa5));
    if !wire.is_empty() {
        assert!(vp4::decode_block(
            &wire[..wire.len() - 1],
            layout,
            &mut guarded[1..expected.len() + 1]
        )
        .is_err());
    }
    if T::BITS >= 32 && (expected.len() < 128 || layout == Layout::Vertical128) {
        for shift in [0, T::BITS - 1, T::BITS] {
            let mut stream = vec![shift];
            stream.extend_from_slice(wire);
            let mut previous = 0xa55au64;
            let values: Vec<_> = expected
                .iter()
                .map(|word| {
                    let difference = if shift == T::BITS {
                        0
                    } else {
                        (word.to_u64().reverse_bits() >> (64 - T::BITS)) >> shift
                    };
                    previous ^= difference;
                    previous
                })
                .collect();
            if T::BITS == 32 {
                let mut decoded = vec![0u32; expected.len()];
                assert_eq!(
                    fpx::decode32(&stream, 0xa55a, &mut decoded),
                    Ok(stream.len())
                );
                assert_eq!(
                    decoded.iter().map(|&v| u64::from(v)).collect::<Vec<_>>(),
                    values
                );
            } else {
                let mut decoded = vec![0u64; expected.len()];
                assert_eq!(
                    fpx::decode64(&stream, 0xa55a, &mut decoded),
                    Ok(stream.len())
                );
                assert_eq!(decoded, values);
            }
        }
    }
}

fn matrix<T: Word + std::fmt::Debug>() {
    for layout in [Layout::Horizontal, Layout::Vertical128] {
        if T::BITS == 8 && layout == Layout::Vertical128 {
            continue;
        }
        for count in [1usize, 127, 128] {
            let block_layout = if count == 128 {
                layout
            } else {
                Layout::Horizontal
            };
            let mut positions = vec![0, count / 2, count - 1];
            positions.dedup();
            for width in 0..=T::BITS {
                let actual_width = if T::BITS == 64 && width == 63 {
                    64
                } else {
                    width
                };
                let code = if actual_width == 64 { 63 } else { actual_width };
                let value = if width == 0 { 0 } else { 1u64 << (width - 1) };
                let expected = vec![T::from_u64(value); count];
                let mut equal = vec![0xc0 | code];
                equal.extend_from_slice(
                    &value.to_le_bytes()[..usize::from(actual_width).div_ceil(8)],
                );
                check(&equal, layout, &expected);
                let mut plain = vec![code];
                let len = packing::packed_len::<T>(count, actual_width, block_layout).unwrap();
                plain.resize(1 + len, 0);
                packing::pack(&expected, actual_width, block_layout, &mut plain[1..]).unwrap();
                check(&plain, layout, &expected);
            }
            for base in 0..T::BITS {
                for upper_width in 1..=T::BITS - base {
                    let upper = 1u64 << (upper_width - 1);
                    let mut expected = vec![T::default(); count];
                    let mut wire = vec![0x80 | base, upper_width];
                    wire.resize(2 + count.div_ceil(8), 0);
                    for &position in &positions {
                        wire[2 + position / 8] |= 1 << (position % 8);
                        expected[position] = T::from_u64(upper << base);
                    }
                    let upper_start = wire.len();
                    wire.resize(
                        upper_start + (positions.len() * upper_width as usize).div_ceil(8),
                        0,
                    );
                    for ordinal in 0..positions.len() {
                        let bit = ordinal * upper_width as usize + upper_width as usize - 1;
                        wire[upper_start + bit / 8] |= 1 << (bit % 8);
                    }
                    wire.resize(wire.len() + (count * base as usize).div_ceil(8), 0);
                    check(&wire, layout, &expected);
                }
                if T::BITS > 8 {
                    // Upper value1 is the single-byte TurboVByte representation.
                    let mut wire = vec![0x40 | base, positions.len() as u8];
                    wire.resize(2 + (count * base as usize).div_ceil(8), 0);
                    wire.extend(std::iter::repeat_n(1, positions.len()));
                    wire.extend(positions.iter().map(|&position| position as u8));
                    let mut expected = vec![T::default(); count];
                    for &position in &positions {
                        expected[position] = T::from_u64(1u64 << base);
                    }
                    check(&wire, layout, &expected);
                }
            }
        }
    }
}

#[test]
fn legal_modes_base_upper_widths_and_partial_full_boundaries() {
    matrix::<u8>();
    matrix::<u16>();
    matrix::<u32>();
    matrix::<u64>();
}
