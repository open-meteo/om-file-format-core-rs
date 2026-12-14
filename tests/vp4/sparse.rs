use super::*;

fn residuals(positions: &[u8], upper: &[u32]) -> [u32; 128] {
    let mut values = std::array::from_fn(|i| (i % 4) as u32);
    for (&position, &high) in positions.iter().zip(upper) {
        values[usize::from(position)] |= high << 2;
    }
    values
}

fn append_zigzag(expected: &mut Vec<u32>, residual: u32) {
    let difference = i64::from(residual >> 1) ^ -i64::from(residual & 1);
    expected.push((i64::from(*expected.last().unwrap()) + difference) as u32);
}

#[test]
fn u32_sparse_width2_fusion_covers_positions_highs_and_all_prefixes() {
    let patterns = [
        vec![0],
        vec![127],
        vec![0, 1, 2, 3],
        vec![3, 4],
        vec![0, 63, 64, 127],
        (0..128).collect(),
    ];
    for positions in patterns {
        let upper: Vec<u32> = positions
            .iter()
            .enumerate()
            .map(|(i, _)| [1, 176, 177, 16_560, 16_561, 540_848, 540_849, (1 << 30) - 1][i % 8])
            .collect();
        let residuals = residuals(&positions, &upper);
        for escape in [false, true] {
            let block = sparse_width2_wire(&positions, &upper, escape);
            for initial in [u32::MAX - 3, 1 << 31] {
                let mut wire = vec![0; 9];
                let len = integer::encode_initial(initial, &mut wire).unwrap();
                wire.truncate(len);
                wire.extend_from_slice(&block);
                wire.extend_from_slice(&block);
                // A short plain horizontal tail checks the final fused carry.
                wire.extend_from_slice(&[2, 0b11_01_00]);
                let mut expected = vec![initial];
                for residual in residuals.iter().chain(&residuals).copied().chain([0, 1, 3]) {
                    append_zigzag(&mut expected, residual);
                }
                check_stream_prefixes(&wire, &expected, Layout::Vertical128, Transform::Zigzag);
            }
        }
    }
}

fn sparse_width2_wire(positions: &[u8], upper: &[u32], escape: bool) -> Vec<u8> {
    assert_eq!(positions.len(), upper.len());
    let low: Vec<u32> = (0..128).map(|i| i % 4).collect();
    let mut block = vec![0; 34];
    block[0] = 0x42;
    block[1] = positions.len() as u8;
    packing::pack(&low, 2, Layout::Vertical128, &mut block[2..]).unwrap();
    if escape {
        block.push(0xff);
        for high in upper {
            block.extend_from_slice(&high.to_le_bytes());
        }
    } else {
        for &high in upper {
            let mut encoded = [0; 9];
            let len = integer::encode_vbyte(high, &mut encoded).unwrap();
            block.extend_from_slice(&encoded[..len]);
        }
    }
    block.extend_from_slice(positions);
    block
}

#[test]
fn u32_sparse_width2_scratch_reuse_tracks_changing_exception_prefixes() {
    let mut wire = vec![0];
    let mut expected = vec![0u32];
    let cases = [
        ((0..128).collect::<Vec<u8>>(), vec![17u32; 128], true),
        (vec![127], vec![1], false),
        (vec![0, 3, 64], vec![16561, 2, (1 << 30) - 1], true),
        (vec![1, 2, 126, 127], vec![3, 177, 1, 4], false),
    ];
    for (positions, high, escape) in cases {
        wire.extend_from_slice(&sparse_width2_wire(&positions, &high, escape));
        for residual in residuals(&positions, &high) {
            append_zigzag(&mut expected, residual);
        }
    }
    wire.extend_from_slice(&[2, 0b11_01_00]);
    for difference in [0i64, -1, -2] {
        expected.push((i64::from(*expected.last().unwrap()) + difference) as u32);
    }
    check_stream_prefixes(&wire, &expected, Layout::Vertical128, Transform::Zigzag);
}

#[test]
fn u32_sparse_width2_rejects_invalid_metadata_before_output_mutation() {
    let mut invalid = vec![vec![0x42, 0], vec![0x42, 129]];
    for escape in [false, true] {
        invalid.extend([
            sparse_width2_wire(&[0], &[0], escape),
            sparse_width2_wire(&[0], &[1 << 30], escape),
            sparse_width2_wire(&[3, 3], &[1, 2], escape),
            sparse_width2_wire(&[4, 3], &[1, 2], escape),
            sparse_width2_wire(&[128], &[1], escape),
        ]);
    }
    for block in invalid {
        let mut raw = [0xcafe_beefu32; 128];
        assert_eq!(
            vp4::decode_block(&block, Layout::Vertical128, &mut raw),
            Err(Error::InvalidEncoding)
        );
        assert_eq!(raw, [0xcafe_beef; 128]);
        let mut wire = vec![0]; // Initial value zero.
        wire.extend_from_slice(&block);
        let mut output = [0xcafe_beefu32; 131];
        assert_eq!(
            vp4::decode(
                &wire,
                Layout::Vertical128,
                Transform::Zigzag,
                &mut output[1..130],
            ),
            Err(Error::InvalidEncoding)
        );
        assert_eq!(output[1], 0);
        assert_eq!(output[0], 0xcafe_beef);
        assert_eq!(output[2..], [0xcafe_beef; 129]);
    }
}
