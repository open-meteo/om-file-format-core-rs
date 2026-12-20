use super::*;
use crate::array::Scratch;

#[test]
fn quantized_rows_use_matching_types_and_initialize_output() {
    use core::mem::MaybeUninit;
    use OmCompression_t::*;
    use OmDataType_t::*;
    let axis = |n| {
        [crate::array::Axis {
            dimension: n,
            chunk: n,
            count: n,
            cube_dimension: n,
            offset: 0,
            cube_offset: 0,
        }]
    };
    let axes = axis(4);
    let region = crate::array::Region::read(&axes[..], 0, false);
    let source = [0.0f32, 9.0, 99.0, f32::NAN];
    for compression in [
        COMPRESSION_PFOR_DELTA2D_INT16,
        COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC,
        COMPRESSION_PFOR_DELTA2D,
    ] {
        let encoding = Encoding::new(DATA_TYPE_FLOAT_ARRAY, compression).unwrap();
        let mut storage = Scratch::new(16).unwrap();
        let scratch = storage.as_mut_slice();
        let mut output = [MaybeUninit::<f32>::uninit(); 4];
        // SAFETY: four f32 elements, aligned scratch for four i16 or i32
        // words and a separate output initialized by decode_runs.
        let actual = unsafe {
            encoding.encode_runs(
                &region,
                2.,
                3.,
                source.as_ptr().cast(),
                scratch.as_mut_ptr().cast(),
            );
            encoding.decode_runs(
                &region,
                2.,
                3.,
                scratch.as_ptr().cast(),
                output.as_mut_ptr().cast(),
            );
            output.map(|v| v.assume_init())
        };
        if compression == COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC {
            assert_eq!(
                scratch[..8],
                [0i16, 2, 4, i16::MAX].map(i16::to_ne_bytes).as_flattened()[..]
            );
            // powf is platform-dependent. Miri also perturbs its last bits.
            for (&got, &input) in actual[..3].iter().zip(&source) {
                assert!((got - input).abs() <= 8. * f32::EPSILON * (input + 1.));
            }
        } else {
            if compression == COMPRESSION_PFOR_DELTA2D_INT16 {
                assert_eq!(
                    scratch[..8],
                    [6i16, 24, 204, i16::MAX]
                        .map(i16::to_ne_bytes)
                        .as_flattened()[..]
                );
            } else {
                assert_eq!(
                    scratch,
                    [6i32, 24, 204, i32::MAX]
                        .map(i32::to_ne_bytes)
                        .as_flattened()
                );
            }
            assert_eq!(actual[..3], source[..3]);
        }
        assert!(actual[3].is_nan());
    }
    let encoding = Encoding::new(DATA_TYPE_DOUBLE_ARRAY, COMPRESSION_PFOR_DELTA2D).unwrap();
    let axes = axis(3);
    let region = crate::array::Region::read(&axes[..], 0, false);
    let source = [0.5f64, -4294967296.0, f64::NAN];
    let mut scratch = [0i64; 3];
    let mut output = [MaybeUninit::<f64>::uninit(); 3];
    // SAFETY: all spans have three aligned, disjoint eight-byte elements.
    let actual = unsafe {
        encoding.encode_runs(
            &region,
            2.,
            3.,
            source.as_ptr().cast(),
            scratch.as_mut_ptr().cast(),
        );
        encoding.decode_runs(
            &region,
            2.,
            3.,
            scratch.as_ptr().cast(),
            output.as_mut_ptr().cast(),
        );
        output.map(|v| v.assume_init())
    };
    assert_eq!(scratch, [7, -8589934586, i64::MAX]);
    assert_eq!(actual[..2], source[..2]);
    assert!(actual[2].is_nan());
}
