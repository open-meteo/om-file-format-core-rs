use super::*;

fn check_rows<T: Word>(cpu: impl Simd<T>, input: &[T], start: T, shift: u8, expected: &[T]) {
    let mut scratch = [T::from_u64(u64::MAX); 128];
    let (actual, summary) = transform32(cpu, input, start, &mut scratch);
    assert_eq!(actual, shift);
    assert!(scratch[..input.len()] == *expected);
    assert_eq!(
        summary.combined,
        expected.iter().fold(0, |all, w| all | w.to_u64() as u32)
    );
    if let Some(first) = expected.first() {
        assert_eq!(summary.equal, expected.iter().all(|word| word == first));
    }
}

fn check_transform<T: Word>() {
    let mut seed = 0x9e3779b97f4a7c15u64;
    let sentinel = T::from_u64(0xa5a5a5a5a5a5a5a5);
    for start in [0, 0x7ff812347fc01234, u64::MAX] {
        let start = T::from_u64(start);
        for shift in 0..=u32::from(T::BITS) {
            for count in 0..=128 {
                let mut previous = start.to_u64();
                let mut values = vec![sentinel];
                let mut expected = vec![sentinel; count + 2];
                for word in &mut expected[1..=count] {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let difference = if shift == u32::from(T::BITS) {
                        0
                    } else {
                        (T::from_u64(seed).to_u64() | (1 << (T::BITS - 1))) >> shift
                    };
                    previous ^= difference;
                    values.push(T::from_u64(previous));
                    // Reverse only the meaningful bits of the generated XOR.
                    let bits = u32::from(T::BITS) - shift;
                    *word = T::from_u64(
                        difference
                            .reverse_bits()
                            .checked_shr(64 - bits)
                            .unwrap_or(0),
                    );
                }
                let input = &values[1..];
                let expected_shift = if count == 0 { T::BITS } else { shift as u8 };
                let mut actual = vec![sentinel; count + 2];
                assert_eq!(
                    transform_scalar(input, start, &mut actual[1..=count]),
                    expected_shift
                );
                assert!(actual == expected, "count={count} shift={shift}");
                if T::BITS == 32 {
                    check_rows(
                        crate::codec::rows::baseline::<T, 4>(),
                        input,
                        start,
                        expected_shift,
                        &expected[1..=count],
                    );
                }
                #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
                if let Some(avx2) = crate::codec::backend::Avx2::detect() {
                    if T::BITS == 32 {
                        check_rows(avx2, input, start, expected_shift, &expected[1..=count]);
                    } else {
                        actual.fill(sentinel);
                        assert_eq!(
                            avx2.transform_fpx64(input, start, &mut actual[1..=count]),
                            expected_shift
                        );
                        assert!(actual == expected, "count={count} shift={shift}");
                    }
                }
            }
        }
    }
}

#[test]
fn transform_at_every_tail_and_shift() {
    check_transform::<u32>();
    check_transform::<u64>();
}

fn matches_scalar<T: Word>(selected: impl Fn(&[T], u8, T, &mut [T]) -> Result<T>) {
    let mut seed = 0x9e3779b97f4a7c15u64;
    let words: Vec<T> = (0..130)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            T::from_u64(seed)
        })
        .collect();
    for count in 0..=128 {
        for shift in 0..=T::BITS {
            let start = T::from_u64(0xfff123456789abcd);
            let sentinel = T::from_u64(0x5a5a5a5a5a5a5a5a);
            let mut scalar = vec![sentinel; count + 2];
            let mut actual = scalar.clone();
            // Offset both slices by one element to include unaligned loads
            // and stores; exact input lengths forbid hidden tail padding.
            let input = &words[1..count + 1];
            let expected_state =
                reconstruct_scalar(input, shift, start, &mut scalar[1..count + 1]).unwrap();
            let state = selected(input, shift, start, &mut actual[1..count + 1]).unwrap();
            assert_eq!(state.to_u64(), expected_state.to_u64());
            assert!(actual == scalar, "count={count} shift={shift}");
        }
    }
}

#[test]
fn dispatched_reconstruction_matches_scalar32() {
    matches_scalar::<u32>(reconstruct::<u32>);
}

#[test]
fn dispatched_reconstruction_matches_scalar64() {
    matches_scalar::<u64>(reconstruct::<u64>);
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[test]
fn ssse3_reconstruction_matches_scalar() {
    if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
        matches_scalar::<u32>(move |words, shift, start, output| {
            ssse3.reconstruct_fpx::<u32>(words, shift, start, output)
        });
        matches_scalar::<u64>(move |words, shift, start, output| {
            ssse3.reconstruct_fpx::<u64>(words, shift, start, output)
        });
    }
}
fn check_byte_spans<T: Word>(
    words: &[T],
    start: T,
    skew: usize,
    selected: impl Fn(&[u8], u8, T, &mut [T]) -> T,
) {
    let mut bytes = vec![0xa5; skew];
    for word in words {
        bytes.extend_from_slice(&word.to_u64().to_le_bytes()[..size_of::<T>()]);
    }
    let bytes = bytes.into_boxed_slice();
    for shift in 0..=T::BITS {
        let mut expected = vec![T::from_u64(99); words.len() + 2];
        let mut actual = expected.clone();
        let last = reconstruct_scalar(words, shift, start, &mut expected[1..=words.len()]).unwrap();
        let result = selected(&bytes[skew..], shift, start, &mut actual[1..=words.len()]);
        assert!(
            result == last && actual == expected,
            "count={} shift={shift} skew={skew}",
            words.len()
        );
    }
}

fn byte_backend_matches_scalar<T: Word>(selected: impl Fn(&[u8], u8, T, &mut [T]) -> T) {
    let words: Vec<T> = (0..128u64)
        .map(|i| T::from_u64(i.wrapping_mul(0x9e3779b97f4a7c15)))
        .collect();
    for count in 0..=128 {
        check_byte_spans(&words[..count], T::from_u64(42), 1, &selected);
    }
}

#[test]
fn portable_byte_reconstruction_matches_scalar() {
    byte_backend_matches_scalar::<u32>(reconstruct_bytes_scalar::<u32>);
    byte_backend_matches_scalar::<u64>(reconstruct_bytes_scalar::<u64>);
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[test]
fn byte_backends_match_scalar_at_every_tail_and_shift() {
    if let Some(ssse3) = crate::codec::backend::Ssse3::detect() {
        byte_backend_matches_scalar::<u32>(move |words, shift, start, output| {
            ssse3.reconstruct_fpx_bytes::<u32>(words, shift, start, output)
        });
        byte_backend_matches_scalar::<u64>(move |words, shift, start, output| {
            ssse3.reconstruct_fpx_bytes::<u64>(words, shift, start, output)
        });
    }
    if let Some(avx2) = crate::codec::backend::Avx2::detect() {
        byte_backend_matches_scalar::<u32>(move |words, shift, start, output| {
            avx2.reconstruct_fpx_bytes::<u32>(words, shift, start, output)
        });
        byte_backend_matches_scalar::<u64>(move |words, shift, start, output| {
            avx2.reconstruct_fpx_bytes::<u64>(words, shift, start, output)
        });
    }
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[test]
fn wasm_words_and_bytes_at_every_shift_tail_and_alignment() {
    fn check<T: Word>(start: T, word: impl Fn(usize) -> T) {
        let words: [T; 128] = std::array::from_fn(word);
        for count in 0..=128 {
            let input = &words[..count];
            for shift in 0..=T::BITS {
                let mut expected = [T::from_u64(0xcafe); 130];
                let mut actual = expected;
                let reference = reconstruct_scalar(input, shift, start, &mut expected[1..=count]);
                assert!(
                    arch::wasm::reconstruct(input, shift, start, &mut actual[1..=count])
                        == reference
                );
                assert!(actual == expected);
            }
            for skew in 0..16 {
                check_byte_spans(input, start, skew, arch::wasm::reconstruct_bytes);
            }
        }
    }
    check(0x87654321, |i| {
        (i as u32).wrapping_mul(0x9e3779b9).rotate_left(i as u32)
    });
    check(0x8765432112345678, |i| {
        (i as u64).wrapping_mul(0x9e3779b97f4a7c15)
    });
}
