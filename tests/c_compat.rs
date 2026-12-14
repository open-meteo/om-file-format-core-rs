//! Frozen C output, independent of the Rust encoder under test.
use om_file_format_core::codec::{fpx, integer, packing, vp4, Error, Layout, Result, Word};
use std::fmt::Debug;

struct Case<'a> {
    id: &'a str,
    operation: &'a str,
    bits: u8,
    layout: Layout,
    transform: vp4::Transform,
    width: u8,
    count: usize,
    start: u64,
    c_roundtrip: bool,
    input: Vec<u8>,
    wire: Vec<u8>,
    padding: Vec<(usize, u8)>,
}

fn hex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    assert_eq!(text.len() % 2, 0);
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn cases() -> Vec<Case<'static>> {
    include_str!("data/c-compat.txt")
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let f: Vec<_> = line.split('|').collect();
            assert_eq!(f.len(), 12);
            Case {
                id: f[0],
                operation: f[1],
                bits: f[2].parse().unwrap(),
                layout: match f[3] {
                    "horizontal" | "single-value" => Layout::Horizontal,
                    "vertical128" | "vertical128-horizontal-tail" => Layout::Vertical128,
                    other => panic!("unknown layout {other}"),
                },
                transform: match f[4] {
                    "none" | "Plain" | "xor-reverse" => vp4::Transform::Plain,
                    "Delta" => vp4::Transform::Delta,
                    "Delta1" => vp4::Transform::Delta1,
                    "Zigzag" => vp4::Transform::Zigzag,
                    other => panic!("unknown transform {other}"),
                },
                width: f[5].parse().unwrap(),
                count: f[6].parse().unwrap(),
                start: f[7].parse().unwrap(),
                c_roundtrip: match f[8] {
                    "0" => false,
                    "1" => true,
                    other => panic!("unknown C status {other}"),
                },
                input: hex(f[9]),
                wire: hex(f[10]),
                padding: if f[11] == "-" {
                    Vec::new()
                } else {
                    f[11]
                        .split(',')
                        .map(|entry| {
                            let (offset, mask) = entry.split_once(':').unwrap();
                            (
                                offset.parse().unwrap(),
                                u8::from_str_radix(mask, 16).unwrap(),
                            )
                        })
                        .collect()
                },
            }
        })
        .collect()
}

trait TestWord: Word + Debug {
    fn encode_fpx(_: &[Self], _: Self, _: &mut [u8]) -> Result<usize> {
        panic!("FPX requires u32 or u64")
    }
    fn decode_fpx(_: &[u8], _: Self, _: &mut [Self]) -> Result<usize> {
        panic!("FPX requires u32 or u64")
    }
}
impl TestWord for u8 {}
impl TestWord for u16 {}
macro_rules! floating {
    ($ty:ty, $encode:ident, $decode:ident) => {
        impl TestWord for $ty {
            fn encode_fpx(input: &[Self], start: Self, out: &mut [u8]) -> Result<usize> {
                fpx::$encode(input, start, out)
            }
            fn decode_fpx(input: &[u8], start: Self, out: &mut [Self]) -> Result<usize> {
                fpx::$decode(input, start, out)
            }
        }
    };
}
floating!(u32, encode32, decode32);
floating!(u64, encode64, decode64);

fn encode<T: TestWord>(c: &Case<'_>, values: &[T], output: &mut [u8]) -> Result<usize> {
    match c.operation {
        "pack" => packing::pack(values, c.width, c.layout, output),
        "initial" => integer::encode_initial(values[0], output),
        "vbyte" => integer::encode_vbyte(values[0], output),
        "vp4_encode" => vp4::encode(values, c.layout, c.transform, output),
        "fpx_encode" => T::encode_fpx(values, T::from_u64(c.start), output),
        other => panic!("unknown operation {other}"),
    }
}

fn decode<T: TestWord>(c: &Case<'_>, input: &[u8], output: &mut [T]) -> Result<usize> {
    match c.operation {
        "pack" => packing::unpack(input, c.width, c.layout, output),
        "initial" | "vbyte" => {
            let (value, used) = if c.operation == "initial" {
                integer::decode_initial(input)?
            } else {
                integer::decode_vbyte(input)?
            };
            output[0] = value;
            Ok(used)
        }
        "vp4_encode" => vp4::decode(input, c.layout, c.transform, output),
        "fpx_encode" => T::decode_fpx(input, T::from_u64(c.start), output),
        other => panic!("unknown operation {other}"),
    }
}

fn check<T: TestWord>(c: &Case<'_>) {
    assert_eq!(c.input.len(), c.count * usize::from(T::BITS / 8));
    let values: Vec<T> = c
        .input
        .chunks_exact(usize::from(T::BITS / 8))
        .map(|bytes| {
            let mut word = [0; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            T::from_u64(u64::from_le_bytes(word))
        })
        .collect();
    let sentinel = T::from_u64(0xa5);
    let mut output = vec![sentinel; c.count + 2];
    // This decoder input ends at its allocation boundary and is unaligned.
    let mut input = vec![0xa5];
    input.extend_from_slice(&c.wire);
    let input = input.into_boxed_slice();
    assert_eq!(
        decode(c, &input[1..], &mut output[1..c.count + 1]),
        Ok(c.wire.len()),
        "{}: C stream decode (C self-roundtrip={})",
        c.id,
        c.c_roundtrip
    );
    assert_eq!(&output[1..c.count + 1], values, "{}: C values", c.id);
    assert_eq!((output[0], output[c.count + 1]), (sentinel, sentinel));

    // Compare against frozen C bytes, not against another Rust encoder.
    let mut canonical = c.wire.clone();
    for &(offset, mask) in &c.padding {
        assert_ne!(mask, 0);
        canonical[offset] &= !mask;
    }
    let mut encoded = vec![0xa5; canonical.len() + 2];
    assert_eq!(
        encode(c, &values, &mut encoded[1..canonical.len() + 1]),
        Ok(canonical.len()),
        "{}: encoder length",
        c.id
    );
    assert_eq!(
        &encoded[1..canonical.len() + 1],
        canonical,
        "{}: defined bytes and zero padding",
        c.id
    );
    assert_eq!((encoded[0], encoded[canonical.len() + 1]), (0xa5, 0xa5));

    output.fill(sentinel);
    // Legal caller padding must not become mandatory stream consumption.
    assert_eq!(
        decode(c, &encoded[1..], &mut output[1..c.count + 1]),
        Ok(c.wire.len()),
        "{}: Rust roundtrip",
        c.id
    );
    assert_eq!(&output[1..c.count + 1], values, "{}: Rust values", c.id);
    assert_eq!((output[0], output[c.count + 1]), (sentinel, sentinel));
    for prefix in 0..c.wire.len() {
        let truncated = c.wire[..prefix].to_vec().into_boxed_slice();
        assert!(
            decode(c, &truncated, &mut output[1..c.count + 1]).is_err(),
            "{}: accepted truncated prefix {prefix}",
            c.id
        );
        assert_eq!((output[0], output[c.count + 1]), (sentinel, sentinel));
    }
    if !canonical.is_empty() {
        let mut short = vec![0xa5; canonical.len() + 1];
        assert_eq!(
            encode(c, &values, &mut short[1..canonical.len()]),
            Err(Error::InsufficientOutput),
            "{}: short encoder buffer",
            c.id
        );
        assert_eq!((short[0], short[canonical.len()]), (0xa5, 0xa5));
    }
}

#[test]
fn frozen_c_compatibility() {
    let cases = cases();
    assert_eq!(cases.len(), 274, "review coverage when changing the corpus");
    assert!(cases.iter().all(|c| c.c_roundtrip));
    assert!(cases
        .iter()
        .any(|c| c.padding.iter().any(|&(i, mask)| c.wire[i] & mask != 0)));
    for c in cases {
        match c.bits {
            8 => check::<u8>(&c),
            16 => check::<u16>(&c),
            32 => check::<u32>(&c),
            64 => check::<u64>(&c),
            other => panic!("unsupported word width {other}"),
        }
    }
}

#[test]
fn bounded_abi_decodes_exact_streams_and_rejects_truncation() {
    use om_file_format_core::{om_fpx_decode, om_pfor_decode};
    for c in cases() {
        let fp = c.operation == "fpx_encode";
        if !fp
            && !(c.operation == "vp4_encode"
                && matches!(c.transform, vp4::Transform::Delta | vp4::Transform::Zigzag)
                && (c.layout == Layout::Vertical128) == matches!(c.bits, 16 | 32))
        {
            continue;
        }
        if c.start != 0 {
            continue;
        }
        let width = u32::from(c.bits);
        for skew in [0, 1] {
            let mut out = vec![0x5au8; skew + c.input.len() + 1];
            for len in 0..=c.wire.len() {
                let input = &c.wire[..len];
                let dst = out[skew..].as_mut_ptr().cast();
                // SAFETY: the slice and separate output cover the advertised spans.
                let used = unsafe {
                    if fp {
                        om_fpx_decode(input.as_ptr().cast(), len, c.count, dst, width)
                    } else {
                        om_pfor_decode(
                            input.as_ptr().cast(),
                            len,
                            c.count,
                            dst,
                            width,
                            c.transform == vp4::Transform::Zigzag,
                        )
                    }
                };
                if len == c.wire.len() {
                    assert_eq!(used, len, "{}", c.id);
                    assert_eq!(&out[skew..skew + c.input.len()], c.input, "{}", c.id);
                } else {
                    assert_eq!(used, usize::MAX, "{}", c.id);
                }
                assert_eq!(out.last(), Some(&0x5a));
                if skew == 1 {
                    assert_eq!(out[0], 0x5a);
                }
            }
        }
    }
}
