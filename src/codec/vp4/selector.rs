//! Choose the VP4 representation and base width. The variable-byte cost
//! is deliberately a heuristic. Exact byte lengths would change the wire.
use super::{bits, bytes, Word};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Mode {
    Plain,
    Equal,
    Bitmap(u8),
    Vbyte,
}

// Keep the narrow histogram and its score visible to the block encoder.
#[inline(always)]
pub(super) fn select<T: Word>(values: &[T]) -> (Mode, u8) {
    if matches!(T::BITS, 16 | 32) {
        let combined = values.iter().fold(0, |acc, v| acc | v.to_u64());
        let equal = combined != 0 && values.iter().all(|v| *v == values[0]);
        return select_known(
            values,
            crate::codec::rows::source::Summary {
                combined: combined as u32,
                equal,
            },
        );
    }
    select_general(values)
}

/// The summary covers all live residuals and excludes padding.
#[inline(always)]
pub(super) fn select_known<T: Word>(
    values: &[T],
    summary: crate::codec::rows::source::Summary,
) -> (Mode, u8) {
    let combined = u64::from(summary.combined);
    if combined == 0 {
        return (Mode::Plain, 0);
    }
    if summary.equal {
        return (Mode::Equal, bits(combined));
    }
    if values.len() != 128 {
        return select_general(values);
    }
    // For a wide block, even three maximal exceptions cost at most
    // 2 + 3 * 5 = 17 at width zero. Any positive base needs 16 low
    // bytes plus headers, and a bitmap alone costs 18 with headers.
    if T::BITS == 16 && cfg!(target_arch = "aarch64") && combined >= 32 {
        let nonzero: u16 = values.iter().map(|x| u16::from(x.to_u64() != 0)).sum();
        if nonzero <= 3 {
            return (Mode::Vbyte, 0);
        }
    }
    if combined < 32 {
        return select_small::<T, 5>(values, bits(combined));
    }
    if T::BITS == 16 && combined < 256 {
        return select_small::<T, 8>(values, bits(combined));
    }
    select_general(values)
}

// Count suffixes directly so independent comparisons can be vectorized.
// The caller has already established that each residual fits in B bits.
#[inline(always)]
fn select_small<T: Word, const B: usize>(values: &[T], largest: u8) -> (Mode, u8) {
    let mut counts = [0u16; B];
    for &value in values {
        let x = value.to_u64() as u16;
        for (bit, count) in counts.iter_mut().enumerate() {
            *count += u16::from(x >= 1 << bit);
        }
    }
    let mut histogram = [0u8; 90];
    for (bin, count) in histogram[1..].iter_mut().zip(counts) {
        *bin = count as u8;
    }
    score(values, largest, &histogram)
}

#[inline(always)]
fn select_general<T: Word>(values: &[T]) -> (Mode, u8) {
    // A block has at most 128 values, so every bin and suffix fits in u8.
    // Extra zero bins allow fixed threshold lookups through b + 26.
    let mut histogram = [0u8; 90];
    let mut combined = 0;
    if values.len() == 128 && T::BITS == 16 {
        combined = count_lanes::<T, 17>(values, &mut histogram);
    } else if cfg!(target_arch = "aarch64") && values.len() == 128 && T::BITS >= 32 {
        combined = if T::BITS == 32 {
            count_lanes::<T, 33>(values, &mut histogram)
        } else {
            count_lanes::<T, 65>(values, &mut histogram)
        };
    } else {
        for &v in values {
            let value = v.to_u64();
            combined |= value;
            histogram[usize::from(bits(value))] += 1;
        }
    }
    let largest = bits(combined);
    for b in (1..usize::from(largest)).rev() {
        histogram[b] += histogram[b + 1];
    }
    score(values, largest, &histogram)
}

// Four independent histograms break the dependency on the previous
// bin update for repeated widths. Each lane sees at most 32 words.
#[inline(always)]
fn count_lanes<T: Word, const N: usize>(values: &[T], histogram: &mut [u8; 90]) -> u64 {
    let mut lanes = [[0u8; N]; 4];
    let mut combined = 0;
    for group in values.as_chunks::<4>().0 {
        for i in 0..4 {
            let value = group[i].to_u64();
            combined |= value;
            lanes[i][bits(value) as usize] += 1;
        }
    }
    for lane in lanes {
        for (bin, count) in histogram.iter_mut().zip(lane) {
            *bin += count;
        }
    }
    combined
}

// histogram[k] counts words with at least k significant bits, for k >= 1.
#[inline(always)]
fn score<T: Word>(values: &[T], largest: u8, histogram: &[u8; 90]) -> (Mode, u8) {
    if !matches!(T::BITS, 16 | 32) && largest != 0 && values.iter().all(|v| *v == values[0]) {
        return (Mode::Equal, if largest == 63 { 64 } else { largest });
    }
    let n = values.len();
    let mut best = 1 + bytes(n, largest);
    let mut mode = Mode::Plain;
    let mut width = largest;
    for b in (0..largest).rev() {
        let count = usize::from(histogram[usize::from(b + 1)]);
        let bitmap = 2 + n.div_ceil(8) + bytes(count, largest - b) + bytes(n, b);
        if bitmap < best {
            best = bitmap;
            mode = Mode::Bitmap(largest - b);
            width = b;
        }
        if T::BITS != 8 {
            let base = usize::from(b);
            let score = 2
                + bytes(n, b)
                + 2 * count
                + usize::from(histogram[base + 8])
                + 2 * usize::from(histogram[base + 16])
                + 3 * usize::from(histogram[base + 20])
                + 4 * usize::from(histogram[base + 26]);
            if score < best {
                best = score;
                mode = Mode::Vbyte;
                width = b;
            }
        }
    }
    if width == 63 {
        (Mode::Plain, 64)
    } else {
        (mode, width)
    }
}
