//! Select index windows and coalesce payload requests without owning any I/O.
#![forbid(unsafe_code)]
use super::{geometry::Axes, slots::Offsets};
use crate::{OmError_t as Error, LUT_CHUNK_COUNT};
use core::ops::Range;

/// Soft byte budgets. A single chunk and its index entries may exceed them.
#[derive(Clone, Copy, Debug)]
pub struct IoLimits {
    pub max: u64,
    pub merge: u64,
}

impl Default for IoLimits {
    fn default() -> Self {
        Self {
            max: 65536,
            merge: 512,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Lut {
    pub start: u64,
    pub chunks: u64,
    // Zero selects the flat legacy LUT of relative ends.
    pub slot_len: u64,
}

impl Lut {
    pub fn new(chunks: u64, location: Option<(u64, u64)>) -> Result<Self, Error> {
        let Some((start, size)) = location else {
            return Ok(Self {
                start: crate::format::LEGACY_HEADER_SIZE as u64,
                chunks,
                slot_len: 0,
            });
        };
        let entries = chunks
            .checked_add(1)
            .ok_or(Error::ERROR_INVALID_DIMENSIONS)?;
        Ok(Self {
            start,
            chunks,
            slot_len: size / entries.div_ceil(LUT_CHUNK_COUNT),
        })
    }

    // The ABI publishes the computed slot width even on certain errors,
    // so final validation is separate from calculating it.
    pub fn validate(self, size: Option<u64>) -> Result<(), Error> {
        if let Some(size) = size {
            self.start
                .checked_add(size)
                .ok_or(Error::ERROR_INVALID_DIMENSIONS)?;
            let slots = (self.chunks + 1).div_ceil(LUT_CHUNK_COUNT);
            // The last chunk in a slot needs the first entry of the next,
            // and both padded slots must fit into a single index read.
            if self.slot_len == 0
                || !size.is_multiple_of(slots)
                || self.slot_len > isize::MAX as u64 / slots.min(2)
            {
                return Err(Error::ERROR_OUT_OF_BOUND_READ);
            }
        } else {
            self.chunks
                .checked_mul(8)
                .and_then(|n| self.start.checked_add(n))
                .ok_or(Error::ERROR_OUT_OF_BOUND_READ)?;
        }
        Ok(())
    }
}

pub(crate) struct IndexWindow {
    pub bytes: Range<u64>,
    pub chunks: Range<u64>,
    pub run: Range<u64>,
}

#[derive(Clone)]
pub(crate) struct Payload {
    pub first_len: usize,
    pub bytes: Range<u64>,
    pub chunks: Range<u64>,
}

/// Advance chunk_index by one step through the multi-dimensional chunk space.
/// Returns false when all chunks have been exhausted.
#[inline(always)]
fn next_chunk_position(axes: &(impl Axes + ?Sized), chunk_index: &mut Range<u64>) -> bool {
    let mut stride: u64 = 1;
    let mut linear_read_count: u64 = 1;
    let mut linear_read = true;
    let dims = axes.rank();

    for i in (0..dims).rev() {
        let axis = axes.axis(i);
        let n_chunks = axis.grid();
        let selected = axis.selected_chunks();
        let chunk_count = selected.end - selected.start;

        if linear_read && axis.dimension == axis.count {
            linear_read_count *= n_chunks;
        } else {
            if i == dims - 1 {
                linear_read_count = chunk_count;
            }
            linear_read = false;
        }

        // A single selected chunk on this axis always carries to the next.
        if chunk_count > 1 {
            let c0 = (chunk_index.start / stride) % n_chunks;
            // Test the carry before advancing. A temporary index one stride
            // beyond the last selected chunk need not fit in u64.
            if c0 + 1 < selected.end {
                chunk_index.start += stride;
                break;
            }

            chunk_index.start -= (chunk_count - 1) * stride;
        }
        stride *= n_chunks;

        if i == 0 {
            chunk_index.end = chunk_index.start;
            return false;
        }
    }

    chunk_index.end = chunk_index.start + linear_read_count;
    true
}

#[inline]
pub(crate) fn first_run(axes: &(impl Axes + ?Sized)) -> Range<u64> {
    let mut run = 0..1;
    for i in 0..axes.rank() {
        let axis = axes.axis(i);
        // Rounding an empty interval inside a chunk would include that chunk.
        if axis.count == 0 {
            return 0..0;
        }
        let selected = axis.selected_chunks();
        let grid = axis.grid();
        run.start = run.start * grid + selected.start;
        if axis.count == axis.dimension {
            run.end *= grid;
        } else {
            run.end = run.start + (selected.end - selected.start);
        }
    }
    run
}

#[inline]
pub(crate) fn next_index(
    axes: &(impl Axes + ?Sized),
    lut: Lut,
    limits: IoLimits,
    next: &mut Range<u64>,
) -> Option<IndexWindow> {
    if next.is_empty() {
        return None;
    }
    let run = next.clone();
    let start = run.start;
    let mut chunk_idx = next.start;

    let is_v3_lut = lut.slot_len != 0;
    let lut_chunk_elem_count = if is_v3_lut { LUT_CHUNK_COUNT } else { 1 };
    let lut_chunk_len = if is_v3_lut {
        lut.slot_len
    } else {
        size_of::<u64>() as u64
    };
    // The budget checks below use slot starts. Leave room for the
    // final slot, including when a caller requests unlimited merging.
    let io_size_max = limits.max.min(isize::MAX as u64 - lut_chunk_len);

    let align_offset = if is_v3_lut || start == 0 { 0u64 } else { 1u64 };
    let end_align_offset = if is_v3_lut { 1u64 } else { 0u64 };

    let read_start = (next.start - align_offset) / lut_chunk_elem_count * lut_chunk_len;

    // A caller can specify an unlimited byte budget. Saturating the
    // element budget is exact here since we cap it at the remaining chunks.
    // On wasm32 the addressable budget times 64 fits in u64.
    let max_read = if cfg!(target_arch = "wasm32") {
        (io_size_max / lut_chunk_len) * lut_chunk_elem_count
    } else {
        (io_size_max / lut_chunk_len).saturating_mul(lut_chunk_elem_count)
    };
    loop {
        let next_chunk_cnt = next.end - next.start;
        let next_increment = core::cmp::max(
            1,
            core::cmp::min(max_read.saturating_sub(1), next_chunk_cnt.saturating_sub(1)),
        );

        if next.start + next_increment >= next.end {
            if !next_chunk_position(axes, next) {
                break;
            }
            let read_end_next =
                (next.start + end_align_offset).div_ceil(lut_chunk_elem_count) * lut_chunk_len;
            let read_start_next = read_end_next - lut_chunk_len;
            let read_end_prev = chunk_idx / lut_chunk_elem_count * lut_chunk_len;
            if read_end_next - read_start > io_size_max {
                break;
            }
            if read_start_next - read_end_prev > limits.merge {
                break;
            }
        } else {
            let read_end_next = (next.start + next_increment + end_align_offset)
                / lut_chunk_elem_count
                * lut_chunk_len;
            if read_end_next - read_start > io_size_max {
                next.start += 1;
                break;
            }
            next.start += next_increment;
        }
        chunk_idx = next.start;
    }

    let read_end = ((chunk_idx + end_align_offset) / lut_chunk_elem_count + 1) * lut_chunk_len;
    Some(IndexWindow {
        run,
        bytes: lut.start + read_start..lut.start + read_end,
        chunks: start..chunk_idx + 1,
    })
}

// Compare offsets relative to the data origin, then check the absolute range.
// Leave an over-budget lookahead in 'next' for the following batch.
#[inline]
pub(crate) fn next_batch(
    axes: &(impl Axes + ?Sized),
    offsets: &mut Offsets<'_>,
    limits: IoLimits,
    index_end: u64,
    next: &mut Range<u64>,
) -> Result<Payload, Error> {
    // V3 empty spans split requests regardless of element type. Decoders
    // decide whether a selected empty chunk can represent missing values.
    let split_empty = offsets.is_v3();
    let base = offsets.base();
    let max_bytes = limits.max.min(isize::MAX as u64);
    let first = next.start;
    let start_pos = offsets.offset(first)?;
    let mut last = first;
    let first_end = offsets.offset(first + 1)?;
    if first_end < start_pos {
        return Err(Error::ERROR_DEFLATED_SIZE_MISMATCH);
    }
    let empty = start_pos == first_end;
    let mut end_pos = first_end;
    'batch: loop {
        if last + 1 >= next.end {
            if !next_chunk_position(axes, next) {
                break;
            }
        } else {
            next.start += 1;
        }
        if next.start >= index_end {
            *next = 0..0;
            break;
        }
        // Without a LUT at decode time the ABI cannot distinguish
        // empty chunks within a payload. Check gaps before merging too.
        let mut end = end_pos;
        let begin = if split_empty { last + 1 } else { next.start };
        for chunk in begin..=next.start {
            let previous = end;
            end = offsets.offset(chunk + 1)?;
            if end < previous {
                return Err(Error::ERROR_DEFLATED_SIZE_MISMATCH);
            }
            // Once a gap exceeds either budget, no later monotone
            // offset can fit. Leave the next selected chunk pending.
            if (split_empty && (end == previous) != empty)
                || (start_pos != end_pos
                    && (end - start_pos > max_bytes || end - end_pos > limits.merge))
            {
                break 'batch;
            }
        }
        end_pos = end;
        last = next.start;
    }
    let end = base
        .checked_add(end_pos)
        .ok_or(Error::ERROR_OUT_OF_BOUND_READ)?;
    crate::codec_adapter::span(end_pos - start_pos, 1)
        .map_err(|_| Error::ERROR_OUT_OF_BOUND_READ)?;
    // The first chunk is bounded by the addressable batch checked above.
    Ok(Payload {
        bytes: base + start_pos..end,
        chunks: first..last + 1,
        first_len: (first_end - start_pos) as usize,
    })
}
