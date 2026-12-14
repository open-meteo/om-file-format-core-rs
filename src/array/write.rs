//! Typed chunk encoding for complete arrays and streamed source slabs.
#![forbid(unsafe_code)]

use super::{element::Samples, Element, Extents, Region, Scratch, Source};
use crate::{
    codec_adapter,
    format::{FileRange, Value},
    OmCompression_t as Compression,
    OmError_t::{self as Error, *},
};

// Resolve the origin in the row-major grid from the innermost axis.
// An outer axis may span multiple chunks only after complete inner rows.
pub(crate) fn nan_chunks(
    dimensions: &[u64],
    chunks: &[u64],
    mut first: u64,
    shape: &[u64],
) -> Result<u64, Error> {
    if shape.len() != dimensions.len() || shape.is_empty() {
        return Err(ERROR_INVALID_DIMENSIONS);
    }
    let mut count = 1u64;
    let mut full = true;
    for ((&dim, &chunk), &length) in dimensions.iter().zip(chunks).zip(shape).rev() {
        crate::format::check_axis(dim, chunk)?;
        let grid = dim.div_ceil(chunk);
        let remaining = dim - (first % grid) * chunk;
        first /= grid;
        if length == 0
            || length > remaining
            || (length != remaining && !length.is_multiple_of(chunk))
            || (!full && length > chunk)
        {
            return Err(ERROR_INVALID_CHUNK_DIMENSIONS);
        }
        count = count
            .checked_mul(length.div_ceil(chunk))
            .ok_or(ERROR_INVALID_DIMENSIONS)?;
        full &= length == dim;
    }
    if first != 0 {
        return Err(ERROR_INVALID_CHUNK_DIMENSIONS);
    }
    Ok(count)
}

/// Immutable array geometry and sample representation. The caller controls
/// chunk ordering, file offsets, scratch reuse and storage.
pub struct WritePlan {
    dimensions: Vec<u64>,
    chunks: Vec<u64>,
    samples: Samples,
    count: u64,
    scratch: usize,
    capacity: usize,
}

impl WritePlan {
    pub fn new<T: Element>(
        dimensions: Vec<u64>,
        chunks: Vec<u64>,
        compression: Compression,
        scale: f32,
        offset: f32,
    ) -> Result<Self, Error> {
        if dimensions.len() != chunks.len() {
            return Err(ERROR_INVALID_DIMENSIONS);
        }
        let extents = Extents::check(&Source {
            dimensions: &dimensions,
            chunks: &chunks,
            cube: &dimensions,
        })?;
        extents.check_file(size_of::<T>() as u8)?;
        let samples = Samples::new(T::ARRAY_TYPE, compression, scale, offset)?;
        let word = usize::from(samples.encoding().width());
        let capacity = codec_adapter::compressed_capacity(extents.scratch, word)?;
        extents
            .chunks
            .checked_add(1)
            .ok_or(ERROR_INVALID_DIMENSIONS)?;
        Ok(Self {
            dimensions,
            chunks,
            samples,
            count: extents.chunks,
            scratch: extents.scratch as usize * word,
            capacity,
        })
    }

    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }
    pub fn chunks(&self) -> &[u64] {
        &self.chunks
    }
    pub fn chunk_count(&self) -> u64 {
        self.count
    }
    /// Initialized scratch required for one chunk, in bytes.
    pub fn buffer_size(&self) -> usize {
        self.scratch
    }
    /// Sufficient output capacity for any chunk, in bytes.
    pub fn compressed_capacity(&self) -> usize {
        self.capacity
    }

    /// Describe the completed array using the location of its encoded LUT.
    pub fn metadata(&self, lut: FileRange) -> Value<'_> {
        self.samples.metadata(&self.dimensions, &self.chunks, lut)
    }

    /// Check the entire slab before any of it is written. The caller supplies
    /// a row-major cube and the first global chunk index. Source chunk indices
    /// start at zero and use the file's row-major chunk grid.
    pub fn batch<'a, T: Element>(
        &'a self,
        first: u64,
        data: &'a [T],
        cube: &'a [u64],
        offsets: Option<&'a [u64]>,
        counts: &'a [u64],
    ) -> Result<WriteBatch<'a, T>, Error> {
        self.samples.check::<T>()?;
        let rank = self.dimensions.len();
        if cube.len() != rank || counts.len() != rank || offsets.is_some_and(|o| o.len() != rank) {
            return Err(ERROR_INVALID_DIMENSIONS);
        }
        let mut elements = 1u64;
        let mut count = 1u64;
        for i in 0..rank {
            if counts[i] == 0 || counts[i] > self.dimensions[i] {
                return Err(ERROR_INVALID_READ_COUNT);
            }
            elements = elements
                .checked_mul(cube[i])
                .ok_or(ERROR_INVALID_DIMENSIONS)?;
            // Counts are bounded by the checked file shape.
            count *= counts[i].div_ceil(self.chunks[i]);
        }
        if elements != data.len() as u64 {
            return Err(ERROR_INVALID_DIMENSIONS);
        }
        if first > self.count || count > self.count - first {
            return Err(ERROR_INVALID_READ_OFFSET);
        }
        let source = Source {
            dimensions: &self.dimensions,
            chunks: &self.chunks,
            cube,
        };
        let bounds = Some((counts, size_of::<T>()));
        let check = |local| Region::write(&source, offsets, first + local, local, bounds);
        // For complete rows of the chunk grid, the final chunk reaches
        // the maximum source coordinate on every axis. Its bounds check
        // covers the slab, including a clipped final row and any padding.
        let row = self.count / self.dimensions[0].div_ceil(self.chunks[0]);
        if first.is_multiple_of(row) && counts[1..] == self.dimensions[1..] {
            check(count - 1)?;
        } else {
            for local in 0..count {
                check(local)?;
            }
        }
        Ok(WriteBatch {
            plan: self,
            first,
            count,
            source,
            offsets,
            data,
        })
    }

    /// Validate a consecutive region of whole floating-point chunks.
    /// Append this many copies of the current offset without writing data.
    pub fn count_nan_chunks(&self, first: u64, shape: &[u64]) -> Result<u64, Error> {
        if !self.samples.is_float() {
            return Err(ERROR_INVALID_DATA_TYPE);
        }
        nan_chunks(&self.dimensions, &self.chunks, first, shape)
    }

    /// Validate absolute offsets and measure the exact padded LUT size.
    pub fn lut<'a>(&self, entries: &'a [u64]) -> Result<LutWriter<'a>, Error> {
        if entries.len() as u64 != self.count + 1
            || entries
                .windows(2)
                .any(|w| w[0] > w[1] || (w[0] == w[1] && !self.samples.is_float()))
        {
            return Err(ERROR_INVALID_PARAMETER);
        }
        Ok(LutWriter {
            entries,
            len: codec_adapter::lut_size(entries)?,
        })
    }
}

/// A source selection that covers a consecutive run of complete chunks.
pub struct WriteBatch<'a, T> {
    plan: &'a WritePlan,
    first: u64,
    count: u64,
    source: Source<'a>,
    offsets: Option<&'a [u64]>,
    data: &'a [T],
}

impl<T: Element> WriteBatch<'_, T> {
    pub fn chunk_count(&self) -> u64 {
        self.count
    }

    /// Encode one local chunk, returning its actual byte length.
    pub fn encode(
        &self,
        local: u64,
        scratch: &mut Scratch,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        if local >= self.count {
            return Err(ERROR_INVALID_READ_OFFSET);
        }
        let region = Region::write(&self.source, self.offsets, self.first + local, local, None)?;
        let buffer = scratch
            .as_mut_slice()
            .get_mut(..self.plan.scratch)
            .ok_or(ERROR_INVALID_PARAMETER)?;
        let samples = &self.plan.samples;
        region.encode(samples.encoding(), buffer, output, |runs, dst| {
            samples.store(runs, self.data, dst)
        })
    }
}

/// A measured table of absolute chunk offsets, including the terminal entry.
pub struct LutWriter<'a> {
    entries: &'a [u64],
    len: usize,
}

impl LutWriter<'_> {
    pub fn encoded_len(&self) -> usize {
        self.len
    }
    pub fn encode(&self, output: &mut [u8]) -> Result<usize, Error> {
        codec_adapter::write_lut(
            self.entries,
            output.get_mut(..self.len).ok_or(ERROR_INVALID_PARAMETER)?,
        )?;
        Ok(self.len)
    }
}
