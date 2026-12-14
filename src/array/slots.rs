//! Forward access to flat legacy entries and padded V3 slots within one index read.
#![forbid(unsafe_code)]
use super::{geometry::checked_product, Lut};
use crate::{OmError_t, LUT_CHUNK_COUNT};
use OmError_t::ERROR_OUT_OF_BOUND_READ;

pub(crate) struct Offsets<'a> {
    index: &'a [u8],
    first: u64,
    lut: Lut,
    loaded: u64,
    #[cfg(target_arch = "wasm32")]
    cursor: crate::codec_adapter::LutSlot<'a>,
    #[cfg(not(target_arch = "wasm32"))]
    values: [u64; LUT_CHUNK_COUNT as usize],
}

impl<'a> Offsets<'a> {
    #[inline]
    pub(crate) fn new(lut: Lut, index: &'a [u8], first: u64) -> Self {
        Self {
            index,
            first,
            lut,
            // A slot index is at most u64::MAX / LUT_CHUNK_COUNT.
            loaded: u64::MAX,
            #[cfg(target_arch = "wasm32")]
            cursor: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            values: [0; LUT_CHUNK_COUNT as usize],
        }
    }

    // Include padding in the bounds check, even for a short final slot.
    #[inline]
    fn slot(&self, slot: u64) -> Result<&'a [u8], OmError_t> {
        let start = slot
            .checked_sub(self.first / LUT_CHUNK_COUNT)
            .and_then(|n| checked_product(n, self.lut.slot_len))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(ERROR_OUT_OF_BOUND_READ)?;
        let len = usize::try_from(self.lut.slot_len).map_err(|_| ERROR_OUT_OF_BOUND_READ)?;
        self.index
            .get(start..)
            .and_then(|rest| rest.get(..len))
            .ok_or(ERROR_OUT_OF_BOUND_READ)
    }

    pub(super) fn is_v3(&self) -> bool {
        self.lut.slot_len != 0
    }

    // Legacy entries are relative to the end of the LUT. Keep them
    // relative until after applying merge budgets to a candidate batch.
    pub(super) fn base(&self) -> u64 {
        if !self.is_v3() {
            self.lut.start + self.lut.chunks * 8
        } else {
            0
        }
    }

    // The planner requests increasing entries through the terminal offset.
    // Validate the entire slot before exposing even its first value.
    #[inline]
    pub(super) fn offset(&mut self, entry: u64) -> Result<u64, OmError_t> {
        debug_assert!(entry <= self.lut.chunks);
        if !self.is_v3() {
            // The initial zero is implicit. Subsequent windows start
            // at the previous chunk's end.
            if entry == 0 {
                return Ok(0);
            }
            return entry
                .checked_sub(self.first.max(1))
                .and_then(|n| usize::try_from(n).ok())
                .and_then(|i| self.index.as_chunks::<8>().0.get(i))
                .copied()
                .map(u64::from_le_bytes)
                .ok_or(ERROR_OUT_OF_BOUND_READ);
        }
        let slot = entry / LUT_CHUNK_COUNT;
        let position = (entry % LUT_CHUNK_COUNT) as usize;
        if self.loaded != slot {
            let input = self.slot(slot)?;
            // Initialization checked the extra terminal entry.
            let count =
                (self.lut.chunks + 1 - slot * LUT_CHUNK_COUNT).min(LUT_CHUNK_COUNT) as usize;
            #[cfg(not(target_arch = "wasm32"))]
            crate::codec_adapter::decode_lut(input, &mut self.values[..count])?;
            #[cfg(target_arch = "wasm32")]
            let value = self.cursor.load(input, count, position)?;
            self.loaded = slot;
            #[cfg(target_arch = "wasm32")]
            return Ok(value);
        }
        #[cfg(target_arch = "wasm32")]
        return Ok(self.cursor.advance(position));
        #[cfg(not(target_arch = "wasm32"))]
        Ok(self.values[position])
    }
}

/// One full lookup table, independent of selection and merge limits.
pub struct ChunkIndex {
    lut: Lut,
    size: u64,
}

impl ChunkIndex {
    pub fn new(variable: crate::format::VariableView<'_>) -> Result<Self, OmError_t> {
        Self::from_axes(
            variable.dimensions().iter().zip(variable.chunks().iter()),
            variable.lut(),
        )
    }

    pub(crate) fn from_axes(
        axes: impl ExactSizeIterator<Item = (u64, u64)>,
        location: Option<(u64, u64)>,
    ) -> Result<Self, OmError_t> {
        use OmError_t::*;
        let mut chunks = 1u64;
        if axes.len() == 0 {
            return Err(ERROR_INVALID_DATA_TYPE);
        }
        for (dimension, chunk) in axes {
            crate::format::check_axis(dimension, chunk)?;
            chunks = chunks
                .checked_mul(dimension.div_ceil(chunk))
                .ok_or(ERROR_INVALID_DIMENSIONS)?;
        }
        let lut = Lut::new(chunks, location)?;
        lut.validate(location.map(|(_, size)| size))
            .map_err(|e| match e {
                ERROR_OUT_OF_BOUND_READ if location.is_some() => ERROR_DEFLATED_SIZE_MISMATCH,
                _ => ERROR_INVALID_DIMENSIONS,
            })?;
        let size = location.map_or_else(|| chunks * 8, |(_, size)| size);
        Ok(Self { lut, size })
    }

    /// Absolute byte range of the table.
    pub fn bytes(&self) -> core::ops::Range<u64> {
        self.lut.start..self.lut.start + self.size
    }
    /// Add this to each decoded offset to obtain a file position.
    pub fn data_offset(&self) -> u64 {
        if self.lut.slot_len == 0 {
            self.bytes().end
        } else {
            0
        }
    }
    pub fn entry_count(&self) -> u64 {
        self.lut.chunks + 1
    }

    /// Decode all boundaries including the final end. Adjacent equal
    /// entries represent an empty range. A failure may leave a prefix.
    pub fn decode(&self, input: &[u8], output: &mut [u64]) -> Result<(), OmError_t> {
        if output.len() as u64 != self.entry_count() {
            return Err(ERROR_OUT_OF_BOUND_READ);
        }
        self.visit(input, |i, value| output[i] = value)
    }

    pub(crate) fn visit(
        &self,
        input: &[u8],
        mut store: impl FnMut(usize, u64),
    ) -> Result<(), OmError_t> {
        if input.len() as u64 != self.size {
            return Err(ERROR_OUT_OF_BOUND_READ);
        }
        let mut offsets = Offsets::new(self.lut, input, 0);
        let mut previous = 0;
        for i in 0..self.entry_count() {
            let value = offsets.offset(i)?;
            if value < previous || value.checked_add(self.data_offset()).is_none() {
                return Err(OmError_t::ERROR_DEFLATED_SIZE_MISMATCH);
            }
            store(i as usize, value);
            previous = value;
        }
        Ok(())
    }
}
