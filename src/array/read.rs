//! Immutable selection and independent, forward-only I/O traversals.
#![forbid(unsafe_code)]

use super::{
    element::{Destination, Samples},
    first_run, next_batch, next_index,
    planner::Request,
    slots::Offsets,
    Axis, Boundary, Element, Extents, IoLimits, Lut, Region, Scratch,
};
use crate::{
    format::VariableView,
    OmError_t::{self as Error, *},
};
use core::{mem::MaybeUninit, ops::Range};

/// Owned description of an array selection and its destination cube.
///
/// A plan can outlive its metadata. Each call to [Self::index_reads] starts
/// an independent traversal. The caller fetches ranges and owns the output.
pub struct ReadPlan {
    axes: Vec<Axis>,
    lut: Lut,
    limits: IoLimits,
    samples: Samples,
    scratch: usize,
    output: usize,
    first: Range<u64>,
}

impl ReadPlan {
    /// Select half-open file ranges and place them at the given offsets in
    /// a row-major output cube. All three slices must have the file's rank.
    pub fn new(
        variable: VariableView<'_>,
        ranges: &[Range<u64>],
        cube_offset: &[u64],
        cube_dimensions: &[u64],
        limits: IoLimits,
    ) -> Result<Self, Error> {
        Self::build(
            variable,
            ranges,
            Some((cube_offset, cube_dimensions)),
            limits,
        )
    }

    /// Select half-open ranges for a tightly packed row-major result.
    pub fn contiguous(
        variable: VariableView<'_>,
        ranges: &[Range<u64>],
        limits: IoLimits,
    ) -> Result<Self, Error> {
        Self::build(variable, ranges, None, limits)
    }

    fn build(
        variable: VariableView<'_>,
        ranges: &[Range<u64>],
        cube: Option<(&[u64], &[u64])>,
        limits: IoLimits,
    ) -> Result<Self, Error> {
        let data_type = variable.data_type();

        let samples = Samples::new(
            data_type,
            variable.compression(),
            variable.scale_factor(),
            variable.add_offset(),
        )?;
        let rank = variable.dimensions().len();
        if ranges.len() != rank
            || cube.is_some_and(|(offsets, dimensions)| {
                offsets.len() != rank || dimensions.len() != rank
            })
        {
            return Err(ERROR_INVALID_DIMENSIONS);
        }
        let mut axes = Vec::new();
        axes.try_reserve_exact(rank)
            .map_err(|_| ERROR_INVALID_DIMENSIONS)?;
        for (i, (dimension, chunk)) in variable
            .dimensions()
            .iter()
            .zip(variable.chunks().iter())
            .enumerate()
        {
            let offset = ranges[i].start;
            let count = ranges[i]
                .end
                .checked_sub(offset)
                .ok_or(ERROR_INVALID_READ_COUNT)?;
            let (cube_offset, cube_dimension) = cube.map_or((0, count), |(offsets, dimensions)| {
                (offsets[i], dimensions[i])
            });
            axes.push(Axis {
                dimension,
                chunk,
                offset,
                count,
                cube_offset,
                cube_dimension,
            });
        }
        Self::from_axes(axes, samples, variable.lut(), limits)
    }

    pub(crate) fn from_axes(
        axes: Vec<Axis>,
        samples: Samples,
        location: Option<(u64, u64)>,
        limits: IoLimits,
    ) -> Result<Self, Error> {
        let width = samples.width();
        let extents = Extents::check(&axes[..])?;
        extents.check_bytes(width)?;
        let lut = Lut::new(extents.chunks, location)?;
        lut.validate(location.map(|(_, n)| n))?;
        let first = first_run(&axes[..]);
        Ok(Self {
            axes,
            lut,
            limits,
            first,
            scratch: extents.scratch as usize * usize::from(samples.encoding().width()),
            samples,
            output: extents.output as usize,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.first.is_empty()
    }
    /// Scratch bytes for the largest chunk.
    pub fn buffer_size(&self) -> usize {
        self.scratch
    }
    /// Row-major destination dimensions, including any padding.
    pub fn output_shape(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        self.axes.iter().map(|axis| axis.cube_dimension)
    }

    /// Minimum output length in elements, including cube padding.
    pub fn output_len(&self) -> usize {
        self.output
    }
    /// Required destination storage in bytes, including cube padding.
    pub fn output_bytes(&self) -> usize {
        // Extents::check_bytes validated this product when creating the plan.
        self.output * usize::from(self.samples.width())
    }

    /// Check the typed destination before scheduling any I/O.
    pub fn check_output<T: Element>(&self, output: &[T]) -> Result<(), Error> {
        self.check_len::<T>(output.len())
    }

    fn check_len<T: Element>(&self, len: usize) -> Result<(), Error> {
        self.samples.check::<T>()?;
        if len < self.output {
            return Err(ERROR_INVALID_CUBE_OFFSET);
        }
        Ok(())
    }

    /// Transfer the plan into a cursor that can be held across I/O operations.
    pub fn into_traversal(self) -> ReadTraversal {
        let mut traversal = ReadTraversal {
            next: self.first.clone(),
            plan: self,
            state: None,
        };
        traversal.next_window();
        traversal
    }

    fn payload(
        &self,
        offsets: &mut Offsets<'_>,
        end: u64,
        run: &mut Range<u64>,
    ) -> Result<(Request, usize), Error> {
        let (request, first_len) = next_batch(&self.axes[..], offsets, self.limits, end, run)?;
        if request.bytes.is_empty() && !(self.lut.slot_len != 0 && self.samples.is_float()) {
            return Err(ERROR_DEFLATED_SIZE_MISMATCH);
        }
        Ok((request, first_len))
    }

    pub fn index_reads(&self) -> impl Iterator<Item = IndexRead<'_>> {
        let mut next = self.first.clone();
        core::iter::from_fn(move || {
            let run = next.clone();
            let request = next_index(&self.axes[..], self.lut, self.limits, &mut next)?;
            Some(IndexRead {
                plan: self,
                run,
                request,
            })
        })
    }
}

/// An index window. Its bytes must remain available to all derived batches.
pub struct IndexRead<'a> {
    plan: &'a ReadPlan,
    run: Range<u64>,
    request: Request,
}

impl<'a> IndexRead<'a> {
    /// Absolute file range to fetch.
    pub fn bytes(&self) -> Range<u64> {
        self.request.bytes.clone()
    }

    /// Supply exactly the requested LUT bytes. Iteration stops on the first error.
    #[inline]
    pub fn batches<'b>(
        &self,
        index: &'b [u8],
    ) -> Result<impl Iterator<Item = Result<ReadBatch<'b>, Error>>, Error>
    where
        'a: 'b,
    {
        if index.len() as u64 != self.request.bytes.end - self.request.bytes.start {
            return Err(ERROR_OUT_OF_BOUND_READ);
        }
        let plan = self.plan;
        let range = self.request.chunks.clone();
        let mut next = self.run.clone();
        // Keep the current decoded slot across batches of this index read.
        #[cfg(not(target_arch = "wasm32"))]
        let mut offsets = Offsets::new(plan.lut, index, range.start);
        Ok(core::iter::from_fn(move || {
            if next.is_empty() {
                return None;
            }
            // Budget lookahead can rewind one entry. The WASM cursor is forward-only.
            #[cfg(target_arch = "wasm32")]
            let mut offsets = Offsets::new(plan.lut, index, range.start);
            let result =
                plan.payload(&mut offsets, range.end, &mut next)
                    .map(|(request, first_len)| ReadBatch {
                        plan,
                        first: range.start,
                        first_len,
                        index,
                        request,
                    });
            if result.is_err() {
                next = 0..0;
            }
            Some(result)
        }))
    }
}

/// A single I/O request that retains the exact boundaries of its chunks.
pub struct ReadBatch<'a> {
    plan: &'a ReadPlan,
    first: u64,
    first_len: usize,
    index: &'a [u8],
    request: Request,
}

impl ReadBatch<'_> {
    /// Absolute range. For an empty range skip I/O and decode with &[].
    pub fn bytes(&self) -> Range<u64> {
        self.request.bytes.clone()
    }

    /// Decode each stream within its own LUT bounds. A failure leaves the
    /// output from earlier successful chunks in place.
    pub fn decode<T: Element>(
        &self,
        bytes: &[u8],
        output: &mut [T],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        self.decode_with_buffer(bytes, output, scratch.as_mut_slice())
    }

    /// Decode using caller-provided initialized scratch. It must be aligned
    /// for the stored word type and cover [ReadPlan::buffer_size] bytes.
    pub fn decode_with_buffer<T: Element>(
        &self,
        bytes: &[u8],
        output: &mut [T],
        buffer: &mut [u8],
    ) -> Result<(), Error> {
        self.plan.check_output(output)?;
        self.decode_into(bytes, Destination::initialized(output), buffer)
    }

    /// Decode into storage that need not be initialized, such as Vec::spare_capacity_mut.
    /// Only selected elements of successful chunks are written. Padding, other batches
    /// and the remainder after an error may still be uninitialized. A single successful
    /// batch does not imply that the whole output can be read.
    pub fn decode_uninit<T: Element>(
        &self,
        bytes: &[u8],
        output: &mut [MaybeUninit<T>],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        self.plan.check_len::<T>(output.len())?;
        self.decode_into(bytes, Destination::uninit(output), scratch.as_mut_slice())
    }

    /// Decode when the element type is only known at runtime. The words
    /// provide aligned storage for [ReadPlan::output_bytes] bytes of packed,
    /// native-endian elements of the variable's type. The same initialization
    /// rules as [Self::decode_uninit] apply, including any trailing padding.
    pub fn decode_untyped(
        &self,
        bytes: &[u8],
        storage: &mut [MaybeUninit<u64>],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        if size_of_val(storage) < self.plan.output_bytes() {
            return Err(ERROR_INVALID_CUBE_OFFSET);
        }
        self.decode_into(
            bytes,
            self.plan.samples.destination(storage),
            scratch.as_mut_slice(),
        )
    }

    fn decode_into(
        &self,
        bytes: &[u8],
        mut output: Destination<'_>,
        buffer: &mut [u8],
    ) -> Result<(), Error> {
        let plan = self.plan;
        let buffer = buffer
            .get_mut(..plan.scratch)
            .ok_or(ERROR_INVALID_PARAMETER)?;
        let request = &self.request;
        if bytes.len() as u64 != request.bytes.end - request.bytes.start {
            return Err(ERROR_DEFLATED_SIZE_MISMATCH);
        }
        let mut offsets = Offsets::new(plan.lut, self.index, self.first);
        let mut start = 0;
        for number in request.chunks.clone() {
            // Planning retained the first and last ends. Only longer batches
            // revisit the LUT, including any gaps between selected chunks.
            let end = if number + 1 == request.chunks.end {
                bytes.len()
            } else if number == request.chunks.start {
                self.first_len
            } else {
                let relative = offsets.offset(number + 1)?;
                offsets
                    .base()
                    .checked_add(relative)
                    .and_then(|n| n.checked_sub(request.bytes.start))
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or(ERROR_DEFLATED_SIZE_MISMATCH)?
            };
            let data = bytes
                .get(start..end)
                .filter(|s| !s.is_empty() || bytes.is_empty())
                .ok_or(ERROR_DEFLATED_SIZE_MISMATCH)?;
            let region = Region::read(&plan.axes[..], number, false);
            region.decode(
                plan.samples.encoding(),
                data,
                buffer,
                Boundary::Exact,
                |runs, src| plan.samples.restore(runs, src, &mut output),
            )?;
            start = end;
        }
        Ok(())
    }
}

/// A pending file range. Drop this temporary view before awaiting I/O, then
/// call [ReadTraversal::current] again to decode the returned payload.
pub enum ReadStep<'a> {
    Index(Range<u64>),
    Data(ReadBatch<'a>),
}

/// Owned counterpart of [ReadPlan::index_reads]. Only the current window
/// of index bytes is retained. Dropping the traversal cancels the operation.
pub struct ReadTraversal {
    plan: ReadPlan,
    next: Range<u64>,
    state: Option<Window>,
}

struct Window {
    request: Request,
    run: Range<u64>,
    index: Vec<u8>,
    batch: Option<(Request, usize)>,
}

impl ReadTraversal {
    fn next_window(&mut self) {
        let run = self.next.clone();
        self.state = next_index(
            &self.plan.axes[..],
            self.plan.lut,
            self.plan.limits,
            &mut self.next,
        )
        .map(|request| Window {
            request,
            run,
            index: Vec::new(),
            batch: None,
        });
    }

    /// Repeated calls return the same request until it is advanced.
    pub fn current(&self) -> Option<ReadStep<'_>> {
        let window = self.state.as_ref()?;
        Some(match &window.batch {
            None => ReadStep::Index(window.request.bytes.clone()),
            Some((request, first_len)) => ReadStep::Data(ReadBatch {
                plan: &self.plan,
                first: window.request.chunks.start,
                first_len: *first_len,
                index: &window.index,
                request: request.clone(),
            }),
        })
    }

    /// Supply the exact index span. A malformed index ends traversal.
    pub fn supply_index(&mut self, bytes: Vec<u8>) -> Result<(), Error> {
        let window = self
            .state
            .as_mut()
            .filter(|w| w.batch.is_none())
            .ok_or(ERROR_INVALID_PARAMETER)?;
        let range = &window.request.bytes;
        if bytes.len() as u64 != range.end - range.start {
            return Err(ERROR_OUT_OF_BOUND_READ);
        }
        window.index = bytes;
        self.next_payload()
    }

    /// Move past the current payload after decoding or scheduling a prefetch.
    pub fn advance(&mut self) -> Result<(), Error> {
        if !self.state.as_ref().is_some_and(|w| w.batch.is_some()) {
            return Err(ERROR_INVALID_PARAMETER);
        }
        self.next_payload()
    }

    fn next_payload(&mut self) -> Result<(), Error> {
        let mut window = self.state.take().ok_or(ERROR_INVALID_PARAMETER)?;
        if window.run.is_empty() {
            self.next_window();
        } else {
            let chunks = &window.request.chunks;
            let mut offsets = Offsets::new(self.plan.lut, &window.index, chunks.start);
            window.batch = Some(
                self.plan
                    .payload(&mut offsets, chunks.end, &mut window.run)?,
            );
            self.state = Some(window);
        }
        Ok(())
    }
}
