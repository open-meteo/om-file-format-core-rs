use core::mem::size_of;
use core::ops::Range;

use super::{ArrayElement, CodecBuffer, Compression, DataType, Error, Variable};
use crate::common::{
    om_get_bytes_per_element, om_get_bytes_per_element_compressed, OmError_t, LUT_CHUNK_COUNT,
};

/// One byte range containing lookup-table data and the chunks it describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexRead {
    pub offset: u64,
    pub count: usize,
    pub index_range: Range<usize>,
    pub chunk_range: Range<usize>,
    pub(crate) next_chunk: Range<usize>,
}

/// One byte range containing compressed chunks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataRead {
    pub offset: u64,
    pub count: usize,
    pub chunks: Range<usize>,
}

/// Validated, owned read plan for one array variable.
///
/// All shape and request data is owned. Clones can safely be sent to worker
/// threads without retaining pointers into metadata or caller vectors.
#[derive(Clone, Debug)]
pub struct Decoder {
    shapes: Vec<usize>,
    dimension_count: usize,
    requests: Vec<AxisRequest>,
    io_size_merge: usize,
    io_size_max: usize,
    lut_chunk_length: usize,
    lut_start: u64,
    number_of_chunks: usize,
    scale_factor: f32,
    add_offset: f32,
    data_type: DataType,
    compression: Compression,
    bytes_per_element: usize,
    bytes_per_element_compressed: usize,
    output_len: usize,
    chunk_buffer_size: usize,
}

#[derive(Clone, Copy, Debug)]
struct AxisRequest {
    read_offset: usize,
    read_count: usize,
    cube_offset: usize,
    cube_dimension: usize,
}

pub(crate) trait DecoderState {
    fn dimension_count(&self) -> usize;
    fn dimension(&self, index: usize) -> usize;
    fn chunk(&self, index: usize) -> usize;
    fn read_offset(&self, index: usize) -> usize;
    fn read_count(&self, index: usize) -> usize;
    fn cube_offset(&self, index: usize) -> usize;
    fn cube_dimension(&self, index: usize) -> usize;
    fn io_size_merge(&self) -> usize;
    fn io_size_max(&self) -> usize;
    fn lut_chunk_length(&self) -> usize;
    fn lut_start(&self) -> u64;
    fn number_of_chunks(&self) -> usize;
    fn scale_factor(&self) -> f32;
    fn add_offset(&self) -> f32;
    fn data_type(&self) -> DataType;
    fn compression(&self) -> Compression;
    fn bytes_per_element(&self) -> usize;
    fn bytes_per_element_compressed(&self) -> usize;
}

impl DecoderState for Decoder {
    #[inline(always)]
    fn dimension_count(&self) -> usize {
        self.dimension_count
    }
    #[inline(always)]
    fn dimension(&self, index: usize) -> usize {
        self.shapes[index]
    }
    #[inline(always)]
    fn chunk(&self, index: usize) -> usize {
        self.shapes[self.dimension_count + index]
    }
    #[inline(always)]
    fn read_offset(&self, index: usize) -> usize {
        self.requests[index].read_offset
    }
    #[inline(always)]
    fn read_count(&self, index: usize) -> usize {
        self.requests[index].read_count
    }
    #[inline(always)]
    fn cube_offset(&self, index: usize) -> usize {
        self.requests[index].cube_offset
    }
    #[inline(always)]
    fn cube_dimension(&self, index: usize) -> usize {
        self.requests[index].cube_dimension
    }
    #[inline(always)]
    fn io_size_merge(&self) -> usize {
        self.io_size_merge
    }
    #[inline(always)]
    fn io_size_max(&self) -> usize {
        self.io_size_max
    }
    #[inline(always)]
    fn lut_chunk_length(&self) -> usize {
        self.lut_chunk_length
    }
    #[inline(always)]
    fn lut_start(&self) -> u64 {
        self.lut_start
    }
    #[inline(always)]
    fn number_of_chunks(&self) -> usize {
        self.number_of_chunks
    }
    #[inline(always)]
    fn scale_factor(&self) -> f32 {
        self.scale_factor
    }
    #[inline(always)]
    fn add_offset(&self) -> f32 {
        self.add_offset
    }
    #[inline(always)]
    fn data_type(&self) -> DataType {
        self.data_type
    }
    #[inline(always)]
    fn compression(&self) -> Compression {
        self.compression
    }
    #[inline(always)]
    fn bytes_per_element(&self) -> usize {
        self.bytes_per_element
    }
    #[inline(always)]
    fn bytes_per_element_compressed(&self) -> usize {
        self.bytes_per_element_compressed
    }
}

impl Decoder {
    /// Builds a decoder and validates an n-dimensional read request.
    ///
    /// ```
    /// use om_file_format_core::api::{
    ///     array_variable_size, write_array_variable, ArrayMetadata, Compression,
    ///     DataType, Decoder, Variable,
    /// };
    ///
    /// let dimensions = [8, 8];
    /// let chunks = [4, 4];
    /// let metadata = ArrayMetadata {
    ///     name: b"x",
    ///     children: &[],
    ///     data_type: DataType::FloatArray,
    ///     compression: Compression::PforDelta2dInt16,
    ///     scale_factor: 1.0,
    ///     add_offset: 0.0,
    ///     dimensions: &dimensions,
    ///     chunks: &chunks,
    ///     lut_size: 64,
    ///     lut_offset: 128,
    /// };
    /// let mut bytes = vec![0; array_variable_size(1, 0, 2)?];
    /// write_array_variable(&mut bytes, metadata)?;
    /// let variable = Variable::parse(bytes)?;
    /// let decoder = Decoder::new(
    ///     &variable,
    ///     &[0..8, 0..8],
    ///     None,
    ///     None,
    ///     1024,
    ///     1024 * 1024,
    /// )?;
    /// assert_eq!(decoder.output_len(), 64);
    /// # Ok::<(), om_file_format_core::api::Error>(())
    /// ```
    pub fn new(
        variable: &Variable,
        read: &[Range<usize>],
        cube_offset: Option<&[usize]>,
        cube_dimensions: Option<&[usize]>,
        io_size_merge: usize,
        io_size_max: usize,
    ) -> Result<Self, Error> {
        if !variable.data_type().is_array() || variable.data_type() == DataType::StringArray {
            return Err(Error::InvalidDataType);
        }
        let dimensions = variable.dimensions();
        let chunks = variable.chunks();
        if read.len() != dimensions.len() {
            return Err(Error::InvalidDimensions);
        }
        if cube_offset.is_some_and(|values| values.len() != dimensions.len())
            || cube_dimensions.is_some_and(|values| values.len() != dimensions.len())
        {
            return Err(Error::InvalidDimensions);
        }

        let mut requests = Vec::with_capacity(read.len());
        let mut number_of_chunks = 1usize;
        for index in 0..dimensions.len() {
            let dimension = dimensions[index];
            let chunk = chunks[index];
            let request = &read[index];
            if request.start >= dimension {
                return Err(Error::InvalidReadOffset);
            }
            let count = request
                .end
                .checked_sub(request.start)
                .ok_or(Error::InvalidReadCount)?;
            if request.end > dimension {
                return Err(Error::InvalidReadCount);
            }
            let output_offset = cube_offset.map_or(0, |values| values[index]);
            let output_dimension = cube_dimensions.map_or(count, |values| values[index]);
            if output_offset
                .checked_add(count)
                .is_none_or(|end| end > output_dimension)
            {
                return Err(Error::InvalidCubeOffset);
            }
            requests.push(AxisRequest {
                read_offset: request.start,
                read_count: count,
                cube_offset: output_offset,
                cube_dimension: output_dimension,
            });
            number_of_chunks = number_of_chunks
                .checked_mul(dimension.div_ceil(chunk))
                .ok_or(Error::SizeOverflow)?;
        }
        let output_len = requests.iter().try_fold(1usize, |total, request| {
            total
                .checked_mul(request.cube_dimension)
                .ok_or(Error::SizeOverflow)
        })?;

        let mut ffi_error = OmError_t::ERROR_OK;
        let bytes_per_element =
            om_get_bytes_per_element(variable.data_type().ffi(), &mut ffi_error) as usize;
        let bytes_per_element_compressed = om_get_bytes_per_element_compressed(
            variable.data_type().ffi(),
            variable.compression().ffi(),
            &mut ffi_error,
        ) as usize;
        if ffi_error != OmError_t::ERROR_OK {
            return Err(ffi_error.into());
        }

        let (lut_start, lut_chunk_length) = if variable.is_legacy() {
            (40, 0)
        } else {
            let lut_chunks = number_of_chunks
                .checked_add(1)
                .ok_or(Error::SizeOverflow)?
                .div_ceil(LUT_CHUNK_COUNT as usize);
            let lut_size = usize::try_from(variable.lut_size()).map_err(|_| Error::SizeOverflow)?;
            if lut_chunks == 0 || lut_size % lut_chunks != 0 {
                return Err(Error::OutOfBounds);
            }
            variable
                .lut_offset()
                .checked_add(variable.lut_size())
                .ok_or(Error::SizeOverflow)?;
            (variable.lut_offset(), lut_size / lut_chunks)
        };

        let shape_capacity = dimensions.len().checked_mul(2).ok_or(Error::SizeOverflow)?;
        let chunk_elements = chunks.iter().try_fold(1usize, |total, &chunk| {
            total.checked_mul(chunk).ok_or(Error::SizeOverflow)
        })?;
        let chunk_buffer_size = chunk_elements
            .checked_mul(bytes_per_element)
            .ok_or(Error::SizeOverflow)?;
        let output_buffer_size = output_len
            .checked_mul(bytes_per_element)
            .ok_or(Error::SizeOverflow)?;
        if output_buffer_size > isize::MAX as usize || chunk_buffer_size > isize::MAX as usize {
            return Err(Error::SizeOverflow);
        }
        if variable.is_legacy() {
            let lut_bytes = number_of_chunks
                .checked_mul(size_of::<u64>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or(Error::SizeOverflow)?;
            40u64.checked_add(lut_bytes).ok_or(Error::SizeOverflow)?;
        }

        let mut shapes = Vec::with_capacity(shape_capacity);
        shapes.extend_from_slice(dimensions);
        shapes.extend_from_slice(chunks);

        Ok(Self {
            shapes,
            dimension_count: dimensions.len(),
            requests,
            io_size_merge,
            io_size_max,
            lut_chunk_length,
            lut_start,
            number_of_chunks,
            scale_factor: variable.scale_factor(),
            add_offset: variable.add_offset(),
            data_type: variable.data_type(),
            compression: variable.compression(),
            bytes_per_element,
            bytes_per_element_compressed,
            output_len,
            chunk_buffer_size,
        })
    }

    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    pub fn dimensions(&self) -> &[usize] {
        &self.shapes[..self.dimension_count]
    }

    pub fn chunks(&self) -> &[usize] {
        &self.shapes[self.dimension_count..]
    }

    /// Number of output elements, including any caller-requested cube padding.
    pub fn output_len(&self) -> usize {
        self.output_len
    }

    /// Logical byte length of the aligned decode scratch buffer.
    pub fn chunk_buffer_size(&self) -> usize {
        self.chunk_buffer_size
    }

    pub fn make_chunk_buffer(&self) -> CodecBuffer {
        CodecBuffer::new(self.chunk_buffer_size())
    }

    /// Iterates the minimal lookup-table reads for this request.
    pub fn index_reads(&self) -> IndexReads<'_> {
        IndexReads {
            decoder: self,
            next: Some(self.initial_index_read()),
        }
    }

    /// Iterates compressed-data reads described by one lookup-table read.
    pub fn data_reads<'a>(&'a self, index: &IndexRead, index_data: &'a [u8]) -> DataReads<'a> {
        DataReads {
            decoder: self,
            index_data,
            index_range: index.index_range.clone(),
            next_chunk: index.chunk_range.clone(),
            done: false,
        }
    }

    /// Decodes an exact compressed batch into a typed output cube.
    pub fn decode_chunks<T: ArrayElement>(
        &self,
        chunks: Range<usize>,
        data: &[u8],
        output: &mut [T],
        scratch: &mut CodecBuffer,
    ) -> Result<(), Error> {
        if T::DATA_TYPE != self.data_type {
            return Err(Error::DataTypeMismatch);
        }
        if output.len() != self.output_len() {
            return Err(Error::BufferSize {
                required: self.output_len(),
                actual: output.len(),
            });
        }
        if scratch.len() != self.chunk_buffer_size() {
            return Err(Error::BufferSize {
                required: self.chunk_buffer_size(),
                actual: scratch.len(),
            });
        }
        if chunks.start > chunks.end || chunks.end > self.number_of_chunks {
            return Err(Error::OutOfBounds);
        }

        let single_chunk_batch = chunks.len() == 1
            && self
                .requests
                .iter()
                .zip(self.chunks())
                .all(|(request, &chunk)| request.read_count <= chunk);
        let mut position = 0usize;
        for chunk_index in chunks {
            if position >= data.len() {
                return Err(Error::DecompressedSizeMismatch);
            }
            // SAFETY: `output` is a correctly aligned slice of the matching
            // sealed primitive type; scratch alignment and exact lengths are
            // enforced above. Shape validation in `new` bounds every write.
            let consumed = unsafe {
                self.decode_chunk(
                    chunk_index,
                    &data[position..],
                    output.as_mut_ptr().cast::<u8>(),
                    scratch.as_bytes_mut().as_mut_ptr(),
                    single_chunk_batch,
                )
            }?;
            position = position.checked_add(consumed).ok_or(Error::SizeOverflow)?;
        }
        if position != data.len() {
            return Err(Error::DecompressedSizeMismatch);
        }
        Ok(())
    }

    fn initial_index_read(&self) -> IndexRead {
        initial_index_read_state(self)
    }

    fn next_index_read(&self, state: &mut IndexRead) -> bool {
        next_index_read_state(self, state)
    }

    unsafe fn decode_chunk(
        &self,
        chunk_index: usize,
        data: &[u8],
        output: *mut u8,
        scratch: *mut u8,
        single_chunk_batch: bool,
    ) -> Result<usize, Error> {
        decode_chunk_state(self, chunk_index, data, output, scratch, single_chunk_batch)
    }
}

#[inline(always)]
pub(crate) fn next_index_read_state<S: DecoderState + ?Sized>(
    decoder: &S,
    state: &mut IndexRead,
) -> bool {
    if state.next_chunk.start >= state.next_chunk.end {
        return false;
    }
    state.chunk_range = state.next_chunk.clone();
    state.index_range.start = state.next_chunk.start;
    let mut chunk_index = state.next_chunk.start;
    let compressed_lut = decoder.lut_chunk_length() > 1;
    let elements_per_lut = if compressed_lut {
        LUT_CHUNK_COUNT as usize
    } else {
        1
    };
    let lut_chunk_len = if compressed_lut {
        decoder.lut_chunk_length()
    } else {
        size_of::<u64>()
    };
    let align_start = usize::from(!compressed_lut && state.index_range.start != 0);
    let align_end = usize::from(compressed_lut);
    let read_start = (state.next_chunk.start - align_start) / elements_per_lut * lut_chunk_len;

    loop {
        let max_read = decoder.io_size_max() / lut_chunk_len * elements_per_lut;
        let remaining = state.next_chunk.end - state.next_chunk.start;
        let increment = 1usize.max(max_read.saturating_sub(1).min(remaining.saturating_sub(1)));
        if state.next_chunk.start + increment >= state.next_chunk.end {
            if !next_chunk_position_state(decoder, &mut state.next_chunk) {
                break;
            }
            let read_end_next =
                (state.next_chunk.start + align_end).div_ceil(elements_per_lut) * lut_chunk_len;
            let read_start_next = read_end_next - lut_chunk_len;
            let read_end_previous = chunk_index / elements_per_lut * lut_chunk_len;
            if read_end_next - read_start > decoder.io_size_max()
                || read_start_next - read_end_previous > decoder.io_size_merge()
            {
                break;
            }
        } else {
            let read_end_next =
                (state.next_chunk.start + increment + align_end) / elements_per_lut * lut_chunk_len;
            if read_end_next - read_start > decoder.io_size_max() {
                state.next_chunk.start += 1;
                break;
            }
            state.next_chunk.start += increment;
        }
        chunk_index = state.next_chunk.start;
    }
    let read_end = ((chunk_index + align_end) / elements_per_lut + 1) * lut_chunk_len;
    state.offset = decoder.lut_start() + read_start as u64;
    state.count = read_end - read_start;
    state.index_range.end = chunk_index + 1;
    true
}

#[inline(always)]
pub(crate) fn initial_index_read_state<S: DecoderState + ?Sized>(decoder: &S) -> IndexRead {
    let mut chunk_start = 0usize;
    let mut chunk_end = 1usize;
    for index in 0..decoder.dimension_count() {
        let dimension = decoder.dimension(index);
        let chunk = decoder.chunk(index);
        let read_offset = decoder.read_offset(index);
        let read_count = decoder.read_count(index);
        let chunk_lower = read_offset / chunk;
        let chunk_upper = (read_offset + read_count).div_ceil(chunk);
        let chunk_count = chunk_upper - chunk_lower;
        let number = dimension.div_ceil(chunk);
        chunk_start = chunk_start * number + chunk_lower;
        chunk_end = if read_count == dimension {
            chunk_end * number
        } else {
            chunk_start + chunk_count
        };
    }
    IndexRead {
        offset: 0,
        count: 0,
        index_range: 0..0,
        chunk_range: 0..0,
        next_chunk: chunk_start..chunk_end,
    }
}

#[inline(always)]
pub(crate) fn next_chunk_position_state<S: DecoderState + ?Sized>(
    decoder: &S,
    chunk_index: &mut Range<usize>,
) -> bool {
    let mut rolling = 1usize;
    let mut linear_count = 1usize;
    let mut linear = true;
    for index in (0..decoder.dimension_count()).rev() {
        let dimension = decoder.dimension(index);
        let chunk = decoder.chunk(index);
        let read_count = decoder.read_count(index);
        let number = dimension.div_ceil(chunk);
        let chunk_lower = decoder.read_offset(index) / chunk;
        let chunk_upper = (decoder.read_offset(index) + read_count).div_ceil(chunk);
        let count = chunk_upper - chunk_lower;
        chunk_index.start += rolling;
        if index == decoder.dimension_count() - 1 && dimension != read_count {
            linear_count = count;
            linear = false;
        }
        if linear && dimension == read_count {
            linear_count *= number;
        } else {
            linear = false;
        }
        let position = (chunk_index.start / rolling) % number;
        if position != chunk_upper && position != 0 {
            break;
        }
        chunk_index.start -= count * rolling;
        rolling *= number;
        if index == 0 {
            chunk_index.end = chunk_index.start;
            return false;
        }
    }
    chunk_index.end = chunk_index.start + linear_count;
    true
}

/// Shared chunk decode kernel used by the native API and the C adapter.
///
/// # Safety
///
/// `output` must address the validated output cube, and `scratch` must address
/// an aligned buffer of at least the state-reported chunk-buffer size. The
/// input, output, and scratch regions must not alias.
pub(crate) unsafe fn decode_chunk_state<S: DecoderState + ?Sized>(
    decoder: &S,
    chunk_index: usize,
    data: &[u8],
    output: *mut u8,
    scratch: *mut u8,
    single_chunk_batch: bool,
) -> Result<usize, Error> {
    let mut rolling = 1usize;
    let mut rolling_chunk = 1usize;
    let mut rolling_cube = 1usize;
    let mut source_position = 0isize;
    let mut output_position = 0isize;
    let mut linear_count = 1isize;
    let mut linear = true;
    let mut last_length = 0usize;
    let mut no_data = false;

    for index in (0..decoder.dimension_count()).rev() {
        let dimension = decoder.dimension(index);
        let chunk = decoder.chunk(index);
        let read_offset = decoder.read_offset(index);
        let read_count = decoder.read_count(index);
        let cube_offset = decoder.cube_offset(index);
        let cube_dimension = decoder.cube_dimension(index);
        let number = dimension.div_ceil(chunk);
        let chunk_position = (chunk_index / rolling) % number;
        let global_start = chunk_position * chunk;
        let global_end = ((chunk_position + 1) * chunk).min(dimension);
        let length = global_end - global_start;
        let clamped_start = global_start.max(read_offset);
        let clamped_end = global_end.min(read_offset + read_count);
        let local_start = clamped_start - global_start;
        let read_length = clamped_end.saturating_sub(clamped_start);
        if read_offset + read_count <= global_start || read_offset >= global_end {
            no_data = true;
        }
        if index == decoder.dimension_count() - 1 {
            last_length = length;
        }
        let output_local = global_start
            .wrapping_sub(read_offset)
            .wrapping_add(local_start)
            + cube_offset;
        source_position += (rolling_chunk * local_start) as isize;
        output_position += (rolling_cube * output_local) as isize;
        if index == decoder.dimension_count() - 1
            && !(read_length == length && read_count == length && cube_dimension == length)
        {
            linear_count = read_length as isize;
            linear = false;
        }
        if linear && read_length == length && read_count == length && cube_dimension == length {
            linear_count *= length as isize;
        } else {
            linear = false;
        }
        rolling *= number;
        rolling_cube *= cube_dimension;
        rolling_chunk *= length;
    }

    let length_in_chunk = rolling_chunk;
    let expected = crate::bounded::compressed_chunk_len(
        data,
        length_in_chunk,
        decoder.data_type(),
        decoder.compression(),
    )?;
    let consumed = crate::decoder::om_decode_decompress(
        decoder.data_type().ffi(),
        decoder.compression().ffi(),
        data.as_ptr(),
        length_in_chunk as u64,
        scratch,
        single_chunk_batch,
    ) as usize;
    if consumed != expected {
        return Err(Error::DecompressedSizeMismatch);
    }
    if no_data {
        return Ok(consumed);
    }
    crate::decoder::om_decode_filter(
        decoder.data_type().ffi(),
        decoder.compression().ffi(),
        scratch,
        length_in_chunk as u64,
        last_length as u64,
    );

    loop {
        crate::decoder::om_decode_copy(
            decoder.data_type().ffi(),
            decoder.compression().ffi(),
            linear_count as u64,
            decoder.scale_factor(),
            decoder.add_offset(),
            scratch.add(source_position as usize * decoder.bytes_per_element_compressed()),
            output.add(output_position as usize * decoder.bytes_per_element()),
        );
        output_position += linear_count - 1;
        source_position += linear_count - 1;
        rolling = 1;
        rolling_cube = 1;
        rolling_chunk = 1;
        linear_count = 1;
        linear = true;

        for index in (0..decoder.dimension_count()).rev() {
            let dimension = decoder.dimension(index);
            let chunk = decoder.chunk(index);
            let read_offset = decoder.read_offset(index);
            let read_count = decoder.read_count(index);
            let cube_dimension = decoder.cube_dimension(index);
            let number = dimension.div_ceil(chunk);
            let chunk_position = (chunk_index / rolling) % number;
            let global_start = chunk_position * chunk;
            let global_end = ((chunk_position + 1) * chunk).min(dimension);
            let length = global_end - global_start;
            let clamped_start = global_start.max(read_offset);
            let clamped_end = global_end.min(read_offset + read_count);
            let local_end = clamped_end - global_start;
            let read_length = clamped_end.saturating_sub(clamped_start);
            source_position += rolling_chunk as isize;
            output_position += rolling_cube as isize;
            if index == decoder.dimension_count() - 1
                && !(read_length == length && read_count == length && cube_dimension == length)
            {
                linear_count = read_length as isize;
                linear = false;
            }
            if linear && read_length == length && read_count == length && cube_dimension == length {
                linear_count *= length as isize;
            } else {
                linear = false;
            }
            let source_local = (source_position as usize / rolling_chunk) % length;
            if source_local != local_end && source_local != 0 {
                break;
            }
            source_position -= (read_length * rolling_chunk) as isize;
            output_position -= (read_length * rolling_cube) as isize;
            rolling *= number;
            rolling_cube *= cube_dimension;
            rolling_chunk *= length;
            if index == 0 {
                return Ok(consumed);
            }
        }
    }
}

/// Iterator returned by [`Decoder::index_reads`].
pub struct IndexReads<'a> {
    decoder: &'a Decoder,
    next: Option<IndexRead>,
}

impl Iterator for IndexReads<'_> {
    type Item = IndexRead;

    fn next(&mut self) -> Option<Self::Item> {
        let state = self.next.as_mut()?;
        if self.decoder.next_index_read(state) {
            Some(state.clone())
        } else {
            self.next = None;
            None
        }
    }
}

/// Iterator returned by [`Decoder::data_reads`].
pub struct DataReads<'a> {
    decoder: &'a Decoder,
    index_data: &'a [u8],
    index_range: Range<usize>,
    next_chunk: Range<usize>,
    done: bool,
}

impl Iterator for DataReads<'_> {
    type Item = Result<DataRead, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.next_chunk.start >= self.next_chunk.end {
            return None;
        }
        match self.next_data_read() {
            Ok(read) => Some(Ok(read)),
            Err(error) => {
                self.done = true;
                Some(Err(error))
            }
        }
    }
}

impl DataReads<'_> {
    fn next_data_read(&mut self) -> Result<DataRead, Error> {
        next_data_read_state(
            self.decoder,
            &self.index_range,
            &mut self.next_chunk,
            self.index_data,
        )?
        .ok_or(Error::InvalidParameter)
    }
}

#[inline(always)]
pub(crate) fn next_data_read_state<S: DecoderState + ?Sized>(
    decoder: &S,
    index_range: &Range<usize>,
    next_chunk: &mut Range<usize>,
    index_data: &[u8],
) -> Result<Option<DataRead>, Error> {
    if next_chunk.start >= next_chunk.end {
        return Ok(None);
    }
    let mut chunk_index = next_chunk.start;
    let chunk_start = chunk_index;
    if decoder.lut_chunk_length() == 0 {
        let starts_at_zero = index_range.start == 0;
        let leading = usize::from(starts_at_zero);
        let entries = index_range
            .len()
            .checked_add(usize::from(!starts_at_zero))
            .ok_or(Error::SizeOverflow)?;
        let required = entries.checked_mul(8).ok_or(Error::SizeOverflow)?;
        if index_data.len() < required {
            return Err(Error::OutOfBounds);
        }
        let load = |position: usize| -> Result<u64, Error> {
            let byte_offset = position.checked_mul(8).ok_or(Error::SizeOverflow)?;
            // SAFETY: the complete legacy LUT span was checked above. Entries
            // are native-endian u64 values and may be unaligned in the file.
            Ok(unsafe {
                index_data
                    .as_ptr()
                    .add(byte_offset)
                    .cast::<u64>()
                    .read_unaligned()
            })
        };
        let start_position = if starts_at_zero && chunk_index == 0 {
            0
        } else {
            let read_position = chunk_index - index_range.start - leading;
            load(read_position)?
        };
        let mut end_position = start_position;
        loop {
            let position = next_chunk.start + 1 - index_range.start - leading;
            let data_end = load(position)?;
            let span = data_end
                .checked_sub(start_position)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or(Error::OutOfBounds)?;
            let gap = data_end
                .checked_sub(end_position)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or(Error::OutOfBounds)?;
            if start_position != end_position
                && (span > decoder.io_size_max() || gap > decoder.io_size_merge())
            {
                break;
            }
            end_position = data_end;
            chunk_index = next_chunk.start;
            if next_chunk.start + 1 >= next_chunk.end {
                if !next_chunk_position_state(decoder, next_chunk) {
                    break;
                }
            } else {
                next_chunk.start += 1;
            }
            if next_chunk.start >= index_range.end {
                *next_chunk = 0..0;
                break;
            }
        }
        let data_start = u64::try_from(decoder.number_of_chunks())
            .ok()
            .and_then(|count| count.checked_mul(8))
            .and_then(|bytes| 40u64.checked_add(bytes))
            .ok_or(Error::SizeOverflow)?;
        return Ok(Some(DataRead {
            offset: start_position
                .checked_add(data_start)
                .ok_or(Error::SizeOverflow)?,
            count: end_position
                .checked_sub(start_position)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or(Error::OutOfBounds)?,
            chunks: chunk_start..chunk_index + 1,
        }));
    }

    let mut lut_values = [0u64; LUT_CHUNK_COUNT as usize];
    let lut_chunk_length = decoder.lut_chunk_length();
    let mut lut_chunk = chunk_index / LUT_CHUNK_COUNT as usize;
    let lut_offset = (index_range.start / LUT_CHUNK_COUNT as usize)
        .checked_mul(lut_chunk_length)
        .ok_or(Error::SizeOverflow)?;
    decode_lut_chunk(
        index_data,
        &mut lut_values,
        lut_chunk,
        lut_offset,
        lut_chunk_length,
        decoder.number_of_chunks(),
    )?;
    let start_position = lut_values[chunk_index % LUT_CHUNK_COUNT as usize];
    let mut end_position = start_position;
    loop {
        let next_lut_chunk = (next_chunk.start + 1) / LUT_CHUNK_COUNT as usize;
        if next_lut_chunk != lut_chunk {
            decode_lut_chunk(
                index_data,
                &mut lut_values,
                next_lut_chunk,
                lut_offset,
                lut_chunk_length,
                decoder.number_of_chunks(),
            )?;
            lut_chunk = next_lut_chunk;
        }
        let data_end = lut_values[(next_chunk.start + 1) % LUT_CHUNK_COUNT as usize];
        let span = data_end
            .checked_sub(start_position)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or(Error::OutOfBounds)?;
        let gap = data_end
            .checked_sub(end_position)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or(Error::OutOfBounds)?;
        if start_position != end_position
            && (span > decoder.io_size_max() || gap > decoder.io_size_merge())
        {
            break;
        }
        end_position = data_end;
        chunk_index = next_chunk.start;
        if chunk_index + 1 >= next_chunk.end {
            if !next_chunk_position_state(decoder, next_chunk) {
                break;
            }
        } else {
            next_chunk.start += 1;
        }
        if next_chunk.start >= index_range.end {
            *next_chunk = 0..0;
            break;
        }
    }
    Ok(Some(DataRead {
        offset: start_position,
        count: end_position
            .checked_sub(start_position)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or(Error::OutOfBounds)?,
        chunks: chunk_start..chunk_index + 1,
    }))
}

fn decode_lut_chunk(
    data: &[u8],
    output: &mut [u64; LUT_CHUNK_COUNT as usize],
    chunk: usize,
    base_offset: usize,
    chunk_length: usize,
    number_of_chunks: usize,
) -> Result<(), Error> {
    let first = chunk
        .checked_mul(LUT_CHUNK_COUNT as usize)
        .ok_or(Error::SizeOverflow)?;
    let after = chunk
        .checked_add(1)
        .and_then(|value| value.checked_mul(LUT_CHUNK_COUNT as usize))
        .ok_or(Error::SizeOverflow)?
        .min(number_of_chunks.checked_add(1).ok_or(Error::SizeOverflow)?);
    let count = after.checked_sub(first).ok_or(Error::OutOfBounds)?;
    let absolute = chunk.checked_mul(chunk_length).ok_or(Error::SizeOverflow)?;
    let start = absolute
        .checked_sub(base_offset)
        .ok_or(Error::OutOfBounds)?;
    let end = start.checked_add(chunk_length).ok_or(Error::SizeOverflow)?;
    if end > data.len() || count > output.len() {
        return Err(Error::OutOfBounds);
    }
    // SAFETY: the compressed slot is fully inside `data`; `output` is aligned
    // and contains the exact maximum of 64 elements expected by the kernel.
    unsafe {
        crate::vp4::p4nddec64(data.as_ptr().add(start), count, output.as_mut_ptr());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{array_variable_size, write_array_variable, ArrayMetadata, Encoder};

    fn variable(
        dimensions: &[usize],
        chunks: &[usize],
        data_type: DataType,
        compression: Compression,
        lut_size: u64,
        lut_offset: u64,
    ) -> Variable {
        let metadata = ArrayMetadata {
            name: b"test",
            children: &[],
            data_type,
            compression,
            scale_factor: 1.0,
            add_offset: 0.0,
            dimensions,
            chunks,
            lut_size,
            lut_offset,
        };
        let mut bytes = vec![0; array_variable_size(4, 0, dimensions.len()).unwrap()];
        write_array_variable(&mut bytes, metadata).unwrap();
        Variable::parse(bytes).unwrap()
    }

    #[test]
    fn native_encode_decode_round_trip_uses_only_safe_types() {
        let dimensions = [8, 8];
        let chunks = [8, 8];
        let input: Vec<f32> = (0..64).map(|value| value as f32 - 17.0).collect();
        let encoder = Encoder::new(
            &dimensions,
            &chunks,
            Compression::PforDelta2dInt16,
            DataType::FloatArray,
            1.0,
            0.0,
        )
        .unwrap();
        let mut compressed = vec![0; encoder.compressed_chunk_buffer_size()];
        let mut encode_scratch = encoder.make_chunk_buffer();
        let written = encoder
            .compress_chunk(
                &input,
                &dimensions,
                &[0, 0],
                &dimensions,
                0,
                0,
                &mut compressed,
                &mut encode_scratch,
            )
            .unwrap();
        compressed.truncate(written);

        let variable = variable(
            &dimensions,
            &chunks,
            DataType::FloatArray,
            Compression::PforDelta2dInt16,
            32,
            0,
        );
        let decoder = Decoder::new(&variable, &[0..8, 0..8], None, None, 1024, 1024).unwrap();
        let mut output = vec![0.0f32; decoder.output_len()];
        let mut decode_scratch = decoder.make_chunk_buffer();
        decoder
            .decode_chunks(0..1, &compressed, &mut output, &mut decode_scratch)
            .unwrap();
        assert_eq!(output, input);
    }

    #[test]
    fn native_decoder_rejects_bad_shapes_and_exact_buffers() {
        let variable = variable(
            &[8, 8],
            &[4, 4],
            DataType::Int16Array,
            Compression::PforDelta2d,
            32,
            0,
        );
        assert_eq!(
            Decoder::new(&variable, &[0..8], None, None, 1, 1024).unwrap_err(),
            Error::InvalidDimensions
        );
        assert_eq!(
            Decoder::new(&variable, &[8..8, 0..8], None, None, 1, 1024).unwrap_err(),
            Error::InvalidReadOffset
        );
    }

    #[test]
    fn native_decoder_rejects_overflow_sized_plans() {
        let variable = variable(
            &[usize::MAX],
            &[usize::MAX],
            DataType::DoubleArray,
            Compression::PforDelta2d,
            32,
            0,
        );
        assert_eq!(
            Decoder::new(
                &variable,
                &[0..usize::MAX],
                None,
                None,
                usize::MAX,
                usize::MAX,
            )
            .unwrap_err(),
            Error::SizeOverflow
        );
    }

    #[test]
    fn legacy_lut_planning_uses_each_end_offset_once() {
        let decoder = Decoder {
            shapes: vec![256, 256, 128, 128],
            dimension_count: 2,
            requests: vec![
                AxisRequest {
                    read_offset: 80,
                    read_count: 96,
                    cube_offset: 0,
                    cube_dimension: 96,
                },
                AxisRequest {
                    read_offset: 72,
                    read_count: 96,
                    cube_offset: 0,
                    cube_dimension: 96,
                },
            ],
            io_size_merge: usize::MAX,
            io_size_max: usize::MAX,
            lut_chunk_length: 0,
            lut_start: 40,
            number_of_chunks: 4,
            scale_factor: 1.0,
            add_offset: 0.0,
            data_type: DataType::Int16Array,
            compression: Compression::PforDelta2d,
            bytes_per_element: 2,
            bytes_per_element_compressed: 2,
            output_len: 96 * 96,
            chunk_buffer_size: 128 * 128 * 2,
        };
        let index_data = [100u64, 200, 300, 400]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect::<Vec<_>>();
        let mut next_chunk = 0..2;
        let read = next_data_read_state(&decoder, &(0..4), &mut next_chunk, &index_data)
            .unwrap()
            .unwrap();
        assert_eq!(read.chunks, 0..4);
        assert_eq!(read.count, 400);
        assert_eq!(next_chunk, 0..0);
    }

    #[test]
    fn legacy_lut_planning_rejects_decreasing_and_overflowing_offsets() {
        let decoder = Decoder {
            shapes: vec![2, 1],
            dimension_count: 1,
            requests: vec![AxisRequest {
                read_offset: 0,
                read_count: 2,
                cube_offset: 0,
                cube_dimension: 2,
            }],
            io_size_merge: usize::MAX,
            io_size_max: usize::MAX,
            lut_chunk_length: 0,
            lut_start: 40,
            number_of_chunks: 2,
            scale_factor: 1.0,
            add_offset: 0.0,
            data_type: DataType::Int16Array,
            compression: Compression::PforDelta2d,
            bytes_per_element: 2,
            bytes_per_element_compressed: 2,
            output_len: 2,
            chunk_buffer_size: 2,
        };
        let index = decoder.index_reads().next().unwrap();

        let decreasing = [10u64, 9]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect::<Vec<_>>();
        assert_eq!(
            decoder
                .data_reads(&index, &decreasing)
                .next()
                .unwrap()
                .unwrap_err(),
            Error::OutOfBounds
        );

        let overflowing = [u64::MAX - 39, u64::MAX]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect::<Vec<_>>();
        let mut second_chunk = 1..2;
        assert_eq!(
            next_data_read_state(&decoder, &(1..2), &mut second_chunk, &overflowing).unwrap_err(),
            Error::SizeOverflow
        );
    }
}
