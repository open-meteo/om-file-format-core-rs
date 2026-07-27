use core::mem::size_of_val;
use core::slice;

use super::{ArrayElement, CodecBuffer, Compression, DataType, Error};

/// Validated, owned encoder configuration.
///
/// The encoder contains no pointers into caller storage and is therefore
/// naturally `Send + Sync`. Compression itself does not allocate; callers
/// provide one exact scratch buffer and one exact maximum-size output buffer.
#[derive(Clone, Debug)]
pub struct Encoder {
    dimensions: Vec<usize>,
    chunks: Vec<usize>,
    scale_factor: f32,
    add_offset: f32,
    data_type: DataType,
    compression: Compression,
    bytes_per_element: usize,
    bytes_per_element_compressed: usize,
    chunk_count: usize,
    chunk_buffer_size: usize,
    compressed_chunk_buffer_size: usize,
}

impl Encoder {
    /// Creates an encoder for one numeric array.
    ///
    /// ```
    /// use om_file_format_core::api::{Compression, DataType, Encoder};
    ///
    /// let encoder = Encoder::new(
    ///     &[16, 16],
    ///     &[8, 8],
    ///     Compression::PforDelta2dInt16,
    ///     DataType::FloatArray,
    ///     1.0,
    ///     0.0,
    /// )?;
    /// assert_eq!(encoder.chunk_count(), 4);
    /// # Ok::<(), om_file_format_core::api::Error>(())
    /// ```
    pub fn new(
        dimensions: &[usize],
        chunks: &[usize],
        compression: Compression,
        data_type: DataType,
        scale_factor: f32,
        add_offset: f32,
    ) -> Result<Self, Error> {
        if dimensions.is_empty() || dimensions.contains(&0) {
            return Err(Error::InvalidDimensions);
        }
        if dimensions.len() != chunks.len()
            || dimensions
                .iter()
                .zip(chunks)
                .any(|(&dimension, &chunk)| chunk == 0 || chunk > dimension)
        {
            return Err(Error::InvalidChunkDimensions);
        }
        if !data_type.is_array() || data_type == DataType::StringArray {
            return Err(Error::InvalidDataType);
        }

        let bytes_per_element = data_type.element_size().ok_or(Error::InvalidDataType)?;
        let bytes_per_element_compressed = match compression {
            Compression::PforDelta2dInt16 | Compression::PforDelta2dInt16Logarithmic => {
                if data_type != DataType::FloatArray {
                    return Err(Error::InvalidDataType);
                }
                2
            }
            Compression::FpxXor2d => match data_type {
                DataType::FloatArray | DataType::DoubleArray => bytes_per_element,
                _ => return Err(Error::InvalidDataType),
            },
            Compression::PforDelta2d | Compression::None => bytes_per_element,
        };

        let array_buffer_size = checked_product(dimensions)?
            .checked_mul(bytes_per_element)
            .ok_or(Error::SizeOverflow)?;
        let chunk_elements = checked_product(chunks)?;
        let chunk_count =
            dimensions
                .iter()
                .zip(chunks)
                .try_fold(1usize, |total, (&dimension, &chunk)| {
                    total
                        .checked_mul(dimension.div_ceil(chunk))
                        .ok_or(Error::SizeOverflow)
                })?;
        let chunk_buffer_size = chunk_elements
            .checked_mul(bytes_per_element_compressed)
            .ok_or(Error::SizeOverflow)?;
        let compressed_chunk_buffer_size = chunk_elements
            .checked_add(32)
            .and_then(|elements| elements.checked_mul(bytes_per_element_compressed))
            .and_then(|bytes| bytes.checked_add(chunk_elements.div_ceil(256)))
            .ok_or(Error::SizeOverflow)?;
        if array_buffer_size > isize::MAX as usize
            || chunk_buffer_size > isize::MAX as usize
            || compressed_chunk_buffer_size > isize::MAX as usize
        {
            return Err(Error::SizeOverflow);
        }

        Ok(Self {
            dimensions: dimensions.to_vec(),
            chunks: chunks.to_vec(),
            scale_factor,
            add_offset,
            data_type,
            compression,
            bytes_per_element,
            bytes_per_element_compressed,
            chunk_count,
            chunk_buffer_size,
            compressed_chunk_buffer_size,
        })
    }

    pub fn dimensions(&self) -> &[usize] {
        &self.dimensions
    }

    pub fn chunks(&self) -> &[usize] {
        &self.chunks
    }

    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    pub fn compression(&self) -> Compression {
        self.compression
    }

    pub(crate) fn bytes_per_element(&self) -> usize {
        self.bytes_per_element
    }

    pub(crate) fn bytes_per_element_compressed(&self) -> usize {
        self.bytes_per_element_compressed
    }

    pub fn chunk_count(&self) -> usize {
        self.chunk_count
    }

    pub fn chunk_count_in(&self, array_count: &[usize]) -> Result<usize, Error> {
        self.validate_shape_slice(array_count)?;
        array_count
            .iter()
            .zip(&self.chunks)
            .try_fold(1usize, |total, (&count, &chunk)| {
                total
                    .checked_mul(count.div_ceil(chunk))
                    .ok_or(Error::SizeOverflow)
            })
    }

    /// Exact scratch-buffer size required by [`compress_chunk`](Self::compress_chunk).
    pub fn chunk_buffer_size(&self) -> usize {
        self.chunk_buffer_size
    }

    /// Exact maximum output-buffer size accepted by
    /// [`compress_chunk`](Self::compress_chunk).
    pub fn compressed_chunk_buffer_size(&self) -> usize {
        self.compressed_chunk_buffer_size
    }

    /// Allocates correctly aligned, exact-size scratch storage for this encoder.
    pub fn make_chunk_buffer(&self) -> CodecBuffer {
        CodecBuffer::new(self.chunk_buffer_size())
    }

    /// Compresses one chunk from a contiguous n-dimensional source array.
    ///
    /// `output` and `scratch` must have exactly the sizes reported by this
    /// encoder. The returned value is the initialized prefix of `output`.
    pub fn compress_chunk<T: ArrayElement>(
        &self,
        array: &[T],
        array_dimensions: &[usize],
        array_offset: &[usize],
        array_count: &[usize],
        chunk_index: usize,
        chunk_index_in_array: usize,
        output: &mut [u8],
        scratch: &mut CodecBuffer,
    ) -> Result<usize, Error> {
        if T::DATA_TYPE != self.data_type {
            return Err(Error::DataTypeMismatch);
        }
        self.validate_shape_slice(array_dimensions)?;
        self.validate_shape_slice(array_offset)?;
        self.validate_shape_slice(array_count)?;
        let array_elements = checked_product(array_dimensions)?;
        if array.len() != array_elements {
            return Err(Error::BufferSize {
                required: array_elements,
                actual: array.len(),
            });
        }
        for ((&dimension, &offset), &count) in
            array_dimensions.iter().zip(array_offset).zip(array_count)
        {
            if offset.checked_add(count).is_none_or(|end| end > dimension) {
                return Err(Error::OutOfBounds);
            }
        }
        if chunk_index >= self.chunk_count()
            || chunk_index_in_array >= self.chunk_count_in(array_count)?
        {
            return Err(Error::OutOfBounds);
        }
        expect_exact(output, self.compressed_chunk_buffer_size())?;
        if scratch.len() != self.chunk_buffer_size() {
            return Err(Error::BufferSize {
                required: self.chunk_buffer_size(),
                actual: scratch.len(),
            });
        }

        // SAFETY: ArrayElement is sealed to plain numeric primitives. Its
        // complete initialized representation may be viewed as bytes. All
        // shapes and exact output/scratch capacities were validated above.
        let input =
            unsafe { slice::from_raw_parts(array.as_ptr().cast::<u8>(), size_of_val(array)) };
        // SAFETY: `compress_chunk_slices` receives exact validated slices and
        // keeps the architecture kernels behind this private boundary.
        Ok(unsafe {
            crate::encoder::compress_chunk_slices(
                &self.dimensions,
                &self.chunks,
                self.scale_factor,
                self.add_offset,
                self.data_type.ffi(),
                self.compression.ffi(),
                self.bytes_per_element,
                self.bytes_per_element_compressed,
                input,
                array_dimensions,
                array_offset,
                array_count,
                chunk_index,
                chunk_index_in_array,
                output,
                scratch.as_bytes_mut(),
            )
        })
    }

    /// Exact maximum buffer size used by [`compress_lut`](Self::compress_lut).
    pub fn lut_buffer_size(look_up_table: &[u64]) -> Result<usize, Error> {
        if look_up_table.is_empty() {
            return Err(Error::InvalidParameter);
        }
        crate::encoder::lut_buffer_size(look_up_table)
    }

    /// Compresses a complete chunk-offset lookup table.
    pub fn compress_lut(look_up_table: &[u64], output: &mut [u8]) -> Result<usize, Error> {
        let expected = Self::lut_buffer_size(look_up_table)?;
        expect_exact(output, expected)?;
        Ok(crate::encoder::compress_lut_slice(look_up_table, output))
    }

    fn validate_shape_slice(&self, values: &[usize]) -> Result<(), Error> {
        if values.len() != self.dimensions.len() {
            Err(Error::InvalidDimensions)
        } else {
            Ok(())
        }
    }
}

fn checked_product(values: &[usize]) -> Result<usize, Error> {
    values.iter().try_fold(1usize, |total, &value| {
        total.checked_mul(value).ok_or(Error::SizeOverflow)
    })
}

fn expect_exact(actual: &[u8], required: usize) -> Result<(), Error> {
    if actual.len() == required {
        Ok(())
    } else {
        Err(Error::BufferSize {
            required,
            actual: actual.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn native_encoder_is_owned_send_sync_state() {
        assert_send_sync::<Encoder>();
        assert_send_sync::<CodecBuffer>();
        let dimensions = [8, 8];
        let chunks = [4, 4];
        let encoder = Encoder::new(
            &dimensions,
            &chunks,
            Compression::PforDelta2d,
            DataType::Int32Array,
            1.0,
            0.0,
        )
        .unwrap();
        assert_eq!(encoder.dimensions(), dimensions);
        assert_eq!(encoder.chunks(), chunks);
    }

    #[test]
    fn native_encoder_enforces_shapes_types_and_exact_buffers() {
        let encoder = Encoder::new(
            &[4, 4],
            &[4, 4],
            Compression::PforDelta2d,
            DataType::Int32Array,
            1.0,
            0.0,
        )
        .unwrap();
        let input = [0i32; 16];
        let mut scratch = encoder.make_chunk_buffer();
        let mut short_output = vec![0; encoder.compressed_chunk_buffer_size() - 1];
        assert!(matches!(
            encoder.compress_chunk(
                &input,
                &[4, 4],
                &[0, 0],
                &[4, 4],
                0,
                0,
                &mut short_output,
                &mut scratch,
            ),
            Err(Error::BufferSize { .. })
        ));

        let mut output = vec![0; encoder.compressed_chunk_buffer_size()];
        assert_eq!(
            encoder
                .compress_chunk(
                    &[0u32; 16],
                    &[4, 4],
                    &[0, 0],
                    &[4, 4],
                    0,
                    0,
                    &mut output,
                    &mut scratch,
                )
                .unwrap_err(),
            Error::DataTypeMismatch
        );
        assert_eq!(
            encoder
                .compress_chunk(
                    &input,
                    &[4],
                    &[0, 0],
                    &[4, 4],
                    0,
                    0,
                    &mut output,
                    &mut scratch,
                )
                .unwrap_err(),
            Error::InvalidDimensions
        );
    }

    #[test]
    fn native_encoder_rejects_overflow_sized_shapes() {
        assert_eq!(
            Encoder::new(
                &[usize::MAX],
                &[usize::MAX],
                Compression::PforDelta2d,
                DataType::Uint64Array,
                1.0,
                0.0,
            )
            .unwrap_err(),
            Error::SizeOverflow
        );
        assert_eq!(
            Encoder::new(
                &[usize::MAX, 2],
                &[1, 1],
                Compression::PforDelta2d,
                DataType::Uint8Array,
                1.0,
                0.0,
            )
            .unwrap_err(),
            Error::SizeOverflow
        );
    }
}
