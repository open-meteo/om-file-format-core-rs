use crate::common::{OmCompression_t as Compression, OmDataType_t as DataType, OmError_t as Error};

/// A borrowed little-endian integer array. Wire bytes need not be aligned.
#[derive(Clone, Copy, Debug)]
pub struct U64Values<'a>(&'a [u8]);

impl<'a> U64Values<'a> {
    pub fn len(self) -> usize {
        self.0.len() / 8
    }

    pub fn is_empty(self) -> bool {
        self.0.is_empty()
    }

    pub fn get(self, index: usize) -> Option<u64> {
        let offset = index.checked_mul(8)?;
        let bytes = self.0.get(offset..offset.checked_add(8)?)?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    }

    pub fn iter(self) -> impl ExactSizeIterator<Item = u64> + 'a {
        self.0.chunks_exact(8).map(|bytes| {
            // chunks_exact establishes the array length; no integer references
            // are constructed into potentially unaligned file storage.
            u64::from_le_bytes(bytes.try_into().expect("eight-byte chunk"))
        })
    }
}

/// Validated metadata borrowing its backing bytes, without raw pointers or copies.
///
/// Parsing establishes all accessor bounds. File offsets refer to external file
/// data and must still be checked against the file length by the I/O layer.
#[derive(Clone, Copy, Debug)]
pub struct VariableView<'a> {
    data_type: DataType,
    compression: Compression,
    name: &'a [u8],
    dimensions: U64Values<'a>,
    chunks: U64Values<'a>,
    child_sizes: U64Values<'a>,
    child_offsets: U64Values<'a>,
    scalar: Option<&'a [u8]>,
    scale_factor: f32,
    add_offset: f32,
    lut: Option<(u64, u64)>,
}

struct Cursor<'a> {
    remaining: &'a [u8],
}

impl<'a> Cursor<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], Error> {
        let result = self
            .remaining
            .get(..length)
            .ok_or(Error::ERROR_OUT_OF_BOUND_READ)?;
        self.remaining = &self.remaining[length..];
        Ok(result)
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("eight bytes"),
        ))
    }

    fn integers(&mut self, count: u64) -> Result<U64Values<'a>, Error> {
        let bytes = count
            .checked_mul(8)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(Error::ERROR_OUT_OF_BOUND_READ)?;
        Ok(U64Values(self.take(bytes)?))
    }
}

impl<'a> VariableView<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let prefix = bytes.get(..3).ok_or(Error::ERROR_NOT_AN_OM_FILE)?;
        let mut cursor = Cursor { remaining: bytes };
        if prefix[..2] == *b"OM" && matches!(prefix[2], 1 | 2) {
            let header = cursor.take(8)?;
            let compression = if header[2] == 1 {
                Compression::COMPRESSION_PFOR_DELTA2D_INT16
            } else {
                Compression::try_from(header[3])
                    .map_err(|_| Error::ERROR_INVALID_COMPRESSION_TYPE)?
            };
            let dimensions = cursor.integers(2)?;
            let chunks = cursor.integers(2)?;
            Self::validate_dimensions(dimensions, chunks)?;
            return Ok(Self {
                data_type: DataType::DATA_TYPE_FLOAT_ARRAY,
                compression,
                name: &[],
                dimensions,
                chunks,
                child_sizes: U64Values(&[]),
                child_offsets: U64Values(&[]),
                scalar: None,
                scale_factor: f32::from_le_bytes(header[4..8].try_into().expect("four bytes")),
                add_offset: 0.0,
                lut: None,
            });
        }

        let header = cursor.take(8)?;
        let data_type =
            DataType::try_from(header[0]).map_err(|_| Error::ERROR_INVALID_DATA_TYPE)?;
        let compression =
            Compression::try_from(header[1]).map_err(|_| Error::ERROR_INVALID_COMPRESSION_TYPE)?;
        let name_length = u16::from_le_bytes(header[2..4].try_into().expect("two bytes")) as usize;
        let children = u32::from_le_bytes(header[4..8].try_into().expect("four bytes")) as u64;
        let is_array = (DataType::DATA_TYPE_INT8_ARRAY as u8
            ..=DataType::DATA_TYPE_DOUBLE_ARRAY as u8)
            .contains(&header[0]);
        let (dimension_count, scale_factor, add_offset, lut) = if is_array {
            let lut_size = cursor.u64()?;
            let lut_offset = cursor.u64()?;
            lut_offset
                .checked_add(lut_size)
                .ok_or(Error::ERROR_OUT_OF_BOUND_READ)?;
            let count = cursor.u64()?;
            let scale = f32::from_le_bytes(cursor.take(4)?.try_into().expect("four bytes"));
            let offset = f32::from_le_bytes(cursor.take(4)?.try_into().expect("four bytes"));
            if count == 0 {
                return Err(Error::ERROR_INVALID_DIMENSIONS);
            }
            (count, scale, offset, Some((lut_offset, lut_size)))
        } else {
            (0, 1.0, 0.0, None)
        };
        let child_sizes = cursor.integers(children)?;
        let child_offsets = cursor.integers(children)?;
        for (size, offset) in child_sizes.iter().zip(child_offsets.iter()) {
            offset
                .checked_add(size)
                .ok_or(Error::ERROR_OUT_OF_BOUND_READ)?;
        }
        let dimensions = cursor.integers(dimension_count)?;
        let chunks = cursor.integers(dimension_count)?;
        Self::validate_dimensions(dimensions, chunks)?;
        let scalar = if is_array {
            None
        } else {
            let length = match data_type {
                DataType::DATA_TYPE_NONE => 0,
                DataType::DATA_TYPE_INT8 | DataType::DATA_TYPE_UINT8 => 1,
                DataType::DATA_TYPE_INT16 | DataType::DATA_TYPE_UINT16 => 2,
                DataType::DATA_TYPE_INT32
                | DataType::DATA_TYPE_UINT32
                | DataType::DATA_TYPE_FLOAT => 4,
                DataType::DATA_TYPE_INT64
                | DataType::DATA_TYPE_UINT64
                | DataType::DATA_TYPE_DOUBLE => 8,
                DataType::DATA_TYPE_STRING => {
                    usize::try_from(cursor.u64()?).map_err(|_| Error::ERROR_OUT_OF_BOUND_READ)?
                }
                _ => return Err(Error::ERROR_INVALID_DATA_TYPE),
            };
            Some(cursor.take(length)?)
        };
        let name = cursor.take(name_length)?;
        Ok(Self {
            data_type,
            compression,
            name,
            dimensions,
            chunks,
            child_sizes,
            child_offsets,
            scalar,
            scale_factor,
            add_offset,
            lut,
        })
    }

    fn validate_dimensions(dimensions: U64Values<'_>, chunks: U64Values<'_>) -> Result<(), Error> {
        for (dimension, chunk) in dimensions.iter().zip(chunks.iter()) {
            if dimension == 0 {
                return Err(Error::ERROR_INVALID_DIMENSIONS);
            }
            if chunk == 0 || chunk > dimension {
                return Err(Error::ERROR_INVALID_CHUNK_DIMENSIONS);
            }
        }
        Ok(())
    }

    pub fn data_type(self) -> DataType {
        self.data_type
    }
    pub fn compression(self) -> Compression {
        self.compression
    }
    /// Names are raw bytes; UTF-8 validation is a consumer policy.
    pub fn name(self) -> &'a [u8] {
        self.name
    }
    pub fn dimensions(self) -> U64Values<'a> {
        self.dimensions
    }
    pub fn chunks(self) -> U64Values<'a> {
        self.chunks
    }
    pub fn child_sizes(self) -> U64Values<'a> {
        self.child_sizes
    }
    pub fn child_offsets(self) -> U64Values<'a> {
        self.child_offsets
    }
    pub fn scalar(self) -> Option<&'a [u8]> {
        self.scalar
    }
    pub fn scale_factor(self) -> f32 {
        self.scale_factor
    }
    pub fn add_offset(self) -> f32 {
        self.add_offset
    }
    /// V3 LUT (file offset, byte length); legacy files use an implicit LUT.
    pub fn lut(self) -> Option<(u64, u64)> {
        self.lut
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn array() -> Vec<u8> {
        let mut bytes = vec![20, 0, 3, 0, 1, 0, 0, 0];
        for value in [16u64, 512, 2] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.extend(1.0f32.to_le_bytes());
        bytes.extend(0.0f32.to_le_bytes());
        for value in [8u64, 256, 100, 200, 10, 20] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.extend(b"abc");
        bytes
    }

    #[test]
    fn metadata_all_truncations_and_unaligned_views() {
        let mut legacy = b"OM\x01\x00".to_vec();
        legacy.extend(2.0f32.to_le_bytes());
        for value in [100u64, 200, 10, 20] {
            legacy.extend(value.to_le_bytes());
        }
        let mut string = vec![11, 4, 1, 0, 0, 0, 0, 0];
        string.extend(3u64.to_le_bytes());
        string.extend(b"abcz");
        for bytes in [legacy, array(), string, vec![0, 4, 0, 0, 0, 0, 0, 0]] {
            assert!(VariableView::parse(&bytes).is_ok());
            for end in 0..bytes.len() {
                let exact = bytes[..end].to_vec().into_boxed_slice();
                assert!(
                    VariableView::parse(&exact).is_err(),
                    "accepted prefix {end}"
                );
            }
            for offset in 0..8 {
                let mut unaligned = vec![0xff; offset];
                unaligned.extend(&bytes);
                assert!(VariableView::parse(&unaligned[offset..]).is_ok());
            }
        }
    }

    #[test]
    fn metadata_accessors_and_overflow() {
        let bytes = array();
        let view = VariableView::parse(&bytes).unwrap();
        assert_eq!(view.name(), b"abc");
        assert_eq!(view.dimensions().iter().collect::<Vec<_>>(), [100, 200]);
        assert_eq!(view.chunks().get(1), Some(20));
        assert_eq!(view.chunks().get(usize::MAX), None);
        assert_eq!(view.child_sizes().get(0), Some(8));
        assert_eq!(view.child_offsets().get(0), Some(256));
        assert_eq!(view.lut(), Some((512, 16)));
        for position in [8, 16, 24, 40, 48] {
            let mut invalid = bytes.clone();
            invalid[position..position + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(VariableView::parse(&invalid).is_err());
        }
        for data_type in [22, 23, 255] {
            let mut invalid = bytes.clone();
            invalid[0] = data_type;
            assert!(VariableView::parse(&invalid).is_err());
        }
        let mut invalid = bytes.clone();
        invalid[1] = 255;
        assert_eq!(
            VariableView::parse(&invalid).unwrap_err(),
            Error::ERROR_INVALID_COMPRESSION_TYPE
        );
    }
}
