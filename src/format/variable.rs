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
        self.0
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
    }
}

/// Validated metadata borrowing its backing bytes, without raw pointers or copies.
///
/// Parsing establishes all accessor bounds. File offsets refer to external file
/// data and must still be checked against the file length by the I/O layer.
#[derive(Clone, Copy, Debug)]
pub struct VariableView<'a> {
    bytes: &'a [u8],
    fields: Fields,
}

/// Validated metadata independent of the storage used to fetch it.
#[derive(Debug)]
pub struct OwnedVariable {
    bytes: Vec<u8>,
    fields: Fields,
}

impl TryFrom<Vec<u8>> for OwnedVariable {
    type Error = Error;

    /// Validate a record in place and keep its allocation, excluding any trailing bytes.
    fn try_from(mut bytes: Vec<u8>) -> Result<Self, Error> {
        let view = VariableView::parse(&bytes)?;
        let fields = view.fields;
        bytes.truncate(view.bytes.len());
        Ok(Self { bytes, fields })
    }
}

impl OwnedVariable {
    pub fn view(&self) -> VariableView<'_> {
        VariableView {
            bytes: &self.bytes,
            fields: self.fields,
        }
    }
}

// All offsets are established by the same bounded parser. Copying the
// record needs no pointer fixups or repeat validation.
#[derive(Clone, Copy, Debug)]
struct Fields {
    data_type: DataType,
    compression: Compression,
    name: Span,
    dimensions: Span,
    chunks: Span,
    child_sizes: Span,
    child_offsets: Span,
    scalar: Option<Span>,
    scale_factor: f32,
    add_offset: f32,
    lut: Option<(u64, u64)>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Span(usize, usize);

impl Span {
    fn get(self, bytes: &[u8]) -> &[u8] {
        &bytes[self.0..self.1]
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn span(&mut self, len: usize) -> Result<Span, Error> {
        if len > self.bytes.len() - self.pos {
            return Err(Error::ERROR_OUT_OF_BOUND_READ);
        }
        let start = self.pos;
        self.pos += len;
        Ok(Span(start, self.pos))
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], Error> {
        Ok(self.span(len)?.get(self.bytes))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("eight bytes"),
        ))
    }

    fn integers(&mut self, count: u64) -> Result<Span, Error> {
        let bytes = count
            .checked_mul(8)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(Error::ERROR_OUT_OF_BOUND_READ)?;
        self.span(bytes)
    }
}

impl<'a> VariableView<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let prefix = bytes.get(..3).ok_or(Error::ERROR_NOT_AN_OM_FILE)?;
        let mut cursor = Cursor { bytes, pos: 0 };
        if super::header_type(prefix) == crate::OmHeaderType_t::OM_HEADER_LEGACY {
            let header = cursor.take(super::record::PREFIX)?;
            let compression = if header[2] == 1 {
                Compression::COMPRESSION_PFOR_DELTA2D_INT16
            } else {
                Compression::try_from(header[3])
                    .map_err(|_| Error::ERROR_INVALID_COMPRESSION_TYPE)?
            };
            let dimensions = cursor.integers(2)?;
            let chunks = cursor.integers(2)?;
            Self::validate_dimensions(bytes, dimensions, chunks)?;
            return Ok(Self {
                bytes: &bytes[..cursor.pos],
                fields: Fields {
                    data_type: DataType::DATA_TYPE_FLOAT_ARRAY,
                    compression,
                    name: Span::default(),
                    dimensions,
                    chunks,
                    child_sizes: Span::default(),
                    child_offsets: Span::default(),
                    scalar: None,
                    scale_factor: f32::from_le_bytes(header[4..8].try_into().expect("four bytes")),
                    add_offset: 0.0,
                    lut: None,
                },
            });
        }

        let header = cursor.take(super::record::PREFIX)?;
        let data_type =
            DataType::try_from(header[0]).map_err(|_| Error::ERROR_INVALID_DATA_TYPE)?;
        let compression =
            Compression::try_from(header[1]).map_err(|_| Error::ERROR_INVALID_COMPRESSION_TYPE)?;
        let name_length = u16::from_le_bytes(header[2..4].try_into().expect("two bytes")) as usize;
        let children = u32::from_le_bytes(header[4..8].try_into().expect("four bytes")) as u64;
        let is_array = super::record::is_array(header[0]);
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
        for (size, offset) in U64Values(child_sizes.get(bytes))
            .iter()
            .zip(U64Values(child_offsets.get(bytes)).iter())
        {
            offset
                .checked_add(size)
                .ok_or(Error::ERROR_OUT_OF_BOUND_READ)?;
        }
        let dimensions = cursor.integers(dimension_count)?;
        let chunks = cursor.integers(dimension_count)?;
        Self::validate_dimensions(bytes, dimensions, chunks)?;
        let scalar = if is_array {
            None
        } else {
            let length = if data_type == DataType::DATA_TYPE_STRING {
                usize::try_from(cursor.u64()?).map_err(|_| Error::ERROR_OUT_OF_BOUND_READ)?
            } else {
                data_type
                    .fixed_scalar_size()
                    .ok_or(Error::ERROR_INVALID_DATA_TYPE)?
            };
            Some(cursor.span(length)?)
        };
        let name = cursor.span(name_length)?;
        Ok(Self {
            bytes: &bytes[..cursor.pos],
            fields: Fields {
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
            },
        })
    }

    fn validate_dimensions(bytes: &[u8], dimensions: Span, chunks: Span) -> Result<(), Error> {
        for (dimension, chunk) in U64Values(dimensions.get(bytes))
            .iter()
            .zip(U64Values(chunks.get(bytes)).iter())
        {
            super::check_axis(dimension, chunk)?;
        }
        Ok(())
    }

    /// Copy just the validated record, excluding any trailing bytes.
    pub fn try_to_owned(self) -> Result<OwnedVariable, std::collections::TryReserveError> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.bytes.len())?;
        bytes.extend_from_slice(self.bytes);
        Ok(OwnedVariable {
            bytes,
            fields: self.fields,
        })
    }

    pub fn child(self, index: usize) -> Option<super::FileRange> {
        Some(super::FileRange::new(
            self.child_offsets().get(index)?,
            self.child_sizes().get(index)?,
        ))
    }

    pub fn data_type(self) -> DataType {
        self.fields.data_type
    }
    pub fn compression(self) -> Compression {
        self.fields.compression
    }
    /// Names are raw bytes; UTF-8 validation is a consumer policy.
    pub fn name(self) -> &'a [u8] {
        self.fields.name.get(self.bytes)
    }
    pub fn dimensions(self) -> U64Values<'a> {
        U64Values(self.fields.dimensions.get(self.bytes))
    }
    pub fn chunks(self) -> U64Values<'a> {
        U64Values(self.fields.chunks.get(self.bytes))
    }
    pub fn child_sizes(self) -> U64Values<'a> {
        U64Values(self.fields.child_sizes.get(self.bytes))
    }
    pub fn child_offsets(self) -> U64Values<'a> {
        U64Values(self.fields.child_offsets.get(self.bytes))
    }
    pub fn scalar(self) -> Option<&'a [u8]> {
        self.fields.scalar.map(|s| s.get(self.bytes))
    }
    pub fn scale_factor(self) -> f32 {
        self.fields.scale_factor
    }
    pub fn add_offset(self) -> f32 {
        self.fields.add_offset
    }
    /// V3 LUT (file offset, byte length); legacy files use an implicit LUT.
    pub fn lut(self) -> Option<(u64, u64)> {
        self.fields.lut
    }
}

#[test]
fn owned_record_excludes_trailing_bytes() {
    // One f32 array with two axes, a child and a three-byte name.
    let mut bytes = [0u8; 91 + 128];
    bytes[..8].copy_from_slice(&[20, 0, 3, 0, 1, 0, 0, 0]);
    bytes[24] = 2;
    for offset in [56, 64, 72, 80] {
        bytes[offset] = 1;
    }
    bytes[91..].fill(0xff);
    let record = VariableView::parse(&bytes).unwrap().try_to_owned().unwrap();
    assert_eq!(record.view().bytes, &bytes[..91]);

    let input = bytes.to_vec();
    let address = input.as_ptr();
    let owned = OwnedVariable::try_from(input).unwrap();
    assert_eq!(owned.view().bytes.as_ptr(), address);
    assert_eq!(owned.view().bytes, record.view().bytes);
    assert_eq!(owned.view().name(), record.view().name());
    assert!(OwnedVariable::try_from(bytes[..90].to_vec()).is_err());
}
