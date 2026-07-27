use core::ops::Range;

use super::{Compression, DataType, Error};

pub const HEADER_READ_SIZE: usize = 40;
pub const HEADER_WRITE_SIZE: usize = 3;
pub const TRAILER_SIZE: usize = 24;
const VARIABLE_SIZE: usize = 8;
const ARRAY_VARIABLE_SIZE: usize = 40;

/// The kind of file header at the beginning of an OM file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderKind {
    Legacy,
    Trailer,
}

/// A root-variable location read from an OM trailer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trailer {
    pub root_offset: u64,
    pub root_size: u64,
}

/// An offset/size pair for a child variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Child {
    pub offset: u64,
    pub size: u64,
}

/// Numeric-array metadata used when writing a variable.
#[derive(Clone, Copy, Debug)]
pub struct ArrayMetadata<'a> {
    pub name: &'a [u8],
    pub children: &'a [Child],
    pub data_type: DataType,
    pub compression: Compression,
    pub scale_factor: f32,
    pub add_offset: f32,
    pub dimensions: &'a [usize],
    pub chunks: &'a [usize],
    pub lut_size: u64,
    pub lut_offset: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Legacy,
    Array,
    Scalar,
}

/// Validated, owned OM variable metadata.
///
/// Keeping the bytes owned makes the type naturally `Send + Sync`; returned
/// names, scalar values, dimensions, and children borrow from `self`.
#[derive(Clone, Debug)]
pub struct Variable {
    bytes: Vec<u8>,
    layout: Layout,
    data_type: DataType,
    compression: Compression,
    name: Range<usize>,
    scalar: Option<Range<usize>>,
    children: Range<usize>,
    dimensions: Vec<usize>,
    chunks: Vec<usize>,
    scale_factor: f32,
    add_offset: f32,
    lut_size: u64,
    lut_offset: u64,
}

struct ParsedVariable {
    layout: Layout,
    data_type: DataType,
    compression: Compression,
    name: Range<usize>,
    scalar: Option<Range<usize>>,
    children: Range<usize>,
    dimensions: Vec<usize>,
    chunks: Vec<usize>,
    scale_factor: f32,
    add_offset: f32,
    lut_size: u64,
    lut_offset: u64,
}

#[inline]
fn checked_end(start: usize, length: usize, total: usize) -> Result<usize, Error> {
    let end = start.checked_add(length).ok_or(Error::SizeOverflow)?;
    if end > total {
        return Err(Error::OutOfBounds);
    }
    Ok(end)
}

#[inline]
fn u16_at(bytes: &[u8], offset: usize) -> Result<u16, Error> {
    let end = checked_end(offset, 2, bytes.len())?;
    Ok(u16::from_ne_bytes(
        bytes[offset..end].try_into().expect("exact length"),
    ))
}

#[inline]
fn u32_at(bytes: &[u8], offset: usize) -> Result<u32, Error> {
    let end = checked_end(offset, 4, bytes.len())?;
    Ok(u32::from_ne_bytes(
        bytes[offset..end].try_into().expect("exact length"),
    ))
}

#[inline]
fn u64_at(bytes: &[u8], offset: usize) -> Result<u64, Error> {
    let end = checked_end(offset, 8, bytes.len())?;
    Ok(u64::from_ne_bytes(
        bytes[offset..end].try_into().expect("exact length"),
    ))
}

#[inline]
fn f32_at(bytes: &[u8], offset: usize) -> Result<f32, Error> {
    Ok(f32::from_bits(u32_at(bytes, offset)?))
}

#[inline]
fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_ne_bytes());
}

#[inline]
fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
}

#[inline]
fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
}

/// Classifies the bytes at the start of an OM file.
pub fn header_kind(bytes: &[u8]) -> Result<HeaderKind, Error> {
    if bytes.len() < HEADER_WRITE_SIZE || bytes[0..2] != *b"OM" {
        return Err(Error::NotAnOmFile);
    }
    match bytes[2] {
        1 | 2 => Ok(HeaderKind::Legacy),
        3 => Ok(HeaderKind::Trailer),
        _ => Err(Error::NotAnOmFile),
    }
}

/// Writes the current three-byte OM header into an exact-size buffer.
pub fn write_header(output: &mut [u8]) -> Result<(), Error> {
    if output.len() != HEADER_WRITE_SIZE {
        return Err(Error::BufferSize {
            required: HEADER_WRITE_SIZE,
            actual: output.len(),
        });
    }
    output.copy_from_slice(b"OM\x03");
    Ok(())
}

/// Reads a current OM trailer from an exact-size buffer.
pub fn read_trailer(bytes: &[u8]) -> Result<Trailer, Error> {
    if bytes.len() != TRAILER_SIZE {
        return Err(Error::BufferSize {
            required: TRAILER_SIZE,
            actual: bytes.len(),
        });
    }
    if bytes[0..2] != *b"OM" || bytes[2] != 3 {
        return Err(Error::NotAnOmFile);
    }
    Ok(Trailer {
        root_offset: u64_at(bytes, 8)?,
        root_size: u64_at(bytes, 16)?,
    })
}

/// Writes a current OM trailer into an exact-size buffer.
pub fn write_trailer(output: &mut [u8], trailer: Trailer) -> Result<(), Error> {
    if output.len() != TRAILER_SIZE {
        return Err(Error::BufferSize {
            required: TRAILER_SIZE,
            actual: output.len(),
        });
    }
    output.fill(0);
    output[0..3].copy_from_slice(b"OM\x03");
    put_u64(output, 8, trailer.root_offset);
    put_u64(output, 16, trailer.root_size);
    Ok(())
}

fn scalar_value_size(data_type: DataType, string_size: usize) -> Result<usize, Error> {
    match data_type {
        DataType::String => 8usize.checked_add(string_size).ok_or(Error::SizeOverflow),
        dt if !dt.is_array() => dt.element_size().ok_or(Error::InvalidDataType),
        _ => Err(Error::InvalidDataType),
    }
}

/// Returns the exact encoded size of a scalar variable.
pub fn scalar_variable_size(
    name_len: usize,
    child_count: usize,
    data_type: DataType,
    string_size: usize,
) -> Result<usize, Error> {
    let children = child_count.checked_mul(16).ok_or(Error::SizeOverflow)?;
    VARIABLE_SIZE
        .checked_add(children)
        .and_then(|n| n.checked_add(scalar_value_size(data_type, string_size).ok()?))
        .and_then(|n| n.checked_add(name_len))
        .ok_or(Error::SizeOverflow)
}

fn write_children(output: &mut [u8], offset: usize, children: &[Child]) {
    let offsets = offset + children.len() * 8;
    for (index, child) in children.iter().enumerate() {
        put_u64(output, offset + index * 8, child.size);
        put_u64(output, offsets + index * 8, child.offset);
    }
}

/// Writes scalar metadata and value bytes to an exact-size buffer.
pub fn write_scalar_variable(
    output: &mut [u8],
    name: &[u8],
    children: &[Child],
    data_type: DataType,
    value: &[u8],
) -> Result<(), Error> {
    if name.len() > u16::MAX as usize || children.len() > u32::MAX as usize {
        return Err(Error::InvalidParameter);
    }
    let string_size = usize::from(data_type == DataType::String) * value.len();
    let expected = scalar_variable_size(name.len(), children.len(), data_type, string_size)?;
    if output.len() != expected {
        return Err(Error::BufferSize {
            required: expected,
            actual: output.len(),
        });
    }
    let fixed_value = scalar_value_size(data_type, string_size)?;
    if data_type != DataType::String && value.len() != fixed_value {
        return Err(Error::BufferSize {
            required: fixed_value,
            actual: value.len(),
        });
    }

    output.fill(0);
    output[0] = data_type as u8;
    output[1] = Compression::None as u8;
    put_u16(output, 2, name.len() as u16);
    put_u32(output, 4, children.len() as u32);
    write_children(output, VARIABLE_SIZE, children);
    let value_start = VARIABLE_SIZE + children.len() * 16;
    let value_start_data = if data_type == DataType::String {
        put_u64(output, value_start, value.len() as u64);
        value_start + 8
    } else {
        value_start
    };
    output[value_start_data..value_start_data + value.len()].copy_from_slice(value);
    let name_start = value_start + fixed_value;
    output[name_start..].copy_from_slice(name);
    Ok(())
}

/// Returns the exact encoded size of a numeric-array variable.
pub fn array_variable_size(
    name_len: usize,
    child_count: usize,
    dimension_count: usize,
) -> Result<usize, Error> {
    ARRAY_VARIABLE_SIZE
        .checked_add(child_count.checked_mul(16).ok_or(Error::SizeOverflow)?)
        .and_then(|n| n.checked_add(dimension_count.checked_mul(16)?))
        .and_then(|n| n.checked_add(name_len))
        .ok_or(Error::SizeOverflow)
}

/// Writes numeric-array metadata to an exact-size buffer.
pub fn write_array_variable(output: &mut [u8], metadata: ArrayMetadata<'_>) -> Result<(), Error> {
    if metadata.name.len() > u16::MAX as usize
        || metadata.children.len() > u32::MAX as usize
        || metadata.dimensions.len() != metadata.chunks.len()
        || metadata.dimensions.is_empty()
        || !metadata.data_type.is_array()
    {
        return Err(Error::InvalidParameter);
    }
    for (&dimension, &chunk) in metadata.dimensions.iter().zip(metadata.chunks) {
        if dimension == 0 {
            return Err(Error::InvalidDimensions);
        }
        if chunk == 0 || chunk > dimension {
            return Err(Error::InvalidChunkDimensions);
        }
    }
    let expected = array_variable_size(
        metadata.name.len(),
        metadata.children.len(),
        metadata.dimensions.len(),
    )?;
    if output.len() != expected {
        return Err(Error::BufferSize {
            required: expected,
            actual: output.len(),
        });
    }

    output.fill(0);
    output[0] = metadata.data_type as u8;
    output[1] = metadata.compression as u8;
    put_u16(output, 2, metadata.name.len() as u16);
    put_u32(output, 4, metadata.children.len() as u32);
    put_u64(output, 8, metadata.lut_size);
    put_u64(output, 16, metadata.lut_offset);
    put_u64(
        output,
        24,
        u64::try_from(metadata.dimensions.len()).map_err(|_| Error::SizeOverflow)?,
    );
    output[32..36].copy_from_slice(&metadata.scale_factor.to_bits().to_ne_bytes());
    output[36..40].copy_from_slice(&metadata.add_offset.to_bits().to_ne_bytes());
    write_children(output, ARRAY_VARIABLE_SIZE, metadata.children);
    let dimensions_start = ARRAY_VARIABLE_SIZE + metadata.children.len() * 16;
    let chunks_start = dimensions_start + metadata.dimensions.len() * 8;
    for (index, (&dimension, &chunk)) in metadata.dimensions.iter().zip(metadata.chunks).enumerate()
    {
        put_u64(
            output,
            dimensions_start + index * 8,
            u64::try_from(dimension).map_err(|_| Error::SizeOverflow)?,
        );
        put_u64(
            output,
            chunks_start + index * 8,
            u64::try_from(chunk).map_err(|_| Error::SizeOverflow)?,
        );
    }
    let name_start = chunks_start + metadata.chunks.len() * 8;
    output[name_start..].copy_from_slice(metadata.name);
    Ok(())
}

impl Variable {
    /// Parses and owns one complete variable metadata record.
    pub fn parse(bytes: Vec<u8>) -> Result<Self, Error> {
        let parsed = parse_variable_bytes(&bytes)?;
        Ok(Self {
            bytes,
            layout: parsed.layout,
            data_type: parsed.data_type,
            compression: parsed.compression,
            name: parsed.name,
            scalar: parsed.scalar,
            children: parsed.children,
            dimensions: parsed.dimensions,
            chunks: parsed.chunks,
            scale_factor: parsed.scale_factor,
            add_offset: parsed.add_offset,
            lut_size: parsed.lut_size,
            lut_offset: parsed.lut_offset,
        })
    }

    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    pub fn compression(&self) -> Compression {
        self.compression
    }

    pub fn name(&self) -> &[u8] {
        &self.bytes[self.name.clone()]
    }

    pub fn scalar(&self) -> Option<&[u8]> {
        self.scalar.clone().map(|range| &self.bytes[range])
    }

    pub fn child_count(&self) -> usize {
        self.children.len() / 16
    }

    pub fn child(&self, index: usize) -> Option<Child> {
        if index >= self.child_count() {
            return None;
        }
        let count = self.child_count();
        Some(Child {
            size: u64_at(&self.bytes, self.children.start + index * 8).ok()?,
            offset: u64_at(&self.bytes, self.children.start + count * 8 + index * 8).ok()?,
        })
    }

    pub fn dimensions(&self) -> &[usize] {
        &self.dimensions
    }

    pub fn chunks(&self) -> &[usize] {
        &self.chunks
    }

    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    pub fn add_offset(&self) -> f32 {
        self.add_offset
    }

    pub fn lut_size(&self) -> u64 {
        self.lut_size
    }

    pub fn lut_offset(&self) -> u64 {
        self.lut_offset
    }

    pub(crate) fn is_legacy(&self) -> bool {
        self.layout == Layout::Legacy
    }
}

pub(crate) fn validate_variable_bytes(bytes: &[u8]) -> Result<(), Error> {
    parse_variable_bytes(bytes).map(drop)
}

fn parse_variable_bytes(bytes: &[u8]) -> Result<ParsedVariable, Error> {
    if bytes.len() < 3 {
        return Err(Error::NotAnOmFile);
    }
    if bytes[0..2] == *b"OM" && matches!(bytes[2], 1 | 2) {
        parse_legacy(bytes)
    } else {
        let data_type = DataType::try_from(bytes[0])?;
        if data_type.is_array() {
            parse_array(bytes)
        } else {
            parse_scalar(bytes)
        }
    }
}

fn parse_legacy(bytes: &[u8]) -> Result<ParsedVariable, Error> {
    if bytes.len() < HEADER_READ_SIZE {
        return Err(Error::OutOfBounds);
    }
    let version = bytes[2];
    let compression = if version == 1 {
        Compression::PforDelta2dInt16
    } else {
        Compression::try_from(bytes[3])?
    };
    let dimensions = vec![
        usize::try_from(u64_at(bytes, 8)?).map_err(|_| Error::SizeOverflow)?,
        usize::try_from(u64_at(bytes, 16)?).map_err(|_| Error::SizeOverflow)?,
    ];
    let chunks = vec![
        usize::try_from(u64_at(bytes, 24)?).map_err(|_| Error::SizeOverflow)?,
        usize::try_from(u64_at(bytes, 32)?).map_err(|_| Error::SizeOverflow)?,
    ];
    validate_shape(&dimensions, &chunks)?;
    Ok(ParsedVariable {
        layout: Layout::Legacy,
        data_type: DataType::FloatArray,
        compression,
        name: 0..0,
        scalar: None,
        children: 0..0,
        dimensions,
        chunks,
        scale_factor: f32_at(bytes, 4)?,
        add_offset: 0.0,
        lut_size: 0,
        lut_offset: HEADER_READ_SIZE as u64,
    })
}

fn parse_array(bytes: &[u8]) -> Result<ParsedVariable, Error> {
    if bytes.len() < ARRAY_VARIABLE_SIZE {
        return Err(Error::OutOfBounds);
    }
    let data_type = DataType::try_from(bytes[0])?;
    if !data_type.is_array() {
        return Err(Error::InvalidDataType);
    }
    let compression = Compression::try_from(bytes[1])?;
    let name_len = u16_at(bytes, 2)? as usize;
    let child_count = u32_at(bytes, 4)? as usize;
    let dimension_count = usize::try_from(u64_at(bytes, 24)?).map_err(|_| Error::SizeOverflow)?;
    if dimension_count == 0 {
        return Err(Error::InvalidDimensions);
    }
    let expected = array_variable_size(name_len, child_count, dimension_count)?;
    if expected > bytes.len() {
        return Err(Error::OutOfBounds);
    }
    let children_end = checked_end(
        ARRAY_VARIABLE_SIZE,
        child_count.checked_mul(16).ok_or(Error::SizeOverflow)?,
        bytes.len(),
    )?;
    let children = ARRAY_VARIABLE_SIZE..children_end;
    validate_children(bytes, &children)?;
    let dimensions_start = children.end;
    let chunks_start = checked_end(
        dimensions_start,
        dimension_count.checked_mul(8).ok_or(Error::SizeOverflow)?,
        bytes.len(),
    )?;
    let name_start = checked_end(
        chunks_start,
        dimension_count.checked_mul(8).ok_or(Error::SizeOverflow)?,
        bytes.len(),
    )?;
    let name_end = checked_end(name_start, name_len, bytes.len())?;
    let mut dimensions = Vec::with_capacity(dimension_count);
    let mut chunks = Vec::with_capacity(dimension_count);
    for index in 0..dimension_count {
        let byte_offset = index.checked_mul(8).ok_or(Error::SizeOverflow)?;
        dimensions.push(
            usize::try_from(u64_at(bytes, dimensions_start + byte_offset)?)
                .map_err(|_| Error::SizeOverflow)?,
        );
        chunks.push(
            usize::try_from(u64_at(bytes, chunks_start + byte_offset)?)
                .map_err(|_| Error::SizeOverflow)?,
        );
    }
    validate_shape(&dimensions, &chunks)?;
    let lut_size = u64_at(bytes, 8)?;
    let lut_offset = u64_at(bytes, 16)?;
    lut_offset
        .checked_add(lut_size)
        .ok_or(Error::SizeOverflow)?;
    Ok(ParsedVariable {
        layout: Layout::Array,
        data_type,
        compression,
        name: name_start..name_end,
        scalar: None,
        children,
        dimensions,
        chunks,
        scale_factor: f32_at(bytes, 32)?,
        add_offset: f32_at(bytes, 36)?,
        lut_size,
        lut_offset,
    })
}

fn parse_scalar(bytes: &[u8]) -> Result<ParsedVariable, Error> {
    if bytes.len() < VARIABLE_SIZE {
        return Err(Error::OutOfBounds);
    }
    let data_type = DataType::try_from(bytes[0])?;
    if data_type.is_array() {
        return Err(Error::InvalidDataType);
    }
    if bytes[1] != Compression::None as u8 {
        return Err(Error::InvalidCompressionType);
    }
    let name_len = u16_at(bytes, 2)? as usize;
    let child_count = u32_at(bytes, 4)? as usize;
    let children_end = checked_end(
        VARIABLE_SIZE,
        child_count.checked_mul(16).ok_or(Error::SizeOverflow)?,
        bytes.len(),
    )?;
    let children = VARIABLE_SIZE..children_end;
    validate_children(bytes, &children)?;
    let value_start = children.end;
    let (scalar, value_size) = if data_type == DataType::String {
        let string_size =
            usize::try_from(u64_at(bytes, value_start)?).map_err(|_| Error::SizeOverflow)?;
        let start = checked_end(value_start, 8, bytes.len())?;
        let end = checked_end(start, string_size, bytes.len())?;
        (
            Some(start..end),
            8usize.checked_add(string_size).ok_or(Error::SizeOverflow)?,
        )
    } else {
        let size = scalar_value_size(data_type, 0)?;
        let end = checked_end(value_start, size, bytes.len())?;
        (Some(value_start..end), size)
    };
    let name_start = value_start
        .checked_add(value_size)
        .ok_or(Error::SizeOverflow)?;
    let name_end = checked_end(name_start, name_len, bytes.len())?;
    Ok(ParsedVariable {
        layout: Layout::Scalar,
        data_type,
        compression: Compression::None,
        name: name_start..name_end,
        scalar,
        children,
        dimensions: Vec::new(),
        chunks: Vec::new(),
        scale_factor: 1.0,
        add_offset: 0.0,
        lut_size: 0,
        lut_offset: 0,
    })
}

fn validate_children(bytes: &[u8], children: &Range<usize>) -> Result<(), Error> {
    let count = children.len() / 16;
    for index in 0..count {
        let size = u64_at(bytes, children.start + index * 8)?;
        let offset = u64_at(bytes, children.start + count * 8 + index * 8)?;
        offset.checked_add(size).ok_or(Error::SizeOverflow)?;
    }
    Ok(())
}

fn validate_shape(dimensions: &[usize], chunks: &[usize]) -> Result<(), Error> {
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_record() -> Vec<u8> {
        let mut bytes = vec![0; HEADER_READ_SIZE];
        bytes[0..3].copy_from_slice(b"OM\x02");
        bytes[3] = Compression::PforDelta2dInt16 as u8;
        bytes[4..8].copy_from_slice(&1.0f32.to_bits().to_ne_bytes());
        put_u64(&mut bytes, 8, 8);
        put_u64(&mut bytes, 16, 9);
        put_u64(&mut bytes, 24, 4);
        put_u64(&mut bytes, 32, 3);
        bytes
    }

    fn scalar_record() -> Vec<u8> {
        let children = [Child { offset: 9, size: 7 }];
        let size = scalar_variable_size(4, 1, DataType::String, 5).unwrap();
        let mut bytes = vec![0; size];
        write_scalar_variable(&mut bytes, b"name", &children, DataType::String, b"value").unwrap();
        bytes
    }

    fn array_record() -> Vec<u8> {
        let dimensions = [10, 20];
        let chunks = [5, 4];
        let children = [Child {
            offset: 100,
            size: 20,
        }];
        let metadata = ArrayMetadata {
            name: b"data",
            children: &children,
            data_type: DataType::FloatArray,
            compression: Compression::PforDelta2dInt16,
            scale_factor: 10.0,
            add_offset: 2.0,
            dimensions: &dimensions,
            chunks: &chunks,
            lut_size: 30,
            lut_offset: 40,
        };
        let mut bytes = vec![0; array_variable_size(4, 1, 2).unwrap()];
        write_array_variable(&mut bytes, metadata).unwrap();
        bytes
    }

    fn assert_every_truncation_rejected(bytes: &[u8]) {
        for length in 0..bytes.len() {
            assert!(
                validate_variable_bytes(&bytes[..length]).is_err(),
                "accepted truncated metadata length {length}/{}",
                bytes.len()
            );
        }
        validate_variable_bytes(bytes).unwrap();
    }

    #[test]
    fn exact_header_and_trailer_contracts() {
        let mut header = [0; HEADER_WRITE_SIZE];
        write_header(&mut header).unwrap();
        assert_eq!(header_kind(&header), Ok(HeaderKind::Trailer));
        assert!(write_header(&mut [0; HEADER_WRITE_SIZE + 1]).is_err());

        let expected = Trailer {
            root_offset: 123,
            root_size: 456,
        };
        let mut trailer = [0; TRAILER_SIZE];
        write_trailer(&mut trailer, expected).unwrap();
        assert_eq!(read_trailer(&trailer), Ok(expected));
        assert!(read_trailer(&trailer[..TRAILER_SIZE - 1]).is_err());
    }

    #[test]
    fn scalar_round_trip_and_truncation() {
        let children = [Child { offset: 9, size: 7 }];
        let size = scalar_variable_size(4, 1, DataType::String, 5).unwrap();
        let mut bytes = vec![0; size];
        write_scalar_variable(&mut bytes, b"name", &children, DataType::String, b"value").unwrap();
        let variable = Variable::parse(bytes.clone()).unwrap();
        assert_eq!(variable.name(), b"name");
        assert_eq!(variable.scalar(), Some(b"value".as_slice()));
        assert_eq!(variable.child(0), Some(children[0]));
        bytes.pop();
        assert_eq!(Variable::parse(bytes).unwrap_err(), Error::OutOfBounds);
    }

    #[test]
    fn array_round_trip_and_shape_validation() {
        let dimensions = [10, 20];
        let chunks = [5, 4];
        let metadata = ArrayMetadata {
            name: b"data",
            children: &[],
            data_type: DataType::FloatArray,
            compression: Compression::PforDelta2dInt16,
            scale_factor: 10.0,
            add_offset: 2.0,
            dimensions: &dimensions,
            chunks: &chunks,
            lut_size: 30,
            lut_offset: 40,
        };
        let mut bytes = vec![0; array_variable_size(4, 0, 2).unwrap()];
        write_array_variable(&mut bytes, metadata).unwrap();
        let variable = Variable::parse(bytes).unwrap();
        assert_eq!(variable.dimensions(), dimensions);
        assert_eq!(variable.chunks(), chunks);
        assert_eq!(variable.name(), b"data");
        assert_eq!(variable.scale_factor(), 10.0);
    }

    #[test]
    fn every_metadata_layout_rejects_every_truncated_prefix() {
        assert_every_truncation_rejected(&legacy_record());
        assert_every_truncation_rejected(&scalar_record());
        assert_every_truncation_rejected(&array_record());
    }

    #[test]
    fn malformed_metadata_counts_offsets_shapes_and_payloads_are_rejected() {
        let mut array = array_record();
        put_u32(&mut array, 4, u32::MAX);
        assert!(validate_variable_bytes(&array).is_err());

        let mut array = array_record();
        put_u64(&mut array, 24, u64::MAX);
        assert!(validate_variable_bytes(&array).is_err());

        let mut array = array_record();
        put_u16(&mut array, 2, u16::MAX);
        assert_eq!(validate_variable_bytes(&array), Err(Error::OutOfBounds));

        let mut array = array_record();
        put_u64(&mut array, 8, 2);
        put_u64(&mut array, 16, u64::MAX);
        assert_eq!(validate_variable_bytes(&array), Err(Error::SizeOverflow));

        let mut array = array_record();
        put_u64(&mut array, ARRAY_VARIABLE_SIZE + 8, u64::MAX);
        put_u64(&mut array, ARRAY_VARIABLE_SIZE, 2);
        assert_eq!(validate_variable_bytes(&array), Err(Error::SizeOverflow));

        let dimensions_start = ARRAY_VARIABLE_SIZE + 16;
        let chunks_start = dimensions_start + 16;
        let mut array = array_record();
        put_u64(&mut array, dimensions_start, 0);
        assert_eq!(
            validate_variable_bytes(&array),
            Err(Error::InvalidDimensions)
        );

        let mut array = array_record();
        put_u64(&mut array, chunks_start, 11);
        assert_eq!(
            validate_variable_bytes(&array),
            Err(Error::InvalidChunkDimensions)
        );

        let mut scalar = scalar_record();
        let string_size_offset = VARIABLE_SIZE + 16;
        put_u64(&mut scalar, string_size_offset, u64::MAX);
        assert!(validate_variable_bytes(&scalar).is_err());

        let mut scalar = scalar_record();
        scalar[1] = Compression::PforDelta2d as u8;
        assert_eq!(
            validate_variable_bytes(&scalar),
            Err(Error::InvalidCompressionType)
        );
    }
}
