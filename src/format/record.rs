//! V3 variable serialization. Sizes include every field and exclude file padding.
#![forbid(unsafe_code)]
use super::{
    Compression, DataType,
    Error::{self, *},
    FileRange,
};

pub(crate) const PREFIX: usize = 8;
pub(crate) const ARRAY_HEADER: usize = 40;

pub(crate) fn is_array(tag: u8) -> bool {
    (DataType::DATA_TYPE_INT8_ARRAY as u8..=DataType::DATA_TYPE_DOUBLE_ARRAY as u8).contains(&tag)
}

pub(crate) fn payload_offset(header: usize, children: u32) -> u64 {
    header as u64 + u64::from(children) * 16
}

/// Borrowed metadata ready for serialization. Names and string values are bytes.
pub struct VariableRecord<'a> {
    pub name: &'a [u8],
    pub children: &'a [FileRange],
    pub value: Value<'a>,
}

pub enum Value<'a> {
    /// Little-endian bytes of a fixed-width scalar, a string, or an empty group.
    Scalar {
        data_type: DataType,
        bytes: &'a [u8],
    },
    Array {
        data_type: DataType,
        compression: Compression,
        scale_factor: f32,
        add_offset: f32,
        dimensions: &'a [u64],
        chunks: &'a [u64],
        lut: FileRange,
    },
}

fn record_size(header: usize, name: u16, children: u32, payload: Option<u64>) -> Option<usize> {
    let base = payload_offset(header, children) + u64::from(name);
    base.checked_add(payload?)
        .filter(|&n| n <= isize::MAX as u64)
        .map(|n| n as usize)
}

pub(crate) fn scalar_size(
    name: u16,
    children: u32,
    data_type: DataType,
    len: u64,
) -> Option<usize> {
    let payload = if data_type == DataType::DATA_TYPE_STRING {
        len.checked_add(8)
    } else {
        data_type.fixed_scalar_size().map(|n| n as u64)
    };
    record_size(PREFIX, name, children, payload)
}

pub(crate) fn array_size(name: u16, children: u32, rank: u64) -> Option<usize> {
    record_size(ARRAY_HEADER, name, children, rank.checked_mul(16))
}

impl VariableRecord<'_> {
    /// Check representability before reserving output.
    pub fn encoded_len(&self) -> Result<usize, Error> {
        let name = u16::try_from(self.name.len()).map_err(|_| ERROR_INVALID_PARAMETER)?;
        let children = u32::try_from(self.children.len()).map_err(|_| ERROR_INVALID_PARAMETER)?;
        match &self.value {
            Value::Scalar { data_type, bytes } => {
                if *data_type != DataType::DATA_TYPE_STRING
                    && data_type.fixed_scalar_size() != Some(bytes.len())
                {
                    return Err(ERROR_INVALID_DATA_TYPE);
                }
                scalar_size(name, children, *data_type, bytes.len() as u64)
            }
            Value::Array {
                data_type,
                dimensions,
                chunks,
                ..
            } => {
                if !is_array(*data_type as u8) {
                    return Err(ERROR_INVALID_DATA_TYPE);
                }
                if dimensions.is_empty() || dimensions.len() != chunks.len() {
                    return Err(ERROR_INVALID_DIMENSIONS);
                }
                array_size(name, children, dimensions.len() as u64)
            }
        }
        .ok_or(ERROR_INVALID_PARAMETER)
    }

    /// Write into the beginning of the supplied slice, leaving the suffix untouched.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, Error> {
        let len = self.encoded_len()?;
        let mut writer = Writer::new(out.get_mut(..len).ok_or(ERROR_INVALID_PARAMETER)?);
        for child in self.children {
            child.end()?;
        }
        let children = self.children.len() as u32;
        let name = self.name.len() as u16;
        match &self.value {
            Value::Scalar { data_type, bytes } => {
                writer.prefix(*data_type, Compression::COMPRESSION_NONE, name, children);
                writer.children(self.children);
                writer.scalar(*data_type, bytes);
            }
            Value::Array {
                data_type,
                compression,
                scale_factor,
                add_offset,
                dimensions,
                chunks,
                lut,
            } => {
                lut.end()?;
                for (&dimension, &chunk) in dimensions.iter().zip(*chunks) {
                    super::check_axis(dimension, chunk)?;
                }
                writer.prefix(*data_type, *compression, name, children);
                writer.array(lut, dimensions.len() as u64, *scale_factor, *add_offset);
                writer.children(self.children);
                writer.words(dimensions.iter().copied());
                writer.words(chunks.iter().copied());
            }
        }
        writer.put(self.name);
        Ok(len)
    }
}

// Only constructed after the exact layout has been checked. The ABI supplies
// separate, possibly unaligned columns and shares these same field writers.
pub(crate) struct Writer<'a> {
    output: &'a mut [u8],
    position: usize,
}

impl<'a> Writer<'a> {
    pub fn new(output: &'a mut [u8]) -> Self {
        Self {
            output,
            position: 0,
        }
    }
    pub fn put(&mut self, bytes: &[u8]) {
        let end = self.position + bytes.len();
        self.output[self.position..end].copy_from_slice(bytes);
        self.position = end;
    }
    pub fn prefix(&mut self, data: DataType, compression: Compression, name: u16, children: u32) {
        self.put(&[data as u8, compression as u8]);
        self.put(&name.to_le_bytes());
        self.put(&children.to_le_bytes());
    }
    fn words(&mut self, words: impl Iterator<Item = u64>) {
        for word in words {
            self.put(&word.to_le_bytes());
        }
    }
    fn children(&mut self, children: &[FileRange]) {
        self.words(children.iter().map(|c| c.size));
        self.words(children.iter().map(|c| c.offset));
    }
    pub fn scalar(&mut self, data_type: DataType, bytes: &[u8]) {
        if data_type == DataType::DATA_TYPE_STRING {
            self.put(&(bytes.len() as u64).to_le_bytes());
        }
        self.put(bytes);
    }
    pub fn array(&mut self, lut: &FileRange, rank: u64, scale: f32, offset: f32) {
        self.put(&lut.size.to_le_bytes());
        self.put(&lut.offset.to_le_bytes());
        self.put(&rank.to_le_bytes());
        self.put(&scale.to_le_bytes());
        self.put(&offset.to_le_bytes());
    }
}
