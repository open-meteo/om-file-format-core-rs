//! Fixed portions of an OM file. File offsets are independent of host pointer width.
#![forbid(unsafe_code)]
use crate::{OmError_t as Error, OmHeaderType_t as Header};

pub const V3_HEADER: [u8; 3] = *b"OM\x03";
pub const LEGACY_HEADER_SIZE: usize = 40;
pub const TRAILER_SIZE: usize = 24;

/// Identify a file from its first three bytes.
pub fn header_type(bytes: &[u8]) -> Header {
    match bytes {
        [b'O', b'M', 1 | 2, ..] => Header::OM_HEADER_LEGACY,
        [b'O', b'M', 3, ..] => Header::OM_HEADER_READ_TRAILER,
        _ => Header::OM_HEADER_INVALID,
    }
}

/// A file location. The I/O layer must still check it against its file size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRange {
    pub offset: u64,
    pub size: u64,
}

impl FileRange {
    pub fn new(offset: u64, size: u64) -> Self {
        Self { offset, size }
    }

    pub fn end(&self) -> Result<u64, Error> {
        self.offset
            .checked_add(self.size)
            .ok_or(Error::ERROR_OUT_OF_BOUND_READ)
    }

    /// Encode this root variable's V3 trailer, including zero reserved bytes.
    pub fn trailer(&self) -> [u8; TRAILER_SIZE] {
        let mut bytes = [0; TRAILER_SIZE];
        bytes[..3].copy_from_slice(&V3_HEADER);
        bytes[8..16].copy_from_slice(&self.offset.to_le_bytes());
        bytes[16..].copy_from_slice(&self.size.to_le_bytes());
        bytes
    }

    /// Read the two wire fields without assuming either is addressable.
    pub fn from_trailer(bytes: &[u8]) -> Result<Self, Error> {
        let bytes = bytes
            .get(..TRAILER_SIZE)
            .ok_or(Error::ERROR_OUT_OF_BOUND_READ)?;
        if !bytes.starts_with(&V3_HEADER) {
            return Err(Error::ERROR_NOT_AN_OM_FILE);
        }
        Ok(Self {
            offset: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            size: u64::from_le_bytes(bytes[16..].try_into().unwrap()),
        })
    }
}
