use core::fmt;

use crate::common::{OmCompression_t, OmDataType_t, OmError_t};

/// An error reported while validating or processing OM data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidCompressionType,
    InvalidDataType,
    OutOfBounds,
    NotAnOmFile,
    DecompressedSizeMismatch,
    InvalidDimensions,
    InvalidChunkDimensions,
    InvalidReadOffset,
    InvalidReadCount,
    InvalidCubeOffset,
    InvalidParameter,
    SizeOverflow,
    BufferSize { required: usize, actual: usize },
    DataTypeMismatch,
}

impl Error {
    /// Stable human-readable description of the error.
    pub const fn message(self) -> &'static str {
        match self {
            Self::InvalidCompressionType => "Invalid compression type",
            Self::InvalidDataType => "Invalid data type",
            Self::OutOfBounds => "Corrupted data with potential out-of-bound read",
            Self::NotAnOmFile => "Not a OM file",
            Self::DecompressedSizeMismatch => "Decompressed size mismatch",
            Self::InvalidDimensions => "Invalid dimensions",
            Self::InvalidChunkDimensions => "Invalid chunk dimensions",
            Self::InvalidReadOffset => "Invalid read offset",
            Self::InvalidReadCount => "Invalid read count",
            Self::InvalidCubeOffset => "Invalid cube offset",
            Self::InvalidParameter => "Invalid parameter",
            Self::SizeOverflow => "Size does not fit in memory",
            Self::BufferSize { .. } => "Buffer has the wrong size",
            Self::DataTypeMismatch => "Array element type does not match encoder or decoder",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferSize { required, actual } => {
                write!(
                    f,
                    "Buffer has the wrong size (required {required}, got {actual})"
                )
            }
            other => f.write_str(other.message()),
        }
    }
}

impl std::error::Error for Error {}

impl From<OmError_t> for Error {
    fn from(value: OmError_t) -> Self {
        match value {
            OmError_t::ERROR_OK => Self::InvalidParameter,
            OmError_t::ERROR_INVALID_COMPRESSION_TYPE => Self::InvalidCompressionType,
            OmError_t::ERROR_INVALID_DATA_TYPE => Self::InvalidDataType,
            OmError_t::ERROR_OUT_OF_BOUND_READ => Self::OutOfBounds,
            OmError_t::ERROR_NOT_AN_OM_FILE => Self::NotAnOmFile,
            OmError_t::ERROR_DEFLATED_SIZE_MISMATCH => Self::DecompressedSizeMismatch,
            OmError_t::ERROR_INVALID_DIMENSIONS => Self::InvalidDimensions,
            OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS => Self::InvalidChunkDimensions,
            OmError_t::ERROR_INVALID_READ_OFFSET => Self::InvalidReadOffset,
            OmError_t::ERROR_INVALID_READ_COUNT => Self::InvalidReadCount,
            OmError_t::ERROR_INVALID_CUBE_OFFSET => Self::InvalidCubeOffset,
            OmError_t::ERROR_INVALID_PARAMETER => Self::InvalidParameter,
        }
    }
}

impl From<Error> for OmError_t {
    fn from(value: Error) -> Self {
        match value {
            Error::InvalidCompressionType => Self::ERROR_INVALID_COMPRESSION_TYPE,
            Error::InvalidDataType | Error::DataTypeMismatch => Self::ERROR_INVALID_DATA_TYPE,
            Error::OutOfBounds | Error::BufferSize { .. } | Error::SizeOverflow => {
                Self::ERROR_OUT_OF_BOUND_READ
            }
            Error::NotAnOmFile => Self::ERROR_NOT_AN_OM_FILE,
            Error::DecompressedSizeMismatch => Self::ERROR_DEFLATED_SIZE_MISMATCH,
            Error::InvalidDimensions => Self::ERROR_INVALID_DIMENSIONS,
            Error::InvalidChunkDimensions => Self::ERROR_INVALID_CHUNK_DIMENSIONS,
            Error::InvalidReadOffset => Self::ERROR_INVALID_READ_OFFSET,
            Error::InvalidReadCount => Self::ERROR_INVALID_READ_COUNT,
            Error::InvalidCubeOffset => Self::ERROR_INVALID_CUBE_OFFSET,
            Error::InvalidParameter => Self::ERROR_INVALID_PARAMETER,
        }
    }
}

/// The logical value type stored by an OM variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DataType {
    None = 0,
    Int8 = 1,
    Uint8 = 2,
    Int16 = 3,
    Uint16 = 4,
    Int32 = 5,
    Uint32 = 6,
    Int64 = 7,
    Uint64 = 8,
    Float = 9,
    Double = 10,
    String = 11,
    Int8Array = 12,
    Uint8Array = 13,
    Int16Array = 14,
    Uint16Array = 15,
    Int32Array = 16,
    Uint32Array = 17,
    Int64Array = 18,
    Uint64Array = 19,
    FloatArray = 20,
    DoubleArray = 21,
    StringArray = 22,
}

impl DataType {
    pub(crate) const fn ffi(self) -> OmDataType_t {
        // Both enums deliberately use the wire discriminants above. Avoid
        // transmute so adding a variant cannot create an invalid value.
        match self {
            Self::None => OmDataType_t::DATA_TYPE_NONE,
            Self::Int8 => OmDataType_t::DATA_TYPE_INT8,
            Self::Uint8 => OmDataType_t::DATA_TYPE_UINT8,
            Self::Int16 => OmDataType_t::DATA_TYPE_INT16,
            Self::Uint16 => OmDataType_t::DATA_TYPE_UINT16,
            Self::Int32 => OmDataType_t::DATA_TYPE_INT32,
            Self::Uint32 => OmDataType_t::DATA_TYPE_UINT32,
            Self::Int64 => OmDataType_t::DATA_TYPE_INT64,
            Self::Uint64 => OmDataType_t::DATA_TYPE_UINT64,
            Self::Float => OmDataType_t::DATA_TYPE_FLOAT,
            Self::Double => OmDataType_t::DATA_TYPE_DOUBLE,
            Self::String => OmDataType_t::DATA_TYPE_STRING,
            Self::Int8Array => OmDataType_t::DATA_TYPE_INT8_ARRAY,
            Self::Uint8Array => OmDataType_t::DATA_TYPE_UINT8_ARRAY,
            Self::Int16Array => OmDataType_t::DATA_TYPE_INT16_ARRAY,
            Self::Uint16Array => OmDataType_t::DATA_TYPE_UINT16_ARRAY,
            Self::Int32Array => OmDataType_t::DATA_TYPE_INT32_ARRAY,
            Self::Uint32Array => OmDataType_t::DATA_TYPE_UINT32_ARRAY,
            Self::Int64Array => OmDataType_t::DATA_TYPE_INT64_ARRAY,
            Self::Uint64Array => OmDataType_t::DATA_TYPE_UINT64_ARRAY,
            Self::FloatArray => OmDataType_t::DATA_TYPE_FLOAT_ARRAY,
            Self::DoubleArray => OmDataType_t::DATA_TYPE_DOUBLE_ARRAY,
            Self::StringArray => OmDataType_t::DATA_TYPE_STRING_ARRAY,
        }
    }

    pub(crate) const fn element_size(self) -> Option<usize> {
        match self {
            Self::None => Some(0),
            Self::Int8 | Self::Uint8 | Self::Int8Array | Self::Uint8Array => Some(1),
            Self::Int16 | Self::Uint16 | Self::Int16Array | Self::Uint16Array => Some(2),
            Self::Int32
            | Self::Uint32
            | Self::Float
            | Self::Int32Array
            | Self::Uint32Array
            | Self::FloatArray => Some(4),
            Self::Int64
            | Self::Uint64
            | Self::Double
            | Self::Int64Array
            | Self::Uint64Array
            | Self::DoubleArray => Some(8),
            Self::String | Self::StringArray => None,
        }
    }

    /// Returns whether this is an array data type.
    pub const fn is_array(self) -> bool {
        (self as u8) >= Self::Int8Array as u8
    }
}

impl TryFrom<u8> for DataType {
    type Error = Error;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Ok(match value {
            0 => Self::None,
            1 => Self::Int8,
            2 => Self::Uint8,
            3 => Self::Int16,
            4 => Self::Uint16,
            5 => Self::Int32,
            6 => Self::Uint32,
            7 => Self::Int64,
            8 => Self::Uint64,
            9 => Self::Float,
            10 => Self::Double,
            11 => Self::String,
            12 => Self::Int8Array,
            13 => Self::Uint8Array,
            14 => Self::Int16Array,
            15 => Self::Uint16Array,
            16 => Self::Int32Array,
            17 => Self::Uint32Array,
            18 => Self::Int64Array,
            19 => Self::Uint64Array,
            20 => Self::FloatArray,
            21 => Self::DoubleArray,
            22 => Self::StringArray,
            _ => return Err(Error::InvalidDataType),
        })
    }
}

impl From<OmDataType_t> for DataType {
    fn from(value: OmDataType_t) -> Self {
        Self::try_from(value as u8).expect("OmDataType_t always has a valid discriminant")
    }
}

/// Compression applied to an OM array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Compression {
    PforDelta2dInt16 = 0,
    FpxXor2d = 1,
    PforDelta2d = 2,
    PforDelta2dInt16Logarithmic = 3,
    None = 4,
}

impl Compression {
    pub(crate) const fn ffi(self) -> OmCompression_t {
        match self {
            Self::PforDelta2dInt16 => OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16,
            Self::FpxXor2d => OmCompression_t::COMPRESSION_FPX_XOR2D,
            Self::PforDelta2d => OmCompression_t::COMPRESSION_PFOR_DELTA2D,
            Self::PforDelta2dInt16Logarithmic => {
                OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC
            }
            Self::None => OmCompression_t::COMPRESSION_NONE,
        }
    }
}

impl TryFrom<u8> for Compression {
    type Error = Error;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Ok(match value {
            0 => Self::PforDelta2dInt16,
            1 => Self::FpxXor2d,
            2 => Self::PforDelta2d,
            3 => Self::PforDelta2dInt16Logarithmic,
            4 => Self::None,
            _ => return Err(Error::InvalidCompressionType),
        })
    }
}

impl From<OmCompression_t> for Compression {
    fn from(value: OmCompression_t) -> Self {
        Self::try_from(value as u8).expect("OmCompression_t always has a valid discriminant")
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A primitive element type supported by OM numeric arrays.
///
/// This trait is sealed; callers cannot claim that an arbitrary type is safe to
/// reinterpret as wire bytes.
pub trait ArrayElement: sealed::Sealed + Copy + Send + Sync + 'static {
    /// OM array data type corresponding to this Rust type.
    const DATA_TYPE: DataType;
}

macro_rules! array_elements {
    ($($ty:ty => $variant:ident),+ $(,)?) => {$(
        impl sealed::Sealed for $ty {}
        impl ArrayElement for $ty {
            const DATA_TYPE: DataType = DataType::$variant;
        }
    )+};
}

array_elements! {
    i8 => Int8Array,
    u8 => Uint8Array,
    i16 => Int16Array,
    u16 => Uint16Array,
    i32 => Int32Array,
    u32 => Uint32Array,
    i64 => Int64Array,
    u64 => Uint64Array,
    f32 => FloatArray,
    f64 => DoubleArray,
}

#[repr(C, align(64))]
#[derive(Clone)]
struct AlignedBlock([u8; 64]);

/// Aligned scratch storage used by encoder and decoder kernels.
///
/// The logical byte length is exact even though the backing allocation is
/// rounded to cache-line-sized blocks. Contents are reusable and carry no
/// semantic state between calls.
#[derive(Clone)]
pub struct CodecBuffer {
    blocks: Vec<AlignedBlock>,
    len: usize,
}

impl fmt::Debug for CodecBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodecBuffer")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl CodecBuffer {
    pub fn new(len: usize) -> Self {
        let block_count = len.div_ceil(64);
        Self {
            blocks: vec![AlignedBlock([0; 64]); block_count],
            len,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: AlignedBlock has no padding within its byte array, the
        // allocation contains `blocks.len() * 64` initialized bytes, and
        // `len` never exceeds that capacity.
        unsafe { core::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast::<u8>(), self.len) }
    }
}
