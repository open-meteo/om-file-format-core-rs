#![forbid(unsafe_code)]

#[expect(non_camel_case_types, reason = "public variants match the C header")]
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    ERROR_OK = 0,
    ERROR_INVALID_COMPRESSION_TYPE = 1,
    ERROR_INVALID_DATA_TYPE = 2,
    ERROR_OUT_OF_BOUND_READ = 3,
    ERROR_NOT_AN_OM_FILE = 4,
    ERROR_DEFLATED_SIZE_MISMATCH = 5,
    ERROR_INVALID_DIMENSIONS = 6,
    ERROR_INVALID_CHUNK_DIMENSIONS = 7,
    ERROR_INVALID_READ_OFFSET = 8,
    ERROR_INVALID_READ_COUNT = 9,
    ERROR_INVALID_CUBE_OFFSET = 10,
    ERROR_INVALID_PARAMETER = 11,
}

// Keep wire values and checked byte decoding in the same list.
macro_rules! wire_tags {
    ($name:ident, $($variant:ident = $tag:literal),+ $(,)?) => {
        #[expect(non_camel_case_types, reason = "public variants match the C header")]
        #[repr(u32)]
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub enum $name { $($variant = $tag),+ }

        impl TryFrom<u8> for $name {
            type Error = ();

            #[inline]
            fn try_from(value: u8) -> Result<Self, Self::Error> {
                match value {
                    $($tag => Ok(Self::$variant),)+
                    _ => Err(()),
                }
            }
        }
    };
}

wire_tags! { DataType,
    DATA_TYPE_NONE = 0,
    DATA_TYPE_INT8 = 1,
    DATA_TYPE_UINT8 = 2,
    DATA_TYPE_INT16 = 3,
    DATA_TYPE_UINT16 = 4,
    DATA_TYPE_INT32 = 5,
    DATA_TYPE_UINT32 = 6,
    DATA_TYPE_INT64 = 7,
    DATA_TYPE_UINT64 = 8,
    DATA_TYPE_FLOAT = 9,
    DATA_TYPE_DOUBLE = 10,
    DATA_TYPE_STRING = 11,
    DATA_TYPE_INT8_ARRAY = 12,
    DATA_TYPE_UINT8_ARRAY = 13,
    DATA_TYPE_INT16_ARRAY = 14,
    DATA_TYPE_UINT16_ARRAY = 15,
    DATA_TYPE_INT32_ARRAY = 16,
    DATA_TYPE_UINT32_ARRAY = 17,
    DATA_TYPE_INT64_ARRAY = 18,
    DATA_TYPE_UINT64_ARRAY = 19,
    DATA_TYPE_FLOAT_ARRAY = 20,
    DATA_TYPE_DOUBLE_ARRAY = 21,
    DATA_TYPE_STRING_ARRAY = 22,
}

impl DataType {
    pub(crate) fn is_array(self) -> bool {
        (Self::DATA_TYPE_INT8_ARRAY as u32..=Self::DATA_TYPE_DOUBLE_ARRAY as u32)
            .contains(&(self as u32))
    }

    pub(crate) fn is_float_array(self) -> bool {
        matches!(
            self,
            Self::DATA_TYPE_FLOAT_ARRAY | Self::DATA_TYPE_DOUBLE_ARRAY
        )
    }

    pub(crate) fn fixed_scalar_size(self) -> Option<usize> {
        use DataType::*;
        Some(match self {
            DATA_TYPE_NONE => 0,
            DATA_TYPE_INT8 | DATA_TYPE_UINT8 => 1,
            DATA_TYPE_INT16 | DATA_TYPE_UINT16 => 2,
            DATA_TYPE_INT32 | DATA_TYPE_UINT32 | DATA_TYPE_FLOAT => 4,
            DATA_TYPE_INT64 | DATA_TYPE_UINT64 | DATA_TYPE_DOUBLE => 8,
            _ => return None,
        })
    }
}

wire_tags! { Compression,
    COMPRESSION_PFOR_DELTA2D_INT16 = 0,
    COMPRESSION_FPX_XOR2D = 1,
    COMPRESSION_PFOR_DELTA2D = 2,
    COMPRESSION_PFOR_DELTA2D_INT16_LOGARITHMIC = 3,
    COMPRESSION_NONE = 4,
}

pub const LUT_CHUNK_COUNT: u64 = 64;

#[expect(non_camel_case_types, reason = "public variants match the C header")]
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HeaderType {
    OM_HEADER_INVALID = 0,
    OM_HEADER_LEGACY = 1,
    OM_HEADER_READ_TRAILER = 2,
}

impl Error {
    pub(crate) fn message(self) -> &'static core::ffi::CStr {
        match self {
            Self::ERROR_OK => c"OK",
            Self::ERROR_INVALID_COMPRESSION_TYPE => c"Invalid compression type",
            Self::ERROR_INVALID_DATA_TYPE => c"Invalid data type",
            Self::ERROR_OUT_OF_BOUND_READ => c"Corrupted data with potential out-of-bound read",
            Self::ERROR_NOT_AN_OM_FILE => c"Not a OM file",
            Self::ERROR_DEFLATED_SIZE_MISMATCH => c"Decompressed size mismatch",
            Self::ERROR_INVALID_DIMENSIONS => c"Invalid dimensions",
            Self::ERROR_INVALID_CHUNK_DIMENSIONS => c"Invalid chunk dimensions",
            Self::ERROR_INVALID_READ_OFFSET => c"Invalid read offset",
            Self::ERROR_INVALID_READ_COUNT => c"Invalid read count",
            Self::ERROR_INVALID_CUBE_OFFSET => c"Invalid cube offset",
            Self::ERROR_INVALID_PARAMETER => c"Invalid parameter",
        }
    }
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message().to_str().expect("static ASCII error message"))
    }
}

impl core::error::Error for Error {}
