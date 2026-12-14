//! The only native array conversions that require raw memory access.
use super::{Axes, Region};
use crate::{codec_adapter::Encoding, OmDataType_t as DataType, OmError_t as Error};

use core::{marker::PhantomData, mem::MaybeUninit};

// Erase the primitive type once per batch. Only restore can access the
// pointer, and its exclusive borrow cannot outlive the destination slice.
pub(super) struct Destination<'a> {
    ptr: *mut u8,
    len: usize,
    data_type: DataType,
    borrow: PhantomData<&'a mut [MaybeUninit<u8>]>,
}

impl<'a> Destination<'a> {
    pub(super) fn initialized<T: Element>(dst: &'a mut [T]) -> Self {
        Self {
            ptr: dst.as_mut_ptr().cast(),
            len: dst.len(),
            data_type: T::ARRAY_TYPE,
            borrow: PhantomData,
        }
    }

    pub(super) fn uninit<T: Element>(dst: &'a mut [MaybeUninit<T>]) -> Self {
        Self {
            ptr: dst.as_mut_ptr().cast(),
            len: dst.len(),
            data_type: T::ARRAY_TYPE,
            borrow: PhantomData,
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A numeric OM array element. Only padding-free primitive types are supported.
pub trait Element: sealed::Sealed + Copy {
    const ARRAY_TYPE: DataType;
}

macro_rules! elements {
    ($($ty:ty => $tag:ident),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}
            impl Element for $ty { const ARRAY_TYPE: DataType = DataType::$tag; }
        )+
        impl DataType {
            pub(crate) fn array_width(self) -> Result<u8, Error> {
                match self {
                    $(Self::$tag => Ok(size_of::<$ty>() as u8),)+
                    _ => Err(Error::ERROR_INVALID_DATA_TYPE),
                }
            }
        }
    };
}
elements! {
    i8 => DATA_TYPE_INT8_ARRAY, u8 => DATA_TYPE_UINT8_ARRAY,
    i16 => DATA_TYPE_INT16_ARRAY, u16 => DATA_TYPE_UINT16_ARRAY,
    i32 => DATA_TYPE_INT32_ARRAY, u32 => DATA_TYPE_UINT32_ARRAY,
    i64 => DATA_TYPE_INT64_ARRAY, u64 => DATA_TYPE_UINT64_ARRAY,
    f32 => DATA_TYPE_FLOAT_ARRAY, f64 => DATA_TYPE_DOUBLE_ARRAY,
}

// Keep the first word of each chunk aligned for vector loads and stores.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Block([u8; 64]);

/// Reusable, initialized storage for one chunk. Keep one per concurrent operation.
pub struct Scratch {
    blocks: Vec<Block>,
    bytes: usize,
}

impl Scratch {
    /// Allocate the byte count advertised by a plan, aligned for every OM word.
    pub fn new(bytes: usize) -> Result<Self, Error> {
        let mut blocks = Vec::new();
        let n = bytes.div_ceil(size_of::<Block>());
        blocks
            .try_reserve_exact(n)
            .map_err(|_| Error::ERROR_INVALID_PARAMETER)?;
        blocks.resize(n, Block([0; 64]));
        Ok(Self { blocks, bytes })
    }

    /// Borrow all initialized scratch bytes, including any unused suffix.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Block is exactly 64 bytes and all bit patterns are valid. The
        // exclusive borrow covers at most the initialized allocation.
        unsafe { core::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast(), self.bytes) }
    }
}

/// The encoder and decoder must agree on the element type and scratch format.
pub(crate) struct Samples {
    data_type: DataType,
    encoding: Encoding,
    compression: crate::OmCompression_t,
    scale: f32,
    offset: f32,
}

impl Samples {
    pub fn new(
        data_type: DataType,
        compression: crate::OmCompression_t,
        scale: f32,
        offset: f32,
    ) -> Result<Self, Error> {
        Ok(Self {
            data_type,
            encoding: Encoding::new(data_type, compression)?,
            compression,
            scale,
            offset,
        })
    }

    pub fn is_float(&self) -> bool {
        self.data_type.is_float_array()
    }

    pub fn width(&self) -> u8 {
        self.data_type
            .array_width()
            .expect("numeric array encoding")
    }

    pub(super) fn destination<'a>(&self, words: &'a mut [MaybeUninit<u64>]) -> Destination<'a> {
        // u64 storage covers the alignment of every supported primitive.
        Destination {
            ptr: words.as_mut_ptr().cast(),
            len: size_of_val(words) / usize::from(self.width()),
            data_type: self.data_type,
            borrow: PhantomData,
        }
    }

    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    pub fn check<T: Element>(&self) -> Result<(), Error> {
        if self.data_type != T::ARRAY_TYPE {
            return Err(Error::ERROR_INVALID_DATA_TYPE);
        }
        Ok(())
    }

    pub fn metadata<'a>(
        &self,
        dimensions: &'a [u64],
        chunks: &'a [u64],
        lut: crate::format::FileRange,
    ) -> crate::format::Value<'a> {
        crate::format::Value::Array {
            data_type: self.data_type,
            compression: self.compression,
            scale_factor: self.scale,
            add_offset: self.offset,
            dimensions,
            chunks,
            lut,
        }
    }

    fn check_chunk(
        &self,
        region: &Region<impl Axes + ?Sized>,
        data_type: DataType,
        len: usize,
        scratch: &[u8],
    ) {
        let word = usize::from(self.encoding.width());
        assert_eq!(self.data_type, data_type);
        assert!(len >= region.cube_len());
        assert_eq!(scratch.len() / word, region.elements());
        assert!(scratch.as_ptr().addr().is_multiple_of(word));
    }

    #[inline]
    pub fn store<T: Element>(
        &self,
        region: &Region<impl Axes + ?Sized>,
        src: &[T],
        dst: &mut [u8],
    ) {
        self.check_chunk(region, T::ARRAY_TYPE, src.len(), dst);
        // SAFETY: the sealed input type matches the encoding. Both disjoint
        // spans cover the complete cube and aligned scratch rectangle.
        unsafe {
            self.encoding.encode_runs(
                region,
                self.scale,
                self.offset,
                src.as_ptr().cast(),
                dst.as_mut_ptr(),
            )
        }
    }

    #[inline]
    pub(super) fn restore(
        &self,
        region: &Region<impl Axes + ?Sized>,
        src: &[u8],
        dst: &mut Destination<'_>,
    ) {
        self.check_chunk(region, dst.data_type, dst.len, src);
        // SAFETY: the checked spans cover the aligned rectangle and a separate
        // cube of the matching primitive type. All written bit patterns are valid.
        unsafe {
            self.encoding
                .decode_runs(region, self.scale, self.offset, src.as_ptr(), dst.ptr)
        }
    }
}
