//! Lengthless C accessors require a previously validated record. Native
//! callers use the bounded [crate::format::VariableView] directly.
use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;

use crate::common::{OmCompression_t, OmDataType_t, OmError_t};
use crate::format::{record, FileRange};

// repr(C) gives the ABI field layout. Variable records in byte buffers
// can start at any address. Access all fields with unaligned reads/writes
// or copy them into an aligned local first.

/// Opaque type matching C's `typedef void* OmVariable_t`.
pub type OmVariable_t = c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OmVariableV3_t {
    pub data_type: u8,
    pub compression_type: u8,
    pub name_size: u16,
    pub children_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OmVariableArrayV3_t {
    pub data_type: u8,
    pub compression_type: u8,
    pub name_size: u16,
    pub children_count: u32,
    pub lut_size: u64,
    pub lut_offset: u64,
    pub dimension_count: u64,
    pub scale_factor: f32,
    pub add_offset: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OmHeaderV1_t {
    pub magic_number1: u8,
    pub magic_number2: u8,
    pub version: u8,
    pub compression_type: u8,
    pub scale_factor: f32,
    pub dim0: u64,
    pub dim1: u64,
    pub chunk0: u64,
    pub chunk1: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OmHeaderV3_t {
    pub magic_number1: u8,
    pub magic_number2: u8,
    pub version: u8,
}

#[non_exhaustive]
#[repr(C)]
pub enum OmMemoryLayout_t {
    OM_MEMORY_LAYOUT_LEGACY = 0,
    OM_MEMORY_LAYOUT_ARRAY = 1,
    OM_MEMORY_LAYOUT_SCALAR = 3,
}

const _: () = assert!(size_of::<OmVariableV3_t>() == record::PREFIX);
const _: () = assert!(size_of::<OmVariableArrayV3_t>() == record::ARRAY_HEADER);

// Copy only fixed fields. Keep the original address for all borrowed
// columns. No unbounded pointer is converted into a whole-record slice.
pub(crate) enum Header {
    Legacy(OmHeaderV1_t),
    Array(OmVariableArrayV3_t),
    Scalar(OmVariableV3_t),
}

impl Header {
    // SAFETY: a non-null address must point to a complete validated record.
    #[inline(always)]
    pub(crate) unsafe fn read(src: *const c_void) -> Option<Self> {
        if src.is_null() {
            return None;
        }
        // SAFETY: every layout has an initialized eight-byte prefix. The
        // two larger layouts have an initialized 40-byte header. All fields
        // permit any bit pattern and records can be byte-aligned.
        unsafe {
            let prefix = src.cast::<OmVariableV3_t>().read_unaligned();
            let magic = src.cast::<[u8; 3]>().read_unaligned();
            Some(
                if crate::format::header_type(&magic) == crate::OmHeaderType_t::OM_HEADER_LEGACY {
                    Self::Legacy(src.cast::<OmHeaderV1_t>().read_unaligned())
                } else if record::is_array(prefix.data_type) {
                    Self::Array(src.cast::<OmVariableArrayV3_t>().read_unaligned())
                } else {
                    Self::Scalar(prefix)
                },
            )
        }
    }

    pub(crate) fn axes(&self, src: *const c_void) -> (*const u64, *const u64) {
        let (offset, rank) = match self {
            Self::Legacy(_) => (core::mem::offset_of!(OmHeaderV1_t, dim0), 2),
            Self::Array(a) => (
                record::payload_offset(record::ARRAY_HEADER, a.children_count) as usize,
                a.dimension_count as usize,
            ),
            Self::Scalar(_) => return (ptr::null(), ptr::null()),
        };
        let dimensions = src.cast::<u8>().wrapping_add(offset).cast::<u64>();
        (dimensions, dimensions.wrapping_add(rank))
    }

    fn children(&self) -> Option<(usize, u32)> {
        match self {
            Self::Legacy(_) => None,
            Self::Array(a) => Some((record::ARRAY_HEADER, a.children_count)),
            Self::Scalar(s) => Some((record::PREFIX, s.children_count)),
        }
    }
}

impl OmHeaderV1_t {
    pub(crate) fn compression(self) -> u8 {
        if self.version == 1 {
            OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16 as u8
        } else {
            self.compression_type
        }
    }
}

impl OmVariableV3_t {
    // SAFETY: src must be the complete scalar record for this prefix.
    unsafe fn scalar(self, src: *const c_void) -> Option<(*const u8, usize)> {
        let offset = record::payload_offset(record::PREFIX, self.children_count) as usize;
        let payload = src.cast::<u8>().wrapping_add(offset);
        let kind = OmDataType_t::try_from(self.data_type).ok()?;
        if kind == OmDataType_t::DATA_TYPE_STRING {
            // SAFETY: validated strings have an eight-byte length followed
            // by that many readable bytes, even for an empty string.
            let len = unsafe { payload.cast::<u64>().read_unaligned() };
            Some((payload.wrapping_add(8), u64::from_le(len) as usize))
        } else {
            Some((payload, kind.fixed_scalar_size()?))
        }
    }
}

/// # Safety
/// The pointer is passed through unchanged. Keep its allocation live for subsequent
/// access.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_init(src: *const c_void) -> *const c_void {
    src
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
#[inline(always)]
pub unsafe fn _om_variable_memory_layout(variable: *const c_void) -> OmMemoryLayout_t {
    // SAFETY: a non-null input is a complete validated record.
    match unsafe { Header::read(variable) } {
        Some(Header::Legacy(_)) => OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY,
        Some(Header::Array(_)) => OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY,
        _ => OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR,
    }
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths. Supply
/// an aligned writable length. The returned name borrows the record and has no required
/// terminator.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_name(
    variable: *const c_void,
    length: *mut u16,
) -> *const core::ffi::c_char {
    if length.is_null() {
        return ptr::null();
    }
    // SAFETY: a non-null input is a complete validated record. The
    // name follows the two shape columns or the scalar's value bytes.
    let (name, len) = match unsafe { Header::read(variable) } {
        Some(Header::Array(a)) => {
            let offset = record::array_size(0, a.children_count, a.dimension_count);
            (
                offset.map_or(ptr::null(), |n| variable.cast::<u8>().wrapping_add(n)),
                a.name_size,
            )
        }
        Some(Header::Scalar(s)) => {
            // SAFETY: the prefix was read from this validated scalar.
            match unsafe { s.scalar(variable) } {
                Some((p, n)) => (p.wrapping_add(n), s.name_size),
                None => (ptr::null(), 0),
            }
        }
        _ => (ptr::null(), 0),
    };
    // SAFETY: the non-null output is writable and disjoint.
    unsafe { length.write(len) };
    name.cast()
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_type(variable: *const c_void) -> OmDataType_t {
    // SAFETY: a non-null input is a complete validated record.
    let tag = match unsafe { Header::read(variable) } {
        Some(Header::Legacy(_)) => return OmDataType_t::DATA_TYPE_FLOAT_ARRAY,
        Some(Header::Array(a)) => a.data_type,
        Some(Header::Scalar(s)) => s.data_type,
        None => return OmDataType_t::DATA_TYPE_NONE,
    };
    OmDataType_t::try_from(tag).unwrap_or(OmDataType_t::DATA_TYPE_NONE)
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_compression(variable: *const c_void) -> OmCompression_t {
    // SAFETY: a non-null input is a complete validated record.
    let tag = match unsafe { Header::read(variable) } {
        Some(Header::Legacy(h)) => h.compression(),
        Some(Header::Array(a)) => a.compression_type,
        Some(Header::Scalar(s)) => s.compression_type,
        None => return OmCompression_t::COMPRESSION_NONE,
    };
    OmCompression_t::try_from(tag).unwrap_or(OmCompression_t::COMPRESSION_NONE)
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_scale_factor(variable: *const c_void) -> f32 {
    // SAFETY: a non-null input is a complete validated record.
    match unsafe { Header::read(variable) } {
        Some(Header::Legacy(h)) => h.scale_factor,
        Some(Header::Array(a)) => a.scale_factor,
        _ => 1.0,
    }
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_add_offset(variable: *const c_void) -> f32 {
    // SAFETY: a non-null input is a complete validated record.
    match unsafe { Header::read(variable) } {
        Some(Header::Array(a)) => a.add_offset,
        _ => 0.0,
    }
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_dimensions_count(variable: *const c_void) -> u64 {
    // SAFETY: a non-null input is a complete validated record.
    match unsafe { Header::read(variable) } {
        Some(Header::Legacy(_)) => 2,
        Some(Header::Array(a)) => a.dimension_count,
        _ => 0,
    }
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
/// Returned words borrow the record and may require unaligned reads.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_dimensions(variable: *const c_void) -> *const u64 {
    // SAFETY: the caller keeps the validated record alive for the returned pointer.
    unsafe { Header::read(variable) }.map_or(ptr::null(), |h| h.axes(variable).0)
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
/// Returned words borrow the record and may require unaligned reads.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_chunks(variable: *const c_void) -> *const u64 {
    // SAFETY: the caller keeps the validated record alive for the returned pointer.
    unsafe { Header::read(variable) }.map_or(ptr::null(), |h| h.axes(variable).1)
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_children_count(variable: *const c_void) -> u32 {
    // SAFETY: a non-null input is a complete validated record.
    unsafe { Header::read(variable) }
        .and_then(|h| h.children())
        .map_or(0, |(_, n)| n)
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
/// Provide disjoint aligned outputs for child_count u64s each.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_children(
    variable: *const c_void,
    child_offset: u32,
    child_count: u32,
    child_offsets: *mut u64,
    child_sizes: *mut u64,
) -> bool {
    if child_offsets.is_null() || child_sizes.is_null() {
        return false;
    }
    // SAFETY: a non-null input is a complete validated record.
    let Some((header, count)) = unsafe { Header::read(variable) }.and_then(|h| h.children()) else {
        return false;
    };
    if child_offset > count || child_count > count - child_offset {
        return false;
    }
    // SAFETY: both selected columns fit the validated record. The caller
    // supplies disjoint outputs. Copy bytes to accept unaligned sources.
    unsafe {
        let sizes = variable
            .cast::<u8>()
            .add(header + child_offset as usize * 8);
        let offsets = sizes.add(count as usize * 8);
        let bytes = child_count as usize * 8;
        ptr::copy_nonoverlapping(offsets, child_offsets.cast(), bytes);
        ptr::copy_nonoverlapping(sizes, child_sizes.cast(), bytes);
    }
    true
}

/// # Safety
/// Supply a complete, readable variable record validated for its declared lengths.
/// Provide disjoint aligned outputs for the pointer and length. The returned bytes borrow
/// the record and may be unaligned.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_scalar(
    variable: *const c_void,
    value: *mut *mut c_void,
    size: *mut u64,
) -> OmError_t {
    if variable.is_null() || value.is_null() || size.is_null() {
        return OmError_t::ERROR_INVALID_PARAMETER;
    }
    // SAFETY: the caller supplies a validated record, including the
    // length word for strings. Empty groups have no scalar value.
    let scalar = unsafe {
        match Header::read(variable) {
            Some(Header::Scalar(s)) if s.data_type != OmDataType_t::DATA_TYPE_NONE as u8 => {
                s.scalar(variable)
            }
            _ => None,
        }
    };
    let Some((source, len)) = scalar else {
        return OmError_t::ERROR_INVALID_DATA_TYPE;
    };
    // SAFETY: both outputs are non-null, writable and disjoint.
    unsafe {
        size.write(len as u64);
        value.write(source.cast_mut().cast());
    }
    OmError_t::ERROR_OK
}

// SAFETY: the caller has checked the complete, nonzero record size and
// supplies exclusive writable memory. The destination may be uninitialized.
unsafe fn record_writer<'a>(dst: *mut c_void, len: usize) -> record::Writer<'a> {
    let output = unsafe {
        ptr::write_bytes(dst.cast::<u8>(), 0, len);
        core::slice::from_raw_parts_mut(dst.cast(), len)
    };
    record::Writer::new(output)
}

// SAFETY: nonempty fields contain len readable bytes, disjoint from the
// output. The byte view also accepts unaligned numeric columns.
unsafe fn field<'a, T>(ptr: *const T, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(ptr.cast(), len) }
    }
}

/// # Safety
/// Pass a valid type discriminant. A zero return indicates an unsupported type or
/// unaddressable record.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_write_scalar_size(
    name_size: u16,
    children_count: u32,
    data_type: OmDataType_t,
    string_size: u64,
) -> usize {
    record::scalar_size(name_size, children_count, data_type, string_size).unwrap_or(0)
}

/// # Safety
/// Supply disjoint output sized by the matching nonzero size query. All nonempty inputs
/// must be readable for their declared lengths, including both child arrays. The value
/// must match the scalar type or contain string_size bytes for a string.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_write_scalar(
    dst: *mut c_void,
    name_size: u16,
    children_count: u32,
    children_offsets: *const u64,
    children_sizes: *const u64,
    name: *const core::ffi::c_char,
    data_type: OmDataType_t,
    value: *const c_void,
    string_size: usize,
) {
    let Some(len) = record::scalar_size(name_size, children_count, data_type, string_size as u64)
    else {
        return;
    };
    let value_len = data_type.fixed_scalar_size().unwrap_or(string_size);
    let n = children_count as usize * 8;
    // SAFETY: the checked size covers all columns and the scalar payload.
    unsafe {
        let mut writer = record_writer(dst, len);
        writer.prefix(
            data_type,
            OmCompression_t::COMPRESSION_NONE,
            name_size,
            children_count,
        );
        writer.put(field(children_sizes, n));
        writer.put(field(children_offsets, n));
        writer.scalar(data_type, field(value, value_len));
        writer.put(field(name, name_size as usize));
    }
}

/// # Safety
/// No pointer inputs. A zero return indicates an unaddressable record.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_write_numeric_array_size(
    name_size: u16,
    children_count: u32,
    dimension_count: u64,
) -> usize {
    record::array_size(name_size, children_count, dimension_count).unwrap_or(0)
}

/// # Safety
/// Supply disjoint output sized by the matching nonzero size query. All nonempty inputs
/// must be readable for their declared lengths, including both child arrays. Dimensions
/// and chunks must each cover dimension_count u64s.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_write_numeric_array(
    dst: *mut c_void,
    name_size: u16,
    children_count: u32,
    children_offsets: *const u64,
    children_sizes: *const u64,
    name: *const core::ffi::c_char,
    data_type: OmDataType_t,
    compression_type: OmCompression_t,
    scale_factor: f32,
    add_offset: f32,
    dimension_count: u64,
    dimensions: *const u64,
    chunks: *const u64,
    lut_size: u64,
    lut_offset: u64,
) {
    let Some(len) = record::array_size(name_size, children_count, dimension_count) else {
        return;
    };
    let children = children_count as usize * 8;
    let axes = dimension_count as usize * 8;
    // SAFETY: both pairs of columns fit the checked total size. The ABI
    // permits null pointers for empty fields and unaligned byte sources.
    unsafe {
        let mut writer = record_writer(dst, len);
        writer.prefix(data_type, compression_type, name_size, children_count);
        writer.array(
            &FileRange::new(lut_offset, lut_size),
            dimension_count,
            scale_factor,
            add_offset,
        );
        writer.put(field(children_sizes, children));
        writer.put(field(children_offsets, children));
        writer.put(field(dimensions, axes));
        writer.put(field(chunks, axes));
        writer.put(field(name, name_size as usize));
    }
}

/// Validate a bounded variable metadata record.
///
/// # Safety
/// Unless null, `src` must point to `buffer_size` initialized, readable bytes in
/// one allocation, unchanged for this call. No alignment beyond one byte is
/// required. Native callers should use [`crate::format::VariableView::parse`].
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_validate(src: *const c_void, buffer_size: u64) -> OmError_t {
    if src.is_null() {
        return OmError_t::ERROR_NOT_AN_OM_FILE;
    }
    let length = match usize::try_from(buffer_size) {
        Ok(length) if length <= isize::MAX as usize => length,
        _ => return OmError_t::ERROR_OUT_OF_BOUND_READ,
    };
    // SAFETY: the caller of this raw ABI must provide buffer_size readable bytes.
    // The bounded parser establishes all field and payload lengths before access.
    let bytes = unsafe { core::slice::from_raw_parts(src.cast::<u8>(), length) };
    match crate::format::VariableView::parse(bytes) {
        Ok(_) => OmError_t::ERROR_OK,
        Err(error) => error,
    }
}

// SAFETY: variable refers to a complete record with both shape columns.
unsafe fn chunk_index(
    variable: *const OmVariable_t,
) -> Result<crate::array::ChunkIndex, OmError_t> {
    use OmError_t::*;
    // SAFETY: the caller retains the complete, possibly unaligned metadata.
    let header = unsafe { Header::read(variable) }.ok_or(ERROR_INVALID_PARAMETER)?;
    let (dims, chunks) = header.axes(variable);
    let (rank, location) = match header {
        Header::Array(a) => (a.dimension_count, Some((a.lut_offset, a.lut_size))),
        Header::Legacy(_) => (2, None),
        Header::Scalar(_) => return Err(ERROR_INVALID_DATA_TYPE),
    };
    if rank == 0 {
        return Err(ERROR_INVALID_DIMENSIONS);
    }
    let n = crate::codec_adapter::span(rank, 16).map_err(|_| ERROR_INVALID_DIMENSIONS)?;
    // SAFETY: both validated columns contain n words and may be unaligned.
    let axes =
        (0..n).map(|i| unsafe { (dims.add(i).read_unaligned(), chunks.add(i).read_unaligned()) });
    crate::array::ChunkIndex::from_axes(axes, location)
}

/// Describe the entire LUT, ignoring selection and I/O budgets.
///
/// # Safety
/// Supply a complete validated variable and four independent writable words.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_chunk_index_read(
    variable: *const OmVariable_t,
    offset: *mut u64,
    size: *mut u64,
    data_offset: *mut u64,
    entry_count: *mut u64,
) -> OmError_t {
    if [offset, size, data_offset, entry_count]
        .iter()
        .any(|p| p.is_null())
    {
        return OmError_t::ERROR_INVALID_PARAMETER;
    }
    // SAFETY: the caller retains the metadata through this call.
    let index = match unsafe { chunk_index(variable) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let bytes = index.bytes();
    // SAFETY: all four destinations are writable and disjoint.
    unsafe {
        offset.write(bytes.start);
        size.write(bytes.end - bytes.start);
        data_offset.write(index.data_offset());
        entry_count.write(index.entry_count());
    }
    OmError_t::ERROR_OK
}

/// Decode all chunk boundaries, including the implicit legacy zero.
///
/// # Safety
/// Supply a validated variable, readable input_size bytes and disjoint
/// writable output_count words. Only a prefix may be written on failure.
#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_decode_chunk_index(
    variable: *const OmVariable_t,
    input: *const c_void,
    input_size: u64,
    output: *mut u64,
    output_count: u64,
) -> OmError_t {
    if input.is_null() || output.is_null() {
        return OmError_t::ERROR_INVALID_PARAMETER;
    }
    // SAFETY: the caller retains the metadata through this call.
    let index = match unsafe { chunk_index(variable) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let bytes = index.bytes();
    if input_size != bytes.end - bytes.start
        || output_count != index.entry_count()
        || crate::codec_adapter::span(input_size, 1).is_err()
        || crate::codec_adapter::span(output_count, 8).is_err()
    {
        return OmError_t::ERROR_OUT_OF_BOUND_READ;
    }
    // SAFETY: exact addressable sizes were checked above. Each entry
    // initializes one word without borrowing uninitialized output.
    let input = unsafe { core::slice::from_raw_parts(input.cast(), input_size as usize) };
    index
        .visit(input, |i, value| unsafe { output.add(i).write(value) })
        .err()
        .unwrap_or(OmError_t::ERROR_OK)
}
