use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;

use crate::common::{OmCompression_t, OmDataType_t, OmError_t};

/// The C structs have NO packed attribute and no internal padding gaps —
/// all fields happen to be naturally aligned within each struct.
/// We use #[repr(C)] to match the C ABI exactly.
///
/// ALIGNMENT CONTRACT: These structs are read from and written into Vec<u8>
/// byte buffers that are only 1-byte aligned. We must NEVER dereference a
/// field via a struct pointer that may be misaligned. Instead:
///   - For reads: use `ptr::read_unaligned(ptr as *const Struct)` into a
///     local stack copy, then access fields on the stack copy.
///   - For writes: use `ptr::write_unaligned(ptr as *mut Struct, value)`.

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

const _: () = assert!(size_of::<OmVariableV3_t>() == 8);
const _: () = assert!(size_of::<OmVariableArrayV3_t>() == 40);
const _: () = assert!(size_of::<OmHeaderV1_t>() == 40);
const _: () = assert!(size_of::<OmHeaderV3_t>() == 3);

/// Read a Struct from a potentially unaligned byte pointer into a stack copy.
/// Use the returned copy for all field access — never dereference the original pointer.
#[inline(always)]
unsafe fn read_struct<T: Copy>(ptr: *const u8) -> T {
    ptr::read_unaligned(ptr as *const T)
}

/// Read a u64 from a potentially unaligned byte pointer (for payload areas).
#[inline(always)]
unsafe fn read_u64_unaligned(ptr: *const u8) -> u64 {
    ptr::read_unaligned(ptr as *const u64)
}

/// Write a u64 to a potentially unaligned byte pointer.
#[inline(always)]
unsafe fn write_u64_unaligned(ptr: *mut u8, val: u64) {
    ptr::write_unaligned(ptr as *mut u64, val);
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_init(src: *const c_void) -> *const c_void {
    src
}

#[inline(always)]
pub unsafe fn _om_variable_memory_layout(variable: *const c_void) -> OmMemoryLayout_t {
    if variable.is_null() {
        return OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR;
    }
    let meta: OmHeaderV3_t = read_struct(variable as *const u8);
    if meta.magic_number1 == b'O'
        && meta.magic_number2 == b'M'
        && (meta.version == 1 || meta.version == 2)
    {
        return OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY;
    }
    let var: OmVariableV3_t = read_struct(variable as *const u8);
    if var.data_type >= OmDataType_t::DATA_TYPE_INT8_ARRAY as u8
        && var.data_type <= OmDataType_t::DATA_TYPE_DOUBLE_ARRAY as u8
    {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY
    } else {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_name(
    variable: *const c_void,
    length: *mut u16,
) -> *const i8 {
    if variable.is_null() || length.is_null() {
        if !length.is_null() {
            *length = 0;
        }
        return ptr::null();
    }
    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => {
            *length = 0;
            ptr::null()
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => {
            let meta: OmVariableArrayV3_t = read_struct(variable as *const u8);
            let name = (variable as *const u8)
                .add(size_of::<OmVariableArrayV3_t>())
                .add(16 * meta.children_count as usize)
                .add(16 * meta.dimension_count as usize);
            *length = meta.name_size;
            name as *const i8
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => {
            let meta: OmVariableV3_t = read_struct(variable as *const u8);
            let base = (variable as *const u8)
                .add(size_of::<OmVariableV3_t>())
                .add(16 * meta.children_count as usize);
            let dt = meta.data_type;
            let name_ptr = if dt == OmDataType_t::DATA_TYPE_NONE as u8 {
                base
            } else if dt == OmDataType_t::DATA_TYPE_INT8 as u8
                || dt == OmDataType_t::DATA_TYPE_UINT8 as u8
            {
                base.add(1)
            } else if dt == OmDataType_t::DATA_TYPE_INT16 as u8
                || dt == OmDataType_t::DATA_TYPE_UINT16 as u8
            {
                base.add(2)
            } else if dt == OmDataType_t::DATA_TYPE_INT32 as u8
                || dt == OmDataType_t::DATA_TYPE_UINT32 as u8
                || dt == OmDataType_t::DATA_TYPE_FLOAT as u8
            {
                base.add(4)
            } else if dt == OmDataType_t::DATA_TYPE_INT64 as u8
                || dt == OmDataType_t::DATA_TYPE_UINT64 as u8
                || dt == OmDataType_t::DATA_TYPE_DOUBLE as u8
            {
                base.add(8)
            } else if dt == OmDataType_t::DATA_TYPE_STRING as u8 {
                let string_size = read_u64_unaligned(base);
                base.add(size_of::<u64>()).add(string_size as usize)
            } else {
                *length = 0;
                return ptr::null();
            };
            *length = meta.name_size;
            name_ptr as *const i8
        }
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_type(variable: *const c_void) -> OmDataType_t {
    if variable.is_null() {
        return OmDataType_t::DATA_TYPE_NONE;
    }
    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => OmDataType_t::DATA_TYPE_FLOAT_ARRAY,
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY | OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => {
            let meta: OmVariableV3_t = read_struct(variable as *const u8);
            OmDataType_t::try_from(meta.data_type).unwrap_or(OmDataType_t::DATA_TYPE_NONE)
        }
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_compression(variable: *const c_void) -> OmCompression_t {
    if variable.is_null() {
        return OmCompression_t::COMPRESSION_NONE;
    }
    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => {
            let meta: OmHeaderV1_t = read_struct(variable as *const u8);
            if meta.version == 1 {
                OmCompression_t::COMPRESSION_PFOR_DELTA2D_INT16
            } else {
                OmCompression_t::try_from(meta.compression_type)
                    .unwrap_or(OmCompression_t::COMPRESSION_NONE)
            }
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY | OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => {
            let meta: OmVariableV3_t = read_struct(variable as *const u8);
            OmCompression_t::try_from(meta.compression_type)
                .unwrap_or(OmCompression_t::COMPRESSION_NONE)
        }
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_scale_factor(variable: *const c_void) -> f32 {
    if variable.is_null() {
        return 1.0;
    }
    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => {
            read_struct::<OmHeaderV1_t>(variable as *const u8).scale_factor
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => {
            read_struct::<OmVariableArrayV3_t>(variable as *const u8).scale_factor
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => 1.0,
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_add_offset(variable: *const c_void) -> f32 {
    if variable.is_null() {
        return 0.0;
    }
    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => 0.0,
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => {
            read_struct::<OmVariableArrayV3_t>(variable as *const u8).add_offset
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => 0.0,
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_dimensions_count(variable: *const c_void) -> u64 {
    if variable.is_null() {
        return 0;
    }
    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => 2,
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => {
            read_struct::<OmVariableArrayV3_t>(variable as *const u8).dimension_count
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => 0,
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_dimensions(variable: *const c_void) -> *const u64 {
    if variable.is_null() {
        return ptr::null();
    }
    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => {
            // dim0 is at offset 8 in OmHeaderV1_t (after u8,u8,u8,u8,f32 = 8 bytes)
            (variable as *const u8).add(8) as *const u64
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => {
            let meta: OmVariableArrayV3_t = read_struct(variable as *const u8);
            (variable as *const u8)
                .add(size_of::<OmVariableArrayV3_t>())
                .add(16 * meta.children_count as usize) as *const u64
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => ptr::null(),
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_chunks(variable: *const c_void) -> *const u64 {
    if variable.is_null() {
        return ptr::null();
    }
    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => {
            // chunk0 is at offset 24 in OmHeaderV1_t
            (variable as *const u8).add(24) as *const u64
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => {
            let meta: OmVariableArrayV3_t = read_struct(variable as *const u8);
            (variable as *const u8)
                .add(size_of::<OmVariableArrayV3_t>())
                .add(16 * meta.children_count as usize)
                .add(8 * meta.dimension_count as usize) as *const u64
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => ptr::null(),
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_children_count(variable: *const c_void) -> u32 {
    if variable.is_null() {
        return 0;
    }
    match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => 0,
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY | OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => {
            read_struct::<OmVariableV3_t>(variable as *const u8).children_count
        }
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_children(
    variable: *const c_void,
    child_offset: u32,
    child_count: u32,
    child_offsets: *mut u64,
    child_sizes: *mut u64,
) -> bool {
    if variable.is_null() || child_offsets.is_null() || child_sizes.is_null() {
        return false;
    }
    let sizeof_variable: usize = match _om_variable_memory_layout(variable) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => return false,
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => size_of::<OmVariableArrayV3_t>(),
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => size_of::<OmVariableV3_t>(),
    };
    let meta: OmVariableV3_t = read_struct(variable as *const u8);
    if (child_offset as u64).wrapping_add(child_count as u64) > meta.children_count as u64 {
        return false;
    }
    let base = (variable as *const u8).add(sizeof_variable);
    let sizes_ptr = base;
    let offsets_ptr = base.add(meta.children_count as usize * size_of::<u64>());
    for n in 0..child_count as usize {
        *child_offsets.add(n) =
            read_u64_unaligned(offsets_ptr.add((n + child_offset as usize) * size_of::<u64>()));
        *child_sizes.add(n) =
            read_u64_unaligned(sizes_ptr.add((n + child_offset as usize) * size_of::<u64>()));
    }
    true
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_get_scalar(
    variable: *const c_void,
    value: *mut *mut c_void,
    size: *mut u64,
) -> OmError_t {
    if !matches!(
        _om_variable_memory_layout(variable),
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR
    ) {
        return OmError_t::ERROR_INVALID_DATA_TYPE;
    }
    let meta: OmVariableV3_t = read_struct(variable as *const u8);
    let src = (variable as *const u8)
        .add(size_of::<OmVariableV3_t>())
        .add(16 * meta.children_count as usize);
    let dt = meta.data_type;
    if dt == OmDataType_t::DATA_TYPE_INT8 as u8 || dt == OmDataType_t::DATA_TYPE_UINT8 as u8 {
        *value = src as *mut c_void;
        *size = 1;
        OmError_t::ERROR_OK
    } else if dt == OmDataType_t::DATA_TYPE_INT16 as u8
        || dt == OmDataType_t::DATA_TYPE_UINT16 as u8
    {
        *value = src as *mut c_void;
        *size = 2;
        OmError_t::ERROR_OK
    } else if dt == OmDataType_t::DATA_TYPE_INT32 as u8
        || dt == OmDataType_t::DATA_TYPE_UINT32 as u8
        || dt == OmDataType_t::DATA_TYPE_FLOAT as u8
    {
        *value = src as *mut c_void;
        *size = 4;
        OmError_t::ERROR_OK
    } else if dt == OmDataType_t::DATA_TYPE_INT64 as u8
        || dt == OmDataType_t::DATA_TYPE_UINT64 as u8
        || dt == OmDataType_t::DATA_TYPE_DOUBLE as u8
    {
        *value = src as *mut c_void;
        *size = 8;
        OmError_t::ERROR_OK
    } else if dt == OmDataType_t::DATA_TYPE_STRING as u8 {
        let string_size = read_u64_unaligned(src);
        *value = src.add(size_of::<u64>()) as *mut c_void;
        *size = string_size;
        OmError_t::ERROR_OK
    } else {
        OmError_t::ERROR_INVALID_DATA_TYPE
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_write_scalar_size(
    name_size: u16,
    children_count: u32,
    data_type: OmDataType_t,
    string_size: u64,
) -> usize {
    let base = size_of::<OmVariableV3_t>()
        .wrapping_add(name_size as usize)
        .wrapping_add((children_count as usize) * 16);
    let dt = data_type as u8;
    if dt == OmDataType_t::DATA_TYPE_NONE as u8 {
        base
    } else if dt == OmDataType_t::DATA_TYPE_INT8 as u8 || dt == OmDataType_t::DATA_TYPE_UINT8 as u8
    {
        base.wrapping_add(1)
    } else if dt == OmDataType_t::DATA_TYPE_INT16 as u8
        || dt == OmDataType_t::DATA_TYPE_UINT16 as u8
    {
        base.wrapping_add(2)
    } else if dt == OmDataType_t::DATA_TYPE_INT32 as u8
        || dt == OmDataType_t::DATA_TYPE_UINT32 as u8
        || dt == OmDataType_t::DATA_TYPE_FLOAT as u8
    {
        base.wrapping_add(4)
    } else if dt == OmDataType_t::DATA_TYPE_INT64 as u8
        || dt == OmDataType_t::DATA_TYPE_UINT64 as u8
        || dt == OmDataType_t::DATA_TYPE_DOUBLE as u8
    {
        base.wrapping_add(8)
    } else if dt == OmDataType_t::DATA_TYPE_STRING as u8 {
        base.wrapping_add(size_of::<u64>())
            .wrapping_add(string_size as usize)
    } else {
        0
    }
}

unsafe fn _om_variable_write_children(
    dst: *mut u8,
    children_count: u32,
    children_offsets: *const u64,
    children_sizes: *const u64,
) {
    let sizes_ptr = dst;
    let offsets_ptr = dst.add((children_count as usize) * size_of::<u64>());
    for i in 0..children_count as usize {
        write_u64_unaligned(
            sizes_ptr.add(i * size_of::<u64>()),
            ptr::read_unaligned(children_sizes.add(i)),
        );
        write_u64_unaligned(
            offsets_ptr.add(i * size_of::<u64>()),
            ptr::read_unaligned(children_offsets.add(i)),
        );
    }
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_write_scalar(
    dst: *mut c_void,
    name_size: u16,
    children_count: u32,
    children_offsets: *const u64,
    children_sizes: *const u64,
    name: *const i8,
    data_type: OmDataType_t,
    value: *const c_void,
    string_size: usize,
) {
    let dst_ptr = dst as *mut u8;
    // Write header into potentially-unaligned byte buffer
    ptr::write_unaligned(
        dst_ptr as *mut OmVariableV3_t,
        OmVariableV3_t {
            data_type: data_type as u8,
            compression_type: OmCompression_t::COMPRESSION_NONE as u8,
            name_size,
            children_count,
        },
    );
    _om_variable_write_children(
        dst_ptr.add(size_of::<OmVariableV3_t>()),
        children_count,
        children_offsets,
        children_sizes,
    );
    let dest_value = dst_ptr
        .add(size_of::<OmVariableV3_t>())
        .add(16 * children_count as usize);
    let mut value_size: usize = 0;
    let dt = data_type as u8;
    if dt == OmDataType_t::DATA_TYPE_NONE as u8 {
        value_size = 0;
    } else if dt == OmDataType_t::DATA_TYPE_INT8 as u8 || dt == OmDataType_t::DATA_TYPE_UINT8 as u8
    {
        *dest_value = *(value as *const u8);
        value_size = 1;
    } else if dt == OmDataType_t::DATA_TYPE_INT16 as u8
        || dt == OmDataType_t::DATA_TYPE_UINT16 as u8
    {
        ptr::write_unaligned(
            dest_value as *mut i16,
            ptr::read_unaligned(value as *const i16),
        );
        value_size = 2;
    } else if dt == OmDataType_t::DATA_TYPE_INT32 as u8
        || dt == OmDataType_t::DATA_TYPE_UINT32 as u8
        || dt == OmDataType_t::DATA_TYPE_FLOAT as u8
    {
        ptr::write_unaligned(
            dest_value as *mut i32,
            ptr::read_unaligned(value as *const i32),
        );
        value_size = 4;
    } else if dt == OmDataType_t::DATA_TYPE_INT64 as u8
        || dt == OmDataType_t::DATA_TYPE_UINT64 as u8
        || dt == OmDataType_t::DATA_TYPE_DOUBLE as u8
    {
        ptr::write_unaligned(
            dest_value as *mut i64,
            ptr::read_unaligned(value as *const i64),
        );
        value_size = 8;
    } else if dt == OmDataType_t::DATA_TYPE_STRING as u8 {
        let string = value as *const u8;
        write_u64_unaligned(dest_value, string_size as u64);
        let dest_string = dest_value.add(size_of::<u64>());
        ptr::copy_nonoverlapping(string, dest_string, string_size);
        value_size = size_of::<u64>().wrapping_add(string_size);
    }
    let dest_name = dest_value.add(value_size);
    ptr::copy_nonoverlapping(name as *const u8, dest_name, name_size as usize);
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_write_numeric_array_size(
    name_size: u16,
    children_count: u32,
    dimension_count: u64,
) -> usize {
    size_of::<OmVariableArrayV3_t>()
        .wrapping_add(name_size as usize)
        .wrapping_add((children_count as usize) * 16)
        .wrapping_add((dimension_count as usize) * 16)
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_write_numeric_array(
    dst: *mut c_void,
    name_size: u16,
    children_count: u32,
    children_offsets: *const u64,
    children_sizes: *const u64,
    name: *const i8,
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
    let dst_ptr = dst as *mut u8;
    // Write header into potentially-unaligned byte buffer
    ptr::write_unaligned(
        dst_ptr as *mut OmVariableArrayV3_t,
        OmVariableArrayV3_t {
            data_type: data_type as u8,
            compression_type: compression_type as u8,
            name_size,
            children_count,
            lut_size,
            lut_offset,
            dimension_count,
            scale_factor,
            add_offset,
        },
    );
    _om_variable_write_children(
        dst_ptr.add(size_of::<OmVariableArrayV3_t>()),
        children_count,
        children_offsets,
        children_sizes,
    );
    let base_dimensions = dst_ptr
        .add(size_of::<OmVariableArrayV3_t>())
        .add(16 * children_count as usize);
    let base_chunks = base_dimensions.add(8 * dimension_count as usize);
    for i in 0..dimension_count as usize {
        ptr::write_unaligned(
            base_dimensions.add(i * 8) as *mut u64,
            ptr::read_unaligned(dimensions.add(i)),
        );
        ptr::write_unaligned(
            base_chunks.add(i * 8) as *mut u64,
            ptr::read_unaligned(chunks.add(i)),
        );
    }
    let base_name = base_dimensions.add(16 * dimension_count as usize);
    ptr::copy_nonoverlapping(name as *const u8, base_name, name_size as usize);
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_validate(src: *const c_void, buffer_size: u64) -> OmError_t {
    if src.is_null() {
        return OmError_t::ERROR_NOT_AN_OM_FILE;
    }
    if buffer_size < size_of::<OmHeaderV3_t>() as u64 {
        return OmError_t::ERROR_NOT_AN_OM_FILE;
    }
    match _om_variable_memory_layout(src) {
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_LEGACY => {
            if buffer_size < size_of::<OmHeaderV1_t>() as u64 {
                return OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            let meta: OmHeaderV1_t = read_struct(src as *const u8);
            if meta.dim0 == 0 || meta.dim1 == 0 {
                return OmError_t::ERROR_INVALID_DIMENSIONS;
            }
            if meta.chunk0 == 0 || meta.chunk0 > meta.dim0 {
                return OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS;
            }
            if meta.chunk1 == 0 || meta.chunk1 > meta.dim1 {
                return OmError_t::ERROR_INVALID_CHUNK_DIMENSIONS;
            }
            OmError_t::ERROR_OK
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_ARRAY => {
            if buffer_size < size_of::<OmVariableArrayV3_t>() as u64 {
                return OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            let meta: OmVariableArrayV3_t = read_struct(src as *const u8);
            let expected = om_variable_write_numeric_array_size(
                meta.name_size,
                meta.children_count,
                meta.dimension_count,
            );
            if (expected as u64) > buffer_size {
                return OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            if meta.dimension_count == 0 {
                return OmError_t::ERROR_INVALID_DIMENSIONS;
            }
            OmError_t::ERROR_OK
        }
        OmMemoryLayout_t::OM_MEMORY_LAYOUT_SCALAR => {
            if buffer_size < size_of::<OmVariableV3_t>() as u64 {
                return OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            let meta: OmVariableV3_t = read_struct(src as *const u8);
            let string_size: u64 = if meta.data_type == OmDataType_t::DATA_TYPE_STRING as u8 {
                let string_size_offset =
                    size_of::<OmVariableV3_t>() as u64 + 16 * meta.children_count as u64;
                if string_size_offset + size_of::<u64>() as u64 > buffer_size {
                    return OmError_t::ERROR_OUT_OF_BOUND_READ;
                }
                read_u64_unaligned((src as *const u8).add(string_size_offset as usize))
            } else {
                0
            };
            let data_type = match OmDataType_t::try_from(meta.data_type) {
                Ok(value) => value,
                Err(()) => return OmError_t::ERROR_INVALID_DATA_TYPE,
            };
            let expected = om_variable_write_scalar_size(
                meta.name_size,
                meta.children_count,
                data_type,
                string_size,
            );
            if (expected as u64) > buffer_size {
                return OmError_t::ERROR_OUT_OF_BOUND_READ;
            }
            OmError_t::ERROR_OK
        }
    }
}
