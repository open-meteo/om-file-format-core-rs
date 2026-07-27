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
///
/// Opaque type matching C's `typedef void* OmVariable_t`.
#[allow(non_camel_case_types, reason = "C ABI spelling")]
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
#[allow(non_camel_case_types, reason = "C ABI spelling")]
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
    if child_offset
        .checked_add(child_count)
        .is_none_or(|end| end > meta.children_count)
    {
        return false;
    }
    let output_bytes = child_count as usize * size_of::<u64>();
    if crate::common::byte_ranges_overlap(
        child_offsets.cast(),
        output_bytes,
        child_sizes.cast(),
        output_bytes,
    ) {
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
    if variable.is_null() || value.is_null() || size.is_null() {
        return OmError_t::ERROR_INVALID_PARAMETER;
    }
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

pub unsafe fn om_variable_write_scalar_size(
    name_size: u16,
    children_count: u32,
    data_type: OmDataType_t,
    string_size: u64,
) -> usize {
    let string_size = match usize::try_from(string_size) {
        Ok(value) => value,
        Err(_) => return 0,
    };
    crate::api::scalar_variable_size(
        name_size as usize,
        children_count as usize,
        data_type.into(),
        string_size,
    )
    .unwrap_or(0)
}

#[cfg_attr(
    not(feature = "benchmark-no-export"),
    export_name = "om_variable_write_scalar_size"
)]
#[cfg_attr(feature = "benchmark-no-export", allow(dead_code))]
pub unsafe extern "C" fn om_variable_write_scalar_size_ffi(
    name_size: u16,
    children_count: u32,
    data_type: u32,
    string_size: u64,
) -> usize {
    let data_type = match u8::try_from(data_type)
        .ok()
        .and_then(|raw| OmDataType_t::try_from(raw).ok())
    {
        Some(value) => value,
        None => return 0,
    };
    om_variable_write_scalar_size(name_size, children_count, data_type, string_size)
}

pub unsafe fn om_variable_write_scalar(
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
    let native_type: crate::api::DataType = data_type.into();
    let value_size = if native_type == crate::api::DataType::String {
        string_size
    } else {
        match native_type.element_size() {
            Some(value) => value,
            None => return,
        }
    };
    let output_size = match crate::api::scalar_variable_size(
        name_size as usize,
        children_count as usize,
        native_type,
        string_size,
    ) {
        Ok(value) => value,
        Err(_) => return,
    };
    if dst.is_null()
        || (name_size > 0 && name.is_null())
        || (value_size > 0 && value.is_null())
        || (children_count > 0 && (children_offsets.is_null() || children_sizes.is_null()))
    {
        return;
    }
    let children_bytes = children_count as usize * size_of::<u64>();
    if crate::common::byte_ranges_overlap(dst.cast(), output_size, name.cast(), name_size as usize)
        || crate::common::byte_ranges_overlap(dst.cast(), output_size, value.cast(), value_size)
        || crate::common::byte_ranges_overlap(
            dst.cast(),
            output_size,
            children_offsets.cast(),
            children_bytes,
        )
        || crate::common::byte_ranges_overlap(
            dst.cast(),
            output_size,
            children_sizes.cast(),
            children_bytes,
        )
    {
        return;
    }
    let mut children = Vec::new();
    if children.try_reserve_exact(children_count as usize).is_err() {
        return;
    }
    for index in 0..children_count as usize {
        children.push(crate::api::Child {
            offset: ptr::read_unaligned(children_offsets.add(index)),
            size: ptr::read_unaligned(children_sizes.add(index)),
        });
    }
    let name = if name_size == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(name.cast::<u8>(), name_size as usize)
    };
    let value = if value_size == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(value.cast::<u8>(), value_size)
    };
    let output = core::slice::from_raw_parts_mut(dst.cast::<u8>(), output_size);
    let _ = crate::api::write_scalar_variable(output, name, &children, native_type, value);
}

#[cfg_attr(
    not(feature = "benchmark-no-export"),
    export_name = "om_variable_write_scalar"
)]
#[cfg_attr(feature = "benchmark-no-export", allow(dead_code))]
pub unsafe extern "C" fn om_variable_write_scalar_ffi(
    dst: *mut c_void,
    name_size: u16,
    children_count: u32,
    children_offsets: *const u64,
    children_sizes: *const u64,
    name: *const i8,
    data_type: u32,
    value: *const c_void,
    string_size: usize,
) {
    let data_type = match u8::try_from(data_type)
        .ok()
        .and_then(|raw| OmDataType_t::try_from(raw).ok())
    {
        Some(value) => value,
        None => return,
    };
    om_variable_write_scalar(
        dst,
        name_size,
        children_count,
        children_offsets,
        children_sizes,
        name,
        data_type,
        value,
        string_size,
    );
}

pub unsafe fn om_variable_write_numeric_array_size(
    name_size: u16,
    children_count: u32,
    dimension_count: u64,
) -> usize {
    let dimensions = match usize::try_from(dimension_count) {
        Ok(value) => value,
        Err(_) => return 0,
    };
    crate::api::array_variable_size(name_size as usize, children_count as usize, dimensions)
        .unwrap_or(0)
}

#[cfg_attr(
    not(feature = "benchmark-no-export"),
    export_name = "om_variable_write_numeric_array_size"
)]
#[cfg_attr(feature = "benchmark-no-export", allow(dead_code))]
pub unsafe extern "C" fn om_variable_write_numeric_array_size_ffi(
    name_size: u16,
    children_count: u32,
    dimension_count: u64,
) -> usize {
    om_variable_write_numeric_array_size(name_size, children_count, dimension_count)
}

pub unsafe fn om_variable_write_numeric_array(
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
    let dimension_count = match usize::try_from(dimension_count) {
        Ok(value) if value <= isize::MAX as usize / size_of::<u64>() => value,
        Err(_) => return,
        _ => return,
    };
    if dst.is_null()
        || dimensions.is_null()
        || chunks.is_null()
        || (name_size > 0 && name.is_null())
        || (children_count > 0 && (children_offsets.is_null() || children_sizes.is_null()))
    {
        return;
    }
    let dimensions_ptr = dimensions;
    let chunks_ptr = chunks;
    let dimensions_u64 = core::slice::from_raw_parts(dimensions, dimension_count);
    let chunks_u64 = core::slice::from_raw_parts(chunks, dimension_count);
    let dimensions = match dimensions_u64
        .iter()
        .map(|&value| usize::try_from(value))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(value) => value,
        Err(_) => return,
    };
    let chunks = match chunks_u64
        .iter()
        .map(|&value| usize::try_from(value))
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(value) => value,
        Err(_) => return,
    };
    let mut children = Vec::new();
    if children.try_reserve_exact(children_count as usize).is_err() {
        return;
    }
    for index in 0..children_count as usize {
        children.push(crate::api::Child {
            offset: ptr::read_unaligned(children_offsets.add(index)),
            size: ptr::read_unaligned(children_sizes.add(index)),
        });
    }
    let name = if name_size == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(name.cast::<u8>(), name_size as usize)
    };
    let output_size = match crate::api::array_variable_size(
        name_size as usize,
        children_count as usize,
        dimension_count,
    ) {
        Ok(value) => value,
        Err(_) => return,
    };
    let children_bytes = children_count as usize * size_of::<u64>();
    let dimensions_bytes = dimension_count * size_of::<u64>();
    if crate::common::byte_ranges_overlap(
        dst.cast(),
        output_size,
        name.as_ptr(),
        name_size as usize,
    ) || crate::common::byte_ranges_overlap(
        dst.cast(),
        output_size,
        children_offsets.cast(),
        children_bytes,
    ) || crate::common::byte_ranges_overlap(
        dst.cast(),
        output_size,
        children_sizes.cast(),
        children_bytes,
    ) || crate::common::byte_ranges_overlap(
        dst.cast(),
        output_size,
        dimensions_ptr.cast(),
        dimensions_bytes,
    ) || crate::common::byte_ranges_overlap(
        dst.cast(),
        output_size,
        chunks_ptr.cast(),
        dimensions_bytes,
    ) {
        return;
    }
    let output = core::slice::from_raw_parts_mut(dst.cast::<u8>(), output_size);
    let _ = crate::api::write_array_variable(
        output,
        crate::api::ArrayMetadata {
            name,
            children: &children,
            data_type: data_type.into(),
            compression: compression_type.into(),
            scale_factor,
            add_offset,
            dimensions: &dimensions,
            chunks: &chunks,
            lut_size,
            lut_offset,
        },
    );
}

#[cfg_attr(
    not(feature = "benchmark-no-export"),
    export_name = "om_variable_write_numeric_array"
)]
#[cfg_attr(feature = "benchmark-no-export", allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn om_variable_write_numeric_array_ffi(
    dst: *mut c_void,
    name_size: u16,
    children_count: u32,
    children_offsets: *const u64,
    children_sizes: *const u64,
    name: *const i8,
    data_type: u32,
    compression_type: u32,
    scale_factor: f32,
    add_offset: f32,
    dimension_count: u64,
    dimensions: *const u64,
    chunks: *const u64,
    lut_size: u64,
    lut_offset: u64,
) {
    let data_type = match u8::try_from(data_type)
        .ok()
        .and_then(|raw| OmDataType_t::try_from(raw).ok())
    {
        Some(value) => value,
        None => return,
    };
    let compression_type = match u8::try_from(compression_type)
        .ok()
        .and_then(|raw| OmCompression_t::try_from(raw).ok())
    {
        Some(value) => value,
        None => return,
    };
    om_variable_write_numeric_array(
        dst,
        name_size,
        children_count,
        children_offsets,
        children_sizes,
        name,
        data_type,
        compression_type,
        scale_factor,
        add_offset,
        dimension_count,
        dimensions,
        chunks,
        lut_size,
        lut_offset,
    );
}

#[cfg_attr(not(feature = "benchmark-no-export"), no_mangle)]
pub unsafe extern "C" fn om_variable_validate(src: *const c_void, buffer_size: u64) -> OmError_t {
    if src.is_null() {
        return OmError_t::ERROR_NOT_AN_OM_FILE;
    }
    let length = match usize::try_from(buffer_size) {
        Ok(value) if value <= isize::MAX as usize => value,
        _ => return OmError_t::ERROR_OUT_OF_BOUND_READ,
    };
    let bytes = core::slice::from_raw_parts(src.cast::<u8>(), length);
    crate::api::validate_variable_bytes(bytes)
        .map(|()| OmError_t::ERROR_OK)
        .unwrap_or_else(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{
        array_variable_size, scalar_variable_size, write_array_variable, write_scalar_variable,
        ArrayMetadata, Child, Compression, DataType,
    };

    fn records() -> Vec<Vec<u8>> {
        let mut legacy = vec![0; size_of::<OmHeaderV1_t>()];
        legacy[0..3].copy_from_slice(b"OM\x02");
        legacy[3] = Compression::PforDelta2dInt16 as u8;
        legacy[4..8].copy_from_slice(&1.0f32.to_bits().to_ne_bytes());
        for (offset, value) in [(8, 8u64), (16, 9), (24, 4), (32, 3)] {
            legacy[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
        }

        let children = [Child { offset: 9, size: 7 }];
        let mut scalar = vec![0; scalar_variable_size(4, 1, DataType::String, 5).unwrap()];
        write_scalar_variable(&mut scalar, b"name", &children, DataType::String, b"value").unwrap();

        let dimensions = [10, 20];
        let chunks = [5, 4];
        let mut array = vec![0; array_variable_size(4, 1, 2).unwrap()];
        write_array_variable(
            &mut array,
            ArrayMetadata {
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
            },
        )
        .unwrap();
        vec![legacy, scalar, array]
    }

    #[test]
    fn length_aware_c_validation_matches_native_for_every_prefix() {
        for record in records() {
            for length in 0..=record.len() {
                let native = crate::api::validate_variable_bytes(&record[..length])
                    .map(|()| OmError_t::ERROR_OK)
                    .unwrap_or_else(Into::into);
                let ffi = unsafe {
                    om_variable_validate(record.as_ptr().cast(), u64::try_from(length).unwrap())
                };
                assert_eq!(ffi, native, "validation differed at {length}");
            }
        }
    }

    #[test]
    fn length_aware_c_validation_rejects_unrepresentable_size_before_reading() {
        let byte = 0u8;
        assert_eq!(
            unsafe { om_variable_validate((&raw const byte).cast(), u64::MAX) },
            OmError_t::ERROR_OUT_OF_BOUND_READ
        );
    }

    #[test]
    fn c_shim_variable_writers_reject_invalid_discriminants_without_writing() {
        assert_eq!(
            unsafe { om_variable_write_scalar_size_ffi(0, 0, u32::MAX, 0) },
            0
        );
        let mut output = [0xa5u8; 64];
        unsafe {
            om_variable_write_scalar_ffi(
                output.as_mut_ptr().cast(),
                0,
                0,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                u32::MAX,
                core::ptr::null(),
                0,
            );
            om_variable_write_numeric_array_ffi(
                output.as_mut_ptr().cast(),
                0,
                0,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                u32::MAX,
                u32::MAX,
                1.0,
                0.0,
                0,
                core::ptr::null(),
                core::ptr::null(),
                0,
                0,
            );
        }
        assert_eq!(output, [0xa5; 64]);
    }
}
