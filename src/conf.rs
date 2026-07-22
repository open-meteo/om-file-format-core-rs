#![allow(dead_code)]

pub const P4D_MAX: usize = 256;
pub const CACHE_LINE_SIZE: usize = 64;
pub const PREFETCH_DISTANCE: usize = CACHE_LINE_SIZE * 4;

#[inline(always)]
pub fn bsr32(x: u32) -> u32 {
    if x == 0 {
        0
    } else {
        32 - x.leading_zeros()
    }
}

#[inline(always)]
pub fn __bsr32(x: u32) -> u32 {
    31 - x.leading_zeros()
}

#[inline(always)]
pub fn bsr64(x: u64) -> u32 {
    if x == 0 {
        0
    } else {
        64 - x.leading_zeros()
    }
}

#[inline(always)]
pub fn __bsr64(x: u64) -> u32 {
    63 - x.leading_zeros()
}

#[inline(always)]
pub fn ctz32(x: u32) -> u32 {
    x.trailing_zeros()
}

#[inline(always)]
pub fn ctz64(x: u64) -> u32 {
    x.trailing_zeros()
}

#[inline(always)]
pub fn clz32(x: u32) -> u32 {
    x.leading_zeros()
}

#[inline(always)]
pub fn clz64(x: u64) -> u32 {
    x.leading_zeros()
}

#[inline(always)]
pub fn popcnt32(x: u32) -> u32 {
    x.count_ones()
}

#[inline(always)]
pub fn popcnt64(x: u64) -> u32 {
    x.count_ones()
}

#[inline(always)]
pub fn bswap16(x: u16) -> u16 {
    x.swap_bytes()
}

#[inline(always)]
pub fn bswap32(x: u32) -> u32 {
    x.swap_bytes()
}

#[inline(always)]
pub fn bswap64(x: u64) -> u64 {
    x.swap_bytes()
}

#[inline(always)]
pub fn rol32(x: u32, s: u32) -> u32 {
    x.rotate_left(s)
}

#[inline(always)]
pub fn ror32(x: u32, s: u32) -> u32 {
    x.rotate_right(s)
}

#[inline(always)]
pub fn rol64(x: u64, s: u32) -> u64 {
    x.rotate_left(s)
}

#[inline(always)]
pub fn ror64(x: u64, s: u32) -> u64 {
    x.rotate_right(s)
}

#[inline(always)]
pub fn bzhi32(u: u32, b: u32) -> u32 {
    if b >= 32 {
        u
    } else {
        u & ((1u32 << b) - 1)
    }
}

#[inline(always)]
pub fn bzhi64(u: u64, b: u32) -> u64 {
    if b >= 64 {
        u
    } else {
        u & ((1u64 << b) - 1)
    }
}

#[inline(always)]
pub fn clamp<T: PartialOrd>(x: T, low: T, high: T) -> T {
    if x > high {
        high
    } else if x < low {
        low
    } else {
        x
    }
}

#[inline(always)]
pub fn size_roundup(n: usize, a: usize) -> usize {
    (n + (a - 1)) & !(a - 1)
}

#[inline(always)]
pub fn ctou16(cp: *const u8) -> u16 {
    unsafe { core::ptr::read_unaligned(cp as *const u16) }
}

#[inline(always)]
pub fn ctou32(cp: *const u8) -> u32 {
    unsafe { core::ptr::read_unaligned(cp as *const u32) }
}

#[inline(always)]
pub fn ctou64(cp: *const u8) -> u64 {
    unsafe { core::ptr::read_unaligned(cp as *const u64) }
}

#[inline(always)]
pub fn ctof32(cp: *const u8) -> f32 {
    unsafe { core::ptr::read_unaligned(cp as *const f32) }
}

#[inline(always)]
pub fn ctof64(cp: *const u8) -> f64 {
    unsafe { core::ptr::read_unaligned(cp as *const f64) }
}

#[inline(always)]
pub fn stou16(cp: *mut u8, x: u16) {
    unsafe {
        core::ptr::write_unaligned(cp as *mut u16, x);
    }
}

#[inline(always)]
pub fn stou32(cp: *mut u8, x: u32) {
    unsafe {
        core::ptr::write_unaligned(cp as *mut u32, x);
    }
}

#[inline(always)]
pub fn stou64(cp: *mut u8, x: u64) {
    unsafe {
        core::ptr::write_unaligned(cp as *mut u64, x);
    }
}

#[inline(always)]
pub fn stof32(cp: *mut u8, x: f32) {
    unsafe {
        core::ptr::write_unaligned(cp as *mut f32, x);
    }
}

#[inline(always)]
pub fn stof64(cp: *mut u8, x: f64) {
    unsafe {
        core::ptr::write_unaligned(cp as *mut f64, x);
    }
}

#[macro_export]
macro_rules! TEMPLATE2 {
    ($x:ident, $y:ident) => {
        concat_idents!($x, $y)
    };
}

#[cfg(target_endian = "little")]
#[inline(always)]
pub fn ctou24(cp: *const u8) -> u32 {
    ctou32(cp) & 0xffffff
}

#[cfg(target_endian = "little")]
#[inline(always)]
pub fn ctou48(cp: *const u8) -> u64 {
    ctou64(cp) & 0xffffffffffff
}
