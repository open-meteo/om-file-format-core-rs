#[inline(always)]
pub fn zigzagenc8(x: i8) -> u8 {
    ((x as u8) << 1) ^ ((x >> 7) as u8)
}

#[inline(always)]
pub fn zigzagdec8(x: u8) -> i8 {
    ((x >> 1) as i8) ^ -((x & 1) as i8)
}

#[inline(always)]
pub fn zigzagenc16(x: i16) -> u16 {
    ((x as u16) << 1) ^ ((x >> 15) as u16)
}

#[inline(always)]
pub fn zigzagdec16(x: u16) -> i16 {
    ((x >> 1) as i16) ^ -((x & 1) as i16)
}

#[inline(always)]
pub fn zigzagenc32(x: i32) -> u32 {
    ((x as u32) << 1) ^ ((x >> 31) as u32)
}

#[inline(always)]
pub fn zigzagdec32(x: u32) -> i32 {
    ((x >> 1) as i32) ^ -((x & 1) as i32)
}

#[inline(always)]
pub fn zigzagenc64(x: i64) -> u64 {
    ((x as u64) << 1) ^ ((x >> 63) as u64)
}

#[inline(always)]
pub fn zigzagdec64(x: u64) -> i64 {
    ((x >> 1) as i64) ^ -((x & 1) as i64)
}

#[macro_export]
macro_rules! bitdef {
    ($bw:ident, $br:ident) => {
        let mut $bw: u64 = 0;
        let mut $br: u32 = 0;
    };
}

#[macro_export]
macro_rules! bitput {
    ($bw:ident, $br:ident, $nb:expr, $x:expr) => {
        $bw = $bw.wrapping_add(($x as u64) << $br);
        $br += $nb;
    };
}

#[macro_export]
macro_rules! bitenorm {
    ($bw:ident, $br:ident, $op:ident) => {
        $crate::conf::ctou64($op) = $bw;
        $op = $op.add(($br >> 3) as usize);
        $bw >>= $br & !7;
        $br &= 7;
    };
}

#[macro_export]
macro_rules! bitflush {
    ($bw:ident, $br:ident, $op:ident) => {
        $crate::conf::ctou64($op) = $bw;
        $op = $op.add((($br + 7) >> 3) as usize);
        $bw = 0;
        $br = 0;
    };
}

#[macro_export]
macro_rules! bitbw {
    ($bw:ident, $br:ident) => {
        $bw >> $br
    };
}

#[macro_export]
macro_rules! bitrmv {
    ($br:ident, $nb:expr) => {
        $br += $nb;
    };
}

#[macro_export]
macro_rules! bitdnorm {
    ($bw:ident, $br:ident, $ip:ident) => {
        $bw = $crate::conf::ctou64($ip);
        $ip = $ip.add(($br >> 3) as usize);
        $br &= 7;
    };
}

#[macro_export]
macro_rules! bitalign {
    ($bw:ident, $br:ident, $ip:ident) => {
        $ip = $ip.add((($br + 7) >> 3) as usize);
    };
}
#[cfg(test)]
mod tests {
    use super::*;

    // --- zigzag encode/decode round-trips ---

    #[test]
    fn test_zigzag8() {
        for v in [0i8, 1, -1, 63, -64, 127, -128] {
            assert_eq!(zigzagdec8(zigzagenc8(v)), v, "zigzag8 failed for {v}");
        }
    }

    #[test]
    fn test_zigzag16() {
        for v in [0i16, 1, -1, 1000, -1000, i16::MAX, i16::MIN] {
            assert_eq!(zigzagdec16(zigzagenc16(v)), v, "zigzag16 failed for {v}");
        }
    }

    #[test]
    fn test_zigzag32() {
        for v in [0i32, 1, -1, 100_000, -100_000, i32::MAX, i32::MIN] {
            assert_eq!(zigzagdec32(zigzagenc32(v)), v, "zigzag32 failed for {v}");
        }
    }

    #[test]
    fn test_zigzag64() {
        for v in [
            0i64,
            1,
            -1,
            1_000_000_000,
            -1_000_000_000,
            i64::MAX,
            i64::MIN,
        ] {
            assert_eq!(zigzagdec64(zigzagenc64(v)), v, "zigzag64 failed for {v}");
        }
    }

    // zigzag encoding: non-negative x -> 2x, negative x -> 2|x|-1
    #[test]
    fn test_zigzag32_encoding() {
        assert_eq!(zigzagenc32(0), 0);
        assert_eq!(zigzagenc32(-1), 1);
        assert_eq!(zigzagenc32(1), 2);
        assert_eq!(zigzagenc32(-2), 3);
        assert_eq!(zigzagenc32(2), 4);
    }
}
