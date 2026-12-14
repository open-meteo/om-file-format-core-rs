mod sealed {
    pub trait Sealed {}
}

/// An unsigned nominal wire word. Conversion from u64 retains the low bits.
pub trait Word: sealed::Sealed + Copy + Default + Eq {
    const BITS: u8;
    fn to_u64(self) -> u64;
    fn from_u64(value: u64) -> Self;
}

macro_rules! word {
    ($($ty:ty),* $(,)?) => { $(
        impl sealed::Sealed for $ty {}
        impl Word for $ty {
            const BITS: u8 = <$ty>::BITS as u8;
            fn to_u64(self) -> u64 { self as u64 }
            fn from_u64(value: u64) -> Self { value as Self }
        }
    )*};
}
word!(u8, u16, u32, u64);
