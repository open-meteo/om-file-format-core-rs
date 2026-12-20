/// Failure from a bounded codec operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Truncated,
    InvalidEncoding,
    InvalidParameter,
    Overflow,
    InsufficientOutput,
    AllocationFailed,
}

pub type Result<T> = core::result::Result<T, Error>;

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Truncated => "truncated input",
            Self::InvalidEncoding => "invalid encoding",
            Self::InvalidParameter => "invalid parameter",
            Self::Overflow => "size overflow",
            Self::InsufficientOutput => "insufficient output capacity",
            Self::AllocationFailed => "allocation failed",
        })
    }
}

impl core::error::Error for Error {}
