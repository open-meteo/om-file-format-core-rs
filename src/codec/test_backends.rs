//! Exercise the narrower row kernels even when dispatch prefers VBMI2 or GFNI.
use super::backend::{Avx2, Popcnt, Ssse3};
use super::rows::{x86::Sse2, Stream};
use super::{Result, Word};

#[derive(Clone, Copy)]
pub(super) enum Backend {
    Sse2,
    Ssse3(Ssse3),
    Avx2(Avx2, Popcnt),
}

pub(super) fn available() -> impl Iterator<Item = (&'static str, Backend)> {
    [
        Some(("SSE2", Backend::Sse2)),
        Ssse3::detect().map(|cpu| ("SSSE3", Backend::Ssse3(cpu))),
        Avx2::detect()
            .zip(Popcnt::detect())
            .map(|(cpu, popcnt)| ("AVX2", Backend::Avx2(cpu, popcnt))),
    ]
    .into_iter()
    .flatten()
}

impl Backend {
    pub(super) fn run<T: Word>(self, stream: impl Stream<T>) -> Result<usize> {
        let scratch = &mut [T::default(); 128];
        match self {
            Self::Sse2 => stream.run(Sse2, scratch),
            Self::Ssse3(cpu) => cpu.run_rows(stream, scratch),
            Self::Avx2(cpu, popcnt) => cpu.run_rows(popcnt, stream, scratch),
        }
    }
}
