//! Private CPU capability proofs shared by operation-level dispatchers.
//!
//! Construct once outside a stream loop, then capture the value in concrete
//! callables. Kernels and exact-length checks belong to their codec modules;
//! this module deliberately defines no vector operations or backend tables.

/// Proof that optional AVX2 instructions may execute on this machine.
/// The private field prevents unchecked construction outside this module.
#[derive(Clone, Copy)]
pub(crate) struct Avx2(());

impl Avx2 {
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        std::is_x86_feature_detected!("avx2").then_some(Self(()))
    }
}

/// Proof that optional SSSE3 instructions may execute on this machine.
#[derive(Clone, Copy)]
pub(crate) struct Ssse3(());

impl Ssse3 {
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        std::is_x86_feature_detected!("ssse3").then_some(Self(()))
    }
}
