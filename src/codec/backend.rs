//! Private CPU capability proofs shared by operation-level dispatchers.
//!
//! Construct once outside a stream loop, then capture the value in concrete
//! callables. Kernels and exact-length checks belong to their codec modules;
//! this module deliberately defines no vector operations or backend tables.

// Keep independent feature sets explicit. In particular, AVX2 alone
// does not establish POPCNT, and AVX-512BW does not establish VL or DQ.
macro_rules! capability {
    ($name:ident, $($feature:tt),+) => {
        #[derive(Clone, Copy)]
        pub(crate) struct $name(());

        impl $name {
            #[inline]
            pub(crate) fn detect() -> Option<Self> {
                ($(std::is_x86_feature_detected!($feature))&&+).then_some(Self(()))
            }
        }
    };
}

capability!(Avx2, "avx2");
capability!(Avx512Bw, "avx512f", "avx512bw");

#[cfg(target_arch = "x86_64")]
capability!(
    Avx512Conversions,
    "avx512f",
    "avx512bw",
    "avx512vl",
    "avx512dq"
);

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
capability!(Ssse3, "ssse3");
#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
capability!(Popcnt, "popcnt");
#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
capability!(Gfni, "gfni");
#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
capability!(
    Avx512Vbmi2,
    "avx512f",
    "avx512bw",
    "avx512vl",
    "avx512vbmi2",
    "popcnt"
);
