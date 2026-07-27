//! Runtime CPU feature selection with a compile-time scalar validation override.
//!
//! Ordinary production builds always use runtime detection. The `force-scalar`
//! feature exists only so standalone validation can prove the portable fallback
//! without depending on the host CPU.

#[inline(always)]
pub(crate) fn sse2() -> bool {
    !cfg!(feature = "force-scalar") && detected_sse2()
}

#[inline(always)]
pub(crate) fn ssse3() -> bool {
    !cfg!(feature = "force-scalar") && detected_ssse3()
}

#[inline(always)]
pub(crate) fn avx2() -> bool {
    !cfg!(feature = "force-scalar") && detected_avx2()
}

#[inline(always)]
pub(crate) fn avx512f() -> bool {
    !cfg!(feature = "force-scalar") && detected_avx512f()
}

#[inline(always)]
pub(crate) fn avx512bw() -> bool {
    !cfg!(feature = "force-scalar") && detected_avx512bw()
}

#[inline(always)]
pub(crate) fn avx512vbmi() -> bool {
    !cfg!(feature = "force-scalar") && detected_avx512vbmi()
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn detected_sse2() -> bool {
    std::arch::is_x86_feature_detected!("sse2")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn detected_ssse3() -> bool {
    std::arch::is_x86_feature_detected!("ssse3")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn detected_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn detected_avx512f() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn detected_avx512bw() -> bool {
    std::arch::is_x86_feature_detected!("avx512bw")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn detected_avx512vbmi() -> bool {
    std::arch::is_x86_feature_detected!("avx512vbmi")
}

#[cfg(not(target_arch = "x86_64"))]
fn detected_sse2() -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
fn detected_ssse3() -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
fn detected_avx2() -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
fn detected_avx512f() -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
fn detected_avx512bw() -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
fn detected_avx512vbmi() -> bool {
    false
}

#[cfg(test)]
mod tests {
    #[test]
    fn force_scalar_disables_every_x86_backend() {
        if cfg!(feature = "force-scalar") {
            assert!(!super::sse2());
            assert!(!super::ssse3());
            assert!(!super::avx2());
            assert!(!super::avx512f());
            assert!(!super::avx512bw());
            assert!(!super::avx512vbmi());
        }
    }
}
