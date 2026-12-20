use super::*;

pub(super) fn reconstruct_neon32<T: Word>(words: &[T], shift: u8, start: T, output: &mut [T]) -> T {
    use core::arch::aarch64::*;
    assert_eq!(T::BITS, 32);
    let (groups, tail) = words.as_chunks::<4>();
    let (dest, rest) = output.as_chunks_mut::<4>();
    // SAFETY: NEON is required by this build. Sealed T is u32 and each
    // source and destination group spans four initialized words.
    let previous = unsafe {
        let zero = vdupq_n_u32(0);
        let shifts = vdupq_n_s32(-i32::from(shift));
        let mut carry = vdupq_n_u32(start.to_u64() as u32);
        for (src, dst) in groups.iter().zip(dest) {
            let reversed = vrev32q_u8(vrbitq_u8(vld1q_u8(src.as_ptr().cast())));
            let delta = vshlq_u32(vreinterpretq_u32_u8(reversed), shifts);
            // Prefix XOR within the vector, then apply the prior predictor once.
            let pairs = veorq_u32(delta, vextq_u32::<3>(zero, delta));
            let prefix = veorq_u32(pairs, vextq_u32::<2>(zero, pairs));
            let values = veorq_u32(prefix, carry);
            vst1q_u32(dst.as_mut_ptr().cast(), values);
            carry = veorq_u32(carry, vdupq_laneq_u32::<3>(prefix));
        }
        T::from_u64(vgetq_lane_u32::<0>(carry).into())
    };
    reconstruct_tail(tail, shift, previous, rest)
}
