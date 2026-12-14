//! Checked vertical packing of 128 u16 or u32 values.
use super::Word;
use core::arch::aarch64::*;

// Stable Rust requires literal immediate operands for SLI. After inlining,
// the row and width are constant and each match becomes one instruction.
macro_rules! kernel {
    ($pack:ident, $block:ident, $bits:literal, $word:ty, $load:ident, $store:ident, $zero:ident,
     $or:ident, $max:ident, $insert:ident, $right:ident; $($n:literal),*) => {
        #[inline(always)]
        fn $pack<T: Word>(input: &[T; 128], width: u8, output: &mut [u8]) -> bool {
            let rows = output.as_chunks_mut::<16>().0;
            match width {
                0 => $block::<T, 0>(input, rows.try_into().unwrap()),
                $($n => $block::<T, $n>(input, rows.try_into().unwrap()),)*
                $bits => $block::<T, $bits>(input, rows.try_into().unwrap()),
                _ => unreachable!(),
            }
        }

        #[inline(never)]
        #[allow(unused_assignments, reason = "the last unrolled row cannot spill")]
        fn $block<T: Word, const B: usize>(input: &[T; 128], output: &mut [[u8; 16]; B]) -> bool {
            const S: usize = <$word>::BITS as usize;
            const L: usize = 128 / S;
            assert_eq!(T::BITS, $bits);
            let rows = input.as_chunks::<L>().0;
            // SAFETY: NEON is required here. Sealed T is the matching unsigned
            // word. Each input and output row spans exactly one unaligned vector.
            unsafe {
                let mut seen = $zero(0);
                let mut packed = seen;
                rows!(S, |row| {
                    let x = $load(rows[row].as_ptr().cast());
                    seen = $or(seen, x);
                    let bit = row * B;
                    let offset = bit % S;
                    // Insert above the bits already packed. A field crossing
                    // the boundary seeds the next word with its high bits.
                    packed = match offset {
                        0 => x,
                        $($n => $insert::<$n>(packed, x),)*
                        _ => unreachable!(),
                    };
                    if offset + B >= S {
                        $store(output[bit / S].as_mut_ptr().cast(), packed);
                        if offset + B > S {
                            packed = match S - offset {
                                $($n => $right::<$n>(x),)*
                                _ => unreachable!(),
                            };
                        }
                    }
                });
                (u64::from($max(seen)) >> B) == 0
            }
        }
    };
}

kernel!(pack16, block16, 16, u16, vld1q_u16, vst1q_u16, vdupq_n_u16,
    vorrq_u16, vmaxvq_u16, vsliq_n_u16, vshrq_n_u16; 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
kernel!(pack32, block32, 32, u32, vld1q_u32, vst1q_u32, vdupq_n_u32,
    vorrq_u32, vmaxvq_u32, vsliq_n_u32, vshrq_n_u32;
    1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);

#[inline(always)]
pub(super) fn pack<T: Word>(input: &[T], width: u8, output: &mut [u8]) -> bool {
    let input = input.try_into().unwrap();
    match T::BITS {
        16 => pack16(input, width, output),
        32 => pack32(input, width, output),
        _ => unreachable!(),
    }
}
