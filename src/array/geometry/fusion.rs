//! Convert columns in independent vertical strips. Each strip keeps its
//! predictor across plane boundaries, including rows omitted from the output.
use super::{Axes, Region, Transfer};
use crate::{array::Encoding, common};
use core::mem::MaybeUninit;

const LANES: usize = crate::delta2d::STRIP_BYTES / size_of::<i16>();
const TAIL: usize = 8;

impl<A: Axes + ?Sized> Region<'_, A> {
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub(super) fn transfer<const DECODE: bool>(&self, encoding: Encoding) -> Transfer<'_, A> {
        // Contiguous reads already convert a plane in one pass. On writes,
        // quantize only whole strips so every source value is visited once.
        let deltas = matches!(encoding, Encoding::Quantized16 | Encoding::Quantized32)
            && (self.rows > 1 || self.planes > 1)
            && if cfg!(target_arch = "wasm32") {
                // Keep one strip size in the WASM reader. Short tails and
                // quantized writes work better as separate passes there.
                DECODE && !self.contiguous() && self.columns.is_multiple_of(LANES)
            } else if DECODE {
                !self.contiguous() && (self.columns == 1 || self.columns >= TAIL)
            } else {
                self.columns.is_multiple_of(LANES)
            };
        Transfer {
            region: self,
            deltas,
        }
    }

    pub(in crate::array) fn reconstruct<T: Copy + Default, D>(
        &self,
        src: &[T],
        dst: &mut [MaybeUninit<D>],
        add: impl Copy + Fn(T, T) -> T,
        convert: impl Copy + Fn(&[T], &mut [MaybeUninit<D>]),
    ) {
        common::with_conversion_features(
            #[inline(always)]
            || {
                let split = self.columns / LANES * LANES;
                self.restore_strips::<LANES, _, _>(0..split, src, dst, add, convert);
                #[cfg(not(target_arch = "wasm32"))]
                if self.columns == 1 {
                    // A single column has one predictor, even when the
                    // selected samples are far apart in the chunk.
                    self.restore_strips::<1, _, _>(0..1, src, dst, add, convert);
                } else {
                    self.restore_strips::<TAIL, _, _>(split..self.columns, src, dst, add, convert);
                }
            },
        );
    }

    #[inline(always)]
    fn restore_strips<const N: usize, T: Copy + Default, D>(
        &self,
        columns: core::ops::Range<usize>,
        src: &[T],
        dst: &mut [MaybeUninit<D>],
        add: impl Fn(T, T) -> T,
        convert: impl Fn(&[T], &mut [MaybeUninit<D>]),
    ) {
        if columns.is_empty() {
            return;
        }
        let width = self.width;
        let offset = self.column_start();
        for col in columns.step_by(N) {
            // Anchor the final strip at the right edge. Overlap is safe
            // because each column is restored from immutable deltas.
            let col = col.min(self.columns - N);
            let mut prior = [T::default(); N];
            let mut cursor = 0;
            for plane in 0..self.planes {
                let (chunk, cube) = self.plane_start(plane);
                let first = chunk - offset;
                let limit = first + self.rows * width;
                let accumulate = |mut prior: [T; N], row: &[T]| {
                    let strip = &row[offset + col..offset + col + N];
                    for i in 0..N {
                        prior[i] = add(prior[i], strip[i]);
                    }
                    prior
                };
                // Advance the predictor through skipped rows and planes.
                for row in src[cursor..first].chunks(width) {
                    prior = accumulate(prior, row);
                }
                let mut output = dst[cube + col..].chunks_mut(self.cube_width);
                for row in src[first..limit].chunks(width) {
                    let out = output.next().unwrap();
                    prior = accumulate(prior, row);
                    convert(&prior, &mut out[..N]);
                }
                cursor = limit;
            }
        }
    }

    pub(in crate::array) fn quantize<T: Copy + Default>(
        &self,
        src: &[f32],
        dst: &mut [T],
        convert: impl Fn(&[f32; LANES], &mut [T; LANES]),
        sub: impl Fn(T, T) -> T,
    ) {
        common::with_conversion_features(
            #[inline(always)]
            || {
                for col in (0..self.columns).step_by(LANES) {
                    let mut previous = [T::default(); LANES];
                    for plane in 0..self.planes {
                        let (chunk, cube) = self.plane_start(plane);
                        let input = src[cube + col..].chunks(self.cube_width);
                        let output = dst[chunk + col..].chunks_mut(self.width);
                        for (row, out) in input.zip(output).take(self.rows) {
                            let mut current = [T::default(); LANES];
                            convert(row.first_chunk().unwrap(), &mut current);
                            let strip = out.first_chunk_mut::<LANES>().unwrap();
                            for i in 0..LANES {
                                strip[i] = sub(current[i], previous[i]);
                            }
                            previous = current;
                        }
                    }
                }
            },
        );
    }
}
