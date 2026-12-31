//! Vertical blocks consist of 128 values in 16-byte rows. Extraction only
//! knows the wire layout. Sinks apply exceptions and the predictor in order.
use super::{packing::with_width, Word};
pub(super) mod source;

/// FPX predictor mode, distinct from the four VP4 transforms.
pub(super) const XOR: u8 = 4;

#[cfg(all(
    not(feature = "force-scalar"),
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
#[allow(unsafe_code)]
pub(super) mod neon;
#[cfg(not(all(
    not(feature = "force-scalar"),
    any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(target_arch = "wasm32", target_feature = "simd128"),
        target_arch = "x86_64"
    )
)))]
mod portable;
#[cfg(all(
    not(feature = "force-scalar"),
    any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(target_arch = "wasm32", target_feature = "simd128"),
        target_arch = "x86_64"
    )
))]
mod tables;
#[cfg(all(
    not(feature = "force-scalar"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(super) mod wasm;
#[cfg(all(not(feature = "force-scalar"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
pub(super) mod x86;

/// One 16-byte wire row. Only u16 and u32 are used as lane types.
/// A backend value proves any optional CPU features used by its methods.
/// The predictor may have a different representation from a row.
pub(super) trait Simd<T: Word>: Copy {
    type Vector: Copy;
    type Carry: Copy;
    const SCALAR: bool = false;
    /// Byte shuffles can expand compact exceptions directly.
    /// Only these backends use window and widen for narrow exceptions.
    const DIRECT: bool = false;

    fn load(self, bytes: &[u8; 16]) -> Self::Vector;
    fn store(self, dst: &mut [T], v: Self::Vector);
    fn splat(self, x: T) -> Self::Vector;
    fn shr(self, x: Self::Vector, n: usize) -> Self::Vector;
    fn shl(self, x: Self::Vector, n: usize) -> Self::Vector;
    #[inline(always)]
    fn insert(self, word: Self::Vector, field: Self::Vector, offset: usize) -> Self::Vector {
        self.or(word, self.shl(field, offset))
    }
    fn wire(self, output: &mut [u8; 16], x: Self::Vector);
    fn and(self, x: Self::Vector, y: Self::Vector) -> Self::Vector;
    fn predict<const MODE: u8>(self, x: Self::Vector, previous: Self::Vector) -> Self::Vector;
    #[inline(always)]
    fn compact(self, high: Self::Vector) -> (u8, Self::Vector) {
        source::compact::<T, Self>(self, high)
    }
    /// Compact four adjacent wire rows, returning their consecutive mask bits.
    fn split_quad(self, _words: &[T], _b: u8, _low: &mut [T], _high: &mut [T]) -> u32 {
        unreachable!()
    }
    /// Reverse 32-bit residuals with a shift below 32. The all-zero
    /// case uses the unchanged predictor and bypasses this operation.
    fn reverse_pair(
        self,
        x: Self::Vector,
        y: Self::Vector,
        shift: u8,
    ) -> (Self::Vector, Self::Vector);
    fn or(self, x: Self::Vector, y: Self::Vector) -> Self::Vector;
    #[inline(always)]
    fn mask(self, x: Self::Vector, width: usize) -> Self::Vector {
        self.and(x, self.splat(T::from_u64((1u64 << width) - 1)))
    }
    fn init(self, previous: T) -> Self::Carry;
    fn finish(self, carry: Self::Carry) -> T;
    fn local<const MODE: u8>(self, x: Self::Vector) -> Self::Vector;
    fn add(self, x: Self::Vector, carry: Self::Carry) -> Self::Vector;
    fn last(self, x: Self::Vector) -> Self::Carry;

    #[inline(always)]
    fn scan<const MODE: u8>(self, x: Self::Vector, carry: &mut Self::Carry) -> Self::Vector {
        let v = self.add(self.local::<MODE>(x), *carry);
        *carry = self.last(v);
        v
    }

    #[inline(always)]
    fn local_pair<const MODE: u8>(
        self,
        x: Self::Vector,
        y: Self::Vector,
    ) -> (Self::Vector, Self::Vector) {
        (self.local::<MODE>(x), self.local::<MODE>(y))
    }

    /// The two local scans are independent of the incoming predictor.
    /// Only the combined last lane carries a dependency into the next pair.
    #[inline(always)]
    fn scan_pair<const MODE: u8>(
        self,
        x: Self::Vector,
        y: Self::Vector,
        carry: &mut Self::Carry,
    ) -> (Self::Vector, Self::Vector) {
        let (first, second) = self.local_pair::<MODE>(x, y);
        let second = self.add(second, self.last(first));
        let out = (self.add(first, *carry), self.add(second, *carry));
        *carry = self.last(out.1);
        out
    }

    /// Reverse each 32-bit pattern, remove the common shift and scan XOR
    /// differences. A shift of 32 means a zero difference in every lane.
    fn xor_pair(
        self,
        x: Self::Vector,
        y: Self::Vector,
        shift: u8,
        carry: &mut Self::Carry,
    ) -> (Self::Vector, Self::Vector);
    fn words(self, values: &[T]) -> Self::Vector;
    #[inline]
    fn unpack_horizontal(self, input: &[u8], b: u8, output: &mut [T]) -> super::Result<usize> {
        super::packing::unpack_portable(input, b, super::Layout::Horizontal, output)
    }
    #[inline]
    fn unpack_block(
        self,
        input: &[u8],
        b: u8,
        layout: super::Layout,
        output: &mut [T],
    ) -> super::Result<usize> {
        if layout == super::Layout::Horizontal {
            self.unpack_horizontal(input, b, output)
        } else {
            super::packing::unpack_portable(input, b, layout, output)
        }
    }

    /// The parser bounds the high span. The slice can include trailing
    /// data from the same input so overlapping vector loads stay in bounds.
    fn unpack_high(self, wire: &[u8], bits: u8, count: usize, out: &mut [T; 128]) -> bool {
        unpack_high(self, wire, bits, count, out)
    }
    fn expand(self, high: &[T], mask: u8) -> Self::Vector;

    /// Narrow exceptions from a window at the current bit offset. Only DIRECT backends
    /// take this route. Accumulate bad marked lanes for replay at block end.
    fn window(
        self,
        _bytes: &[u8; 16],
        _offset: usize,
        _bits: usize,
        _mask: u8,
        _bad: &mut Self::Vector,
    ) -> Self::Vector {
        unreachable!()
    }
    fn widen(self, _words: Self::Vector) -> (Self::Vector, Self::Vector) {
        unreachable!()
    }
    /// Enables the quad methods for four adjacent rows, keeping the
    /// same wire order and a single carry into the next group.
    const QUADS: bool = false;
    /// Read 16 bytes at the first field and, for more than 16 marked
    /// lanes, another 16 at the seventeenth field.
    fn window_quad(
        self,
        _bytes: &[u8],
        _offset: usize,
        _bits: usize,
        _marked: u32,
        _bad: &mut Self::Vector,
    ) -> [Self::Vector; 4] {
        unreachable!()
    }
    fn merge_quad(
        self,
        _low: [Self::Vector; 4],
        _high: [Self::Vector; 4],
        _b: u8,
    ) -> [Self::Vector; 4] {
        unreachable!()
    }
    fn scan_quad(self, _values: [Self::Vector; 4], _carry: &mut Self::Carry, _dst: &mut [T]) {
        unreachable!()
    }
    fn valid(self, _bad: Self::Vector) -> bool {
        unreachable!()
    }
}

/// A complete vertical block has an even number of 128-bit rows.
pub(super) trait RowSink<T: Word, B: Simd<T>> {
    fn emit_pair(&mut self, pair: usize, first: B::Vector, second: B::Vector);
    #[inline(always)]
    fn emit_quad(&mut self, group: usize, [a, b, c, d]: [B::Vector; 4]) {
        self.emit_pair(2 * group, a, b);
        self.emit_pair(2 * group + 1, c, d);
    }
}

pub(super) struct Reconstruct<'a, T: Word, B: Simd<T>, const MODE: u8> {
    backend: B,
    output: &'a mut [T; 128],
    carry: B::Carry,
}

impl<'a, T: Word, B: Simd<T>, const MODE: u8> Reconstruct<'a, T, B, MODE> {
    #[inline(always)]
    pub(super) fn new(backend: B, output: &'a mut [T; 128], previous: u64) -> Self {
        Self {
            backend,
            output,
            carry: backend.init(T::from_u64(previous)),
        }
    }
    /// Read two rows of horizontal lows before overwriting them in place.
    #[inline(always)]
    pub(super) fn pair(&self, pair: usize, b: u8) -> (B::Vector, B::Vector) {
        if b == 0 {
            let zero = self.backend.splat(T::default());
            return (zero, zero);
        }
        let lanes = 128 / T::BITS as usize;
        let values = &self.output[2 * pair * lanes..];
        (
            self.backend.words(values),
            self.backend.words(&values[lanes..]),
        )
    }
    #[inline(always)]
    pub(super) fn finish(self) -> u64 {
        self.backend.finish(self.carry).to_u64()
    }
}

impl<T: Word, B: Simd<T>, const MODE: u8> RowSink<T, B> for Reconstruct<'_, T, B, MODE> {
    #[inline(always)]
    fn emit_pair(&mut self, pair: usize, x: B::Vector, y: B::Vector) {
        let lanes = 128 / T::BITS as usize;
        let start = pair * 2 * lanes;
        let (first, second) = if MODE == super::vp4::PLAIN {
            (x, y)
        } else {
            self.backend.scan_pair::<MODE>(x, y, &mut self.carry)
        };
        self.backend.store(&mut self.output[start..], first);
        self.backend
            .store(&mut self.output[start + lanes..], second);
    }
    #[inline(always)]
    fn emit_quad(&mut self, group: usize, values: [B::Vector; 4]) {
        if B::QUADS && MODE == super::vp4::ZIGZAG {
            let start = group * (512 / T::BITS as usize);
            self.backend
                .scan_quad(values, &mut self.carry, &mut self.output[start..]);
        } else {
            let [a, b, c, d] = values;
            self.emit_pair(2 * group, a, b);
            self.emit_pair(2 * group + 1, c, d);
        }
    }
}

// Align a field or pair to the low bits of each lane. A span no wider
// than one lane can intersect at most two consecutive wire rows.
#[inline(always)]
fn window<T: Word, B: Simd<T>>(cpu: B, wire: &[[u8; 16]], width: usize, r: usize) -> B::Vector {
    let bits = T::BITS as usize;
    let bit = r * width;
    let i = bit / bits;
    let shift = bit % bits;
    let mut x = cpu.shr(cpu.load(&wire[i]), shift);
    if shift + width > bits {
        x = cpu.or(x, cpu.shl(cpu.load(&wire[i + 1]), bits - shift));
    }
    x
}

#[inline(always)]
fn row<T: Word, B: Simd<T>>(cpu: B, wire: &[[u8; 16]], width: usize, r: usize) -> B::Vector {
    cpu.mask(window(cpu, wire, width, r), width)
}

/// Input spans are exact. A width of b contains b wire rows regardless of T.
#[inline(always)]
pub(super) fn unpack<T: Word, B: Simd<T>>(
    cpu: B,
    low: &[u8],
    b: u8,
    sink: &mut impl RowSink<T, B>,
) {
    let pairs = T::BITS as usize / 2;
    let width = usize::from(b);
    let wire = low.as_chunks::<16>().0;
    debug_assert_eq!(wire.len(), width);
    if width == 0 {
        let zero = cpu.splat(T::default());
        for pair in 0..pairs {
            sink.emit_pair(pair, zero, zero);
        }
    } else if width <= pairs {
        // Two fields fit in one lane. Join a crossing pair once, then
        // extract both rows from that window.
        for pair in 0..pairs {
            let x = window(cpu, wire, 2 * width, pair);
            sink.emit_pair(pair, cpu.mask(x, width), cpu.mask(cpu.shr(x, width), width));
        }
    } else {
        for pair in 0..pairs {
            sink.emit_pair(
                pair,
                row(cpu, wire, width, pair * 2),
                row(cpu, wire, width, pair * 2 + 1),
            );
        }
    }
}

/// Keep wire offsets and shifts constant in a specialized width kernel.
/// A group contains four independent 128-bit wire rows.
// Separate frames bound stack usage in unoptimized builds.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fixed<T: Word, B: Simd<T>, const N: usize, const GROUPS: bool>(
    cpu: B,
    low: &[u8],
    sink: &mut impl RowSink<T, B>,
) {
    let wire: &[[u8; 16]; N] = low.as_chunks().0.try_into().unwrap();
    rows!(T::BITS as usize / 4, |group| {
        let v = [
            row(cpu, wire, N, group * 4),
            row(cpu, wire, N, group * 4 + 1),
            row(cpu, wire, N, group * 4 + 2),
            row(cpu, wire, N, group * 4 + 3),
        ];
        if GROUPS && B::QUADS {
            sink.emit_quad(group, v);
        } else {
            sink.emit_pair(2 * group, v[0], v[1]);
            sink.emit_pair(2 * group + 1, v[2], v[3]);
        }
    });
}

// In WASM, a runtime loop keeps each sink small even for 32-bit words.
#[inline(always)]
pub(super) fn unpack_fields<T: Word, B: Simd<T>>(
    cpu: B,
    low: &[u8],
    b: u8,
    sink: &mut impl RowSink<T, B>,
) {
    if cfg!(target_arch = "wasm32") || b == 0 {
        return unpack(cpu, low, b, sink);
    }
    with_width!(T, b, |N| fixed::<T, B, N, false>(cpu, low, sink));
}

#[inline(always)]
pub(super) fn grouped<T: Word, B: Simd<T>, const GROUPS: bool>(
    cpu: B,
    low: &[u8],
    b: u8,
    sink: &mut impl RowSink<T, B>,
) {
    if cfg!(target_arch = "wasm32") {
        return unpack(cpu, low, b, sink);
    }
    match b {
        0 if GROUPS && B::QUADS => {
            let zero = [cpu.splat(T::default()); 4];
            for group in 0..T::BITS as usize / 4 {
                sink.emit_quad(group, zero);
            }
        }
        1..=8 => {
            with_width!(T, b, |N| fixed::<T, B, N, GROUPS>(cpu, low, sink); 1, 2, 3, 4, 5, 6, 7, 8)
        }
        _ => unpack(cpu, low, b, sink),
    }
}

/// Resolve CPU capabilities once for the operation. Scratch is passed into
/// the target-feature entry so the stream loop can reuse it without clearing.
pub(super) trait Stream<T: Word>: Sized {
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    // Paired FPX32 always uses AVX2 lanes on this tier. GFNI is optional.
    // Other streams can use the wider VBMI2 instructions.
    const PREFER_GFNI: bool = false;
    fn run<B: Simd<T>>(self, cpu: B, scratch: &mut [T; 128]) -> super::Result<usize>;
}

// Let unoptimized callers reuse the core's native stream kernels.
// Generating all unrolled widths in the caller can exhaust a 1 MiB stack.
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
pub(super) fn dispatch<T: Word, S: Stream<T>>(stream: S) -> super::Result<usize> {
    let scratch = &mut [T::default(); 128];
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        use super::backend::{Avx2, Avx512Vbmi2, Gfni, Popcnt, Ssse3};
        if let (Some(cpu), Some(popcnt)) = (Avx2::detect(), Popcnt::detect()) {
            if S::PREFER_GFNI {
                if let Some(gfni) = Gfni::detect() {
                    return gfni.run_rows(cpu, popcnt, stream, scratch);
                }
            } else if let Some(wide) = Avx512Vbmi2::detect() {
                return x86::Wide(wide, cpu).run_rows(stream, scratch);
            }
            return cpu.run_rows(popcnt, stream, scratch);
        }
        if let Some(cpu) = Ssse3::detect() {
            return cpu.run_rows(stream, scratch);
        }
    }
    if T::BITS == 16 {
        stream.run(baseline::<T, 8>(), scratch)
    } else {
        stream.run(baseline::<T, 4>(), scratch)
    }
}

#[inline(always)]
pub(super) fn baseline<T: Word, const LANES: usize>() -> impl Simd<T> {
    debug_assert_eq!(LANES * T::BITS as usize, 128);
    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    {
        x86::Sse2
    }
    #[cfg(all(
        not(feature = "force-scalar"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    ))]
    {
        neon::Neon
    }
    #[cfg(all(
        not(feature = "force-scalar"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        wasm::Wasm
    }
    #[cfg(not(all(
        not(feature = "force-scalar"),
        any(
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ),
            all(target_arch = "wasm32", target_feature = "simd128"),
            target_arch = "x86_64"
        )
    )))]
    {
        portable::Portable::<LANES>
    }
}

#[inline(never)]
fn unpack_high<T: Word>(
    cpu: impl Simd<T>,
    wire: &[u8],
    bits: u8,
    count: usize,
    out: &mut [T; 128],
) -> bool {
    let high = &mut out[..count];
    cpu.unpack_horizontal(wire, bits, high)
        .expect("parsed compact span");
    high.iter()
        .map(|x| x.to_u64() as u32)
        .fold(u32::MAX, u32::min)
        != 0
}

/// Pad the final compact span locally when a complete register would cross
/// the end of the input. Two overlapping copies keep each transfer fixed
/// size and never read outside the parsed span.
#[inline(always)]
pub(super) fn padded<const N: usize>(wire: &[u8]) -> [u8; N] {
    #[inline(always)]
    fn ends<const K: usize>(src: &[u8], dst: &mut [u8]) {
        let n = src.len();
        dst[..K].copy_from_slice(&src[..K]);
        dst[n - K..n].copy_from_slice(&src[n - K..]);
    }
    let mut dst = [0; N];
    match wire.len() {
        0 => {}
        1 => dst[0] = wire[0],
        2..=3 => ends::<2>(wire, &mut dst),
        4..=7 => ends::<4>(wire, &mut dst),
        8..=15 => ends::<8>(wire, &mut dst),
        16..=31 => ends::<16>(wire, &mut dst),
        32..=63 => ends::<32>(wire, &mut dst),
        64..=128 => ends::<64>(wire, &mut dst),
        _ => unreachable!(),
    }
    dst
}
