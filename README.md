# om-file-format-core

The Rust OM implementation in one dependency-free production crate: metadata,
conversions, two-dimensional filters, chunk/LUT orchestration, the active OM ABI,
and bounded integer/FPX compression in `codec`. No C or legacy codec fallback.

The codec was independently implemented from documented wire behavior and
synthetic vectors. Compatibility is checked through a compact C-generated corpus,
cross-decoding and roundtrips. Existing source notices remain intact.

Codec APIs take slices and return consumed/written lengths. They require no hidden
input padding; output may be partially modified on error. FPX uses integer bit
patterns to preserve NaN payloads and signed zero. Raw OM FFI entry points retain
their caller pointer, allocation and ownership requirements.

Integer compression uses the paired `codec::vp4::encode` / `decode` APIs,
parameterized by word type, packing layout and transform (Plain, Delta, Delta1
or Zigzag). `encode_block` / `decode_block` operate on residual blocks; FPX has
its own encode/decode pair. OM chunks and LUTs call these shared codec APIs.
Internally, stream decoding selects the backend once and carries state between
blocks. Integer block kernels combine unpacking, exception application and
reconstruction where measured fusion helps, with a shared bounded fallback for
other representations. Width/type specializations belong inside those kernels,
not in the OM adapter. `vp4/delta_x86.rs` serves horizontal u64 Delta streams,
including LUTs; it is not a separate LUT codec.

The maintained C/C++ interface is `include/om_file_format.h`; `include/module.modulemap`
exposes it to Swift as `OmFileFormatC`. These files declare only the exported OM
ABI, not legacy codec internals. Update them with ABI changes and run the compiled
layout comparison against Rust and reference C:

```sh
cargo test --offline -p omfiles --features use-c-backend,use-rust-core --test compare_abi
```

Swift's artifact helper packages these files directly; no header generator or
reference C source is needed by that helper.

From this crate directory or the parent workspace:

```sh
cargo test --offline -p om-file-format-core
cargo test --offline -p om-file-format-core --features force-scalar
cargo clippy --offline -p om-file-format-core --all-targets
cargo fmt -p om-file-format-core --check
cargo tree --offline -p om-file-format-core --edges normal
```

`force-scalar` excludes handwritten SIMD in the codec; compiler auto-vectorization
and the OM layer's filter/conversion kernels are unaffected. The codec module
forbids unsafe code in this configuration. With default features, optional x86
kernels use runtime dispatch outside stream loops and an SSE2 baseline. Native
service builds may use `RUSTFLAGS='-C target-cpu=native'`; distributable x86 builds
use `RUSTFLAGS='-C target-cpu=x86-64'`. Run `stream_backend_tests` to exercise explicit
fallbacks even on an AVX2 host. Emscripten requires SIMD128 and specializes FPX32.
Platform qualification and performance work remain ongoing.

`benchmark-no-export` suppresses unmangled OM ABI symbols for same-process C/Rust
comparisons. It is not a production backend. From the workspace root:

```sh
cargo test --offline -p omfiles --no-default-features --features use-rust-core
cargo test --offline -p omfiles --features use-c-backend,use-rust-core
rust/rust-omfiles/scripts/bench_compare.sh
```

The consumer's existing default C configuration remains until its separate cutover.
The old standalone `om-codec` and translated `om-codec-legacy` directories are
inactive archives, outside the workspace and this crate's dependency graph.
