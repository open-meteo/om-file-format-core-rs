# om-file-format-core

This standalone Rust crate reads and writes OM metadata, arrays and lookup
tables. It includes conversions, two-dimensional filters, the OM ABI and
bounded integer and FPX codecs. It has no production dependencies.

The independent codec follows documented wire behavior. The
[frozen compatibility vectors](tests/data/README.md) exercise encoding,
decoding and exact buffer boundaries without a C toolchain.

## 64-bit wire compatibility

This crate uses the current OM 64-bit vertical lane order and applies
the FPX64 row XOR to every bit of each double. Older writers used a
different lane order for narrow vertical u64 blocks or applied the row
filter to only half the double buffer. The file version cannot distinguish
these encodings. Reading affected data here can silently produce incorrect
values. For historical files, verify against known values and re-encode
from a trusted source before use. There is no automatic legacy fallback.

## Native Rust arrays

Use `format::FileRange::from_trailer` and `format::VariableView::parse` to
locate and parse the root. Validate external offsets against the file length.
For legacy files, parse the 40-byte header directly.
A validated `array::ReadPlan` owns its selection. Fetch each index range,
iterate its batches and decode into typed slices with one `array::Scratch`
per operation. Keep the index bytes alive until their batches finish. Each
chunk must consume exactly its own span, even inside a merged read.
For a zero-length batch, skip backend I/O and call `decode` with `&[]`.
The C ABI accepts null data for these batches. V3 float and double arrays
use equal adjacent offsets for whole NaN chunks, including clipped edges.
These chunks do not preserve NaN payloads or signs.

To copy compressed chunks, use `array::ChunkIndex::new`, fetch `bytes()`
once and decode into `entry_count()` offsets. Add `data_offset()` to each
boundary before slicing the source file. Copy ranges in chunk order only
between arrays with matching shapes, chunk sizes, type, compression, scale
and offset. Record the destination positions and rebuild the LUT.

`WritePlan::count_nan_chunks` checks a region of consecutive whole chunks.
Append the current offset once per omitted chunk. Ordinary encoding still
writes a payload for all-NaN input. Older readers may reject empty chunks.

For writing, start with `format::V3_HEADER`. Use `array::WritePlan` to
encode chunks in file order, recording each absolute start and the final
end. Append the encoded LUT, the `format::VariableRecord` and the root's
`FileRange::trailer()`. The [file test](tests/file_roundtrip.rs) demonstrates
writing a V3 file and concurrent reads from immutable bytes.

## Compression and decompression

| Input | Encoder | Decoder |
| --- | --- | --- |
| Integer stream | `codec::vp4::encode` | `codec::vp4::decode` |
| Up to 128 residuals | `codec::vp4::encode_block` | `codec::vp4::decode_block` |
| Float bit patterns | `codec::fpx::encode32` | `codec::fpx::decode32` |
| Double bit patterns | `codec::fpx::encode64` | `codec::fpx::decode64` |

The [codec module](src/codec/mod.rs) includes runnable VP4 and FPX examples.
The caller supplies initialized slices and the decoded element count.
Each operation returns the number of bytes written or consumed. Exact
buffers suffice. Output may be partially modified on error. Match the VP4
word type, layout and transform on both calls. Pass the same initial
predictor to both FPX calls. Using integer bits preserves NaN payloads and
signed zero.

OM chunks and LUTs use these pairs. The [OM adapter](src/codec_adapter/encoding.rs)
maps array types and compression modes to scratch words and row conversions.
[VP4](src/codec/vp4.rs) selects the backend and carries predictor state
between blocks. The block kernels share bounded bitmap and variable-byte
parsers, including paths that fuse unpacking and reconstruction.

## C ABI

The [public header](include/om_file_format.h) declares the C/C++ interface.
The adjacent module map exposes it to Swift as `OmFileFormatC`. Keep backing
metadata, dimensions and selection arrays alive throughout traversal.
Use the advertised capacities, initialized 8-byte-aligned scratch and
disjoint storage per operation.

The [ABI wrappers](src/abi/mod.rs) share format and geometry code with
the native plans. The raw `om_decoder_decode_chunks` call receives no LUT
and can only verify the total consumed length. Use a native read batch to
enforce interior bounds.

## Build configurations

`force-scalar` forbids unsafe code in the codec and excludes its handwritten
SIMD. LLVM auto-vectorization and OM filter and conversion kernels remain
enabled. Default builds use SSE2 on x86-64 with optional kernels selected
outside stream loops. Use `RUSTFLAGS='-C target-cpu=native'` for local
measurements and `-C target-cpu=x86-64` for portable x86-64 binaries.
WebAssembly SIMD128 builds use `-C target-feature=+simd128`.

The default `c-abi` feature exports the OM symbols declared in the C header.
Rust-only consumers can set `default-features = false` to omit these exports,
including when building a WebAssembly module with its own entry points.
When linking another provider of these symbols, disable default features on
every dependency path to the core. Cargo combines features across dependencies.

## Standalone development

Run from the crate root with the supplied lockfile.

```sh
cargo test --frozen
cargo test --frozen --features force-scalar
cargo test --frozen stream_backend_tests
cargo clippy --frozen --all-targets
cargo fmt --check
cargo tree --frozen --edges normal
```

Build the TypeScript reader’s core and run the same SIMD128 kernels in
the Rust test suite using Node.js and WASI.

```sh
rustup target add wasm32-unknown-unknown wasm32-wasip1
RUSTFLAGS="-C target-feature=+simd128" cargo build --frozen --release --target wasm32-unknown-unknown --lib
CARGO_TARGET_WASM32_WASIP1_RUNNER="node ci/wasi.mjs" RUSTFLAGS="-C target-feature=+simd128" \
  cargo test --frozen --release --target wasm32-wasip1 --lib --tests
```

With nightly, Miri and rust-src installed, check the array and metadata
paths with `cargo +nightly miri test --frozen --features force-scalar --test read_plan --test file_roundtrip --test metadata --test array`.

If the system temporary directory disallows executable files, set
`TMPDIR` to an executable temporary directory before running doctests.

The separate `fuzz` workspace is development-only. With nightly Rust, cargo-fuzz
and its offline dependencies installed, exercise the bounded parsers,
mutated index slots, chunk decoders and output guards with
`cargo +nightly fuzz run bounded -- -runs=1000000 -max_len=1100 -seed=42 -len_control=0`.

## Binary releases

Run `bash ci/package.sh` from this directory on Linux or macOS with both
x86_64 and aarch64 Rust targets installed for the host OS. Linux uses GNU
targets and jq. macOS requires Xcode. The command writes one ZIP under
`target/dist/` containing both CPU architectures, the public header and the
`OmFileFormatC` module map. Run `bash ci/check-package.sh` to compile and
execute a C caller against the host architecture from that ZIP.

The Release workflow builds fresh archives only for a release draft or
manual rehearsal. Manual dispatch checks both architectures and prints
checksums without publishing. On pushes to main, Release Please manages
a Rust release PR from conventional commits. Allow Actions to create pull
requests. Use `feat:` and `fix:` for changes that should produce a release.
Enable required PR checks for automation-created PRs using a repository GitHub App
token if needed. Tags have no prefix.

The first release is `0.1.0-alpha`. Verify that the Release Please PR records
that version in `.release-please-manifest.json` before merging. To promote to
`0.1.0`, remove `"prerelease": true` from `release-please-config.json` and
include a `Release-As: 0.1.0` footer in the commit message.

Publication verifies the draft tag, commit and uploaded SHA-256 digests.
Retry an interrupted upload by rerunning failed jobs on that push. Only
empty `starter` uploads on the matching draft are removed. Investigate any
digest mismatch before retrying. Use a new version for corrections to a
published release.

- `OmFileFormatCore.xcframework.zip` supports macOS.
- `OmFileFormatCore.artifactbundle.zip` supports GNU/Linux.
- `SHA256SUMS` lists the SwiftPM checksums for both archives.

The Swift package owns the release pin and Swift integration tests.
