# om-file-format-core

`om-file-format-core` is the native Rust implementation of the Open-Meteo OM
file-format codec. It provides:

- a safe, slice-first Rust API in `om_file_format_core::api`;
- stable runtime-dispatched x86_64 implementations with a portable scalar fallback;
- an ABI-compatible C facade in `om_file_format_core::c_api`;
- core-owned correctness fixtures and native performance workloads.

The crate has no Rust or C dependencies. The C facade is implemented by Rust and
remains enabled by default for existing C and Swift consumers.

AArch64 currently uses the portable fallback.

The raw bitpacking, VP4, TurboFloat, and delta-transform modules are not part of
the default public API. They are exposed only by the `conformance` feature for
core-owned differential tests. `benchmark-support` enables that feature
automatically.

## Standalone development

Run these commands from this repository root:

```bash
cargo fmt --all -- --check
cargo test
cargo test --features conformance
cargo test --features conformance,force-scalar
cargo test --release
cargo +1.89.0 test --locked
cargo package
```

Run the stable native benchmark inventory with:

```bash
scripts/bench_native.sh
```

Set `OM_BENCH_FILTER`, `OM_BENCH_SAMPLES`, `OM_BENCH_SAMPLE_MS`, or
`OM_BENCH_CORE` to focus or configure a pinned run. The runner writes both
human-readable samples and machine-readable result rows. It requires no C compiler
or external checkout.

## Toolchain and lockfile policy

Production and default validation use stable Rust. The minimum supported Rust
version is 1.89, when the AVX-512 intrinsics used by optional runtime-dispatched
backends became stable.

`Cargo.lock` is committed because this repository owns executable benchmark and
validation tooling. Published library consumers continue to resolve dependencies
normally.

## Interfaces

New Rust code should use `om_file_format_core::api`. The C-style crate-root aliases
and `c_api` module are compatibility surfaces, not the native Rust API. Existing
symbols and layouts are kept stable for ABI compatibility.

### C facade safety contract

The C facade validates integer discriminants, representable sizes, null pointers,
range order, and buffer overlap whenever its signatures carry enough information.
The historical pointer-only ABI cannot validate whether a non-null address actually
points to an accessible allocation. Callers must therefore:

- pass a complete record previously accepted by `om_variable_validate` to every
  length-free variable getter, and keep that record alive while returned views are
  used;
- pass arrays with at least the declared number of elements to encoder/decoder
  initialization and variable-writing functions;
- use only encoder/decoder and iterator states produced by successful matching
  initialization calls;
- provide output and scratch allocations at least as large as the corresponding
  size query, with natural element alignment;
- keep input, output, and scratch regions disjoint unless a function explicitly
  documents in-place operation.

Zero-length inputs may use null data pointers only where the function has an
explicit length argument. Returned pointers borrow caller-owned storage.

The project is licensed under GPL-2.0-only.
