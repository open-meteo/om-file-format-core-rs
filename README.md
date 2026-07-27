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

## Standalone development

Run these commands from this repository root:

```bash
cargo fmt --all -- --check
cargo test
cargo test --features force-scalar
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

The project is licensed under GPL-2.0-only.
