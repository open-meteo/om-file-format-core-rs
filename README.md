# om-file-format-core

The shared Rust OM layer: file metadata, conversions, two-dimensional filters,
chunk/LUT orchestration and the compatibility ABI. Compression algorithms live in
separate crates:

- `om-codec-legacy`: preserved GPL-2.0-only Rust translation, including its existing
  optimizations. Selected by default through the `legacy-codec` feature.
- `om-codec`: independently authored implementation with bounded slice APIs.
  Selected by `independent-codec`, which takes precedence if both are enabled.

For an independent-only dependency graph, disable default features:

```sh
cargo test --offline -p om-file-format-core --no-default-features --features independent-codec
```

For the translated backend and its own unit tests:

```sh
cargo test --offline -p om-file-format-core -p om-codec-legacy
```

`legacy-reference` exposes the old Rust module paths for comparison tooling even
when the independent backend is selected. `benchmark-no-export` suppresses unmangled
OM ABI names for same-process comparisons with C. These features do not change the
default backend of the higher-level `omfiles` crate, which continues to select C.

The internal `src/codec/mod.rs` selects an adapter at compile time; shared
`encoder.rs` and `decoder.rs` do not import either codec implementation. Layout and
scratch-size validation applies to both backends. Backend-specific capacities and
raw buffer contracts remain in their adapters. Existing public Rust module paths
are compatibility re-exports of `om-codec-legacy`.

To compare either backend with C through `omfiles`:

```sh
cargo test --offline -p omfiles --features use-c-backend,use-rust-core
cargo test --offline -p omfiles --features independent-codec,legacy-reference
```

The `omfiles` dependency currently retains the core's default features, so its
independent configuration also builds the legacy dependency. Use the core's
independent-only command above to verify dependency exclusion.

The legacy raw codec APIs retain their unsafe buffer/padding contracts. Selecting
the independent backend enables bounded decoding; feature selection alone does not
make legacy lengthless decoders safe.
