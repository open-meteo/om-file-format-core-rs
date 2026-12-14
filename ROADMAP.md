# Core maintenance priorities

- Preserve the [wire vectors](tests/data/README.md), exact FPX bits,
  per-chunk LUT bounds and partial output on error. Check ABI layouts
  and cross-language file compatibility in the integration workspace.
- Keep parsing and buffer access bounded. Run Miri and the bounded
  fuzzer after changing geometry, parsing, buffers or chunk conversions.
  See the [development commands](README.md#standalone-development).
- Profile complete production reads and writes before tuning kernels.
  Verify each specialization on its target hardware and keep the scalar
  fallback covered.
- Before release, run native macOS and Windows checks and verify the
  WebAssembly SIMD128 build and WASI tests.
